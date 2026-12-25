"""Directive 4 verification suite: Hard-Case Loss Replay & Mid-Run Loss-Fork (spire.hard_case)."""
from __future__ import annotations

import ast
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import spire.actor as actor_mod
from spire.actor import (
    Actor,
    ActorConfig,
    EpisodeDist,
    EpisodeJob,
    EpisodeSampler,
    JobList,
    TorchPolicy,
    UniformPolicy,
    canonical_seed,
    random_seed,
    seed_to_wire,
)
from spire.gym import (
    FLAG_DIE_WITH_PARENT,
    FLAG_GAME,
    FORK_REFUSED,
    GAME_FLAGS,
    MODE_RESAMPLE,
    MSG_FORKED,
    Arrival,
    Hello,
)
from spire.hard_case import (
    ForkSnapshotBank,
    HardCaseAggregator,
    HardCaseConfig,
    HardCaseStats,
    LossSeedPool,
    RarityTracker,
    extract_snapshot_items,
    is_midrun_fork_candidate,
    non_basic_card_ids_from_catalog,
)
from spire.host import Host, HostProcess
from spire.learner import Learner, PPOConfig
from spire.metrics import ActionStats, EpisodeRecord, JsonlWriter, MetricsWriter, read_jsonl
from spire.model import ModelConfig, SpireNet
from spire.proto import FRAME_MAGIC, SCHEMA_VERSION, Frame, parse_frame
from spire.rewards import RewardConfig, RoomIds
from spire.rollout import GAEConfig, RolloutConfig, RolloutStore, Segment, SegmentRing
from spire.schema import (
    CreatureKind,
    FrameFlag,
    G,
    G_ERROR_CODE,
    ItemZone,
    Kind,
    MsgType,
    ResetFlag,
    Result,
    Table,
    TerminalReason,
    Verb,
    Zone,
)
from spire.synth import FrameBuilder
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.train import (
    Aggregator,
    ActorSection,
    HostSection,
    LearnerSection,
    TrainConfig,
    actor_layout,
    build,
    check_acting,
    check_confident,
    check_dual,
    check_hard_case,
    check_pipeline,
    config_dict,
)
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

PY = Path(__file__).resolve().parents[1]
TINY = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16)


@pytest.fixture(scope="module")
def synth_vc() -> tuple[Vocab, Catalog]:
    v = Vocab(make_synthetic_vocab())
    c = Catalog(make_synthetic_catalog(v, seed=3), v)
    return v, c


# =========================================================================== helpers


def _obs_frame(
    vocab: Vocab,
    *,
    episode_id: int,
    step_id: int,
    kind: Kind = Kind.MAP,
    hp: int = 60,
    max_hp: int = 70,
    floor: int = 1,
    act: int = 0,
    room: str = "Monster",
    in_combat: bool = False,
    deck_cards: tuple[int, ...] = (),
    relics: tuple[int, ...] = (),
) -> Frame:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = episode_id
    fb.step_id = step_id
    fb.glob[G.KIND] = int(kind)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ACT_INDEX] = act
    fb.glob[G.TOTAL_FLOOR] = floor
    fb.glob[G.ROOM_TYPE] = vocab.id("enum:RoomType", room)
    fb.glob[G.IN_COMBAT] = int(in_combat)
    fb.glob[G.COMBAT_ROUND] = 1 if in_combat else 0
    fb.glob[G.COMBATS_WON] = max(0, floor - 1)
    fb.glob[G.ELITES_WON] = 0
    fb.glob[G.BOSSES_WON] = act
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=hp, max_hp=max_hp, alive=1,
           deck_count=max(15, len(deck_cards)), private_visible=1)
    for pos, cid in enumerate(deck_cards):
        fb.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=pos, count=1, card_id=int(cid), upgrade_level=0)
    for pos, rid in enumerate(relics):
        fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OWNED), pos=pos, relic_id=int(rid))
    if in_combat:
        fb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=0, hp=hp, max_hp=max_hp, alive=1)
        fb.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=2, hp=50, max_hp=50, alive=1,
               hittable=1)
        fb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1)
        crow = fb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=3, upgrade_level=0)
        fb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow, tgt_row=1)
    elif kind == Kind.CARD_REWARD:
        c0 = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=0, count=1, card_id=3, upgrade_level=0)
        c1 = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=1, count=1, card_id=4, upgrade_level=0)
        fb.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0)
        fb.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=c1)
        fb.add(Table.ACTIONS, verb=int(Verb.SKIP), seat=0, src_table=-1, src_row=-1)
    else:
        fb.add(Table.ACTIONS, verb=int(Verb.PROCEED), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _term_frame(
    vocab: Vocab,
    *,
    result: Result,
    episode_id: int,
    step_id: int,
    hp: int = 0,
    max_hp: int = 70,
    floor: int = 20,
    act: int = 1,
    reason: TerminalReason = TerminalReason.NONE,
) -> Frame:
    fb = FrameBuilder(MsgType.TERMINAL)
    fb.episode_id = episode_id
    fb.step_id = step_id
    fb.flags = int(FrameFlag.TERMINAL)
    fb.result = int(result)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACT_INDEX] = act
    fb.glob[G.TOTAL_FLOOR] = floor
    fb.glob[G.COMBATS_WON] = max(0, floor - 1)
    fb.glob[G.BOSSES_WON] = act + (1 if result == Result.WIN else 0)
    fb.glob[G.TERMINAL_REASON] = int(reason)
    fb.glob[G.POLICY_DECISIONS] = step_id
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=hp, max_hp=max_hp,
           alive=int(hp > 0), deck_count=15, private_visible=1)
    return parse_frame(fb.build(hashes=False))


def _error_frame(vocab: Vocab, *, episode_id: int, step_id: int, code: int = FORK_REFUSED) -> bytearray:
    del vocab
    fb = FrameBuilder(MsgType.ERROR)
    fb.episode_id = episode_id
    fb.step_id = step_id
    fb.glob[G_ERROR_CODE] = code
    return bytearray(fb.build(hashes=False))


def _forked_reply(f: Frame, tag: int, pids: list[int], mode: int = MODE_RESAMPLE) -> bytearray:
    n = len(pids)
    words = [
        FRAME_MAGIC, SCHEMA_VERSION, MSG_FORKED, f.vocab_hash, f.catalog_hash, f.episode_id, f.step_id,
        (20 + n) * 4, 0, 0, 0, 0, 0, 0, 5, 0, tag, n, mode, 0, *pids,
    ]
    return bytearray(struct.pack(f"<{20 + n}I", *[x & 0xFFFFFFFF for x in words]))


# =========================================================================== 1. AST zero-hardcoded-names check


def test_hard_case_no_hardcoded_names_ast() -> None:
    """Hard constraint: ZERO hardcoded card, mechanic, character, or enemy names in spire/hard_case.py."""
    src = (PY / "spire" / "hard_case.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {
        "SILENT", "IRONCLAD", "DEFECT", "NECROBINDER", "REGENT", "FOOL",
        "POISON", "SHIV", "SLY", "ARROW", "MELODY", "SADNESS",
        "STRIKE", "DEFEND", "ASCENDER", "HEART", "GREMLIN", "LAGAVULIN",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            upper = node.value.upper()
            for bad in forbidden:
                assert bad not in upper, f"forbidden hardcoded token {bad!r} found in spire/hard_case.py: {node.value!r}"


# =========================================================================== 2. Config, round-trip & start-up guards


def test_hard_case_config_validation_and_roundtrip(tmp_path: Path) -> None:
    # Default OFF: omitted from config_dict (bit-identical to existing runs)
    base_cfg = TrainConfig(run_name="base_off")
    assert not base_cfg.hard_case.on
    assert not base_cfg.hard_case.uses_seeds
    assert not base_cfg.hard_case.uses_forks
    d_off = config_dict(base_cfg)
    assert "hard_case" not in d_off

    # EpisodeRecord default OFF: omitted from as_dict()
    rec_off = EpisodeRecord(
        lineup="SILENT", ascension=10, result="loss", floor=18, act=1, room="Elite",
        in_combat=True, enemies=("SLIME",), decisions=90, auto_steps=5, seed="AAAAAAAAAAAA",
        seed_id="", env=0, version_first=1, version_last=2, seconds=1.5,
    )
    assert "ep_source" not in rec_off.as_dict()
    assert "fork_floor" not in rec_off.as_dict()

    # EpisodeRecord active ON: tagged cleanly
    rec_norm = EpisodeRecord(
        lineup="SILENT", ascension=10, result="win", floor=48, act=2, room="Boss",
        in_combat=True, enemies=(), decisions=200, auto_steps=10, seed="BBBBBBBBBBBB",
        seed_id="", env=0, version_first=1, version_last=2, seconds=2.0,
        ep_source="normal",
    )
    dn = rec_norm.as_dict()
    assert dn["ep_source"] == "normal" and "fork_floor" not in dn

    rec_fork = EpisodeRecord(
        lineup="SILENT", ascension=10, result="win", floor=48, act=2, room="Boss",
        in_combat=True, enemies=(), decisions=110, auto_steps=5, seed="CCCCCCCCCCCC",
        seed_id="", env=10000, version_first=2, version_last=3, seconds=1.2,
        ep_source="hard_fork", fork_floor=14,
    )
    df = rec_fork.as_dict()
    assert df["ep_source"] == "hard_fork" and df["fork_floor"] == 14

    # Active ON: config_dict preserves hard_case and round-trips through build(TrainConfig, ...)
    for mode in ("seed_replay", "midrun_fork", "mixed"):
        hc = HardCaseConfig(
            mode=mode, p_hard=0.5, p_fork=0.6, pool_size=256, fork_bank_size=4,
            max_pending_forks=4, max_replays=3, max_age_updates=2500,
            fork_floor_min=6, fork_floor_max=30, fork_acts=(0, 1),
            fork_on_card_reward=True, max_snapshots_per_ep=2, fork_fresh_rng=True,
            seed=42,
        )
        assert hc.on
        assert hc.uses_seeds == (mode in ("seed_replay", "mixed"))
        assert hc.uses_forks == (mode in ("midrun_fork", "mixed"))
        cfg_on = TrainConfig(run_name=f"hc_{mode}", hard_case=hc)
        check_hard_case(cfg_on)
        d_on = config_dict(cfg_on)
        assert "hard_case" in d_on
        rebuilt = build(TrainConfig, d_on)
        assert rebuilt.hard_case == hc

    # Invalid HardCaseConfig parameters raise AssertionError
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="seed_replay", p_hard=0.0)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="seed_replay", p_hard=1.0)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="seed_replay", p_hard=-0.1)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="seed_replay", p_hard=0.5, pool_size=0)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="seed_replay", p_hard=0.5, max_replays=0)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="midrun_fork", p_hard=0.5, fork_floor_min=20, fork_floor_max=10)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="midrun_fork", p_hard=0.5, fork_acts=(5,))

    # Start-up check_hard_case guards
    with pytest.raises(AssertionError, match="episodes.seeds"):
        check_hard_case(TrainConfig(
            run_name="bad_host_seeds",
            episodes=EpisodeDist(seeds="host"),
            hard_case=HardCaseConfig(mode="seed_replay", p_hard=0.5),
        ))
    import sys
    if sys.platform != "linux":
        with pytest.raises(AssertionError, match="stdio"):
            check_hard_case(TrainConfig(
                run_name="bad_pipe",
                hosts=HostSection(transport="pipe"),
                hard_case=HardCaseConfig(mode="midrun_fork", p_hard=0.5),
            ))
    else:
        check_hard_case(TrainConfig(
            run_name="ok_linux_pipe_rloo",
            hosts=HostSection(transport="pipe"),
            hard_case=HardCaseConfig(mode="midrun_fork", p_hard=0.25, rloo_alpha=0.5),
        ))
    # When rloo_alpha > 0, ForkSnapshotBank clusters sibling replays of one snapshot before moving to the next
    bank = ForkSnapshotBank(HardCaseConfig(mode="midrun_fork", p_hard=0.25, max_replays=3, rloo_alpha=0.5))
    bank.commit(10, fork_floor=30, added_version=1, seed="AAAAAAAAAAAA")
    bank.commit(11, fork_floor=32, added_version=1, seed="BBBBBBBBBBBB")
    rng = np.random.default_rng(0)
    picked = [bank.sample(rng, current_version=1)[0].slot_idx for _ in range(3)]  # type: ignore[union-attr]
    assert picked == [10, 10, 10]
    with pytest.raises(AssertionError, match="ELIDE_UNCHANGED"):
        check_hard_case(TrainConfig(
            run_name="bad_elide",
            actor=ActorSection(reset_flags=int(ResetFlag.ELIDE_UNCHANGED)),
            hard_case=HardCaseConfig(mode="midrun_fork", p_hard=0.5),
        ))

    # Real-host spec checks (--search required, --allow-debug-options forbidden, actor_layout override)
    v_path = tmp_path / "vocab.json"
    c_path = tmp_path / "catalog.json"
    v_path.write_text("{}", encoding="utf-8")
    c_path.write_text("{}", encoding="utf-8")
    plain_toml = tmp_path / "plain.toml"
    plain_toml.write_text(
        f'command = ["dotnet", "SpireHost.dll", "--serve"]\nvocab = "{v_path.as_posix()}"\ncatalog = "{c_path.as_posix()}"\n',
        encoding="utf-8",
    )
    search_toml = tmp_path / "search.toml"
    search_toml.write_text(
        f'command = ["dotnet", "SpireHost.dll", "--serve", "--search"]\nvocab = "{v_path.as_posix()}"\ncatalog = "{c_path.as_posix()}"\n',
        encoding="utf-8",
    )
    debug_toml = tmp_path / "debug.toml"
    debug_toml.write_text(
        f'command = ["dotnet", "SpireHost.dll", "--serve", "--search", "--allow-debug-options"]\nvocab = "{v_path.as_posix()}"\ncatalog = "{c_path.as_posix()}"\n',
        encoding="utf-8",
    )
    cfg_real_ok = TrainConfig(
        run_name="real_ok",
        hosts=HostSection(real=True, real_config=str(plain_toml)),
        hard_case=HardCaseConfig(mode="midrun_fork", p_hard=0.5, host_config=str(search_toml)),
    )
    check_hard_case(cfg_real_ok)
    lay = actor_layout(cfg_real_ok, 0)
    assert lay.hosts.real_config == str(search_toml)

    with pytest.raises(AssertionError, match="--search"):
        check_hard_case(TrainConfig(
            run_name="real_no_search",
            hosts=HostSection(real=True, real_config=str(plain_toml)),
            hard_case=HardCaseConfig(mode="midrun_fork", p_hard=0.5),
        ))
    with pytest.raises(AssertionError, match="--allow-debug-options"):
        check_hard_case(TrainConfig(
            run_name="real_debug",
            hosts=HostSection(real=True, real_config=str(plain_toml)),
            hard_case=HardCaseConfig(mode="midrun_fork", p_hard=0.5, host_config=str(debug_toml)),
        ))

    # Compatible with production 2+2 dual / pipeline / EMA / confident settings
    cfg_prod = TrainConfig(
        run_name="prod_compat",
        actor=ActorSection(actors=16, devices=("cuda:0", "cuda:1")),
        learner=LearnerSection(
            device="cuda:2", replica_device="cuda:3",
            pipeline_prepare=True, acting_weights="ema", confident_keep=0.25,
        ),
        hard_case=HardCaseConfig(mode="seed_replay", p_hard=0.5),
    )
    check_hard_case(cfg_prod)
    check_pipeline(cfg_prod)
    check_dual(cfg_prod)
    check_acting(cfg_prod)
    check_confident(cfg_prod)


# =========================================================================== 3. Unit tests for LossSeedPool & ForkSnapshotBank


def test_loss_seed_pool_unit() -> None:
    cfg = HardCaseConfig(mode="seed_replay", p_hard=0.5, pool_size=3, max_replays=2, max_age_updates=10)
    eval_panel = frozenset({"EVALPANEL001", "EVALPANEL002"})
    pool = LossSeedPool(cfg, exclude=eval_panel)
    rng = np.random.default_rng(7)

    def _job(seed: str | None) -> EpisodeJob:
        return EpisodeJob((2,), "SILENT", 10, seed)

    # Empty seed rejected
    assert not pool.add(_job(None), version=0)
    # Eval-panel seeds strictly blocked (including lowercase + O/I canonicalization: 'o'->'0', 'i'->'1')
    assert not pool.add(_job("evalpanelooi"), version=0)
    assert not pool.add(_job("EVALPANEL002"), version=0)
    assert len(pool) == 0 and pool.excluded_blocked == 2

    # Dedup + bounded FIFO ring eviction
    assert pool.add(_job("SEED00000001"), version=10)
    assert not pool.add(_job("seedooooooo1"), version=11)  # canonical duplicate
    assert pool.add(_job("SEED00000002"), version=12)
    assert pool.add(_job("SEED00000003"), version=15)
    assert pool.add(_job("SEED00000004"), version=16)  # evicts SEED00000001 (oldest FIFO)
    assert len(pool) == 3 and pool.evicted_capacity == 1
    assert {e.seed for e in pool._entries} == {"SEED00000002", "SEED00000003", "SEED00000004"}

    # Exact age boundary: cv - added_version == max_age_updates (10) is KEPT; > 10 is EVICTED
    assert pool.prune_stale(current_version=22) == 0  # 22 - 12 == 10 -> kept
    assert pool.prune_stale(current_version=23) == 1  # 23 - 12 == 11 > 10 -> SEED00000002 evicted
    assert len(pool) == 2 and pool.evicted_stale == 1

    # max_replays=2 evicts after 2 samples
    seen_counts: dict[str, int] = {}
    for _ in range(4):
        j = pool.sample(rng, current_version=23)
        assert j is not None and j.seed is not None
        seen_counts[j.seed] = seen_counts.get(j.seed, 0) + 1
    assert seen_counts == {"SEED00000003": 2, "SEED00000004": 2}
    assert len(pool) == 0 and pool.evicted_max_replays == 2 and pool.replays_started == 4
    assert pool.sample(rng, current_version=23) is None

    # max_age_updates=0 disables expiry
    pool_no_exp = LossSeedPool(HardCaseConfig(mode="seed_replay", p_hard=0.5, max_age_updates=0))
    assert pool_no_exp.add(_job("SEED99999999"), version=0)
    assert pool_no_exp.prune_stale(current_version=1_000_000) == 0
    assert len(pool_no_exp) == 1


def test_fork_snapshot_bank_unit() -> None:
    cfg = HardCaseConfig(mode="midrun_fork", p_hard=0.5, fork_bank_size=2, max_replays=3, max_age_updates=5)
    bank = ForkSnapshotBank(cfg, exclude=frozenset({"BLOCKED00001"}))
    rng = np.random.default_rng(11)

    # Eval-panel seed rejected on commit
    ok, ev = bank.commit(100, fork_floor=10, added_version=1, seed="blocked0000i")
    assert not ok and ev == [100] and bank.excluded_blocked == 1 and len(bank) == 0

    # Commit 3 snapshots into capacity-2 bank -> oldest non-forking evicted
    assert bank.commit(10, fork_floor=8, added_version=1, seed="GOOD00000001") == (True, [])
    assert bank.commit(11, fork_floor=12, added_version=2, seed="GOOD00000002") == (True, [])
    bank.set_forking(10, True)  # lock slot 10 -> capacity eviction must skip it and evict slot 11
    ok, ev = bank.commit(12, fork_floor=15, added_version=3, seed="GOOD00000003")
    assert ok and ev == [11] and bank.evicted_capacity == 1

    # Prune stale skips forking slot 10 even when age > 5
    stale = bank.prune_stale(current_version=7)  # slot 10 age=6 (forking->skip), slot 12 age=4 (fresh)
    assert stale == []
    bank.set_forking(10, False)
    stale = bank.prune_stale(current_version=7)  # now slot 10 is evicted
    assert stale == [10] and bank.evicted_stale == 1 and len(bank) == 1

    # Replay slot 12 up to max_replays=3: replays 1 & 2 are non-final, replay 3 is final & evicts
    e1, fin1, s1 = bank.sample(rng, current_version=7)
    assert e1 is not None and e1.slot_idx == 12 and not fin1 and s1 == [] and len(bank) == 1
    e2, fin2, _ = bank.sample(rng, current_version=7)
    assert e2 is not None and e2.slot_idx == 12 and not fin2 and len(bank) == 1
    e3, fin3, _ = bank.sample(rng, current_version=7)
    assert e3 is not None and e3.slot_idx == 12 and fin3 and len(bank) == 0
    assert bank.replays_started == 3 and bank.evicted_max_replays == 1


def test_midrun_fork_candidate_predicate(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, _ = synth_vc
    cfg_cr = HardCaseConfig(mode="midrun_fork", p_hard=0.5, fork_floor_min=6, fork_floor_max=30,
                            fork_acts=(0, 1), fork_on_card_reward=True)
    # Floor out of bounds
    assert not is_midrun_fork_candidate(_obs_frame(vocab, episode_id=1, step_id=0, kind=Kind.CARD_REWARD, floor=5, act=0), cfg_cr)
    assert not is_midrun_fork_candidate(_obs_frame(vocab, episode_id=1, step_id=0, kind=Kind.CARD_REWARD, floor=31, act=1), cfg_cr)
    # Act out of fork_acts
    assert not is_midrun_fork_candidate(_obs_frame(vocab, episode_id=1, step_id=0, kind=Kind.CARD_REWARD, floor=20, act=2), cfg_cr)
    # Eligible CARD_REWARD
    assert is_midrun_fork_candidate(_obs_frame(vocab, episode_id=1, step_id=0, kind=Kind.CARD_REWARD, floor=12, act=0), cfg_cr)
    # Non-CARD_REWARD excluded when fork_on_card_reward=True
    assert not is_midrun_fork_candidate(_obs_frame(vocab, episode_id=1, step_id=0, kind=Kind.MAP, floor=12, act=0), cfg_cr)

    # fork_on_card_reward=False allows MAP/SHOP/COMBAT, but STRICTLY excludes Kind.CRYSTAL and Kind.REWARD
    cfg_any = HardCaseConfig(mode="midrun_fork", p_hard=0.5, fork_floor_min=6, fork_floor_max=30,
                             fork_on_card_reward=False)
    assert is_midrun_fork_candidate(_obs_frame(vocab, episode_id=1, step_id=0, kind=Kind.MAP, floor=12, act=0), cfg_any)
    assert is_midrun_fork_candidate(_obs_frame(vocab, episode_id=1, step_id=0, kind=Kind.COMBAT, floor=12, act=0, in_combat=True), cfg_any)
    assert not is_midrun_fork_candidate(_obs_frame(vocab, episode_id=1, step_id=0, kind=Kind.CRYSTAL, floor=12, act=0), cfg_any)
    assert not is_midrun_fork_candidate(_obs_frame(vocab, episode_id=1, step_id=0, kind=Kind.REWARD, floor=12, act=0), cfg_any)


# =========================================================================== 4. Actor seed_replay end-to-end


class _ScriptedSeedHost(Host):
    """In-process scripted host whose terminal outcome is determined by the RESET seed."""

    reader_threads = False

    def __init__(self, vocab: Vocab, outcome_fn: Any) -> None:
        super().__init__(reset_timeout=5.0, step_timeout=5.0, expected_hashes=None)
        self.vocab = vocab
        self.outcome_fn = outcome_fn  # (wire_seed, ep_count_for_seed) -> (Result, TerminalReason)
        self._ep_id = 0
        self._step = 0
        self._cur_outcome: tuple[Result, TerminalReason] = (Result.LOSS, TerminalReason.NONE)
        self._seen_wire: dict[int | None, int] = {}

    def reply_timeout(self) -> float:
        return 0.0

    def _emit(self, payload: bytes) -> None:
        assert self._sink is not None
        self._sink(self.generation, bytearray(payload))

    def _send(self, message: bytes) -> None:
        body = message[4:]
        _, cmd_type = struct.unpack_from("<2i", body, 0)
        if cmd_type == 1:  # RESET
            wire = None if self.episode is None else self.episode.seed
            self._ep_id += 1
            self._step = 0
            cnt = self._seen_wire.get(wire, 0)
            self._seen_wire[wire] = cnt + 1
            self._cur_outcome = self.outcome_fn(wire, cnt)
            f0 = _obs_frame(self.vocab, episode_id=self._ep_id, step_id=0, kind=Kind.MAP, floor=1, act=0)
            self._emit(f0.payload)
        elif cmd_type == 2:  # STEP
            self._step += 1
            if self._step == 1:
                f1 = _obs_frame(self.vocab, episode_id=self._ep_id, step_id=1, kind=Kind.CARD_REWARD, floor=8, act=0)
                self._emit(f1.payload)
            else:
                res, reason = self._cur_outcome
                ft = _term_frame(self.vocab, result=res, episode_id=self._ep_id, step_id=2,
                                 hp=40 if res == Result.WIN else 0, floor=15, act=0, reason=reason)
                self._emit(ft.payload)

    def _recv(self, timeout: float) -> bytes | bytearray:
        raise NotImplementedError

    def close(self) -> None:
        pass


def test_actor_seed_replay_end_to_end(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig())
    eval_seeds = frozenset({"EVALSEED0001", "EVALSEED0002"})
    # Build explicit job list mixing: losses, wins, aborts, truncations, and (sneaked) eval-panel seeds
    rng = np.random.default_rng(123)
    loss_seeds: set[str] = set()
    win_seeds: set[str] = set()
    abort_seeds: set[str] = set()
    trunc_seeds: set[str] = set()
    jobs: list[EpisodeJob] = []
    # First 30 normal jobs: 20 losses, 4 wins, 2 aborts, 2 decision_caps, 2 sneaked eval-panel losses
    for i in range(20):
        s = random_seed(rng)
        loss_seeds.add(s)
        jobs.append(EpisodeJob((2,), "SILENT", 10, s))
    for i in range(4):
        s = random_seed(rng)
        win_seeds.add(s)
        jobs.append(EpisodeJob((2,), "SILENT", 10, s))
    for i in range(2):
        s = random_seed(rng)
        abort_seeds.add(s)
        jobs.append(EpisodeJob((2,), "SILENT", 10, s))
    for i in range(2):
        s = random_seed(rng)
        trunc_seeds.add(s)
        jobs.append(EpisodeJob((2,), "SILENT", 10, s))
    for es in sorted(eval_seeds):
        jobs.append(EpisodeJob((2,), "SILENT", 10, es))
    # Plus 140 more normal jobs (70% win, 30% loss) so we can check p_hard=0.5 share
    for i in range(140):
        s = random_seed(rng)
        if i % 3 == 0:
            loss_seeds.add(s)
        else:
            win_seeds.add(s)
        jobs.append(EpisodeJob((2,), "SILENT", 10, s))

    wire_loss = {seed_to_wire(s) for s in loss_seeds} | {seed_to_wire(s) for s in eval_seeds}
    wire_abort = {seed_to_wire(s) for s in abort_seeds}
    wire_trunc = {seed_to_wire(s) for s in trunc_seeds}

    def _outcome(wire: int | None, seen_cnt: int) -> tuple[Result, TerminalReason]:
        if wire in wire_abort:
            return Result.ABORTED, TerminalReason.NONE
        if wire in wire_trunc:
            return Result.LOSS, TerminalReason.DECISION_CAP
        if wire in wire_loss:
            # On replay (seen_cnt >= 1), win half the time to verify hard_seed_wr tracking
            if seen_cnt >= 1 and (wire or 0) % 2 == 0:
                return Result.WIN, TerminalReason.WIN
            return Result.LOSS, TerminalReason.NONE
        return Result.WIN, TerminalReason.WIN

    ring = SegmentRing(capacity_samples=100_000)
    store = RolloutStore(ring.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32),
                         rewards=RewardConfig(gamma=1.0))
    pol = UniformPolicy(seed=5)
    recs: list[EpisodeRecord] = []
    hosts = [_ScriptedSeedHost(vocab, _outcome) for _ in range(4)]
    hc_cfg = HardCaseConfig(mode="seed_replay", p_hard=0.5, pool_size=64, max_replays=3, max_age_updates=0)
    actor = Actor(
        hosts, pol, tok, JobList(jobs),
        ActorConfig(mode="train", max_batch=8, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store, on_episode=recs.append, catalog=catalog,
        hard_case=hc_cfg, hard_case_seed=99, hard_case_exclude=eval_seeds,
    )
    actor.run(max_seconds=10.0)
    rep = actor.take_report()

    normal_recs = [r for r in recs if r.ep_source == "normal"]
    replay_recs = [r for r in recs if r.ep_source == "hard_seed"]
    assert len(normal_recs) == len(jobs)
    assert len(replay_recs) > 40

    # 1. Zero forbidden seeds ever entered replay: no wins, no aborts, no decision_caps, no eval-panel seeds!
    replayed_seeds = [r.seed for r in replay_recs]
    assert set(replayed_seeds) <= loss_seeds
    assert not (set(replayed_seeds) & win_seeds)
    assert not (set(replayed_seeds) & abort_seeds)
    assert not (set(replayed_seeds) & trunc_seeds)
    assert not (set(replayed_seeds) & eval_seeds)

    # 2. Respects max_replays=3 per seed
    per_seed: dict[str, int] = {}
    for s in replayed_seeds:
        per_seed[s] = per_seed.get(s, 0) + 1
    assert max(per_seed.values()) <= 3

    # 3. Once warmed up (after first 20 episodes), replay share is ~50% (p_hard=0.5)
    post_warmup = recs[20:]
    share = sum(r.ep_source == "hard_seed" for r in post_warmup) / len(post_warmup)
    assert 0.35 <= share <= 0.65, f"expected ~0.50 replay share after warmup, got {share:.3f}"

    # 4. Telemetry counts & eval-panel block counter match
    hc_rep = rep["hard_case"]
    assert hc_rep["excluded_blocked"] == len(eval_seeds)
    assert hc_rep["replays_started"] == len(replay_recs)
    assert hc_rep["hard_seed_wins"] + hc_rep["hard_seed_losses"] == len(replay_recs)
    assert hc_rep["hard_seed_wins"] > 0 and hc_rep["hard_seed_losses"] > 0
    assert hc_rep["decisions_normal"] > 0 and hc_rep["decisions_hard_seed"] > 0
    assert ring.n_samples > 0

    # 5. Stale expiry in Actor loop when policy.version jumps past max_age_updates
    pol2 = UniformPolicy(seed=7)
    pol2.version = 100
    ring2 = SegmentRing(capacity_samples=50_000)
    store2 = RolloutStore(ring2.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32),
                          rewards=RewardConfig(gamma=1.0))
    stale_jobs = [EpisodeJob((2,), "SILENT", 10, random_seed(rng)) for _ in range(10)]
    loss_set2 = {seed_to_wire(j.seed) for j in stale_jobs[:2] if j.seed}
    recs2: list[EpisodeRecord] = []

    def _on_ep2(r: EpisodeRecord) -> None:
        recs2.append(r)
        if len(recs2) == 2:
            pol2.version = 200  # jump +100 > max_age_updates=5

    actor2 = Actor(
        [_ScriptedSeedHost(vocab, lambda w, _c: (Result.LOSS, TerminalReason.NONE) if w in loss_set2
                           else (Result.WIN, TerminalReason.WIN))],
        pol2, tok, JobList(stale_jobs),
        ActorConfig(mode="train", max_batch=4, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store2, on_episode=_on_ep2, catalog=catalog,
        hard_case=HardCaseConfig(mode="seed_replay", p_hard=0.95, pool_size=16, max_replays=5, max_age_updates=5),
        hard_case_seed=11,
    )
    actor2.run(max_seconds=5.0)
    rep2 = actor2.take_report()["hard_case"]
    assert rep2["evicted_stale"] >= 1 and rep2["pool_size"] == 0


# =========================================================================== 5. Actor midrun_fork & mixed end-to-end


class _DummyConn:
    def __init__(self) -> None:
        self.closed = False
        self.ended = False


class _FakeHcPool:
    """In-process fake GymPool mirroring AF_UNIX accept/expect/forget/drop/close on Windows & Linux."""

    def __init__(self, path: str, put: Any, *, backlog: int = 64) -> None:
        self.path = path
        self.put = put
        self.expect_map: dict[tuple[int, int], tuple[int, int, bool]] = {}
        self.dropped: list[_DummyConn] = []
        self.closed = False

    def expect(self, tag: int, index: int, idx: int, gen: int, game: bool) -> None:
        self.expect_map[(tag, index)] = (idx, gen, game)

    def forget(self, tag: int, index: int) -> None:
        self.expect_map.pop((tag, index), None)

    def drop(self, conn: Any) -> None:
        conn.ended = True
        self.dropped.append(conn)

    def close(self) -> None:
        self.closed = True


class _ScriptedMidRunHost(HostProcess):
    """Scripted --search HostProcess supporting depth-1 capture CmdFork (GAME_FLAGS) AND depth-2 nested CmdFork (FLAG_GAME)."""

    reader_threads = False

    def __init__(
        self,
        vocab: Vocab,
        *,
        parent_results: list[Result],
        child_results: list[Result] | None = None,
        refuse_capture_once: bool = False,
        refuse_nested_once: bool = False,
        host_pid: int = 5100,
        snap_items_fn: Any = None,
    ) -> None:
        Host.__init__(self, reset_timeout=5.0, step_timeout=5.0, expected_hashes=None)
        self.vocab = vocab
        self.parent_results = list(parent_results)
        self.child_results = list(child_results) if child_results is not None else [Result.WIN]
        self.refuse_capture_once = refuse_capture_once
        self.refuse_nested_once = refuse_nested_once
        self._host_pid = host_pid
        self._snap_items_fn = snap_items_fn  # optional (ep_idx_0based, wire_seed) -> (deck_cards, relics, act)
        self._next_child_pid = host_pid + 100
        self._pool: _FakeHcPool | None = None
        self._ep_id = 0
        self._step = 0
        self._parent_seq: list[Frame] = []
        self._child_seqs: dict[int, list[Frame]] = {}
        self._child_snap_frame: dict[int, Frame] = {}
        self._child_pid_by_slot: dict[int, int] = {}
        self._child_idx_counter = 0
        self.depth1_forks: list[dict[str, Any]] = []
        self.depth2_forks: list[dict[str, Any]] = []

    @property
    def pid(self) -> int:
        return self._host_pid

    def reply_timeout(self) -> float:
        return 5.0

    def _emit_parent(self, payload: bytes | bytearray) -> None:
        assert self._sink is not None
        self._sink(self.generation, payload)

    def _build_child_tail(self, snap: Frame) -> list[Frame]:
        res = self.child_results[self._child_idx_counter % len(self.child_results)]
        self._child_idx_counter += 1
        ep = snap.episode_id
        s0 = snap.step_id
        floor = int(snap.gvals[G.TOTAL_FLOOR])
        return [
            _obs_frame(self.vocab, episode_id=ep, step_id=s0 + 1, kind=Kind.COMBAT, hp=48, floor=floor + 1, act=1,
                       room="Monster", in_combat=True),
            _obs_frame(self.vocab, episode_id=ep, step_id=s0 + 2, kind=Kind.MAP, hp=45, floor=floor + 2, act=1),
            _term_frame(self.vocab, result=res, episode_id=ep, step_id=s0 + 3,
                        hp=40 if res == Result.WIN else 0, floor=floor + 3, act=1,
                        reason=TerminalReason.WIN if res == Result.WIN else TerminalReason.NONE),
        ]

    def _send(self, message: bytes) -> None:
        body = message[4:]
        _, cmd_type = struct.unpack_from("<2i", body, 0)
        if cmd_type == 1:  # RESET
            self._ep_id += 1
            self._step = 0
            ep = self._ep_id
            wire = None if self.episode is None else self.episode.seed
            res = self.parent_results[(ep - 1) % len(self.parent_results)]
            deck_cards: tuple[int, ...] = ()
            relics: tuple[int, ...] = ()
            snap_act = 0
            if self._snap_items_fn is not None:
                deck_cards, relics, snap_act = self._snap_items_fn(ep - 1, wire)
            # Step 0: floor 3 CARD_REWARD (< fork_floor_min=6 -> must NOT capture)
            # Step 1: floor 10 CRYSTAL (forbidden -> must NOT capture)
            # Step 2: floor 11 REWARD (forbidden -> must NOT capture)
            # Step 3: floor 12 CARD_REWARD (eligible -> MUST capture depth-1 GAME_FLAGS!)
            # Step 4: floor 14 COMBAT (not CARD_REWARD -> must NOT capture)
            # Step 5: TERMINAL (res)
            self._parent_seq = [
                _obs_frame(self.vocab, episode_id=ep, step_id=0, kind=Kind.CARD_REWARD, hp=70, floor=3, act=snap_act),
                _obs_frame(self.vocab, episode_id=ep, step_id=1, kind=Kind.CRYSTAL, hp=66, floor=10, act=snap_act),
                _obs_frame(self.vocab, episode_id=ep, step_id=2, kind=Kind.REWARD, hp=64, floor=11, act=snap_act),
                _obs_frame(self.vocab, episode_id=ep, step_id=3, kind=Kind.CARD_REWARD, hp=60, floor=12, act=snap_act,
                           deck_cards=deck_cards, relics=relics),
                _obs_frame(self.vocab, episode_id=ep, step_id=4, kind=Kind.COMBAT, hp=55, floor=14, act=snap_act,
                           room="Elite", in_combat=True),
                _term_frame(self.vocab, result=res, episode_id=ep, step_id=5,
                            hp=40 if res == Result.WIN else 0, floor=14, act=snap_act,
                            reason=TerminalReason.WIN if res == Result.WIN else TerminalReason.NONE),
            ]
            self._emit_parent(bytearray(self._parent_seq[0].payload))
        elif cmd_type == 2:  # STEP
            self._step += 1
            self._emit_parent(bytearray(self._parent_seq[self._step].payload))
        elif cmd_type == 4:  # Depth-1 FORK (capture)
            _, _, step_id, n, mode, tag, _plen, flags = struct.unpack_from("<8i", body, 0)
            seeds = [lo | (hi << 32) for lo, hi in (struct.unpack_from("<II", body, 32 + 8 * i) for i in range(n))]
            cur = self._parent_seq[self._step]
            self.depth1_forks.append({
                "step_id": step_id, "n": n, "mode": mode, "tag": tag, "flags": flags,
                "seed": seeds[0], "floor": int(cur.gvals[G.TOTAL_FLOOR]), "kind": int(cur.gvals[G.KIND]),
            })
            if self.refuse_capture_once:
                self.refuse_capture_once = False
                self._emit_parent(_error_frame(self.vocab, episode_id=cur.episode_id, step_id=step_id))
                self._emit_parent(bytearray(cur.payload))
                return
            self._next_child_pid += 1
            cpid = self._next_child_pid
            self._emit_parent(_forked_reply(cur, tag, [cpid], mode))
            assert self._pool is not None
            idx, gen, game = self._pool.expect_map.pop((tag, 0))
            assert game is True
            conn = _DummyConn()
            hello = Hello(cpid, self.pid, tag, 0, mode, 1, cur.episode_id, step_id, seeds[0], self.pid, flags)
            self._child_snap_frame[idx] = cur
            self._child_pid_by_slot[idx] = cpid
            self._child_seqs[idx] = self._build_child_tail(cur)
            self._pool.put((idx, gen, Arrival(conn, hello)))
            self._pool.put((idx, gen, bytes(cur.payload)))

    def make_child_send(self, slot_env: Any) -> Any:
        def _send(message: bytes) -> None:
            assert self._pool is not None
            body = message[4:]
            _, cmd_type = struct.unpack_from("<2i", body, 0)
            if cmd_type == 2:  # STEP on a playing child (depth 1 or depth 2)
                nxt = self._child_seqs[slot_env.idx].pop(0)
                self._pool.put((slot_env.idx, slot_env.host.generation, bytes(nxt.payload)))
            elif cmd_type == 4:  # Depth-2 nested FORK on a banked depth-1 child!
                _, _, step_id, n, mode, tag, _plen, flags = struct.unpack_from("<8i", body, 0)
                seeds = [lo | (hi << 32) for lo, hi in (struct.unpack_from("<II", body, 32 + 8 * i) for i in range(n))]
                cur = self._child_snap_frame[slot_env.idx]
                parent_cpid = self._child_pid_by_slot[slot_env.idx]
                self.depth2_forks.append({
                    "step_id": step_id, "n": n, "mode": mode, "tag": tag, "flags": flags,
                    "seed": seeds[0], "floor": int(cur.gvals[G.TOTAL_FLOOR]),
                })
                if self.refuse_nested_once:
                    self.refuse_nested_once = False
                    self._pool.put((slot_env.idx, slot_env.host.generation,
                                    bytes(_error_frame(self.vocab, episode_id=cur.episode_id, step_id=step_id))))
                    self._pool.put((slot_env.idx, slot_env.host.generation, bytes(cur.payload)))
                    return
                self._next_child_pid += 1
                kid_pid = self._next_child_pid
                self._pool.put((slot_env.idx, slot_env.host.generation, bytes(_forked_reply(cur, tag, [kid_pid], mode))))
                kid_idx, kid_gen, kid_game = self._pool.expect_map.pop((tag, 0))
                assert kid_game is True
                conn = _DummyConn()
                hello = Hello(kid_pid, parent_cpid, tag, 0, mode, 2, cur.episode_id, step_id, seeds[0], self.pid, flags)
                self._child_snap_frame[kid_idx] = cur
                self._child_pid_by_slot[kid_idx] = kid_pid
                self._child_seqs[kid_idx] = self._build_child_tail(cur)
                self._pool.put((kid_idx, kid_gen, Arrival(conn, hello)))
                self._pool.put((kid_idx, kid_gen, bytes(cur.payload)))
            else:
                raise AssertionError(f"unexpected child cmd_type {cmd_type}")
        return _send

    def _recv(self, timeout: float) -> bytes | bytearray:
        raise NotImplementedError

    def close(self) -> None:
        pass


def _attach_fake_pool(actor: Actor, host: _ScriptedMidRunHost, pool_box: list[_FakeHcPool]) -> _FakeHcPool:
    pool = pool_box[0]
    host._pool = pool
    assert actor._hc is not None
    for slot_env in actor._hc.slots:
        slot_env.host._send = host.make_child_send(slot_env)  # type: ignore[method-assign]
    return pool


def test_actor_midrun_fork_discard_on_win_and_abort(synth_vc: tuple[Vocab, Catalog]) -> None:
    """Snapshots captured during normal parents MUST be discarded cleanly on WIN and ABORT (never banked)."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig())
    pools: list[_FakeHcPool] = []

    def _mk_pool(path: str, put: Any, *, backlog: int = 64) -> _FakeHcPool:
        p = _FakeHcPool(path, put, backlog=backlog)
        pools.append(p)
        return p

    host = _ScriptedMidRunHost(vocab, parent_results=[Result.WIN, Result.ABORTED, Result.WIN])
    ring = SegmentRing(capacity_samples=50_000)
    store = RolloutStore(ring.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32),
                         rewards=RewardConfig(gamma=1.0))
    rng = np.random.default_rng(1)
    jobs = [EpisodeJob((2,), "SILENT", 10, random_seed(rng)) for _ in range(3)]
    recs: list[EpisodeRecord] = []
    actor = Actor(
        [host], UniformPolicy(seed=1), tok, JobList(jobs),
        ActorConfig(mode="train", max_batch=4, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store, on_episode=recs.append, catalog=catalog,
        hard_case=HardCaseConfig(mode="midrun_fork", p_hard=0.9, fork_bank_size=4, max_pending_forks=4,
                                 max_replays=3, fork_floor_min=6, fork_floor_max=30, fork_on_card_reward=True),
        hard_case_seed=17, _hc_pool_factory=_mk_pool,
    )
    pool = _attach_fake_pool(actor, host, pools)
    actor.run(max_seconds=5.0)
    rep = actor.take_report()["hard_case"]

    # Every parent captured at floor 12 CARD_REWARD ONLY (never floor 3, CRYSTAL, REWARD, or COMBAT)
    assert len(host.depth1_forks) == 3
    assert all(f["floor"] == 12 and f["kind"] == int(Kind.CARD_REWARD) and f["flags"] == GAME_FLAGS
               for f in host.depth1_forks)
    assert len(host.depth2_forks) == 0
    # All 3 captured snapshots discarded because none ended in "loss"
    assert rep["snapshots_captured"] == 3
    assert rep["snapshots_committed"] == 0
    assert rep["snapshots_discarded"] == 3
    assert rep["fork_bank_size"] == 0 and rep["pending_forks"] == 0
    assert all(r.ep_source == "normal" for r in recs) and len(recs) == 3
    # Every parked child connection was dropped and pool was closed cleanly
    assert len(pool.dropped) == 3 and pool.closed
    assert actor._hc is not None and len(actor._hc.free) == len(actor._hc.slots)


def test_actor_midrun_fork_commit_nested_replay_and_ppo_update(synth_vc: tuple[Vocab, Catalog]) -> None:
    """Loss commits snapshot -> nested FLAG_GAME replays (1..max_replays-1) + direct promotion (final) -> valid PPO update."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, commit_select=True))
    torch.manual_seed(19)
    net = SpireNet(tok.layout, TINY, catalog)

    def _run_fork_case(*, fork_fresh_rng: bool) -> tuple[list[EpisodeRecord], dict[str, Any], SegmentRing, _ScriptedMidRunHost, _FakeHcPool, Actor]:
        pools: list[_FakeHcPool] = []

        def _mk_pool(path: str, put: Any, *, backlog: int = 64) -> _FakeHcPool:
            p = _FakeHcPool(path, put, backlog=backlog)
            pools.append(p)
            return p

        # First parent LOSES (commits 1 snapshot); subsequent normal parents WIN (no more commits).
        # With p_hard=0.99, the 1 committed snapshot will be replayed max_replays=3 times!
        host = _ScriptedMidRunHost(
            vocab,
            parent_results=[Result.LOSS, Result.WIN, Result.WIN, Result.WIN],
            child_results=[Result.WIN, Result.LOSS, Result.WIN],
        )
        ring = SegmentRing(capacity_samples=50_000)
        store = RolloutStore(ring.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=64),
                             rewards=RewardConfig(gamma=1.0), beh_temp=True)
        pol = TorchPolicy(net, tok, mode="sample", use_graphs=False, seed=29)
        rng = np.random.default_rng(77)
        jobs = [EpisodeJob((2,), "SILENT", 10, random_seed(rng)) for _ in range(3)]
        recs: list[EpisodeRecord] = []
        hc_cfg = HardCaseConfig(
            mode="midrun_fork", p_hard=0.99, fork_bank_size=4, max_pending_forks=4,
            max_replays=3, max_age_updates=0, fork_floor_min=6, fork_floor_max=30,
            fork_on_card_reward=True, max_snapshots_per_ep=2, fork_fresh_rng=fork_fresh_rng,
        )
        actor = Actor(
            [host], pol, tok, JobList(jobs),
            ActorConfig(mode="train", max_batch=8, min_group=1, max_wait_ms=0.1, report_interval=60.0),
            store=store, on_episode=recs.append, catalog=catalog,
            hard_case=hc_cfg, hard_case_seed=33, _hc_pool_factory=_mk_pool,
        )
        pool = _attach_fake_pool(actor, host, pools)
        actor.run(max_seconds=5.0)
        pol.close()
        return recs, actor.take_report(), ring, host, pool, actor

    # Case A: fork_fresh_rng=True -> distinct fresh MODE_RESAMPLE seeds on depth-2 replays
    recs, rep, ring, host, pool, actor = _run_fork_case(fork_fresh_rng=True)
    fork_recs = [r for r in recs if r.ep_source == "hard_fork"]
    norm_recs = [r for r in recs if r.ep_source == "normal"]
    assert len(norm_recs) == 3
    assert len(fork_recs) == 3  # exactly max_replays=3 replays of the 1 committed loss snapshot!
    assert all(r.fork_floor == 12 and r.decisions == 3 for r in fork_recs)
    # Replays 1 & 2 are depth-2 forks (child_results[1]=LOSS, child_results[2]=WIN);
    # Replay 3 promotes the depth-1 parked snapshot directly (child_results[0]=WIN).
    assert [r.result for r in fork_recs] == ["loss", "win", "win"]

    # Depth-1 capture used GAME_FLAGS (FLAG_GAME | FLAG_DIE_WITH_PARENT == 3)
    d1_loss = host.depth1_forks[0]
    assert d1_loss["flags"] == GAME_FLAGS and d1_loss["mode"] == MODE_RESAMPLE
    # Replays 1 & 2 used depth-2 nested CmdFork with FLAG_GAME (1) WITHOUT FLAG_DIE_WITH_PARENT!
    # Replay 3 promoted depth-1 directly (no 3rd depth-2 fork!)
    assert len(host.depth2_forks) == 2
    for d2 in host.depth2_forks:
        assert d2["flags"] == FLAG_GAME and (d2["flags"] & FLAG_DIE_WITH_PARENT) == 0
        assert d2["mode"] == MODE_RESAMPLE and d2["floor"] == 12
    assert len({d1_loss["seed"], host.depth2_forks[0]["seed"], host.depth2_forks[1]["seed"]}) == 3

    # Telemetry & cleanup
    hc_rep = rep["hard_case"]
    assert hc_rep["snapshots_committed"] == 1
    assert hc_rep["fork_replays_started"] == 3
    assert hc_rep["evicted_max_replays"] == 1
    assert hc_rep["hard_fork_wins"] == 2 and hc_rep["hard_fork_losses"] == 1
    assert hc_rep["fork_bank_size"] == 0 and hc_rep["pending_forks"] == 0
    assert pool.closed and actor._hc is not None and len(actor._hc.free) == len(actor._hc.slots)

    # PPO Segments emitted into RolloutStore (using main stats, NOT gym_stats) and valid for Learner.update!
    assert actor.store is not None
    assert actor.store.stats.wins >= 2 and actor.store.gym_stats.episodes == 0
    segs = ring.take(ring.n_samples, timeout=0.1)
    assert segs is not None and len(segs) >= 6  # 3 normal + 3 hard_fork
    hc_env_ids = {r.env for r in fork_recs}
    fork_segs = [s for s in segs if s.meta.env_id in hc_env_ids]
    assert len(fork_segs) == 3
    assert all(len(s) == 3 and s.win_mask.all() for s in fork_segs)

    ppo = PPOConfig(
        epochs=1, minibatch=8, micro_batch=8,
        gae=GAEConfig(gamma=1.0, lam=0.99, macro_micro=True, lam_macro=0.99, lam_micro=0.99),
    )
    learner = Learner(SpireNet(tok.layout, TINY, catalog), tok, ppo, device=torch.device("cpu"),
                      fast=False, graphs=False)
    m = learner.update(segs)
    assert np.isfinite(m["loss_pi"]) and np.isfinite(m["loss_v"])

    # Case B: fork_fresh_rng=False (CRN) -> nested depth-2 replays reuse the snapshot's exact snap_seed
    recs_crn, _, _, host_crn, _, _ = _run_fork_case(fork_fresh_rng=False)
    assert len([r for r in recs_crn if r.ep_source == "hard_fork"]) == 3
    assert len(host_crn.depth2_forks) == 2
    snap_seed = host_crn.depth1_forks[0]["seed"]
    assert all(d2["seed"] == snap_seed for d2 in host_crn.depth2_forks)


def test_actor_midrun_fork_refusals_and_stale_expiry(synth_vc: tuple[Vocab, Catalog]) -> None:
    """Capture refusal, nested fork refusal, and max_age_updates expiry recover cleanly with zero slot leaks."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig())
    pools: list[_FakeHcPool] = []

    def _mk_pool(path: str, put: Any, *, backlog: int = 64) -> _FakeHcPool:
        p = _FakeHcPool(path, put, backlog=backlog)
        pools.append(p)
        return p

    # Ep 1: LOSS with capture refused -> parent still completes normally, fork_failures += 1, nothing committed
    # Ep 2: LOSS with capture accepted -> committed; next replay attempts nested fork -> refused -> owner wakes & runs Ep 3
    host = _ScriptedMidRunHost(
        vocab,
        parent_results=[Result.LOSS, Result.LOSS, Result.WIN, Result.WIN],
        child_results=[Result.WIN],
        refuse_capture_once=True,
        refuse_nested_once=True,
    )
    ring = SegmentRing(capacity_samples=50_000)
    store = RolloutStore(ring.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32),
                         rewards=RewardConfig(gamma=1.0))
    pol = UniformPolicy(seed=3)
    pol.version = 10
    rng = np.random.default_rng(55)
    jobs = [EpisodeJob((2,), "SILENT", 10, random_seed(rng)) for _ in range(4)]
    recs: list[EpisodeRecord] = []

    def _on_ep(r: EpisodeRecord) -> None:
        recs.append(r)
        # After Ep 3 completes (following nested fork refusal on Ep 2's snapshot), jump policy version past max_age=5
        if len(recs) == 3:
            pol.version = 100

    actor = Actor(
        [host], pol, tok, JobList(jobs),
        ActorConfig(mode="train", max_batch=4, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store, on_episode=_on_ep, catalog=catalog,
        hard_case=HardCaseConfig(mode="midrun_fork", p_hard=0.99, fork_bank_size=4, max_pending_forks=4,
                                 max_replays=3, max_age_updates=5),
        hard_case_seed=41, _hc_pool_factory=_mk_pool,
    )
    pool = _attach_fake_pool(actor, host, pools)
    actor.run(max_seconds=5.0)
    rep = actor.take_report()["hard_case"]

    assert len([r for r in recs if r.ep_source == "normal"]) == 4
    assert rep["fork_failures"] == 2  # 1 capture refusal + 1 nested fork refusal
    assert rep["evicted_stale"] >= 1  # banked snapshot expired after policy.version jumped to 100
    assert rep["fork_bank_size"] == 0 and rep["pending_forks"] == 0
    assert pool.closed and actor._hc is not None and len(actor._hc.free) == len(actor._hc.slots)


def test_actor_mixed_mode_end_to_end(synth_vc: tuple[Vocab, Catalog]) -> None:
    """Mixed mode replays both lost seeds (hard_seed) and mid-run snapshots (hard_fork) cleanly."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig())
    pools: list[_FakeHcPool] = []

    def _mk_pool(path: str, put: Any, *, backlog: int = 64) -> _FakeHcPool:
        p = _FakeHcPool(path, put, backlog=backlog)
        pools.append(p)
        return p

    # Alternate normal losses and wins so both pools stay fed
    host = _ScriptedMidRunHost(vocab, parent_results=[Result.LOSS, Result.LOSS, Result.WIN],
                               child_results=[Result.WIN, Result.LOSS])
    ring = SegmentRing(capacity_samples=100_000)
    store = RolloutStore(ring.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32),
                         rewards=RewardConfig(gamma=1.0))
    rng = np.random.default_rng(101)
    jobs = [EpisodeJob((2,), "SILENT", 10, random_seed(rng)) for _ in range(16)]
    recs: list[EpisodeRecord] = []
    actor = Actor(
        [host], UniformPolicy(seed=9), tok, JobList(jobs),
        ActorConfig(mode="train", max_batch=8, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store, on_episode=recs.append, catalog=catalog,
        hard_case=HardCaseConfig(mode="mixed", p_hard=0.8, p_fork=0.5, pool_size=32, fork_bank_size=4,
                                 max_pending_forks=4, max_replays=2, max_age_updates=0),
        hard_case_seed=61, _hc_pool_factory=_mk_pool,
    )
    pool = _attach_fake_pool(actor, host, pools)
    actor.run(max_seconds=5.0)
    rep = actor.take_report()["hard_case"]

    sources = {r.ep_source for r in recs}
    assert sources == {"normal", "hard_seed", "hard_fork"}
    assert rep["seed_replays_started"] > 0 and rep["fork_replays_started"] > 0
    assert rep["replays_started"] == rep["seed_replays_started"] + rep["fork_replays_started"]
    assert rep["decisions_normal"] > 0 and rep["decisions_hard_seed"] > 0 and rep["decisions_hard_fork"] > 0
    assert pool.closed and actor._hc is not None and len(actor._hc.free) == len(actor._hc.slots)


# =========================================================================== 6. Aggregator telemetry & uncontaminated normal outcomes


def _fake_actor_report(slot: int, decisions: int, hc: dict[str, Any] | None = None) -> dict[str, Any]:
    rep: dict[str, Any] = {
        "slot": slot, "seconds": 5.0, "decisions": decisions,
        "stage_ns": {"wait": 1000, "other": 1000},
        "counters": {
            "card_offer_reopens": 0, "cycle_ban_decisions": 0, "cycle_ban_all_banned": 0,
            "cycle_ban_capacity_hits": 0, "combat_steps": 0, "combat_nonargmax": 0,
            "noncombat_steps": 0, "noncombat_nonargmax": 0,
        },
        "host": {}, "rollout": {"wins": 1, "losses": 1, "steps_released": decisions},
        "actions": ActionStats().take(),
        "actor_latency_ms": [1.0, 2.0], "host_latency_ms": [1.0, 2.0], "infer_ms": [1.0, 2.0],
        "batch_mean": 4.0, "version": 10, "envs_alive": 4, "envs": 4, "throttled_s": 0.0,
    }
    if hc is not None:
        rep["hard_case"] = hc
    return rep


def _ep_payload(result: str, *, ep_source: str = "", fork_floor: int = -1, decisions: int = 120) -> dict[str, Any]:
    rec = EpisodeRecord(
        lineup="SILENT", ascension=10, result=result, floor=48 if result == "win" else 20,
        act=2 if result == "win" else 1, room="Boss", in_combat=True, enemies=(),
        decisions=decisions, auto_steps=4, seed="AAAAAAAAAAAA", seed_id="", env=0,
        version_first=1, version_last=10, seconds=1.0, ep_source=ep_source, fork_floor=fork_floor,
    )
    return rec.as_dict()


def test_aggregator_hard_case_telemetry_isolation_and_resume(tmp_path: Path) -> None:
    # 1. OFF mode: no "hard_case" key in metrics.jsonl or train_state.json
    cfg_off = TrainConfig(run_name="agg_off", run_root=str(tmp_path))
    cfg_off.run_dir.mkdir(parents=True, exist_ok=True)
    m_off = MetricsWriter(cfg_off.run_dir / "metrics.jsonl")
    e_off = JsonlWriter(cfg_off.run_dir / "episodes.jsonl")
    err_off = JsonlWriter(cfg_off.run_dir / "errors.jsonl")
    agg_off = Aggregator(cfg_off, m_off, e_off, err_off, {})
    agg_off.handle("episode", 0, _ep_payload("win"))
    agg_off.handle("actor", 0, _fake_actor_report(0, 120))
    agg_off.emit_train(5.0)
    agg_off.write_state()
    m_off.close(); e_off.close(); err_off.close()
    row_off = list(read_jsonl(cfg_off.run_dir / "metrics.jsonl"))[-1]
    assert "hard_case" not in row_off
    state_off = json.loads((cfg_off.run_dir / "train_state.json").read_text(encoding="utf-8"))
    assert "hard_case" not in state_off

    # 2. ON mode: normal outcomes STRICTLY uncontaminated; separate breakdown & resume persistence
    cfg_on = TrainConfig(
        run_name="agg_on", run_root=str(tmp_path),
        hard_case=HardCaseConfig(mode="mixed", p_hard=0.5),
    )
    cfg_on.run_dir.mkdir(parents=True, exist_ok=True)
    m_on = MetricsWriter(cfg_on.run_dir / "metrics.jsonl")
    e_on = JsonlWriter(cfg_on.run_dir / "episodes.jsonl")
    err_on = JsonlWriter(cfg_on.run_dir / "errors.jsonl")
    agg = Aggregator(cfg_on, m_on, e_on, err_on, {})

    # Feed 2 normal wins + 2 normal losses (50% normal WR, decisions=200)
    for _ in range(2):
        agg.handle("episode", 0, _ep_payload("win", ep_source="normal", decisions=200))
        agg.handle("episode", 0, _ep_payload("loss", ep_source="normal", decisions=100))
    # Feed 1 hard_seed win + 3 hard_seed losses (25% hard_seed WR)
    agg.handle("episode", 0, _ep_payload("win", ep_source="hard_seed", decisions=180))
    for _ in range(3):
        agg.handle("episode", 1, _ep_payload("loss", ep_source="hard_seed", decisions=90))
    # Feed 3 hard_fork wins + 1 hard_fork loss (75% hard_fork WR, short decisions=40 at floors 12,16,20,24)
    for fl in (12, 16, 20):
        agg.handle("episode", 0, _ep_payload("win", ep_source="hard_fork", fork_floor=fl, decisions=40))
    agg.handle("episode", 1, _ep_payload("loss", ep_source="hard_fork", fork_floor=24, decisions=30))

    # Actor reports from 2 slots
    agg.handle("actor", 0, _fake_actor_report(0, 500, {
        "pool_size": 120, "fork_bank_size": 3, "pending_forks": 2,
        "replays_started": 5, "seed_replays_started": 3, "fork_replays_started": 2,
        "evicted_max_replays": 2, "evicted_stale": 1, "evicted_capacity": 0, "excluded_blocked": 0,
        "snapshots_captured": 6, "snapshots_committed": 3, "snapshots_discarded": 3, "fork_failures": 0,
        "decisions_normal": 300, "decisions_hard_seed": 120, "decisions_hard_fork": 80,
    }))
    agg.handle("actor", 1, _fake_actor_report(1, 400, {
        "pool_size": 80, "fork_bank_size": 2, "pending_forks": 1,
        "replays_started": 3, "seed_replays_started": 1, "fork_replays_started": 2,
        "evicted_max_replays": 1, "evicted_stale": 2, "evicted_capacity": 1, "excluded_blocked": 0,
        "snapshots_captured": 4, "snapshots_committed": 2, "snapshots_discarded": 2, "fork_failures": 1,
        "decisions_normal": 200, "decisions_hard_seed": 100, "decisions_hard_fork": 100,
    }))
    agg.emit_train(5.0)
    agg.write_state()
    m_on.close(); e_on.close(); err_on.close()

    row = list(read_jsonl(cfg_on.run_dir / "metrics.jsonl"))[-1]
    # Normal outcomes tracker ONLY saw the 4 normal games (2W / 2L = 0.50), ZERO contamination from 8 hard-case games!
    assert row["outcomes"]["SILENT|A10"]["n"] == 4
    assert row["outcomes"]["SILENT|A10"]["wins"] == 2
    assert row["outcomes"]["SILENT|A10"]["win_rate"] == pytest.approx(0.5)
    # win_episode_decisions excludes short 40-step hard_fork wins (min win length must be >= 180)
    assert row["win_episode_decisions"]["p50"] >= 180

    hc = row["hard_case"]
    assert hc["normal_wins"] == 2 and hc["normal_losses"] == 2 and hc["normal_wr"] == pytest.approx(0.5)
    assert hc["hard_seed_wins"] == 1 and hc["hard_seed_losses"] == 3 and hc["hard_seed_wr"] == pytest.approx(0.25)
    assert hc["hard_fork_wins"] == 3 and hc["hard_fork_losses"] == 1 and hc["hard_fork_wr"] == pytest.approx(0.75)
    assert hc["hard_fork_floor_mean"] == pytest.approx(18.0)
    assert hc["pool_size"] == 200 and hc["fork_bank_size"] == 5 and hc["pending_forks"] == 3
    assert hc["replays_started"] == 8 and hc["evicted_max_replays"] == 3 and hc["evicted_stale"] == 3
    assert hc["totals"]["normal_wins"] == 2 and hc["totals"]["hard_fork_wins"] == 3
    assert hc["totals"]["replays_started"] == 8

    # Resume from saved train_state.json preserves cumulative totals cleanly
    saved_state = json.loads((cfg_on.run_dir / "train_state.json").read_text(encoding="utf-8"))
    assert saved_state["hard_case"]["replays_started"] == 8
    m_res = MetricsWriter(cfg_on.run_dir / "metrics_res.jsonl")
    e_res = JsonlWriter(cfg_on.run_dir / "episodes_res.jsonl")
    err_res = JsonlWriter(cfg_on.run_dir / "errors_res.jsonl")
    agg2 = Aggregator(cfg_on, m_res, e_res, err_res, saved_state)
    agg2.handle("episode", 0, _ep_payload("win", ep_source="hard_seed"))
    agg2.emit_train(5.0)
    m_res.close(); e_res.close(); err_res.close()
    row2 = list(read_jsonl(cfg_on.run_dir / "metrics_res.jsonl"))[-1]
    assert row2["hard_case"]["hard_seed_wins"] == 1  # interval
    assert row2["hard_case"]["totals"]["hard_seed_wins"] == 2  # resumed cumulative (1 + 1)
    assert row2["hard_case"]["totals"]["replays_started"] == 8


def test_hard_case_free_plan_only_mixed(synth_vc: tuple[Vocab, Catalog], tmp_path: Path) -> None:
    """free_plan_only=True admits/captures ONLY pure free-mode (plan_id==0) losses and forces plan_id=0 on replays."""
    from spire.plans import PlanConfig, PlanLibrary

    vocab, catalog = synth_vc
    # 1. Config roundtrip: default False omitted; True preserved
    cfg_false = TrainConfig(run_name="fp_false", hard_case=HardCaseConfig(mode="mixed", p_hard=0.5))
    d_false = config_dict(cfg_false)
    assert "free_plan_only" not in d_false["hard_case"]
    assert build(TrainConfig, d_false).hard_case.free_plan_only is False

    cfg_true = TrainConfig(run_name="fp_true", hard_case=HardCaseConfig(mode="mixed", p_hard=0.5, free_plan_only=True))
    d_true = config_dict(cfg_true)
    assert d_true["hard_case"]["free_plan_only"] is True
    assert build(TrainConfig, d_true).hard_case.free_plan_only is True

    # Build a minimal 1-plan ban PlanLibrary for SILENT (character matching _ScriptedMidRunHost)
    from spire.mechanics import draftable_card_pools
    silent_cid = vocab.id("character", "SILENT")
    draft_ids = [int(x) for x in draftable_card_pools(vocab, catalog)[silent_cid][:4]]
    card_names = [vocab["card"].entries[cid] for cid in draft_ids]
    plan_file = tmp_path / "ban_plan.json"
    plan_file.write_text(json.dumps({
        "character": "SILENT",
        "plans": [{"id": 1, "name": "ban_one", "mode": "ban", "weight": 1.0, "include_cards": card_names}],
    }), encoding="utf-8")
    plan_lib = PlanLibrary.load(plan_file, vocab, catalog)
    tok = Tokenizer(vocab, TokenizerConfig(cycle_ban=True))

    # 2. Pure ban normal episodes (p_free=0.0): ZERO seeds admitted, ZERO snapshots captured, ZERO replays!
    pools_ban: list[_FakeHcPool] = []

    def _mk_pool_ban(path: str, put: Any, *, backlog: int = 64) -> _FakeHcPool:
        p = _FakeHcPool(path, put, backlog=backlog)
        pools_ban.append(p)
        return p

    host_ban = _ScriptedMidRunHost(vocab, parent_results=[Result.LOSS] * 6, child_results=[Result.WIN])
    ring_ban = SegmentRing(capacity_samples=50_000)
    store_ban = RolloutStore(ring_ban.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32),
                             rewards=RewardConfig(gamma=1.0))
    rng = np.random.default_rng(123)
    jobs_ban = [EpisodeJob((silent_cid,), "SILENT", 10, random_seed(rng)) for _ in range(6)]
    recs_ban: list[EpisodeRecord] = []
    actor_ban = Actor(
        [host_ban], UniformPolicy(seed=5), tok, JobList(jobs_ban),
        ActorConfig(mode="train", max_batch=8, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store_ban, on_episode=recs_ban.append, catalog=catalog,
        plans=PlanConfig(file=str(plan_file), p_free=0.0, p_pivot=0.0, seed=7), plan_library=plan_lib,
        hard_case=HardCaseConfig(mode="mixed", p_hard=0.9, p_fork=0.5, pool_size=32, fork_bank_size=4,
                                 max_pending_forks=4, max_replays=2, max_age_updates=0, free_plan_only=True),
        hard_case_seed=11, _hc_pool_factory=_mk_pool_ban,
    )
    _attach_fake_pool(actor_ban, host_ban, pools_ban)
    actor_ban.run(max_seconds=5.0)
    rep_ban = actor_ban.take_report()["hard_case"]
    assert len(recs_ban) == 6
    assert all(r.ep_source == "normal" and r.plan_init == 1 and r.plan_final == 1 for r in recs_ban)
    assert rep_ban["snapshots_captured"] == 0 and rep_ban["snapshots_committed"] == 0
    assert rep_ban["pool_size"] == 0 and rep_ban["replays_started"] == 0
    assert len(host_ban.depth1_forks) == 0

    # 3. Mixed 25% free / 75% ban normal episodes + p_pivot=0.35 from free -> ban:
    #    - Normal episodes run BOTH plan_id==0 and plan_id==1 (ban preserved!)
    #    - ONLY pure free (plan_init==0 and plan_final==0) losses enter pool/bank
    #    - ALL hard_seed and hard_fork replays run fixed plan_init==0, plan_final==0, pivoted==False!
    pools_mix: list[_FakeHcPool] = []

    def _mk_pool_mix(path: str, put: Any, *, backlog: int = 64) -> _FakeHcPool:
        p = _FakeHcPool(path, put, backlog=backlog)
        pools_mix.append(p)
        return p

    host_mix = _ScriptedMidRunHost(vocab, parent_results=[Result.LOSS] * 40, child_results=[Result.WIN, Result.LOSS])
    ring_mix = SegmentRing(capacity_samples=200_000)
    store_mix = RolloutStore(ring_mix.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32),
                             rewards=RewardConfig(gamma=1.0))
    jobs_mix = [EpisodeJob((silent_cid,), "SILENT", 10, random_seed(rng)) for _ in range(40)]
    recs_mix: list[EpisodeRecord] = []
    actor_mix = Actor(
        [host_mix], UniformPolicy(seed=13), tok, JobList(jobs_mix),
        ActorConfig(mode="train", max_batch=8, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store_mix, on_episode=recs_mix.append, catalog=catalog,
        plans=PlanConfig(file=str(plan_file), p_free=0.25, p_pivot=0.35, pivot_floor_min=4,
                         pivot_floor_max=28, pivot_from_free=True, seed=17),
        plan_library=plan_lib,
        hard_case=HardCaseConfig(mode="mixed", p_hard=0.6, p_fork=0.5, pool_size=64, fork_bank_size=4,
                                 max_pending_forks=4, max_replays=2, max_age_updates=0, free_plan_only=True),
        hard_case_seed=23, _hc_pool_factory=_mk_pool_mix,
    )
    pool_mix = _attach_fake_pool(actor_mix, host_mix, pools_mix)
    actor_mix.run(max_seconds=5.0)
    rep_mix = actor_mix.take_report()["hard_case"]

    norm = [r for r in recs_mix if r.ep_source == "normal"]
    hseed = [r for r in recs_mix if r.ep_source == "hard_seed"]
    hfork = [r for r in recs_mix if r.ep_source == "hard_fork"]
    assert len(norm) == 40
    # Normal episodes still mix free (plan_init==0) and ban (plan_init==1)
    assert any(r.plan_init == 1 for r in norm) and any(r.plan_init == 0 for r in norm)
    # Both replay modes fired!
    assert len(hseed) > 0 and len(hfork) > 0
    # EVERY hard_seed and hard_fork replay ran strictly fixed free mode (plan_init=0, plan_final=0, pivoted=False)
    for r in hseed + hfork:
        assert r.plan_init == 0 and r.plan_final == 0 and not r.pivoted, r
    # Every replayed hard_seed must have come from a pure free-mode (plan_init==0 and plan_final==0) normal loss!
    pure_free_loss_seeds = {
        r.seed for r in norm if r.result == "loss" and r.plan_init == 0 and r.plan_final == 0
    }
    for r in hseed:
        assert r.seed in pure_free_loss_seeds, f"hard_seed {r.seed} came from non-free normal episode!"
    assert pool_mix.closed and actor_mix._hc is not None and len(actor_mix._hc.free) == len(actor_mix._hc.slots)
    assert rep_mix["fork_bank_size"] == 0 and rep_mix["pending_forks"] == 0


# =========================================================================== 7. Directive 2: Rare-State Fork (rare_fork)


def test_rare_fork_config_validation_and_roundtrip() -> None:
    """Rare-fork config defaults OFF (omitted from config_dict) and round-trips exact 0.2/0.1/0.2 split."""
    # Default OFF inside an active hard_case config: ZERO rare_* or loss_fork_prob keys in config_dict
    cfg_old = TrainConfig(run_name="hc_no_rare", hard_case=HardCaseConfig(mode="mixed", p_hard=0.5, p_fork=0.5))
    d_old = config_dict(cfg_old)
    assert not cfg_old.hard_case.uses_rare_forks
    assert cfg_old.hard_case.source_probs == pytest.approx((0.25, 0.25, 0.0))
    assert cfg_old.hard_case.slot_count(16) == 4 + 4 + 16
    for k in ("loss_fork_prob", "rare_fork_prob", "rare_fork_top_frac", "rare_fork_bank_size",
              "rare_window", "rare_min_samples"):
        assert k not in d_old["hard_case"]
    assert build(TrainConfig, d_old).hard_case == cfg_old.hard_case

    # Exact SILENT budget: normal=0.5, hard_seed=0.2, hard_fork=0.1, rare_fork=0.2 (top 20%)
    hc_rare = HardCaseConfig(
        mode="mixed",
        p_hard=0.5,
        loss_fork_prob=0.1,
        rare_fork_prob=0.2,
        rare_fork_top_frac=0.2,
        rare_fork_bank_size=4,
        rare_window=500,
        rare_min_samples=20,
        max_replays=3,
        fork_fresh_rng=True,
    )
    assert hc_rare.on and hc_rare.uses_seeds and hc_rare.uses_forks and hc_rare.uses_rare_forks
    assert hc_rare.source_probs == pytest.approx((0.2, 0.1, 0.2))
    assert hc_rare.slot_count(16) == 4 + 4 + 4 + 16
    cfg_rare = TrainConfig(run_name="silent_rare", hard_case=hc_rare)
    check_hard_case(cfg_rare)
    d_rare = config_dict(cfg_rare)
    assert d_rare["hard_case"]["loss_fork_prob"] == pytest.approx(0.1)
    assert d_rare["hard_case"]["rare_fork_prob"] == pytest.approx(0.2)
    assert d_rare["hard_case"]["rare_fork_top_frac"] == pytest.approx(0.2)
    assert build(TrainConfig, d_rare).hard_case == hc_rare

    # Also supports deriving loss_fork via p_fork when loss_fork_prob is unset (-1.0)
    hc_pf = HardCaseConfig(mode="mixed", p_hard=0.5, p_fork=1.0 / 3.0, rare_fork_prob=0.2, rare_fork_top_frac=0.2)
    assert hc_pf.source_probs == pytest.approx((0.2, 0.1, 0.2))

    # Pure rare-only midrun_fork mode (p_loss_fork == 0.0)
    hc_pure = HardCaseConfig(mode="midrun_fork", p_hard=0.2, rare_fork_prob=0.2, rare_fork_top_frac=0.2)
    assert hc_pure.source_probs == pytest.approx((0.0, 0.0, 0.2))

    # Invalid configs strictly rejected
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="mixed", p_hard=0.5, rare_fork_prob=0.2, rare_fork_top_frac=0.0)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="mixed", p_hard=0.5, rare_fork_prob=0.0, rare_fork_top_frac=0.2)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="seed_replay", p_hard=0.5, rare_fork_prob=0.2, rare_fork_top_frac=0.2)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="mixed", p_hard=0.5, loss_fork_prob=0.4, rare_fork_prob=0.2, rare_fork_top_frac=0.2)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="midrun_fork", p_hard=0.5, loss_fork_prob=0.1, rare_fork_prob=0.2, rare_fork_top_frac=0.2)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="mixed", p_hard=0.5, rare_fork_prob=0.2, rare_fork_top_frac=0.2,
                       rare_window=10, rare_min_samples=20)
    with pytest.raises(AssertionError):
        HardCaseConfig(mode="mixed", p_hard=0.5, rare_fork_prob=0.2, rare_fork_top_frac=0.2, rare_fork_bank_size=0)


def test_rarity_tracker_and_catalog_filter_unit(synth_vc: tuple[Vocab, Catalog]) -> None:
    """Catalog non-basic filter, frame item extraction, Laplace -log(p), per-act isolation & top-20% cutoff."""
    import math

    vocab, catalog = synth_vc
    nb = non_basic_card_ids_from_catalog(vocab, catalog)
    assert nb is not None and len(nb) > 0
    assert non_basic_card_ids_from_catalog(vocab, None) is None

    # Every included card has rarity not in Basic/Curse/Status; every Basic/Curse/Status card is excluded
    basic_ids: list[int] = []
    non_basic_ids: list[int] = []
    for cid in sorted(catalog.entries["card"]):
        if cid < 2:
            continue
        rarity = str((catalog.entry("card", cid, 0) or {}).get("rarity") or "")
        if rarity in ("Basic", "Curse", "Status"):
            assert cid not in nb
            basic_ids.append(cid)
        else:
            assert cid in nb
            non_basic_ids.append(cid)
    assert len(basic_ids) >= 2 and len(non_basic_ids) >= 10

    # Frame extraction: keeps non-basic Zone.DECK + ItemZone.OWNED relics; excludes Basic/Curse/Status & OFFER items
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = 5
    fb.glob[G.KIND] = int(Kind.CARD_REWARD)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ACT_INDEX] = 1
    fb.glob[G.TOTAL_FLOOR] = 20
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=2, hp=60, max_hp=70, alive=1, deck_count=10, private_visible=1)
    # Deck: 2 Basic/Curse/Status (must be ignored), 2 non-basic (one duplicated -> deduplicated), 1 OFFER card (ignored)
    fb.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=0, count=2, card_id=basic_ids[0], upgrade_level=0)
    fb.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=1, count=1, card_id=basic_ids[1], upgrade_level=0)
    fb.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=2, count=2, card_id=non_basic_ids[0], upgrade_level=0)
    fb.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=3, count=1, card_id=non_basic_ids[0], upgrade_level=1)
    fb.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=4, count=1, card_id=non_basic_ids[1], upgrade_level=0)
    fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=0, count=1, card_id=non_basic_ids[2], upgrade_level=0)
    # Relics: 2 OWNED, 1 OFFER (ignored)
    fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OWNED), pos=0, relic_id=5)
    fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OWNED), pos=1, relic_id=9)
    fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OFFER), pos=0, relic_id=12)
    fb.add(Table.ACTIONS, verb=int(Verb.SKIP), seat=0, src_table=-1, src_row=-1)
    frame = parse_frame(fb.build(hashes=False))
    act, extracted_cards, extracted_relics = extract_snapshot_items(frame, nb)
    assert act == 1
    assert extracted_cards == tuple(sorted((non_basic_ids[0], non_basic_ids[1])))
    assert extracted_relics == (5, 9)

    # Analytical Laplace-smoothed -log(prevalence_act(item)) verification
    tr = RarityTracker(window=50, top_frac=0.20, min_samples=10)
    # Feed 10 common snapshots in Act 0: cards (10, 11), relic (5,)
    for i in range(10):
        sc, is_rare = tr.score_and_record(0, (10, 11), (5,))
        expected = -math.log((i + 1.0) / (i + 2.0))
        assert sc == pytest.approx(expected, rel=1e-12)
        assert not is_rare  # still in warmup (prior n < 10)
    assert tr.act_count(0) == 10
    assert tr.prevalence(0, card_id=10) == pytest.approx(11.0 / 12.0)
    assert tr.prevalence(0, card_id=99) == pytest.approx(1.0 / 12.0)

    # Same common deck after warmup -> low score, NOT rare
    sc_common, rare_common = tr.score_and_record(0, (10, 11), (5,))
    assert sc_common == pytest.approx(-math.log(11.0 / 12.0), rel=1e-12)
    assert not rare_common

    # Rare deck in Act 0: 1 common card (count=11), 1 unseen card (count=0), 1 unseen relic (count=0)
    # Prior n == 11 -> denom == 13
    expected_rare = (-math.log(12.0 / 13.0) - math.log(1.0 / 13.0) - math.log(1.0 / 13.0)) / 3.0
    sc_rare, is_rare_flag = tr.score_and_record(0, (10, 99), (88,))
    assert sc_rare == pytest.approx(expected_rare, rel=1e-12)
    assert sc_rare > sc_common * 5.0
    assert is_rare_flag

    # Per-act isolation: cards (10, 11) + relic (5,) are ultra-common in Act 0, yet completely unseen in Act 1!
    assert tr.act_count(1) == 0
    assert tr.prevalence(1, card_id=10) == pytest.approx(0.5)
    sc_act1 = tr.score(1, (10, 11), (5,))
    assert sc_act1 == pytest.approx(-math.log(0.5), rel=1e-12)
    assert sc_act1 > tr.score(0, (10, 11), (5,))

    # Sliding window eviction: window=5 drops oldest items cleanly
    tr_win = RarityTracker(window=5, top_frac=0.20, min_samples=3)
    tr_win.score_and_record(0, (77,), (44,))
    assert tr_win.prevalence(0, card_id=77) == pytest.approx(2.0 / 3.0)
    for _ in range(5):
        tr_win.score_and_record(0, (10,), (5,))
    # Card 77 & relic 44 evicted from the 5-snapshot window -> count back to 0!
    assert tr_win.prevalence(0, card_id=77) == pytest.approx(1.0 / 7.0)
    assert tr_win.prevalence(0, relic_id=44) == pytest.approx(1.0 / 7.0)

    # All-identical full window never falsely admits common decks
    for _ in range(10):
        _, flag = tr_win.score_and_record(0, (10,), (5,))
        assert not flag
    # First rare item breaks out immediately
    _, rare_break = tr_win.score_and_record(0, (77,), (44,))
    assert rare_break

    # Realistic random stream: top-20% admission rate converges closely to ~20%
    rng = np.random.default_rng(2026)
    tr_dist = RarityTracker(window=200, top_frac=0.20, min_samples=20)
    # Zipf-like weights over 60 cards and 30 relics
    card_pool = np.arange(2, 62)
    card_p = 1.0 / (np.arange(1, 61) ** 1.15)
    card_p /= card_p.sum()
    relic_pool = np.arange(2, 32)
    relic_p = 1.0 / (np.arange(1, 31) ** 1.15)
    relic_p /= relic_p.sum()
    admitted = 0
    eval_n = 0
    for step in range(450):
        cs = rng.choice(card_pool, size=5, replace=False, p=card_p).tolist()
        rs = rng.choice(relic_pool, size=2, replace=False, p=relic_p).tolist()
        _, ok = tr_dist.score_and_record(0, cs, rs)
        if step >= 150:
            eval_n += 1
            admitted += int(ok)
    rate = admitted / eval_n
    assert 0.14 <= rate <= 0.26, f"expected ~20% rare admission rate, got {rate:.3f}"


def test_actor_rare_fork_end_to_end(synth_vc: tuple[Vocab, Catalog]) -> None:
    """End-to-end Actor test: rare won snapshots commit & replay as rare_fork, common wins discard,
    eval-panel seeds blocked, losses still feed hard_seed & hard_fork, exact 0.5/0.2/0.1/0.2 shares,
    zero slot leaks, and valid PPO update."""
    vocab, catalog = synth_vc
    nb = non_basic_card_ids_from_catalog(vocab, catalog)
    assert nb is not None
    nb_sorted = sorted(nb)
    common_deck = tuple(nb_sorted[:3])
    common_relics = (2, 3)
    rare_deck = tuple(nb_sorted[20:24])
    rare_relics = (40, 41)

    tok = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, commit_select=True))
    torch.manual_seed(23)
    net = SpireNet(tok.layout, TINY, catalog)

    # --- Part A: Warmup common wins -> discard; rare win -> commit & replay 3x; eval rare win -> blocked; loss -> hard_fork/hard_seed
    pools: list[_FakeHcPool] = []

    def _mk_pool(path: str, put: Any, *, backlog: int = 64) -> _FakeHcPool:
        p = _FakeHcPool(path, put, backlog=backlog)
        pools.append(p)
        return p

    rng = np.random.default_rng(314)
    eval_seed = "EVALRARE0001"
    # 16 normal jobs:
    #   0..9   (10): common WIN (warmup min_samples=10 -> all discarded)
    #   10     (1) : common WIN (post-warmup, low rarity -> MUST discard!)
    #   11     (1) : EVAL PANEL rare WIN (high rarity, eval seed -> MUST block!)
    #   12     (1) : rare WIN (high rarity -> MUST commit to rare_fork_bank & replay max_replays=3x!)
    #   13     (1) : common LOSS (MUST commit to seed_pool + fork_bank -> hard_seed + hard_fork!)
    #   14..15 (2) : common WIN (drive replays to completion)
    jobs: list[EpisodeJob] = []
    for idx in range(16):
        s = eval_seed if idx == 11 else random_seed(rng)
        jobs.append(EpisodeJob((2,), "SILENT", 10, s))

    rare_win_wire = seed_to_wire(jobs[12].seed or "")
    eval_wire = seed_to_wire(eval_seed)
    loss_wire = seed_to_wire(jobs[13].seed or "")

    parent_results: list[Result] = []
    for idx in range(16):
        parent_results.append(Result.LOSS if idx == 13 else Result.WIN)

    def _items_fn(_ep0: int, wire: int | None) -> tuple[tuple[int, ...], tuple[int, ...], int]:
        if wire in (rare_win_wire, eval_wire):
            return rare_deck, rare_relics, 0
        return common_deck, common_relics, 0

    host = _ScriptedMidRunHost(
        vocab,
        parent_results=parent_results,
        child_results=[Result.WIN, Result.LOSS, Result.WIN],
        snap_items_fn=_items_fn,
    )
    # Override parent outcome lookup by wire seed so replayed hard_seed episodes also stay clean
    orig_send = host._send

    def _send_by_wire(message: bytes) -> None:
        body = message[4:]
        _, cmd_type = struct.unpack_from("<2i", body, 0)
        if cmd_type == 1:
            wire = None if host.episode is None else host.episode.seed
            res = Result.LOSS if wire == loss_wire else Result.WIN
            host.parent_results = [res]
        orig_send(message)

    host._send = _send_by_wire  # type: ignore[method-assign]

    ring = SegmentRing(capacity_samples=100_000)
    store = RolloutStore(ring.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=64),
                         rewards=RewardConfig(gamma=1.0), beh_temp=True)
    pol = TorchPolicy(net, tok, mode="sample", use_graphs=False, seed=41)
    recs: list[EpisodeRecord] = []
    hc_cfg = HardCaseConfig(
        mode="mixed", p_hard=0.95, loss_fork_prob=0.25, rare_fork_prob=0.35, rare_fork_top_frac=0.20,
        pool_size=32, fork_bank_size=4, rare_fork_bank_size=4, max_pending_forks=4,
        max_replays=3, max_age_updates=0, rare_window=100, rare_min_samples=10,
        fork_floor_min=6, fork_floor_max=30, fork_on_card_reward=True, fork_fresh_rng=True,
    )
    actor = Actor(
        [host], pol, tok, JobList(jobs),
        ActorConfig(mode="train", max_batch=8, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store, on_episode=recs.append, catalog=catalog,
        hard_case=hc_cfg, hard_case_seed=53, hard_case_exclude=frozenset({eval_seed}),
        _hc_pool_factory=_mk_pool,
    )
    pool = _attach_fake_pool(actor, host, pools)
    actor.run(max_seconds=25.0)
    pol.close()
    rep = actor.take_report()["hard_case"]

    norm_recs = [r for r in recs if r.ep_source == "normal"]
    rare_recs = [r for r in recs if r.ep_source == "rare_fork"]
    hfork_recs = [r for r in recs if r.ep_source == "hard_fork"]
    hseed_recs = [r for r in recs if r.ep_source == "hard_seed"]

    assert len(norm_recs) == 16
    # Exactly 1 rare won snapshot committed & replayed max_replays=3 times!
    assert rep["rare_snapshots_committed"] == 1
    assert rep["rare_fork_replays_started"] == 3
    assert len(rare_recs) == 3
    assert all(r.fork_floor == 12 and r.seed == jobs[12].seed and r.decisions == 3 for r in rare_recs)
    # Loss snapshot & lost seed ALSO replayed!
    assert rep["snapshots_committed"] == 1
    assert len(hfork_recs) > 0 and len(hseed_recs) > 0
    # Eval-panel seed NEVER captured or replayed in ANY source!
    assert all(r.seed != eval_seed for r in rare_recs + hfork_recs + hseed_recs)
    # Common wins (10 warmup + 1 post-warmup + 2 tail = 13) all discarded!
    assert rep["snapshots_discarded"] == 13
    # Telemetry consistency
    assert rep["replays_started"] == (
        rep["seed_replays_started"] + rep["fork_replays_started"] + rep["rare_fork_replays_started"]
    )
    assert rep["rare_fork_wins"] + rep["rare_fork_losses"] == 3
    assert rep["decisions_rare_fork"] == 9
    assert rep["rare_score_mean"] is not None and rep["rare_score_mean"] > 0.0
    assert rep["rare_threshold_mean"] is not None and rep["rare_threshold_mean"] > 0.0
    # Zero slot leaks on stop
    assert rep["fork_bank_size"] == 0 and rep["rare_fork_bank_size"] == 0 and rep["pending_forks"] == 0
    assert pool.closed and actor._hc is not None and len(actor._hc.free) == len(actor._hc.slots)
    # Depth-2 nested forks used FLAG_GAME without FLAG_DIE_WITH_PARENT and fresh RNG seeds
    assert len(host.depth2_forks) >= 2
    for d2 in host.depth2_forks:
        assert d2["flags"] == FLAG_GAME and (d2["flags"] & FLAG_DIE_WITH_PARENT) == 0 and d2["mode"] == MODE_RESAMPLE
    assert len({d2["seed"] for d2 in host.depth2_forks}) == len(host.depth2_forks)
    # Segments from rare_fork feed PPO Learner.update cleanly
    segs = ring.take(ring.n_samples, timeout=0.1)
    assert segs is not None and len(segs) >= 16 + 3
    ppo = PPOConfig(
        epochs=1, minibatch=8, micro_batch=8,
        gae=GAEConfig(gamma=1.0, lam=0.99, macro_micro=True, lam_macro=0.99, lam_micro=0.99),
    )
    learner = Learner(SpireNet(tok.layout, TINY, catalog), tok, ppo, device=torch.device("cpu"),
                      fast=False, graphs=False)
    m = learner.update(segs)
    assert np.isfinite(m["loss_pi"]) and np.isfinite(m["loss_v"])

    # --- Part B: Steady-state 0.5 / 0.2 / 0.1 / 0.2 share verification across all 4 sources
    pools_b: list[_FakeHcPool] = []

    def _mk_pool_b(path: str, put: Any, *, backlog: int = 64) -> _FakeHcPool:
        p = _FakeHcPool(path, put, backlog=backlog)
        pools_b.append(p)
        return p

    # 300 normal jobs: after 15 common warmup wins, cycle [LOSS, common WIN, diverse rare WIN]
    # Each rare win holds a distinct rare card+relic combo so genuine item rarity stays high (< 5% prevalence)!
    jobs_b = [EpisodeJob((2,), "SILENT", 10, random_seed(rng)) for _ in range(300)]
    loss_wires_b: set[int] = set()
    rare_items_b: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    rare_pool_cards = nb_sorted[20:]
    rare_idx = 0
    for idx, jb in enumerate(jobs_b):
        w = seed_to_wire(jb.seed or "")
        if idx >= 15:
            if idx % 3 == 0:
                loss_wires_b.add(w)
            elif idx % 3 == 1:
                c0 = rare_pool_cards[(rare_idx * 3) % len(rare_pool_cards)]
                c1 = rare_pool_cards[(rare_idx * 3 + 1) % len(rare_pool_cards)]
                c2 = rare_pool_cards[(rare_idx * 3 + 2) % len(rare_pool_cards)]
                r0 = 30 + ((rare_idx * 2) % 240)
                r1 = 30 + ((rare_idx * 2 + 1) % 240)
                rare_items_b[w] = ((c0, c1, c2), (r0, r1))
                rare_idx += 1

    def _items_b(_ep0: int, wire: int | None) -> tuple[tuple[int, ...], tuple[int, ...], int]:
        if wire is not None and wire in rare_items_b:
            dc, rl = rare_items_b[wire]
            return dc, rl, 0
        return common_deck, common_relics, 0

    host_b = _ScriptedMidRunHost(vocab, parent_results=[Result.WIN], child_results=[Result.WIN, Result.LOSS],
                                 snap_items_fn=_items_b, host_pid=6100)
    orig_send_b = host_b._send

    def _send_b(message: bytes) -> None:
        body = message[4:]
        _, cmd_type = struct.unpack_from("<2i", body, 0)
        if cmd_type == 1:
            w = None if host_b.episode is None else host_b.episode.seed
            host_b.parent_results = [Result.LOSS if w in loss_wires_b else Result.WIN]
        orig_send_b(message)

    host_b._send = _send_b  # type: ignore[method-assign]

    ring_b = SegmentRing(capacity_samples=500_000)
    store_b = RolloutStore(ring_b.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=64),
                           rewards=RewardConfig(gamma=1.0))
    recs_b: list[EpisodeRecord] = []
    hc_rare = HardCaseConfig(
        mode="mixed", p_hard=0.5, loss_fork_prob=0.1, rare_fork_prob=0.2, rare_fork_top_frac=0.2,
        pool_size=256, fork_bank_size=4, rare_fork_bank_size=4, max_pending_forks=4,
        max_replays=3, max_age_updates=0, rare_window=200, rare_min_samples=15,
    )
    actor_b = Actor(
        [host_b], UniformPolicy(seed=17), tok, JobList(jobs_b),
        ActorConfig(mode="train", max_batch=8, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store_b, on_episode=recs_b.append, catalog=catalog,
        hard_case=hc_rare, hard_case_seed=71, _hc_pool_factory=_mk_pool_b,
    )
    pool_b = _attach_fake_pool(actor_b, host_b, pools_b)
    actor_b.run(max_seconds=10.0)
    # Check post-warmup empirical shares (skip first 40 episodes during initial bank fill)
    post = recs_b[40:]
    n_post = len(post)
    assert n_post >= 250
    s_norm = sum(r.ep_source == "normal" for r in post) / n_post
    s_seed = sum(r.ep_source == "hard_seed" for r in post) / n_post
    s_hfk = sum(r.ep_source == "hard_fork" for r in post) / n_post
    s_rfk = sum(r.ep_source == "rare_fork" for r in post) / n_post
    assert 0.40 <= s_norm <= 0.60, f"expected ~0.50 normal, got {s_norm:.3f}"
    assert 0.12 <= s_seed <= 0.28, f"expected ~0.20 hard_seed, got {s_seed:.3f}"
    assert 0.04 <= s_hfk <= 0.17, f"expected ~0.10 hard_fork, got {s_hfk:.3f}"
    assert 0.12 <= s_rfk <= 0.28, f"expected ~0.20 rare_fork, got {s_rfk:.3f}"
    assert pool_b.closed and actor_b._hc is not None and len(actor_b._hc.free) == len(actor_b._hc.slots)

    # --- Part C: Pure rare-only mode (p_loss_fork == 0.0) skips CmdFork on non-rare snapshots
    pools_c: list[_FakeHcPool] = []

    def _mk_pool_c(path: str, put: Any, *, backlog: int = 64) -> _FakeHcPool:
        p = _FakeHcPool(path, put, backlog=backlog)
        pools_c.append(p)
        return p

    jobs_c = [EpisodeJob((2,), "SILENT", 10, random_seed(rng)) for _ in range(14)]
    rare_c_wire = seed_to_wire(jobs_c[11].seed or "")
    host_c = _ScriptedMidRunHost(
        vocab, parent_results=[Result.WIN], child_results=[Result.WIN], host_pid=7100,
        snap_items_fn=lambda _e, w: (rare_deck, rare_relics, 0) if w == rare_c_wire else (common_deck, common_relics, 0),
    )
    ring_c = SegmentRing(capacity_samples=50_000)
    store_c = RolloutStore(ring_c.put, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32),
                           rewards=RewardConfig(gamma=1.0))
    recs_c: list[EpisodeRecord] = []
    actor_c = Actor(
        [host_c], UniformPolicy(seed=19), tok, JobList(jobs_c),
        ActorConfig(mode="train", max_batch=4, min_group=1, max_wait_ms=0.1, report_interval=60.0),
        store=store_c, on_episode=recs_c.append, catalog=catalog,
        hard_case=HardCaseConfig(
            mode="midrun_fork", p_hard=0.8, rare_fork_prob=0.8, rare_fork_top_frac=0.2,
            rare_window=50, rare_min_samples=10, max_replays=2, max_age_updates=0,
        ),
        hard_case_seed=83, _hc_pool_factory=_mk_pool_c,
    )
    pool_c = _attach_fake_pool(actor_c, host_c, pools_c)
    actor_c.run(max_seconds=5.0)
    # Only the 1 rare episode triggered depth-1 CmdFork (all 13 common episodes skipped fork completely!)
    assert len(host_c.depth1_forks) == 1
    assert len([r for r in recs_c if r.ep_source == "rare_fork"]) == 2
    assert pool_c.closed and actor_c._hc is not None and len(actor_c._hc.free) == len(actor_c._hc.slots)


def test_aggregator_rare_fork_telemetry_isolation_and_resume(tmp_path: Path) -> None:
    """Aggregator tracks rare_fork metrics separately, keeps normal outcomes & win_episode_decisions
    uncontaminated, and preserves cumulative rare_fork totals across resume (including legacy state)."""
    cfg = TrainConfig(
        run_name="agg_rare", run_root=str(tmp_path),
        hard_case=HardCaseConfig(
            mode="mixed", p_hard=0.5, loss_fork_prob=0.1, rare_fork_prob=0.2, rare_fork_top_frac=0.2,
        ),
    )
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    m = MetricsWriter(cfg.run_dir / "metrics.jsonl")
    e = JsonlWriter(cfg.run_dir / "episodes.jsonl")
    err = JsonlWriter(cfg.run_dir / "errors.jsonl")
    agg = Aggregator(cfg, m, e, err, {})

    # Normal: 3W / 1L (75% WR, decisions=220)
    for _ in range(3):
        agg.handle("episode", 0, _ep_payload("win", ep_source="normal", decisions=220))
    agg.handle("episode", 0, _ep_payload("loss", ep_source="normal", decisions=110))
    # Hard seed: 1W / 1L
    agg.handle("episode", 0, _ep_payload("win", ep_source="hard_seed", decisions=200))
    agg.handle("episode", 1, _ep_payload("loss", ep_source="hard_seed", decisions=100))
    # Hard fork: 1W / 1L (short 45 steps)
    agg.handle("episode", 0, _ep_payload("win", ep_source="hard_fork", fork_floor=10, decisions=45))
    agg.handle("episode", 1, _ep_payload("loss", ep_source="hard_fork", fork_floor=14, decisions=35))
    # Rare fork: 3W / 1L (75% WR, short 50 steps at floors 12, 16, 20, 24 -> mean floor 18.0)
    for fl in (12, 16, 20):
        agg.handle("episode", 0, _ep_payload("win", ep_source="rare_fork", fork_floor=fl, decisions=50))
    agg.handle("episode", 1, _ep_payload("loss", ep_source="rare_fork", fork_floor=24, decisions=30))

    agg.handle("actor", 0, _fake_actor_report(0, 600, {
        "pool_size": 100, "fork_bank_size": 2, "rare_fork_bank_size": 3, "pending_forks": 2,
        "replays_started": 10, "seed_replays_started": 3, "fork_replays_started": 2, "rare_fork_replays_started": 5,
        "evicted_max_replays": 2, "evicted_stale": 0, "evicted_capacity": 1, "excluded_blocked": 0,
        "snapshots_captured": 12, "snapshots_committed": 2, "rare_snapshots_committed": 4, "snapshots_discarded": 6,
        "fork_failures": 0,
        "decisions_normal": 300, "decisions_hard_seed": 100, "decisions_hard_fork": 80, "decisions_rare_fork": 120,
        "rare_score_sum": 18.0, "rare_score_n": 10, "rare_threshold_sum": 12.0, "rare_threshold_n": 6,
    }))
    agg.handle("actor", 1, _fake_actor_report(1, 400, {
        "pool_size": 50, "fork_bank_size": 1, "rare_fork_bank_size": 2, "pending_forks": 1,
        "replays_started": 6, "seed_replays_started": 1, "fork_replays_started": 1, "rare_fork_replays_started": 4,
        "evicted_max_replays": 1, "evicted_stale": 1, "evicted_capacity": 0, "excluded_blocked": 0,
        "snapshots_captured": 8, "snapshots_committed": 1, "rare_snapshots_committed": 2, "snapshots_discarded": 5,
        "fork_failures": 0,
        "decisions_normal": 200, "decisions_hard_seed": 50, "decisions_hard_fork": 50, "decisions_rare_fork": 100,
        "rare_score_sum": 12.0, "rare_score_n": 5, "rare_threshold_sum": 8.0, "rare_threshold_n": 4,
    }))
    agg.emit_train(5.0)
    agg.write_state()
    m.close(); e.close(); err.close()

    row = list(read_jsonl(cfg.run_dir / "metrics.jsonl"))[-1]
    # Normal outcomes STRICTLY uncontaminated: 3W / 1L == 4 total, 0.75 WR
    assert row["outcomes"]["SILENT|A10"]["n"] == 4
    assert row["outcomes"]["SILENT|A10"]["wins"] == 3
    assert row["outcomes"]["SILENT|A10"]["win_rate"] == pytest.approx(0.75)
    # win_episode_decisions excludes BOTH hard_fork (45) AND rare_fork (50) short wins (min >= 200)!
    assert row["win_episode_decisions"]["p50"] >= 200

    hc = row["hard_case"]
    assert hc["rare_fork_wins"] == 3 and hc["rare_fork_losses"] == 1 and hc["rare_fork_wr"] == pytest.approx(0.75)
    assert hc["rare_fork_floor_mean"] == pytest.approx(18.0)
    assert hc["rare_fork_bank_size"] == 5
    assert hc["rare_fork_replays_started"] == 9
    assert hc["rare_snapshots_committed"] == 6
    assert hc["decisions_rare_fork"] == 220
    assert hc["rare_score_mean"] == pytest.approx(30.0 / 15.0)
    assert hc["rare_threshold_mean"] == pytest.approx(20.0 / 10.0)
    assert hc["totals"]["rare_fork_wins"] == 3 and hc["totals"]["rare_snapshots_committed"] == 6
    assert hc["totals"]["decisions_rare_fork"] == 220
    assert hc["totals"]["rare_score_mean"] == pytest.approx(2.0)
    assert hc["totals"]["rare_threshold_mean"] == pytest.approx(2.0)

    # Resume preserves cumulative rare_fork totals
    saved = json.loads((cfg.run_dir / "train_state.json").read_text(encoding="utf-8"))
    assert saved["hard_case"]["rare_fork_wins"] == 3
    assert saved["hard_case"]["rare_snapshots_committed"] == 6
    m2 = MetricsWriter(cfg.run_dir / "metrics2.jsonl")
    e2 = JsonlWriter(cfg.run_dir / "episodes2.jsonl")
    err2 = JsonlWriter(cfg.run_dir / "errors2.jsonl")
    agg2 = Aggregator(cfg, m2, e2, err2, saved)
    agg2.handle("episode", 0, _ep_payload("win", ep_source="rare_fork", fork_floor=30, decisions=55))
    agg2.emit_train(5.0)
    m2.close(); e2.close(); err2.close()
    row2 = list(read_jsonl(cfg.run_dir / "metrics2.jsonl"))[-1]
    assert row2["hard_case"]["rare_fork_wins"] == 1
    assert row2["hard_case"]["totals"]["rare_fork_wins"] == 4
    assert row2["hard_case"]["totals"]["rare_fork_floor_mean"] == pytest.approx((12 + 16 + 20 + 24 + 30) / 5.0)
    assert row2["hard_case"]["totals"]["rare_snapshots_committed"] == 6

    # Legacy train_state.json without any rare_* keys resumes cleanly
    legacy_hc = {k: v for k, v in saved["hard_case"].items() if "rare" not in k}
    agg_leg = HardCaseAggregator(legacy_hc)
    out_leg = agg_leg.emit([])
    assert out_leg["totals"]["rare_fork_wins"] == 0 and out_leg["totals"]["rare_score_mean"] is None


def test_rare_fork_max_replays_override() -> None:
    """rare_fork_max_replays overrides only rare_fork_bank (8x) while loss fork_bank stays at max_replays (3x)."""
    cfg = HardCaseConfig(
        mode="mixed",
        p_hard=0.5,
        loss_fork_prob=0.1,
        rare_fork_prob=0.2,
        rare_fork_top_frac=0.2,
        max_replays=3,
        rare_fork_max_replays=8,
        max_snapshots_per_ep=4,
        max_pending_forks=16,
        fork_bank_size=12,
        rare_fork_bank_size=16,
    )
    loss_bank = ForkSnapshotBank(cfg)
    rare_bank = ForkSnapshotBank(cfg, max_size=cfg.rare_fork_bank_size, max_replays=cfg.rare_fork_max_replays)
    assert loss_bank.max_size == 12 and loss_bank.max_replays == 3
    assert rare_bank.max_size == 16 and rare_bank.max_replays == 8

    rng = np.random.default_rng(42)
    assert loss_bank.commit(10, fork_floor=12, added_version=1, seed="SEED11111111") == (True, [])
    assert rare_bank.commit(20, fork_floor=14, added_version=1, seed="SEED22222222") == (True, [])
    for k in range(1, 4):
        e, is_final, _ = loss_bank.sample(rng, current_version=1)
        assert e is not None and e.slot_idx == 10 and is_final == (k == 3)
    assert len(loss_bank) == 0

    for k in range(1, 9):
        e, is_final, _ = rare_bank.sample(rng, current_version=1)
        assert e is not None and e.slot_idx == 20 and is_final == (k == 8)
    assert len(rare_bank) == 0

    # TrainConfig serialization round-trip preserves rare_fork_max_replays and omits when None
    tc = TrainConfig(run_name="test-rf-mr", hard_case=cfg)
    d = config_dict(tc)
    assert d["hard_case"]["rare_fork_max_replays"] == 8
    cfg_none = HardCaseConfig(
        mode="mixed", p_hard=0.5, loss_fork_prob=0.1, rare_fork_prob=0.2, rare_fork_top_frac=0.2,
    )
    d_none = config_dict(TrainConfig(run_name="test-rf-none", hard_case=cfg_none))
    assert "rare_fork_max_replays" not in d_none["hard_case"]


def test_fork_actors_subset_split_and_layout() -> None:
    """fork_actors > 0 restricts --search/forks to slots [0, k) and routes slots [k, N) to plain seed_replay."""
    from spire.train import ActorSection, HostSection, actor_layout

    cfg = HardCaseConfig(
        mode="mixed",
        p_hard=0.5,
        p_fork=0.5,
        fork_actors=4,
        max_pending_forks=16,
        fork_bank_size=16,
        max_snapshots_per_ep=4,
        free_plan_only=True,
        host_config="/tmp/search.toml",
    )
    # 4/16 fork actors -> slots 0..3 are dedicated midrun_fork, slots 4..15 are plain seed_replay
    for slot in range(4):
        shc = cfg.for_actor(slot, 16)
        assert shc.mode == "midrun_fork" and shc.uses_forks and not shc.uses_seeds
        assert shc.host_config == "/tmp/search.toml"
        assert shc.p_hard == pytest.approx(0.70)
        assert shc.source_probs == pytest.approx((0.0, 0.70, 0.0))
        assert shc.free_plan_only is True
        assert shc.fork_actors == 0

    for slot in range(4, 16):
        phc = cfg.for_actor(slot, 16)
        assert phc.mode == "seed_replay" and phc.uses_seeds and not phc.uses_forks
        assert phc.host_config == ""
        assert phc.p_hard == pytest.approx(0.25 / 0.75)
        assert phc.source_probs == pytest.approx((0.25 / 0.75, 0.0, 0.0))
        assert phc.free_plan_only is True
        assert phc.fork_actors == 0

    # actor_layout routes fork slots to search.toml and plain slots to plain.toml
    tc = TrainConfig(
        run_name="test-split",
        actor=ActorSection(actors=16),
        hosts=HostSection(real=True, real_config="/tmp/plain.toml", envs_per_actor=60),
        hard_case=cfg,
    )
    for slot in range(16):
        lay = actor_layout(tc, slot)
        assert lay.n_hosts == 60
        expected_cfg = "/tmp/search.toml" if slot < 4 else "/tmp/plain.toml"
        assert lay.hosts.real_config == expected_cfg

    # Serialization round-trip preserves fork_actors when >0 and omits when 0
    d = config_dict(tc)
    assert d["hard_case"]["fork_actors"] == 4
    assert "fork_actor_p_hard" not in d["hard_case"]
    tc_all = TrainConfig(run_name="test-all", hard_case=HardCaseConfig(mode="mixed", p_hard=0.5, p_fork=0.5))
    d_all = config_dict(tc_all)
    assert "fork_actors" not in d_all["hard_case"]
