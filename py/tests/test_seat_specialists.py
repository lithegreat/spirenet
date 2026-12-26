"""Seat distillation (spire.seat_specialists, Learner._seat_distil_step) on fake-host frames."""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, UniformPolicy
from spire.learner import Learner, PPOConfig
from spire.model import ModelConfig, SpireNet
from spire.rewards import RoomIds
from spire.rollout import RolloutConfig, RolloutStore, Segment
from spire.synth import FakeHost, FakeHostConfig
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Vocab

TINY = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
CFG = PPOConfig(epochs=1, minibatch=512, micro_batch=256, micro_tokens=4096, lr=1e-3, seed=3)
DISTIL = replace(CFG, target_kl=None, seat_distil_dir="unused", seat_distil_coef=1.0, seat_distil_rows=256, seat_distil_every=1, seat_distil_max_kl=1.0)


@pytest.fixture(scope="module")
def tok(vocab: Vocab) -> Tokenizer:
    return Tokenizer(vocab, TokenizerConfig(token_buckets=(20, 28, 40, 64, 80, 96, 128, 192, 256, 384)))


@pytest.fixture(scope="module")
def segments(vocab: Vocab, tok: Tokenizer) -> list[Segment]:
    segs: list[Segment] = []
    store = RolloutStore(segs.append, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=64))
    hosts = [FakeHost(vocab, seed=i, config=FakeHostConfig(mean_decisions=60, hashes=False)) for i in range(8)]
    actor = Actor(hosts, UniformPolicy(0), tok, EpisodeSampler(EpisodeDist(), vocab, 0), ActorConfig(max_batch=32),
                  store=store)
    actor.run(max_decisions=1500)
    return segs


def _learner(tok: Tokenizer, cfg: PPOConfig, device: str) -> tuple[Learner, dict[int, SpireNet]]:
    torch.manual_seed(0)
    net = SpireNet(tok.layout, TINY)
    teacher = copy.deepcopy(net)
    with torch.no_grad():
        for p in teacher.act_score.parameters():
            p.add_(0.5 * torch.randn_like(p))
    lr = Learner(net, tok, cfg, device=device, size_fn=lambda s: tok.config.bucket(s.n_tokens),
                 fast=device == "cuda", graphs=device == "cuda")
    return lr, {cid: copy.deepcopy(teacher) for cid in range(1, len(tok.vocab["character"].entries))}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_distillation_moves_the_student_toward_the_teachers(tok: Tokenizer, segments: list[Segment],
                                                            device: str) -> None:
    lr, teachers = _learner(tok, DISTIL, device)
    lr.set_seat_teachers(teachers)
    rows = [lr.update(segments)["seat_distil"] for _ in range(8)]
    assert all(np.isfinite(r["kl"]) and r["rows"] > 0 for r in rows)
    assert np.mean([r["kl"] for r in rows[-2:]]) < 0.8 * rows[0]["kl"], [r["kl"] for r in rows]


def test_zero_coefficient_is_the_plain_update(tok: Tokenizer, segments: list[Segment]) -> None:
    plain, _ = _learner(tok, CFG, "cpu")
    off, teachers = _learner(tok, replace(DISTIL, seat_distil_coef=0.0), "cpu")
    off.set_seat_teachers(teachers)
    plain.update(segments)
    assert "seat_distil" not in off.update(segments)
    assert all(torch.allclose(a, b, rtol=0.0, atol=1e-7) for a, b in zip(plain.model.parameters(), off.model.parameters()))


def test_kl_guard_shrinks_the_step(tok: Tokenizer, segments: list[Segment]) -> None:
    lr, teachers = _learner(tok, replace(DISTIL, seat_distil_max_kl=1e-9), "cpu")
    lr.set_seat_teachers(teachers)
    assert lr.update(segments)["seat_distil"]["lr_scale"] == pytest.approx(0.5)


def test_ppo_kl_brakes_the_distillation(tok: Tokenizer, segments: list[Segment]) -> None:
    lr, teachers = _learner(tok, replace(DISTIL, target_kl=0.02), "cpu")
    lr.set_seat_teachers(teachers)
    lr._last_ppo_kl = 0.011
    assert lr.update(segments)["seat_distil"]["lr_scale"] == pytest.approx(0.5)


def test_solo_only_distillation_skips_multiseat_and_distils_value(tok: Tokenizer, segments: list[Segment]) -> None:
    # Flip half the samples to 2-seat frames (cond[1] == 2) and verify solo_only leaves them untouched
    # while distilling both policy KL and value MSE on solo frames.
    solo_cfg = replace(DISTIL, seat_distil_solo_only=True, seat_distil_v_coef=0.5)
    lr, teachers = _learner(tok, solo_cfg, "cpu")
    with torch.no_grad():
        for t in teachers.values():
            for p in t.value_head.parameters():
                p.add_(0.3 * torch.randn_like(p))
    lr.set_seat_teachers(teachers)

    all_coop = copy.deepcopy(segments)
    for seg in all_coop:
        for smp in seg.samples:
            smp.cond[1] = 2
    res_none = lr.update(all_coop)["seat_distil"]
    assert res_none["rows"] == 0 and res_none["solo_only"] is True

    res_solo = lr.update(segments)["seat_distil"]
    assert res_solo["rows"] > 0 and res_solo["solo_only"] is True
    assert np.isfinite(res_solo["kl"]) and np.isfinite(res_solo["v_mse"]) and res_solo["v_mse"] > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_bf16_autocast_with_tactical_mech_teachers(tok: Tokenizer, segments: list[Segment]) -> None:
    torch.manual_seed(0)
    mc = replace(TINY, tactical_mech=True)
    net = SpireNet(tok.layout, mc)
    teacher = copy.deepcopy(net)
    lr = Learner(net, tok, replace(DISTIL, bf16=True), device="cuda",
                 size_fn=lambda s: tok.config.bucket(s.n_tokens), fast=True, graphs=True)
    lr.set_seat_teachers({cid: copy.deepcopy(teacher) for cid in range(1, len(tok.vocab["character"].entries))})
    res = lr.update(segments)["seat_distil"]
    assert res["rows"] > 0 and np.isfinite(res["kl"])


