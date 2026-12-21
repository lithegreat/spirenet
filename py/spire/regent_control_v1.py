"""Zero-initialized Regent Control v1 pure-Python causal tactical module (``model.regent_control_v1``).

Applies the battle-tested zero-init 2-layer MLP residual pattern
(``LayerNorm(no-affine) -> Linear(F, H) -> GELU(tanh) -> zero-init Linear(H, d_model, bias=False)``)
across 3 combat token branches directly onto ``P_tok`` (zero C# rebuilds, zero schema/tokenizer
changes, exact ``0.0`` Step-0 forward parity on CPU & CUDA in ``fp32`` & ``bf16``):

1. **Branch 1 — Acting-Seat Combat ``Zone.HAND`` ``Ent.CARD`` (28 dims -> 64 -> ``d_model``)**:
   - *Stars Economy Causal Sequencing (dims 0..11)*: current Stars pool, exact L0/L1 immediate Star
     gain (plus ``THE_SEALED_THRONE_POWER``), exact Star cost (incl. ``STARDUST`` Star-X), exact
     ``O(B*T)`` causal ``star_gen_unlocks_hand_spender`` (playing this card unlocks currently
     star-locked hand cards with remaining energy THIS turn), ``spender_unlockable_this_turn``,
     exact ``BLACK_HOLE_POWER`` AoE damage triggers (once per Star gain + once per Star-spending
     card, verified ``BlackHolePower.cs``), exact ``CHILD_OF_THE_STARS_POWER`` + ``GALACTIC_DUST``
     Block gain (verified ``ChildOfTheStarsPower.cs`` / ``GalacticDust.cs``), ``RADIATE`` sequencing
     (Star-gen before ``RADIATE``), Star waste/drain warnings (0-Star ``STARDUST``, 0-hit ``RADIATE``,
     draining below 5 Stars with playable ``ROYAL_GAMBLE``), Star power-first ordering,
     ``SUPERMASSIVE``/Creation scaling, and ``ALIGNMENT``/``ROYAL_GAMBLE``/``MINI_REGENT`` tempo.
   - *Forge / Sovereign Blade Causal Sequencing (dims 12..21)*: live forged ``SOVEREIGN_BLADE``
     damage (from ``Ent.VAR`` + ``HitCount`` + ``REPLAY_COUNT``/``SWORD_SAGE_POWER``), SB in hand,
     exact L0/L1 immediate Forge amount (incl. live ``CalculatedForge`` on ``BEAT_INTO_SHAPE``),
     ``play_forge_before_sb`` (+ on Forge/Conqueror/Parry/SeekingEdge/SwordSage before SB; -1 on SB
     while affordable buffs remain in hand), ``forge_creates_first_sb``, ``parry_blk_on_sb``,
     ``summon_forth_retrieves_sb`` (from Draw/Discard/Exhaust), ``conqueror_2x_sb_synergy`` (apply
     2x before SB, cash in 2x when active on enemy), ``sb_can_kill_foe_now``, and
     ``FURNACE``/``SEEKING_EDGE``/``SWORD_SAGE``/``THE_SMITH`` engine flags.
   - *Knowledge Demon (A2 Boss) & Act 3 Boss Guards (dims 22..27)*: ``DISINTEGRATION_POWER`` &
     ``CurseOfKnowledge`` turn pressure, ``SLOTH_POWER`` cards-remaining guard (detects Sloth even
     when ``DisplayAmount == 0`` at turn start!), ``MIND_ROT_POWER``/``WASTE_AWAY_POWER`` card value
     shifts, ``AEONGLASS`` ``WITHERING_PRESENCE_POWER == 1`` exact ``3*(1+(r-1)//3)`` anti-spam guard,
     ``TEST_SUBJECT`` ``ENRAGE_POWER`` Skill penalty, and ``QUEEN + TORCH_HEAD_AMALGAM`` focus guard.

2. **Branch 2 — Acting-Seat Combat ``Zone.CHOICE`` ``Ent.CARD`` (12 dims -> 64 -> ``d_model``)**:
   - Scores ``SOVEREIGN_BLADE``, SB/Forge value, Star-gen, Star-spender, Forge cards, ``WITHER``,
     Status/Curse fodder (``Debris``, etc.), Basic Strike/Defend, ``KNOWLEDGE_DEMON`` curse choices
     (``DISINTEGRATION`` vs ``SLOTH`` / ``WASTE_AWAY`` / ``MIND_ROT``), prompt polarity
     (Transform/Exhaust vs Keep/Copy/Play), and current player HP ratio.

3. **Branch 3 — Combat Living Hittable Enemy ``Ent.CREATURE`` (10 dims -> 48 -> ``d_model``)**:
   - Per-enemy ``SOVEREIGN_BLADE`` lethal & damage ratio (accounting for ``CONQUEROR_POWER`` 2x and
     ``VULNERABLE_POWER`` 1.5x), ``CONQUEROR_POWER`` target tag, ``BLACK_HOLE_POWER`` AoE lethal,
     ``KNOCKOUT_BLOW`` fatal +5 Stars target, ``KNOWLEDGE_DEMON`` Disintegration/phase tag,
     ``QUEEN`` instant-win vs ``TORCH_HEAD_AMALGAM`` enrages-Queen tags, ``ENRAGE_POWER`` active,
     and ``WITHERING_PRESENCE_POWER`` cards-left urgency.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO Python loops in forward or
extraction, ZERO ``F.pad(..., T-1)``, ZERO hardcoded raw vocab IDs) and return ONLY ``(BT, F)`` /
``(BT,)`` tensors so forward/backward execute identically under eager CPU/CUDA,
``torch.compile(dynamic=True, fullgraph=True)``, ``CompiledSpireNet``, and CUDA graphs.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CostFlag,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    ItemZone,
    PowerCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

REGENT_CONTROL_V1_INIT_SEED = 0x52454731  # "REG1"
REGENT_HAND_NUMS = 28
REGENT_HAND_HIDDEN = 64
REGENT_CHOICE_NUMS = 12
REGENT_CHOICE_HIDDEN = 64
REGENT_CR_NUMS = 10
REGENT_CR_HIDDEN = 48
_RC_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on non-matching rows)

# Verified STS2 v0.114.0 cards that unconditionally call PlayerCmd.GainStars in OnPlay (excluding
# CONVERGENCE [next turn], RADIATE [tooltip only], KNOCKOUT_BLOW [on-kill conditional]).
_IMMEDIATE_STAR_GEN_DEFAULTS: Mapping[str, tuple[float, float]] = {
    "BIG_BANG": (1.0, 1.0),
    "GATHER_LIGHT": (1.0, 1.0),
    "GLOW": (1.0, 2.0),
    "HIDDEN_CACHE": (1.0, 1.0),
    "ROYAL_GAMBLE": (9.0, 9.0),
    "SHINING_STRIKE": (2.0, 2.0),
    "SOLAR_STRIKE": (1.0, 2.0),
    "VENERATE": (2.0, 3.0),
}

# Verified STS2 v0.114.0 cards that call ForgeCmd.Forge in OnPlay (excluding FURNACE [Power, next turn]).
_IMMEDIATE_FORGE_DEFAULTS: Mapping[str, tuple[float, float]] = {
    "BEAT_INTO_SHAPE": (5.0, 7.0),
    "BIG_BANG": (5.0, 5.0),
    "BULWARK": (10.0, 13.0),
    "CONQUEROR": (3.0, 5.0),
    "REFINE_BLADE": (8.0, 12.0),
    "SEEKING_EDGE": (7.0, 11.0),
    "SPOILS_OF_BATTLE": (6.0, 9.0),
    "SUMMON_FORTH": (8.0, 11.0),
    "THE_SMITH": (30.0, 40.0),
    "WROUGHT_IN_WAR": (7.0, 9.0),
}

# Verified STS2 v0.114.0 Regent cards that immediately emit CardGeneratedEntry on play
# (CardCmd.Transform / CardPileCmd.AddGeneratedCardToCombat -> scales Supermassive/Arsenal/Pillar).
_IMMEDIATE_CREATION_DEFAULTS: Mapping[str, tuple[float, float]] = {
    "BEGONE": (1.0, 1.0),
    "BUNDLE_OF_JOY": (3.0, 4.0),
    "CHARGE": (2.0, 2.0),
    "COLLISION_COURSE": (1.0, 1.0),
    "CRASH_LANDING": (4.0, 4.0),
    "GUARDS": (2.0, 2.0),
    "HEIRLOOM_HAMMER": (1.0, 1.0),
    "MANIFEST_AUTHORITY": (1.0, 1.0),
    "QUASAR": (1.0, 1.0),
}

# Immediate energy-generating Regent/token cards (used for remaining-energy causal unlocking & WasteAway).
_IMMEDIATE_ENERGY_GAIN_DEFAULTS: Mapping[str, tuple[float, float]] = {
    "ALIGNMENT": (2.0, 3.0),
    "BIG_BANG": (1.0, 1.0),
    "LUMINESCE": (2.0, 3.0),
}

# Future energy-tempo cards valuable under WasteAwayPower.
_ENERGY_RELIEF_NAMES: frozenset[str] = frozenset({
    "ALIGNMENT",
    "BIG_BANG",
    "CONVERGENCE",
    "HEGEMONY",
    "LUMINESCE",
    "ORBIT",
    "REFINE_BLADE",
})

# Combat choice prompt keys where selecting a card REMOVES or TRANSFORMS it (pick Wither/Status/Basic, not SB).
_TRANSFORM_OR_EXHAUST_PROMPTS: tuple[str, ...] = (
    "card_selection/TO_EXHAUST",
    "card_selection/TO_TRANSFORM",
    "card_selection/TO_DISCARD",
    "cards/GUARDS.selectionScreenPrompt",
    "cards/PURITY.selectionScreenPrompt",
    "potions/ASHWATER.selectionScreenPrompt",
)

# Combat choice prompt keys where selecting a card KEEPS, RETRIEVES, COPIES, or PLAYS it (pick SB/payoffs).
_KEEP_OR_PLAY_PROMPTS: tuple[str, ...] = (
    "cards/COSMIC_INDIFFERENCE.selectionScreenPrompt",
    "cards/DECISIONS_DECISIONS.selectionScreenPrompt",
    "cards/HEIRLOOM_HAMMER.selectionScreenPrompt",
    "cards/TUTOR.selectionScreenPrompt",
    "powers/FOREGONE_CONCLUSION_POWER.selectionScreenPrompt",
    "potions/LIQUID_MEMORIES.selectionScreenPrompt",
)


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _lookup_id(vocab: Vocab | None, cat: str, *names: str) -> int:
    """Safe vocab ID lookup returning ``0`` (PAD, never matched) when ``vocab`` or all ``names`` are absent."""
    if vocab is None or cat not in vocab.categories:
        return 0
    idx = vocab[cat].index
    for nm in names:
        v = idx.get(nm)
        if v is not None and v > 0:
            return int(v)
    return 0


def _var_base(level_entry: Mapping[str, object] | None, var_name: str, default: float) -> float:
    if not isinstance(level_entry, Mapping):
        return default
    vs = level_entry.get("vars")
    if not isinstance(vs, Mapping):
        return default
    rec = vs.get(var_name)
    if isinstance(rec, Mapping) and "base" in rec:
        try:
            return float(rec["base"])
        except (TypeError, ValueError):
            return default
    return default


def _build_regent_card_tables(
    catalog: Catalog | None, n_card_rows: int
) -> dict[str, np.ndarray]:
    """Build static per-card lookup tables purely from ``catalog``/``vocab`` (ZERO hardcoded raw IDs)."""
    star_gain = np.zeros((n_card_rows, 2), dtype=np.float32)
    forge_amt = np.zeros((n_card_rows, 2), dtype=np.float32)
    creates_cnt = np.zeros((n_card_rows, 2), dtype=np.float32)
    energy_gain = np.zeros((n_card_rows, 2), dtype=np.float32)
    is_skill = np.zeros(n_card_rows, dtype=np.bool_)
    is_attack = np.zeros(n_card_rows, dtype=np.bool_)
    is_status = np.zeros(n_card_rows, dtype=np.bool_)
    is_curse = np.zeros(n_card_rows, dtype=np.bool_)
    is_basic = np.zeros(n_card_rows, dtype=np.bool_)
    is_single_tgt_atk = np.zeros(n_card_rows, dtype=np.bool_)
    is_draw = np.zeros(n_card_rows, dtype=np.bool_)
    is_energy_relief = np.zeros(n_card_rows, dtype=np.bool_)
    is_future_star = np.zeros(n_card_rows, dtype=np.bool_)

    if catalog is None or "card" not in catalog.vocab.categories:
        return {
            "star_gain": star_gain,
            "forge_amt": forge_amt,
            "creates_cnt": creates_cnt,
            "energy_gain": energy_gain,
            "is_skill": is_skill,
            "is_attack": is_attack,
            "is_status": is_status,
            "is_curse": is_curse,
            "is_basic": is_basic,
            "is_single_tgt_atk": is_single_tgt_atk,
            "is_draw": is_draw,
            "is_energy_relief": is_energy_relief,
            "is_future_star": is_future_star,
        }

    vocab = catalog.vocab
    c_entries = vocab["card"].entries
    c_idx = vocab["card"].index
    cat_cards = catalog.entries.get("card", {})

    for cid, levels in cat_cards.items():
        if not (0 < cid < n_card_rows) or not isinstance(levels, list) or not levels:
            continue
        c0 = levels[0]
        if not isinstance(c0, Mapping):
            continue
        c1 = levels[1] if len(levels) > 1 and isinstance(levels[1], Mapping) else c0
        nm = c_entries[cid] if cid < len(c_entries) else ""
        ctype = str(c0.get("type") or "")
        tgt = str(c0.get("target_type") or "")
        if ctype == "Skill":
            is_skill[cid] = True
        elif ctype == "Attack":
            is_attack[cid] = True
            if tgt in ("AnyEnemy", "SingleEnemy"):
                is_single_tgt_atk[cid] = True
        elif ctype == "Status":
            is_status[cid] = True
        elif ctype == "Curse":
            is_curse[cid] = True
        if bool(c0.get("is_basic_strike_or_defend", False)):
            is_basic[cid] = True
        vs0 = c0.get("vars")
        txt0 = str(c0.get("text") or "").lower()
        if (isinstance(vs0, Mapping) and "Cards" in vs0 and "draw" in txt0) or nm in (
            "GLOW",
            "GLIMMER",
            "GUIDING_STAR",
            "PHOTON_CUT",
            "PROPHESIZE",
            "SPOILS_OF_BATTLE",
            "DECISIONS_DECISIONS",
            "BIG_BANG",
            "FOREGONE_CONCLUSION",
            "PALE_BLUE_DOT",
            "PLOT",
        ):
            is_draw[cid] = True
        if nm in _ENERGY_RELIEF_NAMES:
            is_energy_relief[cid] = True
        if nm in ("GENESIS", "CONVERGENCE", "HIDDEN_CACHE"):
            is_future_star[cid] = True

        if nm in _IMMEDIATE_STAR_GEN_DEFAULTS:
            d0, d1 = _IMMEDIATE_STAR_GEN_DEFAULTS[nm]
            star_gain[cid, 0] = _var_base(c0, "Stars", d0)
            star_gain[cid, 1] = _var_base(c1, "Stars", d1)
        if nm in _IMMEDIATE_FORGE_DEFAULTS:
            d0, d1 = _IMMEDIATE_FORGE_DEFAULTS[nm]
            vkey = "CalculatedForge" if nm == "BEAT_INTO_SHAPE" else "Forge"
            forge_amt[cid, 0] = _var_base(c0, vkey, d0)
            forge_amt[cid, 1] = _var_base(c1, vkey, d1)
        if nm in _IMMEDIATE_CREATION_DEFAULTS:
            d0, d1 = _IMMEDIATE_CREATION_DEFAULTS[nm]
            if nm == "BUNDLE_OF_JOY":
                creates_cnt[cid, 0] = _var_base(c0, "Cards", d0)
                creates_cnt[cid, 1] = _var_base(c1, "Cards", d1)
            else:
                creates_cnt[cid, 0] = d0
                creates_cnt[cid, 1] = d1
        if nm in _IMMEDIATE_ENERGY_GAIN_DEFAULTS:
            d0, d1 = _IMMEDIATE_ENERGY_GAIN_DEFAULTS[nm]
            energy_gain[cid, 0] = _var_base(c0, "Energy", d0)
            energy_gain[cid, 1] = _var_base(c1, "Energy", d1)

    # Populate defaults even if a synthetic catalog lacks full card metadata dicts
    for nm, (d0, d1) in _IMMEDIATE_STAR_GEN_DEFAULTS.items():
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows and star_gain[cid, 0] == 0.0:
            star_gain[cid, 0], star_gain[cid, 1] = d0, d1
    for nm, (d0, d1) in _IMMEDIATE_FORGE_DEFAULTS.items():
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows and forge_amt[cid, 0] == 0.0:
            forge_amt[cid, 0], forge_amt[cid, 1] = d0, d1
    for nm, (d0, d1) in _IMMEDIATE_CREATION_DEFAULTS.items():
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows and creates_cnt[cid, 0] == 0.0:
            creates_cnt[cid, 0], creates_cnt[cid, 1] = d0, d1
    for nm, (d0, d1) in _IMMEDIATE_ENERGY_GAIN_DEFAULTS.items():
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows and energy_gain[cid, 0] == 0.0:
            energy_gain[cid, 0], energy_gain[cid, 1] = d0, d1

    return {
        "star_gain": star_gain,
        "forge_amt": forge_amt,
        "creates_cnt": creates_cnt,
        "energy_gain": energy_gain,
        "is_skill": is_skill,
        "is_attack": is_attack,
        "is_status": is_status,
        "is_curse": is_curse,
        "is_basic": is_basic,
        "is_single_tgt_atk": is_single_tgt_atk,
        "is_draw": is_draw,
        "is_energy_relief": is_energy_relief,
        "is_future_star": is_future_star,
    }


def _build_prompt_polarity_table(vocab: Vocab | None, n_prompt_rows: int) -> np.ndarray:
    """Per-prompt-key polarity: +1.0 = transform/exhaust/discard (remove), -1.0 = keep/copy/play."""
    tbl = np.zeros(max(n_prompt_rows, 1), dtype=np.float32)
    if vocab is None or "prompt_key" not in vocab.categories:
        return tbl
    p_idx = vocab["prompt_key"].index
    for nm in _TRANSFORM_OR_EXHAUST_PROMPTS:
        pid = p_idx.get(nm, 0)
        if 0 < pid < tbl.shape[0]:
            tbl[pid] = 1.0
    for nm in _KEEP_OR_PLAY_PROMPTS:
        pid = p_idx.get(nm, 0)
        if 0 < pid < tbl.shape[0]:
            tbl[pid] = -1.0
    return tbl


class RegentControlV1Module(nn.Module):
    """Zero-initialized 3-branch Regent causal tactical module attached to :class:`~spire.model.SpireNet`."""

    _card_star_gain: Tensor
    _card_forge_amt: Tensor
    _card_creates_cnt: Tensor
    _card_energy_gain: Tensor
    _card_is_skill: Tensor
    _card_is_attack: Tensor
    _card_is_status: Tensor
    _card_is_curse: Tensor
    _card_is_basic: Tensor
    _card_is_single_tgt_atk: Tensor
    _card_is_draw: Tensor
    _card_is_energy_relief: Tensor
    _card_is_future_star: Tensor
    _prompt_polarity: Tensor
    _def_range: Tensor

    def __init__(
        self,
        layout: TokenLayout,
        d_model: int,
        catalog: Catalog | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self._n_card_rows = layout.regions["card"][1]
        self._n_prompt_rows = layout.regions["prompt_key"][1] if "prompt_key" in layout.regions else 1
        vocab = None if catalog is None else catalog.vocab

        # Static lookup buffers (non-persistent; rebuilt deterministically from vocab/catalog)
        tbls = _build_regent_card_tables(catalog, self._n_card_rows)
        self.register_buffer("_card_star_gain", torch.from_numpy(tbls["star_gain"]), persistent=False)
        self.register_buffer("_card_forge_amt", torch.from_numpy(tbls["forge_amt"]), persistent=False)
        self.register_buffer("_card_creates_cnt", torch.from_numpy(tbls["creates_cnt"]), persistent=False)
        self.register_buffer("_card_energy_gain", torch.from_numpy(tbls["energy_gain"]), persistent=False)
        self.register_buffer("_card_is_skill", torch.from_numpy(tbls["is_skill"]), persistent=False)
        self.register_buffer("_card_is_attack", torch.from_numpy(tbls["is_attack"]), persistent=False)
        self.register_buffer("_card_is_status", torch.from_numpy(tbls["is_status"]), persistent=False)
        self.register_buffer("_card_is_curse", torch.from_numpy(tbls["is_curse"]), persistent=False)
        self.register_buffer("_card_is_basic", torch.from_numpy(tbls["is_basic"]), persistent=False)
        self.register_buffer("_card_is_single_tgt_atk", torch.from_numpy(tbls["is_single_tgt_atk"]), persistent=False)
        self.register_buffer("_card_is_draw", torch.from_numpy(tbls["is_draw"]), persistent=False)
        self.register_buffer("_card_is_energy_relief", torch.from_numpy(tbls["is_energy_relief"]), persistent=False)
        self.register_buffer("_card_is_future_star", torch.from_numpy(tbls["is_future_star"]), persistent=False)
        self.register_buffer(
            "_prompt_polarity",
            torch.from_numpy(_build_prompt_polarity_table(vocab, self._n_prompt_rows)),
            persistent=False,
        )
        self.register_buffer("_def_range", torch.arange(1, 8, dtype=torch.long).unsqueeze(0), persistent=False)

        # ---- Vocab IDs (zero hardcoded raw IDs; safe 0 fallback if absent on synthetic vocabs) ----
        # Cards
        self._id_sb = _lookup_id(vocab, "card", "SOVEREIGN_BLADE")
        self._id_conqueror = _lookup_id(vocab, "card", "CONQUEROR")
        self._id_summon_forth = _lookup_id(vocab, "card", "SUMMON_FORTH")
        self._id_parry_card = _lookup_id(vocab, "card", "PARRY")
        self._id_seeking_edge_card = _lookup_id(vocab, "card", "SEEKING_EDGE")
        self._id_sword_sage_card = _lookup_id(vocab, "card", "SWORD_SAGE")
        self._id_furnace_card = _lookup_id(vocab, "card", "FURNACE")
        self._id_the_smith = _lookup_id(vocab, "card", "THE_SMITH")
        self._id_beat_into_shape = _lookup_id(vocab, "card", "BEAT_INTO_SHAPE")
        self._id_supermassive = _lookup_id(vocab, "card", "SUPERMASSIVE")
        self._id_radiate = _lookup_id(vocab, "card", "RADIATE")
        self._id_stardust = _lookup_id(vocab, "card", "STARDUST")
        self._id_royal_gamble = _lookup_id(vocab, "card", "ROYAL_GAMBLE")
        self._id_alignment = _lookup_id(vocab, "card", "ALIGNMENT")
        self._id_knockout_blow = _lookup_id(vocab, "card", "KNOCKOUT_BLOW")
        self._id_black_hole_card = _lookup_id(vocab, "card", "BLACK_HOLE")
        self._id_child_stars_card = _lookup_id(vocab, "card", "CHILD_OF_THE_STARS")
        self._id_sealed_throne_card = _lookup_id(vocab, "card", "THE_SEALED_THRONE")
        self._id_arsenal_card = _lookup_id(vocab, "card", "ARSENAL")
        self._id_pillar_cr_card = _lookup_id(vocab, "card", "PILLAR_OF_CREATION")
        self._id_wither = _lookup_id(vocab, "card", "WITHER")
        self._id_disintegration_card = _lookup_id(vocab, "card", "DISINTEGRATION")
        self._id_sloth_card = _lookup_id(vocab, "card", "SLOTH")
        self._id_mind_rot_card = _lookup_id(vocab, "card", "MIND_ROT")
        self._id_waste_away_card = _lookup_id(vocab, "card", "WASTE_AWAY")

        # Powers (player + enemy)
        self._id_pw_black_hole = _lookup_id(vocab, "power", "BLACK_HOLE_POWER")
        self._id_pw_child_stars = _lookup_id(vocab, "power", "CHILD_OF_THE_STARS_POWER")
        self._id_pw_sealed_throne = _lookup_id(vocab, "power", "THE_SEALED_THRONE_POWER")
        self._id_pw_parry = _lookup_id(vocab, "power", "PARRY_POWER")
        self._id_pw_seeking_edge = _lookup_id(vocab, "power", "SEEKING_EDGE_POWER")
        self._id_pw_sword_sage = _lookup_id(vocab, "power", "SWORD_SAGE_POWER")
        self._id_pw_arsenal = _lookup_id(vocab, "power", "ARSENAL_POWER")
        self._id_pw_pillar_cr = _lookup_id(vocab, "power", "PILLAR_OF_CREATION_POWER")
        self._id_pw_conqueror = _lookup_id(vocab, "power", "CONQUEROR_POWER")
        self._id_pw_vuln = _lookup_id(vocab, "power", "VULNERABLE_POWER")
        self._id_pw_enrage = _lookup_id(vocab, "power", "ENRAGE_POWER")
        self._id_pw_withering = _lookup_id(vocab, "power", "WITHERING_PRESENCE_POWER")
        self._id_pw_disintegration = _lookup_id(vocab, "power", "DISINTEGRATION_POWER")
        self._id_pw_sloth = _lookup_id(vocab, "power", "SLOTH_POWER")
        self._id_pw_mind_rot = _lookup_id(vocab, "power", "MIND_ROT_POWER")
        self._id_pw_waste_away = _lookup_id(vocab, "power", "WASTE_AWAY_POWER")

        # Relics
        self._id_rel_galactic_dust = _lookup_id(vocab, "relic", "GALACTIC_DUST")
        self._id_rel_mini_regent = _lookup_id(vocab, "relic", "MINI_REGENT")
        self._id_rel_regalite = _lookup_id(vocab, "relic", "REGALITE")

        # Enemy monster resolved model IDs (creature_off[ENEMY] + monster vocab ID)
        e_off = int(layout.creature_off[int(CreatureKind.ENEMY)])
        m_kd = _lookup_id(vocab, "monster", "KNOWLEDGE_DEMON")
        m_queen = _lookup_id(vocab, "monster", "QUEEN")
        m_amalgam = _lookup_id(vocab, "monster", "TORCH_HEAD_AMALGAM")
        self._mod_kd = (e_off + m_kd) if m_kd > 0 else 0
        self._mod_queen = (e_off + m_queen) if m_queen > 0 else 0
        self._mod_amalgam = (e_off + m_amalgam) if m_amalgam > 0 else 0

        # Dynamic var_name IDs
        self._id_var_damage = _lookup_id(vocab, "var_name", "Damage")
        self._id_var_hits = _lookup_id(vocab, "var_name", "HitCount")
        self._id_var_calc_forge = _lookup_id(vocab, "var_name", "CalculatedForge")
        self._id_var_calc_dmg = _lookup_id(vocab, "var_name", "CalculatedDamage")

        # ---- Schema slot indices from TokenLayout ----
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._dec_prompt_key = layout.slot(Ent.DECISION, G.PROMPT_KEY)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_max_hp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._s_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_stars = layout.slot(Ent.SEAT, SeatCol.STARS)
        self._s_cards_played = layout.slot(Ent.SEAT, SeatCol.CARDS_PLAYED_TURN)
        self._s_stars_gained = layout.slot(Ent.SEAT, SeatCol.STARS_GAINED_TURN)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_scost = layout.slot(Ent.CARD, CardCol.STAR_COST)
        self._c_replay = layout.slot(Ent.CARD, CardCol.REPLAY_COUNT)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_model = layout.slot(Ent.CREATURE, "model")
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cr_hit = layout.slot(Ent.CREATURE, CreatureCol.HITTABLE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_cnt = layout.slot(Ent.RELIC, RelicCol.COUNTER)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        # ---- Branch 1: Zone.HAND Ent.CARD (28 -> 64 -> d_model @ 0.0) ----
        self.hand_ln = nn.LayerNorm(REGENT_HAND_NUMS, elementwise_affine=False)
        self.hand_in = nn.Linear(REGENT_HAND_NUMS, REGENT_HAND_HIDDEN)
        self.hand_out = nn.Linear(REGENT_HAND_HIDDEN, d_model, bias=False)

        # ---- Branch 2: Combat Zone.CHOICE Ent.CARD (12 -> 64 -> d_model @ 0.0) ----
        self.choice_ln = nn.LayerNorm(REGENT_CHOICE_NUMS, elementwise_affine=False)
        self.choice_in = nn.Linear(REGENT_CHOICE_NUMS, REGENT_CHOICE_HIDDEN)
        self.choice_out = nn.Linear(REGENT_CHOICE_HIDDEN, d_model, bias=False)

        # ---- Branch 3: Living Hittable Enemy Ent.CREATURE (10 -> 48 -> d_model @ 0.0) ----
        self.cr_ln = nn.LayerNorm(REGENT_CR_NUMS, elementwise_affine=False)
        self.cr_in = nn.Linear(REGENT_CR_NUMS, REGENT_CR_HIDDEN)
        self.cr_out = nn.Linear(REGENT_CR_HIDDEN, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact output projection parameter names (relative to this module) initialized to zero."""
        return ("hand_out.weight", "choice_out.weight", "cr_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; all 3 ``*_out.weight`` start at exact zero."""
        g = torch.Generator().manual_seed(REGENT_CONTROL_V1_INIT_SEED)
        for lin_in, lin_out in (
            (self.hand_in, self.hand_out),
            (self.choice_in, self.choice_out),
            (self.cr_in, self.cr_out),
        ):
            lin_in.weight.copy_(torch.empty(lin_in.weight.shape).normal_(0.0, init_std, generator=g))
            lin_in.bias.zero_()
            lin_out.weight.zero_()

    def extract_features(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad feature & active-token mask extraction for all 3 branches.

        Returns ONLY ``(BT, F)`` / ``(BT,)`` tensors:
        ``(hand_feats (BT, 28), hand_mask (BT,), choice_feats (BT, 12), choice_mask (BT,),
        cr_feats (BT, 10), cr_mask (BT,))`` in ``dtype``.
        """
        dev = types.device
        BT = B * T
        M = types.shape[0]
        with torch.no_grad():
            sink_b = _RC_SINK if dev.type == "cuda" else 1
            sink_bt = _RC_SINK if dev.type == "cuda" else 1
            row_id = torch.arange(M, device=dev, dtype=torch.long)
            sink_b_rows = B + (row_id & (sink_b - 1))
            sink_bt_rows = BT + (row_id & (sink_bt - 1))

            tok_ok = (dest >= 0) & (dest < BT)
            tok_idx = torch.where(tok_ok, dest, 0)
            b_tok = (tok_idx // T).clamp(0, B - 1)

            rel0 = rel[:, 0].long()
            rel0_ok = (rel0 >= 0) & (rel0 < BT)
            rel0_tok = torch.where(rel0_ok, rel0, 0)
            rel0_b = (rel0_tok // T).clamp(0, B - 1)

            # ---- 1. GLOBAL, DECISION, and acting SEAT per sample (B,) ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_dec = (types == int(Ent.DECISION)) & tok_ok
            gd_vals = torch.stack(
                [
                    torch.where(is_glob, (raw[:, self._g_in_combat] == 1).float(), 0.0),
                    torch.where(is_glob, raw[:, self._g_round].float().clamp_min(1.0), 0.0),
                    torch.where(is_dec, raw[:, self._dec_prompt_key].float().clamp_min(0.0), 0.0),
                    torch.where(is_dec, raw[:, self._dec_act_seat].float().clamp(0.0, 3.0), 0.0),
                ],
                dim=1,
            )
            gd_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob | is_dec, b_tok, sink_b_rows), gd_vals
            )[:B]
            in_combat_b = gd_b[:, 0] > 0.5
            combat_round_b = gd_b[:, 1].clamp_min(1.0)
            prompt_key_b = gd_b[:, 2].long().clamp(0, self._prompt_polarity.shape[0] - 1)
            act_seat_b = gd_b[:, 3].long().clamp(0, 3)

            in_combat_tok = in_combat_b[b_tok]
            act_seat_tok = act_seat_b[b_tok]

            is_act_seat = (
                (types == int(Ent.SEAT))
                & tok_ok
                & (raw[:, self._s_seat].long() == act_seat_tok)
            )
            seat_vals = torch.stack(
                [
                    torch.where(is_act_seat, raw[:, self._s_energy].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_stars].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_stars_gained].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_cards_played].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_hp].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_max_hp].float().clamp_min(1.0), 0.0),
                ],
                dim=1,
            )
            seat_b = torch.zeros((B + sink_b, 6), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_act_seat, b_tok, sink_b_rows), seat_vals
            )[:B]
            cur_energy_b = seat_b[:, 0]
            cur_stars_b = seat_b[:, 1]
            stars_gained_turn_b = seat_b[:, 2]
            cards_played_turn_b = seat_b[:, 3]
            player_hp_ratio_b = (seat_b[:, 4] / seat_b[:, 5].clamp_min(1.0)).clamp(0.0, 1.0)

            # ---- 2. CREATURES (acting player + living hittable enemies + boss identities) ----
            is_cr = (types == int(Ent.CREATURE)) & tok_ok & in_combat_tok
            cr_kind = raw[:, self._cr_kind].long()
            cr_hp = raw[:, self._cr_hp].float()
            cr_blk = raw[:, self._cr_block].float().clamp_min(0.0)
            cr_model = raw[:, self._cr_model].long()

            is_act_player_cr = (
                is_cr
                & (cr_kind == int(CreatureKind.PLAYER))
                & (raw[:, self._cr_seat].long() == act_seat_tok)
            )
            is_foe_alive = (
                is_cr
                & (cr_kind == int(CreatureKind.ENEMY))
                & (raw[:, self._cr_alive] == 1)
                & (raw[:, self._cr_hit] == 1)
                & (cr_hp > 0.0)
            )
            tok_is_act_player = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_act_player_cr, tok_idx, sink_bt_rows), True
            )[:BT]
            tok_is_foe_alive = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_foe_alive, tok_idx, sink_bt_rows), True
            )[:BT]

            is_kd_foe = is_foe_alive & (cr_model == self._mod_kd) & (self._mod_kd > 0)
            is_queen_foe = is_foe_alive & (cr_model == self._mod_queen) & (self._mod_queen > 0)
            is_amalgam_foe = is_foe_alive & (cr_model == self._mod_amalgam) & (self._mod_amalgam > 0)
            foe_ehp_row = (cr_hp.clamp_min(0.0) + cr_blk) * is_foe_alive.float()

            foe_agg_vals = torch.stack(
                [
                    is_foe_alive.float(),
                    is_kd_foe.float(),
                    is_queen_foe.float(),
                    is_amalgam_foe.float(),
                ],
                dim=1,
            )
            foe_agg_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_foe_alive, b_tok, sink_b_rows), foe_agg_vals
            )[:B]
            n_alive_foes_b = foe_agg_b[:, 0]
            has_kd_b = foe_agg_b[:, 1] > 0.5
            has_queen_b = foe_agg_b[:, 2] > 0.5
            has_amalgam_b = foe_agg_b[:, 3] > 0.5
            queen_and_amalgam_b = has_queen_b & has_amalgam_b

            weakest_foe_ehp_b = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_foe_alive, b_tok, sink_b_rows),
                torch.where(is_foe_alive, foe_ehp_row, 1e9),
                reduce="amin",
                include_self=True,
            )[:B]
            has_foe_b = weakest_foe_ehp_b < 1e8
            max_foe_ehp_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_foe_alive, b_tok, sink_b_rows),
                foe_ehp_row,
                reduce="amax",
                include_self=True,
            )[:B]

            # ---- 3. POWERS on acting player (B, 12) and per-enemy creature (BT, 4) ----
            is_pow = (types == int(Ent.POWER)) & rel0_ok & in_combat_b[rel0_b]
            pw_pid = raw[:, self._pw_pid].long()
            pw_amt = raw[:, self._pw_amt].float()
            pw_amt_pos = pw_amt.clamp_min(0.0)
            pw_on_p = is_pow & tok_is_act_player[rel0_tok]
            pw_on_e = is_pow & tok_is_foe_alive[rel0_tok]
            pw_p_f = pw_on_p.float()
            pw_e_f = pw_on_e.float()

            def _peq(pid: int) -> Tensor:
                return (pw_pid == pid) & (pid > 0)

            pw_p_vals = torch.stack(
                [
                    torch.where(_peq(self._id_pw_black_hole), pw_amt_pos, 0.0),          # 0: BlackHole
                    torch.where(_peq(self._id_pw_child_stars), pw_amt_pos, 0.0),         # 1: ChildOfTheStars
                    torch.where(_peq(self._id_pw_sealed_throne), pw_amt_pos, 0.0),       # 2: TheSealedThrone
                    torch.where(_peq(self._id_pw_parry), pw_amt_pos, 0.0),               # 3: Parry
                    torch.where(_peq(self._id_pw_seeking_edge), pw_amt_pos.clamp_min(1.0), 0.0),  # 4: SeekingEdge
                    torch.where(_peq(self._id_pw_sword_sage), pw_amt_pos, 0.0),          # 5: SwordSage
                    torch.where(_peq(self._id_pw_arsenal), pw_amt_pos, 0.0),             # 6: Arsenal
                    torch.where(_peq(self._id_pw_pillar_cr), pw_amt_pos, 0.0),           # 7: PillarOfCreation
                    torch.where(_peq(self._id_pw_disintegration), pw_amt_pos, 0.0),      # 8: Disintegration
                    torch.where(_peq(self._id_pw_sloth), 1.0, 0.0),                      # 9: Sloth (DisplayAmt may be 0!)
                    torch.where(_peq(self._id_pw_mind_rot), pw_amt_pos.clamp_min(1.0), 0.0),      # 10: MindRot
                    torch.where(_peq(self._id_pw_waste_away), pw_amt_pos.clamp_min(1.0), 0.0),    # 11: WasteAway
                ],
                dim=1,
            ) * pw_p_f.unsqueeze(1)
            pw_p_b = torch.zeros((B + sink_b, 12), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_p, rel0_b, sink_b_rows), pw_p_vals
            )[:B]
            black_hole_amt_b = pw_p_b[:, 0]
            child_stars_amt_b = pw_p_b[:, 1]
            sealed_throne_amt_b = pw_p_b[:, 2]
            parry_amt_b = pw_p_b[:, 3]
            has_seeking_edge_b = pw_p_b[:, 4] > 0.5
            arsenal_amt_b = pw_p_b[:, 6]
            pillar_cr_amt_b = pw_p_b[:, 7]
            disint_amt_b = pw_p_b[:, 8]
            has_sloth_b = pw_p_b[:, 9] > 0.5
            mind_rot_amt_b = pw_p_b[:, 10]
            waste_away_amt_b = pw_p_b[:, 11]

            pw_e_vals = torch.stack(
                [
                    torch.where(_peq(self._id_pw_conqueror), pw_amt_pos.clamp_min(1.0), 0.0),  # 0: Conqueror (2x SB)
                    torch.where(_peq(self._id_pw_vuln), pw_amt_pos, 0.0),                     # 1: Vulnerable (1.5x)
                    torch.where(_peq(self._id_pw_enrage), pw_amt_pos, 0.0),                   # 2: Enrage (TestSubject)
                    torch.where(_peq(self._id_pw_withering), pw_amt_pos, 0.0),                # 3: WitheringPresence
                ],
                dim=1,
            ) * pw_e_f.unsqueeze(1)
            cr_pw_tok = torch.zeros((BT + sink_bt, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_e, rel0_tok, sink_bt_rows), pw_e_vals
            )[:BT]
            cr_pw_row = cr_pw_tok[tok_idx]
            e_conq_row = cr_pw_row[:, 0] > 0.5
            e_vuln_row = cr_pw_row[:, 1] > 0.5
            e_enrage_row = cr_pw_row[:, 2]
            e_wp_row = cr_pw_row[:, 3]

            is_wp_e = pw_on_e & _peq(self._id_pw_withering) & (pw_amt > 0.0)
            wp_min_b = torch.full((B + sink_b,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_wp_e, rel0_b, sink_b_rows),
                torch.where(is_wp_e, pw_amt, 999.0),
                reduce="amin",
                include_self=True,
            )[:B]
            has_wp_b = wp_min_b < 900.0
            wp_is_one_b = has_wp_b & (wp_min_b <= 1.5)
            wp_is_two_b = has_wp_b & (wp_min_b > 1.5) & (wp_min_b <= 2.5)
            # Verified Aeonglass.cs: Wither upgrades every 3 rounds (turns 1-3=3, 4-6=6, 7-9=9, ...)
            next_wither_dmg_b = 3.0 * (1.0 + ((combat_round_b - 1.0) / 3.0).floor())

            foe_pw_b_vals = torch.stack(
                [
                    torch.where(is_foe_alive & e_conq_row, 1.0, 0.0),
                    torch.where(is_foe_alive, e_enrage_row, 0.0),
                ],
                dim=1,
            )
            foe_pw_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_foe_alive, b_tok, sink_b_rows), foe_pw_b_vals
            )[:B]
            any_foe_conq_b = foe_pw_b[:, 0] > 0.5
            enrage_stacks_b = foe_pw_b[:, 1]

            # ---- 4. Owned RELICS (GalacticDust, MiniRegent, Regalite) ----
            is_rel_own = (
                (types == int(Ent.RELIC))
                & tok_ok
                & in_combat_tok
                & (raw[:, self._r_zone] == int(ItemZone.OWNED))
                & (raw[:, self._r_seat].long() == act_seat_tok)
                & ((raw[:, self._r_flags] & int(RelicFlag.USED_UP)) == 0)
            )
            r_rid = raw[:, self._r_rid].long()
            is_gd = is_rel_own & (r_rid == self._id_rel_galactic_dust) & (self._id_rel_galactic_dust > 0)
            is_mr = is_rel_own & (r_rid == self._id_rel_mini_regent) & (self._id_rel_mini_regent > 0)
            is_reg = is_rel_own & (r_rid == self._id_rel_regalite) & (self._id_rel_regalite > 0)
            rel_vals = torch.stack(
                [
                    is_gd.float(),
                    torch.where(is_gd, raw[:, self._r_cnt].float().clamp(0.0, 9.0), 0.0),
                    is_mr.float(),
                    is_reg.float(),
                ],
                dim=1,
            )
            rel_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_gd | is_mr | is_reg, b_tok, sink_b_rows), rel_vals
            )[:B]
            has_gd_b = rel_b[:, 0] > 0.5
            gd_ctr_b = rel_b[:, 1]
            has_mini_regent_b = rel_b[:, 2] > 0.5
            has_regalite_b = rel_b[:, 3] > 0.5

            # ---- 5. Card Ent.VAR extraction (Damage, HitCount, CalculatedForge, CalculatedDamage) ----
            is_var = (types == int(Ent.VAR)) & rel0_ok & in_combat_b[rel0_b]
            v_is_ench = ((raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) != 0) & is_var
            v_ok = is_var & (~v_is_ench) & (raw[:, self._v_tgt] < 0)
            v_vid = raw[:, self._v_vid].long()
            v_shown = raw[:, self._v_shown].float().clamp_min(0.0)
            v_dmg = v_ok & (v_vid == self._id_var_damage) & (self._id_var_damage > 0)
            v_hits = v_ok & (v_vid == self._id_var_hits) & (self._id_var_hits > 0)
            v_cforge = v_ok & (v_vid == self._id_var_calc_forge) & (self._id_var_calc_forge > 0)
            v_cdmg = v_ok & (v_vid == self._id_var_calc_dmg) & (self._id_var_calc_dmg > 0)
            var_vals = torch.stack(
                [
                    torch.where(v_dmg, v_shown, 0.0),
                    torch.where(v_hits, v_shown, 0.0),
                    torch.where(v_cforge, v_shown, 0.0),
                    torch.where(v_cdmg, v_shown, 0.0),
                ],
                dim=1,
            )
            var_tok = torch.zeros((BT + sink_bt, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(v_dmg | v_hits | v_cforge | v_cdmg, rel0_tok, sink_bt_rows), var_vals
            )[:BT]

            # ---- 6. CARDS: Sovereign Blade state, Star-economy & Forge summaries ----
            is_card = (types == int(Ent.CARD)) & tok_ok
            c_own = is_card & in_combat_tok & (raw[:, self._c_seat].long() == act_seat_tok)
            c_zone = raw[:, self._c_zone].long()
            is_hand = c_own & (c_zone == int(Zone.HAND))
            is_choice = c_own & (c_zone == int(Zone.CHOICE))

            cid = torch.where(is_card, raw[:, self._c_id].long(), 0).clamp(0, self._n_card_rows - 1)
            c_upg = raw[:, self._c_upg].long().clamp(0, 1)
            c_can_play = is_hand & ((raw[:, self._c_hflags] & int(HandFlag.CAN_PLAY)) != 0)
            c_is_x_e = (raw[:, self._c_cflags] & int(CostFlag.COSTS_X)) != 0
            c_ecost = torch.where(c_is_x_e, cur_energy_b[b_tok], raw[:, self._c_ecost].float().clamp_min(0.0))
            c_is_x_s = (raw[:, self._c_cflags] & int(CostFlag.STAR_X)) != 0
            c_raw_scost = raw[:, self._c_scost].float().clamp_min(0.0)
            c_star_cost = torch.where(c_is_x_s, cur_stars_b[b_tok], c_raw_scost)
            c_rep = raw[:, self._c_replay].float().clamp_min(0.0)

            v_row = var_tok[tok_idx]
            c_var_dmg = v_row[:, 0]
            c_var_hits = v_row[:, 1]
            c_var_cforge = v_row[:, 2]
            c_var_cdmg = v_row[:, 3]

            c_base_star_gain = self._card_star_gain[cid, c_upg]
            c_base_forge = self._card_forge_amt[cid, c_upg]
            c_creates_cnt = self._card_creates_cnt[cid, c_upg]
            c_e_gain = self._card_energy_gain[cid, c_upg]
            c_is_skill = self._card_is_skill[cid]
            c_is_single_atk = self._card_is_single_tgt_atk[cid]
            c_is_status = self._card_is_status[cid]
            c_is_curse = self._card_is_curse[cid]
            c_is_basic = self._card_is_basic[cid]
            c_is_draw = self._card_is_draw[cid]
            c_is_e_relief = self._card_is_energy_relief[cid]
            c_is_future_star = self._card_is_future_star[cid]

            def _ceq(card_id: int) -> Tensor:
                return (cid == card_id) & (card_id > 0)

            c_is_sb = _ceq(self._id_sb)
            c_is_conq = _ceq(self._id_conqueror)
            c_is_sforth = _ceq(self._id_summon_forth)
            c_is_parry = _ceq(self._id_parry_card)
            c_is_sedge = _ceq(self._id_seeking_edge_card)
            c_is_ssage = _ceq(self._id_sword_sage_card)
            c_is_furnace = _ceq(self._id_furnace_card)
            c_is_smith = _ceq(self._id_the_smith)
            c_is_bis = _ceq(self._id_beat_into_shape)
            c_is_supermassive = _ceq(self._id_supermassive)
            c_is_radiate = _ceq(self._id_radiate)
            c_is_stardust = _ceq(self._id_stardust) | c_is_x_s
            c_is_rgamble = _ceq(self._id_royal_gamble)
            c_is_align = _ceq(self._id_alignment)
            c_is_kb = _ceq(self._id_knockout_blow)
            c_is_bh_card = _ceq(self._id_black_hole_card)
            c_is_cs_card = _ceq(self._id_child_stars_card)
            c_is_st_card = _ceq(self._id_sealed_throne_card)
            c_is_arsenal_card = _ceq(self._id_arsenal_card)
            c_is_pillar_card = _ceq(self._id_pillar_cr_card)

            c_forge_amt = torch.where(c_is_bis & (c_var_cforge > 0.5), c_var_cforge, c_base_forge)

            # Sovereign Blade aggregates across combat piles
            is_sb_own = c_own & c_is_sb
            is_sb_hand = is_sb_own & (c_zone == int(Zone.HAND))
            is_sb_non_exh = is_sb_own & (
                (c_zone == int(Zone.HAND))
                | (c_zone == int(Zone.DRAW))
                | (c_zone == int(Zone.DISCARD))
                | (c_zone == int(Zone.PLAY))
            )
            is_sb_other_pile = is_sb_own & (
                (c_zone == int(Zone.DRAW))
                | (c_zone == int(Zone.DISCARD))
                | (c_zone == int(Zone.EXHAUST))
            )
            sb_base_d_row = torch.where(c_var_dmg > 0.5, c_var_dmg, 10.0)
            sb_hits_row = torch.where(c_var_hits > 0.5, c_var_hits, 1.0)
            sb_mult_row = sb_hits_row * (1.0 + c_rep)
            sb_tot_d_row = torch.where(is_sb_non_exh, sb_base_d_row * sb_mult_row, 0.0)

            sb_cnt_vals = torch.stack(
                [
                    is_sb_hand.float(),
                    is_sb_non_exh.float(),
                    is_sb_other_pile.float(),
                ],
                dim=1,
            )
            sb_cnt_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_sb_own, b_tok, sink_b_rows), sb_cnt_vals
            )[:B]
            sb_in_hand_b = sb_cnt_b[:, 0] > 0.5
            sb_exists_non_exh_b = sb_cnt_b[:, 1] > 0.5
            sb_in_other_pile_b = sb_cnt_b[:, 2] > 0.5

            sb_max_dmg_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(is_sb_non_exh, b_tok, sink_b_rows), sb_tot_d_row, reduce="amax", include_self=True
            )[:B]
            sb_max_base_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sb_non_exh, b_tok, sink_b_rows),
                torch.where(is_sb_non_exh, sb_base_d_row, 0.0),
                reduce="amax",
                include_self=True,
            )[:B]
            sb_max_mult_b = torch.ones(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sb_non_exh, b_tok, sink_b_rows),
                torch.where(is_sb_non_exh, sb_mult_row, 1.0),
                reduce="amax",
                include_self=True,
            )[:B]
            sb_max_rep_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sb_non_exh, b_tok, sink_b_rows),
                torch.where(is_sb_non_exh, c_rep, 0.0),
                reduce="amax",
                include_self=True,
            )[:B]
            sb_min_ecost_raw = torch.full((B + sink_b,), 99.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sb_hand, b_tok, sink_b_rows),
                torch.where(is_sb_hand, c_ecost, 99.0),
                reduce="amin",
                include_self=True,
            )[:B]
            sb_min_ecost_hand_b = torch.where(sb_in_hand_b, sb_min_ecost_raw, 2.0)
            sb_min_ecost_other_raw = torch.full((B + sink_b,), 99.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sb_other_pile, b_tok, sink_b_rows),
                torch.where(is_sb_other_pile, c_ecost, 99.0),
                reduce="amin",
                include_self=True,
            )[:B]
            sb_min_ecost_other_b = torch.where(sb_in_other_pile_b, sb_min_ecost_other_raw, 2.0)

            # Effective per-card Star gain (incl. TheSealedThronePower for playable hand cards)
            st_tok = sealed_throne_amt_b[b_tok]
            c_eff_star_gain = c_base_star_gain + torch.where(c_can_play, st_tok, 0.0)
            c_net_star_delta = c_eff_star_gain - c_star_cost
            c_rem_energy = cur_energy_b[b_tok] - c_ecost + c_e_gain

            # Exact O(B*T) causal Star-locked hand-card unlock table (deficits 1..7 x energy tiers 0, 1, >=2)
            cur_stars_tok = cur_stars_b[b_tok]
            c_star_locked = is_hand & (~c_can_play) & (c_raw_scost > cur_stars_tok + 0.5)
            def_long = (c_raw_scost - cur_stars_tok).round().long().clamp(1, 7)
            oh_def = (def_long.unsqueeze(1) == self._def_range).float()  # (M, 7)
            locked_f = c_star_locked.float().unsqueeze(1)
            locked_e0 = oh_def * ((c_ecost <= 0.5).float().unsqueeze(1) * locked_f)
            locked_e1 = oh_def * (((c_ecost > 0.5) & (c_ecost <= 1.5)).float().unsqueeze(1) * locked_f)
            locked_e2 = oh_def * ((c_ecost > 1.5).float().unsqueeze(1) * locked_f)
            locked_21 = torch.cat([locked_e0, locked_e1, locked_e2], dim=1)  # (M, 21)
            locked_b = torch.zeros((B + sink_b, 21), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_star_locked, b_tok, sink_b_rows), locked_21
            )[:B].view(B, 3, 7)
            cum_locked = torch.cat(
                [torch.zeros((B, 3, 1), device=dev, dtype=torch.float32), locked_b.cumsum(dim=2)],
                dim=2,
            )  # (B, 3, 8)

            net_gain_k = c_net_star_delta.floor().long().clamp(0, 7)
            u_e0 = cum_locked[b_tok, 0, net_gain_k]
            u_e1 = cum_locked[b_tok, 1, net_gain_k]
            u_e2 = cum_locked[b_tok, 2, net_gain_k]
            c_unlocked_cnt = torch.where(
                c_can_play & (c_net_star_delta > 0.5),
                u_e0 + (c_rem_energy >= 1.0).float() * u_e1 + (c_rem_energy >= 2.0).float() * u_e2,
                0.0,
            )

            # Max playable net star gain leaving >=0, >=1, >=2 energy (for spender_unlockable_this_turn)
            gain_pos = torch.where(c_can_play, c_net_star_delta.clamp_min(0.0), 0.0)
            max_gain_e0_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(c_can_play, b_tok, sink_b_rows), gain_pos, reduce="amax", include_self=True
            )[:B]
            max_gain_e1_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_can_play & (c_rem_energy >= 1.0), b_tok, sink_b_rows),
                torch.where(c_rem_energy >= 1.0, gain_pos, 0.0),
                reduce="amax",
                include_self=True,
            )[:B]
            max_gain_e2_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_can_play & (c_rem_energy >= 2.0), b_tok, sink_b_rows),
                torch.where(c_rem_energy >= 2.0, gain_pos, 0.0),
                reduce="amax",
                include_self=True,
            )[:B]
            def_float = (c_raw_scost - cur_stars_tok).clamp_min(0.0)
            c_unlockable_this_turn = c_star_locked & (
                ((c_ecost <= 0.5) & (max_gain_e0_b[b_tok] >= def_float - 1e-4))
                | ((c_ecost > 0.5) & (c_ecost <= 1.5) & (max_gain_e1_b[b_tok] >= def_float - 1e-4))
                | ((c_ecost > 1.5) & (max_gain_e2_b[b_tok] >= def_float - 1e-4))
            )

            # Hand-level summaries for causal ordering across Stars / Forge / Creation / BlackHole
            c_is_sb_buff = c_can_play & (
                (c_forge_amt > 0.5) | c_is_conq | c_is_parry | c_is_sedge | c_is_ssage
            )
            c_sb_buff_leaves_e = c_is_sb_buff & (c_rem_energy >= sb_min_ecost_hand_b[b_tok] - 1e-4)
            c_creates_eff = c_creates_cnt + torch.where(
                (c_forge_amt > 0.5) & (~sb_exists_non_exh_b[b_tok]), 1.0, 0.0
            )
            c_is_play_non_sd_spender = c_can_play & (c_raw_scost > 0.5)
            c_is_play_star_gen_card = c_can_play & (c_eff_star_gain > 0.5) & (~c_is_radiate)
            c_is_e_locked = is_hand & (~c_can_play) & (c_ecost > cur_energy_b[b_tok] + 0.5) & (c_raw_scost <= cur_stars_tok + 0.5)
            c_bh_trig_card = ((c_eff_star_gain > 0.5).float() + (c_star_cost > 0.5).float()) * c_can_play.float()

            hand_sum_vals = torch.stack(
                [
                    (c_can_play & c_is_radiate).float(),                     # 0: has_play_radiate
                    c_is_play_star_gen_card.float(),                         # 1: n_play_star_gen
                    c_is_play_non_sd_spender.float(),                        # 2: n_play_non_sd_spender
                    (c_can_play & c_is_rgamble).float(),                     # 3: has_play_rgamble
                    (c_can_play & c_is_supermassive).float(),                # 4: has_play_supermassive
                    (c_can_play & (c_creates_eff > 0.5)).float(),            # 5: n_play_creation
                    c_is_e_locked.float(),                                   # 6: has_e_locked
                    c_sb_buff_leaves_e.float(),                              # 7: n_sb_buff_before_sb
                    c_can_play.float(),                                      # 8: n_playable_hand
                    (c_can_play & c_is_kb).float(),                          # 9: has_play_kb
                    torch.where(c_can_play & c_is_kb, torch.where(c_upg > 0, 38.0, 30.0), 0.0),  # 10: kb_dmg
                    c_bh_trig_card,                                          # 11: sum_play_bh_trigs
                    c_unlockable_this_turn.float(),                          # 12: n_unlockable_spenders
                    (c_can_play & ((c_ecost >= 1.0) | (c_raw_scost > 0.5) | (c_forge_amt > 0.5) | (c_base_star_gain > 0.5))).float(),  # 13: n_high_impact
                ],
                dim=1,
            )
            hand_sum_b = torch.zeros((B + sink_b, 14), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_hand, b_tok, sink_b_rows), hand_sum_vals
            )[:B]
            has_play_radiate_b = hand_sum_b[:, 0] > 0.5
            n_play_star_gen_b = hand_sum_b[:, 1]
            n_play_non_sd_spender_b = hand_sum_b[:, 2]
            has_play_rgamble_b = hand_sum_b[:, 3] > 0.5
            has_play_supermassive_b = hand_sum_b[:, 4] > 0.5
            n_play_creation_b = hand_sum_b[:, 5]
            has_e_locked_b = hand_sum_b[:, 6] > 0.5
            has_sb_buff_before_sb_b = hand_sum_b[:, 7] > 0.5
            n_playable_hand_b = hand_sum_b[:, 8]
            has_play_kb_b = hand_sum_b[:, 9] > 0.5
            kb_dmg_b = hand_sum_b[:, 10].clamp(0.0, 38.0)
            max_bh_aoe_b = black_hole_amt_b * (hand_sum_b[:, 11] + hand_sum_b[:, 12].clamp_max(1.0))
            has_high_impact_b = hand_sum_b[:, 13] > 0.5

            # ---- 7. BRANCH 1: Zone.HAND Ent.CARD (28 causal dims) ----
            # Group A: Stars Economy Causal Sequencing (0..11)
            h_cur_stars_sym = _symlog(cur_stars_tok) / 3.0  # [0]
            kb_can_kill_any = has_foe_b[b_tok] & (
                torch.where(c_upg > 0, 38.0, 30.0) >= weakest_foe_ehp_b[b_tok] - 1e-4
            )
            h_star_gain = (
                (c_eff_star_gain / 4.0).clamp(0.0, 2.5)
                + torch.where(c_is_kb & c_can_play & kb_can_kill_any, 1.25, 0.0)
            )  # [1]
            h_star_cost = (c_star_cost / 5.0).clamp(0.0, 2.0)  # [2]
            h_unlocks_spender = c_unlocked_cnt.clamp(0.0, 3.0)  # [3]
            h_unlockable_spender = c_unlockable_this_turn.float()  # [4]

            # Exact BlackHolePower AoE damage triggered by this card (BlackHolePower.cs)
            bh_trigs_self = (c_eff_star_gain > 0.5).float() + (c_star_cost > 0.5).float()
            h_bh_aoe = _symlog(black_hole_amt_b[b_tok] * bh_trigs_self) / 3.0  # [5]

            # Exact ChildOfTheStarsPower + GalacticDust Block gain (ChildOfTheStarsPower.cs / GalacticDust.cs)
            cots_blk = child_stars_amt_b[b_tok] * c_star_cost
            gd_blk = torch.where(
                has_gd_b[b_tok] & (c_star_cost > 0.5),
                10.0 * ((gd_ctr_b[b_tok] + c_star_cost) / 10.0).floor(),
                0.0,
            )
            h_cots_blk = _symlog(cots_blk + gd_blk) / 3.0  # [6]

            # Radiate sequencing: Star-gen BEFORE Radiate (+), warn on Radiate while Star-gen remains (-)
            other_play_star_gen = (n_play_star_gen_b[b_tok] - c_is_play_star_gen_card.float()) > 0.5
            h_radiate_seq = torch.where(
                c_is_radiate,
                torch.where(
                    other_play_star_gen | (stars_gained_turn_b[b_tok] < 0.5),
                    -1.0,
                    _symlog(stars_gained_turn_b[b_tok]) / 2.0,
                ),
                torch.where(
                    has_play_radiate_b[b_tok] & c_is_play_star_gen_card,
                    (c_eff_star_gain / 3.0).clamp(0.0, 2.0),
                    0.0,
                ),
            )  # [7]

            # Star waste / premature drain warning
            sd_zero_waste = c_is_stardust & (cur_stars_tok < 0.5)
            sd_drain_others = c_is_stardust & (cur_stars_tok > 0.5) & (n_play_non_sd_spender_b[b_tok] > 0.5)
            rg_lockout = (
                c_can_play
                & (~c_is_rgamble)
                & (c_star_cost > 0.5)
                & has_play_rgamble_b[b_tok]
                & ((cur_stars_tok - c_star_cost) < 4.5)
            )
            rad_zero_waste = c_is_radiate & (stars_gained_turn_b[b_tok] < 0.5)
            h_star_waste = torch.where(
                sd_zero_waste | rad_zero_waste,
                1.0,
                torch.where(rg_lockout, 0.85, torch.where(sd_drain_others, 0.75, 0.0)),
            )  # [8]

            # Play Star / Creation scaling Powers BEFORE cards that trigger them THIS turn
            bh_has_follow = (
                ((n_play_star_gen_b[b_tok] + n_play_non_sd_spender_b[b_tok]) > 0.5)
                & (c_rem_energy >= 0.0)
            )
            cs_has_follow = (n_play_non_sd_spender_b[b_tok] > 0.5) & (c_rem_energy >= 0.0)
            st_has_follow = (n_playable_hand_b[b_tok] > 1.5) & (c_rem_energy >= 0.0)
            cr_has_follow = (n_play_creation_b[b_tok] > 0.5) & (c_rem_energy >= 0.0)
            h_play_power_first = torch.where(
                c_can_play
                & (
                    (c_is_bh_card & bh_has_follow)
                    | (c_is_cs_card & cs_has_follow)
                    | (c_is_st_card & st_has_follow)
                    | ((c_is_arsenal_card | c_is_pillar_card) & cr_has_follow)
                ),
                1.0,
                0.0,
            )  # [9]

            # Supermassive live scaling & Creation-before-Supermassive / Arsenal / Pillar / Regalite synergy
            has_cr_payoff_pw = (arsenal_amt_b[b_tok] > 0.5) | (pillar_cr_amt_b[b_tok] > 0.5) | has_regalite_b[b_tok]
            h_supermassive_cr = torch.where(
                c_is_supermassive,
                torch.where(
                    n_play_creation_b[b_tok] > 0.5,
                    -0.5,
                    _symlog(torch.where(c_var_cdmg > 0.5, c_var_cdmg, 5.0)) / 3.0,
                ),
                torch.where(
                    c_can_play & (c_creates_eff > 0.5) & (has_play_supermassive_b[b_tok] | has_cr_payoff_pw),
                    (c_creates_eff / 2.0).clamp(0.25, 2.0),
                    0.0,
                ),
            )  # [10]

            # Alignment (Star->Energy unlock), RoyalGamble (+4 net Stars), MiniRegent first-spend
            h_star_tempo = (
                torch.where(c_is_align & c_can_play & has_e_locked_b[b_tok], 1.25, 0.0)
                + torch.where(c_is_rgamble & c_can_play, 1.0, 0.0)
                + torch.where(c_can_play & (c_star_cost > 0.5) & has_mini_regent_b[b_tok], 0.5, 0.0)
            )  # [11]

            # Group B: Forge / Sovereign Blade Causal Sequencing (12..21)
            sb_eff_dmg_b = sb_max_dmg_b * torch.where(any_foe_conq_b, 2.0, 1.0)
            sb_eff_dmg_tok = sb_eff_dmg_b[b_tok]
            sb_in_hand_tok = sb_in_hand_b[b_tok]
            sb_exists_tok = sb_exists_non_exh_b[b_tok]
            sb_other_tok = sb_in_other_pile_b[b_tok]
            sb_min_e_tok = sb_min_ecost_hand_b[b_tok]

            h_sb_dmg_sym = _symlog(sb_eff_dmg_tok) / 3.0  # [12]
            h_has_sb_hand = sb_in_hand_tok.float()  # [13]
            h_card_forge = _symlog(c_forge_amt) / 3.0  # [14]

            # Play Forge / Conqueror / Parry / SeekingEdge / SwordSage BEFORE SovereignBlade!
            buff_order_val = torch.where(
                c_is_conq | c_is_parry | c_is_sedge | c_is_ssage,
                ((c_forge_amt * sb_max_mult_b[b_tok]) / 15.0).clamp(0.8, 2.0),
                ((c_forge_amt * sb_max_mult_b[b_tok]) / 15.0).clamp(0.4, 2.0),
            )
            h_play_forge_before_sb = torch.where(
                c_is_sb,
                torch.where(has_sb_buff_before_sb_b[b_tok], -1.0, 0.0),
                torch.where(
                    sb_in_hand_tok & c_sb_buff_leaves_e,
                    buff_order_val,
                    0.0,
                ),
            )  # [15]

            # First Forge creates a 10+forge Retain SovereignBlade directly into Hand!
            h_forge_creates_sb = torch.where(
                c_can_play & (c_forge_amt > 0.5) & (~sb_exists_tok),
                torch.where(c_rem_energy >= 2.0, 1.5, 1.0),
                0.0,
            )  # [16]

            # Parry Block on SovereignBlade (and playing Parry BEFORE SB this turn)
            parry_card_amt = torch.where(c_upg > 0, 14.0, 10.0)
            h_parry_blk = torch.where(
                c_is_sb,
                _symlog(parry_amt_b[b_tok] * (1.0 + c_rep)) / 3.0,
                torch.where(
                    c_is_parry & c_can_play & sb_in_hand_tok & (c_rem_energy >= sb_min_e_tok - 1e-4),
                    _symlog(parry_card_amt * (1.0 + sb_max_rep_b[b_tok])) / 3.0,
                    0.0,
                ),
            )  # [17]

            # SummonForth tutors SovereignBlade from Draw/Discard/Exhaust into Hand!
            h_summon_forth = torch.where(
                c_is_sforth & c_can_play,
                torch.where(
                    sb_other_tok & (~sb_in_hand_tok),
                    torch.where(c_rem_energy >= sb_min_ecost_other_b[b_tok] - 1e-4, 1.5, 1.0),
                    torch.where(sb_in_hand_tok & (~sb_other_tok), -0.5, 0.25),
                ),
                0.0,
            )  # [18]

            # Conqueror 2x SovereignBlade synergy (apply before SB; cash in on SB when active!)
            h_conq_synergy = torch.where(
                c_is_conq & c_can_play,
                torch.where(
                    sb_in_hand_tok & (c_rem_energy >= sb_min_e_tok - 1e-4),
                    (1.0 + _symlog(sb_max_dmg_b[b_tok]) / 3.0).clamp(1.0, 2.5),
                    torch.where(~sb_exists_tok, 0.5, 0.25),
                ),
                torch.where(
                    c_is_sb & any_foe_conq_b[b_tok],
                    1.5,
                    0.0,
                ),
            )  # [19]

            # SovereignBlade lethal (or Forge/Conqueror/SwordSage pushing SB over lethal THIS turn!)
            weak_ehp_tok = weakest_foe_ehp_b[b_tok].clamp_min(1.0)
            has_foe_tok = has_foe_b[b_tok]
            sb_after_buff = (
                (sb_max_base_b[b_tok] + c_forge_amt)
                * (sb_max_mult_b[b_tok] + torch.where(c_is_ssage, 1.0, 0.0))
                * torch.where(c_is_conq | any_foe_conq_b[b_tok], 2.0, 1.0)
            )
            buff_pushes_lethal = (
                has_foe_tok
                & sb_in_hand_tok
                & c_sb_buff_leaves_e
                & (sb_eff_dmg_tok < weak_ehp_tok - 1e-4)
                & (sb_after_buff >= weak_ehp_tok - 1e-4)
            )
            sb_aoe_wipe = (
                has_seeking_edge_b[b_tok]
                & (n_alive_foes_b[b_tok] >= 1.5)
                & (sb_eff_dmg_tok >= max_foe_ehp_b[b_tok] - 1e-4)
            )
            h_sb_lethal = torch.where(
                c_is_sb & has_foe_tok,
                torch.where(
                    sb_aoe_wipe,
                    1.5,
                    torch.where(
                        sb_eff_dmg_tok >= weak_ehp_tok - 1e-4,
                        1.0,
                        (sb_eff_dmg_tok / weak_ehp_tok).clamp(0.0, 0.99),
                    ),
                ),
                torch.where(buff_pushes_lethal, 1.0, 0.0),
            )  # [20]

            # Furnace / SeekingEdge / SwordSage / TheSmith engine signals
            h_sb_engine = (
                torch.where(
                    c_is_furnace & c_can_play,
                    torch.where(combat_round_b[b_tok] <= 4.5, 1.0, -0.5),
                    0.0,
                )
                + torch.where(c_is_sedge & c_can_play & (n_alive_foes_b[b_tok] >= 1.5), 1.0, 0.0)
                + torch.where(c_is_ssage & c_can_play & (sb_max_dmg_b[b_tok] >= 15.0), 1.0, 0.0)
                + torch.where(c_is_smith & c_can_play, 1.0, 0.0)
            )  # [21]

            # Group C: Knowledge Demon (A2 Boss) & Act 3 Boss Guards (22..27)
            rnd_tok = combat_round_b[b_tok]
            kd_curse_turn = has_kd_b[b_tok] & (
                (rnd_tok == 1.0) | (rnd_tok == 5.0) | (rnd_tok == 9.0)
            )
            h_kd_disint = (disint_amt_b[b_tok] / 10.0).clamp(0.0, 2.5) + torch.where(
                kd_curse_turn & (disint_amt_b[b_tok] < 0.5), 0.5, 0.0
            )  # [22]

            # SlothPower: hard 3-card/turn cap (penalize 0-cost non-engine fillers when better plays exist)
            sloth_left = (3.0 - cards_played_turn_b[b_tok]).clamp(0.0, 3.0)
            is_low_filler = (
                c_can_play
                & (c_ecost < 0.5)
                & (c_raw_scost < 0.5)
                & (c_forge_amt < 0.5)
                & (c_base_star_gain < 0.5)
                & (~c_is_sb)
            )
            h_kd_sloth = torch.where(
                has_sloth_b[b_tok],
                torch.where(is_low_filler & has_high_impact_b[b_tok], -1.0, sloth_left / 3.0),
                0.0,
            )  # [23]

            # MindRot (-draw/turn -> boost draw cards) & WasteAway (-max energy -> boost 0E star/energy relief)
            mr_sig = torch.where(
                mind_rot_amt_b[b_tok] > 0.5,
                torch.where(c_is_draw, 1.0, (0.3 * mind_rot_amt_b[b_tok]).clamp(0.0, 1.0)),
                0.0,
            )
            wa_sig = torch.where(
                waste_away_amt_b[b_tok] > 0.5,
                torch.where(
                    ((c_ecost < 0.5) & (c_raw_scost > 0.5)) | c_is_e_relief,
                    0.8,
                    0.2,
                ),
                0.0,
            )
            h_kd_mr_wa = (mr_sig + wa_sig).clamp(0.0, 2.0)  # [24]

            # Aeonglass WitheringPresence == 1 anti-spam guard (exact next Wither dmg = 3*(1+(r-1)//3))
            h_aeonglass_wp = torch.where(
                c_can_play & wp_is_one_b[b_tok],
                (next_wither_dmg_b[b_tok] / 9.0).clamp(0.0, 2.0),
                torch.where(c_can_play & wp_is_two_b[b_tok], 0.25, 0.0),
            )  # [25]

            # TestSubject Enrage Skill penalty
            h_enrage_skill = torch.where(
                c_can_play & c_is_skill & (enrage_stacks_b[b_tok] > 0.5),
                (enrage_stacks_b[b_tok] / 3.0).clamp(0.0, 2.0),
                0.0,
            )  # [26]

            # Queen + TorchHeadAmalgam guard (focus single-target attacks on Queen)
            h_queen_guard = torch.where(
                c_can_play & c_is_single_atk & queen_and_amalgam_b[b_tok],
                1.0,
                0.0,
            )  # [27]

            hand_row_feats = torch.stack(
                [
                    h_cur_stars_sym,
                    h_star_gain,
                    h_star_cost,
                    h_unlocks_spender,
                    h_unlockable_spender,
                    h_bh_aoe,
                    h_cots_blk,
                    h_radiate_seq,
                    h_star_waste,
                    h_play_power_first,
                    h_supermassive_cr,
                    h_star_tempo,
                    h_sb_dmg_sym,
                    h_has_sb_hand,
                    h_card_forge,
                    h_play_forge_before_sb,
                    h_forge_creates_sb,
                    h_parry_blk,
                    h_summon_forth,
                    h_conq_synergy,
                    h_sb_lethal,
                    h_sb_engine,
                    h_kd_disint,
                    h_kd_sloth,
                    h_kd_mr_wa,
                    h_aeonglass_wp,
                    h_enrage_skill,
                    h_queen_guard,
                ],
                dim=1,
            ) * is_hand.float().unsqueeze(1)

            hand_feats_bt = torch.zeros((BT + sink_bt, REGENT_HAND_NUMS), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_hand, tok_idx, sink_bt_rows), hand_row_feats
            )[:BT]
            is_hand_bt = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_hand, tok_idx, sink_bt_rows), True
            )[:BT]
            hand_mask_bt = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).to(dtype)

            # ---- 8. BRANCH 2: Combat Zone.CHOICE Ent.CARD (12 dims) ----
            ch_is_sb = c_is_sb.float()  # [0]
            ch_sb_or_forge_val = torch.where(
                c_is_sb,
                _symlog(torch.where(c_var_dmg > 0.5, c_var_dmg, sb_max_dmg_b[b_tok].clamp_min(10.0))) / 3.0,
                _symlog(c_forge_amt) / 3.0,
            )  # [1]
            ch_star_gen = (c_base_star_gain / 3.0).clamp(0.0, 1.5) + torch.where(
                c_is_future_star & (c_base_star_gain < 0.5), 0.5, 0.0
            )  # [2]
            ch_star_spender = (c_raw_scost / 5.0).clamp(0.0, 1.5) + torch.where(c_is_stardust, 0.5, 0.0)  # [3]
            ch_forge_card = (_symlog(c_forge_amt) / 3.0) + torch.where(
                c_is_furnace | c_is_parry | c_is_ssage, 0.5, 0.0
            )  # [4]
            ch_is_wither = _ceq(self._id_wither).float()  # [5]
            ch_is_status_curse = (c_is_status | c_is_curse).float()  # [6]
            ch_is_basic = c_is_basic.float()  # [7]
            ch_is_kd_disint = _ceq(self._id_disintegration_card).float()  # [8]
            ch_is_kd_other = (
                torch.where(_ceq(self._id_sloth_card), 1.0, 0.0)
                + torch.where(_ceq(self._id_waste_away_card), 0.6, 0.0)
                + torch.where(_ceq(self._id_mind_rot_card), 0.3, 0.0)
            )  # [9]
            ch_prompt_pol = self._prompt_polarity[prompt_key_b[b_tok]]  # [10]
            ch_hp_ratio = player_hp_ratio_b[b_tok]  # [11]

            choice_row_feats = torch.stack(
                [
                    ch_is_sb,
                    ch_sb_or_forge_val,
                    ch_star_gen,
                    ch_star_spender,
                    ch_forge_card,
                    ch_is_wither,
                    ch_is_status_curse,
                    ch_is_basic,
                    ch_is_kd_disint,
                    ch_is_kd_other,
                    ch_prompt_pol,
                    ch_hp_ratio,
                ],
                dim=1,
            ) * is_choice.float().unsqueeze(1)

            choice_feats_bt = torch.zeros(
                (BT + sink_bt, REGENT_CHOICE_NUMS), device=dev, dtype=torch.float32
            ).index_add(0, torch.where(is_choice, tok_idx, sink_bt_rows), choice_row_feats)[:BT]
            is_choice_bt = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_choice, tok_idx, sink_bt_rows), True
            )[:BT]
            choice_mask_bt = (is_choice_bt & (choice_feats_bt.abs().sum(dim=-1) > 0.0)).to(dtype)

            # ---- 9. BRANCH 3: Living Hittable Enemy Ent.CREATURE (10 dims) ----
            sb_can_play_now = sb_in_hand_tok & (cur_energy_b[b_tok] >= sb_min_e_tok - 1e-4)
            foe_sb_mult = torch.where(e_conq_row, 2.0, 1.0) * torch.where(e_vuln_row, 1.5, 1.0)
            foe_sb_dmg = sb_max_dmg_b[b_tok] * foe_sb_mult
            foe_ehp_safe = foe_ehp_row.clamp_min(1.0)

            e_sb_lethal = (
                sb_can_play_now & (foe_sb_dmg >= foe_ehp_row - 1e-4) & (foe_ehp_row > 0.0)
            ).float()  # [0]
            e_sb_ratio = torch.where(
                sb_exists_tok, (foe_sb_dmg / foe_ehp_safe).clamp(0.0, 2.0), 0.0
            )  # [1]
            e_has_conq = e_conq_row.float()  # [2]
            bh_aoe_tok = max_bh_aoe_b[b_tok]
            e_bh_lethal = torch.where(
                black_hole_amt_b[b_tok] > 0.5,
                torch.where(
                    bh_aoe_tok >= foe_ehp_row - 1e-4,
                    1.0,
                    (bh_aoe_tok / foe_ehp_safe).clamp(0.0, 0.99),
                ),
                0.0,
            )  # [3]
            kb_vs_foe = kb_dmg_b[b_tok] * torch.where(e_vuln_row, 1.5, 1.0)
            e_kb_lethal = (
                has_play_kb_b[b_tok] & (kb_vs_foe >= foe_ehp_row - 1e-4) & (foe_ehp_row > 0.0)
            ).float()  # [4]
            e_kd_disint = torch.where(
                is_kd_foe,
                (disint_amt_b[b_tok] / 10.0).clamp(0.0, 2.5)
                + torch.where(kd_curse_turn & (disint_amt_b[b_tok] < 0.5), 0.5, 0.0),
                0.0,
            )  # [5]
            e_queen_win = (is_queen_foe & queen_and_amalgam_b[b_tok]).float()  # [6]
            e_amalgam_enrage = (is_amalgam_foe & queen_and_amalgam_b[b_tok]).float()  # [7]
            e_enrage_act = (e_enrage_row / 3.0).clamp(0.0, 2.0)  # [8]
            e_wp_urg = torch.where(
                e_wp_row > 0.5, (7.0 - e_wp_row).clamp(0.0, 6.0) / 6.0, 0.0
            )  # [9]

            cr_row_feats = torch.stack(
                [
                    e_sb_lethal,
                    e_sb_ratio,
                    e_has_conq,
                    e_bh_lethal,
                    e_kb_lethal,
                    e_kd_disint,
                    e_queen_win,
                    e_amalgam_enrage,
                    e_enrage_act,
                    e_wp_urg,
                ],
                dim=1,
            ) * is_foe_alive.float().unsqueeze(1)

            cr_feats_bt = torch.zeros((BT + sink_bt, REGENT_CR_NUMS), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_foe_alive, tok_idx, sink_bt_rows), cr_row_feats
            )[:BT]
            is_foe_bt = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_foe_alive, tok_idx, sink_bt_rows), True
            )[:BT]
            cr_mask_bt = (is_foe_bt & (cr_feats_bt.abs().sum(dim=-1) > 0.0)).to(dtype)

        return (
            hand_feats_bt.to(dtype),
            hand_mask_bt,
            choice_feats_bt.to(dtype),
            choice_mask_bt,
            cr_feats_bt.to(dtype),
            cr_mask_bt,
        )

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init 3-branch Regent causal tactical residuals onto ``P_tok`` (``(BT, d)``)."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            h_f, h_m, c_f, c_m, e_f, e_m = pre_feats
        else:
            h_f, h_m, c_f, c_m, e_f, e_m = self.extract_features(types, raw, rel, dest, B, T, dtype)

        p_dt = P_tok.dtype
        h_h = F.gelu(self.hand_in(self.hand_ln(h_f)), approximate="tanh")
        c_h = F.gelu(self.choice_in(self.choice_ln(c_f)), approximate="tanh")
        e_h = F.gelu(self.cr_in(self.cr_ln(e_f)), approximate="tanh")

        delta = (
            self.hand_out(h_h).to(p_dt) * h_m.to(p_dt).unsqueeze(-1)
            + self.choice_out(c_h).to(p_dt) * c_m.to(p_dt).unsqueeze(-1)
            + self.cr_out(e_h).to(p_dt) * e_m.to(p_dt).unsqueeze(-1)
        )
        return P_tok + delta
