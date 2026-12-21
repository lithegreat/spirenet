"""Zero-initialized pure-Python Dominated-Action & Power-Buff-First v1 module
(``model.dominated_and_power_first_v1``).

Three strictly screen-gated, zero-init residual branches with ZERO C#/Rust/``_native.so`` rebuilds:
  1. ``CardRewardAltV1`` (8 dims, strictly ``Kind.CARD_REWARD`` & ``OptionKind.CARD_REWARD_ALT``):
     reads exact ``PAELS_WING`` counter from ``Ent.RELIC`` (``ctr=0`` vs ``1``) and exposes
     ``paels_wing_triggers_relic_now``, ``alt_better_option_present``, ``is_skip_when_alt_present``.
  2. ``ShopDiscountFirstV1`` (4 dims, strictly ``Kind.SHOP`` & ``OptionKind.SHOP_ENTRY``):
     reads ``GOLD`` from ``Ent.SEAT`` + stocked/affordable ``MEMBERSHIP_CARD`` / ``THE_COURIER``
     linked via ``rel[:, 1]`` (and ``Ent.REF`` fallback) on real merchant rooms (``FakeMerchant`` off).
  3. ``PowerBuffFirstV1`` (16 dims, strictly ``Kind.COMBAT`` & ``Zone.HAND``):
     bidirectional Producer ``[0..7]`` + Consumer ``[8..15]`` pairwise analysis over all 6 characters
     + colorless + ``MUMMIFIED_HAND`` (100% verified v0.114.0 vocab/catalog names, ZERO STS1 ghosts),
     enforcing exact pairwise energy & star feasibility, arrow/impaled/weak/vuln/artifact state, and
     legitimate ordering exception flags (``POCKETWATCH``, ``VELVET_CHOKER``, enemy ``Artifact``/``Thorns``).

All 6 output projections are bias-free and initialized to exact ``0.0`` -> guaranteed
``0.000000000`` Step-0 forward parity in both ``fp32`` and ``bf16``.
All tensor operations are 100% static-padded (ZERO ``.item()``, ZERO host syncs, ZERO Python loops
over frames/tokens, ZERO boolean indexing) -> safe under eager CPU/CUDA, ``CompiledSpireNet``,
and ``torch.compile(fullgraph=True, dynamic=True)`` (0 graph breaks).
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    ArrowCol,
    CardCol,
    CostFlag,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    ItemZone,
    Kind,
    OptionCol,
    OptionFlag,
    OptionKind,
    PowerCol,
    RefCategory,
    RefCol,
    RelicCol,
    SeatCol,
    ShopFlag,
    VarCol,
    Zone,
)
from .tokenize import Ent, TokenLayout
from .vocab import Catalog, Vocab

DP1_INIT_SEED = 0xD0F1_0114

DP1_CR_ALT_DIM = 8
DP1_CR_ALT_HIDDEN = 32

DP1_SHOP_DISC_DIM = 4
DP1_SHOP_DISC_HIDDEN = 32

DP1_POWER_FIRST_DIM = 16
DP1_POWER_FIRST_HIDDEN = 64

DP1_HAND_SLOTS = 16
DP1_CR_ALT_SLOTS = 8
DP1_SHOP_SLOTS = 24

# Named feature indices for inspection / proofs
CR_IS_ALT = 0
CR_IS_SKIP = 1
CR_IS_SACRIFICE = 2
CR_IS_REROLL = 3
CR_PAELS_CTR_NORM = 4
CR_PAELS_TRIGGERS_NOW = 5
CR_BETTER_ALT_PRESENT = 6
CR_IS_SKIP_WHEN_ALT = 7

SH_IS_DISC_RELIC = 0
SH_OTHER_WHILE_DISC = 1
SH_EST_GOLD_SAVED_NORM = 2
SH_IS_REAL_MERCHANT = 3

PF_P_IS_PRODUCER = 0
PF_P_CONSUMER_CNT = 1
PF_P_FREE_DMG = 2
PF_P_FREE_BLK = 3
PF_P_FREE_ENG = 4
PF_P_FREE_DRW = 5
PF_P_FREE_INFO_DRAW = 6
PF_P_PROTECTS_COND = 7
PF_C_IS_DOMINATED = 8
PF_C_WASTED_DMG = 9
PF_C_WASTED_BLK = 10
PF_C_WASTED_ENG = 11
PF_C_WASTED_DRW = 12
PF_C_BREAKS_COND = 13
PF_C_ZERO_WHIFF = 14
PF_C_EXCEPTION_ACTIVE = 15

# Keyword bits in CardCol.KEYWORD_BITS: bit (k-1) = CardKeyword k, k = 1..7
_KW_BIT_EXHAUST = 1 << 0
_KW_BIT_ETHEREAL = 1 << 1
_KW_BIT_UNPLAYABLE = 1 << 3

# ---------------------------------------------------------------------------
# Audited v0.114.0 Card Sets (100% verified against catalog.json — ZERO STS1 ghosts!)
# ---------------------------------------------------------------------------

# Producer groups (cards A that must precede matching Consumers B when energy-feasible)
_P_BLOCK_BUFF_DMG_BLK: dict[str, tuple[float, float, float]] = {
    # name -> (blk_per_consumer, drw_bonus, is_shadowmeld_mult_flag)
    "DEEP_STRETCH": (8.0, 1.0, 0.0),
    "BOUNCE": (9.0, 0.0, 0.0),
    "YOGA": (7.0, 0.0, 0.0),
    "FOOTWORK": (2.5, 0.0, 0.0),
    "ABRASIVE": (1.0, 0.0, 0.0),
    "PROWESS": (1.5, 0.0, 0.0),
    "SHADOWMELD": (6.0, 0.0, 1.0),
}
_P_SHOOT_AMP: dict[str, tuple[float, float, float]] = {
    # name -> (dmg_per_shoot, blk_per_shoot, drw_per_shoot)
    "CHO_READY": (3.5, 0.0, 0.0),
    "ARROW_STAB": (7.0, 0.0, 0.0),
    "NOCK": (4.0, 0.0, 0.0),
    "DISLIKE_YOU": (5.0, 0.0, 0.0),
    "BRACE": (4.0, 0.0, 0.0),
    "SHOW_OFF": (4.0, 0.0, 0.0),
    "EXPLOSIVE_ARROWS": (9.0, 0.0, 0.0),
    "COVERING_FIRE": (0.0, 9.0, 0.0),
    "WHISTLING_ARROWS": (0.0, 3.5, 1.0),
}
_P_SERRATED: frozenset[str] = frozenset({"SERRATED_ARROWS"})
_P_ATK_STR_BUFF: dict[str, float] = {
    "INFLAME": 2.5,
    "PROWESS": 1.5,
}
_P_ATK_ENVENOM: frozenset[str] = frozenset({"ENVENOM"})
_P_ATK_TRACKING: frozenset[str] = frozenset({"TRACKING"})
_P_ATK_CRUELTY: frozenset[str] = frozenset({"CRUELTY"})
_P_ATK_RAGE: frozenset[str] = frozenset({"RAGE"})
_P_ATK_CALAMITY: frozenset[str] = frozenset({"CALAMITY"})

_P_VULN_NORMAL: frozenset[str] = frozenset({
    "ASSASSINATE", "HOBBLING_SHOT", "WAH_TOUCH", "BASH", "UPPERCUT", "BEAM_CELL", "SHOCKWAVE", "UPROOT",
})
_P_VULN_STRIP_ART: frozenset[str] = frozenset({"EXPOSE"})

_P_ANY_CARD: dict[str, tuple[float, float, float]] = {
    # name -> (dmg_per_card, blk_per_card, eng_per_card)
    "AFTERIMAGE": (0.0, 1.5, 0.0),
    "SERPENT_FORM": (5.0, 0.0, 0.0),
    "STRANGLE": (2.5, 0.0, 0.0),
    "MONOLOGUE": (2.0, 0.0, 0.0),
    "THE_SEALED_THRONE": (0.0, 0.0, 0.5),
    "OBLIVION": (2.5, 0.0, 0.0),
    "PANACHE": (2.5, 0.0, 0.0),
}
_P_DRAW_TRIG: dict[str, tuple[float, float]] = {
    # name -> (dmg_per_draw, eng_per_draw)
    "SPEEDSTER": (4.0, 0.0),
    "CORROSIVE_WAVE": (4.0, 0.0),
    "AUTOMATION": (0.0, 0.3),
}
_P_SHIV_TRIG: dict[str, float] = {
    "ACCURACY": 5.0,
    "PHANTOM_BLADES": 9.0,
    "FAN_OF_KNIVES": 6.0,
}
_P_NEXT_SKILL_X2: frozenset[str] = frozenset({"BURST"})
_P_NEXT_SKILL_FREE: frozenset[str] = frozenset({"POUNCE", "CORRUPTION"})
_P_NEXT_ATK_X2: frozenset[str] = frozenset({"ONE_TWO_PUNCH"})
_P_NEXT_PWR_X2: frozenset[str] = frozenset({"SIGNAL_BOOST"})

_P_MELODY_ALL: dict[str, tuple[float, float]] = {
    # name -> (dmg_per_mel, drw_per_mel)
    "MOTIF": (0.0, 1.0),
    "LOST_LUTE": (6.0, 1.0),
}
_P_MELODY_WAH: frozenset[str] = frozenset({"VIOLENT_CHORD"})
_P_SADNESS_TRIG: frozenset[str] = frozenset({"ALL_IS_WELL"})

_P_EXHAUST_BLK: frozenset[str] = frozenset({"FEEL_NO_PAIN"})
_P_EXHAUST_DRW: frozenset[str] = frozenset({"DARK_EMBRACE"})
_P_JUGGERNAUT: frozenset[str] = frozenset({"JUGGERNAUT"})
_P_RUPTURE: frozenset[str] = frozenset({"RUPTURE"})

_P_PWR_STORM: frozenset[str] = frozenset({"STORM"})
_P_PWR_SUBROUTINE: frozenset[str] = frozenset({"SUBROUTINE"})
_P_FOCUS_BUFF: dict[str, float] = {
    "DEFRAGMENT": 4.0,
    "BIASED_COGNITION": 8.0,
    "SYNCHRONIZE": 4.0,
}

_P_STAR_SPEND_OR_GAIN: frozenset[str] = frozenset({"BLACK_HOLE"})
_P_STAR_SPEND_BLK: frozenset[str] = frozenset({"CHILD_OF_THE_STARS"})
_P_CONQUEROR: frozenset[str] = frozenset({"CONQUEROR"})

_P_COST2_BLK: frozenset[str] = frozenset({"DANSE_MACABRE"})
_P_SOUL_TRIG: dict[str, float] = {"DEVOUR_LIFE": 4.0, "HAUNT": 6.0}
_P_DOOM_BLK: frozenset[str] = frozenset({"SHROUD"})
_P_DEBUFF_DMG: frozenset[str] = frozenset({"SLEIGHT_OF_FLESH"})
_P_ETH_BLK: frozenset[str] = frozenset({"SPIRIT_OF_ASH"})

_P_FREE_INFO_DRAW: frozenset[str] = frozenset({"JOY", "ADRENALINE"})

# FOOL conditional payoff & whiff sets
_C_CHO_FIRM: frozenset[str] = frozenset({"CHO_FIRM"})
_C_IMP_PAYOFF: dict[str, tuple[float, float, float]] = {
    # name -> (dmg, eng, drw)
    "WAH_HAMMER": (10.0, 0.0, 0.0),
    "KI_HOP": (0.0, 0.0, 1.0),
    "BOW_SMACK": (0.0, 1.0, 0.0),
    "NAIL": (10.0, 0.0, 0.0),
}
_C_DISLODGE_ALL: frozenset[str] = frozenset({"WREST", "UPROOT", "RECALL"})
_C_IMP_WHIFF: frozenset[str] = frozenset({"WREST", "UPROOT", "RECALL", "NAIL"})
_C_SADNESS_GEN_NAMES: frozenset[str] = frozenset({
    "MOURNING_BLOW", "VITRIOL", "SELF_DEPRECATE", "BRIGHTEN_UP",
    "JEST", "RUMMAGE", "SORROWFUL_STRIKE", "ENNUI",
})

# Static card lookup table columns (_card_tbl: (n_card_rows, _N_PC_COLS))
_PC_IS_ATK = 0
_PC_IS_SKL = 1
_PC_IS_PWR = 2
_PC_GAINS_BLK = 3
_PC_IS_DODGE_ROLL = 4
_PC_IS_SHOOT = 5
_PC_IS_HEAVY_SHOT = 6
_PC_IS_MELODY = 7
_PC_IS_WAH = 8
_PC_IS_SADNESS_GEN = 9
_PC_IS_SHIV = 10
_PC_IS_DRAW = 11
_PC_DRAW_CNT = 12
_PC_IS_EXHAUST_STAT = 13
_PC_IS_SELF_HPLOSS = 14
_PC_IS_ORB_CARD = 15
_PC_IS_STAR_GAIN = 16
_PC_IS_SOV_BLADE = 17
_PC_IS_SOUL = 18
_PC_IS_DOOM = 19
_PC_IS_DEBUFF = 20
_PC_IS_ETH_STAT = 21
_PC_BASE_DMG_U0 = 22
_PC_BASE_DMG_U1 = 23
_PC_BASE_BLK_U0 = 24
_PC_BASE_BLK_U1 = 25
_PC_BASE_HITS_U0 = 26
_PC_BASE_HITS_U1 = 27
_PC_BASE_COST_U0 = 28
_PC_BASE_COST_U1 = 29
_PC_COSTS_X = 30
_PC_UNPLAYABLE = 31
# Producer flags/values
_PC_P_BLK_VAL = 32
_PC_P_BLK_DRW = 33
_PC_P_SHADOWMELD = 34
_PC_P_SHOOT_DMG = 35
_PC_P_SHOOT_BLK = 36
_PC_P_SHOOT_DRW = 37
_PC_P_SERRATED = 38
_PC_P_ATK_STR = 39
_PC_P_ENVENOM = 40
_PC_P_TRACKING = 41
_PC_P_CRUELTY = 42
_PC_P_RAGE = 43
_PC_P_CALAMITY = 44
_PC_P_VULN_NORM = 45
_PC_P_VULN_EXPOSE = 46
_PC_P_ANY_DMG = 47
_PC_P_ANY_BLK = 48
_PC_P_ANY_ENG = 49
_PC_P_DRW_DMG = 50
_PC_P_DRW_ENG = 51
_PC_P_SHIV_DMG = 52
_PC_P_NEXT_SKL_X2 = 53
_PC_P_NEXT_SKL_FREE = 54
_PC_P_NEXT_ATK_X2 = 55
_PC_P_NEXT_PWR_X2 = 56
_PC_P_MEL_DMG = 57
_PC_P_MEL_DRW = 58
_PC_P_WAH_DMG = 59
_PC_P_SADNESS_BLK = 60
_PC_P_EXH_BLK = 61
_PC_P_EXH_DRW = 62
_PC_P_JUGG = 63
_PC_P_RUPTURE = 64
_PC_P_STORM = 65
_PC_P_SUBROUTINE = 66
_PC_P_FOCUS = 67
_PC_P_BLACK_HOLE = 68
_PC_P_CHILD_STARS = 69
_PC_P_CONQUEROR = 70
_PC_P_DANSE = 71
_PC_P_SOUL_DMG = 72
_PC_P_SHROUD = 73
_PC_P_SLEIGHT = 74
_PC_P_SPIRIT_ASH = 75
_PC_P_FREE_INFO = 76
_PC_IS_CHO_FIRM = 77
_PC_IMP_PAY_DMG = 78
_PC_IMP_PAY_ENG = 79
_PC_IMP_PAY_DRW = 80
_PC_IS_DISLODGE = 81
_PC_IS_IMP_WHIFF = 82
_PC_NEEDS_ARROW = 83
_PC_NEEDS_IMPALED = 84
_N_PC_COLS = 85

_DRAW_CARD_RE = re.compile(r"\bdraw\b(?!\s+pile)", re.IGNORECASE)
_MULTI_HIT_RE = re.compile(r"\b(?:(\d+)\s+times|twice|x\s+times)\b", re.IGNORECASE)
_ORB_TEXT_RE = re.compile(r"\b(?:channel|evoke|orbs?)\b", re.IGNORECASE)
_SELF_HPLOSS_RE = re.compile(r"\blose\s+(?:\d+|\{[^}]+\})\s+hp\b", re.IGNORECASE)
_STAR_GAIN_RE = re.compile(r"\bgain\b[^.]*(?:singlestaricon|\bstar)", re.IGNORECASE)
_DOOM_APPLY_RE = re.compile(r"\bapply\b[^.]*\bdoom\b", re.IGNORECASE)
_DEBUFF_APPLY_RE = re.compile(
    r"\bapply\b[^.]*\b(?:weak|vulnerable|poison|doom|frail|shackl|strength)\b",
    re.IGNORECASE,
)

# All audited v0.114.0 names for audit_dp1_vocab()
ALL_AUDITED_CARD_NAMES: frozenset[str] = frozenset().union(
    _P_BLOCK_BUFF_DMG_BLK.keys(),
    _P_SHOOT_AMP.keys(),
    _P_SERRATED,
    _P_ATK_STR_BUFF.keys(),
    _P_ATK_ENVENOM,
    _P_ATK_TRACKING,
    _P_ATK_CRUELTY,
    _P_ATK_RAGE,
    _P_ATK_CALAMITY,
    _P_VULN_NORMAL,
    _P_VULN_STRIP_ART,
    _P_ANY_CARD.keys(),
    _P_DRAW_TRIG.keys(),
    _P_SHIV_TRIG.keys(),
    _P_NEXT_SKILL_X2,
    _P_NEXT_SKILL_FREE,
    _P_NEXT_ATK_X2,
    _P_NEXT_PWR_X2,
    _P_MELODY_ALL.keys(),
    _P_MELODY_WAH,
    _P_SADNESS_TRIG,
    _P_EXHAUST_BLK,
    _P_EXHAUST_DRW,
    _P_JUGGERNAUT,
    _P_RUPTURE,
    _P_PWR_STORM,
    _P_PWR_SUBROUTINE,
    _P_FOCUS_BUFF.keys(),
    _P_STAR_SPEND_OR_GAIN,
    _P_STAR_SPEND_BLK,
    _P_CONQUEROR,
    _P_COST2_BLK,
    _P_SOUL_TRIG.keys(),
    _P_DOOM_BLK,
    _P_DEBUFF_DMG,
    _P_ETH_BLK,
    _P_FREE_INFO_DRAW,
    _C_CHO_FIRM,
    _C_IMP_PAYOFF.keys(),
    _C_DISLODGE_ALL,
    _C_IMP_WHIFF,
    {"DODGE_AND_ROLL", "SHIV", "SOVEREIGN_BLADE", "SOUL", "HEAVY_SHOT"},
)

ALL_AUDITED_RELIC_NAMES: tuple[str, ...] = (
    "PAELS_WING",
    "DRIFTWOOD",
    "MEMBERSHIP_CARD",
    "THE_COURIER",
    "MUMMIFIED_HAND",
    "POCKETWATCH",
    "VELVET_CHOKER",
    "KUNAI",
    "SHURIKEN",
    "LETTER_OPENER",
    "ORNAMENTAL_FAN",
    "NUNCHAKU",
    "PEN_NIB",
)

ALL_AUDITED_POWER_NAMES: tuple[str, ...] = (
    "IMPALED_POWER",
    "VULNERABLE_POWER",
    "WEAK_POWER",
    "ARTIFACT_POWER",
    "THORNS_POWER",
    "AFTERIMAGE_POWER",
    "PANACHE_POWER",
    "SERPENT_FORM_POWER",
    "STRANGLE_POWER",
)


def _lookup_id(vocab: Vocab | None, cat: str, *names: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return 0
    idx = vocab[cat].index
    for nm in names:
        v = idx.get(nm)
        if v is not None and v > 0:
            return int(v)
    return 0


def _var_base(rec: Mapping[str, Any] | None, *names: str) -> float:
    if rec is None:
        return 0.0
    vs = rec.get("vars")
    if not isinstance(vs, Mapping):
        return 0.0
    for nm in names:
        entry = vs.get(nm)
        if isinstance(entry, Mapping):
            val = entry.get("base")
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        elif isinstance(entry, (int, float)) and entry > 0:
            return float(entry)
    return 0.0


def audit_dp1_vocab(vocab: Vocab) -> dict[str, Any]:
    """Verify every audited v0.114.0 card, relic, power, and card_reward_alt name exists in ``vocab``."""
    cards = set(vocab["card"].entries) if "card" in vocab.categories else set()
    relics = set(vocab["relic"].entries) if "relic" in vocab.categories else set()
    powers = set(vocab["power"].entries) if "power" in vocab.categories else set()
    alts = set(vocab["card_reward_alt"].entries) if "card_reward_alt" in vocab.categories else set()
    miss_cards = sorted(ALL_AUDITED_CARD_NAMES - cards)
    miss_relics = sorted(set(ALL_AUDITED_RELIC_NAMES) - relics)
    miss_powers = sorted(set(ALL_AUDITED_POWER_NAMES) - powers)
    miss_alts = sorted({"SKIP", "SACRIFICE", "REROLL"} - alts)
    return {
        "audited_cards": len(ALL_AUDITED_CARD_NAMES),
        "audited_relics": len(ALL_AUDITED_RELIC_NAMES),
        "audited_powers": len(ALL_AUDITED_POWER_NAMES),
        "missing_cards": miss_cards,
        "missing_relics": miss_relics,
        "missing_powers": miss_powers,
        "missing_alts": miss_alts,
        "ok": not (miss_cards or miss_relics or miss_powers or miss_alts),
    }


def build_power_first_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build deterministic ``(n_card_rows, _N_PC_COLS)`` float32 table dynamically from vocab/catalog."""
    tbl = np.zeros((n_card_rows, _N_PC_COLS), dtype=np.float32)
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    c_entries = vocab["card"].entries if "card" in vocab.categories else ()
    for idx, levels in catalog.entries.get("card", {}).items():
        if not (0 < idx < n_card_rows and isinstance(levels, list) and levels and isinstance(levels[0], Mapping)):
            continue
        rec0 = levels[0]
        rec1 = levels[1] if len(levels) > 1 and isinstance(levels[1], Mapping) else rec0
        nm = (c_entries[idx] if idx < len(c_entries) else "").upper()
        ctype = str(rec0.get("type") or "")
        tags = {str(t) for t in (rec0.get("tags") or ())}
        kws0 = {str(k) for k in (rec0.get("keywords") or ())}
        txt0 = re.sub(r"\[/?[^\]]+\]", "", str(rec0.get("text") or ""))
        tl0 = txt0.lower()

        row = tbl[idx]
        if ctype == "Attack":
            row[_PC_IS_ATK] = 1.0
        elif ctype == "Skill":
            row[_PC_IS_SKL] = 1.0
        elif ctype == "Power":
            row[_PC_IS_PWR] = 1.0

        dmg0 = _var_base(rec0, "Damage", "CalculatedDamage")
        dmg1 = _var_base(rec1, "Damage", "CalculatedDamage")
        row[_PC_BASE_DMG_U0] = dmg0
        row[_PC_BASE_DMG_U1] = dmg1 if dmg1 > 0.0 else dmg0

        blk0 = _var_base(rec0, "Block", "CalculatedBlock")
        blk1 = _var_base(rec1, "Block", "CalculatedBlock")
        row[_PC_BASE_BLK_U0] = blk0
        row[_PC_BASE_BLK_U1] = blk1 if blk1 > 0.0 else blk0
        if bool(rec0.get("gains_block")) or blk0 > 0.0:
            row[_PC_GAINS_BLK] = 1.0
        if nm == "DODGE_AND_ROLL":
            row[_PC_IS_DODGE_ROLL] = 1.0

        def _parse_hits(rec: Mapping[str, Any], default_dmg: float) -> float:
            h = _var_base(rec, "HitCount", "CalculatedHits", "Hits", "Repeat")
            if h > 0.0:
                return h
            tc = re.sub(r"\[/?[^\]]+\]", "", str(rec.get("text") or "")).lower()
            m = _MULTI_HIT_RE.search(tc)
            if m is not None:
                if m.group(1) is not None:
                    return float(max(1, int(m.group(1))))
                if "twice" in m.group(0):
                    return 2.0
                if "x" in m.group(0) and ctype == "Attack":
                    return 3.0
            return 1.0 if (ctype == "Attack" and default_dmg > 0.0) else 0.0

        h0 = _parse_hits(rec0, dmg0)
        h1 = _parse_hits(rec1, dmg1 if dmg1 > 0.0 else dmg0)
        row[_PC_BASE_HITS_U0] = h0
        row[_PC_BASE_HITS_U1] = h1 if h1 > 0.0 else h0

        c0 = rec0.get("energy_cost", 1)
        c1 = rec1.get("energy_cost", c0)
        row[_PC_BASE_COST_U0] = float(c0) if isinstance(c0, (int, float)) else 1.0
        row[_PC_BASE_COST_U1] = float(c1) if isinstance(c1, (int, float)) else row[_PC_BASE_COST_U0]
        if bool(rec0.get("costs_x")) or bool(rec1.get("costs_x")):
            row[_PC_COSTS_X] = 1.0
        if "Unplayable" in kws0:
            row[_PC_UNPLAYABLE] = 1.0
        if "Exhaust" in kws0:
            row[_PC_IS_EXHAUST_STAT] = 1.0
        if "Ethereal" in kws0:
            row[_PC_IS_ETH_STAT] = 1.0

        # Exact tag-verified mechanics
        if "Shoot" in tags:
            row[_PC_IS_SHOOT] = 1.0
        if nm == "HEAVY_SHOT":
            row[_PC_IS_HEAVY_SHOT] = 1.0
        if "Wah" in tags or "Cho" in tags or "Ki" in tags:
            row[_PC_IS_MELODY] = 1.0
        if "Wah" in tags:
            row[_PC_IS_WAH] = 1.0
        if nm in _C_SADNESS_GEN_NAMES or (
            nm != "ALL_IS_WELL" and "sadness" in tl0 and ("create" in tl0 or "transform" in tl0 or "add" in tl0)
        ):
            row[_PC_IS_SADNESS_GEN] = 1.0
        if "Shiv" in tags or nm == "SHIV":
            row[_PC_IS_SHIV] = 1.0

        is_draw = (
            ctype in ("Attack", "Skill")
            and bool(_DRAW_CARD_RE.search(tl0))
            and ("whenever you draw" not in tl0)
            and ("cannot draw" not in tl0)
            and ("another player" not in tl0)
        )
        if is_draw:
            row[_PC_IS_DRAW] = 1.0
            d0 = _var_base(rec0, "Cards")
            row[_PC_DRAW_CNT] = d0 if d0 > 0.0 else 1.0

        if ctype in ("Attack", "Skill") and bool(_SELF_HPLOSS_RE.search(tl0)) and ("enemy" not in tl0):
            row[_PC_IS_SELF_HPLOSS] = 1.0
        if bool(_ORB_TEXT_RE.search(tl0)) and nm not in _P_FOCUS_BUFF:
            row[_PC_IS_ORB_CARD] = 1.0
        if bool(_STAR_GAIN_RE.search(tl0)) and nm not in _P_STAR_SPEND_OR_GAIN:
            row[_PC_IS_STAR_GAIN] = 1.0
        if nm == "SOVEREIGN_BLADE":
            row[_PC_IS_SOV_BLADE] = 1.0
        if nm == "SOUL":
            row[_PC_IS_SOUL] = 1.0
        if bool(_DOOM_APPLY_RE.search(tl0)) and nm not in _P_DOOM_BLK:
            row[_PC_IS_DOOM] = 1.0
        if bool(_DEBUFF_APPLY_RE.search(tl0)) and nm not in _P_DEBUFF_DMG:
            row[_PC_IS_DEBUFF] = 1.0

        # Producer attributes
        if nm in _P_BLOCK_BUFF_DMG_BLK:
            b_val, d_val, sm_fl = _P_BLOCK_BUFF_DMG_BLK[nm]
            row[_PC_P_BLK_VAL] = b_val
            row[_PC_P_BLK_DRW] = d_val
            row[_PC_P_SHADOWMELD] = sm_fl
        if nm in _P_SHOOT_AMP:
            sd, sb, sdr = _P_SHOOT_AMP[nm]
            row[_PC_P_SHOOT_DMG] = sd
            row[_PC_P_SHOOT_BLK] = sb
            row[_PC_P_SHOOT_DRW] = sdr
        if nm in _P_SERRATED:
            row[_PC_P_SERRATED] = 1.0
        if nm in _P_ATK_STR_BUFF:
            row[_PC_P_ATK_STR] = _P_ATK_STR_BUFF[nm]
        if nm in _P_ATK_ENVENOM:
            row[_PC_P_ENVENOM] = 1.0
        if nm in _P_ATK_TRACKING:
            row[_PC_P_TRACKING] = 1.0
        if nm in _P_ATK_CRUELTY:
            row[_PC_P_CRUELTY] = 1.0
        if nm in _P_ATK_RAGE:
            row[_PC_P_RAGE] = 1.0
        if nm in _P_ATK_CALAMITY:
            row[_PC_P_CALAMITY] = 1.0
        if nm in _P_VULN_NORMAL:
            row[_PC_P_VULN_NORM] = 1.0
            if nm == "HOBBLING_SHOT":
                row[_PC_NEEDS_ARROW] = 1.0
            if nm == "UPROOT":
                row[_PC_NEEDS_IMPALED] = 1.0
        if nm in _P_VULN_STRIP_ART:
            row[_PC_P_VULN_EXPOSE] = 1.0
        if nm in _P_ANY_CARD:
            ad, ab, ae = _P_ANY_CARD[nm]
            row[_PC_P_ANY_DMG] = ad
            row[_PC_P_ANY_BLK] = ab
            row[_PC_P_ANY_ENG] = ae
        if nm in _P_DRAW_TRIG:
            dd, de = _P_DRAW_TRIG[nm]
            row[_PC_P_DRW_DMG] = dd
            row[_PC_P_DRW_ENG] = de
        if nm in _P_SHIV_TRIG:
            row[_PC_P_SHIV_DMG] = _P_SHIV_TRIG[nm]
        if nm in _P_NEXT_SKILL_X2:
            row[_PC_P_NEXT_SKL_X2] = 1.0
        if nm in _P_NEXT_SKILL_FREE:
            row[_PC_P_NEXT_SKL_FREE] = 1.0
        if nm in _P_NEXT_ATK_X2:
            row[_PC_P_NEXT_ATK_X2] = 1.0
        if nm in _P_NEXT_PWR_X2:
            row[_PC_P_NEXT_PWR_X2] = 1.0
        if nm in _P_MELODY_ALL:
            md, mdr = _P_MELODY_ALL[nm]
            row[_PC_P_MEL_DMG] = md
            row[_PC_P_MEL_DRW] = mdr
        if nm in _P_MELODY_WAH:
            row[_PC_P_WAH_DMG] = 8.0
        if nm in _P_SADNESS_TRIG:
            row[_PC_P_SADNESS_BLK] = 5.0
        if nm in _P_EXHAUST_BLK:
            row[_PC_P_EXH_BLK] = 3.5
        if nm in _P_EXHAUST_DRW:
            row[_PC_P_EXH_DRW] = 1.0
        if nm in _P_JUGGERNAUT:
            row[_PC_P_JUGG] = 6.0
        if nm in _P_RUPTURE:
            row[_PC_P_RUPTURE] = 4.0
        if nm in _P_PWR_STORM:
            row[_PC_P_STORM] = 5.0
        if nm in _P_PWR_SUBROUTINE:
            row[_PC_P_SUBROUTINE] = 1.0
        if nm in _P_FOCUS_BUFF:
            row[_PC_P_FOCUS] = _P_FOCUS_BUFF[nm]
        if nm in _P_STAR_SPEND_OR_GAIN:
            row[_PC_P_BLACK_HOLE] = 5.0
        if nm in _P_STAR_SPEND_BLK:
            row[_PC_P_CHILD_STARS] = 5.0
        if nm in _P_CONQUEROR:
            row[_PC_P_CONQUEROR] = 1.0
        if nm in _P_COST2_BLK:
            row[_PC_P_DANSE] = 4.0
        if nm in _P_SOUL_TRIG:
            row[_PC_P_SOUL_DMG] = _P_SOUL_TRIG[nm]
        if nm in _P_DOOM_BLK:
            row[_PC_P_SHROUD] = 3.0
        if nm in _P_DEBUFF_DMG:
            row[_PC_P_SLEIGHT] = 9.0
        if nm in _P_ETH_BLK:
            row[_PC_P_SPIRIT_ASH] = 4.0
        if nm in _P_FREE_INFO_DRAW:
            row[_PC_P_FREE_INFO] = 1.0

        # Conditional payoff & whiff sets
        if nm in _C_CHO_FIRM:
            row[_PC_IS_CHO_FIRM] = 1.0
        if nm in _C_IMP_PAYOFF:
            idmg, ieng, idrw = _C_IMP_PAYOFF[nm]
            row[_PC_IMP_PAY_DMG] = idmg
            row[_PC_IMP_PAY_ENG] = ieng
            row[_PC_IMP_PAY_DRW] = idrw
        if nm in _C_DISLODGE_ALL:
            row[_PC_IS_DISLODGE] = 1.0
        if nm in _C_IMP_WHIFF:
            row[_PC_IS_IMP_WHIFF] = 1.0

    return tbl


class DominatedAndPowerFirstV1Module(nn.Module):
    """Zero-initialized pure-Python 3-branch module (``CardRewardAltV1`` + ``ShopDiscountFirstV1`` + ``PowerBuffFirstV1``)."""

    _card_tbl: Tensor
    _not_self_h: Tensor

    zero_init_param_names: tuple[str, ...] = (
        "cr_alt_tok_out.weight",
        "cr_alt_logit_out.weight",
        "shop_disc_tok_out.weight",
        "shop_disc_logit_out.weight",
        "pwr_card_tok_out.weight",
        "pwr_card_logit_out.weight",
    )

    def __init__(
        self,
        layout: TokenLayout,
        d_model: int,
        catalog: Catalog | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self._n_card_rows = int(layout.regions["card"][1])
        self._n_relic_rows = int(layout.regions["relic"][1])
        vocab: Vocab | None = catalog.vocab if catalog is not None else None

        card_tbl = build_power_first_card_table(catalog, self._n_card_rows)
        self.register_buffer("_card_tbl", torch.from_numpy(card_tbl), persistent=False)
        not_self = ~torch.eye(DP1_HAND_SLOTS, dtype=torch.bool)
        self.register_buffer("_not_self_h", not_self.unsqueeze(0), persistent=False)

        # Region offsets for polymorphic Option/Ref derived slots
        self._cr_alt_off = int(layout.opt_key_off[int(OptionKind.CARD_REWARD_ALT)])
        self._ref_relic_off = int(layout.ref_off[int(RefCategory.RELIC)])

        # Dynamic vocab ID lookups (ZERO hardcoded numeric IDs!)
        self._id_alt_skip = _lookup_id(vocab, "card_reward_alt", "SKIP")
        self._id_alt_sac = _lookup_id(vocab, "card_reward_alt", "SACRIFICE")
        self._id_alt_reroll = _lookup_id(vocab, "card_reward_alt", "REROLL")

        self._id_rel_paels = _lookup_id(vocab, "relic", "PAELS_WING")
        self._id_rel_membership = _lookup_id(vocab, "relic", "MEMBERSHIP_CARD")
        self._id_rel_courier = _lookup_id(vocab, "relic", "THE_COURIER")
        self._id_rel_mummified = _lookup_id(vocab, "relic", "MUMMIFIED_HAND")
        self._id_rel_pocketwatch = _lookup_id(vocab, "relic", "POCKETWATCH")
        self._id_rel_choker = _lookup_id(vocab, "relic", "VELVET_CHOKER")

        # Card-play trigger relics (for WREST/UPROOT zero-effect whiff exception)
        self._cardplay_relic_ids: tuple[int, ...] = tuple(
            rid
            for rid in (
                _lookup_id(vocab, "relic", "KUNAI"),
                _lookup_id(vocab, "relic", "SHURIKEN"),
                _lookup_id(vocab, "relic", "LETTER_OPENER"),
                _lookup_id(vocab, "relic", "ORNAMENTAL_FAN"),
                _lookup_id(vocab, "relic", "NUNCHAKU"),
                _lookup_id(vocab, "relic", "PEN_NIB"),
            )
            if rid > 0
        )

        # Dynamic power vocab IDs
        self._id_pw_impaled = _lookup_id(vocab, "power", "IMPALED_POWER")
        self._id_pw_vuln = _lookup_id(vocab, "power", "VULNERABLE_POWER")
        self._id_pw_weak = _lookup_id(vocab, "power", "WEAK_POWER")
        self._id_pw_artifact = _lookup_id(vocab, "power", "ARTIFACT_POWER")
        self._id_pw_thorns = _lookup_id(vocab, "power", "THORNS_POWER")
        self._cardplay_power_ids: tuple[int, ...] = tuple(
            pid
            for pid in (
                _lookup_id(vocab, "power", "AFTERIMAGE_POWER"),
                _lookup_id(vocab, "power", "PANACHE_POWER"),
                _lookup_id(vocab, "power", "SERPENT_FORM_POWER"),
                _lookup_id(vocab, "power", "STRANGLE_POWER"),
            )
            if pid > 0
        )

        self._id_arr_avail = _lookup_id(vocab, "enum:ArrowStatus", "Available")
        self._id_v_dmg = _lookup_id(vocab, "var_name", "Damage")
        self._id_v_calc_dmg = _lookup_id(vocab, "var_name", "CalculatedDamage")
        self._id_v_blk = _lookup_id(vocab, "var_name", "Block")
        self._id_v_calc_blk = _lookup_id(vocab, "var_name", "CalculatedBlock")
        self._id_v_hits = _lookup_id(vocab, "var_name", "HitCount")
        self._id_v_calc_hits = _lookup_id(vocab, "var_name", "CalculatedHits")

        # TokenLayout slot indices
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._dec_shop_flags = layout.slot(Ent.DECISION, G.SHOP_FLAGS)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_gold = layout.slot(Ent.SEAT, SeatCol.GOLD)
        self._s_en = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_stars = layout.slot(Ent.SEAT, SeatCol.STARS)
        self._s_hand_cnt = layout.slot(Ent.SEAT, SeatCol.HAND_COUNT)
        self._s_arr_avail = layout.slot(Ent.SEAT, SeatCol.ARROWS_AVAILABLE)
        self._s_cards_played = layout.slot(Ent.SEAT, SeatCol.CARDS_PLAYED_TURN)

        self._arr_seat = layout.slot(Ent.ARROW, ArrowCol.SEAT)
        self._arr_status = layout.slot(Ent.ARROW, ArrowCol.STATUS)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_id = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_ctr = layout.slot(Ent.RELIC, RelicCol.COUNTER)

        self._o_kind = layout.slot(Ent.OPTION, OptionCol.KIND)
        self._o_key = layout.slot(Ent.OPTION, "key")
        self._o_flags = layout.slot(Ent.OPTION, OptionCol.FLAGS)
        self._o_price = layout.slot(Ent.OPTION, OptionCol.PRICE)

        self._rf_cat = layout.slot(Ent.REF, RefCol.CATEGORY)
        self._rf_vid = layout.slot(Ent.REF, "vocab")

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_pos = layout.slot(Ent.CARD, CardCol.POS)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_scost = layout.slot(Ent.CARD, CardCol.STAR_COST)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_base = layout.slot(Ent.VAR, VarCol.BASE)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        # ---- Branch 1: CardRewardAltV1 (Kind.CARD_REWARD -> Ent.OPTION) ----
        self.cr_alt_in = nn.Linear(DP1_CR_ALT_DIM, DP1_CR_ALT_HIDDEN)
        self.cr_alt_tok_out = nn.Linear(DP1_CR_ALT_HIDDEN, self.d_model, bias=False)
        self.cr_alt_logit_out = nn.Linear(DP1_CR_ALT_HIDDEN, 1, bias=False)

        # ---- Branch 2: ShopDiscountFirstV1 (Kind.SHOP -> Ent.OPTION) ----
        self.shop_disc_in = nn.Linear(DP1_SHOP_DISC_DIM, DP1_SHOP_DISC_HIDDEN)
        self.shop_disc_tok_out = nn.Linear(DP1_SHOP_DISC_HIDDEN, self.d_model, bias=False)
        self.shop_disc_logit_out = nn.Linear(DP1_SHOP_DISC_HIDDEN, 1, bias=False)

        # ---- Branch 3: PowerBuffFirstV1 (Kind.COMBAT -> Ent.CARD Zone.HAND) ----
        self.pwr_card_in = nn.Linear(DP1_POWER_FIRST_DIM, DP1_POWER_FIRST_HIDDEN)
        self.pwr_card_tok_out = nn.Linear(DP1_POWER_FIRST_HIDDEN, self.d_model, bias=False)
        self.pwr_card_logit_out = nn.Linear(DP1_POWER_FIRST_HIDDEN, 1, bias=False)

        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        g = torch.Generator()
        g.manual_seed(DP1_INIT_SEED)
        with torch.no_grad():
            for lin in (self.cr_alt_in, self.shop_disc_in, self.pwr_card_in):
                lin.weight.normal_(0.0, float(init_std), generator=g)
                if lin.bias is not None:
                    lin.bias.zero_()
            for out_lin in (
                self.cr_alt_tok_out,
                self.cr_alt_logit_out,
                self.shop_disc_tok_out,
                self.shop_disc_logit_out,
                self.pwr_card_tok_out,
                self.pwr_card_logit_out,
            ):
                out_lin.weight.zero_()

    @torch.no_grad()
    def _extract_core(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        dtype: torch.dtype,
        *,
        combat_only: bool = False,
    ) -> tuple[Tensor, ...]:
        """Fast spread-sink, compact-slot extraction for ``DominatedAndPowerFirstV1Module``.

        Eliminates all single-sink CUDA atomic contention (256-way spread sink on CUDA),
        replaces the ``(M, 82)`` full-entity card-table gather + single-sink ``scatter_reduce``
        with a tiny ``(M, 3)`` int64 + ``(M, 2)`` float32 scatter into ``(B, H=16)`` hand slots,
        vectorizes the 60+ ``(B, 16, 16)`` pairwise broadcasts into 3 small ``torch.bmm`` calls,
        and keeps all 3 branches in compact per-frame slot form (``K_CR=8``, ``K_SH=24``,
        ``H=16``) so ``apply_post_kid_tok*`` runs MLPs on 12x-24x fewer rows instead of ``BT``.

        When ``combat_only=True``, skips Branches 1 (``CARD_REWARD``) and 2 (``SHOP``)
        completely (mathematically zero whenever ``combat_fast=True``) and returns
        ``(pf_feat_bh, pf_mask_bh, pf_tok_bh)``.
        When ``combat_only=False``, returns the 9-tuple
        ``(cr_feat_bk, cr_mask_bk, cr_tok_bk, sh_feat_bk, sh_mask_bk, sh_tok_bk,
           pf_feat_bh, pf_mask_bh, pf_tok_bh)``.
        """
        dev = types.device
        BT = B * T
        M = int(types.shape[0])
        bt_max = max(BT - 1, 0)
        tok_ok = (dest >= 0) & (dest < BT)
        tok_dst = dest.clamp(0, bt_max)
        f_id = (tok_dst // max(T, 1)).clamp(0, max(B - 1, 0))

        # 256-way spread sink on CUDA eliminates M-way atomic serialization stalls.
        p_sink = 256 if dev.type == "cuda" else 1
        if p_sink > 1:
            row_off = torch.arange(M, device=dev, dtype=torch.long) & (p_sink - 1)
            sink_b = B + row_off
            sink_bt = BT + row_off
        else:
            row_off = None
            sink_b = torch.full((M,), B, device=dev, dtype=torch.long)
            sink_bt = torch.full((M,), BT, device=dev, dtype=torch.long)
        ones_m = torch.ones(M, device=dev, dtype=torch.float32)

        def _sum_b_long(mask: Tensor, vals: Tensor) -> Tensor:
            return torch.zeros(B + p_sink, device=dev, dtype=torch.long).index_add(
                0, torch.where(mask, f_id, sink_b), torch.where(mask, vals.long(), 0)
            )[:B]

        def _sum_b_float(mask: Tensor, vals: Tensor) -> Tensor:
            return torch.zeros(B + p_sink, device=dev, dtype=torch.float32).index_add(
                0, torch.where(mask, f_id, sink_b), torch.where(mask, vals.float(), 0.0)
            )[:B]

        def _max_b_float(mask: Tensor, vals: Tensor) -> Tensor:
            return torch.zeros(B + p_sink, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(mask, f_id, sink_b), torch.where(mask, vals.float(), 0.0),
                reduce="amax", include_self=True,
            )[:B]

        def _spread_dummy_tok(K: int) -> Tensor:
            b_idx = torch.arange(B, device=dev, dtype=torch.long).unsqueeze(1).expand(B, K)
            k_off = (max(T, 1) - 1 - (torch.arange(K, device=dev, dtype=torch.long) % max(T, 1))).unsqueeze(0).expand(B, K)
            return (b_idx * T + k_off).reshape(B * K).clamp(0, bt_max)

        # ---- 0. Frame-level GLOBAL, DECISION, SEAT, RELIC ----
        is_glob = (types == int(Ent.GLOBAL)) & tok_ok
        is_dec = (types == int(Ent.DECISION)) & tok_ok

        # Fused GLOBAL scatter: [kind, in_combat]
        g_vals = torch.stack(
            [raw[:, self._g_kind].long(), raw[:, self._g_in_combat].long()],
            dim=1,
        ) * is_glob.long().unsqueeze(1)
        g_b = torch.zeros((B + p_sink, 2), device=dev, dtype=torch.long).index_add(
            0, torch.where(is_glob, f_id, sink_b), g_vals
        )[:B]
        g_kind_b = g_b[:, 0]
        g_in_combat_b = g_b[:, 1] > 0
        is_combat_b = (g_kind_b == int(Kind.COMBAT)) & g_in_combat_b

        if combat_only:
            act_seat_b = _sum_b_long(is_dec, raw[:, self._dec_act_seat]).clamp(0, 3)
        else:
            is_cr_b = (g_kind_b == int(Kind.CARD_REWARD)) & (~g_in_combat_b)
            is_shop_b = (g_kind_b == int(Kind.SHOP)) & (~g_in_combat_b)
            dec_vals = torch.stack(
                [raw[:, self._dec_act_seat].long(), raw[:, self._dec_shop_flags].long()],
                dim=1,
            ) * is_dec.long().unsqueeze(1)
            dec_b = torch.zeros((B + p_sink, 2), device=dev, dtype=torch.long).index_add(
                0, torch.where(is_dec, f_id, sink_b), dec_vals
            )[:B]
            act_seat_b = dec_b[:, 0].clamp(0, 3)
            shop_flags_b = dec_b[:, 1]
            is_real_merch_b = is_shop_b & ((shop_flags_b & int(ShopFlag.FAKE_MERCHANT)) == 0)

        # Fused acting-SEAT scatter: [en, stars, hand_cnt, arr_avail, cards_played (, gold)]
        is_seat = (types == int(Ent.SEAT)) & tok_ok
        is_act_seat = is_seat & (raw[:, self._s_seat].long() == act_seat_b[f_id])
        seat_cols = [
            raw[:, self._s_en].float().clamp_min(0.0),
            raw[:, self._s_stars].float().clamp_min(0.0),
            raw[:, self._s_hand_cnt].float().clamp_min(0.0),
            raw[:, self._s_arr_avail].float().clamp_min(0.0),
            raw[:, self._s_cards_played].float().clamp_min(0.0),
        ]
        if not combat_only:
            seat_cols.append(raw[:, self._s_gold].float().clamp_min(0.0))
        seat_vals = torch.stack(seat_cols, dim=1) * is_act_seat.float().unsqueeze(1)
        seat_b = torch.zeros((B + p_sink, len(seat_cols)), device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_act_seat, f_id, sink_b), seat_vals
        )[:B]
        seat_en_b = seat_b[:, 0]
        seat_stars_b = seat_b[:, 1]
        seat_hand_cnt_b = seat_b[:, 2]
        seat_arr_avail_b = seat_b[:, 3]
        seat_cards_played_b = seat_b[:, 4]
        if not combat_only:
            seat_gold_b = seat_b[:, 5]

        # Arrow token fallback (matches fool_control_v1.py)
        is_arr_tok = (
            (types == int(Ent.ARROW))
            & tok_ok
            & (raw[:, self._arr_seat].long() == act_seat_b[f_id])
            & (self._id_arr_avail > 0)
            & (raw[:, self._arr_status].long() == self._id_arr_avail)
        )
        arr_avail_b = torch.maximum(seat_arr_avail_b, _sum_b_float(is_arr_tok, ones_m))

        # Owned relics for acting seat (fused multi-column index_add)
        is_relic = (types == int(Ent.RELIC)) & tok_ok
        r_seat = raw[:, self._r_seat].long()
        r_zone = raw[:, self._r_zone].long()
        r_id = raw[:, self._r_id].long().clamp(0, max(self._n_relic_rows - 1, 0))
        r_owned_act = is_relic & (r_zone == int(ItemZone.OWNED)) & ((r_seat == act_seat_b[f_id]) | (r_seat < 0))

        def _rel_hit(rid_val: int) -> Tensor:
            if rid_val <= 0:
                return torch.zeros(M, device=dev, dtype=torch.float32)
            return (r_owned_act & (r_id == rid_val)).float()

        has_cardplay_rel_m = torch.zeros(M, device=dev, dtype=torch.bool)
        for rid_cp in self._cardplay_relic_ids:
            has_cardplay_rel_m = has_cardplay_rel_m | (r_owned_act & (r_id == rid_cp))

        rel_flags_cols = [
            _rel_hit(self._id_rel_mummified),
            _rel_hit(self._id_rel_pocketwatch),
            _rel_hit(self._id_rel_choker),
            has_cardplay_rel_m.float(),
        ]
        if not combat_only:
            is_paels_m = r_owned_act & (self._id_rel_paels > 0) & (r_id == self._id_rel_paels)
            rel_flags_cols.append(is_paels_m.float())
        rel_flags_m = torch.stack(rel_flags_cols, dim=1)
        rel_flags_b = torch.zeros((B + p_sink, len(rel_flags_cols)), device=dev, dtype=torch.float32).index_add(
            0, torch.where(r_owned_act, f_id, sink_b), rel_flags_m
        )[:B]
        has_mummified_b = rel_flags_b[:, 0] > 0.5
        has_pocketwatch_b = rel_flags_b[:, 1] > 0.5
        has_choker_b = rel_flags_b[:, 2] > 0.5
        has_cardplay_rel_b = rel_flags_b[:, 3] > 0.5

        rel0 = rel[:, 0].long()
        rel0_ok = (rel0 >= 0) & (rel0 < BT)
        rel0_clamped = rel0.clamp(0, bt_max)

        # ---- 1 & 2. Non-combat branches (strictly skipped when combat_only=True) ----
        if not combat_only:
            has_paels_b = (rel_flags_b[:, 4] > 0.5).float()
            r_ctr = raw[:, self._r_ctr].float()
            paels_ctr_b = _max_b_float(is_paels_m, r_ctr.clamp(0.0, 2.0))

            # ---- 1. Branch 1: CardRewardAltV1 (Kind.CARD_REWARD -> Ent.OPTION, compact K_CR=8) ----
            is_opt = (types == int(Ent.OPTION)) & tok_ok
            opt_kind = raw[:, self._o_kind].long()
            opt_key = raw[:, self._o_key].long()
            opt_flags = raw[:, self._o_flags].long()
            opt_price = raw[:, self._o_price].float()
            opt_usable = (opt_flags & int(OptionFlag.LOCKED | OptionFlag.WAS_CHOSEN)) == 0

            is_cr_alt = is_opt & (opt_kind == int(OptionKind.CARD_REWARD_ALT)) & is_cr_b[f_id]
            cr_alt_id = opt_key - self._cr_alt_off
            is_alt_skip = is_cr_alt & (self._id_alt_skip > 0) & (cr_alt_id == self._id_alt_skip)
            is_alt_sac = is_cr_alt & (self._id_alt_sac > 0) & (cr_alt_id == self._id_alt_sac)
            is_alt_reroll = is_cr_alt & (self._id_alt_reroll > 0) & (cr_alt_id == self._id_alt_reroll)

            alt_pair_m = torch.stack(
                [(is_alt_sac & opt_usable).float(), (is_alt_reroll & opt_usable).float()],
                dim=1,
            )
            alt_pair_b = torch.zeros((B + p_sink, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_cr_alt, f_id, sink_b), alt_pair_m
            )[:B]
            has_better_alt_b = ((alt_pair_b[:, 0] > 0.5) | (alt_pair_b[:, 1] > 0.5)).float()

            cr_f = is_cr_alt.float()
            paels_ctr_m = paels_ctr_b[f_id]
            has_paels_m = has_paels_b[f_id]
            better_m = has_better_alt_b[f_id]
            paels_trig_m = (is_alt_sac & (has_paels_m > 0.5) & (paels_ctr_m >= 0.5)).float()

            cr_feats_m = torch.stack(
                [
                    cr_f,
                    is_alt_skip.float(),
                    is_alt_sac.float(),
                    is_alt_reroll.float(),
                    (paels_ctr_m / 2.0).clamp(0.0, 1.0) * has_paels_m,
                    paels_trig_m,
                    better_m,
                    is_alt_skip.float() * better_m,
                ],
                dim=1,
            ) * cr_f.unsqueeze(1)  # (M, 8)

            # Collision-free per-frame compaction into (B * K_CR, 8) via cumsum
            K_CR = DP1_CR_ALT_SLOTS
            B_CR = B * K_CR
            sink_bcr = (B_CR + row_off) if row_off is not None else torch.full((M,), B_CR, device=dev, dtype=torch.long)
            cr_present_bt = (
                torch.zeros(BT + p_sink, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_cr_alt, tok_dst, sink_bt), cr_f
                )[:BT].view(B, T) > 0.5
            )
            cr_rank_bt = (cr_present_bt.long().cumsum(dim=1) - 1).reshape(BT)
            cr_slot_m = cr_rank_bt[tok_dst]
            cr_in_cap = is_cr_alt & (cr_slot_m >= 0) & (cr_slot_m < K_CR)
            cr_k_dst = torch.where(cr_in_cap, f_id * K_CR + cr_slot_m.clamp(0, K_CR - 1), sink_bcr)
            cr_feat_bk = torch.zeros((B_CR + p_sink, DP1_CR_ALT_DIM), device=dev, dtype=torch.float32).index_add(
                0, cr_k_dst, cr_feats_m * cr_in_cap.float().unsqueeze(1)
            )[:B_CR].to(dtype)
            cr_mask_bk_f = torch.zeros(B_CR + p_sink, device=dev, dtype=torch.float32).index_add(
                0, cr_k_dst, cr_in_cap.float()
            )[:B_CR].clamp(0.0, 1.0)
            cr_tok_raw = torch.zeros(B_CR + p_sink, device=dev, dtype=torch.int32).scatter_reduce(
                0, cr_k_dst, torch.where(cr_in_cap, tok_dst, 0).to(torch.int32), reduce="amax", include_self=True,
            )[:B_CR].long()
            cr_tok_bk = torch.where(cr_mask_bk_f > 0.5, cr_tok_raw.clamp(0, bt_max), _spread_dummy_tok(K_CR))
            cr_mask_bk = cr_mask_bk_f.to(dtype)

            # ---- 2. Branch 2: ShopDiscountFirstV1 (Kind.SHOP -> Ent.OPTION, compact K_SH=24) ----
            is_sh_opt = is_opt & (opt_kind == int(OptionKind.SHOP_ENTRY)) & is_shop_b[f_id]
            sh_stocked = is_sh_opt & ((opt_flags & int(OptionFlag.STOCKED)) != 0) & opt_usable & (opt_price >= 0.0)
            sh_aff = sh_stocked & (seat_gold_b[f_id] >= opt_price)

            tok_rel_id = torch.zeros(BT + p_sink, device=dev, dtype=torch.long).index_add(
                0, torch.where(is_relic, tok_dst, sink_bt), torch.where(is_relic, r_id, 0)
            )[:BT]
            rel1 = rel[:, 1].long()
            rel1_ok = is_sh_opt & (rel1 >= 0) & (rel1 < BT)
            direct_rid = torch.where(rel1_ok, tok_rel_id[rel1.clamp(0, bt_max)], 0)

            is_ref_rel = (
                (types == int(Ent.REF))
                & rel0_ok
                & (raw[:, self._rf_cat].long() == int(RefCategory.RELIC))
            )
            ref_rid_bt = torch.zeros(BT + p_sink, device=dev, dtype=torch.int32).scatter_reduce(
                0,
                torch.where(is_ref_rel, rel0_clamped, sink_bt),
                torch.where(is_ref_rel, (raw[:, self._rf_vid].long() - self._ref_relic_off).clamp(0, max(self._n_relic_rows - 1, 0)), 0).to(torch.int32),
                reduce="amax",
                include_self=True,
            )[:BT].long()
            opt_linked_rid = torch.where(direct_rid > 1, direct_rid, torch.where(is_sh_opt, ref_rid_bt[tok_dst], 0))

            real_m = is_real_merch_b[f_id]
            is_memb_opt = sh_aff & real_m & (self._id_rel_membership > 0) & (opt_linked_rid == self._id_rel_membership)
            is_cour_opt = sh_aff & real_m & (self._id_rel_courier > 0) & (opt_linked_rid == self._id_rel_courier)
            is_disc_opt = is_memb_opt | is_cour_opt

            disc_sum_m = torch.stack(
                [
                    is_memb_opt.float(),
                    is_cour_opt.float(),
                    torch.where(sh_stocked & (~is_disc_opt), opt_price, 0.0),
                ],
                dim=1,
            )
            disc_sum_b = torch.zeros((B + p_sink, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_sh_opt, f_id, sink_b), disc_sum_m
            )[:B]
            has_memb_b = disc_sum_b[:, 0] > 0.5
            has_cour_b = disc_sum_b[:, 1] > 0.5
            other_stock_sum_b = disc_sum_b[:, 2]
            has_disc_b = has_memb_b | has_cour_b
            disc_rate_b = torch.where(has_memb_b, 0.50, torch.where(has_cour_b, 0.20, 0.0))

            disc_price_min_b = torch.full((B + p_sink,), 1e6, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(is_disc_opt, f_id, sink_b), torch.where(is_disc_opt, opt_price, 1e6),
                reduce="amin", include_self=True,
            )[:B]
            disc_price_b = torch.where(has_disc_b, disc_price_min_b, 0.0)
            gold_after_b = (seat_gold_b - disc_price_b).clamp_min(0.0)
            denom_b = (1.0 - disc_rate_b).clamp_min(0.1)
            orig_buyable_b = torch.minimum(other_stock_sum_b, gold_after_b / denom_b)
            est_saved_norm_b = ((orig_buyable_b * disc_rate_b) / 200.0).clamp(0.0, 2.0) * has_disc_b.float()

            sh_f = is_sh_opt.float()
            other_while_disc = (sh_stocked & (~is_disc_opt) & has_disc_b[f_id]).float()
            sh_feats_m = torch.stack(
                [
                    is_disc_opt.float(),
                    other_while_disc,
                    est_saved_norm_b[f_id],
                    real_m.float(),
                ],
                dim=1,
            ) * sh_f.unsqueeze(1)  # (M, 4)

            K_SH = DP1_SHOP_SLOTS
            B_SH = B * K_SH
            sink_bsh = (B_SH + row_off) if row_off is not None else torch.full((M,), B_SH, device=dev, dtype=torch.long)
            sh_present_bt = (
                torch.zeros(BT + p_sink, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_sh_opt, tok_dst, sink_bt), sh_f
                )[:BT].view(B, T) > 0.5
            )
            sh_rank_bt = (sh_present_bt.long().cumsum(dim=1) - 1).reshape(BT)
            sh_slot_m = sh_rank_bt[tok_dst]
            sh_in_cap = is_sh_opt & (sh_slot_m >= 0) & (sh_slot_m < K_SH)
            sh_k_dst = torch.where(sh_in_cap, f_id * K_SH + sh_slot_m.clamp(0, K_SH - 1), sink_bsh)
            sh_feat_bk = torch.zeros((B_SH + p_sink, DP1_SHOP_DISC_DIM), device=dev, dtype=torch.float32).index_add(
                0, sh_k_dst, sh_feats_m * sh_in_cap.float().unsqueeze(1)
            )[:B_SH].to(dtype)
            sh_mask_bk_f = torch.zeros(B_SH + p_sink, device=dev, dtype=torch.float32).index_add(
                0, sh_k_dst, sh_in_cap.float()
            )[:B_SH].clamp(0.0, 1.0)
            sh_tok_raw = torch.zeros(B_SH + p_sink, device=dev, dtype=torch.int32).scatter_reduce(
                0, sh_k_dst, torch.where(sh_in_cap, tok_dst, 0).to(torch.int32), reduce="amax", include_self=True,
            )[:B_SH].long()
            sh_tok_bk = torch.where(sh_mask_bk_f > 0.5, sh_tok_raw.clamp(0, bt_max), _spread_dummy_tok(K_SH))
            sh_mask_bk = sh_mask_bk_f.to(dtype)

        # ---- 3. Branch 3: PowerBuffFirstV1 (Kind.COMBAT -> Ent.CARD Zone.HAND) ----
        is_cr = (types == int(Ent.CREATURE)) & tok_ok & is_combat_b[f_id]
        cr_kind = raw[:, self._cr_kind].long()
        cr_seat = raw[:, self._cr_seat].long()
        cr_alive = raw[:, self._cr_alive].long() == 1
        is_act_player = is_cr & (cr_kind == int(CreatureKind.PLAYER)) & (cr_seat == act_seat_b[f_id]) & cr_alive
        is_live_enemy = is_cr & (cr_kind == int(CreatureKind.ENEMY)) & cr_alive

        role_val = torch.where(is_act_player, 1, torch.where(is_live_enemy, 2, 0)).to(torch.long)
        tok_role = torch.zeros(BT + p_sink, device=dev, dtype=torch.long).index_add(
            0, torch.where(is_act_player | is_live_enemy, tok_dst, sink_bt), role_val
        )[:BT]

        is_pow = (types == int(Ent.POWER)) & rel0_ok
        pw_b = (rel0_clamped // max(T, 1)).clamp(0, max(B - 1, 0))
        pw_pid = raw[:, self._pw_pid].long()
        pw_pos = raw[:, self._pw_amt].float() > 0.0
        owner_role = torch.where(rel0_ok, tok_role[rel0_clamped], 0)
        pw_on_p = is_pow & (owner_role == 1) & pw_pos
        pw_on_e = is_pow & (owner_role == 2) & pw_pos

        def _pw_e_hit(pid_val: int) -> Tensor:
            if pid_val <= 0:
                return torch.zeros(M, device=dev, dtype=torch.float32)
            return (pw_on_e & (pw_pid == pid_val)).float()

        # Fused enemy power batch flags: [impaled, weak, vuln, thorns] + player cardplay power
        p_cp_m = torch.zeros(M, device=dev, dtype=torch.bool)
        for pid_cp in self._cardplay_power_ids:
            p_cp_m = p_cp_m | (pw_on_p & (pw_pid == pid_cp))

        pw_e_vuln_m = _pw_e_hit(self._id_pw_vuln)
        pw_e_art_m = _pw_e_hit(self._id_pw_artifact)
        pw_b_vals = torch.stack(
            [
                _pw_e_hit(self._id_pw_impaled),
                _pw_e_hit(self._id_pw_weak),
                pw_e_vuln_m,
                _pw_e_hit(self._id_pw_thorns),
                p_cp_m.float(),
            ],
            dim=1,
        )
        pw_b_sum = torch.zeros((B + p_sink, 5), device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_e | p_cp_m, pw_b, sink_b), pw_b_vals
        )[:B]
        any_e_impaled_b = pw_b_sum[:, 0] > 0.5
        any_e_weak_b = pw_b_sum[:, 1] > 0.5
        any_e_vuln_b = pw_b_sum[:, 2] > 0.5
        any_e_thorns_b = pw_b_sum[:, 3] > 0.5
        has_cardplay_trig_b = has_cardplay_rel_b | (pw_b_sum[:, 4] > 0.5)

        # Fused per-enemy-token flags: [has_vuln, has_art]
        pw_tok_vals = torch.stack([pw_e_vuln_m, pw_e_art_m], dim=1)
        pw_tok_sum = torch.zeros((BT + p_sink, 2), device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_e, rel0_clamped, sink_bt), pw_tok_vals
        )[:BT]
        e_has_vuln_bt = pw_tok_sum[:, 0] > 0.5
        e_has_art_bt = pw_tok_sum[:, 1] > 0.5

        e_not_vuln = is_live_enemy & (~e_has_vuln_bt[tok_dst])
        e_not_vuln_no_art = e_not_vuln & (~e_has_art_bt[tok_dst])
        e_with_art = is_live_enemy & e_has_art_bt[tok_dst]
        e_stat_m = torch.stack([e_not_vuln.float(), e_not_vuln_no_art.float(), e_with_art.float()], dim=1)
        e_stat_b = torch.zeros((B + p_sink, 3), device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_live_enemy, f_id, sink_b), e_stat_m
        )[:B]
        any_e_unvuln_b = e_stat_b[:, 0] > 0.5
        any_e_vuln_open_b = e_stat_b[:, 1] > 0.5
        any_e_art_b = e_stat_b[:, 2] > 0.5

        # 3b. Fused Ent.VAR aggregation onto card tokens: [dmg, blk, hits]
        is_var = (types == int(Ent.VAR)) & rel0_ok & (raw[:, self._v_tgt].long() < 0)
        v_vid = raw[:, self._v_vid].long()
        v_val = torch.where(
            raw[:, self._v_shown].long() > 0,
            raw[:, self._v_shown].float(),
            raw[:, self._v_base].float(),
        ).clamp(0.0, 999.0)

        def _var_hit(va: int, vb: int) -> Tensor:
            if va <= 0 and vb <= 0:
                return torch.zeros(M, device=dev, dtype=torch.bool)
            if va > 0 and vb > 0:
                return is_var & ((v_vid == va) | (v_vid == vb))
            return is_var & (v_vid == (va if va > 0 else vb))

        vh_dmg = _var_hit(self._id_v_dmg, self._id_v_calc_dmg)
        vh_blk = _var_hit(self._id_v_blk, self._id_v_calc_blk)
        vh_hits = _var_hit(self._id_v_hits, self._id_v_calc_hits)
        vh_any = vh_dmg | vh_blk | vh_hits
        var_vals_m = torch.stack(
            [
                torch.where(vh_dmg, v_val, 0.0),
                torch.where(vh_blk, v_val, 0.0),
                torch.where(vh_hits, v_val, 0.0),
            ],
            dim=1,
        )
        var_dst = torch.where(vh_any, rel0_clamped, sink_bt)
        var_bt = torch.zeros((BT + p_sink, 3), device=dev, dtype=torch.float32).scatter_reduce(
            0, var_dst.unsqueeze(1).expand(-1, 3), var_vals_m, reduce="amax", include_self=True,
        )[:BT]

        # 3c. Compact hand scatter: scatter ONLY 3 int64 + 2 float32 scalars per hand card into (B, H=16),
        #     then look up _card_tbl and var_bt on (B, H) instead of all M rows (8x-16x fewer elements + spread sink)!
        H = DP1_HAND_SLOTS
        BH = B * H
        is_hand = (
            (types == int(Ent.CARD))
            & tok_ok
            & is_combat_b[f_id]
            & (raw[:, self._c_zone].long() == int(Zone.HAND))
            & ((raw[:, self._c_seat].long() == act_seat_b[f_id]) | (raw[:, self._c_seat].long() < 0))
        )
        c_pos_raw = raw[:, self._c_pos].long()
        h_slot = torch.where(c_pos_raw >= 0, c_pos_raw, tok_dst % H).clamp(0, H - 1)
        bh_idx = f_id * H + h_slot
        sink_bh = (BH + row_off) if row_off is not None else torch.full((M,), BH, device=dev, dtype=torch.long)
        h_dst = torch.where(is_hand, bh_idx, sink_bh)

        cid_m = raw[:, self._c_id].long().clamp(0, max(self._n_card_rows - 1, 0))
        cflags_m = raw[:, self._c_cflags].long()
        kw_m = raw[:, self._c_kw].long()
        hflags_m = raw[:, self._c_hflags].long()
        raw_cost_m = raw[:, self._c_ecost].float()
        raw_scost_m = raw[:, self._c_scost].float()

        h_bits_m = (
            1
            | ((raw[:, self._c_upg].long() > 0).long() << 1)
            | (((cflags_m & int(CostFlag.COSTS_X)) != 0).long() << 2)
            | (((cflags_m & int(CostFlag.STAR_X)) != 0).long() << 3)
            | (((kw_m & _KW_BIT_EXHAUST) != 0).long() << 4)
            | (((kw_m & _KW_BIT_ETHEREAL) != 0).long() << 5)
            | (((kw_m & _KW_BIT_UNPLAYABLE) != 0).long() << 6)
            | (((hflags_m & int(HandFlag.CAN_PLAY)) != 0).long() << 7)
            | ((raw_cost_m >= 0.0).long() << 8)
        )
        is_hand_l = is_hand.long()
        h_int_m = torch.stack([cid_m, h_bits_m, tok_dst], dim=1) * is_hand_l.unsqueeze(1)
        h_flt_m = torch.stack(
            [raw_cost_m.clamp(0.0, 12.0), raw_scost_m.clamp_min(0.0)],
            dim=1,
        ) * is_hand.float().unsqueeze(1)

        h_int = torch.zeros((BH + p_sink, 3), device=dev, dtype=torch.int32).scatter_reduce(
            0, h_dst.unsqueeze(1).expand(-1, 3), h_int_m.to(torch.int32), reduce="amax", include_self=True,
        )[:BH].long()
        h_flt = torch.zeros((BH + p_sink, 2), device=dev, dtype=torch.float32).scatter_reduce(
            0, h_dst.unsqueeze(1).expand(-1, 2), h_flt_m, reduce="amax", include_self=True,
        )[:BH]

        h_cid = h_int[:, 0].view(B, H)
        h_bits = h_int[:, 1].view(B, H)
        h_tok_raw = h_int[:, 2].view(B, H)
        h_present = (h_bits & 1) != 0
        h_pres_f = h_present.float()

        # Look up static card table and Ent.VAR ONLY on (B, H)
        ct = self._card_tbl[h_cid] * h_pres_f.unsqueeze(-1)  # (B, H, _N_PC_COLS)
        upg_h = (h_bits & 2) != 0
        is_x_h = ((h_bits & 4) != 0) | (ct[:, :, _PC_COSTS_X] > 0.5)
        is_star_x_h = (h_bits & 8) != 0
        is_exh_h = (((h_bits & 16) != 0) | (ct[:, :, _PC_IS_EXHAUST_STAT] > 0.5)).float() * h_pres_f
        is_eth_h = (((h_bits & 32) != 0) | (ct[:, :, _PC_IS_ETH_STAT] > 0.5)).float() * h_pres_f
        is_unplay_h = ((h_bits & 64) != 0) | (ct[:, :, _PC_UNPLAYABLE] > 0.5)
        hf_can_h = (h_bits & 128) != 0
        raw_cost_has_h = (h_bits & 256) != 0

        h_raw_cost = h_flt[:, 0].view(B, H)
        h_raw_scost = h_flt[:, 1].view(B, H)
        en_bh2 = seat_en_b.unsqueeze(1)
        st_bh2 = seat_stars_b.unsqueeze(1)
        stat_cost_h = torch.where(upg_h, ct[:, :, _PC_BASE_COST_U1], ct[:, :, _PC_BASE_COST_U0])
        eff_cost_h = torch.where(
            is_x_h,
            en_bh2,
            torch.where(raw_cost_has_h, h_raw_cost, stat_cost_h).clamp(0.0, 12.0),
        ) * h_pres_f
        eff_scost_h = torch.where(is_star_x_h, st_bh2, h_raw_scost) * h_pres_f
        can_play_h = (
            h_present
            & hf_can_h
            & (~is_unplay_h)
            & (eff_cost_h <= en_bh2 + 1e-4)
            & (eff_scost_h <= st_bh2 + 1e-4)
        )

        v_h = var_bt[h_tok_raw.clamp(0, bt_max)]  # (B, H, 3)
        stat_dmg_h = torch.where(upg_h, ct[:, :, _PC_BASE_DMG_U1], ct[:, :, _PC_BASE_DMG_U0])
        stat_blk_h = torch.where(upg_h, ct[:, :, _PC_BASE_BLK_U1], ct[:, :, _PC_BASE_BLK_U0])
        stat_hits_h = torch.where(upg_h, ct[:, :, _PC_BASE_HITS_U1], ct[:, :, _PC_BASE_HITS_U0])
        eff_dmg_h = torch.where(v_h[:, :, 0] > 0.0, v_h[:, :, 0], stat_dmg_h)
        eff_blk_h = torch.where(v_h[:, :, 1] > 0.0, v_h[:, :, 1], stat_blk_h) * h_pres_f
        eff_hits_h = torch.where(v_h[:, :, 2] > 0.0, v_h[:, :, 2], stat_hits_h)
        eff_hits_h = torch.where((ct[:, :, _PC_IS_ATK] > 0.5) & (eff_hits_h < 1.0), 1.0, eff_hits_h) * h_pres_f
        tot_dmg_h = (eff_dmg_h * eff_hits_h) * h_pres_f
        is_star_spend_h = (eff_scost_h > 0.5).float() * h_pres_f

        # Pairwise feasibility masks (B, H, H)
        play_a = can_play_h.unsqueeze(2)
        play_b = can_play_h.unsqueeze(1)
        cost_a = eff_cost_h.unsqueeze(2)
        cost_b = eff_cost_h.unsqueeze(1)
        scost_a = eff_scost_h.unsqueeze(2)
        scost_b = eff_scost_h.unsqueeze(1)
        en_bh3 = seat_en_b.view(B, 1, 1)
        st_bh3 = seat_stars_b.view(B, 1, 1)

        base_pair = play_a & play_b & self._not_self_h & (scost_a + scost_b <= st_bh3 + 1e-4)
        fn = (base_pair & (cost_a + cost_b <= en_bh3 + 1e-4)).float()
        fz = (base_pair & (cost_a <= en_bh3 + 1e-4)).float()
        fp1 = (base_pair & (cost_a + cost_b <= en_bh3 + 1.0 + 1e-4)).float()

        # Frame-level combat predicates (B, 1)
        arr_ge1_b = (arr_avail_b >= 0.5).float().unsqueeze(1)
        arr_eq1_b = ((arr_avail_b >= 0.5) & (arr_avail_b <= 1.5)).float().unsqueeze(1)
        arr_eq0_b = (arr_avail_b < 0.5).float().unsqueeze(1)
        e_imp_b = any_e_impaled_b.float().unsqueeze(1)
        e_weak_b = any_e_weak_b.float().unsqueeze(1)
        e_vuln_b = any_e_vuln_b.float().unsqueeze(1)
        e_unvuln_b = any_e_unvuln_b.float().unsqueeze(1)
        e_vuln_open_b = any_e_vuln_open_b.float().unsqueeze(1)
        mumm_b = has_mummified_b.float().unsqueeze(1)

        pwatch_lim = has_pocketwatch_b & (seat_cards_played_b >= 1.5)
        choker_lim = has_choker_b & (seat_cards_played_b >= 3.5)
        card_cap_exc_b = pwatch_lim | choker_lim
        free_info_safe_b = ((seat_hand_cnt_b < 8.5) & (~card_cap_exc_b)).float().unsqueeze(1)  # (B, 1)

        # Unpack (B, H) slot attributes for vectorized bmm pairwise computation
        h_atk = ct[:, :, _PC_IS_ATK]
        h_skl = ct[:, :, _PC_IS_SKL]
        h_pwr = ct[:, :, _PC_IS_PWR]
        h_gains_blk = ct[:, :, _PC_GAINS_BLK]
        h_dodge = ct[:, :, _PC_IS_DODGE_ROLL]
        h_shoot = ct[:, :, _PC_IS_SHOOT]
        h_heavy = ct[:, :, _PC_IS_HEAVY_SHOT]
        h_mel = ct[:, :, _PC_IS_MELODY]
        h_wah = ct[:, :, _PC_IS_WAH]
        h_sad_gen = ct[:, :, _PC_IS_SADNESS_GEN]
        h_shiv = ct[:, :, _PC_IS_SHIV]
        h_draw = ct[:, :, _PC_IS_DRAW]
        h_draw_cnt = ct[:, :, _PC_DRAW_CNT]
        h_selfhp = ct[:, :, _PC_IS_SELF_HPLOSS]
        h_orb = ct[:, :, _PC_IS_ORB_CARD]
        h_star_gn = ct[:, :, _PC_IS_STAR_GAIN]
        h_sov = ct[:, :, _PC_IS_SOV_BLADE]
        h_soul = ct[:, :, _PC_IS_SOUL]
        h_doom = ct[:, :, _PC_IS_DOOM]
        h_debuff = ct[:, :, _PC_IS_DEBUFF]
        h_cost_ge1 = (eff_cost_h >= 0.5).float()
        h_cost_ge2 = (eff_cost_h >= 1.5).float()
        h_free_info = ct[:, :, _PC_P_FREE_INFO]
        h_dislodge = ct[:, :, _PC_IS_DISLODGE]

        # G5 producer predicate (B, H)
        a_vuln_ok = (
            ct[:, :, _PC_P_VULN_NORM]
            * e_vuln_open_b
            * torch.where(ct[:, :, _PC_NEEDS_ARROW] > 0.5, arr_ge1_b, torch.ones_like(arr_ge1_b))
            * torch.where(ct[:, :, _PC_NEEDS_IMPALED] > 0.5, e_imp_b, torch.ones_like(e_imp_b))
        )
        a_g5 = (a_vuln_ok + ct[:, :, _PC_P_VULN_EXPOSE] * e_unvuln_b).clamp(0.0, 1.0)
        b_atk_real_half = h_atk * (tot_dmg_h >= 4.0).float() * (0.5 * tot_dmg_h)
        b_draw_x_cnt = h_draw * h_draw_cnt
        b_star_any = ((is_star_spend_h > 0.5) | (h_star_gn > 0.5)).float()

        # ---- Exact vectorized pairwise gains via 3 compact torch.bmm calls (B, 16, K) @ (B, K, 16) ----
        A_dmg = torch.stack(
            [
                ct[:, :, _PC_P_SHOOT_DMG] * arr_ge1_b,                            # G2
                ct[:, :, _PC_P_SERRATED] * e_imp_b,                               # G3
                ct[:, :, _PC_P_ATK_STR] + 3.0 * ct[:, :, _PC_P_ENVENOM],          # G4a+b
                ct[:, :, _PC_P_TRACKING] * e_weak_b,                              # G4c
                ct[:, :, _PC_P_CRUELTY] * e_vuln_b,                               # G4d
                a_g5,                                                             # G5
                ct[:, :, _PC_P_DRW_DMG],                                          # G7
                ct[:, :, _PC_P_SHIV_DMG],                                         # G8
                4.0 * ct[:, :, _PC_P_NEXT_SKL_X2],                                # G9 burst
                ct[:, :, _PC_P_NEXT_ATK_X2],                                      # G9 next atk
                5.0 * ct[:, :, _PC_P_NEXT_PWR_X2] + ct[:, :, _PC_P_STORM],        # G9 sig + G12 storm
                ct[:, :, _PC_P_MEL_DMG],                                          # G10 mel
                ct[:, :, _PC_P_WAH_DMG],                                          # G10 wah
                ct[:, :, _PC_P_JUGG],                                             # G11 jugg
                ct[:, :, _PC_P_RUPTURE],                                          # G11 rupt
                ct[:, :, _PC_P_FOCUS],                                            # G12 focus
                ct[:, :, _PC_P_BLACK_HOLE],                                       # G13 black hole
                ct[:, :, _PC_P_CONQUEROR],                                        # G13 conqueror
                ct[:, :, _PC_P_SOUL_DMG],                                         # G14 soul
                ct[:, :, _PC_P_SLEIGHT],                                          # G14 sleight
                ct[:, :, _PC_IMP_PAY_DMG] * e_imp_b,                              # G17 impaled dmg
            ],
            dim=2,
        )  # (B, H, 21)
        B_dmg = torch.stack(
            [
                h_shoot * (1.0 + 2.0 * h_heavy),
                h_atk * (0.5 * tot_dmg_h).clamp_min(4.0),
                h_atk * eff_hits_h,
                h_atk * (0.5 * tot_dmg_h).clamp_min(3.0),
                h_atk * (0.25 * tot_dmg_h).clamp_min(2.0),
                b_atk_real_half,
                b_draw_x_cnt,
                h_shiv,
                h_skl,
                h_atk * tot_dmg_h.clamp_min(5.0),
                h_pwr,
                h_mel,
                h_wah,
                h_gains_blk,
                h_selfhp,
                h_orb,
                b_star_any,
                h_sov * tot_dmg_h.clamp_min(8.0),
                h_soul,
                h_debuff,
                h_dislodge,
            ],
            dim=1,
        )  # (B, 21, H)
        pair_dmg = fn * (torch.bmm(A_dmg, B_dmg) + ct[:, :, _PC_P_ANY_DMG].unsqueeze(2))

        a_blk_pos = ct[:, :, _PC_P_BLK_VAL] > 0.0
        a_is_shad = ct[:, :, _PC_P_SHADOWMELD] > 0.5
        A_blk = torch.stack(
            [
                (a_blk_pos & a_is_shad).float(),                                                  # G1 shadowmeld
                (a_blk_pos & (~a_is_shad)).float() * ct[:, :, _PC_P_BLK_VAL],                     # G1 normal
                ct[:, :, _PC_P_SHOOT_BLK] * arr_ge1_b + 6.0 * ct[:, :, _PC_IS_CHO_FIRM] * arr_eq1_b,  # G2 + G17a
                4.0 * ct[:, :, _PC_P_RAGE],                                                       # G4 rage
                ct[:, :, _PC_P_NEXT_SKL_X2],                                                      # G9 burst
                5.0 * ct[:, :, _PC_P_NEXT_PWR_X2],                                                # G9 sig
                ct[:, :, _PC_P_SADNESS_BLK],                                                      # G10 sadness
                ct[:, :, _PC_P_EXH_BLK],                                                          # G11 exh
                ct[:, :, _PC_P_FOCUS],                                                            # G12 focus
                ct[:, :, _PC_P_CHILD_STARS],                                                      # G13 child stars
                ct[:, :, _PC_P_DANSE],                                                            # G14 danse
                ct[:, :, _PC_P_SHROUD],                                                           # G14 shroud
                ct[:, :, _PC_P_SPIRIT_ASH],                                                       # G14 spirit ash
            ],
            dim=2,
        )  # (B, H, 13)
        B_blk = torch.stack(
            [
                h_gains_blk * eff_blk_h.clamp_min(5.0),
                h_gains_blk * (1.0 + h_dodge),
                h_shoot,
                h_atk,
                h_skl * eff_blk_h.clamp_min(4.0),
                h_pwr,
                h_sad_gen,
                is_exh_h,
                h_orb,
                is_star_spend_h,
                h_cost_ge2,
                h_doom,
                is_eth_h,
            ],
            dim=1,
        )  # (B, 13, H)
        pair_blk = fn * (torch.bmm(A_blk, B_blk) + ct[:, :, _PC_P_ANY_BLK].unsqueeze(2))

        g16_mask = fp1 * (h_free_info * free_info_safe_b).unsqueeze(2) * (1.0 - h_free_info).unsqueeze(1)

        A_drw = torch.stack(
            [
                a_blk_pos.float() * ct[:, :, _PC_P_BLK_DRW],    # G1 drw
                ct[:, :, _PC_P_SHOOT_DRW] * arr_ge1_b,          # G2 drw
                ct[:, :, _PC_P_CALAMITY],                       # G4 calamity
                ct[:, :, _PC_P_MEL_DRW],                        # G10 mel drw
                ct[:, :, _PC_P_EXH_DRW],                        # G11 exh drw
                ct[:, :, _PC_IMP_PAY_DRW] * e_imp_b,            # G17 imp drw
            ],
            dim=2,
        )  # (B, H, 6)
        B_drw = torch.stack(
            [
                h_gains_blk,
                h_shoot,
                h_atk,
                h_mel,
                is_exh_h,
                h_dislodge,
            ],
            dim=1,
        )  # (B, 6, H)
        pair_drw = fn * torch.bmm(A_drw, B_drw) + g16_mask * 1.5

        pair_eng = (
            fn * (
                ct[:, :, _PC_P_ANY_ENG].unsqueeze(2)
                + ct[:, :, _PC_P_DRW_ENG].unsqueeze(2) * b_draw_x_cnt.unsqueeze(1)
                + (ct[:, :, _PC_IMP_PAY_ENG] * e_imp_b).unsqueeze(2) * h_dislodge.unsqueeze(1)
            )
            + fz * (
                ct[:, :, _PC_P_NEXT_SKL_FREE].unsqueeze(2) * (h_skl * h_cost_ge1 * eff_cost_h).unsqueeze(1)
                + (mumm_b * h_pwr).unsqueeze(2) * (h_cost_ge1 * (0.75 * eff_cost_h).clamp_max(2.0)).unsqueeze(1)
            )
            + fp1 * (ct[:, :, _PC_P_SUBROUTINE].unsqueeze(2) * h_pwr.unsqueeze(1))
            + g16_mask
        )

        # G17 conditional payoff protection indicators
        g17_chofirm = fn * (ct[:, :, _PC_IS_CHO_FIRM] * arr_eq1_b).unsqueeze(2) * h_shoot.unsqueeze(1)
        g17_imp_a = ((ct[:, :, _PC_IMP_PAY_DMG] + ct[:, :, _PC_IMP_PAY_ENG] + ct[:, :, _PC_IMP_PAY_DRW]) > 0.5).float() * e_imp_b
        g17_imp_hit = fn * g17_imp_a.unsqueeze(2) * h_dislodge.unsqueeze(1)
        g17_any = (g17_chofirm > 0.5) | (g17_imp_hit > 0.5)
        protects_cond_a = g17_any.any(dim=2).float()
        breaks_cond_b = g17_any.any(dim=1).float()

        # ---- Reduce pairwise (B, H, H) into Producer [0..7] and Consumer [8..15] ----
        pair_active = (pair_dmg + pair_blk + pair_eng + pair_drw) > 1e-4

        h_play = can_play_h.float()
        p_free_info_h = h_play * h_free_info * free_info_safe_b
        p_is_prod = (pair_active.any(dim=2) | (p_free_info_h > 0.5)).float()
        p_cons_cnt = (pair_active.float().sum(dim=2) / 5.0).clamp(0.0, 2.0)
        p_free_dmg = (pair_dmg.sum(dim=2) / 20.0).clamp(0.0, 2.0)
        p_free_blk = (pair_blk.sum(dim=2) / 15.0).clamp(0.0, 2.0)
        p_free_eng = (pair_eng.sum(dim=2) / 2.0).clamp(0.0, 2.0)
        p_free_drw = (pair_drw.sum(dim=2) / 3.0).clamp(0.0, 2.0)

        c_is_dom = pair_active.any(dim=1).float()
        c_waste_dmg = (pair_dmg.sum(dim=1) / 20.0).clamp(0.0, 2.0)
        c_waste_blk = (pair_blk.sum(dim=1) / 15.0).clamp(0.0, 2.0)
        c_waste_eng = (pair_eng.sum(dim=1) / 2.0).clamp(0.0, 2.0)
        c_waste_drw = (pair_drw.sum(dim=1) / 3.0).clamp(0.0, 2.0)

        # G18: Zero-Effect Whiffs
        h_imp_whiff = ct[:, :, _PC_IS_IMP_WHIFF]
        no_imp_no_cp = ((~any_e_impaled_b) & (~has_cardplay_trig_b)).float().unsqueeze(1)
        c_zero_whiff = (h_play * ((h_shoot * arr_eq0_b) + (h_imp_whiff * no_imp_no_cp))).clamp(0.0, 1.0)

        exc_h = (
            card_cap_exc_b.float().unsqueeze(1)
            + (any_e_art_b | any_e_thorns_b).float().unsqueeze(1) * h_atk
        ).clamp(0.0, 1.0) * h_play

        pf_bh = torch.stack(
            [
                p_is_prod,
                p_cons_cnt,
                p_free_dmg,
                p_free_blk,
                p_free_eng,
                p_free_drw,
                p_free_info_h,
                protects_cond_a,
                c_is_dom,
                c_waste_dmg,
                c_waste_blk,
                c_waste_eng,
                c_waste_drw,
                breaks_cond_b,
                c_zero_whiff,
                exc_h,
            ],
            dim=2,
        ) * h_pres_f.unsqueeze(-1)  # (B, H, 16)

        pf_feat_bh = pf_bh.reshape(BH, DP1_POWER_FIRST_DIM).to(dtype)
        pf_mask_bh = h_pres_f.reshape(BH).to(dtype)
        pf_tok_bh = torch.where(
            h_present.reshape(BH),
            h_tok_raw.reshape(BH).clamp(0, bt_max),
            _spread_dummy_tok(H),
        )

        if combat_only:
            return pf_feat_bh, pf_mask_bh, pf_tok_bh
        return (
            cr_feat_bk, cr_mask_bk, cr_tok_bk,
            sh_feat_bk, sh_mask_bk, sh_tok_bk,
            pf_feat_bh, pf_mask_bh, pf_tok_bh,
        )

    @torch.no_grad()
    def extract_features_compact(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Extract compact slot-indexed features for all 3 branches (non-combat / mixed path)."""
        out = self._extract_core(types, raw, rel, dest, B, T, dtype, combat_only=False)
        return out  # type: ignore[return-value]

    @torch.no_grad()
    def extract_features_combat_only(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Bit-exact combat-only compact extraction (Branch 3 only; Branches 1 & 2 skipped)."""
        out = self._extract_core(types, raw, rel, dest, B, T, dtype, combat_only=True)
        return out  # type: ignore[return-value]

    @torch.no_grad()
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
        """Legacy dense ``(BT, ...)`` feature API (delegates to fast compact extractor)."""
        (
            cr_feat_bk, cr_mask_bk, cr_tok_bk,
            sh_feat_bk, sh_mask_bk, sh_tok_bk,
            pf_feat_bh, pf_mask_bh, pf_tok_bh,
        ) = self.extract_features_compact(types, raw, rel, dest, B, T, dtype)
        dev = types.device
        BT = B * T
        cr_feat_bt = torch.zeros((BT, DP1_CR_ALT_DIM), device=dev, dtype=dtype).index_add(
            0, cr_tok_bk, cr_feat_bk * cr_mask_bk.unsqueeze(-1)
        )
        cr_mask_bt = torch.zeros(BT, device=dev, dtype=dtype).index_add(0, cr_tok_bk, cr_mask_bk)
        sh_feat_bt = torch.zeros((BT, DP1_SHOP_DISC_DIM), device=dev, dtype=dtype).index_add(
            0, sh_tok_bk, sh_feat_bk * sh_mask_bk.unsqueeze(-1)
        )
        sh_mask_bt = torch.zeros(BT, device=dev, dtype=dtype).index_add(0, sh_tok_bk, sh_mask_bk)
        pf_feat_bt = torch.zeros((BT, DP1_POWER_FIRST_DIM), device=dev, dtype=dtype).index_add(
            0, pf_tok_bh, pf_feat_bh * pf_mask_bh.unsqueeze(-1)
        )
        pf_mask_bt = torch.zeros(BT, device=dev, dtype=dtype).index_add(0, pf_tok_bh, pf_mask_bh)
        return cr_feat_bt, cr_mask_bt, sh_feat_bt, sh_mask_bt, pf_feat_bt, pf_mask_bt

    def apply_post_kid_tok_combat(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        pre_feats: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Combat-fast path: runs compact ``(B*16)`` Branch 3 MLP only; Branches 1 & 2 skipped."""
        dtype = self.pwr_card_in.weight.dtype
        if pre_feats is not None:
            pf_feat_bh, pf_mask_bh, pf_tok_bh = pre_feats
        else:
            pf_feat_bh, pf_mask_bh, pf_tok_bh = self.extract_features_combat_only(
                types, raw, rel, dest, B, T, dtype
            )
        out_dt = P_tok.dtype
        BT = B * T
        h_pf = F.gelu(self.pwr_card_in(pf_feat_bh), approximate="tanh")
        h_pf_m = h_pf * pf_mask_bh.to(h_pf.dtype).unsqueeze(-1)
        d_pf_tok = self.pwr_card_tok_out(h_pf_m).to(out_dt)
        d_pf_logit = self.pwr_card_logit_out(h_pf_m).squeeze(-1).float()
        P_tok_out = P_tok.index_add(0, pf_tok_bh, d_pf_tok)
        dp1_tok_logit = P_tok.new_zeros(BT, dtype=torch.float32).index_add(0, pf_tok_bh, d_pf_logit)
        return P_tok_out, dp1_tok_logit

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
        pre_feats: tuple[Tensor, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Apply zero-init ``DominatedAndPowerFirstV1`` residuals to ``P_tok`` and return direct token logits.

        Accepts either:
          - compact 9-tuple from ``extract_features_compact`` (fast path: 12x fewer MLP rows),
          - compact 3-tuple from ``extract_features_combat_only``,
          - legacy dense 6-tuple from ``extract_features``, or
          - ``None`` (automatically invokes ``extract_features_compact``).
        """
        dtype = self.cr_alt_in.weight.dtype
        out_dt = P_tok.dtype
        BT = B * T
        if pre_feats is None:
            pre_feats = self.extract_features_compact(types, raw, rel, dest, B, T, dtype)

        if len(pre_feats) == 3:
            return self.apply_post_kid_tok_combat(
                P_tok, types, raw, rel, dest, B, T, pre_feats=pre_feats  # type: ignore[arg-type]
            )

        if len(pre_feats) == 9:
            (
                cr_feat_bk, cr_mask_bk, cr_tok_bk,
                sh_feat_bk, sh_mask_bk, sh_tok_bk,
                pf_feat_bh, pf_mask_bh, pf_tok_bh,
            ) = pre_feats

            # Branch 1: CardRewardAltV1 (B * 8 rows)
            h_cr = F.gelu(self.cr_alt_in(cr_feat_bk), approximate="tanh")
            h_cr_m = h_cr * cr_mask_bk.to(h_cr.dtype).unsqueeze(-1)
            d_cr_tok = self.cr_alt_tok_out(h_cr_m).to(out_dt)
            d_cr_logit = self.cr_alt_logit_out(h_cr_m).squeeze(-1).float()

            # Branch 2: ShopDiscountFirstV1 (B * 24 rows)
            h_sh = F.gelu(self.shop_disc_in(sh_feat_bk), approximate="tanh")
            h_sh_m = h_sh * sh_mask_bk.to(h_sh.dtype).unsqueeze(-1)
            d_sh_tok = self.shop_disc_tok_out(h_sh_m).to(out_dt)
            d_sh_logit = self.shop_disc_logit_out(h_sh_m).squeeze(-1).float()

            # Branch 3: PowerBuffFirstV1 (B * 16 rows)
            h_pf = F.gelu(self.pwr_card_in(pf_feat_bh), approximate="tanh")
            h_pf_m = h_pf * pf_mask_bh.to(h_pf.dtype).unsqueeze(-1)
            d_pf_tok = self.pwr_card_tok_out(h_pf_m).to(out_dt)
            d_pf_logit = self.pwr_card_logit_out(h_pf_m).squeeze(-1).float()

            # Single combined scatter into P_tok and dp1_tok_logit (copies (BT, d) only ONCE!)
            all_tok = torch.cat([cr_tok_bk, sh_tok_bk, pf_tok_bh], dim=0)
            all_d_tok = torch.cat([d_cr_tok, d_sh_tok, d_pf_tok], dim=0)
            all_d_logit = torch.cat([d_cr_logit, d_sh_logit, d_pf_logit], dim=0)
            P_tok_out = P_tok.index_add(0, all_tok, all_d_tok)
            dp1_tok_logit = P_tok.new_zeros(BT, dtype=torch.float32).index_add(0, all_tok, all_d_logit)
            return P_tok_out, dp1_tok_logit

        # Legacy 6-tuple dense fallback
        cr_feat_bt, cr_mask_bt, sh_feat_bt, sh_mask_bt, pf_feat_bt, pf_mask_bt = pre_feats
        h_cr = F.gelu(self.cr_alt_in(cr_feat_bt), approximate="tanh")
        h_cr_m = h_cr * cr_mask_bt.to(h_cr.dtype).unsqueeze(-1)
        d_cr_tok = self.cr_alt_tok_out(h_cr_m).to(out_dt)
        d_cr_logit = self.cr_alt_logit_out(h_cr_m).squeeze(-1).float()

        h_sh = F.gelu(self.shop_disc_in(sh_feat_bt), approximate="tanh")
        h_sh_m = h_sh * sh_mask_bt.to(h_sh.dtype).unsqueeze(-1)
        d_sh_tok = self.shop_disc_tok_out(h_sh_m).to(out_dt)
        d_sh_logit = self.shop_disc_logit_out(h_sh_m).squeeze(-1).float()

        h_pf = F.gelu(self.pwr_card_in(pf_feat_bt), approximate="tanh")
        h_pf_m = h_pf * pf_mask_bt.to(h_pf.dtype).unsqueeze(-1)
        d_pf_tok = self.pwr_card_tok_out(h_pf_m).to(out_dt)
        d_pf_logit = self.pwr_card_logit_out(h_pf_m).squeeze(-1).float()

        P_tok_out = P_tok + d_cr_tok + d_sh_tok + d_pf_tok
        dp1_tok_logit = d_cr_logit + d_sh_logit + d_pf_logit
        return P_tok_out, dp1_tok_logit
