"""Zero-initialized pure-Python Pile Summary & Next-Hand Forecast Module (``model.pile_forecast_v1 = True``).

Implements ``inputs3.md`` §4.1 as a 100% pure-Python, strictly causal, zero-leakage,
``torch.compile(fullgraph=True)`` & CUDA-Graph compatible residual module (ZERO C# / Host / Protocol /
Tokenizer wire-format changes):

- **Strictly Causal & Zero-Leakage**:
  - Reads ONLY already-public observation tensors (``Ent.CARD`` in ``Zone.DRAW`` / ``Zone.DISCARD`` /
    ``Zone.HAND`` / ``Zone.EXHAUST``, ``Ent.VAR``, ``Ent.SEAT``, ``Ent.POWER``, ``Ent.RELIC``, ``Ent.GLOBAL``,
    plus deterministic static card tables built at ``__init__`` from ``vocab`` / ``catalog``).
  - NEVER reads hidden draw order (``HDRAW``) and NEVER reads ``CardCol.POS`` on draw-pile rows — the
    draw pile is treated strictly as an exchangeable multiset weighted by ``CardCol.COUNT``.
  - Strictly masked to exact ``0.0`` on all non-``Kind.COMBAT`` frames (and whenever ``IN_COMBAT == 0``).

- **64-dim Deterministic Combat Pile & Next-Hand Forecast Features (``PF_DIM = 64``)**:
  1. **Pile Sizes, Reshuffle Split & Cycle Timing (8)**: draw/discard/hand/exhaust sizes,
     reshuffle-imminent flag (``N_d < k``), Stage-1 draw count ``k_draw = min(k, N_d)``, Stage-2
     reshuffle draw count ``k_reshuffle = min(max(0, k - N_d), N_s)``, cycle turns remaining
     ``N_d / max(k, 1)``.
  2. **Draw Pile Category Counts & Fractions (16)**: Block/Defense, Attack/Damage, Power,
     Status/Curse/Unplayable dead draws, 0-cost playable, high-cost ``>= 2`` playable,
     card-draw/cantrip, and Retain cards (both ``count / 10`` and exact ``count / max(N_d, 1)``).
  3. **Discard Pile Category Counts & Fractions (16)**: same 8 categories (counts & exact fractions).
  4. **Exact Hypergeometric Probabilities & Next-Hand Expectations (13)**:
     exact two-stage reshuffle-aware hypergeometric ``P(draw >= 1 block)``, ``P(draw >= 1 attack)``,
     ``P(draw >= 1 status/curse)``, ``P(draw >= 1 draw/cantrip)``, ``P(draw >= 1 power)`` via
     pre-clamped ``torch.lgamma`` (strictly NaN/Inf-free for empty piles / ``N_d == 0`` / ``K == 0``),
     exact linearity-of-expectation counts ``E[block]``, ``E[attack]``, ``E[statuses]``, ``E[0-cost]``,
     ``E[cost >= 2]``, and expected shown ``Block``, ``Damage``, and ``Poison`` sums (``symlog``).
  5. **Next-Turn Carryover Context Already in Obs (11)**: effective next-turn draw count ``k`` & delta
     vs base 5 (``DRAW_CARDS_NEXT_TURN_POWER``, ``MACHINE_LEARNING_POWER``, ``TOOLS_OF_THE_TRADE_POWER``,
     ``MIND_ROT_POWER``, ``CLARITY_POWER``, ``DEMESNE_POWER``, ``TYRANNY_POWER``, ``ENNUI_POWER``,
     ``SNECKO_EYE``, ``FIDDLE``, ``PAELS_BLOOD``, ``RING_OF_THE_DRAKE``, ``POCKETWATCH``),
     ``NEXT_ENERGY`` & extra carryover energy beyond ``SeatCol.MAX_ENERGY`` (``ENERGY_NEXT_TURN_POWER``,
     ``RADIANCE_POWER``, ``ICE_CREAM``, ``ART_OF_WAR``, ``PAELS_TEARS``), ``BLOCK_KEPT`` flag & carried
     amount (``BARRICADE_POWER``, ``BLUR_POWER``, ``STURDY_CLAMP`` up to 10 Block, ``DIAMOND_DIADEM``
     turn 1), next-turn block gain (``BLOCK_NEXT_TURN_POWER``, ``SELF_FORMING_CLAY_POWER``), retained
     hand card count & full-hand retain flag (``RUNIC_PYRAMID``, ``RETAIN_HAND_POWER``,
     ``WELL_LAID_PLANS_POWER``, ``RINGING_TRIANGLE`` turn 1, hand ``Retain`` keyword cards), and
     reshuffle-imminent trigger synergy (``THE_ABACUS``, ``WHITTLING_KNIFE``, ``STRATAGEM_POWER``,
     ``BIIIG_HUG``).

- **Zero-Init Residual Projections**:
  - Three bias-free zero-initialized linear projections (``seat_in``, ``global_in``, ``global_post``:
    ``PF_DIM -> d_model``) injecting into the acting ``Ent.SEAT`` token, pre-backbone ``Ent.GLOBAL``,
    and post-backbone ``global_ctx``, guaranteeing exact ``0.0`` Step-0 logit & value diff on CPU & CUDA
    in both ``fp32`` and ``bf16``.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .relic_mech import (
    S_ATK_P,
    S_BLOCK,
    S_CARDS_P,
    S_ENERGY,
    S_HAND,
    MechShared,
    MechSlots,
    build_mech_shared,
)
from .schema import (
    CardCol,
    CostFlag,
    G,
    Kind,
    PowerCol,
    RelicCol,
    SeatCol,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

# --------------------------------------------------------------------------- keyword bit positions
# schema.py:534 — CARDS.keyword_bits bit (k-1) = CardKeyword k, k = 1..7
UNPLAYABLE_KEYWORD_BIT = 1 << 3  # CardKeyword.Unplayable == 4
RETAIN_KEYWORD_BIT = 1 << 4      # CardKeyword.Retain == 5

# --------------------------------------------------------------------------- feature dimension & indices

PF_DIM = 64

# Block A: Pile sizes, reshuffle split & cycle timing (0..7)
PF_DRAW_SIZE_NORM = 0
PF_DISCARD_SIZE_NORM = 1
PF_HAND_SIZE_NORM = 2
PF_EXHAUST_SIZE_NORM = 3
PF_RESHUFFLE_IMMINENT = 4
PF_K_DRAW_NORM = 5
PF_K_RESHUFFLE_NORM = 6
PF_CYCLE_TURNS_REM = 7

# Block B: Draw pile category counts (8..15) & exact fractions (16..23)
PF_DRAW_CNT_BLOCK = 8
PF_DRAW_CNT_ATTACK = 9
PF_DRAW_CNT_POWER = 10
PF_DRAW_CNT_STATUS = 11
PF_DRAW_CNT_COST0 = 12
PF_DRAW_CNT_COST_GE2 = 13
PF_DRAW_CNT_CANTRIP = 14
PF_DRAW_CNT_RETAIN = 15

PF_DRAW_FRAC_BLOCK = 16
PF_DRAW_FRAC_ATTACK = 17
PF_DRAW_FRAC_POWER = 18
PF_DRAW_FRAC_STATUS = 19
PF_DRAW_FRAC_COST0 = 20
PF_DRAW_FRAC_COST_GE2 = 21
PF_DRAW_FRAC_CANTRIP = 22
PF_DRAW_FRAC_RETAIN = 23

# Block C: Discard pile category counts (24..31) & exact fractions (32..39)
PF_DISC_CNT_BLOCK = 24
PF_DISC_CNT_ATTACK = 25
PF_DISC_CNT_POWER = 26
PF_DISC_CNT_STATUS = 27
PF_DISC_CNT_COST0 = 28
PF_DISC_CNT_COST_GE2 = 29
PF_DISC_CNT_CANTRIP = 30
PF_DISC_CNT_RETAIN = 31

PF_DISC_FRAC_BLOCK = 32
PF_DISC_FRAC_ATTACK = 33
PF_DISC_FRAC_POWER = 34
PF_DISC_FRAC_STATUS = 35
PF_DISC_FRAC_COST0 = 36
PF_DISC_FRAC_COST_GE2 = 37
PF_DISC_FRAC_CANTRIP = 38
PF_DISC_FRAC_RETAIN = 39

# Block D: Exact hypergeometric probabilities & next-hand expectations (40..52)
PF_P_GE1_BLOCK = 40
PF_P_GE1_ATTACK = 41
PF_P_GE1_STATUS = 42
PF_P_GE1_CANTRIP = 43
PF_P_GE1_POWER = 44

PF_E_BLOCK_CARDS = 45
PF_E_ATTACK_CARDS = 46
PF_E_STATUS_CARDS = 47
PF_E_COST0_CARDS = 48
PF_E_COST_GE2_CARDS = 49

PF_E_BLOCK_VAL = 50
PF_E_DAMAGE_VAL = 51
PF_E_POISON_VAL = 52

# Block E: Next-turn carryover context already in obs (53..63)
PF_NEXT_DRAW_K_NORM = 53
PF_NEXT_DRAW_MOD_NORM = 54
PF_NEXT_ENERGY_NORM = 55
PF_EXTRA_ENERGY_NEXT_NORM = 56
PF_BLOCK_KEPT_FLAG = 57
PF_BLOCK_KEPT_AMT = 58
PF_BLOCK_NEXT_TURN_GAIN = 59
PF_RETAIN_HAND_COUNT_NORM = 60
PF_HAND_RETAIN_FULL_FLAG = 61
PF_WELL_LAID_PLANS_NORM = 62
PF_SHUFFLE_RELIC_SYNERGY = 63

# --------------------------------------------------------------------------- static card table columns

_SC_IS_ATK = 0
_SC_IS_POWER = 1
_SC_IS_STATUS_CURSE = 2
_SC_IS_UNPLAYABLE = 3
_SC_GAINS_BLK = 4
_SC_IS_X = 5
_SC_IS_DRAW_CANTRIP = 6
_SC_IS_RETAIN = 7
_SC_BLK_U0 = 8
_SC_BLK_U1 = 9
_SC_DMG_U0 = 10
_SC_DMG_U1 = 11
_SC_PSN_U0 = 12
_SC_PSN_U1 = 13
_N_PF_STATIC_CARD = 14

# Verified regex matching true draw/cantrip cards in v0.114.0 catalog.json (excludes
# "draw pile", "whenever you draw", "when you draw", "cannot draw", "may not draw").
_DRAW_CARD_RE = re.compile(
    r"(?<!whenever you )(?<!when you )(?<!cannot )(?<!may not )"
    r"\bdraw\s+(?:\{[^}]+\}|\[blue\]|\d+|a\b|an\b|that\b|cards?\b|until\b)"
)

# Fallback sets when catalog is None (e.g., synthetic vocab without catalog)
_FALLBACK_DRAW_CARDS: frozenset[str] = frozenset({
    "ACROBATICS", "ADRENALINE", "BACKFLIP", "BATTLE_TRANCE", "BURNING_PACT",
    "CALCULATED_GAMBLE", "COMPILE_DRIVER", "COOLHEADED", "DAGGER_THROW",
    "ESCAPE_PLAN", "EXPERTISE", "FINESSE", "FLASH_OF_STEEL", "FTL",
    "MASTER_OF_STRATEGY", "OFFERING", "OVERCLOCK", "PILLAGE", "POMMEL_STRIKE",
    "PREDATOR", "PREPARED", "REBOOT", "SCRAWL", "SHRUG_IT_OFF", "SKIM",
    "SWEEPING_BEAM", "THINKING_AHEAD",
})
_FALLBACK_STATUS_CURSE: frozenset[str] = frozenset({
    "ASCENDERS_BANE", "BAD_LUCK", "BECKON", "BURN", "CLUMSY", "CURSE_OF_THE_BELL",
    "DAZED", "DEBRIS", "DEBT", "DECAY", "DISINTEGRATION", "DOUBT", "FOLLY",
    "GREED", "GUILTY", "INFECTION", "INJURY", "MIND_ROT", "NORMALITY",
    "POOR_SLEEP", "REGRET", "SADNESS", "SHAME", "SLIMED", "SLOTH", "SOOT",
    "TOXIC", "VOID", "WASTE_AWAY", "WITHER", "WOUND", "WRITHE",
})
_FALLBACK_RETAIN: frozenset[str] = frozenset({
    "ERADICATE", "EQUILIBRIUM", "DIVINE_SHOT", "FADE", "LUMINESCE", "PURITY",
    "REAP", "RECALL", "RESTLESSNESS", "SACRIFICE", "SNAKEBITE",
})
_FALLBACK_X_CARDS: frozenset[str] = frozenset({
    "BRACE", "CASCADE", "DIRGE", "ERADICATE", "HEAVENLY_DRILL", "MALAISE",
    "MULTI_CAST", "REPEAT_SHOT", "SKEWER", "STARDUST", "TEMPEST", "VOLLEY",
    "WHIRLWIND",
})


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _var_base(rec: Mapping[str, Any] | None, key: str) -> float:
    if rec is None:
        return 0.0
    vs = rec.get("vars")
    if isinstance(vs, Mapping) and key in vs:
        entry = vs[key]
        if isinstance(entry, Mapping):
            val = entry.get("base", 0.0)
            return float(val) if isinstance(val, (int, float)) else 0.0
        if isinstance(entry, (int, float)):
            return float(entry)
    return 0.0


def build_pile_forecast_card_table(
    n_card_rows: int,
    vocab: Vocab | None,
    catalog: Catalog | None,
) -> Tensor:
    """Deterministically build ``(n_card_rows, _N_PF_STATIC_CARD)`` float32 static card descriptors."""
    tbl = np.zeros((n_card_rows, _N_PF_STATIC_CARD), dtype=np.float32)
    if vocab is None or "card" not in vocab.categories:
        return torch.from_numpy(tbl)
    entries = vocab["card"].entries
    for cid, raw_name in enumerate(entries):
        if cid < 2 or cid >= n_card_rows:
            continue
        nm = raw_name.upper()
        r0 = catalog.entry("card", cid, 0) if catalog is not None else None
        r1 = catalog.entry("card", cid, 1) if catalog is not None else None
        if r0 is not None:
            ctype = str(r0.get("type") or "")
            kws = {str(k) for k in (r0.get("keywords") or ())}
            vns = set((r0.get("vars") or {}).keys()) if isinstance(r0.get("vars"), Mapping) else set()
            text_clean = str(r0.get("text") or "").lower().replace("draw pile", "")

            is_atk = ctype == "Attack"
            is_power = ctype == "Power"
            is_sc = ctype in ("Status", "Curse")
            is_unplayable = ("Unplayable" in kws) or (ctype == "Quest" and "Unplayable" in kws)
            blk0 = max(0.0, _var_base(r0, "Block"))
            blk1 = max(0.0, _var_base(r1, "Block")) if r1 is not None else blk0
            dmg0 = max(0.0, _var_base(r0, "Damage"))
            dmg1 = max(0.0, _var_base(r1, "Damage")) if r1 is not None else dmg0
            psn0 = max(0.0, _var_base(r0, "PoisonPower"))
            psn1 = max(0.0, _var_base(r1, "PoisonPower")) if r1 is not None else psn0
            gains_blk = (not is_sc) and (bool(r0.get("gains_block", False)) or ("Block" in vns) or blk0 > 0.0)
            is_x = bool(r0.get("costs_x", False)) or bool(r0.get("star_x", False))
            is_draw = (
                (not is_sc)
                and (not is_power)
                and (ctype != "Quest")
                and (bool(_DRAW_CARD_RE.search(text_clean)) or nm in _FALLBACK_DRAW_CARDS)
            )
            is_retain = "Retain" in kws
        else:
            is_sc = nm in _FALLBACK_STATUS_CURSE
            is_unplayable = is_sc and nm not in ("SLIMED", "BECKON", "DEBRIS")
            is_atk = (not is_sc) and (
                nm.startswith("STRIKE_")
                or nm in ("BASH", "NEUTRALIZE", "POMMEL_STRIKE", "DAGGER_THROW", "DASH", "SKEWER", "QUICK_SLASH")
            )
            is_power = (not is_sc) and nm in (
                "FOOTWORK", "AFTERIMAGE", "NOXIOUS_FUMES", "INFLAME", "DEMON_FORM",
                "BARRICADE", "DEFRAGMENT", "ECHO_FORM", "WELL_LAID_PLANS", "MACHINE_LEARNING",
                "TOOLS_OF_THE_TRADE",
            )
            gains_blk = (not is_sc) and (
                nm.startswith("DEFEND_")
                or nm in ("BACKFLIP", "GLACIER", "SHRUG_IT_OFF", "LEG_SWEEP", "DASH", "BLUR", "SURVIVOR", "EQUILIBRIUM")
            )
            is_x = nm in _FALLBACK_X_CARDS
            is_draw = (not is_sc) and (not is_power) and (nm in _FALLBACK_DRAW_CARDS)
            is_retain = nm in _FALLBACK_RETAIN
            blk0 = blk1 = 5.0 if nm.startswith("DEFEND_") else (8.0 if gains_blk else 0.0)
            dmg0 = dmg1 = 6.0 if nm.startswith("STRIKE_") else (8.0 if is_atk else 0.0)
            psn0 = psn1 = 0.0

        tbl[cid, _SC_IS_ATK] = float(is_atk)
        tbl[cid, _SC_IS_POWER] = float(is_power)
        tbl[cid, _SC_IS_STATUS_CURSE] = float(is_sc)
        tbl[cid, _SC_IS_UNPLAYABLE] = float(is_unplayable)
        tbl[cid, _SC_GAINS_BLK] = float(gains_blk)
        tbl[cid, _SC_IS_X] = float(is_x)
        tbl[cid, _SC_IS_DRAW_CANTRIP] = float(is_draw)
        tbl[cid, _SC_IS_RETAIN] = float(is_retain)
        tbl[cid, _SC_BLK_U0] = blk0
        tbl[cid, _SC_BLK_U1] = blk1 if blk1 > 0.0 else blk0
        tbl[cid, _SC_DMG_U0] = dmg0
        tbl[cid, _SC_DMG_U1] = dmg1 if dmg1 > 0.0 else dmg0
        tbl[cid, _SC_PSN_U0] = psn0
        tbl[cid, _SC_PSN_U1] = psn1 if psn1 > 0.0 else psn0
    return torch.from_numpy(tbl)


# --------------------------------------------------------------------------- exact vectorized hypergeometric


def hypergeom_p0(n_total: Tensor, k_match: Tensor, m_draws: Tensor) -> Tensor:
    """Exact vectorized ``P(draw 0 matching cards in m_draws without replacement)``.

    Uses the exact vectorized small-k product ``prod_{j=0}^{m-1} (N - K - j) / (N - j)`` for
    ``m <= 10`` (full float32 machine precision, zero ``lgamma`` cancellation error) and pre-clamped
    float64 ``torch.lgamma`` for ``m > 10``. Strictly NaN/Inf-free for all degenerate inputs
    (``n_total == 0``, ``k_match == 0``, ``m_draws == 0``, ``k_match >= n_total``,
    ``m_draws > n_total``); zero ``.item()``, zero Python loops, ``torch.compile(fullgraph=True)``
    & CUDA-Graph safe.
    """
    n = n_total.clamp_min(0.0)
    k = k_match.clamp_min(0.0).minimum(n)
    m = m_draws.clamp_min(0.0).minimum(n)
    n_minus_k = (n - k).clamp_min(0.0)

    # Exact vectorized product over j = 0..9 (covers all valid STS2 hand draws 0 <= m <= 10 to ~1e-7)
    j = torch.arange(10, device=n.device, dtype=torch.float32)
    active = j < (m.unsqueeze(-1) - 0.5)
    num = (n_minus_k.unsqueeze(-1) - j).clamp_min(0.0)
    den = (n.unsqueeze(-1) - j).clamp_min(1.0)
    factors = torch.where(active, num / den, torch.ones_like(num))
    p0_prod = factors.prod(dim=-1).clamp(0.0, 1.0)

    # Pre-clamped float64 lgamma fallback for any m > 10 caller (all arguments strictly >= 1.0)
    n64 = n.to(torch.float64)
    nmk64 = n_minus_k.to(torch.float64)
    m64 = m.to(torch.float64)
    a = (nmk64 + 1.0).clamp_min(1.0)
    b = (nmk64 - m64 + 1.0).clamp_min(1.0)
    c = (n64 + 1.0).clamp_min(1.0)
    d = (n64 - m64 + 1.0).clamp_min(1.0)
    log_p0 = (torch.lgamma(a) - torch.lgamma(b) - torch.lgamma(c) + torch.lgamma(d)).clamp(-40.0, 0.0)
    p0_lg = torch.exp(log_p0).to(torch.float32).clamp(0.0, 1.0)

    p0_interior = torch.where(m <= 10.5, p0_prod, p0_lg)
    zero_branch = (m <= 0.5) | (k <= 0.5)
    pigeonhole = n_minus_k < (m - 0.5)
    return torch.where(
        zero_branch,
        torch.ones_like(n),
        torch.where(pigeonhole, torch.zeros_like(n), p0_interior),
    )


def hypergeom_p_ge1_reshuffle(
    n_draw: Tensor,
    k_draw_cat: Tensor,
    m_draw: Tensor,
    n_disc: Tensor,
    k_disc_cat: Tensor,
    m_disc: Tensor,
) -> Tensor:
    """Exact ``P(draw >= 1 matching card next turn)`` across Stage-1 draw pile + Stage-2 reshuffled discard."""
    p0_s1 = hypergeom_p0(n_draw, k_draw_cat, m_draw)
    p0_s2 = hypergeom_p0(n_disc, k_disc_cat, m_disc)
    return (1.0 - p0_s1 * p0_s2).clamp(0.0, 1.0)


def _hypergeom_p0_m10(n_total: Tensor, k_match: Tensor, m_draws: Tensor, j10: Tensor) -> Tensor:
    """Fast exact FP32 ``P(draw 0 matching cards in m_draws)`` for ``0 <= m_draws <= 10``.

    Matches :func:`hypergeom_p0` identically on all ``m <= 10`` inputs while skipping the
    ``float64`` ``lgamma`` fallback (which is 1/64th speed on consumer RTX GPUs) and reusing
    a pre-registered ``j10 = arange(10)`` buffer.
    """
    n = n_total.clamp_min(0.0)
    k = k_match.clamp_min(0.0).minimum(n)
    m = m_draws.clamp_min(0.0).minimum(n)
    n_minus_k = (n - k).clamp_min(0.0)

    active = j10 < (m.unsqueeze(-1) - 0.5)
    num = (n_minus_k.unsqueeze(-1) - j10).clamp_min(0.0)
    den = (n.unsqueeze(-1) - j10).clamp_min(1.0)
    p0_prod = torch.where(active, num / den, 1.0).prod(dim=-1).clamp(0.0, 1.0)

    zero_branch = (m <= 0.5) | (k <= 0.5)
    pigeonhole = n_minus_k < (m - 0.5)
    return torch.where(zero_branch, 1.0, torch.where(pigeonhole, 0.0, p0_prod))


def expected_next_draw(
    n_draw: Tensor,
    s_draw: Tensor,
    m_draw: Tensor,
    n_disc: Tensor,
    s_disc: Tensor,
    m_disc: Tensor,
) -> Tensor:
    """Exact ``E[sum drawn next turn]`` across Stage-1 draw pile + Stage-2 reshuffled discard."""
    frac_draw = torch.where(n_draw > 0.5, m_draw / n_draw.clamp_min(1.0), torch.zeros_like(n_draw))
    frac_disc = torch.where(n_disc > 0.5, m_disc / n_disc.clamp_min(1.0), torch.zeros_like(n_disc))
    return frac_draw * s_draw + frac_disc * s_disc


# --------------------------------------------------------------------------- zero-init state


def pile_forecast_v1_init(d_model: int) -> dict[str, Tensor]:
    """Exact zero-init state dict for :class:`PileForecastV1Module` (``0.0`` Step-0 forward parity)."""
    return {
        "seat_in.weight": torch.zeros(d_model, PF_DIM),
        "global_in.weight": torch.zeros(d_model, PF_DIM),
        "global_post.weight": torch.zeros(d_model, PF_DIM),
    }


# --------------------------------------------------------------------------- module


class PileForecastV1Module(nn.Module):
    """Zero-init pure-Python Pile Summary & Next-Hand Forecast module (``model.pile_forecast_v1 = True``).

    Zero ``.item()``, zero host-device syncs, zero Python loops over batch, static tensor shapes,
    strictly causal (never reads ``CardCol.POS`` on draw-pile cards), exact ``0.0`` Step-0 forward parity.
    """

    card_table: Tensor
    _seat_cols: Tensor
    _relic_table: Tensor
    _pw_amt_table: Tensor
    _pw_has_table: Tensor
    _var_ids: Tensor
    _j10: Tensor
    _pge1_cols: Tensor
    _exp_cols: Tensor

    zero_init_param_names: tuple[str, ...] = (
        "seat_in.weight",
        "global_in.weight",
        "global_post.weight",
    )

    def __init__(
        self,
        layout: TokenLayout,
        catalog: Catalog | None,
        d_model: int,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        del init_std
        self.d_model = int(d_model)
        self.n_card_rows = int(layout.regions["card"][1])
        self.n_relic_rows = int(layout.regions["relic"][1])
        self.n_power_rows = int(layout.regions["power"][1])

        v = catalog.vocab if catalog is not None else None
        self.register_buffer(
            "card_table",
            build_pile_forecast_card_table(self.n_card_rows, v, catalog),
            persistent=False,
        )

        # Shared MechSlots (for standalone extract_features calls without pre-built MechShared)
        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer(
            "_seat_cols",
            torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long),
            persistent=False,
        )

        # ---- Vocab IDs looked up cleanly at __init__ (-1 when absent) ----
        # Vars
        self._id_var_dmg = _opt_id(v, "var_name", "Damage")
        self._id_var_blk = _opt_id(v, "var_name", "Block")
        self._id_var_psn = _opt_id(v, "var_name", "PoisonPower")

        # Next-turn carryover / draw / block / retain powers
        # (Note: PALE_BLUE_DOT_POWER immediately applies DRAW_CARDS_NEXT_TURN_POWER on 5th card,
        #  and DEMESNE/FRIENDSHIP/PYRE/WASTE_AWAY ModifyMaxEnergy are already baked into SeatCol.MAX_ENERGY.)
        self._id_pw_draw_next = _opt_id(v, "power", "DRAW_CARDS_NEXT_TURN_POWER")
        self._id_pw_machine_learn = _opt_id(v, "power", "MACHINE_LEARNING_POWER")
        self._id_pw_tools = _opt_id(v, "power", "TOOLS_OF_THE_TRADE_POWER")
        self._id_pw_clarity = _opt_id(v, "power", "CLARITY_POWER")
        self._id_pw_demesne = _opt_id(v, "power", "DEMESNE_POWER")
        self._id_pw_tyranny = _opt_id(v, "power", "TYRANNY_POWER")
        self._id_pw_ennui = _opt_id(v, "power", "ENNUI_POWER")
        self._id_pw_mind_rot = _opt_id(v, "power", "MIND_ROT_POWER")

        self._id_pw_energy_next = _opt_id(v, "power", "ENERGY_NEXT_TURN_POWER")
        self._id_pw_radiance = _opt_id(v, "power", "RADIANCE_POWER")

        self._id_pw_barricade = _opt_id(v, "power", "BARRICADE_POWER")
        self._id_pw_blur = _opt_id(v, "power", "BLUR_POWER")
        self._id_pw_block_next = _opt_id(v, "power", "BLOCK_NEXT_TURN_POWER")
        self._id_pw_clay_next = _opt_id(v, "power", "SELF_FORMING_CLAY_POWER")

        self._id_pw_retain_hand = _opt_id(v, "power", "RETAIN_HAND_POWER")
        self._id_pw_well_laid = _opt_id(v, "power", "WELL_LAID_PLANS_POWER")
        self._id_pw_stratagem = _opt_id(v, "power", "STRATAGEM_POWER")

        # Next-turn carryover / draw / block / retain / shuffle relics
        self._id_r_snecko = _opt_id(v, "relic", "SNECKO_EYE")
        self._id_r_fiddle = _opt_id(v, "relic", "FIDDLE")
        self._id_r_paels_blood = _opt_id(v, "relic", "PAELS_BLOOD")
        self._id_r_ring_drake = _opt_id(v, "relic", "RING_OF_THE_DRAKE")
        self._id_r_pocketwatch = _opt_id(v, "relic", "POCKETWATCH")

        self._id_r_ice_cream = _opt_id(v, "relic", "ICE_CREAM")
        self._id_r_art_of_war = _opt_id(v, "relic", "ART_OF_WAR")
        self._id_r_paels_tears = _opt_id(v, "relic", "PAELS_TEARS")

        self._id_r_sturdy_clamp = _opt_id(v, "relic", "STURDY_CLAMP")
        self._id_r_diamond_diadem = _opt_id(v, "relic", "DIAMOND_DIADEM")

        self._id_r_runic_pyramid = _opt_id(v, "relic", "RUNIC_PYRAMID")
        self._id_r_ringing_tri = _opt_id(v, "relic", "RINGING_TRIANGLE")

        self._id_r_abacus = _opt_id(v, "relic", "THE_ABACUS")
        self._id_r_whittling = _opt_id(v, "relic", "WHITTLING_KNIFE")
        self._id_r_biiig_hug = _opt_id(v, "relic", "BIIIG_HUG")

        # ---- Precomputed non-persistent lookup tables (replaces ~140 per-ID CUDA kernels with 2 gathers) ----
        rel_tbl = torch.zeros((max(self.n_relic_rows, 1), 15), dtype=torch.float32)
        for col, rid in enumerate(
            (
                self._id_r_snecko,
                self._id_r_fiddle,
                self._id_r_paels_blood,
                self._id_r_ring_drake,
                self._id_r_pocketwatch,
                self._id_r_ice_cream,
                self._id_r_art_of_war,
                self._id_r_paels_tears,
                self._id_r_sturdy_clamp,
                self._id_r_diamond_diadem,
                self._id_r_runic_pyramid,
                self._id_r_ringing_tri,
                self._id_r_abacus,
                self._id_r_whittling,
                self._id_r_biiig_hug,
            )
        ):
            if 0 < rid < rel_tbl.shape[0]:
                rel_tbl[rid, col] = 1.0
        self.register_buffer("_relic_table", rel_tbl, persistent=False)

        pw_amt_tbl = torch.zeros((max(self.n_power_rows, 1), 17), dtype=torch.float32)
        pw_has_tbl = torch.zeros((max(self.n_power_rows, 1), 17), dtype=torch.float32)
        for col, (pid, is_amt) in enumerate(
            (
                (self._id_pw_draw_next, True),
                (self._id_pw_machine_learn, True),
                (self._id_pw_tools, True),
                (self._id_pw_clarity, False),
                (self._id_pw_demesne, True),
                (self._id_pw_tyranny, True),
                (self._id_pw_ennui, True),
                (self._id_pw_mind_rot, True),
                (self._id_pw_energy_next, True),
                (self._id_pw_radiance, False),
                (self._id_pw_barricade, False),
                (self._id_pw_blur, False),
                (self._id_pw_block_next, True),
                (self._id_pw_clay_next, True),
                (self._id_pw_retain_hand, False),
                (self._id_pw_well_laid, False),
                (self._id_pw_stratagem, False),
            )
        ):
            if 0 < pid < pw_amt_tbl.shape[0]:
                if is_amt:
                    pw_amt_tbl[pid, col] = 1.0
                else:
                    pw_has_tbl[pid, col] = 1.0
        self.register_buffer("_pw_amt_table", pw_amt_tbl, persistent=False)
        self.register_buffer("_pw_has_table", pw_has_tbl, persistent=False)
        self.register_buffer(
            "_var_ids",
            torch.tensor([self._id_var_blk, self._id_var_dmg, self._id_var_psn], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer("_j10", torch.arange(10, dtype=torch.float32), persistent=False)
        self.register_buffer("_pge1_cols", torch.tensor([1, 2, 4, 7, 3], dtype=torch.long), persistent=False)
        self.register_buffer("_exp_cols", torch.tensor([1, 2, 4, 5, 6, 9, 10, 11], dtype=torch.long), persistent=False)

        # ---- TokenLayout raw slots (NOTE: CardCol.POS is intentionally NEVER read!) ----
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)

        self._s_max_energy = layout.slot(Ent.SEAT, SeatCol.MAX_ENERGY)
        self._s_turn_num = layout.slot(Ent.SEAT, SeatCol.TURN_NUMBER)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_star = layout.slot(Ent.CARD, CardCol.STAR_COST)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)

        self._r_id = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        # ---- Exact zero-init bias-free output residual projections ----
        self.seat_in = nn.Linear(PF_DIM, d_model, bias=False)
        self.global_in = nn.Linear(PF_DIM, d_model, bias=False)
        self.global_post = nn.Linear(PF_DIM, d_model, bias=False)
        self.reset_deterministic()

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        del init_std
        init = pile_forecast_v1_init(self.d_model)
        with torch.no_grad():
            self.seat_in.weight.copy_(init["seat_in.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])

    def extract_features(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        shared: MechShared | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Extract no-grad float32 public pile & next-hand forecast features.

        Returns ``(pf_feat (B, PF_DIM), is_act_seat_combat (M,) bool, b_tok (M,) long)``.
        Strictly ``0.0`` on all non-``Kind.COMBAT`` frames.
        Zero ``.item()``, zero host-device syncs, static shapes (``torch.compile(fullgraph=True)`` &
        CUDA-Graph safe).
        """
        with torch.no_grad():
            if shared is None:
                shared = build_mech_shared(
                    self._mech_slots,
                    self._seat_cols,
                    None,
                    None,
                    types,
                    raw,
                    rel,
                    dest,
                    B,
                    T,
                    need_relic=False,
                    need_class=True,
                    need_tactical=False,
                )
            assert shared.is_card is not None
            assert shared.is_pow is not None and shared.pw_on_p is not None

            dev = shared.dev
            BT = shared.BT
            sink_b = shared.sink_b
            sink_bt = shared.sink_bt
            sink_b_rows = shared.sink_b_rows
            sink_bt_rows = shared.sink_bt_rows
            tok_ok = shared.tok_ok
            b_tok = shared.b_tok
            tok_idx_clamped = shared.tok_idx_clamped
            rel0_tok_ok = shared.rel0_tok_ok
            rel0_tok = shared.rel0_tok
            rel0_b = shared.rel0_b
            is_act_seat = shared.is_act_seat

            # ---- 1. GLOBAL COMBAT-kind mask + acting SEAT max_energy & turn_number ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            g_is_combat_kind = (raw[:, self._g_kind] == int(Kind.COMBAT)) & (raw[:, self._g_in_combat] > 0) & is_glob
            s_max_en = torch.where(is_act_seat, raw[:, self._s_max_energy].float().clamp_min(0.0), 0.0)
            s_turn_num = torch.where(is_act_seat, raw[:, self._s_turn_num].float().clamp_min(0.0), 0.0)
            gs_vals = torch.stack([g_is_combat_kind.float(), s_max_en, s_turn_num], dim=1)  # (M, 3)
            gs_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob | is_act_seat, b_tok, sink_b_rows), gs_vals
            )[:B]
            is_combat_b = gs_b[:, 0] > 0.5
            is_combat_f = is_combat_b.float()
            is_combat_tok = is_combat_b[b_tok]
            is_act_seat_combat = is_act_seat & is_combat_tok

            seat_max_en_b = gs_b[:, 1]
            seat_turn_b = gs_b[:, 2]
            seat_blk_b = shared.seat_b[:, S_BLOCK].clamp_min(0.0)
            seat_en_b = shared.seat_b[:, S_ENERGY].clamp_min(0.0)
            seat_cards_p_b = shared.seat_b[:, S_CARDS_P].clamp_min(0.0)
            seat_atk_p_b = shared.seat_b[:, S_ATK_P].clamp_min(0.0)
            seat_hand_hdr_b = shared.seat_b[:, S_HAND].clamp_min(0.0)

            # ---- 2. Owned relics for next-turn carryover & draw/shuffle triggers (15 cols) ----
            is_rel_own = shared.is_rel_own
            r_rid = torch.where(is_rel_own, raw[:, self._r_id].long(), 0).clamp(0, self.n_relic_rows - 1)
            rel_vals = self._relic_table[r_rid] * is_rel_own.float().unsqueeze(1)  # (M, 15)
            rel_b = torch.zeros((B + sink_b, 15), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_rel_own, b_tok, sink_b_rows), rel_vals
            )[:B]
            has_rel_b = rel_b > 0.5
            has_snecko_b = has_rel_b[:, 0]
            has_fiddle_b = has_rel_b[:, 1]
            has_paels_blood_b = has_rel_b[:, 2]
            has_ring_drake_b = has_rel_b[:, 3]
            has_pocketwatch_b = has_rel_b[:, 4]
            has_ice_cream_b = has_rel_b[:, 5]
            has_art_of_war_b = has_rel_b[:, 6]
            has_paels_tears_b = has_rel_b[:, 7]
            has_sturdy_clamp_b = has_rel_b[:, 8]
            has_diamond_diadem_b = has_rel_b[:, 9]
            has_runic_pyramid_b = has_rel_b[:, 10]
            has_ringing_tri_b = has_rel_b[:, 11]
            has_abacus_b = has_rel_b[:, 12]
            has_whittling_b = has_rel_b[:, 13]
            has_biiig_hug_b = has_rel_b[:, 14]

            # ---- 3. Acting-player powers for next-turn carryover & draw modifiers (17 cols) ----
            pw_on_p = shared.pw_on_p
            pw_pid = torch.where(pw_on_p, raw[:, self._pw_pid].long(), 0).clamp(0, self.n_power_rows - 1)
            pw_amt = raw[:, self._pw_amt].float().clamp_min(0.0)
            pw_f = pw_on_p.float().unsqueeze(1)
            pw_vals = (self._pw_amt_table[pw_pid] * pw_amt.unsqueeze(1) + self._pw_has_table[pw_pid]) * pw_f  # (M, 17)
            pw_b = torch.zeros((B + sink_b, 17), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_p, rel0_b, sink_b_rows), pw_vals
            )[:B]

            # Effective next-turn draw count k (clamped integer in [0, 10]; MindRot can reduce to 0)
            draw_mod_b = (
                pw_b[:, 0]
                + pw_b[:, 1]
                + pw_b[:, 2]
                + (pw_b[:, 3] > 0.5).float()
                + pw_b[:, 4]
                + pw_b[:, 5]
                + pw_b[:, 6]
                - pw_b[:, 7]
                + torch.where(has_snecko_b, 2.0, 0.0)
                + torch.where(has_fiddle_b, 2.0, 0.0)
                + torch.where(has_paels_blood_b, 1.0, 0.0)
                + torch.where(has_ring_drake_b & (seat_turn_b < 2.5), 2.0, 0.0)
                + torch.where(has_pocketwatch_b & (seat_cards_p_b <= 3.5), 3.0, 0.0)
            )
            k_next_b = (5.0 + draw_mod_b).round().clamp(0.0, 10.0)

            # Next-turn energy carryover beyond SeatCol.MAX_ENERGY (which already includes ModifyMaxEnergy hooks)
            extra_en_next_b = (
                pw_b[:, 8]
                + (pw_b[:, 9] > 0.5).float()
                + torch.where(has_ice_cream_b, seat_en_b, 0.0)
                + torch.where(has_art_of_war_b & (seat_atk_p_b < 0.5), 1.0, 0.0)
                + torch.where(has_paels_tears_b & (seat_en_b > 0.5), 2.0, 0.0)
            )
            next_en_b = (seat_max_en_b + extra_en_next_b).clamp_min(0.0)

            # Next-turn block carryover (Sturdy Clamp retains up to 10 Block in STS2)
            keep_full_blk_b = (
                (pw_b[:, 10] > 0.5)
                | (pw_b[:, 11] > 0.5)
                | (has_diamond_diadem_b & (seat_turn_b >= 0.5) & (seat_turn_b <= 1.5))
            )
            blk_kept_flag_b = keep_full_blk_b | has_sturdy_clamp_b
            blk_kept_amt_b = torch.where(
                keep_full_blk_b,
                seat_blk_b,
                torch.where(has_sturdy_clamp_b, seat_blk_b.clamp_max(10.0), 0.0),
            )
            blk_next_gain_b = pw_b[:, 12] + pw_b[:, 13]

            # Hand retain carryover (STS2 Well-Laid Plans is StackType.Single full-hand retain)
            has_well_laid_b = pw_b[:, 15] > 0.5
            hand_retain_full_b = (
                has_runic_pyramid_b
                | (pw_b[:, 14] > 0.5)
                | has_well_laid_b
                | (has_ringing_tri_b & (seat_turn_b >= 0.5) & (seat_turn_b <= 1.5))
            )
            has_stratagem_b = pw_b[:, 16] > 0.5

            # ---- 4. Ent.VAR live shown Damage / Block / Poison on card tokens (BT, 3) ----
            is_var = types == int(Ent.VAR)
            v_vid = raw[:, self._v_vid].long()
            v_shown = raw[:, self._v_shown].float().clamp_min(0.0)
            v_is_ench = ((raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) != 0) & is_var
            v_own_ok = is_var & rel0_tok_ok & (~v_is_ench) & (raw[:, self._v_tgt] < 0)
            v_match = v_own_ok.unsqueeze(1) & (v_vid.unsqueeze(1) == self._var_ids) & (self._var_ids > 0)
            v_vals = torch.where(v_match, v_shown.unsqueeze(1), 0.0)  # (M, 3)
            var_tok = torch.zeros((BT + 1 + sink_bt, 3), device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(v_match.any(dim=1), rel0_tok, sink_bt_rows).unsqueeze(1).expand(-1, 3),
                v_vals,
                reduce="amax",
                include_self=True,
            )[:BT]

            # ---- 5. Order-free multiset pile aggregation across DRAW / DISCARD / HAND / EXHAUST ----
            # STRICT CAUSALITY: CardCol.POS is never accessed; all cards aggregate purely by COUNT.
            c_act = shared.is_card & (raw[:, self._c_seat] == shared.act_seat_of_tok) & is_combat_tok
            c_zone = raw[:, self._c_zone]
            c_is_draw = c_act & (c_zone == int(Zone.DRAW))
            c_is_disc = c_act & (c_zone == int(Zone.DISCARD))
            c_is_hand = c_act & (c_zone == int(Zone.HAND))
            c_is_exh = c_act & (c_zone == int(Zone.EXHAUST))
            c_any_pile = c_is_draw | c_is_disc | c_is_hand | c_is_exh

            cid = torch.where(c_any_pile, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
            cs = self.card_table[cid]  # (M, _N_PF_STATIC_CARD)
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
            c_is_upg = raw[:, self._c_upg] > 0
            c_ecost = raw[:, self._c_ecost].long()
            c_cflags = raw[:, self._c_cflags]
            c_star = raw[:, self._c_star]
            c_kw = raw[:, self._c_kw]

            c_var = var_tok[tok_idx_clamped]  # (M, 3): blk, dmg, psn
            c_blk_static = torch.where(c_is_upg, cs[:, _SC_BLK_U1], cs[:, _SC_BLK_U0])
            c_dmg_static = torch.where(c_is_upg, cs[:, _SC_DMG_U1], cs[:, _SC_DMG_U0])
            c_psn_static = torch.where(c_is_upg, cs[:, _SC_PSN_U1], cs[:, _SC_PSN_U0])
            c_blk_val = torch.where(c_var[:, 0] > 0.0, c_var[:, 0], c_blk_static)
            c_dmg_val = torch.where(c_var[:, 1] > 0.0, c_var[:, 1], c_dmg_static)
            c_psn_val = torch.where(c_var[:, 2] > 0.0, c_var[:, 2], c_psn_static)

            # Exact 8 card categories
            c_is_x = (
                ((c_cflags & (int(CostFlag.COSTS_X) | int(CostFlag.STAR_X))) != 0)
                | (cs[:, _SC_IS_X] > 0.5)
            )
            c_is_status_dead = (
                (cs[:, _SC_IS_STATUS_CURSE] > 0.5)
                | (cs[:, _SC_IS_UNPLAYABLE] > 0.5)
                | ((c_kw & UNPLAYABLE_KEYWORD_BIT) != 0)
                | ((~c_is_x) & (c_ecost < 0) & (c_star < 0))
            )
            c_cat_block = (~c_is_status_dead) & ((cs[:, _SC_GAINS_BLK] > 0.5) | (c_blk_val > 0.0))
            c_cat_attack = (~c_is_status_dead) & (cs[:, _SC_IS_ATK] > 0.5)
            c_cat_power = (~c_is_status_dead) & (cs[:, _SC_IS_POWER] > 0.5)
            c_cat_status = c_is_status_dead
            c_cat_cost0 = (~c_is_status_dead) & (~c_is_x) & (c_ecost == 0)
            c_cat_cost_ge2 = (~c_is_status_dead) & (~c_is_x) & (c_ecost >= 2)
            c_cat_cantrip = (~c_is_status_dead) & (cs[:, _SC_IS_DRAW_CANTRIP] > 0.5)
            c_cat_retain = ((c_kw & RETAIN_KEYWORD_BIT) != 0) | (cs[:, _SC_IS_RETAIN] > 0.5)

            # Per-card 12-vector: [1, 8 categories, blk_val, dmg_val, psn_val] * COUNT
            card_stats = torch.stack(
                [
                    torch.ones_like(c_cnt),          # 0: total count
                    c_cat_block.float(),             # 1: block cards
                    c_cat_attack.float(),            # 2: attack cards
                    c_cat_power.float(),             # 3: power cards
                    c_cat_status.float(),            # 4: status/curse/unplayable dead draws
                    c_cat_cost0.float(),             # 5: 0-cost playable cards
                    c_cat_cost_ge2.float(),          # 6: high-cost >=2 playable cards
                    c_cat_cantrip.float(),           # 7: draw/cantrip cards
                    c_cat_retain.float(),            # 8: retain cards
                    torch.where(c_is_status_dead, 0.0, c_blk_val),  # 9: shown/base block
                    torch.where(c_is_status_dead, 0.0, c_dmg_val),  # 10: shown/base damage
                    torch.where(c_is_status_dead, 0.0, c_psn_val),  # 11: shown/base poison
                ],
                dim=1,
            ) * c_cnt.unsqueeze(1)  # (M, 12)

            # One fused spread-sink index_add for Draw (12), Discard (12), Hand (2: total, retain), Exhaust (1) = 27 cols
            draw_m = c_is_draw.float().unsqueeze(1)
            disc_m = c_is_disc.float().unsqueeze(1)
            hand_m = c_is_hand.float()
            exh_m = c_is_exh.float()
            pile_vals = torch.cat(
                [
                    card_stats * draw_m,                                      # 0..11: Draw pile
                    card_stats * disc_m,                                      # 12..23: Discard pile
                    (hand_m * c_cnt).unsqueeze(1),                            # 24: Hand total count
                    (hand_m * c_cat_retain.float() * c_cnt).unsqueeze(1),     # 25: Hand retain-kw count
                    (exh_m * c_cnt).unsqueeze(1),                             # 26: Exhaust total count
                ],
                dim=1,
            )  # (M, 27)
            pile_b = torch.zeros((B + sink_b, 27), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_any_pile, b_tok, sink_b_rows), pile_vals
            )[:B]

            draw_b = pile_b[:, 0:12]
            disc_b = pile_b[:, 12:24]
            n_draw_b = draw_b[:, 0]
            n_disc_b = disc_b[:, 0]
            n_hand_b = torch.maximum(pile_b[:, 24], seat_hand_hdr_b)
            n_hand_retain_kw_b = pile_b[:, 25]
            n_exh_b = pile_b[:, 26]

            # ---- 6. Reshuffle split, exact hypergeometric & next-hand expectations ----
            reshuffle_imm_b = n_draw_b < (k_next_b - 0.5)
            m_draw_b = torch.minimum(k_next_b, n_draw_b)
            m_disc_b = torch.minimum((k_next_b - m_draw_b).clamp_min(0.0), n_disc_b)
            cycle_turns_b = (n_draw_b / k_next_b.clamp_min(1.0)).clamp(0.0, 10.0)

            # Exact fractions (0.0 when pile empty)
            draw_inv_b = torch.where(n_draw_b > 0.5, 1.0 / n_draw_b.clamp_min(1.0), torch.zeros_like(n_draw_b))
            disc_inv_b = torch.where(n_disc_b > 0.5, 1.0 / n_disc_b.clamp_min(1.0), torch.zeros_like(n_disc_b))
            draw_cat_cnt_b = draw_b[:, 1:9]  # (B, 8)
            disc_cat_cnt_b = disc_b[:, 1:9]  # (B, 8)
            draw_cat_frac_b = (draw_cat_cnt_b * draw_inv_b.unsqueeze(1)).clamp(0.0, 1.0)
            disc_cat_frac_b = (disc_cat_cnt_b * disc_inv_b.unsqueeze(1)).clamp(0.0, 1.0)

            # Exact two-stage reshuffle-aware hypergeometric P(draw >= 1 category next turn) — single batched (B, 5) FP32 call!
            p0_s1 = _hypergeom_p0_m10(
                n_draw_b.unsqueeze(1), torch.index_select(draw_b, 1, self._pge1_cols), m_draw_b.unsqueeze(1), self._j10
            )
            p0_s2 = _hypergeom_p0_m10(
                n_disc_b.unsqueeze(1), torch.index_select(disc_b, 1, self._pge1_cols), m_disc_b.unsqueeze(1), self._j10
            )
            p_ge1_5 = (1.0 - p0_s1 * p0_s2).clamp(0.0, 1.0)  # (B, 5): block, attack, status, cantrip, power

            # Exact linearity-of-expectation next-hand counts & shown outputs — single batched (B, 8) call!
            frac_draw_b = (m_draw_b * draw_inv_b).unsqueeze(1)
            frac_disc_b = (m_disc_b * disc_inv_b).unsqueeze(1)
            e_next_8 = (
                frac_draw_b * torch.index_select(draw_b, 1, self._exp_cols)
                + frac_disc_b * torch.index_select(disc_b, 1, self._exp_cols)
            )  # (B, 8): blk_c, atk_c, sta_c, c0_c, c2_c, blk_v, dmg_v, psn_v
            e_cards_5 = (e_next_8[:, 0:5] / 5.0).clamp(0.0, 2.0)
            e_vals_3 = _symlog(e_next_8[:, 5:8])

            # Effective retained hand count next turn & reshuffle trigger synergy
            retain_hand_cnt_b = torch.where(
                hand_retain_full_b,
                n_hand_b,
                torch.minimum(n_hand_b, n_hand_retain_kw_b),
            )
            shuffle_syn_b = (
                (reshuffle_imm_b & (has_abacus_b | has_whittling_b | has_stratagem_b)).float()
                - (reshuffle_imm_b & has_biiig_hug_b).float()
            )

            # Assemble final 64-dim vector and mask strictly to 0.0 on all non-COMBAT kinds!
            pf_feat = torch.cat(
                [
                    torch.stack(
                        [
                            (n_draw_b / 10.0).clamp(0.0, 5.0),           # 0: PF_DRAW_SIZE_NORM
                            (n_disc_b / 10.0).clamp(0.0, 5.0),           # 1: PF_DISCARD_SIZE_NORM
                            (n_hand_b / 10.0).clamp(0.0, 2.0),           # 2: PF_HAND_SIZE_NORM
                            (n_exh_b / 10.0).clamp(0.0, 5.0),            # 3: PF_EXHAUST_SIZE_NORM
                            reshuffle_imm_b.float(),                     # 4: PF_RESHUFFLE_IMMINENT
                            (m_draw_b / 10.0).clamp(0.0, 1.0),           # 5: PF_K_DRAW_NORM
                            (m_disc_b / 10.0).clamp(0.0, 1.0),           # 6: PF_K_RESHUFFLE_NORM
                            (cycle_turns_b / 5.0).clamp(0.0, 2.0),       # 7: PF_CYCLE_TURNS_REM
                        ],
                        dim=1,
                    ),
                    (draw_cat_cnt_b / 10.0).clamp(0.0, 5.0),             # 8..15: Draw category counts
                    draw_cat_frac_b,                                     # 16..23: Draw category fractions
                    (disc_cat_cnt_b / 10.0).clamp(0.0, 5.0),             # 24..31: Discard category counts
                    disc_cat_frac_b,                                     # 32..39: Discard category fractions
                    p_ge1_5,                                             # 40..44: P(draw>=1) block/atk/status/cantrip/power
                    e_cards_5,                                           # 45..49: E[cards] block/atk/status/cost0/cost>=2
                    e_vals_3,                                            # 50..52: symlog E[block/dmg/poison]
                    torch.stack(
                        [
                            (k_next_b / 10.0).clamp(0.0, 1.0),           # 53: PF_NEXT_DRAW_K_NORM
                            (draw_mod_b / 5.0).clamp(-1.0, 1.0),         # 54: PF_NEXT_DRAW_MOD_NORM
                            (next_en_b / 5.0).clamp(0.0, 3.0),           # 55: PF_NEXT_ENERGY_NORM
                            (extra_en_next_b / 5.0).clamp(-1.0, 2.0),    # 56: PF_EXTRA_ENERGY_NEXT_NORM
                            blk_kept_flag_b.float(),                     # 57: PF_BLOCK_KEPT_FLAG
                            _symlog(blk_kept_amt_b),                     # 58: PF_BLOCK_KEPT_AMT
                            _symlog(blk_next_gain_b),                    # 59: PF_BLOCK_NEXT_TURN_GAIN
                            (retain_hand_cnt_b / 10.0).clamp(0.0, 1.0),  # 60: PF_RETAIN_HAND_COUNT_NORM
                            hand_retain_full_b.float(),                  # 61: PF_HAND_RETAIN_FULL_FLAG
                            has_well_laid_b.float(),                     # 62: PF_WELL_LAID_PLANS_NORM
                            shuffle_syn_b,                               # 63: PF_SHUFFLE_RELIC_SYNERGY
                        ],
                        dim=1,
                    ),
                ],
                dim=1,
            ) * is_combat_f.unsqueeze(1)  # (B, 64)

            return pf_feat, is_act_seat_combat, b_tok

    def project_features(
        self,
        pf_feat: Tensor,
        is_act_seat_combat: Tensor,
        b_tok: Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable projection of pre-extracted PileForecastV1 features into ``out_dtype``."""
        pf_dt = pf_feat.to(out_dtype)
        w_all = torch.cat(
            [
                self.seat_in.weight.to(out_dtype),
                self.global_in.weight.to(out_dtype),
                self.global_post.weight.to(out_dtype),
            ],
            dim=0,
        )
        seat_proj, g_pre_delta, g_post_delta = F.linear(pf_dt, w_all).chunk(3, dim=-1)
        # Spread inactive rows across zero-padded sink rows so backward indexing_backward_kernel
        # never serializes 30k+ BF16 atomics onto seat_proj.grad[0] (100% bit-exact fwd & bwd).
        B = seat_proj.shape[0]
        M = b_tok.shape[0]
        sink = 256 if seat_proj.is_cuda else 1
        sp_ext = F.pad(seat_proj, (0, 0, 0, sink))
        sink_idx = B + (torch.arange(M, device=seat_proj.device, dtype=torch.long) & (sink - 1))
        idx = torch.where(is_act_seat_combat, b_tok, sink_idx)
        ent_delta = sp_ext[idx]
        return ent_delta, g_pre_delta, g_post_delta

    def forward(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        shared: MechShared | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(ent_delta (M, d), g_pre_delta (B, d), g_post_delta (B, d))`` in ``out_dtype``."""
        pf_feat, is_act_seat_combat, b_tok = self.extract_features(
            types, raw, rel, dest, B, T, shared=shared
        )
        return self.project_features(pf_feat, is_act_seat_combat, b_tok, out_dtype)
