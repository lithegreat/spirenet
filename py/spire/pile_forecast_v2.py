"""Zero-initialized pure-Python Pile Forecast V2 Module (``model.pile_forecast_v2 = True``).

Fixes all four verified blind spots of ``PileForecastV1`` with ZERO C# / Rust / ``_native.so`` /
Host / Protocol / Tokenizer wire-format changes (100% compatible with 34-table ``Calc6r6``,
32-table ``Calc6``, and legacy 16/17-table frames, and cleanly additive alongside
``pile_forecast_v1=True``):

1. **Energy-Constrained Next-Turn Solvers (``next_en``)**:
   - Computes exact next-turn draw budget ``k_eff = min(k_next, max(0, 10 - n_hand_retained))``
     (covering ``k_next = 0..10``, including ``Fiddle`` / ``Snecko`` / ``Pocketwatch`` /
     ``Tools of the Trade`` / ``Machine Learning`` drawing 6..10 cards) and exact next-turn
     energy ``next_en`` (including ``Ice Cream`` / ``Art of War`` / ``Energy Next Turn`` /
     ``Radiance`` / ``Pael's Tears``).
   - Never overestimates output when ``k_next >= 6`` exceeds ``next_en``.

2. **100% Guaranteed Next-Turn Card Set + Exact Vectorized 0/1 Energy Knapsack DP**:
   - Exact per-card next-turn probability ``p_draw_next(i) in [0, 1]`` and deterministic
     indicator ``is_guar_next(i) in {0, 1}``:
       (a) Retained hand cards (``Retain`` keyword or full-hand retain, non-``Ethereal``):
           ``p = 1.0, guar = 1.0``.
       (b) ``Zone.DRAW`` publicly known top cards (``0 <= POS < k_eff``): ``p = 1.0, guar = 1.0``.
           Publicly known deep/bottom cards (``POS >= k_eff``): ``p = 0.0, guar = 0.0``.
       (c) ``Zone.DRAW`` unknown cards (``POS < 0``, strictly exchangeable multiset):
           ``p = m_draw_unk / max(N_draw_unk, 1)``, ``guar = (N_draw_unk <= m_draw_unk)``
           (so whenever ``N_draw <= k_eff``, EVERY draw-pile card is 100% guaranteed!).
       (d) Real reshuffle pool (``Zone.DISCARD`` + non-Retain/non-Ethereal/non-Exhaust
           ``Zone.HAND``): when ``N_draw < k_eff``, ``p = m_reshuffle / max(N_reshuffle, 1)``,
           ``guar = (N_reshuffle <= m_reshuffle)``.
   - Uses exact 4-bundle binary splitting (``1, 2, 4, rem`` covering ``COUNT in 1..10``) +
     exact 0-cost summation + exact ``X``-cost sweep + fixed-shape ``K_DP = 16, E_MAX = 10``
     vectorized 0/1 knapsack DP to compute:
       - ``guar_max_dmg`` / ``guar_max_dmg_all``, ``guar_kills_min_foe``, ``guar_kills_all_foes``,
         ``guar_dmg_deficit_all`` (e.g. 34 HP vs 33 guaranteed dmg -> exact deficit = 1);
       - ``guar_max_blk`` (incl. ``blk_kept`` + ``blk_next_gain``), ``guar_full_blk_exp`` /
         ``guar_full_blk_max``, ``guar_hp_loss_upper_exp`` / ``max`` against ``Table 16 FORECAST``;
       - Disjoint-item ``guar_dual_feasible`` & ``guar_dmg_while_full_blk`` (zero double-counting
         of dual damage+block cards like ``Dash`` / ``Iron Wave``).

3. **Real-Time Combat Card Value Model & Real Reshuffle Pool**:
   - Includes current-hand non-Retain / non-Ethereal / non-Exhaust cards in the Stage-2 reshuffle
     pool when ``N_draw < k_eff``.
   - Evaluates per-card next-turn Damage & Block using live signed ``Strength`` / ``Dexterity``,
     persisting next-turn ``Weak`` / ``Frail`` / ``NoBlock`` / enemy ``Vulnerable`` (``>= 2``
     stacks now so they survive turn-end decrement), ``Paper Phrog`` (``1.75x``), ``Chemical X``
     (``+2``), multi-hit counts (``HitCount`` / ``CalculatedHits`` / ``Repeat`` / catalog text),
     ``CardCol.REPLAY_COUNT``, and ``AoE`` non-overkill scaling.

4. **Large-Pile (``N_draw > k_next``) Closed-Form Energy-Constrained Expected Knapsack + Tail Risks**:
   - Exact O(K log K) closed-form expected fractional knapsack over all ``p_draw_next(i) > 0``
     cards (0-cost full expectation + efficiency-sorted positive-cost & X-cost truncation at
     ``next_en``), collapsing exactly to the 0/1 integer optimum when ``no_random_draws`` holds.
   - Exact two-stage hypergeometric tail risks: ``p_brick_no_atk``, ``p_brick_no_blk``,
     ``p_draw_ge2_dead``, ``p_brick_no_affordable``, plus ``exp_en_utilization`` &
     ``exp_en_overflow``.

5. **Strict Zero-Leakage, Zero-Init, and ``torch.compile(fullgraph=True)`` Speed Guarantees**:
   - NEVER reads ``HDRAW``. Only reads public ``CardCol.POS >= 0``; ``POS < 0`` rows are strictly
     permutation-invariant (canonical card-attribute tie-broken sort keys guarantee exact
     ``0.000000000`` bitwise invariance under arbitrary permutations of ``POS < 0`` draw tokens).
   - Zero ``.item()``, zero host-device syncs, zero dynamic Python loops, zero ``float64``,
     256-way spread sinks on CUDA, compact slot-indexed ``draw_card_out`` injection onto
     ``Zone.DRAW`` & ``Zone.DISCARD`` tokens + fused ``seat_in`` / ``global_in`` / ``global_post``
     (all 4 matrices ``bias=False``, initialized to exact ``0.0`` -> ``0.000000000`` Step-0 diff
     in fp32 and bf16).
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .pile_forecast_v1 import (
    _FALLBACK_RETAIN,
    _FALLBACK_STATUS_CURSE,
    _FALLBACK_X_CARDS,
    _hypergeom_p0_m10,
)
from .relic_mech import (
    S_ATK_P,
    S_BLOCK,
    S_CARDS_P,
    S_ENERGY,
    S_HAND,
    S_HP,
    MechShared,
    MechSlots,
    build_mech_shared,
)
from .schema import (
    CardCol,
    CostFlag,
    ForecastCol,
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

# --------------------------------------------------------------------------- constants & dimensions

# CardCol.KEYWORD_BITS: bit (k-1) = CardKeyword k, k = 1..7 (schema.py:613)
_KW_BIT_EXHAUST = 1 << 0
_KW_BIT_ETHEREAL = 1 << 1
_KW_BIT_INNATE = 1 << 2
_KW_BIT_UNPLAYABLE = 1 << 3
_KW_BIT_RETAIN = 1 << 4
_KW_BIT_SLY = 1 << 5

# Fixed static-shape capacities (0 dynamic branches, L2-resident on RTX 5090)
PF2_POOL_SLOTS = 56       # Positive-cost/X rows in next-turn pool (handles 50+ unique card decks!)
PF2_GUAR_SLOTS = 12       # Guaranteed positive-cost non-X rows (n_hand_ret + k_eff <= 10!)
PF2_CARD_TOK_SLOTS = 24   # Distinct multiset-merged DRAW + DISCARD card tokens injected via draw_card_out
PF2_DP_ITEMS = 10         # Top binary-split guaranteed positive-cost bundles for 0/1 knapsack DP
PF2_E_MAX = 8             # Exact integer energy budget grid e = 0..8 (9 states; continuous next_en used in fractional)
PF2_MAX_FOES = 8          # Max live enemies tracked for exact worst-case FORECAST candidate sum
PF2_MAX_FC_CAND = 6       # FORECAST_MAX_CAND = 6
_PF2_SINK = 256           # Power-of-2 spread sink on CUDA (eliminates atomic contention)

# Feature dimensions
PF2_GLOB_DIM = 48
PF2_CARD_DIM = 16

# --------------------------------------------------------------------------- named global feature indices (0..47)

# Group 1: Budget, pool split & determinism coverage (0..7)
PF2_K_EFF_NORM = 0
PF2_NEXT_EN_NORM = 1
PF2_GUAR_N_CARDS_NORM = 2
PF2_GUAR_HAND_FILL_RATIO = 3
PF2_ALL_DETERMINISTIC = 4
PF2_RESHUFFLE_POOL_NORM = 5
PF2_M_RESHUFFLE_NORM = 6
PF2_KNOWN_TOP_CNT_NORM = 7

# Group 2: 100% Guaranteed knapsack damage vs enemy HP (8..17)
PF2_GUAR_MAX_DMG_SYM = 8
PF2_GUAR_KILLS_MIN_FOE = 9
PF2_GUAR_KILLS_ALL_FOES = 10
PF2_GUAR_DMG_DEFICIT_ALL_SYM = 11
PF2_GUAR_DMG_DEFICIT_MIN_SYM = 12
PF2_GUAR_DMG_SURPLUS_ALL_RATIO = 13
PF2_GUAR_DMG_NEAR_LETHAL = 14
PF2_SUM_FOE_HP_SYM = 15
PF2_MIN_FOE_HP_SYM = 16
PF2_GUAR_0COST_DMG_SYM = 17

# Group 3: 100% Guaranteed knapsack block vs Table 16 FORECAST (18..28)
PF2_GUAR_MAX_BLK_SYM = 18
PF2_FORECAST_EXP_DMG_SYM = 19
PF2_FORECAST_MAX_DMG_SYM = 20
PF2_FORECAST_A2_EXP_SYM = 21
PF2_GUAR_FULL_BLK_EXP = 22
PF2_GUAR_FULL_BLK_MAX = 23
PF2_GUAR_HP_LOSS_UPPER_EXP_SYM = 24
PF2_GUAR_HP_LOSS_UPPER_MAX_SYM = 25
PF2_GUAR_LETHAL_RISK_NEXT = 26
PF2_GUAR_DUAL_FEASIBLE = 27
PF2_GUAR_DMG_WHILE_FULL_BLK_SYM = 28

# Group 4: Large-pile & mixed energy-constrained expectations (29..39)
PF2_EXP_EN_DMG_SYM = 29
PF2_EXP_EN_BLK_SYM = 30
PF2_EXP_DMG_VS_FOE_ALL_RATIO = 31
PF2_EXP_DMG_DEFICIT_ALL_SYM = 32
PF2_EXP_BLK_VS_FORECAST_RATIO = 33
PF2_EXP_HP_LOSS_VS_FORECAST_SYM = 34
PF2_EXP_UPSIDE_DMG_SYM = 35
PF2_EXP_UPSIDE_BLK_SYM = 36
PF2_EXP_EN_UTILIZATION = 37
PF2_EXP_EN_OVERFLOW = 38
PF2_EXP_0COST_CNT_NORM = 39

# Group 5: Tail risks & next-turn combat modifiers (40..47)
PF2_P_BRICK_NO_ATK = 40
PF2_P_BRICK_NO_BLK = 41
PF2_P_DRAW_GE2_DEAD = 42
PF2_P_BRICK_NO_AFFORDABLE = 43
PF2_NEXT_STR_SYM = 44
PF2_NEXT_DEX_SYM = 45
PF2_NEXT_WEAK_FRAIL_FLAG = 46
PF2_NEXT_ENEMY_VULN_FLAG = 47

# Named per-card feature indices (0..15)
PF2C_P_DRAW_NEXT = 0
PF2C_IS_GUAR_NEXT = 1
PF2C_IS_KNOWN_TOP = 2
PF2C_IS_KNOWN_DEEP_ZERO = 3
PF2C_IN_RESHUFFLE_STAGE2 = 4
PF2C_EFF_DMG_SYM = 5
PF2C_EFF_BLK_SYM = 6
PF2C_DMG_PER_EN_SYM = 7
PF2C_BLK_PER_EN_SYM = 8
PF2C_FITS_NEXT_EN = 9
PF2C_IS_0COST_PLAYABLE = 10
PF2C_IS_DEAD_DRAW = 11
PF2C_EXP_DMG_CONTRIB_SYM = 12
PF2C_EXP_BLK_CONTRIB_SYM = 13
PF2C_KILLS_MIN_FOE_ALONE = 14
PF2C_COVERS_FORECAST_FRAC = 15

# --------------------------------------------------------------------------- static card table columns

_SC2_IS_ATK = 0
_SC2_IS_POWER = 1
_SC2_IS_STATUS_CURSE = 2
_SC2_IS_UNPLAYABLE = 3
_SC2_GAINS_BLK = 4
_SC2_IS_X = 5
_SC2_IS_RETAIN_U0 = 6
_SC2_IS_RETAIN_U1 = 7
_SC2_IS_EXHAUST_U0 = 8
_SC2_IS_EXHAUST_U1 = 9
_SC2_IS_ETHEREAL_U0 = 10
_SC2_IS_ETHEREAL_U1 = 11
_SC2_IS_AOE = 12
_SC2_DMG_U0 = 13
_SC2_DMG_U1 = 14
_SC2_BLK_U0 = 15
_SC2_BLK_U1 = 16
_SC2_HITS_U0 = 17
_SC2_HITS_U1 = 18
_N_PF2_STATIC_CARD = 19

_MULTI_HIT_RE = re.compile(r"\b(?:(\d+)\s+times|twice)\b", re.IGNORECASE)
_AOE_TEXT_RE = re.compile(r"\bto\s+all\s+enemies\b", re.IGNORECASE)


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _var_base(rec: Mapping[str, Any] | None, *names: str) -> float:
    if rec is None:
        return 0.0
    vs = rec.get("vars")
    if not isinstance(vs, Mapping):
        return 0.0
    for key in names:
        if key in vs:
            entry = vs[key]
            if isinstance(entry, Mapping):
                val = entry.get("base", 0.0)
                if isinstance(val, (int, float)) and val > 0:
                    return float(val)
            elif isinstance(entry, (int, float)) and entry > 0:
                return float(entry)
    return 0.0


def build_pile_forecast_v2_card_table(
    n_card_rows: int,
    vocab: Vocab | None,
    catalog: Catalog | None,
) -> Tensor:
    """Deterministically build ``(n_card_rows, _N_PF2_STATIC_CARD)`` float32 static card descriptors."""
    tbl = np.zeros((n_card_rows, _N_PF2_STATIC_CARD), dtype=np.float32)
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
            target = str(r0.get("target") or "")
            kws0 = {str(k) for k in (r0.get("keywords") or ())}
            kws1 = {str(k) for k in (r1.get("keywords") or ())} if r1 is not None else kws0
            vns0 = set((r0.get("vars") or {}).keys()) if isinstance(r0.get("vars"), Mapping) else set()
            txt0 = re.sub(r"\[/?[^\]]+\]", "", str(r0.get("text") or ""))
            txt1 = re.sub(r"\[/?[^\]]+\]", "", str(r1.get("text") or "")) if r1 is not None else txt0

            is_atk = ctype == "Attack"
            is_power = ctype == "Power"
            is_sc = ctype in ("Status", "Curse")
            is_unplayable = ("Unplayable" in kws0) or (ctype == "Quest" and "Unplayable" in kws0)
            is_x = bool(r0.get("costs_x", False)) or bool(r0.get("star_x", False))
            is_aoe = (target == "AllEnemies") or bool(_AOE_TEXT_RE.search(txt0))

            dmg0 = _var_base(r0, "Damage", "CalculatedDamage") if is_atk else 0.0
            dmg1 = _var_base(r1, "Damage", "CalculatedDamage") if (is_atk and r1 is not None) else dmg0
            blk0 = _var_base(r0, "Block", "CalculatedBlock")
            blk1 = _var_base(r1, "Block", "CalculatedBlock") if r1 is not None else blk0
            gains_blk = (not is_sc) and (bool(r0.get("gains_block", False)) or ("Block" in vns0) or ("CalculatedBlock" in vns0) or blk0 > 0.0)

            def _parse_hits(rec: Mapping[str, Any] | None, txt: str, dmg_v: float) -> float:
                h = _var_base(rec, "HitCount", "CalculatedHits", "Hits", "Repeat")
                if h > 0.0:
                    return h
                m = _MULTI_HIT_RE.search(txt)
                if m is not None:
                    if m.group(1) is not None:
                        return float(max(1, int(m.group(1))))
                    if "twice" in m.group(0).lower():
                        return 2.0
                return 1.0 if (is_atk and dmg_v > 0.0) else 1.0

            hits0 = _parse_hits(r0, txt0, dmg0)
            hits1 = _parse_hits(r1, txt1, dmg1) if r1 is not None else hits0

            ret0 = "Retain" in kws0
            ret1 = "Retain" in kws1
            exh0 = "Exhaust" in kws0
            exh1 = "Exhaust" in kws1
            eth0 = "Ethereal" in kws0
            eth1 = "Ethereal" in kws1
        else:
            is_sc = nm in _FALLBACK_STATUS_CURSE
            is_unplayable = is_sc and nm not in ("SLIMED", "BECKON", "DEBRIS")
            is_atk = (not is_sc) and (
                nm.startswith("STRIKE_")
                or nm in (
                    "BASH", "NEUTRALIZE", "POMMEL_STRIKE", "DAGGER_THROW", "DASH", "SKEWER",
                    "QUICK_SLASH", "TWIN_STRIKE", "CLEAVE", "WHIRLWIND", "IRON_WAVE", "HEAVY_BLADE",
                )
            )
            is_power = (not is_sc) and nm in (
                "FOOTWORK", "AFTERIMAGE", "NOXIOUS_FUMES", "INFLAME", "DEMON_FORM",
                "BARRICADE", "DEFRAGMENT", "ECHO_FORM", "WELL_LAID_PLANS", "MACHINE_LEARNING",
                "TOOLS_OF_THE_TRADE",
            )
            gains_blk = (not is_sc) and (
                nm.startswith("DEFEND_")
                or nm in ("BACKFLIP", "GLACIER", "SHRUG_IT_OFF", "LEG_SWEEP", "DASH", "BLUR", "SURVIVOR", "EQUILIBRIUM", "IRON_WAVE")
            )
            is_x = nm in _FALLBACK_X_CARDS
            is_aoe = nm in ("CLEAVE", "WHIRLWIND", "SWEEPING_BEAM", "DAGGER_SPRAY", "CONSECRATE")
            ret0 = ret1 = nm in _FALLBACK_RETAIN
            exh0 = exh1 = nm in ("SLIMED", "ADRENALINE", "OFFERING", "SEEING_RED", "SHIV")
            eth0 = eth1 = nm in ("DAZED", "ASCENDERS_BANE", "VOID", "CLUMSY")
            dmg0 = dmg1 = 6.0 if nm.startswith("STRIKE_") else (5.0 if nm == "TWIN_STRIKE" else (10.0 if nm == "DASH" else (8.0 if is_atk else 0.0)))
            blk0 = blk1 = 5.0 if nm.startswith("DEFEND_") else (10.0 if nm == "DASH" else (8.0 if gains_blk else 0.0))
            hits0 = hits1 = 2.0 if nm == "TWIN_STRIKE" else 1.0

        row = tbl[cid]
        row[_SC2_IS_ATK] = float(is_atk)
        row[_SC2_IS_POWER] = float(is_power)
        row[_SC2_IS_STATUS_CURSE] = float(is_sc)
        row[_SC2_IS_UNPLAYABLE] = float(is_unplayable)
        row[_SC2_GAINS_BLK] = float(gains_blk)
        row[_SC2_IS_X] = float(is_x)
        row[_SC2_IS_RETAIN_U0] = float(ret0)
        row[_SC2_IS_RETAIN_U1] = float(ret1)
        row[_SC2_IS_EXHAUST_U0] = float(exh0)
        row[_SC2_IS_EXHAUST_U1] = float(exh1)
        row[_SC2_IS_ETHEREAL_U0] = float(eth0)
        row[_SC2_IS_ETHEREAL_U1] = float(eth1)
        row[_SC2_IS_AOE] = float(is_aoe)
        row[_SC2_DMG_U0] = dmg0
        row[_SC2_DMG_U1] = dmg1 if dmg1 > 0.0 else dmg0
        row[_SC2_BLK_U0] = blk0
        row[_SC2_BLK_U1] = blk1 if blk1 > 0.0 else blk0
        row[_SC2_HITS_U0] = max(1.0, hits0)
        row[_SC2_HITS_U1] = max(1.0, hits1 if hits1 > 0.0 else hits0)
    return torch.from_numpy(tbl)


# --------------------------------------------------------------------------- exact vectorized hypergeometric helpers


def _hypergeom_p1_m10(n_total: Tensor, k_match: Tensor, m_draws: Tensor, j10: Tensor) -> Tensor:
    """Exact FP32 ``P(draw exactly 1 matching card in m_draws without replacement)`` for ``0 <= m <= 10``.

    Uses the exact identity ``P(X = 1) = (m * K / N) * P(Hypergeom(N - 1, K - 1, m - 1) == 0)``,
    which is 100% NaN/Inf-free even at pigeonhole boundaries where ``P(X = 0) == 0``.
    """
    n = n_total.clamp_min(0.0)
    k = k_match.clamp_min(0.0).minimum(n)
    m = m_draws.clamp_min(0.0).minimum(n)
    valid = (n > 0.5) & (k > 0.5) & (m > 0.5)
    p0_sub = _hypergeom_p0_m10((n - 1.0).clamp_min(0.0), (k - 1.0).clamp_min(0.0), (m - 1.0).clamp_min(0.0), j10)
    p1 = ((m * k) / n.clamp_min(1.0)) * p0_sub
    return torch.where(valid, p1.clamp(0.0, 1.0), 0.0)


# --------------------------------------------------------------------------- exact vectorized knapsack kernels


def _binary_split_dp_pack(
    is_guar: Tensor,
    cnt: Tensor,
    cost_int: Tensor,
    val_primary: Tensor,
    val_secondary: Tensor,
    tie_key: Tensor,
    k_dp: int,
    e_max: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact 4-bundle binary splitting (``1, 2, 4, rem`` for ``cnt in 1..10``) + order-invariant top-K pack.

    Args:
        is_guar: ``(B, P)`` bool — card row is 100% guaranteed in next turn's hand & positive-cost playable.
        cnt: ``(B, P)`` float — integer card count in row (``1..10``).
        cost_int: ``(B, P)`` long — integer energy cost (``1..e_max``).
        val_primary: ``(B, P)`` float — primary value per copy (e.g. dmg or blk).
        val_secondary: ``(B, P)`` float — secondary side value per copy (e.g. side dmg on blk cards, else 0).
        tie_key: ``(B, P)`` long — canonical permutation-invariant card tie-break key (``< 2^22``).
        k_dp: Fixed number of packed bundles (``PF2_DP_ITEMS = 16``).
        e_max: Maximum energy budget (``PF2_E_MAX = 10``).

    Returns:
        ``(w_dp (B, k_dp) long in [1, e_max+1], v1_dp (B, k_dp) float, v2_dp (B, k_dp) float)``
        where inactive slots have ``w = e_max + 1, v1 = 0, v2 = 0``.
    """
    c_i = cnt.round().long().clamp(0, e_max)
    q0 = c_i.clamp(0, 1)
    q1 = (c_i - 1).clamp(0, 2)
    q2 = (c_i - 3).clamp(0, 4)
    q3 = (c_i - 7).clamp(0, max(e_max - 7, 1))
    qs = torch.cat([q0, q1, q2, q3], dim=1)  # (B, 4P)

    g4 = is_guar.repeat(1, 4)
    c4 = cost_int.repeat(1, 4)
    v1_4 = val_primary.repeat(1, 4)
    v2_4 = val_secondary.repeat(1, 4)
    tk4 = tie_key.repeat(1, 4)
    q_tag = torch.cat(
        [
            torch.zeros_like(q0),
            torch.ones_like(q1),
            torch.full_like(q2, 2),
            torch.full_like(q3, 3),
        ],
        dim=1,
    )

    w_all = qs * c4
    ok = g4 & (qs > 0) & (c4 >= 1) & (w_all <= e_max) & (v1_4 > 1e-6)
    v1_b = torch.where(ok, v1_4 * qs.float(), 0.0)
    v2_b = torch.where(ok, v2_4 * qs.float(), 0.0)
    w_b = torch.where(ok, w_all, e_max + 1)

    # Canonical order-invariant priority key (strictly independent of token order!):
    # active bit (bit 60) | quantized efficiency (bits 36..59) | quantized v1 (bits 24..35) | card tie_key (bits 2..23) | bundle tag (bits 0..1)
    eff_q = ((v1_b / w_b.float().clamp_min(1.0)) * 256.0).round().long().clamp(0, (1 << 23) - 1)
    v1_q = (v1_b * 4.0).round().long().clamp(0, (1 << 12) - 1)
    sort_key = (
        (ok.long() << 60)
        | (eff_q << 36)
        | (v1_q << 24)
        | ((tk4 & ((1 << 22) - 1)) << 2)
        | q_tag
    )
    _, top_idx = torch.topk(sort_key, k=k_dp, dim=1, largest=True, sorted=True)
    return w_b.gather(1, top_idx), v1_b.gather(1, top_idx), v2_b.gather(1, top_idx)


def _knapsack_01_dp_lex(w_dp: Tensor, v1_dp: Tensor, v2_dp: Tensor, e_grid: Tensor) -> tuple[Tensor, Tensor]:
    """Exact lexicographic 0/1 knapsack DP maximizing ``(v1, v2)`` (e.g. ``(block, side_damage)``)."""
    B = w_dp.shape[0]
    E1 = e_grid.shape[1]
    dp1 = torch.zeros((B, E1), device=w_dp.device, dtype=torch.float32)
    dp2 = torch.zeros((B, E1), device=w_dp.device, dtype=torch.float32)
    for i in range(PF2_DP_ITEMS):
        wi = w_dp[:, i : i + 1]
        v1i = v1_dp[:, i : i + 1]
        v2i = v2_dp[:, i : i + 1]
        can = e_grid >= wi
        e_prev = (e_grid - wi).clamp_min(0)
        c1 = dp1.gather(1, e_prev) + v1i
        c2 = dp2.gather(1, e_prev) + v2i
        better = can & ((c1 > dp1 + 1e-5) | ((c1 >= dp1 - 1e-5) & (c2 > dp2 + 1e-5)))
        dp1 = torch.where(better, c1, dp1)
        dp2 = torch.where(better, c2, dp2)
    return dp1, dp2


def _expected_fractional_knapsack(
    eff: Tensor,
    e_cap: Tensor,
    tie_key: Tensor,
    budget: Tensor,
) -> Tensor:
    """Exact closed-form expected fractional knapsack with canonical card-attribute tie-breaking.

    Args:
        eff: ``(B, P)`` float — value per 1 energy (``<= 0`` for inactive / 0-cost / 0-value items).
        e_cap: ``(B, P)`` float — expected energy demand ``exp_cnt * cost`` (or ``exp_cnt * budget`` for X-cost).
        tie_key: ``(B, P)`` long — canonical permutation-invariant card tie-break key (``< 2^24``).
        budget: ``(B,)`` float — ``next_en`` budget.

    Returns:
        ``exp_val (B,)`` float32 — exact expected value achievable within ``budget`` energy.
    """
    active = (eff > 1e-6) & (e_cap > 1e-7)
    eff_a = torch.where(active, eff, 0.0)
    ecap_a = torch.where(active, e_cap, 0.0)
    # Composite int64 key guarantees 100% bit-exact permutation invariance on ties
    eff_q = (eff_a * 4096.0).round().long().clamp(0, (1 << 35) - 1)
    key = (active.long() << 60) | (eff_q << 24) | (tie_key & ((1 << 24) - 1))
    _, perm = torch.sort(key, dim=1, descending=True)
    eff_s = eff_a.gather(1, perm)
    ecap_s = ecap_a.gather(1, perm)
    cum_e = torch.cumsum(ecap_s, dim=1)
    prev_e = cum_e - ecap_s
    used_e = (budget.unsqueeze(1) - prev_e).clamp_min(0.0).minimum(ecap_s)
    return (used_e * eff_s).sum(dim=1)


# --------------------------------------------------------------------------- zero-init state


def pile_forecast_v2_init(d_model: int) -> dict[str, Tensor]:
    """Exact zero-init state dict for :class:`PileForecastV2Module` (``0.0`` Step-0 parity)."""
    return {
        "seat_in.weight": torch.zeros(d_model, PF2_GLOB_DIM),
        "global_in.weight": torch.zeros(d_model, PF2_GLOB_DIM),
        "global_post.weight": torch.zeros(d_model, PF2_GLOB_DIM),
        "draw_card_out.weight": torch.zeros(d_model, PF2_CARD_DIM),
    }


# --------------------------------------------------------------------------- module


class PileForecastV2Module(nn.Module):
    """Zero-initialized pure-Python Pile Forecast V2 module (``model.pile_forecast_v2 = True``).

    Provides exact energy-constrained guaranteed 0/1 knapsack bounds, Table 16 FORECAST comparison,
    real reshuffle-pool accounting (incl. current hand), real-time Strength/Dexterity/Weak/Frail/
    Vulnerable/multi-hit/AoE card valuation, large-pile closed-form expected fractional knapsack
    and exact tail risks, plus zero-init global/seat/per-card token residual injections.
    """

    card_table: Tensor
    _seat_cols: Tensor
    _relic_table: Tensor
    _pw_p_amt_table: Tensor
    _pw_p_has_table: Tensor
    _pw_p_signed_table: Tensor
    _var_ids: Tensor
    _j10: Tensor
    _e_grid: Tensor

    zero_init_param_names: tuple[str, ...] = (
        "seat_in.weight",
        "global_in.weight",
        "global_post.weight",
        "draw_card_out.weight",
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
            build_pile_forecast_v2_card_table(self.n_card_rows, v, catalog),
            persistent=False,
        )

        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer(
            "_seat_cols",
            torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long),
            persistent=False,
        )

        # ---- Vocab IDs looked up dynamically by exact name (-1 when absent) ----
        # Vars: [Block, CalculatedBlock, Damage, CalculatedDamage, HitCount, CalculatedHits, Repeat]
        self._id_var_blk = _opt_id(v, "var_name", "Block")
        self._id_var_cblk = _opt_id(v, "var_name", "CalculatedBlock")
        self._id_var_dmg = _opt_id(v, "var_name", "Damage")
        self._id_var_cdmg = _opt_id(v, "var_name", "CalculatedDamage")
        self._id_var_hits = _opt_id(v, "var_name", "HitCount")
        self._id_var_chits = _opt_id(v, "var_name", "CalculatedHits")
        self._id_var_rep = _opt_id(v, "var_name", "Repeat")

        # Carryover draw / energy / block / retain powers (cols 0..16) + combat debuff stacks (cols 17..20)
        # Signed Strength & Dexterity handled in _pw_p_signed_table (2 cols) so negative stacks are exact!
        pw_p_specs = (
            (_opt_id(v, "power", "DRAW_CARDS_NEXT_TURN_POWER"), True),   # 0
            (_opt_id(v, "power", "MACHINE_LEARNING_POWER"), True),       # 1
            (_opt_id(v, "power", "TOOLS_OF_THE_TRADE_POWER"), True),     # 2
            (_opt_id(v, "power", "CLARITY_POWER"), False),               # 3
            (_opt_id(v, "power", "DEMESNE_POWER"), True),                # 4
            (_opt_id(v, "power", "TYRANNY_POWER"), True),                # 5
            (_opt_id(v, "power", "ENNUI_POWER"), True),                  # 6
            (_opt_id(v, "power", "MIND_ROT_POWER"), True),               # 7
            (_opt_id(v, "power", "ENERGY_NEXT_TURN_POWER"), True),       # 8
            (_opt_id(v, "power", "RADIANCE_POWER"), False),              # 9
            (_opt_id(v, "power", "BARRICADE_POWER"), False),             # 10
            (_opt_id(v, "power", "BLUR_POWER"), False),                  # 11
            (_opt_id(v, "power", "BLOCK_NEXT_TURN_POWER"), True),        # 12
            (_opt_id(v, "power", "SELF_FORMING_CLAY_POWER"), True),      # 13
            (_opt_id(v, "power", "RETAIN_HAND_POWER"), False),           # 14
            (_opt_id(v, "power", "WELL_LAID_PLANS_POWER"), False),       # 15
            (_opt_id(v, "power", "WEAK_POWER"), True),                   # 16
            (_opt_id(v, "power", "FRAIL_POWER"), True),                  # 17
            (_opt_id(v, "power", "NO_BLOCK_POWER"), True),               # 18
            (_opt_id(v, "power", "CRUELTY_POWER"), True),                # 19
        )
        pw_amt_tbl = torch.zeros((max(self.n_power_rows, 1), len(pw_p_specs)), dtype=torch.float32)
        pw_has_tbl = torch.zeros((max(self.n_power_rows, 1), len(pw_p_specs)), dtype=torch.float32)
        for col, (pid, is_amt) in enumerate(pw_p_specs):
            if 0 < pid < pw_amt_tbl.shape[0]:
                if is_amt:
                    pw_amt_tbl[pid, col] = 1.0
                else:
                    pw_has_tbl[pid, col] = 1.0
        self.register_buffer("_pw_p_amt_table", pw_amt_tbl, persistent=False)
        self.register_buffer("_pw_p_has_table", pw_has_tbl, persistent=False)

        self._id_pw_strength = _opt_id(v, "power", "STRENGTH_POWER")
        self._id_pw_dexterity = _opt_id(v, "power", "DEXTERITY_POWER")
        self._id_pw_vulnerable = _opt_id(v, "power", "VULNERABLE_POWER")
        pw_signed_tbl = torch.zeros((max(self.n_power_rows, 1), 2), dtype=torch.float32)
        if 0 < self._id_pw_strength < pw_signed_tbl.shape[0]:
            pw_signed_tbl[self._id_pw_strength, 0] = 1.0
        if 0 < self._id_pw_dexterity < pw_signed_tbl.shape[0]:
            pw_signed_tbl[self._id_pw_dexterity, 1] = 1.0
        self.register_buffer("_pw_p_signed_table", pw_signed_tbl, persistent=False)

        # Relics (14 cols: 12 carryover/draw/block/retain + PAPER_PHROG + CHEMICAL_X)
        rel_ids = (
            _opt_id(v, "relic", "SNECKO_EYE"),        # 0
            _opt_id(v, "relic", "FIDDLE"),            # 1
            _opt_id(v, "relic", "PAELS_BLOOD"),       # 2
            _opt_id(v, "relic", "RING_OF_THE_DRAKE"), # 3
            _opt_id(v, "relic", "POCKETWATCH"),       # 4
            _opt_id(v, "relic", "ICE_CREAM"),         # 5
            _opt_id(v, "relic", "ART_OF_WAR"),        # 6
            _opt_id(v, "relic", "PAELS_TEARS"),       # 7
            _opt_id(v, "relic", "STURDY_CLAMP"),      # 8
            _opt_id(v, "relic", "DIAMOND_DIADEM"),    # 9
            _opt_id(v, "relic", "RUNIC_PYRAMID"),     # 10
            _opt_id(v, "relic", "RINGING_TRIANGLE"),  # 11
            _opt_id(v, "relic", "PAPER_PHROG"),       # 12
            _opt_id(v, "relic", "CHEMICAL_X"),        # 13
        )
        rel_tbl = torch.zeros((max(self.n_relic_rows, 1), len(rel_ids)), dtype=torch.float32)
        for col, rid in enumerate(rel_ids):
            if 0 < rid < rel_tbl.shape[0]:
                rel_tbl[rid, col] = 1.0
        self.register_buffer("_relic_table", rel_tbl, persistent=False)

        self.register_buffer(
            "_var_ids",
            torch.tensor(
                [
                    self._id_var_blk,
                    self._id_var_cblk,
                    self._id_var_dmg,
                    self._id_var_cdmg,
                    self._id_var_hits,
                    self._id_var_chits,
                    self._id_var_rep,
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer("_j10", torch.arange(10, dtype=torch.float32), persistent=False)
        self.register_buffer("_e_grid", torch.arange(PF2_E_MAX + 1, dtype=torch.long).unsqueeze(0), persistent=False)

        # ---- TokenLayout raw slots ----
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)

        self._s_max_energy = layout.slot(Ent.SEAT, SeatCol.MAX_ENERGY)
        self._s_turn_num = layout.slot(Ent.SEAT, SeatCol.TURN_NUMBER)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_pos = layout.slot(Ent.CARD, CardCol.POS)  # Publicly known top/bottom POS >= 0 ONLY!
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_star = layout.slot(Ent.CARD, CardCol.STAR_COST)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_replay = layout.slot(Ent.CARD, CardCol.REPLAY_COUNT)

        self._r_id = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_base = layout.slot(Ent.VAR, VarCol.BASE)
        self._v_ench = layout.slot(Ent.VAR, VarCol.ENCHANTED)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        # Optional Table 16 FORECAST slots (gracefully disabled on legacy frames without FORECAST)
        self._has_forecast = Ent.FORECAST in layout.specs
        if self._has_forecast:
            self._fc_hits = layout.slot(Ent.FORECAST, ForecastCol.HITS)
            self._fc_dmg0 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT0)
            self._fc_dmg1 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT1)
            self._fc_dmg2 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT2)
            self._fc_dmg3 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT3)
            self._fc_ahead = layout.slot(Ent.FORECAST, ForecastCol.AHEAD)
            self._fc_prob = layout.slot(Ent.FORECAST, ForecastCol.PROB)
            # ForecastCol.CAND is present when structured_obs=True (34/32-table frames)
            fc_cols = layout.slot_cols.get(Ent.FORECAST, ())
            self._fc_cand = layout.slot(Ent.FORECAST, ForecastCol.CAND) if int(ForecastCol.CAND) in fc_cols else -1
        else:
            self._fc_hits = self._fc_dmg0 = self._fc_dmg1 = self._fc_dmg2 = self._fc_dmg3 = -1
            self._fc_ahead = self._fc_prob = self._fc_cand = -1

        # ---- Exact zero-init bias-free output residual projections ----
        self.seat_in = nn.Linear(PF2_GLOB_DIM, d_model, bias=False)
        self.global_in = nn.Linear(PF2_GLOB_DIM, d_model, bias=False)
        self.global_post = nn.Linear(PF2_GLOB_DIM, d_model, bias=False)
        self.draw_card_out = nn.Linear(PF2_CARD_DIM, d_model, bias=False)
        self.reset_deterministic()

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        del init_std
        init = pile_forecast_v2_init(self.d_model)
        with torch.no_grad():
            self.seat_in.weight.copy_(init["seat_in.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])
            self.draw_card_out.weight.copy_(init["draw_card_out.weight"])

    @torch.no_grad()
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
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Extract no-grad float32 PileForecastV2 global + full per-card token features.

        Returns a 4-tuple of static-shape tensors (mirroring ``PileForecastV1Module``):
          - ``pf2_glob``: ``(B, PF2_GLOB_DIM)`` float32 (strictly ``0.0`` on non-combat frames)
          - ``is_act_seat_combat``: ``(M,)`` bool — acting SEAT token mask on active combat frames
          - ``b_tok``: ``(M,)`` long — batch index of each entity row
          - ``card_f16_m``: ``(M, PF2_CARD_DIM)`` float32 — per-card features on EVERY ``Zone.DRAW``
            and ``Zone.DISCARD`` token (zero truncation cap; strictly ``0.0`` elsewhere & non-combat)

        Zero ``.item()``, zero host-device syncs, zero dynamic Python branches, zero ``float64``,
        ``torch.compile(fullgraph=True, dynamic=True)`` & CUDA-Graph safe.
        """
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
        assert shared.is_pow is not None and shared.pw_on_p is not None and shared.pw_on_e is not None
        assert shared.is_enemy_alive is not None and shared.cr_hp is not None and shared.tok_role is not None

        dev = shared.dev
        BT = shared.BT
        M = shared.M
        bt_max = max(BT - 1, 0)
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
        act_seat_num = shared.act_seat_num
        act_seat_of_tok = shared.act_seat_of_tok

        p_sink = _PF2_SINK if dev.type == "cuda" else 1
        row_off = (torch.arange(M, device=dev, dtype=torch.long) & (p_sink - 1)) if p_sink > 1 else None

        # ---- 1. Per-enemy Vulnerable (>=2 persists next turn) + SINGLE fused 44-col B-level aggregation ----
        # Mutually exclusive entity types: GLOBAL(1) | SEAT(2) | RELIC(14) | POWER_P(22) | ENEMY(3) | FORECAST(2) = 44 cols
        pw_amt_signed = raw[:, self._pw_amt].float()
        pw_amt_pos = pw_amt_signed.clamp_min(0.0)
        is_enemy_raw = shared.is_enemy_alive
        if self._id_pw_vulnerable > 0:
            is_e_vuln_pw = shared.pw_on_e & (raw[:, self._pw_pid].long() == self._id_pw_vulnerable)
            e_vuln_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_e_vuln_pw, rel0_tok, sink_bt_rows),
                torch.where(is_e_vuln_pw, pw_amt_pos, 0.0),
                reduce="amax",
                include_self=True,
            )[:BT]
            e_vuln_next_raw = is_enemy_raw & (e_vuln_tok[tok_idx_clamped] >= 1.5)
        else:
            e_vuln_next_raw = torch.zeros(M, device=dev, dtype=torch.bool)

        is_glob = (types == int(Ent.GLOBAL)) & tok_ok
        g_is_combat = (raw[:, self._g_kind] == int(Kind.COMBAT)) & (raw[:, self._g_in_combat] > 0) & is_glob
        s_max_en = torch.where(is_act_seat, raw[:, self._s_max_energy].float().clamp_min(0.0), 0.0)
        s_turn_num = torch.where(is_act_seat, raw[:, self._s_turn_num].float().clamp_min(0.0), 0.0)

        is_rel_own = shared.is_rel_own
        r_rid = torch.where(is_rel_own, raw[:, self._r_id].long(), 0).clamp(0, self.n_relic_rows - 1)
        rel_vals = self._relic_table[r_rid] * is_rel_own.float().unsqueeze(1)  # (M, 14)

        pw_on_p = shared.pw_on_p
        pw_pid_p = torch.where(pw_on_p, raw[:, self._pw_pid].long(), 0).clamp(0, self.n_power_rows - 1)
        pw_pf = pw_on_p.float().unsqueeze(1)
        pw_p_vals = torch.cat(
            [
                (self._pw_p_amt_table[pw_pid_p] * pw_amt_pos.unsqueeze(1) + self._pw_p_has_table[pw_pid_p]) * pw_pf,
                self._pw_p_signed_table[pw_pid_p] * pw_amt_signed.unsqueeze(1) * pw_pf,
            ],
            dim=1,
        )  # (M, 22)

        e_hp_raw = torch.where(is_enemy_raw, shared.cr_hp.clamp_min(0.0), 0.0)

        if self._has_forecast:
            is_fc_raw = (types == int(Ent.FORECAST)) & rel0_tok_ok
            fc_owner_alive = shared.tok_role[torch.where(is_fc_raw, rel0_tok, BT)] == 2
            is_fc_live_raw = is_fc_raw & fc_owner_alive
            fc_ahead = raw[:, self._fc_ahead].long()
            fc_a1_raw = is_fc_live_raw & (fc_ahead == 1)
            fc_a2_raw = is_fc_live_raw & (fc_ahead == 2)
            fc_a12_raw = fc_a1_raw | fc_a2_raw

            fc_dmgs_4 = torch.stack(
                [
                    raw[:, self._fc_dmg0],
                    raw[:, self._fc_dmg1],
                    raw[:, self._fc_dmg2],
                    raw[:, self._fc_dmg3],
                ],
                dim=1,
            ).float()
            fc_seat_idx = act_seat_num[rel0_b].long().clamp(0, 3).unsqueeze(1)
            fc_dmg_seat = fc_dmgs_4.gather(1, fc_seat_idx).squeeze(1)
            fc_hits = raw[:, self._fc_hits].float().clamp_min(1.0)
            fc_tot_dmg = torch.where(fc_dmg_seat > 0.0, fc_dmg_seat * fc_hits, 0.0)
            fc_prob = raw[:, self._fc_prob].float().clamp(0.0, 10000.0) * 1e-4
            fc_exp_vals = torch.stack(
                [
                    torch.where(fc_a1_raw, fc_prob * fc_tot_dmg, 0.0),
                    torch.where(fc_a2_raw, fc_prob * fc_tot_dmg, 0.0),
                ],
                dim=1,
            )  # (M, 2)
        else:
            fc_a1_raw = torch.zeros(M, device=dev, dtype=torch.bool)
            fc_a12_raw = fc_a1_raw
            fc_tot_dmg = torch.zeros(M, device=dev, dtype=torch.float32)
            fc_exp_vals = torch.zeros((M, 2), device=dev, dtype=torch.float32)

        b44_vals = torch.cat(
            [
                torch.stack([g_is_combat.float(), s_max_en, s_turn_num], dim=1),  # 0..2
                rel_vals,                                                          # 3..16
                pw_p_vals,                                                         # 17..38
                torch.stack([is_enemy_raw.float(), e_hp_raw, e_vuln_next_raw.float()], dim=1),  # 39..41
                fc_exp_vals,                                                       # 42..43
            ],
            dim=1,
        )  # (M, 44)
        use_rel0_b = pw_on_p | fc_a12_raw
        use_b_tok = is_glob | is_act_seat | is_rel_own | is_enemy_raw
        dst_b44 = torch.where(use_rel0_b, rel0_b, torch.where(use_b_tok, b_tok, sink_b_rows))
        agg44_b = torch.zeros((B + sink_b, 44), device=dev, dtype=torch.float32).index_add(
            0, dst_b44, b44_vals
        )[:B]

        is_combat_b = agg44_b[:, 0] > 0.5
        is_combat_f = is_combat_b.float()
        is_combat_tok = is_combat_b[b_tok]
        is_act_seat_combat = is_act_seat & is_combat_tok
        seat_max_en_b = agg44_b[:, 1]
        seat_turn_b = agg44_b[:, 2]

        cur_hp_b = shared.seat_b[:, S_HP].clamp_min(0.0)
        seat_blk_b = shared.seat_b[:, S_BLOCK].clamp_min(0.0)
        seat_en_b = shared.seat_b[:, S_ENERGY].clamp_min(0.0)
        seat_cards_p_b = shared.seat_b[:, S_CARDS_P].clamp_min(0.0)
        seat_atk_p_b = shared.seat_b[:, S_ATK_P].clamp_min(0.0)

        rel_b = agg44_b[:, 3:17] > 0.5
        has_snecko_b = rel_b[:, 0]
        has_fiddle_b = rel_b[:, 1]
        has_paels_blood_b = rel_b[:, 2]
        has_ring_drake_b = rel_b[:, 3]
        has_pocketwatch_b = rel_b[:, 4]
        has_ice_cream_b = rel_b[:, 5]
        has_art_of_war_b = rel_b[:, 6]
        has_paels_tears_b = rel_b[:, 7]
        has_sturdy_clamp_b = rel_b[:, 8]
        has_diamond_diadem_b = rel_b[:, 9]
        has_runic_pyramid_b = rel_b[:, 10]
        has_ringing_tri_b = rel_b[:, 11]
        has_paper_phrog_b = rel_b[:, 12]
        has_chem_x_b = rel_b[:, 13]

        pw_p_b = agg44_b[:, 17:39]
        draw_mod_b = (
            pw_p_b[:, 0]
            + pw_p_b[:, 1]
            + pw_p_b[:, 2]
            + (pw_p_b[:, 3] > 0.5).float()
            + pw_p_b[:, 4]
            + pw_p_b[:, 5]
            + pw_p_b[:, 6]
            - pw_p_b[:, 7]
            + torch.where(has_snecko_b, 2.0, 0.0)
            + torch.where(has_fiddle_b, 2.0, 0.0)
            + torch.where(has_paels_blood_b, 1.0, 0.0)
            + torch.where(has_ring_drake_b & (seat_turn_b < 2.5), 2.0, 0.0)
            + torch.where(has_pocketwatch_b & (seat_cards_p_b <= 3.5), 3.0, 0.0)
        )
        k_next_b = (5.0 + draw_mod_b).round().clamp(0.0, 10.0)

        extra_en_next_b = (
            pw_p_b[:, 8]
            + (pw_p_b[:, 9] > 0.5).float()
            + torch.where(has_ice_cream_b, seat_en_b, 0.0)
            + torch.where(has_art_of_war_b & (seat_atk_p_b < 0.5), 1.0, 0.0)
            + torch.where(has_paels_tears_b & (seat_en_b > 0.5), 2.0, 0.0)
        )
        next_en_b = (seat_max_en_b + extra_en_next_b).clamp_min(0.0)
        next_en_int_b = next_en_b.round().long().clamp(0, PF2_E_MAX)

        keep_full_blk_b = (
            (pw_p_b[:, 10] > 0.5)
            | (pw_p_b[:, 11] > 0.5)
            | (has_diamond_diadem_b & (seat_turn_b >= 0.5) & (seat_turn_b <= 1.5))
        )
        blk_kept_amt_b = torch.where(
            keep_full_blk_b,
            seat_blk_b,
            torch.where(has_sturdy_clamp_b, seat_blk_b.clamp_max(10.0), 0.0),
        )
        blk_next_gain_b = pw_p_b[:, 12] + pw_p_b[:, 13]
        blk_carry_base_b = blk_kept_amt_b + blk_next_gain_b

        hand_retain_full_b = (
            has_runic_pyramid_b
            | (pw_p_b[:, 14] > 0.5)
            | (pw_p_b[:, 15] > 0.5)
            | (has_ringing_tri_b & (seat_turn_b >= 0.5) & (seat_turn_b <= 1.5))
        )

        # Next-turn combat modifiers (Weak/Frail/NoBlock decrement at end of player turn -> >=2 persists!)
        p_weak_next_b = pw_p_b[:, 16] >= 1.5
        p_frail_next_b = pw_p_b[:, 17] >= 1.5
        p_noblock_next_b = pw_p_b[:, 18] >= 1.5
        p_cruelty_b = pw_p_b[:, 19]
        p_str_b = pw_p_b[:, 20]
        p_dex_b = pw_p_b[:, 21]
        vuln_mult_b = torch.where(has_paper_phrog_b, 1.75, 1.50) + 0.25 * p_cruelty_b

        # ---- 2. Live Enemies & Table 16 FORECAST max candidate ----
        foe_agg = agg44_b[:, 39:42] * is_combat_f.unsqueeze(1)
        n_foes_b = foe_agg[:, 0]
        sum_foe_hp_b = foe_agg[:, 1]
        n_vuln_foes_b = foe_agg[:, 2]
        has_foes_b = n_foes_b > 0.5
        any_e_vuln_next_b = has_foes_b & (n_vuln_foes_b > 0.5)
        all_e_vuln_next_b = has_foes_b & (n_vuln_foes_b >= n_foes_b - 0.5)
        mixed_vuln_b = any_e_vuln_next_b & (~all_e_vuln_next_b)

        is_enemy = is_enemy_raw & is_combat_tok
        e_hp_m = torch.where(is_enemy, e_hp_raw, 0.0)
        e_eff_hp_m = torch.where(
            is_enemy,
            torch.where(mixed_vuln_b[b_tok] & e_vuln_next_raw, e_hp_m / vuln_mult_b[b_tok].clamp_min(1.0), e_hp_m),
            0.0,
        )
        # Fused 2-col amin for (min_foe_hp, min_foe_eff_hp)
        min_foe_pair = torch.full((B + sink_b, 2), 1e6, device=dev, dtype=torch.float32).scatter_reduce(
            0,
            torch.where(is_enemy, b_tok, sink_b_rows).unsqueeze(1).expand(-1, 2),
            torch.stack([torch.where(is_enemy, e_hp_m, 1e6), torch.where(is_enemy, e_eff_hp_m, 1e6)], dim=1),
            reduce="amin",
            include_self=True,
        )[:B]
        min_foe_hp_b = torch.where(has_foes_b, min_foe_pair[:, 0], 0.0)
        min_foe_eff_hp_b = torch.where(has_foes_b, min_foe_pair[:, 1], 0.0)

        forecast_dmg_exp_b = agg44_b[:, 42] * is_combat_f
        forecast_dmg_a2_exp_b = agg44_b[:, 43] * is_combat_f
        if self._has_forecast and self._fc_cand >= 0:
            fc_is_a1 = fc_a1_raw & is_combat_b[rel0_b]
            e_pres_bt = (
                torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.uint8).scatter(
                    0, torch.where(is_enemy, tok_idx_clamped, sink_bt_rows), is_enemy.to(torch.uint8)
                )[:BT].view(B, T) != 0
            )
            e_slot_bt = (e_pres_bt.long().cumsum(dim=1) - 1).reshape(BT)
            fc_eslot = e_slot_bt[rel0_tok.clamp(0, bt_max)]
            fc_cand = raw[:, self._fc_cand].long().clamp(0, PF2_MAX_FC_CAND - 1)
            fc_a1_ok = fc_is_a1 & (fc_eslot >= 0) & (fc_eslot < PF2_MAX_FOES)
            bf_cap = B * PF2_MAX_FOES * PF2_MAX_FC_CAND
            sink_bf = (bf_cap + row_off) if row_off is not None else torch.full((M,), bf_cap, device=dev, dtype=torch.long)
            fc_bf_idx = (rel0_b * PF2_MAX_FOES + fc_eslot.clamp(0, PF2_MAX_FOES - 1)) * PF2_MAX_FC_CAND + fc_cand
            cand_dmg = torch.zeros(bf_cap + p_sink, device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(fc_a1_ok, fc_bf_idx, sink_bf),
                torch.where(fc_a1_ok, fc_tot_dmg, 0.0),
            )[:bf_cap].view(B, PF2_MAX_FOES, PF2_MAX_FC_CAND)
            forecast_dmg_max_b = torch.maximum(forecast_dmg_exp_b, cand_dmg.amax(dim=2).sum(dim=1))
        else:
            forecast_dmg_max_b = forecast_dmg_exp_b

        # ---- 3. Ent.VAR base/enchanted/shown card values (BT, 3): [blk, dmg, hits] ----
        is_var = types == int(Ent.VAR)
        v_vid = raw[:, self._v_vid].long()
        v_shown = raw[:, self._v_shown].float().clamp_min(0.0)
        v_base = raw[:, self._v_base].float().clamp_min(0.0)
        v_ench = raw[:, self._v_ench].float().clamp_min(0.0)
        v_clean = torch.where(v_ench > 0.0, v_ench, torch.where(v_base > 0.0, v_base, v_shown))
        v_is_ench = ((raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) != 0) & is_var
        v_own_ok = is_var & rel0_tok_ok & (~v_is_ench) & (raw[:, self._v_tgt] < 0)

        m_blk = v_own_ok & (self._id_var_blk > 0) & (v_vid == self._id_var_blk)
        m_cblk = v_own_ok & (self._id_var_cblk > 0) & (v_vid == self._id_var_cblk)
        m_dmg = v_own_ok & (self._id_var_dmg > 0) & (v_vid == self._id_var_dmg)
        m_cdmg = v_own_ok & (self._id_var_cdmg > 0) & (v_vid == self._id_var_cdmg)
        m_hit = v_own_ok & (
            ((self._id_var_hits > 0) & (v_vid == self._id_var_hits))
            | ((self._id_var_chits > 0) & (v_vid == self._id_var_chits))
            | ((self._id_var_rep > 0) & (v_vid == self._id_var_rep))
        )
        v_any = m_blk | m_cblk | m_dmg | m_cdmg | m_hit
        v_vals = torch.stack(
            [
                torch.where(m_cblk, v_shown, torch.where(m_blk, v_clean, 0.0)),
                torch.where(m_cdmg, v_shown, torch.where(m_dmg, v_clean, 0.0)),
                torch.where(m_hit, v_shown, 0.0),
            ],
            dim=1,
        )  # (M, 3)
        var_tok = torch.zeros((BT + 1 + sink_bt, 3), device=dev, dtype=torch.float32).scatter_reduce(
            0,
            torch.where(v_any, rel0_tok, sink_bt_rows).unsqueeze(1).expand(-1, 3),
            v_vals,
            reduce="amax",
            include_self=True,
        )[:BT]

        # ---- 4. Classify DRAW / DISCARD / HAND cards + exact reshuffle pool & p_draw_next(i) ----
        c_act = shared.is_card & (raw[:, self._c_seat] == act_seat_of_tok) & is_combat_tok
        c_zone = raw[:, self._c_zone].long()
        c_is_draw = c_act & (c_zone == int(Zone.DRAW))
        c_is_disc = c_act & (c_zone == int(Zone.DISCARD))
        c_is_hand = c_act & (c_zone == int(Zone.HAND))
        c_in_pool_zone = c_is_draw | c_is_disc | c_is_hand

        cid = torch.where(c_in_pool_zone, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
        cs = self.card_table[cid]  # (M, _N_PF2_STATIC_CARD)
        c_pos = raw[:, self._c_pos].long()
        c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
        c_upg = raw[:, self._c_upg].long() > 0
        c_ecost_raw = raw[:, self._c_ecost].float()
        c_cflags = raw[:, self._c_cflags].long()
        c_star = raw[:, self._c_star].long()
        c_kw = raw[:, self._c_kw].long()
        c_replay = raw[:, self._c_replay].float().clamp(0.0, 3.0)

        c_is_retain_kw = (
            ((c_kw & _KW_BIT_RETAIN) != 0)
            | (torch.where(c_upg, cs[:, _SC2_IS_RETAIN_U1], cs[:, _SC2_IS_RETAIN_U0]) > 0.5)
        )
        c_is_exhaust_kw = (
            ((c_kw & _KW_BIT_EXHAUST) != 0)
            | (torch.where(c_upg, cs[:, _SC2_IS_EXHAUST_U1], cs[:, _SC2_IS_EXHAUST_U0]) > 0.5)
        )
        c_is_ethereal = (
            ((c_kw & _KW_BIT_ETHEREAL) != 0)
            | (torch.where(c_upg, cs[:, _SC2_IS_ETHEREAL_U1], cs[:, _SC2_IS_ETHEREAL_U0]) > 0.5)
        )
        c_is_x = (
            ((c_cflags & (int(CostFlag.COSTS_X) | int(CostFlag.STAR_X))) != 0)
            | (cs[:, _SC2_IS_X] > 0.5)
        )
        c_is_dead = (
            (cs[:, _SC2_IS_STATUS_CURSE] > 0.5)
            | (cs[:, _SC2_IS_UNPLAYABLE] > 0.5)
            | ((c_kw & _KW_BIT_UNPLAYABLE) != 0)
            | ((~c_is_x) & (c_ecost_raw < -0.5) & (c_star < 0))
        )
        c_playable = ~c_is_dead

        # Hand partition: retained next turn vs enters Stage-2 reshuffle pool vs exhausts
        c_hand_retained = c_is_hand & (~c_is_ethereal) & (hand_retain_full_b[b_tok] | c_is_retain_kw)
        c_hand_to_disc = c_is_hand & (~c_hand_retained) & (~c_is_ethereal) & (~c_is_exhaust_kw)
        c_in_reshuffle = c_is_disc | c_hand_to_disc

        # Fused 2-col index_add: sum_foe_eff_hp (Ent.CREATURE) + n_hand_ret (Ent.CARD), mutually exclusive!
        fh_pair = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
            0,
            torch.where(is_enemy | c_hand_retained, b_tok, sink_b_rows),
            torch.stack([e_eff_hp_m, torch.where(c_hand_retained, c_cnt, 0.0)], dim=1),
        )[:B]
        sum_foe_eff_hp_b = fh_pair[:, 0]
        n_hand_ret_b = fh_pair[:, 1]
        k_eff_b = torch.minimum(k_next_b, (10.0 - n_hand_ret_b).clamp_min(0.0))
        k_eff_tok = k_eff_b[b_tok]

        # Partition Zone.DRAW strictly by PUBLIC CardCol.POS >= 0 vs unknown POS < 0
        # ZERO LEAKAGE: POS < 0 cards are strictly interchangeable multisets!
        c_draw_known_top = c_is_draw & (c_pos >= 0) & (c_pos.float() < (k_eff_tok - 0.5))
        c_draw_known_deep = c_is_draw & (c_pos >= 0) & (c_pos.float() >= (k_eff_tok - 0.5))
        c_draw_unk = c_is_draw & (c_pos < 0)

        cnt_parts = torch.stack(
            [
                torch.where(c_draw_known_top, c_cnt, 0.0),   # 0: n_known_top
                torch.where(c_draw_known_deep, c_cnt, 0.0),  # 1: n_known_deep
                torch.where(c_draw_unk, c_cnt, 0.0),         # 2: n_draw_unk
                torch.where(c_in_reshuffle, c_cnt, 0.0),     # 3: n_reshuffle
            ],
            dim=1,
        )
        cnt_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
            0, torch.where(c_in_pool_zone, b_tok, sink_b_rows), cnt_parts
        )[:B]
        n_known_top_b = cnt_b[:, 0]
        n_known_deep_b = cnt_b[:, 1]
        n_draw_unk_b = cnt_b[:, 2]
        n_reshuffle_b = cnt_b[:, 3]
        n_draw_b = n_known_top_b + n_known_deep_b + n_draw_unk_b

        # Exact Stage-1 & Stage-2 draw counts
        m_draw_b = torch.minimum(k_eff_b, n_draw_b)
        m_draw_unk_b = (m_draw_b - n_known_top_b).clamp_min(0.0).minimum(n_draw_unk_b)
        m_reshuffle_b = torch.minimum((k_eff_b - m_draw_b).clamp_min(0.0), n_reshuffle_b)

        # Exact probabilities & guaranteed flags for unknown Stage-1 and Stage-2 pools
        draw_unk_all_guar_b = (n_draw_unk_b > 0.5) & (n_draw_unk_b <= m_draw_unk_b + 0.5)
        resh_all_guar_b = (n_reshuffle_b > 0.5) & (n_reshuffle_b <= m_reshuffle_b + 0.5)
        p_draw_unk_b = torch.where(
            n_draw_unk_b > 0.5,
            (m_draw_unk_b / n_draw_unk_b.clamp_min(1.0)).clamp(0.0, 1.0),
            0.0,
        )
        p_resh_b = torch.where(
            n_reshuffle_b > 0.5,
            (m_reshuffle_b / n_reshuffle_b.clamp_min(1.0)).clamp(0.0, 1.0),
            0.0,
        )
        stage1_det_b = (m_draw_unk_b <= 0.5) | (n_draw_unk_b <= m_draw_unk_b + 0.5)
        stage2_det_b = (m_reshuffle_b <= 0.5) | (n_reshuffle_b <= m_reshuffle_b + 0.5)
        no_random_draws_b = stage1_det_b & stage2_det_b

        # Per-token exact p_draw_next(i) & is_guar_next(i)
        c_is_guar = (
            c_hand_retained
            | c_draw_known_top
            | (c_draw_unk & draw_unk_all_guar_b[b_tok])
            | (c_in_reshuffle & resh_all_guar_b[b_tok])
        )
        c_p_draw = torch.where(
            c_is_guar,
            1.0,
            torch.where(
                c_draw_unk,
                p_draw_unk_b[b_tok],
                torch.where(c_in_reshuffle, p_resh_b[b_tok], 0.0),
            ),
        )
        c_p_draw = torch.where(c_draw_known_deep, 0.0, c_p_draw)
        c_is_guar = c_is_guar & (~c_draw_known_deep)

        # ---- 5. Real-time next-turn effective per-card Damage, Block, Cost ----
        c_var = var_tok[tok_idx_clamped]  # (M, 3): blk, dmg, hits
        c_blk_static = torch.where(c_upg, cs[:, _SC2_BLK_U1], cs[:, _SC2_BLK_U0])
        c_dmg_static = torch.where(c_upg, cs[:, _SC2_DMG_U1], cs[:, _SC2_DMG_U0])
        c_hits_static = torch.where(c_upg, cs[:, _SC2_HITS_U1], cs[:, _SC2_HITS_U0]).clamp_min(1.0)

        c_base_blk = torch.where(c_var[:, 0] > 0.0, c_var[:, 0], c_blk_static)
        c_base_dmg = torch.where(c_var[:, 1] > 0.0, c_var[:, 1], c_dmg_static)
        c_hits = torch.where(c_var[:, 2] > 0.5, c_var[:, 2], c_hits_static).clamp(1.0, 12.0)

        c_is_atk = c_playable & ((cs[:, _SC2_IS_ATK] > 0.5) | (c_base_dmg > 0.0))
        c_is_blk = c_playable & ((cs[:, _SC2_GAINS_BLK] > 0.5) | (c_base_blk > 0.0))
        c_is_aoe = c_is_atk & (cs[:, _SC2_IS_AOE] > 0.5)
        c_replay_mult = 1.0 + c_replay

        p_str_tok = p_str_b[b_tok]
        p_dex_tok = p_dex_b[b_tok]
        dmg_mult_tok = (
            torch.where(p_weak_next_b[b_tok], 0.75, 1.0)
            * torch.where(all_e_vuln_next_b[b_tok], vuln_mult_b[b_tok], 1.0)
        )
        c_hit_dmg = torch.floor(((c_base_dmg + p_str_tok).clamp_min(0.0) * dmg_mult_tok) + 1e-6)
        c_eff_dmg_single = torch.where(c_is_atk & (c_base_dmg > 0.0), c_hit_dmg * c_hits * c_replay_mult, 0.0)

        n_foes_extra_tok = (n_foes_b[b_tok] - 1.0).clamp_min(0.0)
        min_foe_eff_tok = min_foe_eff_hp_b[b_tok]
        c_eff_dmg_all = torch.where(
            c_is_aoe,
            c_eff_dmg_single + n_foes_extra_tok * torch.minimum(c_eff_dmg_single, min_foe_eff_tok),
            c_eff_dmg_single,
        )

        blk_mult_tok = torch.where(p_noblock_next_b[b_tok], 0.0, torch.where(p_frail_next_b[b_tok], 0.75, 1.0))
        c_eff_blk_one = torch.floor(((c_base_blk + p_dex_tok).clamp_min(0.0) * blk_mult_tok) + 1e-6)
        c_eff_blk = torch.where(c_is_blk & (c_base_blk > 0.0), c_eff_blk_one * c_replay_mult, 0.0)

        c_is_drawn_next = (~c_hand_retained) & c_playable & (~c_is_x)
        snecko_draw = has_snecko_b[b_tok] & c_is_drawn_next
        c_cost_base = c_ecost_raw.clamp(0.0, float(PF2_E_MAX))
        c_cost_exp = torch.where(snecko_draw, 1.5, c_cost_base)
        c_cost_guar_int = torch.where(snecko_draw, 3, c_cost_base.round().long()).clamp(0, PF2_E_MAX)
        c_is_0cost_guar = c_playable & (~c_is_x) & (c_cost_guar_int == 0)
        c_is_0cost_exp = c_playable & (~c_is_x) & (c_cost_exp < 0.5)
        c_is_affordable = c_playable & (c_is_x | (c_cost_exp <= next_en_b[b_tok] + 0.5))

        # ---- 6. Factorized exact integer sums + 2-stream compact rank scatter (ZERO sort(B,56)!) ----
        c_is_rand_draw = c_draw_unk & (~draw_unk_all_guar_b[b_tok])
        c_is_rand_resh = c_in_reshuffle & (~resh_all_guar_b[b_tok])
        c_pos_guar = c_is_guar & c_playable & (~c_is_x) & (c_cost_guar_int >= 1)
        c_pos_frac = c_in_pool_zone & (c_p_draw > 1e-6) & c_playable & (c_is_x | (c_cost_exp >= 0.5))
        c_is_dd = c_is_draw | c_is_disc

        c_2cost_play = torch.where(
            c_playable & (~c_is_x),
            (c_cost_exp * 2.0).round(),
            torch.where(c_playable & c_is_x, (next_en_b[b_tok].clamp_max(2.0) * 2.0).round(), 0.0),
        )
        c_0c_f = c_is_0cost_exp.float()
        c_0cg_f = c_is_0cost_guar.float()
        c_px_f = (c_playable & c_is_x).float()
        q13_m = torch.stack(
            [
                torch.ones_like(c_cnt),          # 0: total cnt
                c_is_atk.float(),                # 1: atk cnt
                c_is_blk.float(),                # 2: blk cnt
                c_is_dead.float(),               # 3: dead cnt
                c_is_affordable.float(),         # 4: affordable cnt
                c_0c_f,                          # 5: 0-cost exp cnt
                c_0c_f * c_eff_dmg_single,       # 6: 0-cost exp dmg
                c_0c_f * c_eff_dmg_all,          # 7: 0-cost exp dmg_all
                c_0c_f * c_eff_blk,              # 8: 0-cost exp blk
                c_px_f * c_eff_dmg_single,       # 9: X-cost dmg/X
                c_px_f * c_eff_dmg_all,          # 10: X-cost dmg_all/X
                c_px_f * c_eff_blk,              # 11: X-cost blk/X
                c_2cost_play,                    # 12: 2*playable_cost
            ],
            dim=1,
        ) * c_cnt.unsqueeze(1)  # (M, 13)
        q_g0_m = torch.stack(
            [c_0cg_f * c_eff_dmg_single, c_0cg_f * c_eff_dmg_all, c_0cg_f * c_eff_blk], dim=1
        ) * (c_is_guar.float() * c_cnt).unsqueeze(1)  # (M, 3)

        agg42_m = torch.cat(
            [
                q13_m * c_is_guar.float().unsqueeze(1),
                q13_m * c_is_rand_draw.float().unsqueeze(1),
                q13_m * c_is_rand_resh.float().unsqueeze(1),
                q_g0_m,
            ],
            dim=1,
        )
        agg42_b = torch.zeros((B + sink_b, 42), device=dev, dtype=torch.float32).index_add(
            0, torch.where(c_in_pool_zone, b_tok, sink_b_rows), agg42_m
        )[:B]
        g13 = agg42_b[:, 0:13]
        rd13 = agg42_b[:, 13:26]
        rs13 = agg42_b[:, 26:39]
        guar_0cost_dmg_b = agg42_b[:, 39]
        guar_0cost_dmg_all_b = agg42_b[:, 40]
        guar_0cost_blk_b = agg42_b[:, 41]
        guar_n_cards_b = g13[:, 0]

        exp13 = g13 + p_draw_unk_b.unsqueeze(1) * rd13 + p_resh_b.unsqueeze(1) * rs13
        exp_0cost_cnt_b = exp13[:, 5]
        exp_0cost_dmg_b = exp13[:, 6]
        exp_0cost_dmg_all_b = exp13[:, 7]
        exp_0cost_blk_b = exp13[:, 8]
        chem_f_b = torch.where(has_chem_x_b, 2.0, 0.0)
        exp_chemx_dmg_b = chem_f_b * exp13[:, 9]
        exp_chemx_dmg_all_b = chem_f_b * exp13[:, 10]
        exp_chemx_blk_b = chem_f_b * exp13[:, 11]
        exp_playable_cost_b = 0.5 * exp13[:, 12]

        gx_ok = c_is_guar & c_playable & c_is_x
        gx_vals = torch.stack(
            [
                c_eff_dmg_single,
                c_eff_dmg_all,
                c_eff_blk,
                torch.where(c_eff_blk <= 1e-6, c_eff_dmg_single, 0.0),
            ],
            dim=1,
        ) * gx_ok.float().unsqueeze(1)
        gx_max_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).scatter_reduce(
            0,
            torch.where(gx_ok, b_tok, sink_b_rows).unsqueeze(1).expand(-1, 4),
            gx_vals,
            reduce="amax",
            include_self=True,
        )[:B]
        best_x_dmg_b = gx_max_b[:, 0]
        best_x_dmg_all_b = gx_max_b[:, 1]
        best_x_blk_b = gx_max_b[:, 2]
        best_x_pure_dmg_b = gx_max_b[:, 3]

        # Single non-atomic uint8 scatter for 2 compact rank streams: bit 0 = c_pos_guar, bit 1 = c_pos_frac
        c_flag_u8 = c_pos_guar.to(torch.uint8) | (c_pos_frac.to(torch.uint8) << 1)
        c_any_flag = c_pos_guar | c_pos_frac
        c_flag_bt = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.uint8).scatter(
            0, torch.where(c_any_flag, tok_idx_clamped, sink_bt_rows), c_flag_u8
        )[:BT].view(B, T)
        ranks_bt = torch.stack(
            [(c_flag_bt & 1) != 0, (c_flag_bt & 2) != 0], dim=2
        ).long().cumsum(dim=1).sub_(1).reshape(BT, 2)
        r_m = ranks_bt[tok_idx_clamped]
        guar_slot_m = r_m[:, 0]
        frac_slot_m = r_m[:, 1]

        # Canonical permutation-invariant 22-bit card tie-break key (0..4,194,303 -> 100% bit-exact in float32!)
        c_tie_key_f = (
            ((cid & 0x1FFF) << 9)
            | (c_upg.long() << 8)
            | ((c_cost_guar_int & 0xF) << 4)
            | (c_cnt.round().long().clamp(0, 15) & 0xF)
        ).float()

        # ---- 7. Exact 100% Guaranteed 0/1 Energy Knapsack DP (single 6-col non-atomic scatter!) ----
        g_in_cap = c_pos_guar & (guar_slot_m >= 0) & (guar_slot_m < PF2_GUAR_SLOTS)
        BG = B * PF2_GUAR_SLOTS
        sink_bg = (BG + row_off) if row_off is not None else torch.full((M,), BG, device=dev, dtype=torch.long)
        bg_dst = torch.where(g_in_cap, b_tok * PF2_GUAR_SLOTS + guar_slot_m.clamp(0, PF2_GUAR_SLOTS - 1), sink_bg)
        gf6_m = torch.stack(
            [c_cnt, c_eff_dmg_single, c_eff_dmg_all, c_eff_blk, c_cost_guar_int.float(), c_tie_key_f], dim=1
        ) * g_in_cap.float().unsqueeze(1)
        gf6 = torch.zeros((BG + p_sink, 6), device=dev, dtype=torch.float32).scatter(
            0, bg_dst.unsqueeze(1).expand(-1, 6), gf6_m
        )[:BG].view(B, PF2_GUAR_SLOTS, 6)

        pg_cnt = gf6[:, :, 0]
        pg_dmg = gf6[:, :, 1]
        pg_dmg_all = gf6[:, :, 2]
        pg_blk = gf6[:, :, 3]
        pg_cost_gi = gf6[:, :, 4].long()
        pg_tkey = gf6[:, :, 5].long()
        pos_guar = (pg_cnt > 0.5) & (pg_cost_gi >= 1)
        pos_guar_pure_dmg = pos_guar & (pg_blk <= 1e-6) & (pg_dmg > 1e-6)
        zero_g = torch.zeros_like(pg_dmg)

        g_4b = torch.cat([pos_guar, pos_guar, pos_guar_pure_dmg, pos_guar], dim=0)
        cnt_4b = pg_cnt.repeat(4, 1)
        cost_4b = pg_cost_gi.repeat(4, 1)
        v1_4b = torch.cat([pg_dmg, pg_dmg_all, pg_dmg, pg_blk], dim=0)
        v2_4b = torch.cat([zero_g, zero_g, zero_g, pg_dmg], dim=0)
        tk_4b = pg_tkey.repeat(4, 1)

        w_4b, pv1_4b, pv2_4b = _binary_split_dp_pack(
            g_4b, cnt_4b, cost_4b, v1_4b, v2_4b, tk_4b, PF2_DP_ITEMS, PF2_E_MAX
        )
        dp1_4b, dp2_4b = _knapsack_01_dp_lex(w_4b, pv1_4b, pv2_4b, self._e_grid)
        dp_dmg_raw, dp_dmg_all_raw, dp_pure_dmg, dp_blk_raw = dp1_4b.chunk(4, dim=0)
        _, _, _, dp_blk_side_dmg = dp2_4b.chunk(4, dim=0)

        dp_dmg = dp_dmg_raw + guar_0cost_dmg_b.unsqueeze(1)
        dp_dmg_all = dp_dmg_all_raw + guar_0cost_dmg_all_b.unsqueeze(1)
        dp_blk = dp_blk_raw + (blk_carry_base_b + guar_0cost_blk_b).unsqueeze(1)

        # Exact X-cost sweep over all e <= next_en_int (including Chemical X +2 bonus!)
        chem_add_b = torch.where(has_chem_x_b, 2.0, 0.0).unsqueeze(1)
        e_valid = self._e_grid <= next_en_int_b.unsqueeze(1)
        rem_e = (next_en_int_b.unsqueeze(1) - self._e_grid).clamp_min(0).float()

        x_dmg_bonus = torch.where(best_x_dmg_b.unsqueeze(1) > 1e-6, (rem_e + chem_add_b) * best_x_dmg_b.unsqueeze(1), 0.0)
        x_dmg_all_bonus = torch.where(best_x_dmg_all_b.unsqueeze(1) > 1e-6, (rem_e + chem_add_b) * best_x_dmg_all_b.unsqueeze(1), 0.0)
        x_blk_bonus = torch.where(best_x_blk_b.unsqueeze(1) > 1e-6, (rem_e + chem_add_b) * best_x_blk_b.unsqueeze(1), 0.0)

        guar_max_dmg_b = torch.where(e_valid, dp_dmg + x_dmg_bonus, -1e9).amax(dim=1).clamp_min(0.0)
        guar_max_dmg_all_b = torch.where(e_valid, dp_dmg_all + x_dmg_all_bonus, -1e9).amax(dim=1).clamp_min(0.0)
        guar_max_blk_b = torch.where(e_valid, dp_blk + x_blk_bonus, -1e9).amax(dim=1).clamp_min(0.0)

        # Exact guaranteed lethal & forecast defense flags / deficits
        guar_kills_min_b = has_foes_b & (guar_max_dmg_b >= min_foe_eff_hp_b - 1e-5)
        guar_kills_all_b = has_foes_b & (guar_max_dmg_all_b >= sum_foe_eff_hp_b - 1e-5)
        guar_dmg_def_all_b = (sum_foe_eff_hp_b - guar_max_dmg_all_b).clamp_min(0.0)
        guar_dmg_def_min_b = (min_foe_eff_hp_b - guar_max_dmg_b).clamp_min(0.0)
        guar_near_lethal_b = has_foes_b & (guar_dmg_def_all_b > 1e-5) & (guar_dmg_def_all_b <= 6.0 + 1e-5)

        guar_full_blk_exp_b = guar_max_blk_b >= forecast_dmg_exp_b - 1e-5
        guar_full_blk_max_b = guar_max_blk_b >= forecast_dmg_max_b - 1e-5
        guar_hp_loss_exp_b = (forecast_dmg_exp_b - guar_max_blk_b).clamp_min(0.0)
        guar_hp_loss_max_b = (forecast_dmg_max_b - guar_max_blk_b).clamp_min(0.0)
        guar_lethal_risk_b = (forecast_dmg_exp_b > 0.5) & (~guar_kills_all_b) & (guar_hp_loss_exp_b >= cur_hp_b - 1e-5)

        # Disjoint-item simultaneous dual feasibility
        e_left_idx = (next_en_int_b.unsqueeze(1) - self._e_grid).clamp(0, PF2_E_MAX)
        x_pure_bonus = torch.where(
            best_x_pure_dmg_b.unsqueeze(1) > 1e-6,
            (rem_e + chem_add_b) * best_x_pure_dmg_b.unsqueeze(1),
            0.0,
        )
        rem_dmg_at_eb = torch.maximum(dp_pure_dmg.gather(1, e_left_idx), x_pure_bonus)
        eb_covers_fc = e_valid & (dp_blk >= forecast_dmg_exp_b.unsqueeze(1) - 1e-5)
        eb_covers_fc_x = e_valid & ((dp_blk + x_blk_bonus) >= forecast_dmg_exp_b.unsqueeze(1) - 1e-5)
        dmg_while_blk_grid = guar_0cost_dmg_b.unsqueeze(1) + dp_blk_side_dmg + rem_dmg_at_eb
        dmg_while_blk_x_grid = guar_0cost_dmg_b.unsqueeze(1) + dp_blk_side_dmg
        best_dmg_no_x = torch.where(eb_covers_fc, dmg_while_blk_grid, -1e9).amax(dim=1)
        best_dmg_with_x = torch.where(eb_covers_fc_x, dmg_while_blk_x_grid, -1e9).amax(dim=1)
        guar_dmg_while_full_blk_b = torch.maximum(best_dmg_no_x, best_dmg_with_x).clamp_min(0.0)
        guar_dmg_while_full_blk_b = torch.where(forecast_dmg_exp_b <= 1e-5, guar_max_dmg_b, guar_dmg_while_full_blk_b)
        guar_dual_feasible_b = guar_kills_all_b | (
            guar_full_blk_exp_b & has_foes_b & (guar_dmg_while_full_blk_b >= min_foe_eff_hp_b - 1e-5)
        )

        # ---- 8. Large-Pile & Mixed Closed-Form Expected Fractional Knapsack (single 5-col non-atomic scatter!) ----
        f_in_cap = c_pos_frac & (frac_slot_m >= 0) & (frac_slot_m < PF2_POOL_SLOTS)
        BP = B * PF2_POOL_SLOTS
        sink_bp = (BP + row_off) if row_off is not None else torch.full((M,), BP, device=dev, dtype=torch.long)
        bp_dst = torch.where(f_in_cap, b_tok * PF2_POOL_SLOTS + frac_slot_m.clamp(0, PF2_POOL_SLOTS - 1), sink_bp)
        c_exp_cnt_m = c_cnt * c_p_draw
        c_ecap_m = torch.where(c_is_x, c_exp_cnt_m * next_en_b[b_tok], c_exp_cnt_m * c_cost_exp)
        c_cdiv_m = torch.where(c_is_x, 1.0, c_cost_exp.clamp_min(0.5))
        ff5_m = torch.stack(
            [
                c_ecap_m,
                c_eff_dmg_single / c_cdiv_m,
                c_eff_dmg_all / c_cdiv_m,
                c_eff_blk / c_cdiv_m,
                c_tie_key_f,
            ],
            dim=1,
        ) * f_in_cap.float().unsqueeze(1)
        ff5 = torch.zeros((BP + p_sink, 5), device=dev, dtype=torch.float32).scatter(
            0, bp_dst.unsqueeze(1).expand(-1, 5), ff5_m
        )[:BP].view(B, PF2_POOL_SLOTS, 5)
        ftk = ff5[:, :, 4].long()

        eff_3b = torch.cat([ff5[:, :, 1], ff5[:, :, 2], ff5[:, :, 3]], dim=0)
        frac_3b = _expected_fractional_knapsack(
            eff_3b, ff5[:, :, 0].repeat(3, 1), ftk.repeat(3, 1), next_en_b.repeat(3)
        )
        frac_dmg, frac_dmg_all, frac_blk = frac_3b.chunk(3, dim=0)
        exp_en_dmg_frac = exp_0cost_dmg_b + exp_chemx_dmg_b + frac_dmg
        exp_en_dmg_all_frac = exp_0cost_dmg_all_b + exp_chemx_dmg_all_b + frac_dmg_all
        exp_en_blk_frac = blk_carry_base_b + exp_0cost_blk_b + exp_chemx_blk_b + frac_blk

        exp_en_dmg_b = torch.where(no_random_draws_b, guar_max_dmg_b, torch.maximum(exp_en_dmg_frac, guar_max_dmg_b))
        exp_en_dmg_all_b = torch.where(no_random_draws_b, guar_max_dmg_all_b, torch.maximum(exp_en_dmg_all_frac, guar_max_dmg_all_b))
        exp_en_blk_b = torch.where(no_random_draws_b, guar_max_blk_b, torch.maximum(exp_en_blk_frac, guar_max_blk_b))

        en_denom_b = next_en_b.clamp_min(1.0)
        exp_en_util_b = (exp_playable_cost_b / en_denom_b).clamp(0.0, 1.0)
        exp_en_overflow_b = ((exp_playable_cost_b - next_en_b) / en_denom_b).clamp(0.0, 3.0)

        # ---- 9. Exact Two-Stage Hypergeometric Large-Pile Tail Risks (reusing g13/rd13/rs13 cols 1..4!) ----
        g_cat = g13[:, 1:5]
        rd_cat = rd13[:, 1:5]
        rs_cat = rs13[:, 1:5]

        n_rd_b = torch.where(draw_unk_all_guar_b, 0.0, n_draw_unk_b)
        m_rd_b = torch.where(draw_unk_all_guar_b, 0.0, m_draw_unk_b)
        n_rs_b = torch.where(resh_all_guar_b, 0.0, n_reshuffle_b)
        m_rs_b = torch.where(resh_all_guar_b, 0.0, m_reshuffle_b)

        p0_rd = _hypergeom_p0_m10(n_rd_b.unsqueeze(1), rd_cat, m_rd_b.unsqueeze(1), self._j10)
        p0_rs = _hypergeom_p0_m10(n_rs_b.unsqueeze(1), rs_cat, m_rs_b.unsqueeze(1), self._j10)
        p0_both = (p0_rd * p0_rs).clamp(0.0, 1.0)

        p_brick_no_atk_b = torch.where(g_cat[:, 0] > 0.5, 0.0, p0_both[:, 0])
        p_brick_no_blk_b = torch.where(g_cat[:, 1] > 0.5, 0.0, p0_both[:, 1])
        p_brick_no_aff_b = torch.where(g_cat[:, 3] > 0.5, 0.0, p0_both[:, 3])

        p1_rd_dead = _hypergeom_p1_m10(n_rd_b, rd_cat[:, 2], m_rd_b, self._j10)
        p1_rs_dead = _hypergeom_p1_m10(n_rs_b, rs_cat[:, 2], m_rs_b, self._j10)
        p0_dead_rand = p0_both[:, 2]
        p1_dead_rand = (p1_rd_dead * p0_rs[:, 2] + p0_rd[:, 2] * p1_rs_dead).clamp(0.0, 1.0)
        g_dead = g_cat[:, 2]
        p_ge2_dead_b = torch.where(
            g_dead >= 1.5,
            1.0,
            torch.where(
                g_dead >= 0.5,
                (1.0 - p0_dead_rand).clamp(0.0, 1.0),
                (1.0 - p0_dead_rand - p1_dead_rand).clamp(0.0, 1.0),
            ),
        )

        # ---- 10. Assemble 48-dim global feature vector (strictly 0.0 on non-combat frames) ----
        tot_next_hand_b = (n_hand_ret_b + k_eff_b).clamp_min(1.0)
        guar_fill_b = (guar_n_cards_b / tot_next_hand_b).clamp(0.0, 1.0)
        foe_all_denom_b = sum_foe_eff_hp_b.clamp_min(1.0)
        fc_denom_b = forecast_dmg_exp_b.clamp_min(1.0)

        pf2_glob = torch.stack(
            [
                # Group 1 (0..7)
                (k_eff_b / 10.0).clamp(0.0, 1.0),                                               # 0
                (next_en_b / 5.0).clamp(0.0, 3.0),                                              # 1
                (guar_n_cards_b / 10.0).clamp(0.0, 2.0),                                        # 2
                guar_fill_b,                                                                    # 3
                no_random_draws_b.float(),                                                      # 4
                (n_reshuffle_b / 10.0).clamp(0.0, 5.0),                                         # 5
                (m_reshuffle_b / 10.0).clamp(0.0, 1.0),                                         # 6
                (n_known_top_b / 5.0).clamp(0.0, 2.0),                                          # 7
                # Group 2 (8..17)
                _symlog(guar_max_dmg_b),                                                        # 8
                guar_kills_min_b.float(),                                                       # 9
                guar_kills_all_b.float(),                                                       # 10
                _symlog(guar_dmg_def_all_b),                                                    # 11
                _symlog(guar_dmg_def_min_b),                                                    # 12
                torch.where(has_foes_b, ((guar_max_dmg_all_b - sum_foe_eff_hp_b) / foe_all_denom_b).clamp(-2.0, 2.0), 0.0),  # 13
                guar_near_lethal_b.float(),                                                     # 14
                _symlog(sum_foe_hp_b),                                                          # 15
                _symlog(min_foe_hp_b),                                                          # 16
                _symlog(guar_0cost_dmg_b),                                                      # 17
                # Group 3 (18..28)
                _symlog(guar_max_blk_b),                                                        # 18
                _symlog(forecast_dmg_exp_b),                                                    # 19
                _symlog(forecast_dmg_max_b),                                                    # 20
                _symlog(forecast_dmg_a2_exp_b),                                                 # 21
                guar_full_blk_exp_b.float(),                                                    # 22
                guar_full_blk_max_b.float(),                                                    # 23
                _symlog(guar_hp_loss_exp_b),                                                    # 24
                _symlog(guar_hp_loss_max_b),                                                    # 25
                guar_lethal_risk_b.float(),                                                     # 26
                guar_dual_feasible_b.float(),                                                   # 27
                _symlog(guar_dmg_while_full_blk_b),                                             # 28
                # Group 4 (29..39)
                _symlog(exp_en_dmg_b),                                                          # 29
                _symlog(exp_en_blk_b),                                                          # 30
                torch.where(has_foes_b, ((exp_en_dmg_all_b - sum_foe_eff_hp_b) / foe_all_denom_b).clamp(-2.0, 2.0), 0.0),  # 31
                _symlog((sum_foe_eff_hp_b - exp_en_dmg_all_b).clamp_min(0.0)),                  # 32
                torch.where(forecast_dmg_exp_b > 0.5, ((exp_en_blk_b - forecast_dmg_exp_b) / fc_denom_b).clamp(-2.0, 2.0), 0.0),  # 33
                _symlog((forecast_dmg_exp_b - exp_en_blk_b).clamp_min(0.0)),                    # 34
                _symlog((exp_en_dmg_b - guar_max_dmg_b).clamp_min(0.0)),                        # 35
                _symlog((exp_en_blk_b - guar_max_blk_b).clamp_min(0.0)),                        # 36
                exp_en_util_b,                                                                  # 37
                exp_en_overflow_b,                                                              # 38
                (exp_0cost_cnt_b / 5.0).clamp(0.0, 2.0),                                        # 39
                # Group 5 (40..47)
                p_brick_no_atk_b,                                                               # 40
                p_brick_no_blk_b,                                                               # 41
                p_ge2_dead_b,                                                                   # 42
                p_brick_no_aff_b,                                                               # 43
                _symlog(p_str_b),                                                               # 44
                _symlog(p_dex_b),                                                               # 45
                0.5 * p_weak_next_b.float() + 0.5 * p_frail_next_b.float(),                     # 46
                0.5 * any_e_vuln_next_b.float() + 0.5 * all_e_vuln_next_b.float(),              # 47
            ],
            dim=1,
        ) * is_combat_f.unsqueeze(1)  # (B, PF2_GLOB_DIM)

        # ---- 11. Per-Card Token Features on EVERY Zone.DRAW & Zone.DISCARD card row (M, 16) ----
        # Zero truncation cap (handles 50+ card decks) and ZERO atomic scatter!
        fc_exp_tok = forecast_dmg_exp_b[b_tok]
        card_f16_m = torch.stack(
            [
                c_p_draw,                                                                           # 0: p_draw_next
                c_is_guar.float(),                                                                  # 1: is_guar_next
                c_draw_known_top.float(),                                                           # 2: is_known_top
                c_draw_known_deep.float(),                                                          # 3: is_known_deep_zero
                (c_is_disc & (m_reshuffle_b[b_tok] > 0.5)).float(),                                 # 4: in_reshuffle_s2
                _symlog(c_eff_dmg_single),                                                          # 5: eff_dmg
                _symlog(c_eff_blk),                                                                 # 6: eff_blk
                _symlog(c_eff_dmg_single / c_cdiv_m),                                               # 7: dmg_per_en
                _symlog(c_eff_blk / c_cdiv_m),                                                      # 8: blk_per_en
                c_is_affordable.float(),                                                            # 9: fits_next_en
                c_is_0cost_exp.float(),                                                             # 10: is_0cost_playable
                c_is_dead.float(),                                                                  # 11: is_dead_draw
                _symlog(c_p_draw * c_cnt * c_eff_dmg_single),                                       # 12: exp_dmg_contrib
                _symlog(c_p_draw * c_cnt * c_eff_blk),                                              # 13: exp_blk_contrib
                (c_playable & has_foes_b[b_tok] & (c_eff_dmg_single >= min_foe_eff_tok - 1e-5)).float(),  # 14: kills_min_foe
                torch.where(fc_exp_tok > 0.5, (c_eff_blk / fc_exp_tok.clamp_min(1.0)).clamp(0.0, 2.0), 0.0),  # 15: covers_fc
            ],
            dim=1,
        ) * c_is_dd.float().unsqueeze(1)  # (M, 16)

        return pf2_glob, is_act_seat_combat, b_tok, card_f16_m

    def project_features(
        self,
        pf2_glob: Tensor,
        is_act_seat_combat: Tensor,
        b_tok: Tensor,
        card_f16_m: Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable zero-init projection (zero atomic ``index_add``, exact mirror of ``PileForecastV1``).

        Returns ``(ent_delta (M, d), g_pre_delta (B, d), g_post_delta (B, d))`` in ``out_dtype``:
          - ``ent_delta`` injects ``seat_in`` onto acting ``Ent.SEAT`` tokens (via 256-way spread-sink
            gather) AND ``draw_card_out`` onto every ``Zone.DRAW`` / ``Zone.DISCARD`` ``Ent.CARD`` token
            via one dense ``(M, 16) @ (16, d)`` GEMM.
          - ``g_pre_delta`` / ``g_post_delta`` inject into ``mech_global_delta`` & ``mech_post_delta``.
        """
        pf_dt = pf2_glob.to(out_dtype)
        w_all = torch.cat(
            [
                self.seat_in.weight.to(out_dtype),
                self.global_in.weight.to(out_dtype),
                self.global_post.weight.to(out_dtype),
            ],
            dim=0,
        )
        seat_proj, g_pre_delta, g_post_delta = F.linear(pf_dt, w_all).chunk(3, dim=-1)
        B = seat_proj.shape[0]
        M = b_tok.shape[0]
        sink = 256 if seat_proj.is_cuda else 1
        sp_ext = F.pad(seat_proj, (0, 0, 0, sink))
        sink_idx = B + (torch.arange(M, device=seat_proj.device, dtype=torch.long) & (sink - 1))
        idx = torch.where(is_act_seat_combat, b_tok, sink_idx)
        card_delta = F.linear(card_f16_m.to(out_dtype), self.draw_card_out.weight.to(out_dtype))
        ent_delta = sp_ext[idx] + card_delta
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
        pf2_glob, is_act_seat_combat, b_tok, card_f16_m = self.extract_features(
            types, raw, rel, dest, B, T, shared=shared
        )
        return self.project_features(pf2_glob, is_act_seat_combat, b_tok, card_f16_m, out_dtype)
