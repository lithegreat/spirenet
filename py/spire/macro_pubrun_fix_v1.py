"""Zero-initialized pure-Python residual fix inside ``MacroObsV1Module`` (``I-09`` + ``I-14``).

Attaches as ``MacroObsV1Module.pubrun_fix_v1`` (``model.macro_obs_v1.pubrun_fix_v1``) when
``ModelConfig.macro_pubrun_fix_v1 = True``, leaving every previously-trained input column of
``MacroObsV1Module`` and ``TacticalMech`` bit-for-bit untouched at Step-0 while injecting:

  1. **True ``Ent.PUB_RUN`` weak-pool & normal-combat state per MAP Monster node**
     (fixing ``I-09``: ``macro_obs_v1.py:1155`` checked ``Ent.PUB_RUN in layout.specs`` which
     was always ``False``; we check ``Ent.PUB_RUN in layout.slot_cols``).
  2. **True STS2 v0.114.0 A6+ removal price** (``100 + 50 * removals_used`` for ``ascension >= 6``,
     ``75 + 25 * removals_used`` for ``ascension < 6``, preferring live ``PUB_RUN.NEXT_REMOVAL_PRICE``
     and live stocked shop ``CARD_REMOVAL`` option price to capture ``MEMBERSHIP_CARD`` / ``THE_COURIER``
     discounts) + exact ``can_afford_removal`` / ``gold_after_removal`` / ``false_afford_trap``
     (``75 <= gold < true_rem_price``) across ``Ent.GLOBAL``, ``Ent.MAP_NODE`` (Shop nodes), and
     ``Ent.OPTION`` (``SHOP_ENTRY``, also compensating ``tactical_mech.py:1094`` hardcoded ``75.0``
     with zero Step-0 drift).
  3. **Explicit ``G.ACT_ID`` Act-variant encoding** (``OVERGROWTH`` vs ``UNDERDOCKS`` vs ``HIVE``
     vs ``GLORY`` via dynamic vocab lookups, zero hardcoded vocab IDs; fixing ``I-14``).
  4. **In-combat ``Ent.AHEAD`` true map-lookahead distances** (replacing the stale ``8.0 / 4.0``
     combat fallback in ``macro_obs_v1.py:1548-1553`` identically on both full and
     ``extract_features_combat_only`` paths; fixing ``I-14``).

All 4 output projections are bias-free and initialized to exact ``0.0`` -> guaranteed
``0.000000000`` Step-0 forward parity in both ``fp32`` and ``bf16`` autocast, immediate 1.0x
Step-1 gradients, ZERO ``.item()``, ZERO host syncs, ZERO dynamic branching, and 0 graph breaks
under ``torch.compile(fullgraph=True, dynamic=True)`` and ``CompiledSpireNet``.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .relic_mech import MechShared, S_GOLD
from .schema import G, PubRunCol
from .tokenize import Ent, TokenLayout
from .vocab import Vocab

PF_MAP_NODE_DIM = 14
PF_OPTION_DIM = 8
PF_GLOBAL_DIM = 32

# Named indices for inspection & proofs (Ent.MAP_NODE, 14 dims)
PF_MN_MO_IN_WEAK = 0
PF_MN_MO_WEAK_REM_FRAC = 1
PF_MN_MO_LAST_WEAK = 2
PF_MN_MO_STRONG_POOL = 3
PF_MN_MO_NORM_VIS = 4
PF_MN_RC_MO_IN_WEAK = 5
PF_MN_SH_GOLD_OVER_REM = 6
PF_MN_SH_CAN_AFFORD_REM = 7
PF_MN_SH_GOLD_AFTER_REM = 8
PF_MN_SH_AFFORD_REM_PLUS150 = 9
PF_MN_SH_REM_DELTA_75 = 10
PF_MN_SH_FALSE_AFFORD_TRAP = 11
PF_MN_EL_UNDERDOCKS = 12
PF_MN_MO_UNDERDOCKS = 13

# Named indices for inspection & proofs (Ent.OPTION SHOP_ENTRY, 8 dims)
PF_OPT_AFF_PLUS_TRUE_REM = 0
PF_OPT_AFF_DELTA_VS_75 = 1
PF_OPT_GOLD_AFTER_ITEM_AND_REM = 2
PF_OPT_REM_DELTA_75 = 3
PF_OPT_REM_SCALE = 4
PF_OPT_IS_REM_AFFORD = 5
PF_OPT_IS_REM_GOLD_AFTER = 6
PF_OPT_REM_USED = 7

# Named indices for inspection & proofs (Ent.GLOBAL, 32 dims)
PF_G_ACT_OVERGROWTH = 0
PF_G_ACT_UNDERDOCKS = 1
PF_G_ACT_HIVE = 2
PF_G_ACT_GLORY = 3
PF_G_UNDERDOCKS_X_WEAK = 4
PF_G_OVERGROWTH_X_WEAK = 5
PF_G_HAS_PUB_RUN = 6
PF_G_IN_WEAK_POOL = 7
PF_G_WEAK_REM_FRAC = 8
PF_G_NORM_VIS = 9
PF_G_ELITE_VIS = 10
PF_G_ASC_INFLATION = 11
PF_G_TRUE_REM_PRICE = 12
PF_G_REM_DELTA_75 = 13
PF_G_REM_USED = 14
PF_G_CAN_AFFORD_REM = 15
PF_G_GOLD_AFTER_REM = 16
PF_G_FALSE_AFFORD_TRAP = 17
PF_G_CMB_HAS_AHEAD = 18
PF_G_CMB_BOSS_ROWS = 19
PF_G_CMB_NEXT_BOSS = 20
PF_G_CMB_BOSS_NEAR = 21
PF_G_CMB_BOSS_NEAR_MISS_HP = 22
PF_G_CMB_REST_DIST = 23
PF_G_CMB_NEXT_REST = 24
PF_G_CMB_NO_REST_AHEAD = 25
PF_G_CMB_SHOP_DIST = 26
PF_G_CMB_NEXT_SHOP = 27
PF_G_CMB_ELITES_TO_REST = 28
PF_G_CMB_FIGHTS_TO_REST = 29
PF_G_CMB_N_REST_MAX = 30
PF_G_CMB_N_ELITE_MAX = 31


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return 0
    return int(vocab[cat].index.get(name, 0))


def macro_pubrun_fix_v1_init(d_model: int) -> dict[str, Tensor]:
    """Deterministic zero-init weights for ``MacroPubRunFixV1`` (exact 0.0 Step-0 parity)."""
    d = int(d_model)
    return {
        "map_node_out.weight": torch.zeros(d, PF_MAP_NODE_DIM, dtype=torch.float32),
        "option_out.weight": torch.zeros(d, PF_OPTION_DIM, dtype=torch.float32),
        "global_in.weight": torch.zeros(d, PF_GLOBAL_DIM, dtype=torch.float32),
        "global_post.weight": torch.zeros(d, PF_GLOBAL_DIM, dtype=torch.float32),
    }


class PubRunFixContext(NamedTuple):
    has_prun_b: Tensor
    rem_used_b: Tensor
    true_rem_price_b: Tensor
    weak_pool_rem_b: Tensor
    norm_vis_b: Tensor
    is_underdocks_b: Tensor
    seat_gold: Tensor


class MacroPubRunFixV1(nn.Module):
    """Compact zero-initialized residual branch inside ``MacroObsV1Module`` fixing ``I-09`` + ``I-14``."""

    zero_init_param_names: tuple[str, ...] = (
        "map_node_out.weight",
        "option_out.weight",
        "global_in.weight",
        "global_post.weight",
    )

    def __init__(self, layout: TokenLayout, vocab: Vocab | None, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)

        # Dynamic act-variant vocab lookups (ZERO hardcoded raw vocab IDs)
        self._id_act_overgrowth = _opt_id(vocab, "act", "OVERGROWTH")
        self._id_act_underdocks = _opt_id(vocab, "act", "UNDERDOCKS")
        self._id_act_hive = _opt_id(vocab, "act", "HIVE")
        self._id_act_glory = _opt_id(vocab, "act", "GLORY")

        # Raw GLOBAL slots (already in TokenLayout.slot_cols; zero layout shift)
        self._g_asc = layout.slot(Ent.GLOBAL, G.ASCENSION)
        self._g_act_id = layout.slot(Ent.GLOBAL, G.ACT_ID)

        # Fix I-09: Ent.PUB_RUN lives in layout.slot_cols (NOT layout.specs!)
        self._has_pub_run = bool(layout.public_inputs_v2 and Ent.PUB_RUN in layout.slot_cols)
        if self._has_pub_run:
            self._pr_rem_used = layout.slot(Ent.PUB_RUN, PubRunCol.REMOVALS_USED)
            self._pr_rem_price = layout.slot(Ent.PUB_RUN, PubRunCol.NEXT_REMOVAL_PRICE)
            self._pr_norm_vis = layout.slot(Ent.PUB_RUN, PubRunCol.ACT_NORMAL_VISITED)
            self._pr_elite_vis = layout.slot(Ent.PUB_RUN, PubRunCol.ACT_ELITE_VISITED)
            self._pr_weak_len = layout.slot(Ent.PUB_RUN, PubRunCol.ACT_WEAK_POOL_LEN)
        else:
            self._pr_rem_used = self._pr_rem_price = self._pr_norm_vis = 0
            self._pr_elite_vis = self._pr_weak_len = 0

        # Fix I-14: Ent.AHEAD kid row (30 slots when TokenizerConfig.route_summary=True)
        # Slots: 0 N; 1..6 NEXT_(Monster,Elite,RestSite,Shop,Treasure,Unknown); 7 NEXT_BOSS;
        # 8 BOSS_ROWS_MIN; 9/10 REST_DIST min/max; 11/12 SHOP_DIST min/max;
        # 13/14 ELITES_TO_REST; 15/16 FIGHTS_TO_REST; 21/22 N_REST; 25/26 N_ELITE.
        self._has_ahead = bool(layout.route_summary and Ent.AHEAD in layout.slot_cols)
        if self._has_ahead:
            self._ah_n = layout.slot(Ent.AHEAD, 0)
            self._ah_next_rest = layout.slot(Ent.AHEAD, 3)
            self._ah_next_shop = layout.slot(Ent.AHEAD, 4)
            self._ah_next_boss = layout.slot(Ent.AHEAD, 7)
            self._ah_boss_rows = layout.slot(Ent.AHEAD, 8)
            self._ah_rest_min = layout.slot(Ent.AHEAD, 9)
            self._ah_shop_min = layout.slot(Ent.AHEAD, 11)
            self._ah_el_to_rest_min = layout.slot(Ent.AHEAD, 13)
            self._ah_fi_to_rest_min = layout.slot(Ent.AHEAD, 15)
            self._ah_n_rest_max = layout.slot(Ent.AHEAD, 22)
            self._ah_n_elite_max = layout.slot(Ent.AHEAD, 26)
        else:
            self._ah_n = self._ah_next_rest = self._ah_next_shop = self._ah_next_boss = 0
            self._ah_boss_rows = self._ah_rest_min = self._ah_shop_min = 0
            self._ah_el_to_rest_min = self._ah_fi_to_rest_min = 0
            self._ah_n_rest_max = self._ah_n_elite_max = 0

        # 4 bias-free zero-initialized residual projections
        self.map_node_out = nn.Linear(PF_MAP_NODE_DIM, self.d_model, bias=False)
        self.option_out = nn.Linear(PF_OPTION_DIM, self.d_model, bias=False)
        self.global_in = nn.Linear(PF_GLOBAL_DIM, self.d_model, bias=False)
        self.global_post = nn.Linear(PF_GLOBAL_DIM, self.d_model, bias=False)
        self.reset_deterministic()

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        del init_std
        init = macro_pubrun_fix_v1_init(self.d_model)
        with torch.no_grad():
            self.map_node_out.weight.copy_(init["map_node_out.weight"])
            self.option_out.weight.copy_(init["option_out.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])

    @torch.no_grad()
    def extract_global(
        self,
        types: Tensor,
        raw: Tensor,
        B: int,
        shared: MechShared,
        in_combat_b: Tensor,
        missing_hp_frac_b: Tensor,
        *,
        sh_rem_price_b: Tensor | None = None,
    ) -> tuple[Tensor, PubRunFixContext]:
        """Extract ``(pf_glob_f (B, 32), ctx)`` identically on full and combat-only paths."""
        dev = shared.dev
        sink_b = shared.sink_b
        sink_b_rows = shared.sink_b_rows
        tok_ok = shared.tok_ok
        b_tok = shared.b_tok

        # ---- 1. GLOBAL G.ASCENSION + G.ACT_ID ----
        is_glob = (types == int(Ent.GLOBAL)) & tok_ok
        ga_vals = torch.stack(
            [
                raw[:, self._g_asc].float(),
                raw[:, self._g_act_id].float(),
            ],
            dim=1,
        )
        ga_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_glob, b_tok, sink_b_rows), ga_vals
        )[:B]
        asc_b = ga_b[:, 0].round().long()
        act_id_b = ga_b[:, 1].round().long()

        is_overgrowth_b = ((self._id_act_overgrowth > 0) & (act_id_b == self._id_act_overgrowth)).float()
        is_underdocks_b = ((self._id_act_underdocks > 0) & (act_id_b == self._id_act_underdocks)).float()
        is_hive_b = ((self._id_act_hive > 0) & (act_id_b == self._id_act_hive)).float()
        is_glory_b = ((self._id_act_glory > 0) & (act_id_b == self._id_act_glory)).float()

        seat_gold = shared.seat_b[:, S_GOLD].clamp_min(0.0)

        # ---- 2. True Ent.PUB_RUN extraction (fixing layout.specs -> layout.slot_cols!) ----
        if self._has_pub_run:
            is_prun = (types == int(Ent.PUB_RUN)) & shared.rel0_tok_ok
            pr_vals = torch.stack(
                [
                    raw[:, self._pr_rem_used].float().clamp_min(0.0),
                    raw[:, self._pr_rem_price].float().clamp_min(0.0),
                    raw[:, self._pr_norm_vis].float().clamp_min(0.0),
                    raw[:, self._pr_elite_vis].float().clamp_min(0.0),
                    raw[:, self._pr_weak_len].float().clamp_min(0.0),
                    is_prun.float(),
                ],
                dim=1,
            )
            pr_b = torch.zeros((B + sink_b, 6), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_prun, shared.rel0_b, sink_b_rows), pr_vals
            )[:B]
            has_prun_b = pr_b[:, 5] > 0.5
            rem_used_b = torch.where(has_prun_b, pr_b[:, 0], 0.0)
            pr_rem_price_b = pr_b[:, 1]
            norm_vis_b = torch.where(has_prun_b, pr_b[:, 2], 0.0)
            elite_vis_b = torch.where(has_prun_b, pr_b[:, 3], 0.0)
            weak_len_b = torch.where(has_prun_b, pr_b[:, 4], 0.0)
            weak_pool_rem_b = torch.where(has_prun_b, (weak_len_b - norm_vis_b).clamp_min(0.0), 0.0)
        else:
            has_prun_b = torch.zeros(B, device=dev, dtype=torch.bool)
            rem_used_b = torch.zeros(B, device=dev, dtype=torch.float32)
            pr_rem_price_b = torch.zeros(B, device=dev, dtype=torch.float32)
            norm_vis_b = torch.zeros(B, device=dev, dtype=torch.float32)
            elite_vis_b = torch.zeros(B, device=dev, dtype=torch.float32)
            weak_pool_rem_b = torch.zeros(B, device=dev, dtype=torch.float32)

        # Exact STS2 v0.114.0 A6+ Inflation formula: 100 + 50*n (A6+) vs 75 + 25*n (A0-5),
        # overridden by live PUB_RUN.NEXT_REMOVAL_PRICE (which also includes MEMBERSHIP_CARD /
        # THE_COURIER discounts) and live stocked shop CARD_REMOVAL price when present.
        is_a6_plus_b = asc_b >= 6
        formula_rem_price_b = torch.where(
            is_a6_plus_b,
            100.0 + 50.0 * rem_used_b,
            75.0 + 25.0 * rem_used_b,
        )
        live_pub_rem_price_b = torch.where(
            has_prun_b & (pr_rem_price_b > 0.5),
            pr_rem_price_b,
            formula_rem_price_b,
        )
        if sh_rem_price_b is not None:
            true_rem_price_b = torch.where(sh_rem_price_b > 0.5, sh_rem_price_b, live_pub_rem_price_b)
        else:
            true_rem_price_b = live_pub_rem_price_b

        in_weak_b = (weak_pool_rem_b > 0.5).float()
        can_afford_rem_b = (seat_gold >= true_rem_price_b).float()
        gold_after_rem_b = ((seat_gold - true_rem_price_b).clamp_min(0.0) / 200.0).clamp(0.0, 2.0)
        false_afford_trap_b = ((seat_gold >= 75.0) & (seat_gold < true_rem_price_b)).float()

        # ---- 3. In-Combat Ent.AHEAD true map-lookahead distances (fixing 8.0/4.0 fallback!) ----
        in_combat_f = in_combat_b.float()
        if self._has_ahead:
            is_ah = (types == int(Ent.AHEAD)) & shared.rel0_tok_ok
            ah_vals = torch.stack(
                [
                    raw[:, self._ah_n].float(),
                    raw[:, self._ah_next_rest].float(),
                    raw[:, self._ah_next_shop].float(),
                    raw[:, self._ah_next_boss].float(),
                    raw[:, self._ah_boss_rows].float(),
                    raw[:, self._ah_rest_min].float(),
                    raw[:, self._ah_shop_min].float(),
                    raw[:, self._ah_el_to_rest_min].float(),
                    raw[:, self._ah_fi_to_rest_min].float(),
                    raw[:, self._ah_n_rest_max].float(),
                    raw[:, self._ah_n_elite_max].float(),
                    is_ah.float(),
                ],
                dim=1,
            )
            ah_b = torch.zeros((B + sink_b, 12), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_ah, shared.rel0_b, sink_b_rows), ah_vals
            )[:B]
            has_ah_row = ah_b[:, 11] > 0.5
            has_ah_route = has_ah_row & (ah_b[:, 0] > 0.5) & in_combat_b
            has_ah_f = has_ah_route.float()

            boss_rows_raw = ah_b[:, 4]
            boss_rows_ok = has_ah_route & (boss_rows_raw >= 0.0)
            boss_rows_eff = torch.where(boss_rows_ok, boss_rows_raw, 0.0)
            next_boss_f = (has_ah_route & ((ah_b[:, 3] > 0.5) | (boss_rows_ok & (boss_rows_raw <= 0.5)))).float()
            boss_near_f = (boss_rows_ok & (boss_rows_raw <= 3.5)).float()

            rest_min_raw = ah_b[:, 5]
            has_rest_ok = has_ah_route & (rest_min_raw >= 0.0)
            rest_dist_eff = torch.where(has_rest_ok, rest_min_raw, 0.0)
            next_rest_f = (has_ah_route & ((ah_b[:, 1] > 0.5) | (has_rest_ok & (rest_min_raw <= 0.5)))).float()
            no_rest_ahead_f = (has_ah_route & (~has_rest_ok)).float()

            shop_min_raw = ah_b[:, 6]
            has_shop_ok = has_ah_route & (shop_min_raw >= 0.0)
            shop_dist_eff = torch.where(has_shop_ok, shop_min_raw, 0.0)
            next_shop_f = (has_ah_route & ((ah_b[:, 2] > 0.5) | (has_shop_ok & (shop_min_raw <= 0.5)))).float()

            el_to_rest_eff = torch.where(has_ah_route & (ah_b[:, 7] >= 0.0), ah_b[:, 7], 0.0)
            fi_to_rest_eff = torch.where(has_ah_route & (ah_b[:, 8] >= 0.0), ah_b[:, 8], 0.0)
            n_rest_max_eff = torch.where(has_ah_route & (ah_b[:, 9] >= 0.0), ah_b[:, 9], 0.0)
            n_elite_max_eff = torch.where(has_ah_route & (ah_b[:, 10] >= 0.0), ah_b[:, 10], 0.0)

            ahead_cmb_14 = torch.stack(
                [
                    has_ah_f,
                    (boss_rows_eff / 16.0).clamp(0.0, 1.5) * has_ah_f,
                    next_boss_f,
                    boss_near_f,
                    boss_near_f * missing_hp_frac_b,
                    (rest_dist_eff / 16.0).clamp(0.0, 1.0) * has_rest_ok.float(),
                    next_rest_f,
                    no_rest_ahead_f,
                    (shop_dist_eff / 16.0).clamp(0.0, 1.0) * has_shop_ok.float(),
                    next_shop_f,
                    (el_to_rest_eff / 4.0).clamp(0.0, 1.5) * has_ah_f,
                    (fi_to_rest_eff / 6.0).clamp(0.0, 1.5) * has_ah_f,
                    (n_rest_max_eff / 4.0).clamp(0.0, 1.5) * has_ah_f,
                    (n_elite_max_eff / 4.0).clamp(0.0, 1.5) * has_ah_f,
                ],
                dim=1,
            ) * in_combat_f.unsqueeze(1)
        else:
            ahead_cmb_14 = torch.zeros((B, 14), device=dev, dtype=torch.float32)

        pf_glob_f = torch.cat(
            [
                torch.stack(
                    [
                        is_overgrowth_b,
                        is_underdocks_b,
                        is_hive_b,
                        is_glory_b,
                        is_underdocks_b * in_weak_b,
                        is_overgrowth_b * in_weak_b,
                        has_prun_b.float(),
                        in_weak_b,
                        (weak_pool_rem_b / 3.0).clamp(0.0, 1.0),
                        (norm_vis_b / 6.0).clamp(0.0, 2.0),
                        (elite_vis_b / 3.0).clamp(0.0, 2.0),
                        is_a6_plus_b.float(),
                        (true_rem_price_b / 250.0).clamp(0.0, 1.5),
                        ((true_rem_price_b - 75.0) / 100.0).clamp(-0.5, 2.5),
                        (rem_used_b / 4.0).clamp(0.0, 2.0),
                        can_afford_rem_b,
                        gold_after_rem_b,
                        false_afford_trap_b,
                    ],
                    dim=1,
                ),
                ahead_cmb_14,
            ],
            dim=1,
        )
        ctx = PubRunFixContext(
            has_prun_b=has_prun_b,
            rem_used_b=rem_used_b,
            true_rem_price_b=true_rem_price_b,
            weak_pool_rem_b=weak_pool_rem_b,
            norm_vis_b=norm_vis_b,
            is_underdocks_b=is_underdocks_b,
            seat_gold=seat_gold,
        )
        return pf_glob_f, ctx

    @torch.no_grad()
    def extract_map_and_shop(
        self,
        ctx: PubRunFixContext,
        is_mn: Tensor,
        mn_t: Tensor,
        mn_is_reach_row: Tensor,
        is_sh_opt: Tensor,
        is_sh_rem: Tensor,
        can_aff: Tensor,
        opt_price: Tensor,
        b_tok: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Extract ``(pf_map_f (M, 14), pf_opt_f (M, 8))`` for ``Ent.MAP_NODE`` & ``SHOP_ENTRY``."""
        has_prun_row = ctx.has_prun_b[b_tok].float()
        weak_rem_row = ctx.weak_pool_rem_b[b_tok]
        norm_vis_row = ctx.norm_vis_b[b_tok]
        gold_row = ctx.seat_gold[b_tok]
        trp_row = ctx.true_rem_price_b[b_tok].clamp_min(1.0)
        rem_used_row = ctx.rem_used_b[b_tok]
        underdocks_row = ctx.is_underdocks_b[b_tok]

        is_el_row = mn_t[:, 0]
        is_sh_row = mn_t[:, 2]
        is_mo_row = mn_t[:, 5]
        is_rc_f = mn_is_reach_row.float()

        in_weak_row = (weak_rem_row > 0.5).float()
        last_weak_row = ((weak_rem_row >= 0.5) & (weak_rem_row <= 1.5)).float()
        strong_pool_row = (weak_rem_row < 0.5).float() * has_prun_row

        pf_map_f = torch.stack(
            [
                is_mo_row * in_weak_row,
                is_mo_row * (weak_rem_row / 3.0).clamp(0.0, 1.0),
                is_mo_row * last_weak_row,
                is_mo_row * strong_pool_row,
                is_mo_row * (norm_vis_row / 6.0).clamp(0.0, 2.0),
                is_rc_f * is_mo_row * in_weak_row,
                is_sh_row * (gold_row / trp_row).clamp(0.0, 4.0) * 0.25,
                is_sh_row * (gold_row >= trp_row).float(),
                is_sh_row * ((gold_row - trp_row).clamp_min(0.0) / 200.0).clamp(0.0, 2.0),
                is_sh_row * (gold_row >= (trp_row + 150.0)).float(),
                is_sh_row * ((trp_row - 75.0) / 100.0).clamp(-0.5, 2.5),
                is_sh_row * ((gold_row >= 75.0) & (gold_row < trp_row)).float(),
                is_el_row * underdocks_row,
                is_mo_row * underdocks_row,
            ],
            dim=1,
        ) * is_mn.float().unsqueeze(1)

        rem_gold = (gold_row - opt_price).clamp_min(0.0)
        aff_plus_true_rem = (can_aff & (rem_gold >= trp_row)).float()
        aff_plus_75 = (can_aff & (rem_gold >= 75.0)).float()
        is_sh_opt_f = is_sh_opt.float()
        is_sh_rem_f = is_sh_rem.float()
        pf_opt_f = torch.stack(
            [
                aff_plus_true_rem,
                aff_plus_true_rem - aff_plus_75,
                ((rem_gold - trp_row).clamp_min(0.0) / 200.0).clamp(0.0, 2.0) * can_aff.float(),
                ((trp_row - 75.0) / 100.0).clamp(-0.5, 2.5),
                (trp_row / 250.0).clamp(0.0, 1.5),
                is_sh_rem_f * (gold_row >= trp_row).float(),
                is_sh_rem_f * ((gold_row - trp_row).clamp_min(0.0) / 200.0).clamp(0.0, 2.0),
                (rem_used_row / 4.0).clamp(0.0, 2.0),
            ],
            dim=1,
        ) * is_sh_opt_f.unsqueeze(1)

        return pf_map_f, pf_opt_f

    def project_features(
        self,
        pf_map_f: Tensor | None,
        pf_opt_f: Tensor | None,
        pf_glob_f: Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor | None, Tensor, Tensor]:
        """Differentiable zero-init projection returning ``(pf_ent_delta | None, pf_pre, pf_post)``."""
        ent_delta: Tensor | None = None
        if pf_map_f is not None:
            ent_delta = F.linear(pf_map_f.to(out_dtype), self.map_node_out.weight.to(out_dtype))
        if pf_opt_f is not None:
            opt_d = F.linear(pf_opt_f.to(out_dtype), self.option_out.weight.to(out_dtype))
            ent_delta = opt_d if ent_delta is None else (ent_delta + opt_d)
        g_dt = pf_glob_f.to(out_dtype)
        g_pre = F.linear(g_dt, self.global_in.weight.to(out_dtype))
        g_post = F.linear(g_dt, self.global_post.weight.to(out_dtype))
        return ent_delta, g_pre, g_post
