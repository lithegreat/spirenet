"""Zero-initialized Calc5 truth-table & Dread Dominion encoder (``model.calc5_inputs``).

Routes all additive Calc5 channels behind ``ResetFlag.CALC5_TRUTH`` (bit 25) through strictly
zero-initialized linear output projections (``weight = 0, bias=False``), guaranteeing exact
``0.0`` Step-0 logit/value shift on migrated checkpoints (both CPU and CUDA, ``fp32`` and ``bf16``)
and full 1.0x Step-1 gradients across all five output projections:

1. **Table 27 ``POT_CALC``** (``Ent.POT_CALC`` kids -> owning ``POTION`` token + ``GLOBAL`` token):
   Single/AoE damage, block, heal, energy, draw, vuln/weak/str/dex/poison/aux gains, post-potion
   ``HP_LOSS_MIN_WITH_POT``, ``FOE_KILLS_WITH_POT``, best-target creature EHP ratio, reused learned +
   static potion embeddings, and all 16 ``PotCalcFlag`` bits (reconstructed cleanly from ``flags_lo``
   + ``flags_hi << 15`` so bit 15 ``KILLS_ALL_FOES = 32768`` never saturates in ``int16``).
   Projects via ``pot_calc_owner_out`` onto the owning ``POTION`` token and ``pot_calc_global_out``
   (permutation-invariant sum) onto the sample's ``GLOBAL`` token.
2. **Table 28 ``CARD_X_CALC``** (``Ent.CARD_X_CALC`` kids -> owning ``CARD`` token):
   ``COST_SENTINEL`` (``-2`` Energy-X / ``-3`` Star-X), ``RAW_RESOURCE``, ``EFFECTIVE_X`` (incl.
   Chemical X / +1 upgrades), ``EFFECTIVE_HITS``, ``TOTAL_DMG_BEST_FOE`` + best-foe EHP ratio and
   remainder, and all 11 ``CardXCalcFlag`` bits via ``card_x_owner_out``.
3. **Table 29 ``FOE_CALC5``** (``Ent.FOE_CALC5`` kids -> owning enemy ``CREATURE`` token):
   ``SLIPPERY_AMT``, ``MAX_HITS_REACHABLE``, ``HP_DMG_REACHABLE``, ``POST_SLIP_POISON_DMG``,
   ``EXPLOSIVE_DMG``, ``EXPLOSIVE_SELF_LOSS_NOW``/``MIN`` (scaled against acting-seat HP),
   ``DEATH_BLOW_DMG``, ``COUNTDOWN_TURNS``, and all 11 ``FoeCalc5Flag`` bits via ``foe_calc5_owner_out``.
4. **Dread ``GLOBAL[62..63]``** (``G.ACT_DOMINION`` + ``G.ACT_DOMINION_FLAGS`` -> ``GLOBAL`` token):
   ``ActDominion`` embedding (``0`` = NONE/Normal, ``1..13`` = Dread Dominion) + all 8
   ``ActDominionFlag`` bits via ``dominion_global_out``. Strictly masked to
   ``(dom_id > 0) | (dom_flags != 0)`` so Normal-mode runs have exact ``0.0`` residual even after training.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO Python loops over batch,
ZERO dynamic shapes) so forward/backward execute identically under eager CPU/CUDA,
``torch.compile(fullgraph=True)``, and CUDA graphs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardXCalcCol,
    CardXSentinel,
    CreatureCol,
    FoeCalc5Col,
    G,
    PotCalcCol,
    PotionCol,
    SeatCol,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout

CALC5_INPUTS_INIT_SEED = 0x43414C35  # "CAL5"
N_ACT_DOMINIONS = 16  # 0 NONE/padding, 1..13 ActDominion, 14..15 slack
D_DOM_EMB = 16
POT_CALC_NUMS = 44  # 28 scalar/ratio features + 16 PotCalcFlag bits
CARD_X_NUMS = 28  # 17 scalar/sentinel/ratio features + 11 CardXCalcFlag bits
FOE_CALC5_NUMS = 39  # 28 scalar/ratio features + 11 FoeCalc5Flag bits
DOMINION_NUMS = 8  # 8 ActDominionFlag bits
_C5_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on masked-out rows)


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _take_tbl_or_zero_row(table: Tensor, idx: Tensor, valid_id: Tensor, active: Tensor) -> Tensor:
    """Exact equivalent of ``table[torch.where(valid_id, idx, 0)]`` on ``active`` rows while spreading
    inactive rows across distinct indices and masking to 0 so inactive rows never serialise atomics on row 0."""
    alt = torch.arange(idx.shape[0], device=idx.device) % table.shape[0]
    eff_idx = torch.where(active, torch.where(valid_id, idx, 0), alt)
    return table[eff_idx] * active.unsqueeze(-1).to(table.dtype)


class Calc5InputsModule(nn.Module):
    """Zero-initialized Calc5 residual module attached to :class:`~spire.model.SpireNet`."""

    _bits16: Tensor
    _bits11: Tensor
    _bits8: Tensor
    _seat_hp_cols: Tensor
    _pc_num_cols: Tensor
    _cx_num_cols: Tensor
    _fc5_num_cols: Tensor

    def __init__(self, layout: TokenLayout, d_model: int, d_id: int, init_std: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_id = d_id

        # --- Reused potion learned + static embedding offsets ---
        self._pot_off, self._pot_rows = layout.regions.get("potion", (0, 0))
        self._pot_st_off, self._pot_st_rows, _ = layout.static["potion"]

        # --- Existing entity slot indices ---
        self._g_dom_id = layout.slot(Ent.GLOBAL, "act_dominion")
        self._g_dom_flags = layout.slot(Ent.GLOBAL, "act_dominion_flags")
        self._pot_id = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._cre_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cre_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._seat_id = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._seat_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._seat_max_hp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._seat_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)

        # --- Table 27 POT_CALC slots ---
        self._pc_dmg_s = layout.slot(Ent.POT_CALC, PotCalcCol.DMG_SINGLE)
        self._pc_dmg_a = layout.slot(Ent.POT_CALC, PotCalcCol.DMG_AOE)
        self._pc_blk = layout.slot(Ent.POT_CALC, PotCalcCol.BLOCK_GAIN)
        self._pc_heal = layout.slot(Ent.POT_CALC, PotCalcCol.HEAL_GAIN)
        self._pc_en = layout.slot(Ent.POT_CALC, PotCalcCol.ENERGY_GAIN)
        self._pc_draw = layout.slot(Ent.POT_CALC, PotCalcCol.DRAW_GAIN)
        self._pc_vuln = layout.slot(Ent.POT_CALC, PotCalcCol.VULN_AMT)
        self._pc_weak = layout.slot(Ent.POT_CALC, PotCalcCol.WEAK_AMT)
        self._pc_str = layout.slot(Ent.POT_CALC, PotCalcCol.STR_GAIN)
        self._pc_dex = layout.slot(Ent.POT_CALC, PotCalcCol.DEX_GAIN)
        self._pc_poi = layout.slot(Ent.POT_CALC, PotCalcCol.POISON_AMT)
        self._pc_aux = layout.slot(Ent.POT_CALC, PotCalcCol.AUX_AMT)
        self._pc_hploss = layout.slot(Ent.POT_CALC, PotCalcCol.HP_LOSS_MIN_WITH_POT)
        self._pc_kills = layout.slot(Ent.POT_CALC, PotCalcCol.FOE_KILLS_WITH_POT)
        self._pc_flo = layout.slot(Ent.POT_CALC, "flags_lo")
        self._pc_fhi = layout.slot(Ent.POT_CALC, "flags_hi")

        # --- Table 28 CARD_X_CALC slots ---
        self._cx_sent = layout.slot(Ent.CARD_X_CALC, CardXCalcCol.COST_SENTINEL)
        self._cx_raw = layout.slot(Ent.CARD_X_CALC, CardXCalcCol.RAW_RESOURCE)
        self._cx_eff_x = layout.slot(Ent.CARD_X_CALC, CardXCalcCol.EFFECTIVE_X)
        self._cx_hits = layout.slot(Ent.CARD_X_CALC, CardXCalcCol.EFFECTIVE_HITS)
        self._cx_dmg = layout.slot(Ent.CARD_X_CALC, CardXCalcCol.TOTAL_DMG_BEST_FOE)
        self._cx_flags = layout.slot(Ent.CARD_X_CALC, CardXCalcCol.FLAGS)

        # --- Table 29 FOE_CALC5 slots ---
        self._fc5_slip = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.SLIPPERY_AMT)
        self._fc5_hits = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.MAX_HITS_REACHABLE)
        self._fc5_hpdmg = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.HP_DMG_REACHABLE)
        self._fc5_poi = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.POST_SLIP_POISON_DMG)
        self._fc5_exp = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.EXPLOSIVE_DMG)
        self._fc5_exp_now = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.EXPLOSIVE_SELF_LOSS_NOW)
        self._fc5_exp_min = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.EXPLOSIVE_SELF_LOSS_MIN)
        self._fc5_db = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.DEATH_BLOW_DMG)
        self._fc5_cd = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.COUNTDOWN_TURNS)
        self._fc5_flags = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.FLAGS)

        # --- Bit-shift & vectorized column-gather buffers (non-persistent) ---
        self.register_buffer("_bits16", torch.arange(16, dtype=torch.int32), persistent=False)
        self.register_buffer("_bits11", torch.arange(11, dtype=torch.int32), persistent=False)
        self.register_buffer("_bits8", torch.arange(8, dtype=torch.int32), persistent=False)
        self.register_buffer(
            "_seat_hp_cols",
            torch.tensor([self._seat_hp, self._seat_max_hp, self._seat_block], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_pc_num_cols",
            torch.tensor(
                [
                    self._pc_dmg_s, self._pc_dmg_a, self._pc_blk, self._pc_heal,
                    self._pc_en, self._pc_draw, self._pc_vuln, self._pc_weak,
                    self._pc_str, self._pc_dex, self._pc_poi, self._pc_aux,
                    self._pc_hploss, self._pc_kills,
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_cx_num_cols",
            torch.tensor([self._cx_raw, self._cx_eff_x, self._cx_hits, self._cx_dmg], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_fc5_num_cols",
            torch.tensor(
                [
                    self._fc5_slip, self._fc5_hits, self._fc5_hpdmg, self._fc5_poi,
                    self._fc5_exp, self._fc5_exp_now, self._fc5_exp_min, self._fc5_db,
                    self._fc5_cd,
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )

        # --- Channel 1: Table 27 POT_CALC -> POTION token + GLOBAL token ---
        d_pot = min(d_model, 128)
        pot_in_dim = 2 * d_id + POT_CALC_NUMS
        self.pot_calc_ln = nn.LayerNorm(pot_in_dim, elementwise_affine=False)
        self.pot_calc_in = nn.Linear(pot_in_dim, d_pot)
        self.pot_calc_owner_out = nn.Linear(d_pot, d_model, bias=False)
        self.pot_calc_global_out = nn.Linear(d_pot, d_model, bias=False)

        # --- Channel 2: Table 28 CARD_X_CALC -> CARD token ---
        d_cx = min(d_model, 96)
        self.card_x_ln = nn.LayerNorm(CARD_X_NUMS, elementwise_affine=False)
        self.card_x_in = nn.Linear(CARD_X_NUMS, d_cx)
        self.card_x_owner_out = nn.Linear(d_cx, d_model, bias=False)

        # --- Channel 3: Table 29 FOE_CALC5 -> enemy CREATURE token ---
        d_fc5 = min(d_model, 96)
        self.foe_calc5_ln = nn.LayerNorm(FOE_CALC5_NUMS, elementwise_affine=False)
        self.foe_calc5_in = nn.Linear(FOE_CALC5_NUMS, d_fc5)
        self.foe_calc5_owner_out = nn.Linear(d_fc5, d_model, bias=False)

        # --- Channel 4: Dread GLOBAL[62..63] ACT_DOMINION -> GLOBAL token ---
        d_dom = min(d_model, 64)
        dom_in_dim = D_DOM_EMB + DOMINION_NUMS
        self.dominion_emb = nn.Embedding(N_ACT_DOMINIONS, D_DOM_EMB, padding_idx=0)
        self.dominion_ln = nn.LayerNorm(dom_in_dim, elementwise_affine=False)
        self.dominion_in = nn.Linear(dom_in_dim, d_dom)
        self.dominion_global_out = nn.Linear(d_dom, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact 5 output projection parameter names (relative to this module) initialized to zero."""
        return (
            "pot_calc_owner_out.weight",
            "pot_calc_global_out.weight",
            "card_x_owner_out.weight",
            "foe_calc5_owner_out.weight",
            "dominion_global_out.weight",
        )

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; all 5 output projections start at exact zero."""
        g = torch.Generator().manual_seed(CALC5_INPUTS_INIT_SEED)
        zero_outs = {
            id(self.pot_calc_owner_out.weight),
            id(self.pot_calc_global_out.weight),
            id(self.card_x_owner_out.weight),
            id(self.foe_calc5_owner_out.weight),
            id(self.dominion_global_out.weight),
        }
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if id(m.weight) in zero_outs:
                    m.weight.zero_()
                else:
                    m.weight.copy_(torch.empty(m.weight.shape).normal_(0.0, init_std, generator=g))
                if m.bias is not None:
                    m.bias.zero_()
            elif isinstance(m, nn.Embedding):
                m.weight.copy_(torch.empty(m.weight.shape).normal_(0.0, init_std, generator=g))
                if m.padding_idx is not None:
                    m.weight[m.padding_idx].zero_()

    def extract_kid_features(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        kid_rel1: Tensor,
        T: int,
        BT: int,
        B: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad raw feature extraction for ``POT_CALC``, ``CARD_X_CALC``, and ``FOE_CALC5``."""
        with torch.no_grad():
            tt_bt = tok_types.view(B, T)
            tr_bt = tok_raw.view(B, T, -1)
            is_dec_bt = tt_bt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr_bt[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            is_act_seat_bt = (tt_bt == int(Ent.SEAT)) & (tr_bt[:, :, self._seat_id].long() == act_seat_b.unsqueeze(1))
            seat_hmb = torch.where(
                is_act_seat_bt.unsqueeze(-1),
                torch.index_select(tr_bt, 2, self._seat_hp_cols).float().clamp(min=0.0),
                0.0,
            ).sum(dim=1)  # (B, 3): hp, max_hp, block
            p_hp_b, p_mhp_b, p_blk_b = seat_hmb[:, 0], seat_hmb[:, 1], seat_hmb[:, 2]

            owner_valid = kid_owner < BT
            owner_safe = torch.where(owner_valid, kid_owner, 0)
            rel1_valid = kid_rel1 < BT
            rel1_safe = torch.where(rel1_valid, kid_rel1, 0)
            b_kid = (owner_safe // T).clamp(0, B - 1)
            p_hp_k = p_hp_b[b_kid].clamp(min=1.0)
            p_mhp_k = p_mhp_b[b_kid].clamp(min=1.0)
            p_ehp_k = (p_hp_b[b_kid] + p_blk_b[b_kid]).clamp(min=1.0)

            own_types = tok_types[owner_safe]
            rel1_is_cre = rel1_valid & (tok_types[rel1_safe] == int(Ent.CREATURE))
            rel1_ehp = torch.where(
                rel1_is_cre,
                tok_raw[rel1_safe, self._cre_hp].float().clamp(min=0.0)
                + tok_raw[rel1_safe, self._cre_block].float().clamp(min=0.0),
                0.0,
            )

            # --- Channel 1 raw features: Table 27 POT_CALC ---
            is_pc = (kid_types == int(Ent.POT_CALC)) & owner_valid
            is_pc_f = is_pc.to(dtype)
            is_own_pot = is_pc & (own_types == int(Ent.POTION))
            pot_vid = torch.where(is_own_pot, tok_raw[owner_safe, self._pot_id].long(), 0)
            pot_ok = is_own_pot & (pot_vid > 0) & (pot_vid < self._pot_rows)
            pot_st_ok = is_own_pot & (pot_vid > 0) & (pot_vid < self._pot_st_rows)

            has_tgt = is_pc & rel1_is_cre
            has_tgt_f = has_tgt.float()
            tgt_ehp_safe = torch.where(has_tgt, rel1_ehp, 0.0).clamp(min=1.0)

            pc_num = torch.index_select(kid_raw, 1, self._pc_num_cols).float().clamp(min=0.0)  # (Nk, 14)
            pc_sym = _symlog(pc_num)
            pc_pos = (pc_num > 0.0).float()
            pc_flags = (kid_raw[:, self._pc_flo].int() & 0x7FFF) | ((kid_raw[:, self._pc_fhi].int() & 0x7FFF) << 15)
            pc_bits = ((pc_flags.unsqueeze(-1) >> self._bits16) & 1).float()
            pot_scalars = torch.stack(
                [
                    pc_sym[:, 0],                                      # dmg_s
                    pc_pos[:, 0],
                    (pc_num[:, 0] / tgt_ehp_safe).clamp(0.0, 2.0) * has_tgt_f,
                    pc_sym[:, 1],                                      # dmg_a
                    pc_pos[:, 1],
                    pc_sym[:, 2],                                      # blk
                    pc_pos[:, 2],
                    (pc_num[:, 2] / p_hp_k).clamp(0.0, 2.0),
                    pc_sym[:, 3],                                      # heal
                    pc_pos[:, 3],
                    (pc_num[:, 3] / p_mhp_k).clamp(0.0, 1.0),
                    (pc_num[:, 4] * 0.25).clamp(0.0, 4.0),             # en
                    pc_pos[:, 4],
                    (pc_num[:, 5] * 0.25).clamp(0.0, 4.0),             # draw
                    pc_pos[:, 5],
                    pc_sym[:, 6],                                      # vuln
                    pc_sym[:, 7],                                      # weak
                    pc_sym[:, 8],                                      # str_g
                    pc_sym[:, 9],                                      # dex_g
                    pc_sym[:, 10],                                     # poi
                    pc_pos[:, 10],
                    pc_sym[:, 11],                                     # aux
                    pc_pos[:, 11],
                    pc_sym[:, 12],                                     # hploss
                    (pc_num[:, 12] / p_hp_k).clamp(0.0, 2.0),
                    (pc_num[:, 13] * 0.25).clamp(0.0, 4.0),            # kills
                    pc_pos[:, 13],
                    has_tgt_f,
                ],
                dim=-1,
            )
            pot_nums = torch.cat([pot_scalars, pc_bits], dim=-1).to(dtype) * is_pc_f.unsqueeze(-1)

            # --- Channel 2 raw features: Table 28 CARD_X_CALC ---
            is_cx = (kid_types == int(Ent.CARD_X_CALC)) & owner_valid
            is_cx_f = is_cx.to(dtype)
            has_foe = is_cx & rel1_is_cre
            has_foe_f = has_foe.float()
            cx_ehp = torch.where(has_foe, rel1_ehp, 0.0)
            cx_ehp_safe = cx_ehp.clamp(min=1.0)

            sent = kid_raw[:, self._cx_sent].int()
            cx_num = torch.index_select(kid_raw, 1, self._cx_num_cols).float().clamp(min=0.0)  # (Nk, 4)
            cx_sym = _symlog(cx_num)
            cx_pos = (cx_num > 0.0).float()
            cx_flags = kid_raw[:, self._cx_flags].int()
            cx_bits = ((cx_flags.unsqueeze(-1) >> self._bits11) & 1).float()
            cx_scalars = torch.stack(
                [
                    (sent == int(CardXSentinel.ENERGY_X)).float(),
                    (sent == int(CardXSentinel.STAR_X)).float(),
                    (cx_num[:, 0] * 0.2).clamp(0.0, 4.0),              # raw_res
                    cx_sym[:, 0],
                    cx_pos[:, 0],
                    (cx_num[:, 1] * 0.2).clamp(0.0, 4.0),              # eff_x
                    cx_sym[:, 1],
                    (cx_num[:, 1] == 0.0).float(),
                    (cx_num[:, 1] > cx_num[:, 0]).float(),
                    (cx_num[:, 2] * 0.2).clamp(0.0, 4.0),              # eff_hits
                    cx_sym[:, 2],
                    cx_pos[:, 2],
                    cx_sym[:, 3],                                      # tot_dmg
                    cx_pos[:, 3],
                    (cx_num[:, 3] / cx_ehp_safe).clamp(0.0, 2.0) * has_foe_f,
                    _symlog(cx_ehp - cx_num[:, 3]) * has_foe_f,
                    has_foe_f,
                ],
                dim=-1,
            )
            cx_nums = torch.cat([cx_scalars, cx_bits], dim=-1).to(dtype) * is_cx_f.unsqueeze(-1)

            # --- Channel 3 raw features: Table 29 FOE_CALC5 ---
            is_fc5 = (kid_types == int(Ent.FOE_CALC5)) & owner_valid
            is_fc5_f = is_fc5.to(dtype)
            is_own_cre = is_fc5 & (own_types == int(Ent.CREATURE))
            foe_hp = torch.where(is_own_cre, tok_raw[owner_safe, self._cre_hp].float().clamp(min=0.0), 0.0)
            foe_hp_safe = foe_hp.clamp(min=1.0)

            fc5_num = torch.index_select(kid_raw, 1, self._fc5_num_cols).float().clamp(min=0.0)  # (Nk, 9)
            fc5_sym = _symlog(fc5_num)
            fc5_pos = (fc5_num > 0.0).float()
            fc5_flags = kid_raw[:, self._fc5_flags].int()
            fc5_bits = ((fc5_flags.unsqueeze(-1) >> self._bits11) & 1).float()
            fc5_scalars = torch.stack(
                [
                    fc5_sym[:, 0],                                     # slip
                    fc5_pos[:, 0],
                    (fc5_num[:, 1] - fc5_num[:, 0]).clamp(-8.0, 8.0) * 0.125,
                    (fc5_num[:, 0] / fc5_num[:, 1].clamp(min=1.0)).clamp(0.0, 2.0),
                    fc5_sym[:, 1],                                     # max_hits
                    (fc5_num[:, 1] * 0.125).clamp(0.0, 4.0),
                    fc5_sym[:, 2],                                     # hp_dmg
                    (fc5_num[:, 2] / foe_hp_safe).clamp(0.0, 2.0),
                    _symlog(foe_hp - fc5_num[:, 2]),
                    fc5_sym[:, 3],                                     # post_poi
                    fc5_pos[:, 3],
                    (fc5_num[:, 3] / foe_hp_safe).clamp(0.0, 2.0),
                    fc5_sym[:, 4],                                     # exp_dmg
                    fc5_pos[:, 4],
                    (fc5_num[:, 4] / p_hp_k).clamp(0.0, 2.0),
                    fc5_sym[:, 5],                                     # exp_now
                    fc5_pos[:, 5],
                    (fc5_num[:, 5] / p_hp_k).clamp(0.0, 2.0),
                    fc5_sym[:, 6],                                     # exp_min
                    fc5_pos[:, 6],
                    (fc5_num[:, 6] / p_hp_k).clamp(0.0, 2.0),
                    fc5_sym[:, 7],                                     # db_dmg
                    fc5_pos[:, 7],
                    (fc5_num[:, 7] / p_ehp_k).clamp(0.0, 2.0),
                    (fc5_num[:, 8] * 0.25).clamp(0.0, 4.0),            # cd
                    fc5_pos[:, 8],
                    (fc5_num[:, 8] == 1.0).float(),
                    (fc5_num[:, 8] == 2.0).float(),
                ],
                dim=-1,
            )
            fc5_nums = torch.cat([fc5_scalars, fc5_bits], dim=-1).to(dtype) * is_fc5_f.unsqueeze(-1)

        return (
            pot_nums, pot_vid, pot_ok, pot_st_ok, is_pc, is_pc_f,
            cx_nums, is_cx, is_cx_f,
            fc5_nums, is_fc5, is_fc5_f, b_kid,
        )

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        kid_rel1: Tensor,
        ids_table: Tensor,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
        pre_kid_feats: tuple[Tensor, ...] | None = None,
    ) -> Tensor:
        """Apply zero-init residuals for ``ACT_DOMINION``, ``POT_CALC``, ``CARD_X_CALC``, and ``FOE_CALC5``
        directly onto ``P_tok`` (``(BT, d)``) before ``in_norm``."""
        dev = types.device
        dtype = ids_table.dtype
        if tok_types is None or tok_raw is None:
            tok_types = types.new_zeros(N + 2).index_copy(0, dest, types)[:BT]
            tok_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)[:BT]

        # --- Channel 4: Dread ACT_DOMINION + ACT_DOMINION_FLAGS on GLOBAL token (index 0 per sample) ---
        tt_bt = tok_types.view(B, T)
        tr_bt = tok_raw.view(B, T, -1)
        is_glob_b = tt_bt[:, 0] == int(Ent.GLOBAL)
        dom_id_b = torch.where(is_glob_b, tr_bt[:, 0, self._g_dom_id].long().clamp(0, N_ACT_DOMINIONS - 1), 0)
        dom_fl_b = torch.where(is_glob_b, tr_bt[:, 0, self._g_dom_flags].int(), 0)
        dom_active = is_glob_b & ((dom_id_b > 0) | (dom_fl_b != 0))
        dom_active_f = dom_active.to(dtype)

        e_dom = self.dominion_emb(dom_id_b).to(dtype) * dom_active_f.unsqueeze(-1)
        dom_bits = ((dom_fl_b.unsqueeze(-1) >> self._bits8) & 1).to(dtype) * dom_active_f.unsqueeze(-1)
        dom_in = torch.cat([e_dom, dom_bits], dim=-1)
        h_dom = F.gelu(self.dominion_in(self.dominion_ln(dom_in)), approximate="tanh")
        dom_delta_b = (self.dominion_global_out(h_dom) * dom_active_f.unsqueeze(-1)).to(P_tok.dtype)
        dom_tok_delta = F.pad(dom_delta_b.unsqueeze(1), (0, 0, 0, T - 1)).reshape(BT, P_tok.shape[1])

        Nk = kid_types.shape[0]
        if Nk == 0:
            return P_tok + dom_tok_delta

        if pre_kid_feats is not None:
            (
                pot_nums, pot_vid, pot_ok, pot_st_ok, is_pc, is_pc_f,
                cx_nums, is_cx, is_cx_f,
                fc5_nums, is_fc5, is_fc5_f, b_kid,
            ) = pre_kid_feats
        else:
            (
                pot_nums, pot_vid, pot_ok, pot_st_ok, is_pc, is_pc_f,
                cx_nums, is_cx, is_cx_f,
                fc5_nums, is_fc5, is_fc5_f, b_kid,
            ) = self.extract_kid_features(tok_types, tok_raw, kid_types, kid_raw, kid_owner, kid_rel1, T, BT, B, dtype)

        # --- Channel 1..3 learned projections (full autograd) ---
        e_pot = _take_tbl_or_zero_row(ids_table, self._pot_off + pot_vid, pot_ok, is_pc)
        e_pot_st = _take_tbl_or_zero_row(ids_table, self._pot_st_off + pot_vid, pot_st_ok, is_pc)
        pot_in = torch.cat([e_pot, e_pot_st, pot_nums], dim=-1)
        h_pot = F.gelu(self.pot_calc_in(self.pot_calc_ln(pot_in)), approximate="tanh")
        pot_mask = is_pc_f.unsqueeze(-1)
        pot_owner_delta = self.pot_calc_owner_out(h_pot) * pot_mask
        pot_global_delta = self.pot_calc_global_out(h_pot) * pot_mask

        h_cx = F.gelu(self.card_x_in(self.card_x_ln(cx_nums)), approximate="tanh")
        cx_owner_delta = self.card_x_owner_out(h_cx) * is_cx_f.unsqueeze(-1)

        h_fc5 = F.gelu(self.foe_calc5_in(self.foe_calc5_ln(fc5_nums)), approximate="tanh")
        fc5_owner_delta = self.foe_calc5_owner_out(h_fc5) * is_fc5_f.unsqueeze(-1)

        # --- Fuse mutually-exclusive owner scatters + POT_CALC global scatter using spread-sink ---
        any_own = is_pc | is_cx | is_fc5
        own_delta = (pot_owner_delta + cx_owner_delta + fc5_owner_delta).to(P_tok.dtype)
        sink = _C5_SINK if dev.type == "cuda" else 1
        sink_rows = BT + (torch.arange(Nk, device=dev) & (sink - 1))
        dst_own = torch.where(any_own, kid_owner, sink_rows)
        dst_glb = torch.where(is_pc, b_kid * T, sink_rows)

        delta_tok = P_tok.new_zeros(BT + sink, P_tok.shape[1])
        delta_tok = delta_tok.index_add(0, dst_own, own_delta)
        delta_tok = delta_tok.index_add(0, dst_glb, pot_global_delta.to(P_tok.dtype))
        return P_tok + dom_tok_delta + delta_tok[:BT]
