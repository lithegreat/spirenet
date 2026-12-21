"""Zero-initialized Calc6r6 encoder (``model.calc6r6_inputs_v1``; ``I-12`` + ``I-13`` + ``I-22``).

Consumes additive wire Tables 32-33 behind ``ResetFlag.CALC6R6_TRUTH`` (bit 27 = 134217728):
  - Table 32 ``CALC6R6_RUN`` (``Ent.CALC6R6_RUN``, 18 cols, kid of ``Ent.GLOBAL``)
  - Table 33 ``FOE_CALC6R6`` (``Ent.FOE_CALC6R6``, 8 cols, kid of owning enemy ``Ent.CREATURE``)

All 4 output projections (``global_in``, ``global_post``, ``map_node_out``, ``foe_out``) are
strictly bias-free and initialized to exact ``0.0``, guaranteeing exact ``0.000000000`` Step-0
logit/value shift on migrated checkpoints (both CPU and CUDA, ``fp32`` and ``bf16`` autocast,
``model`` & ``ema``) across BOTH legacy 32-table Calc6r5 frames and 34-table Calc6r6 frames.

All extraction operations run under ``@torch.no_grad()`` with static padded shapes (ZERO ``.item()``,
ZERO host syncs, ZERO dynamic branching) so ``torch.compile(fullgraph=True, dynamic=True)`` and
``CompiledSpireNet`` achieve 0 graph breaks.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    Calc6r6RunCol,
    CreatureCol,
    FoeCalc6r6Col,
    MapNodeCol,
    MapNodeFlag,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Vocab

CALC6R6_INIT_SEED = 0x43365236  # "C6R6"
C6R6_ENC_EMB_DIM = 16
C6R6_GLOBAL_DENSE_DIM = 72
C6R6_GLOBAL_DIM = C6R6_GLOBAL_DENSE_DIM + C6R6_ENC_EMB_DIM  # 88
C6R6_MAP_DENSE_DIM = 20
C6R6_MAP_NODE_DIM = C6R6_MAP_DENSE_DIM + C6R6_ENC_EMB_DIM  # 36
C6R6_FOE_DIM = 18
_C6R6_SINK = 256

# Named indices in glob_dense_72 (for inspection & proofs)
G66_HAS_R66 = 0
G66_ELITE_ALL_0 = 1
G66_ELITE_BAG_0 = 4
G66_ELITE_BAG_CNT = 7
G66_ELITE_ALL_CNT = 8
G66_WEAK_VIS_0 = 9
G66_WEAK_REM = 13
G66_STRONG_REM = 14
G66_STRONG_VIS_CNT = 15
G66_POTION_ODDS = 16
G66_POTION_ODDS_CENTER = 17
G66_POTION_ODDS_EFF = 18
G66_CR_PUBLIC_FLAG = 19
G66_CR_OFFSET_PUB = 20
G66_CR_OFFSET_HIGH = 21
G66_ACT_EV_VIS_CNT = 22
G66_ACT_EV_REM_CNT = 23
G66_ACT_EV_REM_RATIO = 24
G66_SH_EV_VIS_CNT = 25
G66_SH_EV_REM_CNT = 26
G66_SH_EV_REM_RATIO = 27
G66_SH_EV_BITS_0 = 28   # 28..46: 19 shared event visited bits
G66_ACT_EV_BITS_0 = 47  # 47..59: 13 act event visited bits
G66_TENDER_BLK_DELTA = 60
G66_FLAG_0 = 61         # 61..71: 11 Calc6r6RunFlag bits
G66_FL_NEXT_ELITE_DET = 61
G66_FL_CR_MASKED = 62
G66_FL_WHITE_BEAST = 63
G66_FL_SOZU = 64
G66_FL_SCARCITY = 65
G66_FL_HAS_TENDER = 66
G66_FL_TENDER_RED_BLK = 67
G66_FL_TENDER_BRK_SURV = 68
G66_FL_HAS_ANY_FLUTTER = 69
G66_FL_CAN_STUN_ANY_FLUTTER = 70
G66_FL_BATON_READY2 = 71

# Named indices in map_dense_20 (for inspection & proofs)
M66_IS_ELITE = 0
M66_ELITE_DET = 1
M66_ELITE_BAG_0 = 2
M66_ELITE_POT_ODDS = 5
M66_ELITE_CR_OFF = 6
M66_IS_MONSTER = 7
M66_MON_WEAK_REM = 8
M66_MON_STRONG_REM = 9
M66_MON_POT_ODDS = 10
M66_MON_CR_OFF = 11
M66_IS_UNKNOWN = 12
M66_UNK_ACT_REM_RATIO = 13
M66_UNK_SH_REM_RATIO = 14
M66_UNK_ACT_REM_CNT = 15
M66_UNK_SH_REM_CNT = 16
M66_SHOP_CR_OFF = 17
M66_SHOP_CR_HIGH = 18
M66_BOSS_CR_OFF = 19

# Named indices in foe_dense_18 (for inspection & proofs)
F66_HAS_F66 = 0
F66_FLUTTER_AMT = 1
F66_FLUTTER_HITS_REACH = 2
F66_FLUTTER_HITS_DEFICIT = 3
F66_FLUTTER_HITS_PROG = 4
F66_FLUTTER_POST_STUN_DMG = 5
F66_FLUTTER_CANCEL_INC = 6
F66_TENDER_DMG_DELTA = 7
F66_FLUTTER_POST_OVER_EHP = 8
F66_TENDER_DELTA_OVER_EHP = 9
F66_FLAG_0 = 10  # 10..17: 8 FoeCalc6r6Flag bits


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _opt_id_ci(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    idx = vocab[cat].index
    if name in idx:
        return int(idx[name])
    lo = name.lower()
    for k, v in idx.items():
        if k.lower() == lo:
            return int(v)
    return -1


def calc6r6_inputs_v1_init(n_enc: int, d_model: int, init_std: float = 0.02) -> dict[str, Tensor]:
    """Deterministic initialization for ``Calc6r6InputsV1Module`` (exact 0.0 output projections)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(CALC6R6_INIT_SEED)
    emb = torch.empty(int(n_enc), C6R6_ENC_EMB_DIM, dtype=torch.float32)
    emb.normal_(0.0, float(init_std), generator=g)
    if emb.shape[0] > 0:
        emb[0].zero_()
    d = int(d_model)
    return {
        "enc_emb.weight": emb,
        "global_in.weight": torch.zeros(d, C6R6_GLOBAL_DIM, dtype=torch.float32),
        "global_post.weight": torch.zeros(d, C6R6_GLOBAL_DIM, dtype=torch.float32),
        "map_node_out.weight": torch.zeros(d, C6R6_MAP_NODE_DIM, dtype=torch.float32),
        "foe_out.weight": torch.zeros(d, C6R6_FOE_DIM, dtype=torch.float32),
    }


class Calc6r6InputsV1Module(nn.Module):
    """Zero-initialized Calc6r6 residual module attached to :class:`~spire.model.SpireNet`."""

    zero_init_param_names: tuple[str, ...] = (
        "global_in.weight",
        "global_post.weight",
        "map_node_out.weight",
        "foe_out.weight",
    )

    _bits3: Tensor
    _bits4: Tensor
    _bits8: Tensor
    _bits11: Tensor
    _bits12: Tensor
    _bits13: Tensor
    _bits15: Tensor

    def __init__(self, layout: TokenLayout, vocab: Vocab | None, d_model: int, init_std: float = 0.02) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.init_std = float(init_std)
        self.n_enc = max(1, int(layout.regions["encounter"][1]))

        # Dynamic MapPointType vocab IDs (case-insensitive, ZERO hardcoded IDs)
        self._pt_elite = _opt_id_ci(vocab, "enum:MapPointType", "Elite")
        self._pt_monster = _opt_id_ci(vocab, "enum:MapPointType", "Monster")
        self._pt_unknown = _opt_id_ci(vocab, "enum:MapPointType", "Unknown")
        self._pt_shop = _opt_id_ci(vocab, "enum:MapPointType", "Shop")
        self._pt_boss = _opt_id_ci(vocab, "enum:MapPointType", "Boss")
        self._mn_boss_mask = int(MapNodeFlag.BOSS | MapNodeFlag.SECOND_BOSS)

        # Existing token raw slots (ZERO layout shift)
        self._mn_pt = layout.slot(Ent.MAP_NODE, MapNodeCol.POINT_TYPE)
        self._mn_flags = layout.slot(Ent.MAP_NODE, MapNodeCol.FLAGS)
        self._cre_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cre_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)

        # Table 32 CALC6R6_RUN slots
        self._r66_el_all = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.ACT_ELITE_ALL_MASK)
        self._r66_el_bag = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.ACT_ELITE_BAG_MASK)
        self._r66_det_id = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.NEXT_ELITE_DET_ID)
        self._r66_wk_vis = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.ACT_WEAK_VISITED_MASK)
        self._r66_st_vis = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.ACT_STRONG_VISITED_MASK)
        self._r66_wk_rem = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.ACT_WEAK_REM_COUNT)
        self._r66_st_rem = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.ACT_STRONG_REM_COUNT)
        self._r66_pot_odds = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.POTION_REWARD_ODDS)
        self._r66_cr_off = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.PUBLIC_CARD_RARITY_OFFSET)
        self._r66_act_ev_mask = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.ACT_EVENTS_VISITED_MASK)
        self._r66_sh_ev_lo = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.SHARED_EVENTS_MASK_LO)
        self._r66_sh_ev_hi = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.SHARED_EVENTS_MASK_HI)
        self._r66_act_ev_vis = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.ACT_EVENTS_VISITED_CNT)
        self._r66_act_ev_rem = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.ACT_EVENTS_REM_CNT)
        self._r66_sh_ev_vis = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.SHARED_EVENTS_VISITED_CNT)
        self._r66_sh_ev_rem = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.SHARED_EVENTS_REM_CNT)
        self._r66_tender_blk = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.TENDER_BLOCK_DELTA)
        self._r66_flags = layout.slot(Ent.CALC6R6_RUN, Calc6r6RunCol.FLAGS)

        # Table 33 FOE_CALC6R6 slots
        self._f66_flut_amt = layout.slot(Ent.FOE_CALC6R6, FoeCalc6r6Col.FLUTTER_AMT)
        self._f66_flut_reach = layout.slot(Ent.FOE_CALC6R6, FoeCalc6r6Col.FLUTTER_HITS_REACHABLE)
        self._f66_flut_def = layout.slot(Ent.FOE_CALC6R6, FoeCalc6r6Col.FLUTTER_HITS_DEFICIT)
        self._f66_flut_post = layout.slot(Ent.FOE_CALC6R6, FoeCalc6r6Col.FLUTTER_POST_STUN_DMG)
        self._f66_flut_cancel = layout.slot(Ent.FOE_CALC6R6, FoeCalc6r6Col.FLUTTER_CANCEL_INCOMING)
        self._f66_tender_dmg = layout.slot(Ent.FOE_CALC6R6, FoeCalc6r6Col.TENDER_DMG_DELTA)
        self._f66_flags = layout.slot(Ent.FOE_CALC6R6, FoeCalc6r6Col.FLAGS)

        # Bit-unpack buffers (non-persistent)
        self.register_buffer("_bits3", torch.arange(3, dtype=torch.int32), persistent=False)
        self.register_buffer("_bits4", torch.arange(4, dtype=torch.int32), persistent=False)
        self.register_buffer("_bits8", torch.arange(8, dtype=torch.int32), persistent=False)
        self.register_buffer("_bits11", torch.arange(11, dtype=torch.int32), persistent=False)
        self.register_buffer("_bits12", torch.arange(12, dtype=torch.int32), persistent=False)
        self.register_buffer("_bits13", torch.arange(13, dtype=torch.int32), persistent=False)
        self.register_buffer("_bits15", torch.arange(15, dtype=torch.int32), persistent=False)

        # Differentiable parameters
        self.enc_emb = nn.Embedding(self.n_enc, C6R6_ENC_EMB_DIM)
        self.global_in = nn.Linear(C6R6_GLOBAL_DIM, self.d_model, bias=False)
        self.global_post = nn.Linear(C6R6_GLOBAL_DIM, self.d_model, bias=False)
        self.map_node_out = nn.Linear(C6R6_MAP_NODE_DIM, self.d_model, bias=False)
        self.foe_out = nn.Linear(C6R6_FOE_DIM, self.d_model, bias=False)
        self.reset_deterministic(self.init_std)

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        init = calc6r6_inputs_v1_init(self.n_enc, self.d_model, init_std)
        with torch.no_grad():
            self.enc_emb.weight.copy_(init["enc_emb.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])
            self.map_node_out.weight.copy_(init["map_node_out.weight"])
            self.foe_out.weight.copy_(init["foe_out.weight"])

    @torch.no_grad()
    def extract_features(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        kid_type_only: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        T: int,
        BT: int,
        B: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure ``no_grad`` extraction of static-shaped Calc6r6 tensors (0 graph breaks).

        Returns:
            ``(glob_dense_72 (B, 72), det_id_b (B,) long, det_mask_b (B,) float,
               map_dense_20 (BT, 20), map_elite_det_tok (BT,) float, map_det_id_tok (BT,) long,
               foe_dense_18 (BT, 18))``
        """
        dev = tok_raw.device
        Nk = kid_type_only.shape[0]
        sink = _C6R6_SINK if dev.type == "cuda" else 1
        kid_sink_b = B + (torch.arange(Nk, device=dev, dtype=torch.long) & (sink - 1))
        kid_sink_bt = BT + (torch.arange(Nk, device=dev, dtype=torch.long) & (sink - 1))

        # ---- 1. Gather Table 32 CALC6R6_RUN per frame (B, 19) [18 cols + has_r66] ----
        is_r66 = (kid_type_only == int(Ent.CALC6R6_RUN)) & (kid_owner < BT)
        r66_b_idx = torch.where(is_r66, (kid_owner // T).clamp(0, B - 1), kid_sink_b)
        r66_cols = torch.stack(
            [
                kid_raw[:, self._r66_el_all].int(),
                kid_raw[:, self._r66_el_bag].int(),
                kid_raw[:, self._r66_det_id].int(),
                kid_raw[:, self._r66_wk_vis].int(),
                kid_raw[:, self._r66_st_vis].int(),
                kid_raw[:, self._r66_wk_rem].int(),
                kid_raw[:, self._r66_st_rem].int(),
                kid_raw[:, self._r66_pot_odds].int(),
                kid_raw[:, self._r66_cr_off].int(),
                kid_raw[:, self._r66_act_ev_mask].int(),
                kid_raw[:, self._r66_sh_ev_lo].int(),
                kid_raw[:, self._r66_sh_ev_hi].int(),
                kid_raw[:, self._r66_act_ev_vis].int(),
                kid_raw[:, self._r66_act_ev_rem].int(),
                kid_raw[:, self._r66_sh_ev_vis].int(),
                kid_raw[:, self._r66_sh_ev_rem].int(),
                kid_raw[:, self._r66_tender_blk].int(),
                kid_raw[:, self._r66_flags].int(),
                is_r66.int(),
            ],
            dim=1,
        )
        r66_cols = torch.where(is_r66.unsqueeze(1), r66_cols, r66_cols.new_zeros(()))
        r66_b = torch.zeros((B + sink, 19), device=dev, dtype=torch.int32).index_add(0, r66_b_idx, r66_cols)[:B]

        has_r66_bool = r66_b[:, 18] > 0
        has_r66 = has_r66_bool.float()

        el_all = r66_b[:, 0]
        el_bag = r66_b[:, 1]
        det_id_raw = r66_b[:, 2].long()
        wk_vis = r66_b[:, 3]
        st_vis = r66_b[:, 4]
        wk_rem = r66_b[:, 5].float().clamp(0.0, 4.0)
        st_rem = r66_b[:, 6].float().clamp(0.0, 12.0)
        pot_odds_raw = r66_b[:, 7].float()
        cr_off_raw = r66_b[:, 8].float()
        act_ev_mask = r66_b[:, 9]
        sh_ev_lo = r66_b[:, 10]
        sh_ev_hi = r66_b[:, 11]
        act_ev_vis = r66_b[:, 12].float().clamp(0.0, 13.0)
        act_ev_rem = r66_b[:, 13].float().clamp(0.0, 13.0)
        sh_ev_vis = r66_b[:, 14].float().clamp(0.0, 19.0)
        sh_ev_rem = r66_b[:, 15].float().clamp(0.0, 19.0)
        tender_blk = r66_b[:, 16].float().clamp_min(0.0)
        r66_flags = r66_b[:, 17]

        el_all_bits = (((el_all.unsqueeze(1) >> self._bits3) & 1).float()) * has_r66.unsqueeze(1)
        el_bag_bits = (((el_bag.unsqueeze(1) >> self._bits3) & 1).float()) * has_r66.unsqueeze(1)
        el_bag_cnt = (el_bag_bits.sum(dim=1) / 3.0) * has_r66
        el_all_cnt = (el_all_bits.sum(dim=1) / 3.0) * has_r66
        wk_vis_bits = (((wk_vis.unsqueeze(1) >> self._bits4) & 1).float()) * has_r66.unsqueeze(1)
        st_vis_bits = ((st_vis.unsqueeze(1) >> self._bits12) & 1).float()
        st_vis_cnt = (st_vis_bits.sum(dim=1) / 12.0) * has_r66

        flags_11 = (((r66_flags.unsqueeze(1) >> self._bits11) & 1).float()) * has_r66.unsqueeze(1)
        next_elite_det = flags_11[:, 0]
        cr_masked = flags_11[:, 1]
        has_white_beast = flags_11[:, 2]
        has_sozu = flags_11[:, 3]

        pot_odds = (pot_odds_raw / 10000.0).clamp(0.0, 1.5) * has_r66
        pot_odds_center = ((pot_odds_raw - 4000.0) / 4000.0).clamp(-1.5, 2.0) * has_r66
        pot_odds_eff = torch.where(
            has_sozu > 0.5,
            pot_odds.new_zeros(()),
            torch.where(has_white_beast > 0.5, pot_odds.new_ones(()), pot_odds),
        ) * has_r66

        cr_public_flag = has_r66 * (1.0 - cr_masked)
        cr_offset_pub = (cr_off_raw / 4000.0).clamp(-0.5, 1.5) * cr_public_flag
        cr_offset_high = ((cr_off_raw >= 1500.0).float()) * cr_public_flag

        act_ev_tot = (act_ev_vis + act_ev_rem).clamp_min(1.0)
        act_ev_rem_ratio = (act_ev_rem / act_ev_tot) * has_r66
        sh_ev_tot = (sh_ev_vis + sh_ev_rem).clamp_min(1.0)
        sh_ev_rem_ratio = (sh_ev_rem / sh_ev_tot) * has_r66

        sh_ev_bits_lo = ((sh_ev_lo.unsqueeze(1) >> self._bits15) & 1).float()
        sh_ev_bits_hi = ((sh_ev_hi.unsqueeze(1) >> self._bits4) & 1).float()
        sh_ev_bits_19 = torch.cat([sh_ev_bits_lo, sh_ev_bits_hi], dim=1) * has_r66.unsqueeze(1)
        act_ev_bits_13 = (((act_ev_mask.unsqueeze(1) >> self._bits13) & 1).float()) * has_r66.unsqueeze(1)

        tender_blk_sym = _symlog(tender_blk / 5.0) * has_r66

        glob_dense_72 = torch.cat(
            [
                has_r66.unsqueeze(1),                          # 0
                el_all_bits,                                   # 1..3
                el_bag_bits,                                   # 4..6
                el_bag_cnt.unsqueeze(1),                       # 7
                el_all_cnt.unsqueeze(1),                       # 8
                wk_vis_bits,                                   # 9..12
                (wk_rem / 4.0 * has_r66).unsqueeze(1),         # 13
                (st_rem / 12.0 * has_r66).unsqueeze(1),        # 14
                st_vis_cnt.unsqueeze(1),                       # 15
                pot_odds.unsqueeze(1),                         # 16
                pot_odds_center.unsqueeze(1),                  # 17
                pot_odds_eff.unsqueeze(1),                     # 18
                cr_public_flag.unsqueeze(1),                   # 19
                cr_offset_pub.unsqueeze(1),                    # 20
                cr_offset_high.unsqueeze(1),                   # 21
                (act_ev_vis / 13.0 * has_r66).unsqueeze(1),    # 22
                (act_ev_rem / 13.0 * has_r66).unsqueeze(1),    # 23
                act_ev_rem_ratio.unsqueeze(1),                 # 24
                (sh_ev_vis / 19.0 * has_r66).unsqueeze(1),     # 25
                (sh_ev_rem / 19.0 * has_r66).unsqueeze(1),     # 26
                sh_ev_rem_ratio.unsqueeze(1),                  # 27
                sh_ev_bits_19,                                 # 28..46
                act_ev_bits_13,                                # 47..59
                tender_blk_sym.unsqueeze(1),                   # 60
                flags_11,                                      # 61..71
            ],
            dim=1,
        )

        det_ok = has_r66_bool & (next_elite_det > 0.5) & (det_id_raw > 0) & (det_id_raw < self.n_enc)
        det_id_b = torch.where(det_ok, det_id_raw.clamp(0, self.n_enc - 1), det_id_raw.new_zeros(()))
        det_mask_b = det_ok.float()

        # ---- 2. Broadcast CALC6R6_RUN onto Ent.MAP_NODE tokens (BT, 20) ----
        is_mn = tok_types == int(Ent.MAP_NODE)
        mn_pt = tok_raw[:, self._mn_pt].long()
        mn_fl = tok_raw[:, self._mn_flags].int()
        is_elite = (is_mn & (mn_pt == self._pt_elite)).float() if self._pt_elite >= 0 else is_mn.new_zeros(BT, dtype=torch.float32)
        is_monster = (is_mn & (mn_pt == self._pt_monster)).float() if self._pt_monster >= 0 else is_mn.new_zeros(BT, dtype=torch.float32)
        is_unknown = (is_mn & (mn_pt == self._pt_unknown)).float() if self._pt_unknown >= 0 else is_mn.new_zeros(BT, dtype=torch.float32)
        is_shop = (is_mn & (mn_pt == self._pt_shop)).float() if self._pt_shop >= 0 else is_mn.new_zeros(BT, dtype=torch.float32)
        is_boss_pt = (mn_pt == self._pt_boss) if self._pt_boss >= 0 else is_mn.new_zeros(BT, dtype=torch.bool)
        is_boss = (is_mn & (is_boss_pt | ((mn_fl & self._mn_boss_mask) != 0))).float()

        b_of_tok = torch.arange(BT, device=dev, dtype=torch.long) // T
        has_r66_t = has_r66[b_of_tok]
        det_mask_t = det_mask_b[b_of_tok]
        el_bag_t = el_bag_bits[b_of_tok]  # (BT, 3)
        pot_eff_t = pot_odds_eff[b_of_tok]
        pot_el_t = torch.where(
            has_sozu[b_of_tok] > 0.5,
            pot_eff_t.new_zeros(()),
            torch.where(has_white_beast[b_of_tok] > 0.5, pot_eff_t.new_ones(()), (pot_odds[b_of_tok] + 0.125).clamp(0.0, 1.0)),
        ) * has_r66_t
        cr_off_t = cr_offset_pub[b_of_tok]
        cr_hi_t = cr_offset_high[b_of_tok]
        wk_rem_t = (wk_rem[b_of_tok] / 4.0) * has_r66_t
        st_rem_t = (st_rem[b_of_tok] / 12.0) * has_r66_t
        act_rem_r_t = act_ev_rem_ratio[b_of_tok]
        sh_rem_r_t = sh_ev_rem_ratio[b_of_tok]
        act_rem_c_t = (act_ev_rem[b_of_tok] / 13.0) * has_r66_t
        sh_rem_c_t = (sh_ev_rem[b_of_tok] / 19.0) * has_r66_t

        map_dense_20 = torch.cat(
            [
                (is_elite * has_r66_t).unsqueeze(1),        # 0
                (is_elite * det_mask_t).unsqueeze(1),       # 1
                el_bag_t * is_elite.unsqueeze(1),           # 2..4
                (is_elite * pot_el_t).unsqueeze(1),         # 5
                (is_elite * cr_off_t).unsqueeze(1),         # 6
                (is_monster * has_r66_t).unsqueeze(1),      # 7
                (is_monster * wk_rem_t).unsqueeze(1),       # 8
                (is_monster * st_rem_t).unsqueeze(1),       # 9
                (is_monster * pot_eff_t).unsqueeze(1),      # 10
                (is_monster * cr_off_t).unsqueeze(1),       # 11
                (is_unknown * has_r66_t).unsqueeze(1),      # 12
                (is_unknown * act_rem_r_t).unsqueeze(1),    # 13
                (is_unknown * sh_rem_r_t).unsqueeze(1),     # 14
                (is_unknown * act_rem_c_t).unsqueeze(1),    # 15
                (is_unknown * sh_rem_c_t).unsqueeze(1),     # 16
                (is_shop * cr_off_t).unsqueeze(1),          # 17
                (is_shop * cr_hi_t).unsqueeze(1),           # 18
                (is_boss * cr_off_t).unsqueeze(1),          # 19
            ],
            dim=1,
        )
        map_elite_det_tok = is_elite * det_mask_t
        map_det_id_tok = torch.where(map_elite_det_tok > 0.5, det_id_b[b_of_tok], b_of_tok.new_zeros(()))

        # ---- 3. Scatter Table 33 FOE_CALC6R6 onto owning enemy Ent.CREATURE tokens (BT, 18) ----
        is_f66 = (kid_type_only == int(Ent.FOE_CALC6R6)) & (kid_owner < BT)
        f66_tok = torch.where(is_f66, kid_owner, kid_sink_bt)
        f66_tok_safe = kid_owner.clamp(0, max(BT - 1, 0))
        cre_ehp = (
            tok_raw[f66_tok_safe, self._cre_hp].float().clamp_min(0.0)
            + tok_raw[f66_tok_safe, self._cre_block].float().clamp_min(0.0)
        ).clamp_min(1.0)

        flut_amt = kid_raw[:, self._f66_flut_amt].float().clamp_min(0.0)
        flut_reach = kid_raw[:, self._f66_flut_reach].float().clamp_min(0.0)
        flut_def = kid_raw[:, self._f66_flut_def].float().clamp_min(0.0)
        flut_post = kid_raw[:, self._f66_flut_post].float().clamp_min(0.0)
        flut_cancel = kid_raw[:, self._f66_flut_cancel].float().clamp_min(0.0)
        tender_dmg = kid_raw[:, self._f66_tender_dmg].float().clamp_min(0.0)
        f66_fl = kid_raw[:, self._f66_flags].int()
        f66_fl_8 = ((f66_fl.unsqueeze(1) >> self._bits8) & 1).float()

        has_flut = f66_fl_8[:, 0]
        can_stun_flut = f66_fl_8[:, 1]
        tender_red_dmg = f66_fl_8[:, 6]

        flut_prog = (flut_reach / flut_amt.clamp_min(1.0)).clamp(0.0, 2.0) * has_flut
        flut_post_ratio = (flut_post / cre_ehp).clamp(0.0, 2.0) * can_stun_flut
        tender_dmg_ratio = (tender_dmg / cre_ehp).clamp(0.0, 2.0) * tender_red_dmg

        f66_row = torch.cat(
            [
                is_f66.float().unsqueeze(1),                        # 0
                (flut_amt / 10.0).clamp(0.0, 3.0).unsqueeze(1),     # 1
                (flut_reach / 10.0).clamp(0.0, 3.0).unsqueeze(1),   # 2
                (flut_def / 10.0).clamp(0.0, 3.0).unsqueeze(1),     # 3
                flut_prog.unsqueeze(1),                             # 4
                _symlog(flut_post / 10.0).unsqueeze(1),             # 5
                _symlog(flut_cancel / 10.0).unsqueeze(1),           # 6
                _symlog(tender_dmg / 5.0).unsqueeze(1),             # 7
                flut_post_ratio.unsqueeze(1),                       # 8
                tender_dmg_ratio.unsqueeze(1),                      # 9
                f66_fl_8,                                           # 10..17
            ],
            dim=1,
        )
        f66_row = torch.where(is_f66.unsqueeze(1), f66_row, f66_row.new_zeros(()))
        foe_dense_18 = torch.zeros((BT + sink, C6R6_FOE_DIM), device=dev, dtype=torch.float32).index_add(
            0, f66_tok, f66_row
        )[:BT]

        return (
            glob_dense_72,
            det_id_b,
            det_mask_b,
            map_dense_20,
            map_elite_det_tok,
            map_det_id_tok,
            foe_dense_18,
        )

    def project_features(
        self,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable embedding lookup + zero-init linear projections in ``out_dtype``."""
        (
            glob_dense_72,
            det_id_b,
            det_mask_b,
            map_dense_20,
            map_elite_det_tok,
            map_det_id_tok,
            foe_dense_18,
        ) = pre_feats

        emb_w = self.enc_emb.weight.to(out_dtype)
        det_emb_b = F.embedding(det_id_b, emb_w) * det_mask_b.to(out_dtype).unsqueeze(1)
        g_in = torch.cat([glob_dense_72.to(out_dtype), det_emb_b], dim=1)
        g_pre = F.linear(g_in, self.global_in.weight.to(out_dtype))
        g_post = F.linear(g_in, self.global_post.weight.to(out_dtype))

        det_emb_tok = F.embedding(map_det_id_tok, emb_w) * map_elite_det_tok.to(out_dtype).unsqueeze(1)
        m_in = torch.cat([map_dense_20.to(out_dtype), det_emb_tok], dim=1)
        tok_delta = F.linear(m_in, self.map_node_out.weight.to(out_dtype))
        tok_delta = tok_delta + F.linear(foe_dense_18.to(out_dtype), self.foe_out.weight.to(out_dtype))
        return tok_delta, g_pre, g_post

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        kid_type_only: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if pre_feats is None:
            if tok_types is None or tok_raw is None:
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, tok_raw = full_types[:BT], full_raw[:BT]
            pre_feats = self.extract_features(tok_types, tok_raw, kid_type_only, kid_raw, kid_owner, T, BT, B)
        tok_delta, g_pre, g_post = self.project_features(pre_feats, P_tok.dtype)
        return P_tok + tok_delta, g_pre, g_post
