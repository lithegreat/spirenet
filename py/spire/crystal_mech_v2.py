"""Zero-initialized pure-Python Crystal Sphere Exact Rectangular Inference Module (``model.crystal_mech_v2 = True``).

Additive Wave-3B upgrade on top of ``CrystalMechModule`` (leaving existing ``crystal_mech`` weights
100% untouched for exact ``0.0`` Step-0 parity on migrated checkpoints, while setting
``weight_decay = 0.0`` on BOTH ``crystal_mech`` and ``crystal_mech_v2`` param groups!):

Fixes all 4 root causes verified in ``crystal_sphere_replay_audit.md`` using 100% public
information (``CellCol.HIDDEN == 0`` ONLY, ``CellCol.ITEM_TYPE``, ``CellCol.ITEM_IDX``,
``G.CRYSTAL_DIVINATIONS``, ``SeatCol.POTION_SLOTS``, owned ``Ent.POTION``):

1. **Exact Per-Item Non-Rotating Rectangular Placement Inference** (STS2 ``v0.114.0`` C# verified):
   - ``CardReward`` (``2×2``, 3/board): exact ``10×10`` feasible placements per ``ITEM_IDX``; strictly ``0`` once complete (``4/4``).
   - ``Potion`` (``1×3`` vertical Common [2/board] OR ``2×2`` Rare [1/board]): joint exact ``9×11`` + ``10×10``
     feasible placements per ``ITEM_IDX`` (``2:1`` board-roster prior); strictly ``0`` once complete (``3×1`` vertical or ``2×2``).
   - ``Relic`` (``4×4``, 1/board): exact ``8×8`` feasible placements **STRICTLY GATED BY**
     ``divinations >= min_clicks_needed`` (4-corner Pigeonhole bound + bounding-box/area bound: kills the
     ``66.7%`` mathematically-impossible ``4×4`` Relic trap under ``UNCOVER_FUTURE`` ``div=3``!).
   - ``BigGold`` (``2×1`` horizontal, 2/board) vs ``SmallGold`` (``1×1``, 5/board): ``1×1`` SmallGold is
     instantly complete and NEVER pollutes CardReward/Potion completion; 1-cell revealed Gold with a
     feasible horizontal ``2×1`` neighbor is isolated in its own low-weight ``AF2_EXP_BIG_GOLD_COMPLETE``
     channel (``2/7`` prior), and completed ``2×1`` BigGold is strictly ``0``.
   - ``Curse`` (``2×2``, 1/board): exact ``10×10`` feasible placements -> exact ``p_complete_curse`` for
     crossing reward completion with zero Curse risk and unlocking surgical ``Small`` tool switching!

2. **Exact Linearity-of-Expectation Action Features (``act_in: 16 -> d_model, bias=False``)**:
   - ``AF2_EXP_CARD_REWARD_COMPLETE``, ``AF2_EXP_POTION_COMPLETE``, ``AF2_EXP_RELIC_COMPLETE``,
     ``AF2_EXP_BIG_GOLD_COMPLETE``, ``AF2_DEF_COMPLETE_GOOD``, ``AF2_PROGRESS_INCOMPLETE_GOOD``,
     ``AF2_EXP_GOOD_CELLS_HIT``, ``AF2_SAFE_COMPLETE_GOOD``, ``AF2_SAFE_PROGRESS_GOOD``,
     ``AF2_SURGICAL_SMALL_ADVANTAGE``, ``AF2_SURGICAL_SMALL_ANY_SAFE_HIT``,
     ``AF2_CURSE_BLOCKED_BIG_PENALTY``, ``AF2_HITS_DEAD_RELIC_ONLY``, ``AF2_LAST_DIV_FINISH_BONUS``,
     ``AF2_OVERLAP_JUSTIFIED_BY_FINISH``, ``AF2_EMPTY_POTION_SLOT_X_POT_FINISH``.

3. **Exact Zero-Init Parity, Static Shapes, ``torch.compile(fullgraph=True)`` & CUDA-Graph Safe**:
   - ``cell_in(8 -> d_model, bias=False)``, ``act_in(16 -> d_model, bias=False)``,
     ``global_post(8 -> d_model, bias=False)`` — all initialized to exact ``0.0`` (``32 * d_model`` =
     ``12,288`` params on 19M). Strictly ``0.0`` on all non-``Kind.CRYSTAL`` frames.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import ActionCol, CellCol, G, ItemZone, Kind, PotionCol, SeatCol, Verb
from .tokenize import Ent, TokenLayout
from .vocab import Catalog, Vocab

# --------------------------------------------------------------------------- constants & feature indices

CRYSTAL_GRID_H = 11
CRYSTAL_GRID_W = 11
CRYSTAL_GRID_CELLS = CRYSTAL_GRID_H * CRYSTAL_GRID_W  # 121
MAX_CRYSTAL_ITEMS = 16  # 15 items per STS2 board (indices 0..14) + 1 slack

N_CELL_V2_FEATS = 8
N_ACT_V2_FEATS = 16
N_GLOBAL_V2_FEATS = 8

# Per-cell feature indices (8)
CF2_P_CARD_REWARD = 0
CF2_P_POTION = 1
CF2_P_RELIC_FEASIBLE = 2
CF2_P_RELIC_DEAD = 3
CF2_P_BIG_GOLD = 4
CF2_IS_COMPLETE_GOOD_REV = 5
CF2_IS_INCOMPLETE_GOOD_REV = 6
CF2_SAFE_HIGH_VALUE_HIDDEN = 7

# Per-action feature indices (16)
AF2_EXP_CARD_REWARD_COMPLETE = 0
AF2_EXP_POTION_COMPLETE = 1
AF2_EXP_RELIC_COMPLETE = 2
AF2_EXP_BIG_GOLD_COMPLETE = 3
AF2_DEF_COMPLETE_GOOD = 4
AF2_PROGRESS_INCOMPLETE_GOOD = 5
AF2_EXP_GOOD_CELLS_HIT = 6
AF2_SAFE_COMPLETE_GOOD = 7
AF2_SAFE_PROGRESS_GOOD = 8
AF2_SURGICAL_SMALL_ADVANTAGE = 9
AF2_SURGICAL_SMALL_ANY_SAFE_HIT = 10
AF2_CURSE_BLOCKED_BIG_PENALTY = 11
AF2_HITS_DEAD_RELIC_ONLY = 12
AF2_LAST_DIV_FINISH_BONUS = 13
AF2_OVERLAP_JUSTIFIED_BY_FINISH = 14
AF2_EMPTY_POTION_SLOT_X_POT_FINISH = 15

# Per-global feature indices (8)
GF2_N_INCOMPLETE_CARDS = 0
GF2_N_INCOMPLETE_POTS = 1
GF2_HAS_COMPLETABLE_RELIC = 2
GF2_HAS_DEAD_RELIC = 3
GF2_MAX_SAFE_COMPLETE_GOOD = 4
GF2_HAS_SURGICAL_SMALL_OPP = 5
GF2_N_COMPLETED_GOOD_ITEMS = 6
GF2_DIVINATIONS_EQ_1 = 7

VERIFIED_CRYSTAL_V2_VOCAB: dict[str, tuple[str, ...]] = {
    "enum:CrystalSphereItemType": ("CardReward", "Curse", "Gold", "Potion", "Relic"),
    "enum:CrystalSphereToolType": ("Small", "Big"),
}


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


def _build_rect_tool_mask(rh: int, rw: int) -> Tensor:
    """Build ``(2, (rh + 2) * (rw + 2), rh * rw)`` mask of which cells of ``rh × rw`` rectangle
    ``R(cy + dy, cx + dx)`` fall inside ``Small`` (0: 1×1) or ``Big`` (1: 3×3) centered at ``(cy, cx)``.

    Offset axis ``k = iy * (rw + 2) + ix`` with ``dy = iy - rh in [-rh..+1]``, ``dx = ix - rw in [-rw..+1]``.
    Cell axis ``c = oy * rw + ox`` with ``oy in [0..rh-1]``, ``ox in [0..rw-1]``.
    """
    n_dy = rh + 2
    n_dx = rw + 2
    mask = torch.zeros((2, n_dy * n_dx, rh * rw), dtype=torch.float32)
    for iy in range(n_dy):
        dy = iy - rh
        for ix in range(n_dx):
            dx = ix - rw
            k = iy * n_dx + ix
            for oy in range(rh):
                ry = dy + oy
                for ox in range(rw):
                    rx = dx + ox
                    c = oy * rw + ox
                    if ry == 0 and rx == 0:
                        mask[0, k, c] = 1.0  # Small (1x1)
                    if -1 <= ry <= 1 and -1 <= rx <= 1:
                        mask[1, k, c] = 1.0  # Big (3x3)
    return mask


def _rect_action_eval(
    hidden: Tensor,
    prob_map: Tensor,
    tool_mask: Tensor,
    rh: int,
    rw: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact vectorized action overlap for any ``rh × rw`` placement probability map ``prob_map (B, 12-rh, 12-rw)``.

    Returns ``(exp_complete, exp_progress, exp_hit)`` each of shape ``(B, 11, 11, 2)`` (tool 0=Small, 1=Big).
    By linearity of expectation, summing ``feasible_prob`` over multiple independent items of shape ``(rh, rw)``
    before calling this function yields the exact expected number of completions / fractional progress / hits!
    """
    B = hidden.shape[0]
    nh = CRYSTAL_GRID_H - rh + 1
    nw = CRYSTAL_GRID_W - rw + 1
    n_cells = rh * rw
    n_off = (rh + 2) * (rw + 2)

    # Extract all rh*rw hidden cells of every placement R(ty, tx): (B, rh*rw, nh, nw)
    slices = [
        hidden[:, oy : oy + nh, ox : ox + nw]
        for oy in range(rh)
        for ox in range(rw)
    ]
    sq_h = torch.stack(slices, dim=1)  # (B, n_cells, nh, nw)
    sq_h_pad = F.pad(sq_h, (rw, rw, rh, rh))  # (B, n_cells, 12+rh, 12+rw)
    h_win = (
        sq_h_pad.unfold(2, rh + 2, 1)
        .unfold(3, rw + 2, 1)
        .permute(0, 2, 3, 4, 5, 1)
        .reshape(B, CRYSTAL_GRID_H, CRYSTAL_GRID_W, n_off, n_cells)
    )
    prob_pad = F.pad(prob_map, (rw, rw, rh, rh))
    prob_win = (
        prob_pad.unfold(1, rh + 2, 1)
        .unfold(2, rw + 2, 1)
        .reshape(B, CRYSTAL_GRID_H, CRYSTAL_GRID_W, n_off)
    )

    # covered: (B, 11, 11, 2, n_off)
    covered = (h_win.unsqueeze(3) * tool_mask.view(1, 1, 1, 2, n_off, n_cells)).sum(dim=-1)
    sq_h_tot = h_win.sum(dim=-1).unsqueeze(3)  # (B, 11, 11, 1, n_off)
    uncovered = sq_h_tot - covered
    comp_mask = ((covered > 0.5) & (uncovered < 0.5)).float()
    hit_mask = (covered > 0.5).float()
    prog_frac = torch.where(sq_h_tot > 0.5, covered / sq_h_tot.clamp_min(1.0), torch.zeros_like(covered))

    pw = prob_win.unsqueeze(3)
    exp_comp = (pw * comp_mask).sum(dim=-1)
    exp_prog = (pw * prog_frac).sum(dim=-1)
    exp_hit = (pw * hit_mask).sum(dim=-1)
    return exp_comp, exp_prog, exp_hit


def crystal_mech_v2_init(d_model: int, init_std: float = 0.02) -> dict[str, Tensor]:
    """Deterministic zero-initialized parameter tensors for :class:`CrystalMechV2Module`."""
    del init_std
    return {
        "cell_in.weight": torch.zeros(d_model, N_CELL_V2_FEATS),
        "act_in.weight": torch.zeros(d_model, N_ACT_V2_FEATS),
        "global_post.weight": torch.zeros(d_model, N_GLOBAL_V2_FEATS),
    }


# --------------------------------------------------------------------------- module


class CrystalMechV2Module(nn.Module):
    """Zero-initialized exact rectangular Crystal Sphere encoder (``model.crystal_mech_v2 = True``).

    Trained with ``weight_decay = 0.0`` and dedicated ``ppo.crystal_mech_v2_lr_mult`` (default ``5.0``).
    """

    zero_init_param_names: tuple[str, ...] = (
        "cell_in.weight",
        "act_in.weight",
        "global_post.weight",
    )

    _k2x2: Tensor
    _k3x1: Tensor
    _k1x2: Tensor
    _k4x4: Tensor
    _k3x3: Tensor
    _mask_2x2: Tensor
    _mask_3x1: Tensor
    _mask_1x2: Tensor
    _mask_4x4: Tensor

    def __init__(
        self,
        layout: TokenLayout,
        catalog: Catalog | None,
        d_model: int,
        init_std: float = 0.02,
        *,
        vocab: Vocab | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        v = vocab if vocab is not None else (None if catalog is None else catalog.vocab)

        # Verified v0.114.0 vocab IDs
        self._id_card_reward = _opt_id(v, "enum:CrystalSphereItemType", "CardReward")
        self._id_curse = _opt_id(v, "enum:CrystalSphereItemType", "Curse")
        self._id_gold = _opt_id(v, "enum:CrystalSphereItemType", "Gold")
        self._id_potion = _opt_id(v, "enum:CrystalSphereItemType", "Potion")
        self._id_relic = _opt_id(v, "enum:CrystalSphereItemType", "Relic")
        self._id_big_tool = _opt_id(v, "enum:CrystalSphereToolType", "Big")
        self._id_small_tool = _opt_id(v, "enum:CrystalSphereToolType", "Small")

        # Raw slot indices from TokenLayout
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._d_divinations = layout.slot(Ent.DECISION, G.CRYSTAL_DIVINATIONS)
        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_acts = layout.slot(Ent.SEAT, "acts")
        self._s_pot_slots = layout.slot(Ent.SEAT, SeatCol.POTION_SLOTS)
        self._pt_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._pt_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._cell_x = layout.slot(Ent.CELL, CellCol.X)
        self._cell_y = layout.slot(Ent.CELL, CellCol.Y)
        self._cell_hidden = layout.slot(Ent.CELL, CellCol.HIDDEN)
        self._cell_item_type = layout.slot(Ent.CELL, CellCol.ITEM_TYPE)
        self._cell_item_good = layout.slot(Ent.CELL, CellCol.ITEM_GOOD)
        self._cell_item_idx = layout.slot(Ent.CELL, CellCol.ITEM_IDX)
        self._a_verb = layout.slot(Ent.ACTION, ActionCol.VERB)
        self._a_aux = layout.slot(Ent.ACTION, ActionCol.AUX)

        # Static convolution kernels & tool-overlap masks (non-persistent buffers)
        self.register_buffer("_k2x2", torch.ones((1, 1, 2, 2), dtype=torch.float32), persistent=False)
        self.register_buffer("_k3x1", torch.ones((1, 1, 3, 1), dtype=torch.float32), persistent=False)
        self.register_buffer("_k1x2", torch.ones((1, 1, 1, 2), dtype=torch.float32), persistent=False)
        self.register_buffer("_k4x4", torch.ones((1, 1, 4, 4), dtype=torch.float32), persistent=False)
        self.register_buffer("_k3x3", torch.ones((1, 1, 3, 3), dtype=torch.float32), persistent=False)
        self.register_buffer("_mask_2x2", _build_rect_tool_mask(2, 2), persistent=False)
        self.register_buffer("_mask_3x1", _build_rect_tool_mask(3, 1), persistent=False)
        self.register_buffer("_mask_1x2", _build_rect_tool_mask(1, 2), persistent=False)
        self.register_buffer("_mask_4x4", _build_rect_tool_mask(4, 4), persistent=False)

        # 3 bias-free zero-initialized projections (exact 0.0 Step-0 diff, 1.0x Step-1 grads!)
        self.cell_in = nn.Linear(N_CELL_V2_FEATS, self.d_model, bias=False)
        self.act_in = nn.Linear(N_ACT_V2_FEATS, self.d_model, bias=False)
        self.global_post = nn.Linear(N_GLOBAL_V2_FEATS, self.d_model, bias=False)
        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        init = crystal_mech_v2_init(self.d_model, init_std)
        with torch.no_grad():
            self.cell_in.weight.copy_(init["cell_in.weight"])
            self.act_in.weight.copy_(init["act_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])

    def extract_features(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        A: int,
        a0: int,
        N: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Extract no-grad float32 public features ``(cell_feat (M, 8), act_feat (B*A, 16), g_feat (B, 8))``.

        100% static shapes, zero ``.item()``, zero dynamic branches; strictly ``0.0`` on non-``CRYSTAL`` frames.
        """
        with torch.no_grad():
            dev = raw.device
            M = types.shape[0]
            BT = B * T
            BA = B * A

            sink = 256 if dev.type == "cuda" else 1
            ar_m = torch.arange(M, device=dev, dtype=torch.long)
            sink_off_m = ar_m & (sink - 1)

            # ---- 1. Frame-level Kind.CRYSTAL, Divinations & Open Potion Slots ----
            tok_ok = (dest >= 0) & (dest < BT)
            b_tok = (dest // T).clamp(0, max(B - 1, 0))

            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_dec = (types == int(Ent.DECISION)) & tok_ok
            is_seat = (types == int(Ent.SEAT)) & tok_ok
            is_act_seat = is_seat & ((raw[:, self._s_acts] & 1) != 0)
            is_pot_own = (types == int(Ent.POTION)) & tok_ok & (raw[:, self._pt_zone] == int(ItemZone.OWNED))

            gd_vals = torch.stack(
                [
                    torch.where(is_glob, (raw[:, self._g_kind] == int(Kind.CRYSTAL)).float(), 0.0),
                    torch.where(is_dec, raw[:, self._d_divinations].float(), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_pot_slots].float(), 0.0),
                    is_pot_own.float(),
                ],
                dim=1,
            )
            gd_dst = torch.where(is_glob | is_dec | is_act_seat | is_pot_own, b_tok, B + sink_off_m)
            gd_b = torch.zeros((B + sink, 4), device=dev, dtype=torch.float32).index_add(0, gd_dst, gd_vals)[:B]
            is_crystal = gd_b[:, 0] > 0.5  # (B,)
            is_crystal_f = is_crystal.float()
            divinations_b = gd_b[:, 1].clamp(0.0, 12.0) * is_crystal_f  # (B,)
            has_empty_pot_b = ((gd_b[:, 2] - gd_b[:, 3]) > 0.5).float() * is_crystal_f  # (B,)

            # ---- 2. Scatter dense (B, 11, 11) public grids + per-item (B, 16, 11, 11) revealed grids ----
            cx_raw = raw[:, self._cell_x].long()
            cy_raw = raw[:, self._cell_y].long()
            coord_ok = (cx_raw >= 0) & (cx_raw < CRYSTAL_GRID_W) & (cy_raw >= 0) & (cy_raw < CRYSTAL_GRID_H)
            cell_active = (types == int(Ent.CELL)) & tok_ok & is_crystal[b_tok] & coord_ok
            cell_active_f = cell_active.float()
            cx_safe = cx_raw.clamp(0, CRYSTAL_GRID_W - 1)
            cy_safe = cy_raw.clamp(0, CRYSTAL_GRID_H - 1)

            # STRICT PUBLIC-ONLY MASK: never inspect ITEM_TYPE / ITEM_GOOD / ITEM_IDX when HIDDEN != 0!
            c_hidden = raw[:, self._cell_hidden] != 0
            c_rev = cell_active & (~c_hidden)
            c_itype = torch.where(c_rev, raw[:, self._cell_item_type].long(), 0)
            c_igood = torch.where(c_rev, raw[:, self._cell_item_good].long(), -1)
            c_iidx_raw = torch.where(c_rev, raw[:, self._cell_item_idx].long(), -1)

            c_is_curse = c_rev & (
                (c_itype == self._id_curse) if self._id_curse > 0 else (c_igood == 0)
            )
            c_is_card = c_rev & (self._id_card_reward > 0) & (c_itype == self._id_card_reward)
            c_is_pot = c_rev & (self._id_potion > 0) & (c_itype == self._id_potion)
            c_is_gold = c_rev & (self._id_gold > 0) & (c_itype == self._id_gold)
            c_is_relic = c_rev & (self._id_relic > 0) & (c_itype == self._id_relic)
            c_has_item = c_is_curse | c_is_card | c_is_pot | c_is_gold | c_is_relic

            # Base board grids: [hidden, present, revealed, curse_rev, relic_rev]
            flat_cell_idx = b_tok * CRYSTAL_GRID_CELLS + cy_safe * CRYSTAL_GRID_W + cx_safe
            base_vals = torch.stack(
                [
                    (cell_active & c_hidden).float(),
                    cell_active_f,
                    c_rev.float(),
                    c_is_curse.float(),
                    c_is_relic.float(),
                ],
                dim=1,
            )
            base_dst = torch.where(cell_active, flat_cell_idx, B * CRYSTAL_GRID_CELLS + sink_off_m)
            base_flat = torch.zeros((B * CRYSTAL_GRID_CELLS + sink, 5), device=dev, dtype=torch.float32).index_add(
                0, base_dst, base_vals
            )[: B * CRYSTAL_GRID_CELLS].clamp(0.0, 1.0)
            base_g = base_flat.view(B, CRYSTAL_GRID_H, CRYSTAL_GRID_W, 5)
            hidden = base_g[..., 0]      # (B, 11, 11)
            present = base_g[..., 1]     # (B, 11, 11)
            revealed = base_g[..., 2]    # (B, 11, 11)
            curse_rev = base_g[..., 3]   # (B, 11, 11)
            relic_rev = base_g[..., 4]   # (B, 11, 11)

            # Per-slot item grids (B, 16, 11, 11) for CardReward, Potion, Gold (distinct ITEM_IDX!)
            K = MAX_CRYSTAL_ITEMS
            # Map item_idx to 0..15; if a synthetic frame leaves item_idx < 0 on a revealed good item, fall back to slot 0
            c_slot = torch.where(c_iidx_raw >= 0, c_iidx_raw, 0).clamp(0, K - 1)
            c_multi = c_is_card | c_is_pot | c_is_gold
            flat_slot_cell = (b_tok * K + c_slot) * CRYSTAL_GRID_CELLS + cy_safe * CRYSTAL_GRID_W + cx_safe
            slot_cell_dst = torch.where(c_multi, flat_slot_cell, B * K * CRYSTAL_GRID_CELLS + sink_off_m)
            item_rev_flat = torch.zeros(B * K * CRYSTAL_GRID_CELLS + sink, device=dev, dtype=torch.float32).index_add(
                0, slot_cell_dst, c_multi.float()
            )[: B * K * CRYSTAL_GRID_CELLS].clamp(0.0, 1.0)
            item_rev = item_rev_flat.view(B, K, CRYSTAL_GRID_H, CRYSTAL_GRID_W)  # (B, K, 11, 11)

            # Per-slot item type flags (B, K, 3): [is_card, is_pot, is_gold]
            flat_slot = b_tok * K + c_slot
            slot_t_dst = torch.where(c_multi, flat_slot, B * K + sink_off_m)
            slot_t_vals = torch.stack([c_is_card.float(), c_is_pot.float(), c_is_gold.float()], dim=1)
            slot_t = torch.zeros((B * K + sink, 3), device=dev, dtype=torch.float32).index_add(
                0, slot_t_dst, slot_t_vals
            )[: B * K].view(B, K, 3)
            slot_is_card = slot_t[..., 0] > 0.5  # (B, K)
            slot_is_pot = slot_t[..., 1] > 0.5   # (B, K)
            slot_is_gold = slot_t[..., 2] > 0.5  # (B, K)
            slot_n_rev = item_rev.sum(dim=(2, 3))  # (B, K)

            # ---- 3. Exact 2x2 Curse Inference (B, 10, 10) ----
            non_curse_rev = (revealed - curse_rev).clamp(0.0, 1.0)
            total_curse_rev = curse_rev.sum(dim=(1, 2))  # (B,)
            c_sq_rev = F.conv2d(curse_rev.unsqueeze(1), self._k2x2).squeeze(1)
            c_sq_other = F.conv2d(non_curse_rev.unsqueeze(1), self._k2x2).squeeze(1)
            c_sq_pres = F.conv2d(present.unsqueeze(1), self._k2x2).squeeze(1)
            c_partial = (total_curse_rev >= 0.5) & (total_curse_rev <= 3.5) & is_crystal
            feas_curse = (
                c_partial[:, None, None]
                & (c_sq_rev > total_curse_rev[:, None, None] - 0.5)
                & (c_sq_other < 0.5)
                & (c_sq_pres > 3.5)
            ).float()
            prob_curse_2x2 = feas_curse / feas_curse.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
            p_curse_cell = (
                F.conv_transpose2d(prob_curse_2x2.unsqueeze(1), self._k2x2).squeeze(1) * hidden
            ).clamp(0.0, 1.0)
            p_comp_curse, _, _ = _rect_action_eval(hidden, prob_curse_2x2, self._mask_2x2, 2, 2)
            p_comp_curse = p_comp_curse.clamp(0.0, 1.0)  # (B, 11, 11, 2)

            # ---- 4. Exact Per-Item 2x2 CardReward & 3x1/2x2 Potion & 1x2 BigGold Inference ----
            # Precompute board-level present & hidden sums for 2x2, 3x1, 1x2
            pres_2x2 = F.conv2d(present.unsqueeze(1), self._k2x2).squeeze(1)   # (B, 10, 10)
            hid_2x2 = F.conv2d(hidden.unsqueeze(1), self._k2x2).squeeze(1)     # (B, 10, 10)
            pres_3x1 = F.conv2d(present.unsqueeze(1), self._k3x1).squeeze(1)   # (B, 9, 11)
            hid_3x1 = F.conv2d(hidden.unsqueeze(1), self._k3x1).squeeze(1)     # (B, 9, 11)
            pres_1x2 = F.conv2d(present.unsqueeze(1), self._k1x2).squeeze(1)   # (B, 11, 10)
            hid_1x2 = F.conv2d(hidden.unsqueeze(1), self._k1x2).squeeze(1)     # (B, 11, 10)

            # Batched per-item convs over (B*K, 1, 11, 11):
            BK = B * K
            ir_bk = item_rev.reshape(BK, 1, CRYSTAL_GRID_H, CRYSTAL_GRID_W)
            other_bk = (revealed.unsqueeze(1) - item_rev).clamp(0.0, 1.0).reshape(BK, 1, CRYSTAL_GRID_H, CRYSTAL_GRID_W)

            # 4A. 2x2 placements (for CardReward & RarePotion)
            ir_2x2 = F.conv2d(ir_bk, self._k2x2).view(B, K, 10, 10)
            ot_2x2 = F.conv2d(other_bk, self._k2x2).view(B, K, 10, 10)
            feas_2x2_all = (
                (slot_n_rev[:, :, None, None] >= 0.5)
                & (ir_2x2 > slot_n_rev[:, :, None, None] - 0.5)
                & (ot_2x2 < 0.5)
                & (pres_2x2[:, None, :, :] > 3.5)
            )
            # CardReward: incomplete iff 1 <= n_rev <= 3 (hid_2x2 > 0.5)
            card_incomp_2x2 = (
                feas_2x2_all
                & slot_is_card[:, :, None, None]
                & (slot_n_rev[:, :, None, None] <= 3.5)
                & (hid_2x2[:, None, :, :] > 0.5)
                & is_crystal[:, None, None, None]
            ).float()  # (B, K, 10, 10)
            card_n_feas = card_incomp_2x2.sum(dim=(2, 3))  # (B, K)
            card_prob_k = card_incomp_2x2 / card_n_feas.clamp_min(1.0)[:, :, None, None]
            prob_card_2x2 = card_prob_k.sum(dim=1)  # (B, 10, 10)
            card_is_incomp_k = (slot_is_card & (slot_n_rev >= 0.5) & (slot_n_rev <= 3.5) & (card_n_feas > 0.5)).float()
            card_is_comp_k = (slot_is_card & (slot_n_rev >= 3.5)).float()

            # 4B. Potion: 3x1 vertical Common (weight 2.0) + 2x2 Rare (weight 1.0)
            ir_3x1 = F.conv2d(ir_bk, self._k3x1).view(B, K, 9, 11)
            ot_3x1 = F.conv2d(other_bk, self._k3x1).view(B, K, 9, 11)
            feas_3x1_all = (
                (slot_n_rev[:, :, None, None] >= 0.5)
                & (ir_3x1 > slot_n_rev[:, :, None, None] - 0.5)
                & (ot_3x1 < 0.5)
                & (pres_3x1[:, None, :, :] > 2.5)
            )
            # A 3-cell vertical Potion has hid_3x1 == 0 and no feasible 2x2 -> automatically COMPLETE!
            pot_comp_3x1_k = (
                slot_is_pot
                & (slot_n_rev >= 2.5)
                & (slot_n_rev <= 3.5)
                & ((feas_3x1_all & (hid_3x1[:, None, :, :] < 0.5)).any(dim=3).any(dim=2))
            )
            pot_comp_2x2_k = slot_is_pot & (slot_n_rev >= 3.5)
            pot_is_comp_k = (pot_comp_3x1_k | pot_comp_2x2_k).float()

            pot_incomp_3x1 = (
                feas_3x1_all
                & slot_is_pot[:, :, None, None]
                & (~pot_comp_3x1_k[:, :, None, None])
                & (~pot_comp_2x2_k[:, :, None, None])
                & (hid_3x1[:, None, :, :] > 0.5)
                & is_crystal[:, None, None, None]
            ).float()  # (B, K, 9, 11)
            pot_incomp_2x2 = (
                feas_2x2_all
                & slot_is_pot[:, :, None, None]
                & (~pot_comp_3x1_k[:, :, None, None])
                & (~pot_comp_2x2_k[:, :, None, None])
                & (hid_2x2[:, None, :, :] > 0.5)
                & is_crystal[:, None, None, None]
            ).float()  # (B, K, 10, 10)

            # Weight 3x1 placements by 2.0 (2 Common Potions) and 2x2 by 1.0 (1 Rare Potion)
            pot_w_tot = (2.0 * pot_incomp_3x1.sum(dim=(2, 3)) + 1.0 * pot_incomp_2x2.sum(dim=(2, 3))).clamp_min(1.0)
            pot_prob_3x1_k = (2.0 * pot_incomp_3x1) / pot_w_tot[:, :, None, None]
            pot_prob_2x2_k = (1.0 * pot_incomp_2x2) / pot_w_tot[:, :, None, None]
            prob_pot_3x1 = pot_prob_3x1_k.sum(dim=1)  # (B, 9, 11)
            prob_pot_2x2 = pot_prob_2x2_k.sum(dim=1)  # (B, 10, 10)
            pot_has_feas = (pot_incomp_3x1.sum(dim=(2, 3)) + pot_incomp_2x2.sum(dim=(2, 3))) > 0.5
            pot_is_incomp_k = (slot_is_pot & (~pot_comp_3x1_k) & (~pot_comp_2x2_k) & pot_has_feas).float()

            # 4C. Gold: 1x1 SmallGold (5/board, ALWAYS complete) vs 1x2 horizontal BigGold (2/board, complete at n_rev==2)
            ir_1x2 = F.conv2d(ir_bk, self._k1x2).view(B, K, 11, 10)
            ot_1x2 = F.conv2d(other_bk, self._k1x2).view(B, K, 11, 10)
            gold_incomp_1x2 = (
                slot_is_gold[:, :, None, None]
                & (slot_n_rev[:, :, None, None] >= 0.5)
                & (slot_n_rev[:, :, None, None] <= 1.5)
                & (ir_1x2 > 0.5)
                & (ot_1x2 < 0.5)
                & (pres_1x2[:, None, :, :] > 1.5)
                & (hid_1x2[:, None, :, :] > 0.5)
                & is_crystal[:, None, None, None]
            ).float()  # (B, K, 11, 10)
            gold_n_feas = gold_incomp_1x2.sum(dim=(2, 3))  # (B, K)
            # Apply 2/7 BigGold prior on 1-cell Gold when horizontal 1x2 neighbor is feasible
            gold_prob_1x2_k = (gold_incomp_1x2 / gold_n_feas.clamp_min(1.0)[:, :, None, None]) * (2.0 / 7.0)
            prob_gold_1x2 = gold_prob_1x2_k.sum(dim=1)  # (B, 11, 10)
            gold_is_comp_k = (slot_is_gold & ((slot_n_rev >= 1.5) | ((slot_n_rev >= 0.5) & (gold_n_feas < 0.5)))).float()

            # ---- 5. Exact 4x4 Relic Inference STRICTLY GATED by divinations >= min_clicks_needed ----
            non_relic_rev = (revealed - relic_rev).clamp(0.0, 1.0)
            total_relic_rev = relic_rev.sum(dim=(1, 2))  # (B,)
            r_sq_rev = F.conv2d(relic_rev.unsqueeze(1), self._k4x4).squeeze(1)     # (B, 8, 8)
            r_sq_other = F.conv2d(non_relic_rev.unsqueeze(1), self._k4x4).squeeze(1)
            r_sq_pres = F.conv2d(present.unsqueeze(1), self._k4x4).squeeze(1)

            # Extract all 16 hidden cells of every 4x4 candidate R(ty, tx): (B, 16, 8, 8)
            r_h16 = torch.stack(
                [hidden[:, oy : oy + 8, ox : ox + 8] for oy in range(4) for ox in range(4)],
                dim=1,
            )  # (B, 16, 8, 8)
            r_n_hid = r_h16.sum(dim=1)  # (B, 8, 8)
            # 4-Corner Pigeonhole Bound: corners (0,0), (0,3), (3,0), (3,3) have pairwise Linf distance 3 > Big span 2!
            c00 = r_h16[:, 0] > 0.5
            c03 = r_h16[:, 3] > 0.5
            c30 = r_h16[:, 12] > 0.5
            c33 = r_h16[:, 15] > 0.5
            r_hid_corners = r_h16[:, 0] + r_h16[:, 3] + r_h16[:, 12] + r_h16[:, 15]
            # Bounding-box span & opposite-edge bounds inside 4x4:
            # - needs >= 2 clicks if opposite rows/cols both hidden or n_hid > 9
            # - needs >= 3 clicks if an edge has a hidden cell AND both corners of the opposite edge are hidden
            r_row0 = (r_h16[:, 0:4].sum(dim=1) > 0.5)
            r_row3 = (r_h16[:, 12:16].sum(dim=1) > 0.5)
            r_col0 = ((r_h16[:, 0] + r_h16[:, 4] + r_h16[:, 8] + r_h16[:, 12]) > 0.5)
            r_col3 = ((r_h16[:, 3] + r_h16[:, 7] + r_h16[:, 11] + r_h16[:, 15]) > 0.5)
            r_needs_ge2 = (r_row0 & r_row3) | (r_col0 & r_col3) | (r_n_hid > 9.5)
            r_needs_ge3 = (
                (r_row0 & c30 & c33)
                | (r_row3 & c00 & c03)
                | (r_col0 & c03 & c33)
                | (r_col3 & c00 & c30)
            )
            r_min_clicks = torch.maximum(r_hid_corners, (r_n_hid > 0.5).float())
            r_min_clicks = torch.maximum(r_min_clicks, torch.where(r_needs_ge2, 2.0, 0.0))
            r_min_clicks = torch.maximum(r_min_clicks, torch.where(r_needs_ge3, 3.0, 0.0))

            r_in_partial = (total_relic_rev >= 0.5) & (total_relic_rev <= 15.5) & is_crystal
            feas_relic_all = (
                r_in_partial[:, None, None]
                & (r_sq_rev > total_relic_rev[:, None, None] - 0.5)
                & (r_sq_other < 0.5)
                & (r_sq_pres > 15.5)
                & (r_n_hid > 0.5)
            )
            # Strict divinations >= min_clicks gate!
            relic_can_finish = divinations_b[:, None, None] >= (r_min_clicks - 0.5)
            feas_relic_ok = (feas_relic_all & relic_can_finish).float()    # (B, 8, 8)
            feas_relic_dead = (feas_relic_all & (~relic_can_finish)).float()
            relic_n_all = feas_relic_all.float().sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
            prob_relic_ok = feas_relic_ok / relic_n_all
            prob_relic_dead = feas_relic_dead / relic_n_all
            has_comp_relic_b = (feas_relic_ok.sum(dim=(1, 2)) > 0.5).float()
            has_dead_relic_b = ((feas_relic_dead.sum(dim=(1, 2)) > 0.5) & (has_comp_relic_b < 0.5)).float()
            relic_is_done_b = (total_relic_rev >= 15.5).float()

            # ---- 6. Per-Cell Posterior Probabilities (B, 11, 11, 8) ----
            p_card_cell = (F.conv_transpose2d(prob_card_2x2.unsqueeze(1), self._k2x2).squeeze(1) * hidden).clamp(0.0, 1.0)
            p_pot_cell = (
                (
                    F.conv_transpose2d(prob_pot_3x1.unsqueeze(1), self._k3x1).squeeze(1)
                    + F.conv_transpose2d(prob_pot_2x2.unsqueeze(1), self._k2x2).squeeze(1)
                )
                * hidden
            ).clamp(0.0, 1.0)
            p_relic_ok_cell = (F.conv_transpose2d(prob_relic_ok.unsqueeze(1), self._k4x4).squeeze(1) * hidden).clamp(0.0, 1.0)
            p_relic_dead_cell = (F.conv_transpose2d(prob_relic_dead.unsqueeze(1), self._k4x4).squeeze(1) * hidden).clamp(0.0, 1.0)
            p_gold_cell = (F.conv_transpose2d(prob_gold_1x2.unsqueeze(1), self._k1x2).squeeze(1) * hidden).clamp(0.0, 1.0)

            # Mark revealed cells as ALREADY-COMPLETE vs STILL-INCOMPLETE completable good item
            slot_comp_map = (
                (card_is_comp_k + pot_is_comp_k + gold_is_comp_k).clamp(0.0, 1.0)[:, :, None, None] * item_rev
            ).sum(dim=1)
            comp_good_rev = (slot_comp_map + relic_rev * relic_is_done_b[:, None, None]).clamp(0.0, 1.0)
            slot_incomp_map = (
                (card_is_incomp_k + pot_is_incomp_k).clamp(0.0, 1.0)[:, :, None, None] * item_rev
            ).sum(dim=1)
            incomp_good_rev = (slot_incomp_map + relic_rev * has_comp_relic_b[:, None, None]).clamp(0.0, 1.0)
            safe_hi_val_hid = (p_card_cell + p_pot_cell + p_relic_ok_cell).clamp(0.0, 1.0) * (1.0 - p_curse_cell)

            cell_grid = torch.stack(
                [
                    p_card_cell,
                    p_pot_cell,
                    p_relic_ok_cell,
                    p_relic_dead_cell,
                    p_gold_cell,
                    comp_good_rev,
                    incomp_good_rev,
                    safe_hi_val_hid,
                ],
                dim=-1,
            )  # (B, 11, 11, 8)
            cell_feat = (
                cell_grid.reshape(B * CRYSTAL_GRID_CELLS, N_CELL_V2_FEATS)[flat_cell_idx]
                * cell_active_f.unsqueeze(1)
            )

            # ---- 7. Exact Vectorized Action Completion, Progress & Surgical Small Features ----
            exp_card_comp, exp_card_prog, _ = _rect_action_eval(hidden, prob_card_2x2, self._mask_2x2, 2, 2)
            exp_p3_comp, exp_p3_prog, _ = _rect_action_eval(hidden, prob_pot_3x1, self._mask_3x1, 3, 1)
            exp_p2_comp, exp_p2_prog, _ = _rect_action_eval(hidden, prob_pot_2x2, self._mask_2x2, 2, 2)
            exp_pot_comp = exp_p3_comp + exp_p2_comp
            exp_pot_prog = exp_p3_prog + exp_p2_prog
            exp_rel_comp, exp_rel_prog, _ = _rect_action_eval(hidden, prob_relic_ok, self._mask_4x4, 4, 4)
            _, _, exp_dead_rel_hit = _rect_action_eval(hidden, prob_relic_dead, self._mask_4x4, 4, 4)
            exp_gold_comp, _, _ = _rect_action_eval(hidden, prob_gold_1x2, self._mask_1x2, 1, 2)

            # Expected good hidden cells hit (Small = cell val, Big = 3x3 sum)
            p_good_hi_cell = (p_card_cell + p_pot_cell + p_relic_ok_cell).clamp(0.0, 2.0)
            p_good_3x3 = F.conv2d(p_good_hi_cell.unsqueeze(1), self._k3x3, padding=1).squeeze(1)
            exp_good_cells_grid = torch.stack([p_good_hi_cell, p_good_3x3], dim=-1)  # (B, 11, 11, 2)

            hidden_3x3 = F.conv2d(hidden.unsqueeze(1), self._k3x3, padding=1).squeeze(1)
            n_hid_grid = torch.stack([hidden, hidden_3x3], dim=-1)  # (B, 11, 11, 2)

            exp_good_comp_tot = exp_card_comp + exp_pot_comp + exp_rel_comp
            def_comp_good = (
                (exp_card_comp >= 0.999) | (exp_pot_comp >= 0.999) | (exp_rel_comp >= 0.999)
            ).float()
            prog_incomp_good = (exp_card_prog + exp_pot_prog + exp_rel_prog).clamp(0.0, 2.0)
            safe_comp_good = (exp_good_comp_tot * (1.0 - p_comp_curse)).clamp(0.0, 3.0)
            safe_prog_good = (prog_incomp_good * (1.0 - p_comp_curse)).clamp(0.0, 2.0)

            # Surgical Small Advantage: Small(y, x) safely finishes a good item while Big(y, x) risks Curse!
            big_p_comp_curse = p_comp_curse[..., 1]           # (B, 11, 11)
            small_safe_comp = safe_comp_good[..., 0]          # (B, 11, 11)
            small_p_comp_curse = p_comp_curse[..., 0]         # (B, 11, 11)
            small_exp_good_cells = exp_good_cells_grid[..., 0]

            surg_small_adv_0 = (
                ((small_safe_comp > 0.01) & (big_p_comp_curse > 0.01) & (small_p_comp_curse < 0.01)).float()
                * small_safe_comp
            )
            surg_small_adv_grid = torch.stack([surg_small_adv_0, torch.zeros_like(surg_small_adv_0)], dim=-1)

            surg_small_any_0 = (
                (small_exp_good_cells > 0.01) & (big_p_comp_curse > 0.01) & (small_p_comp_curse < 0.01)
            ).float()
            surg_small_any_grid = torch.stack([surg_small_any_0, torch.zeros_like(surg_small_any_0)], dim=-1)

            curse_blocked_big_1 = (
                (big_p_comp_curse > 0.01) & (small_safe_comp > 0.01) & (small_p_comp_curse < 0.01)
            ).float()
            curse_blocked_big_grid = torch.stack([torch.zeros_like(curse_blocked_big_1), curse_blocked_big_1], dim=-1)

            hits_dead_relic_only = ((exp_dead_rel_hit > 0.01) & (exp_good_cells_grid < 0.01)).float()
            div_eq_1_b = ((divinations_b >= 0.5) & (divinations_b <= 1.5)).float()
            last_div_finish = div_eq_1_b[:, None, None, None] * safe_comp_good
            overlap_justified = ((n_hid_grid < 8.5) & (safe_comp_good > 0.25)).float()
            pot_empty_finish = exp_pot_comp * has_empty_pot_b[:, None, None, None]

            act_spatial_grid = torch.stack(
                [
                    exp_card_comp.clamp(0.0, 3.0),
                    exp_pot_comp.clamp(0.0, 3.0),
                    exp_rel_comp.clamp(0.0, 2.0),
                    exp_gold_comp.clamp(0.0, 2.0),
                    def_comp_good,
                    prog_incomp_good,
                    (exp_good_cells_grid / 4.0).clamp(0.0, 2.0),
                    safe_comp_good,
                    safe_prog_good,
                    surg_small_adv_grid,
                    surg_small_any_grid,
                    curse_blocked_big_grid,
                    hits_dead_relic_only,
                    last_div_finish,
                    overlap_justified,
                    pot_empty_finish.clamp(0.0, 3.0),
                ],
                dim=-1,
            )  # (B, 11, 11, 2, 16)

            # Map Verb.CRYSTAL_CLICK action rows -> (b, cy, cx, tool_idx)
            tok_cell_dst = torch.where(cell_active, dest, BT + 1 + sink_off_m)
            cell_active_i32 = cell_active.to(torch.int32)
            tok_cell_vals = torch.stack(
                [cell_active_i32, cy_safe.to(torch.int32) * cell_active_i32, cx_safe.to(torch.int32) * cell_active_i32],
                dim=1,
            )
            tok_cell_info = torch.zeros((BT + 1 + sink, 3), device=dev, dtype=torch.int32).index_add(
                0, tok_cell_dst, tok_cell_vals
            )[: BT + 1].long()

            is_act = (types == int(Ent.ACTION)) & (dest >= a0) & (dest < N)
            is_act_i32 = is_act.to(torch.int32)
            pa_dst = torch.where(is_act, dest - a0, BA + sink_off_m)
            pa_vals = torch.stack(
                [
                    raw[:, self._a_verb].to(torch.int32) * is_act_i32,
                    raw[:, self._a_aux].to(torch.int32) * is_act_i32,
                    rel[:, 0].to(torch.int32) * is_act_i32,
                ],
                dim=1,
            )
            pa_info = torch.zeros((BA + sink, 3), device=dev, dtype=torch.int32).index_add(0, pa_dst, pa_vals)[:BA].long()
            pa_verb = pa_info[:, 0]
            pa_aux = pa_info[:, 1]
            pa_src = pa_info[:, 2]

            b_pa = torch.arange(BA, device=dev, dtype=torch.long) // A
            src_ok = (pa_src >= 0) & (pa_src < BT)
            src_info = tok_cell_info[torch.where(src_ok, pa_src, BT)]
            src_is_cell = src_info[:, 0] > 0
            src_cy = src_info[:, 1].clamp(0, CRYSTAL_GRID_H - 1)
            src_cx = src_info[:, 2].clamp(0, CRYSTAL_GRID_W - 1)
            is_cclick = (pa_verb == int(Verb.CRYSTAL_CLICK)) & is_crystal[b_pa] & src_is_cell

            if self._id_big_tool > 0:
                is_big = pa_aux == self._id_big_tool
            else:
                sink_ba_off = torch.arange(BA, device=dev, dtype=torch.long) & (sink - 1)
                cc_b_dst = torch.where(is_cclick, b_pa, B + sink_ba_off)
                pa_aux_i32 = pa_aux.to(torch.int32)
                aux_min = torch.full((B + sink,), 1 << 20, device=dev, dtype=torch.int32).scatter_reduce(
                    0, cc_b_dst, torch.where(is_cclick, pa_aux_i32, 1 << 20), reduce="amin", include_self=True
                )[:B].long()
                aux_max = torch.full((B + sink,), -1, device=dev, dtype=torch.int32).scatter_reduce(
                    0, cc_b_dst, torch.where(is_cclick, pa_aux_i32, -1), reduce="amax", include_self=True
                )[:B].long()
                is_big = torch.where(aux_max[b_pa] > aux_min[b_pa], pa_aux == aux_max[b_pa], pa_aux >= 3)

            tool_idx = is_big.long()
            flat_act_idx = (b_pa * CRYSTAL_GRID_CELLS + src_cy * CRYSTAL_GRID_W + src_cx) * 2 + tool_idx
            act_feat = (
                act_spatial_grid.reshape(B * CRYSTAL_GRID_CELLS * 2, N_ACT_V2_FEATS)[flat_act_idx]
                * is_cclick.float().unsqueeze(1)
            )

            # ---- 8. Per-Global Summary (B, 8) ----
            # Only consider legal hidden click centers when summarizing max_safe_complete & surgical Small
            hid_mask_b = hidden.unsqueeze(-1)  # (B, 11, 11, 1)
            max_safe_comp_b = (safe_comp_good * hid_mask_b).amax(dim=(1, 2, 3))
            has_surg_small_b = ((surg_small_adv_0 * hidden).amax(dim=(1, 2)) > 0.01).float()
            n_incomp_cards_b = card_is_incomp_k.sum(dim=1)
            n_incomp_pots_b = pot_is_incomp_k.sum(dim=1)
            n_comp_good_b = (card_is_comp_k.sum(dim=1) + pot_is_comp_k.sum(dim=1) + gold_is_comp_k.sum(dim=1) + relic_is_done_b)

            g_feat = torch.stack(
                [
                    (n_incomp_cards_b / 3.0).clamp(0.0, 2.0),
                    (n_incomp_pots_b / 3.0).clamp(0.0, 2.0),
                    has_comp_relic_b,
                    has_dead_relic_b,
                    max_safe_comp_b.clamp(0.0, 3.0),
                    has_surg_small_b,
                    (n_comp_good_b / 6.0).clamp(0.0, 2.0),
                    div_eq_1_b,
                ],
                dim=1,
            ) * is_crystal_f.unsqueeze(1)

            return cell_feat, act_feat, g_feat

    def project_features(
        self,
        cell_feat: Tensor,
        act_feat: Tensor,
        g_feat: Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable projection of pre-extracted CrystalMechV2 features into ``out_dtype``."""
        cell_delta = F.linear(cell_feat.to(out_dtype), self.cell_in.weight.to(out_dtype))
        act_delta = F.linear(act_feat.to(out_dtype), self.act_in.weight.to(out_dtype))
        g_post_delta = F.linear(g_feat.to(out_dtype), self.global_post.weight.to(out_dtype))
        return cell_delta, act_delta, g_post_delta

    def forward(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        A: int,
        a0: int,
        N: int,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(cell_delta (M, d), act_delta (B*A, d), g_post_delta (B, d))`` in ``out_dtype``."""
        cell_feat, act_feat, g_feat = self.extract_features(types, raw, rel, dest, B, T, A, a0, N)
        return self.project_features(cell_feat, act_feat, g_feat, out_dtype)
