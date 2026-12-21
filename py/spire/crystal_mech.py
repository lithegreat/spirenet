"""Zero-initialized pure-Python Crystal Sphere Mechanism Module (``model.crystal_mech = True``).

Addresses the bare-model self-learning bottleneck on ``Kind.CRYSTAL`` (Crystal Sphere minigame)
decisions with 100% public information and ZERO C#/Host/Protocol/Tokenizer wire-format changes:

1. **100% Public-Only 2D Board Reconstruction**:
   Rebuilds dense ``(B, 11, 11)`` public grids (``hidden``, ``curse_rev``, ``good_rev``,
   ``empty_rev``, ``present``) strictly from ``Ent.CELL`` rows where ``CellCol.HIDDEN == 0``
   (never reading ``ITEM_TYPE`` / ``ITEM_GOOD`` / ``ITEM_IDX`` on hidden cells).
2. **Exact Public ``2x2`` Curse Placement Inference**:
   ``CrystalSphereCurse`` is always an axis-aligned ``2x2`` square. Evaluates all ``10x10``
   candidate ``2x2`` squares ``S(ty, tx)`` for public feasibility (containing all ``1..3``
   revealed Curse cells, zero non-Curse revealed cells, and all 4 cells present on the grid)
   and derives exact posterior per-cell probabilities ``p_curse_cell`` plus exact vectorized
   16-offset ``p_complete_curse``, ``definite_complete_curse``, and ``p_hit_curse_hidden`` for
   both ``Small`` (1x1) and ``Big`` (3x3) tools — zero approximations.
3. **Zero-Init Residual Injection (Exact ``0.0`` Step-0 Parity)**:
   - ``cell_in: Linear(6, d_model, bias=False)`` added onto ``Ent.CELL`` embeddings before the
     Transformer.
   - ``act_in: Linear(10, d_model, bias=False)`` added directly onto action representations ``a``
     (before ``act_score(a)``) strictly for ``Verb.CRYSTAL_CLICK`` rows on ``Kind.CRYSTAL`` frames.
   - ``global_post: Linear(6, d_model, bias=False)`` added onto the post-block ``GLOBAL`` token
     so the value/aux heads see exact board progress.
   All outputs are strictly masked to ``0.0`` on non-``CRYSTAL`` frames (zero drift and zero
   gradient on non-``CRYSTAL`` frames).
4. **Static Shapes, Zero ``.item()``, Zero Data-Dependent Branches**:
   ``torch.compile(fullgraph=True)`` and CUDA Graph safe; ``22 * d_model`` parameters
   (``8,448`` on 19M ``d_model=384``, ``4,928`` on 4M ``d_model=224``).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import ActionCol, CellCol, G, Kind, Verb
from .tokenize import Ent, TokenLayout
from .vocab import Catalog, Vocab

# --------------------------------------------------------------------------- dimensions & feature indices

CRYSTAL_GRID_H = 11
CRYSTAL_GRID_W = 11
CRYSTAL_GRID_CELLS = CRYSTAL_GRID_H * CRYSTAL_GRID_W  # 121
N_SQ_H = CRYSTAL_GRID_H - 1  # 10
N_SQ_W = CRYSTAL_GRID_W - 1  # 10

N_CELL_FEATS = 6
N_ACT_FEATS = 10
N_GLOBAL_FEATS = 6

# Per-cell feature indices (6)
CF_P_CURSE = 0
CF_PARTIAL_CURSE_HIDDEN = 1
CF_GOOD_ORTHO_HIDDEN = 2
CF_GOOD_DIAG_HIDDEN = 3
CF_HIDDEN_3X3_NORM = 4
CF_BORDER_OR_CLEARED_ADJ = 5

# Per-action feature indices (10)
AF_N_HIDDEN_CLEARED = 0
AF_P_COMPLETE_CURSE = 1
AF_DEFINITE_COMPLETE_CURSE = 2
AF_P_HIT_CURSE_HIDDEN = 3
AF_EXP_CURSE_CELLS_HIT = 4
AF_N_GOOD_ORTHO_HIDDEN = 5
AF_N_GOOD_DIAG_HIDDEN = 6
AF_HAS_PARTIAL_CURSE = 7
AF_IS_BIG_TOOL = 8
AF_DIVINATIONS_NORM = 9

# Per-global feature indices (6)
GF_HAS_PARTIAL_CURSE = 0
GF_TOTAL_CURSE_REV = 1
GF_N_FEASIBLE = 2
GF_FRAC_HIDDEN = 3
GF_N_GOOD_REV = 4
GF_DIVINATIONS_NORM = 5


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


def _build_tool_corner_mask() -> Tensor:
    """Build ``(2, 16, 4)`` binary mask of which corners of 2x2 square ``S(cy+dy, cx+dx)`` fall in tool footprint.

    - Tool axis: ``0 = Small (1x1)``, ``1 = Big (3x3)``.
    - Offset axis ``k = iy * 4 + ix`` with ``dy = iy - 2 in {-2, -1, 0, 1}``, ``dx = ix - 2 in {-2, -1, 0, 1}``.
    - Corner axis ``c = oy * 2 + ox`` with ``oy in {0, 1}``, ``ox in {0, 1}`` -> relative cell ``(dy + oy, dx + ox)``.
    """
    mask = torch.zeros((2, 16, 4), dtype=torch.float32)
    for iy in range(4):
        dy = iy - 2
        for ix in range(4):
            dx = ix - 2
            k = iy * 4 + ix
            for oy in range(2):
                ry = dy + oy
                for ox in range(2):
                    rx = dx + ox
                    c = oy * 2 + ox
                    if ry == 0 and rx == 0:
                        mask[0, k, c] = 1.0  # Small (1x1)
                    if -1 <= ry <= 1 and -1 <= rx <= 1:
                        mask[1, k, c] = 1.0  # Big (3x3)
    return mask


def crystal_mech_init(d_model: int, init_std: float = 0.02) -> dict[str, Tensor]:
    """Deterministic zero-initialized parameter tensors for :class:`CrystalMechModule`."""
    del init_std
    return {
        "cell_in.weight": torch.zeros(d_model, N_CELL_FEATS),
        "act_in.weight": torch.zeros(d_model, N_ACT_FEATS),
        "global_post.weight": torch.zeros(d_model, N_GLOBAL_FEATS),
    }


# --------------------------------------------------------------------------- module


class CrystalMechModule(nn.Module):
    """Zero-initialized pure-Python Crystal Sphere geometric encoder attached to :class:`~spire.model.SpireNet`.

    Adds 3 bias-free zero-initialized linear projections:
      - ``cell_in(6 -> d_model)`` on ``Ent.CELL`` tokens before the Transformer
      - ``act_in(10 -> d_model)`` on ``Verb.CRYSTAL_CLICK`` action representations before ``act_score``
      - ``global_post(6 -> d_model)`` on post-block ``Ent.GLOBAL`` token
    """

    zero_init_param_names: tuple[str, ...] = (
        "cell_in.weight",
        "act_in.weight",
        "global_post.weight",
    )

    _k2: Tensor
    _k2_g3: Tensor
    _k3_g4: Tensor
    _k_adj_g4: Tensor
    _tool_corner_mask: Tensor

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
        self.d_model = d_model
        v = vocab if vocab is not None else (None if catalog is None else catalog.vocab)

        # Vocab IDs (gracefully -1 when catalog/vocab is unavailable; public fallback handles both)
        self._id_curse = _opt_id(v, "enum:CrystalSphereItemType", "Curse")
        self._id_big_tool = _opt_id(v, "enum:CrystalSphereToolType", "Big")
        self._id_small_tool = _opt_id(v, "enum:CrystalSphereToolType", "Small")

        # Raw slot indices from TokenLayout (zero tokenizer changes)
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._d_divinations = layout.slot(Ent.DECISION, G.CRYSTAL_DIVINATIONS)
        self._cell_x = layout.slot(Ent.CELL, CellCol.X)
        self._cell_y = layout.slot(Ent.CELL, CellCol.Y)
        self._cell_hidden = layout.slot(Ent.CELL, CellCol.HIDDEN)
        self._cell_item_type = layout.slot(Ent.CELL, CellCol.ITEM_TYPE)
        self._cell_item_good = layout.slot(Ent.CELL, CellCol.ITEM_GOOD)
        self._a_verb = layout.slot(Ent.ACTION, ActionCol.VERB)
        self._a_aux = layout.slot(Ent.ACTION, ActionCol.AUX)

        # Static convolution kernels & exact 16-offset 2x2-vs-tool overlap masks (non-persistent buffers)
        k2 = torch.ones((1, 1, 2, 2), dtype=torch.float32)
        k2_g3 = torch.ones((3, 1, 2, 2), dtype=torch.float32)
        k3_g4 = torch.ones((4, 1, 3, 3), dtype=torch.float32)
        k_ortho = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]], dtype=torch.float32)
        k_diag = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]], dtype=torch.float32)
        k_adj_g4 = torch.stack([k_ortho, k_diag, k_ortho, k_ortho], dim=0)  # (4, 1, 3, 3)

        self.register_buffer("_k2", k2, persistent=False)
        self.register_buffer("_k2_g3", k2_g3, persistent=False)
        self.register_buffer("_k3_g4", k3_g4, persistent=False)
        self.register_buffer("_k_adj_g4", k_adj_g4, persistent=False)
        self.register_buffer("_tool_corner_mask", _build_tool_corner_mask(), persistent=False)

        # 3 bias-free zero-initialized linear output projections (exact 0.0 Step-0 diff, full 1.0x Step-1 grads)
        self.cell_in = nn.Linear(N_CELL_FEATS, d_model, bias=False)
        self.act_in = nn.Linear(N_ACT_FEATS, d_model, bias=False)
        self.global_post = nn.Linear(N_GLOBAL_FEATS, d_model, bias=False)
        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        init = crystal_mech_init(self.d_model, init_std)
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
        """Extract no-grad float32 public features ``(cell_feat (M, 6), act_feat (B*A, 10), g_feat (B, 6))``.

        Static tensor shapes, zero ``.item()``, zero dynamic control flow (``torch.compile(fullgraph=True)``
        and CUDA Graph safe). Strictly ``0.0`` on every non-``Kind.CRYSTAL`` frame.
        """
        with torch.no_grad():
            dev = raw.device
            M = types.shape[0]
            BT = B * T
            BA = B * A

            sink = 256 if dev.type == "cuda" else 1
            ar_m = torch.arange(M, device=dev, dtype=torch.long)
            sink_off_m = ar_m & (sink - 1)

            # ---- 1. Per-batch GLOBAL[KIND] == Kind.CRYSTAL and DECISION[CRYSTAL_DIVINATIONS] ----
            tok_ok = (dest >= 0) & (dest < BT)
            b_tok = (dest // T).clamp(0, max(B - 1, 0))

            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_dec = (types == int(Ent.DECISION)) & tok_ok
            gd_vals = torch.stack(
                [
                    torch.where(is_glob, (raw[:, self._g_kind] == int(Kind.CRYSTAL)).float(), 0.0),
                    torch.where(is_dec, raw[:, self._d_divinations].float(), 0.0),
                ],
                dim=1,
            )
            gd_dst = torch.where(is_glob | is_dec, b_tok, B + sink_off_m)
            gd_b = torch.zeros((B + sink, 2), device=dev, dtype=torch.float32).index_add(0, gd_dst, gd_vals)[:B]
            is_crystal = gd_b[:, 0] > 0.5  # (B,)
            is_crystal_f = is_crystal.float()
            divinations_norm = (gd_b[:, 1].clamp(0.0, 6.0) / 6.0) * is_crystal_f  # (B,)

            # ---- 2. Scatter dense (B, 11, 11) 100% PUBLIC cell grids ----
            cx_raw = raw[:, self._cell_x].long()
            cy_raw = raw[:, self._cell_y].long()
            coord_ok = (cx_raw >= 0) & (cx_raw < CRYSTAL_GRID_W) & (cy_raw >= 0) & (cy_raw < CRYSTAL_GRID_H)
            cell_active = (types == int(Ent.CELL)) & tok_ok & is_crystal[b_tok] & coord_ok
            cx_safe = cx_raw.clamp(0, CRYSTAL_GRID_W - 1)
            cy_safe = cy_raw.clamp(0, CRYSTAL_GRID_H - 1)

            # STRICT PUBLIC-ONLY MASK: never inspect ITEM_TYPE / ITEM_GOOD on hidden cells!
            c_hidden = raw[:, self._cell_hidden] != 0
            c_revealed = ~c_hidden
            c_itype = raw[:, self._cell_item_type].long()
            c_igood = raw[:, self._cell_item_good].long()
            if self._id_curse > 0:
                c_curse = c_revealed & (c_itype == self._id_curse)
            else:
                c_curse = c_revealed & (c_igood == 0)
            c_good = c_revealed & (~c_curse) & (c_igood == 1)
            c_empty = c_revealed & (~c_curse) & (~c_good)

            cell_active_f = cell_active.float()
            cell_grid_vals = torch.stack(
                [
                    c_hidden.float() * cell_active_f,
                    c_curse.float() * cell_active_f,
                    c_good.float() * cell_active_f,
                    c_empty.float() * cell_active_f,
                    cell_active_f,
                ],
                dim=1,
            )  # (M, 5)
            flat_cell_idx = b_tok * CRYSTAL_GRID_CELLS + cy_safe * CRYSTAL_GRID_W + cx_safe
            grid_dst = torch.where(cell_active, flat_cell_idx, B * CRYSTAL_GRID_CELLS + sink_off_m)
            grid_flat = torch.zeros((B * CRYSTAL_GRID_CELLS + sink, 5), device=dev, dtype=torch.float32).index_add(
                0, grid_dst, cell_grid_vals
            )[: B * CRYSTAL_GRID_CELLS].clamp(0.0, 1.0)
            grids = grid_flat.view(B, CRYSTAL_GRID_H, CRYSTAL_GRID_W, 5)
            hidden = grids[..., 0]      # (B, 11, 11)
            curse_rev = grids[..., 1]   # (B, 11, 11)
            good_rev = grids[..., 2]    # (B, 11, 11)
            empty_rev = grids[..., 3]   # (B, 11, 11)
            present = grids[..., 4]     # (B, 11, 11)
            non_curse_rev = (good_rev + empty_rev).clamp(0.0, 1.0)
            revealed = (present * (1.0 - hidden)).clamp(0.0, 1.0)

            # ---- 3. Exact public 2x2 Curse placement inference over all 10x10 candidate squares ----
            total_curse_rev = curse_rev.sum(dim=(1, 2))  # (B,)
            sq_in = torch.stack([curse_rev, non_curse_rev, present], dim=1)  # (B, 3, 11, 11)
            sq_sums = F.conv2d(sq_in, self._k2_g3, groups=3)  # (B, 3, 10, 10)
            sq_curse_rev = sq_sums[:, 0]
            sq_non_curse_rev = sq_sums[:, 1]
            sq_present = sq_sums[:, 2]

            in_partial_range = (total_curse_rev >= 0.5) & (total_curse_rev <= 3.5) & is_crystal
            feasible_sq = (
                in_partial_range[:, None, None]
                & (sq_curse_rev > total_curse_rev[:, None, None] - 0.5)
                & (sq_non_curse_rev < 0.5)
                & (sq_present > 3.5)
            ).float()  # (B, 10, 10)

            n_feasible_raw = feasible_sq.sum(dim=(1, 2))  # (B,)
            n_feasible = n_feasible_raw.clamp_min(1.0)
            has_partial_curse = (in_partial_range & (n_feasible_raw > 0.5)).float()  # (B,)
            feasible_prob = feasible_sq / n_feasible[:, None, None]  # (B, 10, 10)

            # Exact public probability each hidden cell belongs to the partial 2x2 Curse
            p_curse_cell = (
                F.conv_transpose2d(feasible_prob.unsqueeze(1), self._k2).squeeze(1) * hidden
            ).clamp(0.0, 1.0)  # (B, 11, 11)

            # ---- 4. Exact 16-offset vectorized p_complete_curse & p_hit_curse_hidden for Small & Big ----
            # Corners of 2x2 square S(ty, tx): c=0:(0,0), c=1:(0,1), c=2:(1,0), c=3:(1,1)
            sq_h4 = torch.stack(
                [
                    hidden[:, 0:N_SQ_H, 0:N_SQ_W],
                    hidden[:, 0:N_SQ_H, 1:CRYSTAL_GRID_W],
                    hidden[:, 1:CRYSTAL_GRID_H, 0:N_SQ_W],
                    hidden[:, 1:CRYSTAL_GRID_H, 1:CRYSTAL_GRID_W],
                ],
                dim=1,
            )  # (B, 4, 10, 10)
            sq_h4_pad = F.pad(sq_h4, (2, 2, 2, 2))  # (B, 4, 14, 14)
            # Window iy in 0..3 (dy = iy - 2), ix in 0..3 (dx = ix - 2) -> ty = cy + dy, tx = cx + dx
            h_win = (
                sq_h4_pad.unfold(2, 4, 1)
                .unfold(3, 4, 1)
                .permute(0, 2, 3, 4, 5, 1)
                .reshape(B, CRYSTAL_GRID_H, CRYSTAL_GRID_W, 16, 4)
            )
            prob_pad = F.pad(feasible_prob, (2, 2, 2, 2))  # (B, 14, 14)
            prob_win = (
                prob_pad.unfold(1, 4, 1)
                .unfold(2, 4, 1)
                .reshape(B, CRYSTAL_GRID_H, CRYSTAL_GRID_W, 16)
            )

            # covered: (B, 11, 11, 2, 16) — hidden cells of S(cy+dy, cx+dx) covered by Small(0) / Big(1) at (cy, cx)
            covered = (h_win.unsqueeze(3) * self._tool_corner_mask.view(1, 1, 1, 2, 16, 4)).sum(dim=-1)
            sq_h_tot = h_win.sum(dim=-1).unsqueeze(3)  # (B, 11, 11, 1, 16)
            uncovered = sq_h_tot - covered
            comp_mask = ((covered > 0.5) & (uncovered < 0.5)).float()
            hit_mask = (covered > 0.5).float()

            p_complete_grid = (prob_win.unsqueeze(3) * comp_mask).sum(dim=-1).clamp(0.0, 1.0)  # (B, 11, 11, 2)
            definite_complete_grid = (p_complete_grid >= 0.999).float()                        # (B, 11, 11, 2)
            p_hit_grid = (prob_win.unsqueeze(3) * hit_mask).sum(dim=-1).clamp(0.0, 1.0)        # (B, 11, 11, 2)

            # ---- 5. Adjacency & 3x3 neighborhood convolutions ----
            adj_in = torch.stack([good_rev, good_rev, present, revealed], dim=1)  # (B, 4, 11, 11)
            adj_out = F.conv2d(adj_in, self._k_adj_g4, padding=1, groups=4)       # (B, 4, 11, 11)
            good_ortho_adj = (adj_out[:, 0] > 0.5).float()
            good_diag_adj = (adj_out[:, 1] > 0.5).float()
            present_ortho_cnt = adj_out[:, 2]
            revealed_ortho_cnt = adj_out[:, 3]

            good_ortho_hidden = good_ortho_adj * hidden
            good_diag_hidden = good_diag_adj * hidden
            is_border_or_cleared_adj = (
                ((present_ortho_cnt < 3.5) | (revealed_ortho_cnt > 0.5)).float()
                * present
                * is_crystal_f[:, None, None]
            )

            nb3_in = torch.stack([hidden, p_curse_cell, good_ortho_hidden, good_diag_hidden], dim=1)  # (B, 4, 11, 11)
            nb3_out = F.conv2d(nb3_in, self._k3_g4, padding=1, groups=4)                              # (B, 4, 11, 11)
            hidden_3x3 = nb3_out[:, 0]
            p_curse_3x3 = nb3_out[:, 1]
            good_ortho_3x3 = nb3_out[:, 2]
            good_diag_3x3 = nb3_out[:, 3]

            # ---- 6. Per-cell features (M, 6) gathered onto Ent.CELL tokens ----
            cell_grid = torch.stack(
                [
                    p_curse_cell,
                    has_partial_curse[:, None, None] * hidden,
                    good_ortho_hidden,
                    good_diag_hidden,
                    hidden_3x3 / 9.0,
                    is_border_or_cleared_adj,
                ],
                dim=-1,
            )  # (B, 11, 11, 6)
            cell_feat = (
                cell_grid.reshape(B * CRYSTAL_GRID_CELLS, N_CELL_FEATS)[flat_cell_idx]
                * cell_active_f.unsqueeze(1)
            )  # (M, 6)

            # ---- 7. Per-action features (B*A, 10) for Verb.CRYSTAL_CLICK on Kind.CRYSTAL ----
            # Map each padded token 0..BT-1 -> (is_active_cell, cy, cx); row BT is strictly (0, 0, 0)
            tok_cell_dst = torch.where(cell_active, dest, BT + 1 + sink_off_m)
            cell_active_i32 = cell_active.to(torch.int32)
            tok_cell_vals = torch.stack(
                [cell_active_i32, cy_safe.to(torch.int32) * cell_active_i32, cx_safe.to(torch.int32) * cell_active_i32],
                dim=1,
            )
            tok_cell_info = torch.zeros((BT + 1 + sink, 3), device=dev, dtype=torch.int32).index_add(
                0, tok_cell_dst, tok_cell_vals
            )[: BT + 1].long()

            # Scatter unpadded action rows -> padded action layout 0..BA-1: (verb, aux, src_tok)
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
            src_idx = torch.where(src_ok, pa_src, BT)
            src_info = tok_cell_info[src_idx]
            src_is_cell = src_info[:, 0] > 0
            src_cy = src_info[:, 1].clamp(0, CRYSTAL_GRID_H - 1)
            src_cx = src_info[:, 2].clamp(0, CRYSTAL_GRID_W - 1)

            is_cclick = (pa_verb == int(Verb.CRYSTAL_CLICK)) & is_crystal[b_pa] & src_is_cell

            if self._id_big_tool > 0:
                is_big = pa_aux == self._id_big_tool
            else:
                # Fallback when constructed with catalog=None and vocab=None: Big > Small in every vocab
                sink_ba_off = torch.arange(BA, device=dev, dtype=torch.long) & (sink - 1)
                cc_b_dst = torch.where(is_cclick, b_pa, B + sink_ba_off)
                pa_aux_i32 = pa_aux.to(torch.int32)
                aux_min = torch.full((B + sink,), 1 << 20, device=dev, dtype=torch.int32).scatter_reduce(
                    0, cc_b_dst, torch.where(is_cclick, pa_aux_i32, 1 << 20), reduce="amin", include_self=True
                )[:B].long()
                aux_max = torch.full((B + sink,), -1, device=dev, dtype=torch.int32).scatter_reduce(
                    0, cc_b_dst, torch.where(is_cclick, pa_aux_i32, -1), reduce="amax", include_self=True
                )[:B].long()
                has_both_tools = aux_max[b_pa] > aux_min[b_pa]
                is_big = torch.where(has_both_tools, pa_aux == aux_max[b_pa], pa_aux >= 3)

            tool_idx = is_big.long()  # 0 = Small, 1 = Big

            # Stack 7 spatial action grids: (B, 11, 11, 2, 7)
            n_hidden_grid = torch.stack([hidden, hidden_3x3], dim=-1) / 9.0
            exp_curse_grid = torch.stack([p_curse_cell, p_curse_3x3], dim=-1) / 3.0
            good_ortho_grid = torch.stack([good_ortho_hidden, good_ortho_3x3], dim=-1) / 4.0
            good_diag_grid = torch.stack([good_diag_hidden, good_diag_3x3], dim=-1) / 4.0

            act_spatial_grid = torch.stack(
                [
                    n_hidden_grid,          # 0: n_hidden_cleared / 9.0
                    p_complete_grid,        # 1: p_complete_curse
                    definite_complete_grid, # 2: definite_complete_curse
                    p_hit_grid,             # 3: p_hit_curse_hidden
                    exp_curse_grid,         # 4: exp_curse_cells_hit / 3.0
                    good_ortho_grid,        # 5: n_good_ortho_hidden / 4.0
                    good_diag_grid,         # 6: n_good_diag_hidden / 4.0
                ],
                dim=-1,
            )  # (B, 11, 11, 2, 7)
            flat_act_idx = (b_pa * CRYSTAL_GRID_CELLS + src_cy * CRYSTAL_GRID_W + src_cx) * 2 + tool_idx
            act_spatial = act_spatial_grid.reshape(B * CRYSTAL_GRID_CELLS * 2, 7)[flat_act_idx]  # (BA, 7)
            act_scalar = torch.stack(
                [
                    has_partial_curse[b_pa], # 7: has_partial_curse
                    tool_idx.float(),        # 8: is_big_tool
                    divinations_norm[b_pa],  # 9: divinations_norm
                ],
                dim=1,
            )  # (BA, 3)
            act_feat = torch.cat([act_spatial, act_scalar], dim=1) * is_cclick.float().unsqueeze(1)  # (BA, 10)

            # ---- 8. Per-global summary features (B, 6) for post-block GLOBAL token ----
            total_present = present.sum(dim=(1, 2)).clamp_min(1.0)
            frac_hidden = hidden.sum(dim=(1, 2)) / total_present
            n_good_rev = good_rev.sum(dim=(1, 2))
            g_feat = torch.stack(
                [
                    has_partial_curse,      # 0: has_partial_curse
                    total_curse_rev / 4.0,  # 1: total_curse_rev / 4
                    n_feasible_raw / 4.0,   # 2: n_feasible / 4
                    frac_hidden,            # 3: frac_hidden
                    n_good_rev / 12.0,      # 4: n_good_rev / 12
                    divinations_norm,       # 5: divinations_norm
                ],
                dim=1,
            ) * is_crystal_f.unsqueeze(1)  # (B, 6)

            return cell_feat, act_feat, g_feat

    def project_features(
        self,
        cell_feat: Tensor,
        act_feat: Tensor,
        g_feat: Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable projection of pre-extracted CrystalMech features into ``out_dtype``."""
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
