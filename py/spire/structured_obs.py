"""Zero-initialized Structured Obs encoder (``model.structured_obs``).

Closes three verified representation blind spots from the 2026-11-28 ceiling audit with exact 0.0
step-0 parity on migrated checkpoints (4M without Mechs and 19M with RelicMech/ClassMech/TacticalMech):

1. **AoE / Multi-Target Per-Enemy Preview Binding** (``representation/report.md`` §3):
   Unmatched per-target ``Ent.VAR`` rows (owner = ``CARDS``, ``target_row >= 0``, no matching single-target
   ``ACTION``) carry ``rel[1] = target_creature_tok_idx``. Computes bidirectional zero-init residuals
   ``(source_card_emb, var_emb) -> target_creature_tok`` and ``(target_creature_emb, var_emb) -> source_card_tok``.
2. **FORECAST Hierarchical ``(Enemy, AheadStep, CandidateMove)`` Grouping** (``representation/report.md`` §2):
   Ingests ``CAND``, ``MOVE_ORD``, ``SHOWN_ORD`` on ``Ent.FORECAST`` kids. Aggregates intents inside each
   ``(enemy, ahead, cand)`` first (order-invariant sum, never embedding ``CAND`` or ``IDX``), passes the
   candidate move through a LayerNorm + MLP with ``MOVE_ORD`` / ``SHOWN_ORD`` embeddings, weights each
   candidate ONCE by ``PROB``, and pools onto the enemy token through a zero-init projection.
   Exact invariance to pure candidate relabeling (``cand 0 <-> cand 1``) and intra-candidate row shuffling.
3. **``STRUCT_REF`` Table 20 Encoder** (``STRUCTURED_OBS_CONTRACT.md``):
   Encodes ``Ent.STRUCT_REF`` kid rows (``OptionRewardCardType``, ``OptionCharacter``, ``RelicCharacter``,
   ``PowerCard``, ``RelicStoredCard``, plus Calc4 ``EventLoseRelic`` and ``EventGainRelic``) using existing
   vocab/static/enchantment embeddings + role/upgrade/count features, pooling via zero-init projections onto
   the owning entity (``OPTION`` / ``RELIC`` token, or ``POWER`` kid BEFORE ``phi_kid`` pools the power onto
   its creature!) and onto the sample's ``GLOBAL`` token.

All operations use static padded tensor shapes (NO Python loops, NO ``.item()``, NO dynamic ``torch.unique``)
so forward/backward work identically under eager CPU/CUDA, ``torch.compile``, and CUDA graphs.
"""
from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import ForecastCol, StructRefCol, StructRefRole
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout

STRUCTURED_OBS_INIT_SEED = 0x5354524F  # "STRO"
N_SR_ROLES = 8  # 0 pad, 1..5 base StructRefRole, 6..7 Calc4 EventLoseRelic/EventGainRelic
SR_ROLE_EMB_KEY = "structured_obs.sr_role_emb.weight"
N_SR_CARD_TYPES = 32  # enum:CardType vocab ids (9 in v0.114.0, 8 in synthetic)
N_FC_ORD_BUCKETS = 33  # 0 = missing (-1), 1..32 = ordinal 0..31
D_ORD_EMB = 16
D_ROLE_EMB = 16
FC_INTENT_NUMS = 17
FC_CAND_SCALARS = 14
SR_NUMS = 6
FC_SLOTS_PER_ENEMY = 14  # 2 ahead steps x 7 cand buckets (0..5 + unknown=6)
_SO_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on masked-out rows)


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _take_safe(src: Tensor, idx: Tensor, valid: Tensor) -> Tensor:
    alt = torch.arange(idx.shape[0], device=idx.device) % src.shape[0]
    return src[torch.where(valid, idx, alt)] * valid.unsqueeze(-1).to(src.dtype)


def _take_tbl_or_zero_row(table: Tensor, idx: Tensor, valid_id: Tensor, active: Tensor) -> Tensor:
    """Exact equivalent of ``table[torch.where(valid_id, idx, 0)]`` on ``active`` rows (preserving ``table[0]``
    reads and gradients even if ``table[0] != 0``), while spreading inactive rows across distinct indices."""
    alt = torch.arange(idx.shape[0], device=idx.device) % table.shape[0]
    eff_idx = torch.where(active, torch.where(valid_id, idx, 0), alt)
    return table[eff_idx] * active.unsqueeze(-1).to(table.dtype)


class StructuredObsModule(nn.Module):
    """Zero-initialized structured observation residual module attached to :class:`~spire.model.SpireNet`."""

    def __init__(self, layout: TokenLayout, d_model: int, d_id: int, init_std: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_id = d_id
        self.has_forecast = layout.forecast

        # --- Vocab / static layout offsets (non-persistent integer attributes) ---
        self._char_off, self._char_rows = layout.regions["character"]
        self._card_off, self._card_rows = layout.regions["card"]
        self._relic_off, self._relic_rows = layout.regions["relic"]
        self._ench_off, self._ench_rows = layout.regions["enchantment"]
        self._card_st_off, self._card_st_rows, self._card_levels = layout.static["card"]
        self._relic_st_off, self._relic_st_rows, self._relic_levels = layout.static["relic"]
        assert self._relic_levels == 1, f"unexpected relic static levels: {self._relic_levels}"
        self._it_off, self._it_rows = layout.regions["enum:IntentType"]

        # --- Raw slot indices for Ent.STRUCT_REF ---
        self._sr_role = layout.slot(Ent.STRUCT_REF, StructRefCol.ROLE)
        self._sr_vid = layout.slot(Ent.STRUCT_REF, StructRefCol.VOCAB_ID)
        self._sr_up = layout.slot(Ent.STRUCT_REF, StructRefCol.UPGRADE_LEVEL)
        self._sr_ench = layout.slot(Ent.STRUCT_REF, StructRefCol.ENCHANT_ID)
        self._sr_cnt = layout.slot(Ent.STRUCT_REF, StructRefCol.COUNT)

        # --- Feature A: AoE per-target var <-> card/creature bidirectional interaction ---
        d_aoe = min(d_model, 128)
        self.aoe_to_tgt_in = nn.Linear(2 * d_model, d_aoe)
        self.aoe_to_tgt_out = nn.Linear(d_aoe, d_model, bias=False)
        self.aoe_to_src_in = nn.Linear(2 * d_model, d_aoe)
        self.aoe_to_src_out = nn.Linear(d_aoe, d_model, bias=False)

        # --- Feature B: FORECAST hierarchical (enemy, ahead, candidate) grouping ---
        if self.has_forecast:
            self._fc_itype = layout.slot(Ent.FORECAST, ForecastCol.INTENT_TYPE)
            self._fc_hits = layout.slot(Ent.FORECAST, ForecastCol.HITS)
            self._fc_ccnt = layout.slot(Ent.FORECAST, ForecastCol.CARD_COUNT)
            self._fc_dmg0 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT0)
            self._fc_dmg1 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT1)
            self._fc_dmg2 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT2)
            self._fc_dmg3 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT3)
            self._fc_flags = layout.slot(Ent.FORECAST, ForecastCol.FLAGS)
            self._fc_ahead = layout.slot(Ent.FORECAST, ForecastCol.AHEAD)
            self._fc_cand = layout.slot(Ent.FORECAST, ForecastCol.CAND)
            self._fc_ncand = layout.slot(Ent.FORECAST, ForecastCol.N_CAND)
            self._fc_cls = layout.slot(Ent.FORECAST, ForecastCol.CLASS)
            self._fc_prob = layout.slot(Ent.FORECAST, ForecastCol.PROB)
            self._fc_mord = layout.slot(Ent.FORECAST, ForecastCol.MOVE_ORD)
            self._fc_sord = layout.slot(Ent.FORECAST, ForecastCol.SHOWN_ORD)

            d_fc = min(d_model, 128)
            cand_in_dim = d_fc + 2 * D_ORD_EMB + FC_CAND_SCALARS
            self.fc_intent_in = nn.Linear(d_id + FC_INTENT_NUMS, d_fc)
            self.fc_move_ord_emb = nn.Embedding(N_FC_ORD_BUCKETS, D_ORD_EMB, padding_idx=0)
            self.fc_shown_ord_emb = nn.Embedding(N_FC_ORD_BUCKETS, D_ORD_EMB, padding_idx=0)
            self.fc_cand_ln = nn.LayerNorm(cand_in_dim, elementwise_affine=False)
            self.fc_cand_in = nn.Linear(cand_in_dim, d_fc)
            self.fc_cand_out = nn.Linear(2 * d_fc, d_model, bias=False)
        else:
            self.fc_intent_in = None
            self.fc_move_ord_emb = None
            self.fc_shown_ord_emb = None
            self.fc_cand_ln = None
            self.fc_cand_in = None
            self.fc_cand_out = None

        # --- Feature C: STRUCT_REF Table 20 encoder ---
        d_sr = min(d_model, 128)
        sr_in_dim = 3 * d_id + D_ROLE_EMB + SR_NUMS
        self.sr_role_emb = nn.Embedding(N_SR_ROLES, D_ROLE_EMB, padding_idx=0)
        self.sr_card_type_emb = nn.Embedding(N_SR_CARD_TYPES, d_id, padding_idx=0)
        self.sr_ln = nn.LayerNorm(sr_in_dim, elementwise_affine=False)
        self.sr_in = nn.Linear(sr_in_dim, d_sr)
        self.sr_owner_out = nn.Linear(d_sr, d_model, bias=False)
        self.sr_global_out = nn.Linear(d_sr, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Output projection parameter names (relative to this module) that start at exact zero."""
        names = ["aoe_to_tgt_out.weight", "aoe_to_src_out.weight", "sr_owner_out.weight", "sr_global_out.weight"]
        if self.has_forecast:
            names.append("fc_cand_out.weight")
        return tuple(names)

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; all output projections start at exact zero."""
        g = torch.Generator().manual_seed(STRUCTURED_OBS_INIT_SEED)
        zero_outs = {
            id(self.aoe_to_tgt_out.weight),
            id(self.aoe_to_src_out.weight),
            id(self.sr_owner_out.weight),
            id(self.sr_global_out.weight),
        }
        if self.fc_cand_out is not None:
            zero_outs.add(id(self.fc_cand_out.weight))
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

    # ------------------------------------------------------------------ Feature C: STRUCT_REF (pre-phi_kid)
    def apply_struct_refs_v0(
        self,
        P_v0: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        R_owner0: Tensor,
        ids_table: Tensor,
        T: int,
        BT: int,
        v0: int,
        N: int,
    ) -> Tensor:
        """Pool ``Ent.STRUCT_REF`` kids onto ``P_v0`` (``OPTION``/``RELIC`` token OR ``POWER`` kid in ``[0, v0)``) and GLOBAL."""
        Nk = kid_types.shape[0]
        if Nk == 0:
            return P_v0
        dev = kid_types.device
        dtype = ids_table.dtype
        is_sr = (kid_types == int(Ent.STRUCT_REF)) & (kid_owner < v0)

        role = torch.where(is_sr, kid_raw[:, self._sr_role].long(), 0)
        vid = torch.where(is_sr, kid_raw[:, self._sr_vid].long(), 0)
        up = torch.where(is_sr, kid_raw[:, self._sr_up].long(), 0)
        ench = torch.where(is_sr, kid_raw[:, self._sr_ench].long(), 0)
        cnt = torch.where(is_sr, kid_raw[:, self._sr_cnt].long(), 0)

        is_ct = is_sr & (role == int(StructRefRole.OPTION_CARD_TYPE))
        is_ch = is_sr & ((role == int(StructRefRole.OPTION_CHARACTER)) | (role == int(StructRefRole.RELIC_CHARACTER)))
        is_cd = is_sr & ((role == int(StructRefRole.POWER_CARD)) | (role == int(StructRefRole.RELIC_STORED_CARD)))
        is_rl = is_sr & ((role == int(StructRefRole.EVENT_LOSE_RELIC)) | (role == int(StructRefRole.EVENT_GAIN_RELIC)))

        e_ct = self.sr_card_type_emb(torch.where(is_ct, vid.clamp(0, N_SR_CARD_TYPES - 1), 0)).to(dtype)
        ch_ok = is_ch & (vid > 0) & (vid < self._char_rows)
        cd_ok = is_cd & (vid > 0) & (vid < self._card_rows)
        rl_ok = is_rl & (vid > 0) & (vid < self._relic_rows)
        idx_tbl = torch.where(ch_ok, self._char_off + vid, torch.where(rl_ok, self._relic_off + vid, self._card_off + vid))
        e_tbl = _take_tbl_or_zero_row(ids_table, idx_tbl, ch_ok | cd_ok | rl_ok, is_sr & ~is_ct)
        e_ref = torch.where(is_ct.unsqueeze(-1), e_ct, e_tbl)

        up_cl = up.clamp(0, self._card_levels - 1)
        st_cd_ok = is_cd & (vid > 0) & (vid < self._card_st_rows)
        st_rl_ok = is_rl & (vid > 0) & (vid < self._relic_st_rows)
        idx_st = torch.where(st_rl_ok, self._relic_st_off + vid, self._card_st_off + vid * self._card_levels + up_cl)
        e_static = _take_tbl_or_zero_row(ids_table, idx_st, st_cd_ok | st_rl_ok, is_sr)

        en_ok = is_cd & (ench > 0) & (ench < self._ench_rows)
        e_ench = _take_tbl_or_zero_row(ids_table, self._ench_off + ench, en_ok, is_sr)

        e_role = self.sr_role_emb(role.clamp(0, N_SR_ROLES - 1)).to(dtype)

        is_sr_f = is_sr.to(dtype)
        cnt_f = cnt.to(dtype)
        up_f = up.to(dtype)
        sr_nums = torch.stack(
            [
                _symlog(cnt_f),
                (is_sr & (cnt == 1)).to(dtype),
                (is_sr & (cnt >= 2)).to(dtype),
                up_f * 0.5,
                (is_sr & (up > 0)).to(dtype),
                en_ok.to(dtype),
            ],
            dim=-1,
        ) * is_sr_f.unsqueeze(-1)

        sr_in = torch.cat([e_ref, e_static, e_ench, e_role, sr_nums], dim=-1)
        h_sr = F.gelu(self.sr_in(self.sr_ln(sr_in)), approximate="tanh")
        mask = is_sr_f.unsqueeze(-1)
        owner_delta = self.sr_owner_out(h_sr) * mask
        glob_delta = self.sr_global_out(h_sr) * mask

        sink = _SO_SINK if dev.type == "cuda" else 1
        sink_rows = v0 + (torch.arange(Nk, device=dev) & (sink - 1))
        sr_tok = torch.where(kid_owner < BT, kid_owner, R_owner0[kid_owner.clamp(0, N)])
        sr_g_ok = is_sr & (sr_tok < BT)
        dst_own = torch.where(is_sr, kid_owner, sink_rows)
        dst_glb = torch.where(sr_g_ok, (sr_tok // T) * T, sink_rows)

        delta_v0 = P_v0.new_zeros(v0 + sink, P_v0.shape[1])
        delta_v0 = delta_v0.index_add(0, dst_own, owner_delta.to(P_v0.dtype))
        delta_v0 = delta_v0.index_add(0, dst_glb, glob_delta.to(P_v0.dtype))
        return P_v0 + delta_v0[:v0]

    def apply_struct_refs(
        self,
        P: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        R_owner0: Tensor,
        ids_table: Tensor,
        T: int,
        BT: int,
        v0: int,
        N: int,
    ) -> Tensor:
        """Backwards-compatible wrapper updating ``P[:v0]`` via :meth:`apply_struct_refs_v0`."""
        if kid_types.shape[0] == 0:
            return P
        P_v0 = self.apply_struct_refs_v0(P[:v0], kid_types, kid_raw, kid_owner, R_owner0, ids_table, T, BT, v0, N)
        return torch.cat([P_v0, P[v0:]], dim=0)

    # ------------------------------------------------------------------ Feature B: FORECAST hierarchical grouping
    def apply_forecast_grouping_tok(
        self,
        P_tok: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        ids_table: Tensor,
        BT: int,
        N: int,
    ) -> Tensor:
        """Hierarchical ``(Enemy, AheadStep, CandidateMove) -> Enemy`` aggregation over ``Ent.FORECAST`` kids onto ``P_tok``."""
        del N
        Nk = kid_types.shape[0]
        if not self.has_forecast or Nk == 0:
            return P_tok
        assert (
            self.fc_intent_in is not None
            and self.fc_move_ord_emb is not None
            and self.fc_shown_ord_emb is not None
            and self.fc_cand_ln is not None
            and self.fc_cand_in is not None
            and self.fc_cand_out is not None
        )
        dev = kid_types.device
        dtype = ids_table.dtype

        is_fc = (kid_types == int(Ent.FORECAST)) & (kid_owner < BT)
        is_fc_f = is_fc.to(dtype)

        # 1. Per-intent representation (NO PROB, NO CAND, NO IDX -> exact intra-candidate shuffle invariance!)
        it_raw = kid_raw[:, self._fc_itype].long()
        it_ok = is_fc & (it_raw > 0) & (it_raw < self._it_rows)
        it_emb = _take_tbl_or_zero_row(ids_table, self._it_off + it_raw, it_ok, is_fc)

        hits_i = kid_raw[:, self._fc_hits].float()
        hits_cl = hits_i.clamp(min=1.0)
        ccnt_i = kid_raw[:, self._fc_ccnt].float()
        flags_i = kid_raw[:, self._fc_flags].int()

        dmgs = [kid_raw[:, c].float() for c in (self._fc_dmg0, self._fc_dmg1, self._fc_dmg2, self._fc_dmg3)]
        miss = [d == -1.0 for d in dmgs]
        dmg_sym = [torch.where(m, 0.0, _symlog(d)) for d, m in zip(dmgs, miss)]
        tot_dmgs = [torch.where(m, 0.0, d.clamp(min=0.0) * hits_cl) for d, m in zip(dmgs, miss)]
        tot_sym = [torch.where(m, 0.0, _symlog(td)) for td, m in zip(tot_dmgs, miss)]
        fl_bits = [((flags_i >> b) & 1).float() for b in (0, 1, 2)]

        it_nums = torch.stack(
            [
                hits_i * 0.2,
                ccnt_i * 0.2,
                *dmg_sym,
                *(m.float() for m in miss),
                *tot_sym,
                *fl_bits,
            ],
            dim=-1,
        ).to(dtype) * is_fc_f.unsqueeze(-1)
        intent_h = F.gelu(self.fc_intent_in(torch.cat([it_emb, it_nums], dim=-1)), approximate="tanh") * is_fc_f.unsqueeze(-1)
        d_fc = intent_h.shape[1]
        h_dtype = intent_h.dtype

        # 2. Static-shape grouping by (owner_tok, ahead_idx, cand_idx) via sort + cumsum (NO CAND embedding!)
        ahead_raw = kid_raw[:, self._fc_ahead].long()
        cand_raw = kid_raw[:, self._fc_cand].long()
        cls_raw = kid_raw[:, self._fc_cls].long()
        mord_raw = kid_raw[:, self._fc_mord].long()
        sord_raw = kid_raw[:, self._fc_sord].long()
        prob_f = (kid_raw[:, self._fc_prob].float().clamp(0.0, 10000.0) * 1e-4).to(h_dtype)
        ncand_f = (kid_raw[:, self._fc_ncand].float() * 0.25).to(h_dtype)
        tot_dmg0_f = tot_dmgs[0].to(h_dtype)

        ahead_idx = (ahead_raw - 1).clamp(0, 1)
        cand_idx = torch.where(cand_raw >= 0, cand_raw.clamp(0, 5), 6)
        big_key = (BT + 1) * FC_SLOTS_PER_ENEMY
        key = torch.where(is_fc, kid_owner * FC_SLOTS_PER_ENEMY + ahead_idx * 7 + cand_idx, big_key)
        s_key, perm = torch.sort(key)
        s_valid = s_key < big_key
        if Nk > 1:
            is_new = torch.cat([torch.ones(1, dtype=torch.bool, device=dev), s_key[1:] != s_key[:-1]])
        else:
            is_new = torch.ones(1, dtype=torch.bool, device=dev)
        g_id = torch.cumsum(is_new.long(), dim=0) - 1
        sink = _SO_SINK if dev.type == "cuda" else 1
        ar_k = torch.arange(Nk, device=dev)
        g_sink = Nk + (ar_k & (sink - 1))
        g_safe = torch.where(s_valid, g_id, g_sink)

        # 3. Order-invariant within-candidate aggregation (spread-sink eliminates atomic contention on non-FORECAST kids)
        s_val_f = s_valid.to(h_dtype)
        cand_sum = intent_h.new_zeros(Nk + sink, d_fc).index_add(0, g_safe, intent_h[perm] * s_val_f.unsqueeze(-1))[:Nk]
        # Combine the 4 scalar sums into one (Nk + sink, 4) spread-sink scatter!
        s_scalars = torch.stack(
            [s_val_f, tot_dmg0_f[perm] * s_val_f, prob_f[perm] * s_val_f, ncand_f[perm] * s_val_f], dim=-1
        )
        cand_sc = intent_h.new_zeros(Nk + sink, 4).index_add(0, g_safe, s_scalars)[:Nk]
        cand_cnt = cand_sc[:, 0]
        cand_valid = cand_cnt > 0.5
        cand_tot_dmg0 = cand_sc[:, 1]
        cand_cnt_safe = cand_cnt.clamp(min=1.0)
        cand_prob = cand_sc[:, 2] / cand_cnt_safe
        cand_ncand = cand_sc[:, 3] / cand_cnt_safe

        # Candidate-level metadata (order-invariant across intents in the same candidate; int32 amax avoids int64 atomics!)
        with torch.no_grad():
            neg1 = torch.full((Nk + sink,), -1, dtype=torch.int32, device=dev)
            cand_owner = neg1.scatter_reduce(0, g_safe, torch.where(s_valid, kid_owner[perm].to(torch.int32), -1), reduce="amax", include_self=True)[:Nk].long()
            cand_ahead = neg1.scatter_reduce(0, g_safe, torch.where(s_valid, ahead_raw[perm].to(torch.int32), -1), reduce="amax", include_self=True)[:Nk].long()
            cand_cls = neg1.scatter_reduce(0, g_safe, torch.where(s_valid, cls_raw[perm].to(torch.int32), -1), reduce="amax", include_self=True)[:Nk].long()
            cand_mord = neg1.scatter_reduce(0, g_safe, torch.where(s_valid, mord_raw[perm].to(torch.int32), -1), reduce="amax", include_self=True)[:Nk].long()
            cand_sord = neg1.scatter_reduce(0, g_safe, torch.where(s_valid, sord_raw[perm].to(torch.int32), -1), reduce="amax", include_self=True)[:Nk].long()

        # 4. Candidate-level semantic embeddings (MOVE_ORD / SHOWN_ORD) + nonlinear MLP + ONCE prob weighting
        mord_idx = torch.where(cand_valid & (cand_mord >= 0), (cand_mord + 1).clamp(1, N_FC_ORD_BUCKETS - 1), 0)
        sord_idx = torch.where(cand_valid & (cand_sord >= 0), (cand_sord + 1).clamp(1, N_FC_ORD_BUCKETS - 1), 0)
        mord_e = self.fc_move_ord_emb(mord_idx).to(h_dtype)
        sord_e = self.fc_shown_ord_emb(sord_idx).to(h_dtype)

        cv_f = cand_valid.to(h_dtype)
        cand_scalars = torch.stack(
            [
                (cand_ahead == 1).to(h_dtype),
                (cand_ahead == 2).to(h_dtype),
                (cand_cls == 0).to(h_dtype),
                (cand_cls == 1).to(h_dtype),
                (cand_cls == 2).to(h_dtype),
                (cand_cls == 3).to(h_dtype),
                cand_prob,
                cand_ncand,
                cand_cnt * 0.25,
                (cand_cnt >= 1.5).to(h_dtype),
                _symlog(cand_tot_dmg0),
                (cand_valid & (cand_mord >= 0) & (cand_mord == cand_sord)).to(h_dtype),
                (cand_valid & (cand_mord < 0)).to(h_dtype),
                (cand_valid & (cand_sord < 0)).to(h_dtype),
            ],
            dim=-1,
        ) * cv_f.unsqueeze(-1)

        cand_in = torch.cat([cand_sum, mord_e, sord_e, cand_scalars], dim=-1)
        cand_h = F.gelu(self.fc_cand_in(self.fc_cand_ln(cand_in)), approximate="tanh")
        cand_repr = torch.cat([cand_h * cand_prob.to(cand_h.dtype).unsqueeze(-1), cand_h], dim=-1)
        cand_out = self.fc_cand_out(cand_repr) * cand_valid.to(cand_h.dtype).unsqueeze(-1)

        sink_bt = BT + (ar_k & (sink - 1))
        dst = torch.where(cand_valid & (cand_owner >= 0) & (cand_owner < BT), cand_owner, sink_bt)
        delta_tok = P_tok.new_zeros(BT + sink, P_tok.shape[1]).index_add(0, dst, cand_out.to(P_tok.dtype))[:BT]
        return P_tok + delta_tok

    def apply_forecast_grouping(
        self,
        P: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        ids_table: Tensor,
        BT: int,
        N: int,
    ) -> Tensor:
        """Backwards-compatible wrapper updating ``P[:BT]`` via :meth:`apply_forecast_grouping_tok`."""
        if not self.has_forecast or kid_types.shape[0] == 0:
            return P
        P_tok = self.apply_forecast_grouping_tok(P[:BT], kid_types, kid_raw, kid_owner, ids_table, BT, N)
        return torch.cat([P_tok, P[BT:]], dim=0)

    # ------------------------------------------------------------------ Feature A: AoE per-target var binding
    def apply_aoe_var_binding_tok(
        self,
        P_tok: Tensor,
        var_h: Tensor,
        var_src: Tensor,
        var_tgt: Tensor,
        BT: int,
        N: int,
    ) -> Tensor:
        """Bidirectional zero-init residual between source card token and target creature token onto ``P_tok``."""
        del N
        Nv = var_h.shape[0]
        if Nv == 0:
            return P_tok
        dev = P_tok.device
        aoe_valid = (var_src < BT) & (var_tgt < BT)
        aoe_mask = aoe_valid.to(P_tok.dtype).unsqueeze(-1)
        src_h = _take_safe(P_tok, var_src, aoe_valid)
        tgt_h = _take_safe(P_tok, var_tgt, aoe_valid)
        vh = var_h.to(P_tok.dtype)

        m_to_tgt = self.aoe_to_tgt_out(F.gelu(self.aoe_to_tgt_in(torch.cat([src_h, vh], dim=-1)), approximate="tanh")) * aoe_mask
        m_to_src = self.aoe_to_src_out(F.gelu(self.aoe_to_src_in(torch.cat([tgt_h, vh], dim=-1)), approximate="tanh")) * aoe_mask

        sink = _SO_SINK if dev.type == "cuda" else 1
        sink_bt = BT + (torch.arange(Nv, device=dev) & (sink - 1))
        delta_tok = P_tok.new_zeros(BT + sink, P_tok.shape[1])
        delta_tok = delta_tok.index_add(0, torch.where(aoe_valid, var_tgt, sink_bt), m_to_tgt.to(P_tok.dtype))
        delta_tok = delta_tok.index_add(0, torch.where(aoe_valid, var_src, sink_bt), m_to_src.to(P_tok.dtype))
        return P_tok + delta_tok[:BT]

    def apply_aoe_var_binding(
        self,
        P: Tensor,
        var_h: Tensor,
        var_src: Tensor,
        var_tgt: Tensor,
        BT: int,
        N: int,
    ) -> Tensor:
        """Backwards-compatible wrapper updating ``P[:BT]`` via :meth:`apply_aoe_var_binding_tok`."""
        if var_h.shape[0] == 0:
            return P
        P_tok = self.apply_aoe_var_binding_tok(P[:BT], var_h, var_src, var_tgt, BT, N)
        return torch.cat([P_tok, P[BT:]], dim=0)


def pad_sr_role_emb_state_dict(
    state: Mapping[str, Tensor], target_rows: int = N_SR_ROLES
) -> dict[str, Tensor]:
    """Ensure ``structured_obs.sr_role_emb.weight`` has at least ``target_rows`` rows.

    Existing ``1130all`` checkpoints already allocate ``N_SR_ROLES = 8`` rows (0 pad, 1..5 base,
    6..7 Calc4) and pass through bit-for-bit unchanged. If a legacy checkpoint had fewer rows
    (e.g. 6 -> 8), new trailing rows are zero-initialized so Step-0 forward diff on all Calc3
    (``16775963``) frames is exact ``0.0`` (``torch.equal``).
    """
    out = {k: v.detach().clone() for k, v in state.items()}
    w = out.get(SR_ROLE_EMB_KEY)
    if w is not None and w.ndim == 2 and w.shape[0] < target_rows:
        padded = torch.zeros((target_rows, w.shape[1]), dtype=w.dtype, device=w.device)
        padded[: w.shape[0]].copy_(w)
        out[SR_ROLE_EMB_KEY] = padded
    return out


def pad_sr_role_emb_optimizer(
    saved: dict[str, Any], net: nn.Module, optimizer: torch.optim.Optimizer, target_rows: int = N_SR_ROLES
) -> dict[str, Any]:
    """Zero-pad AdamW moment rows for ``structured_obs.sr_role_emb.weight`` if expanding from < ``target_rows``."""
    names = {id(p): name for name, p in net.named_parameters()}
    sr_param_ids: set[int] = set()
    current = optimizer.state_dict()
    for cur_grp, live_grp in zip(current["param_groups"], optimizer.param_groups):
        for pid, param in zip(cur_grp["params"], live_grp["params"]):
            if names.get(id(param)) == SR_ROLE_EMB_KEY:
                sr_param_ids.add(int(pid))
    out_state: dict[int, dict[str, Tensor]] = {}
    for pid, entry in saved["state"].items():
        new_entry: dict[str, Tensor] = {}
        for k, v in entry.items():
            t = v.detach().clone()
            if int(pid) in sr_param_ids and k != "step" and t.ndim == 2 and t.shape[0] < target_rows:
                padded = torch.zeros((target_rows, t.shape[1]), dtype=t.dtype, device=t.device)
                padded[: t.shape[0]].copy_(t)
                t = padded
            new_entry[k] = t
        out_state[pid] = new_entry
    return {"state": out_state, "param_groups": [dict(g) for g in saved["param_groups"]]}


def zero_init_calc4_sr_roles_state_dict(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Optional zero-init utility for ``sr_role_emb.weight[6:8]`` (Calc4 ``EventLoseRelic``/``EventGainRelic``).

    Returns a cloned ``state_dict`` with rows ``[6:8]`` of ``structured_obs.sr_role_emb.weight``
    zeroed while keeping rows ``[0:6]`` and every other tensor bit-for-bit identical. Never called
    during ``16775963`` forward; intended as an opt-in helper when activating Calc4 (``33553179``).
    """
    out = {k: v.detach().clone() for k, v in state.items()}
    w = out.get(SR_ROLE_EMB_KEY)
    if w is not None and w.ndim == 2 and w.shape[0] > 6:
        w[6:min(8, w.shape[0])].zero_()
    return out


@torch.no_grad()
def zero_init_calc4_sr_roles(module: nn.Module) -> bool:
    """In-place companion to :func:`zero_init_calc4_sr_roles_state_dict` on a ``SpireNet`` or ``StructuredObsModule``."""
    so = module if isinstance(module, StructuredObsModule) else getattr(module, "structured_obs", None)
    if not isinstance(so, StructuredObsModule):
        return False
    w = so.sr_role_emb.weight
    if w.ndim == 2 and w.shape[0] > 6:
        w[6:min(8, w.shape[0])].zero_()
        return True
    return False
