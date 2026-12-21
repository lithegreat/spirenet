"""Zero-initialized Defect Orb-Control v1 reader (``model.orb_control_v1``).

Reads ``Calc6r3``'s zero-schema-migration ``CARDS.HAND_FLAGS`` bits ``4..7`` directly from
``tok_raw`` on acting-seat ``Zone.HAND`` ``Ent.CARD`` tokens (leaving ``HandFlag`` bits ``0..3``,
``spire/tokenize.py``, and ``native/spire_native.c`` completely untouched) and fuses them with
pure-Python continuous per-sample orb/combat context:

- Per-card exact C# ``Calc6HandFlag`` bits (4 dims):
  - ``b_lethal_step``  (bit 4, ``ORB_LETHAL_FIRST_STEP``)
  - ``b_dark_overfl``  (bit 5, ``ORB_OVERFLOWS_DARK_NONLETHAL``)
  - ``b_dark_protect`` (bit 6, ``ORB_PROTECTS_DARK``)
  - ``b_loop_rot``     (bit 7, ``ORB_LOOP_SLOT0_UPGRADE``)
- Per-sample hand / orb / combat context broadcast to acting-seat hand cards (11 dims):
  - ``any_hand_protects_dark[b]``, ``any_hand_evoker[b]``, ``any_hand_lethal_first[b]``
  - ``symlog(front_dark_evoke[b])``, ``clamp(front_dark_evoke[b] / max(weakest_foe_ehp[b], 1), 0, 2)``
  - Interaction terms: ``b_dark_overfl * any_hand_protects_dark[b]``,
    ``b_dark_overfl * any_hand_evoker[b]``, ``b_dark_overfl * front_dark_ratio[b]``
  - ``symlog(loop_amt[b])``, ``has_cables[b]``,
    ``b_loop_rot * (symlog(loop_amt[b]) + has_cables[b])``

Projects ``(BT, 15)`` -> ``LayerNorm(15, elementwise_affine=False)`` -> ``Linear(15, 64)`` ->
``GELU(approximate="tanh")`` -> ``Linear(64, d_model, bias=False)`` initialized to exact ``0.0``
(``zero_init_param_names = ("out.weight",)``), masked to active acting-seat ``Zone.HAND`` tokens
and added directly to ``P_tok`` on ``Ent.CARD`` tokens.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python
loops in forward/extraction, ZERO hardcoded raw vocab IDs) so forward/backward execute identically
under eager CPU/CUDA, ``torch.compile(fullgraph=True)``, ``CompiledSpireNet``, and CUDA graphs.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    ItemZone,
    OrbCol,
    PowerCol,
    RelicCol,
    RelicFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

ORB_CONTROL_V1_INIT_SEED = 0x4F524231  # "ORB1"
ORB_CONTROL_V1_NUMS = 15
ORB_CONTROL_V1_HIDDEN = 64
_OC_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on non-matching kids)
_DIRECT_EVOKER_CARD_NAMES: tuple[str, ...] = (
    "DUALCAST",
    "QUADCAST",
    "MULTI_CAST",
    "SHATTER",
    "RECURSION",
    "FISSION",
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


def build_evoker_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build bool lookup table ``(n_card_rows,)`` marking direct orb-evoker cards via catalog/vocab only."""
    tbl = np.zeros(n_card_rows, dtype=np.bool_)
    if catalog is None:
        return tbl
    for idx, levels in catalog.entries.get("card", {}).items():
        if 0 < idx < n_card_rows and isinstance(levels, list) and levels and isinstance(levels[0], Mapping):
            ev_type = str(levels[0].get("orb_evoke_type") or "None")
            if ev_type not in ("", "None", "<PAD>", "<UNK>"):
                tbl[idx] = True
    vocab = catalog.vocab
    if "card" in vocab.categories:
        c_idx = vocab["card"].index
        for nm in _DIRECT_EVOKER_CARD_NAMES:
            cid = c_idx.get(nm, 0)
            if 0 < cid < n_card_rows:
                tbl[cid] = True
    return tbl


class OrbControlV1Module(nn.Module):
    """Zero-initialized Defect orb-control residual module attached to :class:`~spire.model.SpireNet`."""

    _card_is_evoker: Tensor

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
        vocab = None if catalog is None else catalog.vocab

        # Vocab/catalog lookups (zero hardcoded raw integer IDs; safe 0 fallback if absent)
        self._id_dark = _lookup_id(vocab, "orb", "DARK_ORB", "DARK")
        self._id_loop = _lookup_id(vocab, "power", "LOOP_POWER")
        self._id_cables = _lookup_id(vocab, "relic", "GOLD_PLATED_CABLES")
        ev_tbl = build_evoker_card_table(catalog, self._n_card_rows)
        self.register_buffer("_card_is_evoker", torch.from_numpy(ev_tbl), persistent=False)

        # Schema slot indices from TokenLayout
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._orb_seat = layout.slot(Ent.ORB, OrbCol.SEAT)
        self._orb_pos = layout.slot(Ent.ORB, OrbCol.POS)
        self._orb_id = layout.slot(Ent.ORB, OrbCol.ORB_ID)
        self._orb_evoke = layout.slot(Ent.ORB, OrbCol.EVOKE)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cr_hit = layout.slot(Ent.CREATURE, CreatureCol.HITTABLE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        # 15 -> LayerNorm(no affine) -> Linear(15, 64) -> GELU(tanh) -> Linear(64, d_model, bias=False) @ 0.0
        self.ln = nn.LayerNorm(ORB_CONTROL_V1_NUMS, elementwise_affine=False)
        self.in_proj = nn.Linear(ORB_CONTROL_V1_NUMS, ORB_CONTROL_V1_HIDDEN)
        self.out = nn.Linear(ORB_CONTROL_V1_HIDDEN, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact output projection parameter names (relative to this module) initialized to zero."""
        return ("out.weight",)

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; ``out.weight`` starts at exact zero."""
        g = torch.Generator().manual_seed(ORB_CONTROL_V1_INIT_SEED)
        self.in_proj.weight.copy_(torch.empty(self.in_proj.weight.shape).normal_(0.0, init_std, generator=g))
        self.in_proj.bias.zero_()
        self.out.weight.zero_()

    def extract_features(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        kid_types: Tensor | None,
        kid_raw: Tensor | None,
        kid_owner: Tensor | None,
        T: int,
        BT: int,
        B: int,
        dtype: torch.dtype,
        *,
        tok_owner: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Pure no-grad 15-dim feature & active hand-card mask extraction.

        Returns ``(feats (BT, 15), active_hand_f (BT,))`` in ``dtype``.
        """
        dev = tok_types.device
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)

            # Acting seat per sample (B,)
            is_dec_bt = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)

            # Acting-seat Zone.HAND Ent.CARD mask + Calc6r3 HAND_FLAGS bits 4..7
            is_hand_bt = (
                (tt == int(Ent.CARD))
                & (tr[:, :, self._c_zone] == int(Zone.HAND))
                & (tr[:, :, self._c_seat].long() == act_seat_b1)
            )
            is_hand_f = is_hand_bt.float()
            hf = tr[:, :, self._c_hflags].int()
            b_lethal_step = ((hf >> 4) & 1).float() * is_hand_f
            b_dark_overfl = ((hf >> 5) & 1).float() * is_hand_f
            b_dark_protect = ((hf >> 6) & 1).float() * is_hand_f
            b_loop_rot = ((hf >> 7) & 1).float() * is_hand_f

            # Hand-level summaries (B,)
            any_hand_protects_dark_b = (b_dark_protect > 0.5).any(dim=1).float()
            any_hand_lethal_first_b = (b_lethal_step > 0.5).any(dim=1).float()
            c_id_bt = tr[:, :, self._c_id].long().clamp(0, self._n_card_rows - 1)
            any_hand_evoker_b = (is_hand_bt & self._card_is_evoker[c_id_bt]).any(dim=1).float()

            # Front Dark Orb evoke value (slot 0 == next-to-evoke / rightmost orb)
            orb_id_bt = tr[:, :, self._orb_id].long()
            is_front_dark_bt = (
                (tt == int(Ent.ORB))
                & (tr[:, :, self._orb_seat].long() == act_seat_b1)
                & (tr[:, :, self._orb_pos] == 0)
                & (orb_id_bt > 0)
                & (orb_id_bt == self._id_dark)
            )
            front_dark_evoke_b = torch.where(
                is_front_dark_bt, tr[:, :, self._orb_evoke].float().clamp_min(0.0), 0.0
            ).sum(dim=1)
            front_dark_sym_b = _symlog(front_dark_evoke_b)

            # Weakest hittable enemy EHP (HP + Block), matching DarkOrb.Evoke() MinBy(CurrentHp) tie-break
            foe_hp_bt = tr[:, :, self._cr_hp].float()
            foe_blk_bt = tr[:, :, self._cr_block].float().clamp_min(0.0)
            is_valid_foe = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.ENEMY))
                & (tr[:, :, self._cr_alive] == 1)
                & (tr[:, :, self._cr_hit] == 1)
                & (foe_hp_bt > 0.0)
            )
            min_hp_b = torch.where(is_valid_foe, foe_hp_bt, 1e9).amin(dim=1)
            has_foe_b = min_hp_b < 1e8
            is_min_hp = is_valid_foe & (foe_hp_bt <= min_hp_b.unsqueeze(1) + 0.5)
            t_idx = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0)
            first_t_b = torch.where(is_min_hp, t_idx, T + 1).amin(dim=1)
            is_weakest_foe = is_min_hp & (t_idx == first_t_b.unsqueeze(1))
            weakest_ehp_b = torch.where(is_weakest_foe, foe_hp_bt + foe_blk_bt, 0.0).sum(dim=1)
            front_dark_ratio_b = torch.where(
                has_foe_b,
                (front_dark_evoke_b / weakest_ehp_b.clamp_min(1.0)).clamp(0.0, 2.0),
                0.0,
            )

            # LoopPower amount on acting player creature (kids under pool_children=True, else tokens)
            is_act_player_flat = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.PLAYER))
                & (tr[:, :, self._cr_seat].long() == act_seat_b1)
            ).reshape(BT)
            if kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0:
                Nk = kid_types.shape[0]
                owner_valid = (kid_owner >= 0) & (kid_owner < BT)
                owner_safe = torch.where(owner_valid, kid_owner, 0)
                b_kid = (owner_safe // T).clamp(0, B - 1)
                kid_pid = kid_raw[:, self._pw_pid].long()
                is_loop_kid = (
                    (kid_types == int(Ent.POWER))
                    & owner_valid
                    & is_act_player_flat[owner_safe]
                    & (kid_pid > 0)
                    & (kid_pid == self._id_loop)
                )
                loop_kid_amt = torch.where(is_loop_kid, kid_raw[:, self._pw_amt].float().clamp_min(0.0), 0.0)
                sink = _OC_SINK if dev.type == "cuda" else 1
                sink_rows = B + (torch.arange(Nk, device=dev) & (sink - 1))
                loop_amt_b = torch.zeros(B + sink, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_loop_kid, b_kid, sink_rows), loop_kid_amt
                )[:B]
            else:
                loop_amt_b = torch.zeros(B, device=dev, dtype=torch.float32)
            if tok_owner is not None:
                t_own_valid = (tok_owner >= 0) & (tok_owner < BT)
                t_own_safe = torch.where(t_own_valid, tok_owner, 0)
                tok_pid = tok_raw[:, self._pw_pid].long()
                is_loop_tok = (
                    (tok_types == int(Ent.POWER))
                    & t_own_valid
                    & is_act_player_flat[t_own_safe]
                    & (tok_pid > 0)
                    & (tok_pid == self._id_loop)
                )
                loop_tok_amt = torch.where(is_loop_tok, tok_raw[:, self._pw_amt].float().clamp_min(0.0), 0.0)
                loop_amt_b = loop_amt_b + loop_tok_amt.view(B, T).sum(dim=1)
            loop_sym_b = _symlog(loop_amt_b)

            # Gold-Plated Cables relic owned by acting seat (non-used-up)
            r_id_bt = tr[:, :, self._r_rid].long()
            is_cables_bt = (
                (tt == int(Ent.RELIC))
                & (tr[:, :, self._r_zone] == int(ItemZone.OWNED))
                & (tr[:, :, self._r_seat].long() == act_seat_b1)
                & ((tr[:, :, self._r_flags] & int(RelicFlag.USED_UP)) == 0)
                & (r_id_bt > 0)
                & (r_id_bt == self._id_cables)
            )
            has_cables_b = is_cables_bt.any(dim=1).float()

            # Broadcast per-sample context onto (B, T) and stack exact 15-dim feature vector
            any_protect_bt = any_hand_protects_dark_b.unsqueeze(1).expand(B, T)
            any_evoker_bt = any_hand_evoker_b.unsqueeze(1).expand(B, T)
            any_lethal_bt = any_hand_lethal_first_b.unsqueeze(1).expand(B, T)
            front_dark_sym_bt = front_dark_sym_b.unsqueeze(1).expand(B, T)
            front_dark_ratio_bt = front_dark_ratio_b.unsqueeze(1).expand(B, T)
            loop_sym_bt = loop_sym_b.unsqueeze(1).expand(B, T)
            has_cables_bt = has_cables_b.unsqueeze(1).expand(B, T)

            feats_bt = (
                torch.stack(
                    [
                        b_lethal_step,
                        b_dark_overfl,
                        b_dark_protect,
                        b_loop_rot,
                        any_protect_bt,
                        any_evoker_bt,
                        any_lethal_bt,
                        front_dark_sym_bt,
                        front_dark_ratio_bt,
                        b_dark_overfl * any_protect_bt,
                        b_dark_overfl * any_evoker_bt,
                        b_dark_overfl * front_dark_ratio_bt,
                        loop_sym_bt,
                        has_cables_bt,
                        b_loop_rot * (loop_sym_bt + has_cables_bt),
                    ],
                    dim=-1,
                )
                * is_hand_f.unsqueeze(-1)
            )
            active_hand_f = (is_hand_bt & (feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            feats = feats_bt.reshape(BT, ORB_CONTROL_V1_NUMS).to(dtype)
        return feats, active_hand_f

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        kid_types: Tensor | None,
        kid_raw: Tensor | None,
        kid_owner: Tensor,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
        tok_owner: Tensor | None = None,
        pre_feats: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init orb-control residual onto ``P_tok`` (``(BT, d)``) on active hand ``Ent.CARD`` tokens."""
        dtype = self.in_proj.weight.dtype
        if pre_feats is not None:
            feats, active_hand_f = pre_feats
        else:
            if tok_types is None or tok_raw is None or (kid_owner.shape[0] > 0 and (kid_types is None or kid_raw is None)):
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types = full_types[:BT]
                tok_raw = full_raw[:BT]
                k0 = BT
                v0 = BT + kid_owner.shape[0]
                kid_types = full_types[k0:v0]
                kid_raw = full_raw[k0:v0]
            feats, active_hand_f = self.extract_features(
                tok_types, tok_raw, kid_types, kid_raw, kid_owner, T, BT, B, dtype, tok_owner=tok_owner
            )

        h = F.gelu(self.in_proj(self.ln(feats)), approximate="tanh")
        delta = self.out(h).to(P_tok.dtype) * active_hand_f.to(P_tok.dtype).unsqueeze(-1)
        return P_tok + delta
