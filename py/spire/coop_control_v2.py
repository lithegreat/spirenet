"""Zero-initialized pure-Python Multiplayer Co-op Control v2 module (``model.coop_control_v2``).

Stacks cleanly ON TOP OF ``CoopControlV1Module`` (zero C# SpireHost rebuilds, zero schema or
tokenizer changes, exact ``0.0`` Step-0 forward parity on CPU and CUDA in ``fp32`` and ``bf16``,
and exact ``0.0`` no-op on 1-seat solo frames) using live public ``Table.VARS``
(``Damage``/``CalculatedDamage``, ``Block``/``CalculatedBlock``, ``HitCount``/``Repeat``) across
two focused combat branches:

1. **Branch 1 — Combat ``Zone.HAND`` ``Ent.CARD`` (22 -> 64 -> ``d_model``)**:
   - **Exact Ally Lethal Save**: for ``LIFT`` / ``RALLY`` / ``DEMONIC_SHIELD`` / ``CONSTELLATION`` /
     ally-block cards, computes exact ``(ally_unblk >= ally_hp) & (ally_unblk - eff_ally_blk < ally_hp)``
     vs wasted ``ally_still_dies``; for ``INTERCEPT``, computes exact dual-survival
     ``(ally_lethal) & (own_hp + own_blk + card_blk > own_inc + worst_lethal_ally_inc)`` vs
     self-suicide alarm.
   - **Cross-Seat Team Focus-Fire Lethal**: aggregates energy-constrained playable attack damage
     across all living unready seats (``team_dmg_now``), enemy effective HP ``EHP = hp + block``,
     and closed-form flip flags:
     * ``team_kills_foe_now`` & ``kill_saves_team_lethal``
     * ``amp_flips_team_lethal`` (``FLANKING`` 2x, ``KNOCKDOWN`` 2x/3x, ``TAG_TEAM`` +1x repeat)
     * ``energy_gift_flips_lethal`` (``BELIEVE_IN_YOU`` / ``ENERGY_SURGE`` unlocking >energy cards)

2. **Branch 2 — Combat Living Enemy ``Ent.CREATURE`` (12 -> 48 -> ``d_model``)**:
   - Per-enemy exact ``EHP = hp + block``, ``team_dmg_now / EHP`` ratio, direct team-lethal flag,
     kill-saves-team-lethal flag, amp/tag/energy-gift lethal-flip flags, remaining lethal gap,
     already-amped lethal focus beacon, and lowest-EHP focus target flag.

Strict POMDP: reads ONLY public UI-visible frame tables (``GLOBAL``, ``DECISION``, ``SEATS``,
``CARDS``, ``CREATURES``, ``INTENTS``, ``POWERS``, ``VARS``) and static ``catalog.json`` /
``vocab.json``. Static padded tensor shapes only (ZERO ``.item()``, ZERO host syncs, ZERO Python
loops over ``B``/``T``) for full CUDA Graph & ``CompiledSpireNet`` compatibility.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CostFlag,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    IntentCol,
    PowerCol,
    SeatCol,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

COOP_CONTROL_V2_INIT_SEED = 0x434F5032  # "COP2"
COOP2_HAND_DIM = 22
COOP2_HAND_HIDDEN = 64
COOP2_CRE_DIM = 12
COOP2_CRE_HIDDEN = 48
_CC2_SINK = 32

# Static card table columns (14 float32 channels, built purely from catalog/vocab)
_C2_IS_ATTACK = 0
_C2_IS_ALLY_BLOCK = 1
_C2_IS_ALL_ALLIES = 2
_C2_IS_INTERCEPT = 3
_C2_IS_DEMONIC_SHIELD = 4
_C2_IS_AMP_FLANK = 5
_C2_IS_AMP_KNOCK = 6
_C2_IS_AMP_TAG = 7
_C2_IS_ENERGY_GIFT = 8
_C2_DMG_U0 = 9
_C2_DMG_U1 = 10
_C2_BLK_U0 = 11
_C2_BLK_U1 = 12
_C2_HITS_U0 = 13
COOP2_CARD_COLS = 14

_ALLY_BLOCK_V2_CARDS = frozenset((
    "LIFT", "RALLY", "DEMONIC_SHIELD", "BEACON_OF_HOPE", "HIBERNATE", "COVERING_FIRE", "CONSTELLATION",
))
_ENERGY_GIFT_V2_CARDS = frozenset((
    "BELIEVE_IN_YOU", "ENERGY_SURGE", "CONSTELLATION", "IGNITION",
))


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _lookup_id(vocab: Vocab | None, cat: str, *names: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return 0
    idx = vocab[cat].index
    for nm in names:
        v = idx.get(nm)
        if v is not None and v > 0:
            return int(v)
    return 0


def _var_base(vars_map: Mapping[str, object], *keys: str) -> float:
    for k in keys:
        entry = vars_map.get(k)
        if isinstance(entry, Mapping):
            val = entry.get("base")
            if val is not None:
                try:
                    fv = float(val)
                    if fv > 0.0:
                        return fv
                except (TypeError, ValueError):
                    pass
    return 0.0


def build_coop_v2_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build float32 ``(n_card_rows, COOP2_CARD_COLS)`` card lookup table purely from catalog/vocab."""
    tbl = np.zeros((n_card_rows, COOP2_CARD_COLS), dtype=np.float32)
    tbl[:, _C2_HITS_U0] = 1.0
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    c_idx = vocab["card"].index if "card" in vocab.categories else {}
    idx_to_name = {v: k for k, v in c_idx.items()}

    for cid, levels in catalog.entries.get("card", {}).items():
        if not (0 < cid < n_card_rows) or not isinstance(levels, list) or not levels:
            continue
        d0 = levels[0] if isinstance(levels[0], Mapping) else {}
        d1 = levels[1] if len(levels) > 1 and isinstance(levels[1], Mapping) else d0
        nm = idx_to_name.get(cid, "")
        tt = str(d0.get("target_type") or "")
        ctype = str(d0.get("type") or "")

        if ctype == "Attack":
            tbl[cid, _C2_IS_ATTACK] = 1.0
        if nm in _ALLY_BLOCK_V2_CARDS:
            tbl[cid, _C2_IS_ALLY_BLOCK] = 1.0
        if tt == "AllAllies":
            tbl[cid, _C2_IS_ALL_ALLIES] = 1.0
        if nm == "INTERCEPT":
            tbl[cid, _C2_IS_INTERCEPT] = 1.0
        if nm == "DEMONIC_SHIELD":
            tbl[cid, _C2_IS_DEMONIC_SHIELD] = 1.0
        if nm == "FLANKING":
            tbl[cid, _C2_IS_AMP_FLANK] = 1.0
        if nm == "KNOCKDOWN":
            tbl[cid, _C2_IS_AMP_KNOCK] = 1.0
        if nm == "TAG_TEAM":
            tbl[cid, _C2_IS_AMP_TAG] = 1.0
        if nm in _ENERGY_GIFT_V2_CARDS:
            tbl[cid, _C2_IS_ENERGY_GIFT] = 1.0

        v0 = d0.get("vars") if isinstance(d0.get("vars"), Mapping) else {}
        v1 = d1.get("vars") if isinstance(d1.get("vars"), Mapping) else v0
        dmg0 = _var_base(v0, "Damage", "CalculatedDamage", "OstyDamage")
        dmg1 = _var_base(v1, "Damage", "CalculatedDamage", "OstyDamage") or dmg0
        blk0 = _var_base(v0, "Block", "CalculatedBlock")
        blk1 = _var_base(v1, "Block", "CalculatedBlock") or blk0
        hits0 = max(1.0, _var_base(v0, "HitCount", "Repeat"))

        tbl[cid, _C2_DMG_U0] = dmg0
        tbl[cid, _C2_DMG_U1] = dmg1
        tbl[cid, _C2_BLK_U0] = blk0
        tbl[cid, _C2_BLK_U1] = blk1
        tbl[cid, _C2_HITS_U0] = hits0

    return tbl


class CoopControlV2Module(nn.Module):
    """Zero-initialized 2-branch Table.VARS co-op tactical residual module (exact ally save + team lethal)."""

    _card_tbl: Tensor
    _other_seat_mask: Tensor

    def __init__(
        self,
        layout: TokenLayout,
        d_model: int,
        catalog: Catalog | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self._n_card_rows = layout.regions["card"][1]
        vocab = None if catalog is None else catalog.vocab

        card_tbl = build_coop_v2_card_table(catalog, self._n_card_rows)
        self.register_buffer("_card_tbl", torch.from_numpy(card_tbl), persistent=False)
        other_mask = 1.0 - torch.eye(4, dtype=torch.float32)
        self.register_buffer("_other_seat_mask", other_mask, persistent=False)

        # Vocab lookups: Table.VARS variable names & Multiplayer enemy amp powers
        self._id_var_dmg = _lookup_id(vocab, "var_name", "Damage")
        self._id_var_calc_dmg = _lookup_id(vocab, "var_name", "CalculatedDamage")
        self._id_var_osty_dmg = _lookup_id(vocab, "var_name", "OstyDamage")
        self._id_var_blk = _lookup_id(vocab, "var_name", "Block")
        self._id_var_calc_blk = _lookup_id(vocab, "var_name", "CalculatedBlock")
        self._id_var_hits = _lookup_id(vocab, "var_name", "HitCount")
        self._id_var_repeat = _lookup_id(vocab, "var_name", "Repeat")

        self._id_pw_flanking = _lookup_id(vocab, "power", "FLANKING_POWER")
        self._id_pw_knockdown = _lookup_id(vocab, "power", "KNOCKDOWN_POWER")
        self._id_pw_tag_team = _lookup_id(vocab, "power", "TAG_TEAM_POWER")
        self._id_pw_underworld = _lookup_id(vocab, "power", "UNDERWORLD_POWER")

        # Schema slot indices from TokenLayout
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_n_seats = layout.slot(Ent.GLOBAL, G.N_SEATS)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_alive = layout.slot(Ent.SEAT, SeatCol.ALIVE)
        self._s_ready = layout.slot(Ent.SEAT, SeatCol.READY_TO_END_TURN)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_cost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_blk = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)

        self._in_hits = layout.slot(Ent.INTENT, IntentCol.HITS)
        self._in_dmg0 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0)
        self._in_dmg1 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1)
        self._in_dmg2 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2)
        self._in_dmg3 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        # Branch 1: Combat Zone.HAND Ent.CARD (22 -> 64 -> d_model @ 0.0)
        self.hand_ln = nn.LayerNorm(COOP2_HAND_DIM, elementwise_affine=False)
        self.hand_in = nn.Linear(COOP2_HAND_DIM, COOP2_HAND_HIDDEN)
        self.hand_out = nn.Linear(COOP2_HAND_HIDDEN, self.d_model, bias=False)

        # Branch 2: Combat Living Enemy Ent.CREATURE (12 -> 48 -> d_model @ 0.0)
        self.cre_ln = nn.LayerNorm(COOP2_CRE_DIM, elementwise_affine=False)
        self.cre_in = nn.Linear(COOP2_CRE_DIM, COOP2_CRE_HIDDEN)
        self.cre_out = nn.Linear(COOP2_CRE_HIDDEN, self.d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        return ("hand_out.weight", "cre_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        g = torch.Generator().manual_seed(COOP_CONTROL_V2_INIT_SEED)
        for lin_in, lin_out in (
            (self.hand_in, self.hand_out),
            (self.cre_in, self.cre_out),
        ):
            lin_in.weight.copy_(torch.empty(lin_in.weight.shape).normal_(0.0, init_std, generator=g))
            lin_in.bias.zero_()
            lin_out.weight.zero_()

    def _accum_pw_int(
        self,
        src_types: Tensor,
        src_raw: Tensor,
        src_owner: Tensor,
        is_foe_alive_flat: Tensor,
        B: int,
        T: int,
        BT: int,
        inc_b4: Tensor,
        foe_inc_bt4: Tensor,
        foe_amp_bt: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Accumulate enemy intents and enemy multiplayer amp power flags."""
        dev = src_types.device
        M = src_types.shape[0]
        sink = _CC2_SINK if dev.type == "cuda" else 1
        sink_b_rows = B + (torch.arange(M, device=dev) & (sink - 1))
        sink_bt_rows = BT + (torch.arange(M, device=dev) & (sink - 1))

        own_valid = (src_owner >= 0) & (src_owner < BT)
        own_safe = torch.where(own_valid, src_owner, 0)
        b_src = (own_safe // T).clamp(0, B - 1)

        is_int = (src_types == int(Ent.INTENT)) & own_valid & is_foe_alive_flat[own_safe]
        hits = src_raw[:, self._in_hits].float().clamp_min(1.0)
        d0 = src_raw[:, self._in_dmg0].float().clamp_min(0.0) * hits
        d1 = src_raw[:, self._in_dmg1].float().clamp_min(0.0) * hits
        d2 = src_raw[:, self._in_dmg2].float().clamp_min(0.0) * hits
        d3 = src_raw[:, self._in_dmg3].float().clamp_min(0.0) * hits
        d_vec = torch.stack([d0, d1, d2, d3], dim=1) * is_int.float().unsqueeze(1)
        inc_b4 = inc_b4 + torch.zeros((B + sink, 4), device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_int, b_src, sink_b_rows), d_vec
        )[:B]
        foe_inc_bt4 = foe_inc_bt4 + torch.zeros((BT + sink, 4), device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_int, own_safe, sink_bt_rows), d_vec
        )[:BT]

        is_pw = (src_types == int(Ent.POWER)) & own_valid & is_foe_alive_flat[own_safe]
        pw_pid = src_raw[:, self._pw_pid].long()
        has_amp = (
            ((self._id_pw_flanking > 0) & (pw_pid == self._id_pw_flanking))
            | ((self._id_pw_knockdown > 0) & (pw_pid == self._id_pw_knockdown))
            | ((self._id_pw_tag_team > 0) & (pw_pid == self._id_pw_tag_team))
            | ((self._id_pw_underworld > 0) & (pw_pid == self._id_pw_underworld))
        ) & is_pw
        foe_amp_bt = foe_amp_bt + torch.zeros(BT + sink, device=dev, dtype=torch.float32).index_add(
            0, torch.where(has_amp, own_safe, sink_bt_rows), has_amp.float()
        )[:BT]

        return inc_b4, foe_inc_bt4, foe_amp_bt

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
        all_types: Tensor | None = None,
        all_raw: Tensor | None = None,
        all_rel0: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad 2-branch Table.VARS co-op feature & active-mask extraction.

        Returns ONLY flat ``(BT, F)`` / ``(BT,)`` tensors in ``dtype``:
        ``(hand_feats, hand_mask, cre_feats, cre_mask)``.
        """
        dev = tok_types.device
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)

            # 1. GLOBAL / DECISION context
            is_glob = tt == int(Ent.GLOBAL)
            is_dec = tt == int(Ent.DECISION)

            n_seats_b = torch.where(is_glob, tr[:, :, self._g_n_seats].long(), 0).sum(dim=1)
            is_mp_b = n_seats_b > 1  # exact 0.0 on 1-seat solo frames
            in_combat_b = (torch.where(is_glob, tr[:, :, self._g_in_combat].long(), 0).sum(dim=1) > 0) & is_mp_b
            active_f = in_combat_b.float()
            act_seat_b = torch.where(is_dec, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1).clamp(0, 3)

            # 2. Per-seat public state: (B, 4)
            is_seat = tt == int(Ent.SEAT)
            s_idx = tr[:, :, self._s_seat].long().clamp(0, 3)
            seat_oh = F.one_hot(s_idx, 4).float() * is_seat.float().unsqueeze(-1)

            seat_hp = (seat_oh * tr[:, :, self._s_hp].float().clamp_min(0.0).unsqueeze(-1)).sum(dim=1)
            seat_blk = (seat_oh * tr[:, :, self._s_block].float().clamp_min(0.0).unsqueeze(-1)).sum(dim=1)
            seat_en = (seat_oh * tr[:, :, self._s_energy].float().clamp_min(0.0).unsqueeze(-1)).sum(dim=1)
            seat_alive = ((seat_oh * (tr[:, :, self._s_alive] == 1).float().unsqueeze(-1)).sum(dim=1) > 0.5).float()
            seat_ready = ((seat_oh * (tr[:, :, self._s_ready] == 1).float().unsqueeze(-1)).sum(dim=1) > 0.5).float()
            seat_unready = seat_alive * (1.0 - seat_ready)

            # 3. Living enemy creatures & combat hand cards
            is_cre = tt == int(Ent.CREATURE)
            cr_kind = tr[:, :, self._cr_kind]
            cr_hp = tr[:, :, self._cr_hp].float().clamp_min(0.0)
            cr_blk = tr[:, :, self._cr_blk].float().clamp_min(0.0)
            is_foe_alive = (
                is_cre
                & (cr_kind == int(CreatureKind.ENEMY))
                & (tr[:, :, self._cr_alive] == 1)
                & (cr_hp > 0.0)
                & in_combat_b.unsqueeze(1)
            )
            foe_ehp = (cr_hp + cr_blk) * is_foe_alive.float()

            is_hand = (
                (tt == int(Ent.CARD))
                & (tr[:, :, self._c_zone] == int(Zone.HAND))
                & in_combat_b.unsqueeze(1)
            )

            # 4. Accumulate intents & enemy amps across kids + tokens
            inc_b4 = torch.zeros((B, 4), device=dev, dtype=torch.float32)
            foe_inc_flat4 = torch.zeros((BT, 4), device=dev, dtype=torch.float32)
            foe_amp_flat = torch.zeros(BT, device=dev, dtype=torch.float32)
            is_foe_alive_flat = is_foe_alive.reshape(BT)

            if kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0:
                inc_b4, foe_inc_flat4, foe_amp_flat = self._accum_pw_int(
                    kid_types, kid_raw, kid_owner, is_foe_alive_flat,
                    B, T, BT, inc_b4, foe_inc_flat4, foe_amp_flat,
                )
            if tok_owner is not None:
                inc_b4, foe_inc_flat4, foe_amp_flat = self._accum_pw_int(
                    tok_types, tok_raw, tok_owner, is_foe_alive_flat,
                    B, T, BT, inc_b4, foe_inc_flat4, foe_amp_flat,
                )

            foe_inc_bt4 = foe_inc_flat4.view(B, T, 4)
            foe_already_amped = (foe_amp_flat.view(B, T) > 0.5).float()

            # 5. Live Table.VARS extraction from full flat arrays (tokens + kids + vars)
            var_bt3 = torch.zeros((B, T, 3), device=dev, dtype=torch.float32)
            if all_types is not None and all_raw is not None and all_rel0 is not None and all_types.shape[0] > 0:
                M_all = all_types.shape[0]
                sink_v = _CC2_SINK if dev.type == "cuda" else 1
                sink_v_rows = BT + (torch.arange(M_all, device=dev) & (sink_v - 1))
                v_own_ok = (
                    (all_types == int(Ent.VAR))
                    & (all_rel0 >= 0)
                    & (all_rel0 < BT)
                    & ((all_raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) == 0)
                    & (all_raw[:, self._v_tgt] < 0)
                )
                v_vid = all_raw[:, self._v_vid].long()
                v_val = all_raw[:, self._v_shown].float().clamp_min(0.0)
                is_vdmg = v_own_ok & (
                    ((self._id_var_dmg > 0) & (v_vid == self._id_var_dmg))
                    | ((self._id_var_calc_dmg > 0) & (v_vid == self._id_var_calc_dmg))
                    | ((self._id_var_osty_dmg > 0) & (v_vid == self._id_var_osty_dmg))
                )
                is_vblk = v_own_ok & (
                    ((self._id_var_blk > 0) & (v_vid == self._id_var_blk))
                    | ((self._id_var_calc_blk > 0) & (v_vid == self._id_var_calc_blk))
                )
                is_vhits = v_own_ok & (
                    ((self._id_var_hits > 0) & (v_vid == self._id_var_hits))
                    | ((self._id_var_repeat > 0) & (v_vid == self._id_var_repeat))
                )
                v_any = is_vdmg | is_vblk | is_vhits
                v_mat = torch.stack(
                    [
                        torch.where(is_vdmg, v_val, 0.0),
                        torch.where(is_vblk, v_val, 0.0),
                        torch.where(is_vhits, v_val, 0.0),
                    ],
                    dim=1,
                )
                var_bt3 = (
                    torch.zeros((BT + sink_v, 3), device=dev, dtype=torch.float32)
                    .scatter_reduce(
                        0,
                        torch.where(v_any, all_rel0, sink_v_rows).unsqueeze(1).expand(-1, 3),
                        v_mat,
                        reduce="amax",
                        include_self=True,
                    )[:BT]
                    .view(B, T, 3)
                )

            # Seat survival status
            seat_unblk = (inc_b4 - seat_blk).clamp_min(0.0) * seat_alive
            seat_lethal = ((seat_alive > 0.5) & (seat_unblk >= seat_hp) & (seat_unblk > 0.0)).float()

            # 6. Live per-card damage/block/cost + energy-constrained per-seat team damage
            c_seat = tr[:, :, self._c_seat].long().clamp(0, 3)
            c_id = tr[:, :, self._c_id].long().clamp(0, self._n_card_rows - 1)
            c_upg = (tr[:, :, self._c_upg] > 0).float()
            c_cost_raw = tr[:, :, self._c_cost].float().clamp_min(0.0)
            c_is_x = ((tr[:, :, self._c_cflags].int() & int(CostFlag.COSTS_X)) != 0).float()
            can_play = ((tr[:, :, self._c_hflags].int() & int(HandFlag.CAN_PLAY)) != 0).float()

            ct = self._card_tbl[c_id]  # (B, T, 14)
            c_is_atk = ct[:, :, _C2_IS_ATTACK]
            c_is_ally_blk = ct[:, :, _C2_IS_ALLY_BLOCK]
            c_is_all_allies = ct[:, :, _C2_IS_ALL_ALLIES]
            c_is_intercept = ct[:, :, _C2_IS_INTERCEPT]
            c_is_dem_sh = ct[:, :, _C2_IS_DEMONIC_SHIELD]
            c_is_flank = ct[:, :, _C2_IS_AMP_FLANK]
            c_is_knock = ct[:, :, _C2_IS_AMP_KNOCK]
            c_is_tag = ct[:, :, _C2_IS_AMP_TAG]
            c_is_egift = ct[:, :, _C2_IS_ENERGY_GIFT]
            cat_dmg = torch.where(c_upg > 0.5, ct[:, :, _C2_DMG_U1], ct[:, :, _C2_DMG_U0])
            cat_blk = torch.where(c_upg > 0.5, ct[:, :, _C2_BLK_U1], ct[:, :, _C2_BLK_U0])
            cat_hits = ct[:, :, _C2_HITS_U0].clamp_min(1.0)

            own_en_bt = seat_en.gather(1, c_seat)
            own_hp_bt = seat_hp.gather(1, c_seat)
            own_blk_bt = seat_blk.gather(1, c_seat)
            own_inc_bt = inc_b4.gather(1, c_seat)
            own_unready_bt = seat_unready.gather(1, c_seat)

            live_hits = torch.where(var_bt3[:, :, 2] > 0.5, var_bt3[:, :, 2], cat_hits).clamp(1.0, 20.0)
            x_mult = torch.where(c_is_x > 0.5, own_en_bt.clamp_min(1.0), torch.ones_like(own_en_bt))
            base_dmg = torch.where(var_bt3[:, :, 0] > 0.0, var_bt3[:, :, 0], cat_dmg)
            live_dmg = (base_dmg * live_hits * x_mult) * c_is_atk
            live_blk = torch.where(var_bt3[:, :, 1] > 0.0, var_bt3[:, :, 1], cat_blk)
            eff_ally_blk = torch.where(c_is_dem_sh > 0.5, own_blk_bt, live_blk)
            eff_cost = torch.where(c_is_x > 0.5, own_en_bt, c_cost_raw)

            h_play_atk = is_hand.float() * can_play * c_is_atk * own_unready_bt
            h_zero_atk = h_play_atk * (eff_cost <= 0.5).float()
            h_paid_atk = h_play_atk * (eff_cost > 0.5).float()
            h_locked_2e = (
                is_hand.float()
                * (1.0 - can_play)
                * c_is_atk
                * own_unready_bt
                * (c_is_x < 0.5).float()
                * ((eff_cost > own_en_bt + 0.5) & (eff_cost <= own_en_bt + 2.5)).float()
            )

            c_oh = F.one_hot(c_seat, 4).float()  # (B, T, 4)
            zero_dmg_s = (c_oh * (live_dmg * h_zero_atk).unsqueeze(-1)).sum(dim=1)
            paid_dmg_s = (c_oh * (live_dmg * h_paid_atk).unsqueeze(-1)).sum(dim=1)
            paid_cost_s = (c_oh * (eff_cost * h_paid_atk).unsqueeze(-1)).sum(dim=1)
            max_play_dmg_s = (c_oh * (live_dmg * h_play_atk).unsqueeze(-1)).amax(dim=1)
            unlock_dmg_s = (c_oh * (live_dmg * h_locked_2e).unsqueeze(-1)).amax(dim=1)

            en_scale_s = (seat_en / paid_cost_s.clamp_min(1.0)).clamp(0.0, 1.0)
            seat_dmg_now = torch.maximum(max_play_dmg_s, zero_dmg_s + paid_dmg_s * en_scale_s) * seat_unready
            team_dmg_now_b = seat_dmg_now.sum(dim=1)  # (B,)

            other = self._other_seat_mask.unsqueeze(0)  # (1, 4, 4)
            ally_dmg_now_s = (team_dmg_now_b.unsqueeze(1) - seat_dmg_now).clamp_min(0.0)
            ally_max_atk_s = (other * max_play_dmg_s.unsqueeze(1)).amax(dim=2)
            ally_unlock_dmg_s = (other * unlock_dmg_s.unsqueeze(1)).amax(dim=2)

            lethal_ally_m = other * seat_lethal.unsqueeze(1)
            any_ally_lethal_s = (lethal_ally_m.amax(dim=2) > 0.5).float()
            worst_lethal_ally_inc_s = (lethal_ally_m * inc_b4.unsqueeze(1)).amax(dim=2)

            # 7. Per-enemy team focus-fire lethal & flip flags: (B, T)
            team_dmg_bt = team_dmg_now_b.unsqueeze(1)
            foe_m = is_foe_alive.float()
            foe_team_lethal = ((team_dmg_bt >= foe_ehp) & is_foe_alive).float()

            kill_saves_seat = (
                (seat_lethal.unsqueeze(1) > 0.5)
                & (foe_inc_bt4 > 0.0)
                & ((seat_unblk.unsqueeze(1) - foe_inc_bt4) < seat_hp.unsqueeze(1))
            )
            foe_kill_saves = (kill_saves_seat.any(dim=2) & is_foe_alive).float()

            best_ally_dmg_b = (ally_dmg_now_s * seat_unready).amax(dim=1, keepdim=True)
            best_ally_tag_b = (ally_max_atk_s * seat_unready).amax(dim=1, keepdim=True)
            best_ally_unlock_b = (ally_unlock_dmg_s * seat_unready).amax(dim=1, keepdim=True)

            foe_not_lethal = is_foe_alive & (team_dmg_bt < foe_ehp)
            foe_any_amp_flips = (foe_not_lethal & ((team_dmg_bt + best_ally_dmg_b) >= foe_ehp)).float()
            foe_any_tag_flips = (foe_not_lethal & ((team_dmg_bt + best_ally_tag_b) >= foe_ehp)).float()
            foe_any_eng_flips = (foe_not_lethal & ((team_dmg_bt + best_ally_unlock_b) >= foe_ehp)).float()

            ehp_for_min = torch.where(is_foe_alive, foe_ehp, torch.full_like(foe_ehp, 1e6))
            min_foe_ehp_b = ehp_for_min.amin(dim=1)
            has_live_foe_b = is_foe_alive.any(dim=1).float()
            min_foe_ehp_safe = torch.where(has_live_foe_b > 0.5, min_foe_ehp_b.clamp_min(1.0), torch.ones_like(min_foe_ehp_b))
            is_lowest_ehp_foe = (is_foe_alive & (foe_ehp <= min_foe_ehp_b.unsqueeze(1) + 0.5)).float()

            any_foe_team_lethal_b = (foe_team_lethal.amax(dim=1) > 0.5).float()
            any_foe_kill_saves_b = ((foe_team_lethal * foe_kill_saves).amax(dim=1) > 0.5).float()

            ehp_non_lethal = torch.where(foe_not_lethal, foe_ehp, torch.full_like(foe_ehp, 1e6))
            min_nl_ehp_b = ehp_non_lethal.amin(dim=1)
            has_nl_foe_b = foe_not_lethal.any(dim=1)

            # 8. Branch 1: Combat Zone.HAND Ent.CARD (22 dims)
            c_other_m = self._other_seat_mask[c_seat]
            c_ally_lethal_j = c_other_m * seat_lethal.unsqueeze(1)
            unblk_after = seat_unblk.unsqueeze(1) - eff_ally_blk.unsqueeze(2)
            saved_j = (c_ally_lethal_j > 0.5) & (unblk_after < seat_hp.unsqueeze(1))
            still_dies_j = (c_ally_lethal_j > 0.5) & (unblk_after >= seat_hp.unsqueeze(1))
            exact_ally_save = saved_j.any(dim=2).float()
            ally_save_cnt = saved_j.float().sum(dim=2)
            ally_still_dies = (still_dies_j.any(dim=2) & (~saved_j.any(dim=2))).float()

            c_any_ally_lethal = any_ally_lethal_s.gather(1, c_seat)
            c_worst_lethal_inc = worst_lethal_ally_inc_s.gather(1, c_seat)
            intercept_margin = own_hp_bt + own_blk_bt + live_blk - own_inc_bt - c_worst_lethal_inc
            intercept_dual_surv = ((c_any_ally_lethal > 0.5) & (intercept_margin > 0.0)).float()
            intercept_suicide = ((c_any_ally_lethal > 0.5) & (intercept_margin <= 0.0)).float()

            c_ally_dmg = ally_dmg_now_s.gather(1, c_seat)
            c_ally_tag = ally_max_atk_s.gather(1, c_seat)
            c_ally_unlock = ally_unlock_dmg_s.gather(1, c_seat)
            nl_ok = has_nl_foe_b.unsqueeze(1)
            nl_ehp = min_nl_ehp_b.unsqueeze(1)

            flank_flips = (nl_ok & ((team_dmg_bt + c_ally_dmg) >= nl_ehp)).float()
            knock_mult = torch.where(c_upg > 0.5, torch.full_like(c_upg, 2.0), torch.ones_like(c_upg))
            knock_flips = (nl_ok & ((team_dmg_bt + knock_mult * c_ally_dmg) >= nl_ehp)).float()
            tag_flips = (nl_ok & ((team_dmg_bt + c_ally_tag) >= nl_ehp)).float()
            eng_flips = (nl_ok & ((team_dmg_bt + c_ally_unlock) >= nl_ehp)).float()

            min_ehp_bt = min_foe_ehp_safe.unsqueeze(1)
            is_any_amp = (c_is_flank + c_is_knock + c_is_tag).clamp(0.0, 1.0)
            hand_active = is_hand.float() * active_f.unsqueeze(1)

            h_feats_bt = (
                torch.stack(
                    [
                        can_play,
                        (c_seat == act_seat_b.unsqueeze(1)).float(),
                        c_is_ally_blk * exact_ally_save,
                        c_is_ally_blk * ally_still_dies,
                        c_is_ally_blk * c_is_all_allies * (ally_save_cnt / 3.0).clamp(0.0, 1.0),
                        c_is_ally_blk * _symlog(eff_ally_blk),
                        c_is_intercept * intercept_dual_surv,
                        c_is_intercept * intercept_suicide,
                        c_is_atk * _symlog(live_dmg),
                        c_is_atk * any_foe_team_lethal_b.unsqueeze(1),
                        c_is_atk * any_foe_kill_saves_b.unsqueeze(1),
                        c_is_atk * (live_dmg / min_ehp_bt).clamp(0.0, 2.0) * has_live_foe_b.unsqueeze(1),
                        c_is_atk * (live_dmg >= min_ehp_bt).float() * has_live_foe_b.unsqueeze(1),
                        c_is_flank * flank_flips,
                        c_is_knock * knock_flips,
                        c_is_tag * tag_flips,
                        is_any_amp * _symlog(c_ally_dmg),
                        c_is_egift * eng_flips,
                        c_is_egift * _symlog(c_ally_unlock),
                        _symlog(team_dmg_bt.expand(B, T)),
                        _symlog(min_ehp_bt.expand(B, T)) * has_live_foe_b.unsqueeze(1),
                        ((team_dmg_bt / min_ehp_bt).clamp(0.0, 2.0) * has_live_foe_b.unsqueeze(1)).expand(B, T),
                    ],
                    dim=-1,
                )
                * hand_active.unsqueeze(-1)
            )
            hand_mask = (is_hand & (h_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            hand_feats = h_feats_bt.reshape(BT, COOP2_HAND_DIM).to(dtype)

            # 9. Branch 2: Combat Living Enemy Ent.CREATURE (12 dims)
            foe_total_inc = (foe_inc_bt4 * seat_alive.unsqueeze(1)).sum(dim=2)
            foe_active = foe_m * active_f.unsqueeze(1)
            c_feats_bt = (
                torch.stack(
                    [
                        _symlog(foe_ehp),
                        (team_dmg_bt / foe_ehp.clamp_min(1.0)).clamp(0.0, 2.0),
                        foe_team_lethal,
                        foe_kill_saves,
                        foe_any_amp_flips,
                        foe_any_tag_flips,
                        foe_any_eng_flips,
                        _symlog((foe_ehp - team_dmg_bt).clamp_min(0.0)),
                        _symlog(cr_blk),
                        (foe_total_inc / 30.0).clamp(0.0, 3.0),
                        foe_already_amped * foe_team_lethal,
                        is_lowest_ehp_foe,
                    ],
                    dim=-1,
                )
                * foe_active.unsqueeze(-1)
            )
            cre_mask = (is_foe_alive & (c_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            cre_feats = c_feats_bt.reshape(BT, COOP2_CRE_DIM).to(dtype)

        return hand_feats, hand_mask, cre_feats, cre_mask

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
        all_rel0: Tensor | None = None,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init 2-branch Table.VARS multiplayer residuals onto ``P_tok`` (``(BT, d)``)."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            hand_feats, hand_mask, cre_feats, cre_mask = pre_feats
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
            hand_feats, hand_mask, cre_feats, cre_mask = self.extract_features(
                tok_types, tok_raw, kid_types, kid_raw, kid_owner, T, BT, B, dtype,
                tok_owner=tok_owner, all_types=types, all_raw=raw, all_rel0=all_rel0,
            )

        out = P_tok
        h_delta = self.hand_out(F.gelu(self.hand_in(self.hand_ln(hand_feats)), approximate="tanh"))
        out = out + h_delta * hand_mask.unsqueeze(-1)
        c_delta = self.cre_out(F.gelu(self.cre_in(self.cre_ln(cre_feats)), approximate="tanh"))
        out = out + c_delta * cre_mask.unsqueeze(-1)
        return out
