"""Zero-initialized pure-Python Multiplayer Co-op Control v1 module (``model.coop_control_v1``).

Applies the battle-tested zero-init 2-layer MLP residual pattern
(``LayerNorm(no-affine) -> Linear(F, H) -> GELU(tanh) -> zero-init Linear(H, d_model, bias=False)``)
directly onto multiplayer tactical tokens in four branches (zero C# SpireHost rebuilds, zero
schema or tokenizer changes, exact ``0.0`` Step-0 forward parity on CPU and CUDA in ``fp32`` and
``bf16``, and exact ``0.0`` no-op on 1-seat solo frames):

1. **Branch 1 — Combat ``Zone.HAND`` ``Ent.CARD`` (24 -> 64 -> ``d_model``)**:
   - Covers all 43 ``MultiplayerOnly`` cards (``AnyAlly`` / ``AllAllies`` / co-op enemy amps /
     team powers) plus cross-seat synergy for regular Attacks, Powers, and Block cards.
   - Exact per-seat teammate triage (``unblocked_dmg = max(0, inc - block)``, lethal rescue flags,
     ``INTERCEPT`` survival margin, ``MIMIC`` / ``DEMONIC_SHIELD`` effective block transfer).
   - Exact turn-sequencing awareness: flags wasted this-turn ally buffs/debuffs when all living
     teammates already ended turn (``ready == 1``), flags active teammate setup/attack windows,
     and rewards attacking enemies affected by ``FLANKING`` / ``KNOCKDOWN`` / ``TAG_TEAM`` / ``UNDERWORLD``.

2. **Branch 2 — Combat ``Ent.SEAT`` (14 -> 48 -> ``d_model``)**:
   - Per-seat incoming damage, unblocked damage, lethal threat, damage severity, block, energy,
     playable attack count, playable co-op setup count, and support powers — directly guiding
     ``AnyAlly`` targeting and seat-order coordination.

3. **Branch 3 — Combat Living Enemy ``Ent.CREATURE`` (10 -> 48 -> ``d_model``)**:
   - Per-enemy multiplayer debuff/combo powers (``FLANKING``, ``KNOCKDOWN``, ``TAG_TEAM``,
     ``UNDERWORLD``), total incoming team damage across all living seats, lethal-contribution flag,
     and active focus-fire window.

4. **Branch 4 — Campfire ``Kind.REST`` ``Ent.OPTION`` (10 -> 32 -> ``d_model``)**:
   - Direct ``MEND`` / ``HEAL`` / ``SMITH`` triage comparing acting seat HP fraction against the
     most injured living teammate's HP fraction and Act Boss proximity.

Strict POMDP: reads ONLY public UI-visible frame tables (``GLOBAL``, ``DECISION``, ``SEATS``,
``CARDS``, ``CREATURES``, ``INTENTS``, ``POWERS``, ``OPTIONS``) and static ``catalog.json`` /
``vocab.json``. Static padded tensor shapes only (ZERO ``.item()``, ZERO host syncs, ZERO Python
loops in forward/extraction) so forward/backward execute identically under eager CPU/CUDA,
``torch.compile(fullgraph=True)``, ``CompiledSpireNet``, and CUDA graphs.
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
    HandFlag,
    IntentCol,
    Kind,
    OptionCol,
    OptionKind,
    PowerCol,
    SeatCol,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

COOP_CONTROL_V1_INIT_SEED = 0x434F5031  # "COP1"
COOP_HAND_DIM = 24
COOP_HAND_HIDDEN = 64
COOP_SEAT_DIM = 14
COOP_SEAT_HIDDEN = 48
COOP_CRE_DIM = 10
COOP_CRE_HIDDEN = 48
COOP_REST_DIM = 10
COOP_REST_HIDDEN = 32
_CC_SINK = 32

# Static card lookup table columns (18 float32 channels, built purely from catalog/vocab)
_C_IS_MP_ONLY = 0
_C_IS_ANY_ALLY = 1
_C_IS_ALL_ALLIES = 2
_C_IS_ATTACK = 3
_C_IS_POWER = 4
_C_IS_ALLY_BLOCK = 5
_C_IS_INTERCEPT = 6
_C_IS_MIMIC = 7
_C_IS_DEMONIC_SHIELD = 8
_C_IS_ALLY_ENERGY_DRAW = 9
_C_IS_ALLY_TURN_BUFF = 10
_C_IS_FOE_COOP_AMP = 11
_C_IS_TEAM_ATK_PAYOFF = 12
_C_IS_COOP_ENGINE_POWER = 13
_C_BLK_BASE = 14
_C_BLK_UPG = 15
_C_REQ_ACTIVE_ALLY = 16
_C_GAINS_BLOCK = 17
COOP_CARD_COLS = 18

_ALLY_BLOCK_CARDS = frozenset((
    "LIFT", "RALLY", "DEMONIC_SHIELD", "BEACON_OF_HOPE", "HIBERNATE", "COVERING_FIRE",
))
_ALLY_ENERGY_DRAW_CARDS = frozenset((
    "BELIEVE_IN_YOU", "ENERGY_SURGE", "HUDDLE_UP", "CONSTELLATION",
    "LARGESSE", "TUTOR", "PLOT", "ENSEMBLE", "IGNITION",
))
_ALLY_TURN_BUFF_CARDS = frozenset((
    "COORDINATE", "FADE", "ENRAPTURE", "CONCOCT", "BLAZE", "YOGA", "BLADE_SYMPHONY", "SELF_DEPRECATE",
))
_FOE_COOP_AMP_CARDS = frozenset((
    "FLANKING", "KNOCKDOWN", "TAG_TEAM", "UNDERWORLD",
))
_TEAM_ATK_PAYOFF_CARDS = frozenset((
    "GANG_UP", "MIDNIGHT", "OUTRAGE", "THE_BALL",
))
_COOP_ENGINE_POWER_CARDS = frozenset((
    "BEACON_OF_HOPE", "CACOPHONY", "COMPOST", "COVERING_FIRE", "HAMMER_TIME",
    "ONE_FOR_ALL", "SNEAKY", "SOULBOUND", "TANK", "IMITATION_LEARNING",
))
_REQ_ACTIVE_ALLY_CARDS = frozenset((
    "BELIEVE_IN_YOU", "ENERGY_SURGE", "HUDDLE_UP", "CONSTELLATION", "COORDINATE",
    "FADE", "ENRAPTURE", "ENSEMBLE", "CONCOCT", "FLANKING", "KNOCKDOWN",
    "TAG_TEAM", "UNDERWORLD", "LARGESSE", "TUTOR", "IMITATION_LEARNING",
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


def build_coop_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build float32 ``(n_card_rows, COOP_CARD_COLS)`` card lookup table purely from catalog/vocab."""
    tbl = np.zeros((n_card_rows, COOP_CARD_COLS), dtype=np.float32)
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
        mc = str(d0.get("multiplayer_constraint") or "")
        tt = str(d0.get("target_type") or "")
        ctype = str(d0.get("type") or "")

        if mc == "MultiplayerOnly":
            tbl[cid, _C_IS_MP_ONLY] = 1.0
        if tt == "AnyAlly":
            tbl[cid, _C_IS_ANY_ALLY] = 1.0
        if tt == "AllAllies":
            tbl[cid, _C_IS_ALL_ALLIES] = 1.0
        if ctype == "Attack":
            tbl[cid, _C_IS_ATTACK] = 1.0
        if ctype == "Power":
            tbl[cid, _C_IS_POWER] = 1.0
        if bool(d0.get("gains_block")):
            tbl[cid, _C_GAINS_BLOCK] = 1.0

        if nm in _ALLY_BLOCK_CARDS:
            tbl[cid, _C_IS_ALLY_BLOCK] = 1.0
        if nm == "INTERCEPT":
            tbl[cid, _C_IS_INTERCEPT] = 1.0
        if nm == "MIMIC":
            tbl[cid, _C_IS_MIMIC] = 1.0
        if nm == "DEMONIC_SHIELD":
            tbl[cid, _C_IS_DEMONIC_SHIELD] = 1.0
        if nm in _ALLY_ENERGY_DRAW_CARDS:
            tbl[cid, _C_IS_ALLY_ENERGY_DRAW] = 1.0
        if nm in _ALLY_TURN_BUFF_CARDS:
            tbl[cid, _C_IS_ALLY_TURN_BUFF] = 1.0
        if nm in _FOE_COOP_AMP_CARDS:
            tbl[cid, _C_IS_FOE_COOP_AMP] = 1.0
        if nm in _TEAM_ATK_PAYOFF_CARDS:
            tbl[cid, _C_IS_TEAM_ATK_PAYOFF] = 1.0
        if nm in _COOP_ENGINE_POWER_CARDS:
            tbl[cid, _C_IS_COOP_ENGINE_POWER] = 1.0
        if nm in _REQ_ACTIVE_ALLY_CARDS:
            tbl[cid, _C_REQ_ACTIVE_ALLY] = 1.0

        v0 = d0.get("vars") if isinstance(d0.get("vars"), Mapping) else {}
        v1 = d1.get("vars") if isinstance(d1.get("vars"), Mapping) else v0
        b0 = v0.get("Block") if isinstance(v0.get("Block"), Mapping) else None
        b1 = v1.get("Block") if isinstance(v1.get("Block"), Mapping) else b0
        if b0 is not None:
            tbl[cid, _C_BLK_BASE] = float(b0.get("base", 0.0) or 0.0)
            tbl[cid, _C_BLK_UPG] = float((b1 or b0).get("base", tbl[cid, _C_BLK_BASE]) or 0.0)

    return tbl


class CoopControlV1Module(nn.Module):
    """Zero-initialized 4-branch multiplayer co-op residual module attached to :class:`~spire.model.SpireNet`."""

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

        card_tbl = build_coop_card_table(catalog, self._n_card_rows)
        self.register_buffer("_card_tbl", torch.from_numpy(card_tbl), persistent=False)
        other_mask = 1.0 - torch.eye(4, dtype=torch.float32)
        self.register_buffer("_other_seat_mask", other_mask, persistent=False)

        # Vocab lookups: Multiplayer Powers
        self._id_pw_flanking = _lookup_id(vocab, "power", "FLANKING_POWER")
        self._id_pw_knockdown = _lookup_id(vocab, "power", "KNOCKDOWN_POWER")
        self._id_pw_tag_team = _lookup_id(vocab, "power", "TAG_TEAM_POWER")
        self._id_pw_underworld = _lookup_id(vocab, "power", "UNDERWORLD_POWER")
        self._id_pw_beacon = _lookup_id(vocab, "power", "BEACON_OF_HOPE_POWER")
        self._id_pw_tank = _lookup_id(vocab, "power", "TANK_POWER")
        self._id_pw_sneaky = _lookup_id(vocab, "power", "SNEAKY_POWER")
        self._id_pw_imitation = _lookup_id(vocab, "power", "IMITATION_LEARNING_POWER")

        # Vocab lookups: Rest option keys (resolved to Ent.OPTION derived "key" global ID)
        rest_off = int(layout.opt_key_off[int(OptionKind.REST_OPTION)])
        rest_rows = int(layout.opt_key_rows[int(OptionKind.REST_OPTION)])
        m_id = _lookup_id(vocab, "rest_option", "MEND")
        h_id = _lookup_id(vocab, "rest_option", "HEAL")
        s_id = _lookup_id(vocab, "rest_option", "SMITH")
        self._opt_key_mend = (rest_off + m_id) if (0 < m_id < rest_rows) else 0
        self._opt_key_heal = (rest_off + h_id) if (0 < h_id < rest_rows) else 0
        self._opt_key_smith = (rest_off + s_id) if (0 < s_id < rest_rows) else 0

        # Schema slot indices from TokenLayout
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_n_seats = layout.slot(Ent.GLOBAL, G.N_SEATS)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)
        self._g_floor = layout.slot(Ent.GLOBAL, G.TOTAL_FLOOR)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._dec_kind = layout.slot(Ent.DECISION, G.KIND)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_max_hp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_alive = layout.slot(Ent.SEAT, SeatCol.ALIVE)
        self._s_ready = layout.slot(Ent.SEAT, SeatCol.READY_TO_END_TURN)
        self._s_exhaust = layout.slot(Ent.SEAT, SeatCol.EXHAUST_COUNT)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._in_hits = layout.slot(Ent.INTENT, IntentCol.HITS)
        self._in_dmg0 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0)
        self._in_dmg1 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1)
        self._in_dmg2 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2)
        self._in_dmg3 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3)

        self._opt_kind = layout.slot(Ent.OPTION, OptionCol.KIND)
        self._opt_key = layout.derived_slot[Ent.OPTION]["key"]

        # Branch 1: Combat Zone.HAND Ent.CARD (24 -> 64 -> d_model @ 0.0)
        self.hand_ln = nn.LayerNorm(COOP_HAND_DIM, elementwise_affine=False)
        self.hand_in = nn.Linear(COOP_HAND_DIM, COOP_HAND_HIDDEN)
        self.hand_out = nn.Linear(COOP_HAND_HIDDEN, self.d_model, bias=False)

        # Branch 2: Combat Ent.SEAT (14 -> 48 -> d_model @ 0.0)
        self.seat_ln = nn.LayerNorm(COOP_SEAT_DIM, elementwise_affine=False)
        self.seat_in = nn.Linear(COOP_SEAT_DIM, COOP_SEAT_HIDDEN)
        self.seat_out = nn.Linear(COOP_SEAT_HIDDEN, self.d_model, bias=False)

        # Branch 3: Combat Living Enemy Ent.CREATURE (10 -> 48 -> d_model @ 0.0)
        self.cre_ln = nn.LayerNorm(COOP_CRE_DIM, elementwise_affine=False)
        self.cre_in = nn.Linear(COOP_CRE_DIM, COOP_CRE_HIDDEN)
        self.cre_out = nn.Linear(COOP_CRE_HIDDEN, self.d_model, bias=False)

        # Branch 4: Campfire Kind.REST Ent.OPTION (10 -> 32 -> d_model @ 0.0)
        self.rest_ln = nn.LayerNorm(COOP_REST_DIM, elementwise_affine=False)
        self.rest_in = nn.Linear(COOP_REST_DIM, COOP_REST_HIDDEN)
        self.rest_out = nn.Linear(COOP_REST_HIDDEN, self.d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        return ("hand_out.weight", "seat_out.weight", "cre_out.weight", "rest_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        g = torch.Generator().manual_seed(COOP_CONTROL_V1_INIT_SEED)
        for lin_in, lin_out in (
            (self.hand_in, self.hand_out),
            (self.seat_in, self.seat_out),
            (self.cre_in, self.cre_out),
            (self.rest_in, self.rest_out),
        ):
            lin_in.weight.copy_(torch.empty(lin_in.weight.shape).normal_(0.0, init_std, generator=g))
            lin_in.bias.zero_()
            lin_out.weight.zero_()

    def _accum_pw_int(
        self,
        src_types: Tensor,
        src_raw: Tensor,
        src_owner: Tensor,
        is_player_cre_flat: Tensor,
        player_cre_seat_flat: Tensor,
        is_foe_alive_flat: Tensor,
        B: int,
        T: int,
        BT: int,
        seat_pw_b4: Tensor,
        foe_pw_bt: Tensor,
        inc_b4: Tensor,
        foe_inc_bt4: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Accumulate per-seat co-op powers, per-enemy co-op powers, and per-seat/per-enemy intents."""
        dev = src_types.device
        M = src_types.shape[0]
        sink = _CC_SINK if dev.type == "cuda" else 1
        sink_b_rows = B + (torch.arange(M, device=dev) & (sink - 1))
        sink_b4_rows = B * 4 + (torch.arange(M, device=dev) & (sink - 1))
        sink_bt_rows = BT + (torch.arange(M, device=dev) & (sink - 1))

        own_valid = (src_owner >= 0) & (src_owner < BT)
        own_safe = torch.where(own_valid, src_owner, 0)
        b_src = (own_safe // T).clamp(0, B - 1)

        is_pw = (src_types == int(Ent.POWER)) & own_valid
        pw_pid = src_raw[:, self._pw_pid].long()
        pw_amt = src_raw[:, self._pw_amt].float().clamp_min(0.0)

        def _peq(pid: int) -> Tensor:
            return (pw_pid > 0) & (pw_pid == pid)

        # Player-seat co-op powers: (B, 4, 4) -> [beacon, tank, sneaky, imitation]
        pw_on_p = is_pw & is_player_cre_flat[own_safe]
        p_seat = player_cre_seat_flat[own_safe].clamp(0, 3)
        p_b4_idx = b_src * 4 + p_seat
        p_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_beacon), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_tank), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_sneaky), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_imitation), pw_amt.clamp_min(1.0), 0.0),
            ],
            dim=1,
        ) * pw_on_p.float().unsqueeze(1)
        seat_pw_b4 = seat_pw_b4 + torch.zeros((B * 4 + sink, 4), device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_p, p_b4_idx, sink_b4_rows), p_vals
        )[: B * 4].view(B, 4, 4)

        # Enemy co-op debuff powers: (BT, 4) -> [flanking, knockdown, tag_team, underworld]
        pw_on_e = is_pw & is_foe_alive_flat[own_safe]
        e_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_flanking), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_knockdown), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_tag_team), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_underworld), pw_amt.clamp_min(1.0), 0.0),
            ],
            dim=1,
        ) * pw_on_e.float().unsqueeze(1)
        foe_pw_bt = foe_pw_bt + torch.zeros((BT + sink, 4), device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_e, own_safe, sink_bt_rows), e_vals
        )[:BT]

        # Intents targeting all 4 seats from living enemies
        is_int_e = (src_types == int(Ent.INTENT)) & own_valid & is_foe_alive_flat[own_safe]
        hits = src_raw[:, self._in_hits].float().clamp_min(1.0).unsqueeze(1)
        dmgs = torch.stack(
            [
                src_raw[:, self._in_dmg0].float(),
                src_raw[:, self._in_dmg1].float(),
                src_raw[:, self._in_dmg2].float(),
                src_raw[:, self._in_dmg3].float(),
            ],
            dim=1,
        ).clamp_min(0.0)
        inc_m4 = torch.where(is_int_e.unsqueeze(1), dmgs * hits, 0.0)
        inc_b4 = inc_b4 + torch.zeros((B + sink, 4), device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_int_e, b_src, sink_b_rows), inc_m4
        )[:B]
        foe_inc_bt4 = foe_inc_bt4 + torch.zeros((BT + sink, 4), device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_int_e, own_safe, sink_bt_rows), inc_m4
        )[:BT]

        return seat_pw_b4, foe_pw_bt, inc_b4, foe_inc_bt4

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
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad 4-branch multiplayer feature & active-mask extraction.

        Returns ONLY flat ``(BT, F)`` / ``(BT,)`` tensors in ``dtype``:
        ``(hand_feats, hand_mask, seat_feats, seat_mask, cre_feats, cre_mask, rest_feats, rest_mask)``.
        """
        dev = tok_types.device
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)

            # ---- 1. GLOBAL / DECISION context (B,) ----
            is_glob_bt = tt == int(Ent.GLOBAL)
            n_seats_b = torch.where(is_glob_bt, tr[:, :, self._g_n_seats].long(), 0).sum(dim=1)
            is_multi_b = n_seats_b > 1
            in_combat_b = (torch.where(is_glob_bt, tr[:, :, self._g_in_combat].long(), 0).sum(dim=1) > 0) & is_multi_b
            combat_round_b = (
                torch.where(is_glob_bt, tr[:, :, self._g_round].float().clamp_min(1.0), 0.0).sum(dim=1).clamp_min(1.0)
            )
            total_floor_b = torch.where(is_glob_bt, tr[:, :, self._g_floor].float().clamp_min(0.0), 0.0).sum(dim=1)

            is_dec_bt = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            dec_kind_b = torch.where(is_dec_bt, tr[:, :, self._dec_kind].long(), 0).sum(dim=1)
            is_rest_b = (dec_kind_b == int(Kind.REST)) & is_multi_b

            # ---- 2. Per-Seat Public State (B, 4) ----
            is_seat_bt = tt == int(Ent.SEAT)
            s_id_bt = tr[:, :, self._s_seat].long().clamp(0, 3)
            seat_oh = F.one_hot(s_id_bt, 4).float() * is_seat_bt.float().unsqueeze(-1)  # (B, T, 4)

            seat_hp_b4 = (seat_oh * tr[:, :, self._s_hp].float().clamp_min(0.0).unsqueeze(-1)).sum(dim=1)
            seat_mhp_b4 = (seat_oh * tr[:, :, self._s_max_hp].float().clamp_min(0.0).unsqueeze(-1)).sum(dim=1).clamp_min(1.0)
            seat_hp_frac_b4 = (seat_hp_b4 / seat_mhp_b4).clamp(0.0, 1.0)
            seat_blk_b4 = (seat_oh * tr[:, :, self._s_block].float().clamp_min(0.0).unsqueeze(-1)).sum(dim=1)
            seat_en_b4 = (seat_oh * tr[:, :, self._s_energy].float().clamp_min(0.0).unsqueeze(-1)).sum(dim=1)
            seat_alive_b4 = ((seat_oh * (tr[:, :, self._s_alive] == 1).float().unsqueeze(-1)).sum(dim=1) > 0.5).float()
            seat_ready_b4 = ((seat_oh * (tr[:, :, self._s_ready] == 1).float().unsqueeze(-1)).sum(dim=1) > 0.5).float()
            seat_exh_b4 = (seat_oh * tr[:, :, self._s_exhaust].float().clamp_min(0.0).unsqueeze(-1)).sum(dim=1)
            team_exh_b = seat_exh_b4.sum(dim=1)  # (B,)

            # ---- 3. Creatures + Powers + Intents ----
            is_player_cre_bt = (tt == int(Ent.CREATURE)) & (tr[:, :, self._cr_kind] == int(CreatureKind.PLAYER))
            is_player_cre_flat = is_player_cre_bt.reshape(BT)
            player_cre_seat_flat = tr[:, :, self._cr_seat].long().clamp(0, 3).reshape(BT)

            foe_hp_bt = tr[:, :, self._cr_hp].float()
            is_foe_alive_bt = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.ENEMY))
                & (tr[:, :, self._cr_alive] == 1)
                & (foe_hp_bt > 0.0)
                & in_combat_b.unsqueeze(1)
            )
            is_foe_alive_flat = is_foe_alive_bt.reshape(BT)

            seat_pw_b4 = torch.zeros((B, 4, 4), device=dev, dtype=torch.float32)
            foe_pw_flat = torch.zeros((BT, 4), device=dev, dtype=torch.float32)
            inc_b4 = torch.zeros((B, 4), device=dev, dtype=torch.float32)
            foe_inc_flat4 = torch.zeros((BT, 4), device=dev, dtype=torch.float32)

            if kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0:
                seat_pw_b4, foe_pw_flat, inc_b4, foe_inc_flat4 = self._accum_pw_int(
                    kid_types, kid_raw, kid_owner, is_player_cre_flat, player_cre_seat_flat, is_foe_alive_flat,
                    B, T, BT, seat_pw_b4, foe_pw_flat, inc_b4, foe_inc_flat4,
                )
            if tok_owner is not None:
                seat_pw_b4, foe_pw_flat, inc_b4, foe_inc_flat4 = self._accum_pw_int(
                    tok_types, tok_raw, tok_owner, is_player_cre_flat, player_cre_seat_flat, is_foe_alive_flat,
                    B, T, BT, seat_pw_b4, foe_pw_flat, inc_b4, foe_inc_flat4,
                )

            foe_pw_bt4 = foe_pw_flat.view(B, T, 4)
            foe_inc_bt4 = foe_inc_flat4.view(B, T, 4)
            foe_flank_bt = (foe_pw_bt4[:, :, 0] > 0.5).float()
            foe_knock_bt = foe_pw_bt4[:, :, 1]
            foe_tag_bt = foe_pw_bt4[:, :, 2]
            foe_under_bt = foe_pw_bt4[:, :, 3]
            foe_any_amp_bt = (
                (foe_flank_bt > 0.5) | (foe_knock_bt > 0.5) | (foe_tag_bt > 0.5) | (foe_under_bt > 0.5)
            ).float() * is_foe_alive_bt.float()
            any_foe_amp_b = foe_any_amp_bt.amax(dim=1)  # (B,)

            seat_beacon_b4 = (seat_pw_b4[:, :, 0] > 0.5).float()
            seat_tank_b4 = (seat_pw_b4[:, :, 1] > 0.5).float()
            seat_sneaky_b4 = (seat_pw_b4[:, :, 2] > 0.5).float()
            seat_imit_b4 = (seat_pw_b4[:, :, 3] > 0.5).float()
            seat_support_pw_b4 = ((seat_beacon_b4 + seat_tank_b4 + seat_sneaky_b4) > 0.5).float()

            # Per-seat unblocked incoming damage & exact lethal flag
            seat_unblk_b4 = (inc_b4 - seat_blk_b4).clamp_min(0.0) * seat_alive_b4
            seat_lethal_b4 = ((seat_alive_b4 > 0.5) & (seat_unblk_b4 >= seat_hp_b4) & (seat_unblk_b4 > 0.0)).float()

            # ---- 4. Card Table Lookup & Per-Seat Hand Playables (B, 4) ----
            c_id_bt = tr[:, :, self._c_id].long().clamp(0, self._n_card_rows - 1)
            cm = self._card_tbl[c_id_bt]  # (B, T, 18)
            c_upg_bt = (tr[:, :, self._c_upg] > 0).float()
            c_seat_bt = tr[:, :, self._c_seat].long().clamp(0, 3)
            is_hand_bt = (
                (tt == int(Ent.CARD))
                & (tr[:, :, self._c_zone] == int(Zone.HAND))
                & in_combat_b.unsqueeze(1)
            )
            can_play_bt = is_hand_bt & ((tr[:, :, self._c_hflags].int() & int(HandFlag.CAN_PLAY)) != 0)
            can_play_f = can_play_bt.float()
            c_oh = F.one_hot(c_seat_bt, 4).float() * can_play_f.unsqueeze(-1)  # (B, T, 4)
            is_setup_card = (
                (cm[:, :, _C_IS_FOE_COOP_AMP] > 0.5)
                | (cm[:, :, _C_IS_ALLY_TURN_BUFF] > 0.5)
                | (cm[:, :, _C_IS_ALLY_ENERGY_DRAW] > 0.5)
                | (cm[:, :, _C_IS_ALLY_BLOCK] > 0.5)
                | (cm[:, :, _C_IS_INTERCEPT] > 0.5)
            ).float()
            play_atk_b4 = (c_oh * cm[:, :, _C_IS_ATTACK].unsqueeze(-1)).sum(dim=1)
            play_setup_b4 = (c_oh * is_setup_card.unsqueeze(-1)).sum(dim=1)

            # ---- 5. Teammate Aggregates for Every Seat s in 0..3 via (B, 4, 4) ----
            ally_alive_b44 = self._other_seat_mask.unsqueeze(0) * seat_alive_b4.unsqueeze(1)  # (B, 4, 4)
            unready_f_b4 = (1.0 - seat_ready_b4) * seat_alive_b4
            ally_unready_b44 = ally_alive_b44 * unready_f_b4.unsqueeze(1)

            any_ally_unready_b4 = ally_unready_b44.amax(dim=2)
            unready_ally_en_b4 = (ally_unready_b44 * seat_en_b4.unsqueeze(1)).sum(dim=2)
            unready_ally_atk_b4 = (ally_unready_b44 * play_atk_b4.unsqueeze(1)).sum(dim=2)
            unready_ally_setup_b4 = (ally_unready_b44 * play_setup_b4.unsqueeze(1)).sum(dim=2)
            max_ally_unblk_b4 = (ally_alive_b44 * seat_unblk_b4.unsqueeze(1)).amax(dim=2)
            max_ally_inc_b4 = (ally_alive_b44 * inc_b4.unsqueeze(1)).amax(dim=2)
            sum_ally_unblk_b4 = (ally_alive_b44 * seat_unblk_b4.unsqueeze(1)).sum(dim=2)
            any_ally_lethal_b4 = (ally_alive_b44 * seat_lethal_b4.unsqueeze(1)).amax(dim=2)
            max_ally_blk_b4 = (ally_alive_b44 * seat_blk_b4.unsqueeze(1)).amax(dim=2)
            ally_has_imit_b4 = (ally_alive_b44 * seat_imit_b4.unsqueeze(1)).amax(dim=2)

            has_living_ally_b4 = ally_alive_b44.amax(dim=2) > 0.5
            ally_min_hp_raw_b4 = torch.where(
                ally_alive_b44 > 0.5, seat_hp_frac_b4.unsqueeze(1).expand(B, 4, 4), 2.0
            ).amin(dim=2)
            ally_min_hp_frac_b4 = torch.where(has_living_ally_b4, ally_min_hp_raw_b4.clamp(0.0, 1.0), 1.0)

            # ---- 6. Branch 1: Combat Zone.HAND Ent.CARD (24 dims) ----
            def _gather_card_seat(tbl_b4: Tensor) -> Tensor:
                return tbl_b4.gather(1, c_seat_bt)

            own_is_act_bt = (c_seat_bt == act_seat_b.unsqueeze(1)).float()
            own_hp_bt = _gather_card_seat(seat_hp_b4)
            own_blk_bt = _gather_card_seat(seat_blk_b4)
            own_inc_bt = _gather_card_seat(inc_b4)
            own_unblk_bt = _gather_card_seat(seat_unblk_b4)
            own_beacon_bt = _gather_card_seat(seat_beacon_b4)

            c_ally_unready = _gather_card_seat(any_ally_unready_b4)
            c_ally_en = _gather_card_seat(unready_ally_en_b4)
            c_ally_atk = _gather_card_seat(unready_ally_atk_b4)
            c_ally_setup = _gather_card_seat(unready_ally_setup_b4)
            c_max_ally_unblk = _gather_card_seat(max_ally_unblk_b4)
            c_max_ally_inc = _gather_card_seat(max_ally_inc_b4)
            c_sum_ally_unblk = _gather_card_seat(sum_ally_unblk_b4)
            c_ally_lethal = _gather_card_seat(any_ally_lethal_b4)
            c_max_ally_blk = _gather_card_seat(max_ally_blk_b4)
            c_ally_imit = _gather_card_seat(ally_has_imit_b4)

            card_blk_bt = torch.where(c_upg_bt > 0.5, cm[:, :, _C_BLK_UPG], cm[:, :, _C_BLK_BASE])
            intercept_margin_bt = (
                (own_hp_bt + own_blk_bt + card_blk_bt - own_inc_bt - c_max_ally_inc) / 30.0
            ).clamp(-2.0, 2.0)
            inv_round_b1 = (1.0 / combat_round_b).clamp(0.0, 1.0).unsqueeze(1)
            is_hand_f = is_hand_bt.float()

            hand_feats_bt = (
                torch.stack(
                    [
                        cm[:, :, _C_IS_MP_ONLY],                                                                     # 0
                        cm[:, :, _C_IS_ANY_ALLY],                                                                    # 1
                        cm[:, :, _C_IS_ALL_ALLIES],                                                                  # 2
                        can_play_f,                                                                                  # 3
                        own_is_act_bt,                                                                               # 4
                        c_ally_unready,                                                                              # 5
                        cm[:, :, _C_REQ_ACTIVE_ALLY] * (1.0 - c_ally_unready),                                       # 6
                        cm[:, :, _C_REQ_ACTIVE_ALLY] * c_ally_unready * _symlog(c_ally_en),                          # 7
                        (cm[:, :, _C_IS_FOE_COOP_AMP] + cm[:, :, _C_IS_ALLY_TURN_BUFF]).clamp(0.0, 1.0)
                        * c_ally_unready * (c_ally_atk / 4.0).clamp(0.0, 2.0),                                       # 8
                        cm[:, :, _C_IS_ALLY_BLOCK] * _symlog(c_max_ally_unblk),                                      # 9
                        cm[:, :, _C_IS_ALLY_BLOCK] * c_ally_lethal,                                                  # 10
                        cm[:, :, _C_IS_ALL_ALLIES] * cm[:, :, _C_IS_ALLY_BLOCK] * _symlog(c_sum_ally_unblk),         # 11
                        cm[:, :, _C_IS_INTERCEPT] * c_ally_lethal,                                                   # 12
                        cm[:, :, _C_IS_INTERCEPT] * intercept_margin_bt,                                             # 13
                        cm[:, :, _C_IS_MIMIC] * _symlog(torch.minimum(c_max_ally_blk, own_unblk_bt)),                # 14
                        cm[:, :, _C_IS_DEMONIC_SHIELD] * _symlog(torch.minimum(own_blk_bt, c_max_ally_unblk)),       # 15
                        cm[:, :, _C_IS_ATTACK] * any_foe_amp_b.unsqueeze(1),                                         # 16
                        cm[:, :, _C_IS_ATTACK] * (c_ally_setup > 0.5).float(),                                       # 17
                        cm[:, :, _C_IS_TEAM_ATK_PAYOFF] * _symlog(team_exh_b.unsqueeze(1)),                          # 18
                        cm[:, :, _C_IS_POWER] * c_ally_imit,                                                         # 19
                        cm[:, :, _C_GAINS_BLOCK] * own_beacon_bt,                                                    # 20
                        cm[:, :, _C_IS_COOP_ENGINE_POWER] * inv_round_b1,                                            # 21
                        _symlog(own_unblk_bt),                                                                       # 22
                        _symlog(c_max_ally_unblk),                                                                   # 23
                    ],
                    dim=-1,
                )
                * is_hand_f.unsqueeze(-1)
            )
            hand_mask = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            hand_feats = hand_feats_bt.reshape(BT, COOP_HAND_DIM).to(dtype)

            # ---- 7. Branch 2: Combat Ent.SEAT (14 dims) ----
            is_seat_cmb_bt = is_seat_bt & in_combat_b.unsqueeze(1)
            is_seat_cmb_f = is_seat_cmb_bt.float()

            def _gather_seat(tbl_b4: Tensor) -> Tensor:
                return tbl_b4.gather(1, s_id_bt)

            s_inc = _gather_seat(inc_b4)
            s_unblk = _gather_seat(seat_unblk_b4)
            s_hp = _gather_seat(seat_hp_b4).clamp_min(1.0)
            seat_feats_bt = (
                torch.stack(
                    [
                        (s_id_bt == act_seat_b.unsqueeze(1)).float(),                                                # 0
                        _gather_seat(seat_alive_b4),                                                                 # 1
                        _gather_seat(seat_ready_b4),                                                                 # 2
                        _gather_seat(seat_hp_frac_b4),                                                               # 3
                        _symlog(s_inc),                                                                              # 4
                        _symlog(s_unblk),                                                                            # 5
                        _gather_seat(seat_lethal_b4),                                                                # 6
                        (s_unblk / s_hp).clamp(0.0, 2.0),                                                            # 7
                        _symlog(_gather_seat(seat_blk_b4)),                                                          # 8
                        _symlog(_gather_seat(seat_en_b4)),                                                           # 9
                        (_gather_seat(play_atk_b4) / 4.0).clamp(0.0, 2.0),                                           # 10
                        (_gather_seat(play_setup_b4) / 3.0).clamp(0.0, 2.0),                                         # 11
                        _gather_seat(seat_support_pw_b4),                                                            # 12
                        _gather_seat(any_ally_lethal_b4),                                                            # 13
                    ],
                    dim=-1,
                )
                * is_seat_cmb_f.unsqueeze(-1)
            )
            seat_mask = (is_seat_cmb_bt & (seat_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            seat_feats = seat_feats_bt.reshape(BT, COOP_SEAT_DIM).to(dtype)

            # ---- 8. Branch 3: Combat Living Enemy Ent.CREATURE (10 dims) ----
            is_foe_f = is_foe_alive_bt.float()
            foe_team_inc_bt = (foe_inc_bt4 * seat_alive_b4.unsqueeze(1)).sum(dim=2)
            foe_threat_lethal_bt = (
                ((foe_inc_bt4 > 0.0) & (seat_lethal_b4.unsqueeze(1) > 0.5)).any(dim=2).float()
            )
            total_unready_atk_b1 = ((1.0 - seat_ready_b4) * seat_alive_b4 * play_atk_b4).sum(dim=1, keepdim=True)
            n_living_b1 = seat_alive_b4.sum(dim=1, keepdim=True)

            cre_feats_bt = (
                torch.stack(
                    [
                        foe_flank_bt,                                                                                # 0
                        _symlog(foe_knock_bt),                                                                       # 1
                        _symlog(foe_tag_bt),                                                                         # 2
                        _symlog(foe_under_bt),                                                                       # 3
                        foe_any_amp_bt,                                                                              # 4
                        _symlog(foe_team_inc_bt),                                                                    # 5
                        foe_threat_lethal_bt,                                                                        # 6
                        _symlog(foe_hp_bt.clamp_min(0.0)),                                                           # 7
                        foe_any_amp_bt * (total_unready_atk_b1 / 4.0).clamp(0.0, 2.0),                               # 8
                        ((n_living_b1 - 1.0).clamp_min(0.0) / 3.0).clamp(0.0, 1.0).expand(B, T),                     # 9
                    ],
                    dim=-1,
                )
                * is_foe_f.unsqueeze(-1)
            )
            cre_mask = (is_foe_alive_bt & (cre_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            cre_feats = cre_feats_bt.reshape(BT, COOP_CRE_DIM).to(dtype)

            # ---- 9. Branch 4: Campfire Kind.REST Ent.OPTION (10 dims) ----
            is_rest_opt_bt = (
                (tt == int(Ent.OPTION))
                & (tr[:, :, self._opt_kind] == int(OptionKind.REST_OPTION))
                & is_rest_b.unsqueeze(1)
            )
            is_rest_opt_f = is_rest_opt_bt.float()
            opt_key_bt = tr[:, :, self._opt_key].long()
            is_mend_bt = ((self._opt_key_mend > 0) & (opt_key_bt == self._opt_key_mend)).float()
            is_heal_bt = ((self._opt_key_heal > 0) & (opt_key_bt == self._opt_key_heal)).float()
            is_smith_bt = ((self._opt_key_smith > 0) & (opt_key_bt == self._opt_key_smith)).float()

            act_hp_frac_b1 = seat_hp_frac_b4.gather(1, act_seat_b.unsqueeze(1))  # (B, 1)
            act_ally_min_hp_b1 = ally_min_hp_frac_b4.gather(1, act_seat_b.unsqueeze(1))  # (B, 1)
            boss_prox_b1 = ((total_floor_b % 16.0) / 16.0).clamp(0.0, 1.0).unsqueeze(1)
            mend_asym_bt = is_mend_bt * (act_hp_frac_b1 - act_ally_min_hp_b1).clamp(-1.0, 1.0)
            mend_rescue_bt = is_mend_bt * ((act_hp_frac_b1 > 0.72) & (act_ally_min_hp_b1 < 0.55)).float()

            rest_feats_bt = (
                torch.stack(
                    [
                        is_mend_bt,                                                                                  # 0
                        is_heal_bt,                                                                                  # 1
                        is_smith_bt,                                                                                 # 2
                        act_hp_frac_b1.expand(B, T),                                                                 # 3
                        (1.0 - act_hp_frac_b1).expand(B, T),                                                         # 4
                        act_ally_min_hp_b1.expand(B, T),                                                             # 5
                        (1.0 - act_ally_min_hp_b1).expand(B, T),                                                     # 6
                        mend_asym_bt,                                                                                # 7
                        mend_rescue_bt,                                                                              # 8
                        boss_prox_b1.expand(B, T),                                                                   # 9
                    ],
                    dim=-1,
                )
                * is_rest_opt_f.unsqueeze(-1)
            )
            rest_mask = (is_rest_opt_bt & (rest_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            rest_feats = rest_feats_bt.reshape(BT, COOP_REST_DIM).to(dtype)

        return hand_feats, hand_mask, seat_feats, seat_mask, cre_feats, cre_mask, rest_feats, rest_mask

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
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init 4-branch multiplayer residuals onto ``P_tok`` (``(BT, d)``)."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            hand_feats, hand_mask, seat_feats, seat_mask, cre_feats, cre_mask, rest_feats, rest_mask = pre_feats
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
            hand_feats, hand_mask, seat_feats, seat_mask, cre_feats, cre_mask, rest_feats, rest_mask = (
                self.extract_features(
                    tok_types, tok_raw, kid_types, kid_raw, kid_owner, T, BT, B, dtype, tok_owner=tok_owner,
                )
            )

        out = P_tok
        h_hand = self.hand_out(F.gelu(self.hand_in(self.hand_ln(hand_feats)), approximate="tanh"))
        out = out + h_hand * hand_mask.unsqueeze(-1)
        h_seat = self.seat_out(F.gelu(self.seat_in(self.seat_ln(seat_feats)), approximate="tanh"))
        out = out + h_seat * seat_mask.unsqueeze(-1)
        h_cre = self.cre_out(F.gelu(self.cre_in(self.cre_ln(cre_feats)), approximate="tanh"))
        out = out + h_cre * cre_mask.unsqueeze(-1)
        h_rest = self.rest_out(F.gelu(self.rest_in(self.rest_ln(rest_feats)), approximate="tanh"))
        out = out + h_rest * rest_mask.unsqueeze(-1)
        return out
