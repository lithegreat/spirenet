"""Auto-parsed Relic Mechanism Prior & Zero-Hop Global Relic Trigger State (zero-gated lossless module).

Solves two empirical blind spots measured across 4,000 official C# A10 games:
  1. ``RelicCol.COUNTER`` symlog compression squashes discrete trigger boundaries (e.g. BOOK_OF_FIVE_RINGS
     counter=4 vs 3 -> +20 HP on next card; PEN_NIB / NUNCHAKU counter=9 vs 8 -> 2x Attack / +1 Energy).
  2. Multi-hop attention dilution between ``Ent.RELIC``, ``Ent.SEAT``, and actions without a relic source
     (``END_TURN`` with ICE_CREAM / POCKETWATCH / ART_OF_WAR / PARRYING_SHIELD, ``SKIP`` with
     BOOK_OF_FIVE_RINGS).

All mechanism tags and integer thresholds are auto-parsed deterministically from ``catalog.json``
(``text`` + ``vars``) across all 316 relics. Zero-initialized gates guarantee bit-identical forward
outputs at checkpoint migration with <0.5% extra parameters and zero tokenizer/host/shape changes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CreatureCol,
    CreatureKind,
    ItemZone,
    OrbCol,
    PotionCol,
    PotionFlag,
    PowerCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    TurnCol,
    Zone,
)
from .tokenize import Ent, TokenLayout
from .vocab import Catalog

# Shared seat_b column indices (16 cols extracted in one index_select + spread-sink index_add)
S_HP = 0
S_MAXHP = 1
S_BLOCK = 2
S_ENERGY = 3
S_HAND = 4
S_CARDS_P = 5
S_ATK_P = 6
S_GOLD = 7
S_ORB_CAP = 8
S_POT_SLOTS = 9
S_STARS = 10
S_STARS_G = 11
S_ARR_AVAIL = 12
S_MELODY = 13
S_DRAW = 14
S_EXHAUST = 15

# Spread-sink scratch sizes on CUDA (eliminates atomic contention on masked-out rows)
MECH_SINK_B = 1024
MECH_SINK_BT = 1024


def _opt_orb_id(vocab: Any, name: str) -> int:
    if vocab is None or "orb" not in vocab.categories:
        return -1
    return int(vocab["orb"].index.get(name, -1))


def build_orb_type_table(layout: TokenLayout, catalog: Catalog | None) -> tuple[Tensor, int]:
    """Return (orb_type_tbl (n_orb_rows, 5) float32 [frost, light, dark, plas, glass], n_orb_rows)."""
    n_orb_rows = layout.regions["orb"][1] if "orb" in layout.regions else 2
    tbl = torch.zeros((n_orb_rows, 5), dtype=torch.float32)
    vocab = catalog.vocab if catalog is not None else None
    ids = [
        _opt_orb_id(vocab, "FROST_ORB"),
        _opt_orb_id(vocab, "LIGHTNING_ORB"),
        _opt_orb_id(vocab, "DARK_ORB"),
        _opt_orb_id(vocab, "PLASMA_ORB"),
        _opt_orb_id(vocab, "GLASS_ORB"),
    ]
    if ids[0] < 0:
        ids = [
            _opt_orb_id(vocab, "FROST"),
            _opt_orb_id(vocab, "LIGHTNING"),
            _opt_orb_id(vocab, "DARK"),
            _opt_orb_id(vocab, "PLASMA"),
            _opt_orb_id(vocab, "GLASS"),
        ]
    for col, oid in enumerate(ids):
        if 0 < oid < n_orb_rows:
            tbl[oid, col] = 1.0
    return tbl, n_orb_rows


@dataclass(frozen=True)
class MechSlots:
    """Static TokenLayout slot indices shared by RelicMech, ClassMech, and TacticalMech."""

    s_seat: int
    s_acts: int
    r_seat: int
    r_zone: int
    r_flags: int
    cr_kind: int
    cr_seat: int
    cr_hp: int
    cr_block: int
    cr_alive: int
    cr_hit: int
    pw_pid: int
    pw_amt: int
    orb_seat: int
    orb_pos: int
    orb_id: int
    orb_pas: int
    orb_evo: int
    c_zone: int
    c_seat: int
    pt_zone: int
    pt_seat: int
    pt_flags: int
    has_turn: bool
    n_orb_rows: int
    seat_cols_tuple: tuple[int, ...]
    turn_cols_tuple: tuple[int, ...]

    @staticmethod
    def from_layout(layout: TokenLayout) -> "MechSlots":
        has_turn = Ent.TURN in layout.specs
        turn_cols = (
            (
                layout.slot(Ent.TURN, TurnCol.INCOMING),
                layout.slot(Ent.TURN, TurnCol.END_BLOCK),
                layout.slot(Ent.TURN, TurnCol.END_DMG),
                layout.slot(Ent.TURN, TurnCol.HP_LOSS_NOW),
            )
            if has_turn
            else ()
        )
        seat_cols = (
            layout.slot(Ent.SEAT, SeatCol.HP),
            layout.slot(Ent.SEAT, SeatCol.MAX_HP),
            layout.slot(Ent.SEAT, SeatCol.BLOCK),
            layout.slot(Ent.SEAT, SeatCol.ENERGY),
            layout.slot(Ent.SEAT, SeatCol.HAND_COUNT),
            layout.slot(Ent.SEAT, SeatCol.CARDS_PLAYED_TURN),
            layout.slot(Ent.SEAT, SeatCol.ATTACKS_PLAYED_TURN),
            layout.slot(Ent.SEAT, SeatCol.GOLD),
            layout.slot(Ent.SEAT, SeatCol.ORB_CAPACITY),
            layout.slot(Ent.SEAT, SeatCol.POTION_SLOTS),
            layout.slot(Ent.SEAT, SeatCol.STARS),
            layout.slot(Ent.SEAT, SeatCol.STARS_GAINED_TURN),
            layout.slot(Ent.SEAT, SeatCol.ARROWS_AVAILABLE),
            layout.slot(Ent.SEAT, SeatCol.MELODY_BITS),
            layout.slot(Ent.SEAT, SeatCol.DRAW_COUNT),
            layout.slot(Ent.SEAT, SeatCol.EXHAUST_COUNT),
        )
        return MechSlots(
            s_seat=layout.slot(Ent.SEAT, SeatCol.SEAT),
            s_acts=layout.slot(Ent.SEAT, "acts"),
            r_seat=layout.slot(Ent.RELIC, RelicCol.SEAT),
            r_zone=layout.slot(Ent.RELIC, RelicCol.ZONE),
            r_flags=layout.slot(Ent.RELIC, RelicCol.FLAGS),
            cr_kind=layout.slot(Ent.CREATURE, CreatureCol.KIND),
            cr_seat=layout.slot(Ent.CREATURE, CreatureCol.SEAT),
            cr_hp=layout.slot(Ent.CREATURE, CreatureCol.HP),
            cr_block=layout.slot(Ent.CREATURE, CreatureCol.BLOCK),
            cr_alive=layout.slot(Ent.CREATURE, CreatureCol.ALIVE),
            cr_hit=layout.slot(Ent.CREATURE, CreatureCol.HITTABLE),
            pw_pid=layout.slot(Ent.POWER, PowerCol.POWER_ID),
            pw_amt=layout.slot(Ent.POWER, PowerCol.AMOUNT),
            orb_seat=layout.slot(Ent.ORB, OrbCol.SEAT),
            orb_pos=layout.slot(Ent.ORB, OrbCol.POS),
            orb_id=layout.slot(Ent.ORB, OrbCol.ORB_ID),
            orb_pas=layout.slot(Ent.ORB, OrbCol.PASSIVE),
            orb_evo=layout.slot(Ent.ORB, OrbCol.EVOKE),
            c_zone=layout.slot(Ent.CARD, CardCol.ZONE),
            c_seat=layout.slot(Ent.CARD, CardCol.SEAT),
            pt_zone=layout.slot(Ent.POTION, PotionCol.ZONE),
            pt_seat=layout.slot(Ent.POTION, PotionCol.SEAT),
            pt_flags=layout.slot(Ent.POTION, PotionCol.FLAGS),
            has_turn=has_turn,
            n_orb_rows=layout.regions["orb"][1] if "orb" in layout.regions else 2,
            seat_cols_tuple=seat_cols,
            turn_cols_tuple=turn_cols,
        )


@dataclass
class MechShared:
    """Per-batch tensors shared across RelicMech, ClassMech, and TacticalMech (built once under no_grad)."""

    B: int
    T: int
    BT: int
    M: int
    dev: torch.device
    sink_b: int
    sink_bt: int
    row_id: Tensor
    sink_b_rows: Tensor
    sink_bt_rows: Tensor
    tok_ok: Tensor
    b_tok: Tensor
    tok_idx_clamped: Tensor
    tok_idx_read: Tensor
    rel0_tok_ok: Tensor
    rel0_tok: Tensor
    rel0_b: Tensor
    act_seat_num: Tensor
    act_seat_of_tok: Tensor
    has_act_seat: Tensor
    is_act_seat: Tensor
    seat_b: Tensor
    turn_b: Tensor | None
    has_turn_b: Tensor | None
    is_relic: Tensor
    is_rel_own: Tensor
    # Populated when need_class or need_tactical
    is_cr: Tensor | None = None
    cr_kind: Tensor | None = None
    cr_seat: Tensor | None = None
    cr_alive: Tensor | None = None
    cr_hit: Tensor | None = None
    cr_hp: Tensor | None = None
    cr_block: Tensor | None = None
    is_enemy_alive: Tensor | None = None
    tok_role: Tensor | None = None
    is_pow: Tensor | None = None
    pw_tok: Tensor | None = None
    pw_on_p: Tensor | None = None
    pw_on_e: Tensor | None = None
    orb_b: Tensor | None = None
    is_card: Tensor | None = None
    c_in_hand: Tensor | None = None
    is_pot: Tensor | None = None
    p_owned: Tensor | None = None
    p_usable: Tensor | None = None


_MECH_SHARED_FIELDS: tuple[str, ...] = (
    "row_id",
    "sink_b_rows",
    "sink_bt_rows",
    "tok_ok",
    "b_tok",
    "tok_idx_clamped",
    "tok_idx_read",
    "rel0_tok_ok",
    "rel0_tok",
    "rel0_b",
    "act_seat_num",
    "act_seat_of_tok",
    "has_act_seat",
    "is_act_seat",
    "seat_b",
    "turn_b",
    "has_turn_b",
    "is_relic",
    "is_rel_own",
    "is_cr",
    "cr_kind",
    "cr_seat",
    "cr_alive",
    "cr_hit",
    "cr_hp",
    "cr_block",
    "is_enemy_alive",
    "tok_role",
    "is_pow",
    "pw_tok",
    "pw_on_p",
    "pw_on_e",
    "orb_b",
    "is_card",
    "c_in_hand",
    "is_pot",
    "p_owned",
    "p_usable",
)


def pack_mech_shared(sh: MechShared) -> tuple[Tensor | None, ...]:
    """Flatten :class:`MechShared` tensor fields into a fixed-length tuple for modular ``torch.compile``."""
    return tuple(getattr(sh, name) for name in _MECH_SHARED_FIELDS)


def unpack_mech_shared(packed: tuple[Tensor | None, ...], B: int, T: int, M: int, dev: torch.device) -> MechShared:
    """Reconstruct :class:`MechShared` from :func:`pack_mech_shared`."""
    sink_b = MECH_SINK_B if dev.type == "cuda" else 1
    sink_bt = MECH_SINK_BT if dev.type == "cuda" else 1
    kw = dict(zip(_MECH_SHARED_FIELDS, packed))
    return MechShared(B=B, T=T, BT=B * T, M=M, dev=dev, sink_b=sink_b, sink_bt=sink_bt, **kw)  # type: ignore[arg-type]


def build_mech_shared(
    slots: MechSlots,
    seat_cols: Tensor,
    turn_cols: Tensor | None,
    orb_type_tbl: Tensor | None,
    types: Tensor,
    raw: Tensor,
    rel: Tensor,
    dest: Tensor,
    B: int,
    T: int,
    *,
    need_relic: bool,
    need_class: bool,
    need_tactical: bool,
) -> MechShared:
    """Compute all shared masks, indices, and pooled summaries once per micro-batch (CUDA-graph & compile safe)."""
    with torch.no_grad():
        dev = types.device
        BT = B * T
        M = types.shape[0]
        sink_b = MECH_SINK_B if dev.type == "cuda" else 1
        sink_bt = MECH_SINK_BT if dev.type == "cuda" else 1
        row_id = torch.arange(M, device=dev)
        sink_b_rows = B + (row_id & (sink_b - 1))
        sink_bt_rows = (BT + 1) + (row_id & (sink_bt - 1))

        tok_ok = dest < BT
        b_tok = (dest // T).clamp(0, B - 1)
        tok_idx_clamped = dest.clamp(0, BT - 1)
        tok_idx_read = torch.where(tok_ok, dest, BT)

        rel0 = rel[:, 0]
        rel0_tok_ok = (rel0 >= 0) & (rel0 < BT)
        rel0_tok = torch.where(rel0_tok_ok, rel0, BT)
        rel0_b = (rel0 // T).clamp(0, B - 1)

        # Primary acting seat per sample (co-op safe: lowest acting seat; spread-sink avoids atomic contention)
        is_seat = (types == int(Ent.SEAT)) & tok_ok
        is_act_seat_any = is_seat & ((raw[:, slots.s_acts] & 1) != 0)
        s_seat_i16 = raw[:, slots.s_seat]
        min_act = torch.full((B + sink_b,), 999, device=dev, dtype=torch.int32).scatter_reduce(
            0,
            torch.where(is_act_seat_any, b_tok, sink_b_rows),
            s_seat_i16.to(torch.int32),
            reduce="amin",
            include_self=True,
        )[:B]
        has_act_seat = min_act < 999
        act_seat_num = torch.where(has_act_seat, min_act, 0).to(torch.int16)
        act_seat_of_tok = act_seat_num[b_tok]
        is_act_seat = is_act_seat_any & (s_seat_i16 == act_seat_of_tok)

        # Unified acting-seat summary (B, 16) in one gather + one spread-sink index_add
        seat_vals = raw.index_select(1, seat_cols).float()
        seat_b = torch.zeros((B + sink_b, 16), device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_act_seat, b_tok, sink_b_rows), seat_vals
        )[:B]

        # Unified TURN calc summary (B, 4) for RelicMech + ClassMech
        turn_b: Tensor | None = None
        has_turn_b: Tensor | None = None
        if slots.has_turn and (need_relic or need_class) and turn_cols is not None:
            is_turn = (types == int(Ent.TURN)) & rel0_tok_ok
            t_b = torch.where(is_turn, rel0_b, sink_b_rows)
            turn_vals = raw.index_select(1, turn_cols).float()
            turn_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                0, t_b, turn_vals
            )[:B]
            if need_relic:
                has_turn_b = torch.zeros(B + sink_b, device=dev, dtype=torch.bool).scatter_(0, t_b, True)[:B]

        # Shared owned-relic mask (RelicMech + ClassMech + TacticalMech)
        is_relic = types == int(Ent.RELIC)
        is_rel_own = (
            is_relic
            & tok_ok
            & (raw[:, slots.r_zone] == int(ItemZone.OWNED))
            & (raw[:, slots.r_seat] == act_seat_of_tok)
            & ((raw[:, slots.r_flags] & int(RelicFlag.USED_UP)) == 0)
        )

        shared = MechShared(
            B=B,
            T=T,
            BT=BT,
            M=M,
            dev=dev,
            sink_b=sink_b,
            sink_bt=sink_bt,
            row_id=row_id,
            sink_b_rows=sink_b_rows,
            sink_bt_rows=sink_bt_rows,
            tok_ok=tok_ok,
            b_tok=b_tok,
            tok_idx_clamped=tok_idx_clamped,
            tok_idx_read=tok_idx_read,
            rel0_tok_ok=rel0_tok_ok,
            rel0_tok=rel0_tok,
            rel0_b=rel0_b,
            act_seat_num=act_seat_num,
            act_seat_of_tok=act_seat_of_tok,
            has_act_seat=has_act_seat,
            is_act_seat=is_act_seat,
            seat_b=seat_b,
            turn_b=turn_b,
            has_turn_b=has_turn_b,
            is_relic=is_relic,
            is_rel_own=is_rel_own,
        )

        if need_class or need_tactical:
            is_cr = (types == int(Ent.CREATURE)) & tok_ok
            cr_kind = raw[:, slots.cr_kind]
            cr_seat = raw[:, slots.cr_seat]
            cr_alive = is_cr & (raw[:, slots.cr_alive] == 1)
            cr_hit = is_cr & (raw[:, slots.cr_hit] == 1)
            cr_hp = raw[:, slots.cr_hp].float()
            cr_block = raw[:, slots.cr_block].float().clamp_min(0.0)
            is_act_player = is_cr & (cr_kind == int(CreatureKind.PLAYER)) & (cr_seat == act_seat_of_tok)
            is_enemy_alive = cr_alive & (cr_kind == int(CreatureKind.ENEMY))

            # Single non-atomic uint8 scatter for both act_player (1) and enemy_alive (2); row BT stays 0
            tok_role = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.uint8)
            role_idx = torch.where(is_act_player | is_enemy_alive, dest, sink_bt_rows)
            role_val = torch.where(is_act_player, 1, 2).to(torch.uint8)
            tok_role.scatter_(0, role_idx, role_val)

            is_pow = (types == int(Ent.POWER)) & rel0_tok_ok
            pw_tok = torch.where(is_pow, rel0_tok, BT)
            pw_role = tok_role[pw_tok]
            pw_on_p = is_pow & (pw_role == 1)
            pw_on_e = is_pow & (pw_role == 2)

            # Shared orb pooling for ClassMech + TacticalMech (19 cols in 1 spread-sink index_add)
            orb_b: Tensor | None = None
            if orb_type_tbl is not None:
                is_orb = (types == int(Ent.ORB)) & tok_ok & (raw[:, slots.orb_seat] == act_seat_of_tok)
                orb_idx = torch.where(is_orb, b_tok, sink_b_rows)
                o_id = torch.where(is_orb, raw[:, slots.orb_id].long(), 0).clamp(0, slots.n_orb_rows - 1)
                o_pos = raw[:, slots.orb_pos]
                o_pas = raw[:, slots.orb_pas].float().clamp_min(0.0)
                o_evo = raw[:, slots.orb_evo].float().clamp_min(0.0)
                o_types = orb_type_tbl[o_id]  # (M, 5): frost, light, dark, plas, glass
                o_front_f = (o_pos == 0).float()
                o_front_evo = o_front_f * o_evo
                if need_tactical:
                    o_pos_i32 = o_pos.to(torch.int32)
                    max_opos = torch.full((B + sink_b,), -1, device=dev, dtype=torch.int32).scatter_reduce(
                        0, orb_idx, o_pos_i32, reduce="amax", include_self=True
                    )[:B]
                    max_opos_tok = max_opos[b_tok]
                    o_last_evo = torch.where((o_pos_i32 == max_opos_tok) & (max_opos_tok >= 0), o_evo, 0.0)
                else:
                    o_last_evo = torch.zeros(M, device=dev, dtype=torch.float32)
                orb_vals = torch.cat(
                    [
                        torch.ones((M, 1), device=dev, dtype=torch.float32),  # 0: n_orbs
                        o_types,  # 1..5: frost, light, dark, plas, glass
                        torch.stack(
                            [
                                o_types[:, 0] * o_pas,  # 6: frost_pas_tot
                                o_types[:, 1] * o_pas,  # 7: light_pas_tot
                                o_types[:, 2] * o_evo,  # 8: dark_evo_tot
                                o_types[:, 4] * o_pas,  # 9: glass_pas_tot
                            ],
                            dim=1,
                        ),
                        o_types * o_front_f.unsqueeze(1),  # 10..14: front_is_{frost,light,dark,plas,glass}
                        torch.stack(
                            [
                                o_front_evo,  # 15: front_evoke
                                o_types[:, 2] * o_front_evo,  # 16: front_dark_evo
                                o_types[:, 0] * o_front_evo,  # 17: front_frost_evo
                                o_last_evo,  # 18: last_orb_evo
                            ],
                            dim=1,
                        ),
                    ],
                    dim=1,
                )
                orb_b = torch.zeros((B + sink_b, 19), device=dev, dtype=torch.float32).index_add(
                    0, orb_idx, orb_vals
                )[:B]

            is_card = (types == int(Ent.CARD)) & tok_ok
            c_in_hand = is_card & (raw[:, slots.c_zone] == int(Zone.HAND)) & (raw[:, slots.c_seat] == act_seat_of_tok)
            is_pot = (types == int(Ent.POTION)) & tok_ok
            p_owned = is_pot & (raw[:, slots.pt_zone] == int(ItemZone.OWNED)) & (raw[:, slots.pt_seat] == act_seat_of_tok)
            p_usable = p_owned & ((raw[:, slots.pt_flags] & int(PotionFlag.USABLE)) != 0)

            shared.is_cr = is_cr
            shared.cr_kind = cr_kind
            shared.cr_seat = cr_seat
            shared.cr_alive = cr_alive
            shared.cr_hit = cr_hit
            shared.cr_hp = cr_hp
            shared.cr_block = cr_block
            shared.is_enemy_alive = is_enemy_alive
            shared.tok_role = tok_role
            shared.is_pow = is_pow
            shared.pw_tok = pw_tok
            shared.pw_on_p = pw_on_p
            shared.pw_on_e = pw_on_e
            shared.orb_b = orb_b
            shared.is_card = is_card
            shared.c_in_hand = c_in_hand
            shared.is_pot = is_pot
            shared.p_owned = p_owned
            shared.p_usable = p_usable

        return shared

RELIC_MECH_INIT_SEED = 0x52454C4D  # "RELM"
RELIC_EMB_STD = 0.25

# Relics whose DisplayAmount counts DOWN (remaining uses/combats) rather than UP (0 -> thresh)
COUNTDOWN_RELICS_V1 = frozenset({
    "WONGOS_MYSTERY_TICKET",
    "WINGED_BOOTS",
    "EMBER_TEA",
    "BONE_TEA",
    "PAELS_LEGION",
})
COUNTDOWN_RELICS = COUNTDOWN_RELICS_V1 | frozenset({
    "SILVER_CRUCIBLE",
    "PAELS_TOOTH",
})

# ShowCounter relics whose integer threshold is hardcoded in STS2 C# rather than catalog vars
RELIC_THRESH_OVERRIDES: Mapping[str, int] = {
    "GIRYA": 3,
    "LASTING_CANDY": 2,
    "BRILLIANT_SCARF": 6,
}

# 32 auto-parsed mechanism columns per relic vocab row
M_CONSERVE_ENERGY = 0
M_CONSERVE_BLOCK = 1
M_RETAIN_HAND = 2
M_CNT_ATTACK_TURN = 3
M_CNT_SKILL_TURN = 4
M_CNT_CARD_TURN = 5
M_CNT_ATTACK_PERSIST = 6
M_CNT_SKILL_PERSIST = 7
M_CNT_CARD_PERSIST = 8
M_CARD_LIMIT_LE = 9
M_CARD_LIMIT_HARD = 10
M_NO_ATTACK = 11
M_EMPTY_HAND = 12
M_END_BLOCK = 13
M_CNT_TURN = 14
M_DECK_ADD_ONGOING = 15
M_CNT_COMBAT = 16
M_ON_DISCARD = 17
M_ON_EXHAUST = 18
M_ON_SHUFFLE = 19
M_ON_POTION = 20
M_ON_REST = 21
M_ON_SHOP = 22
M_ON_CHEST = 23
M_ON_UNKNOWN = 24
M_HAS_THRESH = 25
M_THRESH_NORM = 26
M_REWARD_HEAL = 27
M_REWARD_ENERGY = 28
M_REWARD_DRAW = 29
M_REWARD_DMG = 30
M_REWARD_BLOCK = 31
N_RELIC_MECH = 32

N_RELIC_FLAGS = 8
D_CNT_EMB = 16
D_REM_EMB = 16
RELIC_IN_DIM = N_RELIC_MECH + D_CNT_EMB + D_REM_EMB + N_RELIC_FLAGS  # 72

# [CALC6R5_RELIC_MECH_V2] Expand 0-hop GLOBAL pool 20 -> 24 (GLOBAL_IN_DIM: 29 -> 33)
N_GLOBAL_POOL_V1 = 20
N_GLOBAL_POOL_V2 = 4
N_GLOBAL_POOL = N_GLOBAL_POOL_V1 + N_GLOBAL_POOL_V2  # 24
N_GLOBAL_CROSS = 9
GLOBAL_IN_DIM_V1 = N_GLOBAL_POOL_V1 + N_GLOBAL_CROSS  # 29
GLOBAL_IN_DIM = N_GLOBAL_POOL + N_GLOBAL_CROSS  # 33


def parse_relic_entry(rec: Mapping[str, Any], name: str = "", *, v2: bool = False) -> tuple[np.ndarray, int]:
    """Parse one catalog.json relic record into (mech_vec[32], trigger_threshold)."""
    vec = np.zeros(N_RELIC_MECH, dtype=np.float32)
    txt = str(rec.get("text") or "")
    tl = txt.lower()
    nm = name.upper()
    raw_vars = rec.get("vars") or {}
    vs: dict[str, float] = {
        k: float(v["base"])
        for k, v in raw_vars.items()
        if isinstance(v, Mapping) and isinstance(v.get("base"), (int, float))
    }

    if re.search(r"energy is now conserved|conserved between turns", tl):
        vec[M_CONSERVE_ENERGY] = 1.0
    if re.search(r"block.*persists|block is not removed|lose up to.*block", tl):
        vec[M_CONSERVE_BLOCK] = 1.0
    retain_pat = (
        r"retain.*hand|do not discard your hand|not discard.*hand|no longer discard.*hand"
        if v2
        else r"retain.*hand|do not discard your hand|not discard.*hand"
    )
    if re.search(retain_pat, tl):
        vec[M_RETAIN_HAND] = 1.0

    if re.search(r"every time you play.*attack.*in a single turn", tl):
        vec[M_CNT_ATTACK_TURN] = 1.0
    elif re.search(r"every time you play.*attack|every.*attack you play", tl):
        vec[M_CNT_ATTACK_PERSIST] = 1.0

    if re.search(r"every time you play.*skill.*in a single turn", tl):
        vec[M_CNT_SKILL_TURN] = 1.0
    elif re.search(r"every time you play.*skill|every.*skill you play", tl):
        vec[M_CNT_SKILL_PERSIST] = 1.0

    if (
        re.search(r"every time you play.*card|every.*card.*you play", tl)
        and not vec[M_CNT_ATTACK_TURN]
        and not vec[M_CNT_ATTACK_PERSIST]
        and not vec[M_CNT_SKILL_TURN]
        and not vec[M_CNT_SKILL_PERSIST]
    ):
        vec[M_CNT_CARD_TURN if "in a single turn" in tl else M_CNT_CARD_PERSIST] = 1.0
    if v2 and nm == "BRILLIANT_SCARF":
        vec[M_CNT_CARD_TURN] = 1.0

    if re.search(r"or fewer.*card|at most.*card", tl):
        vec[M_CARD_LIMIT_LE] = 1.0
    if re.search(r"cannot play more than", tl):
        vec[M_CARD_LIMIT_HARD] = 1.0
    if re.search(r"do not play any attack|without playing.*attack", tl):
        vec[M_NO_ATTACK] = 1.0
    if re.search(r"no cards in.*hand", tl):
        vec[M_EMPTY_HAND] = 1.0
    if re.search(r"end a turn with at least.*block", tl):
        vec[M_END_BLOCK] = 1.0

    if (
        re.search(r"every.*turn|start of (?:your )?.*turn|end of turn", tl)
        and "first turn" not in tl
        and "start of each turn" not in tl
        and "end of each turn" not in tl
        and "end of your turn" not in tl
        and not vec[M_CNT_ATTACK_TURN]
        and not vec[M_CNT_SKILL_TURN]
        and not vec[M_CARD_LIMIT_LE]
    ):
        vec[M_CNT_TURN] = 1.0

    if re.search(r"add.*to your.*deck", tl) and not tl.lstrip().startswith("upon pickup"):
        vec[M_DECK_ADD_ONGOING] = 1.0
    if re.search(r"every.*combat|after.*combat|next.*combat", tl):
        vec[M_CNT_COMBAT] = 1.0

    if "discard" in tl:
        vec[M_ON_DISCARD] = 1.0
    if "exhaust" in tl:
        vec[M_ON_EXHAUST] = 1.0
    if "shuffle" in tl:
        vec[M_ON_SHUFFLE] = 1.0
    if "potion" in tl:
        vec[M_ON_POTION] = 1.0
    if "rest site" in tl or "campfire" in tl or "[gold]rest[/gold]" in tl:
        vec[M_ON_REST] = 1.0
    if "shop" in tl or "merchant" in tl:
        vec[M_ON_SHOP] = 1.0
    if "chest" in tl:
        vec[M_ON_CHEST] = 1.0
    if "unknown room" in tl:
        vec[M_ON_UNKNOWN] = 1.0

    if "heal" in tl or "Heal" in vs:
        vec[M_REWARD_HEAL] = 1.0
    if "energy" in tl or "Energy" in vs:
        vec[M_REWARD_ENERGY] = 1.0
    if "draw" in tl:
        vec[M_REWARD_DRAW] = 1.0
    if "damage" in tl or "Damage" in vs or "StrengthPower" in vs:
        vec[M_REWARD_DMG] = 1.0
    if "block" in tl or "Block" in vs or "DexterityPower" in vs:
        vec[M_REWARD_BLOCK] = 1.0

    # Extract exact integer trigger threshold N
    thresh = int(RELIC_THRESH_OVERRIDES.get(nm, 0))
    if thresh == 0:
        for k in (
            "CardThreshold", "DamageTurn", "Turns", "Combats", "RemainingCombats", "Rooms",
            "Sacrifices", "ExhaustAmount", "OrbCount", "CombatCount", "Elites", "Stars", "Repeat",
        ):
            if k in vs and 1 <= int(vs[k]) <= 30:
                thresh = int(vs[k])
                break
    if thresh == 0 and "Cards" in vs and (
        vec[M_CNT_ATTACK_TURN]
        or vec[M_CNT_ATTACK_PERSIST]
        or vec[M_CNT_SKILL_TURN]
        or vec[M_CNT_SKILL_PERSIST]
        or vec[M_CNT_CARD_TURN]
        or vec[M_CNT_CARD_PERSIST]
        or vec[M_CARD_LIMIT_HARD]
        or vec[M_DECK_ADD_ONGOING]
        or nm in ("PAELS_TOOTH", "SILVER_CRUCIBLE")
    ):
        if 1 <= int(vs["Cards"]) <= 30:
            thresh = int(vs["Cards"])
    if thresh == 0 and nm == "LAVA_ROCK" and "Relics" in vs and 1 <= int(vs["Relics"]) <= 30:
        thresh = int(vs["Relics"])
    if thresh == 0:
        m = re.search(r"(?:every|start of your|end of turn)\s+\[blue\](\d+)(?:st|nd|rd|th)?\[/blue\]", tl)
        if m and 1 <= int(m.group(1)) <= 30:
            thresh = int(m.group(1))

    if thresh > 0:
        vec[M_HAS_THRESH] = 1.0
        vec[M_THRESH_NORM] = min(float(thresh) / 10.0, 3.0)
    return vec, thresh


def build_relic_mech_tables(catalog: Catalog | None, n_rows: int, *, v2: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (mech_table (n_rows, 32) float32, thresh_table (n_rows,) int32)."""
    mech = np.zeros((n_rows, N_RELIC_MECH), dtype=np.float32)
    thresh = np.zeros((n_rows,), dtype=np.int32)
    if catalog is None:
        return mech, thresh
    r_entries = catalog.vocab["relic"].entries if "relic" in catalog.vocab.categories else ()
    for idx, rec in catalog.entries.get("relic", {}).items():
        if 0 <= idx < n_rows and isinstance(rec, Mapping):
            nm = r_entries[idx] if idx < len(r_entries) else ""
            v, th = parse_relic_entry(rec, nm, v2=v2)
            mech[idx] = v
            thresh[idx] = th
    return mech, thresh


def build_relic_countdown_table(catalog: Catalog | None, n_rows: int, *, v2: bool = False) -> np.ndarray:
    """Return boolean mask (n_rows,) marking relics whose counter counts DOWN (remaining uses/combats)."""
    cd = np.zeros((n_rows,), dtype=np.bool_)
    if catalog is None or "relic" not in catalog.vocab.categories:
        return cd
    cd_set = COUNTDOWN_RELICS if v2 else COUNTDOWN_RELICS_V1
    for idx, nm in enumerate(catalog.vocab["relic"].entries):
        if idx >= n_rows:
            break
        if nm.upper() in cd_set:
            cd[idx] = True
    return cd


def relic_mech_init(d_model: int, init_std: float, *, v2: bool = False) -> dict[str, Tensor]:
    """Deterministic initial tensors for RelicMech (shared by SpireNet init and checkpoint migration).

    Uses direct zero-initialized output projections (no scalar ``gate=0`` 2nd-order saddle point) so
    forward outputs are bit-exact 0.0 at migration while Step-1 gradients are full 1.0x strength per
    input feature and immediately escape bf16 ULP rounding.
    """
    del init_std
    g_dim = GLOBAL_IN_DIM if v2 else GLOBAL_IN_DIM_V1
    g = torch.Generator().manual_seed(RELIC_MECH_INIT_SEED)
    return {
        "cnt_emb.weight": torch.empty(18, D_CNT_EMB).normal_(0.0, RELIC_EMB_STD, generator=g),
        "rem_emb.weight": torch.empty(12, D_REM_EMB).normal_(0.0, RELIC_EMB_STD, generator=g),
        "relic_in.weight": torch.zeros(d_model, RELIC_IN_DIM),
        "global_in.weight": torch.zeros(d_model, g_dim),
        "global_post.weight": torch.zeros(d_model, g_dim),
    }


class RelicMech(nn.Module):
    """Direct zero-init per-relic discrete counter/trigger encoder + pre/post-norm global trigger summary."""

    relic_mech: Tensor
    relic_thresh: Tensor
    relic_countdown: Tensor
    _relic_thresh_i32: Tensor
    _is_rep_turn_tbl: Tensor
    _g_mech_table: Tensor
    _g_scale_idx: Tensor
    _seat_cols: Tensor
    _turn_cols: Tensor

    def __init__(
        self,
        layout: TokenLayout,
        catalog: Catalog | None,
        d_model: int,
        init_std: float,
        *,
        v2: bool = False,
    ) -> None:
        super().__init__()
        self.n_relic_rows = layout.regions["relic"][1]
        self.d_model = d_model
        self.v2 = bool(v2)
        self.global_in_dim = GLOBAL_IN_DIM if self.v2 else GLOBAL_IN_DIM_V1
        mech, thresh = build_relic_mech_tables(catalog, self.n_relic_rows, v2=self.v2)
        cd = build_relic_countdown_table(catalog, self.n_relic_rows, v2=self.v2)
        self.register_buffer("relic_mech", torch.from_numpy(mech), persistent=False)
        self.register_buffer("relic_thresh", torch.from_numpy(thresh).long(), persistent=False)
        self.register_buffer("relic_countdown", torch.from_numpy(cd), persistent=False)
        self.register_buffer("_relic_thresh_i32", torch.from_numpy(thresh).to(torch.int32), persistent=False)
        is_rep = (mech[:, M_CNT_ATTACK_TURN] > 0.5) | (mech[:, M_CNT_SKILL_TURN] > 0.5)
        self.register_buffer("_is_rep_turn_tbl", torch.from_numpy(is_rep), persistent=False)

        # Pre-indexed 20-column global pool table + multiplier selector {0: 1.0, 1: is_armed, 2: is_pre_armed}
        g_col_src = [
            M_CONSERVE_ENERGY, M_CONSERVE_BLOCK, M_RETAIN_HAND,
            M_DECK_ADD_ONGOING, M_DECK_ADD_ONGOING, M_DECK_ADD_ONGOING,
            M_CNT_ATTACK_PERSIST, M_CNT_ATTACK_PERSIST, M_CNT_SKILL_PERSIST, M_CNT_CARD_PERSIST,
            M_CNT_ATTACK_TURN, M_CNT_ATTACK_TURN, M_CNT_SKILL_TURN, M_CNT_SKILL_TURN,
            M_CARD_LIMIT_LE, M_CARD_LIMIT_HARD, M_NO_ATTACK, M_EMPTY_HAND, M_END_BLOCK, M_CNT_TURN,
        ]
        g_scale_idx = [0, 0, 0, 1, 2, 0, 1, 2, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1]
        self.register_buffer("_g_mech_table", torch.from_numpy(mech[:, g_col_src].copy()), persistent=False)
        self.register_buffer("_g_scale_idx", torch.tensor(g_scale_idx, dtype=torch.long), persistent=False)

        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer("_seat_cols", torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_turn_cols",
            torch.tensor(self._mech_slots.turn_cols_tuple, dtype=torch.long) if self._mech_slots.has_turn else torch.empty(0, dtype=torch.long),
            persistent=False,
        )

        # Raw slot indices from TokenLayout (exact, zero changes to tokenizer or Batch)
        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_cnt = layout.slot(Ent.RELIC, RelicCol.COUNTER)
        self._r_status = layout.slot(Ent.RELIC, RelicCol.STATUS)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_maxhp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_hand = layout.slot(Ent.SEAT, SeatCol.HAND_COUNT)
        self._s_cards_p = layout.slot(Ent.SEAT, SeatCol.CARDS_PLAYED_TURN)
        self._s_atk_p = layout.slot(Ent.SEAT, SeatCol.ATTACKS_PLAYED_TURN)
        self._s_acts = layout.slot(Ent.SEAT, "acts")

        self._has_turn = Ent.TURN in layout.specs
        if self._has_turn:
            self._tu_inc = layout.slot(Ent.TURN, TurnCol.INCOMING)
            self._tu_loss = layout.slot(Ent.TURN, TurnCol.HP_LOSS_NOW)
        else:
            self._tu_inc = self._tu_loss = 0

        self._active_status_id = (
            catalog.vocab.id("enum:RelicStatus", "Active")
            if catalog is not None and "enum:RelicStatus" in catalog.vocab
            else 3
        )
        self._id_stone_calendar = (
            int(catalog.vocab["relic"].index.get("STONE_CALENDAR", -1))
            if catalog is not None and "relic" in catalog.vocab.categories
            else -1
        )
        # [CALC6R5_RELIC_MECH_V2] Vocab IDs for 4 new 0-hop GLOBAL armed channels
        _rv = catalog.vocab["relic"].index if (catalog is not None and "relic" in catalog.vocab.categories) else {}
        self._id_brilliant_scarf = int(_rv.get("BRILLIANT_SCARF", -1))
        self._id_metronome = int(_rv.get("METRONOME", -1))
        self._id_joss_paper = int(_rv.get("JOSS_PAPER", -1))
        self._id_galactic_dust = int(_rv.get("GALACTIC_DUST", -1))

        self.cnt_emb = nn.Embedding(18, D_CNT_EMB)
        self.rem_emb = nn.Embedding(12, D_REM_EMB)
        self.relic_in = nn.Linear(RELIC_IN_DIM, d_model, bias=False)
        self.global_in = nn.Linear(self.global_in_dim, d_model, bias=False)
        self.global_post = nn.Linear(self.global_in_dim, d_model, bias=False)
        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float) -> None:
        init = relic_mech_init(self.d_model, init_std, v2=self.v2)
        with torch.no_grad():
            self.cnt_emb.weight.copy_(init["cnt_emb.weight"])
            self.rem_emb.weight.copy_(init["rem_emb.weight"])
            self.relic_in.weight.copy_(init["relic_in.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])

    def extract_raw_mech(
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
    ) -> tuple[list[Tensor], Tensor]:
        """Pure no-grad feature extraction returning ``(ent_parts [sum=70], g_feat (B, 29))`` in ``out_dtype``."""
        with torch.no_grad():
            if shared is None:
                shared = build_mech_shared(
                    self._mech_slots,
                    self._seat_cols,
                    self._turn_cols if self._has_turn else None,
                    None,
                    types,
                    raw,
                    rel,
                    dest,
                    B,
                    T,
                    need_relic=True,
                    need_class=False,
                    need_tactical=False,
                )
            dev = shared.dev
            M = shared.M
            is_relic = shared.is_relic
            own_tok = shared.is_rel_own

            rid = torch.where(is_relic, raw[:, self._r_rid].long(), 0).clamp(0, self.n_relic_rows - 1)
            cnt = torch.where(is_relic, raw[:, self._r_cnt].to(torch.int32), -1)
            status = torch.where(is_relic, raw[:, self._r_status], 0)
            zone = torch.where(is_relic, raw[:, self._r_zone], 0)
            flags = torch.where(is_relic, raw[:, self._r_flags], 0)

            thresh = self._relic_thresh_i32[rid]  # (M,) int32
            is_cd = self.relic_countdown[rid]  # (M,) bool
            is_rep_turn = self._is_rep_turn_tbl[rid]  # (M,) bool

            has_cnt = cnt >= 0
            has_th = thresh > 0
            th_pos = thresh.clamp_min(1)
            has_both = has_cnt & has_th
            cnt_eff = torch.where(is_rep_turn & has_both, cnt % th_pos, cnt)
            rem = torch.where(is_cd, cnt_eff.clamp_min(0), (thresh - cnt_eff).clamp_min(0))
            if self.v2:
                # [MECH_BUGFIX_1204] STONE_CALENDAR T7
                is_sc_t7 = (
                    is_relic
                    & (rid == self._id_stone_calendar)
                    & (self._id_stone_calendar > 0)
                    & (~has_cnt)
                    & (status == self._active_status_id)
                    & (self._active_status_id > 0)
                )
                rem = torch.where(is_sc_t7, torch.zeros_like(rem), rem)
                cnt_idx = torch.where(has_cnt, cnt.clamp(0, 16), 17).long()
                rem_idx = torch.where(has_both | is_sc_t7, rem.clamp(0, 10) + 1, 0).long()
                is_armed_b = (has_both & (rem == 1)) | is_sc_t7
                is_pre_armed_b = has_both & (rem == 2)
                is_armed = is_armed_b.float()
                is_pre_armed = is_pre_armed_b.float()
                ratio = cnt_eff.float() / th_pos.float()
                progress = torch.where(
                    is_sc_t7,
                    1.0,
                    torch.where(
                        has_both,
                        torch.where(is_cd, (1.0 - ratio).clamp(0.0, 1.0), ratio.clamp(0.0, 2.0)),
                        0.0,
                    ),
                )
            else:
                cnt_idx = torch.where(has_cnt, cnt.clamp(0, 16), 17).long()
                rem_idx = torch.where(has_both, rem.clamp(0, 10) + 1, 0).long()
                is_armed_b = has_both & (rem == 1)
                is_pre_armed_b = has_both & (rem == 2)
                is_armed = is_armed_b.float()
                is_pre_armed = is_pre_armed_b.float()
                ratio = cnt_eff.float() / th_pos.float()
                progress = torch.where(
                    has_both,
                    torch.where(is_cd, (1.0 - ratio).clamp(0.0, 1.0), ratio.clamp(0.0, 2.0)),
                    0.0,
                )

            # Pooled relic triggers using pre-indexed table + spread-sink index_add (zero contention)
            scales3 = torch.stack([torch.ones_like(is_armed), is_armed, is_pre_armed], dim=1)
            g_rows = self._g_mech_table[rid] * scales3[:, self._g_scale_idx]
            sample_r = torch.where(own_tok, shared.b_tok, shared.sink_b_rows)
            g_pool = (
                torch.zeros((B + shared.sink_b, N_GLOBAL_POOL_V1), device=dev, dtype=torch.float32)
                .index_add(0, sample_r, g_rows)[:B]
                .clamp(0.0, 1.0)
            )

            # Acting-seat live indicators computed on (B,) instead of (M,)!
            sb = shared.seat_b
            has_s = shared.has_act_seat
            s_pool = torch.stack(
                [
                    ((sb[:, S_MAXHP] - sb[:, S_HP]) >= 15.0) & has_s,
                    (sb[:, S_ENERGY] >= 1.0) & has_s,
                    (sb[:, S_CARDS_P] == 3.0) & has_s,
                    (sb[:, S_ATK_P] == 0.0) & has_s,
                    (sb[:, S_BLOCK] < 10.0) & has_s,
                    (sb[:, S_HAND] == 1.0) & has_s,
                ],
                dim=-1,
            ).float()

            if self._has_turn and shared.turn_b is not None and shared.has_turn_b is not None:
                turn_zero_inc = ((shared.turn_b[:, 0] <= 0.0) & shared.has_turn_b).float()
                turn_safe = ((shared.turn_b[:, 3] <= 0.0) & shared.has_turn_b).float()
            else:
                turn_zero_inc = torch.zeros(B, device=dev, dtype=torch.float32)
                turn_safe = torch.zeros(B, device=dev, dtype=torch.float32)

            g0_s1 = g_pool[:, 0] * s_pool[:, 1]
            g14_s2 = g_pool[:, 14] * s_pool[:, 2]
            cross = torch.stack(
                [
                    g_pool[:, 3] * s_pool[:, 0],  # BOOK_OF_FIVE_RINGS armed (c=4) AND hurt >= 15 HP
                    g0_s1,                        # ICE_CREAM AND energy >= 1
                    g14_s2,                       # POCKETWATCH AND cards_played_turn == 3
                    g_pool[:, 16] * s_pool[:, 3], # ART_OF_WAR AND attacks_played_turn == 0
                    g_pool[:, 18] * s_pool[:, 4], # PARRYING_SHIELD AND block < 10
                    g_pool[:, 17] * s_pool[:, 5], # SCREAMING_FLAGON / UNCEASING_TOP AND hand == 1
                    g0_s1 * turn_zero_inc,        # ICE_CREAM AND energy >= 1 AND incoming == 0
                    g0_s1 * turn_safe,            # ICE_CREAM AND energy >= 1 AND hp_loss_now == 0
                    g14_s2 * turn_safe,           # POCKETWATCH AND cards_played == 3 AND safe
                ],
                dim=-1,
            )
            if self.v2:
                # [CALC6R5_RELIC_MECH_V2] 4 new 0-hop armed trigger channels appended at indices 29..32
                # (preserves exact K-index 0..28 order for bit-exact Step-0 parity in fp32 & bf16!)
                v2_scarf = (
                    (rid == self._id_brilliant_scarf)
                    & (self._id_brilliant_scarf > 0)
                    & ((cnt == 5) | ((status == self._active_status_id) & (self._active_status_id > 0)))
                )
                v2_metro = (rid == self._id_metronome) & (self._id_metronome > 0) & (cnt == 6)
                v2_joss = (rid == self._id_joss_paper) & (self._id_joss_paper > 0) & has_cnt & ((cnt % 5) == 4)
                v2_gdust = (rid == self._id_galactic_dust) & (self._id_galactic_dust > 0) & has_cnt & ((cnt % 10) == 9)
                g_v2_rows = torch.stack([v2_scarf, v2_metro, v2_joss, v2_gdust], dim=1).float()
                g_pool_v2 = (
                    torch.zeros((B + shared.sink_b, N_GLOBAL_POOL_V2), device=dev, dtype=torch.float32)
                    .index_add(0, sample_r, g_v2_rows)[:B]
                    .clamp(0.0, 1.0)
                )
                g_feat = torch.cat([g_pool, cross, g_pool_v2], dim=-1).to(out_dtype)
            else:
                g_feat = torch.cat([g_pool, cross], dim=-1).to(out_dtype)

            # Cast tiny (n_relic_rows, 32) table to out_dtype BEFORE gather; fuse cnt+rem into 1 scatter!
            is_relic_f = is_relic.to(out_dtype).unsqueeze(-1)
            mech_dt = self.relic_mech.to(out_dtype)[rid] * is_relic_f
            oh_cr = torch.zeros((M, 30), device=dev, dtype=out_dtype)
            oh_cr.scatter_(1, torch.stack([cnt_idx, rem_idx + 18], dim=1), is_relic_f.expand(-1, 2))
            r_flags_b = torch.stack(
                [has_cnt, has_th, is_armed_b, is_pre_armed_b, status == self._active_status_id, (flags & 1) != 0, zone == int(ItemZone.OWNED)],
                dim=-1,
            ).to(out_dtype) * is_relic_f
            ent_parts = [mech_dt, oh_cr, r_flags_b[:, :4], (progress.to(out_dtype) * is_relic_f.squeeze(-1)).unsqueeze(-1), r_flags_b[:, 4:]]
        return ent_parts, g_feat

    def mech_weights(self, out_dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
        """Return folded differentiable effective weights ``(ent_weight (d, 70), g_pre_w (d, 29), g_post_w (d, 29))``."""
        w = self.relic_in.weight.to(out_dtype)
        w_cnt = F.linear(w[:, 32:48], self.cnt_emb.weight.to(out_dtype))  # (d, 18)
        w_rem = F.linear(w[:, 48:64], self.rem_emb.weight.to(out_dtype))  # (d, 12)
        ent_w = torch.cat([w[:, :32], w_cnt, w_rem, w[:, 64:72]], dim=1)  # (d, 70)
        return ent_w, self.global_in.weight.to(out_dtype), self.global_post.weight.to(out_dtype)

    def extract_mech(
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
    ) -> tuple[list[Tensor], Tensor, Tensor, Tensor, Tensor]:
        """Return flat list of folded no-grad feature parts and differentiable effective weights for fused GEMM:
        ``(ent_parts [sum=70], ent_weight (d, 70), g_feat (B, 29), g_pre_weight (d, 29), g_post_weight (d, 29))``."""
        ent_parts, g_feat = self.extract_raw_mech(types, raw, rel, dest, B, T, out_dtype, shared=shared)
        ent_w, g_pre_w, g_post_w = self.mech_weights(out_dtype)
        return ent_parts, ent_w, g_feat, g_pre_w, g_post_w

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
        ent_parts, ent_w, g_feat, g_pre_w, g_post_w = self.extract_mech(
            types, raw, rel, dest, B, T, out_dtype, shared=shared
        )
        return F.linear(torch.cat(ent_parts, dim=1), ent_w), F.linear(g_feat, g_pre_w), F.linear(g_feat, g_post_w)
