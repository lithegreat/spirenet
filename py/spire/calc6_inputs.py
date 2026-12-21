"""Zero-initialized Calc6 combat truth-table encoder (``model.calc6_inputs``).

Routes both additive Calc6 tables behind ``ResetFlag.CALC6_TRUTH`` (bit 26 = 67108864) through strictly
zero-initialized bias-free linear output projections (``weight = 0, bias=False``), guaranteeing exact
``0.0`` Step-0 logit/value shift on migrated checkpoints (both CPU and CUDA, ``fp32`` and ``bf16``)
and full 1.0x Step-1 gradients across all four output projections:

1. **Table 30 ``FOE_CALC6``** (``Ent.FOE_CALC6`` kids -> owning enemy ``CREATURE`` token + ``GLOBAL`` token):
   Phase/knockout threshold & gap (preserving ``-1`` invulnerable/capped sentinel), stun threshold /
   HP-damage-to-stun / deficit, playable Doom after Artifact & Doom gap after hand (preserving ``-1``
   no-Doom sentinel), Artifact stacks, Orb evoke damage to foe, Backstab incoming now vs face-flipped
   (and signed delta), partner-death enrage strength, and all 16 ``FoeCalc6Flag`` bits (reconstructed
   cleanly from ``flags_lo`` + ``flags_hi << 15`` so bit 15 ``PARTNER_DEATH_ENRAGES = 32768`` never
   saturates in ``int16``).
   Projects via ``foe_calc6_owner_out`` onto the owning enemy ``CREATURE`` token and
   ``foe_calc6_global_out`` (permutation-invariant sum) onto the sample's ``GLOBAL`` token.

2. **Table 31 ``TURN_CALC6``** (``Ent.TURN_CALC6`` kids -> ``GLOBAL`` token + acting ``SEAT`` token):
   Chains-of-Binding bound card counts/remaining/best block & damage, Defect front Orb kind (6-way
   one-hot over ``OrbKind6``) / evoke value / net Frost block reachable / net Plasma energy reachable /
   evoke damage to best foe / ``ORB_HP_LOSS_MIN``, Necromancer Summon/Osty HP reachable /
   ``SUMMON_HP_LOSS_MIN`` / unpowered incoming damage bypassing Osty, Surrounded facing (3-way one-hot
   over ``SurroundedFacing6``) / **signed** ``FACE_FLIP_INCOMING_DELTA`` / HP loss now & min if
   face-flipped, and all 15 ``TurnCalc6Flag`` bits.
   Projects via ``turn_calc6_global_out`` onto the sample's ``GLOBAL`` token and ``turn_calc6_seat_out``
   onto the owning acting ``SEAT`` token.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python batch
loops, ZERO dynamic shapes) so forward/backward execute identically under eager CPU/CUDA,
``torch.compile(fullgraph=True)``, and CUDA graphs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import CreatureCol, FoeCalc6Col, G, SeatCol, TurnCalc6Col
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout

CALC6_INPUTS_INIT_SEED = 0x43414C36  # "CAL6"
FOE_CALC6_NUMS = 55  # 39 scalar/sentinel/ratio features + 16 FoeCalc6Flag bits
TURN_CALC6_NUMS = 62  # 38 scalar/signed/ratio + 6 OrbKind6 one-hot + 3 SurroundedFacing6 one-hot + 15 TurnCalc6Flag bits
_C6_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on masked-out rows)


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


class Calc6InputsModule(nn.Module):
    """Zero-initialized Calc6 residual module attached to :class:`~spire.model.SpireNet`."""

    _bits16: Tensor
    _bits15: Tensor
    _orb6: Tensor
    _face3: Tensor
    _seats4: Tensor
    _seat_hp_cols: Tensor

    def __init__(self, layout: TokenLayout, d_model: int, init_std: float) -> None:
        super().__init__()
        self.d_model = d_model

        # --- Existing entity slot indices ---
        self._cre_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cre_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cre_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._seat_id = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._seat_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._seat_max_hp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._seat_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)

        # --- Table 30 FOE_CALC6 slots ---
        self._fc6_phase_dmg = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.PHASE_KNOCKOUT_DMG)
        self._fc6_ko_gap = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.DMG_TO_KNOCKOUT_GAP)
        self._fc6_stun_thr = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.STUN_THRESHOLD_HP)
        self._fc6_hp_to_stun = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.HP_DMG_TO_STUN)
        self._fc6_stun_def = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.STUN_DMG_DEFICIT)
        self._fc6_doom_play = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.PLAYABLE_DOOM_AFTER_ARTIFACT)
        self._fc6_doom_gap = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.DOOM_GAP_AFTER_HAND)
        self._fc6_art = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.ARTIFACT_AMT)
        self._fc6_orb_dmg = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.ORB_EVOKE_DMG_TO_FOE)
        self._fc6_bs_now = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.BACKSTAB_INCOMING_NOW)
        self._fc6_bs_flip = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.BACKSTAB_INCOMING_FLIPPED)
        self._fc6_partner_str = layout.slot(Ent.FOE_CALC6, FoeCalc6Col.PARTNER_ENRAGE_STR)
        self._fc6_flo = layout.slot(Ent.FOE_CALC6, "flags_lo")
        self._fc6_fhi = layout.slot(Ent.FOE_CALC6, "flags_hi")

        # --- Table 31 TURN_CALC6 slots ---
        self._tc6_b_hand = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.BOUND_IN_HAND)
        self._tc6_b_play = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.BOUND_PLAYABLE)
        self._tc6_b_rem = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.BOUND_REMAINING)
        self._tc6_b_blk = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.BEST_BOUND_BLOCK)
        self._tc6_b_dmg = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.BEST_BOUND_DMG)
        self._tc6_orb_kind = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.ORB_FRONT_KIND)
        self._tc6_evoke_v = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.ORB_FRONT_EVOKE_VAL)
        self._tc6_frost_blk = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.ORB_NET_FROST_BLOCK_REACHABLE)
        self._tc6_plasma_en = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.ORB_NET_PLASMA_ENERGY_REACHABLE)
        self._tc6_orb_best_dmg = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.ORB_EVOKE_DMG_BEST_FOE)
        self._tc6_orb_hp_min = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.ORB_HP_LOSS_MIN)
        self._tc6_osty_hp = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.SUMMON_OSTY_HP_REACHABLE)
        self._tc6_osty_hp_min = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.SUMMON_HP_LOSS_MIN)
        self._tc6_unpow_dmg = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.UNPOWERED_INCOMING_DMG)
        self._tc6_facing = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.SURROUNDED_FACING)
        self._tc6_flip_delta = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.FACE_FLIP_INCOMING_DELTA)
        self._tc6_hp_now_flip = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.HP_LOSS_NOW_IF_FACE_FLIPPED)
        self._tc6_hp_min_flip = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.HP_LOSS_MIN_IF_FACE_FLIPPED)
        self._tc6_flags = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.FLAGS)

        # --- Bit-shift / enum-match / column-gather buffers (non-persistent) ---
        self.register_buffer("_bits16", torch.arange(16, dtype=torch.int32), persistent=False)
        self.register_buffer("_bits15", torch.arange(15, dtype=torch.int32), persistent=False)
        self.register_buffer("_orb6", torch.arange(6, dtype=torch.int32), persistent=False)
        self.register_buffer("_face3", torch.arange(3, dtype=torch.int32), persistent=False)
        self.register_buffer("_seats4", torch.arange(4, dtype=torch.long).view(1, 1, 4), persistent=False)
        self.register_buffer(
            "_seat_hp_cols",
            torch.tensor([self._seat_hp, self._seat_max_hp, self._seat_block], dtype=torch.long),
            persistent=False,
        )

        # --- Channel 1: Table 30 FOE_CALC6 -> enemy CREATURE token + GLOBAL token ---
        d_fc6 = min(d_model, 128)
        self.foe_calc6_ln = nn.LayerNorm(FOE_CALC6_NUMS, elementwise_affine=False)
        self.foe_calc6_in = nn.Linear(FOE_CALC6_NUMS, d_fc6)
        self.foe_calc6_owner_out = nn.Linear(d_fc6, d_model, bias=False)
        self.foe_calc6_global_out = nn.Linear(d_fc6, d_model, bias=False)

        # --- Channel 2: Table 31 TURN_CALC6 -> GLOBAL token + acting SEAT token ---
        d_tc6 = min(d_model, 128)
        self.turn_calc6_ln = nn.LayerNorm(TURN_CALC6_NUMS, elementwise_affine=False)
        self.turn_calc6_in = nn.Linear(TURN_CALC6_NUMS, d_tc6)
        self.turn_calc6_global_out = nn.Linear(d_tc6, d_model, bias=False)
        self.turn_calc6_seat_out = nn.Linear(d_tc6, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact 4 output projection parameter names (relative to this module) initialized to zero."""
        return (
            "foe_calc6_owner_out.weight",
            "foe_calc6_global_out.weight",
            "turn_calc6_global_out.weight",
            "turn_calc6_seat_out.weight",
        )

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; all 4 output projections start at exact zero."""
        g = torch.Generator().manual_seed(CALC6_INPUTS_INIT_SEED)
        zero_outs = {
            id(self.foe_calc6_owner_out.weight),
            id(self.foe_calc6_global_out.weight),
            id(self.turn_calc6_global_out.weight),
            id(self.turn_calc6_seat_out.weight),
        }
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if id(m.weight) in zero_outs:
                    m.weight.zero_()
                else:
                    m.weight.copy_(torch.empty(m.weight.shape).normal_(0.0, init_std, generator=g))
                if m.bias is not None:
                    m.bias.zero_()

    def extract_kid_features(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        T: int,
        BT: int,
        B: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad raw feature extraction for ``FOE_CALC6`` and ``TURN_CALC6``."""
        dev = kid_types.device
        with torch.no_grad():
            tt_bt = tok_types.view(B, T)
            tr_bt = tok_raw.view(B, T, -1)

            # Acting seat id + per-seat flat token lookup (B, 4) — 100% static, zero loops
            is_dec_bt = tt_bt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr_bt[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            is_seat_bt = tt_bt == int(Ent.SEAT)
            seat_id_bt = tr_bt[:, :, self._seat_id].long().clamp(0, 3)
            seat_match = is_seat_bt.unsqueeze(-1) & (seat_id_bt.unsqueeze(-1) == self._seats4)  # (B, T, 4)
            seat_exists_b4 = seat_match.any(dim=1)  # (B, 4)
            t_idx = torch.arange(T, device=dev, dtype=torch.long).view(1, T, 1)
            b_off = (torch.arange(B, device=dev, dtype=torch.long) * T).view(B, 1, 1)
            seat_tok_b4 = torch.where(seat_match, b_off + t_idx, 0).sum(dim=1)  # (B, 4)

            is_act_seat_bt = is_seat_bt & (seat_id_bt == act_seat_b.unsqueeze(1))
            seat_hmb = torch.where(
                is_act_seat_bt.unsqueeze(-1),
                torch.index_select(tr_bt, 2, self._seat_hp_cols).float().clamp(min=0.0),
                0.0,
            ).sum(dim=1)  # (B, 3): hp, max_hp, block
            p_hp_b = seat_hmb[:, 0]

            owner_valid = kid_owner < BT
            owner_safe = torch.where(owner_valid, kid_owner, 0)
            b_kid = (owner_safe // T).clamp(0, B - 1)
            p_hp_k = p_hp_b[b_kid].clamp(min=1.0)
            own_types = tok_types[owner_safe]

            # --- Channel 1 raw features: Table 30 FOE_CALC6 ---
            is_fc6 = (kid_types == int(Ent.FOE_CALC6)) & owner_valid
            is_fc6_f = is_fc6.to(dtype)
            is_own_cre_fc6 = is_fc6 & (own_types == int(Ent.CREATURE))
            foe_hp = torch.where(is_own_cre_fc6, tok_raw[owner_safe, self._cre_hp].float().clamp(min=0.0), 0.0)
            foe_blk = torch.where(is_own_cre_fc6, tok_raw[owner_safe, self._cre_block].float().clamp(min=0.0), 0.0)
            foe_hp_safe = foe_hp.clamp(min=1.0)
            foe_ehp_safe = (foe_hp + foe_blk).clamp(min=1.0)

            phase_dmg = kid_raw[:, self._fc6_phase_dmg].float().clamp(min=0.0)
            ko_gap_raw = kid_raw[:, self._fc6_ko_gap].float()
            ko_invul = (ko_gap_raw < 0.0).float()
            ko_gap_pos = ko_gap_raw.clamp(min=0.0)
            stun_thr = kid_raw[:, self._fc6_stun_thr].float().clamp(min=0.0)
            hp_to_stun = kid_raw[:, self._fc6_hp_to_stun].float().clamp(min=0.0)
            stun_def = kid_raw[:, self._fc6_stun_def].float().clamp(min=0.0)
            doom_play = kid_raw[:, self._fc6_doom_play].float().clamp(min=0.0)
            doom_gap_raw = kid_raw[:, self._fc6_doom_gap].float()
            doom_miss = (doom_gap_raw < 0.0).float()
            doom_gap_pos = doom_gap_raw.clamp(min=0.0)
            art_amt = kid_raw[:, self._fc6_art].float().clamp(min=0.0)
            orb_dmg = kid_raw[:, self._fc6_orb_dmg].float().clamp(min=0.0)
            bs_now = kid_raw[:, self._fc6_bs_now].float().clamp(min=0.0)
            bs_flip = kid_raw[:, self._fc6_bs_flip].float().clamp(min=0.0)
            partner_str = kid_raw[:, self._fc6_partner_str].float().clamp(min=0.0)

            fc6_flags = (kid_raw[:, self._fc6_flo].int() & 0x7FFF) | ((kid_raw[:, self._fc6_fhi].int() & 0x7FFF) << 15)
            fc6_bits = ((fc6_flags.unsqueeze(-1) >> self._bits16) & 1).float()
            fc6_scalars = torch.stack(
                [
                    _symlog(phase_dmg),
                    (phase_dmg > 0.0).float(),
                    (phase_dmg / foe_ehp_safe).clamp(0.0, 2.0),
                    ko_invul,
                    _symlog(ko_gap_pos),
                    (ko_gap_raw == 0.0).float(),
                    (ko_gap_pos / foe_ehp_safe).clamp(0.0, 2.0) * (1.0 - ko_invul),
                    (ko_gap_raw > 0.0).float(),
                    _symlog(stun_thr),
                    (stun_thr > 0.0).float(),
                    (stun_thr / foe_hp_safe).clamp(0.0, 2.0),
                    _symlog(hp_to_stun),
                    (hp_to_stun > 0.0).float(),
                    (hp_to_stun / foe_hp_safe).clamp(0.0, 2.0),
                    _symlog(stun_def),
                    ((stun_thr > 0.0) & (stun_def == 0.0)).float(),
                    (stun_def / foe_hp_safe).clamp(0.0, 2.0),
                    _symlog(doom_play),
                    (doom_play > 0.0).float(),
                    (doom_play / foe_hp_safe).clamp(0.0, 2.0),
                    doom_miss,
                    _symlog(doom_gap_pos),
                    (doom_gap_raw == 0.0).float(),
                    (doom_gap_pos / foe_hp_safe).clamp(0.0, 2.0) * (1.0 - doom_miss),
                    (doom_gap_raw > 0.0).float(),
                    _symlog(art_amt),
                    (art_amt > 0.0).float(),
                    (art_amt * 0.25).clamp(0.0, 4.0),
                    _symlog(orb_dmg),
                    (orb_dmg > 0.0).float(),
                    (orb_dmg / foe_ehp_safe).clamp(0.0, 2.0),
                    _symlog(bs_now),
                    (bs_now / p_hp_k).clamp(0.0, 2.0),
                    _symlog(bs_flip),
                    (bs_flip / p_hp_k).clamp(0.0, 2.0),
                    _symlog(bs_now - bs_flip),
                    _symlog(partner_str),
                    (partner_str > 0.0).float(),
                    (partner_str * 0.2).clamp(0.0, 4.0),
                ],
                dim=-1,
            )
            fc6_nums = torch.cat([fc6_scalars, fc6_bits], dim=-1).to(dtype) * is_fc6_f.unsqueeze(-1)

            # --- Channel 2 raw features: Table 31 TURN_CALC6 ---
            is_tc6 = (kid_types == int(Ent.TURN_CALC6)) & owner_valid
            is_tc6_f = is_tc6.to(dtype)
            is_own_cre_tc6 = is_tc6 & (own_types == int(Ent.CREATURE))
            cre_seat_k = tok_raw[owner_safe, self._cre_seat].long()
            tc6_seat_id = torch.where(
                is_own_cre_tc6 & (cre_seat_k >= 0) & (cre_seat_k < 4), cre_seat_k, act_seat_b[b_kid]
            ).clamp(0, 3)
            tc6_seat_tok = seat_tok_b4[b_kid, tc6_seat_id]
            tc6_seat_ok = is_tc6 & seat_exists_b4[b_kid, tc6_seat_id]

            # Use owning player creature HP when available, else acting seat HP
            tc6_cre_hp = torch.where(is_own_cre_tc6, tok_raw[owner_safe, self._cre_hp].float().clamp(min=0.0), 0.0)
            tc6_hp_k = torch.where(tc6_cre_hp > 0.0, tc6_cre_hp, p_hp_k).clamp(min=1.0)

            b_hand = kid_raw[:, self._tc6_b_hand].float().clamp(min=0.0)
            b_play = kid_raw[:, self._tc6_b_play].float().clamp(min=0.0)
            b_rem = kid_raw[:, self._tc6_b_rem].float().clamp(0.0, 1.0)
            b_blk = kid_raw[:, self._tc6_b_blk].float().clamp(min=0.0)
            b_dmg = kid_raw[:, self._tc6_b_dmg].float().clamp(min=0.0)
            orb_kind = kid_raw[:, self._tc6_orb_kind].int()
            orb_oh = (orb_kind.unsqueeze(-1) == self._orb6).float()  # (Nk, 6)
            evoke_v = kid_raw[:, self._tc6_evoke_v].float().clamp(min=0.0)
            frost_blk = kid_raw[:, self._tc6_frost_blk].float().clamp(min=0.0)
            plasma_en = kid_raw[:, self._tc6_plasma_en].float().clamp(min=0.0)
            orb_best_dmg = kid_raw[:, self._tc6_orb_best_dmg].float().clamp(min=0.0)
            orb_hp_min = kid_raw[:, self._tc6_orb_hp_min].float().clamp(min=0.0)
            osty_hp = kid_raw[:, self._tc6_osty_hp].float().clamp(min=0.0)
            osty_hp_min = kid_raw[:, self._tc6_osty_hp_min].float().clamp(min=0.0)
            unpow_dmg = kid_raw[:, self._tc6_unpow_dmg].float().clamp(min=0.0)
            facing = kid_raw[:, self._tc6_facing].int()
            face_oh = (facing.unsqueeze(-1) == self._face3).float()  # (Nk, 3)
            # SIGNED delta: incomingNow - incomingFlipped (< 0, 0, or > 0) — NEVER clamp min=0!
            flip_delta = kid_raw[:, self._tc6_flip_delta].float()
            hp_now_flip = kid_raw[:, self._tc6_hp_now_flip].float().clamp(min=0.0)
            hp_min_flip = kid_raw[:, self._tc6_hp_min_flip].float().clamp(min=0.0)

            tc6_flags = kid_raw[:, self._tc6_flags].int()
            tc6_bits = ((tc6_flags.unsqueeze(-1) >> self._bits15) & 1).float()
            tc6_scalars = torch.stack(
                [
                    (b_hand * 0.2).clamp(0.0, 4.0),
                    (b_hand > 0.0).float(),
                    (b_play * 0.2).clamp(0.0, 4.0),
                    (b_play > 0.0).float(),
                    b_rem,
                    _symlog(b_blk),
                    (b_blk / tc6_hp_k).clamp(0.0, 2.0),
                    _symlog(b_dmg),
                    (b_dmg > 0.0).float(),
                    _symlog(evoke_v),
                    (evoke_v > 0.0).float(),
                    _symlog(frost_blk),
                    (frost_blk > 0.0).float(),
                    (frost_blk / tc6_hp_k).clamp(0.0, 2.0),
                    (plasma_en * 0.25).clamp(0.0, 4.0),
                    (plasma_en > 0.0).float(),
                    _symlog(orb_best_dmg),
                    (orb_best_dmg > 0.0).float(),
                    _symlog(orb_hp_min),
                    (orb_hp_min > 0.0).float(),
                    (orb_hp_min / tc6_hp_k).clamp(0.0, 2.0),
                    _symlog(osty_hp),
                    (osty_hp > 0.0).float(),
                    (osty_hp / tc6_hp_k).clamp(0.0, 2.0),
                    _symlog(osty_hp_min),
                    (osty_hp_min > 0.0).float(),
                    (osty_hp_min / tc6_hp_k).clamp(0.0, 2.0),
                    _symlog(unpow_dmg),
                    (unpow_dmg > 0.0).float(),
                    (unpow_dmg / tc6_hp_k).clamp(0.0, 2.0),
                    _symlog(flip_delta),
                    (flip_delta > 0.0).float(),
                    (flip_delta < 0.0).float(),
                    (flip_delta / tc6_hp_k).clamp(-2.0, 2.0),
                    _symlog(hp_now_flip),
                    (hp_now_flip / tc6_hp_k).clamp(0.0, 2.0),
                    _symlog(hp_min_flip),
                    (hp_min_flip / tc6_hp_k).clamp(0.0, 2.0),
                ],
                dim=-1,
            )
            tc6_nums = torch.cat([tc6_scalars, orb_oh, face_oh, tc6_bits], dim=-1).to(dtype) * is_tc6_f.unsqueeze(-1)
        return fc6_nums, is_fc6, is_fc6_f, tc6_nums, is_tc6, is_tc6_f, b_kid, tc6_seat_tok, tc6_seat_ok

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
        pre_kid_feats: tuple[Tensor, ...] | None = None,
    ) -> Tensor:
        """Apply zero-init residuals for ``FOE_CALC6`` and ``TURN_CALC6`` onto ``P_tok`` (``(BT, d)``)."""
        Nk = kid_types.shape[0]
        if Nk == 0:
            return P_tok

        dev = types.device
        dtype = self.foe_calc6_in.weight.dtype
        if pre_kid_feats is not None:
            fc6_nums, is_fc6, is_fc6_f, tc6_nums, is_tc6, is_tc6_f, b_kid, tc6_seat_tok, tc6_seat_ok = pre_kid_feats
        else:
            if tok_types is None or tok_raw is None:
                tok_types = types.new_zeros(N + 2).index_copy(0, dest, types)[:BT]
                tok_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)[:BT]
            fc6_nums, is_fc6, is_fc6_f, tc6_nums, is_tc6, is_tc6_f, b_kid, tc6_seat_tok, tc6_seat_ok = (
                self.extract_kid_features(tok_types, tok_raw, kid_types, kid_raw, kid_owner, T, BT, B, dtype)
            )

        # --- Learned projections (full autograd) ---
        h_fc6 = F.gelu(self.foe_calc6_in(self.foe_calc6_ln(fc6_nums)), approximate="tanh")
        fc6_mask = is_fc6_f.unsqueeze(-1)
        fc6_owner_delta = self.foe_calc6_owner_out(h_fc6) * fc6_mask
        fc6_global_delta = self.foe_calc6_global_out(h_fc6) * fc6_mask

        h_tc6 = F.gelu(self.turn_calc6_in(self.turn_calc6_ln(tc6_nums)), approximate="tanh")
        tc6_mask = is_tc6_f.unsqueeze(-1)
        tc6_global_delta = self.turn_calc6_global_out(h_tc6) * tc6_mask
        tc6_seat_delta = self.turn_calc6_seat_out(h_tc6) * tc6_seat_ok.to(dtype).unsqueeze(-1)

        # --- Fuse mutually-exclusive entity scatters (FOE_CALC6->CREATURE, TURN_CALC6->SEAT) + GLOBAL scatters ---
        sink = _C6_SINK if dev.type == "cuda" else 1
        sink_rows = BT + (torch.arange(Nk, device=dev) & (sink - 1))
        dst_ent = torch.where(is_fc6, kid_owner, torch.where(tc6_seat_ok, tc6_seat_tok, sink_rows))
        dst_glb = torch.where(is_fc6 | is_tc6, b_kid * T, sink_rows)

        ent_delta = (fc6_owner_delta + tc6_seat_delta).to(P_tok.dtype)
        glb_delta = (fc6_global_delta + tc6_global_delta).to(P_tok.dtype)

        delta_tok = P_tok.new_zeros(BT + sink, P_tok.shape[1])
        delta_tok = delta_tok.index_add(0, dst_ent, ent_delta)
        delta_tok = delta_tok.index_add(0, dst_glb, glb_delta)
        return P_tok + delta_tok[:BT]
