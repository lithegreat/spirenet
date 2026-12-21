"""Zero-initialized pure-Python Fool Control v1 specialist module (``model.fool_control_v1``).

Targets the C#-verified Fool combat sequencing, combat ``Zone.CHOICE``, enemy boss-hazard, and
omitted-power blind spots documented in Section 4.2 of ``fool_h9_forensic_1203.md`` with ZERO
C#/Host/Protocol/Tokenizer changes:

- **Branch 1 — ``Zone.HAND`` Card-Sequencing & Legality (28 dims)**:
  ``LayerNorm(28, no affine) -> Linear(28, 64) -> GELU(tanh) -> Linear(64, d_model, bias=False) @ 0.0``
  (``26,432`` params at ``d_model=384``), masked to acting-seat combat ``Zone.HAND`` ``Ent.CARD`` tokens.
  Covers dead 0-arrow ``Shoot`` (``ArrowCmd.cs:87-116``), ``Wrest``/``Uproot``/``Recall``/``Nail``
  non-Impaled whiffs, 0E live ``Shoot``, ``ChoFirm`` 1-arrow block-halving, ``ChoLimbs`` discount,
  ``StretchPower`` 2x/``ChoKi``/``DeepStretch``/``Bounce``/``Yoga``/``BlossomShot`` ordering,
  ``Aim``-gen & ``PRECISION_POTION`` before ``Shoot``, ``SerratedArrowsPower`` melee-after-Shoot,
  Impaled payoff & Dislodge ordering, Melody scaler waiting, ``KiRest``/``WahBlast`` Melody gating,
  ``Vitriol``/``Sadness`` hand-clog risk, true 0E draw priority (excluding ``Vitriol``),
  ``Aeonglass`` ``WP==1`` self-Wither guard, ``PenNib`` max-attack & Intangible waste guard,
  ``Vambrace`` 2x ``ChoFirm``/``ChoLimbs`` synergy, ``EncorePower`` last-play alert,
  ``EpicRetrieval`` hit-1 readiness, ``TestSubject`` P1 ``Enrage`` discipline, and ``Pocketwatch``
  4th-card alert.
- **Branch 2 — Combat ``Zone.CHOICE`` Card-Selection (14 dims)**:
  ``LayerNorm(14, no affine) -> Linear(14, 48) -> GELU(tanh) -> Linear(48, d_model, bias=False) @ 0.0``
  (``19,152`` params at ``d_model=384``), masked to combat ``Zone.CHOICE`` ``Ent.CARD`` tokens
  (``KI_CHANT``, ``WAH_KI``, ``FLORESCENCE``, ``NEOWS_FURY``, ``GAMBLING_CHIP``). Computes exact
  effective Block with ``StretchPower`` and 2x ``ChoFirm``/``ChoLimbs`` (including dislodge-this-turn),
  lethal-saving block, affordability, ``ChoKi`` Stretch retention, new Melody bits, ``Aim``/``Impaled``
  payoffs, 0E draw, ``Aim``-boosted damage, and ``Sadness``/starter-basic discard targets.
- **Branch 3 — Enemy ``Ent.CREATURE`` Tactical State (10 dims)**:
  ``LayerNorm(10, no affine) -> Linear(10, 48) -> GELU(tanh) -> Linear(48, d_model, bias=False) @ 0.0``
  (``18,960`` params at ``d_model=384``), masked to active combat enemy ``Ent.CREATURE`` tokens
  (including ``WaterfallGiant`` ``AboutToBlow`` invincible ``HP == -1``). Covers ``AboutToBlow`` /
  ``SteamEruption`` lethality, ``Intangible``, ``WitheringPresence == 1`` & count, ``Enrage``,
  impaled arrow count, hit-1 ``EpicRetrieval`` target, and ``Impaled`` + ``SerratedArrows``.
- **Branch 4 — ``Ent.GLOBAL`` Fool Engine & Boss-Hazard State (28 dims, pre + post)**:
  ``LayerNorm(28, no affine) -> Linear(28, 64) -> GELU(tanh) -> {glob_in_out, glob_post_out} @ 0.0``
  (``51,008`` params at ``d_model=384``), strictly 0 out of combat, broadcast onto ``Ent.GLOBAL``
  tokens as clean ``(BT, 28)`` / ``(BT,)`` tensors (zero ``(B,)``/``(BT,)`` shape mixing or
  ``F.pad(..., T-1)`` in ``_c_core``). Covers all 11 omitted Fool powers (``HIDDEN_ROOTS``, ``ENCORE``,
  ``MOTIF``, ``ARCHERY``, ``CHO_BARBS``, ``TUNE``, ``VIOLENT_CHORD``, ``LOST_LUTE``, ``MYTHIC_FORM``,
  ``ENNUI``, ``RETAIN_HAND``), exact Melody bits & Arrow economy, Sadness/Hand pressure,
  ``PRECISION_POTION``, 2x Stretch sink & dead-Shoot hand flags, and boss-hazard / relic alerts
  (``WP==1``, ``SteamEruption``, ``AboutToBlow``, ``Ringing``, ``Disintegration``, ``ChainsOfBinding``,
  ``PenNib ctr==9``).

Total parameter budget at ``d_model = 384``: ``26,432 + 19,152 + 18,960 + 51,008 = 115,552`` params
(5 zero-initialized bias-free output weights -> exact ``0.0`` Step-0 parity in fp32 & bf16).
All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python loops
in forward/extraction, ZERO hardcoded raw vocab IDs) so forward/backward execute identically under
eager CPU/CUDA, ``torch.compile(fullgraph=True, dynamic=True)``, ``CompiledSpireNet``, and CUDA graphs.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .fool_mech import (
    F_IS_SADNESS,
    F_SADNESS_GEN,
    F_SADNESS_PAYOFF,
    F_TRUE_CHO,
    F_TRUE_KI,
    F_TRUE_SHOOT,
    F_TRUE_WAH,
    parse_fool_card_mech,
)
from .schema import (
    ArrowCol,
    CardCol,
    CostFlag,
    CreatureCol,
    CreatureKind,
    FoeCol,
    FoeFlag,
    G,
    HandFlag,
    IntentCol,
    ItemZone,
    PotionCol,
    PotionFlag,
    PowerCol,
    PubFoePassiveCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    TurnCol,
    TurnFlag,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

FOOL_CONTROL_V1_INIT_SEED = 0x464F4F31  # "FOO1"

FOOL_CONTROL_V1_HAND_DIM = 28
FOOL_CONTROL_V1_HAND_HIDDEN = 64

FOOL_CONTROL_V1_CHOICE_DIM = 14
FOOL_CONTROL_V1_CHOICE_HIDDEN = 48

FOOL_CONTROL_V1_CR_DIM = 10
FOOL_CONTROL_V1_CR_HIDDEN = 48

FOOL_CONTROL_V1_GLOB_DIM = 28
FOOL_CONTROL_V1_GLOB_HIDDEN = 64

# [CALC6R5_FOOL_CONTROL_V2] Direct zero-init V2 net-cost / energy-refund / YahPowerArmed residual channels
FOOL_CONTROL_V2_HAND_DIM = 8
FOOL_CONTROL_V2_GLOB_DIM = 6

_FC_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on non-matching rows)

# Static card lookup table columns (float32, indexed by CardCol.CARD_ID)
_SC_IS_ATTACK = 0
_SC_IS_SKILL = 1
_SC_GAINS_BLOCK = 2
_SC_IS_BASIC = 3
_SC_IS_TRUE_SHOOT = 4
_SC_IS_WAH = 5
_SC_IS_CHO = 6
_SC_IS_KI = 7
_SC_IS_IMP_WHIFF = 8      # WREST, UPROOT, RECALL, NAIL (0 effect when target non-Impaled)
_SC_IS_DISLODGE_ALL = 9   # WREST, UPROOT, RECALL (dislodges all arrows from target)
_SC_IS_IMP_PAYOFF = 10    # WAH_HAMMER, KI_HOP, BOW_SMACK, NAIL
_SC_IS_STRETCH_GEN = 11   # DEEP_STRETCH, BOUNCE, YOGA (immediate self Stretch)
_SC_IS_AIM_GEN = 12       # CHO_READY, NOCK, ARROW_STAB, BRACE, SHOW_OFF (immediate Aim)
_SC_IS_MEL_SCALER = 13    # RHYTHM_STRIKE, STEADY_CADENCE, MELODIC_SHOT, HARMONIC_SHIELD
_SC_IS_SADNESS_GEN = 14   # VITRIOL, SELF_DEPRECATE, BRIGHTEN_UP, JEST, RUMMAGE, MOURNING_BLOW, SORROWFUL_STRIKE, ENNUI
_SC_IS_SADNESS_PAYOFF = 15
_SC_IS_SADNESS = 16
_SC_IS_UNCOND_DRAW = 17   # Unconditional immediate draw card (explicitly excludes VITRIOL, ENCORE, WREST, Sadness-gens)
_SC_BASE_DMG_U0 = 18
_SC_BASE_DMG_U1 = 19
_SC_BASE_BLK_U0 = 20
_SC_BASE_BLK_U1 = 21
_SC_BASE_HITS_U0 = 22
_SC_BASE_HITS_U1 = 23
_N_STATIC_CARD_COLS = 24

_DRAW_WORD_RE = re.compile(r"\bdraw\b")
_DISQUALIFY_0E_DRAW_PHRASES: tuple[str, ...] = (
    "next turn",
    "fewer",
    "cannot draw",
    "if ",
    "whenever",
    "at the start",
    "exhaust your",
    "discard your",
    "you can only play",
    "sadness",
    "soot",
    "burn",
    "lose ",
)
_EXPLICIT_NON_0E_DRAW: frozenset[str] = frozenset({
    "VITRIOL",
    "ENCORE",
    "WREST",
    "IMPATIENCE",
    "RESTLESSNESS",
    "WHEEL_OF_FORTUNE",
    "THE_STAR",
    "THE_SUN",
    "THE_DEVIL",
    "AMNESIA",
    "MIND_ROT",
    "SELF_DEPRECATE",
    "BRIGHTEN_UP",
    "RUMMAGE",
    "OVERCLOCK",
    "OFFERING",
    "BRIGHTEST_FLAME",
    "CALCULATED_GAMBLE",
    "BATTLE_TRANCE",
    "REBOOT",
})
_IMP_WHIFF_CARDS: frozenset[str] = frozenset({"WREST", "UPROOT", "RECALL", "NAIL"})
_DISLODGE_ALL_CARDS: frozenset[str] = frozenset({"WREST", "UPROOT", "RECALL"})
_IMP_PAYOFF_CARDS: frozenset[str] = frozenset({"WAH_HAMMER", "KI_HOP", "BOW_SMACK", "NAIL"})
_STRETCH_GEN_IMM_CARDS: frozenset[str] = frozenset({"DEEP_STRETCH", "BOUNCE", "YOGA"})
_AIM_GEN_IMM_CARDS: frozenset[str] = frozenset({"CHO_READY", "NOCK", "ARROW_STAB", "BRACE", "SHOW_OFF"})
_MEL_SCALER_CARDS: frozenset[str] = frozenset({"RHYTHM_STRIKE", "STEADY_CADENCE", "MELODIC_SHOT", "HARMONIC_SHIELD"})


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


def _var_base(rec: Mapping[str, Any], *names: str) -> float:
    vs = rec.get("vars")
    if not isinstance(vs, Mapping):
        return 0.0
    for nm in names:
        entry = vs.get(nm)
        if isinstance(entry, Mapping):
            val = entry.get("base")
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
    return 0.0


def build_fool_control_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build deterministic ``(n_card_rows, _N_STATIC_CARD_COLS)`` float32 table via catalog/vocab only."""
    tbl = np.zeros((n_card_rows, _N_STATIC_CARD_COLS), dtype=np.float32)
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    c_entries = vocab["card"].entries if "card" in vocab.categories else ()
    for idx, levels in catalog.entries.get("card", {}).items():
        if not (0 < idx < n_card_rows and isinstance(levels, list) and levels and isinstance(levels[0], Mapping)):
            continue
        rec0 = levels[0]
        rec1 = levels[1] if len(levels) > 1 and isinstance(levels[1], Mapping) else rec0
        nm = (c_entries[idx] if idx < len(c_entries) else "").upper()
        ctype = str(rec0.get("type") or "")
        tags = {str(t) for t in (rec0.get("tags") or ())}
        txt = str(rec0.get("text") or "")
        tl = txt.lower()
        vns = set((rec0.get("vars") or {}).keys()) if isinstance(rec0.get("vars"), Mapping) else set()

        row = tbl[idx]
        if ctype == "Attack":
            row[_SC_IS_ATTACK] = 1.0
        elif ctype == "Skill":
            row[_SC_IS_SKILL] = 1.0
        if bool(rec0.get("gains_block")) or ("Block" in vns) or ("CalculatedBlock" in vns):
            row[_SC_GAINS_BLOCK] = 1.0
        if bool(rec0.get("is_basic_strike_or_defend")):
            row[_SC_IS_BASIC] = 1.0

        fvec = parse_fool_card_mech(nm, rec0)
        if "Shoot" in tags or fvec[F_TRUE_SHOOT] > 0.5:
            row[_SC_IS_TRUE_SHOOT] = 1.0
        if "Wah" in tags or fvec[F_TRUE_WAH] > 0.5:
            row[_SC_IS_WAH] = 1.0
        if "Cho" in tags or fvec[F_TRUE_CHO] > 0.5:
            row[_SC_IS_CHO] = 1.0
        if "Ki" in tags or fvec[F_TRUE_KI] > 0.5:
            row[_SC_IS_KI] = 1.0

        if nm in _IMP_WHIFF_CARDS:
            row[_SC_IS_IMP_WHIFF] = 1.0
        if nm in _DISLODGE_ALL_CARDS:
            row[_SC_IS_DISLODGE_ALL] = 1.0
        if nm in _IMP_PAYOFF_CARDS:
            row[_SC_IS_IMP_PAYOFF] = 1.0
        if nm in _STRETCH_GEN_IMM_CARDS or (
            "StretchPower" in vns and ctype == "Skill" and nm != "ENRAPTURE" and "another player" not in tl
        ):
            row[_SC_IS_STRETCH_GEN] = 1.0
        if nm in _AIM_GEN_IMM_CARDS or ("AimPower" in vns and ctype in ("Attack", "Skill")):
            row[_SC_IS_AIM_GEN] = 1.0
        if nm in _MEL_SCALER_CARDS:
            row[_SC_IS_MEL_SCALER] = 1.0
        if fvec[F_SADNESS_GEN] > 0.5:
            row[_SC_IS_SADNESS_GEN] = 1.0
        if fvec[F_SADNESS_PAYOFF] > 0.5:
            row[_SC_IS_SADNESS_PAYOFF] = 1.0
        if nm == "SADNESS" or fvec[F_IS_SADNESS] > 0.5:
            row[_SC_IS_SADNESS] = 1.0

        # True unconditional immediate draw (explicitly excludes VITRIOL, ENCORE, WREST, Sadness-gens)
        if (
            ctype in ("Skill", "Attack")
            and nm not in _EXPLICIT_NON_0E_DRAW
            and row[_SC_IS_SADNESS_GEN] < 0.5
            and row[_SC_IS_IMP_WHIFF] < 0.5
            and bool(_DRAW_WORD_RE.search(tl))
            and not any(p in tl for p in _DISQUALIFY_0E_DRAW_PHRASES)
        ):
            row[_SC_IS_UNCOND_DRAW] = 1.0

        row[_SC_BASE_DMG_U0] = _var_base(rec0, "Damage", "CalculatedDamage", "CalculationBase") if ctype == "Attack" else 0.0
        row[_SC_BASE_DMG_U1] = _var_base(rec1, "Damage", "CalculatedDamage", "CalculationBase") if ctype == "Attack" else 0.0
        row[_SC_BASE_BLK_U0] = _var_base(rec0, "Block", "CalculatedBlock", "CalculationBase") if row[_SC_GAINS_BLOCK] > 0.5 else 0.0
        row[_SC_BASE_BLK_U1] = _var_base(rec1, "Block", "CalculatedBlock", "CalculationBase") if row[_SC_GAINS_BLOCK] > 0.5 else 0.0
        row[_SC_BASE_HITS_U0] = max(1.0, _var_base(rec0, "HitCount", "CalculatedHits"))
        row[_SC_BASE_HITS_U1] = max(1.0, _var_base(rec1, "HitCount", "CalculatedHits"))
    return tbl


class FoolControlV1Module(nn.Module):
    """Zero-initialized pure-Python Fool Control v1 specialist attached to :class:`~spire.model.SpireNet`."""

    _card_tbl: Tensor

    def __init__(
        self,
        layout: TokenLayout,
        d_model: int,
        catalog: Catalog | None = None,
        init_std: float = 0.02,
        *,
        v2: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.v2 = bool(v2)
        self._n_card_rows = layout.regions["card"][1]
        vocab = None if catalog is None else catalog.vocab

        card_tbl = build_fool_control_card_table(catalog, self._n_card_rows)
        self.register_buffer("_card_tbl", torch.from_numpy(card_tbl), persistent=False)

        # Specific Fool card IDs (zero hardcoded raw ints; 0 = PAD never matched if absent)
        self._id_c_chofirm = _lookup_id(vocab, "card", "CHO_FIRM")
        self._id_c_cholimbs = _lookup_id(vocab, "card", "CHO_LIMBS")
        self._id_c_choki = _lookup_id(vocab, "card", "CHO_KI")
        self._id_c_blossom_shot = _lookup_id(vocab, "card", "BLOSSOM_SHOT")
        self._id_c_kirest = _lookup_id(vocab, "card", "KI_REST")
        self._id_c_wahblast = _lookup_id(vocab, "card", "WAH_BLAST")
        self._id_c_coda = _lookup_id(vocab, "card", "CODA")
        self._id_c_epic_ret = _lookup_id(vocab, "card", "EPIC_RETRIEVAL")
        self._id_c_heavy_shot = _lookup_id(vocab, "card", "HEAVY_SHOT")
        # [CALC6R5_FOOL_CONTROL_V2] Energy-refund & discard-return card IDs
        self._id_c_bow_smack = _lookup_id(vocab, "card", "BOW_SMACK")
        self._id_c_joy = _lookup_id(vocab, "card", "JOY")
        self._id_c_encore = _lookup_id(vocab, "card", "ENCORE")
        self._id_c_whistling_arrows = _lookup_id(vocab, "card", "WHISTLING_ARROWS")

        # Power IDs (existing + 11 omitted Fool powers + boss hazards)
        self._id_pw_aim = _lookup_id(vocab, "power", "AIM_POWER")
        self._id_pw_stretch = _lookup_id(vocab, "power", "STRETCH_POWER")
        self._id_pw_serrated = _lookup_id(vocab, "power", "SERRATED_ARROWS_POWER")
        self._id_pw_impaled = _lookup_id(vocab, "power", "IMPALED_POWER")

        self._id_pw_hidden_roots = _lookup_id(vocab, "power", "HIDDEN_ROOTS_POWER")
        self._id_pw_encore = _lookup_id(vocab, "power", "ENCORE_POWER")
        self._id_pw_motif = _lookup_id(vocab, "power", "MOTIF_POWER")
        self._id_pw_archery = _lookup_id(vocab, "power", "ARCHERY_POWER")
        self._id_pw_cho_barbs = _lookup_id(vocab, "power", "CHO_BARBS_POWER")
        self._id_pw_tune = _lookup_id(vocab, "power", "TUNE_POWER")
        self._id_pw_violent_chord = _lookup_id(vocab, "power", "VIOLENT_CHORD_POWER")
        self._id_pw_lost_lute = _lookup_id(vocab, "power", "LOST_LUTE_POWER")
        self._id_pw_mythic_form = _lookup_id(vocab, "power", "MYTHIC_FORM_POWER")
        self._id_pw_ennui = _lookup_id(vocab, "power", "ENNUI_POWER")
        self._id_pw_retain_hand = _lookup_id(vocab, "power", "RETAIN_HAND_POWER")
        # [CALC6R5_FOOL_CONTROL_V2] YahPower & CompostPower IDs
        self._id_pw_yah = _lookup_id(vocab, "power", "YAH_POWER")
        self._id_pw_compost = _lookup_id(vocab, "power", "COMPOST_POWER")

        self._id_pw_steam = _lookup_id(vocab, "power", "STEAM_ERUPTION_POWER")
        self._id_pw_intangible = _lookup_id(vocab, "power", "INTANGIBLE_POWER")
        self._id_pw_withering = _lookup_id(vocab, "power", "WITHERING_PRESENCE_POWER")
        self._id_pw_enrage = _lookup_id(vocab, "power", "ENRAGE_POWER")
        self._id_pw_ringing = _lookup_id(vocab, "power", "RINGING_POWER")
        self._id_pw_disint = _lookup_id(vocab, "power", "DISINTEGRATION_POWER")
        self._id_pw_chains = _lookup_id(vocab, "power", "CHAINS_OF_BINDING_POWER")

        # Relics, Potions, Vars, and Enums
        self._id_r_pen_nib = _lookup_id(vocab, "relic", "PEN_NIB")
        self._id_r_pocketwatch = _lookup_id(vocab, "relic", "POCKETWATCH")
        self._id_r_vambrace = _lookup_id(vocab, "relic", "VAMBRACE")
        self._id_r_stat_active = _lookup_id(vocab, "enum:RelicStatus", "Active")
        self._id_p_precision = _lookup_id(vocab, "potion", "PRECISION_POTION")
        self._id_arr_avail = _lookup_id(vocab, "enum:ArrowStatus", "Retrieved")
        self._id_arr_away = _lookup_id(vocab, "enum:ArrowStatus", "Away")
        self._id_int_attack = _lookup_id(vocab, "enum:IntentType", "Attack")
        self._id_int_stun = _lookup_id(vocab, "enum:IntentType", "Stun")
        self._id_int_deathblow = _lookup_id(vocab, "enum:IntentType", "DeathBlow")
        self._id_hp_inf_nonum = _lookup_id(vocab, "enum:HpDisplay", "InfiniteWithoutNumbers")

        self._id_v_dmg = _lookup_id(vocab, "var_name", "Damage")
        self._id_v_calc_dmg = _lookup_id(vocab, "var_name", "CalculatedDamage")
        self._id_v_blk = _lookup_id(vocab, "var_name", "Block")
        self._id_v_calc_blk = _lookup_id(vocab, "var_name", "CalculatedBlock")
        self._id_v_hits = _lookup_id(vocab, "var_name", "HitCount")
        self._id_v_calc_hits = _lookup_id(vocab, "var_name", "CalculatedHits")

        # TokenLayout slots
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_blk = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_en = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_arr_slots = layout.slot(Ent.SEAT, SeatCol.ARROW_SLOTS)
        self._s_arr_avail = layout.slot(Ent.SEAT, SeatCol.ARROWS_AVAILABLE)
        self._s_melody = layout.slot(Ent.SEAT, SeatCol.MELODY_BITS)
        self._s_cards_played = layout.slot(Ent.SEAT, SeatCol.CARDS_PLAYED_TURN)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_base = layout.slot(Ent.VAR, VarCol.BASE)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_hp_disp = layout.slot(Ent.CREATURE, CreatureCol.HP_DISPLAY)
        self._cr_blk = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._int_type = layout.slot(Ent.INTENT, IntentCol.INTENT_TYPE)
        self._int_hits = layout.slot(Ent.INTENT, IntentCol.HITS)
        self._int_dmg0 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0)
        self._int_dmg1 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1)
        self._int_dmg2 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2)
        self._int_dmg3 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_cnt = layout.slot(Ent.RELIC, RelicCol.COUNTER)
        self._r_status = layout.slot(Ent.RELIC, RelicCol.STATUS)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        self._p_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._p_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._p_pid = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._p_flags = layout.slot(Ent.POTION, PotionCol.FLAGS)

        self._arr_seat = layout.slot(Ent.ARROW, ArrowCol.SEAT)
        self._arr_status = layout.slot(Ent.ARROW, ArrowCol.STATUS)

        self._has_turn = Ent.TURN in layout.specs
        if self._has_turn:
            self._t_inc = layout.slot(Ent.TURN, TurnCol.INCOMING)
            self._t_edmg = layout.slot(Ent.TURN, TurnCol.END_DMG)
            self._t_eblk = layout.slot(Ent.TURN, TurnCol.END_BLOCK)
            self._t_loss_now = layout.slot(Ent.TURN, TurnCol.HP_LOSS_NOW)
            self._t_flags = layout.slot(Ent.TURN, TurnCol.FLAGS)
        else:
            self._t_inc = self._t_edmg = self._t_eblk = self._t_loss_now = self._t_flags = 0

        # [MECH_BUGFIX_1204] FOE kill-dislodge + PUB_FOE_PASSIVE STUCK_ARROWS
        self._has_foe = Ent.FOE in layout.specs
        if self._has_foe:
            self._f_to_kill = layout.slot(Ent.FOE, FoeCol.TO_KILL)
            self._f_flags = layout.slot(Ent.FOE, FoeCol.FLAGS)
        else:
            self._f_to_kill = self._f_flags = 0

        self._has_pub_foe = bool(getattr(layout, "public_inputs_v2", False))
        if self._has_pub_foe:
            self._pf_stuck = layout.slot(Ent.PUB_FOE_PASSIVE, PubFoePassiveCol.STUCK_ARROWS)
        else:
            self._pf_stuck = 0

        # Branch 1: Zone.HAND (28 -> 64 -> d_model) = 26,432 params at d=384
        self.hand_ln = nn.LayerNorm(FOOL_CONTROL_V1_HAND_DIM, elementwise_affine=False)
        self.hand_in = nn.Linear(FOOL_CONTROL_V1_HAND_DIM, FOOL_CONTROL_V1_HAND_HIDDEN)
        self.hand_out = nn.Linear(FOOL_CONTROL_V1_HAND_HIDDEN, d_model, bias=False)

        # Branch 2: Combat Zone.CHOICE (14 -> 48 -> d_model) = 19,152 params at d=384
        self.choice_ln = nn.LayerNorm(FOOL_CONTROL_V1_CHOICE_DIM, elementwise_affine=False)
        self.choice_in = nn.Linear(FOOL_CONTROL_V1_CHOICE_DIM, FOOL_CONTROL_V1_CHOICE_HIDDEN)
        self.choice_out = nn.Linear(FOOL_CONTROL_V1_CHOICE_HIDDEN, d_model, bias=False)

        # Branch 3: Enemy Ent.CREATURE (10 -> 48 -> d_model) = 18,960 params at d=384
        self.cr_ln = nn.LayerNorm(FOOL_CONTROL_V1_CR_DIM, elementwise_affine=False)
        self.cr_in = nn.Linear(FOOL_CONTROL_V1_CR_DIM, FOOL_CONTROL_V1_CR_HIDDEN)
        self.cr_out = nn.Linear(FOOL_CONTROL_V1_CR_HIDDEN, d_model, bias=False)

        # Branch 4: Ent.GLOBAL pre + post (28 -> 64 -> {d_model, d_model}) = 51,008 params at d=384
        self.glob_ln = nn.LayerNorm(FOOL_CONTROL_V1_GLOB_DIM, elementwise_affine=False)
        self.glob_in = nn.Linear(FOOL_CONTROL_V1_GLOB_DIM, FOOL_CONTROL_V1_GLOB_HIDDEN)
        self.glob_in_out = nn.Linear(FOOL_CONTROL_V1_GLOB_HIDDEN, d_model, bias=False)
        self.glob_post_out = nn.Linear(FOOL_CONTROL_V1_GLOB_HIDDEN, d_model, bias=False)

        # [CALC6R5_FOOL_CONTROL_V2] Direct zero-init V2 linear residual projections
        # (preserves V1 LayerNorm & masks untouched -> exact 0.0 Step-0 diff + 1.0x Step-1 grads)
        if self.v2:
            self.hand_v2_out: nn.Linear | None = nn.Linear(FOOL_CONTROL_V2_HAND_DIM, d_model, bias=False)
            self.glob_v2_in_out: nn.Linear | None = nn.Linear(FOOL_CONTROL_V2_GLOB_DIM, d_model, bias=False)
            self.glob_v2_post_out: nn.Linear | None = nn.Linear(FOOL_CONTROL_V2_GLOB_DIM, d_model, bias=False)
        else:
            self.hand_v2_out = None
            self.glob_v2_in_out = None
            self.glob_v2_post_out = None

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact output projection parameter names (relative to this module) initialized to zero."""
        base = (
            "hand_out.weight",
            "choice_out.weight",
            "cr_out.weight",
            "glob_in_out.weight",
            "glob_post_out.weight",
        )
        if self.v2:
            return base + (
                "hand_v2_out.weight",
                "glob_v2_in_out.weight",
                "glob_v2_post_out.weight",
            )
        return base

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; all output weights start at exact 0.0."""
        g = torch.Generator().manual_seed(FOOL_CONTROL_V1_INIT_SEED)
        for lin in (self.hand_in, self.choice_in, self.cr_in, self.glob_in):
            lin.weight.copy_(torch.empty(lin.weight.shape).normal_(0.0, init_std, generator=g))
            lin.bias.zero_()
        self.hand_out.weight.zero_()
        self.choice_out.weight.zero_()
        self.cr_out.weight.zero_()
        self.glob_in_out.weight.zero_()
        self.glob_post_out.weight.zero_()
        if self.hand_v2_out is not None:
            self.hand_v2_out.weight.zero_()
        if self.glob_v2_in_out is not None:
            self.glob_v2_in_out.weight.zero_()
        if self.glob_v2_post_out is not None:
            self.glob_v2_post_out.weight.zero_()

    def extract_features(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad extraction returning 8 clean ``(BT, ...)`` tensors (zero ``(B,)`` mixing in core):

        ``(hand_feats (BT,28), hand_mask (BT,), choice_feats (BT,14), choice_mask (BT,),``
        `` cr_feats (BT,10), cr_mask (BT,), glob_feats (BT,28), glob_mask (BT,))`` in ``dtype``.
        """
        dev = types.device
        with torch.no_grad():
            BT = B * T
            M = types.shape[0]
            sink_b = _FC_SINK if dev.type == "cuda" else 1
            sink_bt = _FC_SINK if dev.type == "cuda" else 1
            row_id = torch.arange(M, device=dev)
            sink_b_rows = B + (row_id & (sink_b - 1))
            sink_bt_rows = (BT + 1) + (row_id & (sink_bt - 1))

            tok_ok = dest < BT
            b_tok = (dest // T).clamp(0, B - 1)
            tok_idx_clamped = dest.clamp(0, BT - 1)
            tok_dst = torch.where(tok_ok, dest, sink_bt_rows)

            rel0 = rel[:, 0]
            rel0_ok = (rel0 >= 0) & (rel0 < BT)
            rel0_tok = torch.where(rel0_ok, rel0, BT)
            rel0_b = (rel0 // T).clamp(0, B - 1)

            rel1 = rel[:, 1]
            rel1_ok = (rel1 >= 0) & (rel1 < BT)
            rel1_tok = torch.where(rel1_ok, rel1, BT)

            # ---- 1. GLOBAL in_combat & DECISION acting_seat ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_dec = (types == int(Ent.DECISION)) & tok_ok
            gd_vals = torch.stack(
                [
                    torch.where(is_glob, (raw[:, self._g_in_combat] > 0).float(), 0.0),
                    torch.where(is_dec, raw[:, self._dec_act_seat].clamp(0, 3).float(), 0.0),
                ],
                dim=1,
            )
            gd_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob | is_dec, b_tok, sink_b_rows), gd_vals
            )[:B]
            in_combat_b = gd_b[:, 0] > 0.5
            in_combat_f = in_combat_b.float()
            in_combat_tok = in_combat_b[b_tok]
            act_seat_b = gd_b[:, 1].round().long().clamp(0, 3)
            act_seat_of_tok = act_seat_b[b_tok]

            # ---- 2. Acting SEAT stats + Ent.ARROW counts ----
            is_act_seat = (
                (types == int(Ent.SEAT))
                & tok_ok
                & (raw[:, self._s_seat].long() == act_seat_of_tok)
            )
            is_arr = (
                (types == int(Ent.ARROW))
                & tok_ok
                & (raw[:, self._arr_seat].long() == act_seat_of_tok)
            )
            arr_st = raw[:, self._arr_status].long()
            is_arr_avail = is_arr & (arr_st == self._id_arr_avail) & (self._id_arr_avail > 0)
            is_arr_away = is_arr & (arr_st == self._id_arr_away) & (self._id_arr_away > 0)

            sa_vals = torch.stack(
                [
                    torch.where(is_act_seat, raw[:, self._s_hp].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_blk].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_en].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_arr_slots].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_arr_avail].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_melody].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_cards_played].float().clamp_min(0.0), 0.0),
                    is_arr_avail.float(),
                    is_arr_away.float(),
                    is_arr.float(),
                ],
                dim=1,
            )
            sa_b = torch.zeros((B + sink_b, 10), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_act_seat | is_arr, b_tok, sink_b_rows), sa_vals
            )[:B]
            seat_hp_b = sa_b[:, 0]
            seat_blk_b = sa_b[:, 1]
            seat_en_b = sa_b[:, 2]
            seat_arr_slots_b = sa_b[:, 3]
            arr_avail_b = torch.maximum(sa_b[:, 4], sa_b[:, 7])
            mel_bits_b = sa_b[:, 5].round().long() & 7
            cards_played_b = sa_b[:, 6].round().long()
            arr_away_tok_b = sa_b[:, 8]
            arr_total_tok_b = sa_b[:, 9]

            played_wah_b = (mel_bits_b & 1) != 0
            played_cho_b = ((mel_bits_b >> 1) & 1) != 0
            played_ki_b = ((mel_bits_b >> 2) & 1) != 0

            # ---- 3. Creatures role map (1=acting player, 2=active combat enemy, incl. HP==-1 AboutToBlow!) ----
            is_cr = (types == int(Ent.CREATURE)) & tok_ok
            cr_kind = raw[:, self._cr_kind].long()
            cr_seat = raw[:, self._cr_seat].long()
            cr_alive = raw[:, self._cr_alive] == 1
            cr_hp = raw[:, self._cr_hp].float()
            cr_hp_disp = raw[:, self._cr_hp_disp].long()
            cr_blk = raw[:, self._cr_blk].float().clamp_min(0.0)

            is_act_player = is_cr & (cr_kind == int(CreatureKind.PLAYER)) & (cr_seat == act_seat_of_tok)
            is_enemy_active = is_cr & (cr_kind == int(CreatureKind.ENEMY)) & cr_alive & in_combat_tok

            # Use int32 (not int64) for index_add so Apple M1/M2 MPS Metal shaders never hit 64-bit atomic failure.
            role_val = torch.where(is_act_player, 1, torch.where(is_enemy_active, 2, 0)).to(torch.int32)
            tok_role = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.int32).index_add(
                0, torch.where(is_act_player | is_enemy_active, tok_dst, sink_bt_rows), role_val
            )[: BT + 1].long()

            # Fallback HP/Block from acting player creature if SEAT row omitted
            p_cr_vals = torch.stack(
                [
                    torch.where(is_act_player, cr_hp.clamp_min(0.0), 0.0),
                    torch.where(is_act_player, cr_blk, 0.0),
                ],
                dim=1,
            )
            p_cr_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_act_player, b_tok, sink_b_rows), p_cr_vals
            )[:B]
            seat_hp_b = torch.where(seat_hp_b > 0.0, seat_hp_b, p_cr_b[:, 0])
            seat_blk_b = torch.maximum(seat_blk_b, p_cr_b[:, 1])

            # ---- 4. Enemy Intents & TURN Calc ----
            is_intent = (types == int(Ent.INTENT)) & rel0_ok
            int_on_e = is_intent & (tok_role[rel0_tok] == 2)
            int_type = raw[:, self._int_type].long()
            int_hits = raw[:, self._int_hits].float().clamp_min(1.0)
            int_dmg_all = torch.stack(
                [
                    raw[:, self._int_dmg0].float().clamp_min(0.0),
                    raw[:, self._int_dmg1].float().clamp_min(0.0),
                    raw[:, self._int_dmg2].float().clamp_min(0.0),
                    raw[:, self._int_dmg3].float().clamp_min(0.0),
                ],
                dim=1,
            )
            int_dmg_act = int_dmg_all.gather(1, act_seat_b[rel0_b].unsqueeze(1)).squeeze(1) * int_hits
            is_int_stun = int_on_e & (int_type == self._id_int_stun) & (self._id_int_stun > 0)
            is_int_deathblow = int_on_e & (int_type == self._id_int_deathblow) & (self._id_int_deathblow > 0)
            is_int_atk = int_on_e & (
                ((int_type == self._id_int_attack) & (self._id_int_attack > 0)) | is_int_deathblow
            )

            cr_int_vals = torch.stack(
                [
                    is_int_stun.float(),
                    is_int_deathblow.float(),
                    torch.where(is_int_deathblow, int_dmg_act, 0.0),
                ],
                dim=1,
            )
            cr_int_tok = torch.zeros((BT + 1 + sink_bt, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(int_on_e, rel0_tok, sink_bt_rows), cr_int_vals
            )[:BT]
            intent_inc_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_int_atk, rel0_b, sink_b_rows), torch.where(is_int_atk, int_dmg_act, 0.0)
            )[:B]

            if self._has_turn:
                is_turn = (types == int(Ent.TURN)) & rel0_ok & (tok_role[rel0_tok] == 1)
                turn_vals = torch.stack(
                    [
                        is_turn.float(),
                        torch.where(
                            is_turn,
                            raw[:, self._t_inc].float().clamp_min(0.0)
                            + raw[:, self._t_edmg].float().clamp_min(0.0),
                            0.0,
                        ),
                        torch.where(is_turn, raw[:, self._t_eblk].float().clamp_min(0.0), 0.0),
                        torch.where(is_turn, raw[:, self._t_loss_now].float().clamp_min(0.0), 0.0),
                        (is_turn & ((raw[:, self._t_flags].long() & int(TurnFlag.YAH_POWER_ARMED)) != 0)).float(),
                    ],
                    dim=1,
                )
                turn_b = torch.zeros((B + sink_b, 5), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_turn, rel0_b, sink_b_rows), turn_vals
                )[:B]
                has_turn_b = turn_b[:, 0] > 0.5
                inc_dmg_b = torch.where(has_turn_b, turn_b[:, 1], intent_inc_b)
                eff_cur_blk_b = torch.where(has_turn_b, seat_blk_b + turn_b[:, 2], seat_blk_b)
                full_blocked_b = torch.where(has_turn_b, turn_b[:, 3] <= 0.0, eff_cur_blk_b >= inc_dmg_b)
                yah_armed_b = has_turn_b & (turn_b[:, 4] > 0.5)
            else:
                inc_dmg_b = intent_inc_b
                eff_cur_blk_b = seat_blk_b
                full_blocked_b = eff_cur_blk_b >= inc_dmg_b
                yah_armed_b = torch.zeros(B, device=dev, dtype=torch.bool)

            # ---- 5. Powers (Acting player 18 cols + Enemy per-creature 5 cols + WP/Impaled amin) ----
            is_pow = (types == int(Ent.POWER)) & rel0_ok
            pw_on_p = is_pow & (tok_role[rel0_tok] == 1)
            pw_on_e = is_pow & (tok_role[rel0_tok] == 2)
            pw_pid = raw[:, self._pw_pid].long()
            pw_amt = raw[:, self._pw_amt].float()
            pw_amt_pos = pw_amt.clamp_min(0.0)

            def _pw_eq(pid_val: int) -> Tensor:
                return (pw_pid == pid_val) & (pid_val > 0)

            pw_p_f = pw_on_p.float()
            pw_p_vals = torch.stack(
                [
                    torch.where(_pw_eq(self._id_pw_aim), pw_amt_pos, 0.0),                 # 0: Aim
                    torch.where(_pw_eq(self._id_pw_stretch), pw_amt_pos, 0.0),             # 1: Stretch
                    torch.where(_pw_eq(self._id_pw_serrated), pw_amt_pos, 0.0),            # 2: SerratedArrows
                    torch.where(_pw_eq(self._id_pw_hidden_roots), pw_amt_pos, 0.0),        # 3: HiddenRoots
                    torch.where(_pw_eq(self._id_pw_encore), pw_amt_pos, 0.0),              # 4: Encore plays_rem
                    _pw_eq(self._id_pw_encore).float(),                                    # 5: Encore present
                    torch.where(_pw_eq(self._id_pw_motif), pw_amt_pos, 0.0),               # 6: Motif
                    torch.where(_pw_eq(self._id_pw_archery), pw_amt_pos, 0.0),             # 7: Archery
                    torch.where(_pw_eq(self._id_pw_cho_barbs), pw_amt_pos, 0.0),           # 8: ChoBarbs
                    torch.where(_pw_eq(self._id_pw_tune), pw_amt_pos, 0.0),                # 9: Tune
                    torch.where(_pw_eq(self._id_pw_violent_chord), pw_amt_pos, 0.0),       # 10: ViolentChord
                    torch.where(_pw_eq(self._id_pw_lost_lute), pw_amt_pos, 0.0),           # 11: LostLute
                    torch.where(_pw_eq(self._id_pw_mythic_form), pw_amt_pos, 0.0),         # 12: MythicForm
                    torch.where(_pw_eq(self._id_pw_ennui), pw_amt_pos, 0.0),               # 13: Ennui
                    torch.where(_pw_eq(self._id_pw_retain_hand), pw_amt_pos, 0.0),         # 14: RetainHand
                    _pw_eq(self._id_pw_ringing).float(),                                   # 15: Ringing active
                    torch.where(_pw_eq(self._id_pw_disint), pw_amt_pos, 0.0),              # 16: Disintegration
                    torch.where(_pw_eq(self._id_pw_chains), pw_amt_pos, 0.0),              # 17: ChainsOfBinding
                    torch.where(_pw_eq(self._id_pw_yah), pw_amt_pos, 0.0),                 # 18: YahPower
                    torch.where(_pw_eq(self._id_pw_compost), pw_amt_pos, 0.0),             # 19: CompostPower
                ],
                dim=1,
            ) * pw_p_f.unsqueeze(1)
            pw_p_b = torch.zeros((B + sink_b, 20), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_p, rel0_b, sink_b_rows), pw_p_vals
            )[:B]
            aim_b = pw_p_b[:, 0]
            stretch_b = pw_p_b[:, 1]
            serrated_b = pw_p_b[:, 2]
            encore_amt_b = pw_p_b[:, 4]
            encore_present_b = pw_p_b[:, 5] > 0.5
            encore_rem_is1_b = encore_present_b & (encore_amt_b > 0.5) & (encore_amt_b <= 1.5)
            ringing_active_b = (pw_p_b[:, 15] > 0.5).float()
            disint_amt_b = pw_p_b[:, 16]
            chains_amt_b = pw_p_b[:, 17]
            yah_amt_b = pw_p_b[:, 18]
            compost_amt_b = pw_p_b[:, 19]

            imp_applier_ok = (~rel1_ok) | (tok_role[rel1_tok] == 1)
            is_imp_pw = pw_on_e & _pw_eq(self._id_pw_impaled) & imp_applier_ok
            is_wp_pw = pw_on_e & _pw_eq(self._id_pw_withering) & (pw_amt > 0.0)

            cr_pw_vals = torch.stack(
                [
                    torch.where(_pw_eq(self._id_pw_steam), pw_amt_pos, 0.0),
                    torch.where(_pw_eq(self._id_pw_intangible), pw_amt_pos.clamp_min(1.0), 0.0),
                    torch.where(_pw_eq(self._id_pw_enrage), pw_amt_pos, 0.0),
                    is_imp_pw.float(),
                ],
                dim=1,
            ) * pw_on_e.float().unsqueeze(1)
            cr_pw_tok = torch.zeros((BT + 1 + sink_bt, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_e, rel0_tok, sink_bt_rows), cr_pw_vals
            )[:BT]

            imp_min_hit_tok = torch.full((BT + 1 + sink_bt,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_imp_pw, rel0_tok, sink_bt_rows),
                torch.where(is_imp_pw, pw_amt_pos, 999.0),
                reduce="amin",
                include_self=True,
            )[:BT]
            wp_min_tok = torch.full((BT + 1 + sink_bt,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_wp_pw, rel0_tok, sink_bt_rows),
                torch.where(is_wp_pw, pw_amt, 999.0),
                reduce="amin",
                include_self=True,
            )[:BT]

            # ---- 6. Relics (PenNib, Pocketwatch, Vambrace) & Precision Potion ----
            is_rel_own = (
                (types == int(Ent.RELIC))
                & tok_ok
                & (raw[:, self._r_zone].long() == int(ItemZone.OWNED))
                & (raw[:, self._r_seat].long() == act_seat_of_tok)
                & ((raw[:, self._r_flags].long() & int(RelicFlag.USED_UP)) == 0)
            )
            r_id = raw[:, self._r_rid].long()
            r_cnt = raw[:, self._r_cnt].long()
            r_stat = raw[:, self._r_status].long()
            r_fl = raw[:, self._r_flags].long()

            is_pen_nib_9 = is_rel_own & (r_id == self._id_r_pen_nib) & (self._id_r_pen_nib > 0) & (r_cnt == 9)
            is_pocketwatch = is_rel_own & (r_id == self._id_r_pocketwatch) & (self._id_r_pocketwatch > 0)
            is_vambrace_active = (
                is_rel_own
                & (r_id == self._id_r_vambrace)
                & (self._id_r_vambrace > 0)
                & (
                    ((r_stat == self._id_r_stat_active) & (self._id_r_stat_active > 0))
                    | ((r_fl & int(RelicFlag.TRIGGER_ARMED)) != 0)
                )
            )
            is_pot_prec = (
                (types == int(Ent.POTION))
                & tok_ok
                & (raw[:, self._p_zone].long() == int(ItemZone.OWNED))
                & (raw[:, self._p_seat].long() == act_seat_of_tok)
                & ((raw[:, self._p_flags].long() & int(PotionFlag.USABLE)) != 0)
                & (raw[:, self._p_pid].long() == self._id_p_precision)
                & (self._id_p_precision > 0)
            )
            rp_vals = torch.stack(
                [
                    is_pen_nib_9.float(),
                    is_pocketwatch.float(),
                    is_vambrace_active.float(),
                    is_pot_prec.float(),
                ],
                dim=1,
            )
            rp_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_rel_own | is_pot_prec, b_tok, sink_b_rows), rp_vals
            )[:B]
            pen_nib_9_b = rp_b[:, 0] > 0.5
            has_pocketwatch_b = rp_b[:, 1] > 0.5
            vambrace_active_b = rp_b[:, 2] > 0.5
            has_precision_pot_b = rp_b[:, 3] > 0.5

            # ---- 7. Card VAR values (Damage, Block, HitCount; SHOWN & BASE) ----
            is_var = types == int(Ent.VAR)
            v_is_ench = (raw[:, self._v_flags].long() & int(VarFlag.ENCHANTMENT)) != 0
            v_ok = is_var & rel0_ok & (~v_is_ench) & (raw[:, self._v_tgt] < 0)
            v_vid = raw[:, self._v_vid].long()
            v_shown = raw[:, self._v_shown].float().clamp_min(0.0)
            v_base = raw[:, self._v_base].float().clamp_min(0.0)
            v_is_dmg = v_ok & (
                ((v_vid == self._id_v_dmg) & (self._id_v_dmg > 0))
                | ((v_vid == self._id_v_calc_dmg) & (self._id_v_calc_dmg > 0))
            )
            v_is_blk = v_ok & (
                ((v_vid == self._id_v_blk) & (self._id_v_blk > 0))
                | ((v_vid == self._id_v_calc_blk) & (self._id_v_calc_blk > 0))
            )
            v_is_hits = v_ok & (
                ((v_vid == self._id_v_hits) & (self._id_v_hits > 0))
                | ((v_vid == self._id_v_calc_hits) & (self._id_v_calc_hits > 0))
            )
            v_vals = torch.stack(
                [
                    torch.where(v_is_dmg, v_shown, 0.0),
                    torch.where(v_is_dmg, v_base, 0.0),
                    torch.where(v_is_blk, v_shown, 0.0),
                    torch.where(v_is_blk, v_base, 0.0),
                    torch.where(v_is_hits, v_shown, 0.0),
                ],
                dim=1,
            )
            var_tok = torch.zeros((BT + 1 + sink_bt, 5), device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(v_is_dmg | v_is_blk | v_is_hits, rel0_tok, sink_bt_rows).unsqueeze(1).expand(-1, 5),
                v_vals,
                reduce="amax",
                include_self=True,
            )[:BT]

            # ---- 8. Enemy Creature State & Frame-Level Enemy Aggregates ----
            cr_pw_row = cr_pw_tok[tok_idx_clamped]
            cr_steam_raw = cr_pw_row[:, 0]
            cr_intang = is_enemy_active & (cr_pw_row[:, 1] > 0.5)
            cr_enrage = is_enemy_active & (cr_pw_row[:, 2] > 0.5)
            cr_imp_rows = cr_pw_row[:, 3]

            cr_wp_raw = wp_min_tok[tok_idx_clamped]
            cr_wp_amt = torch.where(is_enemy_active & (cr_wp_raw < 900.0), cr_wp_raw, 0.0)
            cr_wp_is1 = is_enemy_active & (cr_wp_amt > 0.5) & (cr_wp_amt <= 1.5)

            cr_imp_hit = imp_min_hit_tok[tok_idx_clamped]
            cr_is_impaled = is_enemy_active & (cr_imp_hit < 900.0)
            cr_imp_hit1 = cr_is_impaled & (cr_imp_hit <= 1.5)

            cr_int_row = cr_int_tok[tok_idx_clamped]
            cr_has_stun = cr_int_row[:, 0] > 0.5
            cr_has_deathblow = cr_int_row[:, 1] > 0.5
            cr_deathblow_dmg = cr_int_row[:, 2]

            cr_about_to_blow = is_enemy_active & (
                (cr_hp < 0.0)
                | ((cr_hp_disp == self._id_hp_inf_nonum) & (self._id_hp_inf_nonum > 0))
                | ((cr_steam_raw > 0.0) & (cr_has_stun | cr_has_deathblow))
            )
            cr_steam_eff = torch.where(
                is_enemy_active,
                torch.where(cr_about_to_blow & cr_has_deathblow, torch.maximum(cr_steam_raw, cr_deathblow_dmg), cr_steam_raw),
                0.0,
            )

            if self.v2:
                if self._has_foe:
                    is_foe = (types == int(Ent.FOE)) & rel0_ok & (tok_role[rel0_tok] == 2)
                    f_fl = raw[:, self._f_flags].long()
                    f_tk = raw[:, self._f_to_kill].float()
                    f_vals = torch.stack(
                        [
                            is_foe.float(),
                            torch.where(is_foe & (f_tk > 0.0), f_tk, 0.0),
                            (is_foe & ((f_fl & int(FoeFlag.KILL)) != 0)).float(),
                            (is_foe & ((f_fl & (int(FoeFlag.UNHITTABLE) | int(FoeFlag.HP_HIDDEN))) != 0)).float(),
                        ],
                        dim=1,
                    )
                    cr_foe_tok = torch.zeros((BT + 1 + sink_bt, 4), device=dev, dtype=torch.float32).index_add(
                        0, torch.where(is_foe, rel0_tok, sink_bt_rows), f_vals
                    )[:BT]
                    cr_foe_row = cr_foe_tok[tok_idx_clamped]
                    cr_foe_has = cr_foe_row[:, 0] > 0.5
                    cr_foe_tokill = cr_foe_row[:, 1]
                    cr_foe_kill = is_enemy_active & (cr_foe_row[:, 2] > 0.5)
                    cr_foe_unhittable = cr_foe_row[:, 3] > 0.5
                else:
                    cr_foe_has = torch.zeros(M, device=dev, dtype=torch.bool)
                    cr_foe_tokill = torch.zeros(M, device=dev, dtype=torch.float32)
                    cr_foe_kill = torch.zeros(M, device=dev, dtype=torch.bool)
                    cr_foe_unhittable = torch.zeros(M, device=dev, dtype=torch.bool)

                if self._has_pub_foe:
                    is_pfoe = (types == int(Ent.PUB_FOE_PASSIVE)) & rel0_ok & (tok_role[rel0_tok] == 2)
                    pf_stuck_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                        0,
                        torch.where(is_pfoe, rel0_tok, sink_bt_rows),
                        torch.where(is_pfoe, raw[:, self._pf_stuck].float().clamp_min(0.0), 0.0),
                    )[:BT]
                    cr_pf_stuck = pf_stuck_tok[tok_idx_clamped]
                else:
                    cr_pf_stuck = torch.zeros(M, device=dev, dtype=torch.float32)

                cr_has_stuck = cr_is_impaled | (is_enemy_active & (cr_pf_stuck > 0.5))
                cr_eff_hp = torch.where(
                    cr_foe_has & (cr_foe_tokill > 0.0),
                    cr_foe_tokill,
                    cr_hp.clamp_min(0.0) + cr_blk,
                )
                cr_imp_can_die = (
                    cr_has_stuck
                    & (~cr_about_to_blow)
                    & (cr_hp > 0.0)
                    & (~cr_foe_unhittable)
                    & (cr_eff_hp > 0.0)
                )
                cr_imp_foe_kill = cr_imp_can_die & cr_foe_kill
                cr_imp_req_dmg = torch.where(
                    cr_intang,
                    torch.where(cr_eff_hp <= 1.0, 1.0, 1e9),
                    cr_eff_hp,
                )

                e_agg_vals = torch.stack(
                    [
                        is_enemy_active.float(),
                        cr_intang.float(),
                        cr_is_impaled.float(),
                        cr_imp_hit1.float(),
                        cr_wp_is1.float(),
                        cr_enrage.float(),
                        cr_about_to_blow.float(),
                        cr_imp_foe_kill.float(),
                        cr_has_stuck.float(),
                        cr_foe_kill.float(),
                    ],
                    dim=1,
                )
                e_agg_b = torch.zeros((B + sink_b, 10), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_enemy_active, b_tok, sink_b_rows), e_agg_vals
                )[:B]
                n_alive_enemies_b = e_agg_b[:, 0]
                all_enemies_intangible_b = (n_alive_enemies_b > 0.5) & (e_agg_b[:, 1] >= n_alive_enemies_b - 0.5)
                n_impaled_b = e_agg_b[:, 2]
                any_impaled_hit1_b = e_agg_b[:, 3] > 0.5
                aeonglass_wp_is1_b = e_agg_b[:, 4] > 0.5
                any_enemy_enrage_b = e_agg_b[:, 5] > 0.5
                any_about_to_blow_b = e_agg_b[:, 6] > 0.5
                any_impaled_foe_kill_b = e_agg_b[:, 7] > 0.5
                any_has_stuck_b = e_agg_b[:, 8] > 0.5
                any_foe_killable_b = e_agg_b[:, 9] > 0.5

                min_imp_req_dmg_b = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                    0,
                    torch.where(cr_imp_can_die, b_tok, sink_b_rows),
                    torch.where(cr_imp_can_die, cr_imp_req_dmg, 1e9),
                    reduce="amin",
                    include_self=True,
                )[:B]
                min_imp_hit_b = torch.full((B + sink_b,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                    0,
                    torch.where(cr_is_impaled, b_tok, sink_b_rows),
                    torch.where(cr_is_impaled, cr_imp_hit, 999.0),
                    reduce="amin",
                    include_self=True,
                )[:B]
            else:
                e_agg_vals = torch.stack(
                    [
                        is_enemy_active.float(),
                        cr_intang.float(),
                        cr_is_impaled.float(),
                        cr_imp_hit1.float(),
                        cr_wp_is1.float(),
                        cr_enrage.float(),
                        cr_about_to_blow.float(),
                    ],
                    dim=1,
                )
                e_agg_b = torch.zeros((B + sink_b, 7), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_enemy_active, b_tok, sink_b_rows), e_agg_vals
                )[:B]
                n_alive_enemies_b = e_agg_b[:, 0]
                all_enemies_intangible_b = (n_alive_enemies_b > 0.5) & (e_agg_b[:, 1] >= n_alive_enemies_b - 0.5)
                n_impaled_b = e_agg_b[:, 2]
                any_impaled_hit1_b = e_agg_b[:, 3] > 0.5
                aeonglass_wp_is1_b = e_agg_b[:, 4] > 0.5
                any_enemy_enrage_b = e_agg_b[:, 5] > 0.5
                any_about_to_blow_b = e_agg_b[:, 6] > 0.5

            steam_max_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_enemy_active, b_tok, sink_b_rows),
                cr_steam_eff,
                reduce="amax",
                include_self=True,
            )[:B]

            # ---- 9. Cards (Zone.HAND & Combat Zone.CHOICE) + Hand Aggregates ----
            is_card = (types == int(Ent.CARD)) & tok_ok
            c_zone = raw[:, self._c_zone].long()
            c_seat = raw[:, self._c_seat].long()
            c_in_hand = is_card & in_combat_tok & (c_zone == int(Zone.HAND)) & (c_seat == act_seat_of_tok)
            c_in_choice = (
                is_card
                & in_combat_tok
                & (c_zone == int(Zone.CHOICE))
                & ((c_seat == act_seat_of_tok) | (c_seat < 0))
            )
            c_active = c_in_hand | c_in_choice
            c_can_play = c_in_hand & ((raw[:, self._c_hflags].long() & int(HandFlag.CAN_PLAY)) != 0)
            c_id = torch.where(c_active, raw[:, self._c_id].long(), 0).clamp(0, self._n_card_rows - 1)
            c_upg = raw[:, self._c_upg].long() > 0
            c_ecost = raw[:, self._c_ecost].float()
            c_is_x = (raw[:, self._c_cflags].long() & int(CostFlag.COSTS_X)) != 0
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)

            cs = self._card_tbl[c_id]
            c_is_atk = cs[:, _SC_IS_ATTACK] > 0.5
            c_is_skill = cs[:, _SC_IS_SKILL] > 0.5
            c_gains_blk_stat = cs[:, _SC_GAINS_BLOCK] > 0.5
            c_is_basic = cs[:, _SC_IS_BASIC] > 0.5
            c_is_shoot = cs[:, _SC_IS_TRUE_SHOOT] > 0.5
            c_is_wah = cs[:, _SC_IS_WAH] > 0.5
            c_is_cho = cs[:, _SC_IS_CHO] > 0.5
            c_is_ki = cs[:, _SC_IS_KI] > 0.5
            c_is_imp_whiff = cs[:, _SC_IS_IMP_WHIFF] > 0.5
            c_is_dislodge_all = cs[:, _SC_IS_DISLODGE_ALL] > 0.5
            c_is_imp_payoff = cs[:, _SC_IS_IMP_PAYOFF] > 0.5
            c_is_stretch_gen = cs[:, _SC_IS_STRETCH_GEN] > 0.5
            c_is_aim_gen = cs[:, _SC_IS_AIM_GEN] > 0.5
            c_is_mel_scaler_base = cs[:, _SC_IS_MEL_SCALER] > 0.5
            c_is_sadness_gen = cs[:, _SC_IS_SADNESS_GEN] > 0.5
            c_is_sadness_payoff = cs[:, _SC_IS_SADNESS_PAYOFF] > 0.5
            c_is_sadness = cs[:, _SC_IS_SADNESS] > 0.5
            c_is_uncond_draw = cs[:, _SC_IS_UNCOND_DRAW] > 0.5

            c_is_chofirm = (c_id == self._id_c_chofirm) & (self._id_c_chofirm > 0)
            c_is_cholimbs = (c_id == self._id_c_cholimbs) & (self._id_c_cholimbs > 0)
            c_is_choki = (c_id == self._id_c_choki) & (self._id_c_choki > 0)
            c_is_blossom = (c_id == self._id_c_blossom_shot) & (self._id_c_blossom_shot > 0)
            c_is_kirest = (c_id == self._id_c_kirest) & (self._id_c_kirest > 0)
            c_is_wahblast = (c_id == self._id_c_wahblast) & (self._id_c_wahblast > 0)
            c_is_coda = (c_id == self._id_c_coda) & (self._id_c_coda > 0)
            c_is_epic_ret = (c_id == self._id_c_epic_ret) & (self._id_c_epic_ret > 0)
            c_is_heavy_shot = (c_id == self._id_c_heavy_shot) & (self._id_c_heavy_shot > 0)

            c_mel_bits = c_is_wah.long() | (c_is_cho.long() << 1) | (c_is_ki.long() << 2)
            mel_bits_tok = mel_bits_b[b_tok]
            c_adds_new_mel = (c_mel_bits & (~mel_bits_tok & 7)) != 0

            # Card VARs (with catalog fallbacks)
            c_var = var_tok[tok_idx_clamped]
            cat_dmg = torch.where(c_upg, cs[:, _SC_BASE_DMG_U1], cs[:, _SC_BASE_DMG_U0])
            cat_blk = torch.where(c_upg, cs[:, _SC_BASE_BLK_U1], cs[:, _SC_BASE_BLK_U0])
            cat_hits = torch.where(c_upg, cs[:, _SC_BASE_HITS_U1], cs[:, _SC_BASE_HITS_U0]).clamp_min(1.0)
            c_dmg_base = torch.where(c_var[:, 1] > 0.0, c_var[:, 1], cat_dmg)
            c_dmg_shown = torch.where(c_var[:, 0] > 0.0, c_var[:, 0], c_dmg_base)
            c_blk_base = torch.where(c_var[:, 3] > 0.0, c_var[:, 3], cat_blk)
            c_blk_shown = torch.where(c_var[:, 2] > 0.0, c_var[:, 2], c_blk_base)
            c_hits = torch.where(c_var[:, 4] > 0.0, c_var[:, 4], cat_hits).clamp_min(1.0)
            c_gains_blk = c_gains_blk_stat | (c_blk_shown > 0.0) | (c_blk_base > 0.0)

            arr_avail_tok = arr_avail_b[b_tok]
            arr_ge1_tok = arr_avail_tok >= 0.5
            arr_eq0_tok = ~arr_ge1_tok
            arr_eq1_tok = (arr_avail_tok >= 0.5) & (arr_avail_tok <= 1.5)
            seat_en_tok = seat_en_b[b_tok]
            aim_tok = aim_b[b_tok]
            stretch_tok = stretch_b[b_tok]
            serrated_tok = serrated_b[b_tok]
            n_impaled_tok = n_impaled_b[b_tok]

            c_chofirm_2x = c_is_chofirm & arr_ge1_tok
            c_is_2x_blk = c_chofirm_2x | c_is_cholimbs
            c_dead_shoot_0arr = c_is_shoot & c_can_play & arr_eq0_tok
            c_is_0e_draw_play = c_can_play & c_is_uncond_draw & (c_ecost == 0.0) & (~c_is_x)
            c_aim_mult = torch.where(c_is_heavy_shot, 3.0, 1.0)
            c_dmg_plus_aim = torch.where(
                c_is_shoot,
                torch.where(c_dmg_shown > c_dmg_base + 0.5, c_dmg_shown, c_dmg_base + aim_tok * c_aim_mult),
                c_dmg_shown,
            )
            c_eff_dmg = torch.where(c_is_atk, c_dmg_plus_aim * c_hits, 0.0)

            # Fuse all 20 hand/choice aggregates into ONE (B + sink_b, 20) scatter + 1 max-atk scatter
            h_vals = torch.stack(
                [
                    (c_can_play & c_is_chofirm).float(),                                          # 0
                    (c_can_play & (c_is_wah | c_is_ki)).float(),                                  # 1
                    (c_can_play & (c_is_wah | c_is_cho)).float(),                                 # 2
                    (c_can_play & (c_is_cho | c_is_ki)).float(),                                  # 3
                    (c_can_play & c_is_2x_blk).float(),                                           # 4
                    (c_can_play & c_is_choki).float(),                                            # 5
                    (c_can_play & (c_is_stretch_gen | (c_is_blossom & arr_ge1_tok))).float(),     # 6
                    (c_can_play & c_is_aim_gen & ((~c_is_x) | (seat_en_tok > 0.5))).float(),      # 7
                    (c_can_play & c_is_shoot & arr_ge1_tok).float(),                              # 8
                    (c_can_play & c_is_imp_payoff).float(),                                       # 9
                    (c_can_play & c_is_dislodge_all).float(),                                     # 10
                    (c_can_play & c_is_atk & (~(c_is_shoot & arr_eq0_tok))).float(),              # 11
                    (c_can_play & c_adds_new_mel).float(),                                        # 12
                    (c_can_play & c_is_sadness_payoff).float(),                                   # 13
                    c_is_0e_draw_play.float(),                                                    # 14
                    (c_can_play & c_is_epic_ret).float(),                                         # 15
                    torch.where(c_in_hand & c_is_sadness, c_cnt, 0.0),                            # 16
                    torch.where(c_in_hand, c_cnt, 0.0),                                           # 17
                    c_dead_shoot_0arr.float(),                                                    # 18
                    (c_active & c_is_shoot).float(),                                              # 19
                ],
                dim=1,
            )
            h_b = torch.zeros((B + sink_b, 20), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_active, b_tok, sink_b_rows), h_vals
            )[:B]
            hand_has_chofirm_b = h_b[:, 0] > 0.5
            hand_has_wah_ki_b = h_b[:, 1] > 0.5
            hand_has_wah_cho_b = h_b[:, 2] > 0.5
            hand_has_cho_ki_b = h_b[:, 3] > 0.5
            hand_has_2x_blk_b = h_b[:, 4] > 0.5
            hand_has_choki_b = h_b[:, 5] > 0.5
            hand_has_stretch_gen_b = h_b[:, 6] > 0.5
            hand_has_aim_gen_b = h_b[:, 7] > 0.5
            hand_has_live_shoot_b = h_b[:, 8] > 0.5
            hand_has_imp_payoff_b = h_b[:, 9] > 0.5
            hand_has_dislodge_b = h_b[:, 10] > 0.5
            hand_has_live_atk_b = h_b[:, 11] > 0.5
            hand_has_new_mel_b = h_b[:, 12] > 0.5
            hand_has_sadness_payoff_b = h_b[:, 13] > 0.5
            hand_has_0e_draw_b = h_b[:, 14] > 0.5
            hand_has_epic_ret_b = h_b[:, 15] > 0.5
            n_sadness_hand_b = h_b[:, 16]
            n_hand_cards_b = h_b[:, 17]
            any_dead_shoot_hand_b = h_b[:, 18] > 0.5
            any_shoot_seen_b = h_b[:, 19] > 0.5

            if self.v2:
                c_live_atk = c_can_play & c_is_atk & (~(c_is_shoot & arr_eq0_tok))
                c_play_epic = c_can_play & c_is_epic_ret
                atk_max_vals = torch.stack(
                    [
                        torch.where(c_can_play & c_is_atk, c_eff_dmg, 0.0),
                        torch.where(c_live_atk, c_hits, 0.0),
                        torch.where(c_live_atk, c_eff_dmg, 0.0),
                        torch.where(c_play_epic, c_eff_dmg, 0.0),
                    ],
                    dim=1,
                )
                atk_max_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).scatter_reduce(
                    0,
                    torch.where(c_can_play & c_is_atk, b_tok, sink_b_rows).unsqueeze(1).expand(-1, 4),
                    atk_max_vals,
                    reduce="amax",
                    include_self=True,
                )[:B]
                max_hand_atk_dmg_b = atk_max_b[:, 0]
                max_live_atk_hits_b = atk_max_b[:, 1]
                max_live_atk_dmg_b = atk_max_b[:, 2]
                epic_max_dmg_b = atk_max_b[:, 3]

                has_arrow_sys_b = (seat_arr_slots_b > 0.5) | (arr_total_tok_b > 0.5) | any_shoot_seen_b
                can_dislodge_now_b = ((n_impaled_b > 0.5) | any_has_stuck_b) & (
                    hand_has_dislodge_b
                    | (any_impaled_hit1_b & hand_has_live_atk_b)
                    | (hand_has_live_atk_b & (max_live_atk_hits_b >= min_imp_hit_b.clamp_min(1.0)))
                    | any_impaled_foe_kill_b
                    | (hand_has_live_atk_b & (max_live_atk_dmg_b > 0.0) & (max_live_atk_dmg_b >= min_imp_req_dmg_b))
                )
            else:
                max_hand_atk_dmg_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                    0,
                    torch.where(c_can_play & c_is_atk, b_tok, sink_b_rows),
                    torch.where(c_can_play & c_is_atk, c_eff_dmg, 0.0),
                    reduce="amax",
                    include_self=True,
                )[:B]

                has_arrow_sys_b = (seat_arr_slots_b > 0.5) | (arr_total_tok_b > 0.5) | any_shoot_seen_b
                can_dislodge_now_b = (n_impaled_b > 0.5) & (
                    hand_has_dislodge_b | (any_impaled_hit1_b & hand_has_live_atk_b)
                )

            # ---- 10. Branch 1: Zone.HAND (28 dims) -> (BT, 28) & (BT,) ----
            c_dead_imp_whiff = c_is_imp_whiff & c_can_play & (n_impaled_tok < 0.5)
            c_free_live_shoot = c_is_shoot & c_can_play & (c_ecost == 0.0) & (~c_is_x) & arr_ge1_tok
            c_shoot_breaks_chofirm = c_is_shoot & arr_eq1_tok & hand_has_chofirm_b[b_tok]
            c_cholimbs_wait = (
                c_is_cholimbs
                & (c_ecost > 0.0)
                & (~(played_wah_b[b_tok] | played_ki_b[b_tok]))
                & hand_has_wah_ki_b[b_tok]
            )
            c_2x_stretch_payoff = c_is_2x_blk & (stretch_tok > 0.0)
            c_choki_stretch_free = c_is_choki & (stretch_tok > 0.0)
            c_is_1x_blk = c_gains_blk & (~c_is_2x_blk) & (~c_is_choki)
            c_blk_wastes_stretch = (
                c_is_1x_blk & (stretch_tok > 0.0) & (hand_has_2x_blk_b[b_tok] | hand_has_choki_b[b_tok])
            )
            c_blk_stretch_sym = (
                c_gains_blk.float() * _symlog(stretch_tok) * torch.where(c_is_2x_blk, 2.0, 1.0)
            )
            c_blk_before_stretch_gen = c_gains_blk & hand_has_stretch_gen_b[b_tok]
            c_shoot_before_aim_gen = (
                c_is_shoot & arr_ge1_tok & (hand_has_aim_gen_b[b_tok] | has_precision_pot_b[b_tok])
            )
            c_melee_before_serrated = (
                c_is_atk & (~c_is_shoot) & (serrated_tok > 0.0) & (n_impaled_tok < 0.5) & hand_has_live_shoot_b[b_tok]
            )
            c_imp_payoff_wait_shoot = c_is_imp_payoff & (n_impaled_tok < 0.5) & hand_has_live_shoot_b[b_tok]
            c_dislodge_breaks_imp = (
                c_is_dislodge_all
                & (n_impaled_tok >= 0.5)
                & (n_impaled_tok <= 1.5)
                & hand_has_imp_payoff_b[b_tok]
            )
            c_is_mel_scaler = c_is_mel_scaler_base | (c_is_coda & (c_ecost > 0.0))
            c_mel_scaler_wait = c_is_mel_scaler & hand_has_new_mel_b[b_tok]
            c_cho_cond_wait = (
                (c_is_kirest & (~(played_wah_b[b_tok] | played_cho_b[b_tok])) & hand_has_wah_cho_b[b_tok])
                | (c_is_wahblast & (~(played_cho_b[b_tok] | played_ki_b[b_tok])) & hand_has_cho_ki_b[b_tok])
            )
            c_sadness_clog = (
                c_is_sadness_gen.float()
                * ((n_sadness_hand_b[b_tok] + 2.0) * 0.1).clamp(0.0, 1.0)
                * (1.0 - hand_has_sadness_payoff_b[b_tok].float())
            )
            c_basic_behind_0e = c_is_basic & hand_has_0e_draw_b[b_tok]
            c_wp1_harmful = aeonglass_wp_is1_b[b_tok] & (
                c_dead_shoot_0arr | c_dead_imp_whiff | (c_is_skill & full_blocked_b[b_tok])
            )
            pen_nib_9_tok = pen_nib_9_b[b_tok]
            c_pennib_val = (
                (pen_nib_9_tok & c_is_atk & c_can_play).float()
                * (_symlog(c_eff_dmg) - _symlog(max_hand_atk_dmg_b[b_tok]))
            )
            c_pennib_intang = pen_nib_9_tok & c_is_atk & all_enemies_intangible_b[b_tok]
            c_vambrace_2x = (
                (vambrace_active_b[b_tok] & c_gains_blk).float() * torch.where(c_is_2x_blk, 2.0, 1.0)
            )
            c_encore_lock = encore_rem_is1_b[b_tok] & c_can_play
            if self.v2:
                c_epic_hit1 = c_is_epic_ret & (
                    any_impaled_hit1_b[b_tok]
                    | any_impaled_foe_kill_b[b_tok]
                    | ((c_eff_dmg > 0.0) & (c_eff_dmg >= min_imp_req_dmg_b[b_tok]))
                )
            else:
                c_epic_hit1 = c_is_epic_ret & any_impaled_hit1_b[b_tok]
            c_enrage_low_skill = (
                c_is_skill & any_enemy_enrage_b[b_tok] & (c_ecost > 0.0) & (inc_dmg_b[b_tok] <= 0.5)
            )
            c_pwatch_4th = has_pocketwatch_b[b_tok] & (cards_played_b[b_tok] == 3)

            hand_m = torch.stack(
                [
                    c_dead_shoot_0arr.float(),      # 0
                    c_dead_imp_whiff.float(),       # 1
                    c_free_live_shoot.float(),      # 2
                    c_shoot_breaks_chofirm.float(), # 3
                    c_chofirm_2x.float(),           # 4
                    c_cholimbs_wait.float(),        # 5
                    c_2x_stretch_payoff.float(),    # 6
                    c_choki_stretch_free.float(),   # 7
                    c_blk_wastes_stretch.float(),   # 8
                    c_blk_stretch_sym,              # 9
                    c_blk_before_stretch_gen.float(), # 10
                    c_shoot_before_aim_gen.float(), # 11
                    c_melee_before_serrated.float(),# 12
                    c_imp_payoff_wait_shoot.float(),# 13
                    c_dislodge_breaks_imp.float(),  # 14
                    c_mel_scaler_wait.float(),      # 15
                    c_cho_cond_wait.float(),        # 16
                    c_sadness_clog,                 # 17
                    c_is_0e_draw_play.float(),      # 18
                    c_basic_behind_0e.float(),      # 19
                    c_wp1_harmful.float(),          # 20
                    c_pennib_val,                   # 21
                    c_pennib_intang.float(),        # 22
                    c_vambrace_2x,                  # 23
                    c_encore_lock.float(),          # 24
                    c_epic_hit1.float(),            # 25
                    c_enrage_low_skill.float(),     # 26
                    c_pwatch_4th.float(),           # 27
                ],
                dim=1,
            ) * c_in_hand.float().unsqueeze(1)
            hand_act_m = (c_in_hand & (hand_m.abs().sum(dim=1) > 0.0)).float()

            # ---- 11. Branch 2: Combat Zone.CHOICE (14 dims) -> (BT, 14) & (BT,) ----
            can_disl_tok = can_dislodge_now_b[b_tok]
            ch_arr_ready = arr_ge1_tok | can_disl_tok
            ch_live_shoot = c_is_shoot & ch_arr_ready
            ch_dead_shoot = c_is_shoot & (~ch_arr_ready)
            if self.v2:
                ch_epic_ready = (
                    any_impaled_hit1_b[b_tok]
                    | any_impaled_foe_kill_b[b_tok]
                    | ((c_eff_dmg > 0.0) & (c_eff_dmg >= min_imp_req_dmg_b[b_tok]))
                )
                ch_dislodge = (c_is_dislodge_all | (c_is_epic_ret & ch_epic_ready)) & (
                    (n_impaled_tok > 0.5) | any_has_stuck_b[b_tok]
                )
            else:
                ch_dislodge = (c_is_dislodge_all | (c_is_epic_ret & any_impaled_hit1_b[b_tok])) & (n_impaled_tok > 0.5)
            ch_blk_single = torch.where(c_blk_shown > c_blk_base + 0.5, c_blk_shown, c_blk_base + stretch_tok)
            ch_blk_mult = torch.where((c_is_chofirm & ch_arr_ready) | c_is_cholimbs, 2.0, 1.0)
            ch_eff_blk = torch.where(c_gains_blk, ch_blk_single * ch_blk_mult, 0.0)
            cur_blk_tok = eff_cur_blk_b[b_tok]
            inc_tok = inc_dmg_b[b_tok]
            ch_blocks_lethal = c_gains_blk & (inc_tok > cur_blk_tok) & (cur_blk_tok + ch_eff_blk >= inc_tok)
            ch_affordable = (c_ecost >= 0.0) & (c_ecost <= seat_en_tok)
            ch_choki_keeper = c_is_choki & (stretch_tok > 0.0)
            ch_aim_payoff = c_is_shoot & (aim_tok > 0.0)
            ch_imp_payoff = c_is_imp_payoff & (n_impaled_tok > 0.5)
            ch_0e_draw = c_is_uncond_draw & (c_ecost == 0.0) & (~c_is_x)

            choice_m = torch.stack(
                [
                    ch_live_shoot.float(),          # 0
                    ch_dead_shoot.float(),          # 1
                    ch_dislodge.float(),            # 2
                    c_is_sadness.float(),           # 3
                    _symlog(ch_eff_blk),            # 4
                    ch_blocks_lethal.float(),       # 5
                    ch_affordable.float(),          # 6
                    ch_choki_keeper.float(),        # 7
                    c_adds_new_mel.float(),         # 8
                    ch_aim_payoff.float(),          # 9
                    ch_imp_payoff.float(),          # 10
                    ch_0e_draw.float(),             # 11
                    _symlog(c_eff_dmg),             # 12
                    c_is_basic.float(),             # 13
                ],
                dim=1,
            ) * c_in_choice.float().unsqueeze(1)
            choice_act_m = (c_in_choice & (choice_m.abs().sum(dim=1) > 0.0)).float()

            # ---- 12. Branch 3: Enemy Ent.CREATURE (10 dims) -> (BT, 10) & (BT,) ----
            cr_steam_lethal = is_enemy_active & (cr_steam_eff > 0.0) & (
                cr_steam_eff >= seat_hp_b[b_tok] + eff_cur_blk_b[b_tok]
            )
            if self.v2:
                cr_imp_arrows_fallback = torch.where(
                    n_impaled_tok <= 1.5,
                    torch.maximum(cr_imp_rows, arr_away_tok_b[b_tok]),
                    cr_imp_rows,
                )
                cr_imp_arrows = torch.where(
                    cr_has_stuck,
                    torch.where(cr_pf_stuck > 0.5, cr_pf_stuck, cr_imp_arrows_fallback),
                    0.0,
                )
                cr_epic_kill = cr_imp_can_die & (
                    cr_foe_kill
                    | ((epic_max_dmg_b[b_tok] > 0.0) & (epic_max_dmg_b[b_tok] >= cr_imp_req_dmg))
                )
                cr_epic_target = (cr_imp_hit1 | cr_epic_kill) & hand_has_epic_ret_b[b_tok]
            else:
                cr_imp_arrows = torch.where(
                    cr_is_impaled,
                    torch.where(
                        n_impaled_tok <= 1.5,
                        torch.maximum(cr_imp_rows, arr_away_tok_b[b_tok]),
                        cr_imp_rows,
                    ),
                    0.0,
                )
                cr_epic_target = cr_imp_hit1 & hand_has_epic_ret_b[b_tok]
            cr_m = torch.stack(
                [
                    cr_about_to_blow.float(),                                   # 0
                    _symlog(cr_steam_eff),                                      # 1
                    cr_steam_lethal.float(),                                    # 2
                    cr_intang.float(),                                          # 3
                    cr_wp_is1.float(),                                          # 4
                    _symlog(cr_wp_amt),                                         # 5
                    cr_enrage.float(),                                          # 6
                    cr_imp_arrows * 0.5,                                        # 7
                    cr_epic_target.float(),                                     # 8
                    (cr_is_impaled & (serrated_tok > 0.0)).float(),             # 9
                ],
                dim=1,
            ) * is_enemy_active.float().unsqueeze(1)
            cr_act_m = (is_enemy_active & (cr_m.abs().sum(dim=1) > 0.0)).float()

            # ---- 13. Branch 4: Ent.GLOBAL (28 dims, strictly 0 out of combat) -> (BT, 28) & (BT,) ----
            glob_b = torch.stack(
                [
                    _symlog(pw_p_b[:, 3]),                                      # 0: HIDDEN_ROOTS
                    _symlog(encore_amt_b),                                      # 1: ENCORE (plays_remaining)
                    _symlog(pw_p_b[:, 6]),                                      # 2: MOTIF
                    _symlog(pw_p_b[:, 7]),                                      # 3: ARCHERY
                    _symlog(pw_p_b[:, 8]),                                      # 4: CHO_BARBS
                    _symlog(pw_p_b[:, 9]),                                      # 5: TUNE
                    _symlog(pw_p_b[:, 10]),                                     # 6: VIOLENT_CHORD
                    _symlog(pw_p_b[:, 11]),                                     # 7: LOST_LUTE
                    _symlog(pw_p_b[:, 12]),                                     # 8: MYTHIC_FORM
                    _symlog(pw_p_b[:, 13]),                                     # 9: ENNUI
                    _symlog(pw_p_b[:, 14]),                                     # 10: RETAIN_HAND
                    played_wah_b.float(),                                       # 11: played_wah
                    played_cho_b.float(),                                       # 12: played_cho
                    played_ki_b.float(),                                        # 13: played_ki
                    (has_arrow_sys_b & (arr_avail_b < 0.5)).float(),            # 14: arr_avail == 0
                    can_dislodge_now_b.float(),                                 # 15: can_dislodge_now
                    (n_sadness_hand_b * 0.1).clamp(0.0, 1.0),                   # 16: sadness_hand_frac
                    (n_hand_cards_b * 0.1).clamp(0.0, 1.0),                     # 17: hand_size_frac
                    has_precision_pot_b.float(),                                # 18: has_precision_potion
                    hand_has_2x_blk_b.float(),                                  # 19: has_2x_stretch_sink_hand
                    any_dead_shoot_hand_b.float(),                              # 20: any_dead_shoot_in_hand
                    aeonglass_wp_is1_b.float(),                                 # 21: aeonglass_wp_is_1
                    _symlog(steam_max_b),                                       # 22: symlog(steam_eruption_max)
                    any_about_to_blow_b.float(),                                # 23: waterfall_about_to_blow
                    ringing_active_b,                                           # 24: ringing_active
                    _symlog(disint_amt_b),                                      # 25: symlog(disintegration_amt)
                    _symlog(chains_amt_b),                                      # 26: symlog(chains_of_binding_amt)
                    pen_nib_9_b.float(),                                        # 27: pen_nib_ctr == 9
                ],
                dim=1,
            ) * in_combat_f.unsqueeze(1)

            is_glob_c = is_glob & in_combat_tok
            glob_m = glob_b[b_tok] * is_glob_c.float().unsqueeze(1)
            glob_act_m = (is_glob_c & (glob_m.abs().sum(dim=1) > 0.0)).float()

            # ---- 14. Scatter all 4 branches cleanly onto (BT, F) & (BT,) ----
            if self.v2:
                # [CALC6R5_FOOL_CONTROL_V2] 8 V2 Hand channels + 6 V2 Global channels
                c_in_discard = is_card & in_combat_tok & (c_zone == int(Zone.DISCARD)) & (c_seat == act_seat_of_tok)
                c_raw_id = raw[:, self._c_id].long().clamp(0, self._n_card_rows - 1)
                c_is_whistling_disc = (
                    c_in_discard & (c_raw_id == self._id_c_whistling_arrows) & (self._id_c_whistling_arrows > 0)
                )
                whistling_disc_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(c_is_whistling_disc, b_tok, sink_b_rows), torch.where(c_is_whistling_disc, c_cnt, 0.0)
                )[:B]
                whistling_disc_tok = whistling_disc_b[b_tok]

                c_is_bow_smack = (c_id == self._id_c_bow_smack) & (self._id_c_bow_smack > 0)
                c_is_joy = (c_id == self._id_c_joy) & (self._id_c_joy > 0)
                c_is_encore = (c_id == self._id_c_encore) & (self._id_c_encore > 0)
                yah_armed_tok = yah_armed_b[b_tok]
                yah_amt_tok = yah_amt_b[b_tok]
                compost_amt_tok = compost_amt_b[b_tok]
                any_foe_kill_tok = any_foe_killable_b[b_tok]

                v2_bow_smack = c_can_play & c_is_bow_smack & (n_impaled_tok > 0.5)
                v2_epic_ready = c_can_play & c_is_epic_ret & c_epic_hit1
                v2_epic_arrows_est = torch.where(
                    any_impaled_foe_kill_b[b_tok],
                    arr_away_tok_b[b_tok].clamp_min(1.0),
                    torch.ones_like(arr_away_tok_b[b_tok]),
                )
                v2_epic_gain = torch.where(v2_epic_ready, v2_epic_arrows_est * torch.where(c_upg, 4.0, 3.0), 0.0)
                v2_joy_play = c_can_play & c_is_joy
                v2_joy_gain = torch.where(v2_joy_play, torch.where(c_upg, 2.0, 1.0), 0.0)
                v2_encore_play = c_can_play & c_is_encore
                v2_encore_gain = torch.where(v2_encore_play, 1.0, 0.0)
                v2_dislodge_yah = (
                    c_can_play
                    & (c_is_dislodge_all | v2_epic_ready)
                    & ((n_impaled_tok > 0.5) | any_has_stuck_b[b_tok])
                    & yah_armed_tok
                )
                v2_compost_kill = c_can_play & c_is_atk & (~(c_is_shoot & arr_eq0_tok)) & (compost_amt_tok > 0.0) & any_foe_kill_tok
                v2_shoot_whistling = c_can_play & c_is_shoot & arr_ge1_tok & (whistling_disc_tok > 0.5)
                v2_expected_refund = (
                    v2_bow_smack.float()
                    + v2_epic_gain
                    + v2_joy_gain
                    + v2_encore_gain
                    + torch.where(v2_dislodge_yah, yah_amt_tok.clamp_min(1.0), 0.0)
                    + torch.where(v2_compost_kill, compost_amt_tok, 0.0)
                )
                v2_net_cost = torch.where(
                    c_can_play & (~c_is_x),
                    ((c_ecost.clamp_min(0.0) - v2_expected_refund) / 3.0).clamp(-2.0, 2.0),
                    0.0,
                )
                hand_v2_m = torch.stack(
                    [
                        v2_bow_smack.float(),       # 0
                        _symlog(v2_epic_gain),      # 1
                        v2_joy_play.float(),        # 2
                        v2_encore_play.float(),     # 3
                        v2_dislodge_yah.float(),    # 4
                        v2_compost_kill.float(),    # 5
                        v2_shoot_whistling.float(), # 6
                        v2_net_cost,                # 7
                    ],
                    dim=1,
                ) * c_in_hand.float().unsqueeze(1)
                hand_refund_tot_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(c_in_hand, b_tok, sink_b_rows), v2_expected_refund
                )[:B]
                hand_full_m = torch.cat([hand_m, hand_v2_m], dim=1)
                hand_feats = torch.zeros(
                    (BT + 1 + sink_bt, FOOL_CONTROL_V1_HAND_DIM + FOOL_CONTROL_V2_HAND_DIM), device=dev, dtype=torch.float32
                ).index_add(
                    0, torch.where(c_in_hand, tok_dst, sink_bt_rows), hand_full_m
                )[:BT].to(dtype)
            else:
                hand_feats = torch.zeros((BT + 1 + sink_bt, FOOL_CONTROL_V1_HAND_DIM), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(c_in_hand, tok_dst, sink_bt_rows), hand_m
                )[:BT].to(dtype)
            hand_mask = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_in_hand, tok_dst, sink_bt_rows), hand_act_m
            )[:BT].to(dtype)

            choice_feats = torch.zeros((BT + 1 + sink_bt, FOOL_CONTROL_V1_CHOICE_DIM), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_in_choice, tok_dst, sink_bt_rows), choice_m
            )[:BT].to(dtype)
            choice_mask = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_in_choice, tok_dst, sink_bt_rows), choice_act_m
            )[:BT].to(dtype)

            cr_feats = torch.zeros((BT + 1 + sink_bt, FOOL_CONTROL_V1_CR_DIM), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_enemy_active, tok_dst, sink_bt_rows), cr_m
            )[:BT].to(dtype)
            cr_mask = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_enemy_active, tok_dst, sink_bt_rows), cr_act_m
            )[:BT].to(dtype)

            if self.v2:
                glob_v2_b = torch.stack(
                    [
                        yah_armed_b.float(),                                     # 0: TurnFlag.YAH_POWER_ARMED
                        _symlog(yah_amt_b),                                      # 1: symlog(YahPower)
                        ((compost_amt_b > 0.0) & any_foe_killable_b).float(),    # 2: Compost + killable foe
                        (whistling_disc_b * 0.25).clamp(0.0, 1.0),               # 3: WhistlingArrows in Discard
                        _symlog(hand_refund_tot_b),                              # 4: Total hand energy refund
                        (yah_armed_b & can_dislodge_now_b).float(),              # 5: YahArmed & dislodge ready
                    ],
                    dim=1,
                ) * in_combat_f.unsqueeze(1)
                glob_v2_m = glob_v2_b[b_tok] * is_glob_c.float().unsqueeze(1)
                glob_full_m = torch.cat([glob_m, glob_v2_m], dim=1)
                glob_feats = torch.zeros(
                    (BT + 1 + sink_bt, FOOL_CONTROL_V1_GLOB_DIM + FOOL_CONTROL_V2_GLOB_DIM), device=dev, dtype=torch.float32
                ).index_add(
                    0, torch.where(is_glob_c, tok_dst, sink_bt_rows), glob_full_m
                )[:BT].to(dtype)
            else:
                glob_feats = torch.zeros((BT + 1 + sink_bt, FOOL_CONTROL_V1_GLOB_DIM), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_glob_c, tok_dst, sink_bt_rows), glob_m
                )[:BT].to(dtype)
            glob_mask = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob_c, tok_dst, sink_bt_rows), glob_act_m
            )[:BT].to(dtype)

        return hand_feats, hand_mask, choice_feats, choice_mask, cr_feats, cr_mask, glob_feats, glob_mask

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Apply zero-init Fool Control v1 pre-transformer deltas to ``P_tok`` (``(BT, d)``) and return
        ``(P_tok_updated, glob_post_tok (BT, d))`` for post-transformer ``Ent.GLOBAL`` residual addition."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            hand_f, hand_m, choice_f, choice_m, cr_f, cr_m, glob_f, glob_m = pre_feats
        else:
            hand_f, hand_m, choice_f, choice_m, cr_f, cr_m, glob_f, glob_m = self.extract_features(
                types, raw, rel, dest, B, T, dtype
            )

        out_dt = P_tok.dtype
        if self.v2:
            assert self.hand_v2_out is not None and self.glob_v2_in_out is not None and self.glob_v2_post_out is not None
            hand_v1 = hand_f[:, :FOOL_CONTROL_V1_HAND_DIM]
            hand_v2 = hand_f[:, FOOL_CONTROL_V1_HAND_DIM:]
            glob_v1 = glob_f[:, :FOOL_CONTROL_V1_GLOB_DIM]
            glob_v2 = glob_f[:, FOOL_CONTROL_V1_GLOB_DIM:]

            h_hand = F.gelu(self.hand_in(self.hand_ln(hand_v1)), approximate="tanh")
            d_hand = self.hand_out(h_hand).to(out_dt) * hand_m.to(out_dt).unsqueeze(-1)
            d_hand_v2 = self.hand_v2_out(hand_v2).to(out_dt)

            h_choice = F.gelu(self.choice_in(self.choice_ln(choice_f)), approximate="tanh")
            d_choice = self.choice_out(h_choice).to(out_dt) * choice_m.to(out_dt).unsqueeze(-1)

            h_cr = F.gelu(self.cr_in(self.cr_ln(cr_f)), approximate="tanh")
            d_cr = self.cr_out(h_cr).to(out_dt) * cr_m.to(out_dt).unsqueeze(-1)

            h_glob = F.gelu(self.glob_in(self.glob_ln(glob_v1)), approximate="tanh")
            gm_dt = glob_m.to(out_dt).unsqueeze(-1)
            d_glob_in = self.glob_in_out(h_glob).to(out_dt) * gm_dt
            d_glob_post = self.glob_post_out(h_glob).to(out_dt) * gm_dt
            d_glob_v2_in = self.glob_v2_in_out(glob_v2).to(out_dt)
            d_glob_v2_post = self.glob_v2_post_out(glob_v2).to(out_dt)

            return P_tok + d_hand + d_hand_v2 + d_choice + d_cr + d_glob_in + d_glob_v2_in, d_glob_post + d_glob_v2_post

        h_hand = F.gelu(self.hand_in(self.hand_ln(hand_f)), approximate="tanh")
        d_hand = self.hand_out(h_hand).to(out_dt) * hand_m.to(out_dt).unsqueeze(-1)

        h_choice = F.gelu(self.choice_in(self.choice_ln(choice_f)), approximate="tanh")
        d_choice = self.choice_out(h_choice).to(out_dt) * choice_m.to(out_dt).unsqueeze(-1)

        h_cr = F.gelu(self.cr_in(self.cr_ln(cr_f)), approximate="tanh")
        d_cr = self.cr_out(h_cr).to(out_dt) * cr_m.to(out_dt).unsqueeze(-1)

        h_glob = F.gelu(self.glob_in(self.glob_ln(glob_f)), approximate="tanh")
        gm_dt = glob_m.to(out_dt).unsqueeze(-1)
        d_glob_in = self.glob_in_out(h_glob).to(out_dt) * gm_dt
        d_glob_post = self.glob_post_out(h_glob).to(out_dt) * gm_dt

        return P_tok + d_hand + d_choice + d_cr + d_glob_in, d_glob_post
