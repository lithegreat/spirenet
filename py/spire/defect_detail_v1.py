"""Zero-initialized Defect Detail v1 pure-Python tactical module (``model.defect_detail_v1``).

Encodes verified STS2 ``v0.114.0`` C#-proven Defect & combat tactical signals onto three compact
zero-initialized 2-layer MLPs (``LayerNorm(no-affine) -> Linear(F, H) -> GELU(tanh) ->
zero-init Linear(H, d_model, bias=False)``), added directly to ``P_tok`` on:

1. **Branch 1 (``Zone.HAND`` ``Ent.CARD``, 32 -> 64 -> d_model)**:
   - Dead ``orb_cap == 0`` / ``n_orbs == 0`` orb-card guard (``BulkUp.cs:37``) & ``BulkUp``
     rightmost/newest orb drop warning (``OrbQueue.cs:41-47``).
   - Fixed doubler & counter-relic per-card guards: ``EchoForm`` 1-cost basic fix,
     ``ThrowingAxe`` (``RelicStatus.Active``), ``PenNib`` (``ctr == 9``) 0-hit & damage rank,
     ``Vambrace`` (``Active``) weak block & block rank, 0-hit ``HelixDrill``, ``Pocketwatch``
     4th-card break (raw & low-impact/dead), ``ArtOfWar`` solo weak attack break.
   - Exact EOT passive damage (``sum(Lightning) + sum(Glass) + (Hailstorm if n_frost >= 1 else 0)``),
     exact EOT short-of-kill gap, exact per-card kill & ``Adaptable`` (``TestSubject``) phase-kill
     cancels-attack, evoke lethal available on another card, lethal-incoming 0-block suicide &
     saver lockout guard, ``WaterfallGiant`` ``SteamEruption`` next-turn ``DeathBlow`` warning.
   - Sequencing & Boss mechanics: ``CompileDriver`` before immediate new-orb channeler, big attack
     before ``BeamCell``, basic before priority draw, ``Compact`` / ``FlakCannon`` Wither/Status
     purge value, ``Aeonglass`` ``WP == 1`` anti-spam & ``3*(1+(r-1)//3)`` Wither cost,
     ``TestSubject`` ``Enrage`` Skill penalty, ``LagavulinMatriarch`` wake-up guard, and
     ``ChainsOfBinding`` per-card ``Bound`` relative ranking.

2. **Branch 2 (``Ent.POTION``, 12 -> 64 -> d_model)**:
   - Debuff potions (``POWDERED_DEMISE`` / ``WEAK_POTION`` / ``VULNERABLE_POTION`` /
     ``SHACKLING_POTION`` / ``POTION_OF_BINDING`` / ``BEETLE_JUICE`` / ``POISON_POTION`` /
     ``POTION_OF_DOOM``) blocked by enemy ``ArtifactPower``.
   - ``SHACKLING_POTION`` multi-hit save (``enemy_max_hits >= 3``), upper-bound damage prevented,
     and lethal-save beacon; general defensive potion lethal-save beacon.
   - Boss-scaling potions (``POTION_OF_CAPACITY``, ``FOCUS_POTION``, ``DUPLICATOR``, etc.,
     explicitly excluding permanent ``FRUIT_JUICE``) wasted in safe non-boss hallways vs Boss fights.
   - ``FOUL_POTION`` dead-hoard flag (Act 3 ``floor >= 45`` or no shop ahead) & combat self-dmg warn.
   - S-tier potion value & Act 3 Boss 1 (F48) vs Final Boss (F49) distinction.

3. **Branch 3 (``Ent.CREATURE``, 8 -> 48 -> d_model)**:
   - ``TestSubject`` ``Adaptable`` phase-kill cancels attack, ``Queen`` instant-win primary,
     ``TorchHeadAmalgam`` minion death enrages ``Queen`` (``Queen.cs:242``), ``WaterfallGiant``
     ``SteamEruption`` ``DeathBlow`` dmg, ``LagavulinMatriarch`` asleep / ``Plating >= 12``,
     enemy ``Artifact`` blocks held debuff potion, and exact EOT Lightning/Glass/Hailstorm kill /
     short-of-kill gap.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python
loops in forward/extraction, ZERO hardcoded raw vocab IDs, ZERO ``F.pad(..., T-1)``) and split
extraction into compact ``extract_context`` + ``extract_branch_features`` returning ONLY
``(BT, F)`` / ``(BT,)`` tensors to the neural core for fast PT 2.11 + PT 2.16 Triton compilation.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    Calc6HandFlag,
    CardCol,
    CostFlag,
    CreatureCol,
    CreatureKind,
    FoeCalc5Col,
    FoeCalc5Flag,
    FoeCol,
    G,
    HandFlag,
    IntentCol,
    ItemZone,
    OrbCol,
    PotionCol,
    PotionFlag,
    PowerCol,
    RelicCol,
    RelicFlag,
    RouteCol,
    SeatCol,
    TurnCalc6Col,
    TurnCalc6Flag,
    TurnCol,
    TurnFlag,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

DEFECT_DETAIL_V1_INIT_SEED = 0x44454631  # "DEF1"
DD_HAND_NUMS = 32
DD_HAND_HIDDEN = 64
DD_POT_NUMS = 12
DD_POT_HIDDEN = 64
DD_CRE_NUMS = 8
DD_CRE_HIDDEN = 48
_DD_SINK = 256

# Static card table columns
_CC_IS_ATK = 0
_CC_IS_SKILL = 1
_CC_IS_POWER = 2
_CC_IS_STATUS = 3
_CC_IS_BASIC = 4
_CC_GAINS_BLK = 5
_CC_IS_PRIORITY_DRAW = 6
_CC_PURE_ORB_ZERO_CAP = 7
_CC_NEEDS_EXISTING_ORB = 8
_CC_IS_EVOKER = 9
_CC_CHAN_LIGHT = 10
_CC_CHAN_FROST = 11
_CC_CHAN_DARK = 12
_CC_CHAN_PLASMA = 13
_CC_CHAN_GLASS = 14
_CC_CHAN_RANDOM = 15
_CC_BASE_DMG_U0 = 16
_CC_BASE_DMG_U1 = 17
_CC_BASE_BLK_U0 = 18
_CC_BASE_BLK_U1 = 19
_CC_EOT_DMG_U0 = 20
_CC_EOT_DMG_U1 = 21
_CC_DRAW_U0 = 22
_CC_DRAW_U1 = 23
_N_CARD_COLS = 24

# Static potion table columns
_PC_IS_DEBUFF_ART = 0
_PC_IS_BOSS_SCALING = 1
_PC_IS_SHACKLING = 2
_PC_IS_POWDERED_DEMISE = 3
_PC_IS_FOUL = 4
_PC_IS_DEF_SAVE = 5
_PC_IS_S_TIER = 6
_N_POT_COLS = 7

# Per-sample context tensor columns (B, _N_CTX)
_CX_IN_COMBAT = 0
_CX_ACT_SEAT = 1
_CX_IS_BOSS = 2
_CX_IS_ELITE = 3
_CX_ACT_INDEX = 4
_CX_TOTAL_FLOOR = 5
_CX_IS_ACT3_BOSS1 = 6
_CX_IS_FINAL_BOSS = 7
_CX_NEXT_WITHER_DMG = 8
_CX_SEAT_HP = 9
_CX_SEAT_MAXHP = 10
_CX_SEAT_BLK = 11
_CX_SEAT_EN = 12
_CX_SEAT_ORB_CAP = 13
_CX_SEAT_CARDS_P = 14
_CX_SEAT_ATKS_P = 15
_CX_SEAT_EN_SPENT = 16
_CX_N_ORBS = 17
_CX_HAS_ORB_LIGHT = 18
_CX_HAS_ORB_FROST = 19
_CX_HAS_ORB_DARK = 20
_CX_HAS_ORB_PLASMA = 21
_CX_HAS_ORB_GLASS = 22
_CX_FRONT_ORB_DMG_EVO = 23
_CX_ALL_ORB_DMG_EVO_SUM = 24
_CX_LAST_ORB_VAL = 25
_CX_EXACT_EOT_DMG = 26
_CX_EXACT_EOT_AOE_DMG = 27
_CX_PEN_NIB_CTR9 = 28
_CX_VAMBRACE_ACT = 29
_CX_THROWING_AXE_ACT = 30
_CX_HAS_POCKETWATCH = 31
_CX_HAS_ART_OF_WAR = 32
_CX_ECHO_ARMED = 33
_CX_HAS_BUFFER = 34
_CX_LETHAL_INC_NOW = 35
_CX_UNBLOCKED_INC_NOW = 36
_CX_MIN_FOE_EHP = 37
_CX_HAS_FOE = 38
_CX_N_FOES = 39
_CX_ANY_FOE_ADAPTABLE_ATK = 40
_CX_ANY_FOE_STEAM = 41
_CX_STEAM_FOE_EHP = 42
_CX_STEAM_DMG = 43
_CX_WP_IS_ONE = 44
_CX_FOE_ENRAGE_MAX = 45
_CX_ANY_FOE_UNVULN_NOART = 46
_CX_ANY_FOE_ASLEEP_PLAT = 47
_CX_LAGA_BLK = 48
_CX_ALL_FOES_ARTIFACT = 49
_CX_ANY_FOE_ARTIFACT = 50
_CX_ENEMY_MAX_HITS = 51
_CX_ENEMY_TOT_HITS = 52
_CX_HAND_STATUS_CNT = 53
_CX_HAND_WITHER_EOT_DMG = 54
_CX_ALL_NONEXH_STATUS_CNT = 55
_CX_HAS_USABLE_DEBUFF_POT = 56
_CX_NO_SHOP_AHEAD = 57
_CX_ANY_QUEEN_ALIVE = 58
_CX_TC6_EVOKE_KILLS_ANY = 59
_N_CTX = 60

# Per-token auxiliary tensor columns (BT, _N_TOK_AUX)
_TA_VAR_DMG = 0
_TA_VAR_BLK = 1
_TA_VAR_DRAW = 2
_TA_VAR_CALC_HITS = 3
_TA_VAR_HIT_CNT = 4
_TA_VAR_HPLOSS = 5
_TA_CRE_ART = 6
_TA_CRE_ENRAGE = 7
_TA_CRE_ADAPTABLE = 8
_TA_CRE_STEAM_AMT = 9
_TA_CRE_ASLEEP = 10
_TA_CRE_PLATING = 11
_TA_CRE_VULN = 12
_TA_CRE_INC = 13
_TA_CRE_ALIVE_ENEMY = 14
_N_TOK_AUX = 15

# Verified STS2 v0.114.0 card / potion sets (looked up strictly via vocab/catalog)
_PURE_ORB_ZERO_CAP_NAMES: frozenset[str] = frozenset({
    "ZAP", "CHAOS", "CHILL", "DARKNESS", "FUSION", "RAINBOW", "TEMPEST", "VOLTAIC",
    "HIBERNATE", "DUALCAST", "QUADCAST", "MULTI_CAST", "LOOP", "CONSUMING_SHADOW",
    "COOLANT", "HAILSTORM", "SPINNER", "STORM", "THUNDER", "TRASH_TO_TREASURE",
    "DEFRAGMENT", "BIASED_COGNITION", "HOTFIX", "SYNCHRONIZE", "BARRAGE",
})
_NEEDS_EXISTING_ORB_NAMES: frozenset[str] = frozenset({
    "BARRAGE", "DUALCAST", "QUADCAST", "MULTI_CAST", "SYNCHRONIZE",
})
_DIRECT_EVOKER_NAMES: frozenset[str] = frozenset({
    "DUALCAST", "QUADCAST", "MULTI_CAST", "SHATTER",
})
_CHAN_LIGHT_NAMES: frozenset[str] = frozenset({"BALL_LIGHTNING", "ZAP", "TEMPEST", "VOLTAIC", "RAINBOW"})
_CHAN_FROST_NAMES: frozenset[str] = frozenset({
    "CHILL", "COLD_SNAP", "COOLHEADED", "GLACIER", "HIBERNATE", "ICE_LANCE", "RAINBOW",
})
_CHAN_DARK_NAMES: frozenset[str] = frozenset({"CONSUMING_SHADOW", "DARKNESS", "NULL", "SHADOW_SHIELD", "RAINBOW"})
_CHAN_PLASMA_NAMES: frozenset[str] = frozenset({"FUSION", "METEOR_STRIKE"})
_CHAN_GLASS_NAMES: frozenset[str] = frozenset({"GLASSWORK", "REFRACT"})
_CHAN_RANDOM_NAMES: frozenset[str] = frozenset({"CHAOS"})
_PRIORITY_DRAW_NAMES: frozenset[str] = frozenset({
    "SKIM", "OVERCLOCK", "MASTER_OF_STRATEGY", "SCRAWL", "COOLHEADED",
    "MODDED", "SECRET_TECHNIQUE", "SECRET_WEAPON",
})
_EOT_STATUS_DMG_FALLBACK: dict[str, tuple[float, float]] = {
    "WITHER": (3.0, 6.0),
    "BURN": (2.0, 4.0),
    "INFECTION": (3.0, 3.0),
    "DECAY": (2.0, 2.0),
    "TOXIC": (5.0, 5.0),
    "BECKON": (6.0, 6.0),
}
_DEBUFF_ART_POTION_NAMES: frozenset[str] = frozenset({
    "POWDERED_DEMISE", "WEAK_POTION", "VULNERABLE_POTION", "SHACKLING_POTION",
    "POTION_OF_BINDING", "BEETLE_JUICE", "POISON_POTION", "POTION_OF_DOOM",
})
_BOSS_SCALING_POTION_NAMES: frozenset[str] = frozenset({
    "POTION_OF_CAPACITY", "FOCUS_POTION", "DUPLICATOR", "ESSENCE_OF_DARKNESS",
    "MAZALETHS_GIFT", "STRENGTH_POTION", "DEXTERITY_POTION", "FYSH_OIL",
    "HEART_OF_IRON", "REGEN_POTION", "GHOST_IN_A_JAR", "LUCKY_TONIC",
    "BLESSING_OF_THE_FORGE", "GIGANTIFICATION_POTION", "SOLDIERS_STEW",
    "TOUCH_OF_INSANITY",
})
_DEF_SAVE_POTION_NAMES: frozenset[str] = frozenset({
    "SHACKLING_POTION", "BLOCK_POTION", "FORTIFIER", "GHOST_IN_A_JAR",
    "LUCKY_TONIC", "SHIP_IN_A_BOTTLE", "HEART_OF_IRON", "WEAK_POTION",
    "BEETLE_JUICE", "POTION_OF_BINDING", "BLOOD_POTION", "AMBERGRIS",
})
_S_TIER_POTION_NAMES: frozenset[str] = frozenset({
    "DUPLICATOR", "POTION_OF_CAPACITY", "FOCUS_POTION", "GHOST_IN_A_JAR",
    "LUCKY_TONIC", "SHACKLING_POTION", "LIQUID_MEMORIES", "ESSENCE_OF_DARKNESS",
    "MAZALETHS_GIFT", "ENTROPIC_BREW", "FAIRY_IN_A_BOTTLE", "AMBERGRIS",
    "FRUIT_JUICE", "DISTILLED_CHAOS", "OROBIC_ACID", "DROPLET_OF_PRECOGNITION",
})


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


def _var_base(entry: Mapping[str, object], *keys: str) -> float:
    vs = entry.get("vars")
    if not isinstance(vs, Mapping):
        return 0.0
    for k in keys:
        v = vs.get(k)
        if isinstance(v, Mapping):
            b = v.get("base")
            if isinstance(b, (int, float)):
                return float(max(0.0, b))
    return 0.0


def build_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build static card property table ``(n_card_rows, _N_CARD_COLS)`` from ``catalog`` + ``vocab``."""
    tbl = np.zeros((n_card_rows, _N_CARD_COLS), dtype=np.float32)
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    c_entries = vocab["card"].entries if "card" in vocab.categories else ()
    for idx, levels in catalog.entries.get("card", {}).items():
        if not (0 < idx < n_card_rows) or not isinstance(levels, list) or not levels:
            continue
        r0 = levels[0]
        if not isinstance(r0, Mapping):
            continue
        r1 = levels[1] if len(levels) > 1 and isinstance(levels[1], Mapping) else r0
        nm = c_entries[idx] if idx < len(c_entries) else ""
        ctype = str(r0.get("type") or "")
        if ctype == "Attack":
            tbl[idx, _CC_IS_ATK] = 1.0
        elif ctype == "Skill":
            tbl[idx, _CC_IS_SKILL] = 1.0
        elif ctype == "Power":
            tbl[idx, _CC_IS_POWER] = 1.0
        elif ctype == "Status":
            tbl[idx, _CC_IS_STATUS] = 1.0
        if bool(r0.get("is_basic_strike_or_defend")):
            tbl[idx, _CC_IS_BASIC] = 1.0
        if bool(r0.get("gains_block")):
            tbl[idx, _CC_GAINS_BLK] = 1.0
        ev_type = str(r0.get("orb_evoke_type") or "None")
        if ev_type not in ("", "None", "<PAD>", "<UNK>") or nm in _DIRECT_EVOKER_NAMES:
            tbl[idx, _CC_IS_EVOKER] = 1.0
        if nm in _PRIORITY_DRAW_NAMES:
            tbl[idx, _CC_IS_PRIORITY_DRAW] = 1.0
        if nm in _PURE_ORB_ZERO_CAP_NAMES:
            tbl[idx, _CC_PURE_ORB_ZERO_CAP] = 1.0
        if nm in _NEEDS_EXISTING_ORB_NAMES:
            tbl[idx, _CC_NEEDS_EXISTING_ORB] = 1.0
        if nm in _CHAN_LIGHT_NAMES:
            tbl[idx, _CC_CHAN_LIGHT] = 1.0
        if nm in _CHAN_FROST_NAMES:
            tbl[idx, _CC_CHAN_FROST] = 1.0
        if nm in _CHAN_DARK_NAMES:
            tbl[idx, _CC_CHAN_DARK] = 1.0
        if nm in _CHAN_PLASMA_NAMES:
            tbl[idx, _CC_CHAN_PLASMA] = 1.0
        if nm in _CHAN_GLASS_NAMES:
            tbl[idx, _CC_CHAN_GLASS] = 1.0
        if nm in _CHAN_RANDOM_NAMES:
            tbl[idx, _CC_CHAN_RANDOM] = 1.0
        tbl[idx, _CC_BASE_DMG_U0] = _var_base(r0, "Damage")
        tbl[idx, _CC_BASE_DMG_U1] = _var_base(r1, "Damage")
        tbl[idx, _CC_BASE_BLK_U0] = _var_base(r0, "Block")
        tbl[idx, _CC_BASE_BLK_U1] = _var_base(r1, "Block")
        tbl[idx, _CC_DRAW_U0] = _var_base(r0, "Cards", "CalculatedCards")
        tbl[idx, _CC_DRAW_U1] = _var_base(r1, "Cards", "CalculatedCards")
        if nm in _EOT_STATUS_DMG_FALLBACK:
            e0, e1 = _EOT_STATUS_DMG_FALLBACK[nm]
            tbl[idx, _CC_EOT_DMG_U0] = _var_base(r0, "Damage", "HpLoss") or e0
            tbl[idx, _CC_EOT_DMG_U1] = _var_base(r1, "Damage", "HpLoss") or e1
    return tbl


def build_potion_table(catalog: Catalog | None, n_potion_rows: int) -> np.ndarray:
    """Build static potion property table ``(n_potion_rows, _N_POT_COLS)`` from ``vocab``."""
    tbl = np.zeros((n_potion_rows, _N_POT_COLS), dtype=np.float32)
    if catalog is None or "potion" not in catalog.vocab.categories:
        return tbl
    p_idx = catalog.vocab["potion"].index
    for nm in _DEBUFF_ART_POTION_NAMES:
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_potion_rows:
            tbl[pid, _PC_IS_DEBUFF_ART] = 1.0
    for nm in _BOSS_SCALING_POTION_NAMES:
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_potion_rows:
            tbl[pid, _PC_IS_BOSS_SCALING] = 1.0
    for nm in _DEF_SAVE_POTION_NAMES:
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_potion_rows:
            tbl[pid, _PC_IS_DEF_SAVE] = 1.0
    for nm in _S_TIER_POTION_NAMES:
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_potion_rows:
            tbl[pid, _PC_IS_S_TIER] = 1.0
    for nm, col in (
        ("SHACKLING_POTION", _PC_IS_SHACKLING),
        ("POWDERED_DEMISE", _PC_IS_POWDERED_DEMISE),
        ("FOUL_POTION", _PC_IS_FOUL),
    ):
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_potion_rows:
            tbl[pid, col] = 1.0
    return tbl


class DefectDetailV1Module(nn.Module):
    """Zero-initialized Defect Detail v1 residual module attached to :class:`~spire.model.SpireNet`."""

    _card_tbl: Tensor
    _pot_tbl: Tensor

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
        self._n_pot_rows = layout.regions["potion"][1]
        vocab = None if catalog is None else catalog.vocab

        # Static lookup buffers (non-persistent; rebuilt deterministically from vocab/catalog)
        self.register_buffer("_card_tbl", torch.from_numpy(build_card_table(catalog, self._n_card_rows)), persistent=False)
        self.register_buffer("_pot_tbl", torch.from_numpy(build_potion_table(catalog, self._n_pot_rows)), persistent=False)

        # Vocab IDs (safe 0 fallback if absent)
        self._id_orb_light = _lookup_id(vocab, "orb", "LIGHTNING_ORB", "LIGHTNING")
        self._id_orb_frost = _lookup_id(vocab, "orb", "FROST_ORB", "FROST")
        self._id_orb_dark = _lookup_id(vocab, "orb", "DARK_ORB", "DARK")
        self._id_orb_plasma = _lookup_id(vocab, "orb", "PLASMA_ORB", "PLASMA")
        self._id_orb_glass = _lookup_id(vocab, "orb", "GLASS_ORB", "GLASS")

        self._id_pw_echo = _lookup_id(vocab, "power", "ECHO_FORM_POWER")
        self._id_pw_dup = _lookup_id(vocab, "power", "DUPLICATION_POWER")
        self._id_pw_hailstorm = _lookup_id(vocab, "power", "HAILSTORM_POWER")
        self._id_pw_buffer = _lookup_id(vocab, "power", "BUFFER_POWER")
        self._id_pw_adaptable = _lookup_id(vocab, "power", "ADAPTABLE_POWER")
        self._id_pw_enrage = _lookup_id(vocab, "power", "ENRAGE_POWER")
        self._id_pw_steam = _lookup_id(vocab, "power", "STEAM_ERUPTION_POWER")
        self._id_pw_wither_pres = _lookup_id(vocab, "power", "WITHERING_PRESENCE_POWER")
        self._id_pw_artifact = _lookup_id(vocab, "power", "ARTIFACT_POWER")
        self._id_pw_asleep = _lookup_id(vocab, "power", "ASLEEP_POWER")
        self._id_pw_plating = _lookup_id(vocab, "power", "PLATING_POWER")
        self._id_pw_vuln = _lookup_id(vocab, "power", "VULNERABLE_POWER")

        self._id_r_pen_nib = _lookup_id(vocab, "relic", "PEN_NIB")
        self._id_r_vambrace = _lookup_id(vocab, "relic", "VAMBRACE")
        self._id_r_throwing_axe = _lookup_id(vocab, "relic", "THROWING_AXE")
        self._id_r_pocketwatch = _lookup_id(vocab, "relic", "POCKETWATCH")
        self._id_r_art_of_war = _lookup_id(vocab, "relic", "ART_OF_WAR")
        self._id_relic_active = _lookup_id(vocab, "enum:RelicStatus", "Active")

        self._id_c_bulk_up = _lookup_id(vocab, "card", "BULK_UP")
        self._id_c_helix_drill = _lookup_id(vocab, "card", "HELIX_DRILL")
        self._id_c_compile_driver = _lookup_id(vocab, "card", "COMPILE_DRIVER")
        self._id_c_beam_cell = _lookup_id(vocab, "card", "BEAM_CELL")
        self._id_c_compact = _lookup_id(vocab, "card", "COMPACT")
        self._id_c_flak_cannon = _lookup_id(vocab, "card", "FLAK_CANNON")
        self._id_c_spinner = _lookup_id(vocab, "card", "SPINNER")
        self._id_c_barrage = _lookup_id(vocab, "card", "BARRAGE")
        self._id_c_dualcast = _lookup_id(vocab, "card", "DUALCAST")
        self._id_c_quadcast = _lookup_id(vocab, "card", "QUADCAST")
        self._id_c_multi_cast = _lookup_id(vocab, "card", "MULTI_CAST")
        self._id_c_shatter = _lookup_id(vocab, "card", "SHATTER")

        self._id_affl_bound = _lookup_id(vocab, "affliction", "BOUND")
        self._id_room_boss = _lookup_id(vocab, "enum:RoomType", "Boss")
        self._id_room_elite = _lookup_id(vocab, "enum:RoomType", "Elite")
        self._id_int_atk = _lookup_id(vocab, "enum:IntentType", "Attack")
        self._id_int_deathblow = _lookup_id(vocab, "enum:IntentType", "DeathBlow")

        self._id_var_dmg = _lookup_id(vocab, "var_name", "Damage")
        self._id_var_blk = _lookup_id(vocab, "var_name", "Block")
        self._id_var_cards = _lookup_id(vocab, "var_name", "Cards")
        self._id_var_calc_cards = _lookup_id(vocab, "var_name", "CalculatedCards")
        self._id_var_calc_hits = _lookup_id(vocab, "var_name", "CalculatedHits")
        self._id_var_hit_cnt = _lookup_id(vocab, "var_name", "HitCount")
        self._id_var_hploss = _lookup_id(vocab, "var_name", "HpLoss")

        self._cr_enemy_off = int(layout.creature_off[int(CreatureKind.ENEMY)])
        self._id_mon_test_subj = _lookup_id(vocab, "monster", "TEST_SUBJECT")
        self._id_mon_queen = _lookup_id(vocab, "monster", "QUEEN")
        self._id_mon_amalgam = _lookup_id(vocab, "monster", "TORCH_HEAD_AMALGAM")
        self._id_mon_lagavulin = _lookup_id(vocab, "monster", "LAGAVULIN_MATRIARCH")

        # Schema slot indices from TokenLayout
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)
        self._g_room_type = layout.slot(Ent.GLOBAL, G.ROOM_TYPE)
        self._g_act_index = layout.slot(Ent.GLOBAL, G.ACT_INDEX)
        self._g_total_floor = layout.slot(Ent.GLOBAL, G.TOTAL_FLOOR)
        self._g_bosses_won = layout.slot(Ent.GLOBAL, G.BOSSES_WON)
        self._g_second_boss = layout.slot(Ent.GLOBAL, G.SECOND_BOSS_ENCOUNTER)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_maxhp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._s_blk = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_en = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_orb_cap = layout.slot(Ent.SEAT, SeatCol.ORB_CAPACITY)
        self._s_cards_p = layout.slot(Ent.SEAT, SeatCol.CARDS_PLAYED_TURN)
        self._s_atks_p = layout.slot(Ent.SEAT, SeatCol.ATTACKS_PLAYED_TURN)
        self._s_en_spent = layout.slot(Ent.SEAT, SeatCol.ENERGY_SPENT_TURN)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_affl = layout.slot(Ent.CARD, CardCol.AFFLICTION_ID)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._orb_seat = layout.slot(Ent.ORB, OrbCol.SEAT)
        self._orb_pos = layout.slot(Ent.ORB, OrbCol.POS)
        self._orb_id = layout.slot(Ent.ORB, OrbCol.ORB_ID)
        self._orb_pas = layout.slot(Ent.ORB, OrbCol.PASSIVE)
        self._orb_evo = layout.slot(Ent.ORB, OrbCol.EVOKE)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_model = layout.slot(Ent.CREATURE, "model")
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_blk = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cr_hit = layout.slot(Ent.CREATURE, CreatureCol.HITTABLE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._int_type = layout.slot(Ent.INTENT, IntentCol.INTENT_TYPE)
        self._int_hits = layout.slot(Ent.INTENT, IntentCol.HITS)
        self._int_d0 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0)
        self._int_d1 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1)
        self._int_d2 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2)
        self._int_d3 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_cnt = layout.slot(Ent.RELIC, RelicCol.COUNTER)
        self._r_status = layout.slot(Ent.RELIC, RelicCol.STATUS)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        self._pt_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._pt_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._pt_id = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._pt_flags = layout.slot(Ent.POTION, PotionCol.FLAGS)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)

        # Optional Calc / Calc5 / Calc6 / Route slots
        try:
            self._t_hp_loss_now = layout.slot(Ent.TURN, TurnCol.HP_LOSS_NOW)
            self._t_flags = layout.slot(Ent.TURN, TurnCol.FLAGS)
            self._has_turn = True
        except KeyError:
            self._t_hp_loss_now = self._t_flags = 0
            self._has_turn = False
        try:
            self._f_inc = layout.slot(Ent.FOE, FoeCol.INCOMING_FROM)
            self._has_foe = True
        except KeyError:
            self._f_inc = 0
            self._has_foe = False
        try:
            self._rt_n_shop = layout.slot(Ent.ROUTE, RouteCol.N_SHOP)
            self._has_route = True
        except KeyError:
            self._rt_n_shop = 0
            self._has_route = False
        try:
            self._fc5_db_dmg = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.DEATH_BLOW_DMG)
            self._fc5_flags = layout.slot(Ent.FOE_CALC5, FoeCalc5Col.FLAGS)
            self._has_fc5 = True
        except KeyError:
            self._fc5_db_dmg = self._fc5_flags = 0
            self._has_fc5 = False
        try:
            self._tc6_flags = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.FLAGS)
            self._has_tc6 = True
        except KeyError:
            self._tc6_flags = 0
            self._has_tc6 = False

        # Branch 1: Zone.HAND Ent.CARD (32 -> 64 -> d_model)
        self.hand_ln = nn.LayerNorm(DD_HAND_NUMS, elementwise_affine=False)
        self.hand_in = nn.Linear(DD_HAND_NUMS, DD_HAND_HIDDEN)
        self.hand_out = nn.Linear(DD_HAND_HIDDEN, d_model, bias=False)

        # Branch 2: Ent.POTION (12 -> 64 -> d_model)
        self.pot_ln = nn.LayerNorm(DD_POT_NUMS, elementwise_affine=False)
        self.pot_in = nn.Linear(DD_POT_NUMS, DD_POT_HIDDEN)
        self.pot_out = nn.Linear(DD_POT_HIDDEN, d_model, bias=False)

        # Branch 3: Ent.CREATURE (8 -> 48 -> d_model)
        self.cre_ln = nn.LayerNorm(DD_CRE_NUMS, elementwise_affine=False)
        self.cre_in = nn.Linear(DD_CRE_NUMS, DD_CRE_HIDDEN)
        self.cre_out = nn.Linear(DD_CRE_HIDDEN, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact output projection parameter names (relative to this module) initialized to zero."""
        return ("hand_out.weight", "pot_out.weight", "cre_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; all 3 outputs start at exact zero."""
        g = torch.Generator().manual_seed(DEFECT_DETAIL_V1_INIT_SEED)
        for lin in (self.hand_in, self.pot_in, self.cre_in):
            lin.weight.copy_(torch.empty(lin.weight.shape).normal_(0.0, init_std, generator=g))
            lin.bias.zero_()
        self.hand_out.weight.zero_()
        self.pot_out.weight.zero_()
        self.cre_out.weight.zero_()

    def extract_context(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
    ) -> tuple[Tensor, Tensor]:
        """Stage-1 ``no_grad`` extraction returning ``(ctx_b (B, _N_CTX), tok_aux_bt (B, T, _N_TOK_AUX))``."""
        dev = types.device
        BT = B * T
        M = types.shape[0]
        sink_b = _DD_SINK if dev.type == "cuda" else 1
        sink_bt = _DD_SINK if dev.type == "cuda" else 1
        with torch.no_grad():
            is_tok = (dest >= 0) & (dest < BT)
            dest_safe = torch.where(is_tok, dest, 0)
            b_tok = (dest_safe // T).clamp(0, B - 1)

            rel0 = rel[:, 0]
            rel0_ok = (rel0 >= 0) & (rel0 < BT)
            rel0_safe = torch.where(rel0_ok, rel0, 0)
            rel0_b = (rel0_safe // T).clamp(0, B - 1)

            ar_m = torch.arange(M, device=dev)
            sink_b_rows = B + (ar_m & (sink_b - 1))
            sink_bt_rows = BT + (ar_m & (sink_bt - 1))

            # 1. DECISION + GLOBAL scalars
            is_dec = is_tok & (types == int(Ent.DECISION))
            is_glob = is_tok & (types == int(Ent.GLOBAL))
            dec_seat_v = torch.where(is_dec, raw[:, self._dec_act_seat].float().clamp(0.0, 3.0), 0.0)
            g_vals = torch.stack(
                [
                    dec_seat_v,
                    (is_glob & (raw[:, self._g_in_combat] > 0)).float(),
                    torch.where(is_glob, raw[:, self._g_round].float().clamp_min(1.0), 0.0),
                    (is_glob & (raw[:, self._g_room_type] == self._id_room_boss) & (self._id_room_boss > 0)).float(),
                    (is_glob & (raw[:, self._g_room_type] == self._id_room_elite) & (self._id_room_elite > 0)).float(),
                    torch.where(is_glob, raw[:, self._g_act_index].float().clamp_min(0.0), 0.0),
                    torch.where(is_glob, raw[:, self._g_total_floor].float().clamp_min(0.0), 0.0),
                    torch.where(is_glob, raw[:, self._g_bosses_won].float().clamp_min(0.0), 0.0),
                    (is_glob & (raw[:, self._g_second_boss] > 0)).float(),
                ],
                dim=1,
            )
            g_b = torch.zeros((B + sink_b, 9), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_dec | is_glob, b_tok, sink_b_rows), g_vals
            )[:B]
            act_seat_b = g_b[:, 0].round().long().clamp(0, 3)
            in_combat_b = g_b[:, 1] > 0.5
            in_combat_f = in_combat_b.float()
            combat_round_b = g_b[:, 2].clamp_min(1.0)
            is_boss_b = in_combat_b & (g_b[:, 3] > 0.5)
            is_elite_b = in_combat_b & (g_b[:, 4] > 0.5)
            act_index_b = g_b[:, 5]
            total_floor_b = g_b[:, 6]
            bosses_won_b = g_b[:, 7]
            has_second_boss_b = g_b[:, 8] > 0.5
            is_act3_boss1_b = is_boss_b & (act_index_b >= 1.5) & has_second_boss_b & (bosses_won_b <= 2.5)
            is_final_boss_b = is_boss_b & ((bosses_won_b >= 2.5) | ((act_index_b >= 1.5) & (~has_second_boss_b)))
            next_wither_dmg_b = 3.0 * (1.0 + torch.floor((combat_round_b - 1.0).clamp_min(0.0) / 3.0))

            act_seat_tok = act_seat_b[b_tok]
            in_combat_tok = in_combat_b[b_tok]

            # 2. Acting SEAT scalars
            is_act_seat = is_tok & (types == int(Ent.SEAT)) & (raw[:, self._s_seat].long() == act_seat_tok)
            s_vals = torch.stack(
                [
                    torch.where(is_act_seat, raw[:, self._s_hp].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_maxhp].float().clamp_min(1.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_blk].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_en].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_orb_cap].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_cards_p].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_atks_p].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_en_spent].float().clamp_min(0.0), 0.0),
                ],
                dim=1,
            )
            s_b = torch.zeros((B + sink_b, 8), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_act_seat, b_tok, sink_b_rows), s_vals
            )[:B]
            seat_hp_b = s_b[:, 0]
            seat_maxhp_b = s_b[:, 1].clamp_min(1.0)
            seat_blk_b = s_b[:, 2]
            seat_en_b = s_b[:, 3]
            seat_orb_cap_b = s_b[:, 4]
            seat_cards_p_b = s_b[:, 5]
            seat_atks_p_b = s_b[:, 6]
            seat_en_spent_b = s_b[:, 7]

            # 3. Acting ORB summaries (exact Lightning/Glass/Frost passives, 5 orb types, front/last evoke)
            is_act_orb = is_tok & in_combat_tok & (types == int(Ent.ORB)) & (raw[:, self._orb_seat].long() == act_seat_tok)
            o_id = raw[:, self._orb_id].long()
            o_pos = raw[:, self._orb_pos].float()
            o_pas = raw[:, self._orb_pas].float().clamp_min(0.0)
            o_evo = raw[:, self._orb_evo].float().clamp_min(0.0)
            is_o_light = is_act_orb & (o_id == self._id_orb_light) & (self._id_orb_light > 0)
            is_o_frost = is_act_orb & (o_id == self._id_orb_frost) & (self._id_orb_frost > 0)
            is_o_dark = is_act_orb & (o_id == self._id_orb_dark) & (self._id_orb_dark > 0)
            is_o_plasma = is_act_orb & (o_id == self._id_orb_plasma) & (self._id_orb_plasma > 0)
            is_o_glass = is_act_orb & (o_id == self._id_orb_glass) & (self._id_orb_glass > 0)
            is_o_dmg = is_o_light | is_o_dark | is_o_glass
            is_o_front = is_act_orb & (raw[:, self._orb_pos] == 0)

            max_opos_b = torch.full((B + sink_b,), -1.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_act_orb, b_tok, sink_b_rows),
                torch.where(is_act_orb, o_pos, -1.0),
                reduce="amax",
                include_self=True,
            )[:B]
            is_o_last = is_act_orb & (max_opos_b[b_tok] >= -0.5) & (o_pos >= max_opos_b[b_tok] - 0.5)

            orb_vals = torch.stack(
                [
                    is_act_orb.float(),
                    is_o_light.float(),
                    is_o_frost.float(),
                    is_o_dark.float(),
                    is_o_plasma.float(),
                    is_o_glass.float(),
                    torch.where(is_o_light, o_pas, 0.0),
                    torch.where(is_o_glass, o_pas, 0.0),
                    torch.where(is_o_frost, o_pas, 0.0),
                    torch.where(is_o_front & is_o_dmg, o_evo, 0.0),
                    torch.where(is_o_dmg, o_evo, 0.0),
                    torch.where(is_o_last, torch.maximum(o_evo, o_pas), 0.0),
                ],
                dim=1,
            )
            o_b = torch.zeros((B + sink_b, 12), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_act_orb, b_tok, sink_b_rows), orb_vals
            )[:B]
            n_orbs_b = o_b[:, 0]
            has_o_light_b = (o_b[:, 1] > 0.5).float()
            has_o_frost_b = (o_b[:, 2] > 0.5).float()
            has_o_dark_b = (o_b[:, 3] > 0.5).float()
            has_o_plasma_b = (o_b[:, 4] > 0.5).float()
            has_o_glass_b = (o_b[:, 5] > 0.5).float()
            light_pas_sum_b = o_b[:, 6]
            glass_pas_sum_b = o_b[:, 7]
            frost_pas_sum_b = o_b[:, 8]
            front_orb_dmg_evo_b = o_b[:, 9]
            all_orb_dmg_evo_sum_b = o_b[:, 10]
            last_orb_val_b = o_b[:, 11]

            # 4. Owned active RELICS
            is_rel_own = (
                is_tok
                & (types == int(Ent.RELIC))
                & (raw[:, self._r_zone] == int(ItemZone.OWNED))
                & (raw[:, self._r_seat].long() == act_seat_tok)
                & ((raw[:, self._r_flags] & int(RelicFlag.USED_UP)) == 0)
            )
            r_rid = raw[:, self._r_rid].long()
            r_cnt = raw[:, self._r_cnt].long()
            r_act = (raw[:, self._r_status].long() == self._id_relic_active) & (self._id_relic_active > 0)
            rel_vals = torch.stack(
                [
                    (is_rel_own & (r_rid == self._id_r_pen_nib) & (self._id_r_pen_nib > 0) & (r_cnt == 9)).float(),
                    (is_rel_own & (r_rid == self._id_r_vambrace) & (self._id_r_vambrace > 0) & r_act).float(),
                    (is_rel_own & (r_rid == self._id_r_throwing_axe) & (self._id_r_throwing_axe > 0) & r_act).float(),
                    (is_rel_own & (r_rid == self._id_r_pocketwatch) & (self._id_r_pocketwatch > 0)).float(),
                    (is_rel_own & (r_rid == self._id_r_art_of_war) & (self._id_r_art_of_war > 0)).float(),
                ],
                dim=1,
            )
            r_b = torch.zeros((B + sink_b, 5), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_rel_own, b_tok, sink_b_rows), rel_vals
            )[:B]
            pen_nib_ctr9_b = (r_b[:, 0] > 0.5).float()
            vambrace_act_b = (r_b[:, 1] > 0.5).float()
            throwing_axe_act_b = (r_b[:, 2] > 0.5).float()
            has_pocketwatch_b = (r_b[:, 3] > 0.5).float()
            has_art_of_war_b = (r_b[:, 4] > 0.5).float()

            # 5. CREATURE masks (acting player vs alive hittable enemies)
            is_cre = is_tok & in_combat_tok & (types == int(Ent.CREATURE))
            cr_kind = raw[:, self._cr_kind].long()
            cr_hp = raw[:, self._cr_hp].float()
            cr_blk = raw[:, self._cr_blk].float().clamp_min(0.0)
            is_act_player_row = is_cre & (cr_kind == int(CreatureKind.PLAYER)) & (raw[:, self._cr_seat].long() == act_seat_tok)
            is_alive_enemy_row = (
                is_cre
                & (cr_kind == int(CreatureKind.ENEMY))
                & (raw[:, self._cr_alive] == 1)
                & (raw[:, self._cr_hit] == 1)
                & (cr_hp > 0.0)
            )
            cre_role_tok = torch.zeros((BT + sink_bt, 3), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_act_player_row | is_alive_enemy_row | is_act_seat, dest_safe, sink_bt_rows),
                torch.stack([is_act_player_row.float(), is_alive_enemy_row.float(), is_act_seat.float()], dim=1),
            )[:BT]
            is_act_player_tok = cre_role_tok[:, 0] > 0.5
            is_alive_enemy_tok = cre_role_tok[:, 1] > 0.5
            is_act_seat_tok = cre_role_tok[:, 2] > 0.5

            # 6. POWERS (acting player + per-enemy)
            is_pow = (types == int(Ent.POWER)) & rel0_ok & in_combat_b[rel0_b]
            pw_pid = raw[:, self._pw_pid].long()
            pw_amt = raw[:, self._pw_amt].float()
            pw_amt_pos = pw_amt.clamp_min(0.0)
            pw_on_p = is_pow & is_act_player_tok[rel0_safe]
            pw_on_e = is_pow & is_alive_enemy_tok[rel0_safe]

            pw_p_vals = torch.stack(
                [
                    torch.where(pw_on_p & (pw_pid == self._id_pw_echo) & (self._id_pw_echo > 0), pw_amt_pos, 0.0),
                    torch.where(pw_on_p & (pw_pid == self._id_pw_dup) & (self._id_pw_dup > 0), pw_amt_pos, 0.0),
                    torch.where(pw_on_p & (pw_pid == self._id_pw_hailstorm) & (self._id_pw_hailstorm > 0), pw_amt_pos, 0.0),
                    torch.where(pw_on_p & (pw_pid == self._id_pw_buffer) & (self._id_pw_buffer > 0), pw_amt_pos, 0.0),
                ],
                dim=1,
            )
            pw_p_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_p, rel0_b, sink_b_rows), pw_p_vals
            )[:B]
            echo_armed_b = ((pw_p_b[:, 0] > seat_cards_p_b) | (pw_p_b[:, 1] > 0.5)).float()
            hailstorm_amt_b = pw_p_b[:, 2]
            buffer_amt_b = pw_p_b[:, 3]
            has_buffer_b = (buffer_amt_b > 0.5).float()

            hailstorm_eff_b = torch.where(has_o_frost_b > 0.5, hailstorm_amt_b, 0.0)
            exact_eot_aoe_dmg_b = glass_pas_sum_b + hailstorm_eff_b
            exact_eot_dmg_b = light_pas_sum_b + exact_eot_aoe_dmg_b

            pw_e_vals = torch.stack(
                [
                    torch.where(pw_on_e & (pw_pid == self._id_pw_artifact) & (self._id_pw_artifact > 0), pw_amt_pos, 0.0),
                    torch.where(pw_on_e & (pw_pid == self._id_pw_enrage) & (self._id_pw_enrage > 0), pw_amt_pos, 0.0),
                    (pw_on_e & (pw_pid == self._id_pw_adaptable) & (self._id_pw_adaptable > 0)).float(),
                    torch.where(pw_on_e & (pw_pid == self._id_pw_steam) & (self._id_pw_steam > 0), pw_amt_pos, 0.0),
                    torch.where(pw_on_e & (pw_pid == self._id_pw_asleep) & (self._id_pw_asleep > 0), pw_amt_pos.clamp_min(1.0), 0.0),
                    torch.where(pw_on_e & (pw_pid == self._id_pw_plating) & (self._id_pw_plating > 0), pw_amt_pos, 0.0),
                    torch.where(pw_on_e & (pw_pid == self._id_pw_vuln) & (self._id_pw_vuln > 0), pw_amt_pos, 0.0),
                ],
                dim=1,
            )
            cre_pw_tok = torch.zeros((BT + sink_bt, 7), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_e, rel0_safe, sink_bt_rows), pw_e_vals
            )[:BT]

            # Aeonglass WITHERING_PRESENCE_POWER == 1 check
            is_wp_e = pw_on_e & (pw_pid == self._id_pw_wither_pres) & (self._id_pw_wither_pres > 0) & (pw_amt > 0.0)
            wp_min_b = torch.full((B + sink_b,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_wp_e, rel0_b, sink_b_rows),
                torch.where(is_wp_e, pw_amt, 999.0),
                reduce="amin",
                include_self=True,
            )[:B]
            wp_is_one_b = ((wp_min_b < 900.0) & (wp_min_b <= 1.5)).float()

            # 7. INTENTS (per-enemy incoming & hits + per-sample max/total hits)
            is_e_int = (types == int(Ent.INTENT)) & rel0_ok & is_alive_enemy_tok[rel0_safe]
            i_seat = act_seat_b[rel0_b]
            i_d0 = raw[:, self._int_d0].float()
            i_d1 = raw[:, self._int_d1].float()
            i_d2 = raw[:, self._int_d2].float()
            i_d3 = raw[:, self._int_d3].float()
            i_dmg = torch.where(i_seat == 0, i_d0, torch.where(i_seat == 1, i_d1, torch.where(i_seat == 2, i_d2, i_d3)))
            i_type = raw[:, self._int_type].long()
            is_atk_int = is_e_int & (
                (i_dmg > 0.0)
                | ((i_type == self._id_int_atk) & (self._id_int_atk > 0))
                | ((i_type == self._id_int_deathblow) & (self._id_int_deathblow > 0))
            )
            i_hits = torch.where(is_atk_int, raw[:, self._int_hits].float().clamp_min(1.0), 0.0)
            i_tot_inc = torch.where(is_atk_int, i_dmg.clamp_min(0.0) * i_hits, 0.0)

            cre_inc_tok = torch.zeros(BT + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_atk_int, rel0_safe, sink_bt_rows), i_tot_inc
            )[:BT]
            enemy_max_hits_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(is_atk_int, rel0_b, sink_b_rows), i_hits, reduce="amax", include_self=True
            )[:B]
            int_sum_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_atk_int, rel0_b, sink_b_rows), torch.stack([i_hits, i_tot_inc], dim=1)
            )[:B]
            enemy_tot_hits_b = int_sum_b[:, 0]
            intent_tot_inc_b = int_sum_b[:, 1]

            # Optional Calc / Calc5 / Calc6 / Route tables
            if self._has_foe:
                is_foe_k = (types == int(Ent.FOE)) & rel0_ok & is_alive_enemy_tok[rel0_safe]
                foe_inc_tok = torch.zeros(BT + sink_bt, device=dev, dtype=torch.float32).index_add(
                    0,
                    torch.where(is_foe_k, rel0_safe, sink_bt_rows),
                    torch.where(is_foe_k, raw[:, self._f_inc].float().clamp_min(0.0), 0.0),
                )[:BT]
                cre_inc_tok = torch.maximum(cre_inc_tok, foe_inc_tok)

            if self._has_fc5:
                is_fc5 = (types == int(Ent.FOE_CALC5)) & rel0_ok & is_alive_enemy_tok[rel0_safe]
                fc5_steam = is_fc5 & ((raw[:, self._fc5_flags] & int(FoeCalc5Flag.HAS_STEAM_ERUPTION)) != 0)
                fc5_db = torch.where(fc5_steam, raw[:, self._fc5_db_dmg].float().clamp_min(0.0), 0.0)
                fc5_steam_tok = torch.zeros(BT + sink_bt, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(fc5_steam, rel0_safe, sink_bt_rows), fc5_db
                )[:BT]
                cre_steam_tok = torch.maximum(cre_pw_tok[:, 3], fc5_steam_tok)
            else:
                cre_steam_tok = cre_pw_tok[:, 3]

            if self._has_turn:
                is_turn = (types == int(Ent.TURN)) & rel0_ok & is_act_seat_tok[rel0_safe] & in_combat_b[rel0_b]
                t_vals = torch.stack(
                    [
                        is_turn.float(),
                        torch.where(is_turn, raw[:, self._t_hp_loss_now].float().clamp_min(0.0), 0.0),
                        (is_turn & ((raw[:, self._t_flags] & int(TurnFlag.LETHAL_NOW)) != 0)).float(),
                    ],
                    dim=1,
                )
                t_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_turn, rel0_b, sink_b_rows), t_vals
                )[:B]
                has_turn_b = t_b[:, 0] > 0.5
                turn_hp_loss_now_b = t_b[:, 1]
                turn_lethal_now_b = t_b[:, 2] > 0.5
            else:
                has_turn_b = torch.zeros(B, device=dev, dtype=torch.bool)
                turn_hp_loss_now_b = torch.zeros(B, device=dev, dtype=torch.float32)
                turn_lethal_now_b = torch.zeros(B, device=dev, dtype=torch.bool)

            if self._has_tc6:
                is_tc6 = (types == int(Ent.TURN_CALC6)) & rel0_ok & is_act_seat_tok[rel0_safe] & in_combat_b[rel0_b]
                tc6_kill = is_tc6 & (
                    (raw[:, self._tc6_flags] & (int(TurnCalc6Flag.ORB_EVOKE_KILLS_ANY_FOE) | int(TurnCalc6Flag.ORB_DARK_LETHAL_NOW)))
                    != 0
                )
                tc6_evoke_kills_any_b = (
                    torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                        0, torch.where(tc6_kill, rel0_b, sink_b_rows), tc6_kill.float()
                    )[:B]
                    > 0.5
                ).float()
            else:
                tc6_evoke_kills_any_b = torch.zeros(B, device=dev, dtype=torch.float32)

            if self._has_route:
                is_rt = (types == int(Ent.ROUTE)) & rel0_ok
                rt_vals = torch.stack(
                    [
                        is_rt.float(),
                        torch.where(is_rt, raw[:, self._rt_n_shop].float().clamp_min(0.0), 0.0),
                    ],
                    dim=1,
                )
                rt_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_rt, rel0_b, sink_b_rows), rt_vals
                )[:B]
                has_rt_b = rt_b[:, 0] > 0.5
                rt_no_shop_b = has_rt_b & (rt_b[:, 1] <= 0.5)
            else:
                rt_no_shop_b = torch.zeros(B, device=dev, dtype=torch.bool)
            no_shop_ahead_b = (((act_index_b >= 1.5) & (total_floor_b >= 45.0)) | ((act_index_b >= 1.5) & rt_no_shop_b)).float()

            # 8. Enemy per-sample aggregates
            cr_model = raw[:, self._cr_model].long()
            is_queen_row = is_alive_enemy_row & (self._id_mon_queen > 0) & (cr_model == (self._cr_enemy_off + self._id_mon_queen))
            is_test_row = is_alive_enemy_row & (self._id_mon_test_subj > 0) & (cr_model == (self._cr_enemy_off + self._id_mon_test_subj))
            is_laga_row = is_alive_enemy_row & (self._id_mon_lagavulin > 0) & (cr_model == (self._cr_enemy_off + self._id_mon_lagavulin))

            c_art = cre_pw_tok[dest_safe, 0]
            c_enr = cre_pw_tok[dest_safe, 1]
            c_adap = cre_pw_tok[dest_safe, 2]
            c_steam = cre_steam_tok[dest_safe]
            c_asl = cre_pw_tok[dest_safe, 4]
            c_plat = cre_pw_tok[dest_safe, 5]
            c_vuln = cre_pw_tok[dest_safe, 6]
            c_inc = cre_inc_tok[dest_safe]
            c_ehp = (cr_hp + cr_blk).clamp_min(1.0)

            min_foe_ehp_b = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_alive_enemy_row, b_tok, sink_b_rows),
                torch.where(is_alive_enemy_row, c_ehp, 1e9),
                reduce="amin",
                include_self=True,
            )[:B]
            has_foe_b = min_foe_ehp_b < 1e8

            is_steam_row = is_alive_enemy_row & (c_steam > 0.5)
            steam_foe_ehp_b = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_steam_row, b_tok, sink_b_rows),
                torch.where(is_steam_row, c_ehp, 1e9),
                reduce="amin",
                include_self=True,
            )[:B]
            is_laga_asleep_row = is_alive_enemy_row & (c_asl > 0.5)

            e_max_vals = torch.stack(
                [
                    torch.where(is_alive_enemy_row, c_enr, 0.0),
                    torch.where(is_steam_row, c_steam, 0.0),
                    torch.where(is_laga_asleep_row, cr_blk, 0.0),
                ],
                dim=1,
            )
            e_max_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_alive_enemy_row, b_tok, sink_b_rows).unsqueeze(1).expand(-1, 3),
                e_max_vals,
                reduce="amax",
                include_self=True,
            )[:B]
            foe_enrage_max_b = e_max_b[:, 0]
            steam_dmg_b = e_max_b[:, 1]
            laga_blk_b = e_max_b[:, 2]

            e_sum_vals = torch.stack(
                [
                    is_alive_enemy_row.float(),
                    (is_alive_enemy_row & (c_art > 0.5)).float(),
                    (is_alive_enemy_row & ((c_adap > 0.5) | is_test_row) & (c_inc > 0.0)).float(),
                    is_steam_row.float(),
                    (is_alive_enemy_row & (c_vuln <= 0.5) & (c_art <= 0.5)).float(),
                    is_laga_asleep_row.float(),
                    is_queen_row.float(),
                ],
                dim=1,
            )
            e_sum_b = torch.zeros((B + sink_b, 7), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_alive_enemy_row, b_tok, sink_b_rows), e_sum_vals
            )[:B]
            n_foes_b = e_sum_b[:, 0]
            all_foes_art_b = ((n_foes_b > 0.5) & (e_sum_b[:, 1] >= n_foes_b - 0.5)).float()
            any_foe_art_b = (e_sum_b[:, 1] > 0.5).float()
            any_foe_adapt_atk_b = (e_sum_b[:, 2] > 0.5).float()
            any_foe_steam_b = (e_sum_b[:, 3] > 0.5).float()
            any_foe_unvuln_noart_b = (e_sum_b[:, 4] > 0.5).float()
            any_foe_asleep_plat_b = (e_sum_b[:, 5] > 0.5).float()
            any_queen_alive_b = (e_sum_b[:, 6] > 0.5).float()

            # 9. VAR extraction onto owning token (BT, 6): Damage, Block, Draw, CalcHits, HitCount, HpLoss
            is_var = (types == int(Ent.VAR)) & rel0_ok & ((raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) == 0) & (raw[:, self._v_tgt] < 0)
            v_vid = raw[:, self._v_vid].long()
            v_sh = raw[:, self._v_shown].float().clamp_min(0.0)
            v_dmg = is_var & (v_vid == self._id_var_dmg) & (self._id_var_dmg > 0)
            v_blk = is_var & (v_vid == self._id_var_blk) & (self._id_var_blk > 0)
            v_drw = is_var & (
                ((v_vid == self._id_var_cards) & (self._id_var_cards > 0))
                | ((v_vid == self._id_var_calc_cards) & (self._id_var_calc_cards > 0))
            )
            v_ch = is_var & (v_vid == self._id_var_calc_hits) & (self._id_var_calc_hits > 0)
            v_hc = is_var & (v_vid == self._id_var_hit_cnt) & (self._id_var_hit_cnt > 0)
            v_hpl = is_var & (v_vid == self._id_var_hploss) & (self._id_var_hploss > 0)
            v_any = v_dmg | v_blk | v_drw | v_ch | v_hc | v_hpl
            var_vals = torch.stack(
                [
                    torch.where(v_dmg, v_sh, 0.0),
                    torch.where(v_blk, v_sh, 0.0),
                    torch.where(v_drw, v_sh, 0.0),
                    torch.where(v_ch, v_sh, 0.0),
                    torch.where(v_hc, v_sh, 0.0),
                    torch.where(v_hpl, v_sh, 0.0),
                ],
                dim=1,
            )
            var_tok = torch.zeros((BT + sink_bt, 6), device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(v_any, rel0_safe, sink_bt_rows).unsqueeze(1).expand(-1, 6),
                var_vals,
                reduce="amax",
                include_self=True,
            )[:BT]

            # 10. Status counts (Hand + Draw + Discard) & held usable debuff potion flag
            is_card_own = is_tok & in_combat_tok & (types == int(Ent.CARD)) & (raw[:, self._c_seat].long() == act_seat_tok)
            c_zone = raw[:, self._c_zone].long()
            c_id = torch.where(is_card_own, raw[:, self._c_id].long(), 0).clamp(0, self._n_card_rows - 1)
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
            c_is_status = is_card_own & (self._card_tbl[c_id, _CC_IS_STATUS] > 0.5)
            c_in_hand = c_zone == int(Zone.HAND)
            c_non_exh = c_in_hand | (c_zone == int(Zone.DRAW)) | (c_zone == int(Zone.DISCARD))
            c_is_upg = raw[:, self._c_upg].long() > 0
            c_eot_st = torch.where(c_is_upg, self._card_tbl[c_id, _CC_EOT_DMG_U1], self._card_tbl[c_id, _CC_EOT_DMG_U0])
            c_eot_live = torch.where(var_tok[dest_safe, 0] > 0.0, var_tok[dest_safe, 0], var_tok[dest_safe, 5])
            c_eot_each = torch.where(c_eot_live > 0.0, c_eot_live, c_eot_st)
            c_hand_eot = torch.where(is_card_own & c_in_hand & (c_eot_st > 0.0), c_eot_each * c_cnt, 0.0)

            st_vals = torch.stack(
                [
                    torch.where(c_is_status & c_in_hand, c_cnt, 0.0),
                    c_hand_eot,
                    torch.where(c_is_status & c_non_exh, c_cnt, 0.0),
                ],
                dim=1,
            )
            st_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_card_own, b_tok, sink_b_rows), st_vals
            )[:B]
            hand_status_cnt_b = st_b[:, 0]
            hand_wither_eot_dmg_b = st_b[:, 1]
            all_nonexh_status_cnt_b = st_b[:, 2]

            # Exact unblocked incoming & lethal-now flag (Calc TURN with exact intent+Frost+Status fallback)
            fallback_unblocked_b = (intent_tot_inc_b + hand_wither_eot_dmg_b - seat_blk_b - frost_pas_sum_b).clamp_min(0.0)
            unblocked_inc_now_b = torch.where(has_turn_b, turn_hp_loss_now_b, fallback_unblocked_b) * in_combat_f
            lethal_inc_now_b = (
                in_combat_b
                & (buffer_amt_b < 0.5)
                & (turn_lethal_now_b | ((unblocked_inc_now_b >= seat_hp_b) & (unblocked_inc_now_b > 0.0)))
            ).float()

            # Held usable debuff potion check (for Branch 3 foe_artifact_blocks_debuff_potion)
            is_pot_use = (
                is_tok
                & in_combat_tok
                & (types == int(Ent.POTION))
                & (raw[:, self._pt_zone] == int(ItemZone.OWNED))
                & (raw[:, self._pt_seat].long() == act_seat_tok)
                & ((raw[:, self._pt_flags] & int(PotionFlag.USABLE)) != 0)
            )
            pt_id = torch.where(is_pot_use, raw[:, self._pt_id].long(), 0).clamp(0, self._n_pot_rows - 1)
            is_debuff_pot_use = is_pot_use & (self._pot_tbl[pt_id, _PC_IS_DEBUFF_ART] > 0.5)
            has_usable_debuff_pot_b = (
                torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_debuff_pot_use, b_tok, sink_b_rows), is_debuff_pot_use.float()
                )[:B]
                > 0.5
            ).float()

            ctx_b = torch.stack(
                [
                    in_combat_f,                   # 0
                    act_seat_b.float(),            # 1
                    is_boss_b.float(),             # 2
                    is_elite_b.float(),            # 3
                    act_index_b,                   # 4
                    total_floor_b,                 # 5
                    is_act3_boss1_b.float(),       # 6
                    is_final_boss_b.float(),       # 7
                    next_wither_dmg_b,             # 8
                    seat_hp_b,                     # 9
                    seat_maxhp_b,                  # 10
                    seat_blk_b,                    # 11
                    seat_en_b,                     # 12
                    seat_orb_cap_b,                # 13
                    seat_cards_p_b,                # 14
                    seat_atks_p_b,                 # 15
                    seat_en_spent_b,               # 16
                    n_orbs_b,                      # 17
                    has_o_light_b,                 # 18
                    has_o_frost_b,                 # 19
                    has_o_dark_b,                  # 20
                    has_o_plasma_b,                # 21
                    has_o_glass_b,                 # 22
                    front_orb_dmg_evo_b,           # 23
                    all_orb_dmg_evo_sum_b,         # 24
                    last_orb_val_b,                # 25
                    exact_eot_dmg_b,               # 26
                    exact_eot_aoe_dmg_b,           # 27
                    pen_nib_ctr9_b,                # 28
                    vambrace_act_b,                # 29
                    throwing_axe_act_b,            # 30
                    has_pocketwatch_b,             # 31
                    has_art_of_war_b,              # 32
                    echo_armed_b,                  # 33
                    has_buffer_b,                  # 34
                    lethal_inc_now_b,              # 35
                    unblocked_inc_now_b,           # 36
                    min_foe_ehp_b,                 # 37
                    has_foe_b.float(),             # 38
                    n_foes_b,                      # 39
                    any_foe_adapt_atk_b,           # 40
                    any_foe_steam_b,               # 41
                    steam_foe_ehp_b,               # 42
                    steam_dmg_b,                   # 43
                    wp_is_one_b,                   # 44
                    foe_enrage_max_b,              # 45
                    any_foe_unvuln_noart_b,        # 46
                    any_foe_asleep_plat_b,         # 47
                    laga_blk_b,                    # 48
                    all_foes_art_b,                # 49
                    any_foe_art_b,                 # 50
                    enemy_max_hits_b,              # 51
                    enemy_tot_hits_b,              # 52
                    hand_status_cnt_b,             # 53
                    hand_wither_eot_dmg_b,         # 54
                    all_nonexh_status_cnt_b,       # 55
                    has_usable_debuff_pot_b,       # 56
                    no_shop_ahead_b,               # 57
                    any_queen_alive_b,             # 58
                    tc6_evoke_kills_any_b,         # 59
                ],
                dim=1,
            )  # (B, _N_CTX)

            tok_aux = torch.cat(
                [
                    var_tok,                               # 0..5
                    cre_pw_tok[:, 0:3],                    # 6..8 (art, enr, adapt)
                    cre_steam_tok.unsqueeze(1),            # 9
                    cre_pw_tok[:, 4:7],                    # 10..12 (asleep, plating, vuln)
                    cre_inc_tok.unsqueeze(1),              # 13
                    is_alive_enemy_tok.float().unsqueeze(1),  # 14
                ],
                dim=1,
            ).view(B, T, _N_TOK_AUX)
        return ctx_b, tok_aux

    def extract_branch_features(
        self,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        ctx_b: Tensor,
        tok_aux_bt: Tensor,
        B: int,
        T: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Stage-2 ``no_grad`` extraction returning 6 ``(BT, ...)`` tensors for Hand, Potion, and Creature branches."""
        dev = types.device
        BT = B * T
        M = types.shape[0]
        sink_b = _DD_SINK if dev.type == "cuda" else 1
        sink_bt = _DD_SINK if dev.type == "cuda" else 1
        with torch.no_grad():
            tok_aux = tok_aux_bt.reshape(BT, _N_TOK_AUX)
            is_tok = (dest >= 0) & (dest < BT)
            dest_safe = torch.where(is_tok, dest, 0)
            b_tok = (dest_safe // T).clamp(0, B - 1)
            ar_m = torch.arange(M, device=dev)
            sink_b_rows = B + (ar_m & (sink_b - 1))
            sink_bt_rows = BT + (ar_m & (sink_bt - 1))

            # Unpack per-sample context indexed at token sample b_tok
            cx = ctx_b[b_tok]
            in_combat_t = cx[:, _CX_IN_COMBAT] > 0.5
            act_seat_t = cx[:, _CX_ACT_SEAT].round().long()
            is_boss_t = cx[:, _CX_IS_BOSS] > 0.5
            is_elite_t = cx[:, _CX_IS_ELITE] > 0.5
            is_act3_b1_t = cx[:, _CX_IS_ACT3_BOSS1] > 0.5
            is_final_b_t = cx[:, _CX_IS_FINAL_BOSS] > 0.5
            next_wither_t = cx[:, _CX_NEXT_WITHER_DMG]
            seat_hp_t = cx[:, _CX_SEAT_HP]
            seat_maxhp_t = cx[:, _CX_SEAT_MAXHP]
            seat_blk_t = cx[:, _CX_SEAT_BLK]
            seat_en_t = cx[:, _CX_SEAT_EN]
            orb_cap_t = cx[:, _CX_SEAT_ORB_CAP]
            cards_p_t = cx[:, _CX_SEAT_CARDS_P]
            atks_p_t = cx[:, _CX_SEAT_ATKS_P]
            en_spent_t = cx[:, _CX_SEAT_EN_SPENT]
            n_orbs_t = cx[:, _CX_N_ORBS]
            has_ol_t = cx[:, _CX_HAS_ORB_LIGHT] > 0.5
            has_of_t = cx[:, _CX_HAS_ORB_FROST] > 0.5
            has_od_t = cx[:, _CX_HAS_ORB_DARK] > 0.5
            has_op_t = cx[:, _CX_HAS_ORB_PLASMA] > 0.5
            has_og_t = cx[:, _CX_HAS_ORB_GLASS] > 0.5
            front_evo_t = cx[:, _CX_FRONT_ORB_DMG_EVO]
            all_evo_t = cx[:, _CX_ALL_ORB_DMG_EVO_SUM]
            last_orb_val_t = cx[:, _CX_LAST_ORB_VAL]
            eot_dmg_t = cx[:, _CX_EXACT_EOT_DMG]
            eot_aoe_t = cx[:, _CX_EXACT_EOT_AOE_DMG]
            pen_nib_t = cx[:, _CX_PEN_NIB_CTR9] > 0.5
            vambrace_t = cx[:, _CX_VAMBRACE_ACT] > 0.5
            axe_t = cx[:, _CX_THROWING_AXE_ACT] > 0.5
            pocketwatch_t = cx[:, _CX_HAS_POCKETWATCH] > 0.5
            art_of_war_t = cx[:, _CX_HAS_ART_OF_WAR] > 0.5
            echo_armed_t = cx[:, _CX_ECHO_ARMED] > 0.5
            has_buffer_t = cx[:, _CX_HAS_BUFFER] > 0.5
            lethal_inc_t = cx[:, _CX_LETHAL_INC_NOW] > 0.5
            unblk_inc_t = cx[:, _CX_UNBLOCKED_INC_NOW]
            min_ehp_t = cx[:, _CX_MIN_FOE_EHP]
            has_foe_t = cx[:, _CX_HAS_FOE] > 0.5
            n_foes_t = cx[:, _CX_N_FOES]
            adapt_atk_t = cx[:, _CX_ANY_FOE_ADAPTABLE_ATK] > 0.5
            any_steam_t = cx[:, _CX_ANY_FOE_STEAM] > 0.5
            steam_ehp_t = cx[:, _CX_STEAM_FOE_EHP]
            steam_dmg_t = cx[:, _CX_STEAM_DMG]
            wp_one_t = cx[:, _CX_WP_IS_ONE] > 0.5
            enrage_max_t = cx[:, _CX_FOE_ENRAGE_MAX]
            unvuln_noart_t = cx[:, _CX_ANY_FOE_UNVULN_NOART] > 0.5
            asleep_plat_t = cx[:, _CX_ANY_FOE_ASLEEP_PLAT] > 0.5
            laga_blk_t = cx[:, _CX_LAGA_BLK]
            all_art_t = cx[:, _CX_ALL_FOES_ARTIFACT] > 0.5
            any_art_t = cx[:, _CX_ANY_FOE_ARTIFACT] > 0.5
            max_hits_t = cx[:, _CX_ENEMY_MAX_HITS]
            tot_hits_t = cx[:, _CX_ENEMY_TOT_HITS]
            h_stat_cnt_t = cx[:, _CX_HAND_STATUS_CNT]
            h_wither_eot_t = cx[:, _CX_HAND_WITHER_EOT_DMG]
            all_stat_cnt_t = cx[:, _CX_ALL_NONEXH_STATUS_CNT]
            has_deb_pot_t = cx[:, _CX_HAS_USABLE_DEBUFF_POT] > 0.5
            no_shop_t = cx[:, _CX_NO_SHOP_AHEAD] > 0.5
            queen_alive_t = cx[:, _CX_ANY_QUEEN_ALIVE] > 0.5
            tc6_ev_kill_t = cx[:, _CX_TC6_EVOKE_KILLS_ANY] > 0.5

            # ================= BRANCH 1: Zone.HAND Ent.CARD (32 dims) =================
            c_hand = (
                is_tok
                & in_combat_t
                & (types == int(Ent.CARD))
                & (raw[:, self._c_zone] == int(Zone.HAND))
                & (raw[:, self._c_seat].long() == act_seat_t)
            )
            cid = torch.where(c_hand, raw[:, self._c_id].long(), 0).clamp(0, self._n_card_rows - 1)
            cs = self._card_tbl[cid]
            c_upg = raw[:, self._c_upg].long() > 0
            c_hf = raw[:, self._c_hflags].int()
            c_play = c_hand & ((c_hf & int(HandFlag.CAN_PLAY)) != 0)
            b_lethal_step = c_play & (((c_hf >> 4) & 1) != 0)
            c_is_x = (raw[:, self._c_cflags] & int(CostFlag.COSTS_X)) != 0
            c_eff_cost = torch.where(c_is_x, seat_en_t, raw[:, self._c_ecost].float().clamp_min(0.0))

            t_var = tok_aux[dest_safe]
            c_dmg_base = torch.where(c_upg, cs[:, _CC_BASE_DMG_U1], cs[:, _CC_BASE_DMG_U0])
            c_blk_base = torch.where(c_upg, cs[:, _CC_BASE_BLK_U1], cs[:, _CC_BASE_BLK_U0])
            c_drw_base = torch.where(c_upg, cs[:, _CC_DRAW_U1], cs[:, _CC_DRAW_U0])
            c_dmg_shown = torch.where(t_var[:, _TA_VAR_DMG] > 0.0, t_var[:, _TA_VAR_DMG], c_dmg_base)
            c_blk_shown = torch.where(t_var[:, _TA_VAR_BLK] > 0.0, t_var[:, _TA_VAR_BLK], c_blk_base)
            c_draw_var = torch.where(t_var[:, _TA_VAR_DRAW] > 0.0, t_var[:, _TA_VAR_DRAW], c_drw_base)

            c_is_atk = cs[:, _CC_IS_ATK] > 0.5
            c_is_skill = cs[:, _CC_IS_SKILL] > 0.5
            c_is_power = cs[:, _CC_IS_POWER] > 0.5
            c_is_basic = cs[:, _CC_IS_BASIC] > 0.5
            c_gains_blk = (cs[:, _CC_GAINS_BLK] > 0.5) | (c_blk_shown > 0.0)
            c_is_evoker = cs[:, _CC_IS_EVOKER] > 0.5

            is_bulk_up = c_hand & (cid == self._id_c_bulk_up) & (self._id_c_bulk_up > 0)
            is_helix = c_hand & (cid == self._id_c_helix_drill) & (self._id_c_helix_drill > 0)
            is_compile = c_hand & (cid == self._id_c_compile_driver) & (self._id_c_compile_driver > 0)
            is_beam_cell = c_hand & (cid == self._id_c_beam_cell) & (self._id_c_beam_cell > 0)
            is_compact = c_hand & (cid == self._id_c_compact) & (self._id_c_compact > 0)
            is_flak = c_hand & (cid == self._id_c_flak_cannon) & (self._id_c_flak_cannon > 0)
            is_spinner_upg = c_hand & (cid == self._id_c_spinner) & (self._id_c_spinner > 0) & c_upg
            is_barrage = c_hand & (cid == self._id_c_barrage) & (self._id_c_barrage > 0)
            is_dualcast = c_hand & (cid == self._id_c_dualcast) & (self._id_c_dualcast > 0)
            is_quadcast = c_hand & (cid == self._id_c_quadcast) & (self._id_c_quadcast > 0)
            is_multicast = c_hand & (cid == self._id_c_multi_cast) & (self._id_c_multi_cast > 0)
            is_shatter = c_hand & (cid == self._id_c_shatter) & (self._id_c_shatter > 0)

            # Exact multi-hit attack damage (0 for 0-hit HelixDrill / 0-orb Barrage / 0-status FlakCannon)
            helix_hits = torch.where(en_spent_t <= 0.0, 0.0, torch.where(t_var[:, _TA_VAR_CALC_HITS] > 0.0, t_var[:, _TA_VAR_CALC_HITS], en_spent_t))
            barrage_hits = torch.where(n_orbs_t <= 0.0, 0.0, torch.where(t_var[:, _TA_VAR_CALC_HITS] > 0.0, t_var[:, _TA_VAR_CALC_HITS], n_orbs_t))
            flak_hits = torch.where(all_stat_cnt_t <= 0.0, 0.0, torch.where(t_var[:, _TA_VAR_CALC_HITS] > 0.0, t_var[:, _TA_VAR_CALC_HITS], all_stat_cnt_t))
            c_hits = torch.where(
                is_helix,
                helix_hits,
                torch.where(
                    is_barrage,
                    barrage_hits,
                    torch.where(is_flak, flak_hits, t_var[:, _TA_VAR_HIT_CNT].clamp_min(1.0)),
                ),
            )
            c_tot_dmg = torch.where(c_is_atk, c_dmg_shown * c_hits, 0.0)
            c_is_0hit_atk = c_is_atk & (c_hits <= 0.0)

            # Immediate orb channeling & new orb type check
            ch_l = cs[:, _CC_CHAN_LIGHT] > 0.5
            ch_f = cs[:, _CC_CHAN_FROST] > 0.5
            ch_d = cs[:, _CC_CHAN_DARK] > 0.5
            ch_p = cs[:, _CC_CHAN_PLASMA] > 0.5
            ch_g = (cs[:, _CC_CHAN_GLASS] > 0.5) | is_spinner_upg
            ch_r = cs[:, _CC_CHAN_RANDOM] > 0.5
            c_chan_any = ch_l | ch_f | ch_d | ch_p | ch_g | ch_r
            n_uniq_orbs_t = (
                has_ol_t.float() + has_of_t.float() + has_od_t.float() + has_op_t.float() + has_og_t.float()
            )
            c_adds_new_orb = (
                (orb_cap_t > 0.5)
                & (
                    (ch_l & (~has_ol_t))
                    | (ch_f & (~has_of_t))
                    | (ch_d & (~has_od_t))
                    | (ch_p & (~has_op_t))
                    | (ch_g & (~has_og_t))
                    | (ch_r & (n_uniq_orbs_t < 4.5))
                )
            )
            c_chan_frost_cap = ch_f & (orb_cap_t > 0.5)

            # Exact direct/overflow evoke damage from playing this card
            mc_mult = (seat_en_t + c_upg.float()).clamp_min(0.0)
            full_slots = (orb_cap_t > 0.5) & (n_orbs_t >= orb_cap_t - 0.5)
            evoke_card_dmg = torch.where(
                is_dualcast,
                2.0 * front_evo_t,
                torch.where(
                    is_quadcast,
                    4.0 * front_evo_t,
                    torch.where(
                        is_multicast,
                        mc_mult * front_evo_t,
                        torch.where(
                            is_shatter,
                            2.0 * all_evo_t,
                            torch.where(c_chan_any & full_slots, front_evo_t, 0.0),
                        ),
                    ),
                ),
            )

            # Dead zero-orb-cap / zero-orb guard
            is_dead_zero_orb = c_play & (
                ((orb_cap_t <= 0.5) & (cs[:, _CC_PURE_ORB_ZERO_CAP] > 0.5))
                | ((n_orbs_t <= 0.5) & (cs[:, _CC_NEEDS_EXISTING_ORB] > 0.5))
            )
            is_helix_0hit = c_play & is_helix & (en_spent_t <= 0.0)

            # Exact per-card kill & saver definitions
            card_exact_kill = c_play & has_foe_t & (
                b_lethal_step
                | (c_is_atk & (c_tot_dmg + evoke_card_dmg + eot_dmg_t >= min_ehp_t))
                | ((evoke_card_dmg > 0.0) & (evoke_card_dmg + eot_dmg_t >= min_ehp_t))
            )
            c_is_saver = c_play & ((c_blk_shown > 0.0) | c_chan_frost_cap | (c_draw_var > 0.0) | card_exact_kill)

            # Bound card relative quality score (ChainsOfBinding)
            c_is_bound = c_play & (self._id_affl_bound > 0) & (raw[:, self._c_affl].long() == self._id_affl_bound)
            c_bound_score = (
                c_eff_cost * 8.0
                + c_blk_shown
                + c_tot_dmg
                + c_draw_var * 6.0
                + torch.where(c_is_basic, 0.0, 6.0)
                + torch.where(c_is_power, 12.0, 0.0)
            )

            # Hand-level maxes (6 cols) + mins (1 col) + sums (6 cols)
            c_play_atk = c_play & c_is_atk
            c_play_blk = c_play & c_gains_blk
            h_max_vals = torch.stack(
                [
                    torch.where(c_play_atk, c_tot_dmg, -1.0),
                    torch.where(c_play_blk, c_blk_shown, -1.0),
                    torch.where(c_play, c_eff_cost, -1.0),
                    torch.where(c_play & is_beam_cell, c_tot_dmg, -1.0),
                    torch.where(c_is_bound, c_bound_score, -1.0),
                ],
                dim=1,
            )
            h_max_b = torch.full((B + sink_b, 5), -1.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_play, b_tok, sink_b_rows).unsqueeze(1).expand(-1, 5),
                h_max_vals,
                reduce="amax",
                include_self=True,
            )[:B]
            h_max_atk_dmg_t = h_max_b[b_tok, 0]
            h_max_blk_t = h_max_b[b_tok, 1]
            h_max_cost_t = h_max_b[b_tok, 2]
            beam_cell_dmg_t = h_max_b[b_tok, 3]
            max_bound_score_t = h_max_b[b_tok, 4]

            min_saver_cost_b = torch.full((B + sink_b,), 99.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_is_saver, b_tok, sink_b_rows),
                torch.where(c_is_saver, c_eff_cost, 99.0),
                reduce="amin",
                include_self=True,
            )[:B]
            min_saver_cost_t = min_saver_cost_b[b_tok]

            h_sum_vals = torch.stack(
                [
                    (c_play & (~c_is_basic) & (~is_dead_zero_orb)).float(),
                    (c_play & is_compile).float(),
                    (c_play & c_adds_new_orb).float(),
                    (c_play & is_beam_cell).float(),
                    (c_play & (cs[:, _CC_IS_PRIORITY_DRAW] > 0.5)).float(),
                    (card_exact_kill & ((evoke_card_dmg > 0.0) | b_lethal_step)).float(),
                    c_is_bound.float(),
                ],
                dim=1,
            )
            h_sum_b = torch.zeros((B + sink_b, 7), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_play, b_tok, sink_b_rows), h_sum_vals
            )[:B]
            has_play_nonbasic_t = h_sum_b[b_tok, 0] > 0.5
            has_play_compile_t = h_sum_b[b_tok, 1] > 0.5
            has_play_new_orb_t = h_sum_b[b_tok, 2] > 0.5
            has_play_beam_t = h_sum_b[b_tok, 3] > 0.5
            has_play_pdraw_t = h_sum_b[b_tok, 4] > 0.5
            any_evoke_lethal_t = (h_sum_b[b_tok, 5] > 0.5) | tc6_ev_kill_t
            n_bound_play_t = h_sum_b[b_tok, 6]

            # Assemble all 32 Branch-1 features
            f_bulk_up_drop = torch.where(
                c_play & is_bulk_up & full_slots,
                1.0 + 0.25 * _symlog(last_orb_val_t),
                0.0,
            )
            c_low_filler = (
                (c_is_basic & has_play_nonbasic_t)
                | ((c_eff_cost <= 0.0) & (h_max_cost_t >= 1.0) & (~c_is_power) & (c_draw_var <= 1.5))
            )
            f_echo_waste = (echo_armed_t & c_play & (c_low_filler | is_dead_zero_orb)).float()
            f_axe_waste = (axe_t & c_play & (c_low_filler | is_dead_zero_orb)).float()
            f_pen_nib_waste = (
                pen_nib_t
                & c_play_atk
                & (c_is_0hit_atk | ((h_max_atk_dmg_t >= c_tot_dmg + 6.0) & (h_max_atk_dmg_t > 0.0)))
            ).float()
            f_pen_nib_rank = torch.where(
                pen_nib_t & c_play_atk & (h_max_atk_dmg_t > 0.0),
                (c_tot_dmg / h_max_atk_dmg_t.clamp_min(1.0)).clamp(0.0, 1.0),
                0.0,
            )
            f_vambrace_waste = (vambrace_t & c_play_blk & (h_max_blk_t >= c_blk_shown + 6.0)).float()
            f_vambrace_rank = torch.where(
                vambrace_t & c_play_blk & (h_max_blk_t > 0.0),
                (c_blk_shown / h_max_blk_t.clamp_min(1.0)).clamp(0.0, 1.0),
                0.0,
            )
            f_pw_4th = pocketwatch_t & c_play & (cards_p_t >= 2.5) & (cards_p_t <= 3.5)
            c_low_impact = c_is_basic | is_dead_zero_orb | is_helix_0hit | (
                (c_eff_cost <= 0.0) & (c_tot_dmg <= 8.0) & (c_blk_shown <= 6.0) & (c_draw_var <= 0.0) & (~c_is_power)
            )
            f_pw_4th_low = (f_pw_4th & c_low_impact).float()
            f_aow_break = (
                art_of_war_t & (atks_p_t <= 0.5) & c_play_atk & (c_tot_dmg <= 10.0) & (~card_exact_kill)
            ).float()
            f_eot_sym = torch.where(c_hand, _symlog(eot_dmg_t), 0.0)
            f_eot_short = torch.where(
                c_hand & has_foe_t & (eot_dmg_t > 0.0) & (min_ehp_t > eot_dmg_t) & ((min_ehp_t - eot_dmg_t) <= 12.0),
                ((min_ehp_t - eot_dmg_t) / 12.0).clamp(0.0, 1.0),
                0.0,
            )
            f_phase_kill = (card_exact_kill & adapt_atk_t).float()
            f_evoke_lethal_other = (c_play & any_evoke_lethal_t & (~card_exact_kill)).float()
            f_lethal_0blk = c_play & lethal_inc_t & (c_blk_shown <= 0.0) & (~c_chan_frost_cap) & (c_draw_var <= 0.0) & (~card_exact_kill)
            f_lethal_saver = (lethal_inc_t & c_is_saver).float()
            f_lethal_lockout = (f_lethal_0blk & (min_saver_cost_t < 50.0) & ((seat_en_t - c_eff_cost) < min_saver_cost_t - 0.5)).float()
            f_steam_warn = (
                c_play
                & any_steam_t
                & (c_is_atk | c_is_evoker | (evoke_card_dmg > 0.0))
                & (c_tot_dmg + evoke_card_dmg + eot_dmg_t >= steam_ehp_t)
                & ((seat_hp_t + seat_blk_t) < steam_dmg_t)
                & (~has_buffer_t)
            ).float()
            f_compile_before = (c_play & is_compile & (orb_cap_t > 0.5) & has_play_new_orb_t).float()
            f_chan_before_compile = (c_play & has_play_compile_t & c_adds_new_orb).float()
            f_big_before_beam = (
                c_play_atk & has_play_beam_t & unvuln_noart_t & (~is_beam_cell) & (c_tot_dmg > beam_cell_dmg_t)
            ).float()
            f_basic_before_draw = (c_play & c_is_basic & has_play_pdraw_t).float()
            f_wither_purge = torch.where(
                c_play & is_compact & (h_stat_cnt_t > 0.5),
                _symlog(h_stat_cnt_t * 4.0 + h_wither_eot_t),
                torch.where(
                    c_play & is_flak & (all_stat_cnt_t > 0.5),
                    _symlog(all_stat_cnt_t * 4.0 + h_wither_eot_t),
                    0.0,
                ),
            )
            wither_norm = (next_wither_t / 12.0).clamp(0.0, 2.0)
            f_wp1_anti_spam = torch.where(c_play & wp_one_t & c_low_impact, wither_norm, 0.0)
            f_wp1_cost = torch.where(c_play & wp_one_t, wither_norm, 0.0)
            f_enrage_skill = torch.where(c_play & c_is_skill & (enrage_max_t > 0.5), (enrage_max_t / 3.0).clamp(0.0, 2.0), 0.0)
            f_laga_wake = (c_play_atk & asleep_plat_t & (c_tot_dmg > laga_blk_t)).float()
            f_bound_rank = torch.where(
                c_is_bound & (n_bound_play_t >= 1.5) & (max_bound_score_t > 0.0),
                (c_bound_score / max_bound_score_t.clamp_min(1.0)).clamp(0.0, 1.0),
                0.0,
            )
            f_bound_subopt = (c_is_bound & (n_bound_play_t >= 1.5) & (c_bound_score < max_bound_score_t - 3.0)).float()

            hand_m = torch.stack(
                [
                    is_dead_zero_orb.float(),     # 0
                    f_bulk_up_drop,               # 1
                    f_echo_waste,                 # 2
                    f_axe_waste,                  # 3
                    f_pen_nib_waste,              # 4
                    f_pen_nib_rank,               # 5
                    f_vambrace_waste,             # 6
                    f_vambrace_rank,              # 7
                    is_helix_0hit.float(),        # 8
                    f_pw_4th.float(),             # 9
                    f_pw_4th_low,                 # 10
                    f_aow_break,                  # 11
                    f_eot_sym,                    # 12
                    f_eot_short,                  # 13
                    card_exact_kill.float(),      # 14
                    f_phase_kill,                 # 15
                    f_evoke_lethal_other,         # 16
                    f_lethal_0blk.float(),        # 17
                    f_lethal_saver,               # 18
                    f_lethal_lockout,             # 19
                    f_steam_warn,                 # 20
                    f_compile_before,             # 21
                    f_chan_before_compile,        # 22
                    f_big_before_beam,            # 23
                    f_basic_before_draw,          # 24
                    f_wither_purge,               # 25
                    f_wp1_anti_spam,              # 26
                    f_wp1_cost,                   # 27
                    f_enrage_skill,               # 28
                    f_laga_wake,                  # 29
                    f_bound_rank,                 # 30
                    f_bound_subopt,               # 31
                ],
                dim=1,
            ) * c_hand.float().unsqueeze(1)

            hand_active_m = c_hand & (hand_m.abs().sum(dim=1) > 0.0)
            hand_feats = torch.zeros((BT + sink_bt, DD_HAND_NUMS), device=dev, dtype=torch.float32).index_add(
                0, torch.where(hand_active_m, dest_safe, sink_bt_rows), hand_m
            )[:BT].to(dtype)
            hand_mask = torch.zeros(BT + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(hand_active_m, dest_safe, sink_bt_rows), hand_active_m.float()
            )[:BT].clamp(0.0, 1.0).to(dtype)

            # ================= BRANCH 2: Ent.POTION (12 dims) =================
            p_own = (
                is_tok
                & (types == int(Ent.POTION))
                & (raw[:, self._pt_zone] == int(ItemZone.OWNED))
                & (raw[:, self._pt_seat].long() == act_seat_t)
            )
            p_use = p_own & in_combat_t & ((raw[:, self._pt_flags] & int(PotionFlag.USABLE)) != 0)
            pid = torch.where(p_own, raw[:, self._pt_id].long(), 0).clamp(0, self._n_pot_rows - 1)
            ps = self._pot_tbl[pid]

            p_deb_art = ps[:, _PC_IS_DEBUFF_ART] > 0.5
            p_boss_sc = ps[:, _PC_IS_BOSS_SCALING] > 0.5
            p_shack = ps[:, _PC_IS_SHACKLING] > 0.5
            p_demise = ps[:, _PC_IS_POWDERED_DEMISE] > 0.5
            p_foul = ps[:, _PC_IS_FOUL] > 0.5
            p_def = ps[:, _PC_IS_DEF_SAVE] > 0.5
            p_stier = ps[:, _PC_IS_S_TIER] > 0.5

            is_safe_hallway = (
                in_combat_t
                & (~is_boss_t)
                & (~is_elite_t)
                & (~lethal_inc_t)
                & (unblk_inc_t <= 0.20 * seat_hp_t)
                & (seat_hp_t >= 0.45 * seat_maxhp_t)
            )
            pot_m = torch.stack(
                [
                    (p_use & p_deb_art & all_art_t).float(),                                         # 0: debuff blocked by all Art
                    (p_use & p_demise & any_art_t).float(),                                          # 1: PowderedDemise vs Art
                    (p_use & p_shack & (max_hits_t >= 2.5) & (~all_art_t)).float(),                  # 2: Shackling vs >=3-hit
                    torch.where(p_use & p_shack & (~all_art_t), _symlog(7.0 * tot_hits_t), 0.0),     # 3: Shackling dmg prevented
                    (p_use & p_shack & (~all_art_t) & lethal_inc_t & (tot_hits_t >= 1.5)).float(),   # 4: Shackling lethal save
                    (p_use & p_def & lethal_inc_t & (~(p_deb_art & all_art_t))).float(),             # 5: Def potion lethal save
                    (p_use & p_boss_sc & is_safe_hallway).float(),                                   # 6: Boss scaling wasted in safe hallway
                    (p_use & p_boss_sc & is_boss_t).float(),                                         # 7: Boss scaling in boss fight
                    (p_own & p_foul & no_shop_t).float(),                                            # 8: FoulPotion no shop ahead
                    (p_own & p_foul & in_combat_t).float(),                                          # 9: FoulPotion combat self-dmg warn
                    (p_own & p_stier).float(),                                                       # 10: S-tier potion value
                    torch.where(
                        p_use & is_final_b_t,
                        1.0,
                        torch.where(p_use & is_act3_b1_t & (~lethal_inc_t), -0.5, 0.0),
                    ),                                                                               # 11: F49 vs F48
                ],
                dim=1,
            ) * p_own.float().unsqueeze(1)

            pot_active_m = p_own & (pot_m.abs().sum(dim=1) > 0.0)
            pot_feats = torch.zeros((BT + sink_bt, DD_POT_NUMS), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pot_active_m, dest_safe, sink_bt_rows), pot_m
            )[:BT].to(dtype)
            pot_mask = torch.zeros(BT + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(pot_active_m, dest_safe, sink_bt_rows), pot_active_m.float()
            )[:BT].clamp(0.0, 1.0).to(dtype)

            # ================= BRANCH 3: Ent.CREATURE (8 dims) =================
            is_e_row = is_tok & in_combat_t & (types == int(Ent.CREATURE)) & (tok_aux[dest_safe, _TA_CRE_ALIVE_ENEMY] > 0.5)
            cr_model = raw[:, self._cr_model].long()
            cr_ehp = (raw[:, self._cr_hp].float() + raw[:, self._cr_blk].float().clamp_min(0.0)).clamp_min(1.0)
            c_art = tok_aux[dest_safe, _TA_CRE_ART]
            c_adap = tok_aux[dest_safe, _TA_CRE_ADAPTABLE]
            c_steam = tok_aux[dest_safe, _TA_CRE_STEAM_AMT]
            c_asl = tok_aux[dest_safe, _TA_CRE_ASLEEP]
            c_plat = tok_aux[dest_safe, _TA_CRE_PLATING]
            c_inc = tok_aux[dest_safe, _TA_CRE_INC]

            is_test = is_e_row & (self._id_mon_test_subj > 0) & (cr_model == (self._cr_enemy_off + self._id_mon_test_subj))
            is_queen = is_e_row & (self._id_mon_queen > 0) & (cr_model == (self._cr_enemy_off + self._id_mon_queen))
            is_amalg = is_e_row & (self._id_mon_amalgam > 0) & (cr_model == (self._cr_enemy_off + self._id_mon_amalgam))
            is_laga = is_e_row & (self._id_mon_lagavulin > 0) & (cr_model == (self._cr_enemy_off + self._id_mon_lagavulin))

            eot_kills_foe = is_e_row & (
                ((n_foes_t <= 1.5) & (eot_dmg_t > 0.0) & (eot_dmg_t >= cr_ehp))
                | ((eot_aoe_t > 0.0) & (eot_aoe_t >= cr_ehp))
            )
            eot_ref = torch.where(n_foes_t <= 1.5, eot_dmg_t, eot_aoe_t)
            eot_short_foe = torch.where(
                is_e_row & (eot_ref > 0.0) & (cr_ehp > eot_ref) & ((cr_ehp - eot_ref) <= 12.0),
                ((cr_ehp - eot_ref) / 12.0).clamp(0.0, 1.0),
                0.0,
            )

            cre_m = torch.stack(
                [
                    (is_e_row & ((c_adap > 0.5) | is_test) & (c_inc > 0.0)).float(),    # 0: Adaptable phase kill cancels atk
                    is_queen.float(),                                                    # 1: Queen instant-win
                    (is_amalg & queen_alive_t).float(),                                  # 2: Amalgam death enrages Queen
                    torch.where(is_e_row & (c_steam > 0.5), _symlog(c_steam), 0.0),      # 3: SteamEruption DeathBlow dmg
                    (is_laga & ((c_asl > 0.5) | (c_plat >= 12.0))).float(),              # 4: Lagavulin asleep/Plating>=12
                    (is_e_row & (c_art > 0.5) & has_deb_pot_t).float(),                  # 5: Artifact blocks debuff potion
                    eot_kills_foe.float(),                                               # 6: Exact EOT passive kill
                    eot_short_foe,                                                       # 7: Exact EOT short-of-kill gap
                ],
                dim=1,
            ) * is_e_row.float().unsqueeze(1)

            cre_active_m = is_e_row & (cre_m.abs().sum(dim=1) > 0.0)
            cre_feats = torch.zeros((BT + sink_bt, DD_CRE_NUMS), device=dev, dtype=torch.float32).index_add(
                0, torch.where(cre_active_m, dest_safe, sink_bt_rows), cre_m
            )[:BT].to(dtype)
            cre_mask = torch.zeros(BT + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(cre_active_m, dest_safe, sink_bt_rows), cre_active_m.float()
            )[:BT].clamp(0.0, 1.0).to(dtype)

        return hand_feats, hand_mask, pot_feats, pot_mask, cre_feats, cre_mask

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        T: int,
        BT: int,
        B: int,
        *,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init Hand / Potion / Creature residuals onto ``P_tok`` (``(BT, d)``)."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is None:
            ctx_b, tok_aux_bt = self.extract_context(types, raw, rel, dest, B, T)
            pre_feats = self.extract_branch_features(types, raw, dest, ctx_b, tok_aux_bt, B, T, dtype)
        h_feats, h_mask, p_feats, p_mask, c_feats, c_mask = pre_feats

        p_dt = P_tok.dtype
        dh = self.hand_out(F.gelu(self.hand_in(self.hand_ln(h_feats)), approximate="tanh")).to(p_dt) * h_mask.to(p_dt).unsqueeze(-1)
        dp = self.pot_out(F.gelu(self.pot_in(self.pot_ln(p_feats)), approximate="tanh")).to(p_dt) * p_mask.to(p_dt).unsqueeze(-1)
        dc = self.cre_out(F.gelu(self.cre_in(self.cre_ln(c_feats)), approximate="tanh")).to(p_dt) * c_mask.to(p_dt).unsqueeze(-1)
        return P_tok + dh + dp + dc
