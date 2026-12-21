"""Zero-initialized pure-Python Combat Tactical v2 Module (``model.combat_tactical_v2 = True``).

Pure-Python, 100% public-information residual module (ZERO C# / Host / Protocol / Tokenizer wire-format
changes; legacy ``RelicMech`` / ``ClassMech`` / ``TacticalMech`` / ``FoolMech`` / ``CrystalMech`` /
``ClassDeckMech`` untouched) closing verified Wave-1 combat & double-boss tactical blind spots:

1. **Per-Card Combat Tactical Features (``card_in: 24 -> d_model``, onto ``Ent.CARD`` hand cards)**:
   - X-Cost Effective-X: ``is_x_card``, ``eff_X / 5.0`` (Energy/Star + ``2*ChemicalX`` + ``1*(upg &
     {MALAISE, CASCADE, TEMPEST, MULTI_CAST})``), ``is_zero_effect_x``, ``is_zero_effect_x_retain_or_exhaust``,
     ``eff_x_total_dmg`` (with ``HEAVENLY_DRILL`` ``eff_X >= 4`` doubling), ``has_zero_x_trigger_synergy``,
     and ``has_zero_x_punisher`` (incl. ``PEN_NIB ctr==9``, ``VIGOR``, ``VELVET_CHOKER``, ``SLOTH``,
     **Aeonglass ``WITHERING_PRESENCE == 1``**, enemy ``ENRAGE`` / ``THORNS`` / ``VITAL_SPARK`` / ``PERSONAL_HIVE``).
   - Hand-10 overflow: ``clamp((hand_count - 1 + card_draw_var) - 10, 0, 5) / 5.0``.
   - Doubler / armed-waste max-in-hand: ``is_max_block_for_doubler`` (``VAMBRACE`` / ``PAELS_LEGION``
     armed ``Active``), ``is_max_dmg_for_pen_nib`` (``PEN_NIB ctr==9``), ``echo_or_burst_armed_is_low_val``.
   - In-hand ordering & sequencing: setup-before-payoff (Vuln w/ playable Attack, Weak w/ attacking
     un-Weak enemy, Str/Dex/Focus/Accuracy/Envenom/AfterImage/Shadowmeld w/ matching payoff, low-dmg
     multi-hit/stripper vs ``SLIPPERY`` / ``ARTIFACT``), ``is_basic_with_playable_draw_in_hand``,
     ``turbo_excess_energy_warn``, ``helix_drill_zero_spent``, ``skill_vs_enrage``, ``eot_hand_dmg_card``,
     and ``sleeping_boss_free_setup``.

2. **Per-Potion Live Combat Utility Crosses (``potion_in: 16 -> d_model``, onto ``Ent.POTION`` usable owned)**:
   - ``pot_blk_covers_loss``, ``pot_blk_ratio``, ``pot_saves_lethal``, ``pot_kills_any_attacker``,
     ``buff_pot_wasted_timing``, ``pot_accelerant_overkill``, ``pot_relic_free_refill``,
     ``pot_belt_buckle_last``, ``pot_reptile_trinket_attacks``, **``is_act3_boss1_of_2`` &
     ``is_act3_boss1_of_2 * potions_remaining_after_drink_norm``**, ``is_final_boss_of_run``,
     ``draw_pot_overflow``, ``energy_pot_unneeded``, ``debuff_pot_blocked_by_artifact``, ``survival_urgency``.

3. **Per-Enemy Tactical State (``creature_in: 10 -> d_model``, onto ``Ent.CREATURE`` living enemies)**:
   - ``foe_slippery_norm = clamp(slippery / 9.0, 0, 2)``, ``foe_explosive_lethal_warn``
     (``explosive > 0 & explosive > player_block``), ``foe_enrage_active``, ``foe_asleep_active``,
     ``foe_already_weak``, ``foe_has_artifact``, ``foe_already_vuln``, ``foe_intangible_active``,
     ``foe_hardened_shell_norm``, ``foe_poison_lethal``.

4. **Combat-Wide Tactical Globals (``global_in`` & ``global_post: 20 -> d_model``, onto ``Ent.GLOBAL``)**:
   - **Double-Boss F48/F49 pacing**: ``is_act3_boss1_with_second_boss_ahead``, ``is_final_boss_of_run``,
     ``boss1_hp_buffer_margin``, ``boss1 * held_pots``, ``final_boss * held_pots``.
   - **Hand EOT Status Damage with exact Aeonglass ``WP_LEFT == 1`` protection**: ``hand_eot_status_dmg / 30.0``,
     ``hand_eot_unblocked_deficit``, ``aeonglass_wp_left_norm``, ``aeonglass_wp_is_one``,
     ``eot_unblocked_safe_to_play = (hand_eot_unblocked_deficit > 0) & (aeonglass_wp_is_one == 0)``.
   - **Dread T1 Cliff & Combat Context**: ``dread_t1_cliff_active``, ``held_usable_potions_norm``,
     ``any_zero_eff_x``, ``any_armed_doubler``, playable atk/blk counts, hand space, enemy hazard flags.

Design guarantees:
  - Exact ``0.0`` Step-0 forward parity (bit-exact on CPU & CUDA in fp32 and bf16).
  - Static tensor shapes, zero ``.item()``, zero host-device syncs, zero data-dependent Python branches
    inside ``forward()`` (``torch.compile(fullgraph=True)`` and CUDA ``GraphRunner`` bf16 safe).
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .relic_mech import (
    S_BLOCK,
    S_CARDS_P,
    S_ENERGY,
    S_HAND,
    S_HP,
    S_MAXHP,
    S_STARS,
    MechShared,
    MechSlots,
    build_mech_shared,
)
from .schema import (
    CardCol,
    CostFlag,
    CreatureCol,
    FoeCol,
    FoeFlag,
    G,
    HandFlag,
    ItemZone,
    Kind,
    PotionCol,
    PowerCol,
    RelicCol,
    SeatCol,
    TurnCol,
    TurnFlag,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

# --------------------------------------------------------------------------- keyword bit positions
# schema.py:534 — CARDS.keyword_bits bit (k-1) = CardKeyword k, k = 1..7
EXHAUST_KEYWORD_BIT = 1 << 0  # CardKeyword.Exhaust == 1
RETAIN_KEYWORD_BIT = 1 << 4   # CardKeyword.Retain == 5

# --------------------------------------------------------------------------- feature dimensions & indices

CT2_CARD_DIM = 24
CT2_POTION_DIM = 16
CT2_CREATURE_DIM = 10
CT2_GLOBAL_DIM = 20

# Ent.CARD channels (24)
CT2_C_IS_X_CARD = 0
CT2_C_EFF_X_NORM = 1
CT2_C_ZERO_EFF_X = 2
CT2_C_ZERO_EFF_X_RETAIN_EXH = 3
CT2_C_EFF_X_TOTAL_DMG = 4
CT2_C_ZERO_X_TRIGGER_SYN = 5
CT2_C_ZERO_X_PUNISHER = 6
CT2_C_HAND_OVERFLOW = 7
CT2_C_MAX_BLK_DOUBLER = 8
CT2_C_MAX_DMG_PEN_NIB = 9
CT2_C_DOUBLE_PLAY_LOW_VAL = 10
CT2_C_SETUP_VULN_BEFORE_ATK = 11
CT2_C_SETUP_WEAK_BEFORE_ATK = 12
CT2_C_SETUP_BUFF_BEFORE_PAYOFF = 13
CT2_C_STRIP_SLIPPERY_OR_ART = 14
CT2_C_BASIC_WITH_PLAYABLE_DRAW = 15
CT2_C_TURBO_EXCESS_ENERGY = 16
CT2_C_HELIX_DRILL_ZERO_SPENT = 17
CT2_C_SKILL_VS_ENRAGE = 18
CT2_C_EOT_HAND_DMG_CARD = 19
CT2_C_SLEEPING_FREE_SETUP = 20
CT2_C_IS_PLAYABLE_ATK = 21
CT2_C_IS_PLAYABLE_BLK = 22
CT2_C_IS_SETUP_ANY = 23

# Ent.POTION channels (16)
CT2_P_BLK_COVERS_LOSS = 0
CT2_P_BLK_RATIO = 1
CT2_P_SAVES_LETHAL = 2
CT2_P_KILLS_ATTACKER = 3
CT2_P_BUFF_WASTED_TIMING = 4
CT2_P_POISON_OVERKILL = 5
CT2_P_RELIC_FREE_REFILL = 6
CT2_P_BELT_BUCKLE_LAST = 7
CT2_P_REPTILE_TRINKET_ATKS = 8
CT2_P_BOSS1_OF_2 = 9
CT2_P_BOSS1_REM_AFTER = 10
CT2_P_FINAL_BOSS = 11
CT2_P_DRAW_OVERFLOW = 12
CT2_P_ENERGY_UNNEEDED = 13
CT2_P_DEBUFF_VS_ARTIFACT = 14
CT2_P_SURVIVAL_URGENCY = 15

# Ent.CREATURE channels (10)
CT2_E_SLIPPERY_NORM = 0
CT2_E_EXPLOSIVE_LETHAL_WARN = 1
CT2_E_ENRAGE_ACTIVE = 2
CT2_E_ASLEEP_ACTIVE = 3
CT2_E_ALREADY_WEAK = 4
CT2_E_HAS_ARTIFACT = 5
CT2_E_ALREADY_VULN = 6
CT2_E_INTANGIBLE_ACTIVE = 7
CT2_E_HARDENED_SHELL = 8
CT2_E_POISON_LETHAL = 9

# Ent.GLOBAL channels (20)
CT2_G_ACT3_BOSS1_AHEAD = 0
CT2_G_FINAL_BOSS = 1
CT2_G_BOSS1_HP_BUFFER = 2
CT2_G_HAND_EOT_STATUS_DMG = 3
CT2_G_HAND_EOT_UNBLOCKED_DEFICIT = 4
CT2_G_AEONGLASS_WP_LEFT_NORM = 5
CT2_G_AEONGLASS_WP_IS_ONE = 6
CT2_G_EOT_UNBLOCKED_SAFE_TO_PLAY = 7
CT2_G_DREAD_T1_CLIFF = 8
CT2_G_HELD_USABLE_POTS_NORM = 9
CT2_G_BOSS1_X_POTS = 10
CT2_G_FINAL_BOSS_X_POTS = 11
CT2_G_ANY_ZERO_EFF_X = 12
CT2_G_ANY_ARMED_DOUBLER = 13
CT2_G_PLAYABLE_ATKS_NORM = 14
CT2_G_PLAYABLE_BLKS_NORM = 15
CT2_G_HAND_SPACE_NORM = 16
CT2_G_ANY_FOE_EXPLOSIVE_WARN = 17
CT2_G_ANY_FOE_SLIPPERY = 18
CT2_G_ANY_FOE_ENRAGE_OR_ASLEEP = 19

# --------------------------------------------------------------------------- static card / potion sets

_X_PLUS1_ON_UPGRADE: frozenset[str] = frozenset({"MALAISE", "CASCADE", "TEMPEST", "MULTI_CAST"})
_X_RETAIN_OR_EXHAUST_NAMES: frozenset[str] = frozenset({"ERADICATE", "DIRGE", "MALAISE"})
_EOT_STATUS_DMG_CARDS: dict[str, tuple[float, float]] = {
    # (u0_dmg, u1_dmg)
    "WITHER": (3.0, 3.0),
    "BURN": (2.0, 4.0),
    "INFECTION": (3.0, 3.0),
    "DECAY": (2.0, 2.0),
    "TOXIC": (5.0, 5.0),
    "BAD_LUCK": (13.0, 13.0),
    "BECKON": (6.0, 6.0),
}
_SETUP_ATK_BUFF_CARDS: frozenset[str] = frozenset({
    "ACCURACY", "ENVENOM", "INFLAME", "SPOT_WEAKNESS", "LIMIT_BREAK", "FLEX", "DEMON_FORM",
    "ONE_TWO_PUNCH", "DOUBLE_TAP", "PHANTASMAL_KILLER", "PHANTOM_BLADES", "RAGE", "ARCHERY",
    "HONING", "NOCK", "CHO_READY", "BRACE", "REAPER_FORM",
})
_SETUP_BLK_BUFF_CARDS: frozenset[str] = frozenset({
    "FOOTWORK", "AFTERIMAGE", "SHADOWMELD", "FEEL_NO_PAIN", "BARRICADE", "JUGGERNAUT",
    "BLUR", "CRIMSON_MANTLE", "PLATING", "SHROUD",
})
_SETUP_FOCUS_CARDS: frozenset[str] = frozenset({
    "DEFRAGMENT", "HOTFIX", "BIASED_COGNITION", "SYNCHRONIZE", "FOCUSED_STRIKE",
})
_ORB_EVOKE_PAYOFF_CARDS: frozenset[str] = frozenset({
    "DUALCAST", "MULTI_CAST", "QUADCAST", "BARRAGE", "COMPILE_DRIVER", "SHATTER",
    "LOOP", "DARKNESS", "GLACIER", "COOLHEADED", "ZAP", "BALL_LIGHTNING", "COLD_SNAP",
    "TEMPEST", "RAINBOW", "REFRACT", "ICE_LANCE", "HAILSTORM", "VOLTAIC",
})
_LOW_DMG_MULTIHIT_OR_STRIP_CARDS: frozenset[str] = frozenset({
    "SHIV", "BLADE_DANCE", "DAGGER_SPRAY", "RIDDLE_WITH_HOLES", "SWORD_BOOMERANG",
    "PUMMEL", "TWIN_STRIKE", "BARRAGE", "RIP_AND_TEAR", "REFRACT", "TWIN_SHOT",
    "RAIN_SHOT", "BEAM_CELL", "GO_FOR_THE_EYES", "NEUTRALIZE", "TRIP", "BLIND",
    "SUCKER_PUNCH", "FLICK_FLACK", "CLOAK_AND_DAGGER", "FAN_OF_KNIVES", "INFINITE_BLADES",
})
_HIGH_VAL_DEBUFF_CARDS: frozenset[str] = frozenset({
    "MALAISE", "BOUNCING_FLASK", "DEADLY_POISON", "CORROSIVE_WAVE", "NOXIOUS_FUMES",
    "CRIPPLING_CLOUD", "PIERCING_WAIL", "TERROR", "SHOCKWAVE", "UPPERCUT", "BASH",
    "SCOURGE", "OBLIVION", "PUTREFY", "DEBILITATE", "EXPOSE", "CONQUEROR", "SNAKEBITE",
    "BUBBLE_BUBBLE", "DEATHBRINGER",
})
_SLEEP_FREE_SETUP_CARDS: frozenset[str] = frozenset({
    "GLACIER", "COOLHEADED", "CHILL", "DEFRAGMENT", "CAPACITOR", "ECHO_FORM", "LOOP",
    "CREATIVE_AI", "MACHINE_LEARNING", "WELL_LAID_PLANS", "FOOTWORK", "NOXIOUS_FUMES",
    "AFTERIMAGE", "INFLAME", "DEMON_FORM", "BARRICADE", "CORRUPTION", "DARK_EMBRACE",
    "FEEL_NO_PAIN", "BUFFER", "SUBROUTINE", "STORM", "BIASED_COGNITION", "DARKNESS",
    "FUSION", "RAINBOW", "SPINNER", "SMOKESTACK", "TRASH_TO_TREASURE",
})
_SHIV_CARDS: frozenset[str] = frozenset({
    "SHIV", "BLADE_DANCE", "CLOAK_AND_DAGGER", "INFINITE_BLADES", "STORM_OF_STEEL",
    "FAN_OF_KNIVES", "LEADING_STRIKE", "BLADE_SYMPHONY", "HIDDEN_DAGGERS",
})

# Static potion categories (names verified against v0.114.0 catalog.json)
_POT_DEFENSIVE_LETHAL_SAVE: frozenset[str] = frozenset({
    "BLOCK_POTION", "SHIP_IN_A_BOTTLE", "FORTIFIER", "HEART_OF_IRON", "GHOST_IN_A_JAR",
    "LUCKY_TONIC", "WEAK_POTION", "POTION_OF_BINDING", "SHACKLING_POTION", "BEETLE_JUICE",
    "DEXTERITY_POTION", "SPEED_POTION", "BLOOD_POTION", "AMBERGRIS", "REGEN_POTION",
    "FRUIT_JUICE", "FYSH_OIL",
})
_POT_DIRECT_DMG: frozenset[str] = frozenset({
    "FIRE_POTION", "EXPLOSIVE_AMPOULE", "POTION_SHAPED_ROCK", "FOUL_POTION",
})
_POT_ATK_BUFF_OR_VULN: frozenset[str] = frozenset({
    "FLEX_POTION", "STRENGTH_POTION", "VULNERABLE_POTION", "ATTACK_POTION",
    "GIGANTIFICATION_POTION", "PRECISION_POTION", "SOLDIERS_STEW",
})
_POT_POISON_OR_DOOM: frozenset[str] = frozenset({
    "POISON_POTION", "POTION_OF_DOOM", "POWDERED_DEMISE",
})
_POT_DRAW: frozenset[str] = frozenset({
    "SWIFT_POTION", "SNECKO_OIL", "CLARITY", "BOTTLED_POTENTIAL", "CURE_ALL", "GLOWWATER_POTION",
})
_POT_ENERGY: frozenset[str] = frozenset({
    "ENERGY_POTION", "RADIANT_TINCTURE",
})
_POT_DEBUFF_ENEMY: frozenset[str] = frozenset({
    "POISON_POTION", "VULNERABLE_POTION", "WEAK_POTION", "POTION_OF_BINDING",
    "SHACKLING_POTION", "BEETLE_JUICE", "POTION_OF_DOOM", "POWDERED_DEMISE",
})

# Static card descriptor indices (19 cols)
_SC_IS_ATK = 0
_SC_IS_SKILL = 1
_SC_IS_POWER = 2
_SC_IS_BASIC = 3
_SC_GAINS_BLK = 4
_SC_IS_X_EN = 5
_SC_IS_X_STAR = 6
_SC_X_PLUS1_UPG = 7
_SC_RETAIN_OR_EXH = 8
_SC_DRAW_U0 = 9
_SC_DRAW_U1 = 10
_SC_EOT_DMG_U0 = 11
_SC_EOT_DMG_U1 = 12
_SC_APPLIES_VULN = 13
_SC_APPLIES_WEAK = 14
_SC_SETUP_ATK = 15
_SC_SETUP_BLK = 16
_SC_SETUP_FOCUS = 17
_SC_ORB_PAYOFF = 18
_SC_STRIP_MULTI = 19
_SC_HIGH_DEBUFF = 20
_SC_SLEEP_SETUP = 21
_SC_IS_SHIV = 22
_SC_IS_EXHAUST_STATIC = 23
_SC_BASE_DMG = 24
_SC_BASE_BLK = 25
_N_STATIC_CARD = 26

# Static potion descriptor indices (11 cols)
_SP_BLK_BASE = 0
_SP_DMG_BASE = 1
_SP_DRAW_BASE = 2
_SP_IS_FORTIFIER = 3
_SP_IS_HEART_OF_IRON = 4
_SP_IS_DEF_SAVE = 5
_SP_IS_ATK_BUFF = 6
_SP_IS_POISON_DOOM = 7
_SP_IS_DRAW = 8
_SP_IS_ENERGY = 9
_SP_IS_DEBUFF = 10
_N_STATIC_POTION = 11


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _var_base(rec: Mapping[str, Any], key: str) -> float:
    vs = rec.get("vars")
    if isinstance(vs, Mapping) and key in vs:
        entry = vs[key]
        if isinstance(entry, Mapping):
            val = entry.get("base", 0.0)
            return float(val) if isinstance(val, (int, float)) else 0.0
        if isinstance(entry, (int, float)):
            return float(entry)
    return 0.0


def build_combat_tactical_card_table(
    n_card_rows: int,
    vocab: Vocab | None,
    catalog: Catalog | None,
) -> Tensor:
    """Deterministically build ``(n_card_rows, _N_STATIC_CARD)`` float32 static card descriptors."""
    tbl = np.zeros((n_card_rows, _N_STATIC_CARD), dtype=np.float32)
    if vocab is None or "card" not in vocab.categories:
        return torch.from_numpy(tbl)
    entries = vocab["card"].entries
    for cid, raw_name in enumerate(entries):
        if cid < 2 or cid >= n_card_rows:
            continue
        nm = raw_name.upper()
        r0 = catalog.entry("card", cid, 0) if catalog is not None else None
        r1 = catalog.entry("card", cid, 1) if catalog is not None else None
        if r0 is not None:
            ctype = str(r0.get("type") or "")
            rarity = str(r0.get("rarity") or "")
            kws = {str(k) for k in (r0.get("keywords") or ())}
            text_l = str(r0.get("text") or "").lower()
            vns = set((r0.get("vars") or {}).keys()) if isinstance(r0.get("vars"), Mapping) else set()
            is_atk = ctype == "Attack"
            is_skill = ctype == "Skill"
            is_power = ctype == "Power"
            is_basic = bool(r0.get("is_basic_strike_or_defend", False)) or (
                rarity == "Basic" and (nm.startswith("STRIKE_") or nm.startswith("DEFEND_"))
            )
            gains_blk = bool(r0.get("gains_block", False)) or ("Block" in vns)
            is_x_en = bool(r0.get("costs_x", False))
            is_x_star = bool(r0.get("star_x", False))
            has_exh = "Exhaust" in kws
            has_ret = "Retain" in kws
            # Draw / hand-add card count (covers Acrobatics/Backflip/Prepared/Adrenaline/Expertise/Blade Dance/etc.)
            c_u0 = _var_base(r0, "Cards")
            c_u1 = _var_base(r1, "Cards") if r1 is not None else c_u0
            is_hand_adder = (
                ("draw" in text_l)
                or ("into your [gold]hand" in text_l)
                or ("into your hand" in text_l)
                or nm in ("BLADE_DANCE", "CLOAK_AND_DAGGER", "ACROBATICS", "BACKFLIP", "PREPARED",
                          "ADRENALINE", "EXPERTISE", "COOLHEADED", "SKIM", "OVERCLOCK")
            )
            if is_hand_adder and c_u0 > 0.0 and ctype not in ("Status", "Curse"):
                tbl[cid, _SC_DRAW_U0] = c_u0
                tbl[cid, _SC_DRAW_U1] = c_u1 if c_u1 > 0.0 else c_u0
            elif nm == "COMPILE_DRIVER":
                tbl[cid, _SC_DRAW_U0] = 1.0
                tbl[cid, _SC_DRAW_U1] = 1.0
            tbl[cid, _SC_BASE_DMG] = _var_base(r0, "Damage")
            tbl[cid, _SC_BASE_BLK] = _var_base(r0, "Block")
            if ctype not in ("Status", "Curse"):
                if "VulnerablePower" in vns:
                    tbl[cid, _SC_APPLIES_VULN] = 1.0
                if "WeakPower" in vns:
                    tbl[cid, _SC_APPLIES_WEAK] = 1.0
                if "HitCount" in vns or "Repeat" in vns:
                    tbl[cid, _SC_STRIP_MULTI] = 1.0
        else:
            is_atk = nm in ("ERADICATE", "HEAVENLY_DRILL", "SKEWER", "WHIRLWIND", "VOLLEY",
                            "REPEAT_SHOT", "STARDUST", "HELIX_DRILL", "BEAM_CELL", "BASH") or nm.startswith("STRIKE_")
            is_skill = nm in ("MALAISE", "CASCADE", "TEMPEST", "MULTI_CAST", "DIRGE", "BRACE",
                              "TURBO", "ACROBATICS", "BACKFLIP", "PREPARED", "ADRENALINE",
                              "EXPERTISE", "BLADE_DANCE", "GLACIER", "COOLHEADED", "SKIM",
                              "OVERCLOCK", "DUALCAST", "BURST", "SHADOWMELD", "HOTFIX") or nm.startswith("DEFEND_")
            is_power = nm in ("ECHO_FORM", "DEFRAGMENT", "BIASED_COGNITION", "AFTERIMAGE",
                              "ACCURACY", "ENVENOM", "INFLAME", "FOOTWORK")
            is_basic = nm.startswith("STRIKE_") or nm.startswith("DEFEND_")
            gains_blk = nm.startswith("DEFEND_") or nm in ("BACKFLIP", "GLACIER", "CLOAK_AND_DAGGER")
            is_x_en = nm in ("BRACE", "CASCADE", "DIRGE", "ERADICATE", "HEAVENLY_DRILL",
                             "MALAISE", "MULTI_CAST", "REPEAT_SHOT", "SKEWER", "TEMPEST",
                             "VOLLEY", "WHIRLWIND")
            is_x_star = nm == "STARDUST"
            has_exh = nm in ("MALAISE", "DIRGE", "ADRENALINE")
            has_ret = nm == "ERADICATE"
            if nm in ("ACROBATICS", "SKIM"):
                tbl[cid, _SC_DRAW_U0], tbl[cid, _SC_DRAW_U1] = 3.0, 4.0
            elif nm in ("BACKFLIP", "ADRENALINE"):
                tbl[cid, _SC_DRAW_U0], tbl[cid, _SC_DRAW_U1] = 2.0, 2.0
            elif nm in ("OVERCLOCK", "EXPERTISE"):
                tbl[cid, _SC_DRAW_U0], tbl[cid, _SC_DRAW_U1] = 2.0, 3.0
            elif nm in ("PREPARED", "COOLHEADED"):
                tbl[cid, _SC_DRAW_U0], tbl[cid, _SC_DRAW_U1] = 1.0, 2.0
            elif nm == "BLADE_DANCE":
                tbl[cid, _SC_DRAW_U0], tbl[cid, _SC_DRAW_U1] = 3.0, 4.0
            if nm in ("BASH", "BEAM_CELL"):
                tbl[cid, _SC_APPLIES_VULN] = 1.0
            if nm in ("NEUTRALIZE", "GO_FOR_THE_EYES"):
                tbl[cid, _SC_APPLIES_WEAK] = 1.0

        tbl[cid, _SC_IS_ATK] = float(is_atk)
        tbl[cid, _SC_IS_SKILL] = float(is_skill)
        tbl[cid, _SC_IS_POWER] = float(is_power)
        tbl[cid, _SC_IS_BASIC] = float(is_basic)
        tbl[cid, _SC_GAINS_BLK] = float(gains_blk)
        tbl[cid, _SC_IS_X_EN] = float(is_x_en)
        tbl[cid, _SC_IS_X_STAR] = float(is_x_star)
        if nm in _X_PLUS1_ON_UPGRADE:
            tbl[cid, _SC_X_PLUS1_UPG] = 1.0
        if has_exh or has_ret or nm in _X_RETAIN_OR_EXHAUST_NAMES:
            tbl[cid, _SC_RETAIN_OR_EXH] = 1.0
        if has_exh:
            tbl[cid, _SC_IS_EXHAUST_STATIC] = 1.0
        if nm in _EOT_STATUS_DMG_CARDS:
            u0_d, u1_d = _EOT_STATUS_DMG_CARDS[nm]
            tbl[cid, _SC_EOT_DMG_U0] = u0_d
            tbl[cid, _SC_EOT_DMG_U1] = u1_d
        if nm in _SETUP_ATK_BUFF_CARDS:
            tbl[cid, _SC_SETUP_ATK] = 1.0
        if nm in _SETUP_BLK_BUFF_CARDS:
            tbl[cid, _SC_SETUP_BLK] = 1.0
        if nm in _SETUP_FOCUS_CARDS:
            tbl[cid, _SC_SETUP_FOCUS] = 1.0
        if nm in _ORB_EVOKE_PAYOFF_CARDS:
            tbl[cid, _SC_ORB_PAYOFF] = 1.0
        if nm in _LOW_DMG_MULTIHIT_OR_STRIP_CARDS:
            tbl[cid, _SC_STRIP_MULTI] = 1.0
        if nm in _HIGH_VAL_DEBUFF_CARDS:
            tbl[cid, _SC_HIGH_DEBUFF] = 1.0
        if is_power or nm in _SLEEP_FREE_SETUP_CARDS:
            tbl[cid, _SC_SLEEP_SETUP] = 1.0
        if nm in _SHIV_CARDS:
            tbl[cid, _SC_IS_SHIV] = 1.0
    return torch.from_numpy(tbl)


def build_combat_tactical_potion_table(
    n_potion_rows: int,
    vocab: Vocab | None,
    catalog: Catalog | None,
) -> Tensor:
    """Deterministically build ``(n_potion_rows, _N_STATIC_POTION)`` float32 static potion descriptors."""
    tbl = np.zeros((n_potion_rows, _N_STATIC_POTION), dtype=np.float32)
    if vocab is None or "potion" not in vocab.categories:
        return torch.from_numpy(tbl)
    entries = vocab["potion"].entries
    for pid, raw_name in enumerate(entries):
        if pid < 2 or pid >= n_potion_rows:
            continue
        nm = raw_name.upper()
        rec = catalog.entry("potion", pid) if catalog is not None else None
        if rec is not None:
            blk = _var_base(rec, "Block")
            dmg = _var_base(rec, "Damage")
            drw = _var_base(rec, "Cards") if nm in _POT_DRAW else 0.0
            if nm == "HEART_OF_IRON" and blk <= 0.0:
                blk = _var_base(rec, "PlatingPower") or 7.0
        else:
            blk = 12.0 if nm == "BLOCK_POTION" else 10.0 if nm == "SHIP_IN_A_BOTTLE" else 7.0 if nm == "HEART_OF_IRON" else 0.0
            dmg = 20.0 if nm == "FIRE_POTION" else 15.0 if nm == "POTION_SHAPED_ROCK" else 10.0 if nm == "EXPLOSIVE_AMPOULE" else 12.0 if nm == "FOUL_POTION" else 0.0
            drw = 3.0 if nm == "SWIFT_POTION" else 7.0 if nm == "SNECKO_OIL" else 5.0 if nm == "BOTTLED_POTENTIAL" else 2.0 if nm == "CURE_ALL" else 1.0 if nm == "CLARITY" else 0.0
        tbl[pid, _SP_BLK_BASE] = blk
        tbl[pid, _SP_DMG_BASE] = dmg
        tbl[pid, _SP_DRAW_BASE] = drw
        if nm == "FORTIFIER":
            tbl[pid, _SP_IS_FORTIFIER] = 1.0
        if nm == "HEART_OF_IRON":
            tbl[pid, _SP_IS_HEART_OF_IRON] = 1.0
        if nm in _POT_DEFENSIVE_LETHAL_SAVE or blk > 0.0:
            tbl[pid, _SP_IS_DEF_SAVE] = 1.0
        if nm in _POT_ATK_BUFF_OR_VULN:
            tbl[pid, _SP_IS_ATK_BUFF] = 1.0
        if nm in _POT_POISON_OR_DOOM:
            tbl[pid, _SP_IS_POISON_DOOM] = 1.0
        if nm in _POT_DRAW:
            tbl[pid, _SP_IS_DRAW] = 1.0
        if nm in _POT_ENERGY:
            tbl[pid, _SP_IS_ENERGY] = 1.0
        if nm in _POT_DEBUFF_ENEMY:
            tbl[pid, _SP_IS_DEBUFF] = 1.0
    return torch.from_numpy(tbl)


def combat_tactical_v2_init(d_model: int) -> dict[str, Tensor]:
    """Exact zero-init state dict for :class:`CombatTacticalV2Module` (0.0 Step-0 forward parity)."""
    return {
        "card_in.weight": torch.zeros(d_model, CT2_CARD_DIM),
        "potion_in.weight": torch.zeros(d_model, CT2_POTION_DIM),
        "creature_in.weight": torch.zeros(d_model, CT2_CREATURE_DIM),
        "global_in.weight": torch.zeros(d_model, CT2_GLOBAL_DIM),
        "global_post.weight": torch.zeros(d_model, CT2_GLOBAL_DIM),
    }


# --------------------------------------------------------------------------- module


class CombatTacticalV2Module(nn.Module):
    """Zero-init pure-Python Combat Tactical v2 residual module (``model.combat_tactical_v2 = True``).

    Zero ``.item()``, zero host-device syncs, static tensor shapes, exact ``0.0`` Step-0 forward diff.
    """

    card_table: Tensor
    potion_table: Tensor
    _seat_cols: Tensor

    zero_init_param_names: tuple[str, ...] = (
        "card_in.weight",
        "potion_in.weight",
        "creature_in.weight",
        "global_in.weight",
        "global_post.weight",
    )

    def __init__(
        self,
        layout: TokenLayout,
        catalog: Catalog | None,
        d_model: int,
        init_std: float = 0.02,
        *,
        bugfix_1204: bool = False,
    ) -> None:
        super().__init__()
        del init_std
        self.d_model = int(d_model)
        self.bugfix_1204 = bool(bugfix_1204)
        self.n_card_rows = int(layout.regions["card"][1])
        self.n_potion_rows = int(layout.regions["potion"][1])
        self.n_relic_rows = int(layout.regions["relic"][1])
        self.n_power_rows = int(layout.regions["power"][1])
        self._has_turn = Ent.TURN in layout.specs
        self._has_foe = Ent.FOE in layout.specs

        v = catalog.vocab if catalog is not None else None
        self.register_buffer(
            "card_table",
            build_combat_tactical_card_table(self.n_card_rows, v, catalog),
            persistent=False,
        )
        self.register_buffer(
            "potion_table",
            build_combat_tactical_potion_table(self.n_potion_rows, v, catalog),
            persistent=False,
        )

        # Shared MechSlots (for standalone extract_features calls without pre-built MechShared)
        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer(
            "_seat_cols",
            torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long),
            persistent=False,
        )

        # ---- Vocab IDs looked up cleanly at __init__ (-1 when absent) ----
        self._id_room_boss = _opt_id(v, "enum:RoomType", "Boss")
        self._id_relic_active = _opt_id(v, "enum:RelicStatus", "Active")

        # Cards
        self._id_c_heavenly_drill = _opt_id(v, "card", "HEAVENLY_DRILL")
        self._id_c_turbo = _opt_id(v, "card", "TURBO")
        self._id_c_helix_drill = _opt_id(v, "card", "HELIX_DRILL")
        self._id_c_regret = _opt_id(v, "card", "REGRET")

        # Vars
        self._id_var_dmg = _opt_id(v, "var_name", "Damage")
        self._id_var_blk = _opt_id(v, "var_name", "Block")
        self._id_var_cards = _opt_id(v, "var_name", "Cards")
        self._id_var_calc_cards = _opt_id(v, "var_name", "CalculatedCards")
        self._id_var_hploss = _opt_id(v, "var_name", "HpLoss")

        # Relics
        self._id_r_chem_x = _opt_id(v, "relic", "CHEMICAL_X")
        self._id_r_kunai = _opt_id(v, "relic", "KUNAI")
        self._id_r_shuriken = _opt_id(v, "relic", "SHURIKEN")
        self._id_r_fan = _opt_id(v, "relic", "ORNAMENTAL_FAN")
        self._id_r_letter_opener = _opt_id(v, "relic", "LETTER_OPENER")
        self._id_r_nunchaku = _opt_id(v, "relic", "NUNCHAKU")
        self._id_r_unceasing_top = _opt_id(v, "relic", "UNCEASING_TOP")
        self._id_r_pen_nib = _opt_id(v, "relic", "PEN_NIB")
        self._id_r_velvet_choker = _opt_id(v, "relic", "VELVET_CHOKER")
        self._id_r_vambrace = _opt_id(v, "relic", "VAMBRACE")
        self._id_r_paels_legion = _opt_id(v, "relic", "PAELS_LEGION")
        self._id_r_delicate_frond = _opt_id(v, "relic", "DELICATE_FROND")
        self._id_r_petrified_toad = _opt_id(v, "relic", "PETRIFIED_TOAD")
        # [MECH_BUGFIX_1204] WHITE_BEAST_STATUE + TINY_MAILBOX
        self._id_r_white_beast_statue = _opt_id(v, "relic", "WHITE_BEAST_STATUE")
        self._id_r_tiny_mailbox = _opt_id(v, "relic", "TINY_MAILBOX")
        self._id_r_belt_buckle = _opt_id(v, "relic", "BELT_BUCKLE")
        self._id_r_reptile_trinket = _opt_id(v, "relic", "REPTILE_TRINKET")
        self._id_p_attack_pot = _opt_id(v, "potion", "ATTACK_POTION")

        # Powers (player triggers/punishers/doublers + enemy mechanics + Dread)
        self._id_pw_afterimage = _opt_id(v, "power", "AFTERIMAGE_POWER")
        self._id_pw_thousand_cuts = _opt_id(v, "power", "THOUSAND_CUTS_POWER")
        self._id_pw_panache = _opt_id(v, "power", "PANACHE_POWER")
        self._id_pw_serpent_form = _opt_id(v, "power", "SERPENT_FORM_POWER")
        self._id_pw_feel_no_pain = _opt_id(v, "power", "FEEL_NO_PAIN_POWER")
        self._id_pw_dark_embrace = _opt_id(v, "power", "DARK_EMBRACE_POWER")
        self._id_pw_vigor = _opt_id(v, "power", "VIGOR_POWER")
        self._id_pw_sloth = _opt_id(v, "power", "SLOTH_POWER")
        self._id_pw_echo_form = _opt_id(v, "power", "ECHO_FORM_POWER")
        self._id_pw_burst = _opt_id(v, "power", "BURST_POWER")
        self._id_pw_duplication = _opt_id(v, "power", "DUPLICATION_POWER")
        self._id_pw_one_two_punch = _opt_id(v, "power", "ONE_TWO_PUNCH_POWER")
        self._id_pw_withering = _opt_id(v, "power", "WITHERING_PRESENCE_POWER")
        self._id_pw_enrage = _opt_id(v, "power", "ENRAGE_POWER")
        self._id_pw_thorns = _opt_id(v, "power", "THORNS_POWER")
        self._id_pw_vital_spark = _opt_id(v, "power", "VITAL_SPARK_POWER")
        self._id_pw_personal_hive = _opt_id(v, "power", "PERSONAL_HIVE_POWER")
        self._id_pw_slippery = _opt_id(v, "power", "SLIPPERY_POWER")
        self._id_pw_explosive = _opt_id(v, "power", "EXPLOSIVE_POWER")
        self._id_pw_asleep = _opt_id(v, "power", "ASLEEP_POWER")
        self._id_pw_slumber = _opt_id(v, "power", "SLUMBER_POWER")
        self._id_pw_weak = _opt_id(v, "power", "WEAK_POWER")
        self._id_pw_vuln = _opt_id(v, "power", "VULNERABLE_POWER")
        self._id_pw_artifact = _opt_id(v, "power", "ARTIFACT_POWER")
        self._id_pw_intangible = _opt_id(v, "power", "INTANGIBLE_POWER")
        self._id_pw_hardened_shell = _opt_id(v, "power", "HARDENED_SHELL_POWER")
        self._id_pw_poison = _opt_id(v, "power", "POISON_POWER")
        self._id_pw_lagavulin_dom = _opt_id(v, "power", "LAGAVULIN_MATRIARCH_DOMINION_POWER")
        self._id_pw_you_are_mine = _opt_id(v, "power", "YOU_ARE_MINE_POWER")

        # ---- TokenLayout raw slots (zero tokenizer/wire changes) ----
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_room_type = layout.slot(Ent.GLOBAL, G.ROOM_TYPE)
        self._g_act_index = layout.slot(Ent.GLOBAL, G.ACT_INDEX)
        self._g_bosses_won = layout.slot(Ent.GLOBAL, G.BOSSES_WON)
        self._g_second_boss = layout.slot(Ent.GLOBAL, G.SECOND_BOSS_ENCOUNTER)

        self._s_energy_spent = layout.slot(Ent.SEAT, SeatCol.ENERGY_SPENT_TURN)

        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)

        self._r_id = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_status = layout.slot(Ent.RELIC, RelicCol.STATUS)
        self._r_cnt = layout.slot(Ent.RELIC, RelicCol.COUNTER)

        self._pt_id = layout.slot(Ent.POTION, PotionCol.POTION_ID)

        self._cr_poison_next = layout.slot(Ent.CREATURE, CreatureCol.POISON_NEXT_TURN)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        if self._has_turn:
            self._t_incoming = layout.slot(Ent.TURN, TurnCol.INCOMING)
            self._t_hp_loss_min = layout.slot(Ent.TURN, TurnCol.HP_LOSS_MIN)
            self._t_flags = layout.slot(Ent.TURN, TurnCol.FLAGS)
        else:
            self._t_incoming = self._t_hp_loss_min = self._t_flags = -1

        if self._has_foe:
            self._f_to_kill = layout.slot(Ent.FOE, FoeCol.TO_KILL)
            self._f_incoming = layout.slot(Ent.FOE, FoeCol.INCOMING_FROM)
            self._f_flags = layout.slot(Ent.FOE, FoeCol.FLAGS)
        else:
            self._f_to_kill = self._f_incoming = self._f_flags = -1

        # ---- Exact zero-init bias-free output projections ----
        self.card_in = nn.Linear(CT2_CARD_DIM, d_model, bias=False)
        self.potion_in = nn.Linear(CT2_POTION_DIM, d_model, bias=False)
        self.creature_in = nn.Linear(CT2_CREATURE_DIM, d_model, bias=False)
        self.global_in = nn.Linear(CT2_GLOBAL_DIM, d_model, bias=False)
        self.global_post = nn.Linear(CT2_GLOBAL_DIM, d_model, bias=False)
        self.reset_deterministic()

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        del init_std
        init = combat_tactical_v2_init(self.d_model)
        with torch.no_grad():
            self.card_in.weight.copy_(init["card_in.weight"])
            self.potion_in.weight.copy_(init["potion_in.weight"])
            self.creature_in.weight.copy_(init["creature_in.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])

    def extract_features(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        shared: MechShared | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Extract no-grad float32 public tactical features:

        ``(card_feat (M, 24), potion_feat (M, 16), creature_feat (M, 10), g_feat (B, 20))``.

        Zero ``.item()``, zero host syncs, static shapes (CUDA Graph & ``torch.compile(fullgraph=True)`` safe).
        """
        with torch.no_grad():
            if shared is None:
                shared = build_mech_shared(
                    self._mech_slots,
                    self._seat_cols,
                    None,
                    None,
                    types,
                    raw,
                    rel,
                    dest,
                    B,
                    T,
                    need_relic=False,
                    need_class=True,
                    need_tactical=False,
                )
            assert shared.is_card is not None and shared.c_in_hand is not None
            assert shared.is_pot is not None and shared.p_owned is not None and shared.p_usable is not None
            assert shared.is_pow is not None and shared.pw_on_p is not None and shared.pw_on_e is not None
            assert shared.is_cr is not None and shared.is_enemy_alive is not None and shared.cr_hp is not None

            dev = shared.dev
            BT = shared.BT
            M = shared.M
            sink_b = shared.sink_b
            sink_bt = shared.sink_bt
            sink_b_rows = shared.sink_b_rows
            sink_bt_rows = shared.sink_bt_rows
            tok_ok = shared.tok_ok
            b_tok = shared.b_tok
            tok_idx_clamped = shared.tok_idx_clamped
            rel0_tok_ok = shared.rel0_tok_ok
            rel0_tok = shared.rel0_tok
            rel0_b = shared.rel0_b

            # ---- 1. GLOBAL frame-level flags + SEAT energy_spent ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_act_seat = shared.is_act_seat
            g_in_combat = (raw[:, self._g_in_combat] > 0) & is_glob
            g_room_boss = (raw[:, self._g_room_type] == self._id_room_boss) & (self._id_room_boss > 0) & is_glob
            g_act2 = (raw[:, self._g_act_index] == 2) & is_glob
            g_bosses_won = torch.where(is_glob, raw[:, self._g_bosses_won].float().clamp_min(0.0), 0.0)
            g_has_second_boss = (raw[:, self._g_second_boss] > 0) & is_glob
            s_en_spent = torch.where(is_act_seat, raw[:, self._s_energy_spent].float().clamp_min(0.0), 0.0)
            gs_vals = torch.stack(
                [
                    g_in_combat.float(),
                    g_room_boss.float(),
                    g_act2.float(),
                    g_bosses_won,
                    g_has_second_boss.float(),
                    s_en_spent,
                ],
                dim=1,
            )  # (M, 6)
            gs_b = torch.zeros((B + sink_b, 6), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob | is_act_seat, b_tok, sink_b_rows), gs_vals
            )[:B]
            in_combat_b = gs_b[:, 0] > 0.5
            in_combat_f = in_combat_b.float()
            in_combat_tok = in_combat_b[b_tok]
            is_boss_combat_b = in_combat_b & (gs_b[:, 1] > 0.5)
            is_act2_b = gs_b[:, 2] > 0.5
            bosses_won_b = gs_b[:, 3]
            has_second_boss_b = gs_b[:, 4] > 0.5
            energy_spent_b = gs_b[:, 5]

            # Exact Double-Boss F48 vs F49 flags
            is_act3_boss1_b = is_boss_combat_b & is_act2_b & has_second_boss_b & (bosses_won_b <= 2.5)
            is_final_boss_b = is_boss_combat_b & ((bosses_won_b >= 2.5) | (is_act2_b & (~has_second_boss_b)))

            seat_hp_b = shared.seat_b[:, S_HP].clamp_min(0.0)
            seat_maxhp_b = shared.seat_b[:, S_MAXHP].clamp_min(1.0)
            seat_hp_frac_b = (seat_hp_b / seat_maxhp_b).clamp(0.0, 1.0)
            seat_blk_b = shared.seat_b[:, S_BLOCK].clamp_min(0.0)
            seat_en_b = shared.seat_b[:, S_ENERGY].clamp_min(0.0)
            seat_stars_b = shared.seat_b[:, S_STARS].clamp_min(0.0)
            seat_hand_b = shared.seat_b[:, S_HAND].clamp_min(0.0)
            seat_cards_p_b = shared.seat_b[:, S_CARDS_P].clamp_min(0.0)

            # ---- 2. TURN & FOE Calc tables (optional when layout.calc=True) ----
            if self._has_turn:
                is_turn = (types == int(Ent.TURN)) & rel0_tok_ok
                t_flags = raw[:, self._t_flags]
                t_vals = torch.stack(
                    [
                        torch.where(is_turn, raw[:, self._t_incoming].float().clamp_min(0.0), 0.0),
                        torch.where(is_turn, raw[:, self._t_hp_loss_min].float().clamp_min(0.0), 0.0),
                        (is_turn & ((t_flags & int(TurnFlag.LETHAL_UNAVOIDABLE)) != 0)).float(),
                        (is_turn & ((t_flags & int(TurnFlag.LETHAL_NOW)) != 0)).float(),
                    ],
                    dim=1,
                )
                turn_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_turn, rel0_b, sink_b_rows), t_vals
                )[:B]
                turn_incoming_b = turn_b[:, 0]
                turn_hp_loss_min_b = turn_b[:, 1]
                turn_lethal_min_b = (turn_b[:, 2] > 0.5)
            else:
                turn_incoming_b = torch.zeros(B, device=dev, dtype=torch.float32)
                turn_hp_loss_min_b = torch.zeros(B, device=dev, dtype=torch.float32)
                turn_lethal_min_b = torch.zeros(B, device=dev, dtype=torch.bool)

            if self._has_foe:
                is_foe = (types == int(Ent.FOE)) & rel0_tok_ok
                f_flags = raw[:, self._f_flags]
                f_inc = raw[:, self._f_incoming].float().clamp_min(0.0)
                f_tk = raw[:, self._f_to_kill].float()
                f_unguarded = (f_flags & (int(FoeFlag.GUARDED) | int(FoeFlag.UNHITTABLE))) == 0
                f_atk_unguarded = is_foe & (f_inc > 0.0) & f_unguarded & (f_tk > 0.0)
                # Minimum HP-to-kill among attacking unguarded enemies per frame (inf if none)
                min_atk_tokill_b = torch.full(
                    (B + sink_b,), 1e9, device=dev, dtype=torch.float32
                ).scatter_reduce(
                    0,
                    torch.where(f_atk_unguarded, rel0_b, sink_b_rows),
                    torch.where(f_atk_unguarded, f_tk, 1e9),
                    reduce="amin",
                    include_self=True,
                )[:B]
                # Per-creature token incoming_from for Weak-before-attack check
                cr_inc_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_foe, rel0_tok, sink_bt_rows), torch.where(is_foe, f_inc, 0.0)
                )[:BT]
            else:
                min_atk_tokill_b = torch.full((B,), 1e9, device=dev, dtype=torch.float32)
                cr_inc_tok = torch.zeros(BT, device=dev, dtype=torch.float32)

            # ---- 3. Owned active relics (15 tactical checks in one spread-sink index_add) ----
            is_rel_own = shared.is_rel_own
            r_rid = torch.where(is_rel_own, raw[:, self._r_id].long(), 0).clamp(0, self.n_relic_rows - 1)
            r_status = raw[:, self._r_status].long()
            r_cnt = raw[:, self._r_cnt].long()
            r_is_active = (r_status == self._id_relic_active) & (self._id_relic_active > 0)

            def _rel_eq(rid_val: int) -> Tensor:
                return is_rel_own & (r_rid == rid_val) & (rid_val > 0)

            rel_vals = torch.stack(
                [
                    _rel_eq(self._id_r_chem_x).float(),                           # 0: Chemical X
                    (_rel_eq(self._id_r_kunai) | _rel_eq(self._id_r_shuriken)
                     | _rel_eq(self._id_r_fan) | _rel_eq(self._id_r_nunchaku)).float(),  # 1: Attack trigger relic
                    _rel_eq(self._id_r_letter_opener).float(),                    # 2: Skill trigger relic
                    _rel_eq(self._id_r_unceasing_top).float(),                    # 3: Any-card trigger relic
                    (_rel_eq(self._id_r_pen_nib) & (r_cnt == 9)).float(),         # 4: Pen Nib armed (ctr==9)
                    _rel_eq(self._id_r_velvet_choker).float(),                    # 5: Velvet Choker
                    ((_rel_eq(self._id_r_vambrace) | _rel_eq(self._id_r_paels_legion)) & r_is_active).float(),  # 6: Blk doubler armed
                    (
                        _rel_eq(self._id_r_delicate_frond)
                        | _rel_eq(self._id_r_petrified_toad)
                        | _rel_eq(self._id_r_white_beast_statue)
                        | _rel_eq(self._id_r_tiny_mailbox)
                    ).float()
                    if self.bugfix_1204
                    else (_rel_eq(self._id_r_delicate_frond) | _rel_eq(self._id_r_petrified_toad)).float(),  # 7: Free refill relic
                    _rel_eq(self._id_r_belt_buckle).float(),                      # 8: Belt Buckle
                    _rel_eq(self._id_r_reptile_trinket).float(),                  # 9: Reptile Trinket
                ],
                dim=1,
            )  # (M, 10)
            rel_b = torch.zeros((B + sink_b, 10), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_rel_own, b_tok, sink_b_rows), rel_vals
            )[:B]
            owns_chem_x_b = rel_b[:, 0] > 0.5
            has_atk_trig_rel_b = rel_b[:, 1] > 0.5
            has_skl_trig_rel_b = rel_b[:, 2] > 0.5
            has_top_rel_b = rel_b[:, 3] > 0.5
            pen_nib_armed_b = rel_b[:, 4] > 0.5
            owns_choker_b = rel_b[:, 5] > 0.5
            blk_doubler_armed_b = rel_b[:, 6] > 0.5
            pot_free_refill_b = rel_b[:, 7] > 0.5
            owns_belt_buckle_b = rel_b[:, 8] > 0.5
            owns_reptile_trinket_b = rel_b[:, 9] > 0.5

            # ---- 4. Powers: player triggers/punishers/doublers + per-creature enemy powers ----
            is_pow = shared.is_pow
            pw_on_p = shared.pw_on_p
            pw_on_e = shared.pw_on_e
            pw_pid = torch.where(is_pow, raw[:, self._pw_pid].long(), 0).clamp(0, self.n_power_rows - 1)
            pw_amt = raw[:, self._pw_amt].float()
            pw_amt_pos = pw_amt.clamp_min(0.0)

            def _pw_eq(pid_val: int) -> Tensor:
                return (pw_pid == pid_val) & (pid_val > 0)

            # Acting-player powers pooled to B (9 cols)
            pw_any_trig = (
                _pw_eq(self._id_pw_afterimage)
                | _pw_eq(self._id_pw_thousand_cuts)
                | _pw_eq(self._id_pw_panache)
                | _pw_eq(self._id_pw_serpent_form)
            )
            pw_exh_trig = _pw_eq(self._id_pw_feel_no_pain) | _pw_eq(self._id_pw_dark_embrace)
            pw_dread_cliff = _pw_eq(self._id_pw_lagavulin_dom) | _pw_eq(self._id_pw_you_are_mine)
            pw_p_f = pw_on_p.float()
            pw_e_f = pw_on_e.float()
            pw_p_vals = torch.stack(
                [
                    pw_any_trig.float() * pw_p_f,                                    # 0: any-card trigger power
                    pw_exh_trig.float() * pw_p_f,                                    # 1: exhaust trigger power
                    torch.where(_pw_eq(self._id_pw_vigor), pw_amt_pos, 0.0) * pw_p_f,          # 2: Vigor
                    torch.where(_pw_eq(self._id_pw_sloth), pw_amt_pos.clamp_min(1.0), 0.0) * pw_p_f,  # 3: Sloth
                    torch.where(_pw_eq(self._id_pw_echo_form), pw_amt_pos, 0.0) * pw_p_f,      # 4: Echo Form
                    torch.where(_pw_eq(self._id_pw_burst), pw_amt_pos, 0.0) * pw_p_f,          # 5: Burst
                    torch.where(_pw_eq(self._id_pw_duplication), pw_amt_pos, 0.0) * pw_p_f,    # 6: Duplication
                    torch.where(_pw_eq(self._id_pw_one_two_punch), pw_amt_pos, 0.0) * pw_p_f,  # 7: One-Two Punch
                    pw_dread_cliff.float() * (pw_p_f + pw_e_f),                      # 8: Dread T1 cliff (player or foe)
                ],
                dim=1,
            )  # (M, 9)
            pw_p_b = torch.zeros((B + sink_b, 9), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_p | pw_on_e, rel0_b, sink_b_rows), pw_p_vals
            )[:B]
            has_any_trig_pw_b = pw_p_b[:, 0] > 0.5
            has_exh_trig_pw_b = pw_p_b[:, 1] > 0.5
            has_vigor_b = pw_p_b[:, 2] > 0.5
            has_sloth_b = pw_p_b[:, 3] > 0.5
            echo_armed_b = pw_p_b[:, 4] > seat_cards_p_b
            burst_armed_b = pw_p_b[:, 5] > 0.5
            dup_armed_b = pw_p_b[:, 6] > 0.5
            otp_armed_b = pw_p_b[:, 7] > 0.5
            dread_t1_cliff_b = pw_p_b[:, 8] > 0.5

            # Aeonglass WITHERING_PRESENCE_POWER on living enemies: exact min positive amount per frame
            is_wp_e = pw_on_e & _pw_eq(self._id_pw_withering) & (pw_amt > 0.0)
            wp_min_b = torch.full((B + sink_b,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_wp_e, rel0_b, sink_b_rows),
                torch.where(is_wp_e, pw_amt, 999.0),
                reduce="amin",
                include_self=True,
            )[:B]
            has_wp_b = wp_min_b < 900.0
            aeonglass_wp_left_norm_b = torch.where(has_wp_b, (wp_min_b / 6.0).clamp(0.0, 2.0), 1.0)
            aeonglass_wp_is_one_b = has_wp_b & (wp_min_b <= 1.5)

            # Per-creature enemy power table scattered onto creature token index (BT, 12)
            cr_pw_vals = torch.stack(
                [
                    torch.where(_pw_eq(self._id_pw_slippery), pw_amt_pos, 0.0),          # 0: Slippery
                    torch.where(_pw_eq(self._id_pw_explosive), pw_amt_pos, 0.0),         # 1: Explosive
                    torch.where(_pw_eq(self._id_pw_enrage), pw_amt_pos, 0.0),            # 2: Enrage
                    torch.where(_pw_eq(self._id_pw_asleep) | _pw_eq(self._id_pw_slumber), pw_amt_pos.clamp_min(1.0), 0.0),  # 3: Asleep/Slumber
                    torch.where(_pw_eq(self._id_pw_weak), pw_amt_pos, 0.0),              # 4: Weak
                    torch.where(_pw_eq(self._id_pw_artifact), pw_amt_pos, 0.0),          # 5: Artifact
                    torch.where(_pw_eq(self._id_pw_vuln), pw_amt_pos, 0.0),              # 6: Vulnerable
                    torch.where(_pw_eq(self._id_pw_intangible), pw_amt_pos, 0.0),        # 7: Intangible
                    torch.where(_pw_eq(self._id_pw_hardened_shell), pw_amt_pos, 0.0),    # 8: Hardened Shell
                    torch.where(_pw_eq(self._id_pw_thorns), pw_amt_pos, 0.0),            # 9: Thorns
                    torch.where(_pw_eq(self._id_pw_vital_spark), pw_amt_pos, 0.0),       # 10: Vital Spark
                    torch.where(_pw_eq(self._id_pw_personal_hive), pw_amt_pos, 0.0),     # 11: Personal Hive
                ],
                dim=1,
            ) * pw_e_f.unsqueeze(1)  # (M, 12)
            cr_pw_tok = torch.zeros((BT + 1 + sink_bt, 12), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_e, rel0_tok, sink_bt_rows), cr_pw_vals
            )[:BT]

            # ---- 5. Ent.CREATURE enemy tactical features (M, 10) + frame-level enemy aggregates ----
            is_foe_alive = shared.is_enemy_alive & in_combat_tok
            e_pw = cr_pw_tok[tok_idx_clamped]  # (M, 12)
            e_slip = e_pw[:, 0]
            e_expl = e_pw[:, 1]
            e_enrage = e_pw[:, 2]
            e_asleep = e_pw[:, 3]
            e_weak = e_pw[:, 4]
            e_art = e_pw[:, 5]
            e_vuln = e_pw[:, 6]
            e_intang = e_pw[:, 7]
            e_hshell = e_pw[:, 8]
            e_thorns = e_pw[:, 9]
            e_vspark = e_pw[:, 10]
            e_phive = e_pw[:, 11]

            e_hp = shared.cr_hp.clamp_min(0.0)
            e_poison_next = raw[:, self._cr_poison_next].float().clamp_min(0.0)
            e_poison_eff = torch.where(e_intang > 0.5, e_poison_next.clamp_max(1.0), e_poison_next)
            e_poison_lethal = is_foe_alive & (e_poison_eff >= e_hp) & (e_hp > 0.0)
            e_expl_warn = is_foe_alive & (e_expl > 0.0) & (e_expl > seat_blk_b[b_tok])
            e_inc_row = cr_inc_tok[tok_idx_clamped]

            creature_feat = torch.stack(
                [
                    (e_slip / 9.0).clamp(0.0, 2.0),              # 0: foe_slippery_norm
                    e_expl_warn.float(),                         # 1: foe_explosive_lethal_warn
                    (e_enrage > 0.5).float(),                    # 2: foe_enrage_active
                    (e_asleep > 0.5).float(),                    # 3: foe_asleep_active
                    (e_weak > 0.5).float(),                      # 4: foe_already_weak
                    (e_art > 0.5).float(),                       # 5: foe_has_artifact
                    (e_vuln > 0.5).float(),                      # 6: foe_already_vuln
                    (e_intang > 0.5).float(),                    # 7: foe_intangible_active
                    (e_hshell / 30.0).clamp(0.0, 2.0),           # 8: foe_hardened_shell
                    e_poison_lethal.float(),                     # 9: foe_poison_lethal
                ],
                dim=1,
            ) * is_foe_alive.float().unsqueeze(1)  # (M, 10)

            # Pool enemy summary counts to B (13 cols)
            e_unvuln = is_foe_alive & (e_vuln < 0.5) & (e_art < 0.5)
            e_atk_unweak = is_foe_alive & (e_inc_row > 0.0) & (e_weak < 0.5) & (e_art < 0.5)
            e_b_vals = torch.stack(
                [
                    is_foe_alive.float(),                                  # 0: n_alive_foes
                    e_poison_lethal.float(),                               # 1: n_poison_lethal_foes
                    (is_foe_alive & (e_art > 0.5)).float(),                # 2: n_artifact_foes
                    (is_foe_alive & (e_intang > 0.5)).float(),             # 3: n_intangible_foes
                    (is_foe_alive & (e_slip > 0.5)).float(),               # 4: n_slippery_foes
                    e_expl_warn.float(),                                   # 5: n_expl_warn_foes
                    torch.where(is_foe_alive, e_enrage, 0.0),              # 6: sum_enrage_stacks
                    (is_foe_alive & (e_asleep > 0.5)).float(),             # 7: n_asleep_foes
                    (is_foe_alive & (e_thorns > 0.5)).float(),             # 8: n_thorns_foes
                    (is_foe_alive & (e_vspark > 0.5)).float(),             # 9: n_vital_spark_foes
                    (is_foe_alive & (e_phive > 0.5)).float(),              # 10: n_personal_hive_foes
                    e_unvuln.float(),                                      # 11: n_unvuln_noart_foes
                    e_atk_unweak.float(),                                  # 12: n_attacking_unweak_noart_foes
                ],
                dim=1,
            )  # (M, 13)
            e_b = torch.zeros((B + sink_b, 13), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_foe_alive, b_tok, sink_b_rows), e_b_vals
            )[:B]
            n_foes_b = e_b[:, 0]
            all_foes_poison_lethal_b = (n_foes_b > 0.5) & (e_b[:, 1] >= n_foes_b - 0.5)
            all_foes_artifact_b = (n_foes_b > 0.5) & (e_b[:, 2] >= n_foes_b - 0.5)
            any_foe_artifact_b = e_b[:, 2] > 0.5
            all_foes_intang_b = (n_foes_b > 0.5) & (e_b[:, 3] >= n_foes_b - 0.5)
            any_foe_slippery_b = e_b[:, 4] > 0.5
            any_foe_expl_warn_b = e_b[:, 5] > 0.5
            foe_enrage_stacks_b = e_b[:, 6]
            any_foe_enrage_b = foe_enrage_stacks_b > 0.5
            any_foe_asleep_b = e_b[:, 7] > 0.5
            any_foe_thorns_b = e_b[:, 8] > 0.5
            any_foe_vspark_b = e_b[:, 9] > 0.5
            any_foe_phive_b = e_b[:, 10] > 0.5
            any_foe_unvuln_b = e_b[:, 11] > 0.5
            any_foe_atk_unweak_b = e_b[:, 12] > 0.5

            # ---- 6. VARS on cards & potions (Damage, Block, Cards/CalculatedCards, HpLoss) ----
            is_var = types == int(Ent.VAR)
            v_vid = raw[:, self._v_vid].long()
            v_shown = raw[:, self._v_shown].float().clamp_min(0.0)
            v_is_ench = ((raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) != 0) & is_var
            v_own_ok = is_var & rel0_tok_ok & (~v_is_ench) & (raw[:, self._v_tgt] < 0)
            v_dmg = v_own_ok & (v_vid == self._id_var_dmg) & (self._id_var_dmg > 0)
            v_blk = v_own_ok & (v_vid == self._id_var_blk) & (self._id_var_blk > 0)
            v_drw = v_own_ok & (
                ((v_vid == self._id_var_cards) & (self._id_var_cards > 0))
                | ((v_vid == self._id_var_calc_cards) & (self._id_var_calc_cards > 0))
            )
            v_hpl = v_own_ok & (v_vid == self._id_var_hploss) & (self._id_var_hploss > 0)
            v_vals = torch.stack(
                [
                    torch.where(v_dmg, v_shown, 0.0),
                    torch.where(v_blk, v_shown, 0.0),
                    torch.where(v_drw, v_shown, 0.0),
                    torch.where(v_hpl, v_shown, 0.0),
                ],
                dim=1,
            )  # (M, 4)
            var_tok = torch.zeros((BT + 1 + sink_bt, 4), device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(v_dmg | v_blk | v_drw | v_hpl, rel0_tok, sink_bt_rows).unsqueeze(1).expand(-1, 4),
                v_vals,
                reduce="amax",
                include_self=True,
            )[:BT]

            # ---- 7. Ent.CARD hand-card tactical features (M, 24) + hand aggregates ----
            c_hand = shared.c_in_hand & in_combat_tok
            cid = torch.where(c_hand, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
            cs = self.card_table[cid]  # (M, _N_STATIC_CARD)
            c_upg = raw[:, self._c_upg].long()
            c_is_upg = c_upg > 0
            c_ecost_raw = raw[:, self._c_ecost].float()
            c_cflags = raw[:, self._c_cflags]
            c_kw = raw[:, self._c_kw]
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
            c_playable = c_hand & ((raw[:, self._c_hflags] & int(HandFlag.CAN_PLAY)) != 0)

            c_var = var_tok[tok_idx_clamped]  # (M, 4): dmg, blk, drw, hpl
            c_dmg_shown = torch.where(c_var[:, 0] > 0.0, c_var[:, 0], cs[:, _SC_BASE_DMG])
            c_blk_shown = torch.where(c_var[:, 1] > 0.0, c_var[:, 1], cs[:, _SC_BASE_BLK])
            c_draw_static = torch.where(c_is_upg, cs[:, _SC_DRAW_U1], cs[:, _SC_DRAW_U0])
            c_draw_var = torch.where(c_var[:, 2] > 0.0, c_var[:, 2], c_draw_static)

            c_is_atk = cs[:, _SC_IS_ATK] > 0.5
            c_is_skill = cs[:, _SC_IS_SKILL] > 0.5
            c_is_power = cs[:, _SC_IS_POWER] > 0.5
            c_is_basic = cs[:, _SC_IS_BASIC] > 0.5
            c_gains_blk = (cs[:, _SC_GAINS_BLK] > 0.5) | (c_blk_shown > 0.0)
            c_has_exh = ((c_kw & EXHAUST_KEYWORD_BIT) != 0) | (cs[:, _SC_IS_EXHAUST_STATIC] > 0.5)
            c_has_ret_or_exh = (
                ((c_kw & (EXHAUST_KEYWORD_BIT | RETAIN_KEYWORD_BIT)) != 0)
                | (cs[:, _SC_RETAIN_OR_EXH] > 0.5)
            )

            # 7a. X-Cost Effective-X
            c_is_star_x = ((c_cflags & int(CostFlag.STAR_X)) != 0) | (cs[:, _SC_IS_X_STAR] > 0.5)
            c_is_en_x = ((c_cflags & int(CostFlag.COSTS_X)) != 0) | (cs[:, _SC_IS_X_EN] > 0.5)
            c_is_x = c_hand & (c_is_en_x | c_is_star_x)
            res_avail = torch.where(c_is_star_x, seat_stars_b[b_tok], seat_en_b[b_tok])
            chem_x_bonus = torch.where(owns_chem_x_b[b_tok], 2.0, 0.0)
            upg_x_bonus = torch.where(c_is_upg & (cs[:, _SC_X_PLUS1_UPG] > 0.5), 1.0, 0.0)
            eff_x = torch.where(c_is_x, (res_avail + chem_x_bonus + upg_x_bonus).clamp_min(0.0), 0.0)
            is_zero_eff_x = c_is_x & (eff_x <= 0.0)
            is_zero_eff_x_ret_exh = is_zero_eff_x & c_has_ret_or_exh

            is_hdrill = (cid == self._id_c_heavenly_drill) & (self._id_c_heavenly_drill > 0)
            hdrill_mult = torch.where(is_hdrill & (eff_x >= 4.0), 2.0, 1.0)
            eff_x_tot_dmg = torch.where(c_is_x & (c_dmg_shown > 0.0), _symlog(c_dmg_shown * eff_x * hdrill_mult), 0.0)

            zero_x_trig_syn = is_zero_eff_x & (
                has_any_trig_pw_b[b_tok]
                | has_top_rel_b[b_tok]
                | (c_is_atk & has_atk_trig_rel_b[b_tok])
                | (c_is_skill & has_skl_trig_rel_b[b_tok])
                | (c_has_exh & has_exh_trig_pw_b[b_tok])
            )
            zero_x_punisher = is_zero_eff_x & (
                (c_is_atk & pen_nib_armed_b[b_tok])
                | (c_is_atk & has_vigor_b[b_tok])
                | owns_choker_b[b_tok]
                | has_sloth_b[b_tok]
                | aeonglass_wp_is_one_b[b_tok]
                | (c_is_skill & any_foe_enrage_b[b_tok])
                | (c_is_atk & any_foe_thorns_b[b_tok])
                | (c_is_skill & any_foe_vspark_b[b_tok])
                | (c_is_atk & any_foe_phive_b[b_tok])
            )

            # 7b. Hand-10 Overflow
            hand_overflow_amt = torch.where(
                c_playable & (c_draw_var > 0.0),
                ((seat_hand_b[b_tok] - 1.0 + c_draw_var) - 10.0).clamp(0.0, 5.0) / 5.0,
                0.0,
            )

            # 7c. Hand EOT Status Damage (WITHER + BURN + INFECTION + DECAY + TOXIC + BAD_LUCK + BECKON + REGRET)
            c_eot_static = torch.where(c_is_upg, cs[:, _SC_EOT_DMG_U1], cs[:, _SC_EOT_DMG_U0])
            is_regret = c_hand & (cid == self._id_c_regret) & (self._id_c_regret > 0)
            c_eot_live = torch.where(c_var[:, 0] > 0.0, c_var[:, 0], c_var[:, 3])
            c_is_eot_card = c_hand & ((c_eot_static > 0.0) | is_regret)
            c_eot_dmg_each = torch.where(
                is_regret,
                seat_hand_b[b_tok],
                torch.where(c_eot_live > 0.0, c_eot_live, c_eot_static),
            )
            c_eot_dmg_row = torch.where(c_is_eot_card, c_eot_dmg_each * c_cnt, 0.0)

            # 7d. Hand-level maxes & counts (for doubler max-in-hand, ordering, turbo, potions)
            c_eff_cost = torch.where(c_is_x, res_avail, c_ecost_raw.clamp_min(0.0))
            c_play_atk = c_playable & c_is_atk
            c_play_blk = c_playable & c_gains_blk
            c_play_skl = c_playable & c_is_skill
            c_play_draw = c_playable & (c_draw_var > 0.0) & (~c_is_basic)
            c_play_orb_payoff = c_playable & (cs[:, _SC_ORB_PAYOFF] > 0.5)
            c_play_high_debuff = c_playable & (cs[:, _SC_HIGH_DEBUFF] > 0.5)
            c_play_shiv = c_playable & (cs[:, _SC_IS_SHIV] > 0.5)

            # Hand maxes via scatter_reduce (4 cols: max_blk, max_atk_dmg, max_cost_any, max_cost_skl, max_cost_atk)
            h_max_vals = torch.stack(
                [
                    torch.where(c_play_blk, c_blk_shown, -1.0),
                    torch.where(c_play_atk, c_dmg_shown, -1.0),
                    torch.where(c_playable, c_eff_cost, -1.0),
                    torch.where(c_play_skl, c_eff_cost, -1.0),
                    torch.where(c_play_atk, c_eff_cost, -1.0),
                ],
                dim=1,
            )  # (M, 5)
            h_max_b = torch.full((B + sink_b, 5), -1.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_playable, b_tok, sink_b_rows).unsqueeze(1).expand(-1, 5),
                h_max_vals,
                reduce="amax",
                include_self=True,
            )[:B]
            hand_max_blk_b = h_max_b[:, 0]
            hand_max_atk_dmg_b = h_max_b[:, 1]
            hand_max_cost_any_b = h_max_b[:, 2]
            hand_max_cost_skl_b = h_max_b[:, 3]
            hand_max_cost_atk_b = h_max_b[:, 4]

            # Hand sums via index_add (11 internal cols when bugfix_1204 else 10; output dims unchanged)
            c_play_zero_atk = c_play_atk & (c_ecost_raw <= 0.0) & (~is_zero_eff_x)
            h_sum_vals = torch.stack(
                [
                    c_play_atk.float(),                                     # 0: n_playable_atk
                    c_play_blk.float(),                                     # 1: n_playable_blk
                    c_play_draw.float(),                                    # 2: n_playable_draw
                    c_play_orb_payoff.float(),                              # 3: n_playable_orb_payoff
                    c_play_high_debuff.float(),                             # 4: n_playable_high_debuff
                    c_play_shiv.float(),                                    # 5: n_playable_shiv
                    torch.where(c_playable, c_eff_cost, 0.0),               # 6: sum_playable_hand_costs
                    c_eot_dmg_row,                                          # 7: hand_eot_status_dmg
                    (c_playable & is_zero_eff_x).float(),                   # 8: n_playable_zero_eff_x
                    (c_playable & (~c_is_basic) & (c_eff_cost >= 1.0)).float(),  # 9: n_nonbasic_ge1_playable
                    c_play_zero_atk.float(),                                # 10: n_playable_zero_cost_atk
                ],
                dim=1,
            )  # (M, 11)
            h_sum_b = torch.zeros((B + sink_b, 11), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_hand, b_tok, sink_b_rows), h_sum_vals
            )[:B]
            n_play_atk_b = h_sum_b[:, 0]
            n_play_blk_b = h_sum_b[:, 1]
            n_play_draw_b = h_sum_b[:, 2]
            n_play_orb_payoff_b = h_sum_b[:, 3]
            n_play_high_debuff_b = h_sum_b[:, 4]
            n_play_shiv_b = h_sum_b[:, 5]
            sum_play_costs_b = h_sum_b[:, 6]
            hand_eot_status_dmg_b = h_sum_b[:, 7]
            any_zero_eff_x_b = h_sum_b[:, 8] > 0.5
            n_play_zero_atk_b = h_sum_b[:, 10]

            # 7e. Doubler / Armed-Waste Max-in-Hand
            is_max_blk_doubler = (
                c_play_blk
                & blk_doubler_armed_b[b_tok]
                & (c_blk_shown > 0.0)
                & (c_blk_shown >= hand_max_blk_b[b_tok] - 1e-3)
            )
            is_max_dmg_pen_nib = (
                c_play_atk
                & pen_nib_armed_b[b_tok]
                & (c_dmg_shown > 0.0)
                & (c_dmg_shown >= hand_max_atk_dmg_b[b_tok] - 1e-3)
            )
            c_low_val_filler = c_is_basic | (c_eff_cost <= 0.0)
            echo_or_dup_low = (
                (echo_armed_b[b_tok] | dup_armed_b[b_tok])
                & c_playable
                & c_low_val_filler
                & (hand_max_cost_any_b[b_tok] >= 1.0)
                & (hand_max_cost_any_b[b_tok] > c_eff_cost)
            )
            burst_low = (
                burst_armed_b[b_tok]
                & c_play_skl
                & c_low_val_filler
                & (hand_max_cost_skl_b[b_tok] >= 1.0)
                & (hand_max_cost_skl_b[b_tok] > c_eff_cost)
            )
            otp_low = (
                otp_armed_b[b_tok]
                & c_play_atk
                & c_low_val_filler
                & (hand_max_cost_atk_b[b_tok] >= 1.0)
                & (hand_max_cost_atk_b[b_tok] > c_eff_cost)
            )
            echo_or_burst_low_val = echo_or_dup_low | burst_low | otp_low

            # 7f. In-hand ordering & sequencing
            # Other playable attack exists (strictly > 0 if self isn't attack, else > 1)
            other_play_atk = n_play_atk_b[b_tok] - c_play_atk.float()
            other_play_blk = n_play_blk_b[b_tok] - c_play_blk.float()
            other_play_high_debuff = n_play_high_debuff_b[b_tok] - c_play_high_debuff.float()
            setup_vuln = c_playable & (cs[:, _SC_APPLIES_VULN] > 0.5) & (other_play_atk > 0.5) & any_foe_unvuln_b[b_tok]
            setup_weak = c_playable & (cs[:, _SC_APPLIES_WEAK] > 0.5) & any_foe_atk_unweak_b[b_tok]
            setup_buff = c_playable & (
                ((cs[:, _SC_SETUP_ATK] > 0.5) & ((other_play_atk > 0.5) | (n_play_shiv_b[b_tok] > 0.5)))
                | ((cs[:, _SC_SETUP_BLK] > 0.5) & (other_play_blk > 0.5))
                | ((cs[:, _SC_SETUP_FOCUS] > 0.5) & (n_play_orb_payoff_b[b_tok] > 0.5))
            )
            strip_slip_or_art = c_playable & (
                (any_foe_slippery_b[b_tok] & (cs[:, _SC_STRIP_MULTI] > 0.5))
                | (
                    any_foe_artifact_b[b_tok]
                    & ((cs[:, _SC_APPLIES_VULN] > 0.5) | (cs[:, _SC_APPLIES_WEAK] > 0.5) | (cs[:, _SC_STRIP_MULTI] > 0.5))
                    & (cs[:, _SC_HIGH_DEBUFF] < 0.5)
                    & (other_play_high_debuff > 0.5)
                )
            )
            setup_any = setup_vuln | setup_weak | setup_buff | strip_slip_or_art

            basic_with_play_draw = c_playable & c_is_basic & (n_play_draw_b[b_tok] > 0.5)
            is_turbo = c_playable & (cid == self._id_c_turbo) & (self._id_c_turbo > 0)
            turbo_excess = is_turbo & ((seat_en_b[b_tok] >= 4.0) | (seat_en_b[b_tok] >= sum_play_costs_b[b_tok] + 2.0))
            helix_zero_spent = (
                c_playable
                & (cid == self._id_c_helix_drill)
                & (self._id_c_helix_drill > 0)
                & (energy_spent_b[b_tok] <= 0.0)
            )
            skill_vs_enrage = torch.where(
                c_play_skl & any_foe_enrage_b[b_tok],
                (foe_enrage_stacks_b[b_tok] / 4.0).clamp(0.0, 2.0),
                0.0,
            )
            eot_card_val = torch.where(c_is_eot_card, _symlog(c_eot_dmg_each), 0.0)
            sleep_free_setup = c_playable & any_foe_asleep_b[b_tok] & (~c_is_atk) & (cs[:, _SC_SLEEP_SETUP] > 0.5)

            card_feat = torch.stack(
                [
                    c_is_x.float(),                                  # 0
                    (eff_x / 5.0).clamp(0.0, 4.0),                   # 1
                    is_zero_eff_x.float(),                           # 2
                    is_zero_eff_x_ret_exh.float(),                   # 3
                    eff_x_tot_dmg,                                   # 4
                    zero_x_trig_syn.float(),                         # 5
                    zero_x_punisher.float(),                         # 6
                    hand_overflow_amt,                               # 7
                    is_max_blk_doubler.float(),                      # 8
                    is_max_dmg_pen_nib.float(),                      # 9
                    echo_or_burst_low_val.float(),                   # 10
                    setup_vuln.float(),                              # 11
                    setup_weak.float(),                              # 12
                    setup_buff.float(),                              # 13
                    strip_slip_or_art.float(),                       # 14
                    basic_with_play_draw.float(),                    # 15
                    turbo_excess.float(),                            # 16
                    helix_zero_spent.float(),                        # 17
                    skill_vs_enrage,                                 # 18
                    eot_card_val,                                    # 19
                    sleep_free_setup.float(),                        # 20
                    c_play_atk.float(),                              # 21
                    c_play_blk.float(),                              # 22
                    setup_any.float(),                               # 23
                ],
                dim=1,
            ) * c_hand.float().unsqueeze(1)  # (M, 24)

            # ---- 8. Ent.POTION usable owned combat potion features (M, 16) ----
            p_own = shared.p_owned & in_combat_tok
            p_use = shared.p_usable & in_combat_tok
            p_cnt_vals = torch.stack([p_own.float(), p_use.float()], dim=1)
            p_cnt_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(p_own, b_tok, sink_b_rows), p_cnt_vals
            )[:B]
            held_owned_pots_b = p_cnt_b[:, 0]
            held_usable_pots_b = p_cnt_b[:, 1]

            pt_id = torch.where(p_use, raw[:, self._pt_id].long(), 0).clamp(0, self.n_potion_rows - 1)
            ps = self.potion_table[pt_id]  # (M, _N_STATIC_POTION)
            pt_var = var_tok[tok_idx_clamped]  # (M, 4): dmg, blk, drw, hpl
            pt_blk_raw = torch.where(pt_var[:, 1] > 0.0, pt_var[:, 1], ps[:, _SP_BLK_BASE])
            pt_blk_eff = torch.where(
                ps[:, _SP_IS_FORTIFIER] > 0.5,
                2.0 * seat_blk_b[b_tok],
                pt_blk_raw,
            )
            pt_dmg_eff = torch.where(pt_var[:, 0] > 0.0, pt_var[:, 0], ps[:, _SP_DMG_BASE])
            pt_draw_eff = torch.where(pt_var[:, 2] > 0.0, pt_var[:, 2], ps[:, _SP_DRAW_BASE])

            hp_loss_min_tok = turn_hp_loss_min_b[b_tok]
            pot_blk_covers = p_use & (pt_blk_eff >= hp_loss_min_tok) & (hp_loss_min_tok > 0.0)
            pot_blk_ratio = torch.where(
                p_use & (pt_blk_eff > 0.0) & (hp_loss_min_tok > 0.0),
                (pt_blk_eff / hp_loss_min_tok.clamp_min(1.0)).clamp(0.0, 2.0),
                0.0,
            )
            pot_saves_lethal = p_use & turn_lethal_min_b[b_tok] & (ps[:, _SP_IS_DEF_SAVE] > 0.5)
            pot_kills_atk = p_use & (pt_dmg_eff > 0.0) & (pt_dmg_eff >= min_atk_tokill_b[b_tok])
            if self.bugfix_1204:
                has_playable_atk_now = (n_play_atk_b[b_tok] >= 0.5) & (
                    (seat_en_b[b_tok] > 0.0) | (n_play_zero_atk_b[b_tok] >= 0.5)
                )
                is_attack_pot = (pt_id == self._id_p_attack_pot) & (self._id_p_attack_pot > 0)
                pot_generates_free_atk = is_attack_pot & (seat_hand_b[b_tok] < 9.5)
                buff_pot_wasted = (
                    p_use
                    & (ps[:, _SP_IS_ATK_BUFF] > 0.5)
                    & (~has_playable_atk_now)
                    & (~pot_generates_free_atk)
                )
            else:
                buff_pot_wasted = (
                    p_use
                    & (ps[:, _SP_IS_ATK_BUFF] > 0.5)
                    & ((n_play_atk_b[b_tok] < 0.5) | (seat_en_b[b_tok] <= 0.0))
                )
            pot_poison_overkill = p_use & (ps[:, _SP_IS_POISON_DOOM] > 0.5) & all_foes_poison_lethal_b[b_tok]
            pot_free_refill = p_use & pot_free_refill_b[b_tok]
            pot_belt_buckle_last = p_use & owns_belt_buckle_b[b_tok] & (held_owned_pots_b[b_tok] <= 1.5)
            pot_reptile_atks = p_use & owns_reptile_trinket_b[b_tok] & (n_play_atk_b[b_tok] > 0.5)
            pot_boss1_of_2 = p_use & is_act3_boss1_b[b_tok]
            pots_rem_after_norm = (held_usable_pots_b[b_tok] - 1.0).clamp(0.0, 4.0) / 4.0
            pot_boss1_rem_after = torch.where(pot_boss1_of_2, pots_rem_after_norm, 0.0)
            pot_final_boss = p_use & is_final_boss_b[b_tok]
            pot_draw_overflow = torch.where(
                p_use & (ps[:, _SP_IS_DRAW] > 0.5) & (pt_draw_eff > 0.0),
                ((seat_hand_b[b_tok] + pt_draw_eff) - 10.0).clamp(0.0, 5.0) / 5.0,
                0.0,
            )
            pot_energy_unneeded = (
                p_use
                & (ps[:, _SP_IS_ENERGY] > 0.5)
                & (seat_hand_b[b_tok] > 0.0)
                & (seat_en_b[b_tok] >= sum_play_costs_b[b_tok])
            )
            pot_debuff_blocked = p_use & (
                ((ps[:, _SP_IS_DEBUFF] > 0.5) & all_foes_artifact_b[b_tok])
                | ((pt_dmg_eff > 0.0) & all_foes_intang_b[b_tok])
            )
            pot_surv_urg = p_use & (hp_loss_min_tok > 0.0) & (hp_loss_min_tok >= 0.25 * seat_hp_b[b_tok])

            potion_feat = torch.stack(
                [
                    pot_blk_covers.float(),        # 0
                    pot_blk_ratio,                 # 1
                    pot_saves_lethal.float(),      # 2
                    pot_kills_atk.float(),         # 3
                    buff_pot_wasted.float(),       # 4
                    pot_poison_overkill.float(),   # 5
                    pot_free_refill.float(),       # 6
                    pot_belt_buckle_last.float(),  # 7
                    pot_reptile_atks.float(),      # 8
                    pot_boss1_of_2.float(),        # 9
                    pot_boss1_rem_after,           # 10
                    pot_final_boss.float(),        # 11
                    pot_draw_overflow,             # 12
                    pot_energy_unneeded.float(),   # 13
                    pot_debuff_blocked.float(),    # 14
                    pot_surv_urg.float(),          # 15
                ],
                dim=1,
            ) * p_use.float().unsqueeze(1)  # (M, 16)

            # ---- 9. Ent.GLOBAL combat-wide tactical summary (B, 20), strictly 0 out of combat ----
            boss1_hp_buf_b = torch.where(
                is_act3_boss1_b,
                (seat_hp_frac_b - 0.65).clamp(-1.0, 1.0),
                0.0,
            )
            has_hand_eot_b = hand_eot_status_dmg_b > 0.0
            enemy_atk_plus_eot_b = turn_incoming_b + hand_eot_status_dmg_b
            hand_eot_unblocked_deficit_b = torch.where(
                has_hand_eot_b,
                (enemy_atk_plus_eot_b - seat_blk_b).clamp(0.0, 40.0) / 40.0,
                0.0,
            )
            eot_unblocked_safe_to_play_b = (hand_eot_unblocked_deficit_b > 0.0) & (~aeonglass_wp_is_one_b)
            held_usable_pots_norm_b = (held_usable_pots_b / 4.0).clamp(0.0, 2.0)
            any_armed_doubler_b = (
                echo_armed_b
                | burst_armed_b
                | dup_armed_b
                | otp_armed_b
                | blk_doubler_armed_b
                | pen_nib_armed_b
            )

            g_feat = torch.stack(
                [
                    is_act3_boss1_b.float(),                                     # 0
                    is_final_boss_b.float(),                                     # 1
                    boss1_hp_buf_b,                                              # 2
                    (hand_eot_status_dmg_b / 30.0).clamp(0.0, 3.0),              # 3
                    hand_eot_unblocked_deficit_b,                                # 4
                    aeonglass_wp_left_norm_b,                                    # 5
                    aeonglass_wp_is_one_b.float(),                               # 6
                    eot_unblocked_safe_to_play_b.float(),                        # 7
                    dread_t1_cliff_b.float(),                                    # 8
                    held_usable_pots_norm_b,                                     # 9
                    torch.where(is_act3_boss1_b, held_usable_pots_norm_b, 0.0),  # 10
                    torch.where(is_final_boss_b, held_usable_pots_norm_b, 0.0),  # 11
                    any_zero_eff_x_b.float(),                                    # 12
                    any_armed_doubler_b.float(),                                 # 13
                    (n_play_atk_b / 5.0).clamp(0.0, 2.0),                        # 14
                    (n_play_blk_b / 5.0).clamp(0.0, 2.0),                        # 15
                    ((10.0 - seat_hand_b) / 10.0).clamp(0.0, 1.0),               # 16
                    any_foe_expl_warn_b.float(),                                 # 17
                    any_foe_slippery_b.float(),                                  # 18
                    (any_foe_enrage_b | any_foe_asleep_b).float(),               # 19
                ],
                dim=1,
            ) * in_combat_f.unsqueeze(1)  # (B, 20)

            return card_feat, potion_feat, creature_feat, g_feat

    def project_features(
        self,
        card_feat: Tensor,
        potion_feat: Tensor,
        creature_feat: Tensor,
        g_feat: Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable projection of pre-extracted CombatTacticalV2 features into ``out_dtype``."""
        ent_delta = F.linear(
            torch.cat([card_feat, potion_feat, creature_feat], dim=1).to(out_dtype),
            torch.cat(
                [
                    self.card_in.weight.to(out_dtype),
                    self.potion_in.weight.to(out_dtype),
                    self.creature_in.weight.to(out_dtype),
                ],
                dim=1,
            ),
        )
        g_dt = g_feat.to(out_dtype)
        g_pre_delta = F.linear(g_dt, self.global_in.weight.to(out_dtype))
        g_post_delta = F.linear(g_dt, self.global_post.weight.to(out_dtype))
        return ent_delta, g_pre_delta, g_post_delta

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
        """Return ``(ent_delta (M, d), g_pre_delta (B, d), g_post_delta (B, d))`` in ``out_dtype``."""
        card_feat, potion_feat, creature_feat, g_feat = self.extract_features(
            types, raw, rel, dest, B, T, shared=shared
        )
        return self.project_features(card_feat, potion_feat, creature_feat, g_feat, out_dtype)
