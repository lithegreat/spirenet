"""Zero-initialized pure-Python Class & Deck Mechanism Module (``model.class_deck_mech = True``).

Pure-Python, 100% public-information residual module (ZERO C# / Host / Protocol / Tokenizer wire-format
changes; legacy ``ClassMech`` / ``TacticalMech`` / ``RelicMech`` / ``FoolMech`` / ``CrystalMech`` untouched)
closing verified STS2 v0.114.0 representation gaps across all 6 characters and cross-class mechanics:

1. **Per-Card Archetype & Legacy-Correction Features (``card_in: 56 -> d_model``, onto ``Ent.CARD``)**:
   - 54 deterministic static channels built from exact v0.114.0 card IDs + ``catalog.json`` across all 6
     characters (Regent 8, Ironclad 7, Necrobinder 9, Silent 8, Defect 11, Fool complement 4) PLUS 7 exact
     linear cancellation channels for legacy ``ClassMech`` text-heuristic mislabels (``RADIATE`` false
     ``C_STAR_GEN``, ``NEUROSURGE`` false ``C_DOOM``, ``RIGHT_HAND_HAND`` false ``C_DISCARD_SYN``,
     ``ACCURACY``/``PHANTOM_BLADES`` false ``C_SHIV_GEN``, ``LEADING_STRIKE``/``BLADE_SYMPHONY`` false
     ``C_SHIV_PAYOFF``, ``HYPERBEAM`` false ``C_ORB_FOCUS``, ``BARRAGE`` false ``C_ORB_CHANNEL``).
   - 2 live ``HISTORY_COURSE`` per-card combat features on playable Attack cards in ``Zone.HAND``:
     (1) strictly cheaper than the max-cost playable Attack in hand, and
     (2) strictly cheaper than the cached ``HISTORY_COURSE`` Attack in ``Ent.PUB_CARD_META`` (when
     ``layout.public_inputs_v2`` is enabled; cleanly ``0.0`` otherwise).

2. **0-Hop ``Zone.DECK`` Archetype Density & Combat Pile/Power Globals (``global_in`` & ``global_post: 82 -> d_model``)**:
   - 48 deck composition channels weighted by ``CardCol.COUNT`` (``Zone.DECK`` out of combat; ``Zone.HAND..PLAY``
     in combat) active across ``CARD_REWARD``, ``SHOP``, ``REST``, ``EVENT``, ``CARD_SELECT``, and ``COMBAT``
     (47 archetype channels across all 6 classes including ``F_MELODY_PAYOFF`` + 1 total deck size).
   - 34 live combat state channels (strictly ``0.0`` out of combat):
     - Regent: ``SOVEREIGN_BLADE`` presence/damage/replay across ``HAND + DRAW + DISCARD + PLAY``, all 5
       Sovereign Blade powers (``PARRY``, ``SEEKING_EDGE``, ``SWORD_SAGE``, ``FURNACE`` on player;
       ``CONQUEROR_POWER`` on enemy), and Star/Creation engine powers.
     - Necrobinder: ``souls_in_exhaust``, ``ethereal_in_exhaust``, ``player_doom`` amount / ratio vs HP /
       lethal warning (``NEUROSURGE`` safety), and ``Osty`` alive / HP / Max HP (``SACRIFICE``/``PROTECTOR``).
     - Fool: all 9 powers missed by ``FoolMech`` (``MOTIF``, ``MYTHIC_FORM``, ``HIDDEN_ROOTS``, ``ARCHERY``,
       ``TUNE``, ``VIOLENT_CHORD``, ``ALL_IS_WELL``, ``ENNUI``, ``ECSTASY``).
     - Cross-class / corrected relic globals: ``HP_LOSS_EVENTS_COMBAT``, ``NO_DRAW_POWER``, ``HISTORY_COURSE``,
       ``STONE_CALENDAR`` true Turn-7 armed, ``RUNIC_PYRAMID``, and ``PAELS_TEARS``.

3. **Zero-Init Correction Channels for ``TacticalMech`` & ``RelicMech`` Bugs**:
   - ``power_in: 12 -> d_model`` onto ``Ent.POWER``: exact separation of the 10 TRUE countdown powers vs
     the 30 scaling/trigger powers mislabeled ``PW_COUNTDOWN`` by ``tactical_mech.py:232`` (including
     ``FEEL_NO_PAIN``, ``RUPTURE``, ``CRIMSON_MANTLE``, ``DEMON_FORM``, ``RAGE``, ``PLATING``, ``SHROUD``,
     ``SPIRIT_OF_ASH``, ``DANSE_MACABRE``, ``AFTERIMAGE``, ``THE_HUNT``, ``COOLANT``), plus ``NO_DRAW_POWER``,
     ``PAGESTORM_POWER``, ``JUGGERNAUT_POWER``, ``PHANTOM_BLADES_POWER``, ``CHO_BARBS_POWER``, temp Focus
     powers (``HOTFIX``, ``SYNCHRONIZE``, ``FOCUSED_STRIKE``, ``HYPERBEAM_FOCUS_DOWN``), Regent's 5 Blade
     powers, Fool's 9 missed powers, and live imminent true-countdown flag (``amt <= 1``).
   - ``relic_in: 12 -> d_model`` onto ``Ent.RELIC``: ``STONE_CALENDAR`` true Turn-7 armed
     (``Status == Active``) + Turn-6 false-armed cancellation, ``RUNIC_PYRAMID`` (``retain_hand``),
     ``PAELS_TEARS`` (``conserve_energy``), true remaining countdown for ``SILVER_CRUCIBLE`` (3),
     ``PUMPKIN_CANDLE`` (5), and ``TEA_OF_DISCOURTESY`` (1), false-flag fixes for ``BRIMSTONE``,
     ``BOUND_PHYLACTERY``, ``PHYLACTERY_UNBOUND``, ``FUNERARY_MASK``, ``UNDYING_SIGIL``, and untagged
     class-synergy relics.

4. **``RELIC_TRADER`` Pure-Python ``(LOSE, GAIN)`` Asymmetry Fix (``option_in: 79 -> d_model``, onto ``Ent.OPTION``)**:
   - On ``Kind.EVENT`` when ``EVENT_ID == RELIC_TRADER`` (100% public), matches each ``Ent.OPTION``'s child
     ``Ent.REF`` (``RefCategory.RELIC``) against acting-seat ``RELICS(Zone.OWNED)`` (including ``USED_UP``):
     owned -> ``LOSE`` relic, unowned -> ``GAIN`` relic.
   - Feeds separate static 22-dim relic descriptors + separate learned ``lose_relic_emb(V_relic, 16)`` &
     ``gain_relic_emb(V_relic, 16)`` + ``(has_lose, has_gain, lose_is_used_up)`` through zero-init
     ``option_in(79 -> d_model, bias=False)``. Strictly ``0.0`` at Step 0 and on all non-``RELIC_TRADER`` frames.

Design guarantees:
  - Exact ``0.0`` Step-0 forward parity (bit-exact on CPU & CUDA in fp32 and bf16).
  - Static tensor shapes, zero ``.item()``, zero data-dependent Python branches: ``torch.compile(fullgraph=True)``
    and CUDA ``GraphRunner`` bf16 safe.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .class_mech import (
    C_DISCARD_SYN,
    C_DOOM,
    C_ORB_CHANNEL,
    C_ORB_FOCUS,
    C_SHIV_GEN,
    C_SHIV_PAYOFF,
    C_STAR_GEN,
    parse_card_mech,
)
from .fool_mech import TAROT_CARDS
from .relic_mech import S_ENERGY, S_HP, MechShared, MechSlots, build_mech_shared
from .schema import (
    CardCol,
    CostFlag,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    ItemZone,
    Kind,
    PowerCol,
    PubCardMetaCol,
    PubCardMetaFlag,
    PubCardMetaRole,
    RefCategory,
    RefCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    VarCol,
    VarFlag,
    Zone,
)
from .tactical_mech import PW_COUNTDOWN, load_localization_tables, parse_power_mech
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

# --------------------------------------------------------------------------- seeds & dimensions

CLASS_DECK_MECH_INIT_SEED = 0x43444D43  # "CDMC"

# CardKeyword bit positions in CardCol.KEYWORD_BITS (bit (k-1) = CardKeyword k, k = 1..7)
ETHEREAL_KEYWORD_BIT = 1 << 1  # CardKeyword.Ethereal == 2 -> bit 1
SLY_KEYWORD_BIT = 1 << 5       # CardKeyword.Sly == 6 -> bit 5

# Per-card dimensions
N_CD_CARD_ARCH = 47
N_CD_CARD_FIX = 7
N_CD_CARD_STATIC = N_CD_CARD_ARCH + N_CD_CARD_FIX  # 54
N_CD_CARD_LIVE = 2  # HISTORY_COURSE: (1) cheaper than hand max attack, (2) cheaper than cached attack
CD_CARD_IN_DIM = N_CD_CARD_STATIC + N_CD_CARD_LIVE  # 56

# Per-power dimensions
N_CD_POWER_STATIC = 11
N_CD_POWER_LIVE = 1
CD_POWER_IN_DIM = N_CD_POWER_STATIC + N_CD_POWER_LIVE  # 12

# Per-relic dimensions
N_CD_RELIC_STATIC = 6
N_CD_RELIC_LIVE = 6
CD_RELIC_IN_DIM = N_CD_RELIC_STATIC + N_CD_RELIC_LIVE  # 12

# RELIC_TRADER per-option dimensions
N_TRADER_RELIC_DESC = 22  # rarity(7) + pool(8) + traits(7)
N_TRADER_OPT_META = 3     # has_lose, has_gain, lose_is_used_up
N_TRADER_OPT_STATIC = N_TRADER_OPT_META + 2 * N_TRADER_RELIC_DESC  # 47
D_TRADER_EMB = 16
CD_OPTION_IN_DIM = N_TRADER_OPT_STATIC + 2 * D_TRADER_EMB  # 79

# Global dimensions (0-hop deck density + combat pile/power/relic states)
CD_GLOBAL_DECK_DIM = N_CD_CARD_ARCH + 1  # 47 archetype densities + 1 total deck count = 48
CD_GLOBAL_COMBAT_DIM = 34
CD_GLOBAL_IN_DIM = CD_GLOBAL_DECK_DIM + CD_GLOBAL_COMBAT_DIM  # 82

# --------------------------------------------------------------------------- static card column indices (54)

# Regent (8)
CD_REG_CREATION_GEN = 0
CD_REG_CREATION_PAYOFF = 1
CD_REG_FORGE_GEN = 2
CD_REG_SB_PAYOFF = 3
CD_REG_TRUE_STAR_GEN = 4
CD_REG_STAR_PAYOFF = 5
CD_REG_MINION_TOKEN = 6
CD_REG_COLORLESS_TOP_SKILL = 7

# Ironclad (7)
CD_IC_EXHAUST_ENGINE = 8
CD_IC_EXHAUST_PAYOFF = 9
CD_IC_SELF_DMG_GEN = 10
CD_IC_SELF_DMG_PAYOFF = 11
CD_IC_STR_MULTIHIT_AOE = 12
CD_IC_VULN_SYNERGY = 13
CD_IC_BLOCK_SCALE = 14

# Necrobinder (9)
CD_NEC_DOOM_GEN = 15
CD_NEC_DOOM_PAYOFF = 16
CD_NEC_SOUL_GEN = 17
CD_NEC_SOUL_PAYOFF = 18
CD_NEC_OSTY_ATTACK = 19
CD_NEC_OSTY_PAYOFF = 20
CD_NEC_ETHEREAL = 21
CD_NEC_ETHEREAL_PAYOFF = 22
CD_NEC_HIGHCOST_UTIL = 23

# Silent (8)
CD_SIL_POISON_GEN = 24
CD_SIL_POISON_PAYOFF = 25
CD_SIL_TRUE_SHIV_GEN = 26
CD_SIL_SHIV_PAYOFF = 27
CD_SIL_SLY_DISCARD_GEN = 28
CD_SIL_SLY_DISCARD_PAYOFF = 29
CD_SIL_DRAW_ENGINE = 30
CD_SIL_COMBO_HIGHVAL = 31

# Defect (11)
CD_DEF_TRUE_FOCUS = 32
CD_DEF_ORB_SLOT = 33
CD_DEF_ORB_FROST = 34
CD_DEF_ORB_LIGHTNING = 35
CD_DEF_ORB_DARK = 36
CD_DEF_ORB_PLASMA_ENERGY = 37
CD_DEF_ORB_GLASS = 38
CD_DEF_ORB_PAYOFF_EVOKE = 39
CD_DEF_STATUS_ENGINE = 40
CD_DEF_ZERO_CLAW = 41
CD_DEF_POWER_ENGINE = 42

# Fool complement (4)
CD_FOOL_MELODY_PAYOFF = 43
CD_FOOL_AIM_BURST = 44
CD_FOOL_SADNESS_JOY = 45
CD_FOOL_KI_STRETCH_TAROT = 46

# Legacy ClassMech exact linear cancellation channels (7)
CD_FIX_FALSE_STAR_GEN = 47
CD_FIX_FALSE_DOOM = 48
CD_FIX_FALSE_DISCARD = 49
CD_FIX_FALSE_SHIV_GEN = 50
CD_FIX_FALSE_SHIV_PAYOFF = 51
CD_FIX_FALSE_FOCUS = 52
CD_FIX_FALSE_ORB_CHANNEL = 53

# Live HISTORY_COURSE per-card indices (within 56-dim card_feat)
CD_LIVE_HC_CHEAPER_HAND_MAX = 54
CD_LIVE_HC_CHEAPER_CACHED = 55

# Power correction column indices (12)
PC_TRUE_COUNTDOWN = 0
PC_FIX_FALSE_COUNTDOWN = 1
PC_NO_DRAW_DEBUFF = 2
PC_FIX_FALSE_ORB = 3
PC_FIX_FALSE_EXHAUST = 4
PC_FIX_FALSE_BLK_PERSIST = 5
PC_TRUE_THORNS = 6
PC_TEMP_FOCUS_POS = 7
PC_TEMP_FOCUS_NEG = 8
PC_REGENT_BLADE_POWER = 9
PC_FOOL_MISSED_POWER = 10
PC_LIVE_TRUE_CD_IMMINENT = 11

# Relic correction column indices (12)
RC_RETAIN_HAND = 0
RC_CONSERVE_ENERGY = 1
RC_FIX_FALSE_CNT_TURN = 2
RC_FIX_FALSE_REWARD_DRAW = 3
RC_FIX_FALSE_REWARD_DMG = 4
RC_CLASS_SYNERGY_UNTAGGED = 5
RC_LIVE_STONE_CAL_ARMED = 6
RC_LIVE_STONE_CAL_FALSE_T6 = 7
RC_LIVE_CD_IS_COUNTDOWN = 8
RC_LIVE_CD_REMAINING_NORM = 9
RC_LIVE_CD_LAST_CHARGE = 10
RC_LIVE_CD_EXHAUSTED = 11

# Global combat indices (offset by CD_GLOBAL_DECK_DIM = 48)
GC_DECK_TOTAL = 47
GC_SB_IN_HAND = 48
GC_SB_IN_DRAW_DISCARD = 49
GC_SB_ANYWHERE_CNT = 50
GC_SB_MAX_TOTAL_DMG = 51
GC_SB_MAX_REPLAY = 52
GC_PW_PARRY = 53
GC_PW_SEEKING_EDGE = 54
GC_PW_SWORD_SAGE = 55
GC_PW_CONQUEROR_ENEMY = 56
GC_PW_FURNACE = 57
GC_NEC_SOULS_EXHAUST = 58
GC_NEC_ETHEREAL_EXHAUST = 59
GC_NEC_PLAYER_DOOM_AMT = 60
GC_NEC_PLAYER_DOOM_VS_HP = 61
GC_NEC_PLAYER_DOOM_LETHAL = 62
GC_NEC_OSTY_ALIVE = 63
GC_NEC_OSTY_HP = 64
GC_FOOL_PW_MOTIF = 65
GC_FOOL_PW_MYTHIC_FORM = 66
GC_FOOL_PW_HIDDEN_ROOTS = 67
GC_FOOL_PW_ARCHERY = 68
GC_FOOL_PW_TUNE = 69
GC_FOOL_PW_VIOLENT_CHORD = 70
GC_FOOL_PW_ALL_IS_WELL = 71
GC_FOOL_PW_ENNUI = 72
GC_FOOL_PW_ECSTASY = 73
GC_NEC_OSTY_MAX_HP = 74
GC_IC_HP_LOSS_COMBAT = 75
GC_HAS_NO_DRAW = 76
GC_OWNS_HISTORY_COURSE = 77
GC_STONE_CAL_ARMED_T7 = 78
GC_OWNS_RUNIC_PYRAMID = 79
GC_OWNS_PAELS_TEARS = 80
GC_REG_STAR_CREATION_PW = 81

# --------------------------------------------------------------------------- verified v0.114.0 canonical ID sets

# ---- Regent ----
_REG_CREATION_GEN: frozenset[str] = frozenset({
    "BEGONE", "BUNDLE_OF_JOY", "CHARGE", "COLLISION_COURSE", "CRASH_LANDING",
    "GUARDS", "HEIRLOOM_HAMMER", "LARGESSE", "MANIFEST_AUTHORITY", "QUASAR",
    "SPECTRUM_SHIFT",
})
_REG_CREATION_PAYOFF: frozenset[str] = frozenset({
    "ARSENAL", "HEIRLOOM_HAMMER", "PILLAR_OF_CREATION", "SUPERMASSIVE",
})
_REG_FORGE_GEN: frozenset[str] = frozenset({
    "BEAT_INTO_SHAPE", "BIG_BANG", "BULWARK", "CONQUEROR", "FURNACE",
    "HAMMER_TIME", "REFINE_BLADE", "SEEKING_EDGE", "SPOILS_OF_BATTLE",
    "SUMMON_FORTH", "THE_SMITH", "WROUGHT_IN_WAR",
})
_REG_SB_PAYOFF: frozenset[str] = frozenset({
    "BEAT_INTO_SHAPE", "CONQUEROR", "FURNACE", "PARRY", "REFINE_BLADE",
    "SEEKING_EDGE", "SOVEREIGN_BLADE", "SUMMON_FORTH", "SWORD_SAGE",
    "THE_SMITH", "WROUGHT_IN_WAR",
})
_REG_TRUE_STAR_GEN: frozenset[str] = frozenset({
    "BIG_BANG", "CONVERGENCE", "GATHER_LIGHT", "GENESIS", "GLOW",
    "HIDDEN_CACHE", "KNOCKOUT_BLOW", "ROYAL_GAMBLE", "SHINING_STRIKE",
    "SOLAR_STRIKE", "THE_SEALED_THRONE", "VENERATE",
})
_REG_STAR_PAYOFF: frozenset[str] = frozenset({
    "ALIGNMENT", "ASTRAL_PULSE", "BLACK_HOLE", "CHILD_OF_THE_STARS",
    "CLOAK_OF_STARS", "COMET", "CONSTELLATION", "CRESCENT_SPEAR",
    "DECISIONS_DECISIONS", "DEVASTATE", "DYING_STAR", "FALLING_STAR",
    "GAMMA_BLAST", "GENESIS", "GUIDING_STAR", "METEOR_SHOWER", "NEUTRON_AEGIS",
    "PARTICLE_WALL", "QUASAR", "RADIATE", "REFLECT", "RESONANCE",
    "ROYAL_GAMBLE", "SEVEN_STARS", "STARDUST", "THE_SEALED_THRONE", "THE_SMITH",
})
_REG_MINION_TOKEN: frozenset[str] = frozenset({
    "BEGONE", "CHARGE", "GUARDS", "MINION_DIVE_BOMB", "MINION_SACRIFICE",
    "MINION_STRIKE",
})
_REG_TOP_SKILL_UTIL: frozenset[str] = frozenset({
    "BOMBARDMENT", "COSMIC_INDIFFERENCE", "FOREGONE_CONCLUSION", "GLIMMER",
    "HEAVENLY_DRILL", "I_AM_INVINCIBLE", "KINGLY_KICK", "KINGLY_PUNCH",
    "LUNAR_BLAST", "MAKE_IT_SO", "MONOLOGUE", "ORBIT", "PALE_BLUE_DOT",
    "PHOTON_CUT", "SHINING_STRIKE", "TYRANNY", "VOID_FORM",
})

# ---- Ironclad ----
_IC_EXHAUST_ENGINE: frozenset[str] = frozenset({
    "BRAND", "BURNING_PACT", "CINDER", "CORRUPTION", "FIEND_FIRE",
    "FORGOTTEN_RITUAL", "HAVOC", "PURITY", "SECOND_WIND", "STOKE", "THRASH",
    "TRUE_GRIT",
})
_IC_EXHAUST_PAYOFF: frozenset[str] = frozenset({
    "ASHEN_STRIKE", "BOMBARDMENT", "CORRUPTION", "DARK_EMBRACE",
    "DRUM_OF_BATTLE", "EVIL_EYE", "FEEL_NO_PAIN", "FIEND_FIRE",
    "FORGOTTEN_RITUAL", "HOWL_FROM_BEYOND", "MIDNIGHT", "PACTS_END",
    "SECOND_WIND", "STOKE",
})
_IC_SELF_DMG_GEN: frozenset[str] = frozenset({
    "BLOODLETTING", "BLOOD_WALL", "BRAND", "BREAKTHROUGH", "CRIMSON_MANTLE",
    "DEMONIC_SHIELD", "HEMOKINESIS", "INFERNO", "OFFERING",
})
_IC_SELF_DMG_PAYOFF: frozenset[str] = frozenset({
    "BLOOD_WALL", "INFERNO", "RUPTURE", "SPITE", "TEAR_ASUNDER",
})
_IC_STR_MULTIHIT_AOE: frozenset[str] = frozenset({
    "ANGER", "BLAZE", "BRAND", "BREAKTHROUGH", "CONFLAGRATION", "DEMON_FORM",
    "DOMINATE", "FIEND_FIRE", "FIGHT_ME", "HOWL_FROM_BEYOND", "INFLAME",
    "JUGGLING", "ONE_TWO_PUNCH", "OUTRAGE", "PACTS_END", "PILLAGE", "PROWESS",
    "RAMPAGE", "RUPTURE", "SETUP_STRIKE", "SPITE", "STOMP", "SWORD_BOOMERANG",
    "TEAR_ASUNDER", "THRASH", "THUNDERCLAP", "TWIN_STRIKE", "WHIRLWIND",
})
_IC_VULN_SYNERGY: frozenset[str] = frozenset({
    "BASH", "BREAK", "BULLY", "COLOSSUS", "CRUELTY", "DISMANTLE", "DOMINATE",
    "MOLTEN_FIST", "TAUNT", "THUNDERCLAP", "TREMBLE", "UPPERCUT", "VICIOUS",
})
_IC_BLOCK_SCALE: frozenset[str] = frozenset({
    "ARMAMENTS", "BARRICADE", "BLOOD_WALL", "BODY_SLAM", "COLOSSUS",
    "CRIMSON_MANTLE", "DEMONIC_SHIELD", "EVIL_EYE", "EXPECT_A_FIGHT",
    "FEEL_NO_PAIN", "FLAME_BARRIER", "IMPERVIOUS", "JUGGERNAUT", "RAGE",
    "SECOND_WIND", "SHRUG_IT_OFF", "STONE_ARMOR", "UNMOVABLE",
})

# ---- Necrobinder ----
_NEC_DOOM_GEN: frozenset[str] = frozenset({
    "BLIGHT_STRIKE", "COUNTDOWN", "DEATH", "DEATHBRINGER", "END_OF_DAYS",
    "NEGATIVE_PULSE", "NO_ESCAPE", "OBLIVION", "REAPER_FORM", "SCOURGE",
    "UNDERWORLD",
})
_NEC_DOOM_PAYOFF: frozenset[str] = frozenset({
    "BLIGHT_STRIKE", "DEATHS_DOOR", "END_OF_DAYS", "MISERY", "NEGATIVE_PULSE",
    "NO_ESCAPE", "REAPER_FORM", "SHROUD", "SLEIGHT_OF_FLESH", "TIMES_UP",
})
_NEC_SOUL_GEN: frozenset[str] = frozenset({
    "CAPTURE_SPIRIT", "DIRGE", "GLIMPSE_BEYOND", "GRAVE_WARDEN", "REAVE",
    "SEANCE", "SEVERANCE", "SOUL", "SOULBOUND",
})
_NEC_SOUL_PAYOFF: frozenset[str] = frozenset({
    "DEVOUR_LIFE", "HAUNT", "SOULBOUND", "SOUL_STORM",
})
_NEC_OSTY_ATTACK: frozenset[str] = frozenset({
    "BONE_SHARDS", "FETCH", "FLATTEN", "HIGH_FIVE", "POKE", "PROTECTOR",
    "RATTLE", "RIGHT_HAND_HAND", "SENTRY_MODE", "SIC_EM", "SNAP", "SQUEEZE",
    "SWEEPING_GAZE", "UNLEASH",
})
_NEC_OSTY_PAYOFF: frozenset[str] = frozenset({
    "AFTERLIFE", "BODYGUARD", "BONE_SHARDS", "CALCIFY", "CLEANSE",
    "DEVOUR_LIFE", "DIRGE", "FLATTEN", "INVOKE", "LEGION_OF_BONE",
    "NECRO_MASTERY", "PROTECTOR", "PULL_AGGRO", "RATTLE", "REANIMATE",
    "SACRIFICE", "SENTRY_MODE", "SIC_EM", "SPUR", "SQUEEZE", "UNLEASH",
})
_NEC_ETHEREAL_EXTRA: frozenset[str] = frozenset({
    "CALL_OF_THE_VOID", "SCULPTING_STRIKE",
})
_NEC_ETHEREAL_PAYOFF: frozenset[str] = frozenset({
    "BANSHEES_CRY", "CALL_OF_THE_VOID", "EIDOLON", "PAGESTORM",
    "PULL_FROM_BELOW", "SCULPTING_STRIKE", "SPIRIT_OF_ASH", "VEILPIERCER",
})
_NEC_HIGHCOST_UTIL: frozenset[str] = frozenset({
    "BORROWED_TIME", "BURY", "CACOPHONY", "DANSE_MACABRE", "DEATH_MARCH",
    "DEBILITATE", "DELAY", "DRAIN_POWER", "DREDGE", "ERADICATE",
    "FORBIDDEN_GRIMOIRE", "FRIENDSHIP", "GRAVEBLAST", "HANG", "MELANCHOLY",
    "MISERY", "NEUROSURGE", "PUTREFY", "REAP", "RIGHT_HAND_HAND",
    "SHARED_FATE", "SLEIGHT_OF_FLESH", "SOW", "THE_SCYTHE", "TRANSFIGURE",
    "UNDEATH", "WISP",
})

# ---- Silent ----
_SIL_POISON_GEN: frozenset[str] = frozenset({
    "BOUNCING_FLASK", "BUBBLE_BUBBLE", "CONCOCT", "CORROSIVE_WAVE",
    "DEADLY_POISON", "ENVENOM", "HAZE", "NOXIOUS_FUMES", "OUTBREAK",
    "POISONED_STAB", "SNAKEBITE",
})
_SIL_POISON_PAYOFF: frozenset[str] = frozenset({
    "ACCELERANT", "BUBBLE_BUBBLE", "CORROSIVE_WAVE", "ENVENOM", "MIRAGE",
    "OUTBREAK",
})
_SIL_TRUE_SHIV_GEN: frozenset[str] = frozenset({
    "BLADE_DANCE", "BLADE_OF_INK", "BLADE_SYMPHONY", "CLOAK_AND_DAGGER",
    "FAN_OF_KNIVES", "HIDDEN_DAGGERS", "INFINITE_BLADES", "LEADING_STRIKE",
    "SHIV", "STORM_OF_STEEL", "THE_MOON", "UP_MY_SLEEVE",
})
_SIL_SHIV_PAYOFF: frozenset[str] = frozenset({
    "ACCURACY", "AFTERIMAGE", "ENVENOM", "FAN_OF_KNIVES", "FINISHER",
    "KNIFE_TRAP", "PHANTOM_BLADES", "SERPENT_FORM", "SHIV", "STRANGLE",
    "TRACKING", "UP_MY_SLEEVE",
})
_SIL_SLY_DISCARD_GEN: frozenset[str] = frozenset({
    "ACROBATICS", "CALCULATED_GAMBLE", "DAGGER_THROW", "HAND_TRICK",
    "HIDDEN_DAGGERS", "MASTER_PLANNER", "PREPARED", "SHADOW_STEP",
    "STORM_OF_STEEL", "SURVIVOR", "THE_HERMIT", "TOOLS_OF_THE_TRADE",
    "WHEEL_OF_FORTUNE",
})
_SIL_SLY_DISCARD_PAYOFF: frozenset[str] = frozenset({
    "ABRASIVE", "FLICK_FLACK", "HAND_TRICK", "MASTER_PLANNER", "MEMENTO_MORI",
    "REFLEX", "RICOCHET", "SNEAKY", "TACTICIAN", "UNTOUCHABLE",
})
_SIL_DRAW_ENGINE: frozenset[str] = frozenset({
    "ACROBATICS", "ADRENALINE", "BACKFLIP", "CALCULATED_GAMBLE",
    "CORROSIVE_WAVE", "DAGGER_THROW", "ESCAPE_PLAN", "EXPERTISE",
    "GRAND_FINALE", "MURDER", "PREDATOR", "PREPARED", "REFLEX", "SPEEDSTER",
    "TOOLS_OF_THE_TRADE", "WELL_LAID_PLANS",
})
_SIL_COMBO_HIGHVAL: frozenset[str] = frozenset({
    "ADRENALINE", "AFTERIMAGE", "ASSASSINATE", "BACKSTAB", "BLUR",
    "BULLET_TIME", "BURST", "CORROSIVE_WAVE", "ECHOING_SLASH", "EXPOSE",
    "FLECHETTES", "FOOTWORK", "MALAISE", "NIGHTMARE", "PIERCING_WAIL",
    "PINPOINT", "POUNCE", "SERPENT_FORM", "SHADOWMELD", "SHADOW_STEP",
    "SIDESTEP", "SKEWER", "STRANGLE", "THE_HUNT", "TRACKING",
    "WELL_LAID_PLANS", "WRAITH_FORM",
})

# ---- Defect ----
_DEF_TRUE_FOCUS: frozenset[str] = frozenset({
    "BIASED_COGNITION", "DEFRAGMENT", "FOCUSED_STRIKE", "HOTFIX",
    "SYNCHRONIZE",
})
_DEF_ORB_SLOT_POS: frozenset[str] = frozenset({
    "CAPACITOR", "MODDED", "THE_MAGICIAN",
})
_DEF_ORB_SLOT_NEG: frozenset[str] = frozenset({
    "BULK_UP",
})
_DEF_ORB_FROST: frozenset[str] = frozenset({
    "CHAOS", "CHILL", "COLD_SNAP", "COOLHEADED", "GLACIER", "HAILSTORM",
    "HIBERNATE", "ICE_LANCE", "RAINBOW",
})
_DEF_ORB_LIGHTNING: frozenset[str] = frozenset({
    "BALL_LIGHTNING", "CHAOS", "LIGHTNING_ROD", "RAINBOW", "STORM", "TEMPEST",
    "TESLA_COIL", "THUNDER", "VOLTAIC", "ZAP",
})
_DEF_ORB_DARK: frozenset[str] = frozenset({
    "CONSUMING_SHADOW", "DARKNESS", "NULL", "RAINBOW", "SHADOW_SHIELD",
})
_DEF_ORB_PLASMA_ENERGY: frozenset[str] = frozenset({
    "CHARGE_BATTERY", "DOUBLE_ENERGY", "ENERGY_SURGE", "FUSION", "HELIX_DRILL",
    "IGNITION", "METEOR_STRIKE", "SCAVENGE", "SUBROUTINE", "SUNDER",
    "SUPERCRITICAL", "TEMPEST", "TURBO",
})
_DEF_ORB_GLASS: frozenset[str] = frozenset({
    "GLASSWORK", "REFRACT", "SPINNER",
})
_DEF_ORB_PAYOFF_EVOKE: frozenset[str] = frozenset({
    "BARRAGE", "COMPILE_DRIVER", "CONSUMING_SHADOW", "COOLANT", "DARKNESS",
    "DUALCAST", "HAILSTORM", "LOOP", "MULTI_CAST", "QUADCAST", "SHATTER",
    "SYNCHRONIZE", "TESLA_COIL", "THUNDER", "VOLTAIC",
})
_DEF_STATUS_ENGINE: frozenset[str] = frozenset({
    "BOOST_AWAY", "COMPACT", "FIGHT_THROUGH", "FLAK_CANNON", "FUEL", "GUNK_UP",
    "ITERATION", "OVERCLOCK", "ROCKET_PUNCH", "SCAVENGE", "SMOKESTACK",
    "TRASH_TO_TREASURE", "TURBO",
})
_DEF_ZERO_CLAW: frozenset[str] = frozenset({
    "ADAPTIVE_STRIKE", "ALL_FOR_ONE", "BEAM_CELL", "BOOST_AWAY",
    "BOOT_SEQUENCE", "CHILL", "CLAW", "FERAL", "FTL", "GO_FOR_THE_EYES",
    "HELIX_DRILL", "HOTFIX", "MOMENTUM_STRIKE", "ONE_FOR_ALL", "OVERCLOCK",
    "REBOOT", "SCRAPE", "SUBROUTINE", "SUPERCRITICAL", "TESLA_COIL", "TURBO",
})
_DEF_POWER_ENGINE: frozenset[str] = frozenset({
    "BIASED_COGNITION", "BUFFER", "CAPACITOR", "CONSUMING_SHADOW", "COOLANT",
    "CREATIVE_AI", "DEFRAGMENT", "ECHO_FORM", "FERAL", "HAILSTORM",
    "IMITATION_LEARNING", "ITERATION", "LOOP", "MACHINE_LEARNING",
    "SIGNAL_BOOST", "SMOKESTACK", "SPINNER", "STORM", "SUBROUTINE",
    "SYNTHESIS", "THUNDER", "TRASH_TO_TREASURE", "WHITE_NOISE",
})
_DEF_TRUE_ORB_CHANNEL: frozenset[str] = frozenset({
    "BALL_LIGHTNING", "CHAOS", "CHILL", "COLD_SNAP", "CONSUMING_SHADOW",
    "COOLHEADED", "DARKNESS", "FUSION", "GLACIER", "GLASSWORK", "HIBERNATE",
    "ICE_LANCE", "IGNITION", "LIGHTNING_ROD", "METEOR_STRIKE", "NULL",
    "RAINBOW", "REFRACT", "SHADOW_SHIELD", "SPINNER", "STORM", "TEMPEST",
    "THE_MAGICIAN", "TRASH_TO_TREASURE", "VOLTAIC", "ZAP",
})

# ---- Fool complement ----
_FOOL_MELODY_PAYOFF: frozenset[str] = frozenset({
    "CHO_CHORUS", "CHO_LIMBS", "CODA", "HARMONIC_SHIELD", "KI_REST",
    "KI_VERSE", "LOST_LUTE", "LULLABY", "MELODIC_SHOT", "MOTIF",
    "RHYTHM_STRIKE", "SONG_PATH", "STEADY_CADENCE", "TUNE", "VIOLENT_CHORD",
    "WAH_BLAST", "WAH_SYMPHONY",
})
_FOOL_AIM_BURST: frozenset[str] = frozenset({
    "ARCHERY", "ARROW_STAB", "BLOSSOM_SHOT", "BRACE", "CHO_READY",
    "DISLIKE_YOU", "DIVINE_SHOT", "HEAVY_SHOT", "HONING", "MELODIC_SHOT",
    "NOCK", "QUIETUS", "RAIN_SHOT", "REPEAT_SHOT", "SHOW_OFF", "SKY_SHOT",
    "TWIN_SHOT",
})
_FOOL_SADNESS_JOY: frozenset[str] = frozenset({
    "ALL_IS_WELL", "ANGUISH", "BRIGHTEN_UP", "ECSTASY", "ENNUI", "GROWTH",
    "JEST", "JOY", "MOURNING_BLOW", "OPTIMISM", "PUNCH_OF_JOY", "RUMMAGE",
    "SADNESS", "SELF_DEPRECATE", "SORROWFUL_STRIKE", "VITRIOL",
})
_FOOL_KI_STRETCH_TAROT: frozenset[str] = (
    frozenset({
        "BLOSSOM_SHOT", "BOUNCE", "CHO_FIRM", "CHO_KI", "CHO_LIMBS",
        "DEEP_STRETCH", "ENRAPTURE", "HIDDEN_ROOTS", "KI_CHANT", "KI_HOP",
        "KI_REST", "KI_VERSE", "KI_WHIP", "MYTHIC_FORM", "WAH_CHO_KI",
        "WAH_KI", "YOGA",
    })
    | TAROT_CARDS
)

# ---- Power correction canonical sets ----
TRUE_COUNTDOWN_POWERS: frozenset[str] = frozenset({
    "ASLEEP_POWER",
    "BATTLEWORN_DUMMY_TIME_LIMIT_POWER",
    "DEMISE_POWER",
    "ESCAPE_ARTIST_POWER",
    "EXPLOSIVE_POWER",
    "HATCH_POWER",
    "MAGIC_BOMB_POWER",
    "SANDPIT_POWER",
    "SLUMBER_POWER",
    "THE_BOMB_POWER",
})
FALSE_COUNTDOWN_POWERS: frozenset[str] = frozenset({
    # 12 primary scaling powers explicitly mislabeled PW_COUNTDOWN by tactical_mech.py:232
    "AFTERIMAGE_POWER",
    "COOLANT_POWER",
    "CRIMSON_MANTLE_POWER",
    "DANSE_MACABRE_POWER",
    "DEMON_FORM_POWER",
    "FEEL_NO_PAIN_POWER",
    "PLATING_POWER",
    "RAGE_POWER",
    "RUPTURE_POWER",
    "SHROUD_POWER",
    "SPIRIT_OF_ASH_POWER",
    "THE_HUNT_POWER",
    # 18 additional powers matching tactical_mech.py:232 "gaIN [blue]{Amount}" / "EXPLOSIVE"
    "ALL_IS_WELL_POWER",
    "ARCHERY_POWER",
    "ARSENAL_POWER",
    "BLOCK_NEXT_TURN_POWER",
    "CHILD_OF_THE_STARS_POWER",
    "COVERING_FIRE_POWER",
    "ENERGY_NEXT_TURN_POWER",
    "EXPLOSIVE_ARROWS_POWER",
    "HIDDEN_ROOTS_POWER",
    "LULLABY_POWER",
    "PILLAR_OF_CREATION_POWER",
    "PREP_TIME_POWER",
    "ROYALTIES_POWER",
    "SELF_FORMING_CLAY_POWER",
    "SNEAKY_POWER",
    "SONG_PATH_POWER",
    "STAR_NEXT_TURN_POWER",
    "WASTE_AWAY_POWER",
    "YOU_ARE_MINE_POWER",
})
REGENT_BLADE_POWERS: frozenset[str] = frozenset({
    "CONQUEROR_POWER",
    "FURNACE_POWER",
    "PARRY_POWER",
    "SEEKING_EDGE_POWER",
    "SWORD_SAGE_POWER",
})
FOOL_MISSED_POWERS: frozenset[str] = frozenset({
    "ALL_IS_WELL_POWER",
    "ARCHERY_POWER",
    "ECSTASY_POWER",
    "ENNUI_POWER",
    "HIDDEN_ROOTS_POWER",
    "MOTIF_POWER",
    "MYTHIC_FORM_POWER",
    "TUNE_POWER",
    "VIOLENT_CHORD_POWER",
})

# ---- Relic correction canonical sets ----
_REL_FALSE_CNT_TURN: frozenset[str] = frozenset({
    "BOUND_PHYLACTERY",
    "BRIMSTONE",
    "PHYLACTERY_UNBOUND",
})
_REL_CLASS_SYNERGY_UNTAGGED: frozenset[str] = frozenset({
    "BIG_HAT",
    "BIZARRE_LAMP",
    "BONE_FLUTE",
    "BOOKMARK",
    "BOOK_REPAIR_KNIFE",
    "BOUND_PHYLACTERY",
    "DATA_DISK",
    "DELICATE_FROND",
    "DEMON_TONGUE",
    "EXERCISE_MAT",
    "FENCING_MANUAL",
    "FUNERARY_MASK",
    "GALACTIC_DUST",
    "GOLD_PLATED_CABLES",
    "HELICAL_DART",
    "HISTORY_COURSE",
    "IVORY_TILE",
    "LUNAR_PASTRY",
    "MINI_REGENT",
    "NINJA_SCROLL",
    "OCARINA",
    "ORANGE_DOUGH",
    "REGALITE",
    "RUINED_HELMET",
    "RUNIC_CAPACITOR",
    "SELF_FORMING_CLAY",
    "SNECKO_SKULL",
    "SYMBIOTIC_VIRUS",
    "TOUGH_BANDAGES",
    "TWINE",
    "TWISTED_FUNNEL",
    "UNDYING_SIGIL",
    "VITRUVIAN_MINION",
})
COUNTDOWN_RELIC_THRESHOLDS: dict[str, float] = {
    "PUMPKIN_CANDLE": 5.0,
    "SILVER_CRUCIBLE": 3.0,
    "TEA_OF_DISCOURTESY": 1.0,
}

_TRADER_RARITIES: tuple[str, ...] = (
    "Starter", "Common", "Uncommon", "Rare", "Shop", "Event", "Ancient",
)
_TRADER_POOLS: tuple[str, ...] = (
    "SHARED_RELIC_POOL",
    "EVENT_RELIC_POOL",
    "IRONCLAD_RELIC_POOL",
    "SILENT_RELIC_POOL",
    "DEFECT_RELIC_POOL",
    "NECROBINDER_RELIC_POOL",
    "REGENT_RELIC_POOL",
    "FOOL_RELIC_POOL",
)
_ONGOING_RELIC_RE = re.compile(
    r"at the start of|at the end of|whenever|every\b|first time|each combat|each turn|while you|can now|no longer|discount|drop an additional|always appear"
)


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


# --------------------------------------------------------------------------- deterministic static table builders


def parse_class_deck_card(name: str, rec: Mapping[str, Any]) -> np.ndarray:
    """Deterministically parse one ``catalog.json`` card record (level 0) into 54 static channels."""
    vec = np.zeros(N_CD_CARD_STATIC, dtype=np.float32)
    nm = name.upper()
    pool = str(rec.get("pool") or "")
    tags = {str(t) for t in (rec.get("tags") or ())}
    kws = {str(k) for k in (rec.get("keywords") or ())}
    vns = set((rec.get("vars") or {}).keys()) if isinstance(rec.get("vars"), Mapping) else set()
    sc = rec.get("star_cost")
    has_star_cost = (isinstance(sc, (int, float)) and sc > 0) or bool(rec.get("star_x", False))

    # ---- Regent (0..7) ----
    if nm in _REG_CREATION_GEN:
        vec[CD_REG_CREATION_GEN] = 1.0
    if nm in _REG_CREATION_PAYOFF:
        vec[CD_REG_CREATION_PAYOFF] = 1.0
    if nm in _REG_FORGE_GEN or "Forge" in vns or "CalculatedForge" in vns:
        vec[CD_REG_FORGE_GEN] = 1.0
    if nm in _REG_SB_PAYOFF:
        vec[CD_REG_SB_PAYOFF] = 1.0
    if nm in _REG_TRUE_STAR_GEN:
        vec[CD_REG_TRUE_STAR_GEN] = 1.0
    if nm in _REG_STAR_PAYOFF or has_star_cost:
        vec[CD_REG_STAR_PAYOFF] = 1.0
    if nm in _REG_MINION_TOKEN or "Minion" in tags:
        vec[CD_REG_MINION_TOKEN] = 1.0
    if pool == "COLORLESS_CARD_POOL" or nm in _REG_TOP_SKILL_UTIL:
        vec[CD_REG_COLORLESS_TOP_SKILL] = 1.0

    # ---- Ironclad (8..14) ----
    if nm in _IC_EXHAUST_ENGINE:
        vec[CD_IC_EXHAUST_ENGINE] = 1.0
    if nm in _IC_EXHAUST_PAYOFF:
        vec[CD_IC_EXHAUST_PAYOFF] = 1.0
    if nm in _IC_SELF_DMG_GEN:
        vec[CD_IC_SELF_DMG_GEN] = 1.0
    if nm in _IC_SELF_DMG_PAYOFF:
        vec[CD_IC_SELF_DMG_PAYOFF] = 1.0
    if nm in _IC_STR_MULTIHIT_AOE:
        vec[CD_IC_STR_MULTIHIT_AOE] = 1.0
    if nm in _IC_VULN_SYNERGY:
        vec[CD_IC_VULN_SYNERGY] = 1.0
    if nm in _IC_BLOCK_SCALE:
        vec[CD_IC_BLOCK_SCALE] = 1.0

    # ---- Necrobinder (15..23) ----
    if nm in _NEC_DOOM_GEN:
        vec[CD_NEC_DOOM_GEN] = 1.0
    if nm in _NEC_DOOM_PAYOFF:
        vec[CD_NEC_DOOM_PAYOFF] = 1.0
    if nm in _NEC_SOUL_GEN:
        vec[CD_NEC_SOUL_GEN] = 1.0
    if nm in _NEC_SOUL_PAYOFF:
        vec[CD_NEC_SOUL_PAYOFF] = 1.0
    if nm in _NEC_OSTY_ATTACK or "OstyAttack" in tags:
        vec[CD_NEC_OSTY_ATTACK] = 1.0
    if nm in _NEC_OSTY_PAYOFF or "Summon" in vns:
        vec[CD_NEC_OSTY_PAYOFF] = 1.0
    if "Ethereal" in kws or nm in _NEC_ETHEREAL_EXTRA:
        vec[CD_NEC_ETHEREAL] = 1.0
    if nm in _NEC_ETHEREAL_PAYOFF:
        vec[CD_NEC_ETHEREAL_PAYOFF] = 1.0
    if nm in _NEC_HIGHCOST_UTIL:
        vec[CD_NEC_HIGHCOST_UTIL] = 1.0

    # ---- Silent (24..31) ----
    if nm in _SIL_POISON_GEN:
        vec[CD_SIL_POISON_GEN] = 1.0
    if nm in _SIL_POISON_PAYOFF:
        vec[CD_SIL_POISON_PAYOFF] = 1.0
    if nm in _SIL_TRUE_SHIV_GEN:
        vec[CD_SIL_TRUE_SHIV_GEN] = 1.0
    if nm in _SIL_SHIV_PAYOFF:
        vec[CD_SIL_SHIV_PAYOFF] = 1.0
    if nm in _SIL_SLY_DISCARD_GEN:
        vec[CD_SIL_SLY_DISCARD_GEN] = 1.0
    if nm in _SIL_SLY_DISCARD_PAYOFF or "Sly" in kws:
        vec[CD_SIL_SLY_DISCARD_PAYOFF] = 1.0
    if nm in _SIL_DRAW_ENGINE:
        vec[CD_SIL_DRAW_ENGINE] = 1.0
    if nm in _SIL_COMBO_HIGHVAL:
        vec[CD_SIL_COMBO_HIGHVAL] = 1.0

    # ---- Defect (32..42) ----
    if nm in _DEF_TRUE_FOCUS:
        vec[CD_DEF_TRUE_FOCUS] = 1.0
    if nm in _DEF_ORB_SLOT_POS:
        vec[CD_DEF_ORB_SLOT] = 1.0
    elif nm in _DEF_ORB_SLOT_NEG:
        vec[CD_DEF_ORB_SLOT] = -1.0
    if nm in _DEF_ORB_FROST:
        vec[CD_DEF_ORB_FROST] = 1.0
    if nm in _DEF_ORB_LIGHTNING:
        vec[CD_DEF_ORB_LIGHTNING] = 1.0
    if nm in _DEF_ORB_DARK:
        vec[CD_DEF_ORB_DARK] = 1.0
    if nm in _DEF_ORB_PLASMA_ENERGY:
        vec[CD_DEF_ORB_PLASMA_ENERGY] = 1.0
    if nm in _DEF_ORB_GLASS:
        vec[CD_DEF_ORB_GLASS] = 1.0
    if nm in _DEF_ORB_PAYOFF_EVOKE:
        vec[CD_DEF_ORB_PAYOFF_EVOKE] = 1.0
    if nm in _DEF_STATUS_ENGINE:
        vec[CD_DEF_STATUS_ENGINE] = 1.0
    if nm in _DEF_ZERO_CLAW:
        vec[CD_DEF_ZERO_CLAW] = 1.0
    if nm in _DEF_POWER_ENGINE:
        vec[CD_DEF_POWER_ENGINE] = 1.0

    # ---- Fool complement (43..46) ----
    if nm in _FOOL_MELODY_PAYOFF:
        vec[CD_FOOL_MELODY_PAYOFF] = 1.0
    if nm in _FOOL_AIM_BURST:
        vec[CD_FOOL_AIM_BURST] = 1.0
    if nm in _FOOL_SADNESS_JOY:
        vec[CD_FOOL_SADNESS_JOY] = 1.0
    if nm in _FOOL_KI_STRETCH_TAROT:
        vec[CD_FOOL_KI_STRETCH_TAROT] = 1.0

    # ---- Legacy ClassMech exact linear cancellation channels (47..53) ----
    legacy = parse_card_mech(nm, rec)
    if legacy[C_STAR_GEN] > 0.5 and nm not in _REG_TRUE_STAR_GEN:
        vec[CD_FIX_FALSE_STAR_GEN] = 1.0
    if legacy[C_DOOM] > 0.5 and nm == "NEUROSURGE":
        vec[CD_FIX_FALSE_DOOM] = 1.0
    if legacy[C_DISCARD_SYN] > 0.5 and nm not in _SIL_SLY_DISCARD_GEN and nm not in _SIL_SLY_DISCARD_PAYOFF:
        vec[CD_FIX_FALSE_DISCARD] = 1.0
    if legacy[C_SHIV_GEN] > 0.5 and nm not in _SIL_TRUE_SHIV_GEN:
        vec[CD_FIX_FALSE_SHIV_GEN] = 1.0
    if legacy[C_SHIV_PAYOFF] > 0.5 and nm not in _SIL_SHIV_PAYOFF:
        vec[CD_FIX_FALSE_SHIV_PAYOFF] = 1.0
    if legacy[C_ORB_FOCUS] > 0.5 and nm not in _DEF_TRUE_FOCUS:
        vec[CD_FIX_FALSE_FOCUS] = 1.0
    if legacy[C_ORB_CHANNEL] > 0.5 and nm not in _DEF_TRUE_ORB_CHANNEL:
        vec[CD_FIX_FALSE_ORB_CHANNEL] = 1.0

    return vec


def build_class_deck_card_table(
    catalog: Catalog | None, n_cards: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic ``(card_table (n_cards, 54), is_attack (n_cards,), base_cost (n_cards,))``."""
    if catalog is None:
        rows = 0 if n_cards is None else int(n_cards)
        return (
            np.zeros((rows, N_CD_CARD_STATIC), dtype=np.float32),
            np.zeros((rows,), dtype=np.bool_),
            np.full((rows,), -1.0, dtype=np.float32),
        )
    vocab = catalog.vocab
    c_entries = vocab["card"].entries if "card" in vocab.categories else ()
    rows = len(c_entries) if n_cards is None else int(n_cards)
    tbl = np.zeros((rows, N_CD_CARD_STATIC), dtype=np.float32)
    is_atk = np.zeros((rows,), dtype=np.bool_)
    base_cost = np.full((rows,), -1.0, dtype=np.float32)
    for idx, levels in catalog.entries.get("card", {}).items():
        if 0 <= idx < rows and isinstance(levels, list) and levels and isinstance(levels[0], Mapping):
            rec = levels[0]
            nm = c_entries[idx] if idx < len(c_entries) else ""
            tbl[idx] = parse_class_deck_card(nm, rec)
            if str(rec.get("type") or "") == "Attack":
                is_atk[idx] = True
            ec = rec.get("energy_cost")
            if isinstance(ec, (int, float)) and ec >= 0:
                base_cost[idx] = float(ec)
    return tbl, is_atk, base_cost


def parse_class_deck_power(name: str, rec: Mapping[str, Any] | None, loc_text: str = "") -> np.ndarray:
    """Parse one power entry into 11 deterministic correction channels."""
    vec = np.zeros(N_CD_POWER_STATIC, dtype=np.float32)
    nm = name.upper()
    if not nm or nm.startswith("<"):
        return vec

    if nm in TRUE_COUNTDOWN_POWERS:
        vec[PC_TRUE_COUNTDOWN] = 1.0
    else:
        legacy_pw = parse_power_mech(nm, rec, loc_text)
        if nm in FALSE_COUNTDOWN_POWERS or legacy_pw[PW_COUNTDOWN] > 0.5:
            vec[PC_FIX_FALSE_COUNTDOWN] = 1.0

    if nm == "NO_DRAW_POWER":
        vec[PC_NO_DRAW_DEBUFF] = 1.0
    if nm == "PAGESTORM_POWER":
        vec[PC_FIX_FALSE_ORB] = 1.0
    if nm in ("JUGGERNAUT_POWER", "RUPTURE_POWER"):
        vec[PC_FIX_FALSE_EXHAUST] = 1.0
    if nm == "PHANTOM_BLADES_POWER":
        vec[PC_FIX_FALSE_BLK_PERSIST] = 1.0
    if nm in ("CHO_BARBS_POWER", "THORNS_POWER", "FLAME_BARRIER_POWER"):
        vec[PC_TRUE_THORNS] = 1.0
    if nm in ("HOTFIX_POWER", "SYNCHRONIZE_POWER", "FOCUSED_STRIKE_POWER"):
        vec[PC_TEMP_FOCUS_POS] = 1.0
    if nm == "HYPERBEAM_FOCUS_DOWN_POWER":
        vec[PC_TEMP_FOCUS_NEG] = 1.0
    if nm in REGENT_BLADE_POWERS:
        vec[PC_REGENT_BLADE_POWER] = 1.0
    if nm in FOOL_MISSED_POWERS:
        vec[PC_FOOL_MISSED_POWER] = 1.0

    return vec


def build_class_deck_power_table(
    vocab: Vocab | None, catalog: Catalog | None, n_powers: int | None = None
) -> np.ndarray:
    """Build deterministic ``(n_powers, 11)`` float32 power correction table."""
    v = vocab if vocab is not None else (None if catalog is None else catalog.vocab)
    if v is None or "power" not in v.categories:
        rows = 0 if n_powers is None else int(n_powers)
        return np.zeros((rows, N_CD_POWER_STATIC), dtype=np.float32)
    p_entries = v["power"].entries
    rows = len(p_entries) if n_powers is None else int(n_powers)
    tbl = np.zeros((rows, N_CD_POWER_STATIC), dtype=np.float32)
    cat_pows = catalog.entries.get("power", {}) if catalog is not None else {}
    loc_pows = load_localization_tables().get("powers", {})
    for idx, nm in enumerate(p_entries):
        if idx >= rows:
            break
        lv = cat_pows.get(idx)
        rec = lv if isinstance(lv, Mapping) else (lv[0] if isinstance(lv, list) and lv and isinstance(lv[0], Mapping) else None)
        loc_txt = str(loc_pows.get(f"{nm}.description", ""))
        tbl[idx] = parse_class_deck_power(nm, rec, loc_txt)
    return tbl


def parse_class_deck_relic(name: str) -> np.ndarray:
    """Parse one relic name into 6 static correction channels."""
    vec = np.zeros(N_CD_RELIC_STATIC, dtype=np.float32)
    nm = name.upper()
    if not nm or nm.startswith("<"):
        return vec
    if nm == "RUNIC_PYRAMID":
        vec[RC_RETAIN_HAND] = 1.0
    if nm == "PAELS_TEARS":
        vec[RC_CONSERVE_ENERGY] = 1.0
    if nm in _REL_FALSE_CNT_TURN:
        vec[RC_FIX_FALSE_CNT_TURN] = 1.0
    if nm == "FUNERARY_MASK":
        vec[RC_FIX_FALSE_REWARD_DRAW] = 1.0
    if nm == "UNDYING_SIGIL":
        vec[RC_FIX_FALSE_REWARD_DMG] = 1.0
    if nm in _REL_CLASS_SYNERGY_UNTAGGED:
        vec[RC_CLASS_SYNERGY_UNTAGGED] = 1.0
    return vec


def build_class_deck_relic_table(
    vocab: Vocab | None, n_relics: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(relic_static (n_relics, 6), countdown_thresh (n_relics,))``."""
    if vocab is None or "relic" not in vocab.categories:
        rows = 0 if n_relics is None else int(n_relics)
        return (
            np.zeros((rows, N_CD_RELIC_STATIC), dtype=np.float32),
            np.zeros((rows,), dtype=np.float32),
        )
    r_entries = vocab["relic"].entries
    rows = len(r_entries) if n_relics is None else int(n_relics)
    tbl = np.zeros((rows, N_CD_RELIC_STATIC), dtype=np.float32)
    cd_th = np.zeros((rows,), dtype=np.float32)
    for idx, nm in enumerate(r_entries):
        if idx >= rows:
            break
        tbl[idx] = parse_class_deck_relic(nm)
        th = COUNTDOWN_RELIC_THRESHOLDS.get(nm.upper())
        if th is not None:
            cd_th[idx] = th
    return tbl, cd_th


_BBCODE_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_#=.-]+\]")
_TRADER_ENERGY_GAIN_RE = re.compile(
    r"(?:(?:gain|with)\s+(?:an?\s+additional\s+)?(?:\{[^}]*energyicons[^}]*\}|\d+\s+energy)"
    r"|energy\s+is\s+now\s+conserved)"
)
_TRADER_POS_DRAW_RE = re.compile(r"\bdraw\s+(?:a\s+card|that\s+many|\d+|\{[^}]+\})")
_TRADER_NEG_DRAW_RE = re.compile(r"\bdraw\s+(?:\{[^}]+\}|\d+)\s+(?:fewer|less)\b|\bdraw\s+(?:fewer|less)\b")


def parse_relic_trader_desc(name: str, rec: Mapping[str, Any] | None) -> np.ndarray:
    """Build 22-dim static relic descriptor ``[rarity(7), pool(8), traits(7)]`` for ``RELIC_TRADER``."""
    vec = np.zeros(N_TRADER_RELIC_DESC, dtype=np.float32)
    nm = name.upper()
    if not nm or nm.startswith("<") or rec is None:
        return vec
    rar = str(rec.get("rarity") or "")
    pool = str(rec.get("pool") or "")
    # Strip BBCode markup (e.g. [gold]...[/gold], [blue]...[/blue]) BEFORE keyword matching so
    # [gold] highlight tags never falsely trigger col 21 (economy/gold).
    tl = _BBCODE_TAG_RE.sub("", str(rec.get("text") or "")).lower()

    for i, r in enumerate(_TRADER_RARITIES):
        if rar == r:
            vec[i] = 1.0
            break
    for i, p in enumerate(_TRADER_POOLS):
        if pool == p:
            vec[7 + i] = 1.0
            break

    # [15]: upon_pickup_only (spent on pickup -> trading away at RelicTrader is practically FREE!)
    if ((bool(rec.get("has_upon_pickup_effect")) or "upon pickup" in tl) and not bool(_ONGOING_RELIC_RE.search(tl))) or nm in (
        "FAKE_MERCHANTS_RUG", "WONGO_CUSTOMER_APPRECIATION_BADGE", "CIRCLET",
    ):
        vec[15] = 1.0
    # [16]: energy gain relic (guard against cost-threshold conditions like INTIMIDATING_HELMET)
    if bool(_TRADER_ENERGY_GAIN_RE.search(tl)):
        vec[16] = 1.0
    # [17]: draw relic (guard against "draw pile", negative draw like BIG_MUSHROOM, and "Hand you draw" like BELLOWS)
    tl_no_pile = tl.replace("draw pile", "")
    if bool(_TRADER_POS_DRAW_RE.search(tl_no_pile)) and not bool(_TRADER_NEG_DRAW_RE.search(tl_no_pile)):
        vec[17] = 1.0
    # [18]: heal / max HP
    if "heal" in tl or "max hp" in tl:
        vec[18] = 1.0
    # [19]: block / defense
    if any(k in tl for k in ("block", "dexterity", "plating", "intangible", "buffer", "lose hp, lose")):
        vec[19] = 1.0
    # [20]: damage / strength / offensive scaling
    if any(k in tl for k in ("strength", "vigor", "deal", "vulnerable", "double damage", "poison", "doom")):
        vec[20] = 1.0
    # [21]: economy / meta utility
    if any(k in tl for k in ("gold", "merchant", "shop", "discount", "rest site", "potion", "upgrade", "card reward")):
        vec[21] = 1.0

    return vec


def build_relic_trader_static_table(
    vocab: Vocab | None, catalog: Catalog | None, n_relics: int | None = None
) -> np.ndarray:
    """Build deterministic ``(n_relics, 22)`` float32 static relic descriptor table for ``RELIC_TRADER``."""
    v = vocab if vocab is not None else (None if catalog is None else catalog.vocab)
    if v is None or "relic" not in v.categories:
        rows = 0 if n_relics is None else int(n_relics)
        return np.zeros((rows, N_TRADER_RELIC_DESC), dtype=np.float32)
    r_entries = v["relic"].entries
    rows = len(r_entries) if n_relics is None else int(n_relics)
    tbl = np.zeros((rows, N_TRADER_RELIC_DESC), dtype=np.float32)
    cat_rels = catalog.entries.get("relic", {}) if catalog is not None else {}
    for idx, nm in enumerate(r_entries):
        if idx >= rows:
            break
        lv = cat_rels.get(idx)
        rec = lv if isinstance(lv, Mapping) else (lv[0] if isinstance(lv, list) and lv and isinstance(lv[0], Mapping) else None)
        tbl[idx] = parse_relic_trader_desc(nm, rec)
    return tbl


def class_deck_mech_init(
    d_model: int, n_relic_rows: int, init_std: float = 0.02
) -> dict[str, Tensor]:
    """Deterministic initial parameter tensors for :class:`ClassDeckMechModule`.

    All 6 bias-free linear output matrices start at exact zero (``0.0`` Step-0 forward diff in fp32 & bf16).
    ``lose_relic_emb`` and ``gain_relic_emb`` are drawn from a fixed generator (std 0.25, row 0 = 0) so
    ``option_in.weight`` receives strong Step-1 gradients on ``RELIC_TRADER`` frames.
    """
    del init_std
    g = torch.Generator().manual_seed(CLASS_DECK_MECH_INIT_SEED)
    lose_emb = torch.empty(n_relic_rows, D_TRADER_EMB).normal_(0.0, 0.25, generator=g)
    gain_emb = torch.empty(n_relic_rows, D_TRADER_EMB).normal_(0.0, 0.25, generator=g)
    if n_relic_rows > 0:
        lose_emb[0].zero_()
        gain_emb[0].zero_()
    return {
        "lose_relic_emb.weight": lose_emb,
        "gain_relic_emb.weight": gain_emb,
        "card_in.weight": torch.zeros(d_model, CD_CARD_IN_DIM),
        "power_in.weight": torch.zeros(d_model, CD_POWER_IN_DIM),
        "relic_in.weight": torch.zeros(d_model, CD_RELIC_IN_DIM),
        "option_in.weight": torch.zeros(d_model, CD_OPTION_IN_DIM),
        "global_in.weight": torch.zeros(d_model, CD_GLOBAL_IN_DIM),
        "global_post.weight": torch.zeros(d_model, CD_GLOBAL_IN_DIM),
    }


# --------------------------------------------------------------------------- module


class ClassDeckMechModule(nn.Module):
    """Zero-initialized pure-Python Class & Deck Mechanism Module attached to :class:`~spire.model.SpireNet`.

    Adds 6 bias-free zero-initialized linear output projections (``card_in(56->d)``, ``power_in(12->d)``,
    ``relic_in(12->d)``, ``option_in(79->d)``, ``global_in(82->d)``, ``global_post(82->d)``) plus separate
    learned ``lose_relic_emb`` & ``gain_relic_emb`` tables for ``RELIC_TRADER`` ``(LOSE, GAIN)`` asymmetry.
    """

    zero_init_param_names: tuple[str, ...] = (
        "card_in.weight",
        "power_in.weight",
        "relic_in.weight",
        "option_in.weight",
        "global_in.weight",
        "global_post.weight",
    )

    card_table: Tensor
    _card_is_attack: Tensor
    _card_base_cost: Tensor
    power_table: Tensor
    relic_table: Tensor
    _relic_cd_thresh: Tensor
    relic_trader_table: Tensor
    _seat_cols: Tensor
    _turn_cols: Tensor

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

        self.n_card_rows = layout.regions["card"][1]
        self.n_power_rows = layout.regions["power"][1]
        self.n_relic_rows = layout.regions["relic"][1]
        self._ref_relic_off = int(layout.ref_off[int(RefCategory.RELIC)])
        self._has_pub_v2 = bool(getattr(layout, "public_inputs_v2", False))

        # Static lookup buffers (non-persistent: rebuilt deterministically from vocab + catalog)
        c_tbl, c_is_atk, c_base_cost = build_class_deck_card_table(catalog, self.n_card_rows)
        p_tbl = build_class_deck_power_table(v, catalog, self.n_power_rows)
        r_tbl, r_cd_th = build_class_deck_relic_table(v, self.n_relic_rows)
        rt_tbl = build_relic_trader_static_table(v, catalog, self.n_relic_rows)

        self.register_buffer("card_table", torch.from_numpy(c_tbl), persistent=False)
        self.register_buffer("_card_is_attack", torch.from_numpy(c_is_atk), persistent=False)
        self.register_buffer("_card_base_cost", torch.from_numpy(c_base_cost), persistent=False)
        self.register_buffer("power_table", torch.from_numpy(p_tbl), persistent=False)
        self.register_buffer("relic_table", torch.from_numpy(r_tbl), persistent=False)
        self.register_buffer("_relic_cd_thresh", torch.from_numpy(r_cd_th), persistent=False)
        self.register_buffer("relic_trader_table", torch.from_numpy(rt_tbl), persistent=False)

        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer("_seat_cols", torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_turn_cols",
            torch.tensor(self._mech_slots.turn_cols_tuple, dtype=torch.long)
            if self._mech_slots.has_turn
            else torch.empty(0, dtype=torch.long),
            persistent=False,
        )

        # ---- Vocab IDs (gracefully -1 when absent on synthetic vocabs) ----
        self._id_relic_trader = _opt_id(v, "event", "RELIC_TRADER")
        self._id_relic_active = _opt_id(v, "enum:RelicStatus", "Active")
        if self._id_relic_active <= 0:
            self._id_relic_active = 3

        # Cards
        self._id_sov_blade = _opt_id(v, "card", "SOVEREIGN_BLADE")
        self._id_soul = _opt_id(v, "card", "SOUL")

        # Vars (for Sovereign Blade damage/hits across HAND+DRAW+DISCARD)
        self._id_var_damage = _opt_id(v, "var_name", "Damage")
        self._id_var_hits = _opt_id(v, "var_name", "HitCount")

        # Relics
        self._id_history_course = _opt_id(v, "relic", "HISTORY_COURSE")
        self._id_stone_calendar = _opt_id(v, "relic", "STONE_CALENDAR")
        self._id_runic_pyramid = _opt_id(v, "relic", "RUNIC_PYRAMID")
        self._id_paels_tears = _opt_id(v, "relic", "PAELS_TEARS")

        # Powers: Regent Blade + Star/Creation
        self._id_pw_parry = _opt_id(v, "power", "PARRY_POWER")
        self._id_pw_seeking_edge = _opt_id(v, "power", "SEEKING_EDGE_POWER")
        self._id_pw_sword_sage = _opt_id(v, "power", "SWORD_SAGE_POWER")
        self._id_pw_conqueror = _opt_id(v, "power", "CONQUEROR_POWER")
        self._id_pw_furnace = _opt_id(v, "power", "FURNACE_POWER")
        self._id_pw_black_hole = _opt_id(v, "power", "BLACK_HOLE_POWER")
        self._id_pw_child_stars = _opt_id(v, "power", "CHILD_OF_THE_STARS_POWER")
        self._id_pw_arsenal = _opt_id(v, "power", "ARSENAL_POWER")
        self._id_pw_pillar_cr = _opt_id(v, "power", "PILLAR_OF_CREATION_POWER")
        self._id_pw_sealed_throne = _opt_id(v, "power", "THE_SEALED_THRONE_POWER")
        self._id_pw_genesis = _opt_id(v, "power", "GENESIS_POWER")

        # Powers: Necrobinder Doom & cross-class NoDraw
        self._id_pw_doom = _opt_id(v, "power", "DOOM_POWER")
        self._id_pw_no_draw = _opt_id(v, "power", "NO_DRAW_POWER")

        # Powers: Fool 9 missed powers
        self._id_pw_motif = _opt_id(v, "power", "MOTIF_POWER")
        self._id_pw_mythic_form = _opt_id(v, "power", "MYTHIC_FORM_POWER")
        self._id_pw_hidden_roots = _opt_id(v, "power", "HIDDEN_ROOTS_POWER")
        self._id_pw_archery = _opt_id(v, "power", "ARCHERY_POWER")
        self._id_pw_tune = _opt_id(v, "power", "TUNE_POWER")
        self._id_pw_violent_chord = _opt_id(v, "power", "VIOLENT_CHORD_POWER")
        self._id_pw_all_is_well = _opt_id(v, "power", "ALL_IS_WELL_POWER")
        self._id_pw_ennui = _opt_id(v, "power", "ENNUI_POWER")
        self._id_pw_ecstasy = _opt_id(v, "power", "ECSTASY_POWER")

        # Osty monster resolved value (same lookup as ClassMech)
        self._osty_model_val = -1
        osty_mid = _opt_id(v, "monster", "OSTY")
        if osty_mid > 0:
            self._osty_model_val = int(layout.creature_off[int(CreatureKind.PET)]) + osty_mid

        # ---- Raw slot indices from TokenLayout (zero tokenizer changes) ----
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._d_event_id = layout.slot(Ent.DECISION, G.EVENT_ID)

        self._s_hp_loss_combat = layout.slot(Ent.SEAT, SeatCol.HP_LOSS_EVENTS_COMBAT)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_replay = layout.slot(Ent.CARD, CardCol.REPLAY_COUNT)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._cr_maxhp = layout.slot(Ent.CREATURE, CreatureCol.MAX_HP)
        self._cr_model = layout.slot(Ent.CREATURE, "model")

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_id = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_status = layout.slot(Ent.RELIC, RelicCol.STATUS)
        self._r_cnt = layout.slot(Ent.RELIC, RelicCol.COUNTER)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        self._ref_cat = layout.slot(Ent.REF, RefCol.CATEGORY)
        self._ref_vocab = layout.slot(Ent.REF, "vocab")

        # Conditional Public Inputs v2 slots (present iff layout.public_inputs_v2 is True)
        if self._has_pub_v2:
            self._pcm_role = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.ROLE)
            self._pcm_cid = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.CARD_ID)
            self._pcm_ecost = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.ENERGY_COST)
            self._pcm_flags = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.FLAGS)
        else:
            self._pcm_role = -1
            self._pcm_cid = -1
            self._pcm_ecost = -1
            self._pcm_flags = -1

        # ---- Trainable parameters ----
        self.lose_relic_emb = nn.Embedding(self.n_relic_rows, D_TRADER_EMB, padding_idx=0)
        self.gain_relic_emb = nn.Embedding(self.n_relic_rows, D_TRADER_EMB, padding_idx=0)

        self.card_in = nn.Linear(CD_CARD_IN_DIM, d_model, bias=False)
        self.power_in = nn.Linear(CD_POWER_IN_DIM, d_model, bias=False)
        self.relic_in = nn.Linear(CD_RELIC_IN_DIM, d_model, bias=False)
        self.option_in = nn.Linear(CD_OPTION_IN_DIM, d_model, bias=False)
        self.global_in = nn.Linear(CD_GLOBAL_IN_DIM, d_model, bias=False)
        self.global_post = nn.Linear(CD_GLOBAL_IN_DIM, d_model, bias=False)
        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        init = class_deck_mech_init(self.d_model, self.n_relic_rows, init_std)
        with torch.no_grad():
            self.lose_relic_emb.weight.copy_(init["lose_relic_emb.weight"])
            self.gain_relic_emb.weight.copy_(init["gain_relic_emb.weight"])
            self.card_in.weight.copy_(init["card_in.weight"])
            self.power_in.weight.copy_(init["power_in.weight"])
            self.relic_in.weight.copy_(init["relic_in.weight"])
            self.option_in.weight.copy_(init["option_in.weight"])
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
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Extract no-grad float32/long public features:

        ``(card_feat (M, 56), power_feat (M, 12), relic_feat (M, 12), opt_static_feat (M, 47),
        row_lose_rid (M,), row_gain_rid (M,), g_feat (B, 82))``.

        Static tensor shapes, zero ``.item()``, zero dynamic Python control flow
        (``torch.compile(fullgraph=True)`` and CUDA Graph safe).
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
            assert shared.is_pow is not None and shared.pw_on_p is not None and shared.pw_on_e is not None
            assert shared.is_cr is not None and shared.cr_kind is not None
            assert shared.cr_seat is not None and shared.cr_alive is not None and shared.cr_hp is not None

            dev = shared.dev
            BT = shared.BT
            M = shared.M
            sink_b = shared.sink_b
            sink_bt = shared.sink_bt
            row_id = shared.row_id
            sink_b_rows = shared.sink_b_rows
            sink_bt_rows = shared.sink_bt_rows
            tok_ok = shared.tok_ok
            b_tok = shared.b_tok
            tok_idx_clamped = shared.tok_idx_clamped
            act_seat_of_tok = shared.act_seat_of_tok

            # ---- 1. Frame-level GLOBAL[KIND, IN_COMBAT], DECISION[EVENT_ID], SEAT[HP_LOSS_EVENTS_COMBAT] ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_dec = (types == int(Ent.DECISION)) & tok_ok
            is_act_seat = shared.is_act_seat
            gds_vals = torch.stack(
                [
                    torch.where(is_glob, (raw[:, self._g_in_combat] > 0).float(), 0.0),
                    torch.where(is_glob, (raw[:, self._g_kind] == int(Kind.COMBAT)).float(), 0.0),
                    torch.where(is_glob, (raw[:, self._g_kind] == int(Kind.EVENT)).float(), 0.0),
                    torch.where(
                        is_dec & (self._id_relic_trader > 0),
                        (raw[:, self._d_event_id] == self._id_relic_trader).float(),
                        0.0,
                    ),
                    torch.where(is_act_seat, raw[:, self._s_hp_loss_combat].float().clamp_min(0.0), 0.0),
                ],
                dim=1,
            )
            gds_b = torch.zeros((B + sink_b, 5), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_glob | is_dec | is_act_seat, b_tok, sink_b_rows),
                gds_vals,
            )[:B]
            in_combat_b = gds_b[:, 0] > 0.5
            in_combat_f = in_combat_b.float()
            in_combat_tok = in_combat_b[b_tok]
            is_combat_kind_b = gds_b[:, 1] > 0.5
            is_relic_trader_b = (gds_b[:, 2] > 0.5) & (gds_b[:, 3] > 0.5)
            hp_loss_combat_b = gds_b[:, 4]

            # ---- 2. Relics: per-relic corrections (M, 12), owned-relic flags, RELIC_TRADER membership ----
            is_relic = shared.is_relic
            is_rel_own = shared.is_rel_own  # owned, acting seat, NOT USED_UP
            r_rid = torch.where(is_relic, raw[:, self._r_id].long(), 0).clamp(0, self.n_relic_rows - 1)
            r_status = raw[:, self._r_status].long()
            r_cnt = raw[:, self._r_cnt].float()
            r_flags = raw[:, self._r_flags]
            r_is_used_up = (r_flags & int(RelicFlag.USED_UP)) != 0

            # Owned relics INCLUDING USED_UP (RelicTrader can offer to trade away a spent owned relic)
            is_rel_own_any = (
                is_relic
                & tok_ok
                & (raw[:, self._r_zone] == int(ItemZone.OWNED))
                & (raw[:, self._r_seat] == act_seat_of_tok)
            )

            r_static = self.relic_table[r_rid] * is_relic.float().unsqueeze(-1)  # (M, 6)
            is_stone_cal = is_rel_own & (r_rid == self._id_stone_calendar) & (self._id_stone_calendar > 0)
            stone_cal_armed = is_stone_cal & (r_status == self._id_relic_active)
            stone_cal_false_t6 = is_stone_cal & (r_cnt == 6.0) & (r_status != self._id_relic_active)

            r_cd_th = self._relic_cd_thresh[r_rid]
            r_is_cd = is_relic & (r_cd_th > 0.5)
            r_own_cd = is_rel_own_any & (r_cd_th > 0.5)
            r_cd_rem_norm = torch.where(
                r_own_cd & (r_cnt >= 0.0), (r_cnt / r_cd_th.clamp_min(1.0)).clamp(0.0, 1.0), 0.0
            )
            r_cd_last = r_own_cd & (r_cnt == 1.0)
            r_cd_exhausted = r_own_cd & ((r_cnt <= 0.0) | r_is_used_up)

            relic_live = torch.stack(
                [
                    stone_cal_armed.float(),
                    stone_cal_false_t6.float(),
                    r_is_cd.float(),
                    r_cd_rem_norm,
                    r_cd_last.float(),
                    r_cd_exhausted.float(),
                ],
                dim=1,
            )  # (M, 6)
            relic_feat = torch.cat([r_static, relic_live], dim=1) * is_relic.float().unsqueeze(-1)  # (M, 12)

            # Owned combat relic flags pooled to B
            is_own_hc = is_rel_own & (r_rid == self._id_history_course) & (self._id_history_course > 0)
            is_own_pyr = is_rel_own & (r_rid == self._id_runic_pyramid) & (self._id_runic_pyramid > 0)
            is_own_tears = is_rel_own & (r_rid == self._id_paels_tears) & (self._id_paels_tears > 0)
            rel_b_vals = torch.stack(
                [
                    is_own_hc.float(),
                    stone_cal_armed.float(),
                    is_own_pyr.float(),
                    is_own_tears.float(),
                ],
                dim=1,
            )
            rel_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_rel_own, b_tok, sink_b_rows), rel_b_vals
            )[:B]
            owns_hc_b = rel_b[:, 0] > 0.5
            stone_cal_armed_b = (rel_b[:, 1] > 0.5).float()
            owns_pyr_b = (rel_b[:, 2] > 0.5).float()
            owns_tears_b = (rel_b[:, 3] > 0.5).float()

            # ---- 3. RELIC_TRADER pure-Python (LOSE, GAIN) option fix (M, 47) + lose_rid/gain_rid ----
            n_rel = self.n_relic_rows
            flat_rel_n = B * n_rel
            flat_rel_key = b_tok * n_rel + r_rid
            rel_sink_rows = flat_rel_n + (row_id & (sink_b - 1))
            owned_rel_mask = torch.zeros(flat_rel_n + sink_b, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_rel_own_any & (r_rid > 0), flat_rel_key, rel_sink_rows), True
            )[:flat_rel_n]
            used_up_rel_mask = torch.zeros(flat_rel_n + sink_b, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_rel_own_any & (r_rid > 0) & r_is_used_up, flat_rel_key, rel_sink_rows), True
            )[:flat_rel_n]

            is_opt_tok = (types == int(Ent.OPTION)) & tok_ok
            tok_is_opt = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_opt_tok, dest, sink_bt_rows), True
            )[: BT + 1]

            is_ref_rel = (
                (types == int(Ent.REF))
                & shared.rel0_tok_ok
                & tok_is_opt[shared.rel0_tok]
                & is_relic_trader_b[shared.rel0_b]
                & (raw[:, self._ref_cat] == int(RefCategory.RELIC))
            )
            ref_rid_raw = raw[:, self._ref_vocab].long() - self._ref_relic_off
            ref_rid_ok = is_ref_rel & (ref_rid_raw > 0) & (ref_rid_raw < n_rel)
            ref_rid = torch.where(ref_rid_ok, ref_rid_raw, 0).clamp(0, n_rel - 1)

            ref_flat_key = shared.rel0_b * n_rel + ref_rid
            ref_is_owned = ref_rid_ok & owned_rel_mask[ref_flat_key]
            ref_is_lose = ref_is_owned
            ref_is_gain = ref_rid_ok & (~ref_is_owned)
            ref_lose_used = ref_is_lose & used_up_rel_mask[ref_flat_key]

            ref_rid_i32 = ref_rid.to(torch.int32)
            opt_lose_rid_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.int32).scatter_reduce(
                0,
                torch.where(ref_is_lose, shared.rel0_tok, sink_bt_rows),
                ref_rid_i32,
                reduce="amax",
                include_self=True,
            )[:BT].long()
            opt_gain_rid_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.int32).scatter_reduce(
                0,
                torch.where(ref_is_gain, shared.rel0_tok, sink_bt_rows),
                ref_rid_i32,
                reduce="amax",
                include_self=True,
            )[:BT].long()
            opt_lose_used_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(ref_lose_used, shared.rel0_tok, sink_bt_rows),
                torch.ones(M, device=dev, dtype=torch.float32),
                reduce="amax",
                include_self=True,
            )[:BT]

            is_rt_opt = is_opt_tok & is_relic_trader_b[b_tok]
            row_lose_rid = torch.where(is_rt_opt, opt_lose_rid_tok[tok_idx_clamped], 0)
            row_gain_rid = torch.where(is_rt_opt, opt_gain_rid_tok[tok_idx_clamped], 0)
            has_lose = is_rt_opt & (row_lose_rid > 0)
            has_gain = is_rt_opt & (row_gain_rid > 0)
            row_lose_used = torch.where(has_lose, opt_lose_used_tok[tok_idx_clamped], 0.0)

            lose_desc = self.relic_trader_table[row_lose_rid] * has_lose.float().unsqueeze(-1)  # (M, 22)
            gain_desc = self.relic_trader_table[row_gain_rid] * has_gain.float().unsqueeze(-1)  # (M, 22)
            opt_meta = torch.stack([has_lose.float(), has_gain.float(), row_lose_used], dim=1)  # (M, 3)
            opt_static_feat = torch.cat([opt_meta, lose_desc, gain_desc], dim=1)  # (M, 47)

            # ---- 4. Powers: per-power corrections (M, 12) + acting-player & enemy power pools ----
            is_pow = shared.is_pow
            pw_pid = torch.where(is_pow, raw[:, self._pw_pid].long(), 0).clamp(0, self.n_power_rows - 1)
            pw_amt = raw[:, self._pw_amt].float()
            pw_amt_pos = pw_amt.clamp_min(0.0)
            pw_static = self.power_table[pw_pid] * is_pow.float().unsqueeze(-1)  # (M, 11)
            pw_imminent = (is_pow & (pw_static[:, PC_TRUE_COUNTDOWN] > 0.5) & (pw_amt > 0.0) & (pw_amt <= 1.0)).float()
            power_feat = torch.cat([pw_static, pw_imminent.unsqueeze(1)], dim=1)  # (M, 12)

            pw_on_p = shared.pw_on_p
            pw_on_e = shared.pw_on_e

            # Acting-player powers (16 channels) + enemy CONQUEROR_POWER (1 channel) in ONE spread-sink scatter
            pw_star_cr = (
                ((pw_pid == self._id_pw_black_hole) & (self._id_pw_black_hole > 0))
                | ((pw_pid == self._id_pw_child_stars) & (self._id_pw_child_stars > 0))
                | ((pw_pid == self._id_pw_arsenal) & (self._id_pw_arsenal > 0))
                | ((pw_pid == self._id_pw_pillar_cr) & (self._id_pw_pillar_cr > 0))
                | ((pw_pid == self._id_pw_sealed_throne) & (self._id_pw_sealed_throne > 0))
                | ((pw_pid == self._id_pw_genesis) & (self._id_pw_genesis > 0))
            )
            pw_p_f = pw_on_p.float()
            pw_e_f = pw_on_e.float()
            pw_g_vals = torch.stack(
                [
                    torch.where((pw_pid == self._id_pw_parry) & (self._id_pw_parry > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_seeking_edge) & (self._id_pw_seeking_edge > 0), pw_amt_pos.clamp_min(1.0), 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_sword_sage) & (self._id_pw_sword_sage > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_furnace) & (self._id_pw_furnace > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_conqueror) & (self._id_pw_conqueror > 0), pw_amt_pos.clamp_min(1.0), 0.0) * pw_e_f,
                    torch.where((pw_pid == self._id_pw_doom) & (self._id_pw_doom > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_no_draw) & (self._id_pw_no_draw > 0), 1.0, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_motif) & (self._id_pw_motif > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_mythic_form) & (self._id_pw_mythic_form > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_hidden_roots) & (self._id_pw_hidden_roots > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_archery) & (self._id_pw_archery > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_tune) & (self._id_pw_tune > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_violent_chord) & (self._id_pw_violent_chord > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_all_is_well) & (self._id_pw_all_is_well > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_ennui) & (self._id_pw_ennui > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where((pw_pid == self._id_pw_ecstasy) & (self._id_pw_ecstasy > 0), pw_amt_pos, 0.0) * pw_p_f,
                    torch.where(pw_star_cr, pw_amt_pos.clamp_min(1.0), 0.0) * pw_p_f,
                ],
                dim=1,
            )  # (M, 17)
            pw_g_b = torch.zeros((B + sink_b, 17), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_p | pw_on_e, shared.rel0_b, sink_b_rows), pw_g_vals
            )[:B]

            # ---- 5. Osty pet alive / HP / Max HP (acting seat) ----
            is_osty = (
                shared.is_cr
                & shared.cr_alive
                & (shared.cr_kind == int(CreatureKind.PET))
                & (shared.cr_seat == act_seat_of_tok)
            )
            if self._osty_model_val > 0:
                is_osty = is_osty & (raw[:, self._cr_model] == self._osty_model_val)
            osty_vals = torch.stack(
                [
                    is_osty.float(),
                    torch.where(is_osty, shared.cr_hp.clamp_min(0.0), 0.0),
                    torch.where(is_osty, raw[:, self._cr_maxhp].float().clamp_min(0.0), 0.0),
                ],
                dim=1,
            )
            osty_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_osty, b_tok, sink_b_rows), osty_vals
            )[:B]
            osty_alive_b = (osty_b[:, 0] > 0.5).float()
            osty_hp_b = osty_b[:, 1]
            osty_max_hp_b = osty_b[:, 2]

            # ---- 6. VARS for Sovereign Blade live Damage / HitCount across HAND + DRAW + DISCARD ----
            is_var = types == int(Ent.VAR)
            v_vid = raw[:, self._v_vid].long()
            v_shown = raw[:, self._v_shown].float().clamp_min(0.0)
            v_is_ench = ((raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) != 0) & is_var
            v_card_ok = is_var & shared.rel0_tok_ok & (~v_is_ench) & (raw[:, self._v_tgt] < 0)
            v_is_dmg = v_card_ok & (v_vid == self._id_var_damage) & (self._id_var_damage > 0)
            v_is_hits = v_card_ok & (v_vid == self._id_var_hits) & (self._id_var_hits > 0)
            sb_var_vals = torch.stack(
                [
                    torch.where(v_is_dmg, v_shown, 0.0),
                    torch.where(v_is_hits, v_shown, 0.0),
                ],
                dim=1,
            )
            sb_var_tok = torch.zeros((BT + 1 + sink_bt, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(v_is_dmg | v_is_hits, shared.rel0_tok, sink_bt_rows), sb_var_vals
            )[:BT]

            # ---- 7. Cards: 54 static + 2 live HISTORY_COURSE + 48 deck density + SB/Exhaust combat globals ----
            is_card = shared.is_card
            cid = torch.where(is_card, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
            c_static = self.card_table[cid] * is_card.float().unsqueeze(-1)  # (M, 54)
            c_zone = raw[:, self._c_zone]
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
            c_own_seat = is_card & (raw[:, self._c_seat] == act_seat_of_tok)

            # 0-hop Deck archetype density (Zone.DECK out of combat; Zone.HAND..PLAY in combat, COUNT-weighted)
            in_combat_pile = (c_zone >= int(Zone.HAND)) & (c_zone <= int(Zone.PLAY))
            in_deck_pile = c_zone == int(Zone.DECK)
            is_deck_card = c_own_seat & torch.where(in_combat_tok, in_combat_pile, in_deck_pile)
            deck_w = c_cnt * is_deck_card.float()
            deck_arch_vals = c_static[:, :N_CD_CARD_ARCH] * deck_w.unsqueeze(-1)  # (M, 47)

            # Sovereign Blade across HAND + DRAW + DISCARD + PLAY
            is_sb_own = c_own_seat & in_combat_tok & (cid == self._id_sov_blade) & (self._id_sov_blade > 0)
            is_sb_hand = is_sb_own & (c_zone == int(Zone.HAND))
            is_sb_dd = is_sb_own & ((c_zone == int(Zone.DRAW)) | (c_zone == int(Zone.DISCARD)))
            is_sb_any = is_sb_own & ((c_zone == int(Zone.HAND)) | (c_zone == int(Zone.DRAW)) | (c_zone == int(Zone.DISCARD)) | (c_zone == int(Zone.PLAY)))
            sb_v_row = sb_var_tok[tok_idx_clamped]
            sb_dmg_raw = torch.where(sb_v_row[:, 0] > 0.5, sb_v_row[:, 0], 10.0)
            sb_hits_raw = torch.where(sb_v_row[:, 1] > 0.5, sb_v_row[:, 1], 1.0)
            sb_rep_raw = raw[:, self._c_replay].float().clamp_min(0.0)
            sb_tot_dmg = torch.where(is_sb_any, sb_dmg_raw * sb_hits_raw * (1.0 + sb_rep_raw), 0.0)
            sb_rep_val = torch.where(is_sb_any, sb_rep_raw, 0.0)

            # Necrobinder Exhaust piles: souls_in_exhaust & ethereal_in_exhaust (COUNT-weighted)
            is_own_exhaust = c_own_seat & in_combat_tok & (c_zone == int(Zone.EXHAUST))
            is_soul_exhaust = is_own_exhaust & (cid == self._id_soul) & (self._id_soul > 0)
            is_eth_exhaust = is_own_exhaust & (
                ((raw[:, self._c_kw] & ETHEREAL_KEYWORD_BIT) != 0)
                | (c_static[:, CD_NEC_ETHEREAL] > 0.5)
            )

            # Fuse deck (47 + 1) + SB counts (3) + Exhaust (2) = 53 cols in ONE spread-sink index_add
            card_b_vals = torch.cat(
                [
                    deck_arch_vals,
                    deck_w.unsqueeze(1),
                    is_sb_hand.float().unsqueeze(1),
                    is_sb_dd.float().unsqueeze(1),
                    torch.where(is_sb_any, c_cnt, 0.0).unsqueeze(1),
                    torch.where(is_soul_exhaust, c_cnt, 0.0).unsqueeze(1),
                    torch.where(is_eth_exhaust, c_cnt, 0.0).unsqueeze(1),
                ],
                dim=1,
            )  # (M, 53)
            card_b_buf = torch.zeros((B + sink_b, 53), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_deck_card | is_sb_any | is_own_exhaust, b_tok, sink_b_rows),
                card_b_vals,
            )[:B]
            deck_feat_b = _symlog(card_b_buf[:, :CD_GLOBAL_DECK_DIM])  # (B, 48)
            sb_in_hand_b = (card_b_buf[:, 48] > 0.5).float()
            sb_in_dd_b = (card_b_buf[:, 49] > 0.5).float()
            sb_any_cnt_b = card_b_buf[:, 50]
            souls_exhaust_b = card_b_buf[:, 51]
            eth_exhaust_b = card_b_buf[:, 52]

            # Max Sovereign Blade damage & replay across HAND + DRAW + DISCARD + PLAY
            sb_max_dmg_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(is_sb_any, b_tok, sink_b_rows), sb_tot_dmg, reduce="amax", include_self=True
            )[:B]
            sb_max_rep_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(is_sb_any, b_tok, sink_b_rows), sb_rep_val, reduce="amax", include_self=True
            )[:B]

            # ---- 8. HISTORY_COURSE 2 live per-card combat features on playable Attacks in Zone.HAND ----
            hc_active_b = is_combat_kind_b & owns_hc_b
            c_hc_play_atk = (
                shared.c_in_hand
                & hc_active_b[b_tok]
                & ((raw[:, self._c_hflags] & int(HandFlag.CAN_PLAY)) != 0)
                & self._card_is_attack[cid]
            )
            seat_energy_b = shared.seat_b[:, S_ENERGY].clamp_min(0.0)
            c_is_x_cost = (raw[:, self._c_cflags] & int(CostFlag.COSTS_X)) != 0
            c_eff_cost = torch.where(
                c_is_x_cost,
                seat_energy_b[b_tok],
                raw[:, self._c_ecost].float().clamp_min(0.0),
            )
            hand_max_atk_cost_b = torch.full((B + sink_b,), -1.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_hc_play_atk, b_tok, sink_b_rows),
                torch.where(c_hc_play_atk, c_eff_cost, -1.0),
                reduce="amax",
                include_self=True,
            )[:B]
            hc_cheaper_hand_max = (
                c_hc_play_atk
                & (hand_max_atk_cost_b[b_tok] >= 0.0)
                & (c_eff_cost < hand_max_atk_cost_b[b_tok])
            ).float()

            if self._has_pub_v2:
                tok_is_own_hc = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.bool).scatter_(
                    0, torch.where(is_own_hc, dest, sink_bt_rows), True
                )[: BT + 1]
                is_hc_pcm = (
                    (types == int(Ent.PUB_CARD_META))
                    & shared.rel0_tok_ok
                    & tok_is_own_hc[shared.rel0_tok]
                    & (raw[:, self._pcm_role] == int(PubCardMetaRole.HISTORY_COURSE_ATTACK))
                )
                pcm_cid = torch.where(is_hc_pcm, raw[:, self._pcm_cid].long(), 0).clamp(0, self.n_card_rows - 1)
                pcm_ec_raw = raw[:, self._pcm_ecost].float()
                pcm_is_x = (raw[:, self._pcm_flags] & int(PubCardMetaFlag.COSTS_X)) != 0
                pcm_ec_eff = torch.where(
                    pcm_is_x,
                    seat_energy_b[shared.rel0_b],
                    torch.where(pcm_ec_raw >= 0.0, pcm_ec_raw, self._card_base_cost[pcm_cid]),
                )
                hc_cached_cost_b = torch.full((B + sink_b,), -1.0, device=dev, dtype=torch.float32).scatter_reduce(
                    0,
                    torch.where(is_hc_pcm, shared.rel0_b, sink_b_rows),
                    torch.where(is_hc_pcm, pcm_ec_eff, -1.0),
                    reduce="amax",
                    include_self=True,
                )[:B]
                hc_cheaper_cached = (
                    c_hc_play_atk
                    & (hc_cached_cost_b[b_tok] >= 0.0)
                    & (c_eff_cost < hc_cached_cost_b[b_tok])
                ).float()
            else:
                hc_cheaper_cached = torch.zeros(M, device=dev, dtype=torch.float32)

            card_feat = torch.cat(
                [c_static, hc_cheaper_hand_max.unsqueeze(1), hc_cheaper_cached.unsqueeze(1)], dim=1
            )  # (M, 56)

            # ---- 9. Ent.GLOBAL 34-dim combat pile/power/relic states (strictly 0 out of combat) ----
            player_hp_b = shared.seat_b[:, S_HP].clamp_min(1.0)
            player_doom_b = pw_g_b[:, 5]
            player_doom_ratio_b = (player_doom_b / player_hp_b).clamp(0.0, 2.0)
            player_doom_lethal_b = ((player_doom_b > 0.0) & (player_doom_b >= player_hp_b)).float()

            combat_feat_b = torch.stack(
                [
                    sb_in_hand_b,                        # 48: sb_in_hand
                    sb_in_dd_b,                          # 49: sb_in_draw_or_discard
                    _symlog(sb_any_cnt_b),               # 50: sb_anywhere_count
                    _symlog(sb_max_dmg_b),               # 51: sb_max_total_dmg
                    _symlog(sb_max_rep_b),               # 52: sb_max_replay
                    _symlog(pw_g_b[:, 0]),               # 53: pw_parry
                    (pw_g_b[:, 1] > 0.5).float(),        # 54: pw_seeking_edge
                    _symlog(pw_g_b[:, 2]),               # 55: pw_sword_sage
                    (pw_g_b[:, 4] > 0.5).float(),        # 56: pw_conqueror_on_enemy
                    _symlog(pw_g_b[:, 3]),               # 57: pw_furnace
                    _symlog(souls_exhaust_b),            # 58: souls_in_exhaust
                    _symlog(eth_exhaust_b),              # 59: ethereal_in_exhaust
                    _symlog(player_doom_b),              # 60: player_doom_amt
                    player_doom_ratio_b,                 # 61: player_doom_vs_hp
                    player_doom_lethal_b,                # 62: player_doom_lethal
                    osty_alive_b,                        # 63: osty_alive
                    _symlog(osty_hp_b),                  # 64: osty_hp
                    _symlog(pw_g_b[:, 7]),               # 65: pw_motif
                    _symlog(pw_g_b[:, 8]),               # 66: pw_mythic_form
                    _symlog(pw_g_b[:, 9]),               # 67: pw_hidden_roots
                    _symlog(pw_g_b[:, 10]),              # 68: pw_archery
                    _symlog(pw_g_b[:, 11]),              # 69: pw_tune
                    _symlog(pw_g_b[:, 12]),              # 70: pw_violent_chord
                    _symlog(pw_g_b[:, 13]),              # 71: pw_all_is_well
                    _symlog(pw_g_b[:, 14]),              # 72: pw_ennui
                    _symlog(pw_g_b[:, 15]),              # 73: pw_ecstasy
                    _symlog(osty_max_hp_b),              # 74: osty_max_hp
                    _symlog(hp_loss_combat_b),           # 75: ic_hp_loss_events_combat
                    (pw_g_b[:, 6] > 0.5).float(),        # 76: has_no_draw_debuff
                    owns_hc_b.float(),                   # 77: owns_history_course
                    stone_cal_armed_b,                   # 78: stone_calendar_armed_t7
                    owns_pyr_b,                          # 79: owns_runic_pyramid
                    owns_tears_b,                        # 80: owns_paels_tears
                    _symlog(pw_g_b[:, 16]),              # 81: regent_star_creation_pw
                ],
                dim=1,
            ) * in_combat_f.unsqueeze(1)  # (B, 34)

            g_feat = torch.cat([deck_feat_b, combat_feat_b], dim=1)  # (B, 82)
            return card_feat, power_feat, relic_feat, opt_static_feat, row_lose_rid, row_gain_rid, g_feat

    def project_features(
        self,
        card_feat: Tensor,
        power_feat: Tensor,
        relic_feat: Tensor,
        opt_static_feat: Tensor,
        row_lose_rid: Tensor,
        row_gain_rid: Tensor,
        g_feat: Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable projection of pre-extracted ClassDeckMech features into ``out_dtype``."""
        w_opt = self.option_in.weight.to(out_dtype)
        ent_delta = F.linear(
            torch.cat([card_feat, power_feat, relic_feat, opt_static_feat], dim=1).to(out_dtype),
            torch.cat(
                [
                    self.card_in.weight.to(out_dtype),
                    self.power_in.weight.to(out_dtype),
                    self.relic_in.weight.to(out_dtype),
                    w_opt[:, :N_TRADER_OPT_STATIC],
                ],
                dim=1,
            ),
        )
        M = row_lose_rid.shape[0]
        ar_m = torch.arange(M, device=row_lose_rid.device, dtype=torch.long) % self.n_relic_rows
        lose_lut = F.linear(
            self.lose_relic_emb.weight.to(out_dtype),
            w_opt[:, N_TRADER_OPT_STATIC : N_TRADER_OPT_STATIC + D_TRADER_EMB],
        )
        gain_lut = F.linear(
            self.gain_relic_emb.weight.to(out_dtype),
            w_opt[:, N_TRADER_OPT_STATIC + D_TRADER_EMB :],
        )
        lose_act = row_lose_rid > 0
        gain_act = row_gain_rid > 0
        opt_emb_delta = (
            lose_lut[torch.where(lose_act, row_lose_rid, ar_m)] * lose_act.to(out_dtype).unsqueeze(-1)
            + gain_lut[torch.where(gain_act, row_gain_rid, ar_m)] * gain_act.to(out_dtype).unsqueeze(-1)
        )
        ent_delta = ent_delta + opt_emb_delta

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
        feats = self.extract_features(types, raw, rel, dest, B, T, shared=shared)
        return self.project_features(*feats, out_dtype)
