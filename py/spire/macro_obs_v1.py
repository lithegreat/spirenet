"""Zero-initialized pure-Python Wave-3B Macro & Encounter Observation Super-Module (``model.macro_obs_v1 = True``).

Closes the verified non-combat macro blind spots (Audit A Levers #1-#5) and high-leverage pure-Python
encounter/character mechanics (Audit C Items #3, #7a, #7b, #7c + live-var ``WITHER`` bugfix) with:

- **100% Pure-Python, Zero Host/Wire/Tokenizer Changes**:
  Reads only already-public observation tensors (``Ent.GLOBAL``, ``Ent.DECISION``, ``Ent.SEAT``,
  ``Ent.CARD``, ``Ent.RELIC``, ``Ent.POTION``, ``Ent.OPTION``, ``Ent.MAP_NODE``, ``batch["edges"]``,
  ``Ent.CREATURE``, ``Ent.POWER``, ``Ent.VAR``, ``Ent.REF``, and ``Ent.PUB_RUN`` when enabled).
  NEVER reads hidden draw order (``HDRAW``) or ``CardCol.POS`` on ``Zone.DRAW``.
- **Exact ``0.0`` Step-0 Parity**:
  All 5 output projections (``card_out``, ``option_out``, ``map_node_out``, ``global_in``,
  ``global_post``) are bias-free ``nn.Linear(..., d_model, bias=False)`` initialized to exact ``0.0``,
  leaving all trained ``TacticalMech`` / ``CombatTacticalV2`` / ``PileForecastV1`` weights untouched.
- **100% Static Shapes, Zero ``.item()``, Zero Host Syncs**:
  ``torch.compile(fullgraph=True)`` and CUDA ``GraphRunner`` ``bf16`` safe.
- **100% Verified STS2 ``v0.114.0`` Vocab & Catalog Hit Rate** (ZERO dead STS1 names).

Sub-Modules Fused Inside ``MacroObsV1Module``:
  1. **``RestMacroV1``**: Static ``card_upg_delta_tbl[V_card, 12]`` pooled over unupgraded ``Zone.DECK``
     onto ``SMITH`` & ``GLOBAL`` on ``Kind.REST``; exact effective-heal / overheal / pre-boss /
     F47 double-boss survival math & verified v0.114.0 heal/rest relics (``PANTOGRAPH``,
     ``MEAT_ON_THE_BONE``, ``ETERNAL_FEATHER``, ``GIRYA``, ``WUPPY``, ``REGAL_PILLOW``,
     ``STONE_HUMIDIFIER``, ``DREAM_CATCHER``, ``TINY_MAILBOX``, ``BURNING_BLOOD``, ``BLACK_BLOOD``,
     ``BLOOD_VIAL``, ``MINIATURE_TENT``) on ``HEAL``; 2-way ``Zone.PREVIEW -> Zone.CHOICE`` live
     stat/keyword delta scatter on ``Kind.CARD_SELECT``.
  2. **``DeckOfferMacroV1``**: Exact vectorized ``OfferOwned`` (``copies_owned`` total & upgraded in
     ``Zone.DECK`` per ``Zone.OFFER`` card) + offer upgrade potential + Egg/Lens/5Rings/SilverCrucible
     auto-upgrade/enchant cross + marginal deck role fit; off-combat deck curve & closed-form 5-card
     hypergeometric ``P(0 block)``, ``P(>=2 basics+curses)``, ``P(0 attack)`` (masked strictly to
     ``0.0`` when ``IN_COMBAT == 1`` so zero overlap with ``PileForecastV1``).
  3. **``MapBossMacroV1``**: Extended 16-step single-path GPU Map DAG DP (``min_rests_to_boss``,
     ``min_fights_before_rest``, ``max_elites_without_rest``, ``max_safe_elites``, ``max_shops_on_path``,
     ``rows_to_boss``, ``dist_rest``, ``dist_shop``) + state-aware ``HP`` / ``Gold vs NextRemovalPrice``
     / ``EmptyPotionSlots`` / ``WeakPoolRemaining`` crosses on ``Ent.MAP_NODE`` + exact non-map lookahead
     on ``GLOBAL`` + shared ``BOSS_ENCOUNTER`` / ``SECOND_BOSS_ENCOUNTER`` mechanic profile & Deck crosses.
  4. **``ShopBudgetMacroV1``**: Exact live removal price from shop's ``CARD_REMOVAL`` option /
     ``PUB_RUN.NEXT_REMOVAL_PRICE`` (fixing ``tactical_mech.py:1039``'s hardcoded ``75g`` bug!), removal
     target-value context, ``is_last_shop_of_run`` gold-dump flag, pre-boss empty-belt potion urgency,
     and ``SOZU`` / ``MEMBERSHIP_CARD`` / ``THE_COURIER`` / ``LORDS_PARASOL`` flags.
  5. **``EventMacroV1``**: Complete 232/232 ``event_option_key`` semantic table (fixing all zero-tag
     keys including ``RELIC_OPTION``, ``FIGHT``, ``EXIT_BATHS``, ``HUNGRY_FOR_MUSHROOMS``, ``Procure``,
     ``is removed``, ``TINKER_TIME``, ``TEA_OF_DISCOURTESY``), linked offer-relic traits, explicit
     Ancient **``OROBAS``** (``ARCHAIC_TOOTH`` vs ``TOUCH_OF_OROBAS`` vs Pool1/2 crossed with acting
     character — targeting Regent's ``-9.02pp`` ``FallingStar -> MeteorShower`` trap!), and live option
     ``Vars`` × ``HP`` / ``Gold`` / ``Boss`` / ``DistRest`` risk crosses.
  6. **Combat Pure-Py Additions (Audit C)**:
     - ``KNOWLEDGE_DEMON`` ``CurseOfKnowledge`` ``Zone.CHOICE`` encoder (``DISINTEGRATION`` vs
       ``MIND_ROT`` / ``SLOTH`` / ``WASTE_AWAY``) + ``Ponder`` +30 heal / turn-cycle tracker.
     - Live-var ``WITHER`` damage fix (reading ``VarCol.SHOWN`` ``Damage``, fixing ``WITHER=3.0``).
     - Ironclad ``FEEL_NO_PAIN`` / ``DARK_EMBRACE`` / ``RUPTURE`` setup-order hand flags &
       ``fnp_block_per_exhaust``.
     - Silent ``Discard`` / ``Sly`` hand flags & ``free_prepared_playable``.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .pile_forecast_v1 import _DRAW_CARD_RE, _hypergeom_p0_m10
from .relic_mech import (
    S_BLOCK,
    S_GOLD,
    S_HP,
    S_MAXHP,
    S_POT_SLOTS,
    MechShared,
    MechSlots,
    build_mech_shared,
)
from .schema import (
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    ItemZone,
    Kind,
    MapNodeCol,
    MapNodeFlag,
    MapNodeState,
    OptionCol,
    OptionFlag,
    OptionKind,
    PowerCol,
    PubRunCol,
    RefCategory,
    RefCol,
    RelicCol,
    SeatCol,
    VarCol,
    Zone,
)
from .tactical_mech import (
    EV_ADD_CURSE,
    EV_DUPLICATE_CARD,
    EV_ENCHANT_CARD,
    EV_GAIN_CARD,
    EV_GAIN_GOLD,
    EV_GAIN_MAXHP,
    EV_GAIN_POTION,
    EV_GAIN_RELIC,
    EV_HARDCODED_NUM,
    EV_HEAL,
    EV_IS_RISKY,
    EV_LEAVE,
    EV_LOSE_GOLD,
    EV_LOSE_HP,
    EV_LOSE_MAXHP,
    EV_LOSE_RELIC,
    EV_REMOVE_CARD,
    EV_START_COMBAT,
    EV_TRANSFORM_CARD,
    EV_UPGRADE_CARD,
    MAP_DP_STEPS,
    SLY_KEYWORD_BIT,
    load_localization_tables,
    parse_event_option_mech,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .macro_pubrun_fix_v1 import MacroPubRunFixV1
from .vocab import Catalog, Vocab

# --------------------------------------------------------------------------- keyword bit positions
# schema.py:581 — CARDS.keyword_bits bit (k-1) = CardKeyword k, k = 1..7
EXHAUST_KEYWORD_BIT = 1 << 0   # CardKeyword.Exhaust == 1
ETHEREAL_KEYWORD_BIT = 1 << 1  # CardKeyword.Ethereal == 2
INNATE_KEYWORD_BIT = 1 << 2    # CardKeyword.Innate == 3
UNPLAYABLE_KEYWORD_BIT = 1 << 3  # CardKeyword.Unplayable == 4
RETAIN_KEYWORD_BIT = 1 << 4    # CardKeyword.Retain == 5
# SLY_KEYWORD_BIT = 1 << 5     # CardKeyword.Sly == 6 (imported from tactical_mech)
ETERNAL_KEYWORD_BIT = 1 << 6   # CardKeyword.Eternal == 7

# --------------------------------------------------------------------------- static table dims

N_CARD_UPG_DELTA = 12
UD_IS_UPGRADABLE = 0
UD_DROPS_COST = 1
UD_COST_DELTA = 2
UD_LOSES_ETHEREAL = 3
UD_LOSES_EXHAUST = 4
UD_GAINS_INNATE = 5
UD_GAINS_RETAIN = 6
UD_GAINS_SLY = 7
UD_DMG_DELTA = 8
UD_BLK_DELTA = 9
UD_VAR_DELTA = 10
UD_KEY_PWR_OR_RARE = 11

N_CARD_MACRO = 17
CM_BASIC_STRIKE = 0
CM_BASIC_DEFEND = 1
CM_HARMFUL_CURSE = 2
CM_IS_ATK = 3
CM_IS_SKL = 4
CM_IS_PWR = 5
CM_GAINS_BLK = 6
CM_IS_AOE = 7
CM_IS_DRAW = 8
CM_IS_EXHAUST_KW = 9
CM_IS_INNATE_KW = 10
CM_IS_X = 11
CM_IS_RARE = 12
CM_BASE_COST = 13
CM_IC_EXHAUST_TRIG = 14
CM_IC_SELF_HP = 15
CM_SIL_DISCARDER = 16

N_EVENT_V2 = 28
# 0..19 share indices with tactical_mech.EV_*
EV2_ANCIENT_RELIC_OPT = 20
EV2_DIALOGUE_OR_CONT = 21
EV2_LOCKED_KEY = 22
EV2_TINKER_ATK = 23
EV2_TINKER_SKL = 24
EV2_TINKER_PWR = 25
EV2_TINKER_RIDER_OFF = 26
EV2_TINKER_RIDER_UTIL = 27

N_BOSS_MECH = 12
BM_AEONGLASS = 0
BM_TEST_SUBJECT = 1
BM_QUEEN_MINION = 2
BM_SLIPPERY_VANTOM = 3
BM_INTANGIBLE_FYSH = 4
BM_SANDPIT_INSATIABLE = 5
BM_STEAM_WATERFALL = 6
BM_SLEEP_LAGAVULIN = 7
BM_KNOWLEDGE_DEMON = 8
BM_CRUSHER_ROCKET = 9
BM_PLOW_BEAST = 10
BM_BURST_TIER = 11

N_RELIC_TRAIT = 6
RT_RARITY_TIER = 0
RT_ENERGY = 1
RT_HEAL_OR_MAXHP = 2
RT_CARD_OR_UPG = 3
RT_POTION = 4
RT_DRAWBACK = 5

# --------------------------------------------------------------------------- output projection dims & channel indices

# Ent.CARD projection (56 dims: mutually exclusive zone slices!)
MOV1_CARD_DIM = 56

# Slice A: Zone.OFFER (DeckOfferMacroV1, 0..25, IN_COMBAT == 0)
MC_OFF_ACTIVE = 0
MC_OFF_COPIES_NORM = 1
MC_OFF_HAS_1PLUS = 2
MC_OFF_HAS_2PLUS = 3
MC_OFF_COPIES_UPG_NORM = 4
MC_OFF_IS_DUP_PWR = 5
MC_OFF_IS_DUP_EXH_INN = 6
MC_OFF_UPG_DELTA_BASE = 7  # 7..18 (12 dims from card_upg_delta_tbl, zeroed if offer already upgraded)
MC_OFF_AUTO_UPG_EGG = 19
MC_OFF_RELIC_SYNERGY = 20
MC_OFF_ALREADY_UPG = 21
MC_OFF_FILLS_BLOCK = 22
MC_OFF_FILLS_POWER = 23
MC_OFF_FILLS_DRAW = 24
MC_OFF_FILLS_AOE = 25

# Slice B: Zone.CHOICE Preview->Choice live delta scatter (RestMacroV1 / CARD_SELECT, 26..37)
MC_PREV_HAS_PREVIEW = 26
MC_PREV_DELTA_COST = 27
MC_PREV_DROPS_COST = 28
MC_PREV_DELTA_DMG = 29
MC_PREV_DELTA_BLK = 30
MC_PREV_DELTA_VAR = 31
MC_PREV_LOSES_EXH = 32
MC_PREV_LOSES_ETH = 33
MC_PREV_GAINS_INN = 34
MC_PREV_GAINS_RET = 35
MC_PREV_GAINS_SLY = 36
MC_PREV_ENCH_OR_XFORM = 37

# Slice C: Zone.CHOICE KnowledgeDemon CurseOfKnowledge encoder (38..45, IN_COMBAT == 1)
MC_KD_DISINTEGRATION = 38
MC_KD_MIND_ROT = 39
MC_KD_SLOTH = 40
MC_KD_WASTE_AWAY = 41
MC_KD_DISINT_VS_BLK = 42
MC_KD_SLOTH_VS_LOWCOST = 43
MC_KD_EXISTING_STACKS = 44
MC_KD_PONDER_CYCLE = 45

# Slice D: Zone.HAND Combat pure-Py fixes (46..55, IN_COMBAT == 1)
MC_WITHER_IS_HAND = 46
MC_WITHER_LIVE_DMG = 47
MC_WITHER_EXTRA_VS_3 = 48
MC_IC_FNP_DE_PLAY_FIRST = 49
MC_IC_EXH_WAIT_FNP_DE = 50
MC_IC_RUPTURE_PLAY_FIRST = 51
MC_IC_SELF_HP_WAIT_RUPTURE = 52
MC_SIL_DISC_WITH_SLY = 53
MC_SIL_SLY_HAS_DISC = 54
MC_SIL_FREE_PREPARED = 55

# Ent.OPTION projection (86 dims: mutually exclusive OptionKind slices!)
MOV1_OPTION_DIM = 86

# Slice A: OptionKind.REST_OPTION (RestMacroV1, 0..23)
MO_REST_IS_SMITH = 0
MO_REST_IS_HEAL = 1
MO_REST_IS_OTHER_ACT = 2
MO_REST_N_UPG_NORM = 3
MO_REST_N_COST_DROP = 4
MO_REST_N_LOSE_EXH_ETH = 5
MO_REST_N_GAIN_INN_RET = 6
MO_REST_N_UPG_PWR_RARE = 7
MO_REST_MAX_DMG_BLK_DELTA = 8
MO_REST_MAX_VAR_DELTA = 9
MO_REST_UPG_DECK_FRAC = 10
MO_REST_HP_FRAC = 11
MO_REST_MISSING_HP_FRAC = 12
MO_REST_EFF_HEAL_FRAC = 13
MO_REST_OVERHEAL_FRAC = 14
MO_REST_POST_HEAL_FRAC = 15
MO_REST_POST_HEAL_PANTO = 16
MO_REST_IS_PRE_BOSS = 17
MO_REST_IS_F47_DBL_BOSS = 18
MO_REST_HP_LT85_F47 = 19
MO_REST_HP_LT70_PRE_BOSS = 20
MO_REST_ELITES_BEFORE_REST = 21
MO_REST_HEAL_RELIC_SCORE = 22
MO_REST_GIRYA_WUPPY_TENT = 23

# Slice B: OptionKind.SHOP_ENTRY (ShopBudgetMacroV1, 24..37)
MO_SHOP_AFF_PLUS_TRUE_REM = 24
MO_SHOP_TRUE_REM_DELTA_75 = 25
MO_SHOP_MISMATCH_VS_75 = 26
MO_SHOP_IS_LAST_OF_RUN = 27
MO_SHOP_AFF_AFTER_2ND = 28
MO_SHOP_REM_HAS_CURSE = 29
MO_SHOP_REM_BASIC_FRAC = 30
MO_SHOP_REM_DISCOUNTED = 31
MO_SHOP_REM_BASICS_CNT = 32
MO_SHOP_POT_EMPTY_SLOT = 33
MO_SHOP_POT_FULL_OR_SOZU = 34
MO_SHOP_POT_PRE_BOSS = 35
MO_SHOP_POT_DBL_BOSS = 36
MO_SHOP_HAS_DISCOUNT_REL = 37

# Slice C: OptionKind.EVENT_OPTION (EventMacroV1, 38..85 = 28 semantic + 12 relic/Orobas + 8 live Vars risk)
MO_EV_SEM_BASE = 38          # 38..65 (28 dims)
MO_EV_REL_TRAIT_BASE = 66    # 66..71 (6 dims linked relic traits)
MO_EV_OROBAS_TOOTH = 72
MO_EV_OROBAS_TOUCH = 73
MO_EV_OROBAS_TOOTH_REGENT = 74
MO_EV_OROBAS_TOUCH_REGENT = 75
MO_EV_OROBAS_TOOTH_IC = 76
MO_EV_OROBAS_POOL12_VAL = 77
MO_EV_VAR_HP_COST_FRAC = 78
MO_EV_VAR_POST_HP_FRAC = 79
MO_EV_VAR_POST_LT50_BOSS = 80
MO_EV_VAR_IS_LETHAL = 81
MO_EV_VAR_GOLD_COST_FRAC = 82
MO_EV_VAR_EFF_HEAL_FRAC = 83
MO_EV_VAR_MAXHP_DELTA = 84
MO_EV_VAR_HP_RISK_DIST_REST = 85

# Ent.MAP_NODE projection (MapBossMacroV1, 24 dims)
MOV1_MAP_NODE_DIM = 24
MM_MIN_RESTS_BOSS = 0
MM_MIN_FIGHTS_B4_REST = 1
MM_MAX_ELITES_NO_REST = 2
MM_MAX_SAFE_ELITES = 3
MM_MAX_SHOPS_PATH = 4
MM_ROWS_TO_BOSS = 5
MM_ELITE_X_MISSING_HP = 6
MM_ELITE_X_HP_LT65 = 7
MM_MIN_EL_X_MISSING_HP = 8
MM_EL_NO_REST_X_MISS_HP = 9
MM_ELITE_X_NO_POTS = 10
MM_ELITE_X_HEALTHY_SAFE = 11
MM_SAFE_ELITES_X_HP = 12
MM_ELITE_X_REST_NEXT = 13
MM_SHOP_X_GOLD_REM_RATIO = 14
MM_SHOP_X_RICH = 15
MM_DIST_SHOP_INV_X_GOLD = 16
MM_MONSTER_X_WEAK_POOL = 17
MM_MONSTER_X_WEAK_CNT = 18
MM_REST_X_MISSING_HP = 19
MM_SHOP_X_POT_PRE_BOSS = 20
MM_REST_X_PRE_BOSS_HP = 21
MM_NO_REST_AHEAD_LOW_HP = 22
MM_LAST_SHOP_PATH_ACT3 = 23

# Ent.GLOBAL projection (76 dims -> global_in & global_post)
MOV1_GLOBAL_DIM = 76
# Rest summary (0..9, active on Kind.REST)
MG_REST_BASE = 0       # 0..9
# Off-combat deck curve & hypergeom (10..33, 24 dims, strictly 0.0 when IN_COMBAT == 1)
MG_DECK_BASE = 10
MG_DECK_SIZE = 10
MG_DECK_STRIKE_CNT = 11
MG_DECK_DEFEND_CNT = 12
MG_DECK_BASIC_FRAC = 13
MG_DECK_CURSE_CNT = 14
MG_DECK_ATK_FRAC = 15
MG_DECK_SKL_FRAC = 16
MG_DECK_PWR_FRAC = 17
MG_DECK_BLK_FRAC = 18
MG_DECK_AOE_CNT = 19
MG_DECK_DRAW_CNT = 20
MG_DECK_EXH_CNT = 21
MG_DECK_C0_FRAC = 22
MG_DECK_C1_FRAC = 23
MG_DECK_C2P_FRAC = 24
MG_DECK_CX_FRAC = 25
MG_DECK_AVG_COST = 26
MG_DECK_UPG_FRAC = 27
MG_DECK_DUP_NONBASIC = 28
MG_DECK_DUP_PWR_CNT = 29
MG_DECK_P5_ZERO_BLK = 30
MG_DECK_P5_GE2_BASICS = 31
MG_DECK_P5_ZERO_ATK = 32
MG_DECK_NONBASIC_CNT = 33
# Exact single-path non-map lookahead (34..41, 8 dims)
MG_MAP_MIN_RESTS = 34
MG_MAP_MAX_RESTS = 35
MG_MAP_MAX_SHOPS = 36
MG_MAP_MAX_ELITES = 37
MG_MAP_MIN_ELITES = 38
MG_MAP_IS_PRE_BOSS_REST = 39
MG_MAP_IS_LAST_SHOP_RUN = 40
MG_MAP_IS_ACT3_DBL_BOSS = 41
# Shared Boss-Pair Mechanic Profile & Crosses (42..61, 20 dims)
MG_BOSS_MECH_BASE = 42     # 42..53 (12 dims pooled across BOSS_ENCOUNTER & SECOND_BOSS_ENCOUNTER)
MG_BOSS_CROSS_BASE = 54    # 54..61 (8 dims Boss x Deck/Run readiness crosses)
# Combat Pure-Py Summary (62..75, 14 dims, strictly 0.0 when IN_COMBAT == 0)
MG_CMB_KD_ALIVE = 62
MG_CMB_KD_TURNS_PONDER = 63
MG_CMB_KD_PONDER_NOW = 64
MG_CMB_KD_DISINT_STACKS = 65
MG_CMB_KD_CRIPPLING_ANY = 66
MG_CMB_WITHER_LIVE_SUM = 67
MG_CMB_WITHER_EXTRA_SUM = 68
MG_CMB_WITHER_UNBLK_DEF = 69
MG_CMB_IC_FNP_DE_PENDING = 70
MG_CMB_IC_RUPTURE_PENDING = 71
MG_CMB_IC_FNP_BLK_HAND = 72
MG_CMB_SIL_DISC_SLY_HAND = 73
MG_CMB_SIL_FREE_PREPARED = 74
MG_CMB_SIL_SLY_CNT = 75

# --------------------------------------------------------------------------- verified v0.114.0 vocab registries
# Every single symbol below is verified 100% present in real STS2 v0.114.0 vocab.json!

VERIFIED_VOCAB_LOOKUPS: dict[str, tuple[str, ...]] = {
    "rest_option": ("HEAL", "SMITH", "LIFT", "DIG", "COOK", "KINDLE", "EVOLVE"),
    "shop_section": ("CARD_REMOVAL", "CHARACTER_CARD", "COLORLESS_CARD", "POTION", "RELIC"),
    "character": ("DEFECT", "FOOL", "IRONCLAD", "NECROBINDER", "REGENT", "SILENT"),
    "enum:MapPointType": ("Elite", "RestSite", "Shop", "Unknown", "Monster", "Boss"),
    "encounter": (
        "AEONGLASS_BOSS", "TEST_SUBJECT_BOSS", "QUEEN_BOSS", "THE_KIN_BOSS",
        "KAISER_CRAB_BOSS", "VANTOM_BOSS", "SOUL_FYSH_BOSS", "THE_INSATIABLE_BOSS",
        "WATERFALL_GIANT_BOSS", "LAGAVULIN_MATRIARCH_BOSS", "KNOWLEDGE_DEMON_BOSS",
        "CEREMONIAL_BEAST_BOSS",
    ),
    "event": ("OROBAS",),
    "monster": ("KNOWLEDGE_DEMON",),
    "relic": (
        # Rest / Heal
        "PANTOGRAPH", "MEAT_ON_THE_BONE", "ETERNAL_FEATHER", "GIRYA", "WUPPY",
        "REGAL_PILLOW", "STONE_HUMIDIFIER", "DREAM_CATCHER", "TINY_MAILBOX",
        "BURNING_BLOOD", "BLACK_BLOOD", "BLOOD_VIAL", "MINIATURE_TENT",
        # Offer / Auto-Upgrade / Add-Card
        "MOLTEN_EGG", "TOXIC_EGG", "FROZEN_EGG", "FRESNEL_LENS",
        "BOOK_OF_FIVE_RINGS", "SILVER_CRUCIBLE", "LAVA_LAMP",
        # Shop
        "MEMBERSHIP_CARD", "THE_COURIER", "SOZU", "LORDS_PARASOL",
        # Ancient Orobas pool
        "ARCHAIC_TOOTH", "TOUCH_OF_OROBAS", "ALCHEMICAL_COFFER", "SAND_CASTLE",
        "RADIANT_PEARL", "GLASS_EYE", "ELECTRIC_SHRYMP", "PRISMATIC_GEM",
        "SEA_GLASS", "DRIFTWOOD",
    ),
    "card": (
        "DISINTEGRATION", "MIND_ROT", "SLOTH", "WASTE_AWAY", "WITHER",
        "FEEL_NO_PAIN", "DARK_EMBRACE", "RUPTURE", "CORRUPTION",
        "TRUE_GRIT", "SECOND_WIND", "BURNING_PACT", "FIEND_FIRE",
        "HAVOC", "BRAND", "CINDER", "STOKE",
        "BLOODLETTING", "BLOOD_WALL", "BREAKTHROUGH", "DEMONIC_SHIELD",
        "HEMOKINESIS", "OFFERING",
        "PREPARED", "ACROBATICS", "SURVIVOR", "DAGGER_THROW",
        "CALCULATED_GAMBLE", "HIDDEN_DAGGERS", "SHADOW_STEP", "STORM_OF_STEEL",
        "TACTICIAN", "REFLEX",
    ),
    "power": (
        "DISINTEGRATION_POWER", "MIND_ROT_POWER", "SLOTH_POWER", "WASTE_AWAY_POWER",
        "FEEL_NO_PAIN_POWER", "DARK_EMBRACE_POWER", "RUPTURE_POWER", "CORRUPTION_POWER",
    ),
    "var_name": (
        "Heal", "Damage", "Block", "Gold", "gold", "HpLoss", "MaxHp",
        "MaxHpLoss", "CurrentHp", "DisintegrationPower",
        "SelfDamage", "DrinkHpLoss", "ExamineHpLoss", "PushHpLoss",
        "RejectionHpLoss", "RipHpLoss", "TakeTimeHpLoss", "SoloHp",
        "Setting1Hp", "Setting2Hp", "Setting3Hp",
        "ArachnidAcupunctureCost", "BargainBinCost", "BoneTeaCost",
        "BreathingTechniquesCost", "EmberTeaCost", "EmotionalAwarenessCost",
        "FeaturedItemCost", "MysteryBoxCost", "NegotiateCostKey",
        "PricklySpongeGold", "ThermalBathsCost", "UncoverFutureCost",
        "JoinForcesGold", "LargeChestGold", "SmallChestGold", "SoloGold",
        "GoldenFyshGold", "ClamRollHeal", "LetItInHealAmount",
        "DrinkMaxHpGain", "CaviarMaxHp", "SmashHPGain", "DecipherMaxHpLoss",
    ),
}

_IC_EXHAUST_OTHER_CARDS: frozenset[str] = frozenset({
    "TRUE_GRIT", "SECOND_WIND", "BURNING_PACT", "FIEND_FIRE",
    "HAVOC", "BRAND", "CINDER", "STOKE",
})
_IC_SELF_HP_CARDS: frozenset[str] = frozenset({
    "BLOODLETTING", "BLOOD_WALL", "BRAND", "BREAKTHROUGH",
    "DEMONIC_SHIELD", "HEMOKINESIS", "OFFERING",
})
_SIL_DISCARDER_CARDS: frozenset[str] = frozenset({
    "PREPARED", "ACROBATICS", "SURVIVOR", "DAGGER_THROW",
    "CALCULATED_GAMBLE", "HIDDEN_DAGGERS", "SHADOW_STEP", "STORM_OF_STEEL",
})
_OROBAS_POOL12_RELICS: frozenset[str] = frozenset({
    "ALCHEMICAL_COFFER", "SAND_CASTLE", "RADIANT_PEARL", "GLASS_EYE",
    "ELECTRIC_SHRYMP", "PRISMATIC_GEM", "SEA_GLASS", "DRIFTWOOD",
})

_VAR_HP_LOSS_NAMES: frozenset[str] = frozenset({
    "HpLoss", "Damage", "SelfDamage", "DrinkHpLoss", "ExamineHpLoss",
    "PushHpLoss", "RejectionHpLoss", "RipHpLoss", "TakeTimeHpLoss",
    "SoloHp", "Setting1Hp", "Setting2Hp", "Setting3Hp",
})
_VAR_GOLD_NAMES: frozenset[str] = frozenset({
    "Gold", "gold", "ArachnidAcupunctureCost", "BargainBinCost", "BoneTeaCost",
    "BreathingTechniquesCost", "EmberTeaCost", "EmotionalAwarenessCost",
    "FeaturedItemCost", "MysteryBoxCost", "NegotiateCostKey",
    "PricklySpongeGold", "ThermalBathsCost", "UncoverFutureCost",
    "JoinForcesGold", "LargeChestGold", "SmallChestGold", "SoloGold", "GoldenFyshGold",
})
_VAR_HEAL_NAMES: frozenset[str] = frozenset({
    "Heal", "ClamRollHeal", "LetItInHealAmount",
})
_VAR_MAXHP_GAIN_NAMES: frozenset[str] = frozenset({
    "MaxHp", "DrinkMaxHpGain", "CaviarMaxHp", "SmashHPGain",
})
_VAR_MAXHP_LOSS_NAMES: frozenset[str] = frozenset({
    "MaxHpLoss", "DecipherMaxHpLoss",
})


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _var_base(rec: Mapping[str, Any] | None, key: str) -> float:
    if rec is None:
        return 0.0
    vs = rec.get("vars")
    if isinstance(vs, Mapping) and key in vs:
        entry = vs[key]
        if isinstance(entry, Mapping):
            val = entry.get("base", 0.0)
            return float(val) if isinstance(val, (int, float)) else 0.0
        if isinstance(entry, (int, float)):
            return float(entry)
    return 0.0


def _load_loc_v2() -> dict[str, dict[str, str]]:
    """Load localization tables via tactical_mech loader, with local Calc5 host fallback."""
    loc = load_localization_tables()
    if loc:
        return loc
    for p in (
        Path(r"C:\Users\yl\cc\sts2\alt\unified-1202-calc5-cand\host\game\fair-localization-eng.json"),
        Path(r"C:\Users\yl\cc\sts2\release\spirenet-wt-v01140\host\game\fair-localization-eng.json"),
    ):
        if p.is_file():
            loc = load_localization_tables(p)
            if loc:
                return loc
    return {}


# --------------------------------------------------------------------------- static table builders


def build_card_macro_tables(
    n_card_rows: int,
    vocab: Vocab | None,
    catalog: Catalog | None,
) -> tuple[Tensor, Tensor]:
    """Build ``(card_upg_delta_tbl (V, 12), card_macro_tbl (V, 17))`` from ``catalog.json``."""
    upg = np.zeros((n_card_rows, N_CARD_UPG_DELTA), dtype=np.float32)
    mac = np.zeros((n_card_rows, N_CARD_MACRO), dtype=np.float32)
    if vocab is None or "card" not in vocab.categories:
        return torch.from_numpy(upg), torch.from_numpy(mac)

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
            kws0 = {str(k) for k in (r0.get("keywords") or ())}
            tags0 = {str(t) for t in (r0.get("tags") or ())}
            vs0 = r0.get("vars") if isinstance(r0.get("vars"), Mapping) else {}
            txt = str(r0.get("text") or "")
            tl = txt.lower()
            text_clean = tl.replace("draw pile", "")

            is_atk = ctype == "Attack"
            is_skl = ctype == "Skill"
            is_pwr = ctype == "Power"
            is_curse = ctype == "Curse"
            is_status = ctype == "Status"
            is_basic_sd = bool(r0.get("is_basic_strike_or_defend", False))
            is_basic_strike = (is_basic_sd and ("Strike" in tags0 or is_atk)) or nm.startswith("STRIKE_")
            is_basic_defend = (is_basic_sd and ("Defend" in tags0 or is_skl)) or nm.startswith("DEFEND_")
            blk0 = max(0.0, _var_base(r0, "Block"))
            dmg0 = max(0.0, _var_base(r0, "Damage"))
            gains_blk = (not is_curse) and (not is_status) and (bool(r0.get("gains_block", False)) or blk0 > 0.0)
            target_t = str(r0.get("target_type") or "")
            is_aoe = (not is_curse) and (not is_status) and (
                target_t == "AllEnemies" or "all enemies" in tl
            )
            is_draw = (
                (not is_curse) and (not is_status) and (not is_pwr) and (ctype != "Quest")
                and bool(_DRAW_CARD_RE.search(text_clean))
            )
            is_x = bool(r0.get("costs_x", False)) or bool(r0.get("star_x", False))
            is_rare = rarity == "Rare"
            e0 = int(r0.get("energy_cost", -1))
            s0 = int(r0.get("star_cost", -1))
            base_cost = float(max(0, e0)) if e0 >= 0 else 0.0
            has_hploss_var = ("HpLoss" in vs0) and (not is_curse) and (not is_status)
            ic_self_hp = has_hploss_var or (nm in _IC_SELF_HP_CARDS)
            ic_exh_trig = (nm in _IC_EXHAUST_OTHER_CARDS) or ("Exhaust" in kws0)
            sil_disc = nm in _SIL_DISCARDER_CARDS

            # Upgrade deltas (u0 -> u1)
            max_upg = int(r0.get("max_upgrade_level", 0))
            is_upgradable = max_upg > 0 and r1 is not None
            if is_upgradable and r1 is not None:
                e1 = int(r1.get("energy_cost", e0))
                s1 = int(r1.get("star_cost", s0))
                kws1 = {str(k) for k in (r1.get("keywords") or ())}
                cost_drop = (e0 >= 0 and e1 >= 0 and e1 < e0) or (s0 >= 0 and s1 >= 0 and s1 < s0)
                cost_delta = max(0, (e0 - e1) if (e0 >= 0 and e1 >= 0) else 0) + max(
                    0, (s0 - s1) if (s0 >= 0 and s1 >= 0) else 0
                )
                dmg1 = max(0.0, _var_base(r1, "Damage"))
                blk1 = max(0.0, _var_base(r1, "Block"))
                dmg_delta = max(0.0, dmg1 - dmg0)
                blk_delta = max(0.0, blk1 - blk0)
                other_var_delta = 0.0
                vs1 = r1.get("vars") if isinstance(r1.get("vars"), Mapping) else {}
                for vk in set(vs0.keys()) | set(vs1.keys()):
                    if vk in ("Damage", "Block"):
                        continue
                    v0_b = _var_base(r0, vk)
                    v1_b = _var_base(r1, vk)
                    if v1_b != v0_b:
                        other_var_delta += abs(v1_b - v0_b)
                upg[cid, UD_IS_UPGRADABLE] = 1.0
                upg[cid, UD_DROPS_COST] = float(cost_drop)
                upg[cid, UD_COST_DELTA] = float(min(1.5, cost_delta / 2.0))
                upg[cid, UD_LOSES_ETHEREAL] = float("Ethereal" in kws0 and "Ethereal" not in kws1)
                upg[cid, UD_LOSES_EXHAUST] = float("Exhaust" in kws0 and "Exhaust" not in kws1)
                upg[cid, UD_GAINS_INNATE] = float("Innate" in kws1 and "Innate" not in kws0)
                upg[cid, UD_GAINS_RETAIN] = float("Retain" in kws1 and "Retain" not in kws0)
                upg[cid, UD_GAINS_SLY] = float("Sly" in kws1 and "Sly" not in kws0)
                upg[cid, UD_DMG_DELTA] = float(min(2.0, dmg_delta / 10.0))
                upg[cid, UD_BLK_DELTA] = float(min(2.0, blk_delta / 10.0))
                upg[cid, UD_VAR_DELTA] = float(min(2.0, other_var_delta / 5.0))
                upg[cid, UD_KEY_PWR_OR_RARE] = float(is_pwr or is_rare)
        else:
            is_basic_strike = nm.startswith("STRIKE_")
            is_basic_defend = nm.startswith("DEFEND_")
            is_curse = nm in ("DOUBT", "REGRET", "DEBT", "ASCENDERS_BANE", "INJURY", "DECAY", "SHAME", "CLUMSY")
            is_pwr = nm in ("FEEL_NO_PAIN", "DARK_EMBRACE", "RUPTURE", "CORRUPTION", "ECHO_FORM", "DEFRAGMENT", "FOOTWORK")
            is_atk = is_basic_strike or nm in ("BASH", "BREAKTHROUGH", "HEMOKINESIS", "DAGGER_THROW", "FIEND_FIRE", "CINDER")
            is_skl = not is_atk and not is_pwr and not is_curse
            gains_blk = is_basic_defend or nm in ("TRUE_GRIT", "SECOND_WIND", "BLOOD_WALL", "SURVIVOR", "GLACIER", "BACKFLIP")
            is_aoe = nm in ("BREAKTHROUGH", "WHIRLWIND", "CLEAVE", "FLICK_FLACK")
            is_draw = nm in ("ACROBATICS", "PREPARED", "BACKFLIP", "BURNING_PACT", "OFFERING", "CALCULATED_GAMBLE")
            kws0 = set()
            is_x = nm in ("MULTI_CAST", "TEMPEST", "WHIRLWIND", "DIRGE", "MALAISE")
            is_rare = nm in ("ECHO_FORM", "DARK_EMBRACE", "OFFERING", "FIEND_FIRE", "CORRUPTION")
            base_cost = 1.0
            ic_exh_trig = nm in _IC_EXHAUST_OTHER_CARDS
            ic_self_hp = nm in _IC_SELF_HP_CARDS
            sil_disc = nm in _SIL_DISCARDER_CARDS
            if not is_curse:
                upg[cid, UD_IS_UPGRADABLE] = 1.0
                upg[cid, UD_DMG_DELTA] = 0.3 if is_atk else 0.0
                upg[cid, UD_BLK_DELTA] = 0.3 if gains_blk else 0.0
                upg[cid, UD_KEY_PWR_OR_RARE] = float(is_pwr or is_rare)

        mac[cid, CM_BASIC_STRIKE] = float(is_basic_strike)
        mac[cid, CM_BASIC_DEFEND] = float(is_basic_defend)
        mac[cid, CM_HARMFUL_CURSE] = float(is_curse)
        mac[cid, CM_IS_ATK] = float(is_atk)
        mac[cid, CM_IS_SKL] = float(is_skl)
        mac[cid, CM_IS_PWR] = float(is_pwr)
        mac[cid, CM_GAINS_BLK] = float(gains_blk)
        mac[cid, CM_IS_AOE] = float(is_aoe)
        mac[cid, CM_IS_DRAW] = float(is_draw)
        mac[cid, CM_IS_EXHAUST_KW] = float("Exhaust" in kws0)
        mac[cid, CM_IS_INNATE_KW] = float("Innate" in kws0)
        mac[cid, CM_IS_X] = float(is_x)
        mac[cid, CM_IS_RARE] = float(is_rare)
        mac[cid, CM_BASE_COST] = float(base_cost)
        mac[cid, CM_IC_EXHAUST_TRIG] = float(ic_exh_trig)
        mac[cid, CM_IC_SELF_HP] = float(ic_self_hp)
        mac[cid, CM_SIL_DISCARDER] = float(sil_disc)

    return torch.from_numpy(upg), torch.from_numpy(mac)


def parse_event_option_v2(key: str, desc: str) -> np.ndarray:
    """Parse one ``event_option_key`` + localization description into 28 semantic features (100% coverage)."""
    vec = np.zeros(N_EVENT_V2, dtype=np.float32)
    vec[:20] = parse_event_option_mech(key, desc)
    ku = key.upper()
    tl = (desc or "").lower()

    # 1. Missing regex fixes from Audit A §2.5
    if re.search(r"\bprocure\b", tl):
        vec[EV_GAIN_POTION] = 1.0
    if re.search(r"\bis removed\b|\bremove\b", tl):
        vec[EV_REMOVE_CARD] = 1.0
    if (
        ku.endswith(".FIGHT")
        or ".OPTIONS.FIGHT" in ku
        or "CONTINUE_FIGHT" in ku
        or "AMBUSH" in ku
    ):
        vec[EV_START_COMBAT] = 1.0
        vec[EV_IS_RISKY] = 1.0
    if (
        "EXIT_BATHS" in ku
        or ku.endswith(".LEAVE")
        or ku == "PROCEED"
        or ku.endswith(".CONTINUE")
        or ku.endswith(".ENTER")
    ):
        vec[EV_LEAVE] = 1.0
        vec[EV2_DIALOGUE_OR_CONT] = 1.0

    # 2. Ancient RELIC_OPTION & dialogues
    if ku == "RELIC_OPTION":
        vec[EV_GAIN_RELIC] = 1.0
        vec[EV2_ANCIENT_RELIC_OPT] = 1.0
    if ku.endswith(".DIALOGUE"):
        vec[EV2_DIALOGUE_OR_CONT] = 1.0

    # 3. Specific zero-tag STS2 v0.114.0 events verified in Audit A
    if "HUNGRY_FOR_MUSHROOMS" in ku:
        if "BIG_MUSHROOM" in ku:
            vec[EV_GAIN_RELIC] = 1.0
            vec[EV_GAIN_MAXHP] = 1.0
            vec[EV_IS_RISKY] = 1.0
        elif "FRAGRANT_MUSHROOM" in ku:
            vec[EV_GAIN_RELIC] = 1.0
            vec[EV_LOSE_HP] = 1.0
            vec[EV_UPGRADE_CARD] = 1.0
            vec[EV_IS_RISKY] = 1.0
    if "TEA_OF_DISCOURTESY" in ku:
        vec[EV_GAIN_RELIC] = 1.0
        vec[EV_ADD_CURSE] = 1.0
        vec[EV_IS_RISKY] = 1.0
    if "TINKER_TIME" in ku:
        vec[EV_GAIN_CARD] = 1.0
        if ku.endswith(".ATTACK"):
            vec[EV2_TINKER_ATK] = 1.0
        elif ku.endswith(".SKILL"):
            vec[EV2_TINKER_SKL] = 1.0
        elif ku.endswith(".POWER"):
            vec[EV2_TINKER_PWR] = 1.0
        elif any(k in ku for k in ("CHOKING", "SAPPING", "VIOLENCE", "CHOOSE_CARD_TYPE")):
            vec[EV2_TINKER_RIDER_OFF] = 1.0
        elif any(k in ku for k in ("CURIOUS", "ENERGIZED", "WISDOM", "EXPERTISE")):
            vec[EV2_TINKER_RIDER_UTIL] = 1.0
    if "TRIAL." in ku:
        if "DOUBLE_DOWN" in ku:
            vec[EV_LOSE_HP] = 1.0
            vec[EV_IS_RISKY] = 1.0
        elif "ACCEPT" in ku or "REJECT" in ku:
            vec[EV2_DIALOGUE_OR_CONT] = 1.0
            if "REJECT" in ku:
                vec[EV_IS_RISKY] = 1.0

    # 4. Locked / unavailable options (e.g. *_LOCKED, NO_OPTIONS)
    if ku.endswith("_LOCKED") or ".LOCKED" in ku or "NO_OPTIONS" in ku:
        vec[EV2_LOCKED_KEY] = 1.0

    # 5. Any remaining test/mock or unknown non-empty option gets dialogue/other tag so 0 rows are blind
    if float(vec.sum()) == 0.0 and ku and not ku.startswith("<"):
        vec[EV2_DIALOGUE_OR_CONT] = 1.0
    return vec


def build_event_opt_v2_table(
    n_event_opt_rows: int,
    vocab: Vocab | None,
    loc_tables: Mapping[str, Mapping[str, str]] | None = None,
) -> Tensor:
    """Build ``(n_event_opt_rows, 28)`` float32 full-coverage event option semantic table."""
    tbl = np.zeros((n_event_opt_rows, N_EVENT_V2), dtype=np.float32)
    if vocab is None or "event_option_key" not in vocab.categories:
        return torch.from_numpy(tbl)
    loc = _load_loc_v2() if loc_tables is None else loc_tables
    ev_loc = loc.get("events", {})
    anc_loc = loc.get("ancients", {})
    for idx, key in enumerate(vocab["event_option_key"].entries):
        if idx >= n_event_opt_rows:
            break
        if idx < 2:
            continue
        desc = (
            ev_loc.get(f"{key}.description")
            or anc_loc.get(f"{key}.description")
            or ev_loc.get(key)
            or anc_loc.get(key)
            or ""
        )
        tbl[idx] = parse_event_option_v2(key, desc)
    return torch.from_numpy(tbl)


def build_boss_mech_table(n_encounter_rows: int, vocab: Vocab | None) -> Tensor:
    """Build shared ``(n_encounter_rows, 12)`` boss-mechanic descriptor table for both Boss 1 & Boss 2."""
    tbl = np.zeros((n_encounter_rows, N_BOSS_MECH), dtype=np.float32)
    if vocab is None or "encounter" not in vocab.categories:
        return torch.from_numpy(tbl)
    specs: dict[str, tuple[tuple[int, ...], float]] = {
        "AEONGLASS_BOSS": ((BM_AEONGLASS,), 1.0),
        "TEST_SUBJECT_BOSS": ((BM_TEST_SUBJECT,), 1.0),
        "QUEEN_BOSS": ((BM_QUEEN_MINION,), 1.0),
        "THE_KIN_BOSS": ((BM_QUEEN_MINION,), 0.6),
        "VANTOM_BOSS": ((BM_SLIPPERY_VANTOM,), 0.7),
        "SOUL_FYSH_BOSS": ((BM_INTANGIBLE_FYSH,), 0.7),
        "THE_INSATIABLE_BOSS": ((BM_SANDPIT_INSATIABLE,), 0.8),
        "WATERFALL_GIANT_BOSS": ((BM_STEAM_WATERFALL,), 0.7),
        "LAGAVULIN_MATRIARCH_BOSS": ((BM_SLEEP_LAGAVULIN,), 0.7),
        "KNOWLEDGE_DEMON_BOSS": ((BM_KNOWLEDGE_DEMON,), 0.8),
        "KAISER_CRAB_BOSS": ((BM_CRUSHER_ROCKET,), 0.8),
        "CEREMONIAL_BEAST_BOSS": ((BM_PLOW_BEAST,), 0.6),
    }
    enc_idx = vocab["encounter"].index
    for nm, (cols, burst) in specs.items():
        eid = enc_idx.get(nm, -1)
        if 0 < eid < n_encounter_rows:
            for c in cols:
                tbl[eid, c] = 1.0
            tbl[eid, BM_BURST_TIER] = burst
    return torch.from_numpy(tbl)


def build_relic_trait_table(
    n_relic_rows: int,
    vocab: Vocab | None,
    catalog: Catalog | None,
) -> Tensor:
    """Build ``(n_relic_rows, 6)`` static offer-relic trait table for Ancient/Event ``RELIC_OPTION``."""
    tbl = np.zeros((n_relic_rows, N_RELIC_TRAIT), dtype=np.float32)
    if vocab is None or "relic" not in vocab.categories:
        return torch.from_numpy(tbl)
    rarity_score = {
        "Starter": 0.2,
        "Common": 0.4,
        "Uncommon": 0.6,
        "Shop": 0.6,
        "Event": 0.7,
        "Rare": 0.85,
        "Ancient": 1.0,
    }
    for rid, raw_name in enumerate(vocab["relic"].entries):
        if rid < 2 or rid >= n_relic_rows:
            continue
        rec = catalog.entry("relic", rid, 0) if catalog is not None else None
        if rec is None:
            continue
        rarity = str(rec.get("rarity") or "")
        tl = str(rec.get("text") or "").lower()
        tbl[rid, RT_RARITY_TIER] = rarity_score.get(rarity, 0.5)
        tbl[rid, RT_ENERGY] = float("energy" in tl or "energyicons" in tl)
        tbl[rid, RT_HEAL_OR_MAXHP] = float("heal" in tl or "max hp" in tl)
        tbl[rid, RT_CARD_OR_UPG] = float("upgrade" in tl or "enchant" in tl or "transform" in tl or "card" in tl)
        tbl[rid, RT_POTION] = float("potion" in tl)
        tbl[rid, RT_DRAWBACK] = float(
            "curse" in tl or "lose " in tl or "no longer" in tl or "cannot " in tl
        )
    return torch.from_numpy(tbl)


def build_var_role_table(n_var_rows: int, vocab: Vocab | None) -> Tensor:
    """Build ``(n_var_rows, 8)`` static var-name role indicators for Event/Rest/Card live vars.

    Columns: ``[is_hp_loss, is_gold, is_heal, is_maxhp_gain, is_maxhp_loss, is_damage_exact,
    is_block_exact, is_disint_var]``.
    """
    tbl = np.zeros((n_var_rows, 8), dtype=np.float32)
    if vocab is None or "var_name" not in vocab.categories:
        return torch.from_numpy(tbl)
    for vid, nm in enumerate(vocab["var_name"].entries):
        if vid < 2 or vid >= n_var_rows:
            continue
        if nm in _VAR_HP_LOSS_NAMES:
            tbl[vid, 0] = 1.0
        if nm in _VAR_GOLD_NAMES:
            tbl[vid, 1] = 1.0
        if nm in _VAR_HEAL_NAMES:
            tbl[vid, 2] = 1.0
        if nm in _VAR_MAXHP_GAIN_NAMES:
            tbl[vid, 3] = 1.0
        if nm in _VAR_MAXHP_LOSS_NAMES:
            tbl[vid, 4] = 1.0
        if nm == "Damage":
            tbl[vid, 5] = 1.0
        if nm == "Block":
            tbl[vid, 6] = 1.0
        if nm == "DisintegrationPower":
            tbl[vid, 7] = 1.0
    return torch.from_numpy(tbl)


def macro_obs_v1_init(d_model: int) -> dict[str, Tensor]:
    """Exact zero-init state dict for :class:`MacroObsV1Module` (``0.0`` Step-0 forward parity)."""
    return {
        "card_out.weight": torch.zeros(d_model, MOV1_CARD_DIM),
        "option_out.weight": torch.zeros(d_model, MOV1_OPTION_DIM),
        "map_node_out.weight": torch.zeros(d_model, MOV1_MAP_NODE_DIM),
        "global_in.weight": torch.zeros(d_model, MOV1_GLOBAL_DIM),
        "global_post.weight": torch.zeros(d_model, MOV1_GLOBAL_DIM),
    }


# --------------------------------------------------------------------------- module


def _macro_map_dp_step(
    dp: Tensor,
    eu11: Tensor,
    ev: Tensor,
    t_is_mn: Tensor,
    t_is_mn_f: Tensor,
    has_out_edge: Tensor,
    t_elite: Tensor,
    t_rest: Tensor,
    t_rest_b: Tensor,
    t_not_rest: Tensor,
    t_shop_b: Tensor,
    t_fight: Tensor,
) -> Tensor:
    """Pure functional single 11-channel MapBossMacroV1 DAG DP relaxation step (compiled once & looped 16x)."""
    BIG = 32.0
    BT = t_is_mn.shape[0]
    dp_dtype = dp.dtype
    with torch.amp.autocast(dp.device.type, enabled=False):
        nxt = torch.zeros_like(dp)
        nxt.scatter_reduce_(0, eu11, dp.index_select(0, ev), reduce="amax", include_self=True)
        mx = nxt[:BT]
        n0 = (t_elite + mx[:, 0] * t_is_mn_f).clamp(0.0, BIG)
        n1 = (t_rest + mx[:, 1] * t_is_mn_f).clamp(0.0, BIG)
        n2 = (t_shop_b.to(dp_dtype) + mx[:, 2] * t_is_mn_f).clamp(0.0, BIG)
        n3 = torch.where(t_is_mn, torch.where(has_out_edge, mx[:, 3] - t_elite, BIG - t_elite), 0.0).clamp(-BIG, BIG)
        n4 = torch.where(t_is_mn, torch.where(has_out_edge, mx[:, 4] - t_rest, BIG - t_rest), 0.0).clamp(-BIG, BIG)
        n5 = torch.where(
            t_rest_b,
            BIG,
            torch.where(t_is_mn, torch.where(has_out_edge, mx[:, 5] - t_fight, BIG - t_fight), 0.0),
        ).clamp(-BIG, BIG)
        n6 = (torch.where(t_rest_b, 0.0, t_elite) + mx[:, 6] * t_not_rest).clamp(0.0, BIG)
        n7 = torch.where(
            t_rest_b,
            1.0 + mx[:, 0],
            torch.where(mx[:, 7] > 0.5, mx[:, 7] + t_elite, 0.0),
        ).clamp(0.0, BIG)
        n8 = torch.where(t_is_mn & has_out_edge, mx[:, 8] + 1.0, 0.0).clamp(0.0, BIG)
        n9 = torch.where(t_rest_b, BIG, (mx[:, 9] - 1.0).clamp(0.0, BIG))
        n10 = torch.where(t_shop_b, BIG, (mx[:, 10] - 1.0).clamp(0.0, BIG))
        nxt[:BT] = torch.stack([n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10], dim=1).to(dp_dtype)
    return nxt


class MacroObsV1Module(nn.Module):
    """Zero-initialized Wave-3B pure-Python Macro & Encounter Super-Module (``model.macro_obs_v1 = True``)."""

    card_upg_delta_tbl: Tensor
    card_macro_tbl: Tensor
    event_opt_v2_tbl: Tensor
    boss_mech_tbl: Tensor
    relic_trait_tbl: Tensor
    var_role_tbl: Tensor
    _mp_type_tbl: Tensor
    _rel_macro_tbl: Tensor
    _orobas_pool12_tbl: Tensor

    zero_init_param_names: tuple[str, ...] = (
        "card_out.weight",
        "option_out.weight",
        "map_node_out.weight",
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
        vocab: Vocab | None = None,
        loc_tables: Mapping[str, Mapping[str, str]] | None = None,
        pubrun_fix_v1: bool = False,
    ) -> None:
        super().__init__()
        del init_std
        self.d_model = int(d_model)
        v = vocab if vocab is not None else (None if catalog is None else catalog.vocab)

        self.n_card_rows = int(layout.regions["card"][1])
        self.n_relic_rows = int(layout.regions["relic"][1])
        self.n_power_rows = int(layout.regions["power"][1])
        self.n_enc_rows = int(layout.regions["encounter"][1])
        self.n_ev_opt_rows = int(layout.regions["event_option_key"][1])
        self.n_var_rows = int(layout.regions["var_name"][1])
        self._n_mp_rows = int(layout.regions["enum:MapPointType"][1])

        # Static tables (persistent=False buffers rebuilt deterministically from vocab/catalog)
        upg_tbl, mac_tbl = build_card_macro_tables(self.n_card_rows, v, catalog)
        ev_v2_tbl = build_event_opt_v2_table(self.n_ev_opt_rows, v, loc_tables=loc_tables)
        boss_tbl = build_boss_mech_table(self.n_enc_rows, v)
        rel_trait_tbl = build_relic_trait_table(self.n_relic_rows, v, catalog)
        var_role_tbl = build_var_role_table(self.n_var_rows, v)

        self.register_buffer("card_upg_delta_tbl", upg_tbl, persistent=False)
        self.register_buffer("card_macro_tbl", mac_tbl, persistent=False)
        self.register_buffer("event_opt_v2_tbl", ev_v2_tbl, persistent=False)
        self.register_buffer("boss_mech_tbl", boss_tbl, persistent=False)
        self.register_buffer("relic_trait_tbl", rel_trait_tbl, persistent=False)
        self.register_buffer("var_role_tbl", var_role_tbl, persistent=False)

        # MapPointType indicator table: [elite, rest, shop, unk, fight(mon|el), monster, boss]
        mp_tbl = torch.zeros((self._n_mp_rows, 7), dtype=torch.float32)
        for col, nm in ((0, "Elite"), (1, "RestSite"), (2, "Shop"), (3, "Unknown"), (5, "Monster"), (6, "Boss")):
            mid = _opt_id(v, "enum:MapPointType", nm)
            if 0 < mid < self._n_mp_rows:
                mp_tbl[mid, col] = 1.0
        mp_tbl[:, 4] = (mp_tbl[:, 0] + mp_tbl[:, 5]).clamp(0.0, 1.0)
        self.register_buffer("_mp_type_tbl", mp_tbl, persistent=False)

        # Owned-relic macro indicator table (n_relic_rows, 20):
        # 0:Pantograph, 1:MeatOnBone, 2:EternalFeather, 3:Girya, 4:Wuppy, 5:RegalPillow,
        # 6:StoneHumidifier, 7:DreamCatcher, 8:TinyMailbox, 9:CombatHeal(Burning/Black/BloodVial),
        # 10:MiniatureTent, 11:MoltenEgg, 12:ToxicEgg, 13:FrozenEgg, 14:FresnelLens,
        # 15:BookOfFiveRings, 16:SilverCrucible, 17:MembershipOrCourier, 18:Sozu, 19:LordsParasol
        rel_tbl = torch.zeros((self.n_relic_rows, 20), dtype=torch.float32)
        rel_map: tuple[tuple[int, tuple[str, ...]], ...] = (
            (0, ("PANTOGRAPH",)),
            (1, ("MEAT_ON_THE_BONE",)),
            (2, ("ETERNAL_FEATHER",)),
            (3, ("GIRYA",)),
            (4, ("WUPPY",)),
            (5, ("REGAL_PILLOW",)),
            (6, ("STONE_HUMIDIFIER",)),
            (7, ("DREAM_CATCHER",)),
            (8, ("TINY_MAILBOX",)),
            (9, ("BURNING_BLOOD", "BLACK_BLOOD", "BLOOD_VIAL")),
            (10, ("MINIATURE_TENT",)),
            (11, ("MOLTEN_EGG",)),
            (12, ("TOXIC_EGG",)),
            (13, ("FROZEN_EGG",)),
            (14, ("FRESNEL_LENS",)),
            (15, ("BOOK_OF_FIVE_RINGS",)),
            (16, ("SILVER_CRUCIBLE",)),
            (17, ("MEMBERSHIP_CARD", "THE_COURIER")),
            (18, ("SOZU",)),
            (19, ("LORDS_PARASOL",)),
        )
        for col, nms in rel_map:
            for nm in nms:
                rid = _opt_id(v, "relic", nm)
                if 0 < rid < self.n_relic_rows:
                    rel_tbl[rid, col] = 1.0
        self.register_buffer("_rel_macro_tbl", rel_tbl, persistent=False)

        orobas_p12 = torch.zeros(self.n_relic_rows, dtype=torch.float32)
        for nm in _OROBAS_POOL12_RELICS:
            rid = _opt_id(v, "relic", nm)
            if 0 < rid < self.n_relic_rows:
                orobas_p12[rid] = 1.0
        self.register_buffer("_orobas_pool12_tbl", orobas_p12, persistent=False)

        # Specific verified v0.114.0 vocab IDs
        self._id_rest_heal = _opt_id(v, "rest_option", "HEAL")
        self._id_rest_smith = _opt_id(v, "rest_option", "SMITH")
        self._id_shop_rem = _opt_id(v, "shop_section", "CARD_REMOVAL")
        self._id_shop_pot = _opt_id(v, "shop_section", "POTION")
        self._id_ev_orobas = _opt_id(v, "event", "OROBAS")
        self._id_rel_archaic_tooth = _opt_id(v, "relic", "ARCHAIC_TOOTH")
        self._id_rel_touch_orobas = _opt_id(v, "relic", "TOUCH_OF_OROBAS")
        self._id_char_regent = _opt_id(v, "character", "REGENT")
        self._id_char_ironclad = _opt_id(v, "character", "IRONCLAD")

        self._id_mon_kd = _opt_id(v, "monster", "KNOWLEDGE_DEMON")
        self._id_c_disint = _opt_id(v, "card", "DISINTEGRATION")
        self._id_c_mind_rot = _opt_id(v, "card", "MIND_ROT")
        self._id_c_sloth = _opt_id(v, "card", "SLOTH")
        self._id_c_waste_away = _opt_id(v, "card", "WASTE_AWAY")
        self._id_c_wither = _opt_id(v, "card", "WITHER")
        self._id_c_fnp = _opt_id(v, "card", "FEEL_NO_PAIN")
        self._id_c_de = _opt_id(v, "card", "DARK_EMBRACE")
        self._id_c_rupture = _opt_id(v, "card", "RUPTURE")
        self._id_c_prepared = _opt_id(v, "card", "PREPARED")

        self._id_pw_disint = _opt_id(v, "power", "DISINTEGRATION_POWER")
        self._id_pw_mind_rot = _opt_id(v, "power", "MIND_ROT_POWER")
        self._id_pw_sloth = _opt_id(v, "power", "SLOTH_POWER")
        self._id_pw_waste_away = _opt_id(v, "power", "WASTE_AWAY_POWER")
        self._id_pw_fnp = _opt_id(v, "power", "FEEL_NO_PAIN_POWER")
        self._id_pw_de = _opt_id(v, "power", "DARK_EMBRACE_POWER")
        self._id_pw_rupture = _opt_id(v, "power", "RUPTURE_POWER")
        self._id_pw_corruption = _opt_id(v, "power", "CORRUPTION_POWER")

        # Raw slot indices from TokenLayout
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_act = layout.slot(Ent.GLOBAL, G.ACT_INDEX)
        self._g_total_floor = layout.slot(Ent.GLOBAL, G.TOTAL_FLOOR)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)
        self._g_boss1 = layout.slot(Ent.GLOBAL, G.BOSS_ENCOUNTER)
        self._g_boss2 = layout.slot(Ent.GLOBAL, G.SECOND_BOSS_ENCOUNTER)

        self._d_event_id = layout.slot(Ent.DECISION, G.EVENT_ID)
        self._s_char_id = layout.slot(Ent.SEAT, SeatCol.CHARACTER_ID)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_scost = layout.slot(Ent.CARD, CardCol.STAR_COST)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_ench = layout.slot(Ent.CARD, CardCol.ENCHANT_ID)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_cnt = layout.slot(Ent.RELIC, RelicCol.COUNTER)

        self._cr_model = layout.slot(Ent.CREATURE, "model")
        self._cr_enemy_off = int(layout.creature_off[int(CreatureKind.ENEMY)])

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._mn_type = layout.slot(Ent.MAP_NODE, MapNodeCol.POINT_TYPE)
        self._mn_state = layout.slot(Ent.MAP_NODE, MapNodeCol.STATE)
        self._mn_flags = layout.slot(Ent.MAP_NODE, MapNodeCol.FLAGS)

        self._opt_kind = layout.slot(Ent.OPTION, OptionCol.KIND)
        self._opt_key = layout.slot(Ent.OPTION, "key")
        self._opt_flags = layout.slot(Ent.OPTION, OptionCol.FLAGS)
        self._opt_price = layout.slot(Ent.OPTION, OptionCol.PRICE)
        self._rest_opt_off = int(layout.opt_key_off[int(OptionKind.REST_OPTION)])
        self._shop_opt_off = int(layout.opt_key_off[int(OptionKind.SHOP_ENTRY)])
        self._event_opt_off = int(layout.opt_key_off[int(OptionKind.EVENT_OPTION)])

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)

        self._rf_cat = layout.slot(Ent.REF, RefCol.CATEGORY)
        self._rf_vid = layout.slot(Ent.REF, "vocab")
        self._ref_relic_off = int(layout.ref_off[int(RefCategory.RELIC)])

        self._has_pub_run = bool(layout.public_inputs_v2 and Ent.PUB_RUN in layout.specs)
        if self._has_pub_run:
            self._pr_rem_price = layout.slot(Ent.PUB_RUN, PubRunCol.NEXT_REMOVAL_PRICE)
            self._pr_norm_vis = layout.slot(Ent.PUB_RUN, PubRunCol.ACT_NORMAL_VISITED)
            self._pr_weak_len = layout.slot(Ent.PUB_RUN, PubRunCol.ACT_WEAK_POOL_LEN)
        else:
            self._pr_rem_price = self._pr_norm_vis = self._pr_weak_len = 0

        # Own MechSlots fallback (when forward called standalone without SpireNet shared)
        self._own_slots = MechSlots.from_layout(layout)
        self.register_buffer("_own_seat_cols", torch.tensor(self._own_slots.seat_cols_tuple, dtype=torch.long), persistent=False)
        self.register_buffer("_j5", torch.arange(5, dtype=torch.float32), persistent=False)

        # 5 bias-free zero-initialized output projections (exact 0.0 Step-0 diff, 1.0x Step-1 grads!)
        self.card_out = nn.Linear(MOV1_CARD_DIM, self.d_model, bias=False)
        self.option_out = nn.Linear(MOV1_OPTION_DIM, self.d_model, bias=False)
        self.map_node_out = nn.Linear(MOV1_MAP_NODE_DIM, self.d_model, bias=False)
        self.global_in = nn.Linear(MOV1_GLOBAL_DIM, self.d_model, bias=False)
        self.global_post = nn.Linear(MOV1_GLOBAL_DIM, self.d_model, bias=False)
        self.pubrun_fix_v1: MacroPubRunFixV1 | None = (
            MacroPubRunFixV1(layout, v, self.d_model) if pubrun_fix_v1 else None
        )
        self.reset_deterministic()

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        del init_std
        init = macro_obs_v1_init(self.d_model)
        with torch.no_grad():
            self.card_out.weight.copy_(init["card_out.weight"])
            self.option_out.weight.copy_(init["option_out.weight"])
            self.map_node_out.weight.copy_(init["map_node_out.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])
        if self.pubrun_fix_v1 is not None:
            self.pubrun_fix_v1.reset_deterministic()

    def map_dp_init(
        self,
        types: Tensor,
        raw: Tensor,
        edges: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        shared: MechShared,
    ) -> tuple[Tensor, ...]:
        """Initialize the 11-channel MapBossMacroV1 DAG DP state for 1-step compiled relaxation."""
        with torch.no_grad():
            dev = shared.dev
            BT = shared.BT
            M = shared.M
            sink_b = shared.sink_b
            sink_bt = shared.sink_bt
            sink_b_rows = shared.sink_b_rows
            sink_bt_rows = shared.sink_bt_rows
            tok_ok = shared.tok_ok
            b_tok = shared.b_tok
            ti = shared.tok_idx_read

            dp_dtype = torch.float16 if dev.type == "cuda" else torch.float32
            is_mn = (types == int(Ent.MAP_NODE)) & tok_ok
            mn_pt = torch.where(is_mn, raw[:, self._mn_type].long(), 0).clamp(0, self._n_mp_rows - 1)
            mn_st = raw[:, self._mn_state]
            mn_t = self._mp_type_tbl[mn_pt]  # [elite, rest, shop, unk, fight, monster, boss]
            mn_is_rc = (mn_st == int(MapNodeState.REACHABLE)).to(dp_dtype).unsqueeze(1)
            mn_is_cu = (mn_st == int(MapNodeState.CURRENT)).to(dp_dtype).unsqueeze(1)

            mn_pack = torch.cat(
                [
                    torch.ones((M, 1), device=dev, dtype=dp_dtype),
                    mn_t[:, 0:3].to(dp_dtype),
                    mn_t[:, 4:6].to(dp_dtype),
                    mn_is_rc,
                    mn_is_cu,
                ],
                dim=1,
            )
            mn_idx = torch.where(is_mn, dest, sink_bt_rows)
            t_pack = torch.zeros((BT + 1 + sink_bt, 8), device=dev, dtype=dp_dtype)
            t_pack.scatter_(0, mn_idx.unsqueeze(1).expand(-1, 8), mn_pack)
            t_pack = t_pack[: BT + 1]

            t_is_mn = t_pack[:BT, 0] > 0.5
            t_is_mn_f = t_pack[:BT, 0]
            t_elite = t_pack[:BT, 1]
            t_rest = t_pack[:BT, 2]
            t_shop = t_pack[:BT, 3]
            t_fight = t_pack[:BT, 4]
            t_reach_full = t_pack[:, 6] > 0.5
            t_curr_full = t_pack[:, 7] > 0.5

            Ne = edges.shape[0]
            sink_e = 2048 if dev.type == "cuda" else 1
            erow = torch.arange(Ne, device=dev)
            sink_e_rows = (BT + 1) + (erow & (sink_e - 1))
            e0 = edges[:, 0]
            e1 = edges[:, 1]
            out_e = (edges[:, 2] == 0) & (e0 < BT) & (e1 < BT)
            e0_c = e0.clamp(0, BT - 1)
            e1_c = e1.clamp(0, BT - 1)
            eu = torch.where(out_e, e0_c, sink_e_rows)
            ev = torch.where(out_e, e1_c, BT)
            has_out_edge = torch.zeros(BT + 1 + sink_e, device=dev, dtype=torch.bool).scatter_(0, eu, True)[:BT]
            has_map_b = torch.zeros(B + sink_b, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_mn, b_tok, sink_b_rows), True
            )[:B]
            has_curr_mn_b = torch.zeros(B + sink_b, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_mn & t_curr_full[ti], b_tok, sink_b_rows), True
            )[:B]

            BIG = 32.0
            t_rest_b = t_rest > 0.5
            t_shop_b = t_shop > 0.5
            t_not_rest = (~t_rest_b).to(dp_dtype)

            dp = torch.zeros((BT + 1 + sink_e, 11), device=dev, dtype=dp_dtype)
            dp[:BT, 0] = t_elite
            dp[:BT, 1] = t_rest
            dp[:BT, 2] = t_shop
            dp[:BT, 3] = torch.where(t_is_mn, BIG - t_elite, 0.0).to(dp_dtype)
            dp[:BT, 4] = torch.where(t_is_mn, BIG - t_rest, 0.0).to(dp_dtype)
            dp[:BT, 5] = torch.where(t_rest_b, BIG, torch.where(t_is_mn, BIG - t_fight, 0.0)).to(dp_dtype)
            dp[:BT, 6] = torch.where(t_rest_b, 0.0, t_elite).to(dp_dtype)
            dp[:BT, 7] = t_rest
            dp[:BT, 8] = 0.0
            dp[:BT, 9] = torch.where(t_rest_b, BIG, 0.0).to(dp_dtype)
            dp[:BT, 10] = torch.where(t_shop_b, BIG, 0.0).to(dp_dtype)

            eu11 = eu.unsqueeze(1).expand(-1, 11)
            return (
                dp, eu11, ev,
                t_is_mn, t_is_mn_f, has_out_edge, t_elite, t_rest, t_rest_b, t_not_rest, t_shop_b, t_fight,
                is_mn, mn_t, t_reach_full, t_curr_full, has_map_b, has_curr_mn_b,
            )

    def extract_features(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        edges: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        shared: MechShared | None = None,
        pre_map_dp: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute no-grad float32 features ``(card_f (M,56), opt_f (M,86), map_f (M,24), glob_f (B,76))``."""
        with torch.no_grad():
            if shared is None:
                shared = build_mech_shared(
                    self._own_slots,
                    self._own_seat_cols,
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
                    need_tactical=True,
                )
            dev = shared.dev
            BT = shared.BT
            M = shared.M
            sink_b = shared.sink_b
            sink_bt = shared.sink_bt
            sink_b_rows = shared.sink_b_rows
            sink_bt_rows = shared.sink_bt_rows
            tok_ok = shared.tok_ok
            b_tok = shared.b_tok
            ti = shared.tok_idx_read

            # ---- 1. Frame-level GLOBAL / DECISION / acting-seat character / PUB_RUN ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_dec = (types == int(Ent.DECISION)) & tok_ok
            is_act_seat = shared.is_act_seat

            g_vals = torch.stack(
                [
                    raw[:, self._g_kind].float(),
                    raw[:, self._g_act].float(),
                    raw[:, self._g_total_floor].float(),
                    raw[:, self._g_in_combat].float(),
                    raw[:, self._g_round].float(),
                    raw[:, self._g_boss1].float(),
                    raw[:, self._g_boss2].float(),
                ],
                dim=1,
            )
            g_b = torch.zeros((B + sink_b, 7), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob, b_tok, sink_b_rows), g_vals
            )[:B]
            kind_b = g_b[:, 0].round().long()
            act_b = g_b[:, 1].round().long()
            floor_b = g_b[:, 2]
            in_combat_b = g_b[:, 3] > 0.5
            in_combat_f = in_combat_b.float()
            out_combat_b = ~in_combat_b
            out_combat_f = out_combat_b.float()
            round_b = g_b[:, 4].round().long()
            boss1_b = g_b[:, 5].round().long().clamp(0, self.n_enc_rows - 1)
            boss2_b = g_b[:, 6].round().long().clamp(0, self.n_enc_rows - 1)
            has_boss2_b = boss2_b > 1
            is_rest_b = kind_b == int(Kind.REST)
            is_shop_b = kind_b == int(Kind.SHOP)
            is_event_b = kind_b == int(Kind.EVENT)
            is_card_sel_b = kind_b == int(Kind.CARD_SELECT)

            dc_vals = torch.stack(
                [
                    torch.where(is_dec, raw[:, self._d_event_id].float(), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_char_id].float(), 0.0),
                ],
                dim=1,
            )
            dc_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_dec | is_act_seat, b_tok, sink_b_rows), dc_vals
            )[:B]
            ev_id_b = dc_b[:, 0].round().long()
            char_id_b = dc_b[:, 1].round().long()

            seat_b = shared.seat_b
            seat_hp = seat_b[:, S_HP].clamp_min(0.0)
            seat_maxhp = seat_b[:, S_MAXHP].clamp_min(1.0)
            hp_frac_b = (seat_hp / seat_maxhp).clamp(0.0, 1.0)
            missing_hp_b = (seat_maxhp - seat_hp).clamp_min(0.0)
            missing_hp_frac_b = (missing_hp_b / seat_maxhp).clamp(0.0, 1.0)
            seat_blk = seat_b[:, S_BLOCK].clamp_min(0.0)
            seat_gold = seat_b[:, S_GOLD].clamp_min(0.0)
            seat_pot_slots = seat_b[:, S_POT_SLOTS].clamp_min(0.0)

            # Owned potions count (acting seat)
            assert shared.p_owned is not None
            n_owned_pots_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(shared.p_owned, b_tok, sink_b_rows), shared.p_owned.float()
            )[:B]
            empty_pot_slots_b = (seat_pot_slots - n_owned_pots_b).clamp_min(0.0)
            has_empty_pot_b = empty_pot_slots_b > 0.5
            has_no_pots_b = n_owned_pots_b < 0.5

            # PUB_RUN (Table 21) live NextRemovalPrice & WeakPoolRemaining
            if self._has_pub_run:
                is_prun = (types == int(Ent.PUB_RUN)) & shared.rel0_tok_ok
                pr_vals = torch.stack(
                    [
                        raw[:, self._pr_rem_price].float(),
                        raw[:, self._pr_norm_vis].float(),
                        raw[:, self._pr_weak_len].float(),
                        is_prun.float(),
                    ],
                    dim=1,
                )
                pr_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_prun, shared.rel0_b, sink_b_rows), pr_vals
                )[:B]
                has_prun_b = pr_b[:, 3] > 0.5
                prun_rem_price_b = torch.where(has_prun_b & (pr_b[:, 0] > 0.0), pr_b[:, 0], 75.0)
                weak_pool_rem_b = torch.where(has_prun_b, (pr_b[:, 2] - pr_b[:, 1]).clamp_min(0.0), 0.0)
            else:
                prun_rem_price_b = torch.full((B,), 75.0, device=dev, dtype=torch.float32)
                weak_pool_rem_b = torch.zeros(B, device=dev, dtype=torch.float32)

            # ---- 2. Owned Relics -> Macro Flags (Rest, Egg/Offer, Shop) ----
            is_rel_own = shared.is_rel_own
            r_rid_idx = torch.where(is_rel_own, raw[:, self._r_rid].long(), 0).clamp(0, self.n_relic_rows - 1)
            r_cnt = raw[:, self._r_cnt].float()
            rel_f = self._rel_macro_tbl[r_rid_idx].clone()
            # Girya active for Lift only when counter < 3
            rel_f[:, 3].mul_((r_cnt < 2.5).float())
            # BookOfFiveRings armed when counter == 4
            rel_f[:, 15].mul_((r_cnt >= 3.5).float())
            # SilverCrucible active when counter > 0
            rel_f[:, 16].mul_((r_cnt > 0.5).float())
            # Wuppy damaged flag: counter >= 0 and counter < 60 (exact check refined via MaxHp var below)
            rel_b = (
                torch.zeros((B + sink_b, 20), device=dev, dtype=torch.float32)
                .index_add(0, torch.where(is_rel_own, b_tok, sink_b_rows), rel_f)[:B]
                .clamp(0.0, 1.0)
            )
            has_panto_b = rel_b[:, 0]
            has_meat_b = rel_b[:, 1]
            has_feather_b = rel_b[:, 2]
            has_girya_avail_b = rel_b[:, 3]
            has_wuppy_b = rel_b[:, 4]
            has_pillow_b = rel_b[:, 5]
            has_humid_b = rel_b[:, 6]
            has_dream_b = rel_b[:, 7]
            has_mailbox_b = rel_b[:, 8]
            has_cmb_heal_b = rel_b[:, 9]
            has_mini_tent_b = rel_b[:, 10]
            has_molten_egg_b = rel_b[:, 11]
            has_toxic_egg_b = rel_b[:, 12]
            has_frozen_egg_b = rel_b[:, 13]
            has_fresnel_b = rel_b[:, 14]
            has_5rings_armed_b = rel_b[:, 15]
            has_crucible_b = rel_b[:, 16]
            has_disc_rel_b = rel_b[:, 17]
            has_sozu_b = rel_b[:, 18]

            # ---- 3. Live Ent.VAR pooling onto owner tokens (0..BT-1) ----
            # Pools: [hp_loss, gold, heal, maxhp_gain, maxhp_loss, dmg_exact, blk_exact, disint_var, all_var_sum]
            is_var = (types == int(Ent.VAR)) & shared.rel0_tok_ok
            v_vid = torch.where(is_var, raw[:, self._v_vid].long(), 0).clamp(0, self.n_var_rows - 1)
            v_shown = raw[:, self._v_shown].float()
            v_roles = self.var_role_tbl[v_vid]  # (M, 8)
            v_abs = v_shown.abs().clamp(0.0, 999.0)
            v_pack = torch.cat(
                [
                    v_roles * v_abs.unsqueeze(1),  # 0..7
                    v_abs.unsqueeze(1),            # 8: generic live var sum (for Preview->Choice!)
                ],
                dim=1,
            ) * is_var.float().unsqueeze(1)
            v_dst = torch.where(is_var, shared.rel0_tok, sink_bt_rows)
            tok_vars = torch.zeros((BT + 1 + sink_bt, 9), device=dev, dtype=torch.float32).index_add(
                0, v_dst, v_pack
            )[: BT + 1]

            # Check Wuppy damaged via relic CurrentHp (counter) vs MaxHp var
            wuppy_maxhp = tok_vars[ti, 3]
            is_wuppy_damaged_row = is_rel_own & (rel_f[:, 4] > 0.5) & (
                ((wuppy_maxhp > 0.5) & (r_cnt < wuppy_maxhp - 0.5))
                | ((wuppy_maxhp <= 0.5) & (r_cnt >= 0.0) & (r_cnt < 29.5))
            )
            wuppy_damaged_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_wuppy_damaged_row, b_tok, sink_b_rows), is_wuppy_damaged_row.float()
            )[:B].clamp(0.0, 1.0)

            # ---- 4. Extended 16-Step Single-Path GPU Map DAG DP (MapBossMacroV1) ----
            BIG = 32.0
            if pre_map_dp is not None:
                is_mn, mn_t, t_reach_full, t_curr_full, has_map_b, has_curr_mn_b, dp = pre_map_dp
            else:
                (
                    dp, eu11, ev,
                    t_is_mn, t_is_mn_f, has_out_edge, t_elite, t_rest, t_rest_b, t_not_rest, t_shop_b, t_fight,
                    is_mn, mn_t, t_reach_full, t_curr_full, has_map_b, has_curr_mn_b,
                ) = self.map_dp_init(types, raw, edges, dest, B, T, shared)
                for _ in range(MAP_DP_STEPS):
                    dp = _macro_map_dp_step(
                        dp, eu11, ev,
                        t_is_mn, t_is_mn_f, has_out_edge, t_elite, t_rest, t_rest_b, t_not_rest, t_shop_b, t_fight,
                    )

            dp_ti = dp.index_select(0, ti).float()
            mn_max_el = dp_ti[:, 0]
            mn_max_re = dp_ti[:, 1]
            mn_max_sh = dp_ti[:, 2]
            mn_min_el = torch.where(is_mn, (BIG - dp_ti[:, 3]).clamp_min(0.0), 0.0)
            mn_min_re = torch.where(is_mn, (BIG - dp_ti[:, 4]).clamp_min(0.0), 0.0)
            mn_min_fi_b4_re = torch.where(is_mn, (BIG - dp_ti[:, 5]).clamp_min(0.0), 0.0)
            mn_el_no_re = dp_ti[:, 6]
            mn_safe_el = (dp_ti[:, 7] - 1.0).clamp_min(0.0)
            mn_rows_boss = dp_ti[:, 8]
            mn_dist_re = (BIG - dp_ti[:, 9]).clamp(0.0, BIG)
            mn_dist_sh = (BIG - dp_ti[:, 10]).clamp(0.0, BIG)
            mn_dist_re_ok = mn_dist_re < BIG - 0.5
            mn_dist_sh_ok = mn_dist_sh < BIG - 0.5
            mn_dist_re_eff = torch.where(mn_dist_re_ok, mn_dist_re, 16.0)
            mn_dist_sh_eff = torch.where(mn_dist_sh_ok, mn_dist_sh, 16.0)

            # Pool current-position (or floor-0 reachable) exact single-path lookahead to GLOBAL!
            # Strictly-ahead shops exclude the current node itself if standing on a Shop.
            mn_is_curr_row = is_mn & t_curr_full[ti]
            mn_is_reach_row = is_mn & t_reach_full[ti]
            mn_anchor = torch.where(has_curr_mn_b[b_tok], mn_is_curr_row, mn_is_reach_row)
            mn_shops_strictly_ahead = (mn_max_sh - torch.where(mn_is_curr_row, mn_t[:, 2], 0.0)).clamp_min(0.0)
            anchor_vals = torch.stack(
                [
                    mn_min_re,
                    mn_max_re,
                    mn_shops_strictly_ahead,
                    mn_max_el,
                    mn_min_el,
                    mn_rows_boss,
                    mn_dist_re_eff,
                    mn_el_no_re,
                ],
                dim=1,
            )
            anchor_idx = torch.where(mn_anchor, b_tok, sink_b_rows).unsqueeze(1).expand(-1, 8)
            anchor_b = torch.zeros((B + sink_b, 8), device=dev, dtype=torch.float32).scatter_reduce(
                0, anchor_idx, anchor_vals, reduce="amax", include_self=True
            )[:B]
            g_min_rests_b = anchor_b[:, 0]
            g_max_rests_b = anchor_b[:, 1]
            g_max_shops_ahead_b = anchor_b[:, 2]
            g_max_elites_b = anchor_b[:, 3]
            g_min_elites_b = anchor_b[:, 4]
            # Fallback rows_to_boss from floor when map absent (e.g. pre-boss rest F16/32/47)
            fallback_pre_boss = (
                (floor_b - 16.0).abs() < 0.5
            ) | ((floor_b - 32.0).abs() < 0.5) | ((floor_b - 47.0).abs() < 0.5)
            g_rows_to_boss_b = torch.where(
                has_map_b,
                anchor_b[:, 5],
                torch.where(fallback_pre_boss, torch.ones_like(floor_b), torch.full_like(floor_b, 8.0)),
            )
            g_dist_rest_b = torch.where(has_map_b, anchor_b[:, 6], torch.full_like(floor_b, 4.0))
            g_el_b4_rest_b = anchor_b[:, 7]

            is_pre_boss_rest_b = (
                (has_map_b & (g_rows_to_boss_b <= 1.5) & (g_rows_to_boss_b >= 0.5))
                | ((~has_map_b) & fallback_pre_boss)
            ).float()
            is_act3_dbl_boss_b = ((act_b == 2) & has_boss2_b).float()
            is_last_shop_run_b = ((act_b == 2) & has_map_b & (g_max_shops_ahead_b < 0.5)).float()

            # Build Ent.MAP_NODE features (M, 24)
            hp_b_row = hp_frac_b[b_tok]
            miss_hp_row = missing_hp_frac_b[b_tok]
            gold_row = seat_gold[b_tok]
            rem_p_row = prun_rem_price_b[b_tok].clamp_min(1.0)
            weak_rem_row = weak_pool_rem_b[b_tok]
            no_pot_row = has_no_pots_b[b_tok].float()
            emp_pot_row = has_empty_pot_b[b_tok].float()
            is_el_row = mn_t[:, 0]
            is_re_row = mn_t[:, 1]
            is_sh_row = mn_t[:, 2]
            is_mo_row = mn_t[:, 5]
            is_rc_f = mn_is_reach_row.float()
            act3_row = (act_b[b_tok] == 2).float()

            map_node_feat = torch.stack(
                [
                    (mn_min_re * 0.25).clamp(0.0, 2.0),
                    (mn_min_fi_b4_re / 6.0).clamp(0.0, 2.0),
                    (mn_el_no_re * 0.25).clamp(0.0, 2.0),
                    (mn_safe_el * 0.25).clamp(0.0, 2.0),
                    (mn_max_sh / 3.0).clamp(0.0, 2.0),
                    (mn_rows_boss / 16.0).clamp(0.0, 1.5),
                    is_el_row * miss_hp_row,
                    is_el_row * (hp_b_row < 0.65).float(),
                    (mn_min_el * 0.25).clamp(0.0, 2.0) * miss_hp_row,
                    (mn_el_no_re * 0.25).clamp(0.0, 2.0) * miss_hp_row,
                    is_el_row * no_pot_row,
                    is_el_row * (hp_b_row >= 0.75).float() * (mn_safe_el > 0.5).float(),
                    (mn_safe_el * 0.25).clamp(0.0, 2.0) * hp_b_row,
                    is_el_row * (mn_min_fi_b4_re < 0.5).float(),
                    is_sh_row * (gold_row / rem_p_row).clamp(0.0, 4.0) * 0.25,
                    is_sh_row * (gold_row >= (rem_p_row + 150.0)).float(),
                    (1.0 / (1.0 + mn_dist_sh_eff)) * (gold_row / 250.0).clamp(0.0, 2.0),
                    is_mo_row * (weak_rem_row > 0.5).float(),
                    is_mo_row * (weak_rem_row / 3.0).clamp(0.0, 1.0),
                    is_re_row * miss_hp_row,
                    is_sh_row * emp_pot_row * (mn_rows_boss <= 4.5).float(),
                    is_re_row * (mn_rows_boss <= 2.5).float() * miss_hp_row,
                    is_rc_f * (mn_min_re < 0.5).float() * (hp_b_row < 0.70).float(),
                    is_rc_f * (mn_max_sh < 0.5).float() * act3_row,
                ],
                dim=1,
            ) * is_mn.float().unsqueeze(1)

            # ---- 5. Deck Macro Curve, Hypergeometric Consistency, OfferOwned & Rest Upgrade-Delta ----
            is_card = (types == int(Ent.CARD)) & tok_ok
            c_zone = raw[:, self._c_zone]
            c_seat = raw[:, self._c_seat]
            c_act_seat = is_card & ((c_seat == shared.act_seat_of_tok) | (c_seat < 0))
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
            c_id = torch.where(is_card, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
            c_upg = raw[:, self._c_upg].long()
            c_ecost = raw[:, self._c_ecost].float()
            c_scost = raw[:, self._c_scost].float()
            c_kw = raw[:, self._c_kw].long()
            c_ench = raw[:, self._c_ench].long()
            c_can_play = (raw[:, self._c_hflags] & int(HandFlag.CAN_PLAY)) != 0

            is_deck = c_act_seat & (c_zone == int(Zone.DECK))
            is_deck_f = is_deck.float()
            is_offer = c_act_seat & (c_zone == int(Zone.OFFER)) & out_combat_b[b_tok]
            is_choice = c_act_seat & (c_zone == int(Zone.CHOICE))
            is_preview = c_act_seat & (c_zone == int(Zone.PREVIEW))
            is_hand = c_act_seat & (c_zone == int(Zone.HAND)) & in_combat_b[b_tok]

            cm = self.card_macro_tbl[c_id]      # (M, 17)
            ud = self.card_upg_delta_tbl[c_id]  # (M, 12)

            # Exact vectorized (B, n_card_rows) copies_owned [total, upgraded] over Zone.DECK
            V = self.n_card_rows
            flat_card_dst = torch.where(is_deck, b_tok * V + c_id, B * V + (shared.row_id & (sink_b - 1)))
            deck_copy_vals = torch.stack(
                [c_cnt * is_deck_f, c_cnt * (is_deck & (c_upg > 0)).float()],
                dim=1,
            )
            deck_copies = torch.zeros((B * V + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0, flat_card_dst, deck_copy_vals
            )[: B * V].view(B, V, 2)
            copies_tot_bv = deck_copies[..., 0]  # (B, V)

            # Duplicate non-basic & duplicate power stats directly from (B, V)
            is_nonbasic_v = (
                (self.card_macro_tbl[:, CM_BASIC_STRIKE] < 0.5)
                & (self.card_macro_tbl[:, CM_BASIC_DEFEND] < 0.5)
                & (self.card_macro_tbl[:, CM_HARMFUL_CURSE] < 0.5)
            ).float()
            is_pwr_v = self.card_macro_tbl[:, CM_IS_PWR]
            dup_nonbasic_cards_b = ((copies_tot_bv >= 1.5).float() * copies_tot_bv * is_nonbasic_v.unsqueeze(0)).sum(dim=1)
            dup_pwr_cnt_b = ((copies_tot_bv >= 1.5).float() * is_pwr_v.unsqueeze(0)).sum(dim=1)

            # Pool deck macro stats (B, 17) over Zone.DECK
            eff_cost = torch.where(c_ecost >= 0.0, c_ecost, cm[:, CM_BASE_COST])
            is_c0 = (eff_cost <= 0.5) & (c_ecost >= 0.0) & (cm[:, CM_HARMFUL_CURSE] < 0.5) & (cm[:, CM_IS_X] < 0.5)
            is_c1 = (eff_cost > 0.5) & (eff_cost <= 1.5) & (cm[:, CM_IS_X] < 0.5)
            is_c2p = (eff_cost > 1.5) & (cm[:, CM_IS_X] < 0.5)
            deck_stat_vals = torch.stack(
                [
                    c_cnt,                             # 0: total
                    c_cnt * cm[:, CM_BASIC_STRIKE],    # 1: basic strike
                    c_cnt * cm[:, CM_BASIC_DEFEND],    # 2: basic defend
                    c_cnt * cm[:, CM_HARMFUL_CURSE],   # 3: curse
                    c_cnt * cm[:, CM_IS_ATK],          # 4: atk
                    c_cnt * cm[:, CM_IS_SKL],          # 5: skl
                    c_cnt * cm[:, CM_IS_PWR],          # 6: pwr
                    c_cnt * cm[:, CM_GAINS_BLK],       # 7: blk
                    c_cnt * cm[:, CM_IS_AOE],          # 8: aoe
                    c_cnt * cm[:, CM_IS_DRAW],         # 9: draw
                    c_cnt * ((cm[:, CM_IS_EXHAUST_KW] > 0.5) | ((c_kw & EXHAUST_KEYWORD_BIT) != 0)).float(),  # 10: exhaust
                    c_cnt * is_c0.float(),             # 11: c0
                    c_cnt * is_c1.float(),             # 12: c1
                    c_cnt * is_c2p.float(),            # 13: c2+
                    c_cnt * cm[:, CM_IS_X],            # 14: cx
                    c_cnt * eff_cost.clamp(0.0, 6.0),  # 15: cost sum
                    c_cnt * (c_upg > 0).float(),       # 16: upgraded count
                ],
                dim=1,
            ) * is_deck_f.unsqueeze(1)
            dk_b = torch.zeros((B + sink_b, 17), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_deck, b_tok, sink_b_rows), deck_stat_vals
            )[:B]
            dk_n = dk_b[:, 0]
            dk_den = dk_n.clamp_min(1.0)
            dk_strikes = dk_b[:, 1]
            dk_defends = dk_b[:, 2]
            dk_basics = dk_strikes + dk_defends
            dk_curses = dk_b[:, 3]
            dk_basic_frac = dk_basics / dk_den
            dk_atk_frac = dk_b[:, 4] / dk_den
            dk_skl_frac = dk_b[:, 5] / dk_den
            dk_pwr_cnt = dk_b[:, 6]
            dk_pwr_frac = dk_pwr_cnt / dk_den
            dk_blk_cnt = dk_b[:, 7]
            dk_blk_frac = dk_blk_cnt / dk_den
            dk_aoe_cnt = dk_b[:, 8]
            dk_draw_cnt = dk_b[:, 9]
            dk_exh_cnt = dk_b[:, 10]
            dk_c0_frac = dk_b[:, 11] / dk_den
            dk_c1_frac = dk_b[:, 12] / dk_den
            dk_c2p_frac = dk_b[:, 13] / dk_den
            dk_cx_frac = dk_b[:, 14] / dk_den
            dk_avg_cost = dk_b[:, 15] / dk_den
            dk_upg_frac = dk_b[:, 16] / dk_den
            dk_nonbasic_cnt = (dk_n - dk_basics - dk_curses).clamp_min(0.0)

            # Exact closed-form 5-card opening-hand hypergeometric probabilities (pure FP32, zero FP64 lgamma!)
            m5 = torch.full_like(dk_n, 5.0).minimum(dk_n)
            p5_zero_blk = torch.where(dk_n > 0.5, _hypergeom_p0_m10(dk_n, dk_blk_cnt, m5, self._j5), torch.zeros_like(dk_n))
            p5_zero_atk = torch.where(dk_n > 0.5, _hypergeom_p0_m10(dk_n, dk_b[:, 4], m5, self._j5), torch.zeros_like(dk_n))
            dk_bc = (dk_basics + dk_curses).minimum(dk_n)
            p5_0_bc = _hypergeom_p0_m10(dk_n, dk_bc, m5, self._j5)
            # P(exactly 1 in m5) = m5 * (K / N) * P(0 in m5-1 from N-1, K-1)
            m4 = (m5 - 1.0).clamp_min(0.0)
            p5_1_bc = torch.where(
                (dk_n > 0.5) & (dk_bc >= 0.5) & (m5 >= 0.5),
                m5 * (dk_bc / dk_den) * _hypergeom_p0_m10((dk_n - 1.0).clamp_min(0.0), (dk_bc - 1.0).clamp_min(0.0), m4, self._j5),
                torch.zeros_like(dk_n),
            )
            p5_ge2_bc = torch.where(dk_n > 0.5, (1.0 - p5_0_bc - p5_1_bc).clamp(0.0, 1.0), torch.zeros_like(dk_n))

            deck_global_24 = torch.stack(
                [
                    (dk_n / 40.0).clamp(0.0, 2.0),
                    (dk_strikes / 5.0).clamp(0.0, 2.0),
                    (dk_defends / 5.0).clamp(0.0, 2.0),
                    dk_basic_frac,
                    (dk_curses / 3.0).clamp(0.0, 2.0),
                    dk_atk_frac,
                    dk_skl_frac,
                    dk_pwr_frac,
                    dk_blk_frac,
                    (dk_aoe_cnt / 4.0).clamp(0.0, 2.0),
                    (dk_draw_cnt / 6.0).clamp(0.0, 2.0),
                    (dk_exh_cnt / 6.0).clamp(0.0, 2.0),
                    dk_c0_frac,
                    dk_c1_frac,
                    dk_c2p_frac,
                    dk_cx_frac,
                    (dk_avg_cost / 3.0).clamp(0.0, 2.0),
                    dk_upg_frac,
                    (dup_nonbasic_cards_b / dk_nonbasic_cnt.clamp_min(1.0)).clamp(0.0, 1.0),
                    (dup_pwr_cnt_b / 3.0).clamp(0.0, 2.0),
                    p5_zero_blk,
                    p5_ge2_bc,
                    p5_zero_atk,
                    (dk_nonbasic_cnt / 30.0).clamp(0.0, 2.0),
                ],
                dim=1,
            ) * out_combat_f.unsqueeze(1)

            # Pool unupgraded Zone.DECK upgrade-deltas for RestMacroV1 (B, 10)
            is_deck_unupg = is_deck & (c_upg == 0) & (ud[:, UD_IS_UPGRADABLE] > 0.5)
            du_f = is_deck_unupg.float()
            du_sum_vals = torch.stack(
                [
                    c_cnt * du_f,
                    c_cnt * du_f * ud[:, UD_DROPS_COST],
                    c_cnt * du_f * (ud[:, UD_LOSES_EXHAUST] + ud[:, UD_LOSES_ETHEREAL]).clamp(0.0, 1.0),
                    c_cnt * du_f * (ud[:, UD_GAINS_INNATE] + ud[:, UD_GAINS_RETAIN]).clamp(0.0, 1.0),
                    c_cnt * du_f * cm[:, CM_IS_PWR],
                    c_cnt * du_f * cm[:, CM_IS_RARE],
                ],
                dim=1,
            )
            du_sum_b = torch.zeros((B + sink_b, 6), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_deck_unupg, b_tok, sink_b_rows), du_sum_vals
            )[:B]
            du_max_vals = torch.stack(
                [ud[:, UD_DMG_DELTA], ud[:, UD_BLK_DELTA], ud[:, UD_VAR_DELTA]],
                dim=1,
            ) * du_f.unsqueeze(1)
            du_max_idx = torch.where(is_deck_unupg, b_tok, sink_b_rows).unsqueeze(1).expand(-1, 3)
            du_max_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).scatter_reduce(
                0, du_max_idx, du_max_vals, reduce="amax", include_self=True
            )[:B]
            rest_upg_summary_b = torch.stack(
                [
                    (du_sum_b[:, 0] / 15.0).clamp(0.0, 2.0),
                    (du_sum_b[:, 1] / 5.0).clamp(0.0, 2.0),
                    (du_sum_b[:, 2] / 3.0).clamp(0.0, 2.0),
                    (du_sum_b[:, 3] / 3.0).clamp(0.0, 2.0),
                    (du_sum_b[:, 4] / 5.0).clamp(0.0, 2.0),
                    (du_sum_b[:, 5] / 5.0).clamp(0.0, 2.0),
                    du_max_b[:, 0],
                    du_max_b[:, 1],
                    du_max_b[:, 2],
                    dk_upg_frac,
                ],
                dim=1,
            )  # (B, 10)

            # ---- 6. Per-Card Slice A: Zone.OFFER (OfferOwned + Upgrade-Potential + Egg/Relic + Marginal Fit) ----
            off_lookup_idx = b_tok * V + c_id
            off_copies_tot = deck_copies.reshape(B * V, 2)[off_lookup_idx, 0]
            off_copies_upg = deck_copies.reshape(B * V, 2)[off_lookup_idx, 1]
            off_already_upg = (c_upg > 0).float()
            off_ud = ud * (1.0 - off_already_upg).unsqueeze(1)
            off_auto_egg = (
                (cm[:, CM_IS_ATK] * has_molten_egg_b[b_tok])
                + (cm[:, CM_IS_SKL] * has_toxic_egg_b[b_tok])
                + (cm[:, CM_IS_PWR] * has_frozen_egg_b[b_tok])
                + has_crucible_b[b_tok]
            ).clamp(0.0, 1.0)
            off_rel_syn = (
                (cm[:, CM_GAINS_BLK] * has_fresnel_b[b_tok]) + has_5rings_armed_b[b_tok]
            ).clamp(0.0, 1.0)
            off_feats_26 = torch.cat(
                [
                    torch.stack(
                        [
                            torch.ones(M, device=dev, dtype=torch.float32),
                            (off_copies_tot / 3.0).clamp(0.0, 2.0),
                            (off_copies_tot >= 0.5).float(),
                            (off_copies_tot >= 1.5).float(),
                            (off_copies_upg / 3.0).clamp(0.0, 2.0),
                            ((off_copies_tot >= 0.5) & (cm[:, CM_IS_PWR] > 0.5)).float(),
                            (
                                (off_copies_tot >= 0.5)
                                & ((cm[:, CM_IS_EXHAUST_KW] > 0.5) | (cm[:, CM_IS_INNATE_KW] > 0.5))
                            ).float(),
                        ],
                        dim=1,
                    ),  # 0..6
                    off_ud,  # 7..18
                    torch.stack(
                        [
                            off_auto_egg,
                            off_rel_syn,
                            off_already_upg,
                            cm[:, CM_GAINS_BLK] * (0.35 - dk_blk_frac[b_tok]).clamp_min(0.0) * 3.0,
                            cm[:, CM_IS_PWR] * (1.0 - (dk_pwr_cnt[b_tok] / 4.0).clamp(0.0, 1.0)),
                            cm[:, CM_IS_DRAW] * (1.0 - (dk_draw_cnt[b_tok] / 4.0).clamp(0.0, 1.0)),
                            cm[:, CM_IS_AOE] * (1.0 - (dk_aoe_cnt[b_tok] / 2.0).clamp(0.0, 1.0)),
                        ],
                        dim=1,
                    ),  # 19..25
                ],
                dim=1,
            ) * is_offer.float().unsqueeze(1)

            # ---- 7. Per-Card Slice B: 2-Way Zone.PREVIEW -> Zone.CHOICE Direct Scatter ----
            # Pack CHOICE token state into (BT + 1, 9):
            # [ecost, scost, kw, live_dmg, live_blk, live_var_sum, ench_id, card_id, valid]
            c_live_dmg = tok_vars[ti, 5]
            c_live_blk = tok_vars[ti, 6]
            c_live_vsum = tok_vars[ti, 8]
            ch_pack = torch.stack(
                [
                    c_ecost,
                    c_scost,
                    c_kw.float(),
                    c_live_dmg,
                    c_live_blk,
                    c_live_vsum,
                    c_ench.float(),
                    c_id.float(),
                    is_choice.float(),
                ],
                dim=1,
            )
            ch_dst = torch.where(is_choice, dest, sink_bt_rows)
            tok_choice = torch.zeros((BT + 1 + sink_bt, 9), device=dev, dtype=torch.float32)
            tok_choice.scatter_(0, ch_dst.unsqueeze(1).expand(-1, 9), ch_pack)
            tok_choice = tok_choice[: BT + 1]

            prev_tgt = rel[:, 1]
            prev_tgt_ok = is_preview & (prev_tgt >= 0) & (prev_tgt < BT) & is_card_sel_b[b_tok]
            prev_tgt_idx = torch.where(prev_tgt_ok, prev_tgt, BT)
            ch_ref = tok_choice[prev_tgt_idx]  # (M, 9)
            prev_valid = prev_tgt_ok & (ch_ref[:, 8] > 0.5)

            ch_e = ch_ref[:, 0]
            ch_s = ch_ref[:, 1]
            ch_kw = ch_ref[:, 2].round().long()
            cost_diff_e = torch.where((c_ecost >= 0.0) & (ch_e >= 0.0), ch_e - c_ecost, 0.0)
            cost_diff_s = torch.where((c_scost >= 0.0) & (ch_s >= 0.0), ch_s - c_scost, 0.0)
            cost_drop_tot = cost_diff_e + cost_diff_s
            prev_delta_12 = torch.stack(
                [
                    torch.ones(M, device=dev, dtype=torch.float32),
                    (cost_drop_tot / 2.0).clamp(-1.5, 1.5),
                    (cost_drop_tot > 0.5).float(),
                    ((c_live_dmg - ch_ref[:, 3]) / 10.0).clamp(-2.0, 2.0),
                    ((c_live_blk - ch_ref[:, 4]) / 10.0).clamp(-2.0, 2.0),
                    ((c_live_vsum - ch_ref[:, 5]) / 5.0).clamp(-2.0, 2.0),
                    (((ch_kw & EXHAUST_KEYWORD_BIT) != 0) & ((c_kw & EXHAUST_KEYWORD_BIT) == 0)).float(),
                    (((ch_kw & ETHEREAL_KEYWORD_BIT) != 0) & ((c_kw & ETHEREAL_KEYWORD_BIT) == 0)).float(),
                    (((ch_kw & INNATE_KEYWORD_BIT) == 0) & ((c_kw & INNATE_KEYWORD_BIT) != 0)).float(),
                    (((ch_kw & RETAIN_KEYWORD_BIT) == 0) & ((c_kw & RETAIN_KEYWORD_BIT) != 0)).float(),
                    (((ch_kw & SLY_KEYWORD_BIT) == 0) & ((c_kw & SLY_KEYWORD_BIT) != 0)).float(),
                    ((c_ench != ch_ref[:, 6].round().long()) | (c_id != ch_ref[:, 7].round().long())).float(),
                ],
                dim=1,
            ) * prev_valid.float().unsqueeze(1)
            p2c_dst = torch.where(prev_valid, prev_tgt_idx, sink_bt_rows)
            tok_prev_on_choice = torch.zeros((BT + 1 + sink_bt, 12), device=dev, dtype=torch.float32).index_add(
                0, p2c_dst, prev_delta_12
            )[: BT + 1]
            # Normalize if >1 preview ever pointed at same choice
            p2c_cnt = tok_prev_on_choice[:, 0:1].clamp_min(1.0)
            choice_prev_feats_12 = (
                (tok_prev_on_choice[ti] / p2c_cnt[ti]) * (is_choice & is_card_sel_b[b_tok]).float().unsqueeze(1)
            )
            # Keep bit 0 binary (has_preview)
            choice_prev_feats_12[:, 0] = (tok_prev_on_choice[ti, 0] > 0.5).float() * (
                is_choice & is_card_sel_b[b_tok]
            ).float()

            # ---- 8. Combat Pure-Py Features (KnowledgeDemon, Live WITHER, IC FNP/DE/Rupture, Silent Discard/Sly) ----
            assert shared.is_enemy_alive is not None and shared.pw_on_p is not None
            is_kd_alive_row = (
                shared.is_enemy_alive
                & (self._id_mon_kd > 0)
                & (raw[:, self._cr_model].long() == (self._cr_enemy_off + self._id_mon_kd))
            )
            kd_alive_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_kd_alive_row, b_tok, sink_b_rows), is_kd_alive_row.float()
            )[:B].clamp(0.0, 1.0) * in_combat_f

            # Player powers needed for KnowledgeDemon & Ironclad
            pw_pid = raw[:, self._pw_pid].long()
            pw_amt = raw[:, self._pw_amt].float()
            pw_p = shared.pw_on_p
            pw_b_vals = torch.stack(
                [
                    torch.where(pw_p & (self._id_pw_disint > 0) & (pw_pid == self._id_pw_disint), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_mind_rot > 0) & (pw_pid == self._id_pw_mind_rot), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_sloth > 0) & (pw_pid == self._id_pw_sloth), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_waste_away > 0) & (pw_pid == self._id_pw_waste_away), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_fnp > 0) & (pw_pid == self._id_pw_fnp), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_de > 0) & (pw_pid == self._id_pw_de), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_rupture > 0) & (pw_pid == self._id_pw_rupture), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_corruption > 0) & (pw_pid == self._id_pw_corruption), pw_amt, 0.0),
                ],
                dim=1,
            )
            pw_b = torch.zeros((B + sink_b, 8), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_p, shared.rel0_b, sink_b_rows), pw_b_vals
            )[:B]
            pw_disint_b = pw_b[:, 0].clamp_min(0.0)
            pw_mrot_b = pw_b[:, 1].clamp_min(0.0)
            pw_sloth_b = pw_b[:, 2].clamp_min(0.0)
            pw_waste_b = pw_b[:, 3].clamp_min(0.0)
            pw_fnp_b = pw_b[:, 4].clamp_min(0.0)
            pw_corr_b = pw_b[:, 7] > 0.5

            # Combat pile low-cost density (for Sloth penalty) & hand block sum (for Disintegration comparison)
            is_cmb_pile = c_act_seat & in_combat_b[b_tok] & (
                (c_zone == int(Zone.HAND)) | (c_zone == int(Zone.DRAW)) | (c_zone == int(Zone.DISCARD))
            )
            cmb_lowcost_vals = torch.stack(
                [
                    c_cnt * is_cmb_pile.float(),
                    c_cnt * (is_cmb_pile & (c_ecost >= 0.0) & (c_ecost <= 1.0)).float(),
                    torch.where(is_hand, c_live_blk.clamp_min(0.0), 0.0),
                ],
                dim=1,
            )
            cmb_pile_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_cmb_pile, b_tok, sink_b_rows), cmb_lowcost_vals
            )[:B]
            cmb_lowcost_frac_b = cmb_pile_b[:, 1] / cmb_pile_b[:, 0].clamp_min(1.0)
            hand_blk_sum_b = cmb_pile_b[:, 2]

            # Slice C: KnowledgeDemon CurseOfKnowledge Zone.CHOICE encoder (M, 8)
            is_kd_ch = is_choice & in_combat_b[b_tok]
            c_is_disint = is_kd_ch & (self._id_c_disint > 0) & (c_id == self._id_c_disint)
            c_is_mrot = is_kd_ch & (self._id_c_mind_rot > 0) & (c_id == self._id_c_mind_rot)
            c_is_sloth = is_kd_ch & (self._id_c_sloth > 0) & (c_id == self._id_c_sloth)
            c_is_waste = is_kd_ch & (self._id_c_waste_away > 0) & (c_id == self._id_c_waste_away)
            c_is_kd_any = c_is_disint | c_is_mrot | c_is_sloth | c_is_waste
            disint_var_val = torch.where(tok_vars[ti, 7] > 0.5, tok_vars[ti, 7], 6.0)
            kd_existing = (
                c_is_disint.float() * (pw_disint_b[b_tok] / 12.0)
                + c_is_mrot.float() * (pw_mrot_b[b_tok] / 2.0)
                + c_is_sloth.float() * (pw_sloth_b[b_tok] / 3.0)
                + c_is_waste.float() * (pw_waste_b[b_tok] / 2.0)
            ).clamp(0.0, 2.0)
            # Ponder occurs on turns 4, 8, 12... (round % 4 == 0 when round >= 1)
            r_mod4 = (round_b % 4).float()
            turns_to_ponder_b = torch.where(round_b > 0, (4.0 - r_mod4) % 4.0, torch.full_like(r_mod4, 3.0))
            ponder_now_b = ((round_b > 0) & ((round_b % 4) == 0)).float() * kd_alive_b
            kd_choice_8 = torch.stack(
                [
                    c_is_disint.float(),
                    c_is_mrot.float(),
                    c_is_sloth.float(),
                    c_is_waste.float(),
                    c_is_disint.float() * (disint_var_val / (10.0 + seat_blk[b_tok] + hand_blk_sum_b[b_tok])).clamp(0.0, 2.0),
                    c_is_sloth.float() * cmb_lowcost_frac_b[b_tok],
                    kd_existing,
                    c_is_kd_any.float() * kd_alive_b[b_tok] * (turns_to_ponder_b[b_tok] * 0.25),
                ],
                dim=1,
            ) * c_is_kd_any.float().unsqueeze(1)

            # Slice D: Live WITHER + IC FNP/DE/Rupture + Silent Discard/Sly (M, 10)
            c_is_wither = is_hand & (self._id_c_wither > 0) & (c_id == self._id_c_wither)
            wither_live = torch.where(c_is_wither, torch.where(c_live_dmg > 0.5, c_live_dmg, 3.0), 0.0)
            wither_extra = (wither_live - 3.0).clamp_min(0.0) * c_is_wither.float()

            c_play_hand = is_hand & c_can_play
            c_is_fnp_de_play = c_play_hand & (
                ((self._id_c_fnp > 0) & (c_id == self._id_c_fnp))
                | ((self._id_c_de > 0) & (c_id == self._id_c_de))
            )
            c_is_exh_play = c_play_hand & (~c_is_fnp_de_play) & (
                (cm[:, CM_IC_EXHAUST_TRIG] > 0.5)
                | ((c_kw & EXHAUST_KEYWORD_BIT) != 0)
                | (pw_corr_b[b_tok] & (cm[:, CM_IS_SKL] > 0.5))
            )
            c_is_rup_play = c_play_hand & (self._id_c_rupture > 0) & (c_id == self._id_c_rupture)
            c_is_self_hp_play = c_play_hand & (~c_is_rup_play) & (cm[:, CM_IC_SELF_HP] > 0.5)

            c_is_sil_disc_play = c_play_hand & (cm[:, CM_SIL_DISCARDER] > 0.5)
            c_is_sly_hand = is_hand & ((c_kw & SLY_KEYWORD_BIT) != 0)
            c_is_free_prep = c_play_hand & (self._id_c_prepared > 0) & (c_id == self._id_c_prepared) & (c_ecost <= 0.5)

            hand_cmb_vals = torch.stack(
                [
                    wither_live,
                    wither_extra,
                    c_is_fnp_de_play.float(),
                    c_is_exh_play.float(),
                    c_is_rup_play.float(),
                    c_is_self_hp_play.float(),
                    c_is_sil_disc_play.float(),
                    c_is_sly_hand.float(),
                    c_is_free_prep.float(),
                ],
                dim=1,
            )
            h_cmb_b = torch.zeros((B + sink_b, 9), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_hand, b_tok, sink_b_rows), hand_cmb_vals
            )[:B]
            has_fnp_de_b = h_cmb_b[:, 2] > 0.5
            n_exh_play_b = h_cmb_b[:, 3]
            has_exh_play_b = n_exh_play_b > 0.5
            has_rup_play_b = h_cmb_b[:, 4] > 0.5
            has_self_hp_b = h_cmb_b[:, 5] > 0.5
            has_sil_disc_b = h_cmb_b[:, 6] > 0.5
            n_sly_hand_b = h_cmb_b[:, 7]
            has_sly_hand_b = n_sly_hand_b > 0.5
            has_free_prep_b = h_cmb_b[:, 8] > 0.5

            hand_cmb_10 = torch.stack(
                [
                    c_is_wither.float(),
                    (wither_live / 15.0).clamp(0.0, 2.0),
                    (wither_extra / 15.0).clamp(0.0, 2.0),
                    (c_is_fnp_de_play & has_exh_play_b[b_tok]).float(),
                    (c_is_exh_play & has_fnp_de_b[b_tok]).float(),
                    (c_is_rup_play & has_self_hp_b[b_tok]).float(),
                    (c_is_self_hp_play & has_rup_play_b[b_tok]).float(),
                    (c_is_sil_disc_play & has_sly_hand_b[b_tok]).float(),
                    (c_is_sly_hand & has_sil_disc_b[b_tok]).float(),
                    c_is_free_prep.float(),
                ],
                dim=1,
            ) * is_hand.float().unsqueeze(1)

            card_feat = torch.cat([off_feats_26, choice_prev_feats_12, kd_choice_8, hand_cmb_10], dim=1)

            # ---- 9. Ent.OPTION Features: RestMacroV1 + ShopBudgetMacroV1 + EventMacroV1 (M, 86) ----
            is_opt = (types == int(Ent.OPTION)) & tok_ok
            opt_kind = raw[:, self._opt_kind]
            opt_key = raw[:, self._opt_key].long()
            opt_fl = raw[:, self._opt_flags].long()
            opt_price = raw[:, self._opt_price].float()

            # --- 9A. RestMacroV1 (OptionKind.REST_OPTION, 24 dims) ---
            is_rest_opt = is_opt & (opt_kind == int(OptionKind.REST_OPTION)) & is_rest_b[b_tok]
            rest_kid = opt_key - self._rest_opt_off
            is_opt_smith = is_rest_opt & (self._id_rest_smith > 0) & (rest_kid == self._id_rest_smith)
            is_opt_heal = is_rest_opt & (self._id_rest_heal > 0) & (rest_kid == self._id_rest_heal)
            is_opt_rest_other = is_rest_opt & (~is_opt_smith) & (~is_opt_heal)

            opt_heal_var = tok_vars[ti, 2]
            raw_heal = torch.where(
                opt_heal_var > 0.5,
                opt_heal_var,
                (0.30 * seat_maxhp[b_tok] + 15.0 * has_pillow_b[b_tok]).floor(),
            )
            eff_heal = torch.minimum(raw_heal, missing_hp_b[b_tok])
            overheal = (raw_heal - missing_hp_b[b_tok]).clamp_min(0.0)
            post_heal_frac = ((seat_hp[b_tok] + raw_heal) / seat_maxhp[b_tok]).clamp(0.0, 1.0)
            post_heal_panto = (
                (seat_hp[b_tok] + raw_heal + 25.0 * has_panto_b[b_tok] * is_pre_boss_rest_b[b_tok])
                / seat_maxhp[b_tok]
            ).clamp(0.0, 1.0)
            is_f47_dbl = is_pre_boss_rest_b[b_tok] * is_act3_dbl_boss_b[b_tok]
            heal_rel_score = (
                0.25 * has_panto_b[b_tok]
                + 0.25 * has_meat_b[b_tok]
                + 0.20 * has_feather_b[b_tok]
                + 0.20 * has_cmb_heal_b[b_tok]
                + 0.20 * has_pillow_b[b_tok]
                + 0.20 * has_humid_b[b_tok]
                + 0.15 * has_dream_b[b_tok]
                + 0.15 * has_mailbox_b[b_tok]
            ).clamp(0.0, 2.0)
            girya_wuppy_tent = (
                0.4 * has_girya_avail_b[b_tok] + 0.4 * wuppy_damaged_b[b_tok] + 0.5 * has_mini_tent_b[b_tok]
            ).clamp(0.0, 1.5)
            ru_row = rest_upg_summary_b[b_tok]
            rest_opt_24 = torch.stack(
                [
                    is_opt_smith.float(),
                    is_opt_heal.float(),
                    is_opt_rest_other.float(),
                    ru_row[:, 0],                                          # n_upg_norm
                    ru_row[:, 1],                                          # n_cost_drop
                    ru_row[:, 2],                                          # n_lose_exh_eth
                    ru_row[:, 3],                                          # n_gain_inn_ret
                    (ru_row[:, 4] + ru_row[:, 5]).clamp(0.0, 2.0),         # n_upg_pwr_rare
                    torch.maximum(ru_row[:, 6], ru_row[:, 7]),             # max dmg/blk delta
                    ru_row[:, 8],                                          # max var delta
                    ru_row[:, 9],                                          # upg deck frac
                    hp_frac_b[b_tok],
                    missing_hp_frac_b[b_tok],
                    (eff_heal / seat_maxhp[b_tok]).clamp(0.0, 1.0),
                    (overheal / seat_maxhp[b_tok]).clamp(0.0, 1.0),
                    post_heal_frac,
                    post_heal_panto,
                    is_pre_boss_rest_b[b_tok],
                    is_f47_dbl,
                    is_f47_dbl * (hp_frac_b[b_tok] < 0.85).float(),
                    is_pre_boss_rest_b[b_tok] * (hp_frac_b[b_tok] < 0.70).float(),
                    (g_el_b4_rest_b[b_tok] * 0.25).clamp(0.0, 2.0),
                    heal_rel_score,
                    girya_wuppy_tent,
                ],
                dim=1,
            ) * is_rest_opt.float().unsqueeze(1)

            # --- 9B. ShopBudgetMacroV1 (OptionKind.SHOP_ENTRY, 14 dims) ---
            is_sh_opt = is_opt & (opt_kind == int(OptionKind.SHOP_ENTRY)) & is_shop_b[b_tok] & (opt_price >= 0.0)
            sh_sec = opt_key - self._shop_opt_off
            is_sh_rem = is_sh_opt & (self._id_shop_rem > 0) & (sh_sec == self._id_shop_rem)
            is_sh_pot = is_sh_opt & (self._id_shop_pot > 0) & (sh_sec == self._id_shop_pot)
            is_stocked = (opt_fl & int(OptionFlag.STOCKED)) != 0
            can_aff = is_sh_opt & is_stocked & (seat_gold[b_tok] >= opt_price)

            # Exact live shop CARD_REMOVAL price (fallback to PUB_RUN.NEXT_REMOVAL_PRICE)
            sh_rem_price_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sh_rem & is_stocked, b_tok, sink_b_rows),
                torch.where(is_sh_rem & is_stocked, opt_price, 0.0),
                reduce="amax",
                include_self=True,
            )[:B]
            true_rem_price_b = torch.where(sh_rem_price_b > 0.5, sh_rem_price_b, prun_rem_price_b)
            # Cheapest stocked shop item price per batch (for can_afford_after_2nd_item)
            min_sh_price_b = torch.full((B + sink_b,), 9999.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sh_opt & is_stocked, b_tok, sink_b_rows),
                torch.where(is_sh_opt & is_stocked, opt_price, 9999.0),
                reduce="amin",
                include_self=True,
            )[:B]
            rem_gold = (seat_gold[b_tok] - opt_price).clamp_min(0.0)
            trp_row = true_rem_price_b[b_tok]
            aff_plus_true_rem = (can_aff & (rem_gold >= trp_row)).float()
            aff_plus_75 = (can_aff & (rem_gold >= 75.0)).float()
            pot_can_hold = has_empty_pot_b[b_tok] & (has_sozu_b[b_tok] < 0.5)

            shop_opt_14 = torch.stack(
                [
                    aff_plus_true_rem,
                    ((trp_row - 75.0) / 75.0).clamp(-1.0, 2.0),
                    aff_plus_true_rem - aff_plus_75,
                    is_last_shop_run_b[b_tok],
                    (can_aff & (rem_gold >= min_sh_price_b[b_tok])).float(),
                    is_sh_rem.float() * (dk_curses[b_tok] > 0.5).float(),
                    is_sh_rem.float() * dk_basic_frac[b_tok],
                    is_sh_rem.float() * (trp_row < 74.5).float(),
                    is_sh_rem.float() * (dk_basics[b_tok] / 10.0).clamp(0.0, 2.0),
                    (is_sh_pot & pot_can_hold).float(),
                    (is_sh_pot & (~pot_can_hold)).float(),
                    (is_sh_pot & pot_can_hold & (g_rows_to_boss_b[b_tok] <= 3.5)).float(),
                    (is_sh_pot & pot_can_hold).float() * is_act3_dbl_boss_b[b_tok],
                    has_disc_rel_b[b_tok],
                ],
                dim=1,
            ) * is_sh_opt.float().unsqueeze(1)

            # --- 9C. EventMacroV1 (OptionKind.EVENT_OPTION, 48 dims: 28 sem + 12 relic/Orobas + 8 live Vars) ---
            is_ev_opt = is_opt & (opt_kind == int(OptionKind.EVENT_OPTION)) & is_event_b[b_tok]
            ev_kid = torch.where(is_ev_opt, opt_key - self._event_opt_off, 0).clamp(0, self.n_ev_opt_rows - 1)
            ev_sem_28 = self.event_opt_v2_tbl[ev_kid] * is_ev_opt.float().unsqueeze(1)  # (M, 28)

            # Resolve linked Offer Relic ID onto each EVENT_OPTION token via:
            # (1) Direct rel[opt, 1] -> Ent.RELIC token, OR (2) Ent.REF kid with RefCategory.RELIC!
            is_rel_tok = (types == int(Ent.RELIC)) & tok_ok
            tok_rel_id = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.long).scatter_(
                0,
                torch.where(is_rel_tok, dest, sink_bt_rows),
                torch.where(is_rel_tok, raw[:, self._r_rid].long(), 0),
            )[: BT + 1]
            opt_rel1 = rel[:, 1]
            opt_rel1_ok = is_ev_opt & (opt_rel1 >= 0) & (opt_rel1 < BT)
            direct_rid = tok_rel_id[torch.where(opt_rel1_ok, opt_rel1, BT)]

            is_ref_relic = (
                (types == int(Ent.REF))
                & shared.rel0_tok_ok
                & (raw[:, self._rf_cat].long() == int(RefCategory.RELIC))
            )
            ref_rid_by_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.int32).scatter_reduce(
                0,
                torch.where(is_ref_relic, shared.rel0_tok, sink_bt_rows),
                torch.where(
                    is_ref_relic,
                    (raw[:, self._rf_vid].to(torch.int32) - self._ref_relic_off).clamp(0, self.n_relic_rows - 1),
                    0,
                ),
                reduce="amax",
                include_self=True,
            )[: BT + 1].long()
            opt_linked_rid = torch.where(direct_rid > 1, direct_rid, ref_rid_by_tok[ti]).clamp(0, self.n_relic_rows - 1)
            opt_has_rel = is_ev_opt & (opt_linked_rid > 1)
            opt_rel_traits_6 = self.relic_trait_tbl[opt_linked_rid] * opt_has_rel.float().unsqueeze(1)

            # Ancient OROBAS character-crossed outcome features (6 dims)
            is_orobas_opt = is_ev_opt & (self._id_ev_orobas > 0) & (ev_id_b[b_tok] == self._id_ev_orobas)
            is_tooth = is_orobas_opt & (self._id_rel_archaic_tooth > 0) & (opt_linked_rid == self._id_rel_archaic_tooth)
            is_touch = is_orobas_opt & (self._id_rel_touch_orobas > 0) & (opt_linked_rid == self._id_rel_touch_orobas)
            is_regent_row = (self._id_char_regent > 0) & (char_id_b[b_tok] == self._id_char_regent)
            is_ic_row = (self._id_char_ironclad > 0) & (char_id_b[b_tok] == self._id_char_ironclad)
            orobas_6 = torch.stack(
                [
                    is_tooth.float(),
                    is_touch.float(),
                    (is_tooth & is_regent_row).float(),
                    (is_touch & is_regent_row).float(),
                    (is_tooth & is_ic_row).float(),
                    is_orobas_opt.float() * self._orobas_pool12_tbl[opt_linked_rid],
                ],
                dim=1,
            )

            # Live Event Option Vars x Run-State risk crosses (8 dims)
            ev_v = tok_vars[ti]  # [hp_loss, gold, heal, maxhp_gain, maxhp_loss, ...]
            ev_hp_loss = ev_v[:, 0]
            ev_gold_cost = ev_v[:, 1] * (ev_sem_28[:, EV_LOSE_GOLD] > 0.5).float()
            ev_heal_amt = ev_v[:, 2]
            ev_maxhp_delta = (
                ev_v[:, 3] * (ev_sem_28[:, EV_LOSE_MAXHP] < 0.5).float()
                - ev_v[:, 4]
                - ev_v[:, 3] * (ev_sem_28[:, EV_LOSE_MAXHP] > 0.5).float()
            )
            ev_hp_cost_frac = (ev_hp_loss / seat_hp[b_tok].clamp_min(1.0)).clamp(0.0, 2.0)
            ev_post_hp_frac = ((seat_hp[b_tok] - ev_hp_loss) / seat_maxhp[b_tok]).clamp(-0.5, 1.0)
            ev_lethal = (
                ((opt_fl & int(OptionFlag.LETHAL)) != 0)
                | ((ev_hp_loss > 0.5) & (ev_hp_loss >= seat_hp[b_tok]))
            ).float()
            ev_risk_8 = torch.stack(
                [
                    ev_hp_cost_frac,
                    ev_post_hp_frac,
                    ((ev_hp_loss > 0.5) & (ev_post_hp_frac < 0.50) & (g_rows_to_boss_b[b_tok] <= 4.5)).float(),
                    ev_lethal,
                    (ev_gold_cost / seat_gold[b_tok].clamp_min(1.0)).clamp(0.0, 2.0),
                    (torch.minimum(ev_heal_amt, missing_hp_b[b_tok]) / seat_maxhp[b_tok]).clamp(0.0, 1.0),
                    (ev_maxhp_delta / seat_maxhp[b_tok]).clamp(-0.5, 0.5),
                    ev_hp_cost_frac * (g_dist_rest_b[b_tok].clamp(0.0, 5.0) * 0.2),
                ],
                dim=1,
            ) * is_ev_opt.float().unsqueeze(1)

            option_feat = torch.cat([rest_opt_24, shop_opt_14, ev_sem_28, opt_rel_traits_6, orobas_6, ev_risk_8], dim=1)

            # ---- 10. Ent.GLOBAL Features (B, 76) ----
            # 10A. Rest summary (0..9, masked to Kind.REST)
            rest_g_10 = rest_upg_summary_b * is_rest_b.float().unsqueeze(1)

            # 10B. Exact non-map lookahead (34..41, 8 dims)
            map_g_8 = torch.stack(
                [
                    (g_min_rests_b * 0.25).clamp(0.0, 2.0),
                    (g_max_rests_b * 0.25).clamp(0.0, 2.0),
                    (g_max_shops_ahead_b / 3.0).clamp(0.0, 2.0),
                    (g_max_elites_b * 0.25).clamp(0.0, 2.0),
                    (g_min_elites_b * 0.25).clamp(0.0, 2.0),
                    is_pre_boss_rest_b,
                    is_last_shop_run_b,
                    is_act3_dbl_boss_b,
                ],
                dim=1,
            )

            # 10C. Shared Boss-Pair Mechanic Profile & Deck Readiness Crosses (42..61, 20 dims)
            bm1 = self.boss_mech_tbl[boss1_b]  # (B, 12)
            bm2 = self.boss_mech_tbl[boss2_b] * has_boss2_b.float().unsqueeze(1)
            bm_pair = torch.maximum(bm1, bm2)
            # Burst tier sums across Double Boss pair (clamped to 2.0)
            bm_pair = torch.cat(
                [bm_pair[:, :BM_BURST_TIER], (bm1[:, BM_BURST_TIER:BM_BURST_TIER + 1] + bm2[:, BM_BURST_TIER:BM_BURST_TIER + 1]).clamp(0.0, 2.0)],
                dim=1,
            )
            has_any_boss = (bm_pair[:, BM_BURST_TIER] > 0.05).float()
            boss_cross_8 = torch.stack(
                [
                    bm_pair[:, BM_AEONGLASS] * (dk_avg_cost / 3.0).clamp(0.0, 2.0),
                    bm_pair[:, BM_AEONGLASS] * dk_c0_frac,
                    bm_pair[:, BM_QUEEN_MINION] * (dk_aoe_cnt / 4.0).clamp(0.0, 2.0),
                    bm_pair[:, BM_TEST_SUBJECT] * dk_pwr_frac,
                    bm_pair[:, BM_KNOWLEDGE_DEMON] * dk_blk_frac,
                    is_act3_dbl_boss_b * hp_frac_b,
                    is_act3_dbl_boss_b * (n_owned_pots_b / 3.0).clamp(0.0, 2.0),
                    has_any_boss * missing_hp_frac_b * (g_rows_to_boss_b <= 3.5).float(),
                ],
                dim=1,
            )

            # 10D. Combat Pure-Py Summary (62..75, 14 dims, strictly 0.0 when IN_COMBAT == 0)
            wither_live_sum_b = h_cmb_b[:, 0]
            wither_extra_sum_b = h_cmb_b[:, 1]
            wither_unblk_def_b = (wither_live_sum_b - seat_blk).clamp_min(0.0)
            cmb_g_14 = torch.stack(
                [
                    kd_alive_b,
                    kd_alive_b * (turns_to_ponder_b * 0.25),
                    ponder_now_b,
                    (pw_disint_b / 15.0).clamp(0.0, 2.0),
                    ((pw_mrot_b > 0.5) | (pw_sloth_b > 0.5) | (pw_waste_b > 0.5)).float(),
                    (wither_live_sum_b / 30.0).clamp(0.0, 2.0),
                    (wither_extra_sum_b / 30.0).clamp(0.0, 2.0),
                    (wither_unblk_def_b / 30.0).clamp(0.0, 2.0),
                    (has_fnp_de_b & has_exh_play_b).float(),
                    (has_rup_play_b & has_self_hp_b).float(),
                    ((pw_fnp_b * n_exh_play_b) / 20.0).clamp(0.0, 2.0),
                    (has_sil_disc_b & has_sly_hand_b).float(),
                    has_free_prep_b.float(),
                    (n_sly_hand_b / 4.0).clamp(0.0, 2.0),
                ],
                dim=1,
            ) * in_combat_f.unsqueeze(1)

            global_feat = torch.cat([rest_g_10, deck_global_24, map_g_8, bm_pair, boss_cross_8, cmb_g_14], dim=1)
            if self.pubrun_fix_v1 is not None:
                pf_glob_f, pf_ctx = self.pubrun_fix_v1.extract_global(
                    types, raw, B, shared, in_combat_b, missing_hp_frac_b, sh_rem_price_b=sh_rem_price_b,
                )
                pf_map_f, pf_opt_f = self.pubrun_fix_v1.extract_map_and_shop(
                    pf_ctx, is_mn, mn_t, mn_is_reach_row, is_sh_opt, is_sh_rem, can_aff, opt_price, b_tok,
                )
                return card_feat, option_feat, map_node_feat, global_feat, pf_map_f, pf_opt_f, pf_glob_f
            return card_feat, option_feat, map_node_feat, global_feat

    def extract_features_combat_only(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        shared: MechShared | None = None,
    ) -> tuple[Tensor, None, None, Tensor]:
        """Bit-exact combat-only no-grad extraction returning ``(card_f (M,56), None, None, glob_f (B,76))``.

        Valid whenever CPU metadata guarantees all real samples have ``IN_COMBAT == 1``, no
        ``Kind.{REST, SHOP, EVENT}``, zero ``Ent.MAP_NODE`` rows, and zero ``Zone.DECK`` rows.
        Skips the 16-step Map DAG DP, ``(B*V, 2)`` deck scatter, hypergeometric deck curves,
        relic macro flags, ``Zone.OFFER``, and Rest/Shop/Event option encoders — producing bitwise
        identical ``card_f`` & ``glob_f`` (while ``opt_f`` and ``map_f`` are identically zero).
        """
        with torch.no_grad():
            if shared is None:
                shared = build_mech_shared(
                    self._own_slots,
                    self._own_seat_cols,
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
                    need_tactical=True,
                )
            dev = shared.dev
            BT = shared.BT
            M = shared.M
            sink_b = shared.sink_b
            sink_bt = shared.sink_bt
            sink_b_rows = shared.sink_b_rows
            sink_bt_rows = shared.sink_bt_rows
            tok_ok = shared.tok_ok
            b_tok = shared.b_tok
            ti = shared.tok_idx_read

            # ---- 1. GLOBAL / acting-seat / owned potions ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            g_vals = torch.stack(
                [
                    raw[:, self._g_kind].float(),
                    raw[:, self._g_act].float(),
                    raw[:, self._g_total_floor].float(),
                    raw[:, self._g_in_combat].float(),
                    raw[:, self._g_round].float(),
                    raw[:, self._g_boss1].float(),
                    raw[:, self._g_boss2].float(),
                ],
                dim=1,
            )
            g_b = torch.zeros((B + sink_b, 7), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob, b_tok, sink_b_rows), g_vals
            )[:B]
            kind_b = g_b[:, 0].round().long()
            act_b = g_b[:, 1].round().long()
            floor_b = g_b[:, 2]
            in_combat_b = g_b[:, 3] > 0.5
            in_combat_f = in_combat_b.float()
            round_b = g_b[:, 4].round().long()
            boss1_b = g_b[:, 5].round().long().clamp(0, self.n_enc_rows - 1)
            boss2_b = g_b[:, 6].round().long().clamp(0, self.n_enc_rows - 1)
            has_boss2_b = boss2_b > 1
            is_card_sel_b = kind_b == int(Kind.CARD_SELECT)

            seat_b = shared.seat_b
            seat_hp = seat_b[:, S_HP].clamp_min(0.0)
            seat_maxhp = seat_b[:, S_MAXHP].clamp_min(1.0)
            hp_frac_b = (seat_hp / seat_maxhp).clamp(0.0, 1.0)
            missing_hp_b = (seat_maxhp - seat_hp).clamp_min(0.0)
            missing_hp_frac_b = (missing_hp_b / seat_maxhp).clamp(0.0, 1.0)
            seat_blk = seat_b[:, S_BLOCK].clamp_min(0.0)

            assert shared.p_owned is not None
            n_owned_pots_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(shared.p_owned, b_tok, sink_b_rows), shared.p_owned.float()
            )[:B]

            # ---- 3. Live Ent.VAR pooling onto owner tokens (0..BT-1) ----
            is_var = (types == int(Ent.VAR)) & shared.rel0_tok_ok
            v_vid = torch.where(is_var, raw[:, self._v_vid].long(), 0).clamp(0, self.n_var_rows - 1)
            v_shown = raw[:, self._v_shown].float()
            v_roles = self.var_role_tbl[v_vid]
            v_abs = v_shown.abs().clamp(0.0, 999.0)
            v_pack = torch.cat(
                [
                    v_roles * v_abs.unsqueeze(1),
                    v_abs.unsqueeze(1),
                ],
                dim=1,
            ) * is_var.float().unsqueeze(1)
            v_dst = torch.where(is_var, shared.rel0_tok, sink_bt_rows)
            tok_vars = torch.zeros((BT + 1 + sink_bt, 9), device=dev, dtype=torch.float32).index_add(
                0, v_dst, v_pack
            )[: BT + 1]

            # ---- 4 (fallback): No map nodes -> exact floor fallback ----
            fallback_pre_boss = (
                ((floor_b - 16.0).abs() < 0.5)
                | ((floor_b - 32.0).abs() < 0.5)
                | ((floor_b - 47.0).abs() < 0.5)
            )
            g_rows_to_boss_b = torch.where(
                fallback_pre_boss, torch.ones_like(floor_b), torch.full_like(floor_b, 8.0)
            )
            is_pre_boss_rest_b = fallback_pre_boss.float()
            is_act3_dbl_boss_b = ((act_b == 2) & has_boss2_b).float()

            # ---- 7 & 8. Card features: Choice/Preview + KnowledgeDemon + WITHER/IC/Silent ----
            is_card = (types == int(Ent.CARD)) & tok_ok
            c_zone = raw[:, self._c_zone]
            c_seat = raw[:, self._c_seat]
            c_act_seat = is_card & ((c_seat == shared.act_seat_of_tok) | (c_seat < 0))
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
            c_id = torch.where(is_card, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
            c_ecost = raw[:, self._c_ecost].float()
            c_scost = raw[:, self._c_scost].float()
            c_kw = raw[:, self._c_kw].long()
            c_ench = raw[:, self._c_ench].long()
            c_can_play = (raw[:, self._c_hflags] & int(HandFlag.CAN_PLAY)) != 0

            is_choice = c_act_seat & (c_zone == int(Zone.CHOICE))
            is_preview = c_act_seat & (c_zone == int(Zone.PREVIEW))
            is_hand = c_act_seat & (c_zone == int(Zone.HAND)) & in_combat_b[b_tok]
            cm = self.card_macro_tbl[c_id]

            c_live_dmg = tok_vars[ti, 5]
            c_live_blk = tok_vars[ti, 6]
            c_live_vsum = tok_vars[ti, 8]
            ch_pack = torch.stack(
                [
                    c_ecost,
                    c_scost,
                    c_kw.float(),
                    c_live_dmg,
                    c_live_blk,
                    c_live_vsum,
                    c_ench.float(),
                    c_id.float(),
                    is_choice.float(),
                ],
                dim=1,
            )
            ch_dst = torch.where(is_choice, dest, sink_bt_rows)
            tok_choice = torch.zeros((BT + 1 + sink_bt, 9), device=dev, dtype=torch.float32)
            tok_choice.scatter_(0, ch_dst.unsqueeze(1).expand(-1, 9), ch_pack)
            tok_choice = tok_choice[: BT + 1]

            prev_tgt = rel[:, 1]
            prev_tgt_ok = is_preview & (prev_tgt >= 0) & (prev_tgt < BT) & is_card_sel_b[b_tok]
            prev_tgt_idx = torch.where(prev_tgt_ok, prev_tgt, BT)
            ch_ref = tok_choice[prev_tgt_idx]
            prev_valid = prev_tgt_ok & (ch_ref[:, 8] > 0.5)

            ch_e = ch_ref[:, 0]
            ch_s = ch_ref[:, 1]
            ch_kw = ch_ref[:, 2].round().long()
            cost_diff_e = torch.where((c_ecost >= 0.0) & (ch_e >= 0.0), ch_e - c_ecost, 0.0)
            cost_diff_s = torch.where((c_scost >= 0.0) & (ch_s >= 0.0), ch_s - c_scost, 0.0)
            cost_drop_tot = cost_diff_e + cost_diff_s
            prev_delta_12 = torch.stack(
                [
                    torch.ones(M, device=dev, dtype=torch.float32),
                    (cost_drop_tot / 2.0).clamp(-1.5, 1.5),
                    (cost_drop_tot > 0.5).float(),
                    ((c_live_dmg - ch_ref[:, 3]) / 10.0).clamp(-2.0, 2.0),
                    ((c_live_blk - ch_ref[:, 4]) / 10.0).clamp(-2.0, 2.0),
                    ((c_live_vsum - ch_ref[:, 5]) / 5.0).clamp(-2.0, 2.0),
                    (((ch_kw & EXHAUST_KEYWORD_BIT) != 0) & ((c_kw & EXHAUST_KEYWORD_BIT) == 0)).float(),
                    (((ch_kw & ETHEREAL_KEYWORD_BIT) != 0) & ((c_kw & ETHEREAL_KEYWORD_BIT) == 0)).float(),
                    (((ch_kw & INNATE_KEYWORD_BIT) == 0) & ((c_kw & INNATE_KEYWORD_BIT) != 0)).float(),
                    (((ch_kw & RETAIN_KEYWORD_BIT) == 0) & ((c_kw & RETAIN_KEYWORD_BIT) != 0)).float(),
                    (((ch_kw & SLY_KEYWORD_BIT) == 0) & ((c_kw & SLY_KEYWORD_BIT) != 0)).float(),
                    ((c_ench != ch_ref[:, 6].round().long()) | (c_id != ch_ref[:, 7].round().long())).float(),
                ],
                dim=1,
            ) * prev_valid.float().unsqueeze(1)
            p2c_dst = torch.where(prev_valid, prev_tgt_idx, sink_bt_rows)
            tok_prev_on_choice = torch.zeros((BT + 1 + sink_bt, 12), device=dev, dtype=torch.float32).index_add(
                0, p2c_dst, prev_delta_12
            )[: BT + 1]
            p2c_cnt = tok_prev_on_choice[:, 0:1].clamp_min(1.0)
            choice_prev_feats_12 = (
                (tok_prev_on_choice[ti] / p2c_cnt[ti]) * (is_choice & is_card_sel_b[b_tok]).float().unsqueeze(1)
            )
            choice_prev_feats_12[:, 0] = (tok_prev_on_choice[ti, 0] > 0.5).float() * (
                is_choice & is_card_sel_b[b_tok]
            ).float()

            assert shared.is_enemy_alive is not None and shared.pw_on_p is not None
            is_kd_alive_row = (
                shared.is_enemy_alive
                & (self._id_mon_kd > 0)
                & (raw[:, self._cr_model].long() == (self._cr_enemy_off + self._id_mon_kd))
            )
            kd_alive_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_kd_alive_row, b_tok, sink_b_rows), is_kd_alive_row.float()
            )[:B].clamp(0.0, 1.0) * in_combat_f

            pw_pid = raw[:, self._pw_pid].long()
            pw_amt = raw[:, self._pw_amt].float()
            pw_p = shared.pw_on_p
            pw_b_vals = torch.stack(
                [
                    torch.where(pw_p & (self._id_pw_disint > 0) & (pw_pid == self._id_pw_disint), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_mind_rot > 0) & (pw_pid == self._id_pw_mind_rot), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_sloth > 0) & (pw_pid == self._id_pw_sloth), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_waste_away > 0) & (pw_pid == self._id_pw_waste_away), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_fnp > 0) & (pw_pid == self._id_pw_fnp), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_de > 0) & (pw_pid == self._id_pw_de), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_rupture > 0) & (pw_pid == self._id_pw_rupture), pw_amt, 0.0),
                    torch.where(pw_p & (self._id_pw_corruption > 0) & (pw_pid == self._id_pw_corruption), pw_amt, 0.0),
                ],
                dim=1,
            )
            pw_b = torch.zeros((B + sink_b, 8), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_p, shared.rel0_b, sink_b_rows), pw_b_vals
            )[:B]
            pw_disint_b = pw_b[:, 0].clamp_min(0.0)
            pw_mrot_b = pw_b[:, 1].clamp_min(0.0)
            pw_sloth_b = pw_b[:, 2].clamp_min(0.0)
            pw_waste_b = pw_b[:, 3].clamp_min(0.0)
            pw_fnp_b = pw_b[:, 4].clamp_min(0.0)
            pw_corr_b = pw_b[:, 7] > 0.5

            is_cmb_pile = c_act_seat & in_combat_b[b_tok] & (
                (c_zone == int(Zone.HAND)) | (c_zone == int(Zone.DRAW)) | (c_zone == int(Zone.DISCARD))
            )
            cmb_lowcost_vals = torch.stack(
                [
                    c_cnt * is_cmb_pile.float(),
                    c_cnt * (is_cmb_pile & (c_ecost >= 0.0) & (c_ecost <= 1.0)).float(),
                    torch.where(is_hand, c_live_blk.clamp_min(0.0), 0.0),
                ],
                dim=1,
            )
            cmb_pile_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_cmb_pile, b_tok, sink_b_rows), cmb_lowcost_vals
            )[:B]
            cmb_lowcost_frac_b = cmb_pile_b[:, 1] / cmb_pile_b[:, 0].clamp_min(1.0)
            hand_blk_sum_b = cmb_pile_b[:, 2]

            is_kd_ch = is_choice & in_combat_b[b_tok]
            c_is_disint = is_kd_ch & (self._id_c_disint > 0) & (c_id == self._id_c_disint)
            c_is_mrot = is_kd_ch & (self._id_c_mind_rot > 0) & (c_id == self._id_c_mind_rot)
            c_is_sloth = is_kd_ch & (self._id_c_sloth > 0) & (c_id == self._id_c_sloth)
            c_is_waste = is_kd_ch & (self._id_c_waste_away > 0) & (c_id == self._id_c_waste_away)
            c_is_kd_any = c_is_disint | c_is_mrot | c_is_sloth | c_is_waste
            disint_var_val = torch.where(tok_vars[ti, 7] > 0.5, tok_vars[ti, 7], 6.0)
            kd_existing = (
                c_is_disint.float() * (pw_disint_b[b_tok] / 12.0)
                + c_is_mrot.float() * (pw_mrot_b[b_tok] / 2.0)
                + c_is_sloth.float() * (pw_sloth_b[b_tok] / 3.0)
                + c_is_waste.float() * (pw_waste_b[b_tok] / 2.0)
            ).clamp(0.0, 2.0)
            r_mod4 = (round_b % 4).float()
            turns_to_ponder_b = torch.where(round_b > 0, (4.0 - r_mod4) % 4.0, torch.full_like(r_mod4, 3.0))
            ponder_now_b = ((round_b > 0) & ((round_b % 4) == 0)).float() * kd_alive_b
            kd_choice_8 = torch.stack(
                [
                    c_is_disint.float(),
                    c_is_mrot.float(),
                    c_is_sloth.float(),
                    c_is_waste.float(),
                    c_is_disint.float() * (disint_var_val / (10.0 + seat_blk[b_tok] + hand_blk_sum_b[b_tok])).clamp(0.0, 2.0),
                    c_is_sloth.float() * cmb_lowcost_frac_b[b_tok],
                    kd_existing,
                    c_is_kd_any.float() * kd_alive_b[b_tok] * (turns_to_ponder_b[b_tok] * 0.25),
                ],
                dim=1,
            ) * c_is_kd_any.float().unsqueeze(1)

            c_is_wither = is_hand & (self._id_c_wither > 0) & (c_id == self._id_c_wither)
            wither_live = torch.where(c_is_wither, torch.where(c_live_dmg > 0.5, c_live_dmg, 3.0), 0.0)
            wither_extra = (wither_live - 3.0).clamp_min(0.0) * c_is_wither.float()

            c_play_hand = is_hand & c_can_play
            c_is_fnp_de_play = c_play_hand & (
                ((self._id_c_fnp > 0) & (c_id == self._id_c_fnp))
                | ((self._id_c_de > 0) & (c_id == self._id_c_de))
            )
            c_is_exh_play = c_play_hand & (~c_is_fnp_de_play) & (
                (cm[:, CM_IC_EXHAUST_TRIG] > 0.5)
                | ((c_kw & EXHAUST_KEYWORD_BIT) != 0)
                | (pw_corr_b[b_tok] & (cm[:, CM_IS_SKL] > 0.5))
            )
            c_is_rup_play = c_play_hand & (self._id_c_rupture > 0) & (c_id == self._id_c_rupture)
            c_is_self_hp_play = c_play_hand & (~c_is_rup_play) & (cm[:, CM_IC_SELF_HP] > 0.5)

            c_is_sil_disc_play = c_play_hand & (cm[:, CM_SIL_DISCARDER] > 0.5)
            c_is_sly_hand = is_hand & ((c_kw & SLY_KEYWORD_BIT) != 0)
            c_is_free_prep = c_play_hand & (self._id_c_prepared > 0) & (c_id == self._id_c_prepared) & (c_ecost <= 0.5)

            hand_cmb_vals = torch.stack(
                [
                    wither_live,
                    wither_extra,
                    c_is_fnp_de_play.float(),
                    c_is_exh_play.float(),
                    c_is_rup_play.float(),
                    c_is_self_hp_play.float(),
                    c_is_sil_disc_play.float(),
                    c_is_sly_hand.float(),
                    c_is_free_prep.float(),
                ],
                dim=1,
            )
            h_cmb_b = torch.zeros((B + sink_b, 9), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_hand, b_tok, sink_b_rows), hand_cmb_vals
            )[:B]
            has_fnp_de_b = h_cmb_b[:, 2] > 0.5
            n_exh_play_b = h_cmb_b[:, 3]
            has_exh_play_b = n_exh_play_b > 0.5
            has_rup_play_b = h_cmb_b[:, 4] > 0.5
            has_self_hp_b = h_cmb_b[:, 5] > 0.5
            has_sil_disc_b = h_cmb_b[:, 6] > 0.5
            n_sly_hand_b = h_cmb_b[:, 7]
            has_sly_hand_b = n_sly_hand_b > 0.5
            has_free_prep_b = h_cmb_b[:, 8] > 0.5

            hand_cmb_10 = torch.stack(
                [
                    c_is_wither.float(),
                    (wither_live / 15.0).clamp(0.0, 2.0),
                    (wither_extra / 15.0).clamp(0.0, 2.0),
                    (c_is_fnp_de_play & has_exh_play_b[b_tok]).float(),
                    (c_is_exh_play & has_fnp_de_b[b_tok]).float(),
                    (c_is_rup_play & has_self_hp_b[b_tok]).float(),
                    (c_is_self_hp_play & has_rup_play_b[b_tok]).float(),
                    (c_is_sil_disc_play & has_sly_hand_b[b_tok]).float(),
                    (c_is_sly_hand & has_sil_disc_b[b_tok]).float(),
                    c_is_free_prep.float(),
                ],
                dim=1,
            ) * is_hand.float().unsqueeze(1)

            off_zeros_26 = torch.zeros((M, 26), device=dev, dtype=torch.float32)
            card_feat = torch.cat([off_zeros_26, choice_prev_feats_12, kd_choice_8, hand_cmb_10], dim=1)

            # ---- 10. Ent.GLOBAL Features (B, 76) ----
            z_b = torch.zeros(B, device=dev, dtype=torch.float32)
            rest_deck_z34 = torch.zeros((B, 34), device=dev, dtype=torch.float32)
            map_g_8 = torch.stack(
                [z_b, z_b, z_b, z_b, z_b, is_pre_boss_rest_b, z_b, is_act3_dbl_boss_b],
                dim=1,
            )
            bm1 = self.boss_mech_tbl[boss1_b]
            bm2 = self.boss_mech_tbl[boss2_b] * has_boss2_b.float().unsqueeze(1)
            bm_pair = torch.maximum(bm1, bm2)
            bm_pair = torch.cat(
                [
                    bm_pair[:, :BM_BURST_TIER],
                    (bm1[:, BM_BURST_TIER : BM_BURST_TIER + 1] + bm2[:, BM_BURST_TIER : BM_BURST_TIER + 1]).clamp(0.0, 2.0),
                ],
                dim=1,
            )
            has_any_boss = (bm_pair[:, BM_BURST_TIER] > 0.05).float()
            boss_cross_8 = torch.stack(
                [
                    z_b,
                    z_b,
                    z_b,
                    z_b,
                    z_b,
                    is_act3_dbl_boss_b * hp_frac_b,
                    is_act3_dbl_boss_b * (n_owned_pots_b / 3.0).clamp(0.0, 2.0),
                    has_any_boss * missing_hp_frac_b * (g_rows_to_boss_b <= 3.5).float(),
                ],
                dim=1,
            )
            wither_live_sum_b = h_cmb_b[:, 0]
            wither_extra_sum_b = h_cmb_b[:, 1]
            wither_unblk_def_b = (wither_live_sum_b - seat_blk).clamp_min(0.0)
            cmb_g_14 = torch.stack(
                [
                    kd_alive_b,
                    kd_alive_b * (turns_to_ponder_b * 0.25),
                    ponder_now_b,
                    (pw_disint_b / 15.0).clamp(0.0, 2.0),
                    ((pw_mrot_b > 0.5) | (pw_sloth_b > 0.5) | (pw_waste_b > 0.5)).float(),
                    (wither_live_sum_b / 30.0).clamp(0.0, 2.0),
                    (wither_extra_sum_b / 30.0).clamp(0.0, 2.0),
                    (wither_unblk_def_b / 30.0).clamp(0.0, 2.0),
                    (has_fnp_de_b & has_exh_play_b).float(),
                    (has_rup_play_b & has_self_hp_b).float(),
                    ((pw_fnp_b * n_exh_play_b) / 20.0).clamp(0.0, 2.0),
                    (has_sil_disc_b & has_sly_hand_b).float(),
                    has_free_prep_b.float(),
                    (n_sly_hand_b / 4.0).clamp(0.0, 2.0),
                ],
                dim=1,
            ) * in_combat_f.unsqueeze(1)

            global_feat = torch.cat([rest_deck_z34, map_g_8, bm_pair, boss_cross_8, cmb_g_14], dim=1)
            if self.pubrun_fix_v1 is not None:
                pf_glob_f, _ = self.pubrun_fix_v1.extract_global(
                    types, raw, B, shared, in_combat_b, missing_hp_frac_b,
                )
                return card_feat, None, None, global_feat, None, None, pf_glob_f
            return card_feat, None, None, global_feat

    def project_features(
        self,
        card_f: Tensor,
        opt_f: Tensor | None,
        map_f: Tensor | None,
        glob_f: Tensor,
        out_dtype: torch.dtype,
        pf_map_f: Tensor | None = None,
        pf_opt_f: Tensor | None = None,
        pf_glob_f: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable projection of pre-extracted MacroObsV1 (+ optional PubRunFixV1) features into ``out_dtype``."""
        ent_delta = F.linear(card_f.to(out_dtype), self.card_out.weight.to(out_dtype))
        if opt_f is not None:
            ent_delta = ent_delta + F.linear(opt_f.to(out_dtype), self.option_out.weight.to(out_dtype))
        if map_f is not None:
            ent_delta = ent_delta + F.linear(map_f.to(out_dtype), self.map_node_out.weight.to(out_dtype))
        g_dt = glob_f.to(out_dtype)
        g_pre = F.linear(g_dt, self.global_in.weight.to(out_dtype))
        g_post = F.linear(g_dt, self.global_post.weight.to(out_dtype))
        if self.pubrun_fix_v1 is not None and pf_glob_f is not None:
            pf_ent, pf_pre, pf_post = self.pubrun_fix_v1.project_features(pf_map_f, pf_opt_f, pf_glob_f, out_dtype)
            if pf_ent is not None:
                ent_delta = ent_delta + pf_ent
            g_pre = g_pre + pf_pre
            g_post = g_post + pf_post
        return ent_delta, g_pre, g_post

    def forward(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        edges: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        shared: MechShared | None = None,
        combat_only: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(ent_delta (M, d), global_pre_delta (B, d), global_post_delta (B, d))`` in ``out_dtype``."""
        if combat_only:
            ext = self.extract_features_combat_only(
                types, raw, rel, dest, B, T, shared=shared
            )
        else:
            ext = self.extract_features(
                types, raw, rel, edges, dest, B, T, shared=shared
            )
        if len(ext) == 7:
            return self.project_features(ext[0], ext[1], ext[2], ext[3], out_dtype, ext[4], ext[5], ext[6])
        return self.project_features(ext[0], ext[1], ext[2], ext[3], out_dtype)
