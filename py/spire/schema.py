"""Constants of the SpireHost observation/action wire protocol, schema v1.

Single source of truth on the Python side for ``notes/obs-schema-v1.md``
(sections 3-8, 11, 12 and appendix A). No other module may hard-code a column
number, header index or enum value: import them from here.

Layout recap (all little-endian int32, 4-byte aligned)::

    offset   0  HEADER    16 int32
    offset  64  GLOBAL    64 int32
    offset 320  TABLEDIR  16 x 5 int32  (table_id, n_rows, n_cols, byte_offset, fnv1a32)
    offset 640  TABLE DATA, row-major, tightly packed in table-id order
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import Final, Mapping, Sequence

SCHEMA_VERSION: Final = 1
FRAME_MAGIC: Final = 0x424F5053  # bytes 53 50 4F 42 = "SPOB"
CMD_MAGIC: Final = 0x4D435053  # bytes 53 50 43 4D = "SPCM"

HEADER_LEN: Final = 16
GLOBAL_LEN: Final = 64
N_TABLES: Final = 16
DIR_STRIDE: Final = 5
WORD: Final = 4

GLOBAL_OFFSET: Final = HEADER_LEN * WORD  # 64
DIR_OFFSET: Final = GLOBAL_OFFSET + GLOBAL_LEN * WORD  # 320
DATA_OFFSET: Final = DIR_OFFSET + N_TABLES * DIR_STRIDE * WORD  # 640

FNV_OFFSET_BASIS: Final = 2166136261
FNV_PRIME: Final = 16777619
# The int32 value of the FNV offset basis as it appears in the (int32) directory.
FNV_EMPTY_I32: Final = FNV_OFFSET_BASIS - (1 << 32)


# --------------------------------------------------------------------------- header / global


class H(IntEnum):
    """Header word indices (schema 3.2)."""

    MAGIC = 0
    SCHEMA_VERSION = 1
    MSG_TYPE = 2
    VOCAB_HASH = 3
    CATALOG_HASH = 4
    EPISODE_ID = 5
    STEP_ID = 6
    FRAME_BYTES = 7
    N_TABLES = 8
    GLOBAL_LEN = 9
    FLAGS = 10
    RESULT = 11
    N_ACTIONS = 12
    AUTO_STEPS = 13
    HOST_US = 14
    RESERVED = 15


# Header words ignored by leak / determinism byte comparisons (schema 3.2).
HEADER_VOLATILE: Final = (H.EPISODE_ID, H.STEP_ID, H.AUTO_STEPS, H.HOST_US)


class G(IntEnum):
    """GLOBAL vector indices: 44..51 errata-v1, 52..59 H5, 60..63 reserved.

    44..48 are public history valid in every OBS / TERMINAL frame; 49..51 are protocol slots set
    only in TERMINAL frames (0 in OBS frames) and must never be fed to the policy.
    """

    KIND = 0
    KIND_SUB = 1
    N_SEATS = 2
    VIEW_MODE = 3
    VIEW_SEAT = 4
    ACTING_SEAT = 5
    ASCENSION = 6
    GAME_MODE = 7
    ACT_INDEX = 8
    ACT_ID = 9
    ACT_FLOOR = 10
    TOTAL_FLOOR = 11
    MAP_ROWS = 12
    CUR_ROW = 13
    CUR_COL = 14
    ROOM_TYPE = 15
    BOSS_ENCOUNTER = 16
    SECOND_BOSS_ENCOUNTER = 17
    ANCIENT_EVENT = 18
    IN_COMBAT = 19
    COMBAT_ROUND = 20
    COMBAT_SIDE = 21
    PLAYER_PHASE = 22
    RESERVED_23 = 23
    PROMPT_KEY = 24
    PROMPT_SOURCE_CAT = 25
    PROMPT_SOURCE_ID = 26
    SEL_MIN = 27
    SEL_MAX = 28
    SEL_COUNT = 29
    SEL_FLAGS = 30
    EVENT_ID = 31
    EVENT_PAGE_KEY = 32
    EVENT_FLAGS = 33
    REST_FLAGS = 34
    REWARD_FLAGS = 35
    SHOP_FLAGS = 36
    TREASURE_PHASE = 37
    CARD_REWARD_FLAGS = 38
    BUNDLE_FLAGS = 39
    CONFIRM_KEY = 40
    CRYSTAL_DIVINATIONS = 41
    CRYSTAL_TOOL = 42
    PLAYERS_ALIVE = 43
    COMBATS_WON = 44  # combats won so far this run (CombatManager.CombatWon, event fights included)
    ELITES_WON = 45  # of which in a room of type Elite
    BOSSES_WON = 46  # of which in a room of type Boss (each boss of the A10 double boss counts)
    LAST_WON_ROOM_TYPE = 47  # enum:RoomType vocab id of the last won combat's room; 0 before the first win
    LAST_WON_TOTAL_FLOOR = 48  # TOTAL_FLOOR of the last won combat; -1 before the first win
    TERMINAL_REASON = 49  # TERMINAL only: TerminalReason; 0 in OBS frames
    ABORT_REASON = 50  # TERMINAL with RESULT=ABORTED only: SpireHost.Driver.AbortReason; else 0
    POLICY_DECISIONS = 51  # TERMINAL only: policy decisions of the episode (= the frame's STEP_ID)
    SEAT_SCREEN0 = 52  # H5: current screen Kind (0 = none); Stage A does not tokenize these slots
    SEAT_SCREEN1 = 53
    SEAT_SCREEN2 = 54
    SEAT_SCREEN3 = 55
    SEAT_STATUS0 = 56  # H5: SeatStatus bits
    SEAT_STATUS1 = 57
    SEAT_STATUS2 = 58
    SEAT_STATUS3 = 59
    SEL_ENCHANT_ID = 60  # CARD_SELECT DECK_ENCHANT: target enchantment vocab id (0 when absent)
    SEL_ENCHANT_AMOUNT = 61  # CARD_SELECT DECK_ENCHANT: target enchantment amount (0 when absent)
    ACT_DOMINION = 62  # Calc5 (bit 25): active Dread Act Dominion canonical ID (ActDominion, 0..13; 0 when OFF)
    ACT_DOMINION_FLAGS = 63  # Calc5 (bit 25): Dread Act Dominion flags bitmask (ActDominionFlag, 8-bit; 0 when OFF)


class ActDominion(IntEnum):
    """GLOBAL[ACT_DOMINION] canonical Dread Act Dominion IDs (Calc5, ResetFlag.CALC5_TRUTH bit 25)."""

    NONE = 0
    AEONGLASS = 1
    CEREMONIAL_BEAST = 2
    INSATIABLE = 3
    KAISER_CRAB = 4
    KIN = 5
    KNOWLEDGE_DEMON = 6
    LAGAVULIN_MATRIARCH = 7
    QUEEN = 8
    SOUL_FYSH = 9
    TEST_SUBJECT = 10
    VANTOM = 11
    WATERFALL_GIANT = 12
    UNKNOWN = 13


class ActDominionFlag(IntFlag):
    """GLOBAL[ACT_DOMINION_FLAGS] 8-bit mask (Calc5, ResetFlag.CALC5_TRUTH bit 25)."""

    IS_DREAD_RUN = 1 << 0
    ACTIVE_IN_COMBAT = 1 << 1
    ACTIVE_IN_RUN = 1 << 2
    CLEARED_FOR_BOSS = 1 << 3
    IS_ENEMY_BUFF_DOMINION = 1 << 4
    IS_PLAYER_DEBUFF_DOMINION = 1 << 5
    HAS_SLIPPERY_DOMINION = 1 << 6
    HAS_EXPLOSIVE_DOMINION = 1 << 7


ACT_DOMINION_FLAG_VALID_MASK: Final = (1 << 8) - 1


# GLOBAL slots that only carry protocol information in TERMINAL frames (never policy features).
G_TERMINAL_ONLY: Final = (G.TERMINAL_REASON, G.ABORT_REASON, G.POLICY_DECISIONS)

# In ERROR frames global[0] carries the error code instead of the decision kind (schema 7.3).
G_ERROR_CODE: Final = 0

# GLOBAL entries holding vocab ids, with their vocab category (schema 4).
GLOBAL_VOCAB: Final[Mapping[G, str]] = {
    G.GAME_MODE: "enum:GameMode",
    G.ACT_ID: "act",
    G.ROOM_TYPE: "enum:RoomType",
    G.BOSS_ENCOUNTER: "encounter",
    G.SECOND_BOSS_ENCOUNTER: "encounter",
    G.ANCIENT_EVENT: "event",
    G.COMBAT_SIDE: "enum:CombatSide",
    G.PLAYER_PHASE: "enum:PlayerTurnPhase",
    G.PROMPT_KEY: "prompt_key",
    G.EVENT_ID: "event",
    G.EVENT_PAGE_KEY: "event_page",
    G.CONFIRM_KEY: "confirm_key",
    G.CRYSTAL_TOOL: "enum:CrystalSphereToolType",
    G.LAST_WON_ROOM_TYPE: "enum:RoomType",
}


# --------------------------------------------------------------------------- protocol enums (appendix A)


class MsgType(IntEnum):
    OBS = 1
    TERMINAL = 2
    ERROR = 3


class CmdType(IntEnum):
    RESET = 1
    STEP = 2
    QUIT = 3


class Result(IntEnum):
    IN_PROGRESS = 0
    WIN = 1
    LOSS = 2
    ABORTED = 3


class TerminalReason(IntEnum):
    """GLOBAL[TERMINAL_REASON] of a TERMINAL frame (errata-v1 section 5, P-5 / P-8).

    RESULT = WIN <-> WIN; RESULT = LOSS <-> DEATH or one of the truncations (DECISION_CAP:
    the RESET / ``--max-decisions`` policy-decision cap; COMBAT_TURN_CAP: ``--turn-cap`` combat
    rounds; OTHER_TRUNCATION); RESULT = ABORTED <-> ABORTED (GLOBAL[ABORT_REASON] says why).
    """

    NONE = 0
    WIN = 1
    DEATH = 2
    DECISION_CAP = 3
    COMBAT_TURN_CAP = 4
    OTHER_TRUNCATION = 5
    ABORTED = 6


TRUNCATION_REASONS: Final = frozenset(
    {TerminalReason.DECISION_CAP, TerminalReason.COMBAT_TURN_CAP, TerminalReason.OTHER_TRUNCATION})
"""Episodes the host stopped without a terminal game state: RESULT = LOSS (they count as failures
in evaluation statistics) but not deaths (no death reward, bootstrapped value target)."""

# RESULT each TERMINAL_REASON must come with (TerminalReason.NONE: hosts predating errata-v1).
TERMINAL_RESULT: Final[Mapping[TerminalReason, int]] = {
    TerminalReason.WIN: 1, TerminalReason.DEATH: 2, TerminalReason.DECISION_CAP: 2,
    TerminalReason.COMBAT_TURN_CAP: 2, TerminalReason.OTHER_TRUNCATION: 2, TerminalReason.ABORTED: 3,
}


class ErrorCode(IntEnum):
    BAD_INDEX = 1
    STALE_STEP = 2
    BAD_MESSAGE = 3


class Kind(IntEnum):
    """Decision kind, GLOBAL[KIND] (A.1)."""

    NONE = 0
    MAP = 1
    COMBAT = 2
    CARD_SELECT = 3
    REWARD = 4
    CARD_REWARD = 5
    EVENT = 6
    SHOP = 7
    REST = 8
    TREASURE = 9
    CONFIRM = 10
    BUNDLE = 11
    CRYSTAL = 12
    TERMINAL = 13


DECISION_KINDS: Final = tuple(k for k in Kind if Kind.MAP <= k <= Kind.CRYSTAL)


class CardSelectSub(IntEnum):
    """GLOBAL[KIND_SUB] for CARD_SELECT (A.2)."""

    SIMPLE_GRID = 1
    SIMPLE_GRID_REWARDS = 2
    COMBAT_PILE = 3
    HAND = 4
    HAND_DISCARD = 5
    HAND_UPGRADE = 6
    DECK_UPGRADE = 7
    DECK_TRANSFORM = 8
    DECK_ENCHANT = 9
    DECK_REMOVAL = 10
    DECK_GENERIC = 11
    CHOOSE_A_CARD = 12


class TreasurePhase(IntEnum):
    """GLOBAL[KIND_SUB] and GLOBAL[TREASURE_PHASE] for TREASURE."""

    CHEST = 1
    RELIC = 2


class ViewMode(IntEnum):
    TEAM = 0
    SEAT = 1


class Zone(IntEnum):
    """CARDS.zone (A.3)."""

    NONE = 0
    HAND = 1
    DRAW = 2
    DISCARD = 3
    EXHAUST = 4
    PLAY = 5
    DECK = 6
    CHOICE = 7
    OFFER = 8
    PREVIEW = 9


# Zones whose rows are canonical multisets (schema 5.2.3). CHOICE rows with pos == -1 are too.
MULTISET_ZONES: Final = frozenset({Zone.DRAW, Zone.DISCARD, Zone.EXHAUST, Zone.DECK})
PRIVATE_ZONES: Final = frozenset(
    {Zone.HAND, Zone.DRAW, Zone.DISCARD, Zone.EXHAUST, Zone.PLAY, Zone.CHOICE}
)


class ItemZone(IntEnum):
    """RELICS.zone / POTIONS.zone."""

    OWNED = 1
    OFFER = 2


class CreatureKind(IntEnum):
    PLAYER = 1
    PET = 2
    ENEMY = 3


class OptionKind(IntEnum):
    EVENT_OPTION = 1
    REST_OPTION = 2
    REWARD_ITEM = 3
    SHOP_ENTRY = 4
    CARD_REWARD_ALT = 5
    TREASURE_RELIC = 6
    BUNDLE = 7
    CONFIRM_CHOICE = 8


class Verb(IntEnum):
    INVALID = 0
    END_TURN = 1
    UNDO_END_TURN = 2
    PLAY_CARD = 3
    USE_POTION = 4
    DISCARD_POTION = 5
    TRAVEL = 6
    SELECT_CARD = 7
    CONFIRM_SELECTION = 8
    CANCEL = 9
    SKIP = 10
    CHOOSE_OPTION = 11
    PICK_OFFER_CARD = 12
    PROCEED = 13
    OPEN_CHEST = 14
    CRYSTAL_CLICK = 15


class RefCategory(IntEnum):
    """REFS.category and GLOBAL[PROMPT_SOURCE_CAT] (values ruled in errata-v1 E-1)."""

    UNKNOWN = 0
    CARD = 1
    RELIC = 2
    POTION = 3
    POWER = 4
    ENCHANTMENT = 5
    AFFLICTION = 6
    ORB = 7
    MONSTER = 8
    EVENT = 9


REF_CATEGORY_VOCAB: Final[Mapping[RefCategory, str]] = {
    RefCategory.CARD: "card",
    RefCategory.RELIC: "relic",
    RefCategory.POTION: "potion",
    RefCategory.POWER: "power",
    RefCategory.ENCHANTMENT: "enchantment",
    RefCategory.AFFLICTION: "affliction",
    RefCategory.ORB: "orb",
    RefCategory.MONSTER: "monster",
    RefCategory.EVENT: "event",
}


class MapNodeState(IntEnum):
    NORMAL = 0
    REACHABLE = 1
    VISITED = 2
    CURRENT = 3


# --------------------------------------------------------------------------- flag words


class FrameFlag(IntFlag):
    """HEADER[FLAGS]."""

    TERMINAL = 1 << 0
    OVERFLOW = 1 << 1
    ELIDED = 1 << 2
    HAS_MAP = 1 << 3
    DECK_IN_COMBAT = 1 << 4
    TEAM_VIEW = 1 << 5
    UPGRADE_PREVIEW = 1 << 6
    TARGET_PREVIEW = 1 << 7


class ResetFlag(IntFlag):
    """RESET.flags (schema 7.1)."""

    AUTO_SINGLE = 1 << 0
    MAP_IN_COMBAT = 1 << 1
    DECK_IN_COMBAT = 1 << 2
    UPGRADE_PREVIEWS = 1 << 3
    TARGET_PREVIEWS = 1 << 4
    ELIDE_UNCHANGED = 1 << 5
    # bits 6, 7: host H5 AskEverySeat / OfferUndoEndTurn (2-4 seats); not named here
    FORECAST = 1 << 8  # notes/forecast/contract.md 2.1: FORECAST trailer table on OBS / TERMINAL frames
    CALC = 1 << 9  # notes/calc/contract.md 2.1: TURN / FOE / ROUTE trailer tables on OBS / TERMINAL frames
    # notes/critic/contract.md 1.2: the HDRAW trailer (draw order). Training only: set by spire.critic.
    # training_reset_flags alone, accepted only by a host started with --training-hidden; never by reset_flags_for
    HIDDEN = 1 << 10
    # Opt-in (commit 31242f3): encode publicly known Zone.DRAW top/bottom positions via CardCol.POS >= 0 (count = 1),
    # keeping unknown/unordered draw-pile cards merged as pos = -1 multisets. Default OFF for checkpoint compat.
    KNOWN_DRAW_POSITIONS = 1 << 11
    # STRUCTURED_OBS_CONTRACT.md: STRUCT_REF trailer table (table 20, 7 cols) on OBS / TERMINAL frames
    STRUCTURED_REFS = 1 << 12
    # CONTRACT_INPUT_1129.md: Public Inputs v2 (Disintegration calc fix + TriggerArmed + ReturnsNextTurn + Tables 21-23)
    PUBLIC_INPUTS_V2 = 1 << 13
    # Calc3 truth fixes (bits 14..23, unified-1129-calc3 Host EncoderOptions.cs:109-118)
    CALC_TAINTED = 1 << 14
    CALC_WITHERING_PRESENCE = 1 << 15
    CALC_STEAM_ERUPTION = 1 << 16
    CALC_FOOL_DOUBLE_BLOCK = 1 << 17
    CALC_FOOL_STRETCH_ONCE = 1 << 18
    CALC_REPLAY_POWERS = 1 << 19
    CALC_ONCE_MODIFIERS = 1 << 20
    CALC_BLOCK_AND_LETHAL_GUARDS = 1 << 21
    CALC_NECRO_REGENT_TRUTH = 1 << 22
    CALC_CLASS_TRUTH_MISC = 1 << 23
    # Calc4 truth & macro event STRUCT_REF fixes (bit 24, unified-1130-calc4-cand Host SchemaV1.cs)
    CALC4_TRUTH = 1 << 24
    # Calc5 causal truth & zero-init additive channels (bit 25, unified-1202-calc5-cand Host SchemaV1.cs):
    # POT_CALC (Table 27), CARD_X_CALC (Table 28), FOE_CALC5 (Table 29), GLOBAL[62..63] ActDominion, Slippery/Explosive Calc
    CALC5_TRUTH = 1 << 25
    # Calc6 exact combat solvers & zero-init additive channels (bit 26, unified-1202-calc6-cand Host SchemaV1.cs):
    # FOE_CALC6 (Table 30) + TURN_CALC6 (Table 31) + Death-Guard/Bound/Defect-Orb/Necro-Doom+Summon/Surrounded/Stun/ShopLock
    CALC6_TRUTH = 1 << 26
    # Calc6r6 host extension (bit 27 = 134217728): I-12 full Act GrabBag history + I-13 public meta counters
    # (0-leak PublicCardRarityOffset, PotionRewardOdds, VisitedEventIds) + I-22 Tender/Flutter solvers.
    CALC6R6_TRUTH = 1 << 27


# All 10 Calc3 truth-fix bits (bits 14..23 = 0x3FF << 14 = 16760832).
RESET_FLAGS_CALC3_ALL: Final = (
    ResetFlag.CALC_TAINTED
    | ResetFlag.CALC_WITHERING_PRESENCE
    | ResetFlag.CALC_STEAM_ERUPTION
    | ResetFlag.CALC_FOOL_DOUBLE_BLOCK
    | ResetFlag.CALC_FOOL_STRETCH_ONCE
    | ResetFlag.CALC_REPLAY_POWERS
    | ResetFlag.CALC_ONCE_MODIFIERS
    | ResetFlag.CALC_BLOCK_AND_LETHAL_GUARDS
    | ResetFlag.CALC_NECRO_REGENT_TRUTH
    | ResetFlag.CALC_CLASS_TRUTH_MISC
)

# Calc4 truth-fix bit (bit 24 = 1 << 24 = 16777216).
RESET_FLAGS_CALC4_ALL: Final = ResetFlag.CALC4_TRUTH

# Calc5 truth-fix bit (bit 25 = 1 << 25 = 33554432).
RESET_FLAGS_CALC5_ALL: Final = ResetFlag.CALC5_TRUTH

# Calc6 truth-fix bit (bit 26 = 1 << 26 = 67108864).
RESET_FLAGS_CALC6_ALL: Final = ResetFlag.CALC6_TRUTH

# Calc6r6 truth-fix bit (bit 27 = 1 << 27 = 134217728).
RESET_FLAGS_CALC6R6_ALL: Final = ResetFlag.CALC6R6_TRUTH

# Flags the Python side sends by default. DECISIONS-H1 F.2 overrides schema 7.1 here:
# combat frames carry neither the map nor the deck by default (schema 7.1 lists both bits as 1).
RESET_FLAGS_DEFAULT: Final = ResetFlag.AUTO_SINGLE | ResetFlag.UPGRADE_PREVIEWS | ResetFlag.TARGET_PREVIEWS
# The literal schema 7.1 defaults, for reference / host-side tests.
RESET_FLAGS_SCHEMA_DEFAULT: Final = RESET_FLAGS_DEFAULT | ResetFlag.MAP_IN_COMBAT | ResetFlag.DECK_IN_COMBAT


def reset_flags_for(forecast: bool, base: int = RESET_FLAGS_DEFAULT, *, calc: bool = False,
                    map_in_combat: bool = False, known_draw_positions: bool = False,
                    structured_obs: bool = False, public_inputs_v2: bool = False,
                    calc3: bool = False, calc4: bool = False, calc5: bool = False,
                    calc6: bool = False, calc6r6: bool = False) -> int:
    """RESET flags for a tokenizer config: ``base`` with the FORECAST bit iff ``forecast``, the CALC bit iff
    ``calc`` (CALC needs TARGET_PREVIEWS: notes/calc/contract.md 2.1), the MAP_IN_COMBAT bit iff
    ``map_in_combat`` (callers pass ``tokenizer.route_summary``: notes/inputs2/contract.md 1), the
    KNOWN_DRAW_POSITIONS bit iff ``known_draw_positions``, the STRUCTURED_REFS bit iff ``structured_obs``,
    the PUBLIC_INPUTS_V2 bit iff ``public_inputs_v2``, all 10 Calc3 truth-fix bits iff ``calc3``, the
    Calc4 truth-fix bit (bit 24) iff ``calc4`` (combine with ``calc3=True`` for ``33553179``), the
    Calc5 truth-fix bit (bit 25) iff ``calc5`` (combine with ``calc3=True, calc4=True`` for ``67107611``),
    the Calc6 truth-fix bit (bit 26) iff ``calc6`` (combine with ``calc3=True, calc4=True, calc5=True``
    for ``134216475``), and the Calc6r6 truth-fix bit (bit 27) iff ``calc6r6`` (for ``268434203``)."""
    out = (int(base) & ~int(ResetFlag.FORECAST)) | (int(ResetFlag.FORECAST) if forecast else 0)
    out = (out & ~int(ResetFlag.CALC)) | (int(ResetFlag.CALC) if calc else 0)
    out = (out & ~int(ResetFlag.MAP_IN_COMBAT)) | (int(ResetFlag.MAP_IN_COMBAT) if map_in_combat else 0)
    out = (out & ~int(ResetFlag.KNOWN_DRAW_POSITIONS)) | (
        int(ResetFlag.KNOWN_DRAW_POSITIONS) if known_draw_positions else 0
    )
    out = (out & ~int(ResetFlag.STRUCTURED_REFS)) | (int(ResetFlag.STRUCTURED_REFS) if structured_obs else 0)
    out = (out & ~int(ResetFlag.PUBLIC_INPUTS_V2)) | (int(ResetFlag.PUBLIC_INPUTS_V2) if public_inputs_v2 else 0)
    if calc3:
        out |= int(RESET_FLAGS_CALC3_ALL)
    if calc4:
        out |= int(RESET_FLAGS_CALC4_ALL)
    if calc5:
        out |= int(RESET_FLAGS_CALC5_ALL)
    if calc6:
        out |= int(RESET_FLAGS_CALC6_ALL)
    if calc6r6:
        out |= int(RESET_FLAGS_CALC6R6_ALL)
    assert not calc or out & int(ResetFlag.TARGET_PREVIEWS), "ResetFlag.CALC needs TARGET_PREVIEWS (bit 16)"
    # the hidden trailer cannot come from here (notes/critic/contract.md 1.2): no parameter, and not via ``base``
    assert not out & int(ResetFlag.HIDDEN), "reset_flags_for: ResetFlag.HIDDEN (bit 1024) is training-only"
    return out


class SelFlag(IntFlag):
    """GLOBAL[SEL_FLAGS]."""

    CAN_SKIP = 1 << 0
    CANCELABLE = 1 << 1
    MANUAL_CONFIRM = 1 << 2
    UNPOWERED_PREVIEWS = 1 << 3
    PRETEND_PLAYABLE = 1 << 4
    UPGRADE_PREVIEW = 1 << 5


class EventFlag(IntFlag):
    SHARED = 1 << 0
    ANCIENT = 1 << 1
    FINISHED = 1 << 2


class RestFlag(IntFlag):
    HAS_OPTIONS = 1 << 0
    CHOSEN = 1 << 1


class RewardFlag(IntFlag):
    NO_SKIP = 1 << 0


class ShopFlag(IntFlag):
    FAKE_MERCHANT = 1 << 0


class CardRewardFlag(IntFlag):
    CAN_SKIP = 1 << 0
    CAN_REROLL = 1 << 1


class BundleFlag(IntFlag):
    CAN_SKIP = 1 << 0


class CostFlag(IntFlag):
    """CARDS.cost_flags."""

    COSTS_X = 1 << 0
    COST_JUST_UPGRADED = 1 << 1
    STAR_X = 1 << 2
    STAR_JUST_UPGRADED = 1 << 3
    STAR_VISIBLE = 1 << 4


class HandFlag(IntFlag):
    """CARDS.hand_flags (HAND rows only)."""

    CAN_PLAY = 1 << 0
    GLOW_GOLD = 1 << 1
    GLOW_RED = 1 << 2
    UNPLAYABLE_ICON = 1 << 3


class Calc6HandFlag(IntFlag):
    """Calc6r3 CARDS.hand_flags bits 4..7 (HAND rows only, populated under ResetFlag.CALC6_TRUTH).

    Kept separate from :class:`HandFlag` (bits 0..3) so legacy tokenizer bit slices and invariants
    on ``HandFlag`` stay unchanged.
    """

    ORB_LETHAL_FIRST_STEP = 1 << 4        # 16
    ORB_OVERFLOWS_DARK_NONLETHAL = 1 << 5 # 32
    ORB_PROTECTS_DARK = 1 << 6            # 64
    ORB_LOOP_SLOT0_UPGRADE = 1 << 7       # 128


N_KEYWORD_BITS: Final = 7  # CARDS.keyword_bits bit (k-1) = CardKeyword k, k = 1..7


class VarFlag(IntFlag):
    JUST_UPGRADED = 1 << 0
    LOCSTRING = 1 << 1
    ENCHANTMENT = 1 << 2


class RelicFlag(IntFlag):
    USED_UP = 1 << 0
    WAX = 1 << 1
    MELTED = 1 << 2
    TRIGGER_ARMED = 1 << 3  # CONTRACT_INPUT_1129.md Item #3: 7 untracked owned relics trigger-armed bit


class PotionFlag(IntFlag):
    USABLE = 1 << 0
    DISCARDABLE = 1 << 1
    QUEUED = 1 << 2


class IntentFlag(IntFlag):
    HAS_TIP = 1 << 0


class MapNodeFlag(IntFlag):
    QUEST = 1 << 0
    BOSS = 1 << 1
    SECOND_BOSS = 1 << 2
    START = 1 << 3
    VOTE_SEAT0 = 1 << 4
    VOTE_SEAT1 = 1 << 5
    VOTE_SEAT2 = 1 << 6
    VOTE_SEAT3 = 1 << 7


class OptionFlag(IntFlag):
    LOCKED = 1 << 0
    LETHAL = 1 << 1
    ON_SALE = 1 << 2
    STOCKED = 1 << 3
    AFFORDABLE = 1 << 4
    IS_PROCEED = 1 << 5
    WAS_CHOSEN = 1 << 6
    VOTE_SEAT0 = 1 << 7  # H5 treasure/shared-event votes; ignored by the Stage A decoder
    VOTE_SEAT1 = 1 << 8
    VOTE_SEAT2 = 1 << 9
    VOTE_SEAT3 = 1 << 10


class SeatStatus(IntFlag):
    PROCEEDED = 1 << 0
    VOTED_MAP = 1 << 1
    ACT_READY = 1 << 2
    VOTED_SHARED_EVENT = 1 << 3
    VOTED_TREASURE = 1 << 4
    REST_DONE = 1 << 5


# --------------------------------------------------------------------------- tables and columns


class Table(IntEnum):
    """Table ids (A.7); also the order of tables in the directory and data area."""

    SEATS = 0
    CARDS = 1
    VARS = 2
    CREATURES = 3
    POWERS = 4
    INTENTS = 5
    RELICS = 6
    POTIONS = 7
    ORBS = 8
    ARROWS = 9
    MAP_NODES = 10
    MAP_EDGES = 11
    OPTIONS = 12
    REFS = 13
    CELLS = 14
    ACTIONS = 15


class SeatCol(IntEnum):
    SEAT = 0
    CHARACTER_ID = 1
    CREATURE_ROW = 2
    PRIVATE_VISIBLE = 3
    ALIVE = 4
    HP = 5
    MAX_HP = 6
    BLOCK = 7
    GOLD = 8
    POTION_SLOTS = 9
    ENERGY = 10
    MAX_ENERGY = 11
    STARS = 12
    ORB_CAPACITY = 13
    HAND_COUNT = 14
    DRAW_COUNT = 15
    DISCARD_COUNT = 16
    EXHAUST_COUNT = 17
    DECK_COUNT = 18
    READY_TO_END_TURN = 19
    TURN_NUMBER = 20
    ARROW_SLOTS = 21
    ARROWS_AVAILABLE = 22
    MELODY_BITS = 23
    CARDS_PLAYED_TURN = 24
    ATTACKS_PLAYED_TURN = 25
    SKILLS_PLAYED_TURN = 26
    POWERS_PLAYED_TURN = 27
    CARDS_DRAWN_TURN = 28
    ENERGY_SPENT_TURN = 29
    STARS_GAINED_TURN = 30
    HP_LOSS_EVENTS_COMBAT = 31


class CardCol(IntEnum):
    ZONE = 0
    SEAT = 1
    POS = 2
    COUNT = 3
    CARD_ID = 4
    UPGRADE_LEVEL = 5
    ENERGY_COST = 6
    COST_FLAGS = 7
    ENERGY_COST_COLOR = 8
    STAR_COST = 9
    STAR_COST_COLOR = 10
    KEYWORD_BITS = 11
    ENCHANT_ID = 12
    ENCHANT_AMOUNT = 13
    ENCHANT_STATUS = 14
    AFFLICTION_ID = 15
    AFFLICTION_AMOUNT = 16
    REPLAY_COUNT = 17
    HAND_FLAGS = 18
    UNPLAYABLE_REASON = 19
    VAR_OFF = 20
    VAR_CNT = 21
    LINK_ROW = 22
    AUX = 23
    SEL_COUNT = 24


class VarCol(IntEnum):
    OWNER_TABLE = 0
    OWNER_ROW = 1
    TARGET_ROW = 2
    VAR_ID = 3
    SHOWN = 4
    BASE = 5
    ENCHANTED = 6
    FLAGS = 7


class CreatureCol(IntEnum):
    KIND = 0
    SEAT = 1
    POS = 2
    MODEL_ID = 3
    HP = 4
    MAX_HP = 5
    HP_DISPLAY = 6
    BLOCK = 7
    ALIVE = 8
    HITTABLE = 9
    SLOT_ID = 10
    POWER_OFF = 11
    POWER_CNT = 12
    INTENT_OFF = 13
    INTENT_CNT = 14
    POISON_NEXT_TURN = 15


class PowerCol(IntEnum):
    OWNER_ROW = 0
    POWER_ID = 1
    AMOUNT = 2
    STACK_TYPE = 3
    TYPE_NOW = 4
    APPLIER_ROW = 5
    VISIBLE_MASK = 6
    VAR_OFF = 7
    VAR_CNT = 8
    ORDER = 9


class IntentCol(IntEnum):
    OWNER_ROW = 0
    IDX = 1
    INTENT_TYPE = 2
    HITS = 3
    CARD_COUNT = 4
    DMG_SEAT0 = 5
    DMG_SEAT1 = 6
    DMG_SEAT2 = 7
    DMG_SEAT3 = 8
    FLAGS = 9


class RelicCol(IntEnum):
    SEAT = 0
    ZONE = 1
    POS = 2
    RELIC_ID = 3
    COUNTER = 4
    STATUS = 5
    FLAGS = 6
    VAR_OFF = 7
    VAR_CNT = 8


class PotionCol(IntEnum):
    SEAT = 0
    ZONE = 1
    SLOT = 2
    POTION_ID = 3
    FLAGS = 4
    VAR_OFF = 5
    VAR_CNT = 6


class OrbCol(IntEnum):
    SEAT = 0
    POS = 1
    ORB_ID = 2
    PASSIVE = 3
    EVOKE = 4


class ArrowCol(IntEnum):
    SEAT = 0
    SLOT = 1
    STATUS = 2


class MapNodeCol(IntEnum):
    ROW = 0
    COL = 1
    POINT_TYPE = 2
    STATE = 3
    RESOLVED_ROOM = 4
    FLAGS = 5


class MapEdgeCol(IntEnum):
    FROM_NODE_ROW = 0
    TO_NODE_ROW = 1


class OptionCol(IntEnum):
    KIND = 0
    SEAT = 1
    POS = 2
    KEY_ID = 3
    FLAGS = 4
    PRICE = 5
    AMOUNT = 6
    REF_TABLE = 7
    REF_ROW = 8
    GROUP = 9
    VAR_OFF = 10
    VAR_CNT = 11
    REF_OFF = 12
    REF_CNT = 13


class RefCol(IntEnum):
    OWNER_TABLE = 0
    OWNER_ROW = 1
    CATEGORY = 2
    VOCAB_ID = 3
    ENT_TABLE = 4
    ENT_ROW = 5


class CellCol(IntEnum):
    X = 0
    Y = 1
    HIDDEN = 2
    ITEM_TYPE = 3
    ITEM_GOOD = 4
    ITEM_IDX = 5


class ActionCol(IntEnum):
    VERB = 0
    SEAT = 1
    SRC_TABLE = 2
    SRC_ROW = 3
    TGT_ROW = 4
    AUX = 5
    FLAGS = 6


COLUMNS: Final[tuple[type[IntEnum], ...]] = (
    SeatCol,
    CardCol,
    VarCol,
    CreatureCol,
    PowerCol,
    IntentCol,
    RelicCol,
    PotionCol,
    OrbCol,
    ArrowCol,
    MapNodeCol,
    MapEdgeCol,
    OptionCol,
    RefCol,
    CellCol,
    ActionCol,
)
"""Column enum per table, indexed by table id."""

N_COLS: Final[tuple[int, ...]] = tuple(len(c) for c in COLUMNS)

COLUMN_INDEX: Final[Mapping[Table, Mapping[str, int]]] = {
    Table(t): {m.name.lower(): int(m) for m in cols} for t, cols in enumerate(COLUMNS)
}
"""table -> lower-case column name -> column index (names as in the schema document)."""

MAX_ROWS: Final[tuple[int, ...]] = (4, 1024, 4096, 32, 256, 64, 160, 48, 40, 16, 96, 192, 256, 256, 121, 1024)
"""v1 hard row caps per table (schema 11); exceeding them sets FrameFlag.OVERFLOW."""

MAX_FRAME_BYTES: Final = DATA_OFFSET + WORD * sum(r * c for r, c in zip(MAX_ROWS, N_COLS))


# --------------------------------------------------------------------------- extension table FORECAST (X1)
# notes/forecast/contract.md 2.2-2.3: with ResetFlag.FORECAST the frame carries N_TABLES = 17 and one more
# 5-word directory entry at X0 (the end of the v1 data), followed by the FORECAST data. Table / N_TABLES /
# COLUMNS / MAX_ROWS above stay the 16 v1 tables.


class ForecastCol(IntEnum):
    OWNER_ROW = 0
    IDX = 1
    INTENT_TYPE = 2
    HITS = 3
    CARD_COUNT = 4
    DMG_SEAT0 = 5
    DMG_SEAT1 = 6
    DMG_SEAT2 = 7
    DMG_SEAT3 = 8
    FLAGS = 9
    AHEAD = 10
    CAND = 11
    N_CAND = 12
    CLASS = 13
    PROB = 14
    MOVE_ORD = 15
    SHOWN_ORD = 16


class ForecastFlag(IntFlag):
    HAS_TIP = 1 << 0
    NO_INTENTS = 1 << 1
    SAME_AS_SHOWN = 1 << 2


class ForecastClass(IntEnum):
    FIXED = 0
    CONDITIONAL = 1
    RANDOM = 2
    UNKNOWN = 3


FORECAST_TABLE: Final = 16
FORECAST_N_COLS: Final = len(ForecastCol)
FORECAST_MAX_ROWS: Final = 256
FORECAST_MAX_CAND: Final = 6
FORECAST_PROB_ONE: Final = 10000
N_TABLES_FORECAST: Final = N_TABLES + 1
# The trailer: one directory entry + the FORECAST data.
FORECAST_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * FORECAST_MAX_ROWS * FORECAST_N_COLS
MAX_FRAME_BYTES_FORECAST: Final = MAX_FRAME_BYTES + FORECAST_MAX_BYTES

# --------------------------------------------------------------------------- extension tables TURN / FOE / ROUTE
# notes/calc/contract.md 2.2-2.3: with ResetFlag.CALC three more 5-word directory entries + data follow the v1
# data and the FORECAST trailer (if that flag is also set), in table-id order 17, 18, 19.


class TurnCol(IntEnum):
    OWNER_ROW = 0
    HP = 1
    BLOCK = 2
    INCOMING = 3
    END_BLOCK = 4
    END_DMG = 5
    END_LOSS = 6
    HP_LOSS_NOW = 7
    BLOCK_REACHABLE = 8
    HP_LOSS_MIN = 9
    FLAGS = 10


class TurnFlag(IntFlag):
    LETHAL_NOW = 1 << 0
    LETHAL_UNAVOIDABLE = 1 << 1
    UNKNOWN_INCOMING = 1 << 2
    REDUCED = 1 << 3
    CAPPED = 1 << 4
    YAH_POWER_ARMED = 1 << 5  # [CALC6R5] YahPower not yet triggered this turn


class FoeCol(IntEnum):
    OWNER_ROW = 0
    TO_KILL = 1
    DMG_REACHABLE = 2
    INCOMING_FROM = 3
    FLAGS = 4


class FoeFlag(IntFlag):
    KILL = 1 << 0
    GUARDED = 1 << 1
    HP_HIDDEN = 1 << 2
    CAPPED = 1 << 3
    UNHITTABLE = 1 << 4


class RouteCol(IntEnum):
    OWNER_ROW = 0
    ROWS_TO_BOSS = 1
    REST_DIST = 2
    SHOP_DIST = 3
    ELITES_TO_REST = 4
    FIGHTS_TO_REST = 5
    ELITES_TO_BOSS = 6
    FIGHTS_TO_BOSS = 7
    N_REST = 8
    N_SHOP = 9
    N_ELITE = 10
    N_UNKNOWN = 11


TURN_TABLE: Final = 17
FOE_TABLE: Final = 18
ROUTE_TABLE: Final = 19
CALC_TABLES: Final = (TURN_TABLE, FOE_TABLE, ROUTE_TABLE)
TURN_N_COLS: Final = len(TurnCol)
FOE_N_COLS: Final = len(FoeCol)
ROUTE_N_COLS: Final = len(RouteCol)
CALC_N_COLS: Final = (TURN_N_COLS, FOE_N_COLS, ROUTE_N_COLS)
TURN_MAX_ROWS: Final = 4
FOE_MAX_ROWS: Final = 32
ROUTE_MAX_ROWS: Final = 96
CALC_MAX_ROWS: Final = (TURN_MAX_ROWS, FOE_MAX_ROWS, ROUTE_MAX_ROWS)
CALC_MAX_ITEMS: Final = 12
N_TABLES_CALC_EXTRA: Final = 3  # header N_TABLES = 16 + [forecast] + 3 * [calc]
CALC_MAX_BYTES: Final = len(CALC_TABLES) * DIR_STRIDE * WORD + WORD * sum(
    r * c for r, c in zip(CALC_MAX_ROWS, CALC_N_COLS))
MAX_FRAME_BYTES_CALC: Final = MAX_FRAME_BYTES_FORECAST + CALC_MAX_BYTES  # the read limit with both trailers


def n_tables_for(forecast: bool, calc: bool, hidden: bool = False, structured_obs: bool = False,
                 public_inputs_v2: bool = False, calc5_inputs: bool = False,
                 calc6_inputs: bool = False, calc6r6_inputs: bool = False) -> int:
    """Header N_TABLES of a frame carrying the FORECAST / calc / STRUCT_REF / PUB_V2 / CALC5 / CALC6 / CALC6R6 / HDRAW trailers
    (notes/calc/contract.md 2.2, notes/critic/contract.md 1.3, STRUCTURED_OBS_CONTRACT.md, CONTRACT_INPUT_1129.md,
    calc5_build_and_gate_report.md, calc6_build_and_gate_report.md)."""
    return (N_TABLES + int(forecast) + N_TABLES_CALC_EXTRA * int(calc) + int(structured_obs)
            + N_TABLES_PUB_V2_EXTRA * int(public_inputs_v2) + N_TABLES_CALC5_EXTRA * int(calc5_inputs)
            + N_TABLES_CALC6_EXTRA * int(calc6_inputs) + N_TABLES_CALC6R6_EXTRA * int(calc6r6_inputs)
            + int(hidden))


# --------------------------------------------------------------------------- extension table HDRAW (hidden)
# notes/critic/contract.md 1.3: with ResetFlag.HIDDEN one more 5-word directory entry + data follow the calc tables
# (table-id order 16, 17-19, 20). Training only: the draw pile of every visible seat in draw order.


class HDrawCol(IntEnum):
    SEAT = 0  # seat of the pile (0..3)
    POS = 1  # index in the draw pile; 0 = the next card drawn
    OWNER_ROW = 2  # the CARDS row (ZONE = DRAW, SEAT = this seat) encoding this card instance


HDRAW_TABLE: Final = 20
HDRAW_N_COLS: Final = len(HDrawCol)
HDRAW_MAX_ROWS: Final = 1024  # the CARDS cap
# The trailer: one directory entry + the HDRAW data (the contract's "MAX_FRAME_BYTES_HIDDEN = 12,308").
HDRAW_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * HDRAW_MAX_ROWS * HDRAW_N_COLS
MAX_FRAME_BYTES_HIDDEN: Final = MAX_FRAME_BYTES_CALC + HDRAW_MAX_BYTES  # the read limit with every trailer

# --------------------------------------------------------------------------- extension table STRUCT_REF (Table 20)
# STRUCTURED_OBS_CONTRACT.md: with ResetFlag.STRUCTURED_REFS (1 << 12), appended after FORECAST and TURN/FOE/ROUTE
# (and before training-only HDRAW if both are present), distinguished from HDRAW by n_cols == 7 vs 3.


class StructRefCol(IntEnum):
    OWNER_TABLE = 0
    OWNER_ROW = 1
    ROLE = 2
    VOCAB_ID = 3
    UPGRADE_LEVEL = 4
    ENCHANT_ID = 5
    COUNT = 6


class StructRefRole(IntEnum):
    OPTION_CARD_TYPE = 1
    OPTION_CHARACTER = 2
    RELIC_CHARACTER = 3
    POWER_CARD = 4
    RELIC_STORED_CARD = 5
    EVENT_LOSE_RELIC = 6
    EVENT_GAIN_RELIC = 7


STRUCT_REF_TABLE: Final = 20
STRUCT_REF_N_COLS: Final = len(StructRefCol)
STRUCT_REF_MAX_ROWS: Final = 128
STRUCT_REF_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * STRUCT_REF_MAX_ROWS * STRUCT_REF_N_COLS
MAX_FRAME_BYTES_STRUCT_REF: Final = MAX_FRAME_BYTES_HIDDEN + STRUCT_REF_MAX_BYTES

# --------------------------------------------------------------------------- extension tables PUB_RUN / PUB_CARD_META / PUB_FOE_PASSIVE / PUB_CARD_ROW_EXTRA (Tables 21-24)
# CONTRACT_INPUT_1129.md (Amended 16:12 JST): with ResetFlag.PUBLIC_INPUTS_V2 (1 << 13), appended after STRUCT_REF
# (if present) and before training-only HDRAW (if present).


class PubRunCol(IntEnum):
    REMOVALS_USED = 0
    NEXT_REMOVAL_PRICE = 1
    ACT_NORMAL_VISITED = 2
    ACT_ELITE_VISITED = 3
    ACT_WEAK_POOL_LEN = 4
    LAST_NORMAL_ENCOUNTER = 5
    LAST_ELITE_ENCOUNTER = 6
    UNK_PROB_MONSTER = 7
    UNK_PROB_ELITE = 8
    UNK_PROB_TREASURE = 9
    UNK_PROB_SHOP = 10
    UNK_PROB_EVENT = 11


class PubCardMetaCol(IntEnum):
    OWNER_TABLE = 0
    OWNER_ROW = 1
    ROLE = 2
    CARD_ID = 3
    UPGRADE_LEVEL = 4
    ENCHANT_ID = 5
    ENCHANT_AMOUNT = 6
    ENERGY_COST = 7
    BASE_DAMAGE = 8
    BASE_BLOCK = 9
    REPLAY_COUNT = 10
    FLAGS = 11
    COUNT = 12


class PubCardMetaRole(IntEnum):
    HISTORY_COURSE_ATTACK = 1
    POWER_STOLEN_CARD = 2
    POWER_NIGHTMARE_CARD = 3
    RELIC_STORED_CARD = 4


class PubCardMetaFlag(IntFlag):
    COSTS_X = 1 << 0
    STAR_X = 1 << 1
    ENCHANT_SHOW_AMOUNT = 1 << 2
    IS_AUTO_PLAY = 1 << 3
    HAS_EXHAUST = 1 << 4


class PubFoePassiveCol(IntEnum):
    OWNER_ROW = 0
    END_TURN_PASSIVE_DMG = 1
    NEXT_TURN_START_DMG = 2
    STUCK_ARROWS = 3
    FLAGS = 4


class PubFoePassiveFlag(IntFlag):
    END_TURN_CAN_KILL = 1 << 0
    NEXT_TURN_CAN_KILL = 1 << 1
    HAS_RANDOM_END_TURN_PASSIVE = 1 << 2
    DIES_BEFORE_ENEMY_ACTS_NOW = 1 << 3
    DIES_AFTER_ENEMY_ACTS_NOW = 1 << 4
    KILL_BEFORE_ENEMY_ACTS_REACHABLE = 1 << 5
    KILL_AFTER_ENEMY_ACTS_ONLY_REACHABLE = 1 << 6


class PubCardRowExtraCol(IntEnum):
    OWNER_CARD_ROW = 0
    RETURNS_NEXT_TURN_COUNT = 1
    MAD_SCIENCE_CARD_TYPE = 2
    MAD_SCIENCE_RIDER = 3
    VARIANT_COUNT = 4
    FLAGS = 5


class PubCardRowExtraFlag(IntFlag):
    IS_MAD_SCIENCE = 1 << 0
    HAS_RETURNS_NEXT_TURN = 1 << 1


class PubMapNodeOddsCol(IntEnum):
    OWNER_MAP_NODE_ROW = 0
    PROB_MONSTER = 1
    PROB_ELITE = 2
    PROB_TREASURE = 3
    PROB_SHOP = 4
    PROB_EVENT = 5
    FLAGS = 6


class PubMapNodeOddsFlag(IntFlag):
    BLACKLIST_SHOP = 1 << 0
    BLACKLIST_MONSTER = 1 << 1
    BLACKLIST_ELITE = 1 << 2
    BLACKLIST_TREASURE = 1 << 3
    WINGED_REACHABLE = 1 << 4


class PubParentMenuCol(IntEnum):
    PARENT_KIND = 0
    ITEM_KIND = 1
    VOCAB_CAT = 2
    VOCAB_ID = 3
    PRICE = 4
    AMOUNT = 5
    FLAGS = 6
    SLOT_POS = 7


class PubParentMenuItemKind(IntEnum):
    REWARD_RELIC = 1
    REWARD_CARD_PACK = 2
    REWARD_POTION = 3
    REWARD_GOLD = 4
    SHOP_CARD = 5
    SHOP_RELIC = 6
    SHOP_POTION = 7
    SHOP_REMOVAL = 8
    REST_OPTION = 9


class PubParentMenuVocabCat(IntEnum):
    NONE = 0
    CARD = 1
    RELIC = 2
    POTION = 3
    REST_OPTION = 4


class PubParentMenuFlag(IntFlag):
    AFFORDABLE = 1 << 0
    ON_SALE = 1 << 1
    ENABLED = 1 << 2
    PENDING = 1 << 3


PUB_RUN_TABLE: Final = 21
PUB_CARD_META_TABLE: Final = 22
PUB_FOE_PASSIVE_TABLE: Final = 23
PUB_CARD_ROW_EXTRA_TABLE: Final = 24
PUB_MAP_NODE_ODDS_TABLE: Final = 25
PUB_PARENT_MENU_TABLE: Final = 26
PUB_V2_TABLES: Final = (
    PUB_RUN_TABLE,
    PUB_CARD_META_TABLE,
    PUB_FOE_PASSIVE_TABLE,
    PUB_CARD_ROW_EXTRA_TABLE,
    PUB_MAP_NODE_ODDS_TABLE,
    PUB_PARENT_MENU_TABLE,
)
PUB_RUN_N_COLS: Final = len(PubRunCol)
PUB_CARD_META_N_COLS: Final = len(PubCardMetaCol)
PUB_FOE_PASSIVE_N_COLS: Final = len(PubFoePassiveCol)
PUB_CARD_ROW_EXTRA_N_COLS: Final = len(PubCardRowExtraCol)
PUB_MAP_NODE_ODDS_N_COLS: Final = len(PubMapNodeOddsCol)
PUB_PARENT_MENU_N_COLS: Final = len(PubParentMenuCol)
PUB_V2_N_COLS: Final = (
    PUB_RUN_N_COLS,
    PUB_CARD_META_N_COLS,
    PUB_FOE_PASSIVE_N_COLS,
    PUB_CARD_ROW_EXTRA_N_COLS,
    PUB_MAP_NODE_ODDS_N_COLS,
    PUB_PARENT_MENU_N_COLS,
)
PUB_RUN_MAX_ROWS: Final = 1
PUB_CARD_META_MAX_ROWS: Final = 128
PUB_FOE_PASSIVE_MAX_ROWS: Final = 32
PUB_CARD_ROW_EXTRA_MAX_ROWS: Final = 128
PUB_MAP_NODE_ODDS_MAX_ROWS: Final = 96
PUB_PARENT_MENU_MAX_ROWS: Final = 64
PUB_V2_MAX_ROWS: Final = (
    PUB_RUN_MAX_ROWS,
    PUB_CARD_META_MAX_ROWS,
    PUB_FOE_PASSIVE_MAX_ROWS,
    PUB_CARD_ROW_EXTRA_MAX_ROWS,
    PUB_MAP_NODE_ODDS_MAX_ROWS,
    PUB_PARENT_MENU_MAX_ROWS,
)
N_TABLES_PUB_V2_EXTRA: Final = 6
PUB_RUN_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * PUB_RUN_MAX_ROWS * PUB_RUN_N_COLS
PUB_CARD_META_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * PUB_CARD_META_MAX_ROWS * PUB_CARD_META_N_COLS
PUB_FOE_PASSIVE_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * PUB_FOE_PASSIVE_MAX_ROWS * PUB_FOE_PASSIVE_N_COLS
PUB_CARD_ROW_EXTRA_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * PUB_CARD_ROW_EXTRA_MAX_ROWS * PUB_CARD_ROW_EXTRA_N_COLS
PUB_MAP_NODE_ODDS_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * PUB_MAP_NODE_ODDS_MAX_ROWS * PUB_MAP_NODE_ODDS_N_COLS
PUB_PARENT_MENU_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * PUB_PARENT_MENU_MAX_ROWS * PUB_PARENT_MENU_N_COLS
PUB_V2_MAX_BYTES: Final = (
    PUB_RUN_MAX_BYTES
    + PUB_CARD_META_MAX_BYTES
    + PUB_FOE_PASSIVE_MAX_BYTES
    + PUB_CARD_ROW_EXTRA_MAX_BYTES
    + PUB_MAP_NODE_ODDS_MAX_BYTES
    + PUB_PARENT_MENU_MAX_BYTES
)
MAX_FRAME_BYTES_PUBLIC_V2: Final = MAX_FRAME_BYTES_STRUCT_REF + PUB_V2_MAX_BYTES

# --------------------------------------------------------------------------- extension tables POT_CALC / CARD_X_CALC / FOE_CALC5 (Tables 27-29)
# calc5_build_and_gate_report.md: with ResetFlag.CALC5_TRUTH (1 << 25), appended after PUB_PARENT_MENU (Table 26)
# and before training-only HDRAW (if present), in table-id order 27, 28, 29.


class PotCalcCol(IntEnum):
    OWNER_POTION_ROW = 0
    BEST_TARGET_ROW = 1
    DMG_SINGLE = 2
    DMG_AOE = 3
    BLOCK_GAIN = 4
    HEAL_GAIN = 5
    ENERGY_GAIN = 6
    DRAW_GAIN = 7
    VULN_AMT = 8
    WEAK_AMT = 9
    STR_GAIN = 10
    DEX_GAIN = 11
    POISON_AMT = 12
    AUX_AMT = 13
    HP_LOSS_MIN_WITH_POT = 14
    FOE_KILLS_WITH_POT = 15
    FLAGS = 16


class PotCalcFlag(IntFlag):
    USABLE = 1 << 0
    DIRECT_KILL = 1 << 1
    LETHAL_ENABLING = 1 << 2
    KILLS_ATTACKER = 1 << 3
    SAVES_LETHAL = 1 << 4
    REDUCES_HP_LOSS = 1 << 5
    BLOCKED_BY_ARTIFACT = 1 << 6
    SELF_DAMAGING = 1 << 7
    HAS_RANDOM_OR_CHOICE = 1 << 8
    DETERMINISTIC_EXACT = 1 << 9
    GRANTS_INTANGIBLE = 1 << 10
    GRANTS_BUFFER = 1 << 11
    GRANTS_EXTRA_TURN = 1 << 12
    GRANTS_UTILITY_BUFF = 1 << 13
    IS_AUTOMATIC = 1 << 14
    KILLS_ALL_FOES = 1 << 15


POT_CALC_FLAG_VALID_MASK: Final = (1 << 16) - 1


class CardXCalcCol(IntEnum):
    OWNER_CARD_ROW = 0
    COST_SENTINEL = 1
    RAW_RESOURCE = 2
    EFFECTIVE_X = 3
    EFFECTIVE_HITS = 4
    BEST_FOE_ROW = 5
    TOTAL_DMG_BEST_FOE = 6
    FLAGS = 7


class CardXSentinel(IntEnum):
    ENERGY_X = -2
    STAR_X = -3


class CardXCalcFlag(IntFlag):
    IS_ENERGY_X = 1 << 0
    IS_STAR_X = 1 << 1
    IS_ZERO_EFFECT_X = 1 << 2
    IS_ZERO_EFFECT_RETAIN_OR_EXHAUST = 1 << 3
    HAS_CHEMICAL_X = 1 << 4
    HAS_PLUS_ONE_UPGRADE = 1 << 5
    IS_RETAIN = 1 << 6
    IS_EXHAUST = 1 << 7
    IS_HEAVENLY_DRILL_DOUBLED = 1 << 8
    CAN_KILL_BEST_FOE = 1 << 9
    IS_PLAYABLE = 1 << 10


CARD_X_CALC_FLAG_VALID_MASK: Final = (1 << 11) - 1


class FoeCalc5Col(IntEnum):
    OWNER_ROW = 0
    SLIPPERY_AMT = 1
    MAX_HITS_REACHABLE = 2
    HP_DMG_REACHABLE = 3
    POST_SLIP_POISON_DMG = 4
    EXPLOSIVE_DMG = 5
    EXPLOSIVE_SELF_LOSS_NOW = 6
    EXPLOSIVE_SELF_LOSS_MIN = 7
    DEATH_BLOW_DMG = 8
    COUNTDOWN_TURNS = 9
    FLAGS = 10


class FoeCalc5Flag(IntFlag):
    HAS_SLIPPERY = 1 << 0
    CAN_STRIP_ALL_SLIPPERY = 1 << 1
    HAS_EXPLOSIVE = 1 << 2
    DIRECT_KILL_LETHAL_NOW = 1 << 3
    DIRECT_KILL_LETHAL_EVEN_MAX_BLOCK = 1 << 4
    DIRECT_KILL_DEALS_HP_LOSS = 1 << 5
    IS_DEATH_BLOW_INTENT = 1 << 6
    HAS_STEAM_ERUPTION = 1 << 7
    IS_SANDPIT_LETHAL_NEXT_TURN = 1 << 8
    CANCELS_MAGIC_BOMB_ON_KILL = 1 << 9
    EXPLOSIVE_KILLS_PLAYER_ON_TURN_END = 1 << 10


FOE_CALC5_FLAG_VALID_MASK: Final = (1 << 11) - 1

POT_CALC_TABLE: Final = 27
CARD_X_CALC_TABLE: Final = 28
FOE_CALC5_TABLE: Final = 29
CALC5_TABLES: Final = (POT_CALC_TABLE, CARD_X_CALC_TABLE, FOE_CALC5_TABLE)
POT_CALC_N_COLS: Final = len(PotCalcCol)
CARD_X_CALC_N_COLS: Final = len(CardXCalcCol)
FOE_CALC5_N_COLS: Final = len(FoeCalc5Col)
CALC5_N_COLS: Final = (POT_CALC_N_COLS, CARD_X_CALC_N_COLS, FOE_CALC5_N_COLS)
POT_CALC_MAX_ROWS: Final = 48
CARD_X_CALC_MAX_ROWS: Final = 64
FOE_CALC5_MAX_ROWS: Final = 32
CALC5_MAX_ROWS: Final = (POT_CALC_MAX_ROWS, CARD_X_CALC_MAX_ROWS, FOE_CALC5_MAX_ROWS)
N_TABLES_CALC5_EXTRA: Final = 3
POT_CALC_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * POT_CALC_MAX_ROWS * POT_CALC_N_COLS
CARD_X_CALC_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * CARD_X_CALC_MAX_ROWS * CARD_X_CALC_N_COLS
FOE_CALC5_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * FOE_CALC5_MAX_ROWS * FOE_CALC5_N_COLS
CALC5_MAX_BYTES: Final = POT_CALC_MAX_BYTES + CARD_X_CALC_MAX_BYTES + FOE_CALC5_MAX_BYTES
MAX_FRAME_BYTES_CALC5: Final = MAX_FRAME_BYTES_PUBLIC_V2 + CALC5_MAX_BYTES

# --------------------------------------------------------------------------- extension tables FOE_CALC6 / TURN_CALC6 (Tables 30-31)
# calc6_build_and_gate_report.md: with ResetFlag.CALC6_TRUTH (1 << 26), appended after FOE_CALC5 (Table 29)
# and before training-only HDRAW (if present), in table-id order 30, 31.


class FoeCalc6Col(IntEnum):
    OWNER_ROW = 0
    PHASE_KNOCKOUT_DMG = 1
    DMG_TO_KNOCKOUT_GAP = 2
    STUN_THRESHOLD_HP = 3
    HP_DMG_TO_STUN = 4
    STUN_DMG_DEFICIT = 5
    PLAYABLE_DOOM_AFTER_ARTIFACT = 6
    DOOM_GAP_AFTER_HAND = 7
    ARTIFACT_AMT = 8
    ORB_EVOKE_DMG_TO_FOE = 9
    BACKSTAB_INCOMING_NOW = 10
    BACKSTAB_INCOMING_FLIPPED = 11
    PARTNER_ENRAGE_STR = 12
    FLAGS = 13


class FoeCalc6Flag(IntFlag):
    CAN_KNOCKOUT_PHASE = 1 << 0
    WOULD_REVIVE_OR_PHASE = 1 << 1
    KNOCKOUT_CANCELS_ATTACK = 1 << 2
    IS_INVULNERABLE = 1 << 3
    HARDENED_SHELL_CAPPED = 1 << 4
    HAS_PAINFUL_STABS = 1 << 5
    HAS_NEMESIS = 1 << 6
    NEMESIS_NEXT_TURN_INTANGIBLE = 1 << 7
    HAS_STUN_THRESHOLD = 1 << 8
    CAN_TRIGGER_STUN_THIS_TURN = 1 << 9
    STUN_REMOVES_STRENGTH = 1 << 10
    DOOM_LETHAL_WITH_HAND = 1 << 11
    DOOM_LETHAL_BEFORE_ACT_WITH_HAND = 1 << 12
    ARTIFACT_BLOCKS_DOOM = 1 << 13
    IS_BACKSTABBING = 1 << 14
    PARTNER_DEATH_ENRAGES = 1 << 15


FOE_CALC6_FLAG_VALID_MASK: Final = (1 << 16) - 1


class TurnCalc6Col(IntEnum):
    OWNER_ROW = 0
    BOUND_IN_HAND = 1
    BOUND_PLAYABLE = 2
    BOUND_REMAINING = 3
    BEST_BOUND_BLOCK = 4
    BEST_BOUND_DMG = 5
    ORB_FRONT_KIND = 6
    ORB_FRONT_EVOKE_VAL = 7
    ORB_NET_FROST_BLOCK_REACHABLE = 8
    ORB_NET_PLASMA_ENERGY_REACHABLE = 9
    ORB_EVOKE_DMG_BEST_FOE = 10
    ORB_HP_LOSS_MIN = 11
    SUMMON_OSTY_HP_REACHABLE = 12
    SUMMON_HP_LOSS_MIN = 13
    UNPOWERED_INCOMING_DMG = 14
    SURROUNDED_FACING = 15
    FACE_FLIP_INCOMING_DELTA = 16
    HP_LOSS_NOW_IF_FACE_FLIPPED = 17
    HP_LOSS_MIN_IF_FACE_FLIPPED = 18
    FLAGS = 19


class OrbKind6(IntEnum):
    NONE = 0
    LIGHTNING = 1
    FROST = 2
    DARK = 3
    PLASMA = 4
    GLASS = 5


class SurroundedFacing6(IntEnum):
    NONE = 0
    RIGHT = 1
    LEFT = 2


class TurnCalc6Flag(IntFlag):
    HAS_CHAINS_OF_BINDING = 1 << 0
    BOUND_SLOT_OPEN = 1 << 1
    BOUND_LOCKED_OUT = 1 << 2
    BOUND_MULTIPLE_PLAYABLE = 1 << 3
    ORB_FULL_SLOTS = 1 << 4
    ORB_DARK_LETHAL_NOW = 1 << 5
    ORB_FROST_SAVES_LETHAL = 1 << 6
    ORB_FROST_REDUCES_HP_LOSS = 1 << 7
    ORB_EVOKE_KILLS_ANY_FOE = 1 << 8
    HAS_SUMMON_IN_HAND = 1 << 9
    SUMMON_SAVES_LETHAL = 1 << 10
    SUMMON_REDUCES_HP_LOSS = 1 << 11
    UNPOWERED_BYPASSES_OSTY = 1 << 12
    FACE_FLIP_REDUCES_DAMAGE = 1 << 13
    CAN_FLIP_FACING_WITH_HAND = 1 << 14


TURN_CALC6_FLAG_VALID_MASK: Final = (1 << 15) - 1

FOE_CALC6_TABLE: Final = 30
TURN_CALC6_TABLE: Final = 31
CALC6_TABLES: Final = (FOE_CALC6_TABLE, TURN_CALC6_TABLE)
FOE_CALC6_N_COLS: Final = len(FoeCalc6Col)
TURN_CALC6_N_COLS: Final = len(TurnCalc6Col)
CALC6_N_COLS: Final = (FOE_CALC6_N_COLS, TURN_CALC6_N_COLS)
FOE_CALC6_MAX_ROWS: Final = 32
TURN_CALC6_MAX_ROWS: Final = 4
CALC6_MAX_ROWS: Final = (FOE_CALC6_MAX_ROWS, TURN_CALC6_MAX_ROWS)
N_TABLES_CALC6_EXTRA: Final = 2
FOE_CALC6_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * FOE_CALC6_MAX_ROWS * FOE_CALC6_N_COLS
TURN_CALC6_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * TURN_CALC6_MAX_ROWS * TURN_CALC6_N_COLS
CALC6_MAX_BYTES: Final = FOE_CALC6_MAX_BYTES + TURN_CALC6_MAX_BYTES
MAX_FRAME_BYTES_CALC6: Final = MAX_FRAME_BYTES_CALC5 + CALC6_MAX_BYTES

# --------------------------------------------------------------------------- extension tables CALC6R6_RUN / FOE_CALC6R6 (Tables 32-33)
# With ResetFlag.CALC6R6_TRUTH (1 << 27), appended after TURN_CALC6 (Table 31) and before training-only HDRAW (if present).


class Calc6r6RunCol(IntEnum):
    ACT_ELITE_ALL_MASK = 0
    ACT_ELITE_BAG_MASK = 1
    NEXT_ELITE_DET_ID = 2
    ACT_WEAK_VISITED_MASK = 3
    ACT_STRONG_VISITED_MASK = 4
    ACT_WEAK_REM_COUNT = 5
    ACT_STRONG_REM_COUNT = 6
    POTION_REWARD_ODDS = 7
    PUBLIC_CARD_RARITY_OFFSET = 8
    ACT_EVENTS_VISITED_MASK = 9
    SHARED_EVENTS_MASK_LO = 10
    SHARED_EVENTS_MASK_HI = 11
    ACT_EVENTS_VISITED_CNT = 12
    ACT_EVENTS_REM_CNT = 13
    SHARED_EVENTS_VISITED_CNT = 14
    SHARED_EVENTS_REM_CNT = 15
    TENDER_BLOCK_DELTA = 16
    FLAGS = 17


class Calc6r6RunFlag(IntFlag):
    NEXT_ELITE_DETERMINISTIC = 1 << 0
    CARD_RARITY_MASKED = 1 << 1
    HAS_WHITE_BEAST_STATUE = 1 << 2
    HAS_SOZU = 1 << 3
    SCARCITY_ACTIVE = 1 << 4
    HAS_TENDER_POWER = 1 << 5
    TENDER_REDUCES_BLOCK = 1 << 6
    TENDER_BREAKS_SURVIVAL = 1 << 7
    HAS_ANY_FLUTTER_FOE = 1 << 8
    CAN_STUN_ANY_FLUTTER_FOE = 1 << 9
    CONDUCTORS_BATON_READY2 = 1 << 10


CALC6R6_RUN_FLAG_VALID_MASK: Final = (1 << 11) - 1
CALC6R6_CARD_RARITY_MASKED_SENTINEL: Final = -10000


class FoeCalc6r6Col(IntEnum):
    OWNER_ROW = 0
    FLUTTER_AMT = 1
    FLUTTER_HITS_REACHABLE = 2
    FLUTTER_HITS_DEFICIT = 3
    FLUTTER_POST_STUN_DMG = 4
    FLUTTER_CANCEL_INCOMING = 5
    TENDER_DMG_DELTA = 6
    FLAGS = 7


class FoeCalc6r6Flag(IntFlag):
    HAS_FLUTTER = 1 << 0
    CAN_STUN_FLUTTER_THIS_TURN = 1 << 1
    FLUTTER_STUN_KILLS = 1 << 2
    FLUTTER_STUN_SAVES_LETHAL = 1 << 3
    FLUTTER_STUN_REDUCES_HP_LOSS = 1 << 4
    HAS_TENDER = 1 << 5
    TENDER_REDUCES_DMG = 1 << 6
    TENDER_BREAKS_KILL = 1 << 7


FOE_CALC6R6_FLAG_VALID_MASK: Final = (1 << 8) - 1

CALC6R6_RUN_TABLE: Final = 32
FOE_CALC6R6_TABLE: Final = 33
CALC6R6_TABLES: Final = (CALC6R6_RUN_TABLE, FOE_CALC6R6_TABLE)
CALC6R6_RUN_N_COLS: Final = len(Calc6r6RunCol)
FOE_CALC6R6_N_COLS: Final = len(FoeCalc6r6Col)
CALC6R6_N_COLS: Final = (CALC6R6_RUN_N_COLS, FOE_CALC6R6_N_COLS)
CALC6R6_RUN_MAX_ROWS: Final = 1
FOE_CALC6R6_MAX_ROWS: Final = 32
CALC6R6_MAX_ROWS: Final = (CALC6R6_RUN_MAX_ROWS, FOE_CALC6R6_MAX_ROWS)
N_TABLES_CALC6R6_EXTRA: Final = 2
CALC6R6_RUN_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * CALC6R6_RUN_MAX_ROWS * CALC6R6_RUN_N_COLS
FOE_CALC6R6_MAX_BYTES: Final = DIR_STRIDE * WORD + WORD * FOE_CALC6R6_MAX_ROWS * FOE_CALC6R6_N_COLS
CALC6R6_MAX_BYTES: Final = CALC6R6_RUN_MAX_BYTES + FOE_CALC6R6_MAX_BYTES
MAX_FRAME_BYTES_CALC6R6: Final = MAX_FRAME_BYTES_CALC6 + CALC6R6_MAX_BYTES

# Actions canonical order key columns (schema 5.13).
ACTION_SORT_COLS: Final = (
    ActionCol.VERB,
    ActionCol.SEAT,
    ActionCol.SRC_TABLE,
    ActionCol.SRC_ROW,
    ActionCol.TGT_ROW,
    ActionCol.AUX,
)

# CARDS columns excluded from the multiset content key (schema 5.2.3).
CARD_KEY_EXCLUDED: Final = frozenset(
    {CardCol.POS, CardCol.COUNT, CardCol.VAR_OFF, CardCol.VAR_CNT, CardCol.LINK_ROW, CardCol.SEL_COUNT}
)
CARD_KEY_COLS: Final = tuple(c for c in CardCol if c not in CARD_KEY_EXCLUDED)
# VARS columns appended to the content key, in key order (schema 5.2.3).
VAR_KEY_COLS: Final = (
    VarCol.VAR_ID,
    VarCol.TARGET_ROW,
    VarCol.SHOWN,
    VarCol.BASE,
    VarCol.ENCHANTED,
    VarCol.FLAGS,
)


# --------------------------------------------------------------------------- relations


@dataclass(frozen=True)
class SliceSpec:
    """A CSR slice: owner rows carry (off, cnt) into a contiguous run of child rows."""

    owner: Table
    off_col: int
    cnt_col: int
    child: Table
    child_owner_row_col: int
    child_owner_table_col: int | None  # None when the child table has a single owner table


SLICES: Final[tuple[SliceSpec, ...]] = (
    SliceSpec(Table.CARDS, CardCol.VAR_OFF, CardCol.VAR_CNT, Table.VARS, VarCol.OWNER_ROW, VarCol.OWNER_TABLE),
    SliceSpec(Table.CREATURES, CreatureCol.POWER_OFF, CreatureCol.POWER_CNT, Table.POWERS, PowerCol.OWNER_ROW, None),
    SliceSpec(Table.CREATURES, CreatureCol.INTENT_OFF, CreatureCol.INTENT_CNT, Table.INTENTS, IntentCol.OWNER_ROW, None),
    SliceSpec(Table.POWERS, PowerCol.VAR_OFF, PowerCol.VAR_CNT, Table.VARS, VarCol.OWNER_ROW, VarCol.OWNER_TABLE),
    SliceSpec(Table.RELICS, RelicCol.VAR_OFF, RelicCol.VAR_CNT, Table.VARS, VarCol.OWNER_ROW, VarCol.OWNER_TABLE),
    SliceSpec(Table.POTIONS, PotionCol.VAR_OFF, PotionCol.VAR_CNT, Table.VARS, VarCol.OWNER_ROW, VarCol.OWNER_TABLE),
    SliceSpec(Table.OPTIONS, OptionCol.VAR_OFF, OptionCol.VAR_CNT, Table.VARS, VarCol.OWNER_ROW, VarCol.OWNER_TABLE),
    SliceSpec(Table.OPTIONS, OptionCol.REF_OFF, OptionCol.REF_CNT, Table.REFS, RefCol.OWNER_ROW, RefCol.OWNER_TABLE),
)

VAR_OWNER_TABLES: Final = frozenset(s.owner for s in SLICES if s.child == Table.VARS)

# Row pointers into a fixed table (-1 = null).
POINTERS: Final[Mapping[tuple[Table, int], Table]] = {
    (Table.SEATS, SeatCol.CREATURE_ROW): Table.CREATURES,
    (Table.CARDS, CardCol.LINK_ROW): Table.CARDS,
    (Table.VARS, VarCol.TARGET_ROW): Table.CREATURES,
    (Table.POWERS, PowerCol.OWNER_ROW): Table.CREATURES,
    (Table.POWERS, PowerCol.APPLIER_ROW): Table.CREATURES,
    (Table.INTENTS, IntentCol.OWNER_ROW): Table.CREATURES,
    (Table.MAP_EDGES, MapEdgeCol.FROM_NODE_ROW): Table.MAP_NODES,
    (Table.MAP_EDGES, MapEdgeCol.TO_NODE_ROW): Table.MAP_NODES,
    (Table.ACTIONS, ActionCol.TGT_ROW): Table.CREATURES,
}

# Row pointers whose target table is given by another column of the same row:
# (table, table_col, row_col). -1 in the table column = no reference.
DYNAMIC_POINTERS: Final[tuple[tuple[Table, int, int], ...]] = (
    (Table.VARS, VarCol.OWNER_TABLE, VarCol.OWNER_ROW),
    (Table.OPTIONS, OptionCol.REF_TABLE, OptionCol.REF_ROW),
    (Table.REFS, RefCol.OWNER_TABLE, RefCol.OWNER_ROW),
    (Table.REFS, RefCol.ENT_TABLE, RefCol.ENT_ROW),
    (Table.ACTIONS, ActionCol.SRC_TABLE, ActionCol.SRC_ROW),
)

# Columns holding vocab ids with a fixed category.
VOCAB_COLUMNS: Final[Mapping[tuple[Table, int], str]] = {
    (Table.SEATS, SeatCol.CHARACTER_ID): "character",
    (Table.CARDS, CardCol.CARD_ID): "card",
    (Table.CARDS, CardCol.ENERGY_COST_COLOR): "enum:CardCostColor",
    (Table.CARDS, CardCol.STAR_COST_COLOR): "enum:CardCostColor",
    (Table.CARDS, CardCol.ENCHANT_ID): "enchantment",
    (Table.CARDS, CardCol.ENCHANT_STATUS): "enum:EnchantmentStatus",
    (Table.CARDS, CardCol.AFFLICTION_ID): "affliction",
    (Table.VARS, VarCol.VAR_ID): "var_name",
    (Table.CREATURES, CreatureCol.HP_DISPLAY): "enum:HpDisplay",
    (Table.CREATURES, CreatureCol.SLOT_ID): "slot_name",
    (Table.POWERS, PowerCol.POWER_ID): "power",
    (Table.POWERS, PowerCol.STACK_TYPE): "enum:PowerStackType",
    (Table.POWERS, PowerCol.TYPE_NOW): "enum:PowerType",
    (Table.INTENTS, IntentCol.INTENT_TYPE): "enum:IntentType",
    (Table.RELICS, RelicCol.RELIC_ID): "relic",
    (Table.RELICS, RelicCol.STATUS): "enum:RelicStatus",
    (Table.POTIONS, PotionCol.POTION_ID): "potion",
    (Table.ORBS, OrbCol.ORB_ID): "orb",
    (Table.ARROWS, ArrowCol.STATUS): "enum:ArrowStatus",
    (Table.MAP_NODES, MapNodeCol.POINT_TYPE): "enum:MapPointType",
    (Table.MAP_NODES, MapNodeCol.RESOLVED_ROOM): "enum:RoomType",
    (Table.CELLS, CellCol.ITEM_TYPE): "enum:CrystalSphereItemType",
}

# Polymorphic vocab columns: category depends on a discriminator column.
CREATURE_MODEL_VOCAB: Final[Mapping[CreatureKind, str]] = {
    CreatureKind.PLAYER: "character",
    CreatureKind.PET: "monster",
    CreatureKind.ENEMY: "monster",
}
OPTION_KEY_VOCAB: Final[Mapping[OptionKind, str]] = {
    OptionKind.EVENT_OPTION: "event_option_key",
    OptionKind.REST_OPTION: "rest_option",
    OptionKind.REWARD_ITEM: "enum:RewardType",
    OptionKind.SHOP_ENTRY: "shop_section",
    OptionKind.CARD_REWARD_ALT: "card_reward_alt",
    OptionKind.CONFIRM_CHOICE: "confirm_key",
}
CARD_CHOICE_AUX_VOCAB: Final = "enum:PileType"  # CARDS.aux for CHOICE rows
CRYSTAL_ACTION_AUX_VOCAB: Final = "enum:CrystalSphereToolType"  # Stage A also embeds H5 MEND target seat here

# --------------------------------------------------------------------------- vocab categories (schema 12.1)

VOCAB_MODEL_CATEGORIES: Final = (
    "card", "relic", "potion", "power", "monster", "encounter", "event", "enchantment",
    "affliction", "orb", "act", "character", "modifier", "card_pool", "relic_pool", "potion_pool",
)
VOCAB_ENUM_CATEGORIES: Final = tuple(
    "enum:" + n
    for n in (
        "CardType", "CardRarity", "TargetType", "CardKeyword", "CardTag", "CardCostColor", "PileType",
        "UnplayableReason", "OrbEvokeType", "CardMultiplayerConstraint", "IntentType", "PowerType",
        "PowerStackType", "PowerInstanceType", "RelicRarity", "RelicStatus", "PotionRarity", "PotionUsage",
        "EnchantmentStatus", "HpDisplay", "CombatSide", "PlayerTurnPhase", "MapPointType", "MapPointState",
        "RoomType", "RewardType", "GameMode", "AscensionLevel", "ArrowStatus", "CrystalSphereItemType",
        "CrystalSphereToolType", "StaticHoverTip",
    )
)
VOCAB_STRING_CATEGORIES: Final = (
    "var_name", "event_option_key", "event_page", "rest_option", "card_reward_alt",
    "prompt_key", "confirm_key", "slot_name", "shop_section",
)
VOCAB_CATEGORIES: Final = VOCAB_MODEL_CATEGORIES + VOCAB_ENUM_CATEGORIES + VOCAB_STRING_CATEGORIES
VOCAB_PAD: Final = 0
VOCAB_UNK: Final = 1


# --------------------------------------------------------------------------- self-checks


class SchemaError(ValueError):
    """A frame does not conform to schema v1 (bad magic/version/directory ...)."""


def validate_directory(directory: Sequence[int], frame_bytes: int, flags: int) -> None:
    """Validate a flat table directory (16 x 5 ints) against the v1 constants.

    Checks: table ids in order; ``n_cols`` equal to the schema; ``n_rows`` within
    ``[0, MAX_ROWS]`` (``-1`` only for elided tables when ``FrameFlag.ELIDED`` is set);
    tables tightly packed in table-id order starting at ``DATA_OFFSET`` (an empty
    table's offset is the next free offset); data ending exactly at ``frame_bytes``.
    Raises ``SchemaError`` on the first violation.
    """
    if len(directory) != N_TABLES * DIR_STRIDE:
        raise SchemaError(f"directory has {len(directory)} words, expected {N_TABLES * DIR_STRIDE}")
    elided_ok = bool(flags & int(FrameFlag.ELIDED))  # int: avoids IntFlag.__rand__ on the hot path
    expect = DATA_OFFSET
    for t in range(N_TABLES):
        tid, n, c, off, _h = directory[t * DIR_STRIDE : t * DIR_STRIDE + DIR_STRIDE]
        if tid != t:
            raise SchemaError(f"directory entry {t} has table_id {tid}")
        if c != N_COLS[t]:
            raise SchemaError(f"table {Table(t).name}: n_cols {c} != {N_COLS[t]}")
        if n == -1:
            if not elided_ok:
                raise SchemaError(f"table {Table(t).name}: n_rows=-1 without ELIDED flag")
            if off != 0:
                raise SchemaError(f"table {Table(t).name}: elided table with byte_offset {off}")
            continue
        if not 0 <= n <= MAX_ROWS[t]:
            raise SchemaError(f"table {Table(t).name}: n_rows {n} outside [0, {MAX_ROWS[t]}]")
        if off != expect:
            raise SchemaError(f"table {Table(t).name}: byte_offset {off} != expected {expect}")
        expect += n * c * WORD
    if expect != frame_bytes:
        raise SchemaError(f"table data ends at {expect}, frame has {frame_bytes} bytes")


def _check_constants() -> None:
    assert len(COLUMNS) == N_TABLES == len(Table) == len(MAX_ROWS)
    for cols in COLUMNS:
        assert [int(m) for m in cols] == list(range(len(cols))), cols
    assert N_COLS == (32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7), N_COLS
    assert [int(m) for m in H] == list(range(HEADER_LEN))
    assert max(G) < GLOBAL_LEN
    assert DATA_OFFSET == 640
    assert [int(m) for m in ForecastCol] == list(range(17)) and FORECAST_N_COLS == 17
    assert FORECAST_MAX_BYTES == 17428
    assert CALC_N_COLS == (11, 5, 12) and CALC_MAX_BYTES == 5484
    assert HDRAW_N_COLS == 3 and HDRAW_MAX_BYTES == 12308 and HDRAW_TABLE == ROUTE_TABLE + 1
    assert [int(m) for m in StructRefCol] == list(range(7)) and STRUCT_REF_N_COLS == 7
    assert STRUCT_REF_TABLE == 20 and STRUCT_REF_MAX_ROWS == 128
    assert int(StructRefRole.EVENT_LOSE_RELIC) == 6 and int(StructRefRole.EVENT_GAIN_RELIC) == 7
    assert int(ResetFlag.CALC4_TRUTH) == (1 << 24) == int(RESET_FLAGS_CALC4_ALL)
    assert [int(m) for m in PubRunCol] == list(range(12)) and PUB_RUN_N_COLS == 12
    assert [int(m) for m in PubCardMetaCol] == list(range(13)) and PUB_CARD_META_N_COLS == 13
    assert [int(m) for m in PubFoePassiveCol] == list(range(5)) and PUB_FOE_PASSIVE_N_COLS == 5
    assert [int(m) for m in PubCardRowExtraCol] == list(range(6)) and PUB_CARD_ROW_EXTRA_N_COLS == 6
    assert [int(m) for m in PubMapNodeOddsCol] == list(range(7)) and PUB_MAP_NODE_ODDS_N_COLS == 7
    assert [int(m) for m in PubParentMenuCol] == list(range(8)) and PUB_PARENT_MENU_N_COLS == 8
    assert PUB_V2_TABLES == (21, 22, 23, 24, 25, 26) and PUB_V2_MAX_ROWS == (1, 128, 32, 128, 96, 64)
    assert (
        PUB_RUN_MAX_BYTES,
        PUB_CARD_META_MAX_BYTES,
        PUB_FOE_PASSIVE_MAX_BYTES,
        PUB_CARD_ROW_EXTRA_MAX_BYTES,
        PUB_MAP_NODE_ODDS_MAX_BYTES,
        PUB_PARENT_MENU_MAX_BYTES,
    ) == (68, 6676, 660, 3092, 2708, 2068)
    assert PUB_V2_MAX_BYTES == 15272
    assert int(G.ACT_DOMINION) == 62 and int(G.ACT_DOMINION_FLAGS) == 63
    assert int(ActDominion.NONE) == 0 and int(ActDominion.UNKNOWN) == 13 and len(ActDominion) == 14
    assert int(ResetFlag.CALC5_TRUTH) == (1 << 25) == 33554432 == int(RESET_FLAGS_CALC5_ALL)
    assert [int(m) for m in PotCalcCol] == list(range(17)) and POT_CALC_N_COLS == 17
    assert [int(m) for m in CardXCalcCol] == list(range(8)) and CARD_X_CALC_N_COLS == 8
    assert [int(m) for m in FoeCalc5Col] == list(range(11)) and FOE_CALC5_N_COLS == 11
    assert CALC5_TABLES == (27, 28, 29) and CALC5_N_COLS == (17, 8, 11) and CALC5_MAX_ROWS == (48, 64, 32)
    assert (POT_CALC_MAX_BYTES, CARD_X_CALC_MAX_BYTES, FOE_CALC5_MAX_BYTES) == (3284, 2068, 1428)
    assert CALC5_MAX_BYTES == 6780 and MAX_FRAME_BYTES_CALC5 == MAX_FRAME_BYTES_PUBLIC_V2 + 6780
    assert int(ResetFlag.CALC6_TRUTH) == (1 << 26) == 67108864 == int(RESET_FLAGS_CALC6_ALL)
    assert [int(m) for m in FoeCalc6Col] == list(range(14)) and FOE_CALC6_N_COLS == 14
    assert [int(m) for m in TurnCalc6Col] == list(range(20)) and TURN_CALC6_N_COLS == 20
    assert CALC6_TABLES == (30, 31) and CALC6_N_COLS == (14, 20) and CALC6_MAX_ROWS == (32, 4)
    assert (FOE_CALC6_MAX_BYTES, TURN_CALC6_MAX_BYTES) == (1812, 340)
    assert CALC6_MAX_BYTES == 2152 and MAX_FRAME_BYTES_CALC6 == MAX_FRAME_BYTES_CALC5 + 2152
    assert FOE_CALC6_FLAG_VALID_MASK == 0xFFFF and TURN_CALC6_FLAG_VALID_MASK == 0x7FFF
    assert int(ResetFlag.CALC6R6_TRUTH) == (1 << 27) == 134217728 == int(RESET_FLAGS_CALC6R6_ALL)
    assert [int(m) for m in Calc6r6RunCol] == list(range(18)) and CALC6R6_RUN_N_COLS == 18
    assert [int(m) for m in FoeCalc6r6Col] == list(range(8)) and FOE_CALC6R6_N_COLS == 8
    assert CALC6R6_TABLES == (32, 33) and CALC6R6_N_COLS == (18, 8) and CALC6R6_MAX_ROWS == (1, 32)
    assert (CALC6R6_RUN_MAX_BYTES, FOE_CALC6R6_MAX_BYTES) == (92, 1044)
    assert CALC6R6_MAX_BYTES == 1136 and MAX_FRAME_BYTES_CALC6R6 == MAX_FRAME_BYTES_CALC6 + 1136
    assert CALC6R6_RUN_FLAG_VALID_MASK == 0x7FF and FOE_CALC6R6_FLAG_VALID_MASK == 0xFF
    assert n_tables_for(True, True, False, True, True, True, True, True) == 34
    assert int(OrbKind6.NONE) == 0 and int(OrbKind6.GLASS) == 5 and len(OrbKind6) == 6
    assert int(SurroundedFacing6.NONE) == 0 and int(SurroundedFacing6.LEFT) == 2 and len(SurroundedFacing6) == 3
    assert max(int(f) for f in HandFlag) == (1 << 3)
    assert (
        int(Calc6HandFlag.ORB_LETHAL_FIRST_STEP) == 16
        and int(Calc6HandFlag.ORB_OVERFLOWS_DARK_NONLETHAL) == 32
        and int(Calc6HandFlag.ORB_PROTECTS_DARK) == 64
        and int(Calc6HandFlag.ORB_LOOP_SLOT0_UPGRADE) == 128
    )
    assert all(int(ForecastCol[c.name]) == int(c) for c in IntentCol)  # cols 0-9 mirror INTENTS
    assert len(set(VOCAB_CATEGORIES)) == len(VOCAB_CATEGORIES)
    for cat in (*VOCAB_COLUMNS.values(), *GLOBAL_VOCAB.values(), *CREATURE_MODEL_VOCAB.values(),
                *OPTION_KEY_VOCAB.values(), *REF_CATEGORY_VOCAB.values(), CARD_CHOICE_AUX_VOCAB,
                CRYSTAL_ACTION_AUX_VOCAB):
        assert cat in VOCAB_CATEGORIES, cat


_check_constants()
