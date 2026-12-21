// =========================================================================================================
//  obs-schema-v1 constants (notes/obs-schema-v1.md sections 3-8, 11 and appendix A, as amended by
//  notes/schema-errata-v1.md). Single source of truth on the C# side; mirrors py/spire/schema.py.
//  Values must never be renumbered (schema version bump instead).
// =========================================================================================================

namespace SpireHost.Obs.Schema;

public static class SchemaV1
{
    public const int Version = 1;
    public const int FrameMagic = 0x424F5053;   // "SPOB"
    public const int CommandMagic = 0x4D435053; // "SPCM"
    public const int HeaderLen = 16;
    public const int GlobalLen = 64;
    public const int NTables = 16;
    public const int DirStride = 5;
    public const int GlobalOffsetWords = HeaderLen;                         // 16
    public const int DirOffsetWords = HeaderLen + GlobalLen;                // 80
    public const int DataOffsetWords = DirOffsetWords + NTables * DirStride; // 160 (= byte 640)
    public const uint FnvOffsetBasis = 2166136261;
    public const uint FnvPrime = 16777619;

    /// <summary>Column count per table id (schema 3.3).</summary>
    public static readonly int[] NCols = { 32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7 };

    /// <summary>v1 hard row caps per table (schema 11). Exceeding one sets FrameFlag.Overflow.</summary>
    public static readonly int[] MaxRows = { 4, 1024, 4096, 32, 256, 64, 160, 48, 40, 16, 96, 192, 256, 256, 121, 1024 };

    public static readonly string[] TableNames =
    {
        "SEATS", "CARDS", "VARS", "CREATURES", "POWERS", "INTENTS", "RELICS", "POTIONS", "ORBS", "ARROWS",
        "MAP_NODES", "MAP_EDGES", "OPTIONS", "REFS", "CELLS", "ACTIONS",
    };

    public static int MaxFrameBytes
    {
        get
        {
            int words = DataOffsetWords;
            for (int t = 0; t < NTables; t++)
            {
                words += MaxRows[t] * NCols[t];
            }
            return words * 4;
        }
    }
}

public static class T
{
    public const int Seats = 0, Cards = 1, Vars = 2, Creatures = 3, Powers = 4, Intents = 5, Relics = 6, Potions = 7,
        Orbs = 8, Arrows = 9, MapNodes = 10, MapEdges = 11, Options = 12, Refs = 13, Cells = 14, Actions = 15;
}

/// <summary>Header word indices (schema 3.2).</summary>
public static class Hd
{
    public const int Magic = 0, SchemaVersion = 1, MsgType = 2, VocabHash = 3, CatalogHash = 4, EpisodeId = 5, StepId = 6,
        FrameBytes = 7, NTables = 8, GlobalLen = 9, Flags = 10, Result = 11, NActions = 12, AutoSteps = 13, HostUs = 14, Reserved = 15;
}

/// <summary>GLOBAL vector indices (schema 4; 44.. are errata-v1 additions in formerly reserved slots).</summary>
public static class Gl
{
    public const int Kind = 0, KindSub = 1, NSeats = 2, ViewMode = 3, ViewSeat = 4, ActingSeat = 5, Ascension = 6, GameMode = 7,
        ActIndex = 8, ActId = 9, ActFloor = 10, TotalFloor = 11, MapRows = 12, CurRow = 13, CurCol = 14, RoomType = 15,
        BossEncounter = 16, SecondBossEncounter = 17, AncientEvent = 18, InCombat = 19, CombatRound = 20, CombatSide = 21,
        PlayerPhase = 22, Reserved23 = 23, PromptKey = 24, PromptSourceCat = 25, PromptSourceId = 26, SelMin = 27, SelMax = 28,
        SelCount = 29, SelFlags = 30, EventId = 31, EventPageKey = 32, EventFlags = 33, RestFlags = 34, RewardFlags = 35,
        ShopFlags = 36, TreasurePhase = 37, CardRewardFlags = 38, BundleFlags = 39, ConfirmKey = 40, CrystalDivinations = 41,
        CrystalTool = 42, PlayersAlive = 43;

    // ---- errata-v1 additions (formerly reserved, all frames unless noted) ----

    /// <summary>Combats won in this run so far (public history: CombatManager.CombatWon).</summary>
    public const int CombatsWon = 44;

    /// <summary>Of those, in rooms of type Elite.</summary>
    public const int ElitesWon = 45;

    /// <summary>Of those, in rooms of type Boss.</summary>
    public const int BossesWon = 46;

    /// <summary>vocab enum:RoomType of the room of the most recent won combat; 0 = none yet.</summary>
    public const int LastWonRoomType = 47;

    /// <summary>TOTAL_FLOOR at which the most recent won combat happened; -1 = none yet.</summary>
    public const int LastWonTotalFloor = 48;

    /// <summary>TERMINAL only: <see cref="TerminalReason"/>; 0 in OBS frames.</summary>
    public const int TerminalReasonIdx = 49;

    /// <summary>TERMINAL with RESULT=ABORTED: SpireHost.Driver.AbortReason (int); else 0.</summary>
    public const int AbortReasonIdx = 50;

    /// <summary>TERMINAL only: policy decisions answered in the episode (= STEP_ID of the TERMINAL frame).</summary>
    public const int PolicyDecisionsIdx = 51;

    /// <summary>
    /// Erratum H5 (multi-seat frames only; 0 in every single-seat frame): GLOBAL[52 + s] = DecisionKind of the screen
    /// seat s has open (0 = none / waiting), GLOBAL[56 + s] = SpireHost.Driver.SeatStatus bits of seat s.
    /// </summary>
    public const int SeatScreen0 = 52, SeatStatus0 = 56;

    /// <summary>
    /// DeckEnchant CARD_SELECT prompts only (0 in all other frames): enchantment vocab id and amount (formerly reserved).
    /// </summary>
    public const int SelEnchantId = 60, SelEnchantAmount = 61;

    /// <summary>
    /// Calc5 (ResetFlag.Calc5Truth, bit 25) only (0 when Calc5Truth is OFF):
    /// GLOBAL[62] = active Dread Act Dominion canonical ID (<see cref="ActDominion"/>, 0 = None, 1..12 = known Dominions, 13 = Unknown),
    /// GLOBAL[63] = Dread Act Dominion flags bitmask (<see cref="ActDominionFlag"/>).
    /// </summary>
    public const int ActDominion = 62, ActDominionFlags = 63;

    /// <summary>ERROR frames only: the error code (also in global[0] per schema 7.3).</summary>
    public const int ErrorCode = 0;
}

/// <summary>GLOBAL[ACT_DOMINION] canonical Dread Act Dominion IDs (Calc5, bit 25; 0 when Calc5Truth is OFF or no Dominion active).</summary>
public static class ActDominion
{
    public const int None = 0;
    public const int Aeonglass = 1;
    public const int CeremonialBeast = 2;
    public const int Insatiable = 3;
    public const int KaiserCrab = 4;
    public const int Kin = 5;
    public const int KnowledgeDemon = 6;
    public const int LagavulinMatriarch = 7;
    public const int Queen = 8;
    public const int SoulFysh = 9;
    public const int TestSubject = 10;
    public const int Vantom = 11;
    public const int WaterfallGiant = 12;
    public const int Unknown = 13;
}

/// <summary>GLOBAL[ACT_DOMINION_FLAGS] bitmask (Calc5, bit 25; 0 when Calc5Truth is OFF).</summary>
public static class ActDominionFlag
{
    public const int IsDreadRun = 1 << 0;
    public const int ActiveInCombat = 1 << 1;
    public const int ActiveInRun = 1 << 2;
    public const int ClearedForBoss = 1 << 3;
    public const int IsEnemyBuffDominion = 1 << 4;
    public const int IsPlayerDebuffDominion = 1 << 5;
    public const int HasSlipperyDominion = 1 << 6;
    public const int HasExplosiveDominion = 1 << 7;
    public const int ValidMask = (1 << 8) - 1;
}

public static class MsgType
{
    public const int Obs = 1, Terminal = 2, Error = 3;
}

public static class Result
{
    public const int InProgress = 0, Win = 1, Loss = 2, Aborted = 3;
}

public static class ErrorCode
{
    public const int BadIndex = 1, StaleStep = 2, BadMessage = 3;
}

public static class CmdType
{
    public const int Reset = 1, Step = 2, Quit = 3;
}

/// <summary>GLOBAL[TERMINAL_REASON] (errata-v1).</summary>
public static class TerminalReason
{
    public const int None = 0, Win = 1, Death = 2, DecisionCap = 3, CombatTurnCap = 4, OtherTruncation = 5, Aborted = 6;
}

public static class Zone
{
    public const int None = 0, Hand = 1, Draw = 2, Discard = 3, Exhaust = 4, Play = 5, Deck = 6, Choice = 7, Offer = 8, Preview = 9;
}

public static class ItemZone
{
    public const int Owned = 1, Offer = 2;
}

public static class CreatureKind
{
    public const int Player = 1, Pet = 2, Enemy = 3;
}

public static class OptionKind
{
    public const int EventOption = 1, RestOption = 2, RewardItem = 3, ShopEntry = 4, CardRewardAlt = 5, TreasureRelic = 6, Bundle = 7, ConfirmChoice = 8;
}

/// <summary>REFS.category and GLOBAL[PROMPT_SOURCE_CAT] (errata-v1: the Python provisional numbering adopted).</summary>
public static class RefCategory
{
    public const int Unknown = 0, Card = 1, Relic = 2, Potion = 3, Power = 4, Enchantment = 5, Affliction = 6, Orb = 7, Monster = 8, Event = 9;
}

public static class MapNodeState
{
    public const int Normal = 0, Reachable = 1, Visited = 2, Current = 3;
}

public static class FrameFlag
{
    public const int Terminal = 1 << 0, Overflow = 1 << 1, Elided = 1 << 2, HasMap = 1 << 3, DeckInCombat = 1 << 4, TeamView = 1 << 5,
        UpgradePreview = 1 << 6, TargetPreview = 1 << 7;
}

public static class ResetFlag
{
    public const int AutoSingle = 1 << 0, MapInCombat = 1 << 1, DeckInCombat = 1 << 2, UpgradePreviews = 1 << 3, TargetPreviews = 1 << 4,
        ElideUnchanged = 1 << 5;

    /// <summary>
    /// Erratum H5, RESET with n_seats 2-4 only (a single-seat RESET that sets one of them is refused as before).
    /// Bit 6: ask EVERY seat for its team votes (map, shared-event page) instead of asking once and casting the vote
    /// for all seats (the default, lead ruling Q5). Bit 7: offer UNDO_END_TURN (off by default, lead ruling Q6).
    /// </summary>
    public const int AskEverySeat = 1 << 6, OfferUndoEndTurn = 1 << 7;

    /// <summary>
    /// Move forecast (notes/forecast/contract.md 2.1; 1 to 4 seats): every OBS / TERMINAL frame of the episode carries the
    /// extension table FORECAST in a trailer after the 16 v1 tables (<see cref="SchemaX1"/>).
    /// </summary>
    public const int Forecast = 1 << 8;

    /// <summary>
    /// Turn-end / per-enemy / route sums (notes/calc/contract.md 2.1; 1 to 4 seats; needs <see cref="TargetPreviews"/>): every
    /// OBS / TERMINAL frame of the episode carries the trailer tables TURN, FOE, ROUTE after the v1 data and the FORECAST
    /// trailer (<see cref="SchemaX1"/>).
    /// </summary>
    public const int Calc = 1 << 9;

    /// <summary>
    /// GitHub Issue #2 (opt-in; 1 to 4 seats): encode publicly known draw-pile top/bottom positions explicitly via
    /// CARDS[POS] = 0-based pile index (count = 1), keeping unknown/unordered cards merged as pos = -1 multisets.
    /// Off by default so pre-existing checkpoints (e.g. reset_flags = 795) receive 100% bit-identical frames.
    /// </summary>
    public const int KnownDrawPositions = 1 << 11;

    /// <summary>Structured public entity references (host/README.md, "Observation options"; 1 to 4 seats): trailer table 20 (STRUCT_REF).</summary>
    public const int StructuredRefs = 1 << 12;

    /// <summary>
    /// Public Inputs v2 (CONTRACT_INPUT_1129.md; 1 to 4 seats; default OFF):
    /// Calc truth fixes (Disintegration, Poison-vs-Doom phase, Adroit ModifyBlock), TriggerArmed relic bit, and
    /// trailer tables 21 (PUB_RUN), 22 (PUB_CARD_META), 23 (PUB_FOE_PASSIVE), 24 (PUB_CARD_ROW_EXTRA).
    /// </summary>
    public const int PublicInputsV2 = 1 << 13;

    /// <summary>
    /// Bit 14 (16384; default OFF): TAINTED (VitalSparkPower) skill card extra enemy attack damage in Calc
    /// (block knapsack, TURN.BLOCK_REACHABLE, TURN.HP_LOSS_MIN, TurnFlag.LethalUnavoidable).
    /// </summary>
    public const int CalcTainted = 1 << 14;

    /// <summary>
    /// Bit 15 (32768; default OFF): Withering Presence (Aeonglass) multi-card Wither pre-trigger in Calc
    /// (block knapsack, TURN.BLOCK_REACHABLE, TURN.HP_LOSS_MIN, TurnFlag.LethalUnavoidable).
    /// </summary>
    public const int CalcWitheringPresence = 1 << 15;

    /// <summary>
    /// Bit 16 (65536; default OFF): Waterfall Giant SteamEruptionPower (FORECAST on ABOUT_TO_BLOW + FOE guarded)
    /// and ExplosivePower (EOT / Poison / Doom / Intangible death burst) in Calc.
    /// </summary>
    public const int CalcSteamEruption = 1 << 16;

    /// <summary>
    /// Bit 17 (131072; default OFF): Fool CHO_LIMBS (always 2x GainBlock) and CHO_FIRM (2x GainBlock when arrows available) in Calc.
    /// </summary>
    public const int CalcFoolDoubleBlock = 1 << 17;

    /// <summary>
    /// Bit 18 (262144; default OFF): Fool STRETCH_POWER one-shot block bonus in Calc (at most one block card play; never summed across multiple block cards or replays).
    /// </summary>
    public const int CalcFoolStretchOnce = 1 << 18;

    /// <summary>
    /// Bit 19 (524288; default OFF): Replay powers/relics in Calc (EchoForm, Burst, OneTwoPunch, KiVerse, ThrowingAxe stacking with Duplication; FlakCannon &amp; FiendFire replay/hand-consumed fixes).
    /// </summary>
    public const int CalcReplayPowers = 1 << 19;

    /// <summary>
    /// Bit 20 (1048576; default OFF): One-shot block &amp; damage modifier dedup across hand &amp; replays in Calc (Unmovable, Vambrace, PaelsLegion; Lethality, Vigor, Gigantification, PenNib, Aim, Quietus).
    /// </summary>
    public const int CalcOnceModifiers = 1 << 20;

    /// <summary>
    /// Bit 21 (2097152; default OFF): Block &amp; lethal guards in Calc (Intangible pre-block cap in CalcSimLoss, card.GainsBlock guard preserving Adroit, EscapePlan guaranteed-Skill guard, Shadowmeld EOT block 2^amt, UsePoisonDoomPhaseFix decoupling).
    /// </summary>
    public const int CalcBlockAndLethalGuards = 1 << 21;

    /// <summary>
    /// Bit 22 (4194304; default OFF): Necrobinder &amp; Regent Calc truth fixes (player self-Doom lethal, Osty dead zeroing, BoneShards/Sacrifice vs ostyHp dedup, enemy pure Doom outside dmg-guarded, DeathsDoor 3x, VoidForm non-auto count, ParticleWall repeatable, HeavenlyDrill + ChemicalX).
    /// </summary>
    public const int CalcNecroRegentTruth = 1 << 22;

    /// <summary>
    /// Bit 23 (8388608; default OFF): Class-specific Calc truth fixes (Ironclad EvilEye/SecondWind/Dismantle/Spite/PactsEnd/FlameBarrier/BloodWall+Hemokinesis+Breakthrough; Defect ConsumingShadow/Orb+Poison/PubFoePassive; Fool Nail/ExtraTurn/TheMoon/Judgement; Silent KnifeTrap+ExtraDupShivs MaxCards/Normality CalculatedCards/MementoMori MinBy).
    /// </summary>
    public const int CalcClassTruthMisc = 1 << 23;

    /// <summary>
    /// Bit 24 (16777216; default OFF): Calc4 truth &amp; macro event ref fixes:
    ///   - SandpitPower (TheInsatiable) instant-kill in TURN (LethalNow / LethalUnavoidable w/ FranticEscape &amp; FOE.KILL)
    ///   - End-of-turn AoE kill incoming-damage deduction (StoneCalendar T7, TheBomb(1), ScreamingFlagon)
    ///   - PublicV2 EndTurnCanKill/NextTurnCanKill foeGuarded + Hook.ShouldDie guard, and LavaLamp/MusicBox TriggerArmed
    ///   - STRUCT_REF EventLoseRelic/EventGainRelic for RelicTrader, WuppyInTrouble, TeaMaster, ThermaeNonupeipe
    /// </summary>
    public const int Calc4Truth = 1 << 24;

    /// <summary>
    /// Bit 25 (33554432; default OFF): Calc5 causal truth &amp; zero-init additive channels:
    ///   - Deterministic POT_CALC potion counterfactual previews (trailer table 27)
    ///   - Exact SLIPPERY damage cap in FOE.DMG_REACHABLE / FOE.KILL / PUB_FOE_PASSIVE + FOE_CALC5 (trailer table 29)
    ///   - EXPLOSIVE direct-kill self-damage/self-lethal &amp; DeathBlow/MagicBomb/Sandpit countdown Calc (FOE_CALC5 + TURN)
    ///   - Explicit X-cost / Star-X sentinel (-2/-3) &amp; EFFECTIVE_X / total damage previews (CARD_X_CALC, trailer table 28)
    ///   - Explicit Dread GLOBAL.ACT_DOMINION / ACT_DOMINION_FLAGS (GLOBAL[62..63])
    /// Keeping Calc4-r2 (33553179) 100% bit-identical when bit 25 is OFF and vocab/catalog hashes 100% unchanged.
    /// </summary>
    public const int Calc5Truth = 1 << 25;

    /// <summary>
    /// Bit 26 (67108864; default OFF): Calc6 exact combat solvers &amp; zero-init additive channels (trailer tables 30-31):
    ///   - #1 Death-Guard Split (FOE_CALC6): true kill vs phase-knockout (Adaptable, Reattach, SteamEruption, Skittish,
    ///     HardenedShell, Intangible, WaterfallGiant hp=-1 invulnerability) + PainfulStabs + Nemesis next-turn Intangible
    ///   - #2 Queen ChainsOfBinding / Bound 1-per-turn exact constraint inside CalcBest/CalcDamage/CalcDamageSlippery + TURN_CALC6
    ///   - #3 Defect Orb Queue Evoke / Overflow / Dualcast / Quadcast / MultiCast / Shatter / Tempest / Dark-Lethal / Frost-Block
    ///   - #4 Necrobinder In-Hand Doom (post-Artifact, incl. EndOfDays immediate kill) + In-Hand Summon (Dirge &amp; all immediate
    ///     Summons, powered-only Osty shielding, unpowered Wither/Explosive bypass)
    ///   - #5 Crusher+Rocket Surrounded.Facing (+50% backstab) exact flip delta &amp; CrabRage partner-enrage warning
    ///   - #6 Plow (CeremonialBeast) &amp; Shriek (TerrorEel) exact stun-threshold gap &amp; reachability
    ///   - Bonus: OptionFlag.Locked on stocked MerchantPotionEntry when !player.HasOpenPotionSlots
    /// Keeping Calc5 (67107611) and Calc4-r2 (33553179) 100% bit-identical when bit 26 is OFF and vocab/catalog 0 bytes changed.
    /// </summary>
    public const int Calc6Truth = 1 << 26;

    /// <summary>
    /// Bit 27 (134217728; default OFF): Calc6r6 public meta-rule &amp; Tender/Flutter extension (trailer tables 32-33):
    ///   - I-12: Full Act GrabBag encounter history (3-Elite bag + deterministic 3rd Elite + Weak/Strong normal masks)
    ///   - I-13: PotionRewardOdds, strictly 0-leak PublicCardRarityOffset, lossless VisitedEventIds summary
    ///   - I-22: TENDER_POWER multi-card -1 Str / -1 Dex decay + FLUTTER_POWER unblocked-hit stun &amp; post-stun 100% dmg
    /// </summary>
    public const int Calc6r6Truth = 1 << 27;

    /// <summary>Errata-v1: the default Python sends (DECISIONS-H1 F.2: combat frames carry neither map nor deck).</summary>
    public const int Default = AutoSingle | UpgradePreviews | TargetPreviews;
}

public static class SelFlag
{
    public const int CanSkip = 1 << 0, Cancelable = 1 << 1, ManualConfirm = 1 << 2, UnpoweredPreviews = 1 << 3, PretendPlayable = 1 << 4, UpgradePreview = 1 << 5;
}

public static class CostFlag
{
    public const int CostsX = 1 << 0, CostJustUpgraded = 1 << 1, StarX = 1 << 2, StarJustUpgraded = 1 << 3, StarVisible = 1 << 4;
}

public static class HandFlag
{
    public const int CanPlay = 1 << 0, GlowGold = 1 << 1, GlowRed = 1 << 2, UnplayableIcon = 1 << 3;

    /// <summary>
    /// Calc6r3 (ResetFlag.Calc6Truth bit 26 only; 0 when Calc6Truth is OFF; Zone.Hand rows only):
    /// per-hand-card exact Defect orb-control action signals (ignored by legacy tokenize *_bits(HAND_FLAGS, 4)).
    ///   Bit 4: first card of a minimum-depth (1..3) deterministic orb-lethal sequence.
    ///   Bit 5: channel card that non-lethally overflows a front Dark Orb (and is not an orb-lethal first step).
    ///   Bit 6: slot-adder (Modded/Capacitor) that protects a threatened Dark Orb from non-lethal overflow.
    ///   Bit 7: orb card that rotates/places a Dark Orb into slot 0 for LoopPower / GoldPlatedCables without overflowing Dark.
    /// </summary>
    public const int Calc6OrbLethalFirstStep = 1 << 4;
    public const int Calc6OrbOverflowsDarkNonLethal = 1 << 5;
    public const int Calc6OrbProtectsDark = 1 << 6;
    public const int Calc6OrbLoopSlot0Upgrade = 1 << 7;
}

public static class VarFlag
{
    public const int JustUpgraded = 1 << 0, LocString = 1 << 1, Enchantment = 1 << 2;
}

public static class RelicFlag
{
    public const int UsedUp = 1 << 0, Wax = 1 << 1, Melted = 1 << 2;

    /// <summary>PublicInputsV2 (bit 13) only: derived public trigger-armed flag for the 7 (+ Fake) untracked relics (does not alter Status).</summary>
    public const int TriggerArmed = 1 << 3;
}

public static class PotionFlag
{
    public const int Usable = 1 << 0, Discardable = 1 << 1, Queued = 1 << 2;
}

public static class MapNodeFlag
{
    public const int Quest = 1 << 0, Boss = 1 << 1, SecondBoss = 1 << 2, Start = 1 << 3;

    /// <summary>Schema 5.10, written since erratum H5: bit (4 + s) = seat s voted for this node (multi-seat MAP frames).</summary>
    public const int VoteSeat0 = 1 << 4;
}

public static class OptionFlag
{
    public const int Locked = 1 << 0, Lethal = 1 << 1, OnSale = 1 << 2, Stocked = 1 << 3, Affordable = 1 << 4, IsProceed = 1 << 5, WasChosen = 1 << 6;

    /// <summary>Erratum H5: bit (7 + s) = seat s voted for this option (TREASURE_RELIC rows; EVENT_OPTION rows of a shared event).</summary>
    public const int VoteSeat0 = 1 << 7;
}

// Column indices, one class per table (names as in the schema document / py/spire/schema.py).

public static class SeatC
{
    public const int Seat = 0, CharacterId = 1, CreatureRow = 2, PrivateVisible = 3, Alive = 4, Hp = 5, MaxHp = 6, Block = 7, Gold = 8,
        PotionSlots = 9, Energy = 10, MaxEnergy = 11, Stars = 12, OrbCapacity = 13, HandCount = 14, DrawCount = 15, DiscardCount = 16,
        ExhaustCount = 17, DeckCount = 18, ReadyToEndTurn = 19, TurnNumber = 20, ArrowSlots = 21, ArrowsAvailable = 22, MelodyBits = 23,
        CardsPlayedTurn = 24, AttacksPlayedTurn = 25, SkillsPlayedTurn = 26, PowersPlayedTurn = 27, CardsDrawnTurn = 28,
        EnergySpentTurn = 29, StarsGainedTurn = 30, HpLossEventsCombat = 31;
}

public static class CardC
{
    public const int Zone = 0, Seat = 1, Pos = 2, Count = 3, CardId = 4, UpgradeLevel = 5, EnergyCost = 6, CostFlags = 7, EnergyCostColor = 8,
        StarCost = 9, StarCostColor = 10, KeywordBits = 11, EnchantId = 12, EnchantAmount = 13, EnchantStatus = 14, AfflictionId = 15,
        AfflictionAmount = 16, ReplayCount = 17, HandFlags = 18, UnplayableReason = 19, VarOff = 20, VarCnt = 21, LinkRow = 22, Aux = 23,
        SelCount = 24;
}

public static class VarC
{
    public const int OwnerTable = 0, OwnerRow = 1, TargetRow = 2, VarId = 3, Shown = 4, Base = 5, Enchanted = 6, Flags = 7;
}

public static class CreatureC
{
    public const int Kind = 0, Seat = 1, Pos = 2, ModelId = 3, Hp = 4, MaxHp = 5, HpDisplay = 6, Block = 7, Alive = 8, Hittable = 9,
        SlotId = 10, PowerOff = 11, PowerCnt = 12, IntentOff = 13, IntentCnt = 14, PoisonNextTurn = 15;
}

public static class PowerC
{
    public const int OwnerRow = 0, PowerId = 1, Amount = 2, StackType = 3, TypeNow = 4, ApplierRow = 5, VisibleMask = 6, VarOff = 7, VarCnt = 8, Order = 9;
}

public static class IntentC
{
    public const int OwnerRow = 0, Idx = 1, IntentType = 2, Hits = 3, CardCount = 4, DmgSeat0 = 5, Flags = 9;
}

/// <summary>
/// FORECAST (extension table 16, notes/forecast/contract.md 2.3): columns 0-9 mean what INTENTS columns 0-9 mean, for the
/// intents of a candidate move of the next (AHEAD 1) or the one after (AHEAD 2) enemy turn.
/// </summary>
public static class ForecastC
{
    public const int OwnerRow = 0, Idx = 1, IntentType = 2, Hits = 3, CardCount = 4, DmgSeat0 = 5, Flags = 9, Ahead = 10, Cand = 11, NCand = 12,
        Class = 13, Prob = 14, MoveOrd = 15, ShownOrd = 16;
}

public static class ForecastFlag
{
    public const int HasTip = 1 << 0, NoIntents = 1 << 1, SameAsShown = 1 << 2;
}

public static class ForecastClass
{
    public const int Fixed = 0, Conditional = 1, Random = 2, Unknown = 3;
}

/// <summary>
/// Schema v1 + X1 (notes/forecast/contract.md 2.2): with <see cref="ResetFlag.Forecast"/> the header says N_TABLES = 17 and
/// the frame ends with one 5-word directory entry (table 16) at X0 = the end of the v1 data, followed by its rows.
/// </summary>
public static class SchemaX1
{
    public const int NTables = 17;
    public const int ForecastTable = 16, ForecastNCols = 17, ForecastMaxRows = 256, ForecastMaxCand = 6, ProbOne = 10000;

    // calc trailer tables (notes/calc/contract.md 2.2-2.3): after FORECAST, in table-id order, iff ResetFlag.Calc
    public const int TurnTable = 17, FoeTable = 18, RouteTable = 19;
    public const int TurnNCols = 11, FoeNCols = 5, RouteNCols = 12;
    public const int TurnMaxRows = 4, FoeMaxRows = 32, RouteMaxRows = 96;
    public const int CalcMaxItems = 12;

    // structured reference trailer table (host/README.md, "Observation options"): after FORECAST and TURN/FOE/ROUTE, iff ResetFlag.StructuredRefs
    public const int StructRefTable = 20;
    public const int StructRefNCols = 7;
    public const int StructRefMaxRows = 128;

    // public inputs v2 trailer tables (CONTRACT_INPUT_1129.md): after STRUCT_REF, in table-id order 21, 22, 23, 24, iff ResetFlag.PublicInputsV2
    public const int PubRunTable = 21;
    public const int PubRunNCols = 12;
    public const int PubRunMaxRows = 1;

    public const int PubCardMetaTable = 22;
    public const int PubCardMetaNCols = 13;
    public const int PubCardMetaMaxRows = 128;

    public const int PubFoePassiveTable = 23;
    public const int PubFoePassiveNCols = 5;
    public const int PubFoePassiveMaxRows = 32;

    public const int PubCardRowExtraTable = 24;
    public const int PubCardRowExtraNCols = 6;
    public const int PubCardRowExtraMaxRows = 128;

    public const int PubMapNodeOddsTable = 25;
    public const int PubMapNodeOddsNCols = 7;
    public const int PubMapNodeOddsMaxRows = 96;

    public const int PubParentMenuTable = 26;
    public const int PubParentMenuNCols = 8;
    public const int PubParentMenuMaxRows = 64;

    // Calc5 trailer tables (2026-12-02; emitted in table-id order 27, 28, 29 iff ResetFlag.Calc5Truth):
    public const int PotCalcTable = 27;
    public const int PotCalcNCols = 17;
    public const int PotCalcMaxRows = 48;

    public const int CardXCalcTable = 28;
    public const int CardXCalcNCols = 8;
    public const int CardXCalcMaxRows = 64;

    public const int FoeCalc5Table = 29;
    public const int FoeCalc5NCols = 11;
    public const int FoeCalc5MaxRows = 32;

    // Calc6 trailer tables (2026-12-02; emitted in table-id order 30, 31 iff ResetFlag.Calc6Truth):
    public const int FoeCalc6Table = 30;
    public const int FoeCalc6NCols = 14;
    public const int FoeCalc6MaxRows = 32;

    public const int TurnCalc6Table = 31;
    public const int TurnCalc6NCols = 20;
    public const int TurnCalc6MaxRows = 4;

    // Calc6r6 trailer tables (2026-12-04; emitted in table-id order 32, 33 iff ResetFlag.Calc6r6Truth):
    public const int Calc6r6RunTable = 32;
    public const int Calc6r6RunNCols = 18;
    public const int Calc6r6RunMaxRows = 1;

    public const int FoeCalc6r6Table = 33;
    public const int FoeCalc6r6NCols = 8;
    public const int FoeCalc6r6MaxRows = 32;
}

/// <summary>POT_CALC (trailer table 27, Calc5 bit 25): deterministic per-potion combat counterfactual previews.</summary>
public static class PotCalcC
{
    public const int OwnerPotionRow = 0, BestTargetRow = 1, DmgSingle = 2, DmgAoe = 3, BlockGain = 4, HealGain = 5,
        EnergyGain = 6, DrawGain = 7, VulnAmt = 8, WeakAmt = 9, StrGain = 10, DexGain = 11, PoisonAmt = 12,
        AuxAmt = 13, HpLossMinWithPot = 14, FoeKillsWithPot = 15, Flags = 16;
}

/// <summary>POT_CALC.Flags bitmask (Calc5 bit 25).</summary>
public static class PotCalcFlag
{
    public const int Usable = 1 << 0;
    public const int DirectKill = 1 << 1;
    public const int LethalEnabling = 1 << 2;
    public const int KillsAttacker = 1 << 3;
    public const int SavesLethal = 1 << 4;
    public const int ReducesHpLoss = 1 << 5;
    public const int BlockedByArtifact = 1 << 6;
    public const int SelfDamaging = 1 << 7;
    public const int HasRandomOrChoice = 1 << 8;
    public const int DeterministicExact = 1 << 9;
    public const int GrantsIntangible = 1 << 10;
    public const int GrantsBuffer = 1 << 11;
    public const int GrantsExtraTurn = 1 << 12;
    public const int GrantsUtilityBuff = 1 << 13;
    public const int IsAutomatic = 1 << 14;
    public const int KillsAllFoes = 1 << 15;
    public const int ValidMask = (1 << 16) - 1;
}

/// <summary>CARD_X_CALC (trailer table 28, Calc5 bit 25): explicit X-cost / Star-X sentinel and EFFECTIVE_X preview per hand X-cost card.</summary>
public static class CardXCalcC
{
    public const int OwnerCardRow = 0, CostSentinel = 1, RawResource = 2, EffectiveX = 3, EffectiveHits = 4,
        BestFoeRow = 5, TotalDmgBestFoe = 6, Flags = 7;
}

/// <summary>CARD_X_CALC.CostSentinel values (Calc5 bit 25).</summary>
public static class CardXSentinel
{
    public const int EnergyX = -2;
    public const int StarX = -3;
}

/// <summary>CARD_X_CALC.Flags bitmask (Calc5 bit 25).</summary>
public static class CardXCalcFlag
{
    public const int IsEnergyX = 1 << 0;
    public const int IsStarX = 1 << 1;
    public const int IsZeroEffectX = 1 << 2;
    public const int IsZeroEffectRetainOrExhaust = 1 << 3;
    public const int HasChemicalX = 1 << 4;
    public const int HasPlusOneUpgrade = 1 << 5;
    public const int IsRetain = 1 << 6;
    public const int IsExhaust = 1 << 7;
    public const int IsHeavenlyDrillDoubled = 1 << 8;
    public const int CanKillBestFoe = 1 << 9;
    public const int IsPlayable = 1 << 10;
    public const int ValidMask = (1 << 11) - 1;
}

/// <summary>FOE_CALC5 (trailer table 29, Calc5 bit 25): per-living-enemy Slippery, Explosive direct-kill, and Countdown truth.</summary>
public static class FoeCalc5C
{
    public const int OwnerRow = 0, SlipperyAmt = 1, MaxHitsReachable = 2, HpDmgReachable = 3, PostSlipPoisonDmg = 4,
        ExplosiveDmg = 5, ExplosiveSelfLossNow = 6, ExplosiveSelfLossMin = 7, DeathBlowDmg = 8, CountdownTurns = 9, Flags = 10;
}

/// <summary>FOE_CALC5.Flags bitmask (Calc5 bit 25).</summary>
public static class FoeCalc5Flag
{
    public const int HasSlippery = 1 << 0;
    public const int CanStripAllSlippery = 1 << 1;
    public const int HasExplosive = 1 << 2;
    public const int DirectKillLethalNow = 1 << 3;
    public const int DirectKillLethalEvenMaxBlock = 1 << 4;
    public const int DirectKillDealsHpLoss = 1 << 5;
    public const int IsDeathBlowIntent = 1 << 6;
    public const int HasSteamEruption = 1 << 7;
    public const int IsSandpitLethalNextTurn = 1 << 8;
    public const int CancelsMagicBombOnKill = 1 << 9;
    public const int ExplosiveKillsPlayerOnTurnEnd = 1 << 10;
    public const int ValidMask = (1 << 11) - 1;
}

/// <summary>FOE_CALC6 (trailer table 30, Calc6 bit 26): per-living-enemy phase-knockout, stun-threshold, Doom/Artifact, orb-evoke, backstab, and CrabRage truth.</summary>
public static class FoeCalc6C
{
    public const int OwnerRow = 0, PhaseKnockoutDmg = 1, DmgToKnockoutGap = 2, StunThresholdHp = 3, HpDmgToStun = 4,
        StunDmgDeficit = 5, PlayableDoomAfterArtifact = 6, DoomGapAfterHand = 7, ArtifactAmt = 8, OrbEvokeDmgToFoe = 9,
        BackstabIncomingNow = 10, BackstabIncomingFlipped = 11, PartnerEnrageStr = 12, Flags = 13;
}

/// <summary>FOE_CALC6.Flags bitmask (Calc6 bit 26).</summary>
public static class FoeCalc6Flag
{
    public const int CanKnockoutPhase = 1 << 0;
    public const int WouldReviveOrPhase = 1 << 1;
    public const int KnockoutCancelsAttack = 1 << 2;
    public const int IsInvulnerable = 1 << 3;
    public const int HardenedShellCapped = 1 << 4;
    public const int HasPainfulStabs = 1 << 5;
    public const int HasNemesis = 1 << 6;
    public const int NemesisNextTurnIntangible = 1 << 7;
    public const int HasStunThreshold = 1 << 8;
    public const int CanTriggerStunThisTurn = 1 << 9;
    public const int StunRemovesStrength = 1 << 10;
    public const int DoomLethalWithHand = 1 << 11;
    public const int DoomLethalBeforeActWithHand = 1 << 12;
    public const int ArtifactBlocksDoom = 1 << 13;
    public const int IsBackstabbing = 1 << 14;
    public const int PartnerDeathEnrages = 1 << 15;
    public const int ValidMask = (1 << 16) - 1;
}

/// <summary>TURN_CALC6 (trailer table 31, Calc6 bit 26): per-combat-seat Bound lockout, Defect Orb Evoke/Overflow, Necro Summon/Unpowered, and Surrounded facing flip truth.</summary>
public static class TurnCalc6C
{
    public const int OwnerRow = 0, BoundInHand = 1, BoundPlayable = 2, BoundRemaining = 3, BestBoundBlock = 4,
        BestBoundDmg = 5, OrbFrontKind = 6, OrbFrontEvokeVal = 7, OrbNetFrostBlockReachable = 8,
        OrbNetPlasmaEnergyReachable = 9, OrbEvokeDmgBestFoe = 10, OrbHpLossMin = 11, SummonOstyHpReachable = 12,
        SummonHpLossMin = 13, UnpoweredIncomingDmg = 14, SurroundedFacing = 15, FaceFlipIncomingDelta = 16,
        HpLossNowIfFaceFlipped = 17, HpLossMinIfFaceFlipped = 18, Flags = 19;
}

/// <summary>TURN_CALC6.OrbFrontKind canonical orb types (Calc6 bit 26).</summary>
public static class OrbKind6
{
    public const int None = 0;
    public const int Lightning = 1;
    public const int Frost = 2;
    public const int Dark = 3;
    public const int Plasma = 4;
    public const int Glass = 5;
}

/// <summary>TURN_CALC6.SurroundedFacing values (Calc6 bit 26).</summary>
public static class SurroundedFacing6
{
    public const int None = 0;
    public const int Right = 1;
    public const int Left = 2;
}

/// <summary>TURN_CALC6.Flags bitmask (Calc6 bit 26).</summary>
/// <summary>CALC6R6_RUN (trailer table 32, bit 27): full Act GrabBag history, Potion/CardRarity odds, VisitedEventIds, Tender/Flutter/Baton flags.</summary>
public static class Calc6r6RunC
{
    public const int ActEliteAllMask = 0, ActEliteBagMask = 1, NextEliteDetId = 2,
        ActWeakVisitedMask = 3, ActStrongVisitedMask = 4, ActWeakRemCount = 5, ActStrongRemCount = 6,
        PotionRewardOdds = 7, PublicCardRarityOffset = 8,
        ActEventsVisitedMask = 9, SharedEventsMaskLo = 10, SharedEventsMaskHi = 11,
        ActEventsVisitedCnt = 12, ActEventsRemCnt = 13, SharedEventsVisitedCnt = 14, SharedEventsRemCnt = 15,
        TenderBlockDelta = 16, Flags = 17;
}

public static class Calc6r6RunFlag
{
    public const int NextEliteDeterministic = 1 << 0;
    public const int CardRarityMasked = 1 << 1;
    public const int HasWhiteBeastStatue = 1 << 2;
    public const int HasSozu = 1 << 3;
    public const int ScarcityActive = 1 << 4;
    public const int HasTenderPower = 1 << 5;
    public const int TenderReducesBlock = 1 << 6;
    public const int TenderBreaksSurvival = 1 << 7;
    public const int HasAnyFlutterFoe = 1 << 8;
    public const int CanStunAnyFlutterFoe = 1 << 9;
    public const int ConductorsBatonReady2 = 1 << 10;
    public const int ValidMask = (1 << 11) - 1;
}

/// <summary>FOE_CALC6R6 (trailer table 33, bit 27): per-living-enemy Flutter stun/post-stun dmg &amp; Tender damage decay.</summary>
public static class FoeCalc6r6C
{
    public const int OwnerRow = 0, FlutterAmt = 1, FlutterHitsReachable = 2, FlutterHitsDeficit = 3,
        FlutterPostStunDmg = 4, FlutterCancelIncoming = 5, TenderDmgDelta = 6, Flags = 7;
}

public static class FoeCalc6r6Flag
{
    public const int HasFlutter = 1 << 0;
    public const int CanStunFlutterThisTurn = 1 << 1;
    public const int FlutterStunKills = 1 << 2;
    public const int FlutterStunSavesLethal = 1 << 3;
    public const int FlutterStunReducesHpLoss = 1 << 4;
    public const int HasTender = 1 << 5;
    public const int TenderReducesDmg = 1 << 6;
    public const int TenderBreaksKill = 1 << 7;
    public const int ValidMask = (1 << 8) - 1;
}

public static class TurnCalc6Flag
{
    public const int HasChainsOfBinding = 1 << 0;
    public const int BoundSlotOpen = 1 << 1;
    public const int BoundLockedOut = 1 << 2;
    public const int BoundMultiplePlayable = 1 << 3;
    public const int OrbFullSlots = 1 << 4;
    public const int OrbDarkLethalNow = 1 << 5;
    public const int OrbFrostSavesLethal = 1 << 6;
    public const int OrbFrostReducesHpLoss = 1 << 7;
    public const int OrbEvokeKillsAnyFoe = 1 << 8;
    public const int HasSummonInHand = 1 << 9;
    public const int SummonSavesLethal = 1 << 10;
    public const int SummonReducesHpLoss = 1 << 11;
    public const int UnpoweredBypassesOsty = 1 << 12;
    public const int FaceFlipReducesDamage = 1 << 13;
    public const int CanFlipFacingWithHand = 1 << 14;
    public const int ValidMask = (1 << 15) - 1;
}

/// <summary>STRUCT_REF (trailer table 20, host/README.md, "Observation options"): structured public entity references.</summary>
public static class StructRefC
{
    public const int OwnerTable = 0, OwnerRow = 1, Role = 2, VocabId = 3, UpgradeLevel = 4, EnchantId = 5, Count = 6;
}

/// <summary>STRUCT_REF.Role values (host/README.md, "Observation options").</summary>
public static class StructRefRole
{
    public const int OptionRewardCardType = 1, OptionCharacter = 2, RelicCharacter = 3, PowerCard = 4, RelicStoredCard = 5,
        EventLoseRelic = 6, EventGainRelic = 7;
}

/// <summary>PUB_RUN (trailer table 21, CONTRACT_INPUT_1129.md): 1 row per OBS/TERMINAL frame (owned by GLOBAL).</summary>
public static class PubRunC
{
    public const int RemovalsUsed = 0, NextRemovalPrice = 1, ActNormalVisited = 2, ActEliteVisited = 3, ActWeakPoolLen = 4,
        LastNormalEncounter = 5, LastEliteEncounter = 6, UnkProbMonster = 7, UnkProbElite = 8, UnkProbTreasure = 9,
        UnkProbShop = 10, UnkProbEvent = 11;
}

/// <summary>PUB_CARD_META (trailer table 22, CONTRACT_INPUT_1129.md): card instance metadata owned by RELICS or POWERS.</summary>
public static class PubCardMetaC
{
    public const int OwnerTable = 0, OwnerRow = 1, Role = 2, CardId = 3, UpgradeLevel = 4, EnchantId = 5,
        EnchantAmount = 6, EnergyCost = 7, BaseDamage = 8, BaseBlock = 9, ReplayCount = 10, Flags = 11, Count = 12;
}

/// <summary>PUB_CARD_META.Role values (CONTRACT_INPUT_1129.md).</summary>
public static class PubCardMetaRole
{
    public const int HistoryCourseAttack = 1, PowerStolenCard = 2, PowerNightmareCard = 3, RelicStoredCard = 4;
}

/// <summary>PUB_CARD_META.Flags bitmask (CONTRACT_INPUT_1129.md).</summary>
public static class PubCardMetaFlag
{
    public const int CostsX = 1 << 0, StarX = 1 << 1, EnchantShowAmount = 1 << 2, IsAutoPlay = 1 << 3, HasExhaust = 1 << 4;
}

/// <summary>PUB_FOE_PASSIVE (trailer table 23, CONTRACT_INPUT_1129.md): per-enemy passive damage, Fool stuck arrows, and death-phase bits.</summary>
public static class PubFoePassiveC
{
    public const int OwnerRow = 0, EndTurnPassiveDmg = 1, NextTurnStartDmg = 2, StuckArrows = 3, Flags = 4;
}

/// <summary>PUB_FOE_PASSIVE.Flags bitmask (CONTRACT_INPUT_1129.md).</summary>
public static class PubFoePassiveFlag
{
    public const int EndTurnCanKill = 1 << 0, NextTurnCanKill = 1 << 1, HasRandomEndTurnPassive = 1 << 2,
        DiesBeforeEnemyActsNow = 1 << 3, DiesAfterEnemyActsNow = 1 << 4,
        KillBeforeEnemyActsReachable = 1 << 5, KillAfterEnemyActsOnlyReachable = 1 << 6;
}

/// <summary>PUB_CARD_ROW_EXTRA (trailer table 24, CONTRACT_INPUT_1129.md): per-CARDS-row zero-split metadata (ReturnsNextTurnCount + MAD_SCIENCE variants).</summary>
public static class PubCardRowExtraC
{
    public const int OwnerCardRow = 0, ReturnsNextTurnCount = 1, MadScienceCardType = 2, MadScienceRider = 3, VariantCount = 4, Flags = 5;
}

/// <summary>PUB_CARD_ROW_EXTRA.Flags bitmask (CONTRACT_INPUT_1129.md).</summary>
public static class PubCardRowExtraFlag
{
    public const int IsMadScience = 1 << 0, HasReturnsNextTurn = 1 << 1;
}

/// <summary>PUB_MAP_NODE_ODDS (trailer table 25): per-reachable-node '?' effective odds (0..10000) &amp; blacklist flags.</summary>
public static class PubMapNodeOddsC
{
    public const int OwnerMapNodeRow = 0, ProbMonster = 1, ProbElite = 2, ProbTreasure = 3, ProbShop = 4, ProbEvent = 5, Flags = 6;
}

/// <summary>PUB_MAP_NODE_ODDS.Flags bitmask.</summary>
public static class PubMapNodeOddsFlag
{
    public const int BlacklistShop = 1 << 0, BlacklistMonster = 1 << 1, BlacklistElite = 1 << 2, BlacklistTreasure = 1 << 3, WingedReachable = 1 << 4;
}

/// <summary>PUB_PARENT_MENU (trailer table 26): visible parent menu items while inside a submenu (CardReward/CardSelect/Confirm/Bundle).</summary>
public static class PubParentMenuC
{
    public const int ParentKind = 0, ItemKind = 1, VocabCat = 2, VocabId = 3, Price = 4, Amount = 5, Flags = 6, SlotPos = 7;
}

/// <summary>PUB_PARENT_MENU.ItemKind values.</summary>
public static class PubParentItemKind
{
    public const int RewardRelic = 1, RewardCardPack = 2, RewardPotion = 3, RewardGold = 4,
        ShopCard = 5, ShopRelic = 6, ShopPotion = 7, ShopRemoval = 8, RestOption = 9;
}

/// <summary>PUB_PARENT_MENU.VocabCat values.</summary>
public static class PubParentVocabCat
{
    public const int None = 0, Card = 1, Relic = 2, Potion = 3, RestOption = 4;
}

/// <summary>PUB_PARENT_MENU.Flags bitmask.</summary>
public static class PubParentMenuFlag
{
    public const int Affordable = 1 << 0, OnSale = 1 << 1, Enabled = 1 << 2, Pending = 1 << 3;
}

/// <summary>TURN (trailer table 17, notes/calc/contract.md 2.3): one row for the acting seat's player.</summary>
public static class TurnC
{
    public const int OwnerRow = 0, Hp = 1, Block = 2, Incoming = 3, EndBlock = 4, EndDmg = 5, EndLoss = 6, HpLossNow = 7, BlockReachable = 8,
        HpLossMin = 9, Flags = 10;
}

public static class TurnFlag
{
    public const int LethalNow = 1 << 0, LethalUnavoidable = 1 << 1, UnknownIncoming = 1 << 2, Reduced = 1 << 3, Capped = 1 << 4, YahPowerArmed = 1 << 5;
}

/// <summary>FOE (trailer table 18): one row per living enemy.</summary>
public static class FoeC
{
    public const int OwnerRow = 0, ToKill = 1, DmgReachable = 2, IncomingFrom = 3, Flags = 4;
}

public static class FoeFlag
{
    public const int Kill = 1 << 0, Guarded = 1 << 1, HpHidden = 1 << 2, Capped = 1 << 3, Unhittable = 1 << 4;
}

/// <summary>ROUTE (trailer table 19): one row per REACHABLE map node.</summary>
public static class RouteC
{
    public const int OwnerRow = 0, RowsToBoss = 1, RestDist = 2, ShopDist = 3, ElitesToRest = 4, FightsToRest = 5, ElitesToBoss = 6,
        FightsToBoss = 7, NRest = 8, NShop = 9, NElite = 10, NUnknown = 11;
}

public static class RelicC
{
    public const int Seat = 0, Zone = 1, Pos = 2, RelicId = 3, Counter = 4, Status = 5, Flags = 6, VarOff = 7, VarCnt = 8;
}

public static class PotionC
{
    public const int Seat = 0, Zone = 1, Slot = 2, PotionId = 3, Flags = 4, VarOff = 5, VarCnt = 6;
}

public static class OrbC
{
    public const int Seat = 0, Pos = 1, OrbId = 2, Passive = 3, Evoke = 4;
}

public static class ArrowC
{
    public const int Seat = 0, Slot = 1, Status = 2;
}

public static class MapNodeC
{
    public const int Row = 0, Col = 1, PointType = 2, State = 3, ResolvedRoom = 4, Flags = 5;
}

public static class MapEdgeC
{
    public const int From = 0, To = 1;
}

public static class OptionC
{
    public const int Kind = 0, Seat = 1, Pos = 2, KeyId = 3, Flags = 4, Price = 5, Amount = 6, RefTable = 7, RefRow = 8, Group = 9,
        VarOff = 10, VarCnt = 11, RefOff = 12, RefCnt = 13;
}

public static class RefC
{
    public const int OwnerTable = 0, OwnerRow = 1, Category = 2, VocabId = 3, EntTable = 4, EntRow = 5;
}

public static class CellC
{
    public const int X = 0, Y = 1, Hidden = 2, ItemType = 3, ItemGood = 4, ItemIdx = 5;
}

public static class ActionC
{
    public const int Verb = 0, Seat = 1, SrcTable = 2, SrcRow = 3, TgtRow = 4, Aux = 5, Flags = 6;
}
