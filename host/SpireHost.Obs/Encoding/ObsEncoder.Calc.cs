using System;
using System.Collections.Generic;
using System.Numerics;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Afflictions;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Models.Orbs;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.ValueProps;
using SpireHost.Driver;
using SpireHost.Engine;
using SpireHost.Obs.Schema;
using SpireHost.Obs.Vocab;

namespace SpireHost.Obs.Encoding;

/// <summary>
/// The calc trailer tables TURN / FOE / ROUTE (notes/calc/contract.md; RESET flag CALC): turn-end forecast of the acting
/// seat (or each active seat in co-op), per-enemy kill sums, per-reachable-node route summary.
///
/// Every number is a pure function of the rows this encoder has just staged (the v1 tables: GLOBAL, SEATS, CREATURES,
/// POWERS, INTENTS, RELICS, CARDS + their staged VARS, MAP_NODES, MAP_EDGES) plus fixed rule knowledge and public combat
/// history / card properties. Nothing of the game is written, no RNG, pile order or hidden state is read.
/// </summary>
public sealed partial class ObsEncoder
{
    // ---- vocab ids, resolved once (a missing name throws for required ids) ----
    private bool _calcReady;
    private int _cPlating, _cConstrict, _cBuffer, _cIntangible, _cHardenedShell, _cSlippery, _cSkittish;
    private int _cAccuracy, _cStrength, _cPhantomBlades;
    private int _cVoidForm, _cFreeCard, _cFreeAttack, _cFreeSkill, _cFreePower, _cVeilpiercer, _cEnsemble, _cCorruption;
    private int _cRinging, _cSloth, _cEncore, _cSmoggy, _cHailstorm, _cMagicBomb, _cDemise, _cDoom, _cInsatiableDominion, _cDisintegration;
    private int _cHardToKill, _cCurlUp, _cAdaptable, _cReattach, _cIllusion, _cDieForYou;
    private int _cWuppysLoyalty, _cDuplication, _cThorns, _cReflect, _cExplosive;
    private int _cVitalSpark, _cArtifact, _cWitheringPresence, _cSteamEruption, _cStretch, _cTaintedAffliction, _cEnrage;
    private int _cEchoForm, _cBurst, _cOneTwoPunch, _cKiVerse, _cThrowingAxe;
    private int _cUnmovable, _cVambrace, _cPaelsLegion, _cLethality, _cVigor, _cGigantification, _cPenNib, _cAim, _cQuietus;
    private int _cShadowmeld, _cNoDraw, _cChemicalX, _cFlameBarrier, _cConsumingShadow, _cThunder, _cExtraTurn;
    private int _cOrichalcum, _cFakeOrichalcum, _cCloakClasp, _cRippleBasin, _cGoldPlatedCables;
    private int _cTungstenRod, _cBeatingRemnant, _cBrilliantScarf, _cVelvetChoker;
    private int _cFrostOrb, _cLightningOrb, _cGlassOrb, _cDarkOrb;
    private int _cNormality, _cRegret, _cAdroit;
    private int _cDamage, _cCalcDamage, _cOstyDamage, _cCalcShivs, _cHitCount, _cCalcHits, _cBlock, _cCalcBlock, _cHpLoss, _cAmount, _cCalcCards;
    private int _cHidden, _cUnknownIntent, _cHealIntent, _cPlayerSide, _cRelicActive;
    private int _cRest, _cShop, _cElite, _cMonster, _cUnknownNode;
    private int _cOrichalcumBlock, _cFakeOrichalcumBlock, _cCloakClaspBlock, _cRippleBasinBlock, _cBeatingRemnantCap;

    private int CalcId(string cat, string name)
    {
        if (!_v[cat].Index.TryGetValue(name, out int id))
        {
            throw new InvalidOperationException($"calc: vocab {cat} has no entry {name}");
        }
        return id;
    }

    private int CalcOptId(string cat, string name) => _v[cat].Index.TryGetValue(name, out int id) ? id : -1;

    private void CalcResolve()
    {
        _cPlating = CalcId("power", "PLATING_POWER");
        _cConstrict = CalcId("power", "CONSTRICT_POWER");
        _cBuffer = CalcId("power", "BUFFER_POWER");
        _cIntangible = CalcId("power", "INTANGIBLE_POWER");
        _cHardenedShell = CalcId("power", "HARDENED_SHELL_POWER");
        _cSlippery = CalcId("power", "SLIPPERY_POWER");
        _cSkittish = CalcId("power", "SKITTISH_POWER");
        _cAccuracy = CalcOptId("power", "ACCURACY_POWER");
        _cStrength = CalcOptId("power", "STRENGTH_POWER");
        _cPhantomBlades = CalcOptId("power", "PHANTOM_BLADES_POWER");
        _cVoidForm = CalcOptId("power", "VOID_FORM_POWER");
        _cFreeCard = CalcOptId("power", "FREE_CARD_POWER");
        _cFreeAttack = CalcOptId("power", "FREE_ATTACK_POWER");
        _cFreeSkill = CalcOptId("power", "FREE_SKILL_POWER");
        _cFreePower = CalcOptId("power", "FREE_POWER_POWER");
        _cVeilpiercer = CalcOptId("power", "VEILPIERCER_POWER");
        _cEnsemble = CalcOptId("power", "ENSEMBLE_POWER");
        _cCorruption = CalcOptId("power", "CORRUPTION_POWER");
        _cRinging = CalcOptId("power", "RINGING_POWER");
        _cSloth = CalcOptId("power", "SLOTH_POWER");
        _cEncore = CalcOptId("power", "ENCORE_POWER");
        _cSmoggy = CalcOptId("power", "SMOGGY_POWER");
        _cHailstorm = CalcOptId("power", "HAILSTORM_POWER");
        _cMagicBomb = CalcOptId("power", "MAGIC_BOMB_POWER");
        _cDemise = CalcOptId("power", "DEMISE_POWER");
        _cDoom = CalcOptId("power", "DOOM_POWER");
        _cInsatiableDominion = CalcOptId("power", "INSATIABLE_DOMINION_POWER");
        _cDisintegration = CalcOptId("power", "DISINTEGRATION_POWER");
        _cHardToKill = CalcOptId("power", "HARD_TO_KILL_POWER");
        _cCurlUp = CalcOptId("power", "CURL_UP_POWER");
        _cAdaptable = CalcOptId("power", "ADAPTABLE_POWER");
        _cReattach = CalcOptId("power", "REATTACH_POWER");
        _cIllusion = CalcOptId("power", "ILLUSION_POWER");
        _cDieForYou = CalcOptId("power", "DIE_FOR_YOU_POWER");
        _cWuppysLoyalty = CalcOptId("power", "WUPPYS_LOYALTY_POWER");
        _cDuplication = CalcOptId("power", "DUPLICATION_POWER");
        _cThorns = CalcOptId("power", "THORNS_POWER");
        _cReflect = CalcOptId("power", "REFLECT_POWER");
        _cExplosive = CalcOptId("power", "EXPLOSIVE_POWER");
        _cVitalSpark = CalcOptId("power", "VITAL_SPARK_POWER");
        _cArtifact = CalcOptId("power", "ARTIFACT_POWER");
        _cWitheringPresence = CalcOptId("power", "WITHERING_PRESENCE_POWER");
        _cSteamEruption = CalcOptId("power", "STEAM_ERUPTION_POWER");
        _cStretch = CalcOptId("power", "STRETCH_POWER");
        _cTaintedAffliction = CalcOptId("affliction", "TAINTED");
        _cEnrage = CalcOptId("power", "ENRAGE_POWER");
        _cEchoForm = CalcOptId("power", "ECHO_FORM_POWER");
        _cBurst = CalcOptId("power", "BURST_POWER");
        _cOneTwoPunch = CalcOptId("power", "ONE_TWO_PUNCH_POWER");
        _cKiVerse = CalcOptId("power", "KI_VERSE_POWER");
        _cThrowingAxe = CalcOptId("relic", "THROWING_AXE");
        _cUnmovable = CalcOptId("power", "UNMOVABLE_POWER");
        _cVambrace = CalcOptId("relic", "VAMBRACE");
        _cPaelsLegion = CalcOptId("relic", "PAELS_LEGION");
        _cLethality = CalcOptId("power", "LETHALITY_POWER");
        _cVigor = CalcOptId("power", "VIGOR_POWER");
        _cGigantification = CalcOptId("power", "GIGANTIFICATION_POWER");
        _cPenNib = CalcOptId("relic", "PEN_NIB");
        _cAim = CalcOptId("power", "AIM_POWER");
        _cQuietus = CalcOptId("power", "QUIETUS_POWER");
        _cShadowmeld = CalcOptId("power", "SHADOWMELD_POWER");
        _cNoDraw = CalcOptId("power", "NO_DRAW_POWER");
        _cChemicalX = CalcOptId("relic", "CHEMICAL_X");
        _cFlameBarrier = CalcOptId("power", "FLAME_BARRIER_POWER");
        _cConsumingShadow = CalcOptId("power", "CONSUMING_SHADOW_POWER");
        _cThunder = CalcOptId("power", "THUNDER_POWER");
        _cExtraTurn = CalcOptId("power", "EXTRA_TURN_POWER");
        _cOrichalcum = CalcId("relic", "ORICHALCUM");
        _cFakeOrichalcum = CalcOptId("relic", "FAKE_ORICHALCUM");
        _cCloakClasp = CalcOptId("relic", "CLOAK_CLASP");
        _cRippleBasin = CalcOptId("relic", "RIPPLE_BASIN");
        _cGoldPlatedCables = CalcOptId("relic", "GOLD_PLATED_CABLES");
        _cTungstenRod = CalcId("relic", "TUNGSTEN_ROD");
        _cBeatingRemnant = CalcId("relic", "BEATING_REMNANT");
        _cBrilliantScarf = CalcOptId("relic", "BRILLIANT_SCARF");
        _cVelvetChoker = CalcOptId("relic", "VELVET_CHOKER");
        _cFrostOrb = CalcOptId("orb", "FROST_ORB");
        _cLightningOrb = CalcOptId("orb", "LIGHTNING_ORB");
        _cGlassOrb = CalcOptId("orb", "GLASS_ORB");
        _cDarkOrb = CalcOptId("orb", "DARK_ORB");
        _cNormality = CalcOptId("card", "NORMALITY");
        _cRegret = CalcOptId("card", "REGRET");
        _cAdroit = CalcOptId("enchantment", "ADROIT");
        _cDamage = CalcId("var_name", "Damage");
        _cCalcDamage = CalcId("var_name", "CalculatedDamage");
        _cOstyDamage = CalcId("var_name", "OstyDamage");
        _cCalcShivs = CalcId("var_name", "CalculatedShivs");
        _cHitCount = CalcId("var_name", "HitCount");
        _cCalcHits = CalcId("var_name", "CalculatedHits");
        _cBlock = CalcId("var_name", "Block");
        _cCalcBlock = CalcId("var_name", "CalculatedBlock");
        _cHpLoss = CalcId("var_name", "HpLoss");
        _cAmount = CalcOptId("var_name", Templates.PowerAmount);
        _cCalcCards = CalcOptId("var_name", "CalculatedCards");
        _cHidden = CalcId(Ev.IntentType, "Hidden");
        _cUnknownIntent = CalcId(Ev.IntentType, "Unknown");
        _cHealIntent = CalcOptId(Ev.IntentType, "Heal");
        _cPlayerSide = CalcId(Ev.CombatSide, "Player");
        _cRelicActive = CalcOptId(Ev.RelicStatus, "Active");
        _cRest = CalcId(Ev.MapPointType, "RestSite");
        _cShop = CalcId(Ev.MapPointType, "Shop");
        _cElite = CalcId(Ev.MapPointType, "Elite");
        _cMonster = CalcId(Ev.MapPointType, "Monster");
        _cUnknownNode = CalcId(Ev.MapPointType, "Unknown");
        _cOrichalcumBlock = (int)ModelDb.Relic<Orichalcum>().DynamicVars.Block.BaseValue;
        _cFakeOrichalcumBlock = (int)ModelDb.Relic<FakeOrichalcum>().DynamicVars.Block.BaseValue;
        _cCloakClaspBlock = (int)ModelDb.Relic<CloakClasp>().DynamicVars.Block.BaseValue;
        _cRippleBasinBlock = (int)ModelDb.Relic<RippleBasin>().DynamicVars.Block.BaseValue;
        _cBeatingRemnantCap = (int)ModelDb.Relic<BeatingRemnant>().DynamicVars["MaxHpLoss"].BaseValue;
        _calcReady = true;
    }

    /// <summary>Stages the three calc tables of this frame (called by Finish when Options.Calc, before Build).</summary>
    private void EncodeCalc()
    {
        if (!_calcReady)
        {
            CalcResolve();
        }
        CalcCombat();
        if (HostProfile.On)
        {
            HostProfile.EncLap(ProfileCalc);
        }
        if (_w.Count(T.MapNodes) > 0)
        {
            CalcRoute();
        }
        if (HostProfile.On)
        {
            HostProfile.EncLap(ProfileCalcRoute);
        }
    }

    private static int CalcCheck(int value, int lo, string what)
    {
        if (value < lo)
        {
            throw new InvalidOperationException($"calc: {what} = {value} < {lo}");
        }
        return value;
    }

    // =====================================================================================================
    //  TURN + FOE (contract 1.1-1.6)
    // =====================================================================================================

    private const int FreeBitAnyBoth = 1 << 0;  // VoidForm, BrilliantScarf (energy + star)
    private const int FreeBitAnyEng = 1 << 1;   // FreeCard, Ensemble (energy only)
    private const int FreeBitAttack = 1 << 2;   // FreeAttack (energy only)
    private const int FreeBitSkill = 1 << 3;    // FreeSkill (energy only)
    private const int FreeBitPower = 1 << 4;    // FreePower (energy only)
    private const int FreeBitEthereal = 1 << 5; // Veilpiercer (energy only)

    private struct CalcLimits
    {
        public int MaxCards;
        public int MaxSkills;
        public int MaxBound;
        public int FreeAnyBoth;
        public int FreeAnyEng;
        public int FreeAtk;
        public int FreeSkl;
        public int FreePwr;
        public int FreeEth;
        public readonly bool HasFreeWaivers => (FreeAnyBoth | FreeAnyEng | FreeAtk | FreeSkl | FreePwr | FreeEth) != 0;
    }

    private enum CalcShivKind : byte
    {
        None = 0,
        HandShiv = 1,
        GenBase = 2,
        GenUpg = 3,
        GenInky = 4,
        GenUpgInky = 5,
        KnifeTrap = 6,
    }

    private struct CalcReplayBudget
    {
        public int AnyDup;       // DuplicationPower (UseDupPotionCalc)
        public int AnyEcho;      // EchoFormPower remaining (CalcReplayPowers)
        public int AnyAxe;       // ThrowingAxe active (CalcReplayPowers)
        public int SkillBurst;   // BurstPower (CalcReplayPowers)
        public int AtkOneTwo;    // OneTwoPunchPower (CalcReplayPowers)
        public int WahChoKi;     // KiVersePower (CalcReplayPowers)
        public readonly bool HasAny => (AnyDup | AnyEcho | AnyAxe | SkillBurst | AtkOneTwo | WahChoKi) != 0;
        public readonly bool HasCalc3 => (AnyEcho | AnyAxe | SkillBurst | AtkOneTwo | WahChoKi) != 0;
        public readonly bool AppliesTo(bool isSkill, bool isAttack, bool isWahOrCho) =>
            (AnyDup | AnyEcho | AnyAxe) != 0
            || (SkillBurst > 0 && isSkill)
            || (AtkOneTwo > 0 && isAttack)
            || (WahChoKi > 0 && isWahOrCho);
    }

    private struct CalcOnceBlockInfo
    {
        public int UnmovRem;
        public int VambraceRem;
        public int PaelsRem;
        public int Slot0Mult;
        public int Extra2xSlots;
        public int SkipMask;
        public readonly bool Active => SkipMask != 0;
    }

    private struct CalcOnceDmgInfo
    {
        public int VigorAmt;
        public int AimAmt;
        public int QuietusAmt;
        public int GigantRem;
        public bool LethalityLive;
        public bool PenNibLive;
        public int SkipMask; // HookCache.OnceDmgSkip* of active calc3 one-shots (excluding PB)
        public readonly bool Active => SkipMask != 0;
        public readonly bool GeneralLive => VigorAmt > 0 || LethalityLive || PenNibLive || GigantRem > 0;
        public readonly bool NonVigorGeneralLive => LethalityLive || PenNibLive || GigantRem > 0;
        public readonly bool ArrowLive => AimAmt > 0 || QuietusAmt > 0;
    }

    /// <summary>One candidate hand card (contract 1.4).</summary>
    private struct CalcCard
    {
        public int Row, Pos, Cost, Star;
        public int FreeMask;     // non-zero when currently 0-cost/discounted by a limited free-cost buff (Cost/Star hold fallback costs)
        public bool IsX;
        public bool IsStarX;
        public bool UsesArrow;
        public bool IsSkill;
        public bool IsAttack;
        public bool IsWahOrCho;
        public bool IsOstyAttack;
        public bool IsOstySacrifice;
        public bool IsFlakCannon;
        public bool IsFiendFire;
        public bool IsHeavenlyDrill;
        public int HeavenlyDrillThresh;
        public bool IsRepeatableParticleWall;
        public bool IsSecondWind;
        public int SecondWindPer;        // per-exhausted-card block (1x)
        public int SecondWindSlot0Per;   // per-exhausted-card Slot0 extra block (CalcOnceModifiers)
        public int SecondWind2xPer;      // per-exhausted-card 2x extra block (CalcOnceModifiers)
        public bool IsTheMoon;
        public int SelfHpLoss;           // BloodWall / Hemokinesis / Breakthrough raw HpLoss (CalcClassTruthMisc)
        public TargetType Tt;
        public int ReplayMult;           // 1 + Math.Max(0, CardC.ReplayCount)
        public int BlockSingle;          // block(c) for 1 dup play (without Stretch / without 2x once-block when CalcOnceModifiers)
        public int Block;                // base block for c.ReplayMult plays (for SecondWind: Adroit-only base)
        public int StretchBonus;         // one-shot StretchPower delta on play 0 when CalcFoolStretchOnce is active; 0 otherwise
        public int OnceBlkSlot0Bonus;    // one-shot Unmovable/Vambrace/PaelsLegion bonus on play 0 (CalcOnceModifiers)
        public int OnceBlk2xBonus;       // one-shot Unmovable 2x bonus on slot >= 1 (CalcOnceModifiers)
        public bool IsTainted;           // true iff CalcTainted is ON and card carries Affliction.TAINTED
        public bool IsBound;             // true iff Calc6Truth is ON and card carries Affliction.Bound (ChainsOfBindingPower)
        public int Hits;                 // hits(c) (1 when no hit-count variable)
        public bool HasHits;             // a CalculatedHits / HitCount / CalculatedShivs row exists
        public int DmgVar;               // var id used for per(c, .): CalculatedDamage, Damage, OstyDamage, or -1
        public bool DmgAllowEnchant;
        public int DmgUntargeted;
        public CardModel? Model;
        public CalcShivKind ShivKind;
        public int GenShivs;             // generated Shivs fitting in hand (GenBase/GenUpg/GenInky); 0 otherwise
        public int ExtraDupShivs;        // additional Shivs generated by +1 DuplicationPower play (fitting in hand)
        public int GenShivRaw;           // raw Shivs per play for multi-replay hand-cap recalculation (CalcReplayPowers)
        public int GenShivDiscPerPlay;   // discards per play for HiddenDaggers
        public bool IsStormOfSteel;
        public int HandConsumed;         // hand cards consumed if played before StormOfSteel/FiendFire/TheMoon (1 normally; 1 + discards for HiddenDaggers)
    }

    private struct CalcShivProtoCache
    {
        public bool HasBase, HasUpg, HasInky, HasUpgInky;
        public int BaseWithPb, BaseNoPb;
        public int UpgWithPb, UpgNoPb;
        public int InkyWithPb, InkyNoPb;
        public int UpgInkyWithPb, UpgInkyNoPb;
        // CalcOnceModifiers extended proto-Shiv cache
        public int BaseNoOnce, BaseG, BaseS, BaseGS, BaseGigant, BaseVigor;
        public int UpgNoOnce, UpgG, UpgS, UpgGS, UpgGigant, UpgVigor;
        public int InkyNoOnce, InkyG, InkyS, InkyGS, InkyGigant, InkyVigor;
        public int UpgInkyNoOnce, UpgInkyG, UpgInkyS, UpgInkyGS, UpgInkyGigant, UpgInkyVigor;
    }

    // Detached reusable Shiv models for per-enemy preview (never added to RunState / CombatState / any pile).
    private Shiv? _calcShivBase;
    private Shiv? _calcShivUpg;
    private Shiv? _calcShivInky;
    private Shiv? _calcShivUpgInky;

    private CalcCard[] _calcCards = new CalcCard[16];
    private readonly int[] _calcFoes = new int[SchemaX1.FoeMaxRows];
    private int[] _calcFoeOf = new int[64];
    private readonly int[] _calcVarIdx = new int[256];

    // hit-by-hit incoming simulation scratch
    private int[] _hitDmg = new int[64];
    private bool[] _hitPowered = new bool[64];
    private bool[] _hitUnblockable = new bool[64];
    private int[] _hitSourceFoe = new int[64];
    private int[] _hitIntentRow = new int[64];
    private bool[] _hitBeforePlayerDoom = new bool[64];
    private int[] _taintedHitBuf = new int[512];
    private int[] _taintedExtraDmgBuf = new int[33];
    private int[] _enrageHitBuf = new int[512];
    private int[] _enrageExtraDmgBuf = new int[33];

    // knapsack scratch (at most CalcMaxItems paying items)
    private readonly int[] _kCost = new int[SchemaX1.CalcMaxItems], _kStar = new int[SchemaX1.CalcMaxItems],
        _kVal = new int[SchemaX1.CalcMaxItems], _kArrow = new int[SchemaX1.CalcMaxItems],
        _kFreeMask = new int[SchemaX1.CalcMaxItems], _kPbBonus = new int[SchemaX1.CalcMaxItems],
        _kHandConsumed = new int[SchemaX1.CalcMaxItems], _kGenShivs = new int[SchemaX1.CalcMaxItems],
        _kGenShivDmg = new int[SchemaX1.CalcMaxItems], _kDupBonus = new int[SchemaX1.CalcMaxItems],
        _kStretchBonus = new int[SchemaX1.CalcMaxItems], _kPlays = new int[SchemaX1.CalcMaxItems],
        _kTaintedPlays = new int[SchemaX1.CalcMaxItems],
        _kSkillPlays = new int[SchemaX1.CalcMaxItems],
        _kDirectDupBonus = new int[SchemaX1.CalcMaxItems],
        _kShivRaw = new int[SchemaX1.CalcMaxItems],
        _kShivDiscPerPlay = new int[SchemaX1.CalcMaxItems],
        _kFiendHits = new int[SchemaX1.CalcMaxItems],
        _kFiendPer = new int[SchemaX1.CalcMaxItems],
        _kOnceBlkSlot0 = new int[SchemaX1.CalcMaxItems],
        _kOnceBlk2x = new int[SchemaX1.CalcMaxItems],
        _kSecondWindPer = new int[SchemaX1.CalcMaxItems],
        _kSecondWindSlot0Per = new int[SchemaX1.CalcMaxItems],
        _kSecondWind2xPer = new int[SchemaX1.CalcMaxItems],
        _kHdThresh = new int[SchemaX1.CalcMaxItems],
        _kSelfHpLoss = new int[SchemaX1.CalcMaxItems],
        _kKtShivCount = new int[SchemaX1.CalcMaxItems],
        _kKtAvgOrTop = new int[SchemaX1.CalcMaxItems],
        _kOnceG = new int[SchemaX1.CalcMaxItems],
        _kOnceA = new int[SchemaX1.CalcMaxItems],
        _kOnceGA = new int[SchemaX1.CalcMaxItems],
        _kOnceS = new int[SchemaX1.CalcMaxItems],
        _kOnceGS = new int[SchemaX1.CalcMaxItems],
        _kOnceGigant = new int[SchemaX1.CalcMaxItems],
        _kOnceVigor = new int[SchemaX1.CalcMaxItems],
        _kOnceOstyG = new int[SchemaX1.CalcMaxItems],
        _kOnceXPerG = new int[SchemaX1.CalcMaxItems],
        _kOnceXPerA = new int[SchemaX1.CalcMaxItems],
        _kOnceXPerGA = new int[SchemaX1.CalcMaxItems],
        _kOnceXPerGigant = new int[SchemaX1.CalcMaxItems],
        _kOnceXPerVigor = new int[SchemaX1.CalcMaxItems],
        _kOnceShivG = new int[SchemaX1.CalcMaxItems],
        _kOnceShivGS = new int[SchemaX1.CalcMaxItems],
        _kOnceShivGigant = new int[SchemaX1.CalcMaxItems],
        _kOnceShivVigor = new int[SchemaX1.CalcMaxItems];
    private readonly bool[] _kX = new bool[SchemaX1.CalcMaxItems], _kStarX = new bool[SchemaX1.CalcMaxItems],
        _kSkill = new bool[SchemaX1.CalcMaxItems], _kAttack = new bool[SchemaX1.CalcMaxItems],
        _kStorm = new bool[SchemaX1.CalcMaxItems], _kIsTainted = new bool[SchemaX1.CalcMaxItems],
        _kWahOrCho = new bool[SchemaX1.CalcMaxItems], _kFiendFire = new bool[SchemaX1.CalcMaxItems],
        _kOstySac = new bool[SchemaX1.CalcMaxItems], _kParticleWall = new bool[SchemaX1.CalcMaxItems],
        _kHeavenlyDrill = new bool[SchemaX1.CalcMaxItems], _kSecondWind = new bool[SchemaX1.CalcMaxItems],
        _kLeavesHandNonAtk = new bool[SchemaX1.CalcMaxItems], _kTheMoon = new bool[SchemaX1.CalcMaxItems],
        _kIsKnifeTrap = new bool[SchemaX1.CalcMaxItems], _kIsArrowDmg = new bool[SchemaX1.CalcMaxItems],
        _kIsShivCard = new bool[SchemaX1.CalcMaxItems], _kIsOstyDmg = new bool[SchemaX1.CalcMaxItems],
        _kBound = new bool[SchemaX1.CalcMaxItems];
    private readonly int[] _mCost = new int[1 << SchemaX1.CalcMaxItems], _mStar = new int[1 << SchemaX1.CalcMaxItems],
        _mVal = new int[1 << SchemaX1.CalcMaxItems], _mX = new int[1 << SchemaX1.CalcMaxItems],
        _mStarX = new int[1 << SchemaX1.CalcMaxItems], _mArrow = new int[1 << SchemaX1.CalcMaxItems],
        _mCards = new int[1 << SchemaX1.CalcMaxItems], _mSkills = new int[1 << SchemaX1.CalcMaxItems],
        _mBound = new int[1 << SchemaX1.CalcMaxItems],
        _mPbBonus = new int[1 << SchemaX1.CalcMaxItems], _mHandConsumed = new int[1 << SchemaX1.CalcMaxItems],
        _mGenShivs = new int[1 << SchemaX1.CalcMaxItems], _mStorm = new int[1 << SchemaX1.CalcMaxItems],
        _mDupMax = new int[1 << SchemaX1.CalcMaxItems], _mStretchMax = new int[1 << SchemaX1.CalcMaxItems],
        _mPlays = new int[1 << SchemaX1.CalcMaxItems], _mTaintedPlays = new int[1 << SchemaX1.CalcMaxItems],
        _mSkillPlays = new int[1 << SchemaX1.CalcMaxItems],
        _mFiendFire = new int[1 << SchemaX1.CalcMaxItems], _mOstySac = new int[1 << SchemaX1.CalcMaxItems],
        _mSecondWind = new int[1 << SchemaX1.CalcMaxItems], _mNonAtk = new int[1 << SchemaX1.CalcMaxItems],
        _mSelfLoss = new int[1 << SchemaX1.CalcMaxItems], _mTheMoon = new int[1 << SchemaX1.CalcMaxItems];
    private readonly bool[] _mUsedAttack = new bool[1 << SchemaX1.CalcMaxItems];
    private readonly int[] _ktShivDmgBuf = new int[64];
    private int _ktShivDmgCount;
    private readonly List<int> _paying = new List<int>(16);
    private readonly List<long> _payKeys = new List<long>(16);

    private void AddCalcHit(ref int nHits, int dmg, bool poweredAttack, bool unblockable, int sourceFoe = -1, int intentRow = -1, bool keepZero = false, bool beforePlayerDoom = false)
    {
        if (dmg <= 0 && !keepZero)
        {
            return;
        }
        if (nHits == _hitDmg.Length)
        {
            int next = _hitDmg.Length * 2;
            Array.Resize(ref _hitDmg, next);
            Array.Resize(ref _hitPowered, next);
            Array.Resize(ref _hitUnblockable, next);
            Array.Resize(ref _hitSourceFoe, next);
            Array.Resize(ref _hitIntentRow, next);
            Array.Resize(ref _hitBeforePlayerDoom, next);
        }
        _hitDmg[nHits] = dmg;
        _hitPowered[nHits] = poweredAttack;
        _hitUnblockable[nHits] = unblockable;
        _hitSourceFoe[nHits] = sourceFoe;
        _hitIntentRow[nHits] = intentRow;
        _hitBeforePlayerDoom[nHits] = beforePlayerDoom;
        nHits++;
    }

    /// <summary>
    /// Hit-by-hit damage mitigation matching STS2 CreatureCmd.cs (GetDamageResults &amp; Damage) &amp; AttackCommand.cs:
    /// 0) Wuppy pre-block redirect (powered attacks only, BEFORE player Block),
    /// 1) Block (unless unblockable), 2) Osty DieForYou (powered attacks only), 3) Intangible (cap to 1) ->
    /// TungstenRod (-1) -> BeatingRemnant (cap remaining turn loss), 4) Buffer (negates remaining &gt; 0 hit).
    /// When UseThornsTruncCalc is enabled, tracks attacking foe HP/block across hits for Thorns (BeforeDamageReceived)
    /// and Reflect (AfterDamageReceived on blocked &gt; 0), truncating subsequent hits of dead attackers and triggering
    /// their ExplosivePower (AfterDeath, unpowered blockable).
    /// </summary>
    private int CalcSimLoss(
        int nHits,
        int availBlock,
        int playerHp,
        int wuppyHp,
        int ostyHp,
        bool intangible,
        bool tungstenRod,
        int beatingRemCap,
        int buffers,
        int thorns,
        int reflect,
        int nFoe,
        ReadOnlySpan<int> foeHp,
        ReadOnlySpan<int> foeBlock,
        ReadOnlySpan<bool> foeCanDie,
        ReadOnlySpan<int> foeExplosive,
        ReadOnlySpan<int> prefixUnpoweredHits = default,
        ReadOnlySpan<int> hitDmgOverride = default,
        int flameBarrier = 0,
        int playerDoom = 0,
        int selfUnblockableCount = 0,
        int selfUnblockableDmg = 0,
        ReadOnlySpan<bool> foeDeadOverride = default,
        ReadOnlySpan<int> midTurnUnpoweredHits = default,
        int eotBlockSplit = -1,
        bool allFoesDeadAfterMidTurn = false,
        bool playerGambit = false)
    {
        int curBlock = eotBlockSplit >= 0 ? Math.Max(0, availBlock - eotBlockSplit) : availBlock;
        int curWuppy = wuppyHp;
        int curOsty = ostyHp;
        int curBuffers = buffers;
        int curRemCap = beatingRemCap;
        int totalLoss = 0;

        bool doThornsReflect = ((Options.UseThornsTruncCalc && (thorns > 0 || reflect > 0)) || (Options.CalcClassTruthMisc && flameBarrier > 0)) && nFoe > 0;
        Span<int> simHp = stackalloc int[doThornsReflect ? nFoe : 0];
        Span<int> simBlk = stackalloc int[doThornsReflect ? nFoe : 0];
        Span<bool> simDead = stackalloc bool[doThornsReflect ? nFoe : 0];
        if (doThornsReflect)
        {
            for (int f = 0; f < nFoe; f++)
            {
                simHp[f] = foeHp[f];
                simBlk[f] = foeBlock[f];
                simDead[f] = !foeDeadOverride.IsEmpty && foeDeadOverride[f];
            }
        }

        void ApplyHit(int dmg, bool powered, bool unblockable, out int blocked)
        {
            blocked = 0;
            int rem = dmg;
            if (rem <= 0)
            {
                return;
            }
            if (Options.CalcBlockAndLethalGuards && intangible && rem > 1)
            {
                rem = 1;
            }
            if (powered && curWuppy > 0)
            {
                int wAbsorb = Math.Min(curWuppy, rem);
                curWuppy -= wAbsorb;
                rem -= wAbsorb;
                if (rem <= 0)
                {
                    return;
                }
            }
            if (!unblockable)
            {
                int blk = Math.Min(curBlock, rem);
                curBlock -= blk;
                rem -= blk;
                blocked = blk;
            }
            if (rem <= 0)
            {
                return;
            }
            if (powered && curOsty > 0)
            {
                int absorb = Math.Min(curOsty, rem);
                curOsty -= absorb;
                rem -= absorb;
                if (rem <= 0)
                {
                    return;
                }
            }
            if (!Options.CalcBlockAndLethalGuards && intangible && rem > 1)
            {
                rem = 1;
            }
            if (tungstenRod && rem > 0)
            {
                rem = Math.Max(0, rem - 1);
            }
            if (curRemCap != int.MaxValue && rem > curRemCap)
            {
                rem = curRemCap;
            }
            if (rem > 0 && curBuffers > 0)
            {
                curBuffers--;
                rem = 0;
            }
            if (rem > 0)
            {
                totalLoss += rem;
                if (powered && playerGambit)
                {
                    // TheGambitPower.AfterDamageReceived: any unblocked powered attack damage (> 0, even 1 under Intangible) kills Owner immediately.
                    totalLoss = Math.Max(totalLoss, playerHp);
                }
                if (curRemCap != int.MaxValue)
                {
                    curRemCap = Math.Max(0, curRemCap - rem);
                }
            }
        }

        // Self HpLoss cards played during the player's turn (e.g. BloodWall) resolve BEFORE end-of-turn effects and player Doom.
        for (int u = 0; u < selfUnblockableCount; u++)
        {
            ApplyHit(selfUnblockableDmg, powered: false, unblockable: true, out _);
            if (totalLoss >= playerHp)
            {
                return totalLoss;
            }
        }

        // Mid-turn unpowered hits (e.g. ExplosivePower from mid-turn orb-evoke kills) fire BEFORE EOT block and BEFORE combat victory check!
        for (int m = 0; m < midTurnUnpoweredHits.Length; m++)
        {
            ApplyHit(midTurnUnpoweredHits[m], powered: false, unblockable: false, out _);
            if (totalLoss >= playerHp)
            {
                return totalLoss;
            }
        }

        // If mid-turn orb evokes truly killed all living enemies (with no revive/phase powers), combat ends before EOT effects & enemy attacks.
        if (allFoesDeadAfterMidTurn)
        {
            return totalLoss;
        }

        if (eotBlockSplit > 0)
        {
            curBlock += eotBlockSplit;
        }

        // Newly triggered DoTurnEnd hand effects (e.g. WitheringPresencePower adding Wither to hand) resolve
        // at end of player turn BEFORE Constrict / Insatiable / Disintegration and BEFORE enemy attacks.
        for (int p = 0; p < prefixUnpoweredHits.Length; p++)
        {
            ApplyHit(prefixUnpoweredHits[p], powered: false, unblockable: false, out _);
        }

        bool useOverride = !hitDmgOverride.IsEmpty;
        if (playerDoom > 0)
        {
            // Phase 1: DoTurnEnd hand hits + pre-Doom AfterSideTurnEnd hits (all unpowered, non-foe).
            for (int i = 0; i < nHits; i++)
            {
                if (!_hitBeforePlayerDoom[i])
                {
                    continue;
                }
                int dmg = useOverride ? hitDmgOverride[i] : _hitDmg[i];
                ApplyHit(dmg, _hitPowered[i], _hitUnblockable[i], out _);
            }
            // DoomPower.AfterSideTurnEnd: CreatureCmd.Kill ignores Block / Osty / Wuppy / Buffer / Intangible / TungstenRod / BeatingRemnant.
            if (playerHp - totalLoss <= playerDoom)
            {
                return playerHp;
            }
        }

        for (int i = 0; i < nHits; i++)
        {
            if (playerDoom > 0 && _hitBeforePlayerDoom[i])
            {
                continue;
            }
            int sf = _hitSourceFoe[i];
            if (sf >= 0 && !foeDeadOverride.IsEmpty && foeDeadOverride[sf])
            {
                continue;
            }
            if (doThornsReflect && sf >= 0 && simDead[sf])
            {
                continue;
            }
            // BeforeDamageReceived: ThornsPower hits attacker before ApplyDamageResults (current hit still lands; subsequent hits stop if attacker dies).
            if (doThornsReflect && Options.UseThornsTruncCalc && thorns > 0 && _hitPowered[i] && sf >= 0 && foeCanDie[sf] && !simDead[sf])
            {
                int td = thorns;
                int tb = Math.Min(simBlk[sf], td);
                simBlk[sf] -= tb;
                td -= tb;
                simHp[sf] -= td;
                if (simHp[sf] <= 0)
                {
                    simDead[sf] = true;
                    if (foeExplosive[sf] > 0)
                    {
                        int expDmg = Options.CalcSteamEruption && intangible ? Math.Min(foeExplosive[sf], 1) : foeExplosive[sf];
                        ApplyHit(expDmg, powered: false, unblockable: false, out _);
                    }
                }
            }
            int dmg = useOverride ? hitDmgOverride[i] : _hitDmg[i];
            ApplyHit(dmg, _hitPowered[i], _hitUnblockable[i], out int blocked);
            // AfterDamageReceived: ReflectPower (when blocked > 0) & FlameBarrierPower (on any powered attack) deal unpowered recoil if player survived.
            int afterRecoil = (Options.UseThornsTruncCalc && reflect > 0 && blocked > 0 ? blocked : 0)
                + (Options.CalcClassTruthMisc && flameBarrier > 0 ? flameBarrier : 0);
            if (doThornsReflect && afterRecoil > 0 && _hitPowered[i] && sf >= 0 && foeCanDie[sf] && !simDead[sf] && totalLoss < playerHp)
            {
                int rd = afterRecoil;
                int rb = Math.Min(simBlk[sf], rd);
                simBlk[sf] -= rb;
                rd -= rb;
                simHp[sf] -= rd;
                if (simHp[sf] <= 0)
                {
                    simDead[sf] = true;
                    if (foeExplosive[sf] > 0)
                    {
                        int expDmg = Options.CalcSteamEruption && intangible ? Math.Min(foeExplosive[sf], 1) : foeExplosive[sf];
                        ApplyHit(expDmg, powered: false, unblockable: false, out _);
                    }
                }
            }
        }
        return totalLoss;
    }

    private void CalcCombat()
    {
        int[] g = _w.Global;
        if (g[Gl.InCombat] != 1)
        {
            return;
        }
        int actingSeat = g[Gl.ActingSeat];
        int nSeats = _w.Count(T.Seats);
        Span<int> targetSeats = stackalloc int[SchemaX1.TurnMaxRows];
        int nTargetSeats = 0;
        if (actingSeat >= 0)
        {
            if (actingSeat < nSeats)
            {
                int p = _w.Get(T.Seats, actingSeat, SeatC.CreatureRow);
                if (p >= 0 && _w.Get(T.Creatures, p, CreatureC.Alive) == 1 && _w.Get(T.Seats, actingSeat, SeatC.PrivateVisible) == 1)
                {
                    targetSeats[nTargetSeats++] = actingSeat;
                }
            }
        }
        else
        {
            // Co-op simultaneous combat (acting_seat == -1): emit TURN for each active seat that can act (up to TurnMaxRows = 4)
            for (int s = 0; s < nSeats && nTargetSeats < SchemaX1.TurnMaxRows; s++)
            {
                int p = _w.Get(T.Seats, s, SeatC.CreatureRow);
                if (p >= 0 && _w.Get(T.Creatures, p, CreatureC.Alive) == 1
                    && _w.Get(T.Seats, s, SeatC.PrivateVisible) == 1
                    && _w.Get(T.Seats, s, SeatC.ReadyToEndTurn) == 0)
                {
                    targetSeats[nTargetSeats++] = s;
                }
            }
            if (nTargetSeats == 0)
            {
                for (int s = 0; s < nSeats && nTargetSeats < SchemaX1.TurnMaxRows; s++)
                {
                    int p = _w.Get(T.Seats, s, SeatC.CreatureRow);
                    if (p >= 0 && _w.Get(T.Creatures, p, CreatureC.Alive) == 1 && _w.Get(T.Seats, s, SeatC.PrivateVisible) == 1)
                    {
                        targetSeats[nTargetSeats++] = s;
                    }
                }
            }
        }
        if (nTargetSeats == 0)
        {
            return;
        }

        int nCr = _w.Count(T.Creatures);
        if (_calcFoeOf.Length < nCr)
        {
            _calcFoeOf = new int[Math.Max(nCr, _calcFoeOf.Length * 2)];
        }
        // ---- FOE rows: living enemies in CREATURES row order ----
        int nFoe = 0, nHittable = 0;
        for (int r = 0; r < nCr; r++)
        {
            _calcFoeOf[r] = -1;
            int kind = _w.Get(T.Creatures, r, CreatureC.Kind);
            bool alive = _w.Get(T.Creatures, r, CreatureC.Alive) == 1;
            if (kind == CreatureKind.Enemy && alive)
            {
                if (nFoe == SchemaX1.FoeMaxRows)
                {
                    throw new InvalidOperationException("calc: more than " + SchemaX1.FoeMaxRows + " living enemies");
                }
                _calcFoeOf[r] = nFoe;
                _calcFoes[nFoe++] = r;
                if (_w.Get(T.Creatures, r, CreatureC.Hittable) == 1)
                {
                    nHittable++;
                }
            }
        }

        // ---- enemy powers & heal intents (shared across seats) ----
        Span<bool> guarded = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<bool> nonSlipperyGuarded = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<bool> deathGuarded = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<bool> nonDeathDmgGuarded = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<bool> foeAdaptable = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<bool> foeReattach = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<bool> foeHeals = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<int> hardenedShellRem = stackalloc int[SchemaX1.FoeMaxRows];
        Span<int> foeSlippery = stackalloc int[SchemaX1.FoeMaxRows];
        Span<int> doomAmt = stackalloc int[SchemaX1.FoeMaxRows];
        Span<int> foeExplosive = stackalloc int[SchemaX1.FoeMaxRows];
        Span<int> foeSteamEruption = stackalloc int[SchemaX1.FoeMaxRows];
        Span<int> foeVitalSpark = stackalloc int[SchemaX1.FoeMaxRows];
        Span<int> foeEnrage = stackalloc int[SchemaX1.FoeMaxRows];
        guarded.Clear();
        nonSlipperyGuarded.Clear();
        deathGuarded.Clear();
        nonDeathDmgGuarded.Clear();
        foeAdaptable.Clear();
        foeReattach.Clear();
        foeHeals.Clear();
        foeSlippery.Clear();
        doomAmt.Clear();
        foeExplosive.Clear();
        foeSteamEruption.Clear();
        foeVitalSpark.Clear();
        foeEnrage.Clear();
        for (int f = 0; f < nFoe; f++)
        {
            hardenedShellRem[f] = int.MaxValue;
        }
        int reattachAliveCount = 0;
        int nPw = _w.Count(T.Powers);
        int allyCount = _cs!._allies.Count;
        for (int i = 0; i < nPw; i++)
        {
            int owner = _w.Get(T.Powers, i, PowerC.OwnerRow);
            int f = _calcFoeOf[owner];
            if (f < 0)
            {
                continue;
            }
            int id = _w.Get(T.Powers, i, PowerC.PowerId);
            if (id == _cHardenedShell)
            {
                guarded[f] = true;
                nonSlipperyGuarded[f] = true;
                nonDeathDmgGuarded[f] = true;
                int rem = Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                if (rem < hardenedShellRem[f])
                {
                    hardenedShellRem[f] = rem;
                }
            }
            else if (id == _cSlippery)
            {
                guarded[f] = true;
                foeSlippery[f] += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
            }
            else if (id == _cBuffer || id == _cIntangible
                     || (id == _cHardToKill && _cHardToKill > 0)
                     || (id == _cCurlUp && _cCurlUp > 0))
            {
                guarded[f] = true;
                nonSlipperyGuarded[f] = true;
                nonDeathDmgGuarded[f] = true;
            }
            else if (id == _cAdaptable && _cAdaptable > 0)
            {
                guarded[f] = true;
                nonSlipperyGuarded[f] = true;
                deathGuarded[f] = true;
                foeAdaptable[f] = true;
            }
            else if (id == _cIllusion && _cIllusion > 0)
            {
                guarded[f] = true;
                nonSlipperyGuarded[f] = true;
                deathGuarded[f] = true;
                nonDeathDmgGuarded[f] = true;
            }
            else if (id == _cSkittish)
            {
                int ei = owner - allyCount;
                SkittishPower? sk = ei >= 0 && ei < _cs._enemies.Count ? _cs._enemies[ei].GetPower<SkittishPower>() : null;
                if (sk == null || !sk.HasGainedBlockThisTurn)
                {
                    guarded[f] = true;
                    nonSlipperyGuarded[f] = true;
                    nonDeathDmgGuarded[f] = true;
                }
            }
            else if (id == _cReattach && _cReattach > 0)
            {
                if (!foeReattach[f])
                {
                    foeReattach[f] = true;
                    reattachAliveCount++;
                }
            }
            else if (id == _cDoom && _cDoom > 0)
            {
                doomAmt[f] += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
            }
            else if (id == _cExplosive && _cExplosive > 0)
            {
                foeExplosive[f] += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
            }
            else if (id == _cSteamEruption && _cSteamEruption > 0)
            {
                foeSteamEruption[f] += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
            }
            else if (id == _cVitalSpark && _cVitalSpark > 0)
            {
                foeVitalSpark[f] += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
            }
            else if (id == _cEnrage && _cEnrage > 0)
            {
                foeEnrage[f] += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
            }
        }
        if (reattachAliveCount >= 2)
        {
            for (int f = 0; f < nFoe; f++)
            {
                if (foeReattach[f])
                {
                    guarded[f] = true;
                    nonSlipperyGuarded[f] = true;
                    deathGuarded[f] = true;
                }
            }
        }
        int nIt = _w.Count(T.Intents);
        if (_cHealIntent > 0)
        {
            for (int i = 0; i < nIt; i++)
            {
                int f = _calcFoeOf[_w.Get(T.Intents, i, IntentC.OwnerRow)];
                if (f >= 0 && _w.Get(T.Intents, i, IntentC.IntentType) == _cHealIntent)
                {
                    foeHeals[f] = true;
                }
            }
        }

        for (int si = 0; si < nTargetSeats; si++)
        {
            CalcCombatSeat(targetSeats[si], emitFoe: si == 0, nCr, nFoe, nHittable, guarded, nonSlipperyGuarded, deathGuarded, nonDeathDmgGuarded, foeAdaptable, hardenedShellRem, foeSlippery, doomAmt, foeHeals, foeExplosive, foeSteamEruption, foeVitalSpark, foeEnrage, foeReattach, reattachAliveCount);
        }
    }

    private void CalcCombatSeat(int s, bool emitFoe, int nCr, int nFoe, int nHittable,
        ReadOnlySpan<bool> guarded, ReadOnlySpan<bool> nonSlipperyGuarded, ReadOnlySpan<bool> deathGuarded, ReadOnlySpan<bool> nonDeathDmgGuarded, ReadOnlySpan<bool> foeAdaptable, ReadOnlySpan<int> hardenedShellRem, ReadOnlySpan<int> foeSlippery, ReadOnlySpan<int> doomAmt, ReadOnlySpan<bool> foeHeals, ReadOnlySpan<int> foeExplosive,
        ReadOnlySpan<int> foeSteamEruption, ReadOnlySpan<int> foeVitalSpark, ReadOnlySpan<int> foeEnrage, ReadOnlySpan<bool> foeReattach, int reattachAliveCount)
    {
        int[] g = _w.Global;
        int p = _w.Get(T.Seats, s, SeatC.CreatureRow);
        Player player = _run.Players[s];
        PlayerCombatState? pcs = player.PlayerCombatState;
        if (pcs == null)
        {
            return;
        }
        bool playerSide = g[Gl.CombatSide] == _cPlayerSide;
        int cardsPlayedTurn = Math.Max(0, _w.Get(T.Seats, s, SeatC.CardsPlayedTurn));
        int attacksPlayedTurn = Math.Max(0, _w.Get(T.Seats, s, SeatC.AttacksPlayedTurn));
        int skillsPlayedTurn = Math.Max(0, _w.Get(T.Seats, s, SeatC.SkillsPlayedTurn));

        // ---- pets (Osty / DieForYou, Wuppy / WuppysLoyalty) ----
        bool pet = false;
        int ostyHp = 0;
        int wuppyHp = 0;
        for (int r = 0; r < nCr; r++)
        {
            if (_w.Get(T.Creatures, r, CreatureC.Kind) == CreatureKind.Pet
                && _w.Get(T.Creatures, r, CreatureC.Alive) == 1
                && _w.Get(T.Creatures, r, CreatureC.Seat) == s)
            {
                pet = true;
                int pOff = _w.Get(T.Creatures, r, CreatureC.PowerOff);
                int pCnt = _w.Get(T.Creatures, r, CreatureC.PowerCnt);
                bool hasDieForYou = false;
                bool hasWuppyLoyalty = false;
                if (pOff >= 0)
                {
                    for (int k = 0; k < pCnt; k++)
                    {
                        int pid = _w.Get(T.Powers, pOff + k, PowerC.PowerId);
                        if (_cDieForYou > 0 && pid == _cDieForYou)
                        {
                            hasDieForYou = true;
                        }
                        if (Options.UseWuppyCalc && _cWuppysLoyalty > 0 && pid == _cWuppysLoyalty)
                        {
                            hasWuppyLoyalty = true;
                        }
                    }
                }
                int php = _w.Get(T.Creatures, r, CreatureC.Hp);
                if (php > 0)
                {
                    if (hasDieForYou)
                    {
                        ostyHp += php;
                    }
                    if (hasWuppyLoyalty)
                    {
                        wuppyHp += php;
                    }
                }
            }
        }

        // ---- powers of P (and teammate EnsemblePower / ExtraTurnPower) ----
        int plating = 0, constrict = 0, nPlating = 0, nConstrict = 0, constrictOrder = int.MaxValue;
        int accuracy = 0, strength = 0, phantomBlades = 0;
        int buffers = 0;
        int dupStacks = 0, thorns = 0, reflect = 0, flameBarrier = 0;
        int artifact = 0, stretchAmt = 0;
        int echoAmt = 0, unmovAmt = 0, lethalityAmt = 0;
        int shadowmeldAmt = 0, shadowmeldOrder = -1;
        int playerDoom = 0, playerDoomOrder = -1;
        int consumingShadowAmt = 0, consumingShadowOrder = -1, thunderAmt = 0;
        bool intangible = false, corruption = false, hasNoDraw = false, hasExtraTurn = false;
        int hailstormAmt = 0, demiseAmt = 0, magicBombTotal = 0, insatiableAmt = 0, disintegrationAmt = 0;
        CalcReplayBudget replay = default;
        CalcOnceBlockInfo onceBlk = default;
        CalcOnceDmgInfo onceDmg = default;
        CalcLimits limits = new CalcLimits { MaxCards = int.MaxValue, MaxSkills = int.MaxValue, MaxBound = int.MaxValue };
        bool hasChainsOfBinding = Options.Calc6Truth && FindPowerFast<ChainsOfBindingPower>(player.Creature) != null;
        int boundRemainingThisTurn = hasChainsOfBinding ? (HasPlayedBoundCardThisTurn(player) ? 0 : 1) : 0;
        if (hasChainsOfBinding)
        {
            limits.MaxBound = boundRemainingThisTurn;
        }
        int boundInHandCount = 0;
        int boundPlayableCount = 0;
        int nHits = 0;
        Span<int> earlyPowerHitIdx = stackalloc int[16];
        Span<int> earlyPowerHitOrd = stackalloc int[16];
        int nEarlyPowerHits = 0;

        int nPw = _w.Count(T.Powers);
        for (int i = 0; i < nPw; i++)
        {
            int owner = _w.Get(T.Powers, i, PowerC.OwnerRow);
            int id = _w.Get(T.Powers, i, PowerC.PowerId);
            if (owner == p)
            {
                if (id == _cPlating)
                {
                    plating = _w.Get(T.Powers, i, PowerC.Amount);
                    nPlating++;
                }
                else if (id == _cConstrict)
                {
                    constrict = _w.Get(T.Powers, i, PowerC.Amount);
                    constrictOrder = _w.Get(T.Powers, i, PowerC.Order);
                    nConstrict++;
                }
                else if (id == _cBuffer)
                {
                    buffers += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (id == _cIntangible)
                {
                    intangible = true;
                }
                else if (id == _cAccuracy && _cAccuracy > 0)
                {
                    accuracy += _w.Get(T.Powers, i, PowerC.Amount);
                }
                else if (id == _cStrength && _cStrength > 0)
                {
                    strength += _w.Get(T.Powers, i, PowerC.Amount);
                }
                else if (id == _cPhantomBlades && _cPhantomBlades > 0)
                {
                    phantomBlades += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (id == _cCorruption && _cCorruption > 0)
                {
                    corruption = true;
                }
                else if (id == _cVoidForm && _cVoidForm > 0)
                {
                    int vfAmt = Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                    VoidFormPower? vf = player.Creature.GetPower<VoidFormPower>();
                    IReadOnlyList<CardModel> hCards = pcs.Hand.Cards;
                    if (vf != null && vfAmt > 0 && hCards.Count > 0 && vf.TryModifyEnergyCostInCombatLate(hCards[0], 99m, out _))
                    {
                        int vfPlayed = cardsPlayedTurn;
                        if (Options.CalcNecroRegentTruth)
                        {
                            vfPlayed = 0;
                            List<CombatHistoryEntry> entries = CombatManager.Instance.History._entries;
                            for (int hi = 0; hi < entries.Count; hi++)
                            {
                                if (entries[hi] is CardPlayFinishedEntry fe
                                    && fe.HappenedThisTurn(_cs!)
                                    && fe.CardPlay.Player == player
                                    && !fe.CardPlay.IsAutoPlay
                                    && fe.CardPlay.IsLastInSeries)
                                {
                                    vfPlayed++;
                                }
                            }
                        }
                        limits.FreeAnyBoth += Math.Max(1, vfAmt - vfPlayed);
                    }
                }
                else if (id == _cFreeCard && _cFreeCard > 0)
                {
                    limits.FreeAnyEng += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (id == _cFreeAttack && _cFreeAttack > 0)
                {
                    limits.FreeAtk += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (id == _cFreeSkill && _cFreeSkill > 0)
                {
                    limits.FreeSkl += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (id == _cFreePower && _cFreePower > 0)
                {
                    limits.FreePwr += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (id == _cVeilpiercer && _cVeilpiercer > 0)
                {
                    limits.FreeEth += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (id == _cRinging && _cRinging > 0)
                {
                    limits.MaxCards = Math.Min(limits.MaxCards, Math.Max(0, 1 - cardsPlayedTurn));
                }
                else if (id == _cSloth && _cSloth > 0)
                {
                    int slothPlayed = Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                    int pnv = _w.CollectVarsOf(T.Powers, i, _calcVarIdx);
                    int slothLim = (_cAmount > 0 && CalcVar(pnv, _cAmount, -1, out int sl) && sl > 0) ? sl : 3;
                    limits.MaxCards = Math.Min(limits.MaxCards, Math.Max(0, slothLim - slothPlayed));
                }
                else if (id == _cEncore && _cEncore > 0)
                {
                    limits.MaxCards = Math.Min(limits.MaxCards, Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount)));
                }
                else if (id == _cSmoggy && _cSmoggy > 0)
                {
                    limits.MaxSkills = Math.Min(limits.MaxSkills, skillsPlayedTurn == 0 ? 1 : 0);
                }
                else if (id == _cHailstorm && _cHailstorm > 0)
                {
                    hailstormAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (id == _cMagicBomb && _cMagicBomb > 0)
                {
                    int applierRow = _w.Get(T.Powers, i, PowerC.ApplierRow);
                    if (applierRow >= 0 && _w.Get(T.Creatures, applierRow, CreatureC.Alive) == 1)
                    {
                        int amt = Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                        if (amt > 0)
                        {
                            magicBombTotal += amt;
                            if (playerSide)
                            {
                                if (nEarlyPowerHits < earlyPowerHitIdx.Length)
                                {
                                    earlyPowerHitIdx[nEarlyPowerHits] = nHits;
                                    earlyPowerHitOrd[nEarlyPowerHits] = _w.Get(T.Powers, i, PowerC.Order);
                                    nEarlyPowerHits++;
                                }
                                AddCalcHit(ref nHits, amt, poweredAttack: false, unblockable: false);
                            }
                        }
                    }
                }
                else if (id == _cDemise && _cDemise > 0)
                {
                    int amt = Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                    if (amt > 0)
                    {
                        demiseAmt += amt;
                        if (playerSide)
                        {
                            if (nEarlyPowerHits < earlyPowerHitIdx.Length)
                            {
                                earlyPowerHitIdx[nEarlyPowerHits] = nHits;
                                earlyPowerHitOrd[nEarlyPowerHits] = _w.Get(T.Powers, i, PowerC.Order);
                                nEarlyPowerHits++;
                            }
                            AddCalcHit(ref nHits, amt, poweredAttack: false, unblockable: true);
                        }
                    }
                }
                else if (id == _cInsatiableDominion && _cInsatiableDominion > 0)
                {
                    int pnv = _w.CollectVarsOf(T.Powers, i, _calcVarIdx);
                    int dmg = CalcVar(pnv, _cDamage, -1, out int shownDmg)
                        ? shownDmg
                        : Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                    if (dmg > 0)
                    {
                        insatiableAmt += dmg;
                    }
                }
                else if (Options.UseDisintegrationFix && id == _cDisintegration && _cDisintegration > 0)
                {
                    int dmg = Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                    if (dmg > 0)
                    {
                        disintegrationAmt += dmg;
                    }
                }
                else if (Options.UseDupPotionCalc && id == _cDuplication && _cDuplication > 0)
                {
                    dupStacks += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.UseThornsTruncCalc && id == _cThorns && _cThorns > 0)
                {
                    thorns += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.UseThornsTruncCalc && id == _cReflect && _cReflect > 0)
                {
                    reflect += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcTainted && id == _cArtifact && _cArtifact > 0)
                {
                    artifact += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcFoolStretchOnce && id == _cStretch && _cStretch > 0)
                {
                    stretchAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcReplayPowers && id == _cEchoForm && _cEchoForm > 0)
                {
                    echoAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcReplayPowers && id == _cBurst && _cBurst > 0)
                {
                    replay.SkillBurst += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcReplayPowers && id == _cOneTwoPunch && _cOneTwoPunch > 0)
                {
                    replay.AtkOneTwo += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcReplayPowers && id == _cKiVerse && _cKiVerse > 0)
                {
                    replay.WahChoKi += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcOnceModifiers && id == _cUnmovable && _cUnmovable > 0)
                {
                    unmovAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcOnceModifiers && id == _cLethality && _cLethality > 0)
                {
                    lethalityAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcOnceModifiers && id == _cVigor && _cVigor > 0)
                {
                    onceDmg.VigorAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcOnceModifiers && id == _cGigantification && _cGigantification > 0)
                {
                    onceDmg.GigantRem += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcOnceModifiers && id == _cAim && _cAim > 0)
                {
                    onceDmg.AimAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcOnceModifiers && id == _cQuietus && _cQuietus > 0)
                {
                    onceDmg.QuietusAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcBlockAndLethalGuards && id == _cShadowmeld && _cShadowmeld > 0)
                {
                    shadowmeldAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                    shadowmeldOrder = _w.Get(T.Powers, i, PowerC.Order);
                }
                else if (Options.CalcBlockAndLethalGuards && id == _cNoDraw && _cNoDraw > 0)
                {
                    hasNoDraw = true;
                }
                else if (Options.CalcNecroRegentTruth && id == _cDoom && _cDoom > 0)
                {
                    playerDoom += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                    playerDoomOrder = _w.Get(T.Powers, i, PowerC.Order);
                }
                else if (Options.CalcClassTruthMisc && id == _cFlameBarrier && _cFlameBarrier > 0)
                {
                    flameBarrier += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcClassTruthMisc && id == _cConsumingShadow && _cConsumingShadow > 0)
                {
                    consumingShadowAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                    consumingShadowOrder = _w.Get(T.Powers, i, PowerC.Order);
                }
                else if (Options.CalcClassTruthMisc && id == _cThunder && _cThunder > 0)
                {
                    thunderAmt += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
                }
                else if (Options.CalcClassTruthMisc && id == _cExtraTurn && _cExtraTurn > 0 && _w.Get(T.Powers, i, PowerC.Amount) > 0)
                {
                    hasExtraTurn = true;
                }
            }
            else if (id == _cEnsemble && _cEnsemble > 0
                     && _w.Get(T.Creatures, owner, CreatureC.Kind) == CreatureKind.Player
                     && _w.Get(T.Creatures, owner, CreatureC.Alive) == 1)
            {
                limits.FreeAnyEng += Math.Max(0, _w.Get(T.Powers, i, PowerC.Amount));
            }
            else if (Options.CalcClassTruthMisc && id == _cExtraTurn && _cExtraTurn > 0
                     && _w.Get(T.Powers, i, PowerC.Amount) > 0
                     && _w.Get(T.Creatures, owner, CreatureC.Kind) == CreatureKind.Player
                     && _w.Get(T.Creatures, owner, CreatureC.Alive) == 1)
            {
                hasExtraTurn = true;
            }
        }
        if (nPlating > 1 || nConstrict > 1)
        {
            throw new InvalidOperationException($"calc: player has {nPlating} PLATING / {nConstrict} CONSTRICT power rows");
        }
        if (Options.CalcNecroRegentTruth && playerDoom > 0)
        {
            for (int hi = 0; hi < nEarlyPowerHits; hi++)
            {
                if (earlyPowerHitOrd[hi] < playerDoomOrder)
                {
                    _hitBeforePlayerDoom[earlyPowerHitIdx[hi]] = true;
                }
            }
        }
        replay.AnyDup = dupStacks;
        if (Options.CalcReplayPowers && echoAmt > 0)
        {
            int firstStarted = 0;
            List<CombatHistoryEntry> entries = CombatManager.Instance.History._entries;
            for (int hi = 0; hi < entries.Count; hi++)
            {
                if (entries[hi] is CardPlayStartedEntry se
                    && se.Actor == player.Creature
                    && se.CardPlay.IsFirstInSeries
                    && se.HappenedThisTurn(_cs!))
                {
                    firstStarted++;
                }
            }
            replay.AnyEcho = Math.Max(0, echoAmt - firstStarted);
        }
        if (Options.CalcOnceModifiers)
        {
            if (unmovAmt > 0)
            {
                int distinctBlkPlays = CountDistinctBlockCardPlaysThisTurn(player);
                onceBlk.UnmovRem = Math.Max(0, unmovAmt - distinctBlkPlays);
            }
            if (lethalityAmt > 0)
            {
                bool anyAtkStarted = false;
                List<CombatHistoryEntry> entries = CombatManager.Instance.History._entries;
                for (int hi = 0; hi < entries.Count; hi++)
                {
                    if (entries[hi] is CardPlayStartedEntry se
                        && se.HappenedThisTurn(_cs!)
                        && se.CardPlay.Card.Type == CardType.Attack
                        && se.CardPlay.Player == player)
                    {
                        anyAtkStarted = true;
                        break;
                    }
                }
                onceDmg.LethalityLive = !anyAtkStarted;
            }
        }

        // ---- WitheringPresencePower (Aeonglass): per-card counter -> Wither in hand at EOT ----
        Span<int> witherCardsLeft = stackalloc int[8];
        int nWitherPw = 0;
        int nextWitherDmg = 3;
        if (Options.CalcWitheringPresence && playerSide && _cs != null)
        {
            int totalWitherUpgrades = 0;
            IReadOnlyList<Creature> enemies = _cs._enemies;
            for (int ei = 0; ei < enemies.Count; ei++)
            {
                Creature en = enemies[ei];
                if (!en.IsAlive)
                {
                    continue;
                }
                if (en.Monster is Aeonglass ae)
                {
                    totalWitherUpgrades += Math.Max(0, ae.WitherUpgradeCount);
                }
                IReadOnlyList<PowerModel> epws = en.Powers;
                for (int pi = 0; pi < epws.Count; pi++)
                {
                    if (epws[pi] is WitheringPresencePower wp && wp.Target == player.Creature && nWitherPw < witherCardsLeft.Length)
                    {
                        witherCardsLeft[nWitherPw++] = Math.Max(1, wp.DisplayAmount);
                    }
                }
            }
            nextWitherDmg = 3 * (1 + totalWitherUpgrades);
        }

        // ---- relics of seat s ----
        bool orichalcum = false, fakeOrichalcum = false, cloakClasp = false, rippleBasin = false, goldPlatedCables = false;
        bool tungstenRod = false, beatingRemnant = false;
        int chemXBonus = 0;
        int nRel = _w.Count(T.Relics);
        for (int i = 0; i < nRel; i++)
        {
            if (_w.Get(T.Relics, i, RelicC.Seat) != s || _w.Get(T.Relics, i, RelicC.Zone) != ItemZone.Owned)
            {
                continue;
            }
            int id = _w.Get(T.Relics, i, RelicC.RelicId);
            if (id == _cOrichalcum)
            {
                orichalcum = true;
            }
            else if (id == _cFakeOrichalcum && _cFakeOrichalcum > 0)
            {
                fakeOrichalcum = true;
            }
            else if (id == _cCloakClasp && _cCloakClasp > 0)
            {
                cloakClasp = true;
            }
            else if (id == _cRippleBasin && _cRippleBasin > 0)
            {
                rippleBasin = true;
            }
            else if (id == _cGoldPlatedCables && _cGoldPlatedCables > 0)
            {
                goldPlatedCables = true;
            }
            else if (id == _cTungstenRod)
            {
                tungstenRod = true;
            }
            else if (id == _cBeatingRemnant)
            {
                beatingRemnant = true;
            }
            else if (id == _cBrilliantScarf && _cBrilliantScarf > 0 && _cRelicActive > 0
                     && _w.Get(T.Relics, i, RelicC.Status) == _cRelicActive)
            {
                limits.FreeAnyBoth += 1;
            }
            else if (id == _cVelvetChoker && _cVelvetChoker > 0)
            {
                int counter = Math.Max(0, _w.Get(T.Relics, i, RelicC.Counter));
                limits.MaxCards = Math.Min(limits.MaxCards, Math.Max(0, 6 - counter));
            }
            else if (Options.CalcReplayPowers && id == _cThrowingAxe && _cThrowingAxe > 0 && _cRelicActive > 0
                     && _w.Get(T.Relics, i, RelicC.Status) == _cRelicActive)
            {
                replay.AnyAxe += 1;
            }
            else if (Options.CalcOnceModifiers && id == _cVambrace && _cVambrace > 0 && _cRelicActive > 0
                     && _w.Get(T.Relics, i, RelicC.Status) == _cRelicActive)
            {
                onceBlk.VambraceRem = 1;
            }
            else if (Options.CalcOnceModifiers && id == _cPaelsLegion && _cPaelsLegion > 0
                     && _w.Get(T.Relics, i, RelicC.Counter) <= 0)
            {
                onceBlk.PaelsRem = 1;
            }
            else if (Options.CalcOnceModifiers && id == _cPenNib && _cPenNib > 0
                     && _w.Get(T.Relics, i, RelicC.Counter) == 9)
            {
                onceDmg.PenNibLive = true;
            }
            else if (Options.CalcNecroRegentTruth && id == _cChemicalX && _cChemicalX > 0)
            {
                chemXBonus += 2;
            }
        }
        if (Options.CalcOnceModifiers)
        {
            onceBlk.SkipMask = (onceBlk.UnmovRem > 0 ? HookCache.OnceBlkSkipUnmovable : 0)
                | (onceBlk.VambraceRem > 0 ? HookCache.OnceBlkSkipVambrace : 0)
                | (onceBlk.PaelsRem > 0 ? HookCache.OnceBlkSkipPaelsLegion : 0);
            onceBlk.Slot0Mult = (onceBlk.UnmovRem > 0 ? 2 : 1) * (onceBlk.VambraceRem > 0 ? 2 : 1) * (onceBlk.PaelsRem > 0 ? 2 : 1);
            onceBlk.Extra2xSlots = Math.Max(0, onceBlk.UnmovRem - 1);
            onceDmg.SkipMask = (onceDmg.VigorAmt > 0 ? HookCache.OnceDmgSkipVigor : 0)
                | (onceDmg.AimAmt > 0 ? HookCache.OnceDmgSkipAim : 0)
                | (onceDmg.QuietusAmt > 0 ? HookCache.OnceDmgSkipQuietus : 0)
                | (onceDmg.LethalityLive ? HookCache.OnceDmgSkipLethality : 0)
                | (onceDmg.PenNibLive ? HookCache.OnceDmgSkipPenNib : 0)
                | (onceDmg.GigantRem > 0 ? HookCache.OnceDmgSkipGigantification : 0);
        }
        bool reduced = pet || buffers > 0 || intangible || tungstenRod || beatingRemnant;
        int beatingRemCap = int.MaxValue;
        if (beatingRemnant)
        {
            int dmgTakenThisRound = 0;
            int round = _cs!.RoundNumber;
            Creature pc = player.Creature;
            List<CombatHistoryEntry> entries = CombatManager.Instance.History._entries;
            for (int i = 0; i < entries.Count; i++)
            {
                if (entries[i] is DamageReceivedEntry de && de.RoundNumber == round && de.Receiver == pc)
                {
                    dmgTakenThisRound += de.Result.UnblockedDamage;
                }
            }
            beatingRemCap = Math.Max(0, _cBeatingRemnantCap - dmgTakenThisRound);
        }

        int hp = CalcCheck(_w.Get(T.Creatures, p, CreatureC.Hp), 1, "TURN.HP");
        int block = CalcCheck(_w.Get(T.Creatures, p, CreatureC.Block), 0, "TURN.BLOCK");

        // ---- Defect Orbs passive block (Frost) & passive dmg (Lightning, Glass + GoldPlatedCables) + ConsumingShadow EvokeLast ----
        int frostBlock = 0, frostCount = 0, lightningPassive = 0, glassPassive = 0;
        int csFrostBlock = 0, csAoeDmg = 0, csSingleDmg = 0;
        Span<int> csDarkPerFoe = stackalloc int[SchemaX1.FoeMaxRows];
        csDarkPerFoe.Clear();
        Span<int> eotAoeHits = stackalloc int[32];
        int nEotAoeHits = 0;
        Span<int> eotSingleHits = stackalloc int[32];
        int nEotSingleHits = 0;
        Span<int> seatOrbOid = stackalloc int[16];
        Span<int> seatOrbPos = stackalloc int[16];
        Span<int> seatOrbPas = stackalloc int[16];
        Span<int> seatOrbEvk = stackalloc int[16];
        int nSeatOrbs = 0;
        if (playerSide)
        {
            int nOrbs = _w.Count(T.Orbs);
            for (int i = 0; i < nOrbs; i++)
            {
                if (_w.Get(T.Orbs, i, OrbC.Seat) != s)
                {
                    continue;
                }
                int oid = _w.Get(T.Orbs, i, OrbC.OrbId);
                int pas = Math.Max(_w.Get(T.Orbs, i, OrbC.Passive), 0);
                int orbPos = _w.Get(T.Orbs, i, OrbC.Pos);
                bool front = goldPlatedCables && orbPos == 0;
                if (Options.CalcClassTruthMisc && consumingShadowAmt > 0 && nSeatOrbs < seatOrbOid.Length)
                {
                    seatOrbOid[nSeatOrbs] = oid;
                    seatOrbPos[nSeatOrbs] = orbPos;
                    seatOrbPas[nSeatOrbs] = pas;
                    seatOrbEvk[nSeatOrbs] = Math.Max(_w.Get(T.Orbs, i, OrbC.Evoke), 0);
                    nSeatOrbs++;
                }
                if (oid == _cFrostOrb && _cFrostOrb > 0)
                {
                    frostCount++;
                    frostBlock += pas + (front ? pas : 0);
                }
                else if (oid == _cLightningOrb && _cLightningOrb > 0)
                {
                    lightningPassive += pas + (front ? pas : 0);
                    if (Options.Calc5Truth)
                    {
                        if (pas > 0 && nEotSingleHits < eotSingleHits.Length) eotSingleHits[nEotSingleHits++] = pas;
                        if (front && pas > 0 && nEotSingleHits < eotSingleHits.Length) eotSingleHits[nEotSingleHits++] = pas;
                    }
                }
                else if (oid == _cGlassOrb && _cGlassOrb > 0)
                {
                    // GlassOrb.Passive decrements its base _passiveVal by 1 (clamped at 0) after the first trigger;
                    // with Gold-Plated Cables and positive Focus when _passiveVal==0, the 2nd trigger deals full Focus!
                    int pas2 = 0;
                    if (Options.UseDefectOrbsCalc && front && orbPos >= 0 && orbPos < pcs.OrbQueue.Orbs.Count && pcs.OrbQueue.Orbs[orbPos] is GlassOrb gOrb)
                    {
                        decimal baseAfter1 = pas > 0 ? Math.Max(0m, gOrb._passiveVal - 1m) : gOrb._passiveVal;
                        pas2 = (int)Math.Max(0m, gOrb.ModifyOrbValue(baseAfter1));
                        glassPassive += pas + pas2;
                    }
                    else
                    {
                        pas2 = front ? Math.Max(0, pas - 1) : 0;
                        glassPassive += pas + pas2;
                    }
                    if (Options.Calc5Truth)
                    {
                        if (pas > 0 && nEotAoeHits < eotAoeHits.Length) eotAoeHits[nEotAoeHits++] = pas;
                        if (front && pas2 > 0 && nEotAoeHits < eotAoeHits.Length) eotAoeHits[nEotAoeHits++] = pas2;
                    }
                }
            }
        }
        if (Options.Calc5Truth && playerSide && frostCount >= 1 && hailstormAmt > 0 && nEotAoeHits < eotAoeHits.Length)
        {
            eotAoeHits[nEotAoeHits++] = hailstormAmt;
        }
        int eotAoeRelicPower = 0;
        if ((Options.Calc4Truth || Options.Calc5Truth) && playerSide)
        {
            int turnNum = pcs.TurnNumber;
            int curHandCount = pcs.Hand.Cards.Count;
            IReadOnlyList<RelicModel> pRelics = player.Relics;
            for (int ri = 0; ri < pRelics.Count; ri++)
            {
                RelicModel rel = pRelics[ri];
                if (rel is StoneCalendar sc && turnNum == sc.DynamicVars["DamageTurn"].IntValue)
                {
                    int d = Math.Max(0, sc.DynamicVars.Damage.IntValue);
                    eotAoeRelicPower += d;
                    if (Options.Calc5Truth && d > 0 && nEotAoeHits < eotAoeHits.Length) eotAoeHits[nEotAoeHits++] = d;
                }
                else if (rel is ScreamingFlagon sf && curHandCount == 0)
                {
                    int d = Math.Max(0, sf.DynamicVars.Damage.IntValue);
                    eotAoeRelicPower += d;
                    if (Options.Calc5Truth && d > 0 && nEotAoeHits < eotAoeHits.Length) eotAoeHits[nEotAoeHits++] = d;
                }
            }
            IReadOnlyList<PowerModel> pPowers = player.Creature.Powers;
            for (int pi = 0; pi < pPowers.Count; pi++)
            {
                if (pPowers[pi] is TheBombPower bomb && bomb.Amount == 1)
                {
                    int d = Math.Max(0, bomb.DynamicVars.Damage.IntValue);
                    eotAoeRelicPower += d;
                    if (Options.Calc5Truth && d > 0 && nEotAoeHits < eotAoeHits.Length) eotAoeHits[nEotAoeHits++] = d;
                }
            }
        }
        int aoePassive = playerSide ? glassPassive + (frostCount >= 1 ? hailstormAmt : 0) + eotAoeRelicPower : 0;
        if (Options.CalcClassTruthMisc && playerSide && consumingShadowAmt > 0 && nSeatOrbs > 0)
        {
            // ConsumingShadowPower.AfterSideTurnEnd evokes the last min(amount, count) orbs AFTER BeforeTurnEnd passives.
            int toEvoke = Math.Min(consumingShadowAmt, nSeatOrbs);
            bool detDark = nHittable == 1 || lightningPassive == 0;
            Span<int> simFoeHp = stackalloc int[nFoe];
            Span<int> simFoeBlk = stackalloc int[nFoe];
            Span<bool> simFoeHit = stackalloc bool[nFoe];
            if (detDark && nHittable > 1)
            {
                for (int f = 0; f < nFoe; f++)
                {
                    int er = _calcFoes[f];
                    int eh = _w.Get(T.Creatures, er, CreatureC.Hp);
                    int eb = Math.Max(0, _w.Get(T.Creatures, er, CreatureC.Block));
                    bool hit = _w.Get(T.Creatures, er, CreatureC.Hittable) == 1;
                    if (hit && eh < 0)
                    {
                        detDark = false;
                        break;
                    }
                    if (hit && aoePassive > 0 && !guarded[f])
                    {
                        int blkUse = Math.Min(eb, aoePassive);
                        eb -= blkUse;
                        eh = Math.Max(0, eh - (aoePassive - blkUse));
                    }
                    else if (hit && aoePassive > 0 && guarded[f])
                    {
                        detDark = false;
                        break;
                    }
                    simFoeHp[f] = eh;
                    simFoeBlk[f] = eb;
                    simFoeHit[f] = hit && eh > 0;
                }
            }
            int soleHittableFoe = -1;
            if (nHittable == 1)
            {
                for (int f = 0; f < nFoe; f++)
                {
                    if (_w.Get(T.Creatures, _calcFoes[f], CreatureC.Hittable) == 1)
                    {
                        soleHittableFoe = f;
                        break;
                    }
                }
            }
            for (int ei = 0; ei < toEvoke; ei++)
            {
                int idx = nSeatOrbs - 1 - ei;
                int oid = seatOrbOid[idx];
                int orbPos = seatOrbPos[idx];
                int pas = seatOrbPas[idx];
                int evk = seatOrbEvk[idx];
                bool front = goldPlatedCables && orbPos == 0;
                if (oid == _cFrostOrb && _cFrostOrb > 0)
                {
                    csFrostBlock += evk;
                }
                else if (oid == _cGlassOrb && _cGlassOrb > 0)
                {
                    int gEvk;
                    if (orbPos >= 0 && orbPos < pcs.OrbQueue.Orbs.Count && pcs.OrbQueue.Orbs[orbPos] is GlassOrb gOrb)
                    {
                        decimal b1 = pas > 0 ? Math.Max(0m, gOrb._passiveVal - 1m) : gOrb._passiveVal;
                        if (front)
                        {
                            int pas2 = (int)Math.Max(0m, gOrb.ModifyOrbValue(b1));
                            b1 = pas2 > 0 ? Math.Max(0m, b1 - 1m) : b1;
                        }
                        gEvk = (int)Math.Max(0m, gOrb.ModifyOrbValue(b1) * 2m);
                    }
                    else
                    {
                        int pAfter = Math.Max(0, pas - (front ? 2 : 1));
                        gEvk = pAfter * 2;
                    }
                    csAoeDmg += gEvk;
                    if (Options.Calc5Truth && gEvk > 0 && nEotAoeHits < eotAoeHits.Length) eotAoeHits[nEotAoeHits++] = gEvk;
                    if (detDark && nHittable > 1 && gEvk > 0)
                    {
                        for (int f = 0; f < nFoe; f++)
                        {
                            if (!simFoeHit[f]) continue;
                            if (guarded[f])
                            {
                                detDark = false;
                                break;
                            }
                            int bu = Math.Min(simFoeBlk[f], gEvk);
                            simFoeBlk[f] -= bu;
                            simFoeHp[f] = Math.Max(0, simFoeHp[f] - (gEvk - bu));
                            if (simFoeHp[f] <= 0) simFoeHit[f] = false;
                        }
                    }
                }
                else if (oid == _cLightningOrb && _cLightningOrb > 0)
                {
                    if (nHittable == 1)
                    {
                        csSingleDmg += evk + thunderAmt;
                        if (Options.Calc5Truth)
                        {
                            if (evk > 0 && nEotSingleHits < eotSingleHits.Length) eotSingleHits[nEotSingleHits++] = evk;
                            if (thunderAmt > 0 && nEotSingleHits < eotSingleHits.Length) eotSingleHits[nEotSingleHits++] = thunderAmt;
                        }
                    }
                    else
                    {
                        detDark = false;
                    }
                }
                else if (oid == _cDarkOrb && _cDarkOrb > 0)
                {
                    int postDarkEvk = evk + pas * (front ? 2 : 1);
                    if (nHittable == 1 && soleHittableFoe >= 0)
                    {
                        csDarkPerFoe[soleHittableFoe] += postDarkEvk;
                    }
                    else if (detDark && nHittable > 1)
                    {
                        int bestF = -1;
                        int bestHp = int.MaxValue;
                        for (int f = 0; f < nFoe; f++)
                        {
                            if (simFoeHit[f] && simFoeHp[f] < bestHp)
                            {
                                bestHp = simFoeHp[f];
                                bestF = f;
                            }
                        }
                        if (bestF >= 0)
                        {
                            csDarkPerFoe[bestF] += postDarkEvk;
                            if (!guarded[bestF])
                            {
                                int bu = Math.Min(simFoeBlk[bestF], postDarkEvk);
                                simFoeBlk[bestF] -= bu;
                                simFoeHp[bestF] = Math.Max(0, simFoeHp[bestF] - (postDarkEvk - bu));
                                if (simFoeHp[bestF] <= 0) simFoeHit[bestF] = false;
                            }
                            else
                            {
                                detDark = false;
                            }
                        }
                    }
                }
            }
        }
        aoePassive += csAoeDmg;

        // ---- hand: turn-end cards (1.3), Normality cap, and knapsack candidates (1.4) ----
        int pbLiveAmt = 0;
        bool doomAppliedThisTurn = false;
        bool exhaustedThisTurn = false;
        bool lostHpThisTurn = false;
        if (phantomBlades > 0 || Options.CalcNecroRegentTruth || Options.CalcClassTruthMisc)
        {
            bool shivPlayedThisTurn = false;
            List<CombatHistoryEntry> entries = CombatManager.Instance.History._entries;
            for (int i = 0; i < entries.Count; i++)
            {
                CombatHistoryEntry entry = entries[i];
                if (!entry.HappenedThisTurn(_cs!))
                {
                    continue;
                }
                if (phantomBlades > 0 && !shivPlayedThisTurn
                    && entry is CardPlayFinishedEntry f
                    && f.CardPlay.Player == player
                    && HasShivTag(f.CardPlay.Card))
                {
                    shivPlayedThisTurn = true;
                }
                if (Options.CalcNecroRegentTruth && !doomAppliedThisTurn
                    && entry is PowerReceivedEntry pre
                    && pre.Power is DoomPower
                    && pre.Applier == player.Creature)
                {
                    doomAppliedThisTurn = true;
                }
                if (Options.CalcClassTruthMisc && !exhaustedThisTurn
                    && entry is CardExhaustedEntry cee
                    && cee.Actor == player.Creature)
                {
                    exhaustedThisTurn = true;
                }
                if (Options.CalcClassTruthMisc && !lostHpThisTurn
                    && entry is DamageReceivedEntry dre
                    && dre.Receiver == player.Creature
                    && dre.Result.UnblockedDamage > 0)
                {
                    lostHpThisTurn = true;
                }
            }
            if (phantomBlades > 0 && !shivPlayedThisTurn)
            {
                pbLiveAmt = phantomBlades;
            }
        }
        bool ostyMissing = Options.CalcNecroRegentTruth && player.IsOstyMissing;
        IReadOnlyList<CardModel> hand = pcs.Hand.Cards;
        int handCount = hand.Count;
        int nonAtkInHand = 0;
        if (Options.CalcClassTruthMisc)
        {
            for (int hi = 0; hi < handCount; hi++)
            {
                if (hand[hi].Type != CardType.Attack)
                {
                    nonAtkInHand++;
                }
            }
        }
        int exhaustCount = Options.CalcClassTruthMisc ? pcs.ExhaustPile.Cards.Count : 0;
        int drawCount = Options.CalcBlockAndLethalGuards ? _w.Get(T.Seats, s, SeatC.DrawCount) : 0;
        int discardCount = Options.CalcBlockAndLethalGuards ? _w.Get(T.Seats, s, SeatC.DiscardCount) : 0;
        int freeSlotsBase = Math.Max(0, CardPile.MaxCardsInHand - (handCount - 1));
        bool hasAnyShivCand = false;
        int energy = CalcCheck(_w.Get(T.Seats, s, SeatC.Energy), 0, "SEATS.ENERGY");
        int stars = Math.Max(_w.Get(T.Seats, s, SeatC.Stars), 0);
        int arrows = Math.Max(_w.Get(T.Seats, s, SeatC.ArrowsAvailable), 0);
        int melodyBits = _w.Get(T.Seats, s, SeatC.MelodyBits);
        int endDmg = 0, endLoss = 0;
        int nCand = 0;
        int nCards = _w.Count(T.Cards);
        bool beforeDoomHand = Options.CalcNecroRegentTruth && playerDoom > 0;
        for (int r = 0; r < nCards; r++)
        {
            if (_w.Get(T.Cards, r, CardC.Zone) != Zone.Hand || _w.Get(T.Cards, r, CardC.Seat) != s)
            {
                continue;
            }
            int pos = _w.Get(T.Cards, r, CardC.Pos);
            CardModel card = hand[pos];
            if (!_cardRow.TryGetValue(card, out int mapped) || mapped != r)
            {
                throw new InvalidOperationException($"calc: HAND row {r} (pos {pos}) is not the row of hand card {card.Id.Entry}");
            }
            int cardId = _w.Get(T.Cards, r, CardC.CardId);
            int nv = _w.CollectVarsOf(T.Cards, r, _calcVarIdx);
            if (_cNormality > 0 && cardId == _cNormality)
            {
                if (Options.CalcClassTruthMisc && _cCalcCards > 0 && CalcVar(nv, _cCalcCards, -1, out int normLeft))
                {
                    limits.MaxCards = Math.Min(limits.MaxCards, Math.Max(0, normLeft));
                }
                else
                {
                    limits.MaxCards = Math.Min(limits.MaxCards, Math.Max(0, 3 - cardsPlayedTurn));
                }
            }
            if (playerSide && card.HasTurnEndInHandEffect)
            {
                if (CalcVar(nv, _cDamage, -1, out int d))
                {
                    endDmg += d;
                    int hitD = Options.CalcWitheringPresence && intangible && card is Wither ? Math.Min(d, 1) : d;
                    AddCalcHit(ref nHits, hitD, poweredAttack: false, unblockable: false, beforePlayerDoom: beforeDoomHand);
                }
                if (CalcVar(nv, _cHpLoss, -1, out int l))
                {
                    endLoss += l;
                    AddCalcHit(ref nHits, l, poweredAttack: false, unblockable: true, beforePlayerDoom: beforeDoomHand);
                }
                if (_cRegret > 0 && cardId == _cRegret)
                {
                    int regLoss = hand.Count;
                    endLoss += regLoss;
                    AddCalcHit(ref nHits, regLoss, poweredAttack: false, unblockable: true, beforePlayerDoom: beforeDoomHand);
                }
            }
            int cf = _w.Get(T.Cards, r, CardC.CostFlags);
            bool isBoundCard = Options.Calc6Truth && card.Affliction is Bound;
            if (isBoundCard)
            {
                boundInHandCount++;
            }
            if ((_w.Get(T.Cards, r, CardC.HandFlags) & HandFlag.CanPlay) == 0)
            {
                continue;
            }
            if (isBoundCard)
            {
                boundPlayableCount++;
            }
            if (nCand == _calcCards.Length)
            {
                Array.Resize(ref _calcCards, nCand * 2);
            }
            ref CalcCard c = ref _calcCards[nCand++];
            c.Row = r;
            c.Pos = pos;
            c.IsX = (cf & CostFlag.CostsX) != 0;
            c.IsStarX = (cf & CostFlag.StarX) != 0;
            bool usesArrow = false;
            bool isWahOrCho = false;
            bool isOstyAttack = false;
            foreach (CardTag tag in card.Tags)
            {
                if (tag == CardTag.Shoot)
                {
                    usesArrow = true;
                }
                else if (tag == CardTag.Wah || tag == CardTag.Cho)
                {
                    isWahOrCho = true;
                }
                else if (tag == CardTag.OstyAttack)
                {
                    isOstyAttack = true;
                }
            }
            c.UsesArrow = usesArrow;
            c.IsSkill = card.Type == CardType.Skill;
            c.IsAttack = card.Type == CardType.Attack;
            c.IsWahOrCho = isWahOrCho;
            c.IsOstyAttack = isOstyAttack;
            c.IsOstySacrifice = Options.CalcNecroRegentTruth && !ostyMissing && (card is BoneShards || card is Sacrifice);
            c.IsFlakCannon = Options.CalcReplayPowers && card is FlakCannon;
            c.IsFiendFire = Options.CalcReplayPowers && card is FiendFire;
            c.IsHeavenlyDrill = Options.CalcNecroRegentTruth && card is HeavenlyDrill;
            c.HeavenlyDrillThresh = c.IsHeavenlyDrill ? Math.Max(1, card.DynamicVars.Energy.IntValue) : 0;
            c.IsSecondWind = Options.CalcClassTruthMisc && card is SecondWind;
            c.SecondWindPer = 0;
            c.SecondWindSlot0Per = 0;
            c.SecondWind2xPer = 0;
            c.IsTheMoon = Options.CalcClassTruthMisc && card is TheMoon;
            c.SelfHpLoss = 0;
            if (Options.CalcClassTruthMisc && (card is BloodWall || card is Hemokinesis || card is Breakthrough)
                && card.DynamicVars.TryGetValue("HpLoss", out DynamicVar? selfHpDv))
            {
                c.SelfHpLoss = Math.Max(0, selfHpDv.IntValue);
            }
            int curCost = CalcCheck(_w.Get(T.Cards, r, CardC.EnergyCost), 0, "CARDS.ENERGY_COST of a playable card");
            int curStar = c.IsStarX ? 0 : Math.Max(_w.Get(T.Cards, r, CardC.StarCost), 0);
            c.FreeMask = 0;
            if (limits.HasFreeWaivers && !c.IsX && !c.IsStarX)
            {
                int localEnergy = Math.Max(0, card.EnergyCost.GetWithModifiers(CostModifiers.Local));
                if (corruption && c.IsSkill)
                {
                    localEnergy = 0;
                }
                int baseStar = Math.Max(0, card.CurrentStarCost);
                int fm = 0;
                if (localEnergy > curCost || baseStar > curStar)
                {
                    if (limits.FreeAnyBoth > 0)
                    {
                        fm |= FreeBitAnyBoth;
                    }
                    if (localEnergy > curCost)
                    {
                        if (limits.FreeAnyEng > 0)
                        {
                            fm |= FreeBitAnyEng;
                        }
                        if (limits.FreeAtk > 0 && card.Type == CardType.Attack)
                        {
                            fm |= FreeBitAttack;
                        }
                        if (limits.FreeSkl > 0 && card.Type == CardType.Skill)
                        {
                            fm |= FreeBitSkill;
                        }
                        if (limits.FreePwr > 0 && card.Type == CardType.Power)
                        {
                            fm |= FreeBitPower;
                        }
                        if (limits.FreeEth > 0 && card.Keywords.Contains(CardKeyword.Ethereal))
                        {
                            fm |= FreeBitEthereal;
                        }
                    }
                }
                if (fm != 0)
                {
                    c.FreeMask = fm;
                    c.Cost = Math.Max(curCost, localEnergy);
                    c.Star = Math.Max(curStar, baseStar);
                }
                else
                {
                    c.Cost = curCost;
                    c.Star = curStar;
                }
            }
            else
            {
                c.Cost = curCost;
                c.Star = curStar;
            }
            c.IsRepeatableParticleWall = Options.CalcNecroRegentTruth && card is ParticleWall
                && !corruption && !card.ExhaustOnNextPlay && !card.Keywords.Contains(CardKeyword.Exhaust)
                && !c.IsX && !c.IsStarX && (c.Cost > 0 || c.Star > 0);
            c.Tt = card.TargetType;
            int replayMult = 1 + Math.Max(0, _w.Get(T.Cards, r, CardC.ReplayCount));
            c.ReplayMult = replayMult;
            c.IsTainted = Options.CalcTainted && _cTaintedAffliction > 0 && _w.Get(T.Cards, r, CardC.AfflictionId) == _cTaintedAffliction;
            c.IsBound = isBoundCard;
            c.BlockSingle = 0;
            c.Block = 0;
            c.StretchBonus = 0;
            c.OnceBlkSlot0Bonus = 0;
            c.OnceBlk2xBonus = 0;
            if (!c.IsX && !c.IsStarX && c.Tt is not (TargetType.AnyAlly or TargetType.AllAllies or TargetType.AnyPlayer))
            {
                int blockGains = 1;
                if (Options.CalcFoolDoubleBlock)
                {
                    if (card is ChoLimbs)
                    {
                        blockGains = 2;
                    }
                    else if (card is ChoFirm && (arrows > 0 || ArrowCmd.PlayerHasAnyArrows(player)))
                    {
                        blockGains = 2;
                    }
                }
                if (Options.CalcNecroRegentTruth && card is DeathsDoor && doomAppliedThisTurn)
                {
                    blockGains = 1 + Math.Max(0, card.DynamicVars.Repeat.IntValue);
                }
                if (Options.CalcClassTruthMisc && card is EvilEye && exhaustedThisTurn)
                {
                    blockGains = 2;
                }
                bool ownBlockAllowed = (!Options.CalcBlockAndLethalGuards || card.GainsBlock)
                    && !(ostyMissing && (c.IsOstyAttack || card is Sacrifice));
                bool epReplayBlocked = false;
                if (Options.CalcBlockAndLethalGuards && card is EscapePlan)
                {
                    bool epPlay0Skill = !hasNoDraw
                        && ((drawCount >= 1 && (_drawTopGuaranteedSkill[s] || _drawAllSkill[s]))
                            || (drawCount == 0 && discardCount >= 1 && _discardAllSkill[s]));
                    bool epReplaySkill = !hasNoDraw && handCount < CardPile.MaxCardsInHand
                        && ((drawCount >= 2 && (_drawTop2GuaranteedSkill[s] || _drawAllSkill[s]))
                            || (drawCount == 1 && discardCount >= 1 && _discardAllSkill[s])
                            || (drawCount == 0 && discardCount >= 2 && _discardAllSkill[s]));
                    if (!epPlay0Skill)
                    {
                        ownBlockAllowed = false;
                    }
                    else if (!epReplaySkill)
                    {
                        epReplayBlocked = true;
                    }
                }
                // ChoKi refunds the exact StretchPower amount it consumed during OnPlay, so it gets its full Stretch
                // block without consuming the one-shot StretchBonus slot for subsequent block cards or replays.
                bool stretchApplies = Options.CalcFoolStretchOnce && stretchAmt > 0 && _cs != null
                    && card is not ChoKi
                    && ((ownBlockAllowed && card.GainsBlock) || (card.Enchantment?.GainsBlock ?? false));
                int b = 0;
                bool hasOwnVar = ownBlockAllowed && (CalcVar(nv, _cCalcBlock, -1, out b) || CalcVar(nv, _cBlock, -1, out b));
                int cardBlkNo = 0, cardBlkWithStretch = 0, cardBlkSlot0 = 0, cardBlk2x = 0;
                int adroitNo = 0, adroitWithStretch = 0, adroitSlot0 = 0, adroit2x = 0;
                if (hasOwnVar)
                {
                    int shownOwn = Math.Max(b, 0);
                    if (onceBlk.Active && _cs != null)
                    {
                        decimal rawOwn = 0m;
                        ValueProp ownProps = default;
                        bool hasOwnModel = false;
                        if (card.DynamicVars.TryGetValue("CalculatedBlock", out DynamicVar? cbv) && cbv is CalculatedBlockVar cb)
                        {
                            rawOwn = cb.Calculate(null);
                            ownProps = cb.Props;
                            hasOwnModel = true;
                        }
                        else if (card.DynamicVars.TryGetValue("Block", out DynamicVar? bv0) && bv0 is BlockVar bv)
                        {
                            rawOwn = bv.BaseValue;
                            ownProps = bv.Props;
                            hasOwnModel = true;
                        }
                        if (hasOwnModel)
                        {
                            int stretchSkip = stretchApplies && ownProps.IsPoweredCardOrMonsterMoveBlock() ? HookCache.OnceBlkSkipStretch : 0;
                            cardBlkNo = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, rawOwn, ownProps, card, onceBlk.SkipMask | stretchSkip));
                            cardBlkWithStretch = stretchSkip != 0
                                ? (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, rawOwn, ownProps, card, onceBlk.SkipMask))
                                : cardBlkNo;
                            cardBlkSlot0 = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, rawOwn, ownProps, card, stretchSkip));
                            if (onceBlk.Extra2xSlots > 0)
                            {
                                int skipNonUnmov = (onceBlk.SkipMask & ~HookCache.OnceBlkSkipUnmovable) | stretchSkip;
                                cardBlk2x = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, rawOwn, ownProps, card, skipNonUnmov));
                            }
                        }
                        else
                        {
                            cardBlkNo = shownOwn;
                            cardBlkWithStretch = shownOwn;
                            cardBlkSlot0 = shownOwn;
                        }
                    }
                    else
                    {
                        cardBlkWithStretch = shownOwn;
                        cardBlkNo = shownOwn;
                        if (stretchApplies)
                        {
                            if (card.DynamicVars.TryGetValue("CalculatedBlock", out DynamicVar? cbv) && cbv is CalculatedBlockVar cb)
                            {
                                if (cb.Props.IsPoweredCardOrMonsterMoveBlock())
                                {
                                    cardBlkNo = (int)Math.Max(0m, _hooks.ModifyBlock(_cs!, player.Creature, cb.Calculate(null) - stretchAmt, cb.Props, card, null));
                                }
                            }
                            else if (card.DynamicVars.TryGetValue("Block", out DynamicVar? bv0) && bv0 is BlockVar bv)
                            {
                                if (bv.Props.IsPoweredCardOrMonsterMoveBlock())
                                {
                                    cardBlkNo = (int)Math.Max(0m, _hooks.ModifyBlock(_cs!, player.Creature, bv.BaseValue - stretchAmt, bv.Props, card, null));
                                }
                            }
                        }
                        cardBlkSlot0 = cardBlkNo;
                    }
                    if (_cAdroit > 0 && _w.Get(T.Cards, r, CardC.EnchantId) == _cAdroit)
                    {
                        if ((Options.UseAdroitBlockFix || onceBlk.Active) && card.Enchantment is Adroit adroit && _cs != null)
                        {
                            BlockVar bv = adroit.DynamicVars.Block;
                            decimal baseBlk = bv.BaseValue > 0m ? bv.BaseValue : adroit.Amount;
                            if (baseBlk > 0m)
                            {
                                if (onceBlk.Active)
                                {
                                    int stretchSkip = stretchApplies && bv.Props.IsPoweredCardOrMonsterMoveBlock() ? HookCache.OnceBlkSkipStretch : 0;
                                    adroitNo = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, onceBlk.SkipMask | stretchSkip));
                                    adroitWithStretch = stretchSkip != 0
                                        ? (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, onceBlk.SkipMask))
                                        : adroitNo;
                                    adroitSlot0 = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, stretchSkip));
                                    if (onceBlk.Extra2xSlots > 0)
                                    {
                                        int skipNonUnmov = (onceBlk.SkipMask & ~HookCache.OnceBlkSkipUnmovable) | stretchSkip;
                                        adroit2x = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, skipNonUnmov));
                                    }
                                }
                                else
                                {
                                    adroitWithStretch = (int)Math.Max(0m, _hooks.ModifyBlock(_cs, player.Creature, baseBlk, bv.Props, card, null));
                                    adroitNo = stretchApplies && bv.Props.IsPoweredCardOrMonsterMoveBlock()
                                        ? (int)Math.Max(0m, _hooks.ModifyBlock(_cs, player.Creature, baseBlk - stretchAmt, bv.Props, card, null))
                                        : adroitWithStretch;
                                    adroitSlot0 = adroitNo;
                                }
                            }
                        }
                        else
                        {
                            int ea = _w.Get(T.Cards, r, CardC.EnchantAmount);
                            if (ea > 0)
                            {
                                adroitWithStretch = ea;
                                adroitNo = ea;
                                adroitSlot0 = ea;
                            }
                        }
                    }
                }
                else
                {
                    bool hasEnchBlock = Options.CalcBlockAndLethalGuards || ostyMissing
                        ? CalcVar(nv, _cBlock, -1, out b, allowEnchant: true, onlyEnchant: true)
                        : CalcVar(nv, _cBlock, -1, out b, allowEnchant: true);
                    if (hasEnchBlock)
                    {
                        if ((stretchApplies || onceBlk.Active) && card.Enchantment is Adroit adroitOnly && _cs != null)
                        {
                            BlockVar bv = adroitOnly.DynamicVars.Block;
                            decimal baseBlk = bv.BaseValue > 0m ? bv.BaseValue : adroitOnly.Amount;
                            if (baseBlk > 0m)
                            {
                                if (onceBlk.Active)
                                {
                                    int stretchSkip = stretchApplies && bv.Props.IsPoweredCardOrMonsterMoveBlock() ? HookCache.OnceBlkSkipStretch : 0;
                                    adroitNo = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, onceBlk.SkipMask | stretchSkip));
                                    adroitWithStretch = stretchSkip != 0
                                        ? (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, onceBlk.SkipMask))
                                        : adroitNo;
                                    adroitSlot0 = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, stretchSkip));
                                    if (onceBlk.Extra2xSlots > 0)
                                    {
                                        int skipNonUnmov = (onceBlk.SkipMask & ~HookCache.OnceBlkSkipUnmovable) | stretchSkip;
                                        adroit2x = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, skipNonUnmov));
                                    }
                                }
                                else
                                {
                                    adroitWithStretch = (int)Math.Max(0m, _hooks.ModifyBlock(_cs, player.Creature, baseBlk, bv.Props, card, null));
                                    adroitNo = bv.Props.IsPoweredCardOrMonsterMoveBlock()
                                        ? (int)Math.Max(0m, _hooks.ModifyBlock(_cs, player.Creature, baseBlk - stretchAmt, bv.Props, card, null))
                                        : adroitWithStretch;
                                    adroitSlot0 = adroitNo;
                                }
                            }
                        }
                        else
                        {
                            adroitWithStretch = Math.Max(b, 0);
                            adroitNo = adroitWithStretch;
                            adroitSlot0 = adroitWithStretch;
                        }
                    }
                    else if ((Options.CalcBlockAndLethalGuards || ostyMissing) && _cAdroit > 0 && _w.Get(T.Cards, r, CardC.EnchantId) == _cAdroit)
                    {
                        // When card had a card-level Block var (e.g. PillarOfCreation/Shroud/MadScience/OstyAttack),
                        // CardVars suppressed the duplicate-named enchant var row (errata E-18), so read Adroit directly!
                        if ((Options.UseAdroitBlockFix || onceBlk.Active) && card.Enchantment is Adroit adroitSup && _cs != null)
                        {
                            BlockVar bv = adroitSup.DynamicVars.Block;
                            decimal baseBlk = bv.BaseValue > 0m ? bv.BaseValue : adroitSup.Amount;
                            if (baseBlk > 0m)
                            {
                                if (onceBlk.Active)
                                {
                                    int stretchSkip = stretchApplies && bv.Props.IsPoweredCardOrMonsterMoveBlock() ? HookCache.OnceBlkSkipStretch : 0;
                                    adroitNo = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, onceBlk.SkipMask | stretchSkip));
                                    adroitWithStretch = stretchSkip != 0
                                        ? (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, onceBlk.SkipMask))
                                        : adroitNo;
                                    adroitSlot0 = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, stretchSkip));
                                    if (onceBlk.Extra2xSlots > 0)
                                    {
                                        int skipNonUnmov = (onceBlk.SkipMask & ~HookCache.OnceBlkSkipUnmovable) | stretchSkip;
                                        adroit2x = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, baseBlk, bv.Props, card, skipNonUnmov));
                                    }
                                }
                                else
                                {
                                    adroitWithStretch = (int)Math.Max(0m, _hooks.ModifyBlock(_cs, player.Creature, baseBlk, bv.Props, card, null));
                                    adroitNo = stretchApplies && bv.Props.IsPoweredCardOrMonsterMoveBlock()
                                        ? (int)Math.Max(0m, _hooks.ModifyBlock(_cs, player.Creature, baseBlk - stretchAmt, bv.Props, card, null))
                                        : adroitWithStretch;
                                    adroitSlot0 = adroitNo;
                                }
                            }
                        }
                        else
                        {
                            int ea = _w.Get(T.Cards, r, CardC.EnchantAmount);
                            if (ea > 0)
                            {
                                adroitWithStretch = ea;
                                adroitNo = ea;
                                adroitSlot0 = ea;
                            }
                        }
                    }
                }
                if (c.IsSecondWind)
                {
                    c.SecondWindPer = cardBlkNo;
                    c.SecondWindSlot0Per = onceBlk.Active ? Math.Max(0, cardBlkSlot0 - cardBlkNo) : 0;
                    c.SecondWind2xPer = onceBlk.Extra2xSlots > 0 ? Math.Max(0, cardBlk2x - cardBlkNo) : 0;
                    c.BlockSingle = adroitNo;
                    c.Block = adroitNo * replayMult;
                    c.StretchBonus = stretchApplies ? Math.Max(0, (cardBlkWithStretch - cardBlkNo) + (adroitWithStretch - adroitNo)) : 0;
                    c.OnceBlkSlot0Bonus = onceBlk.Active ? Math.Max(0, adroitSlot0 - adroitNo) : 0;
                    c.OnceBlk2xBonus = onceBlk.Extra2xSlots > 0 ? Math.Max(0, adroit2x - adroitNo) : 0;
                }
                else if (c.IsOstySacrifice || epReplayBlocked)
                {
                    int play0No = cardBlkNo * blockGains + adroitNo;
                    int play0WithStretch = cardBlkWithStretch * blockGains + adroitWithStretch;
                    int play0Slot0 = cardBlkSlot0 * blockGains + adroitSlot0;
                    int play02x = cardBlk2x * blockGains + adroit2x;
                    c.BlockSingle = adroitNo;
                    c.Block = play0No + adroitNo * Math.Max(0, replayMult - 1);
                    c.StretchBonus = stretchApplies ? Math.Max(0, play0WithStretch - play0No) : 0;
                    c.OnceBlkSlot0Bonus = onceBlk.Active ? Math.Max(0, play0Slot0 - play0No) : 0;
                    c.OnceBlk2xBonus = onceBlk.Extra2xSlots > 0 ? Math.Max(0, play02x - play0No) : 0;
                }
                else
                {
                    int blkNoSingle = cardBlkNo * blockGains + adroitNo;
                    int blkWithSingle = cardBlkWithStretch * blockGains + adroitWithStretch;
                    int blkSlot0Single = cardBlkSlot0 * blockGains + adroitSlot0;
                    int blk2xSingle = cardBlk2x * blockGains + adroit2x;
                    c.BlockSingle = blkNoSingle;
                    c.Block = blkNoSingle * replayMult;
                    c.StretchBonus = stretchApplies ? Math.Max(0, blkWithSingle - blkNoSingle) : 0;
                    c.OnceBlkSlot0Bonus = onceBlk.Active ? Math.Max(0, blkSlot0Single - blkNoSingle) : 0;
                    c.OnceBlk2xBonus = onceBlk.Extra2xSlots > 0 ? Math.Max(0, blk2xSingle - blkNoSingle) : 0;
                }
            }
            c.HasHits = CalcVar(nv, _cCalcHits, -1, out int h) || CalcVar(nv, _cHitCount, -1, out h);
            if (!c.HasHits && TryReadUnprintedHits(card, out h))
            {
                c.HasHits = true;
            }
            else if (!c.HasHits && card is WahBlast)
            {
                // WahBlast.cs: hitCount = HitsTwice ? 2 : 1, where HitsTwice = HasChoMelody || HasKiMelody.
                // SEATS.MELODY_BITS packs Wah=1, Cho=2, Ki=4 for FOOL (ObsEncoder.Combat.cs:32-52).
                bool hitsTwice = (melodyBits & 6) != 0
                    || (melodyBits == 0 && player.Character.Id.Entry != "FOOL"
                        && (MelodyCmd.HasChoMelody(player) || MelodyCmd.HasKiMelody(player)));
                h = hitsTwice ? 2 : 1;
                if (hitsTwice && card.CombatState != null && card.Owner != null)
                {
                    h = (int)Hook.ModifyAttackHitCount(card.CombatState, DamageCmd.Attack(0m).FromCard(card, null), h);
                }
                c.HasHits = true;
            }
            if (Options.CalcClassTruthMisc && card is Spite && !lostHpThisTurn)
            {
                h = card.CombatState != null && card.Owner != null
                    ? (int)Hook.ModifyAttackHitCount(card.CombatState, DamageCmd.Attack(0m).FromCard(card, null), 1)
                    : 1;
                c.HasHits = true;
            }
            c.Hits = c.HasHits ? Math.Max(h, 0) : 1;
            c.DmgAllowEnchant = false;
            bool ownDmgBlocked = (ostyMissing && (c.IsOstyAttack || card is Sacrifice))
                || (Options.CalcClassTruthMisc && card is PactsEnd && exhaustCount < card.DynamicVars.Cards.IntValue);
            int du;
            if (ownDmgBlocked)
            {
                c.DmgVar = -1;
                du = 0;
            }
            else if (CalcVar(nv, _cCalcDamage, -1, out du))
            {
                c.DmgVar = _cCalcDamage;
            }
            else if (CalcVar(nv, _cDamage, -1, out du))
            {
                c.DmgVar = _cDamage;
            }
            else if (_cOstyDamage > 0 && CalcVar(nv, _cOstyDamage, -1, out du))
            {
                c.DmgVar = _cOstyDamage;
            }
            else if (card is KnifeTrap)
            {
                c.DmgVar = -1;
                du = 0;
            }
            else if (_cCalcShivs > 0 && CalcVar(nv, _cCalcShivs, -1, out int shivs) && shivs > 0)
            {
                c.HasHits = true;
                c.Hits = shivs;
                c.DmgVar = -1;
                int shivBase = _w.Get(T.Cards, r, CardC.UpgradeLevel) > 0 ? 6 : 4;
                du = Math.Max(shivBase + accuracy + strength, 0);
            }
            else if (c.Tt is TargetType.AnyEnemy or TargetType.AllEnemies or TargetType.RandomEnemy
                     && CalcVar(nv, _cDamage, -1, out du, allowEnchant: true))
            {
                c.DmgVar = _cDamage;
                c.DmgAllowEnchant = true;
            }
            else
            {
                c.DmgVar = -1;
                du = 0;
            }
            c.DmgUntargeted = du;
            c.Model = card;
            c.ShivKind = CalcShivKind.None;
            c.GenShivs = 0;
            c.ExtraDupShivs = 0;
            c.GenShivRaw = 0;
            c.GenShivDiscPerPlay = 0;
            c.IsStormOfSteel = false;
            c.HandConsumed = 1;
            if (card is KnifeTrap)
            {
                c.ShivKind = CalcShivKind.KnifeTrap;
                hasAnyShivCand = true;
            }
            else if (HasShivTag(card))
            {
                c.ShivKind = CalcShivKind.HandShiv;
                hasAnyShivCand = true;
            }
            else if (card is BladeDance)
            {
                int raw = Math.Max(0, card.DynamicVars.Cards.IntValue);
                c.ShivKind = CalcShivKind.GenBase;
                c.GenShivRaw = raw;
                c.GenShivs = Math.Min(freeSlotsBase, raw * replayMult);
                c.ExtraDupShivs = Math.Max(0, Math.Min(freeSlotsBase, raw * (replayMult + 1)) - c.GenShivs);
                hasAnyShivCand = true;
            }
            else if (card is CloakAndDagger)
            {
                int raw = Math.Max(0, card.DynamicVars.Cards.IntValue);
                c.ShivKind = CalcShivKind.GenBase;
                c.GenShivRaw = raw;
                c.GenShivs = Math.Min(freeSlotsBase, raw * replayMult);
                c.ExtraDupShivs = Math.Max(0, Math.Min(freeSlotsBase, raw * (replayMult + 1)) - c.GenShivs);
                hasAnyShivCand = true;
            }
            else if (card is LeadingStrike)
            {
                int raw = Math.Max(0, card.DynamicVars["Shivs"].IntValue);
                c.ShivKind = CalcShivKind.GenBase;
                c.GenShivRaw = raw;
                c.GenShivs = Math.Min(freeSlotsBase, raw * replayMult);
                c.ExtraDupShivs = Math.Max(0, Math.Min(freeSlotsBase, raw * (replayMult + 1)) - c.GenShivs);
                hasAnyShivCand = true;
            }
            else if (card is UpMySleeve)
            {
                int raw = Math.Max(0, card.DynamicVars.Cards.IntValue);
                c.ShivKind = CalcShivKind.GenBase;
                c.GenShivRaw = raw;
                c.GenShivs = Math.Min(freeSlotsBase, raw * replayMult);
                c.ExtraDupShivs = Math.Max(0, Math.Min(freeSlotsBase, raw * (replayMult + 1)) - c.GenShivs);
                hasAnyShivCand = true;
            }
            else if (card is StormOfSteel)
            {
                // Discards all (handCount - 1) remaining hand cards -> creates (handCount - 1) Shivs (upgraded if StormOfSteel+).
                // Replaying discards the Shivs from the first play and replaces them, so count is not multiplied by replayMult.
                int raw = Math.Max(0, handCount - 1);
                c.ShivKind = card.IsUpgraded ? CalcShivKind.GenUpg : CalcShivKind.GenBase;
                c.GenShivs = Math.Min(CardPile.MaxCardsInHand, raw);
                c.IsStormOfSteel = true;
                hasAnyShivCand = true;
            }
            else if (card is HiddenDaggers)
            {
                // Discards up to DynamicVars.Cards (2) cards per play, then adds DynamicVars["Shivs"] (2) Shivs (upgraded if HiddenDaggers+).
                int discPer = Math.Max(0, card.DynamicVars.Cards.IntValue);
                int disc = Math.Min(Math.Max(0, handCount - 1), discPer * replayMult);
                int freeAfterDiscard = Math.Max(0, CardPile.MaxCardsInHand - (handCount - 1 - disc));
                int raw = Math.Max(0, card.DynamicVars["Shivs"].IntValue);
                c.ShivKind = card.IsUpgraded ? CalcShivKind.GenUpg : CalcShivKind.GenBase;
                c.GenShivRaw = raw;
                c.GenShivDiscPerPlay = discPer;
                c.GenShivs = Math.Min(freeAfterDiscard, raw * replayMult);
                int discPlus = Math.Min(Math.Max(0, handCount - 1), discPer * (replayMult + 1));
                int freePlus = Math.Max(0, CardPile.MaxCardsInHand - (handCount - 1 - discPlus));
                c.ExtraDupShivs = Math.Max(0, Math.Min(freePlus, raw * (replayMult + 1)) - c.GenShivs);
                c.HandConsumed = 1 + disc;
                hasAnyShivCand = true;
            }
            else if (card is BladeOfInk)
            {
                int raw = Math.Max(0, card.DynamicVars.Cards.IntValue);
                c.ShivKind = CalcShivKind.GenInky;
                c.GenShivRaw = raw;
                c.GenShivs = Math.Min(freeSlotsBase, raw * replayMult);
                c.ExtraDupShivs = Math.Max(0, Math.Min(freeSlotsBase, raw * (replayMult + 1)) - c.GenShivs);
                hasAnyShivCand = true;
            }
            else if (card is FanOfKnives)
            {
                int raw = Math.Max(0, card.DynamicVars["Shivs"].IntValue);
                c.ShivKind = CalcShivKind.GenBase;
                c.GenShivRaw = raw;
                c.GenShivs = Math.Min(freeSlotsBase, raw * replayMult);
                c.ExtraDupShivs = Math.Max(0, Math.Min(freeSlotsBase, raw * (replayMult + 1)) - c.GenShivs);
                hasAnyShivCand = true;
            }
            else if (c.IsTheMoon)
            {
                // TheMoon fills all empty hand slots with Shivs (upgraded if TheMoon+). Replaying fills 0 extra slots.
                c.ShivKind = card.IsUpgraded ? CalcShivKind.GenUpg : CalcShivKind.GenBase;
                c.GenShivs = freeSlotsBase;
                hasAnyShivCand = true;
            }
        }
        int endBlock = 0;
        int csFrostEff = Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 && consumingShadowOrder >= 0 && consumingShadowOrder < shadowmeldOrder
            ? ApplyShadowmeld(csFrostBlock, shadowmeldAmt)
            : csFrostBlock;
        if (playerSide)
        {
            int rawEndBlock = plating + frostBlock
                + (orichalcum && block == 0 ? _cOrichalcumBlock : 0)
                + (fakeOrichalcum && block == 0 ? _cFakeOrichalcumBlock : 0)
                + (cloakClasp ? hand.Count * _cCloakClaspBlock : 0)
                + (rippleBasin && attacksPlayedTurn == 0 ? _cRippleBasinBlock : 0);
            endBlock = (Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 ? ApplyShadowmeld(rawEndBlock, shadowmeldAmt) : rawEndBlock)
                + csFrostEff;
            if (constrict > 0)
            {
                endDmg += constrict;
                AddCalcHit(ref nHits, constrict, poweredAttack: false, unblockable: false, beforePlayerDoom: Options.CalcNecroRegentTruth && playerDoom > 0 && constrictOrder < playerDoomOrder);
            }
            endDmg += magicBombTotal;
            endLoss += demiseAmt;
            // InsatiableDominionPower.AfterSideTurnEndLate and DisintegrationPower.AfterSideTurnEndLate both run
            // after BeforeSideTurnEnd (endBlock), DoTurnEnd (hand effects), and AfterSideTurnEnd (Constrict/MagicBomb/Demise),
            // and before enemy intents, dealing ValueProp.Unpowered (blockable) damage to Owner.
            if (insatiableAmt > 0)
            {
                endDmg += insatiableAmt;
                AddCalcHit(ref nHits, intangible ? Math.Min(insatiableAmt, 1) : insatiableAmt, poweredAttack: false, unblockable: false);
            }
            if (disintegrationAmt > 0)
            {
                endDmg += disintegrationAmt;
                AddCalcHit(ref nHits, intangible ? Math.Min(disintegrationAmt, 1) : disintegrationAmt, poweredAttack: false, unblockable: false);
            }
        }
        else
        {
            endDmg = 0;
            endLoss = 0;
        }
        CalcCheck(endBlock, 0, "TURN.END_BLOCK");
        CalcCheck(endDmg, 0, "TURN.END_DMG");
        CalcCheck(endLoss, 0, "TURN.END_LOSS");

        // ---- 1.2 incoming (per-hit after player turn-end effects; Poison/Orb kills BEFORE enemy acts; Thorns/Reflect/Explosive in CalcSimLoss) ----
        int allyCount = _cs!._allies.Count;
        Span<bool> diesBeforeEnemyActsNow = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<bool> diesToOrbAtEnd = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<bool> diesToDoomAtEnemyEnd = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<int> foeHpSpan = stackalloc int[SchemaX1.FoeMaxRows];
        Span<int> foeBlockSpan = stackalloc int[SchemaX1.FoeMaxRows];
        Span<bool> foeCanDie = stackalloc bool[SchemaX1.FoeMaxRows];
        diesBeforeEnemyActsNow.Clear();
        diesToOrbAtEnd.Clear();
        diesToDoomAtEnemyEnd.Clear();
        foeHpSpan.Clear();
        foeBlockSpan.Clear();
        foeCanDie.Clear();

        Span<int> vitalSparkSources = stackalloc int[SchemaX1.FoeMaxRows];
        int nVitalSpark = 0;
        int totalVitalSpark = 0;
        if (Options.CalcTainted && playerSide)
        {
            for (int f = 0; f < nFoe; f++)
            {
                if (foeVitalSpark[f] > 0)
                {
                    vitalSparkSources[nVitalSpark++] = foeVitalSpark[f];
                    totalVitalSpark += foeVitalSpark[f];
                }
            }
        }

        int guarOrbEndDmg = playerSide ? aoePassive + (nHittable == 1 ? lightningPassive + csSingleDmg : 0) : 0;
        bool skipEnemyTurn = Options.CalcClassTruthMisc && playerSide && hasExtraTurn;
        bool needFoeDeathCheck = (Options.UseThornsTruncCalc && (thorns > 0 || reflect > 0 || guarOrbEndDmg > 0))
            || (Options.CalcClassTruthMisc && flameBarrier > 0);
        Span<int> eotHitBuf = stackalloc int[Options.Calc5Truth ? 64 : 0];
        for (int f = 0; f < nFoe; f++)
        {
            int e = _calcFoes[f];
            int ehp = _w.Get(T.Creatures, e, CreatureC.Hp);
            int eblk = _w.Get(T.Creatures, e, CreatureC.Block);
            foeHpSpan[f] = ehp;
            foeBlockSpan[f] = Math.Max(0, eblk);
            int orbEndFoe = guarOrbEndDmg + (playerSide ? csDarkPerFoe[f] : 0);
            int poison = skipEnemyTurn ? 0 : Math.Max(0, _w.Get(T.Creatures, e, CreatureC.PoisonNextTurn));
            // Calc6r4 (H1): AdaptablePower (TestSubject Phase 1/2) revives after death, so it stays guarded/deathGuarded
            // for permanent combat-kill flags (FOE.KILL=0), BUT EOT Orb or Enemy-Turn-Start Poison knocking it to <=0 HP
            // runs BEFORE ExecuteEnemyTurn -> AdaptablePower.AfterDeath -> TriggerDeadState (RESPAWN_MOVE), 100% cancelling
            // its pending attack intent for this turn!
            bool allowAdaptableKnockout = Options.Calc6Truth && foeAdaptable[f] && !nonDeathDmgGuarded[f];
            bool foeNotEotGuarded = !guarded[f] || (allowAdaptableKnockout && foeSlippery[f] == 0);
            bool orbKills;
            bool purePoisonKills;
            bool combinedOrbPoisonKills;
            if (Options.Calc5Truth && foeSlippery[f] > 0)
            {
                bool nonSlipFree = !nonSlipperyGuarded[f] || allowAdaptableKnockout;
                int eiSlip = e - allyCount;
                Creature? enemySlip = eiSlip >= 0 && eiSlip < _cs._enemies.Count ? _cs._enemies[eiSlip] : null;
                int eotHpDmg = 0;
                int slipAfterEot = foeSlippery[f];
                if (playerSide && _w.Get(T.Creatures, e, CreatureC.Hittable) == 1 && (nEotAoeHits > 0 || (nHittable == 1 && nEotSingleHits > 0) || csDarkPerFoe[f] > 0))
                {
                    int nh = 0;
                    for (int hi = 0; hi < nEotAoeHits && nh < eotHitBuf.Length; hi++) eotHitBuf[nh++] = eotAoeHits[hi];
                    if (nHittable == 1)
                    {
                        for (int hi = 0; hi < nEotSingleHits && nh < eotHitBuf.Length; hi++) eotHitBuf[nh++] = eotSingleHits[hi];
                    }
                    if (csDarkPerFoe[f] > 0 && nh < eotHitBuf.Length) eotHitBuf[nh++] = csDarkPerFoe[f];
                    SimulateSlipperyFixedOrder(eotHitBuf[..nh], Math.Max(0, eblk), foeSlippery[f], out _, out eotHpDmg, out slipAfterEot);
                }
                int postSlipPoison = (!skipEnemyTurn && enemySlip != null && poison > 0)
                    ? CalcPostSlipperyPoisonDmg(enemySlip, slipAfterEot)
                    : 0;
                int purePostSlipPoison = (!skipEnemyTurn && enemySlip != null && poison > 0)
                    ? CalcPostSlipperyPoisonDmg(enemySlip, foeSlippery[f])
                    : 0;
                orbKills = playerSide && eotHpDmg > 0 && _w.Get(T.Creatures, e, CreatureC.Hittable) == 1 && ehp >= 0 && nonSlipFree && eotHpDmg >= ehp;
                purePoisonKills = playerSide && !skipEnemyTurn && ehp >= 0 && nonSlipFree && purePostSlipPoison >= ehp;
                combinedOrbPoisonKills = playerSide && !skipEnemyTurn && !orbKills && !purePoisonKills
                    && eotHpDmg > 0 && postSlipPoison > 0 && _w.Get(T.Creatures, e, CreatureC.Hittable) == 1 && ehp >= 0 && nonSlipFree
                    && (ehp - eotHpDmg) <= postSlipPoison;
            }
            else
            {
                orbKills = playerSide && (Options.UseThornsTruncCalc || Options.CalcSteamEruption || Options.CalcClassTruthMisc || Options.Calc4Truth) && orbEndFoe > 0
                    && _w.Get(T.Creatures, e, CreatureC.Hittable) == 1 && ehp >= 0 && foeNotEotGuarded
                    && orbEndFoe >= ehp + Math.Max(0, eblk);
                purePoisonKills = playerSide && !skipEnemyTurn && (Options.PublicInputsV2 || Options.CalcSteamEruption) && ehp >= 0 && foeNotEotGuarded && poison >= ehp;
                combinedOrbPoisonKills = (Options.CalcClassTruthMisc || Options.Calc4Truth) && playerSide && !skipEnemyTurn && !orbKills && !purePoisonKills
                    && orbEndFoe > 0 && poison > 0 && _w.Get(T.Creatures, e, CreatureC.Hittable) == 1 && ehp >= 0 && foeNotEotGuarded
                    && (ehp - Math.Max(0, orbEndFoe - Math.Max(0, eblk))) <= poison;
            }
            bool poisonKills = purePoisonKills || combinedOrbPoisonKills;
            bool foeDeathGuarded = deathGuarded[f] || (Options.CalcSteamEruption && foeSteamEruption[f] > 0);
            bool doomKills = playerSide && !skipEnemyTurn && Options.CalcSteamEruption && !orbKills && !poisonKills
                && foeExplosive[f] > 0 && ehp >= 0 && doomAmt[f] > 0 && !foeHeals[f]
                && ((!guarded[f] && (ehp - poison) <= doomAmt[f])
                    || (Options.CalcNecroRegentTruth && !foeDeathGuarded && ehp <= doomAmt[f]));
            if ((needFoeDeathCheck && ehp >= 0 && (!guarded[f] || allowAdaptableKnockout)) || orbKills || poisonKills || doomKills)
            {
                int ei = e - allyCount;
                if (ei >= 0 && ei < _cs._enemies.Count && Hook.ShouldDie(_run, _cs, _cs._enemies[ei], out _))
                {
                    foeCanDie[f] = true;
                    if (orbKills)
                    {
                        diesToOrbAtEnd[f] = true;
                    }
                    if (poisonKills)
                    {
                        diesBeforeEnemyActsNow[f] = true;
                    }
                    if (doomKills)
                    {
                        diesToDoomAtEnemyEnd[f] = true;
                    }
                }
            }
        }
        // Calc6r4 (H2-B): MinionPower / IsPrimaryEnemy combat-win check (CombatManager.cs:252 + CreatureCmd.cs:570).
        // When all living primary enemies truly die before enemies act (via EOT Orbs or Enemy-Turn-Start Poison)
        // with no revive/spawn stop-combat power active, secondary MinionPower teammates die immediately too and
        // never execute their attack intents!
        Span<bool> foeIsSecondary = stackalloc bool[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        bool allPrimaryDieBeforeEnemyActs = false;
        if (Options.Calc6Truth && playerSide && !skipEnemyTurn && nFoe > 0)
        {
            foeIsSecondary.Clear();
            int nPrimary = 0;
            int nSecondary = 0;
            bool allPrimaryDie = true;
            for (int f = 0; f < nFoe; f++)
            {
                int ei = _calcFoes[f] - allyCount;
                if (ei < 0 || ei >= _cs._enemies.Count)
                {
                    allPrimaryDie = false;
                    continue;
                }
                Creature en = _cs._enemies[ei];
                bool isSec = FindPowerFast<MinionPower>(en) != null;
                foeIsSecondary[f] = isSec;
                if (isSec)
                {
                    nSecondary++;
                }
                else
                {
                    nPrimary++;
                    bool trulyDiesBeforeAct = (diesToOrbAtEnd[f] || diesBeforeEnemyActsNow[f])
                        && !deathGuarded[f] && foeSteamEruption[f] == 0 && !HasStopCombatPower(en);
                    if (!trulyDiesBeforeAct)
                    {
                        allPrimaryDie = false;
                    }
                }
            }
            if (allPrimaryDie && nPrimary > 0 && nSecondary > 0)
            {
                bool anyDeadStopsEnd = false;
                List<Creature> allEnemies = _cs._enemies;
                for (int ei = 0; ei < allEnemies.Count; ei++)
                {
                    if (!allEnemies[ei].IsAlive && HasStopCombatPower(allEnemies[ei]))
                    {
                        anyDeadStopsEnd = true;
                        break;
                    }
                }
                allPrimaryDieBeforeEnemyActs = !anyDeadStopsEnd;
            }
        }
        // ---- SandpitPower (TheInsatiable): instant kill at AfterSideTurnStartLate(Enemy) when Amount <= 1 ----
        Span<bool> sandpitLethalFoe = stackalloc bool[SchemaX1.FoeMaxRows];
        Span<int> sandpitAmtFoe = stackalloc int[SchemaX1.FoeMaxRows];
        sandpitLethalFoe.Clear();
        sandpitAmtFoe.Clear();
        bool sandpitLethalNow = false;
        if ((Options.Calc4Truth || Options.Calc5Truth) && playerSide && !skipEnemyTurn)
        {
            for (int f = 0; f < nFoe; f++)
            {
                if (diesToOrbAtEnd[f] || diesBeforeEnemyActsNow[f] || (allPrimaryDieBeforeEnemyActs && foeIsSecondary[f]))
                {
                    continue;
                }
                int ei = _calcFoes[f] - allyCount;
                if (ei < 0 || ei >= _cs._enemies.Count)
                {
                    continue;
                }
                IReadOnlyList<PowerModel> epws = _cs._enemies[ei].Powers;
                for (int pi = 0; pi < epws.Count; pi++)
                {
                    if (epws[pi] is SandpitPower sp && ReferenceEquals(sp.Target, player.Creature))
                    {
                        if (Options.Calc5Truth && sp.Amount > 0)
                        {
                            sandpitAmtFoe[f] = sandpitAmtFoe[f] == 0 ? sp.Amount : Math.Min(sandpitAmtFoe[f], sp.Amount);
                        }
                        if (sp.Amount <= 1)
                        {
                            sandpitLethalFoe[f] = true;
                            sandpitLethalNow = true;
                            break;
                        }
                    }
                }
            }
        }
        Span<int> incomingFrom = stackalloc int[SchemaX1.FoeMaxRows];
        incomingFrom.Clear();
        Span<int> deathBlowDmgFoe = stackalloc int[SchemaX1.FoeMaxRows];
        deathBlowDmgFoe.Clear();
        // Guaranteed end-of-turn orb/Hailstorm/EOT-AoE (or Poison) kills on ExplosivePower enemies deal unpowered blockable death burst damage!
        if (playerSide && (Options.UseThornsTruncCalc || Options.CalcSteamEruption || (Options.CalcBlockAndLethalGuards && Options.UsePoisonDoomPhaseFix) || Options.CalcClassTruthMisc || Options.Calc4Truth || Options.Calc5Truth))
        {
            bool orbExplosiveEnabled = Options.UseThornsTruncCalc || Options.CalcSteamEruption || Options.CalcClassTruthMisc || Options.Calc4Truth || Options.Calc5Truth;
            bool poisonExplosiveEnabled = Options.UsePoisonDoomPhaseFix || Options.CalcSteamEruption || Options.Calc5Truth;
            for (int f = 0; f < nFoe; f++)
            {
                if (foeExplosive[f] <= 0)
                {
                    continue;
                }
                int expHit = (Options.CalcSteamEruption || Options.CalcBlockAndLethalGuards || Options.Calc5Truth) && intangible ? Math.Min(foeExplosive[f], 1) : foeExplosive[f];
                if (orbExplosiveEnabled && diesToOrbAtEnd[f])
                {
                    endDmg += foeExplosive[f];
                    bool orbBeforeDoom = Options.CalcNecroRegentTruth && playerDoom > 0
                        && (consumingShadowAmt == 0 || consumingShadowOrder < playerDoomOrder);
                    AddCalcHit(ref nHits, expHit, poweredAttack: false, unblockable: false, sourceFoe: -1, beforePlayerDoom: orbBeforeDoom);
                }
                else if (poisonExplosiveEnabled && diesBeforeEnemyActsNow[f])
                {
                    if (Options.CalcSteamEruption || Options.Calc5Truth)
                    {
                        incomingFrom[f] += foeExplosive[f];
                    }
                    AddCalcHit(ref nHits, expHit, poweredAttack: false, unblockable: false, sourceFoe: -1);
                }
            }
        }
        bool unknownIncoming = false;
        int survivingAttackHits = 0;
        bool anyFoeEnrage = false;
        if (Options.Calc6Truth && playerSide && !skipEnemyTurn)
        {
            for (int f = 0; f < nFoe; f++)
            {
                if (foeEnrage[f] > 0 && !diesBeforeEnemyActsNow[f] && !diesToOrbAtEnd[f] && !(allPrimaryDieBeforeEnemyActs && foeIsSecondary[f]))
                {
                    anyFoeEnrage = true;
                    break;
                }
            }
        }
        bool keepZeroAttackHits = totalVitalSpark > 0 || anyFoeEnrage;
        if (!skipEnemyTurn)
        {
            int nIt = _w.Count(T.Intents);
            for (int i = 0; i < nIt; i++)
            {
                int f = _calcFoeOf[_w.Get(T.Intents, i, IntentC.OwnerRow)];
                if (f < 0
                    || ((Options.UsePoisonDoomPhaseFix || Options.CalcSteamEruption || Options.CalcClassTruthMisc || Options.Calc4Truth || Options.Calc5Truth) && diesBeforeEnemyActsNow[f])
                    || ((Options.UseThornsTruncCalc || Options.CalcSteamEruption || Options.CalcClassTruthMisc || Options.Calc4Truth || Options.Calc5Truth) && diesToOrbAtEnd[f])
                    || (allPrimaryDieBeforeEnemyActs && foeIsSecondary[f]))
                {
                    continue;
                }
                int type = _w.Get(T.Intents, i, IntentC.IntentType);
                if (type == _cHidden || type == _cUnknownIntent)
                {
                    unknownIncoming = true;
                }
                int dmg = _w.Get(T.Intents, i, IntentC.DmgSeat0 + s);
                if (dmg >= 0)
                {
                    int hits = _w.Get(T.Intents, i, IntentC.Hits);
                    incomingFrom[f] += dmg * hits;
                    bool isDeathBlow = Options.Calc5Truth && i < _intentAttacks.Length && _intentAttacks[i] is DeathBlowIntent;
                    if (isDeathBlow)
                    {
                        deathBlowDmgFoe[f] += dmg * hits;
                    }
                    for (int h = 0; h < hits; h++)
                    {
                        AddCalcHit(ref nHits, dmg, poweredAttack: true, unblockable: false, sourceFoe: f, intentRow: i, keepZero: keepZeroAttackHits);
                        survivingAttackHits++;
                    }
                    // Calc5: a DeathBlowIntent enemy (e.g. GasBomb) self-destructs immediately after attacking;
                    // if it also carries ExplosivePower, its death burst fires immediately after its attack!
                    if (isDeathBlow && foeExplosive[f] > 0)
                    {
                        int expHit = intangible ? Math.Min(foeExplosive[f], 1) : foeExplosive[f];
                        incomingFrom[f] += foeExplosive[f];
                        AddCalcHit(ref nHits, expHit, poweredAttack: false, unblockable: false, sourceFoe: f);
                    }
                }
            }
        }
        // Guaranteed end-of-enemy-turn Doom kills on ExplosivePower enemies fire AFTER enemy attacks (skipped in CalcSimLoss if Thorns/Reflect already killed the foe).
        if (playerSide && !skipEnemyTurn && Options.CalcSteamEruption)
        {
            for (int f = 0; f < nFoe; f++)
            {
                if (foeExplosive[f] > 0 && diesToDoomAtEnemyEnd[f])
                {
                    int expHit = intangible ? Math.Min(foeExplosive[f], 1) : foeExplosive[f];
                    incomingFrom[f] += foeExplosive[f];
                    AddCalcHit(ref nHits, expHit, poweredAttack: false, unblockable: false, sourceFoe: f);
                }
            }
        }
        int incoming = 0;
        for (int f = 0; f < nFoe; f++)
        {
            incoming += incomingFrom[f];
        }

        // ---- BLOCK_REACHABLE ----
        bool hasEnrageAttacker = false;
        if (anyFoeEnrage)
        {
            for (int hi = 0; hi < nHits; hi++)
            {
                int sf = _hitSourceFoe[hi];
                if (_hitPowered[hi] && sf >= 0 && foeEnrage[sf] > 0)
                {
                    hasEnrageAttacker = true;
                    break;
                }
            }
        }
        int nonAtkOther = Math.Max(0, nonAtkInHand - 1);
        bool hasAnyBlockCand = false;
        bool hasAnySkillBlockCand = false;
        bool hasAnyTaintedBlockCand = false;
        bool hasAnyOstySacBlockCand = false;
        bool hasAnyBloodWallCand = false;
        bool hasAnySecondWindCand = false;
        bool hasAnyParticleWallCand = false;
        if (limits.MaxCards > 0)
        {
            for (int i = 0; i < nCand; i++)
            {
                ref CalcCard c = ref _calcCards[i];
                bool swHasBlk = c.IsSecondWind && c.SecondWindPer > 0 && nonAtkOther > 0;
                if (c.Block <= 0 && c.StretchBonus <= 0 && c.OnceBlkSlot0Bonus <= 0 && !swHasBlk)
                {
                    continue;
                }
                if (c.IsSkill && limits.MaxSkills <= 0)
                {
                    continue;
                }
                hasAnyBlockCand = true;
                if (c.IsSkill)
                {
                    hasAnySkillBlockCand = true;
                }
                if (c.IsTainted)
                {
                    hasAnyTaintedBlockCand = true;
                }
                if (c.IsOstySacrifice)
                {
                    hasAnyOstySacBlockCand = true;
                }
                if (Options.CalcClassTruthMisc && c.SelfHpLoss > 0 && c.Model is BloodWall)
                {
                    hasAnyBloodWallCand = true;
                }
                if (swHasBlk)
                {
                    hasAnySecondWindCand = true;
                }
                if (c.IsRepeatableParticleWall)
                {
                    hasAnyParticleWallCand = true;
                }
            }
        }
        bool taintedActive = Options.CalcTainted && playerSide && totalVitalSpark > 0 && survivingAttackHits > 0 && hasAnyTaintedBlockCand;
        bool witherActive = Options.CalcWitheringPresence && playerSide && nWitherPw > 0 && hasAnyBlockCand;
        bool bloodWallActive = Options.CalcClassTruthMisc && playerSide && hasAnyBloodWallCand;
        bool enrageActive = Options.Calc6Truth && playerSide && hasEnrageAttacker && hasAnySkillBlockCand;
        bool useJointBlock = taintedActive || witherActive || bloodWallActive || enrageActive;
        bool useStretchBonus = Options.CalcFoolStretchOnce && stretchAmt > 0;
        bool useOnceBlk = onceBlk.Active;
        bool needOstySplit = Options.CalcNecroRegentTruth && hasAnyOstySacBlockCand && ostyHp > 0;

        bool BuildBlockCands(in CalcLimits bLim, int bNonAtkOther, int excludeCi,
            out int bFreeSum, out int bFreeCount, out int bFreeStretchBonus, out bool bFreeUsedAttack, out int bNk)
        {
            _paying.Clear();
            _payKeys.Clear();
            bFreeSum = 0;
            bFreeCount = 0;
            bFreeStretchBonus = 0;
            bFreeUsedAttack = false;
            if (bLim.MaxCards > 0)
            {
                for (int i = 0; i < nCand; i++)
                {
                    if (i == excludeCi)
                    {
                        continue;
                    }
                    ref CalcCard c = ref _calcCards[i];
                    bool swHasBlk = c.IsSecondWind && c.SecondWindPer > 0 && bNonAtkOther > 0;
                    if (c.Block <= 0 && c.StretchBonus <= 0 && c.OnceBlkSlot0Bonus <= 0 && !swHasBlk)
                    {
                        continue; // X / StarX cards have block 0
                    }
                    if (c.IsSkill && bLim.MaxSkills <= 0)
                    {
                        continue;
                    }
                    if (Options.Calc6Truth && c.IsBound && bLim.MaxBound <= 0)
                    {
                        continue;
                    }
                    bool replayCanApply = replay.HasAny && c.BlockSingle > 0 && replay.AppliesTo(c.IsSkill, c.IsAttack, c.IsWahOrCho);
                    bool mustOptimize = c.FreeMask != 0
                        || bLim.MaxCards < int.MaxValue
                        || (c.IsSkill && bLim.MaxSkills < int.MaxValue)
                        || (Options.Calc6Truth && c.IsBound && bLim.MaxBound < int.MaxValue)
                        || replayCanApply
                        || witherActive
                        || (taintedActive && c.IsTainted)
                        || (enrageActive && c.IsSkill)
                        || (bloodWallActive && c.SelfHpLoss > 0 && c.Model is BloodWall)
                        || (useOnceBlk && (c.OnceBlkSlot0Bonus > 0 || c.OnceBlk2xBonus > 0 || (swHasBlk && c.SecondWindSlot0Per > 0)))
                        || c.IsOstySacrifice
                        || c.IsRepeatableParticleWall
                        || hasAnySecondWindCand;
                    if (!mustOptimize && c.Cost == 0 && c.Star == 0 && !c.UsesArrow)
                    {
                        bFreeSum += c.Block;
                        bFreeCount++;
                        if (c.StretchBonus > bFreeStretchBonus)
                        {
                            bFreeStretchBonus = c.StretchBonus;
                        }
                        if (c.IsAttack)
                        {
                            bFreeUsedAttack = true;
                        }
                    }
                    else
                    {
                        _paying.Add(i);
                        int swEst = swHasBlk ? bNonAtkOther * (c.SecondWindPer + c.SecondWindSlot0Per) : 0;
                        int pwEst = c.IsRepeatableParticleWall && c.Star > 0 ? c.Block * Math.Max(1, stars / c.Star) : 0;
                        long keyVal = Math.Max(pwEst, c.Block + swEst + c.StretchBonus + c.OnceBlkSlot0Bonus + (replayCanApply ? c.BlockSingle : 0));
                        _payKeys.Add(CalcKey(keyVal, c.Pos));
                    }
                }
            }
            bool capped = CalcCap();
            bNk = _paying.Count;
            for (int k = 0; k < bNk; k++)
            {
                ref CalcCard c = ref _calcCards[_paying[k]];
                _kCost[k] = c.Cost;
                _kStar[k] = c.Star;
                _kArrow[k] = c.UsesArrow ? 1 : 0;
                _kFreeMask[k] = c.FreeMask;
                _kVal[k] = c.Block;
                _kDupBonus[k] = replay.HasAny ? c.BlockSingle : 0;
                _kStretchBonus[k] = c.StretchBonus;
                _kOnceBlkSlot0[k] = c.OnceBlkSlot0Bonus;
                _kOnceBlk2x[k] = c.OnceBlk2xBonus;
                _kPlays[k] = c.ReplayMult;
                _kIsTainted[k] = c.IsTainted;
                _kTaintedPlays[k] = c.IsTainted ? c.ReplayMult : 0;
                _kSkillPlays[k] = c.IsSkill ? c.ReplayMult : 0;
                _kX[k] = false;
                _kStarX[k] = false;
                _kSkill[k] = c.IsSkill;
                _kAttack[k] = c.IsAttack;
                _kWahOrCho[k] = c.IsWahOrCho;
                _kOstySac[k] = c.IsOstySacrifice;
                _kParticleWall[k] = c.IsRepeatableParticleWall;
                _kSecondWind[k] = c.IsSecondWind;
                _kSecondWindPer[k] = c.SecondWindPer;
                _kSecondWindSlot0Per[k] = c.SecondWindSlot0Per;
                _kSecondWind2xPer[k] = c.SecondWind2xPer;
                _kLeavesHandNonAtk[k] = !c.IsAttack && !c.IsRepeatableParticleWall;
                _kSelfHpLoss[k] = (Options.CalcClassTruthMisc && c.Model is BloodWall) ? c.SelfHpLoss : 0;
                _kBound[k] = Options.Calc6Truth && c.IsBound;
            }
            return capped;
        }

        bool blockCapped = BuildBlockCands(in limits, nonAtkOther, excludeCi: -1, out int freeSum, out int freeCount, out int freeStretchBonus, out bool freeUsedAttack, out int nk);

        // ---- 1.5 TURN row ----
        int effPlayerDoom = Options.CalcNecroRegentTruth && playerSide ? playerDoom : 0;
        int effFlameBarrier = Options.CalcClassTruthMisc && playerSide ? flameBarrier : 0;
        bool effPlayerGambit = playerSide && player.Creature.HasPower<TheGambitPower>();
        int aNow = block + endBlock;
        int lossNow = CalcSimLoss(nHits, aNow, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect, nFoe, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom, playerGambit: effPlayerGambit);

        void SolveBlockBudget(
            int bEnergy, int bStars, in CalcLimits bLim,
            int bHandCount, int bNonAtkOther, int bBlock, int bANow, int bLossNow,
            int bFreeSum, int bFreeCount, int bFreeStretchBonus, bool bFreeUsedAttack, int bNk,
            int initPlays, int initTaintedPlays, int initSkillPlays, bool forceJoint, bool bWitherActive,
            ReadOnlySpan<int> fHp, ReadOnlySpan<int> fBlk, ReadOnlySpan<bool> fCanDie, ReadOnlySpan<int> fExp,
            ReadOnlySpan<int> vsSources, ReadOnlySpan<int> wLeft, ReadOnlySpan<int> fEnrage,
            out int outBlockReachable, out int outLossMin)
        {
            if (!(useJointBlock || forceJoint))
            {
                if (!needOstySplit)
                {
                    int sacMode = hasAnyOstySacBlockCand ? 3 : 0;
                    int bestBlock = CalcBest(bNk, bEnergy, bStars, arrows, bLim, null, null, 0, freePbBonus: 0, dupStacks: dupStacks, shivMode: false,
                        out int bestBlockCards, out bool bestBlockUsedAttack, freeStretchBonus: bFreeStretchBonus, useStretchBonus: useStretchBonus,
                        replay: in replay, onceBlk: in onceBlk, nonAtkOther: bNonAtkOther, ostySacMode: sacMode, hasParticleWall: hasAnyParticleWallCand,
                        hasSecondWind: hasAnySecondWindCand, out int bestExtraExhausted);
                    outBlockReachable = CalcCheck(bFreeSum + bestBlock, 0, "TURN.BLOCK_REACHABLE");
                    int blockCardsUsed = bFreeCount + bestBlockCards + bestExtraExhausted;
                    bool blockUsedAttack = bFreeUsedAttack || bestBlockUsedAttack;
                    int rawBestEnd = plating + frostBlock
                        + (cloakClasp ? Math.Max(0, bHandCount - blockCardsUsed) * _cCloakClaspBlock : 0)
                        + (rippleBasin && attacksPlayedTurn == 0 && !blockUsedAttack ? _cRippleBasinBlock : 0);
                    int bestAlwaysEndBlock = playerSide
                        ? (Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 ? ApplyShadowmeld(rawBestEnd, shadowmeldAmt) : rawBestEnd) + csFrostEff
                        : 0;
                    int aBest = Math.Max(bANow, bBlock + bestAlwaysEndBlock + outBlockReachable);
                    outLossMin = Math.Min(bLossNow, CalcSimLoss(nHits, aBest, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect, nFoe, fHp, fBlk, fCanDie, fExp, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom, playerGambit: effPlayerGambit));
                }
                else
                {
                    // World A: no Osty sacrifice played (ostyHp preserved)
                    int bestA = CalcBest(bNk, bEnergy, bStars, arrows, bLim, null, null, 0, freePbBonus: 0, dupStacks: dupStacks, shivMode: false,
                        out int cardsA, out bool atkA, freeStretchBonus: bFreeStretchBonus, useStretchBonus: useStretchBonus,
                        replay: in replay, onceBlk: in onceBlk, nonAtkOther: bNonAtkOther, ostySacMode: 1, hasParticleWall: hasAnyParticleWallCand,
                        hasSecondWind: hasAnySecondWindCand, out int exhA);
                    int brA = CalcCheck(bFreeSum + bestA, 0, "TURN.BLOCK_REACHABLE");
                    int rawEndA = plating + frostBlock
                        + (cloakClasp ? Math.Max(0, bHandCount - (bFreeCount + cardsA + exhA)) * _cCloakClaspBlock : 0)
                        + (rippleBasin && attacksPlayedTurn == 0 && !(bFreeUsedAttack || atkA) ? _cRippleBasinBlock : 0);
                    int endA = playerSide ? (Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 ? ApplyShadowmeld(rawEndA, shadowmeldAmt) : rawEndA) + csFrostEff : 0;
                    int lossA = Math.Min(bLossNow, CalcSimLoss(nHits, Math.Max(bANow, bBlock + endA + brA), hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect, nFoe, fHp, fBlk, fCanDie, fExp, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom, playerGambit: effPlayerGambit));

                    // World B: exactly 1 Osty sacrifice played (ostyHp = 0)
                    int bestB = CalcBest(bNk, bEnergy, bStars, arrows, bLim, null, null, 0, freePbBonus: 0, dupStacks: dupStacks, shivMode: false,
                        out int cardsB, out bool atkB, freeStretchBonus: bFreeStretchBonus, useStretchBonus: useStretchBonus,
                        replay: in replay, onceBlk: in onceBlk, nonAtkOther: bNonAtkOther, ostySacMode: 2, hasParticleWall: hasAnyParticleWallCand,
                        hasSecondWind: hasAnySecondWindCand, out int exhB);
                    int brB = bestB >= 0 ? CalcCheck(bFreeSum + bestB, 0, "TURN.BLOCK_REACHABLE") : 0;
                    int lossB = bLossNow;
                    if (bestB >= 0)
                    {
                        int rawEndB = plating + frostBlock
                            + (cloakClasp ? Math.Max(0, bHandCount - (bFreeCount + cardsB + exhB)) * _cCloakClaspBlock : 0)
                            + (rippleBasin && attacksPlayedTurn == 0 && !(bFreeUsedAttack || atkB) ? _cRippleBasinBlock : 0);
                        int endB = playerSide ? (Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 ? ApplyShadowmeld(rawEndB, shadowmeldAmt) : rawEndB) + csFrostEff : 0;
                        lossB = CalcSimLoss(nHits, bBlock + endB + brB, hp, wuppyHp, 0, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect, nFoe, fHp, fBlk, fCanDie, fExp, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom, playerGambit: effPlayerGambit);
                    }
                    outBlockReachable = Math.Max(brA, brB);
                    outLossMin = Math.Min(lossA, lossB);
                }
            }
            else
            {
                bool effTainted = taintedActive || initTaintedPlays > 0;
                bool effWither = witherActive || bWitherActive;
                bool effEnrage = enrageActive || (Options.Calc6Truth && playerSide && hasEnrageAttacker && initSkillPlays > 0);
                if (!needOstySplit)
                {
                    CalcBestJointBlock(
                        player, bHandCount, bNk, nHits, nFoe,
                        bEnergy, bStars, arrows, in bLim,
                        hp, bBlock, bLossNow,
                        plating, frostBlock, cloakClasp, rippleBasin, attacksPlayedTurn,
                        orichalcum, fakeOrichalcum,
                        wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect,
                        fHp, fBlk, fCanDie, fExp,
                        bFreeSum, bFreeCount, bFreeStretchBonus, bFreeUsedAttack,
                        dupStacks, useStretchBonus,
                        effTainted, vsSources, artifact,
                        effWither, wLeft, nextWitherDmg,
                        effEnrage, fEnrage,
                        in replay, in onceBlk, shadowmeldAmt, csFrostEff, effFlameBarrier, effPlayerDoom,
                        bNonAtkOther, hasAnyOstySacBlockCand ? 3 : 0, hasAnyParticleWallCand, hasAnySecondWindCand, bloodWallActive,
                        out outBlockReachable, out outLossMin,
                        initPlays: initPlays, initTaintedPlays: initTaintedPlays, initSkillPlays: initSkillPlays, playerGambit: effPlayerGambit);
                }
                else
                {
                    CalcBestJointBlock(
                        player, bHandCount, bNk, nHits, nFoe,
                        bEnergy, bStars, arrows, in bLim,
                        hp, bBlock, bLossNow,
                        plating, frostBlock, cloakClasp, rippleBasin, attacksPlayedTurn,
                        orichalcum, fakeOrichalcum,
                        wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect,
                        fHp, fBlk, fCanDie, fExp,
                        bFreeSum, bFreeCount, bFreeStretchBonus, bFreeUsedAttack,
                        dupStacks, useStretchBonus,
                        effTainted, vsSources, artifact,
                        effWither, wLeft, nextWitherDmg,
                        effEnrage, fEnrage,
                        in replay, in onceBlk, shadowmeldAmt, csFrostEff, effFlameBarrier, effPlayerDoom,
                        bNonAtkOther, 1, hasAnyParticleWallCand, hasAnySecondWindCand, bloodWallActive,
                        out int brA, out int lmA,
                        initPlays: initPlays, initTaintedPlays: initTaintedPlays, initSkillPlays: initSkillPlays, playerGambit: effPlayerGambit);
                    CalcBestJointBlock(
                        player, bHandCount, bNk, nHits, nFoe,
                        bEnergy, bStars, arrows, in bLim,
                        hp, bBlock, bLossNow,
                        plating, frostBlock, cloakClasp, rippleBasin, attacksPlayedTurn,
                        orichalcum, fakeOrichalcum,
                        wuppyHp, 0, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect,
                        fHp, fBlk, fCanDie, fExp,
                        bFreeSum, bFreeCount, bFreeStretchBonus, bFreeUsedAttack,
                        dupStacks, useStretchBonus,
                        effTainted, vsSources, artifact,
                        effWither, wLeft, nextWitherDmg,
                        effEnrage, fEnrage,
                        in replay, in onceBlk, shadowmeldAmt, csFrostEff, effFlameBarrier, effPlayerDoom,
                        bNonAtkOther, 2, hasAnyParticleWallCand, hasAnySecondWindCand, bloodWallActive,
                        out int brB, out int lmB,
                        initPlays: initPlays, initTaintedPlays: initTaintedPlays, initSkillPlays: initSkillPlays, playerGambit: effPlayerGambit);
                    if (lmB < lmA || (lmB == lmA && brB > brA))
                    {
                        outLossMin = lmB;
                        outBlockReachable = brB;
                    }
                    else
                    {
                        outLossMin = lmA;
                        outBlockReachable = brA;
                    }
                }
            }
        }

        SolveBlockBudget(
            energy, stars, in limits,
            hand.Count, nonAtkOther, block, aNow, lossNow,
            freeSum, freeCount, freeStretchBonus, freeUsedAttack, nk,
            initPlays: 0, initTaintedPlays: 0, initSkillPlays: 0, forceJoint: false, bWitherActive: witherActive,
            foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive,
            vitalSparkSources[..nVitalSpark], witherCardsLeft[..nWitherPw], foeEnrage,
            out int blockReachable, out int lossMin);

        // ---- Calc6 Seat Solvers: Defect Orbs + Necro Summon/Unpowered + Surrounded.Facing/CrabRage + Bound ----
        Span<int> calc6OrbDmgPerFoe = stackalloc int[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Span<int> calc6OrbHpDmgPerFoe = stackalloc int[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Span<int> calc6OrbCombDmgPerFoe = stackalloc int[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Span<int> calc6OrbCombHpDmgPerFoe = stackalloc int[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Span<bool> calc6FoeBackstab = stackalloc bool[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Span<int> calc6FoeIncFlipped = stackalloc int[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Span<bool> calc6FoePartnerEnr = stackalloc bool[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Span<int> calc6FoePartnerStr = stackalloc int[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Calc6r5Context calc6r5Ctx = default;
        Span<int> calc6r5ImpMy = stackalloc int[Options.UseCalc6r5 ? SchemaX1.FoeMaxRows : 0];
        Span<int> calc6r5ImpHc = stackalloc int[Options.UseCalc6r5 ? SchemaX1.FoeMaxRows : 0];
        Span<bool> calc6r5ImpAny = stackalloc bool[Options.UseCalc6r5 ? SchemaX1.FoeMaxRows : 0];
        Span<Calc6r5CardInfo> calc6r5CardInfo = stackalloc Calc6r5CardInfo[Options.UseCalc6r5 ? Calc6r5MaxHand : 0];
        if (Options.Calc6Truth)
        {
            int baseLossMinPreCalc6 = lossMin;
            int bestBoundBlk = 0, bestBoundDmg = 0;
            if (boundPlayableCount > 0)
            {
                for (int i = 0; i < nCand; i++)
                {
                    ref CalcCard bc = ref _calcCards[i];
                    if (!bc.IsBound) continue;
                    if (bc.Block > bestBoundBlk) bestBoundBlk = bc.Block;
                    int bDmg = bc.DmgUntargeted > 0 ? bc.DmgUntargeted * Math.Max(1, bc.Hits) * bc.ReplayMult : 0;
                    if (bDmg > bestBoundDmg) bestBoundDmg = bDmg;
                }
            }
            bool calc6WitherActive = Options.CalcWitheringPresence && playerSide && nWitherPw > 0;
            bool calc6TaintedActive = Options.CalcTainted && playerSide && totalVitalSpark > 0 && survivingAttackHits > 0;
            bool calc6EnrageActive = playerSide && hasEnrageAttacker;
            SolveCalc6Orbs(
                player, pcs, playerSide, nCand, nFoe, nHittable,
                energy, stars, arrows, in limits, in replay,
                hp, block, endBlock, blockReachable, baseLossMinPreCalc6,
                plating, frostBlock, _cCloakClaspBlock, cloakClasp, rippleBasin, attacksPlayedTurn,
                orichalcum, fakeOrichalcum, shadowmeldAmt, consumingShadowOrder, shadowmeldOrder,
                handCount, chemXBonus,
                wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers,
                thorns, reflect, effFlameBarrier, effPlayerDoom,
                calc6WitherActive, witherCardsLeft[..nWitherPw], nextWitherDmg,
                calc6TaintedActive, vitalSparkSources[..nVitalSpark], artifact,
                calc6EnrageActive, foeEnrage,
                foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, nHits,
                out int orbFrontKind, out int orbFrontEvokeVal, out bool orbFullSlots,
                out int orbNetFrostBlk, out int orbNetPlasmaEng, out int orbEvokeDmgBestFoe,
                out int orbHpLossMin, out int orbTotalBlkReach,
                out bool orbDarkLethalNow, out bool orbEvokeKillsAny,
                calc6OrbDmgPerFoe, calc6OrbHpDmgPerFoe, calc6OrbCombDmgPerFoe, calc6OrbCombHpDmgPerFoe);
            if (orbTotalBlkReach > blockReachable)
            {
                blockReachable = orbTotalBlkReach;
            }
            if (orbHpLossMin < lossMin)
            {
                lossMin = orbHpLossMin;
            }
            SolveCalc6Summon(
                player, playerSide, nCand, nFoe,
                energy, stars, arrows, in limits,
                hp, block, endBlock, baseLossMinPreCalc6,
                plating, frostBlock, cloakClasp, _cCloakClaspBlock, rippleBasin, attacksPlayedTurn,
                orichalcum, fakeOrichalcum, shadowmeldAmt, csFrostEff,
                handCount, chemXBonus,
                wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers,
                thorns, reflect, effFlameBarrier, effPlayerDoom,
                calc6WitherActive, witherCardsLeft[..nWitherPw], nextWitherDmg,
                calc6TaintedActive, vitalSparkSources[..nVitalSpark], artifact,
                calc6EnrageActive, foeEnrage,
                foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, nHits,
                out int summonOstyHpReach, out int summonHpLossMin, out bool hasSummonInHand, out int unpoweredIncomingDmg);
            if (summonHpLossMin < lossMin)
            {
                lossMin = summonHpLossMin;
            }
            if (Options.UseCalc6r5 && playerSide)
            {
                ScanCalc6r5Context(s, player, nCand, nFoe, nHittable, arrows, foeCanDie,
                    out calc6r5Ctx, calc6r5ImpMy, calc6r5ImpHc, calc6r5ImpAny, calc6r5CardInfo);
                if (calc6r5Ctx.HasBlockFeature && !useJointBlock && !needOstySplit && !blockCapped)
                {
                    SolveCalc6r5Block(
                        player, nCand, nFoe, nHittable, energy, stars, arrows, in limits, in onceBlk, useStretchBonus,
                        hp, block, endBlock, plating, frostBlock, cloakClasp, rippleBasin, attacksPlayedTurn,
                        orichalcum, fakeOrichalcum, shadowmeldAmt, csFrostEff, handCount,
                        wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers,
                        thorns, reflect, effFlameBarrier, effPlayerDoom, nHits,
                        foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, guarded, deathGuarded, foeSlippery,
                        in calc6r5Ctx, calc6r5ImpMy, calc6r5ImpHc, calc6r5ImpAny, calc6r5CardInfo,
                        ref blockReachable, ref lossMin);
                }
            }
            bool calc6r6HasTender = Options.Calc6r6Truth && playerSide && FindPowerFast<TenderPower>(player.Creature) != null;
            if (Options.Calc6r6Truth)
            {
                _calc6r6HasCalcData = true;
                _calc6r6HasTender = calc6r6HasTender;
                if (calc6r6HasTender)
                {
                    SolveCalc6r6TenderBlock(
                        player, nCand, energy, stars, arrows, in limits, in onceBlk, useStretchBonus,
                        hp, block, endBlock, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers,
                        thorns, reflect, effFlameBarrier, effPlayerDoom, nHits, nFoe,
                        foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, artifact,
                        ref blockReachable, ref lossMin);
                }
            }
            int aBestCalc6 = Math.Max(aNow, block + endBlock + blockReachable);
            SolveCalc6Surrounded(
                player, playerSide, nCand, nFoe, nHits,
                energy, stars, arrows, in limits,
                hp, aNow, aBestCalc6, lossNow, lossMin, incoming,
                wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers,
                thorns, reflect, effFlameBarrier, effPlayerDoom,
                foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, incomingFrom,
                out int surrFacing, out int faceFlipDelta, out int hpLossNowFlipped, out int hpLossMinFlipped,
                out bool canFlipFacing,
                calc6FoeBackstab, calc6FoeIncFlipped, calc6FoePartnerEnr, calc6FoePartnerStr);
            int t6Flags = 0;
            if (hasChainsOfBinding) t6Flags |= TurnCalc6Flag.HasChainsOfBinding;
            if (hasChainsOfBinding && boundRemainingThisTurn > 0) t6Flags |= TurnCalc6Flag.BoundSlotOpen;
            if (hasChainsOfBinding && boundRemainingThisTurn == 0 && boundInHandCount > 0) t6Flags |= TurnCalc6Flag.BoundLockedOut;
            if (hasChainsOfBinding && boundRemainingThisTurn > 0 && boundPlayableCount >= 2) t6Flags |= TurnCalc6Flag.BoundMultiplePlayable;
            if (orbFullSlots) t6Flags |= TurnCalc6Flag.OrbFullSlots;
            if (orbDarkLethalNow) t6Flags |= TurnCalc6Flag.OrbDarkLethalNow;
            if (baseLossMinPreCalc6 >= hp && orbHpLossMin < hp) t6Flags |= TurnCalc6Flag.OrbFrostSavesLethal;
            if (orbHpLossMin < baseLossMinPreCalc6) t6Flags |= TurnCalc6Flag.OrbFrostReducesHpLoss;
            if (orbEvokeKillsAny) t6Flags |= TurnCalc6Flag.OrbEvokeKillsAnyFoe;
            if (hasSummonInHand) t6Flags |= TurnCalc6Flag.HasSummonInHand;
            if (baseLossMinPreCalc6 >= hp && summonHpLossMin < hp) t6Flags |= TurnCalc6Flag.SummonSavesLethal;
            if (summonHpLossMin < baseLossMinPreCalc6) t6Flags |= TurnCalc6Flag.SummonReducesHpLoss;
            if (unpoweredIncomingDmg > 0 && (ostyHp > 0 || summonOstyHpReach > 0)) t6Flags |= TurnCalc6Flag.UnpoweredBypassesOsty;
            if (surrFacing != SurroundedFacing6.None && faceFlipDelta > 0) t6Flags |= TurnCalc6Flag.FaceFlipReducesDamage;
            if (surrFacing != SurroundedFacing6.None && canFlipFacing) t6Flags |= TurnCalc6Flag.CanFlipFacingWithHand;
            if (_calc6TurnCount < _calc6Turns.Length)
            {
                _calc6Turns[_calc6TurnCount++] = new Calc6TurnData
                {
                    OwnerRow = p,
                    BoundInHand = boundInHandCount,
                    BoundPlayable = boundPlayableCount,
                    BoundRemaining = boundRemainingThisTurn,
                    BestBoundBlock = bestBoundBlk,
                    BestBoundDmg = bestBoundDmg,
                    OrbFrontKind = orbFrontKind,
                    OrbFrontEvokeVal = orbFrontEvokeVal,
                    OrbNetFrostBlockReachable = Math.Max(0, orbNetFrostBlk),
                    OrbNetPlasmaEnergyReachable = Math.Max(0, orbNetPlasmaEng),
                    OrbEvokeDmgBestFoe = Math.Max(0, orbEvokeDmgBestFoe),
                    OrbHpLossMin = Math.Max(0, orbHpLossMin),
                    SummonOstyHpReachable = Math.Max(0, summonOstyHpReach),
                    SummonHpLossMin = Math.Max(0, summonHpLossMin),
                    UnpoweredIncomingDmg = Math.Max(0, unpoweredIncomingDmg),
                    SurroundedFacing = surrFacing,
                    FaceFlipIncomingDelta = faceFlipDelta,
                    HpLossNowIfFaceFlipped = Math.Max(0, hpLossNowFlipped),
                    HpLossMinIfFaceFlipped = Math.Max(0, hpLossMinFlipped),
                    Flags = t6Flags,
                };
            }
            _calc6HasCalcData = true;
        }

        int sandpitEscapeLossMin = hp;
        if (sandpitLethalNow)
        {
            lossNow = hp;
            if (limits.MaxCards > 0)
            {
                void TryEscapeOption(
                    int feCi, int remE, int remS, in CalcLimits remLim,
                    ReadOnlySpan<int> fHp, ReadOnlySpan<int> fBlk, ReadOnlySpan<bool> fCanDie, ReadOnlySpan<int> fExp,
                    ReadOnlySpan<int> vsSources, ReadOnlySpan<int> wLeft, ReadOnlySpan<int> fEnrage)
                {
                    ref CalcCard cc = ref _calcCards[feCi];
                    int feBlock = block + cc.Block;
                    int feHandCount = Math.Max(0, hand.Count - 1);
                    int feNonAtkOther = Math.Max(0, nonAtkOther - 1);
                    int feRawEnd = plating + frostBlock
                        + (cloakClasp ? feHandCount * _cCloakClaspBlock : 0)
                        + (rippleBasin && attacksPlayedTurn == 0 ? _cRippleBasinBlock : 0);
                    if (feBlock == 0)
                    {
                        feRawEnd += (orichalcum ? _cOrichalcumBlock : 0) + (fakeOrichalcum ? _cFakeOrichalcumBlock : 0);
                    }
                    int feEndBlock = playerSide
                        ? (Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 ? ApplyShadowmeld(feRawEnd, shadowmeldAmt) : feRawEnd) + csFrostEff
                        : 0;
                    int feANow = feBlock + feEndBlock;
                    int feLossNow = CalcSimLoss(nHits, feANow, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect, nFoe, fHp, fBlk, fCanDie, fExp, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom, playerGambit: effPlayerGambit);
                    BuildBlockCands(in remLim, feNonAtkOther, excludeCi: feCi, out int feFreeSum, out int feFreeCount, out int feFreeStretch, out bool feFreeAtk, out int feNk);
                    bool feWither = Options.CalcWitheringPresence && playerSide && nWitherPw > 0;
                    bool feTainted = Options.CalcTainted && playerSide && totalVitalSpark > 0 && survivingAttackHits > 0 && cc.IsTainted;
                    bool feEnrage = Options.Calc6Truth && playerSide && hasEnrageAttacker && cc.IsSkill;
                    bool feForceJoint = feWither || feTainted || feEnrage;
                    int feInitPlays = feWither ? cc.ReplayMult : 0;
                    int feInitTainted = feTainted ? cc.ReplayMult : 0;
                    int feInitSkill = feEnrage ? cc.ReplayMult : 0;
                    SolveBlockBudget(
                        remE, remS, in remLim,
                        feHandCount, feNonAtkOther, feBlock, feANow, feLossNow,
                        feFreeSum, feFreeCount, feFreeStretch, feFreeAtk, feNk,
                        feInitPlays, feInitTainted, feInitSkill, feForceJoint, feWither,
                        fHp, fBlk, fCanDie, fExp, vsSources, wLeft, fEnrage,
                        out _, out int candLoss);
                    if (candLoss < sandpitEscapeLossMin)
                    {
                        sandpitEscapeLossMin = candLoss;
                    }
                }

                for (int ci = 0; ci < nCand; ci++)
                {
                    ref CalcCard cc = ref _calcCards[ci];
                    if (cc.Model is not FranticEscape)
                    {
                        continue;
                    }
                    CalcLimits baseLim = limits;
                    if (baseLim.MaxCards < int.MaxValue)
                    {
                        baseLim.MaxCards = Math.Max(0, baseLim.MaxCards - 1);
                    }
                    if (Options.Calc6Truth && cc.IsBound && baseLim.MaxBound < int.MaxValue)
                    {
                        if (baseLim.MaxBound <= 0) continue;
                        baseLim.MaxBound = Math.Max(0, baseLim.MaxBound - 1);
                    }
                    if (cc.Cost <= energy && cc.Star <= stars)
                    {
                        TryEscapeOption(ci, energy - cc.Cost, stars - cc.Star, in baseLim,
                            foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive,
                            vitalSparkSources[..nVitalSpark], witherCardsLeft[..nWitherPw], foeEnrage);
                    }
                    if (cc.FreeMask != 0)
                    {
                        if ((cc.FreeMask & FreeBitAnyBoth) != 0 && baseLim.FreeAnyBoth > 0)
                        {
                            CalcLimits wLim = baseLim;
                            wLim.FreeAnyBoth--;
                            TryEscapeOption(ci, energy, stars, in wLim,
                                foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive,
                                vitalSparkSources[..nVitalSpark], witherCardsLeft[..nWitherPw], foeEnrage);
                        }
                        if ((cc.FreeMask & FreeBitAnyEng) != 0 && baseLim.FreeAnyEng > 0 && cc.Star <= stars)
                        {
                            CalcLimits wLim = baseLim;
                            wLim.FreeAnyEng--;
                            TryEscapeOption(ci, energy, stars - cc.Star, in wLim,
                                foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive,
                                vitalSparkSources[..nVitalSpark], witherCardsLeft[..nWitherPw], foeEnrage);
                        }
                        if ((cc.FreeMask & FreeBitEthereal) != 0 && baseLim.FreeEth > 0 && cc.Star <= stars)
                        {
                            CalcLimits wLim = baseLim;
                            wLim.FreeEth--;
                            TryEscapeOption(ci, energy, stars - cc.Star, in wLim,
                                foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive,
                                vitalSparkSources[..nVitalSpark], witherCardsLeft[..nWitherPw], foeEnrage);
                        }
                    }
                }
            }
            if (!emitFoe)
            {
                lossMin = sandpitEscapeLossMin;
            }
        }
        int turnRowIdx = _w.CalcCount(FrameWriter.CalcTurn);
        Span<int> tr = _w.AddCalcRow(FrameWriter.CalcTurn);
        tr[TurnC.OwnerRow] = p;
        tr[TurnC.Hp] = hp;
        tr[TurnC.Block] = block;
        tr[TurnC.Incoming] = CalcCheck(incoming, 0, "TURN.INCOMING");
        tr[TurnC.EndBlock] = endBlock;
        if (_d != null && s == (_d.ActingSeat >= 0 ? _d.ActingSeat : 0))
        {
            _lastTurnEndBlock = endBlock;
        }
        tr[TurnC.EndDmg] = endDmg;
        tr[TurnC.EndLoss] = endLoss;
        tr[TurnC.HpLossNow] = lossNow;
        tr[TurnC.BlockReachable] = blockReachable;
        tr[TurnC.HpLossMin] = lossMin;
        tr[TurnC.Flags] = (lossNow >= hp ? TurnFlag.LethalNow : 0) | (lossMin >= hp ? TurnFlag.LethalUnavoidable : 0)
            | (unknownIncoming ? TurnFlag.UnknownIncoming : 0) | (reduced ? TurnFlag.Reduced : 0) | (blockCapped ? TurnFlag.Capped : 0)
            | (Options.UseCalc6r5 && playerSide && calc6r5Ctx.YahArmed ? TurnFlag.YahPowerArmed : 0);
        Stats.CalcTurnRows++;
        Stats.CalcMaxima++;
        if (blockCapped)
        {
            Stats.CalcCapped++;
        }

        if (!emitFoe)
        {
            return;
        }

        // ---- 1.6 FOE rows ----
        if (Options.PublicInputsV2)
        {
            _calcFoePhaseFlagsValid = true;
            _calcFoeGuardedValid = true;
        }
        int mementoMoriTargetRow = -1;
        if (Options.CalcClassTruthMisc && nHittable > 0)
        {
            int minHp = int.MaxValue;
            int minF = -1;
            bool allHpKnown = true;
            for (int f = 0; f < nFoe; f++)
            {
                int er = _calcFoes[f];
                if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1)
                {
                    continue;
                }
                int eh = _w.Get(T.Creatures, er, CreatureC.Hp);
                if (eh < 0)
                {
                    allHpKnown = false;
                    break;
                }
                if (eh < minHp)
                {
                    minHp = eh;
                    minF = f;
                }
            }
            if (allHpKnown && minF >= 0)
            {
                mementoMoriTargetRow = _calcFoes[minF];
            }
        }
        int bestJudgementThresh = 0;
        int bestJudgementCost = 0;
        int bestJudgementStar = 0;
        int bestJudgementFreeMask = 0;
        bool bestJudgementIsBound = false;
        bool judgementAffordableAlone = false;
        if (Options.CalcClassTruthMisc && limits.MaxCards > 0 && limits.MaxSkills > 0)
        {
            for (int ci = 0; ci < nCand; ci++)
            {
                ref CalcCard cc = ref _calcCards[ci];
                if (cc.Model is not Judgement jCard)
                {
                    continue;
                }
                if (Options.Calc6Truth && cc.IsBound && limits.MaxBound <= 0)
                {
                    continue;
                }
                int jEffC = cc.Cost;
                int jEffS = cc.Star;
                if (cc.FreeMask != 0)
                {
                    if ((cc.FreeMask & FreeBitAnyBoth) != 0)
                    {
                        jEffC = 0;
                        jEffS = 0;
                    }
                    else if ((cc.FreeMask & (FreeBitAnyEng | FreeBitSkill | FreeBitEthereal)) != 0)
                    {
                        jEffC = 0;
                    }
                }
                if (jEffC <= energy && jEffS <= stars)
                {
                    int thresh = Math.Max(0, jCard.DynamicVars["Threshold"].IntValue);
                    if (thresh > bestJudgementThresh || (thresh == bestJudgementThresh && jEffC + jEffS < bestJudgementCost + bestJudgementStar))
                    {
                        bestJudgementThresh = thresh;
                        bestJudgementCost = cc.Cost;
                        bestJudgementStar = cc.Star;
                        bestJudgementFreeMask = cc.FreeMask;
                        bestJudgementIsBound = cc.IsBound;
                        judgementAffordableAlone = true;
                    }
                }
            }
        }
        bool bindCalcShivs = hasAnyShivCand && nFoe > 0;
        if (bindCalcShivs)
        {
            EnsureCalcShivs();
            _calcShivBase!._owner = player;
            _calcShivUpg!._owner = player;
            _calcShivInky!._owner = player;
            _calcShivUpgInky!._owner = player;
        }
        bool allSandpitKillableBeforeAct = true;
        int bestFlutterLossMin = lossMin;
        bool calc6r6TenderSeat = Options.Calc6r6Truth && playerSide && FindPowerFast<TenderPower>(player.Creature) != null;
        if (Options.Calc6r6Truth) { _calc6r6HasCalcData = true; _calc6r6HasTender = calc6r6TenderSeat; }
        if (Options.Calc5Truth)
        {
            BeginCalc5Snapshot(
                s, p, hp, block, endBlock, blockReachable, lossNow, lossMin,
                energy, stars, arrows, wuppyHp, ostyHp, buffers, beatingRemCap,
                thorns, reflect, effFlameBarrier, effPlayerDoom, nHits, nFoe, nHittable,
                shadowmeldAmt, handCount, plating, frostBlock, csFrostEff, attacksPlayedTurn, chemXBonus,
                playerSide, skipEnemyTurn, intangible, tungstenRod, orichalcum, fakeOrichalcum, cloakClasp, rippleBasin, hasNoDraw,
                in limits, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive);
            _calc5OnceDmgSkipMask = onceDmg.SkipMask;
            _calc5MelodyBits = melodyBits;
            _calc5OstyMissing = ostyMissing;
            int tsCnt = 0;
            IReadOnlyList<RelicModel> pRelsTs = player.Relics;
            for (int rti = 0; rti < pRelsTs.Count; rti++)
            {
                if (pRelsTs[rti].Id.Entry == "THUMBSCREW") tsCnt++;
            }
            _calc5ThumbscrewCount = tsCnt;
        }
        try
        {
            for (int f = 0; f < nFoe; f++)
            {
                int e = _calcFoes[f];
                bool hittable = _w.Get(T.Creatures, e, CreatureC.Hittable) == 1;
                int ehp = _w.Get(T.Creatures, e, CreatureC.Hp);
                int eBlock = _w.Get(T.Creatures, e, CreatureC.Block);
                int toKill = ehp >= 0 ? ehp + eBlock : -1;
                if (toKill != -1)
                {
                    CalcCheck(toKill, 1, "FOE.TO_KILL");
                }
                int dmg = 0;
                int slipHpDmg = 0;
                int slipRemAfter = foeSlippery[f];
                int foeMaxHits = 0;
                int postSlipPoisonNow = 0;
                bool usedSlipCalc = false;
                bool capped = false;
                int ei = e - allyCount;
                Creature? enemy = ei >= 0 && ei < _cs._enemies.Count ? _cs._enemies[ei] : null;
                if (hittable && enemy != null)
                {
                    Stats.CalcMaxima++;
                    if (Options.Calc5Truth && foeSlippery[f] > 0)
                    {
                        usedSlipCalc = true;
                        int nFoeEot = 0;
                        if (playerSide)
                        {
                            for (int hi = 0; hi < nEotAoeHits && nFoeEot < eotHitBuf.Length; hi++) eotHitBuf[nFoeEot++] = eotAoeHits[hi];
                            if (nHittable == 1)
                            {
                                for (int hi = 0; hi < nEotSingleHits && nFoeEot < eotHitBuf.Length; hi++) eotHitBuf[nFoeEot++] = eotSingleHits[hi];
                            }
                            if (csDarkPerFoe[f] > 0 && nFoeEot < eotHitBuf.Length) eotHitBuf[nFoeEot++] = csDarkPerFoe[f];
                        }
                        dmg = CalcDamageSlippery(
                            player, pcs, e, enemy, Math.Max(0, eBlock), foeSlippery[f],
                            nCand, nHittable, energy, stars, arrows, in limits, pbLiveAmt, dupStacks, hasAnyShivCand,
                            in replay, in onceDmg, chemXBonus, mementoMoriTargetRow, hp, intangible, tungstenRod, beatingRemCap, buffers, handCount, freeSlotsBase,
                            eotHitBuf[..nFoeEot], skipEnemyTurn,
                            out slipHpDmg, out slipRemAfter, out foeMaxHits, out postSlipPoisonNow, out capped);
                        if (hardenedShellRem[f] != int.MaxValue)
                        {
                            dmg = Math.Min(dmg, eBlock + hardenedShellRem[f]);
                            slipHpDmg = Math.Min(slipHpDmg, hardenedShellRem[f]);
                        }
                    }
                    else
                    {
                        dmg = CalcDamage(player, pcs, e, enemy, nCand, nHittable, energy, stars, arrows, limits, pbLiveAmt, dupStacks, hasAnyShivCand,
                            in replay, in onceDmg, chemXBonus, mementoMoriTargetRow, hp, intangible, tungstenRod, beatingRemCap, buffers, handCount, freeSlotsBase, out capped);
                        if (playerSide)
                        {
                            if (Options.Calc6Truth && enemy.HasPower<IntangiblePower>())
                            {
                                // IntangiblePower caps EVERY hit (including EOT orbs / StoneCalendar / TheBomb / ScreamingFlagon) to 1.
                                int eotHitsCap = nEotAoeHits + (nHittable == 1 ? nEotSingleHits : 0) + (csDarkPerFoe[f] > 0 ? 1 : 0);
                                dmg += eotHitsCap;
                            }
                            else
                            {
                                if (aoePassive > 0)
                                {
                                    dmg += aoePassive;
                                }
                                if (nHittable == 1 && (lightningPassive + csSingleDmg) > 0)
                                {
                                    dmg += lightningPassive + csSingleDmg;
                                }
                                if (csDarkPerFoe[f] > 0)
                                {
                                    dmg += csDarkPerFoe[f];
                                }
                            }
                        }
                        if (Options.Calc6Truth && calc6OrbCombDmgPerFoe[f] > dmg)
                        {
                            dmg = calc6OrbCombDmgPerFoe[f];
                        }
                        if (Options.UseCalc6r5 && playerSide && calc6r5Ctx.HasDmgFeature && !capped)
                        {
                            int eotPassF = enemy.HasPower<IntangiblePower>()
                                ? (nEotAoeHits + (nHittable == 1 ? nEotSingleHits : 0) + (csDarkPerFoe[f] > 0 ? 1 : 0))
                                : (Math.Max(0, aoePassive) + (nHittable == 1 ? Math.Max(0, lightningPassive + csSingleDmg) : 0) + Math.Max(0, csDarkPerFoe[f]));
                            int dmg6r5 = SolveCalc6r5FoeDamage(
                                player, enemy, f, nCand, nFoe, nHittable,
                                energy, stars, arrows, in limits, in onceDmg, pbLiveAmt, chemXBonus,
                                eotPassF, Math.Max(0, eBlock), hardenedShellRem[f],
                                foeHpSpan, foeBlockSpan, foeCanDie, guarded, deathGuarded, foeSlippery,
                                in calc6r5Ctx, calc6r5ImpMy, calc6r5ImpHc, calc6r5ImpAny, calc6r5CardInfo);
                            if (dmg6r5 > dmg)
                            {
                                dmg = dmg6r5;
                            }
                        }
                        if (hardenedShellRem[f] != int.MaxValue)
                        {
                            dmg = Math.Min(dmg, eBlock + hardenedShellRem[f]);
                        }
                        if (Options.Calc6r6Truth)
                        {
                            int eotPassF66 = playerSide
                                ? (enemy.HasPower<IntangiblePower>()
                                    ? (nEotAoeHits + (nHittable == 1 ? nEotSingleHits : 0) + (csDarkPerFoe[f] > 0 ? 1 : 0))
                                    : (Math.Max(0, aoePassive) + (nHittable == 1 ? Math.Max(0, lightningPassive + csSingleDmg) : 0) + Math.Max(0, csDarkPerFoe[f])))
                                : 0;
                            SolveCalc6r6Foe(
                                player, enemy, e, f, hittable, playerSide, capped,
                                nCand, nFoe, nHittable, energy, stars, arrows, in limits, in onceDmg, pbLiveAmt,
                                eotPassF66, ehp, Math.Max(0, eBlock), hardenedShellRem[f], incomingFrom[f],
                                ehp < 0, calc6r6TenderSeat, artifact,
                                hp, block, endBlock, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers,
                                thorns, reflect, effFlameBarrier, effPlayerDoom, nHits,
                                foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive,
                                lossMin, ref dmg, ref bestFlutterLossMin, out Calc6r6FoeData foe66Data);
                            if (_calc6r6FoeCount < _calc6r6Foes.Length)
                            {
                                _calc6r6Foes[_calc6r6FoeCount++] = foe66Data;
                            }
                        }
                        if (Options.Calc5Truth)
                        {
                            slipHpDmg = Math.Max(0, dmg - Math.Max(0, eBlock));
                            if (Options.Calc6Truth && calc6OrbCombHpDmgPerFoe[f] > slipHpDmg)
                            {
                                slipHpDmg = hardenedShellRem[f] != int.MaxValue
                                    ? Math.Min(calc6OrbCombHpDmgPerFoe[f], hardenedShellRem[f])
                                    : calc6OrbCombHpDmgPerFoe[f];
                            }
                            int eotHitsCnt = playerSide ? nEotAoeHits + (nHittable == 1 ? nEotSingleHits : 0) + (csDarkPerFoe[f] > 0 ? 1 : 0) : 0;
                            foeMaxHits = EstimateMaxHitsReachable(player, pcs, e, enemy, nCand, nHittable, energy, stars, arrows, in limits, chemXBonus, mementoMoriTargetRow, eotHitsCnt);
                        }
                    }
                    if (capped)
                    {
                        Stats.CalcCapped++;
                    }
                }
                bool foeDeathGuarded = deathGuarded[f] || (Options.CalcSteamEruption && foeSteamEruption[f] > 0);
                bool foeGuarded = guarded[f] || (Options.CalcSteamEruption && foeSteamEruption[f] > 0);
                bool foeNonSlipGuarded = nonSlipperyGuarded[f] || (Options.CalcSteamEruption && foeSteamEruption[f] > 0);
                if (Options.PublicInputsV2 && e < _calcFoeGuarded.Length)
                {
                    _calcFoeGuarded[e] = foeGuarded || (Options.Calc4Truth && foeSteamEruption[f] > 0);
                }
                bool kill = false;
                bool killBeforeAct = false;
                int phaseFlags = 0;
                int rawPoison = skipEnemyTurn ? 0 : Math.Max(0, _w.Get(T.Creatures, e, CreatureC.PoisonNextTurn));
                int poison = usedSlipCalc
                    ? postSlipPoisonNow
                    : (Options.Calc5Truth && foeSlippery[f] > 0 && enemy != null && rawPoison > 0 ? CalcPostSlipperyPoisonDmg(enemy, foeSlippery[f]) : rawPoison);
                int doom = skipEnemyTurn ? 0 : doomAmt[f];
                bool canComputeNormalKill = ehp >= 0 && (!foeGuarded || (Options.Calc5Truth && foeSlippery[f] > 0 && !foeNonSlipGuarded && !foeDeathGuarded));
                if (canComputeNormalKill)
                {
                    int hpAfterDmg = usedSlipCalc ? (ehp - slipHpDmg) : (ehp - Math.Max(0, dmg - eBlock));
                    bool judgementKills = false;
                    if (Options.CalcClassTruthMisc && hittable && judgementAffordableAlone && bestJudgementThresh > 0)
                    {
                        if (ehp <= bestJudgementThresh)
                        {
                            judgementKills = true;
                        }
                        else if (hpAfterDmg <= bestJudgementThresh)
                        {
                            if (bestJudgementCost == 0 && bestJudgementStar == 0 && limits.MaxCards == int.MaxValue && limits.MaxSkills == int.MaxValue && !(Options.Calc6Truth && bestJudgementIsBound && limits.MaxBound < int.MaxValue))
                            {
                                judgementKills = true;
                            }
                            else
                            {
                                CalcLimits jLim = limits;
                                if (jLim.MaxCards < int.MaxValue) jLim.MaxCards = Math.Max(0, jLim.MaxCards - 1);
                                if (jLim.MaxSkills < int.MaxValue) jLim.MaxSkills = Math.Max(0, jLim.MaxSkills - 1);
                                if (Options.Calc6Truth && bestJudgementIsBound && jLim.MaxBound < int.MaxValue) jLim.MaxBound = Math.Max(0, jLim.MaxBound - 1);
                                int jRemE = energy;
                                int jRemS = stars;
                                if ((bestJudgementFreeMask & FreeBitAnyBoth) != 0 && jLim.FreeAnyBoth > 0)
                                {
                                    jLim.FreeAnyBoth--;
                                }
                                else if ((bestJudgementFreeMask & FreeBitSkill) != 0 && jLim.FreeSkl > 0)
                                {
                                    jLim.FreeSkl--;
                                    jRemS -= bestJudgementStar;
                                }
                                else if ((bestJudgementFreeMask & FreeBitAnyEng) != 0 && jLim.FreeAnyEng > 0)
                                {
                                    jLim.FreeAnyEng--;
                                    jRemS -= bestJudgementStar;
                                }
                                else
                                {
                                    jRemE -= bestJudgementCost;
                                    jRemS -= bestJudgementStar;
                                }
                                if (jRemE >= 0 && jRemS >= 0 && enemy != null)
                                {
                                    int dmgJ;
                                    int hpDmgJ;
                                    if (usedSlipCalc)
                                    {
                                        int nFoeEot = 0;
                                        if (playerSide)
                                        {
                                            for (int hi = 0; hi < nEotAoeHits && nFoeEot < eotHitBuf.Length; hi++) eotHitBuf[nFoeEot++] = eotAoeHits[hi];
                                            if (nHittable == 1)
                                            {
                                                for (int hi = 0; hi < nEotSingleHits && nFoeEot < eotHitBuf.Length; hi++) eotHitBuf[nFoeEot++] = eotSingleHits[hi];
                                            }
                                            if (csDarkPerFoe[f] > 0 && nFoeEot < eotHitBuf.Length) eotHitBuf[nFoeEot++] = csDarkPerFoe[f];
                                        }
                                        dmgJ = CalcDamageSlippery(
                                            player, pcs, e, enemy, Math.Max(0, eBlock), foeSlippery[f],
                                            nCand, nHittable, jRemE, jRemS, arrows, in jLim, pbLiveAmt, dupStacks, hasAnyShivCand,
                                            in replay, in onceDmg, chemXBonus, mementoMoriTargetRow, hp, intangible, tungstenRod, beatingRemCap, buffers, handCount, freeSlotsBase,
                                            eotHitBuf[..nFoeEot], skipEnemyTurn,
                                            out hpDmgJ, out _, out _, out _, out _);
                                        if (hardenedShellRem[f] != int.MaxValue) hpDmgJ = Math.Min(hpDmgJ, hardenedShellRem[f]);
                                    }
                                    else
                                    {
                                        dmgJ = CalcDamage(player, pcs, e, enemy, nCand, nHittable, jRemE, jRemS, arrows, jLim, pbLiveAmt, dupStacks, hasAnyShivCand,
                                            in replay, in onceDmg, chemXBonus, mementoMoriTargetRow, hp, intangible, tungstenRod, beatingRemCap, buffers, handCount, freeSlotsBase, out _);
                                        if (playerSide)
                                        {
                                            if (aoePassive > 0) dmgJ += aoePassive;
                                            if (nHittable == 1 && (lightningPassive + csSingleDmg) > 0) dmgJ += lightningPassive + csSingleDmg;
                                            if (csDarkPerFoe[f] > 0) dmgJ += csDarkPerFoe[f];
                                        }
                                        if (hardenedShellRem[f] != int.MaxValue)
                                        {
                                            dmgJ = Math.Min(dmgJ, eBlock + hardenedShellRem[f]);
                                        }
                                        hpDmgJ = Math.Max(0, dmgJ - eBlock);
                                    }
                                    if (ehp - hpDmgJ <= bestJudgementThresh)
                                    {
                                        judgementKills = true;
                                    }
                                }
                            }
                        }
                    }
                    bool slipCanDie = !usedSlipCalc || (enemy != null && Hook.ShouldDie(_run, _cs, enemy, out _));
                    killBeforeAct = slipCanDie && (hpAfterDmg <= 0 || judgementKills || (playerSide && !skipEnemyTurn && hpAfterDmg <= poison));
                    kill = slipCanDie && (killBeforeAct
                        || (playerSide && !skipEnemyTurn && doom > 0 && !foeHeals[f] && hpAfterDmg - poison <= doom));
                    if (Options.PublicInputsV2 && e < _calcFoePhaseFlags.Length)
                    {
                        bool diesOrbNow = (Options.CalcClassTruthMisc || Options.Calc4Truth || Options.Calc5Truth) && diesToOrbAtEnd[f];
                        bool diesBeforeNowFlag = diesBeforeEnemyActsNow[f] || diesOrbNow;
                        bool anyPhase = diesBeforeNowFlag || kill || (playerSide && !skipEnemyTurn && doom > 0 && !foeHeals[f] && ehp - poison <= doom);
                        if (anyPhase)
                        {
                            bool canDie = diesBeforeNowFlag
                                || (enemy != null && Hook.ShouldDie(_run, _cs, enemy, out _));
                            if (canDie)
                            {
                                bool diesBeforeNow = diesBeforeNowFlag;
                                bool diesAfterNow = playerSide && !skipEnemyTurn && !diesBeforeNow && doom > 0 && !foeHeals[f] && (ehp - poison) <= doom;
                                bool killBeforeReach = killBeforeAct;
                                bool killAfterOnlyReach = playerSide && !skipEnemyTurn && !killBeforeReach && doom > 0 && !foeHeals[f] && (hpAfterDmg - poison) <= doom;
                                if (diesBeforeNow)
                                {
                                    phaseFlags |= PubFoePassiveFlag.DiesBeforeEnemyActsNow;
                                }
                                if (diesAfterNow)
                                {
                                    phaseFlags |= PubFoePassiveFlag.DiesAfterEnemyActsNow;
                                }
                                if (killBeforeReach)
                                {
                                    phaseFlags |= PubFoePassiveFlag.KillBeforeEnemyActsReachable;
                                }
                                if (killAfterOnlyReach)
                                {
                                    phaseFlags |= PubFoePassiveFlag.KillAfterEnemyActsOnlyReachable;
                                }
                            }
                        }
                        _calcFoePhaseFlags[e] = phaseFlags;
                    }
                }
                else if (ehp >= 0 && foeGuarded && !foeDeathGuarded)
                {
                    bool pureDoomKills = Options.CalcNecroRegentTruth && playerSide && !skipEnemyTurn && doom > 0 && !foeHeals[f] && ehp <= doom;
                    bool directJudgementKills = Options.CalcClassTruthMisc && hittable && judgementAffordableAlone && bestJudgementThresh > 0 && ehp <= bestJudgementThresh;
                    if (pureDoomKills || directJudgementKills)
                    {
                        bool canDie = enemy != null && Hook.ShouldDie(_run, _cs, enemy, out _);
                        if (canDie)
                        {
                            kill = true;
                            killBeforeAct = directJudgementKills;
                            if (Options.PublicInputsV2 && e < _calcFoePhaseFlags.Length)
                            {
                                if (directJudgementKills)
                                {
                                    phaseFlags |= PubFoePassiveFlag.KillBeforeEnemyActsReachable;
                                }
                                if (pureDoomKills)
                                {
                                    phaseFlags |= PubFoePassiveFlag.DiesAfterEnemyActsNow;
                                    if (!directJudgementKills)
                                    {
                                        phaseFlags |= PubFoePassiveFlag.KillAfterEnemyActsOnlyReachable;
                                    }
                                }
                                _calcFoePhaseFlags[e] = phaseFlags;
                            }
                        }
                    }
                }
                if (Options.Calc6Truth && enemy != null)
                {
                    SolveCalc6DoomForFoe(
                        player, enemy, ehp, Math.Max(0, eBlock), doom, foeHeals[f], hittable, playerSide,
                        nCand, energy, stars, arrows, in limits,
                        out int artAmt6, out int playDoom6, out int doomGap6,
                        out bool doomLethal6, out bool doomLethalBefore6, out bool artBlocksDoom6);
                    ComputeCalc6FoeMetrics(
                        player, enemy, e, f, hittable, playerSide, skipEnemyTurn,
                        ehp, Math.Max(0, eBlock), dmg, slipHpDmg, foeSlippery[f], hardenedShellRem[f],
                        rawPoison, poison, doom, foeHeals[f],
                        foeReattach[f], reattachAliveCount, foeSteamEruption[f] > 0,
                        nEotAoeHits, nEotSingleHits, nHittable, csDarkPerFoe[f] > 0,
                        nCand, energy, stars, arrows, in limits, chemXBonus, mementoMoriTargetRow,
                        calc6OrbDmgPerFoe[f], calc6OrbHpDmgPerFoe[f],
                        playDoom6, doomGap6, artAmt6, doomLethal6, doomLethalBefore6, artBlocksDoom6,
                        incomingFrom[f], calc6FoeIncFlipped[f], calc6FoeBackstab[f],
                        calc6FoePartnerEnr[f], calc6FoePartnerStr[f],
                        out bool unlockTrueKill6, out bool unlockTrueKillBefore6,
                        out Calc6FoeData foe6Data);
                    if (unlockTrueKill6)
                    {
                        kill = true;
                        if (unlockTrueKillBefore6)
                        {
                            killBeforeAct = true;
                        }
                        if (Options.PublicInputsV2 && e < _calcFoePhaseFlags.Length)
                        {
                            if (unlockTrueKillBefore6)
                            {
                                _calcFoePhaseFlags[e] |= PubFoePassiveFlag.KillBeforeEnemyActsReachable;
                                _calcFoePhaseFlags[e] &= ~PubFoePassiveFlag.KillAfterEnemyActsOnlyReachable;
                            }
                            else if ((_calcFoePhaseFlags[e] & PubFoePassiveFlag.KillBeforeEnemyActsReachable) == 0)
                            {
                                _calcFoePhaseFlags[e] |= PubFoePassiveFlag.KillAfterEnemyActsOnlyReachable;
                            }
                        }
                    }
                    if (_calc6FoeCount < _calc6Foes.Length)
                    {
                        _calc6Foes[_calc6FoeCount++] = foe6Data;
                    }
                }
                if (sandpitLethalFoe[f])
                {
                    bool spKillable = killBeforeAct;
                    if (spKillable)
                    {
                        spKillable = enemy != null && Hook.ShouldDie(_run, _cs, enemy, out _);
                    }
                    if (!spKillable)
                    {
                        allSandpitKillableBeforeAct = false;
                    }
                }
                if (Options.Calc5Truth)
                {
                    RecordCalc5Foe(
                        f, e, hittable, ehp, Math.Max(0, eBlock), foeSlippery[f], foeExplosive[f], foeSteamEruption[f],
                        hardenedShellRem[f], doom, incomingFrom[f], dmg, slipHpDmg, foeMaxHits, poison,
                        deathBlowDmgFoe[f], sandpitAmtFoe[f], foeGuarded, foeNonSlipGuarded, foeDeathGuarded,
                        kill, killBeforeAct, diesToOrbAtEnd[f], diesBeforeEnemyActsNow[f], diesToDoomAtEnemyEnd[f], sandpitLethalFoe[f]);
                }
                if (Options.Calc6r6Truth && enemy != null && (_calc6r6FoeCount == 0 || _calc6r6Foes[_calc6r6FoeCount - 1].OwnerRow != e))
                {
                    int flAmt = ehp >= 0 && FindPowerFast<FlutterPower>(enemy) is { Amount: > 0 } fl ? fl.Amount : 0;
                    if (flAmt > 0) _calc6r6HasAnyFlutter = true;
                    if (_calc6r6FoeCount < _calc6r6Foes.Length)
                    {
                        _calc6r6Foes[_calc6r6FoeCount++] = new Calc6r6FoeData
                        {
                            OwnerRow = e,
                            FlutterAmt = Math.Clamp(flAmt, 0, 99),
                            FlutterHitsReachable = 0,
                            FlutterHitsDeficit = Math.Clamp(flAmt, 0, 99),
                            FlutterPostStunDmg = 0,
                            FlutterCancelIncoming = 0,
                            TenderDmgDelta = 0,
                            Flags = (flAmt > 0 ? FoeCalc6r6Flag.HasFlutter : 0) | (calc6r6TenderSeat ? FoeCalc6r6Flag.HasTender : 0),
                        };
                    }
                }
                Span<int> fr = _w.AddCalcRow(FrameWriter.CalcFoe);
                fr[FoeC.OwnerRow] = e;
                fr[FoeC.ToKill] = toKill;
                fr[FoeC.DmgReachable] = CalcCheck(dmg, 0, "FOE.DMG_REACHABLE");
                fr[FoeC.IncomingFrom] = CalcCheck(incomingFrom[f], 0, "FOE.INCOMING_FROM");
                fr[FoeC.Flags] = (kill ? FoeFlag.Kill : 0) | (foeGuarded ? FoeFlag.Guarded : 0)
                    | (ehp < 0 ? FoeFlag.HpHidden : 0) | (capped ? FoeFlag.Capped : 0) | (hittable ? 0 : FoeFlag.Unhittable);
                Stats.CalcFoeRows++;
            }
            if (Options.Calc6r6Truth && bestFlutterLossMin < lossMin && !(sandpitLethalNow && !allSandpitKillableBeforeAct))
            {
                Span<int> trPatch66 = _w.CalcRow(FrameWriter.CalcTurn, turnRowIdx);
                trPatch66[TurnC.HpLossMin] = bestFlutterLossMin;
                if (Options.Calc5Truth) _calc5LossMin = bestFlutterLossMin;
                if (bestFlutterLossMin >= hp) trPatch66[TurnC.Flags] |= TurnFlag.LethalUnavoidable;
                else trPatch66[TurnC.Flags] &= ~TurnFlag.LethalUnavoidable;
            }
            if (sandpitLethalNow && !allSandpitKillableBeforeAct)
            {
                Span<int> trPatch = _w.CalcRow(FrameWriter.CalcTurn, turnRowIdx);
                trPatch[TurnC.HpLossMin] = sandpitEscapeLossMin;
                if (Options.Calc5Truth)
                {
                    _calc5LossMin = sandpitEscapeLossMin;
                }
                if (sandpitEscapeLossMin >= hp)
                {
                    trPatch[TurnC.Flags] |= TurnFlag.LethalUnavoidable;
                }
                else
                {
                    trPatch[TurnC.Flags] &= ~TurnFlag.LethalUnavoidable;
                }
            }
        }
        finally
        {
            if (bindCalcShivs)
            {
                _calcShivBase!._owner = null;
                _calcShivUpg!._owner = null;
                _calcShivInky!._owner = null;
                _calcShivUpgInky!._owner = null;
            }
            for (int i = 0; i < nCand; i++)
            {
                _calcCards[i].Model = null;
            }
        }
    }

    private readonly List<CardPlay> _distinctBlkPlays = new List<CardPlay>(16);

    private int CountDistinctBlockCardPlaysThisTurn(Player player)
    {
        _distinctBlkPlays.Clear();
        List<CombatHistoryEntry> entries = CombatManager.Instance.History._entries;
        for (int i = 0; i < entries.Count; i++)
        {
            if (entries[i] is BlockGainedEntry be
                && be.HappenedThisTurn(_cs!)
                && be.CardPlay != null
                && be.CardPlay.Player == player
                && be.Props.IsCardOrMonsterMove()
                && !_distinctBlkPlays.Contains(be.CardPlay))
            {
                _distinctBlkPlays.Add(be.CardPlay);
            }
        }
        return _distinctBlkPlays.Count;
    }

    private static int ApplyShadowmeld(int val, int shadowmeldAmt)
    {
        if (shadowmeldAmt <= 0 || val <= 0)
        {
            return val;
        }
        long scaled = (long)val << Math.Min(shadowmeldAmt, 28);
        return (int)Math.Min(scaled, int.MaxValue / 4);
    }

    /// <summary>SHOWN of the card's staged VARS row (var id, target row); negative values clamp to 0.</summary>
    private bool CalcVar(int nv, int varId, int targetRow, out int shown, bool allowEnchant = false, bool onlyEnchant = false)
    {
        for (int k = 0; k < nv; k++)
        {
            ReadOnlySpan<int> v = _w.StagedVar(_calcVarIdx[k]);
            bool isEnch = (v[VarC.Flags] & VarFlag.Enchantment) != 0;
            if (v[VarC.VarId] == varId && v[VarC.TargetRow] == targetRow
                && (onlyEnchant ? isEnch : (allowEnchant || !isEnch)))
            {
                shown = Math.Max(v[VarC.Shown], 0);
                return true;
            }
        }
        shown = 0;
        return false;
    }

    /// <summary>
    /// Reads an unprinted CalculatedHits / HitCount dynamic var directly from a live hand CardModel (e.g. TWIN_SHOT,
    /// whose HitCountVar(2) has printed=false and is omitted from wire VARS). Pure read: never mutates PreviewValue.
    /// </summary>
    private static bool TryReadUnprintedHits(CardModel card, out int hits)
    {
        DynamicVarSet vars = card.DynamicVars;
        if (vars.Count == 0)
        {
            hits = 0;
            return false;
        }
        DynamicVar? dv = null;
        if (vars.TryGetValue("CalculatedHits", out DynamicVar? calcDv) && IsNumeric(calcDv))
        {
            dv = calcDv;
        }
        else if (vars.TryGetValue("HitCount", out DynamicVar? hitDv) && IsNumeric(hitDv))
        {
            dv = hitDv;
        }
        if (dv == null)
        {
            hits = 0;
            return false;
        }
        int raw = dv is CalculatedVar cv ? (int)cv.Calculate(null) : dv.IntValue;
        if ((dv is HitCountVar || dv is CalculatedHitCountVar) && card.CombatState != null && card.Owner != null)
        {
            raw = (int)Hook.ModifyAttackHitCount(card.CombatState, DamageCmd.Attack(0m).FromCard(card, null), raw);
        }
        hits = Math.Max(raw, 0);
        return true;
    }

    /// <summary>Cap key: larger value first, then lower POS (sorted descending).</summary>
    private static long CalcKey(long value, int pos) => (value << 20) | (uint)(0xFFFFF - pos);

    /// <summary>Keeps the CalcMaxItems paying items with the largest key (contract 1.4); true = CAPPED.</summary>
    private bool CalcCap()
    {
        int n = _paying.Count;
        if (n <= SchemaX1.CalcMaxItems)
        {
            return false;
        }
        // selection by key, descending; keys are unique (POS is unique in a hand)
        for (int i = 0; i < SchemaX1.CalcMaxItems; i++)
        {
            int best = i;
            for (int j = i + 1; j < n; j++)
            {
                if (_payKeys[j] > _payKeys[best])
                {
                    best = j;
                }
            }
            (_payKeys[i], _payKeys[best]) = (_payKeys[best], _payKeys[i]);
            (_paying[i], _paying[best]) = (_paying[best], _paying[i]);
        }
        _paying.RemoveRange(SchemaX1.CalcMaxItems, n - SchemaX1.CalcMaxItems);
        _payKeys.RemoveRange(SchemaX1.CalcMaxItems, n - SchemaX1.CalcMaxItems);
        return true;
    }

    private static bool HasShivTag(CardModel card)
    {
        foreach (CardTag tag in card.Tags)
        {
            if (tag == CardTag.Shiv)
            {
                return true;
            }
        }
        return false;
    }

    private void EnsureCalcShivs()
    {
        if (_calcShivBase != null)
        {
            return;
        }
        _calcShivBase = (Shiv)ModelDb.Card<Shiv>().ToMutable();
        _calcShivBase.UpgradePreviewType = CardUpgradePreviewType.Combat;

        _calcShivUpg = (Shiv)ModelDb.Card<Shiv>().ToMutable();
        _calcShivUpg.UpgradeInternal();
        _calcShivUpg.FinalizeUpgradeInternal();
        _calcShivUpg.UpgradePreviewType = CardUpgradePreviewType.Combat;

        _calcShivInky = (Shiv)ModelDb.Card<Shiv>().ToMutable();
        _calcShivInky.EnchantInternal(ModelDb.Enchantment<Inky>().ToMutable(), 1m);
        _calcShivInky.UpgradePreviewType = CardUpgradePreviewType.Combat;

        _calcShivUpgInky = (Shiv)ModelDb.Card<Shiv>().ToMutable();
        _calcShivUpgInky.UpgradeInternal();
        _calcShivUpgInky.FinalizeUpgradeInternal();
        _calcShivUpgInky.EnchantInternal(ModelDb.Enchantment<Inky>().ToMutable(), 1m);
        _calcShivUpgInky.UpgradePreviewType = CardUpgradePreviewType.Combat;
    }

    /// <summary>
    /// Exact single-Shiv preview damage against <paramref name="target"/> using the game pipeline
    /// (HookCache.ModifyDamage + CreatureCmd.GetDamageResultsPreview). When <paramref name="subtractPb"/> &gt; 0,
    /// cancels the live PhantomBladesPower additive bonus before Multiplicative/Cap/DamageResultsPreview hooks run.
    /// Pure read: mutates no game state.
    /// </summary>
    private int CalcShivDamageRaw(Player player, Creature target, CardModel shivCard, decimal baseDmg, int subtractPb)
    {
        decimal num;
        if (subtractPb > 0)
        {
            EnchantmentModel? ench = shivCard.Enchantment;
            decimal emul = ench != null ? ench.EnchantDamageMultiplicative(baseDmg, ValueProp.Move) : 1m;
            if (emul == 1m)
            {
                num = _hooks.ModifyDamage(_run, _cs, target, player.Creature, baseDmg - subtractPb, ValueProp.Move, shivCard, null, ModifyDamageHookType.All, CardPreviewMode.Normal);
            }
            else
            {
                decimal postEnch = baseDmg;
                postEnch += ench!.EnchantDamageAdditive(postEnch, ValueProp.Move);
                postEnch *= emul;
                num = Math.Max(0m, Hook.ModifyDamageInternal(_run, _cs, target, player.Creature, postEnch - subtractPb, ValueProp.Move, shivCard, null, ModifyDamageHookType.All, out _));
            }
        }
        else
        {
            num = _hooks.ModifyDamage(_run, _cs, target, player.Creature, baseDmg, ValueProp.Move, shivCard, null, ModifyDamageHookType.All, CardPreviewMode.Normal);
        }
        List<DamageResult> results = CreatureCmd.GetDamageResultsPreview(_run, _cs, target, num, ValueProp.Move, player.Creature, shivCard, DamagePreviewTiming.Immediate);
        int sum = 0;
        for (int i = 0; i < results.Count; i++)
        {
            sum += results[i].TotalDamage + results[i].OverkillDamage;
        }
        return Math.Max(0, sum);
    }

    private void CalcShivDamagePair(Player player, Creature target, CardModel shivCard, decimal baseDmg, int pbLiveAmt, out int withPb, out int noPb)
    {
        withPb = CalcShivDamageRaw(player, target, shivCard, baseDmg, subtractPb: 0);
        noPb = pbLiveAmt > 0 ? Math.Min(withPb, CalcShivDamageRaw(player, target, shivCard, baseDmg, subtractPb: pbLiveAmt)) : withPb;
    }

    private void GetProtoShivDamage(ref CalcShivProtoCache cache, Player player, Creature enemy, CalcShivKind kind, int pbLiveAmt, out int withPb, out int noPb)
    {
        switch (kind)
        {
            case CalcShivKind.GenBase:
                if (!cache.HasBase)
                {
                    CalcShivDamagePair(player, enemy, _calcShivBase!, _calcShivBase!.DynamicVars.Damage.BaseValue, pbLiveAmt, out cache.BaseWithPb, out cache.BaseNoPb);
                    cache.HasBase = true;
                }
                withPb = cache.BaseWithPb;
                noPb = cache.BaseNoPb;
                return;
            case CalcShivKind.GenUpg:
                if (!cache.HasUpg)
                {
                    CalcShivDamagePair(player, enemy, _calcShivUpg!, _calcShivUpg!.DynamicVars.Damage.BaseValue, pbLiveAmt, out cache.UpgWithPb, out cache.UpgNoPb);
                    cache.HasUpg = true;
                }
                withPb = cache.UpgWithPb;
                noPb = cache.UpgNoPb;
                return;
            case CalcShivKind.GenInky:
                if (!cache.HasInky)
                {
                    CalcShivDamagePair(player, enemy, _calcShivInky!, _calcShivInky!.DynamicVars.Damage.BaseValue, pbLiveAmt, out cache.InkyWithPb, out cache.InkyNoPb);
                    cache.HasInky = true;
                }
                withPb = cache.InkyWithPb;
                noPb = cache.InkyNoPb;
                return;
            default:
                if (!cache.HasUpgInky)
                {
                    CalcShivDamagePair(player, enemy, _calcShivUpgInky!, _calcShivUpgInky!.DynamicVars.Damage.BaseValue, pbLiveAmt, out cache.UpgInkyWithPb, out cache.UpgInkyNoPb);
                    cache.HasUpgInky = true;
                }
                withPb = cache.UpgInkyWithPb;
                noPb = cache.UpgInkyNoPb;
                return;
        }
    }

    private int CalcCardDmgWithSkip(Player player, Creature enemy, CardModel card, decimal rawBase, ValueProp props, Creature? dealer, int skipMask)
    {
        decimal num = _hooks.ModifyDamageSkipping(_run, _cs, enemy, dealer, rawBase, props, card, skipMask);
        List<DamageResult> results = CreatureCmd.GetDamageResultsPreview(_run, _cs, enemy, num, props, player.Creature, card, DamagePreviewTiming.Immediate);
        int sum = 0;
        for (int i = 0; i < results.Count; i++)
        {
            sum += results[i].TotalDamage + results[i].OverkillDamage;
        }
        return Math.Max(0, sum);
    }

    private bool TryGetCardDamageSource(in CalcCard c, Player player, Creature enemy, out decimal rawBase, out ValueProp props, out Creature? dealer, out bool isArrow, out bool isOsty)
    {
        CardModel? card = c.Model;
        if (card != null && c.DmgVar >= 0)
        {
            if (c.DmgVar == _cCalcDamage && card.DynamicVars.TryGetValue("CalculatedDamage", out DynamicVar? cdv0) && cdv0 is CalculatedDamageVar cdv)
            {
                rawBase = cdv.Calculate(enemy);
                props = cdv.Props;
                isOsty = cdv.IsFromOsty;
                dealer = isOsty ? player.Osty : player.Creature;
                isArrow = props.HasFlag(ValueProp.FromArrow);
                return true;
            }
            if (c.DmgVar == _cDamage)
            {
                if (!c.DmgAllowEnchant && card.DynamicVars.TryGetValue("Damage", out DynamicVar? dv0) && dv0 is DamageVar dv)
                {
                    rawBase = dv.BaseValue;
                    props = dv.Props;
                    isOsty = false;
                    dealer = player.Creature;
                    isArrow = props.HasFlag(ValueProp.FromArrow);
                    return true;
                }
                if (c.DmgAllowEnchant && card.Enchantment != null && card.Enchantment.DynamicVars.TryGetValue("Damage", out DynamicVar? edv0) && edv0 is DamageVar edv)
                {
                    rawBase = edv.BaseValue;
                    props = edv.Props;
                    isOsty = false;
                    dealer = player.Creature;
                    isArrow = props.HasFlag(ValueProp.FromArrow);
                    return true;
                }
            }
            if (c.DmgVar == _cOstyDamage && card.DynamicVars.TryGetValue("OstyDamage", out DynamicVar? odv0) && odv0 is OstyDamageVar odv)
            {
                rawBase = odv.BaseValue;
                props = odv.Props;
                isOsty = true;
                dealer = player.Osty;
                isArrow = props.HasFlag(ValueProp.FromArrow);
                return true;
            }
        }
        rawBase = 0m;
        props = default;
        dealer = player.Creature;
        isArrow = false;
        isOsty = false;
        return false;
    }

    private void CalcShivOnceSet(Player player, Creature enemy, CardModel shivCard, decimal baseDmg, int pbLiveAmt, in CalcOnceDmgInfo onceDmg,
        out int noOnce, out int dG, out int dS, out int dGS, out int dGigant, out int dVigor)
    {
        int skipG = onceDmg.SkipMask & (HookCache.OnceDmgSkipVigor | HookCache.OnceDmgSkipLethality | HookCache.OnceDmgSkipPenNib | HookCache.OnceDmgSkipGigantification);
        int skipA = onceDmg.SkipMask & (HookCache.OnceDmgSkipAim | HookCache.OnceDmgSkipQuietus);
        int skipS = pbLiveAmt > 0 ? HookCache.OnceDmgSkipPhantomBlades : 0;
        int skipAll = skipG | skipA | skipS;
        noOnce = CalcCardDmgWithSkip(player, enemy, shivCard, baseDmg, ValueProp.Move, player.Creature, skipAll);
        dG = onceDmg.GeneralLive ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, shivCard, baseDmg, ValueProp.Move, player.Creature, skipA | skipS) - noOnce) : 0;
        dS = pbLiveAmt > 0 ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, shivCard, baseDmg, ValueProp.Move, player.Creature, skipG | skipA) - noOnce) : 0;
        dGS = onceDmg.GeneralLive && pbLiveAmt > 0
            ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, shivCard, baseDmg, ValueProp.Move, player.Creature, skipA) - noOnce)
            : (onceDmg.GeneralLive ? dG : dS);
        dGigant = onceDmg.GigantRem >= 2
            ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, shivCard, baseDmg, ValueProp.Move, player.Creature, skipAll & ~HookCache.OnceDmgSkipGigantification) - noOnce)
            : 0;
        dVigor = onceDmg.VigorAmt > 0 && onceDmg.NonVigorGeneralLive
            ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, shivCard, baseDmg, ValueProp.Move, player.Creature, skipAll & ~HookCache.OnceDmgSkipVigor) - noOnce)
            : 0;
    }

    private void GetProtoShivOnceDamage(ref CalcShivProtoCache cache, Player player, Creature enemy, CalcShivKind kind, int pbLiveAmt, in CalcOnceDmgInfo onceDmg,
        out int noOnce, out int dG, out int dS, out int dGS, out int dGigant, out int dVigor)
    {
        switch (kind)
        {
            case CalcShivKind.GenBase:
                if (!cache.HasBase)
                {
                    CalcShivOnceSet(player, enemy, _calcShivBase!, _calcShivBase!.DynamicVars.Damage.BaseValue, pbLiveAmt, in onceDmg,
                        out cache.BaseNoOnce, out cache.BaseG, out cache.BaseS, out cache.BaseGS, out cache.BaseGigant, out cache.BaseVigor);
                    cache.HasBase = true;
                }
                noOnce = cache.BaseNoOnce; dG = cache.BaseG; dS = cache.BaseS; dGS = cache.BaseGS; dGigant = cache.BaseGigant; dVigor = cache.BaseVigor;
                return;
            case CalcShivKind.GenUpg:
                if (!cache.HasUpg)
                {
                    CalcShivOnceSet(player, enemy, _calcShivUpg!, _calcShivUpg!.DynamicVars.Damage.BaseValue, pbLiveAmt, in onceDmg,
                        out cache.UpgNoOnce, out cache.UpgG, out cache.UpgS, out cache.UpgGS, out cache.UpgGigant, out cache.UpgVigor);
                    cache.HasUpg = true;
                }
                noOnce = cache.UpgNoOnce; dG = cache.UpgG; dS = cache.UpgS; dGS = cache.UpgGS; dGigant = cache.UpgGigant; dVigor = cache.UpgVigor;
                return;
            case CalcShivKind.GenInky:
                if (!cache.HasInky)
                {
                    CalcShivOnceSet(player, enemy, _calcShivInky!, _calcShivInky!.DynamicVars.Damage.BaseValue, pbLiveAmt, in onceDmg,
                        out cache.InkyNoOnce, out cache.InkyG, out cache.InkyS, out cache.InkyGS, out cache.InkyGigant, out cache.InkyVigor);
                    cache.HasInky = true;
                }
                noOnce = cache.InkyNoOnce; dG = cache.InkyG; dS = cache.InkyS; dGS = cache.InkyGS; dGigant = cache.InkyGigant; dVigor = cache.InkyVigor;
                return;
            default:
                if (!cache.HasUpgInky)
                {
                    CalcShivOnceSet(player, enemy, _calcShivUpgInky!, _calcShivUpgInky!.DynamicVars.Damage.BaseValue, pbLiveAmt, in onceDmg,
                        out cache.UpgInkyNoOnce, out cache.UpgInkyG, out cache.UpgInkyS, out cache.UpgInkyGS, out cache.UpgInkyGigant, out cache.UpgInkyVigor);
                    cache.HasUpgInky = true;
                }
                noOnce = cache.UpgInkyNoOnce; dG = cache.UpgInkyG; dS = cache.UpgInkyS; dGS = cache.UpgInkyGS; dGigant = cache.UpgInkyGigant; dVigor = cache.UpgInkyVigor;
                return;
        }
    }

    /// <summary>DMG_REACHABLE(e) (contract 1.4) for a hittable enemy row <paramref name="e"/>.</summary>
    private int CalcDamage(
        Player player,
        PlayerCombatState pcs,
        int e,
        Creature enemy,
        int nCand,
        int nHittable,
        int energy,
        int stars,
        int arrows,
        in CalcLimits limits,
        int pbLiveAmt,
        int dupStacks,
        bool hasAnyShivCand,
        in CalcReplayBudget replay,
        in CalcOnceDmgInfo onceDmg,
        int chemXBonus,
        int mementoMoriTargetRow,
        int playerHp,
        bool intangible,
        bool tungstenRod,
        int beatingRemCap,
        int buffers,
        int handCount,
        int freeSlotsBase,
        out bool capped)
    {
        if (limits.MaxCards <= 0)
        {
            capped = false;
            return 0;
        }
        _paying.Clear();
        _payKeys.Clear();
        _ktShivDmgCount = 0;
        int freeSum = 0;
        int freePbBonus = 0;
        Span<int> per = stackalloc int[nCand];
        Span<int> val = stackalloc int[nCand];
        Span<int> dupBonusArr = stackalloc int[nCand];
        Span<int> directDupArr = stackalloc int[nCand];
        Span<int> pbBonusArr = stackalloc int[nCand];
        Span<int> genShivsArr = stackalloc int[nCand];
        Span<int> genShivDmgArr = stackalloc int[nCand];
        Span<int> fiendHitsArr = stackalloc int[nCand];
        Span<int> fiendPerArr = stackalloc int[nCand];
        Span<int> selfLossArr = stackalloc int[nCand];
        Span<int> ktCountArr = stackalloc int[nCand];
        Span<int> onceGArr = stackalloc int[nCand];
        Span<int> onceAArr = stackalloc int[nCand];
        Span<int> onceGAArr = stackalloc int[nCand];
        Span<int> onceSArr = stackalloc int[nCand];
        Span<int> onceGSArr = stackalloc int[nCand];
        Span<int> onceGigantArr = stackalloc int[nCand];
        Span<int> onceVigorArr = stackalloc int[nCand];
        Span<int> onceXPerGArr = stackalloc int[nCand];
        Span<int> onceXPerAArr = stackalloc int[nCand];
        Span<int> onceXPerGAArr = stackalloc int[nCand];
        Span<int> onceXPerGigantArr = stackalloc int[nCand];
        Span<int> onceXPerVigorArr = stackalloc int[nCand];
        Span<int> onceShivGArr = stackalloc int[nCand];
        Span<int> onceShivGSArr = stackalloc int[nCand];
        Span<int> onceShivGigantArr = stackalloc int[nCand];
        Span<int> onceShivVigorArr = stackalloc int[nCand];
        Span<bool> aimsAt = stackalloc bool[nCand];
        Span<bool> isArrowDmgArr = stackalloc bool[nCand];
        Span<bool> isOstyDmgArr = stackalloc bool[nCand];
        Span<bool> isShivCardArr = stackalloc bool[nCand];
        CalcShivProtoCache shivCache = default;
        bool hasStormOfSteel = false;
        bool hasFiendFire = false;
        bool hasTheMoon = false;
        bool hasSelfLossAtk = false;
        for (int i = 0; i < nCand; i++)
        {
            ref CalcCard c = ref _calcCards[i];
            if (c.IsSkill && limits.MaxSkills <= 0)
            {
                continue;
            }
            if (Options.Calc6Truth && c.IsBound && limits.MaxBound <= 0)
            {
                continue;
            }
            if (c.IsStormOfSteel && c.GenShivs > 0)
            {
                hasStormOfSteel = true;
            }
            if (c.IsFiendFire)
            {
                hasFiendFire = true;
            }
            if (c.IsTheMoon)
            {
                hasTheMoon = true;
            }
            if (Options.CalcClassTruthMisc && c.SelfHpLoss > 0 && (c.Model is Hemokinesis || c.Model is Breakthrough))
            {
                hasSelfLossAtk = true;
            }
        }
        bool useOnceDmg = onceDmg.Active;
        int skipG = onceDmg.SkipMask & (HookCache.OnceDmgSkipVigor | HookCache.OnceDmgSkipLethality | HookCache.OnceDmgSkipPenNib | HookCache.OnceDmgSkipGigantification);
        int skipA = onceDmg.SkipMask & (HookCache.OnceDmgSkipAim | HookCache.OnceDmgSkipQuietus);
        for (int i = 0; i < nCand; i++)
        {
            ref CalcCard c = ref _calcCards[i];
            if (c.IsSkill && limits.MaxSkills <= 0)
            {
                continue;
            }
            if (Options.Calc6Truth && c.IsBound && limits.MaxBound <= 0)
            {
                continue;
            }
            int pe = c.DmgUntargeted;
            if (c.DmgVar >= 0)
            {
                int nv = _w.CollectVarsOf(T.Cards, c.Row, _calcVarIdx);
                pe = CalcVar(nv, c.DmgVar, e, out int targeted, c.DmgAllowEnchant) ? targeted : c.DmgUntargeted;
            }
            if (Options.CalcClassTruthMisc && c.Model is Nail && !ArrowCmd.CreatureIsImpaledByArrow(enemy))
            {
                pe = 0;
            }
            // e is hittable here (the caller skips the rest)
            bool aims;
            if (Options.CalcClassTruthMisc && c.Model is MementoMori)
            {
                aims = mementoMoriTargetRow >= 0 ? (e == mementoMoriTargetRow) : (nHittable == 1);
            }
            else
            {
                aims = c.Tt is TargetType.AnyEnemy or TargetType.AllEnemies || (c.Tt == TargetType.RandomEnemy && nHittable == 1);
            }
            int cardHits = c.Hits;
            if (Options.CalcClassTruthMisc && c.Model is Dismantle && !enemy.HasPower<VulnerablePower>())
            {
                cardHits = c.Model.CombatState != null && c.Model.Owner != null
                    ? Math.Max(0, (int)Hook.ModifyAttackHitCount(c.Model.CombatState, DamageCmd.Attack(0m).FromCard(c.Model, null), 1))
                    : 1;
            }
            bool noReplayExtra = c.IsFlakCannon || c.IsFiendFire || c.IsOstySacrifice;
            int effReplay = noReplayExtra ? 1 : c.ReplayMult;
            aimsAt[i] = aims;
            isArrowDmgArr[i] = false;
            isOstyDmgArr[i] = false;
            isShivCardArr[i] = c.ShivKind == CalcShivKind.HandShiv;
            onceGArr[i] = 0; onceAArr[i] = 0; onceGAArr[i] = 0; onceSArr[i] = 0; onceGSArr[i] = 0; onceGigantArr[i] = 0; onceVigorArr[i] = 0;
            onceXPerGArr[i] = 0; onceXPerAArr[i] = 0; onceXPerGAArr[i] = 0; onceXPerGigantArr[i] = 0; onceXPerVigorArr[i] = 0;
            onceShivGArr[i] = 0; onceShivGSArr[i] = 0; onceShivGigantArr[i] = 0; onceShivVigorArr[i] = 0;
            fiendHitsArr[i] = 0; fiendPerArr[i] = 0;
            ktCountArr[i] = 0;
            int selfLoss = 0;
            if (Options.CalcClassTruthMisc && c.SelfHpLoss > 0 && (c.Model is Hemokinesis || c.Model is Breakthrough))
            {
                selfLoss = Math.Max(0, (intangible ? Math.Min(c.SelfHpLoss, 1) : c.SelfHpLoss) - (tungstenRod ? 1 : 0));
            }
            selfLossArr[i] = selfLoss;

            int peBase = pe;
            int oG = 0, oA = 0, oGA = 0, oS = 0, oGS = 0, oGig = 0, oVig = 0;
            if (useOnceDmg && aims && pe > 0 && c.DmgVar >= 0 && TryGetCardDamageSource(in c, player, enemy, out decimal rawBase, out ValueProp props, out Creature? dealer, out bool isArrow, out bool isOsty))
            {
                isArrowDmgArr[i] = isArrow;
                isOstyDmgArr[i] = isOsty;
                bool isShiv = c.ShivKind == CalcShivKind.HandShiv;
                int skipS = (isShiv && pbLiveAmt > 0) ? HookCache.OnceDmgSkipPhantomBlades : 0;
                int skipAll = skipG | skipA | skipS;
                peBase = CalcCardDmgWithSkip(player, enemy, c.Model!, rawBase, props, dealer, skipAll);
                int peG = onceDmg.GeneralLive ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, c.Model!, rawBase, props, dealer, skipA | skipS) - peBase) : 0;
                int peA = onceDmg.ArrowLive && isArrow ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, c.Model!, rawBase, props, dealer, skipG | skipS) - peBase) : 0;
                int peGA = onceDmg.GeneralLive && onceDmg.ArrowLive && isArrow
                    ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, c.Model!, rawBase, props, dealer, skipS) - peBase)
                    : (isArrow ? (onceDmg.GeneralLive ? peG : peA) : peG);
                int peS = isShiv && pbLiveAmt > 0 ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, c.Model!, rawBase, props, dealer, skipG | skipA) - peBase) : 0;
                int peGS = isShiv && onceDmg.GeneralLive && pbLiveAmt > 0
                    ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, c.Model!, rawBase, props, dealer, skipA) - peBase)
                    : (isShiv ? (onceDmg.GeneralLive ? peG : peS) : 0);
                int peGig = onceDmg.GigantRem >= 2 && c.IsAttack
                    ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, c.Model!, rawBase, props, dealer, skipAll & ~HookCache.OnceDmgSkipGigantification) - peBase)
                    : 0;
                int peVig = onceDmg.VigorAmt > 0 && !isOsty && onceDmg.NonVigorGeneralLive
                    ? Math.Max(0, CalcCardDmgWithSkip(player, enemy, c.Model!, rawBase, props, dealer, skipAll & ~HookCache.OnceDmgSkipVigor) - peBase)
                    : 0;
                bool isVarHits = (c.IsX || c.IsStarX) && !c.HasHits;
                if (isVarHits || c.IsFiendFire)
                {
                    onceXPerGArr[i] = peG;
                    onceXPerAArr[i] = peA;
                    onceXPerGAArr[i] = peGA;
                    onceXPerGigantArr[i] = peGig;
                    onceXPerVigorArr[i] = peVig;
                }
                else
                {
                    oG = peG * cardHits;
                    oA = peA * cardHits;
                    oGA = peGA * cardHits;
                    oS = peS * cardHits;
                    oGS = peGS * cardHits;
                    oGig = peGig * cardHits;
                    oVig = peVig * cardHits;
                }
            }
            per[i] = peBase;
            int v = aims ? peBase * cardHits * effReplay : 0;
            int directDup = aims && !noReplayExtra ? peBase * cardHits : 0;
            int dupB = directDup;
            int pbB = oS;
            int gShivs = 0;
            int gShivDmg = 0;
            if (c.IsFiendFire && aims)
            {
                fiendHitsArr[i] = cardHits;
                fiendPerArr[i] = peBase;
            }
            if (c.ShivKind == CalcShivKind.HandShiv)
            {
                if (!useOnceDmg && aims && pbLiveAmt > 0 && cardHits > 0 && effReplay > 0)
                {
                    CardModel shivCard = c.Model!;
                    int peNoPb = Math.Min(pe, CalcShivDamageRaw(player, enemy, shivCard, shivCard.DynamicVars.Damage.BaseValue, subtractPb: pbLiveAmt));
                    v = peNoPb * cardHits * effReplay;
                    directDup = noReplayExtra ? 0 : peNoPb * cardHits;
                    dupB = directDup;
                    pbB = Math.Max(0, pe - peNoPb);
                }
            }
            else if (c.ShivKind is CalcShivKind.GenBase or CalcShivKind.GenUpg or CalcShivKind.GenInky)
            {
                if ((c.GenShivs > 0 || c.IsTheMoon) && limits.MaxCards > 1)
                {
                    int sNoBase, sPb;
                    if (useOnceDmg)
                    {
                        GetProtoShivOnceDamage(ref shivCache, player, enemy, c.ShivKind, pbLiveAmt, in onceDmg,
                            out sNoBase, out int sG, out sPb, out int sGS, out int sGig, out int sVig);
                        onceShivGArr[i] = sG;
                        onceShivGSArr[i] = sGS;
                        onceShivGigantArr[i] = sGig;
                        onceShivVigorArr[i] = sVig;
                    }
                    else
                    {
                        GetProtoShivDamage(ref shivCache, player, enemy, c.ShivKind, pbLiveAmt, out int sWithPb, out sNoBase);
                        sPb = Math.Max(0, sWithPb - sNoBase);
                    }
                    gShivs = c.GenShivs;
                    gShivDmg = sNoBase;
                    v += gShivs * sNoBase;
                    dupB += c.ExtraDupShivs * sNoBase;
                    pbB = Math.Max(pbB, sPb);
                }
            }
            else if (c.ShivKind == CalcShivKind.KnifeTrap && aims)
            {
                if (Options.CalcClassTruthMisc && limits.MaxCards <= 1)
                {
                    v = 0;
                    directDup = 0;
                    dupB = 0;
                    pbB = 0;
                }
                else
                {
                    bool ktUpg = c.Model!.IsUpgraded;
                    IReadOnlyList<CardModel> exhaust = pcs.ExhaustPile.Cards;
                    int ktNoBaseSum = 0;
                    int ktPbMax = 0, ktGMax = 0, ktGSMax = 0, ktGigMax = 0, ktVigMax = 0;
                    int ktCnt = 0;
                    for (int ei = 0; ei < exhaust.Count; ei++)
                    {
                        CardModel ex = exhaust[ei];
                        if (!HasShivTag(ex))
                        {
                            continue;
                        }
                        int exNoBase, exPb, exG = 0, exGS = 0, exGig = 0, exVig = 0;
                        if (useOnceDmg)
                        {
                            if (ex.Enchantment == null)
                            {
                                CalcShivKind k = (ktUpg || ex.IsUpgraded) ? CalcShivKind.GenUpg : CalcShivKind.GenBase;
                                GetProtoShivOnceDamage(ref shivCache, player, enemy, k, pbLiveAmt, in onceDmg,
                                    out exNoBase, out exG, out exPb, out exGS, out exGig, out exVig);
                            }
                            else if (ktUpg && !ex.IsUpgraded && ex.Enchantment is Inky)
                            {
                                GetProtoShivOnceDamage(ref shivCache, player, enemy, CalcShivKind.GenUpgInky, pbLiveAmt, in onceDmg,
                                    out exNoBase, out exG, out exPb, out exGS, out exGig, out exVig);
                            }
                            else
                            {
                                decimal bd = ex.DynamicVars.Damage.BaseValue + (ktUpg && !ex.IsUpgraded ? 2m : 0m);
                                CalcShivOnceSet(player, enemy, ex, bd, pbLiveAmt, in onceDmg,
                                    out exNoBase, out exG, out exPb, out exGS, out exGig, out exVig);
                            }
                        }
                        else
                        {
                            int exWithPb;
                            if (ex.Enchantment == null)
                            {
                                CalcShivKind k = (ktUpg || ex.IsUpgraded) ? CalcShivKind.GenUpg : CalcShivKind.GenBase;
                                GetProtoShivDamage(ref shivCache, player, enemy, k, pbLiveAmt, out exWithPb, out exNoBase);
                            }
                            else if (ktUpg && !ex.IsUpgraded && ex.Enchantment is Inky)
                            {
                                GetProtoShivDamage(ref shivCache, player, enemy, CalcShivKind.GenUpgInky, pbLiveAmt, out exWithPb, out exNoBase);
                            }
                            else
                            {
                                decimal bd = ex.DynamicVars.Damage.BaseValue + (ktUpg && !ex.IsUpgraded ? 2m : 0m);
                                CalcShivDamagePair(player, enemy, ex, bd, pbLiveAmt, out exWithPb, out exNoBase);
                            }
                            exPb = Math.Max(0, exWithPb - exNoBase);
                        }
                        ktNoBaseSum += exNoBase;
                        if (exPb > ktPbMax) ktPbMax = exPb;
                        if (exG > ktGMax) ktGMax = exG;
                        if (exGS > ktGSMax) ktGSMax = exGS;
                        if (exGig > ktGigMax) ktGigMax = exGig;
                        if (exVig > ktVigMax) ktVigMax = exVig;
                        if (Options.CalcClassTruthMisc && limits.MaxCards < int.MaxValue && ktCnt < _ktShivDmgBuf.Length)
                        {
                            _ktShivDmgBuf[ktCnt++] = exNoBase;
                        }
                    }
                    if (ktCnt > 1)
                    {
                        Array.Sort(_ktShivDmgBuf, 0, ktCnt);
                        Array.Reverse(_ktShivDmgBuf, 0, ktCnt);
                    }
                    if (ktCnt > _ktShivDmgCount)
                    {
                        _ktShivDmgCount = ktCnt;
                    }
                    ktCountArr[i] = ktCnt;
                    v = ktNoBaseSum * effReplay;
                    directDup = ktNoBaseSum;
                    dupB = ktNoBaseSum;
                    pbB = ktPbMax;
                    onceShivGArr[i] = ktGMax;
                    onceShivGSArr[i] = ktGSMax;
                    onceShivGigantArr[i] = ktGigMax;
                    onceShivVigorArr[i] = ktVigMax;
                }
            }
            onceGArr[i] = oG;
            onceAArr[i] = oA;
            onceGAArr[i] = oGA;
            onceSArr[i] = oS;
            onceGSArr[i] = oGS;
            onceGigantArr[i] = oGig;
            onceVigorArr[i] = oVig;
            val[i] = v;
            directDupArr[i] = directDup;
            bool replayApplies = replay.HasAny && replay.AppliesTo(c.IsSkill, c.IsAttack, c.IsWahOrCho);
            dupBonusArr[i] = replayApplies ? dupB : 0;
            pbBonusArr[i] = pbB;
            genShivsArr[i] = gShivs;
            genShivDmgArr[i] = gShivDmg;
            bool anyOnceDelta = oG > 0 || oA > 0 || oGA > 0 || oS > 0 || oGS > 0 || onceShivGArr[i] > 0 || onceShivGSArr[i] > 0 || onceXPerGArr[i] > 0 || onceXPerAArr[i] > 0;
            if (!(v > 0 || pbB > 0 || anyOnceDelta || (c.IsTheMoon && limits.MaxCards > 1 && gShivDmg > 0) || ((c.IsX || c.IsStarX) && aims && (peBase > 0 || onceXPerGArr[i] > 0 || onceXPerAArr[i] > 0))))
            {
                continue;
            }
            bool mustOptimize = c.FreeMask != 0
                || limits.MaxCards < int.MaxValue
                || (c.IsSkill && limits.MaxSkills < int.MaxValue)
                || (Options.Calc6Truth && c.IsBound && limits.MaxBound < int.MaxValue)
                || hasStormOfSteel
                || hasFiendFire
                || hasTheMoon
                || (replayApplies && dupB > 0)
                || (useOnceDmg && (anyOnceDelta || c.IsAttack || c.ShivKind != CalcShivKind.None))
                || (hasSelfLossAtk && selfLoss > 0);
            if (!mustOptimize && !c.IsX && !c.IsStarX && !c.UsesArrow && c.Cost == 0 && c.Star == 0)
            {
                freeSum += v;
                if (pbB > freePbBonus)
                {
                    freePbBonus = pbB;
                }
                continue;
            }
            _paying.Add(i);
            long capEst;
            if (c.IsX)
            {
                int estX = energy + chemXBonus;
                if (c.IsHeavenlyDrill && estX >= c.HeavenlyDrillThresh)
                {
                    estX *= 2;
                }
                capEst = (long)(peBase + onceXPerGArr[i] + onceXPerAArr[i]) * (effReplay + (replayApplies ? 1 : 0)) * estX;
            }
            else if (c.IsStarX)
            {
                int estS = stars + chemXBonus;
                capEst = (long)(peBase + onceXPerGArr[i] + onceXPerAArr[i]) * (effReplay + (replayApplies ? 1 : 0)) * estS;
            }
            else
            {
                capEst = (long)v + pbB + dupBonusArr[i] + Math.Max(Math.Max(oG, oA), Math.Max(oGA, Math.Max(oGS, onceShivGSArr[i])));
            }
            _payKeys.Add(CalcKey(capEst, c.Pos));
        }
        capped = CalcCap();
        int nk = _paying.Count;
        Span<int> xPer = stackalloc int[nk];
        Span<int> xDupPer = stackalloc int[nk];
        bool shivMode = hasAnyShivCand;
        for (int k = 0; k < nk; k++)
        {
            int i = _paying[k];
            ref CalcCard c = ref _calcCards[i];
            bool noReplayExtra = c.IsFlakCannon || c.IsFiendFire || c.IsOstySacrifice;
            int effReplay = noReplayExtra ? 1 : c.ReplayMult;
            bool replayApplies = replay.HasAny && replay.AppliesTo(c.IsSkill, c.IsAttack, c.IsWahOrCho);
            _kCost[k] = c.Cost;
            _kStar[k] = c.Star;
            _kArrow[k] = c.UsesArrow ? 1 : 0;
            _kFreeMask[k] = c.FreeMask;
            _kX[k] = c.IsX;
            _kStarX[k] = c.IsStarX;
            _kSkill[k] = c.IsSkill;
            _kAttack[k] = c.IsAttack;
            _kWahOrCho[k] = c.IsWahOrCho;
            _kPlays[k] = effReplay;
            _kPbBonus[k] = pbBonusArr[i];
            _kStorm[k] = c.IsStormOfSteel;
            _kFiendFire[k] = c.IsFiendFire;
            _kFiendHits[k] = fiendHitsArr[i];
            _kFiendPer[k] = fiendPerArr[i];
            _kTheMoon[k] = c.IsTheMoon;
            _kIsKnifeTrap[k] = c.ShivKind == CalcShivKind.KnifeTrap;
            _kKtShivCount[k] = ktCountArr[i];
            _kHandConsumed[k] = c.HandConsumed;
            _kGenShivs[k] = genShivsArr[i];
            _kGenShivDmg[k] = genShivDmgArr[i];
            _kShivRaw[k] = c.GenShivRaw;
            _kShivDiscPerPlay[k] = c.GenShivDiscPerPlay;
            _kDirectDupBonus[k] = directDupArr[i];
            _kHeavenlyDrill[k] = c.IsHeavenlyDrill;
            _kHdThresh[k] = c.HeavenlyDrillThresh;
            _kSelfHpLoss[k] = selfLossArr[i];
            _kIsArrowDmg[k] = isArrowDmgArr[i];
            _kIsOstyDmg[k] = isOstyDmgArr[i];
            _kIsShivCard[k] = isShivCardArr[i];
            _kBound[k] = Options.Calc6Truth && c.IsBound;
            _kOnceG[k] = onceGArr[i];
            _kOnceA[k] = onceAArr[i];
            _kOnceGA[k] = onceGAArr[i];
            _kOnceS[k] = onceSArr[i];
            _kOnceGS[k] = onceGSArr[i];
            _kOnceGigant[k] = onceGigantArr[i];
            _kOnceVigor[k] = onceVigorArr[i];
            _kOnceXPerG[k] = onceXPerGArr[i];
            _kOnceXPerA[k] = onceXPerAArr[i];
            _kOnceXPerGA[k] = onceXPerGAArr[i];
            _kOnceXPerGigant[k] = onceXPerGigantArr[i];
            _kOnceXPerVigor[k] = onceXPerVigorArr[i];
            _kOnceShivG[k] = onceShivGArr[i];
            _kOnceShivGS[k] = onceShivGSArr[i];
            _kOnceShivGigant[k] = onceShivGigantArr[i];
            _kOnceShivVigor[k] = onceShivVigorArr[i];
            // X / StarX card: with a printed hit count its value is per * hits * replay; without one, per * replay * (resource left)
            bool varHits = (c.IsX || c.IsStarX) && !c.HasHits;
            _kVal[k] = varHits ? 0 : val[i];
            _kDupBonus[k] = varHits ? 0 : dupBonusArr[i];
            xPer[k] = varHits && aimsAt[i] ? per[i] * effReplay : 0;
            xDupPer[k] = replayApplies && varHits && aimsAt[i] ? per[i] : 0;
        }
        CalcOnceBlockInfo noOnceBlk = default;
        return freeSum + CalcBest(nk, energy, stars, arrows, limits, xPer, xDupPer, nk, freePbBonus, dupStacks, shivMode,
            out _, out _, freeStretchBonus: 0, useStretchBonus: false,
            replay: in replay, onceBlk: in noOnceBlk, nonAtkOther: 0, ostySacMode: 0, hasParticleWall: false, hasSecondWind: false, out _,
            onceDmg: in onceDmg, chemXBonus: chemXBonus, hasFiendFire: hasFiendFire, hasTheMoon: hasTheMoon, hasSelfLossAtk: hasSelfLossAtk,
            playerHp: playerHp, buffers: buffers, beatingRemCap: beatingRemCap, handCount: handCount, freeSlotsBase: freeSlotsBase);
    }

    private void CalcApplyEnergyWaiver(int m, int nk, int bit, int count, Span<bool> engWaived, ref int effCost)
    {
        for (int c = 0; c < count; c++)
        {
            int bestK = -1, bestCost = 0;
            for (int k = 0; k < nk; k++)
            {
                if ((m & (1 << k)) != 0 && !engWaived[k] && (_kFreeMask[k] & bit) != 0 && _kCost[k] > bestCost)
                {
                    bestCost = _kCost[k];
                    bestK = k;
                }
            }
            if (bestK < 0)
            {
                break;
            }
            engWaived[bestK] = true;
            effCost -= bestCost;
        }
    }

    private void CalcApplyWaivers(int m, int nk, int stars, in CalcLimits lim, int rawCost, int rawStar, out int effCost, out int effStar, out int unusedFreeAnyBoth)
    {
        effCost = rawCost;
        effStar = rawStar;
        unusedFreeAnyBoth = lim.FreeAnyBoth;
        if (rawCost == 0 && rawStar == 0)
        {
            return;
        }
        Span<bool> engWaived = stackalloc bool[SchemaX1.CalcMaxItems];
        Span<bool> starWaived = stackalloc bool[SchemaX1.CalcMaxItems];
        engWaived.Clear();
        starWaived.Clear();
        if (lim.FreeAtk > 0)
        {
            CalcApplyEnergyWaiver(m, nk, FreeBitAttack, lim.FreeAtk, engWaived, ref effCost);
        }
        if (lim.FreeSkl > 0)
        {
            CalcApplyEnergyWaiver(m, nk, FreeBitSkill, lim.FreeSkl, engWaived, ref effCost);
        }
        if (lim.FreePwr > 0)
        {
            CalcApplyEnergyWaiver(m, nk, FreeBitPower, lim.FreePwr, engWaived, ref effCost);
        }
        if (lim.FreeEth > 0)
        {
            CalcApplyEnergyWaiver(m, nk, FreeBitEthereal, lim.FreeEth, engWaived, ref effCost);
        }
        if (lim.FreeAnyEng > 0)
        {
            CalcApplyEnergyWaiver(m, nk, FreeBitAnyEng, lim.FreeAnyEng, engWaived, ref effCost);
        }
        if (lim.FreeAnyBoth > 0)
        {
            int usedBoth = 0;
            for (int c = 0; c < lim.FreeAnyBoth; c++)
            {
                bool needStar = effStar > stars;
                int bestK = -1, bestScore = 0;
                for (int k = 0; k < nk; k++)
                {
                    if ((m & (1 << k)) == 0 || (_kFreeMask[k] & FreeBitAnyBoth) == 0)
                    {
                        continue;
                    }
                    int eSave = engWaived[k] ? 0 : _kCost[k];
                    int sSave = starWaived[k] ? 0 : _kStar[k];
                    int score = needStar ? (sSave * 100 + eSave) : (eSave * 100 + sSave);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestK = k;
                    }
                }
                if (bestK < 0)
                {
                    break;
                }
                usedBoth++;
                if (!engWaived[bestK])
                {
                    engWaived[bestK] = true;
                    effCost -= _kCost[bestK];
                }
                if (!starWaived[bestK])
                {
                    starWaived[bestK] = true;
                    effStar -= _kStar[bestK];
                }
            }
            unusedFreeAnyBoth = lim.FreeAnyBoth - usedBoth;
        }
    }

    private int EvalReplayAllocation(
        int m,
        int nk,
        in CalcReplayBudget replay,
        int xDynDup,
        int sxDynDup,
        int pwK,
        int extraPwCasts,
        bool isBlockMode,
        bool deprioritizeSelfLoss,
        int handCount,
        int freeSlotsBase,
        Span<int> extraPlaysPerK,
        Span<int> extraShivsPerK,
        out int extraPwReplays,
        out int totalExtraPlays,
        out int totalExtraTaintedPlays,
        out int totalExtraBwPlays,
        out int totalExtraSkillPlays,
        bool deprioritizeEnrageSkill = false)
    {
        extraPwReplays = 0;
        totalExtraPlays = 0;
        totalExtraTaintedPlays = 0;
        totalExtraBwPlays = 0;
        totalExtraSkillPlays = 0;
        Span<int> itemIdx = stackalloc int[32];
        Span<int> itemW = stackalloc int[32];
        int cnt = 0;
        for (int k = 0; k < nk; k++)
        {
            extraPlaysPerK[k] = 0;
            if (!isBlockMode)
            {
                extraShivsPerK[k] = 0;
            }
            if ((m & (1 << k)) == 0)
            {
                continue;
            }
            int w = _kDupBonus[k];
            if (!isBlockMode)
            {
                if (_kX[k] && xDynDup > w) w = xDynDup;
                if (_kStarX[k] && sxDynDup > w) w = sxDynDup;
            }
            if ((deprioritizeSelfLoss && _kSelfHpLoss[k] > 0) || (deprioritizeEnrageSkill && _kSkill[k]))
            {
                w = -1;
            }
            int pos = cnt;
            while (pos > 0 && itemW[pos - 1] < w)
            {
                itemIdx[pos] = itemIdx[pos - 1];
                itemW[pos] = itemW[pos - 1];
                pos--;
            }
            itemIdx[pos] = k;
            itemW[pos] = w;
            cnt++;
        }
        int maxVirtPw = pwK >= 0 && extraPwCasts > 0
            ? Math.Min(extraPwCasts, Math.Min(32 - cnt, replay.AnyDup + replay.AnyEcho + replay.AnyAxe + replay.SkillBurst))
            : 0;
        if (maxVirtPw > 0)
        {
            int pwW = _kDupBonus[pwK];
            for (int vi = 0; vi < maxVirtPw; vi++)
            {
                int pos = cnt;
                while (pos > 0 && itemW[pos - 1] < pwW)
                {
                    itemIdx[pos] = itemIdx[pos - 1];
                    itemW[pos] = itemW[pos - 1];
                    pos--;
                }
                itemIdx[pos] = -1; // virtual extra cast of ParticleWall (pwK)
                itemW[pos] = pwW;
                cnt++;
            }
        }
        int rankAll = 0, rankSkill = 0, rankAtk = 0, rankWc = 0;
        int gain = 0;
        for (int i = 0; i < cnt; i++)
        {
            int k = itemIdx[i];
            int rk = k >= 0 ? k : pwK;
            bool isSkill = _kSkill[rk];
            bool isAtk = _kAttack[rk];
            bool isWc = _kWahOrCho[rk];
            int add = 0;
            if (rankAll < replay.AnyDup) add++;
            if (rankAll < replay.AnyEcho) add++;
            if (rankAll < replay.AnyAxe) add++;
            if (isSkill && rankSkill < replay.SkillBurst) add++;
            if (isAtk && rankAtk < replay.AtkOneTwo) add++;
            if (isWc && rankWc < replay.WahChoKi) add++;
            rankAll++;
            if (isSkill) rankSkill++;
            if (isAtk) rankAtk++;
            if (isWc) rankWc++;
            if (add <= 0)
            {
                continue;
            }
            totalExtraPlays += add;
            if (isSkill)
            {
                totalExtraSkillPlays += add;
            }
            if (_kIsTainted[rk])
            {
                totalExtraTaintedPlays += add;
            }
            if (isBlockMode && _kSelfHpLoss[rk] > 0)
            {
                totalExtraBwPlays += add;
            }
            if (k < 0)
            {
                extraPwReplays += add;
                gain += add * _kDupBonus[pwK];
            }
            else
            {
                extraPlaysPerK[k] = add;
                if (!isBlockMode && _kShivRaw[k] > 0)
                {
                    int totPlays = _kPlays[k] + add;
                    int rawTotal = _kShivRaw[k] * totPlays;
                    int capSlots;
                    if (_kShivDiscPerPlay[k] > 0)
                    {
                        int disc = Math.Min(Math.Max(0, handCount - 1), _kShivDiscPerPlay[k] * totPlays);
                        capSlots = Math.Max(0, CardPile.MaxCardsInHand - (handCount - 1 - disc));
                    }
                    else
                    {
                        capSlots = freeSlotsBase;
                    }
                    int newShivs = Math.Min(capSlots, rawTotal);
                    int addShivs = Math.Max(0, newShivs - _kGenShivs[k]);
                    extraShivsPerK[k] = addShivs;
                    gain += add * _kDirectDupBonus[k] + addShivs * _kGenShivDmg[k];
                }
                else
                {
                    int w = itemW[i] >= 0 ? itemW[i] : _kDupBonus[k];
                    gain += add * w;
                }
            }
        }
        return gain;
    }

    private int EvalOnceBlkBonus(
        int m,
        int nk,
        in CalcOnceBlockInfo onceBlk,
        ReadOnlySpan<int> extraPlaysPerK,
        int pwK,
        int extraPwCasts,
        int extraPwReplays,
        int swK,
        int swKEff,
        bool useStretchBonus)
    {
        if (!onceBlk.Active)
        {
            return 0;
        }
        int bestS0 = 0;
        int bestS0Src = -1;
        int bestS0StretchExtra = 0;
        // Collect play-sources (max 2 per item for SecondWind play0 vs replays, total <= 24)
        Span<int> srcS2 = stackalloc int[24];
        Span<int> srcCnt = stackalloc int[24];
        int nSrc = 0;
        for (int k = 0; k < nk; k++)
        {
            if ((m & (1 << k)) == 0)
            {
                continue;
            }
            int totPlays = _kPlays[k] + extraPlaysPerK[k];
            if (k == pwK && extraPwCasts > 0)
            {
                totPlays += extraPwCasts * _kPlays[k] + extraPwReplays;
            }
            if (k == swK)
            {
                int s0 = swKEff * _kSecondWindSlot0Per[k] + _kOnceBlkSlot0[k];
                int s2 = swKEff * _kSecondWind2xPer[k] + _kOnceBlk2x[k];
                if (s0 > 0 || s2 > 0)
                {
                    int si = nSrc++;
                    srcS2[si] = s2;
                    srcCnt[si] = 1;
                    int stEx = useStretchBonus && _kStretchBonus[k] > 0 ? _kStretchBonus[k] * Math.Max(0, onceBlk.Slot0Mult - 1) : 0;
                    if (s0 + stEx > bestS0 + bestS0StretchExtra)
                    {
                        bestS0 = s0;
                        bestS0StretchExtra = stEx;
                        bestS0Src = si;
                    }
                }
                if (totPlays > 1 && (_kOnceBlkSlot0[k] > 0 || _kOnceBlk2x[k] > 0))
                {
                    int si = nSrc++;
                    srcS2[si] = _kOnceBlk2x[k];
                    srcCnt[si] = totPlays - 1;
                    if (_kOnceBlkSlot0[k] > bestS0 + bestS0StretchExtra)
                    {
                        bestS0 = _kOnceBlkSlot0[k];
                        bestS0StretchExtra = 0;
                        bestS0Src = si;
                    }
                }
            }
            else
            {
                // Single-play own-block cards (OstySacrifice or EscapePlan with !epReplaySkill): only play 0 gets full own-block Slot0/2x.
                int fullPlays = (_kOstySac[k] || (_kDupBonus[k] == 0 && _kVal[k] > 0)) ? 1 : totPlays;
                int s0 = _kOnceBlkSlot0[k];
                int s2 = _kOnceBlk2x[k];
                if (s0 > 0 || s2 > 0)
                {
                    int si = nSrc++;
                    srcS2[si] = s2;
                    srcCnt[si] = fullPlays;
                    int stEx = useStretchBonus && _kStretchBonus[k] > 0 ? _kStretchBonus[k] * Math.Max(0, onceBlk.Slot0Mult - 1) : 0;
                    if (s0 + stEx > bestS0 + bestS0StretchExtra)
                    {
                        bestS0 = s0;
                        bestS0StretchExtra = stEx;
                        bestS0Src = si;
                    }
                }
            }
        }
        int total = bestS0 + bestS0StretchExtra;
        if (bestS0Src >= 0)
        {
            srcCnt[bestS0Src]--;
        }
        int rem2x = onceBlk.Extra2xSlots;
        while (rem2x > 0)
        {
            int bestI = -1;
            int bestV = 0;
            for (int i = 0; i < nSrc; i++)
            {
                if (srcCnt[i] > 0 && srcS2[i] > bestV)
                {
                    bestV = srcS2[i];
                    bestI = i;
                }
            }
            if (bestI < 0)
            {
                break;
            }
            int take = Math.Min(rem2x, srcCnt[bestI]);
            total += take * bestV;
            srcCnt[bestI] -= take;
            rem2x -= take;
        }
        return total;
    }

    private int EvalOnceDmgBonus(
        int m,
        int nk,
        in CalcOnceDmgInfo onceDmg,
        ReadOnlySpan<int> extraPlaysPerK,
        int xVal,
        int sxVal,
        int fiendRem,
        ReadOnlySpan<int> activeGenShivsPerK,
        ReadOnlySpan<int> activeKtShivsPerK,
        int freePbBonus)
    {
        // Source family: 0 = Normal, 1 = Arrow, 2 = Shiv, 3 = Osty
        Span<byte> sFam = stackalloc byte[24];
        Span<bool> sCan0 = stackalloc bool[24];
        Span<int> sPlays = stackalloc int[24];
        Span<int> sG = stackalloc int[24];
        Span<int> sA = stackalloc int[24];
        Span<int> sGA = stackalloc int[24];
        Span<int> sS = stackalloc int[24];
        Span<int> sGS = stackalloc int[24];
        Span<int> sGig = stackalloc int[24];
        Span<int> sVig = stackalloc int[24];
        int nSrc = 0;
        for (int k = 0; k < nk; k++)
        {
            if ((m & (1 << k)) == 0)
            {
                continue;
            }
            // Direct attack component
            if (_kFiendFire[k])
            {
                if (fiendRem > 0)
                {
                    int idx = nSrc++;
                    sFam[idx] = 0;
                    sCan0[idx] = true;
                    sPlays[idx] = 1;
                    sG[idx] = fiendRem * _kOnceXPerG[k];
                    sA[idx] = 0;
                    sGA[idx] = sG[idx];
                    sS[idx] = 0;
                    sGS[idx] = 0;
                    sGig[idx] = fiendRem * _kOnceXPerGigant[k];
                    sVig[idx] = fiendRem * _kOnceXPerVigor[k];
                }
            }
            else if (_kX[k] && _kVal[k] == 0)
            {
                if (xVal > 0 && (_kOnceXPerG[k] > 0 || _kOnceXPerA[k] > 0 || _kOnceXPerGA[k] > 0 || _kOnceXPerGigant[k] > 0 || _kOnceXPerVigor[k] > 0))
                {
                    int idx = nSrc++;
                    sFam[idx] = _kIsArrowDmg[k] ? (byte)1 : (_kIsOstyDmg[k] ? (byte)3 : (byte)0);
                    sCan0[idx] = true;
                    sPlays[idx] = _kPlays[k] + extraPlaysPerK[k];
                    sG[idx] = xVal * _kOnceXPerG[k];
                    sA[idx] = xVal * _kOnceXPerA[k];
                    sGA[idx] = xVal * _kOnceXPerGA[k];
                    sS[idx] = 0;
                    sGS[idx] = 0;
                    sGig[idx] = xVal * _kOnceXPerGigant[k];
                    sVig[idx] = xVal * _kOnceXPerVigor[k];
                }
            }
            else if (_kStarX[k] && _kVal[k] == 0)
            {
                if (sxVal > 0 && (_kOnceXPerG[k] > 0 || _kOnceXPerA[k] > 0 || _kOnceXPerGA[k] > 0 || _kOnceXPerGigant[k] > 0 || _kOnceXPerVigor[k] > 0))
                {
                    int idx = nSrc++;
                    sFam[idx] = _kIsArrowDmg[k] ? (byte)1 : (_kIsOstyDmg[k] ? (byte)3 : (byte)0);
                    sCan0[idx] = true;
                    sPlays[idx] = _kPlays[k] + extraPlaysPerK[k];
                    sG[idx] = sxVal * _kOnceXPerG[k];
                    sA[idx] = sxVal * _kOnceXPerA[k];
                    sGA[idx] = sxVal * _kOnceXPerGA[k];
                    sS[idx] = 0;
                    sGS[idx] = 0;
                    sGig[idx] = sxVal * _kOnceXPerGigant[k];
                    sVig[idx] = sxVal * _kOnceXPerVigor[k];
                }
            }
            else if (_kOnceG[k] > 0 || _kOnceA[k] > 0 || _kOnceGA[k] > 0 || _kOnceS[k] > 0 || _kOnceGS[k] > 0 || _kOnceGigant[k] > 0 || _kOnceVigor[k] > 0)
            {
                int idx = nSrc++;
                sFam[idx] = _kIsArrowDmg[k] ? (byte)1 : (_kIsShivCard[k] ? (byte)2 : (_kIsOstyDmg[k] ? (byte)3 : (byte)0));
                sCan0[idx] = true;
                sPlays[idx] = _kPlays[k] + extraPlaysPerK[k];
                sG[idx] = _kOnceG[k];
                sA[idx] = _kOnceA[k];
                sGA[idx] = _kOnceGA[k];
                sS[idx] = _kOnceS[k];
                sGS[idx] = _kOnceGS[k];
                sGig[idx] = _kOnceGigant[k];
                sVig[idx] = _kOnceVigor[k];
            }
            // Generated Shiv or KnifeTrap Shiv component
            int shivPlays = _kIsKnifeTrap[k] ? activeKtShivsPerK[k] : activeGenShivsPerK[k];
            if (shivPlays > 0 && (_kOnceShivG[k] > 0 || _kOnceShivGS[k] > 0 || _kPbBonus[k] > 0 || _kOnceShivGigant[k] > 0 || _kOnceShivVigor[k] > 0))
            {
                int idx = nSrc++;
                sFam[idx] = 2; // Shiv
                sCan0[idx] = !_kAttack[k]; // LeadingStrike (Attack) plays itself before its generated Shiv
                sPlays[idx] = shivPlays;
                sG[idx] = _kOnceShivG[k];
                sA[idx] = 0;
                sGA[idx] = 0;
                sS[idx] = _kPbBonus[k];
                sGS[idx] = _kOnceShivGS[k];
                sGig[idx] = _kOnceShivGigant[k];
                sVig[idx] = _kOnceShivVigor[k];
            }
        }
        if (nSrc == 0)
        {
            return freePbBonus;
        }
        int maxAAll = 0;
        int maxSAll = freePbBonus;
        int maxVigAll = 0;
        for (int i = 0; i < nSrc; i++)
        {
            if (sA[i] > maxAAll) maxAAll = sA[i];
            if (sS[i] > maxSAll) maxSAll = sS[i];
            if (sFam[i] != 3 && sVig[i] > maxVigAll) maxVigAll = sVig[i];
        }
        if (!onceDmg.GeneralLive)
        {
            return maxAAll + maxSAll;
        }
        int best = maxAAll + maxSAll;
        int extraGigSlots = Math.Max(0, onceDmg.GigantRem - 1);
        Span<int> gigRem = stackalloc int[extraGigSlots > 0 ? 24 : 0];
        for (int i0 = 0; i0 < nSrc; i0++)
        {
            if (!sCan0[i0] || sPlays[i0] <= 0)
            {
                continue;
            }
            int cur;
            int remA = 0;
            int remS = 0;
            int remV = 0;
            byte fam = sFam[i0];
            if (fam == 1) // Arrow
            {
                cur = sGA[i0];
                remS = maxSAll;
            }
            else if (fam == 2) // Shiv
            {
                cur = sGS[i0];
                remA = maxAAll;
            }
            else if (fam == 3) // Osty
            {
                cur = sG[i0];
                remA = maxAAll;
                remS = maxSAll;
                remV = maxVigAll;
            }
            else // Normal
            {
                cur = sG[i0];
                remA = maxAAll;
                remS = maxSAll;
            }
            int gigBonus = 0;
            if (extraGigSlots > 0)
            {
                for (int j = 0; j < nSrc; j++)
                {
                    gigRem[j] = sPlays[j] - (j == i0 ? 1 : 0);
                }
                int slots = extraGigSlots;
                while (slots > 0)
                {
                    int bj = -1, bv = 0;
                    for (int j = 0; j < nSrc; j++)
                    {
                        if (gigRem[j] > 0 && sGig[j] > bv)
                        {
                            bv = sGig[j];
                            bj = j;
                        }
                    }
                    if (bj < 0)
                    {
                        break;
                    }
                    int take = Math.Min(slots, gigRem[bj]);
                    gigBonus += take * bv;
                    gigRem[bj] -= take;
                    slots -= take;
                }
            }
            int tot = cur + remA + remS + remV + gigBonus;
            if (tot > best)
            {
                best = tot;
            }
        }
        return best;
    }

    private int CalcSubsetSelfLoss(int m, int nk, ReadOnlySpan<int> extraPlaysPerK, int buffers, int beatingRemCap)
    {
        int curBuf = buffers;
        int curRem = beatingRemCap;
        int loss = 0;
        for (int k = 0; k < nk; k++)
        {
            if ((m & (1 << k)) == 0 || _kSelfHpLoss[k] <= 0)
            {
                continue;
            }
            int hits = _kPlays[k] + extraPlaysPerK[k];
            int per = _kSelfHpLoss[k];
            for (int h = 0; h < hits; h++)
            {
                int rem = per;
                if (curRem != int.MaxValue && rem > curRem)
                {
                    rem = curRem;
                }
                if (rem > 0 && curBuf > 0)
                {
                    curBuf--;
                    rem = 0;
                }
                if (rem > 0)
                {
                    loss += rem;
                    if (curRem != int.MaxValue)
                    {
                        curRem = Math.Max(0, curRem - rem);
                    }
                }
            }
        }
        return loss;
    }

    /// <summary>
    /// Exact 0/1 maximum over subsets of the nk paying items (_kCost/_kStar/_kArrow/_kVal/_kX/_kStarX/_kFreeMask) within
    /// energy, stars, available arrows, card/skill play caps, and limited free-cost waivers; at most one X, one StarX,
    /// and (when shivMode) one StormOfSteel / FiendFire item, plus at most one Phantom Blades / OnceDmg / OnceBlk / Stretch
    /// bonus across the subset.
    /// </summary>
    private int CalcBest(
        int nk,
        int energy,
        int stars,
        int arrows,
        in CalcLimits lim,
        Span<int> xPer,
        Span<int> xDupPer,
        int nx,
        int freePbBonus,
        int dupStacks,
        bool shivMode,
        out int bestCards,
        out bool bestUsedAttack,
        int freeStretchBonus,
        bool useStretchBonus,
        in CalcReplayBudget replay,
        in CalcOnceBlockInfo onceBlk,
        int nonAtkOther,
        int ostySacMode,
        bool hasParticleWall,
        bool hasSecondWind,
        out int bestExtraExhausted,
        in CalcOnceDmgInfo onceDmg = default,
        int chemXBonus = 0,
        bool hasFiendFire = false,
        bool hasTheMoon = false,
        bool hasSelfLossAtk = false,
        int playerHp = 0,
        int buffers = 0,
        int beatingRemCap = int.MaxValue,
        int handCount = 0,
        int freeSlotsBase = 0)
    {
        bool useOnceDmg = onceDmg.Active;
        bool useOnceBlk = onceBlk.Active;
        bool useCalc3Replay = replay.HasCalc3 || (replay.HasAny && (useOnceBlk || useOnceDmg || hasParticleWall || hasSelfLossAtk || (Options.CalcClassTruthMisc && shivMode && lim.MaxCards < int.MaxValue)));
        int best = ostySacMode == 2 ? -1 : ((shivMode || useOnceDmg) ? freePbBonus : (useStretchBonus ? freeStretchBonus : 0));
        int bestMask = 0;
        int bestExh = 0;
        int full = 1 << nk;
        bool hasWaivers = lim.HasFreeWaivers;
        Span<int> topDup = stackalloc int[!useCalc3Replay && dupStacks >= 2 ? SchemaX1.CalcMaxItems : 0];
        Span<int> extraPlaysPerK = stackalloc int[SchemaX1.CalcMaxItems];
        Span<int> extraShivsPerK = stackalloc int[SchemaX1.CalcMaxItems];
        Span<int> activeGenShivsPerK = stackalloc int[SchemaX1.CalcMaxItems];
        Span<int> activeKtShivsPerK = stackalloc int[SchemaX1.CalcMaxItems];
        Span<int> newGenShivs = stackalloc int[SchemaX1.CalcMaxItems];
        Span<int> newKtShivs = stackalloc int[SchemaX1.CalcMaxItems];
        Span<int> ktNextJ = stackalloc int[SchemaX1.CalcMaxItems];
        bool trackHandConsumed = shivMode || hasFiendFire || hasTheMoon;
        _mCost[0] = 0;
        _mStar[0] = 0;
        _mArrow[0] = 0;
        _mVal[0] = 0;
        _mX[0] = 0;
        _mStarX[0] = 0;
        _mCards[0] = 0;
        _mSkills[0] = 0;
        _mBound[0] = 0;
        if (!useCalc3Replay && dupStacks > 0)
        {
            _mDupMax[0] = 0;
        }
        if (useStretchBonus)
        {
            _mStretchMax[0] = 0;
        }
        if (trackHandConsumed)
        {
            _mHandConsumed[0] = 0;
        }
        if (shivMode)
        {
            _mPbBonus[0] = 0;
            _mGenShivs[0] = 0;
            _mStorm[0] = 0;
        }
        if (hasFiendFire)
        {
            _mFiendFire[0] = 0;
        }
        if (hasTheMoon)
        {
            _mTheMoon[0] = 0;
        }
        if (ostySacMode != 0)
        {
            _mOstySac[0] = 0;
        }
        if (hasSecondWind)
        {
            _mSecondWind[0] = 0;
            _mNonAtk[0] = 0;
        }
        if (hasSelfLossAtk)
        {
            _mSelfLoss[0] = 0;
        }
        for (int m = 1; m < full; m++)
        {
            int low = BitOperations.TrailingZeroCount(m);
            int prev = m & (m - 1);
            _mCost[m] = _mCost[prev] + _kCost[low];
            _mStar[m] = _mStar[prev] + _kStar[low];
            _mArrow[m] = _mArrow[prev] + _kArrow[low];
            _mVal[m] = _mVal[prev] + _kVal[low];
            _mX[m] = _mX[prev] + (_kX[low] ? 1 : 0);
            _mStarX[m] = _mStarX[prev] + (_kStarX[low] ? 1 : 0);
            _mCards[m] = _mCards[prev] + 1;
            _mSkills[m] = _mSkills[prev] + (_kSkill[low] ? 1 : 0);
            _mBound[m] = _mBound[prev] + (_kBound[low] ? 1 : 0);
            if (!useCalc3Replay && dupStacks > 0)
            {
                _mDupMax[m] = Math.Max(_mDupMax[prev], _kDupBonus[low]);
            }
            if (useStretchBonus)
            {
                _mStretchMax[m] = Math.Max(_mStretchMax[prev], _kStretchBonus[low]);
            }
            if (trackHandConsumed)
            {
                _mHandConsumed[m] = _mHandConsumed[prev] + _kHandConsumed[low];
            }
            if (shivMode)
            {
                _mPbBonus[m] = Math.Max(_mPbBonus[prev], _kPbBonus[low]);
                _mGenShivs[m] = _mGenShivs[prev] + _kGenShivs[low];
                _mStorm[m] = _mStorm[prev] + (_kStorm[low] ? 1 : 0);
                if (_mStorm[m] > 1)
                {
                    continue;
                }
            }
            if (hasFiendFire)
            {
                _mFiendFire[m] = _mFiendFire[prev] + (_kFiendFire[low] ? 1 : 0);
                if (_mFiendFire[m] > 1 || (shivMode && _mStorm[m] + _mFiendFire[m] > 1))
                {
                    continue;
                }
            }
            if (hasTheMoon)
            {
                _mTheMoon[m] = _mTheMoon[prev] + (_kTheMoon[low] ? 1 : 0);
            }
            if (ostySacMode != 0)
            {
                _mOstySac[m] = _mOstySac[prev] + (_kOstySac[low] ? 1 : 0);
                if (ostySacMode == 1 && _mOstySac[m] > 0)
                {
                    continue;
                }
                if (ostySacMode == 2 && _mOstySac[m] != 1)
                {
                    continue;
                }
                if (ostySacMode == 3 && _mOstySac[m] > 1)
                {
                    continue;
                }
            }
            if (hasSecondWind)
            {
                _mSecondWind[m] = _mSecondWind[prev] + (_kSecondWind[low] ? 1 : 0);
                _mNonAtk[m] = _mNonAtk[prev] + (_kLeavesHandNonAtk[low] ? 1 : 0);
                if (_mSecondWind[m] > 1)
                {
                    continue;
                }
            }
            if (hasSelfLossAtk)
            {
                _mSelfLoss[m] = _mSelfLoss[prev] + (_kSelfHpLoss[low] > 0 ? 1 : 0);
            }
            if (_mArrow[m] > arrows || _mX[m] > 1 || _mStarX[m] > 1 || _mCards[m] > lim.MaxCards || _mSkills[m] > lim.MaxSkills || (Options.Calc6Truth && _mBound[m] > lim.MaxBound))
            {
                continue;
            }
            int effCost = _mCost[m];
            int effStar = _mStar[m];
            int unusedFreeAnyBoth = lim.FreeAnyBoth;
            if (hasWaivers)
            {
                CalcApplyWaivers(m, nk, stars, lim, effCost, effStar, out effCost, out effStar, out unusedFreeAnyBoth);
            }
            if (effCost > energy || effStar > stars)
            {
                continue;
            }
            int v = _mVal[m];
            int xDynDup = 0;
            int sxDynDup = 0;
            int xVal = 0;
            int sxVal = 0;
            if (_mX[m] == 1 && nx > 0)
            {
                for (int k = 0; k < nk; k++)
                {
                    if (_kX[k] && (m & (1 << k)) != 0)
                    {
                        int remE = (energy - effCost) + chemXBonus;
                        if (_kHeavenlyDrill[k] && remE >= _kHdThresh[k])
                        {
                            remE *= 2;
                        }
                        xVal = remE;
                        v += xPer[k] * remE;
                        if (replay.HasAny)
                        {
                            xDynDup = xDupPer[k] * remE;
                        }
                        break;
                    }
                }
            }
            if (_mStarX[m] == 1 && nx > 0)
            {
                for (int k = 0; k < nk; k++)
                {
                    if (_kStarX[k] && (m & (1 << k)) != 0)
                    {
                        int remS = (stars - effStar) + chemXBonus;
                        sxVal = remS;
                        v += xPer[k] * remS;
                        if (replay.HasAny)
                        {
                            sxDynDup = xDupPer[k] * remS;
                        }
                        break;
                    }
                }
            }
            // SecondWind dynamic block (k_eff = nonAtkOther - otherNonAtkPlayed)
            int swK = -1;
            int swKEff = 0;
            if (hasSecondWind && _mSecondWind[m] == 1)
            {
                for (int k = 0; k < nk; k++)
                {
                    if (_kSecondWind[k] && (m & (1 << k)) != 0)
                    {
                        swK = k;
                        break;
                    }
                }
                if (swK >= 0)
                {
                    swKEff = Math.Max(0, nonAtkOther - (_mNonAtk[m] - 1));
                    v += swKEff * _kSecondWindPer[swK];
                }
            }
            // Repeatable ParticleWall extra casts (block mode)
            int pwK = -1;
            int extraPwCasts = 0;
            if (hasParticleWall)
            {
                int bestPwVal = -1;
                for (int k = 0; k < nk; k++)
                {
                    if (_kParticleWall[k] && (m & (1 << k)) != 0 && _kVal[k] > bestPwVal)
                    {
                        bestPwVal = _kVal[k];
                        pwK = k;
                    }
                }
                if (pwK >= 0)
                {
                    int remCap = Math.Min(lim.MaxCards - _mCards[m], lim.MaxSkills - _mSkills[m]);
                    int extraFree = Math.Min(unusedFreeAnyBoth, remCap);
                    int remAfterFree = remCap - extraFree;
                    int remByE = _kCost[pwK] > 0 ? (energy - effCost) / _kCost[pwK] : int.MaxValue;
                    int remByS = _kStar[pwK] > 0 ? (stars - effStar) / _kStar[pwK] : int.MaxValue;
                    int extraPaid = Math.Min(Math.Min(remByE, remByS), remAfterFree);
                    extraPwCasts = Math.Max(0, extraFree + extraPaid);
                    v += extraPwCasts * _kVal[pwK];
                }
            }
            // Replay allocation
            int extraPwReplays = 0;
            if (useCalc3Replay)
            {
                int repGain = EvalReplayAllocation(m, nk, in replay, xDynDup, sxDynDup, pwK, extraPwCasts,
                    isBlockMode: !shivMode && !useOnceDmg && nx == 0, deprioritizeSelfLoss: false,
                    handCount, freeSlotsBase, extraPlaysPerK, extraShivsPerK,
                    out extraPwReplays, out _, out _, out _, out _);
                if (hasSelfLossAtk && _mSelfLoss[m] > 0)
                {
                    int sl = CalcSubsetSelfLoss(m, nk, extraPlaysPerK, buffers, beatingRemCap);
                    if (sl >= playerHp)
                    {
                        repGain = EvalReplayAllocation(m, nk, in replay, xDynDup, sxDynDup, pwK, extraPwCasts,
                            isBlockMode: false, deprioritizeSelfLoss: true,
                            handCount, freeSlotsBase, extraPlaysPerK, extraShivsPerK,
                            out extraPwReplays, out _, out _, out _, out _);
                        sl = CalcSubsetSelfLoss(m, nk, extraPlaysPerK, buffers, beatingRemCap);
                        if (sl >= playerHp)
                        {
                            continue;
                        }
                    }
                }
                v += repGain;
            }
            else
            {
                if (useOnceBlk || useOnceDmg || hasSelfLossAtk || (Options.CalcClassTruthMisc && shivMode && lim.MaxCards < int.MaxValue))
                {
                    for (int k = 0; k < nk; k++)
                    {
                        extraPlaysPerK[k] = 0;
                        extraShivsPerK[k] = 0;
                    }
                }
                if (hasSelfLossAtk && _mSelfLoss[m] > 0)
                {
                    if (CalcSubsetSelfLoss(m, nk, extraPlaysPerK, buffers, beatingRemCap) >= playerHp)
                    {
                        continue;
                    }
                }
                if (dupStacks == 1)
                {
                    int dupGain = _mDupMax[m];
                    if (xDynDup > dupGain) dupGain = xDynDup;
                    if (sxDynDup > dupGain) dupGain = sxDynDup;
                    v += dupGain;
                }
                else if (dupStacks >= 2)
                {
                    int take = Math.Min(dupStacks, _mCards[m]);
                    int cnt = 0;
                    for (int k = 0; k < nk; k++)
                    {
                        if ((m & (1 << k)) == 0)
                        {
                            continue;
                        }
                        int db = _kDupBonus[k];
                        if (_kX[k] && xDynDup > db) db = xDynDup;
                        if (_kStarX[k] && sxDynDup > db) db = sxDynDup;
                        if (db <= 0)
                        {
                            continue;
                        }
                        int pos = cnt;
                        while (pos > 0 && topDup[pos - 1] < db)
                        {
                            if (pos < take)
                            {
                                topDup[pos] = topDup[pos - 1];
                            }
                            pos--;
                        }
                        if (pos < take)
                        {
                            topDup[pos] = db;
                            if (cnt < take) cnt++;
                        }
                    }
                    for (int ti = 0; ti < cnt; ti++)
                    {
                        v += topDup[ti];
                    }
                }
            }
            if (useStretchBonus)
            {
                v += Math.Max(freeStretchBonus, _mStretchMax[m]);
            }
            if (useOnceBlk)
            {
                v += EvalOnceBlkBonus(m, nk, in onceBlk, extraPlaysPerK, pwK, extraPwCasts, extraPwReplays, swK, swKEff, useStretchBonus);
            }
            // FiendFire hand-consumed coupling
            int fiendRem = 0;
            if (hasFiendFire && _mFiendFire[m] == 1)
            {
                int ffK = 0;
                for (int k = 0; k < nk; k++)
                {
                    if (_kFiendFire[k] && (m & (1 << k)) != 0)
                    {
                        ffK = k;
                        break;
                    }
                }
                int mNoFf = m ^ (1 << ffK);
                int otherConsumed = _mHandConsumed[mNoFf];
                int baseHits = _kFiendHits[ffK];
                fiendRem = Math.Max(0, baseHits - otherConsumed);
                v -= (baseHits - fiendRem) * _kFiendPer[ffK];
            }
            if (shivMode || useOnceDmg)
            {
                int pb = shivMode ? Math.Max(freePbBonus, _mPbBonus[m]) : 0;
                int totalGenShivs = shivMode ? _mGenShivs[m] : 0;
                int stormRem = 0;
                int stormK = -1;
                if (shivMode && _mStorm[m] == 1)
                {
                    for (int k = 0; k < nk; k++)
                    {
                        if (_kStorm[k] && (m & (1 << k)) != 0)
                        {
                            stormK = k;
                            break;
                        }
                    }
                    int mNoStorm = m ^ (1 << stormK);
                    int otherConsumed = _mHandConsumed[mNoStorm];
                    int baseStormShivs = _kGenShivs[stormK];
                    stormRem = Math.Max(0, baseStormShivs - otherConsumed);
                    int stormDrop = baseStormShivs - stormRem;
                    v -= stormDrop * _kGenShivDmg[stormK];
                    totalGenShivs -= stormDrop;
                    if (stormRem == 0)
                    {
                        pb = Math.Max(freePbBonus, _mPbBonus[mNoStorm]);
                    }
                }
                // Populate per-k active generated & KnifeTrap Shiv counts
                bool capAutoAndExtra = Options.CalcClassTruthMisc && shivMode && lim.MaxCards < int.MaxValue;
                int totalKtShivs = 0;
                if (shivMode)
                {
                    for (int k = 0; k < nk; k++)
                    {
                        activeGenShivsPerK[k] = 0;
                        activeKtShivsPerK[k] = 0;
                        if ((m & (1 << k)) == 0)
                        {
                            continue;
                        }
                        if (_kStorm[k])
                        {
                            activeGenShivsPerK[k] = stormRem;
                        }
                        else if (_kTheMoon[k])
                        {
                            int otherConsumed = _mHandConsumed[m ^ (1 << k)];
                            int moonShivs = Math.Min(CardPile.MaxCardsInHand, freeSlotsBase + otherConsumed);
                            int addMoon = moonShivs - _kGenShivs[k];
                            v += addMoon * _kGenShivDmg[k];
                            totalGenShivs += addMoon;
                            activeGenShivsPerK[k] = moonShivs;
                        }
                        else if (_kGenShivs[k] > 0)
                        {
                            int addExtra = capAutoAndExtra ? extraShivsPerK[k] : 0;
                            totalGenShivs += addExtra;
                            activeGenShivsPerK[k] = _kGenShivs[k] + addExtra;
                        }
                        else if (_kIsKnifeTrap[k])
                        {
                            int ktPlays = _kPlays[k] + extraPlaysPerK[k];
                            int ktCnt = _kKtShivCount[k] * ktPlays;
                            activeKtShivsPerK[k] = ktCnt;
                            totalKtShivs += ktCnt;
                        }
                    }
                }
                int remPlays = lim.MaxCards < int.MaxValue ? lim.MaxCards - _mCards[m] : int.MaxValue;
                bool needCapShivs = shivMode && lim.MaxCards < int.MaxValue && ((capAutoAndExtra ? (totalGenShivs + totalKtShivs) : totalGenShivs) > remPlays);
                if (needCapShivs)
                {
                    int allGenDmg = 0;
                    int nonGenPb = freePbBonus;
                    for (int k = 0; k < nk; k++)
                    {
                        if ((m & (1 << k)) == 0)
                        {
                            continue;
                        }
                        if (activeGenShivsPerK[k] > 0)
                        {
                            allGenDmg += activeGenShivsPerK[k] * _kGenShivDmg[k];
                        }
                        else if (capAutoAndExtra && _kIsKnifeTrap[k] && activeKtShivsPerK[k] > 0)
                        {
                            int ktPlays = _kPlays[k] + extraPlaysPerK[k];
                            for (int j = 0; j < _kKtShivCount[k]; j++)
                            {
                                allGenDmg += ktPlays * _ktShivDmgBuf[j];
                            }
                        }
                        else if (_kPbBonus[k] > nonGenPb)
                        {
                            nonGenPb = _kPbBonus[k];
                        }
                    }
                    v -= allGenDmg;
                    int left = remPlays;
                    int bestGenPb = 0;
                    int usedMask = 0;
                    newGenShivs.Clear();
                    newKtShivs.Clear();
                    // Track remaining KnifeTrap indices (sorted descending in _ktShivDmgBuf)
                    ktNextJ.Clear();
                    while (left > 0)
                    {
                        int bestK = -1, bestDmg = -1, bestCnt = 0;
                        bool bestIsKt = false;
                        for (int k = 0; k < nk; k++)
                        {
                            if ((m & (1 << k)) == 0)
                            {
                                continue;
                            }
                            if ((usedMask & (1 << k)) == 0 && activeGenShivsPerK[k] > 0)
                            {
                                int dmg = _kGenShivDmg[k];
                                if (bestK < 0 || dmg > bestDmg || (dmg == bestDmg && _kPbBonus[k] > _kPbBonus[bestK]))
                                {
                                    bestK = k;
                                    bestDmg = dmg;
                                    bestCnt = activeGenShivsPerK[k];
                                    bestIsKt = false;
                                }
                            }
                            else if (capAutoAndExtra && _kIsKnifeTrap[k] && ktNextJ[k] < _kKtShivCount[k])
                            {
                                int dmg = _ktShivDmgBuf[ktNextJ[k]];
                                int cnt = _kPlays[k] + extraPlaysPerK[k];
                                if (bestK < 0 || dmg > bestDmg || (dmg == bestDmg && _kPbBonus[k] > _kPbBonus[bestK]))
                                {
                                    bestK = k;
                                    bestDmg = dmg;
                                    bestCnt = cnt;
                                    bestIsKt = true;
                                }
                            }
                        }
                        if (bestK < 0)
                        {
                            break;
                        }
                        int take = Math.Min(left, bestCnt);
                        v += take * bestDmg;
                        left -= take;
                        if (bestIsKt)
                        {
                            ktNextJ[bestK]++;
                            newKtShivs[bestK] += take;
                        }
                        else
                        {
                            usedMask |= 1 << bestK;
                            newGenShivs[bestK] = take;
                        }
                        if (_kPbBonus[bestK] > bestGenPb)
                        {
                            bestGenPb = _kPbBonus[bestK];
                        }
                    }
                    pb = Math.Max(nonGenPb, bestGenPb);
                    for (int k = 0; k < nk; k++)
                    {
                        activeGenShivsPerK[k] = newGenShivs[k];
                        if (capAutoAndExtra && _kIsKnifeTrap[k])
                        {
                            activeKtShivsPerK[k] = newKtShivs[k];
                        }
                    }
                }
                if (useOnceDmg)
                {
                    v += EvalOnceDmgBonus(m, nk, in onceDmg, extraPlaysPerK, xVal, sxVal, fiendRem, activeGenShivsPerK, activeKtShivsPerK, freePbBonus);
                }
                else
                {
                    v += pb;
                }
            }
            if (v > best)
            {
                best = v;
                bestMask = m;
                bestExh = swKEff;
            }
        }
        bestCards = _mCards[bestMask];
        bestExtraExhausted = bestExh;
        bestUsedAttack = false;
        if (bestMask != 0)
        {
            for (int k = 0; k < nk; k++)
            {
                if (_kAttack[k] && (bestMask & (1 << k)) != 0)
                {
                    bestUsedAttack = true;
                    break;
                }
            }
        }
        return best;
    }

    /// <summary>
    /// Mode B joint loss-minimizing block knapsack used only when playing block cards can add extra incoming/EOT/self damage
    /// (CalcTainted: VitalSparkPower -> TaintedPower per played Tainted card; CalcWitheringPresence: WitheringPresencePower
    /// -> Wither added to hand every 6 plays; CalcClassTruthMisc: BloodWall self HpLoss). Evaluates CalcSimLoss per feasible
    /// subset and minimizes (loss, -netBlock).
    /// </summary>
    private void CalcBestJointBlock(
        Player player,
        int handCount,
        int nk,
        int nHits,
        int nFoe,
        int energy,
        int stars,
        int arrows,
        in CalcLimits lim,
        int hp,
        int block,
        int lossNow,
        int plating,
        int frostBlock,
        bool cloakClasp,
        bool rippleBasin,
        int attacksPlayedTurn,
        bool orichalcum,
        bool fakeOrichalcum,
        int wuppyHp,
        int ostyHp,
        bool intangible,
        bool tungstenRod,
        int beatingRemCap,
        int buffers,
        int thorns,
        int reflect,
        ReadOnlySpan<int> foeHpSpan,
        ReadOnlySpan<int> foeBlockSpan,
        ReadOnlySpan<bool> foeCanDie,
        ReadOnlySpan<int> foeExplosive,
        int freeSum,
        int freeCount,
        int freeStretchBonus,
        bool freeUsedAttack,
        int dupStacks,
        bool useStretchBonus,
        bool taintedActive,
        ReadOnlySpan<int> vitalSparkSources,
        int artifact,
        bool witherActive,
        ReadOnlySpan<int> witherCardsLeft,
        int nextWitherDmg,
        bool enrageActive,
        ReadOnlySpan<int> foeEnrage,
        in CalcReplayBudget replay,
        in CalcOnceBlockInfo onceBlk,
        int shadowmeldAmt,
        int csFrostEff,
        int flameBarrier,
        int playerDoom,
        int nonAtkOther,
        int ostySacMode,
        bool hasParticleWall,
        bool hasSecondWind,
        bool bloodWallActive,
        out int blockReachable,
        out int lossMin,
        int initPlays = 0,
        int initTaintedPlays = 0,
        int initSkillPlays = 0,
        bool playerGambit = false)
    {
        bool useOnceBlk = onceBlk.Active;
        bool useCalc3Replay = replay.HasCalc3 || (replay.HasAny && (useOnceBlk || hasParticleWall || bloodWallActive || enrageActive));
        // Precompute hit damage rows per Tainted play count t = 0..maxTaintedPlays.
        int maxTaintedPlays = initTaintedPlays;
        int stride = Math.Max(1, nHits);
        if (taintedActive)
        {
            int nTaintedItems = 0;
            for (int k = 0; k < nk; k++)
            {
                if (_kIsTainted[k])
                {
                    maxTaintedPlays += _kTaintedPlays[k];
                    nTaintedItems++;
                }
            }
            if (replay.HasAny)
            {
                int repSum = replay.AnyDup + replay.AnyEcho + replay.AnyAxe + replay.SkillBurst + replay.AtkOneTwo + replay.WahChoKi;
                maxTaintedPlays += Math.Min(repSum, Math.Max(1, nTaintedItems) * 6);
            }
            if (hasParticleWall)
            {
                maxTaintedPlays += 12;
            }
            int needBuf = (maxTaintedPlays + 1) * stride;
            if (_taintedHitBuf.Length < needBuf)
            {
                _taintedHitBuf = new int[Math.Max(needBuf, _taintedHitBuf.Length * 2)];
            }
            if (_taintedExtraDmgBuf.Length < maxTaintedPlays + 1)
            {
                _taintedExtraDmgBuf = new int[Math.Max(maxTaintedPlays + 1, _taintedExtraDmgBuf.Length * 2)];
            }
            for (int h = 0; h < nHits; h++)
            {
                _taintedHitBuf[h] = _hitDmg[h];
            }
            _taintedExtraDmgBuf[0] = 0;
            int allyCount = _cs!._allies.Count;
            for (int t = 1; t <= maxTaintedPlays; t++)
            {
                int extraT = 0;
                int artLeft = artifact;
                for (int play = 0; play < t; play++)
                {
                    for (int j = 0; j < vitalSparkSources.Length; j++)
                    {
                        if (artLeft > 0)
                        {
                            artLeft--;
                        }
                        else
                        {
                            extraT += vitalSparkSources[j];
                        }
                    }
                }
                int rowOff = t * stride;
                if (extraT <= 0)
                {
                    for (int h = 0; h < nHits; h++)
                    {
                        _taintedHitBuf[rowOff + h] = _hitDmg[h];
                    }
                    _taintedExtraDmgBuf[t] = 0;
                    continue;
                }
                int extraSum = 0;
                int lastIntentRow = -2;
                int lastSourceFoe = -2;
                int lastModDmg = 0;
                for (int h = 0; h < nHits; h++)
                {
                    int ir = _hitIntentRow[h];
                    if (_hitPowered[h] && ir >= 0 && ir < _intentAttacks.Length && _intentAttacks[ir] is AttackIntent atk && atk.DamageCalc != null)
                    {
                        int sf = _hitSourceFoe[h];
                        int newDmg;
                        if (ir == lastIntentRow && sf == lastSourceFoe)
                        {
                            newDmg = lastModDmg;
                        }
                        else
                        {
                            int ei = _calcFoes[sf] - allyCount;
                            Creature attacker = _cs._enemies[ei];
                            decimal mod = _hooks.ModifyDamage(_run, _cs, player.Creature, attacker, atk.DamageCalc() + extraT, ValueProp.Move, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
                            newDmg = Math.Max(0, (int)mod);
                            lastIntentRow = ir;
                            lastSourceFoe = sf;
                            lastModDmg = newDmg;
                        }
                        _taintedHitBuf[rowOff + h] = newDmg;
                        if (newDmg > _hitDmg[h])
                        {
                            extraSum += newDmg - _hitDmg[h];
                        }
                    }
                    else
                    {
                        _taintedHitBuf[rowOff + h] = _hitDmg[h];
                    }
                }
                _taintedExtraDmgBuf[t] = extraSum;
            }
        }

        // Precompute hit damage rows per Skill play count sk = 0..maxSkillPlays when an attacking enemy has EnragePower.
        int maxSkillPlays = initSkillPlays;
        if (enrageActive)
        {
            int nSkillItems = 0;
            for (int k = 0; k < nk; k++)
            {
                if (_kSkill[k])
                {
                    maxSkillPlays += _kSkillPlays[k];
                    nSkillItems++;
                }
            }
            if (replay.HasAny)
            {
                int repSum = replay.AnyDup + replay.AnyEcho + replay.AnyAxe + replay.SkillBurst;
                maxSkillPlays += Math.Min(repSum, Math.Max(1, nSkillItems) * 6);
            }
            if (hasParticleWall)
            {
                maxSkillPlays += 20;
            }
            int needBuf = (maxSkillPlays + 1) * stride;
            if (_enrageHitBuf.Length < needBuf)
            {
                _enrageHitBuf = new int[Math.Max(needBuf, _enrageHitBuf.Length * 2)];
            }
            if (_enrageExtraDmgBuf.Length < maxSkillPlays + 1)
            {
                _enrageExtraDmgBuf = new int[Math.Max(maxSkillPlays + 1, _enrageExtraDmgBuf.Length * 2)];
            }
            for (int h = 0; h < nHits; h++)
            {
                _enrageHitBuf[h] = _hitDmg[h];
            }
            _enrageExtraDmgBuf[0] = 0;
            int allyCountE = _cs!._allies.Count;
            for (int sk = 1; sk <= maxSkillPlays; sk++)
            {
                int rowOff = sk * stride;
                int extraSum = 0;
                int lastIntentRow = -2;
                int lastSourceFoe = -2;
                int lastModDmg = 0;
                for (int h = 0; h < nHits; h++)
                {
                    int ir = _hitIntentRow[h];
                    int sf = _hitSourceFoe[h];
                    if (_hitPowered[h] && sf >= 0 && sf < foeEnrage.Length && foeEnrage[sf] > 0
                        && ir >= 0 && ir < _intentAttacks.Length && _intentAttacks[ir] is AttackIntent atk && atk.DamageCalc != null)
                    {
                        int newDmg;
                        if (ir == lastIntentRow && sf == lastSourceFoe)
                        {
                            newDmg = lastModDmg;
                        }
                        else
                        {
                            int ei = _calcFoes[sf] - allyCountE;
                            Creature attacker = _cs._enemies[ei];
                            decimal mod = _hooks.ModifyDamage(_run, _cs, player.Creature, attacker, atk.DamageCalc() + (decimal)(sk * foeEnrage[sf]), ValueProp.Move, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
                            newDmg = Math.Max(0, (int)mod);
                            lastIntentRow = ir;
                            lastSourceFoe = sf;
                            lastModDmg = newDmg;
                        }
                        _enrageHitBuf[rowOff + h] = newDmg;
                        if (newDmg > _hitDmg[h])
                        {
                            extraSum += newDmg - _hitDmg[h];
                        }
                    }
                    else
                    {
                        _enrageHitBuf[rowOff + h] = _hitDmg[h];
                    }
                }
                _enrageExtraDmgBuf[sk] = extraSum;
            }
        }

        int bestLoss = (ostySacMode == 2 || initPlays > 0 || initTaintedPlays > 0 || initSkillPlays > 0) ? int.MaxValue : lossNow;
        int bestNetBlock = 0;
        int witherHitDmg = intangible ? Math.Min(nextWitherDmg, 1) : nextWitherDmg;
        Span<int> witherHitsBuf = stackalloc int[16];
        Span<int> combHitBuf = stackalloc int[taintedActive && enrageActive ? Math.Max(1, nHits) : 0];
        Span<int> dupT = stackalloc int[!useCalc3Replay && dupStacks > 0 ? SchemaX1.CalcMaxItems : 0];
        Span<int> dupN = stackalloc int[!useCalc3Replay && dupStacks > 0 ? SchemaX1.CalcMaxItems : 0];
        Span<int> extraPlaysPerK = stackalloc int[SchemaX1.CalcMaxItems];
        Span<int> unusedExtraShivs = stackalloc int[SchemaX1.CalcMaxItems];

        void EvalCandidate(int rawBlkGain, int cardsUsed, int extraExhausted, bool usedAttack, int totalPlays, int taintedPlays, int skillPlays, int bwPlays, int bwDmg, Span<int> wBuf,
            Span<int> cHitBuf, ReadOnlySpan<int> fHp, ReadOnlySpan<int> fBlk, ReadOnlySpan<bool> fCanDie, ReadOnlySpan<int> fExp, ReadOnlySpan<int> wLeft,
            ReadOnlySpan<int> vsSrc, ReadOnlySpan<int> fEnr)
        {
            int totalNewWithers = 0;
            if (witherActive && totalPlays > 0)
            {
                for (int wi = 0; wi < wLeft.Length; wi++)
                {
                    int cl = wLeft[wi];
                    if (totalPlays >= cl)
                    {
                        totalNewWithers += 1 + (totalPlays - cl) / 6;
                    }
                }
            }
            int handAfterCards = Math.Max(0, handCount - cardsUsed - extraExhausted);
            int freeHandSlots = Math.Max(0, CardPile.MaxCardsInHand - handAfterCards);
            int withersInHand = Math.Min(totalNewWithers, freeHandSlots);
            int nWitherHits = Math.Min(withersInHand, wBuf.Length);
            for (int wh = 0; wh < nWitherHits; wh++)
            {
                wBuf[wh] = witherHitDmg;
            }
            int handAtEnd = handAfterCards + withersInHand;
            int rawEndBlock = plating + frostBlock
                + (cloakClasp ? handAtEnd * _cCloakClaspBlock : 0)
                + (rippleBasin && attacksPlayedTurn == 0 && !usedAttack ? _cRippleBasinBlock : 0);
            if (block + rawBlkGain == 0)
            {
                rawEndBlock += (orichalcum ? _cOrichalcumBlock : 0) + (fakeOrichalcum ? _cFakeOrichalcumBlock : 0);
            }
            int curEndBlock = (Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 ? ApplyShadowmeld(rawEndBlock, shadowmeldAmt) : rawEndBlock) + csFrostEff;
            int availBlk = block + rawBlkGain + curEndBlock;
            ReadOnlySpan<int> hitOverride = default;
            int extraTaintedDmg = 0;
            int extraEnrageDmg = 0;
            if (taintedActive && taintedPlays > 0 && enrageActive && skillPlays > 0)
            {
                int extraT = 0;
                int artLeft = artifact;
                for (int play = 0; play < taintedPlays; play++)
                {
                    for (int j = 0; j < vsSrc.Length; j++)
                    {
                        if (artLeft > 0) artLeft--;
                        else extraT += vsSrc[j];
                    }
                }
                int allyCntC = _cs!._allies.Count;
                int extraSumC = 0;
                for (int h = 0; h < nHits; h++)
                {
                    int ir = _hitIntentRow[h];
                    int sf = _hitSourceFoe[h];
                    int enrAdd = sf >= 0 && sf < fEnr.Length ? skillPlays * fEnr[sf] : 0;
                    int totAdd = extraT + enrAdd;
                    if (totAdd > 0 && _hitPowered[h] && ir >= 0 && ir < _intentAttacks.Length && _intentAttacks[ir] is AttackIntent atk && atk.DamageCalc != null)
                    {
                        int ei = _calcFoes[sf] - allyCntC;
                        decimal mod = _hooks.ModifyDamage(_run, _cs, player.Creature, _cs._enemies[ei], atk.DamageCalc() + totAdd, ValueProp.Move, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
                        int nd = Math.Max(0, (int)mod);
                        cHitBuf[h] = nd;
                        if (nd > _hitDmg[h]) extraSumC += nd - _hitDmg[h];
                    }
                    else
                    {
                        cHitBuf[h] = _hitDmg[h];
                    }
                }
                hitOverride = cHitBuf[..nHits];
                extraEnrageDmg = extraSumC;
            }
            else if (taintedActive && taintedPlays > 0)
            {
                int ti = Math.Min(taintedPlays, maxTaintedPlays);
                hitOverride = _taintedHitBuf.AsSpan(ti * stride, nHits);
                extraTaintedDmg = _taintedExtraDmgBuf[ti];
            }
            else if (enrageActive && skillPlays > 0)
            {
                int si = Math.Min(skillPlays, maxSkillPlays);
                hitOverride = _enrageHitBuf.AsSpan(si * stride, nHits);
                extraEnrageDmg = _enrageExtraDmgBuf[si];
            }
            int loss = CalcSimLoss(nHits, availBlk, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect, nFoe, fHp, fBlk, fCanDie, fExp, wBuf[..nWitherHits], hitOverride,
                flameBarrier: flameBarrier, playerDoom: playerDoom, selfUnblockableCount: bwPlays, selfUnblockableDmg: bwDmg, playerGambit: playerGambit);
            int extraWitherDmg = withersInHand * witherHitDmg;
            int netBlock = Math.Max(0, rawBlkGain - extraTaintedDmg - extraEnrageDmg - extraWitherDmg);
            if (loss < bestLoss || (loss == bestLoss && netBlock > bestNetBlock))
            {
                bestLoss = loss;
                bestNetBlock = netBlock;
            }
        }

        if ((freeCount > 0 || initPlays > 0 || initTaintedPlays > 0 || initSkillPlays > 0) && ostySacMode != 2)
        {
            int freeBlk = freeSum + (useStretchBonus ? freeStretchBonus : 0);
            EvalCandidate(freeBlk, freeCount, 0, freeUsedAttack, totalPlays: initPlays, taintedPlays: initTaintedPlays, skillPlays: initSkillPlays, bwPlays: 0, bwDmg: 0, witherHitsBuf, combHitBuf, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, witherCardsLeft, vitalSparkSources, foeEnrage);
        }

        int full = 1 << nk;
        bool hasWaivers = lim.HasFreeWaivers;
        _mCost[0] = 0;
        _mStar[0] = 0;
        _mArrow[0] = 0;
        _mVal[0] = 0;
        _mCards[0] = 0;
        _mSkills[0] = 0;
        _mBound[0] = 0;
        _mPlays[0] = 0;
        _mTaintedPlays[0] = 0;
        _mSkillPlays[0] = 0;
        _mUsedAttack[0] = false;
        if (useStretchBonus)
        {
            _mStretchMax[0] = 0;
        }
        if (ostySacMode != 0)
        {
            _mOstySac[0] = 0;
        }
        if (hasSecondWind)
        {
            _mSecondWind[0] = 0;
            _mNonAtk[0] = 0;
        }
        if (bloodWallActive)
        {
            _mSelfLoss[0] = 0;
        }
        for (int m = 1; m < full; m++)
        {
            int low = BitOperations.TrailingZeroCount(m);
            int prev = m & (m - 1);
            _mCost[m] = _mCost[prev] + _kCost[low];
            _mStar[m] = _mStar[prev] + _kStar[low];
            _mArrow[m] = _mArrow[prev] + _kArrow[low];
            _mVal[m] = _mVal[prev] + _kVal[low];
            _mCards[m] = _mCards[prev] + 1;
            _mSkills[m] = _mSkills[prev] + (_kSkill[low] ? 1 : 0);
            _mBound[m] = _mBound[prev] + (_kBound[low] ? 1 : 0);
            _mPlays[m] = _mPlays[prev] + _kPlays[low];
            _mTaintedPlays[m] = _mTaintedPlays[prev] + _kTaintedPlays[low];
            _mSkillPlays[m] = _mSkillPlays[prev] + _kSkillPlays[low];
            _mUsedAttack[m] = _mUsedAttack[prev] || _kAttack[low];
            if (useStretchBonus)
            {
                _mStretchMax[m] = Math.Max(_mStretchMax[prev], _kStretchBonus[low]);
            }
            if (ostySacMode != 0)
            {
                _mOstySac[m] = _mOstySac[prev] + (_kOstySac[low] ? 1 : 0);
                if (ostySacMode == 1 && _mOstySac[m] > 0) continue;
                if (ostySacMode == 2 && _mOstySac[m] != 1) continue;
                if (ostySacMode == 3 && _mOstySac[m] > 1) continue;
            }
            if (hasSecondWind)
            {
                _mSecondWind[m] = _mSecondWind[prev] + (_kSecondWind[low] ? 1 : 0);
                _mNonAtk[m] = _mNonAtk[prev] + (_kLeavesHandNonAtk[low] ? 1 : 0);
                if (_mSecondWind[m] > 1) continue;
            }
            if (bloodWallActive)
            {
                _mSelfLoss[m] = _mSelfLoss[prev] + (_kSelfHpLoss[low] > 0 ? _kPlays[low] : 0);
            }
            if (_mArrow[m] > arrows || _mCards[m] > lim.MaxCards || _mSkills[m] > lim.MaxSkills || (Options.Calc6Truth && _mBound[m] > lim.MaxBound))
            {
                continue;
            }
            int effCost = _mCost[m];
            int effStar = _mStar[m];
            int unusedFreeAnyBoth = lim.FreeAnyBoth;
            if (hasWaivers)
            {
                CalcApplyWaivers(m, nk, stars, lim, effCost, effStar, out effCost, out effStar, out unusedFreeAnyBoth);
            }
            if (effCost > energy || effStar > stars)
            {
                continue;
            }
            int swK = -1;
            int swKEff = 0;
            int swBlk = 0;
            if (hasSecondWind && _mSecondWind[m] == 1)
            {
                for (int k = 0; k < nk; k++)
                {
                    if (_kSecondWind[k] && (m & (1 << k)) != 0)
                    {
                        swK = k;
                        break;
                    }
                }
                if (swK >= 0)
                {
                    swKEff = Math.Max(0, nonAtkOther - (_mNonAtk[m] - 1));
                    swBlk = swKEff * _kSecondWindPer[swK];
                }
            }
            int bwBasePlays = bloodWallActive ? _mSelfLoss[m] : 0;
            int bwDmg = 0;
            if (bwBasePlays > 0)
            {
                for (int k = 0; k < nk; k++)
                {
                    if ((m & (1 << k)) != 0 && _kSelfHpLoss[k] > 0)
                    {
                        bwDmg = _kSelfHpLoss[k];
                        break;
                    }
                }
            }
            int pwK = -1;
            int maxExtraPw = 0;
            if (hasParticleWall)
            {
                int bestPwVal = -1;
                for (int k = 0; k < nk; k++)
                {
                    if (_kParticleWall[k] && (m & (1 << k)) != 0 && _kVal[k] > bestPwVal)
                    {
                        bestPwVal = _kVal[k];
                        pwK = k;
                    }
                }
                if (pwK >= 0)
                {
                    int remCap = Math.Min(lim.MaxCards - _mCards[m], lim.MaxSkills - _mSkills[m]);
                    int extraFree = Math.Min(unusedFreeAnyBoth, remCap);
                    int remAfterFree = remCap - extraFree;
                    int remByE = _kCost[pwK] > 0 ? (energy - effCost) / _kCost[pwK] : int.MaxValue;
                    int remByS = _kStar[pwK] > 0 ? (stars - effStar) / _kStar[pwK] : int.MaxValue;
                    int extraPaid = Math.Min(Math.Min(remByE, remByS), remAfterFree);
                    maxExtraPw = Math.Clamp(extraFree + extraPaid, 0, 20);
                }
            }
            int baseBlk0 = freeSum + _mVal[m] + swBlk + (useStretchBonus ? Math.Max(freeStretchBonus, _mStretchMax[m]) : 0);
            int cardsUsed = freeCount + _mCards[m];
            bool usedAttack = freeUsedAttack || _mUsedAttack[m];
            int basePlays0 = initPlays + _mPlays[m];
            int baseTainted0 = initTaintedPlays + _mTaintedPlays[m];
            int baseSkill0 = initSkillPlays + _mSkillPlays[m];
            for (int exPw = 0; exPw <= maxExtraPw; exPw++)
            {
                int baseBlk = baseBlk0 + (pwK >= 0 ? exPw * _kVal[pwK] : 0);
                int basePlays = basePlays0 + (pwK >= 0 ? exPw * _kPlays[pwK] : 0);
                int baseTainted = baseTainted0 + (pwK >= 0 && _kIsTainted[pwK] ? exPw * _kTaintedPlays[pwK] : 0);
                int baseSkills = baseSkill0 + (pwK >= 0 && _kSkill[pwK] ? exPw * _kSkillPlays[pwK] : 0);
                if (!replay.HasAny)
                {
                    int onceBonus = 0;
                    if (useOnceBlk)
                    {
                        for (int k = 0; k < nk; k++) extraPlaysPerK[k] = 0;
                        onceBonus = EvalOnceBlkBonus(m, nk, in onceBlk, extraPlaysPerK, pwK, exPw, 0, swK, swKEff, useStretchBonus);
                    }
                    EvalCandidate(baseBlk + onceBonus, cardsUsed, swKEff, usedAttack, basePlays, baseTainted, baseSkills, bwBasePlays, bwDmg, witherHitsBuf, combHitBuf, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, witherCardsLeft, vitalSparkSources, foeEnrage);
                }
                else if (useCalc3Replay)
                {
                    int repGain = EvalReplayAllocation(m, nk, in replay, 0, 0, pwK, exPw, isBlockMode: true, deprioritizeSelfLoss: false, 0, 0,
                        extraPlaysPerK, unusedExtraShivs, out int exPwRep, out int exPlays, out int exTainted, out int exBw, out int exSkills);
                    int onceBonus = useOnceBlk ? EvalOnceBlkBonus(m, nk, in onceBlk, extraPlaysPerK, pwK, exPw, exPwRep, swK, swKEff, useStretchBonus) : 0;
                    EvalCandidate(baseBlk + repGain + onceBonus, cardsUsed, swKEff, usedAttack, basePlays + exPlays, baseTainted + exTainted, baseSkills + exSkills, bwBasePlays + exBw, bwDmg, witherHitsBuf, combHitBuf, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, witherCardsLeft, vitalSparkSources, foeEnrage);
                    if (bloodWallActive && exBw > 0)
                    {
                        int repGainSafe = EvalReplayAllocation(m, nk, in replay, 0, 0, pwK, exPw, isBlockMode: true, deprioritizeSelfLoss: true, 0, 0,
                            extraPlaysPerK, unusedExtraShivs, out int exPwRepS, out int exPlaysS, out int exTaintedS, out int exBwS, out int exSkillsS);
                        int onceBonusS = useOnceBlk ? EvalOnceBlkBonus(m, nk, in onceBlk, extraPlaysPerK, pwK, exPw, exPwRepS, swK, swKEff, useStretchBonus) : 0;
                        EvalCandidate(baseBlk + repGainSafe + onceBonusS, cardsUsed, swKEff, usedAttack, basePlays + exPlaysS, baseTainted + exTaintedS, baseSkills + exSkillsS, bwBasePlays + exBwS, bwDmg, witherHitsBuf, combHitBuf, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, witherCardsLeft, vitalSparkSources, foeEnrage);
                    }
                    if (enrageActive && exSkills > 0)
                    {
                        int repGainNonSk = EvalReplayAllocation(m, nk, in replay, 0, 0, pwK, exPw, isBlockMode: true, deprioritizeSelfLoss: bloodWallActive, 0, 0,
                            extraPlaysPerK, unusedExtraShivs, out int exPwRepE, out int exPlaysE, out int exTaintedE, out int exBwE, out int exSkillsE, deprioritizeEnrageSkill: true);
                        int onceBonusE = useOnceBlk ? EvalOnceBlkBonus(m, nk, in onceBlk, extraPlaysPerK, pwK, exPw, exPwRepE, swK, swKEff, useStretchBonus) : 0;
                        EvalCandidate(baseBlk + repGainNonSk + onceBonusE, cardsUsed, swKEff, usedAttack, basePlays + exPlaysE, baseTainted + exTaintedE, baseSkills + exSkillsE, bwBasePlays + exBwE, bwDmg, witherHitsBuf, combHitBuf, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, witherCardsLeft, vitalSparkSources, foeEnrage);
                    }
                }
                else
                {
                    int take = Math.Min(dupStacks, _mCards[m]);
                    if (!taintedActive)
                    {
                        int cnt = 0;
                        for (int k = 0; k < nk; k++)
                        {
                            if ((m & (1 << k)) == 0)
                            {
                                continue;
                            }
                            int db = _kDupBonus[k];
                            int pos = cnt;
                            while (pos > 0 && dupN[pos - 1] < db)
                            {
                                if (pos < take)
                                {
                                    dupN[pos] = dupN[pos - 1];
                                }
                                pos--;
                            }
                            if (pos < take)
                            {
                                dupN[pos] = db;
                                if (cnt < take) cnt++;
                            }
                        }
                        int dupBlk = 0;
                        for (int ti = 0; ti < cnt; ti++)
                        {
                            dupBlk += dupN[ti];
                        }
                        EvalCandidate(baseBlk + dupBlk, cardsUsed, swKEff, usedAttack, basePlays + take, 0, baseSkills, bwBasePlays, bwDmg, witherHitsBuf, combHitBuf, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, witherCardsLeft, vitalSparkSources, foeEnrage);
                    }
                    else
                    {
                        int cntT = 0, cntN = 0;
                        for (int k = 0; k < nk; k++)
                        {
                            if ((m & (1 << k)) == 0)
                            {
                                continue;
                            }
                            int db = _kDupBonus[k];
                            if (_kIsTainted[k])
                            {
                                int pos = cntT;
                                while (pos > 0 && dupT[pos - 1] < db)
                                {
                                    dupT[pos] = dupT[pos - 1];
                                    pos--;
                                }
                                dupT[pos] = db;
                                cntT++;
                            }
                            else
                            {
                                int pos = cntN;
                                while (pos > 0 && dupN[pos - 1] < db)
                                {
                                    dupN[pos] = dupN[pos - 1];
                                    pos--;
                                }
                                dupN[pos] = db;
                                cntN++;
                            }
                        }
                        int minDT = Math.Max(0, take - cntN);
                        int maxDT = Math.Min(take, cntT);
                        for (int dT = minDT; dT <= maxDT; dT++)
                        {
                            int dN = take - dT;
                            int dupBlk = 0;
                            for (int i = 0; i < dT; i++) dupBlk += dupT[i];
                            for (int i = 0; i < dN; i++) dupBlk += dupN[i];
                            EvalCandidate(baseBlk + dupBlk, cardsUsed, swKEff, usedAttack, basePlays + take, baseTainted + dT, baseSkills, bwBasePlays, bwDmg, witherHitsBuf, combHitBuf, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, witherCardsLeft, vitalSparkSources, foeEnrage);
                        }
                    }
                }
            }
        }
        if (bestLoss == int.MaxValue)
        {
            bestLoss = lossNow;
            bestNetBlock = 0;
        }
        blockReachable = CalcCheck(bestNetBlock, 0, "TURN.BLOCK_REACHABLE");
        lossMin = bestLoss;
    }

    // =====================================================================================================
    //  ROUTE (contract 1.7)
    // =====================================================================================================

    private const int RouteInf = int.MaxValue / 4;
    private readonly int[] _rType = new int[SchemaX1.RouteMaxRows];
    private readonly int[] _rChildStart = new int[SchemaX1.RouteMaxRows + 1];
    private readonly int[] _rChild = new int[512];
    private readonly int[] _rOutDeg = new int[SchemaX1.RouteMaxRows];
    private readonly int[] _rColor = new int[SchemaX1.RouteMaxRows];
    private readonly int[] _rOrder = new int[SchemaX1.RouteMaxRows];
    private readonly int[] _rStack = new int[SchemaX1.RouteMaxRows];
    private readonly int[] _rIter = new int[SchemaX1.RouteMaxRows];
    private readonly int[] _rBoss = new int[SchemaX1.RouteMaxRows], _rRest = new int[SchemaX1.RouteMaxRows], _rShop = new int[SchemaX1.RouteMaxRows],
        _rERest = new int[SchemaX1.RouteMaxRows], _rFRest = new int[SchemaX1.RouteMaxRows], _rEBoss = new int[SchemaX1.RouteMaxRows],
        _rFBoss = new int[SchemaX1.RouteMaxRows];
    private readonly ulong[] _rReachLo = new ulong[SchemaX1.RouteMaxRows], _rReachHi = new ulong[SchemaX1.RouteMaxRows];

    private void CalcRoute()
    {
        int n = _w.Count(T.MapNodes);
        if (n > SchemaX1.RouteMaxRows)
        {
            throw new InvalidOperationException($"calc: {n} MAP_NODES rows > {SchemaX1.RouteMaxRows}");
        }
        int boss = -1, second = -1;
        for (int i = 0; i < n; i++)
        {
            int fl = _w.Get(T.MapNodes, i, MapNodeC.Flags);
            if ((fl & MapNodeFlag.Boss) != 0)
            {
                if (boss >= 0)
                {
                    throw new InvalidOperationException("calc: two BOSS map nodes");
                }
                boss = i;
            }
            if ((fl & MapNodeFlag.SecondBoss) != 0)
            {
                if (second >= 0)
                {
                    throw new InvalidOperationException("calc: two SECOND_BOSS map nodes");
                }
                second = i;
            }
            _rType[i] = _w.Get(T.MapNodes, i, MapNodeC.PointType);
            _rOutDeg[i] = 0;
        }
        if (boss < 0)
        {
            throw new InvalidOperationException("calc: no BOSS map node");
        }
        // ---- adjacency (CSR): MAP_EDGES + (m -> BOSS) for sinks + (BOSS -> SECOND_BOSS) ----
        int ne = _w.Count(T.MapEdges);
        for (int k = 0; k < ne; k++)
        {
            int from = _w.Get(T.MapEdges, k, MapEdgeC.From), to = _w.Get(T.MapEdges, k, MapEdgeC.To);
            if ((uint)from >= (uint)n || (uint)to >= (uint)n)
            {
                throw new InvalidOperationException($"calc: MAP_EDGES row {k} ({from} -> {to}) outside {n} nodes");
            }
            _rOutDeg[from]++;
        }
        bool bossToSecond = false;
        if (second >= 0)
        {
            for (int k = 0; k < ne; k++)
            {
                if (_w.Get(T.MapEdges, k, MapEdgeC.From) == boss && _w.Get(T.MapEdges, k, MapEdgeC.To) == second)
                {
                    bossToSecond = true;
                }
            }
        }
        int total = 0;
        for (int i = 0; i < n; i++)
        {
            _rChildStart[i] = total;
            int deg = _rOutDeg[i];
            if (deg == 0 && i != boss && i != second)
            {
                deg = 1; // the added edge to the boss
            }
            if (i == boss && second >= 0 && !bossToSecond)
            {
                deg++;
            }
            total += deg;
        }
        _rChildStart[n] = total;
        if (total > _rChild.Length)
        {
            throw new InvalidOperationException($"calc: {total} map edges");
        }
        Span<int> fill = stackalloc int[n];
        for (int i = 0; i < n; i++)
        {
            fill[i] = _rChildStart[i];
        }
        for (int k = 0; k < ne; k++)
        {
            int from = _w.Get(T.MapEdges, k, MapEdgeC.From);
            _rChild[fill[from]++] = _w.Get(T.MapEdges, k, MapEdgeC.To);
        }
        for (int i = 0; i < n; i++)
        {
            if (_rOutDeg[i] == 0 && i != boss && i != second)
            {
                _rChild[fill[i]++] = boss;
            }
            if (i == boss && second >= 0 && !bossToSecond)
            {
                _rChild[fill[i]++] = second;
            }
        }

        // ---- post-order DFS (acyclicity asserted), then the minima child-first ----
        Array.Clear(_rColor, 0, n);
        int nOrd = 0;
        for (int root = 0; root < n; root++)
        {
            if (_rColor[root] != 0)
            {
                continue;
            }
            int sp = 0;
            _rStack[sp] = root;
            _rIter[sp] = _rChildStart[root];
            _rColor[root] = 1;
            sp++;
            while (sp > 0)
            {
                int v = _rStack[sp - 1];
                if (_rIter[sp - 1] < _rChildStart[v + 1])
                {
                    int c = _rChild[_rIter[sp - 1]++];
                    if (_rColor[c] == 1)
                    {
                        throw new InvalidOperationException($"calc: the map graph has a cycle through node {c}");
                    }
                    if (_rColor[c] == 0)
                    {
                        _rColor[c] = 1;
                        _rStack[sp] = c;
                        _rIter[sp] = _rChildStart[c];
                        sp++;
                    }
                    continue;
                }
                _rColor[v] = 2;
                _rOrder[nOrd++] = v;
                sp--;
            }
        }
        for (int oi = 0; oi < nOrd; oi++)
        {
            int v = _rOrder[oi];
            int type = _rType[v];
            bool rest = type == _cRest, shop = type == _cShop, elite = type == _cElite, fight = elite || type == _cMonster;
            int mBoss = RouteInf, mRest = RouteInf, mShop = RouteInf, mERest = RouteInf, mFRest = RouteInf, mEBoss = RouteInf, mFBoss = RouteInf;
            ulong lo = 0, hi = 0;
            for (int k = _rChildStart[v]; k < _rChildStart[v + 1]; k++)
            {
                int c = _rChild[k];
                mBoss = Math.Min(mBoss, _rBoss[c]);
                mRest = Math.Min(mRest, _rRest[c]);
                mShop = Math.Min(mShop, _rShop[c]);
                mERest = Math.Min(mERest, _rERest[c]);
                mFRest = Math.Min(mFRest, _rFRest[c]);
                mEBoss = Math.Min(mEBoss, _rEBoss[c]);
                mFBoss = Math.Min(mFBoss, _rFBoss[c]);
                lo |= _rReachLo[c];
                hi |= _rReachHi[c];
            }
            int ev = elite ? 1 : 0, fv = fight ? 1 : 0;
            // the SECOND_BOSS node is its own "boss" target (notes/calc/deviations.md D1)
            bool target = v == boss || v == second;
            _rBoss[v] = target ? 0 : RoutePlus(mBoss, 1);
            _rEBoss[v] = target ? 0 : RoutePlus(mEBoss, ev);
            _rFBoss[v] = target ? 0 : RoutePlus(mFBoss, fv);
            _rRest[v] = rest ? 0 : RoutePlus(mRest, 1);
            _rShop[v] = shop ? 0 : RoutePlus(mShop, 1);
            _rERest[v] = rest ? 0 : RoutePlus(mERest, ev);
            _rFRest[v] = rest ? 0 : RoutePlus(mFRest, fv);
            if (v < 64)
            {
                lo |= 1UL << v;
            }
            else
            {
                hi |= 1UL << (v - 64);
            }
            _rReachLo[v] = lo;
            _rReachHi[v] = hi;
        }
        // type masks over the non-boss nodes
        ulong restLo = 0, restHi = 0, shopLo = 0, shopHi = 0, eliteLo = 0, eliteHi = 0, unkLo = 0, unkHi = 0;
        for (int i = 0; i < n; i++)
        {
            if (i == boss || i == second)
            {
                continue;
            }
            int type = _rType[i];
            ulong blo = i < 64 ? 1UL << i : 0, bhi = i < 64 ? 0 : 1UL << (i - 64);
            if (type == _cRest)
            {
                restLo |= blo;
                restHi |= bhi;
            }
            else if (type == _cShop)
            {
                shopLo |= blo;
                shopHi |= bhi;
            }
            else if (type == _cElite)
            {
                eliteLo |= blo;
                eliteHi |= bhi;
            }
            else if (type == _cUnknownNode)
            {
                unkLo |= blo;
                unkHi |= bhi;
            }
        }
        for (int i = 0; i < n; i++)
        {
            if (_w.Get(T.MapNodes, i, MapNodeC.State) != MapNodeState.Reachable)
            {
                continue;
            }
            if (_rBoss[i] >= RouteInf)
            {
                throw new InvalidOperationException($"calc: the BOSS node is not reachable from REACHABLE map node {i}");
            }
            Span<int> row = _w.AddCalcRow(FrameWriter.CalcRoute);
            row[RouteC.OwnerRow] = i;
            row[RouteC.RowsToBoss] = _rBoss[i];
            row[RouteC.RestDist] = RouteOut(_rRest[i]);
            row[RouteC.ShopDist] = RouteOut(_rShop[i]);
            row[RouteC.ElitesToRest] = RouteOut(_rERest[i]);
            row[RouteC.FightsToRest] = RouteOut(_rFRest[i]);
            row[RouteC.ElitesToBoss] = _rEBoss[i];
            row[RouteC.FightsToBoss] = _rFBoss[i];
            ulong lo = _rReachLo[i], hi = _rReachHi[i];
            row[RouteC.NRest] = BitOperations.PopCount(lo & restLo) + BitOperations.PopCount(hi & restHi);
            row[RouteC.NShop] = BitOperations.PopCount(lo & shopLo) + BitOperations.PopCount(hi & shopHi);
            row[RouteC.NElite] = BitOperations.PopCount(lo & eliteLo) + BitOperations.PopCount(hi & eliteHi);
            row[RouteC.NUnknown] = BitOperations.PopCount(lo & unkLo) + BitOperations.PopCount(hi & unkHi);
            Stats.CalcRouteRows++;
        }
    }

    private static int RoutePlus(int m, int add) => m >= RouteInf ? RouteInf : m + add;

    private static int RouteOut(int m) => m >= RouteInf ? -1 : m;
}
