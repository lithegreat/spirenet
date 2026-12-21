using System;
using System.Collections.Generic;
using System.Numerics;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs.History;
using MegaCrit.Sts2.Core.ValueProps;
using SpireHost.Driver;
using SpireHost.Obs.Schema;
using SpireHost.Obs.Vocab;

namespace SpireHost.Obs.Encoding;

/// <summary>
/// Calc6r6 host extension (ResetFlag.Calc6r6Truth, bit 27 = 134217728):
///   - I-12: Full Act GrabBag encounter history (all 3 Elites + deterministic 3rd Elite + Weak/Strong normal masks).
///   - I-13: Public meta-rule counters (PotionRewardOdds, strictly 0-leak PublicCardRarityOffset, lossless VisitedEventIds).
///   - I-22: TENDER_POWER multi-card -1 Str / -1 Dex decay + FLUTTER_POWER unblocked-hit stun &amp; post-stun 100% dmg solver.
/// </summary>
public sealed partial class ObsEncoder
{
    private const int Calc6r6MaxItems = 12;
    private const int Calc6r6CardRarityMaskedSentinel = -10000;

    // Canonical alphabetically sorted v0.114.0 pools per Act (identical to Rust calc6r6.rs)
    private static readonly string[] C6r6OvergrowthElites = { "BYGONE_EFFIGY_ELITE", "BYRDONIS_ELITE", "PHROG_PARASITE_ELITE" };
    private static readonly string[] C6r6OvergrowthWeak = { "FUZZY_WURM_CRAWLER_WEAK", "NIBBITS_WEAK", "SHRINKER_BEETLE_WEAK", "SLIMES_WEAK" };
    private static readonly string[] C6r6OvergrowthStrong =
    {
        "CUBEX_CONSTRUCT_NORMAL", "FLYCONID_NORMAL", "FOGMOG_NORMAL", "INKLETS_NORMAL",
        "MAWLER_NORMAL", "NIBBITS_NORMAL", "OVERGROWTH_CRAWLERS", "RUBY_RAIDERS_NORMAL",
        "SLIMES_NORMAL", "SLITHERING_STRANGLER_NORMAL", "SNAPPING_JAXFRUIT_NORMAL", "VINE_SHAMBLER_NORMAL",
    };
    private static readonly string[] C6r6OvergrowthEvents =
    {
        "AROMA_OF_CHAOS", "BYRDONIS_NEST", "DENSE_VEGETATION", "JUNGLE_MAZE_ADVENTURE",
        "LUMINOUS_CHOIR", "MORPHIC_GROVE", "SAPPHIRE_SEED", "SUNKEN_STATUE",
        "TABLET_OF_TRUTH", "UNREST_SITE", "WELLSPRING", "WHISPERING_HOLLOW", "WOOD_CARVINGS",
    };

    private static readonly string[] C6r6UnderdocksElites = { "PHANTASMAL_GARDENERS_ELITE", "SKULKING_COLONY_ELITE", "TERROR_EEL_ELITE" };
    private static readonly string[] C6r6UnderdocksWeak = { "CORPSE_SLUGS_WEAK", "SEAPUNK_WEAK", "SLUDGE_SPINNER_WEAK", "TOADPOLES_WEAK" };
    private static readonly string[] C6r6UnderdocksStrong =
    {
        "CORPSE_SLUGS_NORMAL", "CULTISTS_NORMAL", "FOSSIL_STALKER_NORMAL", "GREMLIN_MERC_NORMAL",
        "HAUNTED_SHIP_NORMAL", "LIVING_FOG_NORMAL", "PUNCH_CONSTRUCT_NORMAL", "SEAPUNK_NORMAL",
        "SEWER_CLAM_NORMAL", "TWO_TAILED_RATS_NORMAL",
    };
    private static readonly string[] C6r6UnderdocksEvents =
    {
        "ABYSSAL_BATHS", "DOORS_OF_LIGHT_AND_DARK", "DROWNING_BEACON", "ENDLESS_CONVEYOR",
        "PUNCH_OFF", "SPIRALING_WHIRLPOOL", "SUNKEN_STATUE", "SUNKEN_TREASURY",
        "TRASH_HEAP", "WATERFALL_OF_OBVIOUS_SECRETS", "WATERLOGGED_SCRIPTORIUM", "WUPPY_IN_TROUBLE",
    };

    private static readonly string[] C6r6HiveElites = { "DECIMILLIPEDE_ELITE", "ENTOMANCER_ELITE", "INFESTED_PRISMS_ELITE" };
    private static readonly string[] C6r6HiveWeak = { "BOWLBUGS_WEAK", "EXOSKELETONS_WEAK", "THIEVING_HOPPER_WEAK", "TUNNELER_WEAK" };
    private static readonly string[] C6r6HiveStrong =
    {
        "BOWLBUGS_NORMAL", "CHOMPERS_NORMAL", "EXOSKELETONS_NORMAL", "HUNTER_KILLER_NORMAL",
        "LOUSE_PROGENITOR_NORMAL", "MYTES_NORMAL", "OVICOPTER_NORMAL", "SLUMBERING_BEETLE_NORMAL",
        "SPINY_TOAD_NORMAL", "THE_OBSCURA_NORMAL",
    };
    private static readonly string[] C6r6HiveEvents =
    {
        "AMALGAMATOR", "BUGSLAYER", "COLORFUL_PHILOSOPHERS", "COLOSSAL_FLOWER",
        "FIELD_OF_MAN_SIZED_HOLES", "INFESTED_AUTOMATON", "LOST_WISP", "SPIRIT_GRAFTER",
        "THE_LANTERN_KEY", "ZEN_WEAVER",
    };

    private static readonly string[] C6r6GloryElites = { "KNIGHTS_ELITE", "MECHA_KNIGHT_ELITE", "SOUL_NEXUS_ELITE" };
    private static readonly string[] C6r6GloryWeak = { "DEVOTED_SCULPTOR_WEAK", "SCROLLS_OF_BITING_WEAK", "TURRET_OPERATOR_WEAK" };
    private static readonly string[] C6r6GloryStrong =
    {
        "AXEBOTS_NORMAL", "CONSTRUCT_MENAGERIE_NORMAL", "FABRICATOR_NORMAL", "FROG_KNIGHT_NORMAL",
        "GLOBE_HEAD_NORMAL", "OWL_MAGISTRATE_NORMAL", "SCROLLS_OF_BITING_NORMAL", "SLIMED_BERSERKER_NORMAL",
        "THE_LOST_AND_FORGOTTEN_NORMAL",
    };
    private static readonly string[] C6r6GloryEvents =
    {
        "BATTLEWORN_DUMMY", "GRAVE_OF_THE_FORGOTTEN", "HUNGRY_FOR_MUSHROOMS", "REFLECTIONS",
        "ROUND_TEA_PARTY", "SHRINE_OF_THE_WARLORD", "THERMAE_NONUPEIPE", "TINKER_TIME", "TRIAL",
    };

    private static readonly string[] C6r6SharedEvents =
    {
        "BRAIN_LEECH", "CRYSTAL_SPHERE", "DOLL_ROOM", "FAKE_MERCHANT", "MUSEUM_OF_TORTURE",
        "POTION_COURIER", "RANWID_THE_ELDER", "RELIC_TRADER", "ROOM_FULL_OF_CHEESE", "SELF_HELP_BOOK",
        "SLIPPERY_BRIDGE", "STONE_OF_ALL_TIME", "SYMBIOTE", "TEA_MASTER", "THE_FUTURE_OF_POTIONS",
        "THE_LEGENDS_WERE_TRUE", "THIS_OR_THAT", "WAR_HISTORIAN_REPY", "WELCOME_TO_WONGOS",
    };

    private struct Calc6r6FoeData
    {
        public int OwnerRow;
        public int FlutterAmt;
        public int FlutterHitsReachable;
        public int FlutterHitsDeficit;
        public int FlutterPostStunDmg;
        public int FlutterCancelIncoming;
        public int TenderDmgDelta;
        public int Flags;
    }

    private readonly Calc6r6FoeData[] _calc6r6Foes = new Calc6r6FoeData[SchemaX1.FoeCalc6r6MaxRows];
    private int _calc6r6FoeCount;
    private bool _calc6r6HasCalcData;
    private bool _calc6r6HasTender;
    private int _calc6r6TenderBlockDelta;
    private bool _calc6r6TenderBreaksSurvival;
    private bool _calc6r6HasAnyFlutter;
    private bool _calc6r6CanStunAnyFlutter;

    private bool _c6r6VocabReady;
    private int _c6r6ConductorsBatonId;
    private int _c6r6ActOvergrowth, _c6r6ActUnderdocks, _c6r6ActHive, _c6r6ActGlory;

    private void EnsureCalc6r6Vocab()
    {
        if (_c6r6VocabReady) return;
        _c6r6ConductorsBatonId = CalcOptId("relic", "CONDUCTORS_BATON");
        _c6r6ActOvergrowth = CalcOptId("act", "OVERGROWTH");
        _c6r6ActUnderdocks = CalcOptId("act", "UNDERDOCKS");
        _c6r6ActHive = CalcOptId("act", "HIVE");
        _c6r6ActGlory = CalcOptId("act", "GLORY");
        _c6r6VocabReady = true;
    }

    private void ResetCalc6r6Scratch()
    {
        _calc6r6FoeCount = 0;
        _calc6r6HasCalcData = false;
        _calc6r6HasTender = false;
        _calc6r6TenderBlockDelta = 0;
        _calc6r6TenderBreaksSurvival = false;
        _calc6r6HasAnyFlutter = false;
        _calc6r6CanStunAnyFlutter = false;
    }

    private static int IndexOfEntry(string[] list, string entry)
    {
        for (int i = 0; i < list.Length; i++)
        {
            if (string.Equals(list[i], entry, StringComparison.Ordinal))
            {
                return i;
            }
        }
        return -1;
    }

    private void GetActPools(int actId, out string[] elites, out string[] weak, out string[] strong, out string[] events)
    {
        EnsureCalc6r6Vocab();
        if (actId == _c6r6ActOvergrowth)
        {
            elites = C6r6OvergrowthElites; weak = C6r6OvergrowthWeak; strong = C6r6OvergrowthStrong; events = C6r6OvergrowthEvents;
        }
        else if (actId == _c6r6ActUnderdocks)
        {
            elites = C6r6UnderdocksElites; weak = C6r6UnderdocksWeak; strong = C6r6UnderdocksStrong; events = C6r6UnderdocksEvents;
        }
        else if (actId == _c6r6ActHive)
        {
            elites = C6r6HiveElites; weak = C6r6HiveWeak; strong = C6r6HiveStrong; events = C6r6HiveEvents;
        }
        else if (actId == _c6r6ActGlory)
        {
            elites = C6r6GloryElites; weak = C6r6GloryWeak; strong = C6r6GloryStrong; events = C6r6GloryEvents;
        }
        else
        {
            elites = Array.Empty<string>(); weak = Array.Empty<string>(); strong = Array.Empty<string>(); events = Array.Empty<string>();
        }
    }

    /// <summary>
    /// Returns true iff an UNOPENED CardReward exists in the acting seat's active reward screen.
    /// Guarantees ZERO P7 / unopened-card-pack information leak through PublicCardRarityOffset.
    /// </summary>
    private bool HasUnopenedCardRewardForSeat(int seat)
    {
        if (_d == null)
        {
            return false;
        }
        DecisionKind kind = _d.Kind;
        if (kind is not (DecisionKind.Reward or DecisionKind.CardReward or DecisionKind.CardSelect or DecisionKind.Confirm or DecisionKind.Bundle))
        {
            return false;
        }
        RewardsSet? activeSet = null;
        if (_d.Context is RewardContext rc)
        {
            activeSet = rc.Set;
        }
        else if (_ctx.RunManager?.RewardsSetSynchronizer is { } rss)
        {
            List<RewardsSetSynchronizer.PlayerRewardState>? states = rss._rewardStates;
            if (states != null && seat >= 0 && seat < states.Count)
            {
                List<RewardsSetSynchronizer.RewardsSetState> st = states[seat].rewardsStack;
                if (st != null && st.Count > 0)
                {
                    activeSet = st[st.Count - 1].set;
                }
            }
        }
        if (activeSet == null)
        {
            return false;
        }
        CardReward? openCr = (kind == DecisionKind.CardReward && _d.Context is CardRewardContext crc) ? crc.Reward : null;
        List<Reward> rewards = activeSet.Rewards;
        for (int i = 0; i < rewards.Count; i++)
        {
            if (rewards[i] is CardReward cr && !cr.SuccessfullySelected)
            {
                if (openCr != null && ReferenceEquals(cr, openCr))
                {
                    continue;
                }
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Table 32 (CALC6R6_RUN): emitted on ALL screens iff ResetFlag.Calc6r6Truth is ON.
    /// Whitelisted in EncoderAudit ONLY for reading public PotionRewardOdds and non-unopened-reward CardRarityOdds.
    /// </summary>
    private void EncodeCalc6r6Run()
    {
        EnsureCalc6r6Vocab();
        Span<int> row = _w.AddCalc6r6RunRow();
        int seat = _d != null && _d.ActingSeat >= 0 ? _d.ActingSeat : 0;
        if (seat >= _nSeats)
        {
            seat = 0;
        }
        Player player = _run.Players[seat];

        // ---- I-12: Full Act GrabBag encounter history from public MapPointHistory[CurrentActIndex] ----
        int actId = _w.Global[Gl.ActId];
        GetActPools(actId, out string[] actElites, out string[] actWeak, out string[] actStrong, out string[] actEvents);

        int eliteAllMask = 0;
        int weakMask = 0;
        int strongMask = 0;
        Span<int> eliteHistoryBits = stackalloc int[32];
        int eliteHistoryCnt = 0;

        int actIdx = _run.CurrentActIndex;
        IReadOnlyList<IReadOnlyList<MapPointHistoryEntry>> history = _run.MapPointHistory;
        if (actIdx >= 0 && actIdx < history.Count)
        {
            IReadOnlyList<MapPointHistoryEntry> actHist = history[actIdx];
            for (int i = 0; i < actHist.Count; i++)
            {
                List<MapPointRoomHistoryEntry> rooms = actHist[i].Rooms;
                if (rooms == null || rooms.Count == 0) continue;
                MapPointRoomHistoryEntry first = rooms[0];
                string? entry = first.ModelId?.Entry;
                if (string.IsNullOrEmpty(entry)) continue;
                if (first.RoomType == RoomType.Elite)
                {
                    int idx = IndexOfEntry(actElites, entry);
                    if (idx >= 0)
                    {
                        eliteAllMask |= (1 << idx);
                        if (eliteHistoryCnt < eliteHistoryBits.Length)
                        {
                            eliteHistoryBits[eliteHistoryCnt++] = idx;
                        }
                    }
                }
                else if (first.RoomType == RoomType.Monster)
                {
                    int wIdx = IndexOfEntry(actWeak, entry);
                    if (wIdx >= 0)
                    {
                        weakMask |= (1 << wIdx);
                    }
                    else
                    {
                        int sIdx = IndexOfEntry(actStrong, entry);
                        if (sIdx >= 0)
                        {
                            strongMask |= (1 << sIdx);
                        }
                    }
                }
            }
        }

        // Current 3-elite GrabBag cycle: every block of 3 elites is a complete permutation without replacement
        int eliteBagMask = 0;
        int nextEliteDetId = 0;
        if (actElites.Length == 3)
        {
            int cycleStart = (eliteHistoryCnt / 3) * 3;
            for (int i = cycleStart; i < eliteHistoryCnt; i++)
            {
                eliteBagMask |= (1 << eliteHistoryBits[i]);
            }
            if (BitOperations.PopCount((uint)eliteBagMask) == 2)
            {
                int remBit = 7 ^ eliteBagMask;
                int remIdx = remBit == 1 ? 0 : (remBit == 2 ? 1 : (remBit == 4 ? 2 : -1));
                if (remIdx >= 0 && remIdx < actElites.Length)
                {
                    int vid = _v.Id("encounter", actElites[remIdx]);
                    if (vid > VocabSet.PadId)
                    {
                        nextEliteDetId = vid;
                    }
                }
            }
        }

        int weakRem = Math.Max(0, actWeak.Length - BitOperations.PopCount((uint)weakMask));
        int strongRem = Math.Max(0, actStrong.Length - BitOperations.PopCount((uint)strongMask));

        // ---- I-13a: PotionRewardOdds (100% deterministic function of public combat/reward history) ----
        float potOddsRaw = player.PlayerOdds.PotionReward.CurrentValue;
        int potOddsScaled = Math.Clamp((int)MathF.Round(potOddsRaw * 10000f, MidpointRounding.AwayFromZero), -30000, 30000);

        // ---- I-13b: PublicCardRarityOffset (STRICTLY 0-LEAK on unopened CardReward!) ----
        bool cardRarityMasked = HasUnopenedCardRewardForSeat(seat);
        int cardRarityScaled;
        if (cardRarityMasked)
        {
            cardRarityScaled = Calc6r6CardRarityMaskedSentinel;
        }
        else
        {
            float crRaw = player.PlayerOdds.CardRarity.CurrentValue;
            cardRarityScaled = Math.Clamp((int)MathF.Round(crRaw * 10000f, MidpointRounding.AwayFromZero), -30000, 30000);
        }

        // ---- I-13c: Lossless VisitedEventIds summary ----
        int actEvMask = 0;
        int sharedEvLo = 0;
        int sharedEvHi = 0;
        foreach (ModelId evId in _run.VisitedEventIds)
        {
            string entry = evId.Entry;
            if (string.IsNullOrEmpty(entry)) continue;
            int aIdx = IndexOfEntry(actEvents, entry);
            if (aIdx >= 0 && aIdx < 15)
            {
                actEvMask |= (1 << aIdx);
            }
            int shIdx = IndexOfEntry(C6r6SharedEvents, entry);
            if (shIdx >= 0)
            {
                if (shIdx < 15) sharedEvLo |= (1 << shIdx);
                else if (shIdx < 30) sharedEvHi |= (1 << (shIdx - 15));
            }
        }
        int actEvVisCnt = BitOperations.PopCount((uint)actEvMask);
        int actEvRemCnt = Math.Max(0, actEvents.Length - actEvVisCnt);
        int sharedEvVisCnt = BitOperations.PopCount((uint)sharedEvLo) + BitOperations.PopCount((uint)sharedEvHi);
        int sharedEvRemCnt = Math.Max(0, C6r6SharedEvents.Length - sharedEvVisCnt);

        // ---- Flags + Bonus ConductorsBaton x TriggerArmed x (popcount(melody_bits) == 2) ----
        int flags = 0;
        if (nextEliteDetId > 0) flags |= Calc6r6RunFlag.NextEliteDeterministic;
        if (cardRarityMasked) flags |= Calc6r6RunFlag.CardRarityMasked;
        if (player.GetRelic<WhiteBeastStatue>() != null) flags |= Calc6r6RunFlag.HasWhiteBeastStatue;
        if (player.GetRelic<Sozu>() != null) flags |= Calc6r6RunFlag.HasSozu;
        if (_run.AscensionLevel >= 7) flags |= Calc6r6RunFlag.ScarcityActive;

        bool hasTender = _inCombat && (_calc6r6HasCalcData ? _calc6r6HasTender : FindPowerFast<TenderPower>(player.Creature) != null);
        bool hasAnyFlutter = false;
        bool canStunAnyFlutter = false;
        if (_inCombat)
        {
            if (_calc6r6HasCalcData)
            {
                hasAnyFlutter = _calc6r6HasAnyFlutter;
                canStunAnyFlutter = _calc6r6CanStunAnyFlutter;
            }
            else if (_cs != null)
            {
                List<Creature> enemies = _cs._enemies;
                for (int i = 0; i < enemies.Count; i++)
                {
                    if (enemies[i].IsAlive && FindPowerFast<FlutterPower>(enemies[i]) is { Amount: > 0 })
                    {
                        hasAnyFlutter = true;
                        break;
                    }
                }
            }
        }
        if (hasTender) flags |= Calc6r6RunFlag.HasTenderPower;
        if (_calc6r6TenderBlockDelta > 0) flags |= Calc6r6RunFlag.TenderReducesBlock;
        if (_calc6r6TenderBreaksSurvival) flags |= Calc6r6RunFlag.TenderBreaksSurvival;
        if (hasAnyFlutter) flags |= Calc6r6RunFlag.HasAnyFlutterFoe;
        if (canStunAnyFlutter) flags |= Calc6r6RunFlag.CanStunAnyFlutterFoe;

        if (_inCombat && _c6r6ConductorsBatonId > 0 && seat < _w.Count(T.Seats))
        {
            int melodyBits = _w.Get(T.Seats, seat, SeatC.MelodyBits) & 7;
            if (BitOperations.PopCount((uint)melodyBits) == 2)
            {
                int nRel = _w.Count(T.Relics);
                for (int ri = 0; ri < nRel; ri++)
                {
                    if (_w.Get(T.Relics, ri, RelicC.Seat) == seat
                        && _w.Get(T.Relics, ri, RelicC.Zone) == ItemZone.Owned
                        && _w.Get(T.Relics, ri, RelicC.RelicId) == _c6r6ConductorsBatonId
                        && (_w.Get(T.Relics, ri, RelicC.Flags) & RelicFlag.TriggerArmed) != 0)
                    {
                        flags |= Calc6r6RunFlag.ConductorsBatonReady2;
                        break;
                    }
                }
            }
        }

        row[Calc6r6RunC.ActEliteAllMask] = eliteAllMask;
        row[Calc6r6RunC.ActEliteBagMask] = eliteBagMask;
        row[Calc6r6RunC.NextEliteDetId] = nextEliteDetId;
        row[Calc6r6RunC.ActWeakVisitedMask] = weakMask;
        row[Calc6r6RunC.ActStrongVisitedMask] = strongMask;
        row[Calc6r6RunC.ActWeakRemCount] = weakRem;
        row[Calc6r6RunC.ActStrongRemCount] = strongRem;
        row[Calc6r6RunC.PotionRewardOdds] = potOddsScaled;
        row[Calc6r6RunC.PublicCardRarityOffset] = cardRarityScaled;
        row[Calc6r6RunC.ActEventsVisitedMask] = actEvMask;
        row[Calc6r6RunC.SharedEventsMaskLo] = sharedEvLo;
        row[Calc6r6RunC.SharedEventsMaskHi] = sharedEvHi;
        row[Calc6r6RunC.ActEventsVisitedCnt] = actEvVisCnt;
        row[Calc6r6RunC.ActEventsRemCnt] = actEvRemCnt;
        row[Calc6r6RunC.SharedEventsVisitedCnt] = sharedEvVisCnt;
        row[Calc6r6RunC.SharedEventsRemCnt] = sharedEvRemCnt;
        row[Calc6r6RunC.TenderBlockDelta] = Math.Clamp(_calc6r6TenderBlockDelta, 0, 32767);
        row[Calc6r6RunC.Flags] = flags;
    }

    private void EncodeCalc6r6Tables()
    {
        EncodeCalc6r6Run();
        if (!_inCombat || _cs == null)
        {
            return;
        }
        if (_calc6r6HasCalcData)
        {
            for (int i = 0; i < _calc6r6FoeCount; i++)
            {
                ref readonly Calc6r6FoeData d = ref _calc6r6Foes[i];
                Span<int> row = _w.AddFoeCalc6r6Row();
                row[FoeCalc6r6C.OwnerRow] = d.OwnerRow;
                row[FoeCalc6r6C.FlutterAmt] = d.FlutterAmt;
                row[FoeCalc6r6C.FlutterHitsReachable] = d.FlutterHitsReachable;
                row[FoeCalc6r6C.FlutterHitsDeficit] = d.FlutterHitsDeficit;
                row[FoeCalc6r6C.FlutterPostStunDmg] = d.FlutterPostStunDmg;
                row[FoeCalc6r6C.FlutterCancelIncoming] = d.FlutterCancelIncoming;
                row[FoeCalc6r6C.TenderDmgDelta] = d.TenderDmgDelta;
                row[FoeCalc6r6C.Flags] = d.Flags;
            }
            return;
        }
        // Static fallback when Calc6r6Truth is ON without ResetFlag.Calc
        int seat = _d != null && _d.ActingSeat >= 0 ? _d.ActingSeat : 0;
        if (seat >= _nSeats) seat = 0;
        bool hasTender = FindPowerFast<TenderPower>(_run.Players[seat].Creature) != null;
        int nCr = _w.Count(T.Creatures);
        int allyCount = _cs._allies.Count;
        List<Creature> enemies = _cs._enemies;
        for (int e = 0; e < nCr; e++)
        {
            if (_w.Get(T.Creatures, e, CreatureC.Kind) != CreatureKind.Enemy) continue;
            int eIdx = e - allyCount;
            if (eIdx < 0 || eIdx >= enemies.Count) continue;
            Creature enemy = enemies[eIdx];
            if (!enemy.IsAlive) continue;
            int flutterAmt = FindPowerFast<FlutterPower>(enemy) is { Amount: > 0 } fl ? fl.Amount : 0;
            int flags = (flutterAmt > 0 ? FoeCalc6r6Flag.HasFlutter : 0) | (hasTender ? FoeCalc6r6Flag.HasTender : 0);
            Span<int> row = _w.AddFoeCalc6r6Row();
            row[FoeCalc6r6C.OwnerRow] = e;
            row[FoeCalc6r6C.FlutterAmt] = flutterAmt;
            row[FoeCalc6r6C.FlutterHitsReachable] = 0;
            row[FoeCalc6r6C.FlutterHitsDeficit] = flutterAmt;
            row[FoeCalc6r6C.FlutterPostStunDmg] = 0;
            row[FoeCalc6r6C.FlutterCancelIncoming] = 0;
            row[FoeCalc6r6C.TenderDmgDelta] = 0;
            row[FoeCalc6r6C.Flags] = flags;
        }
    }

    // =====================================================================================================
    //  I-22 Solver A: TENDER_POWER Multi-Card -1 Str / -1 Dex Decay (Block & Foe Damage)
    // =====================================================================================================

    private static int TenderStrLossAfterPlays(int priorPlays, int artifact0)
    {
        // Each prior play applies (-1 Strength, -1 Dexterity) in that exact order.
        // Artifact absorbs debuffs 1-for-1 (Str then Dex on each play).
        int art = Math.Max(0, artifact0);
        int strLoss = 0;
        for (int p = 0; p < priorPlays; p++)
        {
            if (art > 0) art--; else strLoss++;
            if (art > 0) art--;
        }
        return strLoss;
    }

    private static int TenderDexLossAfterPlays(int priorPlays, int artifact0)
    {
        int art = Math.Max(0, artifact0);
        int dexLoss = 0;
        for (int p = 0; p < priorPlays; p++)
        {
            if (art > 0) art--;
            if (art > 0) art--; else dexLoss++;
        }
        return dexLoss;
    }

    private bool TryGetCardBlockSource(in CalcCard c, out decimal rawBase, out ValueProp props, out decimal adroitBase, out ValueProp adroitProps)
    {
        rawBase = 0m;
        props = (ValueProp)0;
        adroitBase = 0m;
        adroitProps = (ValueProp)0;
        CardModel? card = c.Model;
        if (card == null) return false;
        bool hasAny = false;
        if (card.DynamicVars.TryGetValue("CalculatedBlock", out DynamicVar? cbv) && cbv is CalculatedBlockVar cb)
        {
            rawBase = cb.Calculate(null);
            props = cb.Props;
            hasAny = true;
        }
        else if (card.DynamicVars.TryGetValue("Block", out DynamicVar? bv0) && bv0 is BlockVar bv)
        {
            rawBase = bv.BaseValue;
            props = bv.Props;
            hasAny = true;
        }
        if (card.Enchantment is Adroit adroit)
        {
            BlockVar abv = adroit.DynamicVars.Block;
            decimal ab = abv.BaseValue > 0m ? abv.BaseValue : adroit.Amount;
            if (ab > 0m)
            {
                adroitBase = ab;
                adroitProps = abv.Props;
                hasAny = true;
            }
        }
        return hasAny;
    }

    private static bool CheckSubsetResources(
        int mask,
        int kItems,
        ReadOnlySpan<int> cCost,
        ReadOnlySpan<int> cStar,
        ReadOnlySpan<int> cFreeMask,
        ReadOnlySpan<bool> cArrow,
        ReadOnlySpan<bool> cSkill,
        ReadOnlySpan<bool> cAttack,
        ReadOnlySpan<bool> cBound,
        int energy,
        int stars,
        int arrows,
        in CalcLimits limits,
        out int remE,
        out int remS,
        out int remArr,
        out CalcLimits remLim)
    {
        remE = energy;
        remS = stars;
        remArr = arrows;
        remLim = limits;
        int nCards = 0, nAtk = 0, nSkl = 0, nArr = 0, nBnd = 0;
        int needE = 0, needS = 0;
        int fBoth = limits.FreeAnyBoth;
        int fEng = limits.FreeAnyEng;
        int fAtk = limits.FreeAtk;
        int fSkl = limits.FreeSkl;
        int fEth = limits.FreeEth;

        // First count limits & greedy best waiver for FreeAnyBoth
        int maxBothSave = 0, maxBothE = 0, maxBothS = 0;
        for (int i = 0; i < kItems; i++)
        {
            if ((mask & (1 << i)) == 0) continue;
            nCards++;
            if (cAttack[i]) nAtk++;
            if (cSkill[i]) nSkl++;
            if (cArrow[i]) nArr++;
            if (cBound[i]) nBnd++;
            needE += cCost[i];
            needS += cStar[i];
            if (fBoth > 0 && (cFreeMask[i] & FreeBitAnyBoth) != 0)
            {
                int sav = cCost[i] + cStar[i];
                if (sav > maxBothSave)
                {
                    maxBothSave = sav;
                    maxBothE = cCost[i];
                    maxBothS = cStar[i];
                }
            }
        }
        if (nCards > limits.MaxCards || nSkl > limits.MaxSkills || nArr > arrows || nBnd > limits.MaxBound)
        {
            return false;
        }
        if (fBoth > 0 && maxBothSave > 0)
        {
            fBoth--;
            needE = Math.Max(0, needE - maxBothE);
            needS = Math.Max(0, needS - maxBothS);
        }
        if (needE > energy && (fEng > 0 || fAtk > 0 || fSkl > 0 || fEth > 0))
        {
            // Apply single-card energy waivers greedily to largest-cost eligible items in mask
            Span<bool> waived = stackalloc bool[Calc6r6MaxItems];
            for (int pass = 0; pass < kItems && needE > energy; pass++)
            {
                int bestI = -1, bestCost = 0, bestKind = -1;
                for (int i = 0; i < kItems; i++)
                {
                    if ((mask & (1 << i)) == 0 || waived[i] || cCost[i] <= 0) continue;
                    int fm = cFreeMask[i];
                    int kind = -1;
                    if (cSkill[i] && fSkl > 0 && (fm & FreeBitSkill) != 0) kind = 0;
                    else if (cAttack[i] && fAtk > 0 && (fm & FreeBitAttack) != 0) kind = 1;
                    else if (fEth > 0 && (fm & FreeBitEthereal) != 0) kind = 2;
                    else if (fEng > 0 && (fm & FreeBitAnyEng) != 0) kind = 3;
                    if (kind >= 0 && cCost[i] > bestCost)
                    {
                        bestCost = cCost[i];
                        bestI = i;
                        bestKind = kind;
                    }
                }
                if (bestI < 0) break;
                waived[bestI] = true;
                needE = Math.Max(0, needE - bestCost);
                if (bestKind == 0) fSkl--;
                else if (bestKind == 1) fAtk--;
                else if (bestKind == 2) fEth--;
                else fEng--;
            }
        }
        if (needE > energy || needS > stars)
        {
            return false;
        }
        remE = energy - needE;
        remS = stars - needS;
        remArr = arrows - nArr;
        if (remLim.MaxCards < int.MaxValue) remLim.MaxCards -= nCards;
        if (remLim.MaxSkills < int.MaxValue) remLim.MaxSkills -= nSkl;
        if (remLim.MaxBound < int.MaxValue) remLim.MaxBound -= nBnd;
        remLim.FreeAnyBoth = fBoth;
        remLim.FreeAnyEng = fEng;
        remLim.FreeAtk = fAtk;
        remLim.FreeSkl = fSkl;
        remLim.FreeEth = fEth;
        return true;
    }

    private void SolveCalc6r6TenderBlock(
        Player player,
        int nCand,
        int energy,
        int stars,
        int arrows,
        in CalcLimits limits,
        in CalcOnceBlockInfo onceBlk,
        bool useStretchBonus,
        int hp,
        int block,
        int endBlock,
        int wuppyHp,
        int ostyHp,
        bool intangible,
        bool tungstenRod,
        int beatingRemCap,
        int buffers,
        int thorns,
        int reflect,
        int effFlameBarrier,
        int effPlayerDoom,
        int nHits,
        int nFoe,
        ReadOnlySpan<int> foeHp,
        ReadOnlySpan<int> foeBlock,
        ReadOnlySpan<bool> foeCanDie,
        ReadOnlySpan<int> foeExplosive,
        int artifact0,
        ref int blockReachable,
        ref int lossMin)
    {
        if (nCand <= 0 || limits.MaxCards <= 0 || _cs == null) return;
        int stretchSkipBase = useStretchBonus ? HookCache.OnceBlkSkipStretch : 0;
        int skipNoOnce = onceBlk.SkipMask | stretchSkipBase;

        // Gather up to Calc6r6MaxItems playable block cards (sorted by descending Block, then Pos)
        Span<int> selIdx = stackalloc int[Calc6r6MaxItems];
        int k = 0;
        for (int ci = 0; ci < nCand; ci++)
        {
            ref CalcCard c = ref _calcCards[ci];
            if (c.Block <= 0 || c.IsX || c.IsStarX || c.IsSecondWind) continue;
            if (k < Calc6r6MaxItems)
            {
                selIdx[k++] = ci;
            }
            else
            {
                int worst = 0;
                for (int j = 1; j < Calc6r6MaxItems; j++)
                {
                    if (_calcCards[selIdx[j]].Block < _calcCards[selIdx[worst]].Block) worst = j;
                }
                if (c.Block > _calcCards[selIdx[worst]].Block) selIdx[worst] = ci;
            }
        }
        if (k <= 1) return; // 0 or 1 block card: play index 0 suffers 0 Tender decay!

        // Sort selected candidates deterministically by (-Block, Pos)
        for (int i = 1; i < k; i++)
        {
            int cur = selIdx[i];
            int j = i - 1;
            while (j >= 0 && (_calcCards[selIdx[j]].Block < _calcCards[cur].Block
                || (_calcCards[selIdx[j]].Block == _calcCards[cur].Block && _calcCards[selIdx[j]].Pos > _calcCards[cur].Pos)))
            {
                selIdx[j + 1] = selIdx[j];
                j--;
            }
            selIdx[j + 1] = cur;
        }

        // Precompute exact block at dexLoss = 0..k-1 for each selected card via ModifyBlockSkipping
        Span<int> blkAtLoss = stackalloc int[k * k]; // [item * k + dexLoss]
        Span<int> cCost = stackalloc int[k];
        Span<int> cStar = stackalloc int[k];
        Span<int> cFreeMask = stackalloc int[k];
        Span<bool> cArrow = stackalloc bool[k];
        Span<bool> cSkill = stackalloc bool[k];
        Span<bool> cAttack = stackalloc bool[k];
        Span<bool> cBound = stackalloc bool[k];
        Span<int> cSlot0Extra = stackalloc int[k];
        Span<int> cDecayRate = stackalloc int[k];

        for (int i = 0; i < k; i++)
        {
            ref CalcCard c = ref _calcCards[selIdx[i]];
            cCost[i] = c.Cost;
            cStar[i] = c.Star;
            cFreeMask[i] = c.FreeMask;
            cArrow[i] = c.UsesArrow;
            cSkill[i] = c.IsSkill;
            cAttack[i] = c.IsAttack;
            cBound[i] = c.IsBound;
            cSlot0Extra[i] = (useStretchBonus ? c.StretchBonus : 0) + (onceBlk.Active ? c.OnceBlkSlot0Bonus : 0);

            bool hasSrc = TryGetCardBlockSource(in c, out decimal rawBase, out ValueProp props, out decimal adrBase, out ValueProp adrProps);
            bool ownPowered = hasSrc && rawBase > 0m && props.IsPoweredCardOrMonsterMoveBlock();
            bool adrPowered = hasSrc && adrBase > 0m && adrProps.IsPoweredCardOrMonsterMoveBlock();
            int base0 = c.Block;
            blkAtLoss[i * k + 0] = base0;
            for (int d = 1; d < k; d++)
            {
                if (!ownPowered && !adrPowered)
                {
                    blkAtLoss[i * k + d] = base0;
                }
                else
                {
                    int bOwn = 0;
                    if (rawBase > 0m)
                    {
                        decimal adj = ownPowered ? rawBase - d : rawBase;
                        bOwn = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, adj, props, c.Model, skipNoOnce));
                    }
                    int bAdr = 0;
                    if (adrBase > 0m)
                    {
                        decimal adj = adrPowered ? adrBase - d : adrBase;
                        bAdr = (int)Math.Max(0m, _hooks.ModifyBlockSkipping(_cs, player.Creature, adj, adrProps, c.Model, skipNoOnce));
                    }
                    blkAtLoss[i * k + d] = (bOwn + bAdr) * c.ReplayMult;
                }
            }
            cDecayRate[i] = Math.Max(0, blkAtLoss[i * k + 0] - blkAtLoss[i * k + 1]);
        }

        int bestNoTender = 0;
        int bestWithTender = 0;
        Span<int> order = stackalloc int[k];
        int totalMasks = 1 << k;
        for (int mask = 1; mask < totalMasks; mask++)
        {
            if (!CheckSubsetResources(mask, k, cCost, cStar, cFreeMask, cArrow, cSkill, cAttack, cBound,
                    energy, stars, arrows, in limits, out _, out _, out _, out _))
            {
                continue;
            }
            int mCnt = 0;
            int sumNoT = 0;
            int bestExtra = 0;
            for (int i = 0; i < k; i++)
            {
                if ((mask & (1 << i)) == 0) continue;
                order[mCnt++] = i;
                sumNoT += blkAtLoss[i * k + 0];
                if (cSlot0Extra[i] > bestExtra) bestExtra = cSlot0Extra[i];
            }
            sumNoT += bestExtra;
            if (sumNoT > bestNoTender) bestNoTender = sumNoT;

            // Optimal ordering under Tender: descending decay rate, then descending block at loss=0
            for (int a = 1; a < mCnt; a++)
            {
                int cur = order[a];
                int b = a - 1;
                while (b >= 0 && (cDecayRate[order[b]] < cDecayRate[cur]
                    || (cDecayRate[order[b]] == cDecayRate[cur] && blkAtLoss[order[b] * k] < blkAtLoss[cur * k])))
                {
                    order[b + 1] = order[b];
                    b--;
                }
                order[b + 1] = cur;
            }
            int sumWithT = 0;
            for (int playIdx = 0; playIdx < mCnt; playIdx++)
            {
                int item = order[playIdx];
                int dLoss = Math.Min(k - 1, TenderDexLossAfterPlays(playIdx, artifact0));
                sumWithT += blkAtLoss[item * k + dLoss];
            }
            sumWithT += bestExtra;
            if (sumWithT > bestWithTender) bestWithTender = sumWithT;
        }

        int delta = Math.Max(0, bestNoTender - bestWithTender);
        _calc6r6TenderBlockDelta = delta;
        if (delta > 0)
        {
            int lossBefore = lossMin;
            blockReachable = Math.Max(0, blockReachable - delta);
            int aTender = Math.Max(block + endBlock, block + endBlock + blockReachable);
            int lossTender = CalcSimLoss(nHits, aTender, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers,
                thorns, reflect, nFoe, foeHp, foeBlock, foeCanDie, foeExplosive, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom);
            if (lossTender > lossMin)
            {
                lossMin = lossTender;
            }
            if (lossBefore < hp && lossMin >= hp)
            {
                _calc6r6TenderBreaksSurvival = true;
            }
        }
    }

    // =====================================================================================================
    //  I-22 Solver B: Per-Foe TENDER_POWER (-1 Str) + FLUTTER_POWER (Stun & Post-Stun 100% Dmg)
    // =====================================================================================================

    private void SolveCalc6r6Foe(
        Player player,
        Creature enemy,
        int foeRow,
        int fIdx,
        bool hittable,
        bool playerSide,
        bool capped,
        int nCand,
        int nFoe,
        int nHittable,
        int energy,
        int stars,
        int arrows,
        in CalcLimits limits,
        in CalcOnceDmgInfo onceDmg,
        int pbLiveAmt,
        int eotPassF,
        int ehp,
        int eBlock,
        int hardenedShellRemF,
        int incomingFromF,
        bool isInvulnerable,
        bool hasTender,
        int artifact0,
        int hp,
        int block,
        int endBlock,
        int wuppyHp,
        int ostyHp,
        bool intangible,
        bool tungstenRod,
        int beatingRemCap,
        int buffers,
        int thorns,
        int reflect,
        int effFlameBarrier,
        int effPlayerDoom,
        int nHits,
        ReadOnlySpan<int> foeHp,
        ReadOnlySpan<int> foeBlock,
        ReadOnlySpan<bool> foeCanDie,
        ReadOnlySpan<int> foeExplosive,
        int curLossMin,
        ref int dmg,
        ref int bestFlutterLossMin,
        out Calc6r6FoeData foeData)
    {
        int flutterAmt = (!isInvulnerable && FindPowerFast<FlutterPower>(enemy) is { Amount: > 0 } fl) ? fl.Amount : 0;
        bool hasFlutter = flutterAmt > 0;
        if (hasFlutter) _calc6r6HasAnyFlutter = true;

        int baseFlags = (hasFlutter ? FoeCalc6r6Flag.HasFlutter : 0) | (hasTender ? FoeCalc6r6Flag.HasTender : 0);
        foeData = new Calc6r6FoeData
        {
            OwnerRow = foeRow,
            FlutterAmt = flutterAmt,
            FlutterHitsReachable = 0,
            FlutterHitsDeficit = flutterAmt,
            FlutterPostStunDmg = 0,
            FlutterCancelIncoming = 0,
            TenderDmgDelta = 0,
            Flags = baseFlags,
        };

        if ((!hasTender && !hasFlutter) || !playerSide || !hittable || nCand <= 0 || limits.MaxCards <= 0 || _cs == null)
        {
            return;
        }

        int skipG = onceDmg.SkipMask & (HookCache.OnceDmgSkipVigor | HookCache.OnceDmgSkipLethality | HookCache.OnceDmgSkipPenNib | HookCache.OnceDmgSkipGigantification);
        int skipA = onceDmg.SkipMask & (HookCache.OnceDmgSkipAim | HookCache.OnceDmgSkipQuietus);
        int skipS = pbLiveAmt > 0 ? HookCache.OnceDmgSkipPhantomBlades : 0;
        int skipAll = skipG | skipA | skipS;
        int skipNoFlutter = skipAll | HookCache.OnceDmgSkipFlutter;

        // Collect up to Calc6r6MaxItems playable attack / Shiv-generator cards that can hit this foe
        Span<int> selIdx = stackalloc int[Calc6r6MaxItems];
        Span<int> selScore = stackalloc int[Calc6r6MaxItems];
        Span<bool> selIsShivGen = stackalloc bool[Calc6r6MaxItems];
        int k = 0;

        for (int ci = 0; ci < nCand; ci++)
        {
            ref CalcCard c = ref _calcCards[ci];
            if (c.Model == null || c.IsX || c.IsStarX) continue;
            bool isShivGen = c.GenShivs > 0 && c.ShivKind is CalcShivKind.GenBase or CalcShivKind.GenUpg or CalcShivKind.GenInky;
            bool targetsF = c.Tt == TargetType.AnyEnemy || c.Tt == TargetType.AllEnemies
                || (c.Tt == TargetType.RandomEnemy && nHittable == 1);
            int score = 0;
            if (isShivGen)
            {
                score = c.GenShivs * 6;
            }
            else if (targetsF && TryGetCardDamageSource(in c, player, enemy, out decimal rb0, out ValueProp pr0, out Creature? dlr0, out _, out _))
            {
                int d0 = CalcCardDmgWithSkip(player, enemy, c.Model, rb0, pr0, dlr0, skipAll);
                int hits0 = Math.Max(1, c.Hits) * c.ReplayMult;
                score = Math.Max(1, d0 * hits0);
            }
            else
            {
                continue;
            }

            if (k < Calc6r6MaxItems)
            {
                selIdx[k] = ci;
                selScore[k] = score;
                selIsShivGen[k] = isShivGen;
                k++;
            }
            else
            {
                int worst = 0;
                for (int j = 1; j < Calc6r6MaxItems; j++)
                {
                    if (selScore[j] < selScore[worst]) worst = j;
                }
                if (score > selScore[worst])
                {
                    selIdx[worst] = ci;
                    selScore[worst] = score;
                    selIsShivGen[worst] = isShivGen;
                }
            }
        }
        if (k == 0) return;

        // Deterministic sort by (-score, Pos)
        for (int i = 1; i < k; i++)
        {
            int curI = selIdx[i], curS = selScore[i];
            bool curG = selIsShivGen[i];
            int j = i - 1;
            while (j >= 0 && (selScore[j] < curS || (selScore[j] == curS && _calcCards[selIdx[j]].Pos > _calcCards[curI].Pos)))
            {
                selIdx[j + 1] = selIdx[j];
                selScore[j + 1] = selScore[j];
                selIsShivGen[j + 1] = selIsShivGen[j];
                j--;
            }
            selIdx[j + 1] = curI;
            selScore[j + 1] = curS;
            selIsShivGen[j + 1] = curG;
        }

        const int MaxStrSteps = 16;
        Span<int> cCost = stackalloc int[k];
        Span<int> cStar = stackalloc int[k];
        Span<int> cFreeMask = stackalloc int[k];
        Span<bool> cArrow = stackalloc bool[k];
        Span<bool> cSkill = stackalloc bool[k];
        Span<bool> cAttack = stackalloc bool[k];
        Span<bool> cBound = stackalloc bool[k];
        Span<int> cHits = stackalloc int[k];
        Span<bool> cPowered = stackalloc bool[k];
        Span<int> cShivGenCnt = stackalloc int[k];
        Span<int> cOnceBonusPre = stackalloc int[k];
        Span<int> cOnceBonusPost = stackalloc int[k];
        Span<int> preAtLoss = stackalloc int[k * MaxStrSteps];
        Span<int> postAtLoss = stackalloc int[k * MaxStrSteps];

        for (int i = 0; i < k; i++)
        {
            ref CalcCard c = ref _calcCards[selIdx[i]];
            cCost[i] = c.Cost;
            cStar[i] = c.Star;
            cFreeMask[i] = c.FreeMask;
            cArrow[i] = c.UsesArrow;
            cSkill[i] = c.IsSkill;
            cAttack[i] = c.IsAttack;
            cBound[i] = c.IsBound;
            cOnceBonusPre[i] = 0;
            cOnceBonusPost[i] = 0;

            if (selIsShivGen[i])
            {
                cShivGenCnt[i] = c.GenShivs;
                cHits[i] = 1; // per Shiv
                cPowered[i] = true;
                EnsureCalcShivs();
                Shiv proto = c.ShivKind == CalcShivKind.GenUpg ? _calcShivUpg! : (c.ShivKind == CalcShivKind.GenInky ? _calcShivInky! : _calcShivBase!);
                proto._owner = player;
                decimal sb = proto.DynamicVars.Damage.BaseValue;
                int pre0 = CalcCardDmgWithSkip(player, enemy, proto, sb, ValueProp.Move, player.Creature, skipAll);
                int post0 = hasFlutter ? CalcCardDmgWithSkip(player, enemy, proto, sb, ValueProp.Move, player.Creature, skipNoFlutter) : pre0;
                int maxSteps = hasTender ? MaxStrSteps : 1;
                for (int s = 0; s < maxSteps; s++)
                {
                    preAtLoss[i * MaxStrSteps + s] = s == 0 ? pre0 : CalcCardDmgWithSkip(player, enemy, proto, sb - s, ValueProp.Move, player.Creature, skipAll);
                    postAtLoss[i * MaxStrSteps + s] = !hasFlutter ? preAtLoss[i * MaxStrSteps + s]
                        : (s == 0 ? post0 : CalcCardDmgWithSkip(player, enemy, proto, sb - s, ValueProp.Move, player.Creature, skipNoFlutter));
                }
                if (onceDmg.GeneralLive)
                {
                    int wG = CalcCardDmgWithSkip(player, enemy, proto, sb, ValueProp.Move, player.Creature, skipA | skipS);
                    cOnceBonusPre[i] = Math.Max(0, wG - pre0);
                    int wGP = hasFlutter ? CalcCardDmgWithSkip(player, enemy, proto, sb, ValueProp.Move, player.Creature, skipA | skipS | HookCache.OnceDmgSkipFlutter) : wG;
                    cOnceBonusPost[i] = Math.Max(0, wGP - post0);
                }
            }
            else
            {
                cShivGenCnt[i] = 0;
                cHits[i] = Math.Max(1, c.Hits) * c.ReplayMult;
                TryGetCardDamageSource(in c, player, enemy, out decimal rb, out ValueProp pr, out Creature? dlr, out bool isArr, out bool isOsty);
                bool pow = !isOsty && IsPoweredMoveProps(pr);
                cPowered[i] = pow;
                int pre0 = CalcCardDmgWithSkip(player, enemy, c.Model!, rb, pr, dlr, skipAll);
                int post0 = (hasFlutter && pow) ? CalcCardDmgWithSkip(player, enemy, c.Model!, rb, pr, dlr, skipNoFlutter) : pre0;
                int maxSteps = (hasTender && pow) ? MaxStrSteps : 1;
                for (int s = 0; s < MaxStrSteps; s++)
                {
                    if (s == 0 || !hasTender || !pow)
                    {
                        preAtLoss[i * MaxStrSteps + s] = pre0;
                        postAtLoss[i * MaxStrSteps + s] = post0;
                    }
                    else
                    {
                        preAtLoss[i * MaxStrSteps + s] = CalcCardDmgWithSkip(player, enemy, c.Model!, rb - s, pr, dlr, skipAll);
                        postAtLoss[i * MaxStrSteps + s] = hasFlutter ? CalcCardDmgWithSkip(player, enemy, c.Model!, rb - s, pr, dlr, skipNoFlutter) : preAtLoss[i * MaxStrSteps + s];
                    }
                }
                if (onceDmg.GeneralLive || (isArr && onceDmg.ArrowLive) || (c.ShivKind == CalcShivKind.HandShiv && pbLiveAmt > 0))
                {
                    int withO = CalcCardDmgWithSkip(player, enemy, c.Model!, rb, pr, dlr, 0);
                    cOnceBonusPre[i] = Math.Max(0, (withO - pre0) * Math.Max(1, c.Hits));
                    int withOP = (hasFlutter && pow) ? CalcCardDmgWithSkip(player, enemy, c.Model!, rb, pr, dlr, HookCache.OnceDmgSkipFlutter) : withO;
                    cOnceBonusPost[i] = Math.Max(0, (withOP - post0) * Math.Max(1, c.Hits));
                }
            }
        }

        int bestTenderNo = 0;
        int bestTenderWith = 0;
        int bestFlutterHits = 0;
        int bestFlutterDmg = 0;
        int bestStunLoss = curLossMin;
        bool anyStunMask = false;

        Span<int> ord = stackalloc int[k];
        Span<int> hitOverride = stackalloc int[hasFlutter && incomingFromF > 0 ? nHits : 0];
        if (!hitOverride.IsEmpty)
        {
            for (int h = 0; h < nHits; h++)
            {
                hitOverride[h] = _hitSourceFoe[h] == fIdx ? 0 : _hitDmg[h];
            }
        }

        int totalMasks = 1 << k;
        for (int mask = 1; mask < totalMasks; mask++)
        {
            if (!CheckSubsetResources(mask, k, cCost, cStar, cFreeMask, cArrow, cSkill, cAttack, cBound,
                    energy, stars, arrows, in limits, out int remE, out int remS, out int remArr, out CalcLimits remLim))
            {
                continue;
            }
            int mCnt = 0;
            int maskCardPlays = 0;
            for (int i = 0; i < k; i++)
            {
                if ((mask & (1 << i)) == 0) continue;
                ord[mCnt++] = i;
                maskCardPlays += cShivGenCnt[i] > 0 ? (1 + cShivGenCnt[i]) : 1;
            }
            // Note: generated Shivs also count as cards played under MaxCards (e.g. VelvetChoker/Normality)
            if (maskCardPlays > limits.MaxCards)
            {
                // Clamp Shiv plays to remaining card play budget
            }

            // ---- TENDER_POWER delta evaluation (no-Tender vs with-Tender on identical subset) ----
            if (hasTender)
            {
                int sumNo = 0;
                int bestOnce = 0;
                int remPlaysCap = limits.MaxCards;
                for (int a = 0; a < mCnt; a++)
                {
                    int it = ord[a];
                    if (cShivGenCnt[it] > 0)
                    {
                        int shivsPlayable = Math.Min(cShivGenCnt[it], Math.Max(0, remPlaysCap - 1));
                        remPlaysCap = Math.Max(0, remPlaysCap - 1 - shivsPlayable);
                        sumNo += preAtLoss[it * MaxStrSteps] * shivsPlayable;
                        if (shivsPlayable > 0 && cOnceBonusPre[it] > bestOnce) bestOnce = cOnceBonusPre[it];
                    }
                    else
                    {
                        if (remPlaysCap <= 0) continue;
                        remPlaysCap--;
                        sumNo += preAtLoss[it * MaxStrSteps] * cHits[it];
                        if (cOnceBonusPre[it] > bestOnce) bestOnce = cOnceBonusPre[it];
                    }
                }
                sumNo += bestOnce;
                if (sumNo > bestTenderNo) bestTenderNo = sumNo;

                // Optimal order under Tender: non-ShivGen cards sorted by descending (hits * decay1), ShivGen last (generator itself burns 1 play!)
                for (int a = 1; a < mCnt; a++)
                {
                    int cur = ord[a];
                    int curPri = cShivGenCnt[cur] > 0 ? -1 : (cHits[cur] * Math.Max(0, preAtLoss[cur * MaxStrSteps] - preAtLoss[cur * MaxStrSteps + 1]));
                    int b = a - 1;
                    while (b >= 0)
                    {
                        int prev = ord[b];
                        int prevPri = cShivGenCnt[prev] > 0 ? -1 : (cHits[prev] * Math.Max(0, preAtLoss[prev * MaxStrSteps] - preAtLoss[prev * MaxStrSteps + 1]));
                        if (prevPri < curPri || (prevPri == curPri && preAtLoss[prev * MaxStrSteps] < preAtLoss[cur * MaxStrSteps]))
                        {
                            ord[b + 1] = ord[b];
                            b--;
                        }
                        else break;
                    }
                    ord[b + 1] = cur;
                }
                int sumWith = 0;
                int playIdx = 0;
                int bestOnceW = 0;
                for (int a = 0; a < mCnt && playIdx < limits.MaxCards; a++)
                {
                    int it = ord[a];
                    if (cShivGenCnt[it] > 0)
                    {
                        // Playing the generator card itself triggers Tender (-1 Str) BEFORE generated Shivs!
                        playIdx++;
                        for (int sh = 0; sh < cShivGenCnt[it] && playIdx < limits.MaxCards; sh++)
                        {
                            int sLoss = Math.Min(MaxStrSteps - 1, TenderStrLossAfterPlays(playIdx, artifact0));
                            sumWith += preAtLoss[it * MaxStrSteps + sLoss];
                            if (cOnceBonusPre[it] > bestOnceW) bestOnceW = cOnceBonusPre[it];
                            playIdx++;
                        }
                    }
                    else
                    {
                        int sLoss = Math.Min(MaxStrSteps - 1, TenderStrLossAfterPlays(playIdx, artifact0));
                        sumWith += preAtLoss[it * MaxStrSteps + sLoss] * cHits[it];
                        if (cOnceBonusPre[it] > bestOnceW) bestOnceW = cOnceBonusPre[it];
                        playIdx++;
                    }
                }
                sumWith += bestOnceW;
                if (sumWith > bestTenderWith) bestTenderWith = sumWith;
            }

            // ---- FLUTTER_POWER unblocked hits, post-stun damage, and stun-saves-HP evaluation ----
            if (hasFlutter)
            {
                // 1) Max unblocked powered hits: break eBlock first with biggest single-hit card, then count remaining powered hits
                for (int a = 1; a < mCnt; a++)
                {
                    int cur = ord[a];
                    int curD = preAtLoss[cur * MaxStrSteps];
                    int b = a - 1;
                    while (b >= 0 && preAtLoss[ord[b] * MaxStrSteps] < curD)
                    {
                        ord[b + 1] = ord[b];
                        b--;
                    }
                    ord[b + 1] = cur;
                }
                int remB1 = eBlock;
                int unblkHits = 0;
                int pIdx1 = 0;
                for (int a = 0; a < mCnt && pIdx1 < limits.MaxCards; a++)
                {
                    int it = ord[a];
                    if (cShivGenCnt[it] > 0)
                    {
                        pIdx1++;
                        for (int sh = 0; sh < cShivGenCnt[it] && pIdx1 < limits.MaxCards; sh++)
                        {
                            int sL = hasTender ? Math.Min(MaxStrSteps - 1, TenderStrLossAfterPlays(pIdx1, artifact0)) : 0;
                            int hd = preAtLoss[it * MaxStrSteps + sL];
                            if (hd > remB1) { remB1 = 0; unblkHits++; } else { remB1 -= hd; }
                            pIdx1++;
                        }
                    }
                    else
                    {
                        int sL = hasTender ? Math.Min(MaxStrSteps - 1, TenderStrLossAfterPlays(pIdx1, artifact0)) : 0;
                        int hd = preAtLoss[it * MaxStrSteps + sL];
                        for (int h = 0; h < cHits[it]; h++)
                        {
                            if (hd > remB1) { remB1 = 0; if (cPowered[it]) unblkHits++; } else { remB1 -= hd; }
                        }
                        pIdx1++;
                    }
                }
                if (unblkHits > bestFlutterHits) bestFlutterHits = unblkHits;

                // 2) Post-stun damage: play smallest-post-minus-pre (cheap multi-hit strippers) FIRST, big nukes LAST!
                for (int a = 1; a < mCnt; a++)
                {
                    int cur = ord[a];
                    int curGain = postAtLoss[cur * MaxStrSteps] - preAtLoss[cur * MaxStrSteps];
                    int b = a - 1;
                    while (b >= 0)
                    {
                        int prev = ord[b];
                        int prevGain = postAtLoss[prev * MaxStrSteps] - preAtLoss[prev * MaxStrSteps];
                        if (prevGain > curGain || (prevGain == curGain && postAtLoss[prev * MaxStrSteps] > postAtLoss[cur * MaxStrSteps]))
                        {
                            ord[b + 1] = ord[b];
                            b--;
                        }
                        else break;
                    }
                    ord[b + 1] = cur;
                }
                int remB2 = eBlock;
                int remFl = flutterAmt;
                int flDmg = 0;
                int pIdx2 = 0;
                int bestOnceF = 0;
                for (int a = 0; a < mCnt && pIdx2 < limits.MaxCards; a++)
                {
                    int it = ord[a];
                    if (cShivGenCnt[it] > 0)
                    {
                        pIdx2++;
                        for (int sh = 0; sh < cShivGenCnt[it] && pIdx2 < limits.MaxCards; sh++)
                        {
                            int sL = hasTender ? Math.Min(MaxStrSteps - 1, TenderStrLossAfterPlays(pIdx2, artifact0)) : 0;
                            int hd = remFl > 0 ? preAtLoss[it * MaxStrSteps + sL] : postAtLoss[it * MaxStrSteps + sL];
                            int ob = remFl > 0 ? cOnceBonusPre[it] : cOnceBonusPost[it];
                            if (ob > bestOnceF) bestOnceF = ob;
                            flDmg += hd;
                            if (hd > remB2) { remB2 = 0; if (remFl > 0) remFl--; } else { remB2 -= hd; }
                            pIdx2++;
                        }
                    }
                    else
                    {
                        int sL = hasTender ? Math.Min(MaxStrSteps - 1, TenderStrLossAfterPlays(pIdx2, artifact0)) : 0;
                        for (int h = 0; h < cHits[it]; h++)
                        {
                            int hd = remFl > 0 ? preAtLoss[it * MaxStrSteps + sL] : postAtLoss[it * MaxStrSteps + sL];
                            int ob = remFl > 0 ? cOnceBonusPre[it] : cOnceBonusPost[it];
                            if (ob > bestOnceF) bestOnceF = ob;
                            flDmg += hd;
                            if (hd > remB2) { remB2 = 0; if (cPowered[it] && remFl > 0) remFl--; } else { remB2 -= hd; }
                        }
                        pIdx2++;
                    }
                }
                flDmg += bestOnceF + eotPassF;
                if (flDmg > bestFlutterDmg) bestFlutterDmg = flDmg;

                // 3) If this subset stuns the Flutter foe, evaluate remaining-budget block + CalcSimLoss without this foe's hits!
                if (unblkHits >= flutterAmt)
                {
                    anyStunMask = true;
                    if (incomingFromF > 0 && !hitOverride.IsEmpty)
                    {
                        int remBlk = 0;
                        int usedCardMask = 0;
                        for (int i = 0; i < k; i++)
                        {
                            if ((mask & (1 << i)) != 0) usedCardMask |= (1 << selIdx[i]);
                        }
                        // Simple greedy block with remaining budget (remE, remS, remArr, remLim)
                        int eLeft = remE, sLeft = remS, aLeft = remArr, cLeft = remLim.MaxCards;
                        int skLeft = remLim.MaxSkills, bLeft = remLim.MaxBound;
                        int remUsed = usedCardMask;
                        while (cLeft > 0)
                        {
                            int bestCi = -1, bestB = 0;
                            for (int ci = 0; ci < nCand; ci++)
                            {
                                if (ci < 31 && (remUsed & (1 << ci)) != 0) continue;
                                ref CalcCard bc = ref _calcCards[ci];
                                if (bc.Block <= 0 || bc.IsX || bc.IsStarX || bc.IsSecondWind) continue;
                                if (bc.Cost > eLeft || bc.Star > sLeft) continue;
                                if (bc.UsesArrow && aLeft <= 0) continue;
                                if (bc.IsSkill && skLeft <= 0) continue;
                                if (bc.IsBound && bLeft <= 0) continue;
                                if (bc.Block > bestB) { bestB = bc.Block; bestCi = ci; }
                            }
                            if (bestCi < 0) break;
                            ref CalcCard pick = ref _calcCards[bestCi];
                            if (bestCi < 31) remUsed |= (1 << bestCi);
                            remBlk += bestB;
                            eLeft -= pick.Cost;
                            sLeft -= pick.Star;
                            if (pick.UsesArrow) aLeft--;
                            if (pick.IsSkill) skLeft--;
                            if (pick.IsBound) bLeft--;
                            cLeft--;
                        }
                        int aStun = Math.Max(block + endBlock, block + endBlock + remBlk);
                        int lossStun = CalcSimLoss(nHits, aStun, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers,
                            thorns, reflect, nFoe, foeHp, foeBlock, foeCanDie, foeExplosive,
                            hitDmgOverride: hitOverride, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom);
                        if (lossStun < bestStunLoss) bestStunLoss = lossStun;
                    }
                }
            }
        }

        int flags = baseFlags;
        int tenderDelta = 0;
        if (hasTender)
        {
            tenderDelta = Math.Max(0, bestTenderNo - bestTenderWith);
            if (tenderDelta > 0)
            {
                flags |= FoeCalc6r6Flag.TenderReducesDmg;
                int preDmg = dmg;
                if (!capped)
                {
                    dmg = Math.Max(0, dmg - tenderDelta);
                }
                if (ehp >= 0 && preDmg >= eBlock + ehp && dmg < eBlock + ehp)
                {
                    flags |= FoeCalc6r6Flag.TenderBreaksKill;
                }
            }
        }

        int flPostOut = 0;
        int flCancelOut = 0;
        if (hasFlutter)
        {
            if (hardenedShellRemF != int.MaxValue)
            {
                bestFlutterDmg = Math.Min(bestFlutterDmg, eBlock + hardenedShellRemF);
            }
            flPostOut = Math.Clamp(bestFlutterDmg, 0, 32767);
            if (anyStunMask)
            {
                _calc6r6CanStunAnyFlutter = true;
                flags |= FoeCalc6r6Flag.CanStunFlutterThisTurn;
                flCancelOut = Math.Clamp(incomingFromF, 0, 32767);
                if (ehp >= 0 && bestFlutterDmg >= eBlock + ehp)
                {
                    flags |= FoeCalc6r6Flag.FlutterStunKills;
                }
                if (!capped && bestFlutterDmg > dmg)
                {
                    dmg = bestFlutterDmg;
                }
                if (bestStunLoss < curLossMin)
                {
                    flags |= FoeCalc6r6Flag.FlutterStunReducesHpLoss;
                    if (curLossMin >= hp && bestStunLoss < hp)
                    {
                        flags |= FoeCalc6r6Flag.FlutterStunSavesLethal;
                    }
                    if (bestStunLoss < bestFlutterLossMin)
                    {
                        bestFlutterLossMin = bestStunLoss;
                    }
                }
            }
        }

        foeData = new Calc6r6FoeData
        {
            OwnerRow = foeRow,
            FlutterAmt = Math.Clamp(flutterAmt, 0, 99),
            FlutterHitsReachable = Math.Clamp(bestFlutterHits, 0, 99),
            FlutterHitsDeficit = hasFlutter ? Math.Max(0, flutterAmt - bestFlutterHits) : 0,
            FlutterPostStunDmg = flPostOut,
            FlutterCancelIncoming = flCancelOut,
            TenderDmgDelta = Math.Clamp(tenderDelta, 0, 32767),
            Flags = flags,
        };
    }
}
