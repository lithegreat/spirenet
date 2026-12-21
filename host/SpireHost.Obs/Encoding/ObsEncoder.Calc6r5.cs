using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Combat;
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
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.ValueProps;
using SpireHost.Driver;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Encoding;

/// <summary>
/// Calc6r5 deterministic dynamic-resource, counter-relic, and utility/buff-potion solvers
/// (gated on <see cref="EncoderOptions.Calc6Truth"/>, zero schema/table/dim breakage):
///   1. Exposes <see cref="TurnFlag.YahPowerArmed"/> (bit 5 on TURN.FLAGS) from YahPower.Data.triggeredThisTurn.
///   2. Dynamic mid-turn Arrow Dislodge &amp; Energy Refunds + Counter Relics/Powers in TURN &amp; FOE:
///      - Pull arrows &amp; refunds: Wrest, Uproot, Recall, EpicRetrieval (HitCounter==1 or lethal), YahPower,
///        BowSmack (on Impaled), Joy, Encore (respecting EncorePower cap), CompostPower (on killable foe),
///        OrbitPower, Nunchaku, BrilliantScarf (future 6th-card waiver).
///      - Counter payoffs: OrnamentalFan (+4 Blk/3 Atk), TuningFork (+7 Blk/10 Skill), Kunai (+1 Dex/3 Atk),
///        LetterOpener (5 AoE/3 Skill), Shuriken (+1 Str/3 Atk), Kusarigama (6 dmg/3 Atk when 1 foe),
///        PanachePower (CardsLeft -&gt; AoE dmg).
///   3. POT_CALC (Table 27) complex utility/buff/synergy previews (ZERO hidden RNG or draw-order leaks):
///      - Duplicator, LiquidMemories, EntropicBrew (+Sozu check), DropletOfPrecognition (unordered multiset),
///        TouchOfInsanity, BottledSong, StrengthPotion, FlexPotion, FyshOil, PrecisionPotion (+21 Aim),
///        EnergyPotion, CureAll, RadiantTincture, plus ReptileTrinket (+3 temp Str on ANY usable potion).
/// </summary>
public sealed partial class ObsEncoder
{
    private const int Calc6r5MaxHand = 16;
    private const int Calc6r5MaxDepth = 4;
    private const int Calc6r5MaxStates = 64;
    private const int Calc6r5MaxEnablers = 6;
    private const int Calc6r5MaxEnergyDp = 24;

    private static bool IsPoweredMoveProps(ValueProp props) =>
        (props & ValueProp.Move) != 0 && (props & ValueProp.Unpowered) == 0;

    private readonly List<CardModel>[] _calc6r5DrawCards =
    {
        new List<CardModel>(32),
        new List<CardModel>(32),
        new List<CardModel>(32),
        new List<CardModel>(32),
    };

    private int _calc5OnceDmgSkipMask;
    private int _calc5MelodyBits;
    private int _calc5ThumbscrewCount;
    private bool _calc5OstyMissing;

    private void ResetCalc6r5Scratch()
    {
        for (int i = 0; i < _calc6r5DrawCards.Length; i++)
        {
            _calc6r5DrawCards[i].Clear();
        }
    }

    private struct Calc6r5Context
    {
        public int ArrowSlots;
        public int ArrowsAvail;
        public bool YahArmed;
        public int YahAmt;
        public int CompostAmt;
        public int OrbitAmt;
        public int OrbitSpent;
        public int OrbitTrigs;
        public int PanacheAmt;
        public int PanacheLeft;

        public bool HasFan;
        public int FanCnt;
        public int FanBlk;
        public bool HasTuningFork;
        public int ForkCnt;
        public int ForkThresh;
        public int ForkBlk;
        public bool HasKunai;
        public int KunaiCnt;
        public int KunaiDex;
        public bool HasNunchaku;
        public int NunchakuCnt;
        public int NunchakuEng;
        public bool HasScarfFuture;
        public int ScarfPlayed;
        public bool HasLetterOpener;
        public int LetterCnt;
        public int LetterDmg;
        public bool HasShuriken;
        public int ShurikenCnt;
        public int ShurikenStr;
        public bool HasKusarigama;
        public int KusariCnt;
        public int KusariDmg;

        public bool AnyFoeImpaledMy;
        public bool AnyFoeImpaledAny;
        public bool HasBlockFeature;
        public bool HasDmgFeature;
    }

    private struct Calc6r5CardInfo
    {
        public bool IsPullArrow;
        public bool IsEpicRetrieval;
        public bool IsBowSmack;
        public bool IsJoy;
        public bool IsEncore;
        public bool IsChoFirmZeroArrow;
        public int EnergyGain;
        public int EncoreCap;
        public int ChoFirmExtraBlk;
    }

    private static int GetRelicIntVar(RelicModel relic, string name, int fallback)
    {
        if (relic.DynamicVars.TryGetValue(name, out DynamicVar? dv))
        {
            return Math.Max(0, dv.IntValue);
        }
        return fallback;
    }

    private static int GetCardIntVar(CardModel card, string name, int fallback)
    {
        if (card.DynamicVars.TryGetValue(name, out DynamicVar? dv))
        {
            return Math.Max(0, dv.IntValue);
        }
        return fallback;
    }

    private void ScanCalc6r5Context(
        int seat,
        Player player,
        int nCand,
        int nFoe,
        int nHittable,
        int arrowsAvail,
        ReadOnlySpan<bool> foeCanDie,
        out Calc6r5Context ctx,
        Span<int> foeImpaledMy,
        Span<int> foeImpaledHitCounter,
        Span<bool> foeImpaledAny,
        Span<Calc6r5CardInfo> cardInfo)
    {
        ctx = default;
        ctx.ArrowSlots = Math.Max(0, _w.Get(T.Seats, seat, SeatC.ArrowSlots));
        ctx.ArrowsAvail = arrowsAvail;
        foeImpaledMy.Clear();
        foeImpaledHitCounter.Clear();
        foeImpaledAny.Clear();
        cardInfo.Clear();

        Creature pCre = player.Creature;
        IReadOnlyList<PowerModel> pPws = pCre.Powers;
        for (int i = 0; i < pPws.Count; i++)
        {
            PowerModel pw = pPws[i];
            if (pw is YahPower yah && yah.Amount > 0)
            {
                // v0.115.0: YahPower triggers on every arrow dislodged (no longer once per turn).
                ctx.YahArmed = true;
                ctx.YahAmt += yah.Amount;
            }
            else if (pw is CompostPower comp && comp.Amount > 0)
            {
                ctx.CompostAmt += comp.Amount;
            }
            else if (pw is OrbitPower orb && orb.Amount > 0 && ctx.OrbitAmt == 0)
            {
                OrbitPower.Data? od = orb.GetInternalData<OrbitPower.Data>();
                ctx.OrbitAmt = orb.Amount;
                ctx.OrbitSpent = od != null ? Math.Max(0, od.energySpent) : 0;
                ctx.OrbitTrigs = od != null ? Math.Max(0, od.triggerCount) : 0;
            }
            else if (pw is PanachePower pan && pan.Amount > 0 && ctx.PanacheAmt == 0)
            {
                bool applied = pan.GetInternalData<PanachePower.Data>()?.alreadyApplied ?? true;
                if (applied)
                {
                    int left = pan.DynamicVars.TryGetValue("CardsLeft", out DynamicVar? cl)
                        ? Math.Clamp(cl.IntValue, 1, 5)
                        : 5;
                    ctx.PanacheAmt = pan.Amount;
                    ctx.PanacheLeft = left;
                }
            }
        }

        // Scan counter relics on seat s (strictly reading T.Relics counter/status for 100% C# vs Rust parity)
        IReadOnlyList<RelicModel> pRelics = player.Relics;
        int nRel = _w.Count(T.Relics);
        for (int i = 0; i < nRel; i++)
        {
            if (_w.Get(T.Relics, i, RelicC.Seat) != seat || _w.Get(T.Relics, i, RelicC.Zone) != ItemZone.Owned)
            {
                continue;
            }
            int slot = _w.Get(T.Relics, i, RelicC.Pos);
            if (slot < 0 || slot >= pRelics.Count)
            {
                continue;
            }
            RelicModel rel = pRelics[slot];
            int cnt = _w.Get(T.Relics, i, RelicC.Counter);
            int st = _w.Get(T.Relics, i, RelicC.Status);
            if (rel is OrnamentalFan)
            {
                ctx.HasFan = true;
                ctx.FanCnt = Math.Clamp(cnt < 0 ? 0 : cnt, 0, 2);
                ctx.FanBlk = GetRelicIntVar(rel, "Block", 4);
            }
            else if (rel is TuningFork)
            {
                ctx.HasTuningFork = true;
                ctx.ForkThresh = Math.Max(1, GetRelicIntVar(rel, "Cards", 10));
                ctx.ForkCnt = Math.Clamp(cnt < 0 ? 0 : cnt, 0, ctx.ForkThresh - 1);
                ctx.ForkBlk = GetRelicIntVar(rel, "Block", 7);
            }
            else if (rel is Kunai)
            {
                ctx.HasKunai = true;
                ctx.KunaiCnt = Math.Clamp(cnt < 0 ? 0 : cnt, 0, 2);
                ctx.KunaiDex = GetRelicIntVar(rel, "DexterityPower", 1);
            }
            else if (rel is Nunchaku)
            {
                ctx.HasNunchaku = true;
                ctx.NunchakuCnt = Math.Clamp(cnt < 0 ? 0 : cnt, 0, 9);
                ctx.NunchakuEng = GetRelicIntVar(rel, "Energy", 1);
            }
            else if (rel is BrilliantScarf)
            {
                // Status == Active means played == 5 (already counted in limits.FreeAnyBoth += 1).
                // Counter in 0..4 with Status != Active means (5 - cnt) more cards arm it this turn.
                if ((_cRelicActive <= 0 || st != _cRelicActive) && cnt >= 0 && cnt < 5)
                {
                    ctx.HasScarfFuture = true;
                    ctx.ScarfPlayed = cnt;
                }
            }
            else if (rel is LetterOpener)
            {
                ctx.HasLetterOpener = true;
                ctx.LetterCnt = Math.Clamp(cnt < 0 ? 0 : cnt, 0, 2);
                ctx.LetterDmg = GetRelicIntVar(rel, "Damage", 5);
            }
            else if (rel is Shuriken)
            {
                ctx.HasShuriken = true;
                ctx.ShurikenCnt = Math.Clamp(cnt < 0 ? 0 : cnt, 0, 2);
                ctx.ShurikenStr = GetRelicIntVar(rel, "StrengthPower", 1);
            }
            else if (rel is Kusarigama)
            {
                ctx.HasKusarigama = true;
                ctx.KusariCnt = Math.Clamp(cnt < 0 ? 0 : cnt, 0, 2);
                ctx.KusariDmg = GetRelicIntVar(rel, "Damage", 6);
            }
        }

        // Per-foe ImpaledPower scan
        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;
        for (int f = 0; f < nFoe && f < foeImpaledMy.Length; f++)
        {
            int er = _calcFoes[f];
            if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1)
            {
                continue;
            }
            int ei = er - allyCount;
            if (ei < 0 || ei >= enemies.Count)
            {
                continue;
            }
            IReadOnlyList<PowerModel> epws = enemies[ei].Powers;
            for (int pi = 0; pi < epws.Count; pi++)
            {
                if (epws[pi] is ImpaledPower imp)
                {
                    foeImpaledAny[f] = true;
                    ctx.AnyFoeImpaledAny = true;
                    if (ReferenceEquals(imp.Applier, pCre))
                    {
                        int nArr = imp.Arrows.Count;
                        if (nArr > 0)
                        {
                            foeImpaledMy[f] += nArr;
                            int hc = Math.Max(1, imp.HitCounter);
                            if (foeImpaledHitCounter[f] == 0 || hc < foeImpaledHitCounter[f])
                            {
                                foeImpaledHitCounter[f] = hc;
                            }
                            ctx.AnyFoeImpaledMy = true;
                        }
                    }
                }
            }
        }

        bool hasPullCard = false;
        bool hasEpicCard = false;
        bool hasBowSmack = false;
        bool hasEnergySkill = false;
        int nScan = Math.Min(nCand, cardInfo.Length);
        for (int ci = 0; ci < nScan; ci++)
        {
            CardModel? cm = _calcCards[ci].Model;
            if (cm == null)
            {
                continue;
            }
            if (cm is Wrest || cm is Uproot || cm is Recall)
            {
                cardInfo[ci].IsPullArrow = true;
                hasPullCard = true;
            }
            else if (cm is EpicRetrieval)
            {
                cardInfo[ci].IsEpicRetrieval = true;
                cardInfo[ci].EnergyGain = GetCardIntVar(cm, "Energy", 3);
                hasEpicCard = true;
            }
            else if (cm is BowSmack)
            {
                cardInfo[ci].IsBowSmack = true;
                cardInfo[ci].EnergyGain = GetCardIntVar(cm, "Energy", 1);
                hasBowSmack = true;
            }
            else if (cm is Joy)
            {
                cardInfo[ci].IsJoy = true;
                cardInfo[ci].EnergyGain = GetCardIntVar(cm, "Energy", 1);
                hasEnergySkill = true;
            }
            else if (cm is Encore)
            {
                cardInfo[ci].IsEncore = true;
                cardInfo[ci].EnergyGain = GetCardIntVar(cm, "Energy", 1);
                cardInfo[ci].EncoreCap = Math.Max(1, GetCardIntVar(cm, "EncorePower", 1));
                hasEnergySkill = true;
            }
            else if (cm is ChoFirm && arrowsAvail == 0 && _calcCards[ci].BlockSingle > 0)
            {
                cardInfo[ci].IsChoFirmZeroArrow = true;
                cardInfo[ci].ChoFirmExtraBlk = _calcCards[ci].BlockSingle * _calcCards[ci].ReplayMult;
            }
        }

        bool hasDynRes = (ctx.AnyFoeImpaledMy && (hasPullCard || hasEpicCard))
            || (ctx.AnyFoeImpaledAny && hasBowSmack)
            || hasEnergySkill
            || (ctx.CompostAmt > 0 && nFoe > 0)
            || ctx.OrbitAmt > 0
            || ctx.HasNunchaku
            || ctx.HasScarfFuture;

        ctx.HasBlockFeature = nCand > 0 && (hasDynRes || ctx.HasFan || ctx.HasTuningFork || ctx.HasKunai);
        ctx.HasDmgFeature = nCand > 0 && (hasDynRes || ctx.HasLetterOpener || ctx.HasShuriken
            || (ctx.HasKusarigama && nHittable == 1) || (ctx.PanacheAmt > 0 && ctx.PanacheLeft > 0));
    }

    private struct Calc6r5State
    {
        public int UsedMask;
        public int Energy;
        public int Stars;
        public int Arrows;
        public int RemCards;
        public int RemSkills;
        public int RemBound;
        public int FreeAnyBoth;
        public int FreeAnyEng;
        public int FreeAtk;
        public int FreeSkl;
        public int FreePwr;
        public int FreeEth;
        public bool YahArmed;
        public int ScarfPlayed;
        public int OrbitSpent;
        public int OrbitTrigs;
        public int FanCnt;
        public int ForkCnt;
        public int KunaiCnt;
        public int NunchakuCnt;
        public int LetterCnt;
        public int ShurikenCnt;
        public int KusariCnt;
        public int PanacheLeft;
        public int DexBonus;
        public int StrBonus;
        public int PrefixBlk;
        public int PrefixDmg;
        public int CardsPlayed;
        public bool UsedAttack;
        public bool OnceGenUsed;
        public bool OnceArrUsed;
        public bool OncePbUsed;
        public int DeadFoeMask;
        public int PulledFoeMask;
    }

    private static bool TryPayCardInCalc6r5(ref Calc6r5State st, in CalcCard c, bool isPower, bool isEthereal, out int paidE)
    {
        paidE = 0;
        if (c.IsX || c.IsStarX) return false;
        if (st.RemCards <= 0) return false;
        if (c.IsSkill && st.RemSkills <= 0) return false;
        if (c.IsBound && st.RemBound <= 0) return false;
        if (c.UsesArrow && st.Arrows <= 0) return false;

        int pe = c.Cost;
        int ps = c.Star;
        if (st.FreeAnyBoth > 0 && (pe > 0 || ps > 0))
        {
            st.FreeAnyBoth--;
            pe = 0;
            ps = 0;
        }
        else if (pe > 0)
        {
            if (c.IsAttack && st.FreeAtk > 0 && (c.FreeMask & FreeBitAttack) != 0) { st.FreeAtk--; pe = 0; }
            else if (c.IsSkill && st.FreeSkl > 0 && (c.FreeMask & FreeBitSkill) != 0) { st.FreeSkl--; pe = 0; }
            else if (isPower && st.FreePwr > 0 && (c.FreeMask & FreeBitPower) != 0) { st.FreePwr--; pe = 0; }
            else if (isEthereal && st.FreeEth > 0 && (c.FreeMask & FreeBitEthereal) != 0) { st.FreeEth--; pe = 0; }
            else if (st.FreeAnyEng > 0 && (c.FreeMask & FreeBitAnyEng) != 0) { st.FreeAnyEng--; pe = 0; }
        }
        if (pe > st.Energy || ps > st.Stars) return false;

        st.Energy -= pe;
        st.Stars -= ps;
        if (c.UsesArrow) st.Arrows--;
        st.RemCards--;
        if (c.IsSkill) st.RemSkills--;
        if (c.IsBound) st.RemBound--;
        st.CardsPlayed++;
        if (c.IsAttack) st.UsedAttack = true;
        paidE = pe;
        return true;
    }

    private static void ApplyPostPlayTriggersCalc6r5(
        ref Calc6r5State st,
        in Calc6r5Context ctx,
        in CalcCard c,
        int paidE,
        int fanBlkMod,
        int forkBlkMod,
        int letterDmgMod,
        int kusariDmgMod,
        int panacheDmgMod,
        int nHittable)
    {
        if (ctx.OrbitAmt > 0 && paidE > 0)
        {
            st.OrbitSpent += paidE;
            int tr = st.OrbitSpent / 4 - st.OrbitTrigs;
            if (tr > 0)
            {
                st.OrbitTrigs += tr;
                st.Energy += tr * ctx.OrbitAmt;
            }
        }
        if (ctx.HasScarfFuture && st.ScarfPlayed < 5)
        {
            st.ScarfPlayed++;
            if (st.ScarfPlayed == 5)
            {
                st.FreeAnyBoth++;
            }
        }
        if (c.IsAttack)
        {
            if (ctx.HasFan)
            {
                st.FanCnt++;
                if (st.FanCnt >= 3) { st.FanCnt -= 3; st.PrefixBlk += fanBlkMod; }
            }
            if (ctx.HasKunai)
            {
                st.KunaiCnt++;
                if (st.KunaiCnt >= 3) { st.KunaiCnt -= 3; st.DexBonus += ctx.KunaiDex; }
            }
            if (ctx.HasNunchaku)
            {
                st.NunchakuCnt++;
                if (st.NunchakuCnt >= 10) { st.NunchakuCnt -= 10; st.Energy += ctx.NunchakuEng; }
            }
            if (ctx.HasShuriken)
            {
                st.ShurikenCnt++;
                if (st.ShurikenCnt >= 3) { st.ShurikenCnt -= 3; st.StrBonus += ctx.ShurikenStr; }
            }
            if (ctx.HasKusarigama && nHittable == 1)
            {
                st.KusariCnt++;
                if (st.KusariCnt >= 3) { st.KusariCnt -= 3; st.PrefixDmg += kusariDmgMod; }
            }
        }
        if (c.IsSkill)
        {
            if (ctx.HasTuningFork)
            {
                st.ForkCnt++;
                if (st.ForkCnt >= ctx.ForkThresh) { st.ForkCnt -= ctx.ForkThresh; st.PrefixBlk += forkBlkMod; }
            }
            if (ctx.HasLetterOpener)
            {
                st.LetterCnt++;
                if (st.LetterCnt >= 3) { st.LetterCnt -= 3; st.PrefixDmg += letterDmgMod; }
            }
        }
        if (ctx.PanacheAmt > 0 && st.PanacheLeft > 0)
        {
            st.PanacheLeft--;
            if (st.PanacheLeft == 0)
            {
                st.PanacheLeft = 5;
                st.PrefixDmg += panacheDmgMod;
            }
        }
    }

    private int EvalCardBlockWithExtraDex(Player player, CardModel card, in CalcCard c, int extraDex, int curArrows)
    {
        int baseBlk = c.Block;
        if (extraDex <= 0 || !card.GainsBlock)
        {
            return baseBlk;
        }
        decimal rawOwn = 0m;
        ValueProp ownProps = default;
        bool hasOwn = false;
        if (card.DynamicVars.TryGetValue("CalculatedBlock", out DynamicVar? cbv) && cbv is CalculatedBlockVar cb)
        {
            rawOwn = cb.Calculate(null);
            ownProps = cb.Props;
            hasOwn = true;
        }
        else if (card.DynamicVars.TryGetValue("Block", out DynamicVar? bv0) && bv0 is BlockVar bv)
        {
            rawOwn = bv.BaseValue;
            ownProps = bv.Props;
            hasOwn = true;
        }
        if (!hasOwn || !ownProps.IsPoweredCardOrMonsterMoveBlock())
        {
            return baseBlk;
        }
        int mod0 = (int)Math.Max(0m, _hooks.ModifyBlock(_cs!, player.Creature, rawOwn, ownProps, card, null));
        int mod1 = (int)Math.Max(0m, _hooks.ModifyBlock(_cs!, player.Creature, rawOwn + extraDex, ownProps, card, null));
        int delta = Math.Max(0, mod1 - mod0);
        int gains = card is ChoLimbs || (card is ChoFirm && curArrows > 0) ? 2 : 1;
        return baseBlk + delta * gains * c.ReplayMult;
    }

    private void SolveCalc6r5Block(
        Player player,
        int nCand,
        int nFoe,
        int nHittable,
        int energy,
        int stars,
        int arrows,
        in CalcLimits limits,
        in CalcOnceBlockInfo onceBlk,
        bool useStretchBonus,
        int hp,
        int block,
        int endBlock,
        int plating,
        int frostBlock,
        bool cloakClasp,
        bool rippleBasin,
        int attacksPlayedTurn,
        bool orichalcum,
        bool fakeOrichalcum,
        int shadowmeldAmt,
        int csFrostEff,
        int handCount,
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
        ReadOnlySpan<int> foeHpSpan,
        ReadOnlySpan<int> foeBlockSpan,
        ReadOnlySpan<bool> foeCanDie,
        ReadOnlySpan<int> foeExplosive,
        ReadOnlySpan<bool> foeGuarded,
        ReadOnlySpan<bool> foeDeathGuarded,
        ReadOnlySpan<int> foeSlippery,
        in Calc6r5Context ctx,
        ReadOnlySpan<int> foeImpaledMy,
        ReadOnlySpan<int> foeImpaledHitCounter,
        ReadOnlySpan<bool> foeImpaledAny,
        ReadOnlySpan<Calc6r5CardInfo> cardInfo,
        ref int blockReachable,
        ref int lossMin)
    {
        if (!ctx.HasBlockFeature || limits.MaxCards <= 0 || nCand <= 0)
        {
            return;
        }
        int nC = Math.Min(nCand, Calc6r5MaxHand);
        int fanBlkMod = ctx.HasFan
            ? (int)Math.Max(0m, _hooks.ModifyBlock(_cs!, player.Creature, ctx.FanBlk, ValueProp.Unpowered, null, null))
            : 0;
        int forkBlkMod = ctx.HasTuningFork
            ? (int)Math.Max(0m, _hooks.ModifyBlock(_cs!, player.Creature, ctx.ForkBlk, ValueProp.Unpowered, null, null))
            : 0;

        // Precompute per-card power/ethereal flags + Compost/EpicRetrieval single-target kill potential
        Span<bool> isPowerArr = stackalloc bool[nC];
        Span<bool> isEthArr = stackalloc bool[nC];
        Span<int> bestKillFoe = stackalloc int[nC]; // >=0 if playing ci kills a canDie foe for Compost / EpicRetrieval
        Span<int> epicBestFoe = stackalloc int[nC];
        Span<int> epicBestDislodge = stackalloc int[nC];
        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;
        for (int ci = 0; ci < nC; ci++)
        {
            CardModel? cm = _calcCards[ci].Model;
            isPowerArr[ci] = cm != null && cm.Type == CardType.Power;
            isEthArr[ci] = cm != null && cm.Keywords.Contains(CardKeyword.Ethereal);
            bestKillFoe[ci] = -1;
            epicBestFoe[ci] = -1;
            epicBestDislodge[ci] = 0;
            if (cm != null && (cardInfo[ci].IsEpicRetrieval || (ctx.CompostAmt > 0 && _calcCards[ci].IsAttack))
                && !_calcCards[ci].IsX && !_calcCards[ci].IsStarX)
            {
                for (int f = 0; f < nFoe && f < 16; f++)
                {
                    int er = _calcFoes[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int ehp = foeHpSpan[f];
                    int eblk = foeBlockSpan[f];
                    bool canKillF = ehp >= 0 && foeCanDie[f] && !foeGuarded[f] && !foeDeathGuarded[f] && foeSlippery[f] == 0;
                    int d = 0;
                    if (TryGetCardDamageSource(in _calcCards[ci], player, enemy, out decimal rb, out ValueProp pr, out Creature? dlr, out _, out _))
                    {
                        d = CalcCardDmgWithSkip(player, enemy, cm, rb, pr, dlr, 0) * Math.Max(1, _calcCards[ci].Hits) * _calcCards[ci].ReplayMult;
                    }
                    bool kills = canKillF && d >= ehp + eblk;
                    if (kills && bestKillFoe[ci] < 0)
                    {
                        bestKillFoe[ci] = f;
                    }
                    if (cardInfo[ci].IsEpicRetrieval && foeImpaledMy[f] > 0)
                    {
                        int disl = kills ? foeImpaledMy[f] : (foeImpaledHitCounter[f] == 1 ? 1 : 0);
                        if (disl > epicBestDislodge[ci])
                        {
                            epicBestDislodge[ci] = disl;
                            epicBestFoe[ci] = f;
                        }
                    }
                }
            }
        }

        // Select up to Calc6r5MaxEnablers deterministic Phase-1 enabler candidates (sorted by priority then cost/pos)
        Span<int> enablers = stackalloc int[Calc6r5MaxEnablers];
        Span<int> enabScore = stackalloc int[Calc6r5MaxEnablers];
        int nEnab = 0;
        for (int ci = 0; ci < nC; ci++)
        {
            ref CalcCard c = ref _calcCards[ci];
            if (c.IsX || c.IsStarX) continue;
            if (c.IsSkill && limits.MaxSkills <= 0) continue;
            if (c.IsBound && limits.MaxBound <= 0) continue;
            int sc = 0;
            if (cardInfo[ci].IsPullArrow && ctx.AnyFoeImpaledMy) sc = 10000 - c.Cost * 100;
            else if (cardInfo[ci].IsEpicRetrieval && epicBestDislodge[ci] > 0) sc = 9500 + epicBestDislodge[ci] * 200 - c.Cost * 100;
            else if (cardInfo[ci].IsJoy) sc = 9000 + cardInfo[ci].EnergyGain * 200 - c.Cost * 100;
            else if (cardInfo[ci].IsBowSmack && ctx.AnyFoeImpaledAny) sc = 8500 - c.Cost * 100;
            else if (cardInfo[ci].IsEncore) sc = 8000 - c.Cost * 100;
            else if (ctx.CompostAmt > 0 && bestKillFoe[ci] >= 0) sc = 7500 - c.Cost * 100;
            else if ((ctx.HasFan || ctx.HasKunai || ctx.HasNunchaku) && c.IsAttack) sc = 5000 - c.Cost * 200 - c.Star * 100 + c.Block;
            else if (ctx.HasTuningFork && c.IsSkill) sc = 4500 - c.Cost * 200 - c.Star * 100 + c.Block;
            else if (ctx.HasScarfFuture || ctx.OrbitAmt > 0) sc = 3000 - c.Cost * 200 - c.Star * 100 + c.Block;
            if (sc <= 0) continue;

            // Insert sorted descending by (sc, -pos)
            int posIdx = nEnab;
            if (nEnab < Calc6r5MaxEnablers)
            {
                nEnab++;
            }
            else if (sc <= enabScore[nEnab - 1])
            {
                continue;
            }
            else
            {
                posIdx = nEnab - 1;
            }
            while (posIdx > 0 && sc > enabScore[posIdx - 1])
            {
                enablers[posIdx] = enablers[posIdx - 1];
                enabScore[posIdx] = enabScore[posIdx - 1];
                posIdx--;
            }
            enablers[posIdx] = ci;
            enabScore[posIdx] = sc;
        }

        int bestBlk = blockReachable;
        int bestLoss = lossMin;
        int aNow = block + endBlock;
        int statesVisited = 0;
        Span<Calc6r5State> stackSt = stackalloc Calc6r5State[64];
        Span<int> stackDepth = stackalloc int[64];
        Span<int> stackMinIdx = stackalloc int[64];
        Span<Calc6r5State> childSt = stackalloc Calc6r5State[Calc6r5MaxEnablers];
        Span<int> childMin = stackalloc int[Calc6r5MaxEnablers];

        Span<int> rIdx = stackalloc int[Math.Max(1, nC)];
        Span<int> rBlk = stackalloc int[Math.Max(1, nC)];
        Span<int> rCost = stackalloc int[Math.Max(1, nC)];
        Span<int> rStar = stackalloc int[Math.Max(1, nC)];
        Span<bool> rAtk = stackalloc bool[Math.Max(1, nC)];
        Span<bool> rSkl = stackalloc bool[Math.Max(1, nC)];
        Span<bool> rArr = stackalloc bool[Math.Max(1, nC)];
        Span<bool> rBnd = stackalloc bool[Math.Max(1, nC)];
        Span<int> rFm = stackalloc int[Math.Max(1, nC)];
        Span<int> dpBlkBuf = stackalloc int[Calc6r5MaxEnergyDp];
        Span<int> dpCardsBuf = stackalloc int[Calc6r5MaxEnergyDp];

        stackSt[0] = new Calc6r5State
        {
            Energy = energy,
            Stars = stars,
            Arrows = arrows,
            RemCards = limits.MaxCards,
            RemSkills = limits.MaxSkills,
            RemBound = limits.MaxBound,
            FreeAnyBoth = limits.FreeAnyBoth,
            FreeAnyEng = limits.FreeAnyEng,
            FreeAtk = limits.FreeAtk,
            FreeSkl = limits.FreeSkl,
            FreePwr = limits.FreePwr,
            FreeEth = limits.FreeEth,
            YahArmed = ctx.YahArmed,
            ScarfPlayed = ctx.ScarfPlayed,
            OrbitSpent = ctx.OrbitSpent,
            OrbitTrigs = ctx.OrbitTrigs,
            FanCnt = ctx.FanCnt,
            ForkCnt = ctx.ForkCnt,
            KunaiCnt = ctx.KunaiCnt,
            NunchakuCnt = ctx.NunchakuCnt,
        };
        stackDepth[0] = 0;
        stackMinIdx[0] = 0;
        int sp = 1;

        while (sp > 0 && statesVisited < Calc6r5MaxStates)
        {
            sp--;
            Calc6r5State st = stackSt[sp];
            int depth = stackDepth[sp];
            int minCounterIdx = stackMinIdx[sp];
            statesVisited++;

            // EvaluateLeafBlock(in st):
            int maxE = Math.Min(Math.Max(0, st.Energy), Calc6r5MaxEnergyDp - 1);
            int nr = 0;
            for (int ci = 0; ci < nC; ci++)
            {
                if ((st.UsedMask & (1 << ci)) != 0) continue;
                ref CalcCard c = ref _calcCards[ci];
                CardModel? cm = c.Model;
                if (cm == null || c.IsX || c.IsStarX || c.IsSecondWind || c.IsOstySacrifice) continue;
                if (c.IsSkill && st.RemSkills <= 0) continue;
                if (c.IsBound && st.RemBound <= 0) continue;
                if (c.UsesArrow && st.Arrows <= 0) continue;
                int blk = EvalCardBlockWithExtraDex(player, cm, in c, st.DexBonus, st.Arrows);
                if (cardInfo[ci].IsChoFirmZeroArrow && st.Arrows > 0)
                {
                    blk += cardInfo[ci].ChoFirmExtraBlk;
                }
                if (blk <= 0) continue;
                rIdx[nr] = ci;
                rBlk[nr] = blk;
                rCost[nr] = c.Cost;
                rStar[nr] = c.Star;
                rAtk[nr] = c.IsAttack;
                rSkl[nr] = c.IsSkill;
                rArr[nr] = c.UsesArrow;
                rBnd[nr] = c.IsBound;
                rFm[nr] = c.FreeMask;
                nr++;
            }

            int remBestBlk = 0;
            int remBestCards = 0;
            bool remBestUsedAtk = false;
            if (nr > 0 && st.RemCards > 0)
            {
                if (nr <= 8)
                {
                    int limMask = 1 << nr;
                    for (int m = 1; m < limMask; m++)
                    {
                        int cCnt = 0, sCnt = 0, aCnt = 0, bCnt = 0;
                        int needE = 0, needS = 0;
                        int fBoth = st.FreeAnyBoth, fEng = st.FreeAnyEng, fAtk = st.FreeAtk, fSkl = st.FreeSkl, fEth = st.FreeEth;
                        int sumBlk = 0;
                        int extraFanAtk = 0, extraForkSkl = 0;
                        int bestStretch = 0, bestOnce0 = 0;
                        bool usedA = false;
                        int maxCostFree = 0, maxStarFree = 0;
                        bool scarfCouldTrigger = ctx.HasScarfFuture && st.ScarfPlayed >= 0 && st.ScarfPlayed < 5;
                        bool ok = true;
                        for (int j = 0; j < nr; j++)
                        {
                            if ((m & (1 << j)) == 0) continue;
                            cCnt++;
                            if (rSkl[j]) { sCnt++; extraForkSkl++; }
                            if (rAtk[j]) { usedA = true; extraFanAtk++; }
                            if (rArr[j]) aCnt++;
                            if (rBnd[j]) bCnt++;
                            int pe = rCost[j];
                            int ps = rStar[j];
                            if ((fBoth > 0 || scarfCouldTrigger) && (pe > 0 || ps > 0) && pe + ps > maxCostFree + maxStarFree)
                            {
                                maxCostFree = pe;
                                maxStarFree = ps;
                            }
                            needE += pe;
                            needS += ps;
                            sumBlk += rBlk[j];
                            ref CalcCard rc = ref _calcCards[rIdx[j]];
                            if (useStretchBonus && rc.StretchBonus > bestStretch) bestStretch = rc.StretchBonus;
                            if (onceBlk.Active && rc.OnceBlkSlot0Bonus > bestOnce0) bestOnce0 = rc.OnceBlkSlot0Bonus;
                        }
                        if (cCnt > st.RemCards || sCnt > st.RemSkills || aCnt > st.Arrows || bCnt > st.RemBound)
                        {
                            continue;
                        }
                        if (scarfCouldTrigger && st.ScarfPlayed + cCnt >= 6)
                        {
                            fBoth++;
                        }
                        if (fBoth > 0 && (maxCostFree > 0 || maxStarFree > 0))
                        {
                            needE = Math.Max(0, needE - maxCostFree);
                            needS = Math.Max(0, needS - maxStarFree);
                        }
                        if (needE > st.Energy && (fEng > 0 || fAtk > 0 || fSkl > 0 || fEth > 0))
                        {
                            for (int j = 0; j < nr && needE > st.Energy; j++)
                            {
                                if ((m & (1 << j)) == 0 || rCost[j] <= 0) continue;
                                int fm = rFm[j];
                                if (rSkl[j] && fSkl > 0 && (fm & FreeBitSkill) != 0) { fSkl--; needE = Math.Max(0, needE - rCost[j]); }
                                else if (rAtk[j] && fAtk > 0 && (fm & FreeBitAttack) != 0) { fAtk--; needE = Math.Max(0, needE - rCost[j]); }
                                else if (fEth > 0 && (fm & FreeBitEthereal) != 0) { fEth--; needE = Math.Max(0, needE - rCost[j]); }
                                else if (fEng > 0 && (fm & FreeBitAnyEng) != 0) { fEng--; needE = Math.Max(0, needE - rCost[j]); }
                            }
                        }
                        if (needE > st.Energy || needS > st.Stars)
                        {
                            ok = false;
                        }
                        if (!ok) continue;

                        if (ctx.HasFan && extraFanAtk > 0)
                        {
                            sumBlk += ((st.FanCnt + extraFanAtk) / 3) * fanBlkMod;
                        }
                        if (ctx.HasTuningFork && extraForkSkl > 0)
                        {
                            sumBlk += ((st.ForkCnt + extraForkSkl) / ctx.ForkThresh) * forkBlkMod;
                        }
                        sumBlk += bestStretch + bestOnce0;
                        if (sumBlk > remBestBlk)
                        {
                            remBestBlk = sumBlk;
                            remBestCards = cCnt;
                            remBestUsedAtk = usedA;
                        }
                    }
                }
                else
                {
                    Span<int> dp = dpBlkBuf[..(maxE + 1)];
                    Span<int> dpCards = dpCardsBuf[..(maxE + 1)];
                    dp.Clear();
                    dpCards.Clear();
                    for (int j = 0; j < nr; j++)
                    {
                        if (rStar[j] > st.Stars || rArr[j]) continue;
                        int cost = rCost[j];
                        if (cost > maxE) continue;
                        int blk = rBlk[j];
                        for (int e = maxE; e >= cost; e--)
                        {
                            int cand = dp[e - cost] + blk;
                            if (cand > dp[e] && dpCards[e - cost] + 1 <= st.RemCards)
                            {
                                dp[e] = cand;
                                dpCards[e] = dpCards[e - cost] + 1;
                            }
                        }
                    }
                    remBestBlk = dp[maxE];
                    remBestCards = dpCards[maxE];
                    remBestUsedAtk = true;
                }
            }

            int totalBlk = st.PrefixBlk + remBestBlk;
            int totalCards = st.CardsPlayed + remBestCards;
            bool usedAnyAtk = st.UsedAttack || remBestUsedAtk;
            int rawEnd = plating + frostBlock
                + (cloakClasp ? Math.Max(0, handCount - totalCards) * _cCloakClaspBlock : 0)
                + (rippleBasin && attacksPlayedTurn == 0 && !usedAnyAtk ? _cRippleBasinBlock : 0)
                + (block + totalBlk == 0 ? ((orichalcum ? _cOrichalcumBlock : 0) + (fakeOrichalcum ? _cFakeOrichalcumBlock : 0)) : 0);
            int effEnd = (Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 ? ApplyShadowmeld(rawEnd, shadowmeldAmt) : rawEnd) + csFrostEff;
            int aCand = Math.Max(aNow, block + effEnd + totalBlk);
            int candLoss = CalcSimLoss(nHits, aCand, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect,
                nFoe, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom);
            if (totalBlk > bestBlk) bestBlk = totalBlk;
            if (candLoss < bestLoss) bestLoss = candLoss;

            if (depth >= Calc6r5MaxDepth || st.RemCards <= 0) continue;

            int nCh = 0;
            for (int ei = 0; ei < nEnab; ei++)
            {
                int ci = enablers[ei];
                if ((st.UsedMask & (1 << ci)) != 0) continue;
                bool isSpecial = cardInfo[ci].IsPullArrow || cardInfo[ci].IsEpicRetrieval
                    || cardInfo[ci].IsBowSmack || cardInfo[ci].IsJoy || cardInfo[ci].IsEncore
                    || (ctx.CompostAmt > 0 && bestKillFoe[ci] >= 0);
                if (!isSpecial && ei < minCounterIdx) continue;

                Calc6r5State next = st;
                ref CalcCard c = ref _calcCards[ci];
                if (!TryPayCardInCalc6r5(ref next, in c, isPowerArr[ci], isEthArr[ci], out int paidE))
                {
                    continue;
                }
                next.UsedMask |= 1 << ci;
                if (c.Model != null && !c.IsSecondWind && !c.IsOstySacrifice)
                {
                    int cBlk = EvalCardBlockWithExtraDex(player, c.Model, in c, st.DexBonus, st.Arrows);
                    if (cardInfo[ci].IsChoFirmZeroArrow && st.Arrows > 0) cBlk += cardInfo[ci].ChoFirmExtraBlk;
                    next.PrefixBlk += cBlk;
                }
                if (cardInfo[ci].IsJoy)
                {
                    next.Energy += cardInfo[ci].EnergyGain * c.ReplayMult;
                }
                else if (cardInfo[ci].IsEncore)
                {
                    next.Energy += cardInfo[ci].EnergyGain * c.ReplayMult;
                    next.RemCards = Math.Min(next.RemCards, cardInfo[ci].EncoreCap);
                }
                else if (cardInfo[ci].IsBowSmack && ctx.AnyFoeImpaledAny)
                {
                    bool anyImp = false;
                    for (int f = 0; f < nFoe && f < 16; f++)
                    {
                        if (foeImpaledAny[f] && (next.DeadFoeMask & (1 << f)) == 0 && (next.PulledFoeMask & (1 << f)) == 0)
                        {
                            anyImp = true;
                            break;
                        }
                    }
                    if (anyImp) next.Energy += cardInfo[ci].EnergyGain * c.ReplayMult;
                }
                else if (cardInfo[ci].IsPullArrow)
                {
                    int bestF = -1, bestPull = 0;
                    for (int f = 0; f < nFoe && f < 16; f++)
                    {
                        if ((next.DeadFoeMask & (1 << f)) != 0 || (next.PulledFoeMask & (1 << f)) != 0) continue;
                        if (foeImpaledMy[f] > bestPull) { bestPull = foeImpaledMy[f]; bestF = f; }
                    }
                    if (bestF >= 0)
                    {
                        next.PulledFoeMask |= 1 << bestF;
                        next.Arrows = Math.Min(ctx.ArrowSlots, next.Arrows + bestPull);
                        if (next.YahArmed) { next.Energy += ctx.YahAmt; next.YahArmed = false; }
                    }
                }
                else if (cardInfo[ci].IsEpicRetrieval && epicBestFoe[ci] >= 0)
                {
                    int ef = epicBestFoe[ci];
                    if ((next.DeadFoeMask & (1 << ef)) == 0 && (next.PulledFoeMask & (1 << ef)) == 0)
                    {
                        int disl = epicBestDislodge[ci];
                        if (disl > 0)
                        {
                            next.Arrows = Math.Min(ctx.ArrowSlots, next.Arrows + disl);
                            next.Energy += disl * cardInfo[ci].EnergyGain;
                            if (next.YahArmed) { next.Energy += ctx.YahAmt; next.YahArmed = false; }
                            if (bestKillFoe[ci] == ef)
                            {
                                next.DeadFoeMask |= 1 << ef;
                                next.PulledFoeMask |= 1 << ef;
                                if (ctx.CompostAmt > 0) next.Energy += ctx.CompostAmt;
                            }
                            else if (disl >= foeImpaledMy[ef])
                            {
                                next.PulledFoeMask |= 1 << ef;
                            }
                        }
                    }
                }
                else if (ctx.CompostAmt > 0 && bestKillFoe[ci] >= 0)
                {
                    int kf = bestKillFoe[ci];
                    if ((next.DeadFoeMask & (1 << kf)) == 0)
                    {
                        next.DeadFoeMask |= 1 << kf;
                        next.Energy += ctx.CompostAmt;
                        if ((next.PulledFoeMask & (1 << kf)) == 0 && foeImpaledMy[kf] > 0)
                        {
                            next.PulledFoeMask |= 1 << kf;
                            next.Arrows = Math.Min(ctx.ArrowSlots, next.Arrows + foeImpaledMy[kf]);
                            if (next.YahArmed) { next.Energy += ctx.YahAmt; next.YahArmed = false; }
                        }
                    }
                }

                ApplyPostPlayTriggersCalc6r5(ref next, in ctx, in c, paidE, fanBlkMod, forkBlkMod, 0, 0, 0, nHittable);
                if (nCh < Calc6r5MaxEnablers)
                {
                    childSt[nCh] = next;
                    childMin[nCh] = isSpecial ? minCounterIdx : ei + 1;
                    nCh++;
                }
            }
            for (int k = nCh - 1; k >= 0 && sp < 64; k--)
            {
                stackSt[sp] = childSt[k];
                stackDepth[sp] = depth + 1;
                stackMinIdx[sp] = childMin[k];
                sp++;
            }
        }

        if (bestBlk > blockReachable) blockReachable = bestBlk;
        if (bestLoss < lossMin) lossMin = bestLoss;
    }

    private int SolveCalc6r5FoeDamage(
        Player player,
        Creature enemy,
        int targetFoeIdx,
        int nCand,
        int nFoe,
        int nHittable,
        int energy,
        int stars,
        int arrows,
        in CalcLimits limits,
        in CalcOnceDmgInfo onceDmg,
        int pbLiveAmt,
        int chemXBonus,
        int eotPassiveDmgF,
        int eBlock,
        int hardenedShellRemF,
        ReadOnlySpan<int> foeHpSpan,
        ReadOnlySpan<int> foeBlockSpan,
        ReadOnlySpan<bool> foeCanDie,
        ReadOnlySpan<bool> foeGuarded,
        ReadOnlySpan<bool> foeDeathGuarded,
        ReadOnlySpan<int> foeSlippery,
        in Calc6r5Context ctx,
        ReadOnlySpan<int> foeImpaledMy,
        ReadOnlySpan<int> foeImpaledHitCounter,
        ReadOnlySpan<bool> foeImpaledAny,
        ReadOnlySpan<Calc6r5CardInfo> cardInfo)
    {
        if (!ctx.HasDmgFeature || limits.MaxCards <= 0 || nCand <= 0)
        {
            return 0;
        }
        int nC = Math.Min(nCand, Calc6r5MaxHand);
        int letterDmgMod = ctx.HasLetterOpener
            ? CalcPotionHitDamage(player, enemy, ctx.LetterDmg, ValueProp.Unpowered, out _)
            : 0;
        int kusariDmgMod = (ctx.HasKusarigama && nHittable == 1)
            ? CalcPotionHitDamage(player, enemy, ctx.KusariDmg, ValueProp.Unpowered, out _)
            : 0;
        int panacheDmgMod = (ctx.PanacheAmt > 0 && ctx.PanacheLeft > 0)
            ? CalcPotionHitDamage(player, enemy, ctx.PanacheAmt, ValueProp.Unpowered, out _)
            : 0;

        int skipG = onceDmg.SkipMask & (HookCache.OnceDmgSkipVigor | HookCache.OnceDmgSkipLethality | HookCache.OnceDmgSkipPenNib | HookCache.OnceDmgSkipGigantification);
        int skipA = onceDmg.SkipMask & (HookCache.OnceDmgSkipAim | HookCache.OnceDmgSkipQuietus);
        int skipS = pbLiveAmt > 0 ? HookCache.OnceDmgSkipPhantomBlades : 0;
        int skipAll = skipG | skipA | skipS;

        // Precompute per-card damage to target foe f (noOnce + once deltas + +1/+2 Str deltas)
        Span<bool> isPowerArr = stackalloc bool[nC];
        Span<bool> isEthArr = stackalloc bool[nC];
        Span<int> dmgNoOnce = stackalloc int[nC];
        Span<int> dmgOnceG = stackalloc int[nC];
        Span<int> dmgOnceA = stackalloc int[nC];
        Span<int> dmgOnceS = stackalloc int[nC];
        Span<int> dmgStr1Delta = stackalloc int[nC];
        Span<bool> isArrowCard = stackalloc bool[nC];
        Span<bool> isShivCard = stackalloc bool[nC];
        Span<int> xPerDmg = stackalloc int[nC];
        Span<int> compostKillOther = stackalloc int[nC];
        Span<int> epicBestFoe = stackalloc int[nC];
        Span<int> epicBestDislodge = stackalloc int[nC];

        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;

        for (int ci = 0; ci < nC; ci++)
        {
            ref CalcCard c = ref _calcCards[ci];
            CardModel? cm = c.Model;
            isPowerArr[ci] = cm != null && cm.Type == CardType.Power;
            isEthArr[ci] = cm != null && cm.Keywords.Contains(CardKeyword.Ethereal);
            dmgNoOnce[ci] = 0;
            dmgOnceG[ci] = 0;
            dmgOnceA[ci] = 0;
            dmgOnceS[ci] = 0;
            dmgStr1Delta[ci] = 0;
            isArrowCard[ci] = false;
            isShivCard[ci] = c.ShivKind == CalcShivKind.HandShiv;
            xPerDmg[ci] = 0;
            compostKillOther[ci] = -1;
            epicBestFoe[ci] = -1;
            epicBestDislodge[ci] = 0;
            if (cm == null) continue;

            bool targetsF = c.Tt == TargetType.AnyEnemy || c.Tt == TargetType.AllEnemies
                || (c.Tt == TargetType.RandomEnemy && nHittable == 1);
            if (targetsF && TryGetCardDamageSource(in c, player, enemy, out decimal rb, out ValueProp pr, out Creature? dlr, out bool isArr, out bool isOsty))
            {
                isArrowCard[ci] = isArr;
                int hits = Math.Max(1, c.Hits);
                int noO = CalcCardDmgWithSkip(player, enemy, cm, rb, pr, dlr, skipAll);
                if (c.IsX || c.IsStarX)
                {
                    xPerDmg[ci] = noO * c.ReplayMult;
                }
                else
                {
                    dmgNoOnce[ci] = noO * hits * c.ReplayMult;
                    if (onceDmg.GeneralLive)
                    {
                        int withG = CalcCardDmgWithSkip(player, enemy, cm, rb, pr, dlr, skipA | skipS);
                        dmgOnceG[ci] = Math.Max(0, (withG - noO) * hits);
                    }
                    if (isArr && onceDmg.ArrowLive)
                    {
                        int withA = CalcCardDmgWithSkip(player, enemy, cm, rb, pr, dlr, skipG | skipS);
                        dmgOnceA[ci] = Math.Max(0, (withA - noO) * hits);
                    }
                    if (isShivCard[ci] && pbLiveAmt > 0)
                    {
                        int withS = CalcCardDmgWithSkip(player, enemy, cm, rb, pr, dlr, skipG | skipA);
                        dmgOnceS[ci] = Math.Max(0, (withS - noO) * hits);
                    }
                    if (ctx.HasShuriken && !isOsty && IsPoweredMoveProps(pr))
                    {
                        int dPlus1 = CalcCardDmgWithSkip(player, enemy, cm, rb + 1m, pr, dlr, skipAll);
                        dmgStr1Delta[ci] = Math.Max(0, (dPlus1 - noO) * hits * c.ReplayMult);
                    }
                }
            }

            // Compost kill on another foe f2 != targetFoeIdx, and EpicRetrieval dislodge on any foe
            if ((cardInfo[ci].IsEpicRetrieval || (ctx.CompostAmt > 0 && c.IsAttack)) && !c.IsX && !c.IsStarX)
            {
                for (int f2 = 0; f2 < nFoe && f2 < 16; f2++)
                {
                    int er = _calcFoes[f2];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei2 = er - allyCount;
                    if (ei2 < 0 || ei2 >= enemies.Count) continue;
                    Creature en2 = enemies[ei2];
                    int ehp2 = foeHpSpan[f2];
                    int eblk2 = foeBlockSpan[f2];
                    bool canKill2 = ehp2 >= 0 && foeCanDie[f2] && !foeGuarded[f2] && !foeDeathGuarded[f2] && foeSlippery[f2] == 0;
                    int d2 = 0;
                    if (TryGetCardDamageSource(in c, player, en2, out decimal rb2, out ValueProp pr2, out Creature? dlr2, out _, out _))
                    {
                        d2 = CalcCardDmgWithSkip(player, en2, cm, rb2, pr2, dlr2, skipAll) * Math.Max(1, c.Hits) * c.ReplayMult;
                    }
                    bool kills2 = canKill2 && d2 >= ehp2 + eblk2;
                    if (kills2 && f2 != targetFoeIdx && compostKillOther[ci] < 0)
                    {
                        compostKillOther[ci] = f2;
                    }
                    if (cardInfo[ci].IsEpicRetrieval && foeImpaledMy[f2] > 0)
                    {
                        int disl = kills2 ? foeImpaledMy[f2] : (foeImpaledHitCounter[f2] == 1 ? 1 : 0);
                        // Prefer targetFoeIdx on ties so EpicRetrieval deals its own damage to targetFoeIdx!
                        if (disl > epicBestDislodge[ci] || (disl > 0 && disl == epicBestDislodge[ci] && f2 == targetFoeIdx))
                        {
                            epicBestDislodge[ci] = disl;
                            epicBestFoe[ci] = f2;
                        }
                    }
                }
            }
        }

        // Select up to Calc6r5MaxEnablers deterministic Phase-1 enabler candidates
        Span<int> enablers = stackalloc int[Calc6r5MaxEnablers];
        Span<int> enabScore = stackalloc int[Calc6r5MaxEnablers];
        int nEnab = 0;
        for (int ci = 0; ci < nC; ci++)
        {
            ref CalcCard c = ref _calcCards[ci];
            if (c.IsX || c.IsStarX) continue;
            if (c.IsSkill && limits.MaxSkills <= 0) continue;
            if (c.IsBound && limits.MaxBound <= 0) continue;
            int sc = 0;
            if (cardInfo[ci].IsPullArrow && ctx.AnyFoeImpaledMy) sc = 10000 - c.Cost * 100;
            else if (cardInfo[ci].IsEpicRetrieval && epicBestDislodge[ci] > 0) sc = 9500 + epicBestDislodge[ci] * 200 - c.Cost * 100;
            else if (cardInfo[ci].IsJoy) sc = 9000 + cardInfo[ci].EnergyGain * 200 - c.Cost * 100;
            else if (cardInfo[ci].IsBowSmack && ctx.AnyFoeImpaledAny) sc = 8500 - c.Cost * 100;
            else if (cardInfo[ci].IsEncore) sc = 8000 - c.Cost * 100;
            else if (ctx.CompostAmt > 0 && compostKillOther[ci] >= 0) sc = 7500 - c.Cost * 100;
            else if ((ctx.HasShuriken || ctx.HasNunchaku || (ctx.HasKusarigama && nHittable == 1)) && c.IsAttack)
                sc = 5000 - c.Cost * 200 - c.Star * 100 + dmgNoOnce[ci];
            else if (ctx.HasLetterOpener && c.IsSkill)
                sc = 4500 - c.Cost * 200 - c.Star * 100 + dmgNoOnce[ci];
            else if (ctx.HasScarfFuture || ctx.OrbitAmt > 0 || (ctx.PanacheAmt > 0 && ctx.PanacheLeft > 0))
                sc = 3000 - c.Cost * 200 - c.Star * 100 + dmgNoOnce[ci];
            if (sc <= 0) continue;

            int posIdx = nEnab;
            if (nEnab < Calc6r5MaxEnablers) nEnab++;
            else if (sc <= enabScore[nEnab - 1]) continue;
            else posIdx = nEnab - 1;
            while (posIdx > 0 && sc > enabScore[posIdx - 1])
            {
                enablers[posIdx] = enablers[posIdx - 1];
                enabScore[posIdx] = enabScore[posIdx - 1];
                posIdx--;
            }
            enablers[posIdx] = ci;
            enabScore[posIdx] = sc;
        }

        int bestTotalDmg = 0;
        int statesVisited = 0;
        Span<Calc6r5State> stackSt = stackalloc Calc6r5State[64];
        Span<int> stackDepth = stackalloc int[64];
        Span<int> stackMinIdx = stackalloc int[64];
        Span<Calc6r5State> childSt = stackalloc Calc6r5State[Calc6r5MaxEnablers];
        Span<int> childMin = stackalloc int[Calc6r5MaxEnablers];

        Span<int> rIdx = stackalloc int[Math.Max(1, nC)];
        Span<int> rDmg = stackalloc int[Math.Max(1, nC)];
        Span<int> rCost = stackalloc int[Math.Max(1, nC)];
        Span<int> rStar = stackalloc int[Math.Max(1, nC)];
        Span<bool> rAtk = stackalloc bool[Math.Max(1, nC)];
        Span<bool> rSkl = stackalloc bool[Math.Max(1, nC)];
        Span<bool> rArr = stackalloc bool[Math.Max(1, nC)];
        Span<bool> rBnd = stackalloc bool[Math.Max(1, nC)];
        Span<bool> rX = stackalloc bool[Math.Max(1, nC)];
        Span<bool> rStarX = stackalloc bool[Math.Max(1, nC)];
        Span<int> rFm = stackalloc int[Math.Max(1, nC)];
        Span<int> dpDmgBuf = stackalloc int[Calc6r5MaxEnergyDp];

        stackSt[0] = new Calc6r5State
        {
            Energy = energy,
            Stars = stars,
            Arrows = arrows,
            RemCards = limits.MaxCards,
            RemSkills = limits.MaxSkills,
            RemBound = limits.MaxBound,
            FreeAnyBoth = limits.FreeAnyBoth,
            FreeAnyEng = limits.FreeAnyEng,
            FreeAtk = limits.FreeAtk,
            FreeSkl = limits.FreeSkl,
            FreePwr = limits.FreePwr,
            FreeEth = limits.FreeEth,
            YahArmed = ctx.YahArmed,
            ScarfPlayed = ctx.ScarfPlayed,
            OrbitSpent = ctx.OrbitSpent,
            OrbitTrigs = ctx.OrbitTrigs,
            NunchakuCnt = ctx.NunchakuCnt,
            LetterCnt = ctx.LetterCnt,
            ShurikenCnt = ctx.ShurikenCnt,
            KusariCnt = ctx.KusariCnt,
            PanacheLeft = ctx.PanacheLeft,
        };
        stackDepth[0] = 0;
        stackMinIdx[0] = 0;
        int sp = 1;

        while (sp > 0 && statesVisited < Calc6r5MaxStates)
        {
            sp--;
            Calc6r5State st = stackSt[sp];
            int depth = stackDepth[sp];
            int minCounterIdx = stackMinIdx[sp];
            statesVisited++;

            // EvaluateLeafDmg(in st):
            int nr = 0;
            for (int ci = 0; ci < nC; ci++)
            {
                if ((st.UsedMask & (1 << ci)) != 0) continue;
                ref CalcCard c = ref _calcCards[ci];
                if (c.IsSkill && st.RemSkills <= 0) continue;
                if (c.IsBound && st.RemBound <= 0) continue;
                if (c.UsesArrow && st.Arrows <= 0) continue;
                int d = (c.IsX || c.IsStarX)
                    ? xPerDmg[ci]
                    : dmgNoOnce[ci] + st.StrBonus * dmgStr1Delta[ci];
                if (d <= 0) continue;
                rIdx[nr] = ci;
                rDmg[nr] = d;
                rCost[nr] = c.Cost;
                rStar[nr] = c.Star;
                rAtk[nr] = c.IsAttack;
                rSkl[nr] = c.IsSkill;
                rArr[nr] = c.UsesArrow;
                rBnd[nr] = c.IsBound;
                rX[nr] = c.IsX;
                rStarX[nr] = c.IsStarX;
                rFm[nr] = c.FreeMask;
                nr++;
            }

            int remBest = 0;
            if (nr > 0 && st.RemCards > 0)
            {
                if (nr <= 8)
                {
                    int limMask = 1 << nr;
                    for (int m = 1; m < limMask; m++)
                    {
                        int cCnt = 0, sCnt = 0, aCnt = 0, bCnt = 0;
                        int needE = 0, needS = 0;
                        int fBoth = st.FreeAnyBoth, fEng = st.FreeAnyEng, fAtk = st.FreeAtk, fSkl = st.FreeSkl, fEth = st.FreeEth;
                        int maxCostFree = 0, maxStarFree = 0;
                        bool scarfCouldTrigger = ctx.HasScarfFuture && st.ScarfPlayed >= 0 && st.ScarfPlayed < 5;
                        int sumDmg = 0;
                        int extraAtk = 0, extraSkl = 0;
                        int bestG = 0, bestA = 0, bestS = 0;
                        int xIdx = -1, sxIdx = -1;
                        bool dupX = false;
                        for (int j = 0; j < nr; j++)
                        {
                            if ((m & (1 << j)) == 0) continue;
                            cCnt++;
                            if (rSkl[j]) { sCnt++; extraSkl++; }
                            if (rAtk[j]) extraAtk++;
                            if (rArr[j]) aCnt++;
                            if (rBnd[j]) bCnt++;
                            if (rX[j])
                            {
                                if (xIdx >= 0) { dupX = true; break; }
                                xIdx = j;
                                continue;
                            }
                            if (rStarX[j])
                            {
                                if (sxIdx >= 0) { dupX = true; break; }
                                sxIdx = j;
                                continue;
                            }
                            int pe = rCost[j], ps = rStar[j];
                            if ((fBoth > 0 || scarfCouldTrigger) && (pe > 0 || ps > 0) && pe + ps > maxCostFree + maxStarFree)
                            {
                                maxCostFree = pe;
                                maxStarFree = ps;
                            }
                            needE += pe;
                            needS += ps;
                            sumDmg += rDmg[j];
                            int ci = rIdx[j];
                            if (!st.OnceGenUsed && dmgOnceG[ci] > bestG) bestG = dmgOnceG[ci];
                            if (!st.OnceArrUsed && dmgOnceA[ci] > bestA) bestA = dmgOnceA[ci];
                            if (!st.OncePbUsed && dmgOnceS[ci] > bestS) bestS = dmgOnceS[ci];
                        }
                        if (dupX || cCnt > st.RemCards || sCnt > st.RemSkills || aCnt > st.Arrows || bCnt > st.RemBound)
                        {
                            continue;
                        }
                        if (scarfCouldTrigger && st.ScarfPlayed + cCnt >= 6)
                        {
                            fBoth++;
                        }
                        if (fBoth > 0 && (maxCostFree > 0 || maxStarFree > 0))
                        {
                            needE = Math.Max(0, needE - maxCostFree);
                            needS = Math.Max(0, needS - maxStarFree);
                        }
                        if (needE > st.Energy && (fEng > 0 || fAtk > 0 || fSkl > 0 || fEth > 0))
                        {
                            for (int j = 0; j < nr && needE > st.Energy; j++)
                            {
                                if ((m & (1 << j)) == 0 || rX[j] || rStarX[j] || rCost[j] <= 0) continue;
                                int fm = rFm[j];
                                if (rAtk[j] && fAtk > 0 && (fm & FreeBitAttack) != 0) { fAtk--; needE = Math.Max(0, needE - rCost[j]); }
                                else if (rSkl[j] && fSkl > 0 && (fm & FreeBitSkill) != 0) { fSkl--; needE = Math.Max(0, needE - rCost[j]); }
                                else if (fEth > 0 && (fm & FreeBitEthereal) != 0) { fEth--; needE = Math.Max(0, needE - rCost[j]); }
                                else if (fEng > 0 && (fm & FreeBitAnyEng) != 0) { fEng--; needE = Math.Max(0, needE - rCost[j]); }
                            }
                        }
                        if (needE > st.Energy || needS > st.Stars) continue;
                        if (xIdx >= 0)
                        {
                            int effX = Math.Max(0, st.Energy - needE) + chemXBonus;
                            sumDmg += effX * rDmg[xIdx];
                        }
                        if (sxIdx >= 0)
                        {
                            int effSx = Math.Max(0, st.Stars - needS) + chemXBonus;
                            sumDmg += effSx * rDmg[sxIdx];
                        }
                        sumDmg += bestG + bestA + bestS;
                        if (ctx.HasLetterOpener && extraSkl > 0)
                        {
                            sumDmg += ((st.LetterCnt + extraSkl) / 3) * letterDmgMod;
                        }
                        if (ctx.HasKusarigama && nHittable == 1 && extraAtk > 0)
                        {
                            sumDmg += ((st.KusariCnt + extraAtk) / 3) * kusariDmgMod;
                        }
                        if (ctx.PanacheAmt > 0 && st.PanacheLeft > 0 && cCnt >= st.PanacheLeft)
                        {
                            int trigs = 1 + (cCnt - st.PanacheLeft) / 5;
                            sumDmg += trigs * panacheDmgMod;
                        }
                        if (sumDmg > remBest) remBest = sumDmg;
                    }
                }
                else
                {
                    int maxE = Math.Min(Math.Max(0, st.Energy), Calc6r5MaxEnergyDp - 1);
                    Span<int> dp = dpDmgBuf[..(maxE + 1)];
                    dp.Clear();
                    for (int j = 0; j < nr; j++)
                    {
                        if (rX[j] || rStarX[j] || rStar[j] > st.Stars || rArr[j]) continue;
                        int cost = rCost[j];
                        if (cost > maxE) continue;
                        int d = rDmg[j];
                        for (int e = maxE; e >= cost; e--)
                        {
                            int cand = dp[e - cost] + d;
                            if (cand > dp[e]) dp[e] = cand;
                        }
                    }
                    remBest = dp[maxE];
                }
            }

            int total = st.PrefixDmg + remBest + eotPassiveDmgF;
            if (hardenedShellRemF != int.MaxValue)
            {
                total = Math.Min(total, eBlock + hardenedShellRemF);
            }
            if (total > bestTotalDmg) bestTotalDmg = total;

            if (depth >= Calc6r5MaxDepth || st.RemCards <= 0) continue;

            int nCh = 0;
            for (int ei = 0; ei < nEnab; ei++)
            {
                int ci = enablers[ei];
                if ((st.UsedMask & (1 << ci)) != 0) continue;
                bool isSpecial = cardInfo[ci].IsPullArrow || cardInfo[ci].IsEpicRetrieval
                    || cardInfo[ci].IsBowSmack || cardInfo[ci].IsJoy || cardInfo[ci].IsEncore
                    || (ctx.CompostAmt > 0 && compostKillOther[ci] >= 0);
                if (!isSpecial && ei < minCounterIdx) continue;

                Calc6r5State next = st;
                ref CalcCard c = ref _calcCards[ci];
                if (!TryPayCardInCalc6r5(ref next, in c, isPowerArr[ci], isEthArr[ci], out int paidE))
                {
                    continue;
                }
                next.UsedMask |= 1 << ci;

                bool hitsTargetF = true;
                if (cardInfo[ci].IsEpicRetrieval && epicBestFoe[ci] >= 0)
                {
                    int ef = epicBestFoe[ci];
                    hitsTargetF = (ef == targetFoeIdx);
                    if ((next.DeadFoeMask & (1 << ef)) == 0 && (next.PulledFoeMask & (1 << ef)) == 0)
                    {
                        int disl = epicBestDislodge[ci];
                        if (disl > 0)
                        {
                            next.Arrows = Math.Min(ctx.ArrowSlots, next.Arrows + disl);
                            next.Energy += disl * cardInfo[ci].EnergyGain;
                            if (next.YahArmed) { next.Energy += ctx.YahAmt; next.YahArmed = false; }
                            if (ef != targetFoeIdx && compostKillOther[ci] == ef)
                            {
                                next.DeadFoeMask |= 1 << ef;
                                next.PulledFoeMask |= 1 << ef;
                                if (ctx.CompostAmt > 0) next.Energy += ctx.CompostAmt;
                            }
                            else if (disl >= foeImpaledMy[ef])
                            {
                                next.PulledFoeMask |= 1 << ef;
                            }
                        }
                    }
                }
                else if (ctx.CompostAmt > 0 && compostKillOther[ci] >= 0 && c.Tt == TargetType.AnyEnemy)
                {
                    int kf = compostKillOther[ci];
                    if ((next.DeadFoeMask & (1 << kf)) == 0)
                    {
                        hitsTargetF = false;
                        next.DeadFoeMask |= 1 << kf;
                        next.Energy += ctx.CompostAmt;
                        if ((next.PulledFoeMask & (1 << kf)) == 0 && foeImpaledMy[kf] > 0)
                        {
                            next.PulledFoeMask |= 1 << kf;
                            next.Arrows = Math.Min(ctx.ArrowSlots, next.Arrows + foeImpaledMy[kf]);
                            if (next.YahArmed) { next.Energy += ctx.YahAmt; next.YahArmed = false; }
                        }
                    }
                }
                else if (cardInfo[ci].IsJoy)
                {
                    next.Energy += cardInfo[ci].EnergyGain * c.ReplayMult;
                }
                else if (cardInfo[ci].IsEncore)
                {
                    next.Energy += cardInfo[ci].EnergyGain * c.ReplayMult;
                    next.RemCards = Math.Min(next.RemCards, cardInfo[ci].EncoreCap);
                }
                else if (cardInfo[ci].IsBowSmack && ctx.AnyFoeImpaledAny)
                {
                    bool targetImp = foeImpaledAny[targetFoeIdx] && (next.PulledFoeMask & (1 << targetFoeIdx)) == 0;
                    if (targetImp)
                    {
                        next.Energy += cardInfo[ci].EnergyGain * c.ReplayMult;
                    }
                    else
                    {
                        for (int f2 = 0; f2 < nFoe && f2 < 16; f2++)
                        {
                            if (foeImpaledAny[f2] && (next.DeadFoeMask & (1 << f2)) == 0 && (next.PulledFoeMask & (1 << f2)) == 0)
                            {
                                hitsTargetF = false;
                                next.Energy += cardInfo[ci].EnergyGain * c.ReplayMult;
                                break;
                            }
                        }
                    }
                }
                else if (cardInfo[ci].IsPullArrow)
                {
                    int bestF = -1, bestPull = 0;
                    for (int f2 = 0; f2 < nFoe && f2 < 16; f2++)
                    {
                        if ((next.DeadFoeMask & (1 << f2)) != 0 || (next.PulledFoeMask & (1 << f2)) != 0) continue;
                        if (foeImpaledMy[f2] > bestPull) { bestPull = foeImpaledMy[f2]; bestF = f2; }
                    }
                    if (bestF >= 0)
                    {
                        next.PulledFoeMask |= 1 << bestF;
                        next.Arrows = Math.Min(ctx.ArrowSlots, next.Arrows + bestPull);
                        if (next.YahArmed) { next.Energy += ctx.YahAmt; next.YahArmed = false; }
                    }
                }

                if (hitsTargetF && dmgNoOnce[ci] > 0)
                {
                    int addD = dmgNoOnce[ci] + st.StrBonus * dmgStr1Delta[ci];
                    if (!next.OnceGenUsed && dmgOnceG[ci] > 0) { addD += dmgOnceG[ci]; next.OnceGenUsed = true; }
                    if (!next.OnceArrUsed && dmgOnceA[ci] > 0) { addD += dmgOnceA[ci]; next.OnceArrUsed = true; }
                    if (!next.OncePbUsed && dmgOnceS[ci] > 0) { addD += dmgOnceS[ci]; next.OncePbUsed = true; }
                    next.PrefixDmg += addD;
                }
                else if (c.IsAttack)
                {
                    if (onceDmg.GeneralLive) next.OnceGenUsed = true;
                    if (isArrowCard[ci] && onceDmg.ArrowLive) next.OnceArrUsed = true;
                    if (isShivCard[ci] && pbLiveAmt > 0) next.OncePbUsed = true;
                }

                ApplyPostPlayTriggersCalc6r5(ref next, in ctx, in c, paidE, 0, 0, letterDmgMod, kusariDmgMod, panacheDmgMod, nHittable);
                if (nCh < Calc6r5MaxEnablers)
                {
                    childSt[nCh] = next;
                    childMin[nCh] = isSpecial ? minCounterIdx : ei + 1;
                    nCh++;
                }
            }
            for (int k = nCh - 1; k >= 0 && sp < 64; k--)
            {
                stackSt[sp] = childSt[k];
                stackDepth[sp] = depth + 1;
                stackMinIdx[sp] = childMin[k];
                sp++;
            }
        }
        return bestTotalDmg;
    }

    // =====================================================================================================
    //  Calc6r5 POT_CALC (Table 27) Extensions — ZERO hidden RNG / draw-order leaks
    // =====================================================================================================

    private static bool IsPotCardPlayable(CardModel c, int arrows, bool ostyMissing, in CalcLimits lim, out bool isAttack, out bool isSkill, out bool usesArrow)
    {
        isAttack = c.Type == CardType.Attack;
        isSkill = c.Type == CardType.Skill;
        usesArrow = false;
        if (c.Type is not (CardType.Attack or CardType.Skill or CardType.Power)) return false;
        if (c.Keywords.Contains(CardKeyword.Unplayable)) return false;
        if (c.EnergyCost.Canonical < 0) return false;
        if (isSkill && lim.MaxSkills <= 0) return false;
        if (c.Affliction is Bound && lim.MaxBound <= 0) return false;
        bool isOstyAtk = false;
        foreach (CardTag tag in c.Tags)
        {
            if (tag == CardTag.Shoot) usesArrow = true;
            else if (tag == CardTag.OstyAttack) isOstyAtk = true;
        }
        if (usesArrow && arrows <= 0) return false;
        if (ostyMissing && (isOstyAtk || c is Sacrifice)) return false;
        return true;
    }

    private int EvalPotCardBlock(Player player, CardModel c, int playsCount, int extraDex)
    {
        if (!c.GainsBlock || c.EnergyCost.CostsX || c.HasStarCostX) return 0;
        if (c.TargetType is TargetType.AnyAlly or TargetType.AllAllies or TargetType.AnyPlayer) return 0;
        if (c is SecondWind || c is EscapePlan) return 0;
        if (_calc5OstyMissing && c is Sacrifice) return 0;

        decimal rawOwn = 0m;
        ValueProp ownProps = default;
        bool hasOwn = false;
        if (c.DynamicVars.TryGetValue("CalculatedBlock", out DynamicVar? cbv) && cbv is CalculatedBlockVar cb)
        {
            rawOwn = cb.Calculate(null);
            ownProps = cb.Props;
            hasOwn = true;
        }
        else if (c.DynamicVars.TryGetValue("Block", out DynamicVar? bv0) && bv0 is BlockVar bv)
        {
            rawOwn = bv.BaseValue;
            ownProps = bv.Props;
            hasOwn = true;
        }
        if (!hasOwn) return 0;
        decimal adj = (extraDex > 0 && ownProps.IsPoweredCardOrMonsterMoveBlock()) ? rawOwn + extraDex : rawOwn;
        int blk = (int)Math.Max(0m, _hooks.ModifyBlock(_cs!, player.Creature, adj, ownProps, c, null));
        int gains = (c is ChoLimbs || (c is ChoFirm && _calc5Arrows > 0)) ? 2 : 1;
        return blk * gains * playsCount;
    }

    private bool TryEvalPotCardHitDmg(
        Player player,
        Creature enemy,
        CardModel c,
        int extraStr,
        int extraAim,
        int skipMask,
        out int perHitDmg,
        out int hits,
        out bool isArrow)
    {
        perHitDmg = 0;
        hits = 1;
        isArrow = false;
        if (c.TargetType is not (TargetType.AnyEnemy or TargetType.AllEnemies or TargetType.RandomEnemy)) return false;
        if (c.TargetType == TargetType.RandomEnemy && _calc5NHittable != 1) return false;
        if (_calc5OstyMissing && c is Sacrifice) return false;
        if (c is PactsEnd && (player.PlayerCombatState?.ExhaustPile.Cards.Count ?? 0) < GetCardIntVar(c, "Cards", 1)) return false;

        decimal rawBase = 0m;
        ValueProp props = default;
        Creature? dealer = player.Creature;
        bool isOsty = false;
        bool found = false;
        if (c.DynamicVars.TryGetValue("CalculatedDamage", out DynamicVar? cdv0) && cdv0 is CalculatedDamageVar cdv)
        {
            rawBase = cdv.Calculate(enemy);
            props = cdv.Props;
            isOsty = cdv.IsFromOsty;
            dealer = isOsty ? player.Osty : player.Creature;
            isArrow = props.HasFlag(ValueProp.FromArrow);
            found = true;
        }
        else if (c.DynamicVars.TryGetValue("Damage", out DynamicVar? dv0) && dv0 is DamageVar dv)
        {
            rawBase = dv.BaseValue;
            props = dv.Props;
            isArrow = props.HasFlag(ValueProp.FromArrow);
            found = true;
        }
        else if (c.DynamicVars.TryGetValue("OstyDamage", out DynamicVar? odv0) && odv0 is OstyDamageVar odv)
        {
            rawBase = odv.BaseValue;
            props = odv.Props;
            isOsty = true;
            dealer = player.Osty;
            isArrow = props.HasFlag(ValueProp.FromArrow);
            found = true;
        }
        if (!found || (isOsty && _calc5OstyMissing)) return false;

        decimal adjBase = rawBase;
        if (extraStr > 0 && !isOsty && IsPoweredMoveProps(props))
        {
            adjBase += extraStr;
        }
        if (extraAim > 0 && isArrow)
        {
            int aimMult = c is HeavyShot ? Math.Max(1, GetCardIntVar(c, "AimMultiplier", 3)) : 1;
            adjBase += extraAim * aimMult;
        }
        perHitDmg = CalcCardDmgWithSkip(player, enemy, c, adjBase, props, dealer, skipMask);

        if (TryReadUnprintedHits(c, out int uh))
        {
            hits = Math.Max(1, uh);
        }
        else if (c is WahBlast)
        {
            hits = (_calc5MelodyBits & 6) != 0 ? 2 : 1;
            if (hits > 1 && _calc5ThumbscrewCount > 0) hits += _calc5ThumbscrewCount;
        }
        else
        {
            hits = 1;
        }
        return perHitDmg > 0;
    }

    private void EvalPotFoeImpact(
        int f,
        int er,
        Creature enemy,
        int extraTot,
        int extraHp,
        int nLivingFoes,
        bool allReqCanEnd,
        bool usePrimaryRule,
        int reqTotalFoes,
        int baseReqKills,
        int baseReqPassiveKills,
        ReadOnlySpan<bool> foeIsSecondary,
        ReadOnlySpan<bool> foeIsAdaptable,
        ReadOnlySpan<bool> foeStopsCombatEnd,
        out bool canDie,
        out bool prevKill,
        out bool enables,
        out bool enablesWinsCombat)
    {
        int ehp = _w.Get(T.Creatures, er, CreatureC.Hp);
        canDie = ehp >= 0 && !IsFoeDeathOrUnmodeledGuarded(enemy, allowAdaptable: true) && Hook.ShouldDie(_run, _cs, enemy, out _);
        prevKill = _calc5FoeKillBeforeAct[f]
            || (foeIsAdaptable[f] && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f]));
        enables = canDie && !prevKill && extraHp > 0
            && (extraHp + _calc5FoeHpDmgReachable[f] + _calc5FoePostSlipPoison[f]) >= ehp;
        enablesWinsCombat = false;
        if (allReqCanEnd && reqTotalFoes > 0 && enables)
        {
            bool reqF = !usePrimaryRule || !foeIsSecondary[f];
            bool alreadyReq = _calc5FoeKillBeforeAct[f];
            int reqWithEn = baseReqKills + (reqF && !alreadyReq ? 1 : 0);
            enablesWinsCombat = reqWithEn >= reqTotalFoes;
        }
    }

    private void CalcPotDmgForCardOnFoe(
        Player player,
        Creature enemy,
        int f,
        CardModel c,
        int playsCount,
        int extraStr,
        int extraAim,
        int skipMask,
        out int totDmg,
        out int hpDmg)
    {
        totDmg = 0;
        hpDmg = 0;
        if (!TryEvalPotCardHitDmg(player, enemy, c, extraStr, extraAim, skipMask, out int perHit, out int hits, out _))
        {
            return;
        }
        int totalHits = Math.Max(1, hits) * playsCount;
        int eBlock = Math.Max(0, _calc5FoeBlock[f]);
        int remBlock = Math.Max(0, eBlock - _calc5FoeDmgReachable[f]);
        int slip = _calc5FoeSlippery[f];
        if (slip > 0)
        {
            int nH = Math.Min(totalHits, 32);
            Span<int> hBuf = stackalloc int[nH];
            for (int i = 0; i < nH; i++) hBuf[i] = perHit;
            SimulateSlipperyFixedOrder(hBuf, remBlock, slip, out totDmg, out hpDmg, out _);
        }
        else
        {
            totDmg = perHit * totalHits;
            hpDmg = Math.Max(0, totDmg - remBlock);
        }
        int hs = _calc5FoeHardenedShell[f];
        if (hs != int.MaxValue)
        {
            totDmg = Math.Min(totDmg, eBlock + hs);
            hpDmg = Math.Min(hpDmg, Math.Max(0, hs - _calc5FoeHpDmgReachable[f]));
        }
    }

    private void ApplyCalc6r5PotChoiceOutcome(
        int bestBlk, int bestOffSingle, int bestOffAoe, int bestOffTarget,
        bool offLethal, bool offKillsAtk, bool offWinsAll, int offKillsCount,
        int nLivingFoes, ReadOnlySpan<int> foeRows, int curBlock, int baseBlockReach, int baseMidTurnBlock, int baseEndBlock,
        bool allReqCanEnd, bool anySecondaryAttacking,
        ref int dmgSingle, ref int dmgAoe, ref int bestTargetRow, ref int blockGain,
        ref int hpLossMinWithPot, ref bool lethalEnabling, ref bool killsAttacker,
        ref bool potKillsAllRequired, ref int foeKillsWithPot)
    {
        if (bestBlk > blockGain) blockGain = bestBlk;
        if (bestOffSingle > dmgSingle)
        {
            dmgSingle = bestOffSingle;
            dmgAoe = Math.Max(bestOffSingle, bestOffAoe);
            bestTargetRow = bestOffTarget;
        }
        if (offLethal) lethalEnabling = true;
        if (offKillsAtk) killsAttacker = true;
        if (offKillsCount > foeKillsWithPot) foeKillsWithPot = Math.Min(nLivingFoes, offKillsCount);
        if (offWinsAll)
        {
            potKillsAllRequired = true;
            foeKillsWithPot = nLivingFoes;
            if (anySecondaryAttacking) killsAttacker = true;
        }
        if (bestBlk > 0)
        {
            int newEot = baseEndBlock;
            if (curBlock == 0 && baseBlockReach == 0 && (_calc5Orichalcum || _calc5FakeOrichalcum))
            {
                int oriLoss = (_calc5Orichalcum ? _cOrichalcumBlock : 0) + (_calc5FakeOrichalcum ? _cFakeOrichalcumBlock : 0);
                if (_calc5ShadowmeldAmt > 0) oriLoss = ApplyShadowmeld(oriLoss, _calc5ShadowmeldAmt);
                newEot = Math.Max(0, newEot - oriLoss);
            }
            int lossBlk = SimCalc5Loss(baseMidTurnBlock + bestBlk, newEot, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                _calc5SkipEnemyTurn, default, default, 0, default);
            if (lossBlk < hpLossMinWithPot) hpLossMinWithPot = lossBlk;
        }
        if (offWinsAll && allReqCanEnd && nLivingFoes > 0)
        {
            Span<bool> allDead = stackalloc bool[nLivingFoes];
            Span<int> expHits = stackalloc int[nLivingFoes];
            int nExp = 0;
            for (int f = 0; f < nLivingFoes; f++)
            {
                allDead[f] = true;
                if (_calc5FoeExplosive[f] > 0) expHits[nExp++] = _calc5FoeExplosive[f];
            }
            int lossKill = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                _calc5SkipEnemyTurn, default, allDead, 0, expHits[..nExp]);
            if (lossKill < hpLossMinWithPot) hpLossMinWithPot = lossKill;
        }
        else if (offLethal && offKillsAtk && bestOffTarget >= 0 && nLivingFoes > 0)
        {
            int kf = -1;
            for (int f = 0; f < nLivingFoes; f++)
            {
                if (foeRows[f] == bestOffTarget) { kf = f; break; }
            }
            if (kf >= 0)
            {
                Span<bool> oneDead = stackalloc bool[nLivingFoes];
                oneDead.Clear();
                oneDead[kf] = true;
                Span<int> expH = stackalloc int[1];
                int nExp = 0;
                if (_calc5FoeExplosive[kf] > 0) expH[nExp++] = _calc5FoeExplosive[kf];
                int lossOne = SimCalc5Loss(curBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                    _calc5SkipEnemyTurn, default, oneDead, 0, expH[..nExp]);
                if (lossOne < hpLossMinWithPot) hpLossMinWithPot = lossOne;
            }
        }
    }

    private void Calc6r5EvalCardChoicePotion(
        Player player,
        PlayerCombatState pcs,
        int seat,
        PotionModel pot,
        int nLivingFoes,
        ReadOnlySpan<int> foeRows,
        int baseMidTurnBlock,
        int baseEndBlock,
        int baseBlockReach,
        int curBlock,
        int baseLossMin,
        int baseFoeKills,
        int baseReqKills,
        int baseReqPassiveKills,
        int reqTotalFoes,
        bool allReqCanEnd,
        bool usePrimaryRule,
        bool anySecondaryAttacking,
        ReadOnlySpan<bool> foeIsSecondary,
        ReadOnlySpan<bool> foeIsAdaptable,
        ReadOnlySpan<bool> foeStopsCombatEnd,
        int strGain,
        int dexGain,
        int handFree,
        ref int bestTargetRow,
        ref int dmgSingle,
        ref int dmgAoe,
        ref int blockGain,
        ref int auxAmt,
        ref int hpLossMinWithPot,
        ref int foeKillsWithPot,
        ref bool lethalEnabling,
        ref bool killsAttacker,
        ref bool potKillsAllRequired)
    {
        if (!_calc5HasCombat || !_calc5PlayerSide || _calc5Limits.MaxCards <= 0)
        {
            return;
        }
        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;
        IReadOnlyList<CardModel> hand = pcs.Hand.Cards;

        if (pot is Duplicator || pot is LiquidMemories)
        {
            bool isDup = pot is Duplicator;
            IReadOnlyList<CardModel> pool = isDup ? hand : pcs.DiscardPile.Cards;
            if (!isDup)
            {
                auxAmt = Math.Min(pool.Count, 99);
                if (handFree <= 0 || pool.Count == 0) return;
            }

            int bestBlk = 0;
            int bestOffScore = -1;
            int bestOffSingle = 0, bestOffAoe = 0, bestOffTarget = -1, bestOffKills = baseFoeKills;
            bool bestOffLethal = false, bestOffKillsAtk = false, bestOffWinsAll = false;

            for (int i = 0; i < pool.Count; i++)
            {
                CardModel c = pool[i];
                if (c.EnergyCost.CostsX || c.HasStarCostX) continue;
                if (!IsPotCardPlayable(c, _calc5Arrows, _calc5OstyMissing, in _calc5Limits, out _, out _, out _)) continue;
                int starCost = Math.Max(0, c.CurrentStarCost);
                if (isDup)
                {
                    int eCost = Math.Max(0, _hooks.EnergyCost(c));
                    if (eCost > _calc5Energy && !_calc5Limits.HasFreeWaivers) continue;
                    if (starCost > _calc5Stars && _calc5Limits.FreeAnyBoth <= 0) continue;
                }
                else
                {
                    // LiquidMemories makes card 0 energy cost this turn; star cost still applies.
                    if (starCost > _calc5Stars) continue;
                }
                int plays = isDup ? 1 : (1 + Math.Max(0, c.GetEnchantedReplayCount()));
                int skipM = isDup ? _calc5OnceDmgSkipMask : 0;

                int cBlk = EvalPotCardBlock(player, c, plays, dexGain);
                if (cBlk > bestBlk) bestBlk = cBlk;

                if (nLivingFoes > 0 && c.TargetType is TargetType.AnyEnemy or TargetType.AllEnemies or TargetType.RandomEnemy)
                {
                    if (c.TargetType == TargetType.AllEnemies)
                    {
                        int aoeSum = 0, maxS = 0, topRow = -1, killsNow = 0, reqEn = 0;
                        bool anyLethal = false, anyAtkKill = false;
                        for (int f = 0; f < nLivingFoes; f++)
                        {
                            int er = foeRows[f];
                            bool reqF = !usePrimaryRule || !foeIsSecondary[f];
                            if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1)
                            {
                                if (reqF && _calc5FoeKillBeforeAct[f]) reqEn++;
                                continue;
                            }
                            int ei = er - allyCount;
                            if (ei < 0 || ei >= enemies.Count) continue;
                            Creature enemy = enemies[ei];
                            CalcPotDmgForCardOnFoe(player, enemy, f, c, plays, strGain, 0, skipM, out int tot, out int hpD);
                            aoeSum += tot;
                            if (tot > maxS) { maxS = tot; topRow = er; }
                            EvalPotFoeImpact(f, er, enemy, tot, hpD, nLivingFoes, allReqCanEnd, usePrimaryRule, reqTotalFoes,
                                baseReqKills, baseReqPassiveKills, foeIsSecondary, foeIsAdaptable, foeStopsCombatEnd,
                                out _, out bool prevK, out bool en, out _);
                            bool stopsEnd = foeStopsCombatEnd[f];
                            if (en || prevK)
                            {
                                if (!stopsEnd) killsNow++;
                                if (!prevK) anyLethal = true;
                            }
                            if (reqF && (en || _calc5FoeKillBeforeAct[f])) reqEn++;
                            if (en && _calc5FoeIncoming[f] > 0) anyAtkKill = true;
                        }
                        bool winsAll = allReqCanEnd && reqTotalFoes > 0 && anyLethal && reqEn >= reqTotalFoes;
                        int sc = (winsAll ? 2_000_000 : 0) + (anyAtkKill ? 500_000 : 0) + (anyLethal ? 200_000 : 0) + aoeSum;
                        if (aoeSum > 0 && sc > bestOffScore)
                        {
                            bestOffScore = sc;
                            bestOffSingle = maxS;
                            bestOffAoe = aoeSum;
                            bestOffTarget = topRow;
                            bestOffLethal = anyLethal;
                            bestOffKillsAtk = anyAtkKill;
                            bestOffWinsAll = winsAll;
                            bestOffKills = Math.Max(baseFoeKills, killsNow);
                        }
                    }
                    else if (c.TargetType == TargetType.AnyEnemy || (c.TargetType == TargetType.RandomEnemy && _calc5NHittable == 1))
                    {
                        for (int f = 0; f < nLivingFoes; f++)
                        {
                            int er = foeRows[f];
                            if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                            int ei = er - allyCount;
                            if (ei < 0 || ei >= enemies.Count) continue;
                            Creature enemy = enemies[ei];
                            CalcPotDmgForCardOnFoe(player, enemy, f, c, plays, strGain, 0, skipM, out int tot, out int hpD);
                            if (tot <= 0) continue;
                            EvalPotFoeImpact(f, er, enemy, tot, hpD, nLivingFoes, allReqCanEnd, usePrimaryRule, reqTotalFoes,
                                baseReqKills, baseReqPassiveKills, foeIsSecondary, foeIsAdaptable, foeStopsCombatEnd,
                                out _, out _, out bool en, out bool winsAll);
                            bool killsAtk = en && (_calc5FoeIncoming[f] > 0 || (winsAll && anySecondaryAttacking));
                            int sc = (winsAll ? 2_000_000 : 0) + (killsAtk ? 500_000 : 0) + (en ? 200_000 : 0) + tot;
                            if (sc > bestOffScore)
                            {
                                bestOffScore = sc;
                                bestOffSingle = tot;
                                bestOffAoe = tot;
                                bestOffTarget = er;
                                bestOffLethal = en;
                                bestOffKillsAtk = killsAtk;
                                bestOffWinsAll = winsAll;
                                bestOffKills = en && !foeStopsCombatEnd[f] ? Math.Min(nLivingFoes, baseFoeKills + 1) : baseFoeKills;
                            }
                        }
                    }
                }
            }
            ApplyCalc6r5PotChoiceOutcome(bestBlk, bestOffSingle, bestOffAoe, bestOffTarget, bestOffLethal, bestOffKillsAtk, bestOffWinsAll, bestOffKills,
                nLivingFoes, foeRows, curBlock, baseBlockReach, baseMidTurnBlock, baseEndBlock, allReqCanEnd, anySecondaryAttacking,
                ref dmgSingle, ref dmgAoe, ref bestTargetRow, ref blockGain, ref hpLossMinWithPot, ref lethalEnabling, ref killsAttacker, ref potKillsAllRequired, ref foeKillsWithPot);
            return;
        }

        if (pot is DropletOfPrecognition || pot is TouchOfInsanity)
        {
            bool isDroplet = pot is DropletOfPrecognition;
            int maxE = Math.Min(Math.Max(0, _calc5Energy), Calc6r5MaxEnergyDp - 1);

            // Build baseline hand block & per-foe attack knapsack DP[0..=maxE] (order-invariant!)
            Span<int> hBlkCost = stackalloc int[Calc6r5MaxHand];
            Span<int> hBlkVal = stackalloc int[Calc6r5MaxHand];
            int nHBlk = 0;
            int maxSavedCost = 0;
            int nH = Math.Min(hand.Count, Calc6r5MaxHand);
            Span<int> hCost = stackalloc int[nH];
            Span<bool> hPlayable = stackalloc bool[nH];
            for (int i = 0; i < nH; i++)
            {
                CardModel c = hand[i];
                hCost[i] = Math.Max(0, _hooks.EnergyCost(c));
                hPlayable[i] = !c.EnergyCost.CostsX && !c.HasStarCostX
                    && IsPotCardPlayable(c, _calc5Arrows, _calc5OstyMissing, in _calc5Limits, out _, out _, out _);
                if (!hPlayable[i]) continue;
                if (!isDroplet && hCost[i] > maxSavedCost) maxSavedCost = hCost[i];
                int blk = EvalPotCardBlock(player, c, 1 + Math.Max(0, c.GetEnchantedReplayCount()), dexGain);
                if (blk > 0 && Math.Max(0, c.CurrentStarCost) <= _calc5Stars)
                {
                    hBlkCost[nHBlk] = hCost[i];
                    hBlkVal[nHBlk] = blk;
                    nHBlk++;
                }
            }

            static int SolveSimpleDp(ReadOnlySpan<int> costs, ReadOnlySpan<int> vals, int cnt, int budget, int freeIdx)
            {
                int b = Math.Min(Math.Max(0, budget), Calc6r5MaxEnergyDp - 1);
                Span<int> dp = stackalloc int[b + 1];
                dp.Clear();
                for (int i = 0; i < cnt; i++)
                {
                    int co = (i == freeIdx) ? 0 : costs[i];
                    if (co > b) continue;
                    int va = vals[i];
                    for (int e = b; e >= co; e--)
                    {
                        int cand = dp[e - co] + va;
                        if (cand > dp[e]) dp[e] = cand;
                    }
                }
                return dp[b];
            }

            if (isDroplet)
            {
                List<CardModel> drawCards = (uint)seat < (uint)_calc6r5DrawCards.Length ? _calc6r5DrawCards[seat] : _calc6r5DrawCards[0];
                auxAmt = handFree > 0 ? Math.Min(drawCards.Count, 99) : 0;
                if (handFree <= 0 || drawCards.Count == 0) return;

                // Precompute hand DP table dpBlk[0..=maxE]
                Span<int> dpBlk = stackalloc int[maxE + 1];
                dpBlk.Clear();
                for (int i = 0; i < nHBlk; i++)
                {
                    int co = hBlkCost[i];
                    if (co > maxE) continue;
                    int va = hBlkVal[i];
                    for (int e = maxE; e >= co; e--)
                    {
                        int cand = dpBlk[e - co] + va;
                        if (cand > dpBlk[e]) dpBlk[e] = cand;
                    }
                }
                int baseHBlk = dpBlk[maxE];

                // Precompute hand attack DP table per hittable foe (flattened nLivingFoes * (maxE+1))
                int stride = maxE + 1;
                Span<int> dpAtk = stackalloc int[Math.Max(1, nLivingFoes * stride)];
                dpAtk.Clear();
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int off = f * stride;
                    for (int i = 0; i < nH; i++)
                    {
                        if (!hPlayable[i]) continue;
                        CardModel hc = hand[i];
                        if (Math.Max(0, hc.CurrentStarCost) > _calc5Stars) continue;
                        int co = hCost[i];
                        if (co > maxE) continue;
                        CalcPotDmgForCardOnFoe(player, enemy, f, hc, 1 + Math.Max(0, hc.GetEnchantedReplayCount()), strGain, 0, 0, out int d, out _);
                        if (d <= 0) continue;
                        for (int e = maxE; e >= co; e--)
                        {
                            int cand = dpAtk[off + e - co] + d;
                            if (cand > dpAtk[off + e]) dpAtk[off + e] = cand;
                        }
                    }
                }

                // STRICTLY ORDER-INVARIANT MAX over unordered drawCards multiset!
                int bestBlkGain = 0;
                int bestOffScore = -1;
                int bestOffSingle = 0, bestOffAoe = 0, bestOffTarget = -1, bestOffKills = baseFoeKills;
                bool bestOffLethal = false, bestOffKillsAtk = false, bestOffWinsAll = false;

                for (int i = 0; i < drawCards.Count; i++)
                {
                    CardModel dc = drawCards[i];
                    if (dc.EnergyCost.CostsX || dc.HasStarCostX) continue;
                    if (!IsPotCardPlayable(dc, _calc5Arrows, _calc5OstyMissing, in _calc5Limits, out _, out _, out _)) continue;
                    int co = Math.Max(0, dc.EnergyCost.GetWithModifiers(CostModifiers.Local));
                    int stC = Math.Max(0, dc.CurrentStarCost);
                    if (co > maxE || stC > _calc5Stars) continue;
                    int plays = 1 + Math.Max(0, dc.GetEnchantedReplayCount());
                    int cBlk = EvalPotCardBlock(player, dc, plays, dexGain);
                    if (cBlk > 0)
                    {
                        int gain = Math.Max(0, dpBlk[maxE - co] + cBlk - baseHBlk);
                        if (gain > bestBlkGain) bestBlkGain = gain;
                    }
                    if (nLivingFoes > 0 && dc.TargetType is TargetType.AnyEnemy or TargetType.AllEnemies or TargetType.RandomEnemy)
                    {
                        for (int f = 0; f < nLivingFoes; f++)
                        {
                            int er = foeRows[f];
                            if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                            int ei = er - allyCount;
                            if (ei < 0 || ei >= enemies.Count) continue;
                            Creature enemy = enemies[ei];
                            CalcPotDmgForCardOnFoe(player, enemy, f, dc, plays, strGain, 0, 0, out int tot, out int hpD);
                            if (tot <= 0) continue;
                            int off = f * stride;
                            int dmgGain = Math.Max(0, dpAtk[off + maxE - co] + tot - dpAtk[off + maxE]);
                            if (dmgGain <= 0) continue;
                            int hpGain = Math.Min(dmgGain, hpD);
                            EvalPotFoeImpact(f, er, enemy, dmgGain, hpGain, nLivingFoes, allReqCanEnd, usePrimaryRule, reqTotalFoes,
                                baseReqKills, baseReqPassiveKills, foeIsSecondary, foeIsAdaptable, foeStopsCombatEnd,
                                out _, out _, out bool en, out bool winsAll);
                            bool killsAtk = en && (_calc5FoeIncoming[f] > 0 || (winsAll && anySecondaryAttacking));
                            int sc = (winsAll ? 2_000_000 : 0) + (killsAtk ? 500_000 : 0) + (en ? 200_000 : 0) + dmgGain;
                            // Deterministic order-invariant tie-break: (sc, dmgGain, -er)
                            if (sc > bestOffScore || (sc == bestOffScore && er < bestOffTarget))
                            {
                                bestOffScore = sc;
                                bestOffSingle = dmgGain;
                                bestOffAoe = dmgGain;
                                bestOffTarget = er;
                                bestOffLethal = en;
                                bestOffKillsAtk = killsAtk;
                                bestOffWinsAll = winsAll;
                                bestOffKills = en && !foeStopsCombatEnd[f] ? Math.Min(nLivingFoes, baseFoeKills + 1) : baseFoeKills;
                            }
                        }
                    }
                }
                ApplyCalc6r5PotChoiceOutcome(bestBlkGain, bestOffSingle, bestOffAoe, bestOffTarget, bestOffLethal, bestOffKillsAtk, bestOffWinsAll, bestOffKills,
                    nLivingFoes, foeRows, curBlock, baseBlockReach, baseMidTurnBlock, baseEndBlock, allReqCanEnd, anySecondaryAttacking,
                    ref dmgSingle, ref dmgAoe, ref bestTargetRow, ref blockGain, ref hpLossMinWithPot, ref lethalEnabling, ref killsAttacker, ref potKillsAllRequired, ref foeKillsWithPot);
            }
            else
            {
                // TouchOfInsanity: choose a hand card -> cost 0 this combat
                auxAmt = maxSavedCost;
                if (maxSavedCost <= 0) return;

                int baseHBlk = SolveSimpleDp(hBlkCost, hBlkVal, nHBlk, maxE, -1);
                int bestBlkGain = 0;
                for (int i = 0; i < nHBlk; i++)
                {
                    if (hBlkCost[i] <= 0) continue;
                    int withFree = SolveSimpleDp(hBlkCost, hBlkVal, nHBlk, maxE, i);
                    int gain = Math.Max(0, withFree - baseHBlk);
                    if (gain > bestBlkGain) bestBlkGain = gain;
                }

                int bestOffScore = -1;
                int bestOffSingle = 0, bestOffAoe = 0, bestOffTarget = -1, bestOffKills = baseFoeKills;
                bool bestOffLethal = false, bestOffKillsAtk = false, bestOffWinsAll = false;

                Span<int> fCost = stackalloc int[Calc6r5MaxHand];
                Span<int> fDmg = stackalloc int[Calc6r5MaxHand];
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int nf = 0;
                    for (int i = 0; i < nH; i++)
                    {
                        if (!hPlayable[i]) continue;
                        CardModel hc = hand[i];
                        if (Math.Max(0, hc.CurrentStarCost) > _calc5Stars) continue;
                        CalcPotDmgForCardOnFoe(player, enemy, f, hc, 1 + Math.Max(0, hc.GetEnchantedReplayCount()), strGain, 0, 0, out int d, out _);
                        if (d <= 0) continue;
                        fCost[nf] = hCost[i];
                        fDmg[nf] = d;
                        nf++;
                    }
                    if (nf == 0) continue;
                    int baseF = SolveSimpleDp(fCost, fDmg, nf, maxE, -1);
                    int bestGainF = 0;
                    for (int i = 0; i < nf; i++)
                    {
                        if (fCost[i] <= 0) continue;
                        int wf = SolveSimpleDp(fCost, fDmg, nf, maxE, i);
                        int g = Math.Max(0, wf - baseF);
                        if (g > bestGainF) bestGainF = g;
                    }
                    if (bestGainF <= 0) continue;
                    EvalPotFoeImpact(f, er, enemy, bestGainF, bestGainF, nLivingFoes, allReqCanEnd, usePrimaryRule, reqTotalFoes,
                        baseReqKills, baseReqPassiveKills, foeIsSecondary, foeIsAdaptable, foeStopsCombatEnd,
                        out _, out _, out bool en, out bool winsAll);
                    bool killsAtk = en && (_calc5FoeIncoming[f] > 0 || (winsAll && anySecondaryAttacking));
                    int sc = (winsAll ? 2_000_000 : 0) + (killsAtk ? 500_000 : 0) + (en ? 200_000 : 0) + bestGainF;
                    if (sc > bestOffScore)
                    {
                        bestOffScore = sc;
                        bestOffSingle = bestGainF;
                        bestOffAoe = bestGainF;
                        bestOffTarget = er;
                        bestOffLethal = en;
                        bestOffKillsAtk = killsAtk;
                        bestOffWinsAll = winsAll;
                        bestOffKills = en && !foeStopsCombatEnd[f] ? Math.Min(nLivingFoes, baseFoeKills + 1) : baseFoeKills;
                    }
                }
                ApplyCalc6r5PotChoiceOutcome(bestBlkGain, bestOffSingle, bestOffAoe, bestOffTarget, bestOffLethal, bestOffKillsAtk, bestOffWinsAll, bestOffKills,
                    nLivingFoes, foeRows, curBlock, baseBlockReach, baseMidTurnBlock, baseEndBlock, allReqCanEnd, anySecondaryAttacking,
                    ref dmgSingle, ref dmgAoe, ref bestTargetRow, ref blockGain, ref hpLossMinWithPot, ref lethalEnabling, ref killsAttacker, ref potKillsAllRequired, ref foeKillsWithPot);
            }
        }
    }

    private int SolveCalc6r5HandFoeDmg(
        Player player,
        IReadOnlyList<CardModel> hand,
        int nH,
        ReadOnlySpan<bool> cOk,
        ReadOnlySpan<bool> cIsX,
        ReadOnlySpan<int> cCost,
        ReadOnlySpan<int> cPlays,
        int f,
        Creature enemy,
        int budget,
        int addStr,
        int addAim)
    {
        // Base 0/1 knapsack without 1-shot Aim bonus, plus optional single Arrow card boosted by addAim, plus optional single X-cost Attack.
        Span<int> dpNoAim = stackalloc int[budget + 1];
        Span<int> dpWithAim = stackalloc int[budget + 1];
        dpNoAim.Clear();
        dpWithAim.Clear();
        int bestXPer = 0;
        int bestXAimDelta = 0;
        for (int i = 0; i < nH; i++)
        {
            if (!cOk[i]) continue;
            CardModel c = hand[i];
            if (!TryEvalPotCardHitDmg(player, enemy, c, addStr, 0, 0, out int per0, out int hits, out bool isArr))
            {
                continue;
            }
            if (cIsX[i])
            {
                int xPer = per0 * cPlays[i];
                if (xPer > bestXPer)
                {
                    bestXPer = xPer;
                    if (addAim > 0 && isArr && TryEvalPotCardHitDmg(player, enemy, c, addStr, addAim, 0, out int perA, out _, out _))
                    {
                        bestXAimDelta = Math.Max(0, (perA - per0) * cPlays[i]);
                    }
                }
                continue;
            }
            int co = cCost[i];
            if (co > budget) continue;
            int tot0 = per0 * Math.Max(1, hits) * cPlays[i];
            int totA = tot0;
            if (addAim > 0 && isArr && TryEvalPotCardHitDmg(player, enemy, c, addStr, addAim, 0, out int perAim, out _, out _))
            {
                totA = tot0 + Math.Max(0, (perAim - per0) * Math.Max(1, hits)); // Aim applies once (1st play)
            }
            for (int e = budget; e >= co; e--)
            {
                int candA1 = dpWithAim[e - co] + tot0;
                int candA2 = dpNoAim[e - co] + totA;
                int bestA = Math.Max(candA1, candA2);
                if (bestA > dpWithAim[e]) dpWithAim[e] = bestA;
                int cand0 = dpNoAim[e - co] + tot0;
                if (cand0 > dpNoAim[e]) dpNoAim[e] = cand0;
            }
        }
        int best = Math.Max(dpNoAim[budget], dpWithAim[budget]);
        if (bestXPer > 0)
        {
            // Play remaining energy on X-cost attack (+ ChemX)
            for (int spent = 0; spent <= budget; spent++)
            {
                int effX = (budget - spent) + _calc5ChemXBonus;
                if (effX <= 0) continue;
                int xTot = effX * bestXPer;
                int cand1 = dpWithAim[spent] + xTot;
                int cand2 = dpNoAim[spent] + xTot + bestXAimDelta;
                if (cand1 > best) best = cand1;
                if (cand2 > best) best = cand2;
            }
        }
        int hs = _calc5FoeHardenedShell[f];
        if (hs != int.MaxValue)
        {
            best = Math.Min(best, Math.Max(0, _calc5FoeBlock[f]) + hs);
        }
        return best;
    }

    private void Calc6r5EvalPotBuffAttack(
        Player player,
        PlayerCombatState pcs,
        bool isDirectDmgPot,
        int extraEnergy,
        int extraStr,
        int extraAim,
        int nLivingFoes,
        ReadOnlySpan<int> foeRows,
        int baseMidTurnBlock,
        int baseEndBlock,
        int baseFoeKills,
        int baseReqKills,
        int baseReqPassiveKills,
        int reqTotalFoes,
        bool allReqCanEnd,
        bool usePrimaryRule,
        bool anySecondaryAttacking,
        ReadOnlySpan<bool> foeIsSecondary,
        ReadOnlySpan<bool> foeIsAdaptable,
        ReadOnlySpan<bool> foeStopsCombatEnd,
        ReadOnlySpan<int> directPotHpDmg,
        ref int bestTargetRow,
        ref int dmgSingle,
        ref int dmgAoe,
        ref int hpLossMinWithPot,
        ref int foeKillsWithPot,
        ref bool lethalEnabling,
        ref bool killsAttacker,
        ref bool potKillsAllRequired)
    {
        if (!_calc5HasCombat || !_calc5PlayerSide || _calc5Limits.MaxCards <= 0 || nLivingFoes == 0)
        {
            return;
        }
        if (extraEnergy <= 0 && extraStr <= 0 && extraAim <= 0)
        {
            return;
        }
        IReadOnlyList<CardModel> hand = pcs.Hand.Cards;
        int nH = Math.Min(hand.Count, Calc6r5MaxHand);
        if (nH == 0) return;

        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;
        int baseBudget = Math.Min(Math.Max(0, _calc5Energy), Calc6r5MaxEnergyDp - 1);
        int potBudget = Math.Min(Math.Max(0, _calc5Energy + extraEnergy), Calc6r5MaxEnergyDp - 1);

        Span<int> cCost = stackalloc int[nH];
        Span<bool> cIsX = stackalloc bool[nH];
        Span<bool> cOk = stackalloc bool[nH];
        Span<int> cPlays = stackalloc int[nH];
        bool hasAoeAttackInHand = false;
        for (int i = 0; i < nH; i++)
        {
            CardModel c = hand[i];
            cIsX[i] = c.EnergyCost.CostsX;
            cCost[i] = cIsX[i] ? 0 : Math.Max(0, _hooks.EnergyCost(c));
            cPlays[i] = 1 + Math.Max(0, c.GetEnchantedReplayCount());
            cOk[i] = !c.HasStarCostX
                && Math.Max(0, c.CurrentStarCost) <= _calc5Stars
                && IsPotCardPlayable(c, _calc5Arrows, _calc5OstyMissing, in _calc5Limits, out _, out _, out _);
            if (cOk[i] && c.TargetType == TargetType.AllEnemies && (cIsX[i] || cCost[i] <= potBudget))
            {
                hasAoeAttackInHand = true;
            }
        }

        int bestScore = -1;
        int bestF = -1;
        int bestAtkKillF = -1;
        int bestAtkKillInc = 0;
        int bestBonusSingle = 0;
        int sumAoeBonus = 0;
        int newKillsTotal = 0;
        int reqKillsWithPot = 0;
        bool anyNewKill = false;
        bool anyKillsAtk = false;

        for (int f = 0; f < nLivingFoes; f++)
        {
            int er = foeRows[f];
            bool reqF = !usePrimaryRule || !foeIsSecondary[f];
            if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1)
            {
                if (reqF && _calc5FoeKillBeforeAct[f]) reqKillsWithPot++;
                continue;
            }
            int ei = er - allyCount;
            if (ei < 0 || ei >= enemies.Count) continue;
            Creature enemy = enemies[ei];

            int baseD = SolveCalc6r5HandFoeDmg(player, hand, nH, cOk, cIsX, cCost, cPlays, f, enemy, baseBudget, 0, 0);
            int potD = SolveCalc6r5HandFoeDmg(player, hand, nH, cOk, cIsX, cCost, cPlays, f, enemy, potBudget, extraStr, extraAim);
            int bonusD = Math.Max(0, potD - baseD);
            if (bonusD <= 0)
            {
                if (reqF && _calc5FoeKillBeforeAct[f]) reqKillsWithPot++;
                continue;
            }

            int directAdd = !directPotHpDmg.IsEmpty && f < directPotHpDmg.Length ? Math.Max(0, directPotHpDmg[f]) : 0;
            // Cap bonus HP dmg conservatively for Slippery foes
            int bonusHp = (_calc5FoeSlippery[f] > 0 ? Math.Min(bonusD, extraEnergy > 0 ? bonusD : 0) : bonusD) + directAdd;
            EvalPotFoeImpact(f, er, enemy, bonusD, bonusHp, nLivingFoes, allReqCanEnd, usePrimaryRule, reqTotalFoes,
                baseReqKills, baseReqPassiveKills, foeIsSecondary, foeIsAdaptable, foeStopsCombatEnd,
                out _, out bool prevK, out bool en, out bool winsAll);
            if (en)
            {
                anyNewKill = true;
                if (!foeStopsCombatEnd[f]) newKillsTotal++;
                if (_calc5FoeIncoming[f] > 0 || (winsAll && anySecondaryAttacking)) anyKillsAtk = true;
                if (_calc5FoeIncoming[f] > bestAtkKillInc)
                {
                    bestAtkKillInc = _calc5FoeIncoming[f];
                    bestAtkKillF = f;
                }
            }
            if (reqF && (en || _calc5FoeKillBeforeAct[f])) reqKillsWithPot++;

            sumAoeBonus += bonusD;
            int inc = _calc5FoeIncoming[f];
            int sc = (winsAll ? 2_000_000 : 0) + (en && inc > 0 ? 500_000 : 0) + (en ? 200_000 : 0) + bonusD;
            if (sc > bestScore)
            {
                bestScore = sc;
                bestF = f;
                bestBonusSingle = bonusD;
            }
        }

        if (bestF < 0) return;

        bool canWinMulti = nLivingFoes == 1 || baseReqKills + 1 >= reqTotalFoes || hasAoeAttackInHand;
        bool allWin = allReqCanEnd && reqTotalFoes > 0 && anyNewKill && reqKillsWithPot >= reqTotalFoes && canWinMulti;
        if (!isDirectDmgPot)
        {
            if (bestBonusSingle > dmgSingle)
            {
                dmgSingle = bestBonusSingle;
                dmgAoe = hasAoeAttackInHand ? Math.Max(bestBonusSingle, sumAoeBonus) : bestBonusSingle;
                bestTargetRow = foeRows[bestF];
            }
        }
        if (anyNewKill)
        {
            lethalEnabling = true;
            foeKillsWithPot = Math.Max(foeKillsWithPot, Math.Min(nLivingFoes, baseFoeKills + (hasAoeAttackInHand || isDirectDmgPot ? newKillsTotal : Math.Min(1, newKillsTotal))));
        }
        if (anyKillsAtk) killsAttacker = true;
        if (allWin)
        {
            potKillsAllRequired = true;
            foeKillsWithPot = nLivingFoes;
            if (anySecondaryAttacking) killsAttacker = true;
            if (nLivingFoes == 1 || hasAoeAttackInHand)
            {
                Span<bool> allDead = stackalloc bool[nLivingFoes];
                Span<int> expH = stackalloc int[nLivingFoes];
                int nE = 0;
                for (int f = 0; f < nLivingFoes; f++)
                {
                    allDead[f] = true;
                    if (_calc5FoeExplosive[f] > 0) expH[nE++] = _calc5FoeExplosive[f];
                }
                int lossKill = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                    _calc5SkipEnemyTurn, default, allDead, 0, expH[..nE]);
                if (lossKill < hpLossMinWithPot) hpLossMinWithPot = lossKill;
            }
        }
        else if (bestAtkKillF >= 0 && nLivingFoes > 0)
        {
            Span<bool> oneDead = stackalloc bool[nLivingFoes];
            oneDead.Clear();
            oneDead[bestAtkKillF] = true;
            Span<int> expH = stackalloc int[1];
            int nE = 0;
            if (_calc5FoeExplosive[bestAtkKillF] > 0) expH[nE++] = _calc5FoeExplosive[bestAtkKillF];
            int lossOne = SimCalc5Loss(_calc5Block, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                _calc5SkipEnemyTurn, default, oneDead, 0, expH[..nE]);
            if (lossOne < hpLossMinWithPot) hpLossMinWithPot = lossOne;
        }
    }
}
