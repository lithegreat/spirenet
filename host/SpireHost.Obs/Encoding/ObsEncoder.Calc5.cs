using System;
using System.Collections.Generic;
using System.Numerics;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Dread;
using MegaCrit.Sts2.Core.Models.Dread.Dominions;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;
using SpireHost.Driver;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Encoding;

/// <summary>
/// Calc5 causal truth &amp; zero-init additive channels (ResetFlag.Calc5Truth, bit 25 = 33554432):
///   1. GLOBAL[62..63]: Dread Act Dominion canonical ID and flags (<see cref="EncodeActDominion"/>).
///   2. Exact SlipperyPower multi-hit &amp; Poison simulation for FOE.DMG_REACHABLE / FOE.KILL / PUB_FOE_PASSIVE.
///   3. Trailer table 27 (POT_CALC): deterministic per-potion combat counterfactual previews (zero RNG, zero deck peek).
///   4. Trailer table 28 (CARD_X_CALC): explicit X-cost (-2) / Star-X (-3) sentinel &amp; EFFECTIVE_X / total damage previews.
///   5. Trailer table 29 (FOE_CALC5): per-enemy Slippery, Explosive direct-kill self-damage/self-lethal, &amp; Countdown truth.
///
/// Strictly read-only: zero RNG calls, zero DrawPile reads, zero NextMove reads, zero DeepSignature side effects.
/// </summary>
public sealed partial class ObsEncoder
{
    // ---- Calc5 per-frame acting-seat combat snapshot (zero allocations per frame) ----
    private bool _calc5HasCombat;
    private int _calc5Seat;
    private int _calc5PlayerRow;
    private int _calc5Hp, _calc5Block, _calc5EndBlock, _calc5BlockReachable, _calc5LossNow, _calc5LossMin;
    private int _calc5Energy, _calc5Stars, _calc5Arrows;
    private int _calc5WuppyHp, _calc5OstyHp, _calc5Buffers, _calc5BeatingRemCap;
    private int _calc5Thorns, _calc5Reflect, _calc5FlameBarrier, _calc5PlayerDoom;
    private int _calc5NHits, _calc5NFoe, _calc5NHittable;
    private int _calc5ShadowmeldAmt, _calc5HandCount, _calc5Plating, _calc5FrostBlock, _calc5CsFrostEff;
    private int _calc5AttacksPlayedTurn, _calc5ChemXBonus;
    private bool _calc5PlayerSide, _calc5SkipEnemyTurn, _calc5Intangible, _calc5TungstenRod;
    private bool _calc5Orichalcum, _calc5FakeOrichalcum, _calc5CloakClasp, _calc5RippleBasin, _calc5HasNoDraw;
    private CalcLimits _calc5Limits;

    private int[] _calc5HitDmg = new int[64];
    private bool[] _calc5HitPowered = new bool[64];
    private bool[] _calc5HitUnblockable = new bool[64];
    private int[] _calc5HitSourceFoe = new int[64];
    private int[] _calc5HitIntentRow = new int[64];
    private bool[] _calc5HitBeforePlayerDoom = new bool[64];

    private readonly int[] _calc5FoeRow = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeHp = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeBlock = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeSlippery = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeExplosive = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeSteamEruption = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeHardenedShell = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeDoom = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeIncoming = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeDmgReachable = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeHpDmgReachable = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeMaxHits = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoePostSlipPoison = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeDeathBlowDmg = new int[SchemaX1.FoeMaxRows];
    private readonly int[] _calc5FoeSandpitAmt = new int[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeHittable = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeCanDie = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeGuarded = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeNonSlipGuarded = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeDeathGuarded = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeKill = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeKillBeforeAct = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeDiesOrb = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeDiesPoison = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeDiesDoom = new bool[SchemaX1.FoeMaxRows];
    private readonly bool[] _calc5FoeSandpitLethal = new bool[SchemaX1.FoeMaxRows];

    private void ResetCalc5Scratch()
    {
        _calc5HasCombat = false;
        _calc5NHits = 0;
        _calc5NFoe = 0;
    }

    private void BeginCalc5Snapshot(
        int seat, int playerRow, int hp, int block, int endBlock, int blockReachable, int lossNow, int lossMin,
        int energy, int stars, int arrows, int wuppyHp, int ostyHp, int buffers, int beatingRemCap,
        int thorns, int reflect, int flameBarrier, int playerDoom, int nHits, int nFoe, int nHittable,
        int shadowmeldAmt, int handCount, int plating, int frostBlock, int csFrostEff, int attacksPlayedTurn, int chemXBonus,
        bool playerSide, bool skipEnemyTurn, bool intangible, bool tungstenRod,
        bool orichalcum, bool fakeOrichalcum, bool cloakClasp, bool rippleBasin, bool hasNoDraw,
        in CalcLimits limits,
        ReadOnlySpan<int> foeHpSpan, ReadOnlySpan<int> foeBlockSpan, ReadOnlySpan<bool> foeCanDie, ReadOnlySpan<int> foeExplosive)
    {
        _calc5HasCombat = true;
        _calc5Seat = seat;
        _calc5PlayerRow = playerRow;
        _calc5Hp = hp;
        _calc5Block = block;
        _calc5EndBlock = endBlock;
        _calc5BlockReachable = blockReachable;
        _calc5LossNow = lossNow;
        _calc5LossMin = lossMin;
        _calc5Energy = energy;
        _calc5Stars = stars;
        _calc5Arrows = arrows;
        _calc5WuppyHp = wuppyHp;
        _calc5OstyHp = ostyHp;
        _calc5Buffers = buffers;
        _calc5BeatingRemCap = beatingRemCap;
        _calc5Thorns = thorns;
        _calc5Reflect = reflect;
        _calc5FlameBarrier = flameBarrier;
        _calc5PlayerDoom = playerDoom;
        _calc5NHits = nHits;
        _calc5NFoe = nFoe;
        _calc5NHittable = nHittable;
        _calc5ShadowmeldAmt = shadowmeldAmt;
        _calc5HandCount = handCount;
        _calc5Plating = plating;
        _calc5FrostBlock = frostBlock;
        _calc5CsFrostEff = csFrostEff;
        _calc5AttacksPlayedTurn = attacksPlayedTurn;
        _calc5ChemXBonus = chemXBonus;
        _calc5PlayerSide = playerSide;
        _calc5SkipEnemyTurn = skipEnemyTurn;
        _calc5Intangible = intangible;
        _calc5TungstenRod = tungstenRod;
        _calc5Orichalcum = orichalcum;
        _calc5FakeOrichalcum = fakeOrichalcum;
        _calc5CloakClasp = cloakClasp;
        _calc5RippleBasin = rippleBasin;
        _calc5HasNoDraw = hasNoDraw;
        _calc5Limits = limits;

        if (nHits > _calc5HitDmg.Length)
        {
            int next = Math.Max(nHits, _calc5HitDmg.Length * 2);
            _calc5HitDmg = new int[next];
            _calc5HitPowered = new bool[next];
            _calc5HitUnblockable = new bool[next];
            _calc5HitSourceFoe = new int[next];
            _calc5HitIntentRow = new int[next];
            _calc5HitBeforePlayerDoom = new bool[next];
        }
        for (int i = 0; i < nHits; i++)
        {
            _calc5HitDmg[i] = _hitDmg[i];
            _calc5HitPowered[i] = _hitPowered[i];
            _calc5HitUnblockable[i] = _hitUnblockable[i];
            _calc5HitSourceFoe[i] = _hitSourceFoe[i];
            _calc5HitIntentRow[i] = _hitIntentRow[i];
            _calc5HitBeforePlayerDoom[i] = _hitBeforePlayerDoom[i];
        }
        for (int f = 0; f < nFoe; f++)
        {
            _calc5FoeHp[f] = foeHpSpan[f];
            _calc5FoeBlock[f] = foeBlockSpan[f];
            _calc5FoeCanDie[f] = foeCanDie[f];
            _calc5FoeExplosive[f] = foeExplosive[f];
        }
    }

    private void RecordCalc5Foe(
        int f, int e, bool hittable, int ehp, int eBlock, int slip, int exp, int steam, int hardShell, int doom,
        int incoming, int dmgReachable, int hpDmgReachable, int maxHits, int postSlipPoison,
        int deathBlowDmg, int sandpitAmt, bool guarded, bool nonSlipGuarded, bool deathGuarded,
        bool kill, bool killBeforeAct, bool diesOrb, bool diesPoison, bool diesDoom, bool sandpitLethal)
    {
        if ((uint)f >= (uint)SchemaX1.FoeMaxRows)
        {
            return;
        }
        _calc5FoeRow[f] = e;
        _calc5FoeHittable[f] = hittable;
        _calc5FoeHp[f] = ehp;
        _calc5FoeBlock[f] = eBlock;
        _calc5FoeSlippery[f] = slip;
        _calc5FoeExplosive[f] = exp;
        _calc5FoeSteamEruption[f] = steam;
        _calc5FoeHardenedShell[f] = hardShell;
        _calc5FoeDoom[f] = doom;
        _calc5FoeIncoming[f] = incoming;
        _calc5FoeDmgReachable[f] = dmgReachable;
        _calc5FoeHpDmgReachable[f] = hpDmgReachable;
        _calc5FoeMaxHits[f] = maxHits;
        _calc5FoePostSlipPoison[f] = postSlipPoison;
        _calc5FoeDeathBlowDmg[f] = deathBlowDmg;
        _calc5FoeSandpitAmt[f] = sandpitAmt;
        _calc5FoeGuarded[f] = guarded;
        _calc5FoeNonSlipGuarded[f] = nonSlipGuarded;
        _calc5FoeDeathGuarded[f] = deathGuarded;
        _calc5FoeKill[f] = kill;
        _calc5FoeKillBeforeAct[f] = killBeforeAct;
        _calc5FoeDiesOrb[f] = diesOrb;
        _calc5FoeDiesPoison[f] = diesPoison;
        _calc5FoeDiesDoom[f] = diesDoom;
        _calc5FoeSandpitLethal[f] = sandpitLethal;
    }

    // =====================================================================================================
    //  Feature (e): Explicit GLOBAL.ACT_DOMINION / ACT_DOMINION_FLAGS (GLOBAL[62..63])
    // =====================================================================================================

    private void EncodeActDominion(int[] g)
    {
        DominionModel? runDom = _run.Dominion;
        DominionModel? combatDom = _inCombat ? _cs?.Dominion : null;
        DominionModel? active = _inCombat ? combatDom : runDom;
        int domId = ClassifyDominion(active);
        int flags = 0;
        bool isDread = _run.GameMode == GameMode.Dread;
        if (isDread)
        {
            flags |= ActDominionFlag.IsDreadRun;
        }
        if (combatDom != null)
        {
            flags |= ActDominionFlag.ActiveInCombat;
        }
        if (runDom != null)
        {
            flags |= ActDominionFlag.ActiveInRun;
        }
        if (isDread && active == null && _run.CurrentRoom?.RoomType == RoomType.Boss)
        {
            flags |= ActDominionFlag.ClearedForBoss;
        }
        switch (domId)
        {
            case ActDominion.CeremonialBeast:
            case ActDominion.KaiserCrab:
            case ActDominion.TestSubject:
                flags |= ActDominionFlag.IsEnemyBuffDominion;
                break;
            case ActDominion.Vantom:
                flags |= ActDominionFlag.IsEnemyBuffDominion | ActDominionFlag.HasSlipperyDominion;
                break;
            case ActDominion.WaterfallGiant:
                flags |= ActDominionFlag.IsEnemyBuffDominion | ActDominionFlag.HasExplosiveDominion;
                break;
            case ActDominion.Aeonglass:
            case ActDominion.Insatiable:
            case ActDominion.Kin:
            case ActDominion.KnowledgeDemon:
            case ActDominion.LagavulinMatriarch:
            case ActDominion.Queen:
            case ActDominion.SoulFysh:
                flags |= ActDominionFlag.IsPlayerDebuffDominion;
                break;
        }
        g[Gl.ActDominion] = domId;
        g[Gl.ActDominionFlags] = flags;
    }

    internal static int ClassifyDominion(DominionModel? dom)
    {
        if (dom == null)
        {
            return ActDominion.None;
        }
        return dom switch
        {
            AeonglassDominion => ActDominion.Aeonglass,
            CeremonialBeastDominion => ActDominion.CeremonialBeast,
            InsatiableDominion => ActDominion.Insatiable,
            KaiserCrabDominion => ActDominion.KaiserCrab,
            KinDominion => ActDominion.Kin,
            KnowledgeDemonDominion => ActDominion.KnowledgeDemon,
            LagavulinMatriarchDominion => ActDominion.LagavulinMatriarch,
            QueenDominion => ActDominion.Queen,
            SoulFyshDominion => ActDominion.SoulFysh,
            TestSubjectDominion => ActDominion.TestSubject,
            VantomDominion => ActDominion.Vantom,
            WaterfallGiantDominion => ActDominion.WaterfallGiant,
            _ => ActDominion.Unknown,
        };
    }

    // =====================================================================================================
    //  Feature (b): Exact SlipperyPower Multi-Hit & Poison Simulation
    // =====================================================================================================

    private static void SimulateSlipperyFixedOrder(ReadOnlySpan<int> hits, int eBlock, int slipStacks, out int totalDmg, out int hpDmg, out int slipRem)
    {
        int curB = Math.Max(0, eBlock);
        int curS = Math.Max(0, slipStacks);
        int bLost = 0;
        int hLost = 0;
        for (int i = 0; i < hits.Length; i++)
        {
            int d = hits[i];
            if (d <= 0)
            {
                continue;
            }
            int b = Math.Min(curB, d);
            curB -= b;
            bLost += b;
            int rem = d - b;
            if (rem <= 0)
            {
                continue;
            }
            if (curS > 0)
            {
                hLost += 1;
                curS--;
            }
            else
            {
                hLost += rem;
            }
        }
        totalDmg = bLost + hLost;
        hpDmg = hLost;
        slipRem = curS;
    }

    /// <summary>
    /// Exact optimal-order damage simulation over <paramref name="hits"/> against an enemy with
    /// (<paramref name="eBlock"/>, <paramref name="slipStacks"/>). Evaluates:
    ///   - Pure ascending order (provably optimal whenever eBlock == 0);
    ///   - Largest-first purely to strip Block, then ascending for Slippery, then largest remaining;
    ///   - Each distinct single block-breaker hit (&gt; eBlock) first, then remaining hits ascending.
    /// Zero heap allocations.
    /// </summary>
    private static void SimulateSlipperyOptimal(ReadOnlySpan<int> hits, int eBlock, int slipStacks, out int totalDmg, out int hpDmg, out int slipRem)
    {
        int n = hits.Length;
        if (n == 0)
        {
            totalDmg = 0;
            hpDmg = 0;
            slipRem = Math.Max(0, slipStacks);
            return;
        }
        Span<int> sorted = stackalloc int[n];
        int nPos = 0;
        for (int i = 0; i < n; i++)
        {
            if (hits[i] > 0)
            {
                sorted[nPos++] = hits[i];
            }
        }
        if (nPos == 0)
        {
            totalDmg = 0;
            hpDmg = 0;
            slipRem = Math.Max(0, slipStacks);
            return;
        }
        // Insertion sort ascending (nPos is small, typically <= 24)
        for (int i = 1; i < nPos; i++)
        {
            int x = sorted[i];
            int j = i - 1;
            while (j >= 0 && sorted[j] > x)
            {
                sorted[j + 1] = sorted[j];
                j--;
            }
            sorted[j + 1] = x;
        }
        Span<int> pos = sorted[..nPos];
        if (slipStacks <= 0)
        {
            SimulateSlipperyFixedOrder(pos, eBlock, 0, out totalDmg, out hpDmg, out slipRem);
            return;
        }
        // Order A: ascending (always globally optimal when eBlock == 0)
        SimulateSlipperyFixedOrder(pos, eBlock, slipStacks, out int bestTot, out int bestHp, out int bestRem);
        if (eBlock <= 0 || nPos <= 1)
        {
            totalDmg = bestTot;
            hpDmg = bestHp;
            slipRem = bestRem;
            return;
        }

        static bool IsBetter(int tot, int hp, int rem, int bTot, int bHp, int bRem)
        {
            if (hp != bHp) return hp > bHp;
            if (tot != bTot) return tot > bTot;
            return rem < bRem;
        }

        // Order B: peel block from the top down (largest hits while curB > 0), then ascending for remaining hits
        {
            int curB = eBlock;
            int curS = slipStacks;
            int bLost = 0;
            int hLost = 0;
            int hi = nPos - 1;
            while (hi >= 0 && curB > 0)
            {
                int d = pos[hi--];
                int b = Math.Min(curB, d);
                curB -= b;
                bLost += b;
                int rem = d - b;
                if (rem > 0)
                {
                    if (curS > 0) { hLost += 1; curS--; }
                    else { hLost += rem; }
                }
            }
            for (int i = 0; i <= hi; i++)
            {
                int d = pos[i];
                if (curS > 0) { hLost += 1; curS--; }
                else { hLost += d; }
            }
            int tot = bLost + hLost;
            if (IsBetter(tot, hLost, curS, bestTot, bestHp, bestRem))
            {
                bestTot = tot;
                bestHp = hLost;
                bestRem = curS;
            }
        }

        // Order C: try each distinct hit value > eBlock as the single block-breaker, followed by remaining hits ascending
        int lastTried = -1;
        for (int k = 0; k < nPos; k++)
        {
            int d0 = pos[k];
            if (d0 <= eBlock || d0 == lastTried)
            {
                continue;
            }
            lastTried = d0;
            int curS = slipStacks;
            int bLost = eBlock;
            int hLost;
            if (curS > 0)
            {
                hLost = 1;
                curS--;
            }
            else
            {
                hLost = d0 - eBlock;
            }
            for (int i = 0; i < nPos; i++)
            {
                if (i == k) continue;
                int d = pos[i];
                if (curS > 0) { hLost += 1; curS--; }
                else { hLost += d; }
            }
            int tot = bLost + hLost;
            if (IsBetter(tot, hLost, curS, bestTot, bestHp, bestRem))
            {
                bestTot = tot;
                bestHp = hLost;
                bestRem = curS;
            }
        }

        totalDmg = bestTot;
        hpDmg = bestHp;
        slipRem = bestRem;
    }

    /// <summary>
    /// Exact Poison damage at enemy turn start after Slippery cap (each Poison tick is unblockable,
    /// capped to 1 while Slippery &gt; 0 and decrements Slippery by 1 per tick). Pure read.
    /// </summary>
    private int CalcPostSlipperyPoisonDmg(Creature enemy, int slipStacks)
    {
        PoisonPower? poison = enemy.GetPower<PoisonPower>();
        if (poison == null || poison.Amount <= 0)
        {
            return 0;
        }
        int curS = Math.Max(0, slipStacks);
        int triggers = Math.Min(poison.Amount, poison.TriggerCount);
        int sum = 0;
        for (int i = 0; i < triggers; i++)
        {
            decimal raw = poison.Amount - i;
            decimal mod = _hooks.ModifyDamage(_run, _cs, enemy, null, raw, ValueProp.Unblockable | ValueProp.Unpowered, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
            int d = Math.Max(0, (int)mod);
            if (d <= 0)
            {
                continue;
            }
            if (curS > 0)
            {
                sum += 1;
                curS--;
            }
            else
            {
                sum += d;
            }
        }
        return sum;
    }

    /// <summary>
    /// Pre-Slippery single-hit damage for a card against <paramref name="enemy"/> using HookCache.ModifyDamage
    /// (bypassing GetDamageResultsPreview's single-hit Block+1 cap so multi-hit &amp; multi-card Slippery simulation is exact).
    /// </summary>
    private int CalcPreSlipperyCardHit(in CalcCard c, Player player, Creature enemy, int skipMask)
    {
        if (TryGetCardDamageSource(in c, player, enemy, out decimal rawBase, out ValueProp props, out Creature? dealer, out _, out _))
        {
            decimal num = skipMask == 0
                ? _hooks.ModifyDamage(_run, _cs, enemy, dealer, rawBase, props, c.Model, null, ModifyDamageHookType.All, CardPreviewMode.Normal)
                : _hooks.ModifyDamageSkipping(_run, _cs, enemy, dealer, rawBase, props, c.Model, skipMask);
            return Math.Max(0, (int)num);
        }
        // Fallback for CalculatedShivs or unusual cards without standard DamageVar
        return Math.Max(0, c.DmgUntargeted);
    }

    private int CalcPreSlipperyShivHit(Player player, Creature enemy, CardModel shivCard, decimal baseDmg, int skipMask)
    {
        decimal num = skipMask == 0
            ? _hooks.ModifyDamage(_run, _cs, enemy, player.Creature, baseDmg, ValueProp.Move, shivCard, null, ModifyDamageHookType.All, CardPreviewMode.Normal)
            : _hooks.ModifyDamageSkipping(_run, _cs, enemy, player.Creature, baseDmg, ValueProp.Move, shivCard, skipMask);
        return Math.Max(0, (int)num);
    }

    /// <summary>
    /// Exact Slippery-aware DMG_REACHABLE(e) over affordable hand subsets + EOT passive hits.
    /// Evaluates optimal hit ordering over (eBlock, slipStacks) AND remaining-Slippery Poison ticks.
    /// </summary>
    private int CalcDamageSlippery(
        Player player,
        PlayerCombatState pcs,
        int e,
        Creature enemy,
        int eBlock,
        int slipStacks,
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
        ReadOnlySpan<int> eotHits,
        bool skipEnemyTurn,
        out int bestHpDmg,
        out int bestSlipRem,
        out int maxHitsReachable,
        out int bestPostSlipPoison,
        out bool capped)
    {
        capped = false;
        int eotPosCount = 0;
        for (int i = 0; i < eotHits.Length; i++)
        {
            if (eotHits[i] > 0) eotPosCount++;
        }
        SimulateSlipperyFixedOrder(eotHits, eBlock, slipStacks, out int eotOnlyTot, out int eotOnlyHp, out int eotOnlyRem);
        int eotOnlyPoison = !skipEnemyTurn ? CalcPostSlipperyPoisonDmg(enemy, eotOnlyRem) : 0;

        if (limits.MaxCards <= 0 || nCand == 0)
        {
            bestHpDmg = eotOnlyHp;
            bestSlipRem = eotOnlyRem;
            maxHitsReachable = eotPosCount;
            bestPostSlipPoison = eotOnlyPoison;
            return eotOnlyTot;
        }

        _paying.Clear();
        _payKeys.Clear();

        Span<int> rawPer = stackalloc int[nCand];
        Span<int> rawPerOnceBonus = stackalloc int[nCand];
        Span<int> cardHitCnt = stackalloc int[nCand];
        Span<int> shivRawPer = stackalloc int[nCand];
        Span<int> shivCnt = stackalloc int[nCand];
        Span<int> ktCnt = stackalloc int[nCand];
        Span<int> ktPer = stackalloc int[nCand];
        Span<bool> aimsAt = stackalloc bool[nCand];
        Span<bool> varHitsArr = stackalloc bool[nCand];
        Span<int> selfLossArr = stackalloc int[nCand];

        int skipAllOnce = onceDmg.SkipMask | (pbLiveAmt > 0 ? HookCache.OnceDmgSkipPhantomBlades : 0);
        int freeHitBufLen = 0;
        Span<int> freeHits = stackalloc int[128];

        int protoBaseRaw = -1, protoUpgRaw = -1, protoInkyRaw = -1;
        int GetProtoRaw(CalcShivKind k)
        {
            if (k == CalcShivKind.GenBase)
            {
                if (protoBaseRaw < 0) protoBaseRaw = CalcPreSlipperyShivHit(player, enemy, _calcShivBase!, _calcShivBase!.DynamicVars.Damage.BaseValue, skipAllOnce);
                return protoBaseRaw;
            }
            if (k == CalcShivKind.GenUpg)
            {
                if (protoUpgRaw < 0) protoUpgRaw = CalcPreSlipperyShivHit(player, enemy, _calcShivUpg!, _calcShivUpg!.DynamicVars.Damage.BaseValue, skipAllOnce);
                return protoUpgRaw;
            }
            if (protoInkyRaw < 0) protoInkyRaw = CalcPreSlipperyShivHit(player, enemy, _calcShivInky!, _calcShivInky!.DynamicVars.Damage.BaseValue, skipAllOnce);
            return protoInkyRaw;
        }

        bool hasStorm = false, hasFiend = false, hasMoon = false, hasSelfLoss = false;
        for (int i = 0; i < nCand; i++)
        {
            ref CalcCard c = ref _calcCards[i];
            if (c.IsSkill && limits.MaxSkills <= 0) continue;
            if (c.IsStormOfSteel && c.GenShivs > 0) hasStorm = true;
            if (c.IsFiendFire) hasFiend = true;
            if (c.IsTheMoon) hasMoon = true;
            if (Options.CalcClassTruthMisc && c.SelfHpLoss > 0 && (c.Model is Hemokinesis || c.Model is Breakthrough)) hasSelfLoss = true;
        }

        for (int i = 0; i < nCand; i++)
        {
            ref CalcCard c = ref _calcCards[i];
            rawPer[i] = 0;
            rawPerOnceBonus[i] = 0;
            cardHitCnt[i] = 0;
            shivRawPer[i] = 0;
            shivCnt[i] = 0;
            ktCnt[i] = 0;
            ktPer[i] = 0;
            aimsAt[i] = false;
            varHitsArr[i] = false;
            selfLossArr[i] = 0;
            if (c.IsSkill && limits.MaxSkills <= 0)
            {
                continue;
            }
            if (Options.Calc6Truth && c.IsBound && limits.MaxBound <= 0)
            {
                continue;
            }
            bool aims;
            if (Options.CalcClassTruthMisc && c.Model is MementoMori)
            {
                aims = mementoMoriTargetRow >= 0 ? (e == mementoMoriTargetRow) : (nHittable == 1);
            }
            else
            {
                aims = c.Tt is TargetType.AnyEnemy or TargetType.AllEnemies || (c.Tt == TargetType.RandomEnemy && nHittable == 1);
            }
            aimsAt[i] = aims;
            int hits = c.Hits;
            if (Options.CalcClassTruthMisc && c.Model is Dismantle && !enemy.HasPower<VulnerablePower>())
            {
                hits = c.Model.CombatState != null && c.Model.Owner != null
                    ? Math.Max(0, (int)Hook.ModifyAttackHitCount(c.Model.CombatState, DamageCmd.Attack(0m).FromCard(c.Model, null), 1))
                    : 1;
            }
            bool noRepExtra = c.IsFlakCannon || c.IsFiendFire || c.IsOstySacrifice;
            int effRep = noRepExtra ? 1 : c.ReplayMult;
            int peBase = 0;
            int peFull = 0;
            if (aims && !(Options.CalcClassTruthMisc && c.Model is Nail && !ArrowCmd.CreatureIsImpaledByArrow(enemy)))
            {
                peBase = CalcPreSlipperyCardHit(in c, player, enemy, skipAllOnce);
                peFull = skipAllOnce != 0 ? CalcPreSlipperyCardHit(in c, player, enemy, 0) : peBase;
            }
            if (Options.CalcClassTruthMisc && c.SelfHpLoss > 0 && (c.Model is Hemokinesis || c.Model is Breakthrough))
            {
                selfLossArr[i] = Math.Max(0, (intangible ? Math.Min(c.SelfHpLoss, 1) : c.SelfHpLoss) - (tungstenRod ? 1 : 0));
            }
            bool isVarHits = (c.IsX || c.IsStarX) && !c.HasHits;
            varHitsArr[i] = isVarHits;
            rawPer[i] = peBase;
            rawPerOnceBonus[i] = Math.Max(0, peFull - peBase);
            cardHitCnt[i] = aims && peFull > 0 ? (isVarHits ? effRep : hits * effRep) : 0;

            if (c.ShivKind is CalcShivKind.GenBase or CalcShivKind.GenUpg or CalcShivKind.GenInky)
            {
                if ((c.GenShivs > 0 || c.IsTheMoon) && limits.MaxCards > 1)
                {
                    shivRawPer[i] = GetProtoRaw(c.ShivKind);
                    shivCnt[i] = c.GenShivs;
                }
            }
            else if (c.ShivKind == CalcShivKind.KnifeTrap && aims && limits.MaxCards > 1)
            {
                IReadOnlyList<CardModel> exhaust = pcs.ExhaustPile.Cards;
                int cnt = 0;
                int maxRaw = 0;
                for (int ei = 0; ei < exhaust.Count; ei++)
                {
                    CardModel ex = exhaust[ei];
                    if (!HasShivTag(ex)) continue;
                    cnt++;
                    decimal bd = ex.DynamicVars.Damage.BaseValue + (c.Model!.IsUpgraded && !ex.IsUpgraded ? 2m : 0m);
                    int r = CalcPreSlipperyShivHit(player, enemy, ex, bd, skipAllOnce);
                    if (r > maxRaw) maxRaw = r;
                }
                ktCnt[i] = cnt * effRep;
                ktPer[i] = maxRaw;
            }

            int totalPossibleHits = cardHitCnt[i] + shivCnt[i] + ktCnt[i];
            if (isVarHits && aims && peFull > 0)
            {
                int estX = (c.IsX ? energy : stars) + chemXBonus;
                if (c.IsHeavenlyDrill && estX >= c.HeavenlyDrillThresh) estX *= 2;
                totalPossibleHits = Math.Max(totalPossibleHits, estX * effRep);
            }
            if (totalPossibleHits <= 0 && !(c.IsTheMoon && limits.MaxCards > 1 && shivRawPer[i] > 0))
            {
                continue;
            }

            bool replayApplies = replay.HasAny && replay.AppliesTo(c.IsSkill, c.IsAttack, c.IsWahOrCho);
            bool mustOpt = c.FreeMask != 0 || c.IsX || c.IsStarX || c.UsesArrow || c.Cost > 0 || c.Star > 0
                || limits.MaxCards < int.MaxValue || (c.IsSkill && limits.MaxSkills < int.MaxValue)
                || (Options.Calc6Truth && c.IsBound && limits.MaxBound < int.MaxValue)
                || hasStorm || hasFiend || hasMoon || replayApplies || rawPerOnceBonus[i] > 0 || selfLossArr[i] > 0;
            if (!mustOpt)
            {
                int addCardHits = cardHitCnt[i];
                for (int h = 0; h < addCardHits && freeHitBufLen < freeHits.Length; h++) freeHits[freeHitBufLen++] = peBase;
                for (int h = 0; h < shivCnt[i] && freeHitBufLen < freeHits.Length; h++) freeHits[freeHitBufLen++] = shivRawPer[i];
                for (int h = 0; h < ktCnt[i] && freeHitBufLen < freeHits.Length; h++) freeHits[freeHitBufLen++] = ktPer[i];
                continue;
            }

            _paying.Add(i);
            long rawValEst = (long)cardHitCnt[i] * Math.Max(1, peFull) + (long)shivCnt[i] * Math.Max(1, shivRawPer[i]) + (long)ktCnt[i] * Math.Max(1, ktPer[i]);
            if (isVarHits && aims)
            {
                int estX = (c.IsX ? energy : stars) + chemXBonus;
                if (c.IsHeavenlyDrill && estX >= c.HeavenlyDrillThresh) estX *= 2;
                rawValEst = Math.Max(rawValEst, (long)estX * effRep * Math.Max(1, peFull));
            }
            // Prioritize both multi-hit strippers (weight 20 per hit) and big finishers
            long keyEst = rawValEst + (long)totalPossibleHits * 20L;
            _payKeys.Add(CalcKey(keyEst, c.Pos));
        }

        capped = CalcCap();
        int nk = _paying.Count;
        for (int k = 0; k < nk; k++)
        {
            ref CalcCard c = ref _calcCards[_paying[k]];
            _kCost[k] = c.Cost;
            _kStar[k] = c.Star;
            _kArrow[k] = c.UsesArrow ? 1 : 0;
            _kFreeMask[k] = c.FreeMask;
            _kX[k] = c.IsX;
            _kStarX[k] = c.IsStarX;
            _kSkill[k] = c.IsSkill;
            _kAttack[k] = c.IsAttack;
            _kWahOrCho[k] = c.IsWahOrCho;
            _kPlays[k] = (c.IsFlakCannon || c.IsFiendFire || c.IsOstySacrifice) ? 1 : c.ReplayMult;
            _kStorm[k] = c.IsStormOfSteel;
            _kFiendFire[k] = c.IsFiendFire;
            _kTheMoon[k] = c.IsTheMoon;
            _kHandConsumed[k] = c.HandConsumed;
            _kHeavenlyDrill[k] = c.IsHeavenlyDrill;
            _kHdThresh[k] = c.HeavenlyDrillThresh;
            _kSelfHpLoss[k] = selfLossArr[_paying[k]];
            _kBound[k] = Options.Calc6Truth && c.IsBound;
        }

        int bestTot = eotOnlyTot;
        int bestHp = eotOnlyHp;
        int bestRem = eotOnlyRem;
        int bestPois = eotOnlyPoison;
        int bestMaxHits = eotPosCount + freeHitBufLen;

        Span<int> subHits = stackalloc int[128];
        // Evaluate subset 0 (free hits + EOT)
        if (freeHitBufLen > 0)
        {
            int nh0 = 0;
            for (int i = 0; i < freeHitBufLen && nh0 < subHits.Length; i++) subHits[nh0++] = freeHits[i];
            for (int i = 0; i < eotHits.Length && nh0 < subHits.Length; i++)
            {
                if (eotHits[i] > 0) subHits[nh0++] = eotHits[i];
            }
            SimulateSlipperyOptimal(subHits[..nh0], eBlock, slipStacks, out int t0, out int h0, out int r0);
            int p0 = !skipEnemyTurn ? CalcPostSlipperyPoisonDmg(enemy, r0) : 0;
            if (h0 + p0 > bestHp + bestPois || (h0 + p0 == bestHp + bestPois && t0 > bestTot))
            {
                bestTot = t0;
                bestHp = h0;
                bestRem = r0;
                bestPois = p0;
            }
        }

        int full = 1 << nk;
        _mCost[0] = 0; _mStar[0] = 0; _mArrow[0] = 0; _mX[0] = 0; _mStarX[0] = 0;
        _mCards[0] = 0; _mSkills[0] = 0; _mBound[0] = 0; _mStorm[0] = 0; _mFiendFire[0] = 0; _mTheMoon[0] = 0; _mHandConsumed[0] = 0;
        Span<int> zeroExtra = stackalloc int[SchemaX1.CalcMaxItems];
        zeroExtra.Clear();

        for (int m = 1; m < full; m++)
        {
            int low = BitOperations.TrailingZeroCount(m);
            int prev = m & (m - 1);
            _mCost[m] = _mCost[prev] + _kCost[low];
            _mStar[m] = _mStar[prev] + _kStar[low];
            _mArrow[m] = _mArrow[prev] + _kArrow[low];
            _mX[m] = _mX[prev] + (_kX[low] ? 1 : 0);
            _mStarX[m] = _mStarX[prev] + (_kStarX[low] ? 1 : 0);
            _mCards[m] = _mCards[prev] + 1;
            _mSkills[m] = _mSkills[prev] + (_kSkill[low] ? 1 : 0);
            _mBound[m] = _mBound[prev] + (_kBound[low] ? 1 : 0);
            _mStorm[m] = _mStorm[prev] + (_kStorm[low] ? 1 : 0);
            _mFiendFire[m] = _mFiendFire[prev] + (_kFiendFire[low] ? 1 : 0);
            _mTheMoon[m] = _mTheMoon[prev] + (_kTheMoon[low] ? 1 : 0);
            _mHandConsumed[m] = _mHandConsumed[prev] + _kHandConsumed[low];

            if (_mX[m] > 1 || _mStarX[m] > 1 || _mStorm[m] > 1 || _mFiendFire[m] > 1
                || _mArrow[m] > arrows || _mCards[m] > limits.MaxCards || _mSkills[m] > limits.MaxSkills
                || (Options.Calc6Truth && _mBound[m] > limits.MaxBound))
            {
                continue;
            }
            int effCost = _mCost[m];
            int effStar = _mStar[m];
            if (limits.HasFreeWaivers)
            {
                CalcApplyWaivers(m, nk, stars, in limits, effCost, effStar, out effCost, out effStar, out _);
            }
            if (effCost > energy || effStar > stars)
            {
                continue;
            }
            if (hasSelfLoss && CalcSubsetSelfLoss(m, nk, zeroExtra, buffers, beatingRemCap) >= playerHp)
            {
                continue;
            }

            int remE = energy - effCost;
            int remS = stars - effStar;
            int remCardCap = limits.MaxCards == int.MaxValue ? int.MaxValue : Math.Max(0, limits.MaxCards - _mCards[m]);
            int nh = 0;
            for (int i = 0; i < freeHitBufLen && nh < subHits.Length; i++) subHits[nh++] = freeHits[i];

            int bestOnceBonus = 0;
            int replaySlotsLeft = replay.HasAny ? (replay.AnyDup + replay.AnyEcho + replay.AnyAxe + replay.AtkOneTwo + replay.SkillBurst + replay.WahChoKi) : 0;
            for (int k = 0; k < nk; k++)
            {
                if ((m & (1 << k)) == 0) continue;
                int ci = _paying[k];
                int per = rawPer[ci];
                if (rawPerOnceBonus[ci] > bestOnceBonus) bestOnceBonus = rawPerOnceBonus[ci];
                int extraRep = 0;
                if (replaySlotsLeft > 0 && replay.AppliesTo(_kSkill[k], _kAttack[k], _kWahOrCho[k]) && !_kFiendFire[k] && !_calcCards[ci].IsFlakCannon && !_calcCards[ci].IsOstySacrifice)
                {
                    extraRep = 1;
                    replaySlotsLeft--;
                }
                if (varHitsArr[ci] && aimsAt[ci] && per > 0)
                {
                    int xVal = (_kX[k] ? remE : remS) + chemXBonus;
                    if (_kHeavenlyDrill[k] && xVal >= _kHdThresh[k]) xVal *= 2;
                    int totHits = Math.Max(0, xVal) * (_kPlays[k] + extraRep);
                    for (int h = 0; h < totHits && nh < subHits.Length; h++) subHits[nh++] = per;
                }
                else if (_kFiendFire[k] && aimsAt[ci] && per > 0)
                {
                    int ffHits = Math.Max(0, handCount - _mHandConsumed[m]);
                    for (int h = 0; h < ffHits && nh < subHits.Length; h++) subHits[nh++] = per;
                }
                else if (cardHitCnt[ci] > 0 && per > 0)
                {
                    int perPlayHits = _kPlays[k] > 0 ? cardHitCnt[ci] / _kPlays[k] : cardHitCnt[ci];
                    int totHits = cardHitCnt[ci] + extraRep * perPlayHits;
                    for (int h = 0; h < totHits && nh < subHits.Length; h++) subHits[nh++] = per;
                }
                if (shivCnt[ci] > 0 && shivRawPer[ci] > 0 && remCardCap > 0)
                {
                    int gen = _kTheMoon[k]
                        ? Math.Min(CardPile.MaxCardsInHand, Math.Max(0, CardPile.MaxCardsInHand - Math.Max(0, handCount - _mHandConsumed[m])))
                        : (_kStorm[k] ? Math.Max(0, handCount - _mHandConsumed[m]) : shivCnt[ci]);
                    int useShivs = Math.Min(gen, remCardCap);
                    remCardCap = remCardCap == int.MaxValue ? int.MaxValue : remCardCap - useShivs;
                    for (int h = 0; h < useShivs && nh < subHits.Length; h++) subHits[nh++] = shivRawPer[ci];
                }
                if (ktCnt[ci] > 0 && ktPer[ci] > 0 && remCardCap > 0)
                {
                    int useKt = Math.Min(ktCnt[ci], remCardCap);
                    remCardCap = remCardCap == int.MaxValue ? int.MaxValue : remCardCap - useKt;
                    for (int h = 0; h < useKt && nh < subHits.Length; h++) subHits[nh++] = ktPer[ci];
                }
            }
            if (bestOnceBonus > 0 && nh > 0)
            {
                // Apply one-shot bonus (PenNib/Vigor/etc.) to the largest card hit
                int maxIdx = 0;
                for (int i = 1; i < nh; i++)
                {
                    if (subHits[i] > subHits[maxIdx]) maxIdx = i;
                }
                subHits[maxIdx] += bestOnceBonus;
            }
            for (int i = 0; i < eotHits.Length && nh < subHits.Length; i++)
            {
                if (eotHits[i] > 0) subHits[nh++] = eotHits[i];
            }

            if (nh > bestMaxHits)
            {
                bestMaxHits = nh;
            }
            SimulateSlipperyOptimal(subHits[..nh], eBlock, slipStacks, out int tot, out int hpD, out int slipR);
            int poisD = !skipEnemyTurn ? CalcPostSlipperyPoisonDmg(enemy, slipR) : 0;
            if (hpD + poisD > bestHp + bestPois
                || (hpD + poisD == bestHp + bestPois && tot > bestTot)
                || (hpD + poisD == bestHp + bestPois && tot == bestTot && slipR < bestRem))
            {
                bestTot = tot;
                bestHp = hpD;
                bestRem = slipR;
                bestPois = poisD;
            }
        }

        bestHpDmg = bestHp;
        bestSlipRem = bestRem;
        maxHitsReachable = bestMaxHits;
        bestPostSlipPoison = bestPois;
        return bestTot;
    }

    private int EstimateMaxHitsReachable(
        Player player, PlayerCombatState pcs, int e, Creature enemy,
        int nCand, int nHittable, int energy, int stars, int arrows, in CalcLimits limits,
        int chemXBonus, int mementoMoriTargetRow, int eotHitsCnt)
    {
        if (limits.MaxCards <= 0)
        {
            return eotHitsCnt;
        }
        int remE = energy;
        int remS = stars;
        int remA = arrows;
        int remC = limits.MaxCards;
        int remB = limits.MaxBound;
        int hits = eotHitsCnt;
        // Greedy upper bound over playable cards aiming at enemy e (used for non-Slippery FOE_CALC5.MaxHitsReachable)
        for (int i = 0; i < nCand && remC > 0; i++)
        {
            ref CalcCard c = ref _calcCards[i];
            if (c.IsSkill && limits.MaxSkills <= 0) continue;
            if (Options.Calc6Truth && c.IsBound && remB <= 0) continue;
            bool aims = Options.CalcClassTruthMisc && c.Model is MementoMori
                ? (mementoMoriTargetRow >= 0 ? e == mementoMoriTargetRow : nHittable == 1)
                : (c.Tt is TargetType.AnyEnemy or TargetType.AllEnemies || (c.Tt == TargetType.RandomEnemy && nHittable == 1));
            int h = 0;
            if (aims && (c.DmgUntargeted > 0 || c.DmgVar >= 0))
            {
                if ((c.IsX || c.IsStarX) && !c.HasHits)
                {
                    int xVal = (c.IsX ? remE : remS) + chemXBonus;
                    if (c.IsHeavenlyDrill && xVal >= c.HeavenlyDrillThresh) xVal *= 2;
                    h = Math.Max(0, xVal) * c.ReplayMult;
                }
                else
                {
                    h = Math.Max(1, c.Hits) * c.ReplayMult;
                }
            }
            if (c.GenShivs > 0) h += c.GenShivs;
            if (h <= 0) continue;
            int cost = c.FreeMask != 0 ? 0 : c.Cost;
            int scost = c.FreeMask != 0 ? 0 : c.Star;
            int acost = c.UsesArrow ? 1 : 0;
            if (cost <= remE && scost <= remS && acost <= remA)
            {
                if (c.IsX) remE = 0; else remE -= cost;
                if (c.IsStarX) remS = 0; else remS -= scost;
                remA -= acost;
                remC--;
                if (Options.Calc6Truth && c.IsBound && remB < int.MaxValue) remB--;
                hits += h;
            }
        }
        return hits;
    }

    // =====================================================================================================
    //  Calc5 Trailer Tables Orchestrator: Table 27 (POT_CALC), Table 28 (CARD_X_CALC), Table 29 (FOE_CALC5)
    // =====================================================================================================

    private void EncodeCalc5Tables()
    {
        if (!_inCombat || _cs == null)
        {
            return;
        }
        EncodePotCalc();
        EncodeCardXCalc();
        EncodeFoeCalc5();
    }

    // =====================================================================================================
    //  Feature (c) + (b): Table 29 FOE_CALC5 (Slippery + Explosive Direct-Kill + Countdown)
    // =====================================================================================================

    private int CalcSingleUnpoweredSelfLoss(int dmg, int availBlock, bool intangible, bool tungstenRod, int beatingRemCap, int buffers)
    {
        if (dmg <= 0)
        {
            return 0;
        }
        int rem = intangible && dmg > 1 ? 1 : dmg;
        int blk = Math.Min(Math.Max(0, availBlock), rem);
        rem -= blk;
        if (rem <= 0)
        {
            return 0;
        }
        if (tungstenRod)
        {
            rem = Math.Max(0, rem - 1);
        }
        if (beatingRemCap != int.MaxValue && rem > beatingRemCap)
        {
            rem = beatingRemCap;
        }
        if (rem > 0 && buffers > 0)
        {
            return 0;
        }
        return rem;
    }

    private void EncodeFoeCalc5()
    {
        int seat = _d != null && _d.ActingSeat >= 0 && _d.ActingSeat < _nSeats ? _d.ActingSeat : 0;
        Player player = _run.Players[seat];
        Creature pCre = player.Creature;

        int hp = _calc5HasCombat ? _calc5Hp : Math.Max(1, pCre.CurrentHp);
        int curBlock = _calc5HasCombat ? _calc5Block : Math.Max(0, pCre.Block);
        int maxHandBlock = _calc5HasCombat ? (_calc5Block + _calc5BlockReachable) : curBlock;
        bool intangible = _calc5HasCombat ? _calc5Intangible : pCre.HasPower<IntangiblePower>();
        bool tungstenRod = _calc5HasCombat ? _calc5TungstenRod : player.GetRelic<TungstenRod>() != null;
        int buffers = _calc5HasCombat ? _calc5Buffers : pCre.GetPowerAmount<BufferPower>();
        int beatingRemCap = _calc5HasCombat ? _calc5BeatingRemCap : int.MaxValue;
        bool skipEnemyTurn = _calc5HasCombat && _calc5SkipEnemyTurn;

        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;
        int nCr = _w.Count(T.Creatures);

        // Map creatureRow -> calc5 foe index when Calc ran
        Span<int> rowToF = stackalloc int[Math.Max(1, nCr)];
        rowToF.Fill(-1);
        if (_calc5HasCombat)
        {
            for (int f = 0; f < _calc5NFoe; f++)
            {
                int er = _calc5FoeRow[f];
                if (er >= 0 && er < rowToF.Length)
                {
                    rowToF[er] = f;
                }
            }
        }

        // Collect MagicBombPower appliers on the acting player (killing applier removes MagicBombPower!)
        IReadOnlyList<PowerModel> playerPowers = pCre.Powers;

        for (int r = 0; r < nCr; r++)
        {
            if (_w.Get(T.Creatures, r, CreatureC.Kind) != CreatureKind.Enemy
                || _w.Get(T.Creatures, r, CreatureC.Alive) != 1)
            {
                continue;
            }
            int ei = r - allyCount;
            Creature? enemy = ei >= 0 && ei < enemies.Count ? enemies[ei] : null;
            int f = rowToF[r];

            int slipAmt = f >= 0 ? _calc5FoeSlippery[f] : (enemy?.GetPowerAmount<SlipperyPower>() ?? 0);
            int maxHits = f >= 0 ? _calc5FoeMaxHits[f] : 0;
            int hpDmgReach = f >= 0 ? _calc5FoeHpDmgReachable[f] : 0;
            int postSlipPoison = f >= 0
                ? _calc5FoePostSlipPoison[f]
                : (enemy != null && !skipEnemyTurn
                    ? (slipAmt > 0 ? CalcPostSlipperyPoisonDmg(enemy, slipAmt) : Math.Max(0, _w.Get(T.Creatures, r, CreatureC.PoisonNextTurn)))
                    : 0);
            int expDmg = f >= 0 ? _calc5FoeExplosive[f] : (enemy?.GetPowerAmount<ExplosivePower>() ?? 0);
            int steamAmt = f >= 0 ? _calc5FoeSteamEruption[f] : (enemy?.GetPowerAmount<SteamEruptionPower>() ?? 0);
            int deathBlowDmg = f >= 0 ? _calc5FoeDeathBlowDmg[f] : 0;
            int sandpitAmt = f >= 0 ? _calc5FoeSandpitAmt[f] : 0;

            if (f < 0 && enemy != null)
            {
                // Calc-OFF fallback for DeathBlowIntent and SandpitPower
                int itOff = _w.Get(T.Creatures, r, CreatureC.IntentOff);
                int itCnt = _w.Get(T.Creatures, r, CreatureC.IntentCnt);
                for (int k = 0; k < itCnt; k++)
                {
                    int ir = itOff + k;
                    if (ir >= 0 && ir < _intentAttacks.Length && _intentAttacks[ir] is DeathBlowIntent)
                    {
                        int d = Math.Max(0, _w.Get(T.Intents, ir, IntentC.DmgSeat0 + seat));
                        int h = Math.Max(1, _w.Get(T.Intents, ir, IntentC.Hits));
                        deathBlowDmg += d * h;
                    }
                }
                IReadOnlyList<PowerModel> ep = enemy.Powers;
                for (int pi = 0; pi < ep.Count; pi++)
                {
                    if (ep[pi] is SandpitPower sp && ReferenceEquals(sp.Target, pCre) && sp.Amount > 0)
                    {
                        sandpitAmt = sandpitAmt == 0 ? sp.Amount : Math.Min(sandpitAmt, sp.Amount);
                    }
                }
            }

            bool cancelsMagicBomb = false;
            if (enemy != null)
            {
                for (int pi = 0; pi < playerPowers.Count; pi++)
                {
                    if (playerPowers[pi] is MagicBombPower mb && ReferenceEquals(mb.Applier, enemy) && mb.Amount > 0)
                    {
                        cancelsMagicBomb = true;
                        break;
                    }
                }
            }

            // Direct-kill ExplosivePower self-loss (fires mid-turn BEFORE EOT block and BEFORE CheckWinCondition!)
            int expSelfNow = expDmg > 0 ? CalcSingleUnpoweredSelfLoss(expDmg, curBlock, intangible, tungstenRod, beatingRemCap, buffers) : 0;
            int expSelfMin = expDmg > 0 ? CalcSingleUnpoweredSelfLoss(expDmg, maxHandBlock, intangible, tungstenRod, beatingRemCap, buffers) : 0;

            int countdown = 0;
            if (deathBlowDmg > 0 || cancelsMagicBomb || (sandpitAmt == 1 && !skipEnemyTurn))
            {
                countdown = 1;
            }
            else if (sandpitAmt > 1)
            {
                countdown = sandpitAmt;
            }

            int flags = 0;
            if (slipAmt > 0)
            {
                flags |= FoeCalc5Flag.HasSlippery;
                if (maxHits >= slipAmt)
                {
                    flags |= FoeCalc5Flag.CanStripAllSlippery;
                }
            }
            if (expDmg > 0)
            {
                flags |= FoeCalc5Flag.HasExplosive;
                if (expSelfNow > 0)
                {
                    flags |= FoeCalc5Flag.DirectKillDealsHpLoss;
                }
                if (expSelfNow >= hp)
                {
                    flags |= FoeCalc5Flag.DirectKillLethalNow;
                }
                if (expSelfMin >= hp)
                {
                    flags |= FoeCalc5Flag.DirectKillLethalEvenMaxBlock;
                }
                if (f >= 0 && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f] || _calc5FoeDiesDoom[f]))
                {
                    int expEndLoss = CalcSingleUnpoweredSelfLoss(expDmg, curBlock + _calc5EndBlock, intangible, tungstenRod, beatingRemCap, buffers);
                    if (expEndLoss >= hp)
                    {
                        flags |= FoeCalc5Flag.ExplosiveKillsPlayerOnTurnEnd;
                    }
                }
            }
            if (deathBlowDmg > 0)
            {
                flags |= FoeCalc5Flag.IsDeathBlowIntent;
            }
            if (steamAmt > 0)
            {
                flags |= FoeCalc5Flag.HasSteamEruption;
            }
            if (sandpitAmt == 1 && !skipEnemyTurn)
            {
                flags |= FoeCalc5Flag.IsSandpitLethalNextTurn;
            }
            if (cancelsMagicBomb)
            {
                flags |= FoeCalc5Flag.CancelsMagicBombOnKill;
            }

            Span<int> row = _w.AddFoeCalc5Row();
            row[FoeCalc5C.OwnerRow] = r;
            row[FoeCalc5C.SlipperyAmt] = Math.Max(0, slipAmt);
            row[FoeCalc5C.MaxHitsReachable] = Math.Max(0, maxHits);
            row[FoeCalc5C.HpDmgReachable] = Math.Max(0, hpDmgReach);
            row[FoeCalc5C.PostSlipPoisonDmg] = Math.Max(0, postSlipPoison);
            row[FoeCalc5C.ExplosiveDmg] = Math.Max(0, expDmg);
            row[FoeCalc5C.ExplosiveSelfLossNow] = Math.Max(0, expSelfNow);
            row[FoeCalc5C.ExplosiveSelfLossMin] = Math.Max(0, expSelfMin);
            row[FoeCalc5C.DeathBlowDmg] = Math.Max(0, deathBlowDmg);
            row[FoeCalc5C.CountdownTurns] = Math.Max(0, countdown);
            row[FoeCalc5C.Flags] = flags;
        }
    }

    // =====================================================================================================
    //  Feature (d): Table 28 CARD_X_CALC (Explicit X-Cost / Star-X Sentinel + EFFECTIVE_X Preview)
    // =====================================================================================================

    private static bool IsPlusOneUpgradedXCard(CardModel card)
    {
        if (!card.IsUpgraded)
        {
            return false;
        }
        return card is Malaise || card is Cascade || card is Tempest || card is MultiCast;
    }

    private void EncodeCardXCalc()
    {
        int nCards = _w.Count(T.Cards);
        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;
        int nCr = _w.Count(T.Creatures);

        for (int r = 0; r < nCards; r++)
        {
            if (_w.Get(T.Cards, r, CardC.Zone) != Zone.Hand)
            {
                continue;
            }
            int cf = _w.Get(T.Cards, r, CardC.CostFlags);
            bool isEnergyX = (cf & CostFlag.CostsX) != 0;
            bool isStarX = (cf & CostFlag.StarX) != 0;
            if (!isEnergyX && !isStarX)
            {
                continue;
            }
            int seat = _w.Get(T.Cards, r, CardC.Seat);
            if (seat < 0 || seat >= _nSeats)
            {
                continue;
            }
            Player player = _run.Players[seat];
            PlayerCombatState? pcs = player.PlayerCombatState;
            if (pcs == null)
            {
                continue;
            }
            int pos = _w.Get(T.Cards, r, CardC.Pos);
            if (pos < 0 || pos >= pcs.Hand.Cards.Count)
            {
                continue;
            }
            CardModel card = pcs.Hand.Cards[pos];

            int chemXBonus = 0;
            IReadOnlyList<RelicModel> rels = player.Relics;
            for (int ri = 0; ri < rels.Count; ri++)
            {
                if (rels[ri] is ChemicalX cx)
                {
                    chemXBonus += Math.Max(0, cx.DynamicVars["Increase"].IntValue);
                }
            }
            int rawRes = isEnergyX
                ? Math.Max(0, _w.Get(T.Seats, seat, SeatC.Energy))
                : Math.Max(0, _w.Get(T.Seats, seat, SeatC.Stars));
            bool plusOne = IsPlusOneUpgradedXCard(card);
            int baseX = rawRes + chemXBonus;
            int effX = baseX + (plusOne ? 1 : 0);

            bool isHdDoubled = false;
            int effHits = effX;
            if (card is HeavenlyDrill hd)
            {
                int thresh = Math.Max(1, hd.DynamicVars.Energy.IntValue);
                if (baseX >= thresh)
                {
                    isHdDoubled = true;
                    effHits = baseX * 2;
                }
            }
            int replayMult = 1 + Math.Max(0, _w.Get(T.Cards, r, CardC.ReplayCount));
            int totalHits = Math.Max(0, effHits) * replayMult;

            bool isRetain = card.Keywords.Contains(CardKeyword.Retain) || card.ShouldRetainThisTurn;
            bool isExhaust = card.Keywords.Contains(CardKeyword.Exhaust) || card.ExhaustOnNextPlay;
            bool isPlayable = (_w.Get(T.Cards, r, CardC.HandFlags) & HandFlag.CanPlay) != 0;

            int bestFoeRow = -1;
            int bestTotalDmg = 0;
            bool canKillBest = false;

            bool hasDmg = card.DynamicVars.TryGetValue("Damage", out DynamicVar? dv0) && dv0 is DamageVar;
            if (hasDmg && totalHits > 0)
            {
                DamageVar dmgVar = (DamageVar)dv0!;
                for (int cr = 0; cr < nCr; cr++)
                {
                    if (_w.Get(T.Creatures, cr, CreatureC.Kind) != CreatureKind.Enemy
                        || _w.Get(T.Creatures, cr, CreatureC.Alive) != 1
                        || _w.Get(T.Creatures, cr, CreatureC.Hittable) != 1)
                    {
                        continue;
                    }
                    int ei = cr - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    decimal mod = _hooks.ModifyDamage(_run, _cs, enemy, player.Creature, dmgVar.BaseValue, dmgVar.Props, card, null, ModifyDamageHookType.All, CardPreviewMode.Normal);
                    int perHit = Math.Max(0, (int)mod);
                    int eBlock = Math.Max(0, _w.Get(T.Creatures, cr, CreatureC.Block));
                    int ehp = _w.Get(T.Creatures, cr, CreatureC.Hp);
                    int slip = enemy.GetPowerAmount<SlipperyPower>();
                    int totD;
                    int hpD;
                    if (slip > 0)
                    {
                        int curB = eBlock;
                        int curS = slip;
                        int bL = 0, hL = 0;
                        for (int h = 0; h < totalHits; h++)
                        {
                            int b = Math.Min(curB, perHit);
                            curB -= b; bL += b;
                            int rem = perHit - b;
                            if (rem <= 0) continue;
                            if (curS > 0) { hL += 1; curS--; }
                            else { hL += rem; }
                        }
                        totD = bL + hL;
                        hpD = hL;
                    }
                    else
                    {
                        // Still respect single-hit caps (Intangible/Buffer/HardenedShell) via GetDamageResultsPreview for 1 hit
                        int hardShell = enemy.GetPowerAmount<HardenedShellPower>();
                        int buf = enemy.GetPowerAmount<BufferPower>();
                        bool eIntang = enemy.HasPower<IntangiblePower>();
                        int curB = eBlock;
                        int curBuf = buf;
                        int curHs = hardShell > 0 ? hardShell : int.MaxValue;
                        int bL = 0, hL = 0;
                        for (int h = 0; h < totalHits; h++)
                        {
                            int d = eIntang && perHit > 1 ? 1 : perHit;
                            int b = Math.Min(curB, d);
                            curB -= b; bL += b;
                            int rem = d - b;
                            if (rem <= 0) continue;
                            if (curBuf > 0) { curBuf--; continue; }
                            if (curHs != int.MaxValue)
                            {
                                rem = Math.Min(rem, curHs);
                                curHs -= rem;
                            }
                            hL += rem;
                        }
                        totD = bL + hL;
                        hpD = hL;
                    }

                    bool kills = ehp >= 0 && hpD >= ehp && !IsFoeDeathOrUnmodeledGuarded(enemy) && Hook.ShouldDie(_run, _cs, enemy, out _);
                    if (bestFoeRow < 0 || (kills && !canKillBest) || (kills == canKillBest && totD > bestTotalDmg))
                    {
                        bestFoeRow = cr;
                        bestTotalDmg = totD;
                        canKillBest = kills;
                    }
                }
            }
            else if (Options.Calc6Truth && (card is MultiCast || card is Tempest) && effX > 0)
            {
                CalcCardXOrbPreview(player, pcs, card, effX, replayMult, out bestFoeRow, out bestTotalDmg, out canKillBest);
            }

            int flags = 0;
            if (isEnergyX) flags |= CardXCalcFlag.IsEnergyX;
            if (isStarX) flags |= CardXCalcFlag.IsStarX;
            if (effX == 0)
            {
                flags |= CardXCalcFlag.IsZeroEffectX;
                if (isRetain || isExhaust)
                {
                    flags |= CardXCalcFlag.IsZeroEffectRetainOrExhaust;
                }
            }
            if (chemXBonus > 0) flags |= CardXCalcFlag.HasChemicalX;
            if (plusOne) flags |= CardXCalcFlag.HasPlusOneUpgrade;
            if (isRetain) flags |= CardXCalcFlag.IsRetain;
            if (isExhaust) flags |= CardXCalcFlag.IsExhaust;
            if (isHdDoubled) flags |= CardXCalcFlag.IsHeavenlyDrillDoubled;
            if (canKillBest) flags |= CardXCalcFlag.CanKillBestFoe;
            if (isPlayable) flags |= CardXCalcFlag.IsPlayable;

            Span<int> row = _w.AddCardXCalcRow();
            row[CardXCalcC.OwnerCardRow] = r;
            row[CardXCalcC.CostSentinel] = isEnergyX ? CardXSentinel.EnergyX : CardXSentinel.StarX;
            row[CardXCalcC.RawResource] = rawRes;
            row[CardXCalcC.EffectiveX] = Math.Max(0, effX);
            row[CardXCalcC.EffectiveHits] = Math.Max(0, totalHits);
            row[CardXCalcC.BestFoeRow] = bestFoeRow;
            row[CardXCalcC.TotalDmgBestFoe] = Math.Max(0, bestTotalDmg);
            row[CardXCalcC.Flags] = flags;
        }
    }

    private bool IsFoeDeathOrUnmodeledGuarded(Creature enemy, bool allowAdaptable = false)
    {
        IReadOnlyList<PowerModel> ep = enemy.Powers;
        for (int i = 0; i < ep.Count; i++)
        {
            PowerModel pw = ep[i];
            if (pw is HardToKillPower or CurlUpPower or IllusionPower or SteamEruptionPower)
            {
                return true;
            }
            if (pw is AdaptablePower && !allowAdaptable)
            {
                return true;
            }
            if (pw is SkittishPower sk && !sk.HasGainedBlockThisTurn)
            {
                return true;
            }
            if (pw is ReattachPower)
            {
                int aliveReattach = 0;
                List<Creature> enemies = _cs!._enemies;
                for (int j = 0; j < enemies.Count; j++)
                {
                    if (enemies[j].IsAlive && enemies[j].HasPower<ReattachPower>()) aliveReattach++;
                }
                if (aliveReattach >= 2) return true;
            }
        }
        return false;
    }

    // =====================================================================================================
    //  Feature (a): Table 27 POT_CALC (Deterministic Combat Potion Counterfactual Previews)
    // =====================================================================================================

    private int CalcPotionHitDamage(Player player, Creature target, decimal baseDmg, ValueProp props, out int hpLost)
    {
        decimal mod = _hooks.ModifyDamage(_run, _cs, target, player.Creature, baseDmg, props, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
        List<DamageResult> results = CreatureCmd.GetDamageResultsPreview(_run, _cs, target, mod, props, player.Creature, null!, DamagePreviewTiming.Immediate);
        int tot = 0;
        int unblk = 0;
        for (int i = 0; i < results.Count; i++)
        {
            tot += results[i].TotalDamage + results[i].OverkillDamage;
            unblk += results[i].UnblockedDamage + results[i].OverkillDamage;
        }
        hpLost = Math.Max(0, unblk);
        return Math.Max(0, tot);
    }

    private int SimCalc5Loss(
        int midTurnBlock, int eotBlock, bool intangible, int buffers, int ostyHp, int thorns,
        bool skipEnemyTurn,
        ReadOnlySpan<int> overrideHitDmg,
        ReadOnlySpan<bool> foeDeadOverride,
        int extraSelfUnpoweredDmg,
        ReadOnlySpan<int> extraExplosiveHits)
    {
        if (!_calc5HasCombat)
        {
            return 0;
        }
        int curBlock = Math.Max(0, midTurnBlock);
        int curWuppy = _calc5WuppyHp;
        int curOsty = Math.Max(0, ostyHp);
        int curBuf = Math.Max(0, buffers);
        int curRemCap = _calc5BeatingRemCap;
        int totalLoss = 0;
        int playerHp = _calc5Hp;

        void ApplyOne(int dmg, bool powered, bool unblockable, out int blocked)
        {
            blocked = 0;
            int rem = dmg;
            if (rem <= 0) return;
            if (intangible && rem > 1) rem = 1;
            if (powered && curWuppy > 0)
            {
                int w = Math.Min(curWuppy, rem);
                curWuppy -= w; rem -= w;
                if (rem <= 0) return;
            }
            if (!unblockable)
            {
                int b = Math.Min(curBlock, rem);
                curBlock -= b; rem -= b; blocked = b;
            }
            if (rem <= 0) return;
            if (powered && curOsty > 0)
            {
                int o = Math.Min(curOsty, rem);
                curOsty -= o; rem -= o;
                if (rem <= 0) return;
            }
            if (_calc5TungstenRod && rem > 0) rem = Math.Max(0, rem - 1);
            if (curRemCap != int.MaxValue && rem > curRemCap) rem = curRemCap;
            if (rem > 0 && curBuf > 0) { curBuf--; rem = 0; }
            if (rem > 0)
            {
                totalLoss += rem;
                if (curRemCap != int.MaxValue) curRemCap = Math.Max(0, curRemCap - rem);
            }
        }

        // Immediate mid-turn hits from FoulPotion / direct ExplosivePower kills fire BEFORE end-of-turn block (Plating/Frost/Orichalcum)!
        if (extraSelfUnpoweredDmg > 0)
        {
            ApplyOne(extraSelfUnpoweredDmg, powered: false, unblockable: false, out _);
            if (totalLoss >= playerHp) return totalLoss;
        }
        for (int ei = 0; ei < extraExplosiveHits.Length; ei++)
        {
            if (extraExplosiveHits[ei] > 0)
            {
                ApplyOne(extraExplosiveHits[ei], powered: false, unblockable: false, out _);
                if (totalLoss >= playerHp) return totalLoss;
            }
        }
        // Now add end-of-turn block before EOT & enemy hits
        curBlock += Math.Max(0, eotBlock);

        int nFoe = _calc5NFoe;
        bool doThorns = (thorns > 0 || _calc5Reflect > 0 || _calc5FlameBarrier > 0) && nFoe > 0;
        Span<int> simHp = stackalloc int[doThorns ? nFoe : 0];
        Span<int> simBlk = stackalloc int[doThorns ? nFoe : 0];
        Span<bool> simDead = stackalloc bool[doThorns ? nFoe : 0];
        if (doThorns)
        {
            for (int f = 0; f < nFoe; f++)
            {
                simHp[f] = _calc5FoeHp[f];
                simBlk[f] = _calc5FoeBlock[f];
                simDead[f] = !foeDeadOverride.IsEmpty && foeDeadOverride[f];
            }
        }

        int nHits = _calc5NHits;
        bool useOverride = !overrideHitDmg.IsEmpty;
        if (_calc5PlayerDoom > 0)
        {
            for (int i = 0; i < nHits; i++)
            {
                if (!_calc5HitBeforePlayerDoom[i]) continue;
                int d = useOverride ? overrideHitDmg[i] : _calc5HitDmg[i];
                ApplyOne(d, _calc5HitPowered[i], _calc5HitUnblockable[i], out _);
            }
            if (playerHp - totalLoss <= _calc5PlayerDoom) return playerHp;
        }

        for (int i = 0; i < nHits; i++)
        {
            if (_calc5PlayerDoom > 0 && _calc5HitBeforePlayerDoom[i]) continue;
            int sf = _calc5HitSourceFoe[i];
            if (skipEnemyTurn && sf >= 0) continue;
            if (sf >= 0 && !foeDeadOverride.IsEmpty && foeDeadOverride[sf]) continue;
            if (doThorns && sf >= 0 && simDead[sf]) continue;

            if (doThorns && thorns > 0 && _calc5HitPowered[i] && sf >= 0 && _calc5FoeCanDie[sf] && !simDead[sf])
            {
                int td = thorns;
                int tb = Math.Min(simBlk[sf], td);
                simBlk[sf] -= tb; td -= tb;
                simHp[sf] -= td;
                if (simHp[sf] <= 0)
                {
                    simDead[sf] = true;
                    if (_calc5FoeExplosive[sf] > 0)
                    {
                        ApplyOne(_calc5FoeExplosive[sf], powered: false, unblockable: false, out _);
                    }
                }
            }
            int dmg = useOverride ? overrideHitDmg[i] : _calc5HitDmg[i];
            ApplyOne(dmg, _calc5HitPowered[i], _calc5HitUnblockable[i], out int blocked);
            if (doThorns && _calc5HitPowered[i] && sf >= 0 && _calc5FoeCanDie[sf] && !simDead[sf])
            {
                int back = (_calc5Reflect > 0 && blocked > 0 ? _calc5Reflect : 0) + _calc5FlameBarrier;
                if (back > 0)
                {
                    int tb = Math.Min(simBlk[sf], back);
                    simBlk[sf] -= tb; back -= tb;
                    simHp[sf] -= back;
                    if (simHp[sf] <= 0)
                    {
                        simDead[sf] = true;
                        if (_calc5FoeExplosive[sf] > 0)
                        {
                            ApplyOne(_calc5FoeExplosive[sf], powered: false, unblockable: false, out _);
                        }
                    }
                }
            }
        }
        return totalLoss;
    }

    /// <summary>
    /// Estimates extra hand block reachable if player gains +extraEnergy or +extraDex (for EnergyPotion / DexterityPotion / SpeedPotion / FyshOil).
    /// Strictly uses live hand cards (zero DrawPile reads, zero mutations).
    /// </summary>
    private int EstimateBonusHandBlock(Player player, PlayerCombatState pcs, int extraEnergy, int extraDex)
    {
        if (!_calc5HasCombat || !_calc5PlayerSide || _calc5Limits.MaxCards <= 0)
        {
            return 0;
        }
        IReadOnlyList<CardModel> hand = pcs.Hand.Cards;
        if (hand.Count == 0)
        {
            return 0;
        }
        int bonus = 0;
        if (extraDex > 0)
        {
            // Each playable block card we can afford gains +extraDex per block gain (respecting energy & card cap)
            int remE = _calc5Energy + extraEnergy;
            int remC = _calc5Limits.MaxCards;
            int remSkl = _calc5Limits.MaxSkills;
            for (int i = 0; i < hand.Count && remC > 0; i++)
            {
                CardModel c = hand[i];
                if (!c.GainsBlock || c.EnergyCost.CostsX || c.HasStarCostX) continue;
                if (c.Type == CardType.Skill && remSkl <= 0) continue;
                int cost = Math.Max(0, _hooks.EnergyCost(c));
                if (cost > remE) continue;
                remE -= cost;
                remC--;
                if (c.Type == CardType.Skill) remSkl--;
                int reps = 1 + Math.Max(0, c.GetEnchantedReplayCount());
                bonus += extraDex * reps;
            }
        }
        else if (extraEnergy > 0)
        {
            // Compare simple 0/1 knapsack of playable hand block cards at (energy + extraEnergy) vs (energy)
            int SolveSimpleBlock(int budget)
            {
                Span<int> dp = stackalloc int[Math.Min(budget + 1, 32)];
                dp.Clear();
                int maxB = dp.Length - 1;
                for (int i = 0; i < hand.Count; i++)
                {
                    CardModel c = hand[i];
                    if (!c.GainsBlock || c.EnergyCost.CostsX || c.HasStarCostX) continue;
                    if (c.Type == CardType.Skill && _calc5Limits.MaxSkills <= 0) continue;
                    int cost = Math.Max(0, _hooks.EnergyCost(c));
                    if (cost > maxB) continue;
                    int blk = 0;
                    if (c.DynamicVars.TryGetValue("Block", out DynamicVar? bv0) && bv0 is BlockVar bv)
                    {
                        blk = (int)Math.Max(0m, _hooks.ModifyBlock(_cs!, player.Creature, bv.BaseValue, bv.Props, c, null));
                    }
                    else if (c.DynamicVars.TryGetValue("CalculatedBlock", out DynamicVar? cbv0) && cbv0 is CalculatedBlockVar cbv)
                    {
                        blk = (int)Math.Max(0m, _hooks.ModifyBlock(_cs!, player.Creature, cbv.Calculate(null), cbv.Props, c, null));
                    }
                    if (blk <= 0) continue;
                    blk *= 1 + Math.Max(0, c.GetEnchantedReplayCount());
                    for (int e = maxB; e >= cost; e--)
                    {
                        int cand = dp[e - cost] + blk;
                        if (cand > dp[e]) dp[e] = cand;
                    }
                }
                return dp[maxB];
            }
            int baseSimple = SolveSimpleBlock(_calc5Energy);
            int plusSimple = SolveSimpleBlock(_calc5Energy + extraEnergy);
            bonus = Math.Max(0, plusSimple - baseSimple);
        }
        return bonus;
    }

    private void EncodePotCalc()
    {
        int nPots = _w.Count(T.Potions);
        if (nPots == 0)
        {
            return;
        }
        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;
        int nCr = _w.Count(T.Creatures);

        // Pre-index living hittable enemies for fast potion evaluation
        Span<int> foeRows = stackalloc int[SchemaX1.FoeMaxRows];
        int nLivingFoes = 0;
        if (_calc5HasCombat)
        {
            nLivingFoes = _calc5NFoe;
            for (int f = 0; f < nLivingFoes; f++) foeRows[f] = _calc5FoeRow[f];
        }
        else
        {
            for (int r = 0; r < nCr && nLivingFoes < SchemaX1.FoeMaxRows; r++)
            {
                if (_w.Get(T.Creatures, r, CreatureC.Kind) == CreatureKind.Enemy && _w.Get(T.Creatures, r, CreatureC.Alive) == 1)
                {
                    foeRows[nLivingFoes++] = r;
                }
            }
        }

        // Count held potions per seat (for BeltBuckle last-potion +2 Dex!)
        Span<int> heldCountBySeat = stackalloc int[4];
        heldCountBySeat.Clear();
        for (int pr = 0; pr < nPots; pr++)
        {
            if (_w.Get(T.Potions, pr, PotionC.Zone) == ItemZone.Owned)
            {
                int ps = _w.Get(T.Potions, pr, PotionC.Seat);
                if ((uint)ps < 4u) heldCountBySeat[ps]++;
            }
        }

        Span<int> hitOverride = stackalloc int[Math.Max(1, _calc5NHits)];
        Span<bool> foeDeadOverride = stackalloc bool[Math.Max(1, nLivingFoes)];
        Span<int> extraExpHits = stackalloc int[Math.Max(1, nLivingFoes)];
        Span<int> directPotHpDmg = stackalloc int[Math.Max(1, nLivingFoes)];

        // Calc6r4 (H4): precompute per-foe MinionPower (secondary), AdaptablePower, and stop-combat-end metadata once.
        Span<bool> foeIsSecondary = stackalloc bool[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Span<bool> foeIsAdaptable = stackalloc bool[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        Span<bool> foeStopsCombatEnd = stackalloc bool[Options.Calc6Truth ? SchemaX1.FoeMaxRows : 0];
        int nPrimaryFoes = 0;
        bool hasDeadStopCombat = false;
        bool usePrimaryRule = false;
        bool allReqCanEnd = false;
        if (Options.Calc6Truth && nLivingFoes > 0)
        {
            foeIsSecondary.Clear();
            foeIsAdaptable.Clear();
            foeStopsCombatEnd.Clear();
            int aliveReattach = 0;
            for (int j = 0; j < enemies.Count; j++)
            {
                if (enemies[j].IsAlive)
                {
                    if (FindPowerFast<ReattachPower>(enemies[j]) != null) aliveReattach++;
                }
                else if (HasStopCombatPower(enemies[j]))
                {
                    hasDeadStopCombat = true;
                }
            }
            for (int f = 0; f < nLivingFoes; f++)
            {
                int ei = foeRows[f] - allyCount;
                if (ei < 0 || ei >= enemies.Count) continue;
                Creature en = enemies[ei];
                ScanEnemyCalc6Powers(en, out EnemyCalc6Powers ep);
                foeIsSecondary[f] = ep.HasMinion;
                foeIsAdaptable[f] = ep.HasAdaptable;
                foeStopsCombatEnd[f] = ep.HasAdaptable || ep.HasSteamEruption || ep.HasIllusion
                    || (ep.HasReattach && aliveReattach >= 2) || HasStopCombatPower(en);
                if (!ep.HasMinion) nPrimaryFoes++;
            }
            usePrimaryRule = nPrimaryFoes > 0 && !hasDeadStopCombat;
            allReqCanEnd = !hasDeadStopCombat;
            for (int f = 0; f < nLivingFoes; f++)
            {
                bool req = usePrimaryRule ? !foeIsSecondary[f] : true;
                if (req && foeStopsCombatEnd[f])
                {
                    allReqCanEnd = false;
                    break;
                }
            }
        }
        int reqTotalFoes = usePrimaryRule ? nPrimaryFoes : nLivingFoes;

        for (int pr = 0; pr < nPots; pr++)
        {
            if (_w.Get(T.Potions, pr, PotionC.Zone) != ItemZone.Owned)
            {
                continue;
            }
            int seat = _w.Get(T.Potions, pr, PotionC.Seat);
            int slot = _w.Get(T.Potions, pr, PotionC.Slot);
            if (seat < 0 || seat >= _nSeats)
            {
                continue;
            }
            Player player = _run.Players[seat];
            PlayerCombatState? pcs = player.PlayerCombatState;
            IReadOnlyList<PotionModel?> pSlots = player.PotionSlots;
            if (pcs == null || slot < 0 || slot >= pSlots.Count)
            {
                continue;
            }
            PotionModel? pot = pSlots[slot];
            if (pot == null)
            {
                continue;
            }

            bool isSeatCalc = _calc5HasCombat && seat == _calc5Seat;
            Creature pCre = player.Creature;
            int hp = isSeatCalc ? _calc5Hp : Math.Max(1, pCre.CurrentHp);
            int maxHp = Math.Max(1, pCre.MaxHp);
            int curBlock = isSeatCalc ? _calc5Block : Math.Max(0, pCre.Block);
            int baseEndBlock = isSeatCalc ? _calc5EndBlock : 0;
            int baseBlockReach = isSeatCalc ? _calc5BlockReachable : 0;
            int baseMidTurnBlock = curBlock + baseBlockReach;
            int baseLossMin = isSeatCalc ? _calc5LossMin : 0;
            bool baseLethalUnav = isSeatCalc && baseLossMin >= hp;
            int baseFoeKills = 0;
            int baseReqKills = 0;
            int baseReqPassiveKills = 0;
            bool anySecondaryAttacking = false;
            if (isSeatCalc)
            {
                for (int f = 0; f < nLivingFoes; f++)
                {
                    if (_calc5FoeKillBeforeAct[f]) baseFoeKills++;
                    if (Options.Calc6Truth)
                    {
                        bool req = usePrimaryRule ? !foeIsSecondary[f] : true;
                        if (req)
                        {
                            if (_calc5FoeKillBeforeAct[f]) baseReqKills++;
                            if (!foeStopsCombatEnd[f] && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f])) baseReqPassiveKills++;
                        }
                        if (foeIsSecondary[f] && _calc5FoeIncoming[f] > 0) anySecondaryAttacking = true;
                    }
                }
            }

            int pWireFlags = _w.Get(T.Potions, pr, PotionC.Flags);
            bool isAuto = pot.Usage == PotionUsage.Automatic || pot is FairyInABottle;
            bool isQueued = (pWireFlags & PotionFlag.Queued) != 0;
            bool usable = !isAuto && !isQueued && ((pWireFlags & PotionFlag.Usable) != 0 || (pot.Usage is PotionUsage.CombatOnly or PotionUsage.AnyTime && _cs.CurrentSide == CombatSide.Player));

            int bestTargetRow = -1;
            int dmgSingle = 0;
            int dmgAoe = 0;
            int blockGain = 0;
            int healGain = 0;
            int immediateHeal = 0;
            int energyGain = 0;
            int drawGain = 0;
            int vulnAmt = 0;
            int weakAmt = 0;
            int strGain = 0;
            int dexGain = 0;
            int poisonAmt = 0;
            int auxAmt = 0;
            int hpLossMinWithPot = baseLossMin;
            int foeKillsWithPot = baseFoeKills;
            int flags = 0;
            if (usable) flags |= PotCalcFlag.Usable;
            if (isAuto) flags |= PotCalcFlag.IsAutomatic;

            bool hasNoDraw = isSeatCalc ? _calc5HasNoDraw : pCre.HasPower<NoDrawPower>();
            int handCnt = Math.Max(0, _w.Get(T.Seats, seat, SeatC.HandCount));
            int drawCnt = Math.Max(0, _w.Get(T.Seats, seat, SeatC.DrawCount));
            int discCnt = Math.Max(0, _w.Get(T.Seats, seat, SeatC.DiscardCount));
            int handFree = Math.Max(0, CardPile.MaxCardsInHand - handCnt);

            // Relic synergies on potion use in combat (ReptileTrinket +3 temp Str, BeltBuckle +2 Dex when last potion)
            if (usable)
            {
                IReadOnlyList<RelicModel> rels = player.Relics;
                for (int ri = 0; ri < rels.Count; ri++)
                {
                    if (rels[ri] is ReptileTrinket rt)
                    {
                        strGain += Math.Max(0, rt.DynamicVars.Strength.IntValue);
                    }
                    else if (rels[ri] is BeltBuckle bb && heldCountBySeat[seat] == 1)
                    {
                        dexGain += Math.Max(0, bb.DynamicVars.Dexterity.IntValue);
                    }
                }
            }

            bool directKill = false;
            bool lethalEnabling = false;
            bool killsAttacker = false;
            bool potKillsAllRequired = false;
            bool blockedByArtifact = false;
            bool deterministic = false;
            directPotHpDmg.Clear();

            // ---- Classify and evaluate all 54 STS2 v0.114.0 potions ----
            if (pot is FirePotion || pot is PotionShapedRock)
            {
                deterministic = true;
                DamageVar dv = pot.DynamicVars.Damage;
                int bestScore = -1;
                int bestF = -1;
                int bestFoeHpLost = 0;
                bool bestDirectKill = false;
                bool bestEnablesKill = false;
                bool bestDkWinsCombat = false;
                bool bestEnablesWinsCombat = false;
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int tot = CalcPotionHitDamage(player, enemy, dv.BaseValue, dv.Props, out int hpL);
                    directPotHpDmg[f] = hpL;
                    int ehp = _w.Get(T.Creatures, er, CreatureC.Hp);
                    bool canDie = ehp >= 0 && !IsFoeDeathOrUnmodeledGuarded(enemy, allowAdaptable: Options.Calc6Truth) && Hook.ShouldDie(_run, _cs, enemy, out _);
                    bool dk = canDie && hpL >= ehp;
                    bool prevKill = isSeatCalc && (_calc5FoeKillBeforeAct[f]
                        || (Options.Calc6Truth && foeIsAdaptable[f] && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f])));
                    bool enables = dk || (canDie && isSeatCalc && !prevKill && (hpL + _calc5FoeHpDmgReachable[f] + _calc5FoePostSlipPoison[f]) >= ehp);
                    bool dkWinsCombat = false;
                    bool enablesWinsCombat = false;
                    if (Options.Calc6Truth && allReqCanEnd && reqTotalFoes > 0)
                    {
                        bool reqF = usePrimaryRule ? !foeIsSecondary[f] : true;
                        bool alreadyReq = isSeatCalc && _calc5FoeKillBeforeAct[f];
                        bool alreadyReqPass = isSeatCalc && !foeStopsCombatEnd[f] && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f]);
                        int reqWithEn = baseReqKills + (reqF && !alreadyReq ? 1 : 0);
                        int reqWithDk = baseReqPassiveKills + (reqF && !alreadyReqPass ? 1 : 0);
                        enablesWinsCombat = enables && reqWithEn >= reqTotalFoes;
                        dkWinsCombat = dk && reqWithDk >= reqTotalFoes;
                    }
                    int inc = isSeatCalc ? _calc5FoeIncoming[f] : 0;
                    int score = (dkWinsCombat ? 2_000_000 : 0) + (enablesWinsCombat ? 750_000 : 0)
                        + (dk && inc > 0 ? 1_000_000 : 0) + (dk ? 500_000 : 0) + (enables && inc > 0 ? 250_000 : 0) + (enables ? 100_000 : 0) + tot;
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestF = f;
                        bestTargetRow = er;
                        dmgSingle = tot;
                        dmgAoe = tot;
                        bestFoeHpLost = hpL;
                        bestDirectKill = dk;
                        bestEnablesKill = enables;
                        bestDkWinsCombat = dkWinsCombat;
                        bestEnablesWinsCombat = enablesWinsCombat;
                    }
                }
                if (bestF >= 0)
                {
                    directKill = bestDirectKill;
                    bool bestPrev = isSeatCalc && (_calc5FoeKillBeforeAct[bestF]
                        || (Options.Calc6Truth && foeIsAdaptable[bestF] && (_calc5FoeDiesOrb[bestF] || _calc5FoeDiesPoison[bestF])));
                    bool bestStopsEnd = Options.Calc6Truth && foeStopsCombatEnd[bestF];
                    if (bestEnablesKill && !bestPrev)
                    {
                        lethalEnabling = true;
                        if (!bestStopsEnd)
                        {
                            foeKillsWithPot = Math.Min(nLivingFoes, baseFoeKills + 1);
                        }
                    }
                    if (bestEnablesWinsCombat)
                    {
                        potKillsAllRequired = true;
                        foeKillsWithPot = nLivingFoes;
                    }
                    if ((bestDirectKill || bestEnablesKill) && isSeatCalc
                        && (_calc5FoeIncoming[bestF] > 0 || (bestEnablesWinsCombat && anySecondaryAttacking)))
                    {
                        killsAttacker = true;
                    }
                    if (isSeatCalc && bestDirectKill)
                    {
                        foeDeadOverride.Clear();
                        foeDeadOverride[bestF] = true;
                        int nExp = 0;
                        if (_calc5FoeExplosive[bestF] > 0) extraExpHits[nExp++] = _calc5FoeExplosive[bestF];
                        if (bestDkWinsCombat && usePrimaryRule)
                        {
                            for (int m = 0; m < nLivingFoes; m++)
                            {
                                if (foeIsSecondary[m] && !foeDeadOverride[m])
                                {
                                    foeDeadOverride[m] = true;
                                    if (_calc5FoeExplosive[m] > 0 && nExp < extraExpHits.Length) extraExpHits[nExp++] = _calc5FoeExplosive[m];
                                }
                            }
                        }
                        hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                            _calc5SkipEnemyTurn, default, foeDeadOverride[..nLivingFoes], 0, extraExpHits[..nExp]);
                    }
                }
            }
            else if (pot is ExplosiveAmpoule || pot is FoulPotion)
            {
                deterministic = true;
                bool isFoul = pot is FoulPotion;
                if (isFoul) flags |= PotCalcFlag.SelfDamaging;
                DamageVar dv = pot.DynamicVars.Damage;
                foeDeadOverride.Clear();
                int nExp = 0;
                int killsNow = 0;
                int newKills = 0;
                int reqKillsEnables = 0;
                int reqKillsDirect = 0;
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    bool reqF = !Options.Calc6Truth || (usePrimaryRule ? !foeIsSecondary[f] : true);
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1)
                    {
                        if (Options.Calc6Truth && reqF && isSeatCalc)
                        {
                            if (_calc5FoeKillBeforeAct[f]) reqKillsEnables++;
                            if (!foeStopsCombatEnd[f] && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f])) reqKillsDirect++;
                        }
                        continue;
                    }
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int tot = CalcPotionHitDamage(player, enemy, dv.BaseValue, dv.Props, out int hpL);
                    directPotHpDmg[f] = hpL;
                    dmgAoe += tot;
                    if (tot > dmgSingle)
                    {
                        dmgSingle = tot;
                        bestTargetRow = er;
                    }
                    int ehp = _w.Get(T.Creatures, er, CreatureC.Hp);
                    bool canDie = ehp >= 0 && !IsFoeDeathOrUnmodeledGuarded(enemy, allowAdaptable: Options.Calc6Truth) && Hook.ShouldDie(_run, _cs, enemy, out _);
                    bool dk = canDie && hpL >= ehp;
                    bool prevKill = isSeatCalc && (_calc5FoeKillBeforeAct[f]
                        || (Options.Calc6Truth && foeIsAdaptable[f] && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f])));
                    bool enables = dk || (canDie && isSeatCalc && !prevKill && (hpL + _calc5FoeHpDmgReachable[f] + _calc5FoePostSlipPoison[f]) >= ehp);
                    bool stopsEnd = Options.Calc6Truth && foeStopsCombatEnd[f];
                    if (dk)
                    {
                        directKill = true;
                        foeDeadOverride[f] = true;
                        if (isSeatCalc && _calc5FoeExplosive[f] > 0 && nExp < extraExpHits.Length) extraExpHits[nExp++] = _calc5FoeExplosive[f];
                    }
                    if (enables || prevKill)
                    {
                        if (!stopsEnd) killsNow++;
                        if (!prevKill)
                        {
                            lethalEnabling = true;
                            if (!stopsEnd) newKills++;
                        }
                    }
                    if (Options.Calc6Truth && reqF)
                    {
                        if (enables || (isSeatCalc && _calc5FoeKillBeforeAct[f])) reqKillsEnables++;
                        if (dk || (isSeatCalc && !stopsEnd && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f]))) reqKillsDirect++;
                    }
                    if ((dk || enables) && isSeatCalc && _calc5FoeIncoming[f] > 0)
                    {
                        killsAttacker = true;
                    }
                }
                foeKillsWithPot = isSeatCalc ? Math.Max(baseFoeKills, killsNow) : newKills;
                bool aoeEnablesWinsCombat = Options.Calc6Truth && allReqCanEnd && reqTotalFoes > 0
                    && reqKillsEnables >= reqTotalFoes && (directKill || lethalEnabling);
                bool aoeDirectWinsCombat = Options.Calc6Truth && allReqCanEnd && reqTotalFoes > 0
                    && directKill && reqKillsDirect >= reqTotalFoes;
                if (aoeEnablesWinsCombat)
                {
                    potKillsAllRequired = true;
                    foeKillsWithPot = nLivingFoes;
                    if (isSeatCalc && anySecondaryAttacking) killsAttacker = true;
                }
                if (aoeDirectWinsCombat && usePrimaryRule)
                {
                    for (int m = 0; m < nLivingFoes; m++)
                    {
                        if (foeIsSecondary[m] && !foeDeadOverride[m])
                        {
                            foeDeadOverride[m] = true;
                            if (isSeatCalc && _calc5FoeExplosive[m] > 0 && nExp < extraExpHits.Length) extraExpHits[nExp++] = _calc5FoeExplosive[m];
                        }
                    }
                }
                if (isSeatCalc && (directKill || isFoul))
                {
                    int selfDmg = isFoul ? Math.Max(0, dv.IntValue) : 0;
                    hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                        _calc5SkipEnemyTurn, default, foeDeadOverride[..nLivingFoes], selfDmg, extraExpHits[..nExp]);
                }
            }
            else if (pot is BlockPotion || pot is ShipInABottle || pot is Fortifier || pot is HeartOfIron)
            {
                deterministic = true;
                int addBlockNow = 0;
                int addEotBlock = 0;
                if (pot is BlockPotion)
                {
                    BlockVar bv = pot.DynamicVars.Block;
                    addBlockNow = (int)Math.Max(0m, _hooks.ModifyBlock(_cs, pCre, bv.BaseValue, bv.Props, null, null));
                }
                else if (pot is ShipInABottle)
                {
                    BlockVar bv = pot.DynamicVars.Block;
                    addBlockNow = (int)Math.Max(0m, _hooks.ModifyBlock(_cs, pCre, bv.BaseValue, bv.Props, null, null));
                    auxAmt = Math.Max(0, bv.IntValue); // next turn block
                }
                else if (pot is Fortifier)
                {
                    addBlockNow = (int)Math.Max(0m, _hooks.ModifyBlock(_cs, pCre, curBlock * 2m, ValueProp.Unpowered, null, null));
                }
                else if (pot is HeartOfIron)
                {
                    int rawPlating = Math.Max(0, pot.DynamicVars["PlatingPower"].IntValue);
                    addEotBlock = isSeatCalc && _calc5ShadowmeldAmt > 0 ? ApplyShadowmeld(rawPlating, _calc5ShadowmeldAmt) : rawPlating;
                }
                blockGain = addBlockNow + addEotBlock;
                if (isSeatCalc && blockGain > 0)
                {
                    int newMid = baseMidTurnBlock + addBlockNow;
                    int newEot = baseEndBlock + addEotBlock;
                    // Check if Orichalcum was previously active at block==0 and now deactivated
                    if (addBlockNow > 0 && curBlock == 0 && baseBlockReach == 0 && (_calc5Orichalcum || _calc5FakeOrichalcum))
                    {
                        int oriLoss = (_calc5Orichalcum ? _cOrichalcumBlock : 0) + (_calc5FakeOrichalcum ? _cFakeOrichalcumBlock : 0);
                        if (_calc5ShadowmeldAmt > 0) oriLoss = ApplyShadowmeld(oriLoss, _calc5ShadowmeldAmt);
                        newEot = Math.Max(0, newEot - oriLoss);
                    }
                    hpLossMinWithPot = SimCalc5Loss(newMid, newEot, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                        _calc5SkipEnemyTurn, default, default, 0, default);
                }
            }
            else if (pot is GhostInAJar)
            {
                deterministic = true;
                flags |= PotCalcFlag.GrantsIntangible;
                auxAmt = Math.Max(1, pot.DynamicVars["IntangiblePower"].IntValue);
                if (isSeatCalc)
                {
                    hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, intangible: true, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                        _calc5SkipEnemyTurn, default, default, 0, default);
                }
            }
            else if (pot is LuckyTonic)
            {
                deterministic = true;
                flags |= PotCalcFlag.GrantsBuffer;
                int addBuf = Math.Max(1, pot.DynamicVars["BufferPower"].IntValue);
                auxAmt = addBuf;
                if (isSeatCalc)
                {
                    hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers + addBuf, _calc5OstyHp, _calc5Thorns,
                        _calc5SkipEnemyTurn, default, default, 0, default);
                }
            }
            else if (pot is BloodPotion)
            {
                deterministic = true;
                decimal amt = (decimal)maxHp * pot.DynamicVars["HealPercent"].BaseValue / 100m;
                int newHp = (int)Math.Min((decimal)hp + amt, maxHp);
                healGain = Math.Max(0, newHp - hp);
                immediateHeal = healGain;
            }
            else if (pot is Ambergris)
            {
                deterministic = true;
                flags |= PotCalcFlag.GrantsExtraTurn;
                decimal amt = (decimal)maxHp * pot.DynamicVars["HealPercent"].BaseValue / 100m;
                int newHp = (int)Math.Min((decimal)hp + amt, maxHp);
                healGain = Math.Max(0, newHp - hp);
                immediateHeal = healGain;
                if (isSeatCalc)
                {
                    hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                        skipEnemyTurn: true, default, default, 0, default);
                }
            }
            else if (pot is FruitJuice)
            {
                deterministic = true;
                int addMax = Math.Max(0, pot.DynamicVars.MaxHp.IntValue);
                healGain = addMax;
                immediateHeal = addMax;
                auxAmt = addMax;
            }
            else if (pot is RegenPotion)
            {
                deterministic = true;
                int reg = Math.Max(0, pot.DynamicVars["RegenPower"].IntValue);
                healGain = Math.Min(reg, Math.Max(0, maxHp - hp));
                auxAmt = reg;
            }
            else if (pot is EnergyPotion || pot is CureAll || pot is RadiantTincture)
            {
                deterministic = true;
                energyGain = Math.Max(0, pot.DynamicVars.Energy.IntValue);
                if (pot is CureAll)
                {
                    int req = Math.Max(0, pot.DynamicVars.Cards.IntValue);
                    drawGain = hasNoDraw ? 0 : Math.Min(req, Math.Min(handFree, drawCnt + discCnt));
                }
                else if (pot is RadiantTincture)
                {
                    auxAmt = Math.Max(0, pot.DynamicVars["RadiancePower"].IntValue);
                    flags |= PotCalcFlag.GrantsUtilityBuff;
                }
                if (isSeatCalc && energyGain > 0)
                {
                    int bonusBlk = EstimateBonusHandBlock(player, pcs, energyGain, dexGain);
                    if (bonusBlk > 0)
                    {
                        hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock + bonusBlk, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                            _calc5SkipEnemyTurn, default, default, 0, default);
                    }
                }
            }
            else if (pot is SwiftPotion || pot is Clarity || pot is GlowwaterPotion || pot is BottledPotential)
            {
                deterministic = true;
                int req = Math.Max(0, pot.DynamicVars.Cards.IntValue);
                if (pot is GlowwaterPotion)
                {
                    // Exhausts hand first, so full hand capacity (MaxCardsInHand) is available
                    drawGain = hasNoDraw ? 0 : Math.Min(req, Math.Min(CardPile.MaxCardsInHand, drawCnt + discCnt));
                }
                else if (pot is BottledPotential)
                {
                    // Shuffles hand into draw first, so full hand capacity and hand+draw+discard available
                    drawGain = hasNoDraw ? 0 : Math.Min(req, Math.Min(CardPile.MaxCardsInHand, handCnt + drawCnt + discCnt));
                }
                else
                {
                    drawGain = hasNoDraw ? 0 : Math.Min(req, Math.Min(handFree, drawCnt + discCnt));
                }
                if (pot is Clarity)
                {
                    auxAmt = Math.Max(0, pot.DynamicVars["ClarityPower"].IntValue);
                    flags |= PotCalcFlag.GrantsUtilityBuff;
                }
            }
            else if (pot is StrengthPotion || pot is FlexPotion || pot is DexterityPotion || pot is SpeedPotion || pot is FyshOil || pot is MazalethsGift)
            {
                deterministic = true;
                if (pot is StrengthPotion || pot is FlexPotion || pot is FyshOil)
                {
                    strGain += Math.Max(0, pot.DynamicVars.Strength.IntValue);
                }
                if (pot is DexterityPotion || pot is SpeedPotion || pot is FyshOil)
                {
                    dexGain += Math.Max(0, pot.DynamicVars.Dexterity.IntValue);
                }
                if (pot is MazalethsGift)
                {
                    auxAmt = Math.Max(0, pot.DynamicVars["RitualPower"].IntValue);
                    flags |= PotCalcFlag.GrantsUtilityBuff;
                }
                if (isSeatCalc && dexGain > 0)
                {
                    int bonusBlk = EstimateBonusHandBlock(player, pcs, 0, dexGain);
                    if (bonusBlk > 0)
                    {
                        hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock + bonusBlk, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                            _calc5SkipEnemyTurn, default, default, 0, default);
                    }
                }
            }
            else if (pot is VulnerablePotion)
            {
                deterministic = true;
                int baseV = Math.Max(0, pot.DynamicVars.Vulnerable.IntValue);
                bool allBlocked = true;
                int bestScore = -1;
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int art = enemy.GetPowerAmount<ArtifactPower>();
                    int effV = art > 0 ? 0 : Math.Max(0, (int)_hooks.ModifyPowerAmountGiven(_cs, ModelDb.Power<VulnerablePower>(), pCre, baseV, enemy, null));
                    if (effV > 0) allBlocked = false;
                    int ehp = Math.Max(0, _w.Get(T.Creatures, er, CreatureC.Hp));
                    int score = (effV > 0 ? 100_000 : 0) + (!enemy.HasPower<VulnerablePower>() ? 10_000 : 0) + ehp;
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestTargetRow = er;
                        vulnAmt = effV;
                    }
                }
                if (nLivingFoes > 0 && allBlocked) blockedByArtifact = true;
            }
            else if (pot is WeakPotion)
            {
                deterministic = true;
                int baseW = Math.Max(0, pot.DynamicVars.Weak.IntValue);
                bool allBlocked = true;
                int bestScore = -1;
                int bestF = -1;
                int bestLoss = baseLossMin;
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int art = enemy.GetPowerAmount<ArtifactPower>();
                    int effW = art > 0 ? 0 : Math.Max(0, (int)_hooks.ModifyPowerAmountGiven(_cs, ModelDb.Power<WeakPower>(), pCre, baseW, enemy, null));
                    if (effW > 0) allBlocked = false;
                    int candLoss = baseLossMin;
                    if (isSeatCalc && effW > 0 && !enemy.HasPower<WeakPower>() && _calc5NHits > 0)
                    {
                        decimal wMult = 0.75m;
                        PaperKrane? pk = player.GetRelic<PaperKrane>();
                        if (pk != null) wMult = pk.ModifyWeakMultiplier(pCre, wMult, ValueProp.Move, enemy, null);
                        DebilitatePower? deb = enemy.GetPower<DebilitatePower>();
                        if (deb != null) wMult = deb.ModifyWeakMultiplier(enemy, wMult, ValueProp.Move, enemy, null);
                        for (int i = 0; i < _calc5NHits; i++)
                        {
                            int d = _calc5HitDmg[i];
                            if (_calc5HitPowered[i] && _calc5HitSourceFoe[i] == f && d > 0)
                            {
                                d = Math.Max(0, (int)(d * wMult));
                            }
                            hitOverride[i] = d;
                        }
                        candLoss = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                            _calc5SkipEnemyTurn, hitOverride[.._calc5NHits], default, 0, default);
                    }
                    int saved = Math.Max(0, baseLossMin - candLoss);
                    int inc = isSeatCalc ? _calc5FoeIncoming[f] : 0;
                    int score = saved * 10_000 + (effW > 0 ? 1_000 : 0) + inc;
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestF = f;
                        bestTargetRow = er;
                        weakAmt = effW;
                        bestLoss = candLoss;
                    }
                }
                if (bestF >= 0) hpLossMinWithPot = bestLoss;
                if (nLivingFoes > 0 && allBlocked) blockedByArtifact = true;
            }
            else if (pot is PotionOfBinding)
            {
                deterministic = true;
                // PotionOfBinding applies Weak FIRST (using DynamicVars["VulnerablePower"] = 1), THEN Vulnerable (using DynamicVars["WeakPower"] = 1)!
                int baseW = Math.Max(0, pot.DynamicVars["VulnerablePower"].IntValue);
                int baseV = Math.Max(0, pot.DynamicVars["WeakPower"].IntValue);
                bool anyWeak = false, anyVuln = false;
                if (isSeatCalc && _calc5NHits > 0)
                {
                    for (int i = 0; i < _calc5NHits; i++) hitOverride[i] = _calc5HitDmg[i];
                }
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int art = enemy.GetPowerAmount<ArtifactPower>();
                    int effW = art >= 1 ? 0 : Math.Max(0, (int)_hooks.ModifyPowerAmountGiven(_cs, ModelDb.Power<WeakPower>(), pCre, baseW, enemy, null));
                    int remArt = Math.Max(0, art - 1); // Weak consumed 1 Artifact if art >= 1
                    int effV = remArt >= 1 ? 0 : Math.Max(0, (int)_hooks.ModifyPowerAmountGiven(_cs, ModelDb.Power<VulnerablePower>(), pCre, baseV, enemy, null));
                    if (effW > 0) { anyWeak = true; if (effW > weakAmt) weakAmt = effW; }
                    if (effV > 0) { anyVuln = true; if (effV > vulnAmt) vulnAmt = effV; }
                    if (isSeatCalc && effW > 0 && !enemy.HasPower<WeakPower>() && _calc5NHits > 0)
                    {
                        decimal wMult = 0.75m;
                        PaperKrane? pk = player.GetRelic<PaperKrane>();
                        if (pk != null) wMult = pk.ModifyWeakMultiplier(pCre, wMult, ValueProp.Move, enemy, null);
                        DebilitatePower? deb = enemy.GetPower<DebilitatePower>();
                        if (deb != null) wMult = deb.ModifyWeakMultiplier(enemy, wMult, ValueProp.Move, enemy, null);
                        for (int i = 0; i < _calc5NHits; i++)
                        {
                            if (_calc5HitPowered[i] && _calc5HitSourceFoe[i] == f && hitOverride[i] > 0)
                            {
                                hitOverride[i] = Math.Max(0, (int)(hitOverride[i] * wMult));
                            }
                        }
                    }
                }
                if (nLivingFoes > 0 && !anyWeak && !anyVuln) blockedByArtifact = true;
                if (isSeatCalc && anyWeak && _calc5NHits > 0)
                {
                    hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                        _calc5SkipEnemyTurn, hitOverride[.._calc5NHits], default, 0, default);
                }
            }
            else if (pot is BeetleJuice)
            {
                deterministic = true;
                int baseShrink = Math.Max(0, pot.DynamicVars.Repeat.IntValue);
                bool allBlocked = true;
                int bestScore = -1;
                int bestLoss = baseLossMin;
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int art = enemy.GetPowerAmount<ArtifactPower>();
                    int effS = art > 0 ? 0 : baseShrink;
                    if (effS > 0) allBlocked = false;
                    int candLoss = baseLossMin;
                    if (isSeatCalc && effS > 0 && !enemy.HasPower<ShrinkPower>() && _calc5NHits > 0)
                    {
                        for (int i = 0; i < _calc5NHits; i++)
                        {
                            int d = _calc5HitDmg[i];
                            if (_calc5HitPowered[i] && _calc5HitSourceFoe[i] == f && d > 0)
                            {
                                d = Math.Max(0, (int)(d * 0.70m));
                            }
                            hitOverride[i] = d;
                        }
                        candLoss = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                            _calc5SkipEnemyTurn, hitOverride[.._calc5NHits], default, 0, default);
                    }
                    int saved = Math.Max(0, baseLossMin - candLoss);
                    int inc = isSeatCalc ? _calc5FoeIncoming[f] : 0;
                    int score = saved * 10_000 + (effS > 0 ? 1_000 : 0) + inc;
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestTargetRow = er;
                        auxAmt = effS;
                        bestLoss = candLoss;
                    }
                }
                hpLossMinWithPot = bestLoss;
                if (nLivingFoes > 0 && allBlocked) blockedByArtifact = true;
            }
            else if (pot is ShacklingPotion)
            {
                deterministic = true;
                int strDown = Math.Max(0, pot.DynamicVars.Strength.IntValue);
                bool anyLanded = false;
                if (isSeatCalc && _calc5NHits > 0)
                {
                    for (int i = 0; i < _calc5NHits; i++) hitOverride[i] = _calc5HitDmg[i];
                }
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int art = enemy.GetPowerAmount<ArtifactPower>();
                    if (art > 0) continue;
                    anyLanded = true;
                    auxAmt = strDown;
                    if (isSeatCalc && _calc5NHits > 0)
                    {
                        for (int i = 0; i < _calc5NHits; i++)
                        {
                            if (_calc5HitPowered[i] && _calc5HitSourceFoe[i] == f)
                            {
                                int ir = _calc5HitIntentRow[i];
                                if (ir >= 0 && ir < _intentAttacks.Length && _intentAttacks[ir] is AttackIntent atk && atk.DamageCalc != null)
                                {
                                    decimal rawBase = atk.DamageCalc();
                                    decimal mod = _hooks.ModifyDamage(_run, _cs, pCre, enemy, rawBase - strDown, ValueProp.Move, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
                                    hitOverride[i] = Math.Max(0, (int)mod);
                                }
                                else
                                {
                                    hitOverride[i] = Math.Max(0, hitOverride[i] - strDown);
                                }
                            }
                        }
                    }
                }
                if (nLivingFoes > 0 && !anyLanded) blockedByArtifact = true;
                if (isSeatCalc && anyLanded && _calc5NHits > 0)
                {
                    hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                        _calc5SkipEnemyTurn, hitOverride[.._calc5NHits], default, 0, default);
                }
            }
            else if (pot is PoisonPotion)
            {
                deterministic = true;
                int baseP = Math.Max(0, pot.DynamicVars.Poison.IntValue);
                bool allBlocked = true;
                int bestScore = -1;
                int bestF = -1;
                bool bestDk = false;
                bool bestEnables = false;
                bool bestDkWinsCombat = false;
                bool bestEnablesWinsCombat = false;
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int art = enemy.GetPowerAmount<ArtifactPower>();
                    int effP = art > 0 ? 0 : Math.Max(0, (int)_hooks.ModifyPowerAmountGiven(_cs, ModelDb.Power<PoisonPower>(), pCre, baseP, enemy, null));
                    if (effP > 0) allBlocked = false;
                    int ehp = _w.Get(T.Creatures, er, CreatureC.Hp);
                    int slip = enemy.GetPowerAmount<SlipperyPower>();
                    int curPoisAmt = enemy.GetPowerAmount<PoisonPower>();
                    int newPoisAmt = curPoisAmt + effP;
                    int triggers = Math.Min(newPoisAmt, Math.Max(1, enemy.GetPower<PoisonPower>()?.TriggerCount ?? 1));
                    int extraTickDmg = 0;
                    if (effP > 0 && !(isSeatCalc && _calc5SkipEnemyTurn))
                    {
                        if (slip > 0)
                        {
                            // At enemy turn start, each tick is capped to 1 while slip > 0
                            int curS = slip;
                            int sumNew = 0;
                            for (int t = 0; t < triggers; t++)
                            {
                                int d = Math.Max(0, newPoisAmt - t);
                                if (curS > 0 && d > 0) { sumNew += 1; curS--; }
                                else { sumNew += d; }
                            }
                            extraTickDmg = sumNew;
                        }
                        else
                        {
                            int sumNew = 0;
                            for (int t = 0; t < triggers; t++) sumNew += Math.Max(0, newPoisAmt - t);
                            extraTickDmg = sumNew;
                        }
                    }
                    bool canDie = ehp >= 0 && !IsFoeDeathOrUnmodeledGuarded(enemy, allowAdaptable: Options.Calc6Truth) && Hook.ShouldDie(_run, _cs, enemy, out _);
                    bool dk = canDie && effP > 0 && extraTickDmg >= ehp;
                    bool prevKill = isSeatCalc && (_calc5FoeKillBeforeAct[f]
                        || (Options.Calc6Truth && foeIsAdaptable[f] && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f])));
                    bool enables = dk || (canDie && isSeatCalc && effP > 0 && !prevKill && (_calc5FoeHpDmgReachable[f] + extraTickDmg) >= ehp);
                    bool dkWinsCombat = false;
                    bool enablesWinsCombat = false;
                    if (Options.Calc6Truth && allReqCanEnd && reqTotalFoes > 0)
                    {
                        bool reqF = usePrimaryRule ? !foeIsSecondary[f] : true;
                        bool alreadyReq = isSeatCalc && _calc5FoeKillBeforeAct[f];
                        bool alreadyReqPass = isSeatCalc && !foeStopsCombatEnd[f] && (_calc5FoeDiesOrb[f] || _calc5FoeDiesPoison[f]);
                        int reqWithEn = baseReqKills + (reqF && !alreadyReq ? 1 : 0);
                        int reqWithDk = baseReqPassiveKills + (reqF && !alreadyReqPass ? 1 : 0);
                        enablesWinsCombat = enables && reqWithEn >= reqTotalFoes;
                        dkWinsCombat = dk && reqWithDk >= reqTotalFoes;
                    }
                    int inc = isSeatCalc ? _calc5FoeIncoming[f] : 0;
                    int score = (dkWinsCombat ? 2_000_000 : 0) + (enablesWinsCombat ? 750_000 : 0)
                        + (dk && inc > 0 ? 1_000_000 : 0) + (dk ? 500_000 : 0) + (enables ? 100_000 : 0) + (effP > 0 ? 1_000 : 0) + inc;
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestF = f;
                        bestTargetRow = er;
                        poisonAmt = effP;
                        bestDk = dk;
                        bestEnables = enables;
                        bestDkWinsCombat = dkWinsCombat;
                        bestEnablesWinsCombat = enablesWinsCombat;
                    }
                }
                if (nLivingFoes > 0 && allBlocked) blockedByArtifact = true;
                if (bestF >= 0)
                {
                    directKill = bestDk;
                    bool bestPrev = isSeatCalc && (_calc5FoeKillBeforeAct[bestF]
                        || (Options.Calc6Truth && foeIsAdaptable[bestF] && (_calc5FoeDiesOrb[bestF] || _calc5FoeDiesPoison[bestF])));
                    bool bestStopsEnd = Options.Calc6Truth && foeStopsCombatEnd[bestF];
                    if (bestEnables && !bestPrev)
                    {
                        lethalEnabling = true;
                        if (!bestStopsEnd)
                        {
                            foeKillsWithPot = Math.Min(nLivingFoes, baseFoeKills + 1);
                        }
                    }
                    if (bestEnablesWinsCombat)
                    {
                        potKillsAllRequired = true;
                        foeKillsWithPot = nLivingFoes;
                    }
                    if ((bestDk || bestEnables) && isSeatCalc
                        && (_calc5FoeIncoming[bestF] > 0 || (bestEnablesWinsCombat && anySecondaryAttacking)))
                    {
                        killsAttacker = true;
                    }
                    if (isSeatCalc && bestDk)
                    {
                        foeDeadOverride.Clear();
                        foeDeadOverride[bestF] = true;
                        int nExp = 0;
                        if (_calc5FoeExplosive[bestF] > 0) extraExpHits[nExp++] = _calc5FoeExplosive[bestF];
                        if (bestDkWinsCombat && usePrimaryRule)
                        {
                            for (int m = 0; m < nLivingFoes; m++)
                            {
                                if (foeIsSecondary[m] && !foeDeadOverride[m])
                                {
                                    foeDeadOverride[m] = true;
                                    if (_calc5FoeExplosive[m] > 0 && nExp < extraExpHits.Length) extraExpHits[nExp++] = _calc5FoeExplosive[m];
                                }
                            }
                        }
                        hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                            _calc5SkipEnemyTurn, default, foeDeadOverride[..nLivingFoes], 0, extraExpHits[..nExp]);
                    }
                }
            }
            else if (pot is PotionOfDoom || pot is PowderedDemise)
            {
                deterministic = true;
                bool isDoom = pot is PotionOfDoom;
                int baseAmt = isDoom
                    ? Math.Max(0, pot.DynamicVars.Doom.IntValue)
                    : Math.Max(0, pot.DynamicVars["Demise"].IntValue);
                bool allBlocked = true;
                int bestScore = -1;
                for (int f = 0; f < nLivingFoes; f++)
                {
                    int er = foeRows[f];
                    if (_w.Get(T.Creatures, er, CreatureC.Hittable) != 1) continue;
                    int ei = er - allyCount;
                    if (ei < 0 || ei >= enemies.Count) continue;
                    Creature enemy = enemies[ei];
                    int art = enemy.GetPowerAmount<ArtifactPower>();
                    int eff = art > 0 ? 0 : baseAmt;
                    if (eff > 0) allBlocked = false;
                    int ehp = _w.Get(T.Creatures, er, CreatureC.Hp);
                    int curDoom = isDoom ? enemy.GetPowerAmount<DoomPower>() : 0;
                    bool doomKills = isDoom && eff > 0 && ehp >= 0 && (curDoom + eff) >= ehp && Hook.ShouldDie(_run, _cs, enemy, out _);
                    int score = (doomKills ? 500_000 : 0) + (eff > 0 ? 1_000 : 0) + Math.Max(0, ehp);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestTargetRow = er;
                        auxAmt = eff;
                        if (doomKills) directKill = true;
                    }
                }
                if (nLivingFoes > 0 && allBlocked) blockedByArtifact = true;
            }
            else if (pot is LiquidBronze)
            {
                deterministic = true;
                flags |= PotCalcFlag.GrantsUtilityBuff;
                int addTh = Math.Max(0, pot.DynamicVars["ThornsPower"].IntValue);
                auxAmt = addTh;
                if (isSeatCalc && addTh > 0)
                {
                    hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns + addTh,
                        _calc5SkipEnemyTurn, default, default, 0, default);
                }
            }
            else if (pot is BoneBrew)
            {
                deterministic = true;
                flags |= PotCalcFlag.GrantsUtilityBuff;
                int sumAmt = Math.Max(0, (int)_hooks.ModifySummonAmount(_cs, player, pot.DynamicVars.Summon.BaseValue, pot));
                auxAmt = sumAmt;
                if (isSeatCalc && sumAmt > 0)
                {
                    hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp + sumAmt, _calc5Thorns,
                        _calc5SkipEnemyTurn, default, default, 0, default);
                }
            }
            else if (pot is FocusPotion || pot is StarPotion || pot is KingsCourage || pot is PrecisionPotion
                     || pot is PotionOfCapacity || pot is EssenceOfDarkness || pot is CunningPotion || pot is PotOfGhouls
                     || pot is Duplicator || pot is GigantificationPotion || pot is StableSerum || pot is SoldiersStew
                     || pot is BlessingOfTheForge || pot is CrystallineEuphoria)
            {
                deterministic = true;
                flags |= PotCalcFlag.GrantsUtilityBuff;
                if (pot is FocusPotion) auxAmt = Math.Max(0, pot.DynamicVars["FocusPower"].IntValue);
                else if (pot is StarPotion) auxAmt = Math.Max(0, pot.DynamicVars.Stars.IntValue);
                else if (pot is KingsCourage) auxAmt = Math.Max(0, pot.DynamicVars.Forge.IntValue);
                else if (pot is PrecisionPotion) auxAmt = Math.Max(0, pot.DynamicVars["AimPower"].IntValue);
                else if (pot is PotionOfCapacity) auxAmt = Math.Max(0, pot.DynamicVars.Repeat.IntValue);
                else if (pot is EssenceOfDarkness) auxAmt = Math.Max(0, pcs.OrbQueue.Capacity);
                else if (pot is CunningPotion || pot is PotOfGhouls || pot is CrystallineEuphoria) auxAmt = Math.Min(handFree, Math.Max(0, pot.DynamicVars.Cards.IntValue));
                else if (pot is Duplicator) auxAmt = 1;
                else if (pot is GigantificationPotion) auxAmt = Math.Max(1, pot.DynamicVars["GigantificationPower"].IntValue);
                else if (pot is StableSerum) auxAmt = Math.Max(0, pot.DynamicVars.Repeat.IntValue);
                else if (pot is SoldiersStew) auxAmt = 1;
                else if (pot is BlessingOfTheForge)
                {
                    int upgCnt = 0;
                    IReadOnlyList<CardModel> h = pcs.Hand.Cards;
                    for (int i = 0; i < h.Count; i++)
                    {
                        if (h[i].IsUpgradable) upgCnt++;
                    }
                    auxAmt = upgCnt;
                }
            }
            else if (pot is SneckoOil)
            {
                flags |= PotCalcFlag.HasRandomOrChoice;
                int req = Math.Max(0, pot.DynamicVars.Cards.IntValue);
                drawGain = hasNoDraw ? 0 : Math.Min(req, Math.Min(handFree, drawCnt + discCnt));
            }
            else if (pot is FairyInABottle)
            {
                deterministic = true;
                healGain = Math.Max(1, (int)((decimal)maxHp * 0.3m));
            }
            else
            {
                // Random / choice potions: AttackPotion, SkillPotion, PowerPotion, ColorlessPotion, CosmicConcoction,
                // BottledSong, OrobicAcid, EntropicBrew, DistilledChaos, GamblersBrew, Ashwater,
                // DropletOfPrecognition, LiquidMemories, TouchOfInsanity, DeprecatedPotion
                flags |= PotCalcFlag.HasRandomOrChoice;
                if (pot is CosmicConcoction) auxAmt = Math.Min(handFree, Math.Max(0, pot.DynamicVars.Cards.IntValue));
                else if (pot is DistilledChaos) auxAmt = Math.Max(0, pot.DynamicVars.Repeat.IntValue);
            }

            if (isSeatCalc && pot is not (FirePotion or PotionShapedRock or ExplosiveAmpoule or FoulPotion
                or BlockPotion or ShipInABottle or Fortifier or HeartOfIron or GhostInAJar or LuckyTonic
                or Ambergris or EnergyPotion or CureAll or RadiantTincture or DexterityPotion or SpeedPotion
                or FyshOil or WeakPotion or PotionOfBinding or BeetleJuice or ShacklingPotion or PoisonPotion
                or LiquidBronze or BoneBrew) && dexGain > 0)
            {
                // BeltBuckle last-potion +2 Dex still reduces HP loss on any usable potion!
                int bonusBlk = EstimateBonusHandBlock(player, pcs, 0, dexGain);
                if (bonusBlk > 0)
                {
                    hpLossMinWithPot = SimCalc5Loss(baseMidTurnBlock + bonusBlk, baseEndBlock, _calc5Intangible, _calc5Buffers, _calc5OstyHp, _calc5Thorns,
                        _calc5SkipEnemyTurn, default, default, 0, default);
                }
            }

            if (Options.UseCalc6r5 && usable)
            {
                if (pot is EntropicBrew)
                {
                    bool hasSozu = player.GetRelic<Sozu>() != null;
                    auxAmt = hasSozu ? 0 : Math.Max(0, player.PotionSlots.Count - Math.Max(0, heldCountBySeat[seat] - 1));
                }
                else if (pot is BottledSong)
                {
                    auxAmt = Math.Min(handFree, 3);
                }
                else if (isSeatCalc && (pot is Duplicator || pot is LiquidMemories || pot is DropletOfPrecognition || pot is TouchOfInsanity))
                {
                    Calc6r5EvalCardChoicePotion(
                        player, pcs, seat, pot, nLivingFoes, foeRows,
                        baseMidTurnBlock, baseEndBlock, baseBlockReach, curBlock, baseLossMin,
                        baseFoeKills, baseReqKills, baseReqPassiveKills, reqTotalFoes,
                        allReqCanEnd, usePrimaryRule, anySecondaryAttacking,
                        foeIsSecondary, foeIsAdaptable, foeStopsCombatEnd,
                        strGain, dexGain, handFree,
                        ref bestTargetRow, ref dmgSingle, ref dmgAoe, ref blockGain, ref auxAmt,
                        ref hpLossMinWithPot, ref foeKillsWithPot,
                        ref lethalEnabling, ref killsAttacker, ref potKillsAllRequired);
                }
                int aimGain = pot is PrecisionPotion ? auxAmt : 0;
                if (isSeatCalc && (strGain > 0 || aimGain > 0 || energyGain > 0))
                {
                    bool isDirectDmgPot = pot is FirePotion or PotionShapedRock or ExplosiveAmpoule or FoulPotion;
                    Calc6r5EvalPotBuffAttack(
                        player, pcs, isDirectDmgPot, energyGain, strGain, aimGain,
                        nLivingFoes, foeRows, baseMidTurnBlock, baseEndBlock,
                        baseFoeKills, baseReqKills, baseReqPassiveKills, reqTotalFoes,
                        allReqCanEnd, usePrimaryRule, anySecondaryAttacking,
                        foeIsSecondary, foeIsAdaptable, foeStopsCombatEnd,
                        isDirectDmgPot ? directPotHpDmg[..nLivingFoes] : default,
                        ref bestTargetRow, ref dmgSingle, ref dmgAoe,
                        ref hpLossMinWithPot, ref foeKillsWithPot,
                        ref lethalEnabling, ref killsAttacker, ref potKillsAllRequired);
                }
            }

            if (deterministic) flags |= PotCalcFlag.DeterministicExact;
            if (directKill) flags |= PotCalcFlag.DirectKill;
            if (lethalEnabling) flags |= PotCalcFlag.LethalEnabling;
            if (killsAttacker) flags |= PotCalcFlag.KillsAttacker;
            if (blockedByArtifact) flags |= PotCalcFlag.BlockedByArtifact;
            if (Options.Calc6Truth)
            {
                if (potKillsAllRequired && (directKill || lethalEnabling))
                {
                    flags |= PotCalcFlag.KillsAllFoes;
                }
            }
            else if (nLivingFoes > 0 && foeKillsWithPot >= nLivingFoes && (directKill || lethalEnabling))
            {
                flags |= PotCalcFlag.KillsAllFoes;
            }
            if (usable && isSeatCalc)
            {
                bool reduces = hpLossMinWithPot < baseLossMin || (immediateHeal > 0 && baseLossMin > 0);
                if (reduces) flags |= PotCalcFlag.ReducesHpLoss;
                if (baseLethalUnav && (hp + immediateHeal - hpLossMinWithPot) > 0)
                {
                    flags |= PotCalcFlag.SavesLethal;
                }
            }

            Span<int> row = _w.AddPotCalcRow();
            row[PotCalcC.OwnerPotionRow] = pr;
            row[PotCalcC.BestTargetRow] = bestTargetRow;
            row[PotCalcC.DmgSingle] = Math.Max(0, dmgSingle);
            row[PotCalcC.DmgAoe] = Math.Max(0, dmgAoe);
            row[PotCalcC.BlockGain] = Math.Max(0, blockGain);
            row[PotCalcC.HealGain] = Math.Max(0, healGain);
            row[PotCalcC.EnergyGain] = Math.Max(0, energyGain);
            row[PotCalcC.DrawGain] = Math.Max(0, drawGain);
            row[PotCalcC.VulnAmt] = Math.Max(0, vulnAmt);
            row[PotCalcC.WeakAmt] = Math.Max(0, weakAmt);
            row[PotCalcC.StrGain] = Math.Max(0, strGain);
            row[PotCalcC.DexGain] = Math.Max(0, dexGain);
            row[PotCalcC.PoisonAmt] = Math.Max(0, poisonAmt);
            row[PotCalcC.AuxAmt] = Math.Max(0, auxAmt);
            row[PotCalcC.HpLossMinWithPot] = Math.Max(0, hpLossMinWithPot);
            row[PotCalcC.FoeKillsWithPot] = Math.Max(0, foeKillsWithPot);
            row[PotCalcC.Flags] = flags;
        }
    }
}
