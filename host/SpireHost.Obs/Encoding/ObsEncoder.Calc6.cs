using System;
using System.Collections.Generic;
using System.Numerics;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Orbs;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Afflictions;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Models.Orbs;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.ValueProps;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Encoding;

/// <summary>
/// Calc6 exact combat solvers &amp; zero-init additive trailer tables (ResetFlag.Calc6Truth, bit 26 = 67108864):
///   1. Death-Guard Split (FOE_CALC6): true kill vs phase-knockout (Adaptable, Reattach, SteamEruption, Skittish,
///      HardenedShell, Intangible, WaterfallGiant hp=-1 invulnerability) + PainfulStabs + Nemesis next-turn Intangible.
///   2. Queen ChainsOfBindingPower / Bound 1-per-turn constraint (enforced in CalcBest / CalcBestJointBlock /
///      CalcDamage / CalcDamageSlippery + TURN_CALC6).
///   3. Defect Orb Queue Evoke / Overflow / Dualcast / Quadcast / MultiCast / Shatter / Tempest / Dark-Lethal /
///      Frost-Block exact stack-allocated 5-orb deterministic simulator (Lightning, Frost, Dark, Plasma, Glass).
///   4. Necrobinder In-Hand Doom (post-Artifact, incl. EndOfDays immediate kill) + In-Hand Summon (Dirge X-cost &amp;
///      all immediate Summons, powered-only Osty shielding, unpowered Wither/Explosive bypass).
///   5. Crusher+Rocket SurroundedPower.Facing (+50% backstab) exact decimal flip counterfactual &amp; CrabRagePower.
///   6. PlowPower (CeremonialBeast) &amp; ShriekPower (TerrorEel) exact stun-threshold gap &amp; reachability.
///
/// Strictly read-only: zero RNG calls, zero DrawPile reads, zero NextMove reads, zero _internalData reads,
/// zero DeepSignature side effects.
/// </summary>
public sealed partial class ObsEncoder
{
    // ---- Calc6 staged per-frame results (zero allocations per frame) ----
    private struct Calc6TurnData
    {
        public int OwnerRow;
        public int BoundInHand;
        public int BoundPlayable;
        public int BoundRemaining;
        public int BestBoundBlock;
        public int BestBoundDmg;
        public int OrbFrontKind;
        public int OrbFrontEvokeVal;
        public int OrbNetFrostBlockReachable;
        public int OrbNetPlasmaEnergyReachable;
        public int OrbEvokeDmgBestFoe;
        public int OrbHpLossMin;
        public int SummonOstyHpReachable;
        public int SummonHpLossMin;
        public int UnpoweredIncomingDmg;
        public int SurroundedFacing;
        public int FaceFlipIncomingDelta;
        public int HpLossNowIfFaceFlipped;
        public int HpLossMinIfFaceFlipped;
        public int Flags;
    }

    private struct Calc6FoeData
    {
        public int OwnerRow;
        public int PhaseKnockoutDmg;
        public int DmgToKnockoutGap;
        public int StunThresholdHp;
        public int HpDmgToStun;
        public int StunDmgDeficit;
        public int PlayableDoomAfterArtifact;
        public int DoomGapAfterHand;
        public int ArtifactAmt;
        public int OrbEvokeDmgToFoe;
        public int BackstabIncomingNow;
        public int BackstabIncomingFlipped;
        public int PartnerEnrageStr;
        public int Flags;
    }

    private readonly Calc6TurnData[] _calc6Turns = new Calc6TurnData[SchemaX1.TurnCalc6MaxRows];
    private int _calc6TurnCount;
    private readonly Calc6FoeData[] _calc6Foes = new Calc6FoeData[SchemaX1.FoeCalc6MaxRows];
    private int _calc6FoeCount;
    private bool _calc6HasCalcData;

    private void ResetCalc6Scratch()
    {
        _calc6TurnCount = 0;
        _calc6FoeCount = 0;
        _calc6HasCalcData = false;
        ResetCalc6r5Scratch();
    }

    // ---- Zero-allocation single-pass power lookups (avoids sts2.dll Creature.GetPower<T>() LINQ allocations) ----
    private static T? FindPowerFast<T>(Creature c) where T : PowerModel
    {
        IReadOnlyList<PowerModel> ps = c.Powers;
        for (int i = 0; i < ps.Count; i++)
        {
            if (ps[i] is T match)
            {
                return match;
            }
        }
        return null;
    }

    private static int GetPowerAmtFast<T>(Creature c) where T : PowerModel
    {
        T? p = FindPowerFast<T>(c);
        return p != null ? p.Amount : 0;
    }

    private static bool HasStopCombatPower(Creature c)
    {
        IReadOnlyList<PowerModel> ps = c.Powers;
        for (int i = 0; i < ps.Count; i++)
        {
            if (ps[i].ShouldStopCombatFromEnding())
            {
                return true;
            }
        }
        return false;
    }

    private struct EnemyCalc6Powers
    {
        public bool HasAdaptable, HasReattach, HasSteamEruption, HasIllusion, HasMinion;
        public bool HasIntangible, HasBuffer, HasHardToKill, HasCurlUp;
        public bool HasPainfulStabs, HasNemesis, HasBackLeft, HasBackRight;
        public int SlipperyAmt, BufferAmt, ArtifactAmt, OblivionAmt;
        public HardenedShellPower? HardenedShell;
        public SkittishPower? Skittish;
        public PlowPower? Plow;
        public ShriekPower? Shriek;
        public CrabRagePower? CrabRage;
    }

    private static void ScanEnemyCalc6Powers(Creature c, out EnemyCalc6Powers p)
    {
        p = default;
        IReadOnlyList<PowerModel> ps = c.Powers;
        for (int i = 0; i < ps.Count; i++)
        {
            switch (ps[i])
            {
                case AdaptablePower: p.HasAdaptable = true; break;
                case ReattachPower: p.HasReattach = true; break;
                case SteamEruptionPower: p.HasSteamEruption = true; break;
                case IllusionPower: p.HasIllusion = true; break;
                case MinionPower: p.HasMinion = true; break;
                case IntangiblePower: p.HasIntangible = true; break;
                case BufferPower bp: p.HasBuffer = true; p.BufferAmt = bp.Amount; break;
                case HardToKillPower: p.HasHardToKill = true; break;
                case CurlUpPower: p.HasCurlUp = true; break;
                case PainfulStabsPower: p.HasPainfulStabs = true; break;
                case NemesisPower: p.HasNemesis = true; break;
                case BackAttackLeftPower: p.HasBackLeft = true; break;
                case BackAttackRightPower: p.HasBackRight = true; break;
                case SlipperyPower sp: p.SlipperyAmt = sp.Amount; break;
                case ArtifactPower ap: p.ArtifactAmt = ap.Amount; break;
                case OblivionPower op: p.OblivionAmt = op.Amount; break;
                case HardenedShellPower hs: p.HardenedShell = hs; break;
                case SkittishPower sk: p.Skittish = sk; break;
                case PlowPower pl: p.Plow = pl; break;
                case ShriekPower sh: p.Shriek = sh; break;
                case CrabRagePower cr: p.CrabRage = cr; break;
            }
        }
    }

    // =====================================================================================================
    //  Solver #2 helper: Pure public-history Bound-card-played check (zero _internalData access!)
    // =====================================================================================================

    private bool HasPlayedBoundCardThisTurn(Player player)
    {
        if (_cs == null)
        {
            return false;
        }
        List<CombatHistoryEntry> entries = CombatManager.Instance.History._entries;
        int n = entries.Count;
        for (int i = 0; i < n; i++)
        {
            if (entries[i] is CardPlayStartedEntry cps
                && cps.HappenedThisTurn(_cs)
                && cps.CardPlay.Player == player
                && !cps.CardPlay.Card.IsDupe
                && cps.CardPlay.Card.Affliction is Bound)
            {
                // Hellraiser edge case (ChainsOfBindingPower.cs:35): a card auto-played in AfterCardDrawnEarly
                // is afflicted with Bound AFTER CardPlayStartedEntry, so it does not consume the Bound slot.
                bool afflictedAfterPlay = false;
                for (int j = i + 1; j < n; j++)
                {
                    if (entries[j] is CardAfflictedEntry cae
                        && cae.HappenedThisTurn(_cs)
                        && cae.Actor == player.Creature
                        && cae.Affliction is Bound
                        && ReferenceEquals(cae.Card, cps.CardPlay.Card))
                    {
                        afflictedAfterPlay = true;
                        break;
                    }
                }
                if (!afflictedAfterPlay)
                {
                    return true;
                }
            }
        }
        return false;
    }

    // =====================================================================================================
    //  Solver #3: Defect Exact Stack-Allocated 5-Orb Queue Simulator (Lightning/Frost/Dark/Plasma/Glass)
    // =====================================================================================================

    private const byte OrbSlotUnknown = 6;

    private struct OrbSimSlot
    {
        public byte Kind;
        public int Passive;
        public int Evoke;
        public int GlassBase;
    }

    private static byte ClassifyOrbModel(OrbModel? orb)
    {
        return orb switch
        {
            LightningOrb => (byte)OrbKind6.Lightning,
            FrostOrb => (byte)OrbKind6.Frost,
            DarkOrb => (byte)OrbKind6.Dark,
            PlasmaOrb => (byte)OrbKind6.Plasma,
            GlassOrb => (byte)OrbKind6.Glass,
            _ => (byte)OrbKind6.None,
        };
    }

    private static int InitOrbSimQueue(
        Player player, PlayerCombatState pcs, Span<OrbSimSlot> q,
        out int qCap, out int focus, out int infusedBonus, out int thunderAmt, out bool goldCables, out int consumingShadowAmt, out int loopAmt)
    {
        OrbQueue oq = pcs.OrbQueue;
        qCap = oq.Capacity;
        focus = 0;
        thunderAmt = 0;
        consumingShadowAmt = 0;
        loopAmt = 0;
        IReadOnlyList<PowerModel> pPowers = player.Creature.Powers;
        for (int i = 0; i < pPowers.Count; i++)
        {
            switch (pPowers[i])
            {
                case FocusPower fp: focus = fp.Amount; break;
                case ThunderPower tp: thunderAmt = tp.Amount; break;
                case ConsumingShadowPower csp: consumingShadowAmt = csp.Amount; break;
                case LoopPower lp: loopAmt = lp.Amount; break;
            }
        }
        infusedBonus = 0;
        goldCables = false;
        IReadOnlyList<RelicModel> rels = player.Relics;
        for (int i = 0; i < rels.Count; i++)
        {
            if (rels[i] is InfusedCore ic)
            {
                infusedBonus += Math.Max(0, ic.DynamicVars["ExtraDamage"].IntValue);
            }
            else if (rels[i] is GoldPlatedCables)
            {
                goldCables = true;
            }
        }
        IReadOnlyList<OrbModel> orbs = oq.Orbs;
        int n = Math.Min(orbs.Count, q.Length);
        for (int i = 0; i < n; i++)
        {
            OrbModel o = orbs[i];
            byte k = ClassifyOrbModel(o);
            int gb = o is GlassOrb go ? (int)Math.Max(0m, go._passiveVal) : 0;
            q[i] = new OrbSimSlot
            {
                Kind = k,
                Passive = Math.Max(0, (int)o.PassiveVal),
                Evoke = Math.Max(0, (int)o.EvokeVal),
                GlassBase = gb,
            };
        }
        return n;
    }

    private static void SimOrbEvokeFront(
        Span<OrbSimSlot> q, ref int qLen, bool dequeue, int thunderAmt,
        ref int frostBlk, ref int plasmaEng,
        Span<int> darkHits, ref int nDark,
        Span<int> glassHits, ref int nGlass,
        Span<int> lightHits, ref int nLight)
    {
        if (qLen <= 0)
        {
            return;
        }
        OrbSimSlot front = q[0];
        if (dequeue)
        {
            for (int i = 1; i < qLen; i++)
            {
                q[i - 1] = q[i];
            }
            qLen--;
        }
        switch (front.Kind)
        {
            case (byte)OrbKind6.Frost:
                frostBlk += front.Evoke;
                break;
            case (byte)OrbKind6.Plasma:
                plasmaEng += front.Evoke;
                break;
            case (byte)OrbKind6.Dark:
                if (front.Evoke > 0 && nDark < darkHits.Length)
                {
                    darkHits[nDark++] = front.Evoke;
                }
                break;
            case (byte)OrbKind6.Glass:
                if (front.Evoke > 0 && nGlass < glassHits.Length)
                {
                    glassHits[nGlass++] = front.Evoke;
                }
                break;
            case (byte)OrbKind6.Lightning:
                if (front.Evoke > 0 && nLight < lightHits.Length)
                {
                    lightHits[nLight++] = front.Evoke;
                }
                if (thunderAmt > 0 && nLight < lightHits.Length)
                {
                    lightHits[nLight++] = thunderAmt;
                }
                break;
        }
    }

    private static void SimOrbChannel(
        Span<OrbSimSlot> q, ref int qLen, ref int qCap, bool zeroBaseSlots,
        byte kind, int focus, int infusedBonus, int thunderAmt,
        ref int frostBlk, ref int plasmaEng,
        Span<int> darkHits, ref int nDark,
        Span<int> glassHits, ref int nGlass,
        Span<int> lightHits, ref int nLight)
    {
        if (zeroBaseSlots && qCap == 0)
        {
            qCap = 1;
        }
        if (qCap <= 0)
        {
            return;
        }
        if (qLen >= qCap)
        {
            SimOrbEvokeFront(q, ref qLen, dequeue: true, thunderAmt,
                ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
        }
        if (qLen >= q.Length || qLen >= qCap)
        {
            return;
        }
        OrbSimSlot slot = kind switch
        {
            (byte)OrbKind6.Lightning => new OrbSimSlot
            {
                Kind = kind,
                Passive = Math.Max(0, 3 + focus + infusedBonus),
                Evoke = Math.Max(0, 8 + focus + infusedBonus),
            },
            (byte)OrbKind6.Frost => new OrbSimSlot
            {
                Kind = kind,
                Passive = Math.Max(0, 2 + focus),
                Evoke = Math.Max(0, 5 + focus),
            },
            (byte)OrbKind6.Dark => new OrbSimSlot
            {
                Kind = kind,
                Passive = Math.Max(0, 6 + focus),
                Evoke = 6,
            },
            (byte)OrbKind6.Plasma => new OrbSimSlot
            {
                Kind = kind,
                Passive = 1,
                Evoke = 2,
            },
            (byte)OrbKind6.Glass => new OrbSimSlot
            {
                Kind = kind,
                GlassBase = 4,
                Passive = Math.Max(0, 4 + focus),
                Evoke = Math.Max(0, 4 + focus) * 2,
            },
            _ => new OrbSimSlot { Kind = OrbSlotUnknown, Passive = 0, Evoke = 0 },
        };
        q[qLen++] = slot;
    }

    /// <summary>
    /// Computes THIS-TURN end-of-turn orb passive values (BeforeTurnEnd + GoldPlatedCables) and
    /// ConsumingShadowPower AfterSideTurnEnd last-orb evokes (Frost, Glass, Lightning + ThunderPower, and Dark!).
    /// NOTE (LoopPower.cs:15-25 / CombatManager.cs:694): LoopPower fires in AfterPlayerTurnStart at the START
    /// of the NEXT player turn (after enemy attacks resolve), NEVER at end of this turn, so LoopPower is
    /// intentionally excluded from this-turn EOT Frost block and this-turn damage.
    /// </summary>
    private static void ComputeOrbQueueEotValues(
        ReadOnlySpan<OrbSimSlot> q, int qLen, int focus, bool goldCables, int consumingShadowAmt, int thunderAmt,
        out int frostBlk, out int glassAoe, out int lightPas, out int csFrostBlk, out int csGlassAoe, out int csLightDmg,
        Span<int> csGlassHits, out int nCsGlass,
        Span<int> csLightHits, out int nCsLight,
        Span<int> csDarkHits, out int nCsDark)
    {
        frostBlk = 0;
        glassAoe = 0;
        lightPas = 0;
        csFrostBlk = 0;
        csGlassAoe = 0;
        csLightDmg = 0;
        nCsGlass = 0;
        nCsLight = 0;
        nCsDark = 0;
        for (int i = 0; i < qLen; i++)
        {
            OrbSimSlot o = q[i];
            bool front = goldCables && i == 0;
            if (o.Kind == (byte)OrbKind6.Frost)
            {
                frostBlk += o.Passive + (front ? o.Passive : 0);
            }
            else if (o.Kind == (byte)OrbKind6.Lightning)
            {
                lightPas += o.Passive + (front ? o.Passive : 0);
            }
            else if (o.Kind == (byte)OrbKind6.Glass)
            {
                int pas1 = o.Passive;
                int pas2 = 0;
                if (front)
                {
                    int bAfter1 = pas1 > 0 ? Math.Max(0, o.GlassBase - 1) : o.GlassBase;
                    pas2 = Math.Max(0, bAfter1 + focus);
                }
                glassAoe += pas1 + pas2;
            }
        }
        if (consumingShadowAmt > 0 && qLen > 0)
        {
            int toEvoke = Math.Min(consumingShadowAmt, qLen);
            for (int ei = 0; ei < toEvoke; ei++)
            {
                int idx = qLen - 1 - ei;
                OrbSimSlot o = q[idx];
                bool front = goldCables && idx == 0;
                if (o.Kind == (byte)OrbKind6.Frost)
                {
                    csFrostBlk += o.Evoke;
                }
                else if (o.Kind == (byte)OrbKind6.Glass)
                {
                    int b1 = o.Passive > 0 ? Math.Max(0, o.GlassBase - 1) : o.GlassBase;
                    if (front)
                    {
                        int pas2 = Math.Max(0, b1 + focus);
                        if (pas2 > 0) b1 = Math.Max(0, b1 - 1);
                    }
                    int gEvk = Math.Max(0, b1 + focus) * 2;
                    csGlassAoe += gEvk;
                    if (gEvk > 0 && nCsGlass < csGlassHits.Length)
                    {
                        csGlassHits[nCsGlass++] = gEvk;
                    }
                }
                else if (o.Kind == (byte)OrbKind6.Lightning)
                {
                    csLightDmg += o.Evoke + thunderAmt;
                    if (o.Evoke > 0 && nCsLight < csLightHits.Length)
                    {
                        csLightHits[nCsLight++] = o.Evoke;
                    }
                    if (thunderAmt > 0 && nCsLight < csLightHits.Length)
                    {
                        csLightHits[nCsLight++] = thunderAmt;
                    }
                }
                else if (o.Kind == (byte)OrbKind6.Dark)
                {
                    // BeforeTurnEnd runs DarkOrb.TriggerPassive (2x if slot 0 + GoldPlatedCables) BEFORE
                    // ConsumingShadowPower.AfterSideTurnEnd invokes OrbCmd.EvokeLast!
                    int postDarkEvk = o.Evoke + o.Passive * (front ? 2 : 1);
                    if (postDarkEvk > 0 && nCsDark < csDarkHits.Length)
                    {
                        csDarkHits[nCsDark++] = postDarkEvk;
                    }
                }
            }
        }
    }

    private static void PeekWaivedCost(
        int freeMask, int cost, int star,
        int freeBoth, int freeEng, int freeSkl, int freeAtk, int freePwr, int freeEth,
        out int effCost, out int effStar)
    {
        effCost = cost;
        effStar = star;
        if (freeMask == 0) return;
        if (effStar > 0 && (freeMask & FreeBitAnyBoth) != 0 && freeBoth > 0)
        {
            effCost = 0;
            effStar = 0;
            return;
        }
        if (effCost > 0)
        {
            if ((freeMask & FreeBitSkill) != 0 && freeSkl > 0) effCost = 0;
            else if ((freeMask & FreeBitAttack) != 0 && freeAtk > 0) effCost = 0;
            else if ((freeMask & FreeBitPower) != 0 && freePwr > 0) effCost = 0;
            else if ((freeMask & FreeBitEthereal) != 0 && freeEth > 0) effCost = 0;
            else if ((freeMask & FreeBitAnyEng) != 0 && freeEng > 0) effCost = 0;
            else if ((freeMask & FreeBitAnyBoth) != 0 && freeBoth > 0) { effCost = 0; effStar = 0; }
        }
    }

    private static void TryConsumeWaiver(
        int freeMask, ref int cCost, ref int cStar,
        ref int freeBoth, ref int freeEng, ref int freeSkl, ref int freeAtk, ref int freePwr, ref int freeEth)
    {
        if (freeMask == 0) return;
        if (cStar > 0 && (freeMask & FreeBitAnyBoth) != 0 && freeBoth > 0)
        {
            cCost = 0;
            cStar = 0;
            freeBoth--;
            return;
        }
        if (cCost > 0)
        {
            if ((freeMask & FreeBitSkill) != 0 && freeSkl > 0) { cCost = 0; freeSkl--; }
            else if ((freeMask & FreeBitAttack) != 0 && freeAtk > 0) { cCost = 0; freeAtk--; }
            else if ((freeMask & FreeBitPower) != 0 && freePwr > 0) { cCost = 0; freePwr--; }
            else if ((freeMask & FreeBitEthereal) != 0 && freeEth > 0) { cCost = 0; freeEth--; }
            else if ((freeMask & FreeBitAnyEng) != 0 && freeEng > 0) { cCost = 0; freeEng--; }
            else if ((freeMask & FreeBitAnyBoth) != 0 && freeBoth > 0) { cCost = 0; cStar = 0; freeBoth--; }
        }
    }

    private static void ApplyFocusDeltaToOrbQueue(Span<OrbSimSlot> q, int qLen, ref int focus, int delta, int infusedBonus)
    {
        if (delta == 0) return;
        focus += delta;
        for (int i = 0; i < qLen; i++)
        {
            switch (q[i].Kind)
            {
                case (byte)OrbKind6.Lightning:
                    q[i].Passive = Math.Max(0, 3 + focus + infusedBonus);
                    q[i].Evoke = Math.Max(0, 8 + focus + infusedBonus);
                    break;
                case (byte)OrbKind6.Frost:
                    q[i].Passive = Math.Max(0, 2 + focus);
                    q[i].Evoke = Math.Max(0, 5 + focus);
                    break;
                case (byte)OrbKind6.Dark:
                    q[i].Passive = Math.Max(0, 6 + focus);
                    break;
                case (byte)OrbKind6.Glass:
                    q[i].Passive = Math.Max(0, q[i].GlassBase + focus);
                    q[i].Evoke = q[i].Passive * 2;
                    break;
            }
        }
    }

    private static bool IsCoreDeterministicOrbCard(CardModel card, int qLen, int qCap)
    {
        return card switch
        {
            Dualcast or Quadcast or MultiCast or Shatter => true,
            Zap or BallLightning or Tempest or Voltaic => true,
            Coolheaded or ColdSnap or Glacier or IceLance or Hibernate or Chill => true,
            Darkness or Null or ShadowShield or Rainbow or ConsumingShadow => true,
            Fusion or MeteorStrike or Glasswork or Refract => true,
            Spinner => card.IsUpgraded,
            Chaos => qCap > 0 && qLen + Math.Max(1, card.DynamicVars.Repeat.IntValue) > qCap, // guaranteed overflow of already-known front orb(s)
            _ => false,
        };
    }

    private static int OrbCardPriority(CardModel card, bool orbsFull, bool nearFull, bool frontIsDark, bool hasSlotAdderAlready)
    {
        if (card is Capacitor or Modded)
        {
            if (orbsFull && frontIsDark)
            {
                return hasSlotAdderAlready ? 78 : 96;
            }
            if (nearFull && frontIsDark)
            {
                return hasSlotAdderAlready ? 72 : 90;
            }
            if (orbsFull)
            {
                return hasSlotAdderAlready ? 68 : 86;
            }
            return 62;
        }
        return card switch
        {
            Dualcast or Quadcast or MultiCast or Shatter => 100,
            BiasedCognition or Defragment or Hotfix => 92,
            Glacier or IceLance or Hibernate or Chill or Rainbow or MeteorStrike or Darkness or ConsumingShadow => 84,
            Coolheaded or ColdSnap or Null or ShadowShield or Fusion or Glasswork or Refract or Tempest or Voltaic or Zap or BallLightning => 74,
            Spinner or Chaos => 62,
            _ => 0,
        };
    }

    private static int GetCardOrbChannelCount(CardModel card, int nHittable, int curE, int chemXBonus)
    {
        return card switch
        {
            Zap or BallLightning or Coolheaded or ColdSnap or Darkness or Null or ShadowShield or Fusion or Glasswork => 1,
            Spinner => card.IsUpgraded ? 1 : 0,
            Glacier => 2,
            Rainbow or MeteorStrike => 3,
            Chill => Math.Max(0, nHittable),
            IceLance or Hibernate or Refract or ConsumingShadow => Math.Max(0, card.DynamicVars.Repeat.IntValue),
            Chaos => Math.Max(1, card.DynamicVars.Repeat.IntValue),
            Tempest => Math.Max(0, curE + chemXBonus + (card.IsUpgraded ? 1 : 0)),
            Voltaic => card.DynamicVars.TryGetValue("CalculatedChannels", out DynamicVar? cv) && cv is CalculatedVar calcV
                ? Math.Max(0, (int)calcV.Calculate(null))
                : 0,
            _ => 0,
        };
    }

    private static void SimOrbCardEffect(
        CardModel card, int replayMult, int xVal, int nHittable, bool zeroBaseSlots,
        Span<OrbSimSlot> q, ref int qLen, ref int qCap, ref int focus, int infusedBonus, int thunderAmt,
        ref int consumingShadowAmt,
        ref int frostBlk, ref int plasmaEng,
        Span<int> darkHits, ref int nDark,
        Span<int> glassHits, ref int nGlass,
        Span<int> lightHits, ref int nLight)
    {
        for (int rep = 0; rep < replayMult; rep++)
        {
            switch (card)
            {
                case Defragment:
                case BiasedCognition:
                case Hotfix:
                {
                    int df = card.DynamicVars.TryGetValue("FocusPower", out DynamicVar? fv) ? Math.Max(0, fv.IntValue) : 0;
                    ApplyFocusDeltaToOrbQueue(q, qLen, ref focus, df, infusedBonus);
                    break;
                }
                case Capacitor:
                case Modded:
                {
                    int addSlots = Math.Max(0, card.DynamicVars.Repeat.IntValue);
                    qCap = Math.Min(10, qCap + addSlots);
                    break;
                }
                case Dualcast:
                    if (qLen > 0)
                    {
                        SimOrbEvokeFront(q, ref qLen, dequeue: false, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                        SimOrbEvokeFront(q, ref qLen, dequeue: true, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                case Quadcast:
                {
                    int reps = Math.Max(1, card.DynamicVars.Repeat.IntValue);
                    if (qLen > 0)
                    {
                        for (int i = 0; i < reps; i++)
                        {
                            SimOrbEvokeFront(q, ref qLen, dequeue: i == reps - 1, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                        }
                    }
                    break;
                }
                case MultiCast:
                {
                    int evkCnt = Math.Max(0, xVal);
                    if (qLen > 0 && evkCnt > 0)
                    {
                        for (int i = 0; i < evkCnt; i++)
                        {
                            SimOrbEvokeFront(q, ref qLen, dequeue: i == evkCnt - 1, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                        }
                    }
                    break;
                }
                case Shatter:
                {
                    int oc = qLen;
                    for (int i = 0; i < oc; i++)
                    {
                        SimOrbEvokeFront(q, ref qLen, dequeue: false, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                        SimOrbEvokeFront(q, ref qLen, dequeue: true, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                }
                case Zap:
                case BallLightning:
                    SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Lightning, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    break;
                case Tempest:
                {
                    int chCnt = Math.Max(0, xVal);
                    for (int i = 0; i < chCnt; i++)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Lightning, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                }
                case Voltaic:
                {
                    int chCnt = card.DynamicVars.TryGetValue("CalculatedChannels", out DynamicVar? cv) && cv is CalculatedVar calcV
                        ? Math.Max(0, (int)calcV.Calculate(null))
                        : 0;
                    for (int i = 0; i < chCnt; i++)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Lightning, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                }
                case Coolheaded:
                case ColdSnap:
                    SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Frost, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    break;
                case Glacier:
                    for (int i = 0; i < 2; i++)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Frost, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                case IceLance:
                case Hibernate:
                {
                    int reps = Math.Max(0, card.DynamicVars.Repeat.IntValue);
                    for (int i = 0; i < reps; i++)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Frost, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                }
                case Chill:
                    for (int i = 0; i < nHittable; i++)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Frost, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                case Darkness:
                {
                    SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Dark, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    int pulses = card.IsUpgraded ? 2 : 1;
                    for (int i = 0; i < qLen; i++)
                    {
                        if (q[i].Kind == (byte)OrbKind6.Dark)
                        {
                            q[i].Evoke += q[i].Passive * pulses;
                        }
                    }
                    break;
                }
                case Null:
                case ShadowShield:
                    SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Dark, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    break;
                case Rainbow:
                    SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Lightning, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Frost, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Dark, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    break;
                case ConsumingShadow:
                {
                    // ConsumingShadow.cs:36-40: channels Repeat (2, 3+) Dark orbs then applies constant +1 ConsumingShadowPower
                    // (do NOT read unprinted DynamicVars["ConsumingShadowPower"] which P10_card_unprinted_vars perturbs!).
                    int reps = Math.Max(0, card.DynamicVars.Repeat.IntValue);
                    for (int i = 0; i < reps; i++)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Dark, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    consumingShadowAmt += 1;
                    break;
                }
                case Fusion:
                    SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Plasma, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    break;
                case MeteorStrike:
                    for (int i = 0; i < 3; i++)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Plasma, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                case Glasswork:
                    SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Glass, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    break;
                case Refract:
                {
                    int reps = Math.Max(0, card.DynamicVars.Repeat.IntValue);
                    for (int i = 0; i < reps; i++)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Glass, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                }
                case Spinner:
                    if (card.IsUpgraded)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, (byte)OrbKind6.Glass, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                case Chaos:
                {
                    int reps = Math.Max(1, card.DynamicVars.Repeat.IntValue);
                    for (int i = 0; i < reps; i++)
                    {
                        SimOrbChannel(q, ref qLen, ref qCap, zeroBaseSlots, OrbSlotUnknown, focus, infusedBonus, thunderAmt, ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                    }
                    break;
                }
            }
        }
    }

    private int EvalOrbHitsOnEnemy(
        Creature enemy, int eBlock, ReadOnlySpan<int> hits,
        out int hpDmg)
    {
        ScanEnemyCalc6Powers(enemy, out EnemyCalc6Powers ep);
        int slip = ep.SlipperyAmt;
        int buf = ep.BufferAmt;
        bool eIntang = ep.HasIntangible;
        int hsRem = ep.HardenedShell != null ? Math.Max(0, ep.HardenedShell.DisplayAmount) : int.MaxValue;
        int curB = Math.Max(0, eBlock);
        int curS = slip;
        int curBuf = buf;
        int curHs = hsRem;
        int bL = 0, hL = 0;
        for (int i = 0; i < hits.Length; i++)
        {
            int d = hits[i];
            if (d <= 0) continue;
            if (eIntang && d > 1) d = 1;
            int b = Math.Min(curB, d);
            curB -= b;
            bL += b;
            int rem = d - b;
            if (rem <= 0) continue;
            if (curBuf > 0) { curBuf--; continue; }
            if (curS > 0) { rem = 1; curS--; }
            if (curHs != int.MaxValue)
            {
                rem = Math.Min(rem, curHs);
                curHs -= rem;
            }
            hL += rem;
        }
        hpDmg = hL;
        return bL + hL;
    }

    /// <summary>
    /// Calc6 enhancement for CARD_X_CALC (Table 28): exact orb-evoke/channel damage preview for MultiCast &amp; Tempest
    /// (which have no DamageVar and previously emitted TotalDmgBestFoe = 0).
    /// </summary>
    private void CalcCardXOrbPreview(
        Player player, PlayerCombatState pcs, CardModel card, int effX, int replayMult,
        out int bestFoeRow, out int bestTotalDmg, out bool canKillBest)
    {
        bestFoeRow = -1;
        bestTotalDmg = 0;
        canKillBest = false;
        if (_cs == null || effX <= 0 || (card is not MultiCast && card is not Tempest))
        {
            return;
        }
        Span<OrbSimSlot> q = stackalloc OrbSimSlot[10];
        int qLen = InitOrbSimQueue(player, pcs, q, out int qCap, out int focus, out int infusedBonus, out int thunderAmt, out bool goldCables, out int csAmt, out int _);
        int allyCount = _cs._allies.Count;
        List<Creature> enemies = _cs._enemies;
        int nCr = _w.Count(T.Creatures);
        int nHittable = 0;
        int weakestCr = -1;
        int weakestHp = int.MaxValue;
        for (int cr = 0; cr < nCr; cr++)
        {
            if (_w.Get(T.Creatures, cr, CreatureC.Kind) != CreatureKind.Enemy
                || _w.Get(T.Creatures, cr, CreatureC.Alive) != 1
                || _w.Get(T.Creatures, cr, CreatureC.Hittable) != 1)
            {
                continue;
            }
            nHittable++;
            int ei = cr - allyCount;
            if (ei >= 0 && ei < enemies.Count)
            {
                int chp = enemies[ei].CurrentHp;
                if (chp < weakestHp)
                {
                    weakestHp = chp;
                    weakestCr = cr;
                }
            }
        }
        if (nHittable == 0)
        {
            return;
        }

        int frostBlk = 0, plasmaEng = 0;
        Span<int> darkHits = stackalloc int[32]; int nDark = 0;
        Span<int> glassHits = stackalloc int[32]; int nGlass = 0;
        Span<int> lightHits = stackalloc int[32]; int nLight = 0;

        SimOrbCardEffect(card, replayMult, effX, nHittable, player.Character.BaseOrbSlotCount == 0,
            q, ref qLen, ref qCap, ref focus, infusedBonus, thunderAmt, ref csAmt,
            ref frostBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);

        Span<int> hitBuf = stackalloc int[64];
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
            int nh = 0;
            for (int i = 0; i < nGlass && nh < hitBuf.Length; i++) hitBuf[nh++] = glassHits[i];
            if (cr == weakestCr)
            {
                for (int i = 0; i < nDark && nh < hitBuf.Length; i++) hitBuf[nh++] = darkHits[i];
            }
            if (nHittable == 1)
            {
                for (int i = 0; i < nLight && nh < hitBuf.Length; i++) hitBuf[nh++] = lightHits[i];
            }
            if (nh == 0) continue;
            int eBlock = Math.Max(0, _w.Get(T.Creatures, cr, CreatureC.Block));
            int ehp = _w.Get(T.Creatures, cr, CreatureC.Hp);
            int totD = EvalOrbHitsOnEnemy(enemy, eBlock, hitBuf[..nh], out int hpD);
            bool kills = ehp >= 0 && hpD >= ehp && !IsFoeDeathOrUnmodeledGuarded(enemy) && Hook.ShouldDie(_run, _cs, enemy, out _);
            if (bestFoeRow < 0 || (kills && !canKillBest) || (kills == canKillBest && totD > bestTotalDmg))
            {
                bestFoeRow = cr;
                bestTotalDmg = totD;
                canKillBest = kills;
            }
        }
    }

    private void BuildCalc6AdditiveHitTables(
        Player player, int nHits, int maxSk, int maxTaint,
        bool enrageActive, ReadOnlySpan<int> foeEnrage,
        bool taintedActive, ReadOnlySpan<int> vitalSparkSources, int artifact)
    {
        int stride = Math.Max(1, nHits);
        int allyCount = _cs!._allies.Count;
        if (enrageActive && maxSk > 0)
        {
            int needBuf = (maxSk + 1) * stride;
            if (_enrageHitBuf.Length < needBuf) _enrageHitBuf = new int[Math.Max(needBuf, _enrageHitBuf.Length * 2)];
            if (_enrageExtraDmgBuf.Length < maxSk + 1) _enrageExtraDmgBuf = new int[Math.Max(maxSk + 1, _enrageExtraDmgBuf.Length * 2)];
            for (int h = 0; h < nHits; h++) _enrageHitBuf[h] = _hitDmg[h];
            _enrageExtraDmgBuf[0] = 0;
            for (int sk = 1; sk <= maxSk; sk++)
            {
                int rowOff = sk * stride;
                int extraSum = 0;
                int lastIr = -2, lastSf = -2, lastDmg = 0;
                for (int h = 0; h < nHits; h++)
                {
                    int ir = _hitIntentRow[h];
                    int sf = _hitSourceFoe[h];
                    if (_hitPowered[h] && sf >= 0 && sf < foeEnrage.Length && foeEnrage[sf] > 0
                        && ir >= 0 && ir < _intentAttacks.Length && _intentAttacks[ir] is AttackIntent atk && atk.DamageCalc != null)
                    {
                        int nd;
                        if (ir == lastIr && sf == lastSf) nd = lastDmg;
                        else
                        {
                            int ei = _calcFoes[sf] - allyCount;
                            decimal mod = _hooks.ModifyDamage(_run, _cs, player.Creature, _cs._enemies[ei], atk.DamageCalc() + (decimal)(sk * foeEnrage[sf]), ValueProp.Move, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
                            nd = Math.Max(0, (int)mod);
                            lastIr = ir; lastSf = sf; lastDmg = nd;
                        }
                        _enrageHitBuf[rowOff + h] = nd;
                        if (nd > _hitDmg[h]) extraSum += nd - _hitDmg[h];
                    }
                    else
                    {
                        _enrageHitBuf[rowOff + h] = _hitDmg[h];
                    }
                }
                _enrageExtraDmgBuf[sk] = extraSum;
            }
        }
        if (taintedActive && maxTaint > 0)
        {
            int needBuf = (maxTaint + 1) * stride;
            if (_taintedHitBuf.Length < needBuf) _taintedHitBuf = new int[Math.Max(needBuf, _taintedHitBuf.Length * 2)];
            if (_taintedExtraDmgBuf.Length < maxTaint + 1) _taintedExtraDmgBuf = new int[Math.Max(maxTaint + 1, _taintedExtraDmgBuf.Length * 2)];
            for (int h = 0; h < nHits; h++) _taintedHitBuf[h] = _hitDmg[h];
            _taintedExtraDmgBuf[0] = 0;
            for (int t = 1; t <= maxTaint; t++)
            {
                int extraT = 0;
                int artLeft = artifact;
                for (int play = 0; play < t; play++)
                {
                    for (int j = 0; j < vitalSparkSources.Length; j++)
                    {
                        if (artLeft > 0) artLeft--;
                        else extraT += vitalSparkSources[j];
                    }
                }
                int rowOff = t * stride;
                if (extraT <= 0)
                {
                    for (int h = 0; h < nHits; h++) _taintedHitBuf[rowOff + h] = _hitDmg[h];
                    _taintedExtraDmgBuf[t] = 0;
                    continue;
                }
                int extraSum = 0;
                int lastIr = -2, lastSf = -2, lastDmg = 0;
                for (int h = 0; h < nHits; h++)
                {
                    int ir = _hitIntentRow[h];
                    int sf = _hitSourceFoe[h];
                    if (_hitPowered[h] && ir >= 0 && ir < _intentAttacks.Length && _intentAttacks[ir] is AttackIntent atk && atk.DamageCalc != null)
                    {
                        int nd;
                        if (ir == lastIr && sf == lastSf) nd = lastDmg;
                        else
                        {
                            int ei = _calcFoes[sf] - allyCount;
                            decimal mod = _hooks.ModifyDamage(_run, _cs, player.Creature, _cs._enemies[ei], atk.DamageCalc() + extraT, ValueProp.Move, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
                            nd = Math.Max(0, (int)mod);
                            lastIr = ir; lastSf = sf; lastDmg = nd;
                        }
                        _taintedHitBuf[rowOff + h] = nd;
                        if (nd > _hitDmg[h]) extraSum += nd - _hitDmg[h];
                    }
                    else
                    {
                        _taintedHitBuf[rowOff + h] = _hitDmg[h];
                    }
                }
                _taintedExtraDmgBuf[t] = extraSum;
            }
        }
    }

    private void SolveCalc6Orbs(
        Player player, PlayerCombatState pcs, bool playerSide,
        int nCand, int nFoe, int nHittable,
        int energy, int stars, int arrows, in CalcLimits limits, in CalcReplayBudget replay,
        int hp, int block, int baseEndBlock, int baseBlockReachable, int baseLossMin,
        int plating, int baseFrostBlock, int cloakClaspBlk, bool cloakClasp, bool rippleBasin, int attacksPlayedTurn,
        bool orichalcum, bool fakeOrichalcum, int shadowmeldAmt, int consumingShadowOrder, int shadowmeldOrder,
        int handCount, int chemXBonus,
        int wuppyHp, int ostyHp, bool intangible, bool tungstenRod, int beatingRemCap, int buffers,
        int thorns, int reflect, int effFlameBarrier, int effPlayerDoom,
        bool witherActive, ReadOnlySpan<int> witherCardsLeft, int nextWitherDmg,
        bool taintedActive, ReadOnlySpan<int> vitalSparkSources, int artifact,
        bool enrageActive, ReadOnlySpan<int> foeEnrage,
        ReadOnlySpan<int> foeHpSpan, ReadOnlySpan<int> foeBlockSpan, ReadOnlySpan<bool> foeCanDie, ReadOnlySpan<int> foeExplosive,
        int nHits,
        out int orbFrontKind, out int orbFrontEvokeVal, out bool orbFullSlots,
        out int bestNetFrostBlock, out int bestNetPlasmaEnergy, out int bestOrbEvokeDmgBestFoe,
        out int bestOrbHpLossMin, out int bestOrbTotalBlockReachable,
        out bool darkLethalNow, out bool orbEvokeKillsAny,
        Span<int> bestOrbDmgPerFoe, Span<int> bestOrbHpDmgPerFoe,
        Span<int> bestOrbCombinedDmgPerFoe, Span<int> bestOrbCombinedHpDmgPerFoe)
    {
        bestOrbDmgPerFoe.Clear();
        bestOrbHpDmgPerFoe.Clear();
        bestOrbCombinedDmgPerFoe.Clear();
        bestOrbCombinedHpDmgPerFoe.Clear();
        orbFrontKind = OrbKind6.None;
        orbFrontEvokeVal = 0;
        orbFullSlots = false;
        bestNetFrostBlock = 0;
        bestNetPlasmaEnergy = 0;
        bestOrbEvokeDmgBestFoe = 0;
        bestOrbHpLossMin = baseLossMin;
        bestOrbTotalBlockReachable = baseBlockReachable;
        darkLethalNow = false;
        orbEvokeKillsAny = false;

        OrbQueue oqQuick = pcs.OrbQueue;
        int quickCap = oqQuick.Capacity;
        int quickLen = oqQuick.Orbs.Count;
        if (quickLen > 0)
        {
            orbFrontKind = ClassifyOrbModel(oqQuick.Orbs[0]);
            orbFrontEvokeVal = Math.Max(0, (int)oqQuick.Orbs[0].EvokeVal);
        }
        orbFullSlots = quickCap > 0 && quickLen >= quickCap;

        if (!playerSide)
        {
            return;
        }

        bool hasQuickCs = quickLen > 0 && FindPowerFast<ConsumingShadowPower>(player.Creature) != null;
        bool canPlayAnyCard = limits.MaxCards > 0 && nCand > 0;

        // First scan whether hand has any core deterministic orb card (evoke/channel).
        bool hasAnyCoreOrb = false;
        if (canPlayAnyCard)
        {
            for (int i = 0; i < nCand; i++)
            {
                ref CalcCard cc = ref _calcCards[i];
                if (cc.Model == null) continue;
                if (cc.IsSkill && limits.MaxSkills <= 0) continue;
                if (cc.IsBound && limits.MaxBound <= 0) continue;
                if (IsCoreDeterministicOrbCard(cc.Model, quickLen, quickCap))
                {
                    hasAnyCoreOrb = true;
                    break;
                }
            }
        }

        // Collect top-7 prioritized playable orb-manipulating cards (incl. Focus/Slot cards when relevant).
        // When orbs are full (or near-full) with a front Dark Orb, boost the best slot-adder (Modded/Capacitor)
        // to priority 96 (top-5 guaranteed in depth-3 search!) while keeping any redundant 2nd slot-adder at 78.
        Span<int> orbCands = stackalloc int[7];
        Span<int> orbPrio = stackalloc int[7];
        int nOrbCands = 0;
        if (canPlayAnyCard)
        {
            bool quickFrontDark = orbFrontKind == OrbKind6.Dark;
            bool quickNearFull = quickCap > 0 && quickLen + 1 >= quickCap;
            int bestSlotAdderCi = -1;
            int bestSlotAdderCost = int.MaxValue;
            if (quickCap < 10 && hasAnyCoreOrb)
            {
                for (int i = 0; i < nCand; i++)
                {
                    ref CalcCard cc = ref _calcCards[i];
                    if (cc.Model is not (Capacitor or Modded)) continue;
                    if (cc.IsSkill && limits.MaxSkills <= 0) continue;
                    if (cc.IsBound && limits.MaxBound <= 0) continue;
                    PeekWaivedCost(cc.FreeMask, cc.Cost, cc.Star,
                        limits.FreeAnyBoth, limits.FreeAnyEng, limits.FreeSkl, limits.FreeAtk, limits.FreePwr, limits.FreeEth,
                        out int ec, out int es);
                    if (ec > energy || es > stars) continue;
                    int scoreCost = ec * 10 + es;
                    if (bestSlotAdderCi < 0 || scoreCost < bestSlotAdderCost)
                    {
                        bestSlotAdderCi = i;
                        bestSlotAdderCost = scoreCost;
                    }
                }
            }

            for (int i = 0; i < nCand; i++)
            {
                ref CalcCard cc = ref _calcCards[i];
                CardModel? cm = cc.Model;
                if (cm == null) continue;
                if (cc.IsSkill && limits.MaxSkills <= 0) continue;
                if (cc.IsBound && limits.MaxBound <= 0) continue;
                bool okOrb = IsCoreDeterministicOrbCard(cm, quickLen, quickCap)
                    || ((cm is Defragment or BiasedCognition or Hotfix) && (quickLen > 0 || hasAnyCoreOrb))
                    || ((cm is Capacitor or Modded) && quickCap < 10 && hasAnyCoreOrb);
                if (!okOrb) continue;
                bool isRedundantSlotAdder = (cm is Capacitor or Modded) && bestSlotAdderCi >= 0 && i != bestSlotAdderCi;
                int pr = OrbCardPriority(cm, orbFullSlots, quickNearFull, quickFrontDark, isRedundantSlotAdder);
                if (nOrbCands < orbCands.Length)
                {
                    orbCands[nOrbCands] = i;
                    orbPrio[nOrbCands] = pr;
                    nOrbCands++;
                }
                else
                {
                    int worst = 0;
                    for (int j = 1; j < nOrbCands; j++)
                    {
                        if (orbPrio[j] < orbPrio[worst]) worst = j;
                    }
                    if (pr > orbPrio[worst])
                    {
                        orbCands[worst] = i;
                        orbPrio[worst] = pr;
                    }
                }
            }
        }
        if (nOrbCands == 0 && !hasQuickCs)
        {
            return;
        }
        // Sort orbCands descending by priority so top-5 are always included in depth-3 search.
        for (int a = 1; a < nOrbCands; a++)
        {
            int ki = orbCands[a];
            int kp = orbPrio[a];
            int j = a - 1;
            while (j >= 0 && orbPrio[j] < kp)
            {
                orbCands[j + 1] = orbCands[j];
                orbPrio[j + 1] = orbPrio[j];
                j--;
            }
            orbCands[j + 1] = ki;
            orbPrio[j + 1] = kp;
        }

        Span<OrbSimSlot> initQ = stackalloc OrbSimSlot[10];
        int initLen = InitOrbSimQueue(player, pcs, initQ, out int initCap, out int focus, out int infusedBonus, out int thunderAmt, out bool goldCables, out int csAmt, out int loopAmt);
        orbFrontKind = initLen > 0 ? initQ[0].Kind : OrbKind6.None;
        orbFrontEvokeVal = initLen > 0 ? initQ[0].Evoke : 0;
        orbFullSlots = initCap > 0 && initLen >= initCap;

        Span<int> baseCsGlassHits = stackalloc int[12];
        Span<int> baseCsLightHits = stackalloc int[24];
        Span<int> baseCsDarkHits = stackalloc int[12];
        ComputeOrbQueueEotValues(initQ, initLen, focus, goldCables, csAmt, thunderAmt,
            out int baseEotFrost, out int baseEotGlass, out int baseEotLight,
            out int baseCsFrost, out int baseCsGlass, out int baseCsLight,
            baseCsGlassHits, out int nBaseCsGlass, baseCsLightHits, out int nBaseCsLight, baseCsDarkHits, out int nBaseCsDark);
        int baseTotFrostEot = baseEotFrost + baseCsFrost;
        bool zeroBaseSlots = player.Character.BaseOrbSlotCount == 0;
        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;

        // Precompute non-orb block cards for fast greedy remaining-energy block pairing.
        Span<int> nonOrbBlkIdx = stackalloc int[16];
        int nNonOrbBlk = 0;
        bool hasNonOrbBloodWall = false;
        if (nOrbCands > 0)
        {
            for (int i = 0; i < nCand && nNonOrbBlk < nonOrbBlkIdx.Length; i++)
            {
                ref CalcCard cc = ref _calcCards[i];
                if (cc.Block <= 0 || cc.IsX || cc.IsStarX || cc.IsOstySacrifice) continue;
                if (cc.IsSkill && limits.MaxSkills <= 0) continue;
                if (cc.IsBound && limits.MaxBound <= 0) continue;
                bool isOrbCand = false;
                for (int oi = 0; oi < nOrbCands; oi++)
                {
                    if (orbCands[oi] == i) { isOrbCand = true; break; }
                }
                if (isOrbCand) continue;
                if (Options.CalcClassTruthMisc && cc.SelfHpLoss > 0 && cc.Model is BloodWall) hasNonOrbBloodWall = true;
                nonOrbBlkIdx[nNonOrbBlk++] = i;
            }
        }

        // Precompute enemy HP, defense guards, ShouldDie, revive/phase flags, and CrabRage ONCE before sequence loop.
        Span<int> curFoeHp = stackalloc int[nFoe];
        Span<int> curFoeBlk = stackalloc int[nFoe];
        Span<bool> curFoeHit = stackalloc bool[nFoe];
        Span<int> initFoeSlip = stackalloc int[nFoe];
        Span<int> initFoeBuf = stackalloc int[nFoe];
        Span<bool> initFoeIntang = stackalloc bool[nFoe];
        Span<int> initFoeHs = stackalloc int[nFoe];
        Span<bool> initFoeShouldDie = stackalloc bool[nFoe];
        Span<bool> initFoeUnmodeledGuard = stackalloc bool[nFoe];
        Span<bool> initFoeHasIllusion = stackalloc bool[nFoe];
        Span<bool> initFoeWouldRevive = stackalloc bool[nFoe];
        Span<bool> initFoeIsSecondary = stackalloc bool[nFoe];
        Span<bool> initFoeStopsEnd = stackalloc bool[nFoe];
        Span<int> initFoeCrabStr = stackalloc int[nFoe];
        Span<bool> baseCsKillsFoe = stackalloc bool[nFoe];
        int anyInitCrabFoe = 0;
        int soleHittableFoe = -1;
        int nPrimaryFoes = 0;
        for (int f = 0; f < nFoe; f++)
        {
            int er = _calcFoes[f];
            curFoeHp[f] = _w.Get(T.Creatures, er, CreatureC.Hp);
            curFoeBlk[f] = Math.Max(0, _w.Get(T.Creatures, er, CreatureC.Block));
            curFoeHit[f] = _w.Get(T.Creatures, er, CreatureC.Hittable) == 1;
            if (curFoeHit[f] && soleHittableFoe < 0) soleHittableFoe = f;
            baseCsKillsFoe[f] = false;
            int ei = er - allyCount;
            if (ei >= 0 && ei < enemies.Count)
            {
                Creature en = enemies[ei];
                ScanEnemyCalc6Powers(en, out EnemyCalc6Powers ep);
                initFoeSlip[f] = ep.SlipperyAmt;
                initFoeBuf[f] = ep.BufferAmt;
                initFoeIntang[f] = ep.HasIntangible;
                initFoeHs[f] = ep.HardenedShell != null ? Math.Max(0, ep.HardenedShell.DisplayAmount) : int.MaxValue;
                initFoeShouldDie[f] = Hook.ShouldDie(_run, _cs, en, out _);
                initFoeUnmodeledGuard[f] = ep.HasHardToKill || ep.HasCurlUp;
                initFoeHasIllusion[f] = ep.HasIllusion;
                initFoeWouldRevive[f] = ep.HasAdaptable || ep.HasReattach || ep.HasSteamEruption || ep.HasIllusion;
                initFoeIsSecondary[f] = ep.HasMinion;
                initFoeStopsEnd[f] = initFoeWouldRevive[f] || HasStopCombatPower(en);
                if (!ep.HasMinion) nPrimaryFoes++;
                initFoeCrabStr[f] = ep.CrabRage != null ? Math.Max(0, ep.CrabRage.DynamicVars.Strength.IntValue) : 0;
                if (initFoeCrabStr[f] > 0) anyInitCrabFoe++;
            }
            else
            {
                initFoeSlip[f] = 0; initFoeBuf[f] = 0; initFoeIntang[f] = false; initFoeHs[f] = int.MaxValue;
                initFoeShouldDie[f] = false; initFoeUnmodeledGuard[f] = false; initFoeHasIllusion[f] = false;
                initFoeWouldRevive[f] = false; initFoeIsSecondary[f] = false; initFoeStopsEnd[f] = false; initFoeCrabStr[f] = 0;
            }
        }
        bool hasDeadStopCombat = false;
        for (int ei = 0; ei < enemies.Count; ei++)
        {
            if (!enemies[ei].IsAlive && HasStopCombatPower(enemies[ei]))
            {
                hasDeadStopCombat = true;
                break;
            }
        }
        bool usePrimaryRule = nPrimaryFoes > 0 && !hasDeadStopCombat;

        Span<int> simHp = stackalloc int[nFoe];
        Span<int> simBlk = stackalloc int[nFoe];
        Span<int> simTotD = stackalloc int[nFoe];
        Span<int> simHpD = stackalloc int[nFoe];
        Span<int> simSlip = stackalloc int[nFoe];
        Span<int> simBuf = stackalloc int[nFoe];
        Span<int> simHs = stackalloc int[nFoe];
        Span<bool> simIntang = stackalloc bool[nFoe];
        Span<bool> simAlive = stackalloc bool[nFoe];

        // Baseline 0-card ConsumingShadowPower EOT evoke simulation (ensures FOE_CALC6/TURN_CALC6 consistency
        // even with 0 orb cards in hand, and records baseCsKillsFoe so no-op cards aren't falsely tagged lethal).
        if (csAmt > 0 && (nBaseCsDark > 0 || nBaseCsGlass > 0 || (nHittable == 1 && nBaseCsLight > 0)))
        {
            for (int f = 0; f < nFoe; f++)
            {
                simHp[f] = curFoeHp[f];
                simBlk[f] = curFoeBlk[f];
                simTotD[f] = 0;
                simHpD[f] = 0;
                simAlive[f] = curFoeHit[f] && curFoeHp[f] != 0;
                simSlip[f] = initFoeSlip[f];
                simBuf[f] = initFoeBuf[f];
                simIntang[f] = initFoeIntang[f];
                simHs[f] = initFoeHs[f];
            }
            for (int gi = 0; gi < nBaseCsGlass; gi++)
            {
                for (int f = 0; f < nFoe; f++)
                {
                    if (simAlive[f]) ApplyOneOrbSimHit(f, baseCsGlassHits[gi], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                }
            }
            if (nHittable == 1 && soleHittableFoe >= 0)
            {
                for (int li = 0; li < nBaseCsLight; li++)
                {
                    ApplyOneOrbSimHit(soleHittableFoe, baseCsLightHits[li], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                }
            }
            bool detBaseCsDark = nHittable == 1 || (baseEotLight == 0 && baseCsLight == 0 && baseEotGlass == 0);
            if (detBaseCsDark && nBaseCsDark > 0)
            {
                bool allKnownHp = true;
                if (nHittable > 1)
                {
                    for (int f = 0; f < nFoe; f++)
                    {
                        if (simAlive[f] && simHp[f] < 0) { allKnownHp = false; break; }
                    }
                }
                if (allKnownHp)
                {
                    for (int di = 0; di < nBaseCsDark; di++)
                    {
                        int wf = -1;
                        int whp = int.MaxValue;
                        for (int f = 0; f < nFoe; f++)
                        {
                            if (!simAlive[f]) continue;
                            int actualHp = simHp[f] >= 0 ? simHp[f] : int.MaxValue;
                            if (nHittable == 1) { wf = f; break; }
                            if (actualHp < whp) { whp = actualHp; wf = f; }
                        }
                        if (wf < 0) break;
                        bool aliveBefore = simAlive[wf];
                        ApplyOneOrbSimHit(wf, baseCsDarkHits[di], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                        if (aliveBefore && !simAlive[wf] && curFoeHp[wf] >= 0 && initFoeShouldDie[wf])
                        {
                            darkLethalNow = true;
                            orbEvokeKillsAny = true;
                        }
                    }
                }
            }
            for (int f = 0; f < nFoe; f++)
            {
                if (simTotD[f] > bestOrbDmgPerFoe[f]) bestOrbDmgPerFoe[f] = simTotD[f];
                if (simHpD[f] > bestOrbHpDmgPerFoe[f]) bestOrbHpDmgPerFoe[f] = simHpD[f];
                if (simTotD[f] > bestOrbEvokeDmgBestFoe) bestOrbEvokeDmgBestFoe = simTotD[f];
                if (curFoeHp[f] >= 0 && simHpD[f] >= curFoeHp[f] && initFoeShouldDie[f])
                {
                    orbEvokeKillsAny = true;
                    if (!initFoeUnmodeledGuard[f] && !initFoeHasIllusion[f])
                    {
                        baseCsKillsFoe[f] = true;
                    }
                }
            }
        }
        if (nOrbCands == 0)
        {
            return;
        }

        // Precompute Enrage & Tainted hit damage tables ONCE before the state loop (zero per-state ModifyDamage overhead).
        const int MaxPrecompPlays = 24;
        if (enrageActive || taintedActive)
        {
            BuildCalc6AdditiveHitTables(player, nHits, enrageActive ? MaxPrecompPlays : 0, taintedActive ? MaxPrecompPlays : 0,
                enrageActive, foeEnrage, taintedActive, vitalSparkSources, artifact);
        }
        int stride = Math.Max(1, nHits);
        int witherHitDmg = intangible ? Math.Min(nextWitherDmg, 1) : nextWitherDmg;
        bool evalEveryNonOrbPrefix = witherActive || taintedActive || enrageActive || hasNonOrbBloodWall;

        const int MaxOrbStates = 128;
        Span<byte> seqLenArr = stackalloc byte[MaxOrbStates];
        Span<byte> seq0Arr = stackalloc byte[MaxOrbStates];
        Span<byte> seq1Arr = stackalloc byte[MaxOrbStates];
        Span<byte> seq2Arr = stackalloc byte[MaxOrbStates];
        Span<byte> seqRecDepth = stackalloc byte[MaxOrbStates];
        Span<byte> seqRecFirstCi = stackalloc byte[MaxOrbStates];
        Span<uint> seqRecKillMask = stackalloc uint[MaxOrbStates];
        Span<bool> seqRecKillsAll = stackalloc bool[MaxOrbStates];
        int nSeqs = 0;
        int maxDepth = Math.Min(3, nOrbCands);
        int depth3Cap = Math.Min(5, nOrbCands);
        for (int a = 0; a < nOrbCands && nSeqs < MaxOrbStates; a++)
        {
            seqLenArr[nSeqs] = 1; seq0Arr[nSeqs] = (byte)a; nSeqs++;
            if (maxDepth >= 2)
            {
                for (int b = 0; b < nOrbCands && nSeqs < MaxOrbStates; b++)
                {
                    if (b == a) continue;
                    seqLenArr[nSeqs] = 2; seq0Arr[nSeqs] = (byte)a; seq1Arr[nSeqs] = (byte)b; nSeqs++;
                    if (maxDepth >= 3 && a < depth3Cap && b < depth3Cap)
                    {
                        for (int c = 0; c < depth3Cap && nSeqs < MaxOrbStates; c++)
                        {
                            if (c == a || c == b) continue;
                            seqLenArr[nSeqs] = 3; seq0Arr[nSeqs] = (byte)a; seq1Arr[nSeqs] = (byte)b; seq2Arr[nSeqs] = (byte)c; nSeqs++;
                        }
                    }
                }
            }
        }

        Span<OrbSimSlot> q = stackalloc OrbSimSlot[10];
        Span<int> darkHits = stackalloc int[32];
        Span<int> glassHits = stackalloc int[32];
        Span<int> lightHits = stackalloc int[32];
        Span<int> csGlassHits = stackalloc int[12];
        Span<int> csLightHits = stackalloc int[24];
        Span<int> csDarkHits = stackalloc int[12];
        Span<bool> killedMidTurn = stackalloc bool[nFoe];
        Span<bool> foeDeadByOrb = stackalloc bool[nFoe];
        Span<int> midTurnExpHits = stackalloc int[Math.Max(1, nFoe)];
        Span<int> eotExpHits = stackalloc int[Math.Max(1, nFoe)];
        Span<int> crabStrPerFoe = stackalloc int[nFoe];
        Span<int> witherHitsBuf = stackalloc int[24];
        Span<int> dynHitOverride = stackalloc int[Math.Max(1, nHits)];
        Span<int> seq = stackalloc int[3];
        Span<int> stepEffReplay = stackalloc int[3];
        Span<int> minFoeKillDepth = stackalloc int[nFoe];
        for (int f = 0; f < nFoe; f++) minFoeKillDepth[f] = int.MaxValue;
        int minAllKillDepth = int.MaxValue;
        int bestLossMinLocal = baseLossMin;
        int bestBlkReachLocal = baseBlockReachable;

        for (int si = 0; si < nSeqs; si++)
        {
            seqRecDepth[si] = 0;
            seqRecFirstCi[si] = 0;
            seqRecKillMask[si] = 0;
            seqRecKillsAll[si] = false;

            int depth = seqLenArr[si];
            seq[0] = seq0Arr[si];
            seq[1] = seq1Arr[si];
            seq[2] = seq2Arr[si];

            for (int i = 0; i < initLen; i++) q[i] = initQ[i];
            int qLen = initLen;
            int qCap = initCap;
            int curFocus = focus;
            int curCsAmt = csAmt;

            int curE = energy;
            int curS = stars;
            int curA = arrows;
            int cardsUsed = 0;
            int skillsUsed = 0;
            int boundUsed = 0;
            int totalPlays = 0;
            int skillPlays = 0;
            int taintedPlays = 0;
            bool usedAtk = false;
            int cardDirectBlk = 0;
            int frostEvkBlk = 0;
            int plasmaEng = 0;
            int energySpent = 0;
            int xUsed = 0;
            int freeBothRem = limits.FreeAnyBoth;
            int freeEngRem = limits.FreeAnyEng;
            int freeSklRem = limits.FreeSkl;
            int freeAtkRem = limits.FreeAtk;
            int freePwrRem = limits.FreePwr;
            int freeEthRem = limits.FreeEth;

            int repDup = replay.AnyDup;
            int repEcho = replay.AnyEcho;
            int repAxe = replay.AnyAxe;
            int repBurst = replay.SkillBurst;
            int repOneTwo = replay.AtkOneTwo;
            int repWahCho = replay.WahChoKi;

            int nDark = 0, nGlass = 0, nLight = 0;
            bool seqValid = true;

            for (int step = 0; step < depth; step++)
            {
                int ci = orbCands[seq[step]];
                ref CalcCard cc = ref _calcCards[ci];
                if (cardsUsed + 1 > limits.MaxCards) { seqValid = false; break; }
                if (cc.IsSkill && skillsUsed + 1 > limits.MaxSkills) { seqValid = false; break; }
                if (cc.IsBound && boundUsed + 1 > limits.MaxBound) { seqValid = false; break; }
                if (cc.UsesArrow && curA <= 0) { seqValid = false; break; }

                int cCost = cc.Cost;
                int cStar = cc.Star;
                if (cc.FreeMask != 0)
                {
                    TryConsumeWaiver(cc.FreeMask, ref cCost, ref cStar,
                        ref freeBothRem, ref freeEngRem, ref freeSklRem, ref freeAtkRem, ref freePwrRem, ref freeEthRem);
                }
                int xVal = 0;
                if (cc.IsX)
                {
                    if (xUsed > 0 || cStar > curS) { seqValid = false; break; }
                    int rawE = curE;
                    bool plusOne = cc.Model != null && cc.Model.IsUpgraded && (cc.Model is MultiCast or Tempest);
                    xVal = rawE + chemXBonus + (plusOne ? 1 : 0);
                    energySpent += rawE;
                    curE = 0;
                    curS -= cStar;
                    xUsed++;
                }
                else
                {
                    if (cCost > curE || cStar > curS) { seqValid = false; break; }
                    curE -= cCost;
                    curS -= cStar;
                    energySpent += cCost;
                }
                if (cc.UsesArrow) curA--;
                cardsUsed++;
                if (cc.IsSkill) skillsUsed++;
                if (cc.IsBound) boundUsed++;
                if (cc.IsAttack) usedAtk = true;

                int extraRep = 0;
                if (repDup > 0) { extraRep++; repDup--; }
                if (repEcho > 0) { extraRep++; repEcho--; }
                if (repAxe > 0) { extraRep++; repAxe--; }
                if (cc.IsSkill && repBurst > 0) { extraRep++; repBurst--; }
                if (cc.IsAttack && repOneTwo > 0) { extraRep++; repOneTwo--; }
                if (cc.IsWahOrCho && repWahCho > 0) { extraRep++; repWahCho--; }
                int effReplay = cc.ReplayMult + extraRep;
                stepEffReplay[step] = effReplay;

                totalPlays += effReplay;
                if (cc.IsSkill) skillPlays += effReplay;
                if (cc.IsTainted) taintedPlays += effReplay;
                cardDirectBlk += cc.Block + cc.BlockSingle * extraRep;

                int plasmaBefore = plasmaEng;
                SimOrbCardEffect(cc.Model!, effReplay, xVal, nHittable, zeroBaseSlots,
                    q, ref qLen, ref qCap, ref curFocus, infusedBonus, thunderAmt, ref curCsAmt,
                    ref frostEvkBlk, ref plasmaEng, darkHits, ref nDark, glassHits, ref nGlass, lightHits, ref nLight);
                int plasmaGainStep = plasmaEng - plasmaBefore;
                if (plasmaGainStep > 0)
                {
                    curE += plasmaGainStep;
                }
            }
            if (!seqValid) continue;

            // Compute EOT passive block/dmg delta after this sequence (using updated curFocus & curCsAmt;
            // LoopPower fires at start of NEXT turn, never this turn!)
            ComputeOrbQueueEotValues(q, qLen, curFocus, goldCables, curCsAmt, thunderAmt,
                out int newEotFrost, out int newEotGlass, out int newEotLight,
                out int newCsFrost, out int newCsGlass, out int newCsLight,
                csGlassHits, out int nCsGlass, csLightHits, out int nCsLight, csDarkHits, out int nCsDark);
            int netOrbFrostBlk = frostEvkBlk + (newEotFrost + newCsFrost - baseTotFrostEot);
            if (netOrbFrostBlk > bestNetFrostBlock)
            {
                bestNetFrostBlock = netOrbFrostBlk;
            }
            int netPlasma = plasmaEng - energySpent;
            if (plasmaEng > 0 && netPlasma > bestNetPlasmaEnergy)
            {
                bestNetPlasmaEnergy = netPlasma;
            }

            // Step B: Run deterministic orb-evoke damage simulation BEFORE CalcSimLoss so dead attackers' incoming
            // hits are cancelled AND mid-turn vs EOT ExplosivePower self-damage hits are accounted for!
            bool anyOrbFoeKilled = false;
            bool allFoesTrulyDeadMidTurn = false;
            bool allFoesTrulyDeadByEot = false;
            int nMidExp = 0;
            int nEotExp = 0;
            bool anyCrabTriggered = false;
            bool hasMidEvokeDmg = nDark > 0 || nGlass > 0 || (nHittable == 1 && nLight > 0);
            bool hasCsEvokeDmg = nCsDark > 0 || nCsGlass > 0 || (nHittable == 1 && nCsLight > 0);
            if (hasMidEvokeDmg || hasCsEvokeDmg)
            {
                for (int f = 0; f < nFoe; f++)
                {
                    simHp[f] = curFoeHp[f];
                    simBlk[f] = curFoeBlk[f];
                    simTotD[f] = 0;
                    simHpD[f] = 0;
                    simAlive[f] = curFoeHit[f] && curFoeHp[f] != 0;
                    simSlip[f] = initFoeSlip[f];
                    simBuf[f] = initFoeBuf[f];
                    simIntang[f] = initFoeIntang[f];
                    simHs[f] = initFoeHs[f];
                    killedMidTurn[f] = false;
                    foeDeadByOrb[f] = false;
                    crabStrPerFoe[f] = 0;
                }

                // ---- Phase B1: Mid-turn evokes (before EOT Frost block & before Wither) ----
                // 1) Glass AoE hits
                for (int gi = 0; gi < nGlass; gi++)
                {
                    for (int f = 0; f < nFoe; f++)
                    {
                        if (simAlive[f]) ApplyOneOrbSimHit(f, glassHits[gi], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                    }
                }
                // 2) Lightning hits when sole hittable enemy
                if (nHittable == 1 && soleHittableFoe >= 0)
                {
                    for (int li = 0; li < nLight; li++) ApplyOneOrbSimHit(soleHittableFoe, lightHits[li], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                }
                // 3) Dark hits (each hits current lowest-HP alive hittable enemy!)
                bool seqDarkKilledAny = false;
                for (int di = 0; di < nDark; di++)
                {
                    int wf = -1;
                    int whp = int.MaxValue;
                    for (int f = 0; f < nFoe; f++)
                    {
                        if (!simAlive[f]) continue;
                        int ei = _calcFoes[f] - allyCount;
                        int actualHp = simHp[f] >= 0 ? simHp[f] : (ei >= 0 && ei < enemies.Count ? enemies[ei].CurrentHp : int.MaxValue);
                        if (actualHp < whp)
                        {
                            whp = actualHp;
                            wf = f;
                        }
                    }
                    if (wf < 0) break;
                    bool aliveBefore = simAlive[wf];
                    ApplyOneOrbSimHit(wf, darkHits[di], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                    if (aliveBefore && !simAlive[wf] && curFoeHp[wf] >= 0 && initFoeShouldDie[wf])
                    {
                        seqDarkKilledAny = true;
                    }
                }

                allFoesTrulyDeadMidTurn = nFoe > 0 && !hasDeadStopCombat;
                for (int f = 0; f < nFoe; f++)
                {
                    bool kMid = curFoeHit[f] && curFoeHp[f] > 0 && !simAlive[f]
                        && initFoeShouldDie[f] && !initFoeUnmodeledGuard[f] && !initFoeHasIllusion[f];
                    killedMidTurn[f] = kMid;
                    foeDeadByOrb[f] = kMid;
                    if (kMid)
                    {
                        anyOrbFoeKilled = true;
                        if (foeExplosive[f] > 0 && nMidExp < midTurnExpHits.Length)
                        {
                            midTurnExpHits[nMidExp++] = intangible ? Math.Min(foeExplosive[f], 1) : foeExplosive[f];
                        }
                    }
                    bool requiredForWin = usePrimaryRule ? !initFoeIsSecondary[f] : true;
                    if (requiredForWin && (!kMid || initFoeStopsEnd[f]))
                    {
                        allFoesTrulyDeadMidTurn = false;
                    }
                }

                // ---- Phase B2: EOT ConsumingShadowPower EvokeLast (AfterSideTurnEnd, AFTER EOT Frost block!) ----
                if (!allFoesTrulyDeadMidTurn && hasCsEvokeDmg)
                {
                    for (int gi = 0; gi < nCsGlass; gi++)
                    {
                        for (int f = 0; f < nFoe; f++)
                        {
                            if (simAlive[f]) ApplyOneOrbSimHit(f, csGlassHits[gi], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                        }
                    }
                    if (nHittable == 1 && soleHittableFoe >= 0)
                    {
                        for (int li = 0; li < nCsLight; li++)
                        {
                            ApplyOneOrbSimHit(soleHittableFoe, csLightHits[li], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                        }
                    }
                    bool detCsDark = nHittable == 1 || (newEotLight == 0 && newCsLight == 0 && newEotGlass == 0);
                    if (detCsDark && nCsDark > 0)
                    {
                        bool allKnownHp = true;
                        if (nHittable > 1)
                        {
                            for (int f = 0; f < nFoe; f++)
                            {
                                if (simAlive[f] && simHp[f] < 0) { allKnownHp = false; break; }
                            }
                        }
                        if (allKnownHp)
                        {
                            for (int di = 0; di < nCsDark; di++)
                            {
                                int wf = -1;
                                int whp = int.MaxValue;
                                for (int f = 0; f < nFoe; f++)
                                {
                                    if (!simAlive[f]) continue;
                                    if (nHittable == 1) { wf = f; break; }
                                    int actualHp = simHp[f] >= 0 ? simHp[f] : int.MaxValue;
                                    if (actualHp < whp)
                                    {
                                        whp = actualHp;
                                        wf = f;
                                    }
                                }
                                if (wf < 0) break;
                                bool aliveBefore = simAlive[wf];
                                ApplyOneOrbSimHit(wf, csDarkHits[di], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                                if (aliveBefore && !simAlive[wf] && curFoeHp[wf] >= 0 && initFoeShouldDie[wf])
                                {
                                    seqDarkKilledAny = true;
                                }
                            }
                        }
                    }

                    for (int f = 0; f < nFoe; f++)
                    {
                        if (killedMidTurn[f]) continue;
                        bool kEot = curFoeHit[f] && curFoeHp[f] > 0 && !simAlive[f]
                            && initFoeShouldDie[f] && !initFoeUnmodeledGuard[f] && !initFoeHasIllusion[f];
                        if (kEot)
                        {
                            foeDeadByOrb[f] = true;
                            anyOrbFoeKilled = true;
                            if (foeExplosive[f] > 0 && nEotExp < eotExpHits.Length)
                            {
                                eotExpHits[nEotExp++] = intangible ? Math.Min(foeExplosive[f], 1) : foeExplosive[f];
                            }
                        }
                    }
                }

                if (seqDarkKilledAny)
                {
                    darkLethalNow = true;
                    orbEvokeKillsAny = true;
                }

                allFoesTrulyDeadByEot = nFoe > 0 && !hasDeadStopCombat;
                for (int f = 0; f < nFoe; f++)
                {
                    bool requiredForWin = usePrimaryRule ? !initFoeIsSecondary[f] : true;
                    if (requiredForWin && (!foeDeadByOrb[f] || initFoeStopsEnd[f]))
                    {
                        allFoesTrulyDeadByEot = false;
                        break;
                    }
                }
                if (allFoesTrulyDeadByEot && usePrimaryRule)
                {
                    for (int f = 0; f < nFoe; f++)
                    {
                        if (initFoeIsSecondary[f]) foeDeadByOrb[f] = true;
                    }
                }

                if (anyOrbFoeKilled && !allFoesTrulyDeadByEot && anyInitCrabFoe > 0)
                {
                    int deadCount = 0;
                    for (int f = 0; f < nFoe; f++) if (foeDeadByOrb[f]) deadCount++;
                    for (int f = 0; f < nFoe; f++)
                    {
                        if (!foeDeadByOrb[f] && initFoeCrabStr[f] > 0)
                        {
                            crabStrPerFoe[f] = deadCount * initFoeCrabStr[f];
                            anyCrabTriggered = true;
                        }
                    }
                }

                uint seqNewKillMask = 0;
                bool seqAllPureOrbDead = nFoe > 0 && !hasDeadStopCombat;
                bool seqAnyNewInAll = false;
                bool seqSingleCombKill = false;
                for (int f = 0; f < nFoe; f++)
                {
                    if (simTotD[f] > bestOrbDmgPerFoe[f]) bestOrbDmgPerFoe[f] = simTotD[f];
                    if (simHpD[f] > bestOrbHpDmgPerFoe[f]) bestOrbHpDmgPerFoe[f] = simHpD[f];
                    if (simTotD[f] > bestOrbEvokeDmgBestFoe) bestOrbEvokeDmgBestFoe = simTotD[f];
                    // Also compute combined sequence card direct damage + orb evoke damage for FOE.DMG_REACHABLE
                    // (strictly on unguarded foes so Slippery/HardenedShell/Intangible/Buffer caps are never overstated)
                    int seqCardDmg = 0;
                    bool canAddCardDmg = simSlip[f] == 0 && simBuf[f] == 0 && !simIntang[f] && simHs[f] == int.MaxValue;
                    int er = _calcFoes[f];
                    if (canAddCardDmg)
                    {
                        for (int step = 0; step < depth; step++)
                        {
                            ref CalcCard sc = ref _calcCards[orbCands[seq[step]]];
                            bool aims = sc.Tt is TargetType.AnyEnemy or TargetType.AllEnemies || (sc.Tt == TargetType.RandomEnemy && nHittable == 1);
                            if (!aims) continue;
                            int per = 0;
                            if (sc.DmgVar >= 0)
                            {
                                int nv = _w.CollectVarsOf(T.Cards, sc.Row, _calcVarIdx);
                                if (!CalcVar(nv, sc.DmgVar, er, out per, allowEnchant: sc.DmgAllowEnchant)) per = sc.DmgUntargeted;
                            }
                            else per = sc.DmgUntargeted;
                            if (per > 0) seqCardDmg += per * Math.Max(1, sc.Hits) * stepEffReplay[step];
                        }
                        int remEA = curE, remSA = curS;
                        int remCA = limits.MaxCards == int.MaxValue ? int.MaxValue : Math.Max(0, limits.MaxCards - cardsUsed);
                        int remSkA = limits.MaxSkills == int.MaxValue ? int.MaxValue : Math.Max(0, limits.MaxSkills - skillsUsed);
                        int remBA = limits.MaxBound == int.MaxValue ? int.MaxValue : Math.Max(0, limits.MaxBound - boundUsed);
                        int fbA = freeBothRem, feA = freeEngRem, fsA = freeSklRem, faA = freeAtkRem, fpA = freePwrRem, fethA = freeEthRem;
                        for (int ci2 = 0; ci2 < nCand && remCA > 0; ci2++)
                        {
                            bool inSeq = false;
                            for (int step = 0; step < depth; step++) if (orbCands[seq[step]] == ci2) { inSeq = true; break; }
                            if (inSeq) continue;
                            ref CalcCard ac = ref _calcCards[ci2];
                            if (ac.IsX || ac.IsStarX || ac.UsesArrow) continue;
                            if (ac.IsSkill && remSkA <= 0) continue;
                            if (ac.IsBound && remBA <= 0) continue;
                            bool aims = ac.Tt is TargetType.AnyEnemy or TargetType.AllEnemies || (ac.Tt == TargetType.RandomEnemy && nHittable == 1);
                            if (!aims) continue;
                            PeekWaivedCost(ac.FreeMask, ac.Cost, ac.Star, fbA, feA, fsA, faA, fpA, fethA, out int ec, out int es);
                            if (ec > remEA || es > remSA) continue;
                            int per = 0;
                            if (ac.DmgVar >= 0)
                            {
                                int nv = _w.CollectVarsOf(T.Cards, ac.Row, _calcVarIdx);
                                if (!CalcVar(nv, ac.DmgVar, er, out per, allowEnchant: ac.DmgAllowEnchant)) per = ac.DmgUntargeted;
                            }
                            else per = ac.DmgUntargeted;
                            if (per <= 0) continue;
                            int acCost = ac.Cost, acStar = ac.Star;
                            TryConsumeWaiver(ac.FreeMask, ref acCost, ref acStar, ref fbA, ref feA, ref fsA, ref faA, ref fpA, ref fethA);
                            seqCardDmg += per * Math.Max(1, ac.Hits) * ac.ReplayMult;
                            remEA -= acCost;
                            remSA -= acStar;
                            if (remCA < int.MaxValue) remCA--;
                            if (ac.IsSkill && remSkA < int.MaxValue) remSkA--;
                            if (ac.IsBound && remBA < int.MaxValue) remBA--;
                        }
                    }
                    int combTot = simTotD[f] + seqCardDmg;
                    int combHp = simHpD[f] + Math.Max(0, seqCardDmg - simBlk[f]);
                    if (combTot > bestOrbCombinedDmgPerFoe[f]) bestOrbCombinedDmgPerFoe[f] = combTot;
                    if (combHp > bestOrbCombinedHpDmgPerFoe[f]) bestOrbCombinedHpDmgPerFoe[f] = combHp;

                    bool eligibleFoe = curFoeHit[f] && curFoeHp[f] > 0 && initFoeShouldDie[f];
                    if (eligibleFoe && simHpD[f] >= curFoeHp[f])
                    {
                        orbEvokeKillsAny = true;
                    }

                    bool cleanFoe = eligibleFoe && !initFoeUnmodeledGuard[f] && !initFoeHasIllusion[f];
                    bool pureOrbKillsFoe = cleanFoe && simHpD[f] >= curFoeHp[f];
                    bool combOrbKillsFoe = cleanFoe && canAddCardDmg && simHpD[f] > 0 && combHp >= curFoeHp[f]
                        && Math.Max(0, seqCardDmg - curFoeBlk[f]) < curFoeHp[f];
                    bool isNewKill = !baseCsKillsFoe[f] || killedMidTurn[f];
                    bool requiredForWin = usePrimaryRule ? !initFoeIsSecondary[f] : true;
                    if ((pureOrbKillsFoe || combOrbKillsFoe) && isNewKill)
                    {
                        if (f < 32) seqNewKillMask |= 1u << f;
                        if (depth < minFoeKillDepth[f]) minFoeKillDepth[f] = depth;
                        if ((nFoe == 1 || (usePrimaryRule && nPrimaryFoes == 1 && !initFoeIsSecondary[f]))
                            && !initFoeStopsEnd[f])
                        {
                            seqSingleCombKill = true;
                        }
                    }
                    if (requiredForWin)
                    {
                        if (!pureOrbKillsFoe || initFoeStopsEnd[f])
                        {
                            seqAllPureOrbDead = false;
                        }
                        else if (isNewKill)
                        {
                            seqAnyNewInAll = true;
                        }
                    }
                }

                bool seqKillsAll = ((nFoe == 1 || (usePrimaryRule && nPrimaryFoes == 1)) && seqSingleCombKill)
                    || (nFoe > 1 && seqAllPureOrbDead && seqAnyNewInAll);
                if (seqKillsAll && depth < minAllKillDepth)
                {
                    minAllKillDepth = depth;
                }
                if (seqNewKillMask != 0 || seqKillsAll)
                {
                    seqRecDepth[si] = (byte)depth;
                    seqRecFirstCi[si] = (byte)orbCands[seq[0]];
                    seqRecKillMask[si] = seqNewKillMask;
                    seqRecKillsAll[si] = seqKillsAll;
                }
            }

            // Step C: Helper to evaluate exact CalcSimLoss (with Wither, Enrage, Tainted, BloodWall, dead foes & mid-turn/EOT Explosive!)
            void EvalOrbBlockState(
                int curExtraNonOrbBlk, int curExtraCards, int curTotPlays, int curSkPlays, int curTaintPlays,
                int curBwPlays, int curBwDmg, bool curUsedAtk,
                Span<int> wBuf, Span<int> dHitBuf, ReadOnlySpan<int> wLeft, ReadOnlySpan<int> vsSrc, ReadOnlySpan<int> fEnr,
                ReadOnlySpan<bool> fDead, ReadOnlySpan<int> midExp, ReadOnlySpan<int> eotExp, ReadOnlySpan<int> crabStr,
                ReadOnlySpan<int> fHpS, ReadOnlySpan<int> fBlkS, ReadOnlySpan<bool> fDieS, ReadOnlySpan<int> fExpS)
            {
                int totalNewWithers = 0;
                if (witherActive && !allFoesTrulyDeadMidTurn && curTotPlays > 0)
                {
                    for (int wi = 0; wi < wLeft.Length; wi++)
                    {
                        int cl = wLeft[wi];
                        if (curTotPlays >= cl)
                        {
                            totalNewWithers += 1 + (curTotPlays - cl) / 6;
                        }
                    }
                }
                int handAfter = Math.Max(0, handCount - cardsUsed - curExtraCards);
                int freeHandSlots = Math.Max(0, CardPile.MaxCardsInHand - handAfter);
                int withersInHand = Math.Min(totalNewWithers, freeHandSlots);
                int nPrefixHits = Math.Min(withersInHand, wBuf.Length);
                for (int wh = 0; wh < nPrefixHits; wh++) wBuf[wh] = witherHitDmg;
                for (int eh = 0; eh < eotExp.Length && nPrefixHits < wBuf.Length; eh++) wBuf[nPrefixHits++] = eotExp[eh];
                int handAtEnd = handAfter + withersInHand;

                int midTurnBlk = block + cardDirectBlk + frostEvkBlk + curExtraNonOrbBlk;
                int rawNewEnd = plating + newEotFrost
                    + (cloakClasp ? handAtEnd * cloakClaspBlk : 0)
                    + (rippleBasin && attacksPlayedTurn == 0 && !curUsedAtk ? _cRippleBasinBlock : 0);
                if (midTurnBlk == 0)
                {
                    rawNewEnd += (orichalcum ? _cOrichalcumBlock : 0) + (fakeOrichalcum ? _cFakeOrichalcumBlock : 0);
                }
                int effCsFrostNew = Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 && consumingShadowOrder >= 0 && consumingShadowOrder < shadowmeldOrder
                    ? ApplyShadowmeld(newCsFrost, shadowmeldAmt)
                    : newCsFrost;
                int newEndBlk = (Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 ? ApplyShadowmeld(rawNewEnd, shadowmeldAmt) : rawNewEnd) + effCsFrostNew;
                int totalAvailBlk = midTurnBlk + newEndBlk;

                scoped ReadOnlySpan<int> hitOverride = default;
                int extraAddDmg = 0;
                if (!allFoesTrulyDeadByEot && nHits > 0)
                {
                    bool needEnr = enrageActive && curSkPlays > 0;
                    bool needTnt = taintedActive && curTaintPlays > 0;
                    if (anyCrabTriggered || (needEnr && needTnt) || (needEnr && curSkPlays > MaxPrecompPlays) || (needTnt && curTaintPlays > MaxPrecompPlays))
                    {
                        int extraT = 0;
                        if (needTnt)
                        {
                            int artLeft = artifact;
                            for (int play = 0; play < curTaintPlays; play++)
                            {
                                for (int j = 0; j < vsSrc.Length; j++)
                                {
                                    if (artLeft > 0) artLeft--;
                                    else extraT += vsSrc[j];
                                }
                            }
                        }
                        for (int h = 0; h < nHits; h++)
                        {
                            int sf = _hitSourceFoe[h];
                            if (sf >= 0 && anyOrbFoeKilled && fDead[sf])
                            {
                                dHitBuf[h] = _hitDmg[h];
                                continue;
                            }
                            int ir = _hitIntentRow[h];
                            int enrAdd = needEnr && sf >= 0 && sf < fEnr.Length ? curSkPlays * fEnr[sf] : 0;
                            int crAdd = anyCrabTriggered && sf >= 0 && sf < crabStr.Length ? crabStr[sf] : 0;
                            int totAdd = extraT + enrAdd + crAdd;
                            if (totAdd > 0 && _hitPowered[h] && ir >= 0 && ir < _intentAttacks.Length && _intentAttacks[ir] is AttackIntent atk && atk.DamageCalc != null)
                            {
                                int ei = _calcFoes[sf] - allyCount;
                                decimal mod = _hooks.ModifyDamage(_run, _cs, player.Creature, enemies[ei], atk.DamageCalc() + totAdd, ValueProp.Move, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
                                int nd = Math.Max(0, (int)mod);
                                dHitBuf[h] = nd;
                                if (nd > _hitDmg[h]) extraAddDmg += nd - _hitDmg[h];
                            }
                            else
                            {
                                dHitBuf[h] = _hitDmg[h];
                            }
                        }
                        hitOverride = dHitBuf[..nHits];
                    }
                    else if (needEnr)
                    {
                        hitOverride = _enrageHitBuf.AsSpan(curSkPlays * stride, nHits);
                        if (anyOrbFoeKilled)
                        {
                            for (int h = 0; h < nHits; h++)
                            {
                                int sf = _hitSourceFoe[h];
                                if (sf >= 0 && fDead[sf]) continue;
                                if (hitOverride[h] > _hitDmg[h]) extraAddDmg += hitOverride[h] - _hitDmg[h];
                            }
                        }
                        else
                        {
                            extraAddDmg = _enrageExtraDmgBuf[curSkPlays];
                        }
                    }
                    else if (needTnt)
                    {
                        hitOverride = _taintedHitBuf.AsSpan(curTaintPlays * stride, nHits);
                        if (anyOrbFoeKilled)
                        {
                            for (int h = 0; h < nHits; h++)
                            {
                                int sf = _hitSourceFoe[h];
                                if (sf >= 0 && fDead[sf]) continue;
                                if (hitOverride[h] > _hitDmg[h]) extraAddDmg += hitOverride[h] - _hitDmg[h];
                            }
                        }
                        else
                        {
                            extraAddDmg = _taintedExtraDmgBuf[curTaintPlays];
                        }
                    }
                }

                int seqLoss = CalcSimLoss(
                    nHits, totalAvailBlk, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers,
                    thorns, reflect, nFoe, fHpS, fBlkS, fDieS, fExpS,
                    prefixUnpoweredHits: wBuf[..nPrefixHits],
                    hitDmgOverride: hitOverride,
                    flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom,
                    selfUnblockableCount: curBwPlays, selfUnblockableDmg: curBwDmg,
                    foeDeadOverride: anyOrbFoeKilled ? fDead : default,
                    midTurnUnpoweredHits: midExp,
                    eotBlockSplit: (midExp.Length > 0 || allFoesTrulyDeadMidTurn) ? newEndBlk : -1,
                    allFoesDeadAfterMidTurn: allFoesTrulyDeadMidTurn);
                if (seqLoss < bestLossMinLocal)
                {
                    bestLossMinLocal = seqLoss;
                }
                int extraWitherDmg = allFoesTrulyDeadMidTurn ? 0 : withersInHand * witherHitDmg;
                int effReachBlk = Math.Max(0, cardDirectBlk + curExtraNonOrbBlk + netOrbFrostBlk - extraWitherDmg - extraAddDmg);
                if (effReachBlk > bestBlkReachLocal)
                {
                    bestBlkReachLocal = effReachBlk;
                }
            }

            // Combine remaining energy/cards/waivers/replays with non-orb hand block cards (greedy, properly decrementing waivers!)
            int extraNonOrbBlk = 0;
            int extraCards = 0;
            int extraPlays = 0;
            int extraSkillPlays = 0;
            int extraTaintedPlays = 0;
            int bwPlays = 0;
            int bwDmg = 0;
            bool extraAtk = false;
            int remE2 = curE;
            int remS2 = curS;
            int remC2 = limits.MaxCards == int.MaxValue ? int.MaxValue : Math.Max(0, limits.MaxCards - cardsUsed);
            int remSk2 = limits.MaxSkills == int.MaxValue ? int.MaxValue : Math.Max(0, limits.MaxSkills - skillsUsed);
            int remB2 = limits.MaxBound == int.MaxValue ? int.MaxValue : Math.Max(0, limits.MaxBound - boundUsed);
            int fb2 = freeBothRem, fe2 = freeEngRem, fs2 = freeSklRem, fa2 = freeAtkRem, fp2 = freePwrRem, feth2 = freeEthRem;
            int rDup2 = repDup, rEcho2 = repEcho, rAxe2 = repAxe, rBurst2 = repBurst, rOneTwo2 = repOneTwo, rWahCho2 = repWahCho;
            int usedNonOrbMask = 0;

            if (evalEveryNonOrbPrefix)
            {
                EvalOrbBlockState(0, 0, totalPlays, skillPlays, taintedPlays, 0, 0, usedAtk,
                    witherHitsBuf, dynHitOverride, witherCardsLeft, vitalSparkSources, foeEnrage,
                    foeDeadByOrb, midTurnExpHits[..nMidExp], eotExpHits[..nEotExp], crabStrPerFoe,
                    foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive);
            }

            for (int iter = 0; iter < nNonOrbBlk && remC2 > 0; iter++)
            {
                int pick = -1;
                int bestScore = int.MinValue;
                for (int j = 0; j < nNonOrbBlk; j++)
                {
                    if ((usedNonOrbMask & (1 << j)) != 0) continue;
                    ref CalcCard nc = ref _calcCards[nonOrbBlkIdx[j]];
                    if (nc.IsSkill && remSk2 <= 0) continue;
                    if (nc.IsBound && remB2 <= 0) continue;
                    PeekWaivedCost(nc.FreeMask, nc.Cost, nc.Star, fb2, fe2, fs2, fa2, fp2, feth2, out int ec, out int es);
                    if (ec > remE2 || es > remS2) continue;
                    int peekRep = (rDup2 > 0 ? 1 : 0) + (rEcho2 > 0 ? 1 : 0) + (rAxe2 > 0 ? 1 : 0)
                        + (nc.IsSkill && rBurst2 > 0 ? 1 : 0) + (nc.IsAttack && rOneTwo2 > 0 ? 1 : 0) + (nc.IsWahOrCho && rWahCho2 > 0 ? 1 : 0);
                    int effBlk = nc.Block + nc.BlockSingle * peekRep;
                    int score = effBlk * 100 / Math.Max(1, ec + es + 1);
                    if (enrageActive && nc.IsSkill) score -= 500;
                    if (taintedActive && nc.IsTainted) score -= 500;
                    if (Options.CalcClassTruthMisc && nc.SelfHpLoss > 0 && nc.Model is BloodWall) score -= 200;
                    if (score > bestScore)
                    {
                        bestScore = score;
                        pick = j;
                    }
                }
                if (pick < 0) break;
                usedNonOrbMask |= 1 << pick;
                ref CalcCard pc = ref _calcCards[nonOrbBlkIdx[pick]];
                int pCost = pc.Cost;
                int pStar = pc.Star;
                TryConsumeWaiver(pc.FreeMask, ref pCost, ref pStar, ref fb2, ref fe2, ref fs2, ref fa2, ref fp2, ref feth2);
                remE2 -= pCost;
                remS2 -= pStar;
                if (remC2 < int.MaxValue) remC2--;
                if (pc.IsSkill && remSk2 < int.MaxValue) remSk2--;
                if (pc.IsBound && remB2 < int.MaxValue) remB2--;

                int extraNonOrbRep = 0;
                if (rDup2 > 0) { extraNonOrbRep++; rDup2--; }
                if (rEcho2 > 0) { extraNonOrbRep++; rEcho2--; }
                if (rAxe2 > 0) { extraNonOrbRep++; rAxe2--; }
                if (pc.IsSkill && rBurst2 > 0) { extraNonOrbRep++; rBurst2--; }
                if (pc.IsAttack && rOneTwo2 > 0) { extraNonOrbRep++; rOneTwo2--; }
                if (pc.IsWahOrCho && rWahCho2 > 0) { extraNonOrbRep++; rWahCho2--; }
                int pcPlays = pc.ReplayMult + extraNonOrbRep;

                extraNonOrbBlk += pc.Block + pc.BlockSingle * extraNonOrbRep;
                extraCards++;
                extraPlays += pcPlays;
                if (pc.IsSkill) extraSkillPlays += pcPlays;
                if (pc.IsTainted) extraTaintedPlays += pcPlays;
                if (Options.CalcClassTruthMisc && pc.SelfHpLoss > 0 && pc.Model is BloodWall)
                {
                    bwPlays += pcPlays;
                    bwDmg = pc.SelfHpLoss;
                }
                if (pc.IsAttack) extraAtk = true;

                if (evalEveryNonOrbPrefix)
                {
                    EvalOrbBlockState(extraNonOrbBlk, extraCards, totalPlays + extraPlays, skillPlays + extraSkillPlays, taintedPlays + extraTaintedPlays,
                        bwPlays, bwDmg, usedAtk || extraAtk,
                        witherHitsBuf, dynHitOverride, witherCardsLeft, vitalSparkSources, foeEnrage,
                        foeDeadByOrb, midTurnExpHits[..nMidExp], eotExpHits[..nEotExp], crabStrPerFoe,
                        foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive);
                }
            }

            if (!evalEveryNonOrbPrefix)
            {
                EvalOrbBlockState(extraNonOrbBlk, extraCards, totalPlays + extraPlays, skillPlays + extraSkillPlays, taintedPlays + extraTaintedPlays,
                    bwPlays, bwDmg, usedAtk || extraAtk,
                    witherHitsBuf, dynHitOverride, witherCardsLeft, vitalSparkSources, foeEnrage,
                    foeDeadByOrb, midTurnExpHits[..nMidExp], eotExpHits[..nEotExp], crabStrPerFoe,
                    foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive);
            }
        }
        bestOrbHpLossMin = bestLossMinLocal;
        bestOrbTotalBlockReachable = bestBlkReachLocal;

        // ---- Step D (Calc6r3): Stamp per-card Defect orb-control bits (HandFlag bits 4..7) on Zone.Hand rows ----
        // Strictly gated behind Calc6Truth (SolveCalc6Orbs only runs when Options.Calc6Truth is ON);
        // legacy tokenize *_bits(HAND_FLAGS, 4) ignores bits 4..7 -> 0.0 Step-0 shift on existing checkpoints!
        Span<bool> cardLethalFirst = stackalloc bool[nCand];
        Span<bool> cardOverflowsDark = stackalloc bool[nCand];
        Span<bool> cardProtectsDark = stackalloc bool[nCand];
        Span<bool> cardLoopUpgrade = stackalloc bool[nCand];
        Span<int> cardTotalCh = stackalloc int[nCand];
        cardLethalFirst.Clear();
        cardOverflowsDark.Clear();
        cardProtectsDark.Clear();
        cardLoopUpgrade.Clear();
        cardTotalCh.Clear();

        if (minAllKillDepth < int.MaxValue)
        {
            for (int si = 0; si < nSeqs; si++)
            {
                if (seqRecKillsAll[si] && seqRecDepth[si] == minAllKillDepth)
                {
                    int fci = seqRecFirstCi[si];
                    if (fci < nCand) cardLethalFirst[fci] = true;
                }
            }
        }
        else
        {
            int maxMaskFoes = Math.Min(nFoe, 32);
            for (int f = 0; f < maxMaskFoes; f++)
            {
                int md = minFoeKillDepth[f];
                if (md == int.MaxValue) continue;
                uint bit = 1u << f;
                for (int si = 0; si < nSeqs; si++)
                {
                    if ((seqRecKillMask[si] & bit) != 0 && seqRecDepth[si] == md)
                    {
                        int fci = seqRecFirstCi[si];
                        if (fci < nCand) cardLethalFirst[fci] = true;
                    }
                }
            }
        }

        bool anyOverflowsDark = false;
        bool hasSlot0Hook = loopAmt > 0 || goldCables;
        bool initSlot0NotDark = initLen == 0 || initQ[0].Kind != (byte)OrbKind6.Dark;
        for (int ci = 0; ci < nCand; ci++)
        {
            ref CalcCard cc = ref _calcCards[ci];
            CardModel? cm = cc.Model;
            if (cm == null) continue;
            if (cc.IsSkill && limits.MaxSkills <= 0) continue;
            if (cc.IsBound && limits.MaxBound <= 0) continue;
            if (cc.UsesArrow && arrows <= 0) continue;
            PeekWaivedCost(cc.FreeMask, cc.Cost, cc.Star,
                limits.FreeAnyBoth, limits.FreeAnyEng, limits.FreeSkl, limits.FreeAtk, limits.FreePwr, limits.FreeEth,
                out int ec, out int es);
            if ((!cc.IsX && ec > energy) || (!cc.IsStarX && es > stars)) continue;

            int extraRep = (replay.AnyDup > 0 ? 1 : 0) + (replay.AnyEcho > 0 ? 1 : 0) + (replay.AnyAxe > 0 ? 1 : 0)
                + (cc.IsSkill && replay.SkillBurst > 0 ? 1 : 0) + (cc.IsAttack && replay.AtkOneTwo > 0 ? 1 : 0)
                + (cc.IsWahOrCho && replay.WahChoKi > 0 ? 1 : 0);
            int effRep = cc.ReplayMult + extraRep;

            int chPerPlay = GetCardOrbChannelCount(cm, nHittable, energy, chemXBonus);
            int totalCh = chPerPlay * effRep;
            cardTotalCh[ci] = totalCh;

            bool ovDark = false;
            if (initCap > 0 && initLen > 0 && totalCh > 0)
            {
                int ovCnt = Math.Min(initLen, Math.Max(0, initLen + totalCh - initCap));
                for (int oi = 0; oi < ovCnt; oi++)
                {
                    if (initQ[oi].Kind == (byte)OrbKind6.Dark && initQ[oi].Evoke > 0)
                    {
                        ovDark = true;
                        break;
                    }
                }
            }
            if (ovDark && !cardLethalFirst[ci])
            {
                // If ci was outside top-7 orbCands, verify 1-step play does not kill a foe before tagging non-lethal overflow.
                bool inTopOrbCands = false;
                for (int oi = 0; oi < nOrbCands; oi++) if (orbCands[oi] == ci) { inTopOrbCands = true; break; }
                bool killsAlone = false;
                if (!inTopOrbCands)
                {
                    for (int i = 0; i < initLen; i++) q[i] = initQ[i];
                    int q1Len = initLen, q1Cap = initCap, q1Foc = focus, q1Cs = csAmt, q1FBlk = 0, q1PEng = 0;
                    int nD1 = 0, nG1 = 0, nL1 = 0;
                    int x1 = cc.IsX ? (energy + chemXBonus + (cm.IsUpgraded && (cm is MultiCast or Tempest) ? 1 : 0)) : 0;
                    SimOrbCardEffect(cm, effRep, x1, nHittable, zeroBaseSlots,
                        q, ref q1Len, ref q1Cap, ref q1Foc, infusedBonus, thunderAmt, ref q1Cs,
                        ref q1FBlk, ref q1PEng, darkHits, ref nD1, glassHits, ref nG1, lightHits, ref nL1);
                    for (int f = 0; f < nFoe; f++)
                    {
                        simHp[f] = curFoeHp[f]; simBlk[f] = curFoeBlk[f]; simTotD[f] = 0; simHpD[f] = 0;
                        simAlive[f] = curFoeHit[f] && curFoeHp[f] != 0;
                        simSlip[f] = initFoeSlip[f]; simBuf[f] = initFoeBuf[f]; simIntang[f] = initFoeIntang[f]; simHs[f] = initFoeHs[f];
                    }
                    for (int gi = 0; gi < nG1; gi++) for (int f = 0; f < nFoe; f++) if (simAlive[f]) ApplyOneOrbSimHit(f, glassHits[gi], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                    if (nHittable == 1 && soleHittableFoe >= 0) for (int li = 0; li < nL1; li++) ApplyOneOrbSimHit(soleHittableFoe, lightHits[li], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                    for (int di = 0; di < nD1; di++)
                    {
                        int wf = -1, whp = int.MaxValue;
                        for (int f = 0; f < nFoe; f++) { if (!simAlive[f] || simHp[f] < 0) continue; if (simHp[f] < whp) { whp = simHp[f]; wf = f; } }
                        if (wf < 0) break;
                        ApplyOneOrbSimHit(wf, darkHits[di], simHp, simBlk, simTotD, simHpD, simSlip, simBuf, simHs, simIntang, simAlive);
                    }
                    for (int f = 0; f < nFoe; f++)
                    {
                        if (curFoeHit[f] && curFoeHp[f] > 0 && initFoeShouldDie[f] && !initFoeUnmodeledGuard[f] && !initFoeHasIllusion[f] && simHpD[f] >= curFoeHp[f])
                        {
                            killsAlone = true;
                            cardLethalFirst[ci] = true;
                            break;
                        }
                    }
                }
                if (!killsAlone)
                {
                    cardOverflowsDark[ci] = true;
                    anyOverflowsDark = true;
                }
            }

            if (hasSlot0Hook && minAllKillDepth == int.MaxValue && initSlot0NotDark && !cardOverflowsDark[ci]
                && IsCoreDeterministicOrbCard(cm, initLen, initCap))
            {
                for (int i = 0; i < initLen; i++) q[i] = initQ[i];
                int q1Len = initLen, q1Cap = initCap, q1Foc = focus, q1Cs = csAmt, q1FBlk = 0, q1PEng = 0;
                int nD1 = 0, nG1 = 0, nL1 = 0;
                int x1 = cc.IsX ? (energy + chemXBonus + (cm.IsUpgraded && (cm is MultiCast or Tempest) ? 1 : 0)) : 0;
                SimOrbCardEffect(cm, effRep, x1, nHittable, zeroBaseSlots,
                    q, ref q1Len, ref q1Cap, ref q1Foc, infusedBonus, thunderAmt, ref q1Cs,
                    ref q1FBlk, ref q1PEng, darkHits, ref nD1, glassHits, ref nG1, lightHits, ref nL1);
                if (nD1 == 0 && q1Len > 0 && q[0].Kind == (byte)OrbKind6.Dark && q[0].Passive > 0
                    && (goldCables || (loopAmt > 0 && q1Cs < q1Len)))
                {
                    cardLoopUpgrade[ci] = true;
                }
            }
        }

        if (anyOverflowsDark && minAllKillDepth == int.MaxValue && initCap > 0 && initCap < 10)
        {
            for (int ci = 0; ci < nCand; ci++)
            {
                ref CalcCard cc = ref _calcCards[ci];
                CardModel? cm = cc.Model;
                if (cm is not (Modded or Capacitor)) continue;
                if (cc.IsSkill && limits.MaxSkills <= 0) continue;
                if (cc.IsBound && limits.MaxBound <= 0) continue;
                PeekWaivedCost(cc.FreeMask, cc.Cost, cc.Star,
                    limits.FreeAnyBoth, limits.FreeAnyEng, limits.FreeSkl, limits.FreeAtk, limits.FreePwr, limits.FreeEth,
                    out int ec, out int es);
                if (ec > energy || es > stars) continue;

                int extraRep = (replay.AnyDup > 0 ? 1 : 0) + (replay.AnyEcho > 0 ? 1 : 0) + (replay.AnyAxe > 0 ? 1 : 0)
                    + (cc.IsSkill && replay.SkillBurst > 0 ? 1 : 0);
                int addSlots = Math.Max(0, cm.DynamicVars.Repeat.IntValue) * (cc.ReplayMult + extraRep);
                int newCap = Math.Min(10, initCap + addSlots);
                if (newCap <= initCap) continue;

                for (int oj = 0; oj < nCand; oj++)
                {
                    if (oj == ci || !cardOverflowsDark[oj]) continue;
                    int oldOv = Math.Min(initLen, Math.Max(0, initLen + cardTotalCh[oj] - initCap));
                    int newOv = Math.Min(initLen, Math.Max(0, initLen + cardTotalCh[oj] - newCap));
                    int oldDarkLost = 0, newDarkLost = 0;
                    for (int oi = 0; oi < oldOv; oi++) if (initQ[oi].Kind == (byte)OrbKind6.Dark && initQ[oi].Evoke > 0) oldDarkLost++;
                    for (int oi = 0; oi < newOv; oi++) if (initQ[oi].Kind == (byte)OrbKind6.Dark && initQ[oi].Evoke > 0) newDarkLost++;
                    if (newDarkLost < oldDarkLost)
                    {
                        cardProtectsDark[ci] = true;
                        break;
                    }
                }
            }
        }

        for (int ci = 0; ci < nCand; ci++)
        {
            int extraFlags = 0;
            if (cardLethalFirst[ci]) extraFlags |= HandFlag.Calc6OrbLethalFirstStep;
            if (cardOverflowsDark[ci]) extraFlags |= HandFlag.Calc6OrbOverflowsDarkNonLethal;
            if (cardProtectsDark[ci]) extraFlags |= HandFlag.Calc6OrbProtectsDark;
            if (cardLoopUpgrade[ci]) extraFlags |= HandFlag.Calc6OrbLoopSlot0Upgrade;
            if (extraFlags != 0)
            {
                int row = _calcCards[ci].Row;
                _w.Set(T.Cards, row, CardC.HandFlags, _w.Get(T.Cards, row, CardC.HandFlags) | extraFlags);
            }
        }
    }

    private static void ApplyOneOrbSimHit(
        int f, int raw,
        Span<int> simHp, Span<int> simBlk, Span<int> simTotD, Span<int> simHpD,
        Span<int> simSlip, Span<int> simBuf, Span<int> simHs, Span<bool> simIntang, Span<bool> simAlive)
    {
        if (raw <= 0 || !simAlive[f]) return;
        int d = simIntang[f] && raw > 1 ? 1 : raw;
        int b = Math.Min(simBlk[f], d);
        simBlk[f] -= b;
        int rem = d - b;
        int hpLost = 0;
        if (rem > 0)
        {
            if (simBuf[f] > 0)
            {
                simBuf[f]--;
                rem = 0;
            }
            else
            {
                if (simSlip[f] > 0) { rem = 1; simSlip[f]--; }
                if (simHs[f] != int.MaxValue)
                {
                    rem = Math.Min(rem, simHs[f]);
                    simHs[f] -= rem;
                }
                hpLost = rem;
            }
        }
        simTotD[f] += b + hpLost;
        simHpD[f] += hpLost;
        if (simHp[f] >= 0)
        {
            simHp[f] = Math.Max(0, simHp[f] - hpLost);
            if (simHp[f] <= 0) simAlive[f] = false;
        }
    }

    // =====================================================================================================
    //  Solver #4a: Necrobinder In-Hand Immediate Summon Osty-Block Solver (Powered Hits Only!)
    // =====================================================================================================

    private static int GetCardImmediateSummonBase(CardModel card, bool ostyAlive, int ostyHp, int ostyMaxHp, out bool isDirgeX, out int spurHeal)
    {
        isDirgeX = false;
        spurHeal = 0;
        switch (card)
        {
            case Afterlife:
            case Bodyguard:
            case Cleanse:
            case LegionOfBone:
            case NecroMastery:
            case PullAggro:
            case Reanimate:
                return Math.Max(0, (int)card.DynamicVars.Summon.BaseValue);
            case Dirge:
                isDirgeX = true;
                return Math.Max(0, (int)card.DynamicVars.Summon.BaseValue);
            case Spur:
            {
                int sum = Math.Max(0, (int)card.DynamicVars.Summon.BaseValue);
                int heal = Math.Max(0, (int)card.DynamicVars.Heal.BaseValue);
                spurHeal = ostyAlive ? Math.Min(heal, Math.Max(0, ostyMaxHp - ostyHp)) : 0;
                return sum;
            }
            default:
                // Invoke applies SummonNextTurnPower, NOT immediate Osty HP this turn!
                return 0;
        }
    }

    private void SolveCalc6Summon(
        Player player, bool playerSide, int nCand, int nFoe,
        int energy, int stars, int arrows, in CalcLimits limits,
        int hp, int block, int baseEndBlock, int baseLossMin,
        int plating, int frostBlock, bool cloakClasp, int cloakClaspBlk, bool rippleBasin, int attacksPlayedTurn,
        bool orichalcum, bool fakeOrichalcum, int shadowmeldAmt, int csFrostEff,
        int handCount, int chemXBonus,
        int wuppyHp, int ostyHp, bool intangible, bool tungstenRod, int beatingRemCap, int buffers,
        int thorns, int reflect, int effFlameBarrier, int effPlayerDoom,
        bool witherActive, ReadOnlySpan<int> witherCardsLeft, int nextWitherDmg,
        bool taintedActive, ReadOnlySpan<int> vitalSparkSources, int artifact,
        bool enrageActive, ReadOnlySpan<int> foeEnrage,
        ReadOnlySpan<int> foeHpSpan, ReadOnlySpan<int> foeBlockSpan, ReadOnlySpan<bool> foeCanDie, ReadOnlySpan<int> foeExplosive,
        int nHits,
        out int maxSummonOstyHp, out int bestSummonHpLossMin, out bool hasSummonInHand, out int unpoweredIncomingDmg)
    {
        maxSummonOstyHp = 0;
        bestSummonHpLossMin = baseLossMin;
        hasSummonInHand = false;
        unpoweredIncomingDmg = 0;

        for (int h = 0; h < nHits; h++)
        {
            if (!_hitPowered[h] && _hitDmg[h] > 0)
            {
                unpoweredIncomingDmg += _hitDmg[h];
            }
        }

        if (!playerSide || limits.MaxCards <= 0 || nCand <= 0)
        {
            return;
        }

        bool ostyAlive = player.IsOstyAlive;
        int ostyMaxHp = ostyAlive && player.Osty != null ? player.Osty.MaxHp : 0;

        Span<int> itemCi = stackalloc int[10];
        Span<int> itemBlk = stackalloc int[10];
        Span<int> itemSum = stackalloc int[10];
        Span<int> itemDirgePer = stackalloc int[10];
        Span<bool> itemIsDirge = stackalloc bool[10];
        Span<int> itemScore = stackalloc int[10];
        int nItems = 0;

        for (int i = 0; i < nCand; i++)
        {
            ref CalcCard cc = ref _calcCards[i];
            if (cc.Model == null) continue;
            if (cc.IsSkill && limits.MaxSkills <= 0) continue;
            if (cc.IsBound && limits.MaxBound <= 0) continue;
            int sumBase = GetCardImmediateSummonBase(cc.Model, ostyAlive, ostyHp, ostyMaxHp, out bool isDirgeX, out int spurHeal);
            int sumGain = isDirgeX ? 0 : sumBase * cc.ReplayMult + spurHeal;
            if (sumBase > 0)
            {
                hasSummonInHand = true;
            }
            int blkGain = (cc.IsX || cc.IsStarX || cc.IsOstySacrifice) ? 0 : cc.Block;
            if (sumBase <= 0 && blkGain <= 0) continue;

            int estSum = isDirgeX ? (energy + chemXBonus) * sumBase * cc.ReplayMult : sumGain;
            int score = blkGain + estSum;
            if (nItems < itemCi.Length)
            {
                itemCi[nItems] = i;
                itemBlk[nItems] = blkGain;
                itemSum[nItems] = sumGain;
                itemDirgePer[nItems] = isDirgeX ? sumBase * cc.ReplayMult : 0;
                itemIsDirge[nItems] = isDirgeX;
                itemScore[nItems] = score;
                nItems++;
            }
            else
            {
                int worst = 0;
                for (int j = 1; j < nItems; j++)
                {
                    if (itemScore[j] < itemScore[worst]) worst = j;
                }
                if (score > itemScore[worst])
                {
                    itemCi[worst] = i;
                    itemBlk[worst] = blkGain;
                    itemSum[worst] = sumGain;
                    itemDirgePer[worst] = isDirgeX ? sumBase * cc.ReplayMult : 0;
                    itemIsDirge[worst] = isDirgeX;
                    itemScore[worst] = score;
                }
            }
        }

        if (!hasSummonInHand || nItems == 0)
        {
            return;
        }

        const int MaxPrecompSummonPlays = 24;
        if (enrageActive || taintedActive)
        {
            BuildCalc6AdditiveHitTables(player, nHits, enrageActive ? MaxPrecompSummonPlays : 0, taintedActive ? MaxPrecompSummonPlays : 0,
                enrageActive, foeEnrage, taintedActive, vitalSparkSources, artifact);
        }
        int stride = Math.Max(1, nHits);
        int allyCount = _cs!._allies.Count;
        List<Creature> enemies = _cs._enemies;
        int witherHitDmg = intangible ? Math.Min(nextWitherDmg, 1) : nextWitherDmg;
        Span<int> witherHitsBuf = stackalloc int[16];
        Span<int> combHitBuf = stackalloc int[enrageActive && taintedActive ? Math.Max(1, nHits) : 0];

        int full = 1 << nItems;
        for (int m = 1; m < full; m++)
        {
            int curE = 0, curS = 0, curA = 0, cUsed = 0, skUsed = 0, bUsed = 0, xCnt = 0;
            int totPlays = 0, skPlays = 0, taintPlays = 0, bwPlays = 0, bwDmg = 0;
            bool usedAtk = false;
            int sumBlk = 0;
            int sumOsty = 0;
            int dirgePer = 0;
            int freeBoth = limits.FreeAnyBoth;
            int freeEng = limits.FreeAnyEng;
            int freeSkl = limits.FreeSkl;
            int freeAtk = limits.FreeAtk;
            int freePwr = limits.FreePwr;
            int freeEth = limits.FreeEth;
            bool ok = true;

            for (int k = 0; k < nItems; k++)
            {
                if ((m & (1 << k)) == 0) continue;
                ref CalcCard cc = ref _calcCards[itemCi[k]];
                cUsed++;
                if (cc.IsSkill) skUsed++;
                if (cc.IsBound) bUsed++;
                if (cc.UsesArrow) curA++;
                if (cc.IsAttack) usedAtk = true;
                totPlays += cc.ReplayMult;
                if (cc.IsSkill) skPlays += cc.ReplayMult;
                if (cc.IsTainted) taintPlays += cc.ReplayMult;
                if (Options.CalcClassTruthMisc && cc.SelfHpLoss > 0 && cc.Model is BloodWall)
                {
                    bwPlays += cc.ReplayMult;
                    bwDmg = cc.SelfHpLoss;
                }
                if (itemIsDirge[k])
                {
                    xCnt++;
                    dirgePer = itemDirgePer[k];
                    curS += cc.Star;
                }
                else
                {
                    int cCost = cc.Cost;
                    int cStar = cc.Star;
                    if (cc.FreeMask != 0)
                    {
                        TryConsumeWaiver(cc.FreeMask, ref cCost, ref cStar,
                            ref freeBoth, ref freeEng, ref freeSkl, ref freeAtk, ref freePwr, ref freeEth);
                    }
                    curE += cCost;
                    curS += cStar;
                }
                sumBlk += itemBlk[k];
                sumOsty += itemSum[k];
                if (cUsed > limits.MaxCards || skUsed > limits.MaxSkills || bUsed > limits.MaxBound
                    || curA > arrows || xCnt > 1 || curE > energy || curS > stars)
                {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            if (xCnt == 1)
            {
                int remE = (energy - curE) + chemXBonus;
                sumOsty += Math.Max(0, remE) * dirgePer;
            }
            if (sumOsty > maxSummonOstyHp)
            {
                maxSummonOstyHp = sumOsty;
            }

            int totalNewWithers = 0;
            if (witherActive && totPlays > 0)
            {
                for (int wi = 0; wi < witherCardsLeft.Length; wi++)
                {
                    int cl = witherCardsLeft[wi];
                    if (totPlays >= cl)
                    {
                        totalNewWithers += 1 + (totPlays - cl) / 6;
                    }
                }
            }
            int handAfter = Math.Max(0, handCount - cUsed);
            int freeHandSlots = Math.Max(0, CardPile.MaxCardsInHand - handAfter);
            int withersInHand = Math.Min(totalNewWithers, freeHandSlots);
            int nWitherHits = Math.Min(withersInHand, witherHitsBuf.Length);
            for (int wh = 0; wh < nWitherHits; wh++) witherHitsBuf[wh] = witherHitDmg;
            int handAtEnd = handAfter + withersInHand;

            int rawEnd = plating + frostBlock
                + (cloakClasp ? handAtEnd * cloakClaspBlk : 0)
                + (rippleBasin && attacksPlayedTurn == 0 && !usedAtk ? _cRippleBasinBlock : 0);
            if (block + sumBlk == 0)
            {
                rawEnd += (orichalcum ? _cOrichalcumBlock : 0) + (fakeOrichalcum ? _cFakeOrichalcumBlock : 0);
            }
            int endBlk = (Options.CalcBlockAndLethalGuards && shadowmeldAmt > 0 ? ApplyShadowmeld(rawEnd, shadowmeldAmt) : rawEnd) + csFrostEff;

            scoped ReadOnlySpan<int> hitOverride = default;
            if (nHits > 0)
            {
                bool needEnr = enrageActive && skPlays > 0;
                bool needTnt = taintedActive && taintPlays > 0;
                if (needEnr && needTnt)
                {
                    int extraT = 0;
                    int artLeft = artifact;
                    for (int play = 0; play < taintPlays; play++)
                    {
                        for (int j = 0; j < vitalSparkSources.Length; j++)
                        {
                            if (artLeft > 0) artLeft--;
                            else extraT += vitalSparkSources[j];
                        }
                    }
                    for (int h = 0; h < nHits; h++)
                    {
                        int ir = _hitIntentRow[h];
                        int sf = _hitSourceFoe[h];
                        int totAdd = extraT + (sf >= 0 && sf < foeEnrage.Length ? skPlays * foeEnrage[sf] : 0);
                        if (totAdd > 0 && _hitPowered[h] && ir >= 0 && ir < _intentAttacks.Length && _intentAttacks[ir] is AttackIntent atk && atk.DamageCalc != null)
                        {
                            int ei = _calcFoes[sf] - allyCount;
                            decimal mod = _hooks.ModifyDamage(_run, _cs, player.Creature, enemies[ei], atk.DamageCalc() + totAdd, ValueProp.Move, null, null, ModifyDamageHookType.All, CardPreviewMode.None);
                            combHitBuf[h] = Math.Max(0, (int)mod);
                        }
                        else combHitBuf[h] = _hitDmg[h];
                    }
                    hitOverride = combHitBuf[..nHits];
                }
                else if (needEnr)
                {
                    int si = Math.Min(skPlays, MaxPrecompSummonPlays);
                    hitOverride = _enrageHitBuf.AsSpan(si * stride, nHits);
                }
                else if (needTnt)
                {
                    int ti = Math.Min(taintPlays, MaxPrecompSummonPlays);
                    hitOverride = _taintedHitBuf.AsSpan(ti * stride, nHits);
                }
            }

            // CalcSimLoss strictly uses ostyHp ONLY for powered hits (DieForYouPower); unpowered Wither/Explosive bypass Osty!
            int loss = CalcSimLoss(nHits, block + sumBlk + endBlk, hp, wuppyHp, ostyHp + sumOsty, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect, nFoe, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive,
                prefixUnpoweredHits: witherHitsBuf[..nWitherHits], hitDmgOverride: hitOverride,
                flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom,
                selfUnblockableCount: bwPlays, selfUnblockableDmg: bwDmg);
            if (loss < bestSummonHpLossMin)
            {
                bestSummonHpLossMin = loss;
            }
        }
    }

    // =====================================================================================================
    //  Solver #4b: Necrobinder In-Hand Doom (Post-Artifact Strip, incl. EndOfDays Immediate Kill)
    // =====================================================================================================

    private static int CountNonDoomDebuffStrips(CardModel card, bool isTargetable)
    {
        if (!isTargetable) return 0;
        if (card.TargetType is not (TargetType.AnyEnemy or TargetType.AllEnemies)) return 0;
        int strips = 0;
        if (card.DynamicVars.TryGetValue("WeakPower", out DynamicVar? wv) && wv.BaseValue > 0m) strips++;
        if (card.DynamicVars.TryGetValue("VulnerablePower", out DynamicVar? vv) && vv.BaseValue > 0m) strips++;
        if (card.DynamicVars.TryGetValue("PoisonPower", out DynamicVar? pv) && pv.BaseValue > 0m) strips++;
        if (card.DynamicVars.TryGetValue("FrailPower", out DynamicVar? fv) && fv.BaseValue > 0m) strips++;
        return strips;
    }

    private void SolveCalc6DoomForFoe(
        Player player, Creature enemy, int ehp, int eBlock, int existingDoom, bool foeHeals, bool hittable, bool playerSide,
        int nCand, int energy, int stars, int arrows, in CalcLimits limits,
        out int artifactAmt, out int playableDoomAfterArtifact, out int doomGapAfterHand,
        out bool doomLethalWithHand, out bool doomLethalBeforeAct, out bool artifactBlocksDoom)
    {
        ScanEnemyCalc6Powers(enemy, out EnemyCalc6Powers ep);
        artifactAmt = ep.ArtifactAmt;
        playableDoomAfterArtifact = 0;
        doomLethalWithHand = false;
        doomLethalBeforeAct = false;
        artifactBlocksDoom = false;

        if (!playerSide || !hittable || ehp < 0 || limits.MaxCards <= 0 || nCand <= 0)
        {
            doomGapAfterHand = ehp >= 0 && existingDoom > 0 ? Math.Max(0, ehp - existingDoom) : -1;
            return;
        }

        // Item kinds: 0=Stripper, 1=FixedDoom, 2=Deathbringer(Doom+Weak), 3=NoEscape, 4=EndOfDays, 5=BlightStrike, 6=Oblivion
        Span<int> dCi = stackalloc int[8];
        Span<byte> dKind = stackalloc byte[8];
        Span<int> dVal = stackalloc int[8];
        Span<int> dAux = stackalloc int[8]; // extra debuff strips (Deathbringer=1) or NoEscape extra or BlightStrike hpDmg
        Span<int> dScore = stackalloc int[8];
        int nD = 0;
        bool anyDoomCardInHand = false;

        for (int i = 0; i < nCand; i++)
        {
            ref CalcCard cc = ref _calcCards[i];
            CardModel? card = cc.Model;
            if (card == null) continue;
            if (cc.IsSkill && limits.MaxSkills <= 0) continue;
            if (cc.IsBound && limits.MaxBound <= 0) continue;
            if (cc.IsX || cc.IsStarX) continue;

            byte kind = 255;
            int val = 0;
            int aux = 0;
            switch (card)
            {
                case EndOfDays:
                    kind = 4;
                    val = Math.Max(0, (int)card.DynamicVars.Doom.BaseValue);
                    anyDoomCardInHand = true;
                    break;
                case Deathbringer:
                    kind = 2;
                    val = Math.Max(0, (int)card.DynamicVars.Doom.BaseValue);
                    aux = card.DynamicVars.Weak.BaseValue > 0m ? 1 : 0;
                    anyDoomCardInHand = true;
                    break;
                case NegativePulse:
                case Scourge:
                    kind = 1;
                    val = Math.Max(0, (int)card.DynamicVars.Doom.BaseValue);
                    anyDoomCardInHand = true;
                    break;
                case NoEscape:
                    kind = 3;
                    val = Math.Max(0, (int)card.DynamicVars.CalculationBase.BaseValue);
                    aux = Math.Max(0, (int)card.DynamicVars.CalculationExtra.BaseValue);
                    anyDoomCardInHand = true;
                    break;
                case BlightStrike:
                {
                    kind = 5;
                    decimal mod = _hooks.ModifyDamage(_run, _cs, enemy, player.Creature, card.DynamicVars.Damage.BaseValue, card.DynamicVars.Damage.Props, card, null, ModifyDamageHookType.All, CardPreviewMode.Normal);
                    int hit = Math.Max(0, (int)mod);
                    int blkHit = Math.Min(hit, eBlock);
                    int unblk = Math.Max(0, hit - blkHit);
                    if (unblk > 0)
                    {
                        if (ep.HasBuffer)
                        {
                            unblk = 0;
                        }
                        else
                        {
                            if (ep.SlipperyAmt > 0) unblk = 1;
                            if (ep.HardenedShell != null)
                            {
                                int hsRem = Math.Max(0, ep.HardenedShell.DisplayAmount);
                                unblk = Math.Min(unblk, hsRem);
                            }
                        }
                    }
                    val = blkHit + unblk; // DamageResult.TotalDamage = BlockedDamage + UnblockedDamage
                    aux = unblk;
                    anyDoomCardInHand = true;
                    break;
                }
                case Oblivion:
                    kind = 6;
                    val = Math.Max(0, (int)card.DynamicVars.Doom.BaseValue);
                    anyDoomCardInHand = true;
                    break;
                default:
                    if (artifactAmt > 0)
                    {
                        int strips = CountNonDoomDebuffStrips(card, true);
                        if (strips > 0)
                        {
                            kind = 0;
                            val = 0;
                            aux = strips;
                        }
                    }
                    break;
            }
            if (kind == 255) continue;
            int sc = kind == 4 ? val + 50 : (kind == 0 ? aux * 15 : val + aux * 5);
            if (nD < dCi.Length)
            {
                dCi[nD] = i; dKind[nD] = kind; dVal[nD] = val; dAux[nD] = aux; dScore[nD] = sc;
                nD++;
            }
            else
            {
                int worst = 0;
                for (int j = 1; j < nD; j++) if (dScore[j] < dScore[worst]) worst = j;
                if (sc > dScore[worst])
                {
                    dCi[worst] = i; dKind[worst] = kind; dVal[worst] = val; dAux[worst] = aux; dScore[worst] = sc;
                }
            }
        }

        if (!anyDoomCardInHand)
        {
            doomGapAfterHand = existingDoom > 0 ? Math.Max(0, ehp - existingDoom) : -1;
            return;
        }

        if (artifactAmt > 0)
        {
            artifactBlocksDoom = true;
        }

        bool canDie = Hook.ShouldDie(_run, _cs, enemy, out _);
        int bestAddedDoom = 0;
        int bestGap = Math.Max(0, ehp - existingDoom);

        int full = 1 << nD;
        Span<int> midIdx = stackalloc int[8];
        for (int m = 1; m < full; m++)
        {
            int curE = 0, curS = 0, curA = 0, cUsed = 0, skUsed = 0, bUsed = 0;
            int freeBoth = limits.FreeAnyBoth, freeEng = limits.FreeAnyEng, freeSkl = limits.FreeSkl, freeAtk = limits.FreeAtk, freePwr = limits.FreePwr, freeEth = limits.FreeEth;
            bool ok = true;
            for (int k = 0; k < nD; k++)
            {
                if ((m & (1 << k)) == 0) continue;
                ref CalcCard cc = ref _calcCards[dCi[k]];
                cUsed++;
                if (cc.IsSkill) skUsed++;
                if (cc.IsBound) bUsed++;
                if (cc.UsesArrow) curA++;
                int cCost = cc.Cost;
                int cStar = cc.Star;
                if (cc.FreeMask != 0)
                {
                    TryConsumeWaiver(cc.FreeMask, ref cCost, ref cStar,
                        ref freeBoth, ref freeEng, ref freeSkl, ref freeAtk, ref freePwr, ref freeEth);
                }
                curE += cCost;
                curS += cStar;
                if (cUsed > limits.MaxCards || skUsed > limits.MaxSkills || bUsed > limits.MaxBound
                    || curA > arrows || curE > energy || curS > stars)
                {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            // Simulate optimal application order within subset m:
            // 1) Pure Artifact strippers -> 2) Oblivion (if cards follow) -> 3) Fixed/BlightStrike/Deathbringer (smallest first if Artifact > 0) -> 4) NoEscape -> 5) EndOfDays
            int remArt = artifactAmt;
            int curDoom = existingDoom;
            int curHpDmg = 0;
            int activeOblivion = ep.OblivionAmt;
            bool hasEndOfDays = false;

            // Step 1: pure strippers
            for (int k = 0; k < nD; k++)
            {
                if ((m & (1 << k)) == 0 || dKind[k] != 0) continue;
                int reps = _calcCards[dCi[k]].ReplayMult;
                for (int r = 0; r < reps; r++)
                {
                    remArt = Math.Max(0, remArt - dAux[k]);
                    if (activeOblivion > 0)
                    {
                        if (remArt > 0) remArt--;
                        else curDoom += activeOblivion;
                    }
                }
            }
            // Step 2: Oblivion
            for (int k = 0; k < nD; k++)
            {
                if ((m & (1 << k)) == 0 || dKind[k] != 6) continue;
                int reps = _calcCards[dCi[k]].ReplayMult;
                for (int r = 0; r < reps; r++)
                {
                    if (remArt > 0) remArt--;
                    else activeOblivion += dVal[k];
                }
            }
            // Step 3: FixedDoom (1), Deathbringer (2), BlightStrike (5) — sort ascending by Doom value so Artifact eats smallest first!
            int nMid = 0;
            for (int k = 0; k < nD; k++)
            {
                if ((m & (1 << k)) != 0 && (dKind[k] == 1 || dKind[k] == 2 || dKind[k] == 5))
                {
                    midIdx[nMid++] = k;
                }
            }
            for (int a = 1; a < nMid; a++)
            {
                int key = midIdx[a];
                int j = a - 1;
                while (j >= 0 && dVal[midIdx[j]] > dVal[key])
                {
                    midIdx[j + 1] = midIdx[j];
                    j--;
                }
                midIdx[j + 1] = key;
            }
            for (int mi = 0; mi < nMid; mi++)
            {
                int k = midIdx[mi];
                int reps = _calcCards[dCi[k]].ReplayMult;
                for (int r = 0; r < reps; r++)
                {
                    if (dKind[k] == 5) curHpDmg += dAux[k];
                    if (remArt > 0) remArt--;
                    else curDoom += dVal[k];
                    if (dKind[k] == 2 && dAux[k] > 0 && remArt > 0) remArt--; // Deathbringer's Weak strips 1 extra Artifact!
                    if (activeOblivion > 0)
                    {
                        if (remArt > 0) remArt--;
                        else curDoom += activeOblivion;
                    }
                }
            }
            // Step 4: NoEscape (uses accumulated curDoom!)
            for (int k = 0; k < nD; k++)
            {
                if ((m & (1 << k)) == 0 || dKind[k] != 3) continue;
                CardModel neCard = _calcCards[dCi[k]].Model!;
                int thresh = Math.Max(1, neCard.DynamicVars["DoomThreshold"].IntValue);
                int reps = _calcCards[dCi[k]].ReplayMult;
                for (int r = 0; r < reps; r++)
                {
                    int neDoom = dVal[k] + dAux[k] * (curDoom / thresh);
                    if (remArt > 0) remArt--;
                    else curDoom += neDoom;
                    if (activeOblivion > 0)
                    {
                        if (remArt > 0) remArt--;
                        else curDoom += activeOblivion;
                    }
                }
            }
            // Step 5: EndOfDays (last, triggers immediate DoomKill!)
            for (int k = 0; k < nD; k++)
            {
                if ((m & (1 << k)) == 0 || dKind[k] != 4) continue;
                hasEndOfDays = true;
                int reps = _calcCards[dCi[k]].ReplayMult;
                for (int r = 0; r < reps; r++)
                {
                    if (remArt > 0) remArt--;
                    else curDoom += dVal[k];
                    if (activeOblivion > 0)
                    {
                        if (remArt > 0) remArt--;
                        else curDoom += activeOblivion;
                    }
                }
            }

            int addedDoom = Math.Max(0, curDoom - existingDoom);
            if (addedDoom > bestAddedDoom)
            {
                bestAddedDoom = addedDoom;
            }
            int effHpLeft = Math.Max(0, ehp - curHpDmg);
            int gap = Math.Max(0, effHpLeft - curDoom);
            if (gap < bestGap)
            {
                bestGap = gap;
            }
            if (canDie && curDoom > 0 && effHpLeft <= curDoom)
            {
                if (hasEndOfDays)
                {
                    doomLethalBeforeAct = true;
                    doomLethalWithHand = true;
                }
                else if (!foeHeals)
                {
                    doomLethalWithHand = true;
                }
            }
        }

        playableDoomAfterArtifact = bestAddedDoom;
        doomGapAfterHand = doomLethalWithHand ? 0 : bestGap;
    }

    // =====================================================================================================
    //  Solver #5: Crusher+Rocket Surrounded.Facing (+50% Backstab) Exact Flip & CrabRage
    // =====================================================================================================

    private void SolveCalc6Surrounded(
        Player player, bool playerSide, int nCand, int nFoe, int nHits,
        int energy, int stars, int arrows, in CalcLimits limits,
        int hp, int aNow, int aBest, int baseLossNow, int baseLossMin, int baseIncoming,
        int wuppyHp, int ostyHp, bool intangible, bool tungstenRod, int beatingRemCap, int buffers,
        int thorns, int reflect, int effFlameBarrier, int effPlayerDoom,
        ReadOnlySpan<int> foeHpSpan, ReadOnlySpan<int> foeBlockSpan, ReadOnlySpan<bool> foeCanDie, ReadOnlySpan<int> foeExplosive,
        ReadOnlySpan<int> incomingFrom,
        out int surroundedFacing, out int faceFlipIncomingDelta,
        out int hpLossNowIfFlipped, out int hpLossMinIfFlipped,
        out bool canFlipFacingWithHand,
        Span<bool> foeIsBackstabbing, Span<int> foeIncomingFlipped,
        Span<bool> foePartnerEnrages, Span<int> foePartnerEnrageStr)
    {
        foeIsBackstabbing.Clear();
        foePartnerEnrages.Clear();
        foePartnerEnrageStr.Clear();
        for (int f = 0; f < nFoe; f++)
        {
            foeIncomingFlipped[f] = incomingFrom[f];
        }
        surroundedFacing = SurroundedFacing6.None;
        faceFlipIncomingDelta = 0;
        hpLossNowIfFlipped = baseLossNow;
        hpLossMinIfFlipped = baseLossMin;
        canFlipFacingWithHand = false;

        if (_cs == null)
        {
            return;
        }
        int allyCount = _cs._allies.Count;
        List<Creature> enemies = _cs._enemies;

        // CrabRagePower: O(nFoe) scan — killing foe f triggers CrabRage on any OTHER living enemy j != f!
        Span<int> selfCrabStr = stackalloc int[nFoe];
        int totalCrabFoes = 0;
        for (int f = 0; f < nFoe; f++)
        {
            int ef = _calcFoes[f] - allyCount;
            if (ef < 0 || ef >= enemies.Count) continue;
            CrabRagePower? cr = FindPowerFast<CrabRagePower>(enemies[ef]);
            if (cr != null)
            {
                selfCrabStr[f] = Math.Max(0, cr.DynamicVars.Strength.IntValue);
                totalCrabFoes++;
            }
        }
        if (totalCrabFoes > 0)
        {
            for (int f = 0; f < nFoe; f++)
            {
                int maxPartnerStr = 0;
                for (int j = 0; j < nFoe; j++)
                {
                    if (j == f || selfCrabStr[j] <= 0) continue;
                    foePartnerEnrages[f] = true;
                    if (selfCrabStr[j] > maxPartnerStr) maxPartnerStr = selfCrabStr[j];
                }
                foePartnerEnrageStr[f] = maxPartnerStr;
            }
        }

        SurroundedPower? surr = FindPowerFast<SurroundedPower>(player.Creature);
        if (surr == null)
        {
            return;
        }
        bool facingRight = surr.Facing == SurroundedPower.Direction.Right;
        surroundedFacing = facingRight ? SurroundedFacing6.Right : SurroundedFacing6.Left;

        bool hasOppSideHittable = false;
        Span<int> foeSideSign = stackalloc int[nFoe]; // +1 = currently backstabbing (1.5 -> 1.0), -1 = currently faced (1.0 -> 1.5), 0 = neither
        for (int f = 0; f < nFoe; f++)
        {
            int ei = _calcFoes[f] - allyCount;
            if (ei < 0 || ei >= enemies.Count) continue;
            Creature en = enemies[ei];
            bool isLeft = FindPowerFast<BackAttackLeftPower>(en) != null;
            bool isRight = FindPowerFast<BackAttackRightPower>(en) != null;
            bool backstab = (facingRight && isLeft) || (!facingRight && isRight);
            bool faced = (facingRight && isRight) || (!facingRight && isLeft);
            foeIsBackstabbing[f] = backstab;
            if (backstab)
            {
                foeSideSign[f] = 1;
                if (_w.Get(T.Creatures, _calcFoes[f], CreatureC.Hittable) == 1)
                {
                    hasOppSideHittable = true;
                }
            }
            else if (faced)
            {
                foeSideSign[f] = -1;
            }
        }

        // Can player flip facing this turn via any playable single-target card?
        if (playerSide && hasOppSideHittable && limits.MaxCards > 0)
        {
            for (int i = 0; i < nCand; i++)
            {
                ref CalcCard cc = ref _calcCards[i];
                if (cc.Tt != TargetType.AnyEnemy) continue;
                if (cc.IsSkill && limits.MaxSkills <= 0) continue;
                if (cc.IsBound && limits.MaxBound <= 0) continue;
                if (cc.UsesArrow && arrows <= 0) continue;
                int cCost = cc.FreeMask != 0 ? 0 : cc.Cost;
                int cStar = (cc.FreeMask & FreeBitAnyBoth) != 0 ? 0 : cc.Star;
                if ((cc.IsX || cCost <= energy) && (cc.IsStarX || cStar <= stars))
                {
                    canFlipFacingWithHand = true;
                    break;
                }
            }
        }

        if (nHits <= 0)
        {
            return;
        }

        // Exact decimal 1.5m swap per powered enemy attack hit (zero mutation of SurroundedPower!)
        Span<int> flippedHits = stackalloc int[nHits];
        for (int f = 0; f < nFoe; f++) foeIncomingFlipped[f] = 0;
        int totalIncomingFlipped = 0;

        for (int h = 0; h < nHits; h++)
        {
            int orig = _hitDmg[h];
            int f = _hitSourceFoe[h];
            int iRow = _hitIntentRow[h];
            int flipped = orig;
            if (_hitPowered[h] && f >= 0 && f < nFoe && foeSideSign[f] != 0
                && iRow >= 0 && iRow < _intentAttacks.Length && _intentAttacks[iRow] is AttackIntent atk && atk.DamageCalc != null)
            {
                int ei = _calcFoes[f] - allyCount;
                if (ei >= 0 && ei < enemies.Count)
                {
                    Creature en = enemies[ei];
                    decimal baseD = atk.DamageCalc();
                    decimal preCap = _hooks.ModifyDamage(_run, _cs, player.Creature, en, baseD, ValueProp.Move, null, null,
                        ModifyDamageHookType.Additive | ModifyDamageHookType.Multiplicative, CardPreviewMode.None);
                    decimal swapped = foeSideSign[f] > 0 ? (preCap / 1.5m) : (preCap * 1.5m);
                    decimal postCap = _hooks.ModifyDamage(_run, _cs, player.Creature, en, swapped, ValueProp.Move, null, null,
                        ModifyDamageHookType.Cap, CardPreviewMode.None);
                    flipped = Math.Max(0, (int)postCap);
                }
            }
            flippedHits[h] = flipped;
            if (f >= 0 && f < nFoe && (_hitPowered[h] || orig > 0))
            {
                foeIncomingFlipped[f] += flipped;
                totalIncomingFlipped += flipped;
            }
        }

        faceFlipIncomingDelta = baseIncoming - totalIncomingFlipped;
        hpLossNowIfFlipped = CalcSimLoss(nHits, aNow, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect, nFoe, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive,
            hitDmgOverride: flippedHits, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom);
        hpLossMinIfFlipped = Math.Min(hpLossNowIfFlipped, CalcSimLoss(nHits, aBest, hp, wuppyHp, ostyHp, intangible, tungstenRod, beatingRemCap, buffers, thorns, reflect, nFoe, foeHpSpan, foeBlockSpan, foeCanDie, foeExplosive,
            hitDmgOverride: flippedHits, flameBarrier: effFlameBarrier, playerDoom: effPlayerDoom));
    }

    // =====================================================================================================
    //  Solver #1 & #6: Death-Guard Split + Plow/Shriek Stun Threshold + Calc6 Per-Foe Snapshot
    // =====================================================================================================

    private int CalcMaxSingleCardDamageOnFoe(
        Player player, Creature enemy, int nCand, int nHittable, int energy, int stars, int arrows, in CalcLimits limits,
        int chemXBonus, int e, int mementoMoriTargetRow)
    {
        if (limits.MaxCards <= 0) return 0;
        int best = 0;
        for (int i = 0; i < nCand; i++)
        {
            ref CalcCard cc = ref _calcCards[i];
            if (cc.Model == null) continue;
            if (cc.IsSkill && limits.MaxSkills <= 0) continue;
            if (cc.IsBound && limits.MaxBound <= 0) continue;
            if (cc.UsesArrow && arrows <= 0) continue;
            int cCost = cc.FreeMask != 0 ? 0 : cc.Cost;
            int cStar = (cc.FreeMask & FreeBitAnyBoth) != 0 ? 0 : cc.Star;
            if ((!cc.IsX && cCost > energy) || (!cc.IsStarX && cStar > stars)) continue;
            bool aims = Options.CalcClassTruthMisc && cc.Model is MementoMori
                ? (mementoMoriTargetRow >= 0 ? e == mementoMoriTargetRow : nHittable == 1)
                : (cc.Tt is TargetType.AnyEnemy or TargetType.AllEnemies || (cc.Tt == TargetType.RandomEnemy && nHittable == 1));
            if (!aims) continue;
            int per = 0;
            if (cc.DmgVar >= 0)
            {
                int nv = _w.CollectVarsOf(T.Cards, cc.Row, _calcVarIdx);
                if (!CalcVar(nv, cc.DmgVar, e, out per, allowEnchant: cc.DmgAllowEnchant))
                {
                    per = cc.DmgUntargeted;
                }
            }
            else
            {
                per = cc.DmgUntargeted;
            }
            if (per <= 0) continue;
            int hits;
            if ((cc.IsX || cc.IsStarX) && !cc.HasHits)
            {
                int xVal = (cc.IsX ? energy : stars) + chemXBonus;
                if (cc.IsHeavenlyDrill && xVal >= cc.HeavenlyDrillThresh) xVal *= 2;
                hits = Math.Max(0, xVal) * cc.ReplayMult;
            }
            else
            {
                hits = Math.Max(1, cc.Hits) * cc.ReplayMult;
            }
            int tot = per * hits;
            if (tot > best) best = tot;
        }
        return best;
    }

    private void ComputeCalc6FoeMetrics(
        Player player, Creature enemy, int e, int f, bool hittable, bool playerSide, bool skipEnemyTurn,
        int ehp, int eBlock, int dmgReachable, int slipHpDmg, int foeSlipperyAmt, int hardenedShellRem,
        int rawPoison, int postSlipPoison, int existingDoom, bool foeHeals,
        bool foeReattachFlag, int reattachAliveCount, bool foeHasSteamEruption,
        int nEotAoeHits, int nEotSingleHits, int nHittable, bool hasCsDark,
        int nCand, int energy, int stars, int arrows, in CalcLimits limits, int chemXBonus, int mementoMoriTargetRow,
        int orbEvokeDmgToFoe, int orbEvokeHpDmgToFoe,
        int playableDoomAfterArtifact, int doomGapAfterHand, int artifactAmt,
        bool doomLethalWithHand, bool doomLethalBeforeAct, bool artifactBlocksDoom,
        int incomingNow, int incomingFlipped, bool isBackstabbing,
        bool partnerEnrages, int partnerEnrageStr,
        out bool unlockTrueKill, out bool unlockTrueKillBeforeAct,
        out Calc6FoeData foeOut)
    {
        unlockTrueKill = false;
        unlockTrueKillBeforeAct = false;

        ScanEnemyCalc6Powers(enemy, out EnemyCalc6Powers ep);
        bool isInvulnerable = ehp < 0 || enemy.HpDisplay == HpDisplay.InfiniteWithoutNumbers;
        bool hasAdaptable = ep.HasAdaptable;
        bool hasReattachPhase = foeReattachFlag && reattachAliveCount >= 2;
        bool hasIllusion = ep.HasIllusion;
        bool hasSteam = foeHasSteamEruption && !isInvulnerable;
        bool wouldReviveOrPhase = hasAdaptable || hasReattachPhase || hasSteam || hasIllusion;
        bool knockoutCancelsAttack = !isInvulnerable && (hasAdaptable || foeReattachFlag || hasSteam || !hasIllusion);

        HardenedShellPower? hsPw = ep.HardenedShell;
        bool hsCapped = hsPw != null && hardenedShellRem <= 0;
        bool hasIntangible = ep.HasIntangible;
        SkittishPower? skPw = ep.Skittish;
        bool skittishActive = skPw != null && !skPw.HasGainedBlockThisTurn;
        bool hasUnmodeledDmgGuard = ep.HasBuffer || ep.HasHardToKill || ep.HasCurlUp;

        bool hasPainfulStabs = ep.HasPainfulStabs;
        bool hasNemesis = ep.HasNemesis;
        bool nemesisNextIntang = hasNemesis && !hasIntangible;

        // Effective HP damage reachable on player turn respecting ALL modeled damage guards:
        int effHpDmg = 0;
        int effPoison = skipEnemyTurn ? 0 : (foeSlipperyAmt > 0 ? postSlipPoison : rawPoison);
        if (hasIntangible && effPoison > 1) effPoison = 1;
        if (hsPw != null && effPoison > hsPw.Amount) effPoison = Math.Max(0, hsPw.Amount);

        int dmgToKnockoutGap = -1;
        bool canKnockoutPhase = false;

        if (!isInvulnerable)
        {
            int rawHpDmg = foeSlipperyAmt > 0 ? slipHpDmg : Math.Max(0, dmgReachable - eBlock);
            if (orbEvokeHpDmgToFoe > rawHpDmg)
            {
                rawHpDmg = orbEvokeHpDmgToFoe;
            }
            if (hasIntangible)
            {
                // Card hits are already capped at 1 via HookCache.ModifyDamageCap; cap EOT hits at 1 each too.
                int eotHitCount = playerSide ? nEotAoeHits + (nHittable == 1 ? nEotSingleHits : 0) + (hasCsDark ? 1 : 0) : 0;
                int cardPlusEotMax = Math.Max(0, dmgReachable - eBlock);
                if (orbEvokeHpDmgToFoe > cardPlusEotMax) cardPlusEotMax = orbEvokeHpDmgToFoe;
                rawHpDmg = Math.Max(rawHpDmg, Math.Min(cardPlusEotMax, rawHpDmg + eotHitCount));
            }
            if (hsPw != null)
            {
                rawHpDmg = Math.Min(rawHpDmg, Math.Max(0, hardenedShellRem));
            }

            if (skittishActive)
            {
                int skBlk = Math.Max(0, skPw!.Amount);
                int maxSingle = CalcMaxSingleCardDamageOnFoe(player, enemy, nCand, nHittable, energy, stars, arrows, in limits, chemXBonus, e, mementoMoriTargetRow);
                int singleHpDmg = Math.Max(0, maxSingle - eBlock);
                int multiHpDmg = Math.Max(0, dmgReachable - (eBlock + skBlk));
                effHpDmg = Math.Max(singleHpDmg, multiHpDmg);
                if (orbEvokeHpDmgToFoe > effHpDmg) effHpDmg = orbEvokeHpDmgToFoe; // Orbs don't trigger Skittish!
                if (hsPw != null) effHpDmg = Math.Min(effHpDmg, Math.Max(0, hardenedShellRem));
            }
            else
            {
                effHpDmg = rawHpDmg;
            }

            int hpAfterPlayerAndPoison = ehp - effHpDmg - (playerSide ? effPoison : 0);
            bool dmgOrPoisonKnocksOut = !hasUnmodeledDmgGuard && hpAfterPlayerAndPoison <= 0;
            bool doomKnocksOut = doomLethalBeforeAct || (doomLethalWithHand && !foeHeals);
            canKnockoutPhase = dmgOrPoisonKnocksOut || doomKnocksOut;

            if (canKnockoutPhase)
            {
                dmgToKnockoutGap = 0;
            }
            else if (hsCapped && ehp > effPoison)
            {
                dmgToKnockoutGap = -1;
            }
            else
            {
                int baseNeed = ehp + eBlock + (skittishActive ? Math.Max(0, skPw!.Amount) : 0) - (playerSide ? effPoison : 0);
                int reachTot = Math.Max(dmgReachable, orbEvokeDmgToFoe);
                dmgToKnockoutGap = Math.Max(1, baseNeed - reachTot);
            }

            // Unlock true FOE.KILL when NOT a reviving/phasing enemy and NO unmodeled damage guard blocks it!
            if (!wouldReviveOrPhase && !hasUnmodeledDmgGuard && canKnockoutPhase && Hook.ShouldDie(_run, _cs, enemy, out _))
            {
                unlockTrueKill = true;
                unlockTrueKillBeforeAct = dmgOrPoisonKnocksOut || doomLethalBeforeAct;
            }
        }

        // Solver #6: PlowPower (CeremonialBeast) & ShriekPower (TerrorEel) Stun-Threshold Calc
        PlowPower? plow = ep.Plow;
        ShriekPower? shriek = ep.Shriek;
        bool hasStunThresh = (plow != null || shriek != null) && !isInvulnerable;
        int stunThreshHp = plow != null ? Math.Max(0, plow.Amount) : (shriek != null ? Math.Max(0, shriek.Amount) : 0);
        int hpDmgToStun = 0;
        int stunDeficit = 0;
        bool canTriggerStun = false;
        bool stunRemovesStr = plow != null;
        if (hasStunThresh)
        {
            hpDmgToStun = ehp > stunThreshHp ? (ehp - stunThreshHp) : 1;
            int totalHpForStun = effHpDmg + (playerSide ? effPoison : 0);
            if (!hasUnmodeledDmgGuard && hittable && totalHpForStun >= hpDmgToStun)
            {
                canTriggerStun = true;
                stunDeficit = 0;
            }
            else
            {
                stunDeficit = Math.Max(1, hpDmgToStun - totalHpForStun);
            }
        }

        int flags = 0;
        if (canKnockoutPhase) flags |= FoeCalc6Flag.CanKnockoutPhase;
        if (wouldReviveOrPhase) flags |= FoeCalc6Flag.WouldReviveOrPhase;
        if (knockoutCancelsAttack) flags |= FoeCalc6Flag.KnockoutCancelsAttack;
        if (isInvulnerable) flags |= FoeCalc6Flag.IsInvulnerable;
        if (hsCapped) flags |= FoeCalc6Flag.HardenedShellCapped;
        if (hasPainfulStabs) flags |= FoeCalc6Flag.HasPainfulStabs;
        if (hasNemesis) flags |= FoeCalc6Flag.HasNemesis;
        if (nemesisNextIntang) flags |= FoeCalc6Flag.NemesisNextTurnIntangible;
        if (hasStunThresh) flags |= FoeCalc6Flag.HasStunThreshold;
        if (canTriggerStun) flags |= FoeCalc6Flag.CanTriggerStunThisTurn;
        if (stunRemovesStr) flags |= FoeCalc6Flag.StunRemovesStrength;
        if (doomLethalWithHand) flags |= FoeCalc6Flag.DoomLethalWithHand;
        if (doomLethalBeforeAct) flags |= FoeCalc6Flag.DoomLethalBeforeActWithHand;
        if (artifactBlocksDoom) flags |= FoeCalc6Flag.ArtifactBlocksDoom;
        if (isBackstabbing) flags |= FoeCalc6Flag.IsBackstabbing;
        if (partnerEnrages) flags |= FoeCalc6Flag.PartnerDeathEnrages;

        foeOut = new Calc6FoeData
        {
            OwnerRow = e,
            PhaseKnockoutDmg = Math.Max(0, effHpDmg),
            DmgToKnockoutGap = dmgToKnockoutGap,
            StunThresholdHp = stunThreshHp,
            HpDmgToStun = hpDmgToStun,
            StunDmgDeficit = stunDeficit,
            PlayableDoomAfterArtifact = Math.Max(0, playableDoomAfterArtifact),
            DoomGapAfterHand = doomGapAfterHand,
            ArtifactAmt = Math.Max(0, artifactAmt),
            OrbEvokeDmgToFoe = Math.Max(0, orbEvokeDmgToFoe),
            BackstabIncomingNow = Math.Max(0, incomingNow),
            BackstabIncomingFlipped = Math.Max(0, incomingFlipped),
            PartnerEnrageStr = Math.Max(0, partnerEnrageStr),
            Flags = flags,
        };
    }

    // =====================================================================================================
    //  Calc6 Trailer Tables Orchestrator: Table 30 (FOE_CALC6) & Table 31 (TURN_CALC6)
    // =====================================================================================================

    private void EncodeCalc6Tables()
    {
        if (!_inCombat || _cs == null)
        {
            return;
        }
        if (_calc6HasCalcData)
        {
            for (int i = 0; i < _calc6FoeCount; i++)
            {
                ref readonly Calc6FoeData d = ref _calc6Foes[i];
                Span<int> row = _w.AddFoeCalc6Row();
                row[FoeCalc6C.OwnerRow] = d.OwnerRow;
                row[FoeCalc6C.PhaseKnockoutDmg] = d.PhaseKnockoutDmg;
                row[FoeCalc6C.DmgToKnockoutGap] = d.DmgToKnockoutGap;
                row[FoeCalc6C.StunThresholdHp] = d.StunThresholdHp;
                row[FoeCalc6C.HpDmgToStun] = d.HpDmgToStun;
                row[FoeCalc6C.StunDmgDeficit] = d.StunDmgDeficit;
                row[FoeCalc6C.PlayableDoomAfterArtifact] = d.PlayableDoomAfterArtifact;
                row[FoeCalc6C.DoomGapAfterHand] = d.DoomGapAfterHand;
                row[FoeCalc6C.ArtifactAmt] = d.ArtifactAmt;
                row[FoeCalc6C.OrbEvokeDmgToFoe] = d.OrbEvokeDmgToFoe;
                row[FoeCalc6C.BackstabIncomingNow] = d.BackstabIncomingNow;
                row[FoeCalc6C.BackstabIncomingFlipped] = d.BackstabIncomingFlipped;
                row[FoeCalc6C.PartnerEnrageStr] = d.PartnerEnrageStr;
                row[FoeCalc6C.Flags] = d.Flags;
            }
            for (int i = 0; i < _calc6TurnCount; i++)
            {
                ref readonly Calc6TurnData t = ref _calc6Turns[i];
                Span<int> row = _w.AddTurnCalc6Row();
                row[TurnCalc6C.OwnerRow] = t.OwnerRow;
                row[TurnCalc6C.BoundInHand] = t.BoundInHand;
                row[TurnCalc6C.BoundPlayable] = t.BoundPlayable;
                row[TurnCalc6C.BoundRemaining] = t.BoundRemaining;
                row[TurnCalc6C.BestBoundBlock] = t.BestBoundBlock;
                row[TurnCalc6C.BestBoundDmg] = t.BestBoundDmg;
                row[TurnCalc6C.OrbFrontKind] = t.OrbFrontKind;
                row[TurnCalc6C.OrbFrontEvokeVal] = t.OrbFrontEvokeVal;
                row[TurnCalc6C.OrbNetFrostBlockReachable] = t.OrbNetFrostBlockReachable;
                row[TurnCalc6C.OrbNetPlasmaEnergyReachable] = t.OrbNetPlasmaEnergyReachable;
                row[TurnCalc6C.OrbEvokeDmgBestFoe] = t.OrbEvokeDmgBestFoe;
                row[TurnCalc6C.OrbHpLossMin] = t.OrbHpLossMin;
                row[TurnCalc6C.SummonOstyHpReachable] = t.SummonOstyHpReachable;
                row[TurnCalc6C.SummonHpLossMin] = t.SummonHpLossMin;
                row[TurnCalc6C.UnpoweredIncomingDmg] = t.UnpoweredIncomingDmg;
                row[TurnCalc6C.SurroundedFacing] = t.SurroundedFacing;
                row[TurnCalc6C.FaceFlipIncomingDelta] = t.FaceFlipIncomingDelta;
                row[TurnCalc6C.HpLossNowIfFaceFlipped] = t.HpLossNowIfFaceFlipped;
                row[TurnCalc6C.HpLossMinIfFaceFlipped] = t.HpLossMinIfFaceFlipped;
                row[TurnCalc6C.Flags] = t.Flags;
            }
            return;
        }

        // Fallback when Calc6Truth is ON without ResetFlag.Calc: emit static public-state flags cleanly.
        EncodeCalc6StaticFallback();
    }

    private void EncodeCalc6StaticFallback()
    {
        if (_cs == null) return;
        int allyCount = _cs._allies.Count;
        List<Creature> enemies = _cs._enemies;
        int nCr = _w.Count(T.Creatures);
        int seat = _d != null && _d.ActingSeat >= 0 && _d.ActingSeat < _nSeats ? _d.ActingSeat : 0;
        Player player = _run.Players[seat];
        PlayerCombatState? pcs = player.PlayerCombatState;
        SurroundedPower? surr = FindPowerFast<SurroundedPower>(player.Creature);
        bool facingRight = surr != null && surr.Facing == SurroundedPower.Direction.Right;

        int reattachAlive = 0;
        for (int i = 0; i < enemies.Count; i++)
        {
            if (enemies[i].IsAlive && FindPowerFast<ReattachPower>(enemies[i]) != null) reattachAlive++;
        }

        for (int cr = 0; cr < nCr; cr++)
        {
            if (_w.Get(T.Creatures, cr, CreatureC.Kind) != CreatureKind.Enemy
                || _w.Get(T.Creatures, cr, CreatureC.Alive) != 1)
            {
                continue;
            }
            int ei = cr - allyCount;
            if (ei < 0 || ei >= enemies.Count) continue;
            Creature en = enemies[ei];
            ScanEnemyCalc6Powers(en, out EnemyCalc6Powers ep);
            int ehp = _w.Get(T.Creatures, cr, CreatureC.Hp);
            bool invuln = ehp < 0 || en.HpDisplay == HpDisplay.InfiniteWithoutNumbers;
            bool wouldPhase = ep.HasAdaptable || (ep.HasReattach && reattachAlive >= 2) || (ep.HasSteamEruption && !invuln) || ep.HasIllusion;
            bool hasPain = ep.HasPainfulStabs;
            bool hasNem = ep.HasNemesis;
            bool nemNext = hasNem && !ep.HasIntangible;
            bool hsCap = ep.HardenedShell != null && ep.HardenedShell.DisplayAmount <= 0;
            PlowPower? plow = ep.Plow;
            ShriekPower? shriek = ep.Shriek;
            int sThresh = plow != null ? Math.Max(0, plow.Amount) : (shriek != null ? Math.Max(0, shriek.Amount) : 0);
            bool backstab = surr != null && ((facingRight && ep.HasBackLeft) || (!facingRight && ep.HasBackRight));
            int partnerStr = 0;
            bool partnerEnr = false;
            for (int j = 0; j < enemies.Count; j++)
            {
                if (j == ei || !enemies[j].IsAlive) continue;
                CrabRagePower? crp = FindPowerFast<CrabRagePower>(enemies[j]);
                if (crp != null) { partnerEnr = true; partnerStr = Math.Max(partnerStr, crp.DynamicVars.Strength.IntValue); }
            }
            int flags = 0;
            if (wouldPhase) flags |= FoeCalc6Flag.WouldReviveOrPhase;
            if (!invuln && (ep.HasAdaptable || ep.HasReattach || ep.HasSteamEruption)) flags |= FoeCalc6Flag.KnockoutCancelsAttack;
            if (invuln) flags |= FoeCalc6Flag.IsInvulnerable;
            if (hsCap) flags |= FoeCalc6Flag.HardenedShellCapped;
            if (hasPain) flags |= FoeCalc6Flag.HasPainfulStabs;
            if (hasNem) flags |= FoeCalc6Flag.HasNemesis;
            if (nemNext) flags |= FoeCalc6Flag.NemesisNextTurnIntangible;
            if ((plow != null || shriek != null) && !invuln) flags |= FoeCalc6Flag.HasStunThreshold;
            if (plow != null) flags |= FoeCalc6Flag.StunRemovesStrength;
            if (backstab) flags |= FoeCalc6Flag.IsBackstabbing;
            if (partnerEnr) flags |= FoeCalc6Flag.PartnerDeathEnrages;

            Span<int> row = _w.AddFoeCalc6Row();
            row[FoeCalc6C.OwnerRow] = cr;
            row[FoeCalc6C.DmgToKnockoutGap] = invuln ? -1 : 0;
            row[FoeCalc6C.StunThresholdHp] = sThresh;
            row[FoeCalc6C.HpDmgToStun] = (plow != null || shriek != null) && !invuln ? (ehp > sThresh ? ehp - sThresh : 1) : 0;
            row[FoeCalc6C.DoomGapAfterHand] = -1;
            row[FoeCalc6C.ArtifactAmt] = Math.Max(0, ep.ArtifactAmt);
            row[FoeCalc6C.PartnerEnrageStr] = partnerStr;
            row[FoeCalc6C.Flags] = flags;
        }

        int pRow = _w.Get(T.Seats, seat, SeatC.CreatureRow);
        if (pRow >= 0 && pcs != null)
        {
            bool hasChains = FindPowerFast<ChainsOfBindingPower>(player.Creature) != null;
            int bInHand = 0, bPlay = 0;
            IReadOnlyList<CardModel> hand = pcs.Hand.Cards;
            for (int i = 0; i < hand.Count; i++)
            {
                if (hand[i].Affliction is Bound)
                {
                    bInHand++;
                    if (hand[i].CanPlay()) bPlay++;
                }
            }
            int bRem = hasChains ? (HasPlayedBoundCardThisTurn(player) ? 0 : 1) : 0;
            OrbQueue oq = pcs.OrbQueue;
            int tFlags = 0;
            if (hasChains) tFlags |= TurnCalc6Flag.HasChainsOfBinding;
            if (hasChains && bRem > 0) tFlags |= TurnCalc6Flag.BoundSlotOpen;
            if (hasChains && bRem == 0 && bInHand > 0) tFlags |= TurnCalc6Flag.BoundLockedOut;
            if (hasChains && bRem > 0 && bPlay >= 2) tFlags |= TurnCalc6Flag.BoundMultiplePlayable;
            if (oq.Capacity > 0 && oq.Orbs.Count >= oq.Capacity) tFlags |= TurnCalc6Flag.OrbFullSlots;

            Span<int> trow = _w.AddTurnCalc6Row();
            trow[TurnCalc6C.OwnerRow] = pRow;
            trow[TurnCalc6C.BoundInHand] = bInHand;
            trow[TurnCalc6C.BoundPlayable] = bPlay;
            trow[TurnCalc6C.BoundRemaining] = bRem;
            trow[TurnCalc6C.OrbFrontKind] = oq.Orbs.Count > 0 ? ClassifyOrbModel(oq.Orbs[0]) : OrbKind6.None;
            trow[TurnCalc6C.OrbFrontEvokeVal] = oq.Orbs.Count > 0 ? Math.Max(0, (int)oq.Orbs[0].EvokeVal) : 0;
            trow[TurnCalc6C.SurroundedFacing] = surr == null ? SurroundedFacing6.None : (facingRight ? SurroundedFacing6.Right : SurroundedFacing6.Left);
            trow[TurnCalc6C.Flags] = tFlags;
        }
    }
}
