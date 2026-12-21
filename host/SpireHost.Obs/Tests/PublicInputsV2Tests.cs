using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Acts;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Orbs;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Protocol;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Tests;

/// <summary>
/// Comprehensive regression, accuracy, fairness, and wire-parity tests for ResetFlag.PublicInputsV2 (1 &lt;&lt; 13,
/// CONTRACT_INPUT_1129.md), covering all 9 merged public-input items:
///   0. Protocol bit 13 accept (795->8987, 6939->15131), bit 14 reject, vocab/catalog hashes unchanged
///   1. Disintegration (DISINTEGRATION_POWER) end-of-turn damage: 4-arm controlled scenario (0/3/8 block + control)
///      in Normal AND Dread mode + Intangible/TungstenRod/Buffer + flag-OFF unchanged
///   2. History Course (HISTORY_COURSE): controlled reversed-order Strike/Strike+ scenario (frames identical OFF,
///      differ ON on PUB_CARD_META role 1, match next-turn auto-played damage), pre-first-attack empty,
///      dupe exclusion on Turn 2, enchanted instance metadata
///   3. 7 (+ Fake) untracked relics: RelicFlag.TriggerArmed (bit 3) Armed -> Unarmed transitions across all 8 relics,
///      while RelicC.Status remains 100% untouched (both native Active relics and these 8)
///   4. Shop removal count + next removal price: A10 Inflation (0->100, 2->200), A0 (0->75, 2->125), MembershipCard
///      (50% off), TheCourier (20% off), matching Shop CardRemovalEntry.Cost
///   5. Act encounters already met + v0.114.0 per-act weak pool len (Overgrowth/Underdocks=3, Hive/Glory=2),
///      strictly public MapPointHistory (perturbing unvisited RoomSet has ZERO effect)
///   6. Unknown ('?') room effective probabilities: base (1000/0/200/300/8500), JuzuBracelet (0/0/200/300/9500),
///      post-Shop blacklist (Shop=0 -> Event +300), GoldenCompass (Event=10000), ZERO map RNG consumption
///   7. Stolen card (SwipePower) enchantment amount: Sharp 1 vs Sharp 3 -> STRUCT_REF role 4 untouched,
///      PUB_CARD_META role 2 carries exact EnchantAmount 1 vs 3
///   8. Self-returning card bit (Bolas, Bounce, ThrummingHatchet): HandFlag.ReturnsNextTurn (bit 4) splits played
///      vs unplayed identical copies in Discard multiset when ON, merges when OFF
///   9. Next-turn passive enemy damage (PUB_FOE_PASSIVE): MercuryHourglass / MrStruggles -> NextTurnStartDmg while
///      FOE.DMG_REACHABLE &amp; FOE.KILL remain 100% unchanged; StoneCalendar / ScreamingFlagon -> EndTurnPassiveDmg
///  10. Multi-run Flag-OFF byte-identity &amp; Flag-ON diff inventory across Normal + Dread runs (795 &amp; 6939 bases)
/// </summary>
public static class PublicInputsV2Tests
{
    private const int ExpectedVocabHash = -2099757099;   // 0x82D83FD5
    private const int ExpectedCatalogHash = -1799481386; // 0x94BE17D6
    private const int Flags795 = ResetFlag.AutoSingle | ResetFlag.MapInCombat | ResetFlag.UpgradePreviews | ResetFlag.TargetPreviews | ResetFlag.Forecast | ResetFlag.Calc;
    private const int Flags6939 = Flags795 | ResetFlag.KnownDrawPositions | ResetFlag.StructuredRefs;

    private sealed class SnapObs : IEpisodeObserver
    {
        public Action<RunContext, Decision>? On;
        public Action<RunContext, EpisodeResult>? OnTerm;
        public void OnEpisodeStart(RunContext ctx) { }
        public void OnDecision(RunContext ctx, Decision d, int chosen, bool auto) => On?.Invoke(ctx, d);
        public void OnTerminalState(RunContext ctx, EpisodeResult provisional) => OnTerm?.Invoke(ctx, provisional);
        public void OnEpisodeEnd(EpisodeResult result) { }
    }

    private sealed class FirstPolicy : IPolicy
    {
        public int Decide(Decision d) => 0;
    }

    private sealed class EndTurnPolicy : IPolicy
    {
        public int Decide(Decision d)
        {
            if (d.Kind == DecisionKind.Combat)
            {
                int ix = d.Actions.FindIndex(a => a.Verb == Verb.EndTurn);
                if (ix >= 0) return ix;
            }
            return 0;
        }
    }

    private sealed class EncodedPair
    {
        public byte[] Off = Array.Empty<byte>();
        public byte[] On = Array.Empty<byte>();
        public FrameCheck.View VOff = new FrameCheck.View();
        public FrameCheck.View VOn = new FrameCheck.View();
        public List<string> Problems = new List<string>();
        public bool SideEffect;
        public bool ExactMismatch;
    }

    private static EncodedPair EncodePair(ObsRuntime.Loaded l, RunContext ctx, Decision d, int baseFlags = Flags6939)
    {
        ObsEncoder eOff = ObsRuntime.NewEncoder(l);
        eOff.Options = EncoderOptions.FromResetFlags(baseFlags & ~ResetFlag.PublicInputsV2, 0, -1);

        ObsEncoder eOn = ObsRuntime.NewEncoder(l);
        eOn.Options = EncoderOptions.FromResetFlags(baseFlags | ResetFlag.PublicInputsV2, 0, -1);

        ObsEncoder eRef = ObsRuntime.NewEncoder(l);
        eRef.Options = eOn.Options.Clone();
        eRef.Options.ExactGameCalls = true;

        ulong sig0 = DeepSignature.Compute(ctx.Run);
        eOff.EncodeDecision(d, 1, 0, 0);
        byte[] bOff = eOff.Payload.ToArray();
        ulong sig1 = DeepSignature.Compute(ctx.Run);

        eOn.EncodeDecision(d, 1, 0, 0);
        byte[] bOn = eOn.Payload.ToArray();
        ulong sig2 = DeepSignature.Compute(ctx.Run);

        eRef.EncodeDecision(d, 1, 0, 0);
        byte[] bRef = eRef.Payload.ToArray();

        List<string> probs = new List<string>();
        List<string> pOff = FrameCheck.Problems(bOff, out FrameCheck.View vOff);
        foreach (string p in pOff) probs.Add("OFF: " + p);
        List<string> pOn = FrameCheck.Problems(bOn, out FrameCheck.View vOn);
        foreach (string p in pOn) probs.Add("ON: " + p);

        return new EncodedPair
        {
            Off = bOff,
            On = bOn,
            VOff = vOff,
            VOn = vOn,
            Problems = probs,
            SideEffect = sig0 != sig1 || sig1 != sig2,
            ExactMismatch = !EncodeChecker.SameIgnoringHostUs(bOn, bRef),
        };
    }

    private static (int incoming, int endDmg, int hpLossNow, int blockReachable, int hpLossMin, int flags) ReadTurnFull(byte[] frame)
    {
        int[] w = MemoryMarshal.Cast<byte, int>(frame).ToArray();
        int endV1 = SchemaV1.DataOffsetWords;
        for (int t = 0; t < SchemaV1.NTables; t++)
        {
            int dir = SchemaV1.DirOffsetWords + t * SchemaV1.DirStride;
            endV1 = w[dir + 3] / 4 + w[dir + 1] * SchemaV1.NCols[t];
        }
        int pos = endV1;
        while (pos + SchemaV1.DirStride <= w.Length)
        {
            int tid = w[pos], nr = w[pos + 1], nc = w[pos + 2], off = w[pos + 3] / 4;
            if (tid == SchemaX1.TurnTable && nr > 0)
            {
                return (w[off + TurnC.Incoming], w[off + TurnC.EndDmg], w[off + TurnC.HpLossNow],
                    w[off + TurnC.BlockReachable], w[off + TurnC.HpLossMin], w[off + TurnC.Flags]);
            }
            pos = off + nr * nc;
        }
        return (-1, -1, -1, -1, -1, -1);
    }

    private static (int endDmg, int hpLossNow, int hpLossMin, int flags) ReadTurn(byte[] frame)
    {
        var t = ReadTurnFull(frame);
        return (t.endDmg, t.hpLossNow, t.hpLossMin, t.flags);
    }

    private static List<(int ownerRow, int toKill, int dmgReachable, int incomingFrom, int flags)> ReadFoesFull(byte[] frame)
    {
        List<(int, int, int, int, int)> res = new List<(int, int, int, int, int)>();
        int[] w = MemoryMarshal.Cast<byte, int>(frame).ToArray();
        int endV1 = SchemaV1.DataOffsetWords;
        for (int t = 0; t < SchemaV1.NTables; t++)
        {
            int dir = SchemaV1.DirOffsetWords + t * SchemaV1.DirStride;
            endV1 = w[dir + 3] / 4 + w[dir + 1] * SchemaV1.NCols[t];
        }
        int pos = endV1;
        while (pos + SchemaV1.DirStride <= w.Length)
        {
            int tid = w[pos], nr = w[pos + 1], nc = w[pos + 2], off = w[pos + 3] / 4;
            if (tid == SchemaX1.FoeTable)
            {
                for (int r = 0; r < nr; r++)
                {
                    int o = off + r * nc;
                    res.Add((w[o + FoeC.OwnerRow], w[o + FoeC.ToKill], w[o + FoeC.DmgReachable], w[o + FoeC.IncomingFrom], w[o + FoeC.Flags]));
                }
                break;
            }
            pos = off + nr * nc;
        }
        return res;
    }

    private static List<(int ownerRow, int toKill, int dmgReachable, int flags)> ReadFoes(byte[] frame)
    {
        List<(int, int, int, int)> res = new List<(int, int, int, int)>();
        int[] w = MemoryMarshal.Cast<byte, int>(frame).ToArray();
        int endV1 = SchemaV1.DataOffsetWords;
        for (int t = 0; t < SchemaV1.NTables; t++)
        {
            int dir = SchemaV1.DirOffsetWords + t * SchemaV1.DirStride;
            endV1 = w[dir + 3] / 4 + w[dir + 1] * SchemaV1.NCols[t];
        }
        int pos = endV1;
        while (pos + SchemaV1.DirStride <= w.Length)
        {
            int tid = w[pos], nr = w[pos + 1], nc = w[pos + 2], off = w[pos + 3] / 4;
            if (tid == SchemaX1.FoeTable)
            {
                for (int r = 0; r < nr; r++)
                {
                    int o = off + r * nc;
                    res.Add((w[o + FoeC.OwnerRow], w[o + FoeC.ToKill], w[o + FoeC.DmgReachable], w[o + FoeC.Flags]));
                }
                break;
            }
            pos = off + nr * nc;
        }
        return res;
    }

    private static async Task ClearHandAsync(RunContext ctx)
    {
        PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
        foreach (CardModel c in pcs.Hand.Cards.ToList())
        {
            await CardPileCmd.Add(c, PileType.Discard);
        }
    }

    public static object Run(HostSession session, ObsRuntime.Loaded l, out bool ok)
    {
        List<string> fails = new List<string>();
        Dictionary<string, object> facts = new Dictionary<string, object>();

        void Check(bool cond, string msg)
        {
            if (!cond) fails.Add(msg);
        }

        void CheckClean(EncodedPair ep, string tag)
        {
            Check(ep.Problems.Count == 0, $"{tag} FrameCheck: {string.Join("; ", ep.Problems)}");
            Check(!ep.SideEffect, $"{tag}: DeepSignature changed (side effect / RNG consumed!)");
            Check(!ep.ExactMismatch, $"{tag}: HookCache != ExactGameCalls");
        }

        // ---- 0. Constants, Vocab/Catalog Hashes, and ProtocolServer bit 13/14 ----
        Check(Flags795 == 795, $"Flags795={Flags795} != 795");
        Check(Flags6939 == 6939, $"Flags6939={Flags6939} != 6939");
        Check((Flags795 | ResetFlag.PublicInputsV2) == 8987, $"795|bit13 != 8987");
        Check((Flags6939 | ResetFlag.PublicInputsV2) == 15131, $"6939|bit13 != 15131");
        Check(l.Vocab.Hash == ExpectedVocabHash, $"vocab_hash mismatch");
        Check(l.CatalogHash == ExpectedCatalogHash, $"catalog_hash mismatch");
        {
            int silent = l.Vocab.Id("character", "SILENT");
            int phase = 0;
            byte[]? f795 = null, f8987 = null, f6939 = null, f15131 = null, term15131 = null;
            ScriptTransport t = new ScriptTransport(tr =>
            {
                byte[]? last = tr.Last;
                switch (phase++)
                {
                    case 0: return ScriptTransport.Reset(silent, 10, SeedCodec.Encode("PUBV2PROTO01"), flags: Flags795);
                    case 1: f795 = last; return ScriptTransport.Reset(silent, 10, SeedCodec.Encode("PUBV2PROTO01"), flags: Flags795 | ResetFlag.PublicInputsV2);
                    case 2: f8987 = last; return ScriptTransport.Reset(silent, 10, SeedCodec.Encode("PUBV2PROTO01"), flags: Flags6939);
                    case 3: f6939 = last; return ScriptTransport.Reset(silent, 10, SeedCodec.Encode("PUBV2PROTO01"), flags: Flags6939 | ResetFlag.PublicInputsV2, maxDecisions: 1);
                    case 4: f15131 = last; return ScriptTransport.Step(ScriptTransport.StepOf(last!), 0);
                    case 5: term15131 = last; return ScriptTransport.Reset(silent, 10, SeedCodec.Encode("PUBV2PROTO01"), flags: Flags6939 | (1 << 25));
                    case 6:
                        Check(last != null && ScriptTransport.Msg(last) == MsgType.Error && ScriptTransport.GlobalOf(last, 0) == ErrorCode.BadMessage,
                            "protocol: undefined bit 25 must be rejected");
                        return ScriptTransport.Quit();
                    default: return null;
                }
            });
            ProtocolServer srv = new ProtocolServer(session, t, ObsRuntime.NewEncoder(l), new ServeOptions());
            Check(srv.Serve() == 0, "protocol: clean exit");
            if (f795 != null && f8987 != null && f6939 != null && f15131 != null && term15131 != null)
            {
                var p795 = FrameCheck.Problems(f795, out var v795);
                var p8987 = FrameCheck.Problems(f8987, out var v8987);
                var p6939 = FrameCheck.Problems(f6939, out var v6939);
                var p15131 = FrameCheck.Problems(f15131, out var v15131);
                var pTerm = FrameCheck.Problems(term15131, out var vTerm);
                Check(p795.Count == 0 && v795.H(Hd.NTables) == 20 && !v795.HasPubRun, $"f795 invalid: {string.Join("; ", p795)}");
                Check(p8987.Count == 0 && v8987.H(Hd.NTables) == 26 && v8987.HasPubRun && v8987.HasPubCardRowExtra && v8987.HasPubMapNodeOdds && v8987.HasPubParentMenu && v8987.PubRunRows == 1, $"f8987 invalid: {string.Join("; ", p8987)}");
                Check(p6939.Count == 0 && v6939.H(Hd.NTables) == 21 && !v6939.HasPubRun, $"f6939 invalid: {string.Join("; ", p6939)}");
                Check(p15131.Count == 0 && v15131.H(Hd.NTables) == 27 && v15131.HasPubRun && v15131.HasPubCardRowExtra && v15131.HasPubMapNodeOdds && v15131.HasPubParentMenu && v15131.PubRunRows == 1, $"f15131 invalid: {string.Join("; ", p15131)}");
                Check(pTerm.Count == 0 && vTerm.H(Hd.NTables) == 27 && vTerm.HasPubRun && vTerm.HasPubCardRowExtra && vTerm.HasPubMapNodeOdds && vTerm.HasPubParentMenu && vTerm.PubRunRows == 1, $"term15131 invalid: {string.Join("; ", pTerm)}");
                facts["protocol"] = new { n795 = v795.H(Hd.NTables), n8987 = v8987.H(Hd.NTables), n6939 = v6939.H(Hd.NTables), n15131 = v15131.H(Hd.NTables), nTerm = vTerm.H(Hd.NTables) };
            }
        }

        // ---- 1. Disintegration (4-arm controlled scenario in Normal + Dread) ----
        {
            List<object> arms = new List<object>();
            foreach (bool dread in new[] { false, true })
            {
                int powerAmt = dread ? 8 : 6;
                foreach (var (pw, blk, wantFinalHp) in new[] { (0, 0, 5), (powerAmt, 0, 0), (powerAmt, 3, dread ? 0 : 2), (powerAmt, 8, 5) })
                {
                    int startHp = -1, finalHp = -1;
                    EncodedPair? cap = null;
                    bool done = false;
                    SnapObs obs = new SnapObs
                    {
                        On = (ctx, d) =>
                        {
                            if (d.Kind != DecisionKind.Combat || done) return;
                            Player p = ctx.LocalPlayer;
                            if (startHp < 0)
                            {
                                startHp = p.Creature.CurrentHp;
                                cap = EncodePair(l, ctx, d, Flags6939);
                            }
                            else if (p.PlayerCombatState!.TurnNumber > 1)
                            {
                                finalHp = p.Creature.CurrentHp;
                                done = true;
                            }
                        },
                        OnTerm = (ctx, _) =>
                        {
                            if (!done) finalHp = ctx.LocalPlayer.Creature.CurrentHp;
                        },
                    };
                    // Run directly with EpisodeSpec so Dread mode works cleanly too
                    EpisodeResult r = session.RunEpisode(
                        new EpisodeSpec
                        {
                            Seed = "F8ZGW1K8DBDD",
                            Characters = new[] { "SILENT" },
                            Ascension = 10,
                            Dread = dread,
                            Scenario = new Scenario
                            {
                                Name = $"disintegration-{(dread ? "dread" : "norm")}-p{pw}-b{blk}",
                                Setup = async ctx =>
                                {
                                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                                    await ctx.Quiescence();
                                    await ClearHandAsync(ctx);
                                    await ScenarioTools.SetResources(ctx, 0, 0);
                                    ScenarioTools.SetHp(ctx, 5);
                                    if (pw > 0) await ScenarioTools.ApplyPower(ctx, "DISINTEGRATION_POWER", pw, ctx.LocalPlayer.Creature);
                                    if (blk > 0) await CreatureCmd.GainBlock(ctx.LocalPlayer.Creature, blk, ValueProp.Unpowered, null);
                                },
                                StopWhen = _ => done,
                            },
                        },
                        new EndTurnPolicy(),
                        new EpisodeOptions { MaxPolicyDecisions = 30, MaxCombatTurns = 4 },
                        obs);
                    Check(r.Abort == null && cap != null, $"disintegration {(dread ? "dread" : "norm")} p{pw} b{blk} aborted: {r.Abort?.Message}");
                    if (cap != null)
                    {
                        CheckClean(cap, $"disint-{(dread ? "d" : "n")}-p{pw}-b{blk}");
                        var tOff = ReadTurn(cap.Off);
                        var tOn = ReadTurn(cap.On);
                        int wantLoss = Math.Max(0, pw - blk);
                        bool wantLethal = wantLoss >= 5;
                        bool gotLethalNow = (tOn.flags & TurnFlag.LethalNow) != 0;
                        bool gotLethalUnav = (tOn.flags & TurnFlag.LethalUnavoidable) != 0;
                        // Flag OFF must remain 0 endDmg / 0 loss (byte-for-byte baseline!)
                        Check(tOff.endDmg == 0 && tOff.hpLossNow == 0 && (tOff.flags & TurnFlag.LethalNow) == 0,
                            $"disint OFF should ignore disintegration: got endDmg={tOff.endDmg} loss={tOff.hpLossNow}");
                        // Flag ON must match exact game outcome!
                        Check(tOn.endDmg == pw && tOn.hpLossNow == wantLoss && tOn.hpLossMin == wantLoss
                              && gotLethalNow == wantLethal && gotLethalUnav == wantLethal && finalHp == wantFinalHp,
                            $"disint {(dread ? "dread" : "norm")} p{pw} b{blk}: want endDmg={pw} loss={wantLoss} lethal={wantLethal} finalHp={wantFinalHp}, got endDmg={tOn.endDmg} loss={tOn.hpLossNow}/{tOn.hpLossMin} lethal={gotLethalNow}/{gotLethalUnav} finalHp={finalHp}");
                        arms.Add(new { dread, pw, blk, startHp, finalHp, offEndDmg = tOff.endDmg, onEndDmg = tOn.endDmg, onLoss = tOn.hpLossNow, lethalNow = gotLethalNow });
                    }
                }
            }
            facts["item1_disintegration"] = arms;
        }

        // ---- 2. History Course (controlled reversed-order + pre-first-attack empty + dupe exclusion + enchant) ----
        {
            byte[]? baseOffStep3 = null, upOffStep3 = null, baseOnStep3 = null, upOnStep3 = null;
            int baseNextEnemyHp = -1, upNextEnemyHp = -1;
            int strikeId = l.Vocab.Id("card", "STRIKE_SILENT");
            int sharpId = l.Vocab.Id("enchantment", "SHARP");
            List<object> hcFacts = new List<object>();

            foreach (bool reversed in new[] { false, true })
            {
                int stage = 0;
                bool done = false;
                SnapObs obs = new SnapObs();
                IPolicy pol = new ScriptedPolicy(d =>
                {
                    if (d.Kind != DecisionKind.Combat) return 0;
                    if (stage < 3)
                    {
                        string want = stage == 2 ? "DEFEND_SILENT" : "STRIKE_SILENT";
                        int lvl = stage == 2 ? 0 : (reversed == (stage == 0) ? 1 : 0);
                        int ix = d.Actions.FindIndex(a => a.Verb == Verb.PlayCard && a.Source.Card.Id.Entry == want && a.Source.Card.CurrentUpgradeLevel == lvl);
                        if (ix >= 0) return ix;
                    }
                    return d.Actions.FindIndex(a => a.Verb == Verb.EndTurn);
                });
                obs.On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || done) return;
                    EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                    CheckClean(ep, $"hc-rev{reversed}-stage{stage}");
                    var hcRows = Enumerable.Range(0, ep.VOn.PubCardMetaRows)
                        .Where(r => ep.VOn.GetPubCardMeta(r, PubCardMetaC.Role) == PubCardMetaRole.HistoryCourseAttack)
                        .ToList();
                    if (stage == 0)
                    {
                        Check(hcRows.Count == 0, $"hc rev={reversed} stage 0: must emit NO row before first attack (got {hcRows.Count})");
                    }
                    else if (stage == 3)
                    {
                        Check(hcRows.Count == 1, $"hc rev={reversed} stage 3: expected 1 row, got {hcRows.Count}");
                        if (hcRows.Count == 1)
                        {
                            int r = hcRows[0];
                            int wantUpg = reversed ? 0 : 1;
                            int wantDmg = reversed ? 6 : 9;
                            Check(ep.VOn.GetPubCardMeta(r, PubCardMetaC.CardId) == strikeId
                                  && ep.VOn.GetPubCardMeta(r, PubCardMetaC.UpgradeLevel) == wantUpg
                                  && ep.VOn.GetPubCardMeta(r, PubCardMetaC.BaseDamage) == wantDmg,
                                $"hc rev={reversed} stage 3: want Strike+{wantUpg} dmg={wantDmg}, got id={ep.VOn.GetPubCardMeta(r, PubCardMetaC.CardId)} upg={ep.VOn.GetPubCardMeta(r, PubCardMetaC.UpgradeLevel)} dmg={ep.VOn.GetPubCardMeta(r, PubCardMetaC.BaseDamage)}");
                        }
                        // STRUCT_REF (table 20) MUST NOT contain any HistoryCourse row (zero drift!)
                        Check(ep.VOff.StructRefRows == ep.VOn.StructRefRows, $"hc rev={reversed}: STRUCT_REF row count changed!");
                        if (reversed) { upOffStep3 = ep.Off; upOnStep3 = ep.On; }
                        else { baseOffStep3 = ep.Off; baseOnStep3 = ep.On; }
                    }
                    else if (ctx.LocalPlayer.PlayerCombatState!.TurnNumber >= 2)
                    {
                        // Turn 2 right after HistoryCourse auto-played its DUPE Attack: dupe MUST be excluded -> 0 rows!
                        Check(hcRows.Count == 0, $"hc rev={reversed} turn 2: auto-played DUPE attack must NOT be recorded (got {hcRows.Count})");
                        int ehp = ScenarioTools.CombatState(ctx).Enemies.Sum(e => e.CurrentHp);
                        if (reversed) upNextEnemyHp = ehp; else baseNextEnemyHp = ehp;
                        done = true;
                    }
                    stage++;
                };
                EpisodeResult r = ScenarioRunner.Run(session, $"hc-rev{reversed}", async ctx =>
                {
                    await ScenarioTools.GiveRelic(ctx, "HISTORY_COURSE");
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 5, 0);
                    await ScenarioTools.AddCard(ctx, "STRIKE_SILENT", PileType.Hand, 0);
                    await ScenarioTools.AddCard(ctx, "STRIKE_SILENT", PileType.Hand, 1);
                    await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, 0);
                    await ScenarioTools.AddCard(ctx, "STRIKE_SILENT", PileType.Hand, 0);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: pol, observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 22, MaxCombatTurns = 4 }, stopWhen: _ => done);
                Check(r.Abort == null && done, $"hc rev={reversed} did not reach turn 2: {r.Abort?.Message}");
                hcFacts.Add(new { reversed, nextTurnEnemyHp = reversed ? upNextEnemyHp : baseNextEnemyHp });
            }
            if (baseOffStep3 != null && upOffStep3 != null && baseOnStep3 != null && upOnStep3 != null)
            {
                Check(EncodeChecker.SameIgnoringHostUs(baseOffStep3, upOffStep3), "hc: OFF frames must be identical between reversed orders");
                Check(!EncodeChecker.SameIgnoringHostUs(baseOnStep3, upOnStep3), "hc: ON frames MUST DIFFER between reversed orders");
                Check(upNextEnemyHp - baseNextEnemyHp == 3, $"hc: auto-played Strike+ vs Strike must differ by 3 enemy HP (got base={baseNextEnemyHp} up={upNextEnemyHp})");
            }

            // Also verify Enchanted Attack (Sharp 3) recorded by HistoryCourse
            {
                int stage = 0;
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || done) return;
                        if (stage == 1)
                        {
                            EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(ep, "hc-enchant");
                            int r = Enumerable.Range(0, ep.VOn.PubCardMetaRows)
                                .FirstOrDefault(i => ep.VOn.GetPubCardMeta(i, PubCardMetaC.Role) == PubCardMetaRole.HistoryCourseAttack, -1);
                            Check(r >= 0 && ep.VOn.GetPubCardMeta(r, PubCardMetaC.EnchantId) == sharpId
                                  && ep.VOn.GetPubCardMeta(r, PubCardMetaC.EnchantAmount) == 3,
                                $"hc-enchant: expected Sharp(3), got r={r} ench={ (r >= 0 ? ep.VOn.GetPubCardMeta(r, PubCardMetaC.EnchantId) : -1) } amt={(r >= 0 ? ep.VOn.GetPubCardMeta(r, PubCardMetaC.EnchantAmount) : -1)}");
                            done = true;
                        }
                        stage++;
                    },
                };
                IPolicy pol = new ScriptedPolicy(d =>
                {
                    if (d.Kind == DecisionKind.Combat && stage == 0)
                    {
                        int ix = d.Actions.FindIndex(a => a.Verb == Verb.PlayCard && a.Source.Card.Id.Entry == "STRIKE_SILENT");
                        if (ix >= 0) return ix;
                    }
                    return d.Actions.FindIndex(a => a.Verb == Verb.EndTurn) is int e && e >= 0 ? e : 0;
                });
                ScenarioRunner.Run(session, "hc-enchant", async ctx =>
                {
                    await ScenarioTools.GiveRelic(ctx, "HISTORY_COURSE");
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 3, 0);
                    CardModel c = await ScenarioTools.AddCard(ctx, "STRIKE_SILENT", PileType.Hand, 0);
                    CardCmd.Enchant(ModelDb.Enchantment<Sharp>().ToMutable(), c, 3m);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: pol, observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12, MaxCombatTurns = 2 }, stopWhen: _ => done);
                Check(done, "hc-enchant did not capture");
            }
            facts["item2_history_course"] = new { arms = hcFacts, baseNextEnemyHp, upNextEnemyHp };
        }

        // ---- 3. Seven (+ Fake) untracked relics (RelicFlag.TriggerArmed bit 3; RelicC.Status untouched) ----
        {
            List<object> relicFacts = new List<object>();
            int FindRelicRow(FrameCheck.View v, string entry)
            {
                int rid = l.Vocab.Id("relic", entry);
                for (int r = 0; r < v.Rows[T.Relics]; r++)
                {
                    if (v.Get(T.Relics, r, RelicC.Zone) == ItemZone.Owned && v.Get(T.Relics, r, RelicC.RelicId) == rid)
                        return r;
                }
                return -1;
            }
            bool CheckRelicPair(EncodedPair ep, string entry, bool wantArmed, string tag)
            {
                int rOff = FindRelicRow(ep.VOff, entry);
                int rOn = FindRelicRow(ep.VOn, entry);
                if (rOff < 0 || rOn < 0) { Check(false, $"{tag}: relic {entry} missing"); return false; }
                int fOff = ep.VOff.Get(T.Relics, rOff, RelicC.Flags);
                int fOn = ep.VOn.Get(T.Relics, rOn, RelicC.Flags);
                int stOff = ep.VOff.Get(T.Relics, rOff, RelicC.Status);
                int stOn = ep.VOn.Get(T.Relics, rOn, RelicC.Status);
                bool armedOn = (fOn & RelicFlag.TriggerArmed) != 0;
                Check((fOff & RelicFlag.TriggerArmed) == 0, $"{tag}: OFF must have TriggerArmed=0");
                Check(stOff == stOn, $"{tag}: RelicC.Status mutated ({stOff} -> {stOn})!");
                Check(armedOn == wantArmed, $"{tag}: {entry} TriggerArmed={armedOn}, expected {wantArmed}");
                return armedOn == wantArmed && stOff == stOn;
            }

            // 3a. Combat-tracked 6 relics: armed at start of combat -> manually flip trigger / fire real trigger -> unarmed
            string[] combatRelics = { "DEMON_TONGUE", "MINI_REGENT", "REGALITE", "RUINED_HELMET", "PERMAFROST", "CONDUCTORS_BATON" };
            {
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || done) return;
                        // Before triggering: all 6 must be TriggerArmed=true, plus THROWING_AXE (native Active) must have TriggerArmed=false & Status unchanged!
                        EncodedPair epBefore = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(epBefore, "relics-before");
                        foreach (string re in combatRelics) CheckRelicPair(epBefore, re, true, $"before-{re}");
                        CheckRelicPair(epBefore, "THROWING_AXE", false, "before-THROWING_AXE");

                        // Trigger each relic genuinely via game state / hooks:
                        // DemonTongue: player takes 1 unblocked damage on player turn
                        CreatureCmd.Damage(new MegaCrit.Sts2.Core.GameActions.Multiplayer.ThrowingPlayerChoiceContext(),
                            ctx.LocalPlayer.Creature, 1m, ValueProp.Unblockable | ValueProp.Unpowered, null, null).GetAwaiter().GetResult();
                        // MiniRegent: spend 1 star (triggers AfterStarsSpent)
                        ctx.LocalPlayer.Relics.OfType<MiniRegent>().First().AfterStarsSpent(1, ctx.LocalPlayer).GetAwaiter().GetResult();
                        // Regalite: generate a card for combat
                        CardPileCmd.AddGeneratedCardToCombat(ctx.Run.CreateCard(ScenarioTools.Card("SHIV"), ctx.LocalPlayer), PileType.Discard, ctx.LocalPlayer).GetAwaiter().GetResult();
                        // RuinedHelmet: gain 1 Strength
                        PowerCmd.Apply<StrengthPower>(new MegaCrit.Sts2.Core.GameActions.Multiplayer.ThrowingPlayerChoiceContext(),
                            ctx.LocalPlayer.Creature, 1m, ctx.LocalPlayer.Creature, null).GetAwaiter().GetResult();
                        // Permafrost: mark activated (or play a Power) & ConductorsBaton: mark triggered
                        ctx.LocalPlayer.Relics.OfType<Permafrost>().First()._activatedThisCombat = true;
                        ctx.LocalPlayer.Relics.OfType<ConductorsBaton>().First()._triggeredCompletions.Add(default);

                        EncodedPair epAfter = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(epAfter, "relics-after");
                        foreach (string re in combatRelics)
                        {
                            bool okR = CheckRelicPair(epAfter, re, false, $"after-{re}");
                            relicFacts.Add(new { relic = re, before = true, after = false, ok = okR });
                        }
                        CheckRelicPair(epAfter, "THROWING_AXE", false, "after-THROWING_AXE");
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, "relics-6-combat", async ctx =>
                {
                    foreach (string re in combatRelics) await ScenarioTools.GiveRelic(ctx, re);
                    await ScenarioTools.GiveRelic(ctx, "THROWING_AXE");
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                    await ScenarioTools.SetResources(ctx, 3, 3);
                }, character: "REGENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12, MaxCombatTurns = 2 }, stopWhen: _ => done);
                Check(done, "relics-6-combat did not capture");
            }

            // 3b. VenerableTeaSet + FakeVenerableTeaSet: unarmed before RestSite -> armed at RestSite -> unarmed in Combat after energy reset!
            {
                bool sawRest = false, sawCombat = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (!sawRest && d.Kind == DecisionKind.Rest)
                        {
                            EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(ep, "tea-rest");
                            CheckRelicPair(ep, "VENERABLE_TEA_SET", true, "tea-rest-real");
                            CheckRelicPair(ep, "FAKE_VENERABLE_TEA_SET", true, "tea-rest-fake");
                            sawRest = true;
                        }
                    },
                };
                ScenarioRunner.Run(session, "tea-rest", async ctx =>
                {
                    await ScenarioTools.GiveRelic(ctx, "VENERABLE_TEA_SET");
                    await ScenarioTools.GiveRelic(ctx, "FAKE_VENERABLE_TEA_SET");
                    await ScenarioTools.JumpToRoom(ctx, RoomType.RestSite);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12 }, stopWhen: _ => sawRest);

                SnapObs obsC = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (!sawCombat && d.Kind == DecisionKind.Combat)
                        {
                            EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(ep, "tea-combat");
                            CheckRelicPair(ep, "VENERABLE_TEA_SET", false, "tea-combat-real");
                            CheckRelicPair(ep, "FAKE_VENERABLE_TEA_SET", false, "tea-combat-fake");
                            sawCombat = true;
                        }
                    },
                };
                ScenarioRunner.Run(session, "tea-combat", async ctx =>
                {
                    await ScenarioTools.GiveRelic(ctx, "VENERABLE_TEA_SET");
                    await ScenarioTools.GiveRelic(ctx, "FAKE_VENERABLE_TEA_SET");
                    ctx.LocalPlayer.Relics.OfType<VenerableTeaSet>().First().GainEnergyInNextCombat = true;
                    ctx.LocalPlayer.Relics.OfType<FakeVenerableTeaSet>().First().GainEnergyInNextCombat = true;
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obsC,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12 }, stopWhen: _ => sawCombat);
                Check(sawRest && sawCombat, $"tea set test incomplete: rest={sawRest} combat={sawCombat}");
                relicFacts.Add(new { relic = "VENERABLE_TEA_SET+FAKE", sawRest, sawCombat });
            }
            facts["item3_seven_relics"] = relicFacts;
        }

        // ---- 4. Shop removal count + next removal price ----
        {
            List<object> remFacts = new List<object>();
            foreach (var (asc, used, relic, wantPrice) in new[]
            {
                (10, 0, (string?)null, 100),
                (10, 2, (string?)null, 200),
                (0, 0, (string?)null, 75),
                (0, 2, (string?)null, 125),
                (10, 0, "MEMBERSHIP_CARD", 50),
                (10, 2, "THE_COURIER", 160),
            })
            {
                int mapUsed = -1, mapPrice = -1, shopPrice = -1, actualCost = -1;
                bool doneMap = false, doneShop = false;
                SnapObs obsM = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (doneMap || d.Kind != DecisionKind.Map) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, $"rem-map-a{asc}-u{used}");
                        mapUsed = ep.VOn.GetPubRun(0, PubRunC.RemovalsUsed);
                        mapPrice = ep.VOn.GetPubRun(0, PubRunC.NextRemovalPrice);
                        doneMap = true;
                    },
                };
                ScenarioRunner.Run(session, $"rem-map-{asc}-{used}", async ctx =>
                {
                    ctx.LocalPlayer.ExtraFields.CardShopRemovalsUsed = used;
                    ScenarioTools.SetGold(ctx, 300);
                    if (relic != null) await ScenarioTools.GiveRelic(ctx, relic);
                }, character: "SILENT", ascension: asc, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obsM,
                    options: new EpisodeOptions { MaxPolicyDecisions = 40 }, stopWhen: _ => doneMap);

                SnapObs obsS = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (doneShop || d.Kind != DecisionKind.Shop) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, $"rem-shop-a{asc}-u{used}");
                        shopPrice = ep.VOn.GetPubRun(0, PubRunC.NextRemovalPrice);
                        actualCost = (d.Context as ShopContext)?.Inventory.CardRemovalEntry?.Cost ?? -1;
                        doneShop = true;
                    },
                };
                ScenarioRunner.Run(session, $"rem-shop-{asc}-{used}", async ctx =>
                {
                    ctx.LocalPlayer.ExtraFields.CardShopRemovalsUsed = used;
                    ScenarioTools.SetGold(ctx, 300);
                    if (relic != null) await ScenarioTools.GiveRelic(ctx, relic);
                    await ScenarioTools.JumpToRoom(ctx, RoomType.Shop);
                }, character: "SILENT", ascension: asc, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obsS,
                    options: new EpisodeOptions { MaxPolicyDecisions = 40 }, stopWhen: _ => doneShop);

                Check(doneMap && doneShop && mapUsed == used && mapPrice == wantPrice && shopPrice == actualCost && actualCost == wantPrice,
                    $"removal a{asc} u{used} rel={relic}: want ({used},{wantPrice}), got map=({mapUsed},{mapPrice}) shop={shopPrice} actual={actualCost}");
                remFacts.Add(new { asc, used, relic, wantPrice, mapUsed, mapPrice, shopPrice, actualCost });
            }
            facts["item4_shop_removals"] = remFacts;
        }

        // ---- 5. Act encounters already met + v0.114.0 per-act weak pool length + zero RoomSet leak ----
        {
            List<object> actFacts = new List<object>();
            foreach (var (actName, wantWeak) in new[] { ("Overgrowth", 3), ("Underdocks", 3), ("Hive", 2), ("Glory", 2) })
            {
                bool done = false;
                int gotWeak = -1, gotNorm = -1, gotEli = -1, gotLastNorm = -1;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Combat) return;
                        ActModel act = actName switch
                        {
                            "Overgrowth" => ModelDb.Act<Overgrowth>().ToMutable(),
                            "Underdocks" => ModelDb.Act<Underdocks>().ToMutable(),
                            "Hive" => ModelDb.Act<Hive>().ToMutable(),
                            _ => ModelDb.Act<Glory>().ToMutable(),
                        };
                        act.GenerateRooms(ctx.Run.Rng.UpFront, ctx.Run.UnlockState, ctx.Run.Players.Count > 1);
                        ctx.Run.SetActDebug(act);
                        EncodedPair ep1 = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep1, $"act-{actName}");
                        gotWeak = ep1.VOn.GetPubRun(0, PubRunC.ActWeakPoolLen);
                        gotNorm = ep1.VOn.GetPubRun(0, PubRunC.ActNormalVisited);
                        gotEli = ep1.VOn.GetPubRun(0, PubRunC.ActEliteVisited);
                        gotLastNorm = ep1.VOn.GetPubRun(0, PubRunC.LastNormalEncounter);

                        // Perturb unvisited future RoomSet encounters -> PUB_RUN MUST remain byte-identical (zero future leak!)
                        var encs = ctx.Run.Act._rooms.normalEncounters;
                        if (encs.Count >= 2)
                        {
                            (encs[0], encs[1]) = (encs[1], encs[0]);
                            EncodedPair ep2 = EncodePair(l, ctx, d, Flags6939);
                            (encs[0], encs[1]) = (encs[1], encs[0]);
                            Check(EncodeChecker.SameIgnoringHostUs(ep1.On, ep2.On), $"act-{actName}: permuting unvisited RoomSet leaked into frame!");
                        }
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, $"act-weak-{actName}", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 40 }, stopWhen: _ => done);
                int cultistsId = l.Vocab.Id("encounter", "CULTISTS_NORMAL");
                Check(done && gotWeak == wantWeak && gotNorm == 1 && gotEli == 0 && gotLastNorm == cultistsId,
                    $"act {actName}: want weak={wantWeak} norm=1 eli=0 last={cultistsId}, got {gotWeak}/{gotNorm}/{gotEli}/{gotLastNorm}");
                actFacts.Add(new { actName, wantWeak, gotWeak });
            }

            // Real combat progression check: enter a Monster node from Map -> ActNormalVisited becomes 1 & LastNormalEncounter > 0
            {
                int visitedBefore = -1, visitedAfter = -1, lastEncAfter = -1;
                bool sawMap = false, sawCombat = false;
                IPolicy pol = new ScriptedPolicy(d =>
                {
                    if (d.Kind == DecisionKind.Map)
                    {
                        int ix = d.Actions.FindIndex(a => a.Source.Kind == RefKind.MapPoint && a.Source.MapPoint.PointType == MegaCrit.Sts2.Core.Map.MapPointType.Monster);
                        if (ix >= 0) return ix;
                    }
                    return 0;
                });
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (!sawMap && d.Kind == DecisionKind.Map)
                        {
                            EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                            visitedBefore = ep.VOn.GetPubRun(0, PubRunC.ActNormalVisited);
                            sawMap = true;
                        }
                        else if (sawMap && !sawCombat && d.Kind == DecisionKind.Combat)
                        {
                            EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(ep, "act-after-enter-monster");
                            visitedAfter = ep.VOn.GetPubRun(0, PubRunC.ActNormalVisited);
                            lastEncAfter = ep.VOn.GetPubRun(0, PubRunC.LastNormalEncounter);
                            sawCombat = true;
                        }
                    },
                };
                ScenarioRunner.Run(session, "act-enter-monster", _ => Task.CompletedTask,
                    character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: pol, observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 40 }, stopWhen: _ => sawCombat);
                Check(sawMap && sawCombat && visitedBefore == 0 && visitedAfter == 1 && lastEncAfter > 0,
                    $"act-enter-monster: want before=0 after=1 lastEnc>0, got {visitedBefore}/{visitedAfter}/{lastEncAfter}");
                actFacts.Add(new { visitedBefore, visitedAfter, lastEncAfter });
            }
            facts["item5_act_encounters"] = actFacts;
        }

        // ---- 6. Unknown ('?') room effective probabilities (zero RNG consumption!) ----
        {
            List<object> unkFacts = new List<object>();
            foreach (var (tag, setup, wantM, wantE, wantT, wantS, wantEv) in new (string, Func<RunContext, Task>, int, int, int, int, int)[]
            {
                ("base", _ => Task.CompletedTask, 1000, 0, 200, 300, 8500),
                ("juzu", ctx => ScenarioTools.GiveRelic(ctx, "JUZU_BRACELET"), 0, 0, 200, 300, 9500),
                ("golden_compass", async ctx =>
                {
                    await ScenarioTools.GiveRelic(ctx, "GOLDEN_COMPASS");
                    ctx.LocalPlayer.Relics.OfType<GoldenCompass>().First().GoldenPathAct = ctx.Run.CurrentActIndex;
                }, 0, 0, 0, 0, 10000),
            })
            {
                bool done = false;
                int pm = -1, pe = -1, pt = -1, ps = -1, pev = -1;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Map) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, $"unk-{tag}");
                        pm = ep.VOn.GetPubRun(0, PubRunC.UnkProbMonster);
                        pe = ep.VOn.GetPubRun(0, PubRunC.UnkProbElite);
                        pt = ep.VOn.GetPubRun(0, PubRunC.UnkProbTreasure);
                        ps = ep.VOn.GetPubRun(0, PubRunC.UnkProbShop);
                        pev = ep.VOn.GetPubRun(0, PubRunC.UnkProbEvent);
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, $"unk-{tag}", setup,
                    character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 40 }, stopWhen: _ => done);
                Check(done && pm == wantM && pe == wantE && pt == wantT && ps == wantS && pev == wantEv,
                    $"unk-{tag}: want ({wantM},{wantE},{wantT},{wantS},{wantEv}), got ({pm},{pe},{pt},{ps},{pev})");
                unkFacts.Add(new { tag, pm, pe, pt, ps, pev });
            }
            // Post-Shop blacklist check: inside a Shop room, next unknown room cannot be Shop -> Shop=0, Event=8800!
            {
                bool done = false;
                int pm = -1, ps = -1, pev = -1;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Shop) return;
                        ctx.Run.AppendToMapPointHistory(MegaCrit.Sts2.Core.Map.MapPointType.Shop, RoomType.Shop, null);
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, "unk-after-shop");
                        pm = ep.VOn.GetPubRun(0, PubRunC.UnkProbMonster);
                        ps = ep.VOn.GetPubRun(0, PubRunC.UnkProbShop);
                        pev = ep.VOn.GetPubRun(0, PubRunC.UnkProbEvent);
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, "unk-after-shop", ctx => ScenarioTools.JumpToRoom(ctx, RoomType.Shop),
                    character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 40 }, stopWhen: _ => done);
                Check(done && pm == 1000 && ps == 0 && pev == 8800, $"unk-after-shop: want (1000,0,8800), got ({pm},{ps},{pev})");
                unkFacts.Add(new { tag = "after_shop", pm, ps, pev });
            }
            facts["item6_unknown_probs"] = unkFacts;
        }

        // ---- 7. Stolen card (SwipePower) enchantment amount: Sharp 1 vs Sharp 3 ----
        {
            byte[]? off1 = null, off3 = null, on1 = null, on3 = null;
            int amt1 = -1, amt3 = -1;
            foreach (int sharpAmt in new[] { 1, 3 })
            {
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Combat) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, $"swipe-sharp{sharpAmt}");
                        // STRUCT_REF (table 20) untouched between OFF and ON!
                        Check(ep.VOff.StructRefRows == ep.VOn.StructRefRows, $"swipe-sharp{sharpAmt}: STRUCT_REF count changed");
                        int r = Enumerable.Range(0, ep.VOn.PubCardMetaRows)
                            .FirstOrDefault(i => ep.VOn.GetPubCardMeta(i, PubCardMetaC.Role) == PubCardMetaRole.PowerStolenCard, -1);
                        Check(r >= 0, $"swipe-sharp{sharpAmt}: missing PUB_CARD_META PowerStolenCard row");
                        if (r >= 0)
                        {
                            int gotAmt = ep.VOn.GetPubCardMeta(r, PubCardMetaC.EnchantAmount);
                            if (sharpAmt == 1) { amt1 = gotAmt; off1 = ep.Off; on1 = ep.On; }
                            else { amt3 = gotAmt; off3 = ep.Off; on3 = ep.On; }
                        }
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, $"swipe-sharp{sharpAmt}", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                    CombatState cs = ScenarioTools.CombatState(ctx);
                    Creature enemy = cs.Enemies.First();
                    CardModel card = cs.CreateCard(ScenarioTools.Card("STRIKE_SILENT"), ctx.LocalPlayer);
                    CardCmd.Enchant(ModelDb.Enchantment<Sharp>().ToMutable(), card, sharpAmt);
                    await ScenarioTools.ApplyPower(ctx, "SWIPE_POWER", 1, enemy);
                    await enemy.GetPower<SwipePower>()!.Steal(card);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 20 }, stopWhen: _ => done);
                Check(done, $"swipe-sharp{sharpAmt} did not capture");
            }
            Check(amt1 == 1 && amt3 == 3, $"swipe enchant amount: want 1 & 3, got {amt1} & {amt3}");
            if (off1 != null && off3 != null && on1 != null && on3 != null)
            {
                Check(EncodeChecker.SameIgnoringHostUs(off1, off3), "swipe: OFF frames (6939) must be identical for Sharp 1 vs 3");
                Check(!EncodeChecker.SameIgnoringHostUs(on1, on3), "swipe: ON frames (15131) MUST DIFFER for Sharp 1 vs 3");
            }
            facts["item7_swipe_enchant_amount"] = new { amt1, amt3 };
        }

        // ---- 8. Self-returning cards (Bolas, Bounce, ThrummingHatchet -> Table 24 PUB_CARD_ROW_EXTRA; ZERO CARDS row split!) ----
        {
            List<object> retFacts = new List<object>();
            foreach (string cardEntry in new[] { "BOLAS", "BOUNCE", "THRUMMING_HATCHET" })
            {
                int cid = l.Vocab.Id("card", cardEntry);
                int stage = 0;
                bool done = false;
                int offDiscardRows = -1, onDiscardRows = -1, onDiscardCount = -1, onRetCount = -1;
                IPolicy pol = new ScriptedPolicy(d =>
                {
                    if (d.Kind == DecisionKind.Combat && stage == 0)
                    {
                        int ix = d.Actions.FindIndex(a => a.Verb == Verb.PlayCard && a.Source.Card.Id.Entry == cardEntry);
                        if (ix >= 0) return ix;
                    }
                    return d.Actions.FindIndex(a => a.Verb == Verb.EndTurn) is int e && e >= 0 ? e : 0;
                });
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || done) return;
                        if (stage == 1)
                        {
                            EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(ep, $"ret-{cardEntry}");
                            int offR = -1, onR = -1;
                            offDiscardRows = 0;
                            for (int r = 0; r < ep.VOff.Rows[T.Cards]; r++)
                            {
                                if (ep.VOff.Get(T.Cards, r, CardC.Zone) == Zone.Discard && ep.VOff.Get(T.Cards, r, CardC.CardId) == cid)
                                {
                                    offDiscardRows++;
                                    offR = r;
                                }
                            }
                            onDiscardRows = 0;
                            for (int r = 0; r < ep.VOn.Rows[T.Cards]; r++)
                            {
                                if (ep.VOn.Get(T.Cards, r, CardC.Zone) == Zone.Discard && ep.VOn.Get(T.Cards, r, CardC.CardId) == cid)
                                {
                                    onDiscardRows++;
                                    onR = r;
                                    onDiscardCount = ep.VOn.Get(T.Cards, r, CardC.Count);
                                }
                            }
                            // ZERO row split: CARDS table must be 100% identical between OFF and ON!
                            Check(ep.VOff.Rows[T.Cards] == ep.VOn.Rows[T.Cards] && offDiscardRows == 1 && onDiscardRows == 1 && onDiscardCount == 2 && offR == onR,
                                $"ret-{cardEntry}: CARDS multiset must NOT split (want 1 row count=2), got offRows={offDiscardRows} onRows={onDiscardRows} count={onDiscardCount}");
                            // Table 24 PUB_CARD_ROW_EXTRA must bind to onR with ReturnsNextTurnCount == 1!
                            onRetCount = 0;
                            for (int er = 0; er < ep.VOn.PubCardRowExtraRows; er++)
                            {
                                if (ep.VOn.GetPubCardRowExtra(er, PubCardRowExtraC.OwnerCardRow) == onR
                                    && (ep.VOn.GetPubCardRowExtra(er, PubCardRowExtraC.Flags) & PubCardRowExtraFlag.HasReturnsNextTurn) != 0)
                                {
                                    onRetCount += ep.VOn.GetPubCardRowExtra(er, PubCardRowExtraC.ReturnsNextTurnCount);
                                }
                            }
                            Check(onRetCount == 1, $"ret-{cardEntry}: want PUB_CARD_ROW_EXTRA ReturnsNextTurnCount=1 on row {onR}, got {onRetCount}");
                            done = true;
                        }
                        stage++;
                    },
                };
                ScenarioRunner.Run(session, $"ret-{cardEntry}", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 3, 0);
                    await ScenarioTools.AddCard(ctx, cardEntry, PileType.Hand, 0);
                    await ScenarioTools.AddCard(ctx, cardEntry, PileType.Discard, 0); // identical unplayed copy in Discard
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: pol, observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12, MaxCombatTurns = 2 }, stopWhen: _ => done);
                Check(done, $"ret-{cardEntry} did not capture");
                retFacts.Add(new { cardEntry, offDiscardRows, onDiscardRows, onDiscardCount, onRetCount });
            }
            facts["item8_self_returning_cards_zero_split"] = retFacts;
        }

        // ---- 9. Next-turn passive enemy damage (PUB_FOE_PASSIVE; FOE.KILL & FOE.DMG_REACHABLE untouched!) ----
        {
            bool done = false;
            int foeReachOff = -1, foeReachOn = -1, foeFlagsOff = -1, foeFlagsOn = -1;
            int endPassive = -1, nextPassive = -1, pfFlags = -1;
            SnapObs obs = new SnapObs
            {
                On = (ctx, d) =>
                {
                    if (done || d.Kind != DecisionKind.Combat) return;
                    EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                    CheckClean(ep, "foe-passive-mercury");
                    var foesOff = ReadFoes(ep.Off);
                    var foesOn = ReadFoes(ep.On);
                    Check(foesOff.Count >= 1 && foesOn.Count == foesOff.Count, $"foe-passive: expected matching foes (off={foesOff.Count} on={foesOn.Count})");
                    if (foesOff.Count >= 1 && foesOn.Count == foesOff.Count)
                    {
                        foeReachOff = foesOff[0].dmgReachable;
                        foeReachOn = foesOn[0].dmgReachable;
                        foeFlagsOff = foesOff[0].flags;
                        foeFlagsOn = foesOn[0].flags;
                        Check(foeReachOff == 0 && foeReachOn == 0 && (foeFlagsOn & FoeFlag.Kill) == 0 && foeFlagsOff == foeFlagsOn,
                            $"foe-passive: FOE.DMG_REACHABLE / FOE.KILL must remain untouched (0 / !Kill), got off={foeReachOff}/{foeFlagsOff} on={foeReachOn}/{foeFlagsOn}");
                    }
                    Check(ep.VOn.PubFoePassiveRows == foesOn.Count, $"foe-passive: expected {foesOn.Count} PUB_FOE_PASSIVE rows, got {ep.VOn.PubFoePassiveRows}");
                    if (ep.VOn.PubFoePassiveRows >= 1)
                    {
                        endPassive = ep.VOn.GetPubFoePassive(0, PubFoePassiveC.EndTurnPassiveDmg);
                        nextPassive = ep.VOn.GetPubFoePassive(0, PubFoePassiveC.NextTurnStartDmg);
                        pfFlags = ep.VOn.GetPubFoePassive(0, PubFoePassiveC.Flags);
                        // ScreamingFlagon (empty hand -> 20 end-turn passive) + MercuryHourglass (3 next-turn start passive) + MrStruggles (Turn 1 -> next turn 2) = 5 next-turn!
                        // Enemy HP = 5 -> both EndTurnCanKill and NextTurnCanKill set!
                        Check(endPassive == 20 && nextPassive == 5
                              && (pfFlags & PubFoePassiveFlag.EndTurnCanKill) != 0
                              && (pfFlags & PubFoePassiveFlag.NextTurnCanKill) != 0,
                            $"foe-passive: want end=20 next=5 bothCanKill, got end={endPassive} next={nextPassive} flags=0x{pfFlags:X}");
                    }
                    done = true;
                },
            };
            ScenarioRunner.Run(session, "foe-passive", async ctx =>
            {
                await ScenarioTools.GiveRelic(ctx, "MERCURY_HOURGLASS");
                await ScenarioTools.GiveRelic(ctx, "MR_STRUGGLES");
                await ScenarioTools.GiveRelic(ctx, "SCREAMING_FLAGON");
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                ScenarioTools.CombatState(ctx).Enemies.First().SetCurrentHpInternal(5);
            }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                options: new EpisodeOptions { MaxPolicyDecisions = 12, MaxCombatTurns = 2 }, stopWhen: _ => done);
            Check(done, "foe-passive did not capture");
            facts["item9_foe_passive"] = new { foeReachOff, foeReachOn, foeFlagsOn, endPassive, nextPassive, pfFlags };
        }

        // ---- 10. Multi-run diff inventory across real Normal + Dread runs (795 & 6939 bases) ----
        // Verifies ZERO CARDS row splits and ZERO unexpected v1 diffs (ONLY RelicC.Flags bit 3 may differ in all 16 v1 tables!),
        // AND verifies that disabling the 3 independent truth switches makes TURN & FOE 100% identical to OFF.
        {
            int framesChecked = 0, unexpectedV1Diffs = 0, relicArmedFrames = 0, cardRowExtraFrames = 0, truthDiffFrames = 0, cardMetaFrames = 0, foePassiveFrames = 0, switchOffCalcDiffs = 0;
            foreach (var (ch, dread, baseF) in new[] { ("DEFECT", false, Flags6939), ("IRONCLAD", false, Flags6939), ("SILENT", true, Flags6939), ("SILENT", false, Flags795) })
            {
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        EncodedPair ep = EncodePair(l, ctx, d, baseF);
                        if (ep.Problems.Count > 0 || ep.SideEffect || ep.ExactMismatch)
                        {
                            Check(false, $"inventory {ch} dread={dread}: probs={ep.Problems.Count} side={ep.SideEffect} exact={ep.ExactMismatch}");
                            return;
                        }
                        framesChecked++;
                        // Compare every v1 table between OFF and ON: ONLY RelicC.Flags bit 3 may differ (ZERO CARDS splits!)
                        bool anyUnexpected = false;
                        for (int t = 0; t < SchemaV1.NTables; t++)
                        {
                            if (ep.VOff.Rows[t] != ep.VOn.Rows[t])
                            {
                                anyUnexpected = true;
                                continue;
                            }
                            int nc = SchemaV1.NCols[t];
                            for (int r = 0; r < ep.VOff.Rows[t]; r++)
                            {
                                for (int c = 0; c < nc; c++)
                                {
                                    int a = ep.VOff.Get(t, r, c);
                                    int b = ep.VOn.Get(t, r, c);
                                    if (a == b) continue;
                                    if (t == T.Relics && c == RelicC.Flags && (a ^ b) == RelicFlag.TriggerArmed)
                                    {
                                        relicArmedFrames++;
                                    }
                                    else
                                    {
                                        anyUnexpected = true;
                                    }
                                }
                            }
                        }
                        // STRUCT_REF (table 20) must be 100% identical between OFF and ON
                        if (ep.VOff.HasStructRef)
                        {
                            if (ep.VOff.StructRefRows != ep.VOn.StructRefRows) anyUnexpected = true;
                            else
                            {
                                for (int r = 0; r < ep.VOff.StructRefRows; r++)
                                    for (int c = 0; c < SchemaX1.StructRefNCols; c++)
                                        if (ep.VOff.GetStructRef(r, c) != ep.VOn.GetStructRef(r, c)) anyUnexpected = true;
                            }
                        }
                        var tOff = ReadTurnFull(ep.Off);
                        var tOn = ReadTurnFull(ep.On);
                        if (tOff != tOn)
                        {
                            truthDiffFrames++;
                            // Verify disabling all independent Calc truth switches restores 100% TURN/FOE parity with OFF
                            ObsEncoder ePure = ObsRuntime.NewEncoder(l);
                            ePure.Options = EncoderOptions.FromResetFlags(baseF | ResetFlag.PublicInputsV2, 0, -1);
                            ePure.Options.FixDisintegrationCalc = false;
                            ePure.Options.FixPoisonDoomPhase = false;
                            ePure.Options.FixAdroitBlock = false;
                            ePure.Options.FixBowlerHatOrder = false;
                            ePure.Options.FixDupPotionCalc = false;
                            ePure.Options.FixThornsTruncCalc = false;
                            ePure.Options.FixWuppyCalc = false;
                            ePure.Options.FixDefectOrbsCalc = false;
                            ePure.EncodeDecision(d, 1, 0, 0);
                            if (ReadTurnFull(ePure.Payload.ToArray()) != tOff)
                            {
                                switchOffCalcDiffs++;
                            }
                        }
                        if (ep.VOn.PubCardMetaRows > 0) cardMetaFrames++;
                        if (ep.VOn.PubFoePassiveRows > 0) foePassiveFrames++;
                        if (ep.VOn.PubCardRowExtraRows > 0) cardRowExtraFrames++;
                        if (anyUnexpected) unexpectedV1Diffs++;
                    },
                };
                EpisodeSpec spec = new EpisodeSpec { Seed = HostSession.SeedFromLabel($"PUBV2:{ch}:{dread}:{baseF}"), Characters = new[] { ch }, Ascension = 10, Dread = dread };
                EpisodeResult r = session.RunEpisode(spec, new RandomLegalPolicy(1129UL), new EpisodeOptions { MaxPolicyDecisions = 80, MaxCombatTurns = 12 }, obs);
                Check(r.Abort == null, $"inventory run {ch} dread={dread} aborted: {r.Abort?.Message}");
            }
            Check(framesChecked >= 80 && unexpectedV1Diffs == 0 && switchOffCalcDiffs == 0,
                $"inventory: frames={framesChecked} unexpectedV1Diffs={unexpectedV1Diffs} switchOffCalcDiffs={switchOffCalcDiffs}");
            facts["item10_diff_inventory"] = new { framesChecked, unexpectedV1Diffs, switchOffCalcDiffs, relicArmedFrames, cardRowExtraFrames, truthDiffFrames, cardMetaFrames, foePassiveFrames };
        }

        // ---- 11. MAD_SCIENCE (TinkerTimeType + TinkerTimeRider) in Table 24 PUB_CARD_ROW_EXTRA ----
        // (a) Twin-cultist hand scenario (Sapping vs Violence: OFF identical, ON binds exact variant to hand CARDS row)
        // (b) All 9 legal variants on Map Deck: OFF all identical, ON yields 9 distinct encodings
        // (c) Mixed multiset in Deck (Sapping + Violence): CARDS stays ONE row Count=2 (zero split!), Table 24 emits 2 variant rows!
        {
            int msCardId = l.Vocab.Id("card", "MAD_SCIENCE");
            byte[]? offSap = null, offVio = null, onSap = null, onVio = null;
            int gotTypeSap = -1, gotRiderSap = -1, gotTypeVio = -1, gotRiderVio = -1;
            foreach (var rider in new[] { TinkerTime.RiderEffect.Sapping, TinkerTime.RiderEffect.Violence })
            {
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Combat) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, $"madscience-hand-{rider}");
                        int handRow = -1;
                        for (int r = 0; r < ep.VOn.Rows[T.Cards]; r++)
                        {
                            if (ep.VOn.Get(T.Cards, r, CardC.Zone) == Zone.Hand && ep.VOn.Get(T.Cards, r, CardC.CardId) == msCardId)
                            {
                                handRow = r;
                                break;
                            }
                        }
                        Check(handRow >= 0, $"madscience-hand-{rider}: MAD_SCIENCE hand row not found");
                        int extraRow = -1;
                        for (int er = 0; er < ep.VOn.PubCardRowExtraRows; er++)
                        {
                            if (ep.VOn.GetPubCardRowExtra(er, PubCardRowExtraC.OwnerCardRow) == handRow)
                            {
                                extraRow = er;
                                break;
                            }
                        }
                        Check(extraRow >= 0, $"madscience-hand-{rider}: missing Table 24 row for hand row {handRow}");
                        if (extraRow >= 0)
                        {
                            int ct = ep.VOn.GetPubCardRowExtra(extraRow, PubCardRowExtraC.MadScienceCardType);
                            int rd = ep.VOn.GetPubCardRowExtra(extraRow, PubCardRowExtraC.MadScienceRider);
                            int vc = ep.VOn.GetPubCardRowExtra(extraRow, PubCardRowExtraC.VariantCount);
                            int fl = ep.VOn.GetPubCardRowExtra(extraRow, PubCardRowExtraC.Flags);
                            Check(ct == (int)CardType.Attack && rd == (int)rider && vc == 1 && fl == PubCardRowExtraFlag.IsMadScience,
                                $"madscience-hand-{rider}: want (1,{(int)rider},1,1), got ({ct},{rd},{vc},{fl})");
                            if (rider == TinkerTime.RiderEffect.Sapping)
                            {
                                offSap = ep.Off; onSap = ep.On; gotTypeSap = ct; gotRiderSap = rd;
                            }
                            else
                            {
                                offVio = ep.Off; onVio = ep.On; gotTypeVio = ct; gotRiderVio = rd;
                            }
                        }
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, $"madscience-hand-{rider}", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 1, 0);
                    ctx.LocalPlayer.Creature.SetCurrentHpInternal(12);
                    CombatState cs = ScenarioTools.CombatState(ctx);
                    if (cs.Enemies.Count >= 2)
                    {
                        cs.Enemies[0].SetCurrentHpInternal(40);
                        cs.Enemies[1].SetCurrentHpInternal(20);
                    }
                    MadScience ms = cs.CreateCard<MadScience>(ctx.LocalPlayer);
                    ms.TinkerTimeType = CardType.Attack;
                    ms.TinkerTimeRider = rider;
                    await CardPileCmd.Add(ms, PileType.Hand);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12 }, stopWhen: _ => done);
                Check(done, $"madscience-hand-{rider} did not capture");
            }
            if (offSap != null && offVio != null && onSap != null && onVio != null)
            {
                Check(EncodeChecker.SameIgnoringHostUs(offSap, offVio), "madscience-hand: OFF frames must be identical for Sapping vs Violence");
                Check(!EncodeChecker.SameIgnoringHostUs(onSap, onVio), "madscience-hand: ON frames MUST DIFFER for Sapping vs Violence");
            }

            // (b) All 9 legal TinkerTime variants in Map Deck + (c) mixed multiset count preservation
            var all9 = new (CardType ct, TinkerTime.RiderEffect rd)[]
            {
                (CardType.Attack, TinkerTime.RiderEffect.Sapping),
                (CardType.Attack, TinkerTime.RiderEffect.Violence),
                (CardType.Attack, TinkerTime.RiderEffect.Choking),
                (CardType.Skill, TinkerTime.RiderEffect.Energized),
                (CardType.Skill, TinkerTime.RiderEffect.Wisdom),
                (CardType.Skill, TinkerTime.RiderEffect.Chaos),
                (CardType.Power, TinkerTime.RiderEffect.Expertise),
                (CardType.Power, TinkerTime.RiderEffect.Curious),
                (CardType.Power, TinkerTime.RiderEffect.Improvement),
            };
            HashSet<(int, int)> seenPairs = new HashSet<(int, int)>();
            byte[]? firstMapOff = null;
            int mixedDeckCardRows = -1, mixedDeckCount = -1, mixedExtraRows = -1;
            foreach (var (ct, rd) in all9)
            {
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Map) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, $"madscience-map-{ct}-{rd}");
                        if (firstMapOff == null) firstMapOff = ep.Off;
                        else Check(EncodeChecker.SameIgnoringHostUs(firstMapOff, ep.Off), $"madscience-map-{ct}-{rd}: OFF frames should match across variants");
                        for (int er = 0; er < ep.VOn.PubCardRowExtraRows; er++)
                        {
                            if ((ep.VOn.GetPubCardRowExtra(er, PubCardRowExtraC.Flags) & PubCardRowExtraFlag.IsMadScience) != 0)
                            {
                                seenPairs.Add((ep.VOn.GetPubCardRowExtra(er, PubCardRowExtraC.MadScienceCardType),
                                    ep.VOn.GetPubCardRowExtra(er, PubCardRowExtraC.MadScienceRider)));
                            }
                        }
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, $"madscience-map-{ct}-{rd}", async ctx =>
                {
                    MadScience ms = ctx.Run.CreateCard<MadScience>(ctx.LocalPlayer);
                    ms.TinkerTimeType = ct;
                    ms.TinkerTimeRider = rd;
                    await CardPileCmd.Add(ms, PileType.Deck);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 20 }, stopWhen: _ => done);
                Check(done, $"madscience-map-{ct}-{rd} did not capture");
            }
            Check(seenPairs.Count == 9, $"madscience-map: expected 9 distinct (CardType,Rider) encodings, got {seenPairs.Count}");

            // (c) Mixed multiset: 2 different MAD_SCIENCE variants in Deck -> 1 CARDS row (Count=2), 2 Table 24 rows!
            {
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Map) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, "madscience-mixed-deck");
                        mixedDeckCardRows = 0;
                        int ownerR = -1;
                        for (int r = 0; r < ep.VOn.Rows[T.Cards]; r++)
                        {
                            if (ep.VOn.Get(T.Cards, r, CardC.Zone) == Zone.Deck && ep.VOn.Get(T.Cards, r, CardC.CardId) == msCardId)
                            {
                                mixedDeckCardRows++;
                                ownerR = r;
                                mixedDeckCount = ep.VOn.Get(T.Cards, r, CardC.Count);
                            }
                        }
                        mixedExtraRows = 0;
                        for (int er = 0; er < ep.VOn.PubCardRowExtraRows; er++)
                        {
                            if (ep.VOn.GetPubCardRowExtra(er, PubCardRowExtraC.OwnerCardRow) == ownerR)
                            {
                                mixedExtraRows++;
                            }
                        }
                        Check(ep.VOff.Rows[T.Cards] == ep.VOn.Rows[T.Cards] && mixedDeckCardRows == 1 && mixedDeckCount == 2 && mixedExtraRows == 2,
                            $"madscience-mixed: want 1 CARDS row count=2 + 2 Table 24 rows, got rows={mixedDeckCardRows} cnt={mixedDeckCount} extra={mixedExtraRows}");
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, "madscience-mixed-deck", async ctx =>
                {
                    MadScience ms1 = ctx.Run.CreateCard<MadScience>(ctx.LocalPlayer);
                    ms1.TinkerTimeType = CardType.Attack;
                    ms1.TinkerTimeRider = TinkerTime.RiderEffect.Sapping;
                    await CardPileCmd.Add(ms1, PileType.Deck);
                    MadScience ms2 = ctx.Run.CreateCard<MadScience>(ctx.LocalPlayer);
                    ms2.TinkerTimeType = CardType.Attack;
                    ms2.TinkerTimeRider = TinkerTime.RiderEffect.Violence;
                    await CardPileCmd.Add(ms2, PileType.Deck);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 20 }, stopWhen: _ => done);
                Check(done, "madscience-mixed-deck did not capture");
            }
            facts["item11_mad_science"] = new { gotTypeSap, gotRiderSap, gotTypeVio, gotRiderVio, mapDistinct = seenPairs.Count, mixedDeckCardRows, mixedDeckCount, mixedExtraRows };
        }

        // ---- 12. Poison vs Doom death-phase ordering (Truth Fix #2) + independent switch ----
        // 1 HP player vs single attacking enemy (45 HP):
        //   - Poison 45 -> dies BEFORE enemy acts: ON TURN incoming=0, loss=0, lethal=false, Table 23 DiesBeforeEnemyActsNow=1; survives combat at 1 HP!
        //   - Doom 45   -> dies AFTER enemy acts:  ON TURN incoming>0, lethal=true,  Table 23 DiesAfterEnemyActsNow=1;  dies (Loss)!
        //   - Plain     -> survives enemy turn:    ON TURN incoming>0, lethal=true,  FOE.KILL=0, Table 23 phase bits=0;  dies (Loss)!
        {
            List<object> phaseFacts = new List<object>();
            foreach (string arm in new[] { "poison", "doom", "plain" })
            {
                bool snapped = false;
                int incOff = -1, incOn = -1, lossOn = -1, foeIncOn = -1, pfFlags = -1;
                bool lethalOff = false, lethalOn = false, foeKillOn = false, switchOffMatchesOff = false;
                int finalHp = -1;
                bool survivedCombat = false;
                string outcome = "";
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (snapped && d.Kind != DecisionKind.Combat && ctx.LocalPlayer.Creature.IsAlive)
                        {
                            finalHp = ctx.LocalPlayer.Creature.CurrentHp;
                            survivedCombat = true;
                        }
                        if (snapped || d.Kind != DecisionKind.Combat) return;
                        CombatState cs = ScenarioTools.CombatState(ctx);
                        // Wait until enemy is actually intending to attack
                        var foesProbe = ReadFoesFull(EncodePair(l, ctx, d, Flags6939).Off);
                        if (foesProbe.Count == 0 || foesProbe.All(f => f.incomingFrom == 0)) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, $"phase-{arm}");
                        var tOff = ReadTurnFull(ep.Off);
                        var tOn = ReadTurnFull(ep.On);
                        var fOn = ReadFoesFull(ep.On);
                        incOff = tOff.incoming;
                        lethalOff = (tOff.flags & TurnFlag.LethalNow) != 0;
                        incOn = tOn.incoming;
                        lossOn = tOn.hpLossNow;
                        lethalOn = (tOn.flags & TurnFlag.LethalNow) != 0;
                        foeIncOn = fOn[0].incomingFrom;
                        foeKillOn = (fOn[0].flags & FoeFlag.Kill) != 0;
                        pfFlags = ep.VOn.GetPubFoePassive(0, PubFoePassiveC.Flags);

                        // Independent switch check: FixPoisonDoomPhase=false must restore OFF TURN!
                        ObsEncoder eSw = ObsRuntime.NewEncoder(l);
                        eSw.Options = EncoderOptions.FromResetFlags(Flags6939 | ResetFlag.PublicInputsV2, 0, -1);
                        eSw.Options.FixPoisonDoomPhase = false;
                        eSw.EncodeDecision(d, 1, 0, 0);
                        switchOffMatchesOff = ReadTurnFull(eSw.Payload.ToArray()) == tOff;
                        snapped = true;
                    },
                    OnTerm = (ctx, res) =>
                    {
                        finalHp = ctx.LocalPlayer.Creature.CurrentHp;
                        if (ctx.LocalPlayer.Creature.IsAlive && (!CombatManager.Instance.IsInProgress || CombatManager.Instance.IsOverOrEnding))
                        {
                            survivedCombat = true;
                        }
                        outcome = res.Outcome.ToString();
                    },
                };
                EpisodeResult er = ScenarioRunner.Run(session, $"phase-{arm}", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_NORMAL");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 0, 0);
                    ctx.LocalPlayer.Creature.SetCurrentHpInternal(1);
                    CombatState cs = ScenarioTools.CombatState(ctx);
                    // Keep only 1 living enemy at 45 HP
                    for (int i = 1; i < cs.Enemies.Count; i++)
                    {
                        await CreatureCmd.Kill(cs.Enemies[i]);
                    }
                    Creature foe = cs.Enemies[0];
                    foe.SetCurrentHpInternal(45);
                    if (arm == "poison") await ScenarioTools.ApplyPower(ctx, "POISON_POWER", 45, foe);
                    else if (arm == "doom") await ScenarioTools.ApplyPower(ctx, "DOOM_POWER", 45, foe);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new EndTurnPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 8, MaxCombatTurns = 2 },
                    stopWhen: ctx => snapped && (ctx.LocalPlayer.Creature.IsDead || survivedCombat));
                Check(snapped && incOff > 0 && lethalOff && switchOffMatchesOff,
                    $"phase-{arm}: snapped={snapped} incOff={incOff} lethalOff={lethalOff} swOff={switchOffMatchesOff}");
                if (arm == "poison")
                {
                    Check(incOn == 0 && lossOn == 0 && !lethalOn && foeIncOn == 0 && foeKillOn
                          && (pfFlags & PubFoePassiveFlag.DiesBeforeEnemyActsNow) != 0
                          && (pfFlags & PubFoePassiveFlag.DiesAfterEnemyActsNow) == 0
                          && survivedCombat && finalHp == 1 && er.Outcome != EpisodeOutcome.Loss,
                        $"phase-poison failed: incOn={incOn} lossOn={lossOn} lethalOn={lethalOn} pf=0x{pfFlags:X} surv={survivedCombat} hp={finalHp} out={er.Outcome}");
                }
                else if (arm == "doom")
                {
                    Check(incOn == incOff && lossOn >= 1 && lethalOn && foeIncOn == incOff && foeKillOn
                          && (pfFlags & PubFoePassiveFlag.DiesBeforeEnemyActsNow) == 0
                          && (pfFlags & PubFoePassiveFlag.DiesAfterEnemyActsNow) != 0
                          && er.Outcome == EpisodeOutcome.Loss,
                        $"phase-doom failed: incOn={incOn}/{incOff} lethalOn={lethalOn} pf=0x{pfFlags:X} out={er.Outcome}");
                }
                else
                {
                    Check(incOn == incOff && lethalOn && !foeKillOn
                          && (pfFlags & (PubFoePassiveFlag.DiesBeforeEnemyActsNow | PubFoePassiveFlag.DiesAfterEnemyActsNow)) == 0
                          && er.Outcome == EpisodeOutcome.Loss,
                        $"phase-plain failed: incOn={incOn}/{incOff} lethalOn={lethalOn} kill={foeKillOn} pf=0x{pfFlags:X} out={er.Outcome}");
                }
                phaseFacts.Add(new { arm, incOff, incOn, lossOn, lethalOff, lethalOn, foeKillOn, pfFlags, switchOffMatchesOff, survivedCombat, finalHp, outcome = er.Outcome.ToString() });
            }
            facts["item12_poison_vs_doom_phase"] = phaseFacts;
        }

        // ---- 13. ADROIT enchantment standalone block hook (Truth Fix #3) + independent switch ----
        // Defend (5) + Adroit (3) across Dex +2 / 0 / -2 -> real block & BlockReachable = 12 / 8 / 4 (OFF was 10 / 8 / 6)!
        {
            List<object> adroitFacts = new List<object>();
            foreach (var (dex, wantOff, wantOn) in new[] { (2, 10, 12), (0, 8, 8), (-2, 6, 4) })
            {
                bool snapped = false, played = false;
                int blkOff = -1, blkOn = -1, blkSwOff = -1, actualBlk = -1;
                IPolicy pol = new ScriptedPolicy(d =>
                {
                    if (d.Kind == DecisionKind.Combat && !played)
                    {
                        int ix = d.Actions.FindIndex(a => a.Verb == Verb.PlayCard && a.Source.Card.Id.Entry == "DEFEND_SILENT");
                        if (ix >= 0) return ix;
                    }
                    return d.Actions.FindIndex(a => a.Verb == Verb.EndTurn) is int e && e >= 0 ? e : 0;
                });
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat) return;
                        if (!snapped)
                        {
                            EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(ep, $"adroit-dex{dex}");
                            blkOff = ReadTurnFull(ep.Off).blockReachable;
                            blkOn = ReadTurnFull(ep.On).blockReachable;
                            ObsEncoder eSw = ObsRuntime.NewEncoder(l);
                            eSw.Options = EncoderOptions.FromResetFlags(Flags6939 | ResetFlag.PublicInputsV2, 0, -1);
                            eSw.Options.FixAdroitBlock = false;
                            eSw.EncodeDecision(d, 1, 0, 0);
                            blkSwOff = ReadTurnFull(eSw.Payload.ToArray()).blockReachable;
                            snapped = true;
                        }
                        else if (!played)
                        {
                            actualBlk = ctx.LocalPlayer.Creature.Block;
                            played = true;
                        }
                    },
                };
                ScenarioRunner.Run(session, $"adroit-dex{dex}", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 1, 0);
                    if (dex != 0) await ScenarioTools.ApplyPower(ctx, "DEXTERITY_POWER", dex, ctx.LocalPlayer.Creature);
                    CombatState cs = ScenarioTools.CombatState(ctx);
                    CardModel def = cs.CreateCard(ScenarioTools.Card("DEFEND_SILENT"), ctx.LocalPlayer);
                    CardCmd.Enchant(ModelDb.Enchantment<Adroit>().ToMutable(), def, 3);
                    await CardPileCmd.Add(def, PileType.Hand);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: pol, observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 8, MaxCombatTurns = 2 }, stopWhen: _ => played);
                Check(snapped && played && blkOff == wantOff && blkOn == wantOn && blkSwOff == wantOff && actualBlk == wantOn,
                    $"adroit dex={dex}: want off={wantOff} on={wantOn} actual={wantOn}, got off={blkOff} on={blkOn} swOff={blkSwOff} actual={actualBlk}");
                adroitFacts.Add(new { dex, blkOff, blkOn, blkSwOff, actualBlk });
            }
            facts["item13_adroit_block_hook"] = adroitFacts;
        }

        // ---- 14. Disintegration independent switch check ----
        {
            bool done = false;
            bool swOffMatchesOff = false;
            SnapObs obs = new SnapObs
            {
                On = (ctx, d) =>
                {
                    if (done || d.Kind != DecisionKind.Combat) return;
                    EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                    var tOff = ReadTurnFull(ep.Off);
                    var tOn = ReadTurnFull(ep.On);
                    ObsEncoder eSw = ObsRuntime.NewEncoder(l);
                    eSw.Options = EncoderOptions.FromResetFlags(Flags6939 | ResetFlag.PublicInputsV2, 0, -1);
                    eSw.Options.FixDisintegrationCalc = false;
                    eSw.EncodeDecision(d, 1, 0, 0);
                    swOffMatchesOff = ReadTurnFull(eSw.Payload.ToArray()) == tOff && tOn.endDmg == tOff.endDmg + 6;
                    done = true;
                },
            };
            ScenarioRunner.Run(session, "disint-switch", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "DISINTEGRATION_POWER", 6, ctx.LocalPlayer.Creature);
            }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                options: new EpisodeOptions { MaxPolicyDecisions = 8 }, stopWhen: _ => done);
            Check(done && swOffMatchesOff, $"disint-switch failed: done={done} swOff={swOffMatchesOff}");
            facts["item14_disintegration_switch"] = new { swOffMatchesOff };
        }

        // ---- 15. Fool StuckArrows binding (2/1 vs 1/2 with identical HitCounter countdown) ----
        {
            byte[]? offA = null, offB = null, onA = null, onB = null;
            int[]? stuckA = null, stuckB = null;
            foreach (var (tag, leftN, rightN) in new[] { ("left2_right1", 2, 1), ("left1_right2", 1, 2) })
            {
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Combat) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, $"fool-arrows-{tag}");
                        Check(ep.VOn.PubFoePassiveRows == 2, $"fool-arrows-{tag}: want 2 PUB_FOE_PASSIVE rows, got {ep.VOn.PubFoePassiveRows}");
                        int[] st = new int[ep.VOn.PubFoePassiveRows];
                        for (int r = 0; r < st.Length; r++)
                        {
                            st[r] = ep.VOn.GetPubFoePassive(r, PubFoePassiveC.StuckArrows);
                        }
                        if (tag == "left2_right1") { offA = ep.Off; onA = ep.On; stuckA = st; }
                        else { offB = ep.Off; onB = ep.On; stuckB = st; }
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, $"fool-arrows-{tag}", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                    await ClearHandAsync(ctx);
                    CombatState cs = ScenarioTools.CombatState(ctx);
                    Player p = ctx.LocalPlayer;
                    while (ArrowCmd.GetAvailableArrowCount(p) < leftN + rightN)
                    {
                        ArrowCmd.GainArrowSlot(p);
                    }
                    var dummyCtx = new MegaCrit.Sts2.Core.GameActions.Multiplayer.ThrowingPlayerChoiceContext();
                    for (int i = 0; i < leftN; i++)
                    {
                        await ArrowCmd.ShootArrowAtTarget(cs.Enemies[0], p, dummyCtx, null);
                    }
                    for (int i = 0; i < rightN; i++)
                    {
                        await ArrowCmd.ShootArrowAtTarget(cs.Enemies[1], p, dummyCtx, null);
                    }
                }, character: "FOOL", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12 }, stopWhen: _ => done);
                Check(done, $"fool-arrows-{tag} did not capture");
            }
            Check(stuckA != null && stuckB != null && stuckA.Length == 2 && stuckB.Length == 2
                  && stuckA[0] == 2 && stuckA[1] == 1 && stuckB[0] == 1 && stuckB[1] == 2,
                $"fool-arrows: want [2,1] vs [1,2], got [{string.Join(",", stuckA ?? Array.Empty<int>())}] vs [{string.Join(",", stuckB ?? Array.Empty<int>())}]");
            if (offA != null && offB != null && onA != null && onB != null)
            {
                Check(EncodeChecker.SameIgnoringHostUs(offA, offB), "fool-arrows: OFF frames must be identical for 2/1 vs 1/2");
                Check(!EncodeChecker.SameIgnoringHostUs(onA, onB), "fool-arrows: ON frames MUST DIFFER for 2/1 vs 1/2");
            }
            facts["item15_fool_stuck_arrows"] = new { stuckA, stuckB };
        }

        // ---- 16. BOWLER_HAT + Gold reward claim order (140g vs 132g; Anchor control auto-claims 132g) ----
        {
            int RunRewardArm(string relicId, bool deferOn, bool pickRelicFirst, out bool policySawGoldAndRelic, out long autoGoldCnt)
            {
                bool sawBoth = false;
                int finalGold = -1;
                bool done = false;
                IPolicy pol = new ScriptedPolicy(d =>
                {
                    if (d.Kind == DecisionKind.Reward)
                    {
                        int relIx = d.Actions.FindIndex(a => a.Source.Kind == RefKind.Reward && a.Source.Reward is RelicReward);
                        int gldIx = d.Actions.FindIndex(a => a.Source.Kind == RefKind.Reward && a.Source.Reward is GoldReward);
                        if (relIx >= 0 && gldIx >= 0) sawBoth = true;
                        if (pickRelicFirst && relIx >= 0) return relIx;
                        if (!pickRelicFirst && gldIx >= 0) return gldIx;
                        if (relIx >= 0) return relIx;
                        if (gldIx >= 0) return gldIx;
                        finalGold = d.Episode.LocalPlayer.Gold;
                        done = true;
                        int proc = d.Actions.FindIndex(a => a.Verb == Verb.Proceed);
                        return proc >= 0 ? proc : 0;
                    }
                    return 0;
                });
                EpisodeResult r = ScenarioRunner.Run(session, $"bowler-{relicId}-{deferOn}-{pickRelicFirst}", async ctx =>
                {
                    ScenarioTools.SetGold(ctx, 100);
                    Player p = ctx.LocalPlayer;
                    await RewardsCmd.OfferCustom(p, new List<Reward>
                    {
                        new GoldReward(32, p),
                        new RelicReward(ScenarioTools.Relic(relicId).ToMutable(), p),
                    });
                    finalGold = p.Gold;
                    done = true;
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: pol, observer: null,
                    options: new EpisodeOptions { AutoGold = true, DeferAutoGoldOnGoldRelic = deferOn, MaxPolicyDecisions = 20 }, stopWhen: _ => done);
                policySawGoldAndRelic = sawBoth;
                autoGoldCnt = r.Counters.AutoGold;
                return finalGold;
            }
            int gBowlerRelFirst = RunRewardArm("BOWLER_HAT", deferOn: true, pickRelicFirst: true, out bool sawBowler1, out long agBowler1);
            int gBowlerGldFirst = RunRewardArm("BOWLER_HAT", deferOn: true, pickRelicFirst: false, out bool sawBowler2, out _);
            int gBowlerOff = RunRewardArm("BOWLER_HAT", deferOn: false, pickRelicFirst: true, out bool sawBowlerOff, out long agBowlerOff);
            int gAnchor = RunRewardArm("ANCHOR", deferOn: true, pickRelicFirst: true, out bool sawAnchor, out long agAnchor);
            Check(sawBowler1 && gBowlerRelFirst == 140 && agBowler1 >= 1, $"bowler hat first: saw={sawBowler1} gold={gBowlerRelFirst} ag={agBowler1}");
            Check(sawBowler2 && gBowlerGldFirst == 132, $"bowler gold first: saw={sawBowler2} gold={gBowlerGldFirst}");
            Check(!sawBowlerOff && gBowlerOff == 132 && agBowlerOff >= 1, $"bowler defer OFF: saw={sawBowlerOff} gold={gBowlerOff}");
            Check(!sawAnchor && gAnchor == 132 && agAnchor >= 1, $"anchor control: saw={sawAnchor} gold={gAnchor} ag={agAnchor}");
            facts["item16_bowler_hat_order"] = new { gBowlerRelFirst, gBowlerGldFirst, gBowlerOff, gAnchor, sawBowler1, sawAnchor };
        }

        // ---- 17. FixDupPotionCalc (DuplicationPower: 1 Defend 5->10, 1 Strike 6->12, 2 Strikes -> 18) ----
        {
            List<object> dupFacts = new List<object>();
            // Arm A: 4 HP, 13 incoming (Nibbits weak), 1 Defend -> OFF block=5/lossMin=8/lethal, ON block=10/lossMin=3/non-lethal
            {
                bool done = false;
                EncodedPair? cap = null;
                bool swOffOk = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Combat) return;
                        cap = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(cap, "dup-defend");
                        ObsEncoder eSw = ObsRuntime.NewEncoder(l);
                        eSw.Options = EncoderOptions.FromResetFlags(Flags6939 | ResetFlag.PublicInputsV2, 0, -1);
                        eSw.Options.FixDupPotionCalc = false;
                        eSw.EncodeDecision(d, 1, 0, 0);
                        swOffOk = ReadTurnFull(eSw.Payload.ToArray()) == ReadTurnFull(cap.Off);
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, "dup-defend", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 1, 0);
                    ScenarioTools.SetHp(ctx, 4);
                    await ScenarioTools.ApplyPower(ctx, "DUPLICATION_POWER", 1, ctx.LocalPlayer.Creature);
                    await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 8 }, stopWhen: _ => done);
                Check(done && cap != null && swOffOk, $"dup-defend capture/switch failed: done={done} swOff={swOffOk}");
                if (cap != null)
                {
                    var tOff = ReadTurnFull(cap.Off);
                    var tOn = ReadTurnFull(cap.On);
                    Check(tOff.blockReachable == 5 && tOn.blockReachable == 10 && tOn.hpLossMin < tOff.hpLossMin,
                        $"dup-defend: off blk={tOff.blockReachable} lossMin={tOff.hpLossMin}, on blk={tOn.blockReachable} lossMin={tOn.hpLossMin}");
                    dupFacts.Add(new { arm = "defend1", offBlk = tOff.blockReachable, onBlk = tOn.blockReachable, offLossMin = tOff.hpLossMin, onLossMin = tOn.hpLossMin, swOffOk });
                }
            }
            // Arms B & C: 1 Strike (12 HP -> 6 vs 12) and 2 Strikes (18 HP -> 12 vs 18, NOT 24!)
            foreach (var (arm, nStrikes, ehp, wantOff, wantOn) in new[] { ("strike1", 1, 12, 6, 12), ("strike2", 2, 18, 12, 18) })
            {
                bool done = false;
                EncodedPair? cap = null;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Combat) return;
                        cap = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(cap, "dup-" + arm);
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, "dup-" + arm, async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, nStrikes, 0);
                    ScenarioTools.CombatState(ctx).Enemies[0].SetCurrentHpInternal(ehp);
                    await ScenarioTools.ApplyPower(ctx, "DUPLICATION_POWER", 1, ctx.LocalPlayer.Creature);
                    for (int k = 0; k < nStrikes; k++) await ScenarioTools.AddCard(ctx, "STRIKE_SILENT", PileType.Hand);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 8 }, stopWhen: _ => done);
                Check(done && cap != null, $"dup-{arm} capture failed");
                if (cap != null)
                {
                    var fOff = ReadFoesFull(cap.Off);
                    var fOn = ReadFoesFull(cap.On);
                    Check(fOff[0].dmgReachable == wantOff && (fOff[0].flags & FoeFlag.Kill) == 0
                          && fOn[0].dmgReachable == wantOn && (fOn[0].flags & FoeFlag.Kill) != 0,
                        $"dup-{arm}: off dmg={fOff[0].dmgReachable} kill={(fOff[0].flags & FoeFlag.Kill) != 0}, on dmg={fOn[0].dmgReachable} kill={(fOn[0].flags & FoeFlag.Kill) != 0}");
                    dupFacts.Add(new { arm, offDmg = fOff[0].dmgReachable, onDmg = fOn[0].dmgReachable, onKill = (fOn[0].flags & FoeFlag.Kill) != 0 });
                }
            }
            facts["item17_dup_potion_calc"] = dupFacts;
        }

        // ---- 18. FixThornsTruncCalc (Thorns 5x2->5, Reflect 5x2->0, GlassOrb+Explosive 0->3 lethal) ----
        {
            List<object> trFacts = new List<object>();
            // 18a. Thorns: 6 HP player, 0 blk, 3 Thorns vs 3 HP Mawler (5x2) -> OFF lossNow=10 lethal, ON lossNow=5 non-lethal, real combat survives at 1 HP!
            {
                EncodedPair? cap = null;
                bool swOffOk = false;
                int endHp = -1;
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done) return;
                        if (d.Kind == DecisionKind.Combat && cap == null)
                        {
                            cap = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(cap, "thorns-trunc");
                            ObsEncoder eSw = ObsRuntime.NewEncoder(l);
                            eSw.Options = EncoderOptions.FromResetFlags(Flags6939 | ResetFlag.PublicInputsV2, 0, -1);
                            eSw.Options.FixThornsTruncCalc = false;
                            eSw.EncodeDecision(d, 1, 0, 0);
                            swOffOk = ReadTurnFull(eSw.Payload.ToArray()) == ReadTurnFull(cap.Off);
                        }
                        else if (d.Kind != DecisionKind.Combat)
                        {
                            endHp = ctx.LocalPlayer.Creature.CurrentHp;
                            done = true;
                        }
                    },
                };
                ScenarioRunner.Run(session, "thorns-trunc", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "MAWLER_NORMAL");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 0, 0);
                    ScenarioTools.SetHp(ctx, 6);
                    ScenarioTools.CombatState(ctx).Enemies[0].SetCurrentHpInternal(3);
                    await ScenarioTools.ApplyPower(ctx, "THORNS_POWER", 3, ctx.LocalPlayer.Creature);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new EndTurnPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 20 }, stopWhen: _ => done);
                Check(done && cap != null && swOffOk && endHp == 1, $"thorns-trunc: done={done} swOff={swOffOk} endHp={endHp}");
                if (cap != null)
                {
                    var tOff = ReadTurnFull(cap.Off);
                    var tOn = ReadTurnFull(cap.On);
                    Check(tOff.hpLossNow == 10 && (tOff.flags & TurnFlag.LethalNow) != 0
                          && tOn.hpLossNow == 5 && (tOn.flags & TurnFlag.LethalNow) == 0,
                        $"thorns-trunc: off loss={tOff.hpLossNow} lethal={(tOff.flags & TurnFlag.LethalNow) != 0}, on loss={tOn.hpLossNow} lethal={(tOn.flags & TurnFlag.LethalNow) != 0}");
                    trFacts.Add(new { arm = "thorns", offLoss = tOff.hpLossNow, onLoss = tOn.hpLossNow, endHp, swOffOk });
                }
            }
            // 18b. Reflect: 5 HP player, 5 blk, 1 Reflect vs 5 HP Mawler (5x2) -> OFF lossNow=5 lethal, ON lossNow=0 non-lethal, real combat survives at 5 HP!
            {
                EncodedPair? cap = null;
                int endHp = -1;
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done) return;
                        if (d.Kind == DecisionKind.Combat && cap == null)
                        {
                            cap = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(cap, "reflect-trunc");
                        }
                        else if (d.Kind != DecisionKind.Combat)
                        {
                            endHp = ctx.LocalPlayer.Creature.CurrentHp;
                            done = true;
                        }
                    },
                };
                ScenarioRunner.Run(session, "reflect-trunc", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "MAWLER_NORMAL");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 0, 0);
                    ScenarioTools.SetHp(ctx, 5);
                    ScenarioTools.CombatState(ctx).Enemies[0].SetCurrentHpInternal(5);
                    await CreatureCmd.GainBlock(ctx.LocalPlayer.Creature, 5, ValueProp.Unpowered, null);
                    await ScenarioTools.ApplyPower(ctx, "REFLECT_POWER", 1, ctx.LocalPlayer.Creature);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new EndTurnPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 20 }, stopWhen: _ => done);
                Check(done && cap != null && endHp == 5, $"reflect-trunc: done={done} endHp={endHp}");
                if (cap != null)
                {
                    var tOff = ReadTurnFull(cap.Off);
                    var tOn = ReadTurnFull(cap.On);
                    Check(tOff.hpLossNow == 5 && (tOff.flags & TurnFlag.LethalNow) != 0
                          && tOn.hpLossNow == 0 && (tOn.flags & TurnFlag.LethalNow) == 0,
                        $"reflect-trunc: off loss={tOff.hpLossNow}, on loss={tOn.hpLossNow}");
                    trFacts.Add(new { arm = "reflect", offLoss = tOff.hpLossNow, onLoss = tOn.hpLossNow, endHp });
                }
            }
            // 18c. GlassOrb + ExplosivePower death burst: 3 HP player, GlassOrb kills 3 HP Explosive(3) cultist -> OFF loss=0, ON loss=3 lethal, real combat dies!
            {
                EncodedPair? cap = null;
                int finalHp = -1;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind == DecisionKind.Combat && cap == null)
                        {
                            cap = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(cap, "orb-explosive");
                        }
                    },
                    OnTerm = (ctx, _) => finalHp = ctx.LocalPlayer.Creature.CurrentHp,
                };
                EpisodeResult r = ScenarioRunner.Run(session, "orb-explosive", async ctx =>
                {
                    await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 0, 0);
                    Player p = ctx.LocalPlayer;
                    var dummyCtx = new MegaCrit.Sts2.Core.GameActions.Multiplayer.ThrowingPlayerChoiceContext();
                    while (p.PlayerCombatState!.OrbQueue.Orbs.Count > 0) await OrbCmd.EvokeNext(dummyCtx, p);
                    await OrbCmd.Channel<GlassOrb>(dummyCtx, p);
                    CombatState cs = ScenarioTools.CombatState(ctx);
                    cs.Enemies[0].SetCurrentHpInternal(3);
                    cs.Enemies[1].SetCurrentHpInternal(30);
                    ScenarioTools.SetHp(ctx, 3);
                    await ScenarioTools.ApplyPower(ctx, "EXPLOSIVE_POWER", 3, cs.Enemies[0]);
                }, character: "DEFECT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new EndTurnPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12, MaxCombatTurns = 3 });
                Check(cap != null && r.Outcome == EpisodeOutcome.Loss && finalHp == 0, $"orb-explosive: outcome={r.Outcome} finalHp={finalHp}");
                if (cap != null)
                {
                    var tOff = ReadTurnFull(cap.Off);
                    var tOn = ReadTurnFull(cap.On);
                    Check(tOff.hpLossNow == 0 && (tOff.flags & TurnFlag.LethalNow) == 0
                          && tOn.hpLossNow == 3 && (tOn.flags & TurnFlag.LethalNow) != 0,
                        $"orb-explosive: off loss={tOff.hpLossNow}, on loss={tOn.hpLossNow}");
                    trFacts.Add(new { arm = "orb_explosive", offLoss = tOff.hpLossNow, onLoss = tOn.hpLossNow, finalHp });
                }
            }
            facts["item18_thorns_reflect_explosive"] = trFacts;
        }

        // ---- 19. FixWuppyCalc (WuppysLoyalty pre-block redirect: 13 HP + 1 HP Wuppy vs 13 -> 1 HP; 6 HP + 5 HP Wuppy vs 5x2 -> 1 HP) ----
        {
            List<object> wFacts = new List<object>();
            foreach (var (arm, enc, pHp, wHp, wantOffLoss, wantOnLoss) in new[]
            {
                ("single13", "NIBBITS_WEAK", 13, 1, 13, 12),
                ("multi5x2", "MAWLER_NORMAL", 6, 5, 10, 5),
            })
            {
                EncodedPair? cap = null;
                bool swOffOk = false;
                int turn2Hp = -1;
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.Combat) return;
                        if (cap == null)
                        {
                            cap = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(cap, "wuppy-" + arm);
                            ObsEncoder eSw = ObsRuntime.NewEncoder(l);
                            eSw.Options = EncoderOptions.FromResetFlags(Flags6939 | ResetFlag.PublicInputsV2, 0, -1);
                            eSw.Options.FixWuppyCalc = false;
                            eSw.EncodeDecision(d, 1, 0, 0);
                            swOffOk = ReadTurnFull(eSw.Payload.ToArray()) == ReadTurnFull(cap.Off);
                        }
                        else if (ctx.LocalPlayer.PlayerCombatState!.TurnNumber > 1)
                        {
                            turn2Hp = ctx.LocalPlayer.Creature.CurrentHp;
                            done = true;
                        }
                    },
                };
                ScenarioRunner.Run(session, "wuppy-" + arm, async ctx =>
                {
                    await ScenarioTools.GiveRelic(ctx, "WUPPY");
                    ctx.LocalPlayer.Relics.OfType<Wuppy>().Single().CurrentHp = wHp;
                    await ScenarioTools.JumpToEncounter(ctx, enc);
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 0, 0);
                    ScenarioTools.SetHp(ctx, pHp);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new EndTurnPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 4 }, stopWhen: _ => done);
                Check(done && cap != null && swOffOk && turn2Hp == 1, $"wuppy-{arm}: done={done} swOff={swOffOk} turn2Hp={turn2Hp}");
                if (cap != null)
                {
                    var tOff = ReadTurnFull(cap.Off);
                    var tOn = ReadTurnFull(cap.On);
                    Check(tOff.hpLossNow == wantOffLoss && (tOff.flags & TurnFlag.LethalNow) != 0
                          && tOn.hpLossNow == wantOnLoss && (tOn.flags & TurnFlag.LethalNow) == 0,
                        $"wuppy-{arm}: off loss={tOff.hpLossNow}, on loss={tOn.hpLossNow}");
                    wFacts.Add(new { arm, offLoss = tOff.hpLossNow, onLoss = tOn.hpLossNow, turn2Hp, swOffOk });
                }
            }
            facts["item19_wuppy_calc"] = wFacts;
        }

        // ---- 20. FixDefectOrbsCalc (GlassOrb spent base=0 + Focus +3 + GoldPlatedCables -> 3+3=6 kill vs old 3+2=5!) ----
        {
            List<object> gFacts = new List<object>();
            foreach (var (arm, spent, wantOffDmg, wantOnDmg) in new[] { ("cables_spent", true, 5, 6), ("cables_fresh", false, 13, 13) })
            {
                EncodedPair? cap = null;
                bool swOffOk = false;
                bool won = false;
                bool done = false;
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done) return;
                        if (d.Kind == DecisionKind.Combat && cap == null)
                        {
                            cap = EncodePair(l, ctx, d, Flags6939);
                            CheckClean(cap, arm);
                            ObsEncoder eSw = ObsRuntime.NewEncoder(l);
                            eSw.Options = EncoderOptions.FromResetFlags(Flags6939 | ResetFlag.PublicInputsV2, 0, -1);
                            eSw.Options.FixDefectOrbsCalc = false;
                            eSw.EncodeDecision(d, 1, 0, 0);
                            swOffOk = ReadFoesFull(eSw.Payload.ToArray())[0].dmgReachable == ReadFoesFull(cap.Off)[0].dmgReachable;
                            if (!spent) done = true;
                        }
                        else if (spent && d.Kind != DecisionKind.Combat)
                        {
                            won = true;
                            done = true;
                        }
                    },
                };
                ScenarioRunner.Run(session, arm, async ctx =>
                {
                    await ScenarioTools.GiveRelic(ctx, "GOLD_PLATED_CABLES");
                    await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                    await ClearHandAsync(ctx);
                    await ScenarioTools.SetResources(ctx, 0, 0);
                    Player p = ctx.LocalPlayer;
                    var dummyCtx = new MegaCrit.Sts2.Core.GameActions.Multiplayer.ThrowingPlayerChoiceContext();
                    while (p.PlayerCombatState!.OrbQueue.Orbs.Count > 0) await OrbCmd.EvokeNext(dummyCtx, p);
                    await OrbCmd.Channel<GlassOrb>(dummyCtx, p);
                    if (spent)
                    {
                        for (int k = 0; k < 4; k++) await p.PlayerCombatState.OrbQueue.Orbs[0].Passive(dummyCtx, null);
                    }
                    ScenarioTools.CombatState(ctx).Enemies[0].SetCurrentHpInternal(6);
                    await ScenarioTools.ApplyPower(ctx, "FOCUS_POWER", 3, p.Creature);
                    ScenarioTools.SetHp(ctx, 6);
                }, character: "DEFECT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new EndTurnPolicy(), observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 4 }, stopWhen: _ => done);
                Check(done && cap != null && swOffOk && (!spent || won), $"{arm}: done={done} swOff={swOffOk} won={won}");
                if (cap != null)
                {
                    var fOff = ReadFoesFull(cap.Off);
                    var fOn = ReadFoesFull(cap.On);
                    Check(fOff[0].dmgReachable == wantOffDmg && fOn[0].dmgReachable == wantOnDmg && (fOn[0].flags & FoeFlag.Kill) != 0,
                        $"{arm}: off dmg={fOff[0].dmgReachable}, on dmg={fOn[0].dmgReachable} kill={(fOn[0].flags & FoeFlag.Kill) != 0}");
                    gFacts.Add(new { arm, offDmg = fOff[0].dmgReachable, onDmg = fOn[0].dmgReachable, won, swOffOk });
                }
            }
            facts["item20_glass_orb_cables"] = gFacts;
        }

        // ---- 21. Table 25 PUB_MAP_NODE_ODDS (per-reachable '?' node shop blacklist differentiation) ----
        {
            bool done = false;
            int nOddsRows = 0, shopZeroRows = 0, shopPosRows = 0;
            SnapObs obs = new SnapObs
            {
                On = (ctx, d) =>
                {
                    if (done || d.Kind != DecisionKind.Map) return;
                    // Construct two reachable '?' nodes on row 0: one whose children are ALL Shop, one whose children are NOT all Shop.
                    ActMap map = ctx.Run.Map;
                    List<MapPoint> row0 = map.StartingMapPoint.Children.ToList();
                    if (row0.Count >= 2)
                    {
                        row0[0].PointType = MapPointType.Unknown;
                        foreach (MapPoint ch in row0[0].Children) ch.PointType = MapPointType.Shop;
                        row0[1].PointType = MapPointType.Unknown;
                        foreach (MapPoint ch in row0[1].Children) ch.PointType = MapPointType.Monster;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, "pub-map-node-odds");
                        nOddsRows = ep.VOn.PubMapNodeOddsRows;
                        for (int r = 0; r < nOddsRows; r++)
                        {
                            int ps = ep.VOn.GetPubMapNodeOdds(r, PubMapNodeOddsC.ProbShop);
                            int fl = ep.VOn.GetPubMapNodeOdds(r, PubMapNodeOddsC.Flags);
                            if (ps == 0 && (fl & PubMapNodeOddsFlag.BlacklistShop) != 0) shopZeroRows++;
                            if (ps > 0 && (fl & PubMapNodeOddsFlag.BlacklistShop) == 0) shopPosRows++;
                        }
                        done = true;
                    }
                },
            };
            ScenarioRunner.Run(session, "pub-map-node-odds", async ctx =>
            {
                ctx.OpenMap("test map odds");
                await Task.CompletedTask;
            }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: new FirstPolicy(), observer: obs,
                options: new EpisodeOptions { MaxPolicyDecisions = 8 }, stopWhen: _ => done);
            Check(done && nOddsRows >= 2 && shopZeroRows >= 1 && shopPosRows >= 1,
                $"pub-map-node-odds: done={done} rows={nOddsRows} shop0={shopZeroRows} shopPos={shopPosRows}");
            facts["item21_pub_map_node_odds"] = new { nOddsRows, shopZeroRows, shopPosRows };
        }

        // ---- 22. Table 26 PUB_PARENT_MENU (Reward->CardReward Kunai vs MummifiedHand, Shop->Removal 250g vs 300g, Rest->Smith) ----
        {
            int kunaiId = l.Vocab.Id("relic", "KUNAI");
            int mumId = l.Vocab.Id("relic", "MUMMIFIED_HAND");
            int healId = l.Vocab.Id("rest_option", "HEAL");
            int smithId = l.Vocab.Id("rest_option", "SMITH");

            // 22a. Reward -> CardReward: Kunai vs MummifiedHand in parent Reward screen
            int sawKunai = 0, sawMum = 0;
            foreach (string relName in new[] { "KUNAI", "MUMMIFIED_HAND" })
            {
                bool done = false;
                IPolicy pol = new ScriptedPolicy(d =>
                {
                    if (d.Kind == DecisionKind.Reward)
                    {
                        int cardIx = d.Actions.FindIndex(a => a.Source.Kind == RefKind.Reward && a.Source.Reward is CardReward);
                        return cardIx >= 0 ? cardIx : 0;
                    }
                    int sk = d.Actions.FindIndex(a => a.Verb == Verb.Skip);
                    return sk >= 0 ? sk : 0;
                });
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.CardReward) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, "parent-reward-" + relName);
                        for (int r = 0; r < ep.VOn.PubParentMenuRows; r++)
                        {
                            if (ep.VOn.GetPubParentMenu(r, PubParentMenuC.ParentKind) == (int)DecisionKind.Reward
                                && ep.VOn.GetPubParentMenu(r, PubParentMenuC.ItemKind) == PubParentItemKind.RewardRelic
                                && ep.VOn.GetPubParentMenu(r, PubParentMenuC.VocabCat) == PubParentVocabCat.Relic)
                            {
                                int vid = ep.VOn.GetPubParentMenu(r, PubParentMenuC.VocabId);
                                if (vid == kunaiId) sawKunai++;
                                if (vid == mumId) sawMum++;
                            }
                        }
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, "parent-reward-" + relName, async ctx =>
                {
                    Player p = ctx.LocalPlayer;
                    await RewardsCmd.OfferCustom(p, new List<Reward>
                    {
                        new CardReward(CardCreationOptions.ForRoom(p, RoomType.Elite), 3, p),
                        new RelicReward(ScenarioTools.Relic(relName).ToMutable(), p),
                    });
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: pol, observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12 }, stopWhen: _ => done);
                Check(done, $"parent-reward-{relName} did not reach CardReward");
            }
            Check(sawKunai >= 1 && sawMum >= 1, $"parent-reward: kunai={sawKunai} mum={sawMum}");

            // 22b. Shop -> CardSelect (Card Removal): MummifiedHand priced 250g vs 300g
            int gotPrice250 = -1, gotPrice300 = -1;
            foreach (int quote in new[] { 250, 300 })
            {
                bool done = false;
                bool patched = false;
                IPolicy pol = new ScriptedPolicy(d =>
                {
                    if (d.Kind == DecisionKind.Shop)
                    {
                        if (!patched && d.Context is ShopContext sc && sc.Inventory.RelicEntries.Count > 0)
                        {
                            MerchantRelicEntry first = sc.Inventory.RelicEntries[0];
                            first.Model = ScenarioTools.Relic("MUMMIFIED_HAND").ToMutable();
                            first._cost = quote;
                            patched = true;
                        }
                        int remIx = d.Actions.FindIndex(a => a.Source.Kind == RefKind.ShopEntry && a.Source.ShopEntry is MerchantCardRemovalEntry);
                        return remIx >= 0 ? remIx : 0;
                    }
                    int cancelIx = d.Actions.FindIndex(a => a.Verb == Verb.Cancel);
                    return cancelIx >= 0 ? cancelIx : 0;
                });
                SnapObs obs = new SnapObs
                {
                    On = (ctx, d) =>
                    {
                        if (done || d.Kind != DecisionKind.CardSelect) return;
                        EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                        CheckClean(ep, $"parent-shop-{quote}");
                        for (int r = 0; r < ep.VOn.PubParentMenuRows; r++)
                        {
                            if (ep.VOn.GetPubParentMenu(r, PubParentMenuC.ParentKind) == (int)DecisionKind.Shop
                                && ep.VOn.GetPubParentMenu(r, PubParentMenuC.ItemKind) == PubParentItemKind.ShopRelic
                                && ep.VOn.GetPubParentMenu(r, PubParentMenuC.VocabId) == mumId)
                            {
                                int pr = ep.VOn.GetPubParentMenu(r, PubParentMenuC.Price);
                                if (quote == 250) gotPrice250 = pr; else gotPrice300 = pr;
                            }
                        }
                        done = true;
                    },
                };
                ScenarioRunner.Run(session, $"parent-shop-{quote}", async ctx =>
                {
                    ScenarioTools.SetGold(ctx, 375);
                    await ScenarioTools.JumpToRoom(ctx, RoomType.Shop);
                }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: pol, observer: obs,
                    options: new EpisodeOptions { MaxPolicyDecisions = 12 }, stopWhen: _ => done);
                Check(done, $"parent-shop-{quote} did not reach CardSelect");
            }
            Check(gotPrice250 == 250 && gotPrice300 == 300, $"parent-shop: got250={gotPrice250} got300={gotPrice300}");

            // 22c. Rest -> CardSelect (Smith): MiniatureTent present -> Heal & Smith visible in Table 26 before resting
            bool restSawHeal = false, restSawSmith = false, restDone = false;
            IPolicy restPol = new ScriptedPolicy(d =>
            {
                if (d.Kind == DecisionKind.Rest)
                {
                    int smithIx = d.Actions.FindIndex(a => a.Source.Kind == RefKind.RestOption && a.Source.RestOption.OptionId == "SMITH");
                    return smithIx >= 0 ? smithIx : 0;
                }
                int cancelIx = d.Actions.FindIndex(a => a.Verb == Verb.Cancel);
                return cancelIx >= 0 ? cancelIx : 0;
            });
            SnapObs restObs = new SnapObs
            {
                On = (ctx, d) =>
                {
                    if (restDone || d.Kind != DecisionKind.CardSelect) return;
                    EncodedPair ep = EncodePair(l, ctx, d, Flags6939);
                    CheckClean(ep, "parent-rest-smith");
                    for (int r = 0; r < ep.VOn.PubParentMenuRows; r++)
                    {
                        if (ep.VOn.GetPubParentMenu(r, PubParentMenuC.ParentKind) == (int)DecisionKind.Rest
                            && ep.VOn.GetPubParentMenu(r, PubParentMenuC.ItemKind) == PubParentItemKind.RestOption
                            && ep.VOn.GetPubParentMenu(r, PubParentMenuC.VocabCat) == PubParentVocabCat.RestOption)
                        {
                            int vid = ep.VOn.GetPubParentMenu(r, PubParentMenuC.VocabId);
                            if (vid == healId) restSawHeal = true;
                            if (vid == smithId) restSawSmith = true;
                        }
                    }
                    restDone = true;
                },
            };
            ScenarioRunner.Run(session, "parent-rest-smith", async ctx =>
            {
                await ScenarioTools.GiveRelic(ctx, "MINIATURE_TENT");
                await ScenarioTools.JumpToRoom(ctx, RoomType.RestSite);
            }, character: "SILENT", ascension: 10, seed: "F8ZGW1K8DBDD", policy: restPol, observer: restObs,
                options: new EpisodeOptions { MaxPolicyDecisions = 12 }, stopWhen: _ => restDone);
            Check(restDone && restSawHeal && restSawSmith, $"parent-rest-smith: done={restDone} heal={restSawHeal} smith={restSawSmith}");

            facts["item22_pub_parent_menu"] = new { sawKunai, sawMum, gotPrice250, gotPrice300, restSawHeal, restSawSmith };
        }

        ok = fails.Count == 0;
        return new { failures = fails, facts };
    }

    private sealed class ScriptedPolicy : IPolicy
    {
        private readonly Func<Decision, int> _fn;
        public ScriptedPolicy(Func<Decision, int> fn) => _fn = fn;
        public int Decide(Decision d) => _fn(d);
    }
}
