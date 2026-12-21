using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Encoding;

/// <summary>Per-episode encoder switches (RESET.flags / view, schema 7.1 as amended by schema-errata-v1).</summary>
public sealed class EncoderOptions
{
    public bool MapInCombat;
    public bool DeckInCombat;
    public bool UpgradePreviews = true;
    public bool TargetPreviews = true;

    /// <summary>RESET flag FORECAST: the FORECAST trailer table (notes/forecast/contract.md).</summary>
    public bool Forecast;

    /// <summary>RESET flag CALC: the TURN / FOE / ROUTE trailer tables (notes/calc/contract.md).</summary>
    public bool Calc;

    /// <summary>RESET flag KNOWN_DRAW_POSITIONS (bit 11): emit publicly known Zone.Draw top/bottom pos >= 0.</summary>
    public bool KnownDrawPositions;

    /// <summary>RESET flag STRUCTURED_REFS (bit 12): trailer table 20 STRUCT_REF (host/README.md, "Observation options").</summary>
    public bool StructuredRefs;

    /// <summary>RESET flag PUBLIC_INPUTS_V2 (bit 13): Calc truth fixes, TriggerArmed relic bit, and trailer tables 21-24 (CONTRACT_INPUT_1129.md).</summary>
    public bool PublicInputsV2;

    /// <summary>RESET flag CALC_TAINTED (bit 14): TAINTED skill card extra enemy attack damage in Calc (default OFF).</summary>
    public bool CalcTainted;

    /// <summary>RESET flag CALC_WITHERING_PRESENCE (bit 15): Withering Presence multi-card Wither pre-trigger in Calc (default OFF).</summary>
    public bool CalcWitheringPresence;

    /// <summary>RESET flag CALC_STEAM_ERUPTION (bit 16): Waterfall Giant SteamEruptionPower forecast/guarded + ExplosivePower death burst in Calc (default OFF).</summary>
    public bool CalcSteamEruption;

    /// <summary>RESET flag CALC_FOOL_DOUBLE_BLOCK (bit 17): Fool CHO_LIMBS &amp; CHO_FIRM 2x GainBlock in Calc (default OFF).</summary>
    public bool CalcFoolDoubleBlock;

    /// <summary>RESET flag CALC_FOOL_STRETCH_ONCE (bit 18): Fool STRETCH_POWER one-shot block bonus in Calc (default OFF).</summary>
    public bool CalcFoolStretchOnce;

    /// <summary>RESET flag CALC_REPLAY_POWERS (bit 19): EchoForm/Burst/OneTwoPunch/KiVerse/ThrowingAxe replay stacking + FlakCannon/FiendFire fixes in Calc (default OFF).</summary>
    public bool CalcReplayPowers;

    /// <summary>RESET flag CALC_ONCE_MODIFIERS (bit 20): One-shot block &amp; damage dedup across hand &amp; replays in Calc (default OFF).</summary>
    public bool CalcOnceModifiers;

    /// <summary>RESET flag CALC_BLOCK_AND_LETHAL_GUARDS (bit 21): Intangible pre-block cap, GainsBlock guard, EscapePlan guard, Shadowmeld EOT block, Poison phase decoupling in Calc (default OFF).</summary>
    public bool CalcBlockAndLethalGuards;

    /// <summary>RESET flag CALC_NECRO_REGENT_TRUTH (bit 22): Necrobinder (self-Doom, Osty dead, BoneShards/Sacrifice, enemy Doom, DeathsDoor) &amp; Regent (VoidForm, ParticleWall, HeavenlyDrill/ChemicalX) truth fixes in Calc (default OFF).</summary>
    public bool CalcNecroRegentTruth;

    /// <summary>RESET flag CALC_CLASS_TRUTH_MISC (bit 23): Ironclad/Defect/Fool/Silent class-specific Calc truth fixes (default OFF).</summary>
    public bool CalcClassTruthMisc;

    /// <summary>RESET flag CALC4_TRUTH (bit 24): Sandpit instant-kill, EOT AoE kill deduction, PublicV2 EndTurnCanKill/TriggerArmed truth, and STRUCT_REF EventLoseRelic/EventGainRelic (default OFF).</summary>
    public bool Calc4Truth;

    /// <summary>RESET flag CALC5_TRUTH (bit 25): POT_CALC counterfactuals, SLIPPERY cap, EXPLOSIVE direct-kill/countdown, X-cost EFFECTIVE_X sentinel, and Dread GLOBAL.ACT_DOMINION (default OFF).</summary>
    public bool Calc5Truth;

    /// <summary>RESET flag CALC6_TRUTH (bit 26): Death-Guard phase-knockout split, Queen Bound 1-per-turn constraint, Defect Orb Evoke/Overflow solver, Necro In-Hand Doom/Summon solver, Surrounded.Facing/CrabRage, Plow/Shriek stun threshold, and shop potion slot lock (default OFF).</summary>
    public bool Calc6Truth;

    /// <summary>RESET flag CALC6R6_TRUTH (bit 27): Act GrabBag history, Potion/CardRarity odds, VisitedEventIds, Tender/Flutter solvers (default OFF).</summary>
    public bool Calc6r6Truth;

    /// <summary>
    /// Calc6r5 dynamic-resource / counter-relic / utility-potion solvers.
    /// Enabled only when BOTH Calc6Truth (bit 26) and Calc6r6Truth (bit 27) are set so Calc6r4 checkpoints
    /// (reset_flags=134216475, bit 26 ON / bit 27 OFF) remain 100% byte-for-byte identical to rc11b-calc6r4,
    /// while Calc6r6 checkpoints (reset_flags=268434203, bits 26+27 ON) remain 100% byte-for-byte identical
    /// to rc12b-calc6r6-ccperf.
    /// </summary>
    public bool UseCalc6r5 => Calc6Truth && Calc6r6Truth;

    /// <summary>
    /// Independent switches for all PublicInputsV2 rule-truth corrections (active iff PublicInputsV2 && Fix*).
    /// Each defaults to true when PublicInputsV2 is ON and may be disabled independently via env vars
    /// (SPIREHOST_DISABLE_DISINTEGRATION_FIX=1, SPIREHOST_DISABLE_POISON_PHASE_FIX=1, SPIREHOST_DISABLE_ADROIT_BLOCK_FIX=1,
    /// SPIREHOST_DISABLE_BOWLER_HAT_ORDER_FIX=1, SPIREHOST_DISABLE_DUP_POTION_FIX=1, SPIREHOST_DISABLE_THORNS_TRUNC_FIX=1,
    /// SPIREHOST_DISABLE_WUPPY_FIX=1, SPIREHOST_DISABLE_DEFECT_ORBS_FIX=1)
    /// or per-options override for zero-step parity tests / selective rollback.
    /// </summary>
    public bool FixDisintegrationCalc = true;
    public bool FixPoisonDoomPhase = true;
    public bool FixAdroitBlock = true;
    public bool FixBowlerHatOrder = true;
    public bool FixDupPotionCalc = true;
    public bool FixThornsTruncCalc = true;
    public bool FixWuppyCalc = true;
    public bool FixDefectOrbsCalc = true;

    public bool UseDisintegrationFix => PublicInputsV2 && FixDisintegrationCalc;
    public bool UsePoisonDoomPhaseFix => PublicInputsV2 && FixPoisonDoomPhase;
    public bool UseAdroitBlockFix => PublicInputsV2 && FixAdroitBlock;
    public bool UseBowlerHatOrderFix => PublicInputsV2 && FixBowlerHatOrder;
    public bool UseDupPotionCalc => PublicInputsV2 && FixDupPotionCalc;
    public bool UseThornsTruncCalc => PublicInputsV2 && FixThornsTruncCalc;
    public bool UseWuppyCalc => PublicInputsV2 && FixWuppyCalc;
    public bool UseDefectOrbsCalc => PublicInputsV2 && FixDefectOrbsCalc;

    /// <summary>0 TEAM, 1 SEAT (schema 1, 8).</summary>
    public int ViewMode;

    /// <summary>SEAT view: the seat; TEAM: -1.</summary>
    public int ViewSeat = -1;

    private static bool EnvDisabled(string name)
    {
        string? v = System.Environment.GetEnvironmentVariable(name);
        return !string.IsNullOrEmpty(v) && v != "0" && !string.Equals(v, "false", System.StringComparison.OrdinalIgnoreCase);
    }

    public static EncoderOptions FromResetFlags(int flags, int viewMode, int viewSeat)
    {
        return new EncoderOptions
        {
            MapInCombat = (flags & ResetFlag.MapInCombat) != 0,
            DeckInCombat = (flags & ResetFlag.DeckInCombat) != 0,
            UpgradePreviews = (flags & ResetFlag.UpgradePreviews) != 0,
            TargetPreviews = (flags & ResetFlag.TargetPreviews) != 0,
            Forecast = (flags & ResetFlag.Forecast) != 0,
            Calc = (flags & ResetFlag.Calc) != 0,
            KnownDrawPositions = (flags & ResetFlag.KnownDrawPositions) != 0,
            StructuredRefs = (flags & ResetFlag.StructuredRefs) != 0,
            PublicInputsV2 = (flags & ResetFlag.PublicInputsV2) != 0,
            CalcTainted = (flags & ResetFlag.CalcTainted) != 0,
            CalcWitheringPresence = (flags & ResetFlag.CalcWitheringPresence) != 0,
            CalcSteamEruption = (flags & ResetFlag.CalcSteamEruption) != 0,
            CalcFoolDoubleBlock = (flags & ResetFlag.CalcFoolDoubleBlock) != 0,
            CalcFoolStretchOnce = (flags & ResetFlag.CalcFoolStretchOnce) != 0,
            CalcReplayPowers = (flags & ResetFlag.CalcReplayPowers) != 0,
            CalcOnceModifiers = (flags & ResetFlag.CalcOnceModifiers) != 0,
            CalcBlockAndLethalGuards = (flags & ResetFlag.CalcBlockAndLethalGuards) != 0,
            CalcNecroRegentTruth = (flags & ResetFlag.CalcNecroRegentTruth) != 0,
            CalcClassTruthMisc = (flags & ResetFlag.CalcClassTruthMisc) != 0,
            Calc4Truth = (flags & ResetFlag.Calc4Truth) != 0,
            Calc5Truth = (flags & ResetFlag.Calc5Truth) != 0,
            Calc6Truth = (flags & ResetFlag.Calc6Truth) != 0,
            Calc6r6Truth = (flags & ResetFlag.Calc6r6Truth) != 0,
            FixDisintegrationCalc = !EnvDisabled("SPIREHOST_DISABLE_DISINTEGRATION_FIX"),
            FixPoisonDoomPhase = !EnvDisabled("SPIREHOST_DISABLE_POISON_PHASE_FIX"),
            FixAdroitBlock = !EnvDisabled("SPIREHOST_DISABLE_ADROIT_BLOCK_FIX"),
            FixBowlerHatOrder = !EnvDisabled("SPIREHOST_DISABLE_BOWLER_HAT_ORDER_FIX"),
            FixDupPotionCalc = !EnvDisabled("SPIREHOST_DISABLE_DUP_POTION_FIX"),
            FixThornsTruncCalc = !EnvDisabled("SPIREHOST_DISABLE_THORNS_TRUNC_FIX"),
            FixWuppyCalc = !EnvDisabled("SPIREHOST_DISABLE_WUPPY_FIX"),
            FixDefectOrbsCalc = !EnvDisabled("SPIREHOST_DISABLE_DEFECT_ORBS_FIX"),
            ViewMode = viewMode,
            ViewSeat = viewMode == 0 ? -1 : viewSeat,
        };
    }

    /// <summary>
    /// Reference mode: evaluate every card display value with the game's own methods instead of the per-frame hook cache
    /// (<see cref="HookCache"/>). Identical bytes by construction; the self-test encodes every frame both ways.
    /// </summary>
    public bool ExactGameCalls;

    /// <summary>Diagnostics: accumulate per-section Stopwatch time (ObsEncoder.SectionTicks); costs about 1 us per frame.</summary>
    public bool SectionTiming;

    public bool SeesPrivate(int seat) => ViewMode == 0 || seat == ViewSeat;

    public EncoderOptions Clone() => (EncoderOptions)MemberwiseClone();
}

/// <summary>Encoder health counters (reported by the self-tests and the server on stderr at exit).</summary>
public sealed class EncoderStats
{
    public long Frames;
    public long Terminal;
    public long ActionOrderViolations;
    public long ChoiceOrderViolations;
    public long UnmappedActionRefs;
    public long Overflows;
    public long UpgradePreviews;
    public long TargetPreviewRows;

    /// <summary>
    /// FORECAST blocks written, and the UNKNOWN slots by reason (contract 1.3 U1-U3; U4 = a move without follow-up state,
    /// notes/forecast/deviations.md). U1 / U2 count blocks (both slots), U3 / U4 count slots.
    /// </summary>
    public long ForecastBlocks;
    public long ForecastUnknownNoMachine;
    public long ForecastUnknownHidden;
    public long ForecastUnknownTooMany;
    public long ForecastUnknownNoFollowUp;

    /// <summary>Calc tables (notes/calc/contract.md): frames with a TURN row, FOE rows, ROUTE rows, knapsack maxima, CAPPED maxima.</summary>
    public long CalcTurnRows;
    public long CalcFoeRows;
    public long CalcRouteRows;
    public long CalcMaxima;
    public long CalcCapped;
    public long StructRefRows;
    public double TotalUs;
    public long MaxUs;
}
