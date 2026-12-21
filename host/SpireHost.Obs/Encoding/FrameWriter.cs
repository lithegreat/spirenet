using System;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Encoding;

/// <summary>
/// One reusable frame buffer (obs-schema-v1 section 3.2): 16 row-major int32 tables that grow on demand,
/// the 64-word GLOBAL vector, and a build step that lays out header + global + directory + table data with
/// the per-table FNV-1a hashes. Nothing is allocated per frame once the buffers have reached their
/// steady-state size.
///
/// VARS rows are collected with <see cref="AddVar"/> in any order and sorted at build time by
/// (owner_table, owner_row, target_row, var_id); the owners' var_off / var_cnt are filled in then.
/// Rows beyond the v1 caps are dropped at build time and FrameFlag.Overflow is set (the episode must be
/// discarded by the consumer, schema 11).
/// </summary>
public sealed class FrameWriter
{
    private static readonly int[] VarOffCol = BuildVarOffCols();

    private readonly int[][] _data = new int[SchemaV1.NTables][];
    private readonly int[] _rows = new int[SchemaV1.NTables];

    // extension table FORECAST (SchemaX1): written only by Build(forecast: true)
    private int[] _forecast = new int[SchemaX1.ForecastNCols * 32];
    private int _forecastRows;

    // calc trailer tables TURN / FOE / ROUTE (SchemaX1, notes/calc/contract.md 2.2): written only by Build(calc: true);
    // fixed capacity = the row caps, a row beyond a cap is an encoder bug (the tables never overflow)
    private static readonly int[] CalcIds = { SchemaX1.TurnTable, SchemaX1.FoeTable, SchemaX1.RouteTable };
    private static readonly int[] CalcCols = { SchemaX1.TurnNCols, SchemaX1.FoeNCols, SchemaX1.RouteNCols };
    private static readonly int[] CalcCaps = { SchemaX1.TurnMaxRows, SchemaX1.FoeMaxRows, SchemaX1.RouteMaxRows };
    private readonly int[][] _calc =
    {
        new int[SchemaX1.TurnMaxRows * SchemaX1.TurnNCols], new int[SchemaX1.FoeMaxRows * SchemaX1.FoeNCols],
        new int[SchemaX1.RouteMaxRows * SchemaX1.RouteNCols],
    };
    private readonly int[] _calcRows = new int[3];

    // extension table STRUCT_REF (SchemaX1, host/README.md, "Observation options"): written only by Build(..., structuredRefs: true)
    private int[] _structRefs = new int[SchemaX1.StructRefNCols * 32];
    private int[] _structRefOrder = new int[32];
    private int _structRefRows;

    // extension tables PUB_RUN (21), PUB_CARD_META (22), PUB_FOE_PASSIVE (23), PUB_CARD_ROW_EXTRA (24),
    // PUB_MAP_NODE_ODDS (25), PUB_PARENT_MENU (26) (CONTRACT_INPUT_1129.md): written only by Build(..., publicInputsV2: true)
    private readonly int[] _pubRun = new int[SchemaX1.PubRunMaxRows * SchemaX1.PubRunNCols];
    private int _pubRunRows;
    private int[] _pubCardMeta = new int[SchemaX1.PubCardMetaNCols * 32];
    private int[] _pubCardMetaOrder = new int[32];
    private int _pubCardMetaRows;
    private readonly int[] _pubFoePassive = new int[SchemaX1.PubFoePassiveMaxRows * SchemaX1.PubFoePassiveNCols];
    private int _pubFoePassiveRows;
    private int[] _pubCardRowExtra = new int[SchemaX1.PubCardRowExtraNCols * 32];
    private int[] _pubCardRowExtraOrder = new int[32];
    private int _pubCardRowExtraRows;
    private readonly int[] _pubMapNodeOdds = new int[SchemaX1.PubMapNodeOddsMaxRows * SchemaX1.PubMapNodeOddsNCols];
    private int _pubMapNodeOddsRows;
    private int[] _pubParentMenu = new int[SchemaX1.PubParentMenuNCols * 32];
    private int[] _pubParentMenuOrder = new int[32];
    private int _pubParentMenuRows;

    // extension tables POT_CALC (27), CARD_X_CALC (28), FOE_CALC5 (29) (Calc5, bit 25): written only by Build(..., calc5Truth: true)
    private readonly int[] _potCalc = new int[SchemaX1.PotCalcMaxRows * SchemaX1.PotCalcNCols];
    private int _potCalcRows;
    private readonly int[] _cardXCalc = new int[SchemaX1.CardXCalcMaxRows * SchemaX1.CardXCalcNCols];
    private int _cardXCalcRows;
    private readonly int[] _foeCalc5 = new int[SchemaX1.FoeCalc5MaxRows * SchemaX1.FoeCalc5NCols];
    private int _foeCalc5Rows;

    // extension tables FOE_CALC6 (30), TURN_CALC6 (31) (Calc6, bit 26): written only by Build(..., calc6Truth: true)
    private readonly int[] _foeCalc6 = new int[SchemaX1.FoeCalc6MaxRows * SchemaX1.FoeCalc6NCols];
    private int _foeCalc6Rows;
    private readonly int[] _turnCalc6 = new int[SchemaX1.TurnCalc6MaxRows * SchemaX1.TurnCalc6NCols];
    private int _turnCalc6Rows;
    // extension tables CALC6R6_RUN (32), FOE_CALC6R6 (33) (Calc6r6, bit 27): written only by Build(..., calc6r6Truth: true)
    private readonly int[] _calc6r6Run = new int[SchemaX1.Calc6r6RunMaxRows * SchemaX1.Calc6r6RunNCols];
    private int _calc6r6RunRows;
    private readonly int[] _foeCalc6r6 = new int[SchemaX1.FoeCalc6r6MaxRows * SchemaX1.FoeCalc6r6NCols];
    private int _foeCalc6r6Rows;

    // VARS staging: rows + sort keys
    private int[] _vars = new int[256 * 8];
    private long[] _varKeys = new long[256];
    private int[] _varOrder = new int[256];
    private int _varCount;

    private byte[] _out = new byte[64 * 1024];
    private int _outLength;

    public readonly int[] Global = new int[SchemaV1.GlobalLen];
    public readonly int[] Header = new int[SchemaV1.HeaderLen];

    public FrameWriter()
    {
        for (int t = 0; t < SchemaV1.NTables; t++)
        {
            _data[t] = new int[Math.Max(16, SchemaV1.NCols[t] * 32)];
        }
    }

    public bool Overflowed { get; private set; }

    /// <summary>The bytes of the last <see cref="Build"/> (payload, no length prefix).</summary>
    public ReadOnlySpan<byte> Payload => new ReadOnlySpan<byte>(_out, 0, _outLength);

    public byte[] PayloadBuffer => _out;

    public int PayloadLength => _outLength;

    public void Clear()
    {
        Array.Clear(_rows);
        _forecastRows = 0;
        Array.Clear(_calcRows);
        _structRefRows = 0;
        _pubRunRows = 0;
        _pubCardMetaRows = 0;
        _pubFoePassiveRows = 0;
        _pubCardRowExtraRows = 0;
        _pubMapNodeOddsRows = 0;
        _pubParentMenuRows = 0;
        _potCalcRows = 0;
        _cardXCalcRows = 0;
        _foeCalc5Rows = 0;
        _foeCalc6Rows = 0;
        _turnCalc6Rows = 0;
        _calc6r6RunRows = 0;
        _foeCalc6r6Rows = 0;
        Array.Clear(Global);
        Array.Clear(Header);
        _varCount = 0;
        Overflowed = false;
        _outLength = 0;
    }

    public int Count(int table) => _rows[table];

    /// <summary>Appends a row filled with <paramref name="fill"/> and returns its index.</summary>
    public int AddRow(int table, int fill = 0)
    {
        int cols = SchemaV1.NCols[table];
        int r = _rows[table];
        int[] d = _data[table];
        if ((r + 1) * cols > d.Length)
        {
            Array.Resize(ref _data[table], d.Length * 2);
            d = _data[table];
        }
        Span<int> row = new Span<int>(d, r * cols, cols);
        row.Fill(fill);
        int vo = VarOffCol[table];
        if (vo >= 0)
        {
            row[vo] = -1;
            row[vo + 1] = 0;
        }
        _rows[table] = r + 1;
        return r;
    }

    public int ForecastCount => _forecastRows;

    /// <summary>Appends a FORECAST row filled with 0 and returns it.</summary>
    public Span<int> AddForecastRow()
    {
        int cols = SchemaX1.ForecastNCols;
        int r = _forecastRows;
        if ((r + 1) * cols > _forecast.Length)
        {
            Array.Resize(ref _forecast, _forecast.Length * 2);
        }
        Span<int> row = new Span<int>(_forecast, r * cols, cols);
        row.Clear();
        _forecastRows = r + 1;
        return row;
    }

    public Span<int> ForecastRow(int row) => new Span<int>(_forecast, row * SchemaX1.ForecastNCols, SchemaX1.ForecastNCols);

    /// <summary>Calc table index: 0 TURN, 1 FOE, 2 ROUTE.</summary>
    public const int CalcTurn = 0, CalcFoe = 1, CalcRoute = 2;

    public int CalcCount(int k) => _calcRows[k];

    /// <summary>Appends a row of calc table <paramref name="k"/> filled with 0 and returns it; a row beyond the cap throws.</summary>
    public Span<int> AddCalcRow(int k)
    {
        int r = _calcRows[k];
        if (r >= CalcCaps[k])
        {
            throw new InvalidOperationException($"calc table {CalcIds[k]}: more than {CalcCaps[k]} rows");
        }
        Span<int> row = new Span<int>(_calc[k], r * CalcCols[k], CalcCols[k]);
        row.Clear();
        _calcRows[k] = r + 1;
        return row;
    }

    public Span<int> CalcRow(int k, int row) => new Span<int>(_calc[k], row * CalcCols[k], CalcCols[k]);

    public int StructRefCount => _structRefRows;

    /// <summary>Stages one STRUCT_REF row (sorted canonically at Build time; written only when structuredRefs is true).</summary>
    public void AddStructRef(int ownerTable, int ownerRow, int role, int vocabId, int upgradeLevel, int enchantId, int count)
    {
        if (count < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(count), "STRUCT_REF count must be >= 1");
        }
        int cols = SchemaX1.StructRefNCols;
        int r = _structRefRows;
        if ((r + 1) * cols > _structRefs.Length)
        {
            Array.Resize(ref _structRefs, _structRefs.Length * 2);
            Array.Resize(ref _structRefOrder, _structRefOrder.Length * 2);
        }
        int o = r * cols;
        _structRefs[o + StructRefC.OwnerTable] = ownerTable;
        _structRefs[o + StructRefC.OwnerRow] = ownerRow;
        _structRefs[o + StructRefC.Role] = role;
        _structRefs[o + StructRefC.VocabId] = vocabId;
        _structRefs[o + StructRefC.UpgradeLevel] = upgradeLevel;
        _structRefs[o + StructRefC.EnchantId] = enchantId;
        _structRefs[o + StructRefC.Count] = count;
        _structRefRows = r + 1;
    }

    private int CompareStructRef(int a, int b)
    {
        int oa = a * SchemaX1.StructRefNCols;
        int ob = b * SchemaX1.StructRefNCols;
        for (int c = 0; c < StructRefC.Count; c++)
        {
            int cmp = _structRefs[oa + c].CompareTo(_structRefs[ob + c]);
            if (cmp != 0)
            {
                return cmp;
            }
        }
        return 0;
    }

    public int PubRunCount => _pubRunRows;
    public int PubCardMetaCount => _pubCardMetaRows;
    public int PubFoePassiveCount => _pubFoePassiveRows;
    public int PubCardRowExtraCount => _pubCardRowExtraRows;
    public int PubMapNodeOddsCount => _pubMapNodeOddsRows;
    public int PubParentMenuCount => _pubParentMenuRows;
    public int PotCalcCount => _potCalcRows;
    public int CardXCalcCount => _cardXCalcRows;
    public int FoeCalc5Count => _foeCalc5Rows;
    public int FoeCalc6Count => _foeCalc6Rows;
    public int TurnCalc6Count => _turnCalc6Rows;
    public int Calc6r6RunCount => _calc6r6RunRows;
    public int FoeCalc6r6Count => _foeCalc6r6Rows;

    /// <summary>Appends one CALC6R6_RUN row (table 32, 18 cols) filled with 0 and returns it.</summary>
    public Span<int> AddCalc6r6RunRow()
    {
        int r = _calc6r6RunRows;
        if (r >= SchemaX1.Calc6r6RunMaxRows)
        {
            throw new InvalidOperationException($"CALC6R6_RUN table {SchemaX1.Calc6r6RunTable}: more than {SchemaX1.Calc6r6RunMaxRows} rows");
        }
        int cols = SchemaX1.Calc6r6RunNCols;
        Span<int> row = new Span<int>(_calc6r6Run, r * cols, cols);
        row.Clear();
        _calc6r6RunRows = r + 1;
        return row;
    }

    /// <summary>Appends one FOE_CALC6R6 row (table 33, 8 cols) filled with 0 and returns it.</summary>
    public Span<int> AddFoeCalc6r6Row()
    {
        int r = _foeCalc6r6Rows;
        if (r >= SchemaX1.FoeCalc6r6MaxRows)
        {
            throw new InvalidOperationException($"FOE_CALC6R6 table {SchemaX1.FoeCalc6r6Table}: more than {SchemaX1.FoeCalc6r6MaxRows} rows");
        }
        int cols = SchemaX1.FoeCalc6r6NCols;
        Span<int> row = new Span<int>(_foeCalc6r6, r * cols, cols);
        row.Clear();
        _foeCalc6r6Rows = r + 1;
        return row;
    }

    /// <summary>Appends one POT_CALC row (table 27, 17 cols) filled with 0 and returns it.</summary>
    public Span<int> AddPotCalcRow()
    {
        int r = _potCalcRows;
        if (r >= SchemaX1.PotCalcMaxRows)
        {
            throw new InvalidOperationException($"POT_CALC table {SchemaX1.PotCalcTable}: more than {SchemaX1.PotCalcMaxRows} rows");
        }
        Span<int> row = new Span<int>(_potCalc, r * SchemaX1.PotCalcNCols, SchemaX1.PotCalcNCols);
        row.Clear();
        _potCalcRows = r + 1;
        return row;
    }

    /// <summary>Appends one CARD_X_CALC row (table 28, 8 cols) filled with 0 and returns it.</summary>
    public Span<int> AddCardXCalcRow()
    {
        int r = _cardXCalcRows;
        if (r >= SchemaX1.CardXCalcMaxRows)
        {
            throw new InvalidOperationException($"CARD_X_CALC table {SchemaX1.CardXCalcTable}: more than {SchemaX1.CardXCalcMaxRows} rows");
        }
        Span<int> row = new Span<int>(_cardXCalc, r * SchemaX1.CardXCalcNCols, SchemaX1.CardXCalcNCols);
        row.Clear();
        _cardXCalcRows = r + 1;
        return row;
    }

    /// <summary>Appends one FOE_CALC5 row (table 29, 11 cols) filled with 0 and returns it.</summary>
    public Span<int> AddFoeCalc5Row()
    {
        int r = _foeCalc5Rows;
        if (r >= SchemaX1.FoeCalc5MaxRows)
        {
            throw new InvalidOperationException($"FOE_CALC5 table {SchemaX1.FoeCalc5Table}: more than {SchemaX1.FoeCalc5MaxRows} rows");
        }
        Span<int> row = new Span<int>(_foeCalc5, r * SchemaX1.FoeCalc5NCols, SchemaX1.FoeCalc5NCols);
        row.Clear();
        _foeCalc5Rows = r + 1;
        return row;
    }

    /// <summary>Appends one FOE_CALC6 row (table 30, 14 cols) filled with 0 and returns it.</summary>
    public Span<int> AddFoeCalc6Row()
    {
        int r = _foeCalc6Rows;
        if (r >= SchemaX1.FoeCalc6MaxRows)
        {
            throw new InvalidOperationException($"FOE_CALC6 table {SchemaX1.FoeCalc6Table}: more than {SchemaX1.FoeCalc6MaxRows} rows");
        }
        Span<int> row = new Span<int>(_foeCalc6, r * SchemaX1.FoeCalc6NCols, SchemaX1.FoeCalc6NCols);
        row.Clear();
        _foeCalc6Rows = r + 1;
        return row;
    }

    /// <summary>Appends one TURN_CALC6 row (table 31, 20 cols) filled with 0 and returns it.</summary>
    public Span<int> AddTurnCalc6Row()
    {
        int r = _turnCalc6Rows;
        if (r >= SchemaX1.TurnCalc6MaxRows)
        {
            throw new InvalidOperationException($"TURN_CALC6 table {SchemaX1.TurnCalc6Table}: more than {SchemaX1.TurnCalc6MaxRows} rows");
        }
        Span<int> row = new Span<int>(_turnCalc6, r * SchemaX1.TurnCalc6NCols, SchemaX1.TurnCalc6NCols);
        row.Clear();
        _turnCalc6Rows = r + 1;
        return row;
    }

    /// <summary>Appends the single PUB_RUN row (table 21, 12 cols) filled with 0 and returns it.</summary>
    public Span<int> AddPubRunRow()
    {
        if (_pubRunRows >= SchemaX1.PubRunMaxRows)
        {
            throw new InvalidOperationException($"PUB_RUN table {SchemaX1.PubRunTable}: more than {SchemaX1.PubRunMaxRows} row");
        }
        Span<int> row = new Span<int>(_pubRun, _pubRunRows * SchemaX1.PubRunNCols, SchemaX1.PubRunNCols);
        row.Clear();
        _pubRunRows++;
        return row;
    }

    /// <summary>Stages one PUB_CARD_META row (table 22, 13 cols; sorted canonically at Build time).</summary>
    public void AddPubCardMeta(
        int ownerTable, int ownerRow, int role, int cardId, int upgradeLevel, int enchantId,
        int enchantAmount, int energyCost, int baseDamage, int baseBlock, int replayCount, int flags, int count)
    {
        if (count < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(count), "PUB_CARD_META count must be >= 1");
        }
        int cols = SchemaX1.PubCardMetaNCols;
        int r = _pubCardMetaRows;
        if ((r + 1) * cols > _pubCardMeta.Length)
        {
            Array.Resize(ref _pubCardMeta, _pubCardMeta.Length * 2);
            Array.Resize(ref _pubCardMetaOrder, _pubCardMetaOrder.Length * 2);
        }
        int o = r * cols;
        _pubCardMeta[o + PubCardMetaC.OwnerTable] = ownerTable;
        _pubCardMeta[o + PubCardMetaC.OwnerRow] = ownerRow;
        _pubCardMeta[o + PubCardMetaC.Role] = role;
        _pubCardMeta[o + PubCardMetaC.CardId] = cardId;
        _pubCardMeta[o + PubCardMetaC.UpgradeLevel] = upgradeLevel;
        _pubCardMeta[o + PubCardMetaC.EnchantId] = enchantId;
        _pubCardMeta[o + PubCardMetaC.EnchantAmount] = enchantAmount;
        _pubCardMeta[o + PubCardMetaC.EnergyCost] = energyCost;
        _pubCardMeta[o + PubCardMetaC.BaseDamage] = baseDamage;
        _pubCardMeta[o + PubCardMetaC.BaseBlock] = baseBlock;
        _pubCardMeta[o + PubCardMetaC.ReplayCount] = replayCount;
        _pubCardMeta[o + PubCardMetaC.Flags] = flags;
        _pubCardMeta[o + PubCardMetaC.Count] = count;
        _pubCardMetaRows = r + 1;
    }

    private int ComparePubCardMeta(int a, int b)
    {
        int oa = a * SchemaX1.PubCardMetaNCols;
        int ob = b * SchemaX1.PubCardMetaNCols;
        for (int c = 0; c < PubCardMetaC.Count; c++)
        {
            int cmp = _pubCardMeta[oa + c].CompareTo(_pubCardMeta[ob + c]);
            if (cmp != 0)
            {
                return cmp;
            }
        }
        return 0;
    }

    /// <summary>Appends one PUB_FOE_PASSIVE row (table 23, 5 cols) filled with 0 and returns it.</summary>
    public Span<int> AddPubFoePassiveRow()
    {
        int r = _pubFoePassiveRows;
        if (r >= SchemaX1.PubFoePassiveMaxRows)
        {
            throw new InvalidOperationException($"PUB_FOE_PASSIVE table {SchemaX1.PubFoePassiveTable}: more than {SchemaX1.PubFoePassiveMaxRows} rows");
        }
        Span<int> row = new Span<int>(_pubFoePassive, r * SchemaX1.PubFoePassiveNCols, SchemaX1.PubFoePassiveNCols);
        row.Clear();
        _pubFoePassiveRows = r + 1;
        return row;
    }

    /// <summary>Stages one PUB_CARD_ROW_EXTRA row (table 24, 6 cols; sorted canonically by (OwnerCardRow, MadScienceCardType, MadScienceRider) at Build time).</summary>
    public void AddPubCardRowExtra(int ownerCardRow, int returnsNextTurnCount, int madScienceCardType, int madScienceRider, int variantCount, int flags)
    {
        int cols = SchemaX1.PubCardRowExtraNCols;
        int r = _pubCardRowExtraRows;
        if ((r + 1) * cols > _pubCardRowExtra.Length)
        {
            Array.Resize(ref _pubCardRowExtra, _pubCardRowExtra.Length * 2);
            Array.Resize(ref _pubCardRowExtraOrder, _pubCardRowExtraOrder.Length * 2);
        }
        int o = r * cols;
        _pubCardRowExtra[o + PubCardRowExtraC.OwnerCardRow] = ownerCardRow;
        _pubCardRowExtra[o + PubCardRowExtraC.ReturnsNextTurnCount] = returnsNextTurnCount;
        _pubCardRowExtra[o + PubCardRowExtraC.MadScienceCardType] = madScienceCardType;
        _pubCardRowExtra[o + PubCardRowExtraC.MadScienceRider] = madScienceRider;
        _pubCardRowExtra[o + PubCardRowExtraC.VariantCount] = variantCount;
        _pubCardRowExtra[o + PubCardRowExtraC.Flags] = flags;
        _pubCardRowExtraRows = r + 1;
    }

    /// <summary>Copies all staged PUB_CARD_ROW_EXTRA rows belonging to <paramref name="srcOwnerRow"/> onto <paramref name="dstOwnerRow"/>.</summary>
    public int CopyPubCardRowExtraFromOwner(int srcOwnerRow, int dstOwnerRow)
    {
        int cols = SchemaX1.PubCardRowExtraNCols;
        int snap = _pubCardRowExtraRows;
        int copied = 0;
        for (int i = 0; i < snap; i++)
        {
            int o = i * cols;
            if (_pubCardRowExtra[o + PubCardRowExtraC.OwnerCardRow] == srcOwnerRow)
            {
                AddPubCardRowExtra(
                    dstOwnerRow,
                    _pubCardRowExtra[o + PubCardRowExtraC.ReturnsNextTurnCount],
                    _pubCardRowExtra[o + PubCardRowExtraC.MadScienceCardType],
                    _pubCardRowExtra[o + PubCardRowExtraC.MadScienceRider],
                    _pubCardRowExtra[o + PubCardRowExtraC.VariantCount],
                    _pubCardRowExtra[o + PubCardRowExtraC.Flags]);
                copied++;
            }
        }
        return copied;
    }

    private int ComparePubCardRowExtra(int a, int b)
    {
        int oa = a * SchemaX1.PubCardRowExtraNCols;
        int ob = b * SchemaX1.PubCardRowExtraNCols;
        int cmp = _pubCardRowExtra[oa + PubCardRowExtraC.OwnerCardRow].CompareTo(_pubCardRowExtra[ob + PubCardRowExtraC.OwnerCardRow]);
        if (cmp != 0)
        {
            return cmp;
        }
        cmp = _pubCardRowExtra[oa + PubCardRowExtraC.MadScienceCardType].CompareTo(_pubCardRowExtra[ob + PubCardRowExtraC.MadScienceCardType]);
        if (cmp != 0)
        {
            return cmp;
        }
        return _pubCardRowExtra[oa + PubCardRowExtraC.MadScienceRider].CompareTo(_pubCardRowExtra[ob + PubCardRowExtraC.MadScienceRider]);
    }

    /// <summary>Appends one PUB_MAP_NODE_ODDS row (table 25, 7 cols; callers emit in ascending OwnerMapNodeRow order).</summary>
    public void AddPubMapNodeOdds(int ownerMapNodeRow, int probMonster, int probElite, int probTreasure, int probShop, int probEvent, int flags)
    {
        int r = _pubMapNodeOddsRows;
        if (r >= SchemaX1.PubMapNodeOddsMaxRows)
        {
            throw new InvalidOperationException($"PUB_MAP_NODE_ODDS table {SchemaX1.PubMapNodeOddsTable}: more than {SchemaX1.PubMapNodeOddsMaxRows} rows");
        }
        int o = r * SchemaX1.PubMapNodeOddsNCols;
        _pubMapNodeOdds[o + PubMapNodeOddsC.OwnerMapNodeRow] = ownerMapNodeRow;
        _pubMapNodeOdds[o + PubMapNodeOddsC.ProbMonster] = probMonster;
        _pubMapNodeOdds[o + PubMapNodeOddsC.ProbElite] = probElite;
        _pubMapNodeOdds[o + PubMapNodeOddsC.ProbTreasure] = probTreasure;
        _pubMapNodeOdds[o + PubMapNodeOddsC.ProbShop] = probShop;
        _pubMapNodeOdds[o + PubMapNodeOddsC.ProbEvent] = probEvent;
        _pubMapNodeOdds[o + PubMapNodeOddsC.Flags] = flags;
        _pubMapNodeOddsRows = r + 1;
    }

    /// <summary>Stages one PUB_PARENT_MENU row (table 26, 8 cols; sorted canonically at Build time).</summary>
    public void AddPubParentMenu(int parentKind, int itemKind, int vocabCat, int vocabId, int price, int amount, int flags, int slotPos)
    {
        int cols = SchemaX1.PubParentMenuNCols;
        int r = _pubParentMenuRows;
        if ((r + 1) * cols > _pubParentMenu.Length)
        {
            Array.Resize(ref _pubParentMenu, _pubParentMenu.Length * 2);
            Array.Resize(ref _pubParentMenuOrder, _pubParentMenuOrder.Length * 2);
        }
        int o = r * cols;
        _pubParentMenu[o + PubParentMenuC.ParentKind] = parentKind;
        _pubParentMenu[o + PubParentMenuC.ItemKind] = itemKind;
        _pubParentMenu[o + PubParentMenuC.VocabCat] = vocabCat;
        _pubParentMenu[o + PubParentMenuC.VocabId] = vocabId;
        _pubParentMenu[o + PubParentMenuC.Price] = price;
        _pubParentMenu[o + PubParentMenuC.Amount] = amount;
        _pubParentMenu[o + PubParentMenuC.Flags] = flags;
        _pubParentMenu[o + PubParentMenuC.SlotPos] = slotPos;
        _pubParentMenuRows = r + 1;
    }

    private int ComparePubParentMenu(int a, int b)
    {
        int oa = a * SchemaX1.PubParentMenuNCols;
        int ob = b * SchemaX1.PubParentMenuNCols;
        // Strictly ascending by (ParentKind, ItemKind, SlotPos, VocabCat, VocabId, Price, Amount)
        int cmp = _pubParentMenu[oa + PubParentMenuC.ParentKind].CompareTo(_pubParentMenu[ob + PubParentMenuC.ParentKind]);
        if (cmp != 0) return cmp;
        cmp = _pubParentMenu[oa + PubParentMenuC.ItemKind].CompareTo(_pubParentMenu[ob + PubParentMenuC.ItemKind]);
        if (cmp != 0) return cmp;
        cmp = _pubParentMenu[oa + PubParentMenuC.SlotPos].CompareTo(_pubParentMenu[ob + PubParentMenuC.SlotPos]);
        if (cmp != 0) return cmp;
        cmp = _pubParentMenu[oa + PubParentMenuC.VocabCat].CompareTo(_pubParentMenu[ob + PubParentMenuC.VocabCat]);
        if (cmp != 0) return cmp;
        cmp = _pubParentMenu[oa + PubParentMenuC.VocabId].CompareTo(_pubParentMenu[ob + PubParentMenuC.VocabId]);
        if (cmp != 0) return cmp;
        cmp = _pubParentMenu[oa + PubParentMenuC.Price].CompareTo(_pubParentMenu[ob + PubParentMenuC.Price]);
        if (cmp != 0) return cmp;
        return _pubParentMenu[oa + PubParentMenuC.Amount].CompareTo(_pubParentMenu[ob + PubParentMenuC.Amount]);
    }

    public Span<int> Row(int table, int row)
    {
        int cols = SchemaV1.NCols[table];
        return new Span<int>(_data[table], row * cols, cols);
    }

    public int Get(int table, int row, int col) => _data[table][row * SchemaV1.NCols[table] + col];

    public void Set(int table, int row, int col, int value) => _data[table][row * SchemaV1.NCols[table] + col] = value;

    /// <summary>Removes rows from the end (used when a speculative row is not needed).</summary>
    public void Truncate(int table, int rows) => _rows[table] = rows;

    /// <summary>
    /// Copies <paramref name="count"/> rows of <paramref name="table"/> starting at <paramref name="first"/>
    /// in the given order (a permutation of that range) - used by canonical multiset ordering.
    /// </summary>
    public void Permute(int table, int first, ReadOnlySpan<int> order, Span<int> scratch)
    {
        int cols = SchemaV1.NCols[table];
        int n = order.Length;
        Span<int> src = new Span<int>(_data[table], first * cols, n * cols);
        src.CopyTo(scratch);
        for (int i = 0; i < n; i++)
        {
            scratch.Slice(order[i] * cols, cols).CopyTo(src.Slice(i * cols, cols));
        }
    }

    public void AddVar(int ownerTable, int ownerRow, int targetRow, int varId, int shown, int baseValue, int enchanted, int flags)
    {
        int n = _varCount;
        if ((n + 1) * 8 > _vars.Length)
        {
            Array.Resize(ref _vars, _vars.Length * 2);
            Array.Resize(ref _varKeys, _varKeys.Length * 2);
            Array.Resize(ref _varOrder, _varOrder.Length * 2);
        }
        int o = n * 8;
        _vars[o] = ownerTable;
        _vars[o + 1] = ownerRow;
        _vars[o + 2] = targetRow;
        _vars[o + 3] = varId;
        _vars[o + 4] = shown;
        _vars[o + 5] = baseValue;
        _vars[o + 6] = enchanted;
        _vars[o + 7] = flags;
        _varKeys[n] = VarKey(ownerTable, ownerRow, targetRow, varId);
        _varCount = n + 1;
    }

    public int PendingVarCount => _varCount;

    /// <summary>
    /// Canonical multiset reordering moved / merged owner rows [firstRow, firstRow+count): pending VARS rows of
    /// those owners get owner firstRow + newRel[old - firstRow], or are dropped when that is -1.
    /// </summary>
    public void RemapVars(int ownerTable, int firstRow, int count, ReadOnlySpan<int> newRel)
    {
        int w = 0;
        for (int i = 0; i < _varCount; i++)
        {
            int o = i * 8;
            int r = _vars[o + 1];
            if (_vars[o] == ownerTable && r >= firstRow && r < firstRow + count)
            {
                int nr = newRel[r - firstRow];
                if (nr < 0)
                {
                    continue; // merged into another instance of the same class
                }
                _vars[o + 1] = firstRow + nr;
                _varKeys[i] = VarKey(ownerTable, firstRow + nr, _vars[o + 2], _vars[o + 3]);
            }
            if (w != i)
            {
                Array.Copy(_vars, o, _vars, w * 8, 8);
                _varKeys[w] = _varKeys[i];
            }
            w++;
        }
        _varCount = w;
    }

    /// <summary>True if a pending VARS row (owner, target, var_id) exists.</summary>
    public bool HasVar(int ownerTable, int ownerRow, int targetRow, int varId)
    {
        long k = VarKey(ownerTable, ownerRow, targetRow, varId);
        for (int i = _varCount - 1; i >= 0; i--)
        {
            if (_varKeys[i] == k)
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Pending VARS rows of one owner (unsorted), for content keys: (row index in staging) list.</summary>
    public int CollectVarsOf(int ownerTable, int ownerRow, Span<int> outIdx)
    {
        int k = 0;
        for (int i = 0; i < _varCount; i++)
        {
            int o = i * 8;
            if (_vars[o] == ownerTable && _vars[o + 1] == ownerRow)
            {
                if (k < outIdx.Length)
                {
                    outIdx[k++] = i;
                }
            }
        }
        return k;
    }

    public ReadOnlySpan<int> StagedVar(int index) => new ReadOnlySpan<int>(_vars, index * 8, 8);

    private static long VarKey(int ownerTable, int ownerRow, int targetRow, int varId)
    {
        return ((long)ownerTable << 52) | ((long)(ownerRow & 0xFFFFF) << 32) | ((long)((targetRow + 1) & 0xFFFF) << 16) | (long)(varId & 0xFFFF);
    }

    private static int[] BuildVarOffCols()
    {
        int[] a = new int[SchemaV1.NTables];
        Array.Fill(a, -1);
        a[T.Cards] = CardC.VarOff;
        a[T.Powers] = PowerC.VarOff;
        a[T.Relics] = RelicC.VarOff;
        a[T.Potions] = PotionC.VarOff;
        a[T.Options] = OptionC.VarOff;
        return a;
    }

    /// <summary>
    /// Lays out the frame. Header fields other than layout ones must be set in <see cref="Header"/> before. With
    /// <paramref name="forecast"/> the FORECAST trailer follows the v1 data (SchemaX1): bytes [0, X0) are those of the same
    /// frame without it except header words FRAME_BYTES and N_TABLES.
    /// </summary>
    public void Build(bool forecast, bool calc, bool structuredRefs = false, bool publicInputsV2 = false, bool calc5Truth = false, bool calc6Truth = false, bool calc6r6Truth = false)
    {
        if (!forecast && _forecastRows != 0)
        {
            throw new InvalidOperationException("FORECAST rows in a frame without the forecast trailer");
        }
        if (!calc && (_calcRows[0] | _calcRows[1] | _calcRows[2]) != 0)
        {
            throw new InvalidOperationException("calc rows in a frame without the calc trailer");
        }
        if (!structuredRefs && _structRefRows != 0)
        {
            throw new InvalidOperationException("STRUCT_REF rows in a frame without the structuredRefs trailer");
        }
        if (!publicInputsV2 && (_pubRunRows | _pubCardMetaRows | _pubFoePassiveRows | _pubCardRowExtraRows) != 0)
        {
            throw new InvalidOperationException("PUB_* rows in a frame without the publicInputsV2 trailer");
        }
        if (!calc5Truth && (_potCalcRows | _cardXCalcRows | _foeCalc5Rows) != 0)
        {
            throw new InvalidOperationException("Calc5 trailer rows in a frame without the calc5Truth trailer");
        }
        if (!calc6Truth && (_foeCalc6Rows | _turnCalc6Rows) != 0)
        {
            throw new InvalidOperationException("Calc6 trailer rows in a frame without the calc6Truth trailer");
        }
        // ---- VARS: sort staged rows, write the table, fill owner slices ----
        int nv = _varCount;
        for (int i = 0; i < nv; i++)
        {
            _varOrder[i] = i;
        }
        // keys are unique per (owner, target, var): an unstable sort is deterministic; a duplicate is an encoder bug
        if (nv > 1)
        {
            Array.Sort(_varKeys, _varOrder, 0, nv);
            for (int i = 1; i < nv; i++)
            {
                if (_varKeys[i] == _varKeys[i - 1])
                {
                    int s = _varOrder[i] * 8;
                    throw new InvalidOperationException($"duplicate VARS row: owner {SchemaV1.TableNames[_vars[s]]}[{_vars[s + 1]}] target {_vars[s + 2]} var {_vars[s + 3]}");
                }
            }
        }
        _rows[T.Vars] = 0;
        int lastOwnerTable = -1, lastOwnerRow = -1, sliceStart = 0;
        for (int i = 0; i < nv; i++)
        {
            int src = _varOrder[i] * 8;
            int r = AddRow(T.Vars);
            Span<int> row = Row(T.Vars, r);
            new ReadOnlySpan<int>(_vars, src, 8).CopyTo(row);
            int ot = row[VarC.OwnerTable], or = row[VarC.OwnerRow];
            if (ot != lastOwnerTable || or != lastOwnerRow)
            {
                CloseSlice(lastOwnerTable, lastOwnerRow, sliceStart, r);
                lastOwnerTable = ot;
                lastOwnerRow = or;
                sliceStart = r;
            }
        }
        CloseSlice(lastOwnerTable, lastOwnerRow, sliceStart, _rows[T.Vars]);

        // ---- STRUCT_REF / PUB_CARD_META owner validation before v1 caps ----
        if (structuredRefs)
        {
            for (int i = 0; i < _structRefRows; i++)
            {
                int o0 = i * SchemaX1.StructRefNCols;
                int ot = _structRefs[o0 + StructRefC.OwnerTable];
                int or = _structRefs[o0 + StructRefC.OwnerRow];
                if ((uint)ot >= (uint)SchemaV1.NTables || (uint)or >= (uint)_rows[ot])
                {
                    throw new InvalidOperationException($"STRUCT_REF owner table={ot} row={or} does not exist");
                }
            }
        }
        if (publicInputsV2)
        {
            for (int i = 0; i < _pubCardMetaRows; i++)
            {
                int o0 = i * SchemaX1.PubCardMetaNCols;
                int ot = _pubCardMeta[o0 + PubCardMetaC.OwnerTable];
                int or = _pubCardMeta[o0 + PubCardMetaC.OwnerRow];
                if ((uint)ot >= (uint)SchemaV1.NTables || (uint)or >= (uint)_rows[ot])
                {
                    throw new InvalidOperationException($"PUB_CARD_META owner table={ot} row={or} does not exist");
                }
            }
            for (int i = 0; i < _pubFoePassiveRows; i++)
            {
                int or = _pubFoePassive[i * SchemaX1.PubFoePassiveNCols + PubFoePassiveC.OwnerRow];
                if ((uint)or >= (uint)_rows[T.Creatures])
                {
                    throw new InvalidOperationException($"PUB_FOE_PASSIVE owner creature row={or} does not exist");
                }
            }
            for (int i = 0; i < _pubCardRowExtraRows; i++)
            {
                int or = _pubCardRowExtra[i * SchemaX1.PubCardRowExtraNCols + PubCardRowExtraC.OwnerCardRow];
                if ((uint)or >= (uint)_rows[T.Cards])
                {
                    throw new InvalidOperationException($"PUB_CARD_ROW_EXTRA owner card row={or} does not exist");
                }
            }
        }

        // ---- caps ----
        for (int t = 0; t < SchemaV1.NTables; t++)
        {
            if (_rows[t] > SchemaV1.MaxRows[t])
            {
                _rows[t] = SchemaV1.MaxRows[t];
                Overflowed = true;
            }
        }
        if (_forecastRows > SchemaX1.ForecastMaxRows)
        {
            _forecastRows = SchemaX1.ForecastMaxRows;
            Overflowed = true;
        }
        int srCount = 0;
        if (structuredRefs)
        {
            for (int i = 0; i < _structRefRows; i++)
            {
                int o0 = i * SchemaX1.StructRefNCols;
                int ot = _structRefs[o0 + StructRefC.OwnerTable];
                int or = _structRefs[o0 + StructRefC.OwnerRow];
                if (or < _rows[ot])
                {
                    _structRefOrder[srCount++] = i;
                }
            }
            for (int i = 1; i < srCount; i++)
            {
                int x = _structRefOrder[i];
                int j = i - 1;
                while (j >= 0 && CompareStructRef(_structRefOrder[j], x) > 0)
                {
                    _structRefOrder[j + 1] = _structRefOrder[j];
                    j--;
                }
                _structRefOrder[j + 1] = x;
            }
            for (int i = 1; i < srCount; i++)
            {
                if (CompareStructRef(_structRefOrder[i - 1], _structRefOrder[i]) == 0)
                {
                    int s = _structRefOrder[i] * SchemaX1.StructRefNCols;
                    throw new InvalidOperationException(
                        $"duplicate STRUCT_REF row: owner {SchemaV1.TableNames[_structRefs[s]]}[{_structRefs[s + 1]}] role {_structRefs[s + 2]} vocab {_structRefs[s + 3]}");
                }
            }
            if (srCount > SchemaX1.StructRefMaxRows)
            {
                srCount = SchemaX1.StructRefMaxRows;
                Overflowed = true;
            }
        }
        int cmCount = 0;
        int fpCount = 0;
        int creCount = 0;
        int mnoCount = 0;
        int pmCount = 0;
        if (publicInputsV2)
        {
            for (int i = 0; i < _pubCardMetaRows; i++)
            {
                int o0 = i * SchemaX1.PubCardMetaNCols;
                int ot = _pubCardMeta[o0 + PubCardMetaC.OwnerTable];
                int or = _pubCardMeta[o0 + PubCardMetaC.OwnerRow];
                if (or < _rows[ot])
                {
                    _pubCardMetaOrder[cmCount++] = i;
                }
            }
            for (int i = 1; i < cmCount; i++)
            {
                int x = _pubCardMetaOrder[i];
                int j = i - 1;
                while (j >= 0 && ComparePubCardMeta(_pubCardMetaOrder[j], x) > 0)
                {
                    _pubCardMetaOrder[j + 1] = _pubCardMetaOrder[j];
                    j--;
                }
                _pubCardMetaOrder[j + 1] = x;
            }
            for (int i = 1; i < cmCount; i++)
            {
                if (ComparePubCardMeta(_pubCardMetaOrder[i - 1], _pubCardMetaOrder[i]) == 0)
                {
                    int s = _pubCardMetaOrder[i] * SchemaX1.PubCardMetaNCols;
                    throw new InvalidOperationException(
                        $"duplicate PUB_CARD_META row: owner {SchemaV1.TableNames[_pubCardMeta[s]]}[{_pubCardMeta[s + 1]}] role {_pubCardMeta[s + 2]} card {_pubCardMeta[s + 3]}");
                }
            }
            if (cmCount > SchemaX1.PubCardMetaMaxRows)
            {
                cmCount = SchemaX1.PubCardMetaMaxRows;
                Overflowed = true;
            }
            for (int i = 0; i < _pubFoePassiveRows; i++)
            {
                int or = _pubFoePassive[i * SchemaX1.PubFoePassiveNCols + PubFoePassiveC.OwnerRow];
                if (or < _rows[T.Creatures])
                {
                    if (fpCount != i)
                    {
                        Array.Copy(_pubFoePassive, i * SchemaX1.PubFoePassiveNCols, _pubFoePassive, fpCount * SchemaX1.PubFoePassiveNCols, SchemaX1.PubFoePassiveNCols);
                    }
                    fpCount++;
                }
            }
            if (fpCount > SchemaX1.PubFoePassiveMaxRows)
            {
                fpCount = SchemaX1.PubFoePassiveMaxRows;
                Overflowed = true;
            }
            for (int i = 0; i < _pubCardRowExtraRows; i++)
            {
                int or = _pubCardRowExtra[i * SchemaX1.PubCardRowExtraNCols + PubCardRowExtraC.OwnerCardRow];
                if (or < _rows[T.Cards])
                {
                    _pubCardRowExtraOrder[creCount++] = i;
                }
            }
            for (int i = 1; i < creCount; i++)
            {
                int x = _pubCardRowExtraOrder[i];
                int j = i - 1;
                while (j >= 0 && ComparePubCardRowExtra(_pubCardRowExtraOrder[j], x) > 0)
                {
                    _pubCardRowExtraOrder[j + 1] = _pubCardRowExtraOrder[j];
                    j--;
                }
                _pubCardRowExtraOrder[j + 1] = x;
            }
            for (int i = 1; i < creCount; i++)
            {
                if (ComparePubCardRowExtra(_pubCardRowExtraOrder[i - 1], _pubCardRowExtraOrder[i]) == 0)
                {
                    int s = _pubCardRowExtraOrder[i] * SchemaX1.PubCardRowExtraNCols;
                    throw new InvalidOperationException(
                        $"duplicate PUB_CARD_ROW_EXTRA row: card[{_pubCardRowExtra[s]}] type={_pubCardRowExtra[s + 2]} rider={_pubCardRowExtra[s + 3]}");
                }
            }
            if (creCount > SchemaX1.PubCardRowExtraMaxRows)
            {
                creCount = SchemaX1.PubCardRowExtraMaxRows;
                Overflowed = true;
            }
            for (int i = 0; i < _pubMapNodeOddsRows; i++)
            {
                int or = _pubMapNodeOdds[i * SchemaX1.PubMapNodeOddsNCols + PubMapNodeOddsC.OwnerMapNodeRow];
                if (or >= 0 && or < _rows[T.MapNodes])
                {
                    if (mnoCount != i)
                    {
                        Array.Copy(_pubMapNodeOdds, i * SchemaX1.PubMapNodeOddsNCols, _pubMapNodeOdds, mnoCount * SchemaX1.PubMapNodeOddsNCols, SchemaX1.PubMapNodeOddsNCols);
                    }
                    mnoCount++;
                }
            }
            if (mnoCount > SchemaX1.PubMapNodeOddsMaxRows)
            {
                mnoCount = SchemaX1.PubMapNodeOddsMaxRows;
                Overflowed = true;
            }
            for (int i = 0; i < _pubParentMenuRows; i++)
            {
                _pubParentMenuOrder[pmCount++] = i;
            }
            for (int i = 1; i < pmCount; i++)
            {
                int x = _pubParentMenuOrder[i];
                int j = i - 1;
                while (j >= 0 && ComparePubParentMenu(_pubParentMenuOrder[j], x) > 0)
                {
                    _pubParentMenuOrder[j + 1] = _pubParentMenuOrder[j];
                    j--;
                }
                _pubParentMenuOrder[j + 1] = x;
            }
            // Deduplicate identical keys defensively if any
            if (pmCount > 1)
            {
                int w = 1;
                for (int i = 1; i < pmCount; i++)
                {
                    if (ComparePubParentMenu(_pubParentMenuOrder[w - 1], _pubParentMenuOrder[i]) != 0)
                    {
                        _pubParentMenuOrder[w++] = _pubParentMenuOrder[i];
                    }
                }
                pmCount = w;
            }
            if (pmCount > SchemaX1.PubParentMenuMaxRows)
            {
                pmCount = SchemaX1.PubParentMenuMaxRows;
                Overflowed = true;
            }
        }
        int pcCount = 0;
        int cxCount = 0;
        int f5Count = 0;
        if (calc5Truth)
        {
            for (int i = 0; i < _potCalcRows; i++)
            {
                int or = _potCalc[i * SchemaX1.PotCalcNCols + PotCalcC.OwnerPotionRow];
                if (or >= 0 && or < _rows[T.Potions])
                {
                    if (pcCount != i)
                    {
                        Array.Copy(_potCalc, i * SchemaX1.PotCalcNCols, _potCalc, pcCount * SchemaX1.PotCalcNCols, SchemaX1.PotCalcNCols);
                    }
                    int bt = _potCalc[pcCount * SchemaX1.PotCalcNCols + PotCalcC.BestTargetRow];
                    if (bt >= _rows[T.Creatures])
                    {
                        _potCalc[pcCount * SchemaX1.PotCalcNCols + PotCalcC.BestTargetRow] = -1;
                    }
                    pcCount++;
                }
            }
            for (int i = 0; i < _cardXCalcRows; i++)
            {
                int or = _cardXCalc[i * SchemaX1.CardXCalcNCols + CardXCalcC.OwnerCardRow];
                if (or >= 0 && or < _rows[T.Cards])
                {
                    if (cxCount != i)
                    {
                        Array.Copy(_cardXCalc, i * SchemaX1.CardXCalcNCols, _cardXCalc, cxCount * SchemaX1.CardXCalcNCols, SchemaX1.CardXCalcNCols);
                    }
                    int bf = _cardXCalc[cxCount * SchemaX1.CardXCalcNCols + CardXCalcC.BestFoeRow];
                    if (bf >= _rows[T.Creatures])
                    {
                        _cardXCalc[cxCount * SchemaX1.CardXCalcNCols + CardXCalcC.BestFoeRow] = -1;
                    }
                    cxCount++;
                }
            }
            for (int i = 0; i < _foeCalc5Rows; i++)
            {
                int or = _foeCalc5[i * SchemaX1.FoeCalc5NCols + FoeCalc5C.OwnerRow];
                if (or >= 0 && or < _rows[T.Creatures])
                {
                    if (f5Count != i)
                    {
                        Array.Copy(_foeCalc5, i * SchemaX1.FoeCalc5NCols, _foeCalc5, f5Count * SchemaX1.FoeCalc5NCols, SchemaX1.FoeCalc5NCols);
                    }
                    f5Count++;
                }
            }
        }
        int f6Count = 0;
        int t6Count = 0;
        if (calc6Truth)
        {
            for (int i = 0; i < _foeCalc6Rows; i++)
            {
                int or = _foeCalc6[i * SchemaX1.FoeCalc6NCols + FoeCalc6C.OwnerRow];
                if (or >= 0 && or < _rows[T.Creatures])
                {
                    if (f6Count != i)
                    {
                        Array.Copy(_foeCalc6, i * SchemaX1.FoeCalc6NCols, _foeCalc6, f6Count * SchemaX1.FoeCalc6NCols, SchemaX1.FoeCalc6NCols);
                    }
                    f6Count++;
                }
            }
            for (int i = 0; i < _turnCalc6Rows; i++)
            {
                int or = _turnCalc6[i * SchemaX1.TurnCalc6NCols + TurnCalc6C.OwnerRow];
                if (or >= 0 && or < _rows[T.Creatures])
                {
                    if (t6Count != i)
                    {
                        Array.Copy(_turnCalc6, i * SchemaX1.TurnCalc6NCols, _turnCalc6, t6Count * SchemaX1.TurnCalc6NCols, SchemaX1.TurnCalc6NCols);
                    }
                    t6Count++;
                }
            }
        }
        int r66Count = calc6r6Truth ? _calc6r6RunRows : 0;
        int f66Count = 0;
        if (calc6r6Truth)
        {
            for (int i = 0; i < _foeCalc6r6Rows; i++)
            {
                int or = _foeCalc6r6[i * SchemaX1.FoeCalc6r6NCols + FoeCalc6r6C.OwnerRow];
                if (or >= 0 && or < _rows[T.Creatures])
                {
                    if (f66Count != i)
                    {
                        Array.Copy(_foeCalc6r6, i * SchemaX1.FoeCalc6r6NCols, _foeCalc6r6, f66Count * SchemaX1.FoeCalc6r6NCols, SchemaX1.FoeCalc6r6NCols);
                    }
                    f66Count++;
                }
            }
        }
        if (Overflowed)
        {
            Header[Hd.Flags] |= FrameFlag.Overflow;
        }

        // ---- layout ----
        int words = SchemaV1.DataOffsetWords;
        for (int t = 0; t < SchemaV1.NTables; t++)
        {
            words += _rows[t] * SchemaV1.NCols[t];
        }
        int x0 = words;
        if (forecast)
        {
            words += SchemaV1.DirStride + _forecastRows * SchemaX1.ForecastNCols;
        }
        int x1 = words;
        if (calc)
        {
            for (int k = 0; k < 3; k++)
            {
                words += SchemaV1.DirStride + _calcRows[k] * CalcCols[k];
            }
        }
        int x2 = words;
        if (structuredRefs)
        {
            words += SchemaV1.DirStride + srCount * SchemaX1.StructRefNCols;
        }
        int x3 = words;
        if (publicInputsV2)
        {
            words += SchemaV1.DirStride + _pubRunRows * SchemaX1.PubRunNCols;
            words += SchemaV1.DirStride + cmCount * SchemaX1.PubCardMetaNCols;
            words += SchemaV1.DirStride + fpCount * SchemaX1.PubFoePassiveNCols;
            words += SchemaV1.DirStride + creCount * SchemaX1.PubCardRowExtraNCols;
            words += SchemaV1.DirStride + mnoCount * SchemaX1.PubMapNodeOddsNCols;
            words += SchemaV1.DirStride + pmCount * SchemaX1.PubParentMenuNCols;
        }
        int x4 = words;
        if (calc5Truth)
        {
            words += SchemaV1.DirStride + pcCount * SchemaX1.PotCalcNCols;
            words += SchemaV1.DirStride + cxCount * SchemaX1.CardXCalcNCols;
            words += SchemaV1.DirStride + f5Count * SchemaX1.FoeCalc5NCols;
        }
        int x5 = words;
        if (calc6Truth)
        {
            words += SchemaV1.DirStride + f6Count * SchemaX1.FoeCalc6NCols;
            words += SchemaV1.DirStride + t6Count * SchemaX1.TurnCalc6NCols;
        }
        int x6 = words;
        if (calc6r6Truth)
        {
            words += SchemaV1.DirStride + r66Count * SchemaX1.Calc6r6RunNCols;
            words += SchemaV1.DirStride + f66Count * SchemaX1.FoeCalc6r6NCols;
        }
        int bytes = words * 4;
        if (_out.Length < bytes)
        {
            _out = new byte[Math.Max(bytes, _out.Length * 2)];
        }
        Span<int> o = MemoryMarshal.Cast<byte, int>(new Span<byte>(_out, 0, bytes));
        Header[Hd.Magic] = SchemaV1.FrameMagic;
        Header[Hd.SchemaVersion] = SchemaV1.Version;
        Header[Hd.FrameBytes] = bytes;
        Header[Hd.NTables] = SchemaV1.NTables + (forecast ? 1 : 0) + (calc ? 3 : 0) + (structuredRefs ? 1 : 0) + (publicInputsV2 ? 6 : 0) + (calc5Truth ? 3 : 0) + (calc6Truth ? 2 : 0) + (calc6r6Truth ? 2 : 0);
        Header[Hd.GlobalLen] = SchemaV1.GlobalLen;
        Header[Hd.NActions] = _rows[T.Actions];
        int pos = SchemaV1.DataOffsetWords;
        for (int t = 0; t < SchemaV1.NTables; t++)
        {
            int n = _rows[t] * SchemaV1.NCols[t];
            Span<int> dst = o.Slice(pos, n);
            new ReadOnlySpan<int>(_data[t], 0, n).CopyTo(dst);
            uint h = Fnv1a(MemoryMarshal.AsBytes(dst));
            int d = SchemaV1.DirOffsetWords + t * SchemaV1.DirStride;
            o[d] = t;
            o[d + 1] = _rows[t];
            o[d + 2] = SchemaV1.NCols[t];
            o[d + 3] = pos * 4;
            o[d + 4] = unchecked((int)h);
            pos += n;
        }
        if (forecast)
        {
            int n = _forecastRows * SchemaX1.ForecastNCols;
            Span<int> dst = o.Slice(x0 + SchemaV1.DirStride, n);
            new ReadOnlySpan<int>(_forecast, 0, n).CopyTo(dst);
            o[x0] = SchemaX1.ForecastTable;
            o[x0 + 1] = _forecastRows;
            o[x0 + 2] = SchemaX1.ForecastNCols;
            o[x0 + 3] = (x0 + SchemaV1.DirStride) * 4;
            o[x0 + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
        }
        if (calc)
        {
            int e = x1;
            for (int k = 0; k < 3; k++)
            {
                int n = _calcRows[k] * CalcCols[k];
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_calc[k], 0, n).CopyTo(dst);
                o[e] = CalcIds[k];
                o[e + 1] = _calcRows[k];
                o[e + 2] = CalcCols[k];
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
        }
        if (structuredRefs)
        {
            int cols = SchemaX1.StructRefNCols;
            int n = srCount * cols;
            Span<int> dst = o.Slice(x2 + SchemaV1.DirStride, n);
            for (int i = 0; i < srCount; i++)
            {
                new ReadOnlySpan<int>(_structRefs, _structRefOrder[i] * cols, cols).CopyTo(dst.Slice(i * cols, cols));
            }
            o[x2] = SchemaX1.StructRefTable;
            o[x2 + 1] = srCount;
            o[x2 + 2] = cols;
            o[x2 + 3] = (x2 + SchemaV1.DirStride) * 4;
            o[x2 + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
        }
        if (publicInputsV2)
        {
            int e = x3;
            // Table 21: PUB_RUN
            {
                int cols = SchemaX1.PubRunNCols;
                int n = _pubRunRows * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_pubRun, 0, n).CopyTo(dst);
                o[e] = SchemaX1.PubRunTable;
                o[e + 1] = _pubRunRows;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
            // Table 22: PUB_CARD_META
            {
                int cols = SchemaX1.PubCardMetaNCols;
                int n = cmCount * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                for (int i = 0; i < cmCount; i++)
                {
                    new ReadOnlySpan<int>(_pubCardMeta, _pubCardMetaOrder[i] * cols, cols).CopyTo(dst.Slice(i * cols, cols));
                }
                o[e] = SchemaX1.PubCardMetaTable;
                o[e + 1] = cmCount;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
            // Table 23: PUB_FOE_PASSIVE
            {
                int cols = SchemaX1.PubFoePassiveNCols;
                int n = fpCount * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_pubFoePassive, 0, n).CopyTo(dst);
                o[e] = SchemaX1.PubFoePassiveTable;
                o[e + 1] = fpCount;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
            // Table 24: PUB_CARD_ROW_EXTRA
            {
                int cols = SchemaX1.PubCardRowExtraNCols;
                int n = creCount * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                for (int i = 0; i < creCount; i++)
                {
                    new ReadOnlySpan<int>(_pubCardRowExtra, _pubCardRowExtraOrder[i] * cols, cols).CopyTo(dst.Slice(i * cols, cols));
                }
                o[e] = SchemaX1.PubCardRowExtraTable;
                o[e + 1] = creCount;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
            // Table 25: PUB_MAP_NODE_ODDS
            {
                int cols = SchemaX1.PubMapNodeOddsNCols;
                int n = mnoCount * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_pubMapNodeOdds, 0, n).CopyTo(dst);
                o[e] = SchemaX1.PubMapNodeOddsTable;
                o[e + 1] = mnoCount;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
            // Table 26: PUB_PARENT_MENU
            {
                int cols = SchemaX1.PubParentMenuNCols;
                int n = pmCount * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                for (int i = 0; i < pmCount; i++)
                {
                    new ReadOnlySpan<int>(_pubParentMenu, _pubParentMenuOrder[i] * cols, cols).CopyTo(dst.Slice(i * cols, cols));
                }
                o[e] = SchemaX1.PubParentMenuTable;
                o[e + 1] = pmCount;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
            }
        }
        if (calc5Truth)
        {
            int e = x4;
            // Table 27: POT_CALC
            {
                int cols = SchemaX1.PotCalcNCols;
                int n = pcCount * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_potCalc, 0, n).CopyTo(dst);
                o[e] = SchemaX1.PotCalcTable;
                o[e + 1] = pcCount;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
            // Table 28: CARD_X_CALC
            {
                int cols = SchemaX1.CardXCalcNCols;
                int n = cxCount * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_cardXCalc, 0, n).CopyTo(dst);
                o[e] = SchemaX1.CardXCalcTable;
                o[e + 1] = cxCount;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
            // Table 29: FOE_CALC5
            {
                int cols = SchemaX1.FoeCalc5NCols;
                int n = f5Count * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_foeCalc5, 0, n).CopyTo(dst);
                o[e] = SchemaX1.FoeCalc5Table;
                o[e + 1] = f5Count;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
            }
        }
        if (calc6Truth)
        {
            int e = x5;
            // Table 30: FOE_CALC6
            {
                int cols = SchemaX1.FoeCalc6NCols;
                int n = f6Count * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_foeCalc6, 0, n).CopyTo(dst);
                o[e] = SchemaX1.FoeCalc6Table;
                o[e + 1] = f6Count;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
            // Table 31: TURN_CALC6
            {
                int cols = SchemaX1.TurnCalc6NCols;
                int n = t6Count * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_turnCalc6, 0, n).CopyTo(dst);
                o[e] = SchemaX1.TurnCalc6Table;
                o[e + 1] = t6Count;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
            }
        }
        if (calc6r6Truth)
        {
            int e = x6;
            // Table 32: CALC6R6_RUN
            {
                int cols = SchemaX1.Calc6r6RunNCols;
                int n = r66Count * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_calc6r6Run, 0, n).CopyTo(dst);
                o[e] = SchemaX1.Calc6r6RunTable;
                o[e + 1] = r66Count;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
                e += SchemaV1.DirStride + n;
            }
            // Table 33: FOE_CALC6R6
            {
                int cols = SchemaX1.FoeCalc6r6NCols;
                int n = f66Count * cols;
                Span<int> dst = o.Slice(e + SchemaV1.DirStride, n);
                new ReadOnlySpan<int>(_foeCalc6r6, 0, n).CopyTo(dst);
                o[e] = SchemaX1.FoeCalc6r6Table;
                o[e + 1] = f66Count;
                o[e + 2] = cols;
                o[e + 3] = (e + SchemaV1.DirStride) * 4;
                o[e + 4] = unchecked((int)Fnv1a(MemoryMarshal.AsBytes(dst)));
            }
        }
        Global.AsSpan().CopyTo(o.Slice(SchemaV1.GlobalOffsetWords, SchemaV1.GlobalLen));
        Header.AsSpan().CopyTo(o.Slice(0, SchemaV1.HeaderLen));
        if (!BitConverter.IsLittleEndian)
        {
            throw new PlatformNotSupportedException("big-endian host");
        }
        _outLength = bytes;
    }

    private void CloseSlice(int ownerTable, int ownerRow, int start, int end)
    {
        if (ownerTable < 0)
        {
            return;
        }
        int vo = VarOffCol[ownerTable];
        if (vo < 0 || ownerRow >= _rows[ownerTable])
        {
            throw new InvalidOperationException($"VARS owner {SchemaV1.TableNames[ownerTable]}[{ownerRow}] does not exist / cannot own VARS");
        }
        Span<int> row = Row(ownerTable, ownerRow);
        row[vo] = start;
        row[vo + 1] = end - start;
    }

    /// <summary>Patches one header word in the already built payload (RESULT / STEP_ID / AUTO_STEPS / HOST_US ...).</summary>
    public void PatchHeader(int index, int value)
    {
        Header[index] = value;
        BinaryPrimitives.WriteInt32LittleEndian(new Span<byte>(_out, index * 4, 4), value);
    }

    /// <summary>Patches one GLOBAL word in the already built payload (GLOBAL is not covered by any hash).</summary>
    public void PatchGlobal(int index, int value)
    {
        Global[index] = value;
        BinaryPrimitives.WriteInt32LittleEndian(new Span<byte>(_out, (SchemaV1.GlobalOffsetWords + index) * 4, 4), value);
    }

    public static uint Fnv1a(ReadOnlySpan<byte> data)
    {
        uint h = SchemaV1.FnvOffsetBasis;
        for (int i = 0; i < data.Length; i++)
        {
            h ^= data[i];
            h *= SchemaV1.FnvPrime;
        }
        return h;
    }
}
