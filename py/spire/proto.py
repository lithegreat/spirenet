"""SpireHost wire protocol: message framing, zero-copy frame parsing, control messages.

Wire format (schema 3.1): every message in both directions is ``[u32 LE length][payload]``.
Host -> Python payloads are frames (OBS / TERMINAL / ERROR); Python -> host payloads are
RESET / STEP / QUIT commands (schema 7.1).

``parse_frame`` returns a :class:`Frame` whose header, global vector, directory and 16
tables are read-only ``np.int32`` views into the received buffer (no copies). A frame of an
episode reset with ``ResetFlag.FORECAST`` carries N_TABLES = 17: the extension table FORECAST
after the v1 data (``Frame.forecast``; notes/forecast/contract.md 2.2); with ``ResetFlag.CALC`` three more
trailer tables TURN / FOE / ROUTE follow (``Frame.turn`` / ``foe`` / ``route``; N_TABLES 16 + [forecast] + 3 * [calc];
notes/calc/contract.md 2.2); with RESET bit 10 (training only) the HDRAW table closes the chain
(``Frame.hdraw``; N_TABLES 16 + [forecast] + 3 * [calc] + [hidden]; notes/critic/contract.md 1.3). The trailer
kinds are read from the chain itself (table ids), since the header count alone is ambiguous (17 = forecast or
hidden, 20 = forecast + calc or calc + hidden).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from itertools import accumulate
from operator import le, mul
from typing import IO, Sequence, Union

import numpy as np
from numpy.typing import NDArray

from .schema import (
    ACTION_SORT_COLS,
    CARD_KEY_COLS,
    CMD_MAGIC,
    DATA_OFFSET,
    DIR_OFFSET,
    DIR_STRIDE,
    DYNAMIC_POINTERS,
    FNV_OFFSET_BASIS,
    FNV_PRIME,
    FORECAST_MAX_ROWS,
    FORECAST_N_COLS,
    FORECAST_TABLE,
    FRAME_MAGIC,
    G_ERROR_CODE,
    GLOBAL_LEN,
    GLOBAL_OFFSET,
    HEADER_LEN,
    MAX_FRAME_BYTES_FORECAST,
    MAX_ROWS,
    MULTISET_ZONES,
    N_COLS,
    N_TABLES,
    N_TABLES_FORECAST,
    POINTERS,
    RESET_FLAGS_DEFAULT,
    SCHEMA_VERSION,
    SLICES,
    VAR_KEY_COLS,
    WORD,
    CALC_MAX_ROWS,
    CALC_N_COLS,
    CALC_TABLES,
    CALC5_MAX_ROWS,
    CALC5_N_COLS,
    CALC5_TABLES,
    CALC6_MAX_ROWS,
    CALC6_N_COLS,
    CALC6_TABLES,
    CALC6R6_CARD_RARITY_MASKED_SENTINEL,
    CALC6R6_MAX_ROWS,
    CALC6R6_N_COLS,
    CALC6R6_RUN_FLAG_VALID_MASK,
    CALC6R6_TABLES,
    Calc6r6RunCol,
    FOE_CALC6R6_FLAG_VALID_MASK,
    FoeCalc6r6Col,
    MAX_FRAME_BYTES_CALC6R6,
    CARD_X_CALC_FLAG_VALID_MASK,
    FOE_CALC5_FLAG_VALID_MASK,
    FOE_CALC6_FLAG_VALID_MASK,
    MAX_FRAME_BYTES_CALC,
    MAX_FRAME_BYTES_CALC5,
    MAX_FRAME_BYTES_CALC6,
    POT_CALC_FLAG_VALID_MASK,
    TURN_CALC6_FLAG_VALID_MASK,
    ACT_DOMINION_FLAG_VALID_MASK,
    HDRAW_MAX_ROWS,
    HDRAW_N_COLS,
    HDRAW_TABLE,
    MAX_FRAME_BYTES_HIDDEN,
    MAX_FRAME_BYTES_PUBLIC_V2,
    MAX_FRAME_BYTES_STRUCT_REF,
    PUB_CARD_META_N_COLS,
    PUB_FOE_PASSIVE_N_COLS,
    PUB_RUN_N_COLS,
    PUB_V2_MAX_ROWS,
    PUB_V2_N_COLS,
    PUB_V2_TABLES,
    STRUCT_REF_MAX_ROWS,
    STRUCT_REF_N_COLS,
    STRUCT_REF_TABLE,
    ActDominion,
    CardXCalcCol,
    CardXSentinel,
    FoeCalc5Col,
    FoeCalc6Col,
    HDrawCol,
    OrbKind6,
    PotCalcCol,
    PubCardMetaCol,
    PubCardMetaRole,
    PubCardRowExtraCol,
    PubCardRowExtraFlag,
    PubFoePassiveCol,
    PubMapNodeOddsCol,
    PubParentMenuCol,
    PubRunCol,
    StructRefCol,
    StructRefRole,
    SurroundedFacing6,
    TurnCalc6Col,
    ActionCol,
    CardCol,
    CellCol,
    CmdType,
    FrameFlag,
    G,
    H,
    MapEdgeCol,
    MapNodeCol,
    MapNodeFlag,
    MsgType,
    Result,
    SchemaError,
    SeatCol,
    Table,
    VarCol,
    Verb,
    ViewMode,
    Zone,
    validate_directory,
)

I32 = NDArray[np.int32]

_LEN = struct.Struct("<I")
_DIR_WORD0 = DIR_OFFSET // WORD
_DIR_WORD1 = _DIR_WORD0 + N_TABLES * DIR_STRIDE
_GLOBAL_WORD0 = GLOBAL_OFFSET // WORD
_U32 = 0xFFFFFFFF
# plain ints: ``int & IntFlag`` dispatches to IntFlag.__rand__ (enum machinery, ~3 us per test)
_F_TERMINAL, _F_OVERFLOW = int(FrameFlag.TERMINAL), int(FrameFlag.OVERFLOW)
_TABLE_IDS = tuple(range(N_TABLES))
_N_COLS_T = tuple(N_COLS)
_MAX_ROWS_T = tuple(int(m) for m in MAX_ROWS)
_ROW_BYTES = tuple(c * WORD for c in N_COLS)
_ACTIONS_T = int(Table.ACTIONS)
# header + directory words in one call (the GLOBAL vector in between is skipped, unpacked lazily)
_PREFIX = struct.Struct(f"<{HEADER_LEN}i{GLOBAL_LEN * WORD}x{N_TABLES * DIR_STRIDE}i")
_D0, _D1 = HEADER_LEN, HEADER_LEN + N_TABLES * DIR_STRIDE  # directory inside the unpacked tuple
_GLOBAL_S = struct.Struct(f"<{GLOBAL_LEN}i")
_FC_DIR = struct.Struct(f"<{DIR_STRIDE}i")  # the FORECAST directory entry at X0 (end of the v1 data)
_FC_ROW_BYTES = FORECAST_N_COLS * WORD
_CC_ROW_BYTES = tuple(c * WORD for c in CALC_N_COLS)
_SR_ROW_BYTES = STRUCT_REF_N_COLS * WORD
_PUB_ROW_BYTES = tuple(c * WORD for c in PUB_V2_N_COLS)
_C5_ROW_BYTES = tuple(c * WORD for c in CALC5_N_COLS)
_C6_ROW_BYTES = tuple(c * WORD for c in CALC6_N_COLS)
_C6R6_ROW_BYTES = tuple(c * WORD for c in CALC6R6_N_COLS)
_HD_ROW_BYTES = HDRAW_N_COLS * WORD
# header N_TABLES -> number of trailer entries (16 + [forecast] + 3 * [calc] + [struct_ref] + (4 or 6) * [pub_v2] + 3 * [calc5] + 2 * [calc6] + 2 * [calc6r6] + [hidden]: 0..19)
_N_TAB_KIND = {N_TABLES + k: k for k in range(20)}
(_H_MAGIC, _H_VERSION, _H_N_TABLES, _H_GLOBAL_LEN, _H_FRAME_BYTES, _H_MSG_TYPE, _H_FLAGS, _H_RESULT, _H_N_ACTIONS,
 _H_EPISODE_ID, _H_STEP_ID, _H_AUTO_STEPS, _H_VOCAB_HASH, _H_CATALOG_HASH) = (
    int(h) for h in (H.MAGIC, H.SCHEMA_VERSION, H.N_TABLES, H.GLOBAL_LEN, H.FRAME_BYTES, H.MSG_TYPE, H.FLAGS, H.RESULT,
                     H.N_ACTIONS, H.EPISODE_ID, H.STEP_ID, H.AUTO_STEPS, H.VOCAB_HASH, H.CATALOG_HASH))
_MSG_OBS, _MSG_TERMINAL, _MSG_ERROR = int(MsgType.OBS), int(MsgType.TERMINAL), int(MsgType.ERROR)
_RES_IN_PROGRESS, _RES_WIN, _RES_ABORTED = int(Result.IN_PROGRESS), int(Result.WIN), int(Result.ABORTED)
_G_KIND, _G_KIND_SUB, _G_N_SEATS = int(G.KIND), int(G.KIND_SUB), int(G.N_SEATS)


class ProtocolError(RuntimeError):
    """The byte stream violates message framing (bad length, EOF inside a message ...)."""


class HashMismatch(SchemaError):
    """A table's FNV-1a content hash does not match the directory."""


# --------------------------------------------------------------------------- hashing


def fnv1a32(data: bytes | bytearray | memoryview) -> int:
    """32-bit FNV-1a (offset basis 2166136261, prime 16777619) as an unsigned int."""
    h = FNV_OFFSET_BASIS
    for b in bytes(data):
        h = ((h ^ b) * FNV_PRIME) & _U32
    return h


# --------------------------------------------------------------------------- frames


class Frame:
    """A parsed host frame. All arrays are read-only int32 views into ``payload``.

    ``fc_rows`` / ``fc_off``: FORECAST row count and first data word (both -1 when the frame has no
    FORECAST trailer); ``forecast`` is the (n, 17) view or None, ``fc_hash`` its directory hash.
    ``cc_rows`` / ``cc_off`` / ``cc_hash``: the same for the calc trailers TURN / FOE / ROUTE (3-tuples, or None
    when the frame has no calc trailer); views ``turn`` / ``foe`` / ``route``.
    ``hd_rows`` / ``hd_off`` / ``hd_hash``: the HDRAW trailer (-1 without it; training only, notes/critic/contract.md
    1.3); ``hdraw`` its (n, 3) view or None; ``hd_entry`` = XH, the word offset of its directory entry (-1 without).

    ``tables[t]`` is an ``(n_rows, N_COLS[t])`` array, or ``None`` for a table elided
    under ``ResetFlag.ELIDE_UNCHANGED`` until :meth:`resolve_elided` fills it in. The numpy views
    (``words``, ``glob``, ``header``, ``directory``, ``tables``) are built on first access: the
    actor's hot path only needs the scalars unpacked at parse time - ``gvals`` (the GLOBAL vector
    as a tuple), ``rows`` / ``offsets`` (row count and first word of each table, ``-1`` rows for an
    elided table) - and the batch tokenizer reads the tables straight from ``payload``.
    """

    __slots__ = (
        "payload", "_words", "_glob", "_gvals", "rows", "offsets", "_tables",
        "msg_type", "episode_id", "step_id", "flags", "result", "n_actions", "auto_steps",
        "vocab_hash", "catalog_hash", "fc_rows", "fc_off", "fc_hash", "cc_rows", "cc_off", "cc_hash",
        "sr_rows", "sr_off", "sr_hash",
        "pub_rows", "pub_off", "pub_hash",
        "c5_rows", "c5_off", "c5_hash",
        "c6_rows", "c6_off", "c6_hash",
        "c6r6_rows", "c6r6_off", "c6r6_hash",
        "hd_rows", "hd_off", "hd_hash", "hd_entry",
    )

    payload: bytes | bytearray | memoryview
    _words: I32 | None
    _glob: I32 | None
    _gvals: tuple[int, ...] | None
    rows: tuple[int, ...]  # directory n_rows per table (-1: elided in this payload)
    offsets: tuple[int, ...]  # directory byte_offset // 4 per table
    _tables: list[I32 | None] | None
    msg_type: int
    episode_id: int
    step_id: int
    flags: int
    result: int
    n_actions: int
    auto_steps: int
    vocab_hash: int
    catalog_hash: int
    fc_rows: int
    fc_off: int
    fc_hash: int
    cc_rows: tuple[int, int, int] | None
    cc_off: tuple[int, int, int] | None
    cc_hash: tuple[int, int, int] | None
    sr_rows: int
    sr_off: int
    sr_hash: int
    pub_rows: tuple[int, ...] | None
    pub_off: tuple[int, ...] | None
    pub_hash: tuple[int, ...] | None
    c5_rows: tuple[int, int, int] | None
    c5_off: tuple[int, int, int] | None
    c5_hash: tuple[int, int, int] | None
    c6_rows: tuple[int, int] | None
    c6_off: tuple[int, int] | None
    c6_hash: tuple[int, int] | None
    c6r6_rows: tuple[int, int] | None
    c6r6_off: tuple[int, int] | None
    c6r6_hash: tuple[int, int] | None
    hd_rows: int
    hd_off: int
    hd_hash: int
    hd_entry: int

    @property
    def words(self) -> I32:
        w = self._words
        if w is None:
            w = np.frombuffer(self.payload, dtype="<i4")
            if w.flags.writeable:
                w.flags.writeable = False
            self._words = w
        return w

    @property
    def gvals(self) -> tuple[int, ...]:
        """The GLOBAL vector as a tuple of ints."""
        g = self._gvals
        if g is None:
            g = self._gvals = _GLOBAL_S.unpack_from(self.payload, GLOBAL_OFFSET)
        return g

    @property
    def glob(self) -> I32:
        g = self._glob
        if g is None:
            g = self._glob = self.words[_GLOBAL_WORD0 : _GLOBAL_WORD0 + GLOBAL_LEN]
        return g

    @property
    def header(self) -> I32:
        return self.words[:HEADER_LEN]

    @property
    def directory(self) -> I32:
        return self.words[_DIR_WORD0:_DIR_WORD1].reshape(N_TABLES, DIR_STRIDE)

    @property
    def tables(self) -> list[I32 | None]:
        t = self._tables
        if t is None:
            w, rows, offs = self.words, self.rows, self.offsets
            t = self._tables = [None if n < 0 else w[o : o + n * c].reshape(n, c)
                                for n, o, c in zip(rows, offs, N_COLS)]
        return t

    @tables.setter
    def tables(self, value: list[I32 | None]) -> None:
        self._tables = value

    @property
    def forecast(self) -> I32 | None:
        """The FORECAST table (n, 17) of a frame with the trailer, else None."""
        if self.fc_rows < 0:
            return None
        o = self.fc_off
        return self.words[o : o + self.fc_rows * FORECAST_N_COLS].reshape(self.fc_rows, FORECAST_N_COLS)

    def calc_table(self, k: int) -> I32 | None:
        """Calc trailer ``k`` (0 TURN, 1 FOE, 2 ROUTE) as an (n, cols) view, or None without the calc trailers."""
        if self.cc_rows is None:
            return None
        assert self.cc_off is not None
        n, o, c = self.cc_rows[k], self.cc_off[k], CALC_N_COLS[k]
        return self.words[o : o + n * c].reshape(n, c)

    @property
    def turn(self) -> I32 | None:
        return self.calc_table(0)

    @property
    def foe(self) -> I32 | None:
        return self.calc_table(1)

    @property
    def route(self) -> I32 | None:
        return self.calc_table(2)

    @property
    def struct_refs(self) -> I32 | None:
        """The STRUCT_REF table (n, 7) of a frame with the Table 20 structured-ref trailer, else None."""
        if self.sr_rows < 0:
            return None
        o = self.sr_off
        return self.words[o : o + self.sr_rows * STRUCT_REF_N_COLS].reshape(self.sr_rows, STRUCT_REF_N_COLS)

    def pub_v2_table(self, k: int) -> I32 | None:
        """Public Inputs v2 trailer ``k`` (0 PUB_RUN, 1 PUB_CARD_META, 2 PUB_FOE_PASSIVE, 3 PUB_CARD_ROW_EXTRA,
        4 PUB_MAP_NODE_ODDS, 5 PUB_PARENT_MENU) view, or None if frame lacks PublicInputsV2."""
        if self.pub_rows is None:
            return None
        assert self.pub_off is not None
        c = PUB_V2_N_COLS[k]
        if k >= len(self.pub_rows):
            return np.zeros((0, c), dtype=np.int32)
        n, o = self.pub_rows[k], self.pub_off[k]
        return self.words[o : o + n * c].reshape(n, c)

    @property
    def pub_run(self) -> I32 | None:
        """The PUB_RUN table (n, 12) of a frame with PublicInputsV2 trailers, else None."""
        return self.pub_v2_table(0)

    @property
    def pub_card_meta(self) -> I32 | None:
        """The PUB_CARD_META table (n, 13) of a frame with PublicInputsV2 trailers, else None."""
        return self.pub_v2_table(1)

    @property
    def pub_foe_passive(self) -> I32 | None:
        """The PUB_FOE_PASSIVE table (n, 5) of a frame with PublicInputsV2 trailers, else None."""
        return self.pub_v2_table(2)

    @property
    def pub_card_row_extra(self) -> I32 | None:
        """The PUB_CARD_ROW_EXTRA table (n, 6) of a frame with PublicInputsV2 trailers, else None."""
        return self.pub_v2_table(3)

    @property
    def pub_map_node_odds(self) -> I32 | None:
        """The PUB_MAP_NODE_ODDS table (n, 7) of a frame with PublicInputsV2 trailers, else None."""
        return self.pub_v2_table(4)

    @property
    def pub_parent_menu(self) -> I32 | None:
        """The PUB_PARENT_MENU table (n, 8) of a frame with PublicInputsV2 trailers, else None."""
        return self.pub_v2_table(5)

    def calc5_table(self, k: int) -> I32 | None:
        """Calc5 trailer ``k`` (0 POT_CALC, 1 CARD_X_CALC, 2 FOE_CALC5) view, or None if frame lacks Calc5."""
        if self.c5_rows is None:
            return None
        assert self.c5_off is not None
        n, o, c = self.c5_rows[k], self.c5_off[k], CALC5_N_COLS[k]
        return self.words[o : o + n * c].reshape(n, c)

    @property
    def pot_calc(self) -> I32 | None:
        """The POT_CALC table (n, 17) of a frame with Calc5 trailers (Table 27), else None."""
        return self.calc5_table(0)

    @property
    def card_x_calc(self) -> I32 | None:
        """The CARD_X_CALC table (n, 8) of a frame with Calc5 trailers (Table 28), else None."""
        return self.calc5_table(1)

    @property
    def foe_calc5(self) -> I32 | None:
        """The FOE_CALC5 table (n, 11) of a frame with Calc5 trailers (Table 29), else None."""
        return self.calc5_table(2)

    def calc6_table(self, k: int) -> I32 | None:
        """Calc6 trailer ``k`` (0 FOE_CALC6, 1 TURN_CALC6) view, or None if frame lacks Calc6."""
        if self.c6_rows is None:
            return None
        assert self.c6_off is not None
        n, o, c = self.c6_rows[k], self.c6_off[k], CALC6_N_COLS[k]
        return self.words[o : o + n * c].reshape(n, c)

    @property
    def foe_calc6(self) -> I32 | None:
        """The FOE_CALC6 table (n, 14) of a frame with Calc6 trailers (Table 30), else None."""
        return self.calc6_table(0)

    @property
    def turn_calc6(self) -> I32 | None:
        """The TURN_CALC6 table (n, 20) of a frame with Calc6 trailers (Table 31), else None."""
        return self.calc6_table(1)

    def calc6r6_table(self, k: int) -> I32 | None:
        """Calc6r6 trailer ``k`` (0 CALC6R6_RUN, 1 FOE_CALC6R6) view, or None if frame lacks Calc6r6."""
        if self.c6r6_rows is None:
            return None
        assert self.c6r6_off is not None
        n, o, c = self.c6r6_rows[k], self.c6r6_off[k], CALC6R6_N_COLS[k]
        return self.words[o : o + n * c].reshape(n, c)

    @property
    def calc6r6_run(self) -> I32 | None:
        """The CALC6R6_RUN table (n, 18) of a frame with Calc6r6 trailers (Table 32), else None."""
        return self.calc6r6_table(0)

    @property
    def foe_calc6r6(self) -> I32 | None:
        """The FOE_CALC6R6 table (n, 8) of a frame with Calc6r6 trailers (Table 33), else None."""
        return self.calc6r6_table(1)

    @property
    def hdraw(self) -> I32 | None:
        """The HDRAW table (n, 3) = (SEAT, POS, OWNER_ROW) of a frame with the hidden trailer, else None."""
        if self.hd_rows < 0:
            return None
        o = self.hd_off
        return self.words[o : o + self.hd_rows * HDRAW_N_COLS].reshape(self.hd_rows, HDRAW_N_COLS)

    @property
    def kind(self) -> int:
        return self.gvals[_G_KIND]

    @property
    def kind_sub(self) -> int:
        return self.gvals[_G_KIND_SUB]

    @property
    def n_seats(self) -> int:
        return self.gvals[_G_N_SEATS]

    @property
    def is_obs(self) -> bool:
        return self.msg_type == _MSG_OBS

    @property
    def is_terminal(self) -> bool:
        return self.msg_type == _MSG_TERMINAL

    @property
    def is_error(self) -> bool:
        return self.msg_type == _MSG_ERROR

    @property
    def error_code(self) -> int:
        """Error code of an ERROR frame (global[0], schema 7.3)."""
        if not self.is_error:
            raise ValueError("not an ERROR frame")
        return self.gvals[G_ERROR_CODE]

    @property
    def overflow(self) -> bool:
        return bool(self.flags & _F_OVERFLOW)

    @property
    def elided(self) -> tuple[int, ...]:
        return tuple(t for t, a in enumerate(self.tables) if a is None)

    def table(self, t: int) -> I32:
        a = self.tables[t]
        if a is None:
            raise ValueError(f"table {Table(t).name} is elided; call resolve_elided(prev) first")
        return a

    @property
    def actions(self) -> I32:
        return self.table(Table.ACTIONS)

    def table_hash(self, t: int) -> int:
        """Directory content hash of table ``t`` (unsigned)."""
        return int(self.directory[t, 4]) & _U32

    def table_bytes(self, t: int) -> memoryview:
        """Raw bytes of table ``t`` inside the payload (zero-copy)."""
        off = int(self.directory[t, 3])
        n = int(self.directory[t, 1]) * N_COLS[t] * WORD
        return memoryview(self.payload)[off : off + n]

    def resolve_elided(self, prev: "Frame") -> None:
        """Replace elided tables with ``prev``'s tables after checking the hashes agree."""
        for t in self.elided:
            src = prev.tables[t]
            if src is None:
                raise SchemaError(f"table {Table(t).name} elided in both frames")
            if prev.table_hash(t) != self.table_hash(t):
                raise HashMismatch(f"elided table {Table(t).name}: hash differs from previous frame")
            self.tables[t] = src

    def __repr__(self) -> str:
        rows = ",".join("-" if a is None else str(a.shape[0]) for a in self.tables)
        return (f"Frame(msg={self.msg_type} kind={self.gvals[0]} ep={self.episode_id} "
                f"step={self.step_id} result={self.result} rows=[{rows}])")


def parse_frame(payload: bytes | bytearray | memoryview, *, verify_hashes: bool = False) -> Frame:
    """Parse one frame payload (without the length prefix) into a zero-copy :class:`Frame`.

    Always validates magic, schema version, header sizes, message type/flags/result
    consistency and the table directory (``schema.validate_directory``). With
    ``verify_hashes`` every table's FNV-1a content hash is recomputed (pure Python,
    roughly 0.1 us per byte; meant for sampled checks and tests).
    """
    n = payload.nbytes if type(payload) is memoryview else len(payload)
    if n < (_DIR_WORD1 * WORD) or n % WORD:
        raise SchemaError(f"frame of {n} bytes is too short or not 4-byte aligned")
    t = _PREFIX.unpack_from(payload, 0)  # header | directory, one C call
    if t[_H_MAGIC] != FRAME_MAGIC:
        raise SchemaError(f"bad frame magic 0x{t[_H_MAGIC] & _U32:08X}")
    if t[_H_VERSION] != SCHEMA_VERSION:
        raise SchemaError(f"schema version {t[_H_VERSION]} != {SCHEMA_VERSION}")
    n_tab = t[_H_N_TABLES]
    kind = _N_TAB_KIND.get(n_tab)
    if kind is None or t[_H_GLOBAL_LEN] != GLOBAL_LEN:
        raise SchemaError(f"header n_tables={n_tab} global_len={t[_H_GLOBAL_LEN]}")
    if t[_H_FRAME_BYTES] != n:
        raise SchemaError(f"header frame_bytes {t[_H_FRAME_BYTES]} != payload length {n}")
    msg = t[_H_MSG_TYPE]
    flags = t[_H_FLAGS]
    result = t[_H_RESULT]
    if msg == _MSG_OBS:
        if flags & _F_TERMINAL or result != _RES_IN_PROGRESS:
            raise SchemaError("OBS frame with terminal flag or a result")
    elif msg == _MSG_TERMINAL:
        if not flags & _F_TERMINAL or not _RES_WIN <= result <= _RES_ABORTED:
            raise SchemaError(f"TERMINAL frame with flags=0x{flags:x} result={result}")
    elif msg != _MSG_ERROR:
        raise SchemaError(f"unknown msg_type {msg}")

    rows = t[_D0 + 1 : _D1 : DIR_STRIDE]
    offs = t[_D0 + 3 : _D1 : DIR_STRIDE]
    end = n  # end of the v1 data: the frame end, or X0 before the trailer chain
    fc_rows = fc_off = fc_hash = -1
    cc_rows = cc_off = cc_hash = None
    sr_rows = sr_off = sr_hash = -1
    pub_rows = pub_off = pub_hash = None
    c5_rows = c5_off = c5_hash = None
    c6_rows = c6_off = c6_hash = None
    c6r6_rows = c6r6_off = c6r6_hash = None
    hd_rows = hd_off = hd_hash = hd_entry = -1
    if n_tab != N_TABLES:
        end = DATA_OFFSET + sum([r * b for r, b in zip(rows, _ROW_BYTES) if r > 0])  # X0 (elided tables count 0)
        x = end
        parsed = 0
        if n < x + _FC_DIR.size:
            raise SchemaError(f"trailer directory entry at {x} beyond the frame ({n} bytes)")
        if _FC_DIR.unpack_from(payload, x)[0] == FORECAST_TABLE:
            tid, fc_rows, fc_cols, off, fc_hash = _FC_DIR.unpack_from(payload, x)
            if (tid != FORECAST_TABLE or fc_cols != FORECAST_N_COLS or not 0 <= fc_rows <= FORECAST_MAX_ROWS
                    or off != x + _FC_DIR.size or n < off + fc_rows * _FC_ROW_BYTES):
                raise SchemaError(f"FORECAST entry ({tid}, {fc_rows}, {fc_cols}, {off}) at X0={x}, frame {n} bytes")
            fc_off = off >> 2
            x = off + fc_rows * _FC_ROW_BYTES
            parsed += 1
        if parsed < kind and x + _FC_DIR.size <= n and _FC_DIR.unpack_from(payload, x)[0] == CALC_TABLES[0]:
            if parsed + len(CALC_TABLES) > kind:
                raise SchemaError(f"header n_tables={n_tab}: insufficient trailer count for calc tables")
            cr, co, ch = [], [], []
            for k, (want, nc, cap) in enumerate(zip(CALC_TABLES, CALC_N_COLS, CALC_MAX_ROWS)):
                if n < x + _FC_DIR.size:
                    raise SchemaError(f"calc directory entry {want} at {x} beyond the frame ({n} bytes)")
                tid, nr, ncols, off, h = _FC_DIR.unpack_from(payload, x)
                if (tid != want or ncols != nc or not 0 <= nr <= cap or off != x + _FC_DIR.size
                        or n < off + nr * _CC_ROW_BYTES[k]):
                    raise SchemaError(f"calc entry ({tid}, {nr}, {ncols}, {off}) at {x}, expected table {want}, "
                                      f"frame {n} bytes")
                cr.append(nr)
                co.append(off >> 2)
                ch.append(h)
                x = off + nr * _CC_ROW_BYTES[k]
            cc_rows, cc_off, cc_hash = (cr[0], cr[1], cr[2]), (co[0], co[1], co[2]), (ch[0], ch[1], ch[2])
            parsed += len(CALC_TABLES)
        if parsed < kind and x + _FC_DIR.size <= n:
            tid, nr, ncols, off, h = _FC_DIR.unpack_from(payload, x)
            if tid == STRUCT_REF_TABLE and ncols == STRUCT_REF_N_COLS:
                if not 0 <= nr <= STRUCT_REF_MAX_ROWS or off != x + _FC_DIR.size or n < off + nr * _SR_ROW_BYTES:
                    raise SchemaError(f"STRUCT_REF entry ({tid}, {nr}, {ncols}, {off}) at {x}, frame {n} bytes")
                sr_rows, sr_off, sr_hash = nr, off >> 2, h
                x = off + nr * _SR_ROW_BYTES
                parsed += 1
        if parsed < kind and x + _FC_DIR.size <= n and _FC_DIR.unpack_from(payload, x)[0] == PUB_V2_TABLES[0]:
            if parsed + 4 > kind:
                raise SchemaError(f"header n_tables={n_tab}: insufficient trailer count for public_inputs_v2 tables")
            pr, po, ph = [], [], []
            # Parse mandatory base block (Tables 21..24), then optional r2 extension block (Tables 25..26).
            for k in range(4):
                want, nc, cap = PUB_V2_TABLES[k], PUB_V2_N_COLS[k], PUB_V2_MAX_ROWS[k]
                if n < x + _FC_DIR.size:
                    raise SchemaError(f"public_inputs_v2 directory entry {want} at {x} beyond the frame ({n} bytes)")
                tid, nr, ncols, off, h = _FC_DIR.unpack_from(payload, x)
                if (tid != want or ncols != nc or not 0 <= nr <= cap or off != x + _FC_DIR.size
                        or n < off + nr * _PUB_ROW_BYTES[k]):
                    raise SchemaError(f"public_inputs_v2 entry ({tid}, {nr}, {ncols}, {off}) at {x}, "
                                      f"expected table {want}, frame {n} bytes")
                pr.append(nr)
                po.append(off >> 2)
                ph.append(h)
                x = off + nr * _PUB_ROW_BYTES[k]
            parsed += 4
            if parsed < kind and x + _FC_DIR.size <= n and _FC_DIR.unpack_from(payload, x)[0] == PUB_V2_TABLES[4]:
                if parsed + 2 > kind:
                    raise SchemaError(f"header n_tables={n_tab}: insufficient trailer count for public_inputs_v2 tables 25-26")
                for k in (4, 5):
                    want, nc, cap = PUB_V2_TABLES[k], PUB_V2_N_COLS[k], PUB_V2_MAX_ROWS[k]
                    if n < x + _FC_DIR.size:
                        raise SchemaError(f"public_inputs_v2 directory entry {want} at {x} beyond the frame ({n} bytes)")
                    tid, nr, ncols, off, h = _FC_DIR.unpack_from(payload, x)
                    if (tid != want or ncols != nc or not 0 <= nr <= cap or off != x + _FC_DIR.size
                            or n < off + nr * _PUB_ROW_BYTES[k]):
                        raise SchemaError(f"public_inputs_v2 entry ({tid}, {nr}, {ncols}, {off}) at {x}, "
                                          f"expected table {want}, frame {n} bytes")
                    pr.append(nr)
                    po.append(off >> 2)
                    ph.append(h)
                    x = off + nr * _PUB_ROW_BYTES[k]
                parsed += 2
            pub_rows = tuple(pr)
            pub_off = tuple(po)
            pub_hash = tuple(ph)
        if parsed < kind and x + _FC_DIR.size <= n and _FC_DIR.unpack_from(payload, x)[0] == CALC5_TABLES[0]:
            if parsed + len(CALC5_TABLES) > kind:
                raise SchemaError(f"header n_tables={n_tab}: insufficient trailer count for Calc5 tables")
            c5r, c5o, c5h = [], [], []
            for k, (want, nc, cap) in enumerate(zip(CALC5_TABLES, CALC5_N_COLS, CALC5_MAX_ROWS)):
                if n < x + _FC_DIR.size:
                    raise SchemaError(f"calc5 directory entry {want} at {x} beyond the frame ({n} bytes)")
                tid, nr, ncols, off, h = _FC_DIR.unpack_from(payload, x)
                if (tid != want or ncols != nc or not 0 <= nr <= cap or off != x + _FC_DIR.size
                        or n < off + nr * _C5_ROW_BYTES[k]):
                    raise SchemaError(f"calc5 entry ({tid}, {nr}, {ncols}, {off}) at {x}, expected table {want}, "
                                      f"frame {n} bytes")
                c5r.append(nr)
                c5o.append(off >> 2)
                c5h.append(h)
                x = off + nr * _C5_ROW_BYTES[k]
            c5_rows, c5_off, c5_hash = (c5r[0], c5r[1], c5r[2]), (c5o[0], c5o[1], c5o[2]), (c5h[0], c5h[1], c5h[2])
            parsed += len(CALC5_TABLES)
        if parsed < kind and x + _FC_DIR.size <= n and _FC_DIR.unpack_from(payload, x)[0] == CALC6_TABLES[0]:
            if parsed + len(CALC6_TABLES) > kind:
                raise SchemaError(f"header n_tables={n_tab}: insufficient trailer count for Calc6 tables")
            c6r, c6o, c6h = [], [], []
            for k, (want, nc, cap) in enumerate(zip(CALC6_TABLES, CALC6_N_COLS, CALC6_MAX_ROWS)):
                if n < x + _FC_DIR.size:
                    raise SchemaError(f"calc6 directory entry {want} at {x} beyond the frame ({n} bytes)")
                tid, nr, ncols, off, h = _FC_DIR.unpack_from(payload, x)
                if (tid != want or ncols != nc or not 0 <= nr <= cap or off != x + _FC_DIR.size
                        or n < off + nr * _C6_ROW_BYTES[k]):
                    raise SchemaError(f"calc6 entry ({tid}, {nr}, {ncols}, {off}) at {x}, expected table {want}, "
                                      f"frame {n} bytes")
                c6r.append(nr)
                c6o.append(off >> 2)
                c6h.append(h)
                x = off + nr * _C6_ROW_BYTES[k]
            c6_rows, c6_off, c6_hash = (c6r[0], c6r[1]), (c6o[0], c6o[1]), (c6h[0], c6h[1])
            parsed += len(CALC6_TABLES)
        if parsed < kind and x + _FC_DIR.size <= n and _FC_DIR.unpack_from(payload, x)[0] == CALC6R6_TABLES[0]:
            if parsed + len(CALC6R6_TABLES) > kind:
                raise SchemaError(f"header n_tables={n_tab}: insufficient trailer count for Calc6r6 tables")
            r6r, r6o, r6h = [], [], []
            for k, (want, nc, cap) in enumerate(zip(CALC6R6_TABLES, CALC6R6_N_COLS, CALC6R6_MAX_ROWS)):
                if n < x + _FC_DIR.size:
                    raise SchemaError(f"calc6r6 directory entry {want} at {x} beyond the frame ({n} bytes)")
                tid, nr, ncols, off, h = _FC_DIR.unpack_from(payload, x)
                if (tid != want or ncols != nc or not 0 <= nr <= cap or off != x + _FC_DIR.size
                        or n < off + nr * _C6R6_ROW_BYTES[k]):
                    raise SchemaError(f"calc6r6 entry ({tid}, {nr}, {ncols}, {off}) at {x}, expected table {want}, "
                                      f"frame {n} bytes")
                r6r.append(nr)
                r6o.append(off >> 2)
                r6h.append(h)
                x = off + nr * _C6R6_ROW_BYTES[k]
            c6r6_rows, c6r6_off, c6r6_hash = (r6r[0], r6r[1]), (r6o[0], r6o[1]), (r6h[0], r6h[1])
            parsed += len(CALC6R6_TABLES)
        if parsed < kind and x + _FC_DIR.size <= n:
            tid, nr, ncols, off, h = _FC_DIR.unpack_from(payload, x)
            if tid == HDRAW_TABLE and ncols == HDRAW_N_COLS:
                if not 0 <= nr <= HDRAW_MAX_ROWS or off != x + _FC_DIR.size or n < off + nr * _HD_ROW_BYTES:
                    raise SchemaError(f"HDRAW entry ({tid}, {nr}, {ncols}, {off}) at {x}, frame {n} bytes")
                hd_rows, hd_off, hd_hash, hd_entry = nr, off >> 2, h, x >> 2
                x = off + nr * _HD_ROW_BYTES
                parsed += 1
        if parsed != kind:
            raise SchemaError(f"header n_tables={n_tab}: parsed {parsed} of {kind} trailer entries at {x}/{n}")
        if x != n:
            raise SchemaError(f"trailer chain ends at {x}, frame has {n} bytes")
    # Fast path of schema.validate_directory (identical acceptance for frames without elided
    # tables, checked tuple-wise at C speed); anything else goes through the full validator, which
    # raises the precise error or accepts the elided layout.
    if not (t[_D0:_D1:DIR_STRIDE] == _TABLE_IDS
            and t[_D0 + 2 : _D1 : DIR_STRIDE] == _N_COLS_T
            and min(rows) >= 0 and all(map(le, rows, _MAX_ROWS_T))
            and tuple(accumulate(map(mul, rows, _ROW_BYTES), initial=DATA_OFFSET)) == offs + (end,)):
        validate_directory(t[_D0:_D1], end, flags)
    n_act = rows[_ACTIONS_T]
    if n_act >= 0 and t[_H_N_ACTIONS] != n_act:
        raise SchemaError(f"header n_actions {t[_H_N_ACTIONS]} != ACTIONS rows {n_act}")

    f = Frame()
    f.payload = payload
    f._words = f._glob = f._gvals = f._tables = None
    f.rows = rows
    f.offsets = tuple([o >> 2 for o in offs])
    f.msg_type = msg
    f.episode_id = t[_H_EPISODE_ID]
    f.step_id = t[_H_STEP_ID]
    f.flags = flags
    f.result = result
    f.n_actions = t[_H_N_ACTIONS]
    f.auto_steps = t[_H_AUTO_STEPS]
    f.vocab_hash = t[_H_VOCAB_HASH]
    f.catalog_hash = t[_H_CATALOG_HASH]
    f.fc_rows, f.fc_off, f.fc_hash = fc_rows, fc_off, fc_hash
    f.cc_rows, f.cc_off, f.cc_hash = cc_rows, cc_off, cc_hash
    f.sr_rows, f.sr_off, f.sr_hash = sr_rows, sr_off, sr_hash
    f.pub_rows, f.pub_off, f.pub_hash = pub_rows, pub_off, pub_hash
    f.c5_rows, f.c5_off, f.c5_hash = c5_rows, c5_off, c5_hash
    f.c6_rows, f.c6_off, f.c6_hash = c6_rows, c6_off, c6_hash
    f.c6r6_rows, f.c6r6_off, f.c6r6_hash = c6r6_rows, c6r6_off, c6r6_hash
    f.hd_rows, f.hd_off, f.hd_hash, f.hd_entry = hd_rows, hd_off, hd_hash, hd_entry
    if verify_hashes:
        verify_table_hashes(f)
    return f


def verify_table_hashes(f: Frame) -> None:
    """Recompute every present table's FNV-1a hash; raise :class:`HashMismatch` on mismatch."""
    for t in range(N_TABLES):
        if f.tables[t] is None:
            continue
        got = fnv1a32(f.table_bytes(t))
        if got != f.table_hash(t):
            raise HashMismatch(f"table {Table(t).name}: fnv1a {got:#010x} != directory {f.table_hash(t):#010x}")
    if f.fc_rows >= 0:
        o = f.fc_off * WORD
        got = fnv1a32(memoryview(f.payload)[o : o + f.fc_rows * _FC_ROW_BYTES])
        if got != f.fc_hash & _U32:
            raise HashMismatch(f"table FORECAST: fnv1a {got:#010x} != directory {f.fc_hash & _U32:#010x}")
    if f.cc_rows is not None:
        assert f.cc_off is not None and f.cc_hash is not None
        for k, tid in enumerate(CALC_TABLES):
            o = f.cc_off[k] * WORD
            got = fnv1a32(memoryview(f.payload)[o : o + f.cc_rows[k] * _CC_ROW_BYTES[k]])
            if got != f.cc_hash[k] & _U32:
                raise HashMismatch(f"calc table {tid}: fnv1a {got:#010x} != directory {f.cc_hash[k] & _U32:#010x}")
    if f.sr_rows >= 0:
        o = f.sr_off * WORD
        got = fnv1a32(memoryview(f.payload)[o : o + f.sr_rows * _SR_ROW_BYTES])
        if got != f.sr_hash & _U32:
            raise HashMismatch(f"table STRUCT_REF: fnv1a {got:#010x} != directory {f.sr_hash & _U32:#010x}")
    if f.pub_rows is not None:
        assert f.pub_off is not None and f.pub_hash is not None
        for k in range(len(f.pub_rows)):
            tid = PUB_V2_TABLES[k]
            o = f.pub_off[k] * WORD
            got = fnv1a32(memoryview(f.payload)[o : o + f.pub_rows[k] * _PUB_ROW_BYTES[k]])
            if got != f.pub_hash[k] & _U32:
                raise HashMismatch(f"public_inputs_v2 table {tid}: fnv1a {got:#010x} != directory {f.pub_hash[k] & _U32:#010x}")
    if f.c5_rows is not None:
        assert f.c5_off is not None and f.c5_hash is not None
        for k, tid in enumerate(CALC5_TABLES):
            o = f.c5_off[k] * WORD
            got = fnv1a32(memoryview(f.payload)[o : o + f.c5_rows[k] * _C5_ROW_BYTES[k]])
            if got != f.c5_hash[k] & _U32:
                raise HashMismatch(f"calc5 table {tid}: fnv1a {got:#010x} != directory {f.c5_hash[k] & _U32:#010x}")
    if f.c6_rows is not None:
        assert f.c6_off is not None and f.c6_hash is not None
        for k, tid in enumerate(CALC6_TABLES):
            o = f.c6_off[k] * WORD
            got = fnv1a32(memoryview(f.payload)[o : o + f.c6_rows[k] * _C6_ROW_BYTES[k]])
            if got != f.c6_hash[k] & _U32:
                raise HashMismatch(f"calc6 table {tid}: fnv1a {got:#010x} != directory {f.c6_hash[k] & _U32:#010x}")
    if f.c6r6_rows is not None:
        assert f.c6r6_off is not None and f.c6r6_hash is not None
        for k, tid in enumerate(CALC6R6_TABLES):
            o = f.c6r6_off[k] * WORD
            got = fnv1a32(memoryview(f.payload)[o : o + f.c6r6_rows[k] * _C6R6_ROW_BYTES[k]])
            if got != f.c6r6_hash[k] & _U32:
                raise HashMismatch(f"calc6r6 table {tid}: fnv1a {got:#010x} != directory {f.c6r6_hash[k] & _U32:#010x}")
    if f.hd_rows >= 0:
        o = f.hd_off * WORD
        got = fnv1a32(memoryview(f.payload)[o : o + f.hd_rows * _HD_ROW_BYTES])
        if got != f.hd_hash & _U32:
            raise HashMismatch(f"table HDRAW: fnv1a {got:#010x} != directory {f.hd_hash & _U32:#010x}")


# --------------------------------------------------------------------------- message framing


def read_message(stream: IO[bytes], max_bytes: int = MAX_FRAME_BYTES_CALC6R6) -> bytearray | None:
    """Read exactly one length-prefixed message from a binary stream.

    Returns the payload, or ``None`` on a clean EOF at a message boundary. Raises
    :class:`ProtocolError` on EOF inside a message or a length above ``max_bytes``.
    Works on unbuffered pipes (short reads are retried).
    """
    head = _read_exact(stream, _LEN.size, eof_ok=True)
    if head is None:
        return None
    (n,) = _LEN.unpack(head)
    if n > max_bytes:
        raise ProtocolError(f"message length {n} exceeds limit {max_bytes}")
    body = _read_exact(stream, n, eof_ok=False)
    assert body is not None
    return body


def _read_exact(stream: IO[bytes], n: int, *, eof_ok: bool) -> bytearray | None:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = stream.readinto(view[got:])  # type: ignore[attr-defined]
        if not k:
            if got == 0 and eof_ok:
                return None
            raise ProtocolError(f"EOF after {got} of {n} bytes")
        got += k
    return buf


def frame_message(payload: bytes | bytearray | memoryview) -> bytes:
    """Prefix ``payload`` with its u32 LE length."""
    return _LEN.pack(len(payload)) + bytes(payload)


def write_message(stream: IO[bytes], message: bytes) -> None:
    """Write an already length-prefixed message completely (handles short writes)."""
    view = memoryview(message)
    while view:
        k = stream.write(view)
        if k is None:  # non-blocking raw stream with nothing written
            continue
        view = view[k:]
    stream.flush()


# --------------------------------------------------------------------------- control messages

# Payload layouts (schema 7.1); seed_lo / seed_hi are packed as uint32 (same bytes as int32).
_RESET = struct.Struct("<11i2I3i")
_STEP = struct.Struct("<4i")
_QUIT = struct.Struct("<2i")
_STEP_MSG = struct.Struct("<I4i")  # length prefix + STEP payload in one pack
_CMD_STEP = int(CmdType.STEP)
_INT32_MIN, _INT32_MAX = -(1 << 31), (1 << 31) - 1


@dataclass(frozen=True)
class ResetCmd:
    """RESET (schema 7.1). ``characters`` are ``character`` vocab ids, one per seat (1-4).

    ``max_decisions`` (word 14, errata-v1 P-2): this episode's policy-decision cap; 0 = the host's
    ``--max-decisions`` default. Reaching it ends the episode with TERMINAL(LOSS, DECISION_CAP).
    """

    characters: tuple[int, ...]
    ascension: int = 0
    seed: int | None = None
    view_mode: int = ViewMode.TEAM
    view_seat: int = -1
    flags: int = int(RESET_FLAGS_DEFAULT)
    max_decisions: int = 0

    def __post_init__(self) -> None:
        if not 1 <= len(self.characters) <= 4:
            raise ValueError(f"need 1-4 seats, got {len(self.characters)}")
        if any(c < 0 for c in self.characters):
            raise ValueError("character vocab ids must be >= 0")
        if self.ascension < 0:
            raise ValueError("ascension must be >= 0")
        if self.seed is not None and not 0 <= self.seed < (1 << 64):
            raise ValueError("seed must be a 64-bit unsigned integer")
        if not 0 <= self.max_decisions <= _INT32_MAX:
            raise ValueError("max_decisions must be in [0, 2**31)")
        if self.view_mode == ViewMode.TEAM:
            if self.view_seat != -1:
                raise ValueError("TEAM view requires view_seat == -1")
        elif self.view_mode == ViewMode.SEAT:
            if not 0 <= self.view_seat < len(self.characters):
                raise ValueError(f"SEAT view requires 0 <= view_seat < {len(self.characters)}")
        else:
            raise ValueError(f"unknown view_mode {self.view_mode}")

    @property
    def n_seats(self) -> int:
        return len(self.characters)


@dataclass(frozen=True)
class StepCmd:
    step_id: int
    action_index: int


@dataclass(frozen=True)
class QuitCmd:
    pass


Command = Union[ResetCmd, StepCmd, QuitCmd]


def encode_reset(cmd: ResetCmd) -> bytes:
    """Complete wire message (length prefix included) for RESET."""
    chars = list(cmd.characters) + [0] * (4 - len(cmd.characters))
    seed = cmd.seed or 0
    return _LEN.pack(_RESET.size) + _RESET.pack(
        CMD_MAGIC, CmdType.RESET, cmd.n_seats, cmd.view_mode, cmd.view_seat,
        cmd.ascension, *chars, int(cmd.seed is not None), seed & _U32, seed >> 32, cmd.flags, cmd.max_decisions, 0,
    )


def encode_step(step_id: int, action_index: int) -> bytes:
    """Complete wire message (length prefix included) for STEP."""
    if not (_INT32_MIN <= step_id <= _INT32_MAX and _INT32_MIN <= action_index <= _INT32_MAX):
        raise ValueError("step_id / action_index out of int32 range")
    return _STEP_MSG.pack(_STEP.size, CMD_MAGIC, _CMD_STEP, step_id, action_index)


def encode_quit() -> bytes:
    """Complete wire message (length prefix included) for QUIT."""
    return _LEN.pack(_QUIT.size) + _QUIT.pack(CMD_MAGIC, CmdType.QUIT)


def decode_command(payload: bytes | bytearray | memoryview) -> Command:
    """Decode a Python -> host command payload (host side / fake hosts)."""
    n = len(payload)
    if n < 8 or n % 4:
        raise ProtocolError(f"command of {n} bytes")
    magic, ctype = struct.unpack_from("<Ii", payload)
    if magic != CMD_MAGIC:
        raise ProtocolError(f"bad command magic 0x{magic:08X}")
    if ctype == CmdType.RESET and n == _RESET.size:
        v = _RESET.unpack_from(payload)
        n_seats, view_mode, view_seat, asc = v[2:6]
        if not 1 <= n_seats <= 4:
            raise ProtocolError(f"RESET with n_seats={n_seats}")
        present, lo, hi, flags, max_dec = v[10:15]
        try:
            return ResetCmd(
                characters=tuple(v[6 : 6 + n_seats]), ascension=asc,
                seed=(lo | (hi << 32)) if present else None,
                view_mode=view_mode, view_seat=view_seat, flags=flags, max_decisions=max_dec,
            )
        except ValueError as e:
            raise ProtocolError(f"invalid RESET: {e}") from e
    if ctype == CmdType.STEP and n == _STEP.size:
        _, _, step_id, idx = _STEP.unpack_from(payload)
        return StepCmd(step_id, idx)
    if ctype == CmdType.QUIT and n == _QUIT.size:
        return QuitCmd()
    raise ProtocolError(f"unknown command type {ctype} / length {n}")


# --------------------------------------------------------------------------- semantic checks (schema 14.5)


def card_content_key(card_row: Sequence[int], var_rows: NDArray[np.integer] | None) -> tuple[int, ...]:
    """Multiset content key of a CARDS row (schema 5.2.3).

    Row columns minus pos/count/var_off/var_cnt/link_row/sel_count, followed by the
    instance's VARS rows sorted by (target_row, var_id), each contributing
    (var_id, target_row, shown, base, enchanted, flags). Compared as int32 tuples.
    """
    key = [int(card_row[c]) for c in CARD_KEY_COLS]
    if var_rows is not None and len(var_rows):
        v = np.asarray(var_rows)
        order = np.lexsort((v[:, VarCol.VAR_ID], v[:, VarCol.TARGET_ROW]))
        key.extend(v[order][:, VAR_KEY_COLS].ravel().tolist())
    return tuple(key)


def strictly_ascending(keys: NDArray[np.integer]) -> NDArray[np.bool_]:
    """For each consecutive row pair of ``keys`` (n, k): True iff row i < row i+1 lexicographically."""
    if keys.shape[0] < 2:
        return np.ones(0, dtype=bool)
    d = np.diff(keys.astype(np.int64), axis=0)
    nz = d != 0
    first = nz.argmax(axis=1)
    return nz.any(axis=1) & (d[np.arange(d.shape[0]), first] > 0)


def frame_problems(f: Frame) -> list[str]:
    """Deep consistency checks of a frame (schema 14.5); returns a list of problems.

    Pointer and CSR-slice bounds, slice ownership (every VARS/POWERS/INTENTS/REFS row
    claimed by exactly one owner slice that names it), canonical orders (VARS, ACTIONS,
    MAP_EDGES, MAP_NODES, CELLS, multiset zones) and SEATS/ACTIONS counts.
    """
    if f.elided:
        return [f"elided tables {f.elided} must be resolved before checking"]
    T: list[I32] = [f.table(t) for t in range(N_TABLES)]
    n = np.array([a.shape[0] for a in T], dtype=np.int64)
    out: list[str] = []

    for (t, col), tgt in POINTERS.items():
        v = T[t][:, col]
        if v.size and ((v < -1) | (v >= n[tgt])).any():
            out.append(f"{Table(t).name}.{col}: pointer outside [-1, {n[tgt]}) of {Table(tgt).name}")
    for t, tcol, rcol in DYNAMIC_POINTERS:
        a = T[t]
        if not a.shape[0]:
            continue
        tt, rr = a[:, tcol], a[:, rcol]
        if ((tt < -1) | (tt >= N_TABLES)).any():
            out.append(f"{Table(t).name}.{tcol}: table id out of range")
            continue
        has = tt >= 0
        lim = n[np.where(has, tt, 0)]
        if (has & ((rr < 0) | (rr >= lim))).any():
            out.append(f"{Table(t).name}.{rcol}: row outside referenced table")

    claimed = {s.child: np.zeros(n[s.child], dtype=np.int64) for s in SLICES}
    for s in SLICES:
        own, child = T[s.owner], T[s.child]
        off, cnt = own[:, s.off_col].astype(np.int64), own[:, s.cnt_col].astype(np.int64)
        name = f"{Table(s.owner).name}->{Table(s.child).name}"
        if (cnt < 0).any():
            out.append(f"{name}: negative count")
            continue
        zero = cnt == 0
        if (off[zero] != -1).any():
            out.append(f"{name}: cnt=0 with off != -1")
        nz = ~zero
        o, c = off[nz], cnt[nz]
        if ((o < 0) | (o + c > n[s.child])).any():
            out.append(f"{name}: slice out of bounds")
            continue
        total = int(c.sum())
        if not total:
            continue
        rows = np.arange(total) - np.repeat(np.cumsum(c) - c, c) + np.repeat(o, c)
        owners = np.repeat(np.flatnonzero(nz), c)
        if (child[rows, s.child_owner_row_col] != owners).any():
            out.append(f"{name}: child rows do not name their owner row")
        if s.child_owner_table_col is not None and (child[rows, s.child_owner_table_col] != s.owner).any():
            out.append(f"{name}: child rows do not name their owner table")
        np.add.at(claimed[s.child], rows, 1)
    for child_t, cl in claimed.items():
        if (cl != 1).any():
            out.append(f"{child_t.name}: {(cl == 0).sum()} unclaimed, {(cl > 1).sum()} multiply claimed rows")

    v = T[Table.VARS]
    if not strictly_ascending(v[:, [VarCol.OWNER_TABLE, VarCol.OWNER_ROW, VarCol.TARGET_ROW, VarCol.VAR_ID]]).all():
        out.append("VARS not strictly ascending by (owner_table, owner_row, target_row, var_id)")
    a = T[Table.ACTIONS]
    if not strictly_ascending(a[:, list(ACTION_SORT_COLS)]).all():
        out.append("ACTIONS not in canonical strictly ascending order")
    if a.shape[0] and ((a[:, ActionCol.VERB] <= Verb.INVALID) | (a[:, ActionCol.VERB] > max(Verb))).any():
        out.append("ACTIONS: invalid verb")
    n_seats = f.n_seats if f.is_obs or f.is_terminal else 0
    if a.shape[0] and ((a[:, ActionCol.SEAT] < 0) | (a[:, ActionCol.SEAT] >= n_seats)).any():
        out.append("ACTIONS: seat out of range")
    if f.is_obs and not a.shape[0]:
        out.append("OBS frame without legal actions")
    if f.is_terminal and a.shape[0]:
        out.append("TERMINAL frame with actions")
    e = T[Table.MAP_EDGES]
    if not strictly_ascending(e[:, [MapEdgeCol.FROM_NODE_ROW, MapEdgeCol.TO_NODE_ROW]]).all():
        out.append("MAP_EDGES not strictly ascending")
    m = T[Table.MAP_NODES]
    boss = (m[:, MapNodeCol.FLAGS] & (MapNodeFlag.BOSS | MapNodeFlag.SECOND_BOSS)) != 0
    n_boss = int(boss.sum())
    if n_boss and not boss[m.shape[0] - n_boss :].all():
        out.append("MAP_NODES: boss nodes not last")
    regular = m[~boss]
    if not strictly_ascending(regular[:, [MapNodeCol.ROW, MapNodeCol.COL]]).all():
        out.append("MAP_NODES not ascending by (row, col)")
    cells = T[Table.CELLS]
    if cells.shape[0] and not strictly_ascending(cells[:, [CellCol.Y, CellCol.X]]).all():
        out.append("CELLS not ascending by (y, x)")
    seats = T[Table.SEATS]
    if seats.shape[0]:
        if seats.shape[0] != n_seats:
            out.append(f"SEATS has {seats.shape[0]} rows, global n_seats={n_seats}")
        if (seats[:, SeatCol.SEAT] != np.arange(seats.shape[0])).any():
            out.append("SEATS not one row per seat in seat order")
    out.extend(_draw_known_pos_problems(T[Table.CARDS], seats))
    out.extend(_multiset_problems(T[Table.CARDS], v))
    if f.sr_rows >= 0:
        out.extend(struct_ref_problems(f))
    if f.pub_rows is not None:
        out.extend(public_inputs_v2_problems(f))
    if f.c5_rows is not None:
        out.extend(calc5_problems(f))
    if f.c6_rows is not None:
        out.extend(calc6_problems(f))
    if f.hd_rows >= 0:
        out.extend(hdraw_problems(f))
    return out


def struct_ref_problems(f: Frame) -> list[str]:
    """Invariants of the STRUCT_REF table (Table 20, STRUCTURED_OBS_CONTRACT.md)."""
    sr = f.struct_refs
    assert sr is not None, "frame without the STRUCT_REF trailer"
    out: list[str] = []
    if not sr.shape[0]:
        return out
    keys = sr[:, [StructRefCol.OWNER_TABLE, StructRefCol.OWNER_ROW, StructRefCol.ROLE,
                  StructRefCol.VOCAB_ID, StructRefCol.UPGRADE_LEVEL, StructRefCol.ENCHANT_ID]]
    if sr.shape[0] > 1 and not strictly_ascending(keys).all():
        out.append("STRUCT_REF not strictly ascending by (OWNER_TABLE, OWNER_ROW, ROLE, VOCAB_ID, UPGRADE_LEVEL, ENCHANT_ID)")
    ot = sr[:, StructRefCol.OWNER_TABLE]
    orow = sr[:, StructRefCol.OWNER_ROW]
    if ((ot < 0) | (ot >= N_TABLES)).any():
        out.append("STRUCT_REF: OWNER_TABLE out of range")
    else:
        n = np.array([f.table(t).shape[0] for t in range(N_TABLES)], dtype=np.int64)
        if ((orow < 0) | (orow >= n[ot])).any():
            out.append("STRUCT_REF: OWNER_ROW outside owner table")
    role = sr[:, StructRefCol.ROLE]
    if ((role < int(min(StructRefRole))) | (role > int(max(StructRefRole)))).any():
        out.append("STRUCT_REF: invalid ROLE")
    if (sr[:, StructRefCol.UPGRADE_LEVEL] < 0).any():
        out.append("STRUCT_REF: negative UPGRADE_LEVEL")
    if (sr[:, StructRefCol.ENCHANT_ID] < 0).any():
        out.append("STRUCT_REF: negative ENCHANT_ID")
    if (sr[:, StructRefCol.COUNT] < 1).any():
        out.append("STRUCT_REF: COUNT < 1")
    return out


def public_inputs_v2_problems(f: Frame) -> list[str]:
    """Invariants of Tables 21-24 (PUB_RUN, PUB_CARD_META, PUB_FOE_PASSIVE, PUB_CARD_ROW_EXTRA; CONTRACT_INPUT_1129.md)."""
    pr, pcm, pf, pce = f.pub_run, f.pub_card_meta, f.pub_foe_passive, f.pub_card_row_extra
    assert pr is not None and pcm is not None and pf is not None and pce is not None, "frame without PublicInputsV2 trailers"
    out: list[str] = []
    if pr.shape[0] > 1:
        out.append(f"PUB_RUN: {pr.shape[0]} rows > 1")
    elif pr.shape[0] == 1:
        r = pr[0]
        for col in (PubRunCol.REMOVALS_USED, PubRunCol.NEXT_REMOVAL_PRICE, PubRunCol.ACT_NORMAL_VISITED,
                    PubRunCol.ACT_ELITE_VISITED, PubRunCol.ACT_WEAK_POOL_LEN,
                    PubRunCol.LAST_NORMAL_ENCOUNTER, PubRunCol.LAST_ELITE_ENCOUNTER):
            if int(r[col]) < 0:
                out.append(f"PUB_RUN: negative {col.name}")
        probs = r[PubRunCol.UNK_PROB_MONSTER : PubRunCol.UNK_PROB_EVENT + 1].astype(np.int64)
        if ((probs < 0) | (probs > 10000)).any():
            out.append("PUB_RUN: unknown room prob outside [0, 10000]")
        elif int(probs.sum()) != 10000:
            out.append(f"PUB_RUN: unknown room probs sum to {int(probs.sum())} != 10000")
    if pcm.shape[0]:
        if pcm.shape[0] > 1 and not strictly_ascending(pcm[:, : PubCardMetaCol.COUNT]).all():
            out.append("PUB_CARD_META not strictly ascending by cols 0..11")
        ot = pcm[:, PubCardMetaCol.OWNER_TABLE]
        orow = pcm[:, PubCardMetaCol.OWNER_ROW]
        if ((ot != int(Table.RELICS)) & (ot != int(Table.POWERS))).any():
            out.append("PUB_CARD_META: OWNER_TABLE must be RELICS or POWERS")
        else:
            n = np.array([f.table(t).shape[0] for t in range(N_TABLES)], dtype=np.int64)
            if ((orow < 0) | (orow >= n[ot])).any():
                out.append("PUB_CARD_META: OWNER_ROW outside owner table")
        role = pcm[:, PubCardMetaCol.ROLE]
        if ((role < int(min(PubCardMetaRole))) | (role > int(max(PubCardMetaRole)))).any():
            out.append("PUB_CARD_META: invalid ROLE")
        else:
            want_rel = (role == int(PubCardMetaRole.HISTORY_COURSE_ATTACK)) | (role == int(PubCardMetaRole.RELIC_STORED_CARD))
            want_pow = (role == int(PubCardMetaRole.POWER_STOLEN_CARD)) | (role == int(PubCardMetaRole.POWER_NIGHTMARE_CARD))
            if (want_rel & (ot != int(Table.RELICS))).any() or (want_pow & (ot != int(Table.POWERS))).any():
                out.append("PUB_CARD_META: ROLE/OWNER_TABLE mismatch")
        if (pcm[:, PubCardMetaCol.CARD_ID] <= 0).any():
            out.append("PUB_CARD_META: CARD_ID <= 0")
        if (pcm[:, PubCardMetaCol.UPGRADE_LEVEL] < 0).any():
            out.append("PUB_CARD_META: negative UPGRADE_LEVEL")
        if (pcm[:, PubCardMetaCol.ENCHANT_ID] < 0).any():
            out.append("PUB_CARD_META: negative ENCHANT_ID")
        if (pcm[:, PubCardMetaCol.ENCHANT_AMOUNT] < -1).any():
            out.append("PUB_CARD_META: ENCHANT_AMOUNT < -1")
        if (pcm[:, PubCardMetaCol.ENERGY_COST] < -1).any():
            out.append("PUB_CARD_META: ENERGY_COST < -1")
        if (pcm[:, PubCardMetaCol.BASE_DAMAGE] < -1).any():
            out.append("PUB_CARD_META: BASE_DAMAGE < -1")
        if (pcm[:, PubCardMetaCol.BASE_BLOCK] < -1).any():
            out.append("PUB_CARD_META: BASE_BLOCK < -1")
        if (pcm[:, PubCardMetaCol.REPLAY_COUNT] < 0).any():
            out.append("PUB_CARD_META: negative REPLAY_COUNT")
        if (pcm[:, PubCardMetaCol.COUNT] < 1).any():
            out.append("PUB_CARD_META: COUNT < 1")
    if pf.shape[0]:
        n_cre = f.table(Table.CREATURES).shape[0]
        orow = pf[:, PubFoePassiveCol.OWNER_ROW]
        if ((orow < 0) | (orow >= n_cre)).any():
            out.append("PUB_FOE_PASSIVE: OWNER_ROW outside CREATURES")
        if (pf[:, PubFoePassiveCol.END_TURN_PASSIVE_DMG] < 0).any():
            out.append("PUB_FOE_PASSIVE: negative END_TURN_PASSIVE_DMG")
        if (pf[:, PubFoePassiveCol.NEXT_TURN_START_DMG] < 0).any():
            out.append("PUB_FOE_PASSIVE: negative NEXT_TURN_START_DMG")
        if (pf[:, PubFoePassiveCol.STUCK_ARROWS] < 0).any():
            out.append("PUB_FOE_PASSIVE: negative STUCK_ARROWS")
        if ((pf[:, PubFoePassiveCol.FLAGS] & ~0x7F) != 0).any():
            out.append("PUB_FOE_PASSIVE: unknown FLAGS bits")
    if pce.shape[0]:
        keys = pce[:, [PubCardRowExtraCol.OWNER_CARD_ROW, PubCardRowExtraCol.MAD_SCIENCE_CARD_TYPE,
                       PubCardRowExtraCol.MAD_SCIENCE_RIDER]]
        if pce.shape[0] > 1 and not strictly_ascending(keys).all():
            out.append("PUB_CARD_ROW_EXTRA not strictly ascending by (OWNER_CARD_ROW, MAD_SCIENCE_CARD_TYPE, MAD_SCIENCE_RIDER)")
        n_cards = f.table(Table.CARDS).shape[0]
        orow = pce[:, PubCardRowExtraCol.OWNER_CARD_ROW]
        if ((orow < 0) | (orow >= n_cards)).any():
            out.append("PUB_CARD_ROW_EXTRA: OWNER_CARD_ROW outside CARDS")
        if (pce[:, PubCardRowExtraCol.RETURNS_NEXT_TURN_COUNT] < 0).any():
            out.append("PUB_CARD_ROW_EXTRA: negative RETURNS_NEXT_TURN_COUNT")
        ct = pce[:, PubCardRowExtraCol.MAD_SCIENCE_CARD_TYPE]
        if ((ct < 0) | (ct > 6)).any():
            out.append("PUB_CARD_ROW_EXTRA: MAD_SCIENCE_CARD_TYPE outside [0, 6]")
        rd = pce[:, PubCardRowExtraCol.MAD_SCIENCE_RIDER]
        if ((rd < 0) | (rd > 9)).any():
            out.append("PUB_CARD_ROW_EXTRA: MAD_SCIENCE_RIDER outside [0, 9]")
        vc = pce[:, PubCardRowExtraCol.VARIANT_COUNT]
        if (vc < 0).any():
            out.append("PUB_CARD_ROW_EXTRA: negative VARIANT_COUNT")
        fl = pce[:, PubCardRowExtraCol.FLAGS]
        if ((fl & ~0x3) != 0).any():
            out.append("PUB_CARD_ROW_EXTRA: unknown FLAGS bits")
        if (((fl & int(PubCardRowExtraFlag.IS_MAD_SCIENCE)) != 0) & (vc < 1)).any():
            out.append("PUB_CARD_ROW_EXTRA: IS_MAD_SCIENCE with VARIANT_COUNT < 1")
        if (((fl & int(PubCardRowExtraFlag.HAS_RETURNS_NEXT_TURN)) != 0)
                & (pce[:, PubCardRowExtraCol.RETURNS_NEXT_TURN_COUNT] < 1)).any():
            out.append("PUB_CARD_ROW_EXTRA: HAS_RETURNS_NEXT_TURN with RETURNS_NEXT_TURN_COUNT < 1")
    pmno = f.pub_map_node_odds
    if pmno is not None and pmno.shape[0]:
        orow = pmno[:, PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]
        n_mn = f.table(Table.MAP_NODES).shape[0]
        if pmno.shape[0] > 1 and not (orow[1:] > orow[:-1]).all():
            out.append("PUB_MAP_NODE_ODDS not strictly ascending by OWNER_MAP_NODE_ROW")
        if ((orow < 0) | (orow >= n_mn)).any():
            out.append("PUB_MAP_NODE_ODDS: OWNER_MAP_NODE_ROW outside MAP_NODES")
        probs = pmno[:, PubMapNodeOddsCol.PROB_MONSTER : PubMapNodeOddsCol.PROB_EVENT + 1]
        if ((probs < 0) | (probs > 10000)).any():
            out.append("PUB_MAP_NODE_ODDS: probability outside [0, 10000]")
        if ((pmno[:, PubMapNodeOddsCol.FLAGS] & ~0x1F) != 0).any():
            out.append("PUB_MAP_NODE_ODDS: unknown FLAGS bits")
    ppm = f.pub_parent_menu
    if ppm is not None and ppm.shape[0]:
        keys = ppm[:, [
            PubParentMenuCol.PARENT_KIND, PubParentMenuCol.ITEM_KIND, PubParentMenuCol.SLOT_POS,
            PubParentMenuCol.VOCAB_CAT, PubParentMenuCol.VOCAB_ID, PubParentMenuCol.PRICE, PubParentMenuCol.AMOUNT,
        ]]
        if ppm.shape[0] > 1 and not strictly_ascending(keys).all():
            out.append("PUB_PARENT_MENU not strictly ascending by (PARENT_KIND, ITEM_KIND, SLOT_POS, VOCAB_CAT, VOCAB_ID, PRICE, AMOUNT)")
        ik = ppm[:, PubParentMenuCol.ITEM_KIND]
        if ((ik < 1) | (ik > 9)).any():
            out.append("PUB_PARENT_MENU: ITEM_KIND outside [1, 9]")
        vc = ppm[:, PubParentMenuCol.VOCAB_CAT]
        vid = ppm[:, PubParentMenuCol.VOCAB_ID]
        if ((vc < 0) | (vc > 4)).any():
            out.append("PUB_PARENT_MENU: VOCAB_CAT outside [0, 4]")
        if ((vc == 0) & (vid != 0)).any() or (vid < 0).any():
            out.append("PUB_PARENT_MENU: invalid VOCAB_ID for VOCAB_CAT")
        if (ppm[:, PubParentMenuCol.PRICE] < -1).any():
            out.append("PUB_PARENT_MENU: PRICE < -1")
        if (ppm[:, PubParentMenuCol.AMOUNT] < -1).any():
            out.append("PUB_PARENT_MENU: AMOUNT < -1")
        if ((ppm[:, PubParentMenuCol.FLAGS] & ~0xF) != 0).any():
            out.append("PUB_PARENT_MENU: unknown FLAGS bits")
        sp = ppm[:, PubParentMenuCol.SLOT_POS]
        if ((sp < 0) | (sp > 63)).any():
            out.append("PUB_PARENT_MENU: SLOT_POS outside [0, 63]")
    return out


def calc5_problems(f: Frame) -> list[str]:
    """Invariants of Calc5 GLOBAL[62..63] and Tables 27-29 (POT_CALC, CARD_X_CALC, FOE_CALC5)."""
    pc, cx, f5 = f.pot_calc, f.card_x_calc, f.foe_calc5
    assert pc is not None and cx is not None and f5 is not None, "frame without Calc5 trailers"
    out: list[str] = []
    dom = int(f.gvals[G.ACT_DOMINION])
    dom_fl = int(f.gvals[G.ACT_DOMINION_FLAGS])
    if not (int(ActDominion.NONE) <= dom <= int(ActDominion.UNKNOWN)):
        out.append(f"GLOBAL[ACT_DOMINION] out of range: {dom}")
    if (dom_fl & ~ACT_DOMINION_FLAG_VALID_MASK) != 0:
        out.append(f"GLOBAL[ACT_DOMINION_FLAGS] invalid bits: {dom_fl}")
    n_pot = f.table(Table.POTIONS).shape[0]
    n_cards = f.table(Table.CARDS).shape[0]
    n_cre = f.table(Table.CREATURES).shape[0]
    if pc.shape[0]:
        pr = pc[:, PotCalcCol.OWNER_POTION_ROW]
        if pc.shape[0] > 1 and not (pr[1:] > pr[:-1]).all():
            out.append("POT_CALC not strictly ascending by OWNER_POTION_ROW")
        if ((pr < 0) | (pr >= n_pot)).any():
            out.append("POT_CALC: OWNER_POTION_ROW outside POTIONS")
        bt = pc[:, PotCalcCol.BEST_TARGET_ROW]
        if ((bt != -1) & ((bt < 0) | (bt >= n_cre))).any():
            out.append("POT_CALC: BEST_TARGET_ROW outside CREATURES")
        if ((pc[:, PotCalcCol.FLAGS] & ~POT_CALC_FLAG_VALID_MASK) != 0).any():
            out.append("POT_CALC: unknown FLAGS bits")
        if (pc[:, PotCalcCol.DMG_SINGLE : PotCalcCol.FOE_KILLS_WITH_POT + 1] < 0).any():
            out.append("POT_CALC: negative preview column")
    if cx.shape[0]:
        cr = cx[:, CardXCalcCol.OWNER_CARD_ROW]
        if cx.shape[0] > 1 and not (cr[1:] > cr[:-1]).all():
            out.append("CARD_X_CALC not strictly ascending by OWNER_CARD_ROW")
        if ((cr < 0) | (cr >= n_cards)).any():
            out.append("CARD_X_CALC: OWNER_CARD_ROW outside CARDS")
        sent = cx[:, CardXCalcCol.COST_SENTINEL]
        if ((sent != int(CardXSentinel.ENERGY_X)) & (sent != int(CardXSentinel.STAR_X))).any():
            out.append("CARD_X_CALC: invalid COST_SENTINEL")
        bf = cx[:, CardXCalcCol.BEST_FOE_ROW]
        if ((bf != -1) & ((bf < 0) | (bf >= n_cre))).any():
            out.append("CARD_X_CALC: BEST_FOE_ROW outside CREATURES")
        if ((cx[:, CardXCalcCol.FLAGS] & ~CARD_X_CALC_FLAG_VALID_MASK) != 0).any():
            out.append("CARD_X_CALC: unknown FLAGS bits")
        for col in (CardXCalcCol.RAW_RESOURCE, CardXCalcCol.EFFECTIVE_X, CardXCalcCol.EFFECTIVE_HITS,
                    CardXCalcCol.TOTAL_DMG_BEST_FOE):
            if (cx[:, col] < 0).any():
                out.append(f"CARD_X_CALC: negative {col.name}")
    if f5.shape[0]:
        cr = f5[:, FoeCalc5Col.OWNER_ROW]
        if f5.shape[0] > 1 and not (cr[1:] > cr[:-1]).all():
            out.append("FOE_CALC5 not strictly ascending by OWNER_ROW")
        if ((cr < 0) | (cr >= n_cre)).any():
            out.append("FOE_CALC5: OWNER_ROW outside CREATURES")
        if ((f5[:, FoeCalc5Col.FLAGS] & ~FOE_CALC5_FLAG_VALID_MASK) != 0).any():
            out.append("FOE_CALC5: unknown FLAGS bits")
        if (f5[:, FoeCalc5Col.SLIPPERY_AMT : FoeCalc5Col.COUNTDOWN_TURNS + 1] < 0).any():
            out.append("FOE_CALC5: negative preview column")
    return out


def calc6_problems(f: Frame) -> list[str]:
    """Invariants of Calc6 Tables 30-31 (FOE_CALC6, TURN_CALC6)."""
    f6, t6 = f.foe_calc6, f.turn_calc6
    assert f6 is not None and t6 is not None, "frame without Calc6 trailers"
    out: list[str] = []
    n_cre = f.table(Table.CREATURES).shape[0]
    if f6.shape[0]:
        cr = f6[:, FoeCalc6Col.OWNER_ROW]
        if f6.shape[0] > 1 and not (cr[1:] > cr[:-1]).all():
            out.append("FOE_CALC6 not strictly ascending by OWNER_ROW")
        if ((cr < 0) | (cr >= n_cre)).any():
            out.append("FOE_CALC6: OWNER_ROW outside CREATURES")
        if ((f6[:, FoeCalc6Col.FLAGS] & ~FOE_CALC6_FLAG_VALID_MASK) != 0).any():
            out.append("FOE_CALC6: unknown FLAGS bits")
        if (f6[:, FoeCalc6Col.DMG_TO_KNOCKOUT_GAP] < -1).any():
            out.append("FOE_CALC6: DMG_TO_KNOCKOUT_GAP < -1")
        if (f6[:, FoeCalc6Col.DOOM_GAP_AFTER_HAND] < -1).any():
            out.append("FOE_CALC6: DOOM_GAP_AFTER_HAND < -1")
        for col in (
            FoeCalc6Col.PHASE_KNOCKOUT_DMG,
            FoeCalc6Col.STUN_THRESHOLD_HP,
            FoeCalc6Col.HP_DMG_TO_STUN,
            FoeCalc6Col.STUN_DMG_DEFICIT,
            FoeCalc6Col.PLAYABLE_DOOM_AFTER_ARTIFACT,
            FoeCalc6Col.ARTIFACT_AMT,
            FoeCalc6Col.ORB_EVOKE_DMG_TO_FOE,
            FoeCalc6Col.BACKSTAB_INCOMING_NOW,
            FoeCalc6Col.BACKSTAB_INCOMING_FLIPPED,
            FoeCalc6Col.PARTNER_ENRAGE_STR,
        ):
            if (f6[:, col] < 0).any():
                out.append(f"FOE_CALC6: negative {col.name}")
    if t6.shape[0]:
        cr = t6[:, TurnCalc6Col.OWNER_ROW]
        if ((cr < 0) | (cr >= n_cre)).any():
            out.append("TURN_CALC6: OWNER_ROW outside CREATURES")
        if ((t6[:, TurnCalc6Col.FLAGS] & ~TURN_CALC6_FLAG_VALID_MASK) != 0).any():
            out.append("TURN_CALC6: unknown FLAGS bits")
        okind = t6[:, TurnCalc6Col.ORB_FRONT_KIND]
        if ((okind < int(OrbKind6.NONE)) | (okind > int(OrbKind6.GLASS))).any():
            out.append("TURN_CALC6: invalid ORB_FRONT_KIND")
        facing = t6[:, TurnCalc6Col.SURROUNDED_FACING]
        if ((facing < int(SurroundedFacing6.NONE)) | (facing > int(SurroundedFacing6.LEFT))).any():
            out.append("TURN_CALC6: invalid SURROUNDED_FACING")
        brem = t6[:, TurnCalc6Col.BOUND_REMAINING]
        if ((brem < 0) | (brem > 1)).any():
            out.append("TURN_CALC6: invalid BOUND_REMAINING")
        for col in (
            TurnCalc6Col.BOUND_IN_HAND,
            TurnCalc6Col.BOUND_PLAYABLE,
            TurnCalc6Col.BEST_BOUND_BLOCK,
            TurnCalc6Col.BEST_BOUND_DMG,
            TurnCalc6Col.ORB_FRONT_EVOKE_VAL,
            TurnCalc6Col.ORB_NET_FROST_BLOCK_REACHABLE,
            TurnCalc6Col.ORB_NET_PLASMA_ENERGY_REACHABLE,
            TurnCalc6Col.ORB_EVOKE_DMG_BEST_FOE,
            TurnCalc6Col.ORB_HP_LOSS_MIN,
            TurnCalc6Col.SUMMON_OSTY_HP_REACHABLE,
            TurnCalc6Col.SUMMON_HP_LOSS_MIN,
            TurnCalc6Col.UNPOWERED_INCOMING_DMG,
            TurnCalc6Col.HP_LOSS_NOW_IF_FACE_FLIPPED,
            TurnCalc6Col.HP_LOSS_MIN_IF_FACE_FLIPPED,
        ):
            if (t6[:, col] < 0).any():
                out.append(f"TURN_CALC6: negative {col.name}")
    return out


def calc6r6_problems(f: Frame) -> list[str]:
    """Invariants of Calc6r6 Tables 32-33 (CALC6R6_RUN, FOE_CALC6R6)."""
    r6, f6 = f.calc6r6_run, f.foe_calc6r6
    assert r6 is not None and f6 is not None, "frame without Calc6r6 trailers"
    out: list[str] = []
    if r6.shape[0] > 1:
        out.append(f"CALC6R6_RUN: expected <= 1 row, got {r6.shape[0]}")
    if r6.shape[0] == 1:
        row = r6[0]
        if (int(row[Calc6r6RunCol.FLAGS]) & ~CALC6R6_RUN_FLAG_VALID_MASK) != 0:
            out.append("CALC6R6_RUN: unknown FLAGS bits")
        if int(row[Calc6r6RunCol.POTION_REWARD_ODDS]) < 0:
            out.append("CALC6R6_RUN: negative POTION_REWARD_ODDS")
        if int(row[Calc6r6RunCol.TENDER_BLOCK_DELTA]) < 0:
            out.append("CALC6R6_RUN: negative TENDER_BLOCK_DELTA")
        cr = int(row[Calc6r6RunCol.PUBLIC_CARD_RARITY_OFFSET])
        if cr != CALC6R6_CARD_RARITY_MASKED_SENTINEL and not (-5000 <= cr <= 10000):
            out.append(f"CALC6R6_RUN: unexpected PUBLIC_CARD_RARITY_OFFSET={cr}")
    n_cre = f.table(Table.CREATURES).shape[0]
    if f6.shape[0]:
        cr = f6[:, FoeCalc6r6Col.OWNER_ROW]
        if f6.shape[0] > 1 and not (cr[1:] > cr[:-1]).all():
            out.append("FOE_CALC6R6 not strictly ascending by OWNER_ROW")
        if ((cr < 0) | (cr >= n_cre)).any():
            out.append("FOE_CALC6R6: OWNER_ROW outside CREATURES")
        if ((f6[:, FoeCalc6r6Col.FLAGS] & ~FOE_CALC6R6_FLAG_VALID_MASK) != 0).any():
            out.append("FOE_CALC6R6: unknown FLAGS bits")
        if (f6[:, FoeCalc6r6Col.FLUTTER_AMT : FoeCalc6r6Col.TENDER_DMG_DELTA + 1] < 0).any():
            out.append("FOE_CALC6R6: negative numeric column")
    return out


def hdraw_problems(f: Frame) -> list[str]:
    """The invariants of the HDRAW table (notes/critic/contract.md 1.3): rows ordered by (SEAT, POS); per seat
    POS = 0..n-1 without gaps and n = SEATS.DRAW_COUNT; every OWNER_ROW a CARDS row with ZONE = DRAW of that seat,
    and every DRAW row r of the seat named exactly CARDS[r].COUNT times; only seats whose DRAW rows the frame has."""
    hd = f.hdraw
    assert hd is not None, "frame without the HDRAW trailer"
    cards, seats = f.table(Table.CARDS), f.table(Table.SEATS)
    out: list[str] = []
    s, p, r = (hd[:, c].astype(np.int64) for c in (HDrawCol.SEAT, HDrawCol.POS, HDrawCol.OWNER_ROW))
    if hd.shape[0] > 1 and not strictly_ascending(np.stack([s, p], 1)).all():
        out.append("HDRAW not strictly ascending by (SEAT, POS)")
    if ((s < 0) | (s >= seats.shape[0])).any():
        return out + ["HDRAW: seat outside SEATS"]
    if ((r < 0) | (r >= cards.shape[0])).any():
        return out + ["HDRAW: OWNER_ROW outside CARDS"]
    if (cards[r, CardCol.ZONE] != Zone.DRAW).any() or (cards[r, CardCol.SEAT] != s).any():
        out.append("HDRAW: OWNER_ROW not a DRAW row of the seat")
    draw = cards[:, CardCol.ZONE] == Zone.DRAW
    for seat in range(seats.shape[0]):
        mine = s == seat
        rows_here = np.flatnonzero(draw & (cards[:, CardCol.SEAT] == seat))
        n = int(mine.sum())
        if not n and not rows_here.size:
            continue
        if not rows_here.size:
            out.append(f"HDRAW: seat {seat} has rows but no DRAW rows in CARDS")
            continue
        if (p[mine] != np.arange(n)).any():
            out.append(f"HDRAW: seat {seat} POS not 0..{n - 1}")
        if n != int(seats[seat, SeatCol.DRAW_COUNT]):
            out.append(f"HDRAW: seat {seat} has {n} rows, DRAW_COUNT {int(seats[seat, SeatCol.DRAW_COUNT])}")
        named = np.bincount(r[mine], minlength=cards.shape[0])
        if (named[rows_here] != cards[rows_here, CardCol.COUNT]).any() or named.sum() != named[rows_here].sum():
            out.append(f"HDRAW: seat {seat} OWNER_ROW multiplicities differ from CARDS.COUNT")
    return out


def _draw_known_pos_problems(cards: I32, seats: I32) -> list[str]:
    out: list[str] = []
    if cards.shape[0] == 0:
        return out
    zone = cards[:, CardCol.ZONE]
    draw_rows = np.flatnonzero(zone == Zone.DRAW)
    if not draw_rows.size:
        return out
    last_pos: dict[int, int] = {}
    saw_multiset: set[int] = set()
    n_seats = seats.shape[0]
    for r in draw_rows.tolist():
        seat = int(cards[r, CardCol.SEAT])
        pos = int(cards[r, CardCol.POS])
        cnt = int(cards[r, CardCol.COUNT])
        if pos >= 0:
            if cnt != 1:
                out.append(f"CARDS row {r}: known Zone.DRAW row has count={cnt}, expected 1")
            if 0 <= seat < n_seats:
                draw_cnt = int(seats[seat, SeatCol.DRAW_COUNT])
                if pos >= draw_cnt:
                    out.append(f"CARDS row {r}: known Zone.DRAW pos={pos} >= DRAW_COUNT={draw_cnt}")
            if seat in saw_multiset:
                out.append(f"CARDS row {r}: known Zone.DRAW row (pos={pos}) after pos=-1 multiset row for seat {seat}")
            prev = last_pos.get(seat)
            if prev is not None and pos <= prev:
                out.append(f"CARDS row {r}: known Zone.DRAW pos={pos} not strictly ascending after {prev} for seat {seat}")
            last_pos[seat] = pos
        else:
            saw_multiset.add(seat)
    return out


def _multiset_problems(cards: I32, vars_: I32) -> list[str]:
    zone, pos = cards[:, CardCol.ZONE], cards[:, CardCol.POS]
    always_multiset = [int(z) for z in MULTISET_ZONES if z != Zone.DRAW]
    deduped = np.isin(zone, always_multiset) | (((zone == Zone.DRAW) | (zone == Zone.CHOICE)) & (pos == -1))
    out: list[str] = []
    if not deduped.any():
        return out
    if (cards[deduped, CardCol.COUNT] < 1).any():
        out.append("CARDS: multiset group with count < 1")
    if (pos[deduped] != -1).any():
        out.append("CARDS: multiset group with pos != -1")
    last: dict[tuple[int, int], tuple[int, ...]] = {}
    for r in np.flatnonzero(deduped).tolist():
        row = cards[r]
        o, k = int(row[CardCol.VAR_OFF]), int(row[CardCol.VAR_CNT])
        key = card_content_key(row, vars_[o : o + k] if k > 0 else None)
        g = (int(row[CardCol.ZONE]), int(row[CardCol.SEAT]))
        prev = last.get(g)
        if prev is not None and not prev < key:
            out.append(f"CARDS row {r}: multiset zone {Zone(g[0]).name} seat {g[1]} not strictly ascending")
        last[g] = key
    return out


def check_frame(f: Frame) -> None:
    """Raise :class:`SchemaError` listing every problem found by :func:`frame_problems`."""
    problems = frame_problems(f)
    if problems:
        raise SchemaError("; ".join(problems))
