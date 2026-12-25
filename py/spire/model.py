"""SpireNet: entity transformer with pointer-style action scoring (py-stack-spec, schema 13).

Pipeline for one :data:`~spire.tokenize.Batch`:

1. **Entity embedding** (every entity row - token, kid, var, action): type embedding + one linear
   layer over ``[sum of id embeddings (d_id) | per-type normalised numeric block]``. Id embeddings
   come from one table: learned rows per vocab category / protocol table (sized from the vocab),
   plus optional *static prior* rows computed from ``catalog.json`` features by small MLPs
   (cards x upgrade level, relics, potions, powers, monsters); optional training-time dropout of
   the learned id rows of those categories (``ModelConfig.id_dropout``).
2. **Relations**: a token adds a projection of its related token (SEATS->creature, CARDS->link_row,
   OPTIONS->ref_row; child tokens additionally their owner); kids add their related token.
3. **Pooling** (DeepSets): VARS rows -> owner token / power kid / matching action;
   kids (POWERS, INTENTS, REFS, FORECAST) and both directions of every map edge -> owner token. FORECAST kids
   (``tokenizer.forecast``) get their own extra projection ``forecast_in`` and their pooled contribution is
   multiplied by the scalar ``forecast_gate`` (0 at migration: notes/forecast/contract.md 3.3). Calc kids TURN /
   FOE / ROUTE (``tokenizer.calc``) likewise get ``calc_in`` and the three gates ``calc_gate`` (0 at migration:
   notes/calc/contract.md 3.3). The AHEAD kid of the GLOBAL token (``tokenizer.route_summary``) gets ``ahead_in`` and
   the scalar ``ahead_gate`` (0 at birth and at migration: notes/inputs2/contract.md 2.4).
4. **Transformer** over tokens: pre-norm blocks whose LayerNorms are modulated (FiLM / AdaLN)
   by a conditioning vector from (ascension, seat count, characters) - injected into every layer.
   No positional encoding: order information only enters through the schema's own position
   columns (hand position, orb queue index, enemy slot ...), so the model is permutation
   equivariant over rows.
5. **Policy**: action vector = own embedding (+ pooled per-target VARS) + projections of the final
   source-, target- and actor-seat-token states and of the global token; scored by an MLP (additive
   pointer attention). Padded actions get ``-inf``.
6. **Heads** on the global token: value, P(win) logit, remaining floors, post-combat HP ratio.
"""
from __future__ import annotations

import inspect
import math
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, NamedTuple, Sequence, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import CardCol, CardSelectSub, G, Kind, Zone
from .tokenize import (CALC_ENTS, CYCLE_BAN_SLOTS, HISTORY_ROWS, HISTORY_STATS, MAX_RANDOM_BAN_CARDS, N_ENT_CALC,
                       N_ENT_FORECAST, N_ENT_LEGACY, SPECS,
                       SYMLOG_CLIP, Batch, BatchShape, EncodedBatch, Ent, FeatureDecoder, Mode, Sample, SampleBlock,
                       TokenLayout, Tokenizer, history_width)
from .critic import CriticConfig, CriticTower, crit_width
from .calc5_inputs import Calc5InputsModule
from .calc6_inputs import Calc6InputsModule
from .calc6r6_inputs_v1 import Calc6r6InputsV1Module
from .class_deck_mech import ClassDeckMechModule
from .class_mech import ClassMech
from .combat_tactical_v2 import CombatTacticalV2Module
from .coop_control_v1 import CoopControlV1Module
from .coop_control_v2 import CoopControlV2Module
from .crystal_mech import CrystalMechModule
from .crystal_mech_v2 import CrystalMechV2Module
from .defect_detail_v1 import DefectDetailV1Module
from .dominated_and_power_first_v1 import DominatedAndPowerFirstV1Module
from .draw_top_select_v1 import DrawTopAndSelectPolarityV1Module
from .enchant_select_v1 import EnchantSelectV1Module
from .fool_control_v1 import FoolControlV1Module
from .fool_mech import FoolMechModule
from .ironclad_control_v1 import IroncladControlV1Module
from .ironclad_control_v2 import IroncladControlV2Module
from .macro_obs_v1 import MAP_DP_STEPS as _MACRO_MAP_DP_STEPS, MacroObsV1Module, _macro_map_dp_step
from .necro_control_v1 import NecroControlV1Module
from .necro_control_v2 import NecroControlV2Module
from .orb_control_v1 import OrbControlV1Module
from .pile_forecast_v1 import PileForecastV1Module
from .pile_forecast_v2 import PileForecastV2Module
from .public_inputs_v2 import PublicInputsV2Module
from .regent_control_v1 import RegentControlV1Module
from .regent_control_v2 import RegentControlV2Module
from .relic_mech import MechSlots, RelicMech, build_mech_shared, build_orb_type_table, pack_mech_shared, unpack_mech_shared
from .rules import removal_terms
from .silent_control_v1 import SilentControlV1Module
from .silent_control_v2 import SilentControlV2Module
from .structured_obs import StructuredObsModule
from .tactical_mech import MAP_DP_STEPS as _TACTICAL_MAP_DP_STEPS, TacticalMech, _tactical_map_dp_step
from .vocab import Catalog

OUTPUT_KEYS = ("logits", "value", "pwin_logit", "floors_pred", "hp_pred")
PLAN_ASC_MASK = 0xFF
PLAN_ID_SHIFT = 8
MAX_PLAN_SLOTS = 15
CALC_INIT_SEED = 0x43414C43  # "CALC": calc_in and the new type_emb rows (notes/calc/contract.md 3.3)
AHEAD_INIT_SEED = 0x41484541  # "AHEA": type_emb row 24, then ahead_in (notes/inputs2/contract.md 2.4)

# Bit-exact CPU-known batch fast-path flags (zero GPU sync, canonicalized to <= 2 hot modes + 1 rare crystal mode).
FLAG_MULTISEAT = 1
FLAG_CRYSTAL = 2
FLAG_MAP_NODE = 4
FLAG_NONCOMBAT_MACRO = 8
_KIND_SUB_DECK_ENCHANT = int(Kind.CARD_SELECT) * 16 + int(CardSelectSub.DECK_ENCHANT)


class BatchFastFlags(NamedTuple):
    """CPU-known bit-exact fast-path hints for a collated batch (all ``True`` = safe full baseline)."""

    has_multiseat: bool = True
    has_crystal: bool = True
    has_map_nodes: bool = True
    has_noncombat_macro: bool = True


FULL_FAST_FLAGS = BatchFastFlags(True, True, True, True)


def canonicalize_fast_flags(
    has_multiseat: bool,
    has_crystal: bool,
    has_map_nodes: bool,
    has_noncombat_macro: bool,
) -> BatchFastFlags:
    """Canonicalize batch hints into at most 3 modes per seat-count (prevents CUDA graph / Dynamo explosion).

    Soundness invariant: only ever widens ``False -> True`` (never skips any potentially non-zero computation).
      - ``has_crystal=True``                       -> ``(ms, True, True, True)``   [FULL; ~0.05% frames]
      - ``not has_map_nodes and not noncombat``    -> ``(ms, False, False, False)`` [COMBAT_FAST; ~72% frames]
      - otherwise                                  -> ``(ms, False, True, True)``  [NONCOMBAT_NO_CRYSTAL; ~28% frames]
    """
    ms = bool(has_multiseat)
    if has_crystal:
        return BatchFastFlags(ms, True, True, True)
    if (not has_map_nodes) and (not has_noncombat_macro):
        return BatchFastFlags(ms, False, False, False)
    return BatchFastFlags(ms, False, True, True)


def fast_flags_from_mask(mask: int) -> BatchFastFlags:
    return canonicalize_fast_flags(
        bool(mask & FLAG_MULTISEAT),
        bool(mask & FLAG_CRYSTAL),
        bool(mask & FLAG_MAP_NODE),
        bool(mask & FLAG_NONCOMBAT_MACRO),
    )


def compute_block_sample_flags(blk: SampleBlock, layout: TokenLayout) -> np.ndarray:
    """Compute per-sample ``uint8`` fast-path bitmask for a :class:`SampleBlock` on CPU (cached read-only)."""
    cached = blk._fast_flags
    if cached is not None:
        return cached
    n = len(blk)
    flags = np.zeros(n, dtype=np.uint8)
    if n == 0:
        blk._fast_flags = flags
        return flags
    flags |= np.where(blk.cond[:, 1] > 1, np.uint8(FLAG_MULTISEAT), np.uint8(0))
    if blk.types.shape[0] == 0:
        flags |= np.uint8(FLAG_NONCOMBAT_MACRO)
        blk._fast_flags = flags
        return flags

    g_kind_slot = layout.slot(Ent.GLOBAL, G.KIND)
    g_inc_slot = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    g_ksub_slot = layout.derived_slot[Ent.GLOBAL].get("kind_sub", -1)
    c_zone_slot = layout.slot(Ent.CARD, CardCol.ZONE)
    ty = blk.types
    raw = blk.raw
    row_ends = blk.row0[1:]

    gl_pos = np.flatnonzero(ty == int(Ent.GLOBAL))
    if gl_pos.shape[0] == n and np.array_equal(gl_pos, blk.row0[:-1]):
        gk = raw[gl_pos, g_kind_slot]
        gi = raw[gl_pos, g_inc_slot]
        flags |= np.where(gk == int(Kind.CRYSTAL), np.uint8(FLAG_CRYSTAL), np.uint8(0))
        nc = (gi <= 0) | (gk == int(Kind.REST)) | (gk == int(Kind.SHOP)) | (gk == int(Kind.EVENT))
        if g_ksub_slot >= 0:
            nc = nc | ((gk == int(Kind.CARD_SELECT)) & (raw[gl_pos, g_ksub_slot] == _KIND_SUB_DECK_ENCHANT))
        flags |= np.where(nc, np.uint8(FLAG_NONCOMBAT_MACRO), np.uint8(0))
    else:
        has_g = np.zeros(n, dtype=np.bool_)
        in_c = np.zeros(n, dtype=np.bool_)
        if gl_pos.shape[0] > 0:
            sidx = np.searchsorted(row_ends, gl_pos, side="right")
            gk = raw[gl_pos, g_kind_slot]
            gi = raw[gl_pos, g_inc_slot]
            has_g[sidx] = True
            in_c[sidx[gi > 0]] = True
            crys_s = sidx[gk == int(Kind.CRYSTAL)]
            if crys_s.shape[0] > 0:
                flags[crys_s] |= np.uint8(FLAG_CRYSTAL)
            nc_mask = (gi <= 0) | (gk == int(Kind.REST)) | (gk == int(Kind.SHOP)) | (gk == int(Kind.EVENT))
            if g_ksub_slot >= 0:
                nc_mask = nc_mask | ((gk == int(Kind.CARD_SELECT)) & (raw[gl_pos, g_ksub_slot] == _KIND_SUB_DECK_ENCHANT))
            nc_s = sidx[nc_mask]
            if nc_s.shape[0] > 0:
                flags[nc_s] |= np.uint8(FLAG_NONCOMBAT_MACRO)
        flags[~(has_g & in_c)] |= np.uint8(FLAG_NONCOMBAT_MACRO)

    mn_pos = np.flatnonzero(ty == int(Ent.MAP_NODE))
    if mn_pos.shape[0] > 0:
        flags[np.searchsorted(row_ends, mn_pos, side="right")] |= np.uint8(FLAG_MAP_NODE)
    opt_pos = np.flatnonzero(ty == int(Ent.OPTION))
    if opt_pos.shape[0] > 0:
        flags[np.searchsorted(row_ends, opt_pos, side="right")] |= np.uint8(FLAG_NONCOMBAT_MACRO)
    card_pos = np.flatnonzero(ty == int(Ent.CARD))
    if card_pos.shape[0] > 0:
        dk_pos = card_pos[raw[card_pos, c_zone_slot] == int(Zone.DECK)]
        if dk_pos.shape[0] > 0:
            flags[np.searchsorted(row_ends, dk_pos, side="right")] |= np.uint8(FLAG_NONCOMBAT_MACRO)

    blk._fast_flags = flags
    return flags


def batch_fast_flags_from_encoded(
    enc: EncodedBatch,
    lo: int,
    hi: int,
    layout: TokenLayout,
    *,
    kinds_row: np.ndarray | None = None,
    in_combat_row: np.ndarray | None = None,
) -> BatchFastFlags:
    """Compute canonical :class:`BatchFastFlags` for ``enc[lo:hi]`` on CPU (~2 us, zero GPU sync)."""
    if hi <= lo:
        return FULL_FAST_FLAGS
    has_ms = bool((enc.cond[lo:hi, 1] > 1).any())
    R0, R1 = int(enc.row0[lo]), int(enc.row0[hi])
    ty = enc.types[R0:R1]
    raw = enc.raw[R0:R1]
    g_kind_slot = layout.slot(Ent.GLOBAL, G.KIND)
    g_inc_slot = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    g_ksub_slot = layout.derived_slot[Ent.GLOBAL].get("kind_sub", -1)
    g0: np.ndarray | None = None
    if kinds_row is None or in_combat_row is None:
        g0 = enc.row0[lo:hi]
        gl_ok = (enc.row0[lo + 1 : hi + 1] > g0) & (enc.types[np.minimum(g0, max(enc.types.shape[0] - 1, 0))] == int(Ent.GLOBAL))
        if not bool(gl_ok.all()):
            gl_pos = np.flatnonzero(ty == int(Ent.GLOBAL))
            has_crys = bool(gl_pos.shape[0] > 0 and (raw[gl_pos, g_kind_slot] == int(Kind.CRYSTAL)).any())
            return canonicalize_fast_flags(has_ms, has_crys, True, True)
        kinds_row = enc.raw[g0, g_kind_slot]
        in_combat_row = enc.raw[g0, g_inc_slot]
    if bool((kinds_row == int(Kind.CRYSTAL)).any()):
        return BatchFastFlags(has_ms, True, True, True)
    if (
        (not bool((in_combat_row > 0).all()))
        or bool(((kinds_row == int(Kind.REST)) | (kinds_row == int(Kind.SHOP)) | (kinds_row == int(Kind.EVENT))).any())
        or int(enc.edge0[hi] - enc.edge0[lo]) > 0
    ):
        return BatchFastFlags(has_ms, False, True, True)
    if g_ksub_slot >= 0 and bool((kinds_row == int(Kind.CARD_SELECT)).any()):
        if g0 is None:
            g0 = enc.row0[lo:hi]
        gl_ok2 = (enc.row0[lo + 1 : hi + 1] > g0) & (enc.types[np.minimum(g0, max(enc.types.shape[0] - 1, 0))] == int(Ent.GLOBAL))
        if (not bool(gl_ok2.all())) or bool((enc.raw[g0, g_ksub_slot] == _KIND_SUB_DECK_ENCHANT).any()):
            return BatchFastFlags(has_ms, False, True, True)
    if bool((ty == int(Ent.MAP_NODE)).any()) or bool((ty == int(Ent.OPTION)).any()):
        return BatchFastFlags(has_ms, False, True, True)
    c_zone_slot = layout.slot(Ent.CARD, CardCol.ZONE)
    card_pos = np.flatnonzero(ty == int(Ent.CARD))
    if card_pos.shape[0] > 0 and bool((raw[card_pos, c_zone_slot] == int(Zone.DECK)).any()):
        return BatchFastFlags(has_ms, False, True, True)
    return BatchFastFlags(has_ms, False, False, False)


def batch_fast_flags_from_samples(samples: Sequence[Sample], layout: TokenLayout) -> BatchFastFlags:
    """Compute canonical :class:`BatchFastFlags` for a sequence of :class:`Sample` on CPU (zero GPU sync)."""
    if not samples:
        return FULL_FAST_FLAGS
    has_ms = any(int(s.cond[1]) > 1 for s in samples)
    g_kind_slot = layout.slot(Ent.GLOBAL, G.KIND)
    g_inc_slot = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    g_ksub_slot = layout.derived_slot[Ent.GLOBAL].get("kind_sub", -1)
    c_zone_slot = layout.slot(Ent.CARD, CardCol.ZONE)
    has_crys = False
    has_nc_or_map = False
    for s in samples:
        ty = s.types
        raw = s.raw
        if ty.shape[0] == 0:
            has_nc_or_map = True
            continue
        if int(ty[0]) == int(Ent.GLOBAL):
            gk = int(raw[0, g_kind_slot])
            gi = int(raw[0, g_inc_slot])
            if gk == int(Kind.CRYSTAL):
                has_crys = True
                break
            if (
                gi <= 0
                or gk in (int(Kind.REST), int(Kind.SHOP), int(Kind.EVENT))
                or (g_ksub_slot >= 0 and gk == int(Kind.CARD_SELECT) and int(raw[0, g_ksub_slot]) == _KIND_SUB_DECK_ENCHANT)
            ):
                has_nc_or_map = True
        else:
            gl_pos = np.flatnonzero(ty == int(Ent.GLOBAL))
            if gl_pos.shape[0] > 0 and bool((raw[gl_pos, g_kind_slot] == int(Kind.CRYSTAL)).any()):
                has_crys = True
                break
            has_nc_or_map = True
        if not has_nc_or_map:
            if len(s.edges) > 0 or bool((ty == int(Ent.MAP_NODE)).any()) or bool((ty == int(Ent.OPTION)).any()):
                has_nc_or_map = True
            else:
                card_pos = np.flatnonzero(ty == int(Ent.CARD))
                if card_pos.shape[0] > 0 and bool((raw[card_pos, c_zone_slot] == int(Zone.DECK)).any()):
                    has_nc_or_map = True
    if has_crys:
        return BatchFastFlags(has_ms, True, True, True)
    if has_nc_or_map:
        return BatchFastFlags(has_ms, False, True, True)
    return BatchFastFlags(has_ms, False, False, False)


def fill_skipped_zero_grads(model: nn.Module) -> None:
    """Ensure parameters that fast-path gating may skip have ``zeros_like`` grads (never ``None``) before ``opt.step()``.

    Guarantees 100% bit-exact AdamW parity (momentum decay, step counter, weight decay) even when
    ``zero_grad(set_to_none=True)`` is used (eager learner path). No-op when persistent grad buffers exist.
    """
    net = getattr(model, "_orig_mod", model)
    if not isinstance(net, SpireNet):
        return
    skipped: list[nn.Parameter] = []
    if net.multiseat_intent_missing is not None:
        skipped.append(net.multiseat_intent_missing)
    if net.crystal_mech is not None:
        skipped.extend(net.crystal_mech.parameters())
    if net.crystal_mech_v2 is not None:
        skipped.extend(net.crystal_mech_v2.parameters())
    if net.calc6r6_inputs_v1 is not None:
        skipped.extend(net.calc6r6_inputs_v1.parameters())
    if net.macro_obs_v1 is not None:
        skipped.append(net.macro_obs_v1.option_out.weight)
        skipped.append(net.macro_obs_v1.map_node_out.weight)
        if net.macro_obs_v1.pubrun_fix_v1 is not None:
            skipped.extend(net.macro_obs_v1.pubrun_fix_v1.parameters())
    if net.orb_control_v1 is not None:
        skipped.extend(net.orb_control_v1.parameters())
    if net.fool_control_v1 is not None:
        skipped.extend(net.fool_control_v1.parameters())
    if net.defect_detail_v1 is not None:
        skipped.extend(net.defect_detail_v1.parameters())
    if net.ironclad_control_v1 is not None:
        skipped.extend(net.ironclad_control_v1.parameters())
    if net.ironclad_control_v2 is not None:
        skipped.extend(net.ironclad_control_v2.parameters())
    if net.silent_control_v1 is not None:
        skipped.extend(net.silent_control_v1.parameters())
    if net.coop_control_v1 is not None:
        skipped.extend(net.coop_control_v1.parameters())
    if net.coop_control_v2 is not None:
        skipped.extend(net.coop_control_v2.parameters())
    if net.silent_control_v2 is not None:
        skipped.extend(net.silent_control_v2.parameters())
    if net.regent_control_v1 is not None:
        skipped.extend(net.regent_control_v1.parameters())
    if net.regent_control_v2 is not None:
        skipped.extend(net.regent_control_v2.parameters())
    if net.necro_control_v1 is not None:
        skipped.extend(net.necro_control_v1.parameters())
    if net.necro_control_v2 is not None:
        skipped.extend(net.necro_control_v2.parameters())
    if net.draw_top_select_v1 is not None:
        skipped.extend(net.draw_top_select_v1.parameters())
    if net.enchant_select_v1 is not None:
        skipped.extend(net.enchant_select_v1.parameters())
    if net.dominated_and_power_first_v1 is not None:
        skipped.extend(net.dominated_and_power_first_v1.parameters())
    if net.pile_forecast_v2 is not None:
        skipped.extend(net.pile_forecast_v2.parameters())
    for p in skipped:
        if p.requires_grad and p.grad is None:
            p.grad = torch.zeros_like(p)


def _fused_map_dp_step(
    dp23: Tensor,
    eu23: Tensor,
    ev: Tensor,
    t_bias: Tensor,
    t_mult: Tensor,
    t_lo: Tensor,
    t_hi: Tensor,
    m_is_mn: Tensor,
    m_is_mn_f: Tensor,
    m_has_out_edge: Tensor,
    m_elite: Tensor,
    m_rest: Tensor,
    m_rest_b: Tensor,
    m_not_rest: Tensor,
    m_shop_b: Tensor,
    m_fight: Tensor,
) -> Tensor:
    """Bit-exact fused single-step 23-channel Map DAG DP (12 TacticalMech + 11 MacroObsV1 channels).

    Cuts the 32 ``index_select`` + ``scatter_reduce_("amax")`` passes on Non-Combat frames in half
    (16 fused steps instead of 16 + 16 separate steps) with exact bitwise ``torch.equal`` parity.
    """
    BIG = 32.0
    BT = t_bias.shape[0]
    dp_dtype = dp23.dtype
    with torch.amp.autocast(dp23.device.type, enabled=False):
        nxt = torch.zeros_like(dp23)
        nxt.scatter_reduce_(0, eu23, dp23.index_select(0, ev), reduce="amax", include_self=True)
        # Channels 0..11: TacticalMech exact update
        nxt_t = (t_bias + nxt[:BT, :12] * t_mult).clamp(t_lo, t_hi)
        # Channels 12..22: MacroObsV1 exact update
        mx = nxt[:BT, 12:]
        n0 = (m_elite + mx[:, 0] * m_is_mn_f).clamp(0.0, BIG)
        n1 = (m_rest + mx[:, 1] * m_is_mn_f).clamp(0.0, BIG)
        n2 = (m_shop_b.to(dp_dtype) + mx[:, 2] * m_is_mn_f).clamp(0.0, BIG)
        n3 = torch.where(m_is_mn, torch.where(m_has_out_edge, mx[:, 3] - m_elite, BIG - m_elite), 0.0).clamp(-BIG, BIG)
        n4 = torch.where(m_is_mn, torch.where(m_has_out_edge, mx[:, 4] - m_rest, BIG - m_rest), 0.0).clamp(-BIG, BIG)
        n5 = torch.where(
            m_rest_b,
            BIG,
            torch.where(m_is_mn, torch.where(m_has_out_edge, mx[:, 5] - m_fight, BIG - m_fight), 0.0),
        ).clamp(-BIG, BIG)
        n6 = (torch.where(m_rest_b, 0.0, m_elite) + mx[:, 6] * m_not_rest).clamp(0.0, BIG)
        n7 = torch.where(
            m_rest_b,
            1.0 + mx[:, 0],
            torch.where(mx[:, 7] > 0.5, mx[:, 7] + m_elite, 0.0),
        ).clamp(0.0, BIG)
        n8 = torch.where(m_is_mn & m_has_out_edge, mx[:, 8] + 1.0, 0.0).clamp(0.0, BIG)
        n9 = torch.where(m_rest_b, BIG, (mx[:, 9] - 1.0).clamp(0.0, BIG))
        n10 = torch.where(m_shop_b, BIG, (mx[:, 10] - 1.0).clamp(0.0, BIG))
        nxt_m = torch.stack([n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10], dim=1).to(dp_dtype)
        nxt[:BT] = torch.cat([nxt_t, nxt_m], dim=1)
    return nxt


def calc_type_rows(forecast: bool) -> int:
    """type_emb rows a calc layout keeps from the model before calc (rows after them are new)."""
    return N_ENT_FORECAST if forecast else N_ENT_LEGACY


def ahead_init(d: int, in_shape: torch.Size, init_std: float) -> tuple[Tensor, Tensor]:
    """(type_emb row 24, ahead_in.weight) drawn normal(0, init_std) from the generator AHEAD_INIT_SEED, row first
    (notes/inputs2/contract.md 2.4; SpireNet and the migration both draw them here)."""
    g = torch.Generator().manual_seed(AHEAD_INIT_SEED)
    row = torch.empty(d).normal_(0.0, init_std, generator=g)
    return row, torch.empty(in_shape).normal_(0.0, init_std, generator=g)
CAPTURE_LOCK = threading.RLock()
"""Serialises CUDA-graph captures of one process (inference graphs of an actor thread, training graphs of a
learner thread): ``torch.cuda.graph`` synchronises the device and empties the allocator caches before it
starts capturing, which would invalidate a capture running in another thread."""


def capture_graph(graph: torch.cuda.CUDAGraph, fn: Any, *, pool: Any, stream: torch.cuda.Stream) -> Any:
    """Capture ``fn()`` into ``graph`` (on ``stream``, memory from ``pool``) like ``torch.cuda.graph`` but
    without its device synchronisation and allocator cache flush (``empty_cache``): under WDDM contention
    the re-allocations after every flush made each training-graph capture cost ~0.5 s (py-stage2-2 profile).
    Thread-local capture mode, serialised by :data:`CAPTURE_LOCK`. Returns ``fn()``'s result."""
    with CAPTURE_LOCK:
        cur = torch.cuda.current_stream(stream.device)
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            graph.capture_begin(pool, capture_error_mode="thread_local")
            try:
                out = fn()
            finally:
                graph.capture_end()
        cur.wait_stream(stream)
    return out


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 768
    d_id: int = 64  # width of id embeddings (summed per entity, then projected to d_model)
    d_cond: int = 64
    d_static: int = 128  # hidden width of the static-prior MLPs
    init_std: float = 0.02
    id_dropout: float = 0.0
    """Training only, with a catalog: probability that an entity's learned id rows of the
    statically described categories (card, relic, potion, power, monster) are dropped, so the
    static prior has to carry rare / newly added ids (schema 13)."""
    seat_symmetry: bool = False
    """Explicit H5 migration architecture; preserves the legacy one-seat intent-missing constants."""
    critic: CriticConfig | None = None
    """The training-only critic tower (notes/critic/contract.md 2.2), ``SpireNet.critic``; never in ``forward``.
    Absent (None) = the network of tree p4: no key in :func:`model_config_dict`, no parameter, the same RNG path."""
    value_bins: int = 0
    """p12: HL-Gauss distributional value head bin count (0 = scalar value_head, omitted from model_config_dict)."""
    value_vmin: float = -0.5
    value_vmax: float = 2.5
    value_sigma: float = 0.05
    char_experts: int = 0
    """p12: character-routed FFN experts per transformer block (0 = off, omitted from model_config_dict)."""
    char_expert_ff: int = 0
    relic_mech: bool = False
    """Zero-gated auto-parsed relic mechanism & trigger-state encoder (False = off, omitted from model_config_dict)."""
    class_mech: bool = False
    """Zero-gated class/card/var/potion mechanism encoder (False = off, omitted from model_config_dict)."""
    tactical_mech: bool = False
    """Direct zero-init PowerMech + ForecastMultiHitFix + 16-step GPU Map DAG DP + Shop/Event/Class Globals."""
    plan_slots: int = 0
    """Zero-init Plan Token slots (0 = off, omitted from model_config_dict; 1..MAX_PLAN_SLOTS)."""
    structured_obs: bool = False
    """Zero-init Structured Obs encoder: AoE per-target var binding, FORECAST candidate grouping, Table 20 STRUCT_REF."""
    public_inputs_v2: bool = False
    """Zero-init Public Inputs v2 encoder (CONTRACT_INPUT_1129.md): TriggerArmed + Tables 21-24."""
    random_ban_input: bool = False
    """Zero-init per-episode random-ban card-set conditioning (False = off, omitted from model_config_dict)."""
    fool_mech: bool = False
    """Zero-init pure-Python Fool mechanism completion module (False = off, omitted from model_config_dict)."""
    crystal_mech: bool = False
    """Zero-init pure-Python Crystal Sphere geometric mechanism module (False = off, omitted from model_config_dict)."""
    class_deck_mech: bool = False
    """Zero-init pure-Python Class & Deck mechanism module (False = off, omitted from model_config_dict)."""
    combat_tactical_v2: bool = False
    """Zero-init pure-Python Combat Tactical v2 module (False = off, omitted from model_config_dict)."""
    pile_forecast_v1: bool = False
    """Zero-init pure-Python Pile Summary & Next-Hand Forecast v1 module (False = off, omitted from model_config_dict)."""
    pile_forecast_v2: bool = False
    """Zero-init pure-Python Pile Summary & Next-Hand Forecast v2 module (False = off, omitted from model_config_dict)."""
    calc5_inputs: bool = False
    """Zero-init Calc5 truth-table & Dread Dominion encoder (POT_CALC/CARD_X_CALC/FOE_CALC5 + ACT_DOMINION)."""
    calc6_inputs: bool = False
    """Zero-init Calc6 combat truth-table encoder (FOE_CALC6/TURN_CALC6)."""
    calc6r6_inputs_v1: bool = False
    """Zero-init Calc6r6 encoder (CALC6R6_RUN/FOE_CALC6R6: I-12 GrabBag + I-13 public meta + I-22 Tender/Flutter)."""
    macro_obs_v1: bool = False
    """Zero-init pure-Python Wave-3B Macro & Encounter Observation Super-Module (False = off, omitted from dict)."""
    macro_pubrun_fix_v1: bool = False
    """Zero-init pure-Python MacroPubRunFixV1 residual branch inside MacroObsV1Module fixing I-09 + I-14 (False = off)."""
    crystal_mech_v2: bool = False
    """Zero-init pure-Python Crystal Sphere v2 exact rectangular placement & Relic gate module (False = off)."""
    orb_control_v1: bool = False
    """Zero-init Defect Orb-Control v1 reader for Calc6r3 CARDS.HAND_FLAGS bits 4..7 + continuous orb context."""
    fool_control_v1: bool = False
    """Zero-init pure-Python Fool Control v1 sequencing, choice, boss-hazard & omitted-power specialist."""
    defect_detail_v1: bool = False
    """Zero-init pure-Python Defect Detail v1 tactical module (Hand/Potion/Creature MLPs, False = off)."""
    ironclad_control_v1: bool = False
    """Zero-init Ironclad Control v1 per-card HAND/CHOICE/POTION tactical residual module (False = off)."""
    ironclad_control_v2: bool = False
    """Zero-init Ironclad Control v2 HAND/CREATURE/POTION/OPTION-CHOICE residual module stacked on V1 (False = off)."""
    silent_control_v1: bool = False
    """Zero-init pure-Python Silent Control v1 3-branch tactical module (HAND + CHOICE + CREATURE)."""
    coop_control_v1: bool = False
    coop_control_v2: bool = False
    """Zero-init pure-Python Multiplayer Co-op Control v1 4-branch module (HAND + SEAT + CREATURE + REST)."""
    silent_control_v2: bool = False
    """Zero-init pure-Python Silent Control v2 2-branch residual module stacked on Silent Control v1."""
    regent_control_v1: bool = False
    """Zero-init pure-Python Regent Control v1 3-branch causal tactical module (Stars/Forge/SB/Boss guards)."""
    regent_control_v2: bool = False
    """Zero-init pure-Python Regent Control v2 4-branch causal tactical module (Tainted/Bound/WP1/Boss/Pot/Rest/KD)."""
    necro_control_v1: bool = False
    """Zero-init pure-Python Necrobinder Control v1 module (Osty/Wither/Doom/Soul/Boss on HAND/CREATURE/CHOICE)."""
    necro_control_v2: bool = False
    """Zero-init pure-Python Necrobinder Control v2 module (Lethality/Slippery/Sandpit/Unpowered/Bounce/Enfeebling)."""
    draw_top_select_v1: bool = False
    """Zero-init pure-Python Draw-Top (Zone.DRAW POS=0/1) & Selection-Polarity v1 specialist (all-character)."""
    dominated_and_power_first_v1: bool = False
    """Zero-init pure-Python Dominated-Action & Power-Buff-First v1 specialist (all-character)."""
    enchant_select_v1: bool = False
    """Zero-init pure-Python 22-Enchantment Awareness v1 specialist on DECK_ENCHANT (all-character)."""

    def __post_init__(self) -> None:
        if isinstance(self.critic, Mapping):  # ModelConfig(**asdict(...)) round trip (checkpoints, kickstart)
            object.__setattr__(self, "critic", CriticConfig(**self.critic))
        assert (isinstance(self.value_bins, int) and not isinstance(self.value_bins, bool)
                and (self.value_bins == 0 or self.value_bins >= 2)), f"value_bins {self.value_bins}: 0 or >= 2"
        assert (math.isfinite(self.value_vmin) and math.isfinite(self.value_vmax)
                and self.value_vmin < self.value_vmax), (self.value_vmin, self.value_vmax)
        assert math.isfinite(self.value_sigma) and self.value_sigma > 0.0, self.value_sigma
        assert (isinstance(self.char_experts, int) and not isinstance(self.char_experts, bool)
                and self.char_experts >= 0), self.char_experts
        assert (isinstance(self.char_expert_ff, int) and not isinstance(self.char_expert_ff, bool)
                and self.char_expert_ff >= 0), self.char_expert_ff
        assert (self.char_experts > 0) == (self.char_expert_ff > 0), \
            "char_experts and char_expert_ff must both be > 0 or both 0"
        assert (isinstance(self.plan_slots, int) and not isinstance(self.plan_slots, bool)
                and 0 <= self.plan_slots <= MAX_PLAN_SLOTS), \
            f"plan_slots {self.plan_slots}: 0 <= plan_slots <= {MAX_PLAN_SLOTS}"
        assert isinstance(self.public_inputs_v2, bool), f"public_inputs_v2 {self.public_inputs_v2!r}: bool"
        assert isinstance(self.random_ban_input, bool), f"random_ban_input {self.random_ban_input!r}: bool"
        assert isinstance(self.fool_mech, bool), f"fool_mech {self.fool_mech!r}: bool"
        assert isinstance(self.crystal_mech, bool), f"crystal_mech {self.crystal_mech!r}: bool"
        assert isinstance(self.class_deck_mech, bool), f"class_deck_mech {self.class_deck_mech!r}: bool"
        assert isinstance(self.combat_tactical_v2, bool), f"combat_tactical_v2 {self.combat_tactical_v2!r}: bool"
        assert isinstance(self.pile_forecast_v1, bool), f"pile_forecast_v1 {self.pile_forecast_v1!r}: bool"
        assert isinstance(self.pile_forecast_v2, bool), f"pile_forecast_v2 {self.pile_forecast_v2!r}: bool"
        assert isinstance(self.calc5_inputs, bool), f"calc5_inputs {self.calc5_inputs!r}: bool"
        assert isinstance(self.calc6_inputs, bool), f"calc6_inputs {self.calc6_inputs!r}: bool"
        assert isinstance(self.calc6r6_inputs_v1, bool), f"calc6r6_inputs_v1 {self.calc6r6_inputs_v1!r}: bool"
        assert isinstance(self.macro_obs_v1, bool), f"macro_obs_v1 {self.macro_obs_v1!r}: bool"
        assert isinstance(self.macro_pubrun_fix_v1, bool), f"macro_pubrun_fix_v1 {self.macro_pubrun_fix_v1!r}: bool"
        assert not self.macro_pubrun_fix_v1 or self.macro_obs_v1, "macro_pubrun_fix_v1 requires macro_obs_v1 = True"
        assert isinstance(self.crystal_mech_v2, bool), f"crystal_mech_v2 {self.crystal_mech_v2!r}: bool"
        assert isinstance(self.orb_control_v1, bool), f"orb_control_v1 {self.orb_control_v1!r}: bool"
        assert isinstance(self.fool_control_v1, bool), f"fool_control_v1 {self.fool_control_v1!r}: bool"
        assert isinstance(self.defect_detail_v1, bool), f"defect_detail_v1 {self.defect_detail_v1!r}: bool"
        assert isinstance(self.ironclad_control_v1, bool), f"ironclad_control_v1 {self.ironclad_control_v1!r}: bool"
        assert isinstance(self.ironclad_control_v2, bool), f"ironclad_control_v2 {self.ironclad_control_v2!r}: bool"
        assert isinstance(self.silent_control_v1, bool), f"silent_control_v1 {self.silent_control_v1!r}: bool"
        assert isinstance(self.coop_control_v1, bool), f"coop_control_v1 {self.coop_control_v1!r}: bool"
        assert isinstance(self.coop_control_v2, bool), f"coop_control_v2 {self.coop_control_v2!r}: bool"
        assert isinstance(self.silent_control_v2, bool), f"silent_control_v2 {self.silent_control_v2!r}: bool"
        assert isinstance(self.regent_control_v1, bool), f"regent_control_v1 {self.regent_control_v1!r}: bool"
        assert isinstance(self.regent_control_v2, bool), f"regent_control_v2 {self.regent_control_v2!r}: bool"
        assert isinstance(self.necro_control_v1, bool), f"necro_control_v1 {self.necro_control_v1!r}: bool"
        assert isinstance(self.necro_control_v2, bool), f"necro_control_v2 {self.necro_control_v2!r}: bool"
        assert isinstance(self.draw_top_select_v1, bool), f"draw_top_select_v1 {self.draw_top_select_v1!r}: bool"
        assert isinstance(self.dominated_and_power_first_v1, bool), f"dominated_and_power_first_v1 {self.dominated_and_power_first_v1!r}: bool"
        assert isinstance(self.enchant_select_v1, bool), f"enchant_select_v1 {self.enchant_select_v1!r}: bool"

    def to_dict(self) -> dict[str, Any]:
        return model_config_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelConfig":
        return cls(**data)


def model_config_dict(config: ModelConfig) -> dict[str, Any]:
    """``asdict(config)`` omitting disabled optional feature keys (bit-identical to tree p4/p11 when off)."""
    d = asdict(config)
    if config.critic is None:
        del d["critic"]
    if config.value_bins == 0:
        for k in ("value_bins", "value_vmin", "value_vmax", "value_sigma"):
            del d[k]
    if config.char_experts == 0:
        for k in ("char_experts", "char_expert_ff"):
            del d[k]
    if not config.relic_mech:
        del d["relic_mech"]
    if not config.class_mech:
        del d["class_mech"]
    if not config.tactical_mech:
        del d["tactical_mech"]
    if config.plan_slots == 0:
        del d["plan_slots"]
    if not config.structured_obs:
        del d["structured_obs"]
    if not config.public_inputs_v2:
        del d["public_inputs_v2"]
    if not config.random_ban_input:
        del d["random_ban_input"]
    if not config.fool_mech:
        del d["fool_mech"]
    if not config.crystal_mech:
        del d["crystal_mech"]
    if not config.class_deck_mech:
        del d["class_deck_mech"]
    if not config.combat_tactical_v2:
        del d["combat_tactical_v2"]
    if not config.pile_forecast_v1:
        del d["pile_forecast_v1"]
    if not config.pile_forecast_v2:
        del d["pile_forecast_v2"]
    if not config.calc5_inputs:
        del d["calc5_inputs"]
    if not config.calc6_inputs:
        del d["calc6_inputs"]
    if not config.calc6r6_inputs_v1:
        del d["calc6r6_inputs_v1"]
    if not config.macro_obs_v1:
        del d["macro_obs_v1"]
    if not config.macro_pubrun_fix_v1:
        del d["macro_pubrun_fix_v1"]
    if not config.crystal_mech_v2:
        del d["crystal_mech_v2"]
    if not config.orb_control_v1:
        del d["orb_control_v1"]
    if not config.fool_control_v1:
        del d["fool_control_v1"]
    if not config.defect_detail_v1:
        del d["defect_detail_v1"]
    if not config.ironclad_control_v1:
        del d["ironclad_control_v1"]
    if not config.ironclad_control_v2:
        del d["ironclad_control_v2"]
    if not config.silent_control_v1:
        del d["silent_control_v1"]
    if not config.coop_control_v1:
        del d["coop_control_v1"]
    if not config.coop_control_v2:
        del d["coop_control_v2"]
    if not config.silent_control_v2:
        del d["silent_control_v2"]
    if not config.regent_control_v1:
        del d["regent_control_v1"]
    if not config.regent_control_v2:
        del d["regent_control_v2"]
    if not config.necro_control_v1:
        del d["necro_control_v1"]
    if not config.necro_control_v2:
        del d["necro_control_v2"]
    if not config.draw_top_select_v1:
        del d["draw_top_select_v1"]
    if not config.dominated_and_power_first_v1:
        del d["dominated_and_power_first_v1"]
    if not config.enchant_select_v1:
        del d["enchant_select_v1"]
    return d


def hl_gauss_probs(target: Tensor, edges: Tensor, vmin: float, vmax: float, sigma: float) -> Tensor:
    """Exact truncated HL-Gauss histogram target probabilities (B, K) over ``edges`` (K + 1,)."""
    y = target.float().clamp(vmin, vmax).unsqueeze(-1)
    cdf = torch.erf((edges.unsqueeze(0) - y) * (1.0 / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / (cdf[:, -1:] - cdf[:, :1]).clamp_min(1e-12)


PRESETS: Mapping[str, ModelConfig] = {
    # total parameters with the v0.113-sized synthetic vocab + catalog: 2.51M / 4.12M / 6.61M / ~19M
    "2.5m": ModelConfig(d_model=192, n_layers=4, n_heads=6, d_ff=512, d_id=32),
    "4m": ModelConfig(d_model=224, n_layers=4, n_heads=7, d_ff=896, d_id=64),
    "6.5m": ModelConfig(d_model=256, n_layers=6, n_heads=8, d_ff=960, d_id=64),
    "19m": ModelConfig(d_model=384, n_layers=8, n_heads=8, d_ff=1536, d_id=96),
    "19m-d12": ModelConfig(d_model=384, n_layers=12, n_heads=8, d_ff=1536, d_id=96),
    "19m-moe": ModelConfig(d_model=384, n_layers=8, n_heads=8, d_ff=1280, d_id=96,
                           char_experts=8, char_expert_ff=512),
}


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(approximate="tanh"), nn.Linear(d_hidden, d_out))


def _norm_mlp(d: int, d_out: int) -> nn.Sequential:
    """LayerNorm (no affine: the next linear layer absorbs it) followed by a 2-layer MLP."""
    return nn.Sequential(nn.LayerNorm(d, elementwise_affine=False), _mlp(d, d, d_out))


def _take(src: Tensor, idx: Tensor, valid: Tensor) -> Tensor:
    """``src[idx]`` where ``valid``, zero elsewhere.

    Invalid lookups read distinct rows (then masked) instead of one shared "none" row: the
    accumulating backward of a gather serialises on duplicate indices, and "none" is by far the
    most common relation (measured: 73% of a training step's GPU time before this).
    """
    alt = torch.arange(idx.shape[0], device=idx.device) % src.shape[0]
    return src[torch.where(valid, idx, alt)] * valid.unsqueeze(-1).to(src.dtype)


class _BagSum(torch.autograd.Function):
    """``F.embedding_bag(ids, table, mode="sum", padding_idx=0)`` with an atomic (``index_add_``) table gradient.

    The library's dense backward sorts all ids and sums every row's occurrences in one sequential loop per row;
    the "none" rows of the id regions occur ~24k times in one training micro-batch (measured: 10 ms per micro-step,
    15% of the learner's GPU time). Here each id column adds its rows' gradients atomically; padding ids go to
    distinct scratch rows (no contention on row 0) that are dropped. Same gradient up to fp32 summation order."""

    @staticmethod
    def forward(ctx: Any, ids: Tensor, table: Tensor) -> Tensor:
        ctx.save_for_backward(ids)
        ctx.n_rows = table.shape[0]
        return F.embedding_bag(ids, table, mode="sum", padding_idx=0)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[None, Tensor]:
        (ids,) = ctx.saved_tensors
        n, scratch = ctx.n_rows, 1024
        out = grad.new_zeros(n + scratch, grad.shape[1])
        spread = n + torch.arange(ids.shape[0], device=ids.device) % scratch
        for j in range(ids.shape[1]):
            col = ids[:, j]
            out.index_add_(0, torch.where(col > 0, col, spread), grad)
        out[0].zero_()
        return None, out[:n]


def embedding_bag_sum(ids: Tensor, table: Tensor, atomic: bool) -> Tensor:
    return _BagSum.apply(ids, table) if atomic else F.embedding_bag(ids, table, mode="sum", padding_idx=0)


class StaticPrior(nn.Module):
    """Embedding rows computed from catalog static features (schema 12.4 / 13 "static prior").

    For each category in ``layout.static`` the catalog features (categorical fields one-hot,
    numeric fields symlog) form a fixed matrix; an MLP maps every row to ``d_id``. Rows without a
    catalog entry (PAD/UNK/slack) are zero. Without a catalog the whole region is zero.
    """

    def __init__(self, layout: TokenLayout, catalog: Catalog | None, d_id: int, d_hidden: int) -> None:
        super().__init__()
        self.n_rows = layout.n_rows - layout.n_learned
        self.d_id = d_id
        self.cats: list[str] = []
        self.mlps = nn.ModuleDict()
        if catalog is None:
            return
        for cat, (_, rows, levels) in layout.static.items():
            x, valid = _static_matrix(catalog, cat, rows, levels)
            self.register_buffer(f"x_{cat}", torch.from_numpy(x), persistent=False)
            self.register_buffer(f"v_{cat}", torch.from_numpy(valid), persistent=False)
            self.mlps[cat] = _mlp(x.shape[1], d_hidden, d_id)
            self.cats.append(cat)

    def forward(self, like: Tensor) -> Tensor:
        if not self.cats:
            return like.new_zeros(self.n_rows, self.d_id)
        parts = [self.mlps[c](getattr(self, f"x_{c}")) * getattr(self, f"v_{c}")[:, None] for c in self.cats]
        return torch.cat(parts).to(like.dtype)


def _static_matrix(catalog: Catalog, cat: str, rows: int, levels: int) -> tuple[np.ndarray, np.ndarray]:
    sf = catalog.features(cat)
    ids, nums = sf.ids, sf.nums
    if ids.ndim == 2:  # non-leveled category: add a level axis
        ids, nums = ids[:, None], nums[:, None]
    V, L = ids.shape[:2]
    vocab = catalog.vocab
    parts = [np.eye(vocab.size(c), dtype=np.float32)[np.clip(ids[..., j], 0, vocab.size(c) - 1)]
             for j, c in enumerate(sf.id_cats)]
    # symlog clipped to +-SYMLOG_CLIP like every frame feature (schema 13): the real catalog carries 999999999
    # sentinels (relic merchant_cost of unsold relics, card max_upgrade_level of endlessly upgradable cards)
    # whose raw symlog (20.7) would dwarf every other static input
    sym = np.clip(np.sign(nums) * np.log1p(np.abs(nums)), -SYMLOG_CLIP, SYMLOG_CLIP)
    feat = np.concatenate([*parts, sym], axis=-1).astype(np.float32)
    lv = np.minimum(np.arange(levels), L - 1)
    out = np.zeros((rows, levels, feat.shape[-1]), np.float32)
    out[:V] = feat[:, lv]
    valid = np.zeros((rows, levels), np.float32)
    known = np.array(sorted(catalog.entries.get(cat, {})), np.int64)
    if known.size:
        valid[known] = 1.0
    return out.reshape(rows * levels, -1), valid.reshape(-1)


class Block(nn.Module):
    """Pre-norm transformer block; both LayerNorms are FiLM-modulated by the conditioning vector."""

    def __init__(self, d: int, n_heads: int, d_ff: int, d_cond: int,
                 char_experts: int = 0, char_expert_ff: int = 0) -> None:
        super().__init__()
        if d % n_heads:
            raise ValueError(f"d_model {d} not divisible by n_heads {n_heads}")
        self.h = n_heads
        self.ln1 = nn.LayerNorm(d, elementwise_affine=False)  # affine supplied by FiLM
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d, elementwise_affine=False)
        self.ff1 = nn.Linear(d, d_ff)
        self.ff2 = nn.Linear(d_ff, d)
        self.film = nn.Linear(d_cond, 4 * d)
        self.char_experts = char_experts
        if char_experts > 0:
            assert char_expert_ff > 0
            self.exp_w1 = nn.Parameter(torch.empty(char_experts, d, char_expert_ff))
            self.exp_b1 = nn.Parameter(torch.zeros(char_experts, char_expert_ff))
            self.exp_w2 = nn.Parameter(torch.zeros(char_experts, char_expert_ff, d))
            self.exp_b2 = nn.Parameter(torch.zeros(char_experts, d))

    def forward(self, x: Tensor, mask: Tensor, cond: Tensor, char_id: Tensor | None = None) -> Tensor:
        B, T, d = x.shape
        s1, b1, s2, b2 = self.film(cond).unsqueeze(1).chunk(4, dim=-1)
        h = self.ln1(x) * (1 + s1) + b1
        q, k, v = self.qkv(h).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        h = self.ln2(x) * (1 + s2) + b2
        out = x + self.ff2(F.gelu(self.ff1(h), approximate="tanh"))
        if self.char_experts > 0:
            assert char_id is not None
            w1 = self.exp_w1[char_id]
            eb1 = self.exp_b1[char_id].unsqueeze(1)
            w2 = self.exp_w2[char_id]
            eb2 = self.exp_b2[char_id].unsqueeze(1)
            eh = torch.bmm(h, w1)
            e = F.gelu(eh + eb1.to(eh.dtype), approximate="tanh")
            eo = torch.bmm(e, w2)
            out = out + eo + eb2.to(eo.dtype)
        return out


class SpireNet(nn.Module):
    """Entity transformer policy/value network.

    ``forward(batch)`` returns ``logits`` (B, A) float32 with padded actions at ``-inf``,
    ``value``, ``pwin_logit``, ``floors_pred``, ``hp_pred`` (B,) float32. Works under
    ``torch.autocast(dtype=torch.bfloat16)`` and ``torch.inference_mode``.
    """

    id_droppable: Tensor
    _intent_missing_columns: Tensor
    val_edges: Tensor
    val_centers: Tensor

    def __init__(self, layout: TokenLayout, config: ModelConfig = PRESETS["2.5m"],
                 catalog: Catalog | None = None, *,
                 relic_mech_v2: bool | None = None,
                 fool_control_v2: bool | None = None,
                 calc6r5_fixes: bool | None = None) -> None:
        super().__init__()
        if catalog is not None and catalog.vocab.hash != layout.vocab_hash:
            raise ValueError("catalog and layout were built from different vocabularies")
        self.config = config
        auto_r5p = bool(
            config.calc6r6_inputs_v1
            or config.draw_top_select_v1
            or config.enchant_select_v1
            or config.dominated_and_power_first_v1
            or config.pile_forecast_v2
            or config.macro_pubrun_fix_v1
        )
        use_relic_v2 = auto_r5p if relic_mech_v2 is None else bool(relic_mech_v2)
        use_fool_v2 = auto_r5p if fool_control_v2 is None else bool(fool_control_v2)
        use_r5_fixes = (auto_r5p or use_relic_v2 or use_fool_v2) if calc6r5_fixes is None else bool(calc6r5_fixes)
        self.layout_hash = layout.vocab_hash
        d, c = config.d_model, config.d_cond
        self.decoder = FeatureDecoder(layout)
        self.ids = nn.Embedding(layout.n_learned, config.d_id, padding_idx=0)
        self.static = StaticPrior(layout, catalog, config.d_id, config.d_static)
        droppable = torch.zeros(layout.n_rows, dtype=torch.bool)
        for cat in self.static.cats:
            off, rows = layout.regions[cat]
            droppable[off : off + rows] = True
        self.register_buffer("id_droppable", droppable, persistent=False)
        self.type_emb = nn.Embedding(layout.n_types, d)
        self._fc_lo, self._fc_hi = layout.forecast_cols  # FORECAST's own wide columns; in_proj reads [:fc_lo]
        self._cc_lo, self._cc_hi = layout.calc_cols  # the calc rows' own wide columns (after the forecast's)
        self.in_proj = nn.Linear(config.d_id + self._fc_lo, d)
        self.link_own = nn.Linear(d, d, bias=False)
        self.link_rel = nn.Linear(d, d, bias=False)
        self.phi_var = _norm_mlp(d, d)
        self.phi_kid = _norm_mlp(d, d)
        self.in_norm = nn.LayerNorm(d)
        self.cond_asc = nn.Embedding(16, c)
        self.cond_seats = nn.Embedding(5, c)
        self.cond_char = nn.Embedding(layout.character_rows, c)
        self.cond_mlp = _mlp(c, c, c)
        self.blocks = nn.ModuleList([Block(d, config.n_heads, config.d_ff, c,
                                           config.char_experts, config.char_expert_ff)
                                     for _ in range(config.n_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.act_refs = nn.Linear(3 * d, d, bias=False)  # [source | target | acting seat] token states
        self.act_ctx = nn.Linear(d, d, bias=False)
        # no final bias: a shift common to all logits gets no gradient through the softmax
        self.act_score = nn.Sequential(nn.LayerNorm(d, elementwise_affine=False), nn.Linear(d, d),
                                       nn.GELU(approximate="tanh"), nn.Linear(d, 1, bias=False))
        # Parameterless hook point right after additive action-logit deltas (before CycleBan masking)
        self.act_score_out = nn.Identity()
        self.value_head: nn.Sequential | None = None
        self.val_dist: nn.Sequential | None = None
        if config.value_bins > 0:
            self.val_dist = _norm_mlp(d, config.value_bins)
            edges = torch.linspace(config.value_vmin, config.value_vmax, config.value_bins + 1, dtype=torch.float32)
            self.register_buffer("val_edges", edges, persistent=False)
            self.register_buffer("val_centers", 0.5 * (edges[:-1] + edges[1:]), persistent=False)
        else:
            self.value_head = _norm_mlp(d, 1)
        self.aux_head = _norm_mlp(d, 3)
        self.history_proj: nn.Linear | None = None
        self.plan_cond_emb: nn.Embedding | None = None
        self.plan_global_emb: nn.Embedding | None = None
        self.plan_post_emb: nn.Embedding | None = None
        self.structured_obs: StructuredObsModule | None = None
        self.public_inputs_v2: PublicInputsV2Module | None = None
        self.ban_cond_proj: nn.Linear | None = None
        self.fool_mech: FoolMechModule | None = None
        self.crystal_mech: CrystalMechModule | None = None
        self.class_deck_mech: ClassDeckMechModule | None = None
        self.combat_tactical_v2: CombatTacticalV2Module | None = None
        self.pile_forecast_v1: PileForecastV1Module | None = None
        self.pile_forecast_v2: PileForecastV2Module | None = None
        self.calc5_inputs: Calc5InputsModule | None = None
        self.calc6_inputs: Calc6InputsModule | None = None
        self.calc6r6_inputs_v1: Calc6r6InputsV1Module | None = None
        self.macro_obs_v1: MacroObsV1Module | None = None
        self.crystal_mech_v2: CrystalMechV2Module | None = None
        self.orb_control_v1: OrbControlV1Module | None = None
        self.fool_control_v1: FoolControlV1Module | None = None
        self.defect_detail_v1: DefectDetailV1Module | None = None
        self.ironclad_control_v1: IroncladControlV1Module | None = None
        self.ironclad_control_v2: IroncladControlV2Module | None = None
        self.silent_control_v1: SilentControlV1Module | None = None
        self.coop_control_v1: CoopControlV1Module | None = None
        self.coop_control_v2: CoopControlV2Module | None = None
        self.silent_control_v2: SilentControlV2Module | None = None
        self.regent_control_v1: RegentControlV1Module | None = None
        self.regent_control_v2: RegentControlV2Module | None = None
        self.necro_control_v1: NecroControlV1Module | None = None
        self.necro_control_v2: NecroControlV2Module | None = None
        self.draw_top_select_v1: DrawTopAndSelectPolarityV1Module | None = None
        self.dominated_and_power_first_v1: DominatedAndPowerFirstV1Module | None = None
        self.enchant_select_v1: EnchantSelectV1Module | None = None
        self._ban_card_off, self._ban_card_rows = layout.regions["card"]
        if "card" in layout.static:
            self._ban_card_static_off, _, self._ban_card_levels = layout.static["card"]
        else:
            self._ban_card_static_off, self._ban_card_levels = 0, 1
        self.reset_parameters()
        # Construct after the original initialization: disabled history retains the original RNG path.
        if layout.public_history:
            self.history_proj = nn.Linear(HISTORY_ROWS * d + 2 * config.d_id + HISTORY_STATS, d, bias=False)
            nn.init.zeros_(self.history_proj.weight)
        self._history_kind = layout.regions["p:kind"][0]
        self._history_kind_sub = layout.regions["p:kind_sub"][0]
        self.cycle_ban = layout.cycle_ban
        # spire.rules: unless "mask" the forward adds the removal teach term (no parameter); a plain attribute, so an
        # evaluation may play a "teach" network "free" (spire.habit_eval --rules-mode free)
        self.rules_mode = layout.rules_mode
        self.multiseat_intent_missing: nn.Parameter | None = None
        missing = [config.d_id + layout.num_offsets[Ent.INTENT] + j
                   for j, feature in enumerate(SPECS[Ent.INTENT].nums) if feature.mode == Mode.MISS]
        assert len(missing) == 4
        self.register_buffer("_intent_missing_columns", torch.tensor(missing), persistent=False)
        if config.seat_symmetry:
            # Missing seat 1..3 features are ONE, not zero, in single-player frames. Their
            # trained constant columns must survive exactly on that path. Multi-seat frames
            # use a separate four-column matrix; all other projection weights stay shared.
            self.multiseat_intent_missing = nn.Parameter(self.in_proj.weight[:, missing].detach().clone())
        self.coop_screen: nn.Embedding | None = None
        self._legacy_input_width = config.d_id + layout.legacy_n_wide
        self._seat_screen_slot = 0
        if layout.coop_features:
            # Keep the legacy embedding-bag reduction unchanged. This categorical
            # contribution is separate, zero initially, and attached to SEATS only.
            self.coop_screen = nn.Embedding(16, d, padding_idx=0)
            nn.init.zeros_(self.coop_screen.weight)
            self._seat_screen_slot = layout.derived_slot[Ent.SEAT]["acts"]
            with torch.no_grad():
                self.in_proj.weight[:, self._legacy_input_width:].zero_()
        self.bag_atomic = False  # atomic embedding-bag table gradient (_BagSum); identical forward
        self.mend_target_gate: nn.Parameter | None = None
        if layout.mend_target:
            self.mend_target_gate = nn.Parameter(torch.zeros(()))
        # Constructed last: a layout without forecast keeps every earlier RNG draw and parameter.
        self.forecast_in: nn.Linear | None = None
        self.forecast_gate: nn.Parameter | None = None
        if layout.forecast:
            self.forecast_in = nn.Linear(self._fc_hi - self._fc_lo, d, bias=False)
            nn.init.normal_(self.forecast_in.weight, std=config.init_std)
            self.forecast_gate = nn.Parameter(torch.zeros(()))
        # Calc: constructed after the forecast's parameters; drawn from a fixed generator (as the migration does).
        self.calc_in: nn.Linear | None = None
        self.calc_gate: nn.Parameter | None = None
        if layout.calc:
            self.calc_in = nn.Linear(self._cc_hi - self._cc_lo, d, bias=False)
            g = torch.Generator().manual_seed(CALC_INIT_SEED)
            with torch.no_grad():
                new_rows = calc_type_rows(layout.forecast)
                self.type_emb.weight[new_rows:N_ENT_CALC] = torch.empty(N_ENT_CALC - new_rows, d).normal_(
                    0.0, config.init_std, generator=g)
                self.calc_in.weight.copy_(torch.empty(self.calc_in.weight.shape).normal_(
                    0.0, config.init_std, generator=g))
            self.calc_gate = nn.Parameter(torch.zeros(len(CALC_ENTS)))
        # Route summary: constructed after the calc parameters (a model without it keeps its RNG path); type_emb row
        # 24 and ahead_in from a fixed generator, as the migration draws them; the gate is 0 for born and migrated
        # networks alike.
        self._ah_lo, self._ah_hi = layout.ahead_cols
        self.ahead_in: nn.Linear | None = None
        self.ahead_gate: nn.Parameter | None = None
        if layout.route_summary:
            self.ahead_in = nn.Linear(self._ah_hi - self._ah_lo, d, bias=False)
            row, w = ahead_init(d, self.ahead_in.weight.shape, config.init_std)
            with torch.no_grad():
                self.type_emb.weight[int(Ent.AHEAD)] = row
                self.ahead_in.weight.copy_(w)
            self.ahead_gate = nn.Parameter(torch.zeros(()))
        # RelicMech: zero-gated per-relic discrete counter/trigger prior + zero-hop global trigger summary;
        # deterministic own generator, zero gates at init/migration, no RNG impact when off.
        self.relic_mech: RelicMech | None = None
        if config.relic_mech:
            self.relic_mech = RelicMech(layout, catalog, d, config.init_std, v2=use_relic_v2)
        # ClassMech: zero-gated unified encoder for DEFECT Orbs, NECROBINDER Osty/Doom, FOOL Arrows/Melodies,
        # REGENT Sovereign Blade/Stars, SILENT dynamic cards (KNIFE_TRAP/etc.) & Potions; zero RNG impact when off.
        self.class_mech: ClassMech | None = None
        if config.class_mech:
            self.class_mech = ClassMech(layout, catalog, d, config.init_std)
        self.tactical_mech: TacticalMech | None = None
        if config.tactical_mech:
            self.tactical_mech = TacticalMech(layout, catalog, d, config.init_std)
        self._mech_slots: MechSlots | None = None
        if (
            self.relic_mech is not None
            or self.class_mech is not None
            or self.tactical_mech is not None
            or config.fool_mech
            or config.class_deck_mech
            or config.combat_tactical_v2
            or config.pile_forecast_v1
            or config.pile_forecast_v2
            or config.macro_obs_v1
        ):
            mslots = MechSlots.from_layout(layout)
            self._mech_slots = mslots
            self.register_buffer("_mech_seat_cols", torch.tensor(mslots.seat_cols_tuple, dtype=torch.long), persistent=False)
            self.register_buffer(
                "_mech_turn_cols",
                torch.tensor(mslots.turn_cols_tuple, dtype=torch.long) if mslots.has_turn else torch.empty(0, dtype=torch.long),
                persistent=False,
            )
            orb_tbl, _ = build_orb_type_table(layout, catalog)
            self.register_buffer("_mech_orb_type_tbl", orb_tbl, persistent=False)
        # The critic tower: constructed last, under a forked RNG (a network with the tower leaves the global RNG where
        # one without it does) and initialised from its own generator (notes/critic/contract.md 2.2).
        self.critic: CriticTower | None = None
        if config.critic is not None:
            with torch.random.fork_rng(devices=[]):
                self.critic = CriticTower(config.critic, d, c, config.init_std)
        # Zero-init Plan Token embeddings (notes/next/agy-review-1125.md §10b):
        # only instantiated when plan_slots > 0; zero RNG impact when off or on, exact 0.0 delta at Step 0.
        if config.plan_slots > 0:
            n_plans = config.plan_slots + 1
            with torch.random.fork_rng(devices=[]):
                self.plan_cond_emb = nn.Embedding(n_plans, c)
                self.plan_global_emb = nn.Embedding(n_plans, d)
                self.plan_post_emb = nn.Embedding(n_plans, d)
            nn.init.zeros_(self.plan_cond_emb.weight)
            nn.init.zeros_(self.plan_global_emb.weight)
            nn.init.zeros_(self.plan_post_emb.weight)
        # Zero-init Structured Obs module (AoE per-target var binding, FORECAST candidate grouping, Table 20 STRUCT_REF):
        # zero RNG impact when off or on, exact 0.0 forward diff at Step 0.
        if config.structured_obs:
            assert layout.structured_obs, "model.structured_obs requires tokenizer.structured_obs=true"
            with torch.random.fork_rng(devices=[]):
                self.structured_obs = StructuredObsModule(layout, d, config.d_id, config.init_std)
        # Zero-init Public Inputs v2 module (CONTRACT_INPUT_1129.md: TriggerArmed + Tables 21-24):
        # zero RNG impact when off or on, exact 0.0 forward diff at Step 0.
        if config.public_inputs_v2:
            assert layout.public_inputs_v2, "model.public_inputs_v2 requires tokenizer.public_inputs_v2=true"
            with torch.random.fork_rng(devices=[]):
                self.public_inputs_v2 = PublicInputsV2Module(layout, d, config.d_id, config.init_std)
        # Zero-init per-episode random-ban card-set conditioning (learning/report.md §2):
        # reuses existing learned + static card embeddings, projects [mean_emb | ban_active | ban_frac] into c
        # with exact 0.0 delta on free episodes and at Step 0 after hot-migration; zero RNG impact.
        if config.random_ban_input:
            with torch.random.fork_rng(devices=[]):
                self.ban_cond_proj = nn.Linear(config.d_id + 2, c, bias=True)
            nn.init.zeros_(self.ban_cond_proj.weight)
            nn.init.zeros_(self.ban_cond_proj.bias)
        # Zero-init pure-Python Fool mechanism completion module:
        # independent residual additions (never widening legacy GEMMs), exact 0.0 Step-0 diff, zero RNG impact.
        if config.fool_mech:
            with torch.random.fork_rng(devices=[]):
                self.fool_mech = FoolMechModule(layout, catalog, d, config.init_std)
        # Zero-init pure-Python Crystal Sphere geometric mechanism module:
        # 100% public-only 2x2 Curse inference + click geometry, exact 0.0 Step-0 diff, zero RNG impact.
        if config.crystal_mech:
            with torch.random.fork_rng(devices=[]):
                self.crystal_mech = CrystalMechModule(layout, catalog, d, config.init_std)
        # Zero-init pure-Python Class & Deck mechanism module:
        # all-class card/deck/power/relic corrections + RELIC_TRADER (LOSE, GAIN) fix, exact 0.0 Step-0 diff, zero RNG impact.
        if config.class_deck_mech:
            with torch.random.fork_rng(devices=[]):
                self.class_deck_mech = ClassDeckMechModule(layout, catalog, d, config.init_std)
        # Zero-init pure-Python Combat Tactical v2 module:
        # X-cost eff_X, live potion crosses, in-hand ordering, Double-Boss F48/F49 & Aeonglass WP_LEFT==1 protection.
        if config.combat_tactical_v2:
            with torch.random.fork_rng(devices=[]):
                self.combat_tactical_v2 = CombatTacticalV2Module(
                    layout, catalog, d, config.init_std, bugfix_1204=use_r5_fixes
                )
        # Zero-init pure-Python Pile Summary & Next-Hand Forecast v1 module (inputs3.md §4.1):
        # strictly causal exchangeable-multiset pile stats, exact reshuffle-aware hypergeometric & carryover context.
        if config.pile_forecast_v1:
            with torch.random.fork_rng(devices=[]):
                self.pile_forecast_v1 = PileForecastV1Module(layout, catalog, d, config.init_std)
        if config.pile_forecast_v2:
            with torch.random.fork_rng(devices=[]):
                self.pile_forecast_v2 = PileForecastV2Module(layout, catalog, d, config.init_std)
        # Zero-init Calc5 truth-table & Dread Dominion module (POT_CALC/CARD_X_CALC/FOE_CALC5 + GLOBAL[62..63]):
        # zero RNG impact when off or on, exact 0.0 forward diff at Step 0.
        if config.calc5_inputs:
            assert layout.calc5_inputs, "model.calc5_inputs requires tokenizer.calc5_inputs=true"
            with torch.random.fork_rng(devices=[]):
                self.calc5_inputs = Calc5InputsModule(layout, d, config.d_id, config.init_std)
        # Zero-init Calc6 combat truth-table module (FOE_CALC6/TURN_CALC6):
        # zero RNG impact when off or on, exact 0.0 forward diff at Step 0.
        if config.calc6_inputs:
            assert layout.calc6_inputs, "model.calc6_inputs requires tokenizer.calc6_inputs=true"
            with torch.random.fork_rng(devices=[]):
                self.calc6_inputs = Calc6InputsModule(layout, d, config.init_std)
        if config.calc6r6_inputs_v1:
            assert layout.calc6r6_inputs, "model.calc6r6_inputs_v1 requires tokenizer.calc6r6_inputs=true"
            with torch.random.fork_rng(devices=[]):
                self.calc6r6_inputs_v1 = Calc6r6InputsV1Module(
                    layout, catalog.vocab if catalog is not None else None, d, config.init_std
                )
        # Zero-init pure-Python Wave-3B Macro & Encounter Observation Super-Module:
        # RestMacroV1 + DeckOfferMacroV1 + MapBossMacroV1 + ShopBudgetMacroV1 + EventMacroV1 + KnowledgeDemon/Wither/IC/Silent.
        if config.macro_obs_v1:
            with torch.random.fork_rng(devices=[]):
                self.macro_obs_v1 = MacroObsV1Module(
                    layout, catalog, d, config.init_std, pubrun_fix_v1=config.macro_pubrun_fix_v1
                )
        # Zero-init pure-Python Crystal Sphere v2 exact rectangular placement & Relic gate module:
        # 100% public-only 2x2/3x1/1x2/4x4 completion & surgical Small advantage; weight_decay=0.0 in AdamW.
        if config.crystal_mech_v2:
            with torch.random.fork_rng(devices=[]):
                self.crystal_mech_v2 = CrystalMechV2Module(layout, catalog, d, config.init_std)
        # Zero-init Defect Orb-Control v1 reader (Calc6r3 CARDS.HAND_FLAGS bits 4..7 + continuous orb context):
        # zero schema/tokenizer change, zero RNG impact when off or on, exact 0.0 Step-0 diff.
        if config.orb_control_v1:
            with torch.random.fork_rng(devices=[]):
                self.orb_control_v1 = OrbControlV1Module(layout, d, catalog, config.init_std)
        if config.fool_control_v1:
            with torch.random.fork_rng(devices=[]):
                self.fool_control_v1 = FoolControlV1Module(layout, d, catalog, config.init_std, v2=use_fool_v2)
        if config.defect_detail_v1:
            with torch.random.fork_rng(devices=[]):
                self.defect_detail_v1 = DefectDetailV1Module(layout, d, catalog, config.init_std)
        if config.ironclad_control_v1:
            with torch.random.fork_rng(devices=[]):
                self.ironclad_control_v1 = IroncladControlV1Module(layout, d, catalog, config.init_std)
        if config.ironclad_control_v2:
            with torch.random.fork_rng(devices=[]):
                self.ironclad_control_v2 = IroncladControlV2Module(layout, d, catalog, config.init_std)
        if config.silent_control_v1:
            with torch.random.fork_rng(devices=[]):
                self.silent_control_v1 = SilentControlV1Module(layout, d, catalog, config.init_std)
        if config.coop_control_v1:
            with torch.random.fork_rng(devices=[]):
                self.coop_control_v1 = CoopControlV1Module(layout, d, catalog, config.init_std)
        if config.coop_control_v2:
            with torch.random.fork_rng(devices=[]):
                self.coop_control_v2 = CoopControlV2Module(layout, d, catalog, config.init_std)
        if config.silent_control_v2:
            with torch.random.fork_rng(devices=[]):
                self.silent_control_v2 = SilentControlV2Module(layout, d, catalog, config.init_std)
        if config.regent_control_v1:
            with torch.random.fork_rng(devices=[]):
                self.regent_control_v1 = RegentControlV1Module(layout, d, catalog, config.init_std)
        if config.regent_control_v2:
            with torch.random.fork_rng(devices=[]):
                self.regent_control_v2 = RegentControlV2Module(layout, d, catalog, config.init_std)
        if config.necro_control_v1:
            with torch.random.fork_rng(devices=[]):
                self.necro_control_v1 = NecroControlV1Module(layout, d, catalog, config.init_std)
        if config.necro_control_v2:
            with torch.random.fork_rng(devices=[]):
                self.necro_control_v2 = NecroControlV2Module(layout, d, catalog, config.init_std)
        if config.draw_top_select_v1:
            with torch.random.fork_rng(devices=[]):
                self.draw_top_select_v1 = DrawTopAndSelectPolarityV1Module(layout, d, catalog, config.init_std)
        if config.dominated_and_power_first_v1:
            with torch.random.fork_rng(devices=[]):
                self.dominated_and_power_first_v1 = DominatedAndPowerFirstV1Module(layout, d, catalog, config.init_std)
        if config.enchant_select_v1:
            with torch.random.fork_rng(devices=[]):
                self.enchant_select_v1 = EnchantSelectV1Module(layout, d, catalog, config.init_std)
        # Dense character-vocab-id -> expert-slot mapping so REGENT (8) and SILENT (10) never collide on expert 7.
        n_char_rows = max(layout.regions["character"][1], max(1, config.char_experts))
        c2e = torch.arange(n_char_rows, dtype=torch.long).clamp(0, max(0, config.char_experts - 1))
        if config.char_experts > 0 and catalog is not None and "character" in catalog.vocab.categories:
            real_slot = 0
            for vid, nm in enumerate(catalog.vocab["character"].entries):
                if vid >= n_char_rows:
                    break
                u = nm.upper()
                if u.startswith("<") or "DEPRECATED" in u or "RANDOM" in u or "ROTATING" in u:
                    c2e[vid] = 0
                else:
                    c2e[vid] = real_slot % config.char_experts
                    real_slot += 1
        self.register_buffer("_char_to_expert", c2e, persistent=False)

    def reset_parameters(self) -> None:
        std = self.config.init_std
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=std)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()
        out_std = std / (2 * self.config.n_layers) ** 0.5  # GPT-2 style residual scaling
        for b in cast(Sequence[Block], self.blocks):
            nn.init.normal_(b.proj.weight, std=out_std)
            nn.init.normal_(b.ff2.weight, std=out_std)
            if b.char_experts > 0:
                nn.init.normal_(b.exp_w1, std=std)
                nn.init.zeros_(b.exp_b1)
                nn.init.zeros_(b.exp_w2)
                nn.init.zeros_(b.exp_b2)
        if self.history_proj is not None:
            nn.init.zeros_(self.history_proj.weight)
        if self.plan_cond_emb is not None:
            nn.init.zeros_(self.plan_cond_emb.weight)
        if self.plan_global_emb is not None:
            nn.init.zeros_(self.plan_global_emb.weight)
        if self.plan_post_emb is not None:
            nn.init.zeros_(self.plan_post_emb.weight)
        if self.structured_obs is not None:
            self.structured_obs.reset_deterministic(self.config.init_std)
        if self.public_inputs_v2 is not None:
            self.public_inputs_v2.reset_deterministic(self.config.init_std)
        if self.ban_cond_proj is not None:
            nn.init.zeros_(self.ban_cond_proj.weight)
            nn.init.zeros_(self.ban_cond_proj.bias)
        if self.fool_mech is not None:
            self.fool_mech.reset_deterministic(self.config.init_std)
        if self.crystal_mech is not None:
            self.crystal_mech.reset_deterministic(self.config.init_std)
        if self.class_deck_mech is not None:
            self.class_deck_mech.reset_deterministic(self.config.init_std)
        if self.combat_tactical_v2 is not None:
            self.combat_tactical_v2.reset_deterministic(self.config.init_std)
        if self.pile_forecast_v1 is not None:
            self.pile_forecast_v1.reset_deterministic(self.config.init_std)
        if self.pile_forecast_v2 is not None:
            self.pile_forecast_v2.reset_deterministic(self.config.init_std)
        if self.calc5_inputs is not None:
            self.calc5_inputs.reset_deterministic(self.config.init_std)
        if self.calc6_inputs is not None:
            self.calc6_inputs.reset_deterministic(self.config.init_std)
        if self.calc6r6_inputs_v1 is not None:
            self.calc6r6_inputs_v1.reset_deterministic(self.config.init_std)
        if self.macro_obs_v1 is not None:
            self.macro_obs_v1.reset_deterministic(self.config.init_std)
        if self.crystal_mech_v2 is not None:
            self.crystal_mech_v2.reset_deterministic(self.config.init_std)
        if self.orb_control_v1 is not None:
            self.orb_control_v1.reset_deterministic(self.config.init_std)
        if self.fool_control_v1 is not None:
            self.fool_control_v1.reset_deterministic(self.config.init_std)
        if self.defect_detail_v1 is not None:
            self.defect_detail_v1.reset_deterministic(self.config.init_std)
        if self.ironclad_control_v1 is not None:
            self.ironclad_control_v1.reset_deterministic(self.config.init_std)
        if self.ironclad_control_v2 is not None:
            self.ironclad_control_v2.reset_deterministic(self.config.init_std)
        if self.silent_control_v1 is not None:
            self.silent_control_v1.reset_deterministic(self.config.init_std)
        if self.coop_control_v1 is not None:
            self.coop_control_v1.reset_deterministic(self.config.init_std)
        if self.coop_control_v2 is not None:
            self.coop_control_v2.reset_deterministic(self.config.init_std)
        if self.silent_control_v2 is not None:
            self.silent_control_v2.reset_deterministic(self.config.init_std)
        if self.regent_control_v1 is not None:
            self.regent_control_v1.reset_deterministic(self.config.init_std)
        if self.regent_control_v2 is not None:
            self.regent_control_v2.reset_deterministic(self.config.init_std)
        if self.necro_control_v1 is not None:
            self.necro_control_v1.reset_deterministic(self.config.init_std)
        if self.necro_control_v2 is not None:
            self.necro_control_v2.reset_deterministic(self.config.init_std)
        if self.draw_top_select_v1 is not None:
            self.draw_top_select_v1.reset_deterministic(self.config.init_std)
        if self.dominated_and_power_first_v1 is not None:
            self.dominated_and_power_first_v1.reset_deterministic(self.config.init_std)
        if self.enchant_select_v1 is not None:
            self.enchant_select_v1.reset_deterministic(self.config.init_std)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------ forward
    def character_condition(self, chars: Tensor) -> Tensor:
        """Mean of present characters; the zero-seat row is collation padding."""
        present = chars > 0
        summed = (self.cond_char(chars) * present.unsqueeze(-1)).sum(1)
        return summed / present.sum(1).clamp_min(1).unsqueeze(-1)

    def _project_entities(self, features: Tensor, types: Tensor, multi: Tensor | None) -> Tensor:
        if self.coop_screen is None:
            legacy = self.in_proj(features)
            weight = self.in_proj.weight
        else:
            # Widening GEMM's reduction can change old floating-point bits even
            # when the added columns are zero. Preserve its original shape.
            base = features[:, :self._legacy_input_width].contiguous()
            weight = self.in_proj.weight[:, :self._legacy_input_width].contiguous()
            legacy = F.linear(base, weight, self.in_proj.bias)
            extra = F.linear(features[:, self._legacy_input_width:],
                             self.in_proj.weight[:, self._legacy_input_width:])
            features = base
        if self.multiseat_intent_missing is None or multi is None:
            result = legacy
        else:
            weight = weight.index_copy(1, self._intent_missing_columns, self.multiseat_intent_missing)
            projected = F.linear(features, weight, self.in_proj.bias)
            intent_like = types == int(Ent.INTENT)
            if self.forecast_in is not None:  # forecast rows mirror the intent columns, so their override too
                intent_like = intent_like | (types == int(Ent.FORECAST))
            result = torch.where((intent_like & multi).unsqueeze(-1), projected, legacy)
        return result if self.coop_screen is None else result + extra

    def _coop_screen_features(self, types: Tensor, raw: Tensor) -> Tensor:
        assert self.coop_screen is not None
        screen = torch.where(types == int(Ent.SEAT), (raw[:, self._seat_screen_slot].long() >> 1) & 15, 0)
        return self.coop_screen(screen)

    def forward(self, batch: Batch, *, flags: BatchFastFlags = FULL_FAST_FLAGS) -> dict[str, Tensor]:
        return self._forward(batch, flags=flags)[0]

    def forward_critic(
        self, batch: Batch, crit: Tensor, *, flags: BatchFastFlags = FULL_FAST_FLAGS
    ) -> dict[str, Tensor]:
        """``forward``'s outputs (the same tensors: the logits are computed before CRIT is read) plus the tower's
        ``vc`` (B, 3) = (V_WIN, V_PROG, V_SURV) and ``win_logit_c`` (B,) from the detached final token states and
        condition vector and ``crit`` (B, 2 + K) (notes/critic/contract.md 2.2)."""
        assert self.critic is not None, "forward_critic needs model.critic"
        out, h, c = self._forward(batch, flags=flags)
        vc, win_logit = self.critic(h, c, batch["tok_mask"], crit)
        return {**out, "vc": vc, "win_logit_c": win_logit}

    def _forward_critic_with_pre(
        self, batch: Batch, crit: Tensor, _pre: dict[str, Any], *, flags: BatchFastFlags = FULL_FAST_FLAGS
    ) -> dict[str, Tensor]:
        assert self.critic is not None, "forward_critic needs model.critic"
        out, h, c = self._forward(batch, _pre=_pre, flags=flags)
        vc, win_logit = self.critic(h, c, batch["tok_mask"], crit)
        return {**out, "vc": vc, "win_logit_c": win_logit}

    def _forward(
        self,
        batch: Batch,
        *,
        _pre: dict[str, Any] | None = None,
        flags: BatchFastFlags = FULL_FAST_FLAGS,
    ) -> tuple[dict[str, Tensor], Tensor, Tensor]:
        """(outputs, final token states after ``out_norm`` (B, T, d), condition vector (B, d_cond))."""
        has_ms, has_crys, has_map, has_nc = flags
        combat_fast = (not has_map) and (not has_nc)
        tok_mask, act_mask = batch["tok_mask"], batch["act_mask"]
        B, T = tok_mask.shape
        A = act_mask.shape[1]
        Nk, Nv = batch["kid_mask"].shape[0], batch["var_mask"].shape[0]
        BT = B * T
        k0, v0, a0 = BT, BT + Nk, BT + Nk + Nv
        N = a0 + B * A
        d = self.config.d_model

        # 1. entity embedding (unpadded rows), scattered into the padded layout: rows 0..N-1, zero
        #    row N ("none"), sink row N+1 for capacity padding (dropped)
        types, dest = batch["types"], batch["dest"]
        dec_types = (
            types.masked_fill(types >= int(Ent.STRUCT_REF), 0)
            if (self.structured_obs is not None or self.public_inputs_v2 is not None
                or self.calc5_inputs is not None or self.calc6_inputs is not None
                or self.calc6r6_inputs_v1 is not None)
            else types
        )
        ids, wide = self.decoder(dec_types, batch["raw"])
        if self.ahead_in is not None:
            wide_ah = wide[:, self._ah_lo : self._ah_hi]
        if self.calc_in is not None:
            wide_cc = wide[:, self._cc_lo : self._cc_hi]
        if self.forecast_in is not None:
            wide_fc = wide[:, self._fc_lo : self._fc_hi]
        if self.forecast_in is not None or self.calc_in is not None:
            wide = wide[:, : self._fc_lo]
        p = self.config.id_dropout
        if self.training and p > 0 and self.static.cats:
            drop = self.id_droppable[ids] & (torch.rand(ids.shape[0], 1, device=ids.device) < p)
            ids = ids.masked_fill(drop, 0)
        table = torch.cat([self.ids.weight, self.static(self.ids.weight)])
        e_id = embedding_bag_sum(ids, table, self.bag_atomic)
        use_ms = self.multiseat_intent_missing is not None and has_ms
        if (not use_ms) and self.coop_screen is None:
            x = self.in_proj(torch.cat([e_id, wide], 1)) + self.type_emb(dec_types)
        else:
            # INTENT owner links point at creature tokens (also with pool_children=False).
            # Other rows' links can be null/actions; entity type masks their selector.
            multi = batch["cond"][(batch["rel"][:, 0] // T).clamp(0, B - 1), 1] > 1 if use_ms else None
            x = self._project_entities(torch.cat([e_id, wide], 1), dec_types, multi) + self.type_emb(dec_types)
        if self.coop_screen is not None:
            x = x + self._coop_screen_features(types, batch["raw"])
        if self.forecast_in is not None:  # rows of other types are selected unchanged
            x = torch.where((types == int(Ent.FORECAST)).unsqueeze(-1), x + self.forecast_in(wide_fc), x)
        if self.calc_in is not None:  # TURN / FOE / ROUTE rows; rows of other types are selected unchanged
            is_calc = (types >= int(Ent.TURN)) & (types <= int(Ent.ROUTE))
            x = torch.where(is_calc.unsqueeze(-1), x + self.calc_in(wide_cc), x)
        if self.ahead_in is not None:  # the AHEAD rows; rows of other types are selected unchanged
            x = torch.where((types == int(Ent.AHEAD)).unsqueeze(-1), x + self.ahead_in(wide_ah), x)
        mech_global_delta: Tensor | None = None
        mech_post_delta: Tensor | None = None
        if self._mech_slots is not None:
            has_r = self.relic_mech is not None
            has_c = self.class_mech is not None
            has_t = self.tactical_mech is not None
            has_f = self.fool_mech is not None
            has_cd = self.class_deck_mech is not None
            has_ct2 = self.combat_tactical_v2 is not None
            has_pf1 = self.pile_forecast_v1 is not None
            has_pf2 = self.pile_forecast_v2 is not None
            has_mo1 = self.macro_obs_v1 is not None
            shared = (
                None
                if _pre is not None
                else build_mech_shared(
                    self._mech_slots,
                    self._mech_seat_cols,
                    self._mech_turn_cols if self._mech_slots.has_turn else None,
                    self._mech_orb_type_tbl if (has_c or has_t) else None,
                    types,
                    batch["raw"],
                    batch["rel"],
                    dest,
                    B,
                    T,
                    need_relic=has_r,
                    need_class=(has_c or has_f or has_cd or has_ct2 or has_pf1 or has_pf2 or has_mo1),
                    need_tactical=(has_t or has_mo1),
                )
            )
            ent_feats: list[Tensor] = []
            ent_weights: list[Tensor] = []
            g_feats: list[Tensor] = []
            g_pre_ws: list[Tensor] = []
            g_post_ws: list[Tensor] = []
            if self.relic_mech is not None:
                if _pre is not None:
                    ef, gf = _pre["relic"]
                    ew, gpw, gpow = self.relic_mech.mech_weights(x.dtype)
                else:
                    ef, ew, gf, gpw, gpow = self.relic_mech.extract_mech(
                        types, batch["raw"], batch["rel"], dest, B, T, x.dtype, shared=shared
                    )
                ent_feats.extend(ef)
                ent_weights.append(ew)
                g_feats.append(gf)
                g_pre_ws.append(gpw)
                g_post_ws.append(gpow)
            if self.class_mech is not None:
                if _pre is not None:
                    ef, gf = _pre["class"]
                    ew, gpw, gpow = self.class_mech.mech_weights(x.dtype)
                else:
                    ef, ew, gf, gpw, gpow = self.class_mech.extract_mech(
                        types, batch["raw"], batch["rel"], dest, B, T, x.dtype, shared=shared
                    )
                ent_feats.extend(ef)
                ent_weights.append(ew)
                g_feats.append(gf)
                g_pre_ws.append(gpw)
                g_post_ws.append(gpow)
            if self.tactical_mech is not None:
                if _pre is not None:
                    ef, gf = _pre["tactical"]
                    ew, gpw, gpow = self.tactical_mech.mech_weights(x.dtype)
                else:
                    ef, ew, gf, gpw, gpow = self.tactical_mech.extract_mech(
                        types, batch["raw"], batch["rel"], batch["edges"], dest, B, T, x.dtype,
                        shared=shared, skip_map_dp=(not has_map), skip_options=(not has_nc),
                    )
                ent_feats.extend(ef)
                ent_weights.append(ew)
                g_feats.append(gf)
                g_pre_ws.append(gpw)
                g_post_ws.append(gpow)
            if ent_feats:
                feat_all = torch.cat(ent_feats, dim=1)
                weight_all = ent_weights[0] if len(ent_weights) == 1 else torch.cat(ent_weights, dim=1)
                x = x + F.linear(feat_all, weight_all)
                g_all = g_feats[0] if len(g_feats) == 1 else torch.cat(g_feats, dim=1)
                g_pre_w = g_pre_ws[0] if len(g_pre_ws) == 1 else torch.cat(g_pre_ws, dim=1)
                g_post_w = g_post_ws[0] if len(g_post_ws) == 1 else torch.cat(g_post_ws, dim=1)
                mech_global_delta = F.linear(g_all, g_pre_w)
                mech_post_delta = F.linear(g_all, g_post_w)
            if self.fool_mech is not None:
                if _pre is not None:
                    fm_ent, fm_pre, fm_post = self.fool_mech.project_features(*_pre["fool"], x.dtype)
                else:
                    fm_ent, fm_pre, fm_post = self.fool_mech(
                        types, batch["raw"], batch["rel"], dest, B, T, x.dtype, shared=shared
                    )
                x = x + fm_ent
                mech_global_delta = fm_pre if mech_global_delta is None else mech_global_delta + fm_pre
                mech_post_delta = fm_post if mech_post_delta is None else mech_post_delta + fm_post
            if self.class_deck_mech is not None:
                if _pre is not None:
                    cdm_ent, cdm_pre, cdm_post = self.class_deck_mech.project_features(*_pre["cdm"], x.dtype)
                else:
                    cdm_ent, cdm_pre, cdm_post = self.class_deck_mech(
                        types, batch["raw"], batch["rel"], dest, B, T, x.dtype, shared=shared
                    )
                x = x + cdm_ent
                mech_global_delta = cdm_pre if mech_global_delta is None else mech_global_delta + cdm_pre
                mech_post_delta = cdm_post if mech_post_delta is None else mech_post_delta + cdm_post
            if self.combat_tactical_v2 is not None:
                if _pre is not None:
                    ct2_ent, ct2_pre, ct2_post = self.combat_tactical_v2.project_features(*_pre["ct2"], x.dtype)
                else:
                    ct2_ent, ct2_pre, ct2_post = self.combat_tactical_v2(
                        types, batch["raw"], batch["rel"], dest, B, T, x.dtype, shared=shared
                    )
                x = x + ct2_ent
                mech_global_delta = ct2_pre if mech_global_delta is None else mech_global_delta + ct2_pre
                mech_post_delta = ct2_post if mech_post_delta is None else mech_post_delta + ct2_post
            if self.pile_forecast_v1 is not None:
                if _pre is not None:
                    pf1_ent, pf1_pre, pf1_post = self.pile_forecast_v1.project_features(*_pre["pf1"], x.dtype)
                else:
                    pf1_ent, pf1_pre, pf1_post = self.pile_forecast_v1(
                        types, batch["raw"], batch["rel"], dest, B, T, x.dtype, shared=shared
                    )
                x = x + pf1_ent
                mech_global_delta = pf1_pre if mech_global_delta is None else mech_global_delta + pf1_pre
                mech_post_delta = pf1_post if mech_post_delta is None else mech_post_delta + pf1_post
            if self.pile_forecast_v2 is not None:
                if _pre is not None:
                    pf2_ent, pf2_pre, pf2_post = self.pile_forecast_v2.project_features(*_pre["pf2"], x.dtype)
                else:
                    pf2_ent, pf2_pre, pf2_post = self.pile_forecast_v2(
                        types, batch["raw"], batch["rel"], dest, B, T, x.dtype, shared=shared
                    )
                x = x + pf2_ent
                mech_global_delta = pf2_pre if mech_global_delta is None else mech_global_delta + pf2_pre
                mech_post_delta = pf2_post if mech_post_delta is None else mech_post_delta + pf2_post
            if self.macro_obs_v1 is not None:
                if _pre is not None:
                    _mo1_pre = _pre["mo1"]
                    if combat_fast:
                        if len(_mo1_pre) == 7:
                            mo1_ent, mo1_pre, mo1_post = self.macro_obs_v1.project_features(
                                _mo1_pre[0], None, None, _mo1_pre[3], x.dtype,
                                None, None, _mo1_pre[6],
                            )
                        else:
                            mo1_ent, mo1_pre, mo1_post = self.macro_obs_v1.project_features(
                                _mo1_pre[0], None, None, _mo1_pre[3], x.dtype,
                            )
                    elif len(_mo1_pre) == 7:
                        mo1_ent, mo1_pre, mo1_post = self.macro_obs_v1.project_features(
                            _mo1_pre[0], _mo1_pre[1], _mo1_pre[2], _mo1_pre[3], x.dtype,
                            _mo1_pre[4], _mo1_pre[5], _mo1_pre[6],
                        )
                    else:
                        mo1_ent, mo1_pre, mo1_post = self.macro_obs_v1.project_features(
                            _mo1_pre[0], _mo1_pre[1], _mo1_pre[2], _mo1_pre[3], x.dtype
                        )
                else:
                    mo1_ent, mo1_pre, mo1_post = self.macro_obs_v1(
                        types, batch["raw"], batch["rel"], batch["edges"], dest, B, T, x.dtype,
                        shared=shared, combat_only=combat_fast,
                    )
                x = x + mo1_ent
                mech_global_delta = mo1_pre if mech_global_delta is None else mech_global_delta + mo1_pre
                mech_post_delta = mo1_post if mech_post_delta is None else mech_post_delta + mo1_post
        cm_act_delta: Tensor | None = None
        if self.crystal_mech is not None and has_crys:
            if _pre is not None:
                cm_cell, cm_act_delta, cm_post = self.crystal_mech.project_features(*_pre["cm1"], x.dtype)
            else:
                cm_cell, cm_act_delta, cm_post = self.crystal_mech(
                    types, batch["raw"], batch["rel"], dest, B, T, A, a0, N, x.dtype
                )
            x = x + cm_cell
            mech_post_delta = cm_post if mech_post_delta is None else mech_post_delta + cm_post
        if self.crystal_mech_v2 is not None and has_crys:
            if _pre is not None:
                cm2_cell, cm2_act, cm2_post = self.crystal_mech_v2.project_features(*_pre["cm2"], x.dtype)
            else:
                cm2_cell, cm2_act, cm2_post = self.crystal_mech_v2(
                    types, batch["raw"], batch["rel"], dest, B, T, A, a0, N, x.dtype
                )
            x = x + cm2_cell
            cm_act_delta = cm2_act if cm_act_delta is None else cm_act_delta + cm2_act
            mech_post_delta = cm2_post if mech_post_delta is None else mech_post_delta + cm2_post
        H = x.new_zeros(N + 2, d).index_copy(0, dest, x)[: N + 1]
        R = torch.full((N + 2, 3), N, dtype=torch.long, device=x.device).index_copy(0, dest, batch["rel"])[: N + 1]

        # 2. relations: token owner links, token / kid / edge related-entity links (one gather)
        edges = batch["edges"]
        Ne = edges.shape[0]
        idx = torch.cat([R[:BT, 0], R[:BT, 1], R[k0:v0, 1], edges[:, 1]])
        g_own, g_rel = _take(H, idx, idx < N).split([BT, BT + Nk + Ne])
        l_tok, l_kid, l_edge = self.link_rel(g_rel).split([BT, Nk, Ne])
        tok = H[:BT] + self.link_own(g_own) + l_tok
        kid = H[k0:v0] + l_kid
        edge = self.type_emb(edges[:, 2] + int(Ent.EDGE_OUT)) + l_edge

        # 3. pooling: vars -> tokens / kids / actions, then kids + edges -> tokens
        # Spread-sink avoids atomic contention on padding/unused rows (sink row N) on CUDA.
        dev_p = tok.device
        p_sink = 256 if dev_p.type == "cuda" else 1
        var_idx = R[v0:a0, 0]
        var_sink = N + (torch.arange(Nv, device=dev_p) & (p_sink - 1))
        var_dst = torch.where(var_idx < N, var_idx, var_sink)
        var_delta = tok.new_zeros(N + p_sink, d).index_add(0, var_dst, self.phi_var(H[v0:a0]).to(tok.dtype))
        P_v0 = torch.cat([tok, kid], dim=0) + var_delta[:v0]
        P_act = H[a0:N] + var_delta[a0:N]
        so = self.structured_obs
        pv2 = self.public_inputs_v2
        c5 = self.calc5_inputs
        c6 = self.calc6_inputs
        c6r6 = self.calc6r6_inputs_v1
        has_ext = so is not None or pv2 is not None or c5 is not None or c6 is not None or c6r6 is not None
        tok_types: Tensor | None = None
        tok_raw: Tensor | None = None
        kid_type_only: Tensor | None = None
        kid_raw: Tensor | None = None
        if has_ext:
            if _pre is not None and "ext_tok_kid" in _pre:
                tok_types, tok_raw, kid_type_only, kid_raw = _pre["ext_tok_kid"]
            else:
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = batch["raw"].new_zeros(N + 2, batch["raw"].shape[1]).index_copy(0, dest, batch["raw"])
                tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
                tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
            if so is not None:
                P_v0 = so.apply_struct_refs_v0(P_v0, kid_type_only, kid_raw, R[k0:v0, 0], R[:, 0], table, T, BT, v0, N)
            if pv2 is not None:
                P_v0 = pv2.apply_pre_kid_v0(P_v0, kid_type_only, kid_raw, R[k0:v0, 0], R[:, 0], table, T, BT, v0, N)
        pooled = self.phi_kid(torch.cat([P_v0[k0:v0], edge.to(P_v0.dtype)]))
        if self.forecast_gate is not None or self.calc_gate is not None or has_ext:
            # kid types of the padded layout come from the unpadded types and their destination rows; edges: 0
            if kid_type_only is None:
                kid_type_only = types.new_zeros(N + 2).index_copy(0, dest, types)[k0:v0]
            kid_type = torch.cat([kid_type_only, types.new_zeros(Ne)])
        if self.forecast_gate is not None:
            # gate the FORECAST kids' pooled contribution (exactly +-0 while the gate is 0)
            is_fc = kid_type == int(Ent.FORECAST)
            pooled = torch.where(is_fc.unsqueeze(-1), self.forecast_gate.to(pooled.dtype) * pooled, pooled)
        if self.calc_gate is not None:
            # gate k of the TURN / FOE / ROUTE kids (exactly +-0 while the gates are 0: notes/calc/contract.md 3.3)
            for k, e in enumerate(CALC_ENTS):
                pooled = torch.where((kid_type == int(e)).unsqueeze(-1), self.calc_gate[k].to(pooled.dtype) * pooled,
                                     pooled)
        if self.ahead_gate is not None:
            # the AHEAD kid's pooled contribution to its GLOBAL token (exactly +-0 while the gate is 0: contract 2.4)
            pooled = torch.where((kid_type == int(Ent.AHEAD)).unsqueeze(-1), self.ahead_gate.to(pooled.dtype) * pooled,
                                 pooled)
        ke_idx = torch.cat([R[k0:v0, 0], edges[:, 0]])
        ke_sink = BT + (torch.arange(Nk + Ne, device=dev_p) & (p_sink - 1))
        if has_ext:
            # Ent.STRUCT_REF / PUB_* / CALC5 kids are encoded solely by their zero-init modules (never double-pooled).
            is_std_ke = kid_type < int(Ent.STRUCT_REF)
            pooled = torch.where(is_std_ke.unsqueeze(-1), pooled, pooled.new_zeros(()))
            ke_dst = torch.where((ke_idx < BT) & is_std_ke, ke_idx, ke_sink)
        else:
            ke_dst = torch.where(ke_idx < BT, ke_idx, ke_sink)
        P_tok = P_v0[:BT] + P_v0.new_zeros(BT + p_sink, d).index_add(0, ke_dst, pooled.to(P_v0.dtype))[:BT]
        if so is not None:
            assert kid_type_only is not None and kid_raw is not None
            P_tok = so.apply_forecast_grouping_tok(P_tok, kid_type_only, kid_raw, R[k0:v0, 0], table, BT, N)
            P_tok = so.apply_aoe_var_binding_tok(P_tok, H[v0:a0], R[v0:a0, 0], R[v0:a0, 1], BT, N)
        if pv2 is not None:
            assert kid_type_only is not None and kid_raw is not None
            P_tok = pv2.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0], table, T, BT, B, N,
                tok_types=tok_types, tok_raw=tok_raw,
            )
        if c5 is not None:
            assert kid_type_only is not None and kid_raw is not None
            P_tok = c5.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0], R[k0:v0, 1],
                table, T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw,
                pre_kid_feats=None if _pre is None else _pre.get("c5"),
            )
        if c6 is not None:
            assert kid_type_only is not None and kid_raw is not None
            P_tok = c6.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw,
                pre_kid_feats=None if _pre is None else _pre.get("c6"),
            )
        c6r6_g_pre: Tensor | None = None
        c6r6_g_post: Tensor | None = None
        if c6r6 is not None:
            assert kid_type_only is not None and kid_raw is not None
            P_tok, c6r6_g_pre, c6r6_g_post = c6r6.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw,
                pre_feats=None if _pre is None else _pre.get("c6r6"),
            )
        if self.orb_control_v1 is not None:
            P_tok = self.orb_control_v1.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw, tok_owner=R[:BT, 0],
                pre_feats=None if _pre is None else _pre.get("oc1"),
            )
        fc1_post_tok: Tensor | None = None
        if self.fool_control_v1 is not None:
            P_tok, fc1_post_tok = self.fool_control_v1.apply_post_kid_tok(
                P_tok, types, batch["raw"], batch["rel"], dest, B, T,
                pre_feats=None if _pre is None else _pre.get("fc1"),
            )
        if self.defect_detail_v1 is not None:
            P_tok = self.defect_detail_v1.apply_post_kid_tok(
                P_tok, types, batch["raw"], batch["rel"], dest, T, BT, B,
                pre_feats=None if _pre is None else _pre.get("dd1"),
            )
        if self.ironclad_control_v1 is not None:
            P_tok = self.ironclad_control_v1.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw, tok_owner=R[:BT, 0],
                var_owner=R[v0:a0, 0],
                pre_feats=None if _pre is None else _pre.get("ic1"),
            )
        if self.ironclad_control_v2 is not None:
            P_tok = self.ironclad_control_v2.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw, tok_owner=R[:BT, 0],
                var_owner=R[v0:a0, 0],
                pre_feats=None if _pre is None else _pre.get("ic2"),
            )
        if self.silent_control_v1 is not None:
            P_tok = self.silent_control_v1.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw, tok_owner=R[:BT, 0],
                pre_feats=None if _pre is None else _pre.get("sc1"),
            )
        if self.coop_control_v1 is not None:
            P_tok = self.coop_control_v1.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw, tok_owner=R[:BT, 0],
                pre_feats=None if _pre is None else _pre.get("cc1"),
            )
        if self.coop_control_v2 is not None:
            P_tok = self.coop_control_v2.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw, tok_owner=R[:BT, 0],
                all_rel0=batch["rel"][:, 0],
                pre_feats=None if _pre is None else _pre.get("cc2"),
            )
        if self.silent_control_v2 is not None:
            P_tok = self.silent_control_v2.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw, tok_owner=R[:BT, 0],
                all_rel0=batch["rel"][:, 0],
                pre_feats=None if _pre is None else _pre.get("sc2"),
            )
        if self.regent_control_v1 is not None:
            P_tok = self.regent_control_v1.apply_post_kid_tok(
                P_tok, types, batch["raw"], batch["rel"], dest, B, T,
                pre_feats=None if _pre is None else _pre.get("rc1"),
            )
        if self.regent_control_v2 is not None:
            P_tok = self.regent_control_v2.apply_post_kid_tok(
                P_tok, types, batch["raw"], batch["rel"], dest, B, T,
                pre_feats=None if _pre is None else _pre.get("rc2"),
            )
        if self.necro_control_v1 is not None:
            P_tok = self.necro_control_v1.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                None, None, R[v0:a0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw, tok_owner=R[:BT, 0],
                pre_feats=None if _pre is None else _pre.get("nc1"),
            )
        if self.necro_control_v2 is not None:
            P_tok = self.necro_control_v2.apply_post_kid_tok(
                P_tok, types, batch["raw"], dest, kid_type_only, kid_raw, R[k0:v0, 0],
                None, None, R[v0:a0, 0],
                T, BT, B, N, tok_types=tok_types, tok_raw=tok_raw, tok_owner=R[:BT, 0],
                pre_feats=None if _pre is None else _pre.get("nc2"),
            )
        dts1_post_tok: Tensor | None = None
        dts1_card_logit_tok: Tensor | None = None
        if self.draw_top_select_v1 is not None:
            P_tok, dts1_post_tok, dts1_card_logit_tok = self.draw_top_select_v1.apply_post_kid_tok(
                P_tok, types, batch["raw"], batch["rel"], dest, B, T,
                pre_feats=None if _pre is None else _pre.get("dts1"),
            )
        es1_glob_idx: Tensor | None = None
        es1_glob_delta: Tensor | None = None
        es1_card_logit_tok: Tensor | None = None
        if self.enchant_select_v1 is not None and (not combat_fast):
            P_tok, es1_glob_idx, es1_glob_delta, es1_card_logit_tok = self.enchant_select_v1.apply_post_kid_tok_sparse(
                P_tok, types, batch["raw"], batch["rel"], dest, B, T,
                pre_feats=None if _pre is None else _pre.get("es1"),
            )

        dp1_tok_logit: Tensor | None = None
        if self.dominated_and_power_first_v1 is not None:
            if combat_fast:
                P_tok, dp1_tok_logit = self.dominated_and_power_first_v1.apply_post_kid_tok_combat(
                    P_tok, types, batch["raw"], batch["rel"], dest, B, T,
                    pre_feats=None if _pre is None else _pre.get("dp1_c"),
                )
            else:
                P_tok, dp1_tok_logit = self.dominated_and_power_first_v1.apply_post_kid_tok(
                    P_tok, types, batch["raw"], batch["rel"], dest, B, T,
                    pre_feats=None if _pre is None else _pre.get("dp1"),
                )

        # 4. transformer over tokens
        cond = batch["cond"]
        chars = cond[:, 2:].clamp(0, self.cond_char.num_embeddings - 1)
        plan_idx: Tensor | None = None
        plan_is_free: Tensor | None = None
        if self.plan_cond_emb is not None:
            cond0 = cond[:, 0].long()
            asc_idx = (cond0 & PLAN_ASC_MASK).clamp(0, 15)
            plan_idx = ((cond0 >> PLAN_ID_SHIFT) & 0xFF).clamp(0, self.config.plan_slots)
            plan_is_free = (plan_idx == 0).unsqueeze(-1)
            c = (self.cond_asc(asc_idx) + self.cond_seats(cond[:, 1].clamp(0, 4))
                 + self.character_condition(chars))
            c = self.cond_mlp(c)
            p_cond = self.plan_cond_emb(plan_idx)
            p_cond = torch.where(plan_is_free, p_cond.detach(), p_cond)
            c = c + p_cond.to(c.dtype)
        else:
            c = (self.cond_asc(cond[:, 0].clamp(0, 15)) + self.cond_seats(cond[:, 1].clamp(0, 4))
                 + self.character_condition(chars))
            c = self.cond_mlp(c)
        if self.ban_cond_proj is not None and "ban_card_ids" in batch:
            ban_ids = batch["ban_card_ids"].long().clamp(0, self._ban_card_rows - 1)
            ban_mask = ban_ids > 0
            ban_cnt = ban_mask.sum(dim=1, keepdim=True)
            has_ban = ban_cnt > 0
            ban_active = has_ban.to(c.dtype)
            ban_frac = ban_cnt.to(c.dtype) * (1.0 / float(MAX_RANDOM_BAN_CARDS))
            l_idx = torch.where(ban_mask, ban_ids + self._ban_card_off, 0)
            ban_emb = F.embedding_bag(l_idx, table, mode="sum", padding_idx=0)
            if self._ban_card_static_off > 0:
                s_idx = torch.where(ban_mask, ban_ids * self._ban_card_levels + self._ban_card_static_off, 0)
                ban_emb = ban_emb + F.embedding_bag(s_idx, table, mode="sum", padding_idx=0)
            ban_mean = ban_emb / ban_cnt.clamp_min(1).to(ban_emb.dtype)
            ban_mean = F.layer_norm(ban_mean, (ban_mean.shape[-1],))
            ban_feat = torch.cat([ban_mean.to(c.dtype), ban_active, ban_frac], dim=1)
            ban_delta = self.ban_cond_proj(ban_feat).to(c.dtype)
            c = torch.where(has_ban, c + ban_delta, c)
        h = self.in_norm(P_tok).view(B, T, d)
        pre_global_delta: Tensor | None = None
        if self.history_proj is not None:
            # A separate residual preserves every original matrix shape and operation at migration.
            # Historical entities use the same public feature decoder/embeddings as current entities.
            history = batch["history"]
            ht = history[:, :HISTORY_ROWS].reshape(-1).long()
            hr = history[:, HISTORY_ROWS:-HISTORY_STATS].reshape(B * HISTORY_ROWS, -1)
            hi, hw = self.decoder(ht, hr)
            hw = hw[:, : self._fc_lo]  # history rows are never FORECAST / calc kids
            he = embedding_bag_sum(hi, table, self.bag_atomic)
            if (not use_ms) and self.coop_screen is None:
                hx = self.in_proj(torch.cat([he, hw], 1)) + self.type_emb(ht)
            else:
                hm = (cond[:, 1] > 1).repeat_interleave(HISTORY_ROWS) if use_ms else None
                hx = self._project_entities(torch.cat([he, hw], 1), ht, hm) + self.type_emb(ht)
            if self.coop_screen is not None:
                hx = hx + self._coop_screen_features(ht, hr)
            hx = (hx * (ht > 0).unsqueeze(1)).reshape(B, HISTORY_ROWS, d)
            if self.mend_target_gate is not None:
                # PublicHistory descriptor3 is the previous action's target.
                # Newly recorded MEND targets must share the live-action gate;
                # otherwise an already-trained history projection sees new input.
                mend_history = ht.reshape(B, HISTORY_ROWS)[:, 3] == int(Ent.SEAT)
                scale = torch.where(mend_history, self.mend_target_gate, 1)
                hx = torch.cat([hx[:, :3], hx[:, 3:4] * scale[:, None, None], hx[:, 4:]], dim=1)
            hx = hx.reshape(B, -1)
            stats = history[:, -HISTORY_STATS:].long()
            kind = stats[:, 0].clamp(0, 15)
            sub = kind * 16 + stats[:, 1].clamp(0, 15)
            kinds = torch.cat([self.ids(kind + self._history_kind),
                               self.ids(sub + self._history_kind_sub)], 1) * (kind > 0).unsqueeze(1)
            nums = stats.float()
            nums = nums.sign() * nums.abs().log1p()
            pre_global_delta = self.history_proj(torch.cat([hx, kinds, nums.to(hx.dtype)], 1)).to(h.dtype)
        if mech_global_delta is not None:
            mg = mech_global_delta.to(h.dtype)
            pre_global_delta = mg if pre_global_delta is None else pre_global_delta + mg
        if c6r6_g_pre is not None:
            cg = c6r6_g_pre.to(h.dtype)
            pre_global_delta = cg if pre_global_delta is None else pre_global_delta + cg
        if c6r6_g_post is not None:
            cp = c6r6_g_post.to(h.dtype)
            mech_post_delta = cp if mech_post_delta is None else mech_post_delta.to(h.dtype) + cp
        if plan_idx is not None:
            assert self.plan_global_emb is not None and plan_is_free is not None
            pg = self.plan_global_emb(plan_idx)
            pg = torch.where(plan_is_free, pg.detach(), pg).to(h.dtype)
            pre_global_delta = pg if pre_global_delta is None else pre_global_delta + pg
        glob_tok_idx: Tensor | None = None
        if pre_global_delta is not None or mech_post_delta is not None or plan_idx is not None:
            glob_tok_idx = torch.arange(B, device=h.device) * T
        if pre_global_delta is not None:
            assert glob_tok_idx is not None
            h = h.reshape(BT, d).index_add(0, glob_tok_idx, pre_global_delta).view(B, T, d)
        attn_mask = tok_mask[:, None, None, :]
        char_id = (
            self._char_to_expert[cond[:, 2].clamp(0, self._char_to_expert.shape[0] - 1)]
            if self.config.char_experts > 0
            else None
        )
        for blk in self.blocks:
            h = blk(h, attn_mask, c, char_id) if char_id is not None else blk(h, attn_mask, c)
        h = self.out_norm(h)
        if plan_idx is not None:
            assert self.plan_post_emb is not None and glob_tok_idx is not None and plan_is_free is not None
            pp = self.plan_post_emb(plan_idx)
            pp = torch.where(plan_is_free, pp.detach(), pp).to(h.dtype)
            post_delta = pp if mech_post_delta is None else mech_post_delta.to(h.dtype) + pp
            h = h.reshape(BT, d).index_add(0, glob_tok_idx, post_delta).view(B, T, d)
        elif mech_post_delta is not None:
            assert glob_tok_idx is not None
            h = h.reshape(BT, d).index_add(0, glob_tok_idx, mech_post_delta.to(h.dtype)).view(B, T, d)
        if fc1_post_tok is not None:
            h = (h.reshape(BT, d) + fc1_post_tok.to(h.dtype)).view(B, T, d)
        if dts1_post_tok is not None:
            h = (h.reshape(BT, d) + dts1_post_tok.to(h.dtype)).view(B, T, d)
        if es1_glob_idx is not None and es1_glob_delta is not None:
            h = h.reshape(BT, d).index_add(0, es1_glob_idx, es1_glob_delta.to(h.dtype)).view(B, T, d)

        # 5. policy over action rows
        ra = R[a0:N].reshape(-1)
        refs = _take(h.reshape(BT, d), ra, ra < BT).view(B * A, 3 * d)  # token rows; "none" is N
        if self.mend_target_gate is not None:
            # SEATS are tokens [2, 2+n_seats); all ordinary action targets are
            # CREATURES. The only target-SEATS relation is the MEND target.
            target = R[a0:N, 1]
            local = target % T
            is_mend = (target < BT) & (local >= 2) & (local < 2 + cond[:, 1].repeat_interleave(A))
            source_ref, target_ref, seat_ref = refs.chunk(3, dim=1)
            scale = torch.where(is_mend, self.mend_target_gate, 1).unsqueeze(1)
            refs = torch.cat([source_ref, target_ref * scale, seat_ref], dim=1)
        a = P_act.to(h.dtype) + self.act_refs(refs) + self.act_ctx(h[:, 0]).repeat_interleave(A, 0)
        if cm_act_delta is not None:
            a = a + cm_act_delta.to(a.dtype)
        card_logit_tok: Tensor | None = dts1_card_logit_tok
        if es1_card_logit_tok is not None:
            card_logit_tok = es1_card_logit_tok if card_logit_tok is None else (card_logit_tok + es1_card_logit_tok)
        dts1_act_logit: Tensor | None = None
        if card_logit_tok is not None:
            src_tok = R[a0:N, 0]
            dts1_act_logit = torch.where(
                src_tok < BT,
                card_logit_tok[src_tok.clamp(0, BT - 1)],
                card_logit_tok.new_zeros(()),
            ).view(B, A)
        if dp1_tok_logit is not None:
            src_tok_dp1 = R[a0:N, 0]
            dp1_act_logit = torch.where(
                src_tok_dp1 < BT,
                dp1_tok_logit[src_tok_dp1.clamp(0, BT - 1)],
                dp1_tok_logit.new_zeros(()),
            ).view(B, A)
            dts1_act_logit = dp1_act_logit if dts1_act_logit is None else (dts1_act_logit + dp1_act_logit)
        if self.cycle_ban:
            # All collators and graph inputs already carry the stored history.
            # One mask keeps behavior/learner mixtures and entropy on the same legal set.
            # A negative first slot -(row + 1) is the removal rule's "only this row" (spire.cycle).
            bans = batch["history"][:, -CYCLE_BAN_SLOTS:]
            action_ids = torch.arange(1, A + 1, device=act_mask.device)
            only = bans[:, :1]
            if self.rules_mode != "mask":
                return self._rules_policy(
                    a, act_mask, action_ids, bans, h[:, 0], B, A, act_logit_delta=dts1_act_logit
                ), h, c
            act_mask = (act_mask & ~(action_ids[None, :, None] == bans[:, None, :]).any(2)
                        & ((only >= 0) | (action_ids[None, :] == -only)))
        score = self.act_score(a).view(B, A).float()
        if dts1_act_logit is not None:
            score = score + dts1_act_logit
        score = self.act_score_out(score)
        logits = score.masked_fill(~act_mask, float("-inf"))

        # 6. heads on the global token
        g = h[:, 0]
        aux = self.aux_head(g).float()
        return {"logits": logits, **self._value_outputs(g),
                "pwin_logit": aux[:, 0], "floors_pred": aux[:, 1], "hp_pred": aux[:, 2]}, h, c

    def _value_outputs(self, g: Tensor) -> dict[str, Tensor]:
        if self.val_dist is None:
            assert self.value_head is not None
            return {"value": self.value_head(g).squeeze(-1).float()}
        v_logits = self.val_dist(g).float()
        v = (F.softmax(v_logits, dim=-1) * self.val_centers).sum(-1)
        return {"value": v, "value_logits": v_logits}

    def _rules_policy(self, a: Tensor, act_mask: Tensor, action_ids: Tensor, bans: Tensor, g: Tensor, B: int,
                      A: int, *, act_logit_delta: Tensor | None = None) -> dict[str, Tensor]:
        """Steps 5 and 6 in "teach" / "free" (spire.rules): ``keep`` = host-legal minus the commit / cycle masked rows
        (the positive slots); acting logits: "teach" = the "mask" mode's (``keep`` and the removal rule's one row),
        "free" = ``keep``; plus the removal teach term over ``keep``."""
        assert self.rules_mode in ("teach", "free"), self.rules_mode
        keep = act_mask & ~(action_ids[None, :, None] == bans[:, None, :]).any(2)
        only = bans[:, :1]
        rule = (only < 0) & (action_ids[None, :] == -only)
        legal = keep if self.rules_mode == "free" else keep & ((only >= 0) | rule)
        score = self.act_score(a).view(B, A).float()
        if act_logit_delta is not None:
            score = score + act_logit_delta
        score = self.act_score_out(score)
        aux = self.aux_head(g).float()
        return {"logits": score.masked_fill(~legal, float("-inf")), **self._value_outputs(g),
                "pwin_logit": aux[:, 0], "floors_pred": aux[:, 1], "hp_pred": aux[:, 2],
                **removal_terms(score, keep, rule)}


# =========================================================================== CUDA-graph inference


def _pow2(n: int, lo: int) -> int:
    return max(lo, 1 << max(0, n - 1).bit_length())


def _round_dim_graph(n: int, lo: int) -> int:
    """Padded size for large CUDA-graph dimensions (kids / vars / edges / rows): power of two up to 1024,
    then multiples of 1/8 of the power of two above (<= 12.5% padding instead of <= 100%, matching
    :func:`spire.trainstep.round_dim`). Prevents small row increases (e.g. ``PublicInputsV2`` kids) from
    doubling an entire bucket permanently under ``TorchPolicy._grow_shape``."""
    n = max(n, lo)
    p = 1 << max(0, n - 1).bit_length()
    if p <= 1024:
        return p
    q = p // 8
    return -(-n // q) * q


@dataclass
class _Graph:
    graph: torch.cuda.CUDAGraph
    inputs: dict[str, Tensor]
    outputs: dict[str, Tensor]
    packed: Tensor | None = None  # device byte buffer behind ``inputs`` (packed graphs)


BATCH_FIELDS: tuple[tuple[str, torch.dtype], ...] = (
    ("types", torch.int64), ("raw", torch.int16), ("rel", torch.int64), ("dest", torch.int64),
    ("edges", torch.int64), ("tok_mask", torch.bool), ("act_mask", torch.bool), ("kid_mask", torch.bool),
    ("var_mask", torch.bool), ("cond", torch.int64), ("history", torch.int16))
"""Keys and dtypes of a collated :data:`~spire.tokenize.Batch` (see :meth:`Tokenizer.collate`)."""
_PACK_ALIGN = 64


def batch_field_shapes(shape: BatchShape, width: int, draw_k: int = 0, *,
                       random_ban_input: bool = False) -> dict[str, tuple[int, ...]]:
    """Tensor shapes of a batch collated with ``shape=shape`` (``draw_k`` > 0: plus the critic's ``crit``;
    ``random_ban_input``: plus ``ban_card_ids``)."""
    B, T, A, M = shape.batch, shape.tokens, shape.actions, shape.rows
    out = {"types": (M,), "raw": (M, width), "rel": (M, 3), "dest": (M,), "edges": (shape.edges, 3),
           "tok_mask": (B, T), "act_mask": (B, A), "kid_mask": (shape.kids,), "var_mask": (shape.vars,),
           "cond": (B, 6), "history": (B, history_width(width))}
    if draw_k:
        out["crit"] = (B, crit_width(draw_k))
    if random_ban_input:
        out["ban_card_ids"] = (B, MAX_RANDOM_BAN_CARDS)
    return out


def packed_layout(shape: BatchShape, width: int,
                  draw_k: int = 0, *,
                  random_ban_input: bool = False) -> tuple[dict[str, tuple[int, tuple[int, ...], torch.dtype]], int]:
    """Byte layout of all batch tensors of ``shape`` in one buffer: ``{key: (offset, shape, dtype)}``, size. With
    ``draw_k`` > 0 the critic's side input ``crit`` (B, 2 + K) int16 follows the batch fields (notes/critic/contract.md
    3: CRIT is one more packed input of the actor's graph). With ``random_ban_input`` True, ``ban_card_ids``
    (B, MAX_RANDOM_BAN_CARDS) int16 follows."""
    shapes = batch_field_shapes(shape, width, draw_k, random_ban_input=random_ban_input)
    out: dict[str, tuple[int, tuple[int, ...], torch.dtype]] = {}
    off = 0
    fields = (BATCH_FIELDS
              + ((("crit", torch.int16),) if draw_k else ())
              + ((("ban_card_ids", torch.int16),) if random_ban_input else ()))
    for k, dt in fields:
        n = math.prod(shapes[k]) * torch.empty((), dtype=dt).element_size()
        out[k] = (off, shapes[k], dt)
        off += -(-n // _PACK_ALIGN) * _PACK_ALIGN
    return out, max(off, _PACK_ALIGN)


def packed_views(buf: Tensor, layout: dict[str, tuple[int, tuple[int, ...], torch.dtype]]) -> Batch:
    """Typed views of a uint8 buffer laid out by :func:`packed_layout`."""
    out: Batch = {}
    for k, (off, shp, dt) in layout.items():
        n = math.prod(shp) * torch.empty((), dtype=dt).element_size()
        out[k] = buf[off : off + n].view(dt).view(shp)
    return out


class GraphRunner:
    """CUDA-graph inference for :class:`SpireNet`: one captured graph per padded :class:`BatchShape`.

    Eager PyTorch on Windows is launch-bound for this model (about 5 ms of CPU per forward at
    any batch size up to 256); replaying a captured graph removes the per-op CPU cost. Shapes are
    rounded up (batch and actions to powers of two >= 8, kid / var / edge / entity rows to powers of
    two) so a few dozen graphs cover a run; the least recently used graph is dropped beyond
    ``max_graphs``. Weights may be updated in place between calls (``import_weights`` /
    ``load_state_dict``); replacing parameter tensors (``.to()``, new modules) requires :meth:`clear`.
    Returned tensors are fresh device tensors (first ``len(samples)`` rows).
    """

    def __init__(self, net: SpireNet, tokenizer: Tokenizer, *, max_graphs: int = 32,
                 dtype: torch.dtype = torch.bfloat16, critic: bool = False,
                 critic_forward: Callable[[Batch, Tensor], dict[str, Tensor]] | None = None,
                 include_pwin: bool = False) -> None:
        """``critic=True`` (a critic run's training actor): the graphs run ``forward_critic`` on the batch's ``crit``
        and the packed readback row is ``logits | value | vc[3]``; else ``forward`` (the tower is not in the graph).
        ``include_pwin=True`` appends ``pwin_logit`` as one extra float32 column after ``value`` (or ``vc``) so
        search/ExIt workers read ``pwin_logit`` from the same CUDA-graphed forward with zero extra passes.
        ``critic_forward`` (critic only): the callable the graphs run instead of ``net.forward_critic`` - its
        ``torch.compile`` (tree p7)."""
        self.net, self.tok, self.dtype, self.max_graphs = net, tokenizer, dtype, max_graphs
        assert not critic or net.critic is not None, "GraphRunner(critic=True) needs a network with model.critic"
        assert critic_forward is None or critic, "critic_forward is the entry of a critic graph"
        self.critic = critic
        self.include_pwin = include_pwin
        self._critic_forward = (critic_forward if critic_forward is not None else net.forward_critic) if critic else None
        self.draw_k = net.critic.cfg.draw_k if critic and net.critic is not None else 0
        orig_net = getattr(net, "_orig_mod", net)
        self.random_ban_input = bool(getattr(getattr(orig_net, "config", None), "random_ban_input", False))
        self._has_crystal_mod = bool(
            getattr(orig_net, "crystal_mech", None) is not None
            or getattr(orig_net, "crystal_mech_v2", None) is not None
        )
        fwd_target = self._critic_forward if critic else net
        try:
            self._fwd_takes_flags = isinstance(fwd_target, (SpireNet, CompiledSpireNet)) or (
                "flags" in inspect.signature(fwd_target).parameters  # type: ignore[arg-type]
            )
        except Exception:
            self._fwd_takes_flags = isinstance(fwd_target, (SpireNet, CompiledSpireNet))
        # A compiled forward has one trunk per flag set: keep only the full baseline and its crystal variant.
        self._full_flags_only = isinstance(fwd_target, CompiledSpireNet)
        self._eager_buf: Tensor | None = None
        self.device = next(net.parameters()).device
        if self.device.type != "cuda":
            raise ValueError("GraphRunner needs a CUDA model")
        self.pool = torch.cuda.graph_pool_handle()
        # Keep one tiny graph in the pool for the runner's lifetime: if every graph of a private pool is
        # destroyed (e.g. the only graph replaced by a grown shape), the pool's use count drops to zero
        # and the next capture into it trips an internal allocator assert (torch 2.11).
        self._pin = torch.zeros(1, device=self.device)
        self._pin_graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            self._pin.add_(0)
        torch.cuda.current_stream(self.device).wait_stream(side)
        with CAPTURE_LOCK, torch.cuda.graph(self._pin_graph, pool=self.pool, capture_error_mode="thread_local"):
            self._pin.add_(0)
        self.graphs: OrderedDict[Any, _Graph] = OrderedDict()
        self.captures = 0

    def shape_for(self, samples: Sequence[Sample]) -> BatchShape:
        return self.pad_shape(self.tok.shape_of(samples))

    def shape_for_encoded(self, enc: EncodedBatch, lo: int = 0, hi: int | None = None) -> BatchShape:
        """:meth:`shape_for` of frames ``lo:hi`` of an :class:`~spire.tokenize.EncodedBatch`."""
        return self.pad_shape(self.tok.shape_encoded(enc, lo, hi))

    @staticmethod
    def pad_shape(s: BatchShape) -> BatchShape:
        """The graph shape of a batch of natural shape ``s`` (batch/actions: powers of two >= 8;
        kids/vars/edges/rows: powers of two up to 1024, then 1/8-octave steps <= 12.5% padding)."""
        return BatchShape(_pow2(s.batch, 8), s.tokens, _pow2(s.actions, 8), _round_dim_graph(s.kids, 64),
                          _round_dim_graph(s.vars, 64), _round_dim_graph(s.edges, 64), _round_dim_graph(s.rows, 256))

    def clear(self) -> None:
        self.graphs.clear()

    def drop_shape(self, shape: BatchShape) -> None:
        """Evict all captured graphs (across all fast-path flag modes) for a superseded ``shape``."""
        for k in [k for k in self.graphs if k == shape or (isinstance(k, tuple) and k[0] == shape)]:
            self.graphs.pop(k, None)

    def _net(self, inputs: Batch, flags: BatchFastFlags = FULL_FAST_FLAGS) -> dict[str, Tensor]:
        if self.critic:
            assert self._critic_forward is not None
            b = {k: v for k, v in inputs.items() if k != "crit"}
            if self._fwd_takes_flags:
                return self._critic_forward(b, inputs["crit"], flags=flags)  # type: ignore[call-arg]
            return self._critic_forward(b, inputs["crit"])
        if self._fwd_takes_flags:
            return self.net(inputs, flags=flags)  # type: ignore[call-arg]
        return self.net(inputs)

    def _pack_lv(self, outputs: dict[str, Tensor]) -> Tensor:
        lv = [outputs["logits"].float(), outputs["value"].float()[:, None]]
        if self.critic:
            lv.append(outputs["vc"].float())
        if self.include_pwin:
            lv.append(outputs["pwin_logit"].float()[:, None])
        return torch.cat(lv, 1)

    def _graph_key(self, shape: BatchShape, flags: BatchFastFlags) -> tuple[BatchShape, BatchFastFlags]:
        if not self._fwd_takes_flags:
            return (shape, FULL_FAST_FLAGS)
        return (shape, flags)

    @torch.no_grad()
    def run_packed(
        self, host: Tensor, shape: BatchShape, n: int, *, flags: BatchFastFlags = FULL_FAST_FLAGS
    ) -> Tensor:
        """Replay the graph of ``(shape, flags)`` on a batch collated into the pinned uint8 buffer ``host``
        laid out by :func:`packed_layout`: the graph's inputs are views of one device buffer, so a
        replay costs one host->device copy instead of one per tensor. Returns the first ``n`` rows
        of the static ``(B, A + 1)`` output ``logits | value`` (``critic``: ``(B, A + 4)`` = ``logits | value | vc``;
        fp32; concatenated inside the graph; valid until the next replay of any graph)."""
        if self._full_flags_only:
            flags = BatchFastFlags(True, flags.has_crystal, True, True)
        # Rare CRYSTAL batches (~0.05% of frames) bypass CUDA-graph capture to avoid wasting VRAM / evicting hot graphs.
        if self._fwd_takes_flags and self._has_crystal_mod and flags.has_crystal:
            size = int(host.numel())
            if self._eager_buf is None or int(self._eager_buf.numel()) < size:
                self._eager_buf = torch.empty(size, dtype=torch.uint8, device=self.device)
            dev_buf = self._eager_buf[:size]
            dev_buf.copy_(host, non_blocking=True)
            inputs = packed_views(
                dev_buf,
                packed_layout(shape, self.tok.width, self.draw_k, random_ban_input=self.random_ban_input)[0],
            )
            with CAPTURE_LOCK, torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
                outputs = self._net(inputs, flags)
                return self._pack_lv(outputs)[:n]
        key = self._graph_key(shape, flags)
        with CAPTURE_LOCK:
            g = self.graphs.get(key)
            if g is None or g.packed is None:
                g = self._capture_locked(shape, packed=host, flags=key[1])
            else:
                self.graphs.move_to_end(key)
                g.packed.copy_(host, non_blocking=True)
            g.graph.replay()
        return g.outputs["_lv"][:n]

    def __call__(self, samples: Sequence[Sample]) -> dict[str, Tensor]:
        shape = self.shape_for(samples)
        flags = batch_fast_flags_from_samples(samples, self.tok.layout) if self._fwd_takes_flags else FULL_FAST_FLAGS
        return self.run(self.tok.collate(samples, shape=shape), shape, len(samples), flags=flags)

    @torch.no_grad()
    def run(
        self,
        batch: Batch,
        shape: BatchShape,
        n: int,
        *,
        clone: bool = True,
        flags: BatchFastFlags = FULL_FAST_FLAGS,
    ) -> dict[str, Tensor]:
        """Replay (capturing on first use) the graph of ``(shape, flags)`` on a batch collated with
        ``shape=shape``; outputs of the first ``n`` samples. ``clone=False`` returns views of the
        graph's static outputs, valid only until the next replay of any graph."""
        if self._full_flags_only:
            flags = BatchFastFlags(True, flags.has_crystal, True, True)
        if self._fwd_takes_flags and self._has_crystal_mod and flags.has_crystal:
            inputs = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            with CAPTURE_LOCK, torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
                outputs = self._net(inputs, flags)
            return {k: v[:n].clone() if clone else v[:n] for k, v in outputs.items()}
        key = self._graph_key(shape, flags)
        with CAPTURE_LOCK:
            g = self.graphs.get(key)
            if g is None:
                g = self._capture_locked(shape, batch, flags=key[1])
            else:
                self.graphs.move_to_end(key)
                for k, v in batch.items():
                    g.inputs[k].copy_(v, non_blocking=True)
            g.graph.replay()
        return {k: v[:n].clone() if clone else v[:n] for k, v in g.outputs.items()}

    def _capture(
        self,
        shape: BatchShape,
        batch: Batch | None = None,
        *,
        packed: Tensor | None = None,
        flags: BatchFastFlags = FULL_FAST_FLAGS,
    ) -> _Graph:
        with CAPTURE_LOCK:
            return self._capture_locked(shape, batch, packed=packed, flags=flags)

    def _capture_locked(
        self,
        shape: BatchShape,
        batch: Batch | None = None,
        *,
        packed: Tensor | None = None,
        flags: BatchFastFlags = FULL_FAST_FLAGS,
    ) -> _Graph:
        if self.net.training:
            raise RuntimeError("GraphRunner requires net.eval()")
        dev_buf = None
        if packed is not None:
            dev_buf = packed.to(self.device)
            inputs = packed_views(
                dev_buf,
                packed_layout(shape, self.tok.width, self.draw_k, random_ban_input=self.random_ban_input)[0],
            )
        else:
            assert batch is not None
            inputs = {k: v.to(self.device) for k, v in batch.items()}
        assert ("crit" in inputs) == self.critic, "a critic graph takes crit, any other graph none"
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side), torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
            for _ in range(2):
                self._net(inputs, flags)
        torch.cuda.current_stream(self.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        # thread_local: a learner thread may run CUDA work while an actor thread captures
        with torch.cuda.graph(graph, pool=self.pool, capture_error_mode="thread_local"), \
                torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
            outputs = self._net(inputs, flags)
            if dev_buf is not None:  # packed graphs also produce the actor's readback block
                outputs["_lv"] = self._pack_lv(outputs)
        g = _Graph(graph, inputs, outputs, dev_buf)
        assert not self.critic or "vc" in outputs
        key = self._graph_key(shape, flags)
        self.graphs[key] = g
        self.captures += 1
        while len(self.graphs) > self.max_graphs:
            self.graphs.popitem(last=False)
        return g


# =========================================================================== weights


def export_weights(net: SpireNet) -> dict[str, Tensor]:
    """Plain CPU state dict (parameters only; all buffers are rebuilt from layout/catalog)."""
    return {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}


def import_weights(net: SpireNet, state: Mapping[str, Tensor]) -> None:
    """Load a state dict produced by :func:`export_weights` (strict)."""
    net.load_state_dict(state, strict=True)


def migrate_public_history_weights(state: Mapping[str, Tensor], net: SpireNet) -> dict[str, Tensor]:
    """Explicit one-way migration of pre-history weights; all original keys and shapes stay strict."""
    assert net.history_proj is not None, "public-history migration requires tokenizer.public_history=true"
    key = "history_proj.weight"
    expected = net.state_dict()
    assert set(state) == set(expected) - {key}, "migration requires exactly the pre-history model keys"
    assert all(state[k].shape == expected[k].shape for k in state), "migration cannot change existing shapes"
    return {**state, key: torch.zeros_like(expected[key], device="cpu")}


def state_to_cpu(module: nn.Module) -> dict[str, Tensor]:
    """CPU copy of ``module.state_dict()`` with ONE device->host copy per dtype (the tensors are flattened
    into one device buffer first). Per-tensor ``.cpu()`` costs one synchronous copy each: under WDDM GPU
    contention every one of them waits for a time slice of this process (measured: ~45 ms each, 4.4 s per
    publication of the 2.5m model next to an actor process)."""
    sd = module.state_dict()
    out: dict[str, Tensor] = {}
    by_dtype: dict[torch.dtype, list[tuple[str, Tensor]]] = {}
    for k, v in sd.items():
        if v.device.type == "cpu":
            out[k] = v.detach().clone()
        else:
            by_dtype.setdefault(v.dtype, []).append((k, v.detach()))
    for items in by_dtype.values():
        flat = torch.cat([v.reshape(-1) for _, v in items]).cpu()
        off = 0
        for k, v in items:  # views of the one host buffer (torch.save stores the shared storage once)
            n = v.numel()
            out[k] = flat[off:off + n].view(v.shape)
            off += n
    return {k: out[k] for k in sd}


class PinnedState:
    """A state dict staged in pinned host memory (one buffer per dtype) for one asynchronous host->device copy
    per dtype followed by device-side copies into the parameters (:meth:`load_into`). Built off the hot loop
    (the actor's weight-poll thread); replaces ``load_state_dict``'s one synchronous pageable copy per tensor
    (~30 ms per weight load under GPU contention, measured)."""

    def __init__(self, state: Mapping[str, Tensor]) -> None:
        self.keys = list(state)
        self.groups: list[tuple[Tensor, list[tuple[str, int, int, torch.Size]]]] = []
        by_dtype: dict[torch.dtype, list[tuple[str, Tensor]]] = {}
        for k, v in state.items():
            by_dtype.setdefault(v.dtype, []).append((k, v))
        for dt, items in by_dtype.items():
            total = sum(v.numel() for _, v in items)
            buf = torch.empty(total, dtype=dt, pin_memory=torch.cuda.is_available())
            spans = []
            off = 0
            for k, v in items:
                n = v.numel()
                buf[off:off + n].copy_(v.reshape(-1))
                spans.append((k, off, n, v.shape))
                off += n
            self.groups.append((buf, spans))

    @torch.no_grad()
    def load_into(self, module: nn.Module) -> None:
        """Copy into ``module``'s parameters / buffers in place (strict on the key set); on CUDA the copies are
        queued on the current stream without waiting (captured graphs keep their addresses)."""
        dst = module.state_dict(keep_vars=True)
        if set(dst) != set(self.keys):
            missing, extra = set(dst) - set(self.keys), set(self.keys) - set(dst)
            raise KeyError(f"state keys differ: missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}")
        for buf, spans in self.groups:
            dev = dst[spans[0][0]].device
            src = buf.to(dev, non_blocking=True) if dev.type == "cuda" else buf
            for k, off, n, shape in spans:
                t = dst[k].data
                if t.shape != shape:
                    raise ValueError(f"{k}: shape {tuple(shape)} != {tuple(t.shape)}")
                t.copy_(src[off:off + n].view(shape), non_blocking=True)


def checkpoint(net: SpireNet) -> dict[str, Any]:
    """Weights plus what is needed to rebuild the network (config, vocab hash)."""
    return {"config": model_config_dict(net.config), "vocab_hash": net.layout_hash, "state_dict": export_weights(net)}


def from_checkpoint(ckpt: Mapping[str, Any], layout: TokenLayout, catalog: Catalog | None = None) -> SpireNet:
    if ckpt["vocab_hash"] != layout.vocab_hash:
        raise ValueError("checkpoint was trained with a different vocab")
    net = SpireNet(layout, ModelConfig(**ckpt["config"]), catalog)
    import_weights(net, ckpt["state_dict"])
    return net


# --------------------------------------------------------------------------- modular torch.compile


def _configure_dynamo_no_duck() -> None:
    """Configure TorchDynamo for dynamic-bucket SpireNet training/inference.

    Disabling duck-shaping (``use_duck_shape = False``) prevents Dynamo from specializing
    accidental dimension equalities across bucketed micro-batches (e.g. ``B == raw.shape[1] == 32``,
    ``B == T``, ``Nk == Nv``), eliminating multi-minute recompilation cascades in Update #1.
    """
    import torch._dynamo as dynamo

    dynamo.config.recompile_limit = max(int(dynamo.config.recompile_limit), 64)
    try:
        import torch.fx.experimental._config as fx_cfg

        fx_cfg.use_duck_shape = False
    except Exception:
        pass


class _CoreForward(nn.Module):
    def __init__(self, net: SpireNet, *, critic: bool = False, return_trunk: bool = False) -> None:
        super().__init__()
        self.net = net
        self.critic = critic
        self.return_trunk = return_trunk

    def forward(
        self,
        batch: Batch,
        pre: dict[str, Any],
        crit: Tensor | None = None,
        has_multiseat: bool = True,
        has_crystal: bool = True,
        has_map_nodes: bool = True,
        has_noncombat_macro: bool = True,
    ) -> dict[str, Tensor]:
        flags = BatchFastFlags(has_multiseat, has_crystal, has_map_nodes, has_noncombat_macro)
        if self.critic:
            assert crit is not None
            out = self.net._forward_critic_with_pre(batch, crit, pre, flags=flags)
            return out
        out, h, _c = self.net._forward(batch, _pre=pre, flags=flags)
        if self.return_trunk:
            return {**out, "trunk_g": h[:, 0]}
        return out


class CompiledSpireNet(nn.Module):
    """Modular ``torch.compile(..., dynamic=True)`` wrapper for :class:`SpireNet`.

    Separates the pure ``torch.no_grad()`` mechanism / pile / macro / crystal / calc5+6 feature
    extractors (including 1-step compiled Map DAG DP loops instead of 16x unrolled copies) from
    the differentiable neural trunk. This:
      1. Eliminates super-linear SymPy / Inductor fusion blowup on monolithic 5,000+ node graphs;
      2. Shares 100% of ``no_grad`` extractor Inductor disk cache across all Actors and Learners;
      3. Disables duck-shaping (``use_duck_shape = False``) for zero bucket-collision recompiles;
      4. Preserves full Triton fusion speed, CUDA-Graph capture compatibility (``GraphRunner`` and
         ``MicroStepper``), live in-place weight updates via ``_orig_mod``, and bit-exact math.
    """

    def __init__(
        self, net: SpireNet, *, critic: bool = False, backend: str = "inductor", return_trunk: bool = False
    ) -> None:
        super().__init__()
        _configure_dynamo_no_duck()
        self._orig_mod = net
        self.critic = critic
        self._backend = backend
        self.return_trunk = return_trunk

        has_r = net.relic_mech is not None
        has_c = net.class_mech is not None
        has_t = net.tactical_mech is not None
        has_f = net.fool_mech is not None
        has_cd = net.class_deck_mech is not None
        has_ct2 = net.combat_tactical_v2 is not None
        has_pf1 = net.pile_forecast_v1 is not None
        has_pf2 = net.pile_forecast_v2 is not None
        has_mo1 = net.macro_obs_v1 is not None
        need_class = has_c or has_f or has_cd or has_ct2 or has_pf1 or has_pf2 or has_mo1
        need_tactical = has_t or has_mo1

        def _tc(fn: Callable[..., Any]) -> Any:
            return torch.compile(fn, dynamic=True, backend=backend)

        def _tc_duck(fn: Callable[..., Any]) -> Any:
            # dynamic=True without duck shapes trips a Dynamo guard assert on these (torch 2.11: "sources must not be
            # empty for symbol"). The switch is read while tracing, i.e. inside the first call for a new shape class.
            import torch.fx.experimental._config as fx_cfg

            compiled = _tc(fn)

            def call(*args: Any) -> Any:
                prev = fx_cfg.use_duck_shape
                fx_cfg.use_duck_shape = True
                try:
                    return compiled(*args)
                finally:
                    fx_cfg.use_duck_shape = prev

            return call

        self._c_shared: Any = None
        if net._mech_slots is not None:
            mslots = net._mech_slots
            seat_cols = net._mech_seat_cols
            turn_cols = net._mech_turn_cols if mslots.has_turn else None
            orb_tbl = net._mech_orb_type_tbl if (has_c or has_t) else None

            def _run_shared(tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor) -> tuple[Tensor | None, ...]:
                B, T = tok_mask.shape
                sh = build_mech_shared(
                    mslots, seat_cols, turn_cols, orb_tbl, types, raw, rel, dest, B, T,
                    need_relic=has_r, need_class=need_class, need_tactical=need_tactical,
                )
                return pack_mech_shared(sh)

            self._c_shared = _tc(_run_shared)

        self._c_rcf: Any = None
        if has_r or has_c or has_f:
            rm, cm, fm = net.relic_mech, net.class_mech, net.fool_mech

            def _run_rcf(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...], out_dtype: torch.dtype,
            ) -> tuple[Any, Any, Any]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                r_out = rm.extract_raw_mech(types, raw, rel, dest, B, T, out_dtype, shared=sh) if rm is not None else None
                c_out = cm.extract_raw_mech(types, raw, rel, dest, B, T, out_dtype, shared=sh) if cm is not None else None
                f_out = fm.extract_features(types, raw, rel, dest, B, T, shared=sh) if fm is not None else None
                return r_out, c_out, f_out

            self._c_rcf = _tc(_run_rcf)

        self._c_tact_init: Any = None
        self._c_tact_step: Any = None
        self._c_tact_rest: Any = None
        self._c_tact_rest_nomap: Any = None
        if has_t:
            tm = net.tactical_mech
            assert tm is not None

            def _run_tact_init(
                tok_mask: Tensor, types: Tensor, raw: Tensor, edges: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...],
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                return tm.map_dp_init(types, raw, edges, dest, B, T, sh)

            def _run_tact_rest(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, edges: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...], pre_dp: tuple[Tensor, ...], out_dtype: torch.dtype,
            ) -> tuple[list[Tensor], Tensor]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                return tm.extract_raw_mech(
                    types, raw, rel, edges, dest, B, T, out_dtype, shared=sh, pre_map_dp=pre_dp,  # type: ignore[arg-type]
                )

            def _run_tact_rest_nomap(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, edges: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...], out_dtype: torch.dtype,
            ) -> tuple[list[Tensor], Tensor]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                return tm.extract_raw_mech(
                    types, raw, rel, edges, dest, B, T, out_dtype,
                    shared=sh, skip_map_dp=True, skip_options=True,
                )

            self._c_tact_init = _tc(_run_tact_init)
            self._c_tact_step = _tc(_tactical_map_dp_step)
            self._c_tact_rest = _tc(_run_tact_rest)
            self._c_tact_rest_nomap = _tc(_run_tact_rest_nomap)

        self._c_cdm: Any = None
        if has_cd:
            cdm = net.class_deck_mech
            assert cdm is not None

            def _run_cdm(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...],
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                return cdm.extract_features(types, raw, rel, dest, B, T, shared=sh)

            self._c_cdm = _tc(_run_cdm)

        self._c_ct2: Any = None
        if has_ct2:
            ct2 = net.combat_tactical_v2
            assert ct2 is not None

            def _run_ct2(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...],
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                return ct2.extract_features(types, raw, rel, dest, B, T, shared=sh)

            self._c_ct2 = _tc_duck(_run_ct2)

        self._c_pf1: Any = None
        if has_pf1:
            pf1 = net.pile_forecast_v1
            assert pf1 is not None

            def _run_pf1(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...],
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                return pf1.extract_features(types, raw, rel, dest, B, T, shared=sh)

            self._c_pf1 = _tc(_run_pf1)

        self._c_pf2: Any = None
        if has_pf2:
            pf2 = net.pile_forecast_v2
            assert pf2 is not None

            def _run_pf2(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...],
            ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                return pf2.extract_features(types, raw, rel, dest, B, T, shared=sh)

            self._c_pf2 = _tc(_run_pf2)

        self._c_mo1_init: Any = None
        self._c_mo1_step: Any = None
        self._c_mo1_rest: Any = None
        self._c_mo1_combat: Any = None
        if has_mo1:
            mo1 = net.macro_obs_v1
            assert mo1 is not None

            def _run_mo1_init(
                tok_mask: Tensor, types: Tensor, raw: Tensor, edges: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...],
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                return mo1.map_dp_init(types, raw, edges, dest, B, T, sh)

            def _run_mo1_rest(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, edges: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...], pre_dp: tuple[Tensor, ...],
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                return mo1.extract_features(
                    types, raw, rel, edges, dest, B, T, shared=sh, pre_map_dp=pre_dp,  # type: ignore[arg-type]
                )

            def _run_mo1_combat(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...],
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                out = mo1.extract_features_combat_only(types, raw, rel, dest, B, T, shared=sh)
                dummy = out[0].new_empty((0, 0))
                return tuple(dummy if t is None else t for t in out)

            self._c_mo1_init = _tc(_run_mo1_init)
            self._c_mo1_step = _tc(_macro_map_dp_step)
            self._c_mo1_rest = _tc_duck(_run_mo1_rest)
            self._c_mo1_combat = _tc_duck(_run_mo1_combat)

        self._c_fused_map_init: Any = None
        self._c_fused_map_step: Any = None
        if has_t and has_mo1 and _TACTICAL_MAP_DP_STEPS == _MACRO_MAP_DP_STEPS:
            tm_f, mo1_f = net.tactical_mech, net.macro_obs_v1
            assert tm_f is not None and mo1_f is not None

            def _run_fused_map_init(
                tok_mask: Tensor, types: Tensor, raw: Tensor, edges: Tensor, dest: Tensor,
                sh_packed: tuple[Tensor | None, ...],
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                sh = unpack_mech_shared(sh_packed, B, T, types.shape[0], types.device)
                (
                    dp_t, eu12, ev, bias, mult, lo, hi,
                    t_is_mn_row, t_is_mn_full, t_reach, has_curr_any, direct_from_curr,
                ) = tm_f.map_dp_init(types, raw, edges, dest, B, T, sh)
                (
                    dp_m, _eu11, _ev_m,
                    m_is_mn, m_is_mn_f, m_has_out, m_elite, m_rest, m_rest_b, m_not_rest, m_shop_b, m_fight,
                    m_is_mn_row, mn_t, m_reach_full, m_curr_full, has_map_b, has_curr_mn_b,
                ) = mo1_f.map_dp_init(types, raw, edges, dest, B, T, sh)
                dp23 = torch.cat([dp_t, dp_m], dim=1)
                eu23 = eu12[:, :1].expand(-1, 23)
                return (
                    dp23, eu23, ev,
                    bias, mult, lo, hi,
                    m_is_mn, m_is_mn_f, m_has_out, m_elite, m_rest, m_rest_b, m_not_rest, m_shop_b, m_fight,
                    t_is_mn_row, t_is_mn_full, t_reach, has_curr_any, direct_from_curr,
                    m_is_mn_row, mn_t, m_reach_full, m_curr_full, has_map_b, has_curr_mn_b,
                )

            self._c_fused_map_init = _tc(_run_fused_map_init)
            self._c_fused_map_step = _tc(_fused_map_dp_step)

        self._c_cm1: Any = None
        if net.crystal_mech is not None:
            cm1 = net.crystal_mech

            def _run_cm1(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                a0 = B * T + kid_mask.shape[0] + var_mask.shape[0]
                return cm1.extract_features(types, raw, rel, dest, B, T, A, a0, a0 + B * A)

            self._c_cm1 = _tc(_run_cm1)

        self._c_cm2: Any = None
        if net.crystal_mech_v2 is not None:
            cm2 = net.crystal_mech_v2

            def _run_cm2(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                a0 = B * T + kid_mask.shape[0] + var_mask.shape[0]
                return cm2.extract_features(types, raw, rel, dest, B, T, A, a0, a0 + B * A)

            self._c_cm2 = _tc(_run_cm2)

        self._c_calc56: Any = None
        if net.calc5_inputs is not None or net.calc6_inputs is not None or net.calc6r6_inputs_v1 is not None:
            c5m, c6m, c6r6m, oc1m_c56 = net.calc5_inputs, net.calc6_inputs, net.calc6r6_inputs_v1, net.orb_control_v1
            c5_dtype = net.ids.weight.dtype
            c6_dtype = c6m.foe_calc6_in.weight.dtype if c6m is not None else c5_dtype
            oc1_c56_dtype = oc1m_c56.in_proj.weight.dtype if oc1m_c56 is not None else c5_dtype

            def _run_calc56(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[tuple[Tensor, Tensor, Tensor, Tensor], Any, Any, Any, Any]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0 = BT, BT + Nk
                N = BT + Nk + Nv + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
                tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
                R_kid = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)[k0:v0]
                c5_out = (
                    c5m.extract_kid_features(tok_types, tok_raw, kid_type_only, kid_raw, R_kid[:, 0], R_kid[:, 1], T, BT, B, c5_dtype)
                    if c5m is not None else None
                )
                c6_out = (
                    c6m.extract_kid_features(tok_types, tok_raw, kid_type_only, kid_raw, R_kid[:, 0], T, BT, B, c6_dtype)
                    if c6m is not None else None
                )
                c6r6_out = (
                    c6r6m.extract_features(tok_types, tok_raw, kid_type_only, kid_raw, R_kid[:, 0], T, BT, B)
                    if c6r6m is not None else None
                )
                oc1_out = (
                    oc1m_c56.extract_features(tok_types, tok_raw, kid_type_only, kid_raw, R_kid[:, 0], T, BT, B, oc1_c56_dtype)
                    if oc1m_c56 is not None else None
                )
                return (tok_types, tok_raw, kid_type_only, kid_raw), c5_out, c6_out, c6r6_out, oc1_out

            self._c_calc56 = _tc(_run_calc56)

        self._c_orb_ctrl: Any = None
        if net.orb_control_v1 is not None:
            oc1m = net.orb_control_v1
            oc1_dtype = oc1m.in_proj.weight.dtype

            def _run_orb_ctrl(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0 = BT, BT + Nk
                N = BT + Nk + Nv + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
                tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
                R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)
                return oc1m.extract_features(
                    tok_types, tok_raw, kid_type_only, kid_raw, R_all[k0:v0, 0],
                    T, BT, B, oc1_dtype, tok_owner=R_all[:BT, 0],
                )

            self._c_orb_ctrl = _tc(_run_orb_ctrl)

        self._c_fool_ctrl: Any = None
        if net.fool_control_v1 is not None:
            fc1m = net.fool_control_v1
            fc1_dtype = fc1m.hand_in.weight.dtype

            def _run_fool_ctrl(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, ...]:
                B, T = tok_mask.shape
                return fc1m.extract_features(types, raw, rel, dest, B, T, fc1_dtype)

            self._c_fool_ctrl = _tc(_run_fool_ctrl)

        self._c_dd_ctx: Any = None
        self._c_dd_feats: Any = None
        if net.defect_detail_v1 is not None:
            ddm = net.defect_detail_v1
            dd_dtype = ddm.hand_in.weight.dtype

            def _run_dd_ctx(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor]:
                B, T = tok_mask.shape
                return ddm.extract_context(types, raw, rel, dest, B, T)

            def _run_dd_feats(
                tok_mask: Tensor, types: Tensor, raw: Tensor, dest: Tensor,
                ctx_b: Tensor, tok_aux: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                return ddm.extract_branch_features(types, raw, dest, ctx_b, tok_aux, B, T, dd_dtype)

            self._c_dd_ctx = _tc(_run_dd_ctx)
            self._c_dd_feats = _tc(_run_dd_feats)

        self._c_ic_ctx: Any = None
        self._c_ic_feats: Any = None
        if net.ironclad_control_v1 is not None:
            ic1m = net.ironclad_control_v1
            ic1_dtype = ic1m.hand_in.weight.dtype

            def _run_ic_ctx(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0, a0 = BT, BT + Nk, BT + Nk + Nv
                N = a0 + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
                tok_raw, kid_raw, var_raw = full_raw[:BT], full_raw[k0:v0], full_raw[v0:a0]
                R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)
                tok_vars, b_ctx, bt_ctx, wp_min_b, enrage_max_b = ic1m.extract_context(
                    tok_types, tok_raw, kid_type_only, kid_raw, R_all[k0:v0, 0],
                    T, BT, B, var_raw=var_raw, var_owner=R_all[v0:a0, 0], tok_owner=R_all[:BT, 0],
                )
                return tok_types, tok_raw, tok_vars, b_ctx, bt_ctx, wp_min_b, enrage_max_b

            def _run_ic_feats(
                tok_mask: Tensor, tok_types: Tensor, tok_raw: Tensor,
                tok_vars: Tensor, b_ctx: Tensor, bt_ctx: Tensor, wp_min_b: Tensor, enrage_max_b: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                return ic1m.extract_from_context(
                    tok_types, tok_raw, tok_vars, b_ctx, bt_ctx, wp_min_b, enrage_max_b, T, B * T, B, ic1_dtype
                )

            self._c_ic_ctx = _tc(_run_ic_ctx)
            self._c_ic_feats = _tc(_run_ic_feats)

        self._c_ironclad_ctrl2: Any = None
        if net.ironclad_control_v2 is not None:
            ic2m = net.ironclad_control_v2
            ic2_dtype = ic2m.hand_in.weight.dtype

            def _run_ironclad_ctrl2(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0, a0 = BT, BT + Nk, BT + Nk + Nv
                N = a0 + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
                tok_raw, kid_raw, var_raw = full_raw[:BT], full_raw[k0:v0], full_raw[v0:a0]
                R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)
                return ic2m.extract_features(
                    tok_types, tok_raw, kid_type_only, kid_raw, R_all[k0:v0, 0],
                    T, BT, B, ic2_dtype, var_raw=var_raw, var_owner=R_all[v0:a0, 0], tok_owner=R_all[:BT, 0],
                )

            self._c_ironclad_ctrl2 = _run_ironclad_ctrl2

        self._c_silent_ctrl: Any = None
        if net.silent_control_v1 is not None:
            sc1m = net.silent_control_v1
            sc1_dtype = sc1m.hand_in.weight.dtype

            def _run_silent_ctrl(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0 = BT, BT + Nk
                N = BT + Nk + Nv + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
                tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
                R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)
                return sc1m.extract_features(
                    tok_types, tok_raw, kid_type_only, kid_raw, R_all[k0:v0, 0],
                    T, BT, B, sc1_dtype, tok_owner=R_all[:BT, 0],
                )

            self._c_silent_ctrl = _tc(_run_silent_ctrl)

        self._c_coop_ctrl: Any = None
        if net.coop_control_v1 is not None:
            cc1m = net.coop_control_v1
            cc1_dtype = cc1m.hand_in.weight.dtype

            def _run_coop_ctrl(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0 = BT, BT + Nk
                N = BT + Nk + Nv + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
                tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
                R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)
                return cc1m.extract_features(
                    tok_types, tok_raw, kid_type_only, kid_raw, R_all[k0:v0, 0],
                    T, BT, B, cc1_dtype, tok_owner=R_all[:BT, 0],
                )

            self._c_coop_ctrl = _tc(_run_coop_ctrl)

        self._c_coop_ctrl2: Any = None
        if net.coop_control_v2 is not None:
            cc2m = net.coop_control_v2
            cc2_dtype = cc2m.hand_in.weight.dtype

            def _run_coop_ctrl2(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0 = BT, BT + Nk
                N = BT + Nk + Nv + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
                tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
                R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)
                return cc2m.extract_features(
                    tok_types, tok_raw, kid_type_only, kid_raw, R_all[k0:v0, 0],
                    T, BT, B, cc2_dtype, tok_owner=R_all[:BT, 0],
                    all_types=types, all_raw=raw, all_rel0=rel[:, 0],
                )

            self._c_coop_ctrl2 = _tc(_run_coop_ctrl2)

        self._c_silent_ctrl2: Any = None
        if net.silent_control_v2 is not None:
            sc2m = net.silent_control_v2
            sc2_dtype = sc2m.hand_in.weight.dtype

            def _run_silent_ctrl2(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0 = BT, BT + Nk
                N = BT + Nk + Nv + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
                tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
                R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)
                return sc2m.extract_features(
                    tok_types, tok_raw, kid_type_only, kid_raw, R_all[k0:v0, 0],
                    T, BT, B, sc2_dtype, tok_owner=R_all[:BT, 0],
                    all_types=types, all_raw=raw, all_rel0=rel[:, 0],
                )

            self._c_silent_ctrl2 = _tc(_run_silent_ctrl2)

        self._c_regent_ctrl: Any = None
        if net.regent_control_v1 is not None:
            rc1m = net.regent_control_v1
            rc1_dtype = rc1m.hand_in.weight.dtype

            def _run_regent_ctrl(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                return rc1m.extract_features(types, raw, rel, dest, B, T, rc1_dtype)

            self._c_regent_ctrl = _tc(_run_regent_ctrl)

        self._c_regent_ctrl2: Any = None
        if net.regent_control_v2 is not None:
            rc2m = net.regent_control_v2
            rc2_dtype = rc2m.hand_in.weight.dtype

            def _run_regent_ctrl2(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                return rc2m.extract_features(types, raw, rel, dest, B, T, rc2_dtype)

            self._c_regent_ctrl2 = _run_regent_ctrl2

        self._c_necro_ctrl: Any = None
        if net.necro_control_v1 is not None:
            nc1m = net.necro_control_v1
            nc1_dtype = nc1m.hand_in.weight.dtype

            def _run_necro_ctrl(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0, a0 = BT, BT + Nk, BT + Nk + Nv
                N = a0 + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only, var_type_only = full_types[:BT], full_types[k0:v0], full_types[v0:a0]
                tok_raw, kid_raw, var_raw = full_raw[:BT], full_raw[k0:v0], full_raw[v0:a0]
                R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)
                return nc1m.extract_features(
                    tok_types, tok_raw, kid_type_only, kid_raw, R_all[k0:v0, 0],
                    var_type_only, var_raw, R_all[v0:a0, 0],
                    T, BT, B, nc1_dtype, tok_owner=R_all[:BT, 0],
                )

            self._c_necro_ctrl = _tc(_run_necro_ctrl)

        self._c_necro_ctrl2: Any = None
        if net.necro_control_v2 is not None:
            nc2m = net.necro_control_v2
            nc2_dtype = nc2m.hand_in.weight.dtype

            def _run_necro_ctrl2(
                tok_mask: Tensor, act_mask: Tensor, kid_mask: Tensor, var_mask: Tensor,
                types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                A = act_mask.shape[1]
                Nk, Nv = kid_mask.shape[0], var_mask.shape[0]
                BT = B * T
                k0, v0, a0 = BT, BT + Nk, BT + Nk + Nv
                N = a0 + B * A
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types, kid_type_only, var_type_only = full_types[:BT], full_types[k0:v0], full_types[v0:a0]
                tok_raw, kid_raw, var_raw = full_raw[:BT], full_raw[k0:v0], full_raw[v0:a0]
                R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=types.device).index_copy(0, dest, rel)
                return nc2m.extract_features(
                    tok_types, tok_raw, kid_type_only, kid_raw, R_all[k0:v0, 0],
                    var_type_only, var_raw, R_all[v0:a0, 0],
                    T, BT, B, nc2_dtype, tok_owner=R_all[:BT, 0],
                )

            self._c_necro_ctrl2 = _tc(_run_necro_ctrl2)

        self._c_dts1: Any = None
        if net.draw_top_select_v1 is not None:
            dts1m = net.draw_top_select_v1
            dts1_dtype = dts1m.glob_in.weight.dtype

            def _run_dts1(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                return dts1m.extract_features(types, raw, rel, dest, B, T, dts1_dtype)

            self._c_dts1 = _tc(_run_dts1)

        self._c_es1: Any = None
        if net.enchant_select_v1 is not None:
            es1m = net.enchant_select_v1
            es1_dtype = es1m.dec_in.weight.dtype

            def _run_es1(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                return es1m.extract_features_fast(types, raw, rel, dest, B, T, es1_dtype)

            self._c_es1 = _tc(_run_es1)

        self._c_dp1: Any = None
        self._c_dp1_combat: Any = None
        if net.dominated_and_power_first_v1 is not None:
            dp1m = net.dominated_and_power_first_v1
            dp1_dtype = dp1m.cr_alt_in.weight.dtype

            def _run_dp1(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                return dp1m.extract_features_compact(types, raw, rel, dest, B, T, dp1_dtype)

            def _run_dp1_combat(
                tok_mask: Tensor, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor
            ) -> tuple[Tensor, Tensor, Tensor]:
                B, T = tok_mask.shape
                return dp1m.extract_features_combat_only(types, raw, rel, dest, B, T, dp1_dtype)

            self._c_dp1 = _tc(_run_dp1)
            self._c_dp1_combat = _tc(_run_dp1_combat)

        self._core_mod = _CoreForward(net, critic=critic, return_trunk=return_trunk)
        # Inductor's matmul padding heuristic guards on batch-size ranges: every new range recompiled the trunk (70-90 s
        # each, with the actor thread stalled behind CAPTURE_LOCK).
        self._c_core: Any = torch.compile(
            self._core_mod, dynamic=True, backend=backend,
            options={"shape_padding": False} if backend == "inductor" else None,
        )

    def _extract_all(self, batch: Batch, flags: BatchFastFlags = FULL_FAST_FLAGS) -> dict[str, Any]:
        net = self._orig_mod
        tok_mask = batch["tok_mask"]
        act_mask = batch["act_mask"]
        kid_mask = batch["kid_mask"]
        var_mask = batch["var_mask"]
        types, raw, rel, dest, edges = batch["types"], batch["raw"], batch["rel"], batch["dest"], batch["edges"]
        dev = types.device
        feat_dtype = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else net.in_proj.weight.dtype
        combat_fast = (not flags.has_map_nodes) and (not flags.has_noncombat_macro)

        pre: dict[str, Any] = {}
        with torch.no_grad():
            if self._c_shared is not None:
                sh_packed = self._c_shared(tok_mask, types, raw, rel, dest)
                if self._c_rcf is not None:
                    r_out, c_out, f_out = self._c_rcf(tok_mask, types, raw, rel, dest, sh_packed, feat_dtype)
                    if r_out is not None:
                        pre["relic"] = r_out
                    if c_out is not None:
                        pre["class"] = c_out
                    if f_out is not None:
                        pre["fool"] = f_out
                if combat_fast:
                    if self._c_tact_rest_nomap is not None:
                        pre["tactical"] = self._c_tact_rest_nomap(
                            tok_mask, types, raw, rel, edges, dest, sh_packed, feat_dtype
                        )
                    if self._c_cdm is not None:
                        pre["cdm"] = self._c_cdm(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_ct2 is not None:
                        pre["ct2"] = self._c_ct2(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_pf1 is not None:
                        pre["pf1"] = self._c_pf1(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_pf2 is not None:
                        pre["pf2"] = self._c_pf2(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_mo1_combat is not None:
                        pre["mo1"] = self._c_mo1_combat(tok_mask, types, raw, rel, dest, sh_packed)
                elif self._c_fused_map_init is not None:
                    (
                        dp23, eu23, ev,
                        bias, mult, lo, hi,
                        m_is_mn, m_is_mn_f, m_has_out, m_elite, m_rest, m_rest_b, m_not_rest, m_shop_b, m_fight,
                        t_is_mn_row, t_is_mn_full, t_reach, has_curr_any, direct_from_curr,
                        m_is_mn_row, mn_t, m_reach_full, m_curr_full, has_map_b, has_curr_mn_b,
                    ) = self._c_fused_map_init(tok_mask, types, raw, edges, dest, sh_packed)
                    for _ in range(_TACTICAL_MAP_DP_STEPS):
                        dp23 = self._c_fused_map_step(
                            dp23, eu23, ev,
                            bias, mult, lo, hi,
                            m_is_mn, m_is_mn_f, m_has_out, m_elite, m_rest, m_rest_b, m_not_rest, m_shop_b, m_fight,
                        )
                    pre["tactical"] = self._c_tact_rest(
                        tok_mask, types, raw, rel, edges, dest, sh_packed,
                        (t_is_mn_row, t_is_mn_full, t_reach, has_curr_any, direct_from_curr, dp23[:, :12]),
                        feat_dtype,
                    )
                    if self._c_cdm is not None:
                        pre["cdm"] = self._c_cdm(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_ct2 is not None:
                        pre["ct2"] = self._c_ct2(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_pf1 is not None:
                        pre["pf1"] = self._c_pf1(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_pf2 is not None:
                        pre["pf2"] = self._c_pf2(tok_mask, types, raw, rel, dest, sh_packed)
                    pre["mo1"] = self._c_mo1_rest(
                        tok_mask, types, raw, rel, edges, dest, sh_packed,
                        (m_is_mn_row, mn_t, m_reach_full, m_curr_full, has_map_b, has_curr_mn_b, dp23[:, 12:]),
                    )
                else:
                    if self._c_tact_init is not None:
                        (
                            dp, eu12, ev, bias, mult, lo, hi,
                            is_mn, t_is_mn_full, t_reach, has_curr_any, direct_from_curr,
                        ) = self._c_tact_init(tok_mask, types, raw, edges, dest, sh_packed)
                        for _ in range(_TACTICAL_MAP_DP_STEPS):
                            dp = self._c_tact_step(dp, eu12, ev, bias, mult, lo, hi)
                        pre["tactical"] = self._c_tact_rest(
                            tok_mask, types, raw, rel, edges, dest, sh_packed,
                            (is_mn, t_is_mn_full, t_reach, has_curr_any, direct_from_curr, dp),
                            feat_dtype,
                        )
                    if self._c_cdm is not None:
                        pre["cdm"] = self._c_cdm(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_ct2 is not None:
                        pre["ct2"] = self._c_ct2(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_pf1 is not None:
                        pre["pf1"] = self._c_pf1(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_pf2 is not None:
                        pre["pf2"] = self._c_pf2(tok_mask, types, raw, rel, dest, sh_packed)
                    if self._c_mo1_init is not None:
                        (
                            dp, eu11, ev,
                            t_is_mn, t_is_mn_f, has_out_edge, t_elite, t_rest, t_rest_b, t_not_rest, t_shop_b, t_fight,
                            is_mn, mn_t, t_reach_full, t_curr_full, has_map_b, has_curr_mn_b,
                        ) = self._c_mo1_init(tok_mask, types, raw, edges, dest, sh_packed)
                        for _ in range(_MACRO_MAP_DP_STEPS):
                            dp = self._c_mo1_step(
                                dp, eu11, ev,
                                t_is_mn, t_is_mn_f, has_out_edge, t_elite, t_rest, t_rest_b, t_not_rest, t_shop_b, t_fight,
                            )
                        pre["mo1"] = self._c_mo1_rest(
                            tok_mask, types, raw, rel, edges, dest, sh_packed,
                            (is_mn, mn_t, t_reach_full, t_curr_full, has_map_b, has_curr_mn_b, dp),
                        )
            if flags.has_crystal:
                if self._c_cm1 is not None:
                    pre["cm1"] = self._c_cm1(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
                if self._c_cm2 is not None:
                    pre["cm2"] = self._c_cm2(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
            if self._c_calc56 is not None and kid_mask.shape[0] > 0:
                ext_tk, c5_out, c6_out, c6r6_out, oc1_out = self._c_calc56(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
                pre["ext_tok_kid"] = ext_tk
                if c5_out is not None:
                    pre["c5"] = c5_out
                if c6_out is not None:
                    pre["c6"] = c6_out
                if c6r6_out is not None:
                    pre["c6r6"] = c6r6_out
                if oc1_out is not None:
                    pre["oc1"] = oc1_out
            elif self._c_orb_ctrl is not None:
                pre["oc1"] = self._c_orb_ctrl(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
            if self._c_fool_ctrl is not None:
                pre["fc1"] = self._c_fool_ctrl(tok_mask, types, raw, rel, dest)
            if self._c_dd_ctx is not None and self._c_dd_feats is not None:
                dd_ctx, dd_aux = self._c_dd_ctx(tok_mask, types, raw, rel, dest)
                pre["dd1"] = self._c_dd_feats(tok_mask, types, raw, dest, dd_ctx, dd_aux)
            if self._c_ic_ctx is not None:
                ic_ctx = self._c_ic_ctx(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
                pre["ic1"] = self._c_ic_feats(tok_mask, *ic_ctx)
            if self._c_ironclad_ctrl2 is not None:
                pre["ic2"] = self._c_ironclad_ctrl2(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
            if self._c_silent_ctrl is not None:
                pre["sc1"] = self._c_silent_ctrl(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
            if self._c_coop_ctrl is not None:
                pre["cc1"] = self._c_coop_ctrl(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
            if self._c_coop_ctrl2 is not None:
                pre["cc2"] = self._c_coop_ctrl2(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
            if self._c_silent_ctrl2 is not None:
                pre["sc2"] = self._c_silent_ctrl2(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
            if self._c_regent_ctrl is not None:
                pre["rc1"] = self._c_regent_ctrl(tok_mask, types, raw, rel, dest)
            if self._c_regent_ctrl2 is not None:
                pre["rc2"] = self._c_regent_ctrl2(tok_mask, types, raw, rel, dest)
            if self._c_necro_ctrl is not None:
                pre["nc1"] = self._c_necro_ctrl(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
            if self._c_necro_ctrl2 is not None:
                pre["nc2"] = self._c_necro_ctrl2(tok_mask, act_mask, kid_mask, var_mask, types, raw, rel, dest)
            if self._c_dts1 is not None:
                pre["dts1"] = self._c_dts1(tok_mask, types, raw, rel, dest)
            if self._c_dp1 is not None:
                if combat_fast:
                    pre["dp1_c"] = self._c_dp1_combat(tok_mask, types, raw, rel, dest)
                else:
                    pre["dp1"] = self._c_dp1(tok_mask, types, raw, rel, dest)
            if self._c_es1 is not None and (not combat_fast):
                pre["es1"] = self._c_es1(tok_mask, types, raw, rel, dest)
        return pre

    def forward(
        self, batch: Batch, crit: Tensor | None = None, *, flags: BatchFastFlags = FULL_FAST_FLAGS
    ) -> dict[str, Tensor]:
        pre = self._extract_all(batch, flags)
        return self._c_core(
            batch, pre, crit if self.critic else None,
            flags.has_multiseat, flags.has_crystal, flags.has_map_nodes, flags.has_noncombat_macro,
        )


def compile_spire_net(
    net: nn.Module, *, critic: bool = False, backend: str = "inductor", return_trunk: bool = False
) -> Any:
    """Compile a :class:`SpireNet` (or generic ``nn.Module``) with ``dynamic=True`` and duck-shaping off.

    When ``net`` is a :class:`SpireNet` with any mech / crystal / calc5 / calc6 feature extractors,
    returns a :class:`CompiledSpireNet` that modularly compiles the shared ``no_grad`` extractors
    separately from the differentiable neural core.
    """
    _configure_dynamo_no_duck()
    if isinstance(net, SpireNet) and (
        return_trunk
        or net._mech_slots is not None
        or net.crystal_mech is not None
        or net.crystal_mech_v2 is not None
        or net.calc5_inputs is not None
        or net.calc6_inputs is not None
        or net.calc6r6_inputs_v1 is not None
        or net.orb_control_v1 is not None
        or net.fool_control_v1 is not None
        or net.defect_detail_v1 is not None
        or net.ironclad_control_v1 is not None
        or net.ironclad_control_v2 is not None
        or net.silent_control_v1 is not None
        or net.coop_control_v1 is not None
        or net.coop_control_v2 is not None
        or net.silent_control_v2 is not None
        or net.regent_control_v1 is not None
        or net.regent_control_v2 is not None
        or net.necro_control_v1 is not None
        or net.necro_control_v2 is not None
        or net.draw_top_select_v1 is not None
        or net.enchant_select_v1 is not None
        or net.dominated_and_power_first_v1 is not None
        or net.pile_forecast_v2 is not None
    ):
        return CompiledSpireNet(net, critic=critic, backend=backend, return_trunk=return_trunk)
    target = net.forward_critic if critic else net  # type: ignore[attr-defined]
    return torch.compile(target, dynamic=True, backend=backend)

