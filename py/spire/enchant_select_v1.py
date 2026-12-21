"""Zero-initialized pure-Python 22-Enchantment Awareness v1 module (``model.enchant_select_v1``).

Fixes the neural blindspot on ``Kind.CARD_SELECT`` / ``CardSelectSub.DECK_ENCHANT`` screens
with ZERO C# / Rust / ``_native.so`` changes:
  - Reads ``G.SEL_ENCHANT_ID`` (col 60) and ``G.SEL_ENCHANT_AMOUNT`` (col 61) from
    zero-shift ``Ent.GLOBAL`` tail slots (with ``Zone.PREVIEW`` fallback for legacy shards).
  - Embeds ``SEL_ENCHANT_ID`` via learned ``nn.Embedding`` over the dynamic ``enchantment``
    vocab (ZERO hardcoded raw vocab IDs; all lookups resolved by string name into
    ``persistent=False`` buffers).
  - Encodes exact mechanics for ALL 22 active STS2 v0.114.0 enchantments (verified 100%
    from decompiled ``MegaCrit.Sts2.Core.Models.Enchantments/*.cs``, Rust ``crates/shared``,
    and live ``catalog.json``):
      ``ADROIT``, ``CLONE``, ``CORRUPTED``, ``GLAM``, ``GOOPY``, ``IMBUED``, ``INKY``,
      ``INSTINCT``, ``MOMENTUM``, ``NIMBLE``, ``PERFECT_FIT``, ``ROYALLY_APPROVED``,
      ``SHARP``, ``SLITHER``, ``SLUMBERING_ESSENCE``, ``SOULS_POWER``, ``SOWN``,
      ``SPIRAL``, ``STEADY``, ``SWIFT``, ``TEZCATARAS_EMBER``, ``VIGOROUS``
    (plus ``DEPRECATED_ENCHANTMENT`` explicitly marked retired/inactive).
  - Injects zero-init residuals ONLY when ``DECK_ENCHANT`` is active (masked to exact ``0.0``
    on all combat, map, reward, shop, event, rest, and other card-select screens):
      1. ``dec_tok_out`` -> ``P_tok`` at ``Ent.DECISION`` (pre-transformer global awareness)
      2. ``glob_post_out`` -> ``h`` at ``Ent.GLOBAL`` (direct post-trunk Value/Policy context)
      3. ``choice_tok_out`` -> ``P_tok`` at every ``Zone.CHOICE`` candidate card token
      4. ``choice_logit_out`` -> direct scalar logit residual on ``SELECT_CARD`` actions
         via ``R[a0:N, 0]``.

All 4 output projections are bias-free and initialized to exact ``0.0`` -> exact
``0.000000000`` Step-0 forward parity in both ``fp32`` and ``bf16`` autocast.
All tensor operations are 100% static-padded (ZERO ``.item()``, ZERO host syncs, ZERO
Python loops in forward/extraction, ZERO boolean indexing) -> safe under eager CPU/CUDA,
``torch.compile(fullgraph=True, dynamic=True)``, ``CompiledSpireNet``, and CUDA graphs.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CardSelectSub,
    CostFlag,
    G,
    Kind,
    RelicCol,
    VarCol,
    Zone,
)
from .tokenize import Ent, TokenLayout
from .vocab import Catalog, Vocab

SYMLOG_CLIP = 10.0

# ---------------------------------------------------------------------------
# Exhaustive 22/22 STS2 v0.114.0 Enchantment Classification (verified from C#/Rust/catalog)
# ---------------------------------------------------------------------------

# Enchantment property table columns (_ench_tbl: (n_ench_rows, _N_ENCH_PROPS))
_EP_IS_VALID = 0
_EP_USES_AMOUNT = 1
_EP_ONCE_PER_COMBAT = 2
_EP_REPEATED_PLAY_SCALES = 3
_EP_NEEDS_RESHUFFLE = 4
_EP_ADDITIVE_DMG = 5
_EP_MULT_DMG = 6
_EP_HP_LOSS_COST = 7
_EP_BLOCK_GAIN = 8
_EP_COST_REDUCER = 9
_EP_COST_RANDOMIZER = 10
_EP_ADDS_RETAIN = 11
_EP_ADDS_INNATE = 12
_EP_REMOVES_EXHAUST = 13
_EP_ADDS_EXHAUST = 14
_EP_ADDS_ETERNAL = 15
_EP_AUTOPLAY_T1 = 16
_EP_REPLAY = 17
_EP_WEAK_TARGETED = 18
_EP_FIRST_PLAY_RESOURCE = 19
_EP_REST_CLONE = 20
_EP_MOMENTUM_ZERO_FIRST = 21
_N_ENCH_PROPS = 22

# Exact v0.114.0 verified properties per active enchantment name (22 active + 1 retired).
ENCHANTMENT_SPECS: dict[str, tuple[int, ...]] = {
    # OnPlay: Gain {Amount} Block (BlockVar, scales with Dex/Frail). Repeatable per play.
    "ADROIT": (_EP_IS_VALID, _EP_USES_AMOUNT, _EP_REPEATED_PLAY_SCALES, _EP_BLOCK_GAIN),
    # Unlocks CLONE Rest Site option duplicating all Clone-enchanted cards in deck.
    "CLONE": (_EP_IS_VALID, _EP_REST_CLONE),
    # Attack only: 1.5x powered Attack damage, OnPlay lose 2 unblockable HP.
    "CORRUPTED": (_EP_IS_VALID, _EP_MULT_DMG, _EP_HP_LOSS_COST),
    # Replay +1 once per combat (Disabled after first play).
    "GLAM": (_EP_IS_VALID, _EP_ONCE_PER_COMBAT, _EP_REPLAY),
    # Defend-tag only: adds Exhaust; permanently +1 Block each time played.
    "GOOPY": (_EP_IS_VALID, _EP_BLOCK_GAIN, _EP_ADDS_EXHAUST),
    # Skill only: starts bottom of Draw Pile; auto-played FREE at start of Turn 1.
    "IMBUED": (_EP_IS_VALID, _EP_AUTOPLAY_T1),
    # OnPlay: applies 1 Weak to AllEnemies (if TargetType==AllEnemies) else cardPlay.Target.
    "INKY": (_EP_IS_VALID, _EP_REPEATED_PLAY_SCALES, _EP_WEAK_TARGETED),
    # Attack only: 2.0x powered Attack damage (zero downside).
    "INSTINCT": (_EP_IS_VALID, _EP_MULT_DMG),
    # Attack only: OnPlay (AFTER damage!) increases attack damage by +{Amount} this combat.
    "MOMENTUM": (
        _EP_IS_VALID, _EP_USES_AMOUNT, _EP_REPEATED_PLAY_SCALES,
        _EP_ADDITIVE_DMG, _EP_MOMENTUM_ZERO_FIRST,
    ),
    # GainsBlock only: +{Amount} Block permanently.
    "NIMBLE": (_EP_IS_VALID, _EP_USES_AMOUNT, _EP_REPEATED_PLAY_SCALES, _EP_BLOCK_GAIN),
    # ModifyShuffleOrder (non-initial): whenever shuffled into Draw Pile, place on top.
    "PERFECT_FIT": (_EP_IS_VALID, _EP_NEEDS_RESHUFFLE),
    # Attack or Skill only: adds Innate AND Retain.
    "ROYALLY_APPROVED": (_EP_IS_VALID, _EP_ADDS_RETAIN, _EP_ADDS_INNATE),
    # Attack only: +{Amount} powered Attack damage (additive per hit).
    "SHARP": (_EP_IS_VALID, _EP_USES_AMOUNT, _EP_REPEATED_PLAY_SCALES, _EP_ADDITIVE_DMG),
    # Non-Unplayable, non-X: AfterCardDrawn into Hand, randomizes cost 0..3 (E[cost]=1.5).
    "SLITHER": (_EP_IS_VALID, _EP_COST_RANDOMIZER),
    # BeforeFlush: if still in Hand at end of turn, reduce cost by 1 until played.
    "SLUMBERING_ESSENCE": (_EP_IS_VALID, _EP_COST_REDUCER),
    # Local Exhaust only: removes Exhaust keyword.
    "SOULS_POWER": (_EP_IS_VALID, _EP_REMOVES_EXHAUST),
    # First time played each combat: gain {Amount} Energy (then Disabled).
    "SOWN": (_EP_IS_VALID, _EP_USES_AMOUNT, _EP_ONCE_PER_COMBAT, _EP_FIRST_PLAY_RESOURCE),
    # Basic Strike/Defend only: permanent Replay +1.
    "SPIRAL": (_EP_IS_VALID, _EP_REPEATED_PLAY_SCALES, _EP_REPLAY),
    # Adds Retain keyword.
    "STEADY": (_EP_IS_VALID, _EP_ADDS_RETAIN),
    # First time played each combat: draw {Amount} cards (then Disabled).
    "SWIFT": (_EP_IS_VALID, _EP_USES_AMOUNT, _EP_ONCE_PER_COMBAT, _EP_FIRST_PLAY_RESOURCE),
    # Sets energy cost to 0, +3 powered Attack damage, adds Eternal (cannot remove).
    "TEZCATARAS_EMBER": (_EP_IS_VALID, _EP_ADDITIVE_DMG, _EP_COST_REDUCER, _EP_ADDS_ETERNAL),
    # Attack only: first play each combat deals +{Amount} powered Attack damage (additive per hit).
    "VIGOROUS": (_EP_IS_VALID, _EP_USES_AMOUNT, _EP_ONCE_PER_COMBAT, _EP_ADDITIVE_DMG),
}

ENCHANTMENT_NON_ACTIVE: frozenset[str] = frozenset({
    "<PAD>",
    "<UNK>",
    "DEPRECATED_ENCHANTMENT",
})

# Static card lookup table columns (_card_tbl: (n_card_rows, _N_EC_COLS))
_EC_IS_ATK = 0
_EC_IS_SKL = 1
_EC_IS_PWR = 2
_EC_IS_STATUS = 3
_EC_IS_CURSE = 4
_EC_IS_BASIC = 5
_EC_IS_TRASH = 6
_EC_IS_UNCOMMON = 7
_EC_IS_RARE_ANCIENT = 8
_EC_IS_AOE = 9
_EC_IS_SINGLE_ENEMY = 10
_EC_IS_NON_ENEMY_TGT = 11
_EC_GAINS_BLOCK = 12
_EC_BASE_DMG_U0 = 13
_EC_BASE_DMG_U1 = 14
_EC_BASE_BLK_U0 = 15
_EC_BASE_BLK_U1 = 16
_EC_BASE_HITS_U0 = 17
_EC_BASE_HITS_U1 = 18
_EC_BASE_DRAW_U0 = 19
_EC_BASE_DRAW_U1 = 20
_EC_BASE_COST_U0 = 21
_EC_BASE_COST_U1 = 22
_EC_COSTS_X = 23
_EC_IS_EXHAUST_U0 = 24
_EC_IS_EXHAUST_U1 = 25
_EC_IS_RETAIN_U0 = 26
_EC_IS_RETAIN_U1 = 27
_EC_IS_INNATE_U0 = 28
_EC_IS_INNATE_U1 = 29
_EC_IS_ETHEREAL_U0 = 30
_EC_IS_ETHEREAL_U1 = 31
_EC_IS_UNPLAYABLE = 32
_EC_IS_DEFEND_TAG = 33
_EC_QUALITY_BASE = 34
_N_EC_COLS = 35

# Keyword bit positions in CardCol.KEYWORD_BITS: bit (k-1) = CardKeyword k, k = 1..7
_KW_BIT_EXHAUST = 1 << 0
_KW_BIT_ETHEREAL = 1 << 1
_KW_BIT_INNATE = 1 << 2
_KW_BIT_UNPLAYABLE = 1 << 3
_KW_BIT_RETAIN = 1 << 4
_KW_BIT_SLY = 1 << 5

_KIND_SUB_DECK_ENCHANT = int(Kind.CARD_SELECT) * 16 + int(CardSelectSub.DECK_ENCHANT)

_DRAW_CARD_RE = re.compile(r"\bdraw\b(?!\s+pile)", re.IGNORECASE)
_MULTI_HIT_TEXT_RE = re.compile(r"\b(?:(\d+)\s+times|twice|x\s+times)\b", re.IGNORECASE)
_RETAIN_HAND_PERM_RE = re.compile(
    r"retain.*hand|do not discard your hand|not discard.*hand|no longer discard.*hand",
    re.IGNORECASE,
)

# Dimensions of module inputs & hidden layers
ES_ENCH_EMB_DIM = 16
ES_DEC_NUM_DIM = 32   # 22 ench_props + 10 decision/deck summary scalars
ES_DEC_HIDDEN = 64
ES_CHOICE_COMPAT_DIM = 22
ES_CHOICE_NUM_DIM = 69  # 22 ench_props + 1 amt + 24 card props + 22 compat features
ES_CHOICE_HIDDEN = 64

# Named indices inside the 22-dim compatibility block (also exposed for inspection / proofs!)
COMPAT_WASTED_ENCHANT = 0
COMPAT_PARTIAL_WASTE = 1
COMPAT_NEGATIVE_SYNERGY = 2
COMPAT_COST_REDUCE_WASTED = 3
COMPAT_COST_REDUCE_SYNERGY = 4
COMPAT_SLITHER_EV_DELTA = 5
COMPAT_MULTI_HIT_ADDITIVE = 6
COMPAT_ADDITIVE_DMG_GAIN = 7
COMPAT_MULT_DMG_GAIN = 8
COMPAT_REPEATABLE_PLAY = 9
COMPAT_CYCLE_PERFECT_FIT = 10
COMPAT_EXHAUST_SOULS_POWER = 11
COMPAT_RETAIN_STEADY = 12
COMPAT_INNATE_ROYALLY = 13
COMPAT_ONCE_PER_COMBAT = 14
COMPAT_IMBUED_T1_FREE = 15
COMPAT_INKY_AOE_TARGET = 16
COMPAT_CLONE_SPIRAL_QUAL = 17
COMPAT_NET_SCORE = 18
COMPAT_CAND_REL_SCORE = 19
COMPAT_CAND_IS_BEST = 20
COMPAT_CAND_IS_WORST = 21

# Offset of the 22-dim compatibility block inside choice_num (22 ench_props + 1 amt + 24 card = 47)
CHOICE_COMPAT_OFFSET = 47


def _lookup_id(vocab: Vocab | None, cat: str, *names: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return 0
    idx = vocab[cat].index
    for nm in names:
        v = idx.get(nm)
        if v is not None and v > 0:
            return int(v)
    return 0


def _var_base(rec: Mapping[str, Any] | None, *names: str) -> float:
    if rec is None:
        return 0.0
    vs = rec.get("vars")
    if not isinstance(vs, Mapping):
        return 0.0
    for nm in names:
        entry = vs.get(nm)
        if isinstance(entry, Mapping):
            val = entry.get("base")
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        elif isinstance(entry, (int, float)) and entry > 0:
            return float(entry)
    return 0.0


def audit_enchantments(vocab: Vocab) -> dict[str, Any]:
    """Audit 100% of ``vocab['enchantment']`` entries against ``ENCHANTMENT_SPECS``."""
    entries = list(vocab["enchantment"].entries)
    classified: list[str] = []
    non_active: list[str] = []
    unclassified: list[str] = []
    for nm in entries:
        if nm in ENCHANTMENT_SPECS:
            classified.append(nm)
        elif nm in ENCHANTMENT_NON_ACTIVE:
            non_active.append(nm)
        else:
            unclassified.append(nm)
    missing_from_vocab = sorted(set(ENCHANTMENT_SPECS) - set(entries))
    overlap = sorted(set(ENCHANTMENT_SPECS) & ENCHANTMENT_NON_ACTIVE)
    return {
        "total_vocab_entries": len(entries),
        "active_classified": len(classified),
        "non_active": non_active,
        "unclassified": unclassified,
        "missing_from_vocab": missing_from_vocab,
        "overlap": overlap,
        "ok": (not unclassified and not missing_from_vocab and not overlap and len(classified) == 22),
    }


def build_enchant_prop_table(vocab: Vocab | None, n_ench_rows: int) -> np.ndarray:
    """Build deterministic ``(n_ench_rows, _N_ENCH_PROPS)`` float32 enchantment property table."""
    tbl = np.zeros((n_ench_rows, _N_ENCH_PROPS), dtype=np.float32)
    if vocab is None or "enchantment" not in vocab.categories:
        return tbl
    entries = vocab["enchantment"].entries
    for idx, nm in enumerate(entries):
        if idx >= n_ench_rows:
            break
        cols = ENCHANTMENT_SPECS.get(nm)
        if cols is not None:
            for c in cols:
                tbl[idx, c] = 1.0
    return tbl


def build_relic_retain_hand_table(catalog: Catalog | None, n_relic_rows: int) -> np.ndarray:
    """Build deterministic ``(n_relic_rows,)`` float32 mask for permanent end-of-turn hand retention
    (specifically ``RUNIC_PYRAMID``; excludes turn-1-only ``RINGING_TRIANGLE``)."""
    tbl = np.zeros((n_relic_rows,), dtype=np.float32)
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    r_entries = vocab["relic"].entries if "relic" in vocab.categories else ()
    for idx, rec in catalog.entries.get("relic", {}).items():
        if not (0 < idx < n_relic_rows and isinstance(rec, Mapping)):
            continue
        nm = (r_entries[idx] if idx < len(r_entries) else "").upper()
        txt = re.sub(r"\[/?[^\]]+\]", "", str(rec.get("text") or "")).lower()
        if nm == "RUNIC_PYRAMID":
            tbl[idx] = 1.0
        elif _RETAIN_HAND_PERM_RE.search(txt) and ("first turn" not in txt):
            tbl[idx] = 1.0
    return tbl


def build_enchant_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build deterministic ``(n_card_rows, _N_EC_COLS)`` float32 all-character card table."""
    tbl = np.zeros((n_card_rows, _N_EC_COLS), dtype=np.float32)
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    c_entries = vocab["card"].entries if "card" in vocab.categories else ()
    for idx, levels in catalog.entries.get("card", {}).items():
        if not (0 < idx < n_card_rows and isinstance(levels, list) and levels and isinstance(levels[0], Mapping)):
            continue
        rec0 = levels[0]
        rec1 = levels[1] if len(levels) > 1 and isinstance(levels[1], Mapping) else rec0
        nm = (c_entries[idx] if idx < len(c_entries) else "").upper()
        ctype = str(rec0.get("type") or "")
        rarity = str(rec0.get("rarity") or "")
        target = str(rec0.get("target_type") or "None")
        tags = {str(t) for t in (rec0.get("tags") or ())}
        kws0 = {str(k) for k in (rec0.get("keywords") or ())}
        kws1 = {str(k) for k in (rec1.get("keywords") or ())}
        txt0 = re.sub(r"\[/?[^\]]+\]", "", str(rec0.get("text") or ""))
        tl0 = txt0.lower()

        row = tbl[idx]
        if ctype == "Attack":
            row[_EC_IS_ATK] = 1.0
        elif ctype == "Skill":
            row[_EC_IS_SKL] = 1.0
        elif ctype == "Power":
            row[_EC_IS_PWR] = 1.0
        elif ctype == "Status":
            row[_EC_IS_STATUS] = 1.0
        elif ctype == "Curse":
            row[_EC_IS_CURSE] = 1.0

        is_basic = bool(rec0.get("is_basic_strike_or_defend")) or (
            rarity == "Basic" and (("Strike" in tags) or ("Defend" in tags))
        )
        is_sadness = nm == "SADNESS"
        is_trash = is_basic or (ctype in ("Status", "Curse")) or is_sadness
        if is_basic:
            row[_EC_IS_BASIC] = 1.0
        if is_trash:
            row[_EC_IS_TRASH] = 1.0
        if rarity == "Uncommon":
            row[_EC_IS_UNCOMMON] = 1.0
        elif rarity in ("Rare", "Ancient"):
            row[_EC_IS_RARE_ANCIENT] = 1.0

        if target == "AllEnemies":
            row[_EC_IS_AOE] = 1.0
        elif target == "AnyEnemy":
            row[_EC_IS_SINGLE_ENEMY] = 1.0
        else:
            row[_EC_IS_NON_ENEMY_TGT] = 1.0

        if bool(rec0.get("gains_block")) or _var_base(rec0, "Block", "CalculatedBlock") > 0.0:
            row[_EC_GAINS_BLOCK] = 1.0
        if "Defend" in tags:
            row[_EC_IS_DEFEND_TAG] = 1.0

        dmg0 = _var_base(rec0, "Damage", "CalculatedDamage")
        dmg1 = _var_base(rec1, "Damage", "CalculatedDamage")
        row[_EC_BASE_DMG_U0] = dmg0
        row[_EC_BASE_DMG_U1] = dmg1 if dmg1 > 0.0 else dmg0

        blk0 = _var_base(rec0, "Block", "CalculatedBlock")
        blk1 = _var_base(rec1, "Block", "CalculatedBlock")
        row[_EC_BASE_BLK_U0] = blk0
        row[_EC_BASE_BLK_U1] = blk1 if blk1 > 0.0 else blk0

        def _parse_hits(rec: Mapping[str, Any], default_dmg: float) -> float:
            h = _var_base(rec, "HitCount", "CalculatedHits", "Hits", "Repeat")
            if h > 0.0:
                return h
            t_clean = re.sub(r"\[/?[^\]]+\]", "", str(rec.get("text") or "")).lower()
            m = _MULTI_HIT_TEXT_RE.search(t_clean)
            if m is not None:
                if m.group(1) is not None:
                    return float(max(1, int(m.group(1))))
                if "twice" in m.group(0):
                    return 2.0
                if "x" in m.group(0) and ctype == "Attack":
                    return 3.0
            if ctype == "Attack" and default_dmg > 0.0:
                return 1.0
            return 0.0

        h0 = _parse_hits(rec0, dmg0)
        h1 = _parse_hits(rec1, dmg1 if dmg1 > 0.0 else dmg0)
        row[_EC_BASE_HITS_U0] = h0
        row[_EC_BASE_HITS_U1] = h1 if h1 > 0.0 else h0

        is_draw = (
            (ctype in ("Attack", "Skill"))
            and bool(_DRAW_CARD_RE.search(tl0))
            and ("whenever you draw" not in tl0)
            and ("cannot draw" not in tl0)
            and ("another player" not in tl0)
        )
        if is_draw:
            d0 = _var_base(rec0, "Cards")
            d1 = _var_base(rec1, "Cards")
            row[_EC_BASE_DRAW_U0] = d0 if d0 > 0.0 else 1.0
            row[_EC_BASE_DRAW_U1] = d1 if d1 > 0.0 else (d0 if d0 > 0.0 else 1.0)

        c0 = rec0.get("energy_cost", 1)
        c1 = rec1.get("energy_cost", c0)
        row[_EC_BASE_COST_U0] = float(c0) if isinstance(c0, (int, float)) else 1.0
        row[_EC_BASE_COST_U1] = float(c1) if isinstance(c1, (int, float)) else row[_EC_BASE_COST_U0]
        if bool(rec0.get("costs_x")) or bool(rec1.get("costs_x")):
            row[_EC_COSTS_X] = 1.0

        if "Exhaust" in kws0:
            row[_EC_IS_EXHAUST_U0] = 1.0
        if "Exhaust" in kws1:
            row[_EC_IS_EXHAUST_U1] = 1.0
        if "Retain" in kws0:
            row[_EC_IS_RETAIN_U0] = 1.0
        if "Retain" in kws1:
            row[_EC_IS_RETAIN_U1] = 1.0
        if "Innate" in kws0:
            row[_EC_IS_INNATE_U0] = 1.0
        if "Innate" in kws1:
            row[_EC_IS_INNATE_U1] = 1.0
        if "Ethereal" in kws0:
            row[_EC_IS_ETHEREAL_U0] = 1.0
        if "Ethereal" in kws1:
            row[_EC_IS_ETHEREAL_U1] = 1.0
        if "Unplayable" in kws0:
            row[_EC_IS_UNPLAYABLE] = 1.0

        # Bounded all-character card quality proxy in [0.0, 1.0]
        if ctype in ("Curse", "Status") or is_sadness:
            q = 0.0
        elif is_basic:
            q = 0.15
        else:
            q = 0.45
            if rarity == "Uncommon":
                q += 0.18
            elif rarity == "Event":
                q += 0.15
            elif rarity in ("Rare", "Ancient"):
                q += 0.35
            if ctype == "Power":
                q += 0.12
            if is_draw:
                q += 0.10
            if row[_EC_IS_AOE] > 0.5:
                q += 0.06
        row[_EC_QUALITY_BASE] = float(np.clip(q, 0.0, 1.0))

    return tbl


class EnchantSelectV1Module(nn.Module):
    """Zero-initialized pure-Python 22-Enchantment Awareness module on ``DECK_ENCHANT``."""

    _ench_tbl: Tensor
    _card_tbl: Tensor
    _relic_retain_tbl: Tensor

    zero_init_param_names: tuple[str, ...] = (
        "dec_tok_out.weight",
        "glob_post_out.weight",
        "choice_tok_out.weight",
        "choice_logit_out.weight",
    )

    def __init__(
        self,
        layout: TokenLayout,
        d_model: int,
        catalog: Catalog | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self._n_ench_rows = int(layout.regions["enchantment"][1])
        self._n_card_rows = int(layout.regions["card"][1])
        self._n_relic_rows = int(layout.regions["relic"][1])
        vocab: Vocab | None = catalog.vocab if catalog is not None else None

        ench_tbl = build_enchant_prop_table(vocab, self._n_ench_rows)
        self.register_buffer("_ench_tbl", torch.from_numpy(ench_tbl), persistent=False)

        card_tbl = build_enchant_card_table(catalog, self._n_card_rows)
        self.register_buffer("_card_tbl", torch.from_numpy(card_tbl), persistent=False)

        relic_ret_tbl = build_relic_retain_hand_table(catalog, self._n_relic_rows)
        self.register_buffer("_relic_retain_tbl", torch.from_numpy(relic_ret_tbl), persistent=False)

        # Dynamic vocab ID lookups (ZERO hardcoded raw vocab IDs!)
        self._eid_adroit = _lookup_id(vocab, "enchantment", "ADROIT")
        self._eid_clone = _lookup_id(vocab, "enchantment", "CLONE")
        self._eid_corrupted = _lookup_id(vocab, "enchantment", "CORRUPTED")
        self._eid_glam = _lookup_id(vocab, "enchantment", "GLAM")
        self._eid_goopy = _lookup_id(vocab, "enchantment", "GOOPY")
        self._eid_imbued = _lookup_id(vocab, "enchantment", "IMBUED")
        self._eid_inky = _lookup_id(vocab, "enchantment", "INKY")
        self._eid_instinct = _lookup_id(vocab, "enchantment", "INSTINCT")
        self._eid_momentum = _lookup_id(vocab, "enchantment", "MOMENTUM")
        self._eid_nimble = _lookup_id(vocab, "enchantment", "NIMBLE")
        self._eid_perfect_fit = _lookup_id(vocab, "enchantment", "PERFECT_FIT")
        self._eid_royally = _lookup_id(vocab, "enchantment", "ROYALLY_APPROVED")
        self._eid_sharp = _lookup_id(vocab, "enchantment", "SHARP")
        self._eid_slither = _lookup_id(vocab, "enchantment", "SLITHER")
        self._eid_slumbering = _lookup_id(vocab, "enchantment", "SLUMBERING_ESSENCE")
        self._eid_souls_power = _lookup_id(vocab, "enchantment", "SOULS_POWER")
        self._eid_sown = _lookup_id(vocab, "enchantment", "SOWN")
        self._eid_spiral = _lookup_id(vocab, "enchantment", "SPIRAL")
        self._eid_steady = _lookup_id(vocab, "enchantment", "STEADY")
        self._eid_swift = _lookup_id(vocab, "enchantment", "SWIFT")
        self._eid_tezcatara = _lookup_id(vocab, "enchantment", "TEZCATARAS_EMBER")
        self._eid_vigorous = _lookup_id(vocab, "enchantment", "VIGOROUS")

        self._id_v_dmg = _lookup_id(vocab, "var_name", "Damage")
        self._id_v_calc_dmg = _lookup_id(vocab, "var_name", "CalculatedDamage")
        self._id_v_blk = _lookup_id(vocab, "var_name", "Block")
        self._id_v_calc_blk = _lookup_id(vocab, "var_name", "CalculatedBlock")
        self._id_v_hits = _lookup_id(vocab, "var_name", "HitCount")
        self._id_v_calc_hits = _lookup_id(vocab, "var_name", "CalculatedHits")
        self._id_v_cards = _lookup_id(vocab, "var_name", "Cards")

        # TokenLayout slot indices
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_kind_sub = layout.derived_slot[Ent.GLOBAL]["kind_sub"]
        self._g_sel_eid = layout.derived_slot[Ent.GLOBAL].get("sel_enchant_id", -1)
        self._g_sel_eamt = layout.derived_slot[Ent.GLOBAL].get("sel_enchant_amount", -1)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._dec_sel_min = layout.slot(Ent.DECISION, G.SEL_MIN)
        self._dec_sel_max = layout.slot(Ent.DECISION, G.SEL_MAX)
        self._dec_sel_cnt = layout.slot(Ent.DECISION, G.SEL_COUNT)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_id = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_ench = layout.slot(Ent.CARD, CardCol.ENCHANT_ID)
        self._c_eamt = layout.slot(Ent.CARD, CardCol.ENCHANT_AMOUNT)
        self._c_sel_cnt = layout.slot(Ent.CARD, CardCol.SEL_COUNT)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_base = layout.slot(Ent.VAR, VarCol.BASE)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        # ---- Shared Enchantment Vocabulary Embedding ----
        self.ench_emb = nn.Embedding(self._n_ench_rows, ES_ENCH_EMB_DIM, padding_idx=0)

        # ---- Branch 1: Decision & Post-Trunk Global Enchantment Awareness ----
        self.dec_ln = nn.LayerNorm(ES_DEC_NUM_DIM, elementwise_affine=False)
        self.dec_in = nn.Linear(ES_ENCH_EMB_DIM + ES_DEC_NUM_DIM, ES_DEC_HIDDEN)
        self.dec_tok_out = nn.Linear(ES_DEC_HIDDEN, self.d_model, bias=False)
        self.glob_post_out = nn.Linear(ES_DEC_HIDDEN, self.d_model, bias=False)

        # ---- Branch 2: Per-Card Zone.CHOICE Compatibility + Direct SELECT_CARD Logit ----
        self.choice_ln = nn.LayerNorm(ES_CHOICE_NUM_DIM, elementwise_affine=False)
        self.choice_in = nn.Linear(ES_ENCH_EMB_DIM + ES_CHOICE_NUM_DIM, ES_CHOICE_HIDDEN)
        self.choice_tok_out = nn.Linear(ES_CHOICE_HIDDEN, self.d_model, bias=False)
        self.choice_logit_out = nn.Linear(ES_CHOICE_HIDDEN, 1, bias=False)

        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        g = torch.Generator()
        g.manual_seed(0xE51C_0114)
        with torch.no_grad():
            self.ench_emb.weight.normal_(0.0, float(init_std), generator=g)
            self.ench_emb.weight[0].zero_()
            for lin in (self.dec_in, self.choice_in):
                lin.weight.normal_(0.0, float(init_std), generator=g)
                if lin.bias is not None:
                    lin.bias.zero_()
            for out_lin in (
                self.dec_tok_out,
                self.glob_post_out,
                self.choice_tok_out,
                self.choice_logit_out,
            ):
                out_lin.weight.zero_()

    @torch.no_grad()
    def _extract_core(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        dtype: torch.dtype,
        *,
        pre_ln_choice: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Fast spread-sink, fused-scatter ``DECK_ENCHANT`` feature extraction.

        Eliminates all single-sink CUDA atomic serialization stalls (256-way spread sink on CUDA),
        fuses GLOBAL/DECISION/PREVIEW/VAR/choice-stat scatters, and optionally pre-applies
        the parameterless ``LayerNorm(69, elementwise_affine=False)`` under ``torch.no_grad()``
        so ``_CoreForward`` avoids executing LayerNorm on all ``BT`` tokens.
        """
        dev = types.device
        BT = B * T
        M = int(types.shape[0])
        bt_max = max(BT - 1, 0)
        tok_ok = (dest >= 0) & (dest < BT)
        tok_dst = dest.clamp(0, bt_max)
        f_id = (tok_dst // max(T, 1)).clamp(0, max(B - 1, 0))

        # 256-way spread sink on CUDA eliminates M-way atomic serialization stalls.
        p_sink = 256 if dev.type == "cuda" else 1
        if p_sink > 1:
            row_off = torch.arange(M, device=dev, dtype=torch.long) & (p_sink - 1)
            sink_b = B + row_off
            sink_bt_rows = BT + row_off
            sink_m = M + row_off
        else:
            sink_b = torch.full((M,), B, device=dev, dtype=torch.long)
            sink_bt_rows = torch.full((M,), BT, device=dev, dtype=torch.long)
            sink_m = torch.full((M,), M, device=dev, dtype=torch.long)

        # ---- 1. Fused Frame-level GLOBAL & DECISION extraction ----
        is_glob = (types == int(Ent.GLOBAL)) & tok_ok
        is_dec = (types == int(Ent.DECISION)) & tok_ok

        g_cols = [tok_dst, raw[:, self._g_kind].long(), raw[:, self._g_kind_sub].long()]
        if self._g_sel_eid >= 0:
            g_cols.append(raw[:, self._g_sel_eid].long())
            g_cols.append(raw[:, self._g_sel_eamt].long())
        g_vals = torch.stack(g_cols, dim=1) * is_glob.long().unsqueeze(1)
        g_b = torch.zeros((B + p_sink, len(g_cols)), device=dev, dtype=torch.long).index_add(
            0, torch.where(is_glob, f_id, sink_b), g_vals
        )[:B]
        glob_tok_idx = g_b[:, 0]
        g_kind_b = g_b[:, 1]
        g_ksub_b = g_b[:, 2]
        if self._g_sel_eid >= 0:
            sel_eid_b = g_b[:, 3]
            sel_eamt_b = g_b[:, 4]
        else:
            sel_eid_b = torch.zeros(B, device=dev, dtype=torch.long)
            sel_eamt_b = torch.zeros(B, device=dev, dtype=torch.long)

        is_deck_enchant_b = (g_kind_b == int(Kind.CARD_SELECT)) & (g_ksub_b == _KIND_SUB_DECK_ENCHANT)

        # Optional fallback for legacy ExIt shards where GLOBAL sel_enchant slots are 0
        # but a Zone.PREVIEW card carries the target ENCHANT_ID / ENCHANT_AMOUNT.
        is_card = (types == int(Ent.CARD)) & tok_ok
        c_zone = raw[:, self._c_zone].long()
        is_preview = is_card & (c_zone == int(Zone.PREVIEW))
        c_ench_m = raw[:, self._c_ench].long().clamp(0, self._n_ench_rows - 1)
        c_eamt_m = raw[:, self._c_eamt].long().clamp(0, 99)
        prev_vals = torch.stack([c_ench_m, c_eamt_m], dim=1) * is_preview.long().unsqueeze(1)
        prev_dst = torch.where(is_preview, f_id, sink_b)
        prev_b = torch.zeros((B + p_sink, 2), device=dev, dtype=torch.int32).scatter_reduce(
            0, prev_dst.unsqueeze(1).expand(-1, 2), prev_vals.to(torch.int32), reduce="amax", include_self=True,
        )[:B].long()
        prev_eid_b = prev_b[:, 0]
        prev_eamt_b = prev_b[:, 1]
        use_prev_b = is_deck_enchant_b & (sel_eid_b <= 1) & (prev_eid_b > 1)
        sel_eid_b = torch.where(use_prev_b, prev_eid_b, sel_eid_b).clamp(0, self._n_ench_rows - 1)
        sel_eamt_b = torch.where(use_prev_b, prev_eamt_b, sel_eamt_b).clamp(0, 99)

        ench_props_b = self._ench_tbl[sel_eid_b]  # (B, 22)
        active_b = is_deck_enchant_b & (sel_eid_b > 1) & (ench_props_b[:, _EP_IS_VALID] > 0.5)
        active_bf = active_b.float()
        sel_eid_b = torch.where(active_b, sel_eid_b, 0)
        ench_props_b = ench_props_b * active_bf.unsqueeze(1)
        sel_eamt_bf = torch.where(active_b, sel_eamt_b.float(), 0.0)
        eff_amt_bf = torch.where(sel_eamt_bf > 0.0, sel_eamt_bf, 1.0) * active_bf

        dec_dst_b = torch.where(is_dec, f_id, sink_b)
        dec_long_vals = torch.stack([tok_dst, raw[:, self._dec_act_seat].long()], dim=1) * is_dec.long().unsqueeze(1)
        dec_long_b = torch.zeros((B + p_sink, 2), device=dev, dtype=torch.long).index_add(
            0, dec_dst_b, dec_long_vals
        )[:B]
        dec_tok_idx = dec_long_b[:, 0]
        act_seat_b = dec_long_b[:, 1]

        dec_flt_vals = torch.stack(
            [
                raw[:, self._dec_sel_min].float(),
                raw[:, self._dec_sel_max].float(),
                raw[:, self._dec_sel_cnt].float(),
            ],
            dim=1,
        ) * is_dec.float().unsqueeze(1)
        dec_flt_b = torch.zeros((B + p_sink, 3), device=dev, dtype=torch.float32).index_add(
            0, dec_dst_b, dec_flt_vals
        )[:B]
        sel_min_b = dec_flt_b[:, 0].clamp(0.0, 20.0)
        sel_max_b = dec_flt_b[:, 1].clamp(0.0, 20.0)
        sel_cnt_b = dec_flt_b[:, 2].clamp(0.0, 20.0)
        sel_rem_b = (sel_max_b - sel_cnt_b).clamp(0.0, 20.0)

        # ---- 2. Detect permanent hand retention relic (RUNIC_PYRAMID) for acting seat ----
        is_relic = (types == int(Ent.RELIC)) & tok_ok
        r_seat = raw[:, self._r_seat].long()
        r_id = raw[:, self._r_id].long().clamp(0, self._n_relic_rows - 1)
        r_is_act = is_relic & ((r_seat == act_seat_b[f_id]) | (r_seat < 0))
        r_is_pyr = r_is_act & (self._relic_retain_tbl[r_id] > 0.5)
        has_pyr_b = (
            torch.zeros(B + p_sink, device=dev, dtype=torch.float32).index_add(
                0, torch.where(r_is_pyr, f_id, sink_b), r_is_pyr.float()
            )[:B] > 0.5
        ).float()

        # ---- 3. Fused Ent.VAR aggregation onto card rows (Damage / Block / HitCount / Cards) ----
        is_var = types == int(Ent.VAR)
        v_owner = rel[:, 0].long()
        v_ok = is_var & (v_owner >= 0) & (v_owner < M) & (raw[:, self._v_tgt].long() < 0)
        v_owner_cl = v_owner.clamp(0, max(M - 1, 0))
        v_vid = raw[:, self._v_vid].long()
        v_val = torch.where(
            raw[:, self._v_shown].long() > 0,
            raw[:, self._v_shown].float(),
            raw[:, self._v_base].float(),
        ).clamp(0.0, 999.0)

        def _v_hit(vid_a: int, vid_b: int = 0) -> Tensor:
            if vid_a <= 0 and vid_b <= 0:
                return torch.zeros(M, device=dev, dtype=torch.bool)
            if vid_a > 0 and vid_b > 0:
                return v_ok & ((v_vid == vid_a) | (v_vid == vid_b))
            return v_ok & (v_vid == (vid_a if vid_a > 0 else vid_b))

        vh_dmg = _v_hit(self._id_v_dmg, self._id_v_calc_dmg)
        vh_blk = _v_hit(self._id_v_blk, self._id_v_calc_blk)
        vh_hits = _v_hit(self._id_v_hits, self._id_v_calc_hits)
        vh_cards = _v_hit(self._id_v_cards, 0)
        vh_any = vh_dmg | vh_blk | vh_hits | vh_cards
        var_vals_m = torch.stack(
            [
                torch.where(vh_dmg, v_val, 0.0),
                torch.where(vh_blk, v_val, 0.0),
                torch.where(vh_hits, v_val, 0.0),
                torch.where(vh_cards, v_val, 0.0),
            ],
            dim=1,
        )
        v_dst = torch.where(vh_any, v_owner_cl, sink_m)
        var_m = torch.zeros((M + p_sink, 4), device=dev, dtype=torch.float32).scatter_reduce(
            0, v_dst.unsqueeze(1).expand(-1, 4), var_vals_m, reduce="amax", include_self=True,
        )[:M]
        var_dmg_m = var_m[:, 0]
        var_blk_m = var_m[:, 1]
        var_hits_m = var_m[:, 2]
        var_cards_m = var_m[:, 3]

        # ---- 4. Zone.CHOICE candidate card properties on DECK_ENCHANT ----
        c_in_choice = is_card & (c_zone == int(Zone.CHOICE)) & active_b[f_id]
        cf = c_in_choice.float()

        cid = raw[:, self._c_id].long().clamp(0, self._n_card_rows - 1)
        ct = self._card_tbl[cid]  # (M, _N_EC_COLS)
        upg_b = raw[:, self._c_upg].long() > 0

        is_atk = ct[:, _EC_IS_ATK]
        is_skl = ct[:, _EC_IS_SKL]
        is_pwr = ct[:, _EC_IS_PWR]
        is_status = ct[:, _EC_IS_STATUS]
        is_curse = ct[:, _EC_IS_CURSE]
        is_basic = ct[:, _EC_IS_BASIC]
        is_trash = ct[:, _EC_IS_TRASH]
        is_uncommon = ct[:, _EC_IS_UNCOMMON]
        is_rare = ct[:, _EC_IS_RARE_ANCIENT]
        is_aoe = ct[:, _EC_IS_AOE]
        is_single_enemy = ct[:, _EC_IS_SINGLE_ENEMY]
        is_non_enemy_tgt = ct[:, _EC_IS_NON_ENEMY_TGT]
        gains_blk = ct[:, _EC_GAINS_BLOCK]
        is_defend_tag = ct[:, _EC_IS_DEFEND_TAG]
        qual_base = ct[:, _EC_QUALITY_BASE]

        cflags = raw[:, self._c_cflags].long()
        kw = raw[:, self._c_kw].long()
        raw_cost = raw[:, self._c_ecost].float()
        stat_cost = torch.where(upg_b, ct[:, _EC_BASE_COST_U1], ct[:, _EC_BASE_COST_U0])

        is_x = (((cflags & int(CostFlag.COSTS_X)) != 0) | (ct[:, _EC_COSTS_X] > 0.5)).float()
        is_unplay = (((kw & _KW_BIT_UNPLAYABLE) != 0) | (ct[:, _EC_IS_UNPLAYABLE] > 0.5)).float()
        eff_cost = torch.where(raw_cost >= 0.0, raw_cost, stat_cost).clamp(0.0, 10.0)
        is_0cost = ((eff_cost < 0.5) & (is_x < 0.5) & (is_unplay < 0.5)).float()
        is_1cost = ((eff_cost >= 0.5) & (eff_cost < 1.5) & (is_x < 0.5) & (is_unplay < 0.5)).float()
        is_2plus = ((eff_cost >= 1.5) & (is_x < 0.5) & (is_unplay < 0.5)).float()
        is_3plus = ((eff_cost >= 2.5) & (is_x < 0.5) & (is_unplay < 0.5)).float()

        is_exhaust = (
            ((kw & _KW_BIT_EXHAUST) != 0)
            | (torch.where(upg_b, ct[:, _EC_IS_EXHAUST_U1], ct[:, _EC_IS_EXHAUST_U0]) > 0.5)
        ).float()
        is_retain = (
            ((kw & _KW_BIT_RETAIN) != 0)
            | (torch.where(upg_b, ct[:, _EC_IS_RETAIN_U1], ct[:, _EC_IS_RETAIN_U0]) > 0.5)
        ).float()
        is_innate = (
            ((kw & _KW_BIT_INNATE) != 0)
            | (torch.where(upg_b, ct[:, _EC_IS_INNATE_U1], ct[:, _EC_IS_INNATE_U0]) > 0.5)
        ).float()
        is_ethereal = (
            ((kw & _KW_BIT_ETHEREAL) != 0)
            | (torch.where(upg_b, ct[:, _EC_IS_ETHEREAL_U1], ct[:, _EC_IS_ETHEREAL_U0]) > 0.5)
        ).float()
        is_upgraded = upg_b.float()
        already_sel = (raw[:, self._c_sel_cnt].long() > 0).float()

        stat_dmg = torch.where(upg_b, ct[:, _EC_BASE_DMG_U1], ct[:, _EC_BASE_DMG_U0])
        stat_blk = torch.where(upg_b, ct[:, _EC_BASE_BLK_U1], ct[:, _EC_BASE_BLK_U0])
        stat_hits = torch.where(upg_b, ct[:, _EC_BASE_HITS_U1], ct[:, _EC_BASE_HITS_U0])
        stat_draw = torch.where(upg_b, ct[:, _EC_BASE_DRAW_U1], ct[:, _EC_BASE_DRAW_U0])

        eff_dmg = torch.where(var_dmg_m > 0.0, var_dmg_m, stat_dmg)
        eff_blk = torch.where(var_blk_m > 0.0, var_blk_m, stat_blk)
        eff_hits = torch.where(var_hits_m > 0.0, var_hits_m, stat_hits)
        eff_hits = torch.where((is_atk > 0.5) & (eff_dmg > 0.0) & (eff_hits < 1.0), 1.0, eff_hits)
        eff_draw = torch.where(var_cards_m > 0.0, var_cards_m, stat_draw)
        total_dmg = eff_dmg * eff_hits
        has_blk = ((eff_blk > 0.0) | (gains_blk > 0.5)).float()

        # Broadcast frame-level enchantment identity & properties onto every row M
        eid_m = sel_eid_b[f_id]
        ep_m = ench_props_b[f_id]  # (M, 22)
        amt_m = eff_amt_bf[f_id]
        pyr_m = has_pyr_b[f_id]

        def _is_e(target_eid: int) -> Tensor:
            if target_eid <= 0:
                return torch.zeros(M, device=dev, dtype=torch.float32)
            return (eid_m == target_eid).float()

        e_adroit = _is_e(self._eid_adroit)
        e_clone = _is_e(self._eid_clone)
        e_corrupted = _is_e(self._eid_corrupted)
        e_glam = _is_e(self._eid_glam)
        e_goopy = _is_e(self._eid_goopy)
        e_imbued = _is_e(self._eid_imbued)
        e_inky = _is_e(self._eid_inky)
        e_instinct = _is_e(self._eid_instinct)
        e_momentum = _is_e(self._eid_momentum)
        e_nimble = _is_e(self._eid_nimble)
        e_perfect_fit = _is_e(self._eid_perfect_fit)
        e_royally = _is_e(self._eid_royally)
        e_sharp = _is_e(self._eid_sharp)
        e_slither = _is_e(self._eid_slither)
        e_slumbering = _is_e(self._eid_slumbering)
        e_souls_power = _is_e(self._eid_souls_power)
        e_sown = _is_e(self._eid_sown)
        e_spiral = _is_e(self._eid_spiral)
        e_steady = _is_e(self._eid_steady)
        e_swift = _is_e(self._eid_swift)
        e_tezcatara = _is_e(self._eid_tezcatara)
        e_vigorous = _is_e(self._eid_vigorous)

        # ---- 5. Exact 22-Enchantment Card x Enchantment Compatibility / Anti-Synergy / High-Synergy ----
        no_dmg_atk = ((is_atk < 0.5) | (eff_dmg <= 0.0)).float()
        retain_covered = ((is_retain > 0.5) | (pyr_m > 0.5)).float()
        one_shot_card = ((is_pwr > 0.5) | (is_exhaust > 0.5)).float()
        cost_zero_or_x = ((is_0cost > 0.5) | (is_x > 0.5) | (is_unplay > 0.5)).float()

        wasted_enchant = (
            e_perfect_fit * one_shot_card
            + e_slumbering * cost_zero_or_x
            + e_tezcatara * (cost_zero_or_x * (1.0 - is_atk))
            + e_souls_power * (1.0 - is_exhaust)
            + e_steady * ((retain_covered > 0.5) | (is_ethereal > 0.5)).float()
            + e_royally * (is_innate * retain_covered)
            + e_momentum * ((is_exhaust > 0.5) | (no_dmg_atk > 0.5)).float()
            + e_inky * is_non_enemy_tgt
            + (e_sharp + e_vigorous + e_instinct + e_corrupted) * no_dmg_atk
            + e_nimble * (1.0 - has_blk)
            + e_imbued * ((is_skl < 0.5) | (is_x > 0.5) | (is_unplay > 0.5)).float()
            + e_slither * ((is_x > 0.5) | (is_unplay > 0.5)).float()
            + e_goopy * (1.0 - is_defend_tag)
        ).clamp(0.0, 1.0)

        cost_reduce_wasted = ((e_slumbering + e_tezcatara) * cost_zero_or_x).clamp(0.0, 1.0)

        royally_partial = e_royally * (is_innate + retain_covered - 2.0 * is_innate * retain_covered)
        tez_partial = e_tezcatara * ((cost_zero_or_x > 0.5) | (is_atk < 0.5)).float() * (1.0 - wasted_enchant)
        rep_on_oneshot = (e_adroit + e_nimble + e_sharp + e_inky) * one_shot_card * (1.0 - wasted_enchant)
        imbued_on_innate = e_imbued * is_innate * (1.0 - wasted_enchant)
        partial_waste = (royally_partial + tez_partial + rep_on_oneshot + imbued_on_innate).clamp(0.0, 1.0)

        corrupted_bad = e_corrupted * is_atk * torch.where(
            total_dmg <= 6.0,
            torch.ones_like(total_dmg),
            torch.where((total_dmg <= 10.0) & (is_0cost > 0.5), 0.6, 0.0),
        )
        negative_synergy = (
            e_slither * (is_0cost * 1.0 + is_1cost * 0.5)
            + corrupted_bad
            + e_perfect_fit * is_trash * 1.0
            + e_royally * is_trash * 1.0
            + e_steady * is_trash * 0.75
            + e_tezcatara * is_trash * 0.85
            + e_clone * is_trash * 1.0
            + e_souls_power * is_trash * 1.0
            + e_imbued * is_trash * 0.75
            + e_glam * is_trash * 0.6
        ).clamp(0.0, 1.0)

        slither_ev_delta = e_slither * ((eff_cost - 1.5) / 1.5).clamp(-1.0, 1.0) * (1.0 - is_x) * (1.0 - is_unplay)

        cost_norm3 = (eff_cost / 3.0).clamp(0.0, 1.0) * (1.0 - is_x) * (1.0 - is_unplay)
        slumber_hold = torch.where(retain_covered > 0.5, 1.0, 0.6)
        cost_reduce_synergy = (
            e_slither * ((eff_cost - 1.5) / 1.5).clamp(0.0, 1.0) * (1.0 - is_x) * (1.0 - is_unplay)
            + e_tezcatara * cost_norm3
            + e_slumbering * cost_norm3 * slumber_hold
            + e_imbued * is_skl * cost_norm3
        ).clamp(0.0, 1.0)

        add_dmg_ok = (ep_m[:, _EP_ADDITIVE_DMG] * is_atk * (1.0 - e_momentum * is_exhaust)).clamp(0.0, 1.0)
        multi_hit_additive = (
            add_dmg_ok * (((eff_hits - 1.0) / 2.0).clamp(0.0, 1.0) + 0.35 * is_aoe)
        ).clamp(0.0, 1.0)
        bonus_per_hit = torch.where(e_tezcatara > 0.5, 3.0, amt_m)
        aoe_mult = torch.where(is_aoe > 0.5, 1.5, 1.0)
        additive_dmg_gain = (add_dmg_ok * bonus_per_hit * eff_hits * aoe_mult / 24.0).clamp(0.0, 1.0)

        mult_coeff = e_instinct * 1.0 + e_corrupted * 0.5
        mult_dmg_gain = (mult_coeff * is_atk * total_dmg * aoe_mult / 30.0).clamp(0.0, 1.0)

        cheap_freq = torch.where(
            is_0cost > 0.5, 1.0,
            torch.where(is_1cost > 0.5, 0.72, torch.where(is_2plus > 0.5, 0.35, 0.25)),
        )
        rep_trash_scale = torch.where(
            (e_spiral + e_goopy) > 0.5,
            1.0,
            torch.where(is_trash > 0.5, 0.45, 1.0),
        )
        repeatable_play = (
            ep_m[:, _EP_REPEATED_PLAY_SCALES] * (1.0 - one_shot_card) * (1.0 - wasted_enchant) * cheap_freq * rep_trash_scale
        ).clamp(0.0, 1.0)

        cycle_perfect_fit = (
            e_perfect_fit
            * (1.0 - one_shot_card)
            * (1.0 - is_trash)
            * (1.0 - is_unplay)
            * (0.45 + 0.40 * qual_base + 0.15 * (eff_draw > 0.0).float())
        ).clamp(0.0, 1.0)

        exhaust_souls_power = (
            e_souls_power
            * is_exhaust
            * (1.0 - is_trash)
            * (0.45 + 0.40 * qual_base + 0.15 * cheap_freq)
        ).clamp(0.0, 1.0)

        retain_steady = (
            (e_steady + e_royally)
            * (1.0 - retain_covered)
            * (1.0 - is_ethereal)
            * (1.0 - is_trash)
            * (0.35 + 0.30 * qual_base + 0.20 * has_blk + 0.15 * ((is_2plus > 0.5) | (is_aoe > 0.5)).float())
        ).clamp(0.0, 1.0)

        innate_royally = (
            e_royally
            * (1.0 - is_innate)
            * (1.0 - is_trash)
            * (0.40 + 0.40 * qual_base + 0.20 * ((eff_draw > 0.0) | (is_aoe > 0.5) | (is_0cost > 0.5)).float())
        ).clamp(0.0, 1.0)

        glam_syn = e_glam * (1.0 - is_trash) * (0.35 + 0.35 * qual_base + 0.30 * cost_norm3)
        res_syn = (e_sown + e_swift) * (1.0 - is_trash) * (
            0.35 + 0.35 * cheap_freq + 0.15 * is_innate + 0.15 * ((is_pwr > 0.5) | (qual_base >= 0.65)).float()
        )
        vig_syn = e_vigorous * is_atk * (1.0 - wasted_enchant) * (
            0.25 + 0.35 * multi_hit_additive + 0.20 * is_innate + 0.20 * ((is_exhaust > 0.5) | (is_aoe > 0.5)).float()
        )
        once_per_combat = (glam_syn + res_syn + vig_syn).clamp(0.0, 1.0)

        imbued_t1_free = (
            e_imbued
            * is_skl
            * (1.0 - is_x)
            * (1.0 - is_unplay)
            * (1.0 - is_trash)
            * (0.30 + 0.45 * cost_norm3 + 0.25 * qual_base)
            * torch.where(is_innate > 0.5, 0.75, 1.0)
        ).clamp(0.0, 1.0)

        inky_aoe_target = (
            e_inky
            * (1.0 - is_non_enemy_tgt)
            * torch.where(is_aoe > 0.5, 1.0, 0.45 + 0.35 * cheap_freq)
        ).clamp(0.0, 1.0)

        clone_syn = e_clone * (1.0 - is_trash) * (0.35 + 0.45 * qual_base + 0.20 * is_upgraded)
        spiral_syn = e_spiral * is_basic * (0.45 + 0.55 * is_upgraded)
        goopy_syn = e_goopy * is_defend_tag * (0.50 + 0.50 * is_upgraded)
        clone_spiral_qual = (clone_syn + spiral_syn + goopy_syn).clamp(0.0, 1.0)

        pos_max = torch.maximum(
            torch.maximum(
                torch.maximum(cost_reduce_synergy, multi_hit_additive),
                torch.maximum(additive_dmg_gain, mult_dmg_gain),
            ),
            torch.maximum(
                torch.maximum(
                    torch.maximum(repeatable_play, cycle_perfect_fit),
                    torch.maximum(exhaust_souls_power, retain_steady),
                ),
                torch.maximum(
                    torch.maximum(innate_royally, once_per_combat),
                    torch.maximum(
                        torch.maximum(imbued_t1_free, inky_aoe_target),
                        clone_spiral_qual,
                    ),
                ),
            ),
        )
        net_score = (
            pos_max
            - 1.20 * wasted_enchant
            - 0.90 * negative_synergy
            - 0.35 * partial_waste
            + 0.20 * slither_ev_delta
        ).clamp(-1.0, 1.0) * cf

        # Fused per-frame choice stats (spread-sink)
        ch_b_dst = torch.where(c_in_choice, f_id, sink_b)
        ch_b_vals = torch.stack(
            [cf, net_score, wasted_enchant * cf, negative_synergy * cf],
            dim=1,
        )
        ch_b_sum = torch.zeros((B + p_sink, 4), device=dev, dtype=torch.float32).index_add(
            0, ch_b_dst, ch_b_vals
        )[:B]
        choice_cnt_b = ch_b_sum[:, 0].clamp_min(1.0)
        mean_score_b = ch_b_sum[:, 1] / choice_cnt_b
        frac_wasted_b = (ch_b_sum[:, 2] / choice_cnt_b) * active_bf
        frac_neg_b = (ch_b_sum[:, 3] / choice_cnt_b) * active_bf

        max_score_b = torch.full((B + p_sink,), -2.0, device=dev, dtype=torch.float32).scatter_reduce(
            0, ch_b_dst, torch.where(c_in_choice, net_score, -2.0),
            reduce="amax", include_self=True,
        )[:B]
        min_score_b = torch.full((B + p_sink,), 2.0, device=dev, dtype=torch.float32).scatter_reduce(
            0, ch_b_dst, torch.where(c_in_choice, net_score, 2.0),
            reduce="amin", include_self=True,
        )[:B]
        max_pos_b = torch.zeros(B + p_sink, device=dev, dtype=torch.float32).scatter_reduce(
            0, ch_b_dst, torch.where(c_in_choice, pos_max, 0.0),
            reduce="amax", include_self=True,
        )[:B] * active_bf

        cand_rel_score = ((net_score - mean_score_b[f_id]) * cf).clamp(-2.0, 2.0)
        cand_is_best = (c_in_choice & (net_score >= max_score_b[f_id] - 1e-4)).float()
        cand_is_worst = (c_in_choice & (net_score <= min_score_b[f_id] + 1e-4)).float()
        n_choice_norm_b = (choice_cnt_b / 20.0).clamp(0.0, 2.0) * active_bf

        # ---- 6. Assemble Branch 1 (Decision/Global numeric tensor: (B, 32)) ----
        dec_scalars_b = torch.stack(
            [
                (sel_eamt_bf / 8.0).clamp(0.0, 2.0),
                (sel_min_b / 5.0).clamp(0.0, 2.0),
                (sel_max_b / 5.0).clamp(0.0, 2.0),
                (sel_cnt_b / 5.0).clamp(0.0, 2.0),
                (sel_rem_b / 5.0).clamp(0.0, 2.0),
                has_pyr_b * active_bf,
                frac_wasted_b,
                frac_neg_b,
                max_pos_b,
                n_choice_norm_b,
            ],
            dim=1,
        )  # (B, 10)
        dec_num_b = torch.cat([ench_props_b, dec_scalars_b], dim=1) * active_bf.unsqueeze(1)  # (B, 32)

        # ---- 7. Assemble Branch 2 (Zone.CHOICE numeric tensor: (M, 69)) ----
        card_feats_m = torch.stack(
            [
                is_atk,
                is_skl,
                is_pwr,
                is_status,
                is_curse,
                (eff_cost / 3.0).clamp(0.0, 2.0),
                is_0cost,
                is_1cost,
                is_2plus,
                is_3plus,
                is_x,
                is_upgraded,
                (eff_dmg / 20.0).clamp(0.0, 3.0),
                (eff_blk / 20.0).clamp(0.0, 3.0),
                (eff_hits / 4.0).clamp(0.0, 2.0),
                (eff_draw / 3.0).clamp(0.0, 2.0),
                is_exhaust,
                is_retain,
                is_innate,
                is_ethereal,
                is_trash,
                qual_base,
                is_aoe,
                already_sel,
            ],
            dim=1,
        )  # (M, 24)

        compat_m = torch.stack(
            [
                wasted_enchant,
                partial_waste,
                negative_synergy,
                cost_reduce_wasted,
                cost_reduce_synergy,
                slither_ev_delta,
                multi_hit_additive,
                additive_dmg_gain,
                mult_dmg_gain,
                repeatable_play,
                cycle_perfect_fit,
                exhaust_souls_power,
                retain_steady,
                innate_royally,
                once_per_combat,
                imbued_t1_free,
                inky_aoe_target,
                clone_spiral_qual,
                net_score,
                cand_rel_score,
                cand_is_best,
                cand_is_worst,
            ],
            dim=1,
        )  # (M, 22)

        choice_num_m = torch.cat(
            [ep_m, (sel_eamt_bf[f_id] / 8.0).clamp(0.0, 2.0).unsqueeze(1), card_feats_m, compat_m],
            dim=1,
        ) * cf.unsqueeze(1)  # (M, 69)

        if pre_ln_choice:
            # Parameterless LayerNorm(69, elementwise_affine=False) applied in no_grad on M rows
            # (strictly identical to applying self.choice_ln after scattering onto BT since LN(0) == 0).
            choice_num_m = F.layer_norm(choice_num_m.to(dtype), (ES_CHOICE_NUM_DIM,)).float() * cf.unsqueeze(1)

        # ---- 8. Scatter Zone.CHOICE onto (BT, ...) with 256-way spread sink ----
        ch_bt_dst = torch.where(c_in_choice, tok_dst, sink_bt_rows)
        choice_eid_bt = torch.zeros(BT + p_sink, device=dev, dtype=torch.long).index_add(
            0, ch_bt_dst, torch.where(c_in_choice, eid_m, 0)
        )[:BT]
        choice_num_bt = torch.zeros((BT + p_sink, ES_CHOICE_NUM_DIM), device=dev, dtype=torch.float32).index_add(
            0, ch_bt_dst, choice_num_m
        )[:BT].to(dtype)
        choice_mask_bt = torch.zeros(BT + p_sink, device=dev, dtype=torch.float32).index_add(
            0, ch_bt_dst, cf
        )[:BT].to(dtype)

        return (
            sel_eid_b,
            dec_num_b.to(dtype),
            active_bf.to(dtype),
            dec_tok_idx,
            glob_tok_idx,
            choice_eid_bt,
            choice_num_bt,
            choice_mask_bt,
        )

    @torch.no_grad()
    def extract_features(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Extract static-padded ``DECK_ENCHANT`` decision and ``Zone.CHOICE`` compatibility tensors.

        Returns:
          ``(dec_eid_b, dec_num_b, active_b, dec_tok_idx, glob_tok_idx,
             choice_eid_bt, choice_num_bt, choice_mask_bt)``
        """
        return self._extract_core(types, raw, rel, dest, B, T, dtype, pre_ln_choice=False)

    @torch.no_grad()
    def extract_features_fast(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Fast extraction with pre-applied parameterless ``choice_ln`` under ``torch.no_grad()``."""
        return self._extract_core(types, raw, rel, dest, B, T, dtype, pre_ln_choice=True)

    def apply_post_kid_tok_sparse(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Fast sparse-output ``EnchantSelectV1`` residual application (zero ``(BT+1, d)`` allocations for Branch 1).

        Returns:
          - ``P_tok_updated`` (``(BT, d)``)
          - ``es1_glob_idx`` (``(B,)`` long): spread-safe token indices for post-trunk ``Ent.GLOBAL`` delta
          - ``es1_glob_delta`` (``(B, d)``): post-trunk ``Ent.GLOBAL`` delta (exact 0 on inactive frames)
          - ``es1_card_logit_tok`` (``(BT,)`` float32): per-card direct ``SELECT_CARD`` logit delta
        """
        dtype = self.dec_in.weight.dtype
        if pre_feats is not None:
            (
                dec_eid_b, dec_num_b, active_b, dec_tok_idx, glob_tok_idx,
                choice_eid_bt, choice_ln_bt, choice_mask_bt,
            ) = pre_feats
        else:
            (
                dec_eid_b, dec_num_b, active_b, dec_tok_idx, glob_tok_idx,
                choice_eid_bt, choice_ln_bt, choice_mask_bt,
            ) = self.extract_features_fast(types, raw, rel, dest, B, T, dtype)

        out_dt = P_tok.dtype
        BT = B * T
        bt_max = max(BT - 1, 0)
        dev = P_tok.device

        # Branch 1: Ent.DECISION (pre-trunk) + Ent.GLOBAL (post-trunk) — purely (B, d), zero (BT, d) alloc!
        dec_emb = self.ench_emb(dec_eid_b).to(dtype)
        dec_x = torch.cat([dec_emb, self.dec_ln(dec_num_b)], dim=1)
        h_dec = F.gelu(self.dec_in(dec_x), approximate="tanh")
        h_dec_m = h_dec * active_b.to(h_dec.dtype).unsqueeze(-1)
        d_dec_b = self.dec_tok_out(h_dec_m).to(out_dt)
        d_glob_b = self.glob_post_out(h_dec_m).to(out_dt)

        is_act_b = active_b > 0.5
        spread_b = (torch.arange(B, device=dev, dtype=torch.long) * T + max(T - 1, 0)).clamp(0, bt_max)
        dec_idx = torch.where(is_act_b, dec_tok_idx.clamp(0, bt_max), spread_b)
        glob_idx = torch.where(is_act_b, glob_tok_idx.clamp(0, bt_max), spread_b)

        # Branch 2: Zone.CHOICE candidate token + direct SELECT_CARD scalar logit
        # Masking h_ch BEFORE bias-free output projections avoids saving (BT, d) mask products in backward!
        ch_emb = self.ench_emb(choice_eid_bt).to(dtype)
        ch_x = torch.cat([ch_emb, choice_ln_bt], dim=1)
        h_ch = F.gelu(self.choice_in(ch_x), approximate="tanh")
        h_ch_m = h_ch * choice_mask_bt.to(h_ch.dtype).unsqueeze(-1)
        d_ch_tok = self.choice_tok_out(h_ch_m).to(out_dt)
        d_ch_logit = self.choice_logit_out(h_ch_m).squeeze(-1).float()

        P_tok_out = (P_tok + d_ch_tok).index_add(0, dec_idx, d_dec_b)
        return P_tok_out, glob_idx, d_glob_b, d_ch_logit

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Legacy dense 3-tuple API (returns ``(P_tok_updated, es1_glob_post_tok (BT, d), es1_card_logit_tok)``)."""
        dtype = self.dec_in.weight.dtype
        if pre_feats is not None:
            (
                dec_eid_b, dec_num_b, active_b, dec_tok_idx, glob_tok_idx,
                choice_eid_bt, choice_num_bt, choice_mask_bt,
            ) = pre_feats
            choice_ln_bt = self.choice_ln(choice_num_bt)
            pre_fast = (
                dec_eid_b, dec_num_b, active_b, dec_tok_idx, glob_tok_idx,
                choice_eid_bt, choice_ln_bt, choice_mask_bt,
            )
        else:
            pre_fast = None
        P_tok_out, glob_idx, d_glob_b, d_ch_logit = self.apply_post_kid_tok_sparse(
            P_tok, types, raw, rel, dest, B, T, pre_feats=pre_fast
        )
        BT = B * T
        d_glob_post = P_tok.new_zeros((BT, self.d_model)).index_add(0, glob_idx, d_glob_b)
        return P_tok_out, d_glob_post, d_ch_logit
