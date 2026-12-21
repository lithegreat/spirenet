"""Zero-initialized pure-Python Draw-Top & Selection-Polarity v1 module (``model.draw_top_select_v1``).

Fixes BOTH forensic blind spots verified in ``fool_topdeck_forensic.md`` across ALL 6 characters
(Fool, Defect, Silent, Ironclad, Regent, Necrobinder) with ZERO C#/Host/Protocol/Tokenizer changes
(``Calc6r4`` ``rf=134216475`` already emits ``Zone.DRAW, CardCol.POS = 0 / 1`` and ``G.PROMPT_KEY``):

1. **Known Top-of-Draw-Pile Blindspot (``Zone.DRAW, CardCol.POS == 0 / 1``)**:
   - Extracts exact public features for known ``POS == 0`` (26 dims + presence) and ``POS == 1`` (8 dims
     + presence) cards in ``Zone.DRAW``:
     - Card Type one-hot (``Attack``, ``Skill``, ``Power``, ``Status``, ``Curse``)
     - Energy Cost (normalized, ``is_0cost``, ``is_playable_with_cur_energy``)
     - Effective Damage / Block / Draw / Upgrade / ``is_tarot`` / ``is_wah`` / ``is_cho`` / ``is_ki`` /
       ``is_shoot`` / ``is_orb_card`` / ``is_exhaust`` / ``is_retain`` / ``is_innate`` / ``is_sly`` /
       ``is_ethereal_or_turn_end`` / ``is_trash`` / rarity & quality proxy
     - Cross-interactions: ``has_draw_card_in_hand``, ``has_playable_melody_in_hand``,
       ``has_lost_lute_or_motif_or_auto_top``, ``has_lost_lute_power``, ``known_top0_is_trash``,
       ``known_top0_beats_avg_draw``, ``known_top0_auto_play_value``, ``known_top0_draw_now_value``,
       ``has_zero_energy_left``, ``draw_pile_size_norm``
   - Highlights the ``POS == 0 / 1`` ``Zone.DRAW`` tokens directly in ``P_tok`` (12-dim beacon) AND
     injects the full 52-dim global summary into BOTH pre-transformer ``P_tok[GLOBAL]`` and
     post-transformer ``h[GLOBAL]`` (directly modulating Value, Aux, and Turn-Policy ``act_ctx``).

2. **``Zone.CHOICE + pile=Hand`` Negative Polarity Collapse (``THINKING_AHEAD``, ``GLIMMER``, ``PHOTON_CUT``, etc.)**:
   - Dynamically classifies ALL 60 ``prompt_key`` entries in ``vocab.json`` (by exact string name,
     NEVER hardcoded raw vocab IDs, plus ``CardSelectSub`` fallback for ``<PAD>/<UNK>``) into:
     - ``is_positive_select`` (41 keys: keep/put-on-top/fetch/upgrade/enchant/copy/retain/replay/free)
     - ``is_negative_select`` (12 keys: discard/exhaust/remove/transform-bad)
     - ``is_neutral_or_other`` (7 keys: pad/unk/retired/unused/context-dependent ``SCULPTING_STRIKE``)
     - Explicit ``is_put_on_draw_top`` (6 keys: ``THINKING_AHEAD``, ``GLIMMER``, ``PHOTON_CUT``,
       ``WAH_KI``, ``HEADBUTT``, ``COSMIC_INDIFFERENCE``), ``is_put_on_draw_top_from_hand`` (3 keys),
       ``is_discard_prompt`` (4 keys), and ``polarity_sign = is_positive_select - is_negative_select``.
   - Feeds BOTH:
     a) **Global / Value + Turn-Policy residual** (``glob_in_out`` pre-transformer + ``glob_post_out``
        post-transformer on ``Ent.GLOBAL``, zero-init ``bias=False``), AND
     b) **Per-Card Action / Choice Token + Direct Logit residual** on EVERY ``Zone.CHOICE`` (54 dims)
        and ``Zone.HAND`` (42 dims) candidate token combining candidate stats, selection polarity,
        ``is_put_on_draw_top``, ``cur_energy == 0``, ``is_playable_now``, relative choice quality,
        signed polarity interactions, and ``known_top0`` features via zero-init ``choice_tok_out`` /
        ``hand_tok_out`` (``d_model``) AND direct zero-init ``choice_logit_out`` / ``hand_logit_out``
        (scalar logit residual gathered onto ``SELECT_CARD`` / ``PLAY_CARD`` actions via ``R[a0:N, 0]``).

All 7 output projections are bias-free and initialized to exact ``0.0`` -> exact ``0.000e+00`` Step-0
preservation in fp32 & bf16. All operations use static padded tensor shapes (ZERO ``.item()``, ZERO
host syncs, ZERO Python loops in forward/extraction, ZERO hardcoded vocab IDs) so forward/backward run
identically under eager CPU/CUDA, ``torch.compile(fullgraph=True, dynamic=True)``, ``CompiledSpireNet``,
and CUDA graphs.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .fool_mech import (
    F_IS_SADNESS,
    F_TAROT,
    F_TRUE_CHO,
    F_TRUE_KI,
    F_TRUE_SHOOT,
    F_TRUE_WAH,
    TAROT_CARDS,
    parse_fool_card_mech,
)
from .pile_forecast_v1 import _DRAW_CARD_RE, _FALLBACK_DRAW_CARDS
from .schema import (
    CardCol,
    CardSelectSub,
    CostFlag,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    ItemZone,
    Kind,
    PotionCol,
    PotionFlag,
    PowerCol,
    SeatCol,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

DRAW_TOP_SELECT_V1_INIT_SEED = 0x44545331  # "DTS1"
_DTS_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention)

# Per-card shared feature width (26 dims)
DTS_CARD_VEC_DIM = 26

# Branch input / hidden dimensions
DTS_GLOB_DIM = 52
DTS_GLOB_HIDDEN = 64

DTS_DRAW_DIM = 12
DTS_DRAW_HIDDEN = 32

DTS_CHOICE_DIM = 54
DTS_CHOICE_HIDDEN = 64

DTS_HAND_DIM = 42
DTS_HAND_HIDDEN = 64

# --------------------------------------------------------------------------- verified prompt_key taxonomy (60/60 audited)
# Every entry verified against v0.114.0 vocab.json + fair-localization-eng.json + catalog.json + sts2.dll.

# Put-on-top-of-draw-pile from HAND (3 keys -> positive_select=1, is_put_on_draw_top=1, from_hand=1)
PROMPT_KEYS_PUT_ON_DRAW_TOP_FROM_HAND: frozenset[str] = frozenset({
    "cards/THINKING_AHEAD.selectionScreenPrompt",
    "cards/GLIMMER.selectionScreenPrompt",
    "cards/PHOTON_CUT.selectionScreenPrompt",
})

# Put-on-top-of-draw-pile from DISCARD (3 keys -> positive_select=1, is_put_on_draw_top=1, from_hand=0)
PROMPT_KEYS_PUT_ON_DRAW_TOP_FROM_DISCARD: frozenset[str] = frozenset({
    "cards/WAH_KI.selectionScreenPrompt",
    "cards/HEADBUTT.selectionScreenPrompt",
    "cards/COSMIC_INDIFFERENCE.selectionScreenPrompt",
})

PROMPT_KEYS_PUT_ON_DRAW_TOP: frozenset[str] = (
    PROMPT_KEYS_PUT_ON_DRAW_TOP_FROM_HAND | PROMPT_KEYS_PUT_ON_DRAW_TOP_FROM_DISCARD
)

# All 41 positive_select prompt keys (keep/put-on-top/fetch/upgrade/enchant/copy/retain/sly/replay/free/add)
PROMPT_KEYS_POSITIVE: frozenset[str] = PROMPT_KEYS_PUT_ON_DRAW_TOP | frozenset({
    # Hand/Deck buffs, upgrades, enchant, copy, retain, sly, replay, free, play
    "card_selection/TO_ENCHANT",
    "card_selection/TO_UPGRADE",
    "cards/DECISIONS_DECISIONS.selectionScreenPrompt",
    "cards/DUAL_WIELD.selectionScreenPrompt",
    "cards/HAND_TRICK.selectionScreenPrompt",
    "cards/HEIRLOOM_HAMMER.selectionScreenPrompt",
    "cards/NIGHTMARE.selectionScreenPrompt",
    "cards/SNAP.selectionScreenPrompt",
    "cards/TRANSFIGURE.selectionScreenPrompt",
    "potions/TOUCH_OF_INSANITY.selectionScreenPrompt",
    "gameplay_ui/CHOOSE_CARD_UPGRADE_HEADER",
    # Fetch from Draw/Discard pile to Hand
    "cards/DREDGE.selectionScreenPrompt",
    "cards/GRAVEBLAST.selectionScreenPrompt",
    "cards/HOLOGRAM.selectionScreenPrompt",
    "cards/KI_CHANT.selectionScreenPrompt",
    "cards/LOCKED_IN.selectionScreenPrompt",
    "cards/NEOWS_FURY.selectionScreenPrompt",
    "cards/SECRET_TECHNIQUE.selectionScreenPrompt",
    "cards/SECRET_WEAPON.selectionScreenPrompt",
    "cards/SEEKER_STRIKE.selectionScreenPrompt",
    "cards/TUTOR.selectionScreenPrompt",
    "cards/WISH.selectionScreenPrompt",
    "potions/DROPLET_OF_PRECOGNITION.selectionScreenPrompt",
    "potions/LIQUID_MEMORIES.selectionScreenPrompt",
    "powers/FOREGONE_CONCLUSION_POWER.selectionScreenPrompt",
    "powers/STRATAGEM_POWER.selectionScreenPrompt",
    # Choose/Copy/Add cards to Hand or Deck, combat reward upgrade
    "ascension/BLITZ.NEOW.selectionScreenPrompt",
    "events/BRAIN_LEECH.pages.SHARE_KNOWLEDGE.selectionScreenPrompt",
    "events/ROOM_FULL_OF_CHEESE.pages.GORGE.selectionScreenPrompt",
    "gameplay_ui/COMBAT_REWARD_CARD_UPGRADE.selectionScreenPrompt",
    "modifiers/SEALED_DECK.selectionPrompt",
    "relics/CHOICES_PARADOX.selectionScreenPrompt",
    "relics/DOLLYS_MIRROR.selectionScreenPrompt",
    "relics/SEA_GLASS.selectionScreenPrompt",
    "gameplay_ui/CHOOSE_CARD_HEADER",
})

# Discard / replace prompts (subset of negative_select; important for Silent Sly synergy)
PROMPT_KEYS_DISCARD: frozenset[str] = frozenset({
    "card_selection/TO_DISCARD",
    "cards/MOCK_SKILL_CARD.discardSelectionPrompt",
    "potions/GAMBLERS_BREW.selectionScreenPrompt",
    "relics/GAMBLING_CHIP.selectionScreenPrompt",
})

# All 12 negative_select prompt keys (discard/exhaust/remove/transform-bad)
PROMPT_KEYS_NEGATIVE: frozenset[str] = PROMPT_KEYS_DISCARD | frozenset({
    "card_selection/TO_EXHAUST",
    "card_selection/TO_REMOVE",
    "card_selection/TO_TRANSFORM",
    "cards/GUARDS.selectionScreenPrompt",
    "cards/PURITY.selectionScreenPrompt",
    "gameplay_ui/COMBAT_REWARD_CARD_REMOVAL.selectionScreenPrompt",
    "potions/ASHWATER.selectionScreenPrompt",
    "relics/CLAWS.selectionScreenPrompt",
})

# Explicitly audited 7 neutral_or_other prompt keys (pad/unk/retired/unused/dual-purpose)
PROMPT_KEYS_NEUTRAL: frozenset[str] = frozenset({
    "<PAD>",
    "<UNK>",
    "card_selection/TO_ABSORB",
    "card_selection/VIEW_UPGRADES",
    "cards/ARROW_STAB.selectionScreenPrompt",
    "cards/RECALL.selectionScreenPrompt",
    "cards/SCULPTING_STRIKE.selectionScreenPrompt",
})

# Prompt table columns
_PK_POS = 0
_PK_NEG = 1
_PK_NEU = 2
_PK_PUT_TOP = 3
_PK_PUT_TOP_HAND = 4
_PK_DISCARD = 5
_N_PROMPT_COLS = 6

# Keyword bit positions in CardCol.KEYWORD_BITS: bit (k-1) = CardKeyword k, k = 1..7
_KW_BIT_EXHAUST = 1 << 0
_KW_BIT_ETHEREAL = 1 << 1
_KW_BIT_INNATE = 1 << 2
_KW_BIT_UNPLAYABLE = 1 << 3
_KW_BIT_RETAIN = 1 << 4
_KW_BIT_SLY = 1 << 5

# Static card lookup table columns
_SC_IS_ATK = 0
_SC_IS_SKL = 1
_SC_IS_PWR = 2
_SC_IS_STATUS = 3
_SC_IS_CURSE = 4
_SC_IS_BASIC = 5
_SC_IS_TRASH = 6
_SC_IS_UNCOMMON = 7
_SC_IS_RARE_ANCIENT = 8
_SC_BASE_DMG_U0 = 9
_SC_BASE_DMG_U1 = 10
_SC_BASE_BLK_U0 = 11
_SC_BASE_BLK_U1 = 12
_SC_BASE_HITS_U0 = 13
_SC_BASE_HITS_U1 = 14
_SC_BASE_DRAW_U0 = 15
_SC_BASE_DRAW_U1 = 16
_SC_IS_DRAW_CARD = 17
_SC_IS_TAROT = 18
_SC_IS_WAH = 19
_SC_IS_CHO = 20
_SC_IS_KI = 21
_SC_IS_SHOOT = 22
_SC_IS_ORB_CARD = 23
_SC_IS_EXHAUST_U0 = 24
_SC_IS_EXHAUST_U1 = 25
_SC_IS_RETAIN_U0 = 26
_SC_IS_RETAIN_U1 = 27
_SC_IS_INNATE_U0 = 28
_SC_IS_INNATE_U1 = 29
_SC_IS_SLY_U0 = 30
_SC_IS_SLY_U1 = 31
_SC_IS_ETHEREAL_OR_TE = 32
_SC_IS_UNPLAYABLE = 33
_SC_IS_TOPDECK_PLAY = 34
_SC_IS_AUTO_TOP_PLAY = 35
_SC_IS_AUTO_TOP_SELF = 36
_SC_QUALITY_BASE = 37
_N_STATIC_CARD_COLS = 38

_ORB_CARD_RE = re.compile(r"\b(?:channel|evoke|orb\s+slots?|orbs?)\b", re.IGNORECASE)

# Cards whose play puts/interacts directly with top of draw pile
_TOPDECK_PLAY_CARDS: frozenset[str] = frozenset({
    "THINKING_AHEAD",
    "GLIMMER",
    "PHOTON_CUT",
    "WAH_KI",
    "HEADBUTT",
    "COSMIC_INDIFFERENCE",
    "REBOUND",
    "NOSTALGIA",
    "SHINING_STRIKE",
    "KI_CHANT",
    "ESCAPE_PLAN",
    "HAVOC",
    "CASCADE",
})
# Cards in hand that auto-play the top card(s) of the draw pile immediately
_AUTO_TOP_PLAY_CARDS: frozenset[str] = frozenset({
    "HAVOC",
    "CASCADE",
})
# Cards that auto-play themselves at end of turn if sitting on top of the draw pile
_AUTO_TOP_SELF_CARDS: frozenset[str] = frozenset({
    "I_AM_INVINCIBLE",
})


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _lookup_id(vocab: Vocab | None, cat: str, *names: str) -> int:
    """Safe vocab ID lookup returning ``0`` (PAD, never matched) when absent."""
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


def build_prompt_polarity_table(vocab: Vocab | None, n_prompt_rows: int) -> np.ndarray:
    """Build deterministic ``(n_prompt_rows, _N_PROMPT_COLS)`` float32 prompt polarity lookup table."""
    tbl = np.zeros((n_prompt_rows, _N_PROMPT_COLS), dtype=np.float32)
    if vocab is None or "prompt_key" not in vocab.categories:
        return tbl
    entries = vocab["prompt_key"].entries
    for idx, nm in enumerate(entries):
        if idx >= n_prompt_rows:
            break
        row = tbl[idx]
        if nm in PROMPT_KEYS_POSITIVE:
            row[_PK_POS] = 1.0
        elif nm in PROMPT_KEYS_NEGATIVE:
            row[_PK_NEG] = 1.0
        else:
            row[_PK_NEU] = 1.0
        if nm in PROMPT_KEYS_PUT_ON_DRAW_TOP:
            row[_PK_PUT_TOP] = 1.0
        if nm in PROMPT_KEYS_PUT_ON_DRAW_TOP_FROM_HAND:
            row[_PK_PUT_TOP_HAND] = 1.0
        if nm in PROMPT_KEYS_DISCARD:
            row[_PK_DISCARD] = 1.0
    return tbl


def build_draw_top_select_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build deterministic ``(n_card_rows, _N_STATIC_CARD_COLS)`` float32 all-character card table."""
    tbl = np.zeros((n_card_rows, _N_STATIC_CARD_COLS), dtype=np.float32)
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
        tags = {str(t) for t in (rec0.get("tags") or ())}
        kws0 = {str(k) for k in (rec0.get("keywords") or ())}
        kws1 = {str(k) for k in (rec1.get("keywords") or ())}
        txt0 = str(rec0.get("text") or "")
        tl0 = txt0.lower()
        vns0 = set((rec0.get("vars") or {}).keys()) if isinstance(rec0.get("vars"), Mapping) else set()

        row = tbl[idx]
        if ctype == "Attack":
            row[_SC_IS_ATK] = 1.0
        elif ctype == "Skill":
            row[_SC_IS_SKL] = 1.0
        elif ctype == "Power":
            row[_SC_IS_PWR] = 1.0
        elif ctype == "Status":
            row[_SC_IS_STATUS] = 1.0
        elif ctype == "Curse":
            row[_SC_IS_CURSE] = 1.0

        is_basic = bool(rec0.get("is_basic_strike_or_defend"))
        if is_basic:
            row[_SC_IS_BASIC] = 1.0

        fvec = parse_fool_card_mech(nm, rec0)
        is_sadness = (nm == "SADNESS") or (fvec[F_IS_SADNESS] > 0.5)
        is_trash = is_basic or (ctype in ("Status", "Curse")) or is_sadness
        if is_trash:
            row[_SC_IS_TRASH] = 1.0

        if rarity in ("Uncommon", "Event"):
            row[_SC_IS_UNCOMMON] = 1.0
        if rarity in ("Rare", "Ancient"):
            row[_SC_IS_RARE_ANCIENT] = 1.0

        gains_blk = bool(rec0.get("gains_block")) or ("Block" in vns0) or ("CalculatedBlock" in vns0)
        row[_SC_BASE_DMG_U0] = _var_base(rec0, "Damage", "CalculatedDamage", "CalculationBase") if ctype == "Attack" else 0.0
        row[_SC_BASE_DMG_U1] = _var_base(rec1, "Damage", "CalculatedDamage", "CalculationBase") if ctype == "Attack" else 0.0
        row[_SC_BASE_BLK_U0] = _var_base(rec0, "Block", "CalculatedBlock", "CalculationBase") if gains_blk else 0.0
        row[_SC_BASE_BLK_U1] = _var_base(rec1, "Block", "CalculatedBlock", "CalculationBase") if gains_blk else 0.0
        row[_SC_BASE_HITS_U0] = max(1.0, _var_base(rec0, "HitCount", "CalculatedHits"))
        row[_SC_BASE_HITS_U1] = max(1.0, _var_base(rec1, "HitCount", "CalculatedHits"))

        # Immediate draw cards (all characters; excludes "whenever you draw", "cannot draw", "draw pile")
        is_draw = (
            (ctype in ("Attack", "Skill"))
            and (nm in _FALLBACK_DRAW_CARDS or bool(_DRAW_CARD_RE.search(tl0)))
            and ("another player" not in tl0)
        )
        if is_draw:
            row[_SC_IS_DRAW_CARD] = 1.0
            d0 = _var_base(rec0, "Cards")
            d1 = _var_base(rec1, "Cards")
            row[_SC_BASE_DRAW_U0] = d0 if d0 > 0.0 else 1.0
            row[_SC_BASE_DRAW_U1] = d1 if d1 > 0.0 else (d0 if d0 > 0.0 else 1.0)

        # Class / archetype tags
        is_tarot = (nm in TAROT_CARDS) or (nm == "MYTHIC_FORM") or (fvec[F_TAROT] > 0.5)
        if is_tarot:
            row[_SC_IS_TAROT] = 1.0
        if "Wah" in tags or fvec[F_TRUE_WAH] > 0.5:
            row[_SC_IS_WAH] = 1.0
        if "Cho" in tags or fvec[F_TRUE_CHO] > 0.5:
            row[_SC_IS_CHO] = 1.0
        if "Ki" in tags or fvec[F_TRUE_KI] > 0.5:
            row[_SC_IS_KI] = 1.0
        if "Shoot" in tags or fvec[F_TRUE_SHOOT] > 0.5:
            row[_SC_IS_SHOOT] = 1.0

        orb_evoke = str(rec0.get("orb_evoke_type") or "None")
        is_orb = (orb_evoke != "None") or bool(_ORB_CARD_RE.search(tl0))
        if is_orb:
            row[_SC_IS_ORB_CARD] = 1.0

        # Static keyword baselines (u0 and u1; live KEYWORD_BITS overrides/augments at runtime)
        if "Exhaust" in kws0:
            row[_SC_IS_EXHAUST_U0] = 1.0
        if "Exhaust" in kws1:
            row[_SC_IS_EXHAUST_U1] = 1.0
        if "Retain" in kws0:
            row[_SC_IS_RETAIN_U0] = 1.0
        if "Retain" in kws1:
            row[_SC_IS_RETAIN_U1] = 1.0
        if "Innate" in kws0:
            row[_SC_IS_INNATE_U0] = 1.0
        if "Innate" in kws1:
            row[_SC_IS_INNATE_U1] = 1.0
        if "Sly" in kws0:
            row[_SC_IS_SLY_U0] = 1.0
        if "Sly" in kws1:
            row[_SC_IS_SLY_U1] = 1.0
        if ("Ethereal" in kws0) or bool(rec0.get("has_turn_end_in_hand_effect")):
            row[_SC_IS_ETHEREAL_OR_TE] = 1.0
        if "Unplayable" in kws0 or ctype in ("Status", "Curse"):
            # Note: playable Status/Curse cards (e.g. Slimed) can have cost >= 0; keep Unplayable keyword exact.
            if "Unplayable" in kws0:
                row[_SC_IS_UNPLAYABLE] = 1.0

        if nm in _TOPDECK_PLAY_CARDS:
            row[_SC_IS_TOPDECK_PLAY] = 1.0
        if nm in _AUTO_TOP_PLAY_CARDS:
            row[_SC_IS_AUTO_TOP_PLAY] = 1.0
        if nm in _AUTO_TOP_SELF_CARDS:
            row[_SC_IS_AUTO_TOP_SELF] = 1.0

        # Bounded all-character card quality proxy in [-1.0, +1.8] (for relative top0 vs draw & choice ranking)
        if ctype in ("Curse", "Status") or is_sadness:
            q = -1.0
        elif is_basic:
            q = -0.5
        else:
            q = 0.35
            if rarity == "Uncommon":
                q += 0.25
            elif rarity == "Event":
                q += 0.20
            elif rarity in ("Rare", "Ancient"):
                q += 0.55
            if is_tarot:
                q += 0.45
            if ctype == "Power":
                q += 0.25
            if is_draw or is_orb or (row[_SC_IS_WAH] + row[_SC_IS_CHO] + row[_SC_IS_KI] > 0.5):
                q += 0.15
            ec = rec0.get("energy_cost", 1)
            if isinstance(ec, (int, float)) and ec >= 2:
                q += 0.10
        row[_SC_QUALITY_BASE] = float(np.clip(q, -1.0, 1.8))

    return tbl


class DrawTopAndSelectPolarityV1Module(nn.Module):
    """Zero-initialized pure-Python Draw-Top (``Zone.DRAW POS=0/1``) & Selection-Polarity specialist.

    Attached to :class:`~spire.model.SpireNet` when ``model.draw_top_select_v1 = True``.
    Works across all 6 characters with zero C#/Host/Protocol/Tokenizer changes.
    """

    _prompt_tbl: Tensor
    _card_tbl: Tensor

    zero_init_param_names: tuple[str, ...] = (
        "glob_in_out.weight",
        "glob_post_out.weight",
        "draw_tok_out.weight",
        "choice_tok_out.weight",
        "choice_logit_out.weight",
        "hand_tok_out.weight",
        "hand_logit_out.weight",
    )

    def __init__(
        self,
        layout: TokenLayout,
        d_model: int,
        catalog: Catalog | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self._n_prompt_rows = layout.regions["prompt_key"][1]
        self._n_card_rows = layout.regions["card"][1]
        vocab = None if catalog is None else catalog.vocab

        prompt_tbl = build_prompt_polarity_table(vocab, self._n_prompt_rows)
        self.register_buffer("_prompt_tbl", torch.from_numpy(prompt_tbl), persistent=False)

        card_tbl = build_draw_top_select_card_table(catalog, self._n_card_rows)
        self.register_buffer("_card_tbl", torch.from_numpy(card_tbl), persistent=False)

        # Dynamic vocab ID lookups (ZERO hardcoded raw vocab IDs!)
        self._id_pile_hand = _lookup_id(vocab, "enum:PileType", "Hand")

        self._id_pw_lost_lute = _lookup_id(vocab, "power", "LOST_LUTE_POWER")
        self._id_pw_motif = _lookup_id(vocab, "power", "MOTIF_POWER")
        self._id_pw_mayhem = _lookup_id(vocab, "power", "MAYHEM_POWER")

        self._id_pot_distilled_chaos = _lookup_id(vocab, "potion", "DISTILLED_CHAOS")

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
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)

        self._dec_prompt_key = layout.slot(Ent.DECISION, G.PROMPT_KEY)
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_en = layout.slot(Ent.SEAT, SeatCol.ENERGY)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._pot_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._pot_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._pot_pid = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._pot_flags = layout.slot(Ent.POTION, PotionCol.FLAGS)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_pos = layout.slot(Ent.CARD, CardCol.POS)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_ench = layout.slot(Ent.CARD, CardCol.ENCHANT_ID)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)
        self._c_unplay = layout.slot(Ent.CARD, CardCol.UNPLAYABLE_REASON)
        self._c_sel_cnt = layout.slot(Ent.CARD, CardCol.SEL_COUNT)
        self._c_pile = layout.derived_slot[Ent.CARD]["pile"]

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_base = layout.slot(Ent.VAR, VarCol.BASE)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        # ---- Branch 1: Global DrawTop + SelectPolarity (pre-trunk & post-trunk -> Value + Turn-Policy) ----
        self.glob_ln = nn.LayerNorm(DTS_GLOB_DIM, elementwise_affine=False)
        self.glob_in = nn.Linear(DTS_GLOB_DIM, DTS_GLOB_HIDDEN)
        self.glob_in_out = nn.Linear(DTS_GLOB_HIDDEN, d_model, bias=False)
        self.glob_post_out = nn.Linear(DTS_GLOB_HIDDEN, d_model, bias=False)

        # ---- Branch 1b: Zone.DRAW (POS == 0 / POS == 1) explicit token beacon ----
        self.draw_ln = nn.LayerNorm(DTS_DRAW_DIM, elementwise_affine=False)
        self.draw_in = nn.Linear(DTS_DRAW_DIM, DTS_DRAW_HIDDEN)
        self.draw_tok_out = nn.Linear(DTS_DRAW_HIDDEN, d_model, bias=False)

        # ---- Branch 2: Per-Card Zone.CHOICE Polarity + Topdeck (token residual + direct logit residual) ----
        self.choice_ln = nn.LayerNorm(DTS_CHOICE_DIM, elementwise_affine=False)
        self.choice_in = nn.Linear(DTS_CHOICE_DIM, DTS_CHOICE_HIDDEN)
        self.choice_tok_out = nn.Linear(DTS_CHOICE_HIDDEN, d_model, bias=False)
        self.choice_logit_out = nn.Linear(DTS_CHOICE_HIDDEN, 1, bias=False)

        # ---- Branch 3: Per-Card Zone.HAND Topdeck/E=0/Lute Action (token residual + direct logit residual) ----
        self.hand_ln = nn.LayerNorm(DTS_HAND_DIM, elementwise_affine=False)
        self.hand_in = nn.Linear(DTS_HAND_DIM, DTS_HAND_HIDDEN)
        self.hand_tok_out = nn.Linear(DTS_HAND_HIDDEN, d_model, bias=False)
        self.hand_logit_out = nn.Linear(DTS_HAND_HIDDEN, 1, bias=False)

        self.reset_deterministic(init_std)

    @torch.no_grad()
    def reset_deterministic(self, init_std: float = 0.02) -> None:
        """Device-agnostic deterministic init for hidden layers and exact ``0.0`` for all 7 output weights."""
        g = torch.Generator(device="cpu")
        g.manual_seed(DRAW_TOP_SELECT_V1_INIT_SEED)
        for lin in (self.glob_in, self.draw_in, self.choice_in, self.hand_in):
            w = torch.empty(lin.weight.shape, dtype=torch.float32, device="cpu")
            w.normal_(mean=0.0, std=float(init_std), generator=g)
            lin.weight.copy_(w.to(device=lin.weight.device, dtype=lin.weight.dtype))
            if lin.bias is not None:
                lin.bias.zero_()
        self.glob_in_out.weight.zero_()
        self.glob_post_out.weight.zero_()
        self.draw_tok_out.weight.zero_()
        self.choice_tok_out.weight.zero_()
        self.choice_logit_out.weight.zero_()
        self.hand_tok_out.weight.zero_()
        self.hand_logit_out.weight.zero_()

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
        """Pure no-grad extraction returning 8 clean ``(BT, ...)`` tensors (zero ``.item()``, zero loops):

        ``(glob_feats (BT,52), glob_mask (BT,), draw_feats (BT,12), draw_mask (BT,),``
        `` choice_feats (BT,54), choice_mask (BT,), hand_feats (BT,42), hand_mask (BT,))`` in ``dtype``.
        """
        dev = types.device
        with torch.no_grad():
            BT = B * T
            M = types.shape[0]
            sink_b = _DTS_SINK if dev.type == "cuda" else 1
            sink_bt = _DTS_SINK if dev.type == "cuda" else 1
            row_id = torch.arange(M, device=dev)
            sink_b_rows = B + (row_id & (sink_b - 1))
            sink_bt_rows = (BT + 1) + (row_id & (sink_bt - 1))

            tok_ok = dest < BT
            b_tok = (dest // T).clamp(0, B - 1)
            tok_idx_clamped = dest.clamp(0, BT - 1)
            tok_dst = torch.where(tok_ok, dest, sink_bt_rows)

            rel0 = rel[:, 0]
            rel0_ok = (rel0 >= 0) & (rel0 < BT)
            rel0_tok = torch.where(rel0_ok, rel0, BT)
            rel0_b = (rel0 // T).clamp(0, B - 1)

            # ---- 1. GLOBAL (kind, kind_sub, in_combat) & DECISION (prompt_key, acting_seat) ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_dec = (types == int(Ent.DECISION)) & tok_ok

            g_kind_raw = raw[:, self._g_kind].long()
            g_sub_raw = raw[:, self._g_kind_sub].long() & 15
            g_in_combat_raw = (raw[:, self._g_in_combat] > 0).float()

            dec_pk_raw = raw[:, self._dec_prompt_key].long().clamp(0, self._n_prompt_rows - 1)
            dec_seat_raw = raw[:, self._dec_act_seat].clamp(0, 3).float()

            gd_vals = torch.stack(
                [
                    torch.where(is_glob, g_in_combat_raw, 0.0),
                    torch.where(is_glob, (g_kind_raw == int(Kind.CARD_SELECT)).float(), 0.0),
                    torch.where(is_glob, g_sub_raw.float(), 0.0),
                    torch.where(is_dec, dec_seat_raw, 0.0),
                    torch.where(is_dec, dec_pk_raw.float(), 0.0),
                ],
                dim=1,
            )
            gd_b = torch.zeros((B + sink_b, 5), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob | is_dec, b_tok, sink_b_rows), gd_vals
            )[:B]
            in_combat_b = gd_b[:, 0] > 0.5
            in_combat_f = in_combat_b.float()
            in_combat_tok = in_combat_b[b_tok]

            is_csel_b = gd_b[:, 1] > 0.5
            is_csel_f = is_csel_b.float()
            kind_sub_b = gd_b[:, 2].round().long()
            act_seat_b = gd_b[:, 3].round().long().clamp(0, 3)
            act_seat_of_tok = act_seat_b[b_tok]
            pk_b = gd_b[:, 4].round().long().clamp(0, self._n_prompt_rows - 1)

            # Prompt polarity lookup + CardSelectSub fallback when prompt_key is <PAD>/<UNK> (<= 1)
            pk_vec_b = self._prompt_tbl[pk_b]  # (B, 6)
            pk_missing_b = pk_b <= 1
            sub_neg_b = (
                (kind_sub_b == int(CardSelectSub.HAND_DISCARD))
                | (kind_sub_b == int(CardSelectSub.DECK_TRANSFORM))
                | (kind_sub_b == int(CardSelectSub.DECK_REMOVAL))
            )
            sub_pos_b = (
                (kind_sub_b == int(CardSelectSub.HAND_UPGRADE))
                | (kind_sub_b == int(CardSelectSub.DECK_UPGRADE))
                | (kind_sub_b == int(CardSelectSub.DECK_ENCHANT))
            )
            sub_disc_b = kind_sub_b == int(CardSelectSub.HAND_DISCARD)

            is_pos_sel_b = torch.where(
                is_csel_b,
                torch.where(pk_missing_b, sub_pos_b.float(), pk_vec_b[:, _PK_POS]),
                0.0,
            )
            is_neg_sel_b = torch.where(
                is_csel_b,
                torch.where(pk_missing_b, sub_neg_b.float(), pk_vec_b[:, _PK_NEG]),
                0.0,
            )
            is_neu_sel_b = torch.where(
                is_csel_b,
                ((is_pos_sel_b < 0.5) & (is_neg_sel_b < 0.5)).float(),
                0.0,
            )
            is_put_top_b = torch.where(is_csel_b, pk_vec_b[:, _PK_PUT_TOP], 0.0)
            is_put_top_hand_b = torch.where(is_csel_b, pk_vec_b[:, _PK_PUT_TOP_HAND], 0.0)
            is_disc_prompt_b = torch.where(
                is_csel_b,
                torch.where(pk_missing_b, sub_disc_b.float(), pk_vec_b[:, _PK_DISCARD]),
                0.0,
            )
            polarity_sign_b = is_pos_sel_b - is_neg_sel_b  # in {-1.0, 0.0, +1.0}

            # ---- 2. Acting SEAT energy (energy == 0 zero-opportunity-cost detector) ----
            is_act_seat = (
                (types == int(Ent.SEAT))
                & tok_ok
                & (raw[:, self._s_seat].long() == act_seat_of_tok)
            )
            seat_en_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_act_seat, b_tok, sink_b_rows),
                torch.where(is_act_seat, raw[:, self._s_en].float().clamp_min(0.0), 0.0),
            )[:B]
            has_zero_en_b = (in_combat_b & (seat_en_b < 0.5)).float()
            seat_en_tok = seat_en_b[b_tok]

            # ---- 3. Acting player creature role & Auto-Top / Melody-Top Powers + Potions ----
            is_act_player = (
                (types == int(Ent.CREATURE))
                & tok_ok
                & (raw[:, self._cr_kind].long() == int(CreatureKind.PLAYER))
                & (raw[:, self._cr_seat].long() == act_seat_of_tok)
            )
            is_player_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_act_player, tok_dst, sink_bt_rows),
                is_act_player.float(),
            )[: BT + 1] > 0.5

            is_pw = (types == int(Ent.POWER)) & rel0_ok & in_combat_b[rel0_b]
            pw_on_p = is_pw & is_player_tok[rel0_tok]
            pw_pid = raw[:, self._pw_pid].long()
            pw_amt_pos = raw[:, self._pw_amt].float() > 0.5

            is_pw_lute = pw_on_p & (pw_pid == self._id_pw_lost_lute) & (self._id_pw_lost_lute > 0) & pw_amt_pos
            is_pw_motif = pw_on_p & (pw_pid == self._id_pw_motif) & (self._id_pw_motif > 0) & pw_amt_pos
            is_pw_mayhem = pw_on_p & (pw_pid == self._id_pw_mayhem) & (self._id_pw_mayhem > 0) & pw_amt_pos

            is_pot_dchaos = (
                (types == int(Ent.POTION))
                & tok_ok
                & in_combat_tok
                & (raw[:, self._pot_zone].long() == int(ItemZone.OWNED))
                & (raw[:, self._pot_seat].long() == act_seat_of_tok)
                & ((raw[:, self._pot_flags].long() & int(PotionFlag.USABLE)) != 0)
                & (raw[:, self._pot_pid].long() == self._id_pot_distilled_chaos)
                & (self._id_pot_distilled_chaos > 0)
            )

            auto_pw_vals = torch.stack(
                [is_pw_lute.float(), is_pw_motif.float(), is_pw_mayhem.float()],
                dim=1,
            )
            auto_pw_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_p, rel0_b, sink_b_rows), auto_pw_vals
            )[:B]
            pot_dchaos_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_pot_dchaos, b_tok, sink_b_rows), is_pot_dchaos.float()
            )[:B] > 0.5

            has_lute_b = auto_pw_b[:, 0] > 0.5
            has_motif_b = auto_pw_b[:, 1] > 0.5
            has_mayhem_b = auto_pw_b[:, 2] > 0.5

            # ---- 4. Card VAR values (Damage, Block, HitCount, Cards/Draw) ----
            is_var = types == int(Ent.VAR)
            v_is_ench = (raw[:, self._v_flags].long() & int(VarFlag.ENCHANTMENT)) != 0
            v_ok = is_var & rel0_ok & (~v_is_ench) & (raw[:, self._v_tgt] < 0)
            v_vid = raw[:, self._v_vid].long()
            v_shown = raw[:, self._v_shown].float().clamp_min(0.0)
            v_base = raw[:, self._v_base].float().clamp_min(0.0)
            v_eff = torch.where(v_shown > 0.0, v_shown, v_base)

            v_is_dmg = v_ok & (
                ((v_vid == self._id_v_dmg) & (self._id_v_dmg > 0))
                | ((v_vid == self._id_v_calc_dmg) & (self._id_v_calc_dmg > 0))
            )
            v_is_blk = v_ok & (
                ((v_vid == self._id_v_blk) & (self._id_v_blk > 0))
                | ((v_vid == self._id_v_calc_blk) & (self._id_v_calc_blk > 0))
            )
            v_is_hits = v_ok & (
                ((v_vid == self._id_v_hits) & (self._id_v_hits > 0))
                | ((v_vid == self._id_v_calc_hits) & (self._id_v_calc_hits > 0))
            )
            v_is_cards = v_ok & (v_vid == self._id_v_cards) & (self._id_v_cards > 0)

            v_any = v_is_dmg | v_is_blk | v_is_hits | v_is_cards
            v_vals = torch.stack(
                [
                    torch.where(v_is_dmg, v_eff, 0.0),
                    torch.where(v_is_blk, v_eff, 0.0),
                    torch.where(v_is_hits, v_eff, 0.0),
                    torch.where(v_is_cards, v_eff, 0.0),
                ],
                dim=1,
            )
            var_tok = torch.zeros((BT + 1 + sink_bt, 4), device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(v_any, rel0_tok, sink_bt_rows).unsqueeze(1).expand(-1, 4),
                v_vals,
                reduce="amax",
                include_self=True,
            )[:BT]

            # ---- 5. Unified 26-dim per-card vector for Zone.DRAW, Zone.HAND, Zone.CHOICE ----
            is_card = (types == int(Ent.CARD)) & tok_ok
            c_zone = raw[:, self._c_zone].long()
            c_seat = raw[:, self._c_seat].long()
            c_pos = raw[:, self._c_pos].long()
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
            c_id = raw[:, self._c_id].long().clamp(0, self._n_card_rows - 1)
            c_upg = raw[:, self._c_upg].long() > 0
            c_ecost_raw = raw[:, self._c_ecost].float()
            c_cflags = raw[:, self._c_cflags].long()
            c_kw = raw[:, self._c_kw].long()
            c_ench = raw[:, self._c_ench].long() > 0
            c_hflags = raw[:, self._c_hflags].long()
            c_unplay_r = raw[:, self._c_unplay].long()
            c_sel_cnt = raw[:, self._c_sel_cnt].long()
            c_pile = raw[:, self._c_pile].long()

            c_in_draw = is_card & in_combat_tok & (c_zone == int(Zone.DRAW)) & (c_seat == act_seat_of_tok)
            c_draw_top0 = c_in_draw & (c_pos == 0)
            c_draw_top1 = c_in_draw & (c_pos == 1)
            c_draw_top = c_draw_top0 | c_draw_top1

            c_in_hand = is_card & in_combat_tok & (c_zone == int(Zone.HAND)) & (c_seat == act_seat_of_tok)
            c_in_choice = (
                is_card
                & (c_zone == int(Zone.CHOICE))
                & ((c_seat == act_seat_of_tok) | (c_seat < 0))
            )

            cs = self._card_tbl[c_id]  # (M, _N_STATIC_CARD_COLS)
            c_var = var_tok[tok_idx_clamped]  # (M, 4)

            c_is_atk = cs[:, _SC_IS_ATK]
            c_is_skl = cs[:, _SC_IS_SKL]
            c_is_pwr = cs[:, _SC_IS_PWR]
            c_is_status = cs[:, _SC_IS_STATUS]
            c_is_curse = cs[:, _SC_IS_CURSE]
            c_is_trash = cs[:, _SC_IS_TRASH]
            c_is_x = (c_cflags & int(CostFlag.COSTS_X)) != 0

            # Live keywords combined cleanly with catalog u0/u1 baselines
            c_is_exhaust = (
                ((c_kw & _KW_BIT_EXHAUST) != 0)
                | (torch.where(c_upg, cs[:, _SC_IS_EXHAUST_U1], cs[:, _SC_IS_EXHAUST_U0]) > 0.5)
            ).float()
            c_is_retain = (
                ((c_kw & _KW_BIT_RETAIN) != 0)
                | (torch.where(c_upg, cs[:, _SC_IS_RETAIN_U1], cs[:, _SC_IS_RETAIN_U0]) > 0.5)
            ).float()
            c_is_innate = (
                ((c_kw & _KW_BIT_INNATE) != 0)
                | (torch.where(c_upg, cs[:, _SC_IS_INNATE_U1], cs[:, _SC_IS_INNATE_U0]) > 0.5)
            ).float()
            c_is_sly = (
                ((c_kw & _KW_BIT_SLY) != 0)
                | (torch.where(c_upg, cs[:, _SC_IS_SLY_U1], cs[:, _SC_IS_SLY_U0]) > 0.5)
            ).float()
            c_is_eth_te = (
                ((c_kw & _KW_BIT_ETHEREAL) != 0)
                | (cs[:, _SC_IS_ETHEREAL_OR_TE] > 0.5)
            ).float()

            c_is_unplayable = (
                ((c_kw & _KW_BIT_UNPLAYABLE) != 0)
                | (cs[:, _SC_IS_UNPLAYABLE] > 0.5)
                | ((c_ecost_raw < 0.0) & (~c_is_x))
            )
            c_ecost_clamped = torch.where(c_is_x, 1.5, c_ecost_raw.clamp(0.0, 6.0))
            c_cost_norm = c_ecost_clamped * (1.0 / 3.0)
            c_is_0cost = ((~c_is_unplayable) & (~c_is_x) & (c_ecost_raw >= -0.5) & (c_ecost_raw < 0.5)).float()

            c_playable_en = (~c_is_unplayable) & (c_is_x | (c_ecost_raw <= seat_en_tok + 0.5))
            c_can_play_hand = (c_hflags & int(HandFlag.CAN_PLAY)) != 0
            c_playable_now = torch.where(
                c_in_hand,
                c_can_play_hand,
                in_combat_tok & c_playable_en & (c_unplay_r == 0),
            ).float()

            cat_dmg = torch.where(c_upg, cs[:, _SC_BASE_DMG_U1], cs[:, _SC_BASE_DMG_U0])
            cat_blk = torch.where(c_upg, cs[:, _SC_BASE_BLK_U1], cs[:, _SC_BASE_BLK_U0])
            cat_hits = torch.where(c_upg, cs[:, _SC_BASE_HITS_U1], cs[:, _SC_BASE_HITS_U0]).clamp_min(1.0)
            cat_draw = torch.where(c_upg, cs[:, _SC_BASE_DRAW_U1], cs[:, _SC_BASE_DRAW_U0])

            c_hits = torch.where(c_var[:, 2] > 0.0, c_var[:, 2], cat_hits).clamp_min(1.0)
            c_dmg = torch.where(c_is_atk > 0.5, torch.where(c_var[:, 0] > 0.0, c_var[:, 0], cat_dmg) * c_hits, 0.0)
            c_blk = torch.where(c_var[:, 1] > 0.0, c_var[:, 1], cat_blk)
            c_is_draw = cs[:, _SC_IS_DRAW_CARD] > 0.5
            c_draw_n = torch.where(c_is_draw, torch.where(c_var[:, 3] > 0.0, c_var[:, 3], cat_draw), 0.0)

            c_dmg_norm = _symlog(c_dmg) * (1.0 / 3.0)
            c_blk_norm = _symlog(c_blk) * (1.0 / 3.0)
            c_draw_norm = c_draw_n.clamp(0.0, 5.0) * (1.0 / 3.0)
            c_upg_f = c_upg.float()

            c_rar_qual = (
                0.5 * cs[:, _SC_IS_UNCOMMON]
                + 1.0 * cs[:, _SC_IS_RARE_ANCIENT]
                + 0.25 * c_upg_f
                + 0.25 * c_ench.float()
            ).clamp(0.0, 1.5)

            # Live quality proxy in [-1.0, +2.0] (scaled by 0.5 -> [-0.5, +1.0] in feature vector)
            c_quality = (
                cs[:, _SC_QUALITY_BASE]
                + 0.20 * c_upg_f * (1.0 - c_is_trash)
                + 0.20 * c_ench.float() * (1.0 - c_is_trash)
                - 0.25 * c_is_unplayable.float() * (1.0 - c_is_trash)
            ).clamp(-1.0, 2.0)

            # Shared 26-dim card feature matrix for every row M
            card_vec = torch.stack(
                [
                    c_is_atk,                   # 0
                    c_is_skl,                   # 1
                    c_is_pwr,                   # 2
                    c_is_status,                # 3
                    c_is_curse,                 # 4
                    c_cost_norm,                # 5
                    c_is_0cost,                 # 6
                    c_playable_now,             # 7
                    c_dmg_norm,                 # 8
                    c_blk_norm,                 # 9
                    c_draw_norm,                # 10
                    c_upg_f,                    # 11
                    cs[:, _SC_IS_TAROT],        # 12
                    cs[:, _SC_IS_WAH],          # 13
                    cs[:, _SC_IS_CHO],          # 14
                    cs[:, _SC_IS_KI],           # 15
                    cs[:, _SC_IS_SHOOT],        # 16
                    cs[:, _SC_IS_ORB_CARD],     # 17
                    c_is_exhaust,               # 18
                    c_is_retain,                # 19
                    c_is_innate,                # 20
                    c_is_trash,                 # 21
                    c_rar_qual,                 # 22
                    c_is_sly,                   # 23
                    c_is_eth_te,                # 24
                    c_quality * 0.5,            # 25
                ],
                dim=1,
            )  # (M, 26)

            # ---- 6. Known Top-0 & Top-1 (Zone.DRAW POS=0 / POS=1) + Draw Pile & Hand Aggregates ----
            top0_sum_b = torch.zeros((B + sink_b, DTS_CARD_VEC_DIM + 3), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(c_draw_top0, b_tok, sink_b_rows),
                torch.cat(
                    [
                        card_vec,
                        c_draw_top0.float().unsqueeze(1),
                        c_quality.unsqueeze(1),
                        cs[:, _SC_IS_AUTO_TOP_SELF].unsqueeze(1),
                    ],
                    dim=1,
                )
                * c_draw_top0.float().unsqueeze(1),
            )[:B]
            top0_cnt_b = top0_sum_b[:, DTS_CARD_VEC_DIM]
            has_top0_b = (top0_cnt_b > 0.5).float()
            top0_inv_b = 1.0 / top0_cnt_b.clamp_min(1.0)
            top0_vec_b = top0_sum_b[:, :DTS_CARD_VEC_DIM] * top0_inv_b.unsqueeze(1)
            top0_q_b = top0_sum_b[:, DTS_CARD_VEC_DIM + 1] * top0_inv_b
            top0_is_auto_self_b = (top0_sum_b[:, DTS_CARD_VEC_DIM + 2] > 0.5)

            # Compact Top-1 summary (8 stats + count)
            top1_packed = torch.stack(
                [
                    c_is_atk,
                    c_is_skl,
                    c_is_pwr,
                    (c_is_status + c_is_curse).clamp_max(1.0),
                    c_cost_norm,
                    c_playable_now,
                    c_is_trash,
                    c_quality * 0.5,
                    c_draw_top1.float(),
                ],
                dim=1,
            ) * c_draw_top1.float().unsqueeze(1)
            top1_sum_b = torch.zeros((B + sink_b, 9), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_draw_top1, b_tok, sink_b_rows), top1_packed
            )[:B]
            top1_cnt_b = top1_sum_b[:, 8]
            has_top1_b = (top1_cnt_b > 0.5).float()
            top1_vec_b = top1_sum_b[:, :8] / top1_cnt_b.clamp_min(1.0).unsqueeze(1)

            # Draw-pile average quality & total count; Hand playable draw / melody / auto-top / strong unplayable
            c_is_melody = (cs[:, _SC_IS_WAH] + cs[:, _SC_IS_CHO] + cs[:, _SC_IS_KI]) > 0.5
            c_hand_playable = c_in_hand & c_can_play_hand
            c_hand_strong_unplayable = c_in_hand & (~c_can_play_hand) & (c_is_trash < 0.5)

            dh_vals = torch.stack(
                [
                    torch.where(c_in_draw, c_cnt, 0.0),                                         # 0: draw total count
                    torch.where(c_in_draw, c_quality * c_cnt, 0.0),                             # 1: draw weighted quality
                    (c_hand_playable & c_is_draw).float(),                                      # 2: playable draw in hand
                    (c_hand_playable & c_is_melody).float(),                                    # 3: playable melody in hand
                    (c_hand_playable & (cs[:, _SC_IS_AUTO_TOP_PLAY] > 0.5)).float(),            # 4: playable Havoc/Cascade
                    c_hand_strong_unplayable.float(),                                           # 5: strong unplayable cards in hand
                    c_in_hand.float(),                                                          # 6: total hand card rows
                ],
                dim=1,
            )
            dh_b = torch.zeros((B + sink_b, 7), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_in_draw | c_in_hand, b_tok, sink_b_rows), dh_vals
            )[:B]
            draw_cnt_b = dh_b[:, 0]
            avg_draw_q_b = dh_b[:, 1] / draw_cnt_b.clamp_min(1.0)
            has_draw_in_hand_b = (dh_b[:, 2] > 0.5).float()
            has_melody_in_hand_b = (dh_b[:, 3] > 0.5).float()
            has_auto_play_hand_b = dh_b[:, 4] > 0.5
            hand_strong_unplay_cnt_b = dh_b[:, 5]
            hand_cnt_b = dh_b[:, 6]

            has_auto_top_b = (
                has_lute_b | has_motif_b | has_mayhem_b | pot_dchaos_b | has_auto_play_hand_b | top0_is_auto_self_b
            ).float()
            has_lute_f = has_lute_b.float()

            top0_beats_avg_b = has_top0_b * (top0_q_b - avg_draw_q_b).clamp(-1.5, 1.5)
            top0_is_trash_b = top0_vec_b[:, 21]
            top0_cost_norm_b = top0_vec_b[:, 5]
            top0_playable_b = top0_vec_b[:, 7]
            top0_q_half_b = top0_vec_b[:, 25]

            top0_auto_val_b = has_top0_b * has_auto_top_b * (1.0 - top0_is_trash_b) * (
                0.5 + top0_cost_norm_b + top0_q_half_b
            ).clamp(0.0, 2.5)
            top0_draw_now_val_b = has_top0_b * has_draw_in_hand_b * top0_playable_b * (1.0 - top0_is_trash_b)

            # ---- 7. Branch 1: Global DrawTop + SelectPolarity (BT, 52) ----
            glob_b = torch.cat(
                [
                    has_top0_b.unsqueeze(1),                                    # 0
                    top0_vec_b,                                                 # 1..26
                    has_top1_b.unsqueeze(1),                                    # 27
                    top1_vec_b,                                                 # 28..35
                    torch.stack(
                        [
                            has_draw_in_hand_b,                                 # 36
                            has_melody_in_hand_b,                               # 37
                            has_auto_top_b,                                     # 38
                            has_lute_f,                                         # 39
                            top0_beats_avg_b,                                   # 40
                            top0_auto_val_b,                                    # 41
                            top0_draw_now_val_b,                                # 42
                            has_zero_en_b,                                      # 43
                            _symlog(draw_cnt_b) * (1.0 / 3.0),                  # 44
                            is_csel_f,                                          # 45
                            is_pos_sel_b,                                       # 46
                            is_neg_sel_b,                                       # 47
                            is_neu_sel_b,                                       # 48
                            is_put_top_b,                                       # 49
                            is_put_top_hand_b,                                  # 50
                            is_put_top_hand_b * has_zero_en_b,                  # 51
                        ],
                        dim=1,
                    ),
                ],
                dim=1,
            )  # (B, 52)
            glob_active_b = in_combat_b | is_csel_b
            glob_b = glob_b * glob_active_b.float().unsqueeze(1)
            is_glob_active = is_glob & glob_active_b[b_tok]
            glob_m = glob_b[b_tok] * is_glob_active.float().unsqueeze(1)
            glob_act_m = (is_glob_active & (glob_m.abs().sum(dim=1) > 0.0)).float()

            # ---- 8. Branch 1b: Zone.DRAW POS=0 / POS=1 token beacon (BT, 12) ----
            draw_m = torch.stack(
                [
                    c_draw_top0.float(),                                        # 0: is_pos0
                    c_draw_top1.float(),                                        # 1: is_pos1
                    c_playable_now,                                             # 2: playable_with_cur_energy
                    c_is_trash,                                                 # 3: is_trash
                    (c_quality - avg_draw_q_b[b_tok]).clamp(-1.5, 1.5),         # 4: beats_avg_draw
                    has_draw_in_hand_b[b_tok],                                  # 5: has_draw_card_in_hand
                    has_auto_top_b[b_tok],                                      # 6: has_lost_lute_or_motif_or_auto_top
                    has_lute_f[b_tok],                                          # 7: has_lost_lute_power
                    has_zero_en_b[b_tok],                                       # 8: has_zero_energy_left
                    c_cost_norm,                                                # 9: cost_norm
                    c_is_0cost,                                                 # 10: is_0cost
                    c_quality * 0.5,                                            # 11: quality_proxy
                ],
                dim=1,
            ) * c_draw_top.float().unsqueeze(1)
            draw_act_m = c_draw_top.float()

            # ---- 9. Branch 2: Per-Card Zone.CHOICE Polarity + Topdeck (BT, 54) ----
            # Relative ranking across candidates within the SAME Zone.CHOICE screen
            ch_sum_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(c_in_choice, b_tok, sink_b_rows),
                torch.stack([c_in_choice.float(), torch.where(c_in_choice, c_quality, 0.0)], dim=1),
            )[:B]
            ch_cnt_b = ch_sum_b[:, 0]
            ch_mean_q_b = ch_sum_b[:, 1] / ch_cnt_b.clamp_min(1.0)
            ch_multi_b = ch_cnt_b >= 1.5

            ch_max_q_b = torch.full((B + sink_b,), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_in_choice, b_tok, sink_b_rows),
                torch.where(c_in_choice, c_quality, -1e4),
                reduce="amax",
                include_self=True,
            )[:B]
            ch_min_q_b = torch.full((B + sink_b,), 1e4, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_in_choice, b_tok, sink_b_rows),
                torch.where(c_in_choice, c_quality, 1e4),
                reduce="amin",
                include_self=True,
            )[:B]

            ch_multi_tok = ch_multi_b[b_tok].float()
            cand_rel_q = (c_quality - ch_mean_q_b[b_tok]).clamp(-1.5, 1.5) * ch_multi_tok
            cand_is_best = (c_quality >= ch_max_q_b[b_tok] - 1e-4).float() * ch_multi_tok
            cand_is_worst = (c_quality <= ch_min_q_b[b_tok] + 1e-4).float() * ch_multi_tok

            pos_tok = is_pos_sel_b[b_tok]
            neg_tok = is_neg_sel_b[b_tok]
            neu_tok = is_neu_sel_b[b_tok]
            pol_tok = polarity_sign_b[b_tok]
            put_top_tok = is_put_top_b[b_tok]
            put_top_hand_tok = is_put_top_hand_b[b_tok]
            disc_p_tok = is_disc_prompt_b[b_tok]
            choice_from_hand = ((c_pile == self._id_pile_hand) & (self._id_pile_hand > 0)).float()
            zero_en_tok = has_zero_en_b[b_tok]
            unplay_good = in_combat_tok.float() * (1.0 - c_playable_now) * (1.0 - c_is_trash)

            signed_rel_q = pol_tok * cand_rel_q
            signed_trash = pol_tok * (-c_is_trash)
            topdeck_hand_syn = (
                put_top_hand_tok
                * (1.0 - c_is_trash)
                * (zero_en_tok + 0.5 * unplay_good + 0.5 * has_auto_top_b[b_tok])
            )
            discard_sly_syn = disc_p_tok * c_is_sly

            choice_m = torch.cat(
                [
                    card_vec,                                                   # 0..25
                    torch.stack(
                        [
                            pos_tok,                                            # 26: is_positive_select
                            neg_tok,                                            # 27: is_negative_select
                            neu_tok,                                            # 28: is_neutral_or_other
                            pol_tok,                                            # 29: polarity_sign (+1/-1/0)
                            put_top_tok,                                        # 30: is_put_on_draw_top
                            put_top_hand_tok,                                   # 31: is_put_on_draw_top_from_hand
                            disc_p_tok,                                         # 32: is_discard_prompt
                            choice_from_hand,                                   # 33: choice_from_hand
                            zero_en_tok,                                        # 34: has_zero_energy_left
                            c_playable_now,                                     # 35: is_playable_now
                            unplay_good,                                        # 36: unplayable_strong_this_turn
                            cand_rel_q,                                         # 37: cand_rel_quality
                            cand_is_best,                                       # 38: cand_is_best_in_choice
                            cand_is_worst,                                      # 39: cand_is_worst_in_choice
                            signed_rel_q,                                       # 40: polarity_sign * cand_rel_q
                            signed_trash,                                       # 41: polarity_sign * (-is_trash)
                            topdeck_hand_syn,                                   # 42: hand->topdeck synergy
                            discard_sly_syn,                                    # 43: discard * is_sly
                            has_top0_b[b_tok],                                  # 44: has_known_top0
                            top0_is_trash_b[b_tok],                             # 45: top0_is_trash
                            top0_cost_norm_b[b_tok],                            # 46: top0_cost_norm
                            top0_playable_b[b_tok],                             # 47: top0_is_playable
                            top0_q_half_b[b_tok],                               # 48: top0_quality_proxy
                            top0_beats_avg_b[b_tok],                            # 49: known_top0_beats_avg_draw
                            has_auto_top_b[b_tok],                              # 50: has_lost_lute_or_motif_or_auto
                            has_lute_f[b_tok],                                  # 51: has_lost_lute_power
                            has_draw_in_hand_b[b_tok],                          # 52: has_draw_card_in_hand
                            (c_sel_cnt > 0).float(),                            # 53: already_selected
                        ],
                        dim=1,
                    ),
                ],
                dim=1,
            ) * c_in_choice.float().unsqueeze(1)  # (M, 54)
            choice_act_m = c_in_choice.float()

            # ---- 10. Branch 3: Per-Card Zone.HAND Topdeck / E=0 / Lost-Lute Action (BT, 42) ----
            other_strong_unplay_frac = (
                (hand_strong_unplay_cnt_b[b_tok] - c_hand_strong_unplayable.float()).clamp_min(0.0)
                / (hand_cnt_b[b_tok] - 1.0).clamp_min(1.0)
            )
            h_is_topdeck_e0 = (cs[:, _SC_IS_TOPDECK_PLAY] > 0.5).float() * c_playable_now * zero_en_tok
            h_draw_good_top0 = (
                c_is_draw.float()
                * c_playable_now
                * has_top0_b[b_tok]
                * (1.0 - top0_is_trash_b[b_tok])
                * top0_playable_b[b_tok]
            )
            h_mel_lute_good = (
                c_is_melody.float()
                * c_playable_now
                * has_lute_f[b_tok]
                * has_top0_b[b_tok]
                * (1.0 - top0_is_trash_b[b_tok])
            )
            h_mel_lute_trash = (
                c_is_melody.float()
                * c_playable_now
                * has_lute_f[b_tok]
                * has_top0_b[b_tok]
                * top0_is_trash_b[b_tok]
            )

            hand_m = torch.cat(
                [
                    card_vec,                                                   # 0..25
                    torch.stack(
                        [
                            has_top0_b[b_tok],                                  # 26: has_known_top0
                            top0_vec_b[b_tok, 0],                               # 27: top0_is_attack
                            top0_vec_b[b_tok, 1],                               # 28: top0_is_skill
                            top0_vec_b[b_tok, 2],                               # 29: top0_is_power
                            top0_is_trash_b[b_tok],                             # 30: top0_is_trash
                            top0_cost_norm_b[b_tok],                            # 31: top0_cost_norm
                            top0_vec_b[b_tok, 6],                               # 32: top0_is_0cost
                            top0_playable_b[b_tok],                             # 33: top0_is_playable
                            top0_q_half_b[b_tok],                               # 34: top0_quality_proxy
                            top0_beats_avg_b[b_tok],                            # 35: known_top0_beats_avg_draw
                            zero_en_tok,                                        # 36: has_zero_energy_left
                            h_is_topdeck_e0,                                    # 37: topdeck_card_playable_at_E0
                            h_draw_good_top0,                                   # 38: draw_card_x_good_playable_top0
                            h_mel_lute_good,                                    # 39: melody_x_lost_lute_good_top0
                            h_mel_lute_trash,                                   # 40: melody_x_lost_lute_trash_top0
                            other_strong_unplay_frac,                           # 41: other_strong_unplayable_hand_frac
                        ],
                        dim=1,
                    ),
                ],
                dim=1,
            ) * c_in_hand.float().unsqueeze(1)  # (M, 42)
            hand_act_m = c_in_hand.float()

            # ---- 11. Scatter all 4 branches cleanly onto (BT, F) & (BT,) ----
            glob_feats = torch.zeros((BT + 1 + sink_bt, DTS_GLOB_DIM), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob_active, tok_dst, sink_bt_rows), glob_m
            )[:BT].to(dtype)
            glob_mask = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob_active, tok_dst, sink_bt_rows), glob_act_m
            )[:BT].to(dtype)

            draw_feats = torch.zeros((BT + 1 + sink_bt, DTS_DRAW_DIM), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_draw_top, tok_dst, sink_bt_rows), draw_m
            )[:BT].to(dtype)
            draw_mask = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_draw_top, tok_dst, sink_bt_rows), draw_act_m
            )[:BT].to(dtype)

            choice_feats = torch.zeros((BT + 1 + sink_bt, DTS_CHOICE_DIM), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_in_choice, tok_dst, sink_bt_rows), choice_m
            )[:BT].to(dtype)
            choice_mask = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_in_choice, tok_dst, sink_bt_rows), choice_act_m
            )[:BT].to(dtype)

            hand_feats = torch.zeros((BT + 1 + sink_bt, DTS_HAND_DIM), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_in_hand, tok_dst, sink_bt_rows), hand_m
            )[:BT].to(dtype)
            hand_mask = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_in_hand, tok_dst, sink_bt_rows), hand_act_m
            )[:BT].to(dtype)

        return glob_feats, glob_mask, draw_feats, draw_mask, choice_feats, choice_mask, hand_feats, hand_mask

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
        """Apply zero-init Draw-Top & Select-Polarity pre-transformer deltas to ``P_tok`` (``(BT, d)``)
        and return:
          - ``P_tok_updated`` (``(BT, d)``)
          - ``dts_glob_post_tok`` (``(BT, d)``): post-transformer residual on ``Ent.GLOBAL`` (Value + Turn-Policy)
          - ``dts_card_logit_tok`` (``(BT,)`` float32): per-card direct logit residual on ``Zone.CHOICE`` & ``Zone.HAND``
        """
        dtype = self.glob_in.weight.dtype
        if pre_feats is not None:
            glob_f, glob_m, draw_f, draw_m, choice_f, choice_m, hand_f, hand_m = pre_feats
        else:
            glob_f, glob_m, draw_f, draw_m, choice_f, choice_m, hand_f, hand_m = self.extract_features(
                types, raw, rel, dest, B, T, dtype
            )

        out_dt = P_tok.dtype

        h_glob = F.gelu(self.glob_in(self.glob_ln(glob_f)), approximate="tanh")
        gm_dt = glob_m.to(out_dt).unsqueeze(-1)
        d_glob_in = self.glob_in_out(h_glob).to(out_dt) * gm_dt
        d_glob_post = self.glob_post_out(h_glob).to(out_dt) * gm_dt

        h_draw = F.gelu(self.draw_in(self.draw_ln(draw_f)), approximate="tanh")
        d_draw_tok = self.draw_tok_out(h_draw).to(out_dt) * draw_m.to(out_dt).unsqueeze(-1)

        h_choice = F.gelu(self.choice_in(self.choice_ln(choice_f)), approximate="tanh")
        cm_dt = choice_m.to(out_dt).unsqueeze(-1)
        d_choice_tok = self.choice_tok_out(h_choice).to(out_dt) * cm_dt
        d_choice_logit = self.choice_logit_out(h_choice).squeeze(-1).float() * choice_m.float()

        h_hand = F.gelu(self.hand_in(self.hand_ln(hand_f)), approximate="tanh")
        hm_dt = hand_m.to(out_dt).unsqueeze(-1)
        d_hand_tok = self.hand_tok_out(h_hand).to(out_dt) * hm_dt
        d_hand_logit = self.hand_logit_out(h_hand).squeeze(-1).float() * hand_m.float()

        P_tok_out = P_tok + d_glob_in + d_draw_tok + d_choice_tok + d_hand_tok
        card_logit_tok = d_choice_logit + d_hand_logit
        return P_tok_out, d_glob_post, card_logit_tok


# Clean alias
DrawTopSelectV1Module = DrawTopAndSelectPolarityV1Module
