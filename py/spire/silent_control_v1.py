"""Zero-initialized pure-Python Silent Control v1 module (``model.silent_control_v1``).

Applies the battle-tested zero-init 2-layer MLP residual pattern
(``LayerNorm(no-affine) -> Linear(F, H) -> GELU(tanh) -> zero-init Linear(H, d_model, bias=False)``)
directly onto action/target tokens in three combat branches (zero C# rebuilds, zero schema or
tokenizer changes, exact ``0.0`` Step-0 forward parity on CPU and CUDA in ``fp32`` and ``bf16``):

1. **Branch 1 — ``Zone.HAND`` ``Ent.CARD`` (28 -> 64 -> ``d_model``)**:
   - Closed-form STS2 v0.114.0 ``PoisonPower`` + ``AccelerantPower`` EOT damage
     (``k = min(P, 1 + A); dmg = k*P - k*(k-1)/2``; Poison ticks unblockable at
     ``AfterSideTurnStart`` BEFORE enemies act!), exact ``card_triggers_poison_eot_lethal``,
     ``all_foes_already_poison_lethal``, ``ARTIFACT_POWER`` blocking, ``OUTBREAK`` immediate
     ``Trigger()`` + EOT double-trigger payoff, ``BUBBLE_BUBBLE`` conditional-poison guard,
     ``CORROSIVE_WAVE`` draw ordering, and exact ``Poison -> MIRAGE`` block ordering.
   - ``WellLaidPlansPower`` (STS2 full-hand Runic Pyramid, ``ShouldFlush => false``) hand-fill &
     ``Wither`` hand-choke pressure + discard-enabler Wither clearing credit.
   - ``Sly`` (``CardKeyword.Sly`` bit 5, runtime including ``HandTrick`` & ``MasterPlanner`` —
     0E auto-play on discard!) + ``Reflex`` / ``Tactician`` discard-engine crosses + ``GLOW_GOLD``.
   - Shiv / play-count engine scaling (``CloakAndDagger``, ``BladeDance``, ``Accuracy``,
     ``Envenom``, ``Afterimage``, ``PhantomBlades``, ``SerpentForm``, ``Burst``, ``Blur``)
     crossed with ``Aeonglass`` ``WitheringPresence`` (``3*(1+(round-1)//3)``) & ``TestSubject``
     ``Enrage`` skill anti-spam guards.

2. **Branch 2 — Combat ``Zone.CHOICE`` ``Ent.CARD`` (16 -> 64 -> ``d_model``)**:
   - Per-choice scoring during combat ``CARD_SELECT`` (``TO_DISCARD`` / ``GAMBLERS_BREW`` /
     ``GAMBLING_CHIP`` / ``HAND_TRICK`` / ``NIGHTMARE`` / ``CHOOSE_CARD`` / ``TO_EXHAUST``):
     runtime ``is_sly``, ``sly_energy_saved``, ``is_reflex``, ``is_tactician``, ``is_wither``
     (amplified under ``WellLaidPlans`` & Aeonglass round scaling), ``is_other_status_or_curse``,
     ``is_unplayable_or_unaffordable``, ``is_basic_strike_defend``, ``is_key_poison_or_block_keep``,
     ``keep_block_under_threat``, and sharp discard-priority interaction terms.

3. **Branch 3 — ``Ent.CREATURE`` living enemies (10 -> 48 -> ``d_model``)**:
   - Per-enemy exact closed-form ``eot_poison_with_accelerant_dmg``, ``poison_eot_lethal_flag``,
     ``poison_hp_frac``, ``total_enemy_poison_for_mirage``, ``artifact_blocks_poison``,
     ``artifact_stacks``, ``queen_minion_enrage_tag`` (``TORCH_HEAD_AMALGAM`` vs ``QUEEN``),
     ``enrage_active``, ``wp_cards_left``, and ``wp_is_one_next_wither_dmg``.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python
loops in forward/extraction, ZERO hardcoded raw vocab IDs, ONLY ``(BT, F)`` / ``(BT,)`` outputs)
so forward/backward execute identically under eager CPU/CUDA, ``torch.compile(fullgraph=True)``,
``CompiledSpireNet``, and CUDA graphs.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CardSelectSub,
    CostFlag,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    IntentCol,
    Kind,
    PowerCol,
    SeatCol,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

SILENT_CONTROL_V1_INIT_SEED = 0x53494C31  # "SIL1"
SILENT_HAND_DIM = 28
SILENT_HAND_HIDDEN = 64
SILENT_CHOICE_DIM = 16
SILENT_CHOICE_HIDDEN = 64
SILENT_CRE_DIM = 10
SILENT_CRE_HIDDEN = 48
_SC_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on non-matching rows)

# CardKeyword bit indices in CardCol.KEYWORD_BITS: bit (k - 1) = CardKeyword k (k = 1..7)
_KW_BIT_UNPLAYABLE = 3  # CardKeyword.Unplayable = 4
_KW_BIT_SLY = 5         # CardKeyword.Sly = 6

# Verified STS2 v0.114.0 Silent card groups (resolved strictly via vocab/catalog names, never raw IDs)
_POISON_DIRECT_BASE_UPG: Mapping[str, tuple[float, float]] = {
    "DEADLY_POISON": (5.0, 7.0),
    "POISONED_STAB": (3.0, 4.0),
    "SNAKEBITE": (7.0, 10.0),
    "BUBBLE_BUBBLE": (9.0, 12.0),
    "HAZE": (4.0, 6.0),
    "OUTBREAK": (9.0, 12.0),
    "BOUNCING_FLASK": (9.0, 12.0),  # 3x3 / 3x4 bounces
}
_POISON_AOE_CARDS: frozenset[str] = frozenset({"HAZE", "OUTBREAK"})
_DISCARD_PROMPT_CARDS: frozenset[str] = frozenset({
    "PREPARED",
    "ACROBATICS",
    "DAGGER_THROW",
    "SURVIVOR",
    "HIDDEN_DAGGERS",
    "CONCENTRATE",  # safe no-op if absent from vocab
})
_DISCARD_ALL_CARDS: frozenset[str] = frozenset({
    "CALCULATED_GAMBLE",
    "STORM_OF_STEEL",
    "SHADOW_STEP",
})
_DISCARD_POWER_CARDS: frozenset[str] = frozenset({"TOOLS_OF_THE_TRADE"})
_SHIV_GEN_BASE_UPG: Mapping[str, tuple[float, float]] = {
    "CLOAK_AND_DAGGER": (1.0, 2.0),
    "BLADE_DANCE": (3.0, 4.0),
    "BLADE_OF_INK": (2.0, 3.0),
    "BLADE_SYMPHONY": (2.0, 2.0),
    "FAN_OF_KNIVES": (4.0, 5.0),
    "HIDDEN_DAGGERS": (2.0, 2.0),
    "LEADING_STRIKE": (2.0, 2.0),
    "UP_MY_SLEEVE": (3.0, 4.0),
}
_SHIV_PAYOFF_POWERS: frozenset[str] = frozenset({
    "ACCURACY",
    "ENVENOM",
    "AFTERIMAGE",
    "PHANTOM_BLADES",
    "INFINITE_BLADES",
    "SERPENT_FORM",
    "FAN_OF_KNIVES",
    "THOUSAND_CUTS",  # safe no-op if absent from vocab
})
_DRAW_CARDS: frozenset[str] = frozenset({
    "ACROBATICS",
    "PREPARED",
    "BACKFLIP",
    "ADRENALINE",
    "DAGGER_THROW",
    "EXPERTISE",
    "CALCULATED_GAMBLE",
    "ESCAPE_PLAN",
    "REFLEX",
    "SHADOW_STEP",
})
_KEY_KEEP_CARDS: frozenset[str] = frozenset({
    "MIRAGE",
    "OUTBREAK",
    "ACCELERANT",
    "WELL_LAID_PLANS",
    "AFTERIMAGE",
    "FOOTWORK",
    "WRAITH_FORM",
    "BLUR",
    "LEG_SWEEP",
    "PIERCING_WAIL",
    "MALAISE",
    "BURST",
    "NIGHTMARE",
    "NOXIOUS_FUMES",
    "ENVENOM",
    "DEADLY_POISON",
    "BUBBLE_BUBBLE",
    "BOUNCING_FLASK",
    "HAZE",
    "SNAKEBITE",
    "CORROSIVE_WAVE",
    "BACKFLIP",
    "DODGE_AND_ROLL",
    "DASH",
    "DEFLECT",
    "ESCAPE_PLAN",
    "ADRENALINE",
    "MASTER_PLANNER",
})

# Packed float32 card metadata table columns (n_card_rows, _SC_CARD_COLS)
_C_POISON_BASE = 0
_C_POISON_UPG = 1
_C_IS_POISON_ST = 2         # single-target direct Poison (DeadlyPoison, PoisonedStab, Snakebite, other)
_C_IS_POISON_AOE = 3        # AoE Poison (Haze, Outbreak)
_C_IS_BUBBLE = 4            # BubbleBubble (conditional: target must already have PoisonPower!)
_C_IS_BOUNCING = 5          # BouncingFlask (3x3 / 3x4 random bounces)
_C_IS_OUTBREAK = 6          # Outbreak (9/12 AoE Poison + immediate Trigger())
_C_IS_ACCELERANT = 7        # Accelerant (+1 / +2 AccelerantPower)
_C_IS_MIRAGE = 8            # Mirage (Block = sum of all alive enemies' Poison)
_C_IS_CORROSIVE = 9         # CorrosiveWave (+2 / +3 AoE Poison per card drawn this turn)
_C_IS_WLP = 10              # WellLaidPlans (full-hand Retain)
_C_IS_DISCARD_ENABLER = 11  # Prepared, Acrobatics, DaggerThrow, Survivor, HiddenDaggers, CalcGamble, StormOfSteel, ShadowStep, Tools
_C_IS_DISCARD_ALL = 12      # CalculatedGamble, StormOfSteel, ShadowStep
_C_IS_HAND_TRICK = 13       # HandTrick (gives Skill single-turn Sly)
_C_IS_MASTER_PLANNER = 14   # MasterPlanner (played Skills gain Sly)
_C_IS_SLY_CANON = 15        # canonical CardKeyword.Sly
_C_IS_REFLEX = 16           # Reflex (+2/+3 draw on Sly discard)
_C_IS_TACTICIAN = 17        # Tactician (+1/+2 energy on Sly discard)
_C_IS_WITHER = 18           # Wither status (3/6/9/12 EOT unpowered burn)
_C_IS_OTHER_JUNK = 19       # non-Wither Status or Curse
_C_IS_BASIC = 20            # Basic Strike or Defend
_C_IS_KEY_KEEP = 21         # high-value keep card (non-Sly Poison/Block/Scaling)
_C_IS_SKILL = 22            # CardType.Skill
_C_GAINS_BLOCK = 23         # catalog gains_block
_C_SHIV_BASE = 24           # Shivs generated (base)
_C_SHIV_UPG = 25            # Shivs generated (upgraded)
_C_IS_SHIV = 26             # Shiv token card itself
_C_IS_STORM_STEEL = 27      # StormOfSteel (generates hand_size - 1 Shivs)
_C_IS_SHIV_PAYOFF = 28      # Accuracy, Envenom, Afterimage, PhantomBlades, InfiniteBlades, SerpentForm, FanOfKnives
_C_IS_DRAW = 29             # immediate draw cards (CorrosiveWave synergy)
_C_IS_BLUR_OR_AI = 30       # Blur / Afterimage / Footwork
_SC_CARD_COLS = 31


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _poison_eot_dmg(p: Tensor, triggers: Tensor) -> Tensor:
    """Exact STS2 v0.114.0 ``PoisonPower`` closed-form damage for ``triggers = 1 + Accelerant`` ticks.

    ``k = min(P, triggers)``; ``sum_{i=0}^{k-1} (P - i) = k*P - k*(k-1)/2``.
    """
    p_pos = p.clamp_min(0.0)
    k = torch.minimum(p_pos, triggers.clamp_min(0.0))
    return k * p_pos - 0.5 * k * (k - 1.0)


def _lookup_id(vocab: Vocab | None, cat: str, *names: str) -> int:
    """Safe vocab ID lookup returning ``0`` (PAD, never matched) when ``vocab`` or all ``names`` are absent."""
    if vocab is None or cat not in vocab.categories:
        return 0
    idx = vocab[cat].index
    for nm in names:
        v = idx.get(nm)
        if v is not None and v > 0:
            return int(v)
    return 0


def build_silent_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build float32 ``(n_card_rows, _SC_CARD_COLS)`` card lookup table purely from catalog/vocab."""
    tbl = np.zeros((n_card_rows, _SC_CARD_COLS), dtype=np.float32)
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    c_idx = vocab["card"].index if "card" in vocab.categories else {}
    idx_to_name = {v: k for k, v in c_idx.items()}

    # 1. Populate catalog-derived attributes for every known card row
    for cid, levels in catalog.entries.get("card", {}).items():
        if not (0 < cid < n_card_rows) or not isinstance(levels, list) or not levels:
            continue
        d0 = levels[0] if isinstance(levels[0], Mapping) else {}
        d1 = levels[1] if len(levels) > 1 and isinstance(levels[1], Mapping) else d0
        nm = idx_to_name.get(cid, "")
        ctype = str(d0.get("type") or "")
        kws0 = d0.get("keywords") or ()
        kws1 = d1.get("keywords") or ()

        if ctype == "Skill":
            tbl[cid, _C_IS_SKILL] = 1.0
        if bool(d0.get("gains_block")):
            tbl[cid, _C_GAINS_BLOCK] = 1.0
        if bool(d0.get("is_basic_strike_or_defend")):
            tbl[cid, _C_IS_BASIC] = 1.0
        if any(str(k) == "Sly" for k in kws0) or any(str(k) == "Sly" for k in kws1):
            tbl[cid, _C_IS_SLY_CANON] = 1.0
        if nm == "WITHER":
            tbl[cid, _C_IS_WITHER] = 1.0
        elif ctype in ("Status", "Curse"):
            tbl[cid, _C_IS_OTHER_JUNK] = 1.0

        # Generic catalog PoisonPower var extraction (for any poison card, overridden cleanly below)
        v0 = d0.get("vars") if isinstance(d0.get("vars"), Mapping) else {}
        v1 = d1.get("vars") if isinstance(d1.get("vars"), Mapping) else v0
        p0_var = v0.get("PoisonPower") if isinstance(v0.get("PoisonPower"), Mapping) else None
        p1_var = v1.get("PoisonPower") if isinstance(v1.get("PoisonPower"), Mapping) else p0_var
        if p0_var is not None and nm not in ("NOXIOUS_FUMES", "ENVENOM", "CONCOCT", "CORROSIVE_WAVE"):
            pb0 = float(p0_var.get("base", 0.0) or 0.0)
            pb1 = float((p1_var or p0_var).get("base", pb0) or pb0)
            rep0 = v0.get("Repeat") if isinstance(v0.get("Repeat"), Mapping) else None
            rep1 = v1.get("Repeat") if isinstance(v1.get("Repeat"), Mapping) else rep0
            if rep0 is not None:
                pb0 *= float(rep0.get("base", 1.0) or 1.0)
            if rep1 is not None:
                pb1 *= float(rep1.get("base", 1.0) or 1.0)
            if pb0 > 0.0 or pb1 > 0.0:
                tbl[cid, _C_POISON_BASE] = pb0
                tbl[cid, _C_POISON_UPG] = pb1
                tgt = str(d0.get("target_type") or "")
                if tgt == "AllEnemies" or nm in _POISON_AOE_CARDS:
                    tbl[cid, _C_IS_POISON_AOE] = 1.0
                elif nm == "BOUNCING_FLASK":
                    tbl[cid, _C_IS_BOUNCING] = 1.0
                elif nm == "BUBBLE_BUBBLE":
                    tbl[cid, _C_IS_BUBBLE] = 1.0
                else:
                    tbl[cid, _C_IS_POISON_ST] = 1.0

    # 2. Exact verified v0.114.0 Silent card roles via vocab name lookup
    def _cid(name: str) -> int:
        v = c_idx.get(name, 0)
        return int(v) if 0 < v < n_card_rows else 0

    for nm, (pb0, pb1) in _POISON_DIRECT_BASE_UPG.items():
        cid = _cid(nm)
        if cid:
            tbl[cid, _C_POISON_BASE] = pb0
            tbl[cid, _C_POISON_UPG] = pb1
            if nm in _POISON_AOE_CARDS:
                tbl[cid, _C_IS_POISON_AOE] = 1.0
                tbl[cid, _C_IS_POISON_ST] = 0.0
            elif nm == "BUBBLE_BUBBLE":
                tbl[cid, _C_IS_BUBBLE] = 1.0
                tbl[cid, _C_IS_POISON_ST] = 0.0
            elif nm == "BOUNCING_FLASK":
                tbl[cid, _C_IS_BOUNCING] = 1.0
                tbl[cid, _C_IS_POISON_ST] = 0.0
            else:
                tbl[cid, _C_IS_POISON_ST] = 1.0

    for nm, col in (
        ("OUTBREAK", _C_IS_OUTBREAK),
        ("ACCELERANT", _C_IS_ACCELERANT),
        ("MIRAGE", _C_IS_MIRAGE),
        ("CORROSIVE_WAVE", _C_IS_CORROSIVE),
        ("WELL_LAID_PLANS", _C_IS_WLP),
        ("HAND_TRICK", _C_IS_HAND_TRICK),
        ("MASTER_PLANNER", _C_IS_MASTER_PLANNER),
        ("REFLEX", _C_IS_REFLEX),
        ("TACTICIAN", _C_IS_TACTICIAN),
        ("WITHER", _C_IS_WITHER),
        ("SHIV", _C_IS_SHIV),
        ("STORM_OF_STEEL", _C_IS_STORM_STEEL),
    ):
        cid = _cid(nm)
        if cid:
            tbl[cid, col] = 1.0
            if nm == "WITHER":
                tbl[cid, _C_IS_OTHER_JUNK] = 0.0

    for nm in _DISCARD_PROMPT_CARDS | _DISCARD_ALL_CARDS | _DISCARD_POWER_CARDS:
        cid = _cid(nm)
        if cid:
            tbl[cid, _C_IS_DISCARD_ENABLER] = 1.0
    for nm in _DISCARD_ALL_CARDS:
        cid = _cid(nm)
        if cid:
            tbl[cid, _C_IS_DISCARD_ALL] = 1.0
    for nm, (sb0, sb1) in _SHIV_GEN_BASE_UPG.items():
        cid = _cid(nm)
        if cid:
            tbl[cid, _C_SHIV_BASE] = sb0
            tbl[cid, _C_SHIV_UPG] = sb1
    for nm in _SHIV_PAYOFF_POWERS:
        cid = _cid(nm)
        if cid:
            tbl[cid, _C_IS_SHIV_PAYOFF] = 1.0
    for nm in _DRAW_CARDS:
        cid = _cid(nm)
        if cid:
            tbl[cid, _C_IS_DRAW] = 1.0
    for nm in _KEY_KEEP_CARDS:
        cid = _cid(nm)
        if cid:
            tbl[cid, _C_IS_KEY_KEEP] = 1.0
    for nm in ("BLUR", "AFTERIMAGE", "FOOTWORK"):
        cid = _cid(nm)
        if cid:
            tbl[cid, _C_IS_BLUR_OR_AI] = 1.0

    return tbl


class SilentControlV1Module(nn.Module):
    """Zero-initialized 3-branch Silent tactical residual module attached to :class:`~spire.model.SpireNet`."""

    _card_tbl: Tensor

    def __init__(
        self,
        layout: TokenLayout,
        d_model: int,
        catalog: Catalog | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self._n_card_rows = layout.regions["card"][1]
        vocab = None if catalog is None else catalog.vocab

        # Static non-persistent card metadata table (zero hardcoded raw IDs)
        card_tbl = build_silent_card_table(catalog, self._n_card_rows)
        self.register_buffer("_card_tbl", torch.from_numpy(card_tbl), persistent=False)

        # Vocab lookups: Powers
        self._id_pw_poison = _lookup_id(vocab, "power", "POISON_POWER")
        self._id_pw_accelerant = _lookup_id(vocab, "power", "ACCELERANT_POWER")
        self._id_pw_artifact = _lookup_id(vocab, "power", "ARTIFACT_POWER")
        self._id_pw_wlp = _lookup_id(vocab, "power", "WELL_LAID_PLANS_POWER")
        self._id_pw_retain_hand = _lookup_id(vocab, "power", "RETAIN_HAND_POWER")
        self._id_pw_wp = _lookup_id(vocab, "power", "WITHERING_PRESENCE_POWER")
        self._id_pw_enrage = _lookup_id(vocab, "power", "ENRAGE_POWER")
        self._id_pw_afterimage = _lookup_id(vocab, "power", "AFTERIMAGE_POWER")
        self._id_pw_blur = _lookup_id(vocab, "power", "BLUR_POWER")
        self._id_pw_accuracy = _lookup_id(vocab, "power", "ACCURACY_POWER")
        self._id_pw_envenom = _lookup_id(vocab, "power", "ENVENOM_POWER")
        self._id_pw_phantom = _lookup_id(vocab, "power", "PHANTOM_BLADES_POWER")
        self._id_pw_serpent = _lookup_id(vocab, "power", "SERPENT_FORM_POWER")
        self._id_pw_corrosive = _lookup_id(vocab, "power", "CORROSIVE_WAVE_POWER")
        self._id_pw_burst = _lookup_id(vocab, "power", "BURST_POWER")
        self._id_pw_master_planner = _lookup_id(vocab, "power", "MASTER_PLANNER_POWER")

        # Vocab lookups: Monsters (resolved to Ent.CREATURE derived "model" global embedding ID)
        enemy_off = int(layout.creature_off[int(CreatureKind.ENEMY)])
        enemy_rows = int(layout.creature_rows[int(CreatureKind.ENEMY)])
        q_mid = _lookup_id(vocab, "monster", "QUEEN")
        a_mid = _lookup_id(vocab, "monster", "TORCH_HEAD_AMALGAM")
        self._cr_model_queen = (enemy_off + q_mid) if (0 < q_mid < enemy_rows) else 0
        self._cr_model_amalgam = (enemy_off + a_mid) if (0 < a_mid < enemy_rows) else 0

        # Vocab lookups: Prompt keys for combat Zone.CHOICE
        self._pk_to_discard = _lookup_id(vocab, "prompt_key", "card_selection/TO_DISCARD")
        self._pk_mock_discard = _lookup_id(vocab, "prompt_key", "cards/MOCK_SKILL_CARD.discardSelectionPrompt")
        self._pk_gamblers_brew = _lookup_id(vocab, "prompt_key", "potions/GAMBLERS_BREW.selectionScreenPrompt")
        self._pk_gambling_chip = _lookup_id(vocab, "prompt_key", "relics/GAMBLING_CHIP.selectionScreenPrompt")
        self._pk_hand_trick = _lookup_id(vocab, "prompt_key", "cards/HAND_TRICK.selectionScreenPrompt")
        self._pk_nightmare = _lookup_id(vocab, "prompt_key", "cards/NIGHTMARE.selectionScreenPrompt")
        self._pk_choose_card = _lookup_id(vocab, "prompt_key", "gameplay_ui/CHOOSE_CARD_HEADER")
        self._pk_choose_card_upg = _lookup_id(vocab, "prompt_key", "gameplay_ui/CHOOSE_CARD_UPGRADE_HEADER")

        # Schema slot indices from TokenLayout
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)
        self._g_kind_sub = layout.derived_slot[Ent.GLOBAL]["kind_sub"]

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._dec_kind = layout.slot(Ent.DECISION, G.KIND)
        self._dec_prompt_key = layout.slot(Ent.DECISION, G.PROMPT_KEY)
        self._dec_sel_max = layout.slot(Ent.DECISION, G.SEL_MAX)
        self._dec_sel_cnt = layout.slot(Ent.DECISION, G.SEL_COUNT)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_hand_cnt = layout.slot(Ent.SEAT, SeatCol.HAND_COUNT)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)
        self._c_unplay = layout.slot(Ent.CARD, CardCol.UNPLAYABLE_REASON)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_model = layout.derived_slot[Ent.CREATURE]["model"]
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cr_hit = layout.slot(Ent.CREATURE, CreatureCol.HITTABLE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._in_hits = layout.slot(Ent.INTENT, IntentCol.HITS)
        self._in_dmg0 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0)
        self._in_dmg1 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1)
        self._in_dmg2 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2)
        self._in_dmg3 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3)

        # Branch 1: Zone.HAND Ent.CARD (28 -> 64 -> d_model @ 0.0)
        self.hand_ln = nn.LayerNorm(SILENT_HAND_DIM, elementwise_affine=False)
        self.hand_in = nn.Linear(SILENT_HAND_DIM, SILENT_HAND_HIDDEN)
        self.hand_out = nn.Linear(SILENT_HAND_HIDDEN, self.d_model, bias=False)

        # Branch 2: Combat Zone.CHOICE Ent.CARD (16 -> 64 -> d_model @ 0.0)
        self.choice_ln = nn.LayerNorm(SILENT_CHOICE_DIM, elementwise_affine=False)
        self.choice_in = nn.Linear(SILENT_CHOICE_DIM, SILENT_CHOICE_HIDDEN)
        self.choice_out = nn.Linear(SILENT_CHOICE_HIDDEN, self.d_model, bias=False)

        # Branch 3: Ent.CREATURE living enemies (10 -> 48 -> d_model @ 0.0)
        self.cre_ln = nn.LayerNorm(SILENT_CRE_DIM, elementwise_affine=False)
        self.cre_in = nn.Linear(SILENT_CRE_DIM, SILENT_CRE_HIDDEN)
        self.cre_out = nn.Linear(SILENT_CRE_HIDDEN, self.d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact output projection parameter names (relative to this module) initialized to zero."""
        return ("hand_out.weight", "choice_out.weight", "cre_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic init independent of global RNG; all 3 output projections start at exact 0.0."""
        g = torch.Generator().manual_seed(SILENT_CONTROL_V1_INIT_SEED)
        for lin_in, lin_out in (
            (self.hand_in, self.hand_out),
            (self.choice_in, self.choice_out),
            (self.cre_in, self.cre_out),
        ):
            lin_in.weight.copy_(torch.empty(lin_in.weight.shape).normal_(0.0, init_std, generator=g))
            lin_in.bias.zero_()
            lin_out.weight.zero_()

    def _accum_pw_int(
        self,
        src_types: Tensor,
        src_raw: Tensor,
        src_owner: Tensor,
        is_act_player_flat: Tensor,
        is_foe_alive_flat: Tensor,
        act_seat_b: Tensor,
        B: int,
        T: int,
        BT: int,
        player_pw_b: Tensor,
        foe_pw_bt_flat: Tensor,
        foe_wp_min_flat: Tensor,
        incoming_dmg_b: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Accumulate player powers, enemy powers, enemy min WP, and incoming attack dmg from kids or tokens."""
        dev = src_types.device
        M = src_types.shape[0]
        sink = _SC_SINK if dev.type == "cuda" else 1
        sink_b_rows = B + (torch.arange(M, device=dev) & (sink - 1))
        sink_bt_rows = BT + (torch.arange(M, device=dev) & (sink - 1))

        own_valid = (src_owner >= 0) & (src_owner < BT)
        own_safe = torch.where(own_valid, src_owner, 0)
        b_src = (own_safe // T).clamp(0, B - 1)

        is_pw = (src_types == int(Ent.POWER)) & own_valid
        pw_pid = src_raw[:, self._pw_pid].long()
        pw_amt = src_raw[:, self._pw_amt].float().clamp_min(0.0)
        pw_on_p = is_pw & is_act_player_flat[own_safe]
        pw_on_e = is_pw & is_foe_alive_flat[own_safe]

        def _peq(pid: int) -> Tensor:
            return (pw_pid > 0) & (pw_pid == pid)

        # Player powers (11 dims)
        wlp_match = _peq(self._id_pw_wlp) | _peq(self._id_pw_retain_hand)
        p_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_accelerant), pw_amt, 0.0),
                torch.where(wlp_match, pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_afterimage), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_blur), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_accuracy), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_envenom), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_phantom), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_serpent), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_corrosive), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_burst), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_master_planner), pw_amt.clamp_min(1.0), 0.0),
            ],
            dim=1,
        ) * pw_on_p.float().unsqueeze(1)
        player_pw_b = player_pw_b + torch.zeros((B + sink, 11), device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_p, b_src, sink_b_rows), p_vals
        )[:B]

        # Per-enemy powers (3 additive dims: Poison, Artifact, Enrage)
        e_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_poison), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_artifact), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_enrage), pw_amt, 0.0),
            ],
            dim=1,
        ) * pw_on_e.float().unsqueeze(1)
        foe_pw_bt_flat = foe_pw_bt_flat + torch.zeros((BT + sink, 3), device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_e, own_safe, sink_bt_rows), e_vals
        )[:BT]

        # Per-enemy min WitheringPresence CardsLeft (positive amounts only)
        is_wp_e = pw_on_e & _peq(self._id_pw_wp) & (pw_amt > 0.0)
        wp_buf = torch.full((BT + sink,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
            0,
            torch.where(is_wp_e, own_safe, sink_bt_rows),
            torch.where(is_wp_e, pw_amt, 999.0),
            reduce="amin",
            include_self=True,
        )[:BT]
        foe_wp_min_flat = torch.minimum(foe_wp_min_flat, wp_buf)

        # Incoming attack damage targeting acting seat from living enemies
        is_int_e = (src_types == int(Ent.INTENT)) & own_valid & is_foe_alive_flat[own_safe]
        seat_s = act_seat_b[b_src]
        d0 = src_raw[:, self._in_dmg0].float()
        d1 = src_raw[:, self._in_dmg1].float()
        d2 = src_raw[:, self._in_dmg2].float()
        d3 = src_raw[:, self._in_dmg3].float()
        dmg_s = torch.where(
            seat_s == 0,
            d0,
            torch.where(seat_s == 1, d1, torch.where(seat_s == 2, d2, d3)),
        ).clamp_min(0.0)
        hits_s = src_raw[:, self._in_hits].float().clamp_min(1.0)
        inc_s = torch.where(is_int_e & (dmg_s > 0.0), dmg_s * hits_s, 0.0)
        incoming_dmg_b = incoming_dmg_b + torch.zeros(B + sink, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_int_e, b_src, sink_b_rows), inc_s
        )[:B]

        return player_pw_b, foe_pw_bt_flat, foe_wp_min_flat, incoming_dmg_b

    def extract_features(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        kid_types: Tensor | None,
        kid_raw: Tensor | None,
        kid_owner: Tensor | None,
        T: int,
        BT: int,
        B: int,
        dtype: torch.dtype,
        *,
        tok_owner: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad 3-branch Silent feature & active-mask extraction.

        Returns ONLY flat ``(BT, F)`` / ``(BT,)`` tensors:
        ``(hand_feats, hand_mask, choice_feats, choice_mask, cre_feats, cre_mask)`` in ``dtype``.
        """
        dev = tok_types.device
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)
            t_idx = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0)

            # ---- 1. GLOBAL / DECISION / SEAT context (B,) ----
            is_glob_bt = tt == int(Ent.GLOBAL)
            in_combat_b = torch.where(is_glob_bt, tr[:, :, self._g_in_combat].long(), 0).sum(dim=1) > 0
            combat_round_b = (
                torch.where(is_glob_bt, tr[:, :, self._g_round].float().clamp_min(1.0), 0.0).sum(dim=1).clamp_min(1.0)
            )
            next_wither_dmg_b = 3.0 * (1.0 + torch.floor((combat_round_b - 1.0).clamp_min(0.0) / 3.0))
            kind_sub_b = torch.where(is_glob_bt, tr[:, :, self._g_kind_sub].long(), 0).sum(dim=1) & 15

            is_dec_bt = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)
            dec_kind_b = torch.where(is_dec_bt, tr[:, :, self._dec_kind].long(), 0).sum(dim=1)
            is_card_select_b = dec_kind_b == int(Kind.CARD_SELECT)
            pk_b = torch.where(is_dec_bt, tr[:, :, self._dec_prompt_key].long(), 0).sum(dim=1)
            sel_max_b = torch.where(is_dec_bt, tr[:, :, self._dec_sel_max].float().clamp_min(0.0), 0.0).sum(dim=1)
            sel_cnt_b = torch.where(is_dec_bt, tr[:, :, self._dec_sel_cnt].float().clamp_min(0.0), 0.0).sum(dim=1)
            sel_rem_norm_b = ((sel_max_b - sel_cnt_b).clamp_min(0.0) / 5.0).clamp(0.0, 2.0)

            def _pkeq(pid: int) -> Tensor:
                return (pk_b > 0) & (pk_b == pid)

            is_discard_prompt_b = (
                _pkeq(self._pk_to_discard)
                | _pkeq(self._pk_mock_discard)
                | _pkeq(self._pk_gamblers_brew)
                | _pkeq(self._pk_gambling_chip)
                | (is_card_select_b & (kind_sub_b == int(CardSelectSub.HAND_DISCARD)))
            )
            is_hand_trick_prompt_b = _pkeq(self._pk_hand_trick)
            is_positive_pick_prompt_b = (
                is_hand_trick_prompt_b
                | _pkeq(self._pk_nightmare)
                | _pkeq(self._pk_choose_card)
                | _pkeq(self._pk_choose_card_upg)
                | (
                    is_card_select_b
                    & ((kind_sub_b == int(CardSelectSub.CHOOSE_A_CARD)) | (kind_sub_b == int(CardSelectSub.COMBAT_PILE)))
                )
            )

            is_act_seat_bt = (tt == int(Ent.SEAT)) & (tr[:, :, self._s_seat].long() == act_seat_b1)
            act_energy_b = torch.where(is_act_seat_bt, tr[:, :, self._s_energy].float().clamp_min(0.0), 0.0).sum(dim=1)
            act_block_b = torch.where(is_act_seat_bt, tr[:, :, self._s_block].float().clamp_min(0.0), 0.0).sum(dim=1)
            seat_hand_cnt_b = torch.where(
                is_act_seat_bt, tr[:, :, self._s_hand_cnt].float().clamp_min(0.0), 0.0
            ).sum(dim=1)

            # ---- 2. Creatures + Powers + Intents ----
            is_act_player_flat = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.PLAYER))
                & (tr[:, :, self._cr_seat].long() == act_seat_b1)
            ).reshape(BT)

            foe_hp_bt = tr[:, :, self._cr_hp].float()
            is_foe_alive_bt = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.ENEMY))
                & (tr[:, :, self._cr_alive] == 1)
                & (foe_hp_bt > 0.0)
                & in_combat_b.unsqueeze(1)
            )
            is_foe_hittable_bt = is_foe_alive_bt & (tr[:, :, self._cr_hit] == 1)
            is_foe_alive_flat = is_foe_alive_bt.reshape(BT)

            player_pw_b = torch.zeros((B, 11), device=dev, dtype=torch.float32)
            foe_pw_flat = torch.zeros((BT, 3), device=dev, dtype=torch.float32)
            foe_wp_min_flat = torch.full((BT,), 999.0, device=dev, dtype=torch.float32)
            incoming_dmg_b = torch.zeros(B, device=dev, dtype=torch.float32)

            if kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0:
                player_pw_b, foe_pw_flat, foe_wp_min_flat, incoming_dmg_b = self._accum_pw_int(
                    kid_types, kid_raw, kid_owner, is_act_player_flat, is_foe_alive_flat,
                    act_seat_b, B, T, BT, player_pw_b, foe_pw_flat, foe_wp_min_flat, incoming_dmg_b,
                )
            if tok_owner is not None:
                player_pw_b, foe_pw_flat, foe_wp_min_flat, incoming_dmg_b = self._accum_pw_int(
                    tok_types, tok_raw, tok_owner, is_act_player_flat, is_foe_alive_flat,
                    act_seat_b, B, T, BT, player_pw_b, foe_pw_flat, foe_wp_min_flat, incoming_dmg_b,
                )

            acc_b = player_pw_b[:, 0]
            wlp_active_b = (player_pw_b[:, 1] > 0.5).float()
            afterimage_amt_b = player_pw_b[:, 2]
            blur_amt_b = player_pw_b[:, 3]
            accuracy_amt_b = player_pw_b[:, 4]
            envenom_amt_b = player_pw_b[:, 5]
            phantom_amt_b = player_pw_b[:, 6]
            serpent_amt_b = player_pw_b[:, 7]
            corrosive_amt_b = player_pw_b[:, 8]
            burst_amt_b = player_pw_b[:, 9]
            master_planner_b = (player_pw_b[:, 10] > 0.5).float()

            foe_pw_bt = foe_pw_flat.view(B, T, 3)
            p_e = foe_pw_bt[:, :, 0]
            art_e = foe_pw_bt[:, :, 1]
            enr_e = foe_pw_bt[:, :, 2]
            wp_e = foe_wp_min_flat.view(B, T)
            has_wp_e = is_foe_alive_bt & (wp_e < 900.0)

            # ---- 3. Exact Closed-Form Poison + Accelerant + Outbreak + Mirage Math ----
            trig_now_b1 = (1.0 + acc_b).unsqueeze(1)
            eot_now_e = torch.where(is_foe_alive_bt, _poison_eot_dmg(p_e, trig_now_b1), 0.0)
            foe_poison_lethal_e = is_foe_alive_bt & (eot_now_e >= foe_hp_bt)

            n_valid_foes_b = is_foe_hittable_bt.float().sum(dim=1)
            has_valid_foe_b = n_valid_foes_b > 0.5
            all_foes_poison_lethal_b = has_valid_foe_b & (~(is_foe_hittable_bt & (~foe_poison_lethal_e))).all(dim=1)
            total_poison_alive_b = torch.where(is_foe_alive_bt, p_e, 0.0).sum(dim=1)

            foe_no_art_bt = is_foe_hittable_bt & (art_e <= 0.5)
            n_no_art_foes_b = foe_no_art_bt.float().sum(dim=1)
            all_foes_have_art_b = has_valid_foe_b & (n_no_art_foes_b < 0.5)
            any_foe_poisoned_no_art_b = (foe_no_art_bt & (p_e > 0.5)).any(dim=1)
            single_foe_art_b = torch.where(is_foe_hittable_bt, art_e, 0.0).sum(dim=1)

            # Best unblocked enemy targets for single-target Poison cards (no loops):
            # (a) highest-Poison unblocked non-lethal foe (fallback: highest-Poison unblocked foe) for max EOT delta
            cand_st_nonlethal = foe_no_art_bt & (~foe_poison_lethal_e)
            has_st_nl_b = cand_st_nonlethal.any(dim=1)
            cand_st_dmg = torch.where(has_st_nl_b.unsqueeze(1), cand_st_nonlethal, foe_no_art_bt)
            max_p_st_b = torch.where(cand_st_dmg, p_e, 0.0).amax(dim=1)

            # (b) closest-to-poison-lethal unblocked non-lethal foe (min HP - eot_now) for exact lethal flip
            hp_def_e = (foe_hp_bt - eot_now_e).clamp_min(0.0)
            min_def_st_b = torch.where(cand_st_nonlethal, hp_def_e, 1e9).amin(dim=1)
            is_close_st = cand_st_nonlethal & (hp_def_e <= min_def_st_b.unsqueeze(1) + 0.5)
            first_close_st = torch.where(is_close_st, t_idx, T + 1).amin(dim=1)
            sel_close_st = is_close_st & (t_idx == first_close_st.unsqueeze(1))
            p_close_st_b = torch.where(sel_close_st, p_e, 0.0).sum(dim=1)
            hp_close_st_b = torch.where(sel_close_st, foe_hp_bt, 0.0).sum(dim=1)

            # (c) same for BubbleBubble (requires foe already has PoisonPower AND no Artifact)
            cand_bub_nl = cand_st_nonlethal & (p_e > 0.5)
            has_bub_nl_b = cand_bub_nl.any(dim=1)
            cand_bub_dmg = torch.where(has_bub_nl_b.unsqueeze(1), cand_bub_nl, foe_no_art_bt & (p_e > 0.5))
            max_p_bub_b = torch.where(cand_bub_dmg, p_e, 0.0).amax(dim=1)
            min_def_bub_b = torch.where(cand_bub_nl, hp_def_e, 1e9).amin(dim=1)
            is_close_bub = cand_bub_nl & (hp_def_e <= min_def_bub_b.unsqueeze(1) + 0.5)
            first_close_bub = torch.where(is_close_bub, t_idx, T + 1).amin(dim=1)
            sel_close_bub = is_close_bub & (t_idx == first_close_bub.unsqueeze(1))
            p_close_bub_b = torch.where(sel_close_bub, p_e, 0.0).sum(dim=1)
            hp_close_bub_b = torch.where(sel_close_bub, foe_hp_bt, 0.0).sum(dim=1)

            # Exact multi-enemy AoE / Accelerant vectors (Outbreak 9/12, Haze 4/6, Accelerant +1/+2)
            trig_ob_b1 = 2.0 * trig_now_b1
            p_ob0 = torch.where(art_e <= 0.5, p_e + 9.0, p_e)
            dmg_ob0_e = torch.where(is_foe_hittable_bt, _poison_eot_dmg(p_ob0, trig_ob_b1), 0.0)
            ob0_total_b = dmg_ob0_e.sum(dim=1)
            ob0_delta_b = (dmg_ob0_e - eot_now_e).clamp_min(0.0).sum(dim=1)
            ob0_lethal_b = (is_foe_hittable_bt & (~foe_poison_lethal_e) & (dmg_ob0_e >= foe_hp_bt)).any(dim=1)
            ob0_mirage_delta_b = torch.where(
                is_foe_hittable_bt, p_ob0 - torch.minimum(p_ob0, trig_now_b1) - p_e, 0.0
            ).sum(dim=1)

            p_ob1 = torch.where(art_e <= 0.5, p_e + 12.0, p_e)
            dmg_ob1_e = torch.where(is_foe_hittable_bt, _poison_eot_dmg(p_ob1, trig_ob_b1), 0.0)
            ob1_total_b = dmg_ob1_e.sum(dim=1)
            ob1_delta_b = (dmg_ob1_e - eot_now_e).clamp_min(0.0).sum(dim=1)
            ob1_lethal_b = (is_foe_hittable_bt & (~foe_poison_lethal_e) & (dmg_ob1_e >= foe_hp_bt)).any(dim=1)
            ob1_mirage_delta_b = torch.where(
                is_foe_hittable_bt, p_ob1 - torch.minimum(p_ob1, trig_now_b1) - p_e, 0.0
            ).sum(dim=1)

            p_hz0 = torch.where(art_e <= 0.5, p_e + 4.0, p_e)
            dmg_hz0_e = torch.where(is_foe_hittable_bt, _poison_eot_dmg(p_hz0, trig_now_b1), 0.0)
            hz0_delta_b = (dmg_hz0_e - eot_now_e).clamp_min(0.0).sum(dim=1)
            hz0_lethal_b = (is_foe_hittable_bt & (~foe_poison_lethal_e) & (dmg_hz0_e >= foe_hp_bt)).any(dim=1)

            p_hz1 = torch.where(art_e <= 0.5, p_e + 6.0, p_e)
            dmg_hz1_e = torch.where(is_foe_hittable_bt, _poison_eot_dmg(p_hz1, trig_now_b1), 0.0)
            hz1_delta_b = (dmg_hz1_e - eot_now_e).clamp_min(0.0).sum(dim=1)
            hz1_lethal_b = (is_foe_hittable_bt & (~foe_poison_lethal_e) & (dmg_hz1_e >= foe_hp_bt)).any(dim=1)

            dmg_ac1_e = torch.where(is_foe_alive_bt, _poison_eot_dmg(p_e, trig_now_b1 + 1.0), 0.0)
            ac1_delta_b = (dmg_ac1_e - eot_now_e).clamp_min(0.0).sum(dim=1)
            ac1_lethal_b = (is_foe_alive_bt & (~foe_poison_lethal_e) & (dmg_ac1_e >= foe_hp_bt)).any(dim=1)

            dmg_ac2_e = torch.where(is_foe_alive_bt, _poison_eot_dmg(p_e, trig_now_b1 + 2.0), 0.0)
            ac2_delta_b = (dmg_ac2_e - eot_now_e).clamp_min(0.0).sum(dim=1)
            ac2_lethal_b = (is_foe_alive_bt & (~foe_poison_lethal_e) & (dmg_ac2_e >= foe_hp_bt)).any(dim=1)

            # Boss / Queen / Enrage / WitheringPresence enemy context
            cr_model_bt = tr[:, :, self._cr_model].long()
            is_queen_bt = is_foe_alive_bt & (self._cr_model_queen > 0) & (cr_model_bt == self._cr_model_queen)
            has_queen_b = is_queen_bt.any(dim=1)
            is_amalgam_bt = is_foe_alive_bt & (self._cr_model_amalgam > 0) & (cr_model_bt == self._cr_model_amalgam)
            queen_tag_bt = torch.where(
                is_amalgam_bt & has_queen_b.unsqueeze(1),
                1.0,
                torch.where(is_queen_bt, -1.0, 0.0),
            )
            foe_enrage_max_b = torch.where(is_foe_alive_bt, enr_e, 0.0).amax(dim=1)
            foe_enrage_active_b = (foe_enrage_max_b > 0.5).float()
            wp_min_b = torch.where(has_wp_e, wp_e, 999.0).amin(dim=1)
            has_wp_b = wp_min_b < 900.0

            # ---- 4. Shared Card Table Lookup on ALL Token Rows (B, T) ----
            c_id_bt = tr[:, :, self._c_id].long().clamp(0, self._n_card_rows - 1)
            cm = self._card_tbl[c_id_bt]  # (B, T, _SC_CARD_COLS)
            c_upg_bt = (tr[:, :, self._c_upg] > 0).float()
            c_ecost_bt = tr[:, :, self._c_ecost].float().clamp(0.0, 5.0)
            c_ecost_raw = tr[:, :, self._c_ecost].float()
            c_costs_x = ((tr[:, :, self._c_cflags].int() & int(CostFlag.COSTS_X)) != 0)
            c_kw_bt = tr[:, :, self._c_kw].int()
            c_hflags_bt = tr[:, :, self._c_hflags].int()
            c_unplay_bt = tr[:, :, self._c_unplay].int()

            is_sly_rt_bt = (((c_kw_bt >> _KW_BIT_SLY) & 1) != 0) | (cm[:, :, _C_IS_SLY_CANON] > 0.5)
            is_sly_f = is_sly_rt_bt.float()
            is_unplay_kw = ((c_kw_bt >> _KW_BIT_UNPLAYABLE) & 1) != 0

            # ---- 5. Branch 1: Acting-Seat Zone.HAND Ent.CARD (28 dims) ----
            is_hand_bt = (
                (tt == int(Ent.CARD))
                & (tr[:, :, self._c_zone] == int(Zone.HAND))
                & (tr[:, :, self._c_seat].long() == act_seat_b1)
                & in_combat_b.unsqueeze(1)
            )
            is_hand_f = is_hand_bt.float()
            can_play_bt = is_hand_bt & ((c_hflags_bt & int(HandFlag.CAN_PLAY)) != 0)
            can_play_f = can_play_bt.float()
            glow_gold_f = (((c_hflags_bt & int(HandFlag.GLOW_GOLD)) != 0) & is_hand_bt).float()

            hand_size_b = torch.maximum(is_hand_f.sum(dim=1), seat_hand_cnt_b).clamp(0.0, 12.0)
            hand_wither_cnt_b = (is_hand_f * cm[:, :, _C_IS_WITHER]).sum(dim=1)
            hand_sly_cnt_b = (is_hand_f * is_sly_f).sum(dim=1)
            hand_sly_cost_sum_b = (is_hand_f * is_sly_f * c_ecost_bt).sum(dim=1)
            hand_reflex_cnt_b = (is_hand_f * cm[:, :, _C_IS_REFLEX]).sum(dim=1)
            hand_tactician_cnt_b = (is_hand_f * cm[:, :, _C_IS_TACTICIAN]).sum(dim=1)
            hand_draw_cnt_b = (is_hand_f * cm[:, :, _C_IS_DRAW]).sum(dim=1)
            hand_non_sly_skill_cost_b = (is_hand_f * cm[:, :, _C_IS_SKILL] * (1.0 - is_sly_f) * c_ecost_bt).sum(dim=1)
            has_playable_mirage_b = (can_play_bt & (cm[:, :, _C_IS_MIRAGE] > 0.5)).any(dim=1).float()
            has_playable_bubble_b = (can_play_bt & (cm[:, :, _C_IS_BUBBLE] > 0.5)).any(dim=1).float()
            has_playable_cw_b = (can_play_bt & (cm[:, :, _C_IS_CORROSIVE] > 0.5)).any(dim=1).float()
            has_playable_disc_b = (can_play_bt & (cm[:, :, _C_IS_DISCARD_ENABLER] > 0.5)).any(dim=1).float()

            # Per-card poison amount & exact EOT delta / lethal flip
            c_pois_amt = torch.where(c_upg_bt > 0.5, cm[:, :, _C_POISON_UPG], cm[:, :, _C_POISON_BASE])
            is_st_p = cm[:, :, _C_IS_POISON_ST] > 0.5
            is_aoe_p = cm[:, :, _C_IS_POISON_AOE] > 0.5
            is_bub = cm[:, :, _C_IS_BUBBLE] > 0.5
            is_bnc = cm[:, :, _C_IS_BOUNCING] > 0.5
            is_ob = cm[:, :, _C_IS_OUTBREAK] > 0.5
            is_acc = cm[:, :, _C_IS_ACCELERANT] > 0.5
            is_mir = cm[:, :, _C_IS_MIRAGE] > 0.5
            is_cw = cm[:, :, _C_IS_CORROSIVE] > 0.5
            is_haze = is_aoe_p & (~is_ob)

            # Single-target poison effective add (0 if all foes have Artifact)
            st_eff_add = torch.where(all_foes_have_art_b.unsqueeze(1), 0.0, c_pois_amt)
            st_delta = (
                _poison_eot_dmg(max_p_st_b.unsqueeze(1) + st_eff_add, trig_now_b1)
                - _poison_eot_dmg(max_p_st_b.unsqueeze(1), trig_now_b1)
            ).clamp_min(0.0)
            st_lethal = (
                has_st_nl_b.unsqueeze(1)
                & (st_eff_add > 0.0)
                & (_poison_eot_dmg(p_close_st_b.unsqueeze(1) + st_eff_add, trig_now_b1) >= hp_close_st_b.unsqueeze(1))
            )

            # BubbleBubble (requires poisoned unblocked target!)
            bub_eff_add = torch.where(any_foe_poisoned_no_art_b.unsqueeze(1), c_pois_amt, 0.0)
            bub_delta = (
                _poison_eot_dmg(max_p_bub_b.unsqueeze(1) + bub_eff_add, trig_now_b1)
                - _poison_eot_dmg(max_p_bub_b.unsqueeze(1), trig_now_b1)
            ).clamp_min(0.0)
            bub_lethal = (
                has_bub_nl_b.unsqueeze(1)
                & (bub_eff_add > 0.0)
                & (_poison_eot_dmg(p_close_bub_b.unsqueeze(1) + bub_eff_add, trig_now_b1) >= hp_close_bub_b.unsqueeze(1))
            )

            # BouncingFlask (3x3 / 3x4 bounces; exact against single enemy w/ Artifact, expected across multi-foe)
            bnc_bounces = torch.where(c_upg_bt > 0.5, 4.0, 3.0)
            is_single_foe_b1 = (n_valid_foes_b > 0.5).unsqueeze(1) & (n_valid_foes_b < 1.5).unsqueeze(1)
            bnc_single_add = 3.0 * (bnc_bounces - single_foe_art_b.unsqueeze(1)).clamp_min(0.0)
            bnc_multi_add = torch.where(
                n_no_art_foes_b.unsqueeze(1) > 0.5,
                (3.0 * bnc_bounces) / n_valid_foes_b.unsqueeze(1).clamp_min(1.0),
                0.0,
            )
            bnc_eff_add = torch.where(is_single_foe_b1, bnc_single_add, bnc_multi_add)
            bnc_delta = (
                _poison_eot_dmg(max_p_st_b.unsqueeze(1) + bnc_eff_add, trig_now_b1)
                - _poison_eot_dmg(max_p_st_b.unsqueeze(1), trig_now_b1)
            ).clamp_min(0.0) * torch.where(is_single_foe_b1, 1.0, n_no_art_foes_b.unsqueeze(1).clamp_min(1.0))
            bnc_lethal = (
                has_st_nl_b.unsqueeze(1)
                & (bnc_eff_add > 0.0)
                & (_poison_eot_dmg(p_close_st_b.unsqueeze(1) + bnc_eff_add, trig_now_b1) >= hp_close_st_b.unsqueeze(1))
            )

            # Outbreak / Haze / Accelerant exact multi-enemy lookup by upgrade level
            ob_delta = torch.where(c_upg_bt > 0.5, ob1_delta_b.unsqueeze(1), ob0_delta_b.unsqueeze(1))
            ob_total = torch.where(c_upg_bt > 0.5, ob1_total_b.unsqueeze(1), ob0_total_b.unsqueeze(1))
            ob_lethal = torch.where(c_upg_bt > 0.5, ob1_lethal_b.unsqueeze(1), ob0_lethal_b.unsqueeze(1))
            ob_mirage_delta = torch.where(
                c_upg_bt > 0.5, ob1_mirage_delta_b.unsqueeze(1), ob0_mirage_delta_b.unsqueeze(1)
            )

            hz_delta = torch.where(c_upg_bt > 0.5, hz1_delta_b.unsqueeze(1), hz0_delta_b.unsqueeze(1))
            hz_lethal = torch.where(c_upg_bt > 0.5, hz1_lethal_b.unsqueeze(1), hz0_lethal_b.unsqueeze(1))

            ac_delta = torch.where(c_upg_bt > 0.5, ac2_delta_b.unsqueeze(1), ac1_delta_b.unsqueeze(1))
            ac_lethal = torch.where(c_upg_bt > 0.5, ac2_lethal_b.unsqueeze(1), ac1_lethal_b.unsqueeze(1))

            card_eot_delta = (
                torch.where(is_st_p, st_delta, 0.0)
                + torch.where(is_bub, bub_delta, 0.0)
                + torch.where(is_bnc, bnc_delta, 0.0)
                + torch.where(is_haze, hz_delta, 0.0)
                + torch.where(is_ob, ob_delta, 0.0)
                + torch.where(is_acc, ac_delta, 0.0)
            )
            card_triggers_lethal = (
                (is_st_p & st_lethal)
                | (is_bub & bub_lethal)
                | (is_bnc & bnc_lethal)
                | (is_haze & hz_lethal)
                | (is_ob & ob_lethal)
                | (is_acc & ac_lethal)
            ).float()

            # Poison blocked by Artifact (or BubbleBubble whiffing because no poisoned foe exists)
            card_poison_blocked = (
                ((is_st_p | is_haze) & all_foes_have_art_b.unsqueeze(1))
                | (is_bub & (~any_foe_poisoned_no_art_b.unsqueeze(1)) & has_valid_foe_b.unsqueeze(1))
                | (is_bnc & all_foes_have_art_b.unsqueeze(1) & (bnc_eff_add <= 0.0))
                | (is_ob & all_foes_have_art_b.unsqueeze(1) & (total_poison_alive_b.unsqueeze(1) <= 0.5))
            ).float()

            # Mirage ordering: net total enemy Poison added by each card
            card_mirage_poison_add = (
                torch.where(is_st_p, st_eff_add, 0.0)
                + torch.where(is_bub, bub_eff_add, 0.0)
                + torch.where(is_bnc, torch.where(is_single_foe_b1, bnc_single_add, 3.0 * bnc_bounces * (n_no_art_foes_b.unsqueeze(1) / n_valid_foes_b.unsqueeze(1).clamp_min(1.0))), 0.0)
                + torch.where(is_haze, c_pois_amt * n_no_art_foes_b.unsqueeze(1), 0.0)
            )
            # Playable non-Outbreak Poison cards in hand -> extra Block waiting for Mirage!
            hand_add_poison_b = (can_play_f * card_mirage_poison_add).sum(dim=1)
            card_mirage_signed_delta = card_mirage_poison_add + torch.where(is_ob, ob_mirage_delta, 0.0)
            bubble_unlock_boost = (
                (is_st_p | is_haze | is_bnc)
                & (~all_foes_have_art_b.unsqueeze(1))
                & (~any_foe_poisoned_no_art_b.unsqueeze(1))
                & (has_playable_bubble_b.unsqueeze(1) > 0.5)
            ).float()
            play_poison_before_mirage = (
                has_playable_mirage_b.unsqueeze(1) * _symlog(card_mirage_signed_delta) + 0.5 * bubble_unlock_boost
            )

            # CorrosiveWave <-> Draw ordering
            is_draw_f = cm[:, :, _C_IS_DRAW]
            cw_draw_order = (
                torch.where(is_cw, (hand_draw_cnt_b.unsqueeze(1) / 4.0).clamp(0.0, 2.0), 0.0)
                + is_draw_f * _symlog(corrosive_amt_b.unsqueeze(1))
                - is_draw_f * has_playable_cw_b.unsqueeze(1)
            )

            # Accelerant scale context
            is_any_poison_card = (is_st_p | is_bub | is_bnc | is_aoe_p).float()
            acc_scale_ctx = (
                is_any_poison_card * _symlog(acc_b.unsqueeze(1))
                + torch.where(is_acc, _symlog(total_poison_alive_b + hand_add_poison_b).unsqueeze(1), 0.0)
            )

            # WellLaidPlans & Wither choke
            hand_fill_b1 = (hand_size_b / 10.0).clamp(0.0, 1.5).unsqueeze(1)
            wlp_fill_bt = (wlp_active_b.unsqueeze(1) * hand_fill_b1).expand(B, T)
            wlp_wither_choke_bt = (
                wlp_active_b.unsqueeze(1) * (hand_wither_cnt_b.unsqueeze(1) / 4.0).clamp(0.0, 2.0) * hand_fill_b1
            ).expand(B, T)
            is_disc_f = cm[:, :, _C_IS_DISCARD_ENABLER]
            disc_clears_wither = (
                is_disc_f * (hand_wither_cnt_b.unsqueeze(1) / 4.0).clamp(0.0, 2.0) * (1.0 + wlp_active_b.unsqueeze(1))
            )
            has_wp_or_wither_b1 = ((has_wp_b | (hand_wither_cnt_b > 0.5)).float()).unsqueeze(1)
            card_wither_or_wlp_warn = (
                cm[:, :, _C_IS_WITHER]
                + 0.5 * cm[:, :, _C_IS_OTHER_JUNK]
                - cm[:, :, _C_IS_WLP] * has_wp_or_wither_b1
            )

            # Sly / Discard engine
            sly_has_disc_saved = is_sly_f * has_playable_disc_b.unsqueeze(1) * (c_ecost_bt / 3.0)
            other_sly_cnt = (hand_sly_cnt_b.unsqueeze(1) - is_sly_f).clamp_min(0.0)
            other_sly_cost = (hand_sly_cost_sum_b.unsqueeze(1) - is_sly_f * c_ecost_bt).clamp_min(0.0)
            disc_x_sly_cnt = is_disc_f * (other_sly_cnt / 4.0).clamp(0.0, 2.0) * (1.0 + 0.5 * cm[:, :, _C_IS_DISCARD_ALL])
            disc_x_sly_cost = is_disc_f * _symlog(other_sly_cost)
            disc_x_ref_tac = is_disc_f * ((hand_reflex_cnt_b + hand_tactician_cnt_b).unsqueeze(1) / 3.0).clamp(0.0, 2.0)
            other_non_sly_skill_cost = (
                hand_non_sly_skill_cost_b.unsqueeze(1) - cm[:, :, _C_IS_SKILL] * (1.0 - is_sly_f) * c_ecost_bt
            ).clamp_min(0.0)
            hand_trick_synergy = (
                cm[:, :, _C_IS_HAND_TRICK] * (other_non_sly_skill_cost / 5.0).clamp(0.0, 2.0) * has_playable_disc_b.unsqueeze(1)
                + cm[:, :, _C_IS_MASTER_PLANNER] * (0.5 + 0.5 * has_playable_disc_b.unsqueeze(1))
                + is_sly_f * master_planner_b.unsqueeze(1) * 0.25
            )

            # Shiv / Play-count scaling & Boss anti-spam (Aeonglass & TestSubject)
            card_shiv_cnt = (
                torch.where(c_upg_bt > 0.5, cm[:, :, _C_SHIV_UPG], cm[:, :, _C_SHIV_BASE])
                + cm[:, :, _C_IS_STORM_STEEL] * (hand_size_b.unsqueeze(1) - 1.0).clamp_min(0.0)
            )
            is_shiv_or_gen_f = ((cm[:, :, _C_IS_SHIV] > 0.5) | (card_shiv_cnt > 0.5)).float()
            hand_shiv_gen_cnt_b = (is_hand_f * is_shiv_or_gen_f).sum(dim=1)
            shiv_payoff_power_sum_b = (
                accuracy_amt_b + phantom_amt_b + 3.0 * envenom_amt_b + afterimage_amt_b + serpent_amt_b
            )
            shiv_engine_cross = (
                is_shiv_or_gen_f * _symlog(shiv_payoff_power_sum_b.unsqueeze(1))
                + cm[:, :, _C_IS_SHIV_PAYOFF] * (hand_shiv_gen_cnt_b.unsqueeze(1) / 4.0).clamp(0.0, 2.0)
            )
            next_wither_norm_b1 = (next_wither_dmg_b / 12.0).clamp(0.0, 2.0).unsqueeze(1)
            wp1_cost_bt = ((has_wp_b & (wp_min_b <= 1.5)).float().unsqueeze(1) * next_wither_norm_b1).expand(B, T)
            shiv_triggers_wp_bt = (
                has_wp_b.float().unsqueeze(1)
                * ((1.0 + card_shiv_cnt) >= wp_min_b.unsqueeze(1) - 0.5).float()
                * (card_shiv_cnt > 0.5).float()
                * next_wither_norm_b1
            )
            enrage_skill_pen_bt = (
                cm[:, :, _C_IS_SKILL]
                * foe_enrage_active_b.unsqueeze(1)
                * (foe_enrage_max_b.unsqueeze(1) / 5.0).clamp(0.0, 2.0)
            )
            ai_blur_carry_bt = (
                (cm[:, :, _C_IS_BLUR_OR_AI] + 0.5 * cm[:, :, _C_GAINS_BLOCK]).clamp(0.0, 1.0)
                * ((blur_amt_b > 0.5).float().unsqueeze(1) + _symlog(afterimage_amt_b.unsqueeze(1)))
            )
            can_play_burst_bt = can_play_f * (1.0 + cm[:, :, _C_IS_SKILL] * (burst_amt_b > 0.5).float().unsqueeze(1))

            hand_feats_bt = (
                torch.stack(
                    [
                        _symlog(card_eot_delta),                                                     # 0
                        card_triggers_lethal,                                                        # 1
                        all_foes_poison_lethal_b.float().unsqueeze(1).expand(B, T),                  # 2
                        torch.where(is_ob, _symlog(ob_total), 0.0),                                  # 3
                        card_poison_blocked,                                                         # 4
                        play_poison_before_mirage,                                                   # 5
                        torch.where(is_mir, _symlog(total_poison_alive_b).unsqueeze(1), 0.0),        # 6
                        torch.where(is_mir, _symlog(hand_add_poison_b).unsqueeze(1), 0.0),           # 7
                        cw_draw_order,                                                               # 8
                        acc_scale_ctx,                                                               # 9
                        wlp_fill_bt,                                                                 # 10
                        wlp_wither_choke_bt,                                                         # 11
                        disc_clears_wither,                                                          # 12
                        card_wither_or_wlp_warn,                                                     # 13
                        is_sly_f,                                                                    # 14
                        sly_has_disc_saved,                                                          # 15
                        disc_x_sly_cnt,                                                              # 16
                        disc_x_sly_cost,                                                             # 17
                        disc_x_ref_tac,                                                              # 18
                        hand_trick_synergy,                                                          # 19
                        glow_gold_f,                                                                 # 20
                        (card_shiv_cnt / 4.0).clamp(0.0, 2.0),                                       # 21
                        shiv_engine_cross,                                                           # 22
                        wp1_cost_bt,                                                                 # 23
                        shiv_triggers_wp_bt,                                                         # 24
                        enrage_skill_pen_bt,                                                         # 25
                        ai_blur_carry_bt,                                                            # 26
                        can_play_burst_bt,                                                           # 27
                    ],
                    dim=-1,
                )
                * is_hand_f.unsqueeze(-1)
            )
            hand_mask = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            hand_feats = hand_feats_bt.reshape(BT, SILENT_HAND_DIM).to(dtype)

            # ---- 6. Branch 2: Combat Zone.CHOICE Ent.CARD (16 dims) ----
            c_seat_bt = tr[:, :, self._c_seat].long()
            is_choice_bt = (
                (tt == int(Ent.CARD))
                & (tr[:, :, self._c_zone] == int(Zone.CHOICE))
                & ((c_seat_bt == act_seat_b1) | (c_seat_bt < 0))
                & in_combat_b.unsqueeze(1)
                & is_card_select_b.unsqueeze(1)
            )
            is_choice_f = is_choice_bt.float()
            is_disc_p_b1 = is_discard_prompt_b.float().unsqueeze(1).expand(B, T)
            is_pos_p_b1 = is_positive_pick_prompt_b.float().unsqueeze(1).expand(B, T)
            is_ht_p_b1 = is_hand_trick_prompt_b.float().unsqueeze(1).expand(B, T)

            c_is_ref = cm[:, :, _C_IS_REFLEX]
            c_is_tac = cm[:, :, _C_IS_TACTICIAN]
            c_is_wit = cm[:, :, _C_IS_WITHER]
            c_is_junk = cm[:, :, _C_IS_OTHER_JUNK]
            c_is_basic = cm[:, :, _C_IS_BASIC]
            c_is_keep = cm[:, :, _C_IS_KEY_KEEP] * (1.0 - is_sly_f)
            c_is_unaff = (
                is_unplay_kw
                | (c_unplay_bt != 0)
                | ((~c_costs_x) & (c_ecost_raw > act_energy_b.unsqueeze(1) + 0.5))
            ).float()
            under_threat_b1 = (incoming_dmg_b > act_block_b + 0.5).float().unsqueeze(1)
            keep_blk_threat = cm[:, :, _C_GAINS_BLOCK] * (1.0 - is_sly_f) * under_threat_b1
            wither_wlp_dmg = c_is_wit * (1.0 + wlp_active_b.unsqueeze(1)) * next_wither_norm_b1
            sly_disc_prio = is_disc_p_b1 * is_sly_f * (1.0 + 0.5 * c_is_ref + 0.5 * c_is_tac + 0.3 * (c_ecost_bt / 3.0))
            junk_disc_prio = is_disc_p_b1 * (1.5 * c_is_wit * (1.0 + wlp_active_b.unsqueeze(1)) + c_is_junk)
            choice_prompt_aux = (
                is_ht_p_b1 * cm[:, :, _C_IS_SKILL] * (1.0 - is_sly_f) * (c_ecost_bt / 3.0)
                + (1.0 - is_ht_p_b1) * sel_rem_norm_b.unsqueeze(1)
            )

            choice_feats_bt = (
                torch.stack(
                    [
                        is_disc_p_b1,                                      # 0
                        is_pos_p_b1,                                       # 1
                        is_sly_f,                                          # 2
                        is_sly_f * (c_ecost_bt / 3.0),                     # 3
                        c_is_ref,                                          # 4
                        c_is_tac,                                          # 5
                        c_is_wit,                                          # 6
                        wither_wlp_dmg,                                    # 7
                        c_is_junk,                                         # 8
                        c_is_unaff,                                        # 9
                        c_is_basic,                                        # 10
                        c_is_keep,                                         # 11
                        keep_blk_threat,                                   # 12
                        sly_disc_prio,                                     # 13
                        junk_disc_prio,                                    # 14
                        choice_prompt_aux,                                 # 15
                    ],
                    dim=-1,
                )
                * is_choice_f.unsqueeze(-1)
            )
            choice_mask = (is_choice_bt & (choice_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            choice_feats = choice_feats_bt.reshape(BT, SILENT_CHOICE_DIM).to(dtype)

            # ---- 7. Branch 3: Ent.CREATURE Living Enemies (10 dims) ----
            is_foe_f = is_foe_alive_bt.float()
            has_wp_ef = has_wp_e.float()
            cre_feats_bt = (
                torch.stack(
                    [
                        _symlog(eot_now_e),                                                         # 0
                        foe_poison_lethal_e.float(),                                                # 1
                        (eot_now_e / foe_hp_bt.clamp_min(1.0)).clamp(0.0, 2.0),                     # 2
                        _symlog(total_poison_alive_b).unsqueeze(1).expand(B, T),                    # 3
                        (art_e > 0.5).float(),                                                      # 4
                        _symlog(art_e),                                                             # 5
                        queen_tag_bt,                                                               # 6
                        ((enr_e > 0.5).float() * (enr_e / 5.0).clamp(0.0, 2.0)),                    # 7
                        has_wp_ef * (wp_e.clamp(0.0, 12.0) / 6.0),                                  # 8
                        has_wp_ef * (wp_e <= 1.5).float() * next_wither_norm_b1,                    # 9
                    ],
                    dim=-1,
                )
                * is_foe_f.unsqueeze(-1)
            )
            cre_mask = (is_foe_alive_bt & (cre_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            cre_feats = cre_feats_bt.reshape(BT, SILENT_CRE_DIM).to(dtype)

        return hand_feats, hand_mask, choice_feats, choice_mask, cre_feats, cre_mask

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        kid_types: Tensor | None,
        kid_raw: Tensor | None,
        kid_owner: Tensor,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
        tok_owner: Tensor | None = None,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init 3-branch Silent residuals onto ``P_tok`` (``(BT, d)``)."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            hand_feats, hand_mask, choice_feats, choice_mask, cre_feats, cre_mask = pre_feats
        else:
            if tok_types is None or tok_raw is None or (kid_owner.shape[0] > 0 and (kid_types is None or kid_raw is None)):
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types = full_types[:BT]
                tok_raw = full_raw[:BT]
                k0 = BT
                v0 = BT + kid_owner.shape[0]
                kid_types = full_types[k0:v0]
                kid_raw = full_raw[k0:v0]
            hand_feats, hand_mask, choice_feats, choice_mask, cre_feats, cre_mask = self.extract_features(
                tok_types, tok_raw, kid_types, kid_raw, kid_owner, T, BT, B, dtype, tok_owner=tok_owner
            )

        out_dtype = P_tok.dtype
        h_hand = F.gelu(self.hand_in(self.hand_ln(hand_feats)), approximate="tanh")
        d_hand = self.hand_out(h_hand).to(out_dtype) * hand_mask.to(out_dtype).unsqueeze(-1)

        h_choice = F.gelu(self.choice_in(self.choice_ln(choice_feats)), approximate="tanh")
        d_choice = self.choice_out(h_choice).to(out_dtype) * choice_mask.to(out_dtype).unsqueeze(-1)

        h_cre = F.gelu(self.cre_in(self.cre_ln(cre_feats)), approximate="tanh")
        d_cre = self.cre_out(h_cre).to(out_dtype) * cre_mask.to(out_dtype).unsqueeze(-1)

        return P_tok + (d_hand + d_choice + d_cre)
