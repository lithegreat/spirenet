"""Zero-initialized pure-Python Ironclad Control v2 residual module (``model.ironclad_control_v2``).

Stacks cleanly ON TOP OF :mod:`spire.ironclad_control_v1` (preserving all trained ``ironclad_control_v1``
weights and AdamW moments bit-for-bit) to close the 7 C#-verified blind spots identified in the S49
decision-level forensic audit (``v0.114.0``):

1. **Branch 1 — Combat Acting-Seat ``Zone.HAND`` ``Ent.CARD`` (``16 -> 64 -> d_model``, zero-init ``hand_out.weight``)**:
   - ``ChainsOfBindingPower`` per-card ``BOUND`` lockout ranking (``Queen.cs:171-187``,
     ``ChainsOfBindingPower.cs:36-78``): top-priority ``Bound`` play beacon vs inferior-``Bound``
     lockout penalty when a high-value ``Offering``/``FiendFire``/``Impervious``/``ToricToughness``/lethal
     ``Bound`` card is in hand.
   - ``Regret`` EOT unblockable hand-count damage (``Regret.cs:41-59``): exact ``n_regret * n_hand_cards``
     unblockable lethal alarm + guard penalizing pure draw cards when drawing pushes ``Regret`` to lethal.
   - ``Stack`` draw-reshuffle ordering (``Stack.cs:20-35``): warns against playing draw cards before
     ``STACK`` when ``discard_pile >= 8`` and ``draw_pile <= 3`` would reshuffle discard and crash Block.
   - ``UnmovablePower`` exact Block-card count fix (``UnmovablePower.cs:21-44``, ``BlockVar.cs:28-46``,
     ``Hook.cs:1203-1233``): exact armed-state detection via ``Block`` ``VarCol.SHOWN`` vs unmodified
     ``(base + Dex) * Frail`` (fixing ``ironclad_control_v1.py:972``'s total ``cards_turn_b`` bug);
     positive on highest-Block playable card, negative on weak Block card while big Block card is playable.
   - ``TestSubject`` 3-phase pacing (``TestSubject.cs:81-287``, ``AdaptablePower.cs:32-67``,
     ``PowerModel.cs:534-537``, ``NemesisPower.cs:20-35``, ``IntangiblePower.cs:19-63``): Phase-1 kill
     urgency (killing Phase 1 cancels attack & wipes ``Enrage`` + ``Strength``!) and Phase-3 ``Intangible``
     energy-waste guard (1 dmg cap — prefer defense/scaling over burning single-hit attacks).
   - ``Aeonglass WP==1`` non-attack turn Wither guard (``WitheringPresencePower.cs:46-60``,
     ``Wither.cs:56,92-101``) + ``CrabRagePower`` (``CrabRagePower.cs:25-39``, ``Crusher.cs:128``,
     ``Rocket.cs:106``) kill-order / survival guard + ``Queen+Amalgam`` burst / Crab AoE sync hand signal.

2. **Branch 2 — Living Hittable Enemy ``Ent.CREATURE`` (``8 -> 48 -> d_model``, zero-init ``cre_out.weight``)**:
   - ``Queen + TorchHeadAmalgam`` target priority (``Queen.cs:143-253``, ``TorchHeadAmalgam.cs:28-67``,
     ``MinionPower.cs:13-23``): Queen lethal priority vs Amalgam killable-this-turn / ``SoulBeam`` high-threat
     target priority (fixing IC1's missing ``Ent.CREATURE`` branch).
   - Per-enemy ``TestSubject`` Phase-1 killable-this-turn (wipes ``Enrage``), ``Intangible`` active (``-1``),
     ``CrabRagePower`` trigger hazard (``-`` if non-lethal trigger at low HP), ``ChainsOfBindingPower``
     owner, ``DisintegrationPower`` boss owner, and multi-enemy threat-kill ratio.

3. **Branch 3 — Acting-Seat Combat ``Ent.POTION`` (``8 -> 48 -> d_model``, zero-init ``pot_out.weight``)**:
   - Complete ``p@d`` coverage for the 6/8 missing potions plus ``DUPLICATOR`` & ``AMBERGRIS``:
     ``FIRE_POTION`` (``FirePotion.cs:24``), ``POTION_SHAPED_ROCK`` (``PotionShapedRock.cs:21``),
     ``EXPLOSIVE_AMPOULE`` (``ExplosiveAmpoule.cs:24``), ``ATTACK_POTION`` (``AttackPotion.cs:26-34``)
     & sibling card-gen potions, ``VULNERABLE_POTION`` (``VulnerablePotion.cs:24``), ``SPEED_POTION``
     (``SpeedPotion.cs:22-30``), ``DUPLICATOR`` (``Duplicator.cs:22``), and ``AMBERGRIS``
     ``ExtraTurnPower(1)`` + 50% heal (``Ambergris.cs:26-36``), gated by lethal-kill / lethal-survival /
     high-bleed boss/elite urgency.

4. **Branch 4 — Non-Combat ``Ent.OPTION`` (``Kind.REST``) & Combat ``Zone.CHOICE`` (``8 -> 48 -> d_model``, zero-init ``opt_out.weight``)**:
   - Low-HP Pre-Boss ``SMITH`` vs ``REST`` (``HEAL``) guard (``hp_ratio < 0.60 / < 0.45``, especially within
     ``<= 3`` floors of Act Boss: ``floor in {14..16, 31..34, 45..47}``).
   - ``ChoicesParadox`` (``ChoicesParadox.cs:27-50``) immediate survival Block (``Impervious``/``Unmovable``
     when facing heavy incoming damage) & ``KnowledgeDemon`` ``Disintegration`` (``DisintegrationPower.cs:19-26``,
     ``KnowledgeDemon.cs:176-198``) curse choice guard penalizing stacking ``Disintegration``.

All operations are static padded tensor ops (ZERO ``.item()``, ZERO Python loops over ``B``/``T``,
ZERO ``F.pad(..., T-1)``, ZERO hardcoded raw vocab IDs) and run eager in ``CompiledSpireNet`` to guarantee
zero PT 2.11 Triton ``make_ttgir`` risk and exact ``0.0`` parity with eager ``SpireNet``.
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
    CreatureCol,
    CreatureKind,
    FoeCalc6Flag,
    FoeCol,
    FoeFlag,
    G,
    HandFlag,
    IntentCol,
    ItemZone,
    Kind,
    OptionCol,
    OptionKind,
    PotCalcFlag,
    PotionCol,
    PotionFlag,
    PowerCol,
    SeatCol,
    TurnCol,
    TurnFlag,
    VarCol,
    Zone,
)
from .tokenize import Ent, TokenLayout
from .vocab import Catalog, Vocab

IRONCLAD_CONTROL_V2_INIT_SEED = 0x49524F32  # "IRO2"

IC2_HAND_NUMS = 16
IC2_HAND_HIDDEN = 64
IC2_CRE_NUMS = 8
IC2_CRE_HIDDEN = 48
IC2_POT_NUMS = 8
IC2_POT_HIDDEN = 48
IC2_OPT_NUMS = 8
IC2_OPT_HIDDEN = 48

_IC2_SINK = 256  # power-of-2 spread sink on CUDA

# Compact card bitmask constants (built strictly from vocab/catalog)
_CB2_ATK = 1 << 0
_CB2_SKILL = 1 << 1
_CB2_POWER = 1 << 2
_CB2_RARE = 1 << 3
_CB2_BASIC_SD = 1 << 4
_CB2_GAINS_BLK = 1 << 5
_CB2_HIGH_VAL = 1 << 6
_CB2_REGRET = 1 << 7
_CB2_STACK = 1 << 8
_CB2_WITHER = 1 << 9
_CB2_EXH_HAND = 1 << 10
_CB2_SECOND_WIND = 1 << 11
_CB2_FIEND_FIRE = 1 << 12
_CB2_EVIL_EYE = 1 << 13
_CB2_ENTRENCH = 1 << 14
_CB2_TORIC = 1 << 15
_CB2_SURV_BLK = 1 << 16
_CB2_IMPERV_UNMOV = 1 << 17
_CB2_DISINT_CARD = 1 << 18
_CB2_KD_ALT_CURSE = 1 << 19
_CB2_AOE_ATK = 1 << 20
_CB2_MULTI_HIT_ATK = 1 << 21
_CB2_DRAW_SPECIAL = 1 << 22

_HIGH_VAL_BOUND_CARDS: tuple[str, ...] = (
    "OFFERING",
    "FIEND_FIRE",
    "IMPERVIOUS",
    "TORIC_TOUGHNESS",
    "BLOOD_WALL",
    "FLAME_BARRIER",
    "UNMOVABLE",
    "BARRICADE",
    "CORRUPTION",
    "DARK_EMBRACE",
    "FEEL_NO_PAIN",
    "INFERNO",
    "INFLAME",
    "DEMON_FORM",
    "SECOND_WIND",
    "ENTRENCH",
    "HAVOC",
    "ARMAMENTS",
    "JUGGERNAUT",
    "EXPECT_A_FIGHT",
)

_HAND_EXHAUSTERS: tuple[str, ...] = (
    "SECOND_WIND",
    "FIEND_FIRE",
    "STOKE",
    "BURNING_PACT",
    "TRUE_GRIT",
    "BRAND",
    "CINDER",
    "PURITY",
)

_SURV_BLK_CARDS: tuple[str, ...] = (
    "IMPERVIOUS",
    "UNMOVABLE",
    "SECOND_WIND",
    "BLOOD_WALL",
    "FLAME_BARRIER",
    "TORIC_TOUGHNESS",
    "EXPECT_A_FIGHT",
    "SHIELD_SLAM",
)

_IMPERV_UNMOV_CARDS: tuple[str, ...] = ("IMPERVIOUS", "UNMOVABLE")
_KD_ALT_CURSE_CARDS: tuple[str, ...] = ("MIND_ROT", "SLOTH", "WASTE_AWAY")
_SPECIAL_DRAW_CARDS: tuple[str, ...] = ("HAVOC", "SCRAWL", "PILLAGE", "CASCADE")

# Player powers (unsigned/boolean): cols 0..5 of p_pw
_P_PW_SPECS: tuple[tuple[str, int, bool], ...] = (
    ("CHAINS_OF_BINDING_POWER", 0, False),
    ("UNMOVABLE_POWER", 1, False),
    ("FRAIL_POWER", 2, True),
    ("NO_BLOCK_POWER", 3, True),
    ("NO_DRAW_POWER", 4, True),
    ("DISINTEGRATION_POWER", 5, False),
)

# Enemy powers: cols 0..6 of e_pw
_E_PW_SPECS: tuple[tuple[str, int, bool], ...] = (
    ("MINION_POWER", 0, True),
    ("ENRAGE_POWER", 1, False),
    ("ADAPTABLE_POWER", 2, True),
    ("NEMESIS_POWER", 3, True),
    ("INTANGIBLE_POWER", 4, True),
    ("CRAB_RAGE_POWER", 5, True),
    ("VULNERABLE_POWER", 6, True),
)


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


def _build_card_tables(catalog: Catalog | None, n_card_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Build compact ``(c_bits[N], c_vals[N, 4])`` lookup tables strictly from catalog/vocab.

    ``c_vals`` cols: 0:base_blk, 1:base_dmg, 2:base_draw, 3:base_hits.
    """
    bits = np.zeros(n_card_rows, dtype=np.int32)
    vals = np.zeros((n_card_rows, 4), dtype=np.float32)
    vals[:, 3] = 1.0
    if catalog is None:
        return bits, vals
    vocab = catalog.vocab
    c_entries = vocab["card"].entries if "card" in vocab.categories else ()
    c_idx = vocab["card"].index if "card" in vocab.categories else {}

    for idx, levels in catalog.entries.get("card", {}).items():
        if not (0 < idx < n_card_rows and isinstance(levels, list) and levels and isinstance(levels[0], Mapping)):
            continue
        d0 = levels[0]
        ctype = str(d0.get("type") or "")
        rarity = str(d0.get("rarity") or "")
        target_type = str(d0.get("target_type") or "")
        tags = set(d0.get("tags") or ())
        vars0 = d0.get("vars") or {}
        txt_l = str(d0.get("text") or "").lower()
        cname = c_entries[idx] if idx < len(c_entries) else ""

        if ctype == "Attack":
            bits[idx] |= _CB2_ATK
            if target_type == "AllEnemies" or "all enemies" in txt_l:
                bits[idx] |= _CB2_AOE_ATK
        elif ctype == "Skill":
            bits[idx] |= _CB2_SKILL
        elif ctype == "Power":
            bits[idx] |= _CB2_POWER | _CB2_HIGH_VAL

        if rarity == "Rare":
            bits[idx] |= _CB2_RARE | _CB2_HIGH_VAL
        if rarity == "Basic" and ("Strike" in tags or "Defend" in tags):
            bits[idx] |= _CB2_BASIC_SD
        if bool(d0.get("gains_block", False)):
            bits[idx] |= _CB2_GAINS_BLK

        if isinstance(vars0, Mapping):
            blk_v = vars0.get("Block") or vars0.get("CalculatedBlock")
            if isinstance(blk_v, Mapping):
                bv = float(blk_v.get("base", 0.0) or 0.0)
                if bv > 0.0:
                    vals[idx, 0] = bv
                    bits[idx] |= _CB2_GAINS_BLK
            dmg_v = vars0.get("Damage") or vars0.get("CalculatedDamage")
            if isinstance(dmg_v, Mapping):
                dv = float(dmg_v.get("base", 0.0) or 0.0)
                if dv > 0.0:
                    vals[idx, 1] = dv
            cd_v = vars0.get("Cards")
            if isinstance(cd_v, Mapping) and ctype in ("Attack", "Skill"):
                if "draw" in txt_l and "fewer" not in txt_l:
                    vals[idx, 2] = float(cd_v.get("base", 0.0) or 0.0)
            hc_v = vars0.get("HitCount") or vars0.get("CalculatedHits")
            if isinstance(hc_v, Mapping):
                hv = float(hc_v.get("base", 0.0) or 0.0)
                if hv >= 2.0:
                    vals[idx, 3] = hv
                    bits[idx] |= _CB2_MULTI_HIT_ATK
                elif "CalculatedHits" in vars0:
                    bits[idx] |= _CB2_MULTI_HIT_ATK
            if cname == "WHIRLWIND" or ("x times" in txt_l and ctype == "Attack"):
                bits[idx] |= _CB2_MULTI_HIT_ATK

    def _set_bit(names: tuple[str, ...], flag: int) -> None:
        for nm in names:
            cid = c_idx.get(nm, 0)
            if 0 < cid < n_card_rows:
                bits[cid] |= flag

    _set_bit(_HIGH_VAL_BOUND_CARDS, _CB2_HIGH_VAL)
    _set_bit(_HAND_EXHAUSTERS, _CB2_EXH_HAND)
    _set_bit(_SURV_BLK_CARDS, _CB2_SURV_BLK)
    _set_bit(_IMPERV_UNMOV_CARDS, _CB2_IMPERV_UNMOV)
    _set_bit(_KD_ALT_CURSE_CARDS, _CB2_KD_ALT_CURSE)
    _set_bit(_SPECIAL_DRAW_CARDS, _CB2_DRAW_SPECIAL)
    _set_bit(("STRIKE_IRONCLAD", "DEFEND_IRONCLAD"), _CB2_BASIC_SD)

    for nm, flag in (
        ("REGRET", _CB2_REGRET),
        ("STACK", _CB2_STACK | _CB2_GAINS_BLK),
        ("WITHER", _CB2_WITHER),
        ("SECOND_WIND", _CB2_SECOND_WIND | _CB2_GAINS_BLK),
        ("FIEND_FIRE", _CB2_FIEND_FIRE | _CB2_MULTI_HIT_ATK),
        ("EVIL_EYE", _CB2_EVIL_EYE | _CB2_GAINS_BLK),
        ("ENTRENCH", _CB2_ENTRENCH),
        ("TORIC_TOUGHNESS", _CB2_TORIC | _CB2_GAINS_BLK),
        ("DISINTEGRATION", _CB2_DISINT_CARD),
    ):
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows:
            bits[cid] |= flag

    for nm in ("HAVOC", "SCRAWL", "PILLAGE"):
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows and vals[cid, 2] <= 0.0:
            vals[cid, 2] = 1.0 if nm == "HAVOC" else 3.0

    for nm in ("DISINTEGRATION", "REGRET", "WITHER"):
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows:
            bits[cid] &= ~_CB2_HIGH_VAL

    return bits, vals


def _build_power_tables(
    vocab: Vocab | None, n_power_rows: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build power scatter tables: ``(p_vec[N, 6], p_unit[N], e_vec[N, 7], e_unit[N])``."""
    p_vec = np.zeros((n_power_rows, 6), dtype=np.float32)
    p_unit = np.zeros(n_power_rows, dtype=np.bool_)
    e_vec = np.zeros((n_power_rows, 7), dtype=np.float32)
    e_unit = np.zeros(n_power_rows, dtype=np.bool_)
    if vocab is None or "power" not in vocab.categories:
        return p_vec, p_unit, e_vec, e_unit
    pw_idx = vocab["power"].index
    for nm, col, is_unit in _P_PW_SPECS:
        pid = pw_idx.get(nm, 0)
        if 0 < pid < n_power_rows:
            p_vec[pid, col] = 1.0
            p_unit[pid] = is_unit
    for nm, col, is_unit in _E_PW_SPECS:
        pid = pw_idx.get(nm, 0)
        if 0 < pid < n_power_rows:
            e_vec[pid, col] = 1.0
            e_unit[pid] = is_unit
    return p_vec, p_unit, e_vec, e_unit


def _build_var_table(vocab: Vocab | None, n_var_rows: int) -> np.ndarray:
    """Build ``(n_var_rows, 7)`` var selector.

    Cols: 0:dmg, 1:blk_any, 2:blk_exact, 3:cards, 4:hits, 5:disint_power, 6:hploss.
    """
    v_vec = np.zeros((n_var_rows, 7), dtype=np.float32)
    if vocab is None or "var_name" not in vocab.categories:
        return v_vec
    v_idx = vocab["var_name"].index
    for nm, col in (
        ("Damage", 0),
        ("CalculatedDamage", 0),
        ("Block", 1),
        ("CalculatedBlock", 1),
        ("Block", 2),
        ("Cards", 3),
        ("HitCount", 4),
        ("CalculatedHits", 4),
        ("DisintegrationPower", 5),
        ("HpLoss", 6),
    ):
        vid = v_idx.get(nm, 0)
        if 0 < vid < n_var_rows:
            v_vec[vid, col] = 1.0
    return v_vec


def _build_potion_table(vocab: Vocab | None, n_pot_rows: int) -> np.ndarray:
    """Build ``(n_pot_rows, 8)`` static potion trait table covering all missing p@d potions + Ambergris/Duplicator.

    Cols:
      0: flat_dmg (20 FirePotion, 15 PotionShapedRock, 10 ExplosiveAmpoule)
      1: is_aoe_dmg (ExplosiveAmpoule)
      2: is_card_gen (AttackPotion, SkillPotion, PowerPotion, ColorlessPotion, EntropicBrew, DistilledChaos)
      3: is_vuln (VulnerablePotion)
      4: is_speed (SpeedPotion)
      5: is_duplicator (Duplicator)
      6: is_ambergris (Ambergris — 50% heal + ExtraTurnPower(1))
      7: is_fairy (FairyInABottle — passive, excluded from active drink urgency)
    """
    tbl = np.zeros((n_pot_rows, 8), dtype=np.float32)
    if vocab is None or "potion" not in vocab.categories:
        return tbl
    p_idx = vocab["potion"].index

    def _set(nm: str, col: int, val: float) -> None:
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_pot_rows:
            tbl[pid, col] = val

    _set("FIRE_POTION", 0, 20.0)
    _set("POTION_SHAPED_ROCK", 0, 15.0)
    _set("EXPLOSIVE_AMPOULE", 0, 10.0)
    _set("EXPLOSIVE_AMPOULE", 1, 1.0)
    for nm in (
        "ATTACK_POTION",
        "SKILL_POTION",
        "POWER_POTION",
        "COLORLESS_POTION",
        "ENTROPIC_BREW",
        "DISTILLED_CHAOS",
    ):
        _set(nm, 2, 1.0)
    _set("VULNERABLE_POTION", 3, 1.0)
    _set("SPEED_POTION", 4, 1.0)
    _set("DUPLICATOR", 5, 1.0)
    _set("AMBERGRIS", 6, 1.0)
    _set("FAIRY_IN_A_BOTTLE", 7, 1.0)
    return tbl


class IroncladControlV2Module(nn.Module):
    """Zero-initialized pure-Python Ironclad Control v2 residual module attached to :class:`~spire.model.SpireNet`."""

    _c_bits: Tensor
    _c_vals: Tensor
    _pw_p_vec: Tensor
    _pw_p_unit: Tensor
    _pw_e_vec: Tensor
    _pw_e_unit: Tensor
    _v_vec: Tensor
    _pot_vals: Tensor

    def __init__(
        self,
        layout: TokenLayout,
        d_model: int,
        catalog: Catalog | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self._n_card_rows = layout.regions["card"][1]
        self._n_prompt_rows = layout.regions["prompt_key"][1]
        self._n_power_rows = layout.regions["power"][1]
        self._n_var_rows = layout.regions["var_name"][1]
        self._n_pot_rows = layout.regions["potion"][1]
        vocab = None if catalog is None else catalog.vocab

        c_bits, c_vals = _build_card_tables(catalog, self._n_card_rows)
        self.register_buffer("_c_bits", torch.from_numpy(c_bits), persistent=False)
        self.register_buffer("_c_vals", torch.from_numpy(c_vals), persistent=False)

        pw_p_vec, pw_p_unit, pw_e_vec, pw_e_unit = _build_power_tables(vocab, self._n_power_rows)
        self.register_buffer("_pw_p_vec", torch.from_numpy(pw_p_vec), persistent=False)
        self.register_buffer("_pw_p_unit", torch.from_numpy(pw_p_unit), persistent=False)
        self.register_buffer("_pw_e_vec", torch.from_numpy(pw_e_vec), persistent=False)
        self.register_buffer("_pw_e_unit", torch.from_numpy(pw_e_unit), persistent=False)

        self.register_buffer("_v_vec", torch.from_numpy(_build_var_table(vocab, self._n_var_rows)), persistent=False)
        self.register_buffer("_pot_vals", torch.from_numpy(_build_potion_table(vocab, self._n_pot_rows)), persistent=False)

        # Vocab IDs (ZERO hardcoded raw IDs)
        self._id_aff_bound = _lookup_id(vocab, "affliction", "BOUND")
        self._id_pw_dex = _lookup_id(vocab, "power", "DEXTERITY_POWER")
        self._id_pw_withering = _lookup_id(vocab, "power", "WITHERING_PRESENCE_POWER")
        self._id_m_queen = _lookup_id(vocab, "monster", "QUEEN")
        self._id_m_amalgam = _lookup_id(vocab, "monster", "TORCH_HEAD_AMALGAM")
        self._id_m_test_subject = _lookup_id(vocab, "monster", "TEST_SUBJECT")
        self._id_m_knowledge_demon = _lookup_id(vocab, "monster", "KNOWLEDGE_DEMON")
        self._id_room_boss = _lookup_id(vocab, "enum:RoomType", "Boss")
        self._id_room_elite = _lookup_id(vocab, "enum:RoomType", "Elite")
        self._id_rest_heal = _lookup_id(vocab, "rest_option", "HEAL")
        self._id_rest_smith = _lookup_id(vocab, "rest_option", "SMITH")
        self._id_pr_paradox = _lookup_id(vocab, "prompt_key", "relics/CHOICES_PARADOX.selectionScreenPrompt")
        self._id_pr_choose = _lookup_id(vocab, "prompt_key", "gameplay_ui/CHOOSE_CARD_HEADER")

        # Schema slots from TokenLayout
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_kind_sub = layout.slot(Ent.GLOBAL, "kind_sub")
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)
        self._g_act = layout.slot(Ent.GLOBAL, G.ACT_INDEX)
        self._g_room = layout.slot(Ent.GLOBAL, G.ROOM_TYPE)
        self._g_total_floor = layout.slot(Ent.GLOBAL, G.TOTAL_FLOOR)
        self._g_map_rows = layout.slot(Ent.GLOBAL, G.MAP_ROWS)
        self._g_cur_row = layout.slot(Ent.GLOBAL, G.CUR_ROW)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._dec_prompt = layout.slot(Ent.DECISION, G.PROMPT_KEY)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_max_hp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._s_blk = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_draw = layout.slot(Ent.SEAT, SeatCol.DRAW_COUNT)
        self._s_discard = layout.slot(Ent.SEAT, SeatCol.DISCARD_COUNT)
        self._s_cards_turn = layout.slot(Ent.SEAT, SeatCol.CARDS_PLAYED_TURN)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_aff = layout.slot(Ent.CARD, CardCol.AFFLICTION_ID)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_model = layout.slot(Ent.CREATURE, "model")
        self._cr_enemy_off = int(layout.creature_off[int(CreatureKind.ENEMY)])
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_blk = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cr_hit = layout.slot(Ent.CREATURE, CreatureCol.HITTABLE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._int_hits = layout.slot(Ent.INTENT, IntentCol.HITS)
        self._int_dmg0 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0)
        self._int_dmg1 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1)
        self._int_dmg2 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2)
        self._int_dmg3 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3)

        self._pot_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._pot_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._pot_id = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._pot_flags = layout.slot(Ent.POTION, PotionCol.FLAGS)

        self._opt_kind = layout.slot(Ent.OPTION, OptionCol.KIND)
        self._opt_key = layout.slot(Ent.OPTION, "key")
        self._rest_opt_off = int(layout.opt_key_off[int(OptionKind.REST_OPTION)])

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_base = layout.slot(Ent.VAR, VarCol.BASE)
        self._v_ench = layout.slot(Ent.VAR, VarCol.ENCHANTED)

        self._has_turn = Ent.TURN in layout.specs
        if self._has_turn:
            self._t_inc = layout.slot(Ent.TURN, TurnCol.INCOMING)
            self._t_hp_now = layout.slot(Ent.TURN, TurnCol.HP_LOSS_NOW)
            self._t_hp_min = layout.slot(Ent.TURN, TurnCol.HP_LOSS_MIN)
            self._t_flags = layout.slot(Ent.TURN, TurnCol.FLAGS)
        else:
            self._t_inc = self._t_hp_now = self._t_hp_min = self._t_flags = 0

        self._has_foe = Ent.FOE in layout.specs
        if self._has_foe:
            self._f_inc = layout.slot(Ent.FOE, FoeCol.INCOMING_FROM)
            self._f_flags = layout.slot(Ent.FOE, FoeCol.FLAGS)
        else:
            self._f_inc = self._f_flags = 0

        self._has_foe_calc6 = Ent.FOE_CALC6 in layout.specs
        if self._has_foe_calc6:
            self._fc6_flo = layout.slot(Ent.FOE_CALC6, "flags_lo")
            self._fc6_fhi = layout.slot(Ent.FOE_CALC6, "flags_hi")
        else:
            self._fc6_flo = self._fc6_fhi = 0

        self._has_pot_calc = Ent.POT_CALC in layout.specs
        if self._has_pot_calc:
            self._pc_flo = layout.slot(Ent.POT_CALC, "flags_lo")
            self._pc_fhi = layout.slot(Ent.POT_CALC, "flags_hi")
        else:
            self._pc_flo = self._pc_fhi = 0

        # Branch 1: Combat Acting-Seat Zone.HAND Ent.CARD (16 -> LN -> 64 -> GELU -> zero-init d_model)
        self.hand_ln = nn.LayerNorm(IC2_HAND_NUMS, elementwise_affine=False)
        self.hand_in = nn.Linear(IC2_HAND_NUMS, IC2_HAND_HIDDEN)
        self.hand_out = nn.Linear(IC2_HAND_HIDDEN, d_model, bias=False)

        # Branch 2: Living Hittable Enemy Ent.CREATURE (8 -> LN -> 48 -> GELU -> zero-init d_model)
        self.cre_ln = nn.LayerNorm(IC2_CRE_NUMS, elementwise_affine=False)
        self.cre_in = nn.Linear(IC2_CRE_NUMS, IC2_CRE_HIDDEN)
        self.cre_out = nn.Linear(IC2_CRE_HIDDEN, d_model, bias=False)

        # Branch 3: Acting-Seat Combat Ent.POTION (8 -> LN -> 48 -> GELU -> zero-init d_model)
        self.pot_ln = nn.LayerNorm(IC2_POT_NUMS, elementwise_affine=False)
        self.pot_in = nn.Linear(IC2_POT_NUMS, IC2_POT_HIDDEN)
        self.pot_out = nn.Linear(IC2_POT_HIDDEN, d_model, bias=False)

        # Branch 4: Non-Combat Ent.OPTION (Kind.REST) & Combat Zone.CHOICE (8 -> LN -> 48 -> GELU -> zero-init d_model)
        self.opt_ln = nn.LayerNorm(IC2_OPT_NUMS, elementwise_affine=False)
        self.opt_in = nn.Linear(IC2_OPT_NUMS, IC2_OPT_HIDDEN)
        self.opt_out = nn.Linear(IC2_OPT_HIDDEN, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact output projection parameter names (relative to this module) initialized to zero."""
        return ("hand_out.weight", "cre_out.weight", "pot_out.weight", "opt_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; final projections start at exact zero."""
        g = torch.Generator().manual_seed(IRONCLAD_CONTROL_V2_INIT_SEED)
        for lin_in, lin_out in (
            (self.hand_in, self.hand_out),
            (self.cre_in, self.cre_out),
            (self.pot_in, self.pot_out),
            (self.opt_in, self.opt_out),
        ):
            lin_in.weight.copy_(torch.empty(lin_in.weight.shape).normal_(0.0, init_std, generator=g))
            lin_in.bias.zero_()
            lin_out.weight.zero_()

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
        var_raw: Tensor | None = None,
        var_owner: Tensor | None = None,
        tok_owner: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad feature extraction returning ``(hand_f, hand_m, cre_f, cre_m, pot_f, pot_m, opt_f, opt_m)``."""
        dev = tok_types.device
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)
            sink_b = _IC2_SINK if dev.type == "cuda" else 1
            sink_bt = _IC2_SINK if dev.type == "cuda" else 1

            # --- Global / Decision / Seat scalars (B,) ---
            is_glob = tt == int(Ent.GLOBAL)
            is_dec = tt == int(Ent.DECISION)
            kind_b = torch.where(is_glob, tr[:, :, self._g_kind].long(), 0).sum(dim=1)
            kind_sub_b = torch.where(is_glob, tr[:, :, self._g_kind_sub].long() & 15, 0).sum(dim=1)
            in_combat_b = torch.where(is_glob, (tr[:, :, self._g_in_combat] > 0).long(), 0).sum(dim=1) > 0
            round_b = torch.where(is_glob, tr[:, :, self._g_round].float().clamp_min(1.0), 0.0).sum(dim=1).clamp_min(1.0)
            act_idx_b = torch.where(is_glob, tr[:, :, self._g_act].float().clamp_min(0.0), 0.0).sum(dim=1)
            room_type_b = torch.where(is_glob, tr[:, :, self._g_room].long(), 0).sum(dim=1)
            total_floor_b = torch.where(is_glob, tr[:, :, self._g_total_floor].float().clamp_min(0.0), 0.0).sum(dim=1)
            map_rows_b = torch.where(is_glob, tr[:, :, self._g_map_rows].float().clamp_min(0.0), 0.0).sum(dim=1)
            cur_row_b = torch.where(is_glob, tr[:, :, self._g_cur_row].float(), 0.0).sum(dim=1)

            is_boss_b = (self._id_room_boss > 0) & (room_type_b == self._id_room_boss)
            is_elite_b = (self._id_room_elite > 0) & (room_type_b == self._id_room_elite)

            act_seat_b = torch.where(is_dec, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)
            prompt_id_b = torch.where(is_dec, tr[:, :, self._dec_prompt].long(), 0).sum(dim=1).clamp(
                0, self._n_prompt_rows - 1
            )

            is_act_seat = (tt == int(Ent.SEAT)) & (tr[:, :, self._s_seat].long() == act_seat_b1)
            player_hp_b = torch.where(is_act_seat, tr[:, :, self._s_hp].float().clamp_min(0.0), 0.0).sum(dim=1)
            player_max_hp_b = torch.where(is_act_seat, tr[:, :, self._s_max_hp].float().clamp_min(1.0), 0.0).sum(dim=1).clamp_min(1.0)
            player_blk_b = torch.where(is_act_seat, tr[:, :, self._s_blk].float().clamp_min(0.0), 0.0).sum(dim=1)
            draw_cnt_b = torch.where(is_act_seat, tr[:, :, self._s_draw].float().clamp_min(0.0), 0.0).sum(dim=1)
            discard_cnt_b = torch.where(is_act_seat, tr[:, :, self._s_discard].float().clamp_min(0.0), 0.0).sum(dim=1)
            cards_turn_b = torch.where(is_act_seat, tr[:, :, self._s_cards_turn].float().clamp_min(0.0), 0.0).sum(dim=1)
            hp_ratio_b = (player_hp_b / player_max_hp_b.clamp_min(1.0)).clamp(0.0, 1.0)

            # --- 1. Scatter Ent.VAR onto owning tokens: tok_vars (BT, 9) ---
            # 0:dmg_shown, 1:blk_any_shown, 2:blk_exact_shown, 3:blk_exact_base, 4:has_blk_exact_var,
            # 5:cards_shown, 6:hits_shown, 7:disint_shown, 8:hploss_shown
            if var_raw is not None and var_owner is not None and var_raw.shape[0] > 0:
                Nv = var_raw.shape[0]
                v_ok = (var_owner >= 0) & (var_owner < BT)
                v_ok_f = v_ok.float()
                v_own = torch.where(v_ok, var_owner, 0)
                vid = var_raw[:, self._v_vid].long().clamp(0, self._n_var_rows - 1)
                vv = self._v_vec[vid]  # (Nv, 7)
                vsh = var_raw[:, self._v_shown].float().clamp_min(0.0) * v_ok_f
                vbase_raw = var_raw[:, self._v_base].float().clamp_min(0.0)
                vench_raw = var_raw[:, self._v_ench].float()
                vbase = torch.where(vench_raw > 0.0, vench_raw, vbase_raw) * v_ok_f
                is_blk_ex = (vv[:, 2] > 0.5) & v_ok & (vbase >= 2.0)
                v_pack = torch.stack(
                    [
                        vv[:, 0] * vsh,
                        vv[:, 1] * vsh,
                        vv[:, 2] * vsh,
                        vv[:, 2] * vbase,
                        is_blk_ex.float(),
                        vv[:, 3] * vsh,
                        vv[:, 4] * vsh,
                        vv[:, 5] * vsh,
                        vv[:, 6] * vsh,
                    ],
                    dim=1,
                )
                v_sink = BT + (torch.arange(Nv, device=dev) & (sink_bt - 1))
                tok_vars = torch.zeros((BT + sink_bt, 9), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(v_ok, v_own, v_sink), v_pack
                )[:BT]
            else:
                tok_vars = torch.zeros((BT, 9), device=dev, dtype=torch.float32)

            # --- 2. Creature masks ---
            in_combat_bt = in_combat_b.unsqueeze(1).expand(B, T)
            is_act_player_bt = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.PLAYER))
                & (tr[:, :, self._cr_seat].long() == act_seat_b1)
            )
            is_act_player_flat = is_act_player_bt.reshape(BT)

            foe_hp_bt = tr[:, :, self._cr_hp].float()
            foe_blk_bt = tr[:, :, self._cr_blk].float().clamp_min(0.0)
            is_valid_foe_bt = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.ENEMY))
                & (tr[:, :, self._cr_alive] == 1)
                & (tr[:, :, self._cr_hit] == 1)
                & (foe_hp_bt > 0.0)
                & in_combat_bt
            )
            is_valid_foe_flat = is_valid_foe_bt.reshape(BT)

            # --- 3. Scatter kids: POWER, INTENT, TURN, FOE, FOE_CALC6, POT_CALC ---
            use_kids = kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0
            if use_kids:
                assert kid_types is not None and kid_raw is not None and kid_owner is not None
                ent_t, ent_r, ent_o = kid_types, kid_raw, kid_owner
            elif tok_owner is not None:
                ent_t, ent_r, ent_o = tok_types, tok_raw, tok_owner
            else:
                ent_t = ent_r = ent_o = None

            # b_ctx: (B, 13) = [0..5:p_pw(6), 6:dex_signed, 7:turn_inc, 8:turn_hp_now, 9:turn_hp_min,
            #                   10:turn_lethal_now, 11:turn_lethal_unav, 12:has_turn_row]
            # bt_ctx: (BT, 19) = [0..6:e_pw(7), 7:int_dmg, 8:foe_inc, 9:foe_kill, 10:has_foe_row,
            #                     11:fc6_ko_phase, 12:fc6_partner_enr, 13:fc6_invul,
            #                     14:pc_direct_kill, 15:pc_lethal_en, 16:pc_saves_lethal,
            #                     17:pc_reduces_loss, 18:pc_extra_turn]
            if ent_t is not None and ent_r is not None and ent_o is not None and ent_t.shape[0] > 0:
                Ne = ent_t.shape[0]
                ow_ok = (ent_o >= 0) & (ent_o < BT)
                ow_safe = torch.where(ow_ok, ent_o, 0)
                b_e = (ow_safe // T).clamp(0, B - 1)
                s_b = B + (torch.arange(Ne, device=dev) & (sink_b - 1))
                s_bt = BT + (torch.arange(Ne, device=dev) & (sink_bt - 1))

                # Powers
                is_pw = (ent_t == int(Ent.POWER)) & ow_ok
                pid = ent_r[:, self._pw_pid].long().clamp(0, self._n_power_rows - 1)
                amt = ent_r[:, self._pw_amt].float()
                amt_pos = amt.clamp_min(0.0)
                on_p = is_pw & is_act_player_flat[ow_safe] & (pid > 0)
                on_e = is_pw & is_valid_foe_flat[ow_safe] & (pid > 0)

                pw_p_val = torch.where(self._pw_p_unit[pid], 1.0, amt_pos)
                p_vals_6 = self._pw_p_vec[pid] * (pw_p_val * on_p.float()).unsqueeze(1)
                dex_val = torch.where(on_p & (self._id_pw_dex > 0) & (pid == self._id_pw_dex), amt, 0.0).unsqueeze(1)

                pw_e_val = torch.where(self._pw_e_unit[pid], 1.0, amt_pos)
                e_vals_7 = self._pw_e_vec[pid] * (pw_e_val * on_e.float()).unsqueeze(1)

                # WitheringPresencePower min amount across living enemies
                is_wp = on_e & (self._id_pw_withering > 0) & (pid == self._id_pw_withering) & (amt > 0.0)
                wp_min_b = torch.full((B + sink_b,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                    0, torch.where(is_wp, b_e, s_b), torch.where(is_wp, amt, 999.0), reduce="amin", include_self=True
                )[:B]

                # Intents (damage & max hits per enemy creature)
                is_int = (ent_t == int(Ent.INTENT)) & ow_ok & is_valid_foe_flat[ow_safe]
                int_dmgs = torch.stack(
                    [
                        ent_r[:, self._int_dmg0],
                        ent_r[:, self._int_dmg1],
                        ent_r[:, self._int_dmg2],
                        ent_r[:, self._int_dmg3],
                    ],
                    dim=1,
                ).float()
                act_s_e = act_seat_b[b_e].clamp(0, 3)
                int_dmg_s = int_dmgs.gather(1, act_s_e.unsqueeze(1)).squeeze(1).clamp_min(0.0)
                int_hits_s = ent_r[:, self._int_hits].float().clamp_min(1.0)
                int_is_atk = is_int & (int_dmg_s > 0.0)
                int_tot_dmg = torch.where(int_is_atk, int_dmg_s * int_hits_s, 0.0).unsqueeze(1)
                foe_max_hits_bt = torch.zeros((BT + sink_bt,), device=dev, dtype=torch.float32).scatter_reduce(
                    0,
                    torch.where(int_is_atk, ow_safe, s_bt),
                    torch.where(int_is_atk, int_hits_s, 0.0),
                    reduce="amax",
                    include_self=True,
                )[:BT]

                # TURN table
                if use_kids and self._has_turn:
                    is_turn = (ent_t == int(Ent.TURN)) & ow_ok & is_act_player_flat[ow_safe]
                    t_fl = ent_r[:, self._t_flags].int()
                    t_vals_6 = torch.stack(
                        [
                            ent_r[:, self._t_inc].float().clamp_min(0.0),
                            ent_r[:, self._t_hp_now].float().clamp_min(0.0),
                            ent_r[:, self._t_hp_min].float().clamp_min(0.0),
                            ((t_fl & int(TurnFlag.LETHAL_NOW)) != 0).float(),
                            ((t_fl & int(TurnFlag.LETHAL_UNAVOIDABLE)) != 0).float(),
                            torch.ones(Ne, device=dev, dtype=torch.float32),
                        ],
                        dim=1,
                    ) * is_turn.float().unsqueeze(1)
                    b_mask = on_p | is_turn
                else:
                    t_vals_6 = p_vals_6.new_zeros((Ne, 6))
                    b_mask = on_p

                b_ctx = torch.zeros((B + sink_b, 13), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(b_mask, b_e, s_b), torch.cat([p_vals_6, dex_val, t_vals_6], dim=1)
                )[:B]

                # FOE table
                if use_kids and self._has_foe:
                    is_foe = (ent_t == int(Ent.FOE)) & ow_ok & is_valid_foe_flat[ow_safe]
                    f_fl = ent_r[:, self._f_flags].int()
                    foe_vals_3 = torch.stack(
                        [
                            ent_r[:, self._f_inc].float().clamp_min(0.0),
                            ((f_fl & int(FoeFlag.KILL)) != 0).float(),
                            torch.ones(Ne, device=dev, dtype=torch.float32),
                        ],
                        dim=1,
                    ) * is_foe.float().unsqueeze(1)
                else:
                    is_foe = torch.zeros(Ne, device=dev, dtype=torch.bool)
                    foe_vals_3 = e_vals_7.new_zeros((Ne, 3))

                # FOE_CALC6 table
                if use_kids and self._has_foe_calc6:
                    is_fc6 = (ent_t == int(Ent.FOE_CALC6)) & ow_ok & is_valid_foe_flat[ow_safe]
                    fc6_fl = (ent_r[:, self._fc6_flo].int() & 0x7FFF) | ((ent_r[:, self._fc6_fhi].int() & 0x7FFF) << 15)
                    fc6_vals_3 = torch.stack(
                        [
                            ((fc6_fl & int(FoeCalc6Flag.CAN_KNOCKOUT_PHASE)) != 0).float(),
                            ((fc6_fl & int(FoeCalc6Flag.PARTNER_DEATH_ENRAGES)) != 0).float(),
                            ((fc6_fl & int(FoeCalc6Flag.IS_INVULNERABLE)) != 0).float(),
                        ],
                        dim=1,
                    ) * is_fc6.float().unsqueeze(1)
                else:
                    is_fc6 = torch.zeros(Ne, device=dev, dtype=torch.bool)
                    fc6_vals_3 = e_vals_7.new_zeros((Ne, 3))

                # POT_CALC table
                if use_kids and self._has_pot_calc:
                    is_pc = (ent_t == int(Ent.POT_CALC)) & ow_ok
                    pc_fl = (ent_r[:, self._pc_flo].int() & 0x7FFF) | ((ent_r[:, self._pc_fhi].int() & 0x7FFF) << 15)
                    pc_vals_5 = torch.stack(
                        [
                            ((pc_fl & int(PotCalcFlag.DIRECT_KILL)) != 0).float(),
                            ((pc_fl & int(PotCalcFlag.LETHAL_ENABLING)) != 0).float(),
                            ((pc_fl & int(PotCalcFlag.SAVES_LETHAL)) != 0).float(),
                            ((pc_fl & int(PotCalcFlag.REDUCES_HP_LOSS)) != 0).float(),
                            ((pc_fl & int(PotCalcFlag.GRANTS_EXTRA_TURN)) != 0).float(),
                        ],
                        dim=1,
                    ) * is_pc.float().unsqueeze(1)
                else:
                    is_pc = torch.zeros(Ne, device=dev, dtype=torch.bool)
                    pc_vals_5 = e_vals_7.new_zeros((Ne, 5))

                bt_mask = on_e | int_is_atk | is_foe | is_fc6 | is_pc
                bt_ctx = torch.zeros((BT + sink_bt, 19), device=dev, dtype=torch.float32).index_add(
                    0,
                    torch.where(bt_mask, ow_safe, s_bt),
                    torch.cat([e_vals_7, int_tot_dmg, foe_vals_3, fc6_vals_3, pc_vals_5], dim=1),
                )[:BT]
            else:
                b_ctx = torch.zeros((B, 13), device=dev, dtype=torch.float32)
                bt_ctx = torch.zeros((BT, 19), device=dev, dtype=torch.float32)
                foe_max_hits_bt = torch.zeros((BT,), device=dev, dtype=torch.float32)
                wp_min_b = torch.full((B,), 999.0, device=dev, dtype=torch.float32)

            # Unpack context views
            tv = tok_vars.view(B, T, 9)
            bt19 = bt_ctx.view(B, T, 19)
            foe_max_hits = foe_max_hits_bt.view(B, T)

            chains_amt_b = b_ctx[:, 0]
            unmovable_amt_b = b_ctx[:, 1]
            has_frail_b = b_ctx[:, 2] > 0.5
            has_no_blk_b = b_ctx[:, 3] > 0.5
            has_no_draw_b = b_ctx[:, 4] > 0.5
            disint_amt_b = b_ctx[:, 5]
            dex_amt_b = b_ctx[:, 6]
            has_turn_row_b = b_ctx[:, 12] > 0.5
            turn_inc_b = b_ctx[:, 7]
            turn_hp_now_b = b_ctx[:, 8]
            turn_hp_min_b = b_ctx[:, 9]
            turn_lethal_unav_b = b_ctx[:, 11]

            foe_enrage_bt = bt19[:, :, 1]
            foe_nemesis_bt = bt19[:, :, 3] > 0.5
            foe_intangible_bt = (bt19[:, :, 4] > 0.5) | (bt19[:, :, 13] > 0.5)
            foe_crab_rage_bt = bt19[:, :, 5] > 0.5
            foe_vuln_bt = bt19[:, :, 6] > 0.5
            foe_int_dmg_bt = bt19[:, :, 7]
            foe_has_row_bt = bt19[:, :, 10] > 0.5
            foe_inc_bt = torch.where(foe_has_row_bt, bt19[:, :, 8], foe_int_dmg_bt) * is_valid_foe_bt.float()
            foe_kill_flag_bt = bt19[:, :, 9] > 0.5
            fc6_ko_phase_bt = bt19[:, :, 11] > 0.5
            fc6_partner_enr_bt = bt19[:, :, 12] > 0.5

            # Total enemy incoming (fallback to sum of enemy intents if TURN absent)
            sum_foe_inc_b = foe_inc_bt.sum(dim=1)
            inc_enemy_dmg_b = torch.where(has_turn_row_b, turn_inc_b, sum_foe_inc_b)
            hp_loss_now_b = torch.where(has_turn_row_b, turn_hp_now_b, (inc_enemy_dmg_b - player_blk_b).clamp_min(0.0))

            # --- Enemy identities & boss summaries ---
            foe_model_bt = tr[:, :, self._cr_model].long() - self._cr_enemy_off
            foe_ehp_bt = (foe_hp_bt + foe_blk_bt).clamp_min(0.0)
            alive_foe_cnt_b = is_valid_foe_bt.float().sum(dim=1)
            min_foe_ehp_b = torch.where(is_valid_foe_bt, foe_ehp_bt, 1e9).amin(dim=1)

            is_queen_foe = is_valid_foe_bt & (self._id_m_queen > 0) & (foe_model_bt == self._id_m_queen)
            is_amalgam_foe = is_valid_foe_bt & (self._id_m_amalgam > 0) & (foe_model_bt == self._id_m_amalgam)
            queen_alive_b = is_queen_foe.any(dim=1)
            amalgam_alive_b = is_amalgam_foe.any(dim=1)
            both_qa_b = queen_alive_b & amalgam_alive_b

            is_ts_foe = is_valid_foe_bt & (self._id_m_test_subject > 0) & (foe_model_bt == self._id_m_test_subject)
            is_ts_p1_foe = is_ts_foe & (foe_enrage_bt > 0.5)
            has_ts_p1_b = is_ts_p1_foe.any(dim=1)
            ts_p1_ehp_b = torch.where(is_ts_p1_foe, foe_ehp_bt, 1e9).amin(dim=1)
            ts_p1_enrage_b = torch.where(is_ts_p1_foe, foe_enrage_bt, 0.0).amax(dim=1)
            ts_p1_fc6_ko_b = (is_ts_p1_foe & (fc6_ko_phase_bt | foe_kill_flag_bt)).any(dim=1)
            has_ts_nemesis_b = (is_ts_foe & foe_nemesis_bt).any(dim=1)

            is_kd_foe = is_valid_foe_bt & (self._id_m_knowledge_demon > 0) & (foe_model_bt == self._id_m_knowledge_demon)

            n_intang_foes_b = (is_valid_foe_bt & foe_intangible_bt).float().sum(dim=1)
            all_foes_intangible_b = (alive_foe_cnt_b > 0.5) & (n_intang_foes_b >= alive_foe_cnt_b - 0.5)
            all_foes_vuln_b = (alive_foe_cnt_b > 0.5) & ((is_valid_foe_bt & foe_vuln_bt).float().sum(dim=1) >= alive_foe_cnt_b - 0.5)

            crab_rage_cnt_b = (is_valid_foe_bt & foe_crab_rage_bt).float().sum(dim=1)
            other_crab_rage_bt = (crab_rage_cnt_b.unsqueeze(1) - (is_valid_foe_bt & foe_crab_rage_bt).float()) > 0.5
            foe_triggers_crab_rage = is_valid_foe_bt & (alive_foe_cnt_b.unsqueeze(1) >= 1.5) & (other_crab_rage_bt | fc6_partner_enr_bt)
            crab_partner_active_b = foe_triggers_crab_rage.any(dim=1)
            sum_crab_ehp_b = torch.where(is_valid_foe_bt, foe_ehp_bt, 0.0).sum(dim=1)
            min_crab_ehp_b = torch.where(foe_triggers_crab_rage, foe_ehp_bt, 1e9).amin(dim=1)
            partner_ehp_bt = (sum_crab_ehp_b.unsqueeze(1) - foe_ehp_bt).clamp_min(0.0)

            wp_is_one_b = (wp_min_b < 900.0) & (wp_min_b <= 1.5)
            next_wither_dmg_b = 3.0 * (1.0 + torch.floor((round_b - 1.0).clamp_min(0.0) / 3.0))

            # --- Card traits ---
            is_act_card_bt = (tt == int(Ent.CARD)) & (tr[:, :, self._c_seat].long() == act_seat_b1)
            is_hand_bt = is_act_card_bt & (tr[:, :, self._c_zone] == int(Zone.HAND)) & in_combat_bt
            is_hand_f = is_hand_bt.float()

            c_id_bt = tr[:, :, self._c_id].long().clamp(0, self._n_card_rows - 1)
            cb = self._c_bits[c_id_bt]
            cv = self._c_vals[c_id_bt]  # (B, T, 4): blk, dmg, draw, hits
            c_ecost_bt = tr[:, :, self._c_ecost].float()
            c_hf_bt = tr[:, :, self._c_hflags].int()
            c_can_play = is_hand_bt & ((c_hf_bt & int(HandFlag.CAN_PLAY)) != 0)
            c_glow_gold = (c_hf_bt & int(HandFlag.GLOW_GOLD)) != 0

            c_is_atk = (cb & _CB2_ATK) != 0
            c_is_skill = (cb & _CB2_SKILL) != 0
            c_is_power = (cb & _CB2_POWER) != 0
            c_is_basic_sd = (cb & _CB2_BASIC_SD) != 0
            c_gains_blk = (cb & _CB2_GAINS_BLK) != 0
            c_is_hv = (cb & _CB2_HIGH_VAL) != 0
            c_is_regret = (cb & _CB2_REGRET) != 0
            c_is_stack = (cb & _CB2_STACK) != 0
            c_is_wither = (cb & _CB2_WITHER) != 0
            c_is_exh_hand = (cb & _CB2_EXH_HAND) != 0
            c_is_sw = (cb & _CB2_SECOND_WIND) != 0
            c_is_ff = (cb & _CB2_FIEND_FIRE) != 0
            c_is_ee = (cb & _CB2_EVIL_EYE) != 0
            c_is_entr = (cb & _CB2_ENTRENCH) != 0
            c_is_toric = (cb & _CB2_TORIC) != 0
            c_is_surv_blk = (cb & _CB2_SURV_BLK) != 0
            c_is_imp_unm = (cb & _CB2_IMPERV_UNMOV) != 0
            c_is_disint_c = (cb & _CB2_DISINT_CARD) != 0
            c_is_kd_alt = (cb & _CB2_KD_ALT_CURSE) != 0
            c_is_aoe_atk = (cb & _CB2_AOE_ATK) != 0
            c_is_multi_hit = (cb & _CB2_MULTI_HIT_ATK) != 0

            hand_cnt_b = is_hand_f.sum(dim=1)
            hand_other_bt = (hand_cnt_b.unsqueeze(1) - 1.0).clamp_min(0.0) * is_hand_f
            is_non_atk_h = is_hand_bt & (~c_is_atk)
            hand_non_atk_other_bt = (is_non_atk_h.float().sum(dim=1, keepdim=True) - is_non_atk_h.float()).clamp_min(0.0) * is_hand_f

            v_dmg, v_blk_any, v_blk_ex, v_blk_base, v_has_blk_ex, v_cards, v_hits, v_disint = (
                tv[:, :, 0], tv[:, :, 1], tv[:, :, 2], tv[:, :, 3], tv[:, :, 4], tv[:, :, 5], tv[:, :, 6], tv[:, :, 7]
            )
            eff_dmg_1 = torch.where(v_dmg > 0.0, v_dmg, cv[:, :, 1])
            eff_hits = torch.where(
                v_hits > 0.5,
                v_hits,
                torch.where(c_is_ff, hand_other_bt.clamp_min(1.0), cv[:, :, 3]),
            )
            eff_hits = torch.where(c_is_multi_hit & (eff_hits < 2.0), torch.full_like(eff_hits, 2.0), eff_hits)
            c_dmg_val = eff_dmg_1 * eff_hits

            eff_blk_raw = torch.where(
                c_is_stack,
                torch.where(v_blk_any > 0.0, v_blk_any, discard_cnt_b.unsqueeze(1)),
                torch.where(v_blk_any > 0.0, v_blk_any, cv[:, :, 0]),
            )
            c_blk_val = (
                torch.where(c_is_sw, eff_blk_raw * hand_non_atk_other_bt, 0.0)
                + torch.where(c_is_ee, eff_blk_raw * torch.where(c_glow_gold, 2.0, 1.0), 0.0)
                + torch.where(c_is_entr, player_blk_b.unsqueeze(1), 0.0)
                + torch.where(~(c_is_sw | c_is_ee | c_is_entr), eff_blk_raw, 0.0)
            )
            c_blk_rank_val = torch.where(c_is_toric, c_blk_val * 3.0, c_blk_val)

            card_draw_own = torch.where(cv[:, :, 2] > 0.0, torch.where(v_cards > 0.0, v_cards, cv[:, :, 2]), 0.0)
            no_draw_f = (~has_no_draw_b).float().unsqueeze(1)

            # Hand aggregate offense & defense
            est_play_atk_dmg_b = torch.where(c_can_play & c_is_atk, c_dmg_val, 0.0).sum(dim=1)
            sum_play_blk_b = torch.where(c_can_play & (~c_is_entr), c_blk_val, 0.0).sum(dim=1)
            hp_loss_min_b = torch.where(
                has_turn_row_b, turn_hp_min_b, (inc_enemy_dmg_b - player_blk_b - sum_play_blk_b).clamp_min(0.0)
            )
            any_play_atk_b = (c_can_play & c_is_atk).any(dim=1)
            n_play_blk_cards_b = (c_can_play & c_gains_blk & (c_blk_val > 0.5)).float().sum(dim=1)
            any_play_hv_b = (c_can_play & (c_is_hv | (c_blk_val >= 12.0) | (c_dmg_val >= 16.0))).any(dim=1)

            # =====================================================================
            # BRANCH 1: Combat Acting-Seat Zone.HAND Ent.CARD (16 dims)
            # =====================================================================
            hp_bt = player_hp_b.unsqueeze(1).expand(B, T)
            blk_bt = player_blk_b.unsqueeze(1).expand(B, T)
            inc_loss_bt = hp_loss_now_b.unsqueeze(1).expand(B, T)

            # 1A. ChainsOfBindingPower per-card BOUND lockout ranking [0..3]
            c_is_bound = is_hand_bt & (self._id_aff_bound > 0) & (tr[:, :, self._c_aff].long() == self._id_aff_bound)
            has_chains_b = (chains_amt_b > 0.5) | c_is_bound.any(dim=1)
            c_bound_play = c_is_bound & c_can_play & has_chains_b.unsqueeze(1)
            bound_play_cnt_b = c_bound_play.float().sum(dim=1, keepdim=True)
            multi_bound_play = c_bound_play & (bound_play_cnt_b > 1.5)

            c_bound_kills = c_bound_play & c_is_atk & (alive_foe_cnt_b.unsqueeze(1) > 0.5) & (c_dmg_val >= min_foe_ehp_b.unsqueeze(1) - 1e-3)
            bound_score = (
                40.0 * c_bound_kills.float()
                + 25.0 * c_is_hv.float()
                + 1.5 * c_blk_rank_val * (1.0 + (inc_loss_bt > 0.5).float())
                + 1.0 * c_dmg_val
            )
            bound_score_masked = torch.where(c_bound_play, bound_score, -1e9)
            max_bound_score = bound_score_masked.amax(dim=1, keepdim=True)
            max_bound_blk = torch.where(c_bound_play, c_blk_rank_val, -1e9).amax(dim=1, keepdim=True)
            hv_bound_cnt = (c_bound_play & c_is_hv).float().sum(dim=1, keepdim=True)
            other_hv_bound = (hv_bound_cnt - (c_bound_play & c_is_hv).float()) > 0.5
            kill_bound_cnt = c_bound_kills.float().sum(dim=1, keepdim=True)
            other_kill_bound = (kill_bound_cnt - c_bound_kills.float()) > 0.5

            f_bound_id_cnt = c_is_bound.float() * (0.5 + 0.5 * (bound_play_cnt_b / 3.0).clamp(0.0, 1.0))
            f_bound_top_beacon = torch.where(
                multi_bound_play & (bound_score >= max_bound_score - 1e-3),
                1.0,
                torch.where(c_bound_play & (bound_play_cnt_b <= 1.5) & (c_is_hv | c_bound_kills), 0.5, 0.0),
            )
            f_bound_lockout_pen = torch.where(
                multi_bound_play & (bound_score < max_bound_score - 1e-3),
                -((max_bound_score - bound_score) / 25.0).clamp(0.25, 2.0),
                0.0,
            )
            better_blk_or_hv_locked = (
                (other_hv_bound & (~c_is_hv))
                | (other_kill_bound & (~c_bound_kills))
                | ((inc_loss_bt > 0.5) & (c_blk_rank_val < max_bound_blk - 2.5))
            )
            f_bound_better_locked = torch.where(
                multi_bound_play,
                torch.where(better_blk_or_hv_locked, -1.0, 1.0),
                0.0,
            )

            # 1B. Regret EOT unblockable hand-count damage [4..5]
            n_regret_b = (is_hand_bt & c_is_regret).float().sum(dim=1, keepdim=True)
            has_regret_b = n_regret_b > 0.5
            regret_eot_now = n_regret_b * hand_cnt_b.unsqueeze(1)
            f_regret_alarm = torch.where(
                has_regret_b, (regret_eot_now / hp_bt.clamp_min(1.0)).clamp(0.0, 2.0), 0.0
            ) * is_hand_f
            proj_regret_after = n_regret_b * (hand_cnt_b.unsqueeze(1) - 1.0 + card_draw_own * no_draw_f).clamp_min(0.0)
            pure_draw_card = (card_draw_own > 0.5) & (~c_is_exh_hand) & (~has_no_draw_b.unsqueeze(1))
            f_regret_draw_guard = torch.where(
                has_regret_b & is_hand_bt,
                torch.where(
                    c_is_exh_hand,
                    1.0,
                    torch.where(
                        pure_draw_card & (proj_regret_after >= hp_bt - 0.5),
                        -1.5,
                        torch.where(
                            pure_draw_card & (proj_regret_after > regret_eot_now + 0.5) & (proj_regret_after >= 0.65 * hp_bt),
                            -0.75,
                            torch.where(
                                (~pure_draw_card) & c_can_play & (regret_eot_now >= hp_bt - 0.5),
                                0.5,
                                0.0,
                            ),
                        ),
                    ),
                ),
                0.0,
            )

            # 1C. Stack draw-reshuffle ordering [6]
            has_stack_h = (is_hand_bt & c_is_stack).any(dim=1, keepdim=True)
            stack_setup = has_stack_h & (discard_cnt_b.unsqueeze(1) >= 7.5) & (draw_cnt_b.unsqueeze(1) <= 3.5) & (~has_no_draw_b.unsqueeze(1))
            any_play_draw_b = (c_can_play & (card_draw_own > 0.5)).any(dim=1, keepdim=True)
            stack_scale = (discard_cnt_b.unsqueeze(1) / 15.0).clamp(0.5, 2.0)
            triggers_reshuffle = (card_draw_own > 0.5) & (card_draw_own >= draw_cnt_b.unsqueeze(1) - 0.5)
            f_stack_order = torch.where(
                stack_setup & is_hand_bt,
                torch.where(
                    c_is_stack & any_play_draw_b,
                    stack_scale,
                    torch.where(
                        (~c_is_stack) & triggers_reshuffle,
                        -stack_scale,
                        torch.where((~c_is_stack) & (card_draw_own > 0.5), -0.35 * stack_scale, 0.0),
                    ),
                ),
                0.0,
            )

            # 1D. UnmovablePower exact Block-card count fix [7..8]
            no_unmov_blk = (v_blk_base + dex_amt_b.unsqueeze(1)).clamp_min(0.0) * torch.where(
                has_frail_b.unsqueeze(1), 0.75, 1.0
            )
            has_valid_blk_var_card = is_hand_bt & (v_has_blk_ex > 0.5) & (no_unmov_blk >= 2.0)
            card_shows_unmov_2x = has_valid_blk_var_card & (v_blk_ex >= 1.5 * no_unmov_blk)
            any_blk_var_in_hand_b = has_valid_blk_var_card.any(dim=1)
            unmov_armed_from_var_b = card_shows_unmov_2x.any(dim=1)
            unmov_armed_fallback_b = (player_blk_b <= 0.5) | (cards_turn_b < unmovable_amt_b)
            unmov_armed_b = (unmovable_amt_b > 0.5) & (~has_no_blk_b) & torch.where(
                any_blk_var_in_hand_b, unmov_armed_from_var_b, unmov_armed_fallback_b
            )
            is_unmov_blk_card = is_hand_bt & c_gains_blk & (c_blk_rank_val > 0.5) & (~c_is_entr)
            max_play_blk = torch.where(c_can_play & is_unmov_blk_card, c_blk_rank_val, 0.0).amax(dim=1, keepdim=True)
            unmov_bt = unmov_armed_b.unsqueeze(1) & is_unmov_blk_card
            is_best_blk = c_can_play & (c_blk_rank_val >= max_play_blk - 0.5) & (max_play_blk > 0.5)
            is_weak_blk = c_can_play & (c_blk_rank_val < max_play_blk - 3.5)
            f_unmov_rank = torch.where(
                unmov_bt,
                torch.where(
                    is_best_blk,
                    (c_blk_rank_val / 15.0).clamp(0.4, 2.0),
                    torch.where(is_weak_blk, -1.0, 0.0),
                ),
                0.0,
            )
            f_unmov_delta = torch.where(
                unmov_bt,
                torch.where(
                    is_best_blk,
                    (c_blk_rank_val / 25.0).clamp(0.2, 2.0),
                    torch.where(is_weak_blk, ((c_blk_rank_val - max_play_blk) / 20.0).clamp(-2.0, -0.2), 0.0),
                ),
                0.0,
            )

            # 1E. TestSubject 3-Phase Pacing [9..11]
            ts_p1_killable_b = has_ts_p1_b & (ts_p1_fc6_ko_b | (est_play_atk_dmg_b >= ts_p1_ehp_b - 1e-3))
            single_kills_ts_p1 = has_ts_p1_b.unsqueeze(1) & c_is_atk & (c_dmg_val >= ts_p1_ehp_b.unsqueeze(1) - 1e-3)
            f_ts_p1_urg = torch.where(
                has_ts_p1_b.unsqueeze(1) & is_hand_bt,
                torch.where(
                    ts_p1_killable_b.unsqueeze(1),
                    torch.where(
                        c_can_play & c_is_atk,
                        torch.where(single_kills_ts_p1, 2.0, 1.5),
                        torch.where(c_can_play & c_is_skill, -0.75, 0.0),
                    ),
                    torch.where(
                        c_can_play & c_is_atk,
                        (c_dmg_val / ts_p1_ehp_b.unsqueeze(1).clamp_min(1.0)).clamp(0.2, 1.0),
                        torch.where(
                            c_can_play & c_is_skill,
                            -(0.5 * (ts_p1_enrage_b.unsqueeze(1) / 3.0).clamp(0.5, 2.0)),
                            0.0,
                        ),
                    ),
                ),
                0.0,
            )
            single_hit_atk = c_is_atk & (eff_hits <= 1.5)
            f_ts_p3_intang_waste = torch.where(
                all_foes_intangible_b.unsqueeze(1) & is_hand_bt,
                torch.where(
                    single_hit_atk,
                    torch.where((c_ecost_bt >= 0.5) & (inc_loss_bt > 0.5), -1.5, -1.0),
                    torch.where((c_blk_val > 0.5) | c_is_power, 1.0, 0.0),
                ),
                0.0,
            )
            f_ts_p3_nemesis = torch.where(
                has_ts_nemesis_b.unsqueeze(1) & is_hand_bt,
                torch.where(
                    all_foes_intangible_b.unsqueeze(1),
                    torch.where(
                        (c_blk_val > 0.5) | c_is_power | c_is_toric | c_is_entr,
                        0.75,
                        torch.where(single_hit_atk & (c_ecost_bt >= 1.5), -0.75, 0.0),
                    ),
                    torch.where(c_is_atk, 0.75, 0.0),
                ),
                0.0,
            )

            # 1F. Aeonglass WP==1 Non-Attack Turn Wither Guard [12..13]
            wither_dmg_now_b = torch.where(
                is_hand_bt & c_is_wither, torch.where(v_dmg > 0.0, v_dmg, next_wither_dmg_b.unsqueeze(1)), 0.0
            ).sum(dim=1)
            wither_after_bt = (wither_dmg_now_b + next_wither_dmg_b).unsqueeze(1)
            is_non_atk_turn_b = inc_enemy_dmg_b <= 0.5
            blk_after_card = blk_bt + c_blk_val
            unblk_wither_bt = (wither_after_bt - blk_after_card).clamp_min(0.0)
            wither_bleeds = unblk_wither_bt > 0.5
            c_kills_foe = c_is_atk & (alive_foe_cnt_b.unsqueeze(1) > 0.5) & (c_dmg_val >= min_foe_ehp_b.unsqueeze(1) - 1e-3)
            f_wp1_guard = torch.where(
                wp_is_one_b.unsqueeze(1) & is_hand_bt,
                torch.where(
                    c_kills_foe & (alive_foe_cnt_b.unsqueeze(1) <= 1.5),
                    1.0,
                    torch.where(
                        is_non_atk_turn_b.unsqueeze(1) & (unblk_wither_bt >= hp_bt - 0.5) & wither_bleeds,
                        -2.0,
                        torch.where(
                            is_non_atk_turn_b.unsqueeze(1) & wither_bleeds & (c_blk_val < next_wither_dmg_b.unsqueeze(1)),
                            -1.5,
                            torch.where(
                                is_non_atk_turn_b.unsqueeze(1) & c_is_basic_sd,
                                -0.75,
                                torch.where(wither_bleeds & (c_blk_val <= 0.5), -0.6, 0.0),
                            ),
                        ),
                    ),
                ),
                0.0,
            )
            f_wp1_unblk_norm = torch.where(
                wp_is_one_b.unsqueeze(1) & is_hand_bt,
                (unblk_wither_bt / hp_bt.clamp_min(1.0)).clamp(0.0, 2.0),
                0.0,
            )

            # 1G. CrabRagePower Hand Guard [14] + Queen+Amalgam / Crab AoE Hand Synergy [15]
            both_crabs_killable_b = crab_partner_active_b & (est_play_atk_dmg_b >= sum_crab_ehp_b - 1e-3)
            crab_low_hp_risk_b = (hp_ratio_b < 0.40) | (hp_loss_now_b > 0.5)
            atk_triggers_crab = c_is_atk & (~c_is_aoe_atk) & (c_dmg_val >= min_crab_ehp_b.unsqueeze(1) - 1e-3)
            f_crab_hand_guard = torch.where(
                crab_partner_active_b.unsqueeze(1) & (~both_crabs_killable_b.unsqueeze(1)) & is_hand_bt,
                torch.where(
                    atk_triggers_crab & crab_low_hp_risk_b.unsqueeze(1),
                    -1.25,
                    torch.where(
                        atk_triggers_crab,
                        -0.5,
                        torch.where(crab_low_hp_risk_b.unsqueeze(1) & (c_blk_val > 0.5), 1.0, 0.0),
                    ),
                ),
                0.0,
            )

            amalgam_ehp_b = torch.where(is_amalgam_foe, foe_ehp_bt, 1e9).amin(dim=1)
            amalgam_inc_b = torch.where(is_amalgam_foe, foe_inc_bt, 0.0).amax(dim=1)
            amalgam_hits_b = torch.where(is_amalgam_foe, foe_max_hits, 0.0).amax(dim=1)
            amalgam_killable_b = amalgam_alive_b & (
                (is_amalgam_foe & foe_kill_flag_bt).any(dim=1) | (est_play_atk_dmg_b >= amalgam_ehp_b - 1e-3)
            )
            amalgam_urgent_b = both_qa_b & (amalgam_killable_b | (amalgam_hits_b >= 2.5) | (amalgam_inc_b >= 25.0))
            f_qa_crab_hand = torch.where(
                amalgam_urgent_b.unsqueeze(1) & is_hand_bt,
                torch.where(
                    c_can_play & c_is_atk,
                    (0.5 + 0.5 * (c_dmg_val / amalgam_ehp_b.unsqueeze(1).clamp_min(1.0))).clamp(0.5, 1.5),
                    0.0,
                ),
                torch.where(
                    crab_partner_active_b.unsqueeze(1) & is_hand_bt & c_can_play & c_is_aoe_atk,
                    0.75,
                    0.0,
                ),
            )

            hand_feats_bt = (
                torch.stack(
                    [
                        f_bound_id_cnt,
                        f_bound_top_beacon,
                        f_bound_lockout_pen,
                        f_bound_better_locked,
                        f_regret_alarm,
                        f_regret_draw_guard,
                        f_stack_order,
                        f_unmov_rank,
                        f_unmov_delta,
                        f_ts_p1_urg,
                        f_ts_p3_intang_waste,
                        f_ts_p3_nemesis,
                        f_wp1_guard,
                        f_wp1_unblk_norm,
                        f_crab_hand_guard,
                        f_qa_crab_hand,
                    ],
                    dim=-1,
                )
                * is_hand_f.unsqueeze(-1)
            )
            hand_active = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            hand_feats = hand_feats_bt.reshape(BT, IC2_HAND_NUMS).to(dtype)

            # =====================================================================
            # BRANCH 2: Living Hittable Enemy Ent.CREATURE (8 dims)
            # =====================================================================
            is_foe_f = is_valid_foe_bt.float()
            foe_killable_bt = is_valid_foe_bt & (foe_kill_flag_bt | (est_play_atk_dmg_b.unsqueeze(1) >= foe_ehp_bt - 1e-3))
            queen_killable_b = (is_queen_foe & foe_killable_bt).any(dim=1)
            amalgam_high_threat_bt = is_amalgam_foe & ((foe_max_hits >= 2.5) | (foe_inc_bt >= 25.0))

            c_qa_prio = torch.where(
                both_qa_b.unsqueeze(1) & is_amalgam_foe,
                torch.where(queen_killable_b.unsqueeze(1), -0.5, torch.where(amalgam_high_threat_bt, 1.5, 1.0)),
                torch.where(
                    both_qa_b.unsqueeze(1) & is_queen_foe,
                    torch.where(
                        queen_killable_b.unsqueeze(1),
                        1.5,
                        torch.where(amalgam_killable_b.unsqueeze(1), -1.5, -1.0),
                    ),
                    0.0,
                ),
            )
            c_amalg_kill_threat = torch.where(
                both_qa_b.unsqueeze(1) & is_amalgam_foe,
                1.0 * foe_killable_bt.float()
                + 0.5 * (foe_inc_bt / 30.0).clamp(0.0, 2.0)
                + 0.5 * (foe_max_hits >= 2.5).float(),
                torch.where(
                    both_qa_b.unsqueeze(1) & is_queen_foe & amalgam_killable_b.unsqueeze(1) & (~queen_killable_b.unsqueeze(1)),
                    -1.0,
                    0.0,
                ),
            )
            c_ts_p1_target = torch.where(
                is_ts_p1_foe,
                1.0 * (foe_killable_bt | fc6_ko_phase_bt).float()
                + 0.5 * (1.0 - (foe_ehp_bt / 120.0).clamp(0.0, 1.0)),
                0.0,
            )
            c_intang_pen = torch.where(is_valid_foe_bt & foe_intangible_bt, -1.0, 0.0)
            crab_haz_mask = foe_triggers_crab_rage & (~both_crabs_killable_b.unsqueeze(1))
            c_crab_haz = torch.where(
                crab_haz_mask,
                torch.where(
                    (hp_ratio_b.unsqueeze(1) < 0.40) | (foe_killable_bt & (partner_ehp_bt > 60.0)),
                    -1.5,
                    -(0.5 + 0.5 * (partner_ehp_bt / 150.0).clamp(0.0, 1.0)),
                ),
                0.0,
            )
            c_chains_owner = torch.where(
                is_queen_foe,
                torch.where(has_chains_b.unsqueeze(1), 1.0, 0.5),
                0.0,
            )
            c_disint_owner = torch.where(
                is_kd_foe,
                1.0 + (disint_amt_b.unsqueeze(1) / 10.0).clamp(0.0, 1.0),
                0.0,
            )
            c_threat_kill = (
                (foe_inc_bt / hp_bt.clamp_min(1.0)).clamp(0.0, 2.0)
                * torch.where(foe_killable_bt & (~foe_intangible_bt), 1.0, 0.35)
                * torch.where(crab_haz_mask, 0.25, 1.0)
            ) * is_foe_f

            cre_feats_bt = (
                torch.stack(
                    [
                        c_qa_prio,
                        c_amalg_kill_threat,
                        c_ts_p1_target,
                        c_intang_pen,
                        c_crab_haz,
                        c_chains_owner,
                        c_disint_owner,
                        c_threat_kill,
                    ],
                    dim=-1,
                )
                * is_foe_f.unsqueeze(-1)
            )
            cre_active = (is_valid_foe_bt & (cre_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            cre_feats = cre_feats_bt.reshape(BT, IC2_CRE_NUMS).to(dtype)

            # =====================================================================
            # BRANCH 3: Acting-Seat Combat Ent.POTION (8 dims)
            # =====================================================================
            pot_id_bt = tr[:, :, self._pot_id].long().clamp(0, self._n_pot_rows - 1)
            is_pot_bt = (
                (tt == int(Ent.POTION))
                & (tr[:, :, self._pot_zone] == int(ItemZone.OWNED))
                & (tr[:, :, self._pot_seat].long() == act_seat_b1)
                & (pot_id_bt > 0)
                & in_combat_bt
            )
            is_pot_f = is_pot_bt.float()
            pot_usable_f = ((tr[:, :, self._pot_flags].int() & int(PotionFlag.USABLE)) != 0).float()
            pv = self._pot_vals[pot_id_bt]  # (B, T, 8)
            pot_dmg = pv[:, :, 0]
            pot_is_aoe = pv[:, :, 1]
            pot_is_cgen = pv[:, :, 2]
            pot_is_vuln = pv[:, :, 3]
            pot_is_speed = pv[:, :, 4]
            pot_is_dup = pv[:, :, 5]
            pot_is_amber = pv[:, :, 6]
            pot_is_fairy = pv[:, :, 7]

            pc_dkill = bt19[:, :, 14]
            pc_len = bt19[:, :, 15]
            pc_sl = bt19[:, :, 16]
            pc_rl = bt19[:, :, 17]
            pc_xt = bt19[:, :, 18]

            boss_el_f = (is_boss_b | is_elite_b).float().unsqueeze(1)
            lethal_surv_urg = torch.maximum(
                turn_lethal_unav_b, ((hp_loss_min_b >= player_hp_b - 0.5) & (hp_loss_min_b > 0.5)).float()
            ).unsqueeze(1)
            high_bleed_urg = (
                boss_el_f
                * (
                    (hp_ratio_b.unsqueeze(1) < 0.55).float()
                    + (hp_loss_min_b.unsqueeze(1) / hp_bt.clamp_min(1.0)).clamp(0.0, 1.0)
                )
            ).clamp(0.0, 2.0)
            a3_boss_urg = (
                (is_boss_b & (act_idx_b >= 1.5)).float().unsqueeze(1)
                * (0.5 + 0.5 * (hp_ratio_b.unsqueeze(1) < 0.65).float() + 0.5 * (inc_loss_bt > 0.5).float())
            )
            urg_gate = torch.maximum(torch.maximum(lethal_surv_urg * 1.5, high_bleed_urg), a3_boss_urg)

            pot_dmg_kills = (pot_dmg > 0.5) & (
                ((alive_foe_cnt_b.unsqueeze(1) > 0.5) & (pot_dmg >= min_foe_ehp_b.unsqueeze(1) - 1e-3))
                | (
                    (alive_foe_cnt_b.unsqueeze(1) > 0.5)
                    & (min_foe_ehp_b.unsqueeze(1) <= est_play_atk_dmg_b.unsqueeze(1) + pot_dmg + 1e-3)
                    & (min_foe_ehp_b.unsqueeze(1) > est_play_atk_dmg_b.unsqueeze(1) + 0.5)
                )
                | (pc_dkill > 0.5)
                | (pc_len > 0.5)
            )
            is_v2_pot = (
                (pot_dmg > 0.5)
                | (pot_is_cgen > 0.5)
                | (pot_is_vuln > 0.5)
                | (pot_is_speed > 0.5)
                | (pot_is_dup > 0.5)
                | (pot_is_amber > 0.5)
                | (pc_xt > 0.5)
            ).float()

            p_dmg_f = (
                pot_usable_f
                * (pot_dmg > 0.5).float()
                * (1.5 * pot_dmg_kills.float() + 0.5 * pot_is_aoe * (alive_foe_cnt_b.unsqueeze(1) >= 1.5).float() + 0.5 * urg_gate)
                * (1.0 - all_foes_intangible_b.float().unsqueeze(1))
            )
            p_cgen_f = (
                pot_usable_f
                * pot_is_cgen
                * torch.maximum(urg_gate, 0.5 * boss_el_f * (round_b.unsqueeze(1) <= 4.5).float())
            )
            p_vuln_f = (
                pot_usable_f
                * pot_is_vuln
                * (1.0 - all_foes_vuln_b.float().unsqueeze(1))
                * (0.5 * any_play_atk_b.float().unsqueeze(1) + 0.5 * (est_play_atk_dmg_b.unsqueeze(1) / 25.0).clamp(0.0, 1.5))
                * torch.maximum(urg_gate, boss_el_f)
            )
            p_speed_f = (
                pot_usable_f
                * pot_is_speed
                * (
                    0.5 * (n_play_blk_cards_b.unsqueeze(1) / 2.0).clamp(0.0, 1.5)
                    + 0.5 * (inc_loss_bt / 15.0).clamp(0.0, 1.5)
                )
                * torch.maximum(urg_gate, (hp_loss_min_b.unsqueeze(1) > 0.5).float())
            )
            p_dup_f = (
                pot_usable_f
                * pot_is_dup
                * (0.5 * any_play_hv_b.float().unsqueeze(1) + 0.5 * torch.maximum(urg_gate, boss_el_f))
            )
            p_amber_f = (
                pot_usable_f
                * torch.maximum(pot_is_amber, pc_xt)
                * (1.0 + 0.5 * (hp_ratio_b.unsqueeze(1) < 0.65).float() + 1.0 * lethal_surv_urg + 0.5 * boss_el_f)
            )
            p_lethal_f = (
                pot_usable_f
                * (1.0 - pot_is_fairy)
                * torch.maximum(
                    torch.maximum(pc_sl, pc_dkill),
                    torch.maximum(
                        lethal_surv_urg * torch.maximum(is_v2_pot, (pc_rl > 0.5).float()),
                        pot_dmg_kills.float(),
                    ),
                )
            )
            p_urg_gate_f = pot_usable_f * (1.0 - pot_is_fairy) * is_v2_pot * urg_gate

            pot_feats_bt = (
                torch.stack(
                    [
                        p_dmg_f,
                        p_cgen_f,
                        p_vuln_f,
                        p_speed_f,
                        p_dup_f,
                        p_amber_f,
                        p_lethal_f,
                        p_urg_gate_f,
                    ],
                    dim=-1,
                )
                * is_pot_f.unsqueeze(-1)
            )
            pot_active = (is_pot_bt & (pot_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            pot_feats = pot_feats_bt.reshape(BT, IC2_POT_NUMS).to(dtype)

            # =====================================================================
            # BRANCH 4: Non-Combat Ent.OPTION (REST) & Combat Zone.CHOICE (8 dims)
            # =====================================================================
            # 4A. Low-HP Pre-Boss SMITH vs REST (HEAL) Guard
            is_rest_opt_bt = (
                (tt == int(Ent.OPTION))
                & (~in_combat_bt)
                & (kind_b.unsqueeze(1) == int(Kind.REST))
                & (tr[:, :, self._opt_kind].long() == int(OptionKind.REST_OPTION))
            )
            rest_key_bt = tr[:, :, self._opt_key].long() - self._rest_opt_off
            is_rest_heal = is_rest_opt_bt & (self._id_rest_heal > 0) & (rest_key_bt == self._id_rest_heal)
            is_rest_smith = is_rest_opt_bt & (self._id_rest_smith > 0) & (rest_key_bt == self._id_rest_smith)
            is_rest_hs = is_rest_heal | is_rest_smith

            pre_boss_floor_b = (
                ((total_floor_b >= 13.5) & (total_floor_b <= 16.5))
                | ((total_floor_b >= 30.5) & (total_floor_b <= 34.5))
                | ((total_floor_b >= 44.5) & (total_floor_b <= 47.5))
                | ((map_rows_b > 0.5) & (cur_row_b >= 0.0) & ((map_rows_b - cur_row_b) <= 3.5))
            )
            hp_lt_60 = (hp_ratio_b < 0.60).float().unsqueeze(1)
            hp_lt_45 = (hp_ratio_b < 0.45).float().unsqueeze(1)
            hp_def_60 = ((0.65 - hp_ratio_b) / 0.35).clamp(0.0, 1.5).unsqueeze(1)
            pre_boss_f = pre_boss_floor_b.float().unsqueeze(1)
            a3_pre_boss = (total_floor_b >= 44.5).float().unsqueeze(1)

            rest_sign = torch.where(is_rest_heal, 1.0, torch.where(is_rest_smith, -1.0, 0.0))
            o_rest_low_hp = rest_sign * (0.75 * hp_lt_60 + 0.75 * hp_lt_45) * (1.0 + 0.5 * pre_boss_f)
            o_rest_preboss = rest_sign * pre_boss_f * hp_def_60 * (1.0 + 0.5 * a3_pre_boss)
            o_rest_hp_contrast = torch.where(
                is_rest_heal,
                1.0 - hp_ratio_b.unsqueeze(1),
                torch.where(
                    is_rest_smith,
                    torch.where(hp_ratio_b.unsqueeze(1) < 0.65, -(1.0 - hp_ratio_b.unsqueeze(1)), hp_ratio_b.unsqueeze(1) - 0.65),
                    0.0,
                ),
            )

            # 4B. Combat Zone.CHOICE: ChoicesParadox Survival Block & KnowledgeDemon Disintegration Curse
            is_choice_bt = (
                is_act_card_bt
                & (tr[:, :, self._c_zone] == int(Zone.CHOICE))
                & in_combat_bt
                & (kind_b.unsqueeze(1) == int(Kind.CARD_SELECT))
            )
            has_disint_choice_b = (is_choice_bt & c_is_disint_c).any(dim=1, keepdim=True)
            is_kd_choice_bt = is_choice_bt & has_disint_choice_b

            is_paradox_or_disc_b = (
                ((self._id_pr_paradox > 0) & (prompt_id_b == self._id_pr_paradox))
                | ((self._id_pr_choose > 0) & (prompt_id_b == self._id_pr_choose))
                | (kind_sub_b == int(CardSelectSub.CHOOSE_A_CARD))
            ).unsqueeze(1)
            is_disc_choice_bt = is_choice_bt & is_paradox_or_disc_b & (~has_disint_choice_b)

            heavy_inc_b = (
                (hp_loss_now_b >= 10.0)
                | ((hp_loss_now_b > 0.5) & (hp_ratio_b < 0.55))
                | (inc_enemy_dmg_b >= 20.0)
            ).unsqueeze(1)
            choice_is_surv_blk = is_disc_choice_bt & (c_is_surv_blk | (c_blk_val >= 10.0))
            has_surv_blk_choice_b = choice_is_surv_blk.any(dim=1, keepdim=True)

            o_paradox_surv = torch.where(
                is_disc_choice_bt & heavy_inc_b,
                torch.where(
                    c_is_imp_unm,
                    1.5,
                    torch.where(
                        choice_is_surv_blk,
                        1.0,
                        torch.where(c_is_power & (~c_is_imp_unm) & has_surv_blk_choice_b, -0.75, 0.0),
                    ),
                ),
                0.0,
            )
            o_paradox_cov = torch.where(
                is_disc_choice_bt & (inc_loss_bt > 0.5),
                torch.where(
                    c_is_imp_unm & c_is_power,
                    0.75 * (inc_enemy_dmg_b.unsqueeze(1) / inc_loss_bt.clamp_min(1.0)).clamp(0.0, 1.5),
                    (c_blk_val / inc_loss_bt.clamp_min(1.0)).clamp(0.0, 2.0),
                ),
                0.0,
            )

            new_disint_amt = torch.where(v_disint > 0.5, v_disint, 6.0)
            proj_disint = disint_amt_b.unsqueeze(1) + new_disint_amt
            has_existing_disint = disint_amt_b.unsqueeze(1) >= 1.0
            o_kd_disint_pen = torch.where(
                is_kd_choice_bt & c_is_disint_c,
                torch.where(
                    has_existing_disint & ((proj_disint >= 12.0) | (hp_ratio_b.unsqueeze(1) < 0.70)),
                    -1.5,
                    torch.where(
                        has_existing_disint,
                        -1.0,
                        torch.where(hp_ratio_b.unsqueeze(1) < 0.65, -0.4, 0.0),
                    ),
                ),
                torch.where(
                    is_kd_choice_bt & c_is_kd_alt & has_existing_disint,
                    1.0,
                    0.0,
                ),
            )
            o_kd_pressure = torch.where(
                is_kd_choice_bt & c_is_disint_c,
                (proj_disint / (hp_bt.clamp_min(1.0) * 0.25)).clamp(0.0, 2.0),
                torch.where(
                    is_kd_choice_bt & c_is_kd_alt,
                    -(disint_amt_b.unsqueeze(1) / 10.0).clamp(0.0, 1.5),
                    0.0,
                ),
            )

            is_opt_target_bt = is_rest_hs | is_disc_choice_bt | is_kd_choice_bt
            o_mode = torch.where(
                is_rest_hs,
                1.0,
                torch.where(is_kd_choice_bt, -1.0, torch.where(is_disc_choice_bt, -0.5, 0.0)),
            )

            opt_feats_bt = (
                torch.stack(
                    [
                        o_rest_low_hp,
                        o_rest_preboss,
                        o_rest_hp_contrast,
                        o_paradox_surv,
                        o_paradox_cov,
                        o_kd_disint_pen,
                        o_kd_pressure,
                        o_mode,
                    ],
                    dim=-1,
                )
                * is_opt_target_bt.float().unsqueeze(-1)
            )
            # Only activate opt tokens when at least one semantic feature (cols 0..6) is non-zero
            opt_sem_nz = opt_feats_bt[:, :, :7].abs().sum(dim=-1) > 0.0
            opt_feats_bt = opt_feats_bt * opt_sem_nz.float().unsqueeze(-1)
            opt_active = (is_opt_target_bt & opt_sem_nz).reshape(BT).to(dtype)
            opt_feats = opt_feats_bt.reshape(BT, IC2_OPT_NUMS).to(dtype)

        return hand_feats, hand_active, cre_feats, cre_active, pot_feats, pot_active, opt_feats, opt_active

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
        var_raw: Tensor | None = None,
        var_owner: Tensor | None = None,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init Ironclad Control v2 residuals onto ``P_tok`` (``(BT, d)``) for HAND, CREATURE, POTION, OPTION/CHOICE."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            hand_f, hand_m, cre_f, cre_m, pot_f, pot_m, opt_f, opt_m = pre_feats
        else:
            if (
                tok_types is None
                or tok_raw is None
                or (kid_owner.shape[0] > 0 and (kid_types is None or kid_raw is None))
                or (var_owner is not None and var_owner.shape[0] > 0 and var_raw is None)
            ):
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types = full_types[:BT]
                tok_raw = full_raw[:BT]
                k0 = BT
                v0 = BT + kid_owner.shape[0]
                kid_types = full_types[k0:v0]
                kid_raw = full_raw[k0:v0]
                if var_owner is not None:
                    a0 = v0 + var_owner.shape[0]
                    var_raw = full_raw[v0:a0]
            hand_f, hand_m, cre_f, cre_m, pot_f, pot_m, opt_f, opt_m = self.extract_features(
                tok_types,
                tok_raw,
                kid_types,
                kid_raw,
                kid_owner,
                T,
                BT,
                B,
                dtype,
                var_raw=var_raw,
                var_owner=var_owner,
                tok_owner=tok_owner,
            )

        h_hand = F.gelu(self.hand_in(self.hand_ln(hand_f)), approximate="tanh")
        d_hand = self.hand_out(h_hand).to(P_tok.dtype) * hand_m.to(P_tok.dtype).unsqueeze(-1)

        h_cre = F.gelu(self.cre_in(self.cre_ln(cre_f)), approximate="tanh")
        d_cre = self.cre_out(h_cre).to(P_tok.dtype) * cre_m.to(P_tok.dtype).unsqueeze(-1)

        h_pot = F.gelu(self.pot_in(self.pot_ln(pot_f)), approximate="tanh")
        d_pot = self.pot_out(h_pot).to(P_tok.dtype) * pot_m.to(P_tok.dtype).unsqueeze(-1)

        h_opt = F.gelu(self.opt_in(self.opt_ln(opt_f)), approximate="tanh")
        d_opt = self.opt_out(h_opt).to(P_tok.dtype) * opt_m.to(P_tok.dtype).unsqueeze(-1)

        return P_tok + d_hand + d_cre + d_pot + d_opt
