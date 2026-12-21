"""Zero-initialized pure-Python Ironclad Control v1 module (``model.ironclad_control_v1``).

Follows the battle-tested 2-layer zero-init MLP pattern of :mod:`spire.orb_control_v1`:
``LayerNorm(F, elementwise_affine=False) -> Linear(F, 64) -> GELU(tanh) -> zero-init Linear(64, d_model, bias=False)``
with **three** mutually-exclusive token-level heads added directly onto ``P_tok``:

1. **``Zone.HAND`` ``Ent.CARD`` (acting seat, in combat — 29 dims -> 64 -> ``d_model``)**:
   - **Exhaust Engine Causal Math** (fixing 0-hit gaps in ``Calc6r4``):
     - Exact ``exhaust_count_if_played`` (``SECOND_WIND`` other non-Attacks, ``FIEND_FIRE``/``STOKE`` other hand
       cards, ``BURNING_PACT``/``TRUE_GRIT``/``BRAND``/``CINDER`` 1 other, ``THRASH`` 1 other Attack, ``PURITY``
       up to 3/5, ``HAVOC`` top draw, plus ``CardKeyword.Exhaust`` bit 0 and ``CORRUPTION_POWER`` on Skills).
     - Exact ``FeelNoPainPower`` Block gain (``exhaust_count * fnp_amt``) and ``DarkEmbracePower`` Draw gain
       (``exhaust_count * de_amt * (1 - has_no_draw)``).
     - Exact ``WasCardExhaustedThisTurn`` unlock / whiff signaling via ``HandFlag.GLOW_GOLD`` on
       ``FORGOTTEN_RITUAL`` (+3/+4E) and ``EVIL_EYE`` (2x Block), plus ``PACTS_END`` (``exhaust_pile >= 3``).
     - Exact ``HOWL_FROM_BEYOND`` (auto-plays 18/24 AoE from Exhaust) & ``DRUM_OF_BATTLE`` (+2/3E when Exhausted)
       exhaust-enabler synergy + ``exhaust_pile_size`` scaling (``ASHEN_STRIKE`` / ``MIDNIGHT`` / ``PACTS_END``).
   - **Self-Damage & HP-Safety Causal Math** (fixing ``Offering``/``Bloodletting``/``Brand`` missing from
     ``ObsEncoder.Calc.cs:1961``):
     - Exact ``self_hp_loss`` (``OFFERING``, ``BLOODLETTING``, ``BLOOD_WALL``, ``HEMOKINESIS``, ``BRAND``,
       ``BREAKTHROUGH``, ``DEMONIC_SHIELD``, ``THE_HANGED_MAN``), ``self_hp_loss_lethal_flag`` (``>= hp``),
       ``self_hp_loss_frac_of_hp``, ``RUPTURE_POWER`` Strength gain, ``INFERNO_POWER`` AoE + ``SPITE``/``TEAR_ASUNDER``
       + ``CRIMSON_MANTLE_POWER`` synergy, and exact net Energy & Draw gain.
   - **Block, ``BodySlam``, ``Barricade``/``Entrench``/``Unmovable``, ``Feed`` Fatal & Sustain**:
     - ``BODY_SLAM`` / ``ENTRENCH`` / ``BARRICADE`` exact current Block & after-hand-Block deltas, explicit
       ``play_block_before_body_slam_or_entrench`` ordering, ``UNMOVABLE_POWER`` largest-first Block rank &
       ``RAGE`` before Attacks, ``FEED`` exact non-``MINION_POWER`` Fatal kill flag (including Vulnerable +
       ``CRUELTY_POWER`` multiplier) & EHP gap, ``NOT_YET`` heal utility, and incoming HP-loss Block coverage.
   - **Act 3 Bosses (``Aeonglass`` / ``TestSubject`` / ``Queen``)**:
     - ``WITHERING_PRESENCE_POWER == 1`` exact ``3*(1+(round-1)//3)`` Wither cost, ``ENRAGE_POWER * is_skill``
       guard (``TestSubject``), ``Wither``/``Burn``/``Decay``/``Infection``/``BadLuck``/``Beckon`` EOT damage
       purged by exhaust enablers, and ``QUEEN`` + ``TORCH_HEAD_AMALGAM`` active flag.

2. **Combat ``Zone.CHOICE`` ``Ent.CARD`` (``CARD_SELECT`` in combat — 14 dims -> 64 -> ``d_model``)**:
   - Prompt-aware per-choice scoring for ``TO_EXHAUST`` / ``ASHWATER`` / ``PURITY``, ``TO_DISCARD`` /
     ``GAMBLERS_BREW`` / ``GAMBLING_CHIP``, and positive-pick prompts (``TO_UPGRADE`` ``Armaments``, ``HEADBUTT``,
     ``DUAL_WIELD``, ``LIQUID_MEMORIES``, ``TOUCH_OF_INSANITY``): ``is_wither``, ``is_status_or_curse``,
     live EOT hand damage, ``is_basic_strike_defend``, ``HOWL_FROM_BEYOND``/``DRUM_OF_BATTLE`` mega-exhaust
     payoff, ``Power``/``Rare`` protect-or-upgrade, unplayable/unaffordable, ``FeelNoPain`` Block + ``DarkEmbrace``
     Draw + incoming HP-loss coverage.

3. **``Ent.POTION`` (acting seat ``ItemZone.OWNED`` — 14 dims -> 64 -> ``d_model``)**:
   - Attacks Ironclad's #1 ``p@d`` failure mode: ``ASHWATER``/``GLOWWATER_POTION`` exact FNP Block + DE Draw +
     Status/Howl/Drum purge credit (0 in ``Calc5``), ``BLOOD_POTION``/``AMBERGRIS``/``REGEN_POTION`` non-lethal
     Boss-bleed save credit, ``BLOCK_POTION``/``SHIP_IN_A_BOTTLE``/``FORTIFIER`` (2x Block)/``HEART_OF_IRON``
     Block gain, ``GHOST_IN_A_JAR``/``LUCKY_TONIC``/``SHACKLING_POTION``/``BEETLE_JUICE``/``FAIRY_IN_A_BOTTLE``
     survival, ``STRENGTH``/``FLEX``/``FYSH_OIL``/``SOLDIERS_STEW`` early-Boss scaling, and Act 3 Boss
     use-it-or-lose-it urgency.

All operations use compact static table gathers and padded tensor shapes (ZERO ``.item()``, ZERO CPU syncs,
ZERO Python loops in forward/extraction, ZERO hardcoded raw vocab IDs) so forward/backward execute identically
under eager CPU/CUDA, ``torch.compile(fullgraph=True)``, ``CompiledSpireNet``, and CUDA graphs.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    ItemZone,
    Kind,
    PotCalcCol,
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
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

IRONCLAD_CONTROL_V1_INIT_SEED = 0x49524F4E  # "IRON"
IC_HAND_NUMS = 29
IC_CHOICE_NUMS = 14
IC_POT_NUMS = 14
IRONCLAD_CONTROL_V1_HIDDEN = 64
_IC_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on non-matching rows)

# CardKeyword enum (v0.114.0): Exhaust=1 -> bit 0, Unplayable=4 -> bit 3
_KW_EXHAUST_BIT = 1 << 0
_KW_UNPLAYABLE_BIT = 1 << 3

# Compact card bitmask constants (stored in _c_bits int32 buffer, built strictly from vocab/catalog)
_CB_ATK = 1 << 0
_CB_SKILL = 1 << 1
_CB_SC = 1 << 2
_CB_BASIC_SD = 1 << 3
_CB_RARE_PW = 1 << 4
_CB_SELF_HP = 1 << 5
_CB_EOT_DMG = 1 << 6
_CB_SECOND_WIND = 1 << 7
_CB_MASS_EXH = 1 << 8
_CB_ONE_EXH = 1 << 9
_CB_THRASH = 1 << 10
_CB_PURITY = 1 << 11
_CB_HAVOC = 1 << 12
_CB_FORGOTTEN_RITUAL = 1 << 13
_CB_EVIL_EYE = 1 << 14
_CB_PACTS_END = 1 << 15
_CB_HOWL = 1 << 16
_CB_DRUM = 1 << 17
_CB_RUP_INF = 1 << 18
_CB_SPITE = 1 << 19
_CB_TEAR = 1 << 20
_CB_BODY_SLAM = 1 << 21
_CB_ENTRENCH = 1 << 22
_CB_BARRICADE = 1 << 23
_CB_RAGE = 1 << 24
_CB_FEED = 1 << 25
_CB_NOT_YET = 1 << 26
_CB_WITHER = 1 << 27

# Prompt bitmask constants (stored in _p_bits int32 buffer)
_PB_EXHAUST = 1 << 0
_PB_DISCARD = 1 << 1
_PB_POSITIVE = 1 << 2

# Exact v0.114.0 playable self-HP-loss cards (excludes Status/Curse BadLuck/Beckon & enemy-loss Haunt)
_SELF_HPLOSS_CARDS: Mapping[str, float] = {
    "OFFERING": 6.0,
    "BLOODLETTING": 3.0,
    "BLOOD_WALL": 2.0,
    "HEMOKINESIS": 2.0,
    "BRAND": 1.0,
    "BREAKTHROUGH": 1.0,
    "DEMONIC_SHIELD": 1.0,
    "THE_HANGED_MAN": 6.0,
}

# Cards that damage the player at end of turn while held in hand (fallback when live var absent)
_EOT_HAND_DMG_CARDS: Mapping[str, float] = {
    "WITHER": 3.0,
    "BURN": 2.0,
    "DECAY": 2.0,
    "INFECTION": 3.0,
    "TOXIC": 5.0,
    "BECKON": 6.0,
    "BAD_LUCK": 13.0,
}

_CARD_NAME_BITS: tuple[tuple[str, int], ...] = (
    ("SECOND_WIND", _CB_SECOND_WIND),
    ("FIEND_FIRE", _CB_MASS_EXH),
    ("STOKE", _CB_MASS_EXH),
    ("BURNING_PACT", _CB_ONE_EXH),
    ("TRUE_GRIT", _CB_ONE_EXH),
    ("BRAND", _CB_ONE_EXH),
    ("CINDER", _CB_ONE_EXH),
    ("THRASH", _CB_THRASH),
    ("PURITY", _CB_PURITY),
    ("HAVOC", _CB_HAVOC),
    ("FORGOTTEN_RITUAL", _CB_FORGOTTEN_RITUAL),
    ("EVIL_EYE", _CB_EVIL_EYE),
    ("PACTS_END", _CB_PACTS_END),
    ("HOWL_FROM_BEYOND", _CB_HOWL),
    ("DRUM_OF_BATTLE", _CB_DRUM),
    ("RUPTURE", _CB_RUP_INF),
    ("INFERNO", _CB_RUP_INF),
    ("SPITE", _CB_SPITE),
    ("TEAR_ASUNDER", _CB_TEAR),
    ("BODY_SLAM", _CB_BODY_SLAM),
    ("ENTRENCH", _CB_ENTRENCH),
    ("BARRICADE", _CB_BARRICADE),
    ("RAGE", _CB_RAGE),
    ("FEED", _CB_FEED),
    ("NOT_YET", _CB_NOT_YET),
    ("WITHER", _CB_WITHER),
)

_PLAYER_POWER_SPECS: tuple[tuple[str, int, bool], ...] = (
    ("FEEL_NO_PAIN_POWER", 0, False),
    ("DARK_EMBRACE_POWER", 1, False),
    ("CORRUPTION_POWER", 2, True),
    ("RUPTURE_POWER", 3, False),
    ("INFERNO_POWER", 4, False),
    ("CRIMSON_MANTLE_POWER", 5, False),
    ("BARRICADE_POWER", 6, True),
    ("UNMOVABLE_POWER", 7, False),
    ("JUGGERNAUT_POWER", 8, False),
    ("RAGE_POWER", 9, False),
    ("CRUELTY_POWER", 10, False),
    ("NO_DRAW_POWER", 11, True),
)


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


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
    """Build compact ``(c_bits[N], c_vals[N, 6])`` lookup tables from catalog/vocab only."""
    bits = np.zeros(n_card_rows, dtype=np.int32)
    # cols: 0:base_hploss, 1:base_eot_dmg, 2:base_blk, 3:base_dmg, 4:base_energy, 5:base_draw
    vals = np.zeros((n_card_rows, 6), dtype=np.float32)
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
        tags = set(d0.get("tags") or ())
        vars0 = d0.get("vars") or {}
        cname = c_entries[idx] if idx < len(c_entries) else ""

        if ctype == "Attack":
            bits[idx] |= _CB_ATK
        elif ctype == "Skill":
            bits[idx] |= _CB_SKILL
        elif ctype == "Power":
            bits[idx] |= _CB_RARE_PW
        elif ctype in ("Status", "Curse"):
            bits[idx] |= _CB_SC

        if rarity == "Rare":
            bits[idx] |= _CB_RARE_PW
        if rarity == "Basic" and ("Strike" in tags or "Defend" in tags):
            bits[idx] |= _CB_BASIC_SD

        if isinstance(vars0, Mapping):
            blk_v = vars0.get("Block") or vars0.get("CalculatedBlock")
            if isinstance(blk_v, Mapping):
                bv = float(blk_v.get("base", 0.0) or 0.0)
                if bv > 0.0:
                    vals[idx, 2] = bv
            dmg_v = vars0.get("Damage") or vars0.get("CalculatedDamage")
            if isinstance(dmg_v, Mapping):
                dv = float(dmg_v.get("base", 0.0) or 0.0)
                if dv > 0.0:
                    vals[idx, 3] = dv
            en_v = vars0.get("Energy")
            if isinstance(en_v, Mapping) and cname in ("OFFERING", "BLOODLETTING", "FORGOTTEN_RITUAL"):
                vals[idx, 4] = float(en_v.get("base", 0.0) or 0.0)
            cd_v = vars0.get("Cards")
            if isinstance(cd_v, Mapping) and ctype in ("Attack", "Skill"):
                txt = str(d0.get("text") or "").lower()
                if "draw" in txt and "fewer" not in txt:
                    vals[idx, 5] = float(cd_v.get("base", 0.0) or 0.0)

    for nm, bflag in _CARD_NAME_BITS:
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows:
            bits[cid] |= bflag
    for nm, val in _SELF_HPLOSS_CARDS.items():
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows:
            bits[cid] |= _CB_SELF_HP
            vals[cid, 0] = float(val)
    for nm, val in _EOT_HAND_DMG_CARDS.items():
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows:
            bits[cid] |= _CB_EOT_DMG
            vals[cid, 1] = float(val)
    for nm in ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD"):
        cid = c_idx.get(nm, 0)
        if 0 < cid < n_card_rows:
            bits[cid] |= _CB_BASIC_SD
    hfb = c_idx.get("HOWL_FROM_BEYOND", 0)
    if 0 < hfb < n_card_rows:
        bits[hfb] &= ~_CB_RARE_PW
    return bits, vals


def _build_prompt_bits(vocab: Vocab | None, n_prompt_rows: int) -> np.ndarray:
    bits = np.zeros(n_prompt_rows, dtype=np.int32)
    if vocab is None or "prompt_key" not in vocab.categories:
        return bits
    p_idx = vocab["prompt_key"].index
    for nm in (
        "card_selection/TO_EXHAUST",
        "potions/ASHWATER.selectionScreenPrompt",
        "cards/PURITY.selectionScreenPrompt",
    ):
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_prompt_rows:
            bits[pid] |= _PB_EXHAUST
    for nm in (
        "card_selection/TO_DISCARD",
        "potions/GAMBLERS_BREW.selectionScreenPrompt",
        "relics/GAMBLING_CHIP.selectionScreenPrompt",
    ):
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_prompt_rows:
            bits[pid] |= _PB_DISCARD
    for nm in (
        "card_selection/TO_UPGRADE",
        "cards/HEADBUTT.selectionScreenPrompt",
        "cards/DUAL_WIELD.selectionScreenPrompt",
        "cards/NEOWS_FURY.selectionScreenPrompt",
        "gameplay_ui/CHOOSE_CARD_HEADER",
        "gameplay_ui/CHOOSE_CARD_UPGRADE_HEADER",
        "potions/LIQUID_MEMORIES.selectionScreenPrompt",
        "potions/TOUCH_OF_INSANITY.selectionScreenPrompt",
        "potions/DROPLET_OF_PRECOGNITION.selectionScreenPrompt",
    ):
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_prompt_rows:
            bits[pid] |= _PB_POSITIVE
    return bits


def _build_power_tables(vocab: Vocab | None, n_power_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build compact power lookup vectors: ``(pw_p_vec[N, 12], pw_p_unit[N], pw_e_vec[N, 2])``."""
    p_vec = np.zeros((n_power_rows, 12), dtype=np.float32)
    p_unit = np.zeros(n_power_rows, dtype=np.bool_)
    e_vec = np.zeros((n_power_rows, 2), dtype=np.float32)  # 0:MINION_POWER, 1:VULNERABLE_POWER
    if vocab is None or "power" not in vocab.categories:
        return p_vec, p_unit, e_vec
    pw_idx = vocab["power"].index
    for nm, col, is_unit in _PLAYER_POWER_SPECS:
        pid = pw_idx.get(nm, 0)
        if 0 < pid < n_power_rows:
            p_vec[pid, col] = 1.0
            p_unit[pid] = is_unit
    mid = pw_idx.get("MINION_POWER", 0)
    if 0 < mid < n_power_rows:
        e_vec[mid, 0] = 1.0
    vid = pw_idx.get("VULNERABLE_POWER", 0)
    if 0 < vid < n_power_rows:
        e_vec[vid, 1] = 1.0
    return p_vec, p_unit, e_vec


def _build_var_table(vocab: Vocab | None, n_var_rows: int) -> np.ndarray:
    """Build ``(n_var_rows, 6)`` selector: 0:dmg, 1:blk, 2:hploss, 3:energy, 4:cards, 5:heal."""
    v_vec = np.zeros((n_var_rows, 6), dtype=np.float32)
    if vocab is None or "var_name" not in vocab.categories:
        return v_vec
    v_idx = vocab["var_name"].index
    for nm, col in (
        ("Damage", 0),
        ("CalculatedDamage", 0),
        ("Block", 1),
        ("CalculatedBlock", 1),
        ("HpLoss", 2),
        ("Energy", 3),
        ("Cards", 4),
        ("Heal", 5),
    ):
        vid = v_idx.get(nm, 0)
        if 0 < vid < n_var_rows:
            v_vec[vid, col] = 1.0
    return v_vec


def _build_potion_table(vocab: Vocab | None, n_pot_rows: int) -> np.ndarray:
    """Build ``(n_pot_rows, 8)`` static potion trait table.

    Cols: 0:is_exh_pot, 1:heal_pct, 2:flat_heal, 3:flat_blk, 4:is_fortifier,
          5:is_str_scaling, 6:is_fairy, 7:surv_frac.
    """
    tbl = np.zeros((n_pot_rows, 8), dtype=np.float32)
    if vocab is None or "potion" not in vocab.categories:
        return tbl
    p_idx = vocab["potion"].index

    def _set(nm: str, col: int, val: float) -> None:
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_pot_rows:
            tbl[pid, col] = val

    _set("ASHWATER", 0, 1.0)
    _set("GLOWWATER_POTION", 0, 1.0)
    _set("BLOOD_POTION", 1, 0.20)
    _set("AMBERGRIS", 1, 0.50)
    _set("REGEN_POTION", 2, 15.0)
    _set("BLOCK_POTION", 3, 12.0)
    _set("SHIP_IN_A_BOTTLE", 3, 10.0)
    _set("HEART_OF_IRON", 3, 7.0)
    _set("FORTIFIER", 4, 1.0)
    for nm in (
        "STRENGTH_POTION",
        "FLEX_POTION",
        "FYSH_OIL",
        "SOLDIERS_STEW",
        "GIGANTIFICATION_POTION",
        "DUPLICATOR",
    ):
        _set(nm, 5, 1.0)
    _set("FAIRY_IN_A_BOTTLE", 6, 1.0)
    _set("GHOST_IN_A_JAR", 7, 1.0)
    _set("LUCKY_TONIC", 7, 1.0)
    _set("SHACKLING_POTION", 7, 0.5)
    _set("BEETLE_JUICE", 7, 0.5)
    return tbl


class IroncladControlV1Module(nn.Module):
    """Zero-initialized pure-Python Ironclad tactical control module attached to :class:`~spire.model.SpireNet`."""

    _c_bits: Tensor
    _c_vals: Tensor
    _p_bits: Tensor
    _pw_p_vec: Tensor
    _pw_p_unit: Tensor
    _pw_e_vec: Tensor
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

        # Compact table buffers (ZERO hardcoded raw vocab IDs; small single-gather Triton graphs)
        c_bits, c_vals = _build_card_tables(catalog, self._n_card_rows)
        self.register_buffer("_c_bits", torch.from_numpy(c_bits), persistent=False)
        self.register_buffer("_c_vals", torch.from_numpy(c_vals), persistent=False)
        self.register_buffer("_p_bits", torch.from_numpy(_build_prompt_bits(vocab, self._n_prompt_rows)), persistent=False)
        pw_p_vec, pw_p_unit, pw_e_vec = _build_power_tables(vocab, self._n_power_rows)
        self.register_buffer("_pw_p_vec", torch.from_numpy(pw_p_vec), persistent=False)
        self.register_buffer("_pw_p_unit", torch.from_numpy(pw_p_unit), persistent=False)
        self.register_buffer("_pw_e_vec", torch.from_numpy(pw_e_vec), persistent=False)
        self.register_buffer("_v_vec", torch.from_numpy(_build_var_table(vocab, self._n_var_rows)), persistent=False)
        self.register_buffer("_pot_vals", torch.from_numpy(_build_potion_table(vocab, self._n_pot_rows)), persistent=False)

        # Scalar vocab IDs (only 6 remaining!)
        self._id_pw_withering = _lookup_id(vocab, "power", "WITHERING_PRESENCE_POWER")
        self._id_pw_enrage = _lookup_id(vocab, "power", "ENRAGE_POWER")
        self._id_m_queen = _lookup_id(vocab, "monster", "QUEEN")
        self._id_m_amalgam = _lookup_id(vocab, "monster", "TORCH_HEAD_AMALGAM")
        self._id_room_boss = _lookup_id(vocab, "enum:RoomType", "Boss")
        self._id_room_elite = _lookup_id(vocab, "enum:RoomType", "Elite")

        # Schema slot indices from TokenLayout
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)
        self._g_act = layout.slot(Ent.GLOBAL, G.ACT_INDEX)
        self._g_room = layout.slot(Ent.GLOBAL, G.ROOM_TYPE)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._dec_prompt = layout.slot(Ent.DECISION, G.PROMPT_KEY)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_max_hp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._s_blk = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_exhaust = layout.slot(Ent.SEAT, SeatCol.EXHAUST_COUNT)
        self._s_draw = layout.slot(Ent.SEAT, SeatCol.DRAW_COUNT)
        self._s_cards_turn = layout.slot(Ent.SEAT, SeatCol.CARDS_PLAYED_TURN)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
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

        self._pot_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._pot_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._pot_id = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._pot_flags = layout.slot(Ent.POTION, PotionCol.FLAGS)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)

        self._has_turn = Ent.TURN in layout.specs
        if self._has_turn:
            self._t_hp_now = layout.slot(Ent.TURN, TurnCol.HP_LOSS_NOW)
            self._t_hp_min = layout.slot(Ent.TURN, TurnCol.HP_LOSS_MIN)
            self._t_flags = layout.slot(Ent.TURN, TurnCol.FLAGS)
        else:
            self._t_hp_now = self._t_hp_min = self._t_flags = 0

        self._has_pot_calc = Ent.POT_CALC in layout.specs
        if self._has_pot_calc:
            self._pc_flo = layout.slot(Ent.POT_CALC, "flags_lo")
        else:
            self._pc_flo = 0

        # Branch 1: Zone.HAND Ent.CARD (29 -> LN -> 64 -> GELU -> zero-init d_model)
        self.hand_ln = nn.LayerNorm(IC_HAND_NUMS, elementwise_affine=False)
        self.hand_in = nn.Linear(IC_HAND_NUMS, IRONCLAD_CONTROL_V1_HIDDEN)
        self.hand_out = nn.Linear(IRONCLAD_CONTROL_V1_HIDDEN, d_model, bias=False)

        # Branch 2: Combat Zone.CHOICE Ent.CARD (14 -> LN -> 64 -> GELU -> zero-init d_model)
        self.choice_ln = nn.LayerNorm(IC_CHOICE_NUMS, elementwise_affine=False)
        self.choice_in = nn.Linear(IC_CHOICE_NUMS, IRONCLAD_CONTROL_V1_HIDDEN)
        self.choice_out = nn.Linear(IRONCLAD_CONTROL_V1_HIDDEN, d_model, bias=False)

        # Branch 3: Acting-seat owned Ent.POTION (14 -> LN -> 64 -> GELU -> zero-init d_model)
        self.pot_ln = nn.LayerNorm(IC_POT_NUMS, elementwise_affine=False)
        self.pot_in = nn.Linear(IC_POT_NUMS, IRONCLAD_CONTROL_V1_HIDDEN)
        self.pot_out = nn.Linear(IRONCLAD_CONTROL_V1_HIDDEN, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact output projection parameter names (relative to this module) initialized to zero."""
        return ("hand_out.weight", "choice_out.weight", "pot_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; final projections start at exact zero."""
        g = torch.Generator().manual_seed(IRONCLAD_CONTROL_V1_INIT_SEED)
        for lin_in, lin_out in (
            (self.hand_in, self.hand_out),
            (self.choice_in, self.choice_out),
            (self.pot_in, self.pot_out),
        ):
            lin_in.weight.copy_(torch.empty(lin_in.weight.shape).normal_(0.0, init_std, generator=g))
            lin_in.bias.zero_()
            lin_out.weight.zero_()

    def extract_context(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        kid_types: Tensor | None,
        kid_raw: Tensor | None,
        kid_owner: Tensor | None,
        T: int,
        BT: int,
        B: int,
        *,
        var_raw: Tensor | None = None,
        var_owner: Tensor | None = None,
        tok_owner: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Stage 1 (no-grad): compact scatter of vars, powers, turn, and pot_calc onto batch/tokens.

        Split from :meth:`extract_from_context` so Inductor / Triton compiles two small kernels instead
        of a single oversized fusion graph.
        """
        dev = tok_types.device
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)
            sink_b = _IC_SINK if dev.type == "cuda" else 1
            sink_bt = _IC_SINK if dev.type == "cuda" else 1

            is_dec = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)

            # 1. Scatter Ent.VAR onto owning tokens (BT, 6)
            if var_raw is not None and var_owner is not None and var_raw.shape[0] > 0:
                Nv = var_raw.shape[0]
                v_ok = (var_owner >= 0) & (var_owner < BT)
                v_own = torch.where(v_ok, var_owner, 0)
                vid = var_raw[:, self._v_vid].long().clamp(0, self._n_var_rows - 1)
                vsh = var_raw[:, self._v_shown].float().clamp_min(0.0)
                v_vals = self._v_vec[vid] * (vsh * v_ok.float()).unsqueeze(1)
                v_sink = BT + (torch.arange(Nv, device=dev) & (sink_bt - 1))
                tok_vars = torch.zeros((BT + sink_bt, 6), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(v_ok, v_own, v_sink), v_vals
                )[:BT]
            else:
                tok_vars = torch.zeros((BT, 6), device=dev, dtype=torch.float32)

            # 2. Player/Enemy creature masks
            is_act_player_flat = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.PLAYER))
                & (tr[:, :, self._cr_seat].long() == act_seat_b1)
            ).reshape(BT)
            foe_hp_bt = tr[:, :, self._cr_hp].float()
            is_valid_foe_flat = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.ENEMY))
                & (tr[:, :, self._cr_alive] == 1)
                & (tr[:, :, self._cr_hit] == 1)
                & (foe_hp_bt > 0.0)
            ).reshape(BT)

            # 3. Scatter Ent.POWER (+ Ent.TURN / Ent.POT_CALC under pool_children=True)
            # b_ctx: (B, 15) = [0..11: player powers, 12:hp_loss_now, 13:hp_loss_min, 14:lethal_unav]
            # bt_ctx: (BT, 3) = [0:foe_minion, 1:foe_vuln, 2:pot_saves_lethal]
            use_kids = kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0
            if use_kids:
                assert kid_types is not None and kid_raw is not None and kid_owner is not None
                ent_t, ent_r, ent_o = kid_types, kid_raw, kid_owner
            elif tok_owner is not None:
                ent_t, ent_r, ent_o = tok_types, tok_raw, tok_owner
            else:
                ent_t = ent_r = ent_o = None

            if ent_t is not None and ent_r is not None and ent_o is not None and ent_t.shape[0] > 0:
                Ne = ent_t.shape[0]
                ow_ok = (ent_o >= 0) & (ent_o < BT)
                ow_safe = torch.where(ow_ok, ent_o, 0)
                b_e = (ow_safe // T).clamp(0, B - 1)
                s_b = B + (torch.arange(Ne, device=dev) & (sink_b - 1))
                s_bt = BT + (torch.arange(Ne, device=dev) & (sink_bt - 1))

                is_pw = (ent_t == int(Ent.POWER)) & ow_ok
                pid = ent_r[:, self._pw_pid].long().clamp(0, self._n_power_rows - 1)
                amt = ent_r[:, self._pw_amt].float()
                amt_pos = amt.clamp_min(0.0)
                on_p = is_pw & is_act_player_flat[ow_safe] & (pid > 0)
                on_e = is_pw & is_valid_foe_flat[ow_safe] & (pid > 0)

                pw_val = torch.where(self._pw_p_unit[pid], 1.0, amt_pos)
                p_vals_12 = self._pw_p_vec[pid] * (pw_val * on_p.float()).unsqueeze(1)

                if use_kids and self._has_turn:
                    is_turn = (ent_t == int(Ent.TURN)) & ow_ok & is_act_player_flat[ow_safe]
                    t_fl = ent_r[:, self._t_flags].int()
                    t_vals_3 = torch.stack(
                        [
                            ent_r[:, self._t_hp_now].float().clamp_min(0.0),
                            ent_r[:, self._t_hp_min].float().clamp_min(0.0),
                            ((t_fl & int(TurnFlag.LETHAL_UNAVOIDABLE)) != 0).float(),
                        ],
                        dim=1,
                    ) * is_turn.float().unsqueeze(1)
                    b_mask = on_p | is_turn
                else:
                    t_vals_3 = p_vals_12.new_zeros((Ne, 3))
                    b_mask = on_p

                b_ctx = torch.zeros((B + sink_b, 15), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(b_mask, b_e, s_b), torch.cat([p_vals_12, t_vals_3], dim=1)
                )[:B]

                e_vals_2 = self._pw_e_vec[pid] * on_e.float().unsqueeze(1)
                if use_kids and self._has_pot_calc:
                    is_pc = (ent_t == int(Ent.POT_CALC)) & ow_ok
                    pc_sl = (((ent_r[:, self._pc_flo].int() & int(PotCalcFlag.SAVES_LETHAL)) != 0) & is_pc).float().unsqueeze(1)
                    bt_mask = on_e | is_pc
                else:
                    pc_sl = e_vals_2.new_zeros((Ne, 1))
                    bt_mask = on_e

                bt_ctx = torch.zeros((BT + sink_bt, 3), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(bt_mask, ow_safe, s_bt), torch.cat([e_vals_2, pc_sl], dim=1)
                )[:BT]

                is_wp = on_e & (self._id_pw_withering > 0) & (pid == self._id_pw_withering) & (amt > 0.0)
                wp_min_b = torch.full((B + sink_b,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                    0, torch.where(is_wp, b_e, s_b), torch.where(is_wp, amt, 999.0), reduce="amin", include_self=True
                )[:B]
                is_enr = on_e & (self._id_pw_enrage > 0) & (pid == self._id_pw_enrage) & (amt_pos > 0.0)
                enrage_max_b = torch.zeros((B + sink_b,), device=dev, dtype=torch.float32).scatter_reduce(
                    0, torch.where(is_enr, b_e, s_b), torch.where(is_enr, amt_pos, 0.0), reduce="amax", include_self=True
                )[:B]
            else:
                b_ctx = torch.zeros((B, 15), device=dev, dtype=torch.float32)
                bt_ctx = torch.zeros((BT, 3), device=dev, dtype=torch.float32)
                wp_min_b = torch.full((B,), 999.0, device=dev, dtype=torch.float32)
                enrage_max_b = torch.zeros((B,), device=dev, dtype=torch.float32)

        return tok_vars, b_ctx, bt_ctx, wp_min_b, enrage_max_b

    def extract_from_context(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        tok_vars: Tensor,
        b_ctx: Tensor,
        bt_ctx: Tensor,
        wp_min_b: Tensor,
        enrage_max_b: Tensor,
        T: int,
        BT: int,
        B: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Stage 2 (no-grad): assemble Zone.HAND (29), Zone.CHOICE (14), and Ent.POTION (14) features."""
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)
            tv = tok_vars.view(B, T, 6)
            bt3 = bt_ctx.view(B, T, 3)

            # --- Global / Decision / Seat scalars (B,) ---
            is_glob = tt == int(Ent.GLOBAL)
            is_dec = tt == int(Ent.DECISION)
            kind_b = torch.where(is_glob, tr[:, :, self._g_kind].long(), 0).sum(dim=1)
            in_combat_b = torch.where(is_glob, (tr[:, :, self._g_in_combat] > 0).long(), 0).sum(dim=1) > 0
            round_b = torch.where(is_glob, tr[:, :, self._g_round].float().clamp_min(1.0), 0.0).sum(dim=1).clamp_min(1.0)
            act_idx_b = torch.where(is_glob, tr[:, :, self._g_act].float().clamp_min(0.0), 0.0).sum(dim=1)
            room_type_b = torch.where(is_glob, tr[:, :, self._g_room].long(), 0).sum(dim=1)
            is_boss_b = (self._id_room_boss > 0) & (room_type_b == self._id_room_boss)
            is_elite_b = (self._id_room_elite > 0) & (room_type_b == self._id_room_elite)
            is_card_sel_b = kind_b == int(Kind.CARD_SELECT)

            act_seat_b = torch.where(is_dec, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)
            prompt_id_b = torch.where(is_dec, tr[:, :, self._dec_prompt].long(), 0).sum(dim=1).clamp(
                0, self._n_prompt_rows - 1
            )
            p_bits_b = self._p_bits[prompt_id_b]

            is_act_seat = (tt == int(Ent.SEAT)) & (tr[:, :, self._s_seat].long() == act_seat_b1)
            player_hp_b = torch.where(is_act_seat, tr[:, :, self._s_hp].float().clamp_min(0.0), 0.0).sum(dim=1)
            player_max_hp_b = torch.where(is_act_seat, tr[:, :, self._s_max_hp].float().clamp_min(1.0), 0.0).sum(dim=1).clamp_min(1.0)
            player_blk_b = torch.where(is_act_seat, tr[:, :, self._s_blk].float().clamp_min(0.0), 0.0).sum(dim=1)
            seat_energy_b = torch.where(is_act_seat, tr[:, :, self._s_energy].float().clamp_min(0.0), 0.0).sum(dim=1)
            exhaust_cnt_b = torch.where(is_act_seat, tr[:, :, self._s_exhaust].float().clamp_min(0.0), 0.0).sum(dim=1)
            draw_cnt_b = torch.where(is_act_seat, tr[:, :, self._s_draw].float().clamp_min(0.0), 0.0).sum(dim=1)
            cards_turn_b = torch.where(is_act_seat, tr[:, :, self._s_cards_turn].float().clamp_min(0.0), 0.0).sum(dim=1)

            fnp_amt_b = b_ctx[:, 0]
            de_amt_b = b_ctx[:, 1]
            has_corr_b = b_ctx[:, 2] > 0.5
            rupture_amt_b = b_ctx[:, 3]
            inferno_amt_b = b_ctx[:, 4]
            crimson_amt_b = b_ctx[:, 5]
            has_barricade_b = b_ctx[:, 6] > 0.5
            unmovable_amt_b = b_ctx[:, 7]
            juggernaut_amt_b = b_ctx[:, 8]
            rage_amt_b = b_ctx[:, 9]
            cruelty_amt_b = b_ctx[:, 10]
            has_no_draw_b = b_ctx[:, 11] > 0.5
            hp_loss_now_b = b_ctx[:, 12]
            hp_loss_min_b = b_ctx[:, 13]
            lethal_unav_b = b_ctx[:, 14]

            wp_is_one_b = ((wp_min_b < 900.0) & (wp_min_b <= 1.5)).float()
            next_wither_dmg_b = 3.0 * (1.0 + torch.floor((round_b - 1.0).clamp_min(0.0) / 3.0))

            # --- Enemy summaries (Feed Fatal non-Minion EHP & Queen+Amalgam) ---
            foe_hp_bt = tr[:, :, self._cr_hp].float()
            foe_blk_bt = tr[:, :, self._cr_blk].float().clamp_min(0.0)
            is_valid_foe_bt = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.ENEMY))
                & (tr[:, :, self._cr_alive] == 1)
                & (tr[:, :, self._cr_hit] == 1)
                & (foe_hp_bt > 0.0)
            )
            foe_model_bt = tr[:, :, self._cr_model].long() - self._cr_enemy_off
            queen_amalgam_b = (
                (is_valid_foe_bt & (self._id_m_queen > 0) & (foe_model_bt == self._id_m_queen)).any(dim=1)
                & (is_valid_foe_bt & (self._id_m_amalgam > 0) & (foe_model_bt == self._id_m_amalgam)).any(dim=1)
            ).float()
            is_nm_foe_bt = is_valid_foe_bt & (bt3[:, :, 0] < 0.5)
            vuln_mult_bt = torch.where(bt3[:, :, 1] > 0.5, 1.5 + cruelty_amt_b.unsqueeze(1) * 0.01, 1.0)
            min_nm_eff_ehp_b = torch.where(is_nm_foe_bt, (foe_hp_bt + foe_blk_bt) / vuln_mult_bt, 1e9).amin(dim=1)
            has_nm_foe_b = min_nm_eff_ehp_b < 1e8

            # --- Card single-gather traits ---
            in_combat_bt = in_combat_b.unsqueeze(1).expand(B, T)
            is_act_card_bt = (tt == int(Ent.CARD)) & (tr[:, :, self._c_seat].long() == act_seat_b1)
            is_hand_bt = is_act_card_bt & (tr[:, :, self._c_zone] == int(Zone.HAND)) & in_combat_bt
            is_hand_f = is_hand_bt.float()

            c_id_bt = tr[:, :, self._c_id].long().clamp(0, self._n_card_rows - 1)
            cb = self._c_bits[c_id_bt]
            cv = self._c_vals[c_id_bt]  # (B, T, 6)
            c_upg_bt = tr[:, :, self._c_upg].float().clamp_min(0.0)
            c_ecost_bt = tr[:, :, self._c_ecost].float()
            c_kw_bt = tr[:, :, self._c_kw].int()
            c_hf_bt = tr[:, :, self._c_hflags].int()

            c_can_play = is_hand_bt & ((c_hf_bt & int(HandFlag.CAN_PLAY)) != 0)
            c_glow_gold = (c_hf_bt & int(HandFlag.GLOW_GOLD)) != 0
            c_is_atk = (cb & _CB_ATK) != 0
            c_is_skill = (cb & _CB_SKILL) != 0
            c_is_sc = (cb & _CB_SC) != 0
            c_is_self_hp = (cb & _CB_SELF_HP) != 0
            c_is_eot_dmg = (cb & _CB_EOT_DMG) != 0
            is_sw = (cb & _CB_SECOND_WIND) != 0
            is_mass = (cb & _CB_MASS_EXH) != 0
            is_one = (cb & _CB_ONE_EXH) != 0
            is_th = (cb & _CB_THRASH) != 0
            is_pu = (cb & _CB_PURITY) != 0
            is_hv = (cb & _CB_HAVOC) != 0
            is_fr = (cb & _CB_FORGOTTEN_RITUAL) != 0
            is_ee = (cb & _CB_EVIL_EYE) != 0
            is_pe = (cb & _CB_PACTS_END) != 0
            is_howl = (cb & _CB_HOWL) != 0
            is_drum = (cb & _CB_DRUM) != 0
            is_rup_inf = (cb & _CB_RUP_INF) != 0
            is_spite = (cb & _CB_SPITE) != 0
            is_tear = (cb & _CB_TEAR) != 0
            is_bs = (cb & _CB_BODY_SLAM) != 0
            is_entr = (cb & _CB_ENTRENCH) != 0
            is_barr = (cb & _CB_BARRICADE) != 0
            is_rage_c = (cb & _CB_RAGE) != 0
            is_feed = (cb & _CB_FEED) != 0
            is_not_yet = (cb & _CB_NOT_YET) != 0

            v_dmg, v_blk, v_hp, v_en, v_cd, v_hl = (
                tv[:, :, 0], tv[:, :, 1], tv[:, :, 2], tv[:, :, 3], tv[:, :, 4], tv[:, :, 5]
            )
            eff_dmg = torch.where(v_dmg > 0.0, v_dmg, cv[:, :, 3])
            eff_blk_base = torch.where(v_blk > 0.0, v_blk, cv[:, :, 2])
            eff_hploss = torch.where(c_is_self_hp, torch.where(v_hp > 0.0, v_hp, cv[:, :, 0]), 0.0)
            eff_eot_dmg = torch.where(
                c_is_eot_dmg,
                torch.where(v_dmg > 0.0, v_dmg, torch.where(v_hp > 0.0, v_hp, cv[:, :, 1])),
                0.0,
            )

            # Hand counts & other-card counts
            hand_cnt_b = is_hand_f.sum(dim=1)
            hand_other_bt = (hand_cnt_b.unsqueeze(1) - 1.0).clamp_min(0.0) * is_hand_f
            is_non_atk_h = is_hand_bt & (~c_is_atk)
            hand_non_atk_other_bt = (is_non_atk_h.float().sum(dim=1, keepdim=True) - is_non_atk_h.float()).clamp_min(0.0) * is_hand_f
            is_atk_h = is_hand_bt & c_is_atk
            hand_atk_other_bt = (is_atk_h.float().sum(dim=1, keepdim=True) - is_atk_h.float()).clamp_min(0.0) * is_hand_f
            is_sc_h = is_hand_bt & c_is_sc
            hand_sc_b = is_sc_h.float().sum(dim=1)
            hand_sc_other_bt = (hand_sc_b.unsqueeze(1) - is_sc_h.float()).clamp_min(0.0) * is_hand_f

            hand_eot_bt = eff_eot_dmg * is_hand_f
            hand_eot_b = hand_eot_bt.sum(dim=1)
            hand_eot_non_atk_b = (hand_eot_bt * (~c_is_atk).float()).sum(dim=1)
            hand_eot_max_b = hand_eot_bt.amax(dim=1)

            is_hd_h = is_hand_bt & (is_howl | is_drum)
            hand_hd_b = is_hd_h.float().sum(dim=1)
            hand_hd_other_bt = (hand_hd_b.unsqueeze(1) - is_hd_h.float()).clamp_min(0.0) * is_hand_f
            is_drum_h = is_hand_bt & is_drum
            hand_drum_other_bt = (is_drum_h.float().sum(dim=1, keepdim=True) - is_drum_h.float()).clamp_min(0.0) * is_hand_f

            # --- Branch 1: Zone.HAND (29 dims) ---
            self_exh_bt = ((((c_kw_bt & _KW_EXHAUST_BIT) != 0) | (c_is_skill & has_corr_b.unsqueeze(1))) & is_hand_bt).float()
            purity_cap = torch.where(v_cd > 0.0, v_cd, 3.0 + 2.0 * (c_upg_bt > 0.5).float())
            extra_exh_bt = (
                torch.where(is_sw, hand_non_atk_other_bt, 0.0)
                + torch.where(is_mass, hand_other_bt, 0.0)
                + torch.where(is_pu, torch.minimum(purity_cap, hand_other_bt), 0.0)
                + torch.where(is_one, hand_other_bt.clamp_max(1.0), 0.0)
                + torch.where(is_th, hand_atk_other_bt.clamp_max(1.0), 0.0)
                + torch.where(is_hv, (draw_cnt_b.unsqueeze(1) > 0.5).float(), 0.0)
            ) * is_hand_f
            exh_cnt = (self_exh_bt + extra_exh_bt) * is_hand_f

            fnp_bt = fnp_amt_b.unsqueeze(1).expand(B, T)
            de_bt = de_amt_b.unsqueeze(1).expand(B, T)
            no_draw_f = (~has_no_draw_b).float().unsqueeze(1).expand(B, T)
            fnp_blk_gain = exh_cnt * fnp_bt
            de_draw_gain = exh_cnt * de_bt * no_draw_f

            unlit_fr = is_hand_bt & is_fr & (~c_glow_gold)
            unlit_ee = is_hand_bt & is_ee & (~c_glow_gold)
            unlit_pe = is_hand_bt & is_pe & (exhaust_cnt_b.unsqueeze(1) < 2.5)
            card_whiffs = (unlit_fr.float() + 0.5 * unlit_ee.float() + unlit_pe.float()) * is_hand_f
            triggers_unlock = (
                (exh_cnt > 0.5)
                & (
                    (unlit_fr | unlit_ee).any(dim=1, keepdim=True)
                    | (unlit_pe.any(dim=1, keepdim=True) & ((exhaust_cnt_b.unsqueeze(1) + exh_cnt) >= 2.5))
                )
                & (~(unlit_fr | unlit_ee | unlit_pe))
            ).float()

            eot_saved_bt = (
                torch.where(is_sw, hand_eot_non_atk_b.unsqueeze(1), 0.0)
                + torch.where(is_mass | is_pu, hand_eot_b.unsqueeze(1), 0.0)
                + torch.where(is_one, hand_eot_max_b.unsqueeze(1), 0.0)
            ) * is_hand_f

            is_hand_exhauster = is_sw | is_mass | is_one | is_pu
            enabler_hits_hd = ((is_mass | is_one | is_pu) & (hand_hd_other_bt > 0.5)) | (is_sw & (hand_drum_other_bt > 0.5))
            any_play_exh_b = (c_can_play & is_hand_exhauster).any(dim=1, keepdim=True)
            howl_drum_syn = (enabler_hits_hd.float() - (is_hand_bt & is_howl & any_play_exh_b).float()) * is_hand_f
            exh_enabler_payoff = (
                (exh_cnt > 0.5)
                & ((fnp_bt > 0.5) | (de_bt > 0.5) | (triggers_unlock > 0.5) | (is_hand_exhauster & ((hand_sc_other_bt > 0.5) | enabler_hits_hd)))
            ).float() * is_hand_f

            hp_bt = player_hp_b.unsqueeze(1).expand(B, T)
            self_hp_lethal = ((eff_hploss > 0.5) & (eff_hploss >= hp_bt) & is_hand_bt).float()
            self_hp_frac = (eff_hploss / hp_bt.clamp_min(1.0)).clamp(0.0, 2.0) * is_hand_f
            rup_str_gain = (eff_hploss > 0.5).float() * rupture_amt_b.unsqueeze(1) * is_hand_f
            any_play_self_hp = (c_can_play & (eff_hploss > 0.5)).any(dim=1, keepdim=True)
            unlit_spite_tear = (is_hand_bt & ((is_spite & (~c_glow_gold)) | is_tear)).any(dim=1, keepdim=True).float()
            self_dmg_syn = (
                torch.where(eff_hploss > 0.5, _symlog(inferno_amt_b.unsqueeze(1)) + 0.5 * unlit_spite_tear, 0.0)
                + torch.where(is_rup_inf, ((crimson_amt_b.unsqueeze(1) > 0.5) | any_play_self_hp).float(), 0.0)
                - torch.where(is_spite & (~c_glow_gold) & any_play_self_hp, 1.0, 0.0)
            ) * is_hand_f

            card_en_gain = torch.where(
                is_fr,
                torch.where(c_glow_gold, torch.where(v_en > 0.0, v_en, 3.0 + (c_upg_bt > 0.5).float()), 0.0),
                torch.where(cv[:, :, 4] > 0.0, torch.where(v_en > 0.0, v_en, cv[:, :, 4]), 0.0),
            )
            net_en_norm = ((card_en_gain - c_ecost_bt.clamp_min(0.0)) / 5.0).clamp(-1.0, 1.0) * is_hand_f
            card_draw_own = torch.where(cv[:, :, 5] > 0.0, torch.where(v_cd > 0.0, v_cd, cv[:, :, 5]), 0.0)
            net_draw_tot = (card_draw_own * no_draw_f + de_draw_gain) * is_hand_f

            blk_bt = player_blk_b.unsqueeze(1).expand(B, T)
            card_dir_blk = (
                torch.where(is_sw, eff_blk_base * hand_non_atk_other_bt, 0.0)
                + torch.where(is_ee, eff_blk_base * torch.where(c_glow_gold, 2.0, 1.0), 0.0)
                + torch.where(is_entr, blk_bt, 0.0)
                + torch.where(~(is_sw | is_ee | is_entr), eff_blk_base, 0.0)
            ) * is_hand_f
            tot_card_blk = card_dir_blk + fnp_blk_gain
            play_non_entr_blk = torch.where(c_can_play & (~is_entr), tot_card_blk, 0.0)
            sum_play_blk_b = play_non_entr_blk.sum(dim=1)
            any_play_entr_b = (c_can_play & is_entr).any(dim=1)
            post_hand_blk_b = torch.where(any_play_entr_b, (player_blk_b + sum_play_blk_b) * 2.0, player_blk_b + sum_play_blk_b)
            blk_delta_bs_b = (post_hand_blk_b - player_blk_b).clamp_min(0.0)

            has_bs_h = (is_hand_bt & is_bs).any(dim=1, keepdim=True)
            has_entr_h = (is_hand_bt & is_entr).any(dim=1, keepdim=True)
            any_play_blk_c = (play_non_entr_blk > 0.5).any(dim=1, keepdim=True)

            bs_entr_cur_blk_sym = torch.where(
                is_bs | is_entr, _symlog(blk_bt), torch.where(is_barr, _symlog(post_hand_blk_b.unsqueeze(1)), 0.0)
            ) * is_hand_f
            blk_after_hand_sym = (
                torch.where(is_bs, _symlog(blk_delta_bs_b.unsqueeze(1)), 0.0)
                + torch.where(is_entr, _symlog(sum_play_blk_b.unsqueeze(1)), 0.0)
                + torch.where(
                    (~is_bs) & (~is_entr) & (tot_card_blk > 0.5)
                    & (has_bs_h | has_entr_h | has_barricade_b.unsqueeze(1) | (juggernaut_amt_b.unsqueeze(1) > 0.5)),
                    _symlog(tot_card_blk),
                    0.0,
                )
            ) * is_hand_f
            play_blk_before = (
                torch.where(c_can_play & (~is_entr) & (tot_card_blk > 0.5) & (has_bs_h | has_entr_h), 1.0, 0.0)
                + torch.where(is_entr & has_bs_h & (blk_bt > 0.5), 1.0, 0.0)
                - torch.where(is_bs & (any_play_blk_c | (any_play_entr_b.unsqueeze(1) & (blk_bt > 0.5))), 1.0, 0.0)
            ) * is_hand_f

            max_card_blk_b = torch.where(c_can_play & (~is_entr), card_dir_blk, 0.0).amax(dim=1, keepdim=True).clamp_min(1.0)
            unmov_likely = ((unmovable_amt_b > 0.5) & (cards_turn_b < unmovable_amt_b + 0.5)).unsqueeze(1)
            any_play_atk = (c_can_play & c_is_atk).any(dim=1, keepdim=True)
            unmov_barr_rage = (
                torch.where(unmov_likely & (card_dir_blk > 0.5) & (~is_entr), (card_dir_blk / max_card_blk_b).clamp(0.0, 1.0), 0.0)
                + torch.where(has_barricade_b.unsqueeze(1) & (tot_card_blk > 0.5), 0.5, 0.0)
                + torch.where(is_rage_c & any_play_atk, 1.0, 0.0)
                + torch.where((rage_amt_b.unsqueeze(1) > 0.5) & c_is_atk, 0.5, 0.0)
            ) * is_hand_f

            feed_dmg = torch.where(eff_dmg > 0.0, eff_dmg, 10.0 + 2.0 * (c_upg_bt > 0.5).float())
            feed_fatal = (is_hand_bt & is_feed & has_nm_foe_b.unsqueeze(1) & (feed_dmg >= min_nm_eff_ehp_b.unsqueeze(1) - 1e-3)).float()
            hp_missing_b = (player_max_hp_b - player_hp_b).clamp_min(0.0)
            not_yet_heal = torch.where(v_hl > 0.0, v_hl, 10.0 + 3.0 * (c_upg_bt > 0.5).float())
            feed_gap_sustain = (
                torch.where(is_feed & has_nm_foe_b.unsqueeze(1), ((min_nm_eff_ehp_b.unsqueeze(1) - feed_dmg) / 20.0).clamp(-1.0, 2.0), 0.0)
                + torch.where(is_not_yet, (torch.minimum(not_yet_heal, hp_missing_b.unsqueeze(1)) / 15.0).clamp(0.0, 2.0), 0.0)
            ) * is_hand_f

            hp_loss_now_bt = hp_loss_now_b.unsqueeze(1).expand(B, T)
            blk_cov_def = torch.where(
                (hp_loss_now_bt > 0.5) & (tot_card_blk > 0.5),
                (tot_card_blk / hp_loss_now_bt.clamp_min(1.0)).clamp(0.0, 2.0),
                0.0,
            ) * is_hand_f

            wp1_bt = wp_is_one_b.unsqueeze(1).expand(B, T) * is_hand_f
            hand_feats_bt = (
                torch.stack(
                    [
                        _symlog(exh_cnt),
                        _symlog(fnp_blk_gain),
                        _symlog(de_draw_gain),
                        exh_enabler_payoff,
                        triggers_unlock,
                        card_whiffs,
                        torch.where(is_sw, (hand_non_atk_other_bt / 10.0).clamp(0.0, 2.0), 0.0),
                        torch.where(is_mass | is_pu, (hand_other_bt / 10.0).clamp(0.0, 2.0), 0.0),
                        _symlog(exhaust_cnt_b).unsqueeze(1).expand(B, T) * is_hand_f,
                        howl_drum_syn,
                        _symlog(eff_hploss),
                        self_hp_lethal,
                        self_hp_frac,
                        _symlog(rup_str_gain),
                        self_dmg_syn,
                        net_en_norm,
                        _symlog(net_draw_tot),
                        bs_entr_cur_blk_sym,
                        blk_after_hand_sym,
                        play_blk_before,
                        unmov_barr_rage,
                        feed_fatal,
                        feed_gap_sustain,
                        blk_cov_def,
                        wp1_bt,
                        wp1_bt * (next_wither_dmg_b.unsqueeze(1) / 12.0).clamp(0.0, 2.0),
                        c_is_skill.float() * _symlog(enrage_max_b.unsqueeze(1)) * is_hand_f,
                        (eot_saved_bt / 15.0).clamp(0.0, 2.0) * is_hand_f,
                        queen_amalgam_b.unsqueeze(1) * c_is_atk.float() * is_hand_f,
                    ],
                    dim=-1,
                )
                * is_hand_f.unsqueeze(-1)
            )
            hand_active = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            hand_feats = hand_feats_bt.reshape(BT, IC_HAND_NUMS).to(dtype)

            # --- Branch 2: Combat Zone.CHOICE (14 dims) ---
            is_choice_bt = is_act_card_bt & (tr[:, :, self._c_zone] == int(Zone.CHOICE)) & in_combat_bt & is_card_sel_b.unsqueeze(1)
            is_choice_f = is_choice_bt.float()
            ch_exh_f = ((p_bits_b & _PB_EXHAUST) != 0).float().unsqueeze(1).expand(B, T)
            ch_dis_f = ((p_bits_b & _PB_DISCARD) != 0).float().unsqueeze(1).expand(B, T)
            ch_pos_f = ((p_bits_b & _PB_POSITIVE) != 0).float().unsqueeze(1).expand(B, T)
            choice_feats_bt = (
                torch.stack(
                    [
                        ch_exh_f,
                        ch_dis_f,
                        ch_pos_f,
                        ((cb & _CB_WITHER) != 0).float(),
                        c_is_sc.float(),
                        (eff_eot_dmg / 15.0).clamp(0.0, 2.0),
                        ((cb & _CB_BASIC_SD) != 0).float(),
                        (is_howl | is_drum).float(),
                        ((cb & _CB_RARE_PW) != 0).float(),
                        (((c_kw_bt & _KW_UNPLAYABLE_BIT) != 0) | (c_ecost_bt > seat_energy_b.unsqueeze(1))).float(),
                        _symlog(fnp_bt) * ch_exh_f,
                        _symlog(de_bt * no_draw_f) * ch_exh_f,
                        torch.where(hp_loss_now_bt > 0.5, (fnp_bt / hp_loss_now_bt.clamp_min(1.0)).clamp(0.0, 2.0), 0.0) * ch_exh_f,
                        (c_ecost_bt.clamp(0.0, 4.0) / 4.0),
                    ],
                    dim=-1,
                )
                * is_choice_f.unsqueeze(-1)
            )
            choice_active = (is_choice_bt & (choice_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            choice_feats = choice_feats_bt.reshape(BT, IC_CHOICE_NUMS).to(dtype)

            # --- Branch 3: Acting-seat Owned Ent.POTION (14 dims) ---
            pot_id_bt = tr[:, :, self._pot_id].long().clamp(0, self._n_pot_rows - 1)
            is_pot_bt = (
                (tt == int(Ent.POTION))
                & (tr[:, :, self._pot_zone] == int(ItemZone.OWNED))
                & (tr[:, :, self._pot_seat].long() == act_seat_b1)
                & (pot_id_bt > 0)
            )
            is_pot_f = is_pot_bt.float()
            pot_usable_f = ((tr[:, :, self._pot_flags].int() & int(PotionFlag.USABLE)) != 0).float()
            pv = self._pot_vals[pot_id_bt]  # (B, T, 8)
            in_cmb_f = in_combat_bt.float()

            hp_loss_min_bt = hp_loss_min_b.unsqueeze(1).expand(B, T)
            lethal_high_loss = torch.maximum(
                lethal_unav_b.unsqueeze(1), (hp_loss_min_bt / hp_bt.clamp_min(1.0)).clamp(0.0, 2.0)
            ) * in_cmb_f
            boss_f_bt = is_boss_b.unsqueeze(1).float().expand(B, T)
            boss_el_bt = (is_boss_b | is_elite_b).unsqueeze(1).float().expand(B, T)
            act_norm_bt = (act_idx_b.unsqueeze(1) / 2.0).clamp(0.0, 1.5).expand(B, T)
            hp_frac_bt = (player_hp_b / player_max_hp_b.clamp_min(1.0)).clamp(0.0, 1.0).unsqueeze(1).expand(B, T)

            ash_fnp_blk = pv[:, :, 0] * hand_cnt_b.unsqueeze(1) * fnp_bt * in_cmb_f
            ash_de_junk = pv[:, :, 0] * (
                hand_cnt_b.unsqueeze(1) * de_bt * no_draw_f + hand_sc_b.unsqueeze(1) + 2.0 * hand_hd_b.unsqueeze(1)
            ) * in_cmb_f

            heal_amt_bt = torch.floor(player_max_hp_b.unsqueeze(1) * pv[:, :, 1]) + pv[:, :, 2]
            eff_heal_bt = torch.minimum(heal_amt_bt, hp_missing_b.unsqueeze(1))
            blood_heal_frac = (eff_heal_bt / player_max_hp_b.unsqueeze(1).clamp_min(1.0)).clamp(0.0, 1.0)
            boss_bleed_need = hp_loss_min_bt + (0.65 * player_max_hp_b.unsqueeze(1) - hp_bt).clamp_min(0.0)
            blood_boss_bleed = torch.where(
                (heal_amt_bt > 0.5) & (boss_el_bt > 0.5) & in_combat_bt,
                (boss_bleed_need / heal_amt_bt.clamp_min(1.0)).clamp(0.0, 2.0),
                0.0,
            )

            est_pot_blk = (pv[:, :, 3] + pv[:, :, 4] * blk_bt * 2.0) * in_cmb_f + ash_fnp_blk
            est_surv_val = est_pot_blk + eff_heal_bt + pv[:, :, 7] * hp_loss_min_bt
            pot_covers_loss = torch.maximum(
                bt3[:, :, 2],
                torch.where(
                    in_combat_bt & (hp_loss_min_bt > 0.5),
                    (est_surv_val / hp_loss_min_bt.clamp_min(1.0)).clamp(0.0, 2.0),
                    0.0,
                ),
            )
            str_boss_urg = pv[:, :, 5] * boss_el_bt * torch.where(round_b.unsqueeze(1) <= 3.5, 1.0, 0.5) * in_cmb_f
            is_fairy_f = pv[:, :, 6]
            act3_boss_use = pot_usable_f * boss_f_bt * (act_idx_b.unsqueeze(1) >= 1.5).float() * (1.0 - is_fairy_f) * in_cmb_f

            pot_feats_bt = (
                torch.stack(
                    [
                        pot_usable_f,
                        lethal_high_loss,
                        boss_f_bt,
                        act_norm_bt,
                        hp_frac_bt,
                        _symlog(ash_fnp_blk),
                        _symlog(ash_de_junk),
                        blood_heal_frac,
                        blood_boss_bleed,
                        _symlog(est_pot_blk),
                        pot_covers_loss,
                        str_boss_urg,
                        is_fairy_f,
                        act3_boss_use,
                    ],
                    dim=-1,
                )
                * is_pot_f.unsqueeze(-1)
            )
            pot_active = (is_pot_bt & (pot_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            pot_feats = pot_feats_bt.reshape(BT, IC_POT_NUMS).to(dtype)

        return hand_feats, hand_active, choice_feats, choice_active, pot_feats, pot_active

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
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Full no-grad extraction (convenience wrapper over :meth:`extract_context` + :meth:`extract_from_context`)."""
        tok_vars, b_ctx, bt_ctx, wp_min_b, enrage_max_b = self.extract_context(
            tok_types,
            tok_raw,
            kid_types,
            kid_raw,
            kid_owner,
            T,
            BT,
            B,
            var_raw=var_raw,
            var_owner=var_owner,
            tok_owner=tok_owner,
        )
        return self.extract_from_context(
            tok_types, tok_raw, tok_vars, b_ctx, bt_ctx, wp_min_b, enrage_max_b, T, BT, B, dtype
        )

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
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init Ironclad control residuals onto ``P_tok`` (``(BT, d)``) for HAND, CHOICE, and POTION."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            hand_f, hand_m, choice_f, choice_m, pot_f, pot_m = pre_feats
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
            hand_f, hand_m, choice_f, choice_m, pot_f, pot_m = self.extract_features(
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

        h_choice = F.gelu(self.choice_in(self.choice_ln(choice_f)), approximate="tanh")
        d_choice = self.choice_out(h_choice).to(P_tok.dtype) * choice_m.to(P_tok.dtype).unsqueeze(-1)

        h_pot = F.gelu(self.pot_in(self.pot_ln(pot_f)), approximate="tanh")
        d_pot = self.pot_out(h_pot).to(P_tok.dtype) * pot_m.to(P_tok.dtype).unsqueeze(-1)

        return P_tok + d_hand + d_choice + d_pot
