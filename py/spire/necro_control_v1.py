"""Zero-initialized Necrobinder Control v1 residual module (``model.necro_control_v1``).

Applies the battle-tested ``OrbControlV1`` zero-init 2-layer MLP pattern
(``LayerNorm(F, elementwise_affine=False) -> Linear(F, 64) -> GELU(tanh) -> zero-init Linear(64, d_model, bias=False)``)
directly onto acting-seat combat tokens (leaving ``spire/tokenize.py`` and ``native/spire_native.c``
completely untouched, zero C# rebuilds, exact ``0.0`` Step-0 forward parity):

1. **``Zone.HAND`` ``Ent.CARD`` tokens (34 dims -> 64 -> ``d_model``)**:
   - **Osty vs Unpowered / Wither Bypass Truth (``DieForYouPower.cs`` & ``Wither.cs``)**:
     ``DieForYouPower`` redirects ONLY ``props.IsPoweredAttack()`` to Osty; ``Wither``
     (``ValueProp.Unpowered | ValueProp.Move``, ``3/6/9/12`` dmg in hand at EOT) and other unpowered
     EOT ticks bypass Osty completely and hit Necrobinder's Block/HP directly. Computes exact
     ``osty_alive``, ``osty_hp``, ``osty_max_hp``, ``powered_incoming_dmg``,
     ``unpowered_wither_eot_dmg``, ``osty_soak_excess_to_player``, and ``unpowered_hits_player_directly``.
   - **Per-Card Osty Sacrifice / Kill / Summon / Attack Causal Deltas**:
     Verified against STS2 ``v0.114.0`` C# (``Sacrifice.cs`` = ``3 * Osty.MaxHp`` Block + kill Osty;
     ``BoneShards.cs`` = ``9/12`` AoE + ``9/12`` Block + kill Osty; all 14 ``Osty.CheckMissingWithAnim``
     cards whiff for 0 when Osty is dead; immediate Summon cards vs next-turn ``INVOKE``; ``DIRGE`` X-cost;
     ``SPUR`` summon+heal; ``DEVOUR_LIFE`` + ``SOUL`` summon): computes ``requires_osty_alive``,
     ``card_whiffs_osty_dead``, ``kills_osty``, signed ``osty_hp_delta``, ``osty_sac_block_gain``,
     exact causal ``sac_net_ehp_delta`` (vs both powered & unpowered/Wither damage!),
     ``sac_covers_unpowered_wither``, ``boneshards_destroys_useful_osty``,
     ``summon_revives_osty_for_hand_atks``, ``summon_3x_before_sacrifice``,
     ``summon_before_osty_scaled_atk`` (``UNLEASH`` / ``PROTECTOR``), and signed
     ``play_osty_atk_before_kill`` ordering.
   - **Doom, Artifact & Self-Doom Exact Lethal Math**:
     ``DoomPower.cs`` (enemy dies at end of enemy turn; ``EndOfDays`` kills immediately; ``Artifact``
     blocks Doom; ``DeathsDoor`` triples Block via ``HandFlag.GLOW_GOLD`` iff Doom was applied this turn;
     ``TimesUp`` deals direct dmg = enemy Doom; ``Neurosurge`` self-Doom countdown + player ``Artifact``
     negating ``NeurosurgePower`` debuff!).
   - **Soul / Exhaust / Ethereal Draw Economy & Boss Anti-Spam**:
     ``SOUL`` / ``SOUL_STORM`` / ``HAUNT`` / ``DEVOUR_LIFE`` / ``SEVERANCE`` / ``DIRGE``,
     ``PULL_FROM_BELOW`` / ``BANSHEES_CRY`` / ``EIDOLON`` / ``WISP`` / ``SCOURGE`` / ``UNDEATH``,
     ``Aeonglass`` ``WitheringPresence == 1`` exact next-Wither anti-spam guard, and
     ``TestSubject`` ``Enrage`` Skill penalty.

2. **``Ent.CREATURE`` tokens (16 dims -> 64 -> ``d_model``)**:
   - Acting seat's Osty pet token: alive/dead status, HP/MaxHp injury ratio (``Sacrifice`` 3x MaxHp
     asymmetry), exact ``3 * MaxHp`` Sacrifice Block potential, powered soak ratio, and unpowered-bypass
     warning.
   - Living enemy tokens: exact ``doom_amt``, ``doom_gap_to_lethal = (hp - doom) / hp``,
     ``already_doomed_lethal``, ``doomed_but_still_attacks``, ``artifact_blocks_doom``,
     ``hand_can_doom_lethal``, ``is_queen_primary``, ``is_amalgam_enrages_queen`` (``Queen.cs``),
     ``enrage`` / ``withering_presence``, and ``sic_em`` / ``oblivion`` tags.

3. **Combat ``Zone.CHOICE`` (``CARD_SELECT``) ``Ent.CARD`` tokens (14 dims -> 64 -> ``d_model``)**:
   - Marks ``Wither``, ``Status``/``Curse``, unplayable, ``Soul``, Osty Summon/Attack/Sacrifice, Doom,
     basic Strike/Defend, Ethereal, and high-priority keep cards, crossed with combat remove/exhaust/
     transform prompts (``CLEANSE``, ``SEANCE``, ``TO_EXHAUST``, ``TO_DISCARD``, ``TO_TRANSFORM``) vs
     retrieve/buff prompts (``DREDGE``, ``GRAVEBLAST``, ``SNAP``, ``SCULPTING_STRIKE``, ``TRANSFIGURE``).

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python loops
in forward/extraction, ZERO hardcoded raw vocab IDs) so forward/backward execute identically under
eager CPU/CUDA, ``torch.compile(fullgraph=True)``, ``CompiledSpireNet``, and CUDA graphs.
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
    FoeCalc6Col,
    FoeCalc6Flag,
    G,
    HandFlag,
    IntentCol,
    ItemZone,
    PowerCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    TurnCalc6Col,
    TurnCol,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

NECRO_CONTROL_V1_INIT_SEED = 0x4E454331  # "NEC1"
NECRO_HAND_NUMS = 34
NECRO_CRE_NUMS = 16
NECRO_CHOICE_NUMS = 14
NECRO_CONTROL_V1_HIDDEN = 64
_NC_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on non-matching rows)

# CardKeyword bit positions in CardCol.KEYWORD_BITS (schema.py: bit (k-1) = CardKeyword k, k=1..7)
_KW_EXHAUST_BIT = 1 << 0
_KW_ETHEREAL_BIT = 1 << 1
_KW_UNPLAYABLE_BIT = 1 << 3
_KW_RETAIN_BIT = 1 << 4

# Static card-table column indices (16 cols, built strictly from vocab/catalog — zero hardcoded raw IDs)
_C_REQ_OSTY = 0        # 14 Osty.CheckMissingWithAnim cards (whiff when Osty dead)
_C_IS_SACRIFICE = 1    # SACRIFICE (kills Osty, gains 3 * Osty.MaxHp Block)
_C_IS_BONESHARDS = 2   # BONE_SHARDS (kills Osty, 9/12 AoE + 9/12 Block)
_C_IS_OSTY_ATK = 3     # Non-killer OstyAttack cards (12 cards)
_C_IS_OSTY_SCALED = 4  # UNLEASH / PROTECTOR (damage scales directly with Osty HP / MaxHp)
_C_SUMMON_U0 = 5       # Immediate Summon amount (unupgraded; excludes next-turn INVOKE)
_C_SUMMON_U1 = 6       # Immediate Summon amount (upgraded)
_C_IS_DIRGE_X = 7      # DIRGE (X-cost Summon * X + X Souls)
_C_SPUR_HEAL_U0 = 8    # SPUR Osty heal amount (u0/u1 handled with +2 upgrade delta)
_C_DOOM_U0 = 9         # Direct DoomPower amount (u0)
_C_DOOM_U1 = 10        # Direct DoomPower amount (u1)
_C_IS_SKILL = 11       # CardType == Skill (for TestSubject Enrage penalty)
_C_IS_ATTACK = 12      # CardType == Attack (for ReaperForm Doom application)
_C_IS_STATUS_CURSE = 13  # CardType in (Status, Curse)
_C_IS_BASIC = 14       # Basic Strike / Defend (prime Cleanse/Seance target)
_C_IS_HIGH_KEEP = 15   # Power / Rare / Soul / Sacrifice / Dirge / Neurosurge / Dredge
_N_CARD_STATIC_COLS = 16

# Special card role flags packed into a second static bool table (13 cols)
_R_WITHER = 0
_R_SOUL = 1
_R_SOUL_GEN = 2
_R_SOUL_STORM = 3
_R_ETH_PAYOFF = 4
_R_DEATHS_DOOR = 5
_R_TIMES_UP = 6
_R_END_OF_DAYS = 7
_R_NO_ESCAPE = 8
_R_OBLIVION = 9
_R_BLIGHT_STRIKE = 10
_R_NEUROSURGE = 11
_R_WISP_SCOURGE_UNDEATH = 12
_N_CARD_ROLE_COLS = 13

# Verified v0.114.0 Necrobinder card name sets (resolved via vocab; missing names safely ignored)
_OSTY_REQ_NAMES: frozenset[str] = frozenset({
    "SACRIFICE", "BONE_SHARDS", "FETCH", "FLATTEN", "HIGH_FIVE", "POKE", "PROTECTOR",
    "RATTLE", "RIGHT_HAND_HAND", "SIC_EM", "SNAP", "SQUEEZE", "SWEEPING_GAZE", "UNLEASH",
})
_OSTY_SCALED_NAMES: frozenset[str] = frozenset({"UNLEASH", "PROTECTOR"})
_SOUL_GEN_NAMES: frozenset[str] = frozenset({
    "SEVERANCE", "DIRGE", "CAPTURE_SPIRIT", "GRAVE_WARDEN", "REAVE", "GLIMPSE_BEYOND", "SEANCE",
})
_ETH_PAYOFF_NAMES: frozenset[str] = frozenset({"PULL_FROM_BELOW", "BANSHEES_CRY", "EIDOLON"})
_DIRECT_DOOM_NAMES: frozenset[str] = frozenset({
    "DEATH", "DEATHBRINGER", "END_OF_DAYS", "NEGATIVE_PULSE", "NO_ESCAPE", "SCOURGE",
})
_HIGH_KEEP_NAMES: frozenset[str] = frozenset({
    "SOUL", "SACRIFICE", "DIRGE", "NEUROSURGE", "DREDGE", "END_OF_DAYS",
    "REAPER_FORM", "DEMESNE", "NECRO_MASTERY", "LETHALITY", "PAGESTORM", "HAUNT", "DEVOUR_LIFE",
})
_REMOVE_PROMPT_KEYS: tuple[str, ...] = (
    "card_selection/TO_EXHAUST",
    "card_selection/TO_DISCARD",
    "card_selection/TO_TRANSFORM",
    "card_selection/TO_REMOVE",
    "cards/PURITY.selectionScreenPrompt",
    "cards/MOCK_SKILL_CARD.discardSelectionPrompt",
    "potions/ASHWATER.selectionScreenPrompt",
    "potions/GAMBLERS_BREW.selectionScreenPrompt",
    "relics/GAMBLING_CHIP.selectionScreenPrompt",
)
_RETRIEVE_PROMPT_KEYS: tuple[str, ...] = (
    "cards/DREDGE.selectionScreenPrompt",
    "cards/GRAVEBLAST.selectionScreenPrompt",
    "cards/SNAP.selectionScreenPrompt",
    "cards/SCULPTING_STRIKE.selectionScreenPrompt",
    "cards/TRANSFIGURE.selectionScreenPrompt",
    "cards/SECRET_WEAPON.selectionScreenPrompt",
    "cards/SECRET_TECHNIQUE.selectionScreenPrompt",
    "cards/HOLOGRAM.selectionScreenPrompt",
    "cards/DUAL_WIELD.selectionScreenPrompt",
    "cards/NIGHTMARE.selectionScreenPrompt",
    "cards/RECALL.selectionScreenPrompt",
    "cards/TUTOR.selectionScreenPrompt",
    "cards/WISH.selectionScreenPrompt",
    "potions/LIQUID_MEMORIES.selectionScreenPrompt",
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


def _var_base(level: Mapping | None, *keys: str) -> float:
    if not isinstance(level, Mapping):
        return 0.0
    vs = level.get("vars")
    if not isinstance(vs, Mapping):
        return 0.0
    for k in keys:
        rec = vs.get(k)
        if isinstance(rec, Mapping) and "base" in rec:
            try:
                return float(rec["base"])
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def build_necro_card_tables(
    catalog: Catalog | None, n_card_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build static per-card float table ``(n_card_rows, 16)`` and role bool table ``(n_card_rows, 13)``."""
    tbl = np.zeros((n_card_rows, _N_CARD_STATIC_COLS), dtype=np.float32)
    roles = np.zeros((n_card_rows, _N_CARD_ROLE_COLS), dtype=np.bool_)
    if catalog is None:
        return tbl, roles
    vocab = catalog.vocab
    c_ents = vocab["card"].entries if "card" in vocab.categories else ()
    card_cat = catalog.entries.get("card", {})

    for cid, nm in enumerate(c_ents):
        if cid <= 0 or cid >= n_card_rows:
            continue
        levels = card_cat.get(cid)
        l0 = levels[0] if isinstance(levels, list) and levels and isinstance(levels[0], Mapping) else None
        l1 = levels[1] if isinstance(levels, list) and len(levels) > 1 and isinstance(levels[1], Mapping) else l0
        tags = set(l0.get("tags") or ()) if l0 is not None else set()
        ctype = str(l0.get("type") or "") if l0 is not None else ""
        rarity = str(l0.get("rarity") or "") if l0 is not None else ""

        is_sac = nm == "SACRIFICE"
        is_bs = nm == "BONE_SHARDS"
        is_osty_tag = "OstyAttack" in tags
        req_osty = (nm in _OSTY_REQ_NAMES) or is_osty_tag
        if req_osty:
            tbl[cid, _C_REQ_OSTY] = 1.0
        if is_sac:
            tbl[cid, _C_IS_SACRIFICE] = 1.0
        if is_bs:
            tbl[cid, _C_IS_BONESHARDS] = 1.0
        if is_osty_tag and not is_bs:
            tbl[cid, _C_IS_OSTY_ATK] = 1.0
        if nm in _OSTY_SCALED_NAMES:
            tbl[cid, _C_IS_OSTY_SCALED] = 1.0

        # Immediate Summon cards (explicitly exclude INVOKE which summons NEXT turn!)
        if nm != "INVOKE":
            s0 = _var_base(l0, "Summon")
            s1 = _var_base(l1, "Summon")
            if s0 > 0.0 or s1 > 0.0:
                tbl[cid, _C_SUMMON_U0] = s0
                tbl[cid, _C_SUMMON_U1] = s1 if s1 > 0.0 else s0
        if nm == "DIRGE":
            tbl[cid, _C_IS_DIRGE_X] = 1.0
        if nm == "SPUR":
            h0 = _var_base(l0, "Heal")
            tbl[cid, _C_SPUR_HEAL_U0] = h0 if h0 > 0.0 else 5.0

        # Direct DoomPower values
        if nm in _DIRECT_DOOM_NAMES:
            d0 = _var_base(l0, "DoomPower", "CalculatedDoom", "CalculationBase")
            d1 = _var_base(l1, "DoomPower", "CalculatedDoom", "CalculationBase")
            tbl[cid, _C_DOOM_U0] = d0
            tbl[cid, _C_DOOM_U1] = d1 if d1 > 0.0 else d0
        elif nm == "OBLIVION":
            d0 = _var_base(l0, "DoomPower")
            d1 = _var_base(l1, "DoomPower")
            tbl[cid, _C_DOOM_U0] = d0 if d0 > 0.0 else 3.0
            tbl[cid, _C_DOOM_U1] = d1 if d1 > 0.0 else 4.0

        if ctype == "Skill":
            tbl[cid, _C_IS_SKILL] = 1.0
        elif ctype == "Attack":
            tbl[cid, _C_IS_ATTACK] = 1.0
        elif ctype in ("Status", "Curse"):
            tbl[cid, _C_IS_STATUS_CURSE] = 1.0

        if l0 is not None and bool(l0.get("is_basic_strike_or_defend")):
            tbl[cid, _C_IS_BASIC] = 1.0
        if nm in _HIGH_KEEP_NAMES or ctype == "Power" or rarity == "Rare":
            tbl[cid, _C_IS_HIGH_KEEP] = 1.0

        # Role booleans
        if nm == "WITHER":
            roles[cid, _R_WITHER] = True
        elif nm == "SOUL":
            roles[cid, _R_SOUL] = True
        if nm in _SOUL_GEN_NAMES:
            roles[cid, _R_SOUL_GEN] = True
        if nm == "SOUL_STORM":
            roles[cid, _R_SOUL_STORM] = True
        if nm in _ETH_PAYOFF_NAMES:
            roles[cid, _R_ETH_PAYOFF] = True
        if nm == "DEATHS_DOOR":
            roles[cid, _R_DEATHS_DOOR] = True
        if nm == "TIMES_UP":
            roles[cid, _R_TIMES_UP] = True
        if nm == "END_OF_DAYS":
            roles[cid, _R_END_OF_DAYS] = True
        if nm == "NO_ESCAPE":
            roles[cid, _R_NO_ESCAPE] = True
        if nm == "OBLIVION":
            roles[cid, _R_OBLIVION] = True
        if nm == "BLIGHT_STRIKE":
            roles[cid, _R_BLIGHT_STRIKE] = True
        if nm == "NEUROSURGE":
            roles[cid, _R_NEUROSURGE] = True
        if nm in ("WISP", "SCOURGE", "UNDEATH"):
            roles[cid, _R_WISP_SCOURGE_UNDEATH] = True

    return tbl, roles


def build_var_slot_table(vocab: Vocab | None, n_var_rows: int) -> np.ndarray:
    """Build static ``(n_var_rows, 4)`` float mask for ``[Damage/OstyDmg/CalcDmg, Block/CalcBlk, Summon, Doom]``."""
    tbl = np.zeros((n_var_rows, 4), dtype=np.float32)
    if vocab is None or "var_name" not in vocab.categories:
        return tbl
    v_idx = vocab["var_name"].index
    for nm in ("Damage", "CalculatedDamage", "OstyDamage"):
        vid = v_idx.get(nm, 0)
        if 0 < vid < n_var_rows:
            tbl[vid, 0] = 1.0
    for nm in ("Block", "CalculatedBlock"):
        vid = v_idx.get(nm, 0)
        if 0 < vid < n_var_rows:
            tbl[vid, 1] = 1.0
    vid = v_idx.get("Summon", 0)
    if 0 < vid < n_var_rows:
        tbl[vid, 2] = 1.0
    for nm in ("DoomPower", "CalculatedDoom"):
        vid = v_idx.get(nm, 0)
        if 0 < vid < n_var_rows:
            tbl[vid, 3] = 1.0
    return tbl


def build_prompt_kind_tables(vocab: Vocab | None, n_prompt_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Build bool lookup tables ``(n_prompt_rows,)`` for combat remove/transform vs retrieve/buff prompts."""
    rem = np.zeros(n_prompt_rows, dtype=np.bool_)
    ret = np.zeros(n_prompt_rows, dtype=np.bool_)
    if vocab is None or "prompt_key" not in vocab.categories:
        return rem, ret
    p_idx = vocab["prompt_key"].index
    for nm in _REMOVE_PROMPT_KEYS:
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_prompt_rows:
            rem[pid] = True
    for nm in _RETRIEVE_PROMPT_KEYS:
        pid = p_idx.get(nm, 0)
        if 0 < pid < n_prompt_rows:
            ret[pid] = True
    return rem, ret


class NecroControlV1Module(nn.Module):
    """Zero-initialized Necrobinder tactical control module attached to :class:`~spire.model.SpireNet`."""

    _card_static: Tensor
    _card_roles: Tensor
    _var_slots: Tensor
    _prompt_is_remove: Tensor
    _prompt_is_retrieve: Tensor
    _in_dmg_slots: Tensor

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
        self._n_var_rows = layout.regions["var_name"][1]
        self._n_prompt_rows = layout.regions["prompt_key"][1]
        vocab = None if catalog is None else catalog.vocab

        # Static lookup buffers (non-persistent; rebuilt identically from vocab/catalog)
        c_tbl, c_roles = build_necro_card_tables(catalog, self._n_card_rows)
        self.register_buffer("_card_static", torch.from_numpy(c_tbl), persistent=False)
        self.register_buffer("_card_roles", torch.from_numpy(c_roles), persistent=False)
        v_tbl = build_var_slot_table(vocab, self._n_var_rows)
        self.register_buffer("_var_slots", torch.from_numpy(v_tbl), persistent=False)
        p_rem, p_ret = build_prompt_kind_tables(vocab, self._n_prompt_rows)
        self.register_buffer("_prompt_is_remove", torch.from_numpy(p_rem), persistent=False)
        self.register_buffer("_prompt_is_retrieve", torch.from_numpy(p_ret), persistent=False)

        # Vocab IDs (zero hardcoded raw integers; safe 0 fallback if absent)
        self._id_pw_doom = _lookup_id(vocab, "power", "DOOM_POWER")
        self._id_pw_neurosurge = _lookup_id(vocab, "power", "NEUROSURGE_POWER")
        self._id_pw_artifact = _lookup_id(vocab, "power", "ARTIFACT_POWER")
        self._id_pw_shroud = _lookup_id(vocab, "power", "SHROUD_POWER")
        self._id_pw_devour_life = _lookup_id(vocab, "power", "DEVOUR_LIFE_POWER")
        self._id_pw_haunt = _lookup_id(vocab, "power", "HAUNT_POWER")
        self._id_pw_reaper_form = _lookup_id(vocab, "power", "REAPER_FORM_POWER")
        self._id_pw_lethality = _lookup_id(vocab, "power", "LETHALITY_POWER")
        self._id_pw_pagestorm = _lookup_id(vocab, "power", "PAGESTORM_POWER")
        self._id_pw_enrage = _lookup_id(vocab, "power", "ENRAGE_POWER")
        self._id_pw_withering = _lookup_id(vocab, "power", "WITHERING_PRESENCE_POWER")
        self._id_pw_minion = _lookup_id(vocab, "power", "MINION_POWER")
        self._id_pw_sic_em = _lookup_id(vocab, "power", "SIC_EM_POWER")
        self._id_pw_oblivion = _lookup_id(vocab, "power", "OBLIVION_POWER")
        self._id_rel_chem_x = _lookup_id(vocab, "relic", "CHEMICAL_X")
        self._id_it_attack = _lookup_id(vocab, "enum:IntentType", "Attack")
        self._id_it_deathblow = _lookup_id(vocab, "enum:IntentType", "DeathBlow")

        # Resolved creature model values (Ent.CREATURE "model" slot = layout.creature_off[kind] + mid)
        def _cre_model_val(kind: CreatureKind, monster_name: str) -> int:
            mid = _lookup_id(vocab, "monster", monster_name)
            k = int(kind)
            if mid > 0 and k < len(layout.creature_off):
                return int(layout.creature_off[k]) + mid
            return -1

        self._osty_model_val = _cre_model_val(CreatureKind.PET, "OSTY")
        self._queen_model_val = _cre_model_val(CreatureKind.ENEMY, "QUEEN")
        self._amalgam_model_val = _cre_model_val(CreatureKind.ENEMY, "TORCH_HEAD_AMALGAM")

        # Schema slot indices from TokenLayout
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._dec_prompt = layout.slot(Ent.DECISION, G.PROMPT_KEY)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_model = layout.slot(Ent.CREATURE, "model")
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_maxhp = layout.slot(Ent.CREATURE, CreatureCol.MAX_HP)
        self._cr_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cr_hit = layout.slot(Ent.CREATURE, CreatureCol.HITTABLE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._in_type = layout.slot(Ent.INTENT, IntentCol.INTENT_TYPE)
        self._in_hits = layout.slot(Ent.INTENT, IntentCol.HITS)
        self.register_buffer(
            "_in_dmg_slots",
            torch.tensor(
                [
                    layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0),
                    layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1),
                    layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2),
                    layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3),
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        self._has_turn = Ent.TURN in layout.specs
        self._tu_inc = layout.slot(Ent.TURN, TurnCol.INCOMING) if self._has_turn else 0

        self._has_tc6 = Ent.TURN_CALC6 in layout.specs
        self._tc6_unpow = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.UNPOWERED_INCOMING_DMG) if self._has_tc6 else 0

        self._has_fc6 = Ent.FOE_CALC6 in layout.specs
        self._fc6_flo = layout.slot(Ent.FOE_CALC6, "flags_lo") if self._has_fc6 else 0
        self._fc6_fhi = layout.slot(Ent.FOE_CALC6, "flags_hi") if self._has_fc6 else 0

        # 3 zero-init 2-layer residual MLPs (OrbControlV1 pattern: LN -> Linear(F,64) -> GELU(tanh) -> zero Linear(64,d))
        self.hand_ln = nn.LayerNorm(NECRO_HAND_NUMS, elementwise_affine=False)
        self.hand_in = nn.Linear(NECRO_HAND_NUMS, NECRO_CONTROL_V1_HIDDEN)
        self.hand_out = nn.Linear(NECRO_CONTROL_V1_HIDDEN, d_model, bias=False)

        self.cre_ln = nn.LayerNorm(NECRO_CRE_NUMS, elementwise_affine=False)
        self.cre_in = nn.Linear(NECRO_CRE_NUMS, NECRO_CONTROL_V1_HIDDEN)
        self.cre_out = nn.Linear(NECRO_CONTROL_V1_HIDDEN, d_model, bias=False)

        self.choice_ln = nn.LayerNorm(NECRO_CHOICE_NUMS, elementwise_affine=False)
        self.choice_in = nn.Linear(NECRO_CHOICE_NUMS, NECRO_CONTROL_V1_HIDDEN)
        self.choice_out = nn.Linear(NECRO_CONTROL_V1_HIDDEN, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact final output projection parameter names (relative to this module) initialized to zero."""
        return ("hand_out.weight", "cre_out.weight", "choice_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; ONLY final output weights start at exact zero."""
        g = torch.Generator().manual_seed(NECRO_CONTROL_V1_INIT_SEED)
        for in_l, out_l in (
            (self.hand_in, self.hand_out),
            (self.cre_in, self.cre_out),
            (self.choice_in, self.choice_out),
        ):
            in_l.weight.copy_(torch.empty(in_l.weight.shape).normal_(0.0, init_std, generator=g))
            in_l.bias.zero_()
            out_l.weight.zero_()

    def _accum_card_vars(
        self,
        acc: Tensor,
        v_types: Tensor,
        v_raw: Tensor,
        v_owner: Tensor,
        BT: int,
        sink: int,
        dev: torch.device,
    ) -> Tensor:
        Nv = v_types.shape[0]
        if Nv == 0:
            return acc
        v_valid = (
            (v_types == int(Ent.VAR))
            & (v_owner >= 0)
            & (v_owner < BT)
            & ((v_raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) == 0)
            & (v_raw[:, self._v_tgt] < 0)
        )
        v_vid = v_raw[:, self._v_vid].long().clamp(0, self._n_var_rows - 1)
        v_shown = v_raw[:, self._v_shown].float().clamp_min(0.0)
        v_mask4 = self._var_slots[v_vid] * v_valid.float().unsqueeze(1)  # (Nv, 4)
        v_vals4 = v_mask4 * v_shown.unsqueeze(1)
        v_has = v_mask4.sum(dim=1) > 0.5
        sink_rows = BT + (torch.arange(Nv, device=dev) & (sink - 1))
        dst = torch.where(v_has, v_owner, sink_rows)
        return acc.scatter_reduce(
            0, dst.unsqueeze(1).expand(-1, 4), v_vals4, reduce="amax", include_self=True
        )

    def _accum_powers_and_intents(
        self,
        p_pw_b: Tensor,
        e_pw_tok: Tensor,
        e_wp_tok: Tensor,
        e_inc_tok: Tensor,
        r_types: Tensor,
        r_raw: Tensor,
        r_owner: Tensor,
        is_act_player_flat: Tensor,
        is_living_foe_flat: Tensor,
        act_seat_b: Tensor,
        T: int,
        BT: int,
        B: int,
        sink: int,
        dev: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        Nr = r_types.shape[0]
        if Nr == 0:
            return p_pw_b, e_pw_tok, e_wp_tok, e_inc_tok
        own_valid = (r_owner >= 0) & (r_owner < BT)
        own_safe = torch.where(own_valid, r_owner, 0)
        b_row = (own_safe // T).clamp(0, B - 1)
        sink_b_rows = B + (torch.arange(Nr, device=dev) & (sink - 1))
        sink_bt_rows = BT + (torch.arange(Nr, device=dev) & (sink - 1))

        # --- Ent.POWER ---
        is_pw = (r_types == int(Ent.POWER)) & own_valid
        pw_on_p = is_pw & is_act_player_flat[own_safe]
        pw_on_e = is_pw & is_living_foe_flat[own_safe]
        pid = r_raw[:, self._pw_pid].long()
        amt = r_raw[:, self._pw_amt].float().clamp_min(0.0)

        def _peq(val: int) -> Tensor:
            return (pid == val) & (val > 0)

        p_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_doom), amt, 0.0),
                torch.where(_peq(self._id_pw_neurosurge), amt, 0.0),
                torch.where(_peq(self._id_pw_artifact), amt, 0.0),
                torch.where(_peq(self._id_pw_shroud), amt, 0.0),
                torch.where(_peq(self._id_pw_devour_life), amt, 0.0),
                torch.where(_peq(self._id_pw_haunt), amt, 0.0),
                torch.where(_peq(self._id_pw_reaper_form), amt, 0.0),
                torch.where(_peq(self._id_pw_lethality), amt, 0.0),
                torch.where(_peq(self._id_pw_pagestorm), amt, 0.0),
            ],
            dim=1,
        ) * pw_on_p.float().unsqueeze(1)
        p_pw_b = p_pw_b.index_add(0, torch.where(pw_on_p, b_row, sink_b_rows), p_vals)

        e_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_doom), amt, 0.0),
                torch.where(_peq(self._id_pw_artifact), amt, 0.0),
                torch.where(_peq(self._id_pw_enrage), amt, 0.0),
                torch.where(_peq(self._id_pw_minion), amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_sic_em), amt, 0.0),
                torch.where(_peq(self._id_pw_oblivion), amt, 0.0),
            ],
            dim=1,
        ) * pw_on_e.float().unsqueeze(1)
        e_pw_tok = e_pw_tok.index_add(0, torch.where(pw_on_e, own_safe, sink_bt_rows), e_vals)

        is_wp = pw_on_e & _peq(self._id_pw_withering) & (amt > 0.0)
        e_wp_tok = e_wp_tok.scatter_reduce(
            0,
            torch.where(is_wp, own_safe, sink_bt_rows),
            torch.where(is_wp, amt, 999.0),
            reduce="amin",
            include_self=True,
        )

        # --- Ent.INTENT (enemy powered attack damage targeting acting seat) ---
        is_in = (r_types == int(Ent.INTENT)) & own_valid & is_living_foe_flat[own_safe]
        in_type = r_raw[:, self._in_type].long()
        in_dmg4 = r_raw[:, self._in_dmg_slots].float()
        in_dmg = in_dmg4.gather(1, act_seat_b[b_row].unsqueeze(1)).squeeze(1).clamp_min(0.0)
        in_hits = r_raw[:, self._in_hits].float().clamp_min(1.0)
        is_atk_in = is_in & (
            (in_dmg > 0.0)
            | ((self._id_it_attack > 0) & (in_type == self._id_it_attack))
            | ((self._id_it_deathblow > 0) & (in_type == self._id_it_deathblow))
        )
        e_inc_tok = e_inc_tok.index_add(
            0, torch.where(is_atk_in, own_safe, sink_bt_rows), torch.where(is_atk_in, in_dmg * in_hits, 0.0)
        )
        return p_pw_b, e_pw_tok, e_wp_tok, e_inc_tok

    def extract_features(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        kid_types: Tensor | None,
        kid_raw: Tensor | None,
        kid_owner: Tensor | None,
        var_types: Tensor | None,
        var_raw: Tensor | None,
        var_owner: Tensor | None,
        T: int,
        BT: int,
        B: int,
        dtype: torch.dtype,
        *,
        tok_owner: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad feature & active-mask extraction for Hand, Creature, and Combat Choice tokens.

        Returns ``(hand_feats, hand_mask, cre_feats, cre_mask, choice_feats, choice_mask)`` in ``dtype``.
        """
        dev = tok_types.device
        sink = _NC_SINK if dev.type == "cuda" else 1
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)

            # --- 1. Global / Decision / Acting-Seat state ---
            is_glob_bt = tt == int(Ent.GLOBAL)
            in_combat_b = (
                torch.where(is_glob_bt, (tr[:, :, self._g_in_combat] == 1).long(), 0).sum(dim=1) > 0
            )
            in_combat_f = in_combat_b.float()
            round_b = torch.where(is_glob_bt, tr[:, :, self._g_round].float().clamp_min(1.0), 0.0).sum(dim=1)
            round_b = round_b.clamp_min(1.0)
            # Verified Aeonglass.cs:120-167: Wither upgrades +3 dmg every 3 rounds (rounds 1-3: 3, 4-6: 6, 7-9: 9, ...)
            next_wither_dmg_b = 3.0 * (1.0 + torch.floor((round_b - 1.0).clamp_min(0.0) / 3.0))

            is_dec_bt = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)
            prompt_id_b = (
                torch.where(is_dec_bt, tr[:, :, self._dec_prompt].long().clamp(0, self._n_prompt_rows - 1), 0)
                .sum(dim=1)
                .clamp(0, self._n_prompt_rows - 1)
            )
            prompt_rem_b = self._prompt_is_remove[prompt_id_b].float()
            prompt_ret_b = self._prompt_is_retrieve[prompt_id_b].float()

            is_act_seat_bt = (tt == int(Ent.SEAT)) & (tr[:, :, self._s_seat].long() == act_seat_b1)
            seat_hp_b = torch.where(is_act_seat_bt, tr[:, :, self._s_hp].float().clamp_min(0.0), 0.0).sum(dim=1)
            seat_hp_safe_b = seat_hp_b.clamp_min(1.0)
            seat_blk_b = torch.where(is_act_seat_bt, tr[:, :, self._s_block].float().clamp_min(0.0), 0.0).sum(dim=1)
            seat_energy_b = torch.where(
                is_act_seat_bt, tr[:, :, self._s_energy].float().clamp_min(0.0), 0.0
            ).sum(dim=1)

            # Chemical X relic owned by acting seat (for DIRGE X-cost Summon)
            r_id_bt = tr[:, :, self._r_rid].long()
            has_chem_x_b = (
                (tt == int(Ent.RELIC))
                & (tr[:, :, self._r_zone] == int(ItemZone.OWNED))
                & (tr[:, :, self._r_seat].long() == act_seat_b1)
                & ((tr[:, :, self._r_flags] & int(RelicFlag.USED_UP)) == 0)
                & (self._id_rel_chem_x > 0)
                & (r_id_bt == self._id_rel_chem_x)
            ).any(dim=1).float()
            eff_x_b = seat_energy_b + 2.0 * has_chem_x_b

            # --- 2. Creature classification (Acting Player, Acting Osty Pet, Living Enemies) ---
            is_cre_bt = tt == int(Ent.CREATURE)
            cr_kind_bt = tr[:, :, self._cr_kind]
            cr_seat_bt = tr[:, :, self._cr_seat].long()
            cr_model_bt = tr[:, :, self._cr_model].long()
            cr_hp_bt = tr[:, :, self._cr_hp].float().clamp_min(0.0)
            cr_maxhp_bt = tr[:, :, self._cr_maxhp].float().clamp_min(0.0)
            cr_blk_bt = tr[:, :, self._cr_block].float().clamp_min(0.0)
            cr_alive_bt = tr[:, :, self._cr_alive] == 1
            cr_hit_bt = tr[:, :, self._cr_hit] == 1

            is_act_player_bt = is_cre_bt & (cr_kind_bt == int(CreatureKind.PLAYER)) & (cr_seat_bt == act_seat_b1)
            is_osty_pet_bt = is_cre_bt & (cr_kind_bt == int(CreatureKind.PET)) & (cr_seat_bt == act_seat_b1)
            if self._osty_model_val > 0:
                is_osty_pet_bt = is_osty_pet_bt & (cr_model_bt == self._osty_model_val)
            is_osty_alive_tok_bt = is_osty_pet_bt & cr_alive_bt & (cr_hp_bt > 0.0)

            osty_alive_b = is_osty_alive_tok_bt.any(dim=1).float()
            osty_hp_b = torch.where(is_osty_alive_tok_bt, cr_hp_bt, 0.0).sum(dim=1)
            osty_maxhp_b = torch.where(is_osty_alive_tok_bt, cr_maxhp_bt, 0.0).sum(dim=1)
            osty_missing_b = (osty_maxhp_b - osty_hp_b).clamp_min(0.0)

            is_living_foe_bt = (
                is_cre_bt
                & (cr_kind_bt == int(CreatureKind.ENEMY))
                & cr_alive_bt
                & cr_hit_bt
                & (cr_hp_bt > 0.0)
            )
            is_queen_bt = (
                is_living_foe_bt & (cr_model_bt == self._queen_model_val)
                if self._queen_model_val > 0
                else torch.zeros_like(is_living_foe_bt)
            )
            queen_alive_b = is_queen_bt.any(dim=1)
            is_amalgam_enrages_bt = (
                is_living_foe_bt & (cr_model_bt == self._amalgam_model_val) & queen_alive_b.unsqueeze(1)
                if self._amalgam_model_val > 0
                else torch.zeros_like(is_living_foe_bt)
            )

            # --- 3. Powers, Intents, TURN, TURN_CALC6, FOE_CALC6 ---
            is_act_player_flat = is_act_player_bt.reshape(BT)
            is_living_foe_flat = is_living_foe_bt.reshape(BT)

            p_pw_buf = torch.zeros((B + sink, 9), device=dev, dtype=torch.float32)
            e_pw_buf = torch.zeros((BT + sink, 6), device=dev, dtype=torch.float32)
            e_wp_buf = torch.full((BT + sink,), 999.0, device=dev, dtype=torch.float32)
            e_inc_buf = torch.zeros((BT + sink,), device=dev, dtype=torch.float32)

            if kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0:
                p_pw_buf, e_pw_buf, e_wp_buf, e_inc_buf = self._accum_powers_and_intents(
                    p_pw_buf, e_pw_buf, e_wp_buf, e_inc_buf,
                    kid_types, kid_raw, kid_owner,
                    is_act_player_flat, is_living_foe_flat, act_seat_b,
                    T, BT, B, sink, dev,
                )
            if tok_owner is not None:
                p_pw_buf, e_pw_buf, e_wp_buf, e_inc_buf = self._accum_powers_and_intents(
                    p_pw_buf, e_pw_buf, e_wp_buf, e_inc_buf,
                    tok_types, tok_raw, tok_owner,
                    is_act_player_flat, is_living_foe_flat, act_seat_b,
                    T, BT, B, sink, dev,
                )

            p_pw_b = p_pw_buf[:B]
            p_doom_b = p_pw_b[:, 0]
            p_neurosurge_b = p_pw_b[:, 1]
            p_artifact_b = p_pw_b[:, 2]
            p_shroud_b = p_pw_b[:, 3]
            p_devour_life_b = p_pw_b[:, 4]
            p_haunt_b = p_pw_b[:, 5]
            p_reaper_form_b = p_pw_b[:, 6]

            e_pw_bt = e_pw_buf[:BT].view(B, T, 6)
            e_doom_bt = e_pw_bt[:, :, 0]
            e_art_bt = e_pw_bt[:, :, 1]
            e_enrage_bt = e_pw_bt[:, :, 2]
            e_sic_em_bt = e_pw_bt[:, :, 4]
            e_oblivion_bt = e_pw_bt[:, :, 5]
            e_wp_raw_bt = e_wp_buf[:BT].view(B, T)
            e_has_wp_bt = is_living_foe_bt & (e_wp_raw_bt < 900.0)
            e_wp_left_bt = torch.where(e_has_wp_bt, e_wp_raw_bt, 0.0)
            e_inc_bt = e_inc_buf[:BT].view(B, T)

            # TURN / TURN_CALC6 / FOE_CALC6 kids (when present in layout & batch)
            turn_inc_b = torch.zeros(B, device=dev, dtype=torch.float32)
            tc6_unpow_b = torch.zeros(B, device=dev, dtype=torch.float32)
            fc6_doom_lethal_bt = torch.zeros((B, T), device=dev, dtype=torch.bool)
            if kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0:
                Nk = kid_types.shape[0]
                own_v = (kid_owner >= 0) & (kid_owner < BT)
                own_s = torch.where(own_v, kid_owner, 0)
                b_k = (own_s // T).clamp(0, B - 1)
                sk_b = B + (torch.arange(Nk, device=dev) & (sink - 1))
                sk_bt = BT + (torch.arange(Nk, device=dev) & (sink - 1))
                if self._has_turn:
                    is_tu = (kid_types == int(Ent.TURN)) & own_v & is_act_player_flat[own_s]
                    tu_v = torch.where(is_tu, kid_raw[:, self._tu_inc].float().clamp_min(0.0), 0.0)
                    turn_inc_b = torch.zeros(B + sink, device=dev, dtype=torch.float32).index_add(
                        0, torch.where(is_tu, b_k, sk_b), tu_v
                    )[:B]
                if self._has_tc6:
                    is_tc6 = (kid_types == int(Ent.TURN_CALC6)) & own_v & is_act_player_flat[own_s]
                    tc6_v = torch.where(is_tc6, kid_raw[:, self._tc6_unpow].float().clamp_min(0.0), 0.0)
                    tc6_unpow_b = torch.zeros(B + sink, device=dev, dtype=torch.float32).index_add(
                        0, torch.where(is_tc6, b_k, sk_b), tc6_v
                    )[:B]
                if self._has_fc6:
                    is_fc6 = (kid_types == int(Ent.FOE_CALC6)) & own_v & is_living_foe_flat[own_s]
                    f6_fl = (kid_raw[:, self._fc6_flo].int() & 0x7FFF) | ((kid_raw[:, self._fc6_fhi].int() & 0x7FFF) << 15)
                    dl_bit = is_fc6 & ((f6_fl & int(FoeCalc6Flag.DOOM_LETHAL_WITH_HAND)) != 0)
                    fc6_dl = torch.zeros(BT + sink, device=dev, dtype=torch.float32).index_add(
                        0, torch.where(dl_bit, own_s, sk_bt), dl_bit.float()
                    )[:BT]
                    fc6_doom_lethal_bt = (fc6_dl > 0.5).view(B, T)

            # --- 4. Live Ent.VAR values per card token: [dmg, blk, summon, doom] ---
            var_acc = torch.zeros((BT + sink, 4), device=dev, dtype=torch.float32)
            if var_types is not None and var_raw is not None and var_owner is not None and var_types.shape[0] > 0:
                var_acc = self._accum_card_vars(var_acc, var_types, var_raw, var_owner, BT, sink, dev)
            if tok_owner is not None:
                var_acc = self._accum_card_vars(var_acc, tok_types, tok_raw, tok_owner, BT, sink, dev)
            c_var_bt = var_acc[:BT].view(B, T, 4)
            c_live_dmg_bt = c_var_bt[:, :, 0]
            c_live_blk_bt = c_var_bt[:, :, 1]
            c_live_sum_bt = c_var_bt[:, :, 2]
            c_live_doom_bt = c_var_bt[:, :, 3]

            # --- 5. Card classification across piles (HAND / DRAW / DISCARD / EXHAUST / CHOICE) ---
            is_card_bt = tt == int(Ent.CARD)
            c_act_bt = is_card_bt & (tr[:, :, self._c_seat].long() == act_seat_b1)
            c_zone_bt = tr[:, :, self._c_zone]
            c_cnt_bt = tr[:, :, self._c_cnt].float().clamp_min(1.0)
            c_id_bt = tr[:, :, self._c_id].long().clamp(0, self._n_card_rows - 1)
            c_upg_bt = tr[:, :, self._c_upg] > 0
            c_ecost_bt = tr[:, :, self._c_ecost].float()
            c_kw_bt = tr[:, :, self._c_kw].int()
            c_hf_bt = tr[:, :, self._c_hflags].int()
            c_can_play_bt = (c_hf_bt & int(HandFlag.CAN_PLAY)) != 0
            c_glow_gold_bt = (c_hf_bt & int(HandFlag.GLOW_GOLD)) != 0

            cs = self._card_static[c_id_bt]  # (B, T, 16)
            cr = self._card_roles[c_id_bt]   # (B, T, 13)

            is_hand_bt = c_act_bt & (c_zone_bt == int(Zone.HAND)) & in_combat_b.unsqueeze(1)
            is_draw_bt = c_act_bt & (c_zone_bt == int(Zone.DRAW)) & in_combat_b.unsqueeze(1)
            is_disc_bt = c_act_bt & (c_zone_bt == int(Zone.DISCARD)) & in_combat_b.unsqueeze(1)
            is_exh_bt = c_act_bt & (c_zone_bt == int(Zone.EXHAUST)) & in_combat_b.unsqueeze(1)
            is_choice_bt = c_act_bt & (c_zone_bt == int(Zone.CHOICE)) & in_combat_b.unsqueeze(1)
            is_hand_play_bt = is_hand_bt & c_can_play_bt

            # Pile economy counts
            is_soul_card_bt = cr[:, :, _R_SOUL]
            is_wither_card_bt = cr[:, :, _R_WITHER]
            is_eth_kw_bt = (c_kw_bt & _KW_ETHEREAL_BIT) != 0

            souls_hand_b = torch.where(is_hand_bt & is_soul_card_bt, c_cnt_bt, 0.0).sum(dim=1)
            souls_draw_b = torch.where(is_draw_bt & is_soul_card_bt, c_cnt_bt, 0.0).sum(dim=1)
            souls_disc_b = torch.where(is_disc_bt & is_soul_card_bt, c_cnt_bt, 0.0).sum(dim=1)
            souls_exh_b = torch.where(is_exh_bt & is_soul_card_bt, c_cnt_bt, 0.0).sum(dim=1)
            souls_total_b = souls_hand_b + souls_draw_b + souls_disc_b + souls_exh_b
            has_soul_storm_b = (
                (is_hand_bt | is_draw_bt | is_disc_bt) & cr[:, :, _R_SOUL_STORM]
            ).any(dim=1).float()
            eth_hand_b = torch.where(is_hand_bt & is_eth_kw_bt, c_cnt_bt, 0.0).sum(dim=1)
            eth_exh_b = torch.where(is_exh_bt & is_eth_kw_bt, c_cnt_bt, 0.0).sum(dim=1)
            has_eth_payoff_hand_b = (is_hand_bt & cr[:, :, _R_ETH_PAYOFF]).any(dim=1).float()
            any_unplayable_energy_b = (
                is_hand_bt & (~c_can_play_bt) & (c_ecost_bt > seat_energy_b.unsqueeze(1)) & (c_ecost_bt >= 0.0)
            ).any(dim=1).float()

            # --- 6. Exact Powered vs Unpowered/Wither Bypass Math (DieForYouPower.cs & Wither.cs) ---
            wither_each_dmg_bt = torch.where(
                c_live_dmg_bt > 0.5, c_live_dmg_bt, next_wither_dmg_b.unsqueeze(1)
            )
            wither_eot_dmg_b = torch.where(
                is_hand_bt & is_wither_card_bt, wither_each_dmg_bt * c_cnt_bt, 0.0
            ).sum(dim=1)
            unpow_inc_b = torch.maximum(tc6_unpow_b, wither_eot_dmg_b) * in_combat_f
            intent_pow_b = e_inc_bt.sum(dim=1)
            pow_inc_b = torch.where(
                intent_pow_b > 0.0, intent_pow_b, (turn_inc_b - unpow_inc_b).clamp_min(0.0)
            ) * in_combat_f

            # Wither/Unpowered hits player Block FIRST and NEVER redirects to Osty; then Powered hits remaining Block -> Osty -> Player
            blk_after_unpow_b = (seat_blk_b - unpow_inc_b).clamp_min(0.0)
            unpow_hp_loss_b = (unpow_inc_b - seat_blk_b).clamp_min(0.0)
            pow_after_blk_b = (pow_inc_b - blk_after_unpow_b).clamp_min(0.0)
            osty_soak_b = torch.minimum(osty_hp_b, pow_after_blk_b)
            osty_excess_b = (pow_after_blk_b - osty_hp_b).clamp_min(0.0)
            hp_loss_keep_osty_b = unpow_hp_loss_b + osty_excess_b
            unpow_hits_player_b = (unpow_hp_loss_b > 0.0).float()

            # --- 7. Enemy Doom / Artifact / Boss Summaries ---
            n_foes_b = is_living_foe_bt.float().sum(dim=1)
            foe_already_doomed_bt = is_living_foe_bt & (e_doom_bt > 0.0) & (e_doom_bt >= cr_hp_bt)
            any_foe_doomed_b = foe_already_doomed_bt.any(dim=1)
            foe_has_art_bt = is_living_foe_bt & (e_art_bt > 0.5)
            n_art_foes_b = foe_has_art_bt.float().sum(dim=1)
            all_foes_art_b = (n_foes_b > 0.5) & (n_art_foes_b >= n_foes_b - 0.5)
            any_foe_art_b = n_art_foes_b > 0.5

            max_foe_doom_b = torch.where(is_living_foe_bt, e_doom_bt, 0.0).amax(dim=1)
            # Minimum Doom needed to push a living non-doomed, non-Artifact enemy to Doom lethal
            can_doom_foe_bt = is_living_foe_bt & (~foe_already_doomed_bt) & (~foe_has_art_bt)
            min_doom_gap_b = torch.where(
                can_doom_foe_bt, (cr_hp_bt - e_doom_bt).clamp_min(1.0), 1e9
            ).amin(dim=1)
            # TimesUp direct lethal check: e_doom >= e_hp + e_blk on any living enemy
            times_up_lethal_b = (
                is_living_foe_bt & (e_doom_bt > 0.0) & (e_doom_bt >= (cr_hp_bt + cr_blk_bt))
            ).any(dim=1).float()

            # Aeonglass WitheringPresence & TestSubject Enrage summaries
            wp_min_b = torch.where(e_has_wp_bt, e_wp_raw_bt, 999.0).amin(dim=1)
            has_wp_b = wp_min_b < 900.0
            wp_is_one_b = (has_wp_b & (wp_min_b <= 1.5)).float()
            wp_prox_b = torch.where(has_wp_b, (7.0 - wp_min_b).clamp(0.0, 6.0) / 6.0, 0.0)
            foe_enrage_sum_b = torch.where(is_living_foe_bt, e_enrage_bt, 0.0).sum(dim=1)

            # --- 8. Per-Card Hand Deltas (Osty Summon / Kill / Sacrifice / Doom / Self-Doom) ---
            req_osty_bt = cs[:, :, _C_REQ_OSTY] > 0.5
            is_sac_bt = cs[:, :, _C_IS_SACRIFICE] > 0.5
            is_bs_bt = cs[:, :, _C_IS_BONESHARDS] > 0.5
            is_killer_bt = is_sac_bt | is_bs_bt
            is_osty_atk_bt = cs[:, :, _C_IS_OSTY_ATK] > 0.5
            is_osty_scaled_bt = cs[:, :, _C_IS_OSTY_SCALED] > 0.5
            is_dirge_bt = cs[:, :, _C_IS_DIRGE_X] > 0.5

            # Immediate Summon amount per hand card (live var fallback to catalog u0/u1; DIRGE * eff_X; SOUL + DevourLife)
            sum_base_bt = torch.where(c_upg_bt, cs[:, :, _C_SUMMON_U1], cs[:, :, _C_SUMMON_U0])
            sum_each_bt = torch.where(c_live_sum_bt > 0.5, c_live_sum_bt, sum_base_bt)
            card_sum_amt_bt = torch.where(
                is_dirge_bt, sum_each_bt * eff_x_b.unsqueeze(1), sum_each_bt
            )
            # Playing SOUL with DevourLifePower active immediately summons DevourLife stacks!
            card_sum_amt_bt = card_sum_amt_bt + torch.where(
                is_soul_card_bt, p_devour_life_b.unsqueeze(1), 0.0
            )
            # Spur also heals Osty by min(5/7, osty_missing)
            spur_heal_bt = torch.where(
                cs[:, :, _C_SPUR_HEAL_U0] > 0.5,
                torch.minimum(
                    cs[:, :, _C_SPUR_HEAL_U0] + torch.where(c_upg_bt, 2.0, 0.0),
                    osty_missing_b.unsqueeze(1),
                ),
                0.0,
            )
            is_imm_summon_bt = card_sum_amt_bt > 0.5

            # Exact Block gained by Sacrifice (3 * Osty.MaxHp) and BoneShards (9/12) when Osty is alive
            osty_alive_bt = osty_alive_b.unsqueeze(1)
            sac_blk_fallback_bt = 3.0 * osty_maxhp_b.unsqueeze(1)
            bs_blk_fallback_bt = torch.where(c_upg_bt, 12.0, 9.0)
            kill_blk_gain_bt = torch.where(
                is_sac_bt,
                torch.where(c_live_blk_bt > 0.5, c_live_blk_bt, sac_blk_fallback_bt),
                torch.where(
                    is_bs_bt,
                    torch.where(c_live_blk_bt > 0.5, c_live_blk_bt, bs_blk_fallback_bt),
                    0.0,
                ),
            ) * osty_alive_bt

            # Exact causal EHP saved if killing Osty (hp_loss_keep_osty - hp_loss_kill_osty)
            hp_loss_kill_bt = (
                unpow_inc_b.unsqueeze(1) + pow_inc_b.unsqueeze(1) - (seat_blk_b.unsqueeze(1) + kill_blk_gain_bt)
            ).clamp_min(0.0)
            kill_net_ehp_bt = (hp_loss_keep_osty_b.unsqueeze(1) - hp_loss_kill_bt) * (
                is_killer_bt.float() * osty_alive_bt
            )
            kill_net_ehp_norm_bt = (kill_net_ehp_bt / seat_hp_safe_b.unsqueeze(1)).clamp(-2.0, 2.0)

            # Block covering direct unpowered/Wither HP leak (Osty-killers, regular block cards, + Shroud on Doom)
            shroud_blk_bt = torch.where(
                (~all_foes_art_b.unsqueeze(1)) & (p_shroud_b.unsqueeze(1) > 0.5),
                p_shroud_b.unsqueeze(1),
                0.0,
            )

            # Hand-level sequencing summaries
            n_play_hand_b = is_hand_play_bt.float().sum(dim=1)
            n_play_osty_atk_b = (is_hand_play_bt & is_osty_atk_bt).float().sum(dim=1)
            has_play_sac_b = (is_hand_play_bt & is_sac_bt).any(dim=1).float()
            has_play_bs_b = (is_hand_play_bt & is_bs_bt).any(dim=1).float()
            has_play_killer_b = ((has_play_sac_b + has_play_bs_b) > 0.5).float()
            has_play_osty_scaled_b = (is_hand_play_bt & is_osty_scaled_bt).any(dim=1).float()

            # Per-card Doom added (including BlightStrike, NoEscape, Oblivion, ReaperForm)
            doom_base_bt = torch.where(c_upg_bt, cs[:, :, _C_DOOM_U1], cs[:, :, _C_DOOM_U0])
            is_no_escape_bt = cr[:, :, _R_NO_ESCAPE]
            is_oblivion_bt = cr[:, :, _R_OBLIVION]
            is_blight_bt = cr[:, :, _R_BLIGHT_STRIKE]
            is_end_of_days_bt = cr[:, :, _R_END_OF_DAYS]
            is_deaths_door_bt = cr[:, :, _R_DEATHS_DOOR]
            is_times_up_bt = cr[:, :, _R_TIMES_UP]
            is_neurosurge_bt = cr[:, :, _R_NEUROSURGE]

            no_esc_est_bt = doom_base_bt + 5.0 * torch.floor(max_foe_doom_b.unsqueeze(1) / 10.0)
            obliv_est_bt = doom_base_bt * (n_play_hand_b.unsqueeze(1) - 1.0).clamp_min(1.0)
            blight_est_bt = torch.where(c_live_dmg_bt > 0.5, c_live_dmg_bt, torch.where(c_upg_bt, 10.0, 8.0))
            reaper_est_bt = torch.where(
                (cs[:, :, _C_IS_ATTACK] > 0.5) & (p_reaper_form_b.unsqueeze(1) > 0.5),
                c_live_dmg_bt * p_reaper_form_b.unsqueeze(1),
                0.0,
            )
            card_doom_bt = torch.where(
                is_no_escape_bt,
                torch.where(c_live_doom_bt > 0.5, c_live_doom_bt, no_esc_est_bt),
                torch.where(
                    is_oblivion_bt,
                    obliv_est_bt,
                    torch.where(
                        is_blight_bt,
                        blight_est_bt,
                        torch.where(c_live_doom_bt > 0.5, c_live_doom_bt, doom_base_bt),
                    ),
                ),
            ) + reaper_est_bt
            # Shroud power grants Block whenever Doom is applied; hand Doom summary for creature & sequencing
            is_doom_applier_bt = card_doom_bt > 0.5
            any_blk_gain_bt = torch.where(
                is_killer_bt, kill_blk_gain_bt, c_live_blk_bt
            ) + torch.where(is_doom_applier_bt, shroud_blk_bt, 0.0)
            covers_unpow_bt = torch.where(
                unpow_hp_loss_b.unsqueeze(1) > 0.0,
                (torch.minimum(any_blk_gain_bt, unpow_hp_loss_b.unsqueeze(1)) / unpow_hp_loss_b.unsqueeze(1).clamp_min(1.0)).clamp(0.0, 1.0),
                0.0,
            )
            has_play_doom_b = (is_hand_play_bt & is_doom_applier_bt).any(dim=1).float()
            max_play_doom_b = torch.where(is_hand_play_bt, card_doom_bt, 0.0).amax(dim=1)
            has_unarmed_dd_b = (is_hand_play_bt & is_deaths_door_bt & (~c_glow_gold_bt)).any(dim=1).float()
            has_play_times_up_b = (is_hand_play_bt & is_times_up_bt).any(dim=1).float()

            # Push enemy to Doom lethal
            push_doom_lethal_bt = (
                (is_doom_applier_bt & (card_doom_bt >= min_doom_gap_b.unsqueeze(1)))
                | (is_end_of_days_bt & any_foe_doomed_b.unsqueeze(1))
                | (is_times_up_bt & (times_up_lethal_b.unsqueeze(1) > 0.5))
            ).float()
            doom_art_block_bt = torch.where(
                is_doom_applier_bt,
                torch.where(all_foes_art_b.unsqueeze(1), 1.0, torch.where(any_foe_art_b.unsqueeze(1), 0.5, 0.0)),
                0.0,
            )
            doom_dd_seq_bt = torch.where(
                is_doom_applier_bt & (has_unarmed_dd_b.unsqueeze(1) > 0.5) & (~all_foes_art_b.unsqueeze(1)),
                1.0,
                torch.where(
                    is_deaths_door_bt & (~c_glow_gold_bt) & (has_play_doom_b.unsqueeze(1) > 0.5),
                    -1.0,
                    torch.where(is_deaths_door_bt & c_glow_gold_bt, 0.5, 0.0),
                ),
            )
            doom_tu_seq_bt = torch.where(
                is_doom_applier_bt & (has_play_times_up_b.unsqueeze(1) > 0.5) & (~all_foes_art_b.unsqueeze(1)),
                1.0,
                torch.where(is_times_up_bt & (has_play_doom_b.unsqueeze(1) > 0.5), -1.0, 0.0),
            )

            # Self-Doom countdown (NeurosurgePower applies DoomPower to player each turn; Artifact blocks debuff!)
            p_doom_ratio_b = (p_doom_b / seat_hp_safe_b).clamp(0.0, 2.0)
            p_doom_margin_b = (seat_hp_b - p_doom_b).clamp_min(0.0)
            turns_to_self_doom_b = torch.where(
                p_neurosurge_b > 0.5,
                (p_doom_margin_b / p_neurosurge_b.clamp_min(1.0)) + p_artifact_b,
                torch.where((p_doom_b > 0.5) & (p_doom_b >= seat_hp_b), 0.0, 99.0),
            )
            self_doom_urgency_b = torch.where(
                (p_neurosurge_b > 0.5) | (p_doom_b > 0.5),
                (1.0 / turns_to_self_doom_b.clamp_min(1.0)).clamp(0.0, 1.0),
                0.0,
            )
            # Neurosurge card: Artifact >= 1 blocks NeurosurgePower completely (-0.5 = FREE +3/+4E Draw 2!),
            # otherwise positive risk proportional to projected 3-turn self-Doom / HP.
            neuro_proj_risk_b = ((p_doom_b + 3.0 * (p_neurosurge_b + 3.0)) / seat_hp_safe_b).clamp(0.0, 2.0)
            card_self_doom_bt = torch.where(
                is_neurosurge_bt,
                torch.where(p_artifact_b.unsqueeze(1) > 0.5, -0.5, neuro_proj_risk_b.unsqueeze(1)),
                0.0,
            )

            # Soul / Ethereal / Utility / Boss Anti-Spam per-card features
            soul_syn_bt = torch.where(
                is_soul_card_bt,
                ((1.0 + p_haunt_b.unsqueeze(1) / 7.0 + p_devour_life_b.unsqueeze(1) + has_soul_storm_b.unsqueeze(1)) * 0.5).clamp(0.0, 2.0),
                torch.where(
                    cr[:, :, _R_SOUL_STORM],
                    torch.where(
                        souls_hand_b.unsqueeze(1) > 0.5,
                        -0.5,
                        ((souls_exh_b.unsqueeze(1) + souls_hand_b.unsqueeze(1)) / 5.0).clamp(0.0, 2.0),
                    ),
                    torch.where(
                        cr[:, :, _R_SOUL_GEN],
                        (((p_haunt_b > 0.5).float() + (p_devour_life_b > 0.5).float() + has_soul_storm_b).unsqueeze(1) * 0.5).clamp(0.0, 2.0),
                        0.0,
                    ),
                ),
            )
            eth_syn_bt = torch.where(
                cr[:, :, _R_ETH_PAYOFF],
                ((eth_exh_b.unsqueeze(1) + eth_hand_b.unsqueeze(1)) / 6.0).clamp(0.0, 2.0),
                torch.where(
                    is_eth_kw_bt & (has_eth_payoff_hand_b.unsqueeze(1) > 0.5),
                    0.75,
                    torch.where(
                        cr[:, :, _R_WISP_SCOURGE_UNDEATH],
                        torch.where(any_unplayable_energy_b.unsqueeze(1) > 0.5, 1.0, 0.4),
                        0.0,
                    ),
                ),
            )
            # Signed Osty-hp delta per hand card (+summon/+heal, -osty_hp for Sacrifice/BoneShards)
            osty_hp_delta_bt = torch.where(
                is_killer_bt,
                -osty_hp_b.unsqueeze(1),
                card_sum_amt_bt + spur_heal_bt,
            )
            # Signed play_osty_atk_before_kill: +1 on playable OstyAttack when killer in hand; -1 on killer when OstyAtk in hand
            osty_atk_order_bt = torch.where(
                is_osty_atk_bt & (osty_alive_bt > 0.5) & (has_play_killer_b.unsqueeze(1) > 0.5),
                1.0,
                torch.where(
                    is_killer_bt & (osty_alive_bt > 0.5) & (n_play_osty_atk_b.unsqueeze(1) > 0.5),
                    -1.0,
                    0.0,
                ),
            )

            # Broadcast sample scalars to (B, T)
            osty_hp_sym_bt = _symlog(osty_hp_b).unsqueeze(1).expand(B, T)
            osty_maxhp_sym_bt = _symlog(osty_maxhp_b).unsqueeze(1).expand(B, T)
            pow_inc_sym_bt = _symlog(pow_inc_b).unsqueeze(1).expand(B, T)
            unpow_inc_sym_bt = _symlog(unpow_inc_b).unsqueeze(1).expand(B, T)
            osty_exc_sym_bt = _symlog(osty_excess_b).unsqueeze(1).expand(B, T)
            unpow_hits_bt = unpow_hits_player_b.unsqueeze(1).expand(B, T)
            unpow_def_frac_bt = (unpow_hp_loss_b / seat_hp_safe_b).clamp(0.0, 2.0).unsqueeze(1).expand(B, T)
            p_doom_ratio_bt = p_doom_ratio_b.unsqueeze(1).expand(B, T)
            self_doom_urg_bt = self_doom_urgency_b.unsqueeze(1).expand(B, T)
            souls_tot_sym_bt = _symlog(souls_total_b).unsqueeze(1).expand(B, T)

            play_f_bt = c_can_play_bt.float()
            wp1_cost_bt = wp_is_one_b.unsqueeze(1) * (next_wither_dmg_b / 12.0).clamp(0.0, 2.0).unsqueeze(1) * play_f_bt
            wp_prox_bt = wp_prox_b.unsqueeze(1) * play_f_bt
            enrage_skill_bt = (foe_enrage_sum_b / 4.0).clamp(0.0, 2.0).unsqueeze(1) * cs[:, :, _C_IS_SKILL] * play_f_bt

            # --- 9. Stack Zone.HAND Features (B, T, 34) ---
            hand_f_bt = is_hand_bt.float()
            hand_feats_bt = (
                torch.stack(
                    [
                        osty_alive_bt.expand(B, T),                                                   # 0
                        osty_hp_sym_bt,                                                               # 1
                        osty_maxhp_sym_bt,                                                            # 2
                        pow_inc_sym_bt,                                                               # 3
                        unpow_inc_sym_bt,                                                             # 4
                        osty_exc_sym_bt,                                                              # 5
                        unpow_hits_bt,                                                                # 6
                        unpow_def_frac_bt,                                                            # 7
                        req_osty_bt.float(),                                                          # 8
                        (req_osty_bt & (osty_alive_bt < 0.5)).float(),                                # 9
                        (is_killer_bt & (osty_alive_bt > 0.5)).float(),                               # 10
                        _symlog(osty_hp_delta_bt),                                                    # 11
                        _symlog(kill_blk_gain_bt),                                                    # 12
                        kill_net_ehp_norm_bt,                                                         # 13
                        covers_unpow_bt,                                                              # 14
                        (is_bs_bt & (osty_alive_bt > 0.5) & (kill_net_ehp_bt < -0.5)).float(),        # 15
                        (is_imm_summon_bt & (osty_alive_bt < 0.5) & ((n_play_osty_atk_b + has_play_killer_b).unsqueeze(1) > 0.5)).float(),  # 16
                        (is_imm_summon_bt.float() * has_play_sac_b.unsqueeze(1) * (3.0 * card_sum_amt_bt / 30.0).clamp(0.0, 2.0)),          # 17
                        (is_imm_summon_bt & (has_play_osty_scaled_b.unsqueeze(1) > 0.5)).float(),     # 18
                        osty_atk_order_bt,                                                            # 19
                        _symlog(card_doom_bt),                                                        # 20
                        push_doom_lethal_bt,                                                          # 21
                        doom_art_block_bt,                                                            # 22
                        doom_dd_seq_bt,                                                               # 23
                        doom_tu_seq_bt,                                                               # 24
                        p_doom_ratio_bt,                                                              # 25
                        self_doom_urg_bt,                                                             # 26
                        card_self_doom_bt,                                                            # 27
                        soul_syn_bt,                                                                  # 28
                        eth_syn_bt,                                                                   # 29
                        souls_tot_sym_bt,                                                             # 30
                        wp1_cost_bt,                                                                  # 31
                        wp_prox_bt,                                                                   # 32
                        enrage_skill_bt,                                                              # 33
                    ],
                    dim=-1,
                )
                * hand_f_bt.unsqueeze(-1)
            )

            # --- 10. Stack Ent.CREATURE Features (B, T, 16) ---
            cre_target_bt = (is_osty_pet_bt | is_living_foe_bt) & in_combat_b.unsqueeze(1)
            osty_f_bt = is_osty_pet_bt.float()
            foe_f_bt = is_living_foe_bt.float()
            osty_alive_signed_bt = torch.where(is_osty_alive_tok_bt, 1.0, torch.where(is_osty_pet_bt, -1.0, 0.0))
            osty_hp_frac_bt = (cr_hp_bt / cr_maxhp_bt.clamp_min(1.0)).clamp(0.0, 1.0) * is_osty_alive_tok_bt.float()
            osty_sac_pot_bt = _symlog(3.0 * cr_maxhp_bt) * is_osty_alive_tok_bt.float()
            osty_soak_ratio_bt = (
                (osty_soak_b / pow_inc_b.clamp_min(1.0)).clamp(0.0, 1.0).unsqueeze(1) * is_osty_alive_tok_bt.float()
            )
            osty_unpow_warn_bt = unpow_hits_bt * is_osty_alive_tok_bt.float()

            foe_doom_gap_ratio_bt = torch.where(
                is_living_foe_bt & (e_doom_bt > 0.0),
                ((cr_hp_bt - e_doom_bt) / cr_hp_bt.clamp_min(1.0)).clamp(-1.0, 1.0),
                foe_f_bt,
            )
            foe_doomed_atks_bt = (foe_already_doomed_bt & (e_inc_bt > 0.0)).float()
            foe_art_norm_bt = (e_art_bt / 3.0).clamp(0.0, 2.0) * foe_f_bt
            foe_hand_doom_lethal_bt = (
                (is_living_foe_bt & (~foe_already_doomed_bt) & (~foe_has_art_bt) & (e_doom_bt + max_play_doom_b.unsqueeze(1) >= cr_hp_bt))
                | fc6_doom_lethal_bt
            ).float() * foe_f_bt
            foe_enr_or_wp_bt = torch.where(
                e_enrage_bt > 0.5,
                (e_enrage_bt / 4.0).clamp(0.0, 2.0),
                torch.where(e_has_wp_bt, -((7.0 - e_wp_left_bt).clamp(0.0, 6.0) / 6.0), 0.0),
            ) * foe_f_bt
            foe_sic_obliv_bt = torch.where(
                e_sic_em_bt > 0.5, 1.0, torch.where(e_oblivion_bt > 0.5, 0.5, 0.0)
            ) * foe_f_bt

            cre_feats_bt = (
                torch.stack(
                    [
                        osty_f_bt,                                      # 0
                        osty_alive_signed_bt,                           # 1
                        osty_hp_frac_bt,                                # 2
                        osty_sac_pot_bt,                                # 3
                        osty_soak_ratio_bt,                             # 4
                        osty_unpow_warn_bt,                             # 5
                        _symlog(e_doom_bt) * foe_f_bt,                  # 6
                        foe_doom_gap_ratio_bt,                          # 7
                        foe_already_doomed_bt.float(),                  # 8
                        foe_doomed_atks_bt,                             # 9
                        foe_art_norm_bt,                                # 10
                        foe_hand_doom_lethal_bt,                        # 11
                        is_queen_bt.float(),                            # 12
                        is_amalgam_enrages_bt.float(),                  # 13
                        foe_enr_or_wp_bt,                               # 14
                        foe_sic_obliv_bt,                               # 15
                    ],
                    dim=-1,
                )
                * cre_target_bt.float().unsqueeze(-1)
            )

            # --- 11. Stack Combat Zone.CHOICE (CARD_SELECT) Features (B, T, 14) ---
            ch_wither_bt = is_wither_card_bt.float()
            ch_stat_curse_bt = cs[:, :, _C_IS_STATUS_CURSE]
            ch_unplay_bt = (((c_kw_bt & _KW_UNPLAYABLE_BIT) != 0) | (c_ecost_bt < 0.0)).float()
            ch_soul_bt = is_soul_card_bt.float()
            ch_summon_bt = (sum_base_bt > 0.5).float()
            ch_osty_atk_sac_bt = torch.where(req_osty_bt, torch.where(osty_alive_bt > 0.5, 1.0, 0.5), 0.0)
            ch_doom_bt = ((doom_base_bt > 0.5) | is_blight_bt | is_deaths_door_bt | is_times_up_bt).float()
            ch_basic_bt = cs[:, :, _C_IS_BASIC]
            ch_eth_bt = is_eth_kw_bt.float()
            ch_high_keep_bt = cs[:, :, _C_IS_HIGH_KEEP]
            pr_rem_bt = prompt_rem_b.unsqueeze(1).expand(B, T)
            pr_ret_bt = prompt_ret_b.unsqueeze(1).expand(B, T)
            ch_good_rem_bt = pr_rem_bt * torch.maximum(
                torch.maximum(ch_wither_bt, ch_stat_curse_bt), 0.7 * ch_basic_bt
            )
            ch_good_ret_bt = (
                pr_ret_bt
                * (1.0 - ch_stat_curse_bt)
                * torch.maximum(
                    torch.maximum(ch_soul_bt, ch_high_keep_bt),
                    ch_summon_bt * (1.0 - osty_alive_bt),
                )
            )
            choice_feats_bt = (
                torch.stack(
                    [
                        ch_wither_bt,         # 0
                        ch_stat_curse_bt,     # 1
                        ch_unplay_bt,         # 2
                        ch_soul_bt,           # 3
                        ch_summon_bt,         # 4
                        ch_osty_atk_sac_bt,   # 5
                        ch_doom_bt,           # 6
                        ch_basic_bt,          # 7
                        ch_eth_bt,            # 8
                        ch_high_keep_bt,      # 9
                        pr_rem_bt,            # 10
                        pr_ret_bt,            # 11
                        ch_good_rem_bt,       # 12
                        ch_good_ret_bt,       # 13
                    ],
                    dim=-1,
                )
                * is_choice_bt.float().unsqueeze(-1)
            )

            # Active token masks (strictly zero when no signal fires or out of combat)
            hand_mask = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            cre_mask = (cre_target_bt & (cre_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            choice_mask = (is_choice_bt & (choice_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)

            hand_feats = hand_feats_bt.reshape(BT, NECRO_HAND_NUMS).to(dtype)
            cre_feats = cre_feats_bt.reshape(BT, NECRO_CRE_NUMS).to(dtype)
            choice_feats = choice_feats_bt.reshape(BT, NECRO_CHOICE_NUMS).to(dtype)

        return hand_feats, hand_mask, cre_feats, cre_mask, choice_feats, choice_mask

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        kid_types: Tensor | None,
        kid_raw: Tensor | None,
        kid_owner: Tensor,
        var_types: Tensor | None,
        var_raw: Tensor | None,
        var_owner: Tensor,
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
        """Apply zero-init Necrobinder control residuals onto ``P_tok`` (``(BT, d)``)."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            hand_f, hand_m, cre_f, cre_m, choice_f, choice_m = pre_feats
        else:
            Nk = kid_owner.shape[0]
            Nv = var_owner.shape[0]
            need_full = (
                tok_types is None
                or tok_raw is None
                or (Nk > 0 and (kid_types is None or kid_raw is None))
                or (Nv > 0 and (var_types is None or var_raw is None))
            )
            if need_full:
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types = full_types[:BT]
                tok_raw = full_raw[:BT]
                k0 = BT
                v0 = BT + Nk
                a0 = v0 + Nv
                kid_types = full_types[k0:v0]
                kid_raw = full_raw[k0:v0]
                var_types = full_types[v0:a0]
                var_raw = full_raw[v0:a0]
            hand_f, hand_m, cre_f, cre_m, choice_f, choice_m = self.extract_features(
                tok_types,
                tok_raw,
                kid_types,
                kid_raw,
                kid_owner,
                var_types,
                var_raw,
                var_owner,
                T,
                BT,
                B,
                dtype,
                tok_owner=tok_owner,
            )

        out_dtype = P_tok.dtype
        h_hand = F.gelu(self.hand_in(self.hand_ln(hand_f)), approximate="tanh")
        d_hand = self.hand_out(h_hand).to(out_dtype) * hand_m.to(out_dtype).unsqueeze(-1)

        h_cre = F.gelu(self.cre_in(self.cre_ln(cre_f)), approximate="tanh")
        d_cre = self.cre_out(h_cre).to(out_dtype) * cre_m.to(out_dtype).unsqueeze(-1)

        h_choice = F.gelu(self.choice_in(self.choice_ln(choice_f)), approximate="tanh")
        d_choice = self.choice_out(h_choice).to(out_dtype) * choice_m.to(out_dtype).unsqueeze(-1)

        return P_tok + d_hand + d_cre + d_choice
