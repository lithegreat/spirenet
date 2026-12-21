"""Zero-initialized Regent Control v2 pure-Python causal tactical module (``model.regent_control_v2``).

Cleanly stacked on top of ``RegentControlV1`` using the battle-tested zero-init 2-layer MLP residual
pattern (``LayerNorm(no-affine) -> Linear(F, H) -> GELU(tanh) -> zero-init Linear(H, d_model, bias=False)``)
across 4 compact token branches directly onto ``P_tok`` (~76.6k params at ``d_model=384``; zero C#
rebuilds, zero schema/tokenizer changes, exact ``0.0`` Step-0 forward parity on CPU & CUDA in
``fp32`` & ``bf16``; ``_c_regent_ctrl2`` kept EAGER in ``CompiledSpireNet`` to guarantee zero Triton
overflows while preserving full compiled speed of ``_run_calc56`` & ``regent_control_v1``):

1. **Branch 1 — Acting-Seat Combat ``Zone.HAND`` ``Ent.CARD`` (20 dims -> 64 -> ``d_model``)**:
   - *Per-card ``Tainted`` net-block / suicide guard* (``InfestedPrism`` ``VitalSparkPower`` +
     ``TaintedPower``): inspects ``CardCol.AFFLICTION_ID == TAINTED``, compares live card Block vs
     ``tainted_stack * total_incoming_hits``, separating net-positive vs net-negative & lethal-suicide
     Skills (dims 0..2).
   - *Per-card ``Bound`` (``ChainsOfBindingPower``) value rank*: scores all playable ``BOUND`` cards
     in hand and assigns signed ``[-1, +1]`` lockout rank so basic ``Strike``/``Defend`` does not
     lock out ``SovereignBlade``/``Comet``/``ShiningStrike``/``CollisionCourse``/``MindBlast`` (dims 3..4).
   - *Card-differentiated ``Aeonglass`` ``WitheringPresence == 1`` + special traps*: separates
     lifesaving Block/lethal/scaling from Wither-spawning fillers (with exact EOT lethal check
     including ``DisintegrationPower`` + hand statuses), flags ``CONVERGENCE``/``EQUILIBRIUM``
     retaining ``WITHER`` in hand, flags ``OFFERING`` (and any self-HP-loss card) self-lethal at
     ``hp_loss >= cur_hp``, and boosts safe ``0E THE_GAMBIT`` full-block saves (dims 5..9).
   - *``TestSubject`` P3 ``Intangible`` big-Attack / high-Star hold + P1 ``Enrage`` Skill guard*:
     holds ``COMET``/``SOVEREIGN_BLADE``/``HEGEMONY``/big Attacks into ``INTANGIBLE_POWER``, and
     differentiates 0-Block Enrage-feeding Skills from lifesaving Block Skills (dims 10..11).
   - *``WaterfallGiant`` ``AboutToBlow`` (``999M HP`` / ``STEAM_ERUPTION_POWER``) unkillable-attack
     guard + ``CRASH_LANDING`` + ``EQUILIBRIUM`` 10-card ``Debris`` hand-lock hazard* (dims 12..14).
   - *``Sandpit >= 3`` ``FRANTIC_ESCAPE`` over-play penalty* (``TheInsatiable`` ``SandpitPower``:
     urgent at ``<= 1``, over-play penalty at ``>= 3``) (dims 15..16).
   - *``SovereignBlade`` ordering guard* (extends RC1 to include affordable in-hand ``STR`` / ``VULN``
     buff cards alongside ``Forge``/``Conqueror``/``Parry``/``SeekingEdge``/``SwordSage``) +
     ``Disintegration`` EOT block urgency (dims 17..19).

2. **Branch 2 — Combat Living Hittable Enemy ``Ent.CREATURE`` (12 dims -> 48 -> ``d_model``)**:
   - *Direct ``Queen`` vs ``TorchHeadAmalgam`` (``MinionPower``) target contrast* (+1.5 Queen vs
     -1.5 Amalgam/Minion + wasted HP / EnragedState hazard) (dims 0..1).
   - *``Crusher + Rocket`` ``CrabRagePower`` HP-parity guard*: signed HP-balance target guidance and
     explicit hazard against killing one partner while the survivor is still healthy (dims 2..3).
   - *``PhrogParasite`` ``InfestedPower`` kill-cancels-attack beacon* (``StartStunned=true``: killing
     attacking low-HP ``InfestedPower`` enemy immediately cancels its lethal multi-hit) (dims 4..5).
   - *Boss/elite mechanic owner tags*: ``TestSubject`` P1 ``Enrage`` & P3 ``Intangible``,
     ``WaterfallGiant`` ``AboutToBlow`` (``HP >= 1e8``) & ``SteamEruptionPower``, ``KnowledgeDemon``
     ``Disintegration``, and ``InfestedPrism`` ``VitalSpark`` retaliation threat (dims 6..11).

3. **Branch 3 — Acting-Seat Combat Usable ``Ent.POTION`` (10 dims -> 40 -> ``d_model``)**:
   - Explicitly excludes passive ``FAIRY_IN_A_BOTTLE``.
   - Computes exact **true total EOT threat** = ``incoming_atk + hand_eot_status_dmg + DisintegrationPower``
     (including ``Regret``, ``Wither``, ``Burn``, ``Infection``, ``Decay``, ``Toxic``, ``BadLuck``,
     ``Beckon``) so block, survival, heal, lethal-kill, extra-turn (``AMBERGRIS``), and draw/energy/
     card-gen lifeline potions explicitly see true total EOT lethal (closes ``KnowledgeDemon`` ``p@d``).

4. **Branch 4 — ``Kind.REST`` ``Ent.OPTION`` & ``KnowledgeDemon`` ``Zone.CHOICE`` (10 dims -> 40 -> ``d_model``)**:
   - *Disjoint Slice A (``Kind.REST`` unlocked ``Ent.OPTION``, dims 0..4)*: low-HP ``KINDLE``
     (``PumpkinCandle``) / ``SMITH`` vs ``HEAL`` guard (``hp_ratio < 0.50``, amplified within ``<= 3``
     floors of Act Boss ``{14..16, 31..34, 45..47}``).
   - *Disjoint Slice B (``KnowledgeDemon`` ``Zone.CHOICE`` ``Ent.CARD``, dims 5..9)*: strongly
     penalizes picking ``DISINTEGRATION`` vs ``MIND_ROT`` (and ``WASTE_AWAY``), amplified on R1 or
     when ``DisintegrationPower`` stacks are already present or HP is low.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO Python loops over ``B``/``T``,
ZERO ``F.pad(..., T-1)``, ZERO hardcoded raw vocab IDs) and return ONLY ``(BT, F)`` / ``(BT,)``
tensors so forward/backward execute identically across CPU/CUDA, eager, and ``CompiledSpireNet``.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CostFlag,
    CreatureCol,
    CreatureKind,
    FoeCol,
    G,
    HandFlag,
    IntentCol,
    ItemZone,
    Kind,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionCol,
    PotionFlag,
    PowerCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    TurnCol,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import Ent, TokenLayout
from .vocab import Catalog, Vocab

REGENT_CONTROL_V2_INIT_SEED = 0x52454732  # "REG2"
REGENT_V2_HAND_NUMS = 20
REGENT_V2_HAND_HIDDEN = 64
REGENT_V2_CR_NUMS = 12
REGENT_V2_CR_HIDDEN = 48
REGENT_V2_POT_NUMS = 10
REGENT_V2_POT_HIDDEN = 40
REGENT_V2_OPT_CHOICE_NUMS = 10
REGENT_V2_OPT_CHOICE_HIDDEN = 40
_RC2_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on non-matching rows)

# Verified STS2 v0.114.0 cards that call ForgeCmd.Forge in OnPlay.
_IMMEDIATE_FORGE_DEFAULTS: Mapping[str, tuple[float, float]] = {
    "BEAT_INTO_SHAPE": (5.0, 7.0),
    "BIG_BANG": (5.0, 5.0),
    "BULWARK": (10.0, 13.0),
    "CONQUEROR": (3.0, 5.0),
    "REFINE_BLADE": (8.0, 12.0),
    "SEEKING_EDGE": (7.0, 11.0),
    "SPOILS_OF_BATTLE": (6.0, 9.0),
    "SUMMON_FORTH": (8.0, 11.0),
    "THE_SMITH": (30.0, 40.0),
    "WROUGHT_IN_WAR": (7.0, 9.0),
}

# Verified STS2 v0.114.0 immediate Star-generating cards.
_IMMEDIATE_STAR_GEN_DEFAULTS: Mapping[str, tuple[float, float]] = {
    "BIG_BANG": (1.0, 1.0),
    "GATHER_LIGHT": (1.0, 1.0),
    "GLOW": (1.0, 2.0),
    "HIDDEN_CACHE": (1.0, 1.0),
    "ROYAL_GAMBLE": (9.0, 9.0),
    "SHINING_STRIKE": (2.0, 2.0),
    "SOLAR_STRIKE": (1.0, 2.0),
    "VENERATE": (2.0, 3.0),
}

# Immediate energy-generating cards (for remaining-energy checks before SovereignBlade).
_IMMEDIATE_ENERGY_GAIN_DEFAULTS: Mapping[str, tuple[float, float]] = {
    "ALIGNMENT": (2.0, 3.0),
    "BIG_BANG": (1.0, 1.0),
    "LUMINESCE": (2.0, 3.0),
    "OFFERING": (2.0, 2.0),
    "BLOODLETTING": (2.0, 3.0),
}

# Verified EOT in-hand damage Status/Curse defaults (u0, u1). REGRET uses hand_count.
_EOT_STATUS_DMG_DEFAULTS: Mapping[str, tuple[float, float]] = {
    "WITHER": (3.0, 3.0),
    "BURN": (2.0, 4.0),
    "INFECTION": (3.0, 3.0),
    "DECAY": (2.0, 2.0),
    "TOXIC": (5.0, 5.0),
    "BAD_LUCK": (13.0, 13.0),
    "BECKON": (6.0, 6.0),
}

# Verified self-HP-loss on-play cards (excluding Status/Curse EOT cards like BAD_LUCK/BECKON).
_SELF_HP_LOSS_DEFAULTS: Mapping[str, tuple[float, float]] = {
    "OFFERING": (6.0, 6.0),
    "BLOODLETTING": (3.0, 3.0),
    "HEMOKINESIS": (2.0, 2.0),
    "HAUNT": (7.0, 7.0),
    "THE_HANGED_MAN": (6.0, 6.0),
    "BLOOD_WALL": (2.0, 2.0),
    "BRAND": (1.0, 1.0),
    "BREAKTHROUGH": (1.0, 1.0),
    "DEMONIC_SHIELD": (1.0, 1.0),
}

# Strength-granting cards relevant to Regent/Colorless/Event SovereignBlade ordering.
_STR_BUFF_NAMES: frozenset[str] = frozenset({
    "RESONANCE",
    "COORDINATE",
    "FEEDING_FRENZY",
    "PROWESS",
    "STRENGTH",
    "INFLAME",
    "FLEX",
    "LIMIT_BREAK",
    "SPOT_WEAKNESS",
    "DEMON_FORM",
    "ARSENAL",
})

# Vulnerable-applying cards relevant to SovereignBlade ordering.
_VULN_APPLY_NAMES: frozenset[str] = frozenset({
    "KNOW_THY_PLACE",
    "FALLING_STAR",
    "GAMMA_BLAST",
    "METEOR_SHOWER",
    "COMET",
    "TAUNT",
    "BASH",
    "SQUASH",
    "TERROR",
    "SHOCKWAVE",
    "TRIP",
    "UPPERCUT",
})

# Static potion categories (names verified against v0.114.0 catalog.json; FAIRY_IN_A_BOTTLE excluded).
_POT_BLOCK_OR_SURV: frozenset[str] = frozenset({
    "BLOCK_POTION",
    "SHIP_IN_A_BOTTLE",
    "FORTIFIER",
    "HEART_OF_IRON",
    "GHOST_IN_A_JAR",
    "LUCKY_TONIC",
    "WEAK_POTION",
    "POTION_OF_BINDING",
    "SHACKLING_POTION",
    "BEETLE_JUICE",
    "DEXTERITY_POTION",
    "SPEED_POTION",
    "BLOOD_POTION",
    "AMBERGRIS",
    "REGEN_POTION",
    "FRUIT_JUICE",
    "FYSH_OIL",
})
_POT_DIRECT_DMG: frozenset[str] = frozenset({
    "FIRE_POTION",
    "EXPLOSIVE_AMPOULE",
    "POTION_SHAPED_ROCK",
    "FOUL_POTION",
})
_POT_EXTRA_TURN: frozenset[str] = frozenset({
    "AMBERGRIS",
})
_POT_DRAW_ENERGY_SEARCH: frozenset[str] = frozenset({
    "SWIFT_POTION",
    "SNECKO_OIL",
    "CLARITY",
    "BOTTLED_POTENTIAL",
    "CURE_ALL",
    "GLOWWATER_POTION",
    "GAMBLERS_BREW",
    "ENERGY_POTION",
    "RADIANT_TINCTURE",
    "STAR_POTION",
    "SKILL_POTION",
    "ATTACK_POTION",
    "COLORLESS_POTION",
    "POWER_POTION",
    "LIQUID_MEMORIES",
    "DROPLET_OF_PRECOGNITION",
    "DISTILLED_CHAOS",
    "ENTROPIC_BREW",
    "TOUCH_OF_INSANITY",
    "DUPLICATOR",
    "KINGS_COURAGE",
    "STRENGTH_POTION",
    "FLEX_POTION",
    "VULNERABLE_POTION",
    "GIGANTIFICATION_POTION",
    "OROBIC_ACID",
    "COSMIC_CONCOCTION",
    "BLESSING_OF_THE_FORGE",
    "CUNNING_POTION",
    "BONE_BREW",
})

# Static potion table column indices
_SP_BLK_BASE = 0
_SP_HEAL_PCT = 1
_SP_HEAL_FLAT = 2
_SP_DMG_BASE = 3
_SP_IS_FORTIFIER = 4
_SP_IS_BLOCK_OR_SURV = 5
_SP_IS_DMG = 6
_SP_IS_EXTRA_TURN = 7
_SP_IS_DRAW_EN_SEARCH = 8
_SP_IS_FAIRY = 9
_N_STATIC_POTION = 10


def _lookup_id(vocab: Vocab | None, cat: str, *names: str) -> int:
    """Safe vocab ID lookup returning ``-1`` (never matched) when ``vocab`` or all ``names`` are absent."""
    if vocab is None or cat not in vocab.categories:
        return -1
    idx = vocab[cat].index
    for nm in names:
        v = idx.get(nm)
        if v is not None and v > 0:
            return int(v)
    return -1


def _var_base(level_entry: Mapping[str, object] | None, var_name: str, default: float = 0.0) -> float:
    if not isinstance(level_entry, Mapping):
        return default
    vs = level_entry.get("vars")
    if not isinstance(vs, Mapping):
        return default
    rec = vs.get(var_name)
    if isinstance(rec, Mapping) and "base" in rec:
        try:
            return float(rec["base"])
        except (TypeError, ValueError):
            return default
    if isinstance(rec, (int, float)):
        return float(rec)
    return default


def _build_rc2_card_tables(
    catalog: Catalog | None, n_card_rows: int
) -> dict[str, np.ndarray]:
    """Build static per-card lookup tables purely from ``catalog``/``vocab`` (ZERO hardcoded raw IDs)."""
    base_dmg = np.zeros((n_card_rows, 2), dtype=np.float32)
    base_blk = np.zeros((n_card_rows, 2), dtype=np.float32)
    forge_amt = np.zeros((n_card_rows, 2), dtype=np.float32)
    star_gain = np.zeros((n_card_rows, 2), dtype=np.float32)
    energy_gain = np.zeros((n_card_rows, 2), dtype=np.float32)
    self_hp_loss = np.zeros((n_card_rows, 2), dtype=np.float32)
    eot_dmg = np.zeros((n_card_rows, 2), dtype=np.float32)
    is_attack = np.zeros(n_card_rows, dtype=np.bool_)
    is_skill = np.zeros(n_card_rows, dtype=np.bool_)
    is_power = np.zeros(n_card_rows, dtype=np.bool_)
    is_status = np.zeros(n_card_rows, dtype=np.bool_)
    is_curse = np.zeros(n_card_rows, dtype=np.bool_)
    is_basic = np.zeros(n_card_rows, dtype=np.bool_)
    applies_str = np.zeros(n_card_rows, dtype=np.bool_)
    applies_vuln = np.zeros(n_card_rows, dtype=np.bool_)

    if catalog is None or "card" not in catalog.vocab.categories:
        return {
            "base_dmg": base_dmg,
            "base_blk": base_blk,
            "forge_amt": forge_amt,
            "star_gain": star_gain,
            "energy_gain": energy_gain,
            "self_hp_loss": self_hp_loss,
            "eot_dmg": eot_dmg,
            "is_attack": is_attack,
            "is_skill": is_skill,
            "is_power": is_power,
            "is_status": is_status,
            "is_curse": is_curse,
            "is_basic": is_basic,
            "applies_str": applies_str,
            "applies_vuln": applies_vuln,
        }

    vocab = catalog.vocab
    c_entries = vocab["card"].entries
    c_idx = vocab["card"].index
    cat_cards = catalog.entries.get("card", {})

    for cid, levels in cat_cards.items():
        if not (0 < cid < n_card_rows) or not isinstance(levels, list) or not levels:
            continue
        c0 = levels[0]
        if not isinstance(c0, Mapping):
            continue
        c1 = levels[1] if len(levels) > 1 and isinstance(levels[1], Mapping) else c0
        nm = c_entries[cid].upper() if cid < len(c_entries) else ""
        ctype = str(c0.get("type") or "")
        vs0 = c0.get("vars")
        vns = set(vs0.keys()) if isinstance(vs0, Mapping) else set()

        if ctype == "Attack":
            is_attack[cid] = True
        elif ctype == "Skill":
            is_skill[cid] = True
        elif ctype == "Power":
            is_power[cid] = True
        elif ctype == "Status":
            is_status[cid] = True
        elif ctype == "Curse":
            is_curse[cid] = True

        if bool(c0.get("is_basic_strike_or_defend", False)) or (
            str(c0.get("rarity") or "") == "Basic"
            and (nm.startswith("STRIKE_") or nm.startswith("DEFEND_"))
        ):
            is_basic[cid] = True

        base_dmg[cid, 0] = _var_base(c0, "Damage", 0.0)
        base_dmg[cid, 1] = _var_base(c1, "Damage", base_dmg[cid, 0])
        base_blk[cid, 0] = _var_base(c0, "Block", 0.0)
        base_blk[cid, 1] = _var_base(c1, "Block", base_blk[cid, 0])

        if nm in _IMMEDIATE_FORGE_DEFAULTS:
            d0, d1 = _IMMEDIATE_FORGE_DEFAULTS[nm]
            vkey = "CalculatedForge" if nm == "BEAT_INTO_SHAPE" else "Forge"
            forge_amt[cid, 0] = _var_base(c0, vkey, d0)
            forge_amt[cid, 1] = _var_base(c1, vkey, d1)
        if nm in _IMMEDIATE_STAR_GEN_DEFAULTS:
            d0, d1 = _IMMEDIATE_STAR_GEN_DEFAULTS[nm]
            star_gain[cid, 0] = _var_base(c0, "Stars", d0)
            star_gain[cid, 1] = _var_base(c1, "Stars", d1)
        if nm in _IMMEDIATE_ENERGY_GAIN_DEFAULTS:
            d0, d1 = _IMMEDIATE_ENERGY_GAIN_DEFAULTS[nm]
            energy_gain[cid, 0] = _var_base(c0, "Energy", d0)
            energy_gain[cid, 1] = _var_base(c1, "Energy", d1)

        if ctype not in ("Status", "Curse"):
            h0 = _var_base(c0, "HpLoss", 0.0)
            h1 = _var_base(c1, "HpLoss", h0)
            if h0 > 0.0 or h1 > 0.0:
                self_hp_loss[cid, 0] = h0
                self_hp_loss[cid, 1] = h1
            if "StrengthPower" in vns or nm in _STR_BUFF_NAMES:
                applies_str[cid] = True
            if "VulnerablePower" in vns or nm in _VULN_APPLY_NAMES:
                applies_vuln[cid] = True

        if nm in _EOT_STATUS_DMG_DEFAULTS:
            d0, d1 = _EOT_STATUS_DMG_DEFAULTS[nm]
            eot_dmg[cid, 0] = d0
            eot_dmg[cid, 1] = d1

    # Fallback defaults when a synthetic catalog lacks full card metadata dicts
    for nm, (d0, d1) in _IMMEDIATE_FORGE_DEFAULTS.items():
        cid = c_idx.get(nm, -1)
        if 0 < cid < n_card_rows and forge_amt[cid, 0] == 0.0:
            forge_amt[cid, 0], forge_amt[cid, 1] = d0, d1
    for nm, (d0, d1) in _IMMEDIATE_STAR_GEN_DEFAULTS.items():
        cid = c_idx.get(nm, -1)
        if 0 < cid < n_card_rows and star_gain[cid, 0] == 0.0:
            star_gain[cid, 0], star_gain[cid, 1] = d0, d1
    for nm, (d0, d1) in _IMMEDIATE_ENERGY_GAIN_DEFAULTS.items():
        cid = c_idx.get(nm, -1)
        if 0 < cid < n_card_rows and energy_gain[cid, 0] == 0.0:
            energy_gain[cid, 0], energy_gain[cid, 1] = d0, d1
    for nm, (d0, d1) in _SELF_HP_LOSS_DEFAULTS.items():
        cid = c_idx.get(nm, -1)
        if 0 < cid < n_card_rows and self_hp_loss[cid, 0] == 0.0:
            self_hp_loss[cid, 0], self_hp_loss[cid, 1] = d0, d1
    for nm, (d0, d1) in _EOT_STATUS_DMG_DEFAULTS.items():
        cid = c_idx.get(nm, -1)
        if 0 < cid < n_card_rows and eot_dmg[cid, 0] == 0.0:
            eot_dmg[cid, 0], eot_dmg[cid, 1] = d0, d1
    for nm in _STR_BUFF_NAMES:
        cid = c_idx.get(nm, -1)
        if 0 < cid < n_card_rows:
            applies_str[cid] = True
    for nm in _VULN_APPLY_NAMES:
        cid = c_idx.get(nm, -1)
        if 0 < cid < n_card_rows:
            applies_vuln[cid] = True

    return {
        "base_dmg": base_dmg,
        "base_blk": base_blk,
        "forge_amt": forge_amt,
        "star_gain": star_gain,
        "energy_gain": energy_gain,
        "self_hp_loss": self_hp_loss,
        "eot_dmg": eot_dmg,
        "is_attack": is_attack,
        "is_skill": is_skill,
        "is_power": is_power,
        "is_status": is_status,
        "is_curse": is_curse,
        "is_basic": is_basic,
        "applies_str": applies_str,
        "applies_vuln": applies_vuln,
    }


def _build_rc2_potion_table(
    catalog: Catalog | None, n_potion_rows: int
) -> np.ndarray:
    """Build static per-potion table purely from ``catalog``/``vocab`` (explicitly marking FAIRY)."""
    tbl = np.zeros((max(n_potion_rows, 1), _N_STATIC_POTION), dtype=np.float32)
    if catalog is None or "potion" not in catalog.vocab.categories:
        return tbl
    vocab = catalog.vocab
    entries = vocab["potion"].entries
    for pid, raw_name in enumerate(entries):
        if pid < 2 or pid >= tbl.shape[0]:
            continue
        nm = raw_name.upper()
        if nm == "FAIRY_IN_A_BOTTLE":
            tbl[pid, _SP_IS_FAIRY] = 1.0
            continue
        rec = catalog.entry("potion", pid)
        r0 = rec[0] if isinstance(rec, list) and rec else rec
        blk = _var_base(r0, "Block", 0.0) if isinstance(r0, Mapping) else 0.0
        dmg = _var_base(r0, "Damage", 0.0) if isinstance(r0, Mapping) else 0.0
        heal_pct = (_var_base(r0, "HealPercent", 0.0) / 100.0) if isinstance(r0, Mapping) else 0.0
        heal_flat = 0.0
        if isinstance(r0, Mapping):
            if nm == "HEART_OF_IRON" and blk <= 0.0:
                blk = _var_base(r0, "PlatingPower", 7.0)
            if nm == "FRUIT_JUICE":
                heal_flat = _var_base(r0, "MaxHp", 5.0)
            elif nm == "REGEN_POTION":
                heal_flat = _var_base(r0, "RegenPower", 5.0)
        else:
            if nm == "BLOCK_POTION":
                blk = 12.0
            elif nm == "SHIP_IN_A_BOTTLE":
                blk = 10.0
            elif nm == "HEART_OF_IRON":
                blk = 7.0
            if nm == "FIRE_POTION":
                dmg = 20.0
            elif nm == "POTION_SHAPED_ROCK":
                dmg = 15.0
            elif nm == "EXPLOSIVE_AMPOULE":
                dmg = 10.0
            elif nm == "FOUL_POTION":
                dmg = 12.0
            if nm == "AMBERGRIS":
                heal_pct = 0.50
            elif nm == "BLOOD_POTION":
                heal_pct = 0.20
            elif nm == "FRUIT_JUICE":
                heal_flat = 5.0
            elif nm == "REGEN_POTION":
                heal_flat = 5.0

        tbl[pid, _SP_BLK_BASE] = blk
        tbl[pid, _SP_HEAL_PCT] = heal_pct
        tbl[pid, _SP_HEAL_FLAT] = heal_flat
        tbl[pid, _SP_DMG_BASE] = dmg
        if nm == "FORTIFIER":
            tbl[pid, _SP_IS_FORTIFIER] = 1.0
        if nm in _POT_BLOCK_OR_SURV or blk > 0.0 or heal_pct > 0.0 or heal_flat > 0.0:
            tbl[pid, _SP_IS_BLOCK_OR_SURV] = 1.0
        if nm in _POT_DIRECT_DMG or dmg > 0.0:
            tbl[pid, _SP_IS_DMG] = 1.0
        if nm in _POT_EXTRA_TURN:
            tbl[pid, _SP_IS_EXTRA_TURN] = 1.0
        if nm in _POT_DRAW_ENERGY_SEARCH:
            tbl[pid, _SP_IS_DRAW_EN_SEARCH] = 1.0
    return tbl


class RegentControlV2Module(nn.Module):
    """Zero-initialized 4-branch Regent Control v2 causal tactical module attached to ``SpireNet``."""

    _card_base_dmg: Tensor
    _card_base_blk: Tensor
    _card_forge_amt: Tensor
    _card_star_gain: Tensor
    _card_energy_gain: Tensor
    _card_self_hp_loss: Tensor
    _card_eot_dmg: Tensor
    _card_is_attack: Tensor
    _card_is_skill: Tensor
    _card_is_power: Tensor
    _card_is_status: Tensor
    _card_is_curse: Tensor
    _card_is_basic: Tensor
    _card_applies_str: Tensor
    _card_applies_vuln: Tensor
    _potion_table: Tensor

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
        self._n_potion_rows = layout.regions["potion"][1]
        self._has_turn = Ent.TURN in layout.specs
        self._has_foe = Ent.FOE in layout.specs
        vocab = None if catalog is None else catalog.vocab

        # Static lookup buffers (non-persistent; rebuilt deterministically from vocab/catalog)
        tbls = _build_rc2_card_tables(catalog, self._n_card_rows)
        self.register_buffer("_card_base_dmg", torch.from_numpy(tbls["base_dmg"]), persistent=False)
        self.register_buffer("_card_base_blk", torch.from_numpy(tbls["base_blk"]), persistent=False)
        self.register_buffer("_card_forge_amt", torch.from_numpy(tbls["forge_amt"]), persistent=False)
        self.register_buffer("_card_star_gain", torch.from_numpy(tbls["star_gain"]), persistent=False)
        self.register_buffer("_card_energy_gain", torch.from_numpy(tbls["energy_gain"]), persistent=False)
        self.register_buffer("_card_self_hp_loss", torch.from_numpy(tbls["self_hp_loss"]), persistent=False)
        self.register_buffer("_card_eot_dmg", torch.from_numpy(tbls["eot_dmg"]), persistent=False)
        self.register_buffer("_card_is_attack", torch.from_numpy(tbls["is_attack"]), persistent=False)
        self.register_buffer("_card_is_skill", torch.from_numpy(tbls["is_skill"]), persistent=False)
        self.register_buffer("_card_is_power", torch.from_numpy(tbls["is_power"]), persistent=False)
        self.register_buffer("_card_is_status", torch.from_numpy(tbls["is_status"]), persistent=False)
        self.register_buffer("_card_is_curse", torch.from_numpy(tbls["is_curse"]), persistent=False)
        self.register_buffer("_card_is_basic", torch.from_numpy(tbls["is_basic"]), persistent=False)
        self.register_buffer("_card_applies_str", torch.from_numpy(tbls["applies_str"]), persistent=False)
        self.register_buffer("_card_applies_vuln", torch.from_numpy(tbls["applies_vuln"]), persistent=False)
        self.register_buffer(
            "_potion_table",
            torch.from_numpy(_build_rc2_potion_table(catalog, self._n_potion_rows)),
            persistent=False,
        )

        # ---- Vocab IDs (ZERO hardcoded raw IDs; safe -1 fallback if absent) ----
        # Afflictions
        self._id_aff_tainted = _lookup_id(vocab, "affliction", "TAINTED")
        self._id_aff_bound = _lookup_id(vocab, "affliction", "BOUND")

        # IntentType & HpDisplay
        self._id_intent_attack = _lookup_id(vocab, "enum:IntentType", "Attack")
        self._id_intent_deathblow = _lookup_id(vocab, "enum:IntentType", "DeathBlow")
        self._id_hp_inf_with = _lookup_id(vocab, "enum:HpDisplay", "InfiniteWithNumbers")
        self._id_hp_inf_without = _lookup_id(vocab, "enum:HpDisplay", "InfiniteWithoutNumbers")

        # Rest options
        self._id_rest_heal = _lookup_id(vocab, "rest_option", "HEAL")
        self._id_rest_kindle = _lookup_id(vocab, "rest_option", "KINDLE")
        self._id_rest_smith = _lookup_id(vocab, "rest_option", "SMITH")
        self._rest_opt_off = int(layout.opt_key_off[int(OptionKind.REST_OPTION)])

        # Cards
        self._id_c_sb = _lookup_id(vocab, "card", "SOVEREIGN_BLADE")
        self._id_c_conqueror = _lookup_id(vocab, "card", "CONQUEROR")
        self._id_c_parry = _lookup_id(vocab, "card", "PARRY")
        self._id_c_sedge = _lookup_id(vocab, "card", "SEEKING_EDGE")
        self._id_c_ssage = _lookup_id(vocab, "card", "SWORD_SAGE")
        self._id_c_bis = _lookup_id(vocab, "card", "BEAT_INTO_SHAPE")
        self._id_c_convergence = _lookup_id(vocab, "card", "CONVERGENCE")
        self._id_c_equilibrium = _lookup_id(vocab, "card", "EQUILIBRIUM")
        self._id_c_offering = _lookup_id(vocab, "card", "OFFERING")
        self._id_c_gambit = _lookup_id(vocab, "card", "THE_GAMBIT")
        self._id_c_comet = _lookup_id(vocab, "card", "COMET")
        self._id_c_hegemony = _lookup_id(vocab, "card", "HEGEMONY")
        self._id_c_crash_landing = _lookup_id(vocab, "card", "CRASH_LANDING")
        self._id_c_debris = _lookup_id(vocab, "card", "DEBRIS")
        self._id_c_frantic_escape = _lookup_id(vocab, "card", "FRANTIC_ESCAPE")
        self._id_c_wither = _lookup_id(vocab, "card", "WITHER")
        self._id_c_regret = _lookup_id(vocab, "card", "REGRET")
        self._id_c_disint = _lookup_id(vocab, "card", "DISINTEGRATION")
        self._id_c_mind_rot = _lookup_id(vocab, "card", "MIND_ROT")
        self._id_c_sloth = _lookup_id(vocab, "card", "SLOTH")
        self._id_c_waste_away = _lookup_id(vocab, "card", "WASTE_AWAY")

        # Powers (player + enemy)
        self._id_pw_vital_spark = _lookup_id(vocab, "power", "VITAL_SPARK_POWER")
        self._id_pw_tainted = _lookup_id(vocab, "power", "TAINTED_POWER")
        self._id_pw_chains = _lookup_id(vocab, "power", "CHAINS_OF_BINDING_POWER")
        self._id_pw_withering = _lookup_id(vocab, "power", "WITHERING_PRESENCE_POWER")
        self._id_pw_retain_hand = _lookup_id(vocab, "power", "RETAIN_HAND_POWER")
        self._id_pw_intangible = _lookup_id(vocab, "power", "INTANGIBLE_POWER")
        self._id_pw_enrage = _lookup_id(vocab, "power", "ENRAGE_POWER")
        self._id_pw_steam_eruption = _lookup_id(vocab, "power", "STEAM_ERUPTION_POWER")
        self._id_pw_minion = _lookup_id(vocab, "power", "MINION_POWER")
        self._id_pw_crab_rage = _lookup_id(vocab, "power", "CRAB_RAGE_POWER")
        self._id_pw_infested = _lookup_id(vocab, "power", "INFESTED_POWER")
        self._id_pw_disintegration = _lookup_id(vocab, "power", "DISINTEGRATION_POWER")
        self._id_pw_sandpit = _lookup_id(vocab, "power", "SANDPIT_POWER")
        self._id_pw_vuln = _lookup_id(vocab, "power", "VULNERABLE_POWER")
        self._id_pw_artifact = _lookup_id(vocab, "power", "ARTIFACT_POWER")

        # Relics & Potions
        self._id_rel_pyramid = _lookup_id(vocab, "relic", "RUNIC_PYRAMID")
        self._id_pot_fairy = _lookup_id(vocab, "potion", "FAIRY_IN_A_BOTTLE")

        # Enemy monster resolved model IDs (creature_off[ENEMY] + monster vocab ID)
        e_off = int(layout.creature_off[int(CreatureKind.ENEMY)])

        def _mod_id(name: str) -> int:
            mid = _lookup_id(vocab, "monster", name)
            return (e_off + mid) if mid > 0 else -1

        self._mod_queen = _mod_id("QUEEN")
        self._mod_amalgam = _mod_id("TORCH_HEAD_AMALGAM")
        self._mod_kd = _mod_id("KNOWLEDGE_DEMON")
        self._mod_waterfall = _mod_id("WATERFALL_GIANT")
        self._mod_crusher = _mod_id("CRUSHER")
        self._mod_rocket = _mod_id("ROCKET")
        self._mod_phrog = _mod_id("PHROG_PARASITE")
        self._mod_test_subject = _mod_id("TEST_SUBJECT")

        # Dynamic var_name IDs
        self._id_var_dmg = _lookup_id(vocab, "var_name", "Damage")
        self._id_var_cdmg = _lookup_id(vocab, "var_name", "CalculatedDamage")
        self._id_var_blk = _lookup_id(vocab, "var_name", "Block")
        self._id_var_cblk = _lookup_id(vocab, "var_name", "CalculatedBlock")
        self._id_var_hits = _lookup_id(vocab, "var_name", "HitCount")
        self._id_var_hploss = _lookup_id(vocab, "var_name", "HpLoss")
        self._id_var_cforge = _lookup_id(vocab, "var_name", "CalculatedForge")

        # ---- Schema slot indices from TokenLayout ----
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_total_floor = layout.slot(Ent.GLOBAL, G.TOTAL_FLOOR)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_max_hp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_stars = layout.slot(Ent.SEAT, SeatCol.STARS)
        self._s_hand_cnt = layout.slot(Ent.SEAT, SeatCol.HAND_COUNT)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_scost = layout.slot(Ent.CARD, CardCol.STAR_COST)
        self._c_aff_id = layout.slot(Ent.CARD, CardCol.AFFLICTION_ID)
        self._c_aff_amt = layout.slot(Ent.CARD, CardCol.AFFLICTION_AMOUNT)
        self._c_replay = layout.slot(Ent.CARD, CardCol.REPLAY_COUNT)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_model = layout.slot(Ent.CREATURE, "model")
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_max_hp = layout.slot(Ent.CREATURE, CreatureCol.MAX_HP)
        self._cr_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cr_hit = layout.slot(Ent.CREATURE, CreatureCol.HITTABLE)
        self._cr_hp_disp = layout.slot(Ent.CREATURE, CreatureCol.HP_DISPLAY)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._i_type = layout.slot(Ent.INTENT, IntentCol.INTENT_TYPE)
        self._i_hits = layout.slot(Ent.INTENT, IntentCol.HITS)
        self._i_dmg0 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0)
        self._i_dmg1 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1)
        self._i_dmg2 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2)
        self._i_dmg3 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        self._p_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._p_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._p_pid = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._p_flags = layout.slot(Ent.POTION, PotionCol.FLAGS)

        self._opt_kind = layout.slot(Ent.OPTION, OptionCol.KIND)
        self._opt_key = layout.slot(Ent.OPTION, "key")
        self._opt_flags = layout.slot(Ent.OPTION, OptionCol.FLAGS)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        if self._has_turn:
            self._t_incoming = layout.slot(Ent.TURN, TurnCol.INCOMING)
            self._t_blk_reach = layout.slot(Ent.TURN, TurnCol.BLOCK_REACHABLE)
        else:
            self._t_incoming = self._t_blk_reach = -1

        if self._has_foe:
            self._f_dmg_reach = layout.slot(Ent.FOE, FoeCol.DMG_REACHABLE)
            self._f_incoming = layout.slot(Ent.FOE, FoeCol.INCOMING_FROM)
        else:
            self._f_dmg_reach = self._f_incoming = -1

        # ---- Branch 1: Zone.HAND Ent.CARD (20 -> 64 -> d_model @ 0.0) ----
        self.hand_ln = nn.LayerNorm(REGENT_V2_HAND_NUMS, elementwise_affine=False)
        self.hand_in = nn.Linear(REGENT_V2_HAND_NUMS, REGENT_V2_HAND_HIDDEN)
        self.hand_out = nn.Linear(REGENT_V2_HAND_HIDDEN, d_model, bias=False)

        # ---- Branch 2: Living Hittable Enemy Ent.CREATURE (12 -> 48 -> d_model @ 0.0) ----
        self.cr_ln = nn.LayerNorm(REGENT_V2_CR_NUMS, elementwise_affine=False)
        self.cr_in = nn.Linear(REGENT_V2_CR_NUMS, REGENT_V2_CR_HIDDEN)
        self.cr_out = nn.Linear(REGENT_V2_CR_HIDDEN, d_model, bias=False)

        # ---- Branch 3: Acting-Seat Combat Usable Ent.POTION (10 -> 40 -> d_model @ 0.0) ----
        self.pot_ln = nn.LayerNorm(REGENT_V2_POT_NUMS, elementwise_affine=False)
        self.pot_in = nn.Linear(REGENT_V2_POT_NUMS, REGENT_V2_POT_HIDDEN)
        self.pot_out = nn.Linear(REGENT_V2_POT_HIDDEN, d_model, bias=False)

        # ---- Branch 4: Kind.REST Ent.OPTION & KD Zone.CHOICE Ent.CARD (10 -> 40 -> d_model @ 0.0) ----
        self.opt_choice_ln = nn.LayerNorm(REGENT_V2_OPT_CHOICE_NUMS, elementwise_affine=False)
        self.opt_choice_in = nn.Linear(REGENT_V2_OPT_CHOICE_NUMS, REGENT_V2_OPT_CHOICE_HIDDEN)
        self.opt_choice_out = nn.Linear(REGENT_V2_OPT_CHOICE_HIDDEN, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact output projection parameter names (relative to this module) initialized to zero."""
        return (
            "hand_out.weight",
            "cr_out.weight",
            "pot_out.weight",
            "opt_choice_out.weight",
        )

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic init independent of global RNG; all 4 ``*_out.weight`` start at exact zero."""
        g = torch.Generator().manual_seed(REGENT_CONTROL_V2_INIT_SEED)
        for lin_in, lin_out in (
            (self.hand_in, self.hand_out),
            (self.cr_in, self.cr_out),
            (self.pot_in, self.pot_out),
            (self.opt_choice_in, self.opt_choice_out),
        ):
            lin_in.weight.copy_(torch.empty(lin_in.weight.shape).normal_(0.0, init_std, generator=g))
            lin_in.bias.zero_()
            lin_out.weight.zero_()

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
        """Pure no-grad feature & active-token mask extraction for all 4 branches.

        Returns ONLY ``(BT, F)`` / ``(BT,)`` tensors:
        ``(hand_feats (BT, 20), hand_mask (BT,), cr_feats (BT, 12), cr_mask (BT,),
        pot_feats (BT, 10), pot_mask (BT,), opt_choice_feats (BT, 10), opt_choice_mask (BT,))``
        in ``dtype``.
        """
        dev = types.device
        BT = B * T
        M = types.shape[0]
        with torch.no_grad():
            sink_b = _RC2_SINK if dev.type == "cuda" else 1
            sink_bt = _RC2_SINK if dev.type == "cuda" else 1
            row_id = torch.arange(M, device=dev, dtype=torch.long)
            sink_b_rows = B + (row_id & (sink_b - 1))
            sink_bt_rows = BT + (row_id & (sink_bt - 1))

            tok_ok = (dest >= 0) & (dest < BT)
            tok_idx = torch.where(tok_ok, dest, 0)
            b_tok = (tok_idx // T).clamp(0, B - 1)

            rel0 = rel[:, 0].long()
            rel0_ok = (rel0 >= 0) & (rel0 < BT)
            rel0_tok = torch.where(rel0_ok, rel0, 0)
            rel0_b = (rel0_tok // T).clamp(0, B - 1)

            # ---- 1. GLOBAL, DECISION, and acting SEAT per sample (B,) ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_dec = (types == int(Ent.DECISION)) & tok_ok
            gd_vals = torch.stack(
                [
                    torch.where(is_glob, (raw[:, self._g_in_combat] == 1).float(), 0.0),
                    torch.where(is_glob, raw[:, self._g_round].float().clamp_min(1.0), 0.0),
                    torch.where(is_glob, (raw[:, self._g_kind] == int(Kind.REST)).float(), 0.0),
                    torch.where(is_glob, raw[:, self._g_total_floor].float().clamp_min(0.0), 0.0),
                    torch.where(is_dec, raw[:, self._dec_act_seat].float().clamp(0.0, 3.0), 0.0),
                ],
                dim=1,
            )
            gd_b = torch.zeros((B + sink_b, 5), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob | is_dec, b_tok, sink_b_rows), gd_vals
            )[:B]
            in_combat_b = gd_b[:, 0] > 0.5
            combat_round_b = gd_b[:, 1].clamp_min(1.0)
            is_rest_b = gd_b[:, 2] > 0.5
            total_floor_b = gd_b[:, 3]
            act_seat_b = gd_b[:, 4].long().clamp(0, 3)

            in_combat_tok = in_combat_b[b_tok]
            act_seat_tok = act_seat_b[b_tok]

            is_act_seat = (
                (types == int(Ent.SEAT))
                & tok_ok
                & (raw[:, self._s_seat].long() == act_seat_tok)
            )
            seat_vals = torch.stack(
                [
                    torch.where(is_act_seat, raw[:, self._s_hp].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_max_hp].float().clamp_min(1.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_block].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_energy].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_stars].float().clamp_min(0.0), 0.0),
                    torch.where(is_act_seat, raw[:, self._s_hand_cnt].float().clamp_min(0.0), 0.0),
                ],
                dim=1,
            )
            seat_b = torch.zeros((B + sink_b, 6), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_act_seat, b_tok, sink_b_rows), seat_vals
            )[:B]
            cur_hp_b = seat_b[:, 0]
            max_hp_b = seat_b[:, 1].clamp_min(1.0)
            hp_ratio_b = (cur_hp_b / max_hp_b).clamp(0.0, 1.0)
            cur_block_b = seat_b[:, 2]
            cur_energy_b = seat_b[:, 3]
            cur_stars_b = seat_b[:, 4]
            seat_hand_cnt_b = seat_b[:, 5]

            # ---- 2. CREATURES (acting player + living hittable enemies) ----
            is_cr = (types == int(Ent.CREATURE)) & tok_ok & in_combat_tok
            cr_kind = raw[:, self._cr_kind].long()
            cr_hp = raw[:, self._cr_hp].float()
            cr_max_hp = raw[:, self._cr_max_hp].float().clamp_min(1.0)
            cr_blk = raw[:, self._cr_block].float().clamp_min(0.0)
            cr_model = raw[:, self._cr_model].long()

            is_act_player_cr = (
                is_cr
                & (cr_kind == int(CreatureKind.PLAYER))
                & (raw[:, self._cr_seat].long() == act_seat_tok)
            )
            is_foe_alive = (
                is_cr
                & (cr_kind == int(CreatureKind.ENEMY))
                & (raw[:, self._cr_alive] == 1)
                & (raw[:, self._cr_hit] == 1)
                & (cr_hp > 0.0)
            )
            tok_is_act_player = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_act_player_cr, tok_idx, sink_bt_rows), True
            )[:BT]
            tok_is_foe_alive = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_foe_alive, tok_idx, sink_bt_rows), True
            )[:BT]

            def _meq(mid: int) -> Tensor:
                return is_foe_alive & (mid > 0) & (cr_model == mid)

            is_queen_foe = _meq(self._mod_queen)
            is_amalgam_foe = _meq(self._mod_amalgam)
            is_kd_foe = _meq(self._mod_kd)
            is_waterfall_foe = _meq(self._mod_waterfall)
            is_phrog_foe = _meq(self._mod_phrog)
            is_ts_foe = _meq(self._mod_test_subject)
            cr_hp_disp = raw[:, self._cr_hp_disp].long()
            is_hp_disp_inf = (
                ((self._id_hp_inf_with > 0) & (cr_hp_disp == self._id_hp_inf_with))
                | ((self._id_hp_inf_without > 0) & (cr_hp_disp == self._id_hp_inf_without))
            )
            # Sample.raw saturates int32 to int16 (32767), so WaterfallGiant's 999,999,999 HP arrives as 32767
            # with HpDisplay.InfiniteWithoutNumbers; check both >= 30000 and Infinite HpDisplay.
            is_atb_foe = is_foe_alive & ((cr_hp >= 30000.0) | is_hp_disp_inf)
            foe_hp_pos = cr_hp.clamp_min(0.0) * is_foe_alive.float()
            foe_ehp_row = (cr_hp.clamp_min(0.0) + cr_blk) * is_foe_alive.float()

            # ---- 3. POWERS on acting player and living enemies ----
            is_pow = (types == int(Ent.POWER)) & rel0_ok & in_combat_b[rel0_b]
            pw_pid = raw[:, self._pw_pid].long()
            pw_amt = raw[:, self._pw_amt].float()
            pw_amt_pos = pw_amt.clamp_min(0.0)
            pw_on_p = is_pow & tok_is_act_player[rel0_tok]
            pw_on_e = is_pow & tok_is_foe_alive[rel0_tok]

            def _peq(pid: int) -> Tensor:
                return (pid > 0) & (pw_pid == pid)

            pw_p_vals = torch.stack(
                [
                    torch.where(_peq(self._id_pw_disintegration), pw_amt_pos, 0.0),  # 0: Disintegration
                    torch.where(_peq(self._id_pw_retain_hand), 1.0, 0.0),             # 1: RetainHand
                    torch.where(_peq(self._id_pw_tainted), pw_amt_pos, 0.0),          # 2: TaintedPower
                    torch.where(_peq(self._id_pw_chains), pw_amt_pos.clamp_min(1.0), 0.0),  # 3: ChainsOfBinding
                ],
                dim=1,
            ) * pw_on_p.float().unsqueeze(1)
            pw_p_b = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_p, rel0_b, sink_b_rows), pw_p_vals
            )[:B]
            disint_amt_b = pw_p_b[:, 0]
            retain_hand_b = pw_p_b[:, 1] > 0.5

            # SandpitPower lives on TheInsatiable (enemy); read from either enemy or player safely.
            is_sandpit_pw = (pw_on_e | pw_on_p) & _peq(self._id_pw_sandpit) & (pw_amt > 0.0)
            sandpit_min_b = torch.full((B + sink_b,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sandpit_pw, rel0_b, sink_b_rows),
                torch.where(is_sandpit_pw, pw_amt, 999.0),
                reduce="amin",
                include_self=True,
            )[:B]
            has_sandpit_b = sandpit_min_b < 900.0
            sandpit_amt_b = torch.where(has_sandpit_b, sandpit_min_b, 0.0)

            pw_e_vals = torch.stack(
                [
                    torch.where(_peq(self._id_pw_vital_spark), pw_amt_pos, 0.0),       # 0: VitalSpark
                    torch.where(_peq(self._id_pw_intangible), pw_amt_pos, 0.0),        # 1: Intangible
                    torch.where(_peq(self._id_pw_enrage), pw_amt_pos, 0.0),            # 2: Enrage
                    torch.where(_peq(self._id_pw_withering), pw_amt_pos, 0.0),         # 3: WitheringPresence
                    torch.where(_peq(self._id_pw_steam_eruption), pw_amt_pos, 0.0),    # 4: SteamEruption
                    torch.where(_peq(self._id_pw_minion), 1.0, 0.0),                   # 5: MinionPower
                    torch.where(_peq(self._id_pw_crab_rage), 1.0, 0.0),                # 6: CrabRagePower
                    torch.where(_peq(self._id_pw_infested), 1.0, 0.0),                 # 7: InfestedPower
                    torch.where(_peq(self._id_pw_vuln), pw_amt_pos, 0.0),              # 8: Vulnerable
                    torch.where(_peq(self._id_pw_artifact), pw_amt_pos, 0.0),          # 9: Artifact
                ],
                dim=1,
            ) * pw_on_e.float().unsqueeze(1)
            cr_pw_tok = torch.zeros((BT + sink_bt, 10), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_e, rel0_tok, sink_bt_rows), pw_e_vals
            )[:BT]
            cr_pw_row = cr_pw_tok[tok_idx]
            e_vspark_row = cr_pw_row[:, 0]
            e_intang_row = cr_pw_row[:, 1]
            e_enrage_row = cr_pw_row[:, 2]
            e_wp_row = cr_pw_row[:, 3]
            e_steam_row = cr_pw_row[:, 4]
            e_minion_row = cr_pw_row[:, 5] > 0.5
            e_crab_rage_row = cr_pw_row[:, 6] > 0.5
            e_infested_row = cr_pw_row[:, 7] > 0.5
            e_vuln_row = cr_pw_row[:, 8] > 0.5
            e_art_row = cr_pw_row[:, 9] > 0.5

            is_wp_e = pw_on_e & _peq(self._id_pw_withering) & (pw_amt > 0.0)
            wp_min_b = torch.full((B + sink_b,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_wp_e, rel0_b, sink_b_rows),
                torch.where(is_wp_e, pw_amt, 999.0),
                reduce="amin",
                include_self=True,
            )[:B]
            wp_is_one_b = (wp_min_b < 900.0) & (wp_min_b <= 1.5)
            next_wither_dmg_b = 3.0 * (1.0 + ((combat_round_b - 1.0) / 3.0).floor())

            # Pool enemy-level aggregates to B (14 cols)
            e_unvuln_noart = is_foe_alive & (~e_vuln_row) & (~e_art_row)
            foe_agg_vals = torch.stack(
                [
                    is_foe_alive.float(),                                              # 0: n_alive_foes
                    is_queen_foe.float(),                                              # 1: has_queen
                    (is_amalgam_foe | (is_foe_alive & e_minion_row)).float(),          # 2: n_minion_foes
                    (is_foe_alive & e_crab_rage_row).float(),                          # 3: n_crab_rage
                    (is_foe_alive & (e_intang_row > 0.5)).float(),                     # 4: n_intang
                    torch.where(is_foe_alive, e_enrage_row, 0.0),                      # 5: sum_enrage
                    is_atb_foe.float(),                                                # 6: n_about_to_blow
                    torch.where(is_foe_alive, e_steam_row, 0.0),                       # 7: sum_steam_erupt
                    torch.where(is_foe_alive, e_vspark_row, 0.0),                      # 8: sum_vital_spark
                    e_unvuln_noart.float(),                                            # 9: n_unvuln_noart
                    foe_hp_pos,                                                        # 10: sum_foe_hp
                    foe_ehp_row,                                                       # 11: sum_foe_ehp
                    is_kd_foe.float(),                                                 # 12: has_kd
                    (is_foe_alive & (~e_minion_row)).float(),                          # 13: n_non_minion_foes
                ],
                dim=1,
            )
            foe_agg_b = torch.zeros((B + sink_b, 14), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_foe_alive, b_tok, sink_b_rows), foe_agg_vals
            )[:B]
            n_alive_foes_b = foe_agg_b[:, 0]
            has_queen_b = foe_agg_b[:, 1] > 0.5
            has_minion_b = foe_agg_b[:, 2] > 0.5
            has_crab_rage_pair_b = (foe_agg_b[:, 3] > 0.5) & (n_alive_foes_b >= 1.5)
            all_foes_intang_b = (n_alive_foes_b > 0.5) & (foe_agg_b[:, 4] >= n_alive_foes_b - 0.5)
            enrage_stacks_b = foe_agg_b[:, 5]
            has_about_to_blow_b = foe_agg_b[:, 6] > 0.5
            all_foes_about_to_blow_b = (n_alive_foes_b > 0.5) & (foe_agg_b[:, 6] >= n_alive_foes_b - 0.5)
            steam_eruption_sum_b = foe_agg_b[:, 7]
            has_steam_eruption_b = steam_eruption_sum_b > 0.5
            vital_spark_b = foe_agg_b[:, 8]
            any_foe_unvuln_noart_b = foe_agg_b[:, 9] > 0.5
            sum_foe_hp_b = foe_agg_b[:, 10]
            sum_foe_ehp_b = foe_agg_b[:, 11]
            has_kd_b = foe_agg_b[:, 12] > 0.5
            has_non_minion_b = foe_agg_b[:, 13] > 0.5

            weakest_foe_ehp_b = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_foe_alive & (~is_atb_foe), b_tok, sink_b_rows),
                torch.where(is_foe_alive & (~is_atb_foe), foe_ehp_row, 1e9),
                reduce="amin",
                include_self=True,
            )[:B]
            has_killable_foe_b = weakest_foe_ehp_b < 1e8

            # ---- 4. Owned RELICS (RunicPyramid) ----
            is_rel_own = (
                (types == int(Ent.RELIC))
                & tok_ok
                & in_combat_tok
                & (raw[:, self._r_zone] == int(ItemZone.OWNED))
                & (raw[:, self._r_seat].long() == act_seat_tok)
                & ((raw[:, self._r_flags] & int(RelicFlag.USED_UP)) == 0)
            )
            is_pyramid = is_rel_own & (self._id_rel_pyramid > 0) & (raw[:, self._r_rid].long() == self._id_rel_pyramid)
            has_pyramid_b = (
                torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_pyramid, b_tok, sink_b_rows), is_pyramid.float()
                )[:B]
                > 0.5
            )
            retain_active_b = retain_hand_b | has_pyramid_b

            # ---- 5. INTENTS + optional TURN / FOE Calc tables (incoming hits & damage) ----
            is_intent = (
                (types == int(Ent.INTENT))
                & rel0_ok
                & in_combat_b[rel0_b]
                & tok_is_foe_alive[rel0_tok]
            )
            i_dmg_4 = torch.stack(
                [
                    raw[:, self._i_dmg0].float(),
                    raw[:, self._i_dmg1].float(),
                    raw[:, self._i_dmg2].float(),
                    raw[:, self._i_dmg3].float(),
                ],
                dim=1,
            )
            i_dmg_act = i_dmg_4.gather(1, act_seat_b[rel0_b].unsqueeze(1)).squeeze(1).clamp_min(0.0)
            i_hits_raw = raw[:, self._i_hits].float()
            i_is_dmg = is_intent & (i_dmg_act > 0.0)
            i_hits_eff = torch.where(i_is_dmg, i_hits_raw.clamp_min(1.0), 0.0)
            i_tot_dmg = i_dmg_act * i_hits_eff

            cr_inc_dmg_tok = torch.zeros(BT + sink_bt, device=dev, dtype=torch.float32).index_add(
                0, torch.where(i_is_dmg, rel0_tok, sink_bt_rows), i_tot_dmg
            )[:BT]
            inc_b_vals = torch.stack([i_tot_dmg, i_hits_eff], dim=1)
            inc_b = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(i_is_dmg, rel0_b, sink_b_rows), inc_b_vals
            )[:B]
            intent_dmg_b = inc_b[:, 0]
            total_incoming_hits_b = inc_b[:, 1]

            if self._has_turn:
                is_turn = (types == int(Ent.TURN)) & rel0_ok & in_combat_b[rel0_b]
                t_vals = torch.stack(
                    [
                        torch.where(is_turn, raw[:, self._t_incoming].float().clamp_min(0.0), 0.0),
                        torch.where(is_turn, raw[:, self._t_blk_reach].float().clamp_min(0.0), 0.0),
                        is_turn.float(),
                    ],
                    dim=1,
                )
                turn_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_turn, rel0_b, sink_b_rows), t_vals
                )[:B]
                has_turn_b = turn_b[:, 2] > 0.5
                incoming_atk_b = torch.where(has_turn_b, turn_b[:, 0], intent_dmg_b)
                turn_blk_reach_b = turn_b[:, 1]
            else:
                has_turn_b = torch.zeros(B, device=dev, dtype=torch.bool)
                incoming_atk_b = intent_dmg_b
                turn_blk_reach_b = torch.zeros(B, device=dev, dtype=torch.float32)

            if self._has_foe:
                is_foe_c = (types == int(Ent.FOE)) & rel0_ok & in_combat_b[rel0_b]
                fc_vals = torch.stack(
                    [
                        torch.where(is_foe_c, raw[:, self._f_dmg_reach].float().clamp_min(0.0), 0.0),
                        torch.where(is_foe_c, raw[:, self._f_incoming].float().clamp_min(0.0), 0.0),
                        is_foe_c.float(),
                    ],
                    dim=1,
                )
                foe_c_tok = torch.zeros((BT + sink_bt, 3), device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_foe_c, rel0_tok, sink_bt_rows), fc_vals
                )[:BT]
            else:
                foe_c_tok = torch.zeros((BT, 3), device=dev, dtype=torch.float32)

            # ---- 6. VARS on cards & potions ----
            is_var = (types == int(Ent.VAR)) & rel0_ok & in_combat_b[rel0_b]
            v_is_ench = ((raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) != 0) & is_var
            v_ok = is_var & (~v_is_ench) & (raw[:, self._v_tgt] < 0)
            v_vid = raw[:, self._v_vid].long()
            v_shown = raw[:, self._v_shown].float().clamp_min(0.0)

            def _veq(vid: int) -> Tensor:
                return v_ok & (vid > 0) & (v_vid == vid)

            v_dmg = _veq(self._id_var_dmg)
            v_cdmg = _veq(self._id_var_cdmg)
            v_blk = _veq(self._id_var_blk)
            v_cblk = _veq(self._id_var_cblk)
            v_hits = _veq(self._id_var_hits)
            v_hpl = _veq(self._id_var_hploss)
            v_cforge = _veq(self._id_var_cforge)
            v_any = v_dmg | v_cdmg | v_blk | v_cblk | v_hits | v_hpl | v_cforge
            v_vals = torch.stack(
                [
                    torch.where(v_dmg, v_shown, 0.0),
                    torch.where(v_cdmg, v_shown, 0.0),
                    torch.where(v_blk, v_shown, 0.0),
                    torch.where(v_cblk, v_shown, 0.0),
                    torch.where(v_hits, v_shown, 0.0),
                    torch.where(v_hpl, v_shown, 0.0),
                    torch.where(v_cforge, v_shown, 0.0),
                ],
                dim=1,
            )
            var_tok = torch.zeros((BT + sink_bt, 7), device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(v_any, rel0_tok, sink_bt_rows).unsqueeze(1).expand(-1, 7),
                v_vals,
                reduce="amax",
                include_self=True,
            )[:BT]

            # ---- 7. CARDS (Hand + Choice summaries & exact EOT damage) ----
            is_card = (types == int(Ent.CARD)) & tok_ok
            c_seat_raw = raw[:, self._c_seat].long()
            c_own = is_card & in_combat_tok & (c_seat_raw == act_seat_tok)
            c_zone = raw[:, self._c_zone].long()
            is_hand = c_own & (c_zone == int(Zone.HAND))
            is_choice = (
                is_card
                & in_combat_tok
                & ((c_seat_raw == act_seat_tok) | (c_seat_raw < 0))
                & (c_zone == int(Zone.CHOICE))
            )

            cid = torch.where(is_card, raw[:, self._c_id].long(), 0).clamp(0, self._n_card_rows - 1)
            c_upg = raw[:, self._c_upg].long().clamp(0, 1)
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
            c_can_play = is_hand & ((raw[:, self._c_hflags] & int(HandFlag.CAN_PLAY)) != 0)
            c_is_x_e = (raw[:, self._c_cflags] & int(CostFlag.COSTS_X)) != 0
            c_ecost = torch.where(c_is_x_e, cur_energy_b[b_tok], raw[:, self._c_ecost].float().clamp_min(0.0))
            c_is_x_s = (raw[:, self._c_cflags] & int(CostFlag.STAR_X)) != 0
            c_raw_scost = raw[:, self._c_scost].float().clamp_min(0.0)
            c_star_cost = torch.where(c_is_x_s, cur_stars_b[b_tok], c_raw_scost)
            c_rep = raw[:, self._c_replay].float().clamp_min(0.0)
            c_aff_id = raw[:, self._c_aff_id].long()
            c_aff_amt = raw[:, self._c_aff_amt].float().clamp_min(0.0)

            v_row = var_tok[tok_idx]
            c_var_dmg = v_row[:, 0]
            c_var_cdmg = v_row[:, 1]
            c_var_blk = v_row[:, 2]
            c_var_cblk = v_row[:, 3]
            c_var_hits = v_row[:, 4]
            c_var_hpl = v_row[:, 5]
            c_var_cforge = v_row[:, 6]

            c_base_dmg = self._card_base_dmg[cid, c_upg]
            c_base_blk = self._card_base_blk[cid, c_upg]
            c_base_forge = self._card_forge_amt[cid, c_upg]
            c_star_gain = self._card_star_gain[cid, c_upg]
            c_e_gain = self._card_energy_gain[cid, c_upg]
            c_base_hpl = self._card_self_hp_loss[cid, c_upg]
            c_base_eot = self._card_eot_dmg[cid, c_upg]
            c_is_atk = self._card_is_attack[cid]
            c_is_skill = self._card_is_skill[cid]
            c_is_power = self._card_is_power[cid]
            c_is_status = self._card_is_status[cid]
            c_is_curse = self._card_is_curse[cid]
            c_is_basic = self._card_is_basic[cid]
            c_applies_str = self._card_applies_str[cid]
            c_applies_vuln = self._card_applies_vuln[cid]

            def _ceq(card_id: int) -> Tensor:
                return (card_id > 0) & (cid == card_id)

            c_is_sb = _ceq(self._id_c_sb)
            c_is_conq = _ceq(self._id_c_conqueror)
            c_is_parry = _ceq(self._id_c_parry)
            c_is_sedge = _ceq(self._id_c_sedge)
            c_is_ssage = _ceq(self._id_c_ssage)
            c_is_bis = _ceq(self._id_c_bis)
            c_is_conv = _ceq(self._id_c_convergence)
            c_is_eq = _ceq(self._id_c_equilibrium)
            c_is_gambit = _ceq(self._id_c_gambit)
            c_is_comet = _ceq(self._id_c_comet)
            c_is_hegemony = _ceq(self._id_c_hegemony)
            c_is_crash = _ceq(self._id_c_crash_landing)
            c_is_debris = _ceq(self._id_c_debris)
            c_is_frantic = _ceq(self._id_c_frantic_escape)
            c_is_wither = _ceq(self._id_c_wither)
            c_is_regret = _ceq(self._id_c_regret)
            c_is_kd_disint = _ceq(self._id_c_disint)
            c_is_kd_mind_rot = _ceq(self._id_c_mind_rot)
            c_is_kd_sloth = _ceq(self._id_c_sloth)
            c_is_kd_waste_away = _ceq(self._id_c_waste_away)

            c_dmg_shown = torch.where(
                c_var_dmg > 0.0, c_var_dmg, torch.where(c_var_cdmg > 0.0, c_var_cdmg, c_base_dmg)
            )
            c_blk_shown = torch.where(
                c_var_blk > 0.0, c_var_blk, torch.where(c_var_cblk > 0.0, c_var_cblk, c_base_blk)
            )
            c_hits = torch.where(c_var_hits > 0.5, c_var_hits, 1.0)
            c_tot_dmg = torch.where(c_is_atk, c_dmg_shown * c_hits * (1.0 + c_rep), 0.0)
            c_tot_blk = c_blk_shown * (1.0 + c_rep)
            c_forge_amt = torch.where(c_is_bis & (c_var_cforge > 0.5), c_var_cforge, c_base_forge)
            c_self_hp_loss = torch.where(
                c_is_status | c_is_curse,
                0.0,
                torch.where(c_var_hpl > 0.0, c_var_hpl, c_base_hpl),
            )

            # Count actual hand cards so synthetic frames with SeatCol.HAND_COUNT=0 still get exact hand_count
            counted_hand_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_hand, b_tok, sink_b_rows), torch.where(is_hand, c_cnt, 0.0)
            )[:B]
            hand_count_b = torch.maximum(seat_hand_cnt_b, counted_hand_b)

            # Exact in-hand EOT status damage (Wither/Burn/Infection/Decay/Toxic/BadLuck/Beckon/Regret)
            c_eot_live = torch.where(c_var_dmg > 0.0, c_var_dmg, c_var_hpl)
            c_wither_dmg = torch.where(c_var_dmg > 0.0, c_var_dmg, next_wither_dmg_b[b_tok])
            c_eot_each = torch.where(
                c_is_regret,
                hand_count_b[b_tok],
                torch.where(
                    c_is_wither,
                    c_wither_dmg,
                    torch.where(c_base_eot > 0.0, torch.where(c_eot_live > 0.0, c_eot_live, c_base_eot), 0.0),
                ),
            )
            c_eot_row = torch.where(is_hand, c_eot_each * c_cnt, 0.0)

            # Bound & Tainted flags
            c_is_tainted = is_hand & (self._id_aff_tainted > 0) & (c_aff_id == self._id_aff_tainted)
            c_is_bound = is_hand & (self._id_aff_bound > 0) & (c_aff_id == self._id_aff_bound)
            c_play_bound = c_can_play & c_is_bound
            bound_score = (
                c_tot_dmg
                + c_tot_blk
                + 3.0 * c_star_cost
                + 4.0 * c_forge_amt
                + 3.0 * c_star_gain
                + torch.where(c_is_sb, 8.0, 0.0)
                - torch.where(c_is_basic, 4.0, 0.0)
            )

            # SovereignBlade hand cost floors
            is_sb_hand = is_hand & c_is_sb
            sb_min_e_raw = torch.full((B + sink_b,), 99.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sb_hand, b_tok, sink_b_rows),
                torch.where(is_sb_hand, c_ecost, 99.0),
                reduce="amin",
                include_self=True,
            )[:B]
            sb_min_s_raw = torch.full((B + sink_b,), 99.0, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(is_sb_hand, b_tok, sink_b_rows),
                torch.where(is_sb_hand, c_star_cost, 99.0),
                reduce="amin",
                include_self=True,
            )[:B]
            sb_in_hand_b = sb_min_e_raw < 90.0
            sb_min_ecost_b = torch.where(sb_in_hand_b, sb_min_e_raw, 2.0)
            sb_min_scost_b = torch.where(sb_in_hand_b, sb_min_s_raw, 0.0)

            c_rem_energy = cur_energy_b[b_tok] - c_ecost + c_e_gain
            c_rem_stars = cur_stars_b[b_tok] - c_star_cost + c_star_gain
            c_leaves_sb_res = (
                (c_rem_energy >= sb_min_ecost_b[b_tok] - 1e-4)
                & (c_rem_stars >= sb_min_scost_b[b_tok] - 1e-4)
            )
            c_is_sb_str_vuln = (
                c_can_play
                & (~c_is_sb)
                & (c_applies_str | (c_applies_vuln & any_foe_unvuln_noart_b[b_tok]))
            )
            c_is_sb_forge_core = (
                c_can_play
                & (~c_is_sb)
                & ((c_forge_amt > 0.5) | c_is_conq | c_is_parry | c_is_sedge | c_is_ssage)
            )
            c_sb_str_vuln_leaves_res = c_is_sb_str_vuln & c_leaves_sb_res
            c_sb_boost_leaves_res = (c_is_sb_forge_core | c_is_sb_str_vuln) & c_leaves_sb_res

            # Hand aggregates (10 cols)
            hand_sum_vals = torch.stack(
                [
                    c_eot_row,                                                        # 0: hand_eot_status_dmg
                    torch.where(is_hand & c_is_wither, c_cnt, 0.0),                   # 1: hand_wither_cnt
                    torch.where(is_hand & c_is_wither, c_wither_dmg * c_cnt, 0.0),    # 2: hand_wither_dmg
                    torch.where(is_hand & c_is_debris, c_cnt, 0.0),                   # 3: hand_debris_cnt
                    c_play_bound.float(),                                             # 4: n_play_bound
                    (c_can_play & (c_is_conv | c_is_eq)).float(),                     # 5: has_play_retain_card
                    (c_can_play & c_is_crash).float(),                                # 6: has_play_crash_landing
                    c_sb_boost_leaves_res.float(),                                    # 7: n_sb_boost_before_sb
                    c_sb_str_vuln_leaves_res.float(),                                 # 8: n_sb_str_vuln_before_sb
                    torch.where(c_can_play & c_is_atk, c_tot_dmg, 0.0),               # 9: sum_play_atk_dmg
                ],
                dim=1,
            )
            hand_sum_b = torch.zeros((B + sink_b, 10), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_hand, b_tok, sink_b_rows), hand_sum_vals
            )[:B]
            hand_eot_status_dmg_b = hand_sum_b[:, 0]
            hand_wither_cnt_b = hand_sum_b[:, 1]
            hand_wither_dmg_b = hand_sum_b[:, 2]
            hand_debris_cnt_b = hand_sum_b[:, 3]
            n_play_bound_b = hand_sum_b[:, 4]
            has_play_retain_card_b = hand_sum_b[:, 5] > 0.5
            has_play_crash_b = hand_sum_b[:, 6] > 0.5
            has_sb_boost_before_sb_b = hand_sum_b[:, 7] > 0.5
            has_sb_str_vuln_before_sb_b = hand_sum_b[:, 8] > 0.5
            sum_play_atk_dmg_b = hand_sum_b[:, 9]

            # Sum playable block (fallback when TURN.BLOCK_REACHABLE is absent)
            sum_play_blk_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(c_can_play & (c_tot_blk > 0.0), b_tok, sink_b_rows),
                torch.where(c_can_play & (c_tot_blk > 0.0), c_tot_blk, 0.0),
            )[:B]
            # TURN.BLOCK_REACHABLE is exact additional block reachable from hand when TURN exists
            max_total_blk_b = cur_block_b + torch.where(has_turn_b, turn_blk_reach_b, sum_play_blk_b)

            # Bound score min/max across playable Bound cards in hand
            max_bound_score_b = torch.full((B + sink_b,), -1e9, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_play_bound, b_tok, sink_b_rows),
                torch.where(c_play_bound, bound_score, -1e9),
                reduce="amax",
                include_self=True,
            )[:B]
            min_bound_score_b = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                0,
                torch.where(c_play_bound, b_tok, sink_b_rows),
                torch.where(c_play_bound, bound_score, 1e9),
                reduce="amin",
                include_self=True,
            )[:B]

            # Exact total EOT damage & true total threat (fixes KnowledgeDemon Disintegration omission!)
            total_eot_dmg_b = hand_eot_status_dmg_b + disint_amt_b
            true_total_threat_b = incoming_atk_b + total_eot_dmg_b
            true_hp_loss_now_b = (true_total_threat_b - cur_block_b).clamp_min(0.0)
            true_hp_loss_after_hand_b = (true_total_threat_b - max_total_blk_b).clamp_min(0.0)

            # ---- 8. BRANCH 1: Zone.HAND Ent.CARD (20 dims) ----
            cur_hp_t = cur_hp_b[b_tok]
            cur_blk_t = cur_block_b[b_tok]
            inc_atk_t = incoming_atk_b[b_tok]
            inc_hits_t = total_incoming_hits_b[b_tok]
            tot_threat_t = true_total_threat_b[b_tok]
            unblk_threat_t = true_hp_loss_now_b[b_tok]
            next_wither_t = next_wither_dmg_b[b_tok]

            # [0..2] Per-card Tainted net-block / suicide guard (InfestedPrism)
            tainted_stack = torch.where(c_aff_amt > 0.5, c_aff_amt, vital_spark_b[b_tok])
            tainted_added_dmg = torch.where(c_is_tainted, tainted_stack * inc_hits_t, 0.0)
            tainted_active = c_can_play & c_is_tainted & (tainted_added_dmg > 0.5)
            tainted_net_blk = c_tot_blk - tainted_added_dmg
            tainted_suicide = tainted_active & (
                (tot_threat_t + tainted_added_dmg) >= (cur_hp_t + cur_blk_t + c_tot_blk - 1e-4)
            )
            h_tainted_net_blk = torch.where(
                tainted_active, (tainted_net_blk / 10.0).clamp(-2.0, 2.0), 0.0
            )  # [0]
            h_tainted_sign = torch.where(
                tainted_suicide,
                -1.5,
                torch.where(
                    tainted_active,
                    torch.where(tainted_net_blk > 0.5, 1.0, -1.0),
                    0.0,
                ),
            )  # [1]
            h_tainted_suicide = tainted_suicide.float()  # [2]

            # [3..4] Per-card Bound (ChainsOfBindingPower) value rank & weak-lockout guard
            bound_multi = c_play_bound & (n_play_bound_b[b_tok] >= 1.5)
            b_max = max_bound_score_b[b_tok]
            b_min = min_bound_score_b[b_tok]
            b_span = b_max - b_min
            b_has_spread = bound_multi & (b_span > 1e-3)
            h_bound_rank = torch.where(
                b_has_spread,
                (2.0 * (bound_score - b_min) / b_span.clamp_min(1e-3) - 1.0).clamp(-1.0, 1.0),
                0.0,
            )  # [3]
            h_bound_lockout = torch.where(
                b_has_spread,
                torch.where(
                    bound_score >= b_max - 1e-3,
                    1.0,
                    torch.where(
                        bound_score < b_max - 2.0,
                        torch.where(c_is_basic, -1.5, -1.0),
                        -0.5,
                    ),
                ),
                0.0,
            )  # [4]

            # [5..9] Card-differentiated Aeonglass WP==1 + Convergence-Wither + Offering self-lethal + TheGambit
            c_kills_last_foe = (
                c_can_play
                & c_is_atk
                & has_killable_foe_b[b_tok]
                & (n_alive_foes_b[b_tok] <= 1.5)
                & (c_tot_dmg >= weakest_foe_ehp_b[b_tok] - 1e-4)
            )
            wp1_act = c_can_play & wp_is_one_b[b_tok]
            wp1_eot_lethal = (
                wp1_act
                & (~c_kills_last_foe)
                & ((tot_threat_t + next_wither_t) >= (cur_hp_t + cur_blk_t + c_tot_blk - 1e-4))
            )
            wp1_lifesaver = wp1_act & (
                c_kills_last_foe
                | ((c_tot_blk > next_wither_t + 0.5) & (unblk_threat_t > 0.5))
            )
            wp1_good_scale = wp1_act & (~wp1_eot_lethal) & (
                c_is_power | (c_forge_amt >= 6.0) | (c_tot_blk > next_wither_t + 0.5)
            )
            h_wp1_diff = torch.where(
                wp1_lifesaver,
                1.25,
                torch.where(
                    wp1_eot_lethal,
                    -1.5,
                    torch.where(wp1_good_scale, 0.5, torch.where(wp1_act, -1.0, 0.0)),
                ),
            )  # [5]
            h_wp1_lethal_warn = wp1_eot_lethal.float()  # [6]

            h_conv_wither = torch.where(
                c_can_play & (c_is_conv | c_is_eq) & (hand_wither_cnt_b[b_tok] > 0.5),
                -(hand_wither_dmg_b[b_tok] / 6.0).clamp(0.75, 2.0),
                0.0,
            )  # [7]

            h_self_hp_lethal = torch.where(
                c_can_play & (c_self_hp_loss > 0.5),
                torch.where(
                    c_self_hp_loss >= cur_hp_t - 1e-4,
                    -1.5,
                    torch.where(
                        ((cur_hp_t - c_self_hp_loss) <= 3.0) & (unblk_threat_t > 0.5),
                        -0.75,
                        0.0,
                    ),
                ),
                0.0,
            )  # [8]

            gambit_blk = torch.where(c_tot_blk > 0.5, c_tot_blk, torch.where(c_upg > 0, 75.0, 50.0))
            gambit_covers = (cur_blk_t + gambit_blk) >= (tot_threat_t - 1e-4)
            h_gambit_save = torch.where(
                c_can_play & c_is_gambit,
                torch.where(
                    gambit_covers & (unblk_threat_t > 0.5),
                    torch.where(
                        (unblk_threat_t >= cur_hp_t - 1e-4) | (unblk_threat_t >= 15.0),
                        2.0,
                        1.5,
                    ),
                    torch.where((~gambit_covers) & (inc_atk_t > 0.5), -1.0, 0.0),
                ),
                0.0,
            )  # [9]

            # [10..11] TestSubject P3 Intangible big-Attack/Star hold + P1 Enrage Skill guard
            h_intang_hold = torch.where(
                c_can_play & c_is_atk & all_foes_intang_b[b_tok],
                torch.where(
                    (c_star_cost >= 2.0) | c_is_comet | c_is_sb,
                    -1.5,
                    torch.where((c_dmg_shown >= 15.0) | c_is_hegemony, -1.0, 0.0),
                ),
                0.0,
            )  # [10]

            h_enrage_diff = torch.where(
                c_can_play & c_is_skill & (enrage_stacks_b[b_tok] > 0.5),
                torch.where(
                    c_tot_blk < 0.5,
                    -1.25,
                    torch.where(
                        unblk_threat_t >= cur_hp_t - 1e-4,
                        0.5,
                        torch.where(unblk_threat_t < 0.5, -0.6, 0.0),
                    ),
                ),
                0.0,
            )  # [11]

            # [12..14] WaterfallGiant AboutToBlow attack guard + SteamEruption block + CrashLanding 10-card Debris lock
            h_atb_atk_waste = torch.where(
                c_can_play & c_is_atk & all_foes_about_to_blow_b[b_tok] & (c_tot_blk < 0.5),
                torch.where(c_is_sb | (c_star_cost >= 1.5) | (c_ecost >= 1.5), -1.5, -1.0),
                0.0,
            )  # [12]

            h_steam_blk_prep = torch.where(
                c_can_play
                & (c_tot_blk > 0.5)
                & (has_about_to_blow_b[b_tok] | has_steam_eruption_b[b_tok])
                & (unblk_threat_t > 0.5),
                torch.where(
                    all_foes_about_to_blow_b[b_tok],
                    1.0,
                    (0.5 * (steam_eruption_sum_b[b_tok] / 50.0).clamp(0.0, 2.0)),
                ),
                0.0,
            )  # [13]

            h_cnt_t = hand_count_b[b_tok]
            debris_added = (10.0 - (h_cnt_t - 1.0)).clamp_min(0.0)
            hand_after_crash = (h_cnt_t - 1.0) + debris_added
            crash_lock = (
                c_can_play
                & c_is_crash
                & (retain_active_b[b_tok] | has_play_retain_card_b[b_tok])
                & (hand_after_crash >= 10.0 - 1e-4)
                & (debris_added >= 2.0)
            )
            retain_debris_lock = (
                c_can_play
                & (c_is_eq | c_is_conv)
                & ((hand_debris_cnt_b[b_tok] >= 3.0) | (has_play_crash_b[b_tok] & (h_cnt_t <= 7.0)))
            )
            h_crash_debris_lock = torch.where(
                crash_lock,
                torch.where(retain_active_b[b_tok], -1.5, -1.0),
                torch.where(retain_debris_lock, -1.0, 0.0),
            )  # [14]

            # [15..16] Sandpit >= 3 FRANTIC_ESCAPE over-play penalty
            sp_t = sandpit_amt_b[b_tok]
            has_sp_t = has_sandpit_b[b_tok]
            h_frantic_sp = torch.where(
                c_can_play & c_is_frantic & has_sp_t,
                torch.where(
                    sp_t <= 1.5,
                    1.5,
                    torch.where(sp_t < 2.5, 0.3, -1.0),
                ),
                0.0,
            )  # [15]
            h_sp_norm = torch.where(
                c_is_frantic & has_sp_t, ((sp_t - 2.0) / 3.0).clamp(-1.0, 1.5), 0.0
            )  # [16]

            # [17..19] SovereignBlade ordering guard (Forge + STR + VULN) + Disintegration EOT block urgency
            sb_hand_t = sb_in_hand_b[b_tok]
            h_sb_order = torch.where(
                sb_hand_t & has_sb_boost_before_sb_b[b_tok],
                torch.where(
                    c_is_sb & c_can_play,
                    -1.25,
                    torch.where(c_sb_boost_leaves_res, 1.25, 0.0),
                ),
                0.0,
            )  # [17]
            h_sb_str_vuln = torch.where(
                sb_hand_t & has_sb_str_vuln_before_sb_b[b_tok],
                torch.where(
                    c_is_sb & c_can_play,
                    -1.0,
                    torch.where(c_sb_str_vuln_leaves_res, 1.0, 0.0),
                ),
                0.0,
            )  # [18]
            h_true_eot_blk = torch.where(
                c_can_play & (c_tot_blk > 0.5) & (disint_amt_b[b_tok] > 0.5),
                (unblk_threat_t / cur_hp_t.clamp_min(1.0)).clamp(0.0, 2.0),
                0.0,
            )  # [19]

            hand_row_feats = torch.stack(
                [
                    h_tainted_net_blk,
                    h_tainted_sign,
                    h_tainted_suicide,
                    h_bound_rank,
                    h_bound_lockout,
                    h_wp1_diff,
                    h_wp1_lethal_warn,
                    h_conv_wither,
                    h_self_hp_lethal,
                    h_gambit_save,
                    h_intang_hold,
                    h_enrage_diff,
                    h_atb_atk_waste,
                    h_steam_blk_prep,
                    h_crash_debris_lock,
                    h_frantic_sp,
                    h_sp_norm,
                    h_sb_order,
                    h_sb_str_vuln,
                    h_true_eot_blk,
                ],
                dim=1,
            ) * is_hand.float().unsqueeze(1)

            hand_feats_bt = torch.zeros(
                (BT + sink_bt, REGENT_V2_HAND_NUMS), device=dev, dtype=torch.float32
            ).index_add(0, torch.where(is_hand, tok_idx, sink_bt_rows), hand_row_feats)[:BT]
            is_hand_bt = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_hand, tok_idx, sink_bt_rows), True
            )[:BT]
            hand_mask_bt = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).to(dtype)

            # ---- 9. BRANCH 2: Living Hittable Enemy Ent.CREATURE (12 dims) ----
            fc_row = foe_c_tok[tok_idx]
            has_fc_row = fc_row[:, 2] > 0.5
            e_dmg_reach = torch.where(has_fc_row, fc_row[:, 0], sum_play_atk_dmg_b[b_tok])
            e_inc_dmg = torch.where(has_fc_row, torch.maximum(fc_row[:, 1], cr_inc_dmg_tok[tok_idx]), cr_inc_dmg_tok[tok_idx])
            e_ehp_safe = foe_ehp_row.clamp_min(1.0)

            # [0..1] Direct Queen vs TorchHeadAmalgam (MinionPower) target contrast
            is_minion_any = is_amalgam_foe | (is_foe_alive & e_minion_row)
            q_m_pair = has_queen_b[b_tok] & has_minion_b[b_tok]
            generic_leader_minion = (~has_queen_b[b_tok]) & has_minion_b[b_tok] & has_non_minion_b[b_tok]
            e_queen_contrast = torch.where(
                q_m_pair,
                torch.where(is_queen_foe, 1.5, torch.where(is_minion_any, -1.5, 0.0)),
                torch.where(
                    generic_leader_minion,
                    torch.where(is_minion_any, -1.0, 1.0),
                    0.0,
                ),
            )  # [0]
            amalgam_hp_lost = (1.0 - (cr_hp.clamp_min(0.0) / cr_max_hp).clamp(0.0, 1.0))
            e_queen_kill_or_waste = torch.where(
                q_m_pair & is_queen_foe,
                torch.where(
                    e_dmg_reach >= foe_ehp_row - 1e-4,
                    1.5,
                    (e_dmg_reach / e_ehp_safe).clamp(0.0, 1.0),
                ),
                torch.where(
                    q_m_pair & is_minion_any,
                    -(0.5 + amalgam_hp_lost),
                    0.0,
                ),
            )  # [1]

            # [2..3] Crusher + Rocket CrabRagePower HP-parity guard
            other_cnt = (n_alive_foes_b[b_tok] - 1.0).clamp_min(1.0)
            partner_hp = ((sum_foe_hp_b[b_tok] - foe_hp_pos) / other_cnt).clamp_min(0.0)
            partner_ehp = ((sum_foe_ehp_b[b_tok] - foe_ehp_row) / other_cnt).clamp_min(0.0)
            crab_act = is_foe_alive & has_crab_rage_pair_b[b_tok]
            e_crab_parity = torch.where(
                crab_act,
                ((foe_hp_pos - partner_hp) / cr_max_hp).clamp(-1.5, 1.5),
                0.0,
            )  # [2]
            this_killable = (e_dmg_reach >= foe_ehp_row - 1e-4) & (foe_ehp_row > 0.0)
            partner_healthy = partner_ehp > (e_dmg_reach + 40.0)
            partner_killable = partner_ehp <= (e_dmg_reach + 1e-4)
            e_crab_kill_hazard = torch.where(
                crab_act,
                torch.where(
                    this_killable & partner_healthy,
                    -1.5,
                    torch.where(
                        partner_killable & (~this_killable) & (foe_ehp_row > e_dmg_reach + 40.0),
                        1.0,
                        torch.where(this_killable & partner_killable, 1.0, 0.0),
                    ),
                ),
                0.0,
            )  # [3]

            # [4..5] PhrogParasite InfestedPower kill-cancels-attack beacon
            is_infested_foe = is_foe_alive & (e_infested_row | is_phrog_foe)
            e_infested_kill_cancel = torch.where(
                is_infested_foe & (e_inc_dmg > 0.5),
                torch.where(
                    e_dmg_reach >= foe_ehp_row - 1e-4,
                    1.5,
                    (e_dmg_reach / e_ehp_safe).clamp(0.0, 1.0),
                ),
                0.0,
            )  # [4]
            e_infested_atk_threat = torch.where(
                is_infested_foe & (e_inc_dmg > 0.5),
                (e_inc_dmg / 20.0).clamp(0.0, 2.0),
                0.0,
            )  # [5]

            # [6..11] Boss/elite mechanic owner tags
            e_ts_enrage = torch.where(
                e_enrage_row > 0.5,
                ((e_enrage_row / 3.0) * torch.where(is_ts_foe, 1.25, 1.0)).clamp(0.0, 2.0),
                0.0,
            )  # [6]
            e_intang_tag = (e_intang_row > 0.5).float()  # [7]
            e_atb_tag = is_atb_foe.float()  # [8]
            e_steam_tag = torch.where(
                (e_steam_row > 0.5) | (is_waterfall_foe & is_atb_foe),
                torch.where(e_steam_row > 0.5, (e_steam_row / 50.0).clamp(0.0, 2.5), 1.0),
                0.0,
            )  # [9]
            rnd_tok = combat_round_b[b_tok]
            kd_curse_turn = (rnd_tok == 1.0) | (rnd_tok == 5.0) | (rnd_tok == 9.0)
            e_kd_disint_tag = torch.where(
                is_kd_foe,
                (disint_amt_b[b_tok] / 10.0).clamp(0.0, 2.5)
                + torch.where(kd_curse_turn & (disint_amt_b[b_tok] < 0.5), 0.5, 0.0),
                0.0,
            )  # [10]
            e_vspark_tag = torch.where(
                e_vspark_row > 0.5,
                ((e_vspark_row * inc_hits_t.clamp_min(1.0)) / 15.0).clamp(0.0, 2.5),
                0.0,
            )  # [11]

            cr_row_feats = torch.stack(
                [
                    e_queen_contrast,
                    e_queen_kill_or_waste,
                    e_crab_parity,
                    e_crab_kill_hazard,
                    e_infested_kill_cancel,
                    e_infested_atk_threat,
                    e_ts_enrage,
                    e_intang_tag,
                    e_atb_tag,
                    e_steam_tag,
                    e_kd_disint_tag,
                    e_vspark_tag,
                ],
                dim=1,
            ) * is_foe_alive.float().unsqueeze(1)

            cr_feats_bt = torch.zeros(
                (BT + sink_bt, REGENT_V2_CR_NUMS), device=dev, dtype=torch.float32
            ).index_add(0, torch.where(is_foe_alive, tok_idx, sink_bt_rows), cr_row_feats)[:BT]
            is_foe_bt = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_foe_alive, tok_idx, sink_bt_rows), True
            )[:BT]
            cr_mask_bt = (is_foe_bt & (cr_feats_bt.abs().sum(dim=-1) > 0.0)).to(dtype)

            # ---- 10. BRANCH 3: Acting-Seat Combat Usable Ent.POTION (10 dims, excludes FAIRY) ----
            p_pid = torch.where(types == int(Ent.POTION), raw[:, self._p_pid].long(), 0).clamp(
                0, self._potion_table.shape[0] - 1
            )
            p_is_fairy = (
                ((self._id_pot_fairy > 0) & (p_pid == self._id_pot_fairy))
                | (self._potion_table[p_pid, _SP_IS_FAIRY] > 0.5)
            )
            is_pot_active = (
                (types == int(Ent.POTION))
                & tok_ok
                & in_combat_tok
                & (raw[:, self._p_zone] == int(ItemZone.OWNED))
                & (raw[:, self._p_seat].long() == act_seat_tok)
                & ((raw[:, self._p_flags] & int(PotionFlag.USABLE)) != 0)
                & (~p_is_fairy)
            )
            ps = self._potion_table[p_pid]
            pt_var = var_tok[tok_idx]
            pt_blk_raw = torch.where(pt_var[:, 2] > 0.0, pt_var[:, 2], ps[:, _SP_BLK_BASE])
            pt_blk_eff = torch.where(ps[:, _SP_IS_FORTIFIER] > 0.5, 2.0 * cur_blk_t, pt_blk_raw)
            pt_heal_eff = ps[:, _SP_HEAL_PCT] * max_hp_b[b_tok] + ps[:, _SP_HEAL_FLAT]
            pt_dmg_eff = torch.where(pt_var[:, 0] > 0.0, pt_var[:, 0], ps[:, _SP_DMG_BASE])
            pt_is_blk_surv = ps[:, _SP_IS_BLOCK_OR_SURV] > 0.5
            pt_is_dmg = (ps[:, _SP_IS_DMG] > 0.5) | (pt_dmg_eff > 0.0)
            pt_is_extra_turn = ps[:, _SP_IS_EXTRA_TURN] > 0.5
            pt_is_draw_en_search = ps[:, _SP_IS_DRAW_EN_SEARCH] > 0.5

            true_lethal_now_t = (unblk_threat_t >= cur_hp_t - 1e-4) & (tot_threat_t > 0.5)
            true_lethal_unav_t = (true_hp_loss_after_hand_b[b_tok] >= cur_hp_t - 1e-4) & (tot_threat_t > 0.5)
            disint_t = disint_amt_b[b_tok]
            non_disint_loss_t = (inc_atk_t + hand_eot_status_dmg_b[b_tok] - cur_blk_t).clamp_min(0.0)
            disint_pushes_lethal_t = (disint_t > 0.5) & true_lethal_now_t & (non_disint_loss_t < cur_hp_t - 1e-4)

            p_f0_lethal_now = true_lethal_now_t.float()  # [0]
            p_f1_lethal_unav = true_lethal_unav_t.float()  # [1]
            p_f2_disint_share = (
                (disint_t / cur_hp_t.clamp_min(1.0)).clamp(0.0, 2.0)
                + torch.where(disint_pushes_lethal_t, 0.5, 0.0)
            )  # [2]
            p_f3_loss_ratio = (unblk_threat_t / cur_hp_t.clamp_min(1.0)).clamp(0.0, 2.5)  # [3]
            pt_surv_covers = (pt_blk_eff + pt_heal_eff) >= (unblk_threat_t - cur_hp_t + 1.0)
            p_f4_surv_saves = torch.where(
                true_lethal_now_t & pt_is_blk_surv,
                torch.where(pt_surv_covers, 1.5, 1.0),
                0.0,
            )  # [4]
            p_f5_blk_heal_cov = torch.where(
                (unblk_threat_t > 0.5) & ((pt_blk_eff + pt_heal_eff) > 0.0),
                ((pt_blk_eff + pt_heal_eff) / unblk_threat_t.clamp_min(1.0)).clamp(0.0, 2.0),
                0.0,
            )  # [5]
            p_f6_dmg_kills_save = (
                pt_is_dmg
                & has_killable_foe_b[b_tok]
                & (pt_dmg_eff >= weakest_foe_ehp_b[b_tok] - 1e-4)
                & (true_lethal_now_t | (n_alive_foes_b[b_tok] <= 1.5))
            ).float()  # [6]
            p_f7_extra_turn = (
                pt_is_extra_turn & (true_lethal_now_t | (unblk_threat_t >= 0.4 * cur_hp_t))
            ).float()  # [7]
            p_f8_draw_en_lifeline = (pt_is_draw_en_search & true_lethal_unav_t).float()  # [8]
            p_f9_tot_eot_norm = (total_eot_dmg_b[b_tok] / 25.0).clamp(0.0, 2.5)  # [9]

            pot_row_feats = torch.stack(
                [
                    p_f0_lethal_now,
                    p_f1_lethal_unav,
                    p_f2_disint_share,
                    p_f3_loss_ratio,
                    p_f4_surv_saves,
                    p_f5_blk_heal_cov,
                    p_f6_dmg_kills_save,
                    p_f7_extra_turn,
                    p_f8_draw_en_lifeline,
                    p_f9_tot_eot_norm,
                ],
                dim=1,
            ) * is_pot_active.float().unsqueeze(1)

            pot_feats_bt = torch.zeros(
                (BT + sink_bt, REGENT_V2_POT_NUMS), device=dev, dtype=torch.float32
            ).index_add(0, torch.where(is_pot_active, tok_idx, sink_bt_rows), pot_row_feats)[:BT]
            is_pot_bt = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_pot_active, tok_idx, sink_bt_rows), True
            )[:BT]
            pot_mask_bt = (is_pot_bt & (pot_feats_bt.abs().sum(dim=-1) > 0.0)).to(dtype)

            # ---- 11. BRANCH 4: Kind.REST Ent.OPTION (dims 0..4) & KD Zone.CHOICE Ent.CARD (dims 5..9) ----
            # Disjoint Slice A: Kind.REST unlocked OptionKind.REST_OPTION
            is_opt = (types == int(Ent.OPTION)) & tok_ok
            opt_unlocked = (raw[:, self._opt_flags].long() & int(OptionFlag.LOCKED)) == 0
            is_rest_opt = (
                is_opt
                & is_rest_b[b_tok]
                & (raw[:, self._opt_kind].long() == int(OptionKind.REST_OPTION))
                & opt_unlocked
            )
            rest_kid = raw[:, self._opt_key].long() - self._rest_opt_off
            is_opt_heal = is_rest_opt & (self._id_rest_heal > 0) & (rest_kid == self._id_rest_heal)
            is_opt_kindle = is_rest_opt & (self._id_rest_kindle > 0) & (rest_kid == self._id_rest_kindle)
            is_opt_smith = is_rest_opt & (self._id_rest_smith > 0) & (rest_kid == self._id_rest_smith)
            has_legal_heal_b = (
                torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_opt_heal, b_tok, sink_b_rows), is_opt_heal.float()
                )[:B]
                > 0.5
            )
            fl_b = total_floor_b
            near_boss_b = (
                ((fl_b >= 13.5) & (fl_b <= 16.5))
                | ((fl_b >= 30.5) & (fl_b <= 34.5))
                | ((fl_b >= 44.5) & (fl_b <= 47.5))
            )
            low_hp_b = hp_ratio_b < 0.50
            hp_def_50_b = (0.50 - hp_ratio_b).clamp(0.0, 0.50) * 2.0
            boss_amp_b = torch.where(near_boss_b, 1.5, 1.0)

            rest_guard_act = is_rest_opt & has_legal_heal_b[b_tok]
            low_hp_t = low_hp_b[b_tok]
            boss_amp_t = boss_amp_b[b_tok]
            near_boss_t = near_boss_b[b_tok]
            hp_def_t = hp_def_50_b[b_tok]
            r_sign = torch.where(is_opt_heal, 1.0, -1.0)

            oc_0_low_hp_vs = torch.where(rest_guard_act & low_hp_t, r_sign * boss_amp_t, 0.0)  # [0]
            oc_1_kindle_low = torch.where(is_opt_kindle & rest_guard_act & low_hp_t, -boss_amp_t, 0.0)  # [1]
            oc_2_smith_low = torch.where(is_opt_smith & rest_guard_act & low_hp_t, -boss_amp_t, 0.0)  # [2]
            oc_3_boss_def = torch.where(rest_guard_act & near_boss_t & low_hp_t, r_sign * hp_def_t, 0.0)  # [3]
            oc_4_hp_center = torch.where(
                rest_guard_act, ((0.50 - hp_ratio_b[b_tok]).clamp(-0.5, 0.5) * 2.0) * r_sign, 0.0
            )  # [4]

            # Disjoint Slice B: KnowledgeDemon Zone.CHOICE Ent.CARD
            is_kd_choice = is_choice & (c_is_kd_disint | c_is_kd_mind_rot | c_is_kd_sloth | c_is_kd_waste_away)
            is_r1_t = combat_round_b[b_tok] <= 2.5
            has_disint_t = disint_amt_b[b_tok] > 0.5
            oc_5_kd_pref = torch.where(
                is_kd_choice,
                torch.where(
                    c_is_kd_disint,
                    torch.where(is_r1_t | has_disint_t, -2.0, -1.5),
                    torch.where(
                        c_is_kd_mind_rot,
                        1.5,
                        torch.where(c_is_kd_waste_away, 0.5, -0.5),
                    ),
                ),
                0.0,
            )  # [5]
            oc_6_r1_disint = (is_kd_choice & c_is_kd_disint & is_r1_t).float()  # [6]
            oc_7_stack_disint = torch.where(
                is_kd_choice & c_is_kd_disint,
                (disint_amt_b[b_tok] / 6.0).clamp(0.0, 2.5),
                torch.where(is_kd_choice & (c_is_kd_mind_rot | c_is_kd_waste_away) & has_disint_t, 1.0, 0.0),
            )  # [7]
            oc_8_low_hp_disint = torch.where(
                is_kd_choice & c_is_kd_disint,
                ((1.0 - hp_ratio_b[b_tok]).clamp(0.0, 1.0) * 1.5),
                0.0,
            )  # [8]
            oc_9_r1_mindrot = (is_kd_choice & c_is_kd_mind_rot & is_r1_t).float()  # [9]

            is_oc_active = is_rest_opt | is_kd_choice
            oc_row_feats = torch.stack(
                [
                    oc_0_low_hp_vs,
                    oc_1_kindle_low,
                    oc_2_smith_low,
                    oc_3_boss_def,
                    oc_4_hp_center,
                    oc_5_kd_pref,
                    oc_6_r1_disint,
                    oc_7_stack_disint,
                    oc_8_low_hp_disint,
                    oc_9_r1_mindrot,
                ],
                dim=1,
            ) * is_oc_active.float().unsqueeze(1)

            oc_feats_bt = torch.zeros(
                (BT + sink_bt, REGENT_V2_OPT_CHOICE_NUMS), device=dev, dtype=torch.float32
            ).index_add(0, torch.where(is_oc_active, tok_idx, sink_bt_rows), oc_row_feats)[:BT]
            is_oc_bt = torch.zeros(BT + sink_bt, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_oc_active, tok_idx, sink_bt_rows), True
            )[:BT]
            oc_mask_bt = (is_oc_bt & (oc_feats_bt.abs().sum(dim=-1) > 0.0)).to(dtype)

        return (
            hand_feats_bt.to(dtype),
            hand_mask_bt,
            cr_feats_bt.to(dtype),
            cr_mask_bt,
            pot_feats_bt.to(dtype),
            pot_mask_bt,
            oc_feats_bt.to(dtype),
            oc_mask_bt,
        )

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
    ) -> Tensor:
        """Apply zero-init 4-branch Regent Control v2 causal residuals onto ``P_tok`` (``(BT, d)``)."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            h_f, h_m, e_f, e_m, p_f, p_m, oc_f, oc_m = pre_feats
        else:
            h_f, h_m, e_f, e_m, p_f, p_m, oc_f, oc_m = self.extract_features(
                types, raw, rel, dest, B, T, dtype
            )

        p_dt = P_tok.dtype
        h_h = F.gelu(self.hand_in(self.hand_ln(h_f)), approximate="tanh")
        e_h = F.gelu(self.cr_in(self.cr_ln(e_f)), approximate="tanh")
        p_h = F.gelu(self.pot_in(self.pot_ln(p_f)), approximate="tanh")
        oc_h = F.gelu(self.opt_choice_in(self.opt_choice_ln(oc_f)), approximate="tanh")

        delta = (
            self.hand_out(h_h).to(p_dt) * h_m.to(p_dt).unsqueeze(-1)
            + self.cr_out(e_h).to(p_dt) * e_m.to(p_dt).unsqueeze(-1)
            + self.pot_out(p_h).to(p_dt) * p_m.to(p_dt).unsqueeze(-1)
            + self.opt_choice_out(oc_h).to(p_dt) * oc_m.to(p_dt).unsqueeze(-1)
        )
        return P_tok + delta
