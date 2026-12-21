"""Zero-initialized Necrobinder Control v2 residual module (``model.necro_control_v2``).

Stacks cleanly ON TOP OF ``NecroControlV1Module`` (keeping ALL trained ``necro_control_v1`` weights
and AdamW optimizer moments 100% untouched and preserved, zero schema/tokenizer changes, zero C#
rebuilds, exact ``0.0`` Step-0 forward parity) using two compact zero-init 2-layer residual MLPs
(``LayerNorm(F, elementwise_affine=False) -> Linear(F, H) -> GELU(tanh) -> zero-init Linear(H, d_model, bias=False)``):

1. **Combat Acting-Seat ``Zone.HAND`` ``Ent.CARD`` tokens (28 dims -> 64 -> ``d_model``)**:
   - **Blind Spot 1 — ``LETHALITY_POWER`` First-Attack Ordering (``LethalityPower.cs:17-48``)**:
     ``LethalityPower`` multiplies every hit of the player's FIRST Attack card played this turn by
     ``1 + Amount / 100`` (armed iff ``LETHALITY_POWER > 0`` and ``SeatCol.ATTACKS_PLAYED_TURN == 0``),
     and is consumed on the first Attack played (including 0-cost/Osty pokes). Computes exact armed
     scalar, exact post-cap bonus damage (multi-hit ``Eradicate``/``PullFromBelow``/``Rattle`` & AoE
     aware, zeroed when Osty is dead on OstyAttack or when all living foes are ``Slippery``/``Intangible``
     so it NEVER conflicts with strip-first!), signed ``[-1, +1]`` ordering (``+1`` best big Attack,
     ``-1`` weak poke while a better Attack is playable), and relative damage ratio.
   - **Blind Spot 2 — ``SLIPPERY_POWER`` / ``INTANGIBLE_POWER`` Single-Hit & Doom-Cap Guard
     (``SlipperyPower.cs:19-39``, ``IntangiblePower.cs:19-49``, ``Vantom.cs:62,104``, ``DamageResult.cs:21``,
     ``BlightStrike.cs:36``, ``ReaperFormPower.cs:57-64``)**:
     Extracts living-enemy ``SLIPPERY_POWER`` & ``INTANGIBLE_POWER``. Emits signed strip-first ordering
     (``+1`` on cheap 0-1 cost / Osty-poke strippers like ``Strike``/``SweepingGaze``/``Fetch``/``RightHandHand``,
     ``-1`` on heavy single-hit / ``Retain`` Attacks like ``Reap``/``Eradicate``/``BlightStrike``/``Defile``/``Unleash``
     while a cheaper stripper is playable — critical at ``SLIPPERY == 1``!), continuous capped waste
     penalty, and exact ``BlightStrike`` / ``ReaperForm`` Doom cap delta (``DamageResult.TotalDamage``
     capped to ``1`` unblocked damage per hit under ``Slippery``/``Intangible``).
   - **Blind Spot 3 — Unpowered / Unblockable / ``SANDPIT`` Lethal-Order Guard
     (``DisintegrationPower.cs:19-26``, ``ConstrictPower.cs:19-25``, ``Burn.cs:18``, ``Infection.cs:20``,
     ``Wither.cs:56``, ``Beckon.cs:26``, ``SandpitPower.cs:70-124``, ``FranticEscape.cs:37-46``,
     ``DoomPower.cs:51-57``, ``EndOfDays.cs:44-48``)**:
     Models exact EOT blockable unpowered damage bypassing Osty ``DieForYouPower``
     (``max(tc6_unpow, Disintegration + Constrict + Burn + Infection + Wither)``), exact UNBLOCKABLE
     ``Beckon`` HP loss in hand (``ValueProp.Unblockable | Unpowered``, 6 HP each bypassing BOTH Block
     and Osty), player-EOT lethal flag & block-coverage / ``Beckon``-play / direct-kill urgency, plus
     ``TheInsatiable``'s ``SANDPIT_POWER`` countdown: ``SandpitPower`` decrements and force-kills Player
     & Osty at ``AfterSideTurnStartLate(Enemy)`` BEFORE ``DoomPower`` fires at ``BeforeSideTurnEnd(Enemy)``,
     so at ``SANDPIT == 1`` ONLY ``FranticEscape`` (``+1`` Sandpit push-back) or immediate direct kill
     (Attacks / ``TimesUp`` / ``EndOfDays``) saves the run — pure Block and non-immediate Doom DO NOT!
   - **Blind Spot 4 — ``RIGHT_HAND_HAND`` Bounce + ``FLATTEN`` / ``RATTLE`` Osty-Attack Sequencing
     (``RightHandHand.cs:44-54``, ``Flatten.cs:64-81``, ``Rattle.cs:30-34``)**:
     Bonus on playable ``>=2``-cost (or X-cost with ``energy >= 2``) cards when ``RightHandHand`` is in
     Discard; signed ``+1`` on ``RightHandHand`` / ``-1`` on ``>=2``-cost cards when both are playable in
     Hand; signed ``+1`` on other playable non-killer OstyAttacks / ``-1`` on unreduced ``Flatten(2)``
     (reduces ``Flatten`` to 0 cost even when ``energy < 2``); signed ``+1`` on affordable other playable
     non-killer OstyAttacks / ``-1`` on playable ``Rattle`` (adds ``+1`` hit while still affording ``Rattle``).
   - **Blind Spot 5 — ``ENFEEBLING_TOUCH`` 0-Attack Guard & Multi-Hit Value
     (``EnfeeblingTouch.cs:17-33``, ``EnfeeblingTouchPower.cs:5-10``, ``TemporaryStrengthPower.cs:117-138``)**:
     Strong negative waste signal on ``ENFEEBLING_TOUCH`` when ZERO enemies have an attack intent this
     turn (temp Strength-down expires at enemy EOT!) or when all attackers have Artifact; exact damage
     prevented (``min(per_hit, 8/11) * hits``), multi-hit amplification, and lethal-save bonus when
     non-Artifact enemies are attacking.

2. **Living Hittable Enemy ``Ent.CREATURE`` tokens (12 dims -> 48 -> ``d_model``)**:
   - Per-enemy ``SLIPPERY_POWER`` stack, ``SLIPPERY == 1`` strip-target flag, ``INTANGIBLE_POWER`` active,
     ``BlightStrike``/``ReaperForm`` Doom-capped warning, ``SANDPIT_POWER`` countdown urgency,
     ``SANDPIT == 1`` emergency & Doom-won't-save override flags, ``ENFEEBLING_TOUCH`` damage-saved &
     multi-hit vs 0-attack target value, ``LETHALITY_POWER`` high-value non-capped & exact 1-hit lethal
     target flags, and direct-kill target under EOT unpowered lethal or ``SANDPIT == 1``.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python loops
over ``B``/``T``, ZERO ``F.pad(..., T-1)``, ZERO hardcoded raw vocab IDs) so forward/backward execute
identically under eager CPU/CUDA, ``torch.compile(fullgraph=True, dynamic=True)``, and ``CompiledSpireNet``.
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
    G,
    HandFlag,
    IntentCol,
    ItemZone,
    PowerCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    TurnCalc6Col,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

NECRO_CONTROL_V2_INIT_SEED = 0x4E454332  # "NEC2"
NECRO2_HAND_NUMS = 28
NECRO2_CRE_NUMS = 12
NECRO2_HAND_HIDDEN = 64
NECRO2_CRE_HIDDEN = 48
_NC2_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on non-matching rows)

# CardKeyword bit positions in CardCol.KEYWORD_BITS (schema.py: bit (k-1) = CardKeyword k, k=1..7)
_KW_RETAIN_BIT = 1 << 4

# Static per-card float table columns (14 cols, built strictly from catalog/vocab — zero hardcoded raw IDs)
_C2_IS_ATTACK = 0      # CardType == Attack
_C2_IS_SKILL = 1       # CardType == Skill
_C2_IS_AOE = 2         # TargetType == AllEnemies
_C2_REQ_OSTY = 3       # Osty.CheckMissingWithAnim cards (whiff for 0 when Osty dead)
_C2_IS_OSTY_ATK = 4    # Non-killer OstyAttack cards (excludes BONE_SHARDS which kills Osty)
_C2_IS_SACRIFICE = 5   # SACRIFICE (3 * Osty.MaxHp Block + kill Osty)
_C2_IS_BONESHARDS = 6  # BONE_SHARDS (9/12 AoE + 9/12 Block + kill Osty)
_C2_DMG_U0 = 7         # Catalog base Damage / OstyDamage / CalculatedDamage (u0)
_C2_DMG_U1 = 8         # Catalog base Damage / OstyDamage / CalculatedDamage (u1)
_C2_BLK_U0 = 9         # Catalog base Block / CalculatedBlock (u0)
_C2_BLK_U1 = 10        # Catalog base Block / CalculatedBlock (u1)
_C2_DOOM_U0 = 11       # Catalog direct DoomPower amount (u0)
_C2_DOOM_U1 = 12       # Catalog direct DoomPower amount (u1)
_C2_IS_X_ATK = 13      # Known X-cost Attack fallback (ERADICATE; also checked dynamically via CostFlag.COSTS_X)
_N_C2_STATIC_COLS = 14

# Static per-card role bool table columns (12 cols, built strictly from vocab — zero hardcoded raw IDs)
_R2_BURN = 0
_R2_INFECTION = 1
_R2_WITHER = 2
_R2_BECKON = 3
_R2_FRANTIC_ESCAPE = 4
_R2_RIGHT_HAND_HAND = 5
_R2_FLATTEN = 6
_R2_RATTLE = 7
_R2_ENFEEBLING_TOUCH = 8
_R2_BLIGHT_STRIKE = 9
_R2_END_OF_DAYS = 10
_R2_TIMES_UP = 11
_N_C2_ROLE_COLS = 12

# Verified v0.114.0 Necrobinder card name sets (resolved via vocab; missing names safely ignored)
_OSTY_REQ_NAMES: frozenset[str] = frozenset({
    "SACRIFICE", "BONE_SHARDS", "FETCH", "FLATTEN", "HIGH_FIVE", "POKE", "PROTECTOR",
    "RATTLE", "RIGHT_HAND_HAND", "SIC_EM", "SNAP", "SQUEEZE", "SWEEPING_GAZE", "UNLEASH",
})
_DIRECT_DOOM_NAMES: frozenset[str] = frozenset({
    "DEATH", "DEATHBRINGER", "END_OF_DAYS", "NEGATIVE_PULSE", "NO_ESCAPE", "SCOURGE", "OBLIVION",
})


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


def build_necro_v2_card_tables(
    catalog: Catalog | None, n_card_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build static per-card float table ``(n_card_rows, 14)`` and role bool table ``(n_card_rows, 12)``."""
    tbl = np.zeros((n_card_rows, _N_C2_STATIC_COLS), dtype=np.float32)
    roles = np.zeros((n_card_rows, _N_C2_ROLE_COLS), dtype=np.bool_)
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
        ttype = str(l0.get("target_type") or "") if l0 is not None else ""

        if ctype == "Attack":
            tbl[cid, _C2_IS_ATTACK] = 1.0
        elif ctype == "Skill":
            tbl[cid, _C2_IS_SKILL] = 1.0
        if ttype == "AllEnemies":
            tbl[cid, _C2_IS_AOE] = 1.0

        is_sac = nm == "SACRIFICE"
        is_bs = nm == "BONE_SHARDS"
        is_osty_tag = "OstyAttack" in tags
        if (nm in _OSTY_REQ_NAMES) or is_osty_tag:
            tbl[cid, _C2_REQ_OSTY] = 1.0
        if is_osty_tag and not is_bs:
            tbl[cid, _C2_IS_OSTY_ATK] = 1.0
        if is_sac:
            tbl[cid, _C2_IS_SACRIFICE] = 1.0
        if is_bs:
            tbl[cid, _C2_IS_BONESHARDS] = 1.0

        dmg0 = _var_base(l0, "Damage", "OstyDamage", "CalculatedDamage", "CalculationBase")
        dmg1 = _var_base(l1, "Damage", "OstyDamage", "CalculatedDamage", "CalculationBase")
        if ctype == "Attack" and (dmg0 > 0.0 or dmg1 > 0.0):
            tbl[cid, _C2_DMG_U0] = dmg0
            tbl[cid, _C2_DMG_U1] = dmg1 if dmg1 > 0.0 else dmg0

        blk0 = _var_base(l0, "Block", "CalculatedBlock")
        blk1 = _var_base(l1, "Block", "CalculatedBlock")
        if blk0 > 0.0 or blk1 > 0.0:
            tbl[cid, _C2_BLK_U0] = blk0
            tbl[cid, _C2_BLK_U1] = blk1 if blk1 > 0.0 else blk0

        if nm in _DIRECT_DOOM_NAMES:
            d0 = _var_base(l0, "DoomPower", "CalculatedDoom", "CalculationBase")
            d1 = _var_base(l1, "DoomPower", "CalculatedDoom", "CalculationBase")
            tbl[cid, _C2_DOOM_U0] = d0
            tbl[cid, _C2_DOOM_U1] = d1 if d1 > 0.0 else d0

        if nm == "ERADICATE":
            tbl[cid, _C2_IS_X_ATK] = 1.0

        # Role booleans
        if nm == "BURN":
            roles[cid, _R2_BURN] = True
        elif nm == "INFECTION":
            roles[cid, _R2_INFECTION] = True
        elif nm == "WITHER":
            roles[cid, _R2_WITHER] = True
        elif nm == "BECKON":
            roles[cid, _R2_BECKON] = True
        elif nm == "FRANTIC_ESCAPE":
            roles[cid, _R2_FRANTIC_ESCAPE] = True
        elif nm == "RIGHT_HAND_HAND":
            roles[cid, _R2_RIGHT_HAND_HAND] = True
        elif nm == "FLATTEN":
            roles[cid, _R2_FLATTEN] = True
        elif nm == "RATTLE":
            roles[cid, _R2_RATTLE] = True
        elif nm == "ENFEEBLING_TOUCH":
            roles[cid, _R2_ENFEEBLING_TOUCH] = True
        elif nm == "BLIGHT_STRIKE":
            roles[cid, _R2_BLIGHT_STRIKE] = True
        elif nm == "END_OF_DAYS":
            roles[cid, _R2_END_OF_DAYS] = True
        elif nm == "TIMES_UP":
            roles[cid, _R2_TIMES_UP] = True

    return tbl, roles


def build_necro_v2_var_slot_table(vocab: Vocab | None, n_var_rows: int) -> np.ndarray:
    """Build static ``(n_var_rows, 6)`` float mask for ``[Damage, Block, Hits, HpLoss, StrengthLoss, Doom]``."""
    tbl = np.zeros((n_var_rows, 6), dtype=np.float32)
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
    for nm in ("HitCount", "CalculatedHits"):
        vid = v_idx.get(nm, 0)
        if 0 < vid < n_var_rows:
            tbl[vid, 2] = 1.0
    vid = v_idx.get("HpLoss", 0)
    if 0 < vid < n_var_rows:
        tbl[vid, 3] = 1.0
    vid = v_idx.get("StrengthLoss", 0)
    if 0 < vid < n_var_rows:
        tbl[vid, 4] = 1.0
    for nm in ("DoomPower", "CalculatedDoom"):
        vid = v_idx.get(nm, 0)
        if 0 < vid < n_var_rows:
            tbl[vid, 5] = 1.0
    return tbl


class NecroControlV2Module(nn.Module):
    """Zero-initialized Necrobinder Control v2 residual module stacked on top of :class:`NecroControlV1Module`."""

    _card_static: Tensor
    _card_roles: Tensor
    _var_slots: Tensor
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
        vocab = None if catalog is None else catalog.vocab

        # Static lookup buffers (non-persistent; rebuilt identically from vocab/catalog)
        c_tbl, c_roles = build_necro_v2_card_tables(catalog, self._n_card_rows)
        self.register_buffer("_card_static", torch.from_numpy(c_tbl), persistent=False)
        self.register_buffer("_card_roles", torch.from_numpy(c_roles), persistent=False)
        v_tbl = build_necro_v2_var_slot_table(vocab, self._n_var_rows)
        self.register_buffer("_var_slots", torch.from_numpy(v_tbl), persistent=False)

        # Vocab IDs (zero hardcoded raw integers; safe 0 fallback if absent)
        self._id_pw_lethality = _lookup_id(vocab, "power", "LETHALITY_POWER")
        self._id_pw_slippery = _lookup_id(vocab, "power", "SLIPPERY_POWER")
        self._id_pw_intangible = _lookup_id(vocab, "power", "INTANGIBLE_POWER")
        self._id_pw_disintegration = _lookup_id(vocab, "power", "DISINTEGRATION_POWER")
        self._id_pw_constrict = _lookup_id(vocab, "power", "CONSTRICT_POWER")
        self._id_pw_sandpit = _lookup_id(vocab, "power", "SANDPIT_POWER")
        self._id_pw_doom = _lookup_id(vocab, "power", "DOOM_POWER")
        self._id_pw_artifact = _lookup_id(vocab, "power", "ARTIFACT_POWER")
        self._id_pw_reaper_form = _lookup_id(vocab, "power", "REAPER_FORM_POWER")
        self._id_pw_shroud = _lookup_id(vocab, "power", "SHROUD_POWER")
        self._id_rel_chem_x = _lookup_id(vocab, "relic", "CHEMICAL_X")
        self._id_it_attack = _lookup_id(vocab, "enum:IntentType", "Attack")
        self._id_it_deathblow = _lookup_id(vocab, "enum:IntentType", "DeathBlow")

        # Resolved Osty pet creature model value
        mid_osty = _lookup_id(vocab, "monster", "OSTY")
        k_pet = int(CreatureKind.PET)
        self._osty_model_val = (
            int(layout.creature_off[k_pet]) + mid_osty
            if (mid_osty > 0 and k_pet < len(layout.creature_off))
            else -1
        )

        # Schema slot indices from TokenLayout
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)
        self._s_atks_played = layout.slot(Ent.SEAT, SeatCol.ATTACKS_PLAYED_TURN)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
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

        self._has_tc6 = Ent.TURN_CALC6 in layout.specs
        self._tc6_unpow = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.UNPOWERED_INCOMING_DMG) if self._has_tc6 else 0

        # 2 zero-init 2-layer residual MLPs: Hand (28 -> 64 -> d_model), Enemy Creature (12 -> 48 -> d_model)
        self.hand_ln = nn.LayerNorm(NECRO2_HAND_NUMS, elementwise_affine=False)
        self.hand_in = nn.Linear(NECRO2_HAND_NUMS, NECRO2_HAND_HIDDEN)
        self.hand_out = nn.Linear(NECRO2_HAND_HIDDEN, d_model, bias=False)

        self.cre_ln = nn.LayerNorm(NECRO2_CRE_NUMS, elementwise_affine=False)
        self.cre_in = nn.Linear(NECRO2_CRE_NUMS, NECRO2_CRE_HIDDEN)
        self.cre_out = nn.Linear(NECRO2_CRE_HIDDEN, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact final output projection parameter names (relative to this module) initialized to zero."""
        return ("hand_out.weight", "cre_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; ONLY final output weights start at exact zero."""
        g = torch.Generator().manual_seed(NECRO_CONTROL_V2_INIT_SEED)
        for in_l, out_l in (
            (self.hand_in, self.hand_out),
            (self.cre_in, self.cre_out),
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
        v_mask6 = self._var_slots[v_vid] * v_valid.float().unsqueeze(1)  # (Nv, 6)
        v_vals6 = v_mask6 * v_shown.unsqueeze(1)
        v_has = v_mask6.sum(dim=1) > 0.5
        sink_rows = BT + (torch.arange(Nv, device=dev) & (sink - 1))
        dst = torch.where(v_has, v_owner, sink_rows)
        return acc.scatter_reduce(
            0, dst.unsqueeze(1).expand(-1, 6), v_vals6, reduce="amax", include_self=True
        )

    def _accum_powers_and_intents(
        self,
        p_pw_b: Tensor,
        e_pw_tok: Tensor,
        e_sp_tok: Tensor,
        e_in_tok: Tensor,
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
            return p_pw_b, e_pw_tok, e_sp_tok, e_in_tok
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

        # Player powers: [lethality, disintegration, constrict, reaper_form, shroud]
        p_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_lethality), amt, 0.0),
                torch.where(_peq(self._id_pw_disintegration), amt, 0.0),
                torch.where(_peq(self._id_pw_constrict), amt, 0.0),
                torch.where(_peq(self._id_pw_reaper_form), amt, 0.0),
                torch.where(_peq(self._id_pw_shroud), amt, 0.0),
            ],
            dim=1,
        ) * pw_on_p.float().unsqueeze(1)
        p_pw_b = p_pw_b.index_add(0, torch.where(pw_on_p, b_row, sink_b_rows), p_vals)

        # Enemy powers: [slippery, intangible, doom, artifact]
        e_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_slippery), amt, 0.0),
                torch.where(_peq(self._id_pw_intangible), amt, 0.0),
                torch.where(_peq(self._id_pw_doom), amt, 0.0),
                torch.where(_peq(self._id_pw_artifact), amt, 0.0),
            ],
            dim=1,
        ) * pw_on_e.float().unsqueeze(1)
        e_pw_tok = e_pw_tok.index_add(0, torch.where(pw_on_e, own_safe, sink_bt_rows), e_vals)

        # Enemy SANDPIT_POWER countdown (amin over positive stacks; 999 = absent)
        is_sp = pw_on_e & _peq(self._id_pw_sandpit) & (amt > 0.0)
        e_sp_tok = e_sp_tok.scatter_reduce(
            0,
            torch.where(is_sp, own_safe, sink_bt_rows),
            torch.where(is_sp, amt, 999.0),
            reduce="amin",
            include_self=True,
        )

        # --- Ent.INTENT: [total_pow_dmg, total_atk_hits, enfeeb8_dmg_saved, enfeeb11_dmg_saved] ---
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
        in_vals = torch.stack(
            [
                in_dmg * in_hits,
                in_hits,
                torch.minimum(in_dmg, in_dmg.new_full((), 8.0)) * in_hits,
                torch.minimum(in_dmg, in_dmg.new_full((), 11.0)) * in_hits,
            ],
            dim=1,
        ) * is_atk_in.float().unsqueeze(1)
        e_in_tok = e_in_tok.index_add(0, torch.where(is_atk_in, own_safe, sink_bt_rows), in_vals)
        return p_pw_b, e_pw_tok, e_sp_tok, e_in_tok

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
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad feature & active-mask extraction for Hand and Living-Enemy Creature tokens.

        Returns ``(hand_feats, hand_mask, cre_feats, cre_mask)`` in ``dtype`` with shapes
        ``(BT, 28)``, ``(BT,)``, ``(BT, 12)``, ``(BT,)``.
        """
        dev = tok_types.device
        sink = _NC2_SINK if dev.type == "cuda" else 1
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)

            # --- 1. Global / Decision / Acting-Seat State ---
            is_glob_bt = tt == int(Ent.GLOBAL)
            in_combat_b = (
                torch.where(is_glob_bt, (tr[:, :, self._g_in_combat] == 1).long(), 0).sum(dim=1) > 0
            )
            in_combat_f = in_combat_b.float()
            round_b = torch.where(is_glob_bt, tr[:, :, self._g_round].float().clamp_min(1.0), 0.0).sum(dim=1)
            round_b = round_b.clamp_min(1.0)
            next_wither_dmg_b = 3.0 * (1.0 + torch.floor((round_b - 1.0).clamp_min(0.0) / 3.0))

            is_dec_bt = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)

            is_act_seat_bt = (tt == int(Ent.SEAT)) & (tr[:, :, self._s_seat].long() == act_seat_b1)
            seat_hp_b = torch.where(is_act_seat_bt, tr[:, :, self._s_hp].float().clamp_min(0.0), 0.0).sum(dim=1)
            seat_hp_safe_b = seat_hp_b.clamp_min(1.0)
            seat_blk_b = torch.where(is_act_seat_bt, tr[:, :, self._s_block].float().clamp_min(0.0), 0.0).sum(dim=1)
            seat_energy_b = torch.where(
                is_act_seat_bt, tr[:, :, self._s_energy].float().clamp_min(0.0), 0.0
            ).sum(dim=1)
            seat_atks_played_b = torch.where(
                is_act_seat_bt, tr[:, :, self._s_atks_played].float().clamp_min(0.0), 0.0
            ).sum(dim=1)

            # Chemical X relic (for X-cost Attack hit count, e.g. ERADICATE)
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

            # --- 2. Creature Classification (Acting Player, Acting Osty Pet, Living Hittable Enemies) ---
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

            is_living_foe_bt = (
                is_cre_bt
                & (cr_kind_bt == int(CreatureKind.ENEMY))
                & cr_alive_bt
                & cr_hit_bt
                & (cr_hp_bt > 0.0)
                & in_combat_b.unsqueeze(1)
            )

            # --- 3. Powers, Intents & TURN_CALC6 Unpowered ---
            is_act_player_flat = is_act_player_bt.reshape(BT)
            is_living_foe_flat = is_living_foe_bt.reshape(BT)

            p_pw_buf = torch.zeros((B + sink, 5), device=dev, dtype=torch.float32)
            e_pw_buf = torch.zeros((BT + sink, 4), device=dev, dtype=torch.float32)
            e_sp_buf = torch.full((BT + sink,), 999.0, device=dev, dtype=torch.float32)
            e_in_buf = torch.zeros((BT + sink, 4), device=dev, dtype=torch.float32)

            if kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0:
                p_pw_buf, e_pw_buf, e_sp_buf, e_in_buf = self._accum_powers_and_intents(
                    p_pw_buf, e_pw_buf, e_sp_buf, e_in_buf,
                    kid_types, kid_raw, kid_owner,
                    is_act_player_flat, is_living_foe_flat, act_seat_b,
                    T, BT, B, sink, dev,
                )
            if tok_owner is not None:
                p_pw_buf, e_pw_buf, e_sp_buf, e_in_buf = self._accum_powers_and_intents(
                    p_pw_buf, e_pw_buf, e_sp_buf, e_in_buf,
                    tok_types, tok_raw, tok_owner,
                    is_act_player_flat, is_living_foe_flat, act_seat_b,
                    T, BT, B, sink, dev,
                )

            p_pw_b = p_pw_buf[:B]
            p_lethality_b = p_pw_b[:, 0]
            p_disint_b = p_pw_b[:, 1]
            p_constrict_b = p_pw_b[:, 2]
            p_reaper_form_b = p_pw_b[:, 3]
            p_shroud_b = p_pw_b[:, 4]

            e_pw_bt = e_pw_buf[:BT].view(B, T, 4)
            e_slip_bt = e_pw_bt[:, :, 0]
            e_intang_bt = e_pw_bt[:, :, 1]
            e_doom_bt = e_pw_bt[:, :, 2]
            e_art_bt = e_pw_bt[:, :, 3]

            e_sp_raw_bt = e_sp_buf[:BT].view(B, T)
            e_has_sandpit_bt = is_living_foe_bt & (e_sp_raw_bt < 900.0)
            e_sandpit_bt = torch.where(e_has_sandpit_bt, e_sp_raw_bt, 0.0)

            e_in_bt = e_in_buf[:BT].view(B, T, 4)
            e_atk_dmg_bt = e_in_bt[:, :, 0]
            e_atk_hits_bt = e_in_bt[:, :, 1]
            e_enfeeb8_saved_bt = e_in_bt[:, :, 2]
            e_enfeeb11_saved_bt = e_in_bt[:, :, 3]

            # Optional TURN_CALC6 unpowered incoming damage
            tc6_unpow_b = torch.zeros(B, device=dev, dtype=torch.float32)
            if (
                self._has_tc6
                and kid_types is not None
                and kid_raw is not None
                and kid_owner is not None
                and kid_types.shape[0] > 0
            ):
                Nk = kid_types.shape[0]
                own_v = (kid_owner >= 0) & (kid_owner < BT)
                own_s = torch.where(own_v, kid_owner, 0)
                b_k = (own_s // T).clamp(0, B - 1)
                sk_b = B + (torch.arange(Nk, device=dev) & (sink - 1))
                is_tc6 = (kid_types == int(Ent.TURN_CALC6)) & own_v & is_act_player_flat[own_s]
                tc6_v = torch.where(is_tc6, kid_raw[:, self._tc6_unpow].float().clamp_min(0.0), 0.0)
                tc6_unpow_b = torch.zeros(B + sink, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_tc6, b_k, sk_b), tc6_v
                )[:B]

            # --- 4. Live Ent.VAR Values per Card Token: [dmg, blk, hits, hploss, strloss, doom] ---
            var_acc = torch.zeros((BT + sink, 6), device=dev, dtype=torch.float32)
            if var_types is not None and var_raw is not None and var_owner is not None and var_types.shape[0] > 0:
                var_acc = self._accum_card_vars(var_acc, var_types, var_raw, var_owner, BT, sink, dev)
            if tok_owner is not None:
                var_acc = self._accum_card_vars(var_acc, tok_types, tok_raw, tok_owner, BT, sink, dev)
            c_var_bt = var_acc[:BT].view(B, T, 6)
            c_live_dmg_bt = c_var_bt[:, :, 0]
            c_live_blk_bt = c_var_bt[:, :, 1]
            c_live_hits_bt = c_var_bt[:, :, 2]
            c_live_hploss_bt = c_var_bt[:, :, 3]
            c_live_strloss_bt = c_var_bt[:, :, 4]
            c_live_doom_bt = c_var_bt[:, :, 5]

            # --- 5. Card Classification (HAND / DISCARD) ---
            is_card_bt = tt == int(Ent.CARD)
            c_act_bt = is_card_bt & (tr[:, :, self._c_seat].long() == act_seat_b1)
            c_zone_bt = tr[:, :, self._c_zone]
            c_cnt_bt = tr[:, :, self._c_cnt].float().clamp_min(1.0)
            c_id_bt = tr[:, :, self._c_id].long().clamp(0, self._n_card_rows - 1)
            c_upg_bt = tr[:, :, self._c_upg] > 0
            c_ecost_bt = tr[:, :, self._c_ecost].float()
            c_cflags_bt = tr[:, :, self._c_cflags].int()
            c_kw_bt = tr[:, :, self._c_kw].int()
            c_hf_bt = tr[:, :, self._c_hflags].int()
            c_can_play_bt = (c_hf_bt & int(HandFlag.CAN_PLAY)) != 0
            c_glow_gold_bt = (c_hf_bt & int(HandFlag.GLOW_GOLD)) != 0
            c_costs_x_bt = (c_cflags_bt & int(CostFlag.COSTS_X)) != 0
            c_has_retain_bt = (c_kw_bt & _KW_RETAIN_BIT) != 0

            cs = self._card_static[c_id_bt]  # (B, T, 14)
            cr = self._card_roles[c_id_bt]   # (B, T, 12)

            is_hand_bt = c_act_bt & (c_zone_bt == int(Zone.HAND)) & in_combat_b.unsqueeze(1)
            is_disc_bt = c_act_bt & (c_zone_bt == int(Zone.DISCARD)) & in_combat_b.unsqueeze(1)
            is_hand_play_bt = is_hand_bt & c_can_play_bt

            is_attack_bt = cs[:, :, _C2_IS_ATTACK] > 0.5
            is_skill_bt = cs[:, :, _C2_IS_SKILL] > 0.5
            is_aoe_bt = cs[:, :, _C2_IS_AOE] > 0.5
            req_osty_bt = cs[:, :, _C2_REQ_OSTY] > 0.5
            is_osty_atk_bt = cs[:, :, _C2_IS_OSTY_ATK] > 0.5
            is_sac_bt = cs[:, :, _C2_IS_SACRIFICE] > 0.5
            is_bs_bt = cs[:, :, _C2_IS_BONESHARDS] > 0.5
            is_killer_bt = is_sac_bt | is_bs_bt
            is_x_atk_bt = is_attack_bt & (c_costs_x_bt | (cs[:, :, _C2_IS_X_ATK] > 0.5))

            is_burn_bt = cr[:, :, _R2_BURN]
            is_infection_bt = cr[:, :, _R2_INFECTION]
            is_wither_bt = cr[:, :, _R2_WITHER]
            is_beckon_bt = cr[:, :, _R2_BECKON]
            is_frantic_bt = cr[:, :, _R2_FRANTIC_ESCAPE]
            is_rhh_bt = cr[:, :, _R2_RIGHT_HAND_HAND]
            is_flatten_bt = cr[:, :, _R2_FLATTEN]
            is_rattle_bt = cr[:, :, _R2_RATTLE]
            is_enfeeb_bt = cr[:, :, _R2_ENFEEBLING_TOUCH]
            is_blight_bt = cr[:, :, _R2_BLIGHT_STRIKE]
            is_eod_bt = cr[:, :, _R2_END_OF_DAYS]
            is_times_up_bt = cr[:, :, _R2_TIMES_UP]

            # --- 6. Enemy-Level Summaries (Slippery / Intangible / Sandpit / EnfeeblingTouch / HP) ---
            n_foes_b = is_living_foe_bt.float().sum(dim=1)
            foe_has_slip_bt = is_living_foe_bt & (e_slip_bt > 0.5)
            foe_has_intang_bt = is_living_foe_bt & (e_intang_bt > 0.5)
            foe_capped_bt = foe_has_slip_bt | foe_has_intang_bt
            foe_uncapped_bt = is_living_foe_bt & (~foe_capped_bt)
            foe_has_art_bt = is_living_foe_bt & (e_art_bt > 0.5)

            n_slip_foes_b = foe_has_slip_bt.float().sum(dim=1)
            n_intang_foes_b = foe_has_intang_bt.float().sum(dim=1)
            n_capped_foes_b = foe_capped_bt.float().sum(dim=1)
            n_uncapped_foes_b = foe_uncapped_bt.float().sum(dim=1)
            n_art_foes_b = foe_has_art_bt.float().sum(dim=1)

            any_foe_slip_b = n_slip_foes_b > 0.5
            all_foes_slip_b = (n_foes_b > 0.5) & (n_slip_foes_b >= n_foes_b - 0.5)
            any_foe_intang_b = n_intang_foes_b > 0.5
            all_foes_intang_b = (n_foes_b > 0.5) & (n_intang_foes_b >= n_foes_b - 0.5)
            all_foes_capped_b = (n_foes_b > 0.5) & (n_capped_foes_b >= n_foes_b - 0.5)
            any_foe_art_b = n_art_foes_b > 0.5
            all_foes_art_b = (n_foes_b > 0.5) & (n_art_foes_b >= n_foes_b - 0.5)

            min_slip_raw_b = torch.where(foe_has_slip_bt, e_slip_bt, 999.0).amin(dim=1)
            min_slip_b = torch.where(any_foe_slip_b, min_slip_raw_b, 0.0)
            slip_is_one_b = any_foe_slip_b & (min_slip_raw_b <= 1.5)
            min_capped_foe_blk_b = torch.where(foe_capped_bt, cr_blk_bt, 999.0).amin(dim=1)
            min_capped_foe_blk_b = torch.where(n_capped_foes_b > 0.5, min_capped_foe_blk_b, 0.0)

            sandpit_min_raw_b = torch.where(e_has_sandpit_bt, e_sp_raw_bt, 999.0).amin(dim=1)
            has_sandpit_b = sandpit_min_raw_b < 900.0
            sandpit_min_b = torch.where(has_sandpit_b, sandpit_min_raw_b, 0.0)
            sandpit_is_one_b = has_sandpit_b & (sandpit_min_raw_b <= 1.5)
            sandpit_is_two_b = has_sandpit_b & (sandpit_min_raw_b > 1.5) & (sandpit_min_raw_b <= 2.5)
            sandpit_foe_ehp_b = torch.where(
                e_has_sandpit_bt, cr_hp_bt + cr_blk_bt, 0.0
            ).amax(dim=1).clamp_min(1.0)
            sandpit_foe_doom_b = torch.where(e_has_sandpit_bt, e_doom_bt, 0.0).amax(dim=1)
            sandpit_foe_hp_b = torch.where(e_has_sandpit_bt, cr_hp_bt, 0.0).amax(dim=1)
            sandpit_foe_has_art_b = (e_has_sandpit_bt & foe_has_art_bt).any(dim=1)

            total_foe_ehp_b = torch.where(is_living_foe_bt, cr_hp_bt + cr_blk_bt, 0.0).sum(dim=1).clamp_min(1.0)
            max_foe_doom_b = torch.where(is_living_foe_bt, e_doom_bt, 0.0).amax(dim=1)
            foe_already_doomed_bt = is_living_foe_bt & (e_doom_bt > 0.0) & (e_doom_bt >= cr_hp_bt)
            # Enemy attack intent summary
            foe_is_atk_bt = is_living_foe_bt & ((e_atk_hits_bt > 0.5) | (e_atk_dmg_bt > 0.5))
            n_atk_foes_b = foe_is_atk_bt.float().sum(dim=1)
            foe_atk_no_art_bt = foe_is_atk_bt & (~foe_has_art_bt)
            any_atk_no_art_b = foe_atk_no_art_bt.any(dim=1)
            max_enfeeb8_saved_b = torch.where(foe_atk_no_art_bt, e_enfeeb8_saved_bt, 0.0).amax(dim=1)
            max_enfeeb11_saved_b = torch.where(foe_atk_no_art_bt, e_enfeeb11_saved_bt, 0.0).amax(dim=1)
            max_non_art_atk_hits_b = torch.where(foe_atk_no_art_bt, e_atk_hits_bt, 0.0).amax(dim=1)
            pow_inc_b = torch.where(is_living_foe_bt, e_atk_dmg_bt, 0.0).sum(dim=1)

            # --- 7. Per-Card Damage / Hit / Block Helpers ---
            osty_alive_bt = osty_alive_b.unsqueeze(1)
            osty_whiff_bt = req_osty_bt & (osty_alive_bt < 0.5)

            # Lethality armed iff LETHALITY_POWER > 0 and 0 Attacks played this turn (LethalityPower.cs:40-47)
            lethality_armed_b = in_combat_b & (p_lethality_b > 0.5) & (seat_atks_played_b < 0.5)
            lethality_mult_b = torch.where(lethality_armed_b, 1.0 + p_lethality_b / 100.0, 1.0)
            lethality_bonus_share_b = torch.where(
                lethality_armed_b,
                p_lethality_b / (100.0 + p_lethality_b).clamp_min(1.0),
                0.0,
            )

            # Live per-hit damage (with catalog fallback when Ent.VAR absent; 0 when OstyAttack whiffs)
            dmg_cat_bt = torch.where(c_upg_bt, cs[:, :, _C2_DMG_U1], cs[:, :, _C2_DMG_U0])
            has_live_dmg_bt = c_live_dmg_bt > 0.5
            # When VAR is absent (or TimesUp untargeted preview = 0), synthesize Lethality-boosted damage
            raw_per_hit_bt = torch.where(
                has_live_dmg_bt,
                c_live_dmg_bt,
                torch.where(
                    is_times_up_bt,
                    max_foe_doom_b.unsqueeze(1) * lethality_mult_b.unsqueeze(1),
                    dmg_cat_bt * torch.where(is_attack_bt, lethality_mult_b.unsqueeze(1), 1.0),
                ),
            )
            card_per_hit_dmg_bt = torch.where(is_attack_bt & (~osty_whiff_bt), raw_per_hit_bt, 0.0)

            # Hit count: X-cost attack -> eff_x; HitCount/CalculatedHits var -> live hits; else 1
            card_hits_bt = torch.where(
                is_x_atk_bt,
                eff_x_b.unsqueeze(1).clamp_min(0.0),
                torch.where(c_live_hits_bt > 0.5, c_live_hits_bt, 1.0),
            )
            card_hits_bt = torch.where(is_attack_bt & (~osty_whiff_bt), card_hits_bt, 0.0)

            # Total raw Attack damage (single-target or AoE * n_uncapped_foes for Lethality valuation)
            aoe_uncapped_mult_b = n_uncapped_foes_b.clamp_min(1.0).unsqueeze(1)
            card_st_dmg_bt = card_per_hit_dmg_bt * card_hits_bt
            card_leth_total_dmg_bt = torch.where(
                is_aoe_bt, card_st_dmg_bt * aoe_uncapped_mult_b, card_st_dmg_bt
            )
            card_leth_total_dmg_bt = torch.where(
                all_foes_capped_b.unsqueeze(1), 0.0, card_leth_total_dmg_bt
            )

            # --- 8. BLIND SPOT 1: LETHALITY_POWER First-Attack Ordering (#0..#3) ---
            leth_eff_b = lethality_armed_b & (~all_foes_capped_b)
            leth_eff_bt = leth_eff_b.unsqueeze(1)
            play_atk_bt = is_hand_play_bt & is_attack_bt

            leth_armed_norm_bt = (
                torch.where(lethality_armed_b, (p_lethality_b / 75.0).clamp(0.0, 2.0), 0.0)
                .unsqueeze(1)
                .expand(B, T)
            )
            # Exact bonus damage gained by playing this Attack first under Lethality
            card_leth_bonus_bt = torch.where(
                play_atk_bt & leth_eff_bt,
                card_leth_total_dmg_bt * lethality_bonus_share_b.unsqueeze(1),
                0.0,
            )
            leth_bonus_sym_bt = _symlog(card_leth_bonus_bt)

            max_play_leth_dmg_b = torch.where(play_atk_bt, card_leth_total_dmg_bt, 0.0).amax(dim=1)
            min_play_leth_dmg_b = torch.where(play_atk_bt, card_leth_total_dmg_bt, 1e9).amin(dim=1)
            n_play_atk_b = play_atk_bt.float().sum(dim=1)
            has_leth_spread_b = (
                leth_eff_b
                & (n_play_atk_b >= 1.5)
                & (max_play_leth_dmg_b >= 10.0)
                & ((max_play_leth_dmg_b - min_play_leth_dmg_b) >= 4.0)
            )
            leth_rel_frac_bt = torch.where(
                play_atk_bt & leth_eff_bt & (max_play_leth_dmg_b.unsqueeze(1) > 0.5),
                (card_leth_total_dmg_bt / max_play_leth_dmg_b.unsqueeze(1).clamp_min(1.0)).clamp(0.0, 1.0),
                0.0,
            )
            # Signed [-1, +1]: +1 on top Attack (>=0.85 * max), -1 on weak poke (<=0.50 * max), smooth between
            leth_mid_bt = ((leth_rel_frac_bt - 0.675) / 0.175).clamp(-0.5, 0.5)
            leth_order_bt = torch.where(
                play_atk_bt & has_leth_spread_b.unsqueeze(1),
                torch.where(
                    leth_rel_frac_bt >= 0.85,
                    1.0,
                    torch.where(leth_rel_frac_bt <= 0.50, -1.0, leth_mid_bt),
                ),
                0.0,
            )

            # --- 9. BLIND SPOT 2: SLIPPERY / INTANGIBLE Single-Hit & Doom-Cap Guard (#4..#9) ---
            foe_slip_norm_b = torch.where(
                all_foes_slip_b,
                (min_slip_b / 9.0).clamp(0.0, 2.0),
                torch.where(any_foe_slip_b, 0.5 * (min_slip_b / 9.0).clamp(0.0, 2.0), 0.0),
            )
            foe_slip_norm_bt = foe_slip_norm_b.unsqueeze(1).expand(B, T)
            foe_slip_is_one_bt = slip_is_one_b.float().unsqueeze(1).expand(B, T)
            foe_intang_active_bt = (
                torch.where(all_foes_intang_b, 1.0, torch.where(any_foe_intang_b, 0.5, 0.0))
                .unsqueeze(1)
                .expand(B, T)
            )

            # Strip-first ordering under Slippery (Vantom.cs / SlipperyPower.cs)
            can_strip_bt = play_atk_bt & (~osty_whiff_bt) & (card_per_hit_dmg_bt >= 1.0) & (card_hits_bt >= 0.5)
            single_hit_waste_bt = (card_per_hit_dmg_bt - 1.0).clamp_min(0.0)
            eff_cost_pos_bt = c_ecost_bt.clamp_min(0.0)
            strip_cost_bt = torch.where(c_costs_x_bt | is_x_atk_bt, seat_energy_b.unsqueeze(1), eff_cost_pos_bt)
            strip_score_bt = single_hit_waste_bt + 4.0 * strip_cost_bt + 8.0 * c_has_retain_bt.float()
            min_strip_score_b = torch.where(can_strip_bt, strip_score_bt, 1e9).amin(dim=1)
            max_strip_score_b = torch.where(can_strip_bt, strip_score_bt, -1.0).amax(dim=1)
            has_cheaper_stripper_b = (max_strip_score_b - min_strip_score_b) > 3.0

            is_cheapest_stripper_bt = can_strip_bt & (strip_score_bt <= (min_strip_score_b.unsqueeze(1) + 2.0))
            is_heavy_for_slip1_bt = can_strip_bt & (
                (strip_score_bt >= (min_strip_score_b.unsqueeze(1) + 6.0))
                & ((card_hits_bt <= 1.5) | c_has_retain_bt | is_x_atk_bt)
            )
            is_cheap_chip_bt = can_strip_bt & (
                ((strip_cost_bt <= 1.0) & (single_hit_waste_bt <= 10.0) & (~c_has_retain_bt))
                | ((card_hits_bt >= 2.0) & (~c_has_retain_bt))
            )
            is_heavy_multi_slip_bt = can_strip_bt & (
                ((strip_cost_bt >= 2.0) | c_has_retain_bt | (single_hit_waste_bt >= 12.0))
                & ((card_hits_bt <= 1.5) | c_has_retain_bt)
                & (has_cheaper_stripper_b.unsqueeze(1) | c_has_retain_bt)
            )

            slip_strip_order_bt = torch.where(
                all_foes_slip_b.unsqueeze(1) & slip_is_one_b.unsqueeze(1) & has_cheaper_stripper_b.unsqueeze(1),
                torch.where(
                    is_cheapest_stripper_bt,
                    1.0,
                    torch.where(is_heavy_for_slip1_bt, -1.0, 0.0),
                ),
                torch.where(
                    all_foes_slip_b.unsqueeze(1) & (~slip_is_one_b.unsqueeze(1)),
                    torch.where(
                        is_heavy_multi_slip_bt,
                        -0.8,
                        torch.where(is_cheap_chip_bt, 0.6, 0.0),
                    ),
                    0.0,
                ),
            )

            # Continuous capped single-hit waste into Slippery or Intangible
            cap_waste_mult_bt = torch.where(
                all_foes_intang_b.unsqueeze(1),
                1.25,
                torch.where(
                    all_foes_slip_b.unsqueeze(1),
                    torch.where(c_has_retain_bt | (strip_cost_bt >= 2.0), 1.0, 0.6),
                    0.0,
                ),
            )
            capped_big_atk_waste_bt = (
                torch.where(play_atk_bt & (~osty_whiff_bt), (single_hit_waste_bt / 25.0).clamp(0.0, 2.0), 0.0)
                * cap_waste_mult_bt
            )

            # Exact BlightStrike / ReaperForm Doom cap delta (DamageResult.cs:21, BlightStrike.cs:36, ReaperFormPower.cs:62)
            # Intangible caps TotalDamage to min(dmg, 1); Slippery caps UnblockedDamage to 1 (TotalDamage = min(dmg, blk) + min(max(dmg-blk, 0), 1))
            eff_hit_total_dmg_bt = torch.where(
                all_foes_intang_b.unsqueeze(1),
                card_per_hit_dmg_bt.clamp(0.0, 1.0),
                torch.minimum(card_per_hit_dmg_bt, min_capped_foe_blk_b.unsqueeze(1))
                + (card_per_hit_dmg_bt - min_capped_foe_blk_b.unsqueeze(1)).clamp(0.0, 1.0),
            )
            capped_hits_bt = torch.where(
                all_foes_intang_b.unsqueeze(1),
                card_hits_bt,
                torch.minimum(card_hits_bt, min_slip_b.unsqueeze(1)),
            )
            uncapped_hits_bt = (card_hits_bt - capped_hits_bt).clamp_min(0.0)
            true_capped_total_dmg_bt = capped_hits_bt * eff_hit_total_dmg_bt + uncapped_hits_bt * card_per_hit_dmg_bt
            doom_per_dmg_bt = is_blight_bt.float() + is_attack_bt.float() * p_reaper_form_b.unsqueeze(1)
            raw_dmg_doom_bt = doom_per_dmg_bt * card_st_dmg_bt
            true_dmg_doom_bt = doom_per_dmg_bt * true_capped_total_dmg_bt
            capped_doom_delta_bt = (
                -_symlog((raw_dmg_doom_bt - true_dmg_doom_bt).clamp_min(0.0))
                * (all_foes_capped_b.unsqueeze(1) & is_hand_bt).float()
            )

            # --- 10. BLIND SPOT 3: Unpowered / Unblockable / SANDPIT Lethal-Order Guard (#10..#19) ---
            # Blockable unpowered EOT damage (bypasses Osty DieForYouPower.cs:25, blocked by Player Block)
            burn_each_bt = torch.where(c_live_dmg_bt > 0.5, c_live_dmg_bt, 2.0)
            inf_each_bt = torch.where(c_live_dmg_bt > 0.5, c_live_dmg_bt, 3.0)
            wither_each_bt = torch.where(c_live_dmg_bt > 0.5, c_live_dmg_bt, next_wither_dmg_b.unsqueeze(1))
            burn_eot_b = torch.where(is_hand_bt & is_burn_bt, burn_each_bt * c_cnt_bt, 0.0).sum(dim=1)
            inf_eot_b = torch.where(is_hand_bt & is_infection_bt, inf_each_bt * c_cnt_bt, 0.0).sum(dim=1)
            wither_eot_b = torch.where(is_hand_bt & is_wither_bt, wither_each_bt * c_cnt_bt, 0.0).sum(dim=1)

            explicit_unpow_b = p_disint_b + p_constrict_b + burn_eot_b + inf_eot_b + wither_eot_b
            unpow_blockable_b = torch.maximum(tc6_unpow_b, explicit_unpow_b) * in_combat_f
            unpow_blk_leak_b = (unpow_blockable_b - seat_blk_b).clamp_min(0.0)

            # Unblockable BECKON HP loss in hand (Beckon.cs:26: ValueProp.Unblockable | Unpowered, bypasses Block & Osty)
            beckon_each_bt = torch.where(c_live_hploss_bt > 0.5, c_live_hploss_bt, 6.0)
            beckon_unblk_eot_b = torch.where(is_hand_bt & is_beckon_bt, beckon_each_bt * c_cnt_bt, 0.0).sum(dim=1) * in_combat_f

            total_unpow_hp_loss_b = unpow_blk_leak_b + beckon_unblk_eot_b
            eot_unpow_lethal_b = (in_combat_b & (seat_hp_b > 0.0) & (total_unpow_hp_loss_b >= seat_hp_b)).float()

            # Block coverage of blockable unpowered leak (Sacrifice / BoneShards / Block cards / Shroud + Doom)
            doom_cat_bt = torch.where(c_upg_bt, cs[:, :, _C2_DOOM_U1], cs[:, :, _C2_DOOM_U0])
            is_doom_applier_bt = (
                (doom_cat_bt > 0.5)
                | (c_live_doom_bt > 0.5)
                | is_blight_bt
                | (is_attack_bt & (~osty_whiff_bt) & (p_reaper_form_b.unsqueeze(1) > 0.5))
            )
            shroud_blk_bt = torch.where(
                is_doom_applier_bt & (~all_foes_art_b.unsqueeze(1)) & (p_shroud_b.unsqueeze(1) > 0.5),
                p_shroud_b.unsqueeze(1),
                0.0,
            )
            sac_blk_bt = torch.where(c_live_blk_bt > 0.5, c_live_blk_bt, 3.0 * osty_maxhp_b.unsqueeze(1))
            bs_blk_bt = torch.where(c_live_blk_bt > 0.5, c_live_blk_bt, torch.where(c_upg_bt, 12.0, 9.0))
            blk_cat_bt = torch.where(c_upg_bt, cs[:, :, _C2_BLK_U1], cs[:, :, _C2_BLK_U0])
            reg_blk_bt = torch.where(c_live_blk_bt > 0.5, c_live_blk_bt, blk_cat_bt)
            card_blk_gain_bt = (
                torch.where(
                    is_sac_bt,
                    sac_blk_bt * osty_alive_bt,
                    torch.where(is_bs_bt, bs_blk_bt * osty_alive_bt, reg_blk_bt),
                )
                + shroud_blk_bt
            )
            covers_unpow_v2_bt = torch.where(
                (unpow_blk_leak_b.unsqueeze(1) > 0.0) & c_can_play_bt,
                (torch.minimum(card_blk_gain_bt, unpow_blk_leak_b.unsqueeze(1)) / unpow_blk_leak_b.unsqueeze(1).clamp_min(1.0)).clamp(0.0, 1.0),
                0.0,
            )

            # Urgent BECKON play signal
            beckon_play_urgent_bt = torch.where(
                is_hand_play_bt & is_beckon_bt,
                torch.where(
                    eot_unpow_lethal_b.unsqueeze(1) > 0.5,
                    2.0,
                    (beckon_each_bt / seat_hp_safe_b.unsqueeze(1) * 4.0).clamp(0.5, 1.5),
                ),
                0.0,
            )

            # Direct-kill vs pure-Doom urgency under player-EOT unpowered lethal (EndOfDays.cs:20,44-53)
            eod_doom_bt = torch.where(c_live_doom_bt > 0.5, c_live_doom_bt, torch.where(c_upg_bt, 37.0, 29.0))
            max_foe_doom_gap_no_art_b = torch.where(
                is_living_foe_bt & (~foe_has_art_bt), (cr_hp_bt - e_doom_bt).clamp_min(0.0), 0.0
            ).amax(dim=1)
            any_art_foe_not_doomed_b = (is_living_foe_bt & foe_has_art_bt & (~foe_already_doomed_bt)).any(dim=1)
            eod_kills_all_bt = (
                is_eod_bt
                & (n_foes_b.unsqueeze(1) > 0.5)
                & (~any_art_foe_not_doomed_b.unsqueeze(1))
                & (eod_doom_bt >= max_foe_doom_gap_no_art_b.unsqueeze(1))
            )
            eod_kills_sandpit_bt = (
                is_eod_bt
                & has_sandpit_b.unsqueeze(1)
                & (
                    (sandpit_foe_doom_b.unsqueeze(1) + torch.where(sandpit_foe_has_art_b.unsqueeze(1), 0.0, eod_doom_bt))
                    >= sandpit_foe_hp_b.unsqueeze(1)
                )
            )
            is_immediate_kill_card_bt = play_atk_bt | (is_hand_play_bt & is_times_up_bt) | (is_hand_play_bt & eod_kills_all_bt)
            is_pure_non_imm_doom_bt = (
                is_hand_play_bt
                & is_doom_applier_bt
                & (~is_attack_bt)
                & (~is_eod_bt)
                & (~is_times_up_bt)
            )
            unpow_lethal_kill_urg_bt = torch.where(
                eot_unpow_lethal_b.unsqueeze(1) > 0.5,
                torch.where(
                    is_immediate_kill_card_bt,
                    torch.where(
                        (card_st_dmg_bt >= total_foe_ehp_b.unsqueeze(1)) | eod_kills_all_bt,
                        1.0,
                        (card_st_dmg_bt / total_foe_ehp_b.unsqueeze(1)).clamp(0.25, 0.9),
                    ),
                    torch.where(
                        is_pure_non_imm_doom_bt & (covers_unpow_v2_bt < 0.05),
                        -0.75,
                        0.0,
                    ),
                ),
                0.0,
            )

            # SANDPIT_POWER countdown, FRANTIC_ESCAPE push-back, and SANDPIT == 1 lethal-order override
            sandpit_urg_b = torch.where(
                sandpit_is_one_b,
                1.0,
                torch.where(
                    sandpit_is_two_b,
                    0.5,
                    torch.where(has_sandpit_b, (1.0 / sandpit_min_b.clamp_min(1.0)).clamp(0.0, 0.35), 0.0),
                ),
            )
            sandpit_urg_bt = sandpit_urg_b.unsqueeze(1).expand(B, T)

            frantic_escape_urg_bt = torch.where(
                is_hand_play_bt & is_frantic_bt & has_sandpit_b.unsqueeze(1),
                torch.where(
                    sandpit_is_one_b.unsqueeze(1),
                    2.0,
                    torch.where(sandpit_is_two_b.unsqueeze(1), 1.0, 0.35),
                ),
                0.0,
            )

            # At SANDPIT == 1, Sandpit force-kills at AfterSideTurnStartLate(Enemy) BEFORE enemy attacks & BEFORE DoomPower!
            is_passive_blk_skill_bt = (
                is_hand_play_bt
                & is_skill_bt
                & (~is_attack_bt)
                & (~is_frantic_bt)
                & (~is_eod_bt)
                & (card_blk_gain_bt > 0.5)
            )
            sandpit1_direct_kill_bt = (
                (play_atk_bt & (card_st_dmg_bt >= sandpit_foe_ehp_b.unsqueeze(1)))
                | (is_hand_play_bt & is_times_up_bt & (sandpit_foe_doom_b >= sandpit_foe_ehp_b).unsqueeze(1))
                | (is_hand_play_bt & eod_kills_sandpit_bt)
            )
            sandpit1_lethal_order_bt = torch.where(
                sandpit_is_one_b.unsqueeze(1),
                torch.where(
                    sandpit1_direct_kill_bt,
                    1.0,
                    torch.where(
                        play_atk_bt & (~osty_whiff_bt) & (card_st_dmg_bt > 0.5),
                        (card_st_dmg_bt / sandpit_foe_ehp_b.unsqueeze(1)).clamp(0.35, 0.95),
                        torch.where(
                            is_pure_non_imm_doom_bt,
                            -1.0,
                            torch.where(is_passive_blk_skill_bt, -0.8, 0.0),
                        ),
                    ),
                ),
                0.0,
            )

            # --- 11. BLIND SPOT 4: RIGHT_HAND_HAND Bounce + FLATTEN / RATTLE Sequencing (#20..#23) ---
            # RightHandHand.cs:44-54: playing any card with Resources.EnergyValue >= 2 returns RHH from Discard to Hand
            is_rhh_trigger_bt = is_hand_play_bt & (
                ((~c_costs_x_bt) & (c_ecost_bt >= 1.5))
                | (c_costs_x_bt & (seat_energy_b.unsqueeze(1) >= 1.5))
            )
            n_rhh_in_disc_b = torch.where(is_disc_bt & is_rhh_bt, c_cnt_bt, 0.0).sum(dim=1)
            rhh_in_disc_trigger_bt = (
                (n_rhh_in_disc_b.clamp(0.0, 2.0) * torch.where(osty_alive_b > 0.5, 1.0, 0.5)).unsqueeze(1)
                * is_rhh_trigger_bt.float()
            )
            has_play_rhh_hand_b = (is_hand_play_bt & is_rhh_bt).any(dim=1) & (osty_alive_b > 0.5)
            has_play_rhh_trig_b = is_rhh_trigger_bt.any(dim=1)
            rhh_play_order_bt = torch.where(
                has_play_rhh_hand_b.unsqueeze(1) & has_play_rhh_trig_b.unsqueeze(1),
                torch.where(
                    is_hand_play_bt & is_rhh_bt,
                    1.0,
                    torch.where(is_rhh_trigger_bt, -1.0, 0.0),
                ),
                0.0,
            )

            # Flatten.cs:64-81: costs 0 this turn after Osty attacks! (Works even when energy < 2 so Flatten isn't playable yet)
            is_unred_flatten_hand_bt = is_hand_bt & is_flatten_bt & (c_ecost_bt > 0.5) & (~c_glow_gold_bt)
            has_unred_flatten_b = is_unred_flatten_hand_bt.any(dim=1) & (osty_alive_b > 0.5)
            is_other_osty_for_flatten_bt = is_hand_play_bt & is_osty_atk_bt & (~is_flatten_bt)
            has_other_osty_for_flatten_b = is_other_osty_for_flatten_bt.any(dim=1)
            flatten_osty_order_bt = torch.where(
                has_unred_flatten_b.unsqueeze(1) & has_other_osty_for_flatten_b.unsqueeze(1),
                torch.where(
                    is_other_osty_for_flatten_bt,
                    1.0,
                    torch.where(is_unred_flatten_hand_bt, -1.0, 0.0),
                ),
                0.0,
            )

            # Rattle.cs:30-34: hits = 1 + Osty attacks this turn -> play other affordable non-killer OstyAttack before Rattle!
            is_play_rattle_bt = is_hand_play_bt & is_rattle_bt
            min_rattle_cost_b = torch.where(is_play_rattle_bt, eff_cost_pos_bt, 99.0).amin(dim=1)
            has_play_rattle_b = (min_rattle_cost_b < 50.0) & (osty_alive_b > 0.5)
            is_other_osty_for_rattle_bt = (
                is_hand_play_bt
                & is_osty_atk_bt
                & (~is_rattle_bt)
                & ((eff_cost_pos_bt + min_rattle_cost_b.unsqueeze(1)) <= (seat_energy_b.unsqueeze(1) + 0.01))
            )
            has_other_osty_for_rattle_b = is_other_osty_for_rattle_bt.any(dim=1)
            rattle_osty_order_bt = torch.where(
                has_play_rattle_b.unsqueeze(1) & has_other_osty_for_rattle_b.unsqueeze(1),
                torch.where(
                    is_other_osty_for_rattle_bt,
                    1.0,
                    torch.where(is_play_rattle_bt, -1.0, 0.0),
                ),
                0.0,
            )

            # --- 12. BLIND SPOT 5: ENFEEBLING_TOUCH 0-Attack Guard & Multi-Hit Value (#24..#27) ---
            # Exact damage saved for this ENFEEBLING_TOUCH card (8 base / 11 upgraded / live StrengthLoss)
            enfeeb_use_11_bt = c_upg_bt | (c_live_strloss_bt >= 10.5)
            card_enfeeb_saved_bt = torch.where(
                is_enfeeb_bt,
                torch.where(enfeeb_use_11_bt, max_enfeeb11_saved_b.unsqueeze(1), max_enfeeb8_saved_b.unsqueeze(1)),
                0.0,
            )
            no_foe_atk_b = n_atk_foes_b < 0.5
            enfeeb_0atk_waste_bt = torch.where(
                is_hand_bt & is_enfeeb_bt,
                torch.where(
                    no_foe_atk_b.unsqueeze(1),
                    torch.where(any_foe_art_b.unsqueeze(1), -0.75, -1.0),
                    torch.where(~any_atk_no_art_b.unsqueeze(1), -0.5, 0.0),
                ),
                0.0,
            )
            enfeeb_dmg_saved_norm_bt = torch.where(
                is_hand_bt & is_enfeeb_bt & any_atk_no_art_b.unsqueeze(1),
                (card_enfeeb_saved_bt / 20.0).clamp(0.0, 2.0),
                0.0,
            )
            enfeeb_multihit_bonus_bt = torch.where(
                is_hand_bt & is_enfeeb_bt & (max_non_art_atk_hits_b.unsqueeze(1) >= 1.5),
                ((max_non_art_atk_hits_b.unsqueeze(1) - 1.0) / 3.0).clamp(0.0, 1.5),
                0.0,
            )
            # Current HP loss before EnfeeblingTouch (for lethal / heavy save detection)
            blk_after_unpow_b = (seat_blk_b - unpow_blockable_b).clamp_min(0.0)
            pow_after_blk_b = (pow_inc_b - blk_after_unpow_b).clamp_min(0.0)
            hp_loss_now_b = total_unpow_hp_loss_b + (pow_after_blk_b - osty_hp_b).clamp_min(0.0)
            enfeeb_saves_lethal_bt = torch.where(
                is_hand_play_bt & is_enfeeb_bt & (card_enfeeb_saved_bt > 0.5),
                torch.where(
                    (hp_loss_now_b.unsqueeze(1) >= seat_hp_b.unsqueeze(1))
                    & ((hp_loss_now_b.unsqueeze(1) - card_enfeeb_saved_bt) < seat_hp_b.unsqueeze(1)),
                    2.0,
                    (card_enfeeb_saved_bt / seat_hp_safe_b.unsqueeze(1) * 3.0).clamp(0.0, 1.5),
                ),
                0.0,
            )

            # Broadcast unpowered scalars to (B, T)
            unpow_blockable_sym_bt = _symlog(unpow_blockable_b).unsqueeze(1).expand(B, T)
            unpow_blk_leak_ratio_bt = (unpow_blk_leak_b / seat_hp_safe_b).clamp(0.0, 2.0).unsqueeze(1).expand(B, T)
            beckon_unblk_ratio_bt = (beckon_unblk_eot_b / seat_hp_safe_b).clamp(0.0, 2.0).unsqueeze(1).expand(B, T)
            eot_unpow_lethal_bt = eot_unpow_lethal_b.unsqueeze(1).expand(B, T)

            # --- 13. Stack Zone.HAND Features (B, T, 28) ---
            hand_f_bt = is_hand_bt.float()
            hand_feats_bt = (
                torch.stack(
                    [
                        leth_armed_norm_bt,        # 0: armed LETHALITY_POWER scalar (drops to 0 after 1st Attack)
                        leth_bonus_sym_bt,         # 1: exact Lethality bonus damage (multi-hit/AoE/Osty/cap aware)
                        leth_order_bt,             # 2: signed [-1, +1] first-Attack ordering (gated by ~all_foes_capped)
                        leth_rel_frac_bt,          # 3: relative damage fraction across playable Attacks under Lethality
                        foe_slip_norm_bt,          # 4: enemy SLIPPERY_POWER stack count
                        foe_slip_is_one_bt,        # 5: SLIPPERY == 1 strip-first emergency flag
                        foe_intang_active_bt,      # 6: enemy INTANGIBLE_POWER active flag
                        slip_strip_order_bt,       # 7: signed [-1, +1] cheap stripper (+1) vs big single-hit (-1)
                        capped_big_atk_waste_bt,   # 8: continuous wasted damage into Slippery/Intangible
                        capped_doom_delta_bt,      # 9: exact BlightStrike/ReaperForm Doom cap correction
                        unpow_blockable_sym_bt,    # 10: exact EOT blockable unpowered dmg (Disint/Constr/Burn/Inf/Wither)
                        unpow_blk_leak_ratio_bt,   # 11: blockable unpowered HP leak ratio (bypasses Osty)
                        beckon_unblk_ratio_bt,     # 12: unblockable BECKON HP loss ratio (bypasses Block & Osty)
                        eot_unpow_lethal_bt,       # 13: player dies at player EOT to unpowered/Beckon
                        covers_unpow_v2_bt,        # 14: card Block/Sacrifice/Shroud coverage of blockable unpowered leak
                        beckon_play_urgent_bt,     # 15: urgent play signal on playable BECKON
                        unpow_lethal_kill_urg_bt,  # 16: direct-kill (+1) vs pure-Doom (-0.75) under EOT unpowered lethal
                        sandpit_urg_bt,            # 17: enemy SANDPIT_POWER countdown urgency (1.0 at ==1, 0.5 at ==2)
                        frantic_escape_urg_bt,     # 18: urgent play signal on FRANTIC_ESCAPE (+2 at ==1, +1 at ==2)
                        sandpit1_lethal_order_bt,  # 19: SANDPIT == 1 direct kill (+1) vs pure Doom (-1) / pure Block (-0.8)
                        rhh_in_disc_trigger_bt,    # 20: >=2-cost bounce bonus when RIGHT_HAND_HAND is in Discard
                        rhh_play_order_bt,         # 21: signed +1 RIGHT_HAND_HAND / -1 >=2-cost when both in Hand
                        flatten_osty_order_bt,     # 22: signed +1 other OstyAttack / -1 unreduced FLATTEN(2)
                        rattle_osty_order_bt,      # 23: signed +1 affordable other OstyAttack / -1 RATTLE
                        enfeeb_0atk_waste_bt,      # 24: ENFEEBLING_TOUCH waste penalty on 0-attack / all-Artifact turns
                        enfeeb_dmg_saved_norm_bt,  # 25: ENFEEBLING_TOUCH exact damage saved on best attacker
                        enfeeb_multihit_bonus_bt,  # 26: ENFEEBLING_TOUCH multi-hit enemy bonus
                        enfeeb_saves_lethal_bt,    # 27: ENFEEBLING_TOUCH lethal / heavy damage save urgency
                    ],
                    dim=-1,
                )
                * hand_f_bt.unsqueeze(-1)
            )

            # --- 14. Stack Living Hittable Enemy Ent.CREATURE Features (B, T, 12) ---
            foe_f_bt = is_living_foe_bt.float()
            has_play_blight_b = (is_hand_play_bt & is_blight_bt).any(dim=1)
            has_play_enfeeb_b = (is_hand_play_bt & is_enfeeb_bt).any(dim=1)
            has_play_enfeeb11_b = (is_hand_play_bt & is_enfeeb_bt & enfeeb_use_11_bt).any(dim=1)

            cre_slip_norm_bt = (e_slip_bt / 9.0).clamp(0.0, 2.0) * foe_f_bt
            cre_slip_is_one_bt = (foe_has_slip_bt & (e_slip_bt <= 1.5)).float()
            cre_intang_bt = foe_has_intang_bt.float()
            cre_doom_capped_bt = (
                foe_capped_bt.float() * ((p_reaper_form_b > 0.5) | has_play_blight_b).float().unsqueeze(1)
            )

            cre_sandpit_cd_bt = torch.where(
                e_has_sandpit_bt, (1.0 / e_sandpit_bt.clamp_min(1.0)).clamp(0.0, 1.0), 0.0
            )
            cre_sandpit_is_one_bt = (e_has_sandpit_bt & (e_sandpit_bt <= 1.5)).float()
            cre_sandpit1_doom_wont_save_bt = (
                (e_has_sandpit_bt & (e_sandpit_bt <= 1.5) & (e_doom_bt > 0.5)).float()
                * torch.where(foe_already_doomed_bt, 1.0, 0.5)
            )

            # EnfeeblingTouch per-enemy target value (sparse: active only when ENFEEBLING_TOUCH is playable in hand)
            cre_enfeeb_saved_bt = torch.where(
                has_play_enfeeb11_b.unsqueeze(1), e_enfeeb11_saved_bt, e_enfeeb8_saved_bt
            )
            cre_enfeeb_atk_val_bt = torch.where(
                foe_atk_no_art_bt & has_play_enfeeb_b.unsqueeze(1),
                (cre_enfeeb_saved_bt / 20.0).clamp(0.0, 2.0),
                0.0,
            )
            cre_enfeeb_multihit_tgt_bt = torch.where(
                is_living_foe_bt & has_play_enfeeb_b.unsqueeze(1),
                torch.where(
                    foe_atk_no_art_bt & (e_atk_hits_bt >= 1.5),
                    ((e_atk_hits_bt - 1.0) / 3.0).clamp(0.0, 1.5),
                    torch.where(~foe_atk_no_art_bt, -1.0, 0.0),
                ),
                0.0,
            )

            # Lethality high-value & exact-lethal target (non-Slippery, non-Intangible)
            best_play_st_dmg_b = torch.where(play_atk_bt, card_st_dmg_bt, 0.0).amax(dim=1)
            best_unleth_st_dmg_b = best_play_st_dmg_b / lethality_mult_b.clamp_min(1.0)
            max_uncapped_foe_hp_b = torch.where(foe_uncapped_bt, cr_hp_bt, 0.0).amax(dim=1).clamp_min(1.0)
            foe_ehp_bt = cr_hp_bt + cr_blk_bt

            cre_leth_good_tgt_bt = torch.where(
                is_living_foe_bt & lethality_armed_b.unsqueeze(1) & (best_play_st_dmg_b.unsqueeze(1) > 0.5),
                torch.where(
                    foe_capped_bt,
                    -1.0,
                    torch.where(
                        (best_play_st_dmg_b.unsqueeze(1) >= foe_ehp_bt)
                        | (cr_hp_bt >= 0.75 * max_uncapped_foe_hp_b.unsqueeze(1)),
                        1.0,
                        0.3,
                    ),
                ),
                0.0,
            )
            cre_leth_lethal_now_bt = (
                foe_uncapped_bt
                & lethality_armed_b.unsqueeze(1)
                & (best_play_st_dmg_b.unsqueeze(1) >= foe_ehp_bt)
                & (best_unleth_st_dmg_b.unsqueeze(1) < foe_ehp_bt)
            ).float()

            cre_urgent_direct_kill_bt = (
                foe_uncapped_bt
                & ((eot_unpow_lethal_b > 0.5) | sandpit_is_one_b).unsqueeze(1)
                & (best_play_st_dmg_b.unsqueeze(1) >= foe_ehp_bt)
            ).float()

            cre_feats_bt = (
                torch.stack(
                    [
                        cre_slip_norm_bt,               # 0: per-enemy SLIPPERY_POWER stack
                        cre_slip_is_one_bt,             # 1: SLIPPERY == 1 strip-target flag
                        cre_intang_bt,                  # 2: INTANGIBLE_POWER active
                        cre_doom_capped_bt,             # 3: BlightStrike/ReaperForm Doom-capped warning
                        cre_sandpit_cd_bt,              # 4: SANDPIT_POWER countdown urgency
                        cre_sandpit_is_one_bt,          # 5: SANDPIT == 1 emergency flag
                        cre_sandpit1_doom_wont_save_bt, # 6: SANDPIT == 1 Doom-won't-save override
                        cre_enfeeb_atk_val_bt,          # 7: ENFEEBLING_TOUCH damage-saved target value
                        cre_enfeeb_multihit_tgt_bt,     # 8: ENFEEBLING_TOUCH multi-hit (+) vs 0-atk/Art (-1) target
                        cre_leth_good_tgt_bt,           # 9: LETHALITY_POWER good uncapped (+1) vs capped (-1) target
                        cre_leth_lethal_now_bt,         # 10: LETHALITY_POWER enables exact 1-hit lethal now
                        cre_urgent_direct_kill_bt,      # 11: direct-kill target under EOT unpowered lethal / SANDPIT==1
                    ],
                    dim=-1,
                )
                * foe_f_bt.unsqueeze(-1)
            )

            # Active token masks (strictly zero when no blind spot fires or out of combat)
            hand_mask = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            cre_mask = (is_living_foe_bt & (cre_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)

            hand_feats = hand_feats_bt.reshape(BT, NECRO2_HAND_NUMS).to(dtype)
            cre_feats = cre_feats_bt.reshape(BT, NECRO2_CRE_NUMS).to(dtype)

        return hand_feats, hand_mask, cre_feats, cre_mask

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
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init Necrobinder Control v2 residuals onto ``P_tok`` (``(BT, d)``)."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            hand_f, hand_m, cre_f, cre_m = pre_feats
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
            hand_f, hand_m, cre_f, cre_m = self.extract_features(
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

        return P_tok + d_hand + d_cre
