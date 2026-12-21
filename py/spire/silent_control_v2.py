"""Zero-initialized pure-Python Silent Control v2 module (``model.silent_control_v2``).

Stacks cleanly ON TOP OF ``SilentControlV1Module`` (preserving ALL trained ``silent_control_v1``
weights and AdamW moments bit-for-bit!) using the same zero-init 2-layer MLP residual pattern
(``LayerNorm(no-affine) -> Linear(F, H) -> GELU(tanh) -> zero-init Linear(H, d_model, bias=False)``)
across two focused combat branches (zero C# rebuilds, zero schema/tokenizer changes, exact ``0.0``
Step-0 forward parity on CPU and CUDA in ``fp32`` and ``bf16``):

1. **Branch 1 — Combat Acting-Seat ``Zone.HAND`` ``Ent.CARD`` (20 -> 64 -> ``d_model``)**:
   - **Pre-Poison Hand-EOT Self-Lethal Gate + Exact Scaled ``Wither``**
     (``CombatManager.cs:1293,1342`` vs ``566``, ``Wither.cs:97-101``, ``Aeonglass.cs:143-166``,
     ``WitheringPresencePower.cs:46-61``, ``Burn.cs:18``, ``Infection.cs:20``, ``Beckon.cs:17,26``,
     ``Regret.cs:51,57``, ``DisintegrationPower.cs:19-26``, ``ConstrictPower.cs:19-25``):
     exact escalating ``Wither`` damage ``3 * (1 + (round - 1) // 3)`` + ``Burn(2)`` +
     ``Infection(3)`` + ``Decay(2)`` + ``Toxic(5)`` + ``Disintegration`` + ``Constrict`` (blockable)
     + ``Beckon(6)`` + ``BadLuck(13)`` + ``Regret(hand_cnt)`` (unblockable), all firing BEFORE
     enemy ``PoisonPower.AfterSideTurnStart``. Flags: (a) player dies to pre-Poison EOT unless
     blocking / discarding / playing EOT status / killing directly, (b) ``Aeonglass WP == 1``
     self-lethal trigger and hard-stop alarm when all enemies are ALREADY capped-Poison-lethal
     and player survives without playing.
   - **``Intangible`` / ``Slippery`` Poison-Cap Correction**
     (``PoisonPower.cs:25-72``, ``IntangiblePower.cs:19-63``, ``SlipperyPower.cs:19-39``,
     ``NemesisPower.cs:20-35``, ``SoulFysh.cs:212-219``, ``Vantom.cs:62,104``):
     exact capped Poison tick (``k`` under ``Intangible``, exact per-tick peeled sum under
     ``Slippery``), explicitly correcting ``silent_control_v1``'s uncapped ``k*P`` overestimation.
   - **``TestSubject`` Phase-1 ``Enrage(3)`` Skill-Spam & ``Adaptable`` Kill-Wipes-Enrage**
     (``TestSubject.cs:188,282``, ``EnragePower.cs:15-22``, ``AdaptablePower.cs:32-67``,
     ``PowerModel.cs:534-537``): exact per-Skill damage escalation vs lethal-saving value, strong
     bonus on Attacks/Poison pushing Phase-1 kill (wiping ``Enrage`` + ``Strength``), and
     ``Adaptable`` over-Poison waste guard.
   - **``InfestedPrism`` ``VitalSpark(3->6)`` + ``Tainted`` Negative-Block Suicide Guard**
     (``InfestedPrism.cs:39,52,98``, ``VitalSparkPower.cs:33-56``, ``TaintedPower.cs:19-30``):
     exact per-Skill incoming damage escalation ``vital_spark * enemy_attack_hits * vuln_mult`` vs
     net defensive mitigation; alarm when playing a ``Tainted`` Skill makes survival strictly worse.
   - **``Queen`` ``ChainsOfBinding(3)`` Per-Card ``BOUND`` Lockout**
     (``Queen.cs:175``, ``ChainsOfBindingPower.cs:36-78``, ``CardCol.AFFLICTION_ID == BOUND``):
     top-priority ``Bound`` play beacon vs inferior-``Bound`` lockout penalty (preventing low-value
     ``0E EscapePlan`` / ``Backflip`` from locking out lethal-saving ``Defend`` / ``Survivor`` /
     ``PiercingWail`` / ``Mirage``).
   - **``CeremonialBeast`` ``Ringing`` / ``Plow``, ``Crusher+Rocket`` ``Surrounded`` (`1.5x` facing
     flip) & ``CrabRage``, ``TheInsatiable`` ``Sandpit`` vs ``Poison`` Order (``Hook.cs:1079-1091``
     — Poison fires BEFORE Sandpit!), ``Decimillipede`` hand sync, & ``Offering`` HP self-kill guard
     (``Offering.cs:32``)**.

2. **Branch 2 — Living Hittable Enemy ``Ent.CREATURE`` (10 -> 48 -> ``d_model``)**:
   - **``Decimillipede`` ``ReattachPower(25)`` Sync-Kill Targeting**
     (``DecimillipedeSegment.cs:143,152-162``, ``ReattachPower.cs:37-103,150-153``): detects
     multi-segment ``REATTACH_POWER`` fights (including dead/reviving segments with ``ALIVE=0``) ->
     flags solo-killing a lone segment while other segments sit at high HP (``-1``, wipes Poison &
     heals ``+25 HP``) vs evening HP/Poison across segments or finishing during a revive window
     (``+1``).
   - Per-enemy ``Intangible`` / ``Slippery`` / ``Nemesis`` Poison-cap flag & exact uncapped-vs-capped
     overestimation correction, ``TestSubject`` Phase-1 killable/Enrage/Adaptable target,
     ``InfestedPrism`` ``VitalSpark``/``Tainted`` threat, ``Surrounded`` rear facing-flip ``1.5x``
     hazard + ``CrabRage``, ``Sandpit == 1`` Poison-lethal-saves override, ``Queen`` vs
     ``TorchHeadAmalgam`` / ``ChainsOfBinding``, and ``Plow`` / ``Wriggler`` priority.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python
loops over ``B``/``T``, ZERO ``F.pad(..., T-1)``, ZERO hardcoded raw vocab IDs, ONLY ``(BT, F)`` /
``(BT,)`` outputs) so forward/backward execute identically under eager CPU/CUDA,
``torch.compile(fullgraph=True, dynamic=True)``, ``CompiledSpireNet``, and CUDA graphs.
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
    PowerCol,
    SeatCol,
    SurroundedFacing6,
    TurnCalc6Col,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

SILENT_CONTROL_V2_INIT_SEED = 0x53494C32  # "SIL2"
SILENT2_HAND_DIM = 20
SILENT2_HAND_HIDDEN = 64
SILENT2_CRE_DIM = 10
SILENT2_CRE_HIDDEN = 48
_SC2_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on non-matching rows)

# Verified STS2 v0.114.0 Silent card groups (resolved strictly via vocab/catalog names, never raw IDs)
_POISON_DIRECT_BASE_UPG: Mapping[str, tuple[float, float]] = {
    "DEADLY_POISON": (5.0, 7.0),
    "POISONED_STAB": (3.0, 4.0),
    "SNAKEBITE": (7.0, 10.0),
    "BUBBLE_BUBBLE": (9.0, 12.0),
    "HAZE": (4.0, 6.0),
    "OUTBREAK": (9.0, 12.0),
    "BOUNCING_FLASK": (9.0, 12.0),
}
_POISON_AOE_CARDS: frozenset[str] = frozenset({"HAZE", "OUTBREAK"})
_DISCARD_ENABLER_CARDS: frozenset[str] = frozenset({
    "PREPARED",
    "ACROBATICS",
    "DAGGER_THROW",
    "SURVIVOR",
    "HIDDEN_DAGGERS",
    "CONCENTRATE",
    "CALCULATED_GAMBLE",
    "STORM_OF_STEEL",
    "SHADOW_STEP",
    "TOOLS_OF_THE_TRADE",
})
_COND_BLOCK_CARDS: frozenset[str] = frozenset({"ESCAPE_PLAN"})

# Packed float32 card metadata table columns (n_card_rows, _SC2_CARD_COLS)
_C2_POISON_BASE = 0
_C2_POISON_UPG = 1
_C2_IS_POISON_ST = 2
_C2_IS_POISON_AOE = 3
_C2_IS_BUBBLE = 4
_C2_IS_BOUNCING = 5
_C2_IS_OUTBREAK = 6
_C2_IS_ACCELERANT = 7
_C2_IS_MIRAGE = 8
_C2_IS_ATTACK = 9
_C2_IS_SKILL = 10
_C2_IS_AOE = 11
_C2_IS_TARGETED_ENEMY = 12
_C2_DMG_BASE = 13
_C2_DMG_UPG = 14
_C2_HITS_BASE = 15
_C2_HITS_UPG = 16
_C2_BLK_BASE = 17
_C2_BLK_UPG = 18
_C2_STR_LOSS_BASE = 19
_C2_STR_LOSS_UPG = 20
_C2_IS_WITHER = 21
_C2_EOT_BLK_DMG = 22
_C2_EOT_UNBLK_DMG = 23
_C2_IS_REGRET = 24
_C2_IS_PLAYABLE_EOT = 25
_C2_IS_DISCARD_ENABLER = 26
_C2_SELF_HPL_BASE = 27
_C2_SELF_HPL_UPG = 28
_C2_IS_FRANTIC_ESCAPE = 29
_C2_IS_COND_BLK = 30
_SC2_CARD_COLS = 31


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _poison_eot_uncapped(p: Tensor, triggers: Tensor) -> Tensor:
    """Uncapped ``PoisonPower`` EOT damage ``k*P - k*(k-1)/2`` (matches ``SilentControlV1``)."""
    p_pos = p.clamp_min(0.0)
    k = torch.minimum(p_pos, triggers.clamp_min(0.0))
    return k * p_pos - 0.5 * k * (k - 1.0)


def _poison_eot_capped(p: Tensor, triggers: Tensor, has_intang: Tensor, slip_amt: Tensor) -> Tensor:
    """Exact STS2 v0.114.0 ``PoisonPower`` EOT damage under ``IntangiblePower`` and ``SlipperyPower``.

    - ``IntangiblePower`` (``IntangiblePower.cs:19-63``): caps every Poison tick to ``1`` dmg
      (does not decrement per hit) -> total ``k = min(P, triggers)``.
    - ``SlipperyPower`` (``SlipperyPower.cs:19-39``): caps each Poison tick to ``1`` dmg and
      decrements ``Slippery`` by ``1`` per tick -> first ``c = min(k, slip_amt)`` ticks deal ``1``
      dmg each and reduce Poison to ``P - c``; remaining ``r = k - c`` ticks deal uncapped
      ``r * (P - c) - r * (r - 1) / 2``.
    """
    p_pos = p.clamp_min(0.0)
    k = torch.minimum(p_pos, triggers.clamp_min(0.0))
    c = torch.minimum(k, slip_amt.clamp_min(0.0))
    r = (k - c).clamp_min(0.0)
    p_rem = (p_pos - c).clamp_min(0.0)
    slip_dmg = c + r * p_rem - 0.5 * r * (r - 1.0)
    return torch.where(has_intang, k, slip_dmg)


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


def _var_base(vars_map: Mapping[str, object], *keys: str) -> float:
    for k in keys:
        entry = vars_map.get(k)
        if isinstance(entry, Mapping):
            val = entry.get("base", 0.0)
            if val is not None:
                return float(val)
    return 0.0


def build_silent_v2_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build float32 ``(n_card_rows, _SC2_CARD_COLS)`` card metadata table purely from catalog/vocab."""
    tbl = np.zeros((n_card_rows, _SC2_CARD_COLS), dtype=np.float32)
    tbl[:, _C2_HITS_BASE] = 1.0
    tbl[:, _C2_HITS_UPG] = 1.0
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    c_idx = vocab["card"].index if "card" in vocab.categories else {}
    idx_to_name = {v: k for k, v in c_idx.items()}

    for cid, levels in catalog.entries.get("card", {}).items():
        if not (0 < cid < n_card_rows) or not isinstance(levels, list) or not levels:
            continue
        d0 = levels[0] if isinstance(levels[0], Mapping) else {}
        d1 = levels[1] if len(levels) > 1 and isinstance(levels[1], Mapping) else d0
        nm = idx_to_name.get(cid, "")
        ctype = str(d0.get("type") or "")
        tgt = str(d0.get("target_type") or "")
        has_eot = bool(d0.get("has_turn_end_in_hand_effect"))
        v0 = d0.get("vars") if isinstance(d0.get("vars"), Mapping) else {}
        v1 = d1.get("vars") if isinstance(d1.get("vars"), Mapping) else v0

        if ctype == "Attack":
            tbl[cid, _C2_IS_ATTACK] = 1.0
        elif ctype == "Skill":
            tbl[cid, _C2_IS_SKILL] = 1.0
        if tgt == "AllEnemies":
            tbl[cid, _C2_IS_AOE] = 1.0
        if tgt == "AnyEnemy":
            tbl[cid, _C2_IS_TARGETED_ENEMY] = 1.0

        # Attack damage & hit counts (never confuse turn-end-in-hand Status Damage with attack damage)
        if ctype == "Attack" and not has_eot:
            hits0 = max(1.0, _var_base(v0, "HitCount", "Repeat"))
            hits1 = max(1.0, _var_base(v1, "HitCount", "Repeat"))
            dmg0 = max(0.0, _var_base(v0, "Damage", "CalculatedDamage"))
            dmg1 = max(0.0, _var_base(v1, "Damage", "CalculatedDamage"))
            tbl[cid, _C2_HITS_BASE] = hits0
            tbl[cid, _C2_HITS_UPG] = hits1
            tbl[cid, _C2_DMG_BASE] = dmg0
            tbl[cid, _C2_DMG_UPG] = dmg1

        # Block & Strength-loss defensive vars (Piercing Wail etc.)
        blk0 = max(0.0, _var_base(v0, "Block", "CalculatedBlock"))
        blk1 = max(0.0, _var_base(v1, "Block", "CalculatedBlock"))
        tbl[cid, _C2_BLK_BASE] = blk0
        tbl[cid, _C2_BLK_UPG] = blk1
        sl0 = max(0.0, _var_base(v0, "StrengthLoss", "EnemyStrengthLoss"))
        sl1 = max(0.0, _var_base(v1, "StrengthLoss", "EnemyStrengthLoss"))
        tbl[cid, _C2_STR_LOSS_BASE] = sl0
        tbl[cid, _C2_STR_LOSS_UPG] = sl1

        # Turn-end-in-hand EOT damage cards (CombatManager.cs:1342) vs on-play self-HP-loss cards (Offering.cs:32)
        if has_eot:
            if nm == "WITHER":
                tbl[cid, _C2_IS_WITHER] = 1.0
            elif nm == "REGRET":
                tbl[cid, _C2_IS_REGRET] = 1.0
            else:
                eot_blk = max(0.0, _var_base(v0, "Damage"))
                eot_unblk = max(0.0, _var_base(v0, "HpLoss"))
                tbl[cid, _C2_EOT_BLK_DMG] = eot_blk
                tbl[cid, _C2_EOT_UNBLK_DMG] = eot_unblk
                ecost0 = int(d0.get("energy_cost", -1) if d0.get("energy_cost") is not None else -1)
                kws0 = d0.get("keywords") or ()
                if ecost0 >= 0 and not any(str(k) == "Unplayable" for k in kws0) and (eot_blk > 0.0 or eot_unblk > 0.0):
                    tbl[cid, _C2_IS_PLAYABLE_EOT] = 1.0
        else:
            hpl0 = max(0.0, _var_base(v0, "HpLoss"))
            hpl1 = max(0.0, _var_base(v1, "HpLoss"))
            if hpl0 > 0.0 or hpl1 > 0.0:
                tbl[cid, _C2_SELF_HPL_BASE] = hpl0
                tbl[cid, _C2_SELF_HPL_UPG] = hpl1

        # Generic catalog PoisonPower extraction
        p0 = _var_base(v0, "PoisonPower")
        p1 = _var_base(v1, "PoisonPower")
        if (p0 > 0.0 or p1 > 0.0) and nm not in ("NOXIOUS_FUMES", "ENVENOM", "CONCOCT", "CORROSIVE_WAVE"):
            rep0 = max(1.0, _var_base(v0, "Repeat"))
            rep1 = max(1.0, _var_base(v1, "Repeat"))
            tbl[cid, _C2_POISON_BASE] = p0 * rep0
            tbl[cid, _C2_POISON_UPG] = p1 * rep1
            if tgt == "AllEnemies" or nm in _POISON_AOE_CARDS:
                tbl[cid, _C2_IS_POISON_AOE] = 1.0
            elif nm == "BOUNCING_FLASK":
                tbl[cid, _C2_IS_BOUNCING] = 1.0
            elif nm == "BUBBLE_BUBBLE":
                tbl[cid, _C2_IS_BUBBLE] = 1.0
            else:
                tbl[cid, _C2_IS_POISON_ST] = 1.0

    def _cid(name: str) -> int:
        v = c_idx.get(name, 0)
        return int(v) if 0 < v < n_card_rows else 0

    for nm, (pb0, pb1) in _POISON_DIRECT_BASE_UPG.items():
        cid = _cid(nm)
        if cid:
            tbl[cid, _C2_POISON_BASE] = pb0
            tbl[cid, _C2_POISON_UPG] = pb1
            if nm in _POISON_AOE_CARDS:
                tbl[cid, _C2_IS_POISON_AOE] = 1.0
                tbl[cid, _C2_IS_POISON_ST] = 0.0
            elif nm == "BUBBLE_BUBBLE":
                tbl[cid, _C2_IS_BUBBLE] = 1.0
                tbl[cid, _C2_IS_POISON_ST] = 0.0
            elif nm == "BOUNCING_FLASK":
                tbl[cid, _C2_IS_BOUNCING] = 1.0
                tbl[cid, _C2_IS_POISON_ST] = 0.0
            else:
                tbl[cid, _C2_IS_POISON_ST] = 1.0

    for nm, col in (
        ("OUTBREAK", _C2_IS_OUTBREAK),
        ("ACCELERANT", _C2_IS_ACCELERANT),
        ("MIRAGE", _C2_IS_MIRAGE),
        ("WITHER", _C2_IS_WITHER),
        ("REGRET", _C2_IS_REGRET),
        ("FRANTIC_ESCAPE", _C2_IS_FRANTIC_ESCAPE),
    ):
        cid = _cid(nm)
        if cid:
            tbl[cid, col] = 1.0
    for nm in _DISCARD_ENABLER_CARDS:
        cid = _cid(nm)
        if cid:
            tbl[cid, _C2_IS_DISCARD_ENABLER] = 1.0
    for nm in _COND_BLOCK_CARDS:
        cid = _cid(nm)
        if cid:
            tbl[cid, _C2_IS_COND_BLK] = 1.0

    # Ensure core EOT / self-HP-loss defaults even if catalog vars are sparse
    for nm, dmg in (("BURN", 2.0), ("INFECTION", 3.0), ("DECAY", 2.0), ("TOXIC", 5.0)):
        cid = _cid(nm)
        if cid and tbl[cid, _C2_EOT_BLK_DMG] <= 0.0:
            tbl[cid, _C2_EOT_BLK_DMG] = dmg
            if nm == "TOXIC":
                tbl[cid, _C2_IS_PLAYABLE_EOT] = 1.0
    for nm, hpl in (("BECKON", 6.0), ("BAD_LUCK", 13.0)):
        cid = _cid(nm)
        if cid and tbl[cid, _C2_EOT_UNBLK_DMG] <= 0.0:
            tbl[cid, _C2_EOT_UNBLK_DMG] = hpl
            if nm == "BECKON":
                tbl[cid, _C2_IS_PLAYABLE_EOT] = 1.0
    for nm, (h0, h1) in (("OFFERING", (6.0, 6.0)), ("BLOODLETTING", (3.0, 3.0)), ("HEMOKINESIS", (2.0, 2.0))):
        cid = _cid(nm)
        if cid and tbl[cid, _C2_SELF_HPL_BASE] <= 0.0:
            tbl[cid, _C2_SELF_HPL_BASE] = h0
            tbl[cid, _C2_SELF_HPL_UPG] = h1

    return tbl


class SilentControlV2Module(nn.Module):
    """Zero-initialized 2-branch Silent tactical residual module stacked on top of ``SilentControlV1Module``."""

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

        card_tbl = build_silent_v2_card_table(catalog, self._n_card_rows)
        self.register_buffer("_card_tbl", torch.from_numpy(card_tbl), persistent=False)

        # Vocab lookups: Powers (ZERO hardcoded raw IDs)
        self._id_pw_poison = _lookup_id(vocab, "power", "POISON_POWER")
        self._id_pw_accelerant = _lookup_id(vocab, "power", "ACCELERANT_POWER")
        self._id_pw_artifact = _lookup_id(vocab, "power", "ARTIFACT_POWER")
        self._id_pw_intangible = _lookup_id(vocab, "power", "INTANGIBLE_POWER")
        self._id_pw_slippery = _lookup_id(vocab, "power", "SLIPPERY_POWER")
        self._id_pw_nemesis = _lookup_id(vocab, "power", "NEMESIS_POWER")
        self._id_pw_enrage = _lookup_id(vocab, "power", "ENRAGE_POWER")
        self._id_pw_adaptable = _lookup_id(vocab, "power", "ADAPTABLE_POWER")
        self._id_pw_wp = _lookup_id(vocab, "power", "WITHERING_PRESENCE_POWER")
        self._id_pw_disint = _lookup_id(vocab, "power", "DISINTEGRATION_POWER")
        self._id_pw_constrict = _lookup_id(vocab, "power", "CONSTRICT_POWER")
        self._id_pw_vital_spark = _lookup_id(vocab, "power", "VITAL_SPARK_POWER")
        self._id_pw_tainted = _lookup_id(vocab, "power", "TAINTED_POWER")
        self._id_pw_chains = _lookup_id(vocab, "power", "CHAINS_OF_BINDING_POWER")
        self._id_pw_ringing = _lookup_id(vocab, "power", "RINGING_POWER")
        self._id_pw_plow = _lookup_id(vocab, "power", "PLOW_POWER")
        self._id_pw_reattach = _lookup_id(vocab, "power", "REATTACH_POWER")
        self._id_pw_surrounded = _lookup_id(vocab, "power", "SURROUNDED_POWER")
        self._id_pw_back_left = _lookup_id(vocab, "power", "BACK_ATTACK_LEFT_POWER")
        self._id_pw_back_right = _lookup_id(vocab, "power", "BACK_ATTACK_RIGHT_POWER")
        self._id_pw_crab_rage = _lookup_id(vocab, "power", "CRAB_RAGE_POWER")
        self._id_pw_sandpit = _lookup_id(vocab, "power", "SANDPIT_POWER")
        self._id_pw_vuln = _lookup_id(vocab, "power", "VULNERABLE_POWER")
        self._id_pw_weak = _lookup_id(vocab, "power", "WEAK_POWER")
        self._id_pw_frail = _lookup_id(vocab, "power", "FRAIL_POWER")
        self._id_pw_str = _lookup_id(vocab, "power", "STRENGTH_POWER")
        self._id_pw_dex = _lookup_id(vocab, "power", "DEXTERITY_POWER")
        self._id_pw_buffer = _lookup_id(vocab, "power", "BUFFER_POWER")

        # Vocab lookups: Afflictions
        self._id_aff_bound = _lookup_id(vocab, "affliction", "BOUND")
        self._id_aff_tainted = _lookup_id(vocab, "affliction", "TAINTED")
        self._id_aff_ringing = _lookup_id(vocab, "affliction", "RINGING")

        # Vocab lookups: Var names & Intent types
        self._id_var_dmg = _lookup_id(vocab, "var_name", "Damage")
        self._id_var_calc_dmg = _lookup_id(vocab, "var_name", "CalculatedDamage")
        self._id_var_blk = _lookup_id(vocab, "var_name", "Block")
        self._id_var_calc_blk = _lookup_id(vocab, "var_name", "CalculatedBlock")
        self._id_var_hploss = _lookup_id(vocab, "var_name", "HpLoss")
        self._id_var_strloss = _lookup_id(vocab, "var_name", "StrengthLoss")
        self._id_var_en_strloss = _lookup_id(vocab, "var_name", "EnemyStrengthLoss")
        self._id_int_status = _lookup_id(vocab, "enum:IntentType", "StatusCard")
        self._id_int_buff = _lookup_id(vocab, "enum:IntentType", "Buff")

        # Vocab lookups: Monsters (resolved to Ent.CREATURE derived "model" global embedding ID)
        enemy_off = int(layout.creature_off[int(CreatureKind.ENEMY)])
        enemy_rows = int(layout.creature_rows[int(CreatureKind.ENEMY)])

        def _enemy_model(name: str) -> int:
            mid = _lookup_id(vocab, "monster", name)
            return (enemy_off + mid) if (0 < mid < enemy_rows) else 0

        self._cr_model_queen = _enemy_model("QUEEN")
        self._cr_model_amalgam = _enemy_model("TORCH_HEAD_AMALGAM")
        self._cr_model_wriggler = _enemy_model("WRIGGLER")
        self._cr_model_deci_f = _enemy_model("DECIMILLIPEDE_SEGMENT_FRONT")
        self._cr_model_deci_m = _enemy_model("DECIMILLIPEDE_SEGMENT_MIDDLE")
        self._cr_model_deci_b = _enemy_model("DECIMILLIPEDE_SEGMENT_BACK")

        # Schema slot indices from TokenLayout
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_hand_cnt = layout.slot(Ent.SEAT, SeatCol.HAND_COUNT)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)
        self._c_aff_id = layout.slot(Ent.CARD, CardCol.AFFLICTION_ID)

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_model = layout.derived_slot[Ent.CREATURE]["model"]
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cr_hit = layout.slot(Ent.CREATURE, CreatureCol.HITTABLE)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._in_type = layout.slot(Ent.INTENT, IntentCol.INTENT_TYPE)
        self._in_hits = layout.slot(Ent.INTENT, IntentCol.HITS)
        self._in_dmg0 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0)
        self._in_dmg1 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1)
        self._in_dmg2 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2)
        self._in_dmg3 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3)

        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

        # Optional Calc6 exact slots (Surrounded facing & backstab truth) when layout.calc6_inputs is enabled
        self._has_tc6 = Ent.TURN_CALC6 in layout.slot_cols
        self._has_fc6 = Ent.FOE_CALC6 in layout.slot_cols
        self._tc6_facing = layout.slot(Ent.TURN_CALC6, TurnCalc6Col.SURROUNDED_FACING) if self._has_tc6 else -1
        self._tc6_flip_delta = (
            layout.slot(Ent.TURN_CALC6, TurnCalc6Col.FACE_FLIP_INCOMING_DELTA) if self._has_tc6 else -1
        )
        self._fc6_flags_lo = layout.derived_slot[Ent.FOE_CALC6]["flags_lo"] if self._has_fc6 else -1
        self._fc6_flags_hi = layout.derived_slot[Ent.FOE_CALC6]["flags_hi"] if self._has_fc6 else -1

        # Branch 1: Combat Acting-Seat Zone.HAND Ent.CARD (20 -> 64 -> d_model @ 0.0)
        self.hand_ln = nn.LayerNorm(SILENT2_HAND_DIM, elementwise_affine=False)
        self.hand_in = nn.Linear(SILENT2_HAND_DIM, SILENT2_HAND_HIDDEN)
        self.hand_out = nn.Linear(SILENT2_HAND_HIDDEN, self.d_model, bias=False)

        # Branch 2: Living Hittable Enemy Ent.CREATURE (10 -> 48 -> d_model @ 0.0)
        self.cre_ln = nn.LayerNorm(SILENT2_CRE_DIM, elementwise_affine=False)
        self.cre_in = nn.Linear(SILENT2_CRE_DIM, SILENT2_CRE_HIDDEN)
        self.cre_out = nn.Linear(SILENT2_CRE_HIDDEN, self.d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Exact output projection parameter names (relative to this module) initialized to zero."""
        return ("hand_out.weight", "cre_out.weight")

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic init independent of global RNG; both output projections start at exact 0.0."""
        g = torch.Generator().manual_seed(SILENT_CONTROL_V2_INIT_SEED)
        for lin_in, lin_out in (
            (self.hand_in, self.hand_out),
            (self.cre_in, self.cre_out),
        ):
            lin_in.weight.copy_(torch.empty(lin_in.weight.shape).normal_(0.0, init_std, generator=g))
            lin_in.bias.zero_()
            lin_out.weight.zero_()

    def _accum_pw_int_c6(
        self,
        src_types: Tensor,
        src_raw: Tensor,
        src_owner: Tensor,
        is_act_seat_flat: Tensor,
        is_act_player_flat: Tensor,
        is_foe_any_flat: Tensor,
        is_foe_alive_flat: Tensor,
        act_seat_b: Tensor,
        B: int,
        T: int,
        BT: int,
        player_pw_b: Tensor,
        foe_pw_flat: Tensor,
        foe_wp_min_flat: Tensor,
        foe_int_flat: Tensor,
        tc6_b: Tensor,
        fc6_flat: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Accumulate player powers, enemy powers (incl. dead Reattach segments), intents, and optional Calc6."""
        dev = src_types.device
        M = src_types.shape[0]
        sink = _SC2_SINK if dev.type == "cuda" else 1
        sink_b_rows = B + (torch.arange(M, device=dev) & (sink - 1))
        sink_bt_rows = BT + (torch.arange(M, device=dev) & (sink - 1))

        own_valid = (src_owner >= 0) & (src_owner < BT)
        own_safe = torch.where(own_valid, src_owner, 0)
        b_src = (own_safe // T).clamp(0, B - 1)

        is_pw = (src_types == int(Ent.POWER)) & own_valid
        pw_pid = src_raw[:, self._pw_pid].long()
        pw_amt_raw = src_raw[:, self._pw_amt].float()
        pw_amt = pw_amt_raw.clamp_min(0.0)
        pw_on_p = is_pw & is_act_player_flat[own_safe]
        pw_on_e_any = is_pw & is_foe_any_flat[own_safe]

        def _peq(pid: int) -> Tensor:
            return (pw_pid > 0) & (pw_pid == pid)

        # Player powers (14 dims):
        # 0:Acc, 1:Vuln, 2:Weak, 3:Frail, 4:Str(signed), 5:Dex(signed), 6:Intang, 7:Buffer,
        # 8:Disint, 9:Constrict, 10:Tainted, 11:Chains, 12:Ringing, 13:Surrounded
        p_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_accelerant), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_vuln), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_weak), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_frail), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_str), pw_amt_raw, 0.0),
                torch.where(_peq(self._id_pw_dex), pw_amt_raw, 0.0),
                torch.where(_peq(self._id_pw_intangible), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_buffer), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_disint), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_constrict), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_tainted), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_chains), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_ringing), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_surrounded), pw_amt.clamp_min(1.0), 0.0),
            ],
            dim=1,
        ) * pw_on_p.float().unsqueeze(1)
        player_pw_b = player_pw_b + torch.zeros((B + sink, 14), device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_p, b_src, sink_b_rows), p_vals
        )[:B]

        # Per-enemy powers (14 dims, accumulated on ALL enemy rows so dead/reviving Reattach segments are tracked!):
        # 0:Poison, 1:Artifact, 2:Enrage, 3:Adaptable, 4:Intang, 5:Slippery, 6:Nemesis,
        # 7:VitalSpark, 8:Reattach, 9:Plow, 10:CrabRage, 11:BackLeft, 12:BackRight, 13:Sandpit
        e_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_poison), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_artifact), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_enrage), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_adaptable), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_intangible), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_slippery), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_nemesis), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_vital_spark), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_reattach), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_plow), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_crab_rage), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_back_left), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_back_right), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_sandpit), pw_amt, 0.0),
            ],
            dim=1,
        ) * pw_on_e_any.float().unsqueeze(1)
        foe_pw_flat = foe_pw_flat + torch.zeros((BT + sink, 14), device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_e_any, own_safe, sink_bt_rows), e_vals
        )[:BT]

        # Per-enemy min WitheringPresence CardsLeft (living enemies only)
        pw_on_e_alive = is_pw & is_foe_alive_flat[own_safe]
        is_wp_e = pw_on_e_alive & _peq(self._id_pw_wp) & (pw_amt > 0.0)
        wp_buf = torch.full((BT + sink,), 999.0, device=dev, dtype=torch.float32).scatter_reduce(
            0,
            torch.where(is_wp_e, own_safe, sink_bt_rows),
            torch.where(is_wp_e, pw_amt, 999.0),
            reduce="amin",
            include_self=True,
        )[:BT]
        foe_wp_min_flat = torch.minimum(foe_wp_min_flat, wp_buf)

        # Per-enemy intents (3 dims on living enemies): 0:inc_dmg, 1:atk_hits, 2:status_or_buff_intent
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
        is_atk_int = is_int_e & (dmg_s > 0.0)
        itype_s = src_raw[:, self._in_type].long()
        is_sb_int = is_int_e & (
            ((self._id_int_status > 0) & (itype_s == self._id_int_status))
            | ((self._id_int_buff > 0) & (itype_s == self._id_int_buff))
        )
        int_vals = torch.stack(
            [
                torch.where(is_atk_int, dmg_s * hits_s, 0.0),
                torch.where(is_atk_int, hits_s, 0.0),
                is_sb_int.float(),
            ],
            dim=1,
        )
        foe_int_flat = foe_int_flat + torch.zeros((BT + sink, 3), device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_int_e, own_safe, sink_bt_rows), int_vals
        )[:BT]

        # Optional Calc6 exact Surrounded facing / backstab fields (zero-cost no-op if layout lacks Calc6)
        if self._has_tc6:
            is_tc6 = (src_types == int(Ent.TURN_CALC6)) & own_valid & is_act_seat_flat[own_safe]
            tc6_vals = torch.stack(
                [
                    is_tc6.float(),
                    torch.where(is_tc6, src_raw[:, self._tc6_facing].float(), 0.0),
                    torch.where(is_tc6, src_raw[:, self._tc6_flip_delta].float(), 0.0),
                ],
                dim=1,
            )
            tc6_b = tc6_b + torch.zeros((B + sink, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_tc6, b_src, sink_b_rows), tc6_vals
            )[:B]
        if self._has_fc6:
            is_fc6 = (src_types == int(Ent.FOE_CALC6)) & own_valid & is_foe_alive_flat[own_safe]
            f_lo = src_raw[:, self._fc6_flags_lo].int()
            f_hi = src_raw[:, self._fc6_flags_hi].int()
            f_bits = f_lo | (f_hi << 15)
            is_bs = ((f_bits & int(FoeCalc6Flag.IS_BACKSTABBING)) != 0) & is_fc6
            fc6_vals = torch.stack([is_fc6.float(), is_bs.float()], dim=1)
            fc6_flat = fc6_flat + torch.zeros((BT + sink, 2), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_fc6, own_safe, sink_bt_rows), fc6_vals
            )[:BT]

        return player_pw_b, foe_pw_flat, foe_wp_min_flat, foe_int_flat, tc6_b, fc6_flat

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
        all_types: Tensor | None = None,
        all_raw: Tensor | None = None,
        all_rel0: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Pure no-grad 2-branch Silent v2 feature & active-mask extraction.

        Returns ONLY flat ``(BT, F)`` / ``(BT,)`` tensors:
        ``(hand_feats, hand_mask, cre_feats, cre_mask)`` in ``dtype``.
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
            # Exact Aeonglass Wither.cs:97-101 + Aeonglass.cs:143-166 scaling: 3, 6, 9, 12... every 3 rounds
            next_wither_dmg_b = 3.0 * (1.0 + torch.floor((combat_round_b - 1.0).clamp_min(0.0) / 3.0))

            is_dec_bt = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)

            is_act_seat_bt = (tt == int(Ent.SEAT)) & (tr[:, :, self._s_seat].long() == act_seat_b1)
            seat_hp_b = torch.where(is_act_seat_bt, tr[:, :, self._s_hp].float().clamp_min(0.0), 0.0).sum(dim=1)
            seat_block_b = torch.where(is_act_seat_bt, tr[:, :, self._s_block].float().clamp_min(0.0), 0.0).sum(dim=1)
            seat_hand_cnt_b = torch.where(
                is_act_seat_bt, tr[:, :, self._s_hand_cnt].float().clamp_min(0.0), 0.0
            ).sum(dim=1)

            # ---- 2. Creatures + Powers + Intents + Optional Calc6 ----
            is_act_player_bt = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.PLAYER))
                & (tr[:, :, self._cr_seat].long() == act_seat_b1)
            )
            is_act_player_flat = is_act_player_bt.reshape(BT)
            p_cr_hp_b = torch.where(is_act_player_bt, tr[:, :, self._cr_hp].float().clamp_min(0.0), 0.0).sum(dim=1)
            p_cr_blk_b = torch.where(is_act_player_bt, tr[:, :, self._cr_block].float().clamp_min(0.0), 0.0).sum(dim=1)
            act_hp_b = torch.maximum(seat_hp_b, p_cr_hp_b).clamp_min(1.0)
            act_block_b = torch.maximum(seat_block_b, p_cr_blk_b)

            foe_hp_bt = tr[:, :, self._cr_hp].float()
            is_foe_any_bt = (
                (tt == int(Ent.CREATURE))
                & (tr[:, :, self._cr_kind] == int(CreatureKind.ENEMY))
                & in_combat_b.unsqueeze(1)
            )
            is_foe_alive_bt = is_foe_any_bt & (tr[:, :, self._cr_alive] == 1) & (foe_hp_bt > 0.0)
            is_foe_hittable_bt = is_foe_alive_bt & (tr[:, :, self._cr_hit] == 1)
            is_foe_any_flat = is_foe_any_bt.reshape(BT)
            is_foe_alive_flat = is_foe_alive_bt.reshape(BT)

            player_pw_b = torch.zeros((B, 14), device=dev, dtype=torch.float32)
            foe_pw_flat = torch.zeros((BT, 14), device=dev, dtype=torch.float32)
            foe_wp_min_flat = torch.full((BT,), 999.0, device=dev, dtype=torch.float32)
            foe_int_flat = torch.zeros((BT, 3), device=dev, dtype=torch.float32)
            tc6_b = torch.zeros((B, 3), device=dev, dtype=torch.float32)
            fc6_flat = torch.zeros((BT, 2), device=dev, dtype=torch.float32)

            is_act_seat_flat = is_act_seat_bt.reshape(BT)
            if kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.shape[0] > 0:
                player_pw_b, foe_pw_flat, foe_wp_min_flat, foe_int_flat, tc6_b, fc6_flat = self._accum_pw_int_c6(
                    kid_types, kid_raw, kid_owner, is_act_seat_flat, is_act_player_flat, is_foe_any_flat, is_foe_alive_flat,
                    act_seat_b, B, T, BT, player_pw_b, foe_pw_flat, foe_wp_min_flat, foe_int_flat, tc6_b, fc6_flat,
                )
            if tok_owner is not None:
                player_pw_b, foe_pw_flat, foe_wp_min_flat, foe_int_flat, tc6_b, fc6_flat = self._accum_pw_int_c6(
                    tok_types, tok_raw, tok_owner, is_act_seat_flat, is_act_player_flat, is_foe_any_flat, is_foe_alive_flat,
                    act_seat_b, B, T, BT, player_pw_b, foe_pw_flat, foe_wp_min_flat, foe_int_flat, tc6_b, fc6_flat,
                )

            acc_b = player_pw_b[:, 0]
            p_vuln_b = player_pw_b[:, 1] > 0.5
            p_weak_b = player_pw_b[:, 2] > 0.5
            p_frail_b = player_pw_b[:, 3] > 0.5
            p_str_b = player_pw_b[:, 4]
            p_dex_b = player_pw_b[:, 5]
            p_intang_b = player_pw_b[:, 6] > 0.5
            p_buffer_b = player_pw_b[:, 7] > 0.5
            p_disint_b = player_pw_b[:, 8]
            p_constrict_b = player_pw_b[:, 9]
            p_chains_b = player_pw_b[:, 11] > 0.5
            p_ringing_b = player_pw_b[:, 12] > 0.5
            p_surrounded_b = player_pw_b[:, 13] > 0.5
            vuln_mult_b = torch.where(p_vuln_b, 1.5, 1.0)
            weak_mult_b = torch.where(p_weak_b, 0.75, 1.0)
            frail_mult_b = torch.where(p_frail_b, 0.75, 1.0)

            foe_pw_bt = foe_pw_flat.view(B, T, 14)
            p_e = foe_pw_bt[:, :, 0]
            art_e = foe_pw_bt[:, :, 1]
            enr_e = foe_pw_bt[:, :, 2]
            adap_e = foe_pw_bt[:, :, 3]
            intang_e = foe_pw_bt[:, :, 4] > 0.5
            slip_e = foe_pw_bt[:, :, 5]
            nem_e = foe_pw_bt[:, :, 6] > 0.5
            vspark_e = foe_pw_bt[:, :, 7]
            reattach_e = foe_pw_bt[:, :, 8]
            plow_e = foe_pw_bt[:, :, 9]
            crab_rage_e = foe_pw_bt[:, :, 10] > 0.5
            back_l_e = foe_pw_bt[:, :, 11] > 0.5
            back_r_e = foe_pw_bt[:, :, 12] > 0.5
            sandpit_e = foe_pw_bt[:, :, 13]

            wp_e = foe_wp_min_flat.view(B, T)
            has_wp_e = is_foe_alive_bt & (wp_e < 900.0)
            wp_min_b = torch.where(has_wp_e, wp_e, 999.0).amin(dim=1)
            has_wp_b = wp_min_b < 900.0
            wp_is_one_b = has_wp_b & (wp_min_b <= 1.5)

            foe_int_bt = foe_int_flat.view(B, T, 3)
            foe_inc_dmg_e = foe_int_bt[:, :, 0]
            foe_atk_hits_e = foe_int_bt[:, :, 1]
            foe_sb_int_e = foe_int_bt[:, :, 2] > 0.5
            incoming_dmg_b = foe_inc_dmg_e.sum(dim=1)
            total_foe_atk_hits_b = foe_atk_hits_e.sum(dim=1)

            # ---- 3. Exact Capped vs Uncapped Poison EOT Math (Intangible & Slippery!) ----
            trig_now_b1 = (1.0 + acc_b).unsqueeze(1)
            uncapped_eot_e = torch.where(is_foe_alive_bt, _poison_eot_uncapped(p_e, trig_now_b1), 0.0)
            capped_eot_e = torch.where(
                is_foe_alive_bt, _poison_eot_capped(p_e, trig_now_b1, intang_e, slip_e), 0.0
            )
            foe_uncapped_lethal_e = is_foe_alive_bt & (uncapped_eot_e >= foe_hp_bt)
            foe_capped_lethal_e = is_foe_alive_bt & (capped_eot_e >= foe_hp_bt)

            n_valid_foes_b = is_foe_hittable_bt.float().sum(dim=1)
            has_valid_foe_b = n_valid_foes_b > 0.5
            all_foes_uncapped_lethal_b = (
                has_valid_foe_b & (~(is_foe_hittable_bt & (~foe_uncapped_lethal_e))).all(dim=1)
            )
            all_foes_capped_lethal_b = (
                has_valid_foe_b & (~(is_foe_hittable_bt & (~foe_capped_lethal_e))).all(dim=1)
            )
            total_poison_alive_b = torch.where(is_foe_alive_bt, p_e, 0.0).sum(dim=1)

            foe_no_art_bt = is_foe_hittable_bt & (art_e <= 0.5)
            n_no_art_foes_b = foe_no_art_bt.float().sum(dim=1)
            all_foes_have_art_b = has_valid_foe_b & (n_no_art_foes_b < 0.5)
            any_foe_poisoned_no_art_b = (foe_no_art_bt & (p_e > 0.5)).any(dim=1)
            single_foe_art_b = torch.where(is_foe_hittable_bt, art_e, 0.0).sum(dim=1)

            # ---- 4. Optional Ent.VAR live Damage/Block/HpLoss/StrengthLoss extraction ----
            var_bt = torch.zeros((B, T, 4), device=dev, dtype=torch.float32)
            if all_types is not None and all_raw is not None and all_rel0 is not None:
                M_all = all_types.shape[0]
                sink_v = _SC2_SINK if dev.type == "cuda" else 1
                sink_v_rows = BT + (torch.arange(M_all, device=dev) & (sink_v - 1))
                v_own_ok = (
                    (all_types == int(Ent.VAR))
                    & (all_rel0 >= 0)
                    & (all_rel0 < BT)
                    & ((all_raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) == 0)
                    & (all_raw[:, self._v_tgt] < 0)
                )
                v_vid = all_raw[:, self._v_vid].long()
                v_shown = all_raw[:, self._v_shown].float().clamp_min(0.0)
                v_is_dmg = v_own_ok & (
                    ((self._id_var_dmg > 0) & (v_vid == self._id_var_dmg))
                    | ((self._id_var_calc_dmg > 0) & (v_vid == self._id_var_calc_dmg))
                )
                v_is_blk = v_own_ok & (
                    ((self._id_var_blk > 0) & (v_vid == self._id_var_blk))
                    | ((self._id_var_calc_blk > 0) & (v_vid == self._id_var_calc_blk))
                )
                v_is_hpl = v_own_ok & (self._id_var_hploss > 0) & (v_vid == self._id_var_hploss)
                v_is_strl = v_own_ok & (
                    ((self._id_var_strloss > 0) & (v_vid == self._id_var_strloss))
                    | ((self._id_var_en_strloss > 0) & (v_vid == self._id_var_en_strloss))
                )
                v_any = v_is_dmg | v_is_blk | v_is_hpl | v_is_strl
                v_vals = torch.stack(
                    [
                        torch.where(v_is_dmg, v_shown, 0.0),
                        torch.where(v_is_blk, v_shown, 0.0),
                        torch.where(v_is_hpl, v_shown, 0.0),
                        torch.where(v_is_strl, v_shown, 0.0),
                    ],
                    dim=1,
                )
                var_bt = (
                    torch.zeros((BT + sink_v, 4), device=dev, dtype=torch.float32)
                    .scatter_reduce(
                        0,
                        torch.where(v_any, all_rel0, sink_v_rows).unsqueeze(1).expand(-1, 4),
                        v_vals,
                        reduce="amax",
                        include_self=True,
                    )[:BT]
                    .view(B, T, 4)
                )

            # ---- 5. Shared Card Table Lookup on ALL Token Rows (B, T) ----
            c_id_bt = tr[:, :, self._c_id].long().clamp(0, self._n_card_rows - 1)
            cm = self._card_tbl[c_id_bt]  # (B, T, _SC2_CARD_COLS)
            c_upg_bt = (tr[:, :, self._c_upg] > 0).float()
            c_ecost_bt = tr[:, :, self._c_ecost].float().clamp(0.0, 5.0)
            c_hflags_bt = tr[:, :, self._c_hflags].int()
            c_aff_id_bt = tr[:, :, self._c_aff_id].long()

            is_hand_bt = (
                (tt == int(Ent.CARD))
                & (tr[:, :, self._c_zone] == int(Zone.HAND))
                & (tr[:, :, self._c_seat].long() == act_seat_b1)
                & in_combat_b.unsqueeze(1)
            )
            is_hand_f = is_hand_bt.float()
            can_play_bt = is_hand_bt & ((c_hflags_bt & int(HandFlag.CAN_PLAY)) != 0)
            can_play_f = can_play_bt.float()
            hand_size_b = torch.maximum(is_hand_f.sum(dim=1), seat_hand_cnt_b).clamp(0.0, 12.0)

            is_atk_bt = cm[:, :, _C2_IS_ATTACK] > 0.5
            is_skill_bt = cm[:, :, _C2_IS_SKILL] > 0.5
            is_aoe_bt = cm[:, :, _C2_IS_AOE] > 0.5
            is_targeted_bt = cm[:, :, _C2_IS_TARGETED_ENEMY] > 0.5
            is_mirage_bt = cm[:, :, _C2_IS_MIRAGE] > 0.5
            is_disc_bt = cm[:, :, _C2_IS_DISCARD_ENABLER] > 0.5
            is_cond_blk_bt = cm[:, :, _C2_IS_COND_BLK] > 0.5
            is_frantic_bt = cm[:, :, _C2_IS_FRANTIC_ESCAPE] > 0.5

            # Live or catalog-fallback card attack damage, block, defensive value, self-HP-loss
            c_hits = torch.where(c_upg_bt > 0.5, cm[:, :, _C2_HITS_UPG], cm[:, :, _C2_HITS_BASE])
            cat_dmg_per_hit = torch.where(c_upg_bt > 0.5, cm[:, :, _C2_DMG_UPG], cm[:, :, _C2_DMG_BASE])
            cat_dmg_total = torch.where(
                is_atk_bt & (cat_dmg_per_hit > 0.0),
                ((cat_dmg_per_hit + p_str_b.unsqueeze(1)) * weak_mult_b.unsqueeze(1)).clamp_min(0.0) * c_hits,
                0.0,
            )
            card_dmg_bt = torch.where(
                is_atk_bt,
                torch.where(var_bt[:, :, 0] > 0.0, var_bt[:, :, 0] * c_hits, cat_dmg_total),
                0.0,
            )

            cat_blk_raw = torch.where(c_upg_bt > 0.5, cm[:, :, _C2_BLK_UPG], cm[:, :, _C2_BLK_BASE])
            cat_blk_adj = torch.where(
                cat_blk_raw > 0.0,
                ((cat_blk_raw + p_dex_b.unsqueeze(1)) * frail_mult_b.unsqueeze(1)).clamp_min(0.0),
                0.0,
            )
            card_blk_raw_bt = torch.where(var_bt[:, :, 1] > 0.0, var_bt[:, :, 1], cat_blk_adj)
            card_blk_raw_bt = torch.where(
                is_mirage_bt, torch.maximum(card_blk_raw_bt, total_poison_alive_b.unsqueeze(1)), card_blk_raw_bt
            )
            # Discount conditional EscapePlan block by 0.5x so unconditional Defend/Survivor strictly win ties
            card_blk_eff_bt = torch.where(is_cond_blk_bt, 0.5 * card_blk_raw_bt, card_blk_raw_bt)

            cat_strl = torch.where(c_upg_bt > 0.5, cm[:, :, _C2_STR_LOSS_UPG], cm[:, :, _C2_STR_LOSS_BASE])
            card_strl_bt = torch.where(var_bt[:, :, 3] > 0.0, var_bt[:, :, 3], cat_strl)
            card_def_val_bt = card_blk_eff_bt + card_strl_bt * total_foe_atk_hits_b.unsqueeze(1)

            cat_self_hpl = torch.where(c_upg_bt > 0.5, cm[:, :, _C2_SELF_HPL_UPG], cm[:, :, _C2_SELF_HPL_BASE])
            is_self_hpl_card = cat_self_hpl > 0.0
            raw_self_hpl = torch.where(
                is_self_hpl_card,
                torch.where(var_bt[:, :, 2] > 0.0, var_bt[:, :, 2], cat_self_hpl),
                0.0,
            )
            eff_self_hpl_bt = torch.where(
                p_buffer_b.unsqueeze(1),
                0.0,
                torch.where(p_intang_b.unsqueeze(1), raw_self_hpl.clamp_max(1.0), raw_self_hpl),
            )

            # ---- 6. Blind Spot #1: Exact Pre-Poison Hand-EOT Damage & Aeonglass WP==1 Gate ----
            # Fires during DoTurnEndCards / AfterSideTurnEnd BEFORE enemy PoisonPower.AfterSideTurnStart!
            p_int_b1 = p_intang_b.unsqueeze(1)
            wither_card_dmg_bt = torch.where(
                cm[:, :, _C2_IS_WITHER] > 0.5,
                torch.maximum(var_bt[:, :, 0], next_wither_dmg_b.unsqueeze(1)),
                0.0,
            )
            wither_card_dmg_eff = torch.where(p_int_b1, (wither_card_dmg_bt > 0.0).float(), wither_card_dmg_bt)
            other_blk_eot_eff = torch.where(
                p_int_b1, (cm[:, :, _C2_EOT_BLK_DMG] > 0.0).float(), cm[:, :, _C2_EOT_BLK_DMG]
            )
            unblk_eot_base = cm[:, :, _C2_EOT_UNBLK_DMG] + cm[:, :, _C2_IS_REGRET] * hand_size_b.unsqueeze(1)
            unblk_eot_eff = torch.where(p_int_b1, (unblk_eot_base > 0.0).float(), unblk_eot_base)

            pow_disint_eff = torch.where(p_intang_b, (p_disint_b > 0.5).float(), p_disint_b)
            pow_constrict_eff = torch.where(p_intang_b, (p_constrict_b > 0.5).float(), p_constrict_b)

            hand_wither_cnt_b = (is_hand_f * cm[:, :, _C2_IS_WITHER]).sum(dim=1)
            hand_eot_blk_cards_b = (is_hand_f * (wither_card_dmg_eff + other_blk_eot_eff)).sum(dim=1)
            blockable_eot_now_b = hand_eot_blk_cards_b + pow_disint_eff + pow_constrict_eff
            unblockable_eot_now_b = (is_hand_f * unblk_eot_eff).sum(dim=1)
            pre_poison_hp_loss_now_b = (blockable_eot_now_b - act_block_b).clamp_min(0.0) + unblockable_eot_now_b
            pre_poison_self_lethal_now_b = (pre_poison_hp_loss_now_b >= act_hp_b) & (pre_poison_hp_loss_now_b > 0.0)

            next_wither_eff_b = torch.where(p_intang_b, 1.0, next_wither_dmg_b)
            # Direct-kill check: single enemy killed directly during player turn skips DoTurnEndCards!
            n_hittable_is_one_b = (n_valid_foes_b > 0.5) & (n_valid_foes_b < 1.5)
            max_foe_hp_b = torch.where(is_foe_hittable_bt, foe_hp_bt, 0.0).amax(dim=1)
            foe_has_revive_b = (is_foe_hittable_bt & ((adap_e > 0.5) | (reattach_e > 0.5))).any(dim=1)
            card_kills_all_directly = (
                has_valid_foe_b.unsqueeze(1)
                & (~foe_has_revive_b.unsqueeze(1))
                & (card_dmg_bt >= max_foe_hp_b.unsqueeze(1))
                & (n_hittable_is_one_b.unsqueeze(1) | is_aoe_bt)
                & (card_dmg_bt > 0.0)
            )
            # If playing card c, what is pre-Poison EOT HP loss?
            wp1_add_blk_eot = torch.where(wp_is_one_b.unsqueeze(1), next_wither_eff_b.unsqueeze(1), 0.0)
            card_rem_blk_eot = torch.where(cm[:, :, _C2_IS_PLAYABLE_EOT] > 0.5, other_blk_eot_eff, 0.0)
            card_rem_unblk_eot = torch.where(cm[:, :, _C2_IS_PLAYABLE_EOT] > 0.5, unblk_eot_eff, 0.0)
            # Discard enabler can clear at least 1 Wither if a Wither is in hand
            card_disc_wither_save = torch.where(
                is_disc_bt & (hand_wither_cnt_b.unsqueeze(1) > 0.5), next_wither_eff_b.unsqueeze(1), 0.0
            )
            blk_eot_after_play = (
                blockable_eot_now_b.unsqueeze(1) + wp1_add_blk_eot - card_rem_blk_eot - card_disc_wither_save
            ).clamp_min(0.0)
            unblk_eot_after_play = (unblockable_eot_now_b.unsqueeze(1) - card_rem_unblk_eot).clamp_min(0.0)
            pre_poison_loss_after_play = (
                (blk_eot_after_play - (act_block_b.unsqueeze(1) + card_blk_eff_bt)).clamp_min(0.0)
                + unblk_eot_after_play
            )
            card_saves_pre_poison_lethal = (
                can_play_bt
                & pre_poison_self_lethal_now_b.unsqueeze(1)
                & ((pre_poison_loss_after_play < act_hp_b.unsqueeze(1)) | card_kills_all_directly)
            )
            pre_poison_self_lethal_rescue_bt = torch.where(
                can_play_bt & pre_poison_self_lethal_now_b.unsqueeze(1),
                torch.where(card_saves_pre_poison_lethal, 1.0, -1.0),
                0.0,
            )

            # Smoking-gun Aeonglass WP==1 triggers self-lethal (flips surviving -> dying before Poison!)
            wp1_triggers_self_lethal_bt = (
                can_play_bt
                & wp_is_one_b.unsqueeze(1)
                & (~pre_poison_self_lethal_now_b.unsqueeze(1))
                & (pre_poison_loss_after_play >= act_hp_b.unsqueeze(1))
                & (~card_kills_all_directly)
            ).float()

            # Smoking-gun Aeonglass WP==1 spam when ALL enemies are ALREADY capped-Poison-lethal!
            wp1_poison_lethal_spam_bt = (
                can_play_bt
                & wp_is_one_b.unsqueeze(1)
                & all_foes_capped_lethal_b.unsqueeze(1)
                & (~pre_poison_self_lethal_now_b.unsqueeze(1))
                & (~card_kills_all_directly)
                & (~is_disc_bt)
                & (card_blk_eff_bt < next_wither_eff_b.unsqueeze(1))
            )
            wp1_zero_val_spam_bt = (
                can_play_bt
                & wp_is_one_b.unsqueeze(1)
                & (c_ecost_bt <= 0.5)
                & (incoming_dmg_b.unsqueeze(1) <= act_block_b.unsqueeze(1) + 0.5)
                & (~is_disc_bt)
                & (card_blk_eff_bt < next_wither_eff_b.unsqueeze(1))
                & (~card_kills_all_directly)
            )
            wp1_hard_stop_bt = torch.where(
                wp1_poison_lethal_spam_bt,
                1.0,
                torch.where(wp1_zero_val_spam_bt, 0.5, 0.0),
            )

            # ---- 7. Blind Spot #2: Exact Capped Poison Card Deltas & v1 Residual Correction ----
            c_pois_amt = torch.where(c_upg_bt > 0.5, cm[:, :, _C2_POISON_UPG], cm[:, :, _C2_POISON_BASE])
            is_st_p = cm[:, :, _C2_IS_POISON_ST] > 0.5
            is_aoe_p = cm[:, :, _C2_IS_POISON_AOE] > 0.5
            is_bub = cm[:, :, _C2_IS_BUBBLE] > 0.5
            is_bnc = cm[:, :, _C2_IS_BOUNCING] > 0.5
            is_ob = cm[:, :, _C2_IS_OUTBREAK] > 0.5
            is_acc = cm[:, :, _C2_IS_ACCELERANT] > 0.5
            is_haze = is_aoe_p & (~is_ob)

            # Pick best unblocked non-lethal foe (fallback: unblocked foe) preserving its Intangible & Slippery!
            cand_st_nl = foe_no_art_bt & (~foe_capped_lethal_e)
            has_st_nl_b = cand_st_nl.any(dim=1)
            cand_st = torch.where(has_st_nl_b.unsqueeze(1), cand_st_nl, foe_no_art_bt)
            # Prefer uncapped target if one exists; otherwise pick highest-Poison target
            st_score_e = torch.where(cand_st, p_e + torch.where(intang_e, -1000.0, 0.0) - 2.0 * slip_e, -1e9)
            best_st_val = st_score_e.amax(dim=1, keepdim=True)
            is_best_st = cand_st & (st_score_e >= best_st_val - 0.5)
            first_best_st = torch.where(is_best_st, t_idx, T + 1).amin(dim=1, keepdim=True)
            sel_st = is_best_st & (t_idx == first_best_st)
            st_p_b = torch.where(sel_st, p_e, 0.0).sum(dim=1)
            st_int_b = (sel_st & intang_e).any(dim=1)
            st_slip_b = torch.where(sel_st, slip_e, 0.0).sum(dim=1)

            cand_bub_nl = cand_st_nl & (p_e > 0.5)
            has_bub_nl_b = cand_bub_nl.any(dim=1)
            cand_bub = torch.where(has_bub_nl_b.unsqueeze(1), cand_bub_nl, foe_no_art_bt & (p_e > 0.5))
            bub_score_e = torch.where(cand_bub, p_e + torch.where(intang_e, -1000.0, 0.0) - 2.0 * slip_e, -1e9)
            best_bub_val = bub_score_e.amax(dim=1, keepdim=True)
            is_best_bub = cand_bub & (bub_score_e >= best_bub_val - 0.5)
            first_best_bub = torch.where(is_best_bub, t_idx, T + 1).amin(dim=1, keepdim=True)
            sel_bub = is_best_bub & (t_idx == first_best_bub)
            bub_p_b = torch.where(sel_bub, p_e, 0.0).sum(dim=1)
            bub_int_b = (sel_bub & intang_e).any(dim=1)
            bub_slip_b = torch.where(sel_bub, slip_e, 0.0).sum(dim=1)

            st_eff_add = torch.where(all_foes_have_art_b.unsqueeze(1), 0.0, c_pois_amt)
            st_cap_delta = (
                _poison_eot_capped(st_p_b.unsqueeze(1) + st_eff_add, trig_now_b1, st_int_b.unsqueeze(1), st_slip_b.unsqueeze(1))
                - _poison_eot_capped(st_p_b.unsqueeze(1), trig_now_b1, st_int_b.unsqueeze(1), st_slip_b.unsqueeze(1))
            ).clamp_min(0.0)
            st_unc_delta = (
                _poison_eot_uncapped(st_p_b.unsqueeze(1) + st_eff_add, trig_now_b1)
                - _poison_eot_uncapped(st_p_b.unsqueeze(1), trig_now_b1)
            ).clamp_min(0.0)

            bub_eff_add = torch.where(any_foe_poisoned_no_art_b.unsqueeze(1), c_pois_amt, 0.0)
            bub_cap_delta = (
                _poison_eot_capped(bub_p_b.unsqueeze(1) + bub_eff_add, trig_now_b1, bub_int_b.unsqueeze(1), bub_slip_b.unsqueeze(1))
                - _poison_eot_capped(bub_p_b.unsqueeze(1), trig_now_b1, bub_int_b.unsqueeze(1), bub_slip_b.unsqueeze(1))
            ).clamp_min(0.0)
            bub_unc_delta = (
                _poison_eot_uncapped(bub_p_b.unsqueeze(1) + bub_eff_add, trig_now_b1)
                - _poison_eot_uncapped(bub_p_b.unsqueeze(1), trig_now_b1)
            ).clamp_min(0.0)

            bnc_bounces = torch.where(c_upg_bt > 0.5, 4.0, 3.0)
            bnc_single_add = 3.0 * (bnc_bounces - single_foe_art_b.unsqueeze(1)).clamp_min(0.0)
            bnc_multi_add = torch.where(
                n_no_art_foes_b.unsqueeze(1) > 0.5,
                (3.0 * bnc_bounces) / n_valid_foes_b.unsqueeze(1).clamp_min(1.0),
                0.0,
            )
            bnc_eff_add = torch.where(n_hittable_is_one_b.unsqueeze(1), bnc_single_add, bnc_multi_add)
            bnc_mult_foes = torch.where(n_hittable_is_one_b.unsqueeze(1), 1.0, n_no_art_foes_b.unsqueeze(1).clamp_min(1.0))
            bnc_cap_delta = (
                _poison_eot_capped(st_p_b.unsqueeze(1) + bnc_eff_add, trig_now_b1, st_int_b.unsqueeze(1), st_slip_b.unsqueeze(1))
                - _poison_eot_capped(st_p_b.unsqueeze(1), trig_now_b1, st_int_b.unsqueeze(1), st_slip_b.unsqueeze(1))
            ).clamp_min(0.0) * bnc_mult_foes
            bnc_unc_delta = (
                _poison_eot_uncapped(st_p_b.unsqueeze(1) + bnc_eff_add, trig_now_b1)
                - _poison_eot_uncapped(st_p_b.unsqueeze(1), trig_now_b1)
            ).clamp_min(0.0) * bnc_mult_foes

            # Multi-enemy exact AoE & Accelerant (capped vs uncapped)
            trig_ob_b1 = 2.0 * trig_now_b1
            p_ob0 = torch.where(art_e <= 0.5, p_e + 9.0, p_e)
            p_ob1 = torch.where(art_e <= 0.5, p_e + 12.0, p_e)
            p_hz0 = torch.where(art_e <= 0.5, p_e + 4.0, p_e)
            p_hz1 = torch.where(art_e <= 0.5, p_e + 6.0, p_e)

            ob0_cap_e = torch.where(is_foe_hittable_bt, _poison_eot_capped(p_ob0, trig_ob_b1, intang_e, slip_e), 0.0)
            ob1_cap_e = torch.where(is_foe_hittable_bt, _poison_eot_capped(p_ob1, trig_ob_b1, intang_e, slip_e), 0.0)
            ob0_unc_e = torch.where(is_foe_hittable_bt, _poison_eot_uncapped(p_ob0, trig_ob_b1), 0.0)
            ob1_unc_e = torch.where(is_foe_hittable_bt, _poison_eot_uncapped(p_ob1, trig_ob_b1), 0.0)
            ob_cap_delta = torch.where(
                c_upg_bt > 0.5,
                (ob1_cap_e - capped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
                (ob0_cap_e - capped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
            )
            ob_unc_delta = torch.where(
                c_upg_bt > 0.5,
                (ob1_unc_e - uncapped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
                (ob0_unc_e - uncapped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
            )

            hz0_cap_e = torch.where(is_foe_hittable_bt, _poison_eot_capped(p_hz0, trig_now_b1, intang_e, slip_e), 0.0)
            hz1_cap_e = torch.where(is_foe_hittable_bt, _poison_eot_capped(p_hz1, trig_now_b1, intang_e, slip_e), 0.0)
            hz0_unc_e = torch.where(is_foe_hittable_bt, _poison_eot_uncapped(p_hz0, trig_now_b1), 0.0)
            hz1_unc_e = torch.where(is_foe_hittable_bt, _poison_eot_uncapped(p_hz1, trig_now_b1), 0.0)
            hz_cap_delta = torch.where(
                c_upg_bt > 0.5,
                (hz1_cap_e - capped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
                (hz0_cap_e - capped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
            )
            hz_unc_delta = torch.where(
                c_upg_bt > 0.5,
                (hz1_unc_e - uncapped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
                (hz0_unc_e - uncapped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
            )

            ac1_cap_e = torch.where(is_foe_alive_bt, _poison_eot_capped(p_e, trig_now_b1 + 1.0, intang_e, slip_e), 0.0)
            ac2_cap_e = torch.where(is_foe_alive_bt, _poison_eot_capped(p_e, trig_now_b1 + 2.0, intang_e, slip_e), 0.0)
            ac1_unc_e = torch.where(is_foe_alive_bt, _poison_eot_uncapped(p_e, trig_now_b1 + 1.0), 0.0)
            ac2_unc_e = torch.where(is_foe_alive_bt, _poison_eot_uncapped(p_e, trig_now_b1 + 2.0), 0.0)
            ac_cap_delta = torch.where(
                c_upg_bt > 0.5,
                (ac2_cap_e - capped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
                (ac1_cap_e - capped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
            )
            ac_unc_delta = torch.where(
                c_upg_bt > 0.5,
                (ac2_unc_e - uncapped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
                (ac1_unc_e - uncapped_eot_e).clamp_min(0.0).sum(dim=1, keepdim=True),
            )

            card_cap_eot_delta = (
                torch.where(is_st_p, st_cap_delta, 0.0)
                + torch.where(is_bub, bub_cap_delta, 0.0)
                + torch.where(is_bnc, bnc_cap_delta, 0.0)
                + torch.where(is_haze, hz_cap_delta, 0.0)
                + torch.where(is_ob, ob_cap_delta, 0.0)
                + torch.where(is_acc, ac_cap_delta, 0.0)
            )
            card_unc_eot_delta = (
                torch.where(is_st_p, st_unc_delta, 0.0)
                + torch.where(is_bub, bub_unc_delta, 0.0)
                + torch.where(is_bnc, bnc_unc_delta, 0.0)
                + torch.where(is_haze, hz_unc_delta, 0.0)
                + torch.where(is_ob, ob_unc_delta, 0.0)
                + torch.where(is_acc, ac_unc_delta, 0.0)
            )
            poison_cap_overest_gap = (card_unc_eot_delta - card_cap_eot_delta).clamp_min(0.0)

            # Residual correction of v1's uncapped & un-gated all_foes_poison_lethal:
            # +1.0 = genuinely ALL foes capped-Poison-lethal AND player survives pre-Poison EOT
            # -1.0 = v1 falsely thought all foes were Poison-lethal (due to Intangible/Slippery OR pre-Poison death!)
            true_safe_poison_win_b = all_foes_capped_lethal_b & (~pre_poison_self_lethal_now_b)
            v1_false_poison_win_b = all_foes_uncapped_lethal_b & (~true_safe_poison_win_b)
            true_all_foes_poison_lethal_safe_bt = torch.where(
                true_safe_poison_win_b,
                1.0,
                torch.where(v1_false_poison_win_b, -1.0, 0.0),
            ).unsqueeze(1).expand(B, T)

            # ---- 8. Blind Spot #3: TestSubject Phase-1 Enrage(3) & Adaptable Kill-Wipes-Enrage ----
            is_enr_foe_bt = is_foe_hittable_bt & (enr_e > 0.5)
            has_enr_foe_b = is_enr_foe_bt.any(dim=1)
            enr_max_b = torch.where(is_enr_foe_bt, enr_e, 0.0).amax(dim=1)
            enr_foe_hits_b = torch.where(is_enr_foe_bt, foe_atk_hits_e, 0.0).sum(dim=1).clamp_min(1.0)
            enr_foe_min_eff_hp_b = torch.where(
                is_enr_foe_bt, (foe_hp_bt - capped_eot_e).clamp_min(0.0), 1e9
            ).amin(dim=1)
            all_enr_already_poison_dead_b = (
                has_enr_foe_b & (~(is_enr_foe_bt & (~foe_capped_lethal_e))).all(dim=1)
            )
            card_kills_enr_foe_bt = (
                has_enr_foe_b.unsqueeze(1)
                & (~all_enr_already_poison_dead_b.unsqueeze(1))
                & ((card_dmg_bt + card_cap_eot_delta) >= enr_foe_min_eff_hp_b.unsqueeze(1))
                & ((card_dmg_bt + card_cap_eot_delta) > 0.0)
            )
            enr_dmg_delta_b = enr_max_b * enr_foe_hits_b * vuln_mult_b
            inc_excess_now_b = (incoming_dmg_b + blockable_eot_now_b - act_block_b).clamp_min(0.0) + unblockable_eot_now_b
            player_faces_lethal_b = inc_excess_now_b >= act_hp_b
            card_saves_turn_lethal = player_faces_lethal_b.unsqueeze(1) & (
                card_def_val_bt >= (inc_excess_now_b - act_hp_b + 1.0).unsqueeze(1).clamp_min(1.0)
            )
            is_low_val_enr_skill = is_skill_bt & (
                (card_def_val_bt <= enr_dmg_delta_b.unsqueeze(1)) | ((c_ecost_bt <= 0.5) & (~card_saves_turn_lethal))
            )
            enr_skill_mult = torch.where(
                all_enr_already_poison_dead_b.unsqueeze(1) & (~card_saves_turn_lethal),
                2.0,
                torch.where(is_low_val_enr_skill & (~card_saves_turn_lethal), 1.5, 1.0),
            )
            # Killing Enrage Phase 1 via Poison EOT kills BEFORE TestSubject acts (PowerModel.cs:534-537 wipes Enrage!)
            enrage_p1_skill_dmg_cost_bt = torch.where(
                is_skill_bt & has_enr_foe_b.unsqueeze(1) & (~card_kills_enr_foe_bt),
                _symlog(enr_dmg_delta_b.unsqueeze(1)) * enr_skill_mult,
                0.0,
            )
            enr_push_frac = ((card_dmg_bt + card_cap_eot_delta) / enr_foe_min_eff_hp_b.unsqueeze(1).clamp_min(1.0)).clamp(
                0.0, 1.0
            )
            enrage_p1_kill_push_bt = torch.where(
                has_enr_foe_b.unsqueeze(1),
                torch.where(
                    card_kills_enr_foe_bt,
                    1.0,
                    torch.where((~is_skill_bt) & (~all_enr_already_poison_dead_b.unsqueeze(1)), 0.5 * enr_push_frac, 0.0),
                ),
                0.0,
            )

            # Adaptable over-Poison waste guard (Phase 1/2 death wipes ALL Poison!)
            is_adap_foe_bt = is_foe_hittable_bt & (adap_e > 0.5)
            has_adap_foe_b = is_adap_foe_bt.any(dim=1)
            adap_rem_hp_b = torch.where(is_adap_foe_bt, (foe_hp_bt - capped_eot_e).clamp_min(0.0), 1e9).amin(dim=1)
            all_adap_already_poison_dead_b = (
                has_adap_foe_b & (~(is_adap_foe_bt & (~foe_capped_lethal_e))).all(dim=1)
            )
            is_any_poison_card_bt = is_st_p | is_bub | is_bnc | is_aoe_p | is_acc
            adap_over_frac = (
                (card_cap_eot_delta - adap_rem_hp_b.unsqueeze(1)).clamp_min(0.0)
                / card_cap_eot_delta.clamp_min(1.0)
            ).clamp(0.0, 1.0)
            adaptable_overpoison_waste_bt = torch.where(
                has_adap_foe_b.unsqueeze(1) & is_any_poison_card_bt,
                torch.where(all_adap_already_poison_dead_b.unsqueeze(1), 1.0, adap_over_frac),
                0.0,
            )

            # ---- 9. Blind Spot #4: InfestedPrism VitalSpark(3->6) + Tainted Negative-Block Suicide Guard ----
            vspark_sum_b = torch.where(is_foe_alive_bt, vspark_e, 0.0).sum(dim=1)
            has_vspark_b = vspark_sum_b > 0.5
            is_tainted_aff_bt = (self._id_aff_tainted > 0) & (c_aff_id_bt == self._id_aff_tainted)
            triggers_tainted_bt = has_vspark_b.unsqueeze(1) & (is_tainted_aff_bt | is_skill_bt)
            tainted_added_dmg_bt = torch.where(
                triggers_tainted_bt,
                vspark_sum_b.unsqueeze(1) * total_foe_atk_hits_b.unsqueeze(1) * vuln_mult_b.unsqueeze(1),
                0.0,
            )
            tainted_net_worse_bt = (
                triggers_tainted_bt
                & (total_foe_atk_hits_b.unsqueeze(1) > 0.5)
                & (tainted_added_dmg_bt > card_def_val_bt + 1e-4)
                & (~card_kills_all_directly)
            )
            tainted_flips_lethal_bt = (
                tainted_net_worse_bt
                & (~player_faces_lethal_b.unsqueeze(1))
                & (
                    (inc_excess_now_b.unsqueeze(1) + tainted_added_dmg_bt - card_def_val_bt)
                    >= act_hp_b.unsqueeze(1)
                )
            )
            tainted_suicide_flag_bt = torch.where(
                tainted_flips_lethal_bt, 2.0, torch.where(tainted_net_worse_bt, 1.0, 0.0)
            )

            # ---- 10. Blind Spot #5: Queen ChainsOfBinding(3) Per-Card BOUND Lockout ----
            is_bound_card_bt = (self._id_aff_bound > 0) & (c_aff_id_bt == self._id_aff_bound)
            bound_play_bt = can_play_bt & is_bound_card_bt
            n_bound_play_b = bound_play_bt.float().sum(dim=1)
            under_threat_b1 = (inc_excess_now_b > 0.5).unsqueeze(1)
            # Priority score among competing playable BOUND cards
            bound_score_threat = (
                torch.where(card_saves_turn_lethal | card_kills_all_directly, 100.0, 0.0)
                + 2.0 * card_def_val_bt
                + 0.5 * (card_dmg_bt + card_cap_eot_delta)
                + 2.0 * c_ecost_bt
            )
            bound_score_safe = card_dmg_bt + card_cap_eot_delta + 3.0 * c_ecost_bt + 0.5 * card_def_val_bt
            bound_score_bt = torch.where(under_threat_b1, bound_score_threat, bound_score_safe)
            max_bound_score_b = torch.where(bound_play_bt, bound_score_bt, -1e9).amax(dim=1, keepdim=True)
            bound_competing_bt = bound_play_bt & (n_bound_play_b.unsqueeze(1) >= 1.5)
            bound_is_top = bound_competing_bt & (bound_score_bt >= max_bound_score_b - 0.5)
            bound_gap_pen = (
                (max_bound_score_b - bound_score_bt) / max_bound_score_b.clamp_min(1.0)
            ).clamp(0.25, 1.0)
            bound_priority_delta_bt = torch.where(
                bound_competing_bt,
                torch.where(bound_is_top, 1.0, -bound_gap_pen),
                0.0,
            )

            # ---- 11. Blind Spot #6: Ringing/Plow, Surrounded, CrabRage, Sandpit vs Poison, Offering ----
            # (a) CeremonialBeast Ringing (1-card/turn lockout) & Plow stun threshold
            is_ring_card_bt = (
                ((self._id_aff_ringing > 0) & (c_aff_id_bt == self._id_aff_ringing))
                | p_ringing_b.unsqueeze(1)
            )
            ring_play_bt = can_play_bt & is_ring_card_bt
            n_ring_play_b = ring_play_bt.float().sum(dim=1)
            is_plow_foe_bt = is_foe_hittable_bt & (plow_e > 0.5)
            has_plow_foe_b = is_plow_foe_bt.any(dim=1)
            plow_gap_b = torch.where(is_plow_foe_bt, (foe_hp_bt - plow_e).clamp_min(0.0), 1e9).amin(dim=1)
            card_triggers_plow = (
                has_plow_foe_b.unsqueeze(1) & (card_dmg_bt >= plow_gap_b.unsqueeze(1)) & (card_dmg_bt > 0.0)
            )
            ring_score_bt = bound_score_bt + torch.where(card_triggers_plow, 50.0, 0.0)
            max_ring_score_b = torch.where(ring_play_bt, ring_score_bt, -1e9).amax(dim=1, keepdim=True)
            ring_competing_bt = ring_play_bt & (n_ring_play_b.unsqueeze(1) >= 1.5)
            ring_is_top = ring_competing_bt & (ring_score_bt >= max_ring_score_b - 0.5)
            ring_gap_pen = (
                (max_ring_score_b - ring_score_bt) / max_ring_score_b.clamp_min(1.0)
            ).clamp(0.25, 1.0)
            plow_push_bonus = torch.where(
                has_plow_foe_b.unsqueeze(1) & (card_dmg_bt > 0.0),
                torch.where(card_triggers_plow, 0.75, 0.4 * (card_dmg_bt / plow_gap_b.unsqueeze(1).clamp_min(1.0)).clamp(0.0, 1.0)),
                0.0,
            )
            ringing_or_plow_bt = torch.where(
                ring_competing_bt,
                torch.where(ring_is_top, 1.0, -ring_gap_pen),
                plow_push_bonus,
            )

            # (b) Crusher+Rocket Surrounded facing-flip 1.5x delta & CrabRage solo-kill guard
            tc6_present_b = tc6_b[:, 0] > 0.5
            tc6_facing_b = tc6_b[:, 1]
            tc6_flip_delta_b = tc6_b[:, 2]
            fc6_bt = fc6_flat.view(B, T, 2)
            fc6_present_e = fc6_bt[:, :, 0] > 0.5
            fc6_backstab_e = fc6_bt[:, :, 1] > 0.5

            # Default facing = Right (SurroundedPower.cs:19-27) when TURN_CALC6 is absent
            facing_right_b = torch.where(
                tc6_present_b,
                (tc6_facing_b > (float(SurroundedFacing6.RIGHT) - 0.5))
                & (tc6_facing_b < (float(SurroundedFacing6.RIGHT) + 0.5)),
                p_surrounded_b,
            )
            facing_left_b = tc6_present_b & (tc6_facing_b > (float(SurroundedFacing6.LEFT) - 0.5))
            has_back_pw_e = is_foe_hittable_bt & (back_l_e | back_r_e)
            fallback_backstab_e = has_back_pw_e & (
                (facing_right_b.unsqueeze(1) & back_l_e) | (facing_left_b.unsqueeze(1) & back_r_e)
            )
            is_backstab_e = torch.where(fc6_present_e, fc6_backstab_e, fallback_backstab_e)
            is_front_arm_e = has_back_pw_e & (~is_backstab_e)

            back_inc_b = torch.where(is_backstab_e, foe_inc_dmg_e, 0.0).sum(dim=1)
            front_inc_b = torch.where(is_front_arm_e, foe_inc_dmg_e, 0.0).sum(dim=1)
            fallback_flip_savings_b = (back_inc_b / 3.0) - (0.5 * front_inc_b)
            flip_savings_b = torch.where(tc6_present_b, -tc6_flip_delta_b, fallback_flip_savings_b)
            surrounded_flip_benefit_bt = torch.where(
                can_play_bt & p_surrounded_b.unsqueeze(1) & is_targeted_bt & (flip_savings_b.unsqueeze(1) > 0.5),
                _symlog(flip_savings_b.unsqueeze(1)),
                0.0,
            )

            # CrabRage: killing one arm gives +6 Str + 99 Block to the surviving partner arm
            is_crab_foe_bt = is_foe_hittable_bt & crab_rage_e
            n_crab_alive_b = is_crab_foe_bt.float().sum(dim=1)
            crab_eff_hp_e = (foe_hp_bt - capped_eot_e).clamp_min(0.0)
            crab_min_eff_b = torch.where(is_crab_foe_bt, crab_eff_hp_e, 1e9).amin(dim=1)
            crab_max_eff_b = torch.where(is_crab_foe_bt, crab_eff_hp_e, 0.0).amax(dim=1)
            crab_solo_kill_warn_bt = (
                (n_crab_alive_b >= 1.5).unsqueeze(1)
                & (~is_aoe_bt)
                & (crab_max_eff_b > 35.0).unsqueeze(1)
                & ((card_dmg_bt + card_cap_eot_delta) >= crab_min_eff_b.unsqueeze(1))
                & ((card_dmg_bt + card_cap_eot_delta) > 0.0)
            ).float()

            # (c) TheInsatiable SandpitPower vs PoisonPower Order (Hook.cs:1079-1091: Poison fires BEFORE Sandpit!)
            is_sandpit_foe_bt = is_foe_alive_bt & (sandpit_e > 0.5)
            has_sandpit_b = is_sandpit_foe_bt.any(dim=1)
            sandpit_min_b = torch.where(is_sandpit_foe_bt, sandpit_e, 999.0).amin(dim=1)
            sandpit_is_one_b = has_sandpit_b & (sandpit_min_b <= 1.5)
            sandpit_poison_saves_b = (
                sandpit_is_one_b
                & (~(is_sandpit_foe_bt & (~foe_capped_lethal_e))).all(dim=1)
                & (~pre_poison_self_lethal_now_b)
            )
            sandpit_rem_hp_b = torch.where(
                is_sandpit_foe_bt, (foe_hp_bt - capped_eot_e).clamp_min(0.0), 1e9
            ).amin(dim=1)
            card_kills_sandpit_foe = (
                sandpit_is_one_b.unsqueeze(1)
                & (~sandpit_poison_saves_b.unsqueeze(1))
                & ((card_dmg_bt + card_cap_eot_delta) >= sandpit_rem_hp_b.unsqueeze(1))
                & ((card_dmg_bt + card_cap_eot_delta) > 0.0)
            )
            frantic_waste_safe_sandpit = (
                is_frantic_bt
                & has_sandpit_b.unsqueeze(1)
                & (sandpit_min_b >= 2.5).unsqueeze(1)
                & (incoming_dmg_b > act_block_b + 0.5).unsqueeze(1)
            )
            sandpit_hand_sig_bt = torch.where(
                is_frantic_bt & sandpit_is_one_b.unsqueeze(1),
                torch.where(sandpit_poison_saves_b.unsqueeze(1), -1.0, 1.0),
                torch.where(
                    frantic_waste_safe_sandpit,
                    torch.where(player_faces_lethal_b.unsqueeze(1), -1.0, -0.5),
                    torch.where(card_kills_sandpit_foe, 1.0, 0.0),
                ),
            )

            # (d) Offering / self-HP-loss literal suicide guard (Offering.cs:32)
            self_hpl_kills_now = (eff_self_hpl_bt >= act_hp_b.unsqueeze(1)) & (eff_self_hpl_bt > 0.0)
            self_hpl_puts_in_lethal = (
                (eff_self_hpl_bt > 0.0)
                & (~self_hpl_kills_now)
                & ((act_hp_b.unsqueeze(1) - eff_self_hpl_bt) <= inc_excess_now_b.unsqueeze(1))
                & (inc_excess_now_b.unsqueeze(1) > 0.0)
            )
            self_hp_loss_lethal_guard_bt = torch.where(
                self_hpl_kills_now, 1.0, torch.where(self_hpl_puts_in_lethal, 0.5, 0.0)
            )

            # ---- 12. Decimillipede ReattachPower(25) Sync-Kill Math (Shared by Branch 1 & Branch 2) ----
            cr_model_bt = tr[:, :, self._cr_model].long()
            is_deci_model_bt = is_foe_any_bt & (
                ((self._cr_model_deci_f > 0) & (cr_model_bt == self._cr_model_deci_f))
                | ((self._cr_model_deci_m > 0) & (cr_model_bt == self._cr_model_deci_m))
                | ((self._cr_model_deci_b > 0) & (cr_model_bt == self._cr_model_deci_b))
            )
            is_reattach_seg_bt = is_foe_any_bt & ((reattach_e > 0.5) | is_deci_model_bt)
            n_reattach_total_b = is_reattach_seg_bt.float().sum(dim=1)
            is_multi_reattach_b = n_reattach_total_b >= 1.5
            is_reattach_alive_bt = is_reattach_seg_bt & is_foe_hittable_bt
            is_reattach_reviving_bt = is_reattach_seg_bt & (~is_foe_hittable_bt)
            n_reattach_reviving_b = is_reattach_reviving_bt.float().sum(dim=1)

            eff_hp_e = (foe_hp_bt - capped_eot_e).clamp_min(0.0)
            re_eff_x = torch.where(is_reattach_alive_bt, eff_hp_e, -1.0)
            re_top1_val = re_eff_x.amax(dim=1, keepdim=True)
            re_is_top1 = is_reattach_alive_bt & (re_eff_x >= re_top1_val - 1e-4)
            re_first_top1 = torch.where(re_is_top1, t_idx, T + 1).amin(dim=1, keepdim=True)
            re_is_first_top1 = t_idx == re_first_top1
            re_top2_val = torch.where(is_reattach_alive_bt & (~re_is_first_top1), eff_hp_e, -1.0).amax(
                dim=1, keepdim=True
            )
            max_other_reattach_eff_bt = torch.where(re_is_first_top1, re_top2_val, re_top1_val).clamp_min(0.0)
            min_reattach_eff_b = torch.where(is_reattach_alive_bt, eff_hp_e, 1e9).amin(dim=1)
            max_reattach_eff_b = re_top1_val.squeeze(1).clamp_min(0.0)

            reattach_in_sync_window_b = is_multi_reattach_b & (n_reattach_reviving_b >= 0.5)
            reattach_desync_risk_b = (
                is_multi_reattach_b
                & (n_reattach_reviving_b < 0.5)
                & (min_reattach_eff_b <= 15.0)
                & (max_reattach_eff_b > 25.0)
            )
            reattach_hand_sync_bt = torch.where(
                is_multi_reattach_b.unsqueeze(1),
                torch.where(
                    is_aoe_bt & ((card_dmg_bt + card_cap_eot_delta) > 0.0),
                    1.0,
                    torch.where(
                        reattach_in_sync_window_b.unsqueeze(1) & ((card_dmg_bt + card_cap_eot_delta) > 0.0),
                        1.0,
                        torch.where(
                            reattach_desync_risk_b.unsqueeze(1)
                            & is_targeted_bt
                            & ((card_dmg_bt + card_cap_eot_delta) > 0.0),
                            -0.5,
                            0.0,
                        ),
                    ),
                ),
                0.0,
            )

            # ---- 13. Assemble Branch 1: Acting-Seat Zone.HAND Ent.CARD (20 dims) ----
            hand_feats_bt = (
                torch.stack(
                    [
                        _symlog(pre_poison_hp_loss_now_b).unsqueeze(1).expand(B, T),   # 0: pre_poison_eot_loss_norm
                        pre_poison_self_lethal_rescue_bt,                              # 1: pre_poison_self_lethal_rescue
                        wp1_triggers_self_lethal_bt,                                   # 2: wp1_triggers_self_lethal
                        _symlog(card_cap_eot_delta),                                   # 3: true_capped_poison_eot_delta
                        _symlog(poison_cap_overest_gap),                               # 4: poison_cap_overest_gap
                        true_all_foes_poison_lethal_safe_bt,                           # 5: true_all_foes_poison_lethal_safe
                        enrage_p1_skill_dmg_cost_bt,                                   # 6: enrage_p1_skill_dmg_cost
                        enrage_p1_kill_push_bt,                                        # 7: enrage_p1_kill_push
                        adaptable_overpoison_waste_bt,                                 # 8: adaptable_overpoison_waste
                        _symlog(tainted_added_dmg_bt),                                 # 9: tainted_skill_added_dmg
                        tainted_suicide_flag_bt,                                       # 10: tainted_net_block_suicide
                        bound_play_bt.float(),                                         # 11: bound_is_afflicted_open
                        bound_priority_delta_bt,                                       # 12: bound_priority_delta
                        ringing_or_plow_bt,                                            # 13: ringing_or_plow_priority
                        surrounded_flip_benefit_bt,                                    # 14: surrounded_face_flip_benefit
                        crab_solo_kill_warn_bt,                                        # 15: crab_rage_solo_kill_warn
                        sandpit_hand_sig_bt,                                           # 16: sandpit_poison_saves_or_frantic_waste
                        self_hp_loss_lethal_guard_bt,                                  # 17: self_hp_loss_lethal_guard
                        reattach_hand_sync_bt,                                         # 18: reattach_hand_card_sync
                        wp1_hard_stop_bt,                                              # 19: wp1_all_poison_lethal_hard_stop
                    ],
                    dim=-1,
                )
                * is_hand_f.unsqueeze(-1)
            )
            hand_mask = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            hand_feats = hand_feats_bt.reshape(BT, SILENT2_HAND_DIM).to(dtype)

            # ---- 14. Assemble Branch 2: Living Hittable Enemy Ent.CREATURE (10 dims) ----
            # 0: Reattach sync-kill targeting (-1 solo-kill trap vs +1 even-HP/sync-window target)
            is_re_solo_trap_e = (
                is_reattach_alive_bt
                & is_multi_reattach_b.unsqueeze(1)
                & (n_reattach_reviving_b < 0.5).unsqueeze(1)
                & ((eff_hp_e <= 15.0) | foe_capped_lethal_e)
                & (max_other_reattach_eff_bt > 25.0)
            )
            is_re_even_target_e = (
                is_reattach_alive_bt
                & is_multi_reattach_b.unsqueeze(1)
                & (
                    reattach_in_sync_window_b.unsqueeze(1)
                    | (
                        (eff_hp_e >= max_reattach_eff_b.unsqueeze(1) - 1.0)
                        & (max_reattach_eff_b.unsqueeze(1) > 0.5)
                    )
                )
            )
            cre_reattach_sync = torch.where(
                is_re_solo_trap_e,
                -1.0,
                torch.where(is_re_even_target_e, 1.0, 0.0),
            )
            # 1: Reattach revive-window urgency & spread
            cre_reattach_urg = torch.where(
                is_reattach_alive_bt & is_multi_reattach_b.unsqueeze(1),
                (n_reattach_reviving_b.unsqueeze(1) / 2.0).clamp(0.0, 1.0)
                + 0.5
                * (
                    (eff_hp_e - min_reattach_eff_b.unsqueeze(1)).clamp_min(0.0)
                    / max_reattach_eff_b.unsqueeze(1).clamp_min(1.0)
                ).clamp(0.0, 1.0),
                0.0,
            )

            # 2: Per-enemy Intangible / Slippery / Nemesis Poison-capped flag
            cre_poison_capped_flag = torch.where(
                intang_e,
                1.0,
                torch.where(
                    slip_e > 0.5,
                    0.75 * (slip_e / 9.0).clamp(0.0, 1.0),
                    torch.where(nem_e, 0.25, 0.0),
                ),
            )
            # 3: Per-enemy exact uncapped-vs-capped Poison overestimation correction
            foe_poison_overest_e = (uncapped_eot_e - capped_eot_e).clamp_min(0.0)
            cre_poison_cap_corr = _symlog(foe_poison_overest_e) + (
                foe_uncapped_lethal_e & (~foe_capped_lethal_e)
            ).float()

            # 4: TestSubject Phase-1 Enrage killable / Adaptable over-Poison target
            max_hand_kill_pot_b = (can_play_f * (card_dmg_bt + card_cap_eot_delta)).sum(dim=1)
            enr_foe_killable_e = is_enr_foe_bt & (
                foe_capped_lethal_e | (eff_hp_e <= max_hand_kill_pot_b.unsqueeze(1))
            )
            adap_overpoisoned_e = (adap_e > 0.5) & (capped_eot_e > foe_hp_bt * 1.25)
            cre_test_subj_p1 = torch.where(
                is_enr_foe_bt,
                torch.where(enr_foe_killable_e, 1.0, 0.5 * (enr_e / 3.0).clamp(0.0, 2.0)),
                torch.where(adap_overpoisoned_e, -0.5, 0.0),
            )

            # 5: InfestedPrism VitalSpark / Tainted per-Skill damage escalation threat
            cre_vital_spark_threat = torch.where(
                vspark_e > 0.5,
                _symlog(vspark_e * foe_atk_hits_e.clamp_min(1.0) * vuln_mult_b.unsqueeze(1)),
                0.0,
            )

            # 6: Surrounded rear facing-flip 1.5x hazard + CrabRage partner-enrage caution
            crab_solo_target_warn_e = (
                is_crab_foe_bt
                & (n_crab_alive_b >= 1.5).unsqueeze(1)
                & (crab_eff_hp_e <= 20.0)
                & (crab_max_eff_b > 35.0).unsqueeze(1)
                & (crab_eff_hp_e < crab_max_eff_b.unsqueeze(1) - 10.0)
            )
            cre_surrounded_crab = torch.where(
                p_surrounded_b.unsqueeze(1) & is_backstab_e & (flip_savings_b.unsqueeze(1) > 0.5),
                1.0,
                torch.where(
                    p_surrounded_b.unsqueeze(1) & is_backstab_e & (flip_savings_b.unsqueeze(1) < -0.5),
                    -1.0,
                    torch.where(
                        p_surrounded_b.unsqueeze(1) & is_front_arm_e & (flip_savings_b.unsqueeze(1) > 0.5),
                        -0.5,
                        0.0,
                    ),
                ),
            ) - 0.5 * crab_solo_target_warn_e.float()

            # 7: TheInsatiable Sandpit == 1 Poison-lethal-saves override
            cre_sandpit_override = torch.where(
                sandpit_e > 0.5,
                torch.where(
                    sandpit_e <= 1.5,
                    torch.where(foe_capped_lethal_e & (~pre_poison_self_lethal_now_b.unsqueeze(1)), -1.0, 1.0),
                    0.3 / sandpit_e.clamp_min(1.0),
                ),
                0.0,
            )

            # 8: Queen vs TorchHeadAmalgam focus + ChainsOfBinding modulation
            is_queen_bt = is_foe_hittable_bt & (self._cr_model_queen > 0) & (cr_model_bt == self._cr_model_queen)
            is_amalgam_bt = is_foe_hittable_bt & (self._cr_model_amalgam > 0) & (cr_model_bt == self._cr_model_amalgam)
            has_queen_b = is_queen_bt.any(dim=1)
            has_amalgam_b = is_amalgam_bt.any(dim=1)
            queen_hp_b = torch.where(is_queen_bt, foe_hp_bt, 0.0).amax(dim=1)
            chains_mod_b1 = (1.0 + 0.25 * p_chains_b.float()).unsqueeze(1)
            cre_queen_amalgam = torch.where(
                is_queen_bt & has_amalgam_b.unsqueeze(1),
                1.0 * chains_mod_b1,
                torch.where(
                    is_amalgam_bt & has_queen_b.unsqueeze(1) & (queen_hp_b > 80.0).unsqueeze(1),
                    -1.0 * chains_mod_b1,
                    torch.where(is_queen_bt & p_chains_b.unsqueeze(1), 0.5, 0.0),
                ),
            )

            # 9: CeremonialBeast Plow stun proximity + Wriggler Infection/Buff priority
            is_wriggler_bt = (
                is_foe_hittable_bt & (self._cr_model_wriggler > 0) & (cr_model_bt == self._cr_model_wriggler)
            )
            plow_prox_e = torch.where(
                plow_e > 0.5,
                (1.0 - (foe_hp_bt - plow_e).clamp_min(0.0) / 100.0).clamp(0.1, 1.0),
                0.0,
            )
            wrig_prio_e = torch.where(is_wriggler_bt, torch.where(foe_sb_int_e, 1.0, 0.5), 0.0)
            cre_plow_or_wriggler = torch.maximum(plow_prox_e, wrig_prio_e)

            is_hit_f = is_foe_hittable_bt.float()
            cre_feats_bt = (
                torch.stack(
                    [
                        cre_reattach_sync,        # 0: reattach_sync_target_signal
                        cre_reattach_urg,         # 1: reattach_revive_urgency
                        cre_poison_capped_flag,   # 2: foe_poison_capped_flag
                        cre_poison_cap_corr,      # 3: foe_capped_poison_correction
                        cre_test_subj_p1,         # 4: foe_test_subject_p1_enrage_kill
                        cre_vital_spark_threat,   # 5: foe_vital_spark_tainted_threat
                        cre_surrounded_crab,      # 6: foe_surrounded_backstab_hazard
                        cre_sandpit_override,     # 7: foe_sandpit_poison_override
                        cre_queen_amalgam,        # 8: foe_queen_amalgam_chains
                        cre_plow_or_wriggler,     # 9: foe_plow_or_wriggler_priority
                    ],
                    dim=-1,
                )
                * is_hit_f.unsqueeze(-1)
            )
            cre_mask = (is_foe_hittable_bt & (cre_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            cre_feats = cre_feats_bt.reshape(BT, SILENT2_CRE_DIM).to(dtype)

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
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
        tok_owner: Tensor | None = None,
        all_rel0: Tensor | None = None,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply zero-init 2-branch Silent v2 residuals onto ``P_tok`` (``(BT, d)``)."""
        dtype = self.hand_in.weight.dtype
        if pre_feats is not None:
            hand_feats, hand_mask, cre_feats, cre_mask = pre_feats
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
            hand_feats, hand_mask, cre_feats, cre_mask = self.extract_features(
                tok_types, tok_raw, kid_types, kid_raw, kid_owner, T, BT, B, dtype,
                tok_owner=tok_owner, all_types=types, all_raw=raw, all_rel0=all_rel0,
            )

        out_dtype = P_tok.dtype
        h_hand = F.gelu(self.hand_in(self.hand_ln(hand_feats)), approximate="tanh")
        d_hand = self.hand_out(h_hand).to(out_dtype) * hand_mask.to(out_dtype).unsqueeze(-1)

        h_cre = F.gelu(self.cre_in(self.cre_ln(cre_feats)), approximate="tanh")
        d_cre = self.cre_out(h_cre).to(out_dtype) * cre_mask.to(out_dtype).unsqueeze(-1)

        return P_tok + (d_hand + d_cre)
