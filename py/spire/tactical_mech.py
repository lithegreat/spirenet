"""Direct Zero-Init Tactical, Power, Forecast, Map-DAG, Shop & Event Mechanism Encoder (``model.tactical_mech``).

Addresses four P0/P1 structural blind spots verified across the full STS2 v0.113.1 stack with ZERO
C# host / wire / tokenizer / collator changes and bit-exact 0.0 lossless checkpoint migration:

1. **PowerMech (``Ent.POWER`` + global flags)**:
   - Discrete small-integer amount buckets ``[-4..-1, 0..16, >16, <-4]`` + exact ``0/1/2/<0`` flags
     (fixes ``symlog`` squashing on Buffer, Intangible, Artifact, HardenedShell==0, EchoForm, Burst,
     Panache, Impaled, Weak/Vulnerable/Frail 1-turn expiration, and countdown powers).
   - 20 auto-parsed semantic power tags from ``fair-localization-eng.json`` (or ``catalog.json`` text).
2. **ForecastMultiHitFix (``Ent.FORECAST`` + global t+1/t+2 threat)**:
   - Computes exact true multi-hit expected damage ``dmg * max(hits, 1) * prob * 1e-4`` (fixing the
     base tokenizer's ``DMG * PROB`` omission of ``HITS``) and pools t+1/t+2 threat directly to global.
3. **Exact 16-Step GPU Map DAG Path DP (``Ent.MAP_NODE`` + ``batch["edges"]``)**:
   - Runs 16 vectorized edge-relaxation steps over the full directed act map graph already present in
     ``batch["edges"]``, attaching exact per-node full-act path maxima/distances (``max_elites``,
     ``min_elites``, ``max_rests``, ``max_shops``, ``max_events``, ``max_quests``, ``dist_elite``,
     ``dist_rest``, ``dist_shop``, ``dist_quest``, ``rest_before_elite``, ``needs_flight`` for WingedBoots)
     directly to every ``Ent.MAP_NODE`` token in 1 hop.
4. **Shop Budget + EventOptionMech + Expanded 5-Class Globals (``Ent.OPTION`` + ``Ent.GLOBAL``)**:
   - Auto-parsed 20-dim semantic prior for all ~234 ``event_option_key`` entries (including the 20
     hardcoded-number event options with zero ``VARS`` rows).
   - Shop budget features (``symlog(max(0, gold - price))``, ``price/gold``, ``can_afford_plus_removal``,
     ``MAW_BANK`` active warning, ``FOUL_POTION`` merchant bonus).
   - Expanded 5-class global conjunctions: Defect ``GlassOrb`` AoE / ``DarkOrb`` weakest-enemy lethal /
     ``GoldPlatedCables`` / ``ConsumingShadow`` last-orb evoke / unique orb types / full-slot overflow
     evoke; Silent ``Sly`` / ``GrandFinale (draw==0)`` / hand Shivs; Ironclad ``BodySlam`` / ``Exhaust``;
     Macro ``PAELS_WING`` armed / ``REST`` bonus relics.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .relic_mech import (
    S_BLOCK,
    S_DRAW,
    S_EXHAUST,
    S_GOLD,
    S_HP,
    S_ORB_CAP,
    MechShared,
    MechSlots,
    build_mech_shared,
    build_orb_type_table,
)

from .schema import (
    CardCol,
    CreatureCol,
    CreatureKind,
    ForecastCol,
    G,
    ItemZone,
    Kind,
    MapNodeCol,
    MapNodeFlag,
    MapNodeState,
    OptionCol,
    OptionFlag,
    OptionKind,
    OrbCol,
    PotionCol,
    PotionFlag,
    PowerCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    Zone,
)
from .tokenize import Ent, TokenLayout
from .vocab import Catalog

TACTICAL_MECH_INIT_SEED = 0x5441434D  # "TACM"
TACTICAL_EMB_STD = 0.25

# 20 auto-parsed semantic tags per power vocab row
PW_NEGATE_DMG = 0
PW_ARTIFACT = 1
PW_REPLAY_NEXT = 2
PW_FREE_CARD = 3
PW_CARD_LIMIT = 4
PW_EVERY_N = 5
PW_COUNTDOWN = 6
PW_EXPIRE_DEBUFF = 7
PW_BLOCK_PERSIST = 8
PW_THORNS = 9
PW_REVIVE_SPLIT = 10
PW_STAT_SCALE = 11
PW_DOT = 12
PW_ORB_SYNERGY = 13
PW_EXHAUST_SYNERGY = 14
PW_DRAW_SYNERGY = 15
PW_IS_BUFF = 16
PW_IS_DEBUFF = 17
PW_IS_SINGLE = 18
PW_IS_COUNTER = 19
N_POWER_MECH = 20

N_PW_AMT_BUCKETS = 23  # 0: <-4, 1..4: -4..-1, 5..21: 0..16, 22: >16
D_PW_AMT_EMB = 16
POWER_IN_DIM = N_POWER_MECH + D_PW_AMT_EMB + 6  # 42

FORECAST_IN_DIM = 8
MAP_DP_DIM = 16

# 20 auto-parsed semantic tags per event_option_key vocab row
EV_HEAL = 0
EV_LOSE_HP = 1
EV_GAIN_MAXHP = 2
EV_LOSE_MAXHP = 3
EV_GAIN_GOLD = 4
EV_LOSE_GOLD = 5
EV_ADD_CURSE = 6
EV_REMOVE_CARD = 7
EV_UPGRADE_CARD = 8
EV_TRANSFORM_CARD = 9
EV_ENCHANT_CARD = 10
EV_DUPLICATE_CARD = 11
EV_GAIN_CARD = 12
EV_GAIN_RELIC = 13
EV_LOSE_RELIC = 14
EV_GAIN_POTION = 15
EV_START_COMBAT = 16
EV_LEAVE = 17
EV_HARDCODED_NUM = 18
EV_IS_RISKY = 19
N_EVENT_MECH = 20

OPTION_IN_DIM = N_EVENT_MECH + 8  # 28
GLOBAL_IN_DIM = 48

MAP_DP_STEPS = 16
SLY_KEYWORD_BIT = 1 << 5  # CardKeyword.Sly = 6 -> bit (6 - 1) = 5

_LOC_CACHE: dict[str, dict[str, dict[str, str]]] = {}


def _symlog(x: Tensor) -> Tensor:
    return x.sign() * x.abs().log1p()


def _opt_id(vocab: Any, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


def load_localization_tables(extra_path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """Locate and cache ``fair-localization-eng.json`` tables (empty dict if unavailable in synthetic tests)."""
    candidates: list[Path] = []
    if extra_path is not None:
        candidates.append(Path(extra_path))
    env_loc = os.environ.get("SPIREHOST_LOCALIZATION")
    if env_loc:
        candidates.append(Path(env_loc))
    env_game = os.environ.get("SPIREHOST_GAME_DIR")
    if env_game:
        candidates.append(Path(env_game) / "fair-localization-eng.json")
    alt_dir = Path(__file__).resolve().parents[3]
    candidates.extend([
        Path("/workspace/sts2/host/game-v01140/fair-localization-eng.json"),
        Path("/workspace/sts2/host/game-v01131/fair-localization-eng.json"),
        Path("/workspace/sts2/host/game/fair-localization-eng.json"),
        alt_dir / "advisor-mod" / "hostbuild" / "game" / "fair-localization-eng.json",
        Path(r"C:\Users\yl\cc\sts2\alt\advisor-mod\hostbuild\game\fair-localization-eng.json"),
        Path(r"C:\Users\yl\cc\sts2\runtime\fair-localization-eng.json"),
    ])
    for p in candidates:
        key = str(p)
        if key in _LOC_CACHE:
            return _LOC_CACHE[key]
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                tables = data.get("tables", data)
                if isinstance(tables, dict):
                    _LOC_CACHE[key] = tables
                    return tables
            except Exception:
                continue
    return {}


def require_localization_tables() -> None:
    """Real runs of a model with ``tactical_mech``: stop when the localisation bundle is missing."""
    if not load_localization_tables():
        raise FileNotFoundError(
            "fair-localization-eng.json not found: run host/tools/prepare_game_dir.py (it writes host/game/), or set "
            "SPIREHOST_GAME_DIR / SPIREHOST_LOCALIZATION for this process"
        )


def parse_power_mech(name: str, rec: Mapping[str, Any] | None, loc_text: str = "") -> np.ndarray:
    """Parse one power vocab name + catalog entry + localization text into 20 semantic flags."""
    vec = np.zeros(N_POWER_MECH, dtype=np.float32)
    nm = name.upper()
    tl = (loc_text or (str(rec.get("text") or "") if rec else "")).lower()
    ptype = str((rec or {}).get("type") or "")
    stype = str((rec or {}).get("stack_type") or "")

    if ptype == "Buff":
        vec[PW_IS_BUFF] = 1.0
    elif ptype == "Debuff":
        vec[PW_IS_DEBUFF] = 1.0
    if stype == "Single":
        vec[PW_IS_SINGLE] = 1.0
    elif stype == "Counter":
        vec[PW_IS_COUNTER] = 1.0

    if any(k in nm for k in ("BUFFER", "INTANGIBLE", "HARDENED_SHELL", "HARD_TO_KILL", "SLIPPERY")) or re.search(
        r"prevent.*damage|reduce.*damage.*to\s+\[?blue\]?1|cannot lose more than", tl
    ):
        vec[PW_NEGATE_DMG] = 1.0
    if "ARTIFACT" in nm or "negate the next" in tl:
        vec[PW_ARTIFACT] = 1.0
    if any(k in nm for k in ("ECHO_FORM", "BURST", "DUPLICATION", "ONE_TWO_PUNCH", "SIGNAL_BOOST", "KI_VERSE", "DOUBLE_DAMAGE", "PEN_NIB")) or re.search(
        r"played twice|play.*twice|additional time", tl
    ):
        vec[PW_REPLAY_NEXT] = 1.0
    if any(k in nm for k in ("VOID_FORM", "FREE_", "VEILPIERCER", "CORRUPTION", "BULLET_TIME")) or re.search(
        r"costs?\s+\[?blue\]?0|free to play", tl
    ):
        vec[PW_FREE_CARD] = 1.0
    if any(k in nm for k in ("RINGING", "SLOTH", "ENCORE", "SMOGGY", "CHAINS_OF_BINDING")) or re.search(
        r"cannot play more than|only play.*card", tl
    ):
        vec[PW_CARD_LIMIT] = 1.0
    if any(k in nm for k in ("PANACHE", "ORBIT", "AUTOMATION", "PALE_BLUE_DOT", "WITHERING_PRESENCE", "FERAL", "IMPALED", "CACOPHONY")) or re.search(
        r"every.*card|every.*energy|hits? to dislodge", tl
    ):
        vec[PW_EVERY_N] = 1.0
    if any(k in nm for k in ("THE_BOMB", "EXPLOSIVE", "HATCH", "SLUMBER", "ASLEEP", "SANDPIT", "ESCAPE_ARTIST", "MAGIC_BOMB", "DEMISE")) or re.search(
        r"in\s+\[?blue\]?\{amount\}|flee|explode", tl
    ):
        vec[PW_COUNTDOWN] = 1.0
    if any(k in nm for k in ("WEAK", "VULNERABLE", "FRAIL")):
        vec[PW_EXPIRE_DEBUFF] = 1.0
    if any(k in nm for k in ("BARRICADE", "BLUR", "RETAIN_HAND", "WELL_LAID_PLANS", "EQUILIBRIUM")) or re.search(
        r"block is not removed|retain", tl
    ):
        vec[PW_BLOCK_PERSIST] = 1.0
    if any(k in nm for k in ("THORNS", "FLAME_BARRIER", "STATIC_DISCHARGE", "SHARP_HIDE", "SPORE_CLOUD", "BEAT_OF_DEATH", "SKITTISH")) or re.search(
        r"whenever.*attacked|whenever you play.*take", tl
    ):
        vec[PW_THORNS] = 1.0
    if any(k in nm for k in ("ADAPTABLE", "REATTACH", "ILLUSION", "SPLIT", "MINION", "REVIVE")) or re.search(
        r"revive|respawn|reattach|split", tl
    ):
        vec[PW_REVIVE_SPLIT] = 1.0
    if any(k in nm for k in ("STRENGTH", "DEXTERITY", "FOCUS", "VIGOR", "ACCURACY", "RITUAL", "DEMON_FORM", "PLATING", "REGEN", "METALLICIZE", "AIM", "STRETCH")):
        vec[PW_STAT_SCALE] = 1.0
    if any(k in nm for k in ("POISON", "DOOM", "DEMISE", "MAGIC_BOMB", "CONSTRICTED", "INSATIABLE")):
        vec[PW_DOT] = 1.0
    if any(k in nm for k in ("LOOP", "ELECTRODYNAMICS", "HAILSTORM", "CONSUMING_SHADOW", "COOLANT", "CREATIVE_AI", "STORM", "HEATSINKS")):
        vec[PW_ORB_SYNERGY] = 1.0
    if any(k in nm for k in ("DARK_EMBRACE", "FEEL_NO_PAIN", "CHARONS_ASHES", "JUGGERNAUT", "RUPTURE")) or "exhaust" in tl:
        vec[PW_EXHAUST_SYNERGY] = 1.0
    if "draw" in tl or any(k in nm for k in ("DRAW", "AFTER_IMAGE", "THOUSAND_CUTS", "PANACHE")):
        vec[PW_DRAW_SYNERGY] = 1.0
    return vec


def parse_event_option_mech(key: str, desc: str) -> np.ndarray:
    """Parse one ``event_option_key`` + localization description into 20 signed semantic features."""
    vec = np.zeros(N_EVENT_MECH, dtype=np.float32)
    ku = key.upper()
    tl = (desc or "").lower()

    if not tl:
        if any(k in ku for k in ("LEAVE", "EXIT", "PROCEED", "CONTINUE", "DECLINE", "SKIP", "IGNORE", "WALK_AWAY")):
            vec[EV_LEAVE] = 1.0
        return vec

    if re.search(r"heal\b|restore.*hp", tl):
        vec[EV_HEAL] = 1.0
    if re.search(r"lose\s+[^.]*\bhp\b|take\s+[^.]*damage|suffer\s+[^.]*damage", tl) and "max hp" not in tl:
        vec[EV_LOSE_HP] = 1.0
    elif re.search(r"take\s+[^.]*damage|lose\s+\[?red\]?[\{\w\d\}]+\[?/red\]?\s+hp\b", tl):
        vec[EV_LOSE_HP] = 1.0
    if re.search(r"(?:gain|increase)\s+[^.]*max\s*hp", tl):
        vec[EV_GAIN_MAXHP] = 1.0
    if re.search(r"lose\s+[^.]*max\s*hp", tl):
        vec[EV_LOSE_MAXHP] = 1.0
    if re.search(r"(?:gain|obtain|receive|earn)\s+[^.]*gold", tl):
        vec[EV_GAIN_GOLD] = 1.0
    if re.search(r"(?:lose|pay|spend)\s+[^.]*gold", tl):
        vec[EV_LOSE_GOLD] = 1.0
    if re.search(r"curse|become cursed|regret|doubt|injury|normality|pain|parasite|shame|writhe|clumsy|decay|greed", tl):
        vec[EV_ADD_CURSE] = 1.0
    if re.search(r"\bremove\b", tl):
        vec[EV_REMOVE_CARD] = 1.0
    if re.search(r"\bupgrade\b", tl):
        vec[EV_UPGRADE_CARD] = 1.0
    if re.search(r"\btransform\b", tl):
        vec[EV_TRANSFORM_CARD] = 1.0
    if re.search(r"\benchant\b", tl):
        vec[EV_ENCHANT_CARD] = 1.0
    if re.search(r"\bduplicate\b|\bcopy\b", tl):
        vec[EV_DUPLICATE_CARD] = 1.0
    if re.search(r"(?:obtain|gain|add|choose)\s+[^.]*card|add\s+\[gold\]", tl):
        vec[EV_GAIN_CARD] = 1.0
    if re.search(r"(?:obtain|gain|receive)\s+[^.]*relic", tl):
        vec[EV_GAIN_RELIC] = 1.0
    if re.search(r"(?:lose|trade|give|sacrifice)\s+[^.]*relic", tl):
        vec[EV_LOSE_RELIC] = 1.0
    if re.search(r"(?:obtain|gain|receive)\s+[^.]*potion", tl):
        vec[EV_GAIN_POTION] = 1.0
    if re.search(r"\bfight\b|\bcombat\b|\bbattle\b|\bambush\b", tl):
        vec[EV_START_COMBAT] = 1.0
    if re.search(r"\bleave\b|\bproceed\b|\bignore\b|\bwalk away\b|\bnothing\b", tl) or any(
        k in ku for k in ("LEAVE", "EXIT", "PROCEED", "DECLINE", "SKIP")
    ):
        vec[EV_LEAVE] = 1.0

    # Extract largest hardcoded numeric literal in description (covers the 20 hardcoded-number options!)
    nums = [int(m) for m in re.findall(r"(?:\[blue\]|\[green\]|\[red\]|\[gold\]|\b)(\d{1,4})(?:\[/\w+\]|\b)", tl)]
    if nums:
        vec[EV_HARDCODED_NUM] = float(np.log1p(max(nums)))
    if vec[EV_LOSE_HP] > 0.5 or vec[EV_LOSE_MAXHP] > 0.5 or vec[EV_ADD_CURSE] > 0.5 or vec[EV_START_COMBAT] > 0.5 or "%" in tl:
        vec[EV_IS_RISKY] = 1.0
    return vec


def build_tactical_mech_tables(
    catalog: Catalog | None,
    n_power_rows: int,
    n_event_opt_rows: int,
    loc_tables: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (power_mech (n_power_rows, 20), event_opt_mech (n_event_opt_rows, 20))."""
    pw_tbl = np.zeros((n_power_rows, N_POWER_MECH), dtype=np.float32)
    ev_tbl = np.zeros((n_event_opt_rows, N_EVENT_MECH), dtype=np.float32)
    if catalog is None:
        return pw_tbl, ev_tbl
    vocab = catalog.vocab
    loc = load_localization_tables() if loc_tables is None else loc_tables
    pw_loc = loc.get("powers", {})
    ev_loc = loc.get("events", {})
    anc_loc = loc.get("ancients", {})

    if "power" in vocab.categories:
        pw_cat = catalog.entries.get("power", {})
        for idx, nm in enumerate(vocab["power"].entries):
            if idx >= n_power_rows:
                break
            if idx < 2:
                continue
            txt = pw_loc.get(f"{nm}.smartDescription") or pw_loc.get(f"{nm}.description") or ""
            rec = pw_cat.get(idx) if isinstance(pw_cat, Mapping) else None
            pw_tbl[idx] = parse_power_mech(nm, rec if isinstance(rec, Mapping) else None, txt)

    if "event_option_key" in vocab.categories:
        for idx, key in enumerate(vocab["event_option_key"].entries):
            if idx >= n_event_opt_rows:
                break
            if idx < 2:
                continue
            desc = (
                ev_loc.get(f"{key}.description")
                or anc_loc.get(f"{key}.description")
                or ev_loc.get(key)
                or anc_loc.get(key)
                or ""
            )
            ev_tbl[idx] = parse_event_option_mech(key, desc)
    return pw_tbl, ev_tbl


def tactical_mech_init(d_model: int, init_std: float) -> dict[str, Tensor]:
    """Deterministic direct zero-init weights (0.0 forward delta at migration; 1.0x Step-1 gradients)."""
    del init_std
    g = torch.Generator().manual_seed(TACTICAL_MECH_INIT_SEED)
    return {
        "pw_amt_emb.weight": torch.empty(N_PW_AMT_BUCKETS, D_PW_AMT_EMB).normal_(0.0, TACTICAL_EMB_STD, generator=g),
        "power_in.weight": torch.zeros(d_model, POWER_IN_DIM),
        "forecast_fix_in.weight": torch.zeros(d_model, FORECAST_IN_DIM),
        "map_dp_in.weight": torch.zeros(d_model, MAP_DP_DIM),
        "option_in.weight": torch.zeros(d_model, OPTION_IN_DIM),
        "global_in.weight": torch.zeros(d_model, GLOBAL_IN_DIM),
        "global_post.weight": torch.zeros(d_model, GLOBAL_IN_DIM),
    }


def _tactical_map_dp_step(
    dp: Tensor,
    eu12: Tensor,
    ev: Tensor,
    bias: Tensor,
    mult: Tensor,
    lo: Tensor,
    hi: Tensor,
) -> Tensor:
    """Pure functional single 12-channel Map DAG DP relaxation step (compiled once & looped in CompiledSpireNet)."""
    BT = bias.shape[0]
    with torch.amp.autocast(dp.device.type, enabled=False):
        nxt = torch.zeros_like(dp)
        nxt.scatter_reduce_(0, eu12, dp.index_select(0, ev), reduce="amax", include_self=True)
        nxt[:BT] = (bias + nxt[:BT] * mult).clamp(lo, hi)
    return nxt


class TacticalMech(nn.Module):
    """Direct zero-init PowerMech + ForecastMultiHitFix + 16-step GPU Map DAG DP + Shop/Event/Class Globals."""

    power_mech: Tensor
    event_opt_mech: Tensor
    _pw_g_table: Tensor
    _pw_g_mask_idx: Tensor
    _rel_flag_tbl: Tensor
    _mp_type_tbl: Tensor
    _orb_type_tbl: Tensor
    _seat_cols: Tensor

    def __init__(self, layout: TokenLayout, catalog: Catalog | None, d_model: int, init_std: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_power_rows = layout.regions["power"][1]
        self.n_relic_rows = layout.regions["relic"][1]
        self.n_event_opt_rows = layout.regions["event_option_key"][1] if "event_option_key" in layout.regions else 2
        self._event_opt_off = (
            int(layout.opt_key_off[int(OptionKind.EVENT_OPTION)])
            if int(OptionKind.EVENT_OPTION) < len(layout.opt_key_off)
            else 0
        )

        pw_tbl, ev_tbl = build_tactical_mech_tables(catalog, self.n_power_rows, self.n_event_opt_rows)
        self.register_buffer("power_mech", torch.from_numpy(pw_tbl), persistent=False)
        self.register_buffer("event_opt_mech", torch.from_numpy(ev_tbl), persistent=False)

        orb_tbl, _ = build_orb_type_table(layout, catalog)
        self.register_buffer("_orb_type_tbl", orb_tbl, persistent=False)
        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer("_seat_cols", torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long), persistent=False)

        vocab = catalog.vocab if catalog is not None else None
        # MapPointType vocab ids
        self._mp_unknown = _opt_id(vocab, "enum:MapPointType", "Unknown")
        self._mp_shop = _opt_id(vocab, "enum:MapPointType", "Shop")
        self._mp_treasure = _opt_id(vocab, "enum:MapPointType", "Treasure")
        self._mp_rest = _opt_id(vocab, "enum:MapPointType", "RestSite")
        self._mp_monster = _opt_id(vocab, "enum:MapPointType", "Monster")
        self._mp_elite = _opt_id(vocab, "enum:MapPointType", "Elite")

        self._n_mp_rows = layout.regions["enum:MapPointType"][1] if "enum:MapPointType" in layout.regions else 2
        mp_tbl = np.zeros((self._n_mp_rows, 5), dtype=np.float32)  # [elite, rest, shop, unk, fight]
        if 0 < self._mp_elite < self._n_mp_rows:
            mp_tbl[self._mp_elite, 0] = 1.0
            mp_tbl[self._mp_elite, 4] = 1.0
        if 0 < self._mp_rest < self._n_mp_rows:
            mp_tbl[self._mp_rest, 1] = 1.0
        if 0 < self._mp_shop < self._n_mp_rows:
            mp_tbl[self._mp_shop, 2] = 1.0
        if 0 < self._mp_unknown < self._n_mp_rows:
            mp_tbl[self._mp_unknown, 3] = 1.0
        if 0 < self._mp_monster < self._n_mp_rows:
            mp_tbl[self._mp_monster, 4] = 1.0
        self.register_buffer("_mp_type_tbl", torch.from_numpy(mp_tbl), persistent=False)

        # Key power / relic / potion / orb / card ids
        self._id_intangible = _opt_id(vocab, "power", "INTANGIBLE_POWER")
        self._id_buffer = _opt_id(vocab, "power", "BUFFER_POWER")
        self._id_artifact = _opt_id(vocab, "power", "ARTIFACT_POWER")
        self._id_hardened_shell = _opt_id(vocab, "power", "HARDENED_SHELL_POWER")
        self._id_slippery = _opt_id(vocab, "power", "SLIPPERY_POWER")
        self._id_hard_to_kill = _opt_id(vocab, "power", "HARD_TO_KILL_POWER")
        # Independent truth-fix gate for Defect DarkOrb exact target tie-break & damage-cap powers
        # (agy-1129-second-sweep Item 3): default ON iff public_inputs_v2=True, disable via SPIRE_DISABLE_DARK_ORB_FIX=1.
        self._dark_orb_fix: bool = bool(getattr(layout, "public_inputs_v2", False)) and (
            os.environ.get("SPIRE_DISABLE_DARK_ORB_FIX", "").strip().lower() not in ("1", "true", "yes")
        )
        self._id_corruption = _opt_id(vocab, "power", "CORRUPTION_POWER")
        self._id_weak = _opt_id(vocab, "power", "WEAK_POWER")
        self._id_vuln = _opt_id(vocab, "power", "VULNERABLE_POWER")
        self._id_frail = _opt_id(vocab, "power", "FRAIL_POWER")
        self._id_impaled = _opt_id(vocab, "power", "IMPALED_POWER")
        self._id_poison = _opt_id(vocab, "power", "POISON_POWER")
        self._id_barricade = _opt_id(vocab, "power", "BARRICADE_POWER")
        self._id_blur = _opt_id(vocab, "power", "BLUR_POWER")

        # Precompute 23-col static power-global table + 5-mask group selector
        # Groups: 0=pw_on_p, 1=pw_on_p&(amt==1), 2=pw_on_e, 3=pw_on_e&(amt==1), 4=pw_on_e&(amt<=0)
        pw_g_tbl = np.zeros((self.n_power_rows, 23), dtype=np.float32)
        def _set_pw(col: int, pid: int) -> None:
            if 0 < pid < self.n_power_rows:
                pw_g_tbl[pid, col] = 1.0
        _set_pw(0, self._id_intangible)
        _set_pw(1, self._id_buffer)
        _set_pw(2, self._id_buffer)
        _set_pw(3, self._id_artifact)
        pw_g_tbl[:, 4] = (pw_tbl[:, PW_REPLAY_NEXT] > 0.5).astype(np.float32)
        pw_g_tbl[:, 5] = (pw_tbl[:, PW_FREE_CARD] > 0.5).astype(np.float32)
        pw_g_tbl[:, 6] = (pw_tbl[:, PW_CARD_LIMIT] > 0.5).astype(np.float32)
        pw_g_tbl[:, 7] = (pw_tbl[:, PW_BLOCK_PERSIST] > 0.5).astype(np.float32)
        _set_pw(8, self._id_corruption)
        pw_g_tbl[:, 9] = (pw_tbl[:, PW_EVERY_N] > 0.5).astype(np.float32)
        _set_pw(10, self._id_weak)
        _set_pw(11, self._id_vuln)
        _set_pw(12, self._id_frail)
        pw_g_tbl[:, 13] = (pw_tbl[:, PW_EXHAUST_SYNERGY] > 0.5).astype(np.float32)
        pw_g_tbl[:, 14] = (pw_tbl[:, PW_ORB_SYNERGY] > 0.5).astype(np.float32)
        _set_pw(15, self._id_intangible)
        _set_pw(16, self._id_hardened_shell)
        _set_pw(17, self._id_artifact)
        pw_g_tbl[:, 18] = (pw_tbl[:, PW_THORNS] > 0.5).astype(np.float32)
        _set_pw(19, self._id_impaled)
        pw_g_tbl[:, 20] = (pw_tbl[:, PW_COUNTDOWN] > 0.5).astype(np.float32)
        pw_g_tbl[:, 21] = (pw_tbl[:, PW_REVIVE_SPLIT] > 0.5).astype(np.float32)
        _set_pw(22, self._id_vuln)
        pw_g_mask_idx = [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 2, 4, 2, 2, 3, 3, 2, 3]
        self.register_buffer("_pw_g_table", torch.from_numpy(pw_g_tbl), persistent=False)
        self.register_buffer("_pw_g_mask_idx", torch.tensor(pw_g_mask_idx, dtype=torch.long), persistent=False)

        self._id_maw_bank = _opt_id(vocab, "relic", "MAW_BANK")
        self._id_paels_wing = _opt_id(vocab, "relic", "PAELS_WING")
        self._id_gold_cables = _opt_id(vocab, "relic", "GOLD_PLATED_CABLES")
        self._id_regal_pillow = _opt_id(vocab, "relic", "REGAL_PILLOW")
        self._id_stone_humid = _opt_id(vocab, "relic", "STONE_HUMIDIFIER")
        self._id_dream_catcher = _opt_id(vocab, "relic", "DREAM_CATCHER")
        self._id_tiny_mailbox = _opt_id(vocab, "relic", "TINY_MAILBOX")

        rel_tbl = np.zeros((self.n_relic_rows, 4), dtype=np.float32)
        if 0 < self._id_maw_bank < self.n_relic_rows:
            rel_tbl[self._id_maw_bank, 0] = 1.0
        if 0 < self._id_paels_wing < self.n_relic_rows:
            rel_tbl[self._id_paels_wing, 1] = 1.0
        if 0 < self._id_gold_cables < self.n_relic_rows:
            rel_tbl[self._id_gold_cables, 2] = 1.0
        for rid_rest in (self._id_regal_pillow, self._id_stone_humid, self._id_dream_catcher, self._id_tiny_mailbox):
            if 0 < rid_rest < self.n_relic_rows:
                rel_tbl[rid_rest, 3] = 1.0
        self.register_buffer("_rel_flag_tbl", torch.from_numpy(rel_tbl), persistent=False)

        self._id_foul_potion = _opt_id(vocab, "potion", "FOUL_POTION")
        self._id_shiv = _opt_id(vocab, "card", "SHIV")

        self._id_frost = _opt_id(vocab, "orb", "FROST_ORB")
        self._id_lightning = _opt_id(vocab, "orb", "LIGHTNING_ORB")
        self._id_dark = _opt_id(vocab, "orb", "DARK_ORB")
        self._id_plasma = _opt_id(vocab, "orb", "PLASMA_ORB")
        self._id_glass = _opt_id(vocab, "orb", "GLASS_ORB")
        if self._id_frost < 0:
            self._id_frost = _opt_id(vocab, "orb", "FROST")
            self._id_lightning = _opt_id(vocab, "orb", "LIGHTNING")
            self._id_dark = _opt_id(vocab, "orb", "DARK")
            self._id_plasma = _opt_id(vocab, "orb", "PLASMA")
            self._id_glass = _opt_id(vocab, "orb", "GLASS")

        # Raw slots
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_gold = layout.slot(Ent.SEAT, SeatCol.GOLD)
        self._s_orb_cap = layout.slot(Ent.SEAT, SeatCol.ORB_CAPACITY)
        self._s_draw = layout.slot(Ent.SEAT, SeatCol.DRAW_COUNT)
        self._s_exhaust = layout.slot(Ent.SEAT, SeatCol.EXHAUST_COUNT)
        self._s_acts = layout.slot(Ent.SEAT, "acts")

        self._cr_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cr_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cr_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cr_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)
        self._cr_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cr_hit = layout.slot(Ent.CREATURE, CreatureCol.HITTABLE)
        self._cr_poison = layout.slot(Ent.CREATURE, CreatureCol.POISON_NEXT_TURN)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._has_forecast = Ent.FORECAST in layout.specs
        if self._has_forecast:
            self._fc_hits = layout.slot(Ent.FORECAST, ForecastCol.HITS)
            self._fc_dmg0 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT0)
            self._fc_prob = layout.slot(Ent.FORECAST, ForecastCol.PROB)
            self._fc_ahead = layout.slot(Ent.FORECAST, ForecastCol.AHEAD)
        else:
            self._fc_hits = self._fc_dmg0 = self._fc_prob = self._fc_ahead = 0

        self._mn_type = layout.slot(Ent.MAP_NODE, MapNodeCol.POINT_TYPE)
        self._mn_state = layout.slot(Ent.MAP_NODE, MapNodeCol.STATE)
        self._mn_flags = layout.slot(Ent.MAP_NODE, MapNodeCol.FLAGS)

        self._opt_kind = layout.slot(Ent.OPTION, OptionCol.KIND)
        self._opt_flags = layout.slot(Ent.OPTION, OptionCol.FLAGS)
        self._opt_price = layout.slot(Ent.OPTION, OptionCol.PRICE)
        self._opt_key = layout.slot(Ent.OPTION, "key")

        self._orb_seat = layout.slot(Ent.ORB, OrbCol.SEAT)
        self._orb_pos = layout.slot(Ent.ORB, OrbCol.POS)
        self._orb_id = layout.slot(Ent.ORB, OrbCol.ORB_ID)
        self._orb_pas = layout.slot(Ent.ORB, OrbCol.PASSIVE)
        self._orb_evo = layout.slot(Ent.ORB, OrbCol.EVOKE)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_cnt = layout.slot(Ent.RELIC, RelicCol.COUNTER)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        self._pt_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._pt_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._pt_id = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._pt_flags = layout.slot(Ent.POTION, PotionCol.FLAGS)

        # Learnable parameters (direct zero-init projections, NO scalar gate!)
        self.pw_amt_emb = nn.Embedding(N_PW_AMT_BUCKETS, D_PW_AMT_EMB)
        self.power_in = nn.Linear(POWER_IN_DIM, d_model, bias=False)
        self.forecast_fix_in = nn.Linear(FORECAST_IN_DIM, d_model, bias=False)
        self.map_dp_in = nn.Linear(MAP_DP_DIM, d_model, bias=False)
        self.option_in = nn.Linear(OPTION_IN_DIM, d_model, bias=False)
        self.global_in = nn.Linear(GLOBAL_IN_DIM, d_model, bias=False)
        self.global_post = nn.Linear(GLOBAL_IN_DIM, d_model, bias=False)
        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float) -> None:
        init = tactical_mech_init(self.d_model, init_std)
        with torch.no_grad():
            self.pw_amt_emb.weight.copy_(init["pw_amt_emb.weight"])
            self.power_in.weight.copy_(init["power_in.weight"])
            self.forecast_fix_in.weight.copy_(init["forecast_fix_in.weight"])
            self.map_dp_in.weight.copy_(init["map_dp_in.weight"])
            self.option_in.weight.copy_(init["option_in.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])

    def map_dp_init(
        self,
        types: Tensor,
        raw: Tensor,
        edges: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        shared: MechShared,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Initialize the 12-channel Map DAG DP state (returns dp, c_all, eu12, ev, bias, mult, lo, hi,
        plus post-DP masks is_mn, t_is_mn_full, t_reach, has_curr_any, direct_from_curr)."""
        with torch.no_grad():
            dev = shared.dev
            BT = shared.BT
            M = shared.M
            sink_b = shared.sink_b
            sink_bt = shared.sink_bt
            sink_b_rows = shared.sink_b_rows
            sink_bt_rows = shared.sink_bt_rows
            tok_ok = shared.tok_ok
            b_tok = shared.b_tok

            dp_dtype = torch.float16 if dev.type == "cuda" else torch.float32
            is_mn = (types == int(Ent.MAP_NODE)) & tok_ok
            mn_pt = torch.where(is_mn, raw[:, self._mn_type].long(), 0).clamp(0, self._n_mp_rows - 1)
            mn_st = raw[:, self._mn_state]
            mn_fl = raw[:, self._mn_flags]
            mn_types = self._mp_type_tbl[mn_pt]  # (M, 5): [elite, rest, shop, unk, fight]
            mn_is_qu = ((mn_fl & int(MapNodeFlag.QUEST)) != 0).to(dp_dtype).unsqueeze(1)
            mn_is_rc = (mn_st == int(MapNodeState.REACHABLE)).to(dp_dtype).unsqueeze(1)
            mn_is_cu_b = mn_st == int(MapNodeState.CURRENT)
            mn_is_cu = mn_is_cu_b.to(dp_dtype).unsqueeze(1)

            mn_pack = torch.cat(
                [
                    torch.ones((M, 1), device=dev, dtype=dp_dtype),
                    mn_types[:, 0:4].to(dp_dtype),
                    mn_is_qu,
                    mn_types[:, 4:5].to(dp_dtype),
                    mn_is_rc,
                    mn_is_cu,
                ],
                dim=1,
            )
            mn_idx = torch.where(is_mn, dest, sink_bt_rows)
            t_pack = torch.zeros((BT + 1 + sink_bt, 9), device=dev, dtype=dp_dtype)
            t_pack.scatter_(0, mn_idx.unsqueeze(1).expand(-1, 9), mn_pack)
            t_pack = t_pack[: BT + 1]

            t_is_mn_full = t_pack[:, 0] > 0.5
            t_is_mn_f = t_pack[:BT, 0]
            t_is_mn = t_is_mn_full[:BT]
            t_max_base = t_pack[:BT, 1:7]  # [elite, rest, shop, unk, quest, fight]
            t_elite = t_pack[:BT, 1]
            t_rest = t_pack[:BT, 2]
            t_shop = t_pack[:BT, 3]
            t_quest = t_pack[:BT, 5]
            t_reach = t_pack[:, 7] > 0.5
            t_curr = t_pack[:, 8] > 0.5

            Ne = edges.shape[0]
            sink_e = 2048 if dev.type == "cuda" else 1
            erow = torch.arange(Ne, device=dev)
            sink_e_rows = (BT + 1) + (erow & (sink_e - 1))
            e0 = edges[:, 0]
            e1 = edges[:, 1]
            out_e = (edges[:, 2] == 0) & (e0 < BT) & (e1 < BT)
            e0_c = e0.clamp(0, BT - 1)
            e1_c = e1.clamp(0, BT - 1)
            eu = torch.where(out_e, e0_c, sink_e_rows)
            ev = torch.where(out_e, e1_c, BT)

            has_curr_any = torch.zeros(B + sink_b, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_mn & mn_is_cu_b, b_tok, sink_b_rows), True
            )[:B]
            has_out_edge = torch.zeros(BT + 1 + sink_e, device=dev, dtype=torch.bool).scatter_(0, eu, True)[:BT]
            is_dir_curr = out_e & t_curr[torch.where(out_e, e0_c, BT)]
            direct_from_curr = torch.zeros(BT + 1 + sink_e, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_dir_curr, e1_c, sink_e_rows), True
            )[: BT + 1]

            BIG = 32.0
            t_dist_tgt = torch.stack([t_elite, t_rest, t_shop, t_quest], dim=1) > 0.5
            t_elite_b = t_elite > 0.5

            dp = torch.zeros((BT + 1 + sink_e, 12), device=dev, dtype=dp_dtype)
            dp[:BT, 0:6] = t_max_base
            dp[:BT, 6] = t_rest
            dp[:BT, 7] = torch.where(t_is_mn, BIG - t_elite, 0.0).to(dp_dtype)
            dp[:BT, 8:12] = torch.where(t_dist_tgt, BIG, 0.0).to(dp_dtype)

            mult = torch.empty((BT, 12), device=dev, dtype=dp_dtype)
            bias = torch.empty((BT, 12), device=dev, dtype=dp_dtype)
            lo = torch.zeros((BT, 12), device=dev, dtype=dp_dtype)
            hi = torch.full((BT, 12), BIG, device=dev, dtype=dp_dtype)

            mult[:, 0:6] = t_is_mn_f.unsqueeze(1)
            bias[:, 0:6] = t_max_base
            mult[:, 6] = (~t_elite_b).to(dp_dtype)
            bias[:, 6] = t_rest
            hi[:, 6] = 1.0
            mult[:, 7] = (t_is_mn & has_out_edge).to(dp_dtype)
            bias[:, 7] = torch.where(t_is_mn, torch.where(has_out_edge, -t_elite, BIG - t_elite), 0.0).to(dp_dtype)
            lo[:, 7] = -BIG
            mult[:, 8:12] = 1.0
            bias[:, 8:12] = -1.0
            lo[:, 8:12] = torch.where(t_dist_tgt, BIG, 0.0).to(dp_dtype)

            eu12 = eu.unsqueeze(1).expand(-1, 12)
            return (
                dp, eu12, ev, bias, mult, lo, hi,
                is_mn, t_is_mn_full, t_reach, has_curr_any, direct_from_curr,
            )

    def extract_raw_mech(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        edges: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        shared: MechShared | None = None,
        pre_map_dp: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
        skip_map_dp: bool = False,
        skip_options: bool = False,
    ) -> tuple[list[Tensor], Tensor]:
        """Pure no-grad feature extraction returning ``(ent_parts [sum=101/93], g_feat (B, 48))`` in ``out_dtype``."""
        with torch.no_grad():
            if shared is None:
                shared = build_mech_shared(
                    self._mech_slots,
                    self._seat_cols,
                    None,
                    self._orb_type_tbl,
                    types,
                    raw,
                    rel,
                    dest,
                    B,
                    T,
                    need_relic=False,
                    need_class=False,
                    need_tactical=True,
                )
            dev = shared.dev
            BT = shared.BT
            M = shared.M
            sink_b = shared.sink_b
            sink_bt = shared.sink_bt
            sink_b_rows = shared.sink_b_rows
            sink_bt_rows = shared.sink_bt_rows
            tok_ok = shared.tok_ok
            b_tok = shared.b_tok
            rel0_b = shared.rel0_b

            # ---- 0. Screen kind & primary acting seat per sample (B,) ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            kind_b = torch.zeros(B + sink_b, device=dev, dtype=torch.int32).index_add(
                0, torch.where(is_glob, b_tok, sink_b_rows), raw[:, self._g_kind].to(torch.int32)
            )[:B]
            is_shop_b = (kind_b == int(Kind.SHOP)).float()
            is_rest_b = (kind_b == int(Kind.REST)).float()
            is_card_rew_b = (kind_b == int(Kind.CARD_REWARD)).float()

            sb = shared.seat_b
            seat_hp = sb[:, S_HP].clamp_min(0.0)
            seat_block = sb[:, S_BLOCK].clamp_min(0.0)
            seat_gold = sb[:, S_GOLD].clamp_min(0.0)
            orb_cap = sb[:, S_ORB_CAP].clamp_min(0.0)
            draw_cnt = sb[:, S_DRAW]
            exhaust_cnt = sb[:, S_EXHAUST].clamp_min(0.0)

            # ---- 1. Creatures & PowerMech (Ent.POWER + global power flags) ----
            assert shared.cr_hit is not None and shared.cr_hp is not None and shared.cr_block is not None
            assert shared.is_enemy_alive is not None and shared.is_pow is not None
            assert shared.pw_on_p is not None and shared.pw_on_e is not None and shared.orb_b is not None
            assert shared.c_in_hand is not None and shared.p_usable is not None

            is_enemy_alive = shared.is_enemy_alive
            cr_hit = shared.cr_hit
            cr_hp = shared.cr_hp
            cr_blk = shared.cr_block

            # Weakest hittable enemy HP + Block (for DarkOrb evoke lethal check)
            is_hit_enemy = is_enemy_alive & cr_hit & (cr_hp > 0.0)
            min_ehp = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(is_hit_enemy, b_tok, sink_b_rows), cr_hp, reduce="amin", include_self=True
            )[:B]
            is_weakest = is_hit_enemy & (cr_hp <= min_ehp[b_tok] + 0.5)
            has_enemy_b = min_ehp < 1e8
            if self._dark_orb_fix:
                # DarkOrb.Evoke() uses HittableEnemies.MinBy(c => c.CurrentHp): first enemy in stable Table.CREATURES
                # order (smallest dest token index), NOT minimum HP+Block across tied enemies.
                # Use int32 scatter_reduce (not int64) for Apple M1 MPS compatibility (Metal lacks 64-bit ulong atomic min/max on Apple7).
                first_weak_dest = torch.full((B + sink_b,), BT + 1, device=dev, dtype=torch.int32).scatter_reduce(
                    0, torch.where(is_weakest, b_tok, sink_b_rows), dest.to(torch.int32), reduce="amin", include_self=True
                )[:B].long()
                is_dark_tgt = is_weakest & (dest == first_weak_dest[b_tok])
                dark_tgt_hp = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_dark_tgt, b_tok, sink_b_rows), cr_hp
                )[:B]
                dark_tgt_blk = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                    0, torch.where(is_dark_tgt, b_tok, sink_b_rows), cr_blk
                )[:B]
                weakest_ehp_blk = dark_tgt_hp + dark_tgt_blk
            else:
                weakest_ehp_blk = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                    0, torch.where(is_weakest, b_tok, sink_b_rows), cr_hp + cr_blk, reduce="amin", include_self=True
                )[:B]

            tot_enemy_poison = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_enemy_alive, b_tok, sink_b_rows),
                raw[:, self._cr_poison].float().clamp_min(0.0),
            )[:B]

            # PowerMech per-row features (cast tiny table to out_dtype BEFORE gather!)
            is_pow = shared.is_pow
            pw_pid = torch.where(is_pow, raw[:, self._pw_pid].long(), 0).clamp(0, self.n_power_rows - 1)
            pw_amt = torch.where(is_pow, raw[:, self._pw_amt].to(torch.int32), 0)
            pw_on_p = shared.pw_on_p
            pw_on_e = shared.pw_on_e
            if self._dark_orb_fix:
                on_dark_tgt = is_pow & (shared.rel0_tok == first_weak_dest[rel0_b])
                on_dark_tgt_pos = on_dark_tgt & (pw_amt > 0)
                dark_tgt_flags = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                    0,
                    torch.where(on_dark_tgt_pos, rel0_b, sink_b_rows),
                    torch.stack(
                        [
                            (pw_pid == self._id_intangible) & (self._id_intangible > 0),
                            (pw_pid == self._id_buffer) & (self._id_buffer > 0),
                            (pw_pid == self._id_slippery) & (self._id_slippery > 0),
                        ],
                        dim=1,
                    ).float(),
                )[:B]
                dark_tgt_intang = dark_tgt_flags[:, 0] > 0.5
                dark_tgt_buffer = dark_tgt_flags[:, 1] > 0.5
                dark_tgt_slippery = dark_tgt_flags[:, 2] > 0.5
                is_amt_cap_pw = (
                    (on_dark_tgt_pos & (pw_pid == self._id_hard_to_kill) & (self._id_hard_to_kill > 0))
                    | (on_dark_tgt & (pw_amt >= 0) & (pw_pid == self._id_hardened_shell) & (self._id_hardened_shell > 0))
                )
                dark_tgt_hp_cap = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                    0,
                    torch.where(is_amt_cap_pw, rel0_b, sink_b_rows),
                    pw_amt.float().clamp_min(0.0),
                    reduce="amin",
                    include_self=True,
                )[:B]

            pw_bkt = torch.where(pw_amt < -4, 0, torch.where(pw_amt > 16, 22, (pw_amt + 5).clamp(1, 21)))
            pw_bkt = torch.where(is_pow, pw_bkt, 5).long()
            is_pow_dt = is_pow.to(out_dtype).unsqueeze(-1)
            amt_eq1 = pw_amt == 1
            pw_m_dt = self.power_mech.to(out_dtype)[pw_pid] * is_pow_dt  # (M, 20) in out_dtype
            pw_flags_dt = (
                torch.stack([pw_amt == 0, amt_eq1, pw_amt == 2, pw_amt < 0, pw_on_p, pw_on_e], dim=1).to(out_dtype)
                * is_pow_dt
            )

            # Pool 23 power-derived global flags via precomputed lookup table + spread-sink index_add
            pw_masks5 = torch.stack(
                [pw_on_p, pw_on_p & amt_eq1, pw_on_e, pw_on_e & amt_eq1, pw_on_e & (pw_amt <= 0)],
                dim=1,
            ).float()
            pw_g_vals = self._pw_g_table[pw_pid] * pw_masks5[:, self._pw_g_mask_idx]
            pw_g = (
                torch.zeros((B + sink_b, 23), device=dev, dtype=torch.float32)
                .index_add(0, torch.where(is_pow, rel0_b, sink_b_rows), pw_g_vals)[:B]
                .clamp(0.0, 1.0)
            )

            # ---- 2. ForecastMultiHitFix (Ent.FORECAST + t+1/t+2 threat) ----
            if self._has_forecast:
                is_fc = (types == int(Ent.FORECAST)) & shared.rel0_tok_ok
                fc_dmg_i16 = raw[:, self._fc_dmg0]
                fc_hits_i16 = raw[:, self._fc_hits]
                fc_dmg = fc_dmg_i16.float().clamp_min(0.0)
                fc_hits = fc_hits_i16.float().clamp_min(1.0)
                fc_prob = raw[:, self._fc_prob].float().clamp(0.0, 10000.0) * 1e-4
                fc_ah = raw[:, self._fc_ahead]
                fc_is_atk = is_fc & (fc_dmg_i16 >= 0)
                fc_tot = torch.where(fc_is_atk, fc_dmg * fc_hits, 0.0)
                fc_exp = fc_tot * fc_prob
                fc_t1 = fc_is_atk & (fc_ah == 1)
                fc_t2 = fc_is_atk & (fc_ah == 2)
                fc_multi = fc_is_atk & (fc_hits_i16 > 1)
                fc_feats = (
                    torch.stack(
                        [
                            _symlog(fc_exp),
                            _symlog(fc_tot),
                            fc_prob,
                            fc_multi.float(),
                            (fc_ah == 1).float(),
                            (fc_ah == 2).float(),
                            (fc_exp >= 15.0).float(),
                            (fc_tot >= 25.0).float(),
                        ],
                        dim=1,
                    )
                    * is_fc.float().unsqueeze(-1)
                )
                fc_b_buf = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                    0,
                    torch.where(is_fc, rel0_b, sink_b_rows),
                    torch.stack(
                        [torch.where(fc_t1, fc_exp, 0.0), torch.where(fc_t2, fc_exp, 0.0), (fc_t1 & fc_multi).float()],
                        dim=1,
                    ),
                )[:B]
                max_t1 = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                    0, torch.where(fc_t1, rel0_b, sink_b_rows), fc_tot, reduce="amax", include_self=True
                )[:B]
                exp_t1 = fc_b_buf[:, 0]
                exp_t2 = fc_b_buf[:, 1]
                fc_g = torch.stack(
                    [
                        _symlog(exp_t1),
                        _symlog(max_t1),
                        _symlog(exp_t2),
                        ((seat_hp > 0.0) & (exp_t1 >= seat_hp)).float(),
                        ((seat_hp > 0.0) & (exp_t1 >= 0.5 * seat_hp)).float(),
                        fc_b_buf[:, 2].clamp(0.0, 4.0) * 0.25,
                    ],
                    dim=1,
                )
            else:
                fc_feats = None
                fc_g = torch.zeros((B, 6), device=dev, dtype=torch.float32)

            # ---- 3. Exact 16-Step GPU Map DAG Path DP (fused in-place fp16 on CUDA, spread edge sink) ----
            if skip_map_dp:
                map_dp_feats = torch.zeros((M, MAP_DP_DIM), device=dev, dtype=out_dtype)
                map_g = torch.zeros((B, 4), device=dev, dtype=torch.float32)
            else:
                BIG = 32.0
                if pre_map_dp is not None:
                    is_mn, t_is_mn_full, t_reach, has_curr_any, direct_from_curr, dp = pre_map_dp
                else:
                    (
                        dp, eu12, ev, bias, mult, lo, hi,
                        is_mn, t_is_mn_full, t_reach, has_curr_any, direct_from_curr,
                    ) = self.map_dp_init(types, raw, edges, dest, B, T, shared)
                    for _ in range(MAP_DP_STEPS):
                        dp = _tactical_map_dp_step(dp, eu12, ev, bias, mult, lo, hi)

                ti = shared.tok_idx_read
                dp_ti = dp.index_select(0, ti).float()
                dp_max_el_ti = dp_ti[:, 0]
                dp_max_re_ti = dp_ti[:, 1]
                dp_max_sh_ti = dp_ti[:, 2]
                dp_max_un_ti = dp_ti[:, 3]
                dp_max_qu_ti = dp_ti[:, 4]
                dp_max_fi_ti = dp_ti[:, 5]
                dp_re_b4_ti = dp_ti[:, 6]
                dp_min_el_ti = torch.where(t_is_mn_full[ti], BIG - dp_ti[:, 7], 0.0)
                d_el_r = BIG - dp_ti[:, 8]
                d_re_r = BIG - dp_ti[:, 9]
                d_sh_r = BIG - dp_ti[:, 10]
                d_qu_r = BIG - dp_ti[:, 11]
                mn_reach_row = is_mn & t_reach[ti]
                needs_flight_row = mn_reach_row & has_curr_any[b_tok] & (~direct_from_curr[ti])
                d_el_ok = d_el_r < BIG - 0.5
                d_re_ok = d_re_r < BIG - 0.5
                d_sh_ok = d_sh_r < BIG - 0.5
                d_qu_ok = d_qu_r < BIG - 0.5
                map_dp_feats = (
                    torch.stack(
                        [
                            (dp_max_el_ti * 0.25).clamp(0.0, 2.0),
                            (dp_min_el_ti * 0.25).clamp(0.0, 2.0),
                            (dp_max_re_ti * 0.25).clamp(0.0, 2.0),
                            (dp_max_sh_ti * 0.25).clamp(0.0, 2.0),
                            (dp_max_un_ti * 0.15).clamp(0.0, 2.0),
                            (dp_max_qu_ti * 0.5).clamp(0.0, 2.0),
                            (dp_max_fi_ti * 0.1).clamp(0.0, 2.0),
                            torch.where(d_el_ok, d_el_r * 0.1, 0.0),
                            d_el_ok.float(),
                            torch.where(d_re_ok, d_re_r * 0.1, 0.0),
                            d_re_ok.float(),
                            torch.where(d_sh_ok, d_sh_r * 0.1, 0.0),
                            torch.where(d_qu_ok, d_qu_r * 0.1, 0.0),
                            d_qu_ok.float(),
                            dp_re_b4_ti,
                            needs_flight_row.float(),
                        ],
                        dim=1,
                    )
                    * is_mn.float().unsqueeze(-1)
                ).to(out_dtype)

                # Pool all 4 map summary globals in ONE spread-sink scatter_reduce!
                map_g_vals = torch.stack(
                    [
                        (dp_max_el_ti * 0.25).clamp(0.0, 2.0),
                        (dp_max_re_ti * 0.25).clamp(0.0, 2.0),
                        d_qu_ok.float(),
                        needs_flight_row.float(),
                    ],
                    dim=1,
                )
                map_g_idx = torch.where(mn_reach_row, b_tok, sink_b_rows).unsqueeze(1).expand(-1, 4)
                map_g = torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32).scatter_reduce(
                    0, map_g_idx, map_g_vals, reduce="amax", include_self=True
                )[:B]

            # ---- 4. Relics, Potions, Orbs, Cards -> Shop/Event + 5-Class Globals ----
            is_rel_own = shared.is_rel_own
            r_rid_idx = torch.where(is_rel_own, raw[:, self._r_rid].long(), 0).clamp(0, self.n_relic_rows - 1)
            rel_f = self._rel_flag_tbl[r_rid_idx].clone()
            rel_f[:, 1].mul_((raw[:, self._r_cnt] == 1).float())
            rel_flags_b = (
                torch.zeros((B + sink_b, 4), device=dev, dtype=torch.float32)
                .index_add(0, torch.where(is_rel_own, b_tok, sink_b_rows), rel_f)[:B]
                .clamp(0.0, 1.0)
            )
            maw_bank_active_b = rel_flags_b[:, 0]
            paels_wing_armed_b = rel_flags_b[:, 1]
            has_gold_cables_b = rel_flags_b[:, 2]
            has_rest_bonus_b = rel_flags_b[:, 3]

            is_foul_usable = (
                shared.p_usable & (raw[:, self._pt_id] == self._id_foul_potion) & (self._id_foul_potion > 0)
            )
            foul_usable_b = torch.zeros(B + sink_b, device=dev, dtype=torch.bool).scatter_(
                0, torch.where(is_foul_usable, b_tok, sink_b_rows), True
            )[:B].float()

            # Ent.OPTION: EventOptionMech (20) + Shop Budget (8) (cast tiny table to out_dtype BEFORE gather!)
            if skip_options:
                ev_feats_dt = torch.zeros((M, N_EVENT_MECH), device=dev, dtype=out_dtype)
                shop_feats_dt = torch.zeros((M, 8), device=dev, dtype=out_dtype)
            else:
                is_opt = (types == int(Ent.OPTION)) & tok_ok
                opt_kind = raw[:, self._opt_kind]
                opt_fl = raw[:, self._opt_flags]
                opt_price = raw[:, self._opt_price].float()
                is_ev_opt = is_opt & (opt_kind == int(OptionKind.EVENT_OPTION))
                ev_id = torch.where(is_ev_opt, raw[:, self._opt_key].long() - self._event_opt_off, 0).clamp(
                    0, self.n_event_opt_rows - 1
                )
                ev_feats_dt = self.event_opt_mech.to(out_dtype)[ev_id] * is_ev_opt.to(out_dtype).unsqueeze(-1)  # (M, 20)

                is_sh_opt = is_opt & (opt_kind == int(OptionKind.SHOP_ENTRY)) & (opt_price >= 0.0)
                opt_gold = seat_gold[b_tok]
                rem_gold = (opt_gold - opt_price).clamp_min(0.0)
                can_aff = is_sh_opt & (opt_gold >= opt_price) & ((opt_fl & int(OptionFlag.STOCKED)) != 0)
                is_sh_opt_f = is_sh_opt.float()
                shop_feats_dt = (
                    torch.stack(
                        [
                            is_sh_opt_f,
                            can_aff.float(),
                            torch.where(can_aff, _symlog(rem_gold), 0.0),
                            torch.where(is_sh_opt, (opt_price / opt_gold.clamp_min(1.0)).clamp(0.0, 2.0), 0.0),
                            (can_aff & (rem_gold >= 75.0)).float(),
                            (is_sh_opt & ((opt_fl & int(OptionFlag.ON_SALE)) != 0)).float(),
                            is_sh_opt_f * maw_bank_active_b[b_tok],
                            is_sh_opt_f * foul_usable_b[b_tok],
                        ],
                        dim=1,
                    )
                    .to(out_dtype)
                    * is_opt.to(out_dtype).unsqueeze(-1)
                )

            # Expanded Defect Orbs from shared orb_b!
            orb_b = shared.orb_b
            n_orbs_b = orb_b[:, 1:6].sum(dim=1)
            orbs_full_b = (orb_cap > 0.5) & (n_orbs_b >= orb_cap)
            glass_pas_tot = orb_b[:, 9]
            front_is_glass = orb_b[:, 14].clamp(0.0, 1.0)
            front_dark_evo = orb_b[:, 16]
            if self._dark_orb_fix:
                dark_dmg = torch.where(dark_tgt_intang, front_dark_evo.clamp_max(1.0), front_dark_evo)
                dark_unblocked = (dark_dmg - dark_tgt_blk).clamp_min(0.0)
                dark_hp_lost = torch.minimum(dark_unblocked, dark_tgt_hp_cap)
                dark_hp_lost = torch.where(dark_tgt_slippery, dark_hp_lost.clamp_max(1.0), dark_hp_lost)
                dark_hp_lost = torch.where(dark_tgt_buffer, dark_hp_lost.new_zeros(()), dark_hp_lost)
                dark_kills_weakest = (has_enemy_b & (front_dark_evo > 0.0) & (dark_hp_lost >= dark_tgt_hp)).float()
            else:
                dark_kills_weakest = (has_enemy_b & (front_dark_evo > 0.0) & (front_dark_evo >= weakest_ehp_blk)).float()
            last_orb_evo = orb_b[:, 18]
            unique_orb_types = (orb_b[:, 1:6] > 0.5).float().sum(dim=1)
            overflow_evo_blk = torch.where(orbs_full_b, orb_b[:, 17], 0.0)
            overflow_evo_eng = (orbs_full_b & (orb_b[:, 13] > 0.5)).float()

            # Hand Sly & Shiv count (Silent)
            is_hand = shared.c_in_hand
            hand_ext = torch.zeros((B + sink_b, 2), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_hand, b_tok, sink_b_rows),
                torch.stack(
                    [
                        (raw[:, self._c_kw] & SLY_KEYWORD_BIT) != 0,
                        (raw[:, self._c_id] == self._id_shiv) & (self._id_shiv > 0),
                    ],
                    dim=1,
                ).float(),
            )[:B]
            sly_in_hand = (hand_ext[:, 0] > 0.5).float()
            n_shivs_hand = hand_ext[:, 1]
            draw_is_zero = (draw_cnt == 0.0).float()

            # Assemble GLOBAL (B, 48)
            global_feat = torch.cat(
                [
                    pw_g,  # 23
                    _symlog(tot_enemy_poison).unsqueeze(1),  # 1
                    fc_g,  # 6
                    map_g,  # 4
                    torch.stack(
                        [
                            _symlog(glass_pas_tot),
                            front_is_glass,
                            dark_kills_weakest,
                            _symlog(last_orb_evo),
                            unique_orb_types * 0.2,
                            _symlog(overflow_evo_blk),
                            overflow_evo_eng,
                            has_gold_cables_b,
                            sly_in_hand,
                            draw_is_zero,
                            n_shivs_hand.clamp(0.0, 10.0) * 0.1,
                            _symlog(seat_block),
                            _symlog(exhaust_cnt),
                            (
                                is_shop_b * maw_bank_active_b
                                + is_shop_b * foul_usable_b
                                + is_card_rew_b * paels_wing_armed_b
                                + is_rest_b * has_rest_bonus_b
                            ).clamp(0.0, 2.0),
                        ],
                        dim=1,
                    ),  # 14 -> total 48
                ],
                dim=1,
            ).to(out_dtype)

            # Flat list of masked out_dtype feature parts (eliminates nested intermediate torch.cat!)
            oh_pw = torch.zeros((M, N_PW_AMT_BUCKETS), device=dev, dtype=out_dtype)
            oh_pw.scatter_(1, pw_bkt.unsqueeze(1), is_pow_dt)
            ent_parts: list[Tensor] = [
                pw_m_dt,
                pw_flags_dt,
                oh_pw,
                map_dp_feats.to(out_dtype),
                ev_feats_dt,
                shop_feats_dt,
            ]
            if fc_feats is not None:
                ent_parts.append(fc_feats.to(out_dtype))
        return ent_parts, global_feat

    def mech_weights(self, out_dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
        """Return folded differentiable effective weights ``(ent_weight, g_pre_w, g_post_w)``."""
        w_pw = self.power_in.weight.to(out_dtype)
        w_pw_emb = F.linear(w_pw[:, N_POWER_MECH + 6 :], self.pw_amt_emb.weight.to(out_dtype))  # (d, 23)
        w_parts = [
            w_pw[:, : N_POWER_MECH + 6],
            w_pw_emb,
            self.map_dp_in.weight.to(out_dtype),
            self.option_in.weight.to(out_dtype),
        ]
        if self._has_forecast:
            w_parts.append(self.forecast_fix_in.weight.to(out_dtype))
        ent_w = torch.cat(w_parts, dim=1)
        return ent_w, self.global_in.weight.to(out_dtype), self.global_post.weight.to(out_dtype)

    def extract_mech(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        edges: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        shared: MechShared | None = None,
        skip_map_dp: bool = False,
        skip_options: bool = False,
    ) -> tuple[list[Tensor], Tensor, Tensor, Tensor, Tensor]:
        """Return flat list of folded no-grad feature parts and differentiable effective weights for fused GEMM:
        ``(ent_parts [sum=101/93], ent_weight (d, 101/93), g_feat (B, 48), g_pre_w (d, 48), g_post_w (d, 48))``."""
        ent_parts, global_feat = self.extract_raw_mech(
            types, raw, rel, edges, dest, B, T, out_dtype,
            shared=shared, skip_map_dp=skip_map_dp, skip_options=skip_options,
        )
        ent_w, g_pre_w, g_post_w = self.mech_weights(out_dtype)
        return ent_parts, ent_w, global_feat, g_pre_w, g_post_w

    def forward(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        edges: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        shared: MechShared | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        ent_parts, ent_w, g_feat, g_pre_w, g_post_w = self.extract_mech(
            types, raw, rel, edges, dest, B, T, out_dtype, shared=shared
        )
        return F.linear(torch.cat(ent_parts, dim=1), ent_w), F.linear(g_feat, g_pre_w), F.linear(g_feat, g_post_w)
