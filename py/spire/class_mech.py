"""Zero-gated Class, Card, Dynamic-Var & Potion Mechanism Encoder (``model.class_mech = True``).

Fixes empirical representation & multi-hop blind spots across all STS2 classes without changing
the wire schema, tokenizer layout, or requiring a C# host rebuild:
  1. ``Ent.VAR`` exact discrete small-integer buckets (0..16, >16, <0) + dynamic-var family tags
     so ``CalculatedShivs`` (KNIFE_TRAP), ``CalculatedHits`` (FINISHER/FLECHETTES/BARRAGE/MELODIC_SHOT),
     ``CalculatedChannels`` (VOLTAIC), ``CalculatedFocus``, ``OstyDamage``, ``DoomPower``, ``Forge``,
     and ``Summon`` are no longer blurred by symlog compression.
  2. ``Ent.CREATURE`` exact Necrobinder ``Doom`` lethal/gap/ratio features (mirroring Silent's
     ``poison_lethal``) and Osty pet HP/alive indicators.
  3. ``Ent.CARD`` & ``Ent.POTION`` auto-parsed semantic mechanism priors from ``catalog.json``
     (covering dynamic scaling cards and empty-var utility potions like FAIRY_IN_A_BOTTLE,
     ENTROPIC_BREW, DUPLICATOR, LIQUID_MEMORIES, GAMBLERS_BREW).
  4. ``Ent.GLOBAL`` 52-dim zero-hop cross-entity state for:
       - DEFECT Orbs: Frost passive total + exact ``incoming_after_block_and_frost`` & lethal save,
         Lightning passive total, Dark max evoke, front orb type/evoke, orb slot fullness;
       - NECROBINDER: Osty alive/HP + ``incoming_after_osty`` & lethal save, count/max-ratio of
         Doom-lethal enemies;
       - FOOL: exact discrete Arrows available/away/destroyed, 3-bit Wah/Cho/Ki melody state & count,
         playable Shoot-cards-exceed-arrows warning;
       - REGENT: exact Stars / Stars gained this turn, Sovereign Blade in hand & live total damage;
       - SILENT: KNIFE_TRAP in hand, live ``CalculatedShivs``, estimated Knife Trap lethal ratio;
       - POTIONS: held/slots ratio, slots full, potion offer on screen, usable potion count.

All 4 residual pathways start behind zero-initialized scalar gates for bit-identical checkpoint
migration, <0.8% extra parameters on 4M (<0.2% on 19M), and 0 graph breaks under ``torch.compile``.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .relic_mech import (
    S_ARR_AVAIL,
    S_BLOCK,
    S_HP,
    S_MELODY,
    S_ORB_CAP,
    S_POT_SLOTS,
    S_STARS,
    S_STARS_G,
    MechShared,
    MechSlots,
    build_mech_shared,
    build_orb_type_table,
)

from .schema import (
    ArrowCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    HandFlag,
    ItemZone,
    OptionCol,
    OrbCol,
    PotionCol,
    PotionFlag,
    PowerCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    Table,
    TurnCol,
    VarCol,
    VarFlag,
    Zone,
)
from .tokenize import Ent, TokenLayout
from .vocab import Catalog, Vocab

CLASS_MECH_INIT_SEED = 0x434C4D43  # "CLMC"

D_VAR_VAL_EMB = 16
N_VAR_VAL_BUCKETS = 19  # 0..16, 17=(>16), 18=(<0)
N_VAR_FLAGS = 12
VAR_IN_DIM = D_VAR_VAL_EMB + N_VAR_FLAGS  # 28

CREATURE_IN_DIM = 12

N_CARD_MECH = 24
N_CARD_LIVE = 8
CARD_IN_DIM = N_CARD_MECH + N_CARD_LIVE  # 32

N_POTION_MECH = 12
N_POTION_LIVE = 4
POTION_IN_DIM = N_POTION_MECH + N_POTION_LIVE  # 16

D_ARROW_EMB = 8
D_MELODY_EMB = 8
N_GLOBAL_MECH = 52
GLOBAL_IN_DIM = N_GLOBAL_MECH + D_ARROW_EMB + D_MELODY_EMB  # 68

# Card static mechanism column indices (24)
C_SHIV_GEN = 0
C_SHIV_PAYOFF = 1
C_POISON = 2
C_DISCARD_SYN = 3
C_ORB_CHANNEL = 4
C_ORB_EVOKE = 5
C_ORB_FOCUS = 6
C_ORB_SLOT = 7
C_FROST = 8
C_LIGHTNING = 9
C_DARK = 10
C_PLASMA = 11
C_OSTY_ATK = 12
C_OSTY_SUMMON = 13
C_DOOM = 14
C_FORGE = 15
C_SOVEREIGN_BLADE = 16
C_STAR_GEN = 17
C_STAR_SPEND = 18
C_FOOL_SHOOT = 19
C_FOOL_WAH = 20
C_FOOL_CHO = 21
C_FOOL_KI = 22
C_DYNAMIC_SCALE = 23

# Potion static mechanism column indices (12)
P_DAMAGE = 0
P_BLOCK = 1
P_HEAL_REVIVE = 2
P_ENERGY = 3
P_DRAW_CARD = 4
P_BUFF_STAT = 5
P_DEBUFF = 6
P_CREATE_CARD = 7
P_DUP_PLAY = 8
P_UPGRADE_FORGE = 9
P_ORB_SUMMON = 10
P_UTILITY_RARE = 11


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return vocab[cat].index.get(name, -1)


def parse_card_mech(name: str, rec: Mapping[str, Any]) -> np.ndarray:
    """Parse one catalog.json card record (level 0) into 24 deterministic mechanism flags."""
    vec = np.zeros(N_CARD_MECH, dtype=np.float32)
    txt = str(rec.get("text") or "")
    tl = txt.lower()
    tags = {str(t) for t in (rec.get("tags") or ())}
    vns = set((rec.get("vars") or {}).keys()) if isinstance(rec.get("vars"), Mapping) else set()
    nm = name.upper()

    if "Shivs" in vns or ("shiv" in tl and ("add" in tl or "create" in tl or "into your hand" in tl)):
        vec[C_SHIV_GEN] = 1.0
    if "CalculatedShivs" in vns or nm == "KNIFE_TRAP" or ("shiv" in tl and ("play" in tl or "deal" in tl or "more damage" in tl)):
        vec[C_SHIV_PAYOFF] = 1.0
    if "PoisonPower" in vns or "poison" in tl:
        vec[C_POISON] = 1.0
    if "discard" in tl and ("whenever" in tl or "if this card is discarded" in tl or "for each" in tl):
        vec[C_DISCARD_SYN] = 1.0
    if "channel" in tl or "CalculatedChannels" in vns:
        vec[C_ORB_CHANNEL] = 1.0
    if "evoke" in tl or str(rec.get("orb_evoke_type") or "None") != "None":
        vec[C_ORB_EVOKE] = 1.0
    if "FocusPower" in vns or "CalculatedFocus" in vns or "focus" in tl:
        vec[C_ORB_FOCUS] = 1.0
    if "orb slot" in tl:
        vec[C_ORB_SLOT] = 1.0
    if "frost" in tl:
        vec[C_FROST] = 1.0
    if "lightning" in tl:
        vec[C_LIGHTNING] = 1.0
    if "dark" in tl and ("orb" in tl or "channel" in tl):
        vec[C_DARK] = 1.0
    if "plasma" in tl:
        vec[C_PLASMA] = 1.0
    if "OstyAttack" in tags or "OstyDamage" in vns or ("osty" in tl and "damage" in tl):
        vec[C_OSTY_ATK] = 1.0
    if "Summon" in vns or "summon" in tl:
        vec[C_OSTY_SUMMON] = 1.0
    if "DoomPower" in vns or "CalculatedDoom" in vns or "doom" in tl:
        vec[C_DOOM] = 1.0
    if "Forge" in vns or "CalculatedForge" in vns or "forge" in tl:
        vec[C_FORGE] = 1.0
    if nm == "SOVEREIGN_BLADE" or "sovereign blade" in tl:
        vec[C_SOVEREIGN_BLADE] = 1.0
    if "Stars" in vns or "StarsPerTurn" in vns or "StarNextTurnPower" in vns:
        vec[C_STAR_GEN] = 1.0
    sc = rec.get("star_cost")
    if (isinstance(sc, (int, float)) and sc > 0) or bool(rec.get("star_x", False)):
        vec[C_STAR_SPEND] = 1.0
    if "Shoot" in tags or "[gold]shoot[/gold]" in tl:
        vec[C_FOOL_SHOOT] = 1.0
    if "Wah" in tags or "“wah”" in tl or "\"wah\"" in tl:
        vec[C_FOOL_WAH] = 1.0
    if "Cho" in tags or "“cho”" in tl or "\"cho\"" in tl:
        vec[C_FOOL_CHO] = 1.0
    if "Ki" in tags or "“ki”" in tl or "\"ki\"" in tl:
        vec[C_FOOL_KI] = 1.0
    if any(v.startswith("Calculated") for v in vns) or re.search(r"for each|equal to|x times|costs.*less", tl):
        vec[C_DYNAMIC_SCALE] = 1.0
    return vec


def parse_potion_mech(name: str, rec: Mapping[str, Any]) -> np.ndarray:
    """Parse one catalog.json potion record + canonical name into 12 mechanism flags.

    Compensates for ``catalog.json`` omitting potion text and 19 utility potions having empty ``vars``.
    """
    vec = np.zeros(N_POTION_MECH, dtype=np.float32)
    nm = name.upper()
    tl = str(rec.get("text") or "").lower()
    vns = set((rec.get("vars") or {}).keys()) if isinstance(rec.get("vars"), Mapping) else set()
    rarity = str(rec.get("rarity") or "")

    if "Damage" in vns or "Demise" in vns or any(k in nm for k in ("FIRE", "EXPLOSIVE", "BOMB", "THORNS", "POISON", "DOOM", "DEMISE", "BONE", "ACID", "LIQUID_BRONZE")):
        vec[P_DAMAGE] = 1.0
    if "Block" in vns or "BufferPower" in vns or any(k in nm for k in ("BLOCK", "HEART_OF_IRON", "FORTIFIER", "GHOST", "PLATING", "IRON", "LUCKY_TONIC")):
        vec[P_BLOCK] = 1.0
    if "Heal" in vns or "HealPercent" in vns or any(k in nm for k in ("BLOOD", "FAIRY", "FRUIT", "REGEN", "HEART", "SOUL", "AMBERGRIS")):
        vec[P_HEAL_REVIVE] = 1.0
    if "Energy" in vns or any(k in nm for k in ("ENERGY", "ANCIENT", "LIQUID_MEMORIES", "STAR")):
        vec[P_ENERGY] = 1.0
    if "Cards" in vns or any(k in nm for k in ("SWIFT", "GAMBLER", "SNECKO", "PRECOGNITION", "DISTILLED")):
        vec[P_DRAW_CARD] = 1.0
    if any(k in vns for k in ("StrengthPower", "DexterityPower", "FocusPower", "ArtifactPower", "IntangiblePower", "PlatingPower", "AimPower", "BufferPower", "RitualPower")) or any(
        k in nm for k in ("STRENGTH", "DEXTERITY", "FLEX", "SPEED", "FOCUS", "STEROID", "ANCIENT", "CULTIST", "ARTIFACT", "ESSENCE_OF_STEEL", "CUNNING", "PRECISION", "GIGANTIFICATION", "MAZALETH", "LUCKY_TONIC")
    ):
        vec[P_BUFF_STAT] = 1.0
    if any(k in vns for k in ("WeakPower", "VulnerablePower", "PoisonPower", "DoomPower", "Demise", "DamageDecrease")) or any(
        k in nm for k in ("WEAK", "FEAR", "POISON", "SMOKE", "SHACKLE", "DOOM", "DEMISE", "BEETLE_JUICE")
    ):
        vec[P_DEBUFF] = 1.0
    if any(k in nm for k in ("ATTACK_POTION", "SKILL_POTION", "POWER_POTION", "COLORLESS_POTION", "ENTROPIC", "CUNNING", "SHIV", "BOTTLED")):
        vec[P_CREATE_CARD] = 1.0
    if "Repeat" in vns or any(k in nm for k in ("DUPLICATOR", "LIQUID_MEMORIES", "DISTILLED", "TOUCH_OF_INSANITY", "SOLDIERS_STEW", "STABLE_SERUM")):
        vec[P_DUP_PLAY] = 1.0
    if "Forge" in vns or any(k in nm for k in ("FORGE", "BLESSING", "SMITH", "UPGRADE", "ASHWATER", "KINGS_COURAGE")):
        vec[P_UPGRADE_FORGE] = 1.0
    if any(k in nm for k in ("DARKNESS", "FOCUS", "CAPACITY", "ORB", "SUMMON", "BONE", "OSTY")):
        vec[P_ORB_SUMMON] = 1.0
    if rarity == "Rare" or not vns or "Gold" in vns or any(k in nm for k in ("FAIRY", "ENTROPIC", "FRUIT", "SMOKE", "DUPLICATOR", "FOUL", "STABLE_SERUM")):
        vec[P_UTILITY_RARE] = 1.0
    if "heal" in tl or "revive" in tl:
        vec[P_HEAL_REVIVE] = 1.0
    return vec


def build_class_mech_tables(
    catalog: Catalog | None, n_cards: int, n_potions: int, n_vars: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (card_mech (n_cards, 24), potion_mech (n_potions, 12), var_flags (n_vars, 10))."""
    c_tbl = np.zeros((n_cards, N_CARD_MECH), dtype=np.float32)
    p_tbl = np.zeros((n_potions, N_POTION_MECH), dtype=np.float32)
    v_tbl = np.zeros((n_vars, 10), dtype=np.float32)
    if catalog is None:
        return c_tbl, p_tbl, v_tbl
    vocab = catalog.vocab
    c_entries = vocab["card"].entries if "card" in vocab.categories else ()
    for idx, levels in catalog.entries.get("card", {}).items():
        if 0 <= idx < n_cards and isinstance(levels, list) and levels and isinstance(levels[0], Mapping):
            nm = c_entries[idx] if idx < len(c_entries) else ""
            c_tbl[idx] = parse_card_mech(nm, levels[0])
    p_entries = vocab["potion"].entries if "potion" in vocab.categories else ()
    for idx, rec in catalog.entries.get("potion", {}).items():
        if 0 <= idx < n_potions and isinstance(rec, Mapping):
            nm = p_entries[idx] if idx < len(p_entries) else ""
            p_tbl[idx] = parse_potion_mech(nm, rec)
    if "var_name" in vocab.categories:
        for idx, nm in enumerate(vocab["var_name"].entries):
            if idx >= n_vars:
                break
            if nm == "CalculatedDamage":
                v_tbl[idx, 0] = 1.0
            elif nm == "CalculatedHits":
                v_tbl[idx, 1] = 1.0
            elif nm == "CalculatedBlock":
                v_tbl[idx, 2] = 1.0
            elif nm == "CalculatedShivs":
                v_tbl[idx, 3] = 1.0
            elif nm.startswith("Calculated"):
                v_tbl[idx, 4] = 1.0
            elif nm == "OstyDamage":
                v_tbl[idx, 5] = 1.0
            elif nm == "DoomPower":
                v_tbl[idx, 6] = 1.0
            elif nm == "Forge":
                v_tbl[idx, 7] = 1.0
            elif nm == "Summon":
                v_tbl[idx, 8] = 1.0
            elif nm in ("Stars", "StarsPerTurn", "StarNextTurnPower", "BlockForStars"):
                v_tbl[idx, 9] = 1.0
    return c_tbl, p_tbl, v_tbl


CLASS_MECH_EMB_STD = 0.25


def class_mech_init(d_model: int, init_std: float) -> dict[str, Tensor]:
    """Deterministic initial tensors for ClassMech (shared by SpireNet init and checkpoint migration).

    Uses direct zero-initialized output projections (no scalar ``gate=0`` 2nd-order saddle point) so
    forward outputs are bit-exact 0.0 at migration while Step-1 gradients are full 1.0x strength per
    input feature and immediately escape bf16 ULP rounding.
    """
    del init_std
    g = torch.Generator().manual_seed(CLASS_MECH_INIT_SEED)
    return {
        "var_val_emb.weight": torch.empty(N_VAR_VAL_BUCKETS, D_VAR_VAL_EMB).normal_(0.0, CLASS_MECH_EMB_STD, generator=g),
        "var_in.weight": torch.zeros(d_model, VAR_IN_DIM),
        "creature_in.weight": torch.zeros(d_model, CREATURE_IN_DIM),
        "card_in.weight": torch.zeros(d_model, CARD_IN_DIM),
        "potion_in.weight": torch.zeros(d_model, POTION_IN_DIM),
        "arrow_emb.weight": torch.empty(10, D_ARROW_EMB).normal_(0.0, CLASS_MECH_EMB_STD, generator=g),
        "melody_emb.weight": torch.empty(8, D_MELODY_EMB).normal_(0.0, CLASS_MECH_EMB_STD, generator=g),
        "global_in.weight": torch.zeros(d_model, GLOBAL_IN_DIM),
        "global_post.weight": torch.zeros(d_model, GLOBAL_IN_DIM),
    }


def _symlog(x: Tensor) -> Tensor:
    return x.sign() * x.abs().log1p()


class ClassMech(nn.Module):
    """Zero-gated unified encoder for DEFECT Orbs, NECROBINDER Osty/Doom, FOOL Arrows/Melodies,
    REGENT Sovereign Blade/Stars, SILENT dynamic cards (KNIFE_TRAP/etc.), and Potions."""

    card_mech: Tensor
    potion_mech: Tensor
    var_flags: Tensor
    _var_agg_tbl: Tensor
    _c_fool_shoot_tbl: Tensor
    _orb_type_tbl: Tensor
    _seat_cols: Tensor
    _turn_cols: Tensor

    def __init__(self, layout: TokenLayout, catalog: Catalog | None, d_model: int, init_std: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_card_rows = layout.regions["card"][1]
        self.n_potion_rows = layout.regions["potion"][1]
        self.n_var_rows = layout.regions["var_name"][1]
        vocab = None if catalog is None else catalog.vocab

        c_tbl, p_tbl, v_tbl = build_class_mech_tables(catalog, self.n_card_rows, self.n_potion_rows, self.n_var_rows)
        self.register_buffer("card_mech", torch.from_numpy(c_tbl), persistent=False)
        self.register_buffer("potion_mech", torch.from_numpy(p_tbl), persistent=False)
        self.register_buffer("var_flags", torch.from_numpy(v_tbl), persistent=False)
        self.register_buffer("_c_fool_shoot_tbl", torch.from_numpy(c_tbl[:, C_FOOL_SHOOT] > 0.5), persistent=False)

        orb_tbl, _ = build_orb_type_table(layout, catalog)
        self.register_buffer("_orb_type_tbl", orb_tbl, persistent=False)
        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer("_seat_cols", torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_turn_cols",
            torch.tensor(self._mech_slots.turn_cols_tuple, dtype=torch.long) if self._mech_slots.has_turn else torch.empty(0, dtype=torch.long),
            persistent=False,
        )

        # Vocab IDs (gracefully -1 on synthetic vocabs missing an entry)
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

        self._id_doom = _opt_id(vocab, "power", "DOOM_POWER")
        self._id_accuracy = _opt_id(vocab, "power", "ACCURACY_POWER")
        self._id_strength = _opt_id(vocab, "power", "STRENGTH_POWER")
        self._id_plating = _opt_id(vocab, "power", "PLATING_POWER")
        self._id_orichalcum = _opt_id(vocab, "relic", "ORICHALCUM")
        self._id_fake_orichalcum = _opt_id(vocab, "relic", "FAKE_ORICHALCUM")
        osty_mid = _opt_id(vocab, "monster", "OSTY")
        self._osty_model_val = (
            int(layout.creature_off[int(CreatureKind.PET)]) + osty_mid
            if osty_mid > 0 and int(CreatureKind.PET) < len(layout.creature_off)
            else -1
        )
        self._id_arr_avail = _opt_id(vocab, "enum:ArrowStatus", "Retrieved")
        self._id_arr_away = _opt_id(vocab, "enum:ArrowStatus", "Away")
        self._id_arr_dest = _opt_id(vocab, "enum:ArrowStatus", "Destroyed")  # retired in v0.114.0; 0 when absent
        self._id_knife_trap = _opt_id(vocab, "card", "KNIFE_TRAP")
        self._id_sov_blade = _opt_id(vocab, "card", "SOVEREIGN_BLADE")
        self._id_var_calc_shivs = _opt_id(vocab, "var_name", "CalculatedShivs")
        self._id_var_dmg = _opt_id(vocab, "var_name", "Damage")
        self._id_var_hits = _opt_id(vocab, "var_name", "HitCount")

        # Precompute static 4-col var-to-card aggregation table (calc_shivs, dmg, hits, dynamic_sum)
        v_agg = np.zeros((self.n_var_rows, 4), dtype=np.float32)
        if 0 < self._id_var_calc_shivs < self.n_var_rows:
            v_agg[self._id_var_calc_shivs, 0] = 1.0
        if 0 < self._id_var_dmg < self.n_var_rows:
            v_agg[self._id_var_dmg, 1] = 1.0
        if 0 < self._id_var_hits < self.n_var_rows:
            v_agg[self._id_var_hits, 2] = 1.0
        v_agg[:, 3] = (v_tbl[:, :6].sum(axis=1) > 0.5).astype(np.float32)
        self.register_buffer("_var_agg_tbl", torch.from_numpy(v_agg), persistent=False)

        # Raw slot indices from TokenLayout
        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._v_tgt = layout.slot(Ent.VAR, VarCol.TARGET_ROW)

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

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)

        self._orb_seat = layout.slot(Ent.ORB, OrbCol.SEAT)
        self._orb_pos = layout.slot(Ent.ORB, OrbCol.POS)
        self._orb_id = layout.slot(Ent.ORB, OrbCol.ORB_ID)
        self._orb_passive = layout.slot(Ent.ORB, OrbCol.PASSIVE)
        self._orb_evoke = layout.slot(Ent.ORB, OrbCol.EVOKE)

        self._arr_seat = layout.slot(Ent.ARROW, ArrowCol.SEAT)
        self._arr_status = layout.slot(Ent.ARROW, ArrowCol.STATUS)

        self._s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_orb_cap = layout.slot(Ent.SEAT, SeatCol.ORB_CAPACITY)
        self._s_pot_slots = layout.slot(Ent.SEAT, SeatCol.POTION_SLOTS)
        self._s_stars = layout.slot(Ent.SEAT, SeatCol.STARS)
        self._s_stars_g = layout.slot(Ent.SEAT, SeatCol.STARS_GAINED_TURN)
        self._s_arr_avail = layout.slot(Ent.SEAT, SeatCol.ARROWS_AVAILABLE)
        self._s_melody = layout.slot(Ent.SEAT, SeatCol.MELODY_BITS)
        self._s_acts = layout.slot(Ent.SEAT, "acts")

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_up = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_replay = layout.slot(Ent.CARD, CardCol.REPLAY_COUNT)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)

        self._pt_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._pt_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._pt_id = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._pt_flags = layout.slot(Ent.POTION, PotionCol.FLAGS)

        self._opt_reft = layout.slot(Ent.OPTION, OptionCol.REF_TABLE)

        self._has_turn = Ent.TURN in layout.specs
        if self._has_turn:
            self._tu_inc = layout.slot(Ent.TURN, TurnCol.INCOMING)
            self._tu_eblk = layout.slot(Ent.TURN, TurnCol.END_BLOCK)
            self._tu_edmg = layout.slot(Ent.TURN, TurnCol.END_DMG)
            self._tu_loss = layout.slot(Ent.TURN, TurnCol.HP_LOSS_NOW)
        else:
            self._tu_inc = self._tu_eblk = self._tu_edmg = self._tu_loss = 0

        # Learnable parameters (direct zero-init output projections; no scalar gate saddle point)
        self.var_val_emb = nn.Embedding(N_VAR_VAL_BUCKETS, D_VAR_VAL_EMB)
        self.var_in = nn.Linear(VAR_IN_DIM, d_model, bias=False)

        self.creature_in = nn.Linear(CREATURE_IN_DIM, d_model, bias=False)

        self.card_in = nn.Linear(CARD_IN_DIM, d_model, bias=False)
        self.potion_in = nn.Linear(POTION_IN_DIM, d_model, bias=False)

        self.arrow_emb = nn.Embedding(10, D_ARROW_EMB)
        self.melody_emb = nn.Embedding(8, D_MELODY_EMB)
        self.global_in = nn.Linear(GLOBAL_IN_DIM, d_model, bias=False)
        self.global_post = nn.Linear(GLOBAL_IN_DIM, d_model, bias=False)
        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float) -> None:
        init = class_mech_init(self.d_model, init_std)
        with torch.no_grad():
            self.var_val_emb.weight.copy_(init["var_val_emb.weight"])
            self.var_in.weight.copy_(init["var_in.weight"])
            self.creature_in.weight.copy_(init["creature_in.weight"])
            self.card_in.weight.copy_(init["card_in.weight"])
            self.potion_in.weight.copy_(init["potion_in.weight"])
            self.arrow_emb.weight.copy_(init["arrow_emb.weight"])
            self.melody_emb.weight.copy_(init["melody_emb.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])

    def extract_raw_mech(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        shared: MechShared | None = None,
    ) -> tuple[list[Tensor], Tensor]:
        """Pure no-grad feature extraction returning ``(ent_parts [sum=91], g_feat (B, 70))`` in ``out_dtype``."""
        with torch.no_grad():
            if shared is None:
                shared = build_mech_shared(
                    self._mech_slots,
                    self._seat_cols,
                    self._turn_cols if self._has_turn else None,
                    self._orb_type_tbl,
                    types,
                    raw,
                    rel,
                    dest,
                    B,
                    T,
                    need_relic=False,
                    need_class=True,
                    need_tactical=False,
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
            tok_idx_clamped = shared.tok_idx_clamped
            act_seat_of_tok = shared.act_seat_of_tok

            # ---- 1. Primary acting seat summary from shared seat_b ----
            sb = shared.seat_b
            seat_hp = sb[:, S_HP].clamp_min(0.0)
            seat_block = sb[:, S_BLOCK].clamp_min(0.0)
            orb_cap = sb[:, S_ORB_CAP].clamp_min(0.0)
            pot_slots = sb[:, S_POT_SLOTS].clamp_min(0.0)
            stars = sb[:, S_STARS].clamp_min(0.0)
            stars_gained = sb[:, S_STARS_G].clamp_min(0.0)
            arr_avail_seat = sb[:, S_ARR_AVAIL].clamp_min(0.0)
            melody_bits = (sb[:, S_MELODY].round().long() & 7).clamp(0, 7)

            # ---- 2. TURN calc summary from shared turn_b ----
            if self._has_turn and shared.turn_b is not None:
                turn_inc = shared.turn_b[:, 0].clamp_min(0.0)
                turn_eblk = shared.turn_b[:, 1].clamp_min(0.0)
                turn_edmg = shared.turn_b[:, 2].clamp_min(0.0)
                turn_loss_now = shared.turn_b[:, 3].clamp_min(0.0)
            else:
                z_b = torch.zeros(B, device=dev, dtype=torch.float32)
                turn_inc = turn_eblk = turn_edmg = turn_loss_now = z_b

            # ---- 3. POWERS + VARS -> combined (BT, 5) scatter + (B, 3) acting-player power stats ----
            assert shared.is_cr is not None and shared.cr_kind is not None and shared.cr_seat is not None
            assert shared.cr_alive is not None and shared.cr_hit is not None
            assert shared.cr_hp is not None and shared.cr_block is not None
            assert shared.is_enemy_alive is not None and shared.is_pow is not None
            assert shared.pw_on_p is not None and shared.orb_b is not None
            assert shared.is_card is not None and shared.c_in_hand is not None
            assert shared.is_pot is not None and shared.p_owned is not None and shared.p_usable is not None

            is_cr = shared.is_cr
            cr_kind = shared.cr_kind
            cr_seat = shared.cr_seat
            cr_alive = shared.cr_alive
            cr_hit = shared.cr_hit
            cr_hp = shared.cr_hp
            cr_block = shared.cr_block
            cr_maxhp = raw[:, self._cr_maxhp].float()

            is_pow = shared.is_pow
            pw_pid = raw[:, self._pw_pid]  # int16
            pw_amt = raw[:, self._pw_amt].float()
            pw_on_act_player = shared.pw_on_p

            is_doom_pw = is_pow & (pw_pid == self._id_doom) & (self._id_doom > 0)
            pw_stat_vals = torch.stack(
                [
                    torch.where((pw_pid == self._id_accuracy) & (self._id_accuracy > 0), pw_amt, 0.0),
                    torch.where((pw_pid == self._id_strength) & (self._id_strength > 0), pw_amt, 0.0),
                    torch.where((pw_pid == self._id_plating) & (self._id_plating > 0), pw_amt.clamp_min(0.0), 0.0),
                ],
                dim=1,
            )
            pw_stat_b = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_act_player, shared.rel0_b, sink_b_rows), pw_stat_vals
            )[:B]
            acc_by_b = pw_stat_b[:, 0]
            str_by_b = pw_stat_b[:, 1]
            plating_by_b = pw_stat_b[:, 2]

            # VARS discrete buckets & combined (doom + 4 card vars) token-level scatter
            is_var = types == int(Ent.VAR)
            vid = torch.where(is_var, raw[:, self._v_vid].long(), 0).clamp(0, self.n_var_rows - 1)
            vshown = torch.where(is_var, raw[:, self._v_shown].to(torch.int32), 0)
            v_is_ench = ((raw[:, self._v_flags] & int(VarFlag.ENCHANTMENT)) != 0) & is_var
            v_bkt = torch.where(vshown < 0, 18, torch.where(vshown > 16, 17, vshown.clamp(0, 16)))
            v_bkt = torch.where(is_var, v_bkt, 0).long()
            is_var_dt = is_var.to(out_dtype).unsqueeze(-1)
            v_f_dt = self.var_flags.to(out_dtype)[vid] * is_var_dt  # (M, 10) in out_dtype
            v_sgn_dt = torch.stack([(vshown == 0) & is_var, (vshown > 0) & is_var], dim=1).to(out_dtype)  # (M, 2)

            var_to_tok = is_var & shared.rel0_tok_ok & (~v_is_ench) & (raw[:, self._v_tgt] < 0)
            vsh_pos = vshown.float().clamp_min(0.0)
            # Combine doom_by_tok (col 0) and card_var_buf (cols 1..4) in ONE spread-sink index_add!
            tok_rel_vals = torch.cat(
                [
                    torch.where(is_doom_pw, pw_amt.clamp_min(0.0), 0.0).unsqueeze(1),
                    self._var_agg_tbl[vid] * (vsh_pos * var_to_tok.float()).unsqueeze(1),
                ],
                dim=1,
            )
            tok_rel_buf = torch.zeros((BT + 1 + sink_bt, 5), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_doom_pw | var_to_tok, shared.rel0_tok, sink_bt_rows), tok_rel_vals
            )[:BT]
            doom_by_tok = tok_rel_buf[:, 0]
            card_var_buf = tok_rel_buf[:, 1:5]

            # Active Orichalcum / Fake Orichalcum end-of-turn block
            is_rel_own = shared.is_rel_own
            r_rid = raw[:, self._r_rid]  # int16
            ori_row_blk = torch.where(
                (r_rid == self._id_orichalcum) & (self._id_orichalcum > 0), 6.0, 0.0
            ) + torch.where(
                (r_rid == self._id_fake_orichalcum) & (self._id_fake_orichalcum > 0), 3.0, 0.0
            )
            ori_by_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_rel_own, b_tok, sink_b_rows), ori_row_blk
            )[:B]
            ori_active_b = torch.where(seat_block <= 0.0, ori_by_b, 0.0)

            # ---- 4. CREATURE Doom & Osty features (per creature row + pooled to B) ----
            cr_doom = doom_by_tok[tok_idx_clamped] * is_cr.float()
            has_hp = cr_hp >= 0.0
            hp_pos = cr_hp.clamp_min(1.0)
            has_doom = (cr_doom > 0.0) & cr_alive
            doom_lethal = has_doom & has_hp & (cr_doom >= cr_hp)
            doom_ratio = torch.where(has_doom & has_hp, (cr_doom / hp_pos).clamp(0.0, 2.0), 0.0)
            doom_gap = torch.where(has_doom & has_hp, (cr_hp - cr_doom).clamp_min(0.0), 0.0)

            is_enemy = shared.is_enemy_alive
            is_osty = cr_alive & (cr_kind == int(CreatureKind.PET)) & (cr_seat == act_seat_of_tok)
            if self._osty_model_val > 0:
                is_osty = is_osty & (raw[:, self._cr_model] == self._osty_model_val)
            osty_hp_row = torch.where(is_osty & has_hp, cr_hp, 0.0)
            osty_max_row = torch.where(is_osty & (cr_maxhp > 0.0), cr_maxhp, 1.0)
            osty_ratio_row = torch.where(is_osty & has_hp, (osty_hp_row / osty_max_row).clamp(0.0, 2.0), 0.0)
            enemy_ehp_row = torch.where(is_enemy & has_hp, cr_hp + cr_block, 0.0)
            enemy_doom_lethal = is_enemy & doom_lethal

            cr_feats_dt = (
                torch.stack(
                    [
                        has_doom.float(),
                        doom_lethal.float(),
                        doom_ratio,
                        _symlog(cr_doom),
                        _symlog(doom_gap),
                        is_osty.float(),
                        _symlog(osty_hp_row),
                        osty_ratio_row,
                        (is_enemy & cr_hit).float(),
                        _symlog(enemy_ehp_row),
                        (is_enemy & (cr_block > 0.0)).float(),
                        enemy_doom_lethal.float(),
                    ],
                    dim=1,
                )
                .to(out_dtype)
                * is_cr.to(out_dtype).unsqueeze(-1)
            )

            cr_b_vals = torch.stack(
                [
                    is_osty.float(),
                    osty_hp_row,
                    osty_ratio_row,
                    enemy_doom_lethal.float(),
                    torch.where(is_enemy, doom_ratio, 0.0),
                    enemy_ehp_row,
                ],
                dim=1,
            )
            cr_b_buf = torch.zeros((B + sink_b, 6), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_cr, b_tok, sink_b_rows), cr_b_vals
            )[:B]
            osty_alive_b = (cr_b_buf[:, 0] > 0.5).float()
            osty_hp_b = cr_b_buf[:, 1]
            osty_ratio_b = cr_b_buf[:, 2].clamp(0.0, 2.0)
            n_doom_lethal_b = cr_b_buf[:, 3]
            sum_doom_ratio_b = cr_b_buf[:, 4]
            sum_enemy_ehp_b = cr_b_buf[:, 5]

            # ---- 5. DEFECT ORBS from shared orb_b ----
            orb_b = shared.orb_b
            n_orbs = orb_b[:, 0]
            n_frost = orb_b[:, 1]
            n_light = orb_b[:, 2]
            n_dark = orb_b[:, 3]
            n_plas = orb_b[:, 4]
            n_glass = orb_b[:, 5]
            frost_pas_tot = orb_b[:, 6]
            light_pas_tot = orb_b[:, 7]
            dark_evo_tot = orb_b[:, 8]
            front_is_frost = orb_b[:, 10]
            front_is_light = orb_b[:, 11]
            front_is_dark = orb_b[:, 12]
            front_is_plas = orb_b[:, 13]
            front_evoke = orb_b[:, 15]

            # ---- 6. FOOL ARROWS -> pooled to B ----
            is_arr = (types == int(Ent.ARROW)) & tok_ok & (raw[:, self._arr_seat] == act_seat_of_tok)
            a_st = raw[:, self._arr_status]  # int16
            arr_vals = torch.stack(
                [
                    (a_st == self._id_arr_avail) & (self._id_arr_avail > 0),
                    (a_st == self._id_arr_away) & (self._id_arr_away > 0),
                    (a_st == self._id_arr_dest) & (self._id_arr_dest > 0),
                ],
                dim=1,
            ).float()
            arr_buf = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_arr, b_tok, sink_b_rows), arr_vals
            )[:B]
            arr_avail = torch.maximum(arr_avail_seat, arr_buf[:, 0])
            arr_away = arr_buf[:, 1]
            arr_dest = arr_buf[:, 2]

            # ---- 8. CARDS & POTIONS per-token priors + hand/potion aggregates to B ----
            is_card = shared.is_card
            cid = torch.where(is_card, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
            is_card_dt = is_card.to(out_dtype).unsqueeze(-1)
            c_mech_dt = self.card_mech.to(out_dtype)[cid] * is_card_dt  # (M, 24) gathered directly in out_dtype!
            c_in_hand = shared.c_in_hand
            c_can_play = c_in_hand & ((raw[:, self._c_hflags] & int(HandFlag.CAN_PLAY)) != 0)
            c_up = raw[:, self._c_up].float().clamp_min(0.0)

            cv_row = card_var_buf[tok_idx_clamped]  # (M, 4)
            c_in_hand_f = c_in_hand.float()
            c_shivs = cv_row[:, 0] * c_in_hand_f
            c_dmg = cv_row[:, 1] * c_in_hand_f
            c_hits = torch.where(cv_row[:, 2] > 0.5, cv_row[:, 2], 1.0)
            c_dyn_val = cv_row[:, 3] * c_in_hand_f

            is_kt = c_in_hand & (cid == self._id_knife_trap) & (self._id_knife_trap > 0)
            is_sb = c_in_hand & (cid == self._id_sov_blade) & (self._id_sov_blade > 0)
            is_shoot_play = c_can_play & self._c_fool_shoot_tbl[cid]
            c_replay_mult = 1.0 + raw[:, self._c_replay].float().clamp_min(0.0)
            sb_total_dmg = torch.where(is_sb, c_dmg * c_hits * c_replay_mult, 0.0)
            kt_shiv_base = torch.where(c_up > 0.5, 6.0, 4.0)
            kt_est_dmg = torch.where(
                is_kt, c_shivs * (kt_shiv_base + acc_by_b[b_tok] + str_by_b[b_tok]).clamp_min(0.0), 0.0
            )

            card_live_dt = (
                torch.stack(
                    [
                        c_in_hand_f,
                        c_can_play.float(),
                        _symlog(c_shivs),
                        (c_shivs >= 3.0).float(),
                        _symlog(sb_total_dmg),
                        _symlog(kt_est_dmg),
                        _symlog(c_dyn_val),
                        is_shoot_play.float(),
                    ],
                    dim=1,
                )
                .to(out_dtype)
                * is_card_dt
            )

            hand_b_vals = torch.stack(
                [
                    is_kt.float(),
                    torch.where(is_kt, c_shivs, 0.0),
                    kt_est_dmg,
                    is_sb.float(),
                    sb_total_dmg,
                    is_shoot_play.float(),
                ],
                dim=1,
            )
            hand_b_buf = torch.zeros((B + sink_b, 6), device=dev, dtype=torch.float32).index_add(
                0, torch.where(c_in_hand, b_tok, sink_b_rows), hand_b_vals
            )[:B]
            has_kt_b = (hand_b_buf[:, 0] > 0.5).float()
            kt_shivs_b = hand_b_buf[:, 1]
            kt_est_dmg_b = hand_b_buf[:, 2]
            has_sb_b = (hand_b_buf[:, 3] > 0.5).float()
            sb_dmg_b = hand_b_buf[:, 4]
            n_shoot_hand_b = hand_b_buf[:, 5]

            # Potions (merge is_pot and is_opt_pot into ONE spread-sink index_add!)
            is_pot = shared.is_pot
            pid = torch.where(is_pot, raw[:, self._pt_id].long(), 0).clamp(0, self.n_potion_rows - 1)
            is_pot_dt = is_pot.to(out_dtype).unsqueeze(-1)
            p_mech_dt = self.potion_mech.to(out_dtype)[pid] * is_pot_dt  # (M, 12) gathered directly in out_dtype!
            p_owned = shared.p_owned
            p_offer = is_pot & (raw[:, self._pt_zone] == int(ItemZone.OFFER))
            p_usable = shared.p_usable

            is_opt_pot = (types == int(Ent.OPTION)) & tok_ok & (raw[:, self._opt_reft] == int(Table.POTIONS))
            pot_b_buf = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_pot | is_opt_pot, b_tok, sink_b_rows),
                torch.stack([p_owned, p_usable, p_offer | is_opt_pot], dim=1).float(),
            )[:B]
            n_pot_held = pot_b_buf[:, 0]
            n_pot_usable = pot_b_buf[:, 1]
            has_pot_offer = (pot_b_buf[:, 2] > 0.5).float()
            pot_full = ((pot_slots > 0.5) & (n_pot_held >= pot_slots)).float()

            pot_live_dt = (
                torch.stack(
                    [p_owned.float(), p_usable.float(), pot_full[b_tok], has_pot_offer[b_tok]],
                    dim=1,
                )
                .to(out_dtype)
                * is_pot_dt
            )

            # ---- 9. GLOBAL 52-dim zero-hop conjunction features ----
            free_orb_slots = (orb_cap - n_orbs).clamp_min(0.0)
            orbs_full = ((orb_cap > 0.5) & (n_orbs >= orb_cap)).float()
            frost_already_in_eblk = (turn_eblk - (plating_by_b + ori_active_b)).clamp_min(0.0)
            extra_frost = (frost_pas_tot - frost_already_in_eblk).clamp_min(0.0)
            inc_after_frost = (turn_inc + turn_edmg - seat_block - turn_eblk - extra_frost).clamp_min(0.0)
            frost_covers = ((turn_inc > 0.0) & (frost_pas_tot > 0.0) & (inc_after_frost <= 0.0)).float()
            frost_saves_lethal = ((seat_hp > 0.0) & (turn_loss_now >= seat_hp) & (inc_after_frost < seat_hp)).float()

            # Host TURN.HP_LOSS_NOW already simulates hit-by-hit Osty absorption (do not subtract osty_hp_b twice).
            inc_after_osty = turn_loss_now.clamp_min(0.0)
            raw_no_osty = (turn_inc + turn_edmg - seat_block - turn_eblk).clamp_min(0.0)
            osty_covers = ((osty_hp_b > 0.0) & (raw_no_osty > 0.0) & (inc_after_osty <= 0.0)).float()
            osty_saves_lethal = ((osty_hp_b > 0.0) & (seat_hp > 0.0) & (raw_no_osty >= seat_hp) & (inc_after_osty < seat_hp)).float()

            mel_wah = (melody_bits & 1).float()
            mel_cho = ((melody_bits >> 1) & 1).float()
            mel_ki = ((melody_bits >> 2) & 1).float()
            mel_cnt = mel_wah + mel_cho + mel_ki
            shoot_gt_arr = (n_shoot_hand_b > arr_avail).float()
            arr_idx = arr_avail.round().long().clamp(0, 9)

            global_num = torch.stack(
                [
                    n_orbs * 0.1,
                    orb_cap * 0.1,
                    free_orb_slots * 0.1,
                    orbs_full,
                    n_frost * 0.2,
                    n_light * 0.2,
                    n_dark * 0.2,
                    n_plas * 0.2,
                    n_glass * 0.2,
                    _symlog(frost_pas_tot),
                    (frost_pas_tot * 0.05).clamp(0.0, 4.0),
                    _symlog(light_pas_tot),
                    _symlog(dark_evo_tot),
                    front_is_frost,
                    front_is_light,
                    front_is_dark,
                    front_is_plas,
                    _symlog(front_evoke),
                    _symlog(inc_after_frost),
                    (inc_after_frost / seat_hp.clamp_min(1.0)).clamp(0.0, 2.0),
                    frost_covers,
                    frost_saves_lethal,
                    osty_alive_b,
                    _symlog(osty_hp_b),
                    osty_ratio_b,
                    _symlog(inc_after_osty),
                    osty_covers,
                    osty_saves_lethal,
                    n_doom_lethal_b.clamp(0.0, 5.0) * 0.2,
                    sum_doom_ratio_b.clamp(0.0, 4.0) * 0.25,
                    (arr_avail > 0.5).float(),
                    arr_away * 0.2,
                    arr_dest * 0.2,
                    mel_wah,
                    mel_cho,
                    mel_ki,
                    mel_cnt * (1.0 / 3.0),
                    shoot_gt_arr,
                    _symlog(stars),
                    (stars >= 1.0).float(),
                    (stars >= 3.0).float(),
                    _symlog(stars_gained),
                    has_sb_b,
                    _symlog(sb_dmg_b),
                    has_kt_b,
                    _symlog(kt_shivs_b),
                    _symlog(kt_est_dmg_b),
                    (kt_est_dmg_b / sum_enemy_ehp_b.clamp_min(1.0)).clamp(0.0, 2.0),
                    (n_pot_held / pot_slots.clamp_min(1.0)).clamp(0.0, 2.0),
                    pot_full,
                    has_pot_offer,
                    (n_pot_usable * (1.0 / 3.0)).clamp(0.0, 2.0),
                ],
                dim=1,
            )  # (B, 52)

            # Flat list of masked out_dtype feature parts (eliminates nested intermediate torch.cat!)
            oh_var = torch.zeros((M, N_VAR_VAL_BUCKETS), device=dev, dtype=out_dtype)
            oh_var.scatter_(1, v_bkt.unsqueeze(1), is_var_dt)
            ent_parts = [oh_var, v_f_dt, v_sgn_dt, cr_feats_dt, c_mech_dt, card_live_dt, p_mech_dt, pot_live_dt]

            oh_am = torch.zeros((B, 18), device=dev, dtype=out_dtype)
            oh_am.scatter_(1, torch.stack([arr_idx, melody_bits + 10], dim=1), 1.0)
            g_feat = torch.cat([global_num.to(out_dtype), oh_am], dim=1)  # (B, 70)
        return ent_parts, g_feat

    def mech_weights(self, out_dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
        """Return folded differentiable effective weights ``(ent_weight (d, 91), g_pre_w (d, 70), g_post_w (d, 70))``."""
        w_var = self.var_in.weight.to(out_dtype)
        w_var_emb = F.linear(w_var[:, :D_VAR_VAL_EMB], self.var_val_emb.weight.to(out_dtype))  # (d, 19)
        ent_w = torch.cat(
            [
                w_var_emb,
                w_var[:, D_VAR_VAL_EMB:],
                self.creature_in.weight.to(out_dtype),
                self.card_in.weight.to(out_dtype),
                self.potion_in.weight.to(out_dtype),
            ],
            dim=1,
        )  # (d, 91)

        arr_w = self.arrow_emb.weight.to(out_dtype)
        mel_w = self.melody_emb.weight.to(out_dtype)
        w_gi = self.global_in.weight.to(out_dtype)
        g_pre_w = torch.cat(
            [
                w_gi[:, :N_GLOBAL_MECH],
                F.linear(w_gi[:, N_GLOBAL_MECH : N_GLOBAL_MECH + D_ARROW_EMB], arr_w),
                F.linear(w_gi[:, N_GLOBAL_MECH + D_ARROW_EMB :], mel_w),
            ],
            dim=1,
        )  # (d, 70)
        w_gp = self.global_post.weight.to(out_dtype)
        g_post_w = torch.cat(
            [
                w_gp[:, :N_GLOBAL_MECH],
                F.linear(w_gp[:, N_GLOBAL_MECH : N_GLOBAL_MECH + D_ARROW_EMB], arr_w),
                F.linear(w_gp[:, N_GLOBAL_MECH + D_ARROW_EMB :], mel_w),
            ],
            dim=1,
        )  # (d, 70)
        return ent_w, g_pre_w, g_post_w

    def extract_mech(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        shared: MechShared | None = None,
    ) -> tuple[list[Tensor], Tensor, Tensor, Tensor, Tensor]:
        """Return flat list of folded no-grad feature parts and differentiable effective weights for fused GEMM:
        ``(ent_parts [sum=91], ent_weight (d, 91), g_feat (B, 70), g_pre_weight (d, 70), g_post_weight (d, 70))``."""
        ent_parts, g_feat = self.extract_raw_mech(types, raw, rel, dest, B, T, out_dtype, shared=shared)
        ent_w, g_pre_w, g_post_w = self.mech_weights(out_dtype)
        return ent_parts, ent_w, g_feat, g_pre_w, g_post_w

    def forward(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        shared: MechShared | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        ent_parts, ent_w, g_feat, g_pre_w, g_post_w = self.extract_mech(
            types, raw, rel, dest, B, T, out_dtype, shared=shared
        )
        return F.linear(torch.cat(ent_parts, dim=1), ent_w), F.linear(g_feat, g_pre_w), F.linear(g_feat, g_post_w)
