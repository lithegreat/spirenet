"""Room-local bans on actions observed to close a public, deterministic menu cycle."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
from struct import Struct
from typing import Sequence

import numpy as np

from .proto import Frame
from .removal import RemovalRule, is_removal_prompt
from .rules import RULES_MODES
from .schema import (ActionCol, CardCol, CardSelectSub, G, ItemZone, Kind, OptionCol, OptionFlag, OptionKind,
                     PotionCol, RelicCol, SeatCol, Table, Verb, Zone)
from .tokenize import CYCLE_BAN_SLOTS, Sample
from .vocab import Vocab


# Relics whose deck-addition hooks trigger on card rewards (must be claimed before opening a card reward):
#   BOOK_OF_FIVE_RINGS: "Every 5 cards you add to your Deck, heal 20 HP."
#   LUCKY_FYSH:         "Whenever you add a card to your Deck, gain 15 Gold."
#   MOLTEN_EGG:         "Whenever you add an Attack card to your Deck, Upgrade it."
#   TOXIC_EGG:          "Whenever you add a Skill into your Deck, Upgrade it."
#   FROZEN_EGG:         "Whenever you add a Power into your Deck, Upgrade it."
#   FRESNEL_LENS:       "Whenever you add a card that gains Block to your Deck, Enchant it with Nimble 2."
REWARD_RELIC_BEFORE_CARD_NAMES: tuple[str, ...] = (
    "BOOK_OF_FIVE_RINGS",
    "LUCKY_FYSH",
    "MOLTEN_EGG",
    "TOXIC_EGG",
    "FROZEN_EGG",
    "FRESNEL_LENS",
)
_REWARD_CARD_TYPE_NAMES: tuple[str, ...] = ("Card", "SpecialCard")
_REWARD_RELIC_TYPE_NAME: str = "Relic"
# Relics whose gold-gain hooks trigger on Gold rewards (must be claimed before claiming Gold):
#   BOWLER_HAT:   "Gain 25% more Gold."
#   DRAGON_FRUIT: "Whenever you gain Gold, gain 1 Max HP."
REWARD_RELIC_BEFORE_GOLD_NAMES: tuple[str, ...] = ("BOWLER_HAT", "DRAGON_FRUIT")
_REWARD_GOLD_TYPE_NAME: str = "Gold"
_GOLD_BLOCKING_RELIC_NAME: str = "ECTOPLASM"
# Strictly beneficial multi-select DECK_ENCHANT enchantments (GnarledHammer -> SHARP 3, Kifuda -> ADROIT 3, etc.):
# confirming early with SEL_COUNT < SEL_MAX strictly throws away free permanent enchantments.
_BENEFICIAL_DECK_ENCHANT_NAMES: tuple[str, ...] = (
    "SHARP", "ADROIT", "INSTINCT", "NIMBLE", "MOMENTUM",
    "VIGOROUS", "SOWN", "SWIFT", "CLONE", "INKY", "SLUMBERING_ESSENCE",
)


def reward_relic_before_gold_ids(vocab: Vocab | None) -> tuple[frozenset[int], int, int]:
    """Return ``(gold_relic_ids, gold_reward_key_id, ectoplasm_relic_id)`` from ``vocab``."""
    if vocab is None:
        return frozenset(), -1, -1
    gold_relics: frozenset[int] = frozenset()
    ecto_id = -1
    if "relic" in vocab.categories:
        ridx = vocab["relic"].index
        gold_relics = frozenset(ridx[n] for n in REWARD_RELIC_BEFORE_GOLD_NAMES if n in ridx)
        ecto_id = ridx.get(_GOLD_BLOCKING_RELIC_NAME, -1)
    gold_key = -1
    if "enum:RewardType" in vocab.categories:
        gold_key = vocab["enum:RewardType"].index.get(_REWARD_GOLD_TYPE_NAME, -1)
    return gold_relics, gold_key, ecto_id


def beneficial_deck_enchant_ids(vocab: Vocab | None) -> frozenset[int]:
    """Return enchantment vocab ids where early confirm with SEL_COUNT < SEL_MAX is strictly dominated."""
    if vocab is None or "enchantment" not in vocab.categories:
        return frozenset()
    eidx = vocab["enchantment"].index
    return frozenset(eidx[n] for n in _BENEFICIAL_DECK_ENCHANT_NAMES if n in eidx)


def reward_relic_before_card_ids(vocab: Vocab | None) -> tuple[frozenset[int], frozenset[int], int]:
    """Return ``(target_relic_ids, card_reward_key_ids, relic_reward_key_id)`` from ``vocab``."""
    if vocab is None:
        return frozenset(), frozenset(), -1
    relic_ids: frozenset[int] = frozenset()
    if "relic" in vocab.categories:
        ridx = vocab["relic"].index
        relic_ids = frozenset(ridx[n] for n in REWARD_RELIC_BEFORE_CARD_NAMES if n in ridx)
    card_keys: frozenset[int] = frozenset()
    relic_key = -1
    if "enum:RewardType" in vocab.categories:
        kidx = vocab["enum:RewardType"].index
        card_keys = frozenset(kidx[n] for n in _REWARD_CARD_TYPE_NAMES if n in kidx)
        relic_key = kidx.get(_REWARD_RELIC_TYPE_NAME, -1)
    return relic_ids, card_keys, relic_key


def reward_relic_before_card_rows(
    frame: Frame,
    target_relic_ids: frozenset[int],
    card_reward_keys: frozenset[int],
    relic_reward_key: int = -1,
    excluded: Sequence[int] = (),
    *,
    gold_relic_ids: frozenset[int] = frozenset(),
    gold_reward_key: int = -1,
    ectoplasm_id: int = -1,
) -> list[int]:
    """Legal ``Kind.REWARD`` card-reward / gold-reward action rows to mask while a target relic is unclaimed.

    Returns ``[]`` unless ``frame`` is a ``Kind.REWARD`` screen with at least one legal (not in
    ``excluded``) ``CHOOSE_OPTION`` action claiming an unclaimed ``REWARD_ITEM`` relic in
    ``target_relic_ids`` (masking ``Card``/``SpecialCard``) or in ``gold_relic_ids`` (masking
    ``Gold``, unless player owns ``ECTOPLASM``) AND masking leaves at least one legal action unmasked.
    """
    can_card = bool(target_relic_ids and card_reward_keys)
    can_gold = bool(gold_relic_ids and gold_reward_key >= 0)
    if not can_card and not can_gold:
        return []
    if int(frame.gvals[G.KIND]) != int(Kind.REWARD):
        return []
    n_act = frame.n_actions
    if n_act <= 1:
        return []
    opts = frame.table(Table.OPTIONS)
    relics = frame.table(Table.RELICS)
    if len(opts) == 0 or len(relics) == 0:
        return []

    excluded_set = frozenset(int(a) for a in excluded if 0 <= int(a) < n_act) if excluded else frozenset()
    remaining_before = n_act - len(excluded_set)
    if remaining_before <= 1:
        return []

    acts = frame.actions
    n_opts = len(opts)
    n_relics = len(relics)
    opt_reward_item = int(OptionKind.REWARD_ITEM)
    t_options = int(Table.OPTIONS)
    t_relics = int(Table.RELICS)
    v_choose = int(Verb.CHOOSE_OPTION)
    z_offer = int(ItemZone.OFFER)
    z_owned = int(ItemZone.OWNED)
    seat_idx = int(frame.gvals[int(G.ACTING_SEAT)])
    blocked_flags = int(OptionFlag.LOCKED | OptionFlag.WAS_CHOSEN)

    has_ectoplasm = False
    if can_gold and ectoplasm_id > 0:
        for ri in range(n_relics):
            if (
                int(relics[ri, RelicCol.ZONE]) == z_owned
                and int(relics[ri, RelicCol.SEAT]) == seat_idx
                and int(relics[ri, RelicCol.RELIC_ID]) == ectoplasm_id
            ):
                has_ectoplasm = True
                break

    has_target_card_relic = False
    has_target_gold_relic = False
    card_rows: list[int] = []
    gold_rows: list[int] = []
    for a in range(n_act):
        if a in excluded_set:
            continue
        if int(acts[a, ActionCol.VERB]) != v_choose or int(acts[a, ActionCol.SRC_TABLE]) != t_options:
            continue
        oi = int(acts[a, ActionCol.SRC_ROW])
        if not (0 <= oi < n_opts):
            continue
        if int(opts[oi, OptionCol.KIND]) != opt_reward_item:
            continue
        if int(opts[oi, OptionCol.FLAGS]) & blocked_flags:
            continue
        key = int(opts[oi, OptionCol.KEY_ID])
        if can_card and key in card_reward_keys:
            card_rows.append(a)
        elif can_gold and not has_ectoplasm and key == gold_reward_key:
            gold_rows.append(a)
        elif (relic_reward_key < 0 or key == relic_reward_key) and int(opts[oi, OptionCol.REF_TABLE]) == t_relics:
            ri = int(opts[oi, OptionCol.REF_ROW])
            if 0 <= ri < n_relics and int(relics[ri, RelicCol.ZONE]) == z_offer:
                rid = int(relics[ri, RelicCol.RELIC_ID])
                if can_card and rid in target_relic_ids:
                    has_target_card_relic = True
                if can_gold and not has_ectoplasm and rid in gold_relic_ids:
                    has_target_gold_relic = True

    out: list[int] = []
    if has_target_card_relic and card_rows:
        out.extend(card_rows)
    if has_target_gold_relic and gold_rows:
        out.extend(gold_rows)
    if not out or len(out) >= remaining_before:
        return []
    return out


_POTION_GAIN_ALWAYS_KINDS = frozenset((int(Kind.COMBAT), int(Kind.EVENT)))
_POTION_GAIN_IF_OFFER_KINDS = frozenset((int(Kind.REWARD), int(Kind.SHOP)))
# Relics that can legitimately reward discarding a potion outside potion-offer screens (verified vs v0.114.0 C#):
#   BELT_BUCKLE:    "+Dexterity while you have no Potions" — strictly dominated to discard outside COMBAT
#                   since discarding mid-combat immediately grants Dexterity (BeltBuckle.cs:47-89).
#   DELICATE_FROND: "At the start of each combat, fill all empty potion slots with random Potions" —
#                   valid outside COMBAT (swapping weak potion for a fresh random one next fight), never in COMBAT.
#   PETRIFIED_TOAD: "At the start of each combat, procure a Potion-Shaped Rock" (1 rock only, PetrifiedToad.cs:16-20) —
#                   only valid outside COMBAT when belt is FULL (owned >= slots); zero value when owned < slots.
#   TINY_MAILBOX:   REMOVED from REST exemption — TinyMailbox.cs:14-24 opens a post-Heal Kind.REWARD screen
#                   with the 2 potions offered (where Kind.REWARD offer check already allows discarding if full);
#                   discarding before Rest/Smith/Leave is 100% strictly dominated!
_POTION_DISCARD_EXEMPT_COMBAT = ("BELT_BUCKLE",)
_POTION_DISCARD_EXEMPT_NON_COMBAT = ("DELICATE_FROND",)
_POTION_DISCARD_EXEMPT_NON_COMBAT_FULL = ("PETRIFIED_TOAD",)
_POTION_DISCARD_EXEMPT_ALL = ()
_POTION_DISCARD_EXEMPT_REST = ()


def potion_discard_exempt_relic_ids(vocab: Vocab | None) -> tuple[frozenset[int], frozenset[int]]:
    """Legacy 2-tuple helper retained for API compatibility; prefer ``potion_discard_exempt_relic_groups``."""
    if vocab is None or "relic" not in vocab.categories:
        return frozenset(), frozenset()
    idx = vocab["relic"].index
    always = frozenset(idx[n] for n in _POTION_DISCARD_EXEMPT_ALL if n in idx)
    rest = frozenset(idx[n] for n in _POTION_DISCARD_EXEMPT_REST if n in idx)
    return always, rest


def potion_discard_exempt_relic_groups(
    vocab: Vocab | None,
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """Return ``(combat_exempt_ids, non_combat_exempt_ids, non_combat_full_exempt_ids)`` from ``vocab``."""
    if vocab is None or "relic" not in vocab.categories:
        return frozenset(), frozenset(), frozenset()
    idx = vocab["relic"].index
    combat = frozenset(idx[n] for n in _POTION_DISCARD_EXEMPT_COMBAT if n in idx)
    non_combat = frozenset(idx[n] for n in _POTION_DISCARD_EXEMPT_NON_COMBAT if n in idx)
    non_combat_full = frozenset(idx[n] for n in _POTION_DISCARD_EXEMPT_NON_COMBAT_FULL if n in idx)
    return combat, non_combat, non_combat_full


def _env_disabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def entropic_brew_potion_id(vocab: Vocab | None) -> int:
    """Return ``vocab['potion']['ENTROPIC_BREW']`` if present, else ``-1``."""
    if vocab is None or "potion" not in vocab.categories:
        return -1
    return int(vocab["potion"].index.get("ENTROPIC_BREW", -1))


def _owned_seat_relic_ids(frame: Frame, seat_idx: int) -> set[int]:
    relics = frame.table(Table.RELICS)
    if len(relics) == 0:
        return set()
    z_owned = int(ItemZone.OWNED)
    return {
        int(relics[r, int(RelicCol.RELIC_ID)])
        for r in range(len(relics))
        if int(relics[r, int(RelicCol.ZONE)]) == z_owned and int(relics[r, int(RelicCol.SEAT)]) == seat_idx
    }


def _drinkable_entropic_potion_rows(frame: Frame, entropic_brew_id: int) -> set[int]:
    if entropic_brew_id <= 0 or _env_disabled("SPIRE_DISABLE_ENTROPIC_BREW_FIX"):
        return set()
    pots = frame.table(Table.POTIONS)
    acts = frame.actions
    if len(pots) == 0 or len(acts) == 0:
        return set()
    verbs = acts[:, int(ActionCol.VERB)]
    src_t = acts[:, int(ActionCol.SRC_TABLE)]
    src_r = acts[:, int(ActionCol.SRC_ROW)]
    use_pot_rows = src_r[
        (verbs == int(Verb.USE_POTION))
        & (src_t == int(Table.POTIONS))
        & (src_r >= 0)
        & (src_r < len(pots))
    ]
    return {
        int(r) for r in use_pot_rows if int(pots[int(r), int(PotionCol.POTION_ID)]) == entropic_brew_id
    }


def dominated_potion_discard_rows(
    frame: Frame,
    exempt_always: frozenset[int] = frozenset(),
    exempt_rest: frozenset[int] = frozenset(),
    entropic_brew_id: int = -1,
    *,
    exempt_combat: frozenset[int] = frozenset(),
    exempt_non_combat: frozenset[int] = frozenset(),
    exempt_non_combat_full: frozenset[int] = frozenset(),
) -> list[int]:
    """Return legal ``Verb.DISCARD_POTION`` action rows that are strictly dominated on ``frame``.

    When a single drinkable ``ENTROPIC_BREW`` is the sole reason potion discarding is exempted,
    only discarding that lone ``ENTROPIC_BREW`` itself is returned as dominated, leaving discards
    of other potions legal so the player can clear a slot before drinking ``ENTROPIC_BREW``.
    """
    acts = frame.actions
    if len(acts) == 0:
        return []
    disc_action_rows = [int(row) for row in np.flatnonzero(acts[:, ActionCol.VERB] == Verb.DISCARD_POTION)]
    if not disc_action_rows or len(disc_action_rows) >= frame.n_actions:
        return []

    g = frame.gvals
    kind = int(g[int(G.KIND)])
    seat_idx = int(g[int(G.ACTING_SEAT)])
    seats = frame.table(Table.SEATS)
    if len(seats) == 0:
        return []

    in_combat = kind == int(Kind.COMBAT)
    owned_relics = (
        _owned_seat_relic_ids(frame, seat_idx)
        if (exempt_always or exempt_rest or exempt_combat or exempt_non_combat or exempt_non_combat_full)
        else set()
    )
    if owned_relics:
        if owned_relics & exempt_always:
            return []
        if kind == int(Kind.REST) and (owned_relics & exempt_rest):
            return []
        if in_combat and (owned_relics & exempt_combat):
            return []
        if not in_combat and (owned_relics & exempt_non_combat):
            return []

    srow = seats[min(seat_idx, len(seats) - 1)]
    slots = int(srow[int(SeatCol.POTION_SLOTS)])
    pots = frame.table(Table.POTIONS)
    owned = 0
    has_offer_potion = False
    if len(pots) > 0:
        zones = pots[:, int(PotionCol.ZONE)]
        p_seats = pots[:, int(PotionCol.SEAT)]
        owned = int(((zones == int(ItemZone.OWNED)) & (p_seats == seat_idx)).sum())
        has_offer_potion = bool((zones == int(ItemZone.OFFER)).any())

    if owned >= slots:
        if not in_combat and (owned_relics & exempt_non_combat_full):
            return []
        if kind in _POTION_GAIN_ALWAYS_KINDS:
            return []
        if kind in _POTION_GAIN_IF_OFFER_KINDS:
            if has_offer_potion:
                return []
            opts = frame.table(Table.OPTIONS)
            if len(opts) > 0 and bool((opts[:, int(OptionCol.REF_TABLE)] == int(Table.POTIONS)).any()):
                return []

    # Otherwise discarding is dominated UNLESS a drinkable ENTROPIC_BREW can fill a freed slot.
    entropic_rows = _drinkable_entropic_potion_rows(frame, entropic_brew_id)
    if entropic_rows:
        src_t = acts[:, int(ActionCol.SRC_TABLE)]
        src_r = acts[:, int(ActionCol.SRC_ROW)]
        other_disc = [
            a for a in disc_action_rows
            if not (int(src_t[a]) == int(Table.POTIONS) and int(src_r[a]) in entropic_rows)
        ]
        if len(entropic_rows) >= 2:
            return []
        if other_disc:
            # Keep discarding other potions legal, but still mask discarding the lone ENTROPIC_BREW itself!
            lone_ent_disc = [
                a for a in disc_action_rows
                if int(src_t[a]) == int(Table.POTIONS) and int(src_r[a]) in entropic_rows
            ]
            return lone_ent_disc if len(lone_ent_disc) < frame.n_actions else []

    return disc_action_rows


def is_dominated_potion_discard(
    frame: Frame,
    exempt_always: frozenset[int] = frozenset(),
    exempt_rest: frozenset[int] = frozenset(),
    entropic_brew_id: int = -1,
    *,
    exempt_combat: frozenset[int] = frozenset(),
    exempt_non_combat: frozenset[int] = frozenset(),
    exempt_non_combat_full: frozenset[int] = frozenset(),
) -> bool:
    """True iff EVERY legal ``Verb.DISCARD_POTION`` action on ``frame`` is strictly dominated.

    Note: throwing FOUL_POTION at the Merchant for Gold uses ``Verb.USE_POTION``, never
    ``Verb.DISCARD_POTION``.
    """
    acts = frame.actions
    if len(acts) == 0:
        return True
    disc_rows = [int(row) for row in np.flatnonzero(acts[:, ActionCol.VERB] == Verb.DISCARD_POTION)]
    if not disc_rows:
        # Preserve legacy boolean semantics when called directly on frames without DISCARD_POTION rows
        g = frame.gvals
        kind = int(g[int(G.KIND)])
        seat_idx = int(g[int(G.ACTING_SEAT)])
        seats = frame.table(Table.SEATS)
        if len(seats) == 0:
            return False
        in_combat = kind == int(Kind.COMBAT)
        owned_relics = _owned_seat_relic_ids(frame, seat_idx)
        if (owned_relics & exempt_always) or (kind == int(Kind.REST) and (owned_relics & exempt_rest)):
            return False
        if (in_combat and (owned_relics & exempt_combat)) or (not in_combat and (owned_relics & exempt_non_combat)):
            return False
        srow = seats[min(seat_idx, len(seats) - 1)]
        slots = int(srow[int(SeatCol.POTION_SLOTS)])
        pots = frame.table(Table.POTIONS)
        owned = int(((pots[:, int(PotionCol.ZONE)] == int(ItemZone.OWNED)) & (pots[:, int(PotionCol.SEAT)] == seat_idx)).sum()) if len(pots) > 0 else 0
        if owned < slots:
            return True
        if not in_combat and (owned_relics & exempt_non_combat_full):
            return False
        if kind in _POTION_GAIN_ALWAYS_KINDS:
            return False
        if kind in _POTION_GAIN_IF_OFFER_KINDS:
            if len(pots) > 0 and bool((pots[:, int(PotionCol.ZONE)] == int(ItemZone.OFFER)).any()):
                return False
            opts = frame.table(Table.OPTIONS)
            if len(opts) > 0 and bool((opts[:, int(OptionCol.REF_TABLE)] == int(Table.POTIONS)).any()):
                return False
        return True
    dom = dominated_potion_discard_rows(
        frame,
        exempt_always,
        exempt_rest,
        entropic_brew_id,
        exempt_combat=exempt_combat,
        exempt_non_combat=exempt_non_combat,
        exempt_non_combat_full=exempt_non_combat_full,
    )
    return len(dom) == len(disc_rows)


# Tier-1 strictly-dominated macro action guards (I-10 / DominatedAndPowerFirstV1):
#   T1-1 & T1-3: CARD_REWARD_ALT:SKIP when prev_rew_card_count == 1 AND (SACRIFICE or REROLL is legal).
#                Multi-pack (prev_rew_card_count >= 2) or unknown (None) NEVER masks SKIP!
#   T1-2:        CARD_REWARD_ALT:SACRIFICE unconditionally when REROLL is also legal (DRIFTWOOD free peek).
#   T1-4:        REST Verb.PROCEED when MINIATURE_TENT owned AND free zero-downside option
#                (LIFT/DIG/KINDLE/EVOLVE/HATCH) is legal. Preserves PROCEED when only HEAL/SMITH remain!
#   T1-5:        REWARD Verb.DISCARD_POTION (and legal Potion reward) when unclaimed POTION_BELT is legal
#                AND potion slots are full.
_FREE_ZERO_DOWNSIDE_REST_OPTION_NAMES: tuple[str, ...] = ("LIFT", "DIG", "KINDLE", "EVOLVE", "HATCH")
_MINIATURE_TENT_RELIC_NAME: str = "MINIATURE_TENT"
_POTION_BELT_RELIC_NAME: str = "POTION_BELT"
_REWARD_POTION_TYPE_NAME: str = "Potion"


def dominated_macro_v1_ids(
    vocab: Vocab | None,
) -> tuple[int, int, int, int, frozenset[int], int, int]:
    """Return ``(alt_skip, alt_sac, alt_reroll, mini_tent_id, free_rest_keys, potion_belt_id, rew_potion_key)``."""
    if vocab is None:
        return -1, -1, -1, -1, frozenset(), -1, -1
    alt_skip = alt_sac = alt_reroll = -1
    if "card_reward_alt" in vocab.categories:
        aidx = vocab["card_reward_alt"].index
        alt_skip = int(aidx.get("SKIP", -1))
        alt_sac = int(aidx.get("SACRIFICE", -1))
        alt_reroll = int(aidx.get("REROLL", -1))
    mini_tent_id = potion_belt_id = -1
    if "relic" in vocab.categories:
        ridx = vocab["relic"].index
        mini_tent_id = int(ridx.get(_MINIATURE_TENT_RELIC_NAME, -1))
        potion_belt_id = int(ridx.get(_POTION_BELT_RELIC_NAME, -1))
    free_rest_keys: frozenset[int] = frozenset()
    if "rest_option" in vocab.categories:
        roidx = vocab["rest_option"].index
        free_rest_keys = frozenset(int(roidx[n]) for n in _FREE_ZERO_DOWNSIDE_REST_OPTION_NAMES if n in roidx)
    rew_potion_key = -1
    if "enum:RewardType" in vocab.categories:
        rew_potion_key = int(vocab["enum:RewardType"].index.get(_REWARD_POTION_TYPE_NAME, -1))
    return alt_skip, alt_sac, alt_reroll, mini_tent_id, free_rest_keys, potion_belt_id, rew_potion_key


def count_unclaimed_reward_card_packs(frame: Frame, card_reward_keys: frozenset[int]) -> int:
    """Count unclaimed ``Card`` / ``SpecialCard`` reward entries on a ``Kind.REWARD`` screen."""
    if not card_reward_keys or int(frame.gvals[G.KIND]) != int(Kind.REWARD):
        return 0
    opts = frame.table(Table.OPTIONS)
    if len(opts) == 0:
        return 0
    seat_idx = int(frame.gvals[int(G.ACTING_SEAT)])
    opt_reward_item = int(OptionKind.REWARD_ITEM)
    blocked = int(OptionFlag.LOCKED | OptionFlag.WAS_CHOSEN)
    cnt = 0
    for oi in range(len(opts)):
        if int(opts[oi, OptionCol.KIND]) != opt_reward_item:
            continue
        if int(opts[oi, OptionCol.FLAGS]) & blocked:
            continue
        os = int(opts[oi, OptionCol.SEAT])
        if os >= 0 and os != seat_idx:
            continue
        if int(opts[oi, OptionCol.KEY_ID]) in card_reward_keys:
            cnt += 1
    return cnt


def dominated_card_reward_alt_rows(
    frame: Frame,
    alt_skip_key: int,
    alt_sac_key: int,
    alt_reroll_key: int,
    prev_rew_card_count: int | None,
    *,
    excluded: Sequence[int] = (),
) -> list[int]:
    """Tier-1 T1-1, T1-2, T1-3 strictly-dominated ``Kind.CARD_REWARD`` alternative rows.

    - T1-2: if both ``REROLL`` and ``SACRIFICE`` are legal, unconditionally masks ``SACRIFICE``.
    - T1-1 & T1-3: iff ``prev_rew_card_count == 1`` AND (``SACRIFICE`` or ``REROLL`` is legal),
      masks ``SKIP``. Multi-pack (``>= 2``) and unknown (``None``) NEVER mask ``SKIP``!
    """
    if int(frame.gvals[G.KIND]) != int(Kind.CARD_REWARD) or int(frame.gvals[G.IN_COMBAT]) != 0:
        return []
    n_act = frame.n_actions
    if n_act <= 1:
        return []
    opts = frame.table(Table.OPTIONS)
    if len(opts) == 0:
        return []
    excluded_set = frozenset(int(a) for a in excluded if 0 <= int(a) < n_act) if excluded else frozenset()
    remaining_before = n_act - len(excluded_set)
    if remaining_before <= 1:
        return []

    acts = frame.actions
    n_opts = len(opts)
    v_choose = int(Verb.CHOOSE_OPTION)
    t_options = int(Table.OPTIONS)
    ok_alt = int(OptionKind.CARD_REWARD_ALT)
    blocked = int(OptionFlag.LOCKED | OptionFlag.WAS_CHOSEN)

    skip_rows: list[int] = []
    sac_rows: list[int] = []
    reroll_rows: list[int] = []
    for a in range(n_act):
        if a in excluded_set:
            continue
        if int(acts[a, ActionCol.VERB]) != v_choose or int(acts[a, ActionCol.SRC_TABLE]) != t_options:
            continue
        oi = int(acts[a, ActionCol.SRC_ROW])
        if not (0 <= oi < n_opts):
            continue
        if int(opts[oi, OptionCol.KIND]) != ok_alt or (int(opts[oi, OptionCol.FLAGS]) & blocked):
            continue
        key = int(opts[oi, OptionCol.KEY_ID])
        if alt_reroll_key > 0 and key == alt_reroll_key:
            reroll_rows.append(a)
        elif alt_sac_key > 0 and key == alt_sac_key:
            sac_rows.append(a)
        elif alt_skip_key > 0 and key == alt_skip_key:
            skip_rows.append(a)

    out: list[int] = []
    # T1-2: Unconditional SACRIFICE mask when REROLL is legal
    if reroll_rows and sac_rows:
        out.extend(sac_rows)
    # T1-1 & T1-3: SKIP mask strictly when single-pack (prev_rew_card_count == 1) and (SACRIFICE or REROLL) legal
    if prev_rew_card_count == 1 and (sac_rows or reroll_rows) and skip_rows:
        out.extend(skip_rows)
    if not out or len(out) >= remaining_before:
        return []
    return out


def rest_miniature_tent_proceed_rows(
    frame: Frame,
    miniature_tent_id: int,
    free_rest_keys: frozenset[int],
    *,
    excluded: Sequence[int] = (),
) -> list[int]:
    """Tier-1 T1-4: mask ``Verb.PROCEED`` on ``Kind.REST`` iff ``MINIATURE_TENT`` is owned AND
    at least one free zero-downside option (``LIFT``/``DIG``/``KINDLE``/``EVOLVE``/``HATCH``) is legal."""
    if miniature_tent_id <= 0 or not free_rest_keys:
        return []
    if int(frame.gvals[G.KIND]) != int(Kind.REST) or int(frame.gvals[G.IN_COMBAT]) != 0:
        return []
    n_act = frame.n_actions
    if n_act <= 1:
        return []
    seat_idx = int(frame.gvals[int(G.ACTING_SEAT)])
    if miniature_tent_id not in _owned_seat_relic_ids(frame, seat_idx):
        return []
    opts = frame.table(Table.OPTIONS)
    if len(opts) == 0:
        return []
    excluded_set = frozenset(int(a) for a in excluded if 0 <= int(a) < n_act) if excluded else frozenset()
    remaining_before = n_act - len(excluded_set)
    if remaining_before <= 1:
        return []

    acts = frame.actions
    n_opts = len(opts)
    v_choose = int(Verb.CHOOSE_OPTION)
    v_proceed = int(Verb.PROCEED)
    t_options = int(Table.OPTIONS)
    ok_rest = int(OptionKind.REST_OPTION)
    blocked = int(OptionFlag.LOCKED | OptionFlag.WAS_CHOSEN)

    has_free_opt = False
    proceed_rows: list[int] = []
    for a in range(n_act):
        if a in excluded_set:
            continue
        v = int(acts[a, ActionCol.VERB])
        if v == v_proceed:
            proceed_rows.append(a)
        elif v == v_choose and int(acts[a, ActionCol.SRC_TABLE]) == t_options:
            oi = int(acts[a, ActionCol.SRC_ROW])
            if 0 <= oi < n_opts and int(opts[oi, OptionCol.KIND]) == ok_rest and not (int(opts[oi, OptionCol.FLAGS]) & blocked):
                if int(opts[oi, OptionCol.KEY_ID]) in free_rest_keys:
                    has_free_opt = True

    if not has_free_opt or not proceed_rows or len(proceed_rows) >= remaining_before:
        return []
    return proceed_rows


def reward_potion_belt_rows(
    frame: Frame,
    potion_belt_id: int,
    relic_reward_key: int = -1,
    potion_reward_key: int = -1,
    *,
    excluded: Sequence[int] = (),
) -> list[int]:
    """Tier-1 T1-5: on ``Kind.REWARD``, if unclaimed ``POTION_BELT`` is legal AND acting seat's
    potion slots are full, mask ``Verb.DISCARD_POTION`` (and any legal ``Potion`` reward row)."""
    if potion_belt_id <= 0:
        return []
    if int(frame.gvals[G.KIND]) != int(Kind.REWARD) or int(frame.gvals[G.IN_COMBAT]) != 0:
        return []
    n_act = frame.n_actions
    if n_act <= 1:
        return []
    seats = frame.table(Table.SEATS)
    opts = frame.table(Table.OPTIONS)
    relics = frame.table(Table.RELICS)
    if len(seats) == 0 or len(opts) == 0 or len(relics) == 0:
        return []
    seat_idx = int(frame.gvals[int(G.ACTING_SEAT)])
    srow = seats[min(seat_idx, len(seats) - 1)]
    slots = int(srow[int(SeatCol.POTION_SLOTS)])
    pots = frame.table(Table.POTIONS)
    owned_pots = (
        int(((pots[:, int(PotionCol.ZONE)] == int(ItemZone.OWNED)) & (pots[:, int(PotionCol.SEAT)] == seat_idx)).sum())
        if len(pots) > 0
        else 0
    )
    if owned_pots < slots:
        return []

    excluded_set = frozenset(int(a) for a in excluded if 0 <= int(a) < n_act) if excluded else frozenset()
    remaining_before = n_act - len(excluded_set)
    if remaining_before <= 1:
        return []

    acts = frame.actions
    n_opts = len(opts)
    n_relics = len(relics)
    v_choose = int(Verb.CHOOSE_OPTION)
    v_disc = int(Verb.DISCARD_POTION)
    t_options = int(Table.OPTIONS)
    t_relics = int(Table.RELICS)
    ok_rew = int(OptionKind.REWARD_ITEM)
    z_offer = int(ItemZone.OFFER)
    blocked = int(OptionFlag.LOCKED | OptionFlag.WAS_CHOSEN)

    has_potion_belt = False
    disc_rows: list[int] = []
    pot_rew_rows: list[int] = []
    for a in range(n_act):
        if a in excluded_set:
            continue
        v = int(acts[a, ActionCol.VERB])
        if v == v_disc:
            disc_rows.append(a)
        elif v == v_choose and int(acts[a, ActionCol.SRC_TABLE]) == t_options:
            oi = int(acts[a, ActionCol.SRC_ROW])
            if not (0 <= oi < n_opts):
                continue
            if int(opts[oi, OptionCol.KIND]) != ok_rew or (int(opts[oi, OptionCol.FLAGS]) & blocked):
                continue
            key = int(opts[oi, OptionCol.KEY_ID])
            if potion_reward_key > 0 and key == potion_reward_key:
                pot_rew_rows.append(a)
            elif (relic_reward_key < 0 or key == relic_reward_key) and int(opts[oi, OptionCol.REF_TABLE]) == t_relics:
                ri = int(opts[oi, OptionCol.REF_ROW])
                if 0 <= ri < n_relics and int(relics[ri, RelicCol.ZONE]) == z_offer:
                    if int(relics[ri, RelicCol.RELIC_ID]) == potion_belt_id:
                        has_potion_belt = True

    if not has_potion_belt:
        return []
    out = disc_rows + pot_rew_rows
    if not out or len(out) >= remaining_before:
        return []
    return out


# EVENT joined the scope on 2026-11-15: Trial's DOUBLE_DOWN opens the abandon-run popup, the host offers only
# NO there (auto-advanced) and the REJECT page returns unchanged with DOUBLE_DOWN still enabled. The policy
# repeated it to the 30,000-decision cap in 64 episodes within 42 minutes of run l1-third.
MENU_KINDS = frozenset((Kind.REWARD, Kind.CARD_REWARD, Kind.CARD_SELECT, Kind.CONFIRM,
                       Kind.BUNDLE, Kind.SHOP, Kind.REST, Kind.MAP, Kind.TREASURE, Kind.EVENT))
# Card prompts a seat opens on purpose and can only leave without progress through CANCEL. Measured on 2026-11-16
# (notes/audit/strategy-audit.md, 520 greedy 4-seat games): the policy chose SMITH, picked a card and then CANCELled
# at 2,530 of 2,530 confirm steps - 0 upgrades in 16,304 rest visits - and the returning rest screen got SMITH
# cycle-banned, so it healed. With ``commit_select`` the CANCEL rows of these prompts are masked: choosing SMITH is
# the decision. Removal and transform prompts are left out on purpose: there the policy still picks its best card.
COMMIT_SUBS = frozenset((CardSelectSub.DECK_UPGRADE, CardSelectSub.DECK_ENCHANT))
# ``removal_rule`` (notes/solo/removal-spec.md): an out-of-combat DECK_REMOVAL prompt keeps exactly ONE legal row,
# the rule's (spire.removal). Six ban slots cannot hold the complement, so the slots carry it as one negative entry:
# slot 0 = -(row + 1), the other slots 0 = "only this row is legal" (model.py and UniformPolicy decode it).
_COUNTS = Struct("<4I")


def state_key(sample: Sample) -> bytes:
    """Hash the complete tokenized policy input, excluding its history side record.

    Counts fix entity-array lengths; raw width and conditioning length are fixed
    by the tokenizer. Edges are the sole remaining variable-length byte region.
    Hash updates consume the arrays' buffers without allocating their byte copies.
    """
    key = sha256()
    key.update(_COUNTS.pack(*sample.counts))
    for array in (sample.types, sample.raw, sample.rel, sample.edges, sample.cond):
        key.update(array.data)
    return key.digest()


@dataclass(frozen=True)
class CycleStatus:
    banned: bool = False
    all_banned: bool = False
    capacity_hits: int = 0
    removal_rule: bool = False  # the removal rule fixed this decision (one legal row)
    reward_relic_mask: bool = False  # reward relic-before-card mask applied on Kind.REWARD


_CLEAR = CycleStatus()


class CycleBan:
    """Observe before inference; record exactly one selected action afterwards.

    The unresolved path has unique keys. Returning to a path key bans the action
    that left that position, then removes the closed suffix. Bans persist for
    their exact state until the room/episode changes. COMBAT, CRYSTAL and every
    in-combat decision break the path: their hidden progress need not be visible.
    The public Architect dialogue identity also breaks the path on selection.
    ``commit_select`` adds the CANCEL rows of the prompts in ``COMMIT_SUBS`` to the mask (they come first).
    ``removal`` (the removal rule) replaces the mask of a removal prompt by its one legal row: ``active_bans`` then
    holds every other row, ``rule_row`` / ``rule_class`` the rule's row and the class of its card (None = CONFIRM).
    ``mode`` (``TokenizerConfig.rules_mode``, spire.rules): "mask" and "teach" as above; in "free" a removal prompt
    bans only its cycle rows (slots 1.. after the rule's slot 0; ``active_bans`` = those rows), and a removal prompt
    whose rule row closed a loop of it is an ordinary prompt (no slot 0, ``rule_row`` None).
    ``mask_reward_relic_before_card`` masks ``Kind.REWARD`` card-reward actions while any card-add-hook relic
    (``REWARD_RELIC_BEFORE_CARD_NAMES``) is unclaimed on that screen (passing through unmasked if no other legal
    action would remain).
    """

    def __init__(self, vocab: Vocab, *, commit_select: bool = False, removal: RemovalRule | None = None,
                 mode: str = "mask", mask_dominated_potion_discard: bool = False,
                 mask_reward_relic_before_card: bool = False,
                 mask_dominated_macro_v1: bool = True) -> None:
        assert mode in RULES_MODES, mode
        self.vocab = vocab
        self.commit_select = commit_select
        self.removal = removal
        self.mode = mode
        self.mask_dominated_potion_discard = mask_dominated_potion_discard
        self.mask_reward_relic_before_card = mask_reward_relic_before_card
        self._pot_exempt_always, self._pot_exempt_rest = potion_discard_exempt_relic_ids(vocab)
        (
            self._pot_exempt_combat,
            self._pot_exempt_non_combat,
            self._pot_exempt_non_combat_full,
        ) = potion_discard_exempt_relic_groups(vocab)
        self._entropic_brew_id = entropic_brew_potion_id(vocab)
        self._rew_target_relics, self._rew_card_keys, self._rew_relic_key = reward_relic_before_card_ids(vocab)
        self._rew_gold_relics, self._rew_gold_key, self._ectoplasm_id = reward_relic_before_gold_ids(vocab)
        self._beneficial_enchants = beneficial_deck_enchant_ids(vocab)
        self.mask_dominated_macro_v1 = bool(mask_dominated_macro_v1)
        (
            self._alt_skip_key,
            self._alt_sac_key,
            self._alt_reroll_key,
            self._miniature_tent_id,
            self._free_rest_keys,
            self._potion_belt_id,
            self._rew_potion_key,
        ) = dominated_macro_v1_ids(vocab)
        self._architect_event_id = (
            int(vocab["event"].index.get("THE_ARCHITECT", -1)) if "event" in vocab.categories else -1
        )
        self._architect_dialogue_id = (
            int(vocab["event_option_key"].index.get("THE_ARCHITECT.dialogue", -1))
            if "event_option_key" in vocab.categories
            else -1
        )
        self.clear()

    def clear(self) -> None:
        self.room: tuple[int, ...] | None = None
        self.observed: tuple[int, int] | None = None
        self.path: list[tuple[bytes, int]] = []
        self.positions: dict[bytes, int] = {}
        self.bans: dict[bytes, list[int]] = {}
        self._seen_card_rewards: set[bytes] = set()
        self._card_reward_openers: set[tuple[bytes, int]] = set()
        self.key: bytes | None = None
        self.active_bans: tuple[int, ...] = ()
        self.status = _CLEAR
        self.rule_row: int | None = None
        self.rule_class: str | None = None
        self.extra_bans_applied: tuple[int, ...] = ()
        self.extra_ban_capacity_hits: int = 0
        self.reward_relic_bans_applied: tuple[int, ...] = ()
        self._prev_rew_card_count: int | None = None
        self.dominated_macro_bans_applied: tuple[int, ...] = ()

    def fork(self) -> "CycleBan":
        """An independent tracker in this one's state between two decisions (a fork child of the game, practice
        fights). The removal rule is stateless (shared); its last row / class are copied."""
        assert self.observed is None, "fork between record() and observe()"
        other = CycleBan(self.vocab, commit_select=self.commit_select, removal=self.removal, mode=self.mode,
                         mask_dominated_potion_discard=self.mask_dominated_potion_discard,
                         mask_reward_relic_before_card=self.mask_reward_relic_before_card,
                         mask_dominated_macro_v1=self.mask_dominated_macro_v1)
        other.room = self.room
        other.path = list(self.path)
        other.positions = dict(self.positions)
        other.bans = {key: list(banned) for key, banned in self.bans.items()}
        other._seen_card_rewards = set(self._seen_card_rewards)
        other._card_reward_openers = set(self._card_reward_openers)
        other.key = self.key
        other.active_bans = self.active_bans
        other.status = self.status
        other.rule_row = self.rule_row
        other.rule_class = self.rule_class
        other.extra_bans_applied = self.extra_bans_applied
        other.extra_ban_capacity_hits = self.extra_ban_capacity_hits
        other.reward_relic_bans_applied = self.reward_relic_bans_applied
        other._prev_rew_card_count = self._prev_rew_card_count
        other.dominated_macro_bans_applied = self.dominated_macro_bans_applied
        assert set(vars(other)) == set(vars(self)), "CycleBan.fork misses a field"
        return other

    def observe(self, frame: Frame, sample: Sample, *, extra_bans: Sequence[int] = ()) -> CycleStatus:
        assert self.observed is None, "record the selected action before observing again"
        status = self._observe_impl(frame, sample, extra_bans=extra_bans)
        self.observed = (frame.episode_id, frame.step_id)
        return status

    def _observe_impl(self, frame: Frame, sample: Sample, *, extra_bans: Sequence[int] = ()) -> CycleStatus:
        g = frame.gvals
        room = (frame.episode_id, g[G.ACT_INDEX], g[G.TOTAL_FLOOR], g[G.CUR_ROW],
                g[G.CUR_COL], g[G.ROOM_TYPE])
        if room != self.room:
            self.clear()
            self.room = room
        self.active_bans = ()
        self.status = _CLEAR
        self.rule_row = self.rule_class = None
        self.extra_bans_applied = ()
        self.extra_ban_capacity_hits = 0
        self.reward_relic_bans_applied = ()
        self.dominated_macro_bans_applied = ()
        sample.history[-CYCLE_BAN_SLOTS:] = 0
        # The v0.113 driver audit permits auto gaps (including AutoGold); their kinds are not in the frame.
        # Equal inputs alone are insufficient: record() breaks paths at the known aliased dialogue below.
        if g[G.KIND] not in MENU_KINDS or g[G.IN_COMBAT]:
            self._prev_rew_card_count = None
            self.path.clear()
            self.positions.clear()
            self.key = None
            if self.mask_dominated_potion_discard:
                pot_bans = self._dominated_potion_discard_rows(frame)[:CYCLE_BAN_SLOTS]
                if pot_bans and len(pot_bans) < sample.n_actions:
                    self.active_bans = tuple(pot_bans)
                    slots = sample.history[-CYCLE_BAN_SLOTS:]
                    slots[:len(pot_bans)] = [action + 1 for action in pot_bans]
                    self.status = CycleStatus(True, False, 0)
            return self.status

        # Track unclaimed CardReward count on Kind.REWARD; preserve on Kind.CARD_REWARD; reset on other screens
        if g[G.KIND] == Kind.REWARD:
            self._prev_rew_card_count = count_unclaimed_reward_card_packs(frame, self._rew_card_keys)
        elif g[G.KIND] != Kind.CARD_REWARD:
            self._prev_rew_card_count = None

        self.key = key = state_key(sample)
        # Multi-card-reward peek-reopen (agy-1129-second-sweep Item 2): first time observing a distinct
        # CARD_REWARD screen after already seeing another pack is genuine epistemic progress (allowing
        # Look A -> Skip -> Look B -> Skip -> return to A), while skipping B still bans B immediately
        # and skipping A again with no newly seen pack re-bans A so exact loops stay strictly bounded.
        if g[G.KIND] == Kind.CARD_REWARD and not _env_disabled("SPIRE_DISABLE_CYCLEBAN_REOPEN_FIX"):
            if self.path:
                self._card_reward_openers.add(self.path[-1])
            if key not in self._seen_card_rewards:
                self._seen_card_rewards.add(key)
                if len(self._seen_card_rewards) >= 2:
                    for pk, pact in self._card_reward_openers:
                        pb = self.bans.get(pk)
                        if pb is not None and pact in pb:
                            pb.remove(pact)
        index = self.positions.get(key)
        capacity_hits = 0
        if index is not None:
            action = self.path[index][1]
            banned = self.bans.setdefault(key, [])
            if action not in banned:
                if len(banned) < CYCLE_BAN_SLOTS:
                    assert action < 32767, "cycle action index exceeds the int16 side record"
                    banned.append(action)
                else:
                    capacity_hits = 1
            for old_key, _ in self.path[index:]:
                del self.positions[old_key]
            del self.path[index:]

        banned = self.bans.get(key, [])
        assert all(0 <= action < sample.n_actions for action in banned)
        pot_bans = self._dominated_potion_discard_rows(frame) if self.mask_dominated_potion_discard else []
        if self.removal is not None and is_removal_prompt(frame) and self.mode == "free":
            row, cls = self.removal.choose(frame)
            if row not in banned:  # else: the rule's row closed a loop of this prompt, an ordinary prompt below
                merged = [action for action in (*banned, *pot_bans) if action != row]
                merged = list(dict.fromkeys(merged))[:CYCLE_BAN_SLOTS - 1]
                self.rule_row, self.rule_class = row, cls
                self.active_bans = tuple(merged)
                slots = sample.history[-CYCLE_BAN_SLOTS:]
                slots[0] = -(row + 1)
                slots[1:1 + len(merged)] = [action + 1 for action in merged]
                self.status = CycleStatus(bool(merged), False, capacity_hits, removal_rule=True)
                return self.status
        elif self.removal is not None and is_removal_prompt(frame):
            row, cls = self.removal.choose(frame)
            assert row not in banned, "the removal rule's row is cycle-banned"
            self.rule_row, self.rule_class = row, cls
            self.active_bans = tuple(a for a in range(sample.n_actions) if a != row)
            sample.history[-CYCLE_BAN_SLOTS] = -(row + 1)
            self.status = CycleStatus(capacity_hits=capacity_hits, removal_rule=True)
            return self.status
        # Priority: (1) commit_select CANCEL rows, (2) true cycle-loop bans, (3) extra_bans (e.g. ban-mode
        # plans), (4) reward relic-before-card bans (Kind.REWARD), (5) dominated DISCARD_POTION. Lower-priority
        # bans MUST NEVER evict higher-priority bans out of CYCLE_BAN_SLOTS or leave zero legal actions.
        core: list[int] = []
        if self.commit_select:
            core.extend(self._cancel_rows(frame))
        core.extend(a for a in banned if a not in core)
        core = core[:CYCLE_BAN_SLOTS]
        all_banned = bool(core) and len(core) == sample.n_actions
        extra_applied: list[int] = []
        extra_cap_hits = 0
        if extra_bans and not all_banned:
            cands = list(dict.fromkeys(
                int(a) for a in extra_bans if 0 <= int(a) < sample.n_actions and int(a) not in core
            ))
            if cands and len(core) + len(cands) < sample.n_actions:
                rem = max(0, CYCLE_BAN_SLOTS - len(core))
                extra_applied = cands[:rem]
                extra_cap_hits = len(cands) - len(extra_applied)
        merged = list(core) + extra_applied
        rew_applied: list[int] = []
        if self.mask_reward_relic_before_card and not all_banned:
            rew_bans = self._reward_relic_before_card_rows(frame, excluded=merged)
            rew_cands = [a for a in rew_bans if a not in merged]
            if rew_cands and len(merged) + len(rew_cands) < sample.n_actions:
                rem = max(0, CYCLE_BAN_SLOTS - len(merged))
                rew_applied = rew_cands[:rem]
                merged.extend(rew_applied)
        dom_macro_applied: list[int] = []
        if self.mask_dominated_macro_v1 and not all_banned and not _env_disabled("SPIRE_DISABLE_DOMINATED_MACRO_GUARDS"):
            dom_cands = [a for a in self._dominated_macro_v1_rows(frame, excluded=merged) if a not in merged]
            dom_cap = min(CYCLE_BAN_SLOTS, max(0, sample.n_actions - 1))
            if dom_cands and len(merged) < dom_cap:
                for a in dom_cands:
                    if a not in merged and len(merged) < dom_cap:
                        merged.append(a)
                        dom_macro_applied.append(a)
        pot_cap = min(CYCLE_BAN_SLOTS, max(0, sample.n_actions - 1))
        if pot_bans and len(merged) < pot_cap:
            for a in pot_bans:
                if a not in merged and len(merged) < pot_cap:
                    merged.append(a)
        has_cycle_or_pot = bool(core) or (len(merged) > len(core) + len(extra_applied))
        if merged and not all_banned:
            self.active_bans = tuple(merged)
            slots = sample.history[-CYCLE_BAN_SLOTS:]
            slots[:len(merged)] = [action + 1 for action in merged]
        if has_cycle_or_pot or capacity_hits:
            self.status = CycleStatus(
                has_cycle_or_pot and not all_banned,
                all_banned,
                capacity_hits,
                reward_relic_mask=bool(rew_applied) and not all_banned,
            )
        self.extra_bans_applied = tuple(extra_applied)
        self.extra_ban_capacity_hits = extra_cap_hits
        self.reward_relic_bans_applied = tuple(rew_applied)
        self.dominated_macro_bans_applied = tuple(dom_macro_applied)
        return self.status

    def record(self, frame: Frame, action: int) -> None:
        assert self.observed == (frame.episode_id, frame.step_id)
        assert 0 <= action < frame.n_actions
        assert action not in self.active_bans, "policy selected a cycle-banned action"
        if self._advances_architect_dialogue(frame, action):
            # TheArchitect.cs:336,344-357 advances CurrentLineIndex while retaining PROCEED.description;
            # host/SpireHost.Obs/Vocab/VocabExport.cs:82-85 folds every line to THE_ARCHITECT.dialogue.
            # A held potion adds DISCARD (Driver.Rooms/Potions.cs:109), making equal-looking lines policy
            # decisions. This is finite progress toward WinRun, not a cycle. Break the whole open path
            # so an ancestor cannot be banned across that hidden progress either.
            self.path.clear()
            self.positions.clear()
            self.key = None
        if self.key is not None:
            assert self.key not in self.positions
            self.positions[self.key] = len(self.path)
            self.path.append((self.key, action))
        self.observed = None

    def _cancel_rows(self, frame: Frame) -> list[int]:
        """CANCEL rows of an upgrade / enchant prompt (plus early CONFIRM on beneficial multi-select enchants)."""
        g = frame.gvals
        if g[G.KIND] != Kind.CARD_SELECT or g[G.KIND_SUB] not in COMMIT_SUBS:
            return []
        verbs = frame.actions[:, ActionCol.VERB]
        rows = [int(row) for row in np.flatnonzero(verbs == Verb.CANCEL)]
        assert len(rows) <= 1, "a card prompt has one CANCEL"
        # GnarledHammer (SHARP 3) / Kifuda (ADROIT 3): confirming early with SEL_COUNT < SEL_MAX
        # throws away free permanent enchantments.
        if (
            g[G.KIND_SUB] == CardSelectSub.DECK_ENCHANT
            and self._beneficial_enchants
            and int(g[G.SEL_MAX]) > 1
            and int(g[G.SEL_COUNT]) < int(g[G.SEL_MAX])
        ):
            is_beneficial = False
            if len(g) > int(G.SEL_ENCHANT_ID) and int(g[G.SEL_ENCHANT_ID]) in self._beneficial_enchants:
                is_beneficial = True
            else:
                cards = frame.table(Table.CARDS)
                if len(cards) > 0:
                    prev_mask = cards[:, CardCol.ZONE] == int(Zone.PREVIEW)
                    if bool(prev_mask.any()):
                        for eid in cards[prev_mask, CardCol.ENCHANT_ID]:
                            if int(eid) in self._beneficial_enchants:
                                is_beneficial = True
                                break
            if is_beneficial:
                confirm_rows = [int(row) for row in np.flatnonzero(verbs == Verb.CONFIRM_SELECTION)]
                if confirm_rows and len(rows) + len(confirm_rows) < frame.n_actions:
                    rows.extend(confirm_rows)
        return rows if len(rows) < frame.n_actions else []

    def _dominated_potion_discard_rows(self, frame: Frame) -> list[int]:
        """Strictly-dominated DISCARD_POTION rows when at least one non-discard action exists."""
        return dominated_potion_discard_rows(
            frame,
            self._pot_exempt_always,
            self._pot_exempt_rest,
            self._entropic_brew_id,
            exempt_combat=self._pot_exempt_combat,
            exempt_non_combat=self._pot_exempt_non_combat,
            exempt_non_combat_full=self._pot_exempt_non_combat_full,
        )

    def _dominated_macro_v1_rows(self, frame: Frame, *, excluded: Sequence[int] = ()) -> list[int]:
        """Tier-1 strictly-dominated macro rows: T1-1/T1-2/T1-3 CARD_REWARD_ALT, T1-4 MINIATURE_TENT, T1-5 POTION_BELT."""
        kind = int(frame.gvals[G.KIND])
        if kind == int(Kind.CARD_REWARD):
            return dominated_card_reward_alt_rows(
                frame,
                self._alt_skip_key,
                self._alt_sac_key,
                self._alt_reroll_key,
                self._prev_rew_card_count,
                excluded=excluded,
            )
        if kind == int(Kind.REST):
            return rest_miniature_tent_proceed_rows(
                frame,
                self._miniature_tent_id,
                self._free_rest_keys,
                excluded=excluded,
            )
        if kind == int(Kind.REWARD):
            return reward_potion_belt_rows(
                frame,
                self._potion_belt_id,
                self._rew_relic_key,
                self._rew_potion_key,
                excluded=excluded,
            )
        return []

    def _reward_relic_before_card_rows(self, frame: Frame, *, excluded: Sequence[int] = ()) -> list[int]:
        """Card-reward / gold-reward rows on Kind.REWARD when an unclaimed target relic can be claimed first."""
        return reward_relic_before_card_rows(
            frame,
            self._rew_target_relics,
            self._rew_card_keys,
            self._rew_relic_key,
            excluded=excluded,
            gold_relic_ids=self._rew_gold_relics,
            gold_reward_key=self._rew_gold_key,
            ectoplasm_id=self._ectoplasm_id,
        )

    def _advances_architect_dialogue(self, frame: Frame, action: int) -> bool:
        if (self._architect_event_id < 0
                or self._architect_dialogue_id < 0
                or frame.kind != Kind.EVENT
                or int(frame.gvals[G.EVENT_ID]) != self._architect_event_id):
            return False
        row = frame.actions[action]
        if row[ActionCol.VERB] != Verb.CHOOSE_OPTION or row[ActionCol.SRC_TABLE] != Table.OPTIONS:
            return False
        opts = frame.table(Table.OPTIONS)
        opt_row = int(row[ActionCol.SRC_ROW])
        if not (0 <= opt_row < len(opts)):
            return False
        option = opts[opt_row]
        return (int(option[OptionCol.KIND]) == int(OptionKind.EVENT_OPTION)
                and int(option[OptionCol.KEY_ID]) == self._architect_dialogue_id)
