"""Hard-case loss replay, mid-run loss-fork & rare-state won-fork training (Directives 4 & 2).

Raises the share of informative training games at high win rates by replaying a configured share
``p_hard`` of episodes from up to three sources:
* ``seed_replay`` (``hard_seed``): recently lost training seeds (prioritized level replay, bounded
  FIFO ring),
* ``midrun_fork`` (``hard_fork``): mid-run snapshots of recently lost games captured via ``CmdFork
  (MODE_RESAMPLE, FLAG_GAME | FLAG_DIE_WITH_PARENT)`` at macro / ``CARD_REWARD`` decision points,
  committed to a bounded bank ONLY when the parent episode ends in ``result == "loss"`` and
  replayed to ``TERMINAL`` via ``FLAG_GAME``,
* ``rare_fork`` (optional on ``midrun_fork`` / ``mixed``): mid-run snapshots of recently **won**
  normal games whose empirical item-rarity score (mean ``-log(prevalence_act(item))`` across held
  non-basic deck cards and owned relics in a per-act sliding window) ranks in the top
  ``rare_fork_top_frac`` of recent same-act normal snapshots, committed to a dedicated bounded bank
  and replayed to ``TERMINAL`` via ``FLAG_GAME``,
* ``mixed``: combines ``seed_replay``, ``midrun_fork``, and (optionally) ``rare_fork``.

Invariants:
* Default ``mode = "off"`` is a complete no-op (omitted from ``config_dict``, ``EpisodeRecord``,
  ``metrics.jsonl``, and ``train_state.json``). Default ``rare_fork_prob = 0.0`` omits all rare-fork
  config keys so existing configs stay bit-identical.
* Zero eval-panel seed leakage: any seed in ``exclude`` (``panel_seeds()``) is strictly rejected
  before entering the seed pool or either fork snapshot bank, and asserted absent on sampling.
* Zero hardcoded card, relic, mechanic, character, or enemy names.
* Normal-game outcome windows remain completely uncontaminated: ``normal`` vs ``hard_seed`` vs
  ``hard_fork`` vs ``rare_fork`` outcomes are tracked and reported separately.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import numpy as np

from .metrics import COUNTED
from .proto import Frame
from .schema import CardCol, G, ItemZone, Kind, RelicCol, Table, Zone

if TYPE_CHECKING:
    from .actor import EpisodeJob
    from .vocab import Catalog, Vocab

HARD_CASE_MODES = ("off", "seed_replay", "midrun_fork", "mixed")
EPISODE_SOURCES = ("normal", "hard_seed", "hard_fork", "rare_fork")

# Non-combat + combat screens permitted by C# SpireHost SearchExtension.CanForkAt with FLAG_GAME:
# strictly excludes Kind.CRYSTAL, Kind.REWARD, Kind.TREASURE, and Kind.EVENT (hidden pre-populated state).
# Kind.CARD_REWARD is further gated host-side and refused whenever another unopened CardReward remains in the room.
_FORK_SAFE_KINDS = frozenset((
    int(Kind.MAP),
    int(Kind.COMBAT),
    int(Kind.CARD_SELECT),
    int(Kind.CARD_REWARD),
    int(Kind.SHOP),
    int(Kind.REST),
    int(Kind.CONFIRM),
    int(Kind.BUNDLE),
))
_CARD_REWARD = int(Kind.CARD_REWARD)
_G_KIND = int(G.KIND)
_G_FLOOR = int(G.TOTAL_FLOOR)
_G_ACT = int(G.ACT_INDEX)
_G_ACTING_SEAT = int(G.ACTING_SEAT)
_G_IN_COMBAT = int(G.IN_COMBAT)
_C_ZONE = int(CardCol.ZONE)
_C_SEAT = int(CardCol.SEAT)
_C_CARD_ID = int(CardCol.CARD_ID)
_Z_DECK = int(Zone.DECK)
_COMBAT_CARD_ZONES = frozenset((
    int(Zone.HAND),
    int(Zone.DRAW),
    int(Zone.DISCARD),
    int(Zone.EXHAUST),
    int(Zone.PLAY),
))
_R_SEAT = int(RelicCol.SEAT)
_R_ZONE = int(RelicCol.ZONE)
_R_RELIC_ID = int(RelicCol.RELIC_ID)
_IZ_OWNED = int(ItemZone.OWNED)
# Generic catalog enum:CardRarity values excluded from deck-rarity scoring (zero hardcoded card names).
_EXCLUDED_CARD_RARITIES = frozenset(("Basic", "Curse", "Status"))


def _canon_seed(seed: str) -> str:
    """``SeedHelper.CanonicalizeSeed``: upper case, O -> 0, I -> 1, trimmed."""
    return seed.upper().replace("O", "0").replace("I", "1").strip()


# =========================================================================== configuration


@dataclass(frozen=True)
class HardCaseConfig:
    """Configuration for hard-case loss replay, mid-run loss-fork & rare-state won-fork (default OFF)."""

    mode: Literal["off", "seed_replay", "midrun_fork", "mixed"] = "off"
    p_hard: float = 0.0  # share of episodes drawn from hard-case pools/banks in [0.0, 1.0)
    p_fork: float = 0.5  # in "mixed" mode (when loss_fork_prob < 0): loss-fork share of (p_hard - rare_fork_prob)
    pool_size: int = 512  # max recently lost seeds per actor (FIFO ring; ~100 KB RAM)
    fork_bank_size: int = 4  # max committed parked mid-run loss-fork snapshots per actor (~5.5 MB COW each)
    max_pending_forks: int = 4  # max uncommitted parked candidate snapshots across an actor's envs
    max_replays: int = 3  # max replays per lost seed or mid-run snapshot before eviction
    max_age_updates: int = 3000  # expire entries older than N policy updates (0 = no expiry)
    fork_floor_min: int = 6  # min TOTAL_FLOOR for mid-run snapshot capture (inclusive)
    fork_floor_max: int = 30  # max TOTAL_FLOOR for mid-run snapshot capture (inclusive)
    fork_acts: tuple[int, ...] = ()  # 0-indexed acts allowed for snapshot capture (() = all acts)
    fork_on_card_reward: bool = True  # True: capture at CARD_REWARD only; False: any fork-safe screen
    max_snapshots_per_ep: int = 2  # max candidate snapshots captured per normal parent episode
    fork_min_floor_gap: int = 1  # minimum floor advance between snapshots in the same episode
    fork_fresh_rng: bool = True  # True: fresh MODE_RESAMPLE seed per replay; False: snapshot CRN seed
    free_plan_only: bool = False  # True: admit/capture only plan_id==0 episodes; force plan_id=0 on hard replays
    loss_fork_prob: float = -1.0  # optional explicit total-episode prob for hard_fork (< 0: derive via p_fork)
    rare_fork_prob: float = 0.0  # total-episode prob for rare won-game fork replays in [0.0, p_hard] (0.0 = OFF)
    rare_fork_top_frac: float = 0.0  # top fraction of recent same-act normal snapshots admitted on win (0.0 = OFF)
    rare_fork_bank_size: int = 4  # max committed parked rare-won fork snapshots per actor (~5.5 MB COW each)
    rare_fork_max_replays: int | None = None  # optional override for rare_fork max replays (None -> max_replays)
    rare_window: int = 500  # per-act sliding window of recent normal snapshots for prevalence & score quantile
    rare_min_samples: int = 20  # min per-act normal snapshots before rare-fork admission activates
    fork_actors: int = 0  # 0 = all actors fork-capable; >0 = only slots [0, fork_actors) use --search/forks, rest use plain host + seed_replay
    fork_actor_p_hard: float = -1.0  # optional explicit fork-replay prob on fork actors when fork_actors > 0 (<0 = auto min(0.70, p_fork_total/frac))
    host_config: str = ""  # optional --search host launch spec for midrun_fork / mixed
    socket_dir: str = "/tmp/spire-hc"
    accept_timeout: float = 30.0
    seed: int = 0
    # Optional floor filter & Act-3-Boss prioritization for Windows-native seed_replay (0 / False = off)
    seed_min_floor: int = 0
    seed_floor_priority: bool = False
    # Optional RLOO sibling variance reduction across replays of the same banked mid-run snapshot (0.0 = off)
    rloo_alpha: float = 0.0
    rloo_sibling_barrier: bool = False

    def __post_init__(self) -> None:
        assert self.mode in HARD_CASE_MODES, f"hard_case.mode {self.mode!r}: expected one of {HARD_CASE_MODES}"
        assert math.isfinite(self.p_hard) and 0.0 <= self.p_hard < 1.0, \
            f"hard_case.p_hard {self.p_hard}: must be in [0.0, 1.0)"
        if self.mode != "off":
            assert self.p_hard > 0.0, f"hard_case.mode={self.mode!r} requires 0.0 < p_hard < 1.0"
        assert math.isfinite(self.p_fork) and 0.0 <= self.p_fork <= 1.0, \
            f"hard_case.p_fork {self.p_fork}: must be in [0.0, 1.0]"
        assert math.isfinite(self.rare_fork_prob) and 0.0 <= self.rare_fork_prob <= 1.0, \
            f"hard_case.rare_fork_prob {self.rare_fork_prob}: must be in [0.0, 1.0]"
        assert math.isfinite(self.rare_fork_top_frac) and 0.0 <= self.rare_fork_top_frac <= 1.0, \
            f"hard_case.rare_fork_top_frac {self.rare_fork_top_frac}: must be in [0.0, 1.0]"
        assert (self.rare_fork_prob > 0.0) == (self.rare_fork_top_frac > 0.0), (
            f"hard_case.rare_fork_prob ({self.rare_fork_prob}) and rare_fork_top_frac "
            f"({self.rare_fork_top_frac}) must both be > 0 or both be 0"
        )
        if self.rare_fork_prob > 0.0:
            assert self.mode in ("midrun_fork", "mixed"), \
                f"hard_case.rare_fork_prob > 0 requires mode in ('midrun_fork', 'mixed'), got {self.mode!r}"
            assert self.rare_fork_prob <= self.p_hard + 1e-9, \
                f"hard_case.rare_fork_prob ({self.rare_fork_prob}) > p_hard ({self.p_hard})"
        assert math.isfinite(self.loss_fork_prob) and (self.loss_fork_prob == -1.0 or 0.0 <= self.loss_fork_prob <= 1.0), \
            f"hard_case.loss_fork_prob {self.loss_fork_prob}: must be -1.0 (unset) or in [0.0, 1.0]"
        if self.loss_fork_prob >= 0.0:
            assert self.mode in ("midrun_fork", "mixed"), \
                f"hard_case.loss_fork_prob >= 0 requires mode in ('midrun_fork', 'mixed'), got {self.mode!r}"
            assert self.loss_fork_prob + self.rare_fork_prob <= self.p_hard + 1e-9, (
                f"hard_case.loss_fork_prob ({self.loss_fork_prob}) + rare_fork_prob ({self.rare_fork_prob}) "
                f"> p_hard ({self.p_hard})"
            )
            if self.mode == "midrun_fork":
                assert abs(self.loss_fork_prob + self.rare_fork_prob - self.p_hard) <= 1e-9, (
                    f"hard_case.mode='midrun_fork' requires loss_fork_prob ({self.loss_fork_prob}) + "
                    f"rare_fork_prob ({self.rare_fork_prob}) == p_hard ({self.p_hard})"
                )
        for name, lo in (
            ("pool_size", 1),
            ("fork_bank_size", 1),
            ("max_pending_forks", 1),
            ("max_replays", 1),
            ("max_age_updates", 0),
            ("fork_floor_min", 0),
            ("max_snapshots_per_ep", 1),
            ("fork_min_floor_gap", 0),
            ("rare_fork_bank_size", 1),
            ("rare_window", 1),
            ("rare_min_samples", 1),
            ("fork_actors", 0),
        ):
            v = getattr(self, name)
            assert isinstance(v, int) and not isinstance(v, bool) and v >= lo, \
                f"hard_case.{name} {v!r}: must be int >= {lo}"
        assert math.isfinite(self.fork_actor_p_hard) and (
            self.fork_actor_p_hard == -1.0 or 0.0 < self.fork_actor_p_hard < 1.0
        ), f"hard_case.fork_actor_p_hard {self.fork_actor_p_hard}: must be -1.0 (auto) or in (0.0, 1.0)"
        if self.fork_actors > 0:
            assert self.mode in ("midrun_fork", "mixed"), \
                f"hard_case.fork_actors ({self.fork_actors}) requires mode in ('midrun_fork', 'mixed'), got {self.mode!r}"
        assert self.rare_min_samples <= self.rare_window, \
            f"hard_case.rare_min_samples ({self.rare_min_samples}) > rare_window ({self.rare_window})"
        if self.rare_fork_max_replays is not None:
            assert (isinstance(self.rare_fork_max_replays, int)
                    and not isinstance(self.rare_fork_max_replays, bool)
                    and self.rare_fork_max_replays >= 1), \
                f"hard_case.rare_fork_max_replays {self.rare_fork_max_replays!r}: must be int >= 1 or None"
        assert (isinstance(self.fork_floor_max, int) and not isinstance(self.fork_floor_max, bool)
                and self.fork_floor_max >= self.fork_floor_min), \
            f"hard_case.fork_floor_max ({self.fork_floor_max}) < fork_floor_min ({self.fork_floor_min})"
        for a in self.fork_acts:
            assert isinstance(a, int) and not isinstance(a, bool) and 0 <= a <= 3, \
                f"hard_case.fork_acts: invalid 0-indexed act {a!r}"
        assert isinstance(self.fork_on_card_reward, bool), f"hard_case.fork_on_card_reward {self.fork_on_card_reward!r}"
        assert isinstance(self.fork_fresh_rng, bool), f"hard_case.fork_fresh_rng {self.fork_fresh_rng!r}"
        assert isinstance(self.free_plan_only, bool), f"hard_case.free_plan_only {self.free_plan_only!r}"
        assert isinstance(self.host_config, str), f"hard_case.host_config {self.host_config!r}"
        assert isinstance(self.socket_dir, str) and len(self.socket_dir) >= 1, \
            f"hard_case.socket_dir {self.socket_dir!r}"
        assert math.isfinite(self.accept_timeout) and self.accept_timeout > 0.0, \
            f"hard_case.accept_timeout {self.accept_timeout}"
        assert isinstance(self.seed, int) and not isinstance(self.seed, bool), f"hard_case.seed {self.seed!r}"
        assert isinstance(self.seed_min_floor, int) and not isinstance(self.seed_min_floor, bool) and self.seed_min_floor >= 0, \
            f"hard_case.seed_min_floor {self.seed_min_floor!r}: must be int >= 0"
        assert math.isfinite(self.rloo_alpha) and 0.0 <= self.rloo_alpha <= 1.0, \
            f"hard_case.rloo_alpha {self.rloo_alpha}: must be in [0.0, 1.0]"
        assert isinstance(self.rloo_sibling_barrier, bool), \
            f"hard_case.rloo_sibling_barrier {self.rloo_sibling_barrier!r}: bool"
        assert isinstance(self.seed_floor_priority, bool), f"hard_case.seed_floor_priority {self.seed_floor_priority!r}"

    @property
    def on(self) -> bool:
        return self.mode != "off" and self.p_hard > 0.0

    @property
    def uses_seeds(self) -> bool:
        return self.on and self.mode in ("seed_replay", "mixed")

    @property
    def uses_forks(self) -> bool:
        return self.on and self.mode in ("midrun_fork", "mixed")

    @property
    def uses_rare_forks(self) -> bool:
        return self.uses_forks and self.rare_fork_prob > 0.0 and self.rare_fork_top_frac > 0.0

    @property
    def source_probs(self) -> tuple[float, float, float]:
        """Exact total-episode target probabilities ``(p_hard_seed, p_hard_fork, p_rare_fork)`` summing to ``p_hard``."""
        if not self.on:
            return (0.0, 0.0, 0.0)
        if self.mode == "seed_replay":
            return (self.p_hard, 0.0, 0.0)
        p_rare = self.rare_fork_prob if self.uses_rare_forks else 0.0
        rem = max(0.0, self.p_hard - p_rare)
        if self.mode == "midrun_fork":
            p_lf = self.loss_fork_prob if self.loss_fork_prob >= 0.0 else rem
            return (0.0, max(0.0, p_lf), p_rare)
        # mode == "mixed"
        if self.loss_fork_prob >= 0.0:
            p_lf = self.loss_fork_prob
            p_seed = max(0.0, rem - p_lf)
        else:
            p_lf = rem * self.p_fork
            p_seed = max(0.0, rem - p_lf)
        return (p_seed, p_lf, p_rare)

    def slot_count(self, n_envs: int) -> int:
        """Total hard-case child slots required per actor with ``n_envs`` root host envs."""
        if not self.uses_forks:
            return 0
        rare_cap = self.rare_fork_bank_size if self.uses_rare_forks else 0
        return self.max_pending_forks + self.fork_bank_size + rare_cap + int(n_envs)

    def for_actor(self, slot: int, n_actors: int) -> "HardCaseConfig":
        """Effective per-actor :class:`HardCaseConfig` when ``fork_actors`` splits fork vs plain actors.

        When ``fork_actors == 0`` or ``fork_actors >= n_actors`` (or forks are off), returns ``self``
        unchanged. Otherwise:
        * Slots ``0 .. fork_actors - 1`` become dedicated fork actors (``mode='midrun_fork'``, using
          ``host_config`` with ``--search``) that run normal games + fork replays only (no ``hard_seed``),
          with total fork replay probability ``fork_actor_p_hard`` (or ``min(0.70, (p_lf + p_rf) / frac)``).
        * Slots ``fork_actors .. n_actors - 1`` become plain actors (plain ``hosts.real_config`` without
          ``--search``) running ``mode='seed_replay'`` with ``p_hard = min(0.95, p_seed / (1 - frac))``
          (or ``mode='off'`` when ``p_seed == 0``).
        """
        from dataclasses import replace

        if not self.uses_forks or self.fork_actors <= 0 or self.fork_actors >= n_actors:
            return self
        assert 0 <= slot < n_actors, (slot, n_actors)
        k = self.fork_actors
        frac = k / float(n_actors)
        p_seed, p_lf, p_rf = self.source_probs
        p_f = p_lf + p_rf
        if slot < k:
            p_target = (
                self.fork_actor_p_hard
                if self.fork_actor_p_hard > 0.0
                else min(0.70, p_f / frac)
            )
            if p_f > 0.0:
                p_lf_eff = p_target * (p_lf / p_f)
                p_rf_eff = p_target * (p_rf / p_f)
            else:
                p_lf_eff, p_rf_eff = p_target, 0.0
            # Keep exact sum p_lf_eff + p_rf_eff == p_target for HardCaseConfig.__post_init__
            p_lf_eff = max(0.0, p_target - p_rf_eff)
            return replace(
                self,
                mode="midrun_fork",
                p_hard=p_target,
                loss_fork_prob=p_lf_eff,
                rare_fork_prob=p_rf_eff,
                rare_fork_top_frac=self.rare_fork_top_frac if p_rf_eff > 0.0 else 0.0,
                fork_actors=0,
                fork_actor_p_hard=-1.0,
            )
        if p_seed <= 0.0:
            return HardCaseConfig()
        p_plain = min(0.95, p_seed / (1.0 - frac))
        return replace(
            self,
            mode="seed_replay",
            p_hard=p_plain,
            p_fork=0.0,
            loss_fork_prob=-1.0,
            rare_fork_prob=0.0,
            rare_fork_top_frac=0.0,
            rare_fork_max_replays=None,
            fork_actors=0,
            fork_actor_p_hard=-1.0,
            host_config="",
        )


# =========================================================================== mid-run trigger & rarity tracker


def is_midrun_fork_candidate(frame: Frame, cfg: HardCaseConfig) -> bool:
    """True iff ``frame`` is an eligible mid-run snapshot point under ``cfg`` and C# ``CanForkAt``."""
    g = frame.gvals
    floor = int(g[_G_FLOOR])
    if floor < cfg.fork_floor_min or floor > cfg.fork_floor_max:
        return False
    if cfg.fork_acts and int(g[_G_ACT]) not in cfg.fork_acts:
        return False
    kind = int(g[_G_KIND])
    if cfg.fork_on_card_reward:
        return kind == _CARD_REWARD and int(g[_G_IN_COMBAT]) == 0
    return kind in _FORK_SAFE_KINDS


def non_basic_card_ids_from_catalog(vocab: "Vocab", catalog: "Catalog | None") -> frozenset[int] | None:
    """Card vocab ids (>= 2) whose catalog ``rarity`` is not Basic/Curse/Status (zero hardcoded names).

    Returns ``None`` when ``catalog`` is absent or has no ``card`` entries (caller accepts all card ids >= 2).
    """
    del vocab
    if catalog is None or "card" not in catalog.entries:
        return None
    allowed: set[int] = set()
    for cid in catalog.entries["card"]:
        if cid < 2:
            continue
        rec = catalog.entry("card", cid, 0)
        if not rec:
            continue
        rarity = str(rec.get("rarity") or "")
        if rarity not in _EXCLUDED_CARD_RARITIES:
            allowed.add(int(cid))
    return frozenset(allowed)


def extract_snapshot_items(
    frame: Frame,
    non_basic_cards: frozenset[int] | None,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Extract ``(act, sorted_unique_non_basic_card_ids, sorted_unique_owned_relic_ids)`` from ``frame``.

    Reads ``Zone.DECK`` rows from ``Table.CARDS`` (falling back to combat piles only when ``IN_COMBAT != 0``
    and ``Zone.DECK`` is omitted) and ``ItemZone.OWNED`` rows from ``Table.RELICS`` for the acting seat.
    """
    g = frame.gvals
    act = int(g[_G_ACT])
    acting_seat = int(g[_G_ACTING_SEAT])

    card_ids: set[int] = set()
    cards = frame.table(Table.CARDS)
    if len(cards):
        zones = cards[:, _C_ZONE]
        seat_ok = (cards[:, _C_SEAT] == acting_seat) if acting_seat >= 0 else np.ones(len(cards), dtype=bool)
        deck_mask = (zones == _Z_DECK) & seat_ok
        if deck_mask.any():
            sel = cards[deck_mask, _C_CARD_ID]
        elif int(g[_G_IN_COMBAT]) != 0:
            combat_mask = np.isin(zones, tuple(_COMBAT_CARD_ZONES)) & seat_ok
            sel = cards[combat_mask, _C_CARD_ID]
        else:
            sel = ()
        for raw_cid in sel:
            cid = int(raw_cid)
            if cid >= 2 and (non_basic_cards is None or cid in non_basic_cards):
                card_ids.add(cid)

    relic_ids: set[int] = set()
    relics = frame.table(Table.RELICS)
    if len(relics):
        r_mask = relics[:, _R_ZONE] == _IZ_OWNED
        if acting_seat >= 0:
            r_mask = r_mask & (relics[:, _R_SEAT] == acting_seat)
        for raw_rid in relics[r_mask, _R_RELIC_ID]:
            rid = int(raw_rid)
            if rid >= 2:
                relic_ids.add(rid)

    return act, tuple(sorted(card_ids)), tuple(sorted(relic_ids))


@dataclass
class _ActRarityState:
    window: deque[tuple[frozenset[int], frozenset[int]]] = field(default_factory=deque)
    card_counts: dict[int, int] = field(default_factory=dict)
    relic_counts: dict[int, int] = field(default_factory=dict)
    scores: deque[float] = field(default_factory=deque)


class RarityTracker:
    """Per-act sliding-window item prevalence & rarity-score quantile tracker (Directive 2).

    For each 0-indexed act independently, tracks the last ``window`` normal-episode snapshots of
    ``(non_basic_card_ids, owned_relic_ids)``. Each held item's empirical holding rate uses Laplace
    smoothing ``(count + 1) / (n + 2)``, and a snapshot's rarity score is the mean of
    ``-log(prevalence_act(item))`` across all held non-basic cards and owned relics. Once at least
    ``min_samples`` normal snapshots have been observed in an act, snapshots at or above the
    ``(1 - top_frac)`` quantile (strictly above the window minimum to prevent all-equal ties)
    qualify as rare.
    """

    def __init__(self, *, window: int = 500, top_frac: float = 0.2, min_samples: int = 20) -> None:
        assert isinstance(window, int) and not isinstance(window, bool) and window >= 1, window
        assert math.isfinite(top_frac) and 0.0 < top_frac <= 1.0, top_frac
        assert isinstance(min_samples, int) and not isinstance(min_samples, bool) and 1 <= min_samples <= window, \
            (min_samples, window)
        self.window = window
        self.top_frac = float(top_frac)
        self.min_samples = min_samples
        self._acts: dict[int, _ActRarityState] = {}

    def act_count(self, act: int) -> int:
        st = self._acts.get(int(act))
        return 0 if st is None else len(st.window)

    def prevalence(self, act: int, *, card_id: int | None = None, relic_id: int | None = None) -> float:
        """Laplace-smoothed holding rate ``(count + 1) / (n + 2)`` in ``act``."""
        st = self._acts.get(int(act))
        n = 0 if st is None else len(st.window)
        if card_id is not None:
            cnt = 0 if st is None else st.card_counts.get(int(card_id), 0)
        elif relic_id is not None:
            cnt = 0 if st is None else st.relic_counts.get(int(relic_id), 0)
        else:
            raise ValueError("specify card_id or relic_id")
        return (cnt + 1.0) / (n + 2.0)

    def score(
        self,
        act: int,
        non_basic_cards: Sequence[int] | frozenset[int],
        relics: Sequence[int] | frozenset[int],
    ) -> float:
        """Compute mean ``-log(prevalence_act(item))`` against current window without mutating state."""
        cset = frozenset(int(c) for c in non_basic_cards if int(c) >= 2)
        rset = frozenset(int(r) for r in relics if int(r) >= 2)
        total_items = len(cset) + len(rset)
        if total_items == 0:
            return 0.0
        st = self._acts.get(int(act))
        n = 0 if st is None else len(st.window)
        denom = n + 2.0
        cc = st.card_counts if st is not None else {}
        rc = st.relic_counts if st is not None else {}
        acc = 0.0
        for cid in cset:
            acc -= math.log((cc.get(cid, 0) + 1.0) / denom)
        for rid in rset:
            acc -= math.log((rc.get(rid, 0) + 1.0) / denom)
        return acc / total_items

    def threshold(self, act: int) -> float | None:
        """Current ``(1 - top_frac)`` quantile of recent rarity scores in ``act``, or None before warmup."""
        st = self._acts.get(int(act))
        if st is None or len(st.scores) < self.min_samples:
            return None
        if self.top_frac >= 1.0:
            return float(min(st.scores))
        arr = np.fromiter(st.scores, dtype=np.float64, count=len(st.scores))
        return float(np.quantile(arr, 1.0 - self.top_frac))

    def score_and_record(
        self,
        act: int,
        non_basic_cards: Sequence[int] | frozenset[int],
        relics: Sequence[int] | frozenset[int],
    ) -> tuple[float, bool]:
        """Score snapshot against prior same-act history, check top-``top_frac``, and record into window."""
        sc, _thr, is_rare = self.score_and_record_with_threshold(act, non_basic_cards, relics)
        return sc, is_rare

    def score_and_record_with_threshold(
        self,
        act: int,
        non_basic_cards: Sequence[int] | frozenset[int],
        relics: Sequence[int] | frozenset[int],
    ) -> tuple[float, float | None, bool]:
        """Same as :meth:`score_and_record`, also returning the active quantile threshold (None in warmup)."""
        act_i = int(act)
        cset = frozenset(int(c) for c in non_basic_cards if int(c) >= 2)
        rset = frozenset(int(r) for r in relics if int(r) >= 2)
        total_items = len(cset) + len(rset)
        st = self._acts.get(act_i)
        if st is None:
            st = _ActRarityState()
            self._acts[act_i] = st

        if total_items == 0:
            return 0.0, self.threshold(act_i), False

        n = len(st.window)
        denom = n + 2.0
        cc = st.card_counts
        rc = st.relic_counts
        acc = 0.0
        for cid in cset:
            acc -= math.log((cc.get(cid, 0) + 1.0) / denom)
        for rid in rset:
            acc -= math.log((rc.get(rid, 0) + 1.0) / denom)
        sc = acc / total_items

        thr: float | None = None
        is_rare = False
        if len(st.scores) >= self.min_samples:
            if self.top_frac >= 1.0:
                thr = float(min(st.scores))
                is_rare = True
            else:
                arr = np.fromiter(st.scores, dtype=np.float64, count=len(st.scores))
                thr = float(np.quantile(arr, 1.0 - self.top_frac))
                min_sc = float(arr.min())
                is_rare = (sc >= thr) and (sc > min_sc)

        if len(st.window) >= self.window:
            old_c, old_r = st.window.popleft()
            for cid in old_c:
                v = cc[cid] - 1
                if v <= 0:
                    del cc[cid]
                else:
                    cc[cid] = v
            for rid in old_r:
                v = rc[rid] - 1
                if v <= 0:
                    del rc[rid]
                else:
                    rc[rid] = v
        st.window.append((cset, rset))
        for cid in cset:
            cc[cid] = cc.get(cid, 0) + 1
        for rid in rset:
            rc[rid] = rc.get(rid, 0) + 1

        if len(st.scores) >= self.window:
            st.scores.popleft()
        st.scores.append(sc)
        return sc, thr, is_rare


# =========================================================================== lost-seed pool


@dataclass
class LossSeedEntry:
    """One recently lost training seed held in :class:`LossSeedPool`."""

    job: Any  # EpisodeJob
    seed: str  # canonicalized 12-character seed
    added_version: int
    replays: int = 0
    floor: int = 0


class LossSeedPool:
    """Bounded FIFO ring of recently lost training seeds with max-replay, age expiry, and panel guard."""

    def __init__(self, cfg: HardCaseConfig, *, exclude: frozenset[str] = frozenset()) -> None:
        self.cfg = cfg
        self.exclude: frozenset[str] = frozenset(_canon_seed(s) for s in exclude if s)
        self._entries: deque[LossSeedEntry] = deque()
        self._seeds: set[str] = set()
        # Interval counters (drained via take_counters)
        self.added: int = 0
        self.replays_started: int = 0
        self.evicted_max_replays: int = 0
        self.evicted_stale: int = 0
        self.evicted_capacity: int = 0
        self.excluded_blocked: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, job: "EpisodeJob", *, version: int, floor: int = 0) -> bool:
        """Record a lost normal-game seed. Rejects empty seeds, duplicates, low-floor losses, and excluded panel seeds."""
        raw_seed = getattr(job, "seed", None)
        if not raw_seed:
            return False
        if self.cfg.seed_min_floor > 0 and int(floor) < self.cfg.seed_min_floor:
            return False
        s = _canon_seed(raw_seed)
        if s in self.exclude:
            self.excluded_blocked += 1
            return False
        if s in self._seeds:
            return False
        while len(self._entries) >= self.cfg.pool_size:
            old = self._entries.popleft()
            self._seeds.discard(old.seed)
            self.evicted_capacity += 1
        self._entries.append(LossSeedEntry(job=job, seed=s, added_version=int(version), replays=0, floor=max(0, int(floor))))
        self._seeds.add(s)
        self.added += 1
        return True

    def prune_stale(self, current_version: int) -> int:
        """Evict entries older than ``cfg.max_age_updates`` policy updates. Returns number evicted."""
        max_age = self.cfg.max_age_updates
        if max_age <= 0 or not self._entries:
            return 0
        cv = int(current_version)
        evicted = 0
        kept: deque[LossSeedEntry] = deque()
        for e in self._entries:
            if cv - e.added_version > max_age:
                self._seeds.discard(e.seed)
                evicted += 1
            else:
                kept.append(e)
        if evicted:
            self._entries = kept
            self.evicted_stale += evicted
        return evicted

    def sample(self, rng: np.random.Generator, *, current_version: int) -> "EpisodeJob | None":
        """Sample a lost seed for replay, incrementing replay count and evicting once exhausted."""
        self.prune_stale(current_version)
        n = len(self._entries)
        if n == 0:
            return None
        if self.cfg.seed_floor_priority and n > 1:
            weights = np.fromiter(((max(1, e.floor) / 46.0) ** 2 for e in self._entries), dtype=np.float64, count=n)
            w_sum = float(weights.sum())
            if w_sum > 0.0:
                idx = int(rng.choice(n, p=weights / w_sum))
            else:
                idx = int(rng.integers(n))
        else:
            idx = int(rng.integers(n))
        entry = self._entries[idx]
        assert entry.seed not in self.exclude, f"eval-panel seed {entry.seed!r} leaked into LossSeedPool"
        entry.replays += 1
        self.replays_started += 1
        if entry.replays >= self.cfg.max_replays:
            del self._entries[idx]
            self._seeds.discard(entry.seed)
            self.evicted_max_replays += 1
        return entry.job

    def take_counters(self) -> dict[str, int]:
        out = {
            "added": self.added,
            "replays_started": self.replays_started,
            "evicted_max_replays": self.evicted_max_replays,
            "evicted_stale": self.evicted_stale,
            "evicted_capacity": self.evicted_capacity,
            "excluded_blocked": self.excluded_blocked,
        }
        self.added = self.replays_started = 0
        self.evicted_max_replays = self.evicted_stale = self.evicted_capacity = self.excluded_blocked = 0
        return out


# =========================================================================== mid-run fork snapshot bank


@dataclass
class ForkBankEntry:
    """Bookkeeping for one committed parked mid-run snapshot slot in :class:`ForkSnapshotBank`."""

    slot_idx: int
    seed: str  # canonicalized parent game seed ("" if host-drawn)
    fork_floor: int
    added_version: int
    seq: int
    replays: int = 0
    forking: bool = False  # True while a nested CmdFork is in flight on this parked process


class ForkSnapshotBank:
    """Bounded bank of committed parked mid-run fork snapshot slots (strict RAM ceiling per actor)."""

    def __init__(
        self,
        cfg: HardCaseConfig,
        *,
        exclude: frozenset[str] = frozenset(),
        max_size: int | None = None,
        max_replays: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.max_size: int = cfg.fork_bank_size if max_size is None else int(max_size)
        assert self.max_size >= 1, self.max_size
        self.max_replays: int = cfg.max_replays if max_replays is None else int(max_replays)
        assert self.max_replays >= 1, self.max_replays
        self.exclude: frozenset[str] = frozenset(_canon_seed(s) for s in exclude if s)
        self._entries: list[ForkBankEntry] = []
        self._seq: int = 0
        # Interval counters
        self.committed: int = 0
        self.replays_started: int = 0
        self.evicted_max_replays: int = 0
        self.evicted_stale: int = 0
        self.evicted_capacity: int = 0
        self.excluded_blocked: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def available_count(self) -> int:
        return sum(1 for e in self._entries if not e.forking)

    def commit(
        self,
        slot_idx: int,
        *,
        fork_floor: int,
        added_version: int,
        seed: str | None = None,
    ) -> tuple[bool, list[int]]:
        """Commit parked snapshot ``slot_idx`` into the bank.

        Returns ``(accepted, evicted_slot_indices)``. If ``seed`` is in ``exclude``, returns
        ``(False, [slot_idx])`` so the caller immediately drops the parked child.
        """
        canon = _canon_seed(seed) if seed else ""
        if canon and canon in self.exclude:
            self.excluded_blocked += 1
            return False, [int(slot_idx)]
        self._seq += 1
        self._entries.append(ForkBankEntry(
            slot_idx=int(slot_idx),
            seed=canon,
            fork_floor=int(fork_floor),
            added_version=int(added_version),
            seq=self._seq,
        ))
        self.committed += 1
        evicted: list[int] = []
        while len(self._entries) > self.max_size:
            # Prefer evicting oldest non-forking entry (most replays tie-break); skip active forking slots.
            candidates = [i for i, e in enumerate(self._entries) if not e.forking]
            if not candidates:
                break
            victim_i = min(candidates, key=lambda i: (-self._entries[i].replays, self._entries[i].seq))
            evicted.append(self._entries.pop(victim_i).slot_idx)
            self.evicted_capacity += 1
        return True, evicted

    def prune_stale(self, current_version: int) -> list[int]:
        """Evict non-forking snapshots older than ``cfg.max_age_updates`` policy updates."""
        max_age = self.cfg.max_age_updates
        if max_age <= 0 or not self._entries:
            return []
        cv = int(current_version)
        evicted: list[int] = []
        kept: list[ForkBankEntry] = []
        for e in self._entries:
            if not e.forking and (cv - e.added_version > max_age):
                evicted.append(e.slot_idx)
            else:
                kept.append(e)
        if evicted:
            self._entries = kept
            self.evicted_stale += len(evicted)
        return evicted

    def sample(
        self,
        rng: np.random.Generator,
        *,
        current_version: int,
    ) -> tuple[ForkBankEntry | None, bool, list[int]]:
        """Sample an available snapshot for replay.

        Returns ``(entry, is_final_replay, stale_evicted_slots)``. On the final replay
        (``entry.replays >= cfg.max_replays``), the entry is removed from the bank so the caller
        can promote the parked process directly into an active replay without an extra ``fork()``.
        """
        stale = self.prune_stale(current_version)
        avail = [i for i, e in enumerate(self._entries) if not e.forking]
        if not avail:
            return None, False, stale
        if self.cfg.rloo_alpha > 0.0 and len(avail) > 1:
            # Cluster sibling replays of the same snapshot together so they land in the same learner batch for RLOO.
            pick_i = min(avail, key=lambda i: (-self._entries[i].replays, self._entries[i].seq))
        else:
            pick_i = avail[int(rng.integers(len(avail)))]
        entry = self._entries[pick_i]
        assert not entry.seed or entry.seed not in self.exclude, \
            f"eval-panel seed {entry.seed!r} leaked into ForkSnapshotBank"
        entry.replays += 1
        self.replays_started += 1
        is_final = entry.replays >= self.max_replays
        if is_final:
            self._entries.pop(pick_i)
            self.evicted_max_replays += 1
        return entry, is_final, stale

    def get(self, slot_idx: int) -> ForkBankEntry | None:
        s = int(slot_idx)
        for e in self._entries:
            if e.slot_idx == s:
                return e
        return None

    def set_forking(self, slot_idx: int, value: bool) -> None:
        e = self.get(slot_idx)
        if e is not None:
            e.forking = value

    def remove(self, slot_idx: int) -> bool:
        s = int(slot_idx)
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.slot_idx != s]
        return len(self._entries) < before

    def drain_all(self) -> list[int]:
        slots = [e.slot_idx for e in self._entries]
        self._entries.clear()
        return slots

    def take_counters(self) -> dict[str, int]:
        out = {
            "committed": self.committed,
            "replays_started": self.replays_started,
            "evicted_max_replays": self.evicted_max_replays,
            "evicted_stale": self.evicted_stale,
            "evicted_capacity": self.evicted_capacity,
            "excluded_blocked": self.excluded_blocked,
        }
        self.committed = self.replays_started = 0
        self.evicted_max_replays = self.evicted_stale = self.evicted_capacity = self.excluded_blocked = 0
        return out


# =========================================================================== telemetry (actor & supervisor)


def _wr(wins: int, losses: int) -> float | None:
    tot = wins + losses
    return round(wins / tot, 4) if tot > 0 else None


@dataclass
class HardCaseStats:
    """Actor-side per-interval telemetry accumulator for hard-case replay, loss-fork & rare-fork."""

    normal_wins: int = 0
    normal_losses: int = 0
    hard_seed_wins: int = 0
    hard_seed_losses: int = 0
    hard_fork_wins: int = 0
    hard_fork_losses: int = 0
    hard_fork_floor_sum: int = 0
    hard_fork_finished: int = 0
    rare_fork_wins: int = 0
    rare_fork_losses: int = 0
    rare_fork_floor_sum: int = 0
    rare_fork_finished: int = 0
    snapshots_captured: int = 0
    snapshots_discarded: int = 0
    fork_failures: int = 0
    decisions_normal: int = 0
    decisions_hard_seed: int = 0
    decisions_hard_fork: int = 0
    decisions_rare_fork: int = 0
    rare_score_sum: float = 0.0
    rare_score_n: int = 0
    rare_threshold_sum: float = 0.0
    rare_threshold_n: int = 0

    def record_episode(self, ep_source: str, result: str, *, fork_floor: int = -1) -> None:
        if result not in COUNTED:
            return
        win = result == "win"
        if ep_source == "hard_seed":
            if win:
                self.hard_seed_wins += 1
            else:
                self.hard_seed_losses += 1
        elif ep_source == "hard_fork":
            if win:
                self.hard_fork_wins += 1
            else:
                self.hard_fork_losses += 1
            if fork_floor >= 0:
                self.hard_fork_floor_sum += int(fork_floor)
                self.hard_fork_finished += 1
        elif ep_source == "rare_fork":
            if win:
                self.rare_fork_wins += 1
            else:
                self.rare_fork_losses += 1
            if fork_floor >= 0:
                self.rare_fork_floor_sum += int(fork_floor)
                self.rare_fork_finished += 1
        else:
            if win:
                self.normal_wins += 1
            else:
                self.normal_losses += 1

    def record_decisions(self, ep_source: str, count: int = 1) -> None:
        if ep_source == "hard_seed":
            self.decisions_hard_seed += count
        elif ep_source == "hard_fork":
            self.decisions_hard_fork += count
        elif ep_source == "rare_fork":
            self.decisions_rare_fork += count
        else:
            self.decisions_normal += count

    def record_rarity(self, score: float, threshold: float | None) -> None:
        self.rare_score_sum += float(score)
        self.rare_score_n += 1
        if threshold is not None:
            self.rare_threshold_sum += float(threshold)
            self.rare_threshold_n += 1

    def take(
        self,
        *,
        seed_pool: LossSeedPool | None,
        fork_bank: ForkSnapshotBank | None,
        rare_fork_bank: ForkSnapshotBank | None = None,
        pending_forks: int = 0,
    ) -> dict[str, Any]:
        sc = seed_pool.take_counters() if seed_pool is not None else {}
        fc = fork_bank.take_counters() if fork_bank is not None else {}
        rc = rare_fork_bank.take_counters() if rare_fork_bank is not None else {}
        seed_replays = sc.get("replays_started", 0)
        fork_replays = fc.get("replays_started", 0)
        rare_replays = rc.get("replays_started", 0)
        out: dict[str, Any] = {
            "normal_wins": self.normal_wins,
            "normal_losses": self.normal_losses,
            "normal_wr": _wr(self.normal_wins, self.normal_losses),
            "hard_seed_wins": self.hard_seed_wins,
            "hard_seed_losses": self.hard_seed_losses,
            "hard_seed_wr": _wr(self.hard_seed_wins, self.hard_seed_losses),
            "hard_fork_wins": self.hard_fork_wins,
            "hard_fork_losses": self.hard_fork_losses,
            "hard_fork_wr": _wr(self.hard_fork_wins, self.hard_fork_losses),
            "hard_fork_floor_sum": self.hard_fork_floor_sum,
            "hard_fork_finished": self.hard_fork_finished,
            "rare_fork_wins": self.rare_fork_wins,
            "rare_fork_losses": self.rare_fork_losses,
            "rare_fork_wr": _wr(self.rare_fork_wins, self.rare_fork_losses),
            "rare_fork_floor_sum": self.rare_fork_floor_sum,
            "rare_fork_finished": self.rare_fork_finished,
            "pool_size": len(seed_pool) if seed_pool is not None else 0,
            "fork_bank_size": len(fork_bank) if fork_bank is not None else 0,
            "rare_fork_bank_size": len(rare_fork_bank) if rare_fork_bank is not None else 0,
            "pending_forks": int(pending_forks),
            "replays_started": seed_replays + fork_replays + rare_replays,
            "seed_replays_started": seed_replays,
            "fork_replays_started": fork_replays,
            "rare_fork_replays_started": rare_replays,
            "evicted_max_replays": (
                sc.get("evicted_max_replays", 0) + fc.get("evicted_max_replays", 0) + rc.get("evicted_max_replays", 0)
            ),
            "evicted_stale": (
                sc.get("evicted_stale", 0) + fc.get("evicted_stale", 0) + rc.get("evicted_stale", 0)
            ),
            "evicted_capacity": (
                sc.get("evicted_capacity", 0) + fc.get("evicted_capacity", 0) + rc.get("evicted_capacity", 0)
            ),
            "excluded_blocked": (
                sc.get("excluded_blocked", 0) + fc.get("excluded_blocked", 0) + rc.get("excluded_blocked", 0)
            ),
            "snapshots_captured": self.snapshots_captured,
            "snapshots_committed": fc.get("committed", 0),
            "rare_snapshots_committed": rc.get("committed", 0),
            "snapshots_discarded": self.snapshots_discarded,
            "fork_failures": self.fork_failures,
            "decisions_normal": self.decisions_normal,
            "decisions_hard_seed": self.decisions_hard_seed,
            "decisions_hard_fork": self.decisions_hard_fork,
            "decisions_rare_fork": self.decisions_rare_fork,
            "rare_score_sum": self.rare_score_sum,
            "rare_score_n": self.rare_score_n,
            "rare_score_mean": round(self.rare_score_sum / self.rare_score_n, 4) if self.rare_score_n else None,
            "rare_threshold_sum": self.rare_threshold_sum,
            "rare_threshold_n": self.rare_threshold_n,
            "rare_threshold_mean": (
                round(self.rare_threshold_sum / self.rare_threshold_n, 4) if self.rare_threshold_n else None
            ),
        }
        self.normal_wins = self.normal_losses = 0
        self.hard_seed_wins = self.hard_seed_losses = 0
        self.hard_fork_wins = self.hard_fork_losses = 0
        self.hard_fork_floor_sum = self.hard_fork_finished = 0
        self.rare_fork_wins = self.rare_fork_losses = 0
        self.rare_fork_floor_sum = self.rare_fork_finished = 0
        self.snapshots_captured = self.snapshots_discarded = self.fork_failures = 0
        self.decisions_normal = self.decisions_hard_seed = self.decisions_hard_fork = self.decisions_rare_fork = 0
        self.rare_score_sum = self.rare_threshold_sum = 0.0
        self.rare_score_n = self.rare_threshold_n = 0
        return out


_HC_SUM_KEYS = (
    "replays_started",
    "seed_replays_started",
    "fork_replays_started",
    "rare_fork_replays_started",
    "evicted_max_replays",
    "evicted_stale",
    "evicted_capacity",
    "excluded_blocked",
    "snapshots_captured",
    "snapshots_committed",
    "rare_snapshots_committed",
    "snapshots_discarded",
    "fork_failures",
    "decisions_normal",
    "decisions_hard_seed",
    "decisions_hard_fork",
    "decisions_rare_fork",
)
_HC_EP_KEYS = (
    "normal_wins",
    "normal_losses",
    "hard_seed_wins",
    "hard_seed_losses",
    "hard_fork_wins",
    "hard_fork_losses",
    "hard_fork_floor_sum",
    "hard_fork_finished",
    "rare_fork_wins",
    "rare_fork_losses",
    "rare_fork_floor_sum",
    "rare_fork_finished",
)
_HC_RARE_FLOAT_KEYS = ("rare_score_sum", "rare_threshold_sum")
_HC_RARE_COUNT_KEYS = ("rare_score_n", "rare_threshold_n")


class HardCaseAggregator:
    """Supervisor-side interval + cumulative hard-case telemetry aggregator.

    Episode outcomes (``normal`` / ``hard_seed`` / ``hard_fork`` / ``rare_fork`` wins & losses) are
    counted directly from the supervisor's episode stream (matching ``episodes.jsonl`` 1-to-1 and
    keeping ``OutcomeTracker`` strictly normal-only), while pool/bank sizes, evictions, snapshot
    counts, rarity score/threshold means, and per-source decision counts are folded from actor reports.
    """

    def __init__(self, saved_totals: Mapping[str, Any] | None = None) -> None:
        self.totals: dict[str, int] = dict.fromkeys((*_HC_EP_KEYS, *_HC_SUM_KEYS, *_HC_RARE_COUNT_KEYS), 0)
        self.float_totals: dict[str, float] = dict.fromkeys(_HC_RARE_FLOAT_KEYS, 0.0)
        if saved_totals:
            for k in self.totals:
                if k in saved_totals:
                    self.totals[k] = int(saved_totals[k])
            for k in self.float_totals:
                if k in saved_totals:
                    self.float_totals[k] = float(saved_totals[k])
        self._iv_ep: dict[str, int] = dict.fromkeys(_HC_EP_KEYS, 0)

    def add_episode(self, ep_source: str, result: str, *, fork_floor: int = -1) -> None:
        if result not in COUNTED:
            return
        win = result == "win"
        if ep_source == "hard_seed":
            k = "hard_seed_wins" if win else "hard_seed_losses"
        elif ep_source == "hard_fork":
            k = "hard_fork_wins" if win else "hard_fork_losses"
            if fork_floor >= 0:
                self._iv_ep["hard_fork_floor_sum"] += int(fork_floor)
                self._iv_ep["hard_fork_finished"] += 1
                self.totals["hard_fork_floor_sum"] += int(fork_floor)
                self.totals["hard_fork_finished"] += 1
        elif ep_source == "rare_fork":
            k = "rare_fork_wins" if win else "rare_fork_losses"
            if fork_floor >= 0:
                self._iv_ep["rare_fork_floor_sum"] += int(fork_floor)
                self._iv_ep["rare_fork_finished"] += 1
                self.totals["rare_fork_floor_sum"] += int(fork_floor)
                self.totals["rare_fork_finished"] += 1
        else:
            k = "normal_wins" if win else "normal_losses"
        self._iv_ep[k] += 1
        self.totals[k] += 1

    def emit(self, reps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Drain interval counters, fold actor ``hard_case`` reports, and return metrics block."""
        iv_ep = self._iv_ep
        self._iv_ep = dict.fromkeys(_HC_EP_KEYS, 0)

        iv_sum: dict[str, int] = dict.fromkeys(_HC_SUM_KEYS, 0)
        iv_rcnt: dict[str, int] = dict.fromkeys(_HC_RARE_COUNT_KEYS, 0)
        iv_rflt: dict[str, float] = dict.fromkeys(_HC_RARE_FLOAT_KEYS, 0.0)
        latest: dict[int, Mapping[str, Any]] = {}
        for r in reps:
            hc = r.get("hard_case")
            if not hc:
                continue
            slot = int(r.get("slot", 0))
            latest[slot] = hc
            for k in _HC_SUM_KEYS:
                v = int(hc.get(k, 0))
                iv_sum[k] += v
                self.totals[k] += v
            for k in _HC_RARE_COUNT_KEYS:
                v = int(hc.get(k, 0))
                iv_rcnt[k] += v
                self.totals[k] += v
            for k in _HC_RARE_FLOAT_KEYS:
                fv = float(hc.get(k, 0.0))
                iv_rflt[k] += fv
                self.float_totals[k] += fv

        pool_size = sum(int(hc.get("pool_size", 0)) for hc in latest.values())
        fork_bank_size = sum(int(hc.get("fork_bank_size", 0)) for hc in latest.values())
        rare_fork_bank_size = sum(int(hc.get("rare_fork_bank_size", 0)) for hc in latest.values())
        pending_forks = sum(int(hc.get("pending_forks", 0)) for hc in latest.values())

        t = self.totals
        ft = self.float_totals
        iv_f_n = iv_ep["hard_fork_finished"]
        tot_f_n = t["hard_fork_finished"]
        iv_rf_n = iv_ep["rare_fork_finished"]
        tot_rf_n = t["rare_fork_finished"]
        return {
            "normal_wins": iv_ep["normal_wins"],
            "normal_losses": iv_ep["normal_losses"],
            "normal_wr": _wr(iv_ep["normal_wins"], iv_ep["normal_losses"]),
            "hard_seed_wins": iv_ep["hard_seed_wins"],
            "hard_seed_losses": iv_ep["hard_seed_losses"],
            "hard_seed_wr": _wr(iv_ep["hard_seed_wins"], iv_ep["hard_seed_losses"]),
            "hard_fork_wins": iv_ep["hard_fork_wins"],
            "hard_fork_losses": iv_ep["hard_fork_losses"],
            "hard_fork_wr": _wr(iv_ep["hard_fork_wins"], iv_ep["hard_fork_losses"]),
            "hard_fork_floor_mean": round(iv_ep["hard_fork_floor_sum"] / iv_f_n, 2) if iv_f_n else None,
            "rare_fork_wins": iv_ep["rare_fork_wins"],
            "rare_fork_losses": iv_ep["rare_fork_losses"],
            "rare_fork_wr": _wr(iv_ep["rare_fork_wins"], iv_ep["rare_fork_losses"]),
            "rare_fork_floor_mean": round(iv_ep["rare_fork_floor_sum"] / iv_rf_n, 2) if iv_rf_n else None,
            "pool_size": pool_size,
            "fork_bank_size": fork_bank_size,
            "rare_fork_bank_size": rare_fork_bank_size,
            "pending_forks": pending_forks,
            "rare_score_mean": (
                round(iv_rflt["rare_score_sum"] / iv_rcnt["rare_score_n"], 4) if iv_rcnt["rare_score_n"] else None
            ),
            "rare_threshold_mean": (
                round(iv_rflt["rare_threshold_sum"] / iv_rcnt["rare_threshold_n"], 4)
                if iv_rcnt["rare_threshold_n"] else None
            ),
            **iv_sum,
            "totals": {
                "normal_wins": t["normal_wins"],
                "normal_losses": t["normal_losses"],
                "normal_wr": _wr(t["normal_wins"], t["normal_losses"]),
                "hard_seed_wins": t["hard_seed_wins"],
                "hard_seed_losses": t["hard_seed_losses"],
                "hard_seed_wr": _wr(t["hard_seed_wins"], t["hard_seed_losses"]),
                "hard_fork_wins": t["hard_fork_wins"],
                "hard_fork_losses": t["hard_fork_losses"],
                "hard_fork_wr": _wr(t["hard_fork_wins"], t["hard_fork_losses"]),
                "hard_fork_floor_mean": round(t["hard_fork_floor_sum"] / tot_f_n, 2) if tot_f_n else None,
                "rare_fork_wins": t["rare_fork_wins"],
                "rare_fork_losses": t["rare_fork_losses"],
                "rare_fork_wr": _wr(t["rare_fork_wins"], t["rare_fork_losses"]),
                "rare_fork_floor_mean": round(t["rare_fork_floor_sum"] / tot_rf_n, 2) if tot_rf_n else None,
                "rare_score_mean": (
                    round(ft["rare_score_sum"] / t["rare_score_n"], 4) if t["rare_score_n"] else None
                ),
                "rare_threshold_mean": (
                    round(ft["rare_threshold_sum"] / t["rare_threshold_n"], 4) if t["rare_threshold_n"] else None
                ),
                **{k: t[k] for k in _HC_SUM_KEYS},
            },
        }

    def state_dict(self) -> dict[str, int | float]:
        return {**self.totals, **self.float_totals}
