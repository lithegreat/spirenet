"""Six frozen single-character networks as co-op players / teachers, routed by the character of a seat.

Each specialist only ever learned to rank the actions of its own seat, so its logits are comparable within a seat and
not across seats:

* acting (:class:`SeatSpecialistPolicy`): the rows of all seats compete on their within-seat probability, END_TURN
  rows scaled by ``END_TURN_SCALE`` so that a seat that is done does not end the turn before its partner has played,
  and UNDO_END_TURN (co-op only, never seen by a specialist) taken only when nothing else is legal;
* distillation (:func:`seat_kl`, ``Learner._seat_distil_step``): only the choice within one seat is taught; the
  student's choice *between* seats gets no gradient.

All specialists must read the same tokenizer input as the run; only the token buckets (padding) and the removal rule
(an action mask, not an input) may differ.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from .model import ModelConfig, SpireNet
from .schema import ActionCol, Verb
from .tokenize import Ent

if TYPE_CHECKING:
    from .actor import PolicyOut
    from .tokenize import Sample, Tokenizer
    from .vocab import Catalog

ROLES = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
END_TURN_SCALE = 0.35
UNDO_LOG_SCALE = -50.0
MAX_SEATS = 4
# run vocab hash -> older vocabs of which it is an append-only extension (every id unchanged, checked with
# spire.vocab_migration.assert_append_only_vocab). v0.115.0 (vocab 5) appends 3 entries to v0.114.0 (vocab 4).
APPEND_ONLY_ANCESTORS = {-730061003: (-2099757099,)}
_NOT_INPUT_KEYS = ("token_buckets", "removal_rule", "removal_ratings", "rules_mode")


def within_seat_log_probs(logits: Tensor, action_seat: Tensor) -> Tensor:
    """Log-probabilities of (B, A) ``logits`` normalised over each seat's finite rows; other rows ``-inf``."""
    out = torch.full_like(logits, float("-inf"))
    finite = torch.isfinite(logits)
    for s in range(MAX_SEATS):
        rows = finite & (action_seat == s)
        lse = logits.masked_fill(~rows, float("-inf")).logsumexp(-1, keepdim=True)
        out = torch.where(rows, logits - lse, out)
    return out


def action_column(batch: Mapping[str, Tensor], slot: int) -> Tensor:
    """(B, A) raw column ``slot`` of the ACTION rows of a collated batch (0 at padded actions)."""
    B, T = batch["tok_mask"].shape
    A = batch["act_mask"].shape[1]
    a0 = B * T + batch["kid_mask"].shape[0] + batch["var_mask"].shape[0]
    row = batch["dest"].long() - a0
    is_action = (batch["types"] == int(Ent.ACTION)) & (row >= 0) & (row < B * A)
    flat = torch.zeros(B * A + 1, dtype=torch.long, device=row.device)
    flat = flat.scatter(0, torch.where(is_action, row, B * A), batch["raw"][:, slot].long())
    return flat[:-1].view(B, A)


def seat_kl(student_logits: Tensor, teacher_logits: Tensor, action_seat: Tensor, action_verb: Tensor,
            seat: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Per row: KL(teacher || student) over the legal actions of ``seat`` (B,), both renormalised within that seat;
    whether the row has a choice to teach (>= 2 such actions); whether the arg-max actions agree. UNDO_END_TURN is
    left out: single-player teachers never saw it."""
    rows = (torch.isfinite(student_logits) & torch.isfinite(teacher_logits) & (action_seat == seat[:, None])
            & (action_verb != int(Verb.UNDO_END_TURN)))
    valid = rows.sum(-1) >= 2
    neg = torch.finfo(torch.float32).min
    ls = student_logits.float().masked_fill(~rows, neg).log_softmax(-1)
    lt = teacher_logits.float().masked_fill(~rows, neg).log_softmax(-1)
    kl = torch.where(rows, lt.exp() * (lt - ls), 0.0).sum(-1)
    return torch.where(valid, kl, 0.0), valid, torch.where(rows, ls, neg).argmax(-1) == lt.argmax(-1)


class SeatSpecialistPolicy:
    """Greedy acting policy of the six specialists (``spire.actor.Policy``). Each network only sees the frames
    that seat its character, so a 2-seat frame costs at most two forwards instead of six."""

    needs_samples = True

    def __init__(self, nets: Mapping[int, SpireNet], tok: Tokenizer, *, version: int = 0, max_graphs: int = 48) -> None:
        from .actor import TorchPolicy
        self.version = version
        self.policies = {cid: TorchPolicy(net, tok, mode="greedy", use_graphs=True, max_graphs=max_graphs)
                         for cid, net in nets.items()}
        self._seat_slot = tok.layout.slot(Ent.ACTION, ActionCol.SEAT)
        self._verb_slot = tok.layout.slot(Ent.ACTION, ActionCol.VERB)

    def refresh(self) -> bool:
        return False

    def launch(self, samples: Sequence[Sample], n_actions: np.ndarray, rng: Any = None,
               greedy_rows: Any = None) -> tuple[Sequence[Sample], np.ndarray, list[tuple[int, np.ndarray, Any]]]:
        chars = np.stack([s.cond[2:2 + MAX_SEATS] for s in samples])
        parts = []
        for cid, policy in self.policies.items():
            idx = np.flatnonzero((chars == cid).any(1))
            if len(idx):
                parts.append((cid, idx, policy.launch([samples[i] for i in idx], n_actions[idx])))
        return samples, chars, parts

    def done(self, handle: Any) -> bool:
        return all(self.policies[cid].done(h) for cid, _, h in handle[2])

    def finish(self, handle: Any) -> PolicyOut:
        from .actor import PolicyOut
        samples, chars, parts = handle
        n = len(samples)
        width = max(s.counts[3] for s in samples)
        logits = torch.full((n, width), float("-inf"))
        seat = torch.zeros((n, width), dtype=torch.long)
        verb = torch.zeros((n, width), dtype=torch.long)
        for i, s in enumerate(samples):
            rows = s.raw[s.types == int(Ent.ACTION)]
            seat[i, :len(rows)] = torch.from_numpy(rows[:, self._seat_slot].astype(np.int64))
            verb[i, :len(rows)] = torch.from_numpy(rows[:, self._verb_slot].astype(np.int64))
        action_char = torch.from_numpy(chars.astype(np.int64)).gather(1, seat)
        value = np.zeros(n, np.float32)
        gpu_ns = wait_ns = 0
        for cid, idx, h in parts:
            out = self.policies[cid].finish(h)
            assert out.logits is not None
            gpu_ns, wait_ns = gpu_ns + out.gpu_ns, wait_ns + out.wait_ns
            theirs = torch.full((len(idx), width), float("-inf"))
            w = min(width, out.logits.shape[1])
            theirs[:, :w] = torch.from_numpy(out.logits[:, :w])
            logits[idx] = torch.where(action_char[idx] == cid, theirs, logits[idx])
            value[idx] += out.value * (chars[idx] == cid).sum(1)
        logits = within_seat_log_probs(logits, seat)
        logits = torch.where(verb == int(Verb.END_TURN), logits + math.log(END_TURN_SCALE), logits)
        logits = torch.where(verb == int(Verb.UNDO_END_TURN), logits + UNDO_LOG_SCALE, logits)
        best = logits.max(-1)
        return PolicyOut(best.indices.numpy(), best.values.numpy(), value / np.maximum((chars > 0).sum(1), 1), None,
                         0, gpu_ns, wait_ns, logits.numpy())


def _specialist_files(directory: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for role in ROLES:
        found = sorted(p for p in directory.glob("*.pt") if p.name.upper().startswith(role))
        assert len(found) == 1, f"{directory}: need exactly one {role}*.pt, found {[p.name for p in found]}"
        out[role] = found[0]
    return out


def _fed(tokenizer: dict[str, Any], vocab_hash: int, catalog_hash: int, seat_symmetry: bool) -> dict[str, Any]:
    """:func:`spire.kickstart.input_config` without the keys that change padding or masks but no input value."""
    from .kickstart import input_config
    neutral = dict(tokenizer, removal_rule=False, removal_ratings="", rules_mode="mask")
    cfg = input_config(neutral, vocab_hash, catalog_hash, seat_symmetry)
    cfg["tokenizer"] = {k: v for k, v in cfg["tokenizer"].items() if k not in _NOT_INPUT_KEYS}
    return cfg


def load_seat_specialists(directory: str | Path, tok: Tokenizer, catalog: Catalog | None, student: ModelConfig
                          ) -> tuple[dict[int, SpireNet], str]:
    """The six frozen EMA networks of ``directory`` (``<ROLE>*.pt``) by character id, on the CPU, and one sha256."""
    from .kickstart import file_sha256
    run = _fed(asdict(tok.config), tok.layout.vocab_hash, 0 if catalog is None else catalog.hash,
               student.seat_symmetry)
    digest = hashlib.sha256()
    nets: dict[int, SpireNet] = {}
    for role, path in _specialist_files(Path(directory)).items():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        extra = ck["extra"]
        mcfg = ModelConfig(**extra["model_config"])
        theirs = _fed(extra["tokenizer"], extra["vocab_hash"], extra["catalog_hash"], mcfg.seat_symmetry)
        if extra["vocab_hash"] in APPEND_ONLY_ANCESTORS.get(tok.layout.vocab_hash, ()):
            # same ids and row counts (strict load below); the run's catalog only carries the newer card numbers
            theirs.update(vocab_hash=run["vocab_hash"], catalog_hash=run["catalog_hash"])
        assert theirs == run, f"{path.name} reads other inputs than the run: {theirs} != {run}"
        with torch.random.fork_rng(devices=[]):  # the (overwritten) initialisation draws nothing of the run's
            net = SpireNet(tok.layout, mcfg, catalog)
        net.load_state_dict(ck["ema"])
        nets[tok.vocab.id("character", role)] = net.eval().requires_grad_(False)
        digest.update(file_sha256(path).encode())
    return nets, digest.hexdigest()
