"""Strict one-time lossless migration adding zero-init Public Inputs v2 (``tokenizer.public_inputs_v2 = True``,
``model.public_inputs_v2 = True``, ``CONTRACT_INPUT_1129.md``).

All existing online weights, EMA weights, AdamW steps/moments, counters, ``ret_moments``, and RNG states stay
bit-for-bit exact; the new ``public_inputs_v2.*`` parameters start with deterministic init and exact zero
output projections (0.0 forward diff on every non-correction frame at Step 0, 1.0x Step-1 gradients) and
fresh zero Adam moments (step 0). Works identically for both 4M (non-StructuredObs / no Mechs) and 19M
(StructuredObs + RelicMech / ClassMech / TacticalMech) checkpoints, with or without forecast, calc,
route_summary, critic, HL-Gauss, plans, or random_ban_input.

Usage::

    python -B -m spire.migrate_public_inputs_v2 --src <in.pt> --dst <out.pt> --vocab <vocab.json> --catalog <catalog.json>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from .model import ModelConfig, SpireNet, model_config_dict

PREFIX = "public_inputs_v2."


def public_inputs_v2_added_keys(net: SpireNet) -> tuple[str, ...]:
    """Ordered ``public_inputs_v2.*`` parameter keys of ``net``."""
    assert net.config.public_inputs_v2 and net.public_inputs_v2 is not None, \
        "target net must have model.public_inputs_v2 = True"
    return tuple(k for k in net.state_dict() if k.startswith(PREFIX))


def migrate_public_inputs_v2_weights(state: Mapping[str, Tensor], net: SpireNet) -> dict[str, Tensor]:
    """Copy every pre-public_inputs_v2 weight bit-for-bit and append deterministic zero-init ``public_inputs_v2.*``."""
    assert net.config.public_inputs_v2 and net.public_inputs_v2 is not None, \
        "public_inputs_v2 migration requires model.public_inputs_v2 = True"
    expected = net.state_dict()
    added = set(public_inputs_v2_added_keys(net))
    assert added, "public_inputs_v2 module has no parameters"
    assert set(state) == set(expected) - added, (
        f"source keys mismatch: missing={sorted((set(expected) - added) - set(state))[:5]}, "
        f"extra={sorted(set(state) - (set(expected) - added))[:5]}"
    )
    out: dict[str, Tensor] = {}
    for k, v in state.items():
        assert v.shape == expected[k].shape and v.dtype == expected[k].dtype, (k, v.shape, expected[k].shape)
        out[k] = v.detach().clone()
    for k in expected:
        if k in added:
            out[k] = expected[k].detach().cpu().clone()
    for rel_name in net.public_inputs_v2.zero_init_param_names:
        zk = PREFIX + rel_name
        assert zk in out and torch.count_nonzero(out[zk]) == 0, zk
    return {k: out[k] for k in expected}


def migrate_public_inputs_v2_optimizer(
    saved: dict[str, Any], net: SpireNet, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    """Preserve every old AdamW step & moment across all base parameter groups; zero moments & step 0 for
    the dedicated ``public_inputs_v2`` param group(s) (or inline if the live optimizer did not split them)."""
    assert net.config.public_inputs_v2 and net.public_inputs_v2 is not None, \
        "public_inputs_v2 optimizer migration requires model.public_inputs_v2 = True"
    assert not optimizer.state, "public_inputs_v2 migration must precede optimizer updates"
    added_names = set(public_inputs_v2_added_keys(net))
    names = {id(p): name for name, p in net.named_parameters()}
    current = optimizer.state_dict()
    base_pairs = [
        (new, live)
        for new, live in zip(current["param_groups"], optimizer.param_groups)
        if not live.get("public_inputs_v2")
    ]
    pv2_pairs = [
        (new, live)
        for new, live in zip(current["param_groups"], optimizer.param_groups)
        if live.get("public_inputs_v2")
    ]
    assert len(saved["param_groups"]) == len(base_pairs), (
        f"migration cannot change existing optimizer base groups: "
        f"saved={len(saved['param_groups'])} base={len(base_pairs)}"
    )
    remap: dict[int, tuple[int, str, torch.nn.Parameter, bool]] = {}
    added: list[tuple[int, torch.nn.Parameter, bool]] = []
    groups = []
    for old, (new, live) in zip(saved["param_groups"], base_pairs):
        existing = []
        amsgrad = bool(old["amsgrad"])
        for after_id, param in zip(new["params"], live["params"]):
            nm = names[id(param)]
            if nm in added_names:
                added.append((after_id, param, amsgrad))
            else:
                existing.append((after_id, nm, param, amsgrad))
        assert len(old["params"]) == len(existing), (
            f"existing param count changed: old={len(old['params'])} existing={len(existing)}"
        )
        for before_id, target in zip(old["params"], existing):
            assert before_id not in remap, "duplicate optimizer parameter ID"
            remap[before_id] = target
        groups.append({**old, "params": new["params"]})

    ref_old = saved["param_groups"][0]
    ref_amsgrad = bool(ref_old["amsgrad"])
    for new, live in pv2_pairs:
        for after_id, param in zip(new["params"], live["params"]):
            nm = names[id(param)]
            assert nm in added_names, f"non-public_inputs_v2 param {nm} in public_inputs_v2 optimizer group"
            added.append((after_id, param, ref_amsgrad))
        lr_mult = float(new.get("lr_mult", 1.0))
        g_entry = {
            **ref_old,
            **{k: copy.deepcopy(v) for k, v in new.items() if k in ("weight_decay", "lr_mult", "public_inputs_v2")},
            "lr": float(ref_old["lr"] * lr_mult),
            "params": new["params"],
        }
        groups.append(g_entry)

    assert len(added) == len(added_names), f"expected {len(added_names)} added params, found {len(added)}"
    assert set(saved["state"]) <= set(remap), "optimizer state references an unknown parameter"
    state: dict[int, dict[str, Tensor]] = {}
    step_ref: Tensor | None = None
    for before_id, entry in saved["state"].items():
        after_id, nm, param, _ = remap[before_id]
        for k, v in entry.items():
            assert k == "step" or v.shape == param.shape, f"{nm}.{k}: Adam state shape mismatch"
        state[after_id] = {k: v.detach().clone() for k, v in entry.items()}
        step_ref = entry["step"]
    if step_ref is not None:
        for new_id, new_param, new_amsgrad in added:
            keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if new_amsgrad else ("exp_avg", "exp_avg_sq")
            state[new_id] = {
                "step": torch.zeros_like(step_ref),
                **{k: torch.zeros(new_param.shape, dtype=new_param.dtype) for k in keys},
            }
    return {"state": state, "param_groups": groups}


def repartition_public_inputs_v2_optimizer(
    saved: dict[str, Any], net: nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    """Remap an already-migrated ``public_inputs_v2`` checkpoint's AdamW state into ``optimizer``'s live
    ``param_groups`` (e.g. moving ``public_inputs_v2.*`` out of shared trunk groups into dedicated
    ``public_inputs_v2`` groups) while preserving every parameter's exact AdamW state bit-for-bit."""
    from .plan_migration import PLAN_PARAM_KEYS

    no_decay: set[int] = set()
    no_decay_critic: set[int] = set()
    for mod in net.modules():
        if isinstance(mod, (nn.Embedding, nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
            ids = {id(p) for p in mod.parameters(recurse=False)}
            no_decay.update(ids)
            no_decay_critic.update(ids)
        elif getattr(mod, "char_experts", 0) > 0:
            no_decay.add(id(mod.exp_b1))
            no_decay.add(id(mod.exp_b2))

    old_groups = saved["param_groups"]
    has_critic = any(bool(g.get("critic")) for g in old_groups)
    has_plan = any(bool(g.get("plan")) for g in old_groups)
    has_pv2 = any(bool(g.get("public_inputs_v2")) for g in old_groups)
    has_fm = any(bool(g.get("fool_mech")) for g in old_groups)
    has_cm = any(bool(g.get("crystal_mech")) for g in old_groups)
    has_cdm = any(bool(g.get("class_deck_mech")) for g in old_groups)
    has_v22 = any(bool(g.get("v22_shared")) for g in old_groups)
    has_cc = any(bool(g.get("coop_control")) for g in old_groups)
    has_rc = any(bool(g.get("role_control")) for g in old_groups)
    plan_set = set(PLAN_PARAM_KEYS)
    req_params = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    _v22_core_prefixes = (
        "calc5_inputs.",
        "calc6_inputs.",
        "combat_tactical_v2.",
        "pile_forecast_v1.",
        "macro_obs_v1.",
        "crystal_mech_v2.",
    )
    _rc_prefixes = (
        "necro_control_v1.",
        "necro_control_v2.",
        "silent_control_v1.",
        "silent_control_v2.",
    )

    if len(old_groups) == 1:
        derived_groups = [[n for n, _ in req_params]]
    elif has_critic:
        t_dec, t_oth, c_dec, c_oth, p_dec, p_oth, f_dec, f_oth, m_dec, m_oth, d_dec, d_oth, v_dec, v_oth, cc_dec, cc_oth, rc_dec, rc_oth = (
            [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
        )
        for n, p in req_params:
            nd = p.ndim < 2 or id(p) in no_decay_critic
            if n.startswith("critic."):
                (c_oth if nd else c_dec).append(n)
            elif has_pv2 and n.startswith(PREFIX):
                (p_oth if nd else p_dec).append(n)
            elif has_fm and n.startswith("fool_mech."):
                (f_oth if nd else f_dec).append(n)
            elif has_cm and n.startswith("crystal_mech."):
                (m_oth if nd else m_dec).append(n)
            elif has_cdm and n.startswith("class_deck_mech."):
                (d_oth if nd else d_dec).append(n)
            elif has_cc and n.startswith(("coop_control_v1.", "coop_control_v2.")):
                (cc_oth if nd else cc_dec).append(n)
            elif has_v22 and (n.startswith(_v22_core_prefixes) or (not has_cc and n.startswith(("coop_control_v1.", "coop_control_v2.")))):
                (v_oth if nd else v_dec).append(n)
            elif has_rc and n.startswith(_rc_prefixes):
                (rc_oth if nd else rc_dec).append(n)
            else:
                (t_oth if nd else t_dec).append(n)
        derived_groups = [
            g for g in (t_dec, t_oth, c_dec, c_oth, p_dec, p_oth, f_dec, f_oth, m_dec, m_oth, d_dec, d_oth, v_dec, v_oth, cc_dec, cc_oth, rc_dec, rc_oth) if g
        ]
    else:
        dec, oth, pln, p_dec, p_oth, f_dec, f_oth, m_dec, m_oth, d_dec, d_oth, v_dec, v_oth, cc_dec, cc_oth, rc_dec, rc_oth = (
            [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
        )
        for n, p in req_params:
            nd = p.ndim < 2 or id(p) in no_decay
            if has_pv2 and n.startswith(PREFIX):
                (p_oth if nd else p_dec).append(n)
            elif has_fm and n.startswith("fool_mech."):
                (f_oth if nd else f_dec).append(n)
            elif has_cm and n.startswith("crystal_mech."):
                (m_oth if nd else m_dec).append(n)
            elif has_cdm and n.startswith("class_deck_mech."):
                (d_oth if nd else d_dec).append(n)
            elif has_cc and n.startswith(("coop_control_v1.", "coop_control_v2.")):
                (cc_oth if nd else cc_dec).append(n)
            elif has_v22 and (n.startswith(_v22_core_prefixes) or (not has_cc and n.startswith(("coop_control_v1.", "coop_control_v2.")))):
                (v_oth if nd else v_dec).append(n)
            elif has_rc and n.startswith(_rc_prefixes):
                (rc_oth if nd else rc_dec).append(n)
            elif has_plan and n in plan_set:
                pln.append(n)
            else:
                (oth if nd else dec).append(n)
        derived_groups = [
            g for g in (dec, oth, pln, p_dec, p_oth, f_dec, f_oth, m_dec, m_oth, d_dec, d_oth, v_dec, v_oth, cc_dec, cc_oth, rc_dec, rc_oth) if g
        ]

    assert len(derived_groups) == len(old_groups), (
        f"repartition_public_inputs_v2_optimizer group count mismatch: derived={len(derived_groups)} saved={len(old_groups)}"
    )
    for gi, (dg, og) in enumerate(zip(derived_groups, old_groups)):
        assert len(dg) == len(og["params"]), (
            f"repartition_public_inputs_v2_optimizer group[{gi}] len mismatch: derived={len(dg)} saved={len(og['params'])}"
        )

    old_names = [n for grp in derived_groups for n in grp]
    old_ids = [pid for g in old_groups for pid in g["params"]]
    old_name_to_id = dict(zip(old_names, old_ids))
    saved_state = saved.get("state", {})
    param_by_name = dict(req_params)
    for nm, pid in old_name_to_id.items():
        entry = saved_state.get(pid)
        if entry is None:
            continue
        shape = param_by_name[nm].shape
        for bk in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if bk in entry:
                assert entry[bk].shape == shape, f"{nm}.{bk}: shape mismatch {entry[bk].shape} != {shape}"

    names_by_id = {id(p): n for n, p in req_params}
    live_sd = optimizer.state_dict()
    ref_old = old_groups[0]
    new_groups: list[dict[str, Any]] = []
    new_state: dict[int, dict[str, Any]] = {}
    new_id = 0
    for live_g_obj, live_g_sd in zip(optimizer.param_groups, live_sd["param_groups"]):
        g_ids: list[int] = []
        for p in live_g_obj["params"]:
            nm = names_by_id[id(p)]
            g_ids.append(new_id)
            old_id = old_name_to_id.get(nm)
            if old_id is not None and old_id in saved_state:
                new_state[new_id] = {
                    k: (v.detach().clone() if isinstance(v, Tensor) else copy.deepcopy(v))
                    for k, v in saved_state[old_id].items()
                }
            new_id += 1
        g_copy = {**ref_old, **{k: copy.deepcopy(v) for k, v in live_g_sd.items() if k != "params"}}
        g_copy["params"] = g_ids
        new_groups.append(g_copy)
    return {"state": new_state, "param_groups": new_groups}


def migrate_checkpoint(
    src: Path, dst: Path, *, vocab_path: Path | None = None, catalog_path: Path | None = None,
    overwrite: bool = False, lr_mult: float = 1.0,
) -> dict[str, Any]:
    """Migrate a full or slim ``spire.train`` checkpoint on CPU to ``public_inputs_v2 = True`` (exact 0.0 forward diff)."""
    from .evalpanel import load_catalog
    from .learner import _param_groups
    from .tokenize import Tokenizer, TokenizerConfig
    from .train import build
    from .vocab import Vocab, make_synthetic_vocab

    assert math.isfinite(lr_mult) and lr_mult > 0.0, f"lr_mult {lr_mult}: must be finite > 0"
    assert overwrite or not dst.exists(), f"{dst} already exists; migration never overwrites without --overwrite"
    ck = torch.load(src, map_location="cpu", weights_only=True)
    assert ck["format"] == 1
    extra = dict(ck["extra"])
    before_m = build(ModelConfig, extra["model_config"])
    before_t = build(TokenizerConfig, extra["tokenizer"])
    assert not before_m.public_inputs_v2, "source checkpoint already has model.public_inputs_v2 = True"
    assert not before_t.public_inputs_v2, "source checkpoint already has tokenizer.public_inputs_v2 = True"
    after_m = replace(before_m, public_inputs_v2=True)
    after_t = replace(before_t, public_inputs_v2=True)

    vocab_src = str(vocab_path) if vocab_path is not None else str(extra.get("vocab", "synthetic"))
    vocab = Vocab(make_synthetic_vocab()) if vocab_src == "synthetic" else Vocab.load(vocab_src)
    if "vocab_hash" in extra:
        assert int(vocab.hash) == int(extra["vocab_hash"]), (
            f"source vocabulary hash mismatch: {vocab.hash} != {extra['vocab_hash']}"
        )
    catalog_src = str(catalog_path) if catalog_path is not None else str(extra.get("catalog", ""))
    catalog = load_catalog(catalog_src, vocab) if catalog_src else None
    if "catalog_hash" in extra:
        got_ch = 0 if catalog is None else int(catalog.hash)
        assert got_ch == int(extra["catalog_hash"]), (
            f"source catalog hash mismatch: {got_ch} != {extra['catalog_hash']}"
        )

    tok = Tokenizer(vocab, after_t, native=False)
    net = SpireNet(tok.layout, after_m, catalog)
    migrated = {k: migrate_public_inputs_v2_weights(ck[k], net) for k in ("model", "ema") if k in ck and ck[k] is not None}
    assert migrated, "source checkpoint has neither 'model' nor 'ema' weights"
    out = {**ck, **migrated}
    if ck.get("optimizer") is not None:
        saved_pg = ck["optimizer"]["param_groups"]
        saved_fm_g = next((g for g in saved_pg if g.get("fool_mech")), None)
        fm_lr_mult = (
            float(saved_fm_g.get("lr_mult", ck["config"].get("fool_mech_lr_mult", 1.0)))
            if saved_fm_g is not None
            else 1.0
        )
        saved_cm_g = next((g for g in saved_pg if g.get("crystal_mech")), None)
        cm_lr_mult = (
            float(saved_cm_g.get("lr_mult", ck["config"].get("crystal_mech_lr_mult", 1.0)))
            if saved_cm_g is not None
            else 1.0
        )
        saved_cdm_g = next((g for g in saved_pg if g.get("class_deck_mech")), None)
        cdm_lr_mult = (
            float(saved_cdm_g.get("lr_mult", ck["config"].get("class_deck_mech_lr_mult", 1.0)))
            if saved_cdm_g is not None
            else 1.0
        )
        if after_m.critic is not None:
            from .critic import optimizer_groups
            crit_lr = float(ck["config"].get("critic", {}).get("lr", 3e-4))
            pg = optimizer_groups(
                net, float(ck["config"]["weight_decay"]), crit_lr,
                public_inputs_v2_lr_mult=lr_mult, fool_mech_lr_mult=fm_lr_mult,
                crystal_mech_lr_mult=cm_lr_mult, class_deck_mech_lr_mult=cdm_lr_mult,
            )
        else:
            saved_plan_g = next((g for g in saved_pg if g.get("plan")), None)
            if saved_plan_g is not None:
                plan_lr_mult = float(
                    saved_plan_g.get("lr_mult", ck["config"].get("plans", {}).get("plan_lr_mult", 1.0))
                )
                pg = _param_groups(
                    net, float(ck["config"]["weight_decay"]), plan_lr_mult=plan_lr_mult,
                    public_inputs_v2_lr_mult=lr_mult, fool_mech_lr_mult=fm_lr_mult,
                    crystal_mech_lr_mult=cm_lr_mult, class_deck_mech_lr_mult=cdm_lr_mult, split_plan=True,
                )
            else:
                pg = _param_groups(
                    net, float(ck["config"]["weight_decay"]), plan_lr_mult=1.0,
                    public_inputs_v2_lr_mult=lr_mult, fool_mech_lr_mult=fm_lr_mult,
                    crystal_mech_lr_mult=cm_lr_mult, class_deck_mech_lr_mult=cdm_lr_mult, split_plan=False,
                )
        opt = torch.optim.AdamW(pg, lr=float(ck["config"]["lr"]))
        out["optimizer"] = migrate_public_inputs_v2_optimizer(ck["optimizer"], net, opt)
    if "config" in out and isinstance(out["config"], Mapping):
        cfg_out = dict(out["config"])
        if lr_mult != 1.0:
            cfg_out["public_inputs_v2_lr_mult"] = float(lr_mult)
        out["config"] = cfg_out
    extra["model_config"] = model_config_dict(after_m)
    extra["tokenizer"] = json.loads(json.dumps(asdict(after_t)))
    out["extra"] = extra
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(out, tmp)
    os.replace(tmp, dst)
    added = public_inputs_v2_added_keys(net)
    counters = ck.get("counters") or {}
    opt_groups_summary: list[dict[str, Any]] = []
    if out.get("optimizer") is not None:
        for gi, g in enumerate(out["optimizer"]["param_groups"]):
            tag = (
                "critic" if g.get("critic")
                else "plan" if g.get("plan")
                else "public_inputs_v2" if g.get("public_inputs_v2")
                else "base"
            )
            opt_groups_summary.append({
                "idx": gi,
                "tag": tag,
                "n_params": len(g["params"]),
                "lr": float(g["lr"]),
                "lr_mult": float(g.get("lr_mult", 1.0)),
                "weight_decay": float(g.get("weight_decay", 0.0)),
            })
    return {
        "src": str(src),
        "dst": str(dst),
        "version": int(counters.get("version", 0)),
        "samples_seen": int(counters.get("samples_seen", 0)),
        "structured_obs": bool(after_m.structured_obs),
        "plan_slots": int(after_m.plan_slots),
        "public_inputs_v2": True,
        "public_inputs_v2_lr_mult": float(lr_mult),
        "has_optimizer": out.get("optimizer") is not None,
        "optimizer_groups": opt_groups_summary,
        "added_params": len(added),
        "added_numel": sum(int(net.state_dict()[k].numel()) for k in added),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Migrate a checkpoint to public_inputs_v2 = True (0.0 forward diff).")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=None)
    ap.add_argument("--catalog", type=Path, default=None)
    ap.add_argument("--lr-mult", type=float, default=1.0,
                    help="Initial public_inputs_v2 optimizer lr_mult (default 1.0).")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(migrate_checkpoint(args.src, args.dst, vocab_path=args.vocab, catalog_path=args.catalog,
                                        overwrite=args.overwrite, lr_mult=args.lr_mult), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
