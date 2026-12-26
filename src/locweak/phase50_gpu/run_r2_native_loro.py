"""Phase 50 Round 2 — Native Single-Layer AlphaEdit LORO Transfer Recovery.

Runs the exact 8-point native zero-error parity gate and 600 native LORO transfer
interventions (300 actual ROME-selected transfer endpoints x {native_lam1, native_identity})
strictly inside isolated results/phase50_gpu/r2/.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..assets import ROOT, read_json
from ..editors.base import BaseEditor
from ..empirical.alphaedit_editor import _basis, apply_projected_update
from ..empirical.fast_eval import compute_target_nll, reference_cache
from ..empirical.runner import _endpoint
from ..model_utils import get_mlp_down_proj_name, is_conv1d_weight, module_hook, subject_tokens
from ..phase4_utils import lock
from ..phase28_fixed.run_missing_endpoints import checkpoint
from ..phase36_deepseek_paper.emp50_prepare import request
from ..phase37_empirical_expansion.analyze_emp100 import METRICS, read_subset_panel
from ..types import CostRecord
from .plan_and_load import (
    AE,
    DS,
    LL,
    QW,
    check_device,
    records,
    require,
    scan,
    validate_endpoint,
    yield_and_acquire_gpu,
)

R2_OUT = ROOT / "results/phase50_gpu/r2"
GATE_DIR = R2_OUT / "parity"
LORO_DIR = R2_OUT / "loro"

# Exact Advisor §2.4 8-point native parity gate: (shard, model, layer, id_suffix)
GATE_SPECS = (
    (0, DS, 2, "13923"),
    (0, DS, 3, "15960"),
    (0, DS, 4, "13365"),
    (1, LL, 0, "21143"),
    (2, LL, 3, "13923"),
    (3, QW, 5, "14922"),
    (3, QW, 6, "677"),
    (3, QW, 7, "13923"),
)

# Exact Advisor §2.4 4-GPU shard partition by (model, allowed_layers)
SHARD_SPEC = {
    0: (DS, (2, 3, 4)),
    1: (LL, (0,)),
    2: (LL, (3,)),
    3: (QW, (5, 6, 7)),
}

CONDITIONS = ("native_lam1", "native_identity")


def build_loro_plan():
    """Return exact 300 (model, relation_id, case_id, req_idx, rome_layer, ae_layer) tasks
    and cross-check the exact 0.154453309 macro ROME->AE transfer loss from raw scan cache.
    """
    panel = scan.load_emp100()
    rows = panel["combined_100"]
    loro = read_json(ROOT / "results/phase46_experiments/exp_a_bidirectional_joint.json")["primary"]
    tasks = []
    model_losses = {}
    for tag in (DS, LL, QW):
        vals, _, _, _, _ = read_subset_panel(panel, tag, "combined_100")
        ae_h = vals[AE][:, :, 4]
        folds = loro["per_model"][tag]["folds"]
        rel_losses = {}
        for rel in sorted(folds):
            l_r = int(folds[rel]["l_rome"])
            l_a = int(folds[rel]["l_ae"])
            rel_idxs = [i for i, r in enumerate(rows) if r["metadata"]["relation_id"] == rel]
            rel_losses[rel] = float(np.mean(ae_h[rel_idxs, l_a] - ae_h[rel_idxs, l_r]))
            for idx in rel_idxs:
                tasks.append(
                    {
                        "model": tag,
                        "relation_id": rel,
                        "case_id": rows[idx]["id"],
                        "request_index": idx,
                        "rome_layer": l_r,
                        "ae_layer": l_a,
                        "same_layer": l_r == l_a,
                    }
                )
        model_losses[tag] = float(np.mean(list(rel_losses.values())))
    macro_loss = float(np.mean(list(model_losses.values())))
    require(len(tasks) == 300, f"Expected 300 LORO tasks, got {len(tasks)}")
    require(abs(macro_loss - 0.154453309) < 1e-7, f"LORO baseline mismatch: {macro_loss}")
    return panel, tasks, model_losses, macro_loss


@torch.no_grad()
def apply_identity_update(module, k, delta, l2):
    """Exact native AlphaEdit cast/add order with P = I (null_u removed)."""
    k = k.float()
    direction = k / (l2 + k.dot(k))
    update = torch.outer(delta.float(), direction)
    if is_conv1d_weight(module):
        update = update.T
    module.weight.add_(update.to(module.weight.dtype))


class NativeLOROAdapter(BaseEditor):
    """Faithful native SingleLayerAlphaEdit writer sharing one native (k, delta) fit."""

    name = "phase50_r2_native"

    def __init__(self, cond, k, bare, basis, delta, l2_native=10.0):
        self.cond = cond
        self.k = k.float()
        self.bare = bare.float()
        self.basis = basis
        self.delta = delta.float()
        self.l2_native = float(l2_native)

    def config(self, model, location):
        return {"cond": self.cond}

    @torch.no_grad()
    def _apply(self, model, tokenizer, request, location, cost):
        layer = location.selected_layers[0]
        module = model.get_submodule(get_mlp_down_proj_name(model, layer))
        before = module.weight.float().clone()
        k = self.k
        u = self.basis @ (self.basis.T @ k)
        proj_energy = float(k.dot(u).item())
        k_norm_sq = float(k.dot(k).item())
        if self.cond == "native_gate":
            l2 = self.l2_native
            apply_projected_update(module, k, self.delta, self.basis, l2)
            direction = u / (l2 + proj_energy)
        elif self.cond == "native_lam1":
            l2 = 1.0
            apply_projected_update(module, k, self.delta, self.basis, l2)
            direction = u / (l2 + proj_energy)
        elif self.cond == "native_identity":
            l2 = self.l2_native
            apply_identity_update(module, k, self.delta, l2)
            direction = k / (l2 + k_norm_sq)
        else:
            raise ValueError(self.cond)
        diff = module.weight.float() - before
        c0 = float(self.bare.dot(direction).item())
        c0_native = float(self.bare.dot(u / (self.l2_native + proj_energy)).item())
        v_norm = float(self.delta.norm().item())
        self.metrics = {
            "proj_energy": proj_energy,
            "k_norm_sq": k_norm_sq,
            "proj_fraction": proj_energy / max(k_norm_sq, 1e-12),
            "c0": c0,
            "c0_native": c0_native,
            "v_norm": v_norm,
            "d_norm": float(direction.norm().item()),
            "analytic_dh_norm": v_norm * abs(c0),
            "actual_bf16_dh_norm": float((diff @ self.bare).norm().item()),
        }


def fit_native_once(model, tok, req, layer, ae_editor):
    """Run native w0_cache (capturing bare key on the exact same pass) + native compute_delta."""
    bare_holder = []
    down = model.get_submodule(get_mlp_down_proj_name(model, layer))
    bare_pos = subject_tokens(tok, req.prompt, req.subject)[-1]

    def grab_bare(module, args):
        if not bare_holder:
            bare_holder.append(args[0][0, bare_pos].detach().float().clone())

    with module_hook(down, grab_bare, pre=True):
        cache = ae_editor.w0_cache(model, tok, req, [layer])
    require(len(bare_holder) == 1, "Failed to capture bare key")
    req_cached = replace(req, metadata={**req.metadata, "_w0_alphaedit_cache": cache})
    cost = CostRecord()
    _, key, delta = ae_editor.compute_delta(model, tok, req_cached, layer, cost)
    return key.detach(), bare_holder[0], delta.detach(), cost.backward_passes


def resolve_case_id(rows, suffix):
    hits = [r for r in rows if str(r["id"]) == suffix or str(r["id"]).endswith("_" + suffix)]
    require(len(hits) == 1, f"Ambiguous or missing gate id suffix {suffix}: {[r['id'] for r in hits]}")
    return hits[0]


def run_gate(shard_id, device):
    panel, tasks, _, _ = build_loro_plan()
    rows = panel["combined_100"]
    idx_by_id = {r["id"]: i for i, r in enumerate(rows)}
    specs = [s for s in GATE_SPECS if s[0] == shard_id]
    require(specs, f"No gate specs for shard {shard_id}")
    tag = specs[0][1]
    native_vals = read_subset_panel(panel, tag, "combined_100")[0][AE]
    model, tok = scan.load_model(tag, device)
    bank = reference_cache(model, tok)
    mmlu = scan.panel_for(tag, model, tok)
    ae = scan.make_editors(tag)[AE]
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for _, _, layer, suffix in specs:
        row = resolve_case_id(rows, suffix)
        req = request(row)
        mmlu.prepare_layer(model, layer)
        down = model.get_submodule(get_mlp_down_proj_name(model, layer))
        w_snap = down.weight.detach().clone()
        before = compute_target_nll(model, tok, req.prompt, req.target)
        key, bare, delta, n_steps = fit_native_once(model, tok, req, layer, ae)
        path = Path(ae.hparams.cov_cache_dir) / f"null_u_layer_{layer}.pt"
        basis = _basis(path, key.device, path.stat().st_mtime_ns)
        adapter = NativeLOROAdapter("native_gate", key, bare, basis, delta, ae.hparams.l2)
        vals = _endpoint(
            model,
            tok,
            req,
            row["base_correct_loc_indices"][tag],
            adapter,
            layer,
            before,
            bank,
            mmlu,
            probe_steps=None,
            verify_parity=False,
        )
        restored = bool(torch.equal(down.weight, w_snap))
        require(restored, f"Byte-level weight restore failed on gate {tag} L{layer} {req.id}")
        ref = native_vals[idx_by_id[req.id], layer]
        diffs = {field: abs(float(vals[field]) - float(ref[j])) for j, field in enumerate(METRICS)}
        for j, field in enumerate(METRICS):
            err = diffs[field]
            require(err < 1e-6, f"Gate parity FAIL {tag} L{layer} {req.id} {field}: {vals[field]} vs {ref[j]}")
        results.append(
            {
                "shard": shard_id,
                "model": tag,
                "layer": layer,
                "case_id": req.id,
                "ref_h": float(ref[4]),
                "new_h": float(vals["h_score"]),
                "max_metric_diff": max(diffs.values()),
                "diffs": diffs,
                "weight_restored": restored,
                "n_backward_passes": n_steps,
                "passed": True,
            }
        )
        print(
            f"[GATE PASS] shard {shard_id} {tag} L{layer} {req.id}: H={vals['h_score']:.6f} "
            f"(ref={ref[4]:.6f}, max_diff={max(diffs.values()):.2e})",
            flush=True,
        )
    out_file = GATE_DIR / f"gate_shard_{shard_id}.json"
    out_file.write_text(json.dumps({"passed": True, "checks": results}, indent=2), encoding="utf-8")


def require_all_gates():
    total = 0
    for s in range(4):
        f = GATE_DIR / f"gate_shard_{s}.json"
        require(f.exists(), f"Missing gate file {f}")
        d = json.loads(f.read_text(encoding="utf-8"))
        require(d.get("passed") is True, f"Gate shard {s} did not pass")
        total += len(d.get("checks", []))
    require(total == 8, f"Expected 8 gate checks, found {total}")


def run_shard(shard_id, device):
    require_all_gates()
    panel, tasks, _, _ = build_loro_plan()
    rows = panel["combined_100"]
    tag, allowed_layers = SHARD_SPEC[shard_id]
    my_tasks = [t for t in tasks if t["model"] == tag and t["rome_layer"] in allowed_layers]
    LORO_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LORO_DIR / f"r2_loro_{tag}_s{shard_id}.jsonl"
    expected = {(t["case_id"], t["rome_layer"], c) for t in my_tasks for c in CONDITIONS}
    for r in records(out_path):
        validate_endpoint(r)
        require(r["model"] == tag, out_path)
        expected.remove((r["case_id"], r["layer"], r["cond"]))
    if not expected:
        print(f"Shard {shard_id} ({tag}) already complete!", flush=True)
        return
    model, tok = scan.load_model(tag, device)
    bank = reference_cache(model, tok)
    mmlu = scan.panel_for(tag, model, tok)
    ae = scan.make_editors(tag)[AE]
    by_layer = {l: [t for t in my_tasks if t["rome_layer"] == l] for l in allowed_layers}
    for layer in allowed_layers:
        layer_tasks = by_layer[layer]
        if not any((t["case_id"], layer, c) in expected for t in layer_tasks for c in CONDITIONS):
            continue
        mmlu.prepare_layer(model, layer)
        down = model.get_submodule(get_mlp_down_proj_name(model, layer))
        w_snap = down.weight.detach().clone()
        path = Path(ae.hparams.cov_cache_dir) / f"null_u_layer_{layer}.pt"
        basis = _basis(path, down.weight.device, path.stat().st_mtime_ns)
        for t in layer_tasks:
            todo = [c for c in CONDITIONS if (t["case_id"], layer, c) in expected]
            if not todo:
                continue
            row = rows[t["request_index"]]
            req = request(row)
            before = compute_target_nll(model, tok, req.prompt, req.target)
            key, bare, delta, n_steps = fit_native_once(model, tok, req, layer, ae)
            for cond in todo:
                adapter = NativeLOROAdapter(cond, key, bare, basis, delta, ae.hparams.l2)
                vals = _endpoint(
                    model,
                    tok,
                    req,
                    row["base_correct_loc_indices"][tag],
                    adapter,
                    layer,
                    before,
                    bank,
                    mmlu,
                    probe_steps=None,
                    verify_parity=False,
                )
                restored = bool(torch.equal(down.weight, w_snap))
                require(restored, f"Byte-level weight restore failed {tag} L{layer} {req.id} {cond}")
                rec = dict(
                    model=tag,
                    dataset="combined_100",
                    editor=cond,
                    cond=cond,
                    case_id=req.id,
                    request_index=t["request_index"],
                    relation_id=t["relation_id"],
                    layer=layer,
                    ae_own_layer=t["ae_layer"],
                    same_layer=t["same_layer"],
                    weight_restored=restored,
                    n_backward_passes=n_steps,
                    **vals,
                    **adapter.metrics,
                    delta_w_frob=vals["param_update_norm"],
                    target_nll_delta=vals["nll_after"] - before,
                )
                validate_endpoint(rec)
                checkpoint(out_path, rec)
                expected.remove((req.id, layer, cond))
            print(f"[R2] shard {shard_id} {tag} L{layer} {req.id} done (rem={len(expected)})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "gate", "run"), required=True)
    parser.add_argument("--shard-id", type=int, choices=range(4))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.mode == "plan":
        panel, tasks, m_losses, macro = build_loro_plan()
        rows = panel["combined_100"]
        gate_check = [(s, m, l, resolve_case_id(rows, suf)["id"]) for s, m, l, suf in GATE_SPECS]
        shard_counts = {
            s: sum(2 for t in tasks if t["model"] == SHARD_SPEC[s][0] and t["rome_layer"] in SHARD_SPEC[s][1])
            for s in range(4)
        }
        print("PLAN VERIFIED:", {"n_tasks": len(tasks), "n_edits": sum(shard_counts.values()), "shard_edits": shard_counts, "model_losses": m_losses, "macro_loss": macro, "gates": gate_check})
        return
    require(args.shard_id is not None, "--shard-id required for gate/run")
    check_device(args.device, args.shard_id)
    R2_OUT.mkdir(parents=True, exist_ok=True)
    with lock(R2_OUT / f"shard_{args.shard_id}.lock"):
        yield_and_acquire_gpu(args.device)
        if args.mode == "gate":
            run_gate(args.shard_id, args.device)
        else:
            run_shard(args.shard_id, args.device)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
