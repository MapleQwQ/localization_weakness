"""Phase 37 scan protocol with paired fitting and direction interventions."""

import argparse
import gc
import hashlib
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.optim.optimizer import register_optimizer_step_post_hook

from ..editors.base import BaseEditor
from ..editors.rome_editor import ROMEEditor, rewrite_batch, rewrite_key, rewrite_nll
from ..empirical.alphaedit_editor import _basis
from ..empirical.fast_eval import compute_target_nll, reference_cache
from ..empirical.runner import _endpoint
from ..model_utils import (
    encode_completion,
    freeze_model,
    get_layer_module,
    get_mlp_down_proj_name,
    hidden,
    module_hook,
    replace_hidden,
    subject_tokens,
)
from ..phase4_utils import lock
from ..phase28_fixed.run_missing_endpoints import checkpoint
from ..phase36_deepseek_paper.emp50_prepare import request
from ..phase37_empirical_expansion.analyze_emp100 import METRICS, read_subset_panel
from ..types import CostRecord
from .plan_and_load import (
    AE,
    DS,
    LL,
    OUT,
    QW,
    R,
    check_device,
    records,
    require,
    scan,
    validate_endpoint,
    yield_and_acquire_gpu,
)
from .run_parity_gate import require_gate

FOLDER = OUT / "exp2/interventions"
LAYERS = (1, 6, 16)
CORE_CELLS = ("RR", "RP", "AR", "AP")
BRIDGES = ("AP_block_out", "AP_no_proj", "AP_lam1", "Native_AE")
SHARDS = (((DS, 0, 25),), ((LL, 0, 18),), ((LL, 18, 30), (DS, 25, 30)), ((QW, 0, 30),))


def cells(tag):
    return CORE_CELLS if tag == QW else CORE_CELLS + BRIDGES


def select_requests(panel=None):
    grouped = defaultdict(list)
    for row in (panel or scan.load_emp100())["combined_100"]:
        grouped[row["metadata"]["relation_id"]].append(row)

    def priority(row):
        return hashlib.sha256(("phase50|" + str(row["id"])).encode()).hexdigest()

    rows = [
        row for rel in sorted(grouped) for row in sorted(grouped[rel], key=priority)[:3]
    ]
    require(
        len(grouped) == 10 and len({r["id"] for r in rows}) == 30,
        "Scan selection changed",
    )
    return rows


def diagnostics(initial, final, nll, updates, hits, norm):
    return {
        "fit_loss_initial": initial,
        "fit_loss_final": final,
        "final_nll": nll,
        "n_updates": updates,
        "clamp_hit": bool(hits),
        "clamp_rate": hits / max(1, updates),
        "initial_activation_norm": norm.item(),
    }


def fit(model, tok, req, layer, cache, hp, block=False):
    """ROME loop for both schedules. Return delta *before* any input-side normalization."""
    down = model.get_submodule(get_mlp_down_proj_name(model, layer))
    module = get_layer_module(model, layer) if block else down
    initial = cache["block_initial"] if block else cache["outputs"][layer][0]
    norm = initial.norm().clamp_min(1e-6)
    radius = norm * hp.clamp_norm_factor
    rewriting = [encode_completion(tok, model, p, req.target) for p in cache["prompts"]]
    batch = rewrite_batch(tok, rewriting, (cache["kl_inputs"].input_ids[0],))
    lookup = cache["positions"] + [cache["kl_position"]]
    rows = torch.arange(len(lookup), device=initial.device)
    delta = torch.zeros_like(initial, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=hp.v_lr)

    def inject(module, args, out):
        states = hidden(out).clone()
        states[rows, lookup] += delta.to(states.dtype)
        return replace_hidden(out, states)

    hits = 0
    with freeze_model(model), module_hook(module, inject), torch.enable_grad():
        # Step 25 is a read of the final vector, never a 26th update.
        for step in range(26):
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            nll = rewrite_nll(logits, rewriting)
            if step == 0:
                loss = nll
                start = loss.item()
            else:
                current = logits[-1:, lookup[-1]].float().log_softmax(-1)
                kl = F.kl_div(
                    cache["kl_distr_init"],
                    current,
                    log_target=True,
                    reduction="batchmean",
                )
                loss = (
                    nll + 0.0625 * kl + hp.v_weight_decay * delta.norm() / norm.square()
                )
                if step == 25 or loss.item() < 0.05:
                    break
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                length = delta.norm().clamp_min(1e-12)
                hits += int(length > radius)
                delta.mul_((radius / length).clamp_max(1))
    return delta.detach(), diagnostics(start, loss.item(), nll.item(), step, hits, norm)


def fit_native(model, tok, req, layer, editor):
    """Observe the native six-template optimizer, including its last loss-only iteration."""
    cache = editor.w0_cache(model, tok, req, [layer])
    req = replace(req, metadata={**req.metadata, "_w0_alphaedit_cache": cache})
    hp = editor.hparams
    norm = cache["layer_outputs"][layer].norm().clamp_min(1e-12)
    rewriting = [encode_completion(tok, model, p, req.target) for p in cache["prompts"]]
    losses = []
    lengths = []

    @torch.no_grad()
    def observe(module, args, out):
        logits = out.logits
        current = logits[-1:, cache["kl_position"]].float().log_softmax(-1)
        kl = F.kl_div(
            cache["kl_distr_init"], current, log_target=True, reduction="batchmean"
        )
        nll = rewrite_nll(logits, rewriting)
        losses.append((nll.item(), (nll + hp.kl_factor * kl).item()))

    def before_clamp(opt, args, kwargs):
        lengths.append(opt.param_groups[0]["params"][0].detach().norm().item())

    cost = CostRecord()
    handle = register_optimizer_step_post_hook(before_clamp)
    try:
        with module_hook(model, observe):
            _, key, v = editor.compute_delta(model, tok, req, layer, cost)
    finally:
        handle.remove()
    require(
        len(lengths) == cost.backward_passes == len(losses) - 1,
        "Native fit trace mismatch",
    )
    hits = sum(x > hp.clamp_norm_factor * norm.item() for x in lengths)
    final = losses[-1][1] + (hp.v_weight_decay * v.norm() / norm.square()).item()
    return (
        key,
        v,
        diagnostics(losses[0][1], final, losses[-1][0], len(lengths), hits, norm),
    )


@torch.no_grad()
def target_logit(model, tok, req):
    ids, start = encode_completion(tok, model, req.prompt, req.target)
    scores = model(input_ids=ids, use_cache=False).logits[:, start - 1 : -1]
    return scores.gather(-1, ids[:, start:, None]).float().mean().item()


class Intervention(BaseEditor):
    """One precomputed value and one guarded write, with the native AE cast order isolated."""

    name = "phase50"

    def __init__(self, cell, k, bare, u, den, basis, v, ae):
        self.cell = cell
        self.k, self.bare, self.basis, self.v, self.ae = k, bare, basis, v, ae
        projected = k if cell == "AP_no_proj" else basis @ (basis.T @ k)
        self.energy = k.dot(projected).item()
        self.projection_fraction = self.energy / k.dot(k).item()
        if cell in ("RR", "AR"):
            self.d = u / den
            # Same outer product v dR^T. Divide on the value side as in native ROME.
            self.write = (u, v / den)
        else:
            self.d = projected / (
                (1.0 if cell == "AP_lam1" else 10.0) + k.dot(projected)
            )
            self.write = (self.d, v)

    def config(self, model, location):
        return {"cell": self.cell}

    @torch.no_grad()
    def _apply(self, model, tokenizer, request, location, cost):
        layer = location.selected_layers[0]
        module = model.get_submodule(get_mlp_down_proj_name(model, layer))
        before = module.weight.float().clone()
        if self.cell == "Native_AE":
            self.ae.apply_projected_update(
                module, self.k, self.v, self.basis, self.ae.hparams.l2
            )
        else:
            ROMEEditor.apply_rank_one(module, *self.write)
        diff = module.weight.float() - before
        c0 = self.bare.dot(self.d).item()
        vn = self.v.norm().item()
        self.metrics = {
            "proj_energy": self.energy,
            "proj_fraction": self.projection_fraction,
            "c0": c0,
            "v_norm": vn,
            "d_norm": self.d.norm().item(),
            "analytic_dh_norm": vn * abs(c0),
            "actual_bf16_dh_norm": (diff @ self.bare).norm().item(),
            "target_logit_after": target_logit(model, tokenizer, request),
        }


def interventions(model, tok, req, layer, editors, todo):
    rome, ae = editors[R], editors[AE]
    block = []

    def capture(module, args, out):
        if not block:
            pos = subject_tokens(tok, req.prompt, req.subject)[-1]
            block.append(hidden(out)[0, pos].detach().float().clone())

    with module_hook(get_layer_module(model, layer), capture):
        cache = rome.w0_cache(model, tok, req, [layer])
    cache["block_initial"] = block[0]
    keys = torch.stack(cache["keys"][layer])
    u, den = rewrite_key(keys, layer, rome.hparams)
    require(den.abs().item() >= 1e-8, "Degenerate ROME denominator")
    path = Path(ae.hparams.cov_cache_dir) / f"null_u_layer_{layer}.pt"
    basis = _basis(path, keys.device, path.stat().st_mtime_ns)
    fits = {}
    for cell in todo:
        k = keys.mean(0)
        if cell == "Native_AE":
            k, v, info = fit_native(model, tok, req, layer, ae)
        else:
            mode = "block" if cell == "AP_block_out" else cell[0]
            if mode not in fits:
                hp = rome.hparams if mode == "R" else ae.hparams
                fits[mode] = fit(model, tok, req, layer, cache, hp, mode == "block")
            v, info = fits[mode]
        yield Intervention(cell, k, keys[0], u, den, basis, v, ae), info


def run_model(tag, lo, hi, shard, device):
    panel = scan.load_emp100()
    rows = select_requests(panel)
    path = FOLDER / f"exp2_{tag}_s{shard}.jsonl"
    expected = {
        (rows[i]["id"], l, c) for i in range(lo, hi) for l in LAYERS for c in cells(tag)
    }
    for r in records(path):
        validate_endpoint(r)
        require(r["model"] == tag, path)
        expected.remove((r["case_id"], r["layer"], r["cell"]))
    if not expected:
        return
    # The historical RR scan used the unmodified ROMEEditor. Compare every RR endpoint.
    native = read_subset_panel(panel, tag, "combined_100")[0][R]
    indices = {r["id"]: i for i, r in enumerate(panel["combined_100"])}
    model, tok = scan.load_model(tag, device)
    bank = reference_cache(model, tok)
    mmlu = scan.panel_for(tag, model, tok)
    editors = scan.make_editors(tag)
    for layer in LAYERS:
        mmlu.prepare_layer(model, layer)
        for idx in range(lo, hi):
            row = rows[idx]
            req = request(row)
            todo = [c for c in cells(tag) if (req.id, layer, c) in expected]
            if not todo:
                continue
            before = compute_target_nll(model, tok, req.prompt, req.target)
            logit = target_logit(model, tok, req)
            for adapter, info in interventions(model, tok, req, layer, editors, todo):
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
                if adapter.cell == "RR":
                    ref = native[indices[req.id], layer]
                    for j, field in enumerate(METRICS):
                        require(
                            abs(vals[field] - ref[j]) < 1e-6,
                            ("Native ROME parity", tag, req.id, layer, field),
                        )
                rec = dict(
                    model=tag,
                    dataset="combined_100",
                    editor=adapter.cell,
                    cell=adapter.cell,
                    case_id=req.id,
                    request_index=idx,
                    relation_id=req.metadata["relation_id"],
                    layer=layer,
                    weight_restored=True,
                    **vals,
                    **info,
                    **adapter.metrics,
                    delta_w_frob=vals["param_update_norm"],
                    target_nll_delta=vals["nll_after"] - before,
                    target_logit_delta=adapter.metrics["target_logit_after"] - logit,
                )
                validate_endpoint(rec)
                checkpoint(path, rec)
            print(f"{tag} L{layer} request {idx} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-id", type=int, choices=range(4), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    check_device(args.device, args.shard_id)
    require_gate()
    with lock(FOLDER / f"shard_{args.shard_id}.lock"):
        yield_and_acquire_gpu(args.device)
        for tag, lo, hi in SHARDS[args.shard_id]:
            run_model(tag, lo, hi, args.shard_id, args.device)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
