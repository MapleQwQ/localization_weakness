"""Collect RTEP evidence for one frozen panel on one device.

From the repository root in Bash, run the function separately for each stage.

    collect_rtep_panel() (
        export PYTHONPATH=src
        py=/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python
        models=(gpt-j-6b llama3.1 qwen3-8B)
        pids=()
        for i in 0 1 2; do
            CUDA_VISIBLE_DEVICES=$((4+i)) "$py" -m locweak.method_v12.r5_runner --model "${models[i]}" --panel "$1" --resume &
            pids+=("$!")
        done
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        (( failed == 0 )) || exit 1
        CUDA_VISIBLE_DEVICES='' "$py" -m locweak.method_v12.r5_evaluate --panel "$1"
    )
    collect_rtep_panel pilot20
    # After reviewing the pilot
    collect_rtep_panel fresh20
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..empirical.config import (PHASE7_MODELS, RESULTS_DIR, alphaedit_config_for,
                                load_model_bf16, rome_config_for)
from ..method_v9.trajectory import clock, run_trajectory_checkpoints
from ..model_utils import device_of, encode_completion, get_num_layers, subject_tokens
from . import r2_functional as fn, r3_bank, r5_probes, r5_rtep
from .adapters import RankOneAdapter
from .functional import margin
from .probes import PANELS, request
from .r2_probes import BACKGROUND
from .r2_runner import read as read_npz
from .r4_runner import R3, substitutions
from .runner import EDITORS, OUT as PHASE12, save

OUT = PHASE12 / "r5"


def stamp(tag, panel):
    digest = sha256()
    for name in ("adapters", "functional", "probes", "r2_probes", "r2_functional", "r3_bank",
                 "r4_runner", "r5_probes", "r5_rtep", "r5_runner", "../model_utils",
                 "../method_v9/trajectory", "../editors/rome_editor",
                 "../empirical/alphaedit_editor", "../empirical/config"):
        digest.update((Path(__file__).parent / (name + ".py")).read_bytes())
    return dict(model=tag, panel=panel, editors=list(EDITORS), steps=list(r5_rtep.STEPS),
                view_order=list(r5_rtep.VIEWS), signature=digest.hexdigest())


def read(path, expected):
    a, meta = read_npz(path, expected)
    e, l = len(EDITORS), PHASE7_MODELS[meta["model"]].depth
    shapes = dict(psi_bg=(e, l, 8, 3), psi_sub=(e, l, 4), iso_trace_bg=(e, l),
                  sigma_bg8=(e, l), dual_norm=(e, l), v_norm=(e, 2, l), v_cos_1_3=(e, l))
    for key in ("phi_pos", "b_pos", "b_pos_subj"):
        shapes[key] = (e, 2, l, 5)
    req = request(path.stem)
    refs = r5_probes.select(req.prompt, req.subject, meta["generation"])
    if (a.keys() != shapes.keys() or any(a[k].shape != v for k, v in shapes.items())
            or not np.array_equal(a["phi_pos"][:, 0], a["phi_pos"][:, 1], equal_nan=True)
            or not meta.get("identity") or meta["subject"] != req.subject
            or any(meta.get(k) != v for k, v in refs.items()) or meta["target"] != req.target
            or tuple(meta["views"]) != r5_rtep.VIEWS or len(meta["quality"]["probes"]) != 4):
        raise ValueError(f"Malformed or incomplete All-L cache {path}")
    return a, meta


def background(model, tok):
    pairs = [(s, q) for s, bare in BACKGROUND for q in r3_bank.contexts(bare)]
    keys = r3_bank.capture_keys(model, tok, pairs).unflatten(1, (8, 3))
    return keys, r3_bank.Bank.from_keys(keys)


def prepare(model, tok, tag, requests):
    cov = RESULTS_DIR / "cov_cache" / tag
    rome = rome_config_for(tag, cov)
    configs = (replace(rome, v_num_grad_steps=3, proxy_mom2_cache=rome.proxy_mom2_cache),
               replace(alphaedit_config_for(tag, cov), v_num_grad_steps=3))
    result, seconds = [], {}
    for name, hp in zip(EDITORS, configs, strict=True):
        start = clock(model)
        adapter = RankOneAdapter(name, hp)
        result.append((adapter, adapter.prepare(model, tok, requests)))
        seconds[name] = clock(model) - start
    return result, seconds


def third_step(model, tok, req, adapter, cache):
    """Phase 9 counts actual updates. Keep native early stops and carry forward.

    AlphaEdit reserves the final loss evaluation, so allocate one extra
    read slot for its three-update checkpoint. The extractor stops after
    update 3 without doing that read. No replay or parameter edits.
    """
    hp = adapter.hp
    if adapter.editor == "alphaedit":
        hp = replace(hp, v_num_grad_steps=4)
    values, updates, times = [], [], []
    for layer in range(get_num_layers(model)):
        start = clock(model)
        step = run_trajectory_checkpoints(model, tok, req, layer, adapter.editor, hp, cache,
                                          checkpoints=(3,))
        times.append(clock(model) - start)
        values.append(step["delta_3"])
        updates.append(3 if step["stopped_step"] is None else step["stopped_step"])
    return torch.stack(values), updates, times


def peak(dev):
    return torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.


def reset(dev):
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def native(model, tok, req, prepared):
    dev = device_of(model)
    groups, values, stats = [], [], {}
    for adapter, caches in prepared:
        ready = caches.pop(req.id)
        if ready[0]["prompts"][0] != req.prompt:
            raise ValueError("Mismatched native bare cache")
        reset(dev)
        start = clock(model)
        ops = adapter.compute_first_displacement(model, tok, req, prepared=ready)
        v1 = torch.stack([op.v1 for op in ops])
        k1 = dict(seconds=clock(model)-start, backward_count=1, peak_vram_mb=peak(dev))
        reset(dev)
        start = clock(model)
        v3, updates, times = third_step(model, tok, req, adapter, ready[0])
        k3 = dict(seconds=clock(model)-start, backward_count=sum(updates), peak_vram_mb=peak(dev),
                  updates=updates, layer_seconds=times)
        stats[adapter.editor] = dict(k1=k1, k3=k3)
        groups.append(ops)
        values.append(torch.stack((v1, v3)))
    duals = torch.stack([torch.stack([op.dual for op in ops]) for ops in groups])
    return groups, duals, torch.stack(values), stats


@torch.no_grad()
def nuisance(bank, sub, duals):
    keys, centered = bank
    iso = centered.trace_mean.double().mean(-1) * duals.double().square().sum(-1)
    # Keep the legacy fp32 entity accumulation alongside the raw signed factors.
    sigma = centered.entity_variances(duals).double().mean(1).sqrt()
    return dict(psi_bg=torch.einsum("lmqd,eld->elmq", keys, duals),
                psi_sub=torch.einsum("lqd,eld->elq", sub, duals),
                iso_trace_bg=iso, sigma_bg8=sigma, dual_norm=duals.norm(dim=-1))


def positive(model, tok, req, prompt, groups, duals, values):
    """Share all token adjoints across both editors and both trajectory lengths.

    Use one VJP per answer token as in Round 4, then mean in fp32 to
    avoid changing the backward seed rounding in low precision.
    """
    ids, start = encode_completion(tok, model, prompt, req.target)
    pos = subject_tokens(tok, prompt, req.subject)[-1]
    full, local = [], []
    with fn.graph(model, groups) as vjp:
        z = model(input_ids=ids[:, :-1], use_cache=False).logits
        objectives = margin(z[0, start-1:].float(), ids[0, start:])
        for j, objective in enumerate(objectives):
            pairs = vjp(objective)
            if j == 0:
                keys = torch.stack([pairs[op.site][0][0] for op in groups[0]])
                phi = torch.einsum("ltd,eld->elt", keys, duals)
            grads = torch.stack([pairs[op.site][1][0] for op in groups[0]])
            response = torch.einsum("lth,eklh->eklt", grads, values)
            full.append((phi[:, None] * response).sum(-1))
            local.append(response[..., pos])
    return phi[..., pos], torch.stack(full).mean(0), torch.stack(local).mean(0), len(full)


def collect_request(model, tok, req, prepared, bank, sub_path):
    start = clock(model)
    groups, duals, values, stats = native(model, tok, req, prepared)
    ready = clock(model)
    dev = device_of(model)
    reset(dev)
    refs = r5_probes.generate(model, tok, req.prompt, req.subject)
    quality = substitutions(model, tok, req, sub_path)
    generated = clock(model)
    sub = r3_bank.capture_keys(model, tok, [(p["subject"], p["prompt"]) for p in quality["probes"]])
    fields = nuisance(bank, sub, duals)
    norms = values.norm(dim=-1)
    fields.update(v_norm=norms, v_cos_1_3=(values[:, 0] * values[:, 1]).sum(-1) / norms.prod(1))
    # Keep exactly the Round 3 three-row batch for prefix key comparisons.
    prefixes = [(req.subject, q) for q in r3_bank.contexts(req.prompt)]
    prefix_phi = torch.einsum("lqd,eld->elq", r3_bank.capture_keys(model, tok, prefixes), duals)
    projected = clock(model)
    measured = {}
    for q in refs["views"].values():
        if q not in measured:
            measured[q] = positive(model, tok, req, q, groups, duals, values)
    rows = [measured[q] for q in refs["views"].values()]
    phi, b, subj = (torch.stack([row[j] for row in rows], -1) for j in range(3))
    phi[..., list(r5_rtep.PREFIX)] = prefix_phi
    fields.update(phi_pos=phi[:, None].expand_as(b), b_pos=b, b_pos_subj=subj)
    arrays = fn.numpy_fields(**fields)
    end = clock(model)
    count = sum(row[-1] for row in measured.values())
    timing = dict(native=ready-start, generation=generated-ready, keys=projected-generated,
                  positive=end-projected, request=end-start)
    meta = dict(case_id=req.id, subject=req.subject, target=req.target, quality=quality, **refs,
                native=stats, timing=timing, probe_backward_count=count,
                backward_count=count + sum(s["backward_count"] for row in stats.values() for s in row.values()),
                peak_vram_mb=max(peak(dev), *(s["peak_vram_mb"] for row in stats.values() for s in row.values())))
    return arrays, meta


def collect(tag, panel, root, device, resume):
    directory = root / panel / tag
    expected = stamp(tag, panel)
    pending = []
    for i in PANELS[panel]:
        path = directory / f"{i}.npz"
        if path.exists():
            if not resume:
                raise FileExistsError(f"{path} exists, use --resume")
            _, meta = read(path, expected)
            expected.update(identity=meta["identity"])
        else:
            pending.append(request(i))
    if not pending:
        return
    begin = perf_counter()
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(device)})
    if expected.get("identity", identity) != identity:
        raise ValueError("Changed checkpoint")
    expected.update(identity=identity)
    loaded = clock(model)
    bank = background(model, tok)
    setup = dict(load=loaded-begin, bank=clock(model)-loaded)
    prepared, times = prepare(model, tok, tag, pending)
    setup.update(times)
    setup_peak = peak(device_of(model))
    for j, req in enumerate(pending):
        a, meta = collect_request(model, tok, req, prepared, bank, R3 / panel / tag / f"{req.id}.npz")
        meta.update(expected, setup=setup, setup_requests=len(pending), setup_peak_vram_mb=setup_peak,
                    cold=j == 0)
        save(directory / f"{req.id}.npz", a, meta)
        print(f"{tag} {panel} {req.id} {j+1}/{len(pending)} {meta['timing']} {meta['ref_source']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=PHASE7_MODELS, required=True)
    parser.add_argument("--panel", choices=PANELS, default="pilot20")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    collect(args.model, args.panel, args.out, args.device, args.resume)


if __name__ == "__main__":
    main()
