"""Synchronized warm edit-and-commit benchmark. No diagnostic trajectories."""
import argparse
import fcntl
import json
import random
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from ..editors.rome_editor import ROMEEditor, rewrite_batch, rewrite_nll
from ..model_utils import (device_of, encode_completion, freeze_model, get_layer_module,
                           get_mlp_down_proj_name, hidden, module_hook, replace_hidden)
from ..weight_guard import WeightGuard
from . import data, dev100_runner as runner, probes_v2 as bank_io, replay, trajectory as tr
from .pilot_runner import _target, atomic, digest

METHODS = {"CORE-Loc-Top4": 4, "CORE-Loc-Top2": 2, "Strong-Fixed": 1}


def opt_final(model, tok, request, layer, editor, hp, cache):
    """Terminal-only counterpart of trajectory._optimize, with no checkpoint reads."""
    rome = editor == "rome"
    rewriting = [encode_completion(tok, model, p, request.target) for p in cache["prompts"]]
    batch = rewrite_batch(tok, rewriting, cache["kl_inputs"]["input_ids"])
    pos = [*cache["positions"], cache["kl_position"]]
    rows = torch.arange(len(pos), device=device_of(model))
    initial = cache["outputs"][layer][0] if rome else cache["layer_outputs"][layer]
    norm = initial.norm().clamp_min(1e-6 if rome else 1e-12)
    delta = torch.zeros_like(initial, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=hp.v_lr)

    def insert(module, args, output):
        states = hidden(output).clone()
        if rome:
            states[rows, pos] += delta.to(states.dtype)
        else:
            states[rows, pos] = (states[rows, pos].float() + delta).to(states.dtype)
        return replace_hidden(output, states)

    site = tr.down(model, layer) if rome else get_layer_module(model, layer)
    with freeze_model(model), module_hook(site, insert), torch.enable_grad():
        for step in range(hp.v_num_grad_steps):
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            loss = rewrite_nll(logits, rewriting)
            if step or not rome:
                current = logits[-1:, pos[-1]].float().log_softmax(-1)
                kl = F.kl_div(cache["kl_distr_init"], current, reduction="batchmean", log_target=True)
                loss = loss + hp.kl_factor * kl + hp.v_weight_decay * delta.norm() / norm.square()
            if (not rome and step == hp.v_num_grad_steps - 1) or (step and loss.item() < hp.v_stop_loss):
                break
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta.mul_((hp.clamp_norm_factor * norm / delta.norm().clamp_min(1e-12)).clamp_max(1))
    return delta.detach()


def production_edit(model, tok, request, editor, hp, layers, queries):
    args = model, tok, request
    cache = runner.w0_cache(*args, editor, hp, layers)
    duals = {l: tr.extract_editor_dual(*args, l, editor, hp, cache) for l in layers}
    deltas = {l: opt_final(*args, l, editor, hp, cache) for l in layers}
    winner = layers[0]
    if len(layers) > 1:
        kinds, batch = runner.probe_batch(*args, queries)
        base = batch.score(model)
        scores = {l: replay.eval_nonlinear_replay(model, tok, l, duals[l], deltas[l], batch)
                  for l in layers}
        winner = runner.winner(kinds, base, scores)
    ROMEEditor.apply_rank_one(tr.down(model, winner), duals[winner], deltas[winner])
    return winner


def measure(model, tok, request, editor, hp, layers, queries):
    names = [get_mlp_down_proj_name(model, l) + ".weight" for l in layers]
    # CPU snapshots avoid charging the restore buffers to deployment VRAM.
    with WeightGuard(model, names, allow_zero=True):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        layer = production_edit(model, tok, request, editor, hp, layers, queries)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
    return dict(winner=layer, warm_s=elapsed, peak_vram_bytes=peak)


def summarize(samples):
    def stats(values):
        p50, p90, p95 = np.percentile(values, [50, 90, 95])
        return dict(p50=float(p50), p90=float(p90), p95=float(p95), mean=float(np.mean(values)))

    fields = ("warm_s", "generation_s", "validation_s", "online_s", "peak_vram_bytes")
    return {m: {k: stats([s[m][k] for s in samples]) for k in fields} for m in METHODS}


def benchmark(tag, editor, bank):
    rank, _ = data.calibration(tag, editor)
    hp = data.load_hparams(tag, editor)
    model, tok = _target(tag)
    rng = random.Random(42)
    panel = data.pilot()
    samples = []
    ids = [data.EMP10[5], data.HIST10[5], *data.EMP10[:5], *data.HIST10[:5]]
    for j, i in enumerate(ids):
        request = runner.edit_request(panel[i])
        queries = bank_io.queries(bank, tag, i)
        timing = bank["records"][i]["timing"]
        generation = sum(timing[k]["seconds"] for k in bank_io.CALLS.values())
        validation = bank["backbones"][tag][i]["validation_seconds"]
        order = rng.sample(list(METHODS), len(METHODS))
        sample = dict(case_id=i, order=order)
        for method in order:
            k = METHODS[method]
            row = measure(model, tok, request, editor, hp, rank[:k], queries)
            gen, val = (generation, validation) if k > 1 else (0., 0.)
            sample[method] = dict(row, generation_s=gen, validation_s=val,
                                  online_s=row["warm_s"] + gen + val)
        if j >= 2:
            samples.append(sample)
    return dict(model=tag, editor=editor, bank_sha=digest(bank), warmups=ids[:2],
                samples=samples, summary=summarize(samples))


def publish(report):
    directory = bank_io.OUT / "timing"
    macro = directory / "macro.json"
    directory.mkdir(parents=True, exist_ok=True)
    # Concurrent cells must wait briefly for the aggregate, never drop a finished run.
    with macro.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / f"{report['model']}_{report['editor']}.json"
        atomic(path, json.dumps(report, allow_nan=False, indent=2))
        cells, samples = [], []
        for tag, editor in data.CELLS:
            source = directory / f"{tag}_{editor}.json"
            if source.exists():
                cell = json.loads(source.read_text())
                if cell["bank_sha"] == report["bank_sha"]:
                    cells.append(f"{tag}/{editor}")
                    samples.extend(cell["samples"])
        pooled = dict(bank_sha=report["bank_sha"], cells=cells, n=len(samples),
                      complete=len(cells) == len(data.CELLS), summary=summarize(samples))
        atomic(macro, json.dumps(pooled, allow_nan=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=data.PHASE7_MODELS, required=True)
    parser.add_argument("--editor", choices=data.EDITORS, required=True)
    args = parser.parse_args(argv)
    publish(benchmark(args.model, args.editor, bank_io.load_bank("dev100")))


if __name__ == "__main__":
    main()
