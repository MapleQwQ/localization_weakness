"""Collect W0 responses once per model. Run analyze after all three collections."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..assets import ROOT
from ..empirical.config import (PHASE7_MODELS, RESULTS_DIR, alphaedit_config_for,
                                load_model_bf16, rome_config_for)
from ..method_v9.trajectory import clock
from . import functional, probes, scoring
from .adapters import RankOne, RankOneAdapter

OUT = ROOT / "results/phase12_method_v4"
EDITORS = ("rome", "alphaedit")


def signature():
    digest = sha256()
    for name in ("probes", "adapters", "functional", "runner"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return digest.hexdigest()


def collect_request(model, tok, req, correct, operators, *, relpara=True):
    """One editor axis shared across all caches. No model parameter writes."""
    times = dict(forward=0., ecpt=0., crt=0., crt_r4=0., para=0.)
    begin = clock(model)
    selected = probes.donors(req.id, correct)
    queries = {k: (q, req.target) for k, q in probes.contexts(req.prompt).items()}
    queries.update({k: probes.preservation_text(i) for k, i in zip(scoring.PRES, selected, strict=True)})
    if relpara:
        queries["para"] = probes.relation_ablation(req.id), req.target
    arrays = {key: np.array([[getattr(op, key) for op in group] for group in operators])
              for key in ("tau_max", "beta_max", "frobenius")}
    # v1 is an audit artifact specific to rank-one operators. The shared
    # derivative engine and scores do not require a rank-one factorization.
    if all(isinstance(op, RankOne) for group in operators for op in group):
        arrays["v1"] = torch.stack([torch.stack([op.v1 for op in group])
                                    for group in operators]).cpu().numpy()
    ready = clock(model)
    times["pack"] = ready - begin
    old, old_ids = probes.greedy_answer(model, tok, req.prompt, req.target)
    times["teacher"] = clock(model) - ready
    diagnostics = {}
    for name, (q, answer) in queries.items():
        target = None
        if name in scoring.POS:
            start = clock(model)
            t = functional.teacher(model, tok, req, old, q)
            diagnostics[name] = t.diagnostics
            target = t.vector
            times["teacher"] += clock(model) - start
        values, timing = functional.measure(model, tok, q, answer, operators,
                                            target=target, crt=name != "para")
        arrays.update({f"{name}.{k}": v for k, v in values.items()})
        if name == "para":
            times["para"] = sum(timing.values())
        else:
            for key, seconds in timing.items():
                times[key] += seconds
    return arrays, dict(case_id=req.id, donors=selected, correct=correct, greedy_ids=old_ids,
                        teacher=diagnostics, timing=times)


def save(path, arrays, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, meta=json.dumps(meta, allow_nan=False), **arrays)
    tmp.replace(path)


def read(path, stamp):
    with np.load(path, allow_pickle=False) as cache:
        meta = json.loads(str(cache["meta"]))
        if (any(meta[k] != v for k, v in stamp.items()) or meta["case_id"] != path.stem
                or probes.donors(path.stem, meta["correct"]) != meta["donors"]):
            raise ValueError(f"Stale or invalid cache {path}")
        return {k: cache[k] for k in cache.files if k != "meta"}, meta


def collect(tag, panel, directory, device, resume, relpara):
    stamp = dict(model=tag, panel=panel, signature=signature(), editors=list(EDITORS), relpara=relpara)
    requests = []
    existing = []
    for i in probes.PANELS[panel]:
        path = directory / tag / f"{i}.npz"
        if path.exists():
            if not resume:
                raise FileExistsError(f"{path} exists, use --resume")
            existing.append(read(path, stamp)[1])
        else:
            requests.append(probes.request(i))
    if not requests:
        return
    begin = perf_counter()
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(device)})
    loaded = clock(model)
    correct = probes.base_correctness(model, tok)
    if any(m["identity"] != identity or m["correct"] != correct for m in existing):
        raise ValueError("Changed checkpoint or W0 preservation bank")
    setup = dict(load=loaded - begin, bank=clock(model) - loaded)
    cov = RESULTS_DIR / "cov_cache" / tag
    adapters = [RankOneAdapter("rome", rome_config_for(tag, cov)),
                RankOneAdapter("alphaedit", alphaedit_config_for(tag, cov))]
    prepared = {}
    for adapter in adapters:
        start = clock(model)
        prepared[adapter.editor] = adapter.prepare(model, tok, requests)
        setup[adapter.editor] = clock(model) - start
    for j, req in enumerate(requests):
        start = clock(model)
        operators, native = [], {}
        for adapter in adapters:
            tick = clock(model)
            operators.append(adapter.compute_first_displacement(
                model, tok, req, prepared=prepared[adapter.editor].pop(req.id)))
            native[adapter.editor] = clock(model) - tick
        arrays, meta = collect_request(model, tok, req, correct, operators, relpara=relpara)
        times = meta["timing"]
        times.update(native, total=clock(model) - start)
        # Both policies share the native updates and query forwards. These
        # timings overlap and must not be summed. Cold includes panel setup.
        shared = sum(native.values()) + times["forward"]
        times["ECPT"] = shared + times["ecpt"]
        times["CRT-R4"] = shared + times["teacher"] + times["crt_r4"]
        times["CRT-R8"] = shared + times["teacher"] + times["crt"]
        meta.update(stamp, setup=setup, setup_requests=len(requests), cold=j == 0, identity=identity)
        save(directory / tag / f"{req.id}.npz", arrays, meta)
        print(f"{tag} {panel} {req.id} {j+1}/{len(requests)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("collect")
    run.add_argument("--model", choices=PHASE7_MODELS, required=True)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--no-relpara", action="store_true", help="Skip the separate relation ablation")
    for sub in (run, subs.add_parser("analyze")):
        sub.add_argument("--panel", choices=probes.PANELS, default="fresh20")
        sub.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    directory = args.out / args.panel
    if args.command == "collect":
        collect(args.model, args.panel, directory, args.device, args.resume, not args.no_relpara)
    else:
        from .evaluate import analyze_panel
        analyze_panel(args.panel, directory)


if __name__ == "__main__":
    main()
