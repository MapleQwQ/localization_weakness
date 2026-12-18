"""Collect once per model and panel, then analyze the three frozen caches offline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..empirical.config import (PHASE7_MODELS, RESULTS_DIR, alphaedit_config_for,
                                load_model_bf16, rome_config_for)
from ..method_v9.trajectory import clock
from . import r2_functional as functional, r2_probes as probes
from .adapters import RankOneAdapter
from .probes import PANELS, request
from .runner import EDITORS, OUT as PHASE12, save

OUT = PHASE12 / "r2"


def signature():
    digest = sha256()
    for name in ("adapters", "functional", "r2_probes", "r2_functional", "r2_runner"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return digest.hexdigest()


def stamp(tag, panel):
    return dict(model=tag, panel=panel, signature=signature(), editors=list(EDITORS))


def read(path, expected):
    with np.load(path, allow_pickle=False) as cache:
        meta = json.loads(str(cache["meta"]))
        if meta["case_id"] != path.stem or any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Stale or invalid cache {path}")
        return {k: cache[k] for k in cache.files if k != "meta"}, meta


def collect_request(model, tokenizer, req, operators, *, bank=None):
    start = clock(model)
    arrays = {k: np.array([[getattr(op, k) for op in group] for group in operators], float)
              for k in ("tau_max", "frobenius")}
    for name, q in probes.positives(req.prompt).items():
        values = functional.positive(model, tokenizer, q, req.target, operators)
        arrays.update({name + "." + k: v for k, v in values.items()})
    ready = clock(model)
    target = int(arrays["bare.tokens"][0])

    def measure(family, prompt):
        seed = int.from_bytes(sha256(prompt.encode()).digest()[:8], "big")
        return functional.preservation(
            model, tokenizer, prompt, operators, seed=seed, intrusion=family == "sub",
            exclude=None if family == "bg" else target, bank=bank if family == "bg" else None)

    groups, quality = probes.build(model, tokenizer, req, measure)
    for family, rows in groups.items():
        for key in rows[0]:
            arrays[f"{family}.{key}"] = np.stack([row[key] for row in rows])
    return arrays, dict(case_id=req.id, quality=quality,
                        timing=dict(positive=ready-start, preservation=clock(model)-ready))


def collect(tag, panel, directory, device, resume):
    directory = directory / tag
    expected = stamp(tag, panel)
    existing, requests = {}, []
    for i in PANELS[panel]:
        path = directory / f"{i}.npz"
        if path.exists():
            if not resume:
                raise FileExistsError(f"{path} exists, use --resume")
            _, existing[i] = read(path, expected)
            expected.update(identity=existing[i]["identity"])
        else:
            requests.append(request(i))

    def manifest():
        path = directory / "meta.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(**expected, requests=existing), allow_nan=False, indent=2) + "\n")
        tmp.replace(path)

    if not requests:
        manifest()
        return
    begin = perf_counter()
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(device)})
    if existing and expected["identity"] != identity:
        raise ValueError("Changed checkpoint")
    expected.update(identity=identity)
    setup = dict(load=clock(model)-begin)
    cov = RESULTS_DIR / "cov_cache" / tag
    adapters = [RankOneAdapter("rome", rome_config_for(tag, cov)),
                RankOneAdapter("alphaedit", alphaedit_config_for(tag, cov))]
    prepared = {}
    for adapter in adapters:
        start = clock(model)
        prepared[adapter.editor] = adapter.prepare(model, tok, requests)
        setup[adapter.editor] = clock(model)-start
    bank = {}
    for j, req in enumerate(requests):
        start = clock(model)
        operators = [a.compute_first_displacement(model, tok, req, prepared=prepared[a.editor].pop(req.id))
                     for a in adapters]
        native = clock(model)-start
        arrays, meta = collect_request(model, tok, req, operators, bank=bank)
        meta["timing"].update(native=native, total=clock(model)-start)
        meta.update(expected, setup=setup, cold=j == 0, setup_requests=len(requests))
        save(directory / f"{req.id}.npz", arrays, meta)
        existing[req.id] = meta
        manifest()
        print(f"{tag} {panel} {req.id} {j+1}/{len(requests)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("collect")
    run.add_argument("--model", choices=PHASE7_MODELS, required=True)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--resume", action="store_true")
    for sub in (run, commands.add_parser("analyze")):
        sub.add_argument("--panel", choices=PANELS, default="fresh20")
        sub.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    directory = args.out / args.panel
    if args.command == "collect":
        collect(args.model, args.panel, directory, args.device, args.resume)
    else:
        from .r2_evaluate import analyze_panel
        return analyze_panel(args.panel, directory)


if __name__ == "__main__":
    main()
