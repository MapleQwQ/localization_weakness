"""Collect frozen all-layer RET evidence for one model and panel.

Run from the repository root in Bash. The numerical gate uses one GPU.

    export PYTHONPATH=src
    PY=/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python
    for model in gpt-j-6b llama3.1 qwen3-8B; do
        CUDA_VISIBLE_DEVICES=4 "$PY" -m locweak.method_v12.r4_verify --model "$model"
    done

Inspect results/phase12_method_v4/r4/verify/*.json before collection. Each
verify command exits nonzero on failure. To collect and evaluate Fresh-20
after the audit, define the following function in the same shell.

    collect_ret_panel() (
        set -e
        models=(gpt-j-6b llama3.1 qwen3-8B)
        pids=()
        for i in 0 1 2; do
            CUDA_VISIBLE_DEVICES=$((4+i)) "$PY" -m locweak.method_v12.r4_runner --model "${models[i]}" --panel "$1" --resume &
            pids+=("$!")
        done
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        exit "$failed"
    )
    collect_ret_panel fresh20 && "$PY" -m locweak.method_v12.r4_evaluate --panel fresh20

Later, reuse the same options for Rep-60. Its report includes Rep-38.

    collect_ret_panel rep60 && "$PY" -m locweak.method_v12.r4_evaluate --panel rep60
    "$PY" -m locweak.method_v12.r4_evaluate --panel dev80
"""
import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from ..empirical.config import (PHASE7_MODELS, RESULTS_DIR, alphaedit_config_for,
                                load_model_bf16, rome_config_for)
from ..method_v9.trajectory import clock
from ..model_utils import device_of, get_mlp_down_proj_name, get_num_layers, tokenize
from . import r2_functional as fn, r2_probes as probes, r3_bank, r4_ret
from .adapters import RankOneAdapter
from .functional import margin
from .probes import PANELS, request
from .r2_runner import read as read_npz
from .runner import EDITORS, OUT as PHASE12, save

OUT = PHASE12 / "r4"
R3 = PHASE12 / "r3"


def stamp(tag, panel, attr=False):
    digest = sha256()
    for name in ("adapters", "functional", "r2_probes", "r2_functional", "r3_bank", "r4_ret",
                 "r4_runner", "../method_v9/trajectory", "../editors/rome_editor",
                 "../empirical/alphaedit_editor", "../empirical/config"):
        digest.update((Path(__file__).parent / (name + ".py")).read_bytes())
    return dict(model=tag, panel=panel, editors=list(EDITORS), signature=digest.hexdigest(), attr=attr)


def read(path, expected):
    a, meta = read_npz(path, expected)
    e, s, depth = a["tau_max"].shape
    t = a["mask"].shape[-1]
    shapes = dict(m0_pos=(4, t), T_pos=(e, s, 4, depth, t), mask=(4, t), tokens=(4, t),
                  tau_max=(e, s, depth), frobenius=(e, s, depth))
    for f, n in (("bg", 20), ("sub", 4), ("attr", 2)):
        if f != "attr" or meta["attr"]:
            shapes["m0_neg_" + f] = (n,)
            shapes["T_neg_" + f] = (e, s, n, depth)
            shapes["old_id_" + f] = (n,)
    if ((e, s) != (len(EDITORS), 3) or a.keys() != shapes.keys()
            or any(a[k].shape != v for k, v in shapes.items())
            or a["mask"].dtype != bool or not a["mask"].any(-1).all()
            or not np.array_equal(a["mask"], a["tokens"] >= 0)):
        raise ValueError(f"Malformed cache {path}")
    return a, meta


def views(req):
    sources = []
    for q in r3_bank.contexts(req.prompt):
        probes.subject_span(q, req.subject)
        sources.append(replace(req, prompt=q))
    return sources


def prepare(model, tok, tag, requests):
    """The historical adapter indexes solely by id. Scope temporary keys to prepare.

    Neither editor uses id to construct its cache. Native computation below
    receives the original id. Keep historical source files and signatures intact.
    """
    cov = RESULTS_DIR / "cov_cache" / tag
    adapters = (RankOneAdapter("rome", rome_config_for(tag, cov)),
                RankOneAdapter("alphaedit", alphaedit_config_for(tag, cov)))
    batch = [replace(view, id=f"{req.id}/{i}") for req in requests
             for i, view in enumerate(views(req))]
    prepared, timing = [], {}
    for adapter in adapters:
        start = clock(model)
        prepared.append(adapter.prepare(model, tok, batch))
        timing[adapter.editor] = clock(model) - start
    return adapters, prepared, timing


def native(model, tok, req, adapters, prepared):
    """Editor-major groups, then source, each in physical layer order."""
    groups = []
    for adapter, cache in zip(adapters, prepared, strict=True):
        for i, view in enumerate(views(req)):
            ready = cache.pop(f"{req.id}/{i}")
            if ready[0]["prompts"][0] != view.prompt:
                raise ValueError("Native source cache mismatch")
            groups.append(adapter.compute_first_displacement(model, tok, view, prepared=ready))
    return groups


def source_diagnostics(groups):
    """Report differences without requiring every layer to vary (e.g. a zero projector)."""
    result = {}
    for e, editor in enumerate(EDITORS):
        ops = groups[3*e:3*e+3]
        result[editor] = {}
        for field in ("dual", "v1"):
            values = torch.stack([torch.stack([getattr(op, field) for op in group]) for group in ops])
            result[editor][field] = {}
            for i, j in ((0, 1), (0, 2), (1, 2)):
                diff = values[i] - values[j]
                changed = torch.isfinite(diff).all(-1) & (diff != 0).any(-1)
                result[editor][field][f"{i}-{j}"] = int(changed.sum())
    return result


def greedy(model, tok, text, groups):
    ids = tokenize(tok, model, text).input_ids
    with fn.graph(model, groups) as vjp:
        z = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        old = z.detach().argmax()
        m = margin(z, old)
        pairs = vjp(m)
    return int(old), float(m.detach()), pairs


@dataclass
class Bank:
    sites: tuple
    old: np.ndarray
    base: np.ndarray
    layers: list

    def contract(self, groups):
        """Batched RankOne.contract across sources and prompts, one layer on device."""
        rows = []
        for site, (keys, grads), ops in zip(self.sites, self.layers, zip(*groups, strict=True), strict=True):
            if any(op.sites != (site,) for op in ops):
                raise ValueError("Bank requires one aligned linear placement per physical layer")
            duals = torch.stack([op.dual for op in ops])
            values = torch.stack([op.v1 for op in ops])
            activation = keys.to(duals) @ duals.T
            response = grads.to(values) @ values.T
            rows.append((activation * response).sum(1).T)
        return torch.stack(rows, -1).cpu().numpy()


def background(model, tok, count=20):
    sites = tuple(get_mlp_down_proj_name(model, j) for j in range(get_num_layers(model)))
    bank = Bank(sites, np.empty(count, np.int64), np.empty(count, np.float32), [])
    captures = []
    # W0 keys and adjoints are already in model precision before graph's upcast.
    dtype = next(model.parameters()).dtype
    for b, (_, text) in enumerate(r3_bank.UNIV20[:count]):
        bank.old[b], bank.base[b], pairs = greedy(model, tok, text, [[bank]])
        captures.append({s: tuple(x[0].to(device="cpu", dtype=dtype) for x in pair)
                         for s, pair in pairs.items()})
    for site in sites:
        bank.layers.append(tuple(pad_sequence([p[site][j] for p in captures], batch_first=True)
                                 for j in range(2)))
    return bank


def substitutions(model, tok, req, path):
    left, right = probes.subject_span(req.prompt, req.subject)

    def substitute(name):
        return req.prompt[:left] + name + req.prompt[right:]

    if path.exists():
        _, meta = read_npz(path, dict(model=path.parent.name, panel=path.parent.parent.name))
        quality = meta["quality"]
        records = quality["probes"]
        if len(records) != 4 or any(r["prompt"] != substitute(r["subject"]) for r in records):
            raise ValueError(f"Invalid Round 3 substitutions {path}")
        for r in records:
            probes.subject_span(r["prompt"], r["subject"])
        return dict(origin="r3", probes=records, r3_collisions=quality["collisions"])
    line = probes.generate(model, tok, req.subject)
    records = []
    for source, name in probes.candidates(req.subject, line):
        text = substitute(name)
        try:
            probes.subject_span(text, name)
        except ValueError:
            continue
        records.append(dict(subject=name, prompt=text, source=source))
        if len(records) == 4:
            return dict(origin="generated", probes=records, generation=line)
    raise ValueError(f"Insufficient substitutions for {req.id}")


def pack_positive(rows):
    t = max(len(row["tokens"]) for row in rows)

    def pad(row, key, fill=0):
        x = row[key]
        return np.pad(x, [(0, 0)]*(x.ndim-1) + [(0, t-x.shape[-1])], constant_values=fill)
    tokens = np.stack([pad(r, "tokens", -1) for r in rows])
    return dict(tokens=tokens, mask=tokens >= 0, m0_pos=np.stack([pad(r, "m") for r in rows]),
                T_pos=np.stack([pad(r, "a") for r in rows], axis=1))


def measure(model, tok, req, groups, bank, sub_path, *, attr=False, diagnostic=True):
    """One shared graph per query, one scalar VJP per target token."""
    start = clock(model)
    texts = list(probes.positives(req.prompt).values())[:4 if diagnostic else 3]
    a = pack_positive([fn.positive(model, tok, q, req.target, groups) for q in texts])
    for key in ("tau_max", "frobenius"):
        a[key] = np.array([[getattr(op, key) for op in ops] for ops in groups])
    positive = clock(model)
    a.update(old_id_bg=bank.old, m0_neg_bg=bank.base, T_neg_bg=bank.contract(groups))
    bg = clock(model)
    quality = substitutions(model, tok, req, sub_path)
    negatives = dict(sub=[p["prompt"] for p in quality["probes"]])
    if attr:
        negatives["attr"] = list(probes.attributes(req.subject)[:2])
    for family, prompts in negatives.items():
        old, base, pred = [], [], []
        for text in prompts:
            token, m, pairs = greedy(model, tok, text, groups)
            old.append(token)
            base.append(m)
            pred.append(r4_ret.contract(pairs, groups))
        a["old_id_" + family] = np.array(old)
        a["m0_neg_" + family] = np.array(base, np.float32)
        a["T_neg_" + family] = torch.stack(pred, 1).cpu().numpy()
    for p, token in zip(quality["probes"], a["old_id_sub"], strict=True):
        if "old_id" in p:
            p["r3_old_id"] = p["old_id"]
        p.update(old_id=int(token), collision=bool(token == a["tokens"][0, 0]))
    quality["collisions"] = sum(p["collision"] for p in quality["probes"])
    for key, x in list(a.items()):
        if key.startswith("T_") or key in ("tau_max", "frobenius"):
            a[key] = x.reshape(len(EDITORS), 3, *x.shape[1:])
    changed = source_diagnostics(groups)
    timing = dict(positive=positive-start, background=bg-positive, negatives=clock(model)-bg)
    count = int(a["mask"].sum()) + sum(map(len, negatives.values()))
    return a, dict(case_id=req.id, subject=req.subject, target=req.target, eval_view=texts,
                   bg=[q for _, q in r3_bank.UNIV20[:len(bank.old)]], negative_prompts=negatives,
                   quality=quality, timing=timing, probe_backward_count=count, distinct_layers=changed)


def collect(tag, panel, root, device, resume, attr):
    directory = root / panel / tag
    expected = stamp(tag, panel, attr)
    pending = []
    for i in PANELS[panel]:
        path = directory / f"{i}.npz"
        if path.exists():
            if not resume:
                raise FileExistsError(f"{path} exists, use --resume")
            a, meta = read(path, expected)
            if a["tau_max"].shape[-1] != PHASE7_MODELS[tag].depth:
                raise ValueError(f"Incomplete cache {path}")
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
    adapters, prepared, times = prepare(model, tok, tag, pending)
    setup.update(times)
    dev = device_of(model)
    for j, req in enumerate(pending):
        if j and dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        start = clock(model)
        groups = native(model, tok, req, adapters, prepared)
        ready = clock(model)
        a, meta = measure(model, tok, req, groups, bank, R3 / panel / tag / f"{req.id}.npz", attr=attr)
        failures = {e: [k for k, result in r4_ret.score_all(a, e).items() if result.layer is None]
                    for e in EDITORS}
        meta["timing"].update(native=ready-start, request=clock(model)-start)
        meta.update(expected, setup=setup, setup_requests=len(pending), cold=j == 0,
                    backward_count=meta["probe_backward_count"] + len(groups),
                    setup_backward_count=len(bank.old), localization_failures=failures,
                    peak_vram_mb=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type == "cuda" else 0.)
        save(directory / f"{req.id}.npz", a, meta)
        print(f"{tag} {panel} {req.id} {j+1}/{len(pending)} {meta['timing']} failures={failures}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=PHASE7_MODELS, required=True)
    parser.add_argument("--panel", choices=PANELS, default="fresh20")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--attr2", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    collect(args.model, args.panel, args.out, args.device, args.resume, args.attr2)


if __name__ == "__main__":
    main()
