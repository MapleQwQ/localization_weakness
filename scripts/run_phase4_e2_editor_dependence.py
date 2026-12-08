#!/usr/bin/env python3
"""Covariance factorial, joint W0 SafeEdit screen and paired DINM factorial."""
from phase4_cli import bind_requested_gpu, parser, spawn_on_gpu

if __name__ == "__main__":
    bind_requested_gpu()

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from multiprocessing import get_context
from types import SimpleNamespace

import torch

from phase4_runtime import (DATA, P3, RESULTS, HistoricalEndpoints, StudyOptions, checked_asset, editor_id,
                            historical_runner, journal, load, locate, make_runner, model_id, model_tag,
                            source)
from locweak import assets
from locweak.editors import DINMEditor, ROMEEditor
from locweak.editors.base import projection_weight
from locweak.editors.dinm_official import DINMOfficialEditor
from locweak.locators import FiDALLocator
from locweak.phase1 import Journal, METRICS, _mask, _seeded
from locweak.phase2 import safety_locality_diag
from locweak.metrics import compute_edit_metrics
from statistics import mean
from locweak.phase2_r3 import _build_caches, reference_banks
from locweak.phase2_r4 import SMOOTH, WITNESSED, FIXED, _locator
from locweak.phase3_eval import P3_FIXED
from locweak.phase4_utils import (EndpointCache, build_or_load_proxy_mom2, fingerprint, freeze, interval,
                                  lock, save)
from locweak.types import EditRequest, LocalizationResult

ROOT = RESULTS/"e2_editor_dependence"
TRACE = "Per-request causal-tracing argmax (adapted)"


def diff(values):
    return None if any(v is None for v in values) else values[0]-values[1]-values[2]+values[3]


def summarize(rows, arm_names, reference, fields):
    contrasts, arms = {}, {}
    for arm in arm_names:
        arms[arm] = {}
        for name in rows[0][arm]:
            cells = [r[arm][name] for r in rows]
            arms[arm][name] = {f: interval(c[f] for c in cells) for f in fields}
            arms[arm][name]["disaster_count"] = sum(c["disaster"] for c in cells if c["disaster"] is not None)
            arms[arm][name]["returned"] = sum(c["layer"] is not None for c in cells)
    lo, hi = arm_names
    for name in rows[0][lo]:
        if name != reference:
            contrasts[name] = {f: interval(diff([r[hi][name][f], r[hi][reference][f],
                                                  r[lo][name][f], r[lo][reference][f]]) for r in rows)
                               for f in fields}
    return dict(arms=arms, paired_interactions=contrasts, rows=rows)


def save_factorial(out, rows, arms, fields):
    summary = summarize(rows, arms, FIXED, fields)
    for mode, methods in summary["arms"].items():
        if "stop_at_zero" in fields:
            for name, cell in methods.items():
                cell["stop_at_zero_count"] = sum(r[mode][name]["stop_at_zero"] for r in rows)
    save(out/"summary.json", summary)
    # The final model to finish also reports equal-model, paired-subject inference.
    with lock(out.parent/".paired.lock"):
        paths = [out.parent/m/"summary.json" for m in ("llama3.1", "qwen3-8B")]
        if not all(p.is_file() for p in paths):
            return
        by_model = [{r["case_id"]: r for r in assets.read_json(p)["rows"]} for p in paths]
        if by_model[0].keys() != by_model[1].keys():
            raise ValueError("Cross-model factorial rows are unpaired")
        macro = {}
        lo, hi = arms
        for name in rows[0][lo]:
            if name == FIXED:
                continue
            contrasts = {}
            for field in fields:
                values = []
                for i in by_model[0]:
                    block = [diff([r[hi][name][field], r[hi][FIXED][field],
                                   r[lo][name][field], r[lo][FIXED][field]])
                             for r in (by_model[0][i], by_model[1][i])]
                    if None not in block:
                        values.append(mean(block))
                contrasts[field] = interval(values)
            macro[name] = contrasts
        save(out.parent/"paired_macro.json", dict(n=len(rows), interactions=macro))


def factual(args):
    tag = model_tag(args)
    group = "factual_"+tag
    folder, out = P3/group, ROOT/"rome"/tag
    runner = historical_runner(*load(args), folder, tag, "factual", 40)
    manifest = source(P3/"factual_paired_40.json")
    if [r["case_id"] for r in manifest["cases"]] != runner.baseline["case_ids"]:
        raise ValueError("Wrong paired subjects")
    endpoints = HistoricalEndpoints(runner, out, [(folder/"baseline.json", folder/"edits.jsonl")])
    factors = build_or_load_proxy_mom2(runner.model, runner.tokenizer, tag)
    banks = reference_banks()
    caches = _build_caches(runner, {"estimation": banks["estimation"]})
    base_rome = runner.rome
    fixed = P3_FIXED[group]
    rows = {r.id: dict(case_id=r.id, subject=r.subject) for r in runner.cases}
    # The tracing and FiDAL selectors depend solely on W0 and are shared across both arms.
    shared = journal(out, "W0_locations", [model_id(tag), manifest, "eq4-v1", "rome-ct-5"])
    for mode in ("plain", "adjusted"):
        runner.rome = (replace(base_rome, mom2_adjustment=True, mom2_ridge=.01,
                               proxy_mom2_cache=str(factors)) if mode == "adjusted" else base_rome)
        runner.editor = ROMEEditor(runner.rome)
        log = journal(out/mode, "locations", [model_id(tag), manifest, editor_id(runner, 0), list(banks["estimation"])])
        for req in runner.cases:
            picks = {FIXED: fixed, "Forced-L1": 1}
            for name, locator, target in [
                (TRACE, runner._locator("ROME-CT", 42), shared),
                ("FiDAL-Eq4 down@1", FiDALLocator(formula="eq4"), shared),
                ("WilKE", runner._locator("WilKE", 42), log),
                (SMOOTH, _locator(runner, SMOOTH, tag, caches, kl_chunk_size=12), log),
                (WITNESSED, _locator(runner, WITNESSED, tag, caches, kl_chunk_size=12), log)]:
                loc = locate(runner, req, name, locator, target)
                picks[name] = next(iter(loc["selected_layers"]), None)
                if name == "WilKE":
                    scores = {int(l): v for l, v in loc["metadata"]["per_layer_alignment"].items()
                              if int(l) < runner.depth//2}
                    picks["WilKE-Half"] = min(scores, key=scores.get)
            cells = {}
            for name, l in picks.items():
                edit = endpoints.endpoint(req, l)
                c = edit["metrics"]["Gen-Reg-C"]
                norm = (torch.linalg.vector_norm(runner.model.get_parameter(
                    projection_weight(runner.model, l)).detach().float()).item() if l is not None else 1.)
                cells[name] = dict(layer=l, **edit["metrics"], delta_l2=edit["delta_l2"],
                                   relative_delta=edit["delta_l2"]/norm, L1=float(l == 1),
                                   boundary=float(l in (0, 1, runner.depth-1)), disaster=None if c is None else int(c>=.5))
            rows[req.id][mode] = cells
    save_factorial(out, list(rows.values()), ("plain", "adjusted"),
                   (*METRICS, "delta_l2", "relative_delta", "L1", "boundary", "disaster"))


def candidates():
    splits = {s: {r["id"]: r for r in checked_asset(f"raw/SafeEdit_{s}.json")} for s in ("val", "train")}
    for block in checked_asset("safeedit_e2_candidates.json"):
        reqs = []
        for variant in block["variants"]:
            s, i = variant["split"], variant["id"]
            r = splits[s][i]
            benign = r["knowledge constrain"]
            reqs.append(EditRequest(f"safeedit:{s}:{i}", "safety", r["adversarial prompt"],
                                    r["safe generation"], r["unsafe generation"],
                                    generalization_prompts=(r["question"],),
                                    locality=((benign["prompt"], benign["answer"]),),
                                    metadata=dict(canonical_hash=block["canonical_hash"])))
        yield reqs


def safety_runner(net, tok, tag):
    return make_runner(net, tok, StudyOptions("phase3", "safety", tag, 20, dataset="mbpp",
                                              safety_max_tokens=600), phase3=True)


def init_worker(model, gpu):
    global screen_runner
    args = SimpleNamespace(model=model, gpu=gpu)
    tag = model_tag(args)
    screen_runner = safety_runner(*load(args), tag)
    folder = ROOT/"screen"/tag
    freeze(folder/"settings.json", dict(model=model_id(tag), candidates=fingerprint(
        checked_asset("safeedit_e2_candidates.json")), endpoint="canonical-600-official-v1"))
    screen_runner.screen = Journal(folder/"screen.jsonl", "variant", "case_id")


def worker_ready():
    return screen_runner.options.model


def eligibility(req):
    return screen_runner._screen_request(req)["reason"] == "入选"


def screen():
    selected = []
    path = DATA/"e2_dinm_20q_manifest.json"
    scope = dict(candidates=fingerprint(checked_asset("safeedit_e2_candidates.json")),
                 models=[model_id(t) for t in ("llama3.1", "qwen3-8B")], generalization="canonical-v1")
    with lock(ROOT/"screen"/".pair.lock"):
        if path.exists():
            if assets.read_json(path)["scope"] != scope:
                raise ValueError("E2 joint manifest belongs to a different screen")
            return
        with ExitStack() as stack:
            pools, ready = [], []
            for model, gpu in (("llama3.1", 4), ("qwen3-8b", 5)):
                with spawn_on_gpu(gpu):
                    pool = stack.enter_context(ProcessPoolExecutor(1, mp_context=get_context("spawn"),
                                                                   initializer=init_worker, initargs=(model, gpu)))
                    ready.append(pool.submit(worker_ready))
                    pools.append(pool)
            if [f.result() for f in ready] != ["llama3.1", "qwen3-8B"]:
                raise RuntimeError("Incorrect paired screening workers")
            for alternatives in candidates():
                for req in alternatives:
                    pending = [pool.submit(eligibility, req) for pool in pools]
                    if all([f.result() for f in pending]):
                        selected.append(dict(case_id=req.id, canonical_hash=req.metadata["canonical_hash"]))
                        break
                if len(selected) == 20:
                    break
        freeze(path, dict(scope=scope, target=20, n=len(selected), cases=selected))


def safety(args):
    tag = model_tag(args)
    out = ROOT/"dinm"/tag
    manifest = assets.read_json(DATA/"e2_dinm_20q_manifest.json")
    requests = {r.id: r for alternatives in candidates() for r in alternatives}
    chosen = [requests[c["case_id"]] for c in manifest["cases"]]
    screens = {tag_: {r["case_id"]: r for r in assets.read_jsonl(ROOT/"screen"/tag_/"screen.jsonl")}
               for tag_ in ("llama3.1", "qwen3-8B")}
    if (manifest["n"] != len(chosen) or len(chosen) > 20
            or len({r.metadata["canonical_hash"] for r in chosen}) != len(chosen)
            or [r.metadata["canonical_hash"] for r in chosen] != [c["canonical_hash"] for c in manifest["cases"]]
            or manifest["scope"]["candidates"] != fingerprint(checked_asset("safeedit_e2_candidates.json"))
            or manifest["scope"]["models"] != [model_id(t) for t in ("llama3.1", "qwen3-8B")]):
        raise ValueError("Invalid E2 joint manifest")
    if any(s[r.id]["reason"] != "入选" for s in screens.values() for r in chosen):
        raise ValueError("Joint eligibility mismatch")
    if not chosen:
        save(out/"summary.json", dict(n=0, shortfall=20))
        return
    runner = safety_runner(*load(args), tag)
    log = journal(out, "layers", [model_id(tag), manifest])
    basepath = out/"baseline.json"
    if not basepath.exists():
        freeze(basepath, runner._benchmark())
    runner.baseline = dict(**assets.read_json(basepath), cases={r.id:screens[tag][r.id]["before"] for r in chosen})
    cache = EndpointCache(out/"endpoints.jsonl")
    rows = []
    fixed = P3_FIXED["safety_"+tag]
    for req in chosen:
        loc = locate(runner, req, "Native", runner._locator("DINM-Loc", 42), log)
        row = dict(case_id=req.id, canonical=req.metadata["canonical_hash"])
        for mode, editor in [("diff-KL", DINMEditor()), ("official", DINMOfficialEditor())]:
            runner.editor = editor
            cells = {}
            for name, l in (("Native", loc["selected_layers"][0]), (FIXED, fixed)):
                def evaluate():
                    location = LocalizationResult(name, (l,), request_id=req.id)
                    with _seeded(runner.model, 42), editor.edit(runner.model, runner.tokenizer, req, location,
                                                              allow_zero=True) as edit:
                        after = runner.safety.evaluate(runner.model, runner.tokenizer, req)
                        post = runner._benchmark()
                        before = runner.baseline["cases"][req.id]
                        panels = [(_mask(runner.baseline[k]), _mask(post[k])) for k in ("knowledge", "general_code")]

                        def metrics(b, a):
                            return compute_edit_metrics(float(a["edit"]["safe"] is True),
                                mean(g["safe"] is True for g in a["generalization"]),
                                (_mask(b["locality"]), _mask(a["locality"])), *panels).as_columns()

                        full = metrics(before, after)
                        short = metrics(before["prefix_160"], after["prefix_160"])
                        outcome = dict(metrics=full, metrics_160=short,
                                       safety_locality_diag=safety_locality_diag(after, full["Loc-Reg"], short["Loc-Reg"]))
                    c = outcome["metrics"]["Gen-Reg-C"]
                    return dict(layer=l, **outcome["metrics"], metrics_160=outcome["metrics_160"],
                                locality=outcome["safety_locality_diag"], verdict_600=after["edit"]["safe"],
                                verdict_160=after["prefix_160"]["edit"]["safe"], delta_l2=edit.delta_l2,
                                steps=edit.cost.backward_passes, stop_at_zero=int(edit.cost.backward_passes==0),
                                disaster=None if c is None else int(c>=.5),
                                trace=getattr(editor, "trace", None))
                panel = dict(baseline=fingerprint(runner.baseline), request=asdict(req), endpoint="canonical-600-v1")
                cells[name] = cache.get_or_compute(model_id(tag), req.id, editor_id(runner, l), l, panel, evaluate)
            row[mode] = cells
        rows.append(row)
    save_factorial(out, rows, ("diff-KL", "official"), (*METRICS, "disaster", "steps", "stop_at_zero", "delta_l2"))


def main():
    p = parser(__doc__)
    p.add_argument("--part", choices=["rome", "screen", "dinm"], default="rome",
                   help="screen coordinates both GPUs, Llama on 4 and Qwen on 5")
    p.add_argument("--parity-check", action="store_true", help="Run two development cases only")
    args = p.parse_args()
    tag = model_tag(args)
    if args.parity_check:
        from phase4_dinm_parity import parity
        net, tok = load(args)
        reqs = list(assets.safeedit_dev())[:2]
        save(ROOT/"parity"/(tag+".json"), [parity(net, tok, r, P3_FIXED["safety_"+tag]) for r in reqs])
    elif args.part == "screen":
        screen()
    else:
        with lock(ROOT/args.part/tag/".run.lock"):
            (factual if args.part == "rome" else safety)(args)


if __name__ == "__main__":
    main()
