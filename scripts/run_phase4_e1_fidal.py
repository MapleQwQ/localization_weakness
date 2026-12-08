#!/usr/bin/env python3
"""Recompute FiDAL on frozen controlled requests and join complete scan profiles."""
from phase4_cli import bind_requested_gpu, parser

if __name__ == "__main__":
    bind_requested_gpu()

from collections import defaultdict
from statistics import mean

from phase4_runtime import (RESULTS, ROOT, HistoricalEndpoints, historical_runner, journal, load,
                            locate, model_id, model_tag, source)
from locweak.locators.fidal_loc import FiDALLocator
from locweak.metrics import compute_spearman_rho, compute_top_k_hit_adjusted
from locweak.phase2_r2 import canonical_key
from locweak.phase3_eval import P3_FIXED
from locweak.phase4_utils import lock, save
from phase15_cpu_audit import holm_adjust, multi_permutation_delta_swap, paired_bootstrap_and_wilcoxon


def average(values):
    clean = [v for v in values if v is not None]
    return dict(n=len(clean), mean=mean(clean) if clean else None)


def scans(folder, scores, controlled, depth):
    base = source(folder/"baseline.json")
    ids = base["case_ids"]
    assert len(ids) == len(set(ids)) == 20 and set(ids) <= set(controlled)
    profiles = defaultdict(dict)
    for r in source(folder/"layer_profiles.jsonl"):
        profiles[r["case_id"]][r["layer"]] = r["metrics"]["H-Score"]
    rows, picks = [], {}
    for i in ids:
        h, s = profiles[i], scores[i]
        assert set(h) == set(s) == set(range(depth))
        l = picks[i] = max(s, key=s.get)
        raw, tie, pos, gap = compute_top_k_hit_adjusted(l, h)
        rows.append(dict(case_id=i, layer=l, boundary=l in (0, 1, depth-1), H=h[l], gap=gap,
                         R=raw, T=tie, P=pos, rho=compute_spearman_rho(s, h)))
    return dict(rows=rows, summary={k: average(r[k] for r in rows) for k in rows[0]
                                    if k not in ("case_id", "layer")},
                dSwap1k=multi_permutation_delta_swap(ids, picks, profiles))


def run(net, tok, tag, task):
    group = f"{task}_{tag}"
    out = RESULTS/"e1_fidal"/group
    control = ROOT/"results/phase1/controlled"/group
    scan = ROOT/"results/phase1/layer_scan"/group
    n = 50 if tag == "llama3.1" else 30
    runner = historical_runner(net, tok, control, tag, task, n)
    sources = [(control/"baseline.json", control/"layer_cache.jsonl")]
    if tag == "llama3.1":
        sources.append((scan/"baseline.json", scan/"layer_profiles.jsonl"))
    if task == "factual":
        feasibility = ROOT/"results/phase2_feasibility"/group
        sources.append((feasibility/"baseline.json", feasibility/"edits.jsonl"))
    endpoints = HistoricalEndpoints(runner, out, sources)
    log = journal(out, "fidal", [model_id(tag), runner.baseline["settings"], "eq4-v1"])
    scores = defaultdict(dict)
    for req in runner.cases:
        row = locate(runner, req, "FiDAL-Eq4", FiDALLocator(formula="eq4"), log)
        for variant, values in row["metadata"]["eq4_layer_scores"].items():
            scores[variant][req.id] = {int(l): v for l, v in values.items()}
    fixed = P3_FIXED[group]
    comparisons, rows, control_summary = [], [], {}
    for variant, by_case in scores.items():
        blocks = defaultdict(list)
        request_a, request_b, selected_layers = {}, {}, []
        for j, req in enumerate(runner.cases):
            layers = by_case[req.id]
            own = max(layers, key=layers.get)
            donor = by_case[runner.cases[(j+1) % n].id]
            swapped = max(donor, key=donor.get)
            choices = dict(own=own, fixed=fixed, swapped=swapped)
            metrics = {k: endpoints.endpoint(req, l)["metrics"] for k, l in choices.items()}
            a, b = (metrics[k]["H-Score"] for k in ("own", "fixed"))
            request_a[req.id], request_b[req.id] = a, b
            selected_layers.append(own)
            if a is not None and b is not None:
                blocks[canonical_key(req)].append((a, b))
            rows.append(dict(case_id=req.id, variant=variant, block=canonical_key(req), layers=choices,
                             metrics=metrics))
        paired = paired_bootstrap_and_wilcoxon(*[{k: mean(x[col] for x in vals) for k, vals in blocks.items()}
                                                 for col in (0, 1)])
        comparisons.append(dict(variant=variant, fixed=fixed, **paired))
        control_summary[variant] = dict(total=n, valid_H=average(request_a.values()), returned=n,
                                        boundary_rate=mean(l in (0, 1, runner.depth-1) for l in selected_layers),
                                        request_level_H=paired_bootstrap_and_wilcoxon(request_a, request_b))

    summary = dict(rows=rows, controlled=control_summary, paired_H=holm_adjust(comparisons))
    if tag == "llama3.1":
        summary["scan"] = {v: scans(scan, s, runner.baseline["case_ids"], runner.depth) for v, s in scores.items()}
    save(out/"summary.json", summary)


def main():
    p = parser(__doc__)
    p.add_argument("--task", choices=["both", "factual", "safety"], default="both")
    args = p.parse_args()
    tag = model_tag(args)
    net, tok = load(args)
    for task in (("factual", "safety") if args.task == "both" else [args.task]):
        with lock(RESULTS/"e1_fidal"/f"{task}_{tag}"/".run.lock"):
            run(net, tok, tag, task)


if __name__ == "__main__":
    main()
