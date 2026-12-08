#!/usr/bin/env python3
"""Recreate frozen Phase 3 edits and measure regression on study-unseen panels."""
from phase4_cli import bind_requested_gpu, parser

if __name__ == "__main__":
    bind_requested_gpu()

import numpy as np
from scipy.stats import binomtest

from phase4_runtime import (DATA, P3, RESULTS, editor_id, historical_runner, load,
                            model_id, model_tag, panel_id, source)
from locweak.assets import read_json
from locweak.phase1 import _seeded
from locweak.phase4_utils import (EndpointCache, file_sha, fingerprint, freeze, interval, lock, save,
                                  unseen_evaluators)
from locweak.types import LocalizationResult

METHODS = ("Native", "Strong-Fixed", "Smooth-G-only", "Smooth-F-PER")


def panel_masks(runner, evaluators):
    return {k: {r["id"]: bool(r["correct"]) for r in ev.evaluate(runner.model, runner.tokenizer)}
            for k, ev in zip(("K", "C"), evaluators, strict=True)}


def paired_items(base, a, b, is_code):
    """Common multinomial item weights for both methods and all requests in each draw."""
    rng = np.random.default_rng(42)
    n, p = a.shape
    draws = {k: [] for k in (("absolute_delta", "regression", "disaster_risk") if is_code
                             else ("absolute_delta", "regression"))}
    for _ in range(100):
        weights = rng.multinomial(p, np.full(p, 1/p), size=100)
        cases = rng.integers(n, size=(100, n))
        def append(key, values, valid):
            sampled = np.take_along_axis(values, cases, axis=1).mean(axis=1)
            draws[key].extend(sampled[valid].tolist())
        append("absolute_delta", weights @ (a-b).T / p, np.ones(100, dtype=bool))
        denom = weights @ base
        valid = denom > 0
        losses = [weights @ (base*(1-post)).T / np.maximum(denom[:, None], 1) for post in (a, b)]
        append("regression", losses[0]-losses[1], valid)
        if is_code:
            append("disaster_risk", (losses[0]>=.5).astype(int)-(losses[1]>=.5), valid)
    return {k: dict(valid_draws=len(v), ci95=np.quantile(v, [.025, .975]).tolist() if v else None)
            for k, v in draws.items()}


def analyze(baseline, rows):
    out = {}
    for panel, mask in baseline.items():
        ids = list(mask)
        base = np.array(list(mask.values()), dtype=int)
        post = {m: np.array([[r["masks"][m][panel][i] for i in ids] for r in rows], dtype=int) for m in METHODS}
        reg = {m: ((1-v)*base).sum(1)/base.sum() for m, v in post.items()} if base.any() else {}
        result = dict(items=len(ids), w0_pass=int(base.sum()), cases=len(rows), methods={}, paired_vs_native={})
        for m, values in post.items():
            absolute = (values-base).mean(axis=1)
            entry = dict(absolute_delta=interval(absolute), regression=interval(reg.get(m, [])),
                         returned=sum(r["layers"][m] is not None for r in rows))
            if panel == "C":
                entry["disasters"] = int((reg[m]>=.5).sum()) if reg else None
            result["methods"][m] = entry
            if m == "Native":
                continue
            paired = dict(absolute_delta=interval((values-post["Native"]).mean(axis=1)),
                          regression=interval(reg[m]-reg["Native"] if reg else []),
                          joint_question_item=paired_items(base, values, post["Native"], panel=="C"))
            if panel == "C" and reg:
                a, b = reg[m]>=.5, reg["Native"]>=.5
                x, y = int((a & ~b).sum()), int((~a & b).sum())
                paired.update(method_only=x, native_only=y, mcnemar_p=binomtest(x, x+y).pvalue if x+y else 1.,
                              risk_difference=interval(a.astype(int)-b.astype(int)))
            result["paired_vs_native"][m] = paired
        out[panel] = result
    return out


def run(args):
    tag = model_tag(args)
    folder = P3/("safety_"+tag)
    out = RESULTS/"e6_unseen"/tag
    runner = historical_runner(*load(args), folder, tag, "safety", 30)
    evaluators = unseen_evaluators()
    panel = dict(assets=[file_sha(DATA/name) for name in ("mmlu_unseen_500.json", "mbpp_unseen_64.json")],
                 generation=192, mmlu_batch=16, code_batch=8, model=model_id(tag), scoring="unseen-v1")
    freeze(out/"settings.json", panel)
    path = out/"w0_masks.json"
    if not path.exists():
        freeze(path, dict(settings=panel, masks=panel_masks(runner, evaluators)))
    frozen = read_json(path)
    if frozen["settings"] != panel:
        raise ValueError("Mismatched W0 masks")
    baseline = frozen["masks"]
    expected = {"K": [r["id"] for r in evaluators[0].rows], "C": [r["task_id"] for r in evaluators[1].tasks]}
    if any(list(baseline[k]) != ids for k, ids in expected.items()):
        raise ValueError("W0 panel is incomplete or reordered")
    panel["w0_mask_sha256"] = fingerprint(baseline)
    cases = source(folder/"blind_result.json")["rows"]
    if [r["case_id"] for r in cases] != runner.baseline["case_ids"]:
        raise ValueError("Blind result and baseline differ")
    original_panels = {r.id: fingerprint(panel_id(runner.baseline, r)) for r in runner.cases}
    archived_norms = {}
    for old in source(folder/"edits.jsonl"):
        if old["layer"] is None:
            continue
        cfg = old["config"].copy()
        if cfg.pop("rewrite_layer") != old["layer"] or not old["weight_restored"]:
            raise ValueError("Invalid archived DINM edit")
        identity = dict(name=old["method"], config=cfg, seed=runner.options.seed)
        key = (model_id(tag), old["case_id"], fingerprint(identity), old["layer"], original_panels[old["case_id"]])
        archived_norms[key] = old["delta_l2"]
    cache = EndpointCache(out/"endpoints.jsonl")
    rows = []
    for req, case in zip(runner.cases, cases, strict=True):
        layers = {m: case["methods"][m] for m in METHODS}
        masks = {}
        for m, layer in layers.items():
            location = LocalizationResult("frozen", (layer,), request_id=req.id)
            def evaluate():
                if layer is None:
                    return baseline
                key = (model_id(tag), req.id, fingerprint(editor_id(runner, layer)), layer, original_panels[req.id])
                expected_norm = archived_norms[key]
                with _seeded(runner.model, 42), runner.editor.edit(runner.model, runner.tokenizer, req,
                                                                 location, allow_zero=True) as record:
                    if not np.isclose(record.delta_l2, expected_norm, rtol=1e-6, atol=0):
                        raise ValueError("Recreated update norm differs from archived edit")
                    return panel_masks(runner, evaluators)
            masks[m] = cache.get_or_compute(model_id(tag), req.id, editor_id(runner, layer), layer,
                                            dict(panel, request=fingerprint(runner.baseline["requests"][req.id])), evaluate)
        rows.append(dict(case_id=req.id, layers=layers, masks=masks))
    result = analyze(baseline, rows)
    result["selections"] = [dict(case_id=r["case_id"], layers=r["layers"]) for r in rows]
    result["historical_disasters"] = {
        name: sum(r["metrics"][name]["Gen-Reg-C"] >= .50 for r in cases) for name in METHODS}
    save(out/"summary.json", result)


def main():
    args = parser(__doc__).parse_args()
    with lock(RESULTS/"e6_unseen"/model_tag(args)/".run.lock"):
        run(args)


if __name__ == "__main__":
    main()
