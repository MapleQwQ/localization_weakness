"""Run with CUDA_VISIBLE_DEVICES='' and PYTHONPATH=src from the project root."""

import json
import math
import time
from contextlib import nullcontext

import numpy as np

from ..dsv_prod.registry import ROOT
from . import m1_continuity, m2_robustness, m3_smoothing, m4_editor_cond
from .common import CELLS, DSV, OUTCOMES, Inference, holm
from .dev100 import load

DEST = ROOT / "results/phase14_mech"
NOTES = [
    "Dev-100 only. The verified panel has 100 subjects and 19,200 endpoints including GPT-J layer 0. Cells JR, JA, LR, LA, QR and QA have equal weight.",
    "All methods share 10,000 subject bootstrap draws (seed 42, percentile 95% intervals) and 10,000 two-sided subject sign flips (seed 43, plus-one correction). Ratios use resampled denominators. Fitted scores and LOSO references stay fixed.",
    "Holm covers the four CPU tests. M5 is pending. Support flags evaluate the specified effect and direction criteria separately from multiplicity.",
    "M1 uses full-vector second moments. Lag correlations pool aligned pairs. The subject-normalized curve omits constant requests. Layer permutations use seed 42 and pair both editors for each model. The order test compares D1 with each upper tail at 0.05.",
    "M2 uses DSV's H slope as primary. Fold = SHA-256 of UTF-8 14:case_id as a big-endian integer modulo 5. Training ECDFs include ties. Cubic B-splines use clamped endpoints. Raw slopes use neighbor scores in native units with the same center controls.",
    "M2's random control uses request graph 0 with matched effective degree. The request fixed-effect fit centers within requests. Strata use held-out center deciles within physical layers. Slices average common-layer contrasts within cells. A boundary winner uses its sole in-bounds neighbor.",
    "M3 uses signed translation and closed neighborhoods. The production sensitivity masks negative scores and gives isolated candidates zero. Common support intersects all 11 masks. Each graph family averages 100 seeds within subject before inference. The intersection-union p-value is the largest of the three paired p-values.",
    "M4's primary uses within-relation capacities and within-relation LOSO residual H. Both assignments use layerwise midrank percentiles among other subjects. The global residual is also reported. dSwap1k uses seed 43 and ordinary within-relation permutations. LOO excludes self. Both omit singletons.",
    "Arrays follow the declared cell and outcome orders. Undefined statistics are null. The JSON includes every curve, support count, assignment, switch record, control, and outcome table.",
]


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def markdown(report):
    lines = [
        "# Phase 14 · Dev-100 mechanism verification",
        "",
        "\n\n".join(report["notes"]),
        "",
        "## Primary tests",
    ]

    def fmt(v):
        return "—" if v is None else f"{v:.8f}" if isinstance(v, float) else str(v)

    def row(*values):
        lines.append("|" + "|".join(map(fmt, values)) + "|")

    def table(*columns):
        lines.append("")
        row(*columns)
        row("---", *(["---:"] * (len(columns) - 1)))

    def section(title):
        lines.extend(["", "## " + title])

    table("Test", "Estimate", "95% CI", "Raw p", "Holm p", "Support")
    for k, p in report["raw_p"].items():
        r = report[k]
        t = r["primary"]
        if k == "M3":
            row(k, "Three contrasts below", "", p, report["holm4"][k], r["support"])
        else:
            row(
                k,
                t["estimate"],
                " to ".join(map(fmt, t["ci95"])),
                p,
                report["holm4"][k],
                r["support"],
            )
    lines.extend(
        [
            "",
            "The M2 support flag checks for a positive lower confidence bound. The slice threshold is reported separately.",
            "",
            "All 11 locators passed 600 placement checks each. "
            + report["audit"]["references"],
        ]
    )
    section("M1 · Continuity")
    one = report["M1"]
    lines.extend(
        [
            "",
            f"Within-relation centering excludes {one['excluded_singletons']:.0f} singleton subjects.",
        ]
    )
    table("Cell", "Finite null", "H lag 1", "D1", "Gap ≥2", "Gap ≥8", "Zero variance")
    for c in CELLS:
        t = one["curves"][c]["doubly_demeaned"]
        lag = [a[0] for a in t["C"]]
        row(
            c,
            one["finite_null"][c],
            lag[0],
            lag[0] - sum(lag[7:]) / 5,
            t["C_ge_2"][0],
            t["C_ge_8"][0],
            t["zero_variance"][0],
        )
    table("Macro H", "Subjects", *range(1, 13))
    for k, v in one["curves"]["macro"].items():
        row(k, int(v["n"]), *[x[0] for x in v["C"]])
    table("Outcome", "C(1)", "D1", "D1–3", "Shared order p", "Independent order p")
    for j, k in enumerate(OUTCOMES):
        row(
            k,
            *(one["tests"][a][k]["estimate"] for a in ("C1", "D1", "D1_3")),
            *(v["macro"]["D1"]["p_upper"][j] for v in one["permutations"].values()),
        )
    section("M2 · Neighbor predictability")
    methods = report["M2"]["methods"]
    columns = (
        "percentile",
        "raw_units",
        "request_FE",
        "stratified",
        "random_neighbor",
        "slice",
    )
    table("Locator", *columns, "Slice ≥0.01")
    for k, t in methods.items():
        row(
            k,
            *(t["macro"][a]["H"]["estimate"] for a in columns),
            t["macro"]["slice_bar"],
        )
    table("DSV outcome", "Slope", "Lower", "Upper", "Flip p", "Plateau − spike")
    for k, r in methods[DSV]["macro"]["percentile"].items():
        row(
            k,
            r["estimate"],
            *r["ci95"],
            r["p_sign_flip"],
            methods[DSV]["macro"]["slice"][k]["estimate"],
        )
    table(
        "Switches",
        "Rate",
        "Overall ΔH",
        "Switched ΔH",
        "Δ Loc=0",
        "Δ neighbor mean",
        "Δ neighbor min",
    )
    for k, t in methods.items():
        a = t["macro"]["autopsy"]
        row(
            k,
            a["switch_rate"],
            a["overall"][0],
            *(a["conditional"][i] if a["conditional"] else None for i in (0, 5, 6, 7)),
        )
    section("M3 · Smoothing")
    three = report["M3"]
    table("DSV Physical-Geo minus", "ΔH", "Lower", "Upper", "Flip p")
    for k, t in three["primary"]["contrasts"].items():
        row(k, t["estimate"], *t["ci95"], t["p_sign_flip"])
    for key in ("matrix", "common_support"):
        table(
            key + " · H", *three["operators"], "Fixed percentile", "Request percentile"
        )
        for k, t in three[key].items():
            row(
                k,
                *(t[op]["macro"][0] for op in three["operators"]),
                *(
                    t[g]["physical_percentile"]["macro"]["inclusive"][0]
                    for g in ("Fixed-Shuffle", "Request-Shuffle")
                ),
            )
    table("DSV H", "Signed translation", "Production mask")
    for k, t in three["production_mask"].items():
        row(k, three["matrix"][DSV][k]["macro"][0], t["macro"][0])
    table("DSV switch decomposition", "Switches", "Total ΔH", "Depth", "Residual")
    for k, t in three["switches"][DSV].items():
        row(k, t["macro"]["switches"], *t["macro"]["overall"])
    section("M4 · Editor matching")
    four = report["M4"]
    failures = sum(
        len(a["infeasible"])
        for method in four["methods"].values()
        for cell in method["assignments"].values()
        for a in cell.values()
    )
    lines.extend(
        [
            "",
            f"{four['swappable']} subjects had a same-relation peer. The assignment solver found {failures} infeasible blocks.",
        ]
    )
    table(
        "Locator",
        "Direct H",
        "Static",
        "Residual",
        "Global matched H",
        "Relation matched H",
        "Relation residual",
        "Non-Llama residual",
        "dSwap1k",
        "LOO",
    )
    for k, t in four["methods"].items():
        g = t["groups"]["macro"]
        row(
            k,
            *g["swap"][0][:3],
            g["global"][0],
            g["within_relation"][0],
            g["within_relation"][2],
            t["groups"]["non-Llama"]["within_relation"][2],
            g["dSwap1k"],
            g["LOO"],
        )
    table(
        "Smoothed DSV",
        "Direct",
        "Static",
        "Residual",
        "Direct swappable",
        "Relation static",
        "Relation residual",
        "Matched residual",
    )
    primary = four["methods"][m4_editor_cond.PRIMARY]
    for k, g in primary["groups"].items():
        row(
            k,
            *g["swap"][0][:3],
            g["direct_swappable"][0],
            *g["swap"][0][3:],
            g["within_relation"][2],
        )
    table(
        "Smoothed DSV capacities",
        "Outcome",
        "Own − swapped",
        "Lower",
        "Upper",
        "Flip p",
    )
    for k in ("global", "within_relation"):
        tests = primary["groups"]["macro"]["tests"][k]
        if tests:
            for col, test in zip(four["assignment_columns"], tests, strict=True):
                row(k, col, test["estimate"], *test["ci95"], test["p_sign_flip"])
    table("Smoothed DSV association", "Spearman", "Pair AUC")
    for k, v in primary["association"].items():
        row(k, *v["macro"])
    section("Appendix · M2 candidate support and switches")
    table(
        "Locator",
        "Cell",
        "Valid",
        "Rate",
        "Boundary",
        "Invalid center",
        "Invalid neighbor",
        "Slice valid rate",
        "Exits",
        "Entries",
        "Interior",
    )
    for name, t in methods.items():
        for c, r in t["cells"].items():
            s = r["support"]
            row(
                name,
                c,
                s["valid"],
                s["valid_rate"],
                s["boundary"],
                s["invalid_center"],
                s["invalid_neighbor"],
                r["slice"]["valid_rate"],
                *(r["autopsy"][k]["n"] for k in ("exit", "entry", "interior")),
            )
    return "\n".join(lines) + "\n"


def analyze():
    start = time.monotonic()
    panel = load()
    inf = Inference()
    report = {
        "notes": NOTES,
        "protocol": {
            "bootstrap_draws": 10000,
            "bootstrap_seed": 42,
            "sign_flip_draws": 10000,
            "sign_flip_seed": 43,
            "layer_permutations": 10000,
            "layer_seed": 42,
            "folds": 5,
            "fold_seed": 14,
            "ridge": 1.0,
            "knots": [0.25, 0.5, 0.75],
            "graphs": 100,
            "graph_seed": 14,
            "dswap_draws": 1000,
            "dswap_seed": 43,
        },
        "cells": CELLS,
        "ids": panel.ids,
        "relations": panel.relations,
        "audit": panel.audit,
    }
    print("Dev-100 verified", round(time.monotonic() - start, 2), flush=True)
    raw = {}
    for key, module in zip(
        ("M1", "M2", "M3", "M4"),
        (m1_continuity, m2_robustness, m3_smoothing, m4_editor_cond),
        strict=True,
    ):
        result = report[key] = module.analyze(panel, inf)
        raw[key] = result["primary"]["p_sign_flip"]
        print(key, round(time.monotonic() - start, 2), result["primary"], flush=True)
    report.update(raw_p=raw, holm4=holm(raw))
    return plain(report)


def main():
    try:
        from threadpoolctl import threadpool_limits

        limits = threadpool_limits(limits=1, user_api="blas")
    except ImportError:
        limits = nullcontext()
    with limits:
        report = analyze()
    outputs = {
        "json": json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        + "\n",
        "md": markdown(report),
    }
    DEST.mkdir(parents=True, exist_ok=True)
    for ext, content in outputs.items():
        (DEST / f"report_m1_m4.{ext}").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
