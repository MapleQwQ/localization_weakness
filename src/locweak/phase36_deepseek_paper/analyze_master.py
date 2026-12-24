"""CPU-only master report and tables. Missing, stale and duplicate inputs are fatal."""

import argparse
import json
from collections import defaultdict

import numpy as np

from ..assets import read_json
from ..phase4_utils import atomic_write, save
from ..phase28_fixed.common import DYNAMIC, P21, P28_OUT_DIR, STATIC
from . import config as c
from .analyze_empirical import empirical
from .analyze_evaluation import COHORTS, evaluation
from .run_efficiency_deepseek import factor_sizes
from .run_missing_endpoints import read_plan


def describe(x):
    return {"mean": float(np.mean(x)), "min": float(np.min(x)), "max": float(np.max(x))}


def efficiency():
    reports = {}
    stats = defaultdict(list)
    for tag in c.MODELS:
        src = c.EFF if tag == c.DEEP else P21 / "efficiency"
        d = read_json(src / f"fixed_efficiency_{tag}.json")
        lga = read_json(
            (c.EFF if tag == c.DEEP else P28_OUT_DIR / "efficiency")
            / f"lga_wikicf_{tag}.json"
        )
        if (
            any(
                r["model"] != tag
                or r["n_requests"] != 20
                or r["dataset"] != "wiki_cf"
                or "A100" not in r["gpu_name"]
                for r in (d, lga)
            )
            or lga["selected_layer"] != {c.DEEP: 3, "llama3.1": 4, "qwen3-8B": 3}[tag]
        ):
            raise ValueError(f"Efficiency protocol changed {tag}")
        sizes = factor_sizes(tag)
        if d.get("factor_sizes", sizes) != sizes:
            raise ValueError(f"Factor sizes changed {tag}")
        reports[tag] = dict(**d, lga=lga)
        reports[tag]["factor_sizes"] = sizes
        stats["LGA/setup"].append(lga["offline_setup_s"])
        for name, row in d["baselines"].items():
            stats[name + "/select"].append(row["median_s"])
        for ed in c.PRIMARY:
            dynamic = d["oprank_resident"][ed]
            stats["Dynamic/resident"].append(dynamic["median_s"])
            stats["Dynamic/e2e"].append(dynamic["e2e_median_s"])
            stats["Dynamic/streaming"].append(d["oprank_streaming"][ed]["median_s"])
            stats["preload"].append(dynamic["factor_preload_s"])
            stats["Static/resident_with_preload"].append(
                d["oprank_static_setup_resident"][ed]["time_s"]
                + dynamic["factor_preload_s"]
            )
            for mode in ("resident", "streaming"):
                stats["Static/" + mode].append(
                    d["oprank_static_setup_" + mode][ed]["time_s"]
                )
            stats["ROS/resident"].append(d["ros_resident"][ed]["median_s"])
            for name, row in d["baselines"].items():
                stats[name + "/e2e"].append(row[f"e2e_{ed}_median_s"])

        def gather(record, path=""):
            for key, v in record.items():
                if isinstance(v, dict):
                    gather(v, path + key + "/")
                elif (
                    key.endswith(("_s", "_gib")) or key in ("bytes", "gib")
                ) and isinstance(v, (float, int)):
                    stats[path + key].append(v)

        gather(reports[tag])
    summary = {k: describe(v) for k, v in stats.items()}
    speedups = {}
    for k in ("resident", "streaming", "resident_with_preload"):
        speedups[f"LGA/Static_{k}"] = (
            summary["LGA/setup"]["mean"] / summary["Static/" + k]["mean"]
        )
    for name in ("CT", "FiDAL", "WilKE"):
        for k, v in (("select", "resident"), ("e2e", "e2e")):
            speedups[f"{name}/Dynamic_{k}"] = (
                summary[name + "/" + k]["mean"] / summary["Dynamic/" + v]["mean"]
            )
    return {"models": reports, "fig5": summary, "speedups": speedups}


def markdown(report):
    """Overview matrices followed by full, grouped result tables."""
    lines = ["# Phase 36 three-model results", "", ", ".join(c.MODELS), ""]

    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.7g}"
        if isinstance(v, (list, tuple)):
            return ", ".join(fmt(x) for x in v)
        return str(v).replace("|", "\\|").replace("\n", " ")

    def table(title, columns, rows):
        lines.extend(
            [
                "### " + title,
                "",
                "| " + " | ".join(columns) + " |",
                "|" + "---|" * len(columns),
            ]
        )
        lines.extend("| " + " | ".join(map(fmt, row)) + " |" for row in rows)
        lines.append("")

    panels = report["empirical"]["finding1"]["panels"]
    table(
        "Empirical H",
        ["Method", *panels],
        (
            [m, *[p["means"][m]["H"] for p in panels.values()]]
            for m in next(iter(panels.values()))["means"]
            if all(m in p["means"] for p in panels.values())
        ),
    )
    for cohort in COHORTS:
        group = report["evaluation"][cohort]
        for mode in ("original", "matched_10", "app_rrome"):
            cols = group[mode]
            methods = next(iter(cols.values()))["means"]
            table(
                f"{cohort} · {mode} · H",
                ["Method", *cols],
                ([m, *[v["means"][m]["H"] for v in cols.values()]] for m in methods),
            )
        for m in (STATIC, DYNAMIC):
            cols = group["original"]
            table(
                f"{cohort} · {m} · Holm p",
                ["Comparator", *cols],
                (
                    [base, *[v["paired"][m][base]["p_holm"] for v in cols.values()]]
                    for base in next(iter(cols.values()))["paired"][m]
                ),
            )

        table(
            f"{cohort} · Ten-bank contrasts",
            [
                "Split",
                "Static − Fixed",
                "Holm p",
                "Dynamic − Static",
                "Holm p",
                "Static SD",
                "Dynamic SD",
            ],
            (
                [
                    label,
                    x["paired"][STATIC]["Fixed"]["delta"],
                    x["paired"][STATIC]["Fixed"]["p_holm"],
                    x["dynamic_minus_static"]["delta"],
                    x["dynamic_minus_static"]["p_holm"],
                    x["stability"][STATIC]["sd"],
                    x["stability"][DYNAMIC]["sd"],
                ]
                for label, x in group["matched_10"].items()
            ),
        )
        table(
            f"{cohort} · Mechanism controls",
            [
                "Split",
                "Editor",
                "Policy",
                "Control",
                "Full − control",
                "95% CI",
                "Raw p",
                "Holm p",
            ],
            (
                [
                    label,
                    scope,
                    m,
                    suffix,
                    test["delta"],
                    test["ci95"],
                    test["p_two_sided"],
                    test.get("p_holm"),
                ]
                for label, entry in group["app_ablations"].items()
                for scope in ("Mean", "ROME", "AlphaEdit")
                for m, tests in entry[scope].items()
                for suffix, test in tests.items()
            ),
        )
    table(
        "Empirical swaps",
        [
            "Pair",
            "Selector",
            "Stratum",
            "Preference",
            "Matching",
            "Leave-self-out",
            "Holm p",
        ],
        (
            [
                pair,
                m,
                mode,
                part["H"]["ordinary"]["preference"],
                part["H"]["ordinary"]["matching"],
                part["H"]["delta_match"],
                part["H"]["p_holm"],
            ]
            for pair, methods in report["empirical"]["finding2"]["panels"].items()
            for m, modes in methods.items()
            for mode, part in modes.items()
        ),
    )
    table(
        "Efficiency",
        ["Measurement", "Mean", "Minimum", "Maximum"],
        (
            [k, v["mean"], v["min"], v["max"]]
            for k, v in report["efficiency"]["fig5"].items()
        ),
    )

    def details(path, node):
        items = []
        for k, v in node.items():
            if isinstance(v, dict):
                yield from details(f"{path} / {k}", v)
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                for i, row in enumerate(v):
                    yield from details(f"{path} / {k} / {i}", row)
            elif isinstance(v, list) and v and isinstance(v[0], list):
                items.extend([path, f"{k} [{i}]", row] for i, row in enumerate(v))
            else:
                items.append([path, k, v])
        yield from items

    for section in ("empirical", "evaluation", "efficiency", "provenance"):
        for key, value in report[section].items():
            if isinstance(value, dict):
                table(
                    f"{section} · {key}",
                    ["Group", "Quantity", "Value"],
                    details(key, value),
                )
    return "\n".join(lines)


def run():
    frozen = c.verify_frozen()
    manifest = c.load_emp50()
    plan, digest = read_plan()
    report = {
        "empirical": empirical(),
        "evaluation": evaluation(),
        "efficiency": efficiency(),
        "provenance": {
            "frozen": frozen,
            "models": c.MODELS,
            "depths": c.DEPTHS,
            "fixed": c.FIXED_LAYERS,
            "emp50": manifest["manifest_hash"],
            "replacement_ids": manifest["replacement_ids"],
            "plan_hash": digest,
            "endpoint_counts": plan["counts"],
            "seeds": {"empirical": 42, "original": 2027, "matched_10": 202705},
            "model_selection": "The final model suite was selected after wider evaluation. OpRank scoring and voting were frozen before DeepSeek.",
        },
    }
    # Normalize NumPy count and Boolean scalars before rendering either artifact.
    report = json.loads(json.dumps(report, allow_nan=False, default=lambda x: x.item()))
    tables = markdown(report).encode()
    c.verify_frozen()
    save(c.OUT / "phase36_master_report.json", report)
    atomic_write(c.OUT / "phase36_master_tables.md", lambda f: f.write(tables))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
