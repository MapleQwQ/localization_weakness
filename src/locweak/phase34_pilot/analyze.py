"""Exploratory paired summaries. Incomplete comparisons are excluded and listed."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from ..phase4_utils import atomic_write, save
from .datasets import DATASETS
from .prepare import models
from .registry import (
    DEEPSEEK,
    EAMET_REF_LAYERS,
    EDITORS,
    FIXED_LAYERS,
    P34_RESULTS_DIR,
    verify_frozen_oprank,
)
from .run_endpoints import endpoint_path, load_done, load_plan, required_pairs
from .run_locators import METHODS

METRICS = ("eff", "gen", "loc", "kr", "h_score")
STATIC, DYNAMIC = METHODS[2:]


def mean(values):
    return float(np.mean(list(values)))


def summarize(rows):
    if len({r["loc_protocol"] for r in rows}) != 1:
        raise ValueError("Cannot pool different locality estimands")
    result = {k: mean(r[k] for r in rows) for k in METRICS}
    failures = {k: sum(r[k] == 0 for r in rows) for k in METRICS}
    preservation = [
        r["loc_base_preserved"] for r in rows if r["loc_base_preserved"] is not None
    ]
    return dict(
        **result,
        n=len(rows),
        zero_counts=failures,
        h_zero_pct=100 * failures["h_score"] / len(rows),
        layers=dict(Counter(str(r["layer"]) for r in rows)),
        loc_protocol=rows[0]["loc_protocol"],
        loc_base_preserved=mean(preservation) if preservation else None,
    )


def paired(left, right):
    a = np.array([r["h_score"] for r in left])
    b = np.array([r["h_score"] for r in right])
    delta = a - b
    samples = np.random.default_rng(42).choice(delta, (10000, len(delta))).mean(axis=1)
    loo = (delta.sum() - delta) / (len(delta) - 1) if len(delta) > 1 else None
    ids = [r["case_id"] for r in left]
    return {
        "mean": mean(delta),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
        "deltas": dict(zip(ids, delta.tolist())),
        "largest_absolute_delta": ids[int(np.argmax(abs(delta)))],
        "leave_one_out": dict(zip(ids, loo.tolist())) if loo is not None else {},
    }


def comparisons(groups):
    return {
        "methods": {k: summarize(v) for k, v in groups.items()},
        "paired": {
            f"{b} - {a}": paired(groups[b], groups[a])
            for a, b in combinations(groups, 2)
        },
    }


def bank_stability(plan, ed, ids):
    primary = plan["editors"][ed]
    reps = [b["editors"][ed] for b in plan["extra_banks"]]
    layers = [x["static"]["layer"] for x in reps]
    return {
        "primary": primary["static"],
        "extra": [x["static"] for x in reps],
        "static_distribution": dict(Counter([primary["static"]["layer"], *layers])),
        "dynamic_agreement": [
            mean(
                x["cases"][i]["picks"][DYNAMIC] == primary["cases"][i]["picks"][DYNAMIC]
                for i in ids
            )
            for x in reps
        ],
    }


def cohort_summary(rows, plan, ed, done):
    ids = [r["case_id"] for r in rows]
    cases = plan["editors"][ed]["cases"]
    groups = {m: [done[i, cases[i]["picks"][m]] for i in ids] for m in METHODS}
    out = comparisons(groups)
    out["banks"] = bank_stability(plan, ed, ids)
    subsets = {}
    if rows[0]["dataset"] == "uniedit":
        subsets = {
            s: [j for j, r in enumerate(rows) if r["stratum"] == s]
            for s in ("SS", "RS")
        }
    if rows[0]["dataset"] == "wikifactdiff":
        subsets["tier_2_all_four_old"] = [
            j for j, r in enumerate(rows) if all(r["base_knows_old"].values())
        ]
    out["subgroups"] = {
        k: comparisons({m: [v[i] for i in indices] for m, v in groups.items()})
        if indices
        else {"n": 0}
        for k, indices in subsets.items()
    }
    return out


def full_scan(ed, cases, done):
    layers = [[done[cid, layer] for cid in cases] for layer in range(30)]
    curve = [summarize(rows) for rows in layers]
    best = int(np.argmax([r["h_score"] for r in curve]))
    fixed = FIXED_LAYERS[DEEPSEEK, ed]
    oracle = [max(rows, key=lambda r: r["h_score"]) for rows in zip(*layers)]
    methods = {
        "Fixed": layers[fixed],
        **{f"EAMET Ref L{i}": layers[i] for i in EAMET_REF_LAYERS[ed]},
        "Best Fixed": layers[best],
        "Oracle": oracle,
        **{
            m: [done[i, c["picks"][m]] for i, c in cases.items()]
            for m in (STATIC, DYNAMIC)
        },
    }
    return dict(
        curve=curve,
        best_layer=best,
        fixed_layer=fixed,
        **comparisons(methods),
        fixed_to_best=curve[best]["h_score"] - curve[fixed]["h_score"],
        best_to_oracle=mean(r["h_score"] for r in oracle) - curve[best]["h_score"],
    )


def correlations(scans):
    x, y = ([r["h_score"] for r in scans[e]["curve"]] for e in EDITORS)
    if not np.ptp(x) or not np.ptp(y):
        return {"pearson": None, "spearman": None}
    return {
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "spearman": float(spearmanr(x, y)[0]),
    }


def plot(scans):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 6.4), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    for col, ed in enumerate(EDITORS):
        scan = scans[ed]
        top, bottom = axes[:, col]
        top.set_title(("ROME", "Single-layer AlphaEdit")[col])
        top.plot(
            [v["h_score"] for v in scan["curve"]],
            "o-",
            ms=3,
            color="#236694",
            label="Mean H",
        )
        top.axhline(
            scan["methods"]["Oracle"]["h_score"],
            ls=":",
            color="#5a5868",
            label="Oracle",
        )
        for layer, color, label, style in [
            (scan["fixed_layer"], "#cd5726", "Fixed", "--"),
            (scan["best_layer"], "#16816e", "Best fixed", "-."),
        ]:
            top.axvline(layer, color=color, ls=style, label=f"{label} L{layer}")
        for i in EAMET_REF_LAYERS[ed]:
            top.scatter(
                i,
                scan["curve"][i]["h_score"],
                marker="D",
                color="#80328f",
                zorder=5,
                label=f"EAMET ref L{i}",
            )
        for k, color in zip(METRICS, ("#236694", "#d78118", "#16816e", "#80328f")):
            bottom.plot([v[k] for v in scan["curve"]], color=color, label=k.upper())
        bottom.set_xlabel("Edited layer")
        bottom.set_xticks([0, 5, 10, 15, 20, 25, 29])
        bottom.set_ylim(-0.03, 1.05)
        for ax in (top, bottom):
            ax.grid(axis="y", alpha=0.2)
            ax.legend(fontsize=8, ncol=2)
    axes[0, 0].set_ylabel("Mean per-edit H")
    axes[1, 0].set_ylabel("Mean component score")
    fig.suptitle("DeepSeek-LLM-7B · CounterFact · Exploratory layer scan")
    for ext in ("pdf", "png"):
        fig.savefig(P34_RESULTS_DIR / f"fig_deepseek_full_scan.{ext}", dpi=200)


def markdown(summary):
    lines = [
        "# Phase 34 exploratory pilot",
        "",
        "Paired bootstrap intervals use 10,000 resamples and seed 42. Cohorts have at most 20 subjects. No confirmatory inference.",
        "",
        "| Model | Dataset | Editor | Random | Fixed | Static | Dynamic | Static−Fixed | Dynamic−Fixed |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["panels"]:
        scores = [row["methods"][m]["h_score"] for m in METHODS]
        ds = row["dataset"] + (
            " (preservation fallback)" if row["cohort"] != "primary" else ""
        )
        values = [row["model"], ds, row["editor"]] + [
            f"{v:.4f}" for v in scores + [scores[2] - scores[1], scores[3] - scores[1]]
        ]
        lines.append("| " + " | ".join(values) + " |")

    def details(title, group):
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "| Method | n | Eff | Gen | Loc | KR | H | H=0% | Layers |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for name, v in group["methods"].items():
            values = " | ".join(f"{v[k]:.4f}" for k in METRICS)
            lines.append(
                f"| {name} | {v['n']} | {values} | {v['h_zero_pct']:.1f} | {v['layers']} |"
            )
        lines.extend(["", "| Paired H | Δ | 95% CI | W/L/T |", "|---|---:|---|---|"])
        for name, v in group["paired"].items():
            lo, hi = v["ci95"]
            lines.append(
                f"| {name} | {v['mean']:.4f} | [{lo:.4f}, {hi:.4f}] | {v['wins']}/{v['losses']}/{v['ties']} |"
            )

    for row in summary["panels"]:
        title = " / ".join(row[k] for k in ("model", "dataset", "editor", "cohort"))
        details(title, row)
        lines.extend(
            ["", f"Static votes by layer {row['banks']['primary']['bank_pick_counts']}"]
        )
        for name, sub in row["subgroups"].items():
            if "methods" in sub:
                details(title + " / " + name, sub)
    for ed, scan in summary["pilot_b"].items():
        details(f"Pilot B / {ed}", scan)
        lines.extend(
            [
                "",
                f"Fixed to best fixed {scan['fixed_to_best']:.4f}, best fixed to oracle {scan['best_to_oracle']:.4f}.",
                "",
                "| Layer | Eff | Gen | Loc | KR | H |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for i, r in enumerate(scan["curve"]):
            lines.append(
                f"| L{i} | " + " | ".join(f"{r[k]:.4f}" for k in METRICS) + " |"
            )
    if "correlations" in summary:
        lines.append(f"\nCross-editor H correlations {summary['correlations']}")
    return "\n".join(lines) + "\n"


def run():
    verify_frozen_oprank()
    summary = {
        "panels": [],
        "pilot_b": {},
        "incomplete": [],
        "bootstrap": {"seed": 42, "resamples": 10000, "exploratory": True},
    }
    for ds in DATASETS:
        for tag in models(ds):
            for ed in EDITORS:
                path = endpoint_path(ds, tag, ed)
                if not path.exists():
                    continue
                manifest, plan = load_plan(ds, tag, ed)
                done = load_done(path, plan["manifest_hash"])
                cases = plan["editors"][ed]["cases"]
                for key, label in (
                    ("test", "primary"),
                    ("preservation_fallback", "preservation_fallback"),
                ):
                    rows = manifest[key]
                    if not rows:
                        continue
                    info = {"dataset": ds, "model": tag, "editor": ed, "cohort": label}
                    missing = required_pairs(
                        {r["case_id"]: cases[r["case_id"]] for r in rows}, done=done
                    )
                    if missing:
                        summary["incomplete"].append(dict(**info, missing=len(missing)))
                    else:
                        summary["panels"].append(
                            dict(**info, **cohort_summary(rows, plan, ed, done))
                        )
                if (
                    ds == "cf_sealed"
                    and tag == DEEPSEEK
                    and len(cases) == 20
                    and not required_pairs(cases, True, done)
                ):
                    summary["pilot_b"][ed] = full_scan(ed, cases, done)
    verify_frozen_oprank()
    if len(summary["pilot_b"]) == 2:
        summary["correlations"] = correlations(summary["pilot_b"])
    save(P34_RESULTS_DIR / "phase34_summary.json", summary)
    atomic_write(
        P34_RESULTS_DIR / "phase34_summary.md",
        lambda f: f.write(markdown(summary).encode()),
    )
    if len(summary["pilot_b"]) == 2:
        plot(summary["pilot_b"])


if __name__ == "__main__":
    run()
