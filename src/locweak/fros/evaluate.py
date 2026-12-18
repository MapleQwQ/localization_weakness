"""Offline calculations on the complete verified Pilot-20 replay only."""

import json

import numpy as np
from scipy.stats import rankdata

from ..empirical.config import PHASE7_MODELS
from ..phase4_utils import atomic_write, save
from .probes import PANELS, PRIMARY
from .protocol import (
    EDITORS,
    METRICS,
    OUT,
    PILOT20,
    TAGS,
    TOLERANCE,
    canonical,
    fixed,
    keys,
    layers,
    mismatches,
    read,
)
from .statistics import association, auc, holm, loso, mean, paired

CELLS = tuple((tag, e) for tag in TAGS for e in EDITORS)
EXACT = "FROS_Exact"
MEANS = ("MeanProb_real", "MeanNegCE_real")
REAL = "R_real"
PROXIES = (EXACT, "FROS_Top32", "FROS_FixedW0", "rival_only", "real_action")
BASELINES = (*MEANS, "NegKL_real", "NegRMSDrift_real")


def load():
    cells, failures = {}, []
    for tag in TAGS:
        rows = read(tag)
        source = canonical(tag)
        for key in sorted(keys(tag)):
            r = rows.get(key)
            reason = (
                "missing"
                if r is None
                else r.get("failure") or mismatches(r, source[key])
            )
            if reason:
                failures.append(
                    {
                        "tag": tag,
                        "key": key,
                        "reason": reason,
                        "fields": r.get("fields") if r else None,
                        "detail": r.get("reason") if r else None,
                        "replay": {k: r.get(k) for k in TOLERANCE} if r else None,
                        "reference": {k: source[key][k] for k in TOLERANCE}
                        if r
                        else None,
                    }
                )
        if failures:
            continue
        for e in EDITORS:
            grid = []
            for i in PILOT20:
                group = []
                for p in layers(tag):
                    key = e, i, p
                    r = rows[key]
                    if (
                        r["probe"] != rows[EDITORS[0], i, layers(tag)[0]]["probe"]
                        or r["probe"]["audit"]["prohibited_overlap"]
                    ):
                        raise ValueError("Probe set changed across endpoints")
                    group.append(
                        dict(r, **{m: source[key][k] for m, k in METRICS.items()})
                    )
                grid.append(group)
            cells[tag, e] = grid
    return cells, failures


def errors(x):
    x = np.asarray(x)
    absolute = np.abs(x)
    return {
        "mae": absolute.mean(),
        "bias": x.mean(),
        "p90": np.percentile(absolute, 90),
        "p95": np.percentile(absolute, 95),
    }


def cell_stats(cell, grid, other):
    tag, editor = cell
    physical = layers(tag)
    idx = np.arange(len(grid))
    eligible = {}
    for name in PANELS:
        present = np.array(
            [[r["step4"][name] is not None for r in group] for group in grid]
        )
        if (present.any(1) != present.all(1)).any() or (
            not name.endswith("Conf1") and not present.all()
        ):
            raise ValueError(f"Inconsistent or missing required panel {cell}/{name}")
        eligible[name] = idx[present.all(1)]

    def aligned(metrics, subjects):
        # Preserve cluster IDs for the paired bootstrap. Missing subjects
        # participate in neither layer selection nor LOSO means.
        result = {}
        for key, values in metrics.items():
            result[key] = np.full(len(grid), np.nan)
            result[key][subjects] = values
        return result

    def array(fn, rows=grid):
        a = np.array([[fn(r) for r in group] for group in rows], float)
        if not np.isfinite(a).all():
            raise FloatingPointError("Invalid saved value")
        return a

    def panel(k, name=PRIMARY):
        rows = [grid[i] for i in eligible[name]]
        return array(lambda r: r["step4"][name][k], rows).reshape(
            len(rows), len(physical)
        )

    values = {m: array(lambda r, m=m: r[m]) for m in METRICS}
    h = values["H"]
    real = panel(REAL)
    mechanisms = {
        REAL: real,
        **{name: panel(REAL, name) for name in PANELS[1:]},
        "pos_only": array(lambda r: r["pos_only"]),
        "no_bare": panel("no_bare"),
        **{k: panel(k) for k in BASELINES},
    }
    proxies = {k: array(lambda r, k=k: r["proxy"][k]) for k in PROXIES}
    swapped = array(lambda r: r["proxy"][EXACT], other)

    def chosen(x, subjects=idx):
        return {k: y[subjects, x] for k, y in values.items()}

    def rank(x, y):
        if len(x) < 2:
            raw = (
                association(x, y)
                if len(x)
                else dict.fromkeys(("rho", "auc", "tau_b"), np.empty(0))
            )
            return {
                **{"raw_" + k: v for k, v in raw.items()},
                **{"loso_" + k: np.full(len(x), np.nan) for k in raw},
            }
        return {
            mode + "_" + k: v
            for mode, a, b in (("raw", x, y), ("loso", loso(x), loso(y)))
            for k, v in association(a, b).items()
        }

    # All columns sorted by physical index. np.argmax breaks ties on the first.
    table = {
        "Strong-Fixed": chosen(physical.index(fixed(tag)[editor])),
        "Oracle": chosen(h.argmax(1)),
    }
    for key, x in {**mechanisms, **proxies}.items():
        subjects = eligible.get(key, idx)
        row = chosen(x.argmax(1), subjects)
        for m in ("H", "Gen", "Loc"):
            row.update(
                {m + "_" + k: v for k, v in rank(x, values[m][subjects]).items()}
            )
        table[key] = aligned(row, subjects)
    negative = {}
    for name in PANELS:
        score = panel(REAL, name)
        top = np.sort(score, axis=1)
        negative[name] = {
            k: panel(k, name).mean(1)
            for k in (
                "weakest_base",
                "negative_bottleneck",
                "weakest_bottleneck",
                "positive_min",
                "negative_min",
            )
        }
        negative[name].update(
            drop_change=(
                score.argmax(1) != panel("drop_weakest", name).argmax(1)
            ).astype(float),
            radius_gap=top[:, -1] - top[:, -2],
            margin_gap=2 * (top[:, -1] - top[:, -2]),
        )
        negative[name] = aligned(negative[name], eligible[name])
    capabilities = {}
    fidelity = {}
    for k, x in {**proxies, "swapped": swapped}.items():
        # Radius rankings and raw (unhalved) worst-decision margin errors.
        diff = 2 * (x - real)
        fidelity[k] = {
            **rank(x, real),
            **{n: np.array([errors(row)[n] for row in diff]) for n in errors(diff)},
            "flip": (np.sign(x) != np.sign(real)).mean(1),
            "margin_regret": 2 * (real.max(1) - real[idx, x.argmax(1)]),
            "H_regret": h.max(1) - h[idx, x.argmax(1)],
        }
        capabilities[k] = {
            m: auc(s, y)
            for m, s, y in (
                ("Eff", x, values["Eff"]),
                ("Gen>0", x, values["Gen"] > 0),
                ("Loc=1", x, values["Loc"] == 1),
                ("Loc<0.5", -x, values["Loc"] < 0.5),
                ("Gen", x, values["Gen"]),
                ("Loc", x, values["Loc"]),
            )
        }
    swap = dict(
        H=table[EXACT]["H"] - h[idx, swapped.argmax(1)],
        **{
            k: fidelity[EXACT][k] - fidelity["swapped"][k]
            for k in ("raw_rho", "loso_rho", "loso_tau_b")
        },
    )
    timings = {
        k: array(lambda r, k=k: r["timing"][k])
        for k in ("forecast", "base", "proxy", "edit", "diagnosis")
    }
    runtime = {
        k: (t.mean(1) if k in ("forecast", "base") else t.sum(1))
        for k, t in timings.items()
    }
    runtime["pre_edit"] = runtime["base"] + runtime["forecast"] + runtime["proxy"]
    runtime["total"] = runtime["pre_edit"] + runtime["edit"] + runtime["diagnosis"]
    return {
        "selection": table,
        "negative": negative,
        "fidelity": fidelity,
        "capability_auc": capabilities,
        "swap": {"paired": swap},
        "seconds_per_request": {"timing": runtime},
    }


def summary(group):
    # Nested tables of request vectors. Macro always averages cell means.
    return {
        section: {
            name: {
                stat: float(mean([mean(c[section][name][stat]) for c in group]))
                for stat in stats
            }
            for name, stats in table.items()
        }
        for section, table in group[0].items()
    }


def gates(stats):
    tests = {}

    def vector(section, name, metric):
        return np.stack([s[section][name][metric] for s in stats])

    def selection(key, metric):
        return vector("selection", key, metric)

    def test(label, delta):
        tests[label] = paired(delta)

    test("F4-a", selection(REAL, "H_loso_auc") - 0.5)
    for other in MEANS:
        for m in ("H_loso_auc", "H", "Gen_loso_auc", "Loc_loso_auc"):
            test(other + "/" + m, selection(REAL, m) - selection(other, m))
    test("F5-rho", vector("fidelity", EXACT, "loso_rho"))
    for other in (REAL, "Strong-Fixed"):
        test("F5-" + other, selection(EXACT, "H") - selection(other, "H"))
    for key, p in holm(
        {k: v["p"] for k, v in tests.items() if v["p"] is not None}
    ).items():
        tests[key]["holm"] = p

    def upper(k):
        return tests[k]["ci95"][1]

    if any(upper(k) is None for k in tests):
        return {"tests": tests, "verdict": "Insufficient defined request comparisons"}
    domination = vector("negative", PRIMARY, "negative_bottleneck")
    a = bool(upper("F4-a") <= 0)
    b = {o: all(upper(o + "/" + m) <= 0 for m in ("H_loso_auc", "H")) for o in MEANS}
    c = {
        o: bool(
            domination.mean() >= 0.8
            and all(
                upper(k) < 0 and tests[k]["holm"] < 0.05
                for k in (o + "/Gen_loso_auc", o + "/Loc_loso_auc")
            )
        )
        for o in MEANS
    }
    stop = a or any(b.values()) or any(c.values())
    proxy = upper("F5-rho") <= 0 or (
        upper("F5-" + REAL) < 0 and upper("F5-Strong-Fixed") < 0
    )
    return {
        "F4-a": a,
        "F4-b": b,
        "F4-c": c,
        "F4-stop": stop,
        "negative_rate": float(domination.mean()),
        "F5": None if stop else proxy,
        "F5-condition": proxy,
        "tests": tests,
        "domination": paired(domination),
        "verdict": "Stop at Step 4"
        if stop
        else "Stop at Step 5"
        if proxy
        else "Neither gate falsified",
    }


def diagnostics(cells):
    buckets = {
        f"{key}_Q{i}": []
        for key in ("depth", "v", "relative_norm")
        for i in range(1, 5)
    }
    all_rows = []
    rival_table = {}
    for (tag, editor), grid in cells.items():
        flat = [r for group in grid for r in group]
        all_rows.extend(flat)

        def quartiles(seq):
            return (4 * (rankdata(seq, method="average") - 1) / len(seq)).astype(
                int
            ) + 1

        relative = quartiles([r["relative_norm"] for r in flat])
        v = np.concatenate([quartiles([r["v_norm"] for r in group]) for group in grid])
        for j, r in enumerate(flat):
            depth = 1 + 4 * r["layer"] // PHASE7_MODELS[tag].depth
            for key in (
                f"depth_Q{depth}",
                f"v_Q{v[j]}",
                f"relative_norm_Q{relative[j]}",
            ):
                buckets[key].append(r)
        rival_table[tag + "/" + editor] = rivals(flat)
    rival_table["pooled"] = rivals(all_rows)
    result = {}
    for name, group in {"pooled": all_rows, **buckets}.items():
        if not group:
            result[name] = {"n": 0}
            continue
        real = np.array([2 * r["step4"][PRIMARY][REAL] for r in group])
        proxy, linear = [
            np.array([2 * r["proxy"][k] for r in group]) for k in (EXACT, "real_action")
        ]
        result[name] = {
            "n": len(group),
            "flip": (np.sign(real) != np.sign(proxy)).mean(),
        }
        for kind, d in (
            ("action", linear - proxy),
            ("propagation", real - linear),
            ("total", real - proxy),
        ):
            result[name][kind] = dict(
                **errors(d),
                **{
                    k: np.mean([r["errors"][kind][k] for r in group])
                    for k in ("linf", "half_range")
                },
            )
    return result, rival_table


def rivals(group):
    stats = [r["rivals"] for r in group]
    n = sum(s["n"] for s in stats)
    return dict(
        n=n,
        **{
            k: sum(s[k] for s in stats) / n
            for k in (
                "switched",
                "recall32",
                "predicted32",
                "hit",
                "top32_hit",
                "fixed_hit",
            )
        },
        **{k: max(s[k] for s in stats) for k in ("max_missed", "max_real_missed")},
    )


def report(cells):
    by_cell = {}
    for tag, e in CELLS:
        other = EDITORS[1 - EDITORS.index(e)]
        by_cell[tag + "/" + e] = cell_stats((tag, e), cells[tag, e], cells[tag, other])
    stats = list(by_cell.values())
    strata, rival_table = diagnostics(cells)
    groups = {k: [v] for k, v in by_cell.items()}
    groups.update(
        Macro=stats,
        excl_LA=[v for k, v in by_cell.items() if k != "llama3.1/alphaedit"],
    )
    coverage = {}
    for label, group in groups.items():
        coverage[label] = {}
        for name in PANELS:
            valid = np.stack(
                [np.isfinite(s["negative"][name]["weakest_base"]) for s in group]
            )
            coverage[label][name] = {
                "n_subjects": int(valid.any(0).sum()),
                "n_subjects_all_cells": int(valid.all(0).sum()),
                "n_instances": int(valid.sum()),
                "total_subjects": len(PILOT20),
                "total_instances": valid.size,
            }
    swap = {
        k: {
            m: paired(np.stack([s["swap"]["paired"][m] for s in group]))
            for m in stats[0]["swap"]["paired"]
        }
        for k, group in groups.items()
    }
    top = {
        name: paired(np.stack([s["selection"][name]["H"] for s in stats]))
        for name in stats[0]["selection"]
    }
    audits = {
        tag: {r[0]["case_id"]: r[0]["probe"]["audit"] for r in cells[tag, EDITORS[0]]}
        for tag in TAGS
    }
    return {
        "panel": "Pilot-20",
        "primary": PRIMARY,
        "paired": sum(len(g) for grid in cells.values() for g in grid),
        "layers": {t: layers(t) for t in TAGS},
        "tolerances": TOLERANCE,
        "audits": audits,
        "coverage": coverage,
        "tables": {k: summary(v) for k, v in groups.items()},
        "gates": gates(stats),
        "swap": swap,
        "top_H": top,
        "errors": strata,
        "rival_switching": rival_table,
    }


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    return obj


def markdown(doc):
    lines = ["# F-ROS · Pilot-20 · Steps 4 and 5", ""]
    if "failures" in doc:
        return "\n".join(
            lines
            + [
                f"Blocked by {len(doc['failures'])} invalid or missing endpoints. See JSON for individual failures."
            ]
        )
    macro = doc["tables"]["Macro"]

    def fmt(v):
        return "NA" if v is None else f"{v:.5g}"

    def table(title, rows, cols=None):
        cols = cols or list(next(iter(rows.values())))
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "| Method | " + " | ".join(cols) + " |",
                "|---|" + "---:|" * len(cols),
            ]
        )
        for k, r in rows.items():
            lines.append(
                "| " + k + " | " + " | ".join(fmt(r.get(c)) for c in cols) + " |"
            )

    g = doc["gates"]
    lines.extend(
        [
            f"**{g['verdict']}** · {doc['paired']} paired endpoints. Primary panel {PRIMARY}.",
            "R_real is a post-edit mechanism diagnostic. Rankings use every signed radius. LOSO subtracts the other eligible subjects’ layer means from both variables within each panel and cell.",
            "Entries average eligible requests within cell, then cells. NA indicates undefined comparisons. The JSON includes individual cells, audit counts and tolerances.",
            f"Norm and NLL tolerances are {json.dumps(doc['tolerances'])}.",
            "The intended positive fact is shared by construction. The audit separates fact identity from prompt overlap. Bare is excluded from the independence claim.",
        ]
    )
    lines.extend(
        [
            "",
            "## Panel coverage",
            "",
            "Subjects count distinct IDs with at least one eligible cell. Instances count subject–model–editor combinations.",
            "",
            "| Cell | Panel | Subjects | Subjects in all listed cells | Instances |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for label, panels in doc["coverage"].items():
        for name, c in panels.items():
            lines.append(
                f"| {label} | {name} | {c['n_subjects']}/{c['total_subjects']} "
                f"| {c['n_subjects_all_cells']}/{c['total_subjects']} "
                f"| {c['n_instances']}/{c['total_instances']} |"
            )
    table(
        "Step 4 and proxy selections",
        macro["selection"],
        [
            "H_raw_rho",
            "H_loso_rho",
            "H_raw_auc",
            "H_loso_auc",
            "Gen_loso_auc",
            "Loc_loso_auc",
            *METRICS,
        ],
    )
    table("Negative bottlenecks", macro["negative"])
    table(
        "Top-1 H with subject-clustered intervals",
        {
            k: {"H": v["estimate"], "low": v["ci95"][0], "high": v["ci95"][1]}
            for k, v in doc["top_H"].items()
        },
    )
    lines.extend(
        [
            "",
            "## Falsification",
            "",
            json.dumps(
                {k: v for k, v in g.items() if k not in ("tests", "domination")}
            ),
            "True indicates falsification. Step 5 is diagnostic only after a Step 4 stop. F4-a reports AUC minus 0.5. Other Step 4 contrasts subtract the named mean rule.",
            "10,000 subject-clustered resamples of request statistics (seed 42), paired two-sided sign flips (seed 43), Holm across gate contrasts.",
        ]
    )
    table(
        "Gate contrasts",
        {
            k: {
                "delta": r["estimate"],
                "low": r["ci95"][0],
                "high": r["ci95"][1],
                "p": r["p"],
                "holm": r.get("holm"),
            }
            for k, r in g["tests"].items()
        },
    )
    table("Step 5 fidelity", macro["fidelity"])
    lines.append(
        "\nErrors use unhalved worst margins. Fidelity bias is forecast minus real. P90 and P95 here average request quantiles. Pooled quantiles appear below."
    )
    table("Capability AUC", macro["capability_auc"])
    table("Rival switching by token", doc["rival_switching"])
    lines.append(
        "\nRecall32 and predicted32 measure coverage of the real and predicted rival in the base top 32. Hit, top32_hit and fixed_hit measure agreement with the real rival."
    )
    table(
        "Editor swap, own minus other",
        {
            k: {m: s["estimate"] for m, s in row.items()}
            for k, row in doc["swap"].items()
        },
    )
    table(
        "Seconds per request",
        {k: v["seconds_per_request"]["timing"] for k, v in doc["tables"].items()},
    )
    lines.extend(
        [
            "",
            "Timing includes W0 screening per editor. Model loading and covariance integrity checks are excluded.",
            "Depth uses physical quarters, v uses within-request ranks and relative norm uses within-cell ranks. Decomposition bias uses real minus forecast. Logit norms are mean per-endpoint maxima over primary decisions.",
        ]
    )
    for kind in ("total", "action", "propagation"):
        table(
            "Margin and logit errors · " + kind,
            {k: dict(n=v["n"], **v.get(kind, {})) for k, v in doc["errors"].items()},
        )
    return "\n".join(lines) + "\n"


def main():
    cells, failures = load()
    doc = clean(
        {"failures": failures, "tolerances": TOLERANCE} if failures else report(cells)
    )
    save(OUT / "report_step4_5.json", doc)
    atomic_write(OUT / "report_step4_5.md", lambda f: f.write(markdown(doc).encode()))
    if failures:
        raise SystemExit(f"Quarantined {len(failures)} failures. No analysis.")
    print(doc["gates"]["verdict"])


if __name__ == "__main__":
    main()
