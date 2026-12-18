"""Validate frozen Fresh-20 journals, then resample paired subjects across models."""

import json
import random
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from ..empirical.journal import merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..phase4_utils import atomic_write, save
from . import core
from . import editors as ed
from .inference import paired, resamples
from .registry import FRESH20, OUT, TAGS
from .step6_v3_runner import arms

METRICS = ("eff", "gen", "loc", "kr", "h_score")


def read_model(root, tag, ids):
    path = root / tag
    meta = json.loads((path / "placements.identity.json").read_text())
    plans = merged(path, "placements", ("case_id",))
    points = merged(path, "endpoints", ("case_id", "editor", "anchor"))
    if (
        meta["tag"] != tag
        or meta["ids"] != list(ids)
        or set(plans) != {(i,) for i in ids}
        or json.loads((path / "endpoints.identity.json").read_text()) != meta
    ):
        raise ValueError(f"Incorrect panel for {tag}")
    depth = meta["depth"]
    all_rows, expected_points = [], set()
    for e in ed.EDITORS:
        rows = merged(path, e, ("case_id",))
        if rows.keys() != plans.keys() or json.loads((path / f"{e}.identity.json").read_text()) != dict(
            meta, editor=e
        ):
            raise ValueError(f"Incomplete panel for {tag}/{e}")
        hp = ed.Config(**meta["configs"][e])
        for (i,), row in rows.items():
            decision = plans[i,]["decisions"][e]
            picks = row["picks"]
            if (
                row["editor"] != e
                or row["model"] != tag
                or set(picks) != set(arms(e))
                or any(row[k] != v for k, v in decision.items())
                or set(row["outcomes"]) != {str(p) for p in picks.values() if p is not None}
            ):
                raise ValueError(f"Invalid decision for {tag}/{e}/{i}")
            all_rows.append(row)
            if row["status"] == "unsupported_missing_subject":
                if any(p is not None for p in picks.values()):
                    raise ValueError("Unsupported request has an endpoint")
                continue
            d = row["dsv"]
            check = core.profile(d["A"], d["phi_pos"], d["sigma_ctx"], d["G_cap"])
            n = depth - hp.width + 1
            if (
                any(d[k] != v for k, v in check.items())
                or len(d["scores"]) != n
                or row["status"] != d["status"]
                or picks["DSV"] != d["anchor"]
                or picks["Random"] != random.Random(ed.seed(tag, e, i)).randrange(n)
                or picks["Native-Default"]
                != (int(np.argmax(row["plan"]["maxima"])) if e == "KN" else hp.start)
                or (e == "KN" and picks["Native-Global"] != ed.GLOBAL)
            ):
                raise ValueError(f"Invalid placement for {tag}/{e}/{i}")
            for arm in arms(e):
                if arm.startswith("FiDAL"):
                    scores = row["fisher"][arm]
                    if (
                        len(scores) != n
                        or not np.isfinite(scores).all()
                        or int(np.argmax(scores)) != picks[arm]
                    ):
                        raise ValueError("Invalid comparator")
            for anchor, point in row["outcomes"].items():
                p = point["anchor"]
                key = i, e, p
                expected_points.add(key)
                if (
                    point != points[key]
                    or str(p) != anchor
                    or point["weight_restored"] is not True
                    or point["layers"] != list(ed.edit_layers(hp, p, depth, row.get("plan")))
                    or any(not 0 <= point[k] <= 1 for k in METRICS)
                    or point["h_score"] != compute_empirical_h(*(point[k] for k in METRICS[:-1]))
                    or point["n_mmlu_base_correct"] != len(meta["panel"])
                    or point["kr"] != point["n_mmlu_retained"] / point["n_mmlu_base_correct"]
                    or point["loc"] != point["n_loc_retained"] / point["n_loc_base_correct"]
                ):
                    raise ValueError(f"Invalid endpoint {tag}/{e}/{i}/{p}")
    if set(points) != expected_points:
        raise ValueError("Unexpected endpoints")
    return all_rows


def outcome(row, arm):
    return row["outcomes"][str(row["picks"][arm])]


def diagnostics(rows):
    data = [r["dsv"] for r in rows if "dsv" in r]
    ok = [d for d in data if d["anchor"] is not None]
    a = [x for d in data for x in d["A"] if x is not None]
    g = [x for d in data for x in d["G_cap"] if x is not None]
    scores = [x for d in data for x in d["scores"]]
    valid = sum(x is not None for x in scores)
    return {
        "status": dict(Counter(r["status"] for r in rows)),
        "A_min_median_max": np.percentile(a, [0, 50, 100]).tolist() if a else None,
        "G_ge_099": mean(x >= 0.99 for x in g) if g else None,
        "valid": valid,
        "total": len(scores),
        "eligibility": valid / len(scores) if scores else None,
        "agreement": {
            k: mean(d["ablations"][k] == d["anchor"] for d in ok) if ok else None for k in core.ABLATIONS
        },
        "timing": {k: mean(d["timing"][k] for d in data) for k in data[0]["timing"]} if data else {},
    }


def summarize(rows, arm, draws):
    available = [r for r in rows if r["picks"][arm] is not None]
    points = [outcome(r, arm) for r in available]
    subjects = defaultdict(list)
    for r in available:
        if r["picks"]["DSV"] is not None:
            subjects[r["case_id"]].append(outcome(r, "DSV")["h_score"] - outcome(r, arm)["h_score"])
    delta = np.array([mean(v) for v in subjects.values()])
    pairs = sum(map(len, subjects.values()))
    ratios = [p["update_ratio"] for p in points if p["update_ratio"] is not None]
    block_ratios = [p["block_ratio"] for p in points if p["block_ratio"] is not None]
    return {
        "mean_block_ratio": mean(block_ratios) if block_ratios else None,
        "n": len(points),
        "paired_instances": pairs,
        "subjects": len(delta),
        "comparison": paired(delta, *resamples(len(delta), draws)) if len(delta) else None,
        "metrics": {k: mean(p[k] for p in points) for k in METRICS} if points else None,
        "localization_s": mean(r["localization_s"][arm] for r in available) if available else None,
        "edit_s": mean(p["edit_time_s"] for p in points) if points else None,
        "mean_update_ratio": mean(ratios) if ratios else None,
    }


def times(row):
    return {
        "model": row["model"],
        "editor": row["editor"],
        "case_id": row["case_id"],
        "status": row["status"],
        "picks": row["picks"],
        "localization_s": row.get("localization_s"),
        "ig_s": row.get("ig_s"),
        "dsv_wall_s": row["dsv_wall_s"],
        "breakdown": row.get("dsv", {}).get("timing"),
        "edits": {
            a: {k: outcome(row, a)[k] for k in ("edit_time_s", "restricted", "update_ratio", "block_ratio")}
            for a, p in row["picks"].items()
            if p is not None
        },
    }


def fmt(v):
    return "—" if v is None else f"{v:.6f}"


def markdown(report):
    lines = [
        "# Fresh-20 paired validation",
        "",
        (
            f"{report['instances']} instances, {report['unique_edits']} unique restored edits. "
            f"Paired 95% CIs use {report['draws']} subject bootstrap draws with seed 42. "
            "W/T/L counts subject means after pairing DSV minus each arm within model. "
            "Unavailable placements remain in status counts and have no assigned score."
        ),
        "",
        (
            "Times are synchronized seconds. Solver includes the dual and local fit. "
            "Shared extraction and reused full solves count once in standalone arm costs. "
            "KN includes greedy attribution. Detailed request times are in the JSON."
        ),
        "",
    ]
    for cell, table in report["tables"].items():
        d = report["diagnostics"][cell]
        a = d["A_min_median_max"] or []
        lines += [
            f"## {cell}",
            "",
            (
                f"Status {d['status']}. A min/median/max {' / '.join(map(fmt, a))}. "
                f"G_cap ≥ 0.99 fraction {fmt(d['G_ge_099'])}. "
                f"Eligible {d['valid']}/{d['total']} ({fmt(d['eligibility'])})."
            ),
            "Placement agreement " + ", ".join(f"{k} {fmt(v)}" for k, v in d["agreement"].items()),
            "Mean seconds " + ", ".join(f"{k} {fmt(v)}" for k, v in d["timing"].items()),
            "",
            "|Arm|n|Eff|Gen|Loc|KR|H|Subjects|ΔH|95% CI|W/T/L|Localization s|Edit s|LoRA Δ/W|LoRA Δ/block|",
            "|---|" + "---:|" * 14,
        ]
        for arm, row in table.items():
            metrics = "|".join(fmt((row["metrics"] or {}).get(k)) for k in METRICS)
            c = row["comparison"]
            contrast = (
                f"{fmt(c['delta_H'])}|{', '.join(map(fmt, c['ci95']))}|{'/'.join(map(str, c['wtl']))}"
                if c
                else "—|—|—"
            )
            lines.append(
                f"|{arm}|{row['n']}|{metrics}|{row['subjects']}|{contrast}|"
                f"{fmt(row['localization_s'])}|{fmt(row['edit_s'])}|{fmt(row['mean_update_ratio'])}|{fmt(row['mean_block_ratio'])}|"
            )
        lines.append("")
    return "\n".join(lines)


def evaluate(root=OUT, tags=TAGS, ids=FRESH20, draws=10000):
    rows = [r for tag in tags for r in read_model(root, tag, ids)]
    tables, diag = {}, {}
    for e in ed.EDITORS:
        for tag in (*tags, "Macro"):
            group = [r for r in rows if r["editor"] == e and tag in (r["model"], "Macro")]
            cell = f"{e} / {tag}"
            tables[cell] = {arm: summarize(group, arm, draws) for arm in arms(e)}
            diag[cell] = diagnostics(group)
    report = {
        "ids": list(ids),
        "models": list(tags),
        "draws": draws,
        "seeds": [42, 43],
        "instances": len(rows),
        "unique_edits": sum(len(r["outcomes"]) for r in rows),
        "tables": tables,
        "diagnostics": diag,
        "requests": list(map(times, rows)),
        "setup": {tag: next(r["setup"] for r in rows if r["model"] == tag) for tag in tags},
    }
    save(root / "report_fresh20.json", report)
    atomic_write(root / "report_fresh20.md", lambda stream: stream.write(markdown(report).encode()))
    return report


if __name__ == "__main__":
    print(OUT / "report_fresh20.md", evaluate()["instances"], "verified instances")
