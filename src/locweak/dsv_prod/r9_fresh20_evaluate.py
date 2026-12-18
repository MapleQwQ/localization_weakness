"""Validate both sources and bootstrap within-subject paired comparisons."""

import json
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from ..empirical.journal import merged
from ..phase4_utils import atomic_write, fingerprint, save
from . import editors as ed
from . import r9_fresh20_runner as runner
from .espe import ARMS, det_sub4
from .inference import ci, paired, resamples
from .r9_data import DEST, trajectories
from .registry import FRESH20, TAGS, development
from .step6_v3_evaluate import METRICS, fmt
from .step6_v3_runner import arms

REFERENCES = ("Native-Default", "FiDAL-FFN", "DSV", "ESPE")


def join(tag, base, plans, points, new):
    rows = []
    for (i, e), old in base.items():
        choice = plans[i,]["decisions"][e]
        picks = {**old["picks"], **choice["picks"]}
        outcomes = {a: points[i, e, p] for a, p in picks.items() if p is not None}
        rows.append(
            {
                "model": tag,
                "case_id": i,
                "editor": e,
                "picks": picks,
                "status": choice["status"],
                "outcomes": outcomes,
                "timing": choice["timing"],
                "baseline_s": old["localization_s"],
                "new_anchors": sorted({p for p in picks.values() if (i, e, p) in new}),
            }
        )
    return rows


def gate_audit(plans, points):
    counts = {k: Counter(candidates=0, observed=0, nonzero=0) for k in ("low", "pass", "high")}
    data = {}
    for (i,), plan in plans.items():
        gate = plan["decisions"]["NSE"]["gate"]
        outcomes = []
        for p, norm in enumerate(gate["norms"]):
            label = "low" if norm <= gate["lower"] else "high" if norm >= gate["upper"] else "pass"
            c = counts[label]
            c["candidates"] += 1
            point = points.get((i, "NSE", p))
            nonzero = None if point is None else point["param_update_norm"] > 0
            if point is not None:
                c["observed"] += 1
                c["nonzero"] += int(nonzero)
            outcomes.append(nonzero)
        data[i] = dict(**gate, nonzero=outcomes)
    return {"counts": counts, "cases": data}


def read(tag):
    path = DEST / "fresh20" / tag
    frozen, base, old = runner.frozen(tag)
    configs = {e: ed.config(tag, e) for e in ed.EDITORS}
    records = trajectories(tag, fresh_only=True)
    identity = runner.descriptor(tag, records)
    for stem in ("placements", "endpoints"):
        if json.loads((path / f"{stem}.identity.json").read_text()) != identity:
            raise ValueError(f"Stale {tag}/{stem}")
    plans = merged(path, "placements", runner.KEY)
    new = merged(path, "endpoints", runner.POINT)
    keys = runner.verify_choices(plans, FRESH20, configs, frozen["depth"])
    runner.validate_points(new, keys - old.keys(), configs, frozen["depth"], len(frozen["panel"]))
    points = old | new
    times = json.loads((path / "timing.json").read_text())
    if (
        times["identity"] != fingerprint(identity)
        or times["reused"] != len(old)
        or times["new"] != len(new)
    ):
        raise ValueError("Missing completed run timing")
    times["requests"] = {
        i: {k: r[k] for k in ("origin_s", "deployment_s", "wall_s")} for (i,), r in plans.items()
    }
    times["new_edit_eval_restore_s"] = {
        k: sum(r[k] for r in new.values()) for k in ("edit_time_s", "eval_time_s", "restore_time_s")
    }
    checks = {i: {e: plans[i,]["decisions"][e]["fidelity"] for e in runner.WINDOW} for i in runner.AUDIT}
    # Match the historical sensitivity definition only after all predictions are fixed.
    facts = development()[1]
    affected = []
    for i, record in records.items():
        fact = facts[i]
        local = {fact["locality"][j][0] for j in fact["base_correct_loc_indices"][tag]}
        if local.intersection(det_sub4(record.req)):
            raise ValueError(f"DetSub4 overlap {tag}/{i}")
        if local.intersection(record.sub):
            affected.append(i)
    return join(tag, base, plans, points, new), {
        "sub4_overlap": affected,
        "timing": times,
        "nse": gate_audit(plans, points),
        "fidelity": checks,
    }


def summary(rows, arm, draws):
    points = [r["outcomes"][arm] for r in rows if arm in r["outcomes"]]

    def subjects(reference=None):
        groups = defaultdict(list)
        for r in rows:
            out = r["outcomes"]
            if arm in out and (reference is None or reference in out):
                v = out[arm][METRICS[-1]]
                groups[r["case_id"]].append(v if reference is None else v - out[reference][METRICS[-1]])
        return np.array([mean(groups[i]) for i in FRESH20 if i in groups]), sum(map(len, groups.values()))

    h, _ = subjects()
    vs = {}
    for ref in REFERENCES:
        delta, n = subjects(ref)
        if len(delta):
            vs[ref] = dict(paired(delta, *resamples(len(delta), draws)), subjects=len(delta), instances=n)
    return {
        "n": len(points),
        "missing": len(rows) - len(points),
        "zero_loc": sum(p["loc"] == 0 for p in points),
        "metrics": {k: mean(p[k] for p in points) for k in METRICS} if points else {},
        "h_ci95": ci(h, resamples(len(h), draws)[0]) if len(h) else None,
        "vs": vs,
    }


def tables(rows, draws):
    groups = {}
    for e in ed.EDITORS:
        for tag in (*TAGS, "Macro"):
            groups[f"{e} / {tag}"] = [r for r in rows if r["editor"] == e and tag in (r["model"], "Macro")]
    for label, excluded in (
        ("All 7", ()),
        ("6 excluding FT", ("FT",)),
        ("5 excluding FT and KN", ("FT", "KN")),
    ):
        groups[label] = [r for r in rows if r["editor"] not in excluded]
    output = {}
    for k, g in groups.items():
        if g:
            available = arms(g[0]["editor"]) if "/" in k else arms("FT")
            output[k] = {a: summary(g, a, draws) for a in (*available, *ARMS)}
    return output


def markdown(report):
    lines = [
        "# ESPE-V on Fresh-20",
        "",
        (
            f"{report['instances']} instances, {report['reused']} frozen and {report['new']} new restored endpoints. "
            f"Paired differences average matched instances per subject before {report['draws']} bootstrap draws "
            "with seed 42. W/T/L counts subject means. Missing placements receive no score."
        ),
        "",
        "## Timing and diagnostics",
        "",
        (
            "Times are synchronized seconds. Wall time covers the latest invocation. Per-request and unique "
            "endpoint timings include earlier committed work. NSE counts use unique observed anchors. "
            "Finite differences use frozen contrasts and ε = 0.001. Native BF16 rounding can mask small changes."
        ),
        "",
    ]
    for tag, d in report["models"].items():
        t = d["timing"]
        lines += [
            f"### {tag}",
            "",
            (
                f"Wall {t['wall_s']:.6f} s, setup {t['setup_s']:.6f} s, "
                f"selection {sum(x['wall_s'] for x in t['requests'].values()):.6f} s, "
                f"{t['reused']} reused and {t['new']} new endpoints."
            ),
            "",
            "|NSE gate|Candidates|Observed|Nonzero updates|",
            "|---|---:|---:|---:|",
        ]
        for k, c in d["nse"]["counts"].items():
            lines.append(f"|{k}|{c['candidates']}|{c['observed']}|{c['nonzero']}|")
        lines += [
            "",
            "|Case|Editor|Anchor|Max absolute FD error|Relative L2 error|Zero direction|",
            "|---|---|---:|---:|---:|---|",
        ]
        for i, checks in d["fidelity"].items():
            for e, v in checks.items():
                lines.append(
                    f"|{i}|{e}|{v['anchor']}|{v['max_abs_error']:.6g}|{v['relative_l2']:.6g}|{v['zero_direction']}|"
                )
        lines.append("")
    if "parallel_wall_s" in report:
        lines += [
            (
                f"The parallel workers spanned {report['parallel_wall_s']:.6f} s. "
                f"The Sub4 sensitivity analysis excludes subjects with a same-model locality match "
                f"({', '.join(report['excluded']) or 'none'}) across all editors and models."
            ),
            "",
        ]
    for cell, table in report["tables"].items():
        lines += [
            f"## {cell}",
            "",
            "|Arm|n|Missing|Loc=0|Eff|Gen|Loc|KR|H|H 95% CI|"
            + "".join(f"Δ vs {k} [95% CI] W/T/L|" for k in REFERENCES),
            "|---|" + "---:|" * 13,
        ]
        for a, r in table.items():
            values = "|".join(fmt(r["metrics"].get(k)) for k in METRICS)
            line = (
                f"|{a}|{r['n']}|{r['missing']}|{r['zero_loc']}|{values}|"
                + ", ".join(map(fmt, r["h_ci95"] or []))
                + "|"
            )
            for ref in REFERENCES:
                v = r["vs"].get(ref)
                line += (
                    (
                        f"{v['delta_H']:+.6f} [{v['ci95'][0]:+.6f}, {v['ci95'][1]:+.6f}] "
                        + "/".join(map(str, v["wtl"]))
                        + "|"
                    )
                    if v
                    else "—|"
                )
            lines.append(line)
        lines.append("")
    return "\n".join(lines)


def evaluate(draws=10000):
    rows, models = [], {}
    for tag in TAGS:
        group, models[tag] = read(tag)
        rows.extend(group)
    counts = {k: sum(v["timing"][k] for v in models.values()) for k in ("reused", "new")}
    if len(rows) != 420 or counts["reused"] != 1616:
        raise ValueError("Incomplete registered panel")
    timings = [m["timing"] for m in models.values()]
    elapsed = max(t["finished_ns"] for t in timings) - min(t["started_ns"] for t in timings)
    excluded = sorted({i for m in models.values() for i in m["sub4_overlap"]})
    full = tables(rows, draws)
    if excluded:
        clean = [r for r in rows if r["case_id"] not in excluded]
        full["All 7 / Sub4 sensitivity"] = {a: summary(clean, a, draws) for a in (*arms("FT"), *ARMS)}
    report = dict(
        instances=len(rows),
        **counts,
        draws=draws,
        seed=42,
        models=models,
        tables=full,
        excluded=excluded,
        parallel_wall_s=elapsed / 1e9,
        requests=rows,
    )
    save(DEST / "report_r9_fresh20.json", report)
    atomic_write(DEST / "report_r9_fresh20.md", lambda f: f.write(markdown(report).encode()))
    return report


if __name__ == "__main__":
    print(DEST / "report_r9_fresh20.md", evaluate()["instances"], "verified instances")
