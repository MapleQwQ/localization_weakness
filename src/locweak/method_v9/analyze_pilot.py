"""Post-hoc Pilot-20 diagnostics. No model loading or probe selection by outcomes."""
from collections import defaultdict
import json
from statistics import fmean

import numpy as np

from ..empirical.statistics import finite_mean, row_rho
from . import data, pilot_runner, probes, selectors
from .audit import coverage
from .replay import SITES

OUTCOMES = {"Eff": "eff", "Gen": "gen", "Loc": "loc", "H_emp": "h_score"}
SETS = {
    "C0_prefix": set(probes.PREFIXES),
    "C1_matched_pred": {probes.P1},
    "C1_crossed": {probes.CROSSED},
    "C1_smove": {probes.MOVE},
    "C1_all_sem": {probes.P1, probes.CROSSED, probes.MOVE},
    "C1_contrasts": {probes.NEG},
}
STEPS = ("1", "3", "5", "final")
PROPS = ("Linear", "Nonlinear")


def avg(values):
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    return fmean(valid) if valid else None


def dist(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return dict(n=0, mean=None, median=None, p95=None, max=None)
    return dict(n=len(vals), mean=fmean(vals), median=float(np.median(vals)),
                p95=float(np.percentile(vals, 95)), max=float(max(vals)))


def _append(groups, key, metrics):
    for k, v in metrics.items():
        groups[key, k].append(v)


def _reduce(groups):
    result = {}
    for (label, metric), values in groups.items():
        result.setdefault(label, {})[metric] = avg(values)
    return result


def physics(records):
    values = defaultdict(list)
    for row in records:
        values["hook_max_error"].extend(row["audits"].values())
        for layer in row["layers"].values():
            p = layer["physics"]
            for group in ("cosines", "norm_ratios", "norms"):
                for key, v in p[group].items():
                    values[f"{group}/{key}"].append(v)
            for k, diag in p["diagnostics"].items():
                values[f"clipped/{k}"].append(diag["clipped"])
                if k == "final":
                    values["stopped_step"].append(diag["stopped_step"])
    return {k: dist(v) for k, v in values.items()}


def association(x, y):
    """Average within-request rank correlation and concordance on unequal outcomes."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(valid, x, np.nan), np.where(valid, y, np.nan)
    raw = row_rho(x, y)
    residual = row_rho(x - finite_mean(x, 0), y - finite_mean(y, 0))
    a, b = np.triu_indices(x.shape[1], 1)
    dx, dy = x[:, a] - x[:, b], y[:, a] - y[:, b]
    pairs = np.isfinite(dx) & np.isfinite(dy) & (dy != 0)
    concordance = (1 + np.sign(dx[pairs]) * np.sign(dy[pairs])) / 2
    return dict(rho=avg(raw), residual_rho=avg(residual), concordance=avg(concordance),
                n_rho=int(np.isfinite(raw).sum()), n_residual=int(np.isfinite(residual).sum()),
                n_pairs=int(pairs.sum()))


def _signals(kinds, scores):
    probs = [selectors.sigmoid(s["min_margin"]) for s in scores]
    return {name: avg(p for k, p in zip(kinds, probs, strict=True) if k in subset)
            for name, subset in SETS.items()}


def _crossed(queries, scores, groups, label):
    """Each row is an actual matched quadruple, with a common variant and context."""
    p = [selectors.sigmoid(s["min_margin"]) for s in scores]
    by_kind = {(q["kind"], q.get("variant")): v for q, v in zip(queries, p[1:], strict=True)}
    for q, p11 in zip(queries, p[1:], strict=True):
        if q["kind"] != probes.CROSSED:
            continue
        p00, p10, p01 = p[0], by_kind[q["context"], None], by_kind[probes.P1, q["variant"]]
        _append(groups, label + "/" + q["context"],
                dict(bare_p0=p00, context_p0=p10, bare_p1=p01, context_p1=p11,
                     interaction=p11 - p10 - p01 + p00))


def factorial(rows, truth, rank, stride, queries):
    results, crossed, causal = {}, defaultdict(list), defaultdict(list)
    for step in STEPS:
        support = sorted(rank[:4] if step == "final" else set(rank[:4]) | set(stride))
        for prop in PROPS:
            label = f"m{step}/{prop}"
            signals = []
            for i, row in rows.items():
                current = []
                for l in support:
                    layer = row["layers"][str(l)]
                    scores = layer["scores"][step][prop]
                    current.append(_signals(row["kinds"], scores))
                    _crossed(queries[i], scores, crossed, label)
                    if step == "final" and prop == "Nonlinear" and l in rank[:2]:
                        sites = layer["causal"]
                        for site in SITES:
                            _append(causal, site, _signals(row["kinds"], sites[site]))
                            _append(causal, site, {"edit": selectors.sigmoid(sites[site][0]["min_margin"])})
                        for key in ("gamma_subj", "gamma_ratio"):
                            for group, subset in SETS.items():
                                causal[key, group].append(avg(
                                    v for k, v in zip(row["kinds"], sites[key], strict=True) if k in subset))
                        _append(causal, "gamma_subj", {"edit": sites["bare_gamma"]})
                signals.append(current)
            for name in SETS:
                x = [[v[name] for v in subject] for subject in signals]
                for metric, field in OUTCOMES.items():
                    y = [[truth[i, l][field] for l in support] for i in rows]
                    results[f"{label}/{name}/{metric}"] = association(x, y)
    return dict(associations=results, crossed=_reduce(crossed), causal=_reduce(causal))


def _regimes(rank, stride):
    return {"CAL-Top2": rank[:2], "CAL-Top4": rank[:4], "Stride-4": stride, "All-L": sorted(rank)}


def decisions(row, rank, stride):
    """Use only proxy margins. Score every rule on identical supports."""
    regimes = dict(_regimes(rank, stride), **{"2-stage": row["shortlist"]})
    picks, estimates = {}, {}
    for step in STEPS:
        for prop in PROPS:
            for arm in ("combined", "C0", "C1"):
                if arm == "C1" and not SETS["C1_all_sem"].intersection(row["kinds"]):
                    continue
                if arm != "combined" and prop == "Linear":
                    continue
                ix = [j for j, k in enumerate(row["kinds"]) if j == 0 or arm == "combined"
                      or (k in probes.PREFIXES) == (arm == "C0")]
                kinds = [row["kinds"][j] for j in ix]
                base = [row["base"][j] for j in ix]
                scores = {}
                for key, layer in row["layers"].items():
                    values = layer["scores"].get(step, {}).get(prop)
                    if values is not None:
                        scores[int(key)] = selectors.summarize(kinds, [values[j] for j in ix], base)
                if arm == "combined":
                    estimates[f"m{step}/{prop}"] = scores
                for name, candidates in regimes.items():
                    if name == "All-L" and (step, prop) != ("1", "Linear"):
                        continue
                    if name == "2-stage" and (step, prop, arm) != ("1", "Nonlinear", "combined"):
                        continue
                    if step == "final" and name == "Stride-4":
                        continue
                    subset = {l: scores[l] for l in candidates}
                    for rule, pick in selectors.select(subset, rank).items():
                        picks[f"{name}/m{step}/{prop}/{arm}/{rule}"] = pick
    return picks, estimates


def _swaps(ids, picks, truth, relations):
    """Exact leave-self-out donor expectation. Singletons have no within-relation test."""
    result = {}
    for name in ("global", "within_relation"):
        effects = []
        for i in ids:
            donors = [j for j in ids if j != i and (name == "global" or relations[i] == relations[j])]
            if donors:
                effects.append(truth[i, picks[i]]["h_score"] -
                               fmean(truth[i, picks[j]]["h_score"] for j in donors))
        result[name] = avg(effects)
        result[name + "_n"] = len(effects)
    return result


def _stability(h, gain):
    if len(h) < 2:
        return {}
    return {i: {"H_emp": fmean(v for j, v in h.items() if j != i),
                "delta_SF": fmean(v for j, v in gain.items() if j != i)} for i in h}


def matched_editor_swaps(estimates, rankings, truths):
    """Change the source of trajectory scores while holding support and a0 fixed."""
    cells = {}
    pooled = defaultdict(list)
    for (model, editor), (rank, stride) in rankings.items():
        other = "rome" if editor == "alphaedit" else "alphaedit"
        cell = f"{model}/{editor}"
        donor = estimates.get(f"{model}/{other}")
        if donor is None:
            continue
        truth = truths[model, editor]
        gains = defaultdict(list)
        for i, variants in estimates[cell].items():
            for label, own in variants.items():
                swapped = donor[i][label]
                for name, candidates in _regimes(rank, stride).items():
                    if name == "All-L" and label != "m1/Linear":
                        continue
                    if name == "Stride-4" and label.startswith("mfinal"):
                        continue
                    if not all(l in own and l in swapped for l in candidates):
                        continue
                    a, b = [selectors.select({l: scores[l] for l in candidates}, rank)
                            for scores in (own, swapped)]
                    for rule in a:
                        key = f"{name}/{label}/combined/{rule}"
                        gain = truth[i, a[rule]]["h_score"] - truth[i, b[rule]]["h_score"]
                        gains[key].append(gain)
                        pooled[key].append(gain)
        cells[cell] = {k: dict(n=len(v), delta_H=avg(v)) for k, v in gains.items()}
    cells["macro"] = {k: dict(n=len(v), delta_H=avg(v)) for k, v in pooled.items()}
    return cells


def scoreboard(all_picks, truths, panel):
    relations = {i: r["metadata"]["relation_id"] for i, r in panel.items()}
    cells, pooled = {}, defaultdict(list)
    for (model, editor), picks in all_picks.items():
        truth = truths[model, editor]
        cell = cells[f"{model}/{editor}"] = {}
        other = all_picks.get((model, "rome" if editor == "alphaedit" else "alphaedit"), {})
        for method in sorted(set.union(*(set(p) for p in picks.values()))):
            layers = {i: p[method] for i, p in picks.items() if method in p}
            realized = {i: truth[i, l] for i, l in layers.items()}
            h = {i: r["h_score"] for i, r in realized.items()}
            sf = {i: truth[i, picks[i]["Strong-Fixed"]]["h_score"] for i in h}
            gain = {i: v - sf[i] for i, v in h.items()}
            metrics = {k: avg(r[field] for r in realized.values())
                       for k, field in dict(OUTCOMES, KR="kr").items()}
            swapped = [v - truth[i, other[i][method]]["h_score"] for i, v in h.items()
                       if method in other.get(i, {})]
            cell[method] = dict(**metrics, n=len(h), delta_SF=avg(gain.values()),
                                rescue=sum(v > 0 and sf[i] == 0 for i, v in h.items()),
                                harm=sum(v == 0 and sf[i] > 0 for i, v in h.items()),
                                wins=sum(v > 0 for v in gain.values()), losses=sum(v < 0 for v in gain.values()),
                                **_swaps(h, layers, truth, relations), swapped_editor=avg(swapped),
                                swapped_editor_n=len(swapped), picks=layers, loso=_stability(h, gain))
            pooled[method].append((cell[method], h, gain))
    macro = {}
    for method, components in pooled.items():
        stats = [a for a, _, _ in components]
        ids = set.union(*(set(h) for _, h, _ in components))
        h = {i: avg(m[i] for _, m, _ in components if i in m) for i in sorted(ids)}
        gain = {i: avg(g[i] for _, _, g in components if i in g) for i in h}
        macro[method] = {k: (sum(a[k] for a in stats) if k in ("n", "rescue", "harm", "wins", "losses")
                             or k.endswith("_n") else avg(a[k] for a in stats))
                         for k in stats[0] if k not in ("picks", "loso")}
        macro[method]["loso"] = _stability(h, gain)
    return dict(cells=cells, macro=macro)

def latency(rows, truth, rank, stride, oprank):
    """Reconstruct selection costs from synchronized stages, excluding audit and generation."""
    samples = defaultdict(list)
    for i, row in rows.items():
        t = row["timing"]
        for k, v in t.items():
            samples[k].append(v)
        layers = row["layers"]
        shared = sum(t[k] for k in ("base", "w0_cache", "dual"))
        first = shared + t["allL_m1"] + t["first_order_allL"]
        samples["All-L/linear"].append(first)
        samples["2-stage/m1"].append(first + sum(layers[str(l)]["replay_s"]["1"]
                                                   for l in row["shortlist"]))
        samples["full_Top2_scan_edit"].append(sum(truth[i, l]["edit_time_s"] for l in rank[:2]))
        for name, support in _regimes(rank, stride).items():
            if name == "All-L":
                continue
            for step in STEPS:
                if step == "final" and name == "Stride-4":
                    continue
                def opt(l, k):
                    return layers[str(l)]["physics"]["diagnostics"][k]["opt_time_s"]
                elapsed = shared + sum(opt(l, step) + layers[str(l)]["replay_s"][step] for l in support)
                label = f"{name}/m{step}"
                samples[label + "/selection"].append(elapsed)
                if name != "Stride-4":
                    pick = row["picks"][f"{label}/Nonlinear/combined/R1"]
                    tail = max(0, opt(pick, "final") - opt(pick, step))
                    samples[label + "/R1_warm_remaining_opt"].append(tail)
                    samples[label + "/R1_warm_total"].append(elapsed + tail)
                    samples[label + "/R1_cold_total"].append(elapsed + truth[i, pick]["edit_time_s"])
    for r in oprank:
        if r["case_id"] in rows and r["method"].startswith("OpRank-"):
            samples[r["method"] + "/cached_selection"].append(sum(r["stages"].values()))
    return {k: dist(v) for k, v in samples.items()}


def _stage2_macro(cells):
    result = {}
    for section in ("associations", "crossed", "causal"):
        groups = defaultdict(list)
        for value in cells.values():
            for key, metrics in value[section].items():
                _append(groups, key, metrics)
        result[section] = _reduce(groups)
        for (label, metric), values in groups.items():
            if metric.startswith("n_"):
                result[section][label][metric] = sum(values)
    return result


def analyze(bank, panel, records, scans, rankings, baselines, efficiency):
    report = dict(coverage=coverage(bank, panel), stage_I={}, stage_II={}, stage_IV={}, estimates={})
    decisions_by_cell, truths = {}, {}
    for (tag, editor), rows in records.items():
        cell = f"{tag}/{editor}"
        rank, stride = rankings[tag, editor]
        if set(rows) != set(panel):
            raise ValueError(f"Incomplete pilot cell {cell}")
        truth = truths[tag, editor] = {(i, l): scans[tag, editor, i, l] for i in rows for l in rank}
        picks = decisions_by_cell[tag, editor] = {}
        report["estimates"][cell] = {}
        queries = {}
        for i, row in rows.items():
            queries[i] = bank["records"][i]["positives"] + bank["backbones"][tag][i]["kept"]
            if row["kinds"] != ["edit", *(q["kind"] for q in queries[i])]:
                raise ValueError(f"Probe bank mismatch {cell} {i}")
            methods, estimates = decisions(row, rank, stride)
            report["estimates"][cell][i] = estimates
            row["picks"] = picks[i] = {**baselines[tag, editor][i], **methods}
            for name, support in _regimes(rank, stride).items():
                picks[i][name + " Oracle"] = min(support, key=lambda l: (-truth[i, l]["h_score"], l))
        report["stage_I"][cell] = physics(rows.values())
        report["stage_II"][cell] = factorial(rows, truth, rank, stride, queries)
        report["stage_IV"][cell] = latency(rows, truth, rank, stride, efficiency[tag, editor])
    report["stage_I"]["macro"] = physics(r for rows in records.values() for r in rows.values())
    report["stage_II"]["macro"] = _stage2_macro(report["stage_II"])
    report["stage_III"] = scoreboard(decisions_by_cell, truths, panel)
    report["stage_III"]["matched_editor_swaps"] = matched_editor_swaps(
        report["estimates"], rankings, truths)
    return report


def evaluate_criteria(report, criteria=None):
    """A criterion has name, path (list of JSON keys), op and numeric threshold."""
    import operator
    ops = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}
    checks = []
    for rule in criteria or []:
        value = report
        for key in rule["path"]:
            value = value[key]
        passed = None if value is None else ops[rule["op"]](value, rule["threshold"])
        checks.append(dict(**rule, value=value, passed=passed))
    if not checks:
        return dict(decision="PENDING", reason="Section 12 criteria unavailable. No thresholds inferred.",
                    checks=[])
    results = [r["passed"] for r in checks]
    return dict(decision="KILL" if False in results else "PENDING" if None in results else "GO",
                checks=checks)


def _fmt(v):
    if v is None:
        return "—"
    return f"{v:.5g}" if isinstance(v, float) else str(v)


def markdown(report):
    out = ["# Method v2 · Pilot-20", "", "Development only. Historical holdout is historical_dev.",
           "", "## Probe coverage and post-hoc audit", "",
           "Counts refer to queries with at least one matching evaluator prompt. "
           "Substring includes exact matches. Locality subject masking fits the probe slot.", ""]

    def table(headers, rows):
        out.extend([" | ".join(headers), " | ".join("---" for _ in headers)])
        out.extend(" | ".join(map(_fmt, row)) for row in rows)
        out.append("")

    kinds = [*probes.PREFIXES, probes.P1, probes.CROSSED, probes.MOVE, probes.NEG]
    for tag, records in report["coverage"].items():
        out.extend([f"### {tag}", ""])
        table(["ID", *kinds, "Mean p", "Evaluator", "Exact", "Substring", "Masked", "Max Jaccard"],
              ([i, *(r["counts"].get(k, 0) for k in kinds), avg(r["confidence"]), name,
                a["exact"], a["substring"], a["subject_masked"], a["max_jaccard"]]
               for i, r in records.items() for name, a in r["overlap"].items()))
    out.extend(["## Stage I · Trajectory physics", "",
                "Loss steps count completed updates. A checkpoint after stopping reuses the stopped vector.", ""])
    for cell, values in report["stage_I"].items():
        out.extend([f"### {cell}", ""])
        table(["Quantity", "N", "Mean", "Median", "P95", "Max"],
              ([k, *v.values()] for k, v in values.items()))
    out.extend(["## Stage II · Displacement, propagation and probe factorial", "",
                "Within-request Spearman uses the common union of CAL-Top4 and Stride-4, "
                "restricted to CAL-Top4 at terminal. Both axes are centered by layer for residual ρ. "
                "Discordant outcomes receive half credit for tied predictions. "
                "Signal is mean sigmoid of minimum margin. Missing estimates are excluded.", ""])
    for cell, values in report["stage_II"].items():
        out.extend([f"### {cell}", ""])
        table(["Checkpoint / propagation / probe / outcome", "ρ", "Residual ρ", "Concordance",
               "N ρ", "N residual", "Pairs"],
              ([k, *v.values()] for k, v in values["associations"].items()))
        for label in ("crossed", "causal"):
            section = values[label]
            cols = sorted(set().union(*(v.keys() for v in section.values())))
            if cols:
                table([label, *cols], ([k, *(v.get(c) for c in cols)] for k, v in section.items()))
    out.extend(["## Stage III · Selector scoreboard", "",
                "R1 uses soft constraints. R1_hard uses exact success. Restricted baselines use the first "
                "eligible calibration layer. Two-stage uses the two highest all-layer linear R2 scores at m1. "
                "C0 excludes all auxiliary probes. C1 excludes C0. Empty contrasts impose no constraint "
                "and use preservation 1. Rescue and harm are zero crossings of H relative to Strong-Fixed. "
                "Swap columns show H minus mean donor H, excluding self and singleton strata. "
                "Editor swap applies the other editor’s choice to the current editor’s scan. "
                "LOSO omits the same subject from all cells.", ""])
    stage = report["stage_III"]
    cols = ["n", "Eff", "Gen", "Loc", "KR", "H_emp", "delta_SF", "rescue", "harm", "wins", "losses",
            "global", "within_relation", "swapped_editor"]
    for cell, values in {"macro": stage["macro"], **stage["cells"]}.items():
        out.extend([f"### {cell}", ""])
        table(["Method", *cols, "LOSO min Δ", "LOSO max Δ"],
              ([k, *(v[c] for c in cols), min(d, default=None), max(d, default=None)]
               for k, v in values.items() for d in [[a["delta_SF"] for a in v["loso"].values()]]))
    out.extend(["### Matched editor swaps", "",
                "Paired H gain using own versus other editor trajectories with identical candidates "
                "and reference layer. Only complete common supports contribute.", ""])
    table(["Cell", "Method", "N", "Δ H"], ([cell, key, v["n"], v["delta_H"]]
          for cell, methods in stage["matched_editor_swaps"].items() for key, v in methods.items()))
    out.extend(["## Stage IV · Latency in seconds", "",
                "Selection estimates sum synchronized stages including shared all-layer dual and base costs. "
                "Optimization checkpoints are cumulative. Warm totals include remaining R1 optimization, "
                "excluding weight application. Cold totals and full Top2 use historical scan edit times. "
                "OpRank uses cached historical pilot timings. Frozen probe generation is offline.", ""])
    for cell, values in report["stage_IV"].items():
        out.extend([f"### {cell}", ""])
        table(["Stage", "N", "Median", "P95"], ([k, v["n"], v["median"], v["p95"]] for k, v in values.items()))
    gates = report["go_kill"]
    out.extend(["## Section 12 · Go / Kill", "", gates["decision"], "", gates.get("reason", ""), ""])
    if gates["checks"]:
        table(["Criterion", "Value", "Test", "Threshold", "Pass"],
              ([x[k] for k in ("name", "value", "op", "threshold", "passed")] for x in gates["checks"]))
    return "\n".join(out)


def write_reports(report, directory, criteria=None):
    report["go_kill"] = evaluate_criteria(report, criteria)
    pilot_runner.atomic(directory / "pilot_report.json", json.dumps(report, allow_nan=False, indent=2))
    pilot_runner.atomic(directory / "pilot_report.md", markdown(report))


def main(argv=None):
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--criteria", type=Path, help="Frozen Section 12 criteria in JSON format")
    args = parser.parse_args(argv)
    bank = pilot_runner.load_bank(data.BANK)
    sha = pilot_runner.digest(bank)
    directory = data.OUT / "pilot"
    records, rankings, baselines, efficiency = {}, {}, {}, {}
    scans = data.load_scans()
    for tag, editor in data.CELLS:
        cell = tag, editor
        file = f"{tag}_{editor}.jsonl"
        records[cell] = pilot_runner.load_records(directory / file, tag, editor, sha)
        rankings[cell] = data.calibration(tag, editor, scans)
        baselines[cell] = data.load_baselines(tag, editor, rankings[cell][0])
        efficiency[cell] = list(data.jsonl([data.P8 / "efficiency" / file]))
    report = analyze(bank, data.pilot(), records, scans, rankings, baselines, efficiency)
    write_reports(report, directory, json.loads(args.criteria.read_text()) if args.criteria else None)


if __name__ == "__main__":
    main()
