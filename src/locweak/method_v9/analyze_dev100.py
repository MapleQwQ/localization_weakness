"""Frozen CORE-Loc confirmation. Only this post-hoc stage joins proxy choices to scans."""
import argparse
from collections import defaultdict
import json
from statistics import fmean

from . import data, dev100_runner as runner, probes, probes_v2 as bank_io, replay, selectors
from .analyze_pilot import SETS, _fmt, avg
from .audit import audit_probe_overlap
from .pilot_runner import atomic, digest
from .r2_stats import DRAWS, SEED, holm, paired, relation_swap

CORE = "CORE-Loc (Top4, R2)"
FAST = "CORE-Loc-Fast (Top2, R2)"
LINEAR = "Terminal Linear (Top4, R2)"
TRUNC = "Truncated m5 (Top4, R2)"
NO_NEG = "No-Contrast HM(Ê,Ĝ) (Top4)"
SF = "Strong-Fixed"
WR = "Within-Relation Conditional Swap"
MATCH = "Matched-Editor Swap"
FAMILY = (SF, LINEAR, TRUNC, NO_NEG, WR, MATCH)
METRICS = dict(Eff="eff", Gen="gen", Loc="loc", KR="kr", H_emp="h_score")


def split_ids(splits):
    emp, hist = ([r["id"] for r in splits[k]] for k in ("empirical", "historical_holdout"))
    pilot = set(data.PILOT_20_IDS)
    e, h = ([i for i in group if i not in pilot] for group in (emp, hist))
    return {"DEV-80": e + h, "DEV-100": emp + hist, "EMP-50": emp, "HIST-50": hist,
            "EMP-40": e, "HIST-40": h, "Pilot-20": list(data.PILOT_20_IDS)}


def estimates(row, field="final", arm="combined", support=None):
    ix = [j for j, k in enumerate(row["kinds"]) if j == 0 or arm == "combined"
          or (k in probes.PREFIXES) == (arm == "C0")]

    def subset(v):
        return [v[j] for j in ix]

    return {int(l): selectors.summarize(subset(row["kinds"]), subset(item[field]), subset(row["base"]))
            for l, item in row["layers"].items() if support is None or int(l) in support}


def choose(scores, support):
    return selectors.R2_Counterfactual_H({l: scores[l] for l in support})


def decisions(row, rank):
    top, fast = rank[:4], rank[:2]
    scores = estimates(row)
    own = {l: scores[l] for l in top}
    c0 = estimates(row, arm="C0", support=top)
    picks = {
        CORE: choose(own, top), FAST: choose(own, fast),
        LINEAR: choose(estimates(row, "linear", support=top), top),
        TRUNC: choose(estimates(row, "m5", support=top), top),
        NO_NEG: min(top, key=lambda l: (-selectors._hm(own[l]["E_soft"], own[l]["G"]), l)),
        "C0-Only (Top4, R2)": choose(c0, top), "C0-Only (Top2, R2)": choose(c0, fast),
        "Constrained R1 (Top4)": selectors.R1_Constrained_UG(own, rank[0], rank=rank),
    }
    # Preserve the pilot convention. With no semantic positives G is undefined.
    if SETS["C1_all_sem"].intersection(row["kinds"]):
        picks["C1-Only (Top4, R2)"] = choose(estimates(row, arm="C1", support=top), top)
    return picks, scores


def matched_editor_swaps(ids, scores, ranks, truth):
    """Use both score maps on the recipient's own four layers and own ground truth."""
    gains, changes, cells = defaultdict(list), [], {}
    for (tag, editor), rank in ranks.items():
        cell = tag, editor
        donor = tag, runner.other_editor(editor)
        diffs, changed = [], []
        for i in ids:
            a, b = (choose(scores[c][i], rank[:4]) for c in (cell, donor))
            delta = truth[cell][i, a]["h_score"] - truth[cell][i, b]["h_score"]
            diffs.append(delta)
            gains[i].append(delta)
            changed.append(a != b)
        changes.extend(changed)
        cells["/".join(cell)] = dict(n=len(diffs), delta_H=fmean(diffs), layer_change_rate=fmean(changed))
    effects = {i: fmean(v) for i, v in gains.items()}
    return dict(n_subjects=len(effects), n_instances=len(changes), delta_H=fmean(effects.values()),
                layer_change_rate=fmean(changes), per_cell=cells), effects


def metrics(items):
    """Items are pairs of method and Strong-Fixed endpoints."""
    if not items:
        return dict(n=0)
    diff = [a["h_score"] - b["h_score"] for a, b in items]
    return dict(n=len(items), **{k: avg(a[field] for a, _ in items) for k, field in METRICS.items()},
                delta_SF=fmean(diff), wins=sum(x > 0 for x in diff), losses=sum(x < 0 for x in diff),
                rescue=sum(a["h_score"] > 0 == b["h_score"] for a, b in items),
                harm=sum(b["h_score"] > 0 == a["h_score"] for a, b in items))


def scoreboard(ids, picks, truth):
    collected, cells = defaultdict(list), {}
    for cell, rows in picks.items():
        methods = defaultdict(list)
        for i in ids:
            for name, l in rows[i].items():
                item = truth[cell][i, l], truth[cell][i, rows[i][SF]]
                methods[name].append(item)
                collected[name].append(item)
        cells["/".join(cell)] = {k: metrics(v) for k, v in methods.items()}
    return dict(cells=cells, macro={k: metrics(v) for k, v in collected.items()})


def concentration(effects):
    top = sorted(effects, key=lambda i: -abs(effects[i]))[:3]
    total = sum(map(abs, effects.values()))
    return dict(top3={i: effects[i] for i in top},
                absolute_share=sum(abs(effects[i]) for i in top) / total if total else None,
                excluding_top3=avg(v for i, v in effects.items() if i not in top))


def family_tests(effects, emp, permutation_p, draws=DRAWS):
    if set(effects) != set(FAMILY):
        raise ValueError("Expected exactly six predeclared comparisons")
    results = {}
    for name in FAMILY:
        test = paired(effects[name], emp, draws)
        test["p"] = permutation_p if name == WR else test["p_randomization"]
        test["test"] = "relation-blocked permutation" if name == WR else "paired subject sign flip"
        results[name] = test
    for name, p in holm({k: r["p"] for k, r in results.items()}).items():
        results[name]["p_holm"] = p
    return results


def split_report(ids, relations, picks, scores, ranks, truth, *, draws=0):
    result = scoreboard(ids, picks, truth)
    layers = {cell: {i: rows[i][CORE] for i in ids} for cell, rows in picks.items()}
    wr, within = relation_swap(ids, relations, layers, truth, draws=draws)
    matched, cross = matched_editor_swaps(ids, scores, ranks, truth)
    for cell, methods in result["cells"].items():
        methods[CORE].update(wr_swap=wr["per_cell"][cell], matched_editor=matched["per_cell"][cell]["delta_H"])
    effects = {WR: within, MATCH: cross}
    for name in FAMILY[:4]:
        effects[name] = {
            i: fmean(truth[c][i, layers[c][i]]["h_score"] - truth[c][i, picks[c][i][name]]["h_score"]
                     for c in picks) for i in ids}
    coverage = {"n_loc == 0": [], "n_loc > 0": []}
    for c in picks:
        for i in ids:
            l = layers[c][i]
            group = "n_loc > 0" if scores[c][i][l]["n_loc"] else "n_loc == 0"
            coverage[group].append((truth[c][i, l], truth[c][i, picks[c][i][SF]]))
    result.update(n_subjects=len(ids), within_relation=wr, matched_editor=matched,
                  influence={k: concentration(v) for k, v in effects.items()},
                  contrast_coverage={k: metrics(v) for k, v in coverage.items()})
    return result, effects


def audit_summary(records):
    rows = [r["audit"] for cell in records.values() for r in cell.values() if "audit" in r]
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), winner_agreement=fmean(r["winner_matches_bf16"] for r in rows),
                winner_matches_bf16=sum(r["winner_matches_bf16"] for r in rows),
                max_token_margin_error=max(r["max_token_margin_error"] for r in rows),
                sign_flip_count=sum(r["sign_flip_count"] for r in rows),
                cases_with_flips=sum(r["sign_flip_count"] > 0 for r in rows))


def causal_summary(records, ranks):
    groups = dict(SETS, edit={"edit"})
    signals = defaultdict(list)
    for cell, rows in records.items():
        for i in data.PILOT_20_IDS:
            row = rows[i]
            for l in ranks[cell][:2]:
                item = row["layers"][str(l)]
                for site in replay.SITES:
                    scores = item["final"] if site == "all_token" else item["causal"][site]
                    for name, kinds in groups.items():
                        values = [selectors.sigmoid(s["min_margin"])
                                  for k, s in zip(row["kinds"], scores, strict=True) if k in kinds]
                        if values:
                            signals[site, name].append(fmean(values))
    return {site: {name: dict(n=len(signals[site, name]), mean=avg(signals[site, name]))
                   for name in groups} for site in replay.SITES}


def overlap(bank, panel):
    """Count each used query once per backbone and scope, even with multiple label hits."""
    fields = ("exact", "substring", "subject_masked", "jaccard")
    cache, result = {}, {}
    for tag in bank["backbones"]:
        totals = defaultdict(list)
        for i in panel:
            for q in bank_io.queries(bank, tag, i):
                key = i, q["prompt"], q["subject"]
                if key not in cache:
                    same, broad = {}, defaultdict(float)
                    for j, row in panel.items():
                        for label, detail in audit_probe_overlap([q], row).items():
                            for field in fields:
                                value = detail["details"][0][field]
                                if i == j:
                                    same[label, field] = value
                                broad[label, field] = max(broad[label, field], value)
                    cache[key] = same, broad
                for scope, values in zip(("same_request", "panel_wide"), cache[key], strict=True):
                    for (label, field), v in values.items():
                        totals[scope, label, field].append(v)
        result[tag] = {}
        for (scope, label, field), values in totals.items():
            item = result[tag].setdefault(scope, {}).setdefault(label, dict(n=len(values)))
            if field == "jaccard":
                item["max_jaccard"] = max(values)
            else:
                item[field] = int(sum(values))
    return result


def calfree_report(free, picks, truth):
    choices = {}
    for cell, rows in free.items():
        choices[cell] = {}
        for i, row in rows.items():
            scores = estimates(row)
            methods = {k: picks[cell][i][k] for k in (SF, "CT", "WilKE", "FiDAL out@1", "OpRank-AllL", CORE)}
            methods["OpRank-Top4 mfinal"] = choose(scores, row["oprank_top4"])
            methods["Stride-4 mfinal"] = choose(scores, row["stride_4"])
            choices[cell][i] = methods
    if not choices:
        return dict(complete=False, cells={}, macro={})
    return dict(scoreboard(data.PILOT_20_IDS, choices, truth), complete=set(choices) == set(picks))


def analyze(bank, splits, records, scans, ranks, baselines, free, draws=DRAWS):
    ids = split_ids(splits)
    panel = {r["id"]: r for r in splits["dev100"]}
    picks, scores, truth = {}, {}, {}
    for cell, rows in records.items():
        rank = ranks[cell]
        truth[cell] = {(i, l): scans[(*cell, i, l)] for i in panel for l in rank}
        picks[cell], scores[cell] = {}, {}
        for i in panel:
            methods, scores[cell][i] = decisions(rows[i], rank)
            for label, support in (("CAL-Top2", rank[:2]), ("CAL-Top4", rank[:4]), ("All-L", rank)):
                methods[label + " Oracle"] = min(support, key=lambda l: (-truth[cell][i, l]["h_score"], l))
            base = dict(baselines[cell][i])
            base["Dev-Modal Static (transductive)"] = base.pop("Dev-Modal Static")
            picks[cell][i] = dict(methods, **base)
    relations = {i: row["metadata"]["relation_id"] for i, row in panel.items()}
    report = dict(bank_sha=digest(bank), seed=SEED, draws=draws, splits={},
                  picks={"/".join(c): v for c, v in picks.items()})
    for name, group in ids.items():
        primary = name == "DEV-80"
        result, effects = split_report(group, relations, picks, scores, ranks, truth,
                                       draws=draws if name in ("DEV-80", "DEV-100") else 0)
        report["splits"][name] = result
        if primary:
            emp = set(ids["EMP-40"])
            report["holm_family"] = family_tests(effects, emp, result["within_relation"]["p_permutation"], draws)
            report["EMP40_minus_HIST40"] = {
                k: paired(effects[k], emp, draws, interaction=True) for k in FAMILY[:4]}
    report.update(bf16=audit_summary(records), causal=causal_summary(records, ranks),
                  calfree_pilot=calfree_report(free, picks, truth), overlap=overlap(bank, panel))
    return report


def markdown(report):
    out = ["# CORE-Loc confirmation", "",
           "DEV-80 is primary. Historical holdout is development data. Positive ΔH favors CORE-Loc.",
           f"Paired split-stratified subject bootstrap with {report['draws']:,} draws and seed {report['seed']}. "
           "Tests are two-sided. The conditional swap uses relation-blocked derangements. "
           "The remaining tests flip paired subject signs. Each subject keeps all cells together.", "",
           "## DEV-80 Holm family", ""]

    def table(headers, rows):
        out.extend([" | ".join(headers), " | ".join("---" for _ in headers)])
        out.extend(" | ".join(map(_fmt, row)) for row in rows)
        out.append("")

    table(["Comparator", "Subjects", "ΔH", "95% low", "95% high", "p", "Holm p"],
          ([k, v["n_subjects"], v["estimate"], *v["ci95"], v["p"], v["p_holm"]]
           for k, v in report["holm_family"].items()))
    table(["EMP40 − HIST40", "ΔΔH", "95% low", "95% high"],
          ([k, v["estimate"], *v["ci95"]] for k, v in report["EMP40_minus_HIST40"].items()))
    out.extend(["C1-only omits requests with no semantic rewrites. Empty contrast sets use preservation 1. "
                "Rescue and harm count H crossing zero relative to Strong-Fixed. "
                "Within-relation swaps exclude self and singleton relations. "
                "Matched swaps hold the recipient’s support and endpoint fixed.", ""])
    fields = ["n", *METRICS, "delta_SF", "rescue", "harm", "wins", "losses"]

    def methods(rows):
        table(["Method", *fields], ([k, *(v.get(f) for f in fields)] for k, v in rows.items()))

    for name, result in report["splits"].items():
        out.extend([f"## {name}", ""])
        methods(result["macro"])
        table(["Cell", *fields, "wr_swap", "matched_editor"],
              ([cell, *(v[CORE][f] for f in fields), v[CORE]["wr_swap"], v[CORE]["matched_editor"]]
               for cell, v in result["cells"].items()))
        wr, matched = result["within_relation"], result["matched_editor"]
        table(["Swap", "Subjects", "Instances", "ΔH", "Relation balanced", "Layer change", "Permutation p"],
              [[WR, wr["n_subjects"], wr["n_instances"], wr["recipient_equal"], wr["relation_balanced"],
                wr["layer_change_rate"], wr.get("p_permutation")],
               [MATCH, matched["n_subjects"], matched["n_instances"], matched["delta_H"], None,
                matched["layer_change_rate"], None]])
        table(["Contrast coverage", *fields],
              ([k, *(v.get(f) for f in fields)] for k, v in result["contrast_coverage"].items()))
        table(["Comparator", "Top 3 by absolute effect", "Absolute share", "ΔH excluding top 3"],
              ([k, ", ".join(v["top3"]), v["absolute_share"], v["excluding_top3"]]
               for k, v in result["influence"].items()))
        table(["Omitted relation", "Within-relation ΔH"], wr["leave_one_relation_out"].items())
    out.extend(["## Materialized BF16 audit", ""])
    table(["Measure", "Value"], report["bf16"].items())
    out.extend(["## Pilot-20 causal decomposition", "",
                "Mean sigmoid of the minimum token margin, averaged within each subject, cell and layer.", ""])
    table(["Site", "Probe group", "N", "Mean"], ([site, k, v["n"], v["mean"]]
          for site, groups in report["causal"].items() for k, v in groups.items()))
    out.extend(["## Calibration-free Pilot-20", ""])
    free = report["calfree_pilot"]
    if not free["complete"]:
        out.extend([f"Partial coverage of {len(free['cells'])} cells. Rerun after all pilot cells finish.", ""])
    if free["macro"]:
        methods(free["macro"])
    out.extend(["## Post-hoc overlap", "", "Each query counts at most once per label set and scope.", ""])
    cols = ["n", "exact", "substring", "subject_masked", "max_jaccard"]
    table(["Model", "Scope", "Labels", *cols],
          ([tag, scope, label, *(r[c] for c in cols)] for tag, scopes in report["overlap"].items()
           for scope, labels in scopes.items() for label, r in labels.items()))
    return "\n".join(out)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    bank = bank_io.load_bank("dev100")
    splits, scans = data.load_splits(), data.load_scans()
    ranks = {c: data.calibration(*c, scans)[0] for c in data.CELLS}
    records, free, baselines = {}, {}, {}
    for cell, rank in ranks.items():
        tag, editor = cell
        donor = ranks[tag, runner.other_editor(editor)]
        records[cell] = runner.load_records(runner.DEV, *cell, bank, rank, donor, complete=True)
        baselines[cell] = data.load_baselines(*cell, rank)
        pilot = runner.load_records(runner.FREE, *cell, bank)
        if len(pilot) == len(data.PILOT_20_IDS):
            free[cell] = pilot
    report = analyze(bank, splits, records, scans, ranks, baselines, free)
    path = bank_io.OUT / "dev100_report.json"
    atomic(path, json.dumps(report, allow_nan=False, indent=2))
    atomic(path.with_suffix(".md"), markdown(report))


if __name__ == "__main__":
    main()
