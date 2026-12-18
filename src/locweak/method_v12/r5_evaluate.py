"""Offline RTEP evaluation. Freeze all physical choices before the endpoint join."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ..method_v9 import data
from ..method_v11.panels import FACTS, PANELS
from . import r5_runner as runner, r5_rtep
from .evaluate import BASELINES, DRAWS, METRICS, SF, baselines, correlation, swap
from .r3_evaluate import contrast, outcomes
from .r4_evaluate import JR, LA, QA, QR, source_panel

PRIMARY, FIRST, DROL = METHODS = ("RTEP-k3", "RTEP-k1", "DROL-Bg8")


def freeze(panel, root):
    picks, info = ({c: {} for c in data.CELLS} for _ in range(2))
    for tag in data.PHASE7_MODELS:
        identity = None
        stamps = {}
        for i in PANELS[panel]:
            source = source_panel(panel, i)
            if source not in stamps:
                stamps[source] = runner.stamp(tag, source)
            expected = dict(stamps[source])
            if identity is not None:
                expected.update(identity=identity)
            a, meta = runner.read(root / source / tag / f"{i}.npz", expected)
            identity = meta["identity"]
            for e, editor in enumerate(runner.EDITORS):
                c = tag, editor
                results = r5_rtep.score_all(a, editor)
                picks[c][i] = {k: v.layer for k, v in results.items()}
                b = a["b_pos"][e, 1]
                info[c][i] = dict(
                    meta=meta, scores={k: results[k].scores for k in METHODS},
                    invalid={k: int((~v.valid).sum()) for k, v in results.items()},
                    degenerate={k: int(v.degenerate_zero_nuisance.sum()) for k, v in results.items()},
                    zero={k: int(np.all(v.scores[v.valid] == 0)) for k, v in results.items()},
                    cosine=a["v_cos_1_3"][e],
                    ranks={name: correlation(b[:, 0], b[:, j], ranks=True)
                           for j, name in enumerate(r5_rtep.VIEWS) if j})
    return picks, info


def mean(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def diagnostics(ids, info):
    """Setup and probe work are shared. Native times measure the optimizer alone."""
    models = {}
    for tag in dict.fromkeys(c[0] for c in info):
        rows = [info[tag, "rome"][i]["meta"] for i in ids]
        generated = [sum(s == "generated" for s in r["ref_source"].values()) for r in rows]
        native = {}
        for editor in runner.EDITORS:
            records = [info[tag, editor][i] for i in ids]
            item = dict(mean_v_cos_1_3=mean(x for r in records for x in r["cosine"]),
                        bare_spearman_k3={k: mean(r["ranks"][k] for r in records)
                                          for k in r5_rtep.VIEWS[1:]})
            for k in ("k1", "k3"):
                item[k] = {}
                for cold, label in ((True, "cold"), (False, "warm")):
                    samples = [r["native"][editor][k] for r in rows if r["cold"] == cold]
                    item[k][label] = dict(
                        requests=len(samples), seconds=mean(s["seconds"] for s in samples),
                        layer_seconds=mean(t for s in samples for t in s.get("layer_seconds", [])),
                        backward_count=sum(s["backward_count"] for s in samples),
                        peak_vram_mb=max((s["peak_vram_mb"] for s in samples), default=None))
            native[editor] = item
        models[tag] = dict(generated=sum(generated), generation_rate=mean(generated)/2,
                           two_generated=generated.count(2), r3_reused=sum(
                               r["quality"]["origin"] == "r3" for r in rows),
                           cold_seconds=mean(r["timing"]["request"] + sum(r["setup"].values())
                                             for r in rows if r["cold"]),
                           warm_seconds=mean(r["timing"]["request"] for r in rows if not r["cold"]),
                           backward_count=sum(r["backward_count"] for r in rows),
                           peak_vram_mb=max(max(r["peak_vram_mb"], r["setup_peak_vram_mb"]) for r in rows),
                           native=native)
    return models


def pair_auc(scores, outcome, eligible):
    """Within-request concordance on unequal outcomes, pooling pairs in a cell.

    Layer adjustment subtracts the cell's per-physical-layer score mean
    across requests before conditioning. No endpoints enter the adjustment.
    """
    scores = np.asarray(scores, float)
    finite = np.isfinite(scores)
    counts = finite.sum(0)
    center = np.where(finite, scores, 0.).sum(0) / np.maximum(counts, 1)
    i, j = np.triu_indices(scores.shape[1], 1)
    mask = eligible & finite
    dy = outcome[:, i] - outcome[:, j]
    use = mask[:, i] & mask[:, j] & (dy != 0)

    def auc(x):
        d = (x[:, i][use] - x[:, j][use]) * np.sign(dy[use])
        return float(((d > 0) + .5 * (d == 0)).mean()) if d.size else None

    return dict(raw=auc(scores), layer_adjusted=auc(scores - center), pairs=int(use.sum()),
                subjects=int(use.any(1).sum()))


def discrimination(endpoints, scores):
    """Compare all three on the same admissible pairs."""
    tables = {}
    for c, y in endpoints.items():
        table = tables["/".join(c)] = {}
        common = np.logical_and.reduce([np.isfinite(scores[c][k]) for k in METHODS])
        eff = (y[..., 0] == 1) & common
        for k in METHODS:
            x = scores[c][k]
            table[k] = dict(Gen=pair_auc(x, y[..., 1], eff & (y[..., 2] >= .5)),
                            Loc=pair_auc(x, y[..., 2], eff))
    macro = {}
    for k in METHODS:
        macro[k] = {}
        for metric in ("Gen", "Loc"):
            rows = [table[k][metric] for table in tables.values()]
            macro[k][metric] = {key: mean(r[key] for r in rows) for key in ("raw", "layer_adjusted")}
            macro[k][metric].update(pairs=sum(r["pairs"] for r in rows),
                                    subjects=sum(r["subjects"] for r in rows))
    return {**tables, "macro": macro}


def analyze(ids, picks, truth, info, relations, draws=DRAWS):
    cells, n = list(picks), len(ids)
    labels = ["/".join(c) for c in cells] + ["macro"]
    names = list(picks[cells[0]][ids[0]])
    tables = {k: {} for k in labels}
    groups = defaultdict(list)
    for j, i in enumerate(ids):
        groups[relations[i]].append(j)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    signs = np.random.default_rng(43).choice([-1, 1], size=counts.shape)
    endpoints = {c: np.array([[[row[k] for k in METRICS.values()] for row in layers]
                              for layers in truth[c]], float) for c in cells}
    if any(len(y) != n or not np.isfinite(y).all() for y in endpoints.values()):
        raise ValueError("Invalid endpoints")
    scores = {c: {k: np.stack([info[c][i]["scores"][k] for i in ids]) for k in METHODS} for c in cells}
    auc = discrimination(endpoints, scores)
    results = {}
    for name in names:
        measured = [outcomes(endpoints[c], [picks[c][i][name] for i in ids]) for c in cells]
        results[name] = tuple(map(np.stack, zip(*measured, strict=True)))

    def paired(name, ref, subset):
        delta = (results[name][0][subset, :, -1] - results[ref][0][subset, :, -1]).mean(0)
        return contrast(ids, delta, counts, signs)

    swaps = {}
    for name, (values, cross, failures, bins, _) in results.items():
        global_swap = swap(cross, [list(range(n))], draws, 42)
        within = swap(cross, groups.values(), draws, 43)
        refs = [*BASELINES, DROL]
        if name in (PRIMARY, FIRST):
            swapped = name.replace("RTEP-", "RTEP-Swapped-")
            refs += [k for k in names if k.endswith(name[-3:]) and k != name]
            if name == PRIMARY:
                refs.append(FIRST)
            subsets = {"non-LA": [j for j, c in enumerate(cells) if c != LA],
                       "JR": [cells.index(JR)], "QR": [cells.index(QR)]}
            swaps[name] = {k: paired(name, swapped, v) for k, v in subsets.items()}
        for j, label in enumerate(labels):
            subset = slice(None) if label == "macro" else slice(j, j+1)
            metrics = dict(zip(METRICS, values[subset].mean((0, 1)).tolist(), strict=True))
            contrasts = {ref: paired(name, ref, subset) for ref in refs}
            matrix = cross[subset].mean(0)
            background = float((matrix.sum() - matrix.trace()) / (n * (n-1)))
            population = background - float(results[SF][0][subset, :, -1].mean())
            matching = metrics["H_emp"] - background
            if (abs(population + matching - contrasts[SF]["delta_H"]) > 1e-12 or
                    abs(matching - global_swap[j]["delta_H"]) > 1e-12):
                raise AssertionError("Inconsistent population/matching decomposition")
            selected = [info[c][i] for c in cells[subset] for i in ids]
            wins = [picks[c][i][name] for c in cells[subset] for i in ids]
            depth = max(endpoints[c].shape[1] for c in cells[subset])
            tables[label][name] = dict(
                **metrics, contrasts=contrasts, B_pi=background, population=population, matching=matching,
                global_swap=global_swap[j], within_relation=within[j],
                depth=dict(zip(("shallow", "middle", "late"), bins[subset].sum(0).astype(int).tolist())),
                failures=dict(zip(("Eff=0", "Eff=1&Gen=0", "Loc<0.5", "KR<0.95"),
                                  failures[subset].sum(0).astype(int).tolist())),
                winner_histogram=np.bincount(wins, minlength=depth).tolist(),
                invalid_layers=sum(r["invalid"].get(name, 0) for r in selected),
                degenerate_zero_nuisance=sum(r["degenerate"].get(name, 0) for r in selected),
                all_zero_requests=sum(r["zero"].get(name, 0) for r in selected))
    return dict(ids=list(ids), tables=tables, auc=auc, draws=draws, seeds=[42, 43],
                swapped=swaps, picks={"/".join(c): picks[c] for c in cells})


def gates(report):
    """Directional mechanism checks and frozen panel thresholds. No model selection."""
    macro = report["tables"]["macro"]
    row, auc = macro[PRIMARY], report["auc"]["macro"]
    refs = row["contrasts"]
    checks = {f"H above {k}": v["delta_H"] > 0 for k, v in refs.items()}
    for metric in ("Gen", "Loc"):
        for key in ("raw", "layer_adjusted"):
            x = auc[PRIMARY][metric][key]
            for ref in (FIRST, DROL):
                y = auc[ref][metric][key]
                checks[f"{metric} {key} AUC above {ref}"] = None if x is None or y is None else x > y
    for c in (JR, LA, QR, QA):
        label = "/".join(c)
        for ref in (DROL, "RTEP-W-k3", "RTEP-NoErosion-k3"):
            checks[f"{label} H above {ref}"] = report["tables"][label][PRIMARY]["contrasts"][ref]["delta_H"] > 0
    for label, test in report["swapped"][PRIMARY].items():
        checks[f"{label} beats swapped"] = test["delta_H"] > 0
    screen = {}
    if report["panel"] == "fresh20":
        p = row["within_relation"]["p_permutation"]
        screen.update({"H >= 0.720": row["H_emp"] >= .720, "Eff >= 0.99": row["Eff"] >= .99,
                       "Loc >= 0.88": row["Loc"] >= .88, "Within-Rel p < 0.05": p is not None and p < .05})
        for ref in (SF, DROL):
            screen[f"beats {ref}"] = refs[ref]["delta_H"] > 0
            screen[f"beats {ref} after Leave-3"] = refs[ref]["leave_top3_out"] > 0
    if report["panel"] == "dev80":
        op = report["swapped"][PRIMARY]["non-LA"]
        screen.update({"H >= 0.665": row["H_emp"] >= .665, "fixed CI lower > 0": refs[SF]["ci95"][0] > 0,
                       "positive non-LA swap p < 0.05": op["delta_H"] > 0 and op["p_sign_flip"] < .05})
    return dict(mechanism=checks, screen=screen)


def markdown(report):
    lines = [f"# RTEP · {report['panel']} · All-L", ""]
    if report["localization_failures"]:
        return "\n".join(lines + ["No valid placement. Endpoint join withheld.",
                                  json.dumps(report["localization_failures"])])

    def fmt(x):
        return "—" if x is None else f"{x:.5f}"

    def line(*items):
        lines.append("|" + "|".join(map(str, items)) + "|")

    def header(*names):
        lines.append("")
        line(*names)
        line(*(["---"] * len(names)))

    def paired(name, ref, r):
        line(name, ref, fmt(r["delta_H"]), ", ".join(map(fmt, r["ci95"])), fmt(r["p_sign_flip"]),
             fmt(r["leave_top3_out"]), fmt(r["leave_top3_pos_out"]))

    lines += [f"{len(report['ids'])} requests. Macro weights cells equally. "
              f"Paired subject bootstrap and two-sided sign flips use {report['draws']} draws, seeds 42 and 43. "
              "Global and within-relation p use shared one-sided subject permutations. "
              "Within-relation excludes singletons. Leave-3 removes the largest absolute differences. "
              "Leave-positive removes up to three largest positive differences.",
              "", "AUC compares unequal outcomes between physical layers of the same request on common valid support. "
              "Score ties count half. Adjusted scores subtract each layer's mean across requests in the cell. "
              "Gen requires Eff=1 and Loc≥0.5. Loc requires Eff=1. Counts sum eligible pairs.",
              "", "RTEP breaks zero ties by physical order. DROL retains its signed tie rule. "
              "An unbounded positive zero-noise placement is invalid. Failure categories can overlap.",
              "", "## RTEP-k3 falsification checks"]
    for name, checks in report["gates"].items():
        if checks:
            lines += ["", f"### {name}", ""]
            for k, v in checks.items():
                lines.append(f"- {k}  " + ("undefined" if v is None else "PASS" if v else "FAIL"))
    cols = ["Δ H", "95% CI", "Flip p", "Leave-3", "Leave-positive"]
    header("Operator contrast", "Cells", *cols)
    for name, groups in report["swapped"].items():
        for label, r in groups.items():
            paired(name, label, r)
    lines += ["", "## Collection", "",
              "Request cold time includes shared load, bank and panel preparation. "
              "Native seconds are means per request excluding setup and probes. "
              "Backward counts sum each group. Peaks are allocated MiB."]
    header("Model", "Generated refs", "Rate", "Both", "R3 reused", "Cold s", "Warm s", "Backwards", "Peak")
    for tag, d in report["diagnostics"].items():
        line(tag, d["generated"], fmt(d["generation_rate"]), d["two_generated"], d["r3_reused"],
             fmt(d["cold_seconds"]), fmt(d["warm_seconds"]), d["backward_count"], fmt(d["peak_vram_mb"]))
    header("Cell", "Step", "Run", "N", "Native s", "s/layer", "Backwards", "Peak")
    for tag, d in report["diagnostics"].items():
        for editor, item in d["native"].items():
            for k in ("k1", "k3"):
                for run, v in item[k].items():
                    line(f"{tag}/{editor}", k, run, v["requests"], fmt(v["seconds"]), fmt(v["layer_seconds"]),
                         v["backward_count"], fmt(v["peak_vram_mb"]))
    header("Cell", "cos(v1,v3)", "k3 bare vs gp1", "vs ref1", "vs ref2", "vs gp2")
    for tag, d in report["diagnostics"].items():
        for editor, item in d["native"].items():
            line(f"{tag}/{editor}", fmt(item["mean_v_cos_1_3"]), *map(fmt, item["bare_spearman_k3"].values()))
    for label in ["macro", *(k for k in report["tables"] if k != "macro")]:
        lines += ["", f"## {label}"]
        table = report["tables"][label]
        header("Method", "Gen AUC", "Adjusted", "Pairs", "Loc AUC", "Adjusted", "Pairs")
        for name, r in report["auc"][label].items():
            line(name, *(x for v in r.values() for x in (fmt(v["raw"]), fmt(v["layer_adjusted"]), v["pairs"])))
        refs = [*BASELINES, DROL]
        header("Method", *METRICS, *["Δ " + k for k in refs], "Invalid", "Zero noise", "All zero", "S/M/L",
               "Eff=0 / Eff=1 Gen=0 / Loc<.5 / KR<.95")
        for name, row in table.items():
            values = [row[k] for k in METRICS] + [row["contrasts"][b]["delta_H"] for b in refs]
            line(name, *map(fmt, values), row["invalid_layers"], row["degenerate_zero_nuisance"],
                 row["all_zero_requests"], *["/".join(map(str, row[k].values())) for k in ("depth", "failures")])
        header("Method", "B_pi", "Population", "Matching", "Global p", "Within-Rel", "Within p",
               "Δ SF 95% CI", "Flip p", "Leave-3", "Leave-positive")
        for name, row in table.items():
            fixed, within = row["contrasts"][SF], row["within_relation"]
            line(name, *map(fmt, (row["B_pi"], row["population"], row["matching"],
                                  row["global_swap"]["p_permutation"], within["delta_H"], within["p_permutation"])),
                 ", ".join(map(fmt, fixed["ci95"])), fmt(fixed["p_sign_flip"]),
                 fmt(fixed["leave_top3_out"]), fmt(fixed["leave_top3_pos_out"]))
        header("Method", "Control", *cols)
        for name in (PRIMARY, FIRST):
            for k, r in table[name]["contrasts"].items():
                paired(name, k, r)
        lines += ["", "Winner counts by physical layer, starting at 0", ""]
        lines.extend(f"- {k} {v['winner_histogram']}" for k, v in table.items())
    return "\n".join(lines) + "\n"


def analyze_panel(panel, root):
    ids = PANELS[panel]
    picks, info = freeze(panel, root)
    failures = [dict(cell=c, case_id=i, variant=k) for c in picks for i in ids
                for k, layer in picks[c][i].items() if layer is None]
    report = dict(panel=panel, localization_failures=failures)
    if not failures:
        for c in picks:
            refs = baselines(c, ids)
            for i in ids:
                picks[c][i].update(refs[i])
        scans = data.load_scans(data.CELLS, ("empirical", "historical_holdout"))
        truth = {c: [[scans[c + (i, l)] for l in range(data.PHASE7_MODELS[c[0]].depth)]
                     for i in ids] for c in picks}
        report.update(analyze(ids, picks, truth, info, {i: FACTS[i].relation_id for i in ids}))
        report["diagnostics"] = diagnostics(ids, info)
        report["gates"] = gates(report)
    directory = root / panel
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "report_r5.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".md").write_text(markdown(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, default="pilot20")
    parser.add_argument("--out", type=Path, default=runner.OUT)
    args = parser.parse_args(argv)
    report = analyze_panel(args.panel, args.out)
    print(args.out / args.panel / "report_r5.md")
    if report["localization_failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
