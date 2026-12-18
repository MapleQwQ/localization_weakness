"""Offline All-L evaluation of first-step PREFIX policies on five development panels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ..method_v9 import data
from ..method_v11.panels import DEV_80_IDS, FACTS
from . import evaluate, r5_k1_runner as runner, r5_rtep as rt
from .adapters import swap_operator
from .evaluate import DRAWS, METRICS, SF, swap
from .r3_drol import drol_score
from .r3_evaluate import contrast, outcomes
from .r4_evaluate import JR, LA, QR
from .r5_evaluate import mean, pair_auc

PANELS = {**runner.PANELS, "dev80": tuple(DEV_80_IDS),
          "dev100": runner.PANELS["pilot20"] + tuple(DEV_80_IDS)}
SOURCES = {i: panel for panel, ids in runner.PANELS.items() for i in ids}
W, WSUB, TOT, DROL, PROGRESS = AUC_METHODS = (
    "Arb-W-k1", "Arb-WSub-k1", "Arb-Tot-k1", "DROL-Bg8", "ProgressOnly-k1")
SWAPPED = {name: name.replace("-k1", "-Swapped-k1") for name in (W, TOT, WSUB)}
BASELINES = (*evaluate.BASELINES, "Random", "CT", "WilKE", "LGA")


def progress_only(b):
    b = np.asarray(b, float)
    r = np.where(np.isfinite(b).all(-1), np.maximum(0., b.min(-1)), np.nan)
    scores = rt.adjacency(r)
    winner = int(np.nanargmax(scores)) if np.isfinite(scores).any() else None
    return rt.Result(scores, r, np.zeros_like(r, bool), winner)


def native_scores(a, e):
    phi, b, subj = (np.asarray(a[k][e], float) for k in runner.POSITIVES)
    w, bg, sub = rt.moments(a["psi_bg"][e], a["psi_sub"][e])
    # The historical W policy uses the exact R3 shrunk variance. Sums use
    # raw signed moments, keeping WSub and WBbg nested within Tot.
    sigma = a["sigma_bg8"][e]

    def arb(scale, nominal=False):
        return rt.score(phi, b, subj, scale, (0, 1, 2), erosion=False, nominal=nominal)

    d = drol_score(phi, sigma)
    return {W: arb(sigma), "Arb-W-Nom-k1": arb(sigma, True),
            "Arb-WBbg-k1": arb(np.sqrt(w + bg)), TOT: arb(np.sqrt(w + bg + sub)),
            "Arb-Sub-k1": arb(np.sqrt(sub)), WSUB: arb(np.sqrt(w + sub)),
            DROL: rt.Result(d.scores, d.r, sigma == 0, d.layer if d.valid.any() else None),
            PROGRESS: progress_only(b)}


def score_all(a):
    results = {editor: native_scores(a, j) for j, editor in enumerate(runner.EDITORS)}
    for editor, row in results.items():
        other = results[swap_operator(editor)]
        row.update({control: other[name] for name, control in SWAPPED.items()})
    return results


def freeze(panel, root, legacy_root):
    """All localizations precede the baseline and outcome joins."""
    picks, info = ({c: {} for c in data.CELLS} for _ in range(2))
    ids = PANELS[panel]
    for tag in data.PHASE7_MODELS:
        identity = data.identity(tag, "rome")["model"]
        if identity != data.identity(tag, "alphaedit")["model"]:
            raise ValueError(f"Conflicting endpoint model identities for {tag}")
        stamps = {}
        for i in ids:
            source = SOURCES[i]
            fast = source == "rep60"
            path = (root if fast else legacy_root) / source / tag / f"{i}.npz"
            if source not in stamps:
                stamp = runner.stamp if fast else runner.legacy.stamp
                stamps[source] = dict(stamp(tag, source), identity=identity)
            read = runner.read if fast else runner.read_legacy
            a, _ = read(path, stamps[source])
            for editor, results in score_all(a).items():
                c = tag, editor
                picks[c][i] = {k: v.layer for k, v in results.items()}
                info[c][i] = results
    return picks, info


def baselines(cell, ids):
    refs = evaluate.baselines(cell, ids)
    tag = cell[0]
    depth = data.PHASE7_MODELS[tag].depth
    lga = json.loads((data.P8 / "protocol_lock.json").read_text())["lga"][tag]
    historical = {row["id"] for row in data.load_splits()["historical_holdout"]}
    for name in ("CT", "WilKE", "LGA"):
        paths = list((data.P7 / "locators").glob(f"{tag}_empirical_{name.lower()}*.jsonl"))
        if name != "LGA":
            paths.append(data.P8 / f"localizers/{tag}_{name.lower()}.jsonl")
        for row in data.jsonl(paths):
            i = row["case_id"]
            if i in refs:
                if name in refs[i]:
                    raise ValueError(f"Duplicate {name} {tag} {i}")
                refs[i][name] = row["layer"]
    for i, row in refs.items():
        if i in historical:
            row["LGA"] = lga
        if set(row) != set(BASELINES) - {"Random"} or any(
                type(l) is not int or not 0 <= l < depth for l in row.values()):
            raise ValueError(f"Invalid baseline {cell} {i}")
        row["Random"] = list(range(depth))  # exact expectation, including event counts
    return refs


def discrimination(endpoints, scores):
    tables = {}
    for c, y in endpoints.items():
        table = tables["/".join(c)] = {}
        common = np.logical_and.reduce([np.isfinite(x) for x in scores[c].values()])
        eff = (y[..., 0] == 1) & common
        for name, x in scores[c].items():
            table[name] = dict(Gen=pair_auc(x, y[..., 1], eff & (y[..., 2] >= .5)),
                               Loc=pair_auc(x, y[..., 2], eff))
    macro = {}
    for name in AUC_METHODS:
        macro[name] = {}
        for metric in ("Gen", "Loc"):
            rows = [table[name][metric] for table in tables.values()]
            macro[name][metric] = {k: mean(r[k] for r in rows) for k in ("raw", "layer_adjusted")}
            macro[name][metric].update({k: sum(r[k] for r in rows) for k in ("pairs", "subjects")})
    return {**tables, "macro": macro}


def analyze(ids, picks, info, endpoints, draws=DRAWS):
    cells, n = list(picks), len(ids)
    labels = ["/".join(c) for c in cells] + ["macro"]
    names = list(picks[cells[0]][ids[0]])
    tables = {k: {} for k in labels}
    groups = defaultdict(list)
    for j, i in enumerate(ids):
        groups[FACTS[i].relation_id].append(j)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    signs = np.random.default_rng(43).choice([-1, 1], size=counts.shape)
    scores = {c: {k: np.stack([info[c][i][k].scores for i in ids]) for k in AUC_METHODS} for c in cells}
    auc = discrimination(endpoints, scores)
    results = {}
    for name in names:
        measured = [outcomes(endpoints[c], [picks[c][i][name] for i in ids]) for c in cells]
        # Random has a different number of actions per model. Its last
        # (per-action) statistic is unused and cannot be stacked.
        results[name] = tuple(map(np.stack, zip(*(row[:4] for row in measured), strict=True)))

    def paired(name, ref, subset):
        delta = (results[name][0][subset, :, -1] - results[ref][0][subset, :, -1]).mean(0)
        return contrast(ids, delta, counts, signs)

    subsets = {"all-6": slice(None), "non-LA": [j for j, c in enumerate(cells) if c != LA],
               "JR": [cells.index(JR)], "QR": [cells.index(QR)]}
    swaps = {name: {k: paired(name, ref, v) for k, v in subsets.items()} for name, ref in SWAPPED.items()}
    for name, (values, cross, failures, bins) in results.items():
        global_swap = swap(cross, [list(range(n))], draws, 42)
        within = swap(cross, groups.values(), draws, 43)
        for j, label in enumerate(labels):
            subset = slice(None) if label == "macro" else slice(j, j+1)
            metrics = dict(zip(METRICS, values[subset].mean((0, 1)).tolist(), strict=True))
            contrasts = {SF: paired(name, SF, subset)}
            if name in SWAPPED:
                ref = SWAPPED[name]
                contrasts[ref] = paired(name, ref, subset)
            matrix = cross[subset].mean(0)
            background = float((matrix.sum() - matrix.trace()) / (n * (n-1)))
            population = background - float(results[SF][0][subset, :, -1].mean())
            matching = metrics["H_emp"] - background
            if (abs(population + matching - contrasts[SF]["delta_H"]) > 1e-12 or
                    abs(matching - global_swap[j]["delta_H"]) > 1e-12):
                raise AssertionError("Inconsistent population/matching decomposition")
            rows = [info[c][i][name] for c in cells[subset] for i in ids if name in info[c][i]]
            depth = max(endpoints[c].shape[1] for c in cells[subset])
            hist = np.zeros(depth)
            for c in cells[subset]:
                winners = np.array([picks[c][i][name] for i in ids]).reshape(n, -1)
                hist += np.bincount(winners.ravel(), minlength=depth) / winners.shape[1]
            dtype = float if name == "Random" else int
            tables[label][name] = dict(
                **metrics, contrasts=contrasts, B_pi=background, population=population, matching=matching,
                global_swap=global_swap[j], within_relation=within[j],
                depth=dict(zip(("shallow", "middle", "late"), bins[subset].sum(0).astype(dtype).tolist())),
                failures=dict(zip(("Eff=0", "Eff=1&Gen=0", "Loc<0.5", "KR<0.95"),
                                  failures[subset].sum(0).astype(dtype).tolist())),
                winner_histogram=hist.astype(dtype).tolist(),
                invalid_layers=sum(int((~r.valid).sum()) for r in rows),
                degenerate_zero_nuisance=sum(int(r.degenerate_zero_nuisance.sum()) for r in rows),
                all_zero_requests=sum(int(np.all(r.scores[r.valid] == 0)) for r in rows))
    return dict(ids=list(ids), tables=tables, auc=auc, draws=draws, seeds=[42, 43],
                swapped=swaps, picks={"/".join(c): picks[c] for c in cells})


def markdown(report):
    lines = [f"# First-step PREFIX · {report['panel']} · All-L", ""]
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

    def paired(r):
        return (fmt(r["delta_H"]), ", ".join(map(fmt, r["ci95"])), fmt(r["p_sign_flip"]),
                fmt(r["leave_top3_out"]), fmt(r["leave_top3_pos_out"]))

    lines += [f"{len(report['ids'])} subjects. Macro weights cells equally. "
              "W uses archived Bg8 shrinkage. WBbg, WSub and Tot use raw moments. "
              "Random averages all physical layers, with fractional expected counts. "
              "Zero ties use the first valid physical layer except for DROL's signed fallback.",
              "", f"Subject bootstrap, two-sided sign flips and one-sided permutations use {report['draws']} "
              "draws with seeds 42 and 43. Within-relation excludes singletons. Leave-3 removes the three "
              "largest absolute differences. Leave-positive removes up to three largest positive differences.",
              "", "AUC pools unequal within-request pairs on common finite support. Ties count half. "
              "Adjustment subtracts the cell mean at each layer. Loc requires Eff=1. "
              "Gen also requires Loc≥0.5. Failure counts can overlap.", "", "## Operator contrasts"]
    cols = ["95% CI", "Flip p", "Leave-3", "Leave-positive"]
    header("Method", "Cells", "Δ vs swapped", *cols)
    for name, groups in report["swapped"].items():
        for label, r in groups.items():
            line(name, label, *paired(r))
    for label in ["macro", *(k for k in report["tables"] if k != "macro")]:
        lines += ["", f"## {label}"]
        table = report["tables"][label]
        header("Method", *METRICS, "Δ vs SF", *cols)
        for name, row in table.items():
            line(name, *(fmt(row[k]) for k in METRICS), *paired(row["contrasts"][SF]))
        header("Method", "B_pi", "Population", "Matching", "Global p", "Within-Rel", "Within p")
        for name, row in table.items():
            within = row["within_relation"]
            line(name, *map(fmt, (row["B_pi"], row["population"], row["matching"],
                                  row["global_swap"]["p_permutation"], within["delta_H"], within["p_permutation"])))
        header("Method", "Gen AUC", "Adjusted", "Pairs", "Loc AUC", "Adjusted", "Pairs")
        for name, r in report["auc"][label].items():
            line(name, *(x for v in r.values() for x in (fmt(v["raw"]), fmt(v["layer_adjusted"]), v["pairs"])))
        header("Method", "Invalid", "Zero noise", "All zero", "S/M/L", "Eff=0 / Eff=1 Gen=0 / Loc<.5 / KR<.95")
        for name, row in table.items():
            line(name, row["invalid_layers"], row["degenerate_zero_nuisance"], row["all_zero_requests"],
                 *("/".join(f"{x:.5g}" for x in row[k].values()) for k in ("depth", "failures")))
        lines += ["", "Winner counts by physical layer, starting at 0", ""]
        lines.extend(f"- {k} " + ", ".join(f"{x:.5g}" for x in v["winner_histogram"]) for k, v in table.items())
    return "\n".join(lines) + "\n"


def analyze_panel(panel, root=runner.OUT, legacy_root=runner.legacy.OUT):
    ids = PANELS[panel]
    picks, info = freeze(panel, root, legacy_root)
    failures = [dict(cell=c, case_id=i, variant=k) for c in picks for i in ids
                for k, layer in picks[c][i].items() if layer is None]
    report = dict(panel=panel, localization_failures=failures)
    if not failures:
        for c in picks:
            refs = baselines(c, ids)
            for i in ids:
                picks[c][i].update(refs[i])
        scans = data.load_scans(data.CELLS, ("empirical", "historical_holdout"))
        endpoints = {c: np.array([[[scans[c + (i, l)][k] for k in METRICS.values()]
                                   for l in range(data.PHASE7_MODELS[c[0]].depth)] for i in ids], float)
                     for c in picks}
        if any(not np.isfinite(y).all() for y in endpoints.values()):
            raise ValueError("Invalid endpoints")
        report.update(analyze(ids, picks, info, endpoints))
    directory = root / panel
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "report_r5_k1.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".md").write_text(markdown(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--out", type=Path, default=runner.OUT)
    parser.add_argument("--legacy-root", type=Path, default=runner.legacy.OUT)
    args = parser.parse_args(argv)
    report = analyze_panel(args.panel, args.out, args.legacy_root)
    print(args.out / args.panel / "report_r5_k1.md")
    if report["localization_failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
