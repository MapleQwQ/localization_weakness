"""All-L offline endpoints. Freeze decisions, deletions and shuffles before the join."""
from collections import defaultdict
import json

import numpy as np

from ..method_v9 import data
from ..method_v11.panels import DEV_80_IDS, FACTS, REP_38_NON_DONOR_IDS
from . import r3_drol as drol, r3_runner as runner
from .adapters import swap_operator
from .evaluate import BASELINES, DRAWS, METRICS, SF, baselines, paired, swap
from .r3_bank import audit_univ20_overlap

SHUFFLED = "DROL-ShufAdj"
SWAPPED = "DROL-Swapped"


def freeze(panel, directory):
    picks = {c: {} for c in data.CELLS}
    info = {c: {} for c in data.CELLS}
    sources = ("fresh20", "rep60") if panel == "dev80" else (panel,)
    descent = None
    for tag, spec in data.PHASE7_MODELS.items():
        identity = None
        for source in sources:
            root = directory.parent / source / tag
            expected = runner.stamp(tag, source)
            expected.pop("with_descent")
            if identity is not None:
                expected["identity"] = identity
            for i in runner.PANELS[source]:
                if descent is not None:
                    expected["with_descent"] = descent
                arrays, meta = runner.read(root / f"{i}.npz", expected)
                descent, identity = meta["with_descent"], meta["identity"]
                expected.update(identity=identity)
                if arrays["phi_pos"].shape[1] != spec.depth:
                    raise ValueError(f"Incomplete All-L support for {tag} {i}")
                adapters = {e: drol.CachedAdapter(arrays, j) for j, e in enumerate(runner.EDITORS)}
                for editor, adapter in adapters.items():
                    cell = tag, editor
                    results = drol.score_all(adapter, adapters[swap_operator(editor)])
                    picks[cell][i] = {k: v.layer for k, v in results.items()}
                    info[cell][i] = dict(
                        meta=meta, folds=drol.deletion_winners(adapter),
                        fallback={k: v.degenerate_fallback for k, v in results.items()},
                        invalid={k: int((~v.valid).sum()) for k, v in results.items()})
    return picks, info


def diagnostics(rows, choices):
    # Both editors share the model, forwards and wall times.
    unique = {(r["meta"]["model"], r["meta"]["case_id"]): r["meta"] for r in rows}.values()
    times = {}
    for key in ("drol", "drol_descent", "forward"):
        values = [m for m in unique if key in m["timing"]]
        if not values:
            continue
        cold = [m["timing"][key] + sum(m["setup"].values()) for m in values if m["cold"]]
        warm = [m["timing"][key] for m in values if not m["cold"]]
        times[key] = dict(cold_seconds=float(np.mean(cold)) if cold else None,
                          warm_seconds=float(np.mean(warm)) if warm else None)
    stability = {}
    for name in ("DROL", "DROL-Bg8"):
        wins = np.asarray([p[name] for p in choices])
        matches = np.asarray([r["folds"][name] for r in rows]) == wins[:, None]
        stability[name] = dict(percent=float(100 * matches.mean()), n=int(matches.size),
                               matches=int(matches.sum()), per_fold_percent=(100 * matches.mean(0)).tolist())
    return dict(stability=stability, timing=times,
                collisions=sum(m["quality"]["collisions"] for m in unique),
                fallback_subs=sum(p["source"] == "fallback" for m in unique for p in m["quality"]["probes"]))


def contrast(ids, delta, counts, signs):
    result = paired(ids, delta, counts, signs)
    order = np.argsort(-delta, kind="stable")
    remove = order[delta[order] > 0][:3]
    kept = np.delete(delta, remove)
    result.update(top3_pos=[ids[j] for j in remove],
                  leave_top3_pos_out=float(kept.mean()) if kept.size else None)
    return result


def outcomes(y, chosen):
    """Average endpoints and event indicators over actual winners, never layer numbers."""
    n, depth, _ = y.shape
    layers = np.asarray(chosen).reshape(n, -1)
    if (layers < 0).any() or (layers >= depth).any():
        raise ValueError("Choice outside physical layer support")
    selected = y[np.arange(n)[:, None], layers]
    eff, gen, loc, kr = selected[..., :4].transpose(2, 0, 1)
    failures = np.stack([eff == 0, (eff == 1) & (gen == 0), loc < .5, kr < .95])
    bins = np.bincount((3 * layers // depth).ravel(), minlength=3) / layers.shape[1]
    weights = np.stack([np.bincount(row, minlength=depth) for row in layers]) / layers.shape[1]
    return (selected.mean(1), y[..., -1] @ weights.T, failures.mean(-1).sum(-1),
            bins, selected[..., -1].mean(0))


def analyze(ids, picks, truth, info, relations, draws=DRAWS):
    cells, n = list(picks), len(ids)
    labels = ["/".join(c) for c in cells] + ["macro"]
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
    rows = [[info[c][i] for i in ids] for c in cells]
    choices = [[picks[c][i] for i in ids] for c in cells]
    diag = {label: diagnostics(group, group_picks) for label, group, group_picks in
            zip(labels, [*rows, sum(rows, [])], [*choices, sum(choices, [])], strict=True)}
    results = {}
    for name in choices[0][0]:
        groups_by_cell = [outcomes(endpoints[c], [p[name] for p in group])
                          for c, group in zip(cells, choices, strict=True)]
        results[name] = tuple(map(np.stack, zip(*groups_by_cell, strict=True)))

    def tally(names, values, expected):
        return dict(zip(names, (float(v) if expected else int(v) for v in values), strict=True))

    for name, (values, cross, failures, bins, draw_means) in results.items():
        global_swap = swap(cross, [list(range(n))], draws, 42)
        within = swap(cross, groups.values(), draws, 43)
        for j, label in enumerate(labels):
            subset = slice(None) if label == "macro" else slice(j, j + 1)
            y = values[subset]
            metrics = dict(zip(METRICS, y.mean((0, 1)).tolist(), strict=True))
            refs = (*BASELINES, SWAPPED, SHUFFLED) if name == "DROL" else BASELINES
            contrasts = {b: contrast(ids, (y - results[b][0][subset]).mean(0)[:, -1], counts, signs)
                         for b in refs}
            matrix = cross[subset].mean(0)
            background = float((matrix.sum() - matrix.trace()) / (n * (n - 1)))
            population = background - float(results[SF][0][subset, :, -1].mean())
            matching = metrics["H_emp"] - background
            if (abs(population + matching - contrasts[SF]["delta_H"]) > 1e-12 or
                    abs(matching - global_swap[j]["delta_H"]) > 1e-12):
                raise AssertionError("Inconsistent population/matching decomposition")
            selected = sum(rows[subset], [])
            tables[label][name] = dict(
                **metrics, contrasts=contrasts, B_pi=background, population=population, matching=matching,
                global_swap=global_swap[j], within_relation=within[j],
                depth=tally(("shallow", "middle", "late"), bins[subset].sum(0), name == SHUFFLED),
                failures=tally(("Eff=0", "Eff=1&Gen=0", "Loc<0.5", "KR<0.95"),
                               failures[subset].sum(0), name == SHUFFLED),
                invalid_layers=sum(r["invalid"].get(name, 0) for r in selected),
                degenerate_fallback=sum(r["fallback"].get(name, 0) for r in selected))
            if name == SHUFFLED:
                null = draw_means[subset].mean(0)
                observed = results["DROL"][0][subset, :, -1].mean()
                diag[label]["shuffled_adjacency"] = dict(
                    mean=float(null.mean()), delta_H=float(observed - null.mean()),
                    p_permutation=(1 + int((null >= observed - 1e-12).sum())) / (1 + len(null)))
    # Store exact winner histograms for the stochastic policy.
    frozen = {"/".join(c): {i: {**picks[c][i], SHUFFLED: np.bincount(
        picks[c][i][SHUFFLED], minlength=endpoints[c].shape[1]).tolist()} for i in ids} for c in cells}
    return dict(ids=list(ids), tables=tables, diagnostics=diag, draws=draws, seeds=[42, 43],
                shuffles=drol.SHUFFLES, shuffle_seed=drol.SHUFFLE_SEED, picks=frozen)


def markdown(report):
    def fmt(x):
        return "—" if x is None else f"{x:.5f}"

    def joined(values):
        return "/".join(f"{v:g}" for v in values)

    lines = [f"# Phase 12 · Round 3 · {report['panel']} · All-L", "",
             f"{len(report['ids'])} subjects. UNIV20 passed the 120-subject overlap audit. "
             f"Paired subject bootstrap and two-sided sign flips use {report['draws']:,} draws "
             "with seeds 42 and 43. Macro weights cells equally. Global and within-relation matching "
             "compare to leave-self-out means with one-sided permutations. Within-relation excludes singletons.",
             "Leave-3-out removes the largest absolute subject differences. Leave-top3-pos-out "
             "removes up to three largest positive differences. Depth bins are thirds of layer / L. "
             "Failure counts may overlap.",
             "SelfCtx uses the same 90/10 shrinkage on the three request contexts. "
             "An isolated valid layer has zero robust radius and remains eligible for signed fallback.",
             f"Shuffled adjacency averages outcomes over {report['shuffles']:,} orders "
             f"(seed {report['shuffle_seed']}) shared across requests and editors at each depth. "
             "Its p-value counts orders matching or beating DROL with a plus-one correction. "
             "The JSON records winner histograms, per-fold stability and all paired contrasts.",
             "Times are seconds for both editors. Cold includes model load, bank and panel dual preparation. "
             "Warm excludes setup and first requests. Forward includes substitution generation. "
             "DROL and DROL+Descent exclude substitutions."]
    for label in ["macro", *(k for k in report["tables"] if k != "macro")]:
        table, diag = report["tables"][label], report["diagnostics"][label]
        lines += ["", f"## {label}", ""]
        for key, title in (("drol", "DROL"), ("drol_descent", "DROL+Descent"), ("forward", "Forward")):
            if key in diag["timing"]:
                times = diag["timing"][key]
                lines.append(f"{title} cold {fmt(times['cold_seconds'])}, warm {fmt(times['warm_seconds'])}.")
        lines += [f"Fam-Sub fallback texts {diag['fallback_subs']}, target collisions {diag['collisions']}.",
                  "", "DROL-LOO-Bank stability (target ≥75%)"]
        for name, stat in diag["stability"].items():
            lines.append(f"- {name} {stat['percent']:.3f}% ({stat['matches']}/{stat['n']})")
        shuf = diag["shuffled_adjacency"]
        swapped = table["DROL"]["contrasts"][SWAPPED]
        lines += ["", f"Shuffled-Adjacency mean H {fmt(shuf['mean'])}, DROL Δ {fmt(shuf['delta_H'])}, "
                  f"p {fmt(shuf['p_permutation'])}. DROL vs DROL-Swapped Δ {fmt(swapped['delta_H'])}, "
                  f"95% CI [{', '.join(map(fmt, swapped['ci95']))}], flip p {fmt(swapped['p_sign_flip'])}.",
                  "", "|Method|Eff|Gen|Loc|KR|H_emp|Δ SF|Δ ROS-Unit-AllL|Δ OpRank-AllL|Δ FiDAL|"
                  "Invalid layers|DegenerateFallback|", "|---|" + "---:|" * 11]
        for name, row in table.items():
            metrics = [row[k] for k in METRICS] + [row["contrasts"][b]["delta_H"] for b in BASELINES]
            lines.append("|" + "|".join([name, *map(fmt, metrics), str(row["invalid_layers"]),
                                         str(row["degenerate_fallback"])]) + "|")
        lines += ["", "|Method|B_pi|Population|Matching|Global p|Within-Rel|Within p|Δ SF 95% CI|Flip p|"
                  "Leave-3-out|Leave-top3-pos-out|S/M/L|Eff=0 / Eff=1 Gen=0 / Loc<.5 / KR<.95|",
                  "|---|" + "---:|" * 12]
        for name, row in table.items():
            fixed, within = row["contrasts"][SF], row["within_relation"]
            vals = [row["B_pi"], row["population"], row["matching"], row["global_swap"]["p_permutation"],
                    within["delta_H"], within["p_permutation"]]
            parts = [name, *map(fmt, vals), ", ".join(map(fmt, fixed["ci95"])), fmt(fixed["p_sign_flip"]),
                     fmt(fixed["leave_top3_out"]), fmt(fixed["leave_top3_pos_out"]),
                     joined(row["depth"].values()), joined(row["failures"].values())]
            lines.append("|" + "|".join(parts) + "|")
    if "rep38" in report:
        lines += ["", markdown(report["rep38"])]
    return "\n".join(lines) + "\n"


def analyze_panel(panel, directory):
    ids = DEV_80_IDS if panel == "dev80" else runner.PANELS[panel]
    picks, info = freeze(panel, directory)
    overlap = audit_univ20_overlap()
    for cell in picks:
        refs = baselines(cell, ids)
        for i in ids:
            picks[cell][i].update(refs[i])
    scans = data.load_scans(data.CELLS, ("empirical", "historical_holdout"))

    def summarize(name, subset):
        truth = {c: [[scans[c + (i, l)] for l in range(data.PHASE7_MODELS[c[0]].depth)] for i in subset]
                 for c in picks}
        result = analyze(subset, picks, truth, info, {i: FACTS[i].relation_id for i in subset})
        return dict(result, panel=name, overlap=overlap)

    report = summarize(panel, ids)
    if panel == "rep60":
        report["rep38"] = summarize("rep38", REP_38_NON_DONOR_IDS)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "report_r3.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".md").write_text(markdown(report))
    return report
