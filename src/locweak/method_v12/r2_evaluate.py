"""Offline diagnostics. Complete all choices and deletion folds before joining endpoints."""
from collections import defaultdict
import json

import numpy as np

from ..method_v9 import data
from ..method_v11.panels import FACTS
from . import r2_probes as probes, r2_runner as runner, r2_scoring as scoring
from .evaluate import BASELINES, DRAWS, METRICS, SF, baselines, paired, swap
from .scoring import fit_tau

PRIMARY = ("CFFR-Full", "DBI-Full")
PREDICTORS = ("log_E_bg", "log_E_sub", "log_E_attr", "a_new_sub")


def audit_overlap():
    """Use evaluator text only here, after selection. Include reserve templates."""
    splits = data.load_splits()
    rows = splits["calibration"] + splits["dev100"]
    if len({r["subject"].casefold() for r in rows}) != 120:
        raise AssertionError("Incomplete overlap audit")

    def norm(q):
        return " ".join(q.casefold().split())

    evaluation = {norm(q) for r in rows for q in (
        *r["generalization_prompts"], *r.get("neighborhood_prompts", []),
        *(pair[0] for pair in r["locality"])) if norm(q)}
    all_text = evaluation | {norm(r["prompt"]) for r in rows} | {norm(r["subject"]) for r in rows}
    queries = defaultdict(list)
    for s, q in probes.BACKGROUND:
        queries["bg"].append(q)
        queries["bg_subject"].append(s)
    for r in rows:
        queries["attr"].extend(probes.attributes(r["subject"]))
        for name, q in probes.positives(r["prompt"]).items():
            if name != "bare":
                queries[name].append(q)
    result = {}
    for name, values in queries.items():
        reference = all_text if name.startswith("bg") else evaluation
        normalized = list(map(norm, values))
        exact = sum(q in reference for q in normalized)
        substring = sum(any(q in p or p in q for p in reference) for q in normalized)
        if exact or substring:
            raise AssertionError(f"Evaluation overlap for {name}")
        result[name] = dict(n=len(values), exact=exact, substring=substring)
    return result


def features(arrays, index):
    policy = scoring.Policy(arrays, index)
    tau = fit_tau(arrays["bare.m"], policy.a["bare"], policy.budget)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = [np.log(policy.energy[f]) for f in scoring.FAMILIES]
        return np.stack([*values, policy.a_new, policy.capacity, policy.gains["bare"],
                         tau * policy.norm], axis=1)


def partial_locality(rows, endpoints):
    """Residualize each predictor and Loc on identical controls within one cell."""
    x = np.stack([r["features"] for r in rows])
    loc = np.array([[item["loc"] for item in layers] for layers in endpoints], float)
    n, depth = loc.shape
    i, layer = np.indices(loc.shape)
    valid = np.isfinite(x).all(-1) & np.isfinite(loc)
    design = np.column_stack([np.eye(n)[i[valid]], np.eye(depth)[layer[valid]],
                              x[valid, len(PREDICTORS):]])
    values = np.column_stack([x[valid, :len(PREDICTORS)], loc[valid]])
    # Normalize columns so small native operator norms are not numerically discarded.
    design /= np.maximum(np.linalg.norm(design, axis=0), 1e-30)
    coef, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    residual = values - design @ coef
    norms = np.linalg.norm(residual, axis=0)
    defined = norms > 1e-10 * np.linalg.norm(values, axis=0)
    result = {}
    for j, name in enumerate(PREDICTORS):
        result[name] = (float(residual[:, j] @ residual[:, -1] / (norms[j] * norms[-1]))
                        if defined[j] and defined[-1] and len(values) > rank + 1 else None)
    return result


def freeze(panel, directory):
    picks = {c: {} for c in data.CELLS}
    info = {c: {} for c in data.CELLS}
    for tag, spec in data.PHASE7_MODELS.items():
        stamp = runner.stamp(tag, panel)
        for i in runner.PANELS[panel]:
            arrays, meta = runner.read(directory / tag / f"{i}.npz", stamp)
            stamp.update(identity=meta["identity"])
            target = arrays["bare.tokens"][0]
            if (len(arrays["bg.old_id"]) != 8 or len(arrays["attr.old_id"]) != 2
                    or not 1 <= len(arrays["sub.old_id"]) <= 4
                    or (arrays["sub.new_id"] != target).any()
                    or any((arrays[f + ".old_id"] == target).any() for f in ("sub", "attr"))):
                raise ValueError(f"Invalid probe bank {tag} {i}")
            for index, editor in enumerate(runner.EDITORS):
                c = (tag, editor)
                scores = scoring.score_all(arrays, editor, runner.EDITORS)
                if any(s.scores.shape != (spec.depth,) for s in scores.values()):
                    raise ValueError(f"Incomplete layer support {c} {i}")
                chosen = picks[c][i] = {k: v.layer for k, v in scores.items()}
                folds = {}
                for family in ("bg", "sub"):
                    count = len(arrays[family + ".energy"])
                    if count == 1:  # The only deletion would leave an undefined family mean.
                        continue
                    for j in range(count):
                        policy = scoring.Policy(arrays, index, (family, j))
                        folds[f"{family}{j+1}"] = dict(zip(PRIMARY, (
                            policy.cffr().layer == chosen["CFFR-Full"],
                            policy.dbi().layer == chosen["DBI-Full"]), strict=True))
                info[c][i] = dict(meta=meta, folds=folds, features=features(arrays, index),
                                  rejected={k: v.rejected for k, v in scores.items()},
                                  mass={f: arrays[f + ".top_p"].sum(-1).tolist()
                                        for f in scoring.FAMILIES})
    return picks, info


def mean(values):
    defined = [v for v in values if v is not None]
    return float(np.mean(defined)) if defined else None


def diagnostics(rows, partials):
    # Shared probe/timing records count once per model and request in the macro audit.
    unique = {(r["meta"]["model"], r["meta"]["case_id"]): r for r in rows}.values()
    metas = [r["meta"] for r in unique]
    quality = [m["quality"] for m in metas]
    stability = {}
    for name in PRIMARY:
        stats = {}
        for f, count in (("bg", 8), ("sub", 4)):
            for j in range(1, count + 1):
                key = f"{f}{j}"
                matches = [r["folds"][key][name] for r in rows if key in r["folds"]]
                stats[key] = dict(n=len(matches), matches=sum(matches),
                                  percent=100 * sum(matches) / len(matches) if matches else None)
            totals = [v for k, v in stats.items() if k.startswith(f)]
            n = sum(v["n"] for v in totals)
            stats[f] = 100 * sum(v["matches"] for v in totals) / n if n else None
        stability[name] = stats
    return dict(
        partial_locality={k: mean(d[k] for d in partials) for k in PREDICTORS},
        stability=stability, generated_count=sum(q["generated_count"] for q in quality),
        fallback_count=sum(q["fallback_count"] for q in quality),
        short_banks=sum(q["generated_count"] + q["fallback_count"] < 4 for q in quality),
        collisions={f: sum(q["collisions"][f] for q in quality) for f in ("sub", "attr")},
        confidence={f: mean(v["confidence"] for q in quality for k, v in q["probes"].items()
                            if k.startswith(f)) for f in scoring.FAMILIES},
        top_mass={f: mean(x for r in unique for x in r["mass"][f]) for f in scoring.FAMILIES},
        cold_seconds=mean(m["timing"]["total"] + sum(m["setup"].values()) for m in metas if m["cold"]),
        warm_seconds=mean(m["timing"]["total"] for m in metas if not m["cold"]))


def analyze(ids, picks, truth, info, relations, draws=DRAWS):
    """Use the same subject-level resampling, permutations and comparisons as Round 1."""
    cells = list(picks)
    labels = ["/".join(c) for c in cells] + ["macro"]
    n = len(ids)
    groups = defaultdict(list)
    for j, i in enumerate(ids):
        groups[relations[i]].append(j)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    signs = np.random.default_rng(43).choice([-1, 1], size=counts.shape)
    rows = [[info[c][i] for i in ids] for c in cells]
    partials = [partial_locality(group, truth[c]) for group, c in zip(rows, cells, strict=True)]
    diag = {label: diagnostics(rows[j], [partials[j]]) for j, label in enumerate(labels[:-1])}
    diag["macro"] = diagnostics(sum(rows, []), partials)
    tables = {label: {} for label in labels}
    endpoints = [np.array([[[r[k] for k in METRICS.values()] for r in layers]
                           for layers in truth[c]], float) for c in cells]
    outcomes, matrices, bins = {}, {}, {}
    for name in picks[cells[0]][ids[0]]:
        values, cross, depths = [], [], []
        for c, y in zip(cells, endpoints, strict=True):
            chosen = np.array([picks[c][i][name] for i in ids])
            if not np.isfinite(y).all() or (chosen < 0).any() or (chosen >= y.shape[1]).any():
                raise ValueError(f"Invalid endpoint or choice {c} {name}")
            values.append(y[np.arange(n), chosen])
            cross.append(y[:, chosen, -1])
            depths.append(3 * chosen // y.shape[1])
        outcomes[name], matrices[name], bins[name] = map(np.stack, (values, cross, depths))

    for name, values in outcomes.items():
        global_swap = swap(matrices[name], [list(range(n))], draws, 42)
        within = swap(matrices[name], groups.values(), draws, 43)
        for j, label in enumerate(labels):
            subset = slice(None) if label == "macro" else slice(j, j + 1)
            y = values[subset]
            metrics = dict(zip(METRICS, y.mean((0, 1)).tolist(), strict=True))
            contrasts = {b: paired(ids, (y - outcomes[b][subset]).mean(0)[:, -1], counts, signs)
                         for b in BASELINES}
            matrix = matrices[name][subset].mean(0)
            background = float((matrix.sum() - matrix.trace()) / (n * (n - 1)))
            population = background - float(outcomes[SF][subset, :, -1].mean())
            matching = metrics["H_emp"] - background
            if (abs(population + matching - contrasts[SF]["delta_H"]) > 1e-12 or
                    abs(matching - global_swap[j]["delta_H"]) > 1e-12):
                raise AssertionError("Inconsistent population/matching decomposition")
            eff, gen, loc, kr = y[..., :4].reshape(-1, 4).T
            failures = {"Eff=0": int((eff == 0).sum()), "Eff=1&Gen=0": int(((eff == 1) & (gen == 0)).sum()),
                        "Loc<0.5": int((loc < .5).sum()), "KR<0.95": int((kr < .95).sum())}
            depth = dict(zip(("shallow", "middle", "late"),
                             np.bincount(bins[name][subset].ravel(), minlength=3).tolist(), strict=True))
            tables[label][name] = dict(
                **metrics, contrasts=contrasts, B_pi=background, population=population, matching=matching,
                global_swap=global_swap[j], within_relation=within[j], depth=depth, failures=failures,
                rejected=sum(r["rejected"].get(name, 0) for group in rows[subset] for r in group))
    return dict(ids=list(ids), tables=tables, diagnostics=diag, draws=draws, seeds=[42, 43],
                picks={"/".join(c): picks[c] for c in cells})


def markdown(report):
    def fmt(x):
        return "—" if x is None else f"{x:.5f}"

    lines = [f"# Phase 12 · Round 2 · {report['panel']}", "",
             f"{len(report['ids'])} subjects, {report['draws']:,} draws, seeds 42 and 43. "
             "All background prompts and subjects, attribute templates and positive wrappers "
             "passed the 120-subject overlap audit.",
             "Paired bootstrap intervals and sign flips use whole subjects. Global and within-relation "
             "matching use leave-self-out means and one-sided ordinary permutations. Singletons "
             "are excluded within relations. Leave-three-out drops the largest absolute paired differences.",
             "Partial correlations with Loc remove request and layer effects, bare capacity, bare mean "
             "derivative and bare fitted τ times operator norm. Macro averages cells equally. "
             "Cold time includes loading and preparation. Warm time excludes the first request per run. "
             "Both methods and editors share timings. Probe counts include each model/request once.",
             "Deletion agreement is a percentage of unchanged winners. The target is 75%. "
             "See report_r2.json for fold denominators, all paired contrasts and physical picks."]
    for label in ["macro", *(k for k in report["tables"] if k != "macro")]:
        d = report["diagnostics"][label]
        lines += ["", f"## {label}", "",
                  f"Cold {fmt(d['cold_seconds'])} s, warm {fmt(d['warm_seconds'])} s. "
                  f"Sub generated {d['generated_count']}, fallback {d['fallback_count']}. "
                  f"Banks with fewer than four substitutions {d['short_banks']}. "
                  f"Target collisions Sub {d['collisions']['sub']}, Attr {d['collisions']['attr']}.",
                  "", "|Family|Base confidence|Top-4 mass|", "|---|---:|---:|"]
        for f in scoring.FAMILIES:
            lines.append(f"|{f}|{fmt(d['confidence'][f])}|{fmt(d['top_mass'][f])}|")
        lines += ["", "|Partial Loc|" + "|".join(PREDICTORS) + "|", "|---|" + "---:|" * 4,
                  "|r|" + "|".join(map(fmt, d["partial_locality"].values())) + "|", "",
                  "|Deletion agreement %|" + "|".join(d["stability"][PRIMARY[0]]) + "|",
                  "|---|" + "---:|" * 14]
        for name, folds in d["stability"].items():
            vals = [v["percent"] if isinstance(v, dict) else v for v in folds.values()]
            lines.append("|" + name + "|" + "|".join(map(fmt, vals)) + "|")
        lines += ["", "|Method|Eff|Gen|Loc|KR|H_emp|Δ SF|Δ ROS-Unit-AllL|Δ OpRank-AllL|Δ FiDAL|Rejected|",
                  "|---|" + "---:|" * 10]
        table = report["tables"][label]
        for name, row in table.items():
            values = [row[k] for k in METRICS] + [row["contrasts"][b]["delta_H"] for b in BASELINES]
            lines.append("|" + "|".join([name, *map(fmt, values), str(row["rejected"])]) + "|")
        lines += ["", "|Method|Bπ|Population|Matching|Global p|Within-Rel|Within p|Δ SF 95% CI|Flip p|"
                  "Leave 3 out|S/M/L|Eff=0 / Eff=1 Gen=0 / Loc<.5 / KR<.95|",
                  "|---|" + "---:|" * 11]
        for name, row in table.items():
            fixed = row["contrasts"][SF]
            vals = [row["B_pi"], row["population"], row["matching"], row["global_swap"]["p_permutation"],
                    row["within_relation"]["delta_H"], row["within_relation"]["p_permutation"]]
            parts = [name, *map(fmt, vals), ", ".join(map(fmt, fixed["ci95"])), fmt(fixed["p_sign_flip"]),
                     fmt(fixed["leave_top3_out"]), "/".join(map(str, row["depth"].values())),
                     "/".join(map(str, row["failures"].values()))]
            lines.append("|" + "|".join(parts) + "|")
    return "\n".join(lines) + "\n"


def analyze_panel(panel, directory):
    ids = runner.PANELS[panel]
    picks, info = freeze(panel, directory)
    overlap = audit_overlap()
    for c in picks:
        refs = baselines(c, ids)
        for i in ids:
            picks[c][i].update(refs[i])
    scans = data.load_scans(data.CELLS, ("empirical", "historical_holdout"))
    truth = {c: [[scans[c + (i, l)] for l in range(data.PHASE7_MODELS[c[0]].depth)] for i in ids]
             for c in picks}
    report = analyze(ids, picks, truth, info, {i: FACTS[i].relation_id for i in ids})
    report.update(panel=panel, overlap=overlap)
    path = directory / "report_r2.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".md").write_text(markdown(report))
    return report
