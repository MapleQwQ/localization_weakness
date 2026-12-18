"""Offline only. Freeze every decision before loading development endpoints."""
from collections import defaultdict
import json

import numpy as np
from scipy.stats import rankdata

from ..method_v9 import data
from ..method_v11.panels import FACTS
from . import probes, runner, scoring

METRICS = dict(Eff="eff", Gen="gen", Loc="loc", KR="kr", H_emp="h_score")
SF = "Strong-Fixed"
BASELINES = (SF, "ROS-Unit-AllL", "OpRank-AllL", "FiDAL")
DRAWS = 10_000
TIMED = ("ECPT", "CRT-R4", "CRT-R8")


def baselines(cell, ids):
    """Frozen Phase 8 decisions and Phase 11 ROS-Unit evaluated on physical All-L."""
    from ..method_v11.ros_verify import original, radius

    tag, editor = cell
    stem = "_".join(cell)
    fixed = json.loads((data.P8 / "protocol_lock.json").read_text())["top_mean_2"][tag][editor][0]
    picks = {i: {SF: fixed} for i in ids}
    sources = (
        ("OpRank-AllL", [data.ROOT / f"results/phase8_method/iter3/oprank_{stem}_empirical.jsonl"],
         lambda row: row["warm_picks"][0]),
        ("OpRank-AllL", [data.P8 / f"oprank/{stem}.jsonl"], lambda row: row["picks"]["OpRank-AllL"]),
        ("FiDAL", (data.P7 / "locators").glob(f"{tag}_empirical_fidal*.jsonl"), lambda row: row["layer"]),
        ("FiDAL", [data.P8 / f"localizers/{tag}_fidal.jsonl"], lambda row: row["out@1"]["layer"]),
    )
    for name, paths, pick in sources:
        for row in data.jsonl(paths):
            i = row["case_id"]
            if i in picks:
                if name in picks[i]:
                    raise ValueError(f"Duplicate {name} {cell} {i}")
                picks[i][name] = pick(row)
    path = data.ROOT / f"results/phase11_method_v3/ros_verify/{stem}.jsonl"
    depth = data.PHASE7_MODELS[tag].depth
    for row in data.jsonl([path]):
        i = row["case_id"]
        if i not in picks:
            continue
        values = []
        for layer in range(depth):
            x = row["layers"][str(layer)]
            values.append(radius(original(x["pos"]), x["sigma_ctx"], x["neg_orig2_max"], unit=True))
        picks[i]["ROS-Unit-AllL"] = scoring.Result(np.asarray(values, float), np.ones(depth)).layer
    for i, row in picks.items():
        if set(row) != set(BASELINES) or any(type(l) is not int or not 0 <= l < depth for l in row.values()):
            raise ValueError(f"Invalid comparator {cell} {i}")
    return picks


def correlation(x, y, *, ranks=False):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[valid], np.asarray(y)[valid]
    if len(x) < 2 or not np.ptp(x) or not np.ptp(y):
        return None
    if ranks:
        x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def freeze(panel, directory):
    ids = probes.PANELS[panel]
    picks, diagnostics = {c: {} for c in data.CELLS}, {c: {} for c in data.CELLS}
    sig = runner.signature()
    relpara = None
    for tag, spec in data.PHASE7_MODELS.items():
        stamp = dict(signature=sig, panel=panel, model=tag, editors=list(runner.EDITORS))
        for i in ids:
            arrays, meta = runner.read(directory / tag / f"{i}.npz", stamp)
            if relpara is None:
                relpara = meta["relpara"]
            if meta["relpara"] != relpara or ("para.m" in arrays) != relpara:
                raise ValueError("Inconsistent relation ablation")
            stamp.update(identity=meta["identity"], correct=meta["correct"])
            for index, editor in enumerate(runner.EDITORS):
                c = tag, editor
                scores = scoring.score_all(arrays, editor, runner.EDITORS)
                if any(s.scores.shape != (spec.depth,) for s in scores.values()):
                    raise ValueError(f"Incomplete All-L support {c} {i}")
                picks[c][i] = {k: s.layer for k, s in scores.items()}
                gain = scores["ECPT"].scale * arrays["bare.a"][index].mean(-1)
                diagnostics[c][i] = dict(
                    gain=gain, rejected={k: s.rejected for k, s in scores.items()},
                    rank=correlation(scores["CRT-R4"].scores, scores["CRT-R8"].scores, ranks=True),
                    agreement=picks[c][i]["CRT-R4"] == picks[c][i]["CRT-R8"],
                    teacher=meta["teacher"]["bare"]["informative"],
                    aligned=all(t["aligned"] for t in meta["teacher"].values()),
                    timing=meta["timing"], cold=meta["cold"], setup=meta["setup"])
    return picks, diagnostics


def paired(ids, delta, counts, signs):
    """Delta is one paired H contrast per subject, averaged across included cells."""
    observed = float(delta.mean())
    boot = np.einsum("bn,n->b", counts, delta) / len(ids)
    null = np.einsum("bn,n->b", signs, delta) / len(ids)
    order = np.argsort(-np.abs(delta), kind="stable")
    return dict(delta_H=observed, ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                p_sign_flip=(1 + int((np.abs(null) >= abs(observed) - 1e-12).sum())) / (len(null) + 1),
                top3=[ids[j] for j in order[:3]],
                leave_top3_out=float(delta[order[3:]].mean()) if len(ids) > 3 else None)


def swap(matrix, groups, draws, seed):
    """matrix[cell, i, j] = H_i(pi_j). Permute subjects jointly across cells.

    Compute leave-self-out effects exactly. Ordinary random permutations include
    fixed points. The one-sided test counts assignments at least as good as pi.
    """
    null = np.zeros((matrix.shape[0], draws))
    effects = []
    rng = np.random.default_rng(seed)
    for group in groups:
        n = len(group)
        if n < 2:
            continue
        block = matrix[:, group][:, :, group]
        gap = np.diagonal(block, axis1=1, axis2=2)[:, :, None] - block
        effects.append(gap.sum(-1) / (n - 1))
        # Share assignments across cells without materializing draws x cells x n.
        permutations = rng.permuted(np.broadcast_to(np.arange(n), (draws, n)), axis=1)
        for j, g in enumerate(gap):
            null[j] += g[np.arange(n), permutations].sum(1)
    if not effects:
        return [dict(n=0, delta_H=None, p_permutation=None, ci95=None) for _ in range(len(matrix) + 1)]
    effects = np.concatenate(effects, axis=1)
    n = effects.shape[1]
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    result = []
    for x, d in zip([*effects, effects.mean(0)], [*null, null.mean(0)], strict=True):
        boot = np.einsum("bn,n->b", counts, x) / n
        result.append(dict(n=n, delta_H=float(x.mean()), ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                           p_permutation=(1 + int((d <= 1e-12).sum())) / (1 + draws)))
    return result


def _mean(values):
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def summarize(rows):
    def timings(cold):
        subset = [r for r in rows if r["cold"] == cold]
        return {method: _mean(r["timing"][method] + (sum(r["setup"].values()) if cold else 0)
                              for r in subset) for method in TIMED}

    return dict(teacher_informative=_mean(r["teacher"] for r in rows),
                teacher_aligned=_mean(r["aligned"] for r in rows),
                r4_r8_spearman=_mean(r["rank"] for r in rows),
                r4_r8_same_layer=_mean(r["agreement"] for r in rows),
                gain_pearson=_mean(r["pearson"] for r in rows),
                gain_spearman=_mean(r["spearman"] for r in rows),
                gain_defined=sum(r["pearson"] is not None for r in rows),
                cold_seconds=timings(True), warm_seconds=timings(False),
                mean_seconds={k: _mean(r["timing"][k] for r in rows) for k in rows[0]["timing"]},
                setup_seconds={k: _mean(r["setup"][k] for r in rows) for k in rows[0]["setup"]})


def analyze(ids, picks, truth, diagnostics, relations, draws=DRAWS):
    """Evaluate frozen picks. truth[cell] is a list of subject x physical layer rows."""
    cells, n = list(picks), len(ids)
    labels = ["/".join(c) for c in cells] + ["macro"]
    names = list(picks[cells[0]][ids[0]])
    groups = defaultdict(list)
    for j, i in enumerate(ids):
        groups[relations[i]].append(j)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    signs = np.random.default_rng(43).choice([-1, 1], size=counts.shape)
    tables = {k: {} for k in labels}
    rows, outcomes, matrices, bins = [], {}, {}, {}
    for c in cells:
        info = []
        for i, endpoints in zip(ids, truth[c], strict=True):
            d = diagnostics[c][i]
            actual = np.array([r["nll_gain"] for r in endpoints])
            info.append(dict(d, pearson=correlation(d["gain"], actual),
                             spearman=correlation(d["gain"], actual, ranks=True)))
        rows.append(info)
    summary = {k: summarize(group) for k, group in zip(labels, [*rows, sum(rows, [])], strict=True)}
    for name in names:
        values, h, depths = [], [], []
        for c in cells:
            y = np.array([[[row[k] for k in METRICS.values()] for row in layers]
                          for layers in truth[c]], float)
            chosen = np.array([picks[c][i][name] for i in ids])
            if not np.isfinite(y).all() or (chosen < 0).any() or (chosen >= y.shape[1]).any():
                raise ValueError(f"Invalid endpoint or choice {c} {name}")
            values.append(y[np.arange(n), chosen])
            h.append(y[:, chosen, -1])
            depths.append(3 * chosen // y.shape[1])
        outcomes[name], matrices[name], bins[name] = map(np.stack, (values, h, depths))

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
            fixed = float(outcomes[SF][subset, :, -1].mean())
            population = background - fixed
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
    return dict(ids=list(ids), tables=tables, diagnostics=summary, draws=draws, seeds=[42, 43],
                picks={"/".join(c): picks[c] for c in cells})


def markdown(report):
    lines = [f"# Phase 12 · {report['panel']}", "",
             f"{len(report['ids'])} subjects, {report['draws']:,} draws, seeds 42 and 43. "
             "Macro averages weight cells equally. Both prefixes passed the 120-subject overlap audit.",
             "Paired bootstrap intervals and two-sided sign flips use whole subjects. "
             "Swaps use exact off-diagonal means and one-sided ordinary permutations. "
             "Within-relation tests exclude singletons. Leave-three-out drops the largest absolute paired differences.",
             "Depth bins use thirds of layer / L. Failure counts may overlap. "
             "Gain correlations average within-request correlations of bare mean τa with nll_gain.",
             "Times in seconds cover both editors. ECPT and CRT share native steps and forwards. "
             "Cold includes model and panel setup, warm excludes the first request of each run. "
             "Detailed contrasts, timings and physical picks are in report_v12.json."]

    def fmt(x):
        return "—" if x is None else f"{x:.5f}"

    for label in ["macro", *(k for k in report["tables"] if k != "macro")]:
        diag = report["diagnostics"][label]
        lines += ["", f"## {label}", "",
                  f"Teacher informative {fmt(diag['teacher_informative'])}, aligned {fmt(diag['teacher_aligned'])}. "
                  f"R4/R8 Spearman {fmt(diag['r4_r8_spearman'])}, same layer {fmt(diag['r4_r8_same_layer'])}. "
                  f"Gain Pearson {fmt(diag['gain_pearson'])}, Spearman {fmt(diag['gain_spearman'])}.",
                  " | ".join(f"{m} cold {fmt(diag['cold_seconds'][m])}, warm {fmt(diag['warm_seconds'][m])}"
                             for m in TIMED), "",
                  "|Method|Eff|Gen|Loc|KR|H_emp|Δ fixed|Δ ROS-Unit-AllL|Δ OpRank-AllL|Δ FiDAL|Rejected|",
                  "|---|" + "---:|" * 10]
        table = report["tables"][label]
        for name, row in table.items():
            values = [row[k] for k in METRICS] + [row["contrasts"][b]["delta_H"] for b in BASELINES]
            lines.append("|" + "|".join([name, *map(fmt, values), str(row["rejected"])]) + "|")
        lines += ["", "|Method|Bπ|Population|Matching|Global p|Within|Within p|Δ fixed 95% CI|Flip p|"
                  "Leave 3 out|Shallow/middle/late|Eff=0 / Eff=1 Gen=0 / Loc<.5 / KR<.95|",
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
    ids = probes.PANELS[panel]
    picks, diagnostics = freeze(panel, directory)
    overlap = probes.audit_overlap()
    for cell in picks:
        refs = baselines(cell, ids)
        for i in ids:
            picks[cell][i].update(refs[i])
    # Explicit allowlist. Of 23,040 endpoints, 3,840 are embargoed CAL20.
    scans = data.load_scans(data.CELLS, ("empirical", "historical_holdout"))
    truth = {c: [[scans[c + (i, l)] for l in range(data.PHASE7_MODELS[c[0]].depth)] for i in ids]
             for c in picks}
    report = analyze(ids, picks, truth, diagnostics, {i: FACTS[i].relation_id for i in ids})
    report.update(panel=panel, overlap=overlap)
    path = directory / "report_v12.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".md").write_text(markdown(report))
    return report
