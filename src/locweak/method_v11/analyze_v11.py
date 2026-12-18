"""Offline Phase 11 analysis. Validate every selection before joining endpoints."""
import argparse
from collections import Counter, defaultdict
import json
from statistics import fmean

import numpy as np

from ..mech_v10 import statistics as stats
from ..method_v9 import data
from ..method_v9.pilot_runner import atomic, writer
from . import probes_v11, run_v11 as run, scores
from .panels import FACTS, PANELS, REP_38_NON_DONOR_IDS

METRICS = dict(Eff="eff", Gen="gen", Loc="loc", KR="kr", H_emp="h_score")
SF = "Strong-Fixed"
BASELINES = (SF, "Dev-Modal Static", "OpRank-Top2", "OpRank-AllL")
DRAWS = 10_000


def frozen(panel):
    records, ranks, picks = {}, {}, {}
    for cell in data.CELLS:
        rank = ranks[cell] = data.calibration(*cell)[0]
        stamp = run.signature(panel, *cell, rank)
        rows = run.read_records(run.cell_path(panel, *cell), stamp)
        if set(rows) != set(PANELS[panel]):
            raise ValueError(f"Incomplete {cell} selection freeze")
        records[cell] = rows
        baseline = data.load_baselines(*cell, rank)
        picks[cell] = {i: {**row["picks"], **{k: baseline[i][k] for k in BASELINES}}
                       for i, row in rows.items()}
    return records, ranks, picks


def _mode(layers):
    counts = Counter(layers)
    return min(counts, key=lambda l: (-counts[l], l))


def paired(delta, counts, signs):
    """One row per subject, all cell differences already paired and averaged."""
    boot = np.einsum("bn,nm->bm", counts, delta) / len(delta)
    observed = delta.mean(0)
    null = np.einsum("bn,n->b", signs, delta[:, -1]) / len(delta)
    return dict(delta=dict(zip(METRICS, observed.tolist(), strict=True)),
                ci95=dict(zip(METRICS, np.percentile(boot, [2.5, 97.5], axis=0).T.tolist(), strict=True)),
                p_sign_flip=(1 + int((np.abs(null) >= abs(observed[-1]) - 1e-12).sum())) / (1 + len(null)))


def concentration(ids, delta):
    order = np.argsort(-np.abs(delta[:, -1]), kind="stable")
    total = np.abs(delta[:, -1]).sum()
    return dict(top3={ids[j]: float(delta[j, -1]) for j in order[:3]},
                absolute_share=float(np.abs(delta[order[:3], -1]).sum() / total) if total else None,
                excluding_top3=dict(zip(METRICS, delta[order[3:]].mean(0).tolist(), strict=True))
                if len(ids) > 3 else None)


def swap(ids, cells, picks, truth, name, within, draws):
    """Exact off-diagonal expectation. Randomization uses ordinary permutations
    (identity allowed), sharing one assignment across all cells per subject.
    """
    groups = defaultdict(list)
    for i in ids:
        groups[FACTS[i].relation_id if within else "global"].append(i)
    rng = np.random.default_rng(stats.SEED)
    null = np.zeros(draws)
    effects, changes = [], []
    for block in groups.values():
        n = len(block)
        if n < 2:
            continue
        values = np.array([[[truth[c][i, picks[c][j][name]]["h_score"] for j in block]
                            for i in block] for c in cells])
        diff = np.diagonal(values, axis1=1, axis2=2)[:, :, None] - values
        effects.extend((diff.sum(2) / (n - 1)).T)
        chosen = np.array([[picks[c][i][name] for i in block] for c in cells])
        changes.append((chosen[:, :, None] != chosen[:, None, :]).sum() / (n - 1))
        perm = rng.permuted(np.broadcast_to(np.arange(n), (draws, n)), axis=1)
        null += diff.mean(0)[np.arange(n), perm].sum(1)
    n = len(effects)
    if not n:
        return dict(n_subjects=0, delta_H=None, p_permutation=None, ci95=None)
    effects = np.array(effects)
    samples = rng.choice(effects.mean(1), size=(draws, n)).mean(1)
    return dict(n_subjects=n, delta_H=float(effects.mean()), ci95=stats.interval(samples),
                per_cell=dict(zip(map("/".join, cells), effects.mean(0).tolist(), strict=True)),
                change_rate=float(sum(changes) / (n * len(cells))),
                p_permutation=(1 + int((null <= 1e-12).sum())) / (draws + 1))


def residual(ids, cells, records, truth, ranks, name):
    x = np.array([[[scores.oriented(name, records[c][i]["layers"][str(l)]["scores"][name])
                    for l in ranks[c][:4]] for c in cells] for i in ids], float)
    result = {}
    for key in ("h_score", "gen", "loc"):
        y = np.array([[[truth[c][i, l][key] for l in ranks[c][:4]] for c in cells] for i in ids], float)
        y = np.where(np.isfinite(x), y, np.nan)
        # Preserve identical donor support and exclude raw constant outcomes.
        rho, _ = stats.row_stats(stats.loso(x), stats.loso(y))
        rho[~np.isfinite(stats.row_stats(x, y)[1])] = np.nan
        result[key] = dict(mean=stats.number(stats.mean(stats.mean(rho, 1))),
                           n=int(np.isfinite(rho).sum()),
                           per_cell={"/".join(c): stats.number(stats.mean(rho[:, j]))
                                     for j, c in enumerate(cells)})
    return result


def diagnostics(rows):
    used = sum(r["n_neg"] for r in rows)
    same = sum(r["n_same_rel"] for r in rows)
    retained = sum(m > 0 for r in rows for m in r["cal_margins"].values())
    total = sum(len(r["cal_margins"]) for r in rows)
    feasible = {name: fmean(r["layers"][str(l)]["scores"][name] is not None
                             for r in rows for l in r["cal_rank"][:4])
                for name in scores.METHODS if name.startswith("ECJF")}
    return dict(n=len(rows), n_neg=used, n_same_rel=same, same_relation_rate=same / used if used else None,
                w0_retention_rate=retained / total, w0_retained=retained, w0_screened=total,
                selected_w0_retention_rate=(sum(m > 0 for r in rows for m in r["base_margins"][3:]) / used
                                            if used else None),
                mean_seconds={k: fmean(r["times"][k] for r in rows) for k in rows[0]["times"]},
                shared_seconds=fmean(r["seconds"] for r in rows),
                setup_seconds_per_request={k: fmean(r["setup"][k] / r["setup"]["n_pending"] for r in rows)
                                           for k in ("calibration_and_norms", "duals", "swapped_duals")},
                fallback_rate={k: fmean(r["fallback"][k] for r in rows) for k in scores.METHODS},
                feasible_layer_rate=feasible)


def analyze(ids, records, ranks, frozen_picks, truth, draws=DRAWS):
    cells = list(records)
    picks = {c: {i: dict(frozen_picks[c][i]) for i in ids} for c in cells}
    for c in cells:
        for name in scores.PRIMARY:
            mode = _mode(picks[c][i][name] for i in ids)
            for i in ids:
                picks[c][i][name + "-Modal"] = mode
    names = list(picks[cells[0]][ids[0]])
    # Axes are subject, cell, metric. No sampling of individual cells or layers.
    outcomes = {name: np.array([[[truth[c][i, picks[c][i][name]][key] for key in METRICS.values()]
                                  for c in cells] for i in ids], float) for name in names}
    if any(not np.isfinite(x).all() for x in outcomes.values()):
        raise ValueError("Incomplete selected endpoint")
    counts = stats.bootstrap_counts(len(ids), draws)
    signs = 2 * np.random.default_rng(stats.SEED + 1).integers(2, size=counts.shape) - 1
    tables, summary = {}, {}
    for j, cell in enumerate([*cells, None]):
        label = "/".join(cell) if cell else "macro"
        subset = [cell] if cell else cells
        summary[label] = diagnostics([records[c][i] for c in subset for i in ids])
        table = tables[label] = {}
        for name, v in outcomes.items():
            x = v[:, j] if cell else v.mean(1)
            diff = v - outcomes[SF]
            delta = diff[:, j] if cell else diff.mean(1)
            table[name] = dict(**dict(zip(METRICS, x.mean(0).tolist(), strict=True)),
                               vs_fixed=paired(delta, counts, signs),
                               wins=int((delta[:, -1] > 0).sum()), losses=int((delta[:, -1] < 0).sum()))
            if cell:
                table[name]["layers"] = dict(Counter(picks[cell][i][name] for i in ids))
    tests = {}
    for name in scores.PRIMARY:
        controls = [*BASELINES, *scores.CONTROLS[name], name + "-Modal"]
        if name == "SMTE":
            controls.append("SOA-Top4")
        contrasts = {}
        for k in controls:
            delta = outcomes[name] - outcomes[k]
            contrasts[k] = paired(delta.mean(1), counts, signs)
            contrasts[k]["nonnegative_cells"] = int((delta.mean(0)[:, -1] >= 0).sum())
            contrasts[k]["layer_change_rate"] = fmean(picks[c][i][name] != picks[c][i][k]
                                                      for c in cells for i in ids)
            contrasts[k]["per_cell"] = {"/".join(c): paired(delta[:, j], counts, signs)
                                         for j, c in enumerate(cells)}
        tests[name] = dict(contrasts=contrasts,
                           concentration=concentration(ids, (outcomes[name] - outcomes[SF]).mean(1)),
                           global_swap=swap(ids, cells, picks, truth, name, False, draws),
                           within_relation=swap(ids, cells, picks, truth, name, True, draws),
                           loso=residual(ids, cells, records, truth, ranks, name))
    return dict(ids=ids, tables=tables, diagnostics=summary, methods=tests)


def fmt(x):
    return "—" if x is None else f"{x:.5f}"


def markdown(report):
    lines = [f"# Phase 11 · {report['panel']}", "",
             f"{report['draws']:,} whole-subject bootstrap draws, seed {stats.SEED}. "
             "Macro averages give equal weight to the six cells. "
             "Dev-Modal Static uses the Dev-100 OpRank-AllL mode. "
             "Method modes use the reported panel in each cell, with ties going to the lowest layer.",
             "", "Paired p-values use two-sided subject sign flips. Swap p-values test positive matching "
             "with ordinary subject permutations. Swap intervals resample fixed leave-self-out effects. "
             "Singleton relations are excluded from within-relation swaps.",
             "", "Times in seconds include shared sweep components and controls. "
             "Setup is reported separately in JSON. ECJF null costs indicate infeasibility.",
             "", "## Post-hoc evaluator audit", ""]
    for k, v in report["overlap"].items():
        lines.append(f"- {k} across {v['n']} subjects had {len(v['exact'])} exact and "
                     f"{len(v['substring'])} substring matches.")
    for panel, part in report["panels"].items():
        lines += ["", f"## {panel} ({len(part['ids'])} subjects)"]
        for label in ["macro", *(k for k in part["tables"] if k != "macro")]:
            table, diag = part["tables"][label], part["diagnostics"][label]
            lines += ["", f"### {label}", "",
                      f"Same relation {diag['n_same_rel']}/{diag['n_neg']} "
                      f"({fmt(diag['same_relation_rate'])}). CAL20 W0 retention "
                      f"{fmt(diag['w0_retention_rate'])}. Selected W0 retention "
                      f"{fmt(diag['selected_w0_retention_rate'])}.", "",
                      "|Method|Eff|Gen|Loc|KR|H|ΔH vs fixed|95% CI|Fallback|Feasible layers|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for name, row in table.items():
                vs = row["vs_fixed"]
                values = [name, *(fmt(row[k]) for k in METRICS), fmt(vs["delta"]["H_emp"]),
                          ", ".join(map(fmt, vs["ci95"]["H_emp"])), fmt(diag["fallback_rate"].get(name)),
                          fmt(diag["feasible_layer_rate"].get(name))]
                lines.append("|" + "|".join(values) + "|")
            lines += ["", "Mean seconds per request including controls", "",
                      ", ".join(f"{k} {fmt(v)}" for k, v in diag["mean_seconds"].items())]
        for name, test in part["methods"].items():
            lines += ["", f"### {name} paired macro comparisons", "",
                      "|Reference|ΔH|95% CI|ΔGen|ΔLoc|p|Nonnegative cells|Layer change|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for ref, row in test["contrasts"].items():
                d = row["delta"]
                ci = ", ".join(map(fmt, row["ci95"]["H_emp"]))
                lines.append(f"|{ref}|{fmt(d['H_emp'])}|{ci}|{fmt(d['Gen'])}|{fmt(d['Loc'])}|"
                             f"{fmt(row['p_sign_flip'])}|{row['nonnegative_cells']}|"
                             f"{fmt(row['layer_change_rate'])}|")
            for key in ("within_relation", "global_swap"):
                row = test[key]
                lines.append(f"|{key}|{fmt(row['delta_H'])}|{', '.join(map(fmt, row['ci95'] or []))}"
                             f"|—|—|{fmt(row['p_permutation'])}|—|{fmt(row.get('change_rate'))}|")
            con = test["concentration"]
            lines += ["", f"Top three absolute share {fmt(con['absolute_share'])}. "
                      f"ΔH without those subjects {fmt((con['excluding_top3'] or {}).get('H_emp'))}. "
                      f"CAL-Top4 LOSO residual Spearman ρ with H {fmt(test['loso']['h_score']['mean'])}."]
    return "\n".join(lines) + "\n"


def report_panel(panel, draws=DRAWS):
    records, ranks, picks = frozen(panel)
    scans = data.load_scans(data.CELLS, ("empirical", "historical_holdout"))
    truth = {c: {(i, l): scans[c + (i, l)] for i in PANELS[panel] for l in ranks[c]} for c in records}
    subsets = {panel: PANELS[panel]}
    if panel == "rep60":
        subsets["rep38_non_donor"] = REP_38_NON_DONOR_IDS
    report = dict(panel=panel, draws=draws, seed=stats.SEED, overlap=probes_v11.audit_overlap(),
                  panels={k: analyze(ids, records, ranks, picks, truth, draws) for k, ids in subsets.items()})
    path = run.OUT / panel / "report_v11.json"
    with writer(path):
        atomic(path, json.dumps(report, indent=2, allow_nan=False) + "\n")
        atomic(path.with_suffix(".md"), markdown(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, default="fresh20")
    report_panel(parser.parse_args(argv).panel)


if __name__ == "__main__":
    main()
