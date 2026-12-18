"""Offline endpoint join and preregistered Pilot-20 inference. No layer selection."""
import argparse
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from ..empirical.config import PHASE7_MODELS
from ..method_v9 import data
from ..method_v9.pilot_runner import atomic
from . import probes_mech as probes, run_mechanism_pilot as runner, statistics as stats

OUTCOMES = dict(Eff="eff", Gen="gen", Loc="loc", H_emp="h_score", KR="kr")
SIGNALS = (
    "T_pmin", "T_prefix", "T_para", "T_pver", "-I_pmin", "inv_effort",
    "T_fixed05", "-I_fixed05", "h2_full_ratio", "-h2_full_ratio_neg",
    "h2_op_cosine", "h2_val_cosine", "a_q", "key_coupling",
    "S3", "S3_subj", "S3_subj_raw", "S4_finite", "S4_tan",
)
TESTS = {
    "H1": ("Eff=1", "T_pmin", "Gen"),
    "H2": ("Eff=1", "h2_full_ratio", "Gen"),
    "H3": ("Eff=1", "S3", "Gen"),
    "H4": ("Eff=1", "S4_finite", "Gen"),
    "H3/Eff": ("Unconditional", "S3", "Eff"),
    "H1/Loc": ("Eff=1", "-I_pmin", "Loc"),
}
CELLS = ["/".join(c) for c in data.CELLS]
LEVELS = {"Pmin": ("prefix", "para"), "Pverified": ("pver",)}


def load_panel():
    """Fail closed before accessing ANY endpoints unless all six cells are complete."""
    bank = probes.load_manifest()
    records = {}
    for cell in data.CELLS:
        stamp = runner.signature(*cell, bank)
        rows = runner.read_records(runner.cell_path(*cell), stamp)
        if set(rows) != set(data.PILOT_20_IDS):
            raise ValueError(f"Incomplete pre-edit observations for {cell}")
        records[cell] = rows
    scans = data.load_scans()
    shape = len(data.PILOT_20_IDS), len(CELLS), max(s.depth for s in PHASE7_MODELS.values())
    fields = (*SIGNALS, *OUTCOMES, "rank", "accepted", "accepted_loose", "degenerate",
              *(f"changed_{k}" for group in LEVELS.values() for k in group))
    panel = {name: np.full(shape, np.nan) for name in fields}
    for c, cell in enumerate(data.CELLS):
        ranking, _ = data.calibration(*cell, scans)
        for i, subject in enumerate(data.PILOT_20_IDS):
            record = records[cell][subject]
            for rank, l in enumerate(ranking, 1):
                idx = i, c, l
                row = record["layers"][str(l)]
                truth = scans[(*cell, subject, l)]
                panel["rank"][idx] = rank
                for name, key in OUTCOMES.items():
                    panel[name][idx] = truth[key]
                for key in ("accepted", "accepted_loose", "degenerate"):
                    panel[key][idx] = row[key]
                for name in SIGNALS:
                    value = row.get(name.lstrip("-"))
                    if value is not None:
                        panel[name][idx] = -value if name.startswith("-") else value
                for group in LEVELS.values():
                    for k in group:
                        if k in record["base"]:
                            panel[f"changed_{k}"][idx] = record["base"][k]["rival_changed"]
    if np.isfinite(panel["Eff"]).sum() != 3840:
        raise ValueError("Expected 3,840 terminal endpoints")
    return panel


def verdict(result, p_holm, *, interaction=None):
    """Common gates recorded in the phase 9 log. Missing evidence cannot promote."""
    rho, ci = result["rho"]["estimate"], result["rho"]["ci95"]
    concordance = result["concordance"]["estimate"]
    positive_cells = sum(v is not None and v > 0 for v in result["rho"]["per_cell"])
    removed = result["leave_three_out"]
    gates = dict(rho=rho is not None and rho >= .20,
                 concordance=concordance is not None and concordance >= .58,
                 ci_positive=ci is not None and ci[0] > 0,
                 holm=p_holm is not None and p_holm < .05,
                 positive_cells=positive_cells >= 4,
                 leave_three_positive=removed is not None and removed > 0)
    if interaction is not None:
        interaction_ci = interaction["ci95"]
        gates["rival_interaction"] = interaction_ci is not None and interaction_ci[0] > 0
    status = "INCONCLUSIVE"
    if all(gates.values()):
        status = "SUPPORTED"
    elif ci is not None and ci[1] < 0 and gates["holm"]:
        status = "FALSIFIED"
    return dict(status=status, gates=gates, positive_cells=positive_cells, p_holm=p_holm)


def feasibility(panel, mask, counts):
    accepted, loose, eff = (panel[k] for k in ("accepted", "accepted_loose", "Eff"))
    rows = {}
    for c, cell in enumerate(CELLS):
        result = rows[cell] = {}
        for label, support in (("Unconditional", mask), ("Eff=1", mask & (eff == 1))):
            valid = support[:, c]
            n = int(valid.sum())
            strict = int(accepted[:, c][valid].sum())
            relaxed = int(loose[:, c][valid].sum())
            result[label] = dict(n=n, strict=strict, loose=relaxed,
                                 strict_rate=strict / n if n else None, loose_rate=relaxed / n if n else None)
        for label, flag in (("accepted", 1), ("uncalibrated", 0)):
            group = mask[:, c] & (accepted[:, c] == flag)
            successes = int((eff[:, c][group] == 1).sum())
            total = int(group.sum())
            result[label] = dict(n=total, successes=successes, eff_rate=successes / total if total else None)
    association, _ = stats.association({"accepted": accepted}, np.where(mask, eff, np.nan), counts)
    return dict(per_cell=rows, accepted_vs_Eff=association["accepted"])


def interaction(panel, support, level, counts, *, probe_transfer=False):
    """Each request contributes once per rival stratum, including mixed Pmin pairs."""
    flags = np.array([panel["changed_" + k] for k in LEVELS[level]])
    results, boots = {}, {}
    for label, flag in (("changed", 1), ("same", 0)):
        matches = (flags == flag).any(0) & support
        if probe_transfer:
            transfers = np.array([panel["T_" + k] for k in LEVELS[level]])
            outcome = stats.mean(np.where(flags == flag, transfers, np.nan), axis=0)
        else:
            outcome = panel["Gen"]
        y = np.where(matches, outcome, np.nan)
        reports, samples = stats.association({"S4": panel["S4_finite"]}, y, counts)
        results[label] = reports["S4"]["rho"]
        results[label]["subjects_with_probe"] = int((flags == flag).any((0, 2, 3)).sum())
        results[label]["subjects_in_stratum"] = int(matches.any((1, 2)).sum())
        results[label]["probe_requests"] = int(((flags == flag) & support).any(-1).sum())
        boots[label] = samples["S4"][0]
    a, b = (results[k]["estimate"] for k in ("changed", "same"))
    diff = boots["changed"] - boots["same"]
    results["changed_minus_same"] = dict(estimate=a-b if None not in (a, b) else None,
                                         ci95=stats.interval(diff), valid_draws=int(np.isfinite(diff).sum()))
    return results


def _signal_table(args):
    name, signal, outcomes, draws, primary = args
    counts = stats.bootstrap_counts(len(signal), draws)
    result = {}
    for outcome, values in outcomes.items():
        reports, _ = stats.association({name: signal}, values, counts,
                                       sensitivity=primary and (name, outcome) in
                                       {(s, y) for _, s, y in TESTS.values()})
        result[outcome] = reports[name]
    return name, result


def analyze(panel, *, draws=stats.DRAWS, workers=1):
    counts = stats.bootstrap_counts(len(panel["Eff"]), draws)
    all_layers = np.isfinite(panel["rank"])
    terminal = panel["Eff"] == 1
    result = dict(draws=draws, seed=stats.SEED, cells=CELLS, subject_order=data.PILOT_20_IDS,
                  verified_subjects=int(np.isfinite(panel["changed_pver"]).any((1, 2)).sum()),
                  n_endpoints=int(all_layers.sum()), n_degenerate=int(np.nansum(panel["degenerate"])),
                  scopes={}, feasibility=feasibility(panel, all_layers, counts))
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
        for scope, mask in (("All-Layer", all_layers), ("CAL-Top8", panel["rank"] <= 8),
                            ("CAL-Top4", panel["rank"] <= 4)):
            table = result["scopes"][scope] = {}
            for group, support in (("Eff=1", mask & terminal), ("Unconditional", mask)):
                outcomes = {k: np.where(support, panel[k], np.nan) for k in OUTCOMES}
                jobs = [(s, panel[s], outcomes, draws, scope == "All-Layer") for s in SIGNALS]
                table[group] = dict((pool.map if pool else map)(_signal_table, jobs))
                print(f"Computed {scope} {group}", flush=True)

    support = all_layers & terminal
    gen = np.where(support, panel["Gen"], np.nan)
    result["matched"] = {
        "transfer": stats.paired({s: panel[s] for s in ("T_pmin", "h2_full_ratio", "T_fixed05")}, gen, counts),
        "tangent_controls": stats.paired({s: panel[s] for s in (
            "h2_full_ratio", "h2_op_cosine", "h2_val_cosine", "a_q", "key_coupling")}, gen, counts),
    }
    result["interaction"] = {level: interaction(panel, support, level, counts) for level in LEVELS}
    result["probe_interaction"] = {
        level: interaction(panel, all_layers, level, counts, probe_transfer=True) for level in LEVELS}
    tests = {key: result["scopes"]["All-Layer"][group][s][y] for key, (group, s, y) in TESTS.items()}
    pvalues = {key: test["p_randomization"] for key, test in tests.items()}
    four = stats.holm({k: pvalues[k] for k in ("H1", "H2", "H3", "H4")})
    six = stats.holm(pvalues)
    rival = result["interaction"]["Pmin"]["changed_minus_same"]
    result["tests"] = {k: dict(**verdict(test, four.get(k, six[k]),
                                          interaction=rival if k == "H4" else None),
                                p_six=six[k], **test) for k, test in tests.items()}
    return result


NOTES = [
    "All-layer Gen, Loc and H_emp use terminal Eff=1 as the primary population. KR is secondary.",
    "Pmin averages the two positives or the validated negatives. Missing and degenerate measurements stay missing.",
    "LOSO donor means use joint support in each stratum and exclude all copies of the focal subject.",
    "Estimates average informative cells within subject then subjects. Constant raw outcomes are excluded.",
    "Intervals are two-sided percentile intervals. Every draw resamples whole subjects and refits LOSO means.",
    "The four Gen tests use Holm. H3/Eff and H1/Loc use the expanded six-test family, also shown for Gen.",
    "Support requires rho ≥ 0.20, concordance ≥ 0.58, positive lower rho bound, Holm p < 0.05, "
    "at least four positive cells and positive rho after removing the three largest positive contributors.",
    "The repository log supplies common gates only. Additional working conventions require a positive lower "
    "Pmin interaction bound for H4 support and a negative upper rho bound with significant Holm p for falsification.",
    "Rival interaction compares S4 vs terminal Gen across requests with changed and unchanged positive rivals. "
    "A mixed Pmin request appears once in each group. Pverified is diagnostic. The additional probe interaction "
    "uses mean calibrated transfer within each rival group across all layers.",
    "Per-cell vectors and leave-out indices follow the cell and subject order in the JSON report.",
]


def fmt(value):
    if isinstance(value, list):
        return "[" + ", ".join(fmt(v) for v in value) + "]"
    return "—" if value is None else f"{value:.4f}"


def markdown(report):
    lines = ["# Pilot-20 mechanism validation", "",
             f"{report['n_endpoints']} endpoints, {report['n_degenerate']} degenerate rays. "
             f"Pverified covers {report['verified_subjects']}/20 subjects. "
             f"{report['draws']} whole-subject replicates with seed {report['seed']}.", "",
             *["- " + note for note in NOTES], "", "## All-layer tests", "",
             "|Test|Verdict|LOSO rho|95% CI|Informative requests|Concordance|Holm p|Six-test p|Positive cells|Drop three|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, test in report["tests"].items():
        r = test["rho"]
        lines.append(f"|{name}|{test['status']}|{fmt(r['estimate'])}|{fmt(r['ci95'])}|{r['n_informative']}|"
                     f"{fmt(test['concordance']['estimate'])}|{fmt(test['p_holm'])}|{fmt(test['p_six'])}|"
                     f"{test['positive_cells']}|{fmt(test['leave_three_out'])}|")
    lines.extend(["", "## Boundary feasibility", "",
                  "|Cell|Strict all|Loose all|Strict Eff=1|Loose Eff=1|Eff rate accepted|Eff rate uncalibrated|",
                  "|---|---|---|---|---|---|---|"])
    for cell, row in report["feasibility"]["per_cell"].items():
        rates = [row[g][k + "_rate"] for g in ("Unconditional", "Eff=1") for k in ("strict", "loose")]
        rates.extend(row[g]["eff_rate"] for g in ("accepted", "uncalibrated"))
        lines.append(f"|{cell}|" + "|".join(map(fmt, rates)) + "|")
    lines.extend(["", "## Matched support on terminal Gen", "",
                  "|Contrast|Difference in rho|95% CI|Difference in concordance|95% CI|",
                  "|---|---|---|---|---|"])
    for item in report["matched"].values():
        for pair, diff in item["differences"].items():
            lines.append(f"|{pair}|" + "|".join(fmt(diff[k][v]) for k in ("rho", "concordance")
                                               for v in ("estimate", "ci95")) + "|")
    for field, outcome in (("interaction", "terminal Gen"), ("probe_interaction", "calibrated probe transfer")):
        lines.extend(["", f"## Rival change on {outcome}", "",
                      "|Probes|Subjects with changed rivals|Changed rho|Same rho|Difference|95% CI|",
                      "|---|---|---|---|---|---|"])
        for level, item in report[field].items():
            changed, diff = item["changed"], item["changed_minus_same"]
            lines.append(f"|{level}|{changed['subjects_with_probe']}|{fmt(changed['estimate'])}|"
                         f"{fmt(item['same']['estimate'])}|{fmt(diff['estimate'])}|{fmt(diff['ci95'])}|")
    for scope, groups in report["scopes"].items():
        for group, signals in groups.items():
            lines.extend(["", f"## {scope} · {group}", "",
                          "|Observable|Outcome|Raw rho|LOSO rho|95% CI|Informative requests|Raw concordance|LOSO concordance|",
                          "|---|---|---|---|---|---|---|---|"])
            for signal, outcomes in signals.items():
                for y, row in outcomes.items():
                    r = row["rho"]
                    lines.append(f"|{signal}|{y}|{fmt(row['raw_rho']['estimate'])}|{fmt(r['estimate'])}|"
                                 f"{fmt(r['ci95'])}|{r['n_informative']}|{fmt(row['raw_concordance']['estimate'])}|"
                                 f"{fmt(row['concordance']['estimate'])}|")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    report = analyze(load_panel(), workers=args.workers)
    report["notes"] = NOTES
    atomic(probes.OUT / "mechanism_report.json", json.dumps(report, allow_nan=False, indent=2) + "\n")
    atomic(probes.OUT / "mechanism_report.md", markdown(report))


if __name__ == "__main__":
    main()
