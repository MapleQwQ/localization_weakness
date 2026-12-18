"""Offline Round 2 inference. Join terminal outcomes only after all six cells validate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json

import numpy as np

from ..empirical.config import PHASE7_MODELS
from ..method_v9 import data
from ..method_v9.pilot_runner import atomic
from . import probes_mech as probes, run_round2_pilot as runner, statistics as stats
from .analyze_mechanism import CELLS, fmt, verdict
from .round2_observables import CHECKPOINTS, RAYS

DIAGNOSTICS = ("l1_l2_ratio", "top1_grad_share", "top1pct_grad_share", "eff_dim",
               "outlier_act_grad_share", "outlier_act_grad_share_mlp", "cos_R0_R1", "cos_R0_R2", "cos_R1_R2")
TRAJECTORY = ("t_star", "t_final", "overshoot", "step_ratio", "non_crossing", "cos_R0_first",
              "cos_R1_first", "cos_R0_final", "cos_R1_final", "cos_first_final", "backward_passes",
              "replay_forwards", "first_opt_seconds", "m5_opt_seconds", "opt_seconds",
              "detection_seconds", "interpolation_seconds", "seconds")
METHODS = ("R0", "R0-fixed", "R1", "R1-fixed", *CHECKPOINTS)
EXTENDED = ("8 h0", "16 h0", "0.5 h_block", "1 h_block")
OUTCOMES = dict(Eff="eff", Gen="gen", Loc="loc", H_emp="h_score")
PRIMARY = {"R1 T_pmin → Gen": ("R1/T", "Gen"), "R1 -I_pmin → Loc": ("R1/-I", "Loc")}
MATCHED = {
    "calibrated": ("R1/T", "R0/T"),
    "zero_step": ("R1/T", "key_coupling"),
    "fixed": ("R1-fixed/T", "R0-fixed/T"),
    "verified": ("R1/T_pver", "R1/T", "key_coupling"),
}


def load_panel():
    bank = probes.load_manifest()
    records, ranks = {}, {}
    for cell in data.CELLS:
        path = runner.cell_path(*cell)
        rank = ranks[cell] = data.calibration(*cell)[0]
        with path.open() as stream:
            scope = json.loads(stream.readline())["r2_scope"]
        stamp = runner.signature(*cell, bank, rank[:4], scope)
        rows = runner.read_records(path, stamp)
        if set(rows) != set(data.PILOT_20_IDS):
            raise ValueError(f"Incomplete Round 2 observations for {cell}")
        records[cell] = rows
    scans = data.load_scans(splits=("empirical", "historical_holdout"))
    return build_panel(records, ranks, scans)


def build_panel(records, ranks, scans):
    shape = len(data.PILOT_20_IDS), len(CELLS), max(s.depth for s in PHASE7_MODELS.values())
    fields = (*OUTCOMES, "rank", "quarter", "key_coupling", "-key_coupling_neg", "R1/T_pver",
              *DIAGNOSTICS, *TRAJECTORY,
              *(f"{r}/{k}" for r in RAYS for k in ("valid", "base", "grid", "strict", "loose", "seconds", "dose")),
              *(f"{m}/{k}" for m in METHODS for k in ("T", "-I", "HM")))
    panel = {k: np.full(shape, np.nan) for k in fields}

    def add_score(idx, method, score):
        if score is None:
            return
        panel[method + "/T"][idx] = score["T_pmin"]
        damage = score["I_pmin"]
        panel[method + "/-I"][idx] = -damage if damage is not None else np.nan
        panel[method + "/HM"][idx] = score["HM"]
        if method == "R1":
            panel["R1/T_pver"][idx] = score["T_pver"]

    for c, cell in enumerate(data.CELLS):
        depth = PHASE7_MODELS[cell[0]].depth
        if sorted(ranks[cell]) != list(range(depth)):
            raise ValueError(f"Invalid calibration ranks for {cell}")
        for i, subject in enumerate(data.PILOT_20_IDS):
            record = records[cell][subject]
            for rank, layer in enumerate(ranks[cell], 1):
                idx = i, c, layer
                row = record["layers"][str(layer)]
                truth = scans[(*cell, subject, layer)]
                panel["rank"][idx] = rank
                panel["quarter"][idx] = 1 + 4 * layer // depth
                for name, key in OUTCOMES.items():
                    panel[name][idx] = truth[key]
                for name in (*DIAGNOSTICS, "key_coupling"):
                    panel[name][idx] = row[name]
                neg = row["key_coupling_neg"]
                panel["-key_coupling_neg"][idx] = -neg if neg is not None else np.nan
                for name, ray in row["rays"].items():
                    panel[name + "/valid"][idx] = not ray["degenerate"]
                    if ray["degenerate"]:
                        continue
                    for field, key in (("base", "base_crossed"), ("grid", "crossed_on_grid"),
                                       ("strict", "strict_accepted"), ("loose", "loose_accepted"),
                                       ("seconds", "seconds")):
                        panel[name + "/" + field][idx] = ray[key]
                    if ray["crossed_on_grid"] and not ray["base_crossed"]:
                        # Attribute the crossing to the actual upper grid point, before refinement.
                        # Equal physical doses share one bin, preferring the MLP label on exact ties.
                        h0, residual = row["h0"], row["h_block"]
                        doses = (8 * h0, 16 * h0, .5 * residual, residual)
                        panel[name + "/dose"][idx] = doses.index(ray["first_bracket"][1])
                    if name != "R2":
                        add_score(idx, name + "-fixed", ray["fixed"])
                        if ray["strict_accepted"]:
                            add_score(idx, name, ray["calibrated"])
                if rank <= 4:
                    path = row["trajectory"]
                    for key in TRAJECTORY:
                        panel[key][idx] = path[key]
                    for method in CHECKPOINTS:
                        score = path[method]
                        if method == "first_cross_interp" and score and not score["strict_accepted"]:
                            continue
                        add_score(idx, method, score)
    support = np.isfinite(panel["rank"])
    if (support.sum() != 3840 or (panel["rank"] <= 4).sum() != 480
            or not all(np.isfinite(panel[k][support]).all() for k in OUTCOMES)):
        raise ValueError("Expected 3,840 complete endpoints and 480 CAL-Top4 candidates")
    return panel


def _summaries(panel, mask, fields):
    result = {}
    for field in fields:
        values = panel[field][mask]
        values = values[np.isfinite(values)]
        result[field] = dict(n=len(values), mean=float(values.mean()) if len(values) else None,
                             median=float(np.median(values)) if len(values) else None)
    return result


def _strata(panel):
    full = np.isfinite(panel["rank"])
    cells = np.arange(len(CELLS))[None, :, None]
    yield "All", full
    for c, name in enumerate(CELLS):
        yield name, full & (cells == c)
    for j, names in enumerate((PHASE7_MODELS, data.EDITORS)):
        for name in names:
            yield name, full & np.isin(cells, [c for c, cell in enumerate(data.CELLS) if cell[j] == name])


def coverage(panel):
    results = {}
    variants = ["R0-base", "R0-ext", "R1-base", "R1-ext", "R2-lastQ"]
    if np.isfinite(panel["R2/valid"][np.isfinite(panel["rank"])]).all():
        variants.extend(("R2-base", "R2-ext"))
    for label, mask in _strata(panel):
        for q in range(5):
            scope = mask & (panel["quarter"] == q) if q else mask
            table = results[label + (f"/Q{q}" if q else "")] = {}
            for name in variants:
                ray = name[:2]
                eligible = scope & (panel[ray + "/valid"] == 1)
                if name == "R2-lastQ":
                    eligible &= panel["quarter"] == 4
                n = int(eligible.sum())
                hit = eligible & (panel[ray + ("/base" if name.endswith("base") else "/grid")] == 1)
                entry = table[name] = dict(n=n)
                for k, flag in (("grid", hit), ("strict", hit & (panel[ray + "/strict"] == 1)),
                                ("loose", hit & (panel[ray + "/loose"] == 1))):
                    entry[k] = int(flag.sum())
                    entry[k + "_rate"] = entry[k] / n if n else None
                entry.update(gate=entry["grid_rate"] >= .85 if n else None,
                             grid_miss=n - entry["grid"], loose_only=entry["loose"] - entry["strict"],
                             outside_loose=entry["grid"] - entry["loose"])
                if not name.endswith("base"):
                    entry["extended_rescues"] = {
                        dose: int((hit & (panel[ray + "/dose"] == j)).sum())
                        for j, dose in enumerate(EXTENDED)}
    return results


def decomposition(panel):
    result = {}
    for q in range(5):
        scope = panel["quarter"] == q if q else np.isfinite(panel["rank"])
        groups = {}
        for stage in ("base", "grid"):
            raw, sign = (panel[r + "/" + stage] for r in ("R0", "R1"))
            groups[stage + "/R1-only"] = (raw == 0) & (sign == 1)
            for ray, flag in (("R0", raw), ("R1", sign)):
                groups[f"{stage}/{ray}-hit"] = flag == 1
                groups[f"{stage}/{ray}-miss"] = flag == 0
        late = panel["quarter"] == 4
        for ray in ("R0", "R1"):
            groups[f"extended-rescue/{ray}"] = (panel[ray + "/base"] == 0) & (panel[ray + "/grid"] == 1)
            groups["R2-rescues/" + ray] = late & (panel[ray + "/grid"] == 0) & (panel["R2/grid"] == 1)
        groups["R2-hit"] = late & (panel["R2/grid"] == 1)
        groups["R2-miss"] = late & (panel["R2/grid"] == 0)
        result[f"Q{q}" if q else "All"] = {
            group: dict(n=int((scope & mask).sum()), diagnostics=_summaries(panel, scope & mask, DIAGNOSTICS))
            for group, mask in groups.items()}
    return result


def _selection(panel, signal, counts):
    """A missing candidate triggers a request-level fallback. Ties prefer lower CAL rank."""
    rank = panel["rank"]
    top = rank <= 4
    valid = np.isfinite(signal)
    fallback = (top & ~valid).any(-1)
    scores = np.where(top & valid, signal, -np.inf)
    tied = top & (scores == scores.max(-1, keepdims=True))
    best = np.where(tied, rank, np.inf).argmin(-1)
    fixed = (rank == 1).argmax(-1)
    chosen = np.where(fallback, fixed, best)
    h = panel["H_emp"]
    values = np.take_along_axis(h, chosen[..., None], -1)[..., 0]
    baseline = np.take_along_axis(h, fixed[..., None], -1)[..., 0]
    diff = values - baseline
    return dict(n=values.size, n_available=int((top & valid).sum()), fallback=int(fallback.sum()),
                H_emp=float(values.mean()), ci95=stats.interval(counts @ values.mean(1) / len(values)),
                delta_SF=float(diff.mean()), delta_ci95=stats.interval(counts @ diff.mean(1) / len(values)),
                per_cell=values.mean(0).tolist(), picks=chosen.tolist())


def _job(args):
    label, signals, y, draws, mode = args
    counts = stats.bootstrap_counts(len(y), draws)
    if mode == "paired":
        return label, stats.paired(signals, y, counts)
    reports, _ = stats.association(signals, y, counts, sensitivity=mode == "primary")
    return label, reports


def analyze(panel, *, draws=stats.DRAWS, workers=24):
    if workers < 1 or draws < 1:
        raise ValueError("Positive worker and bootstrap counts required")
    counts = stats.bootstrap_counts(len(panel["rank"]), draws)
    eff, top = panel["Eff"] == 1, panel["rank"] <= 4
    jobs = []
    for name, (signal, y) in PRIMARY.items():
        jobs.append((name, {signal: panel[signal]}, np.where(eff, panel[y], np.nan), draws, "primary"))
    for name, signals in MATCHED.items():
        jobs.append((name, {s: panel[s] for s in signals}, np.where(eff, panel["Gen"], np.nan),
                     draws, "paired"))

    ladder = {}
    fixed = -panel["rank"]
    ladder["Strong-Fixed"] = dict(selection={"CAL": _selection(panel, fixed, counts)})
    for name in ("key_coupling", *METHODS):
        rules = {"key": panel[name]} if name == "key_coupling" else {
            k: panel[name + "/" + k] for k in ("T", "HM")}
        ladder[name] = dict(selection={k: _selection(panel, s, counts) for k, s in rules.items()})

    # Separate available-support estimates from the common-support comparison. A static
    # CAL ranking has no request-specific variability after LOSO, so it is selection-only.
    for outcome, suffix in (("Gen", "T"), ("Loc", "-I"), ("H_emp", "HM"), ("H_emp/T", "T")):
        y = np.where(top, panel[outcome.split("/")[0]], np.nan)
        signals = {"key_coupling": panel["-key_coupling_neg" if suffix == "-I" else "key_coupling"],
                   **{name: panel[name + "/" + suffix] for name in METHODS}}
        for name, signal in signals.items():
            jobs.append(((outcome, name), {name: signal}, y, draws, "single"))
        jobs.append(((outcome, "common"), signals, y, draws, "common"))

    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
        results = dict((pool.map if pool else map)(_job, jobs))

    tests = {k: results[k][signal] for k, (signal, _) in PRIMARY.items()}
    adjusted = stats.holm({k: v["p_randomization"] for k, v in tests.items()})
    for name, test in tests.items():
        test.update(verdict(test, adjusted[name]))
    for key, reports in results.items():
        if isinstance(key, tuple):
            outcome, mode = key
            for name, report in reports.items():
                group = "common" if mode == "common" else "available"
                ladder[name].setdefault(group, {})[outcome] = report
    timing = {label: _summaries(panel, top & mask, TRAJECTORY)
              for label, mask in _strata(panel)}
    details = [dict(subject=data.PILOT_20_IDS[i], cell=CELLS[c], layer=int(layer),
                    **{k: stats.number(panel[k][i, c, layer]) for k in TRAJECTORY})
               for i, c, layer in zip(*np.nonzero(top), strict=True)]
    return dict(draws=draws, seed=stats.SEED, subject_order=data.PILOT_20_IDS, cells=CELLS,
                n_endpoints=int(np.isfinite(panel["rank"]).sum()), n_top4=int(top.sum()),
                coverage=coverage(panel), decomposition=decomposition(panel), tests=tests,
                matched={k: results[k] for k in MATCHED}, ladder=ladder, trajectory=timing,
                trajectory_details=details,
                ray_seconds=_summaries(panel, np.isfinite(panel["rank"]), [r + "/seconds" for r in RAYS]),
                cached_strong_fixed=.6796, notes=NOTES)


NOTES = [
    "Grid coverage excludes degenerate directions. Extended coverage includes base successes. "
    "Strict and loose rates use replay margins in [0, 0.25] and [0, 1]. R2-lastQ covers Q4 only.",
    "Channel summaries compare grid hits and misses. Activation shares use the top 1% by absolute magnitude, "
    "rounded up, in the residual stream and in the MLP output.",
    "Primary and matched tests use all layers with terminal Eff=1. Calibrated scores require strict replay. "
    "The two primary tests use Holm-adjusted exact subject sign flips.",
    "LOSO excludes every copy of the focal subject and refits donor means on each whole-subject draw. "
    "Estimates average informative cells within subject, then subjects. Intervals are percentile 95% CIs.",
    "CAL-Top4 associations are unconditional. Available support uses each method's observed scores. "
    "Common support matches candidates and informative requests across methods for each outcome.",
    "Gen uses T_pmin, Loc uses −I_pmin, and H_emp uses the soft Pmin harmonic mean and separately T_pmin. "
    "The zero-step baseline uses positive key coupling for Gen and H_emp and negative-signed negative "
    "probe coupling for Loc. Static CAL rank has no LOSO variation.",
    "HM uses phase 9 sigmoid margins for the bare edit, mean prefix and paraphrase, and mean retained negatives. "
    "No retained negative gives preservation 1. Pverified never enters HM.",
    "Selection maximizes the indicated score, breaking ties by CAL rank. Any missing candidate score triggers "
    "Strong-Fixed for that request. The cached Pilot-20 reference is 0.6796. Reported values use scan outcomes.",
    "Trajectory steps count completed updates. Early stops carry forward to m5. Detection uses the actual "
    "editor dual until the first crossing or terminal. Timings are in seconds. JSON vectors follow the listed "
    "subject and cell order.",
]


def markdown(report):
    lines = ["# Mechanism Pilot Round 2", "",
             f"{report['n_endpoints']} endpoints and {report['n_top4']} CAL-Top4 candidates. "
             f"{report['draws']} whole-subject bootstrap draws with seed {report['seed']}.", "",
             *["- " + note for note in report["notes"]]]

    def table(title, header):
        lines.extend(["", "## " + title, "", "|" + header + "|", "|---" * (header.count("|") + 1) + "|"])

    def row(*items):
        lines.append("|" + "|".join(item if isinstance(item, str) else str(item) if isinstance(item, int)
                                    else fmt(item) for item in items) + "|")

    table("A · Crossing coverage", "Group|Ray|N|Grid|Strict|Loose|Grid misses|Outside loose|Loose only|≥85%")
    for label, rays in report["coverage"].items():
        for name, item in rays.items():
            if item["n"]:
                row(label, name, item["n"], item["grid_rate"], item["strict_rate"], item["loose_rate"],
                    item["grid_miss"], item["outside_loose"], item["loose_only"], "yes" if item["gate"] else "no")
    table("First crossing at an extended dose", "Group|Ray|" + "|".join(EXTENDED))
    for label, rays in report["coverage"].items():
        for name, item in rays.items():
            if item["n"] and "extended_rescues" in item:
                row(label, name, *item["extended_rescues"].values())
    table("Channel means", "Depth|Group|N|" + "|".join(DIAGNOSTICS))
    for label, groups in report["decomposition"].items():
        for name, item in groups.items():
            if item["n"]:
                row(label, name, item["n"], *(item["diagnostics"][k]["mean"] for k in DIAGNOSTICS))
    table("B · Primary tests", "Test|Verdict|LOSO ρ|95% CI|Concordance|Holm p|Positive cells|Drop 3|Failed gates")
    for name, test in report["tests"].items():
        row(name, test["status"], test["rho"]["estimate"], test["rho"]["ci95"],
            test["concordance"]["estimate"], test["p_holm"], test["positive_cells"],
            test["leave_three_out"], ", ".join(k for k, passed in test["gates"].items() if not passed) or "none")
    table("Matched Gen comparisons", "Contrast|Δρ|95% CI|Δ concordance|95% CI")
    for item in report["matched"].values():
        for pair, diff in item["differences"].items():
            row(pair, *(diff[k][v] for k in ("rho", "concordance") for v in ("estimate", "ci95")))
    table("C · Unconditional CAL-Top4 selection", "Method|Rule|Available|Fallbacks|H_emp|95% CI|Δ fixed|95% CI")
    for name, item in report["ladder"].items():
        for rule, s in item["selection"].items():
            row(name, rule, s["n_available"], s["fallback"], s["H_emp"], s["ci95"], s["delta_SF"], s["delta_ci95"])
    for group in ("available", "common"):
        table(f"CAL-Top4 associations on {group} support", "Method|Outcome|N requests|LOSO ρ|95% CI|Concordance|95% CI")
        for name, item in report["ladder"].items():
            for outcome, s in item.get(group, {}).items():
                row(name, outcome, s["rho"]["n_informative"], s["rho"]["estimate"], s["rho"]["ci95"],
                    s["concordance"]["estimate"], s["concordance"]["ci95"])
    table("Trajectory and ray measurements", "Metric|N|Mean|Median")
    for group in (report["trajectory"]["All"], report["ray_seconds"]):
        for name, s in group.items():
            row(name, s["n"], s["mean"], s["median"])
    return "\n".join(lines) + "\n"


def write_report(report, directory):
    atomic(directory / "round2_report.json", json.dumps(report, allow_nan=False, indent=2) + "\n")
    atomic(directory / "round2_report.md", markdown(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args(argv)
    write_report(analyze(load_panel(), workers=args.workers), runner.OUT)


if __name__ == "__main__":
    main()
