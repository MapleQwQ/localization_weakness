"""Offline selection, followed by paired evaluation on the verified cached scan."""

from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from ..assets import read_json
from ..empirical.analysis import _frame, _native
from ..empirical.config import PHASE7_MODELS, RESULTS_DIR
from ..empirical.journal import merged
from ..empirical.statistics import conditional_swap, holm, paired_test, summary
from ..empirical.studies import METRICS, policies, selected
from ..phase4_utils import atomic_write, save
from .data import OUT, SCAN_SPLIT_SHA, panel
from .portfolio import build
from .runner import balanced


def raw(row, method, layer, variant="all"):
    key = str(layer)
    if method == "M1":
        return np.array(row["M1"][key]["margins"])
    return np.array([p[method][key][variant] for p in row["probes"]])


def masks(row, subset):
    groups = np.array([p["group"] for p in row["probes"]])
    positives = np.isin(groups, ["pos_prefix", "pos_suffix"] if subset == "combined" else [subset])
    return positives, groups == "neg_sibling"


def unified(values, pos, neg, rule):
    q = expit(values)
    gen = q[pos].mean() if pos.any() else np.nan
    loc = q[neg].mean() if neg.any() else np.nan
    if rule == "Gen-only":
        return gen
    if rule == "Loc-only":
        return loc
    terms = np.array([gen, loc, q[0]] if rule == "HM_eff_gen_loc" else [gen, loc])
    return 0.0 if np.any(terms == 0) else len(terms) / np.sum(1 / terms)


def layer_score(row, method, layer, variant, subset, rule):
    pos, neg = masks(row, subset)
    if method == "M4":
        field = {"geom_raw_cos": "cos_raw", "geom_swapped_op": "coeff_other_op"}.get(rule, "coeff_op")
        coeff = raw(row, method, layer, field)
        target = coeff[0] if rule == "geom_centered" else 1.0
        if not pos.any() or not neg.any():
            return np.nan
        return -np.mean((coeff[pos] - target) ** 2) - np.mean(coeff[neg] ** 2)
    return unified(raw(row, method, layer, variant), pos, neg, rule)


def pick(scores, candidates, means=None):
    # Undefined objectives use the same deterministic tie order as equal scores.
    return min(
        candidates,
        key=lambda l: (
            -scores[l] if np.isfinite(scores[l]) else np.inf,
            -means[l] if means is not None else 0,
            l,
        ),
    )


def gated(sf_margins, scores, candidates, means):
    sf = candidates[0]
    accept = bool(len(sf_margins) and np.all(np.asarray(sf_margins) > 0))
    if accept:
        return sf, True
    winner = pick(scores, candidates, means)
    return (winner if scores[winner] > scores[sf] else sf), False


def association(x, y):
    x, y = np.asarray(x), np.asarray(y)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    rho = spearmanr(x, y).statistic if np.unique(x).size > 1 and np.unique(y).size > 1 else None
    return dict(
        n=len(x), spearman=rho, sign_agreement=np.mean(np.sign(x) == np.sign(y)) if len(x) else None
    )


def identification(rows, frame, pf):
    layers = sorted(set(pf["greedy_complementary"]["8"] + pf["top_mean"]["2"]))
    sf = pf["strong_fixed"]
    changes = {k: [] for k in ("M1", "M2", "M3", "M4", "h_score", "gen", "loc")}
    probe_changes = {k: [] for k in ("M1", "M2", "M3")}
    by_probe = {}
    approximations = {
        m: {variant: [] for variant in ("all", "one_pass_all", "subject", "one_pass_subject")}
        for m in ("M2", "M3")
    }
    for i, r in enumerate(rows):
        for l in layers:
            base = np.array([min(p["base_tokens"]) for p in r["probes"]])
            for m in probe_changes:
                probe_changes[m].extend(raw(r, m, l) - base)
            for m, variants in approximations.items():
                for variant, predictions in variants.items():
                    predictions.extend(raw(r, m, l, variant) - base)
            if l == sf:
                continue
            # M4 has no predicted logit margin. Compare its per-probe target-one
            # geometry score to the other methods via signed layer contrasts.
            coeff = raw(r, "M4", l, "coeff_op")
            fixed_coeff = raw(r, "M4", sf, "coeff_op")
            contrasts = {m: raw(r, m, l) - raw(r, m, sf) for m in ("M1", "M2", "M3")}
            for j, probe in enumerate(r["probes"]):
                target = float(probe["group"] != "neg_sibling")
                geometry_gain = (fixed_coeff[j] - target) ** 2 - (coeff[j] - target) ** 2
                group = probe.get("kind", probe["group"])
                if group == "pos_suffix":
                    group += "_matched" if probe["prefix_matched"] else "_unmatched"
                bucket = by_probe.setdefault(group, {k: [] for k in changes})
                bucket["M4"].append(geometry_gain)
                for m, diffs in contrasts.items():
                    bucket[m].append(diffs[j])
                for metric in ("h_score", "gen", "loc"):
                    bucket[metric].append(
                        frame["values"][metric][i, l] - frame["values"][metric][i, sf]
                    )
            for m in ("M1", "M2", "M3", "M4"):
                rule = "geom_target1" if m == "M4" else "HM"
                changes[m].append(
                    layer_score(r, m, l, "all", "combined", rule)
                    - layer_score(r, m, sf, "all", "combined", rule)
                )
            for m in METRICS:
                if m in changes:
                    changes[m].append(frame["values"][m][i, l] - frame["values"][m][i, sf])
    return dict(
        probe_layer_contrasts={
            group: {
                f"{a}/{b}": association(data[a], data[b])
                for a, b in combinations(data, 2)
                if a.startswith("M")
            }
            for group, data in by_probe.items()
        },
        linear_vs_actual={
            m: {v: association(pred, probe_changes["M1"]) for v, pred in variants.items()}
            for m, variants in approximations.items()
        },
        relative_to_strong_fixed={
            f"{a}/{b}": association(changes[a], changes[b])
            for a, b in combinations(changes, 2)
            if a.startswith("M")
        },
        synthetic_margin_change={
            f"{a}/{b}": association(probe_changes[a], probe_changes[b])
            for a, b in combinations(probe_changes, 2)
        },
    )


def hook_report(records):
    diffs = {k: [] for k in ("rounding", "subject_change", "non_subject_change", "all_change")}
    for record in records.values():
        for row in record["layers"].values():
            actual = np.array(row["bf16_actual"])
            diffs["rounding"].extend(np.abs(actual - row["hook_all_tokens"]))
            for mode, key in (
                ("subject_only", "subject_change"),
                ("non_subject", "non_subject_change"),
                ("all_tokens", "all_change"),
            ):
                diffs[key].extend(np.abs(np.subtract(row["hook_" + mode], row["base"])))
    return {k: dict(n=len(v), mean_abs=np.mean(v), max_abs=max(v)) for k, v in diffs.items()}


def analyze_cell(frame, rows, hooks, draws):
    pf = build(frame["cal_h"])
    values, relations = frame["values"], frame["relations"]
    n = len(rows)
    h = values["h_score"]
    groups = {"global": np.zeros(n), "within_relation": relations}
    baseline = policies(frame)
    references = {name: {k: selected(values[k], p) for k in METRICS} for name, p in baseline.items()}
    references["random"] = {k: values[k].mean(1) for k in METRICS}

    @lru_cache(None)
    def inference(picks):
        p = np.array(picks)
        outcomes = {k: selected(values[k], p) for k in METRICS}
        return dict(
            metrics={k: summary(v, draws) for k, v in outcomes.items()},
            comparisons={
                name: {k: paired_test(outcomes[k] - v[k], draws) for k in METRICS}
                for name, v in references.items()
            },
            swaps={
                mode: {k: conditional_swap(values[k], p, g, draws) for k in ("h_score", "loc")}
                for mode, g in groups.items()
            },
        )

    report = dict(
        baselines={
            name: {k: summary(v, draws) for k, v in data.items()} for name, data in references.items()
        },
        case_ids=[r["case_id"] for r in rows],
        portfolio=pf,
        geometry_scores={},
        policies={},
        gates={},
        identification=identification(rows, frame, pf),
        hook_verification=hook_report(hooks),
    )
    report["baseline_swaps"] = {
        name: inference(tuple(p))["swaps"] for name, p in baseline.items() if name != "strong_fixed"
    }
    sets = {f"Greedy-{k}": v for k, v in pf["greedy_complementary"].items()}
    sets.update({"TopMean-2": pf["top_mean"]["2"], "All-L": pf["all_layers"]})
    sf, alt = sets["Greedy-2"]
    alt_gain = h[:, alt] - h[:, sf]
    for method in ("M1", "M2", "M3", "M4"):
        variants = (
            ("all", "subject", "one_pass_all", "one_pass_subject")
            if method in ("M2", "M3")
            else ("all",)
        )
        rules = (
            ("geom_target1", "geom_centered", "geom_raw_cos", "geom_swapped_op")
            if method == "M4"
            else ("HM", "Gen-only", "Loc-only", "HM_eff_gen_loc")
        )
        for var in variants:
            for rule in rules:
                for subset in ("combined", "pos_prefix", "pos_suffix"):
                    available = (
                        pf["all_layers"]
                        if method in ("M3", "M4")
                        else sorted(set(sets["Greedy-8"] + sets["TopMean-2"]))
                    )
                    scores = [
                        {l: layer_score(r, method, l, var, subset, rule) for l in available}
                        for r in rows
                    ]
                    if method == "M4" and subset == "combined":
                        report["geometry_scores"][rule] = scores
                    for set_name, candidates in sets.items():
                        if set_name == "All-L" and method not in ("M3", "M4"):
                            continue
                        means = None if set_name == "All-L" else pf["cal_mean_h"]
                        picks = tuple(pick(s, candidates, means) for s in scores)
                        key = "/".join([method, set_name, var, subset, rule])
                        # Keep full inference for each distinct pick vector only once.
                        entry = report["policies"][key] = dict(
                            picks=picks,
                            defined=sum(any(np.isfinite(s[l]) for l in candidates) for s in scores),
                        )
                        if set_name == "Greedy-2":
                            entry["switch_accuracy"] = {
                                label: dict(
                                    n=int(mask.sum()),
                                    correct=int((np.array(picks)[mask] == winner).sum()),
                                )
                                for label, mask, winner in (
                                    ("alt_wins", alt_gain > 0.05, alt),
                                    ("fixed_wins", alt_gain < -0.05, sf),
                                )
                            }
                        if (
                            method in ("M1", "M3")
                            and set_name.startswith("Greedy")
                            and (var, subset, rule) == ("all", "combined", "HM")
                        ):
                            report["gates"][key] = gate_report(
                                rows, scores, candidates, means, method, h
                            )
    vectors = {}
    for entry in [*report["policies"].values(), *report["gates"].values()]:
        picks = tuple(entry["picks"])
        entry["inference_id"] = vectors.setdefault(picks, str(len(vectors)))
    report["inference"] = {idx: inference(p) for p, idx in vectors.items()}
    # Memoize numeric tests by realized picks, but retain the full prespecified
    # multiplicity, including selectors that happen to make identical decisions.
    family = [
        report["inference"][item["inference_id"]]
        for item in [*report["policies"].values(), *report["gates"].values()]
    ]
    for name in references:
        for k in METRICS:
            holm([v["comparisons"][name][k] for v in family], "p_holm")
    for mode in groups:
        for metric in ("h_score", "loc"):
            holm([v["swaps"][mode][metric] for v in family], "p_holm")
    report["timing"] = {
        k: summary([sum(p[k] for p in r["probes"]) for r in rows], draws)
        for k in ("one_pass_s", "exact_s")
    }
    report["timing"]["one_step_s"] = summary([r["one_step_s"] for r in rows], draws)
    return report


def gate_report(rows, scores, candidates, means, method, h):
    sf = candidates[0]
    picks, costs, edits, reruns = [], [], [], []
    false_accepts = false_alarms = harmful = accepted = 0
    for i, (r, s) in enumerate(zip(rows, scores, strict=True)):
        pos, neg = masks(r, "combined")
        margins = raw(r, method, sf)[pos | neg]
        winner, accept = gated(margins, s, candidates, means)
        opportunity = h[i, candidates].max() > h[i, sf]
        false_accepts += int(accept and opportunity)
        false_alarms += int(not accept and not opportunity)
        harmful += int(h[i, winner] < h[i, sf])
        accepted += int(accept)
        picks.append(winner)
        visits = [sf] if accept else candidates
        costs_i = r["operator_setup_s"]
        if method == "M1":
            for l in visits:
                timing = r["M1"][str(l)]
                costs_i += timing["edit_time_s"] + timing["audit_time_s"]
                if l != visits[-1] or l != winner:
                    costs_i += timing["restore_time_s"]
            # A sequential deployment can keep its final edit if selected.
            rerun = int(winner != visits[-1])
            edits.append(len(visits) + rerun)
            costs_i += rerun * r["M1"][str(winner)]["edit_time_s"]
        else:
            rerun = 0
            edits.append(1)
            costs_i += r["one_step_s"] + sum(p["exact_s"] for p in r["probes"])
            costs_i += r["M1"][str(winner)]["edit_time_s"]
        reruns.append(rerun)
        costs.append(costs_i)
    return dict(
        picks=picks,
        accepted=accepted,
        false_accepts=false_accepts,
        false_alarms=false_alarms,
        harmful_switches=harmful,
        reruns=sum(reruns),
        mean_edits=np.mean(edits),
        estimated_cost_mean_s=np.mean(costs),
        estimated_cost_p95_s=np.percentile(costs, 95),
    )


def analyze(tag=None, editor=None, draws=10000):
    panels = {s: panel(s) for s in ("calibration", "empirical")}
    for model in [tag] if tag else PHASE7_MODELS:
        for name in [editor] if editor else ("rome", "alphaedit"):
            frame = _frame(RESULTS_DIR, model, name, panels, PHASE7_MODELS[model].depth, SCAN_SPLIT_SHA)
            score_id = read_json(OUT / f"score_{model}_{name}_empirical.identity.json")
            hook_id = read_json(OUT / f"hook-verify_{model}_{name}_empirical.identity.json")
            if score_id != hook_id or score_id["portfolio"] != build(frame["cal_h"]):
                raise ValueError("Hook, score or calibration identities differ")
            rows = merged(OUT, f"score_{model}_{name}_empirical", ("case_id",))
            hooks = merged(OUT, f"hook-verify_{model}_{name}_empirical", ("case_id",))
            if set(rows) != {(i,) for i in frame["ids"]} or set(hooks) != {
                (r["id"],) for r in balanced(panels["empirical"])
            }:
                raise ValueError("Incomplete score or hook panel")
            report = analyze_cell(frame, [rows[i,] for i in frame["ids"]], hooks, draws)
            report.update(
                draws=draws,
                model=model,
                editor=name,
                seed=42,
                identity=score_id,
                gate_error_definition="An opportunity exists if any candidate improves cached H over Strong-Fixed.",
                timing_definition="M3 shares its per-token VJP with M2. Times exclude M2 contractions. One-pass time ends after the worst base token.",
                holm_family="All prespecified selectors and gates in this cell, separately per reference and metric or swap stratum and metric.",
            )
            save(OUT / f"report_{model}_{name}.json", _native(report))
            lines = [
                f"# {model} / {name}",
                "",
                "| Policy | Eff | Gen | Loc | KR | H |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            table = dict(report["baselines"])
            for key, item in report["policies"].items():
                if key.endswith(("/all/combined/HM", "/all/combined/geom_target1")):
                    table[key] = report["inference"][item["inference_id"]]["metrics"]
            for label, metrics in table.items():
                lines.append(
                    "| " + " | ".join([label, *[f"{metrics[k]['mean']:.3f}" for k in METRICS]]) + " |"
                )
            rounding = report["hook_verification"]["rounding"]["max_abs"]
            lines += [
                "",
                f"Maximum actual-edit versus all-token hook margin difference: {rounding:.5g}.",
                "",
                "| Gate | Accepts | False accepts | False alarms | Harmful switches | Mean edits | Mean / P95 seconds |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for key, g in report["gates"].items():
                lines.append(
                    f"| {key} | {g['accepted']} | {g['false_accepts']} | {g['false_alarms']} | "
                    f"{g['harmful_switches']} | {g['mean_edits']:.2f} | "
                    f"{g['estimated_cost_mean_s']:.2f} / {g['estimated_cost_p95_s']:.2f} |"
                )
            lines += [
                "",
                "Undefined probe objectives fall back to calibration order, or lowest index for All-L.",
                "Gate costs estimate sequential deployment from measured stage times.",
                "The JSON report includes confidence intervals, paired tests, permutations and ablations.",
            ]
            atomic_write(OUT / f"report_{model}_{name}.md", lambda f: f.write(("\n".join(lines) + "\n").encode()))
