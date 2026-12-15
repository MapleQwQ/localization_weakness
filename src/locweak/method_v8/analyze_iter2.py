"""Offline matched inference on frozen development requests."""

from collections import Counter

import numpy as np
from ..assets import read_json
from ..empirical.analysis import _frame, _native
from ..empirical.config import PHASE7_MODELS, RESULTS_DIR
from ..empirical.journal import merged
from ..empirical.statistics import (
    conditional_swap,
    paired_test,
    row_rho,
    summary,
)
from ..empirical.studies import METRICS, policies, selected
from ..phase4_utils import atomic_write, fingerprint, save
from .data import SCAN_SPLIT_SHA, SelectorInput, guard, panel
from .iter2_runner import BANKS, RESULTS, old_cache
from .oprank import pick, projections, scores
from .portfolio import build
from .probes import norm

PRIMARY = ["OpRank-AllL", "OpRank-Top2"]
ENDPOINTS = ("h_score", "loc")
REFERENCES = ("strong_fixed", "ct", "wilke", "fidal", "lga")
TIMES = ("sibling_gen_s", "operator_dual_s", "probe_forward_s", "total_warm_s")


def overlap(tag, split):
    guard(split)
    rows = panel(split)
    records = read_json(BANKS / f"siblings_{tag}_{split}.json")["records"]
    labels = [(r["id"], text, norm(text)) for r in rows for text, _ in r["locality"]]
    matches = []
    for r in rows:
        for s in records[r["id"]]["accepted"]:
            text = norm(s["prompt"])
            for other, label, normalized in labels:
                if f" {text} " in f" {normalized} " or f" {normalized} " in f" {text} ":
                    matches.append(
                        dict(
                            case_id=r["id"],
                            evaluator_id=other,
                            sibling=s["prompt"],
                            locality=label,
                            exact=text == normalized,
                        )
                    )
    save(RESULTS / f"overlap_{tag}_{split}.json", matches)
    return matches


def coverage(records, matches):
    counts = np.array([len(r["accepted"]) for r in records])
    return dict(
        raw_proposals=sum(len(r["raw_proposals"]) for r in records),
        rejected=dict(Counter(x["reason"] for r in records for x in r["rejected"])),
        n=len(counts),
        ge1=int(sum(counts >= 1)),
        ge2=int(sum(counts >= 2)),
        eq4=int(sum(counts == 4)),
        coverage_pct=100 * np.mean(counts >= 1),
        total_accepted=counts.sum(),
        exact_pairs=sum(m["exact"] for m in matches),
        substring_only_pairs=sum(not m["exact"] for m in matches),
    )


def block_summary(cell_by_request, draws):
    """A draw of one ID carries that ID's outcomes in every cell."""
    a = np.asarray(cell_by_request)
    if a.ndim != 2:
        raise ValueError("Expected aligned cell by request matrix")
    return summary(a.mean(0), draws)


def inference(outcomes, donors, relations, draws):
    # Each donor matrix column is the pick made by one donor ID. This
    # representation permits exactly the same permutations across model depths.
    out = {}
    for name, metrics in outcomes.items():
        comparisons = {
            ref: {
                k: paired_test(metrics[k] - outcomes[ref][k], draws)
                for k in (ENDPOINTS if ref == "strong_fixed" else ("h_score",))
            }
            for ref in REFERENCES
        }
        out[name] = dict(
            metrics={k: summary(v, draws) for k, v in metrics.items()},
            comparisons=comparisons,
            swaps={
                mode: {
                    k: conditional_swap(
                        donors[name][k], np.arange(len(relations)), groups, draws
                    )
                    for k in ENDPOINTS
                }
                for mode, groups in (
                    ("global", np.zeros(len(relations))),
                    ("within_relation", relations),
                )
            },
        )
        if name in PRIMARY:
            out[name]["new_minus_old"] = {
                k: paired_test(metrics[k] - outcomes[name + " (old)"][k], draws)
                for k in ENDPOINTS
            }
    return out


def selections(rows, old_rows, pf):
    depth = len(pf["all_layers"])
    picks, spill = {}, {"old": [], "new": []}
    orders = {
        "AllL": None,
        "Top2": pf["top_mean"]["2"],
        "Top4": pf["top_mean"]["4"],
        "Greedy2": pf["greedy_complementary"]["2"],
    }
    for new, old in zip(rows, old_rows, strict=True):
        for bank, row in (("old", old), ("new", new)):
            for field, variant in (
                ("coeff_op", "OpRank"),
                ("coeff_other_op", "Swapped-Operator"),
                ("cos_raw", "Raw-Cosine"),
            ):
                if bank == "old" and variant != "OpRank":
                    continue
                c = projections(row["probes"], "pos_prefix", field, depth)
                b = projections(row["probes"], "neg_sibling", field, depth)
                configs = [(variant, scores(c, b))]
                if variant == "OpRank":
                    spill[bank].append(
                        -np.abs(b).mean(0) if len(b) else np.full(depth, np.nan)
                    )
                    if bank == "new":
                        configs += [
                            (v, scores(c, b, v))
                            for v in ("Transfer-Only", "Spillover-Only")
                        ]
                        configs += [(f"K={k}", scores(c, b[:k])) for k in range(1, 5)]
                for label, vector in configs:
                    for regime, order in orders.items():
                        if regime not in ("Top2", "AllL") and (
                            label != "OpRank" or bank == "old"
                        ):
                            continue
                        name = f"{label}-{regime}" + (" (old)" if bank == "old" else "")
                        picks.setdefault(name, []).append(pick(vector, order))
    return {k: np.array(v) for k, v in picks.items()}, {
        k: np.array(v) for k, v in spill.items()
    }


def residual(a):
    # Anchor before centering to keep constant columns exactly zero.
    centered = a.copy()
    for j in range(a.shape[1]):
        finite = np.isfinite(a[:, j])
        if finite.any():
            v = a[finite, j] - a[finite, j][0]
            centered[finite, j] = v - v.mean()
    return centered


def breakdown(values, outcomes, spill, draws):
    old = np.isfinite(spill["old"]).all(1)
    new = np.isfinite(spill["new"]).all(1)
    signals = {
        **spill,
        "global_kl": values["kl_global"],
        "negative_global_kl": -values["kl_global"],
    }
    rho = {
        name: {k: row_rho(residual(x), residual(values[k])) for k in ENDPOINTS}
        for name, x in signals.items()
    }
    result = {}
    for group, mask in (
        ("old_covered", old),
        ("newly_covered", new & ~old),
        ("all_50", np.ones_like(old)),
    ):
        result[group] = dict(
            n=int(mask.sum()),
            performance={
                name: {k: summary(v[mask], draws) for k, v in metrics.items()}
                for name, metrics in outcomes.items()
                if name in PRIMARY or name.endswith("(old)") or name == "strong_fixed"
            },
            residualized_spearman={
                name: {k: summary(v[mask], draws) for k, v in corr.items()}
                for name, corr in rho.items()
            },
        )
    return result


def timing(a):
    return dict(mean=float(np.mean(a)), p95=float(np.percentile(a, 95)))


def analyze(draws=10000):
    panels = {s: panel(s) for s in ("empirical", "calibration")}
    cases = [SelectorInput.strip(r) for r in panels["empirical"]]
    ids = [r.id for r in cases]
    report = dict(primary=PRIMARY, draws=draws, seed=42, ids=ids, coverage={}, cells={})
    all_outcomes, all_donors = [], []
    for tag, spec in PHASE7_MODELS.items():
        bank = read_json(BANKS / f"siblings_{tag}_empirical.json")
        report.setdefault("generation_devices", {})[tag] = bank["identity"]["devices"]
        report["coverage"][tag] = coverage(
            bank["records"].values(), overlap(tag, "empirical")
        )
        for editor in ("rome", "alphaedit"):
            stem = f"oprank_{tag}_{editor}_empirical"
            desc = read_json(RESULTS / (stem + ".identity.json"))
            old_desc, old = old_cache(tag, editor, bank["identity"]["model"], cases)
            frame = _frame(RESULTS_DIR, tag, editor, panels, spec.depth, SCAN_SPLIT_SHA)
            pf = build(frame["cal_h"])
            rows = merged(RESULTS, stem, ("case_id",))
            if (
                desc["old"] != fingerprint(old_desc)
                or desc["bank"] != fingerprint(bank)
                or pf != old_desc["portfolio"]
                or frame["ids"] != ids
                or set(rows) != set(old)
            ):
                raise ValueError("Misaligned score panel or calibration portfolio")
            ordered = [rows[i,] for i in ids]
            picks, spill = selections(ordered, [old[i,] for i in ids], pf)
            picks.update(policies(frame))
            values, relations = frame["values"], frame["relations"]
            outcomes = {
                name: {k: selected(values[k], p) for k in METRICS}
                for name, p in picks.items()
            }
            outcomes["random"] = {k: values[k].mean(1) for k in METRICS}
            donors = {
                name: {k: values[k][:, p] for k in ENDPOINTS}
                for name, p in picks.items()
            }
            donors["random"] = {
                k: np.tile(outcomes["random"][k][:, None], (1, len(ids)))
                for k in ENDPOINTS
            }
            scans = merged(
                RESULTS_DIR / "scans", f"{tag}_{editor}_empirical", ("case_id", "layer")
            )
            times = {k: timing([r[k] for r in ordered]) for k in TIMES}
            times["single_edit_s"] = timing(
                [
                    scans[i, layer]["edit_time_s"]
                    for i, layer in zip(ids, picks["OpRank-AllL"])
                ]
            )
            times["iter1_disk_backed_operator_s"] = timing(
                [old[i,]["operator_setup_s"] for i in ids]
            )
            times["factor_preload_s"] = timing([r["preload_s"] for r in ordered])
            report["cells"][tag + "/" + editor] = dict(
                policies=inference(outcomes, donors, relations, draws),
                diagnostics=breakdown(values, outcomes, spill, draws),
                timing=times,
                identity=desc,
                max_prefix_error=max(r["prefix_max_error"] for r in ordered),
            )
            all_outcomes.append(outcomes)
            all_donors.append(donors)

    def across(cells):
        return {
            name: {
                k: np.mean([cell[name][k] for cell in cells], axis=0) for k in metrics
            }
            for name, metrics in cells[0].items()
        }

    report["macro"] = inference(
        across(all_outcomes), across(all_donors), relations, draws
    )
    for name, entry in report["macro"].items():
        entry["joint_delta_vs_strong_fixed"] = {
            k: block_summary(
                [c[name][k] - c["strong_fixed"][k] for c in all_outcomes], draws
            )
            for k in ENDPOINTS
        }
    report = _native(report)
    save(RESULTS / "report_iter2.json", report)
    write_markdown(report)


def write_markdown(report):
    lines = [
        "# Iteration 2",
        "",
        "Frozen primary regimes are OpRank-AllL and OpRank-Top2.",
        "Macro inference resamples shared empirical IDs across all six cells.",
        "Random integrates over uniform layer choices. Its expected matching contrast is zero.",
        "Residual correlations center each layer across available requests before computing within-request Spearman.",
        "Warm totals add synchronized generation and selection intervals. See generation_devices and each score identity for GPU counts. Factor preload measures process-start loading and may benefit from the OS page cache. Single-edit latency uses the Phase 7 edit at the AllL pick for each request.",
        "",
        "## Coverage",
        "",
    ]
    lines.extend(
        [
            "|Model|Proposed|Accepted|≥1|≥2|4|Coverage|Exact overlap pairs|Substring-only pairs|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tag, f in report["coverage"].items():
        lines.append(
            f"|{tag}|{f['raw_proposals']}|{f['total_accepted']}|{f['ge1']}|{f['ge2']}|{f['eq4']}|{f['coverage_pct']:.0f}%|{f['exact_pairs']}|{f['substring_only_pairs']}|"
        )
    reasons = sorted({r for f in report["coverage"].values() for r in f["rejected"]})
    lines.extend(
        ["", "|Model|" + "|".join(reasons) + "|", "|---|" + "---:|" * len(reasons)]
    )
    for tag, f in report["coverage"].items():
        lines.append(
            "|"
            + "|".join([tag, *[str(f["rejected"].get(r, 0)) for r in reasons]])
            + "|"
        )
    groups = [("Six-cell macro", report["macro"])] + [
        (k, v["policies"]) for k, v in report["cells"].items()
    ]

    def estimate(row, key="mean"):
        if row[key] is None:
            return "undefined"
        lo, hi = row["ci95"]
        return f"{row[key]:.4f} [{lo:.4f}, {hi:.4f}] (p={row['p']:.4g})"

    lines.extend(
        [
            "",
            "## New versus old sibling banks",
            "",
            "|Cell|Regime|Old H|New H|Paired ΔH [95% CI]|Paired ΔLoc [95% CI]|",
            "|---|---|---:|---:|---|---|",
        ]
    )
    for label, entries in groups:
        for name in PRIMARY:
            new = entries[name]
            old = entries[name + " (old)"]
            delta = new["new_minus_old"]
            lines.append(
                f"|{label}|{name}|{old['metrics']['h_score']['mean']:.4f}|{new['metrics']['h_score']['mean']:.4f}|{estimate(delta['h_score'])}|{estimate(delta['loc'])}|"
            )

    for label, policies_ in groups:
        lines.extend(
            [
                "",
                f"## {label}",
                "",
                "|Policy|Eff|Gen|Loc|KR|H|ΔH vs Strong-Fixed|ΔLoc vs Strong-Fixed|",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, entry in policies_.items():
            m = entry["metrics"]
            lines.append(
                "|"
                + "|".join(
                    [
                        name,
                        *[
                            f"{m[k]['mean']:.4f}"
                            if m[k]["mean"] is not None
                            else "undefined"
                            for k in METRICS
                        ],
                        *[
                            estimate(entry["comparisons"]["strong_fixed"][k])
                            for k in ENDPOINTS
                        ],
                    ]
                )
                + "|"
            )
        lines.extend(
            [
                "",
                "|Policy|ΔH vs CT|ΔH vs WilKE|ΔH vs FiDAL|ΔH vs LGA|Global swap H|Global swap Loc|Within-relation swap H|Within-relation swap Loc|",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for name, entry in policies_.items():
            lines.append(
                "|"
                + "|".join(
                    [
                        name,
                        *[
                            estimate(entry["comparisons"][r]["h_score"])
                            for r in REFERENCES[1:]
                        ],
                        *[
                            estimate(group[k], "delta_match")
                            for group in entry["swaps"].values()
                            for k in ENDPOINTS
                        ],
                    ]
                )
                + "|"
            )
        if label in report["cells"]:
            cell = report["cells"][label]
            lines.extend(["", "|Timing (s)|Mean|P95|", "|---|---:|---:|"])
            for k, v in cell["timing"].items():
                lines.append(f"|{k}|{v['mean']:.3f}|{v['p95']:.3f}|")
            for group, diag in cell["diagnostics"].items():
                lines.extend(
                    [
                        "",
                        f"### {group} ({diag['n']} requests)",
                        "",
                        "|Policy|Eff|Gen|Loc|KR|H|",
                        "|---|---:|---:|---:|---:|---:|",
                    ]
                )
                for name, metrics in diag["performance"].items():
                    lines.append(
                        "|"
                        + "|".join([name, *[str(metrics[k]["mean"]) for k in METRICS]])
                        + "|"
                    )
                lines.extend(
                    [
                        "",
                        "|Signal|Residual ρ(H), n|Residual ρ(Loc), n|",
                        "|---|---|---|",
                    ]
                )
                for name, metrics in diag["residualized_spearman"].items():
                    lines.append(
                        "|"
                        + "|".join(
                            [
                                name,
                                *[
                                    f"{metrics[k]['mean']}, {metrics[k]['n']}"
                                    for k in ENDPOINTS
                                ],
                            ]
                        )
                        + "|"
                    )
    atomic_write(
        RESULTS / "report_iter2.md",
        lambda f: f.write(("\n".join(lines) + "\n").encode()),
    )
