"""Paired empirical-panel factorial analysis and precommitted freeze decision."""

from itertools import product

import numpy as np

from ..assets import read_json
from ..empirical.analysis import _load_scans, _native
from ..empirical.config import PHASE7_MODELS, RESULTS_DIR
from ..empirical.journal import merged
from ..empirical.statistics import bootstrap_indices, conditional_swap, row_rho, summary
from ..empirical.studies import METRICS, best, selected
from ..phase4_utils import atomic_write, fingerprint, save
from .analyze_iter2 import ENDPOINTS, REFERENCES, coverage, residual, timing
from .data import OUT, SCAN_SPLIT_SHA, panel
from .iter3_runner import BANKS, RESULTS
from .oprank import pick, projections, scores
from .probes import norm
from .siblings_v3 import select

BANK_NAMES = ("category", "cotarget")
ORDERS = ("gen", "logp")
CANDIDATE = "cotarget/logp/K=2"
REFERENCE = "category/gen/K=2"
TIMES = (
    "sibling_gen_s",
    "rerank_forward_s",
    "operator_dual_s",
    "probe_forward_s",
    "total_warm_s",
)


def freeze(counts, rho, delta, all_h, top_h):
    checks = {
        "coverage": set(counts) == set(PHASE7_MODELS)
        and all(45 <= n <= 50 for n in counts.values()),
        "residual_loc": rho >= 0.15 and delta > 0,
        "macro_h": all_h >= 0.5989 and top_h >= 0.6165,
    }
    return {
        "counts": counts,
        "rho_loc": rho,
        "paired_gain": delta,
        "all_h": all_h,
        "top_h": top_h,
        "criteria": {k: "PASS" if v else "FAIL" for k, v in checks.items()},
        "verdict": "PROMOTE cotarget/logp/K=2"
        if all(checks.values())
        else "FALLBACK TO iter2 primary (category/gen/K=4)",
    }


def overlap(tag):
    rows = panel("empirical")
    records = read_json(BANKS / f"siblings_{tag}_empirical.json")["records"]
    labels = [(r["id"], p, norm(p)) for r in rows for p, _ in r["locality"]]
    matches = {b: [] for b in BANK_NAMES}
    for i, record in records.items():
        for b in BANK_NAMES:
            for c in record[b]["accepted"]:
                text = norm(c["prompt"])
                for j, p, label in labels:
                    if f" {text} " in f" {label} " or f" {label} " in f" {text} ":
                        matches[b].append(
                            {
                                "case_id": i,
                                "evaluator_id": j,
                                "sibling": c["prompt"],
                                "locality": p,
                                "exact": text == label,
                            }
                        )
    save(RESULTS / f"overlap_iter3_{tag}_empirical.json", matches)
    return matches


def factorial(row, record, portfolio):
    depth = len(portfolio["all_layers"])
    picks, signals = {}, {}
    configs = [*product(BANK_NAMES, ORDERS, (2, 3)), ("category", "gen", 4)]
    for bank, order, k in configs:
        label = f"{bank}/{order}/K={k}"
        by_prompt = {c["prompt"]: c for c in row[bank]}
        chosen = [
            by_prompt[c["prompt"]] for c in select(record[bank]["accepted"], order, k)
        ]
        variants = [("OpRank", "coeff_op")]
        if label == CANDIDATE:
            variants.extend(
                [
                    ("Transfer-Only", "coeff_op"),
                    ("Spillover-Only", "coeff_op"),
                    ("Swapped-Operator", "coeff_other_op"),
                    ("Raw-Cosine", "cos_raw"),
                ]
            )
        for variant, field in variants:
            c = projections(row["prefixes"], "pos_prefix", field, depth)
            b = projections(chosen, "neg_sibling", field, depth)
            if k == 2 and variant == "OpRank":
                signals[label] = (
                    -np.abs(b).mean(0) if len(b) else np.full(depth, np.nan)
                )
            vector = scores(
                c,
                b,
                variant if variant in ("Transfer-Only", "Spillover-Only") else "OpRank",
            )
            for regime, allowed in (
                ("AllL", None),
                ("Top2", portfolio["top_mean"]["2"]),
            ):
                picks[f"{label} {variant}-{regime}"] = pick(vector, allowed)
    return picks, signals


def infer(outcomes, donors, relations, draws):
    result = {}
    for name, metrics in outcomes.items():
        result[name] = {
            "metrics": {k: summary(v, draws) for k, v in metrics.items()},
            "differences": {
                ref: {
                    k: summary(metrics[k] - outcomes[ref][k], draws) for k in ENDPOINTS
                }
                for ref in REFERENCES
            },
            "swaps": {
                g: {
                    k: conditional_swap(
                        donors[name][k], np.arange(len(relations)), groups, draws
                    )
                    for k in ENDPOINTS
                }
                for g, groups in (
                    ("global", np.zeros(len(relations))),
                    ("within_relation", relations),
                )
            },
        }
    return result


def correlations(signals, values):
    signals = {**signals, "-GlobalKL": -values["kl_global"]}
    mask = np.logical_and.reduce(
        [
            np.isfinite(v).all(1)
            for v in (*signals.values(), *(values[k] for k in ENDPOINTS))
        ]
    )
    rho = {name: {} for name in signals}
    for k in ENDPOINTS:
        y = residual(values[k][mask])
        for name, x in signals.items():
            v = np.full(len(mask), np.nan)
            v[mask] = row_rho(residual(x[mask]), y)
            rho[name][k] = v
        complete = np.logical_and.reduce([np.isfinite(r[k]) for r in rho.values()])
        for r in rho.values():
            r[k][~complete] = np.nan
    return rho, mask


def rho_summary(cells, draws):
    # Equal cell weights, with one shared draw of request IDs across cells.
    def estimate(a):
        a = np.array(a)
        sample = a[:, bootstrap_indices(a.shape[1], draws)]
        boot = np.nanmean(sample, axis=2).mean(0)
        return {
            "mean": np.nanmean(a, axis=1).mean(),
            "ci95": np.nanquantile(boot, [0.025, 0.975]).tolist(),
            "n_by_cell": np.isfinite(a).sum(1).tolist(),
        }

    return {
        name: {
            k: dict(
                **estimate([c[name][k] for c in cells]),
                candidate_minus_signal=estimate(
                    [c[CANDIDATE][k] - c[name][k] for c in cells]
                ),
            )
            for k in ENDPOINTS
        }
        for name in cells[0]
    }


def analyze(draws=10000):
    cases = panel("empirical")
    ids = [r["id"] for r in cases]
    if len(set(ids)) != 50:
        raise ValueError("Expected 50 distinct empirical IDs")
    relations = np.array([r["metadata"]["relation_id"] for r in cases])
    report = {"ids": ids, "draws": draws, "seed": 42, "coverage": {}, "cells": {}}
    outcomes_all, donors_all, rhos = [], [], []
    for tag, spec in PHASE7_MODELS.items():
        bank = read_json(BANKS / f"siblings_{tag}_empirical.json")
        records = bank["records"]
        report.setdefault("selected_subjects", {})[tag] = {
            i: {
                f"{bank}/{order}/K={k}": [
                    c["subject"] for c in select(records[i][bank]["accepted"], order, k)
                ]
                for bank, order, k in product(BANK_NAMES, ORDERS, (2, 3))
            }
            for i in ids
        }
        matches = overlap(tag)
        report["coverage"][tag] = {
            b: coverage([records[i][b] for i in ids], matches[b]) for b in BANK_NAMES
        }
        for editor in ("rome", "alphaedit"):
            cell = tag + "/" + editor
            stem = f"oprank_{tag}_{editor}_empirical"
            desc = read_json(RESULTS / (stem + ".identity.json"))
            old = read_json(OUT / f"score_{tag}_{editor}_empirical.identity.json")
            rows = merged(RESULTS, stem, ("case_id",))
            if (
                set(rows) != {(i,) for i in ids}
                or desc["bank"] != fingerprint(bank)
                or desc["old"] != fingerprint(old)
            ):
                raise ValueError("Inconsistent score journal")
            pf = old["portfolio"]
            picks, signals = {}, {}
            for i in ids:
                p, s = factorial(rows[i,], records[i], pf)
                if [
                    p[CANDIDATE + " OpRank-" + regime] for regime in ("AllL", "Top2")
                ] != rows[i,]["warm_picks"]:
                    raise ValueError("Warm selection disagreement")
                for dest, src in ((picks, p), (signals, s)):
                    for key, v in src.items():
                        dest.setdefault(key, []).append(v)
            directory = RESULTS_DIR / "scans"
            scan_stem = f"{tag}_{editor}_empirical"
            values, identity = _load_scans(
                directory, scan_stem, cases, spec.depth, SCAN_SPLIT_SHA
            )
            picks["oracle"] = best(values["h_score"])
            picks["strong_fixed"] = np.full(len(ids), pf["strong_fixed"])
            for ref in REFERENCES[1:]:
                loc = RESULTS_DIR / "locators"
                name = f"{tag}_empirical_{ref}"
                descriptor = read_json(loc / (name + ".identity.json"))
                refrows = merged(loc, name, ("case_id",))
                if (
                    descriptor["model"] != identity["model"]
                    or descriptor["splits_sha256"] != SCAN_SPLIT_SHA
                    or set(refrows) != set(rows)
                ):
                    raise ValueError("Locator mismatch")
                picks[ref] = [refrows[i,]["layer"] for i in ids]
            picks = {name: np.asarray(p) for name, p in picks.items()}
            if any(np.any((p < 0) | (p >= spec.depth)) for p in picks.values()):
                raise ValueError("Invalid pick")
            outcomes = {
                n: {k: selected(values[k], p) for k in METRICS}
                for n, p in picks.items()
            }
            donors = {
                n: {k: values[k][:, p] for k in ENDPOINTS} for n, p in picks.items()
            }
            outcomes["random"] = {k: values[k].mean(1) for k in METRICS}
            donors["random"] = {
                k: np.tile(outcomes["random"][k][:, None], (1, len(ids)))
                for k in ENDPOINTS
            }
            rho, mask = correlations(
                {k: np.stack(v) for k, v in signals.items()}, values
            )
            scans = merged(directory, scan_stem, ("case_id", "layer"))
            times = {k: timing([rows[i,][k] for i in ids]) for k in TIMES}
            times["single_edit_s"] = timing(
                [
                    scans[i, l]["edit_time_s"]
                    for i, l in zip(ids, picks[CANDIDATE + " OpRank-AllL"])
                ]
            )
            report["cells"][cell] = {
                "policies": infer(outcomes, donors, relations, draws),
                "residual_rho": rho_summary([rho], draws),
                "common_covered_ids": np.array(ids)[mask].tolist(),
                "timing": times,
                "identity": desc,
                "max_prefix_error": max(r["prefix_max_error"] for r in rows.values()),
            }
            outcomes_all.append(outcomes)
            donors_all.append(donors)
            rhos.append(rho)

    def across(cells):
        return {
            name: {k: np.mean([c[name][k] for c in cells], axis=0) for k in metrics}
            for name, metrics in cells[0].items()
        }

    macro = report["macro"] = infer(
        across(outcomes_all), across(donors_all), relations, draws
    )
    rho = report["macro_residual_rho"] = rho_summary(rhos, draws)
    report["freeze"] = freeze(
        {t: c["cotarget"]["ge1"] for t, c in report["coverage"].items()},
        rho[CANDIDATE]["loc"]["mean"],
        rho[REFERENCE]["loc"]["candidate_minus_signal"]["mean"],
        *(
            macro[CANDIDATE + " OpRank-" + r]["metrics"]["h_score"]["mean"]
            for r in ("AllL", "Top2")
        ),
    )
    report = _native(report)
    save(RESULTS / "report_iter3.json", report)
    markdown(report)
    print(report["freeze"])


def markdown(report):
    f = report["freeze"]
    lines = [
        "# Iteration 3 empirical freeze check",
        "",
        f"**{f['verdict']}**",
        "",
        f"1. **{f['criteria']['coverage']}**. At least 45/50 covered on every model. Counts are {f['counts']}.",
        f"2. **{f['criteria']['residual_loc']}**. Common-ID mean residual ρ(Loc) is {f['rho_loc']:.4f} (minimum 0.15), with paired gain {f['paired_gain']:+.4f} (must be positive).",
        f"3. **{f['criteria']['macro_h']}**. Macro H is {f['all_h']:.4f} for AllL (minimum 0.5989) and {f['top_h']:.4f} for Top2 (minimum 0.6165).",
        "",
        "## Structural coverage and post-hoc locality overlap",
        "",
    ]

    def table(headers, rows):
        lines.extend(["|" + "|".join(headers) + "|", "|" + "---|" * len(headers)])
        lines.extend("|" + "|".join(map(str, row)) + "|" for row in rows)
        lines.append("")

    table(
        [
            "Model",
            "Bank",
            "Proposed",
            "Accepted",
            "≥1 / 50",
            "≥2 / 50",
            "Exact pairs",
            "Substring only",
            "Rejections",
        ],
        [
            [
                t,
                b,
                c["raw_proposals"],
                c["total_accepted"],
                c["ge1"],
                c["ge2"],
                c["exact_pairs"],
                c["substring_only_pairs"],
                c["rejected"],
            ]
            for t, banks in report["coverage"].items()
            for b, c in banks.items()
        ],
    )
    lines.extend(
        [
            "K=2 is the frozen comparison. K=3 measures sensitivity. Category/gen/K=4 reproduces the Iteration 2 primary.",
            "Intervals use 10,000 request-block bootstrap draws with seed 42. Macro performance gives each cell equal weight and resamples aligned IDs together.",
            "Warm measurements include co-target generation, likelihood scoring, operator construction and the selected pair’s forward pass. Single-edit times come from the saved scan at each request’s AllL pick.",
            "",
        ]
    )

    def fmt(v, key="mean"):
        return (
            "undefined"
            if v[key] is None
            else f"{v[key]:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]"
        )

    lines.extend(["## Six-cell factorial at K=2", ""])
    factorial_rows = []
    for bank, order in product(BANK_NAMES, ORDERS):
        label = f"{bank}/{order}/K=2"
        metrics = [
            report["macro"][f"{label} OpRank-{regime}"]["metrics"]
            for regime in ("AllL", "Top2")
        ]
        factorial_rows.append(
            [
                bank,
                order,
                *[fmt(m[k]) for m in metrics for k in ENDPOINTS],
                fmt(report["macro_residual_rho"][label]["loc"]),
            ]
        )
    table(
        [
            "Bank",
            "Order",
            "AllL H",
            "AllL Loc",
            "Top2 H",
            "Top2 Loc",
            "Residual ρ(Loc)",
        ],
        factorial_rows,
    )
    lines.extend(["## Warm timing in seconds (mean / P95)", ""])
    timing_keys = (*TIMES, "single_edit_s")
    table(
        ["Cell", *timing_keys],
        [
            [
                cell,
                *[
                    f"{v['timing'][k]['mean']:.3f} / {v['timing'][k]['p95']:.3f}"
                    for k in timing_keys
                ],
            ]
            for cell, v in report["cells"].items()
        ],
    )
    groups = {
        "Six-cell macro": {
            "policies": report["macro"],
            "residual_rho": report["macro_residual_rho"],
        },
        **report["cells"],
    }
    for name, cell in groups.items():
        lines.extend([f"## {name}", ""])
        policies = cell["policies"]
        table(
            ["Policy", "Eff", "Gen", "Loc", "KR", "H"],
            [
                [p, *[fmt(v["metrics"][k]) for k in METRICS]]
                for p, v in policies.items()
            ],
        )
        for k in ENDPOINTS:
            table(
                [
                    "Policy",
                    *[f"Δ {k} vs {r}" for r in REFERENCES],
                    "Global swap",
                    "Within-relation swap",
                ],
                [
                    [
                        p,
                        *[fmt(v["differences"][r][k]) for r in REFERENCES],
                        *[
                            fmt(v["swaps"][mode][k], "delta_match")
                            for mode in ("global", "within_relation")
                        ],
                    ]
                    for p, v in policies.items()
                ],
            )
        lines.extend(
            [
                "Layer means use the same common covered requests for every signal and endpoint. Within-request Spearman correlations use negative mean absolute sibling coefficients or −GlobalKL. Undefined correlations are excluded pairwise across all signals.",
                "",
            ]
        )
        table(
            [
                "Signal",
                "Residual ρ(H)",
                "Residual ρ(Loc)",
                "Candidate − signal ρ(H)",
                "Candidate − signal ρ(Loc)",
            ],
            [
                [
                    p,
                    *[fmt(v[k]) for k in ENDPOINTS],
                    *[fmt(v[k]["candidate_minus_signal"]) for k in ENDPOINTS],
                ]
                for p, v in cell["residual_rho"].items()
            ],
        )
    lines.extend(["## Run files", ""])
    for directory in (BANKS, RESULTS):
        lines.extend([f"### {directory.relative_to(OUT.parents[2])}", ""])
        filenames = {f.name for f in directory.iterdir() if f.is_file()}
        if directory == RESULTS:
            filenames.add("report_iter3.md")
        lines.extend(f"- `{filename}`" for filename in sorted(filenames))
        lines.append("")
    atomic_write(
        RESULTS / "report_iter3.md",
        lambda stream: stream.write(("\n".join(lines) + "\n").encode()),
    )
