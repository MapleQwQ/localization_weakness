"""Verify sealed, complete journals before joining the preregistered endpoints."""

import json
from itertools import product

import numpy as np

from ..assets import read_json
from ..empirical.analysis import _native
from ..empirical.config import DATA_DIR, PHASE7_MODELS, RESULTS_DIR
from ..empirical.metrics_v7 import compute_empirical_h
from ..empirical.statistics import row_rho, summary
from ..empirical.studies import METRICS
from ..method_v8.analyze_iter2 import residual
from ..method_v8.data import SCAN_SPLIT_SHA, panel
from ..method_v8.probes import norm
from ..method_v8.siblings_v3 import select
from ..phase4_utils import atomic_write, fingerprint, freeze
from . import protocol as p
from .efficiency import METHODS, summarize
from .inference import aligned_swap, holm_family, paired
from .scan_runner import check_kr

BASELINES = {"ct": "CT", "wilke": "WilKE", "fidal": "FiDAL out@1"}
PRIMARY_POLICIES = ("OpRank-AllL", "OpRank-Top2")
SWAPS = (*PRIMARY_POLICIES, *BASELINES.values(), "Oracle")
SIGNALS = (p.PRIMARY, "category/gen/K=2", "category/logp/K=2", "cotarget/gen/K=2")
BANK_CONFIGS = [
    f"{b}/{o}/K={k}"
    for b, o, k in product(("category", "cotarget"), ("gen", "logp"), (2, 3))
]
BANK_CONFIGS.append("category/gen/K=4")
SCORED_POLICIES = {
    f"{label}-{regime}"
    for regime in ("AllL", "Top2")
    for label in (
        "OpRank",
        "Swapped-Operator",
        "Transfer-Only",
        "Spillover-Only",
        "Raw-Cosine",
        *(f"{config} OpRank" for config in BANK_CONFIGS if config != p.PRIMARY),
    )
}


def layer_index(value, depth):
    if type(value) is not int or not 0 <= value < depth:
        raise ValueError(f"Invalid pick {value} for depth {depth}")
    return value


def calibration_rows(tag, name, calibration, depth, model_meta):
    rows = p.strict_records(
        RESULTS_DIR / "scans",
        f"{tag}_{name}_calibration",
        ("case_id", "layer"),
        {
            "splits_sha256": SCAN_SPLIT_SHA,
            "split": "calibration",
            "editor": name,
            "model": model_meta,
        },
    )
    if set(rows) != {(r["id"], l) for r in calibration for l in range(depth)}:
        raise ValueError("Incomplete calibration endpoints")
    for r in calibration:
        for layer in range(depth):
            row = rows[r["id"], layer]
            check_kr(row, tag)
            if row["relation_id"] != r["metadata"]["relation_id"] or row[
                "h_score"
            ] != compute_empirical_h(*(row[k] for k in METRICS[:4])):
                raise ValueError("Invalid calibration endpoint")
    return rows


def relation_fixed(calibration, h, relations, fallback):
    if len(h) != len(calibration) or not np.isfinite(h).all():
        raise ValueError("Invalid calibration H")
    relation = np.array([r["metadata"]["relation_id"] for r in calibration])
    lookup = {r: int(np.argmax(h[relation == r].mean(0))) for r in np.unique(relation)}
    covered = np.isin(relations, list(lookup))
    return np.array([lookup.get(r, fallback) for r in relations]), covered, lookup


def overlap(bank, rows):
    labels = [
        (r["id"], prompt, norm(prompt)) for r in rows for prompt, _ in r["locality"]
    ]
    result = {}
    for subset in ("all_accepted", "selected_top2"):
        matches = []
        excluded = set()
        for i, record in bank.items():
            candidates = record["cotarget"]["accepted"]
            if subset == "selected_top2":
                candidates = select(candidates, "logp", 2)
            for c in candidates:
                text = norm(c["prompt"])
                for j, prompt, label in labels:
                    if (
                        text
                        and label
                        and (f" {text} " in f" {label} " or f" {label} " in f" {text} ")
                    ):
                        matches.append(
                            dict(
                                case_id=i,
                                evaluator_id=j,
                                sibling=c["prompt"],
                                locality=prompt,
                                exact=text == label,
                                literal_exact=c["prompt"] == prompt,
                            )
                        )
                        if text == label:
                            excluded.add(i)
        result[subset] = dict(
            matches=matches,
            excluded_ids=sorted(excluded),
            n_exact=sum(m["exact"] for m in matches),
            n_substring_only=sum(not m["exact"] for m in matches),
        )
    return result


def sealed_inputs(rows, models, lock, metas):
    ids = [r["id"] for r in rows]
    banks, seals = {}, {}
    for tag, spec in models.items():
        base = dict(lock=lock, split=p.SPLIT, model=metas[tag])
        bank = read_json(p.DATA / f"bank_{tag}.json")
        if bank["identity"] != base or set(bank["records"]) != set(ids):
            raise ValueError("Sibling bank mismatch")
        banks[tag] = bank["records"]
        for editor in p.EDITORS:
            stem = f"{tag}_{editor}"
            desc = dict(**base, editor=editor, bank=fingerprint(bank))
            records = p.strict_records(p.OUT / "oprank", stem, ("case_id",), desc)
            seal = read_json(p.OUT / "oprank" / (stem + ".seal.json"))
            if set(records) != {(i,) for i in ids} or seal != dict(
                identity=desc,
                sha256={i: fingerprint(row) for (i,), row in records.items()},
            ):
                raise ValueError(f"Incomplete or changed pick seal for {stem}")
            for row in records.values():
                if set(row["picks"]) != SCORED_POLICIES:
                    raise ValueError(f"Incomplete score variants in {stem}")
                for method, layer in row["picks"].items():
                    layer_index(layer, spec.depth)
                    if method.endswith("-Top2") and layer not in p.TOP2[tag][editor]:
                        raise ValueError(f"Invalid restricted pick in {stem}")
            seals[tag, editor] = [records[i,] for i in ids]
    return banks, seals


def load_cells(rows, cal, models, lock, metas, seals):
    ids = [r["id"] for r in rows]
    relations = [r["metadata"]["relation_id"] for r in rows]
    frames, timing = {}, {}
    gpu_ids = set()
    for tag, spec in models.items():
        base = dict(lock=lock, split=p.SPLIT, model=metas[tag])
        baselines, agreement = {}, []
        for key, label in BASELINES.items():
            records = p.strict_records(
                p.OUT / "localizers",
                f"{tag}_{key}",
                ("case_id",),
                dict(**base, locator=key),
            )
            if set(records) != {(i,) for i in ids}:
                raise ValueError("Incomplete localizations")
            ceiling = spec.wilke_ceiling if key == "wilke" else spec.depth
            picks = []
            for i in ids:
                r = records[i,]
                picks.append(layer_index(r["layer"], ceiling))
                if (
                    set(map(int, r["scores"])) != set(range(ceiling))
                    or not np.isfinite(list(r["scores"].values())).all()
                ):
                    raise ValueError("Invalid baseline score support")
                if (
                    key == "wilke"
                    and r["metadata"]["trial_weights_restored"] is not True
                ):
                    raise ValueError("Invalid WilKE trials")
                if key == "fidal":
                    if r["out@1"] != dict(
                        layer=r["layer"], module=spec.output_projection
                    ):
                        raise ValueError("Invalid FiDAL output projection")
                    same = layer_index(r["all@1"]["layer"], spec.depth) == r["layer"]
                    matrix = r["all@1"]["module"] == spec.output_projection
                    agreement.append((same, matrix, same and matrix))
            baselines[label] = np.array(picks)
        for editor in p.EDITORS:
            stem = f"{tag}_{editor}"
            desc = dict(**base, editor=editor)
            scored = seals[tag, editor]
            picks = {
                k: np.array([r["picks"][k] for r in scored]) for k in SCORED_POLICIES
            }
            calrows = calibration_rows(tag, editor, cal, spec.depth, metas[tag])
            cal_h = np.array(
                [
                    [calrows[r["id"], l]["h_score"] for l in range(spec.depth)]
                    for r in cal
                ]
            )
            if np.argsort(-cal_h.mean(0), kind="stable")[:2].tolist() != list(
                p.TOP2[tag][editor]
            ):
                raise ValueError("Calibration endpoints disagree with frozen portfolio")
            strong = p.TOP2[tag][editor][0]
            rel, covered, lookup = relation_fixed(cal, cal_h, relations, strong)
            picks.update(baselines, LGA=np.full(len(ids), p.LGA[tag]))
            picks.update(
                {"Strong-Fixed": np.full(len(ids), strong), "Relation-Fixed": rel}
            )
            records = p.strict_records(
                p.OUT / "scans", stem, ("case_id", "layer"), desc
            )
            if set(records) != {(i, l) for i in ids for l in range(spec.depth)}:
                raise ValueError(f"Incomplete endpoints for {stem}")
            values = {
                k: np.empty((len(ids), spec.depth)) for k in (*METRICS, "kl_global")
            }
            for i, case in enumerate(ids):
                for layer in range(spec.depth):
                    row = records[case, layer]
                    check_kr(row, tag)
                    if (row["w0_kr"], row["w0_base_correct"], row["w0_retained"]) != (
                        1.0,
                        p.DENOM[tag],
                        p.DENOM[tag],
                    ):
                        raise ValueError("Invalid base MMLU fixed point")
                    if (
                        any(not 0 <= row[k] <= 1 for k in METRICS[:4])
                        or not np.isfinite(row["kl_global"])
                        or compute_empirical_h(*(row[k] for k in METRICS[:4]))
                        != row["h_score"]
                    ):
                        raise ValueError(f"Invalid endpoint in {stem}")
                    for k, v in values.items():
                        v[i, layer] = row[k]
            picks["Oracle"] = values["h_score"].argmax(1)
            signals = {
                k: np.array(
                    [
                        r["signals"][k]
                        if r["signals"][k] is not None
                        else [np.nan] * spec.depth
                        for r in scored
                    ]
                )
                for k in SIGNALS
            }
            frames[stem] = dict(
                model=tag,
                picks=picks,
                values=values,
                signals=signals,
                ceiling=spec.wilke_ceiling,
                covered=covered,
                lookup=lookup,
                fidal_agreement=np.mean(agreement, axis=0).tolist(),
            )
            directory = p.OUT / "efficiency"
            timed = read_json(directory / (stem + ".json"))
            setup = timed["setup"]
            timed_rows = p.strict_records(
                directory, stem, ("case_id", "method"), setup["identity"]
            )
            if (
                any(setup["identity"].get(k) != v for k, v in desc.items())
                or setup["identity"]["batch_size"] != 1
                or set(timed_rows) != set(product(ids, METHODS))
                or timed["records_sha256"]
                != fingerprint([timed_rows[k] for k in sorted(timed_rows)])
            ):
                raise ValueError("Incomplete or mismatched benchmark")
            for (i, method), timed_row in timed_rows.items():
                if (
                    timed_row["layer"] != picks[method][ids.index(i)]
                    or timed_row["weight_restored"] is not True
                ):
                    raise ValueError("Timed and sealed selections disagree")
            if timed["methods"] != {
                m: summarize([timed_rows[i, m] for i in ids], setup, m) for m in METHODS
            }:
                raise ValueError("Efficiency summary mismatch")
            gpu_ids.add(setup["identity"]["gpu_uuid"])
            timing[stem] = timed
    if len(gpu_ids) != 1:
        raise ValueError("Efficiency cells require the same physical GPU")
    return frames, timing


def mean_or_none(values):
    return float(np.mean(values)) if len(values) else None


def residual_table(signals, values, ids):
    """Center on common covered IDs first, then compare only jointly defined rhos."""
    signals = {**signals, "-GlobalKL": -values["kl_global"]}
    common = np.logical_and.reduce([np.isfinite(x).all(1) for x in signals.values()])
    result = {signal: {} for signal in signals}
    for endpoint in ("loc", "h_score"):
        target = residual(values[endpoint][common])
        coefficients = {
            k: row_rho(residual(x[common]), target) if common.any() else np.array([])
            for k, x in signals.items()
        }
        defined = np.logical_and.reduce([np.isfinite(x) for x in coefficients.values()])
        for k, x in coefficients.items():
            result[k][endpoint] = dict(
                mean=mean_or_none(x[defined]),
                n=int(defined.sum()),
                undefined=int((~common).sum() + (~np.isfinite(x)).sum()),
                missing_coverage=int((~common).sum()),
                constant_residual=int((~np.isfinite(x)).sum()),
                common_defined_ids=np.asarray(ids)[common][defined].tolist(),
            )
    return result, common


def analyze_frames(rows, banks, frames, draws):
    ids = [r["id"] for r in rows]
    groups = np.array([r["metadata"]["relation_id"] for r in rows])
    cells = list(frames)
    ix = np.arange(len(ids))
    matches = {tag: overlap(bank, rows) for tag, bank in banks.items()}
    policies = sorted({*frames[cells[0]]["picks"], "Random"})
    report = dict(cells={}, overlap=matches, secondary_macro={}, residual_macro={})
    realized = {}
    for cell, frame in frames.items():
        y, picks = frame["values"], frame["picks"]
        metrics = realized[cell] = {}
        for method in policies:
            metrics[method] = {
                k: y[k].mean(1) if method == "Random" else y[k][ix, picks[method]]
                for k in METRICS
            }
            metrics[method]["oracle_regret"] = (
                y["h_score"].max(1) - metrics[method]["h_score"]
            )
        restricted = y["h_score"][:, : frame["ceiling"]].max(1)
        metrics["WilKE"].update(
            search_space_regret=y["h_score"].max(1) - restricted,
            ranking_regret=restricted - metrics["WilKE"]["h_score"],
        )
        covered = frame["covered"]
        rho, mask = residual_table(frame["signals"], y, ids)
        report["cells"][cell] = dict(
            policies={
                m: {k: float(v.mean()) for k, v in d.items()}
                for m, d in metrics.items()
            },
            relation_fixed=dict(
                calibration_lookup=frame["lookup"],
                covered=int(covered.sum()),
                fallback=int((~covered).sum()),
                fallback_policy="Strong-Fixed",
                covered_only={
                    k: mean_or_none(v[covered])
                    for k, v in metrics["Relation-Fixed"].items()
                },
            ),
            fidal=dict(
                zip(
                    (
                        "layer_agreement",
                        "matrix_agreement",
                        "layer_and_matrix_agreement",
                    ),
                    frame["fidal_agreement"],
                    strict=True,
                )
            ),
            common_covered_ids=np.asarray(ids)[mask].tolist(),
            residual_spearman=rho,
        )
    macro = {}
    for method in policies:
        macro[method] = {
            k: np.mean([realized[c][method][k] for c in cells], axis=0)
            for k in realized[cells[0]][method]
        }
        report["secondary_macro"][method] = {
            k: v.mean() for k, v in macro[method].items()
        }
    covered = frames[cells[0]]["covered"]
    report["macro_relation_fixed"] = dict(
        covered=int(covered.sum()),
        fallback=int((~covered).sum()),
        covered_relations=sorted(set(groups[covered])),
        fallback_relations=sorted(set(groups[~covered])),
        fallback_policy="Strong-Fixed",
        covered_only={
            k: mean_or_none(v[covered]) for k, v in macro["Relation-Fixed"].items()
        },
    )
    report["sibling_coverage"] = {
        tag: {
            bank: dict(
                n=len(records),
                with_siblings=sum(bool(r[bank]["accepted"]) for r in records.values()),
                with_two_or_more=sum(
                    len(r[bank]["accepted"]) >= 2 for r in records.values()
                ),
            )
            for bank in ("cotarget", "category")
        }
        for tag, records in banks.items()
    }
    for signal in (*SIGNALS, "-GlobalKL"):
        report["residual_macro"][signal] = {}
        for k in ("loc", "h_score"):
            estimates = [
                report["cells"][c]["residual_spearman"][signal][k] for c in cells
            ]
            valid = [r["mean"] for r in estimates if r["mean"] is not None]
            report["residual_macro"][signal][k] = dict(
                mean=mean_or_none(valid) if len(valid) == len(cells) else None,
                undefined_by_cell=[r["undefined"] for r in estimates],
            )
    tests = []
    for a, b in p.PAIRED:
        delta = np.array(
            [realized[c][a]["h_score"] - realized[c][b]["h_score"] for c in cells]
        )
        tests.append(paired(f"{a} vs {b}", delta, cells, draws))
    swaps = report["secondary_swaps"] = {}
    for name in SWAPS:
        choices = [frames[c]["picks"][name] for c in cells]
        swaps[name] = {}
        for k in ("h_score", "loc"):
            matrices = [
                frames[c]["values"][k][:, pick]
                for c, pick in zip(cells, choices, strict=True)
            ]
            swaps[name][k] = {
                s: aligned_swap(matrices, choices, g, ids, cells, draws)
                for s, g in (
                    ("global", np.repeat("all", len(ids))),
                    ("within_relation", groups),
                )
            }
    test = swaps["OpRank-Top2"]["h_score"]["within_relation"]
    tests.append(dict(test=p.SWAP_TEST, **test))
    report["primary_holm"] = holm_family(tests)
    sensitivity = report["overlap_excluded"] = {}
    for scope in ("all_accepted", "selected_top2"):
        removed = set().union(*(m[scope]["excluded_ids"] for m in matches.values()))
        keep = ~np.isin(ids, list(removed))
        sensitivity[scope] = dict(
            excluded_ids=sorted(removed),
            n=int(keep.sum()),
            policies={
                m: {k: summary(v[keep], draws) for k, v in macro[m].items()}
                for m in PRIMARY_POLICIES
            },
            paired_h={
                f"{a} vs {b}": summary(
                    (macro[a]["h_score"] - macro[b]["h_score"])[keep], draws
                )
                for a, b in p.PAIRED
            },
            cells={
                c: {
                    m: {k: mean_or_none(v[keep]) for k, v in realized[c][m].items()}
                    for m in PRIMARY_POLICIES
                }
                for c in cells
            },
        )
    return _native(report)


def analyze_eval():
    lock = p.checked_lock()
    rows, _ = p.load_holdout_panel()
    models = PHASE7_MODELS
    metas = read_json(DATA_DIR / "split_audit.json")["base_models"]
    banks, seals = sealed_inputs(rows, models, lock, metas)
    frames, timing = load_cells(rows, panel("calibration"), models, lock, metas, seals)
    report = analyze_frames(rows, banks, frames, p.DRAWS)
    report.update(
        protocol_lock=lock,
        seed=p.SEED,
        draws=p.DRAWS,
        alpha=p.ALPHA,
        efficiency=timing,
        verified=dict(
            subjects=len(rows),
            scan_endpoints=sum(f["values"]["eff"].size for f in frames.values()),
            localizations=len(rows) * len(models) * 3,
            scores=len(rows) * len(frames),
            bad_kr=0,
        ),
    )
    freeze(p.OUT / "report_eval.json", report)
    write_markdown(report, p.OUT / "report_eval.md")
    return report


def write_markdown(report, path):
    lines = [
        "# Frozen independent evaluation",
        "",
        f"Protocol lock `{report['protocol_lock']}`.",
        f"{report['draws']:,} draws with seed {report['seed']}. Nine primary tests share one Holm family.",
    ]

    def table(title, headers, rows):
        def display(v):
            if v is None:
                return "undefined"
            if isinstance(v, float):
                return f"{v:.6g}"
            if isinstance(v, (list, dict)):
                return json.dumps(v, ensure_ascii=False)
            return str(v)

        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
        )
        for row in rows:
            lines.append(
                "| " + " | ".join(display(v).replace("|", "\\|") for v in row) + " |"
            )

    cells = list(report["cells"])
    table(
        "Primary Holm family",
        ["Comparison", "Δ H_emp", "95% CI", "p", "Holm p", "Decision", "n", *cells],
        (
            [
                r["test"],
                r["mean"],
                r["ci95"],
                r["p"],
                r["p_holm"],
                r["decision"],
                r["n"],
                *(r["cell_effects"][c] for c in cells),
            ]
            for r in report["primary_holm"]
        ),
    )
    swap = report["primary_holm"][-1]
    table(
        "Primary conditional swap support",
        [
            "Relation",
            "Subjects",
            "Ordered donor pairs",
            "Distinct picks by cell",
            "Changed-layer pairs by cell",
        ],
        (
            [
                rel,
                n,
                n * (n - 1),
                stats.get("distinct_picks", {}),
                stats.get("changed_layer_pairs", {}),
            ]
            for rel, n in swap["relation_sizes"].items()
            for stats in [swap["by_stratum"].get(rel, {})]
        ),
    )
    for cell, policies in [
        ("Macro", report["secondary_macro"]),
        *((c, r["policies"]) for c, r in report["cells"].items()),
    ]:
        table(
            f"{cell} effectiveness and secondary ablations",
            [
                "Method",
                "Eff",
                "Gen",
                "Loc",
                "KR",
                "H_emp",
                "Oracle regret",
                "Search-space regret",
                "Ranking regret",
            ],
            (
                [
                    m,
                    *(
                        v.get(k)
                        for k in (
                            *METRICS,
                            "oracle_regret",
                            "search_space_regret",
                            "ranking_regret",
                        )
                    ),
                ]
                for m, v in policies.items()
            ),
        )
    table(
        "Relation-Fixed calibration coverage",
        ["Cell", "Covered", "Strong-Fixed fallback", "Covered-only metrics"],
        (
            [
                c,
                r["covered"],
                r["fallback"],
                r["covered_only"],
            ]
            for c, r in [
                ("Macro", report["macro_relation_fixed"]),
                *(
                    (cell, value["relation_fixed"])
                    for cell, value in report["cells"].items()
                ),
            ]
        ),
    )
    table(
        "FiDAL agreement",
        ["Cell", "Layer", "Matrix", "Layer and matrix"],
        ([c, *r["fidal"].values()] for c, r in report["cells"].items()),
    )
    table(
        "Layer-centered residual Spearman",
        ["Cell", "Signal", "Endpoint", "ρ", "Undefined"],
        (
            [c, s, k, v["mean"], v.get("undefined", v.get("undefined_by_cell"))]
            for c, signals in [
                ("Macro", report["residual_macro"]),
                *((c, r["residual_spearman"]) for c, r in report["cells"].items()),
            ]
            for s, es in signals.items()
            for k, v in es.items()
        ),
    )
    table(
        "Secondary layer swaps",
        [
            "Method",
            "Endpoint",
            "Strata",
            "n",
            "Ordered pairs",
            "Δ",
            "95% CI",
            "p",
            *cells,
        ],
        (
            [
                m,
                k,
                g,
                v["n"],
                v["ordered_donor_pairs"],
                v["mean"],
                v["ci95"],
                v["p"],
                *(v["cell_effects"][c] for c in cells),
            ]
            for m, metrics in report["secondary_swaps"].items()
            for k, groups in metrics.items()
            for g, v in groups.items()
        ),
    )
    table(
        "Post-hoc sibling overlap",
        ["Model", "Bank subset", "Exact", "Substring only", "Excluded request IDs"],
        (
            [tag, s, r["n_exact"], r["n_substring_only"], r["excluded_ids"]]
            for tag, scopes in report["overlap"].items()
            for s, r in scopes.items()
        ),
    )
    table(
        "Overlap-excluded sensitivity",
        ["Exclusion", "n", "Method", "Eff", "Gen", "Loc", "KR", "H_emp"],
        (
            [s, r["n"], m, *(metrics[k]["mean"] for k in METRICS)]
            for s, r in report["overlap_excluded"].items()
            for m, metrics in r["policies"].items()
        ),
    )
    table(
        "Cold startup and offline calibration",
        [
            "Cell",
            "Model load (s)",
            "Factor preload (s)",
            "Placement",
            "LGA setup (s)",
            "Strong-Fixed setup (s)",
        ],
        (
            [
                c,
                v["model_load_s"],
                v["factor_preload_s"],
                v["factor_location"],
                v["calibration_s"]["LGA"],
                v["calibration_s"]["Strong-Fixed"],
            ]
            for c, r in report["efficiency"].items()
            for v in [r["setup"]]
        ),
    )
    table(
        "Warm online benchmark",
        [
            "Cell",
            "Method",
            "n",
            "Stage",
            "Mean (s)",
            "Median (s)",
            "P95 (s)",
            "Peak MiB",
        ],
        (
            [
                cell,
                m,
                v["n"],
                stage,
                s["mean"],
                s["median"],
                s["p95"],
                v["peak_selection_mib"]
                if stage == "selection"
                else v["peak_edit_mib"]
                if stage == "edit"
                else "",
            ]
            for cell, r in report["efficiency"].items()
            for m, v in r["methods"].items()
            for stage, s in {
                **v["stages_s"],
                "selection": v["selection_s"],
                "edit": v["edit_s"],
                "select plus edit": v["select_plus_edit_s"],
            }.items()
        ),
    )
    table(
        "Amortized seconds per request",
        ["Cell", "Method", "N", "Selection", "Select plus edit"],
        (
            [
                cell,
                m,
                n + " (extrapolated)" if t["extrapolated"] else n,
                t["selection"],
                t["select_plus_edit"],
            ]
            for cell, r in report["efficiency"].items()
            for m, v in r["methods"].items()
            for n, t in v["amortized_s"].items()
        ),
    )
    atomic_write(path, lambda f: f.write(("\n".join(lines) + "\n").encode()))
