"""Phase 17 Stage 5: Subject-keyed statistical analysis, FiDAL-native breakdown,
leave-one-model-out / leave-one-dataset-out, ordinary permutation, Holm-Bonferroni
families, preservation guardrails, and automatic pre-registered claim-withdrawal report.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS
from ..phase4_utils import atomic_write
from .datasets import ALL_DATASETS, KNOWEDIT_DATASETS, PREP_DIR
from .run_cal import CAL_OUT_DIR, NATIVE_LAYER
from .run_endpoints import EP_OUT_DIR, load_all_locator_plans
from .run_locators import CTRL_SEEDS
from .stats import (
    KR_NI_MARGIN,
    LOC_NI_MARGIN,
    aggregate_subject_means,
    align_by_subject,
    evaluate_claim_gates,
    holm_bonferroni,
    ordinary_stratum_permutation,
    stratified_paired_inference,
)

OUT_DIR = ROOT / "results/phase16_formal"
MODELS = tuple(PHASE7_MODELS.keys())
PRIMARY_EDITORS = ("rome", "alphaedit")
R_ROME_REPLACEMENT = ("r_rome", "alphaedit")
ALL_EDITORS = ("rome", "r_rome", "alphaedit")

MAIN_METHODS = (
    "Random",
    "LGA",
    "FiDAL-down@1",
    "FiDAL-all@1",
    "CT",
    "WilKE",
    "Native",
    "OpRank-AllL",
    "DSV-Raw",
    "DSV-Smoothed",
    "Strong-Fixed",
    "SF-FiniteSigma",
    "ROS-Modal-Static",
    "ROS-Unit-AllL",
    "ROS-Unit+Smooth",
)

ABLATION_METHODS = (
    "ROS-Unit-AllL",
    "ROS-Unit-NoNeg",
    "ROS-Mid",
    "ROS-IsoRaw",
    "ROS-IsoTrace",
    "ROS-Diag",
    "ROS-NoDenom",
    "ROS-Wiki48",
    "PlainKey",
    "SwappedEditor-Raw",
    "SwappedEditor-Unit",
)


def _load_endpoints(dataset: str, tag: str, editor: str) -> dict[tuple[str, int], dict]:
    ep: dict[tuple[str, int], dict] = {}
    for p in sorted(EP_OUT_DIR.glob(f"ep_{dataset}_{tag}_{editor}_s*.jsonl")):
        with p.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                ep[(str(r["case_id"]), int(r["layer"]))] = r
    return ep


def _eval_method_rows(
    datasets: tuple[str, ...],
    models: tuple[str, ...],
    editors: tuple[str, ...],
    method: str,
    plans_cache: dict,
    ep_cache: dict,
) -> tuple[list[dict[str, Any]], int]:
    """Build per-(dataset, case_id, model, editor) outcome records for one method.

    Returns (rows, n_infeasible_fallbacks). For multi-seed controls (ShuffledDual-Unit,
    RandomDir-Unit), averages across CTRL_SEEDS at the endpoint level.
    """
    rows: list[dict[str, Any]] = []
    infeasible = 0
    for ds in datasets:
        for tag in models:
            for ed in editors:
                plans = plans_cache[(ds, tag, ed)]
                ep = ep_cache[(ds, tag, ed)]
                nat_l = NATIVE_LAYER[(tag, ed)]
                for cid in sorted(plans):
                    p = plans[cid]
                    if method in ("ShuffledDual-Unit", "RandomDir-Unit"):
                        avail_seeds = [s for s in CTRL_SEEDS if f"{method}-s{s}" in p]
                        if not avail_seeds:
                            raise KeyError(f"Method {method} missing in {ds}/{tag}/{ed}/{cid}")
                        seed_recs = []
                        for s in avail_seeds:
                            l = p.get(f"{method}-s{s}")
                            if l is None:
                                infeasible += 1
                                l = nat_l
                            seed_recs.append(ep[(cid, int(l))])
                        rec = {
                            "dataset": ds,
                            "case_id": cid,
                            "model": tag,
                            "editor": ed,
                            "layer": int(p.get(f"{method}-s0") if p.get(f"{method}-s0") is not None else nat_l),
                            "h_score": float(np.mean([r["h_score"] for r in seed_recs])),
                            "eff": float(np.mean([r["eff"] for r in seed_recs])),
                            "gen": float(np.mean([r["gen"] for r in seed_recs])),
                            "loc": float(np.mean([r["loc"] for r in seed_recs])),
                            "kr": float(np.mean([r["kr"] for r in seed_recs])),
                        }
                    else:
                        if method not in p:
                            raise KeyError(f"Method {method} missing in {ds}/{tag}/{ed}/{cid}")
                        l = p[method]
                        if l is None:
                            infeasible += 1
                            l = nat_l
                        r = ep[(cid, int(l))]
                        rec = {
                            "dataset": ds,
                            "case_id": cid,
                            "model": tag,
                            "editor": ed,
                            "layer": int(l),
                            "h_score": float(r["h_score"]),
                            "eff": float(r["eff"]),
                            "gen": float(r["gen"]),
                            "loc": float(r["loc"]),
                            "kr": float(r["kr"]),
                            "fidal_rsa": r.get("fidal_rsa"),
                            "fidal_fa": r.get("fidal_fa"),
                            "fidal_saa": r.get("fidal_saa"),
                            "fidal_lga": r.get("fidal_lga"),
                            "fidal_ra": r.get("fidal_ra"),
                        }
                    rows.append(rec)
    return rows, infeasible


def _suite_summary(
    datasets: tuple[str, ...],
    models: tuple[str, ...],
    editors: tuple[str, ...],
    methods: tuple[str, ...],
    plans_cache: dict,
    ep_cache: dict,
) -> dict[str, Any]:
    """Compute equal-dataset-weighted summary metrics + tail rates for each method."""
    out: dict[str, Any] = {}
    for m in methods:
        rows, inf_n = _eval_method_rows(datasets, models, editors, m, plans_cache, ep_cache)
        # Equal weight per dataset (then across subjects within dataset)
        by_ds = defaultdict(list)
        for r in rows:
            by_ds[r["dataset"]].append(r)

        def _eq_mean(field: str) -> float:
            ds_means = []
            for ds in datasets:
                vals = [r[field] for r in by_ds[ds] if r.get(field) is not None]
                if vals:
                    ds_means.append(float(np.mean(vals)))
            return float(np.mean(ds_means)) if ds_means else float("nan")

        def _tail(pred) -> float:
            return float(np.mean([1.0 if pred(r) else 0.0 for r in rows]))

        entry = {
            "H": _eq_mean("h_score"),
            "Eff": _eq_mean("eff"),
            "Gen": _eq_mean("gen"),
            "Loc": _eq_mean("loc"),
            "KR": _eq_mean("kr"),
            "H_zero_rate": _tail(lambda r: r["h_score"] <= 1e-12),
            "Loc_lt_05_rate": _tail(lambda r: r["loc"] < 0.5),
            "Loc_zero_rate": _tail(lambda r: r["loc"] <= 1e-12),
            "infeasible_fallbacks": inf_n,
            "n_instances": len(rows),
        }
        # FiDAL-native averages where defined
        for fn in ("fidal_saa", "fidal_lga", "fidal_ra", "fidal_rsa", "fidal_fa"):
            vals = [r[fn] for r in rows if r.get(fn) is not None]
            if vals:
                entry[fn] = float(np.mean(vals))
                entry[f"{fn}_n"] = len(vals)
        out[m] = entry
    return out


def _paired_vs(
    datasets: tuple[str, ...],
    models: tuple[str, ...],
    editors: tuple[str, ...],
    method_a: str,
    method_b: str,
    plans_cache: dict,
    ep_cache: dict,
    *,
    value_field: str = "h_score",
    ni_margin: float | None = None,
) -> dict[str, Any]:
    rows_a, _ = _eval_method_rows(datasets, models, editors, method_a, plans_cache, ep_cache)
    rows_b, _ = _eval_method_rows(datasets, models, editors, method_b, plans_cache, ep_cache)
    agg_a = aggregate_subject_means(rows_a, value_field=value_field)
    agg_b = aggregate_subject_means(rows_b, value_field=value_field)
    rec_a = [{"dataset": k[0], "case_id": k[1], value_field: v} for k, v in agg_a.items()]
    rec_b = [{"dataset": k[0], "case_id": k[1], value_field: v} for k, v in agg_b.items()]
    keys, arr_a, arr_b = align_by_subject(rec_a, rec_b, value_field=value_field)
    strata = [k[0] for k in keys] if len(datasets) > 1 else None
    return stratified_paired_inference(keys, arr_a, arr_b, strata=strata, ni_margin=ni_margin)


def main() -> None:
    # Load all plans and endpoints into memory
    plans_cache: dict = {}
    ep_cache: dict = {}
    strata_by_ds: dict[str, dict[str, str]] = {}

    for ds in ALL_DATASETS:
        payload = json.loads((PREP_DIR / f"{ds}.json").read_text())
        strata_by_ds[ds] = {str(r["case_id"]): str(r.get("relation_id", ds)) for r in payload["test"]}
        for tag in MODELS:
            for ed in ALL_EDITORS:
                plans, _ = load_all_locator_plans(ds, tag, ed)
                ep = _load_endpoints(ds, tag, ed)
                plans_cache[(ds, tag, ed)] = plans
                ep_cache[(ds, tag, ed)] = ep

    report: dict[str, Any] = {}

    # 1. Primary FiDAL 3-dataset x 3-model x 2-editor (ROME + AlphaEdit) summary
    all_eval_methods = tuple(dict.fromkeys([*MAIN_METHODS, *ABLATION_METHODS, "ShuffledDual-Unit", "RandomDir-Unit"]))
    report["primary_fidal_2ed"] = _suite_summary(KNOWEDIT_DATASETS, MODELS, PRIMARY_EDITORS, all_eval_methods, plans_cache, ep_cache)
    report["fidal_r_rome_replacement"] = _suite_summary(KNOWEDIT_DATASETS, MODELS, R_ROME_REPLACEMENT, MAIN_METHODS, plans_cache, ep_cache)
    report["fidal_3ed_descriptive"] = _suite_summary(KNOWEDIT_DATASETS, MODELS, ALL_EDITORS, MAIN_METHODS, plans_cache, ep_cache)
    report["cf_sealed_2ed"] = _suite_summary(("cf_sealed",), MODELS, PRIMARY_EDITORS, all_eval_methods, plans_cache, ep_cache)
    report["cf_sealed_3ed"] = _suite_summary(("cf_sealed",), MODELS, ALL_EDITORS, MAIN_METHODS, plans_cache, ep_cache)
    report["all4_datasets_2ed"] = _suite_summary(ALL_DATASETS, MODELS, PRIMARY_EDITORS, all_eval_methods, plans_cache, ep_cache)
    report["all4_datasets_3ed"] = _suite_summary(ALL_DATASETS, MODELS, ALL_EDITORS, MAIN_METHODS, plans_cache, ep_cache)

    # 2. Per-dataset & per-cell breakdowns
    report["per_dataset_2ed"] = {
        ds: _suite_summary((ds,), MODELS, PRIMARY_EDITORS, MAIN_METHODS, plans_cache, ep_cache)
        for ds in ALL_DATASETS
    }
    report["per_cell_fidal"] = {}
    for ds in ALL_DATASETS:
        for tag in MODELS:
            for ed in ALL_EDITORS:
                key = f"{ds}|{tag}|{ed}"
                report["per_cell_fidal"][key] = _suite_summary((ds,), (tag,), (ed,), MAIN_METHODS, plans_cache, ep_cache)

    # 3. Primary superiority test (unadjusted single primary estimand) + Preservation guardrails
    prim_vs_sf = _paired_vs(KNOWEDIT_DATASETS, MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache)
    prim_kr_vs_sf = _paired_vs(
        KNOWEDIT_DATASETS, MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache,
        value_field="kr", ni_margin=KR_NI_MARGIN,
    )
    prim_loc_vs_sf = _paired_vs(
        KNOWEDIT_DATASETS, MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache,
        value_field="loc", ni_margin=LOC_NI_MARGIN,
    )
    report["primary_tests"] = {
        "ROS_vs_StrongFixed_H": prim_vs_sf,
        "ROS_vs_StrongFixed_KR": prim_kr_vs_sf,
        "ROS_vs_StrongFixed_Loc": prim_loc_vs_sf,
        "ROS_vs_StrongFixed_r_rome_rep_H": _paired_vs(KNOWEDIT_DATASETS, MODELS, R_ROME_REPLACEMENT, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache),
        "ROS_vs_StrongFixed_3ed_H": _paired_vs(KNOWEDIT_DATASETS, MODELS, ALL_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache),
        "ROS_vs_StrongFixed_cf_sealed_2ed_H": _paired_vs(("cf_sealed",), MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache),
        "ROS_vs_StrongFixed_all4_2ed_H": _paired_vs(ALL_DATASETS, MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache),
        "ROS_Smooth_vs_ROS_Raw_H": _paired_vs(KNOWEDIT_DATASETS, MODELS, PRIMARY_EDITORS, "ROS-Unit+Smooth", "ROS-Unit-AllL", plans_cache, ep_cache),
    }

    # 4. Holm Family 1: Secondary Comparators
    comp_names = (
        "SF-FiniteSigma", "Native", "Random", "CT", "WilKE", "LGA",
        "FiDAL-down@1", "FiDAL-all@1", "OpRank-AllL", "DSV-Raw", "DSV-Smoothed", "ROS-Modal-Static",
    )
    comp_tests = {
        m: _paired_vs(KNOWEDIT_DATASETS, MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", m, plans_cache, ep_cache)
        for m in comp_names
    }
    comp_holm = holm_bonferroni({m: v["p_two_sided"] for m, v in comp_tests.items()})
    for m in comp_names:
        comp_tests[m]["p_holm"] = comp_holm[m]
    report["comparator_family"] = comp_tests

    # 5. Holm Family 2: Mechanism Ablations & Scale-Matched Operator Controls
    mech_names = (
        "PlainKey", "SwappedEditor-Raw", "SwappedEditor-Unit", "ShuffledDual-Unit", "RandomDir-Unit",
        "ROS-Mid", "ROS-IsoRaw", "ROS-IsoTrace", "ROS-Diag", "ROS-NoDenom", "ROS-Unit-NoNeg", "ROS-Wiki48",
    )
    mech_tests = {
        m: _paired_vs(KNOWEDIT_DATASETS, MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", m, plans_cache, ep_cache)
        for m in mech_names
    }
    mech_holm = holm_bonferroni({m: v["p_two_sided"] for m, v in mech_tests.items()})
    for m in mech_names:
        mech_tests[m]["p_holm"] = mech_holm[m]
    report["mechanism_family"] = mech_tests

    # 6. Leave-one-model-out & Leave-one-dataset-out sensitivity
    lomo = {}
    for drop_m in MODELS:
        keep = tuple(m for m in MODELS if m != drop_m)
        lomo[f"excl_{drop_m}"] = _paired_vs(KNOWEDIT_DATASETS, keep, PRIMARY_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache)
    lodo = {}
    for drop_ds in KNOWEDIT_DATASETS:
        keep = tuple(d for d in KNOWEDIT_DATASETS if d != drop_ds)
        lodo[f"excl_{drop_ds}"] = _paired_vs(keep, MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache)
    per_model = {
        m: _paired_vs(KNOWEDIT_DATASETS, (m,), PRIMARY_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache)
        for m in MODELS
    }
    per_ds = {
        ds: _paired_vs((ds,), MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", "Strong-Fixed", plans_cache, ep_cache)
        for ds in ALL_DATASETS
    }
    report["sensitivity"] = {"lomo": lomo, "lodo": lodo, "per_model": per_model, "per_dataset": per_ds}

    # 7. Exact Ordinary Within-Stratum Assignment Permutation (Request Matching)
    perm_results = {}
    for label, dsets in (("primary_fidal_2ed", KNOWEDIT_DATASETS), ("cf_sealed_within_rel_2ed", ("cf_sealed",))):
        subj_keys = []
        strata = []
        chosen: dict[tuple[str, str], dict[tuple[str, str], int]] = {}
        ep_h: dict[tuple[tuple[str, str], tuple[str, str], int], float] = {}
        for ds in dsets:
            cids = sorted(plans_cache[(ds, MODELS[0], PRIMARY_EDITORS[0])])
            for cid in cids:
                sk = (ds, cid)
                subj_keys.append(sk)
                strata.append(f"{ds}|{strata_by_ds[ds][cid]}")
                chosen[sk] = {}
                for tag in MODELS:
                    for ed in PRIMARY_EDITORS:
                        l = plans_cache[(ds, tag, ed)][cid]["ROS-Unit-AllL"]
                        if l is None:
                            l = NATIVE_LAYER[(tag, ed)]
                        chosen[sk][(tag, ed)] = int(l)
                        for (ecid, el), rec in ep_cache[(ds, tag, ed)].items():
                            if ecid == cid:
                                ep_h[(sk, (tag, ed), el)] = float(rec["h_score"])
        perm_results[label] = ordinary_stratum_permutation(subj_keys, strata, chosen, ep_h)
    report["request_matching_permutation"] = perm_results

    # 8. Pre-registered Claim-Withdrawal Gate Evaluation
    gates = evaluate_claim_gates(
        primary_vs_sf=prim_vs_sf,
        lomo_vs_sf=lomo,
        vs_plain_key=mech_tests["PlainKey"],
        vs_swapped_unit=mech_tests["SwappedEditor-Unit"],
        vs_diag=mech_tests["ROS-Diag"],
        vs_iso_trace=mech_tests["ROS-IsoTrace"],
        vs_noneg=mech_tests["ROS-Unit-NoNeg"],
        kr_vs_sf=prim_kr_vs_sf,
        loc_vs_sf=prim_loc_vs_sf,
    )
    report["claim_withdrawal_gates"] = gates.__dict__

    # Save JSON and human-readable Markdown summary
    json_path = OUT_DIR / "formal_report.json"
    atomic_write(json_path, lambda s, b=json.dumps(report, indent=2).encode("utf-8"): s.write(b))

    md = _format_markdown(report)
    md_path = OUT_DIR / "formal_report.md"
    atomic_write(md_path, lambda s, b=md.encode("utf-8"): s.write(b))
    print(f"[analyze] Saved {json_path} and {md_path}", flush=True)


def _format_markdown(rep: dict[str, Any]) -> str:
    lines = ["# Phase 17 Blind Formal Evaluation Report (`ROS-Unit-AllL` Frozen 20-Bank Gen3, All-20-Neg)", ""]
    lines.append("## 1. Primary FiDAL Suite (3 Datasets × 3 Models × 2 Primary Editors: ROME + Single-Layer AlphaEdit)")
    lines.append("| Method | H | Eff | Gen | Loc | KR | H=0 | Loc<0.5 | Infeas |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in MAIN_METHODS:
        r = rep["primary_fidal_2ed"][m]
        lines.append(
            f"| {m} | {r['H']:.4f} | {r['Eff']:.4f} | {r['Gen']:.4f} | {r['Loc']:.4f} | {r['KR']:.4f} | "
            f"{100*r['H_zero_rate']:.1f}% | {100*r['Loc_lt_05_rate']:.1f}% | {r['infeasible_fallbacks']} |"
        )
    lines.append("")
    lines.append("## 2. Primary Hypothesis, Replacement Sensitivity & Sealed CounterFact Extension (ROS-Unit-AllL vs Strong-Fixed)")
    lines.append("| Comparison | N_subj | ROS | SF | Delta | 95% CI | p (2-sided) | W/L/T |")
    lines.append("|---|---:|---:|---:|---:|---|---:|---|")
    for k, v in rep["primary_tests"].items():
        lines.append(
            f"| {k} | {v['n_subjects']} | {v['mean_a']:.4f} | {v['mean_b']:.4f} | {v['delta']:+.4f} | "
            f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p_two_sided']:.4f} | {v['wins']}/{v['losses']}/{v['ties']} |"
        )
    lines.append("")
    lines.append("## 3. Pre-Registered Claim-Withdrawal Gates")
    for k, msg in rep["claim_withdrawal_gates"]["notes"].items():
        lines.append(f"- **{k}**: {msg}")
    lines.append("")
    lines.append("## 4. Secondary Comparator Family (Holm-Bonferroni Adjusted)")
    lines.append("| Comparator | Delta (ROS - Comp) | 95% CI | p_raw | p_Holm |")
    lines.append("|---|---:|---|---:|---:|")
    for m, v in rep["comparator_family"].items():
        lines.append(
            f"| {m} | {v['delta']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
            f"{v['p_two_sided']:.4f} | {v['p_holm']:.4f} |"
        )
    lines.append("")
    lines.append("## 5. Mechanism Ablations & Scale-Matched Operator Controls (Holm-Bonferroni Adjusted)")
    lines.append("| Ablation / Control | Delta (ROS - Ctrl) | 95% CI | p_raw | p_Holm |")
    lines.append("|---|---:|---|---:|---:|")
    for m, v in rep["mechanism_family"].items():
        lines.append(
            f"| {m} | {v['delta']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
            f"{v['p_two_sided']:.4f} | {v['p_holm']:.4f} |"
        )
    lines.append("")
    lines.append("## 6. Leave-One-Model-Out, Per-Model, and Per-Dataset Sensitivity (vs Strong-Fixed)")
    for grp in ("per_model", "lomo", "per_dataset", "lodo"):
        lines.append(f"### {grp}")
        for k, v in rep["sensitivity"][grp].items():
            lines.append(
                f"- `{k}`: ROS={v['mean_a']:.4f} vs SF={v['mean_b']:.4f}, Δ={v['delta']:+.4f} "
                f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}], p={v['p_two_sided']:.4f}"
            )
    lines.append("")
    lines.append("## 7. Request-Level Matching (Ordinary Within-Stratum Permutation)")
    for k, v in rep["request_matching_permutation"].items():
        if "error" in v:
            lines.append(f"- `{k}`: {v['error']}")
        else:
            lines.append(
                f"- `{k}`: obs={v['observed_mean']:.4f}, null={v['perm_null_mean']:.4f}, "
                f"gain={v['matching_gain']:+.4f}, p_one={v['p_one_sided']:.4f}, "
                f"strata={v['n_active_strata']} (excluded_singletons={v['excluded_singletons']})"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
