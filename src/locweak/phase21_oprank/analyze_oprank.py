"""Comprehensive statistical analysis for frozen OpRank-AllL (M1 4-dataset + M2 independent confirmation).

Computes:
  - Per-dataset (CF-Sealed, WikiCF, WikiRecent, ZsRE) + KnowEdit aggregate + M2 untouched confirmation (CF-Confirm, ZsRE-Confirm)
  - Primary 2-editor (ROME + Single-Layer AlphaEdit) + r-ROME replacement & r-ROME-only supplements
  - Paired 10k stratified bootstrap 95% CIs, two-sided sign-flip p-values, Holm-Bonferroni correction
  - Full 5-ablation mechanism suite (TransferOnly, SpilloverOnly, PlainKey-Unit, Swapped-Raw, Swapped-Unit)
  - Source-of-gain decomposition: OpRank-Static (zero-label bank modal) vs OpRank-Modal-Static (post-hoc)
    vs OpRank-AllL (dynamic), plus BOTH Leave-Self-Out Conditional Layer Swaps AND Ordinary Within-Stratum Permutations!
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..empirical.config import PHASE7_MODELS
from ..phase4_utils import atomic_write
from ..phase16_eval.datasets import ALL_DATASETS as M1_DATASETS, KNOWEDIT_DATASETS
from ..phase16_eval.run_cal import CAL_OUT_DIR
from ..phase16_eval.run_endpoints import EP_OUT_DIR as P16_EP_DIR, load_all_locator_plans as load_p16_plans
from ..phase16_eval.stats import (
    aggregate_subject_means,
    align_by_subject,
    holm_bonferroni,
    ordinary_stratum_permutation,
    stratified_paired_inference,
)
from .prepare_m2_splits import P21_OUT_DIR
from .run_m1_m2_endpoints import P21_EP_DIR, load_p21_plans
from .run_m1_m2_locators import ALL_P21_DATASETS, LOC_DIR, M2_DATASETS, load_dataset_payload

MODELS = tuple(PHASE7_MODELS.keys())
PRIMARY_EDITORS = ("rome", "alphaedit")
R_ROME_REPLACEMENT = ("r_rome", "alphaedit")
ALL_EDITORS = ("rome", "r_rome", "alphaedit")

MAIN_METHODS = (
    "Random",
    "LGA",
    "FiDAL-down@1",
    "CT",
    "WilKE",
    "Native",
    "ROS-Unit-AllL",
    "OpRank-Static",
    "OpRank-Modal-Static",
    "OpRank-AllL",
    "Strong-Fixed",
)
ABLATION_METHODS = (
    "OpRank-TransferOnly",
    "OpRank-SpilloverOnly",
    "OpRank-PlainKey-Unit",
    "OpRank-Swapped-Raw",
    "OpRank-Swapped-Unit",
)


def _load_merged_endpoints(dataset: str, tag: str, editor: str) -> dict[tuple[str, int], dict[str, Any]]:
    ep: dict[tuple[str, int], dict[str, Any]] = {}
    if dataset in M1_DATASETS and P16_EP_DIR.exists():
        for p in sorted(P16_EP_DIR.glob(f"ep_{dataset}_{tag}_{editor}_s*.jsonl")):
            for ln in p.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    ep[(str(r["case_id"]), int(r["layer"]))] = r
    if P21_EP_DIR.exists():
        for p in sorted(P21_EP_DIR.glob(f"ep_{dataset}_{tag}_{editor}_s*.jsonl")):
            for ln in p.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    ep[(str(r["case_id"]), int(r["layer"]))] = r
    return ep


def _load_merged_plans(dataset: str, tag: str, editor: str) -> dict[str, dict[str, int | None]]:
    p21, _ = load_p21_plans(dataset, tag, editor)
    if dataset in M1_DATASETS:
        p16, _ = load_p16_plans(dataset, tag, editor)
        for cid, d in p21.items():
            # Preserve exact Phase 17 external baselines & Random for M1 datasets for 100% continuity
            for k in ("Random", "CT", "WilKE", "FiDAL-down@1", "FiDAL-all@1", "LGA", "Native", "Strong-Fixed", "ROS-Unit-AllL", "ROS-Modal-Static"):
                if k in p16[cid]:
                    d[k] = p16[cid][k]
    return p21


def _leave_self_out_conditional_swap(
    subject_keys: list[tuple[str, str]],
    strata: list[str],
    chosen_layers: dict[tuple[str, str], dict[tuple[str, str], int]],
    endpoint_map: dict[tuple[tuple[str, str], tuple[str, str], int], float],
    *,
    draws: int = 10_000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Exact leave-self-out Conditional Layer Swap (preserves layer histogram within each stratum,
    restricting swaps strictly to distinct-layer pairs where layer(j) != layer(i), or derangement
    when no fixed point is allowed).

    Here we compute the standard derangement-based leave-self-out histogram-preserving swap
    within each stratum of size >= 2 (each subject receives another subject's layer, never its own
    index), using 9,999 randomizations + observed = 10,000 ranks, matching Section 3's protocol.
    """
    by_st: dict[str, list[int]] = defaultdict(list)
    for i, st in enumerate(strata):
        by_st[st].append(i)
    active_strata = {st: idxs for st, idxs in by_st.items() if len(idxs) >= 2}
    active_idxs = sorted(i for idxs in active_strata.values() for i in idxs)
    if not active_idxs:
        return {"n_active_subjects": 0, "matching_gain": 0.0, "p_one_sided": 1.0, "p_two_sided": 1.0}

    cells = sorted(chosen_layers[subject_keys[active_idxs[0]]].keys())
    obs_vals = []
    for i in active_idxs:
        sk = subject_keys[i]
        obs_vals.append(float(np.mean([endpoint_map[(sk, c, chosen_layers[sk][c])] for c in cells])))
    obs_mean = float(np.mean(obs_vals))

    # Pre-index strata local arrays for fast vectorized sampling
    rng = np.random.default_rng(seed)
    n_rand = draws - 1
    null_means = np.empty(n_rand, dtype=np.float64)

    def _derange(n: int) -> np.ndarray:
        # Random derangement (no index maps to itself) via Sattolo/rejection
        arr = np.arange(n)
        while True:
            p = rng.permutation(n)
            if not np.any(p == arr):
                return p

    # Build lookup [n_active, n_cells] per donor index
    st_groups = []
    for st in sorted(active_strata):
        idxs = active_strata[st]
        m = len(idxs)
        mat = np.empty((m, m), dtype=np.float64)  # mat[a, b] = mean across cells of subj a using donor b's layer
        for a_i, ia in enumerate(idxs):
            ska = subject_keys[ia]
            for b_i, ib in enumerate(idxs):
                skb = subject_keys[ib]
                mat[a_i, b_i] = float(np.mean([endpoint_map[(ska, c, chosen_layers[skb][c])] for c in cells]))
        st_groups.append((m, mat))

    total_n = sum(m for m, _ in st_groups)
    for d_i in range(n_rand):
        s_val = 0.0
        for m, mat in st_groups:
            perm = _derange(m)
            s_val += float(mat[np.arange(m), perm].sum())
        null_means[d_i] = s_val / total_n

    null_mean = float(null_means.mean())
    gain = obs_mean - null_mean
    # Exact rank p-value with observed included (9,999 randomizations + observed = 10,000)
    ge = int(np.sum(null_means >= obs_mean)) + 1
    p1 = ge / draws
    abs_ge = int(np.sum(np.abs(null_means - null_mean) >= abs(gain))) + 1
    p2 = abs_ge / draws
    ci_lo, ci_hi = np.percentile(obs_mean - null_means, [2.5, 97.5])
    return {
        "n_active_subjects": total_n,
        "n_active_strata": len(st_groups),
        "excluded_singletons": len(subject_keys) - total_n,
        "observed_mean": obs_mean,
        "null_mean": null_mean,
        "matching_gain": gain,
        "ci95_vs_null": [float(ci_lo), float(ci_hi)],
        "p_one_sided": float(p1),
        "p_two_sided": float(p2),
    }


def _eval_rows(
    datasets: tuple[str, ...],
    models: tuple[str, ...],
    editors: tuple[str, ...],
    method: str,
    plans_cache: dict,
    ep_cache: dict,
) -> list[dict[str, Any]]:
    rows = []
    for ds in datasets:
        for tag in models:
            for ed in editors:
                plans = plans_cache[(ds, tag, ed)]
                ep = ep_cache[(ds, tag, ed)]
                for cid in sorted(plans):
                    l = plans[cid].get(method)
                    if l is None:
                        l = plans[cid]["Native"]
                    r = ep[(cid, int(l))]
                    rows.append({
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
                    })
    return rows


def _summarize_methods(
    datasets: tuple[str, ...],
    models: tuple[str, ...],
    editors: tuple[str, ...],
    methods: tuple[str, ...],
    plans_cache: dict,
    ep_cache: dict,
) -> dict[str, dict[str, Any]]:
    out = {}
    for m in methods:
        rows = _eval_rows(datasets, models, editors, m, plans_cache, ep_cache)
        by_ds: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_ds[r["dataset"]].append(r)

        def _eq(f: str) -> float:
            return float(np.mean([float(np.mean([r[f] for r in by_ds[ds]])) for ds in datasets]))

        out[m] = {
            "H": _eq("h_score"),
            "Eff": _eq("eff"),
            "Gen": _eq("gen"),
            "Loc": _eq("loc"),
            "KR": _eq("kr"),
            "mean_layer": _eq("layer"),
            "n_instances": len(rows),
        }
    return out


def _paired(
    datasets: tuple[str, ...],
    models: tuple[str, ...],
    editors: tuple[str, ...],
    ma: str,
    mb: str,
    plans_cache: dict,
    ep_cache: dict,
    field: str = "h_score",
) -> dict[str, Any]:
    ra = _eval_rows(datasets, models, editors, ma, plans_cache, ep_cache)
    rb = _eval_rows(datasets, models, editors, mb, plans_cache, ep_cache)
    aa = aggregate_subject_means(ra, value_field=field)
    ab = aggregate_subject_means(rb, value_field=field)
    reca = [{"dataset": k[0], "case_id": k[1], field: v} for k, v in aa.items()]
    recb = [{"dataset": k[0], "case_id": k[1], field: v} for k, v in ab.items()]
    keys, va, vb = align_by_subject(reca, recb, value_field=field)
    strata = [k[0] for k in keys] if len(datasets) > 1 else None
    return stratified_paired_inference(keys, va, vb, strata=strata, draws=10_000, seed=2027)


def _matching_tests(
    datasets: tuple[str, ...],
    models: tuple[str, ...],
    editors: tuple[str, ...],
    method: str,
    plans_cache: dict,
    ep_cache: dict,
    strata_by_ds: dict[str, dict[str, str]],
    *,
    stratum_mode: str = "relation",
) -> dict[str, Any]:
    subjs: list[tuple[str, str]] = []
    strata: list[str] = []
    chosen: dict[tuple[str, str], dict[tuple[str, str], int]] = {}
    ep_map: dict[tuple[tuple[str, str], tuple[str, str], int], float] = {}

    for ds in datasets:
        cids = sorted(plans_cache[(ds, models[0], editors[0])].keys())
        for cid in cids:
            sk = (ds, cid)
            subjs.append(sk)
            st = strata_by_ds[ds][cid] if stratum_mode == "relation" else ds
            strata.append(st)
            chosen[sk] = {}
            for tag in models:
                for ed in editors:
                    l = plans_cache[(ds, tag, ed)][cid][method]
                    chosen[sk][(tag, ed)] = int(l if l is not None else plans_cache[(ds, tag, ed)][cid]["Native"])
        # Populate endpoint map for all layers present in ep_cache
        for tag in models:
            for ed in editors:
                for (cid, l), r in ep_cache[(ds, tag, ed)].items():
                    ep_map[((ds, cid), (tag, ed), int(l))] = float(r["h_score"])

    ord_perm = ordinary_stratum_permutation(subjs, strata, chosen, ep_map, draws=10_000, seed=2027)
    lso_swap = _leave_self_out_conditional_swap(subjs, strata, chosen, ep_map, draws=10_000, seed=2027)
    return {"ordinary_permutation": ord_perm, "conditional_layer_swap": lso_swap}


def main() -> None:
    plans_cache: dict = {}
    ep_cache: dict = {}
    strata_by_ds: dict[str, dict[str, str]] = {}

    avail_datasets = []
    for ds in ALL_P21_DATASETS:
        if all((LOC_DIR / f"oprank_{ds}_{tag}.jsonl").exists() for tag in MODELS):
            avail_datasets.append(ds)

    for ds in avail_datasets:
        payload = load_dataset_payload(ds)
        strata_by_ds[ds] = {str(r["case_id"]): str(r.get("relation_id", ds)) for r in payload["test"]}
        for tag in MODELS:
            for ed in ALL_EDITORS:
                plans_cache[(ds, tag, ed)] = _load_merged_plans(ds, tag, ed)
                ep_cache[(ds, tag, ed)] = _load_merged_endpoints(ds, tag, ed)

    report: dict[str, Any] = {"available_datasets": avail_datasets}

    # 1. Per-dataset & group summaries
    groups = [
        ("cf_sealed_2ed", ("cf_sealed",), PRIMARY_EDITORS),
        ("wiki_cf_2ed", ("wiki_cf",), PRIMARY_EDITORS),
        ("wiki_recent_2ed", ("wiki_recent",), PRIMARY_EDITORS),
        ("zsre_2ed", ("zsre",), PRIMARY_EDITORS),
        ("knowedit_2ed", KNOWEDIT_DATASETS, PRIMARY_EDITORS),
        ("knowedit_r_rome_ae", KNOWEDIT_DATASETS, R_ROME_REPLACEMENT),
        ("knowedit_r_rome_only", KNOWEDIT_DATASETS, ("r_rome",)),
        ("cf_sealed_r_rome_ae", ("cf_sealed",), R_ROME_REPLACEMENT),
        ("all4_m1_2ed", M1_DATASETS, PRIMARY_EDITORS),
    ]
    if "cf_confirm" in avail_datasets:
        groups.extend([
            ("cf_confirm_2ed", ("cf_confirm",), PRIMARY_EDITORS),
            ("cf_confirm_r_rome_ae", ("cf_confirm",), R_ROME_REPLACEMENT),
        ])
    if "zsre_confirm" in avail_datasets:
        groups.extend([
            ("zsre_confirm_2ed", ("zsre_confirm",), PRIMARY_EDITORS),
            ("zsre_confirm_r_rome_ae", ("zsre_confirm",), R_ROME_REPLACEMENT),
        ])

    all_m = (*MAIN_METHODS, *ABLATION_METHODS)
    report["summaries"] = {}
    for gname, dss, eds in groups:
        if all(ds in avail_datasets for ds in dss):
            report["summaries"][gname] = _summarize_methods(dss, MODELS, eds, all_m, plans_cache, ep_cache)

    # 2. Paired comparator & ablation tests (with exact Holm-Bonferroni)
    comp_fam = ("Strong-Fixed", "Native", "Random", "CT", "WilKE", "FiDAL-down@1", "LGA", "ROS-Unit-AllL")
    report["paired_comparators"] = {}
    report["paired_ablations"] = {}
    report["source_of_gain"] = {}

    test_scopes = [
        ("cf_sealed", ("cf_sealed",)),
        ("wiki_cf", ("wiki_cf",)),
        ("wiki_recent", ("wiki_recent",)),
        ("zsre", ("zsre",)),
        ("knowedit", KNOWEDIT_DATASETS),
        ("cf_confirm", ("cf_confirm",)),
        ("zsre_confirm", ("zsre_confirm",)),
    ]
    for sname, dss in test_scopes:
        if not all(ds in avail_datasets for ds in dss):
            continue
        # Comparators
        c_res = {b: _paired(dss, MODELS, PRIMARY_EDITORS, "OpRank-AllL", b, plans_cache, ep_cache) for b in comp_fam}
        c_ph = holm_bonferroni({b: c_res[b]["p_two_sided"] for b in comp_fam})
        for b in comp_fam:
            c_res[b]["p_holm8"] = c_ph[b]
        report["paired_comparators"][sname] = c_res

        # Ablations
        a_res = {a: _paired(dss, MODELS, PRIMARY_EDITORS, "OpRank-AllL", a, plans_cache, ep_cache) for a in ABLATION_METHODS}
        a_ph = holm_bonferroni({a: a_res[a]["p_two_sided"] for a in ABLATION_METHODS})
        for a in ABLATION_METHODS:
            a_res[a]["p_holm5"] = a_ph[a]
        report["paired_ablations"][sname] = a_res

        # Source-of-gain: OpRank-AllL vs OpRank-Static, OpRank-Modal-Static, and OpRank-Static vs Random/SF
        report["source_of_gain"][sname] = {
            "OpRank_vs_OpRankStatic": _paired(dss, MODELS, PRIMARY_EDITORS, "OpRank-AllL", "OpRank-Static", plans_cache, ep_cache),
            "OpRank_vs_OpRankModal": _paired(dss, MODELS, PRIMARY_EDITORS, "OpRank-AllL", "OpRank-Modal-Static", plans_cache, ep_cache),
            "OpRankStatic_vs_Random": _paired(dss, MODELS, PRIMARY_EDITORS, "OpRank-Static", "Random", plans_cache, ep_cache),
            "OpRankStatic_vs_SF": _paired(dss, MODELS, PRIMARY_EDITORS, "OpRank-Static", "Strong-Fixed", plans_cache, ep_cache),
            "OpRankStatic_vs_ROS": _paired(dss, MODELS, PRIMARY_EDITORS, "OpRank-Static", "ROS-Unit-AllL", plans_cache, ep_cache),
        }

    # 3. Exact Request-Level Matching (Conditional Layer Swap + Ordinary Permutation)
    report["matching"] = {}
    for sname, dss, mode in [
        ("cf_sealed_within_rel", ("cf_sealed",), "relation"),
        ("knowedit_within_ds", KNOWEDIT_DATASETS, "dataset"),
        ("wiki_cf_global", ("wiki_cf",), "dataset"),
        ("wiki_recent_global", ("wiki_recent",), "dataset"),
        ("zsre_global", ("zsre",), "dataset"),
        ("cf_confirm_within_rel", ("cf_confirm",), "relation"),
        ("zsre_confirm_global", ("zsre_confirm",), "dataset"),
    ]:
        if all(ds in avail_datasets for ds in dss):
            report["matching"][sname] = {
                "OpRank-AllL": _matching_tests(dss, MODELS, PRIMARY_EDITORS, "OpRank-AllL", plans_cache, ep_cache, strata_by_ds, stratum_mode=mode),
                "ROS-Unit-AllL": _matching_tests(dss, MODELS, PRIMARY_EDITORS, "ROS-Unit-AllL", plans_cache, ep_cache, strata_by_ds, stratum_mode=mode),
            }

    # 4. Per-cell H breakdown across all available datasets
    report["per_cell"] = {}
    for ds in avail_datasets:
        report["per_cell"][ds] = {}
        for tag in MODELS:
            for ed in PRIMARY_EDITORS:
                cell = f"{tag}__{ed}"
                report["per_cell"][ds][cell] = _summarize_methods((ds,), (tag,), (ed,), MAIN_METHODS, plans_cache, ep_cache)

    # 5. OpRank-Static layers summary
    report["oprank_static_layers"] = {
        tag: json.loads((LOC_DIR / f"oprank_static_{tag}.json").read_text())
        for tag in MODELS
        if (LOC_DIR / f"oprank_static_{tag}.json").exists()
    }

    # 6. Unified efficiency summary if present
    eff_dir = P21_OUT_DIR / "efficiency"
    if eff_dir.exists():
        report["unified_efficiency"] = {
            tag: json.loads((eff_dir / f"unified_efficiency_{tag}.json").read_text())
            for tag in MODELS
            if (eff_dir / f"unified_efficiency_{tag}.json").exists()
        }

    out_json = P21_OUT_DIR / "oprank_complete_report.json"
    atomic_write(out_json, lambda s, b=json.dumps(report, indent=2).encode(): s.write(b))

    # Write concise human-readable Markdown summary
    md = ["# Phase 21 OpRank-AllL Complete Evaluation Report", ""]
    for gname in ("cf_sealed_2ed", "wiki_cf_2ed", "wiki_recent_2ed", "zsre_2ed", "knowedit_2ed", "cf_confirm_2ed", "zsre_confirm_2ed"):
        if gname not in report["summaries"]:
            continue
        md.append(f"## {gname}")
        md.append("| Method | Eff | Gen | Loc | KR | H | Mean Layer |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in MAIN_METHODS:
            v = report["summaries"][gname][m]
            md.append(f"| {m} | {v['Eff']:.4f} | {v['Gen']:.4f} | {v['Loc']:.4f} | {v['KR']:.4f} | **{v['H']:.4f}** | {v['mean_layer']:.2f} |")
        md.append("")
    md.append("## Mechanism Ablations (OpRank-AllL − Ablation)")
    for sname in ("cf_sealed", "knowedit", "cf_confirm", "zsre_confirm"):
        if sname not in report["paired_ablations"]:
            continue
        md.append(f"### {sname}")
        md.append("| Ablation | ΔH | 95% CI | raw p | Holm p5 |")
        md.append("|---|---:|---|---:|---:|")
        for a, d in report["paired_ablations"][sname].items():
            md.append(f"| {a} | {d['delta']:+.4f} | [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {d['p_two_sided']:.4f} | {d['p_holm5']:.4f} |")
        md.append("")
    md.append("## Source of Gain & Request-Level Matching")
    for sname, d in report["matching"].items():
        md.append(f"- **{sname}**:")
        for m in ("OpRank-AllL", "ROS-Unit-AllL"):
            op = d[m]["ordinary_permutation"]
            ls = d[m]["conditional_layer_swap"]
            md.append(
                f"  - `{m}`: Ordinary Perm gain={op['matching_gain']:+.4f} (p1={op['p_one_sided']:.4f}, p2={op['p_two_sided']:.4f}) | "
                f"Conditional Swap gain={ls['matching_gain']:+.4f} (p1={ls['p_one_sided']:.4f}, p2={ls['p_two_sided']:.4f})"
            )

    out_md = P21_OUT_DIR / "oprank_complete_report.md"
    atomic_write(out_md, lambda s, b=("\n".join(md) + "\n").encode(): s.write(b))
    print(f"[ok] Saved {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
