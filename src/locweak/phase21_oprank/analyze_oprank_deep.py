"""Comprehensive deep statistical analysis for OpRank (Sections 1-5 of Phase 16+ plan).

Produces:
  - results/phase21_oprank/SCREENING_OVERLAP_AUDIT.json (independent audit of 10 CF-Conf screening cases + n=190 sensitivity)
  - results/phase21_oprank/deep_analysis_report.json
  - results/phase21_oprank/deep_analysis_report.md

Covers:
  1. Multi-bank OpRank-Static stability (if multibank outputs exist on disk)
  2. Dynamic vs Static (AllL - Static) by model, editor, dataset + sub-metric decomposition (Eff, Gen, Loc, KR, H=0%) + interaction test
  3. Editor-stratified (ROME vs AlphaEdit), LOMO, LOMEO, and Static+Dynamic gain attribution
  4. Editor-stratified mechanism ablations (ROME vs AlphaEdit) + bare-delivery vs direction analysis
  5. Complete Eff/Gen/Loc/KR/H/H=0% tables + FiDAL-all@1 sensitivity + same-subject locality diagnostics
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..assets import read_json
from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS
from ..phase4_utils import atomic_write, file_sha, norm_text
from ..phase16_eval.stats import holm_bonferroni, stratified_paired_inference
from .analyze_oprank import (
    ABLATION_METHODS,
    MAIN_METHODS,
    MODELS,
    PRIMARY_EDITORS,
    _load_merged_endpoints,
    _load_merged_plans,
)
from .prepare_m2_splits import M2_PREP_DIR, P21_OUT_DIR
from .run_m1_m2_locators import load_dataset_payload

MB_DIR = P21_OUT_DIR / "multibank"
MB_MANIFEST = ROOT / "data/phase21_oprank/multibank_manifest.json"
SEED = 2027


def _load_all_plans_and_eps() -> tuple[dict, dict]:
    datasets = ("cf_sealed", "wiki_cf", "wiki_recent", "zsre", "cf_confirm", "zsre_confirm")
    plans: dict[tuple[str, str, str], dict[str, dict[str, int | None]]] = {}
    eps: dict[tuple[str, str, str], dict[tuple[str, int], dict[str, Any]]] = {}
    for ds in datasets:
        for m in MODELS:
            for ed in ("rome", "alphaedit", "r_rome"):
                plans[(ds, m, ed)] = _load_merged_plans(ds, m, ed)
                ep = _load_merged_endpoints(ds, m, ed)
                # Also merge any multibank endpoints if present
                mb_ep = MB_DIR / "endpoints" / f"{ds}_{m}_{ed}.jsonl"
                if mb_ep.exists():
                    for ln in mb_ep.read_text().splitlines():
                        if ln.strip():
                            o = json.loads(ln)
                            ep[(str(o["case_id"]), int(o["layer"]))] = o
                eps[(ds, m, ed)] = ep
    return plans, eps


def _subject_metric_vectors(
    datasets: tuple[str, ...],
    models: tuple[str, ...],
    editors: tuple[str, ...],
    method: str,
    plans: dict,
    eps: dict,
    metric: str = "h_score",
    exclude_ids: set[str] | None = None,
    layer_override: dict[tuple[str, str, str], int] | None = None,
) -> tuple[list[tuple[str, str]], list[str], np.ndarray]:
    """Return aligned (keys=[(ds, cid)], strata=[ds], values=mean across (model, editor))."""
    keys: list[tuple[str, str]] = []
    strata: list[str] = []
    vals: list[float] = []
    for ds in datasets:
        payload = load_dataset_payload(ds)
        cids = [str(r["case_id"]) for r in payload["test"]]
        for cid in cids:
            if exclude_ids and cid in exclude_ids:
                continue
            cell_vals = []
            for m in models:
                for ed in editors:
                    if layer_override is not None:
                        l = layer_override[(ds, m, ed)]
                    else:
                        l = plans[(ds, m, ed)][cid][method]
                    rec = eps[(ds, m, ed)][(cid, int(l))]
                    if metric == "zero_h":
                        cell_vals.append(1.0 if float(rec["h_score"]) == 0.0 else 0.0)
                    else:
                        cell_vals.append(float(rec[metric]))
            keys.append((ds, cid))
            strata.append(ds)
            vals.append(float(np.mean(cell_vals)))
    return keys, strata, np.asarray(vals, dtype=np.float64)


def _paired_diff(
    datasets: tuple[str, ...],
    models: tuple[str, ...],
    editors: tuple[str, ...],
    method_a: str,
    method_b: str,
    plans: dict,
    eps: dict,
    metric: str = "h_score",
    exclude_ids: set[str] | None = None,
) -> dict[str, Any]:
    keys, strata, va = _subject_metric_vectors(datasets, models, editors, method_a, plans, eps, metric, exclude_ids)
    _, _, vb = _subject_metric_vectors(datasets, models, editors, method_b, plans, eps, metric, exclude_ids)
    st_arg = strata if len(set(strata)) > 1 else None
    res = stratified_paired_inference(keys, va, vb, strata=st_arg, draws=10000, seed=SEED)
    return {
        "n": int(len(va)),
        "mean_a": float(va.mean()),
        "mean_b": float(vb.mean()),
        "delta": float(res["delta"]),
        "ci95": [float(res["ci95"][0]), float(res["ci95"][1])],
        "p_two_sided": float(res["p_two_sided"]),
    }


def build_screening_overlap_audit(plans: dict, eps: dict) -> dict[str, Any]:
    """Independently audit historical root + nested screening logs vs confirmation splits."""
    cf_conf = read_json(M2_PREP_DIR / "cf_confirm.json")["test"]
    zs_conf = read_json(M2_PREP_DIR / "zsre_confirm.json")["test"]

    cf_by_id = {str(r["case_id"]).replace("cf_confirm_", ""): r for r in cf_conf}
    cf_by_subj = {norm_text(r["subject"]): r for r in cf_conf}
    zs_by_id = {str(r["case_id"]).replace("zsre_confirm_", ""): r for r in zs_conf}
    zs_by_subj = {norm_text(r["subject"]): r for r in zs_conf}

    # Scan ALL prior phase jsonl files (excluding current phase21_oprank & non-factual logs)
    prior_files = sorted({
        p for p in list(ROOT.glob("results/phase*/*.jsonl")) + list(ROOT.glob("results/phase*/**/*.jsonl"))
        if not str(p.relative_to(ROOT)).startswith("results/phase21_oprank/")
        and not any(tok in str(p.relative_to(ROOT)).lower() for tok in ("code", "safety", "safeedit", "mmlu"))
    })
    screen_hits: dict[str, list[dict[str, str]]] = defaultdict(list)
    edit_hits: dict[str, list[str]] = defaultdict(list)
    zs_screen_hits: dict[str, list[dict[str, str]]] = defaultdict(list)
    zs_edit_hits: dict[str, list[str]] = defaultdict(list)
    for p in prior_files:
        rel = str(p.relative_to(ROOT))
        is_screen = "screen" in p.name.lower()
        for ln_no, ln in enumerate(p.read_text().splitlines(), 1):
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            raw_id = None
            for k in ("case_id", "id", "request_id"):
                if o.get(k) is not None:
                    s = str(o[k])
                    for pref in ("cf_sealed_", "cf_confirm_", "cf_", "counterfact_", "zsre_confirm_", "zsre_"):
                        if s.startswith(pref):
                            s = s[len(pref):]
                    raw_id = s
                    break
            subj = norm_text(str(o.get("subject", "")))
            matched_cid = None
            match_type = None
            if raw_id and raw_id in cf_by_id and "zsre" not in rel.lower():
                matched_cid = str(cf_by_id[raw_id]["case_id"])
                match_type = "exact_id"
            elif subj and subj in cf_by_subj:
                matched_cid = str(cf_by_subj[subj]["case_id"])
                match_type = f"subject_alt_id({raw_id})"
            if matched_cid:
                if is_screen:
                    screen_hits[matched_cid].append({"file": rel, "line": str(ln_no), "match": match_type})
                else:
                    edit_hits[matched_cid].append(f"{rel}:{ln_no}")
            z_cid = None
            z_type = None
            if raw_id and raw_id in zs_by_id and "zsre" in rel.lower():
                z_cid = str(zs_by_id[raw_id]["case_id"])
                z_type = "exact_id"
            elif subj and subj in zs_by_subj:
                z_cid = str(zs_by_subj[subj]["case_id"])
                z_type = f"subject({raw_id})"
            if z_cid:
                if is_screen:
                    zs_screen_hits[z_cid].append({"file": rel, "line": str(ln_no), "match": z_type})
                else:
                    zs_edit_hits[z_cid].append(f"{rel}:{ln_no}")

    # Also match via raw CounterFact id -> subject lookup for screening logs lacking subject field
    raw_cf = read_json(ROOT / "data/counterfact.json") if (ROOT / "data/counterfact.json").exists() else []
    if not raw_cf:
        from ..empirical.config import COUNTERFACT_PATH
        raw_cf = read_json(COUNTERFACT_PATH)
    id_to_subj = {str(r["case_id"]): norm_text(r["requested_rewrite"]["subject"]) for r in raw_cf}
    for p in prior_files:
        rel = str(p.relative_to(ROOT))
        is_screen = "screen" in p.name.lower()
        for ln_no, ln in enumerate(p.read_text().splitlines(), 1):
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            for k in ("case_id", "id", "request_id"):
                if o.get(k) is not None:
                    s = str(o[k])
                    for pref in ("cf_sealed_", "cf_confirm_", "cf_", "counterfact_"):
                        if s.startswith(pref):
                            s = s[len(pref):]
                    if s in id_to_subj and id_to_subj[s] in cf_by_subj:
                        matched_cid = str(cf_by_subj[id_to_subj[s]]["case_id"])
                        if matched_cid not in screen_hits and is_screen:
                            screen_hits[matched_cid].append({"file": rel, "line": str(ln_no), "match": f"raw_id_to_subj({s})"})
                        elif not is_screen and matched_cid not in edit_hits:
                            edit_hits[matched_cid].append(f"{rel}:{ln_no}")

    excl_10 = set(screen_hits.keys())
    sens_190 = {}
    comps = ("Strong-Fixed", "Native", "Random", "CT", "WilKE", "FiDAL-down@1", "LGA", "ROS-Unit-AllL")
    raw_ps = {}
    for c in comps:
        st = _paired_diff(("cf_confirm",), MODELS, PRIMARY_EDITORS, "OpRank-AllL", c, plans, eps, exclude_ids=excl_10)
        sens_190[c] = st
        raw_ps[c] = st["p_two_sided"]
    holm_ps = holm_bonferroni(raw_ps)
    for c in comps:
        sens_190[c]["p_holm8"] = float(holm_ps[c])

    sens_190["OpRankAllL_vs_OpRankStatic"] = _paired_diff(
        ("cf_confirm",), MODELS, PRIMARY_EDITORS, "OpRank-AllL", "OpRank-Static", plans, eps, exclude_ids=excl_10
    )
    sens_190["OpRankStatic_vs_SF"] = _paired_diff(
        ("cf_confirm",), MODELS, PRIMARY_EDITORS, "OpRank-Static", "Strong-Fixed", plans, eps, exclude_ids=excl_10
    )

    audit = {
        "purpose": "Independent audit of historical base-model screening logs vs frozen CF-Confirm & ZsRE-Confirm",
        "code_sha256_complete": {
            rel: file_sha(ROOT / rel)
            for rel in (
                "src/locweak/phase21_oprank/oprank_frozen.py",
                "src/locweak/phase21_oprank/prepare_m2_splits.py",
                "src/locweak/phase21_oprank/run_m1_m2_locators.py",
                "src/locweak/phase21_oprank/analyze_oprank.py",
                "src/locweak/phase21_oprank/run_multibank_stability.py",
                "src/locweak/phase21_oprank/run_fixed_efficiency.py",
            )
            if (ROOT / rel).exists()
        },
        "cf_confirm_n_total": len(cf_conf),
        "cf_confirm_prior_screening_cases": sorted(excl_10),
        "cf_confirm_prior_screening_count": len(excl_10),
        "cf_confirm_prior_edit_count": len(edit_hits),
        "zsre_confirm_n_total": len(zs_conf),
        "zsre_confirm_prior_screening_count": len(zs_screen_hits),
        "zsre_confirm_prior_edit_count": len(zs_edit_hits),
        "n_prior_files_scanned": len(prior_files),
        "cf_confirm_screening_details": {k: v[:3] for k, v in sorted(screen_hits.items())},
        "cf_confirm_n190_sensitivity": sens_190,
    }
    out = P21_OUT_DIR / "SCREENING_OVERLAP_AUDIT.json"
    atomic_write(out, lambda s, b=json.dumps(audit, indent=2).encode(): s.write(b))
    print(f"[ok] Wrote {out} (screen_hits={len(excl_10)}, edit_hits={len(edit_hits)})", flush=True)
    return audit


def analyze_dynamic_vs_static(plans: dict, eps: dict) -> dict[str, Any]:
    """Section 2: Per-model, per-editor, per-dataset AllL - Static + sub-metric decomposition + interaction."""
    regimes = {
        "cf_sealed": ("cf_sealed",),
        "wiki_cf": ("wiki_cf",),
        "wiki_recent": ("wiki_recent",),
        "zsre": ("zsre",),
        "knowedit": ("wiki_cf", "wiki_recent", "zsre"),
        "cf_confirm": ("cf_confirm",),
        "zsre_confirm": ("zsre_confirm",),
    }
    out: dict[str, Any] = {"by_model": {}, "by_model_editor": {}, "interaction_nonllama_vs_llama": {}}
    for rname, dss in regimes.items():
        out["by_model"][rname] = {}
        for m in MODELS:
            m_res = {}
            for met in ("h_score", "eff", "gen", "loc", "kr", "zero_h"):
                m_res[met] = _paired_diff(dss, (m,), PRIMARY_EDITORS, "OpRank-AllL", "OpRank-Static", plans, eps, metric=met)
            out["by_model"][rname][m] = m_res

        # Per model x editor (H only + sub-metric deltas)
        out["by_model_editor"][rname] = {}
        for m in MODELS:
            for ed in PRIMARY_EDITORS:
                out["by_model_editor"][rname][f"{m}__{ed}"] = {
                    met: _paired_diff(dss, (m,), (ed,), "OpRank-AllL", "OpRank-Static", plans, eps, metric=met)
                    for met in ("h_score", "eff", "gen", "loc", "kr", "zero_h")
                }

        # Formal interaction test: (AllL - Static) on non-Llama (GPT-J + Qwen mean) minus (AllL - Static) on Llama
        keys_i, strata, nl_a = _subject_metric_vectors(dss, ("gpt-j-6b", "qwen3-8B"), PRIMARY_EDITORS, "OpRank-AllL", plans, eps)
        _, _, nl_s = _subject_metric_vectors(dss, ("gpt-j-6b", "qwen3-8B"), PRIMARY_EDITORS, "OpRank-Static", plans, eps)
        _, _, ll_a = _subject_metric_vectors(dss, ("llama3.1",), PRIMARY_EDITORS, "OpRank-AllL", plans, eps)
        _, _, ll_s = _subject_metric_vectors(dss, ("llama3.1",), PRIMARY_EDITORS, "OpRank-Static", plans, eps)
        d_nl = nl_a - nl_s
        d_ll = ll_a - ll_s
        st_arg = strata if len(set(strata)) > 1 else None
        inter = stratified_paired_inference(keys_i, d_nl, d_ll, strata=st_arg, draws=10000, seed=SEED)
        nl_test = stratified_paired_inference(keys_i, nl_a, nl_s, strata=st_arg, draws=10000, seed=SEED)
        ll_test = stratified_paired_inference(keys_i, ll_a, ll_s, strata=st_arg, draws=10000, seed=SEED)
        out["interaction_nonllama_vs_llama"][rname] = {
            "non_llama_alll_minus_static": {"delta": float(nl_test["delta"]), "ci95": [float(nl_test["ci95"][0]), float(nl_test["ci95"][1])], "p": float(nl_test["p_two_sided"])},
            "llama_alll_minus_static": {"delta": float(ll_test["delta"]), "ci95": [float(ll_test["ci95"][0]), float(ll_test["ci95"][1])], "p": float(ll_test["p_two_sided"])},
            "interaction_diff": {"delta": float(inter["delta"]), "ci95": [float(inter["ci95"][0]), float(inter["ci95"][1])], "p": float(inter["p_two_sided"])},
        }
    return out


def analyze_editor_dependence_and_lomo(plans: dict, eps: dict) -> dict[str, Any]:
    """Section 3: Editor-stratified, LOMO, LOMEO, and Static+Dynamic gain attribution."""
    regimes = {
        "cf_sealed": ("cf_sealed",),
        "knowedit": ("wiki_cf", "wiki_recent", "zsre"),
        "cf_confirm": ("cf_confirm",),
        "zsre_confirm": ("zsre_confirm",),
    }
    baselines = ("Random", "LGA", "FiDAL-down@1", "FiDAL-all@1", "CT", "WilKE", "Native", "ROS-Unit-AllL", "Strong-Fixed")
    out: dict[str, Any] = {
        "by_editor": {},
        "lomo": {},
        "lomeo_llama_ae_share": {},
        "gain_attribution": {},
    }

    for rname, dss in regimes.items():
        # 1. Editor-stratified (ROME only vs AlphaEdit only)
        out["by_editor"][rname] = {}
        for ed in PRIMARY_EDITORS:
            ed_res = {"means": {}, "alll_vs": {}, "static_vs": {}}
            for mname in ("Random", "LGA", "FiDAL-down@1", "FiDAL-all@1", "CT", "WilKE", "Native", "ROS-Unit-AllL", "OpRank-Static", "OpRank-AllL", "Strong-Fixed"):
                _, _, v = _subject_metric_vectors(dss, MODELS, (ed,), mname, plans, eps)
                ed_res["means"][mname] = float(v.mean())
            for b in baselines:
                ed_res["alll_vs"][b] = _paired_diff(dss, MODELS, (ed,), "OpRank-AllL", b, plans, eps)
                ed_res["static_vs"][b] = _paired_diff(dss, MODELS, (ed,), "OpRank-Static", b, plans, eps)
            out["by_editor"][rname][ed] = ed_res

        # 2. Leave-One-Model-Out (LOMO)
        out["lomo"][rname] = {}
        for drop_m in MODELS:
            kept = tuple(m for m in MODELS if m != drop_m)
            out["lomo"][rname][f"drop_{drop_m}"] = {
                b: _paired_diff(dss, kept, PRIMARY_EDITORS, "OpRank-AllL", b, plans, eps)
                for b in ("CT", "WilKE", "FiDAL-down@1", "LGA", "Native", "ROS-Unit-AllL", "OpRank-Static", "Strong-Fixed")
            }

        # 3. Leave-One-Model-Editor-Cell-Out (LOMEO) — exact % share of Llama-AlphaEdit
        all_cells = [(m, ed) for m in MODELS for ed in PRIMARY_EDITORS]
        out["lomeo_llama_ae_share"][rname] = {}
        for b in ("CT", "WilKE", "FiDAL-down@1", "LGA", "Native", "ROS-Unit-AllL"):
            # Full 6-cell delta
            full = _paired_diff(dss, MODELS, PRIMARY_EDITORS, "OpRank-AllL", b, plans, eps)
            # 5-cell mean excluding (llama3.1, alphaedit)
            keys5, strata, _ = _subject_metric_vectors(dss, MODELS, PRIMARY_EDITORS, "OpRank-AllL", plans, eps)
            va5, vb5 = [], []
            for ds in dss:
                for r in load_dataset_payload(ds)["test"]:
                    cid = str(r["case_id"])
                    c_a, c_b = [], []
                    for m, ed in all_cells:
                        if (m, ed) == ("llama3.1", "alphaedit"):
                            continue
                        la = plans[(ds, m, ed)][cid]["OpRank-AllL"]
                        lb = plans[(ds, m, ed)][cid][b]
                        c_a.append(float(eps[(ds, m, ed)][(cid, int(la))]["h_score"]))
                        c_b.append(float(eps[(ds, m, ed)][(cid, int(lb))]["h_score"]))
                    va5.append(float(np.mean(c_a)))
                    vb5.append(float(np.mean(c_b)))
            st_arg = strata if len(set(strata)) > 1 else None
            res5 = stratified_paired_inference(keys5, np.asarray(va5), np.asarray(vb5), strata=st_arg, draws=10000, seed=SEED)
            # Single-cell (llama3.1, alphaedit) delta
            lae = _paired_diff(dss, ("llama3.1",), ("alphaedit",), "OpRank-AllL", b, plans, eps)
            # Exact contribution share of Llama-AE to the 6-cell mean delta = (lae.delta / 6) / full.delta
            share = (lae["delta"] / 6.0) / full["delta"] if abs(full["delta"]) > 1e-9 else float("nan")
            out["lomeo_llama_ae_share"][rname][b] = {
                "full_6cell_delta": float(full["delta"]),
                "drop_llama_ae_5cell_delta": float(res5["delta"]),
                "drop_llama_ae_ci95": [float(res5["ci95"][0]), float(res5["ci95"][1])],
                "drop_llama_ae_p": float(res5["p_two_sided"]),
                "llama_ae_cell_delta": float(lae["delta"]),
                "llama_ae_share_of_total_gain": float(share),
            }

        # 4. Direct gain attribution: (AllL - Base) = (Static - Base) + (AllL - Static)
        out["gain_attribution"][rname] = {}
        dyn_res = _paired_diff(dss, MODELS, PRIMARY_EDITORS, "OpRank-AllL", "OpRank-Static", plans, eps)["delta"]
        for b in ("Random", "LGA", "FiDAL-down@1", "CT", "WilKE", "Native", "ROS-Unit-AllL"):
            tot = _paired_diff(dss, MODELS, PRIMARY_EDITORS, "OpRank-AllL", b, plans, eps)["delta"]
            stat = _paired_diff(dss, MODELS, PRIMARY_EDITORS, "OpRank-Static", b, plans, eps)["delta"]
            out["gain_attribution"][rname][b] = {
                "total_alll_minus_base": float(tot),
                "static_minus_base": float(stat),
                "dynamic_alll_minus_static": float(dyn_res),
                "static_share_pct": float(100.0 * stat / tot) if abs(tot) > 1e-9 else float("nan"),
            }
    return out


def analyze_ablations_by_editor(plans: dict, eps: dict) -> dict[str, Any]:
    """Section 4: Editor-stratified mechanism ablations (ROME vs AlphaEdit)."""
    regimes = {
        "cf_sealed": ("cf_sealed",),
        "knowedit": ("wiki_cf", "wiki_recent", "zsre"),
        "cf_confirm": ("cf_confirm",),
        "zsre_confirm": ("zsre_confirm",),
    }
    out: dict[str, Any] = {}
    for rname, dss in regimes.items():
        out[rname] = {}
        for ed in PRIMARY_EDITORS:
            raw_ps = {}
            ed_abls = {}
            for abl in ABLATION_METHODS:
                st = _paired_diff(dss, MODELS, (ed,), "OpRank-AllL", abl, plans, eps)
                ed_abls[abl] = st
                raw_ps[abl] = st["p_two_sided"]
            holm_map = holm_bonferroni(raw_ps)
            for abl in ABLATION_METHODS:
                ed_abls[abl]["p_holm5"] = float(holm_map[abl])
            out[rname][ed] = ed_abls
    return out


def analyze_full_submetrics(plans: dict, eps: dict) -> dict[str, Any]:
    """Section 5: Full Eff/Gen/Loc/KR/H/H=0% table across all 6 datasets + KnowEdit including FiDAL-all@1."""
    regimes = {
        "cf_sealed": ("cf_sealed",),
        "wiki_cf": ("wiki_cf",),
        "wiki_recent": ("wiki_recent",),
        "zsre": ("zsre",),
        "knowedit": ("wiki_cf", "wiki_recent", "zsre"),
        "cf_confirm": ("cf_confirm",),
        "zsre_confirm": ("zsre_confirm",),
    }
    methods = (
        "Random", "LGA", "FiDAL-down@1", "FiDAL-all@1", "CT", "WilKE", "Native",
        "ROS-Unit-AllL", "OpRank-Static", "OpRank-AllL", "Strong-Fixed",
    )
    out: dict[str, Any] = {}
    for rname, dss in regimes.items():
        out[rname] = {}
        for mname in methods:
            row = {}
            for met in ("eff", "gen", "loc", "kr", "h_score", "zero_h"):
                _, _, v = _subject_metric_vectors(dss, MODELS, PRIMARY_EDITORS, mname, plans, eps, metric=met)
                row[met] = float(v.mean())
            out[rname][mname] = row
    return out


def analyze_multibank_if_ready(plans: dict, eps: dict) -> dict[str, Any] | None:
    """Section 1: Multi-bank OpRank-Static stability summary (when bank locate + endpoints are present)."""
    sb_files = [MB_DIR / f"static_banks_{m}.json" for m in MODELS]
    if not all(p.exists() for p in sb_files):
        return None
    sbs = {m: read_json(MB_DIR / f"static_banks_{m}.json") for m in MODELS}
    out: dict[str, Any] = {"per_cell_layers": {}, "by_dataset": {}}
    for fam in ("cf", "zsre"):
        out["per_cell_layers"][fam] = {}
        for m in MODELS:
            for ed in PRIMARY_EDITORS:
                b0 = sbs[m][fam]["bank_00_orig"]["editors"][ed]
                b1_10 = [sbs[m][fam][f"bank_{b:02d}"]["editors"][ed] for b in range(1, 11)]
                layers = [x["selected_layer"] for x in b1_10]
                margins = [x["vote_margin"] for x in b1_10]
                ties = sum(1 for x in b1_10 if x["had_modal_tie"])
                out["per_cell_layers"][fam][f"{m}__{ed}"] = {
                    "orig_bank0_layer": b0["selected_layer"],
                    "orig_bank0_margin": b0["vote_margin"],
                    "orig_bank0_tie": b0["had_modal_tie"],
                    "bank1_10_layers": layers,
                    "bank1_10_margins": margins,
                    "n_ties_out_of_10": ties,
                    "unique_layers": sorted(set(layers)),
                }

    # Evaluate H for each bank 1..10 if endpoints exist
    for ds, fam in (("cf_sealed", "cf"), ("cf_confirm", "cf"), ("zsre", "zsre"), ("zsre_confirm", "zsre")):
        bank_h_list = []
        per_cell_h = defaultdict(list)
        missing_any = False
        for b in range(1, 11):
            override = {}
            for m in MODELS:
                for ed in PRIMARY_EDITORS:
                    l = int(sbs[m][fam][f"bank_{b:02d}"]["editors"][ed]["selected_layer"])
                    override[(ds, m, ed)] = l
                    # Check endpoint coverage
                    for r in load_dataset_payload(ds)["test"]:
                        if (str(r["case_id"]), l) not in eps[(ds, m, ed)]:
                            missing_any = True
                            break
            if not missing_any:
                _, _, vh = _subject_metric_vectors((ds,), MODELS, PRIMARY_EDITORS, "OpRank-Static", plans, eps, layer_override=override)
                bank_h_list.append(float(vh.mean()))
                for m in MODELS:
                    for ed in PRIMARY_EDITORS:
                        _, _, vc = _subject_metric_vectors((ds,), (m,), (ed,), "OpRank-Static", plans, eps, layer_override=override)
                        per_cell_h[f"{m}__{ed}"].append(float(vc.mean()))
        if bank_h_list and not missing_any:
            _, _, v_sf = _subject_metric_vectors((ds,), MODELS, PRIMARY_EDITORS, "Strong-Fixed", plans, eps)
            _, _, v_b0 = _subject_metric_vectors((ds,), MODELS, PRIMARY_EDITORS, "OpRank-Static", plans, eps)
            _, _, v_all = _subject_metric_vectors((ds,), MODELS, PRIMARY_EDITORS, "OpRank-AllL", plans, eps)
            arr = np.asarray(bank_h_list)
            out["by_dataset"][ds] = {
                "bank0_orig_H": float(v_b0.mean()),
                "alll_H": float(v_all.mean()),
                "sf_H": float(v_sf.mean()),
                "bank1_10_H": bank_h_list,
                "mean_H": float(arr.mean()),
                "sd_H": float(arr.std(ddof=1)),
                "min_H": float(arr.min()),
                "max_H": float(arr.max()),
                "delta_vs_sf": float(arr.mean() - v_sf.mean()),
                "per_cell_bank1_10_H": {
                    k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "min": float(min(v)), "max": float(max(v))}
                    for k, v in per_cell_h.items()
                },
            }
    return out


def main() -> None:
    plans, eps = _load_all_plans_and_eps()
    audit = build_screening_overlap_audit(plans, eps)
    dyn = analyze_dynamic_vs_static(plans, eps)
    ed_dep = analyze_editor_dependence_and_lomo(plans, eps)
    abls = analyze_ablations_by_editor(plans, eps)
    subm = analyze_full_submetrics(plans, eps)
    mb = analyze_multibank_if_ready(plans, eps)

    report = {
        "screening_overlap_audit": audit,
        "multibank_stability": mb,
        "dynamic_vs_static": dyn,
        "editor_dependence_and_lomo": ed_dep,
        "ablations_by_editor": abls,
        "full_submetrics": subm,
    }
    out_json = P21_OUT_DIR / "deep_analysis_report.json"
    atomic_write(out_json, lambda s, b=json.dumps(report, indent=2).encode(): s.write(b))

    # Print crisp executive summary to stdout
    print("\n=== 1. DYNAMIC VS STATIC (AllL - Static) BY MODEL ===")
    for ds in ("cf_sealed", "cf_confirm", "wiki_cf", "wiki_recent", "zsre", "zsre_confirm", "knowedit"):
        parts = []
        for m in MODELS:
            v = dyn["by_model"][ds][m]["h_score"]
            parts.append(f"{m[:5]}={v['delta']:+.4f}(p={v['p_two_sided']:.3f})")
        inter = dyn["interaction_nonllama_vs_llama"][ds]["interaction_diff"]
        print(f"  {ds:12s}: " + " | ".join(parts) + f" || NonLlama-Llama={inter['delta']:+.4f}(p={inter['p']:.4f})")

    print("\n=== 2. EDITOR-STRATIFIED (ROME vs AlphaEdit) OpRank-AllL & OpRank-Static ===")
    for ds in ("cf_sealed", "knowedit", "cf_confirm", "zsre_confirm"):
        for ed in PRIMARY_EDITORS:
            ms = ed_dep["by_editor"][ds][ed]["means"]
            print(f"  {ds:12s} {ed:9s}: SF={ms['Strong-Fixed']:.3f} AllL={ms['OpRank-AllL']:.3f} Stat={ms['OpRank-Static']:.3f} ROS={ms['ROS-Unit-AllL']:.3f} Nat={ms['Native']:.3f} Wil={ms['WilKE']:.3f} CT={ms['CT']:.3f} FiD={ms['FiDAL-down@1']:.3f}")

    print("\n=== 3. LOMEO: LLAMA-ALPHAEDIT SHARE OF GAIN ===")
    for ds in ("cf_sealed", "knowedit", "cf_confirm", "zsre_confirm"):
        row = []
        for b in ("CT", "WilKE", "FiDAL-down@1", "LGA", "ROS-Unit-AllL"):
            s = ed_dep["lomeo_llama_ae_share"][ds][b]
            row.append(f"{b[:4]}:6c={s['full_6cell_delta']:+.3f},5c={s['drop_llama_ae_5cell_delta']:+.3f}(p={s['drop_llama_ae_p']:.3f},sh={s['llama_ae_share_of_total_gain']*100:.0f}%)")
        print(f"  {ds:12s}: " + " | ".join(row))

    print("\n=== 4. ABLATIONS BY EDITOR (ROME vs AlphaEdit) ===")
    for ds in ("cf_confirm", "zsre_confirm", "knowedit"):
        for ed in PRIMARY_EDITORS:
            parts = [f"{a.replace('OpRank-','')[:8]}={abls[ds][ed][a]['delta']:+.3f}(pH={abls[ds][ed][a]['p_holm5']:.3f})" for a in ABLATION_METHODS]
            print(f"  {ds:12s} {ed:9s}: " + " | ".join(parts))

    print(f"\n[ok] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
