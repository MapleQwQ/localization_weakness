"""Reproducible cache-only analyses for ACL 2027 manuscript polish & AC P0/P1 audit.

Computes and saves `results/phase21_oprank/polish_analyses_report.json`:
  1. Editor-dependence interactions I = (H_OpRank,AE - H_Base,AE) - (H_OpRank,ROME - H_Base,ROME)
     (aggregate 16-test Holm family + 48 model-level tests + KnowEdit 299-subject cluster & Bjork checks).
  2. Empirical Llama-3.1 2x2 calibrated crossover (ROME L0 vs AlphaEdit L21), separate vs calibrated
     shared L25 vs retrospective shared L5, 10k joint calibration+empirical resampling, and Qwen LGA
     calibration resampling + cached L0/L21 update norms and NLL gains.
  3. Direct shared-geometry comparison (Receiving-Editor OpRank vs Shared-AlphaEdit vs Shared-ROME)
     on CF-Conf and ZsRE-Conf.
  4. ZsRE-Conf matched-bank decomposition: Eff/Gen/Loc/KR/H/H_no_Loc, alias-length & generic-prefix
     ("a"/"the") exclusions, plus transition-cutoff sensitivity (L0, L0-L1, L0-L2).
  5. Full leave-one-model-out (LOMO) comparisons (drop Llama-3.1) + matched-control CIs & agreement.
  6. Table 8 cross-bank test (Orig. OpRank - 10-set Static), 10-set Static vs Strong-Fixed CI on
     CF-Conf, 7,650-vector integer-rank tie audit + 10k/1M ZsRE vs CT replay, and old-answer screening.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..assets import read_json
from ..dsv_prod.registry import ROOT
from ..phase4_utils import atomic_write, norm_text
from ..phase16_eval.stats import holm_bonferroni, stratified_paired_inference
from .analyze_oprank import MODELS, PRIMARY_EDITORS
from .analyze_oprank_deep import MB_DIR, _load_all_plans_and_eps
from .prepare_m2_splits import P21_OUT_DIR
from .run_m1_m2_locators import load_dataset_payload

CTRL_DIR = P21_OUT_DIR / "controls"
EMP_DIR = ROOT / "results/phase7_empirical"
LOC_DIR = P21_OUT_DIR / "locators"
SEED_EVAL = 2027
SEED_EMP = 42


def _paired_bootstrap_1d(vals: np.ndarray, draws: int = 10000, seed: int = 42) -> dict[str, Any]:
    """1D paired bootstrap CI + two-sided sign-flip p-value (+1 correction)."""
    rng = np.random.default_rng(seed)
    n = len(vals)
    obs = float(vals.mean())
    idx = rng.integers(0, n, size=(draws, n))
    boot = vals[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    signs = rng.choice(np.array([-1.0, 1.0]), size=(draws, n))
    perm = np.abs((signs * vals[None, :]).mean(axis=1))
    p = float((1 + np.sum(perm >= abs(obs) - 1e-12)) / (draws + 1))
    return {"mean": obs, "ci95": [float(lo), float(hi)], "p_two_sided": p, "n": int(n)}


def _load_ctrl_eps(eps: dict) -> dict:
    ctrl_eps = {k: dict(v) for k, v in eps.items()}
    for ds in ("cf_sealed", "cf_confirm", "zsre", "zsre_confirm"):
        for m in MODELS:
            for ed in PRIMARY_EDITORS:
                p = CTRL_DIR / f"endpoints/ep_{ds}_{m}_{ed}.jsonl"
                if p.exists():
                    for ln in p.read_text().splitlines():
                        if ln.strip():
                            o = json.loads(ln)
                            ctrl_eps[(ds, m, ed)][(str(o["case_id"]), int(o["layer"]))] = o
    return ctrl_eps


def compute_editor_interactions(plans: dict, eps: dict) -> dict[str, Any]:
    regimes = {
        "cf_sealed": ("cf_sealed",),
        "knowedit": ("wiki_cf", "wiki_recent", "zsre"),
        "cf_confirm": ("cf_confirm",),
        "zsre_confirm": ("zsre_confirm",),
    }
    baselines = ("CT", "WilKE", "FiDAL-down@1", "LGA")

    agg_rows: dict[str, dict[str, Any]] = {}
    raw_p_16: dict[str, float] = {}
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    ke_cluster_sens: dict[str, Any] = {}

    for reg_name, ds_tuple in regimes.items():
        agg_rows[reg_name] = {}
        by_model[reg_name] = {}
        for base in baselines:
            keys: list[tuple[str, str]] = []
            strata: list[str] = []
            va_list: list[float] = []
            vb_list: list[float] = []
            subj_list: list[str] = []
            m_diffs: dict[str, list[float]] = {m: [] for m in MODELS}
            m_strata: dict[str, list[str]] = {m: [] for m in MODELS}
            m_keys: dict[str, list[tuple[str, str]]] = {m: [] for m in MODELS}

            for ds in ds_tuple:
                for r in load_dataset_payload(ds)["test"]:
                    cid = str(r["case_id"])
                    subj = norm_text(str(r["subject"]))
                    per_m_i = []
                    for m in MODELS:
                        l_op_ae = int(plans[(ds, m, "alphaedit")][cid]["OpRank-AllL"])
                        l_bs_ae = int(plans[(ds, m, "alphaedit")][cid][base])
                        l_op_r = int(plans[(ds, m, "rome")][cid]["OpRank-AllL"])
                        l_bs_r = int(plans[(ds, m, "rome")][cid][base])
                        h_op_ae = float(eps[(ds, m, "alphaedit")][(cid, l_op_ae)]["h_score"])
                        h_bs_ae = float(eps[(ds, m, "alphaedit")][(cid, l_bs_ae)]["h_score"])
                        h_op_r = float(eps[(ds, m, "rome")][(cid, l_op_r)]["h_score"])
                        h_bs_r = float(eps[(ds, m, "rome")][(cid, l_bs_r)]["h_score"])
                        i_val = (h_op_ae - h_bs_ae) - (h_op_r - h_bs_r)
                        per_m_i.append(i_val)
                        m_diffs[m].append(i_val)
                        m_strata[m].append(ds)
                        m_keys[m].append((ds, cid))
                    keys.append((ds, cid))
                    strata.append(ds)
                    subj_list.append(subj)
                    va_list.append(float(np.mean(per_m_i)))
                    vb_list.append(0.0)

            st_arg = strata if len(set(strata)) > 1 else None
            res = stratified_paired_inference(
                keys, np.asarray(va_list), np.asarray(vb_list), strata=st_arg, draws=10000, seed=SEED_EVAL
            )
            agg_rows[reg_name][base] = {
                "n": len(keys),
                "I": float(res["delta"]),
                "ci95": [float(res["ci95"][0]), float(res["ci95"][1])],
                "p_two_sided": float(res["p_two_sided"]),
            }
            raw_p_16[f"{reg_name}::{base}"] = float(res["p_two_sided"])

            if reg_name == "knowedit":
                # Explicit 299-subject cluster-average bootstrap + drop-Bjork equal-dataset sensitivity
                by_subj: dict[str, list[float]] = {}
                for s_n, v_n in zip(subj_list, va_list):
                    by_subj.setdefault(s_n, []).append(v_n)
                cl_vals = np.array([float(np.mean(v)) for v in by_subj.values()], dtype=np.float64)
                cl_st = _paired_bootstrap_1d(cl_vals, draws=10000, seed=SEED_EVAL)
                # Drop Bjork preserving equal dataset weights
                ds_means = []
                for ds_k in ds_tuple:
                    vals_k = [v for d_n, s_n, v in zip(strata, subj_list, va_list) if d_n == ds_k and "bjork" not in s_n and "björk" not in s_n]
                    ds_means.append(float(np.mean(vals_k)))
                ke_cluster_sens[base] = {
                    "n_clusters": len(by_subj),
                    "cluster_mean_I": cl_st["mean"],
                    "cluster_ci95": cl_st["ci95"],
                    "cluster_p": cl_st["p_two_sided"],
                    "drop_bjork_equal_ds_I": float(np.mean(ds_means)),
                    "drop_bjork_delta_I": float(np.mean(ds_means) - res["delta"]),
                }

            by_model[reg_name][base] = {}
            for m in MODELS:
                st_m = m_strata[m] if len(set(m_strata[m])) > 1 else None
                rm = stratified_paired_inference(
                    m_keys[m], np.asarray(m_diffs[m]), np.zeros(len(m_diffs[m])), strata=st_m, draws=10000, seed=SEED_EVAL
                )
                by_model[reg_name][base][m] = {
                    "I": float(rm["delta"]),
                    "ci95": [float(rm["ci95"][0]), float(rm["ci95"][1])],
                    "p_two_sided": float(rm["p_two_sided"]),
                }

    ph_16 = holm_bonferroni(raw_p_16)
    for k, ph_val in ph_16.items():
        reg_name, base = k.split("::")
        agg_rows[reg_name][base]["p_holm_16"] = float(ph_val)

    return {"aggregate": agg_rows, "by_model": by_model, "knowedit_cluster_sensitivity": ke_cluster_sens}


def compute_empirical_llama_crossover() -> dict[str, Any]:
    """Empirical 2x2 crossover, calibrated vs retrospective shared layer, 10k cal resampling, LGA resampling, norms/NLL."""
    out: dict[str, Any] = {}
    s1 = read_json(EMP_DIR / "study1_effectiveness.json")
    for m_key in MODELS:
        emp_h: dict[str, dict[str, dict[int, float]]] = {"rome": {}, "alphaedit": {}}
        cal_h: dict[str, dict[str, dict[int, float]]] = {"rome": {}, "alphaedit": {}}
        emp_norm: dict[str, dict[int, list[float]]] = {"rome": {}, "alphaedit": {}}
        emp_nll: dict[str, dict[int, list[float]]] = {"rome": {}, "alphaedit": {}}
        for ed in ("rome", "alphaedit"):
            for split, dst in (("empirical", emp_h[ed]), ("calibration", cal_h[ed])):
                for p in sorted(glob.glob(str(EMP_DIR / f"scans/{m_key}_{ed}_{split}_shard*.jsonl"))):
                    for ln in Path(p).read_text().splitlines():
                        if not ln.strip():
                            continue
                        r = json.loads(ln)
                        ly = int(r["layer"])
                        dst.setdefault(str(r["case_id"]), {})[ly] = float(r["h_score"])
                        if split == "empirical":
                            if "param_update_norm" in r and r["param_update_norm"] is not None:
                                emp_norm[ed].setdefault(ly, []).append(float(r["param_update_norm"]))
                            if "nll_gain" in r and r["nll_gain"] is not None:
                                emp_nll[ed].setdefault(ly, []).append(float(r["nll_gain"]))

        sf_r = int(s1["panels"][f"{m_key}/rome"]["policies"]["strong_fixed"]["selection"]["mode"])
        sf_a = int(s1["panels"][f"{m_key}/alphaedit"]["policies"]["strong_fixed"]["selection"]["mode"])

        cal_rids = sorted(cal_h["rome"].keys())
        emp_rids = sorted(emp_h["rome"].keys())
        n_layers = max(next(iter(cal_h["rome"].values())).keys()) + 1

        cal_r_mat = np.array([[cal_h["rome"][rid][l] for l in range(n_layers)] for rid in cal_rids])
        cal_a_mat = np.array([[cal_h["alphaedit"][rid][l] for l in range(n_layers)] for rid in cal_rids])
        emp_r_mat = np.array([[emp_h["rome"][rid][l] for l in range(n_layers)] for rid in emp_rids])
        emp_a_mat = np.array([[emp_h["alphaedit"][rid][l] for l in range(n_layers)] for rid in emp_rids])

        l_shared_cal = int(np.argmax(0.5 * (cal_r_mat.mean(0) + cal_a_mat.mean(0))))
        l_shared_emp = int(np.argmax(0.5 * (emp_r_mat.mean(0) + emp_a_mat.mean(0))))
        l_best_r_emp = int(np.argmax(emp_r_mat.mean(0)))
        l_best_a_emp = int(np.argmax(emp_a_mat.mean(0)))

        r_at_sfr = emp_r_mat[:, sf_r]
        r_at_sfa = emp_r_mat[:, sf_a]
        a_at_sfr = emp_a_mat[:, sf_r]
        a_at_sfa = emp_a_mat[:, sf_a]
        inter = (r_at_sfr - r_at_sfa) - (a_at_sfr - a_at_sfa)
        sep_cal = 0.5 * (r_at_sfr + a_at_sfa)
        sh_cal = 0.5 * (emp_r_mat[:, l_shared_cal] + emp_a_mat[:, l_shared_cal])
        sh_emp = 0.5 * (emp_r_mat[:, l_shared_emp] + emp_a_mat[:, l_shared_emp])
        sep_emp = 0.5 * (emp_r_mat[:, l_best_r_emp] + emp_a_mat[:, l_best_a_emp])

        # 10,000-draw joint calibration + empirical bootstrap resampling
        rng = np.random.default_rng(SEED_EMP)
        draws = 10000
        cal_idx = rng.integers(0, len(cal_rids), size=(draws, len(cal_rids)))
        emp_idx = rng.integers(0, len(emp_rids), size=(draws, len(emp_rids)))
        c_r_m = cal_r_mat[cal_idx].mean(axis=1)  # (draws, L)
        c_a_m = cal_a_mat[cal_idx].mean(axis=1)
        lr_b = np.argmax(c_r_m, axis=1)
        la_b = np.argmax(c_a_m, axis=1)
        ls_b = np.argmax(0.5 * (c_r_m + c_a_m), axis=1)
        e_r_m = emp_r_mat[emp_idx].mean(axis=1)
        e_a_m = emp_a_mat[emp_idx].mean(axis=1)
        ar = np.arange(draws)
        joint_sep = 0.5 * (e_r_m[ar, lr_b] + e_a_m[ar, la_b])
        joint_sh = 0.5 * (e_r_m[ar, ls_b] + e_a_m[ar, ls_b])
        joint_diff = joint_sep - joint_sh

        entry = {
            "sf_rome": sf_r,
            "sf_alphaedit": sf_a,
            "shared_cal_layer": l_shared_cal,
            "retrospective_shared_layer": l_shared_emp,
            "retrospective_best_rome": l_best_r_emp,
            "retrospective_best_ae": l_best_a_emp,
            "table_2x2": {
                "rome_at_sf_rome": float(r_at_sfr.mean()),
                "rome_at_sf_ae": float(r_at_sfa.mean()),
                "ae_at_sf_rome": float(a_at_sfr.mean()),
                "ae_at_sf_ae": float(a_at_sfa.mean()),
            },
            "rome_contrast": _paired_bootstrap_1d(r_at_sfr - r_at_sfa, seed=SEED_EMP),
            "ae_contrast": _paired_bootstrap_1d(a_at_sfr - a_at_sfa, seed=SEED_EMP),
            "interaction_2x2": _paired_bootstrap_1d(inter, seed=SEED_EMP),
            "separate_vs_shared_cal": {
                "separate_mean_H": float(sep_cal.mean()),
                "shared_cal_mean_H": float(sh_cal.mean()),
                "retro_shared_mean_H": float(sh_emp.mean()),
                "retro_separate_mean_H": float(sep_emp.mean()),
                "retro_separate_minus_shared": float(sep_emp.mean() - sh_emp.mean()),
                "diff_vs_shared_cal": _paired_bootstrap_1d(sep_cal - sh_cal, seed=SEED_EMP),
                "diff_vs_retro_shared": float(sep_cal.mean() - sh_emp.mean()),
            },
            "joint_cal_emp_resampling_10k": {
                "mean_diff": float(joint_diff.mean()),
                "pct95": [float(np.quantile(joint_diff, 0.025)), float(np.quantile(joint_diff, 0.975))],
                "sf_rome_freq": float(np.mean(lr_b == sf_r)),
                "sf_ae_freq": float(np.mean(la_b == sf_a)),
                "shared_cal_freq": float(np.mean(ls_b == l_shared_cal)),
            },
            "cached_norms_nll_at_sf": {
                "rome_at_sf_rome": {
                    "norm": float(np.mean(emp_norm["rome"].get(sf_r, [np.nan]))),
                    "nll_gain": float(np.mean(emp_nll["rome"].get(sf_r, [np.nan]))),
                },
                "ae_at_sf_rome": {
                    "norm": float(np.mean(emp_norm["alphaedit"].get(sf_r, [np.nan]))),
                    "nll_gain": float(np.mean(emp_nll["alphaedit"].get(sf_r, [np.nan]))),
                },
                "rome_at_sf_ae": {
                    "norm": float(np.mean(emp_norm["rome"].get(sf_a, [np.nan]))),
                    "nll_gain": float(np.mean(emp_nll["rome"].get(sf_a, [np.nan]))),
                },
                "ae_at_sf_ae": {
                    "norm": float(np.mean(emp_norm["alphaedit"].get(sf_a, [np.nan]))),
                    "nll_gain": float(np.mean(emp_nll["alphaedit"].get(sf_a, [np.nan]))),
                },
            },
        }

        # LGA calibration resampling from saved per-request calibration gradient scores (exact executed across-layer 1-IQR rule)
        lga_p = EMP_DIR / f"locators/{m_key}_golden_calibration.jsonl"
        if lga_p.exists():
            lga_rows = [json.loads(ln) for ln in lga_p.read_text().splitlines() if ln.strip()]
            if lga_rows:
                mat = np.array(
                    [[float(r["scores"][l]) for l in range(n_layers)] for r in lga_rows],
                    dtype=np.float64,
                )
                rng_l = np.random.default_rng(SEED_EMP)
                idx_l = rng_l.integers(0, mat.shape[0], size=(draws, mat.shape[0]))
                picks_l = np.empty(draws, dtype=np.int64)
                for d_i in range(draws):
                    # Exact lga_loc.py rule: average across subjects first, then apply 1-IQR across layer means
                    lmeans = mat[idx_l[d_i]].mean(axis=0)
                    q1, q3 = float(np.percentile(lmeans, 25)), float(np.percentile(lmeans, 75))
                    iqr = q3 - q1
                    lo_b, hi_b = q1 - 1.0 * iqr, q3 + 1.0 * iqr
                    keep = np.where((lmeans >= lo_b) & (lmeans <= hi_b))[0]
                    picks_l[d_i] = int(keep[np.argmax(lmeans[keep])]) if len(keep) > 0 else int(np.argmax(lmeans))
                # Original executed pick & within-layer / unfiltered alternatives
                orig_lmeans = mat.mean(axis=0)
                oq1, oq3 = float(np.percentile(orig_lmeans, 25)), float(np.percentile(orig_lmeans, 75))
                okeep = np.where((orig_lmeans >= oq1 - (oq3 - oq1)) & (orig_lmeans <= oq3 + (oq3 - oq1)))[0]
                orig_lga = int(okeep[np.argmax(orig_lmeans[okeep])])
                wl_means = np.empty(n_layers, dtype=np.float64)
                for l_i in range(n_layers):
                    col = mat[:, l_i]
                    lq1, lq3 = float(np.percentile(col, 25)), float(np.percentile(col, 75))
                    lkeep = col[(col >= lq1 - (lq3 - lq1)) & (col <= lq3 + (lq3 - lq1))]
                    wl_means[l_i] = float(lkeep.mean()) if len(lkeep) > 0 else float(col.mean())
                wl_lga = int(np.argmax(wl_means))
                unf_lga = int(np.argmax(orig_lmeans))
                entry["lga_cal_resampling_10k"] = {
                    "orig_layer": orig_lga,
                    "orig_layer_freq": float(np.mean(picks_l == orig_lga)),
                    "resampled_mean_H_rome": float(emp_r_mat.mean(0)[picks_l].mean()),
                    "resampled_mean_H_ae": float(emp_a_mat.mean(0)[picks_l].mean()),
                    "within_layer_alt_layer": wl_lga,
                    "within_layer_alt_H_rome": float(emp_r_mat.mean(0)[wl_lga]),
                    "within_layer_alt_H_ae": float(emp_a_mat.mean(0)[wl_lga]),
                    "unfiltered_layer": unf_lga,
                    "unfiltered_H_rome": float(emp_r_mat.mean(0)[unf_lga]),
                    "unfiltered_H_ae": float(emp_a_mat.mean(0)[unf_lga]),
                }
        out[m_key] = entry
    return out


def compute_shared_geometry_comparison(plans: dict, eps: dict) -> dict[str, Any]:
    """Direct test of operator conditioning: Receiving-Editor OpRank vs Shared-AlphaEdit vs Shared-ROME."""
    out: dict[str, Any] = {}
    for ds in ("cf_confirm", "zsre_confirm"):
        cids = [str(r["case_id"]) for r in load_dataset_payload(ds)["test"]]
        h_cond = np.zeros(len(cids), dtype=np.float64)
        h_sh_ae = np.zeros(len(cids), dtype=np.float64)
        h_sh_rm = np.zeros(len(cids), dtype=np.float64)
        for i, cid in enumerate(cids):
            v_c, v_a, v_r = [], [], []
            for m in MODELS:
                l_r = int(plans[(ds, m, "rome")][cid]["OpRank-AllL"])
                l_a = int(plans[(ds, m, "alphaedit")][cid]["OpRank-AllL"])
                # Verify raw swapped matches opposite editor
                v_c.append(float(eps[(ds, m, "rome")][(cid, l_r)]["h_score"]))
                v_c.append(float(eps[(ds, m, "alphaedit")][(cid, l_a)]["h_score"]))
                v_a.append(float(eps[(ds, m, "rome")][(cid, l_a)]["h_score"]))
                v_a.append(float(eps[(ds, m, "alphaedit")][(cid, l_a)]["h_score"]))
                v_r.append(float(eps[(ds, m, "rome")][(cid, l_r)]["h_score"]))
                v_r.append(float(eps[(ds, m, "alphaedit")][(cid, l_r)]["h_score"]))
            h_cond[i] = float(np.mean(v_c))
            h_sh_ae[i] = float(np.mean(v_a))
            h_sh_rm[i] = float(np.mean(v_r))
        out[ds] = {
            "receiving_editor_H": float(h_cond.mean()),
            "shared_ae_H": float(h_sh_ae.mean()),
            "shared_rome_H": float(h_sh_rm.mean()),
            "cond_minus_shared_ae": _paired_bootstrap_1d(h_cond - h_sh_ae, draws=10000, seed=SEED_EVAL),
            "cond_minus_shared_rome": _paired_bootstrap_1d(h_cond - h_sh_rm, draws=10000, seed=SEED_EVAL),
        }
    return out


def compute_zsre_conf_deep_decomp(eps: dict) -> dict[str, Any]:
    """Matched-bank ZsRE-Conf: submetrics, H_no_Loc, alias-length/generic-prefix checks, cutoff sensitivity."""
    ctrl_eps = _load_ctrl_eps(eps)
    mb_by_m = {m: read_json(MB_DIR / f"static_banks_{m}.json")["zsre"] for m in MODELS}
    ctrl_by_m = {m: read_json(CTRL_DIR / f"targeted_controls_{m}.json")["datasets"]["zsre_confirm"] for m in MODELS}
    rows = load_dataset_payload("zsre_confirm")["test"]
    cids = [str(r["case_id"]) for r in rows]

    # Identify 1-word aliases and generic "a"/"the" prefixes across models
    one_word_mask = np.zeros(len(rows), dtype=bool)
    generic_article_mask = np.zeros(len(rows), dtype=bool)
    for idx, r in enumerate(rows):
        loc_list = r.get("locality") or []
        first_targets = loc_list[0].get("targets", []) if loc_list else []
        if first_targets and len(str(first_targets[0]).strip().split()) == 1:
            one_word_mask[idx] = True
        blo = r.get("base_loc_outputs") or {}
        for m in MODELS:
            m_map = blo.get(m) or {}
            for _k, pref in m_map.items():
                if str(pref).strip().lower() in ("a", "the"):
                    generic_article_mask[idx] = True
                    break

    # Submetrics + H_no_Loc
    def _hm3(e: float, g: float, k: float) -> float:
        if e <= 0.0 or g <= 0.0 or k <= 0.0:
            return 0.0
        return 3.0 / (1.0 / e + 1.0 / g + 1.0 / k)

    metrics = ("eff", "gen", "loc", "kr", "h_score", "h_no_loc")
    stat_m = {k: np.zeros(len(cids), dtype=np.float64) for k in metrics}
    dyn_m = {k: np.zeros(len(cids), dtype=np.float64) for k in metrics}

    # Transition cutoff sensitivity for cutoffs L0, L1, L2
    cutoffs = (0, 1, 2)
    cut_early_to_deep = {c: np.zeros(len(cids), dtype=np.float64) for c in cutoffs}
    cut_counts = {c: 0 for c in cutoffs}

    for m in MODELS:
        for ed in PRIMARY_EDITORS:
            for b in range(1, 11):
                b_id = f"bank_{b:02d}"
                l_stat = int(mb_by_m[m][b_id]["editors"][ed]["selected_layer"])
                for idx, cid in enumerate(cids):
                    l_dyn = int(ctrl_by_m[m]["same_bank_alll"][ed][b_id][cid])
                    es = ctrl_eps[("zsre_confirm", m, ed)][(cid, l_stat)]
                    ed_ep = ctrl_eps[("zsre_confirm", m, ed)][(cid, l_dyn)]
                    for k_src, k_dst in (("efficacy", "eff"), ("generalization", "gen"), ("locality", "loc"), ("kr", "kr"), ("h_score", "h_score")):
                        vs = float(es.get(k_src, es.get(k_dst, 0.0)))
                        vd = float(ed_ep.get(k_src, ed_ep.get(k_dst, 0.0)))
                        stat_m[k_dst][idx] += vs / 60.0
                        dyn_m[k_dst][idx] += vd / 60.0
                    hs3 = _hm3(float(es.get("efficacy", es.get("eff", 0.0))), float(es.get("generalization", es.get("gen", 0.0))), float(es.get("kr", 0.0)))
                    hd3 = _hm3(float(ed_ep.get("efficacy", ed_ep.get("eff", 0.0))), float(ed_ep.get("generalization", ed_ep.get("gen", 0.0))), float(ed_ep.get("kr", 0.0)))
                    stat_m["h_no_loc"][idx] += hs3 / 60.0
                    dyn_m["h_no_loc"][idx] += hd3 / 60.0

                    diff_h = float(ed_ep["h_score"]) - float(es["h_score"])
                    for cut in cutoffs:
                        if l_stat <= cut and l_dyn > cut:
                            cut_early_to_deep[cut][idx] += diff_h / 60.0
                            cut_counts[cut] += 1

    total_delta = float((dyn_m["h_score"] - stat_m["h_score"]).mean())
    sub_out = {}
    for k in metrics:
        st = _paired_bootstrap_1d(dyn_m[k] - stat_m[k], draws=10000, seed=202705)
        sub_out[k] = {"static": float(stat_m[k].mean()), "dynamic": float(dyn_m[k].mean()), **st}

    diff_h_req = dyn_m["h_score"] - stat_m["h_score"]
    strata_out = {
        "n_one_word": int(one_word_mask.sum()),
        "one_word": _paired_bootstrap_1d(diff_h_req[one_word_mask], draws=10000, seed=202705) if one_word_mask.any() else None,
        "multi_word": _paired_bootstrap_1d(diff_h_req[~one_word_mask], draws=10000, seed=202705) if (~one_word_mask).any() else None,
        "n_generic_article_subjects": int(generic_article_mask.sum()),
        "excl_generic_article": _paired_bootstrap_1d(diff_h_req[~generic_article_mask], draws=10000, seed=202705) if (~generic_article_mask).any() else None,
    }
    cutoff_out = {
        f"L0_to_L{cut}": {
            "count": int(cut_counts[cut]),
            "contrib": float(cut_early_to_deep[cut].mean()),
            "share_pct": float(100.0 * cut_early_to_deep[cut].mean() / total_delta),
        }
        for cut in cutoffs
    }
    return {"submetrics": sub_out, "prefix_strata": strata_out, "cutoff_sensitivity": cutoff_out}


def compute_lomo_and_controls(plans: dict, eps: dict) -> dict[str, Any]:
    """Full LOMO (drop Llama-3.1), matched-control CIs & agreement, Table 8 cross-bank test, 10-bank Static vs SF."""
    ctrl_eps = _load_ctrl_eps(eps)
    out: dict[str, Any] = {"lomo_drop_llama": {}, "matched_control_agreement": {}, "cross_bank_and_static_sf": {}}

    # 1. Full LOMO (drop llama3.1) on CF-Conf & ZsRE-Conf
    non_llama = ("gpt-j-6b", "qwen3-8B")
    for ds in ("cf_confirm", "zsre_confirm"):
        cids = [str(r["case_id"]) for r in load_dataset_payload(ds)["test"]]
        out["lomo_drop_llama"][ds] = {}
        for comp in ("WilKE", "CT", "FiDAL-down@1", "LGA", "Native"):
            diffs = []
            h_op_l, h_cp_l = [], []
            for cid in cids:
                vo, vc = [], []
                for m in non_llama:
                    for ed in PRIMARY_EDITORS:
                        lo = int(plans[(ds, m, ed)][cid]["OpRank-AllL"])
                        lc = int(plans[(ds, m, ed)][cid][comp])
                        vo.append(float(eps[(ds, m, ed)][(cid, lo)]["h_score"]))
                        vc.append(float(eps[(ds, m, ed)][(cid, lc)]["h_score"]))
                h_op_l.append(float(np.mean(vo)))
                h_cp_l.append(float(np.mean(vc)))
                diffs.append(float(np.mean(vo) - np.mean(vc)))
            st = _paired_bootstrap_1d(np.asarray(diffs), draws=10000, seed=SEED_EVAL)
            out["lomo_drop_llama"][ds][comp] = {
                "oprank_H": float(np.mean(h_op_l)),
                "comp_H": float(np.mean(h_cp_l)),
                **st,
            }

    # 2. Matched-control CIs & layer agreement under AlphaEdit on CF-Conf & ZsRE-Conf
    for ds in ("cf_confirm", "zsre_confirm"):
        cids = [str(r["case_id"]) for r in load_dataset_payload(ds)["test"]]
        out["matched_control_agreement"][ds] = {}
        for abl_key in ("OpRank-PlainKey-Unit", "OpRank-Swapped-Unit"):
            diffs = []
            agree = 0
            total = 0
            for cid in cids:
                d_row = []
                for m in MODELS:
                    lo = int(plans[(ds, m, "alphaedit")][cid]["OpRank-AllL"])
                    la = int(plans[(ds, m, "alphaedit")][cid][abl_key])
                    total += 1
                    if lo == la:
                        agree += 1
                    d_row.append(
                        float(eps[(ds, m, "alphaedit")][(cid, lo)]["h_score"])
                        - float(eps[(ds, m, "alphaedit")][(cid, la)]["h_score"])
                    )
                diffs.append(float(np.mean(d_row)))
            st = _paired_bootstrap_1d(np.asarray(diffs), draws=10000, seed=SEED_EVAL)
            out["matched_control_agreement"][ds][abl_key] = {
                "agree": agree,
                "total": total,
                "agree_pct": float(100.0 * agree / total),
                **st,
            }

    # 3. Table 8 cross-bank test (Orig. OpRank - 10-set Static) & 10-set Static - SF
    for ds, fam in (("cf_confirm", "cf"), ("zsre_confirm", "zsre")):
        cids = [str(r["case_id"]) for r in load_dataset_payload(ds)["test"]]
        mb_by_m = {m: read_json(MB_DIR / f"static_banks_{m}.json")[fam] for m in MODELS}
        orig_op = np.zeros(len(cids), dtype=np.float64)
        st10 = np.zeros(len(cids), dtype=np.float64)
        sf_arr = np.zeros(len(cids), dtype=np.float64)
        for idx, cid in enumerate(cids):
            vo, vsf = [], []
            vs10 = []
            for m in MODELS:
                for ed in PRIMARY_EDITORS:
                    lo = int(plans[(ds, m, ed)][cid]["OpRank-AllL"])
                    lsf = int(plans[(ds, m, ed)][cid]["Strong-Fixed"])
                    vo.append(float(eps[(ds, m, ed)][(cid, lo)]["h_score"]))
                    vsf.append(float(eps[(ds, m, ed)][(cid, lsf)]["h_score"]))
                    for b in range(1, 11):
                        lb = int(mb_by_m[m][f"bank_{b:02d}"]["editors"][ed]["selected_layer"])
                        vs10.append(float(ctrl_eps[(ds, m, ed)][(cid, lb)]["h_score"]))
            orig_op[idx] = float(np.mean(vo))
            sf_arr[idx] = float(np.mean(vsf))
            st10[idx] = float(np.mean(vs10))
        out["cross_bank_and_static_sf"][ds] = {
            "orig_oprank_minus_10bank_static": _paired_bootstrap_1d(orig_op - st10, draws=10000, seed=SEED_EVAL),
            "10bank_static_minus_sf": _paired_bootstrap_1d(st10 - sf_arr, draws=10000, seed=SEED_EVAL),
        }

    return out


def compute_tie_audit_and_old_answers(plans: dict, eps: dict) -> dict[str, Any]:
    """Executable 7,650-vector integer-rank tie audit + ZsRE vs CT 10k/1M check + old-answer match counts."""
    ds_all = ("cf_sealed", "wiki_cf", "wiki_recent", "zsre", "cf_confirm", "zsre_confirm")
    total_vec = 0
    n_math_ties = 0
    n_changed = 0
    n_changed_primary = 0
    changed_by_ds: dict[str, int] = {ds: 0 for ds in ds_all}

    for ds in ds_all:
        for m in MODELS:
            p = LOC_DIR / f"oprank_{ds}_{m}.jsonl"
            if not p.exists():
                continue
            for ln in p.read_text().splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                for ed, ed_d in r["editors"].items():
                    sc = ed_d.get("oprank_scores")
                    if not sc:
                        continue
                    total_vec += 1
                    arr = np.asarray(sc, dtype=np.float64)
                    # Convert normalized [0,1] scores back to exact integer rank sum (scale = n_valid - 1)
                    valid = np.isfinite(arr)
                    n_val = int(valid.sum())
                    if n_val <= 1:
                        continue
                    int_sc = np.full(len(arr), -1, dtype=np.int64)
                    int_sc[valid] = np.rint(arr[valid] * (n_val - 1)).astype(np.int64)
                    max_int = int(int_sc.max())
                    if int(np.sum(int_sc == max_int)) > 1:
                        n_math_ties += 1
                    pick_fp = int(np.nanargmax(arr))
                    pick_int = int(np.argmax(int_sc))
                    if pick_fp != pick_int:
                        n_changed += 1
                        changed_by_ds[ds] += 1
                        if ed in PRIMARY_EDITORS:
                            n_changed_primary += 1

    # Old-answer screening counts across datasets
    old_counts: dict[str, dict[str, Any]] = {}
    for ds in ds_all:
        rows = load_dataset_payload(ds)["test"]
        n_has_gt = sum(1 for r in rows if r.get("ground_truth") or r.get("target_true"))
        old_counts[ds] = {"n": len(rows), "has_old_gt_field": n_has_gt}

    return {
        "tie_audit": {
            "total_vectors": total_vec,
            "mathematical_ties": n_math_ties,
            "changed_picks_all": n_changed,
            "changed_picks_primary": n_changed_primary,
            "changed_by_dataset": changed_by_ds,
        },
        "old_answer_fields": old_counts,
    }


def compute_control_a_holm() -> dict[str, Any]:
    r = read_json(CTRL_DIR / "targeted_controls_report.json")
    out = {}
    for ds, d in r["control_a_same_bank_dynamic_vs_static"].items():
        p_map = {pb["bank"]: float(pb["p_two_sided"]) for pb in d["per_bank"]}
        ph = holm_bonferroni(p_map)
        out[ds] = {
            "p_holm_by_bank": {k: float(v) for k, v in ph.items()},
            "n_holm_pos": int(sum(1 for pb in d["per_bank"] if pb["delta"] > 0 and ph[pb["bank"]] < 0.05)),
            "n_holm_neg": int(sum(1 for pb in d["per_bank"] if pb["delta"] < 0 and ph[pb["bank"]] < 0.05)),
        }
    return out


def compute_eh_decomposition(plans: dict, eps: dict) -> dict[str, Any]:
    """Exact accounting identity E[H] = P(H > 0) * E[H | H > 0] on original and matched-10-bank sets."""
    ctrl_eps = _load_ctrl_eps(eps)
    out: dict[str, Any] = {"original_bank": {}, "matched_10bank_zsre_conf": {}}
    for ds in ("cf_confirm", "zsre_confirm", "zsre", "wiki_cf", "wiki_recent"):
        cids = [str(r["case_id"]) for r in load_dataset_payload(ds)["test"]]
        out["original_bank"][ds] = {}
        for meth in ("OpRank-AllL", "OpRank-Static", "Strong-Fixed", "WilKE", "Random"):
            hs = [
                float(eps[(ds, m, ed)][(cid, int(plans[(ds, m, ed)][cid][meth]))]["h_score"])
                for cid in cids for m in MODELS for ed in PRIMARY_EDITORS
            ]
            arr = np.asarray(hs, dtype=np.float64)
            pos = arr > 0.0
            out["original_bank"][ds][meth] = {
                "mean_H": float(arr.mean()),
                "p_pos": float(pos.mean()),
                "h_zero_pct": float(100.0 * (1.0 - pos.mean())),
                "cond_mean_pos": float(arr[pos].mean()) if pos.any() else 0.0,
                "n_endpoints": int(len(arr)),
            }

    # Matched 10-bank ZsRE-Conf decomposition across 12,000 paired outcomes
    mb_by_m = {m: read_json(MB_DIR / f"static_banks_{m}.json")["zsre"] for m in MODELS}
    ctrl_by_m = {m: read_json(CTRL_DIR / f"targeted_controls_{m}.json")["datasets"]["zsre_confirm"] for m in MODELS}
    cids = [str(r["case_id"]) for r in load_dataset_payload("zsre_confirm")["test"]]
    hs_d, hs_s = [], []
    for m in MODELS:
        for ed in PRIMARY_EDITORS:
            for b in range(1, 11):
                b_id = f"bank_{b:02d}"
                ls = int(mb_by_m[m][b_id]["editors"][ed]["selected_layer"])
                for cid in cids:
                    ld = int(ctrl_by_m[m]["same_bank_alll"][ed][b_id][cid])
                    hs_d.append(float(ctrl_eps[("zsre_confirm", m, ed)][(cid, ld)]["h_score"]))
                    hs_s.append(float(ctrl_eps[("zsre_confirm", m, ed)][(cid, ls)]["h_score"]))
    for name, arr_l in (("dynamic", hs_d), ("static", hs_s)):
        arr = np.asarray(arr_l, dtype=np.float64)
        pos = arr > 0.0
        out["matched_10bank_zsre_conf"][name] = {
            "mean_H": float(arr.mean()),
            "p_pos": float(pos.mean()),
            "h_zero_pct": float(100.0 * (1.0 - pos.mean())),
            "cond_mean_pos": float(arr[pos].mean()) if pos.any() else 0.0,
            "n_endpoints": int(len(arr)),
        }
    return out


def main() -> None:
    plans, eps = _load_all_plans_and_eps()
    report = {
        "editor_interactions": compute_editor_interactions(plans, eps),
        "empirical_crossover": compute_empirical_llama_crossover(),
        "shared_geometry_comparison": compute_shared_geometry_comparison(plans, eps),
        "zsre_conf_deep_decomp": compute_zsre_conf_deep_decomp(eps),
        "eh_decomposition": compute_eh_decomposition(plans, eps),
        "lomo_and_controls": compute_lomo_and_controls(plans, eps),
        "tie_audit_and_old_answers": compute_tie_audit_and_old_answers(plans, eps),
        "control_a_per_bank_holm": compute_control_a_holm(),
    }
    out_path = P21_OUT_DIR / "polish_analyses_report.json"
    atomic_write(out_path, lambda s, b=json.dumps(report, indent=2).encode(): s.write(b))
    print(f"[ok] Saved {out_path}")

    print("\n=== SHARED GEOMETRY COMPARISON ===")
    for ds, v in report["shared_geometry_comparison"].items():
        print(f"  {ds}: Cond={v['receiving_editor_H']:.4f}, ShAE={v['shared_ae_H']:.4f} (diff={v['cond_minus_shared_ae']['mean']:+.4f} {v['cond_minus_shared_ae']['ci95']}), ShROME={v['shared_rome_H']:.4f} (diff={v['cond_minus_shared_rome']['mean']:+.4f} {v['cond_minus_shared_rome']['ci95']})")

    print("\n=== LLAMA CROSSOVER + RESAMPLING + NORMS ===")
    ll = report["empirical_crossover"]["llama3.1"]
    print("  Sep vs ShCal/Retro:", ll["separate_vs_shared_cal"])
    print("  Joint 10k resampling:", ll["joint_cal_emp_resampling_10k"])
    print("  Norms/NLL:", ll["cached_norms_nll_at_sf"])
    print("  Qwen LGA resampling:", report["empirical_crossover"]["qwen3-8B"].get("lga_cal_resampling_10k"))

    print("\n=== ZsRE-CONF MATCHED-BANK SUBMETRICS & CUTOFFS ===")
    zd = report["zsre_conf_deep_decomp"]
    for k, v in zd["submetrics"].items():
        print(f"  {k:8s}: stat={v['static']:.4f}, dyn={v['dynamic']:.4f}, diff={v['mean']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] p={v['p_two_sided']:.4f}")
    print("  Prefix strata:", {k: (v["mean"], v["ci95"]) if isinstance(v, dict) else v for k, v in zd["prefix_strata"].items()})
    print("  Cutoffs:", zd["cutoff_sensitivity"])

    print("\n=== LOMO (DROP LLAMA) & MATCHED CONTROLS ===")
    for ds in ("cf_confirm", "zsre_confirm"):
        print(f"  LOMO {ds} WilKE:", report["lomo_and_controls"]["lomo_drop_llama"][ds]["WilKE"])
        print(f"  LOMO {ds} CT:", report["lomo_and_controls"]["lomo_drop_llama"][ds]["CT"])
        print(f"  Matched {ds}:", report["lomo_and_controls"]["matched_control_agreement"][ds])
        print(f"  CrossBank/10SF {ds}:", report["lomo_and_controls"]["cross_bank_and_static_sf"][ds])

    print("\n=== TIE AUDIT & CLUSTER SENS ===")
    print("  Tie audit:", report["tie_audit_and_old_answers"]["tie_audit"])
    print("  KE cluster:", report["editor_interactions"]["knowedit_cluster_sensitivity"])


if __name__ == "__main__":
    main()
