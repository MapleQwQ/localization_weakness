"""Phase 48 Round 5 Formal Reproducible CPU Analyses (ZERO GPU, 100% cache-backed):

  1. Analysis 1 — LOMO-Depth (Factor-Free Cross-Model Monotone Depth-Scale Transfer):
     - For each held-out model m, dataset, and reference set, takes the positive finite layer-mean
       AlphaEdit c_0 curves from the OTHER TWO models, divides each donor curve by its own mean,
       linearly interpolates onto t = l / (L - 1) of target model m, averages equally, applies
       non-decreasing PAVA isotonic regression, multiplies target model's unit_key_ts (zero target
       model c_0, covariance, projection matrix, or edit outcomes used!), and runs frozen OpRank-Static.
     - Compares Full, MeanSc, Constant (exact unit scale), and LOMO across:
       * Held-out main sets (CF-Conf, ZsRE-Conf) — ZERO missing endpoints
       * Scan-100 across 10 CF sets — ZERO missing endpoints
       * Held-out 10 disjoint sets — exact [0, 1] conservative bounds for missing endpoints (579 total).

  2. Analysis 2 — Matched-Candidate Ablations, Depth-Residualized Diagnostics, & Two-Way Resampling:
     2a. Matched-candidate ablations on C_{-last} = {0..L-2} (both editors) and C_2 = {4..L-2} (AE):
         Full, Remove Transfer, Remove Spillover sharing exact common valid intersection before
         re-ranking and plurality voting; reports layer-change counts and paired Delta H.
     2b. Depth-residualized layer-mean Spearman on C_2 (4..L-2; 10,000 shared-request bootstraps):
         S<->H, cross-editor relative advantage (z(S_R)-z(S_AE) vs H_R-H_AE), T specificity
         (rho(T,Gen) - rho(T,Loc)), -B specificity (rho(-B,Loc) - rho(-B,Gen)), and Eff=1
         conditional T<->Gen (recomputing per-layer Eff=1 subsets in every bootstrap draw).
     2c. Two-way cross-resampling (10 reference sets x request IDs, 10,000 draws, outer-product
         weights, retaining 187/200/200 eligibility mask & 6-pair equal weighting) for CF-Conf &
         ZsRE-Conf (Static-Fixed, Static-Dynamic, Simplified-Full).
"""

from __future__ import annotations

from collections import Counter
import json
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from ..assets import ROOT, read_json
from ..phase4_utils import save
from ..phase21_oprank.oprank_frozen import rank_norm, select_oprank_static_from_bank
from ..phase28_fixed.common import EDITORS
from ..phase37_empirical_expansion import analyze_emp100 as emp100
from ..phase37_empirical_expansion import config as c37
from ..phase46_experiments.analyze_exp_b_alphaedit_scale import BANK_IDS, DATASETS, MODELS
from . import analyze_phase48_round2 as r2
from . import run_round3_analyses as r3
from . import run_round4_analyses as r4

OUT_DIR = ROOT / "results/phase48_experiments"


def _cand_mask_r5(depth: int, cname: str) -> np.ndarray:
    m = np.zeros(depth, dtype=bool)
    if cname == "C0_full":
        m[:] = True
    elif cname == "C_no_last":
        m[: depth - 1] = True
    elif cname == "C2_L4_Lminus2":
        m[4 : depth - 1] = True
    else:
        raise ValueError(cname)
    return m


def _donor_lomo_curve(npzs: dict, target_m: str, ds: str, bid: str, depths: dict[str, int]) -> np.ndarray:
    """Factor-free LOMO monotone depth-scale curve built strictly from the OTHER two models."""
    t_target = np.linspace(0.0, 1.0, depths[target_m])
    interp_curves = []
    for dm in MODELS:
        if dm == target_m:
            continue
        c0 = npzs[dm][f"{ds}__{bid}__alphaedit__c0"]
        c0_pos = np.where(np.isfinite(c0) & (c0 > 0.0), c0, np.nan)
        with np.errstate(all="ignore"):
            lm = np.nanmean(c0_pos, axis=0)
        valid = np.where(np.isfinite(lm) & (lm > 0.0))[0]
        t_src = valid / float(depths[dm] - 1)
        y_src = lm[valid] / float(np.mean(lm[valid]))
        interp_curves.append(np.interp(t_target, t_src, y_src))
    avg_curve = np.mean(interp_curves, axis=0)
    return r3.isotonic_increasing(avg_curve)


def compute_analysis_1_lomo(cache: dict, npzs: dict, emp_vals: dict) -> dict[str, Any]:
    """LOMO-Depth vs Full, MeanSc, Constant (exact unit scale) on main, Scan-100, and 10 sets."""
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}
    cids_by_dme = {
        (ds, m, ed): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
        for ds in DATASETS
        for m in MODELS
        for ed in EDITORS
    }

    # Step 1: Pure selection manifest (strictly separated from endpoint evaluation!)
    selection_manifest: dict[str, Any] = {}
    for ds in DATASETS:
        selection_manifest[ds] = {}
        for bid in ("bank_00_orig", *BANK_IDS):
            selection_manifest[ds][bid] = {}
            for m in MODELS:
                ml = _cand_mask_r5(depths[m], "C0_full")
                prefix = f"{ds}__{bid}"
                ctrls = r2.build_control_arrays(npzs[m], prefix)
                unit_ts = npzs[m][f"{prefix}__unit_key_ts"]
                lomo_curve = _donor_lomo_curve(npzs, m, ds, bid, depths)
                lomo_ts = unit_ts * lomo_curve[None, :, None]
                selection_manifest[ds][bid][m] = {
                    "ae_full": r2.static_pick_from_ts(ctrls["ae_full"], ml)["selected_layer"],
                    "ae_mean_scale": r2.static_pick_from_ts(ctrls["ae_mean_scale"], ml)["selected_layer"],
                    "ae_constant": r2.static_pick_from_ts(unit_ts, ml)["selected_layer"],
                    "ae_lomo": r2.static_pick_from_ts(lomo_ts, ml)["selected_layer"],
                    "r_full": r2.static_pick_from_ts(ctrls["r_full"], ml)["selected_layer"],
                    "r_bare": r2.static_pick_from_ts(unit_ts, ml)["selected_layer"],
                }

    # Step 2: Evaluate held-out main (zero gaps) and 10 sets (exact [0,1] bounds if gaps exist)
    held_out: dict[str, Any] = {}
    missing_set: set[tuple[str, str, str, str, int]] = set()
    for ds in DATASETS:
        held_out[ds] = {}
        # Main set (zero gaps verified)
        ae_pols = ("ae_full", "ae_mean_scale", "ae_constant", "ae_lomo")
        req_ae = {p: {m: {} for m in MODELS} for p in ae_pols}
        req_comb_full = {}
        req_comb_lomo = {}
        per_model_main = {}
        for m in MODELS:
            sel = selection_manifest[ds]["bank_00_orig"][m]
            cids_ae = cids_by_dme[(ds, m, "alphaedit")]
            cids_r = cids_by_dme[(ds, m, "rome")]
            per_model_main[m] = {"layers": sel}
            for p in ae_pols:
                l_val = sel[p]
                for cid in cids_ae:
                    req_ae[p][m][cid] = float(cache[(ds, m, "alphaedit", cid, l_val)]["h_score"])
                per_model_main[m][p] = float(np.mean(list(req_ae[p][m].values())))
            req_comb_full[(m, "alphaedit")] = req_ae["ae_full"][m]
            req_comb_lomo[(m, "alphaedit")] = req_ae["ae_lomo"][m]
            req_comb_full[(m, "rome")] = {cid: float(cache[(ds, m, "rome", cid, sel["r_full"])]["h_score"]) for cid in cids_r}
            req_comb_lomo[(m, "rome")] = {cid: float(cache[(ds, m, "rome", cid, sel["r_bare"])]["h_score"]) for cid in cids_r}

        held_out[ds]["main"] = {
            "ae_means": {p: float(np.mean([per_model_main[m][p] for m in MODELS])) for p in ae_pols},
            "ae_lomo_minus_full": r3.req_paired_eligible_boot(req_ae["ae_lomo"], req_ae["ae_full"], seed=202710),
            "ae_lomo_minus_constant": r3.req_paired_eligible_boot(req_ae["ae_lomo"], req_ae["ae_constant"], seed=202710),
            "ae_lomo_minus_meansc": r3.req_paired_eligible_boot(req_ae["ae_lomo"], req_ae["ae_mean_scale"], seed=202710),
            "combined_6pair_lomo_minus_full": r4._req_paired_6pair_boot(req_comb_lomo, req_comb_full, seed=202710),
            "per_model": per_model_main,
        }

        # Ten disjoint sets (exact values for Full/MeanSc/Constant; exact [0,1] bounds for LOMO)
        ten_res: dict[str, Any] = {"ae_lo": {}, "ae_hi": {}, "per_model_lomo": {}}
        for p in ae_pols:
            lo_m, hi_m = [], []
            for m in MODELS:
                cids_ae = cids_by_dme[(ds, m, "alphaedit")]
                b_lo, b_hi, b_miss = [], [], 0
                for bid in BANK_IDS:
                    l_val = selection_manifest[ds][bid][m][p]
                    pres = []
                    miss_here = 0
                    for cid in cids_ae:
                        key = (ds, m, "alphaedit", cid, l_val)
                        if key in cache:
                            pres.append(float(cache[key]["h_score"]))
                        else:
                            miss_here += 1
                            if p == "ae_lomo":
                                missing_set.add(key)
                    b_miss += miss_here
                    b_lo.append(sum(pres) / len(cids_ae))
                    b_hi.append((sum(pres) + miss_here) / len(cids_ae))
                lo_m.append(float(np.mean(b_lo)))
                hi_m.append(float(np.mean(b_hi)))
                if p == "ae_lomo":
                    ten_res["per_model_lomo"][m] = {
                        "lo": float(np.mean(b_lo)),
                        "hi": float(np.mean(b_hi)),
                        "total_missing_evals": int(b_miss),
                        "layers": [selection_manifest[ds][bid][m]["ae_lomo"] for bid in BANK_IDS],
                    }
            ten_res["ae_lo"][p] = float(np.mean(lo_m))
            ten_res["ae_hi"][p] = float(np.mean(hi_m))
        held_out[ds]["ten_sets"] = ten_res

    # Step 3: CF-Scan (100 requests, 10 CF sets, ZERO missing endpoints!)
    scan_req = {p: np.zeros(100) for p in ("ae_full", "ae_mean_scale", "ae_constant", "ae_lomo")}
    scan_per_m = {m: {p: 0.0 for p in scan_req} for m in MODELS}
    for m in MODELS:
        h_mat = emp_vals[m]["alphaedit"][:, :, 4]
        for bid in BANK_IDS:
            sel = selection_manifest["cf_confirm"][bid][m]
            for p in scan_req:
                v = h_mat[:, sel[p]]
                scan_req[p] += v / (len(MODELS) * len(BANK_IDS))
                scan_per_m[m][p] += float(v.mean()) / len(BANK_IDS)

    scan_out = {
        "ae_means": {p: float(scan_req[p].mean()) for p in scan_req},
        "lomo_minus_full": r2.paired_boot(scan_req["ae_lomo"] - scan_req["ae_full"], seed=202750),
        "lomo_minus_constant": r2.paired_boot(scan_req["ae_lomo"] - scan_req["ae_constant"], seed=202750),
        "lomo_minus_meansc": r2.paired_boot(scan_req["ae_lomo"] - scan_req["ae_mean_scale"], seed=202750),
        "per_model": scan_per_m,
    }
    return {
        "held_out": held_out,
        "cf_scan_10sets": scan_out,
        "lomo_ten_set_unique_missing_endpoints": len(missing_set),
    }


def _static_pick_single_criterion(vals: np.ndarray, mask_l: np.ndarray) -> int:
    """Exact frozen single-criterion static voting (Remove Transfer => -B; Remove Spillover => T)."""
    arr = vals.astype(np.float64).copy()
    arr[:, ~mask_l] = np.nan
    s_mat = np.full_like(arr, np.nan)
    picks = []
    for i in range(arr.shape[0]):
        r = rank_norm(arr[i])
        s_mat[i] = r
        good = np.where(np.isfinite(r))[0]
        best_v = np.max(r[good])
        picks.append(int(good[np.where(r[good] == best_v)[0][0]]))
    means = [float(np.nanmean(s_mat[:, l])) if np.isfinite(s_mat[:, l]).any() else -1.0 for l in range(arr.shape[1])]
    cnt = Counter(picks)
    max_c = max(cnt.values())
    tied = [l for l, c in cnt.items() if c == max_c]
    return int(sorted(tied, key=lambda l: (-means[l], l))[0])


def compute_analysis_2a_matched_ablation(cache: dict, npzs: dict) -> dict[str, Any]:
    """Matched-candidate Remove Transfer & Remove Spillover on C_{-last} and C_2."""
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}
    cids_by_dme = {
        (ds, m, ed): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
        for ds in DATASETS
        for m in MODELS
        for ed in EDITORS
    }
    out: dict[str, Any] = {}
    missing_unique: set[tuple[str, str, str, str, int]] = set()

    for ds in DATASETS:
        out[ds] = {}
        for ed in EDITORS:
            cnames = ("C_no_last",) if ed == "rome" else ("C_no_last", "C2_L4_Lminus2")
            out[ds][ed] = {}
            for cname in cnames:
                out[ds][ed][cname] = {}
                for grp, bids in (("main", ("bank_00_orig",)), ("ten_sets", BANK_IDS)):
                    pols = ("full", "no_transfer", "no_spillover")
                    req_lo = {p: {m: {cid: 0.0 for cid in cids_by_dme[(ds, m, ed)]} for m in MODELS} for p in pols}
                    req_hi = {p: {m: {cid: 0.0 for cid in cids_by_dme[(ds, m, ed)]} for m in MODELS} for p in pols}
                    changed = {"no_transfer": 0, "no_spillover": 0}
                    tot_runs = 0
                    any_miss = {p: False for p in pols}

                    for m in MODELS:
                        ml = _cand_mask_r5(depths[m], cname)
                        cids = cids_by_dme[(ds, m, ed)]
                        for bid in bids:
                            ts = npzs[m][f"{ds}__{bid}__{ed}__own"].copy()
                            # Common valid mask across Full, No-T, No-B
                            valid = np.isfinite(ts[:, :, 0]) & np.isfinite(ts[:, :, 1]) & ml[None, :]
                            ts[~valid] = np.nan
                            l_full = r2.static_pick_from_ts(ts, ml)["selected_layer"]
                            l_not = _static_pick_single_criterion(-ts[:, :, 1], ml)
                            l_nob = _static_pick_single_criterion(ts[:, :, 0], ml)
                            tot_runs += 1
                            if l_not != l_full:
                                changed["no_transfer"] += 1
                            if l_nob != l_full:
                                changed["no_spillover"] += 1
                            for p, lv in (("full", l_full), ("no_transfer", l_not), ("no_spillover", l_nob)):
                                for cid in cids:
                                    key = (ds, m, ed, cid, lv)
                                    if key in cache:
                                        hv = float(cache[key]["h_score"])
                                        req_lo[p][m][cid] += hv / len(bids)
                                        req_hi[p][m][cid] += hv / len(bids)
                                    else:
                                        any_miss[p] = True
                                        missing_unique.add(key)
                                        req_hi[p][m][cid] += 1.0 / len(bids)

                    entry: dict[str, Any] = {
                        "changed_vs_full": {k: f"{v}/{tot_runs}" for k, v in changed.items()},
                        "means_lo": {p: float(np.mean([np.mean(list(req_lo[p][m].values())) for m in MODELS])) for p in pols},
                        "means_hi": {p: float(np.mean([np.mean(list(req_hi[p][m].values())) for m in MODELS])) for p in pols},
                    }
                    for p in ("no_transfer", "no_spillover"):
                        if not any_miss[p] and not any_miss["full"]:
                            entry[f"full_minus_{p}"] = r3.req_paired_eligible_boot(req_lo["full"], req_lo[p], seed=202710)
                    out[ds][ed][cname][grp] = entry

    out["unique_missing_endpoints"] = len(missing_unique)
    return out


def _resid_poly(arr: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Residualize each row of arr (..., L) on design matrix X (L, p)."""
    # Projection matrix P_orth = I - Q Q^T
    Q, _ = np.linalg.qr(X)
    return arr - (arr @ Q) @ Q.T


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def compute_analysis_2b_depth_boot(emp_vals: dict) -> dict[str, Any]:
    """10,000 shared-request bootstrap for C2 depth-residualized diagnostics & Eff=1 T<->Gen."""
    npzs2 = {m: np.load(OUT_DIR / f"exp2_emp100_signals_{m}.npz") for m in MODELS}
    n_req = 100
    n_boot = 10000
    rng = np.random.default_rng(202760)
    boot_idx = rng.integers(0, n_req, size=(n_boot, n_req))

    # Precompute C2 arrays per model and editor
    data = {}
    designs = {}
    for m in MODELS:
        depth = emp_vals[m]["rome"].shape[1]
        ml = _cand_mask_r5(depth, "C2_L4_Lminus2")
        d_idx = np.where(ml)[0].astype(np.float64)
        z = (d_idx - d_idx.mean()) / max(float(d_idx.std()), 1e-12)
        designs[m] = {
            "raw": None,
            "lin": np.column_stack([np.ones_like(z), z]),
            "quad": np.column_stack([np.ones_like(z), z, z**2]),
        }
        data[m] = {}
        for ed in EDITORS:
            t_raw = npzs2[m][f"{ed}__T"].copy()
            b_raw = npzs2[m][f"{ed}__B"].copy()
            t_raw[:, ~ml] = np.nan
            b_raw[:, ~ml] = np.nan
            s_mat = np.full((n_req, depth), np.nan)
            for i in range(n_req):
                s_mat[i] = rank_norm(t_raw[i]) + rank_norm(-b_raw[i])
            data[m][ed] = {
                "T": t_raw[:, ml],
                "negB": -b_raw[:, ml],
                "S": s_mat[:, ml],
                "Eff": emp_vals[m][ed][:, ml, 0],
                "Gen": emp_vals[m][ed][:, ml, 1],
                "Loc": emp_vals[m][ed][:, ml, 2],
                "H": emp_vals[m][ed][:, ml, 4],
            }

    stats_names = ("S_H", "cross_editor", "T_diff_Gen_minus_Loc", "negB_diff_Loc_minus_Gen", "Eff1_T_Gen")
    out: dict[str, Any] = {}

    for deg in ("raw", "lin", "quad"):
        obs_vals: dict[str, list[float]] = {k: [] for k in stats_names}
        boot_macro: dict[str, np.ndarray] = {k: np.zeros(n_boot) for k in stats_names}
        cross_per_model = {}

        # Pair-level stats (6 pairs)
        for m in MODELS:
            X = designs[m][deg]
            for ed in EDITORS:
                d = data[m][ed]
                t_obs = np.nanmean(d["T"], axis=0)
                nb_obs = np.nanmean(d["negB"], axis=0)
                s_obs = np.nanmean(d["S"], axis=0)
                g_obs = np.nanmean(d["Gen"], axis=0)
                l_obs = np.nanmean(d["Loc"], axis=0)
                h_obs = np.nanmean(d["H"], axis=0)

                if X is not None:
                    t_r, nb_r, s_r = _resid_poly(t_obs, X), _resid_poly(nb_obs, X), _resid_poly(s_obs, X)
                    g_r, l_r, h_r = _resid_poly(g_obs, X), _resid_poly(l_obs, X), _resid_poly(h_obs, X)
                else:
                    t_r, nb_r, s_r, g_r, l_r, h_r = t_obs, nb_obs, s_obs, g_obs, l_obs, h_obs

                obs_vals["S_H"].append(_spearman_1d(s_r, h_r))
                obs_vals["T_diff_Gen_minus_Loc"].append(_spearman_1d(t_r, g_r) - _spearman_1d(t_r, l_r))
                obs_vals["negB_diff_Loc_minus_Gen"].append(_spearman_1d(nb_r, l_r) - _spearman_1d(nb_r, g_r))

                # Eff=1 conditional T <-> Gen (filter successful requests per layer)
                eff_mask = d["Eff"] > 0.5
                ok_l = eff_mask.sum(axis=0) > 0
                t_e1 = np.array([float(np.nanmean(d["T"][eff_mask[:, j], j])) for j in range(d["T"].shape[1]) if ok_l[j]])
                g_e1 = np.array([float(np.nanmean(d["Gen"][eff_mask[:, j], j])) for j in range(d["Gen"].shape[1]) if ok_l[j]])
                if X is not None:
                    X_e1 = X[ok_l]
                    t_e1 = _resid_poly(t_e1, X_e1)
                    g_e1 = _resid_poly(g_e1, X_e1)
                obs_vals["Eff1_T_Gen"].append(_spearman_1d(t_e1, g_e1))

                # Vectorized chunked bootstrap for S_H, T_diff, negB_diff
                for st in range(0, n_boot, 1000):
                    en = min(st + 1000, n_boot)
                    idx = boot_idx[st:en]  # (C, 100)
                    tm = np.nanmean(d["T"][idx], axis=1)
                    nbm = np.nanmean(d["negB"][idx], axis=1)
                    sm = np.nanmean(d["S"][idx], axis=1)
                    gm = np.nanmean(d["Gen"][idx], axis=1)
                    lm = np.nanmean(d["Loc"][idx], axis=1)
                    hm = np.nanmean(d["H"][idx], axis=1)
                    if X is not None:
                        tm, nbm, sm = _resid_poly(tm, X), _resid_poly(nbm, X), _resid_poly(sm, X)
                        gm, lm, hm = _resid_poly(gm, X), _resid_poly(lm, X), _resid_poly(hm, X)
                    boot_macro["S_H"][st:en] += r2._vec_row_spearman(sm, hm) / 6.0
                    boot_macro["T_diff_Gen_minus_Loc"][st:en] += (r2._vec_row_spearman(tm, gm) - r2._vec_row_spearman(tm, lm)) / 6.0
                    boot_macro["negB_diff_Loc_minus_Gen"][st:en] += (r2._vec_row_spearman(nbm, lm) - r2._vec_row_spearman(nbm, gm)) / 6.0

                    # Eff=1 per-layer conditional means inside bootstrap (fast vectorized path when all ok_l have count > 0)
                    ef_b = (d["Eff"][idx] > 0.5).astype(np.float64)  # (C, 100, Lc)
                    cnt_b = ef_b.sum(axis=1)  # (C, Lc)
                    t_sum = (np.nan_to_num(d["T"][idx], nan=0.0) * ef_b).sum(axis=1)
                    g_sum = (np.nan_to_num(d["Gen"][idx], nan=0.0) * ef_b).sum(axis=1)
                    all_ok = (cnt_b[:, ok_l] > 0).all(axis=1)
                    if all_ok.any():
                        tr_v = t_sum[all_ok][:, ok_l] / cnt_b[all_ok][:, ok_l]
                        gr_v = g_sum[all_ok][:, ok_l] / cnt_b[all_ok][:, ok_l]
                        if X is not None:
                            X_e = X[ok_l]
                            tr_v = _resid_poly(tr_v, X_e)
                            gr_v = _resid_poly(gr_v, X_e)
                        boot_macro["Eff1_T_Gen"][st:en][all_ok] += r2._vec_row_spearman(tr_v, gr_v) / 6.0
                    for r_i in np.where(~all_ok)[0]:
                        ok_r = cnt_b[r_i] > 0
                        tr = t_sum[r_i, ok_r] / cnt_b[r_i, ok_r]
                        gr = g_sum[r_i, ok_r] / cnt_b[r_i, ok_r]
                        if X is not None:
                            Xr = X[ok_r]
                            tr = _resid_poly(tr, Xr)
                            gr = _resid_poly(gr, Xr)
                        boot_macro["Eff1_T_Gen"][st + r_i] += _spearman_1d(tr, gr) / 6.0

            # Cross-editor relative advantage for model m
            sr_o = np.nanmean(data[m]["rome"]["S"], axis=0)
            sa_o = np.nanmean(data[m]["alphaedit"]["S"], axis=0)
            hr_o = np.nanmean(data[m]["rome"]["H"], axis=0)
            ha_o = np.nanmean(data[m]["alphaedit"]["H"], axis=0)
            x_o = (sr_o - sr_o.mean()) / max(float(sr_o.std()), 1e-12) - (sa_o - sa_o.mean()) / max(float(sa_o.std()), 1e-12)
            y_o = hr_o - ha_o
            if X is not None:
                x_o, y_o = _resid_poly(x_o, X), _resid_poly(y_o, X)
            obs_c = _spearman_1d(x_o, y_o)
            obs_vals["cross_editor"].append(obs_c)

            draws_m = np.empty(n_boot)
            for st in range(0, n_boot, 1000):
                en = min(st + 1000, n_boot)
                idx = boot_idx[st:en]
                sr = np.nanmean(data[m]["rome"]["S"][idx], axis=1)
                sa = np.nanmean(data[m]["alphaedit"]["S"][idx], axis=1)
                hr = np.nanmean(data[m]["rome"]["H"][idx], axis=1)
                ha = np.nanmean(data[m]["alphaedit"]["H"][idx], axis=1)
                xb = (sr - sr.mean(axis=1, keepdims=True)) / np.maximum(sr.std(axis=1, keepdims=True), 1e-12) - (
                    sa - sa.mean(axis=1, keepdims=True)
                ) / np.maximum(sa.std(axis=1, keepdims=True), 1e-12)
                yb = hr - ha
                if X is not None:
                    xb, yb = _resid_poly(xb, X), _resid_poly(yb, X)
                draws_m[st:en] = r2._vec_row_spearman(xb, yb)
            boot_macro["cross_editor"] += draws_m / len(MODELS)
            cross_per_model[m] = {
                "rho": obs_c,
                "ci95": [float(np.nanpercentile(draws_m, 2.5)), float(np.nanpercentile(draws_m, 97.5))],
            }

        out[deg] = {
            k: {
                "mean": float(np.mean(obs_vals[k])),
                "ci95": [float(np.nanpercentile(boot_macro[k], 2.5)), float(np.nanpercentile(boot_macro[k], 97.5))],
            }
            for k in stats_names
        }
        out[deg]["cross_editor_per_model"] = cross_per_model
    return out


def compute_analysis_2c_two_way_resampling(cache: dict, npzs: dict) -> dict[str, Any]:
    """Two-way (10 reference sets x request IDs) cross-resampling for CF-Conf & ZsRE-Conf."""
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}
    cids_by_dme = {
        (ds, m, ed): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
        for ds in DATASETS
        for m in MODELS
        for ed in EDITORS
    }
    mb_ctrl = {}
    for m in MODELS:
        if m == c37.DEEP:
            mb_ctrl[m] = read_json(ROOT / "results/phase35_deepseek/locators/multibank_deepseek-llm-7b-base.json")
        else:
            mb_ctrl[m] = read_json(ROOT / f"results/phase21_oprank/controls/targeted_controls_{m}.json")

    out: dict[str, Any] = {}
    rng = np.random.default_rng(202761)
    n_boot = 10000

    for ds in DATASETS:
        pairs = [(m, ed) for m in MODELS for ed in EDITORS]
        all_cids = sorted(set().union(*(set(cids_by_dme[(ds, m, ed)]) for m, ed in pairs)))
        cid_to_i = {c: i for i, c in enumerate(all_cids)}
        n_u = len(all_cids)
        n_b = len(BANK_IDS)

        h_stat = np.zeros((6, n_b, n_u))
        h_fix = np.zeros((6, n_b, n_u))
        h_simp = np.zeros((6, n_b, n_u))
        h_dyn = np.zeros((6, n_b, n_u))
        mask = np.zeros((6, n_u))

        for pi, (m, ed) in enumerate(pairs):
            ml = _cand_mask_r5(depths[m], "C0_full")
            fl = c37.FIXED_LAYERS[ed]
            for cid in cids_by_dme[(ds, m, ed)]:
                ci = cid_to_i[cid]
                mask[pi, ci] = 1.0
                h_fix[pi, :, ci] = float(cache[(ds, m, ed, cid, fl)]["h_score"])
            for bi, bid in enumerate(BANK_IDS):
                prefix = f"{ds}__{bid}"
                ctrls = r2.build_control_arrays(npzs[m], prefix)
                unit_ts = npzs[m][f"{prefix}__unit_key_ts"]
                l_full = r2.static_pick_from_ts(ctrls["r_full" if ed == "rome" else "ae_full"], ml)["selected_layer"]
                l_simp = r2.static_pick_from_ts(unit_ts if ed == "rome" else ctrls["ae_mean_scale"], ml)["selected_layer"]
                dyn_map = mb_ctrl[m]["datasets"][ds]["same_bank_alll"][ed][bid]
                for cid in cids_by_dme[(ds, m, ed)]:
                    ci = cid_to_i[cid]
                    h_stat[pi, bi, ci] = float(cache[(ds, m, ed, cid, l_full)]["h_score"])
                    h_simp[pi, bi, ci] = float(cache[(ds, m, ed, cid, l_simp)]["h_score"])
                    h_dyn[pi, bi, ci] = float(cache[(ds, m, ed, cid, int(dyn_map[cid]))]["h_score"])

        def two_way_ci(a_mat: np.ndarray, b_mat: np.ndarray) -> dict[str, Any]:
            diff = a_mat - b_mat  # (6, 10, U)
            denom_obs = mask.sum(axis=1)  # (6,)
            obs = float(((diff.mean(axis=1) * mask).sum(axis=1) / denom_obs).mean())
            bank_vals = [float(((diff[:, bi, :] * mask).sum(axis=1) / denom_obs).mean()) for bi in range(n_b)]

            b_idx = rng.integers(0, n_b, size=(n_boot, n_b))
            b_w = np.zeros((n_boot, n_b))
            np.add.at(b_w, (np.arange(n_boot)[:, None], b_idx), 1.0 / n_b)

            draws = np.empty(n_boot)
            for st in range(0, n_boot, 500):
                en = min(st + 500, n_boot)
                r_idx = rng.integers(0, n_u, size=(en - st, n_u))
                r_w = np.zeros((en - st, n_u))
                np.add.at(r_w, (np.arange(en - st)[:, None], r_idx), 1.0)
                den = r_w @ mask.T  # (C, 6)
                num = np.einsum("cb,ci,pi,pbi->cp", b_w[st:en], r_w, mask, diff)
                draws[st:en] = (num / den).mean(axis=1)
            return {
                "mean": obs,
                "bank_min_max": [float(min(bank_vals)), float(max(bank_vals))],
                "bank_sd": float(np.std(bank_vals, ddof=1)),
                "two_way_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            }

        out[ds] = {
            "static_minus_fixed": two_way_ci(h_stat, h_fix),
            "static_minus_dynamic": two_way_ci(h_stat, h_dyn),
            "simplified_minus_full": two_way_ci(h_simp, h_stat),
            "dynamic_loaded": True,
        }
    return out


def main() -> None:
    print("[Round5] Loading caches and Scan-100 panel...")
    panel = read_json(r2.EMP100_MANIFEST)
    emp_vals = {m: emp100.read_subset_panel(panel, m, "combined_100")[0] for m in MODELS}
    cache = r2.load_all_endpoints()
    npzs = {m: np.load(OUT_DIR / f"exp1_raw_{m}.npz") for m in MODELS}

    print("[Round5] Running Analysis 1: LOMO-Depth...")
    a1 = compute_analysis_1_lomo(cache, npzs, emp_vals)

    print("[Round5] Running Analysis 2a: Matched-Candidate Ablations...")
    a2a = compute_analysis_2a_matched_ablation(cache, npzs)

    print("[Round5] Running Analysis 2b: Depth-Residualized Bootstrap Diagnostics...")
    a2b = compute_analysis_2b_depth_boot(emp_vals)

    print("[Round5] Running Analysis 2c: Two-Way Cross-Resampling...")
    a2c = compute_analysis_2c_two_way_resampling(cache, npzs)

    summary = {
        "analysis_1_lomo_depth": a1,
        "analysis_2a_matched_ablation": a2a,
        "analysis_2b_depth_boot": a2b,
        "analysis_2c_two_way_resampling": a2c,
    }
    save(OUT_DIR / "phase48_round5_summary.json", summary)

    print("\n=== ROUND 5 SUMMARY ===")
    for ds in DATASETS:
        m = a1["held_out"][ds]["main"]
        t = a1["held_out"][ds]["ten_sets"]
        print(f"A1 LOMO {ds} MAIN AE: { {k: round(v,4) for k,v in m['ae_means'].items()} } | LOMO-Full={m['ae_lomo_minus_full']['delta']:+.4f} {m['ae_lomo_minus_full']['ci95']} | 6pair LOMO-Full={m['combined_6pair_lomo_minus_full']['mean_a']:.4f} vs {m['combined_6pair_lomo_minus_full']['mean_b']:.4f}")
        print(f"A1 LOMO {ds} 10-SET AE: Full={t['ae_lo']['ae_full']:.4f} MeanSc={t['ae_lo']['ae_mean_scale']:.4f} Const={t['ae_lo']['ae_constant']:.4f} LOMO=[{t['ae_lo']['ae_lomo']:.4f},{t['ae_hi']['ae_lomo']:.4f}]")
    print(f"A1 LOMO Scan-100 10-SET AE: { {k: round(v,4) for k,v in a1['cf_scan_10sets']['ae_means'].items()} } | unique_missing={a1['lomo_ten_set_unique_missing_endpoints']}")

    print("\nA2a Matched Ablations (unique missing =", a2a["unique_missing_endpoints"], "):")
    for ds in DATASETS:
        for ed in EDITORS:
            for cn, cd in a2a[ds][ed].items():
                for grp in ("main", "ten_sets"):
                    e = cd[grp]
                    print(f"  {ds} {ed} {cn} {grp}: Full={e['means_lo']['full']:.4f} NoT=[{e['means_lo']['no_transfer']:.4f},{e['means_hi']['no_transfer']:.4f}] NoB={e['means_lo']['no_spillover']:.4f} chg={e['changed_vs_full']}")

    print("\nA2b Depth-Residualized C2 (10,000 boot):")
    for deg in ("raw", "lin", "quad"):
        d = a2b[deg]
        print(f"  {deg}: S_H={d['S_H']['mean']:+.4f} {d['S_H']['ci95']} | Cross={d['cross_editor']['mean']:+.4f} {d['cross_editor']['ci95']} | T_diff={d['T_diff_Gen_minus_Loc']['mean']:+.4f} {d['T_diff_Gen_minus_Loc']['ci95']} | -B_diff={d['negB_diff_Loc_minus_Gen']['mean']:+.4f} {d['negB_diff_Loc_minus_Gen']['ci95']} | Eff1={d['Eff1_T_Gen']['mean']:+.4f} {d['Eff1_T_Gen']['ci95']}")
        if deg == "quad":
            print("   quad cross per model:", {k: (round(v["rho"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in d["cross_editor_per_model"].items()})

    print("\nA2c Two-Way Cross-Resampling:")
    print(json.dumps(a2c, indent=2))


if __name__ == "__main__":
    main()
