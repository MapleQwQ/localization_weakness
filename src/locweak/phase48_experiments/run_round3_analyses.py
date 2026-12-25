"""Phase 48 Round 3 Formal Reproducible CPU Analyses:
  1. Unified all-model-eligible Table 15 (CF-Conf 187/200/200, ZsRE-Conf 200/200/200)
     with shared-request-ID bootstrap (seed=202710, 10,000 draws) & strict arithmetic assertions
     verifying unrounded (mean_a - mean_b) == paired_delta on EVERY row.
  2. Experiment A1: Cross-editor relative layer advantage prediction on the 19,600-edit scan
     (z(mean S_R) - z(mean S_AE) vs mean H_R - mean H_AE across C0/C1/C2, 10,000 bootstraps).
  3. Experiment A2: Matched scale-profile controls on Scan-100 (MeanSc vs factor-free depth
     curve sqrt((l+1)/L), 1,000 layer permutations, and monotone isotonic trend).
  4. Experiment B1: Common-vote calibration control across CT, WilKE, FiDAL, and OpRank
     on the 100-request CounterFact scan (200 random 5-fold splits = 1,000 20/80 splits).
  5. Experiment C1: Exact 20-prompt Voting vs Max Mean Rank Score across main & 10 sets,
     plus Llama-3.1/ROME fixed-score voter scaling (20/40/100 voters) on ZsRE-Conf.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from ..assets import ROOT, read_json
from ..phase4_utils import save
from ..phase21_oprank.oprank_frozen import rank_norm
from ..phase28_fixed.common import EDITORS
from ..phase37_empirical_expansion import analyze_emp100 as emp100
from ..phase46_experiments.analyze_exp_b_alphaedit_scale import BANK_IDS, DATASETS, MODELS
from . import analyze_phase48_round2 as r2

OUT_DIR = ROOT / "results/phase48_experiments"
MISSING_DIR = OUT_DIR / "missing_edits"


def req_paired_eligible_boot(
    per_model_a: dict[str, dict[str, float]],
    per_model_b: dict[str, dict[str, float]],
    seed: int = 202710,
    draws: int = 10000,
) -> dict[str, Any]:
    """Exact all-model-eligible equal-weight macro contrast with shared-request-ID resampling.

    Each model contributes the mean over its own eligible requests; models are weighted equally.
    Every bootstrap draw resamples the union of request IDs jointly across all 3 models,
    retaining each model's exact eligibility mask and recomputing its eligible denominator.
    """
    all_cids = sorted(set().union(*(set(d.keys()) for d in per_model_a.values())))
    n_u = len(all_cids)
    cid_to_idx = {c: i for i, c in enumerate(all_cids)}
    m_list = list(per_model_a.keys())
    n_m = len(m_list)

    va = np.zeros((n_m, n_u), dtype=np.float64)
    vb = np.zeros((n_m, n_u), dtype=np.float64)
    mask = np.zeros((n_m, n_u), dtype=np.float64)
    for mi, m in enumerate(m_list):
        for cid, val_a in per_model_a[m].items():
            idx = cid_to_idx[cid]
            va[mi, idx] = float(val_a)
            vb[mi, idx] = float(per_model_b[m][cid])
            mask[mi, idx] = 1.0

    # Exact observed all-model-eligible means
    denom_obs = mask.sum(axis=1)
    mean_a_m = (va * mask).sum(axis=1) / denom_obs
    mean_b_m = (vb * mask).sum(axis=1) / denom_obs
    mean_a = float(mean_a_m.mean())
    mean_b = float(mean_b_m.mean())
    obs_diff = float(mean_a - mean_b)

    # Exact paired per-request weighted difference vector for sign-flip test
    # Note: sum_j w_j = 0? No: obs_diff = sum_j ( (1/M) sum_m (mask[m,j]/denom_obs[m]) * (va[m,j]-vb[m,j]) )
    w_diff = (((va - vb) * mask) / denom_obs[:, None]).mean(axis=0)
    assert abs(float(w_diff.sum()) - obs_diff) < 1e-12, "Weighted diff sum mismatch!"

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(draws, dtype=np.float64)
    # Chunked vectorized bootstrap
    diff_mat = (va - vb) * mask  # (M, U)
    for s in range(0, draws, 1000):
        e = min(s + 1000, draws)
        idx = rng.integers(0, n_u, size=(e - s, n_u))  # (C, U)
        num = diff_mat[:, idx].sum(axis=2)  # (M, C)
        den = mask[:, idx].sum(axis=2)      # (M, C)
        boot_diffs[s:e] = (num / den).mean(axis=0)

    signs = rng.choice((-1.0, 1.0), size=(draws, n_u))
    perm = (signs * w_diff[None, :]).sum(axis=1)
    p = float((np.sum(np.abs(perm) >= abs(obs_diff) - 1e-15) + 1) / (draws + 1))

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": obs_diff,
        "ci95": [float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))],
        "p_two_sided": p,
        "per_model_n": {m: int(denom_obs[mi]) for mi, m in enumerate(m_list)},
        "union_n": int(n_u),
    }


def isotonic_increasing(y: np.ndarray) -> np.ndarray:
    """Exact Pool-Adjacent-Violators Algorithm (PAVA) for non-decreasing isotonic regression."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    blocks: list[list[float]] = []  # [sum, count, start, end]
    for i in range(n):
        blocks.append([float(y[i]), 1.0, i, i])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[0] += b2[0]
            b1[1] += b2[1]
            b1[3] = b2[3]
    out = np.empty(n, dtype=np.float64)
    for s, c, st, en in blocks:
        out[st : en + 1] = s / c
    return out


def compute_unified_table15(cache: dict, npzs: dict) -> dict[str, Any]:
    """Recompute Table 15 with 100% unified all-model-eligible means and contrasts."""
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}
    ae_ctrls = ("ae_full", "ae_key_ae", "ae_key_rome", "ae_mean_scale", "ae_bare_t", "ae_bare_only")
    cids_by_dm = {
        (ds, m): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == "alphaedit"})
        for ds in DATASETS
        for m in MODELS
    }

    out: dict[str, Any] = {}
    for ds in DATASETS:
        out[ds] = {}
        per_c_req: dict[str, dict[str, dict[str, dict[str, float]]]] = {}  # cname -> ctrl -> model -> cid -> H
        for cname in r2.CAND_SETS:
            per_c_req[cname] = {c: {m: {} for m in MODELS} for c in ae_ctrls}
            bank_macro = {c: np.zeros(len(BANK_IDS)) for c in ae_ctrls}
            for m in MODELS:
                depth = depths[m]
                ml = r2.cand_mask(depth, cname)
                cids = cids_by_dm[(ds, m)]
                for bi, bid in enumerate(BANK_IDS):
                    ctrls = r2.build_control_arrays(npzs[m], f"{ds}__{bid}")
                    m_full = np.isfinite(ctrls["ae_full"]).all(axis=2) & ml[None, :]
                    m_ka = np.isfinite(ctrls["ae_key_ae"]).all(axis=2) & ml[None, :]
                    m_kr = np.isfinite(ctrls["ae_key_rome"]).all(axis=2) & ml[None, :]
                    m_c3 = m_full & m_ka & m_kr
                    for c in ae_ctrls:
                        if c == "ae_bare_only":
                            sel = r2.static_pick_max_scalar(ctrls["ae_c0"], ml)["selected_layer"]
                        elif c in ("ae_full", "ae_key_ae", "ae_key_rome"):
                            arr = ctrls[c].copy()
                            arr[~m_c3] = np.nan
                            sel = r2.static_pick_from_ts(arr, ml)["selected_layer"]
                        else:
                            sel = r2.static_pick_from_ts(ctrls[c], ml)["selected_layer"]
                        hs = np.array([float(cache[(ds, m, "alphaedit", cid, sel)]["h_score"]) for cid in cids])
                        bank_macro[c][bi] += float(hs.mean()) / len(MODELS)
                        for cid, hv in zip(cids, hs, strict=True):
                            per_c_req[cname][c][m][cid] = per_c_req[cname][c][m].get(cid, 0.0) + float(hv) / len(BANK_IDS)

            d_scale = req_paired_eligible_boot(per_c_req[cname]["ae_key_ae"], per_c_req[cname]["ae_key_rome"], seed=202710)
            d_dir = req_paired_eligible_boot(per_c_req[cname]["ae_full"], per_c_req[cname]["ae_key_ae"], seed=202710)
            d_bt = req_paired_eligible_boot(per_c_req[cname]["ae_full"], per_c_req[cname]["ae_bare_t"], seed=202710)
            d_ms = req_paired_eligible_boot(per_c_req[cname]["ae_full"], per_c_req[cname]["ae_mean_scale"], seed=202710)
            d_bo = req_paired_eligible_boot(per_c_req[cname]["ae_full"], per_c_req[cname]["ae_bare_only"], seed=202710)

            means = {c: float(np.mean([np.mean(list(per_c_req[cname][c][m].values())) for m in MODELS])) for c in ae_ctrls}
            # Strict arithmetic identity assertion!
            assert abs((means["ae_key_ae"] - means["ae_key_rome"]) - d_scale["delta"]) < 1e-12
            assert abs((means["ae_full"] - means["ae_key_ae"]) - d_dir["delta"]) < 1e-12
            assert abs((means["ae_full"] - means["ae_bare_t"]) - d_bt["delta"]) < 1e-12
            assert abs((means["ae_full"] - means["ae_mean_scale"]) - d_ms["delta"]) < 1e-12
            assert abs((means["ae_full"] - means["ae_bare_only"]) - d_bo["delta"]) < 1e-12

            bdiff = bank_macro["ae_key_ae"] - bank_macro["ae_key_rome"]
            wtl = [int(np.sum(bdiff > 1e-12)), int(np.sum(np.abs(bdiff) <= 1e-12)), int(np.sum(bdiff < -1e-12))]
            out[ds][cname] = {
                "means": means,
                "wtl_scale": wtl,
                "delta_scale": d_scale,
                "delta_dir": d_dir,
                "full_minus_bare_t": d_bt,
                "full_minus_mean_scale": d_ms,
                "full_minus_bare_only": d_bo,
            }

        # Paired reduction C0 - C1 and C0 - C2 under exact same eligible-request protocol
        def diff_dict(c_name: str) -> dict[str, dict[str, float]]:
            return {
                m: {cid: per_c_req[c_name]["ae_key_ae"][m][cid] - per_c_req[c_name]["ae_key_rome"][m][cid] for cid in cids_by_dm[(ds, m)]}
                for m in MODELS
            }

        out[ds]["scale_reduction_C0_minus_C1"] = req_paired_eligible_boot(diff_dict("C0_full"), diff_dict("C1_L4plus"), seed=202710)
        out[ds]["scale_reduction_C0_minus_C2"] = req_paired_eligible_boot(diff_dict("C0_full"), diff_dict("C2_L4_Lminus2"), seed=202710)
    return out


def compute_exp_a1_relative_editor(emp_vals: dict) -> dict[str, Any]:
    """A1: Cross-editor relative layer advantage prediction on 19,600-edit scan."""
    npzs2 = {m: np.load(OUT_DIR / f"exp2_emp100_signals_{m}.npz") for m in MODELS}
    rng = np.random.default_rng(202749)
    n_req = 100
    n_boot = 10000
    boot_idx = rng.integers(0, n_req, size=(n_boot, n_req))

    def zscore(v: np.ndarray) -> np.ndarray:
        sd = float(np.std(v))
        return (v - float(np.mean(v))) / sd if sd > 1e-12 else np.zeros_like(v)

    out: dict[str, Any] = {}
    for cname in r2.CAND_SETS:
        per_model = {}
        macro_obs = []
        macro_draws = np.zeros(n_boot)
        for m in MODELS:
            depth = emp_vals[m]["rome"].shape[1]
            ml = r2.cand_mask(depth, cname)
            s_by_ed = {}
            h_by_ed = {}
            for ed in EDITORS:
                t_raw = npzs2[m][f"{ed}__T"].copy()
                b_raw = npzs2[m][f"{ed}__B"].copy()
                t_raw[:, ~ml] = np.nan
                b_raw[:, ~ml] = np.nan
                s_mat = np.full((n_req, depth), np.nan)
                for i in range(n_req):
                    s_mat[i] = rank_norm(t_raw[i]) + rank_norm(-b_raw[i])
                s_by_ed[ed] = s_mat[:, ml]
                h_by_ed[ed] = emp_vals[m][ed][:, ml, 4]

            x_obs = zscore(np.nanmean(s_by_ed["rome"], axis=0)) - zscore(np.nanmean(s_by_ed["alphaedit"], axis=0))
            y_obs = np.nanmean(h_by_ed["rome"], axis=0) - np.nanmean(h_by_ed["alphaedit"], axis=0)
            rho_obs = float(spearmanr(x_obs, y_obs).statistic)

            draws_m = np.empty(n_boot)
            for s in range(0, n_boot, 1000):
                e = min(s + 1000, n_boot)
                idx = boot_idx[s:e]  # (C, N)
                sr = np.nanmean(s_by_ed["rome"][idx], axis=1)  # (C, Lc)
                sa = np.nanmean(s_by_ed["alphaedit"][idx], axis=1)
                hr = np.nanmean(h_by_ed["rome"][idx], axis=1)
                ha = np.nanmean(h_by_ed["alphaedit"][idx], axis=1)
                sr_z = (sr - sr.mean(axis=1, keepdims=True)) / np.maximum(sr.std(axis=1, keepdims=True), 1e-12)
                sa_z = (sa - sa.mean(axis=1, keepdims=True)) / np.maximum(sa.std(axis=1, keepdims=True), 1e-12)
                draws_m[s:e] = r2._vec_row_spearman(sr_z - sa_z, hr - ha)

            per_model[m] = {
                "rho": rho_obs,
                "ci95": [float(np.nanpercentile(draws_m, 2.5)), float(np.nanpercentile(draws_m, 97.5))],
            }
            macro_obs.append(rho_obs)
            macro_draws += draws_m / len(MODELS)

        out[cname] = {
            "macro_rho": float(np.mean(macro_obs)),
            "macro_ci95": [float(np.nanpercentile(macro_draws, 2.5)), float(np.nanpercentile(macro_draws, 97.5))],
            "per_model": per_model,
        }
    return out


def compute_exp_a2_scale_profiles(emp_vals: dict, npzs: dict) -> dict[str, Any]:
    """A2: Matched scale-profile controls on Scan-100 (MeanSc vs sqrt depth, layer perm, isotonic)."""
    depths = {m: emp_vals[m]["alphaedit"].shape[1] for m in MODELS}
    rng = np.random.default_rng(202750)
    n_perm = 1000
    out: dict[str, Any] = {}

    for cname in r2.CAND_SETS:
        req_mean_sc = np.zeros(100)
        req_sqrt = np.zeros(100)
        req_iso = np.zeros(100)
        perm_macro = np.zeros(n_perm)

        for m in MODELS:
            depth = depths[m]
            ml = r2.cand_mask(depth, cname)
            cand_idx = np.where(ml)[0]
            h_mat = emp_vals[m]["alphaedit"][:, :, 4]  # (100, L)
            sqrt_curve = np.sqrt((np.arange(depth, dtype=np.float64) + 1.0) / depth)

            for bid in BANK_IDS:
                prefix = f"cf_confirm__{bid}"
                unit_ts = npzs[m][f"{prefix}__unit_key_ts"]
                c0_ae = npzs[m][f"{prefix}__alphaedit__c0"]
                c0_pos = np.where(np.isfinite(c0_ae) & (c0_ae > 0.0), c0_ae, np.nan)
                with np.errstate(all="ignore"):
                    layer_mean_c0 = np.nanmean(c0_pos, axis=0)

                def eval_scale(scale_vec: np.ndarray) -> np.ndarray:
                    ts = np.full_like(unit_ts, np.nan)
                    for l in cand_idx:
                        if np.isfinite(scale_vec[l]) and scale_vec[l] > 0.0:
                            ts[:, l, :] = unit_ts[:, l, :] * scale_vec[l]
                    sel = r2.static_pick_from_ts(ts, ml)["selected_layer"]
                    return h_mat[:, sel]

                req_mean_sc += eval_scale(layer_mean_c0) / (len(MODELS) * len(BANK_IDS))
                req_sqrt += eval_scale(sqrt_curve) / (len(MODELS) * len(BANK_IDS))

                iso_vec = np.full(depth, np.nan)
                valid_c = [l for l in cand_idx if np.isfinite(layer_mean_c0[l]) and layer_mean_c0[l] > 0.0]
                iso_vals = isotonic_increasing(np.array([layer_mean_c0[l] for l in valid_c]))
                for l, iv in zip(valid_c, iso_vals, strict=True):
                    iso_vec[l] = iv
                req_iso += eval_scale(iso_vec) / (len(MODELS) * len(BANK_IDS))

                # Fast vectorized 1,000 layer permutations of valid_c scales
                vals_c = np.array([layer_mean_c0[l] for l in valid_c])
                v_idx = np.array(valid_c, dtype=int)
                u_t = unit_ts[:, v_idx, 0]  # (20, Lc)
                u_b = unit_ts[:, v_idx, 1]  # (20, Lc)
                lc = len(v_idx)
                grid = np.linspace(0.0, 1.0, lc)
                for p in range(n_perm):
                    pv = rng.permutation(vals_c)  # (Lc,)
                    t_p = u_t * pv[None, :]
                    b_p = -u_b * pv[None, :]
                    # Exact mergesort rank_norm across axis=1 for all 20 prompts
                    ot = np.argsort(t_p, axis=1, kind="mergesort")
                    ob = np.argsort(b_p, axis=1, kind="mergesort")
                    rt = np.empty_like(t_p)
                    rb = np.empty_like(b_p)
                    rows_i = np.arange(20)[:, None]
                    rt[rows_i, ot] = grid[None, :]
                    rb[rows_i, ob] = grid[None, :]
                    s_p = rt + rb
                    p_picks = np.argmax(s_p, axis=1)  # argmax returns first (lowest) index on ties!
                    cnt = Counter(int(x) for x in p_picks)
                    max_c = max(cnt.values())
                    tied = [k for k, c in cnt.items() if c == max_c]
                    if len(tied) == 1:
                        best_k = tied[0]
                    else:
                        ms = s_p.mean(axis=0)
                        best_k = sorted(tied, key=lambda k: (-float(ms[k]), k))[0]
                    sel_l = int(v_idx[best_k])
                    perm_macro[p] += float(h_mat[:, sel_l].mean()) / (len(MODELS) * len(BANK_IDS))

        out[cname] = {
            "mean_sc_H": float(req_mean_sc.mean()),
            "sqrt_depth_H": float(req_sqrt.mean()),
            "isotonic_H": float(req_iso.mean()),
            "layer_perm_mean_H": float(perm_macro.mean()),
            "layer_perm_95range": [float(np.percentile(perm_macro, 2.5)), float(np.percentile(perm_macro, 97.5))],
            "mean_sc_minus_isotonic": r2.paired_boot(req_mean_sc - req_iso, seed=202750),
            "mean_sc_minus_sqrt": r2.paired_boot(req_mean_sc - req_sqrt, seed=202750),
        }
    return out


def compute_exp_b1_common_vote(emp_vals: dict, emp_picks: dict, emp_scores: dict) -> dict[str, Any]:
    """B1: Common-vote calibration control across CT, WilKE, FiDAL, OpRank on Scan-100."""
    npzs2 = {m: np.load(OUT_DIR / f"exp2_emp100_signals_{m}.npz") for m in MODELS}
    rng = np.random.default_rng(202751)
    n_repeats = 200  # 200 x 5 folds = 1,000 splits (20 vote / 80 eval)

    # Precompute per-model, per-editor, per-method (picks [100], tie_scores [100, L])
    methods = ("CT", "WilKE", "FiDAL-down@1", "OpRank")
    picks_by: dict[tuple[str, str, str], np.ndarray] = {}
    scores_by: dict[tuple[str, str, str], np.ndarray | None] = {}

    for m in MODELS:
        depth = emp_vals[m]["rome"].shape[1]
        for ed in EDITORS:
            for meth in ("CT", "WilKE", "FiDAL-down@1"):
                picks_by[(m, ed, meth)] = np.asarray(emp_picks[m][meth], dtype=int)
                sc = emp_scores[m].get(meth)
                scores_by[(m, ed, meth)] = np.asarray(sc, dtype=np.float64) if sc is not None else None
            s_op = npzs2[m][f"{ed}__S"]
            # Exact lowest-layer tie break
            op_p = np.array([int(np.where(s_op[i] == np.nanmax(s_op[i]))[0][0]) for i in range(100)], dtype=int)
            picks_by[(m, ed, "OpRank")] = op_p
            scores_by[(m, ed, "OpRank")] = s_op

    dyn_means = {}
    vote_means = {meth: [] for meth in methods}
    for meth in methods:
        dyn_means[meth] = float(
            np.mean([emp_vals[m][ed][np.arange(100), picks_by[(m, ed, meth)], 4].mean() for m in MODELS for ed in EDITORS])
        )

    for _ in range(n_repeats):
        perm = rng.permutation(100)
        for fold in range(5):
            cal_idx = perm[fold * 20 : (fold + 1) * 20]
            eval_idx = np.concatenate([perm[: fold * 20], perm[(fold + 1) * 20 :]])
            for meth in methods:
                split_h = 0.0
                for m in MODELS:
                    for ed in EDITORS:
                        cal_picks = picks_by[(m, ed, meth)][cal_idx]
                        cnt = Counter(int(x) for x in cal_picks)
                        max_c = max(cnt.values())
                        tied = [l for l, c in cnt.items() if c == max_c]
                        sc = scores_by[(m, ed, meth)]
                        if len(tied) > 1 and sc is not None:
                            ms = {l: float(np.nanmean(sc[cal_idx, l])) for l in tied}
                            sel = sorted(tied, key=lambda l: (-ms[l], l))[0]
                        else:
                            sel = min(tied)
                        split_h += float(emp_vals[m][ed][eval_idx, sel, 4].mean()) / 6.0
                vote_means[meth].append(split_h)

    return {
        "n_splits": n_repeats * 5,
        "methods": {
            meth: {
                "dynamic_H": dyn_means[meth],
                "common_vote_H": float(np.mean(vote_means[meth])),
                "common_vote_sd": float(np.std(vote_means[meth], ddof=1)),
                "gain": float(np.mean(vote_means[meth]) - dyn_means[meth]),
            }
            for meth in methods
        },
        "oprank_minus_ct_vote": float(np.mean(vote_means["OpRank"]) - np.mean(vote_means["CT"])),
        "oprank_minus_wilke_vote": float(np.mean(vote_means["OpRank"]) - np.mean(vote_means["WilKE"])),
    }


def compute_exp_c1_aggregation(cache: dict, npzs: dict) -> dict[str, Any]:
    """C1: 20-prompt Voting vs Max Mean Rank Score across main & 10 sets + Llama/ROME voter scaling."""
    out: dict[str, Any] = {"agg_20": {}, "missing_mean_rank": [], "llama_zsre_voters": {}}
    cids_by_dme = {
        (ds, m, ed): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
        for ds in DATASETS
        for m in MODELS
        for ed in EDITORS
    }

    for ds in DATASETS:
        out["agg_20"][ds] = {}
        for grp, bids in (("main", ("bank_00_orig",)), ("ten_sets", BANK_IDS)):
            same = 0
            tot = 0
            vote_bank_h = np.zeros(len(bids))
            mean_bank_lo = np.zeros(len(bids))
            mean_bank_hi = np.zeros(len(bids))
            ed_vote = {ed: 0.0 for ed in EDITORS}
            ed_mean_lo = {ed: 0.0 for ed in EDITORS}
            ed_mean_hi = {ed: 0.0 for ed in EDITORS}

            for m in MODELS:
                for ed in EDITORS:
                    cids = cids_by_dme[(ds, m, ed)]
                    for bi, bid in enumerate(bids):
                        ts = npzs[m][f"{ds}__{bid}__{ed}__own"]  # (20, L, 2)
                        depth = ts.shape[1]
                        s_mat = np.full((20, depth), np.nan)
                        picks = []
                        for i in range(20):
                            s = rank_norm(ts[i, :, 0]) + rank_norm(-ts[i, :, 1])
                            s_mat[i] = s
                            good = np.where(np.isfinite(s))[0]
                            best_v = np.max(s[good])
                            picks.append(int(good[np.where(s[good] == best_v)[0][0]]))
                        m_scores = [float(np.nanmean(s_mat[:, l])) if np.isfinite(s_mat[:, l]).any() else -1.0 for l in range(depth)]
                        cnt = Counter(picks)
                        max_c = max(cnt.values())
                        l_vote = sorted([l for l, c in cnt.items() if c == max_c], key=lambda l: (-m_scores[l], l))[0]
                        max_ms = max(m_scores)
                        l_mean = min(l for l, v in enumerate(m_scores) if v == max_ms)

                        tot += 1
                        if l_vote == l_mean:
                            same += 1

                        hv = float(np.mean([float(cache[(ds, m, ed, cid, l_vote)]["h_score"]) for cid in cids]))
                        vote_bank_h[bi] += hv / 6.0
                        ed_vote[ed] += hv / (3.0 * len(bids))

                        miss = [cid for cid in cids if (ds, m, ed, cid, l_mean) not in cache]
                        if miss:
                            out["missing_mean_rank"].append({"dataset": ds, "model": m, "editor": ed, "bank": bid, "layer": l_mean, "n_missing": len(miss), "case_ids": miss})
                        present = [float(cache[(ds, m, ed, cid, l_mean)]["h_score"]) for cid in cids if (ds, m, ed, cid, l_mean) in cache]
                        h_lo = sum(present) / len(cids)
                        h_hi = (sum(present) + len(miss)) / len(cids)
                        mean_bank_lo[bi] += h_lo / 6.0
                        mean_bank_hi[bi] += h_hi / 6.0
                        ed_mean_lo[ed] += h_lo / (3.0 * len(bids))
                        ed_mean_hi[ed] += h_hi / (3.0 * len(bids))

            out["agg_20"][ds][grp] = {
                "same_layer_count": f"{same}/{tot}",
                "vote_H": float(vote_bank_h.mean()),
                "vote_sd": float(np.std(vote_bank_h, ddof=1)) if len(bids) > 1 else 0.0,
                "mean_rank_H_lo": float(mean_bank_lo.mean()),
                "mean_rank_H_hi": float(mean_bank_hi.mean()),
                "mean_rank_sd_exact": float(np.std(mean_bank_lo, ddof=1)) if (len(bids) > 1 and np.allclose(mean_bank_lo, mean_bank_hi)) else None,
                "per_editor": {
                    ed: {"vote_H": ed_vote[ed], "mean_rank_lo": ed_mean_lo[ed], "mean_rank_hi": ed_mean_hi[ed]}
                    for ed in EDITORS
                },
            }

    # Llama-3.1/ROME ZsRE fixed-score voter scaling (20, 40, 100 voters across the 10 disjoint sets)
    m, ds, ed = "llama3.1", "zsre_confirm", "rome"
    cids = cids_by_dme[(ds, m, ed)]
    bank_picks = []
    bank_s = []
    for bid in BANK_IDS:
        ts = npzs[m][f"{ds}__{bid}__{ed}__own"]
        depth = ts.shape[1]
        s_mat = np.full((20, depth), np.nan)
        picks = []
        for i in range(20):
            s = rank_norm(ts[i, :, 0]) + rank_norm(-ts[i, :, 1])
            s_mat[i] = s
            good = np.where(np.isfinite(s))[0]
            picks.append(int(good[np.where(s[good] == np.max(s[good]))[0][0]]))
        bank_picks.append(picks)
        bank_s.append(s_mat)

    for k_banks, label in ((1, "20_voters"), (2, "40_voters"), (5, "100_voters")):
        combos = list(combinations(range(10), k_banks))
        l1_cnt = 0
        hs = []
        for comb in combos:
            all_p = [p for bi in comb for p in bank_picks[bi]]
            all_s = np.concatenate([bank_s[bi] for bi in comb], axis=0)
            ms = [float(np.nanmean(all_s[:, l])) for l in range(all_s.shape[1])]
            cnt = Counter(all_p)
            max_c = max(cnt.values())
            sel = sorted([l for l, c in cnt.items() if c == max_c], key=lambda l: (-ms[l], l))[0]
            if sel == 1:
                l1_cnt += 1
            hs.append(float(np.mean([float(cache[(ds, m, ed, cid, sel)]["h_score"]) for cid in cids])))
        out["llama_zsre_voters"][label] = {
            "n_combinations": len(combos),
            "l1_frac": l1_cnt / len(combos),
            "l1_count": f"{l1_cnt}/{len(combos)}",
            "mean_H": float(np.mean(hs)),
        }
    return out


def main() -> None:
    panel = read_json(r2.EMP100_MANIFEST)
    emp_vals, emp_picks, emp_scores = {}, {}, {}
    for m in MODELS:
        v, p, sc, _, _ = emp100.read_subset_panel(panel, m, "combined_100")
        emp_vals[m], emp_picks[m], emp_scores[m] = v, p, sc

    cache = r2.load_all_endpoints()
    npzs = {m: np.load(OUT_DIR / f"exp1_raw_{m}.npz") for m in MODELS}

    t15 = compute_unified_table15(cache, npzs)
    a1 = compute_exp_a1_relative_editor(emp_vals)
    a2 = compute_exp_a2_scale_profiles(emp_vals, npzs)
    b1 = compute_exp_b1_common_vote(emp_vals, emp_picks, emp_scores)
    c1 = compute_exp_c1_aggregation(cache, npzs)

    # Also evaluate Static-CT (exact same 20 main unlabeled reference prompts) on CF-Conf & ZsRE-Conf!
    b2_ct: dict[str, Any] = {}
    for ds in DATASETS:
        cids_by_me = {
            (m, ed): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
            for m in MODELS for ed in EDITORS
        }
        per_pair = {}
        per_m_ct: dict[str, dict[str, float]] = {m: {} for m in MODELS}
        per_m_op: dict[str, dict[str, float]] = {m: {} for m in MODELS}
        for m in MODELS:
            ct_rec = read_json(OUT_DIR / f"exp_b2_static_ct_{m}.json")["datasets"][ds]
            l_ct = int(ct_rec["selected_layer_vote"])
            for ed in EDITORS:
                ts_op = npzs[m][f"{ds}__bank_00_orig__{ed}__own"]
                l_op = r2.static_pick_from_ts(ts_op, np.ones(ts_op.shape[1], dtype=bool))["selected_layer"]
                cids = cids_by_me[(m, ed)]
                h_ct = [float(cache[(ds, m, ed, cid, l_ct)]["h_score"]) for cid in cids]
                h_op = [float(cache[(ds, m, ed, cid, l_op)]["h_score"]) for cid in cids]
                per_pair[f"{m}/{ed}"] = {"ct_layer": l_ct, "ct_H": float(np.mean(h_ct)), "op_layer": l_op, "op_H": float(np.mean(h_op))}
                for cid, vc, vo in zip(cids, h_ct, h_op, strict=True):
                    per_m_ct[m][cid] = per_m_ct[m].get(cid, 0.0) + vc / 2.0
                    per_m_op[m][cid] = per_m_op[m].get(cid, 0.0) + vo / 2.0
        b2_ct[ds] = {
            "static_ct_H": float(np.mean([v["ct_H"] for v in per_pair.values()])),
            "oprank_static_H": float(np.mean([v["op_H"] for v in per_pair.values()])),
            "oprank_minus_static_ct": req_paired_eligible_boot(per_m_op, per_m_ct, seed=202710),
            "per_pair": per_pair,
        }

    res = {
        "table15_unified": t15,
        "exp_a1_relative_editor": a1,
        "exp_a2_scale_profiles": a2,
        "exp_b1_common_vote": b1,
        "exp_b2_static_ct_heldout": b2_ct,
        "exp_c1_aggregation": c1,
    }
    save(OUT_DIR / "phase48_round3_summary.json", res)

    print("\n=== 4B. EXP B2: HELD-OUT STATIC-CT (EXACT SAME 20 MAIN PROMPTS) ===")
    for ds in DATASETS:
        d = b2_ct[ds]
        c = d["oprank_minus_static_ct"]
        print(f"  {ds:12s}: Static-CT={d['static_ct_H']:.4f} vs OpRank-Static={d['oprank_static_H']:.4f} | diff={c['delta']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] p={c['p_two_sided']:.4f}")

    print("=== 1. UNIFIED ALL-ELIGIBLE TABLE 15 (10 Sets, AlphaEdit) ===")
    for ds in DATASETS:
        print(f"--- {ds} ---")
        for cname in r2.CAND_SETS:
            d = t15[ds][cname]
            mm = d["means"]
            sc = d["delta_scale"]
            bt = d["full_minus_bare_t"]
            ms = d["full_minus_mean_scale"]
            print(
                f"  {cname:14s}: Full={mm['ae_full']:.3f} KeyAE={mm['ae_key_ae']:.3f} KeyR={mm['ae_key_rome']:.3f} "
                f"MeanSc={mm['ae_mean_scale']:.3f} BareT={mm['ae_bare_t']:.3f} BareOnly={mm['ae_bare_only']:.3f} | "
                f"dScale={sc['delta']:+.3f} [{sc['ci95'][0]:+.3f},{sc['ci95'][1]:+.3f}] p={sc['p_two_sided']:.4f} | "
                f"Full-BareT={bt['delta']:+.3f}(p={bt['p_two_sided']:.4f}) Full-MeanSc={ms['delta']:+.4f}[{ms['ci95'][0]:+.4f},{ms['ci95'][1]:+.4f}]"
            )
        r1 = t15[ds]["scale_reduction_C0_minus_C1"]
        r2c = t15[ds]["scale_reduction_C0_minus_C2"]
        print(f"  C0-C1={r1['delta']:+.3f} [{r1['ci95'][0]:+.3f},{r1['ci95'][1]:+.3f}] p={r1['p_two_sided']:.4f} | C0-C2={r2c['delta']:+.3f} [{r2c['ci95'][0]:+.3f},{r2c['ci95'][1]:+.3f}]")

    print("\n=== 2. EXP A1: CROSS-EDITOR RELATIVE LAYER ADVANTAGE (19,600 Scan) ===")
    for cname in r2.CAND_SETS:
        d = a1[cname]
        pm = ", ".join(f"{m[:2]}={v['rho']:+.3f}" for m, v in d["per_model"].items())
        print(f"  {cname:14s}: Macro={d['macro_rho']:+.3f} [{d['macro_ci95'][0]:+.3f},{d['macro_ci95'][1]:+.3f}] ({pm})")

    print("\n=== 3. EXP A2: SCALE PROFILE CONTROLS (Scan-100, 10 CF Sets) ===")
    for cname in r2.CAND_SETS:
        d = a2[cname]
        mi = d["mean_sc_minus_isotonic"]
        print(
            f"  {cname:14s}: MeanSc={d['mean_sc_H']:.4f} SqrtDepth={d['sqrt_depth_H']:.4f} "
            f"LayerPerm={d['layer_perm_mean_H']:.4f} {d['layer_perm_95range']} Isotonic={d['isotonic_H']:.4f} "
            f"(MeanSc-Iso={mi['mean']:+.4f} [{mi['ci95'][0]:+.4f},{mi['ci95'][1]:+.4f}])"
        )

    print("\n=== 4. EXP B1: COMMON-VOTE CALIBRATION CONTROL (Scan-100, 1000 splits) ===")
    for meth, d in b1["methods"].items():
        print(f"  {meth:8s}: Dynamic={d['dynamic_H']:.4f} -> Vote={d['common_vote_H']:.4f} (SD={d['common_vote_sd']:.4f}, gain={d['gain']:+.4f})")

    print("\n=== 5. EXP C1: 20-PROMPT VOTING VS MEAN-RANK & LLAMA VOTERS ===")
    for ds in DATASETS:
        for grp in ("main", "ten_sets"):
            d = c1["agg_20"][ds][grp]
            print(f"  {ds:12s} {grp:8s}: same={d['same_layer_count']} Vote={d['vote_H']:.4f}(sd={d['vote_sd']:.4f}) MeanRank=[{d['mean_rank_H_lo']:.4f},{d['mean_rank_H_hi']:.4f}](sd={d['mean_rank_sd_exact']})")
    print("  Missing mean-rank entries:", len(c1["missing_mean_rank"]), c1["missing_mean_rank"])
    print("  Llama/ROME ZsRE voters:", c1["llama_zsre_voters"])


if __name__ == "__main__":
    main()
