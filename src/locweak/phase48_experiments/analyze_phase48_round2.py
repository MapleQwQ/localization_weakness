"""Phase 48 Round 2 CPU Analysis:
  - Experiment 1: Restricted-candidate (C0=0..L-1, C1=4..L-1, C2=4..L-2) & same-protocol
    static mechanism controls (Full, Key-AE, Key-R, Mean-scale, Bare-T, Bare-only) on:
      (1A) 100-request CounterFact empirical scan (100% complete on disk)
      (1B) Held-out CF-Conf & ZsRE-Conf (main + 10 disjoint sets; writes missing plan if needed)
  - Experiment 2: Layer-by-layer behavioral validation (T<->Gen, -B<->Loc, S<->H) on the
    19,600-edit empirical scan (layer-aggregated, per-request, and within-request residual
    Spearman with 10,000 shared-request paired bootstraps, across C0/C1/C2).
  - Bonus verification: ZsRE 10-set per-editor breakdown & conservative permutation bounds,
    dynamic score tie rates, and GPT-J / ROS / WikiRec transparency numbers.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from ..assets import ROOT, read_json
from ..phase4_utils import save
from ..phase21_oprank.oprank_frozen import rank_norm, select_oprank_static_from_bank
from ..phase28_fixed.common import EDITORS
from ..phase37_empirical_expansion import analyze_emp100 as emp100
from ..phase46_experiments.analyze_exp_b_alphaedit_scale import (
    BANK_IDS,
    DATASETS,
    MODELS,
    load_combined_cache as load_p46_cache,
)

OUT_DIR = ROOT / "results/phase48_experiments"
MISSING_DIR = OUT_DIR / "missing_edits"
EMP100_MANIFEST = ROOT / "data/phase37_empirical_expansion/emp100_manifest.json"
CAND_SETS = ("C0_full", "C1_L4plus", "C2_L4_Lminus2")


def cand_mask(depth: int, cname: str) -> np.ndarray:
    m = np.zeros(depth, dtype=bool)
    if cname == "C0_full":
        m[:] = True
    elif cname == "C1_L4plus":
        m[4:] = True
    elif cname == "C2_L4_Lminus2":
        m[4 : depth - 1] = True
    else:
        raise ValueError(cname)
    return m


def static_pick_from_ts(ts: np.ndarray, mask_l: np.ndarray) -> dict[str, Any]:
    """Exact frozen OpRank-Static voting restricted to candidate layers mask_l."""
    t = ts[:, :, 0].astype(np.float64).copy()
    b = ts[:, :, 1].astype(np.float64).copy()
    t[:, ~mask_l] = np.nan
    b[:, ~mask_l] = np.nan
    sel, picks, means = select_oprank_static_from_bank(t, b)
    cnt = Counter(picks)
    return {
        "selected_layer": int(sel),
        "top1_votes": int(cnt[sel]) if sel in cnt else 0,
        "picks": [int(x) for x in picks],
        "mean_score": float(means[sel]) if 0 <= sel < len(means) else float("nan"),
    }


def static_pick_max_scalar(vals: np.ndarray, mask_l: np.ndarray) -> dict[str, Any]:
    """Static voting maximizing a single scalar [M, L] (for Bare-only c_0 control)."""
    arr = vals.astype(np.float64).copy()
    arr[:, ~mask_l] = np.nan
    picks = []
    for i in range(arr.shape[0]):
        row = arr[i]
        good = np.where(np.isfinite(row))[0]
        if len(good) == 0:
            continue
        best_val = np.max(row[good])
        best_l = int(good[np.where(row[good] == best_val)[0][0]])  # lowest layer tie-break
        picks.append(best_l)
    means = [float(np.nanmean(arr[:, l])) if np.isfinite(arr[:, l]).any() else -1e9 for l in range(arr.shape[1])]
    if not picks:
        return {"selected_layer": 0, "top1_votes": 0, "picks": [], "mean_score": float("nan")}
    cnt = Counter(picks)
    max_c = max(cnt.values())
    tied = [l for l, c in cnt.items() if c == max_c]
    sel = sorted(tied, key=lambda l: (-means[l], l))[0]
    return {
        "selected_layer": int(sel),
        "top1_votes": int(cnt[sel]),
        "picks": [int(x) for x in picks],
        "mean_score": float(means[sel]),
    }


def build_control_arrays(npz: Any, prefix: str) -> dict[str, np.ndarray]:
    """Construct raw (20, L, 2) [T, B] arrays for all AlphaEdit & ROME static controls."""
    unit_ts = npz[f"{prefix}__unit_key_ts"]  # (20, L, 2)
    c0_ae = npz[f"{prefix}__alphaedit__c0"]  # (20, L)
    c0_r = npz[f"{prefix}__rome__c0"]
    ae_own = npz[f"{prefix}__alphaedit__own"]
    ae_key = npz[f"{prefix}__alphaedit__plain_key_unit"]
    r_key = npz[f"{prefix}__rome__plain_key_unit"]
    ae_rs = npz[f"{prefix}__alphaedit__swapped_unit"]
    r_own = npz[f"{prefix}__rome__own"]
    r_rs = npz[f"{prefix}__rome__swapped_unit"]

    # Mean-scale: bank-level mean of valid positive c0_ae per layer applied to unit_ts
    c0_pos = np.where(np.isfinite(c0_ae) & (c0_ae > 0.0), c0_ae, np.nan)
    with np.errstate(all="ignore"):
        layer_mean_c0 = np.nanmean(c0_pos, axis=0)  # (L,)
    mean_scale_ts = np.full_like(unit_ts, np.nan)
    for l in range(unit_ts.shape[1]):
        if np.isfinite(layer_mean_c0[l]) and layer_mean_c0[l] > 0.0:
            mean_scale_ts[:, l, :] = unit_ts[:, l, :] * layer_mean_c0[l]

    # Bare-T: replace 2-prefix Transfer with bare-prompt c0_ae, keeping exact Spillover B_own
    bare_t_ts = ae_own.copy()
    bare_t_ts[:, :, 0] = np.where(np.isfinite(c0_ae), c0_ae, np.nan)

    return {
        "ae_full": ae_own,
        "ae_key_ae": ae_key,
        "ae_key_rome": r_key,
        "ae_rescaled_swap": ae_rs,
        "ae_mean_scale": mean_scale_ts,
        "ae_bare_t": bare_t_ts,
        "ae_c0": c0_ae,
        "r_full": r_own,
        "r_key_rome": r_key,
        "r_rescaled_swap": r_rs,
    }


def paired_boot(diff: np.ndarray, seed: int = 202748, draws: int = 10000) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    obs = float(diff.mean())
    idx = rng.integers(0, n, size=(draws, n))
    boot = diff[idx].mean(axis=1)
    signs = rng.choice((-1.0, 1.0), size=(draws, n))
    perm = (signs * diff[None, :]).mean(axis=1)
    p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-15) + 1) / (draws + 1))
    return {
        "mean": obs,
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "p_two_sided": p,
        "n": int(n),
    }


def load_all_endpoints() -> dict[tuple[str, str, str, str, int], dict[str, Any]]:
    cache = load_p46_cache()
    if MISSING_DIR.exists():
        for p in sorted(MISSING_DIR.glob("*.jsonl")):
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                cache[(r["dataset"], r["model"], r["editor"], str(r["case_id"]), int(r["layer"]))] = r
    return cache


def analyze_exp1(emp_vals: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    npzs = {m: np.load(OUT_DIR / f"exp1_raw_{m}.npz") for m in MODELS}
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}

    # Compute picks for all (dataset, model, bank, cand_set, control)
    ae_ctrls = ("ae_full", "ae_key_ae", "ae_key_rome", "ae_mean_scale", "ae_bare_t", "ae_bare_only")
    r_ctrls = ("r_full", "r_key_rome", "r_rescaled_swap")

    picks_all: dict[str, Any] = {}
    for ds in DATASETS:
        picks_all[ds] = {}
        for m in MODELS:
            picks_all[ds][m] = {}
            depth = depths[m]
            for bid in ("bank_00_orig",) + BANK_IDS:
                ctrls = build_control_arrays(npzs[m], f"{ds}__{bid}")
                picks_all[ds][m][bid] = {}
                for cname in CAND_SETS:
                    ml = cand_mask(depth, cname)
                    # Common valid mask across the 3 core AE controls (ae_full, ae_key_ae, ae_key_rome)
                    m_full = np.isfinite(ctrls["ae_full"]).all(axis=2) & ml[None, :]
                    m_ka = np.isfinite(ctrls["ae_key_ae"]).all(axis=2) & ml[None, :]
                    m_kr = np.isfinite(ctrls["ae_key_rome"]).all(axis=2) & ml[None, :]
                    m_c3 = m_full & m_ka & m_kr

                    rec = {
                        "common3_identical": bool(np.array_equal(m_full, m_ka) and np.array_equal(m_full, m_kr)),
                    }
                    for c in ("ae_full", "ae_key_ae", "ae_key_rome", "ae_mean_scale", "ae_bare_t"):
                        arr = ctrls[c]
                        if c in ("ae_full", "ae_key_ae", "ae_key_rome"):
                            arr_c = arr.copy()
                            arr_c[~m_c3] = np.nan
                            rec[c] = static_pick_from_ts(arr_c, ml)
                        else:
                            rec[c] = static_pick_from_ts(arr, ml)
                    rec["ae_bare_only"] = static_pick_max_scalar(ctrls["ae_c0"], ml)
                    for c in r_ctrls:
                        rec[c] = static_pick_from_ts(ctrls[c], ml)
                    picks_all[ds][m][bid][cname] = rec

    # --- 1A: 100-request CounterFact Scan Evaluation (100% complete on disk!) ---
    scan_out: dict[str, Any] = {}
    for bank_group, bids in (("main", ("bank_00_orig",)), ("ten_sets", BANK_IDS)):
        scan_out[bank_group] = {}
        req_vecs_by_c: dict[str, dict[str, np.ndarray]] = {}
        for cname in CAND_SETS:
            per_ctrl_req: dict[str, np.ndarray] = {}
            per_model_summary: dict[str, Any] = {}
            for m in MODELS:
                h_mat = emp_vals[m]["alphaedit"][:, :, 4]  # (100, L)
                ml = cand_mask(depths[m], cname)
                per_model_summary[m] = {"fixed_H": float(h_mat[:, 6].mean()), "uniform_H": float(h_mat[:, ml].mean())}
                for c in ae_ctrls:
                    layers = [picks_all["cf_confirm"][m][bid][cname][c]["selected_layer"] for bid in bids]
                    hs = np.mean([h_mat[:, l] for l in layers], axis=0)  # (100,)
                    per_model_summary[m][c] = {"mean_H": float(hs.mean()), "layers": layers}
                    per_ctrl_req[c] = per_ctrl_req.get(c, np.zeros(100)) + hs / len(MODELS)
            # Fixed & Exact uniform
            fixed_vec = np.mean([emp_vals[m]["alphaedit"][:, 6, 4] for m in MODELS], axis=0)
            unif_vec = np.mean([emp_vals[m]["alphaedit"][:, cand_mask(depths[m], cname), 4].mean(axis=1) for m in MODELS], axis=0)
            req_vecs_by_c[cname] = per_ctrl_req
            scan_out[bank_group][cname] = {
                "macro_means": {
                    **{c: float(per_ctrl_req[c].mean()) for c in ae_ctrls},
                    "fixed": float(fixed_vec.mean()),
                    "exact_uniform": float(unif_vec.mean()),
                },
                "contrasts": {
                    "delta_scale": paired_boot(per_ctrl_req["ae_key_ae"] - per_ctrl_req["ae_key_rome"]),
                    "delta_dir": paired_boot(per_ctrl_req["ae_full"] - per_ctrl_req["ae_key_ae"]),
                    "full_minus_bare_t": paired_boot(per_ctrl_req["ae_full"] - per_ctrl_req["ae_bare_t"]),
                    "full_minus_mean_scale": paired_boot(per_ctrl_req["ae_full"] - per_ctrl_req["ae_mean_scale"]),
                    "full_minus_bare_only": paired_boot(per_ctrl_req["ae_full"] - per_ctrl_req["ae_bare_only"]),
                },
                "per_model": per_model_summary,
            }
        # Paired reduction C0 -> C1 and C0 -> C2
        d0 = req_vecs_by_c["C0_full"]["ae_key_ae"] - req_vecs_by_c["C0_full"]["ae_key_rome"]
        d1 = req_vecs_by_c["C1_L4plus"]["ae_key_ae"] - req_vecs_by_c["C1_L4plus"]["ae_key_rome"]
        d2 = req_vecs_by_c["C2_L4_Lminus2"]["ae_key_ae"] - req_vecs_by_c["C2_L4_Lminus2"]["ae_key_rome"]
        scan_out[bank_group]["scale_reduction_C0_minus_C1"] = paired_boot(d0 - d1)
        scan_out[bank_group]["scale_reduction_C0_minus_C2"] = paired_boot(d0 - d2)

    # --- 1B: Held-out CF-Conf & ZsRE-Conf Cache Check & Evaluation ---
    cache = load_all_endpoints()
    cids_by_dm = {
        (ds, m, ed): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
        for ds in DATASETS
        for m in MODELS
        for ed in EDITORS
    }
    missing_map: dict[tuple[str, str, str, int], set[str]] = {}
    for ds in DATASETS:
        for m in MODELS:
            for bid in ("bank_00_orig",) + BANK_IDS:
                for cname in CAND_SETS:
                    rec = picks_all[ds][m][bid][cname]
                    for c in ae_ctrls:
                        l = int(rec[c]["selected_layer"])
                        for cid in cids_by_dm[(ds, m, "alphaedit")]:
                            if (ds, m, "alphaedit", cid, l) not in cache:
                                missing_map.setdefault((ds, m, "alphaedit", l), set()).add(cid)
                    for c in r_ctrls:
                        l = int(rec[c]["selected_layer"])
                        for cid in cids_by_dm[(ds, m, "rome")]:
                            if (ds, m, "rome", cid, l) not in cache:
                                missing_map.setdefault((ds, m, "rome", l), set()).add(cid)

    if missing_map:
        tasks = [
            {
                "dataset": ds,
                "model": m,
                "editor": ed,
                "layer": int(l),
                "n_missing": len(mc),
                "case_ids": sorted(mc),
            }
            for (ds, m, ed, l), mc in sorted(missing_map.items())
        ]
        tot = sum(t["n_missing"] for t in tasks)
        save(OUT_DIR / "exp1_missing_plan.json", {"total_missing": tot, "tasks": tasks})
        print(f"\n[EXP1 MISSING HELD-OUT ENDPOINTS] total={tot} across {len(tasks)} (ds, model, ed, layer) tasks:")
        for t in tasks:
            print(f"  {t['dataset']:12s} | {t['model']:22s} | {t['editor']:9s} | L{t['layer']:2d} | missing={t['n_missing']}")
        return {"status": "missing_heldout", "scan_100": scan_out, "total_missing": tot, "missing_tasks": tasks}

    # Zero missing held-out endpoints -> full evaluation!
    heldout_out: dict[str, Any] = {}
    for ds in DATASETS:
        heldout_out[ds] = {}
        joint_cids = sorted(set.intersection(*(set(cids_by_dm[(ds, m, "alphaedit")]) for m in MODELS)))
        for bank_group, bids in (("main", ("bank_00_orig",)), ("ten_sets", BANK_IDS)):
            heldout_out[ds][bank_group] = {}
            joint_vecs_by_c: dict[str, dict[str, np.ndarray]] = {}
            for cname in CAND_SETS:
                per_model = {}
                macro_means = {c: 0.0 for c in ae_ctrls}
                macro_sub = {c: {k: 0.0 for k in ("eff", "gen", "loc", "kr")} for c in ae_ctrls}
                joint_vecs = {c: np.zeros(len(joint_cids)) for c in ae_ctrls}
                # Also store per-bank 3-model means for SD, range, W/T/L
                bank_macro_h = {c: np.zeros(len(bids)) for c in ae_ctrls}

                for m in MODELS:
                    cids = cids_by_dm[(ds, m, "alphaedit")]
                    pm = {}
                    for c in ae_ctrls:
                        layers = [picks_all[ds][m][bid][cname][c]["selected_layer"] for bid in bids]
                        per_b_h = []
                        per_b_sub = {k: [] for k in ("eff", "gen", "loc", "kr")}
                        req_h_all = np.zeros(len(cids))
                        req_h_j = np.zeros(len(joint_cids))
                        for bi, l in enumerate(layers):
                            h_b = np.array([float(cache[(ds, m, "alphaedit", cid, l)]["h_score"]) for cid in cids])
                            per_b_h.append(float(h_b.mean()))
                            bank_macro_h[c][bi] += float(h_b.mean()) / len(MODELS)
                            req_h_all += h_b / len(layers)
                            for k in ("eff", "gen", "loc", "kr"):
                                per_b_sub[k].append(float(np.mean([float(cache[(ds, m, "alphaedit", cid, l)][k]) for cid in cids])))
                            h_j = np.array([float(cache[(ds, m, "alphaedit", cid, l)]["h_score"]) for cid in joint_cids])
                            req_h_j += h_j / len(layers)
                        pm[c] = {
                            "mean_H": float(np.mean(per_b_h)),
                            "sd_H": float(np.std(per_b_h, ddof=1)) if len(per_b_h) > 1 else 0.0,
                            "min_H": float(np.min(per_b_h)),
                            "max_H": float(np.max(per_b_h)),
                            "layers": layers,
                            "layer_counts": dict(Counter(layers)),
                            "submetrics": {k: float(np.mean(v)) for k, v in per_b_sub.items()},
                        }
                        macro_means[c] += pm[c]["mean_H"] / len(MODELS)
                        for k in ("eff", "gen", "loc", "kr"):
                            macro_sub[c][k] += pm[c]["submetrics"][k] / len(MODELS)
                        joint_vecs[c] += req_h_j / len(MODELS)
                    # Per-model key same count & delta_scale
                    pm["same_key_count"] = sum(
                        pm["ae_key_ae"]["layers"][i] == pm["ae_key_rome"]["layers"][i] for i in range(len(bids))
                    )
                    per_model[m] = pm

                joint_vecs_by_c[cname] = joint_vecs
                d_scale_banks = bank_macro_h["ae_key_ae"] - bank_macro_h["ae_key_rome"]
                wtl_scale = [
                    int(np.sum(d_scale_banks > 1e-12)),
                    int(np.sum(np.abs(d_scale_banks) <= 1e-12)),
                    int(np.sum(d_scale_banks < -1e-12)),
                ]
                heldout_out[ds][bank_group][cname] = {
                    "macro_means": macro_means,
                    "macro_sd_across_sets": {c: float(np.std(bank_macro_h[c], ddof=1)) if len(bids) > 1 else 0.0 for c in ae_ctrls},
                    "macro_submetrics": macro_sub,
                    "same_key_total": sum(per_model[m]["same_key_count"] for m in MODELS),
                    "wtl_scale": wtl_scale,
                    "delta_scale_set_range": [float(np.min(d_scale_banks)), float(np.max(d_scale_banks))],
                    "contrasts_joint_req": {
                        "delta_scale": paired_boot(joint_vecs["ae_key_ae"] - joint_vecs["ae_key_rome"]),
                        "delta_dir": paired_boot(joint_vecs["ae_full"] - joint_vecs["ae_key_ae"]),
                        "full_minus_bare_t": paired_boot(joint_vecs["ae_full"] - joint_vecs["ae_bare_t"]),
                        "full_minus_mean_scale": paired_boot(joint_vecs["ae_full"] - joint_vecs["ae_mean_scale"]),
                        "full_minus_bare_only": paired_boot(joint_vecs["ae_full"] - joint_vecs["ae_bare_only"]),
                    },
                    "per_model": per_model,
                }
            # Paired reduction C0 -> C1 and C0 -> C2
            d0 = joint_vecs_by_c["C0_full"]["ae_key_ae"] - joint_vecs_by_c["C0_full"]["ae_key_rome"]
            d1 = joint_vecs_by_c["C1_L4plus"]["ae_key_ae"] - joint_vecs_by_c["C1_L4plus"]["ae_key_rome"]
            d2 = joint_vecs_by_c["C2_L4_Lminus2"]["ae_key_ae"] - joint_vecs_by_c["C2_L4_Lminus2"]["ae_key_rome"]
            heldout_out[ds][bank_group]["scale_reduction_C0_minus_C1"] = paired_boot(d0 - d1)
            heldout_out[ds][bank_group]["scale_reduction_C0_minus_C2"] = paired_boot(d0 - d2)

    return {"status": "complete", "scan_100": scan_out, "heldout": heldout_out}


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3:
        return float("nan")
    xg, yg = x[good], y[good]
    if np.all(xg == xg[0]) or np.all(yg == yg[0]):
        return float("nan")
    r = float(spearmanr(xg, yg).statistic)
    return r if math.isfinite(r) else float("nan")


def _vec_row_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast vectorized per-row Spearman correlation for (N, L) finite arrays using average ranks."""
    from scipy.stats import rankdata

    n, l = x.shape
    rx = np.apply_along_axis(rankdata, 1, x)
    ry = np.apply_along_axis(rankdata, 1, y)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    denom = np.sqrt((rx * rx).sum(axis=1) * (ry * ry).sum(axis=1))
    out = np.full(n, np.nan, dtype=np.float64)
    ok = denom > 1e-12
    out[ok] = (rx[ok] * ry[ok]).sum(axis=1) / denom[ok]
    return out


def _fast_agg_spearman_batch(x_sub: np.ndarray, y_sub: np.ndarray, boot_idx: np.ndarray) -> np.ndarray:
    """Vectorized layer-aggregated Spearman across all bootstrap draws (B, N)."""
    from scipy.stats import rankdata

    n_boot = boot_idx.shape[0]
    out = np.empty(n_boot, dtype=np.float64)
    # Process in chunks of 1000 draws to keep memory tiny
    for s in range(0, n_boot, 1000):
        e = min(s + 1000, n_boot)
        idx = boot_idx[s:e]  # (C, N)
        xm = np.nanmean(x_sub[idx], axis=1)  # (C, L)
        ym = np.nanmean(y_sub[idx], axis=1)
        out[s:e] = _vec_row_spearman(xm, ym)
    return out


def _fast_res_spearman_batch(x_sub: np.ndarray, y_sub: np.ndarray, boot_idx: np.ndarray) -> np.ndarray:
    """Vectorized within-request residual Spearman across bootstrap draws (B, N)."""
    from scipy.stats import rankdata

    n_boot, n_req = boot_idx.shape
    l = x_sub.shape[1]
    out = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = boot_idx[b]
        xb = x_sub[idx]
        yb = y_sub[idx]
        xrb = xb - np.nanmean(xb, axis=0, keepdims=True)
        yrb = yb - np.nanmean(yb, axis=0, keepdims=True)
        # Fast rankdata over axis=1 (scipy>=1.10 supports axis=1 natively!)
        rx = rankdata(xrb, axis=1)
        ry = rankdata(yrb, axis=1)
        rx -= rx.mean(axis=1, keepdims=True)
        ry -= ry.mean(axis=1, keepdims=True)
        denom = np.sqrt((rx * rx).sum(axis=1) * (ry * ry).sum(axis=1))
        ok = denom > 1e-12
        out[b] = float(np.mean((rx[ok] * ry[ok]).sum(axis=1) / denom[ok])) if ok.any() else float("nan")
    return out


def analyze_exp2(emp_vals: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Layer-by-layer behavioral validation on the 19,600-edit empirical scan."""
    npzs = {m: np.load(OUT_DIR / f"exp2_emp100_signals_{m}.npz") for m in MODELS}
    # Metric indices in emp_vals: 0=eff, 1=gen, 2=loc, 3=kr, 4=h_score
    pairs = (
        ("T_vs_Gen", "T", 1, +1.0),
        ("negB_vs_Loc", "B", 2, -1.0),
        ("S_vs_H", "S", 4, +1.0),
    )

    out: dict[str, Any] = {}
    rng = np.random.default_rng(202749)
    n_req = 100
    n_boot = 10000
    boot_idx = rng.integers(0, n_req, size=(n_boot, n_req))

    for cname in CAND_SETS:
        out[cname] = {"pairs": {}, "per_cell": {}, "topk_H": {}}
        for pname, sig_key, met_idx, sign in pairs:
            cell_res = {}
            macro_agg_draws = np.zeros(n_boot)
            macro_req_draws = np.zeros(n_boot)
            macro_res_draws = np.zeros(2000)
            macro_agg_obs = []
            macro_req_obs = []
            macro_res_obs = []

            for m in MODELS:
                depth = emp_vals[m]["rome"].shape[1]
                ml = cand_mask(depth, cname)
                for ed in EDITORS:
                    if sig_key == "S":
                        t_raw = npzs[m][f"{ed}__T"].copy()
                        b_raw = npzs[m][f"{ed}__B"].copy()
                        t_raw[:, ~ml] = np.nan
                        b_raw[:, ~ml] = np.nan
                        x = np.full_like(t_raw, np.nan)
                        for i in range(n_req):
                            x[i] = rank_norm(t_raw[i]) + rank_norm(-b_raw[i])
                    else:
                        x = sign * npzs[m][f"{ed}__{sig_key}"].copy()
                        x[:, ~ml] = np.nan
                    y = emp_vals[m][ed][:, :, met_idx].copy()
                    y[:, ~ml] = np.nan

                    x_sub = x[:, ml]
                    y_sub = y[:, ml]

                    x_lmean = np.nanmean(x_sub, axis=0)
                    y_lmean = np.nanmean(y_sub, axis=0)
                    agg_obs = _safe_spearman(x_lmean, y_lmean)

                    req_rhos = np.array([_safe_spearman(x_sub[i], y_sub[i]) for i in range(n_req)])
                    valid_req = np.isfinite(req_rhos)
                    req_obs = float(np.mean(req_rhos[valid_req])) if valid_req.any() else float("nan")
                    req_pos_frac = float(np.mean(req_rhos[valid_req] > 0)) if valid_req.any() else float("nan")

                    xr = x_sub - x_lmean[None, :]
                    yr = y_sub - y_lmean[None, :]
                    res_rhos = np.array([_safe_spearman(xr[i], yr[i]) for i in range(n_req)])
                    valid_res = np.isfinite(res_rhos)
                    res_obs = float(np.mean(res_rhos[valid_res])) if valid_res.any() else float("nan")
                    res_pos_frac = float(np.mean(res_rhos[valid_res] > 0)) if valid_res.any() else float("nan")

                    x_dd = xr - np.nanmean(xr, axis=1, keepdims=True)
                    y_dd = yr - np.nanmean(yr, axis=1, keepdims=True)
                    pooled_dd = _safe_spearman(x_dd.ravel(), y_dd.ravel())

                    agg_b = _fast_agg_spearman_batch(x_sub, y_sub, boot_idx)
                    req_b = np.nanmean(req_rhos[boot_idx], axis=1)
                    res_b = _fast_res_spearman_batch(x_sub, y_sub, boot_idx[:2000])

                    key = f"{m}/{ed}"
                    cell_res[key] = {
                        "agg_rho": agg_obs,
                        "agg_ci95": [float(np.nanpercentile(agg_b, 2.5)), float(np.nanpercentile(agg_b, 97.5))],
                        "req_rho": req_obs,
                        "req_ci95": [float(np.nanpercentile(req_b, 2.5)), float(np.nanpercentile(req_b, 97.5))],
                        "req_n_valid": int(valid_req.sum()),
                        "req_pos_frac": req_pos_frac,
                        "res_rho": res_obs,
                        "res_ci95": [float(np.nanpercentile(res_b, 2.5)), float(np.nanpercentile(res_b, 97.5))],
                        "res_n_valid": int(valid_res.sum()),
                        "res_pos_frac": res_pos_frac,
                        "pooled_double_demeaned_rho": pooled_dd,
                    }
                    macro_agg_obs.append(agg_obs)
                    macro_req_obs.append(req_obs)
                    macro_res_obs.append(res_obs)
                    macro_agg_draws += agg_b / 6.0
                    macro_req_draws += req_b / 6.0
                    macro_res_draws += res_b / 6.0

            # Editor sub-means (ROME vs AE)
            r_keys = [f"{m}/rome" for m in MODELS]
            ae_keys = [f"{m}/alphaedit" for m in MODELS]
            out[cname]["pairs"][pname] = {
                "macro_6": {
                    "agg_rho": float(np.mean(macro_agg_obs)),
                    "agg_ci95": [float(np.nanpercentile(macro_agg_draws, 2.5)), float(np.nanpercentile(macro_agg_draws, 97.5))],
                    "req_rho": float(np.mean(macro_req_obs)),
                    "req_ci95": [float(np.nanpercentile(macro_req_draws, 2.5)), float(np.nanpercentile(macro_req_draws, 97.5))],
                    "res_rho": float(np.mean(macro_res_obs)),
                    "res_ci95": [float(np.nanpercentile(macro_res_draws, 2.5)), float(np.nanpercentile(macro_res_draws, 97.5))],
                },
                "rome_mean": {
                    "agg_rho": float(np.mean([cell_res[k]["agg_rho"] for k in r_keys])),
                    "req_rho": float(np.mean([cell_res[k]["req_rho"] for k in r_keys])),
                    "res_rho": float(np.mean([cell_res[k]["res_rho"] for k in r_keys])),
                },
                "alphaedit_mean": {
                    "agg_rho": float(np.mean([cell_res[k]["agg_rho"] for k in ae_keys])),
                    "req_rho": float(np.mean([cell_res[k]["req_rho"] for k in ae_keys])),
                    "res_rho": float(np.mean([cell_res[k]["res_rho"] for k in ae_keys])),
                },
                "cells": cell_res,
            }

        # Top-1 / Top-3 hit rates and H vs Uniform & Oracles
        topk = {}
        for m in MODELS:
            depth = emp_vals[m]["rome"].shape[1]
            ml = cand_mask(depth, cname)
            for ed in EDITORS:
                t_raw = npzs[m][f"{ed}__T"].copy()
                b_raw = npzs[m][f"{ed}__B"].copy()
                t_raw[:, ~ml] = np.nan
                b_raw[:, ~ml] = np.nan
                h_mat = emp_vals[m][ed][:, :, 4]
                top1_h, top3_h = [], []
                for i in range(n_req):
                    s = rank_norm(t_raw[i]) + rank_norm(-b_raw[i])
                    good = np.where(np.isfinite(s))[0]
                    order = sorted(good, key=lambda l: (-s[l], l))
                    top1_h.append(float(h_mat[i, order[0]]))
                    top3_h.append(float(np.mean([h_mat[i, l] for l in order[:3]])))
                topk[f"{m}/{ed}"] = {
                    "top1_H": float(np.mean(top1_h)),
                    "top3_mean_H": float(np.mean(top3_h)),
                    "uniform_H": float(h_mat[:, ml].mean()),
                    "static_oracle_H": float(h_mat[:, ml].mean(axis=0).max()),
                    "dynamic_oracle_H": float(h_mat[:, ml].max(axis=1).mean()),
                }
        out[cname]["topk_H"] = {
            "macro_6": {k: float(np.mean([v[k] for v in topk.values()])) for k in ("top1_H", "top3_mean_H", "uniform_H", "static_oracle_H", "dynamic_oracle_H")},
            "cells": topk,
        }

    return out


def main() -> None:
    panel = read_json(EMP100_MANIFEST)
    emp_vals = {}
    for m in MODELS:
        vals, _, _, _, _ = emp100.read_subset_panel(panel, m, "combined_100")
        emp_vals[m] = vals

    exp1 = analyze_exp1(emp_vals)
    exp2 = analyze_exp2(emp_vals)
    save(OUT_DIR / "phase48_round2_summary.json", {"exp1": exp1, "exp2": exp2})

    print("\n================ EXP 1A: 100-REQ CF SCAN (AlphaEdit) ================")
    for grp in ("main", "ten_sets"):
        print(f"--- Bank Group: {grp} ---")
        for cname in CAND_SETS:
            mm = exp1["scan_100"][grp][cname]["macro_means"]
            ds = exp1["scan_100"][grp][cname]["contrasts"]["delta_scale"]
            dd = exp1["scan_100"][grp][cname]["contrasts"]["delta_dir"]
            print(
                f"  {cname:14s}: Full={mm['ae_full']:.4f} KeyAE={mm['ae_key_ae']:.4f} KeyR={mm['ae_key_rome']:.4f} "
                f"MeanSc={mm['ae_mean_scale']:.4f} BareT={mm['ae_bare_t']:.4f} BareOnly={mm['ae_bare_only']:.4f} "
                f"Fixed={mm['fixed']:.4f} Unif={mm['exact_uniform']:.4f} | "
                f"dScale={ds['mean']:+.4f} [{ds['ci95'][0]:+.4f},{ds['ci95'][1]:+.4f}] dDir={dd['mean']:+.4f}"
            )
        red = exp1["scan_100"][grp]["scale_reduction_C0_minus_C1"]
        print(f"  Scale reduction C0-C1: {red['mean']:+.4f} [{red['ci95'][0]:+.4f},{red['ci95'][1]:+.4f}] p={red['p_two_sided']:.4f}")

    if exp1["status"] == "complete":
        print("\n================ EXP 1B: HELD-OUT CF-CONF & ZSRE-CONF (AlphaEdit) ================")
        for ds in DATASETS:
            for grp in ("main", "ten_sets"):
                print(f"--- {ds} / {grp} ---")
                for cname in CAND_SETS:
                    d = exp1["heldout"][ds][grp][cname]
                    mm = d["macro_means"]
                    sc = d["contrasts_joint_req"]["delta_scale"]
                    dd = d["contrasts_joint_req"]["delta_dir"]
                    print(
                        f"  {cname:14s}: Full={mm['ae_full']:.4f} KeyAE={mm['ae_key_ae']:.4f} KeyR={mm['ae_key_rome']:.4f} "
                        f"MeanSc={mm['ae_mean_scale']:.4f} BareT={mm['ae_bare_t']:.4f} BareOnly={mm['ae_bare_only']:.4f} | "
                        f"W/T/L={d['wtl_scale']} dScale={sc['mean']:+.4f} [{sc['ci95'][0]:+.4f},{sc['ci95'][1]:+.4f}] p={sc['p_two_sided']:.4f} dDir={dd['mean']:+.4f}"
                    )
                red = exp1["heldout"][ds][grp]["scale_reduction_C0_minus_C1"]
                print(f"  Scale reduction C0-C1: {red['mean']:+.4f} [{red['ci95'][0]:+.4f},{red['ci95'][1]:+.4f}] p={red['p_two_sided']:.4f}")

    print("\n================ EXP 2: 19,600-EDIT LAYER VALIDATION ================")
    for cname in CAND_SETS:
        print(f"--- {cname} ---")
        for pname in ("T_vs_Gen", "negB_vs_Loc", "S_vs_H"):
            p = exp2[cname]["pairs"][pname]
            m6 = p["macro_6"]
            rm = p["rome_mean"]
            am = p["alphaedit_mean"]
            print(
                f"  {pname:12s} | Agg={m6['agg_rho']:+.3f} [{m6['agg_ci95'][0]:+.3f},{m6['agg_ci95'][1]:+.3f}] (R={rm['agg_rho']:+.3f}, AE={am['agg_rho']:+.3f}) | "
                f"Req={m6['req_rho']:+.3f} [{m6['req_ci95'][0]:+.3f},{m6['req_ci95'][1]:+.3f}] | "
                f"Res={m6['res_rho']:+.3f} [{m6['res_ci95'][0]:+.3f},{m6['res_ci95'][1]:+.3f}]"
            )
        tk = exp2[cname]["topk_H"]["macro_6"]
        print(
            f"  TopK H: Top1={tk['top1_H']:.4f}, Top3={tk['top3_mean_H']:.4f}, Unif={tk['uniform_H']:.4f}, "
            f"StatOr={tk['static_oracle_H']:.4f}, DynOr={tk['dynamic_oracle_H']:.4f}"
        )


if __name__ == "__main__":
    main()
