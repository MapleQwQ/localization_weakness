"""Phase 48 Round 6 Formal Reproducible CPU Analyses (ZERO GPU for Exp R6-1 & R6-2a;
integrates 10-set Static-CT & Shared-Layer GPU endpoints once cached):

  1. Exp R6-1 — Six-Objective Metric Sensitivity (H, AM4, NZ, Gen, Loc, H3):
     - R6-1A: Finding 2 frequency-preserving shuffle (18 panels, 10,000 shared-request
              bootstraps) + exact within-relation matching CIs (plus Table 5 Original vs L4+ CIs).
     - R6-1B: Finding 3 objective-specific LORO re-selection (2,000 stratified-by-relation
              draws, seed=202706) on C0_full and C1_L4plus + 10-relation per-relation H losses.
     - R6-1C: Held-out CF-Conf & ZsRE-Conf under all 6 objectives (main: 10,000 request boot;
              10 sets: 10,000 two-way cross-resampling) + CF-Conf shared-nonzero conditional H.

  2. Exp R6-2a — Unified 9-Cell Scale Ablation (ZERO GPU, ZERO missing endpoints):
     - Fixed 5-way common valid mask across Unit, Key-R, Key-AE, MeanSc, Full on C0/C1/C2
       across Scan-100 (10 CF sets), CF-Conf (10 sets), ZsRE-Conf (10 sets).
     - Reports all 5 means + 5 paired two-way CIs + paired C0->C1 and C0->C2 scale-drop CIs.

  3. Exp R6-2b — Ten-Set Static Comparison (Fixed, Static-CT, OpRank-Spec, OpRank-ShAE, OpRank-ShR):
     - Exports exp_r6_shared_missing_plan.json (for ShAE/ShR missing endpoints) and, once
       exp_r6_static_ct_10sets_{m}.json exist, exports exp_r6_ct_missing_plan.json if needed,
       or evaluates all 5 ten-set static policies with exact two-way CIs & W/T/L.

  4. Appendix Audits (Tables 5, 7, 11, 16):
     - Table 5: Split Global CI & Within-Relation CI (Original & L4+).
     - Table 7: Unified 10,000-draw bootstrap stream + non-constant request subset Residual S<->H.
     - Table 11: Exact 6-pair held-out Static-CT & ROS cells.
     - Table 16: Unified Full - Simplified sign (both request-only & two-way CIs) + LOMO missing breakdown.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr

from ..assets import ROOT, read_json
from ..phase4_utils import save
from ..phase21_oprank.oprank_frozen import rank_norm
from ..phase28_fixed.common import EDITORS
from ..phase36_deepseek_paper import analyze_evaluation as p36_ae
from ..phase37_empirical_expansion import analyze_emp100 as emp100
from ..phase37_empirical_expansion import config as c37
from ..phase46_experiments.analyze_exp_b_alphaedit_scale import BANK_IDS, DATASETS, MODELS
from . import analyze_phase48_round2 as r2
from . import run_round3_analyses as r3
from . import run_round4_analyses as r4
from . import run_round5_analyses as r5

OUT_DIR = ROOT / "results/phase48_experiments"
OBJECTIVES = ("H", "AM4", "NZ", "Gen", "Loc", "H3")


def eval_obj_arr(arr5: np.ndarray, obj: str) -> np.ndarray:
    """Compute objective array from (..., 5) array of [eff, gen, loc, kr, h]."""
    eff, gen, loc, kr, h = arr5[..., 0], arr5[..., 1], arr5[..., 2], arr5[..., 3], arr5[..., 4]
    if obj == "H":
        return h.astype(np.float64)
    if obj == "AM4":
        return 0.25 * (eff + gen + loc + kr)
    if obj == "NZ":
        return (h > 0.0).astype(np.float64)
    if obj == "Gen":
        return gen.astype(np.float64)
    if obj == "Loc":
        return loc.astype(np.float64)
    if obj == "H3":
        ok = (eff > 0.0) & (gen > 0.0) & (kr > 0.0)
        out = np.zeros_like(h, dtype=np.float64)
        out[ok] = 3.0 / (1.0 / eff[ok] + 1.0 / gen[ok] + 1.0 / kr[ok])
        return out
    raise ValueError(obj)


def eval_obj_rec(rec: dict[str, Any], obj: str) -> float:
    eff = float(rec["eff"])
    gen = float(rec["gen"])
    loc = float(rec["loc"])
    kr = float(rec["kr"])
    h = float(rec["h_score"])
    if obj == "H":
        return h
    if obj == "AM4":
        return 0.25 * (eff + gen + loc + kr)
    if obj == "NZ":
        return 1.0 if h > 0.0 else 0.0
    if obj == "Gen":
        return gen
    if obj == "Loc":
        return loc
    if obj == "H3":
        if eff > 0.0 and gen > 0.0 and kr > 0.0:
            return 3.0 / (1.0 / eff + 1.0 / gen + 1.0 / kr)
        return 0.0
    raise ValueError(obj)


def _pooled_within_rel_boot(
    specs: list[tuple[np.ndarray, np.ndarray]],
    rel: np.ndarray,
    draws: int = 10000,
    seed: int = 202752,
) -> dict[str, Any]:
    """Shared-request bootstrap for pooled global & within-relation matching."""
    n_req = len(rel)
    unique_rels = sorted(np.unique(rel).tolist())
    rel_idx = [np.flatnonzero(rel == g) for g in unique_rels]
    rng = np.random.default_rng(seed)

    # Exact observed values
    glob_vals, wr_vals = [], []
    for h_mat, picks in specs:
        g_m, _, wr_m = r4._within_rel_matching(h_mat, picks, rel)
        glob_vals.append(g_m)
        wr_vals.append(wr_m)
    obs_glob = float(np.mean(glob_vals))
    obs_wr = float(np.mean(wr_vals))

    # Pre-build per-panel observed vector & relation-shuffled matrices
    obs_vecs = np.array([h[np.arange(n_req), p] for h, p in specs])  # (P, N)
    # Stratified-by-relation bootstrap preserves each relation's sample size cleanly
    # while also providing global-request bootstrap for global matching (via emp100)
    wr_draws = np.zeros(draws, dtype=np.float64)
    for b in range(draws):
        idx_all = np.empty(n_req, dtype=int)
        pos = 0
        rel_slices = []
        for r_i in rel_idx:
            k = len(r_i)
            chosen = rng.choice(r_i, size=k, replace=True)
            idx_all[pos : pos + k] = chosen
            rel_slices.append((pos, pos + k, chosen))
            pos += k
        acc = 0.0
        for pi, (h_mat, picks) in enumerate(specs):
            obs_b = float(obs_vecs[pi, idx_all].mean())
            wr_shuf = 0.0
            for _, _, ch in rel_slices:
                wr_shuf += (len(ch) / n_req) * float(h_mat[np.ix_(ch, picks[ch])].mean())
            acc += obs_b - wr_shuf
        wr_draws[b] = acc / len(specs)

    return {
        "global_matching": obs_glob,
        "within_rel_matching": obs_wr,
        "within_rel_ci95": [float(np.percentile(wr_draws, 2.5)), float(np.percentile(wr_draws, 97.5))],
    }


def compute_r6_1a_f2_six_objectives(panel: dict, emp_vals: dict) -> dict[str, Any]:
    """Exp R6-1A: Finding 2 frequency-preserving shuffle across all 6 objectives + Table 5 L4+ CIs."""
    raw_scores, orig_picks = r4._load_all_900_locator_scores(panel)
    rel = np.array([r["metadata"]["relation_id"] for r in panel["combined_100"]])
    methods = ("CT", "WilKE", "FiDAL-down@1")

    l4_picks: dict[str, dict[str, np.ndarray]] = {m: {} for m in MODELS}
    for m in MODELS:
        for meth in methods:
            sc = raw_scores[m][meth].copy()
            sc[:, :4] = np.nan
            l4_picks[m][meth] = np.array([int(np.nanargmax(sc[i])) for i in range(100)], dtype=int)

    out: dict[str, Any] = {"by_objective": {}, "table5_l4plus_H": {}}
    for obj in OBJECTIVES:
        obj_res: dict[str, Any] = {}
        for label, eds in (("overall", EDITORS), ("rome", ("rome",)), ("alphaedit", ("alphaedit",))):
            specs = [
                (eval_obj_arr(emp_vals[m][ed], obj), orig_picks[m][meth])
                for m in MODELS
                for ed in eds
                for meth in methods
            ]
            boot = emp100.pooled_bootstrap_decomposition(specs, draws=10000, seed=202752)
            # Only compute stratified within-rel boot for H (and overall on all objectives)
            wr = _pooled_within_rel_boot(specs, rel, draws=2000 if obj != "H" else 5000, seed=202752)
            obj_res[label] = {
                "random": float(boot["random"]),
                "observed": float(boot["observed"]),
                "shuffled": float(boot["permuted"]),
                "preference": float(boot["preference"]),
                "matching": float(boot["matching"]),
                "ci95_preference": [float(x) for x in boot["ci95"]["preference"]],
                "ci95_matching": [float(x) for x in boot["ci95"]["matching"]],
                "within_rel_matching": wr["within_rel_matching"],
                "within_rel_ci95": wr["within_rel_ci95"],
            }
        out["by_objective"][obj] = obj_res

    # Table 5 exact Original vs L4+ Global CI & Within-Relation CI for H
    for reg, pdict in (("original", orig_picks), ("L4plus", l4_picks)):
        reg_d = {}
        for label, eds in (("overall", EDITORS), ("rome", ("rome",)), ("alphaedit", ("alphaedit",))):
            specs = [(emp_vals[m][ed][:, :, 4], pdict[m][meth]) for m in MODELS for ed in eds for meth in methods]
            boot = emp100.pooled_bootstrap_decomposition(specs, draws=10000, seed=202752)
            wr = _pooled_within_rel_boot(specs, rel, draws=5000, seed=202752)
            reg_d[label] = {
                "matching": float(boot["matching"]),
                "global_ci95": [float(x) for x in boot["ci95"]["matching"]],
                "within_rel_matching": wr["within_rel_matching"],
                "within_rel_ci95": wr["within_rel_ci95"],
            }
        out["table5_l4plus_H"][reg] = reg_d
    return out


def _loro_obj_eval(
    mats: dict[str, dict[str, np.ndarray]],
    rel: np.ndarray,
    unique_rels: list[str],
    rel_masks: dict[str, np.ndarray],
    start_layer: int = 0,
    req_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Objective-specific LORO (request-equal train, relation-equal eval) on layers [start_layer..L-1]."""
    n_req = len(rel)
    w = np.ones(n_req, dtype=np.float64) if req_weights is None else req_weights
    per_model = {}
    per_rel_loss = {g: {"ae_loss": [], "rome_loss": []} for g in unique_rels}

    for m in MODELS:
        r_m = mats[m]["rome"]
        a_m = mats[m]["alphaedit"]
        r_own_f, r_cross_f, a_own_f, a_cross_f, j_r_f, j_a_f = [], [], [], [], [], []
        for g in unique_rels:
            held = rel_masks[g]
            train = ~held
            tw = w[train]
            tw_sum = float(tw.sum())
            r_tr = (tw[:, None] * r_m[train]).sum(axis=0) / tw_sum
            a_tr = (tw[:, None] * a_m[train]).sum(axis=0) / tw_sum
            lr = start_layer + int(np.argmax(r_tr[start_layer:]))
            la = start_layer + int(np.argmax(a_tr[start_layer:]))
            lj = start_layer + int(np.argmax(0.5 * (r_tr[start_layer:] + a_tr[start_layer:])))

            hw = w[held]
            hw_sum = float(hw.sum())
            ro = float((hw * r_m[held, lr]).sum() / hw_sum)
            rc = float((hw * r_m[held, la]).sum() / hw_sum)
            ao = float((hw * a_m[held, la]).sum() / hw_sum)
            ac = float((hw * a_m[held, lr]).sum() / hw_sum)
            jr = float((hw * r_m[held, lj]).sum() / hw_sum)
            ja = float((hw * a_m[held, lj]).sum() / hw_sum)

            r_own_f.append(ro)
            r_cross_f.append(rc)
            a_own_f.append(ao)
            a_cross_f.append(ac)
            j_r_f.append(jr)
            j_a_f.append(ja)
            per_rel_loss[g]["ae_loss"].append(ao - ac)
            per_rel_loss[g]["rome_loss"].append(ro - rc)

        ro_m, rc_m = float(np.mean(r_own_f)), float(np.mean(r_cross_f))
        ao_m, ac_m = float(np.mean(a_own_f)), float(np.mean(a_cross_f))
        jr_m, ja_m = float(np.mean(j_r_f)), float(np.mean(j_a_f))
        per_model[m] = {
            "rome_own": ro_m,
            "rome_cross": rc_m,
            "rome_loss": ro_m - rc_m,
            "ae_own": ao_m,
            "ae_cross": ac_m,
            "ae_loss": ao_m - ac_m,
            "asym": (ao_m - ac_m) - (ro_m - rc_m),
            "spec_both": 0.5 * (ro_m + ao_m),
            "joint_both": 0.5 * (jr_m + ja_m),
            "spec_minus_joint": 0.5 * (ro_m + ao_m) - 0.5 * (jr_m + ja_m),
        }

    keys = ("rome_own", "rome_cross", "rome_loss", "ae_own", "ae_cross", "ae_loss", "asym", "spec_both", "joint_both", "spec_minus_joint")
    macro = {k: float(np.mean([per_model[m][k] for m in MODELS])) for k in keys}
    per_rel_macro = {
        g: {
            "n_req": int(rel_masks[g].sum()),
            "ae_loss": float(np.mean(v["ae_loss"])),
            "rome_loss": float(np.mean(v["rome_loss"])),
        }
        for g, v in per_rel_loss.items()
    }
    return {"macro": macro, "per_model": per_model, "per_relation": per_rel_macro}


def compute_r6_1b_f3_six_objectives(panel: dict, emp_vals: dict) -> dict[str, Any]:
    """Exp R6-1B: Objective-specific LORO re-selection (2,000 draws, seed=202706) + per-relation H."""
    rows = panel["combined_100"]
    rel = np.array([r["metadata"]["relation_id"] for r in rows])
    unique_rels = sorted(np.unique(rel).tolist())
    rel_masks = {g: (rel == g) for g in unique_rels}
    rel_indices = {g: np.flatnonzero(rel == g) for g in unique_rels}
    n_req = len(rows)

    n_boot = 2000
    rng = np.random.default_rng(202706)
    boot_weights = np.zeros((n_boot, n_req), dtype=np.float64)
    for b in range(n_boot):
        for g in unique_rels:
            idxs = rel_indices[g]
            draw = rng.choice(idxs, size=len(idxs), replace=True)
            np.add.at(boot_weights[b], draw, 1.0)

    out: dict[str, Any] = {}
    for obj in OBJECTIVES:
        mats = {m: {ed: eval_obj_arr(emp_vals[m][ed], obj) for ed in EDITORS} for m in MODELS}
        out[obj] = {}
        for cname, start_l in (("C0_full", 0), ("C1_L4plus", 4)):
            obs = _loro_obj_eval(mats, rel, unique_rels, rel_masks, start_layer=start_l)
            stat_keys = ("ae_loss", "rome_loss", "asym", "spec_minus_joint")
            draws_d = {k: np.empty(n_boot, dtype=np.float64) for k in stat_keys}
            for b in range(n_boot):
                rb = _loro_obj_eval(mats, rel, unique_rels, rel_masks, start_layer=start_l, req_weights=boot_weights[b])
                for k in stat_keys:
                    draws_d[k][b] = rb["macro"][k]
            out[obj][cname] = {
                "macro": obs["macro"],
                "ci95": {k: [float(np.percentile(draws_d[k], 2.5)), float(np.percentile(draws_d[k], 97.5))] for k in stat_keys},
                "per_model": obs["per_model"],
                "per_relation": obs["per_relation"] if (obj == "H" and cname == "C0_full") else None,
            }
    return out


def _two_way_boot_6pair(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    mask: np.ndarray,
    seed: int = 202761,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Two-way (10 reference sets x request IDs) cross-resampling with equal pair weighting.
    a_mat, b_mat: shape (P, B, U); mask: shape (P, U).
    """
    n_p, n_b, n_u = a_mat.shape
    diff = a_mat - b_mat
    denom_obs = mask.sum(axis=1)
    mean_a = float(((a_mat.mean(axis=1) * mask).sum(axis=1) / denom_obs).mean())
    mean_b = float(((b_mat.mean(axis=1) * mask).sum(axis=1) / denom_obs).mean())
    obs = mean_a - mean_b
    bank_a = [float(((a_mat[:, bi, :] * mask).sum(axis=1) / denom_obs).mean()) for bi in range(n_b)]
    bank_d = [float(((diff[:, bi, :] * mask).sum(axis=1) / denom_obs).mean()) for bi in range(n_b)]
    wtl = [
        int(sum(x > 1e-12 for x in bank_d)),
        int(sum(abs(x) <= 1e-12 for x in bank_d)),
        int(sum(x < -1e-12 for x in bank_d)),
    ]

    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, n_b, size=(n_boot, n_b))
    b_w = np.zeros((n_boot, n_b), dtype=np.float64)
    np.add.at(b_w, (np.arange(n_boot)[:, None], b_idx), 1.0 / n_b)

    draws = np.empty(n_boot, dtype=np.float64)
    for st in range(0, n_boot, 500):
        en = min(st + 500, n_boot)
        r_idx = rng.integers(0, n_u, size=(en - st, n_u))
        r_w = np.zeros((en - st, n_u), dtype=np.float64)
        np.add.at(r_w, (np.arange(en - st)[:, None], r_idx), 1.0)
        den = r_w @ mask.T  # (C, P)
        num = np.einsum("cb,ci,pi,pbi->cp", b_w[st:en], r_w, mask, diff)
        draws[st:en] = (num / den).mean(axis=1)

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": obs,
        "two_way_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "a_bank_min_max": [float(min(bank_a)), float(max(bank_a))],
        "a_bank_sd": float(np.std(bank_a, ddof=1)) if n_b > 1 else 0.0,
        "diff_bank_min_max": [float(min(bank_d)), float(max(bank_d))],
        "wtl": wtl,
    }


def compute_r6_1c_heldout_six_objectives(
    cache: dict,
    choices: dict,
    npzs: dict,
    mb_ctrl: dict,
) -> dict[str, Any]:
    """Exp R6-1C: Held-out CF-Conf & ZsRE-Conf under all 6 objectives (main + 10 sets)
    plus CF-Conf shared-nonzero conditional H difference and Table 11 Static-CT & ROS cells.
    """
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}
    cids_by_dme = {
        (ds, m, ed): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
        for ds in DATASETS
        for m in MODELS
        for ed in EDITORS
    }
    static_ct_main = {m: read_json(OUT_DIR / f"exp_b2_static_ct_{m}.json")["datasets"] for m in MODELS}
    pairs = [(m, ed) for m in MODELS for ed in EDITORS]

    # Precompute exact layer picks for main & 10 sets
    main_layers = {}
    ten_layers = {}
    for ds in DATASETS:
        main_layers[ds] = {}
        ten_layers[ds] = {}
        for m, ed in pairs:
            ml = np.ones(depths[m], dtype=bool)
            main_layers[ds][(m, ed)] = {
                "Fixed": c37.FIXED_LAYERS[ed],
                "OpRank-Static": r2.static_pick_from_ts(npzs[m][f"{ds}__bank_00_orig__{ed}__own"], ml)["selected_layer"],
                "Static-CT": int(static_ct_main[m][ds]["selected_layer_vote"]),
            }
            ten_layers[ds][(m, ed)] = [
                r2.static_pick_from_ts(npzs[m][f"{ds}__{bid}__{ed}__own"], ml)["selected_layer"]
                for bid in BANK_IDS
            ]

    out: dict[str, Any] = {"datasets": {}, "cf_shared_nonzero": {}, "table11_extra_cells": {}}

    # Table 11 Static-CT & ROS exact per-pair cells (H)
    for ds in DATASETS:
        out["table11_extra_cells"][ds] = {"Static-CT": {}, "ROS": {}}
        for m, ed in pairs:
            cids = cids_by_dme[(ds, m, ed)]
            l_ct = main_layers[ds][(m, ed)]["Static-CT"]
            out["table11_extra_cells"][ds]["Static-CT"][f"{m}/{ed}"] = {
                "layer": l_ct,
                "H": float(np.mean([float(cache[(ds, m, ed, cid, l_ct)]["h_score"]) for cid in cids])),
            }
            ros_vals = [float(cache[(ds, m, ed, cid, int(choices[m][ds][ed][cid]["ROS"]))]["h_score"]) for cid in cids]
            out["table11_extra_cells"][ds]["ROS"][f"{m}/{ed}"] = {"H": float(np.mean(ros_vals))}
        for meth in ("Static-CT", "ROS"):
            out["table11_extra_cells"][ds][meth]["macro_6"] = float(
                np.mean([out["table11_extra_cells"][ds][meth][f"{m}/{ed}"]["H"] for m, ed in pairs])
            )

    # CF-Conf shared-nonzero conditional H difference (Fixed > 0 AND Static > 0)
    snz_fix_all, snz_stat_all = [], []
    snz_by_pair: dict[tuple[str, str], dict[str, float]] = {}
    snz_by_pair_f: dict[tuple[str, str], dict[str, float]] = {}
    for m, ed in pairs:
        cids = cids_by_dme[("cf_confirm", m, ed)]
        fl = main_layers["cf_confirm"][(m, ed)]["Fixed"]
        sl = main_layers["cf_confirm"][(m, ed)]["OpRank-Static"]
        snz_by_pair[(m, ed)] = {}
        snz_by_pair_f[(m, ed)] = {}
        for cid in cids:
            hf = float(cache[("cf_confirm", m, ed, cid, fl)]["h_score"])
            hs = float(cache[("cf_confirm", m, ed, cid, sl)]["h_score"])
            if hf > 0.0 and hs > 0.0:
                snz_fix_all.append(hf)
                snz_stat_all.append(hs)
                snz_by_pair[(m, ed)][cid] = hs
                snz_by_pair_f[(m, ed)][cid] = hf
    out["cf_shared_nonzero"] = {
        "n_shared_nonzero": len(snz_fix_all),
        "pooled_fixed": float(np.mean(snz_fix_all)),
        "pooled_static": float(np.mean(snz_stat_all)),
        "pooled_delta": float(np.mean(snz_stat_all) - np.mean(snz_fix_all)),
        "macro_6pair_boot": r4._req_paired_6pair_boot(snz_by_pair, snz_by_pair_f, seed=202710),
    }

    # Main & 10-set 6-objective evaluation
    for ds in DATASETS:
        all_cids = sorted(set().union(*(set(cids_by_dme[(ds, m, ed)]) for m, ed in pairs)))
        cid_to_i = {c: i for i, c in enumerate(all_cids)}
        n_u = len(all_cids)
        n_b = len(BANK_IDS)
        mask = np.zeros((6, n_u), dtype=np.float64)
        for pi, (m, ed) in enumerate(pairs):
            for cid in cids_by_dme[(ds, m, ed)]:
                mask[pi, cid_to_i[cid]] = 1.0

        ds_out: dict[str, Any] = {}
        for obj in OBJECTIVES:
            # Main set per-pair dicts
            main_pols = ("Random", "Fixed", "Static-CT", "OpRank-Static", "Dynamic", "ROS")
            req_main: dict[str, dict[tuple[str, str], dict[str, float]]] = {p: {} for p in main_pols}
            for m, ed in pairs:
                cids = cids_by_dme[(ds, m, ed)]
                for p in main_pols:
                    req_main[p][(m, ed)] = {}
                fl = main_layers[ds][(m, ed)]["Fixed"]
                sl = main_layers[ds][(m, ed)]["OpRank-Static"]
                ctl = main_layers[ds][(m, ed)]["Static-CT"]
                for cid in cids:
                    ch = choices[m][ds][ed][cid]
                    req_main["Random"][(m, ed)][cid] = eval_obj_rec(cache[(ds, m, ed, cid, int(ch["Random"]))], obj)
                    req_main["Fixed"][(m, ed)][cid] = eval_obj_rec(cache[(ds, m, ed, cid, fl)], obj)
                    req_main["Static-CT"][(m, ed)][cid] = eval_obj_rec(cache[(ds, m, ed, cid, ctl)], obj)
                    req_main["OpRank-Static"][(m, ed)][cid] = eval_obj_rec(cache[(ds, m, ed, cid, sl)], obj)
                    req_main["Dynamic"][(m, ed)][cid] = eval_obj_rec(cache[(ds, m, ed, cid, int(ch["OpRank"]))], obj)
                    req_main["ROS"][(m, ed)][cid] = eval_obj_rec(cache[(ds, m, ed, cid, int(ch["ROS"]))], obj)

            main_means = {
                p: float(np.mean([np.mean(list(req_main[p][pair].values())) for pair in pairs]))
                for p in main_pols
            }
            main_contrasts = {
                "S_minus_F": r4._req_paired_6pair_boot(req_main["OpRank-Static"], req_main["Fixed"], seed=202710),
                "S_minus_D": r4._req_paired_6pair_boot(req_main["OpRank-Static"], req_main["Dynamic"], seed=202710),
                "S_minus_Rand": r4._req_paired_6pair_boot(req_main["OpRank-Static"], req_main["Random"], seed=202710),
                "S_minus_StaticCT": r4._req_paired_6pair_boot(req_main["OpRank-Static"], req_main["Static-CT"], seed=202710),
            }

            # Ten sets (6, 10, U) arrays for two-way cross-resampling
            arr_s = np.zeros((6, n_b, n_u), dtype=np.float64)
            arr_d = np.zeros((6, n_b, n_u), dtype=np.float64)
            arr_f = np.zeros((6, n_b, n_u), dtype=np.float64)
            arr_r = np.zeros((6, n_b, n_u), dtype=np.float64)
            for pi, (m, ed) in enumerate(pairs):
                cids = cids_by_dme[(ds, m, ed)]
                fl = main_layers[ds][(m, ed)]["Fixed"]
                for cid in cids:
                    ci = cid_to_i[cid]
                    arr_f[pi, :, ci] = eval_obj_rec(cache[(ds, m, ed, cid, fl)], obj)
                    rl = int(choices[m][ds][ed][cid]["Random"])
                    arr_r[pi, :, ci] = eval_obj_rec(cache[(ds, m, ed, cid, rl)], obj)
                for bi, bid in enumerate(BANK_IDS):
                    sl_b = ten_layers[ds][(m, ed)][bi]
                    dyn_map = mb_ctrl[m]["datasets"][ds]["same_bank_alll"][ed][bid]
                    for cid in cids:
                        ci = cid_to_i[cid]
                        arr_s[pi, bi, ci] = eval_obj_rec(cache[(ds, m, ed, cid, sl_b)], obj)
                        arr_d[pi, bi, ci] = eval_obj_rec(cache[(ds, m, ed, cid, int(dyn_map[cid]))], obj)

            ten_contrasts = {
                "S_minus_F": _two_way_boot_6pair(arr_s, arr_f, mask, seed=202761),
                "S_minus_D": _two_way_boot_6pair(arr_s, arr_d, mask, seed=202761),
                "S_minus_Rand": _two_way_boot_6pair(arr_s, arr_r, mask, seed=202761),
                "D_minus_F": _two_way_boot_6pair(arr_d, arr_f, mask, seed=202761),
            }
            ds_out[obj] = {
                "main": {"means": main_means, "contrasts": main_contrasts},
                "ten_sets": {
                    "means": {
                        "Random": ten_contrasts["S_minus_Rand"]["mean_b"],
                        "Fixed": ten_contrasts["S_minus_F"]["mean_b"],
                        "OpRank-Static": ten_contrasts["S_minus_F"]["mean_a"],
                        "Dynamic": ten_contrasts["S_minus_D"]["mean_b"],
                    },
                    "contrasts": ten_contrasts,
                },
            }
        out["datasets"][ds] = ds_out
    return out


def compute_r6_2a_unified_9cell_scale(cache: dict, npzs: dict, emp_vals: dict) -> dict[str, Any]:
    """Exp R6-2a: Unified 9-cell Scale Ablation (5-way common valid mask across Unit, Key-R,
    Key-AE, MeanSc, Full on C0/C1/C2 across Scan-100 (10 sets), CF-Conf (10 sets), ZsRE-Conf (10 sets)).
    """
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}
    cids_by_dm = {
        (ds, m): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == "alphaedit"})
        for ds in DATASETS
        for m in MODELS
    }
    pols = ("Unit", "Key-R", "Key-AE", "MeanSc", "Full")
    contrasts_spec = (
        ("Key-AE_minus_Unit", "Key-AE", "Unit"),
        ("Key-AE_minus_Key-R", "Key-AE", "Key-R"),
        ("Full_minus_Key-AE", "Full", "Key-AE"),
        ("Key-AE_minus_MeanSc", "Key-AE", "MeanSc"),
        ("Full_minus_MeanSc", "Full", "MeanSc"),
    )

    # Precompute 5-way common-mask picks across all (ds, m, bid, cname)
    picks: dict[tuple[str, str, str, str], dict[str, int]] = {}
    mask_diffs = 0
    for ds in DATASETS:
        for m in MODELS:
            depth = depths[m]
            for bid in BANK_IDS:
                prefix = f"{ds}__{bid}"
                ctrls = r2.build_control_arrays(npzs[m], prefix)
                unit_ts = npzs[m][f"{prefix}__unit_key_ts"]
                raw_map = {
                    "Unit": unit_ts,
                    "Key-R": ctrls["ae_key_rome"],
                    "Key-AE": ctrls["ae_key_ae"],
                    "MeanSc": ctrls["ae_mean_scale"],
                    "Full": ctrls["ae_full"],
                }
                for cname in r2.CAND_SETS:
                    ml = r2.cand_mask(depth, cname)
                    masks = [np.isfinite(raw_map[p]).all(axis=2) & ml[None, :] for p in pols]
                    m_c5 = masks[0].copy()
                    for mk in masks[1:]:
                        m_c5 &= mk
                    if any(not np.array_equal(m_c5, mk) for mk in masks):
                        mask_diffs += 1
                    rec = {}
                    for p in pols:
                        arr = raw_map[p].copy()
                        arr[~m_c5] = np.nan
                        rec[p] = r2.static_pick_from_ts(arr, ml)["selected_layer"]
                    picks[(ds, m, bid, cname)] = rec

    out: dict[str, Any] = {"mask_diff_count": int(mask_diffs), "missing_count": 0, "splits": {}}
    n_b = len(BANK_IDS)

    # Split 1: Scan-100 (10 CF sets, n=100)
    scan_res: dict[str, Any] = {}
    scan_mats: dict[str, dict[str, np.ndarray]] = {}
    scan_mask = np.ones((3, 100), dtype=np.float64)
    for cname in r2.CAND_SETS:
        mats = {p: np.zeros((3, n_b, 100), dtype=np.float64) for p in pols}
        for mi, m in enumerate(MODELS):
            h_mat = emp_vals[m]["alphaedit"][:, :, 4]
            for bi, bid in enumerate(BANK_IDS):
                for p in pols:
                    lv = picks[("cf_confirm", m, bid, cname)][p]
                    mats[p][mi, bi, :] = h_mat[:, lv]
        scan_mats[cname] = mats
        scan_res[cname] = {
            "means": {p: float(mats[p].mean()) for p in pols},
            "contrasts": {
                k: _two_way_boot_6pair(mats[pa], mats[pb], scan_mask, seed=202762)
                for k, pa, pb in contrasts_spec
            },
        }
    scan_res["C0_minus_C1_KeyAE_KeyR"] = _two_way_boot_6pair(
        scan_mats["C0_full"]["Key-AE"] - scan_mats["C0_full"]["Key-R"],
        scan_mats["C1_L4plus"]["Key-AE"] - scan_mats["C1_L4plus"]["Key-R"],
        scan_mask,
        seed=202762,
    )
    scan_res["C0_minus_C2_KeyAE_KeyR"] = _two_way_boot_6pair(
        scan_mats["C0_full"]["Key-AE"] - scan_mats["C0_full"]["Key-R"],
        scan_mats["C2_L4_Lminus2"]["Key-AE"] - scan_mats["C2_L4_Lminus2"]["Key-R"],
        scan_mask,
        seed=202762,
    )
    out["splits"]["scan_100_10sets"] = scan_res

    # Splits 2 & 3: CF-Conf (10 sets) & ZsRE-Conf (10 sets)
    for ds in DATASETS:
        all_cids = sorted(set().union(*(set(cids_by_dm[(ds, m)]) for m in MODELS)))
        cid_to_i = {c: i for i, c in enumerate(all_cids)}
        n_u = len(all_cids)
        mask = np.zeros((3, n_u), dtype=np.float64)
        for mi, m in enumerate(MODELS):
            for cid in cids_by_dm[(ds, m)]:
                mask[mi, cid_to_i[cid]] = 1.0

        ds_res: dict[str, Any] = {}
        ds_mats: dict[str, dict[str, np.ndarray]] = {}
        for cname in r2.CAND_SETS:
            mats = {p: np.zeros((3, n_b, n_u), dtype=np.float64) for p in pols}
            for mi, m in enumerate(MODELS):
                cids = cids_by_dm[(ds, m)]
                for bi, bid in enumerate(BANK_IDS):
                    for p in pols:
                        lv = picks[(ds, m, bid, cname)][p]
                        for cid in cids:
                            key = (ds, m, "alphaedit", cid, lv)
                            if key not in cache:
                                out["missing_count"] += 1
                            else:
                                mats[p][mi, bi, cid_to_i[cid]] = float(cache[key]["h_score"])
            ds_mats[cname] = mats
            denom_obs = mask.sum(axis=1)
            ds_res[cname] = {
                "means": {
                    p: float(((mats[p].mean(axis=1) * mask).sum(axis=1) / denom_obs).mean())
                    for p in pols
                },
                "contrasts": {
                    k: _two_way_boot_6pair(mats[pa], mats[pb], mask, seed=202762)
                    for k, pa, pb in contrasts_spec
                },
            }
        ds_res["C0_minus_C1_KeyAE_KeyR"] = _two_way_boot_6pair(
            ds_mats["C0_full"]["Key-AE"] - ds_mats["C0_full"]["Key-R"],
            ds_mats["C1_L4plus"]["Key-AE"] - ds_mats["C1_L4plus"]["Key-R"],
            mask,
            seed=202762,
        )
        ds_res["C0_minus_C2_KeyAE_KeyR"] = _two_way_boot_6pair(
            ds_mats["C0_full"]["Key-AE"] - ds_mats["C0_full"]["Key-R"],
            ds_mats["C2_L4_Lminus2"]["Key-AE"] - ds_mats["C2_L4_Lminus2"]["Key-R"],
            mask,
            seed=202762,
        )
        out["splits"][f"{ds}_10sets"] = ds_res

    assert out["missing_count"] == 0, f"Unexpected missing endpoints in R6-2a: {out['missing_count']}"
    return out


def compute_r6_2b_ten_set_static_suite(
    cache: dict,
    choices: dict,
    npzs: dict,
    mb_ctrl: dict,
) -> dict[str, Any]:
    """Exp R6-2b: 10-set static comparison (Fixed, Static-CT, OpRank-Spec, OpRank-ShAE, OpRank-ShR).
    Always writes exp_r6_shared_missing_plan.json if shared endpoints are missing;
    checks exp_r6_static_ct_10sets_{m}.json and writes exp_r6_ct_missing_plan.json if CT endpoints are missing;
    computes full exact two-way CIs & W/T/L whenever endpoints are complete!
    """
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}
    cids_by_dme = {
        (ds, m, ed): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
        for ds in DATASETS
        for m in MODELS
        for ed in EDITORS
    }
    pairs = [(m, ed) for m in MODELS for ed in EDITORS]
    n_b = len(BANK_IDS)

    # Check if 10-set Static-CT files exist for all 3 models
    ct_files = {m: OUT_DIR / f"exp_r6_static_ct_10sets_{m}.json" for m in MODELS}
    has_ct10 = all(p.exists() for p in ct_files.values())
    ct10 = {}
    if has_ct10:
        for m, p in ct_files.items():
            d = read_json(p)
            if all(bid in d.get("datasets", {}).get(ds, {}) for ds in DATASETS for bid in BANK_IDS):
                ct10[m] = d["datasets"]
            else:
                has_ct10 = False
                break

    shared_missing: dict[tuple[str, str, str, int], set[str]] = {}
    ct_missing: dict[tuple[str, str, str, int], set[str]] = {}

    # Compute picks for all policies
    pol_layers: dict[str, dict[tuple[str, str], dict[str, list[int]]]] = {}
    for ds in DATASETS:
        pol_layers[ds] = {}
        for m in MODELS:
            ml = np.ones(depths[m], dtype=bool)
            l_r = [r2.static_pick_from_ts(npzs[m][f"{ds}__{bid}__rome__own"], ml)["selected_layer"] for bid in BANK_IDS]
            l_a = [r2.static_pick_from_ts(npzs[m][f"{ds}__{bid}__alphaedit__own"], ml)["selected_layer"] for bid in BANK_IDS]
            l_ct = [int(ct10[m][ds][bid]["selected_layer_vote"]) for bid in BANK_IDS] if has_ct10 else None
            for ed in EDITORS:
                pol_layers[ds][(m, ed)] = {
                    "Fixed": [c37.FIXED_LAYERS[ed]] * n_b,
                    "OpRank-Spec": l_r if ed == "rome" else l_a,
                    "OpRank-ShAE": l_a,
                    "OpRank-ShR": l_r,
                }
                if l_ct is not None:
                    pol_layers[ds][(m, ed)]["Static-CT"] = l_ct
                cids = cids_by_dme[(ds, m, ed)]
                for p_name in ("OpRank-ShAE", "OpRank-ShR"):
                    for lv in set(pol_layers[ds][(m, ed)][p_name]):
                        for cid in cids:
                            if (ds, m, ed, cid, lv) not in cache:
                                shared_missing.setdefault((ds, m, ed, lv), set()).add(cid)
                if l_ct is not None:
                    for lv in set(l_ct):
                        for cid in cids:
                            if (ds, m, ed, cid, lv) not in cache:
                                ct_missing.setdefault((ds, m, ed, lv), set()).add(cid)

    def _save_plan(fname: str, mmap: dict[tuple[str, str, str, int], set[str]]) -> dict[str, Any]:
        tasks = [
            {"dataset": ds, "model": m, "editor": ed, "layer": int(lv), "n_missing": len(cs), "case_ids": sorted(cs)}
            for (ds, m, ed, lv), cs in sorted(mmap.items())
        ]
        tot = sum(t["n_missing"] for t in tasks)
        plan = {"total_missing": tot, "tasks": tasks}
        save(OUT_DIR / fname, plan)
        return plan

    sh_plan = _save_plan("exp_r6_shared_missing_plan.json", shared_missing)
    ct_plan = _save_plan("exp_r6_ct_missing_plan.json", ct_missing) if has_ct10 else None

    out: dict[str, Any] = {
        "has_ct10_locators": has_ct10,
        "shared_missing_total": sh_plan["total_missing"],
        "shared_missing_tasks": [(t["dataset"], t["model"], t["editor"], t["layer"], t["n_missing"]) for t in sh_plan["tasks"]],
        "ct_missing_total": ct_plan["total_missing"] if ct_plan is not None else None,
        "ct_missing_tasks": [(t["dataset"], t["model"], t["editor"], t["layer"], t["n_missing"]) for t in ct_plan["tasks"]] if ct_plan is not None else None,
        "datasets": {},
    }

    # Evaluate whenever policies have ZERO missing endpoints (or report exact [0,1] bounds if still pending)
    for ds in DATASETS:
        all_cids = sorted(set().union(*(set(cids_by_dme[(ds, m, ed)]) for m, ed in pairs)))
        cid_to_i = {c: i for i, c in enumerate(all_cids)}
        n_u = len(all_cids)
        mask = np.zeros((6, n_u), dtype=np.float64)
        for pi, (m, ed) in enumerate(pairs):
            for cid in cids_by_dme[(ds, m, ed)]:
                mask[pi, cid_to_i[cid]] = 1.0

        pols = ["Fixed", "OpRank-Spec", "OpRank-ShAE", "OpRank-ShR", "Dynamic", "Random"]
        if has_ct10:
            pols.insert(1, "Static-CT")

        mats_lo = {p: np.zeros((6, n_b, n_u), dtype=np.float64) for p in pols}
        mats_hi = {p: np.zeros((6, n_b, n_u), dtype=np.float64) for p in pols}
        exact_ok = {p: True for p in pols}
        per_pair_layers = {}

        for pi, (m, ed) in enumerate(pairs):
            cids = cids_by_dme[(ds, m, ed)]
            per_pair_layers[f"{m}/{ed}"] = {p: pol_layers[ds][(m, ed)][p] for p in pol_layers[ds][(m, ed)]}
            for bi, bid in enumerate(BANK_IDS):
                dyn_map = mb_ctrl[m]["datasets"][ds]["same_bank_alll"][ed][bid]
                for cid in cids:
                    ci = cid_to_i[cid]
                    mats_lo["Dynamic"][pi, bi, ci] = mats_hi["Dynamic"][pi, bi, ci] = float(
                        cache[(ds, m, ed, cid, int(dyn_map[cid]))]["h_score"]
                    )
                    rl = int(choices[m][ds][ed][cid]["Random"])
                    mats_lo["Random"][pi, bi, ci] = mats_hi["Random"][pi, bi, ci] = float(
                        cache[(ds, m, ed, cid, rl)]["h_score"]
                    )
                    for p in pol_layers[ds][(m, ed)]:
                        lv = pol_layers[ds][(m, ed)][p][bi]
                        key = (ds, m, ed, cid, lv)
                        if key in cache:
                            hv = float(cache[key]["h_score"])
                            mats_lo[p][pi, bi, ci] = hv
                            mats_hi[p][pi, bi, ci] = hv
                        else:
                            exact_ok[p] = False
                            mats_lo[p][pi, bi, ci] = 0.0
                            mats_hi[p][pi, bi, ci] = 1.0

        denom_obs = mask.sum(axis=1)
        summary_pols = {}
        for p in pols:
            m_lo = float(((mats_lo[p].mean(axis=1) * mask).sum(axis=1) / denom_obs).mean())
            m_hi = float(((mats_hi[p].mean(axis=1) * mask).sum(axis=1) / denom_obs).mean())
            b_lo = [float(((mats_lo[p][:, bi, :] * mask).sum(axis=1) / denom_obs).mean()) for bi in range(n_b)]
            by_ed = {}
            for ed_i, ed in enumerate(EDITORS):
                idxs = [i for i, (_, e) in enumerate(pairs) if e == ed]
                by_ed[ed] = [
                    float(((mats_lo[p][idxs].mean(axis=1) * mask[idxs]).sum(axis=1) / denom_obs[idxs]).mean()),
                    float(((mats_hi[p][idxs].mean(axis=1) * mask[idxs]).sum(axis=1) / denom_obs[idxs]).mean()),
                ]
            summary_pols[p] = {
                "exact": exact_ok[p],
                "mean_lo": m_lo,
                "mean_hi": m_hi,
                "bank_min_max_exact": [float(min(b_lo)), float(max(b_lo))] if exact_ok[p] else None,
                "bank_sd_exact": float(np.std(b_lo, ddof=1)) if exact_ok[p] else None,
                "by_editor_bounds": by_ed,
            }

        contrasts = {}
        pairs_to_test = [
            ("Spec_minus_Fixed", "OpRank-Spec", "Fixed"),
            ("Spec_minus_ShAE", "OpRank-Spec", "OpRank-ShAE"),
            ("Spec_minus_ShR", "OpRank-Spec", "OpRank-ShR"),
            ("ShAE_minus_Fixed", "OpRank-ShAE", "Fixed"),
            ("ShR_minus_Fixed", "OpRank-ShR", "Fixed"),
            ("ShAE_minus_Dynamic", "OpRank-ShAE", "Dynamic"),
        ]
        if has_ct10:
            pairs_to_test.extend([
                ("Spec_minus_StaticCT", "OpRank-Spec", "Static-CT"),
                ("StaticCT_minus_Fixed", "Static-CT", "Fixed"),
                ("ShAE_minus_StaticCT", "OpRank-ShAE", "Static-CT"),
            ])
        for k, pa, pb in pairs_to_test:
            if exact_ok[pa] and exact_ok[pb]:
                contrasts[k] = _two_way_boot_6pair(mats_lo[pa], mats_lo[pb], mask, seed=202763)

        out["datasets"][ds] = {
            "policies": summary_pols,
            "contrasts": contrasts,
            "per_pair_layers": per_pair_layers,
        }
    return out


def compute_table7_unified_and_nonconst(emp_vals: dict) -> dict[str, Any]:
    """Unified 10,000-draw bootstrap stream for Table 7 + same non-constant request subset Residual S<->H."""
    npzs2 = {m: np.load(OUT_DIR / f"exp2_emp100_signals_{m}.npz") for m in MODELS}
    n_req = 100
    n_boot = 10000
    rng = np.random.default_rng(202749)
    boot_idx = rng.integers(0, n_req, size=(n_boot, n_req))

    out: dict[str, Any] = {}
    for cname in r2.CAND_SETS:
        out[cname] = {}
        for pname, sig_key, met_idx, sign in (("T_vs_Gen", "T", 1, 1.0), ("negB_vs_Loc", "B", 2, -1.0), ("S_vs_H", "S", 4, 1.0)):
            agg_obs, req_obs, res_all_obs, res_nc_obs = [], [], [], []
            agg_d = np.zeros(n_boot)
            req_d = np.zeros(n_boot)
            res_all_d = np.zeros(2000)
            res_nc_d = np.zeros(2000)
            nc_counts = []

            for m in MODELS:
                depth = emp_vals[m]["rome"].shape[1]
                ml = r2.cand_mask(depth, cname)
                for ed in EDITORS:
                    if sig_key == "S":
                        t_raw = npzs2[m][f"{ed}__T"].copy()
                        b_raw = npzs2[m][f"{ed}__B"].copy()
                        t_raw[:, ~ml] = np.nan
                        b_raw[:, ~ml] = np.nan
                        x = np.full_like(t_raw, np.nan)
                        for i in range(n_req):
                            x[i] = rank_norm(t_raw[i]) + rank_norm(-b_raw[i])
                    else:
                        x = sign * npzs2[m][f"{ed}__{sig_key}"].copy()
                        x[:, ~ml] = np.nan
                    x_sub = x[:, ml]
                    y_sub = emp_vals[m][ed][:, ml, met_idx].copy()

                    agg_obs.append(r2._safe_spearman(np.nanmean(x_sub, axis=0), np.nanmean(y_sub, axis=0)))
                    req_rhos = np.array([r2._safe_spearman(x_sub[i], y_sub[i]) for i in range(n_req)])
                    valid_nc = np.isfinite(req_rhos)
                    nc_counts.append(int(valid_nc.sum()))
                    req_obs.append(float(np.mean(req_rhos[valid_nc])))

                    xr = x_sub - np.nanmean(x_sub, axis=0, keepdims=True)
                    yr = y_sub - np.nanmean(y_sub, axis=0, keepdims=True)
                    res_rhos = np.array([r2._safe_spearman(xr[i], yr[i]) for i in range(n_req)])
                    res_all_obs.append(float(np.nanmean(res_rhos)))
                    res_nc_obs.append(float(np.nanmean(res_rhos[valid_nc])))

                    agg_d += r2._fast_agg_spearman_batch(x_sub, y_sub, boot_idx) / 6.0
                    req_d += np.nanmean(req_rhos[boot_idx], axis=1) / 6.0
                    res_all_d += r2._fast_res_spearman_batch(x_sub, y_sub, boot_idx[:2000]) / 6.0

                    # Non-constant subset residual bootstrap (exact same 2000 draws, masking to valid_nc inside each draw)
                    b_nc = np.empty(2000, dtype=np.float64)
                    for b in range(2000):
                        idx = boot_idx[b]
                        xb = x_sub[idx]
                        yb = y_sub[idx]
                        nc_b = valid_nc[idx]
                        xrb = xb - np.nanmean(xb, axis=0, keepdims=True)
                        yrb = yb - np.nanmean(yb, axis=0, keepdims=True)
                        rx = rankdata(xrb[nc_b], axis=1)
                        ry = rankdata(yrb[nc_b], axis=1)
                        rx -= rx.mean(axis=1, keepdims=True)
                        ry -= ry.mean(axis=1, keepdims=True)
                        den = np.sqrt((rx * rx).sum(axis=1) * (ry * ry).sum(axis=1))
                        ok = den > 1e-12
                        b_nc[b] = float(np.mean((rx[ok] * ry[ok]).sum(axis=1) / den[ok])) if ok.any() else float("nan")
                    res_nc_d += b_nc / 6.0

            out[cname][pname] = {
                "agg": {"mean": float(np.mean(agg_obs)), "ci95": [float(np.nanpercentile(agg_d, 2.5)), float(np.nanpercentile(agg_d, 97.5))]},
                "req": {"mean": float(np.mean(req_obs)), "ci95": [float(np.nanpercentile(req_d, 2.5)), float(np.nanpercentile(req_d, 97.5))], "n_range": [min(nc_counts), max(nc_counts)]},
                "res_all": {"mean": float(np.mean(res_all_obs)), "ci95": [float(np.nanpercentile(res_all_d, 2.5)), float(np.nanpercentile(res_all_d, 97.5))]},
                "res_nonconst": {"mean": float(np.mean(res_nc_obs)), "ci95": [float(np.nanpercentile(res_nc_d, 2.5)), float(np.nanpercentile(res_nc_d, 97.5))]},
            }
    return out


def compute_table16_sign_and_lomo_missing(cache: dict, npzs: dict) -> dict[str, Any]:
    """Table 16 exact Full - Simplified sign (both request-only & two-way CIs) + LOMO 579 missing breakdown."""
    r4_sum = read_json(OUT_DIR / "phase48_round4_summary.json")["exp_r4_1_simplified_vs_full"]
    r5_sum = read_json(OUT_DIR / "phase48_round5_summary.json")
    tw = r5_sum["analysis_2c_two_way_resampling"]
    lomo = r5_sum["analysis_1_lomo_depth"]

    out = {"full_minus_simplified_10sets": {}, "lomo_missing_breakdown": {}}
    for ds in DATASETS:
        r_req = r4_sum[ds]["ten_sets"]["combined_6pair"]["full_minus_simp"]
        tw_sf = tw[ds]["simplified_minus_full"]
        # Flip Simplified - Full -> Full - Simplified cleanly
        out["full_minus_simplified_10sets"][ds] = {
            "full_H": r_req["mean_a"],
            "simp_H": r_req["mean_b"],
            "delta_full_minus_simp": r_req["delta"],
            "req_only_ci95": r_req["ci95"],
            "two_way_ci95": [-tw_sf["two_way_ci95"][1], -tw_sf["two_way_ci95"][0]],
        }
        out["lomo_missing_breakdown"][ds] = lomo["held_out"][ds]["ten_sets"]["per_model_lomo"]
    out["lomo_unique_missing_total"] = lomo["lomo_ten_set_unique_missing_endpoints"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-table7", action="store_true", help="Skip Table 7 recomputation on second pass")
    ap.add_argument("--refresh-2b", action="store_true", help="Refresh Exp R6-2b only and merge into existing summary JSON")
    args = ap.parse_args()

    print("[Round6] Loading caches, choices, and Scan-100 panel...", flush=True)
    choices, _, _ = p36_ae.complete()
    cache = r2.load_all_endpoints()
    npzs = {m: np.load(OUT_DIR / f"exp1_raw_{m}.npz") for m in MODELS}
    mb_ctrl = {
        m: read_json(
            ROOT / "results/phase35_deepseek/locators/multibank_deepseek-llm-7b-base.json"
            if m == c37.DEEP
            else ROOT / f"results/phase21_oprank/controls/targeted_controls_{m}.json"
        )
        for m in MODELS
    }

    print("[Round6] Running Exp R6-2b (10-set Static Suite & exporting missing plans first!)...", flush=True)
    r6_2b = compute_r6_2b_ten_set_static_suite(cache, choices, npzs, mb_ctrl)
    if args.refresh_2b:
        summary = read_json(OUT_DIR / "phase48_round6_summary.json")
        summary["exp_r6_2b_ten_set_static_suite"] = r6_2b
        save(OUT_DIR / "phase48_round6_summary.json", summary)
        print("\n================ EXP R6-2B: 10-SET STATIC SUITE (FINAL) ================")
        print(f"  has_ct10={r6_2b['has_ct10_locators']} | shared_missing={r6_2b['shared_missing_total']} | ct_missing={r6_2b['ct_missing_total']}")
        for ds in DATASETS:
            print(f"--- {ds} ---")
            for p, v in r6_2b["datasets"][ds]["policies"].items():
                print(f"  {p:12s}: exact={v['exact']} mean={v['mean_lo']:.4f} sd={v['bank_sd_exact']} rng={v['bank_min_max_exact']} by_ed={v['by_editor_bounds']}")
            for k, c in r6_2b["datasets"][ds]["contrasts"].items():
                print(f"  {k:22s}: {c['delta']:+.4f} {[round(x,4) for x in c['two_way_ci95']]} W/T/L={c['wtl']}")
        return

    panel = read_json(r2.EMP100_MANIFEST)
    emp_vals = {m: emp100.read_subset_panel(panel, m, "combined_100")[0] for m in MODELS}

    print("[Round6] Running Exp R6-1A (Finding 2 six objectives + Table 5 L4+ CIs)...", flush=True)
    r6_1a = compute_r6_1a_f2_six_objectives(panel, emp_vals)

    print("[Round6] Running Exp R6-1B (Finding 3 six-objective LORO re-selection)...", flush=True)
    r6_1b = compute_r6_1b_f3_six_objectives(panel, emp_vals)

    print("[Round6] Running Exp R6-1C (Held-out six objectives + shared-nonzero + Table 11 extras)...", flush=True)
    r6_1c = compute_r6_1c_heldout_six_objectives(cache, choices, npzs, mb_ctrl)

    print("[Round6] Running Exp R6-2a (Unified 9-cell Scale Ablation, 5-way common mask)...", flush=True)
    r6_2a = compute_r6_2a_unified_9cell_scale(cache, npzs, emp_vals)

    t7_prev = read_json(OUT_DIR / "phase48_round6_summary.json").get("table7_audit") if (args.skip_table7 and (OUT_DIR / "phase48_round6_summary.json").exists()) else None
    if t7_prev is None:
        print("[Round6] Running Table 7 unified bootstrap & non-constant subset Residual S<->H...", flush=True)
        t7 = compute_table7_unified_and_nonconst(emp_vals)
    else:
        t7 = t7_prev

    t16 = compute_table16_sign_and_lomo_missing(cache, npzs)

    summary = {
        "exp_r6_1a_f2_six_obj": r6_1a,
        "exp_r6_1b_f3_six_obj": r6_1b,
        "exp_r6_1c_heldout_six_obj": r6_1c,
        "exp_r6_2a_unified_9cell_scale": r6_2a,
        "exp_r6_2b_ten_set_static_suite": r6_2b,
        "table7_audit": t7,
        "table16_audit": t16,
    }
    save(OUT_DIR / "phase48_round6_summary.json", summary)

    print("\n================ EXP R6-1A: FINDING 2 SIX OBJECTIVES ================")
    for obj in OBJECTIVES:
        d = r6_1a["by_objective"][obj]
        print(
            f"  {obj:3s}: Overall match={d['overall']['matching']:+.4f} { [round(x,4) for x in d['overall']['ci95_matching']] } "
            f"(WR={d['overall']['within_rel_matching']:+.4f}) | ROME={d['rome']['matching']:+.4f} | AE={d['alphaedit']['matching']:+.4f}"
        )
    print("  Table 5 L4+ H:", json.dumps(r6_1a["table5_l4plus_H"], indent=2))

    print("\n================ EXP R6-1B: FINDING 3 SIX OBJECTIVES (LORO Re-Sel) ================")
    for obj in OBJECTIVES:
        c0 = r6_1b[obj]["C0_full"]
        c1 = r6_1b[obj]["C1_L4plus"]
        print(
            f"  {obj:3s}: C0 R->AE={c0['macro']['ae_loss']:+.4f} {[round(x,4) for x in c0['ci95']['ae_loss']]} | "
            f"AE->R={c0['macro']['rome_loss']:+.4f} {[round(x,4) for x in c0['ci95']['rome_loss']]} | "
            f"Asym={c0['macro']['asym']:+.4f} {[round(x,4) for x in c0['ci95']['asym']]} | "
            f"L4+ R->AE={c1['macro']['ae_loss']:+.4f} {[round(x,4) for x in c1['ci95']['ae_loss']]}"
        )
    print("  Per-relation H losses (C0):", {g: (v["n_req"], round(v["ae_loss"], 3), round(v["rome_loss"], 3)) for g, v in r6_1b["H"]["C0_full"]["per_relation"].items()})

    print("\n================ EXP R6-1C: HELD-OUT SIX OBJECTIVES ================")
    for ds in DATASETS:
        print(f"--- {ds} ---")
        for obj in OBJECTIVES:
            t = r6_1c["datasets"][ds][obj]["ten_sets"]
            sf = t["contrasts"]["S_minus_F"]
            sd = t["contrasts"]["S_minus_D"]
            sr = t["contrasts"]["S_minus_Rand"]
            print(
                f"  {obj:3s} 10-set: S-F={sf['delta']:+.4f} {[round(x,4) for x in sf['two_way_ci95']]} | "
                f"S-D={sd['delta']:+.4f} {[round(x,4) for x in sd['two_way_ci95']]} | "
                f"S-Rand={sr['delta']:+.4f} {[round(x,4) for x in sr['two_way_ci95']]}"
            )
    print("  CF shared-nonzero:", r6_1c["cf_shared_nonzero"])
    print("  Table 11 Static-CT & ROS:", json.dumps(r6_1c["table11_extra_cells"], indent=2))

    print("\n================ EXP R6-2A: UNIFIED 9-CELL SCALE ABLATION (5-WAY MASK) ================")
    print("  mask_diff_count =", r6_2a["mask_diff_count"])
    for sp, sd in r6_2a["splits"].items():
        print(f"--- {sp} ---")
        for cname in r2.CAND_SETS:
            mm = sd[cname]["means"]
            c = sd[cname]["contrasts"]
            print(
                f"  {cname:14s}: Unit={mm['Unit']:.3f} KeyR={mm['Key-R']:.3f} KeyAE={mm['Key-AE']:.3f} MeanSc={mm['MeanSc']:.3f} Full={mm['Full']:.3f} | "
                f"KeyAE-KeyR={c['Key-AE_minus_Key-R']['delta']:+.3f}{[round(x,3) for x in c['Key-AE_minus_Key-R']['two_way_ci95']]} | "
                f"Full-KeyAE={c['Full_minus_Key-AE']['delta']:+.3f}{[round(x,3) for x in c['Full_minus_Key-AE']['two_way_ci95']]} | "
                f"KeyAE-MeanSc={c['Key-AE_minus_MeanSc']['delta']:+.3f}{[round(x,3) for x in c['Key-AE_minus_MeanSc']['two_way_ci95']]}"
            )
        r1 = sd["C0_minus_C1_KeyAE_KeyR"]
        print(f"  C0-C1 (KeyAE-KeyR) = {r1['delta']:+.3f} {[round(x,3) for x in r1['two_way_ci95']]}")

    print("\n================ EXP R6-2B: 10-SET STATIC SUITE ================")
    print(f"  has_ct10={r6_2b['has_ct10_locators']} | shared_missing={r6_2b['shared_missing_total']} | ct_missing={r6_2b['ct_missing_total']}")
    for ds in DATASETS:
        print(f"--- {ds} ---")
        for p, v in r6_2b["datasets"][ds]["policies"].items():
            print(f"  {p:12s}: exact={v['exact']} [{v['mean_lo']:.4f}, {v['mean_hi']:.4f}] rng={v['bank_min_max_exact']}")
        for k, c in r6_2b["datasets"][ds]["contrasts"].items():
            print(f"  {k:20s}: {c['delta']:+.4f} {[round(x,4) for x in c['two_way_ci95']]} W/T/L={c['wtl']}")

    print("\n================ TABLE 7 NON-CONST RESIDUAL S<->H ================")
    for cname in r2.CAND_SETS:
        sh = t7[cname]["S_vs_H"]
        print(f"  {cname:14s}: Agg={sh['agg']['mean']:+.3f} Req={sh['req']['mean']:+.3f} ResAll={sh['res_all']['mean']:+.3f} ResNC={sh['res_nonconst']['mean']:+.3f} {sh['res_nonconst']['ci95']}")


if __name__ == "__main__":
    main()
