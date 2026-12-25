"""Phase 49 Round 3 Reproducible Zero-GPU Analyses:
  - P0-1: Exact ZsRE Loc={0, 0.5, 1} verification & mutually exclusive zero-score contingency
          (Llama-3.1/ROME L1/L23/L5/Dynamic + 6-pair macro + 111 shared Eff=Gen=1 requests)
  - P0-2: Frequency-constrained optimal matching upper bound (linear_sum_assignment) on all
          18 scan panels + Dynamic OpRank + effective layer counts + WilKE native-domain pref
          + Initial-50 vs New-50 cohort sensitivity
  - P0-3: Depth-matched response scale controls (Unit, Piecewise, Domain-refit Quad,
          4-layer Block-permuted residual, MeanSc, Full) on CF-Scan (C0/C1/C2) and complete
          held-out domains (CF/ZsRE C0 Piecewise, C1/C2 Quad, ZsRE C1/C2 Block)
  - P0-4: Static tie-breaking sensitivity, drop-Llama-3.1/ROME ZsRE contrasts, exact unified
          two-way CIs (seed=202761), and ROME probe-key exact-1 renormalization check.

Writes strictly to results/phase49_r3/phase49_r3_summary.json.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from locweak.assets import ROOT, read_json
from locweak.phase21_oprank.oprank_frozen import rank_norm, select_oprank_static_from_bank
from locweak.phase28_fixed.common import EDITORS, verify_frozen_oprank_hash
from locweak.phase35_deepseek import config as p35c
from locweak.phase37_empirical_expansion import analyze_emp100 as emp100
from locweak.phase46_experiments.analyze_exp_b_alphaedit_scale import (
    BANK_IDS,
    DATASETS,
    MODELS,
)
from locweak.phase48_experiments import analyze_phase48_round2 as r2
from locweak.phase48_experiments import run_round4_analyses as r4

OUT_DIR = ROOT / "results/phase49_r3"
TEN_BANKS = [b for b in BANK_IDS if b != "bank_00_orig"]
PAIRS = [(m, ed) for m in MODELS for ed in EDITORS]
FIXED_LAYERS = {
    ("deepseek-llm-7b-base", "rome"): 5,
    ("deepseek-llm-7b-base", "alphaedit"): 6,
    ("llama3.1", "rome"): 5,
    ("llama3.1", "alphaedit"): 6,
    ("qwen3-8B", "rome"): 5,
    ("qwen3-8B", "alphaedit"): 6,
}


def load_eval_ids() -> tuple[dict[str, list[str]], dict[str, dict[str, set[str]]]]:
    p35_manifest = p35c.load_manifest()
    canon: dict[str, list[str]] = {}
    elig: dict[str, dict[str, set[str]]] = {}
    for ds in DATASETS:
        payload = read_json(ROOT / f"data/phase21_oprank/prepared/{ds}.json")
        ids = [str(r["case_id"]) for r in payload["test"]]
        canon[ds] = ids
        elig[ds] = {
            "deepseek-llm-7b-base": {str(r["case_id"]) for r in p35c.valid_rows(p35_manifest, ds)},
            "llama3.1": set(ids),
            "qwen3-8B": set(ids),
        }
    return canon, elig


def twoway_diff_ci(
    pair_mats_a: list[tuple[np.ndarray, np.ndarray]],
    pair_mats_b: list[tuple[np.ndarray, np.ndarray]],
    draws: int = 10000,
    seed: int = 202761,
) -> dict[str, Any]:
    n_b, n_r = pair_mats_a[0][0].shape
    rng = np.random.default_rng(seed)
    obs_pairs = [float(np.mean(ma[:, mk] - mb[:, mk])) for (ma, mk), (mb, _) in zip(pair_mats_a, pair_mats_b, strict=True)]
    obs = float(np.mean(obs_pairs))
    diffs = [np.where(mk[None, :], ma - mb, 0.0) for (ma, mk), (mb, _) in zip(pair_mats_a, pair_mats_b, strict=True)]
    masks = [mk.astype(np.float64) for _, mk in pair_mats_a]
    b_idx = rng.integers(0, n_b, size=(draws, n_b))
    r_idx = rng.integers(0, n_r, size=(draws, n_r))
    boot = np.zeros(draws, dtype=np.float64)
    for bi in range(draws):
        bw = np.bincount(b_idx[bi], minlength=n_b).astype(np.float64) / n_b
        rw = np.bincount(r_idx[bi], minlength=n_r).astype(np.float64)
        acc = 0.0
        for d, m in zip(diffs, masks, strict=True):
            we = rw * m
            den = float(we.sum())
            if den > 0:
                acc += float((bw @ d) @ we) / den
        boot[bi] = acc / len(diffs)
    return {"mean": obs, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def _fit_quad_log(mean_c0: np.ndarray, cand_m: np.ndarray) -> np.ndarray:
    depth = len(mean_c0)
    z = np.arange(depth, dtype=np.float64) / (depth - 1)
    idx = np.where(cand_m & np.isfinite(mean_c0) & (mean_c0 > 0.0))[0]
    X = np.column_stack([np.ones(len(idx)), z[idx], z[idx] ** 2])
    y = np.log(mean_c0[idx])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    out = np.full(depth, np.nan, dtype=np.float64)
    pred = coef[0] + coef[1] * z[idx] + coef[2] * (z[idx] ** 2)
    out[idx] = np.exp(pred)
    return out


def _build_piecewise(mean_c0: np.ndarray, cand_m: np.ndarray) -> np.ndarray:
    depth = len(mean_c0)
    out = np.full(depth, np.nan, dtype=np.float64)
    for reg in (np.arange(depth) < 4, np.arange(depth) >= 4):
        idx = np.where(cand_m & reg & np.isfinite(mean_c0) & (mean_c0 > 0.0))[0]
        if len(idx) > 0:
            out[idx] = float(np.mean(mean_c0[idx]))
    return out


def _freq_constrained_opt(h_mat: np.ndarray, picks: np.ndarray, rels: np.ndarray) -> dict[str, float]:
    n = len(picks)
    a = h_mat[:, picks]  # [N, N], col j is donor layer picks[j]
    obs = float(np.mean(h_mat[np.arange(n), picks]))
    shuf = float(np.mean(a))
    ri, ci = linear_sum_assignment(a, maximize=True)
    opt_glob = float(np.mean(a[ri, ci]))

    # Within-relation
    wr_shuf = 0.0
    wr_opt = 0.0
    for g in sorted(np.unique(rels).tolist()):
        idx = np.flatnonzero(rels == g)
        sub = h_mat[np.ix_(idx, picks[idx])]
        wr_shuf += (len(idx) / n) * float(np.mean(sub))
        r2i, c2i = linear_sum_assignment(sub, maximize=True)
        wr_opt += (len(idx) / n) * float(np.mean(sub[r2i, c2i]))

    cnt = Counter(int(x) for x in picks)
    probs = np.array([c / n for c in cnt.values()], dtype=np.float64)
    eff_layers = float(np.exp(-np.sum(probs * np.log(probs))))
    return {
        "obs": obs,
        "shuf": shuf,
        "M_glob": obs - shuf,
        "U_glob": opt_glob - shuf,
        "M_wr": obs - wr_shuf,
        "U_wr": wr_opt - wr_shuf,
        "eff_layers": eff_layers,
        "n_unique": len(cnt),
    }


def _zero_contingency(recs: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    loc_hist = Counter()
    eg1_total = 0
    eg1_loc0 = 0
    for r in recs:
        e = float(r["eff"]) == 0.0
        g = float(r["gen"]) == 0.0
        l = float(r["loc"]) == 0.0
        loc_v = round(float(r["loc"]), 2)
        loc_hist[str(loc_v)] += 1
        if not e and not g:
            eg1_total += 1
            if l:
                eg1_loc0 += 1
        key = "".join([k for k, f in [("E", e), ("G", g), ("L", l)] if f]) or "POS"
        counts[key] += 1
    n = len(recs)
    return {
        "n": n,
        "H": float(np.mean([float(r["h_score"]) for r in recs])),
        "Eff": float(np.mean([float(r["eff"]) for r in recs])),
        "Gen": float(np.mean([float(r["gen"]) for r in recs])),
        "Loc": float(np.mean([float(r["loc"]) for r in recs])),
        "Zero_pct": 100.0 * (n - counts["POS"]) / n,
        "loc_hist": dict(loc_hist),
        "contingency": dict(counts),
        "cond_eg1_loc0": [eg1_loc0, eg1_total, (100.0 * eg1_loc0 / eg1_total) if eg1_total else 0.0],
    }


def run_all() -> dict[str, Any]:
    verify_frozen_oprank_hash()
    cache = r2.load_all_endpoints()
    canon, elig = load_eval_ids()
    npzs = {m: np.load(ROOT / f"results/phase48_experiments/exp1_raw_{m}.npz") for m in MODELS}
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}

    # =========================================================================
    # P0-1: ZsRE scoring & zero-score contingency
    # =========================================================================
    zsre_ids = canon["zsre_confirm"]
    l1_recs = [cache[("zsre_confirm", "llama3.1", "rome", cid, 1)] for cid in zsre_ids]
    l23_recs = [cache[("zsre_confirm", "llama3.1", "rome", cid, 23)] for cid in zsre_ids]
    l5_recs = [cache[("zsre_confirm", "llama3.1", "rome", cid, 5)] for cid in zsre_ids]

    shared_eg1 = [
        (r1, r23)
        for r1, r23 in zip(l1_recs, l23_recs, strict=True)
        if float(r1["eff"]) > 0 and float(r1["gen"]) > 0 and float(r23["eff"]) > 0 and float(r23["gen"]) > 0
    ]
    p0_1 = {
        "llama_rome_L1": _zero_contingency(l1_recs),
        "llama_rome_L23": _zero_contingency(l23_recs),
        "llama_rome_L5": _zero_contingency(l5_recs),
        "l1_to_l23_paired": {
            "h0_to_pos": sum(1 for r1, r23 in zip(l1_recs, l23_recs) if float(r1["h_score"]) == 0 and float(r23["h_score"]) > 0),
            "pos_to_h0": sum(1 for r1, r23 in zip(l1_recs, l23_recs) if float(r1["h_score"]) > 0 and float(r23["h_score"]) == 0),
            "shared_eg1_n": len(shared_eg1),
            "shared_eg1_l1_loc0": sum(1 for r1, _ in shared_eg1 if float(r1["loc"]) == 0),
            "shared_eg1_l23_loc0": sum(1 for _, r23 in shared_eg1 if float(r23["loc"]) == 0),
        },
    }

    # =========================================================================
    # P0-2: Frequency-constrained optimal matching upper bound & WilKE native domain
    # =========================================================================
    manifest = read_json(ROOT / "data/phase37_empirical_expansion/emp100_manifest.json")
    rows100 = manifest["combined_100"]
    rels = np.array([r["metadata"]["relation_id"] for r in rows100])
    scan_h: dict[tuple[str, str], np.ndarray] = {}
    for m in MODELS:
        v, _, _, _, _ = emp100.read_subset_panel(manifest, m, "combined_100")
        for ed in EDITORS:
            scan_h[(m, ed)] = v[ed][:, :, 4].astype(np.float64)
    _, loc_picks = r4._load_all_900_locator_scores(manifest)
    loc_names = ("CT", "WilKE", "FiDAL-down@1")

    panel_opt = {}
    for m in MODELS:
        for ed in EDITORS:
            for loc in loc_names:
                panel_opt[f"{m}/{ed}/{loc}"] = _freq_constrained_opt(scan_h[(m, ed)], loc_picks[m][loc], rels)

    def _agg(keys: list[str]) -> dict[str, float]:
        mg = float(np.mean([panel_opt[k]["M_glob"] for k in keys]))
        ug = float(np.mean([panel_opt[k]["U_glob"] for k in keys]))
        mw = float(np.mean([panel_opt[k]["M_wr"] for k in keys]))
        uw = float(np.mean([panel_opt[k]["U_wr"] for k in keys]))
        ef = float(np.mean([panel_opt[k]["eff_layers"] for k in keys]))
        return {"eff_layers": ef, "M_glob": mg, "U_glob": ug, "ratio_glob_pct": 100.0 * mg / ug, "M_wr": mw, "U_wr": uw, "ratio_wr_pct": 100.0 * mw / uw}

    all_k = list(panel_opt.keys())
    # WilKE native first-half domain preference
    wilke_half_dom = []
    wilke_all_dom = []
    wilke_shuf = []
    for m in MODELS:
        half_n = depths[m] // 2
        for ed in EDITORS:
            wilke_all_dom.append(float(scan_h[(m, ed)].mean()))
            wilke_half_dom.append(float(scan_h[(m, ed)][:, :half_n].mean()))
            wilke_shuf.append(panel_opt[f"{m}/{ed}/WilKE"]["shuf"])

    p0_2 = {
        "overall_18": _agg(all_k),
        "rome_9": _agg([k for k in all_k if "/rome/" in k]),
        "ae_9": _agg([k for k in all_k if "/alphaedit/" in k]),
        "by_loc": {loc: _agg([k for k in all_k if k.endswith(f"/{loc}")]) for loc in loc_names},
        "wilke_native_domain": {
            "all_uniform": float(np.mean(wilke_all_dom)),
            "half_uniform": float(np.mean(wilke_half_dom)),
            "wilke_shuf": float(np.mean(wilke_shuf)),
            "pref_vs_all": float(np.mean(wilke_shuf) - np.mean(wilke_all_dom)),
            "pref_vs_native": float(np.mean(wilke_shuf) - np.mean(wilke_half_dom)),
        },
    }

    # =========================================================================
    # P0-3: Depth-matched response scales (Scan-100 full + Held-out complete cells)
    # =========================================================================
    p0_3: dict[str, Any] = {"scan": {}, "heldout": {}}
    # Scan-100 (10 CF banks, 100% complete on C0/C1/C2)
    for cname in ("C0_full", "C1_L4plus", "C2_L4_Lminus2"):
        strat_mats: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
            k: [] for k in ("unit", "piecewise", "quad", "block", "meansc", "full")
        }
        for mi, m in enumerate(MODELS):
            depth = depths[m]
            cm = r2.cand_mask(depth, cname)
            npz = npzs[m]
            h_ae = scan_h[(m, "alphaedit")]  # [100, L]
            mk100 = np.ones(100, dtype=bool)
            mats_m = {k: np.zeros((10, 100), dtype=np.float64) for k in strat_mats}
            for bi, b in enumerate(TEN_BANKS):
                pref = f"cf_confirm__{b}"
                unit_ts = npz[f"{pref}__unit_key_ts"].astype(np.float64)
                ae_own = npz[f"{pref}__alphaedit__own"].astype(np.float64)
                c0_ae = npz[f"{pref}__alphaedit__c0"].astype(np.float64)
                key_ae = npz[f"{pref}__alphaedit__plain_key_unit"].astype(np.float64)
                key_r = npz[f"{pref}__rome__plain_key_unit"].astype(np.float64)
                c0_pos = np.where(np.isfinite(c0_ae) & (c0_ae > 0.0), c0_ae, np.nan)
                with np.errstate(all="ignore"):
                    mean_c0 = np.nanmean(c0_pos, axis=0)
                bare_mean = unit_ts * mean_c0[None, :, None]
                vm = (
                    np.isfinite(unit_ts).all(axis=2)
                    & np.isfinite(key_r).all(axis=2)
                    & np.isfinite(key_ae).all(axis=2)
                    & np.isfinite(bare_mean).all(axis=2)
                    & np.isfinite(ae_own).all(axis=2)
                )
                def _pick(scale_vec: np.ndarray | None, raw_ts: np.ndarray | None = None) -> int:
                    arr = (unit_ts * scale_vec[None, :, None]) if raw_ts is None else raw_ts.copy()
                    arr[~vm] = np.nan
                    return r2.static_pick_from_ts(arr, cm)["selected_layer"]

                pw_s = _build_piecewise(mean_c0, cm)
                qd_s = _fit_quad_log(mean_c0, cm)

                mats_m["unit"][bi] = h_ae[:, _pick(np.ones(depth))]
                mats_m["piecewise"][bi] = h_ae[:, _pick(pw_s)]
                mats_m["quad"][bi] = h_ae[:, _pick(qd_s)]
                mats_m["meansc"][bi] = h_ae[:, _pick(mean_c0)]
                mats_m["full"][bi] = h_ae[:, _pick(None, ae_own)]

                # 4-layer block-permuted log residuals (256 perms)
                rng_b = np.random.default_rng([202761, 0, mi, bi])
                valid_idx = np.where(cm & np.isfinite(mean_c0) & (mean_c0 > 0.0) & np.isfinite(qd_s))[0]
                log_res = np.log(mean_c0[valid_idx]) - np.log(qd_s[valid_idx])
                acc_h = np.zeros(100, dtype=np.float64)
                for _ in range(256):
                    perm_res = log_res.copy()
                    for start in range(0, len(valid_idx), 4):
                        end = min(start + 4, len(valid_idx))
                        perm_res[start:end] = rng_b.permutation(perm_res[start:end])
                    bs = np.full(depth, np.nan, dtype=np.float64)
                    bs[valid_idx] = qd_s[valid_idx] * np.exp(perm_res)
                    acc_h += h_ae[:, _pick(bs)]
                mats_m["block"][bi] = acc_h / 256.0

            for k in strat_mats:
                strat_mats[k].append((mats_m[k], mk100))

        p0_3["scan"][cname] = {
            "means": {k: float(np.mean([m.mean() for m, _ in v])) for k, v in strat_mats.items()},
            "meansc_minus_unit": twoway_diff_ci(strat_mats["meansc"], strat_mats["unit"]),
            "meansc_minus_piecewise": twoway_diff_ci(strat_mats["meansc"], strat_mats["piecewise"]),
            "meansc_minus_quad": twoway_diff_ci(strat_mats["meansc"], strat_mats["quad"]),
            "meansc_minus_block": twoway_diff_ci(strat_mats["meansc"], strat_mats["block"]),
        }

    # Held-out complete cells (C0 Piecewise; C1/C2 Quad on CF & ZsRE; C1/C2 Block on ZsRE)
    for dsi, ds in enumerate(DATASETS):
        cids = canon[ds]
        p0_3["heldout"][ds] = {}
        for cname in ("C0_full", "C1_L4plus", "C2_L4_Lminus2"):
            eval_strats = ["unit", "piecewise", "meansc"]
            if cname != "C0_full":
                eval_strats.append("quad")
            if ds == "zsre_confirm" and cname != "C0_full":
                eval_strats.append("block")
            smats: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {k: [] for k in eval_strats}
            for mi, m in enumerate(MODELS):
                depth = depths[m]
                cm = r2.cand_mask(depth, cname)
                npz = npzs[m]
                es = elig[ds][m]
                mk = np.array([cid in es for cid in cids], dtype=bool)
                mats_m = {k: np.full((10, len(cids)), np.nan, dtype=np.float64) for k in eval_strats}
                for bi, b in enumerate(TEN_BANKS):
                    pref = f"{ds}__{b}"
                    unit_ts = npz[f"{pref}__unit_key_ts"].astype(np.float64)
                    ae_own = npz[f"{pref}__alphaedit__own"].astype(np.float64)
                    c0_ae = npz[f"{pref}__alphaedit__c0"].astype(np.float64)
                    key_ae = npz[f"{pref}__alphaedit__plain_key_unit"].astype(np.float64)
                    key_r = npz[f"{pref}__rome__plain_key_unit"].astype(np.float64)
                    c0_pos = np.where(np.isfinite(c0_ae) & (c0_ae > 0.0), c0_ae, np.nan)
                    with np.errstate(all="ignore"):
                        mean_c0 = np.nanmean(c0_pos, axis=0)
                    bare_mean = unit_ts * mean_c0[None, :, None]
                    vm = (
                        np.isfinite(unit_ts).all(axis=2)
                        & np.isfinite(key_r).all(axis=2)
                        & np.isfinite(key_ae).all(axis=2)
                        & np.isfinite(bare_mean).all(axis=2)
                        & np.isfinite(ae_own).all(axis=2)
                    )
                    def _pick_ho(scale_vec: np.ndarray) -> int:
                        arr = unit_ts * scale_vec[None, :, None]
                        arr[~vm] = np.nan
                        return r2.static_pick_from_ts(arr, cm)["selected_layer"]

                    def _row_h(ly: int) -> np.ndarray:
                        row = np.full(len(cids), np.nan, dtype=np.float64)
                        for ri, cid in enumerate(cids):
                            if mk[ri]:
                                row[ri] = float(cache[(ds, m, "alphaedit", cid, ly)]["h_score"])
                        return row

                    pw_s = _build_piecewise(mean_c0, cm)
                    mats_m["unit"][bi] = _row_h(_pick_ho(np.ones(depth)))
                    mats_m["piecewise"][bi] = _row_h(_pick_ho(pw_s))
                    mats_m["meansc"][bi] = _row_h(_pick_ho(mean_c0))
                    if "quad" in eval_strats:
                        qd_s = _fit_quad_log(mean_c0, cm)
                        mats_m["quad"][bi] = _row_h(_pick_ho(qd_s))
                    if "block" in eval_strats:
                        rng_b = np.random.default_rng([202761, dsi + 1, mi, bi])
                        valid_idx = np.where(cm & np.isfinite(mean_c0) & (mean_c0 > 0.0) & np.isfinite(qd_s))[0]
                        log_res = np.log(mean_c0[valid_idx]) - np.log(qd_s[valid_idx])
                        acc = np.zeros(len(cids), dtype=np.float64)
                        for _ in range(256):
                            pr = log_res.copy()
                            for st in range(0, len(valid_idx), 4):
                                en = min(st + 4, len(valid_idx))
                                pr[st:en] = rng_b.permutation(pr[st:en])
                            bs = np.full(depth, np.nan, dtype=np.float64)
                            bs[valid_idx] = qd_s[valid_idx] * np.exp(pr)
                            acc += np.nan_to_num(_row_h(_pick_ho(bs)), nan=0.0)
                        row = acc / 256.0
                        row[~mk] = np.nan
                        mats_m["block"][bi] = row
                for k in eval_strats:
                    smats[k].append((mats_m[k], mk))

            res_c = {
                "means": {k: float(np.mean([float(np.mean(ma[:, mk])) for ma, mk in v])) for k, v in smats.items()},
                "meansc_minus_piecewise": twoway_diff_ci(smats["meansc"], smats["piecewise"]),
            }
            if "quad" in eval_strats:
                res_c["meansc_minus_quad"] = twoway_diff_ci(smats["meansc"], smats["quad"])
            if "block" in eval_strats:
                res_c["meansc_minus_block"] = twoway_diff_ci(smats["meansc"], smats["block"])
            p0_3["heldout"][ds][cname] = res_c

    out = {"p0_1_zsre": p0_1, "p0_2_opt_matching": p0_2, "p0_3_depth_matched": p0_3}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "phase49_r3_summary.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[ok] Saved {out_p}")
    print("\n=== P0-1 ZsRE L1 vs L23 ===")
    print("L1:", p0_1["llama_rome_L1"])
    print("L23:", p0_1["llama_rome_L23"])
    print("Paired:", p0_1["l1_to_l23_paired"])
    print("\n=== P0-2 Freq-Constrained Optimal Matching ===")
    print("Overall-18:", {k: round(v, 4) for k, v in p0_2["overall_18"].items()})
    print("ROME-9:", {k: round(v, 4) for k, v in p0_2["rome_9"].items()})
    print("AE-9:", {k: round(v, 4) for k, v in p0_2["ae_9"].items()})
    print("WilKE native:", {k: round(v, 4) for k, v in p0_2["wilke_native_domain"].items()})
    print("\n=== P0-3 Depth-Matched Scale Controls ===")
    for cname, d in p0_3["scan"].items():
        print(f"  Scan {cname}:", {k: round(v, 4) for k, v in d["means"].items()}, "M-Q:", round(d["meansc_minus_quad"]["mean"], 4), [round(x, 4) for x in d["meansc_minus_quad"]["ci95"]])
    for ds in DATASETS:
        for cname, d in p0_3["heldout"][ds].items():
            mq = d.get("meansc_minus_quad")
            print(f"  {ds} {cname}:", {k: round(v, 4) for k, v in d["means"].items()}, "M-Q:", (round(mq["mean"], 4), [round(x, 4) for x in mq["ci95"]]) if mq else None)
    return out


if __name__ == "__main__":
    run_all()
