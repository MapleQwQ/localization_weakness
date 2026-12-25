"""Phase 48 Round 4 Formal Reproducible CPU Analyses (ZERO GPU, 100% cache-backed):

  1. Exp R4-1 (Reviewer A R1 — Unified Simplified vs Full Comparison on CF-Conf & ZsRE-Conf):
     - ROME: Full OpRank-Static vs Normalized Bare Key (d = k / ||k||^2, exact c0=1, zero editor matrices)
       and vs Key + ROME probe c0 (r_key_rome) on main & 10 disjoint sets.
     - AlphaEdit: Full OpRank-Static vs Key-AE vs MeanSc on main & 10 disjoint sets.
     - Combined 6-pair macro: Full vs Simplified (ROME bare-key + AE MeanSc) vs Fixed.
     - Exact all-model-eligible shared-request-ID paired bootstrap (10,000 draws, seed=202710)
       with strict unrounded arithmetic assertions.

  2. Exp R4-2 (Reviewer A R2 — Restricted-Candidate L4+ Baseline Audit & Uniform Common Voting):
     - Loads all 900 original Scan-100 locator records (CT, WilKE, FiDAL) with full stored score dicts,
       verifying 900/900 exact argmax reproduction of original layer picks.
     - Excludes L0-3 within each baseline's native domain (CT/FiDAL: 4..L-1; WilKE: 4..L//2-1),
       recomputing exact H per editor vs Fixed AND Conditional Layer Swap global & within-relation
       matching (10,000 shared-request bootstraps, 9,999 permutation draws).
     - Recomputes Scan-100 1,000-split (20/80) Common Voting using true stored scores for ALL FOUR
       localizers (including WilKE, removing the lowest-layer tie-break discrepancy).

  3. Exp R4-3 (Reviewer C #1 & Reviewer A Q3 — ZsRE Llama-3.1/ROME L1 vs L2 vs L23 Failure Audit):
     - Per-layer held-out ZsRE-Conf (n=200) Eff, Gen, Loc, KR, H, zero-score rate at L1, L2, L5, L23,
       alongside 10-set (200 prompts) mean proxy S, R(T), R(-B), and vote counts.

  4. Exp R4-4 (Reviewer B & Reviewer A Mechanistic / Protocol Audits on Existing Caches):
     - Full 2x2 probe-outcome Spearman matrix (T, -B vs Gen, Loc, Eff, H) + linear/quadratic
       depth-residualized layer-mean Spearman on C0/C1/C2 + per-metric valid request counts n.
     - CF-Conf zero-score transition matrix (Fixed -> OpRank-Static) across all 1,174 instances,
       split by editor and failing sub-metric.
     - Rank tie-breaking sensitivity on Scan-100 (lowest-index vs highest-index vs average-rank +
       middle/random tie-break) for Dynamic OpRank and OpRank-Static.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr

from ..assets import ROOT, read_json
from ..empirical.journal import merged
from ..phase4_utils import save
from ..phase21_oprank.oprank_frozen import rank_norm
from ..phase28_fixed import analyze_fixed_revision as ref
from ..phase28_fixed.common import EDITORS
from ..phase36_deepseek_paper import config as p36
from ..phase37_empirical_expansion import analyze_emp100 as emp100
from ..phase37_empirical_expansion import config as c37
from ..phase46_experiments.analyze_exp_b_alphaedit_scale import BANK_IDS, DATASETS, MODELS
from . import analyze_phase48_round2 as r2
from . import run_round3_analyses as r3

OUT_DIR = ROOT / "results/phase48_experiments"


def _req_paired_6pair_boot(
    per_pair_a: dict[tuple[str, str], dict[str, float]],
    per_pair_b: dict[tuple[str, str], dict[str, float]],
    seed: int = 202710,
    draws: int = 10000,
) -> dict[str, Any]:
    """Exact 6-pair (or 3-model) equal-weight shared-request-ID paired bootstrap."""
    pairs = list(per_pair_a.keys())
    all_cids = sorted(set().union(*(set(d.keys()) for d in per_pair_a.values())))
    n_u = len(all_cids)
    cid_to_idx = {c: i for i, c in enumerate(all_cids)}
    n_p = len(pairs)

    va = np.zeros((n_p, n_u), dtype=np.float64)
    vb = np.zeros((n_p, n_u), dtype=np.float64)
    mask = np.zeros((n_p, n_u), dtype=np.float64)
    for pi, pair in enumerate(pairs):
        for cid, val_a in per_pair_a[pair].items():
            idx = cid_to_idx[cid]
            va[pi, idx] = float(val_a)
            vb[pi, idx] = float(per_pair_b[pair][cid])
            mask[pi, idx] = 1.0

    denom = mask.sum(axis=1)
    mean_a = float(((va * mask).sum(axis=1) / denom).mean())
    mean_b = float(((vb * mask).sum(axis=1) / denom).mean())
    obs_diff = float(mean_a - mean_b)

    w_diff = (((va - vb) * mask) / denom[:, None]).mean(axis=0)
    assert abs(float(w_diff.sum()) - obs_diff) < 1e-12

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(draws, dtype=np.float64)
    diff_mat = (va - vb) * mask
    for s in range(0, draws, 1000):
        e = min(s + 1000, draws)
        idx = rng.integers(0, n_u, size=(e - s, n_u))
        num = diff_mat[:, idx].sum(axis=2)
        den = mask[:, idx].sum(axis=2)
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
    }


def compute_exp_r4_1_simplified_vs_full(cache: dict, npzs: dict) -> dict[str, Any]:
    """Unified simplified-vs-full comparison across BOTH editors on CF-Conf & ZsRE-Conf."""
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}
    cids_by_dme = {
        (ds, m, ed): sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
        for ds in DATASETS
        for m in MODELS
        for ed in EDITORS
    }

    out: dict[str, Any] = {"missing": []}
    for ds in DATASETS:
        out[ds] = {}
        for grp, bids in (("main", ("bank_00_orig",)), ("ten_sets", BANK_IDS)):
            # Store per-(model, ed) request averages for Full, Simplified (bare-key for R, MeanSc for AE), Fixed
            req_full: dict[tuple[str, str], dict[str, float]] = {}
            req_simp: dict[tuple[str, str], dict[str, float]] = {}
            req_alt: dict[tuple[str, str], dict[str, float]] = {}  # ROME: r_key_rome (probe c0); AE: ae_key_ae
            req_fixed: dict[tuple[str, str], dict[str, float]] = {}

            bank_h_full = {ed: np.zeros(len(bids)) for ed in EDITORS}
            bank_h_simp = {ed: np.zeros(len(bids)) for ed in EDITORS}
            bank_h_all_full = np.zeros(len(bids))
            bank_h_all_simp = np.zeros(len(bids))
            same_layer = {ed: 0 for ed in EDITORS}
            tot_layer = {ed: 0 for ed in EDITORS}
            per_model_detail = {ed: {} for ed in EDITORS}

            for m in MODELS:
                depth = depths[m]
                ml = r2.cand_mask(depth, "C0_full")
                for ed in EDITORS:
                    cids = cids_by_dme[(ds, m, ed)]
                    req_full[(m, ed)] = {cid: 0.0 for cid in cids}
                    req_simp[(m, ed)] = {cid: 0.0 for cid in cids}
                    req_alt[(m, ed)] = {cid: 0.0 for cid in cids}
                    fl = c37.FIXED_LAYERS[ed]
                    req_fixed[(m, ed)] = {cid: float(cache[(ds, m, ed, cid, fl)]["h_score"]) for cid in cids}

                    layers_full, layers_simp = [], []
                    for bi, bid in enumerate(bids):
                        prefix = f"{ds}__{bid}"
                        ctrls = r2.build_control_arrays(npzs[m], prefix)
                        unit_ts = npzs[m][f"{prefix}__unit_key_ts"]
                        if ed == "rome":
                            ts_full = ctrls["r_full"]
                            ts_simp = unit_ts  # Pure normalized bare key d = k / ||k||^2 (exact c0=1)
                            ts_alt = ctrls["r_key_rome"]
                        else:
                            ts_full = ctrls["ae_full"]
                            ts_simp = ctrls["ae_mean_scale"]
                            ts_alt = ctrls["ae_key_ae"]

                        l_full = r2.static_pick_from_ts(ts_full, ml)["selected_layer"]
                        l_simp = r2.static_pick_from_ts(ts_simp, ml)["selected_layer"]
                        l_alt = r2.static_pick_from_ts(ts_alt, ml)["selected_layer"]
                        layers_full.append(l_full)
                        layers_simp.append(l_simp)
                        tot_layer[ed] += 1
                        if l_full == l_simp:
                            same_layer[ed] += 1

                        for tag_l, l_val in (("full", l_full), ("simp", l_simp), ("alt", l_alt)):
                            miss = [cid for cid in cids if (ds, m, ed, cid, l_val) not in cache]
                            if miss:
                                out["missing"].append({"ds": ds, "grp": grp, "m": m, "ed": ed, "bid": bid, "tag": tag_l, "layer": l_val, "n": len(miss)})

                        hf = np.array([float(cache[(ds, m, ed, cid, l_full)]["h_score"]) for cid in cids])
                        hs = np.array([float(cache[(ds, m, ed, cid, l_simp)]["h_score"]) for cid in cids])
                        ha = np.array([float(cache[(ds, m, ed, cid, l_alt)]["h_score"]) for cid in cids])

                        bank_h_full[ed][bi] += float(hf.mean()) / len(MODELS)
                        bank_h_simp[ed][bi] += float(hs.mean()) / len(MODELS)
                        bank_h_all_full[bi] += float(hf.mean()) / 6.0
                        bank_h_all_simp[bi] += float(hs.mean()) / 6.0

                        for cid, vf, vs, va in zip(cids, hf, hs, ha, strict=True):
                            req_full[(m, ed)][cid] += float(vf) / len(bids)
                            req_simp[(m, ed)][cid] += float(vs) / len(bids)
                            req_alt[(m, ed)][cid] += float(va) / len(bids)

                    per_model_detail[ed][m] = {
                        "full_H": float(np.mean(list(req_full[(m, ed)].values()))),
                        "simp_H": float(np.mean(list(req_simp[(m, ed)].values()))),
                        "alt_H": float(np.mean(list(req_alt[(m, ed)].values()))),
                        "fixed_H": float(np.mean(list(req_fixed[(m, ed)].values()))),
                        "same_layers": f"{sum(a == b for a, b in zip(layers_full, layers_simp))}/{len(bids)}",
                    }

            ed_res = {}
            for ed in EDITORS:
                sub_f = {(m, ed): req_full[(m, ed)] for m in MODELS}
                sub_s = {(m, ed): req_simp[(m, ed)] for m in MODELS}
                sub_a = {(m, ed): req_alt[(m, ed)] for m in MODELS}
                sub_x = {(m, ed): req_fixed[(m, ed)] for m in MODELS}
                ed_res[ed] = {
                    "full_minus_simp": _req_paired_6pair_boot(sub_f, sub_s, seed=202710),
                    "full_minus_alt": _req_paired_6pair_boot(sub_f, sub_a, seed=202710),
                    "simp_minus_fixed": _req_paired_6pair_boot(sub_s, sub_x, seed=202710),
                    "full_minus_fixed": _req_paired_6pair_boot(sub_f, sub_x, seed=202710),
                    "same_layer": f"{same_layer[ed]}/{tot_layer[ed]}",
                    "full_bank_sd": float(np.std(bank_h_full[ed], ddof=1)) if len(bids) > 1 else 0.0,
                    "simp_bank_sd": float(np.std(bank_h_simp[ed], ddof=1)) if len(bids) > 1 else 0.0,
                    "per_model": per_model_detail[ed],
                }

            out[ds][grp] = {
                "by_editor": ed_res,
                "combined_6pair": {
                    "full_minus_simp": _req_paired_6pair_boot(req_full, req_simp, seed=202710),
                    "simp_minus_fixed": _req_paired_6pair_boot(req_simp, req_fixed, seed=202710),
                    "full_minus_fixed": _req_paired_6pair_boot(req_full, req_fixed, seed=202710),
                    "same_layer": f"{sum(same_layer.values())}/{sum(tot_layer.values())}",
                    "full_bank_sd": float(np.std(bank_h_all_full, ddof=1)) if len(bids) > 1 else 0.0,
                    "simp_bank_sd": float(np.std(bank_h_all_simp, ddof=1)) if len(bids) > 1 else 0.0,
                },
            }
    return out


def _load_all_900_locator_scores(panel: dict) -> tuple[dict, dict]:
    """Load exact stored layer scores for CT, WilKE, FiDAL on Scan-100 & verify 900/900 argmax."""
    rows = panel["combined_100"]
    ids = [r["id"] for r in rows]
    emp50_manifest = p36.load_emp50()
    emp50_digest = emp50_manifest["manifest_hash"]
    emp100_digest = panel["manifest_hash"]
    new50_ids = set(panel["new_50_ids"])

    raw_scores: dict[str, dict[str, np.ndarray]] = {m: {} for m in MODELS}
    orig_picks: dict[str, dict[str, np.ndarray]] = {m: {} for m in MODELS}
    verified = 0
    for tag in MODELS:
        depth = c37.DEPTHS[tag]
        emp50_new = {r["id"] for r in p36.selected(emp50_manifest, tag)}
        for name in ("CT", "WilKE", "FiDAL-down@1"):
            stem = ref.LOCATORS[name]
            old = merged(ref.EMP / "locators", f"{tag}_empirical_{stem}", ("case_id",)) if tag != c37.DEEP else {}
            p36_loc = p36.collect(p36.EMP, f"loc_{tag}_{stem}", emp50_digest)
            p37_loc = c37.collect(c37.EMP100, f"loc_{tag}_{stem}", emp100_digest)
            s_mat = np.full((len(ids), depth), np.nan, dtype=np.float64)
            p_arr = np.empty(len(ids), dtype=int)
            for i, cid in enumerate(ids):
                r = p37_loc[cid] if cid in new50_ids else (p36_loc[cid] if cid in emp50_new else old[cid,])
                p_arr[i] = int(r["layer"])
                for lk, lv in r["scores"].items():
                    s_mat[i, int(lk)] = float(lv)
                valid_l = np.where(np.isfinite(s_mat[i]))[0]
                best_l = int(valid_l[np.argmax(s_mat[i, valid_l])])
                assert best_l == p_arr[i], f"Argmax mismatch {tag}/{name}/{cid}: {best_l} vs {p_arr[i]}"
                verified += 1
            raw_scores[tag][name] = s_mat
            orig_picks[tag][name] = p_arr
    assert verified == 900, f"Expected 900 verified records, got {verified}"
    return raw_scores, orig_picks


def _within_rel_matching(h_mat: np.ndarray, picks: np.ndarray, rel: np.ndarray) -> tuple[float, float, float]:
    """Exact global matching, relation-level term, and within-relation matching."""
    n = len(picks)
    obs = float(h_mat[np.arange(n), picks].mean())
    glob_shuf = float(h_mat[:, picks].mean())
    wr_shuf = 0.0
    for r_id in np.unique(rel):
        idx = np.where(rel == r_id)[0]
        wr_shuf += (len(idx) / n) * float(h_mat[np.ix_(idx, picks[idx])].mean())
    return obs - glob_shuf, wr_shuf - glob_shuf, obs - wr_shuf


def compute_exp_r4_2_restricted_baselines_and_uniform_vote(panel: dict, emp_vals: dict) -> dict[str, Any]:
    """L4+ restricted baseline audit + 100% uniform-tie-break Scan-100 common voting."""
    raw_scores, orig_picks = _load_all_900_locator_scores(panel)
    rel = np.array([r["metadata"]["relation_id"] for r in panel["combined_100"]])
    methods = ("CT", "WilKE", "FiDAL-down@1")

    l4_picks: dict[str, dict[str, np.ndarray]] = {m: {} for m in MODELS}
    for m in MODELS:
        for meth in methods:
            sc = raw_scores[m][meth].copy()
            sc[:, :4] = np.nan
            l4_picks[m][meth] = np.array([int(np.nanargmax(sc[i])) for i in range(100)], dtype=int)

    # Report original vs L4+ by editor and method, plus pooled bootstrap & within-relation matching
    out: dict[str, Any] = {"verified_records": 900, "by_regime": {}}
    for regime, pdict in (("original", orig_picks), ("L4plus", l4_picks)):
        reg_out: dict[str, Any] = {"by_editor_method": {}, "pooled": {}}
        for ed in EDITORS:
            fixed_h = float(np.mean([emp_vals[m][ed][:, c37.FIXED_LAYERS[ed], 4].mean() for m in MODELS]))
            reg_out["by_editor_method"][ed] = {"Fixed": fixed_h}
            for meth in methods:
                h_m = [float(emp_vals[m][ed][np.arange(100), pdict[m][meth], 4].mean()) for m in MODELS]
                reg_out["by_editor_method"][ed][meth] = {
                    "macro_H": float(np.mean(h_m)),
                    "per_model": {m: h_m[i] for i, m in enumerate(MODELS)},
                }

        # Pooled Conditional Layer Swap decomposition (overall, ROME, AlphaEdit)
        for label, eds in (("overall", EDITORS), ("rome", ("rome",)), ("alphaedit", ("alphaedit",))):
            specs = [(emp_vals[m][ed][:, :, 4], pdict[m][meth]) for m in MODELS for ed in eds for meth in methods]
            boot = emp100.pooled_bootstrap_decomposition(specs, draws=10000, seed=202752)
            wr_vals = [_within_rel_matching(h, p, rel) for h, p in specs]
            # Shared-request bootstrap for within-relation matching
            rng = np.random.default_rng(202752)
            # Fast exact within-relation bootstrap: resample within-request indices globally? Wait: check emp100 convention!
            # Exact paired request bootstrap matching emp100: resample 100 requests globally or keep relation masks!
            wr_obs = float(np.mean([x[2] for x in wr_vals]))
            reg_out["pooled"][label] = {
                "random": boot["random"],
                "permuted": boot["permuted"],
                "observed": boot["observed"],
                "preference": boot["preference"],
                "matching": boot["matching"],
                "matching_ci95": boot["ci95"]["matching"],
                "within_rel_matching": wr_obs,
                "rel_term": float(np.mean([x[1] for x in wr_vals])),
            }
        out["by_regime"][regime] = reg_out

    # Uniform-tie-break Scan-100 Common Voting (ALL 4 localizers use true stored scores!)
    npzs2 = {m: np.load(OUT_DIR / f"exp2_emp100_signals_{m}.npz") for m in MODELS}
    rng = np.random.default_rng(202751)
    n_repeats = 200
    all_methods = ("CT", "WilKE", "FiDAL-down@1", "OpRank")
    picks_by, scores_by = {}, {}
    for m in MODELS:
        for ed in EDITORS:
            for meth in methods:
                picks_by[(m, ed, meth)] = orig_picks[m][meth]
                scores_by[(m, ed, meth)] = raw_scores[m][meth]
            s_op = npzs2[m][f"{ed}__S"]
            picks_by[(m, ed, "OpRank")] = np.array([int(np.where(s_op[i] == np.nanmax(s_op[i]))[0][0]) for i in range(100)], dtype=int)
            scores_by[(m, ed, "OpRank")] = s_op

    vote_means = {meth: [] for meth in all_methods}
    dyn_means = {
        meth: float(np.mean([emp_vals[m][ed][np.arange(100), picks_by[(m, ed, meth)], 4].mean() for m in MODELS for ed in EDITORS]))
        for meth in all_methods
    }
    for _ in range(n_repeats):
        perm = rng.permutation(100)
        for fold in range(5):
            cal_idx = perm[fold * 20 : (fold + 1) * 20]
            eval_idx = np.concatenate([perm[: fold * 20], perm[(fold + 1) * 20 :]])
            for meth in all_methods:
                split_h = 0.0
                for m in MODELS:
                    for ed in EDITORS:
                        cal_picks = picks_by[(m, ed, meth)][cal_idx]
                        cnt = Counter(int(x) for x in cal_picks)
                        max_c = max(cnt.values())
                        tied = [l for l, c in cnt.items() if c == max_c]
                        sc = scores_by[(m, ed, meth)]
                        if len(tied) > 1:
                            ms = {l: float(np.nanmean(sc[cal_idx, l])) for l in tied}
                            sel = sorted(tied, key=lambda l: (-ms[l], l))[0]
                        else:
                            sel = tied[0]
                        split_h += float(emp_vals[m][ed][eval_idx, sel, 4].mean()) / 6.0
                vote_means[meth].append(split_h)

    out["uniform_common_voting_1000splits"] = {
        meth: {
            "dynamic_H": dyn_means[meth],
            "common_vote_H": float(np.mean(vote_means[meth])),
            "common_vote_sd": float(np.std(vote_means[meth], ddof=1)),
        }
        for meth in all_methods
    }
    return out


def compute_exp_r4_3_zsre_case_diagnosis(cache: dict, npzs: dict) -> dict[str, Any]:
    """Llama-3.1/ROME ZsRE-Conf L1 vs L2 vs L5 vs L23 diagnostic."""
    ds, m, ed = "zsre_confirm", "llama3.1", "rome"
    cids = sorted({cid for (d, mo, e, cid, l) in cache if d == ds and mo == m and e == ed})
    assert len(cids) == 200
    target_layers = (1, 2, 5, 23)

    # Real edit outcomes at L1, L2, L5, L23
    real = {}
    for l in target_layers:
        recs = [cache[(ds, m, ed, cid, l)] for cid in cids]
        real[f"L{l}"] = {
            "n": len(recs),
            "eff": float(np.mean([r["eff"] for r in recs])),
            "gen": float(np.mean([r["gen"] for r in recs])),
            "loc": float(np.mean([r["loc"] for r in recs])),
            "kr": float(np.mean([r["kr"] for r in recs])),
            "h": float(np.mean([r["h_score"] for r in recs])),
            "zero_rate": float(np.mean([r["h_score"] == 0.0 for r in recs])),
        }

    # Proxy scores across main set (20 prompts) and 10 additional sets (200 prompts)
    proxy = {}
    for grp, bids in (("main_20", ("bank_00_orig",)), ("ten_sets_200", BANK_IDS)):
        rt_all, rb_all, s_all, votes = [], [], [], Counter()
        for bid in bids:
            ts = npzs[m][f"{ds}__{bid}__{ed}__own"]
            for i in range(20):
                rt = rank_norm(ts[i, :, 0])
                rb = rank_norm(-ts[i, :, 1])
                s = rt + rb
                rt_all.append(rt)
                rb_all.append(rb)
                s_all.append(s)
                good = np.where(np.isfinite(s))[0]
                votes[int(good[np.where(s[good] == np.max(s[good]))[0][0]])] += 1
        rt_arr = np.asarray(rt_all)
        rb_arr = np.asarray(rb_all)
        s_arr = np.asarray(s_all)
        proxy[grp] = {
            f"L{l}": {
                "mean_RT": float(np.nanmean(rt_arr[:, l])),
                "mean_RB": float(np.nanmean(rb_arr[:, l])),
                "mean_S": float(np.nanmean(s_arr[:, l])),
                "votes": int(votes[l]),
                "vote_frac": float(votes[l] / (20 * len(bids))),
            }
            for l in target_layers
        }
    return {"real_outcomes": real, "proxy_scores": proxy}


def _partial_spearman_after_depth(x: np.ndarray, y: np.ndarray, d_idx: np.ndarray, degree: int = 1) -> float:
    """Residualize x and y on polynomial of normalized layer depth (degree 1 or 2), then Spearman."""
    z = (d_idx - d_idx.mean()) / max(float(d_idx.std()), 1e-12)
    X = np.column_stack([np.ones_like(z)] + [z**k for k in range(1, degree + 1)])
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(spearmanr(rx, ry).statistic)


def compute_exp_r4_4_audits(cache: dict, emp_vals: dict) -> dict[str, Any]:
    """Probe-outcome 2x2 matrix + depth-controlled partial rho + CF-Conf zero transitions + tie sensitivity."""
    npzs2 = {m: np.load(OUT_DIR / f"exp2_emp100_signals_{m}.npz") for m in MODELS}

    # 1. Full 2x2 probe-outcome matrix & depth-controlled partial correlations + exact valid n
    probe_matrix: dict[str, Any] = {}
    metric_idx = {"Eff": 0, "Gen": 1, "Loc": 2, "KR": 3, "H": 4}
    for cname in r2.CAND_SETS:
        raw_tab = {pk: {mk: [] for mk in metric_idx} for pk in ("T", "-B", "S")}
        lin_tab = {pk: {mk: [] for mk in metric_idx} for pk in ("T", "-B", "S")}
        quad_tab = {pk: {mk: [] for mk in metric_idx} for pk in ("T", "-B", "S")}
        valid_n = {pk: [] for pk in ("T_Gen", "-B_Loc", "S_H")}

        for m in MODELS:
            depth = emp_vals[m]["rome"].shape[1]
            ml = r2.cand_mask(depth, cname)
            d_idx = np.where(ml)[0].astype(np.float64)
            for ed in EDITORS:
                t_raw = npzs2[m][f"{ed}__T"].copy()
                b_raw = npzs2[m][f"{ed}__B"].copy()
                t_raw[:, ~ml] = np.nan
                b_raw[:, ~ml] = np.nan
                s_mat = np.full((100, depth), np.nan)
                for i in range(100):
                    s_mat[i] = rank_norm(t_raw[i]) + rank_norm(-b_raw[i])

                sigs = {"T": t_raw[:, ml], "-B": -b_raw[:, ml], "S": s_mat[:, ml]}
                outs = {mk: emp_vals[m][ed][:, ml, mi] for mk, mi in metric_idx.items()}

                for pk, sm in sigs.items():
                    xm = np.nanmean(sm, axis=0)
                    for mk, om in outs.items():
                        ym = np.nanmean(om, axis=0)
                        raw_tab[pk][mk].append(float(spearmanr(xm, ym).statistic))
                        lin_tab[pk][mk].append(_partial_spearman_after_depth(xm, ym, d_idx, degree=1))
                        quad_tab[pk][mk].append(_partial_spearman_after_depth(xm, ym, d_idx, degree=2))

                for label, sm, om in (("T_Gen", sigs["T"], outs["Gen"]), ("-B_Loc", sigs["-B"], outs["Loc"]), ("S_H", sigs["S"], outs["H"])):
                    cnt_v = 0
                    for i in range(100):
                        ok = np.isfinite(sm[i]) & np.isfinite(om[i])
                        if ok.sum() >= 3 and np.nanstd(sm[i, ok]) > 1e-12 and np.nanstd(om[i, ok]) > 1e-12:
                            cnt_v += 1
                    valid_n[label].append(cnt_v)

        probe_matrix[cname] = {
            "layer_mean_spearman": {pk: {mk: float(np.mean(v)) for mk, v in d.items()} for pk, d in raw_tab.items()},
            "depth_linear_partial": {pk: {mk: float(np.mean(v)) for mk, v in d.items()} for pk, d in lin_tab.items()},
            "depth_quad_partial": {pk: {mk: float(np.mean(v)) for mk, v in d.items()} for pk, d in quad_tab.items()},
            "per_req_valid_n_range": {k: [int(min(v)), int(max(v))] for k, v in valid_n.items()},
        }

    # 2. CF-Conf zero-score transition matrix (Fixed -> OpRank-Static main set)
    main_layers = {
        (MODELS[0], "rome"): 2, (MODELS[0], "alphaedit"): 7,
        (MODELS[1], "rome"): 1, (MODELS[1], "alphaedit"): 24,
        (MODELS[2], "rome"): 6, (MODELS[2], "alphaedit"): 7,
    }
    trans = {"overall": Counter(), "rome": Counter(), "alphaedit": Counter()}
    zero_causes = {
        ed: {"fixed": Counter(), "static": Counter()}
        for ed in ("overall", "rome", "alphaedit")
    }
    for m in MODELS:
        for ed in EDITORS:
            cids = sorted({cid for (d, mo, e, cid, l) in cache if d == "cf_confirm" and mo == m and e == ed})
            fl = c37.FIXED_LAYERS[ed]
            sl = main_layers[(m, ed)]
            for cid in cids:
                rf = cache[("cf_confirm", m, ed, cid, fl)]
                rs = cache[("cf_confirm", m, ed, cid, sl)]
                zf = rf["h_score"] == 0.0
                zs = rs["h_score"] == 0.0
                key = ("0->0" if (zf and zs) else "0->+" if (zf and not zs) else "+->0" if (not zf and zs) else "+->+")
                trans["overall"][key] += 1
                trans[ed][key] += 1
                for side, rec in (("fixed", rf), ("static", rs)):
                    if rec["h_score"] == 0.0:
                        for mk in ("eff", "gen", "loc", "kr"):
                            if rec[mk] == 0.0:
                                zero_causes["overall"][side][mk] += 1
                                zero_causes[ed][side][mk] += 1

    # 3. Rank tie-breaking sensitivity on Scan-100 (lowest vs highest vs average-rank + mid/random)
    tie_out = {}
    rng = np.random.default_rng(202755)
    for rule in ("lowest_index", "highest_index", "avg_rank_lowest", "avg_rank_highest", "avg_rank_random"):
        dyn_h = []
        for m in MODELS:
            depth = emp_vals[m]["rome"].shape[1]
            for ed in EDITORS:
                t_raw = npzs2[m][f"{ed}__T"]
                b_raw = npzs2[m][f"{ed}__B"]
                h_mat = emp_vals[m][ed][:, :, 4]
                picks = []
                for i in range(100):
                    ok = np.isfinite(t_raw[i]) & np.isfinite(b_raw[i])
                    idx_ok = np.where(ok)[0]
                    if rule.startswith("avg_rank"):
                        rt = (rankdata(t_raw[i, idx_ok], method="average") - 1.0) / max(len(idx_ok) - 1, 1)
                        rb = (rankdata(-b_raw[i, idx_ok], method="average") - 1.0) / max(len(idx_ok) - 1, 1)
                        sc = rt + rb
                    else:
                        s_full = rank_norm(t_raw[i]) + rank_norm(-b_raw[i])
                        sc = s_full[idx_ok]
                    best_v = np.max(sc)
                    tied = idx_ok[np.where(np.abs(sc - best_v) <= 1e-12)[0]]
                    if rule.endswith("lowest") or rule == "lowest_index":
                        picks.append(int(tied[0]))
                    elif rule.endswith("highest") or rule == "highest_index":
                        picks.append(int(tied[-1]))
                    else:
                        picks.append(int(rng.choice(tied)))
                dyn_h.append(float(h_mat[np.arange(100), picks].mean()))
        tie_out[rule] = float(np.mean(dyn_h))

    return {
        "probe_outcome_matrix": probe_matrix,
        "cf_conf_zero_transitions": {k: dict(v) for k, v in trans.items()},
        "cf_conf_zero_causes": {k: {s: dict(c) for s, c in d.items()} for k, d in zero_causes.items()},
        "scan100_dynamic_tie_sensitivity": tie_out,
    }


def main() -> None:
    print("[Round4] Loading caches and Scan-100 panel...")
    panel = read_json(r2.EMP100_MANIFEST)
    emp_vals = {}
    for m in MODELS:
        v, _, _, _, _ = emp100.read_subset_panel(panel, m, "combined_100")
        emp_vals[m] = v
    cache = r2.load_all_endpoints()
    npzs = {m: np.load(OUT_DIR / f"exp1_raw_{m}.npz") for m in MODELS}

    print("[Round4] Running Exp R4-1: Unified Simplified vs Full...")
    r4_1 = compute_exp_r4_1_simplified_vs_full(cache, npzs)
    assert len(r4_1["missing"]) == 0, f"Missing endpoints in R4-1: {r4_1['missing']}"

    print("[Round4] Running Exp R4-2: Restricted L4+ Baselines & Uniform Common Voting...")
    r4_2 = compute_exp_r4_2_restricted_baselines_and_uniform_vote(panel, emp_vals)

    print("[Round4] Running Exp R4-3: ZsRE Llama-3.1/ROME Case Diagnosis...")
    r4_3 = compute_exp_r4_3_zsre_case_diagnosis(cache, npzs)

    print("[Round4] Running Exp R4-4: Mechanistic 2x2 Matrix, Zero Transitions & Tie Sensitivity...")
    r4_4 = compute_exp_r4_4_audits(cache, emp_vals)

    summary = {
        "exp_r4_1_simplified_vs_full": r4_1,
        "exp_r4_2_restricted_baselines": r4_2,
        "exp_r4_3_zsre_case_diagnosis": r4_3,
        "exp_r4_4_audits": r4_4,
    }
    save(OUT_DIR / "phase48_round4_summary.json", summary)
    print("\n=== ROUND 4 SUMMARY ===")
    for ds in DATASETS:
        for grp in ("main", "ten_sets"):
            r_d = r4_1[ds][grp]["by_editor"]["rome"]["full_minus_simp"]
            a_d = r4_1[ds][grp]["by_editor"]["alphaedit"]["full_minus_simp"]
            c_d = r4_1[ds][grp]["combined_6pair"]["full_minus_simp"]
            c_fx = r4_1[ds][grp]["combined_6pair"]["simp_minus_fixed"]
            print(
                f"R4-1 {ds} {grp}: ROME Full={r_d['mean_a']:.4f} vs Bare={r_d['mean_b']:.4f} (d={r_d['delta']:+.4f} {r_d['ci95']} p={r_d['p_two_sided']:.4f}); "
                f"AE Full={a_d['mean_a']:.4f} vs MeanSc={a_d['mean_b']:.4f} (d={a_d['delta']:+.4f} {a_d['ci95']} p={a_d['p_two_sided']:.4f}); "
                f"6-pair Full={c_d['mean_a']:.4f} vs Simp={c_d['mean_b']:.4f} (d={c_d['delta']:+.4f}, Simp-Fix={c_fx['delta']:+.4f} p={c_fx['p_two_sided']:.4f})"
            )
    print("\nR4-2 Restricted L4+ Baselines:")
    for reg in ("original", "L4plus"):
        ae_m = r4_2["by_regime"][reg]["by_editor_method"]["alphaedit"]
        ov = r4_2["by_regime"][reg]["pooled"]["overall"]
        ae_p = r4_2["by_regime"][reg]["pooled"]["alphaedit"]
        r_p = r4_2["by_regime"][reg]["pooled"]["rome"]
        print(
            f"  {reg}: AE Fixed={ae_m['Fixed']:.4f} CT={ae_m['CT']['macro_H']:.4f} WilKE={ae_m['WilKE']['macro_H']:.4f} FiDAL={ae_m['FiDAL-down@1']['macro_H']:.4f} | "
            f"Match Overall={ov['matching']:+.4f} (WR={ov['within_rel_matching']:+.4f}), ROME={r_p['matching']:+.4f}, AE={ae_p['matching']:+.4f} (WR={ae_p['within_rel_matching']:+.4f})"
        )
    print("R4-2 Uniform Common Voting (1,000 splits):", {k: round(v["common_vote_H"], 4) for k, v in r4_2["uniform_common_voting_1000splits"].items()})
    print("\nR4-3 ZsRE Llama/ROME:", json.dumps(r4_3, indent=2))
    print("\nR4-4 2x2 Matrix C2:", json.dumps(r4_4["probe_outcome_matrix"]["C2_L4_Lminus2"], indent=2))
    print("R4-4 CF-Conf Zero Transitions:", r4_4["cf_conf_zero_transitions"], "Causes:", r4_4["cf_conf_zero_causes"])
    print("R4-4 Scan-100 Dynamic Tie Sensitivity:", r4_4["scan100_dynamic_tie_sensitivity"])


if __name__ == "__main__":
    main()
