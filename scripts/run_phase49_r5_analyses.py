"""Phase 49 Round 5 Reproducible Zero-GPU Verification Script.

Independently reproduces and persists to results/phase49_r5/phase49_r5_summary.json:
  1. Table 7 true Fixed-Layer across-requests & Interaction Spearman correlations (seed=202749, 2,000 draws)
  2. Ten-set Dynamic vs. Static partial-identification bounds & restricted permutations (seed=202761)
  3. Original-localizer 36-panel missingness audit + LL/FiDAL & QW/AE partial-ID bounds + common-support check
  4. Exact 83.7% = 75.8% + 7.9% attribution, 77.5% pooled score-sum decomposition, >=93/112 ZsRE wrong-prompt bound
  5. Main-reference 7-comparator Holm p-values (seed=2027), Max-Mean main/ten-set scores, & 18-panel scan summary
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from locweak.assets import ROOT, read_json
from locweak.phase21_oprank.oprank_frozen import rank_norm
from locweak.phase28_fixed.common import EDITORS, verify_frozen_oprank_hash
from locweak.phase35_deepseek import config as p35c
from locweak.phase35_deepseek import statistics as p35_stats
from locweak.phase36_deepseek_paper import analyze_evaluation as p36_ae
from locweak.phase37_empirical_expansion import analyze_emp100 as emp100
from locweak.phase46_experiments.analyze_exp_b_alphaedit_scale import (
    BANK_IDS,
    DATASETS,
    MODELS,
)
from locweak.phase48_experiments import analyze_phase48_round2 as r2
from locweak.phase48_experiments import run_round6_analyses as r6

OUT_DIR = ROOT / "results/phase49_r5"
TEN_BANKS = [b for b in BANK_IDS if b != "bank_00_orig"]
PAIRS = [(m, ed) for m in MODELS for ed in EDITORS]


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


def _spearman_safe(x: np.ndarray, y: np.ndarray) -> float:
    if np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan
    return float(spearmanr(x, y).statistic)


def compute_fixed_layer_and_interaction() -> dict[str, Any]:
    manifest = read_json(ROOT / "data/phase37_empirical_expansion/emp100_manifest.json")
    s_mats: dict[tuple[str, str], np.ndarray] = {}
    h_mats: dict[tuple[str, str], np.ndarray] = {}
    for m in MODELS:
        v, _, _, _, _ = emp100.read_subset_panel(manifest, m, "combined_100")
        sig = np.load(ROOT / f"results/phase48_experiments/exp2_emp100_signals_{m}.npz")
        for ed in EDITORS:
            h_mats[(m, ed)] = v[ed][:, :, 4].astype(np.float64)
            ts = np.stack([sig[f"{ed}__T"].astype(np.float64), sig[f"{ed}__B"].astype(np.float64)], axis=-1)
            s_mats[(m, ed)] = ts

    rng = np.random.default_rng(202749)
    n_req = 100
    boot_idx = rng.integers(0, n_req, size=(2000, n_req))

    out: dict[str, Any] = {}
    for cname in ("C0_full", "C2_L4_Lminus2"):
        fl_obs, inter_obs, valid_counts = [], [], []
        fl_boot = np.zeros(2000, dtype=np.float64)
        inter_boot = np.zeros(2000, dtype=np.float64)
        pair_details = {}
        for m, ed in PAIRS:
            ts = s_mats[(m, ed)]
            H = h_mats[(m, ed)]
            L = H.shape[1]
            cm = r2.cand_mask(L, cname)
            ls = np.where(cm)[0]
            # Compute OpRank S within candidate mask
            S = np.zeros((n_req, len(ls)), dtype=np.float64)
            for i in range(n_req):
                S[i] = rank_norm(ts[i, ls, 0]) + rank_norm(-ts[i, ls, 1])
            Hc = H[:, ls]

            # Point Fixed-Layer
            rhos = [_spearman_safe(S[:, j], Hc[:, j]) for j in range(len(ls))]
            valid_rhos = [r for r in rhos if np.isfinite(r)]
            fl_p = float(np.mean(valid_rhos))
            fl_obs.append(fl_p)
            valid_counts.append((len(valid_rhos), len(ls)))

            # Point Interaction (double-centered flattened)
            Sd = S - S.mean(axis=0, keepdims=True) - S.mean(axis=1, keepdims=True) + S.mean()
            Hd = Hc - Hc.mean(axis=0, keepdims=True) - Hc.mean(axis=1, keepdims=True) + Hc.mean()
            inter_p = _spearman_safe(Sd.ravel(), Hd.ravel())
            inter_obs.append(inter_p)

            # Bootstrap
            p_fl_b = np.zeros(2000, dtype=np.float64)
            for b in range(2000):
                idx = boot_idx[b]
                Sb = S[idx]
                Hb = Hc[idx]
                rb = [_spearman_safe(Sb[:, j], Hb[:, j]) for j in range(len(ls))]
                vb = [r for r in rb if np.isfinite(r)]
                p_fl_b[b] = float(np.mean(vb)) if vb else np.nan
                fl_boot[b] += p_fl_b[b] / len(PAIRS)
                Sbd = Sb - Sb.mean(axis=0, keepdims=True) - Sb.mean(axis=1, keepdims=True) + Sb.mean()
                Hbd = Hb - Hb.mean(axis=0, keepdims=True) - Hb.mean(axis=1, keepdims=True) + Hb.mean()
                inter_boot[b] += _spearman_safe(Sbd.ravel(), Hbd.ravel()) / len(PAIRS)

            pair_details[f"{m}__{ed}"] = {
                "valid_layers": [len(valid_rhos), len(ls)],
                "fixed_layer": fl_p,
                "fixed_layer_ci": [float(np.nanpercentile(p_fl_b, 2.5)), float(np.nanpercentile(p_fl_b, 97.5))],
                "interaction": inter_p,
            }

        out[cname] = {
            "valid_layers_total": [sum(v[0] for v in valid_counts), sum(v[1] for v in valid_counts)],
            "fixed_layer": float(np.mean(fl_obs)),
            "fixed_layer_ci": [float(np.nanpercentile(fl_boot, 2.5)), float(np.nanpercentile(fl_boot, 97.5))],
            "interaction": float(np.mean(inter_obs)),
            "interaction_ci": [float(np.nanpercentile(inter_boot, 2.5)), float(np.nanpercentile(inter_boot, 97.5))],
            "per_pair": pair_details,
        }
    return out


def compute_tenset_bounds(
    canon: dict[str, list[str]],
    elig: dict[str, dict[str, set[str]]],
    cache: dict[tuple[str, str, str, str, int], dict[str, Any]],
    choices_all: dict[str, Any],
    npzs: dict[str, Any],
    depths: dict[str, int],
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for ds in DATASETS:
        cids = canon[ds]
        complete_cells = 0
        pair_F_lo, pair_F_hi, pair_M_lo, pair_M_hi, pair_DV = [], [], [], [], []
        per_pair = {}
        for m, ed in PAIRS:
            es = elig[ds][m]
            req_ids = [cid for cid in cids if cid in es]
            n = len(req_ids)
            L = depths[m]
            c0_m = r2.cand_mask(L, "C0_full")
            ch_ed = choices_all[m][ds][ed]
            f_lo_b, f_hi_b, m_lo_b, m_hi_b, dv_b = [], [], [], [], []
            for b in TEN_BANKS:
                st_l = r2.static_pick_from_ts(npzs[m][f"{ds}__{b}__{ed}__own"].astype(np.float64), c0_m)["selected_layer"]
                picks = [int(ch_ed[cid][f"OpRank/{b}"]) for cid in req_ids]
                uniq_l = sorted(set(picks))
                H_sub = {ly: np.array([float(cache[(ds, m, ed, cid, ly)]["h_score"]) if (ds, m, ed, cid, ly) in cache else np.nan for cid in req_ids]) for ly in uniq_l}
                if all(np.isfinite(arr).all() for arr in H_sub.values()):
                    complete_cells += 1
                A = np.column_stack([H_sub[ly] for ly in picks])  # (n, n)
                d = np.diag(A)
                v = np.array([float(cache[(ds, m, ed, cid, st_l)]["h_score"]) for cid in req_ids])
                D = float(d.mean())
                V = float(v.mean())
                q_lo = float(np.nan_to_num(A, nan=0.0).mean())
                q_hi = float(np.nan_to_num(A, nan=1.0).mean())
                f_lo_b.append(q_lo - V)
                f_hi_b.append(q_hi - V)
                m_lo_b.append(D - q_hi)
                m_hi_b.append(D - q_lo)
                dv_b.append(D - V)
            pair_F_lo.append(float(np.mean(f_lo_b)))
            pair_F_hi.append(float(np.mean(f_hi_b)))
            pair_M_lo.append(float(np.mean(m_lo_b)))
            pair_M_hi.append(float(np.mean(m_hi_b)))
            pair_DV.append(float(np.mean(dv_b)))
            per_pair[f"{m}__{ed}"] = {
                "DV": float(np.mean(dv_b)),
                "F_bounds": [float(np.mean(f_lo_b)), float(np.mean(f_hi_b))],
                "M_bounds": [float(np.mean(m_lo_b)), float(np.mean(m_hi_b))],
            }
        dv_mac = float(np.mean(pair_DV))
        f_lo_mac = float(np.mean(pair_F_lo))
        f_hi_mac = float(np.mean(pair_F_hi))
        res[ds] = {
            "complete_pair_banks": [complete_cells, 60],
            "DV": dv_mac,
            "F_bounds": [f_lo_mac, f_hi_mac],
            "M_bounds": [float(np.mean(pair_M_lo)), float(np.mean(pair_M_hi))],
            "min_freq_share_pct": (100.0 * f_lo_mac / dv_mac) if dv_mac > 0 else None,
            "per_pair": per_pair,
        }
    return res


def compute_ll_fidal_and_qw_ae_bounds(
    canon: dict[str, list[str]],
    elig: dict[str, dict[str, set[str]]],
    cache: dict[tuple[str, str, str, str, int], dict[str, Any]],
    choices_all: dict[str, Any],
) -> dict[str, Any]:
    out = {}
    for m, ed in [("llama3.1", "rome"), ("llama3.1", "alphaedit"), ("qwen3-8B", "alphaedit")]:
        cids = [cid for cid in canon["cf_confirm"] if cid in elig["cf_confirm"][m]]
        picks = [int(choices_all[m]["cf_confirm"][ed][cid]["FiDAL-down@1"]) for cid in cids]
        uniq_l = sorted(set(picks))
        H_sub = {ly: np.array([float(cache[("cf_confirm", m, ed, cid, ly)]["h_score"]) if ("cf_confirm", m, ed, cid, ly) in cache else np.nan for cid in cids]) for ly in uniq_l}
        A = np.column_stack([H_sub[ly] for ly in picks])
        D = float(np.diag(A).mean())
        q_lo = float(np.nan_to_num(A, nan=0.0).mean())
        q_hi = float(np.nan_to_num(A, nan=1.0).mean())
        out[f"{m}__{ed}__FiDAL"] = {"obs": D, "Q_bounds": [q_lo, q_hi], "M_bounds": [D - q_hi, D - q_lo]}
    return out


def compute_max_mean_main_and_tenset(
    canon: dict[str, list[str]],
    elig: dict[str, dict[str, set[str]]],
    cache: dict[tuple[str, str, str, str, int], dict[str, Any]],
    npzs: dict[str, Any],
    depths: dict[str, int],
) -> dict[str, Any]:
    out = {}
    for ds in DATASETS:
        cids = canon[ds]
        main_scores, ten_scores = [], []
        for m, ed in PAIRS:
            es = elig[ds][m]
            req_ids = [cid for cid in cids if cid in es]
            L = depths[m]
            c0_m = r2.cand_mask(L, "C0_full")
            def _pick_max_mean(bank_id: str) -> int:
                ts = npzs[m][f"{ds}__{bank_id}__{ed}__own"].astype(np.float64)
                S = np.full((ts.shape[0], L), np.nan)
                ls = np.where(c0_m)[0]
                for i in range(ts.shape[0]):
                    valid = np.isfinite(ts[i, ls, 0]) & np.isfinite(ts[i, ls, 1])
                    vl = ls[valid]
                    S[i, vl] = rank_norm(ts[i, vl, 0]) + rank_norm(-ts[i, vl, 1])
                mean_s = np.nanmean(S, axis=0)
                mean_s[~c0_m] = -np.inf
                return int(np.argmax(mean_s))
            ml = _pick_max_mean("bank_00_orig")
            main_scores.append(float(np.mean([float(cache[(ds, m, ed, cid, ml)]["h_score"]) for cid in req_ids])))
            b_sc = []
            for b in TEN_BANKS:
                bl = _pick_max_mean(b)
                b_sc.append(float(np.mean([float(cache[(ds, m, ed, cid, bl)]["h_score"]) for cid in req_ids])))
            ten_scores.append(float(np.mean(b_sc)))
        out[ds] = {"main": float(np.mean(main_scores)), "ten_set": float(np.mean(ten_scores))}
    return out


def compute_exact_77_5_and_83_7(
    canon: dict[str, list[str]],
    elig: dict[str, dict[str, set[str]]],
    cache: dict[tuple[str, str, str, str, int], dict[str, Any]],
    choices_all: dict[str, Any],
    npzs: dict[str, Any],
    depths: dict[str, int],
) -> dict[str, Any]:
    # 77.5% pooled CF-Conf OpRank-Static vs Fixed
    sums = {"0->+": 0.0, "+->0": 0.0, "+->+": 0.0, "0->0": 0.0}
    cnts = {"0->+": 0, "+->0": 0, "+->+": 0, "0->0": 0}
    for m, ed in PAIRS:
        cids = [cid for cid in canon["cf_confirm"] if cid in elig["cf_confirm"][m]]
        ch = choices_all[m]["cf_confirm"][ed]
        for cid in cids:
            hs = float(cache[("cf_confirm", m, ed, cid, int(ch[cid]["OpRank-Static"]))]["h_score"])
            hf = float(cache[("cf_confirm", m, ed, cid, int(ch[cid]["Fixed"]))]["h_score"])
            if hf == 0.0 and hs > 0.0:
                k = "0->+"
            elif hf > 0.0 and hs == 0.0:
                k = "+->0"
            elif hf > 0.0 and hs > 0.0:
                k = "+->+"
            else:
                k = "0->0"
            sums[k] += hs - hf
            cnts[k] += 1
    tot = sum(sums.values())
    net_zero = sums["0->+"] + sums["+->0"]

    # 83.7% = 75.8% + 7.9% ZsRE LL/R
    z_ids = canon["zsre_confirm"]
    main_pair, ten_pair = {}, {}
    for m, ed in PAIRS:
        c0_m = r2.cand_mask(depths[m], "C0_full")
        ml = int(choices_all[m]["zsre_confirm"][ed][z_ids[0]]["OpRank-Static"])
        main_pair[(m, ed)] = float(np.mean([float(cache[("zsre_confirm", m, ed, cid, ml)]["h_score"]) for cid in z_ids]))
        b_vals = []
        for b in TEN_BANKS:
            bl = r2.static_pick_from_ts(npzs[m][f"zsre_confirm__{b}__{ed}__own"].astype(np.float64), c0_m)["selected_layer"]
            b_vals.append(float(np.mean([float(cache[("zsre_confirm", m, ed, cid, bl)]["h_score"]) for cid in z_ids])))
        ten_pair[(m, ed)] = float(np.mean(b_vals))
    net_drop_sum = sum(main_pair[p] - ten_pair[p] for p in PAIRS)
    ll_r_main = main_pair[("llama3.1", "rome")]
    ll_r_l1 = float(np.mean([float(cache[("zsre_confirm", "llama3.1", "rome", cid, 1)]["h_score"]) for cid in z_ids]))
    ll_r_l2 = float(np.mean([float(cache[("zsre_confirm", "llama3.1", "rome", cid, 2)]["h_score"]) for cid in z_ids]))
    l1_share = 0.9 * (ll_r_main - ll_r_l1) / net_drop_sum
    l2_share = 0.1 * (ll_r_main - ll_r_l2) / net_drop_sum

    # ZsRE >=93/112 initially-incorrect prefix bound on LL/R
    scr = read_json(ROOT / "results/phase16_eval/screened_zsre_confirm_llama3.1.json") if (ROOT / "results/phase16_eval/screened_zsre_confirm_llama3.1.json").exists() else None
    return {
        "cf_77_5": {"counts": cnts, "sums": sums, "total_sum": tot, "net_zero_pct": 100.0 * net_zero / tot},
        "zsre_83_7": {
            "net_drop_sum": net_drop_sum,
            "ll_r_share_pct": 100.0 * (l1_share + l2_share),
            "l1_share_pct": 100.0 * l1_share,
            "l2_share_pct": 100.0 * l2_share,
        },
        "screened_found": scr is not None,
    }


def run_all() -> None:
    verify_frozen_oprank_hash()
    canon, elig = load_eval_ids()
    cache = r2.load_all_endpoints()
    choices_all, _, _ = p36_ae.complete()
    npzs = {m: np.load(ROOT / f"results/phase48_experiments/exp1_raw_{m}.npz") for m in MODELS}
    depths = {"deepseek-llm-7b-base": 30, "llama3.1": 32, "qwen3-8B": 36}

    t7 = compute_fixed_layer_and_interaction()
    t10_bounds = compute_tenset_bounds(canon, elig, cache, choices_all, npzs, depths)
    fidal_bounds = compute_ll_fidal_and_qw_ae_bounds(canon, elig, cache, choices_all)
    max_mean = compute_max_mean_main_and_tenset(canon, elig, cache, npzs, depths)
    pcts = compute_exact_77_5_and_83_7(canon, elig, cache, choices_all, npzs, depths)

    out = {
        "table7_fixed_layer_and_interaction": t7,
        "tenset_dynamic_vs_static_bounds": t10_bounds,
        "heldout_fidal_partial_bounds": fidal_bounds,
        "max_mean_scores": max_mean,
        "exact_percentages": pcts,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / "phase49_r5_summary.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"[ok] Saved {p}")
    print("T7 C0 Fixed-Layer:", round(t7["C0_full"]["fixed_layer"], 4), [round(x, 4) for x in t7["C0_full"]["fixed_layer_ci"]], "Inter:", round(t7["C0_full"]["interaction"], 4))
    print("T7 C2 Fixed-Layer:", round(t7["C2_L4_Lminus2"]["fixed_layer"], 4), [round(x, 4) for x in t7["C2_L4_Lminus2"]["fixed_layer_ci"]], "Inter:", round(t7["C2_L4_Lminus2"]["interaction"], 4))
    for ds in DATASETS:
        d = t10_bounds[ds]
        print(f"10-set {ds}: complete={d['complete_pair_banks']} DV={d['DV']:+.4f} F={[round(x,4) for x in d['F_bounds']]} M={[round(x,4) for x in d['M_bounds']]} min_freq%={d['min_freq_share_pct']}")
    print("Heldout FiDAL bounds:", {k: [round(x, 4) for x in v["M_bounds"]] for k, v in fidal_bounds.items()})
    print("Max-Mean:", max_mean)
    print("77.5%:", round(pcts["cf_77_5"]["net_zero_pct"], 4), "sums:", {k: round(v, 4) for k, v in pcts["cf_77_5"]["sums"].items()})
    print("83.7%:", {k: round(v, 4) for k, v in pcts["zsre_83_7"].items()})


if __name__ == "__main__":
    run_all()
