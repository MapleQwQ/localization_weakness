"""Phase 50 Round 4 — Complete Machine-Verifiable Analysis Bundle.

Generates results/phase50_gpu/r4/analysis/phase50_r4_closure.json containing:
  1. CF-Conf Full 200-Subject (587 Eligible Model-Request Evaluations) Transfer Loss:
     string-sorted 200 shared case_ids, 10,000 joint paired bootstraps (seed 4904),
     dropping DS's 13 ineligible IDs and renormalizing per draw.
  2. CF-64 Common Held-Out Subjects Full Same-Lambda Closure (A10, T10, A1, T1,
     Gap10, Gap1, Delta64 = Gap10 - Gap1, Delta64 - 0.5*Gap10, G = T1 - T10,
     all sub-metrics Eff/Gen/Loc/KR, 10,000 shared-64-ID joint paired bootstraps, seed 4904).
  3. Scan-100 LORO Fixed-Fold Exact Ratios (Delta/Gap10 = 74.4% [54.7%, 93.5%],
     G/Gap10 = 95.7% [77.3%, 117.5%], L0-3 signed fold share = 96.695%), plus
     Llama-3.1 direct L0 (3 folds, 28 reqs) vs L3 (7 folds, 72 reqs) same-lambda breakdown.
  4. ZsRE 400-Prompt Decoded Audit: stratified prefix retention by base correctness
     (27 base-correct vs 373 base-incorrect), single-component counterfactual swaps
     on H (Loc-only, Gen-only, Loc+Gen), and 25-request correct-only Loc sensitivity.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..assets import ROOT
from ..phase35_deepseek import config as p35c
from ..phase37_empirical_expansion.analyze_emp100 import METRICS, read_subset_panel
from .plan_and_load import AE, DS, LL, QW, R, r2, records, require
from .run_r2_native_loro import build_loro_plan
from .run_r3_closure import CF_DIR as R3_CF_DIR
from .run_r3_closure import SCAN_BEST_PAIR, SCAN_DIR as R3_SCAN_DIR, frozen_cf64_ids, load_r2_lam1_keys
from .run_r4_cf64_a1 import CF_A1_DIR, GATE_DIR, R4_OUT, SHARD_SPEC, recompute_h

MODELS = (DS, LL, QW)
OUT_JSON = R4_OUT / "analysis/phase50_r4_closure.json"


def pct(arr: np.ndarray, est: float) -> dict:
    return {"estimate": float(est), "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]}


def analyze_cf_full_587(cache: dict) -> dict:
    """Exact string-sorted 200-ID shared joint paired bootstrap (seed 4904, 10,000 draws)."""
    all_ids = sorted({str(k[3]) for k in cache if k[0] == "cf_confirm" and k[1] == LL and k[2] == AE and k[4] == 16})
    require(len(all_ids) == 200, f"Expected 200 CF-Conf IDs, got {len(all_ids)}")
    ds_valid = {str(r["case_id"]) for r in p35c.valid_rows(p35c.load_manifest(), "cf_confirm")}
    require(len(ds_valid) == 187, f"Expected 187 valid DS CF-Conf IDs, got {len(ds_valid)}")

    rng = np.random.default_rng(4904)
    idx = rng.integers(0, len(all_ids), size=(10000, len(all_ids)))

    out = {"n_unique_subjects": 200, "n_model_request_evals": 587, "sort_order": "lexicographic_case_id", "seed": 4904, "models": {}}
    macro_boots = []
    macro_own, macro_tr, macro_gap = [], [], []
    for tag in MODELS:
        l_tr, l_own = SCAN_BEST_PAIR[tag]
        own = np.full(len(all_ids), np.nan, dtype=float)
        tr = np.full(len(all_ids), np.nan, dtype=float)
        for i, cid in enumerate(all_ids):
            if tag == DS and cid not in ds_valid:
                continue
            own[i] = float(cache[("cf_confirm", tag, AE, cid, l_own)]["h_score"])
            tr[i] = float(cache[("cf_confirm", tag, AE, cid, l_tr)]["h_score"])
        valid_mask = ~np.isnan(own)
        expected_n = 187 if tag == DS else 200
        require(int(valid_mask.sum()) == expected_n, f"{tag} valid count {valid_mask.sum()} != {expected_n}")
        diff = own - tr
        gap_pt = float(np.nanmean(diff))
        own_pt = float(np.nanmean(own))
        tr_pt = float(np.nanmean(tr))
        b_gap = np.nanmean(diff[idx], axis=1)
        macro_boots.append(b_gap)
        macro_own.append(own_pt)
        macro_tr.append(tr_pt)
        macro_gap.append(gap_pt)
        out["models"][tag] = {
            "n_valid": expected_n,
            "own_layer": l_own,
            "tr_layer": l_tr,
            "own": own_pt,
            "tr": tr_pt,
            "gap": pct(b_gap, gap_pt),
        }
    out["macro"] = {
        "own": float(np.mean(macro_own)),
        "tr": float(np.mean(macro_tr)),
        "gap": pct(np.mean(macro_boots, axis=0), float(np.mean(macro_gap))),
    }
    return out


def analyze_cf64_same_lambda(cache: dict) -> dict:
    """Complete 64-subject shared-ID paired comparison for A10, T10, A1, T1."""
    # Verify all 3 R4 gate files
    for sid in sorted(SHARD_SPEC):
        gf = GATE_DIR / f"gate_shard_{sid}.json"
        require(gf.exists(), f"Missing R4 gate file {gf}")
        gd = json.loads(gf.read_text(encoding="utf-8"))
        require(gd.get("passed") is True and float(gd.get("max_diff", 1.0)) == 0.0 and gd.get("weight_restored") is True, f"Bad gate {gd}")

    cf64 = frozen_cf64_ids()
    # Load R3 T1 (192) and R4 A1 (192)
    t1_map, a1_map = {}, {}
    for p in sorted(R3_CF_DIR.glob("r3_cf_lam1_s*.jsonl")):
        for rec in records(p):
            k = (rec["model"], str(rec["case_id"]), int(rec["layer"]))
            require(k not in t1_map, f"Dup R3 T1 key {k}")
            t1_map[k] = rec
    for p in sorted(CF_A1_DIR.glob("r4_cf_a1_s*.jsonl")):
        for rec in records(p):
            require(rec.get("weight_restored") is True, f"R4 A1 weight_restored False {rec}")
            k = (rec["model"], str(rec["case_id"]), int(rec["layer"]))
            require(k not in a1_map, f"Dup R4 A1 key {k}")
            a1_map[k] = rec
    require(len(t1_map) == 192 and len(a1_map) == 192, f"Expected 192 T1 and 192 A1, got {len(t1_map)}, {len(a1_map)}")

    rng = np.random.default_rng(4904)
    idx = rng.integers(0, len(cf64), size=(10000, len(cf64)))

    out = {"n_common_subjects": 64, "seed": 4904, "models": {}, "macro": {}}
    mb, mp = defaultdict(list), defaultdict(list)
    sub_macro = defaultdict(lambda: defaultdict(list))

    for tag in MODELS:
        l_tr, l_own = SCAN_BEST_PAIR[tag]
        A10, T10, A1, T1 = (np.zeros((64, 5), dtype=float) for _ in range(4))
        for i, cid in enumerate(cf64):
            r_a10 = cache[("cf_confirm", tag, AE, cid, l_own)]
            r_t10 = cache[("cf_confirm", tag, AE, cid, l_tr)]
            r_a1 = a1_map[(tag, cid, l_own)]
            r_t1 = t1_map[(tag, cid, l_tr)]
            for arr, rec in ((A10, r_a10), (T10, r_t10), (A1, r_a1), (T1, r_t1)):
                arr[i] = [float(rec[f]) for f in METRICS]

        gap10 = A10[:, 4] - T10[:, 4]
        gap1 = A1[:, 4] - T1[:, 4]
        delta = gap10 - gap1
        g = T1[:, 4] - T10[:, 4]
        a_diff = A1[:, 4] - A10[:, 4]
        vecs = {
            "A10": A10[:, 4], "T10": T10[:, 4], "A1": A1[:, 4], "T1": T1[:, 4],
            "Gap10": gap10, "Gap1": gap1, "Delta64": delta,
            "Delta64_minus_half_Gap10": delta - 0.5 * gap10,
            "G": g, "A1_minus_A10": a_diff,
        }
        mout = {"own_layer": l_own, "tr_layer": l_tr}
        for k, v in vecs.items():
            est = float(v.mean())
            b = v[idx].mean(axis=1)
            mout[k] = pct(b, est)
            mp[k].append(est)
            mb[k].append(b)
        mout["submetrics"] = {}
        for nm, arr in (("A10", A10), ("T10", T10), ("A1", A1), ("T1", T1)):
            mout["submetrics"][nm] = {METRICS[j]: float(arr[:, j].mean()) for j in range(5)}
            for j, m in enumerate(METRICS):
                sub_macro[nm][m].append(float(arr[:, j].mean()))
        out["models"][tag] = mout

    for k in mp:
        out["macro"][k] = pct(np.mean(mb[k], axis=0), float(np.mean(mp[k])))
    # Ratio Delta64 / Gap10 and G / Gap10 on macro bootstrap draws
    b_gap10 = np.mean(mb["Gap10"], axis=0)
    b_delta = np.mean(mb["Delta64"], axis=0)
    b_g = np.mean(mb["G"], axis=0)
    out["macro"]["Delta64_pct"] = pct(100.0 * b_delta / b_gap10, 100.0 * float(np.mean(mp["Delta64"])) / float(np.mean(mp["Gap10"])))
    out["macro"]["G_pct_refA10"] = pct(100.0 * b_g / b_gap10, 100.0 * float(np.mean(mp["G"])) / float(np.mean(mp["Gap10"])))
    out["macro"]["submetrics"] = {
        nm: {m: float(np.mean(sub_macro[nm][m])) for m in METRICS}
        for nm in ("A10", "T10", "A1", "T1")
    }
    return out


def analyze_scan_loro_details() -> dict:
    """Exact Scan-100 fixed-fold ratios, L0-3 signed fold share, and Llama L0 vs L3 breakdown."""
    panel, loro_tasks, _, _ = build_loro_plan()
    rows = panel["combined_100"]
    rels = sorted({r["metadata"]["relation_id"] for r in rows})
    rel_idxs = {g: [i for i, r in enumerate(rows) if r["metadata"]["relation_id"] == g] for g in rels}

    lam1_scan = {k: float(rec["h_score"]) for k, rec in load_r2_lam1_keys().items()}
    for p in sorted(R3_SCAN_DIR.glob("r3_scan_lam1_s*.jsonl")):
        for rec in records(p):
            lam1_scan[(rec["model"], str(rec["case_id"]), int(rec["layer"]))] = float(rec["h_score"])

    raw_ae = {tag: read_subset_panel(panel, tag, "combined_100")[0][AE][:, :, 4] for tag in MODELS}

    rng = np.random.default_rng(4904)
    draws = {g: rng.integers(0, len(rel_idxs[g]), size=(10000, len(rel_idxs[g]))) for g in rels}

    def rel_mean(arr100, subset_rels=rels):
        return float(np.mean([arr100[rel_idxs[g]].mean() for g in subset_rels]))

    def rel_boot(arr100, subset_rels=rels):
        out = np.zeros(10000, dtype=float)
        for g in subset_rels:
            vg = arr100[rel_idxs[g]]
            out += vg[draws[g]].mean(axis=1) / len(subset_rels)
        return out

    b_gap10_m, b_delta_m, b_g_m = [], [], []
    pt_gap10_m, pt_delta_m, pt_g_m = [], [], []
    l03_fold_losses, all_fold_losses = [], []
    ll_detail = {}

    for tag in MODELS:
        A10, T10, A1, T1 = (np.zeros(100, dtype=float) for _ in range(4))
        rel_tr_layer = {}
        for t in loro_tasks:
            if t["model"] != tag:
                continue
            i, cid, la, lr = t["request_index"], str(t["case_id"]), t["ae_layer"], t["rome_layer"]
            A10[i] = raw_ae[tag][i, la]
            T10[i] = raw_ae[tag][i, lr]
            A1[i] = lam1_scan[(tag, cid, la)]
            T1[i] = lam1_scan[(tag, cid, lr)]
            rel_tr_layer[rows[i]["metadata"]["relation_id"]] = lr

        gap10 = A10 - T10
        gap1 = A1 - T1
        delta = gap10 - gap1
        g_vec = T1 - T10
        pt_gap10_m.append(rel_mean(gap10))
        pt_delta_m.append(rel_mean(delta))
        pt_g_m.append(rel_mean(g_vec))
        b_gap10_m.append(rel_boot(gap10))
        b_delta_m.append(rel_boot(delta))
        b_g_m.append(rel_boot(g_vec))

        for g in rels:
            fl = float(gap10[rel_idxs[g]].mean())
            all_fold_losses.append(fl)
            if rel_tr_layer[g] <= 3:
                l03_fold_losses.append(fl)

        if tag == LL:
            l0_rels = sorted([g for g in rels if rel_tr_layer[g] == 0])
            l3_rels = sorted([g for g in rels if rel_tr_layer[g] == 3])
            for nm, sr in (("L0_folds", l0_rels), ("L3_folds", l3_rels)):
                ll_detail[nm] = {
                    "n_folds": len(sr),
                    "relations": sr,
                    "n_requests": sum(len(rel_idxs[g]) for g in sr),
                    "A10": rel_mean(A10, sr),
                    "T10": rel_mean(T10, sr),
                    "Gap10": pct(rel_boot(gap10, sr), rel_mean(gap10, sr)),
                    "A1": rel_mean(A1, sr),
                    "T1": rel_mean(T1, sr),
                    "Gap1": pct(rel_boot(gap1, sr), rel_mean(gap1, sr)),
                }

    b_gap10 = np.mean(b_gap10_m, axis=0)
    b_delta = np.mean(b_delta_m, axis=0)
    b_g = np.mean(b_g_m, axis=0)
    pt_gap10 = float(np.mean(pt_gap10_m))
    pt_delta = float(np.mean(pt_delta_m))
    pt_g = float(np.mean(pt_g_m))
    return {
        "Gap10": pt_gap10,
        "Delta": pt_delta,
        "G": pt_g,
        "Delta_pct": pct(100.0 * b_delta / b_gap10, 100.0 * pt_delta / pt_gap10),
        "G_pct_refA10": pct(100.0 * b_g / b_gap10, 100.0 * pt_g / pt_gap10),
        "L0_3_signed_share_pct": 100.0 * sum(l03_fold_losses) / sum(all_fold_losses),
        "n_L0_3_folds": len(l03_fold_losses),
        "llama_L0_vs_L3": ll_detail,
    }


def analyze_zsre_exp3a() -> dict:
    """Stratified prefix retention and single-component counterfactual H swaps on 200 Llama/ROME ZsRE edits."""
    exp3_dir = ROOT / "results/phase50_gpu/r1/exp3/generations"
    by_layer = defaultdict(dict)
    for p in sorted(exp3_dir.glob("exp3a_llama3.1_rome_s*.jsonl")):
        for rec in records(p):
            by_layer[int(rec["layer"])][str(rec["case_id"])] = rec
    cids = sorted(by_layer[1].keys())
    require(len(cids) == 200 and set(cids) == set(by_layer[23].keys()), "Exp3a mismatch")

    bc_l1, bc_l23, bc_n = 0, 0, 0
    bi_l1, bi_l23, bi_n = 0, 0, 0
    h1, h23, h_loc_only, h_gen_only, h_both = [], [], [], [], []
    corr_h1, corr_h23 = [], []

    for cid in cids:
        r1, r23 = by_layer[1][cid], by_layer[23][cid]
        for bc, pr1, pr23 in zip(r1["base_loc_correct"], r1["post_loc_retained"], r23["post_loc_retained"]):
            if bc:
                bc_n += 1
                bc_l1 += int(bool(pr1))
                bc_l23 += int(bool(pr23))
            else:
                bi_n += 1
                bi_l1 += int(bool(pr1))
                bi_l23 += int(bool(pr23))

        e1, g1, l1, k1 = float(r1["eff"]), float(r1["gen"]), float(r1["loc"]), float(r1["kr"])
        e23, g23, l23, k23 = float(r23["eff"]), float(r23["gen"]), float(r23["loc"]), float(r23["kr"])
        h1.append(recompute_h(e1, g1, l1, k1))
        h23.append(recompute_h(e23, g23, l23, k23))
        h_loc_only.append(recompute_h(e1, g1, l23, k1))
        h_gen_only.append(recompute_h(e1, g23, l1, k1))
        h_both.append(recompute_h(e1, g23, l23, k1))

        bc_pairs = [
            (pc1, pc23)
            for bc, pc1, pc23 in zip(r1["base_loc_correct"], r1["post_loc_correct"], r23["post_loc_correct"])
            if bc
        ]
        if bc_pairs:
            cl1 = sum(int(bool(a)) for a, _ in bc_pairs) / len(bc_pairs)
            cl23 = sum(int(bool(b)) for _, b in bc_pairs) / len(bc_pairs)
            corr_h1.append(recompute_h(e1, g1, cl1, k1))
            corr_h23.append(recompute_h(e23, g23, cl23, k23))

    h1, h23, h_loc_only, h_gen_only, h_both = map(np.array, (h1, h23, h_loc_only, h_gen_only, h_both))
    rng = np.random.default_rng(4904)
    idx = rng.integers(0, 200, size=(10000, 200))
    d_tot = h23 - h1
    d_loc = h_loc_only - h1
    d_gen = h_gen_only - h1
    d_both = h_both - h1
    return {
        "base_correct": {"n": bc_n, "l1_retained": bc_l1, "l23_retained": bc_l23, "l1_rate": bc_l1 / bc_n, "l23_rate": bc_l23 / bc_n},
        "base_incorrect": {"n": bi_n, "l1_retained": bi_l1, "l23_retained": bi_l23, "l1_rate": bi_l1 / bi_n, "l23_rate": bi_l23 / bi_n},
        "newly_retained_from_wrong_pct": 100.0 * (bi_l23 - bi_l1) / ((bc_l23 - bc_l1) + (bi_l23 - bi_l1)),
        "H_L1": float(h1.mean()),
        "H_L23": float(h23.mean()),
        "total_jump": pct(d_tot[idx].mean(axis=1), float(d_tot.mean())),
        "swap_loc_only": pct(d_loc[idx].mean(axis=1), float(d_loc.mean())),
        "swap_gen_only": pct(d_gen[idx].mean(axis=1), float(d_gen.mean())),
        "swap_loc_and_gen": pct(d_both[idx].mean(axis=1), float(d_both.mean())),
        "correct_only_loc_subset": {"n_requests": len(corr_h1), "H_L1": float(np.mean(corr_h1)), "H_L23": float(np.mean(corr_h23))},
    }


def main():
    cache = r2.load_all_endpoints()
    res = {
        "cf_full_587": analyze_cf_full_587(cache),
        "cf64_same_lambda": analyze_cf64_same_lambda(cache),
        "scan_loro_details": analyze_scan_loro_details(),
        "zsre_exp3a_audit": analyze_zsre_exp3a(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    m = res["cf64_same_lambda"]["macro"]
    print(
        f"=== CF-64 SAME-LAMBDA MACRO ===\n"
        f"  A10={m['A10']['estimate']:.4f} T10={m['T10']['estimate']:.4f} Gap10={m['Gap10']['estimate']:+.4f} [{m['Gap10']['ci95'][0]:+.4f},{m['Gap10']['ci95'][1]:+.4f}]\n"
        f"  A1 ={m['A1']['estimate']:.4f} T1 ={m['T1']['estimate']:.4f} Gap1 ={m['Gap1']['estimate']:+.4f} [{m['Gap1']['ci95'][0]:+.4f},{m['Gap1']['ci95'][1]:+.4f}]\n"
        f"  Delta64={m['Delta64']['estimate']:+.4f} [{m['Delta64']['ci95'][0]:+.4f},{m['Delta64']['ci95'][1]:+.4f}] | "
        f"Delta64-0.5Gap10={m['Delta64_minus_half_Gap10']['estimate']:+.4f} [{m['Delta64_minus_half_Gap10']['ci95'][0]:+.4f},{m['Delta64_minus_half_Gap10']['ci95'][1]:+.4f}]"
    )
    for tag in MODELS:
        mm = res["cf64_same_lambda"]["models"][tag]
        sm = mm["submetrics"]
        print(
            f"  [{tag}] A10={mm['A10']['estimate']:.3f} T10={mm['T10']['estimate']:.3f} A1={mm['A1']['estimate']:.3f} T1={mm['T1']['estimate']:.3f} | "
            f"Gap10={mm['Gap10']['estimate']:+.3f} Gap1={mm['Gap1']['estimate']:+.3f} Delta64={mm['Delta64']['estimate']:+.3f} "
            f"[{mm['Delta64']['ci95'][0]:+.3f},{mm['Delta64']['ci95'][1]:+.3f}] | "
            f"A1(Gen/Loc)={sm['A1']['gen']:.3f}/{sm['A1']['loc']:.3f} vs A10({sm['A10']['gen']:.3f}/{sm['A10']['loc']:.3f})"
        )


if __name__ == "__main__":
    main()
