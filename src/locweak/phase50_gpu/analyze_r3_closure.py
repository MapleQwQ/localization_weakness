"""Analyze Phase 50 Round 3 Mechanism Closure & Held-Out CF-Conf Recovery.

Computes:
1. Part A1: Fixed-fold same-lambda paired comparison (A_10, T_10, A_1, T_1, L_10, L_1,
   Delta = L_10 - L_1) with 10,000 relation-stratified paired bootstraps (seed 4904).
2. Part A2: Restricted 2-candidate LORO re-selection ({2,5} DS, {3,16} LL, {6,7} QW)
   at lambda=10 vs lambda=1 with 2,000 relation-stratified re-selection bootstraps (seed 202706).
3. Part B: Held-out CF-Conf frozen Scan-best transfer loss (all 587 subjects at lambda=10,
   and 64 common subjects at lambda=10 vs lambda=1, G = T_1 - T_10, G - 0.5*L_10, recovery %).
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .plan_and_load import AE, DS, LL, QW, R, r2, records, require, scan
from .run_r2_native_loro import build_loro_plan
from .run_r3_closure import CF_DIR, R3_OUT, SCAN_BEST_PAIR, SCAN_DIR, frozen_cf64_ids, load_r2_lam1_keys
from ..phase37_empirical_expansion.analyze_emp100 import METRICS, read_subset_panel

MODELS = (DS, LL, QW)


def pct(arr: np.ndarray, est: float) -> dict:
    return {"estimate": float(est), "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]}


def analyze():
    panel, loro_tasks, _, _ = build_loro_plan()
    rows = panel["combined_100"]
    rels = sorted({r["metadata"]["relation_id"] for r in rows})
    rel_idxs = {g: [i for i, r in enumerate(rows) if r["metadata"]["relation_id"] == g] for g in rels}

    # Combine R2 (300) + R3 (379) native_lam1 scan endpoints = 679 unique (model, case_id, layer)
    lam1_scan = {}
    for k, rec in load_r2_lam1_keys().items():
        lam1_scan[k] = np.array([float(rec[f]) for f in METRICS], dtype=float)
    r3_scan_cnt = 0
    for p in sorted(SCAN_DIR.glob("r3_scan_lam1_s*.jsonl")):
        for rec in records(p):
            k = (rec["model"], str(rec["case_id"]), int(rec["layer"]))
            require(k not in lam1_scan, f"Duplicate scan lam1 key {k}")
            lam1_scan[k] = np.array([float(rec[f]) for f in METRICS], dtype=float)
            r3_scan_cnt += 1
    require(r3_scan_cnt == 379, f"Expected 379 R3 scan endpoints, got {r3_scan_cnt}")

    # Load baseline scan arrays
    raw_ae = {}
    raw_r = {}
    for tag in MODELS:
        vals, _, _, _, _ = read_subset_panel(panel, tag, "combined_100")
        raw_ae[tag] = vals[AE][:, :, :5]
        raw_r[tag] = vals[R][:, :, :5]

    # --- Part A1: Fixed-fold same-lambda paired comparison (seed 4904, 10,000 draws) ---
    rng = np.random.default_rng(4904)
    draws = {g: rng.integers(0, len(rel_idxs[g]), size=(10000, len(rel_idxs[g]))) for g in rels}

    def rel_mean(arr100):
        return float(np.mean([arr100[rel_idxs[g]].mean() for g in rels]))

    def rel_boot(arr100):
        out = np.zeros(10000, dtype=float)
        for g in rels:
            vg = arr100[rel_idxs[g]]
            out += vg[draws[g]].mean(axis=1) / len(rels)
        return out

    a1 = {"models": {}, "macro": {}}
    mb, mp = defaultdict(dict), defaultdict(dict)
    for tag in MODELS:
        A10, T10, A1, T1 = (np.zeros((100, 5)) for _ in range(4))
        for t in loro_tasks:
            if t["model"] != tag:
                continue
            i, cid, la, lr = t["request_index"], str(t["case_id"]), t["ae_layer"], t["rome_layer"]
            A10[i] = raw_ae[tag][i, la]
            T10[i] = raw_ae[tag][i, lr]
            A1[i] = lam1_scan[(tag, cid, la)]
            T1[i] = lam1_scan[(tag, cid, lr)]
        L10 = A10[:, 4] - T10[:, 4]
        L1 = A1[:, 4] - T1[:, 4]
        vecs = {
            "A10": A10[:, 4], "T10": T10[:, 4], "A1": A1[:, 4], "T1": T1[:, 4],
            "L10": L10, "L1": L1, "Delta_L10_minus_L1": L10 - L1,
            "A1_minus_A10": A1[:, 4] - A10[:, 4], "T1_minus_T10": T1[:, 4] - T10[:, 4],
        }
        mout = {}
        for k, v in vecs.items():
            est, b = rel_mean(v), rel_boot(v)
            mp[k][tag], mb[k][tag] = est, b
            mout[k] = pct(b, est)
        mout["submetrics"] = {
            nm: {METRICS[j]: rel_mean(arr[:, j]) for j in range(5)}
            for nm, arr in [("A10", A10), ("T10", T10), ("A1", A1), ("T1", T1)]
        }
        a1["models"][tag] = mout
    for k in mp:
        a1["macro"][k] = pct(np.mean([mb[k][t] for t in MODELS], axis=0), float(np.mean([mp[k][t] for t in MODELS])))
    a1["macro"]["submetrics"] = {
        nm: {m: float(np.mean([a1["models"][t]["submetrics"][nm][m] for t in MODELS])) for m in METRICS}
        for nm in ("A10", "T10", "A1", "T1")
    }

    # --- Part A2: Restricted 2-candidate LORO re-selection (seed 202706, 2,000 draws) ---
    rel_arr = np.array([r["metadata"]["relation_id"] for r in rows])
    cand_r = {}
    cand_ae10 = {}
    cand_ae1 = {}
    for tag in MODELS:
        cands = sorted(SCAN_BEST_PAIR[tag])  # lower layer index first for tie-break
        cand_r[tag] = np.stack([raw_r[tag][:, l, 4] for l in cands], axis=1)
        cand_ae10[tag] = np.stack([raw_ae[tag][:, l, 4] for l in cands], axis=1)
        cand_ae1[tag] = np.stack([[lam1_scan[(tag, str(rows[i]["id"]), l)][4] for i in range(100)] for l in cands], axis=1)

    def eval_2cand(w=None):
        if w is None:
            w = np.ones(100, dtype=float)
        res = {}
        for tag in MODELS:
            l10_folds, l1_folds, own10_f, tr10_f, own1_f, tr1_f = [], [], [], [], [], []
            for g in rels:
                held = rel_arr == g
                tr = ~held
                tw = w[tr]
                hw = w[held]
                ir = int(np.argmax((tw[:, None] * cand_r[tag][tr]).sum(0) / tw.sum()))
                ia10 = int(np.argmax((tw[:, None] * cand_ae10[tag][tr]).sum(0) / tw.sum()))
                ia1 = int(np.argmax((tw[:, None] * cand_ae1[tag][tr]).sum(0) / tw.sum()))
                o10 = float((hw * cand_ae10[tag][held, ia10]).sum() / hw.sum())
                t10 = float((hw * cand_ae10[tag][held, ir]).sum() / hw.sum())
                o1 = float((hw * cand_ae1[tag][held, ia1]).sum() / hw.sum())
                t1 = float((hw * cand_ae1[tag][held, ir]).sum() / hw.sum())
                own10_f.append(o10); tr10_f.append(t10); l10_folds.append(o10 - t10)
                own1_f.append(o1); tr1_f.append(t1); l1_folds.append(o1 - t1)
            res[tag] = {
                "own10": float(np.mean(own10_f)), "tr10": float(np.mean(tr10_f)), "L10": float(np.mean(l10_folds)),
                "own1": float(np.mean(own1_f)), "tr1": float(np.mean(tr1_f)), "L1": float(np.mean(l1_folds)),
                "Delta": float(np.mean(l10_folds) - np.mean(l1_folds)),
            }
        res["macro"] = {k: float(np.mean([res[t][k] for t in MODELS])) for k in res[DS]}
        return res

    pt_2c = eval_2cand()
    rng2 = np.random.default_rng(202706)
    b_2c = {sc: defaultdict(list) for sc in (*MODELS, "macro")}
    for _ in range(2000):
        w = np.zeros(100, dtype=float)
        for g in rels:
            idxs = rel_idxs[g]
            np.add.at(w, rng2.choice(idxs, size=len(idxs), replace=True), 1.0)
        rb = eval_2cand(w)
        for sc in (*MODELS, "macro"):
            for k, v in rb[sc].items():
                b_2c[sc][k].append(v)
    a2 = {sc: {k: pct(np.asarray(b_2c[sc][k]), pt_2c[sc][k]) for k in pt_2c[sc]} for sc in (*MODELS, "macro")}

    # --- Part B: Held-out CF-Conf (all 587 lambda=10 + 64 common subjects lambda=1 vs lambda=10) ---
    cache = r2.load_all_endpoints()
    cf64 = frozen_cf64_ids()
    cf_lam1 = {}
    for p in sorted(CF_DIR.glob("r3_cf_lam1_s*.jsonl")):
        for rec in records(p):
            k = (rec["model"], str(rec["case_id"]), int(rec["layer"]))
            require(k not in cf_lam1, f"Duplicate CF lam1 key {k}")
            cf_lam1[k] = rec
    require(len(cf_lam1) == 192, f"Expected 192 CF lam1 endpoints, got {len(cf_lam1)}")

    # 64 common subjects paired bootstrap (10,000 draws, seed 4904)
    rng3 = np.random.default_rng(4904)
    idx64 = rng3.integers(0, 64, size=(10000, 64))
    b_out = {"cf64": {"models": {}, "macro": {}}}
    bm, pm = defaultdict(dict), defaultdict(dict)
    for tag in MODELS:
        lr, la = SCAN_BEST_PAIR[tag]
        own10 = np.array([float(cache[("cf_confirm", tag, AE, cid, la)]["h_score"]) for cid in cf64])
        tr10 = np.array([float(cache[("cf_confirm", tag, AE, cid, lr)]["h_score"]) for cid in cf64])
        tr1 = np.array([float(cf_lam1[(tag, cid, lr)]["h_score"]) for cid in cf64])
        L10 = own10 - tr10
        G = tr1 - tr10
        vecs = {
            "A10": own10, "T10": tr10, "T1": tr1, "L10": L10, "G": G,
            "G_minus_half_L10": G - 0.5 * L10, "remaining": own10 - tr1,
        }
        mout = {}
        for k, v in vecs.items():
            est = float(v.mean())
            b = v[idx64].mean(axis=1)
            pm[k][tag], bm[k][tag] = est, b
            mout[k] = pct(b, est)
        mout["submetrics"] = {
            "T10": {f: float(np.mean([float(cache[("cf_confirm", tag, AE, cid, lr)][f]) for cid in cf64])) for f in ("eff", "gen", "loc", "kr", "h_score")},
            "T1": {f: float(np.mean([float(cf_lam1[(tag, cid, lr)][f]) for cid in cf64])) for f in ("eff", "gen", "loc", "kr", "h_score")},
            "A10": {f: float(np.mean([float(cache[("cf_confirm", tag, AE, cid, la)][f]) for cid in cf64])) for f in ("eff", "gen", "loc", "kr", "h_score")},
        }
        b_out["cf64"]["models"][tag] = mout
    for k in pm:
        b_out["cf64"]["macro"][k] = pct(np.mean([bm[k][t] for t in MODELS], axis=0), float(np.mean([pm[k][t] for t in MODELS])))
    r_est = b_out["cf64"]["macro"]["G"]["estimate"] / b_out["cf64"]["macro"]["L10"]["estimate"]
    r_b = np.mean([bm["G"][t] for t in MODELS], axis=0) / np.mean([bm["L10"][t] for t in MODELS], axis=0)
    b_out["cf64"]["macro"]["R_pct"] = pct(r_b * 100.0, r_est * 100.0)
    b_out["cf64"]["macro"]["submetrics"] = {
        nm: {f: float(np.mean([b_out["cf64"]["models"][t]["submetrics"][nm][f] for t in MODELS])) for f in ("eff", "gen", "loc", "kr", "h_score")}
        for nm in ("A10", "T10", "T1")
    }

    summary = {"part_a1_fixed_fold": a1, "part_a2_2cand_reselect": a2, "part_b_cf_confirm": b_out}
    out_dir = R3_OUT / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase50_r3_closure.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = analyze()
    def fmt(d): return f"{d['estimate']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]"
    print("=== PART A1: FIXED-FOLD SAME-LAMBDA PAIRED COMPARISON ===")
    for sc, blk in [("MACRO", s["part_a1_fixed_fold"]["macro"]), *[(m, s["part_a1_fixed_fold"]["models"][m]) for m in MODELS]]:
        print(f"  [{sc}] A10={blk['A10']['estimate']:.3f} T10={blk['T10']['estimate']:.3f} L10={fmt(blk['L10'])} | A1={blk['A1']['estimate']:.3f} T1={blk['T1']['estimate']:.3f} L1={fmt(blk['L1'])} | Delta={fmt(blk['Delta_L10_minus_L1'])}")
    print("\n=== PART A2: 2-CANDIDATE LORO RE-SELECTION (lam=10 vs lam=1) ===")
    for sc in ("macro", *MODELS):
        blk = s["part_a2_2cand_reselect"][sc]
        print(f"  [{sc}] L10={fmt(blk['L10'])} (own={blk['own10']['estimate']:.3f}, tr={blk['tr10']['estimate']:.3f}) | L1={fmt(blk['L1'])} (own={blk['own1']['estimate']:.3f}, tr={blk['tr1']['estimate']:.3f}) | Delta={fmt(blk['Delta'])}")
    print("\n=== PART B: HELD-OUT CF-CONF 64 COMMON SUBJECTS ===")
    for sc, blk in [("MACRO", s["part_b_cf_confirm"]["cf64"]["macro"]), *[(m, s["part_b_cf_confirm"]["cf64"]["models"][m]) for m in MODELS]]:
        print(f"  [{sc}] A10={blk['A10']['estimate']:.3f} T10={blk['T10']['estimate']:.3f} T1={blk['T1']['estimate']:.3f} | L10={fmt(blk['L10'])} G={fmt(blk['G'])} G-.5L={fmt(blk['G_minus_half_L10'])}")
    print("  MACRO R_pct:", fmt(s["part_b_cf_confirm"]["cf64"]["macro"]["R_pct"]))
