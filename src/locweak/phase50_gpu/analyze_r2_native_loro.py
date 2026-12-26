"""Analyze Phase 50 Round 2 Native Single-Layer AlphaEdit LORO Transfer Recovery.

Computes exact relation-equal, model-equal LORO recovery metrics with frozen
10,000-draw relation-stratified paired bootstrap (seed 4904, percentile 95% CI),
plus same-layer-excluded specificity check and sub-metric breakdowns (Eff/Gen/Loc/KR/H).
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .plan_and_load import AE, DS, LL, QW, records, require, validate_endpoint
from .run_r2_native_loro import CONDITIONS, LORO_DIR, R2_OUT, build_loro_plan
from ..phase37_empirical_expansion.analyze_emp100 import METRICS, read_subset_panel

MODELS = (DS, LL, QW)
BOOT_DRAWS = 10000
BOOT_SEED = 4904


def pct_ci(arr: np.ndarray, est: float) -> dict[str, object]:
    return {
        "estimate": float(est),
        "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
    }


def analyze() -> dict:
    panel, tasks, model_losses, macro_loss = build_loro_plan()
    rows = panel["combined_100"]
    rels = sorted({r["metadata"]["relation_id"] for r in rows})
    rel_to_idxs = {g: [i for i, r in enumerate(rows) if r["metadata"]["relation_id"] == g] for g in rels}

    # Load baseline scan endpoints for own AE layer and transferred ROME layer
    base_own = {}
    base_tr = {}
    for tag in MODELS:
        vals, _, _, _, _ = read_subset_panel(panel, tag, "combined_100")
        ae_all = vals[AE][:, :, :5]  # (100, L, 5): Eff, Gen, Loc, KR, H
        base_own[tag] = np.zeros((100, 5), dtype=float)
        base_tr[tag] = np.zeros((100, 5), dtype=float)
        for t in tasks:
            if t["model"] != tag:
                continue
            i = t["request_index"]
            base_own[tag][i] = ae_all[i, t["ae_layer"]]
            base_tr[tag][i] = ae_all[i, t["rome_layer"]]

    # Load all 600 R2 native intervention endpoints
    found = {}
    for p in sorted(LORO_DIR.glob("r2_loro_*.jsonl")):
        for r in records(p):
            validate_endpoint(r)
            key = (r["model"], r["case_id"], int(r["layer"]), r["cond"])
            require(key not in found, f"Duplicate R2 endpoint: {key}")
            found[key] = r

    require(len(found) == 600, f"Expected 600 R2 endpoints, found {len(found)}")

    intv = {c: {tag: np.zeros((100, 5), dtype=float) for tag in MODELS} for c in CONDITIONS}
    diag = {c: {tag: defaultdict(list) for tag in MODELS} for c in CONDITIONS}
    same_layer_mask = {tag: np.zeros(100, dtype=bool) for tag in MODELS}

    for t in tasks:
        tag = t["model"]
        i = t["request_index"]
        same_layer_mask[tag][i] = bool(t["same_layer"])
        for c in CONDITIONS:
            r = found[(tag, t["case_id"], t["rome_layer"], c)]
            intv[c][tag][i] = [float(r[f]) for f in METRICS]
            for dk in ("c0", "c0_native", "proj_energy", "k_norm_sq", "proj_fraction", "v_norm", "actual_bf16_dh_norm"):
                diag[c][tag][dk].append(float(r[dk]))

    # Frozen relation-stratified paired bootstrap (10,000 draws, seed 4904)
    rng = np.random.default_rng(BOOT_SEED)
    draws = {g: rng.integers(0, len(rel_to_idxs[g]), size=(BOOT_DRAWS, len(rel_to_idxs[g]))) for g in rels}

    def rel_mean(arr_100: np.ndarray) -> float:
        return float(np.mean([arr_100[rel_to_idxs[g]].mean() for g in rels]))

    def rel_boot(arr_100: np.ndarray) -> np.ndarray:
        out = np.zeros(BOOT_DRAWS, dtype=float)
        for g in rels:
            vals_g = arr_100[rel_to_idxs[g]]
            out += vals_g[draws[g]].mean(axis=1) / len(rels)
        return out

    summary = {"models": {}, "macro": {}, "specificity_drop_same_layer": {}}
    m_boot = defaultdict(dict)
    m_point = defaultdict(dict)

    for tag in MODELS:
        A = base_own[tag][:, 4]
        T = base_tr[tag][:, 4]
        Tl = intv["native_lam1"][tag][:, 4]
        Ti = intv["native_identity"][tag][:, 4]

        L_vec = A - T
        Gl_vec = Tl - T
        Gi_vec = Ti - T
        Rem_vec = A - Tl
        Diff_vec = Tl - Ti
        # Drop same-layer contribution (zero out QW's 3 same-layer folds while keeping 1/10 fold weights)
        ns = (~same_layer_mask[tag]).astype(float)
        Gl_ns_vec = Gl_vec * ns
        Gi_ns_vec = Gi_vec * ns
        Diff_ns_vec = Diff_vec * ns

        vecs = {
            "A": A, "T": T, "T_lam1": Tl, "T_identity": Ti,
            "L": L_vec, "G_lam1": Gl_vec, "G_identity": Gi_vec,
            "remaining_lam1": Rem_vec, "G_lam1_minus_G_id": Diff_vec,
            "G_lam1_minus_half_L": Gl_vec - 0.5 * L_vec,
            "G_lam1_nonsame": Gl_ns_vec, "G_identity_nonsame": Gi_ns_vec,
            "G_lam1_minus_G_id_nonsame": Diff_ns_vec,
        }
        m_out = {}
        for k, v in vecs.items():
            est = rel_mean(v)
            b = rel_boot(v)
            m_point[k][tag] = est
            m_boot[k][tag] = b
            m_out[k] = pct_ci(b, est)

        # Recovery ratio R_lam = G_lam / L (untruncated; skip CI interpretation for QW where L spans 0)
        r_est = m_point["G_lam1"][tag] / m_point["L"][tag]
        r_b = m_boot["G_lam1"][tag] / np.where(np.abs(m_boot["L"][tag]) > 1e-12, m_boot["L"][tag], np.nan)
        m_out["R_lam1_pct"] = pct_ci(r_b[~np.isnan(r_b)] * 100.0, r_est * 100.0)
        ri_est = m_point["G_identity"][tag] / m_point["L"][tag]
        ri_b = m_boot["G_identity"][tag] / np.where(np.abs(m_boot["L"][tag]) > 1e-12, m_boot["L"][tag], np.nan)
        m_out["R_identity_pct"] = pct_ci(ri_b[~np.isnan(ri_b)] * 100.0, ri_est * 100.0)

        # Submetrics (Eff, Gen, Loc, KR, H) relation-equal means
        m_out["submetrics"] = {
            name: {METRICS[j]: rel_mean(arr[:, j]) for j in range(5)}
            for name, arr in [
                ("AE_own", base_own[tag]),
                ("AE_trans", base_tr[tag]),
                ("native_lam1", intv["native_lam1"][tag]),
                ("native_identity", intv["native_identity"][tag]),
            ]
        }
        m_out["diagnostics"] = {
            c: {dk: {"mean": float(np.mean(dv)), "median": float(np.median(dv))} for dk, dv in diag[c][tag].items()}
            for c in CONDITIONS
        }
        summary["models"][tag] = m_out

    # 3-model macro average (equal weight across DS, LL, QW)
    for k in m_point:
        est = float(np.mean([m_point[k][tag] for tag in MODELS]))
        b = np.mean([m_boot[k][tag] for tag in MODELS], axis=0)
        summary["macro"][k] = pct_ci(b, est)

    r_mac_est = summary["macro"]["G_lam1"]["estimate"] / summary["macro"]["L"]["estimate"]
    r_mac_b = (
        np.mean([m_boot["G_lam1"][tag] for tag in MODELS], axis=0)
        / np.mean([m_boot["L"][tag] for tag in MODELS], axis=0)
    )
    summary["macro"]["R_lam1_pct"] = pct_ci(r_mac_b * 100.0, r_mac_est * 100.0)

    ri_mac_est = summary["macro"]["G_identity"]["estimate"] / summary["macro"]["L"]["estimate"]
    ri_mac_b = (
        np.mean([m_boot["G_identity"][tag] for tag in MODELS], axis=0)
        / np.mean([m_boot["L"][tag] for tag in MODELS], axis=0)
    )
    summary["macro"]["R_identity_pct"] = pct_ci(ri_mac_b * 100.0, ri_mac_est * 100.0)

    r_ns_est = summary["macro"]["G_lam1_nonsame"]["estimate"] / summary["macro"]["L"]["estimate"]
    r_ns_b = (
        np.mean([m_boot["G_lam1_nonsame"][tag] for tag in MODELS], axis=0)
        / np.mean([m_boot["L"][tag] for tag in MODELS], axis=0)
    )
    summary["specificity_drop_same_layer"]["R_lam1_nonsame_pct"] = pct_ci(r_ns_b * 100.0, r_ns_est * 100.0)

    summary["macro"]["submetrics"] = {
        name: {
            m: float(np.mean([summary["models"][tag]["submetrics"][name][m] for tag in MODELS]))
            for m in METRICS
        }
        for name in ("AE_own", "AE_trans", "native_lam1", "native_identity")
    }

    out_dir = R2_OUT / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase50_r2_native_loro.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = analyze()
    def fmt(d): return f"{d['estimate']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]"
    print("=== PHASE 50 ROUND 2: NATIVE ALPHAEDIT LORO RECOVERY ===")
    for scope, blk in [("MACRO", s["macro"]), *[(m, s["models"][m]) for m in MODELS]]:
        print(f"\n[{scope}]")
        for k in ("A", "T", "T_lam1", "T_identity", "L", "G_lam1", "G_identity", "G_lam1_minus_G_id", "G_lam1_minus_half_L", "remaining_lam1", "R_lam1_pct", "R_identity_pct"):
            print(f"  {k:22s}: {fmt(blk[k])}")
        for nm, sm in blk["submetrics"].items():
            print(f"  sub {nm:15s}: Eff={sm['eff']:.3f} Gen={sm['gen']:.3f} Loc={sm['loc']:.3f} KR={sm['kr']:.3f} H={sm['h_score']:.3f}")
    print("\n[NON-SAME-LAYER SPECIFICITY]", fmt(s["specificity_drop_same_layer"]["R_lam1_nonsame_pct"]))
