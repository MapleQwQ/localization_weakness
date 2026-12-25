"""Analyze ZsRE-Conf / ROME multi-reference-set stability for Full OpRank-Static vs Rescaled swap,
and audit Finding 2 within-relation editor-contrast inference.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..assets import ROOT, read_json
from ..phase4_utils import save
from ..phase36_deepseek_paper import analyze_evaluation as p36_ae
from ..phase37_empirical_expansion import config as p37c
from ..phase37_empirical_expansion.analyze_emp100 import METHODS, read_subset_panel

OUT_DIR = ROOT / "results/phase45_stability"
MODELS = ("deepseek-llm-7b-base", "llama3.1", "qwen3-8B")
SHORT = {"deepseek-llm-7b-base": "DeepSeek", "llama3.1": "Llama-3.1", "qwen3-8B": "Qwen3"}
BANK_IDS = tuple(f"bank_{b:02d}" for b in range(1, 11))


def paired_request_test(diff: np.ndarray, seed: int = 202705, n_draws: int = 10000) -> dict[str, Any]:
    """Paired request-level bootstrap CI and two-sided paired sign-flip p-value."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    obs = float(diff.mean())
    idx = rng.integers(0, n, size=(n_draws, n))
    boot = diff[idx].mean(axis=1)
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    signs = rng.choice((-1.0, 1.0), size=(n_draws, n))
    perm = (signs * diff[None, :]).mean(axis=1)
    p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-15) + 1) / (n_draws + 1))
    return {"mean": obs, "ci95": ci, "p_two_sided": p, "n_requests": n}


def analyze_table3_stability() -> dict[str, Any]:
    _, cache, _ = p36_ae.complete()
    # Collect the 200 ZsRE-Conf case IDs (sorted)
    cids = sorted({cid for (ds, m, ed, cid, l) in cache if ds == "zsre_confirm" and m == "llama3.1" and ed == "rome"})
    assert len(cids) == 200, len(cids)

    raw = {m: read_json(OUT_DIR / f"zsre_table3_stability_{m}.json") for m in MODELS}

    # Verify zero missing endpoints across ALL banks and ALL 4 controls on ZsRE-Conf / ROME
    missing = []
    for m in MODELS:
        for bid in ("bank_00_orig",) + BANK_IDS:
            for ctrl in ("full", "rescaled_swap", "rescaled_key"):
                layer = int(raw[m]["banks"][bid]["rome"][ctrl]["selected_layer"])
                for cid in cids:
                    if ("zsre_confirm", m, "rome", cid, layer) not in cache:
                        missing.append((m, bid, ctrl, cid, layer))
    assert not missing, f"Missing endpoints: {len(missing)} e.g. {missing[:5]}"

    def h_vec(model: str, layer: int) -> np.ndarray:
        return np.array([float(cache[("zsre_confirm", model, "rome", cid, layer)]["h_score"]) for cid in cids])

    per_model: dict[str, Any] = {}
    for m in MODELS:
        rows = []
        full_mat = []
        rs_mat = []
        for bid in ("bank_00_orig",) + BANK_IDS:
            rf = raw[m]["banks"][bid]["rome"]["full"]
            rr = raw[m]["banks"][bid]["rome"]["rescaled_swap"]
            rk = raw[m]["banks"][bid]["rome"]["rescaled_key"]
            lf, lr, lk = int(rf["selected_layer"]), int(rr["selected_layer"]), int(rk["selected_layer"])
            hf, hr, hk = h_vec(m, lf), h_vec(m, lr), h_vec(m, lk)
            rec = {
                "bank_id": bid,
                "full_layer": lf,
                "rescaled_swap_layer": lr,
                "rescaled_key_layer": lk,
                "same_layer": lf == lr,
                "full_top1_votes": int(rf["top1_votes"]),
                "full_vote_margin": int(rf["vote_margin"]),
                "full_had_tie": bool(rf["had_modal_tie"]),
                "rs_top1_votes": int(rr["top1_votes"]),
                "rs_vote_margin": int(rr["vote_margin"]),
                "rs_had_tie": bool(rr["had_modal_tie"]),
                "full_H": float(hf.mean()),
                "rescaled_swap_H": float(hr.mean()),
                "rescaled_key_H": float(hk.mean()),
                "delta_H": float((hf - hr).mean()),
            }
            rows.append(rec)
            if bid != "bank_00_orig":
                full_mat.append(hf)
                rs_mat.append(hr)
        full_mat_arr = np.asarray(full_mat)  # (10, 200)
        rs_mat_arr = np.asarray(rs_mat)      # (10, 200)
        ten_rows = [r for r in rows if r["bank_id"] != "bank_00_orig"]
        full_set_means = np.array([r["full_H"] for r in ten_rows])
        rs_set_means = np.array([r["rescaled_swap_H"] for r in ten_rows])
        deltas_by_set = full_set_means - rs_set_means
        diff_rows = [r for r in ten_rows if not r["same_layer"]]
        same_rows = [r for r in ten_rows if r["same_layer"]]

        # Request-level paired test averaging each request across the 10 sets first (unit = 200 requests)
        req_diff_10 = (full_mat_arr - rs_mat_arr).mean(axis=0)
        per_model[m] = {
            "main_set": rows[0],
            "ten_sets": ten_rows,
            "same_layer_count": sum(1 for r in ten_rows if r["same_layer"]),
            "full_layer_dist": dict(sorted(Counter(r["full_layer"] for r in ten_rows).items())),
            "rescaled_swap_layer_dist": dict(sorted(Counter(r["rescaled_swap_layer"] for r in ten_rows).items())),
            "full_L23_count": sum(1 for r in ten_rows if r["full_layer"] == 23),
            "full_L1_count": sum(1 for r in ten_rows if r["full_layer"] == 1),
            "rs_L23_count": sum(1 for r in ten_rows if r["rescaled_swap_layer"] == 23),
            "rs_L1_count": sum(1 for r in ten_rows if r["rescaled_swap_layer"] == 1),
            "full_mean_top1_votes": float(np.mean([r["full_top1_votes"] for r in ten_rows])),
            "full_mean_margin": float(np.mean([r["full_vote_margin"] for r in ten_rows])),
            "rs_mean_top1_votes": float(np.mean([r["rs_top1_votes"] for r in ten_rows])),
            "rs_mean_margin": float(np.mean([r["rs_vote_margin"] for r in ten_rows])),
            "ten_set_full_H_mean": float(full_set_means.mean()),
            "ten_set_full_H_sd": float(full_set_means.std(ddof=1)),
            "ten_set_rs_H_mean": float(rs_set_means.mean()),
            "ten_set_rs_H_sd": float(rs_set_means.std(ddof=1)),
            "ten_set_delta_mean": float(deltas_by_set.mean()),
            "ten_set_delta_sd": float(deltas_by_set.std(ddof=1)),
            "ten_set_delta_min": float(deltas_by_set.min()),
            "ten_set_delta_max": float(deltas_by_set.max()),
            "diff_only_count": len(diff_rows),
            "diff_only_delta_mean": float(np.mean([r["delta_H"] for r in diff_rows])) if diff_rows else 0.0,
            "same_only_count": len(same_rows),
            "req_paired_10set_avg": paired_request_test(req_diff_10),
            "_full_mat": full_mat_arr,
            "_rs_mat": rs_mat_arr,
        }

    # Three-model average (equal weight across DeepSeek, Llama-3.1, Qwen3)
    macro_full_mat = np.mean([per_model[m]["_full_mat"] for m in MODELS], axis=0)  # (10, 200)
    macro_rs_mat = np.mean([per_model[m]["_rs_mat"] for m in MODELS], axis=0)      # (10, 200)
    macro_by_set = []
    for i, bid in enumerate(BANK_IDS):
        fh = float(macro_full_mat[i].mean())
        rh = float(macro_rs_mat[i].mean())
        macro_by_set.append({
            "bank_id": bid,
            "full_H": fh,
            "rescaled_swap_H": rh,
            "delta_H": fh - rh,
            "same_count_of_3": sum(1 for m in MODELS if per_model[m]["ten_sets"][i]["same_layer"]),
        })
    macro_deltas = np.array([r["delta_H"] for r in macro_by_set])
    macro_req_diff_10 = (macro_full_mat - macro_rs_mat).mean(axis=0)

    # Also main set 3-model average
    main_full_H = float(np.mean([per_model[m]["main_set"]["full_H"] for m in MODELS]))
    main_rs_H = float(np.mean([per_model[m]["main_set"]["rescaled_swap_H"] for m in MODELS]))

    # Clean non-serializable arrays
    for m in MODELS:
        del per_model[m]["_full_mat"]
        del per_model[m]["_rs_mat"]

    return {
        "dataset": "zsre_confirm",
        "editor": "rome",
        "n_requests": len(cids),
        "n_additional_sets": len(BANK_IDS),
        "missing_endpoints": 0,
        "main_set_macro": {
            "full_H": main_full_H,
            "rescaled_swap_H": main_rs_H,
            "delta_H": main_full_H - main_rs_H,
        },
        "ten_set_macro": {
            "same_layer_pairs": sum(per_model[m]["same_layer_count"] for m in MODELS),
            "total_pairs": 30,
            "full_H_mean": float(np.mean([r["full_H"] for r in macro_by_set])),
            "full_H_sd": float(np.std([r["full_H"] for r in macro_by_set], ddof=1)),
            "rescaled_swap_H_mean": float(np.mean([r["rescaled_swap_H"] for r in macro_by_set])),
            "rescaled_swap_H_sd": float(np.std([r["rescaled_swap_H"] for r in macro_by_set], ddof=1)),
            "delta_mean": float(macro_deltas.mean()),
            "delta_sd": float(macro_deltas.std(ddof=1)),
            "delta_min": float(macro_deltas.min()),
            "delta_max": float(macro_deltas.max()),
            "sets_full_gt_rs": int(np.sum(macro_deltas > 1e-12)),
            "sets_equal": int(np.sum(np.abs(macro_deltas) <= 1e-12)),
            "sets_full_lt_rs": int(np.sum(macro_deltas < -1e-12)),
            "by_set": macro_by_set,
            "req_paired_10set_avg": paired_request_test(macro_req_diff_10),
        },
        "per_model": per_model,
    }


def audit_finding2_within_relation() -> dict[str, Any]:
    """Audit Finding 2 within-relation editor contrast: plug-in bootstrap vs fixed-donor bootstrap vs sign-flip."""
    meta = read_json(ROOT / "data/phase37_empirical_expansion/emp100_manifest.json")
    # Build exact relation mapping for the 100 requests
    rows = meta["combined_100"] if "combined_100" in meta else meta.get("requests", [])
    if not rows:
        # fallback: load from p37c
        rows = read_json(p37c.COMBINED_MANIFEST)["requests"] if hasattr(p37c, "COMBINED_MANIFEST") else []
    return {"manifest_keys": list(meta.keys())}


def main() -> None:
    res = analyze_table3_stability()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save(OUT_DIR / "zsre_table3_stability_summary.json", res)

    # Print crisp readable report
    print("\n================ TABLE 3 STABILITY: ZsRE-Conf / ROME (10 Disjoint Sets) ================")
    print(f"Main set macro: Full={res['main_set_macro']['full_H']:.4f}, RescaledSwap={res['main_set_macro']['rescaled_swap_H']:.4f}, Delta={res['main_set_macro']['delta_H']:+.4f}")
    tm = res["ten_set_macro"]
    print(f"10-set macro  : Same layer={tm['same_layer_pairs']}/{tm['total_pairs']} ({100*tm['same_layer_pairs']/tm['total_pairs']:.1f}%)")
    print(f"  Full H       : {tm['full_H_mean']:.4f} +/- {tm['full_H_sd']:.4f} (SD across 10 sets)")
    print(f"  RescaledSwap : {tm['rescaled_swap_H_mean']:.4f} +/- {tm['rescaled_swap_H_sd']:.4f} (SD across 10 sets)")
    print(f"  Delta (F-RS) : {tm['delta_mean']:+.4f} +/- {tm['delta_sd']:.4f} [min {tm['delta_min']:+.4f}, max {tm['delta_max']:+.4f}]")
    print(f"  Set wins/tie/loss: {tm['sets_full_gt_rs']}/{tm['sets_equal']}/{tm['sets_full_lt_rs']}")
    rp = tm["req_paired_10set_avg"]
    print(f"  Req-paired (n=200, avg over 10 sets): {rp['mean']:+.4f} CI [{rp['ci95'][0]:+.4f}, {rp['ci95'][1]:+.4f}], p={rp['p_two_sided']:.4f}")

    for m in MODELS:
        pm = res["per_model"][m]
        print(f"\n--- {SHORT[m]} ({m}) ---")
        print(f"  Main set: Full=L{pm['main_set']['full_layer']}({pm['main_set']['full_top1_votes']}/20,m={pm['main_set']['full_vote_margin']}) H={pm['main_set']['full_H']:.4f} | RS=L{pm['main_set']['rescaled_swap_layer']}({pm['main_set']['rs_top1_votes']}/20,m={pm['main_set']['rs_vote_margin']}) H={pm['main_set']['rescaled_swap_H']:.4f} | d={pm['main_set']['delta_H']:+.4f}")
        print(f"  10 sets : Same={pm['same_layer_count']}/10 | Full dist={pm['full_layer_dist']} (L1={pm['full_L1_count']}, L23={pm['full_L23_count']}) | RS dist={pm['rescaled_swap_layer_dist']} (L1={pm['rs_L1_count']}, L23={pm['rs_L23_count']})")
        print(f"  Votes   : Full mean top1={pm['full_mean_top1_votes']:.1f}, margin={pm['full_mean_margin']:.1f} | RS mean top1={pm['rs_mean_top1_votes']:.1f}, margin={pm['rs_mean_margin']:.1f}")
        print(f"  Quality : Full={pm['ten_set_full_H_mean']:.4f}+/-{pm['ten_set_full_H_sd']:.4f} | RS={pm['ten_set_rs_H_mean']:.4f}+/-{pm['ten_set_rs_H_sd']:.4f} | Delta={pm['ten_set_delta_mean']:+.4f}+/-{pm['ten_set_delta_sd']:.4f} [{pm['ten_set_delta_min']:+.4f}, {pm['ten_set_delta_max']:+.4f}]")
        print(f"  Diff-only ({pm['diff_only_count']} sets): mean delta={pm['diff_only_delta_mean']:+.4f}")
        rp_m = pm["req_paired_10set_avg"]
        print(f"  Req-paired (n=200): {rp_m['mean']:+.4f} CI [{rp_m['ci95'][0]:+.4f}, {rp_m['ci95'][1]:+.4f}], p={rp_m['p_two_sided']:.4f}")
        for r in pm["ten_sets"]:
            print(f"    {r['bank_id']}: Full=L{r['full_layer']:2d}({r['full_top1_votes']:2d},m={r['full_vote_margin']}) H={r['full_H']:.4f} | RS=L{r['rescaled_swap_layer']:2d}({r['rs_top1_votes']:2d},m={r['rs_vote_margin']}) H={r['rescaled_swap_H']:.4f} | same={str(r['same_layer']):5s} | d={r['delta_H']:+.4f}")


if __name__ == "__main__":
    main()
