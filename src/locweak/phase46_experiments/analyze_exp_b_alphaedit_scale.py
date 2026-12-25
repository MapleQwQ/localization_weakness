"""Experiment B (Phase 46) Step 2: Analyze AlphaEdit response-scale stability across
10 disjoint 20-prompt reference sets on CF-Conf and ZsRE-Conf for all 3 models.

Compares:
  1. Full OpRank-Static (AlphaEdit)
  2. Key with ROME scale (bare prompt key scaled to ROME's c_0)
  3. Key with AlphaEdit scale (bare prompt key scaled to AlphaEdit's c_0)

Checks cache coverage first (including any extra endpoints run in results/phase46_experiments/missing_edits/).
If any (dataset, model, "alphaedit", cid, layer) endpoint is missing, writes a manifest
missing_endpoints_plan.json so only those exact missing (dataset, model, layer) pairs are run.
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

OUT_DIR = ROOT / "results/phase46_experiments"
MISSING_DIR = OUT_DIR / "missing_edits"
MODELS = ("deepseek-llm-7b-base", "llama3.1", "qwen3-8B")
SHORT = {"deepseek-llm-7b-base": "DeepSeek", "llama3.1": "Llama-3.1", "qwen3-8B": "Qwen3"}
DATASETS = ("cf_confirm", "zsre_confirm")
BANK_IDS = tuple(f"bank_{b:02d}" for b in range(1, 11))
CONTROLS = ("full", "key_ae_scale", "key_rome_scale")


def paired_request_test(diff: np.ndarray, seed: int = 202708, n_draws: int = 10000) -> dict[str, Any]:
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


def load_combined_cache() -> dict[tuple[str, str, str, str, int], dict[str, Any]]:
    _, cache, _ = p36_ae.complete()
    if MISSING_DIR.exists():
        for p in sorted(MISSING_DIR.glob("*.jsonl")):
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r["dataset"], r["model"], r["editor"], str(r["case_id"]), int(r["layer"]))
                cache[key] = r
    return cache


def analyze_exp_b() -> dict[str, Any]:
    cache = load_combined_cache()
    raw = {m: read_json(OUT_DIR / f"exp_b_locate_{m}.json") for m in MODELS}

    # Gather exact eligible case_ids per (dataset, model) from existing caches
    cids_by_dm: dict[tuple[str, str], list[str]] = {}
    for ds in DATASETS:
        for m in MODELS:
            cids = sorted({cid for (d, mo, ed, cid, l) in cache if d == ds and mo == m and ed == "alphaedit"})
            cids_by_dm[(ds, m)] = cids

    # Check candidate availability across all 60 (dataset x model x bank) + 6 main sets
    avail_summary: dict[str, Any] = {}
    missing_tasks: dict[tuple[str, str, int], list[str]] = {}

    for ds in DATASETS:
        avail_summary[ds] = {}
        for m in MODELS:
            cids = cids_by_dm[(ds, m)]
            banks_dict = raw[m]["datasets"][ds]["banks"]
            n_non_id3 = 0
            n_non_id2 = 0
            n_common3_changed = 0
            n_common2_changed = 0
            details_non_id = []
            for bid in ("bank_00_orig",) + BANK_IDS:
                b = banks_dict[bid]
                av = b["availability"]
                cc = b["common_check"]
                if bid != "bank_00_orig":
                    if not av["identical_3"]:
                        n_non_id3 += 1
                        details_non_id.append({"bank_id": bid, "avail": av, "common_check": cc})
                        if not cc.get("common_3", {}).get("unchanged_all", True):
                            n_common3_changed += 1
                    if not av["identical_key2"]:
                        n_non_id2 += 1
                        if not cc.get("common_key2", {}).get("unchanged_both", True):
                            n_common2_changed += 1
                for ctrl in CONTROLS:
                    layer = int(b["alphaedit"][ctrl]["selected_layer"])
                    miss = [cid for cid in cids if (ds, m, "alphaedit", cid, layer) not in cache]
                    if miss:
                        k = (ds, m, layer)
                        existing = set(missing_tasks.get(k, []))
                        existing.update(miss)
                        missing_tasks[k] = sorted(existing)
            avail_summary[ds][m] = {
                "ten_set_non_identical_3": n_non_id3,
                "ten_set_non_identical_key2": n_non_id2,
                "ten_set_common3_layer_changed": n_common3_changed,
                "ten_set_common2_layer_changed": n_common2_changed,
                "details_non_identical": details_non_id,
            }

    if missing_tasks:
        plan = [
            {"dataset": ds, "model": m, "editor": "alphaedit", "layer": l, "n_missing": len(mcids), "case_ids": mcids}
            for (ds, m, l), mcids in sorted(missing_tasks.items())
        ]
        total_miss = sum(x["n_missing"] for x in plan)
        save(OUT_DIR / "exp_b_missing_plan.json", {"total_missing": total_miss, "tasks": plan})
        print(f"\n[MISSING ENDPOINTS] Total missing={total_miss} across {len(plan)} (dataset, model, layer) pairs:")
        for t in plan:
            print(f"  {t['dataset']:12s} | {t['model']:22s} | L{t['layer']:2d} | missing={t['n_missing']}")
        return {"status": "missing_endpoints", "total_missing": total_miss, "tasks": plan, "availability": avail_summary}

    # Zero missing endpoints -> compute full analysis!
    results: dict[str, Any] = {"status": "complete", "availability": avail_summary, "datasets": {}}

    for ds in DATASETS:
        # Check jointly valid cids across all 3 models for macro request-level paired bootstrap
        joint_cids = sorted(set.intersection(*(set(cids_by_dm[(ds, m)]) for m in MODELS)))
        per_model: dict[str, Any] = {}

        for m in MODELS:
            cids = cids_by_dm[(ds, m)]
            banks_dict = raw[m]["datasets"][ds]["banks"]

            def metric_vecs(layer: int, use_cids: list[str] | None = None) -> dict[str, np.ndarray]:
                uc = cids if use_cids is None else use_cids
                recs = [cache[(ds, m, "alphaedit", cid, layer)] for cid in uc]
                return {
                    "Eff": np.array([float(r["eff"]) for r in recs]),
                    "Gen": np.array([float(r["gen"]) for r in recs]),
                    "Loc": np.array([float(r["loc"]) for r in recs]),
                    "KR": np.array([float(r["kr"]) for r in recs]),
                    "H": np.array([float(r["h_score"]) for r in recs]),
                }

            rows = []
            mats = {ctrl: [] for ctrl in CONTROLS}
            mats_sub = {ctrl: {k: [] for k in ("Eff", "Gen", "Loc", "KR")} for ctrl in CONTROLS}
            mats_joint = {ctrl: [] for ctrl in CONTROLS}

            for bid in ("bank_00_orig",) + BANK_IDS:
                b = banks_dict[bid]["alphaedit"]
                l_full = int(b["full"]["selected_layer"])
                l_ae = int(b["key_ae_scale"]["selected_layer"])
                l_r = int(b["key_rome_scale"]["selected_layer"])
                vf = metric_vecs(l_full)
                va = metric_vecs(l_ae)
                vr = metric_vecs(l_r)
                rec = {
                    "bank_id": bid,
                    "full_layer": l_full,
                    "key_ae_layer": l_ae,
                    "key_rome_layer": l_r,
                    "same_key_layers": l_ae == l_r,
                    "full_H": float(vf["H"].mean()),
                    "key_ae_H": float(va["H"].mean()),
                    "key_rome_H": float(vr["H"].mean()),
                    "delta_ae_minus_rome_H": float((va["H"] - vr["H"]).mean()),
                    "delta_full_minus_ae_H": float((vf["H"] - va["H"]).mean()),
                    "submetrics": {
                        "full": {k: float(vf[k].mean()) for k in ("Eff", "Gen", "Loc", "KR")},
                        "key_ae_scale": {k: float(va[k].mean()) for k in ("Eff", "Gen", "Loc", "KR")},
                        "key_rome_scale": {k: float(vr[k].mean()) for k in ("Eff", "Gen", "Loc", "KR")},
                    },
                }
                rows.append(rec)
                if bid != "bank_00_orig":
                    mats["full"].append(vf["H"])
                    mats["key_ae_scale"].append(va["H"])
                    mats["key_rome_scale"].append(vr["H"])
                    for k in ("Eff", "Gen", "Loc", "KR"):
                        mats_sub["full"][k].append(vf[k].mean())
                        mats_sub["key_ae_scale"][k].append(va[k].mean())
                        mats_sub["key_rome_scale"][k].append(vr[k].mean())
                    mats_joint["full"].append(metric_vecs(l_full, joint_cids)["H"])
                    mats_joint["key_ae_scale"].append(metric_vecs(l_ae, joint_cids)["H"])
                    mats_joint["key_rome_scale"].append(metric_vecs(l_r, joint_cids)["H"])

            ten_rows = [r for r in rows if r["bank_id"] != "bank_00_orig"]
            arrs = {c: np.asarray(mats[c]) for c in CONTROLS}  # (10, n_m)
            arrs_j = {c: np.asarray(mats_joint[c]) for c in CONTROLS}  # (10, n_joint)
            req_diff_ae_r = (arrs["key_ae_scale"] - arrs["key_rome_scale"]).mean(axis=0)
            req_diff_full_ae = (arrs["full"] - arrs["key_ae_scale"]).mean(axis=0)
            deltas_set = np.array([r["delta_ae_minus_rome_H"] for r in ten_rows])

            per_model[m] = {
                "n_requests": len(cids),
                "main_set": rows[0],
                "ten_sets": ten_rows,
                "same_key_layer_count": sum(1 for r in ten_rows if r["same_key_layers"]),
                "full_layer_dist": dict(sorted(Counter(r["full_layer"] for r in ten_rows).items())),
                "key_ae_layer_dist": dict(sorted(Counter(r["key_ae_layer"] for r in ten_rows).items())),
                "key_rome_layer_dist": dict(sorted(Counter(r["key_rome_layer"] for r in ten_rows).items())),
                "ten_set_full_H_mean": float(np.mean([r["full_H"] for r in ten_rows])),
                "ten_set_full_H_sd": float(np.std([r["full_H"] for r in ten_rows], ddof=1)),
                "ten_set_key_ae_H_mean": float(np.mean([r["key_ae_H"] for r in ten_rows])),
                "ten_set_key_ae_H_sd": float(np.std([r["key_ae_H"] for r in ten_rows], ddof=1)),
                "ten_set_key_rome_H_mean": float(np.mean([r["key_rome_H"] for r in ten_rows])),
                "ten_set_key_rome_H_sd": float(np.std([r["key_rome_H"] for r in ten_rows], ddof=1)),
                "ten_set_delta_mean": float(deltas_set.mean()),
                "ten_set_delta_sd": float(deltas_set.std(ddof=1)),
                "ten_set_delta_min": float(deltas_set.min()),
                "ten_set_delta_max": float(deltas_set.max()),
                "ten_set_wins_ties_losses": [
                    int(np.sum(deltas_set > 1e-12)),
                    int(np.sum(np.abs(deltas_set) <= 1e-12)),
                    int(np.sum(deltas_set < -1e-12)),
                ],
                "ten_set_submetrics": {
                    c: {k: float(np.mean(mats_sub[c][k])) for k in ("Eff", "Gen", "Loc", "KR")}
                    for c in CONTROLS
                },
                "req_paired_ae_vs_rome": paired_request_test(req_diff_ae_r, seed=202708),
                "req_paired_full_vs_ae": paired_request_test(req_diff_full_ae, seed=202709),
                "_arrs_j": arrs_j,
            }

        # Three-model equal-weighted macro average (using all model-eligible requests for point means,
        # and preserving shared request IDs across models via union-padded/weighted paired bootstrap
        # PLUS jointly-valid n_joint paired check!)
        all_cids_union = sorted(set.union(*(set(cids_by_dm[(ds, m)]) for m in MODELS)))
        # Exact paired request contribution matching main evaluation protocol:
        # for each model m, request i contributes (1/3) * (1/n_m) * diff_m[i] if eligible in m else 0
        # Let's compute both exact model-eligible macro bootstrap (resampling over union IDs with model-specific denom)
        # AND jointly-valid macro bootstrap (n_joint = 187 on CF-Conf, 200 on ZsRE-Conf)!
        macro_by_set = []
        for i, bid in enumerate(BANK_IDS):
            fh = float(np.mean([per_model[m]["ten_sets"][i]["full_H"] for m in MODELS]))
            ah = float(np.mean([per_model[m]["ten_sets"][i]["key_ae_H"] for m in MODELS]))
            rh = float(np.mean([per_model[m]["ten_sets"][i]["key_rome_H"] for m in MODELS]))
            macro_by_set.append({
                "bank_id": bid,
                "full_H": fh,
                "key_ae_H": ah,
                "key_rome_H": rh,
                "delta_ae_minus_rome_H": ah - rh,
                "delta_full_minus_ae_H": fh - ah,
                "same_key_count_of_3": sum(1 for m in MODELS if per_model[m]["ten_sets"][i]["same_key_layers"]),
            })

        macro_deltas = np.array([r["delta_ae_minus_rome_H"] for r in macro_by_set])
        # Build union-ID paired diff vector for exact macro paired bootstrap
        cid_to_idx = {cid: idx for idx, cid in enumerate(all_cids_union)}
        n_u = len(all_cids_union)
        # Per model matrix (10, n_u) with NaN for ineligible
        d_mat_u = np.full((len(MODELS), n_u), np.nan)
        for mi, m in enumerate(MODELS):
            banks_dict = raw[m]["datasets"][ds]["banks"]
            for cid in cids_by_dm[(ds, m)]:
                diffs_10 = []
                for bid in BANK_IDS:
                    la = int(banks_dict[bid]["alphaedit"]["key_ae_scale"]["selected_layer"])
                    lr = int(banks_dict[bid]["alphaedit"]["key_rome_scale"]["selected_layer"])
                    diffs_10.append(
                        float(cache[(ds, m, "alphaedit", cid, la)]["h_score"])
                        - float(cache[(ds, m, "alphaedit", cid, lr)]["h_score"])
                    )
                d_mat_u[mi, cid_to_idx[cid]] = float(np.mean(diffs_10))

        # Exact bootstrap preserving shared request IDs across models (exact macro mean of per-model means)
        rng_m = np.random.default_rng(202710)
        n_draws = 10000
        idx_u = rng_m.integers(0, n_u, size=(n_draws, n_u))
        boot_macro = np.zeros(n_draws)
        for mi in range(len(MODELS)):
            vals = d_mat_u[mi][idx_u]  # (n_draws, n_u)
            boot_macro += np.nanmean(vals, axis=1) / len(MODELS)
        obs_macro = float(np.mean([np.nanmean(d_mat_u[mi]) for mi in range(len(MODELS))]))
        # Sign-flip over union IDs (exact linear statistic sum_i w_i * d_i)
        signs_u = rng_m.choice((-1.0, 1.0), size=(n_draws, n_u))
        perm_macro = np.zeros(n_draws)
        for mi in range(len(MODELS)):
            valid = ~np.isnan(d_mat_u[mi])
            w_mi = np.where(valid, d_mat_u[mi] / valid.sum(), 0.0)
            perm_macro += (signs_u * w_mi[None, :]).sum(axis=1) / len(MODELS)
        p_macro = float((np.sum(np.abs(perm_macro) >= abs(obs_macro) - 1e-15) + 1) / (n_draws + 1))

        # Jointly-valid request paired test (exact check)
        j_diff = np.mean([(per_model[m]["_arrs_j"]["key_ae_scale"] - per_model[m]["_arrs_j"]["key_rome_scale"]).mean(axis=0) for m in MODELS], axis=0)
        j_test = paired_request_test(j_diff, seed=202711)

        macro_sub = {
            c: {k: float(np.mean([per_model[m]["ten_set_submetrics"][c][k] for m in MODELS])) for k in ("Eff", "Gen", "Loc", "KR")}
            for c in CONTROLS
        }

        for m in MODELS:
            del per_model[m]["_arrs_j"]

        results["datasets"][ds] = {
            "n_joint_requests": len(joint_cids),
            "n_union_requests": n_u,
            "main_set_macro": {
                "full_H": float(np.mean([per_model[m]["main_set"]["full_H"] for m in MODELS])),
                "key_ae_H": float(np.mean([per_model[m]["main_set"]["key_ae_H"] for m in MODELS])),
                "key_rome_H": float(np.mean([per_model[m]["main_set"]["key_rome_H"] for m in MODELS])),
                "delta_ae_minus_rome_H": float(np.mean([per_model[m]["main_set"]["delta_ae_minus_rome_H"] for m in MODELS])),
            },
            "ten_set_macro": {
                "same_key_pairs": sum(per_model[m]["same_key_layer_count"] for m in MODELS),
                "total_pairs": 30,
                "full_H_mean": float(np.mean([r["full_H"] for r in macro_by_set])),
                "full_H_sd": float(np.std([r["full_H"] for r in macro_by_set], ddof=1)),
                "key_ae_H_mean": float(np.mean([r["key_ae_H"] for r in macro_by_set])),
                "key_ae_H_sd": float(np.std([r["key_ae_H"] for r in macro_by_set], ddof=1)),
                "key_rome_H_mean": float(np.mean([r["key_rome_H"] for r in macro_by_set])),
                "key_rome_H_sd": float(np.std([r["key_rome_H"] for r in macro_by_set], ddof=1)),
                "delta_mean": float(macro_deltas.mean()),
                "delta_sd": float(macro_deltas.std(ddof=1)),
                "delta_min": float(macro_deltas.min()),
                "delta_max": float(macro_deltas.max()),
                "sets_ae_gt_rome": int(np.sum(macro_deltas > 1e-12)),
                "sets_equal": int(np.sum(np.abs(macro_deltas) <= 1e-12)),
                "sets_ae_lt_rome": int(np.sum(macro_deltas < -1e-12)),
                "submetrics": macro_sub,
                "by_set": macro_by_set,
                "req_paired_exact": {
                    "mean": obs_macro,
                    "ci95": [float(np.percentile(boot_macro, 2.5)), float(np.percentile(boot_macro, 97.5))],
                    "p_two_sided": p_macro,
                    "n_union_requests": n_u,
                },
                "req_paired_joint": j_test,
            },
            "per_model": per_model,
        }

    # Holm-Bonferroni across the 2 primary datasets (CF-Conf & ZsRE-Conf)
    ps = [results["datasets"][ds]["ten_set_macro"]["req_paired_exact"]["p_two_sided"] for ds in DATASETS]
    order = np.argsort(ps)
    holm = [0.0, 0.0]
    running = 0.0
    for rank, idx_d in enumerate(order):
        val = min(1.0, ps[idx_d] * (2 - rank))
        running = max(running, val)
        holm[idx_d] = running
    for i, ds in enumerate(DATASETS):
        results["datasets"][ds]["ten_set_macro"]["req_paired_exact"]["p_holm_2ds"] = holm[i]

    save(OUT_DIR / "exp_b_alphaedit_scale_summary.json", results)
    return results


def main() -> None:
    res = analyze_exp_b()
    if res["status"] != "complete":
        return
    print("\n================ EXP B: ALPHAEDIT RESPONSE-SCALE STABILITY (10 Disjoint Sets) ================")
    for ds in DATASETS:
        d = res["datasets"][ds]
        tm = d["ten_set_macro"]
        ms = d["main_set_macro"]
        rp = tm["req_paired_exact"]
        print(f"\n=== {ds.upper()} (n_union={d['n_union_requests']}, n_joint={d['n_joint_requests']}) ===")
        print(f"  Main set : Full={ms['full_H']:.4f} | KeyAE={ms['key_ae_H']:.4f} | KeyROME={ms['key_rome_H']:.4f} | Delta(AE-R)={ms['delta_ae_minus_rome_H']:+.4f}")
        print(f"  10-set   : Same key layers={tm['same_key_pairs']}/{tm['total_pairs']}")
        print(f"             Full   ={tm['full_H_mean']:.4f} +/- {tm['full_H_sd']:.4f}")
        print(f"             KeyAE  ={tm['key_ae_H_mean']:.4f} +/- {tm['key_ae_H_sd']:.4f}")
        print(f"             KeyROME={tm['key_rome_H_mean']:.4f} +/- {tm['key_rome_H_sd']:.4f}")
        print(f"             Delta  ={tm['delta_mean']:+.4f} +/- {tm['delta_sd']:.4f} [min {tm['delta_min']:+.4f}, max {tm['delta_max']:+.4f}] W/T/L={tm['sets_ae_gt_rome']}/{tm['sets_equal']}/{tm['sets_ae_lt_rome']}")
        print(f"             Req-paired: {rp['mean']:+.4f} 95% CI [{rp['ci95'][0]:+.4f}, {rp['ci95'][1]:+.4f}] p={rp['p_two_sided']:.4f} p_H(2ds)={rp['p_holm_2ds']:.4f}")
        print(f"             Joint-only: {tm['req_paired_joint']['mean']:+.4f} 95% CI [{tm['req_paired_joint']['ci95'][0]:+.4f}, {tm['req_paired_joint']['ci95'][1]:+.4f}] p={tm['req_paired_joint']['p_two_sided']:.4f}")
        for c in CONTROLS:
            sm = tm["submetrics"][c]
            print(f"             Sub {c:14s}: Eff={sm['Eff']:.3f} Gen={sm['Gen']:.3f} Loc={sm['Loc']:.3f} KR={sm['KR']:.3f}")
        for m in MODELS:
            pm = d["per_model"][m]
            rpm = pm["req_paired_ae_vs_rome"]
            av = res["availability"][ds][m]
            print(
                f"  -- {SHORT[m]:9s}: Full={pm['ten_set_full_H_mean']:.4f}({pm['ten_set_full_H_sd']:.3f}) "
                f"| KeyAE={pm['ten_set_key_ae_H_mean']:.4f}({pm['ten_set_key_ae_H_sd']:.3f}) "
                f"| KeyROME={pm['ten_set_key_rome_H_mean']:.4f}({pm['ten_set_key_rome_H_sd']:.3f}) "
                f"| d={pm['ten_set_delta_mean']:+.4f} [{rpm['ci95'][0]:+.4f},{rpm['ci95'][1]:+.4f}] p={rpm['p_two_sided']:.4f} "
                f"| same={pm['same_key_layer_count']}/10 WTL={pm['ten_set_wins_ties_losses']} "
                f"| nonId3={av['ten_set_non_identical_3']} chg3={av['ten_set_common3_layer_changed']}"
            )
            print(f"               layers: Full={pm['full_layer_dist']} | KeyAE={pm['key_ae_layer_dist']} | KeyROME={pm['key_rome_layer_dist']}")


if __name__ == "__main__":
    main()
