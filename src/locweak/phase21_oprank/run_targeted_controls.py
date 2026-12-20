"""Targeted supplementary controls (zero modification to frozen OpRank):

Control A: Same-Bank Dynamic vs. Static across all 10 disjoint unlabeled 20-prompt banks
  - Evaluates OpRank-AllL(bank_b) vs. OpRank-Static(bank_b) using the EXACT SAME bank_b
    for b = 1..10 on CounterFact (CF-150, CF-Conf) and ZsRE (ZsRE, ZsRE-Conf), across all
    3 models x 2 primary editors (ROME, Single-Layer AlphaEdit).
  - Verifies 100% parity on Bank 0 against frozen locator logs.

Control B: Bare-Delivery-Only (`argmax_l d_l^T k_0`) ablation
  - Evaluates selecting solely by bare-prompt delivery d_l^T k_0 on Single-Layer AlphaEdit
    across all 6 datasets (CF-150, WikiCF, WikiRec, ZsRE, CF-Conf, ZsRE-Conf), and audits
    d_l^T k_0 constancy (= 1.0) on ROME across valid layers.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from ..assets import read_json
from ..empirical.config import (
    PHASE7_MODELS,
    alphaedit_config_for,
    load_model_bf16,
    rome_config_for,
)
from ..empirical.fast_eval import PreparedMMLUPanel
from ..empirical.metrics_v7 import compute_empirical_h
from ..empirical.runner import _cov
from ..method_v9 import trajectory as tr
from ..model_utils import get_num_layers
from ..phase4_utils import atomic_write, file_sha
from ..phase16_eval.datasets import evaluate_post_edit_unified, to_edit_request
from ..phase16_eval.ros_frozen import gen3_contexts, select_best_layer_strict
from ..phase16_eval.run_cal import _make_editor, build_dataset_bank_factors, capture_keys_all_layers
from ..phase16_eval.screen_knowedit import ensure_gpu_ready
from ..phase16_eval.stats import holm_bonferroni, stratified_paired_inference
from ..types import EditRequest, LocalizationResult
from .analyze_oprank import _load_merged_endpoints
from .oprank_frozen import compute_transfer_spillover_single_layer, score_oprank_from_arrays
from .prepare_m2_splits import P21_OUT_DIR
from .run_m1_m2_locators import _extract_duals_at_layer, load_dataset_payload
from .run_multibank_stability import MB_DIR, MB_MANIFEST, N_BANKS

CTRL_DIR = P21_OUT_DIR / "controls"
CTRL_EP_DIR = CTRL_DIR / "endpoints"
MODELS = tuple(PHASE7_MODELS.keys())
EDITORS = ("rome", "alphaedit")
ALL_DATASETS = ("cf_sealed", "wiki_cf", "wiki_recent", "zsre", "cf_confirm", "zsre_confirm")
MB_DATASETS = ("cf_sealed", "cf_confirm", "zsre", "zsre_confirm")
SEED = 202705


def _load_all_endpoints_with_controls(dataset: str, model_tag: str, editor: str) -> dict[tuple[str, int], dict[str, Any]]:
    eps = _load_merged_endpoints(dataset, model_tag, editor)
    # Also include multibank endpoints (if any not yet merged) and control endpoints
    for p in (
        MB_DIR / f"endpoints/{dataset}_{model_tag}_{editor}.jsonl",
        CTRL_EP_DIR / f"ep_{dataset}_{model_tag}_{editor}.jsonl",
    ):
        if p.exists():
            for ln in p.read_text().splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                eps[(str(r["case_id"]), int(r["layer"]))] = r
    return eps


def run_locate_stage(tag: str, device: str) -> None:
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CTRL_DIR / f"targeted_controls_{tag}.json"
    manifest = read_json(MB_MANIFEST)

    ensure_gpu_ready(device, min_free_gb=25.0)
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    depth = get_num_layers(model)
    cov_dir, _ = _cov(tag)
    hp_rome = rome_config_for(tag, cov_dir)
    hp_ae = alphaedit_config_for(tag, cov_dir)

    rome_facs = [
        torch.load(Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
        for l in range(depth)
    ]
    ae_facs = [
        torch.load(Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
        for l in range(depth)
    ]

    # Pre-extract bare keys for all 10 disjoint banks (CF and ZsRE) + Bank 0 using the EXACT
    # build_dataset_bank_factors routine (24-prompt Gen3 batching) used by frozen Bank 0 & OpRank-Static.
    bank_bare: dict[str, dict[str, torch.Tensor]] = {"cf": {}, "zsre": {}}
    for fam, ds_b0, mb_key in (("cf", "cf_sealed", "cf_banks"), ("zsre", "zsre", "zsre_banks")):
        b0_rows = load_dataset_payload(ds_b0)["bank"]
        all_banks = [("bank_00_orig", b0_rows)] + list(manifest[mb_key].items())
        for b_id, rows in all_banks:
            bf = build_dataset_bank_factors(model, tok, rows, depth)
            ks = torch.stack([bf[l].bare_neg for l in range(depth)], dim=1)  # [20, L, d_ff]
            bank_bare[fam][b_id] = ks.to(device)
        print(f"[ctrl] {tag} extracted 11 Gen3-matched bank key tensors for {fam} (shape={ks.shape})", flush=True)

    out: dict[str, Any] = {
        "model": tag,
        "depth": depth,
        "manifest_sha256": file_sha(MB_MANIFEST),
        "datasets": {},
    }

    for ds in ALL_DATASETS:
        payload = load_dataset_payload(ds)
        test_rows = payload["test"]
        fam = "cf" if ds in ("cf_sealed", "cf_confirm") else ("zsre" if ds in ("zsre", "zsre_confirm") else None)

        # Load frozen Bank-0 OpRank picks for parity assertion
        saved_loc_path = P21_OUT_DIR / f"locators/oprank_{ds}_{tag}.jsonl"
        saved_b0_picks: dict[str, dict[str, int]] = {}
        if saved_loc_path.exists():
            for ln in saved_loc_path.read_text().splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                saved_b0_picks[str(row["case_id"])] = {
                    ed: int(row["editors"][ed]["picks"]["OpRank-AllL"]) for ed in EDITORS
                }

        # Batch capture gen3 keys for all test prompts
        n_test = len(test_rows)
        all_pairs = [(r["subject"], q) for r in test_rows for q in gen3_contexts(r["prompt"])]
        chunks = [capture_keys_all_layers(model, tok, all_pairs[i : i + 24], depth) for i in range(0, len(all_pairs), 24)]
        test_g3 = torch.cat(chunks, dim=0).view(n_test, 3, depth, -1)  # [N, 3, L, d_ff]

        ds_res: dict[str, Any] = {
            "n_test": n_test,
            "bare_delivery_only": {ed: {} for ed in EDITORS},
            "rome_bare_delivery_audit": {
                "same_key_max_abs_err_from_1": 0.0,
                "cross_batch_max_abs_err_from_1": 0.0,
                "n_valid_entries": 0,
            },
            "same_bank_alll": {ed: {f"bank_{b:02d}": {} for b in range(1, N_BANKS + 1)} for ed in EDITORS} if fam else {},
            "bank0_parity_mismatches": 0,
            "bank0_parity_checked": 0,
        }

        max_rome_same_key_err = 0.0
        max_rome_cross_batch_err = 0.0
        n_rome_valid = 0

        for idx, r in enumerate(test_rows):
            cid = str(r["case_id"])
            req = EditRequest(id=cid, task="factual", subject=str(r["subject"]), prompt=str(r["prompt"]), target=" placeholder")
            rk = tr.w0_cache(model, tok, req, "rome", hp_rome)["keys"]
            ak = tr.w0_cache(model, tok, req, "alphaedit", hp_ae)["keys"]

            # Arrays across layers
            bare_del = {ed: np.full(depth, np.nan, dtype=np.float64) for ed in EDITORS}
            transfer_arr = {ed: np.full(depth, np.nan, dtype=np.float64) for ed in EDITORS}
            spill_by_bank = (
                {ed: {b_id: np.full(depth, np.nan, dtype=np.float64) for b_id in bank_bare[fam]} for ed in EDITORS}
                if fam
                else {}
            )

            for l in range(depth):
                duals = _extract_duals_at_layer(rk[l], ak[l], rome_facs[l], ae_facs[l], hp_ae.l2)
                k0 = test_g3[idx, 0, l, :].to(device).float()
                k0_rk = rk[l][0].to(device).float()
                pk_nb = test_g3[idx, 1:3, l, :].to(device).float()

                for ed in EDITORS:
                    d = duals[ed].float()
                    if not torch.isfinite(d).all():
                        continue
                    bd = float(torch.dot(d, k0).item())
                    if math.isfinite(bd):
                        bare_del[ed][l] = bd
                        if ed == "rome":
                            bd_same = float(torch.dot(d, k0_rk).item())
                            max_rome_same_key_err = max(max_rome_same_key_err, abs(bd_same - 1.0))
                            max_rome_cross_batch_err = max(max_rome_cross_batch_err, abs(bd - 1.0))
                            n_rome_valid += 1
                    if fam is not None:
                        t_val = float((pk_nb @ d).mean().item())
                        if math.isfinite(t_val):
                            transfer_arr[ed][l] = t_val
                        for b_id, bk_all in bank_bare[fam].items():
                            nk = bk_all[:, l, :].float()
                            p_val = float((nk @ d).abs().mean().item())
                            if math.isfinite(p_val):
                                spill_by_bank[ed][b_id][l] = p_val

            for ed in EDITORS:
                bd_list = [float(x) if np.isfinite(x) else None for x in bare_del[ed]]
                dec_bd = select_best_layer_strict(bd_list)
                ds_res["bare_delivery_only"][ed][cid] = {
                    "layer": int(dec_bd.selected_layer) if dec_bd.selected_layer is not None else None,
                    "max_bare_delivery": float(np.nanmax(bare_del[ed])) if np.isfinite(bare_del[ed]).any() else None,
                }

                if fam is not None:
                    # Assert complete case coverage and verify Bank-0 parity
                    assert cid in saved_b0_picks, f"Missing saved Bank-0 pick for {ds}/{tag}/{cid}"
                    sc0 = score_oprank_from_arrays(transfer_arr[ed], spill_by_bank[ed]["bank_00_orig"])["OpRank-AllL"]
                    p0 = int(select_best_layer_strict(sc0).selected_layer)
                    ds_res["bank0_parity_checked"] += 1
                    if saved_b0_picks[cid][ed] != p0:
                        ds_res["bank0_parity_mismatches"] += 1
                    for b in range(1, N_BANKS + 1):
                        b_id = f"bank_{b:02d}"
                        scb = score_oprank_from_arrays(transfer_arr[ed], spill_by_bank[ed][b_id])["OpRank-AllL"]
                        pb = int(select_best_layer_strict(scb).selected_layer)
                        ds_res["same_bank_alll"][ed][b_id][cid] = pb

        if fam is not None:
            assert ds_res["bank0_parity_checked"] == n_test * len(EDITORS), "Incomplete Bank-0 parity coverage"
            assert ds_res["bank0_parity_mismatches"] == 0, (
                f"Bank-0 parity FAILED on {ds}/{tag}: {ds_res['bank0_parity_mismatches']}/{ds_res['bank0_parity_checked']}"
            )
        ds_res["rome_bare_delivery_audit"] = {
            "same_key_max_abs_err_from_1": float(max_rome_same_key_err),
            "cross_batch_max_abs_err_from_1": float(max_rome_cross_batch_err),
            "n_valid_entries": int(n_rome_valid),
        }
        out["datasets"][ds] = ds_res
        print(
            f"[ctrl] {tag} {ds} done: n={n_test}, bank0_mismatches={ds_res['bank0_parity_mismatches']}/{ds_res['bank0_parity_checked']}, "
            f"rome_same_key_err={max_rome_same_key_err:.2e}, rome_cross_batch_err={max_rome_cross_batch_err:.2e}",
            flush=True,
        )

    atomic_write(out_path, lambda s, b=json.dumps(out, indent=2).encode(): s.write(b))
    print(f"[ok] Saved {out_path}", flush=True)


def _collect_needed_pairs(tag: str, editor: str, ds: str) -> set[tuple[str, int]]:
    ctrl = read_json(CTRL_DIR / f"targeted_controls_{tag}.json")["datasets"][ds]
    needed: set[tuple[str, int]] = set()
    # Bare-Delivery-Only for AlphaEdit (and ROME if needed, though ROME d^T k0 == 1)
    if editor == "alphaedit":
        for cid, info in ctrl["bare_delivery_only"][editor].items():
            if info["layer"] is not None:
                needed.add((str(cid), int(info["layer"])))
    # Same-Bank 10-bank AllL for CF and ZsRE
    if ctrl["same_bank_alll"]:
        for b in range(1, N_BANKS + 1):
            for cid, l in ctrl["same_bank_alll"][editor][f"bank_{b:02d}"].items():
                needed.add((str(cid), int(l)))
    return needed


def count_missing_endpoints() -> dict[str, Any]:
    summary: dict[str, Any] = {}
    total_missing = 0
    for m in MODELS:
        for ed in EDITORS:
            for ds in ALL_DATASETS:
                needed = _collect_needed_pairs(m, ed, ds)
                if not needed:
                    continue
                eps = _load_all_endpoints_with_controls(ds, m, ed)
                miss = sorted(needed - set(eps.keys()))
                if miss:
                    key = f"{m}__{ed}__{ds}"
                    summary[key] = len(miss)
                    total_missing += len(miss)
                    print(f"[missing] {key:36s}: {len(miss):4d} / {len(needed):4d} needed")
    print(f"[missing] TOTAL missing endpoints across all controls: {total_missing}")
    return {"total_missing": total_missing, "by_cell": summary}


def run_endpoints_stage(tag: str, editor_name: str, dataset: str, device: str) -> None:
    CTRL_EP_DIR.mkdir(parents=True, exist_ok=True)
    needed = _collect_needed_pairs(tag, editor_name, dataset)
    eps = _load_all_endpoints_with_controls(dataset, tag, editor_name)
    missing = sorted(needed - set(eps.keys()))
    if not missing:
        print(f"[ctrl-ep] {dataset}/{tag}/{editor_name}: 0 missing", flush=True)
        return

    print(f"[ctrl-ep] {dataset}/{tag}/{editor_name}: executing {len(missing)} missing endpoints", flush=True)
    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = perf_counter()
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    editor = _make_editor(tag, editor_name)
    panel = PreparedMMLUPanel(model, tok)
    payload = load_dataset_payload(dataset)
    test_rows = {str(r["case_id"]): r for r in payload["test"]}

    out_path = CTRL_EP_DIR / f"ep_{dataset}_{tag}_{editor_name}.jsonl"
    by_layer: dict[int, list[str]] = defaultdict(list)
    need_by_cid: dict[str, list[int]] = defaultdict(list)
    for cid, l in missing:
        by_layer[l].append(cid)
        need_by_cid[cid].append(l)

    reqs: dict[str, Any] = {}
    cache_key = "_w0_alphaedit_cache" if editor_name == "alphaedit" else "_w0_rome_cache"
    for cid, ls in need_by_cid.items():
        req = to_edit_request(test_rows[cid])
        req.metadata[cache_key] = editor.w0_cache(model, tok, req, sorted(ls))
        reqs[cid] = req

    done = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for layer in sorted(by_layer):
            panel.prepare_layer(model, layer)
            for cid in by_layer[layer]:
                row = test_rows[cid]
                eval_row = {**row, "dataset": "zsre"} if dataset == "zsre_confirm" else row
                req = reqs[cid]
                loc_idx = row["base_correct_loc_indices"][tag]
                location = LocalizationResult(editor_name, (layer,))
                with editor.edit(model, tok, req, location, allow_zero=True, device_snapshot=True) as edit:
                    ev_t0 = perf_counter()
                    vals = evaluate_post_edit_unified(
                        model, tok, eval_row, loc_idx,
                        base_loc_outputs=(row.get("base_loc_outputs") or {}).get(tag),
                    )
                    kr, base_n, ret_n = panel.evaluate_kr(model, edited_layer=layer)
                    h_score = compute_empirical_h(vals["eff"], vals["gen"], vals["loc"], kr)
                    ev_s = perf_counter() - ev_t0
                if not edit.weight_restored:
                    raise AssertionError(f"Weight restoration failed on {dataset}/{tag}/{editor_name}/{cid}/L{layer}")
                rec = {
                    "dataset": dataset,
                    "model": tag,
                    "editor": editor_name,
                    "case_id": cid,
                    "layer": int(layer),
                    "h_score": float(h_score),
                    "kr": float(kr),
                    "n_mmlu_base_correct": int(base_n),
                    "n_mmlu_retained": int(ret_n),
                    "edit_time_s": float(edit.cost.time_s),
                    "eval_time_s": float(ev_s),
                    "param_update_norm": float(edit.delta_l2),
                    **vals,
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done += 1
            print(
                f"[ctrl-ep] {dataset}/{tag}/{editor_name} L{layer} done ({done}/{len(missing)}, {perf_counter()-t0:.1f}s)",
                flush=True,
            )


def run_analyze_stage() -> dict[str, Any]:
    report: dict[str, Any] = {
        "control_a_same_bank_dynamic_vs_static": {},
        "control_b_bare_delivery_only_alphaedit": {},
        "rome_bare_delivery_constancy": {},
    }

    # Preload static bank picks and control picks
    sb_by_m = {m: read_json(MB_DIR / f"static_banks_{m}.json") for m in MODELS}
    ctrl_by_m = {m: read_json(CTRL_DIR / f"targeted_controls_{m}.json") for m in MODELS}

    # --- Control A: Same-Bank Dynamic vs. Static across 10 disjoint banks ---
    for ds in MB_DATASETS:
        fam = "cf" if ds in ("cf_sealed", "cf_confirm") else "zsre"
        payload = load_dataset_payload(ds)
        cids = [str(r["case_id"]) for r in payload["test"]]

        # Load endpoints
        ep_map = {(m, ed): _load_all_endpoints_with_controls(ds, m, ed) for m in MODELS for ed in EDITORS}

        # Per-bank paired stats (2 primary editors x 3 models)
        per_bank_stats = []
        # Also collect subject-averaged across all 10 banks (for paired 10-bank-mean inference!)
        subj_alll_10bk = np.zeros(len(cids), dtype=np.float64)
        subj_stat_10bk = np.zeros(len(cids), dtype=np.float64)
        subj_alll_by_m = {m: np.zeros(len(cids), dtype=np.float64) for m in MODELS}
        subj_stat_by_m = {m: np.zeros(len(cids), dtype=np.float64) for m in MODELS}
        subj_alll_by_ed = {ed: np.zeros(len(cids), dtype=np.float64) for ed in EDITORS}
        subj_stat_by_ed = {ed: np.zeros(len(cids), dtype=np.float64) for ed in EDITORS}

        for b in range(1, N_BANKS + 1):
            b_id = f"bank_{b:02d}"
            va = np.zeros(len(cids), dtype=np.float64)
            vb = np.zeros(len(cids), dtype=np.float64)
            for i, cid in enumerate(cids):
                a_vals, b_vals = [], []
                for m in MODELS:
                    for ed in EDITORS:
                        la = int(ctrl_by_m[m]["datasets"][ds]["same_bank_alll"][ed][b_id][cid])
                        lb = int(sb_by_m[m][fam][b_id]["editors"][ed]["selected_layer"])
                        ha = float(ep_map[(m, ed)][(cid, la)]["h_score"])
                        hb = float(ep_map[(m, ed)][(cid, lb)]["h_score"])
                        a_vals.append(ha)
                        b_vals.append(hb)
                        subj_alll_by_m[m][i] += ha / (len(EDITORS) * N_BANKS)
                        subj_stat_by_m[m][i] += hb / (len(EDITORS) * N_BANKS)
                        subj_alll_by_ed[ed][i] += ha / (len(MODELS) * N_BANKS)
                        subj_stat_by_ed[ed][i] += hb / (len(MODELS) * N_BANKS)
                va[i] = float(np.mean(a_vals))
                vb[i] = float(np.mean(b_vals))
            subj_alll_10bk += va / N_BANKS
            subj_stat_10bk += vb / N_BANKS
            st = stratified_paired_inference(cids, va, vb, strata=None, draws=10000, seed=SEED + b)
            per_bank_stats.append({
                "bank": b_id,
                "alll_H": float(va.mean()),
                "static_H": float(vb.mean()),
                "delta": float(st["delta"]),
                "ci95": [float(st["ci95"][0]), float(st["ci95"][1])],
                "p_two_sided": float(st["p_two_sided"]),
            })

        agg_st = stratified_paired_inference(cids, subj_alll_10bk, subj_stat_10bk, strata=None, draws=10000, seed=SEED)
        by_m_out = {}
        for m in MODELS:
            stm = stratified_paired_inference(cids, subj_alll_by_m[m], subj_stat_by_m[m], strata=None, draws=10000, seed=SEED)
            by_m_out[m] = {
                "alll_10bk_H": float(subj_alll_by_m[m].mean()),
                "static_10bk_H": float(subj_stat_by_m[m].mean()),
                "delta": float(stm["delta"]),
                "ci95": [float(stm["ci95"][0]), float(stm["ci95"][1])],
                "p_two_sided": float(stm["p_two_sided"]),
            }
        by_ed_out = {}
        for ed in EDITORS:
            ste = stratified_paired_inference(cids, subj_alll_by_ed[ed], subj_stat_by_ed[ed], strata=None, draws=10000, seed=SEED)
            by_ed_out[ed] = {
                "alll_10bk_H": float(subj_alll_by_ed[ed].mean()),
                "static_10bk_H": float(subj_stat_by_ed[ed].mean()),
                "delta": float(ste["delta"]),
                "ci95": [float(ste["ci95"][0]), float(ste["ci95"][1])],
                "p_two_sided": float(ste["p_two_sided"]),
            }

        bank_deltas = [x["delta"] for x in per_bank_stats]
        report["control_a_same_bank_dynamic_vs_static"][ds] = {
            "n_subjects": len(cids),
            "alll_10bk_mean_H": float(np.mean([x["alll_H"] for x in per_bank_stats])),
            "alll_10bk_sd_H": float(np.std([x["alll_H"] for x in per_bank_stats], ddof=1)),
            "static_10bk_mean_H": float(np.mean([x["static_H"] for x in per_bank_stats])),
            "static_10bk_sd_H": float(np.std([x["static_H"] for x in per_bank_stats], ddof=1)),
            "paired_10bk_avg": {
                "delta": float(agg_st["delta"]),
                "ci95": [float(agg_st["ci95"][0]), float(agg_st["ci95"][1])],
                "p_two_sided": float(agg_st["p_two_sided"]),
            },
            "n_banks_alll_gt_static": int(sum(1 for d in bank_deltas if d > 0)),
            "n_banks_sig_pos": int(sum(1 for x in per_bank_stats if x["delta"] > 0 and x["p_two_sided"] < 0.05)),
            "n_banks_sig_neg": int(sum(1 for x in per_bank_stats if x["delta"] < 0 and x["p_two_sided"] < 0.05)),
            "delta_min_max": [float(min(bank_deltas)), float(max(bank_deltas))],
            "by_model": by_m_out,
            "by_editor": by_ed_out,
            "per_bank": per_bank_stats,
        }

    # --- Control B: Bare-Delivery-Only on AlphaEdit ---
    regimes = {
        "cf_sealed": ("cf_sealed",),
        "knowedit": ("wiki_cf", "wiki_recent", "zsre"),
        "cf_confirm": ("cf_confirm",),
        "zsre_confirm": ("zsre_confirm",),
    }
    for reg_name, ds_list in regimes.items():
        keys, strata = [], []
        v_oprank, v_bd, v_tr, v_sp = [], [], [], []
        bd_layers_by_m: dict[str, list[int]] = {m: [] for m in MODELS}
        by_m_vecs = {m: ([], []) for m in MODELS}

        for ds in ds_list:
            payload = load_dataset_payload(ds)
            cids = [str(r["case_id"]) for r in payload["test"]]
            ep_ae = {m: _load_all_endpoints_with_controls(ds, m, "alphaedit") for m in MODELS}
            saved_plans = {}
            for m in MODELS:
                p_map = {}
                for ln in (P21_OUT_DIR / f"locators/oprank_{ds}_{m}.jsonl").read_text().splitlines():
                    if ln.strip():
                        o = json.loads(ln)
                        p_map[str(o["case_id"])] = o["editors"]["alphaedit"]["picks"]
                saved_plans[m] = p_map

            for cid in cids:
                keys.append(f"{ds}:{cid}")
                strata.append(ds)
                op_m, bd_m, tr_m, sp_m = [], [], [], []
                for m in MODELS:
                    l_op = int(saved_plans[m][cid]["OpRank-AllL"])
                    l_tr = int(saved_plans[m][cid]["OpRank-TransferOnly"])
                    l_sp = int(saved_plans[m][cid]["OpRank-SpilloverOnly"])
                    l_bd = int(ctrl_by_m[m]["datasets"][ds]["bare_delivery_only"]["alphaedit"][cid]["layer"])
                    bd_layers_by_m[m].append(l_bd)
                    h_op = float(ep_ae[m][(cid, l_op)]["h_score"])
                    h_bd = float(ep_ae[m][(cid, l_bd)]["h_score"])
                    h_tr = float(ep_ae[m][(cid, l_tr)]["h_score"])
                    h_sp = float(ep_ae[m][(cid, l_sp)]["h_score"])
                    op_m.append(h_op)
                    bd_m.append(h_bd)
                    tr_m.append(h_tr)
                    sp_m.append(h_sp)
                    by_m_vecs[m][0].append(h_op)
                    by_m_vecs[m][1].append(h_bd)
                v_oprank.append(float(np.mean(op_m)))
                v_bd.append(float(np.mean(bd_m)))
                v_tr.append(float(np.mean(tr_m)))
                v_sp.append(float(np.mean(sp_m)))

        st_arg = strata if len(ds_list) > 1 else None
        va = np.array(v_oprank)
        vb = np.array(v_bd)
        st_op_bd = stratified_paired_inference(keys, va, vb, strata=st_arg, draws=10000, seed=SEED)
        by_m_res = {}
        for m in MODELS:
            ma, mb = np.array(by_m_vecs[m][0]), np.array(by_m_vecs[m][1])
            stm = stratified_paired_inference(keys, ma, mb, strata=st_arg, draws=10000, seed=SEED)
            by_m_res[m] = {
                "oprank_H": float(ma.mean()),
                "bare_delivery_H": float(mb.mean()),
                "delta": float(stm["delta"]),
                "ci95": [float(stm["ci95"][0]), float(stm["ci95"][1])],
                "p_two_sided": float(stm["p_two_sided"]),
                "bd_mean_layer": float(np.mean(bd_layers_by_m[m])),
            }

        report["control_b_bare_delivery_only_alphaedit"][reg_name] = {
            "n": len(keys),
            "oprank_alll_ae_H": float(va.mean()),
            "bare_delivery_only_ae_H": float(vb.mean()),
            "transfer_only_ae_H": float(np.mean(v_tr)),
            "spillover_only_ae_H": float(np.mean(v_sp)),
            "oprank_minus_bare_delivery": {
                "delta": float(st_op_bd["delta"]),
                "ci95": [float(st_op_bd["ci95"][0]), float(st_op_bd["ci95"][1])],
                "p_two_sided": float(st_op_bd["p_two_sided"]),
            },
            "by_model": by_m_res,
        }

    # --- ROME Bare-Delivery Constancy Audit & Bank-0 Parity Summary ---
    report["bank0_parity_audit"] = {}
    for m in MODELS:
        same_errs = [ctrl_by_m[m]["datasets"][ds]["rome_bare_delivery_audit"]["same_key_max_abs_err_from_1"] for ds in ALL_DATASETS]
        cb_errs = [ctrl_by_m[m]["datasets"][ds]["rome_bare_delivery_audit"]["cross_batch_max_abs_err_from_1"] for ds in ALL_DATASETS]
        cnts = [ctrl_by_m[m]["datasets"][ds]["rome_bare_delivery_audit"]["n_valid_entries"] for ds in ALL_DATASETS]
        report["rome_bare_delivery_constancy"][m] = {
            "same_key_max_abs_err_from_1": float(max(same_errs)),
            "cross_batch_max_abs_err_from_1": float(max(cb_errs)),
            "total_valid_entries": int(sum(cnts)),
        }
        mism = sum(ctrl_by_m[m]["datasets"][ds]["bank0_parity_mismatches"] for ds in ALL_DATASETS)
        chkd = sum(ctrl_by_m[m]["datasets"][ds]["bank0_parity_checked"] for ds in ALL_DATASETS)
        report["bank0_parity_audit"][m] = {"mismatches": int(mism), "checked": int(chkd)}

    out_path = CTRL_DIR / "targeted_controls_report.json"
    atomic_write(out_path, lambda s, b=json.dumps(report, indent=2).encode(): s.write(b))
    print(f"[ok] Saved {out_path}", flush=True)

    print("\n=== CONTROL A: SAME-BANK 10-BANK DYNAMIC vs. STATIC ===")
    for ds, r in report["control_a_same_bank_dynamic_vs_static"].items():
        p = r["paired_10bk_avg"]
        print(
            f"  {ds:12s}: AllL={r['alll_10bk_mean_H']:.4f}±{r['alll_10bk_sd_H']:.4f} vs "
            f"Static={r['static_10bk_mean_H']:.4f}±{r['static_10bk_sd_H']:.4f} | "
            f"delta={p['delta']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] (p={p['p_two_sided']:.4f}) | "
            f"AllL>Stat: {r['n_banks_alll_gt_static']}/10 (sig+={r['n_banks_sig_pos']}, sig-={r['n_banks_sig_neg']})"
        )
        for m, bm in r["by_model"].items():
            print(f"     {m:9s}: AllL={bm['alll_10bk_H']:.3f} Stat={bm['static_10bk_H']:.3f} d={bm['delta']:+.3f} (p={bm['p_two_sided']:.4f})")

    print("\n=== CONTROL B: BARE-DELIVERY-ONLY (AlphaEdit) ===")
    for reg, r in report["control_b_bare_delivery_only_alphaedit"].items():
        d = r["oprank_minus_bare_delivery"]
        print(
            f"  {reg:12s}: OpRank={r['oprank_alll_ae_H']:.3f} vs BareDel={r['bare_delivery_only_ae_H']:.3f} "
            f"(TrOnly={r['transfer_only_ae_H']:.3f}, SpOnly={r['spillover_only_ae_H']:.3f}) | "
            f"OpRank-BareDel={d['delta']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] (p={d['p_two_sided']:.4f})"
        )
        for m, bm in r["by_model"].items():
            print(f"     {m:9s}: OpRank={bm['oprank_H']:.3f} BareDel={bm['bare_delivery_H']:.3f} (meanL={bm['bd_mean_layer']:.1f}) d={bm['delta']:+.3f} (p={bm['p_two_sided']:.4f})")

    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["locate", "count_missing", "endpoints", "analyze"], required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--editor", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.stage == "locate":
        run_locate_stage(args.model, args.device)
    elif args.stage == "count_missing":
        count_missing_endpoints()
    elif args.stage == "endpoints":
        run_endpoints_stage(args.model, args.editor, args.dataset, args.device)
    elif args.stage == "analyze":
        run_analyze_stage()


if __name__ == "__main__":
    main()
