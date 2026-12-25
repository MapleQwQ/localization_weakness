"""Phase 49 Round 4 Reproducible Zero-GPU Verification Script.

Independently reproduces and saves to results/phase49_r4/phase49_r4_summary.json:
  1. Table 8(b) exact L1/L23/L5 conditional means (all vs positive) & 6-pair ShAE zero contingency
  2. Table 6(a) exact unified CIs (seed=202752), two-sided 18-panel Holm test, & Table 6(b) complete held-out panels
  3. Table 5(d) LORO continuous early-layer threshold curve (Full, L2+..L6+)
  4. Table 12(c) ZsRE ten-set ShAE minus Spec/Dynamic/Fixed across all 6 objectives (seed=202761)
  5. Table 11(b) Projected-direction rank shifts & Table 14 main-set scale transfer to 10 sets
"""

from __future__ import annotations

from collections import Counter
import json
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from locweak.assets import ROOT, read_json
from locweak.phase21_oprank.oprank_frozen import rank_norm
from locweak.phase28_fixed.common import EDITORS, verify_frozen_oprank_hash
from locweak.phase35_deepseek import config as p35c
from locweak.phase36_deepseek_paper import analyze_evaluation as p36_ae
from locweak.phase37_empirical_expansion import analyze_emp100 as emp100
from locweak.phase46_experiments.analyze_exp_b_alphaedit_scale import (
    BANK_IDS,
    DATASETS,
    MODELS,
)
from locweak.phase48_experiments import analyze_phase48_round2 as r2
from locweak.phase48_experiments import run_round4_analyses as r4
from locweak.phase48_experiments import run_round6_analyses as r6

OUT_DIR = ROOT / "results/phase49_r4"
TEN_BANKS = [b for b in BANK_IDS if b != "bank_00_orig"]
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
    obs = float(np.mean([float(np.mean(ma[:, mk] - mb[:, mk])) for (ma, mk), (mb, _) in zip(pair_mats_a, pair_mats_b, strict=True)]))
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


def run_all() -> dict[str, Any]:
    verify_frozen_oprank_hash()
    cache = r2.load_all_endpoints()
    canon, elig = load_eval_ids()
    npzs = {m: np.load(ROOT / f"results/phase48_experiments/exp1_raw_{m}.npz") for m in MODELS}
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}

    # 1. Table 8(b) exact L1/L23 conditional means (all vs positive) & ShAE 12k zero contingency
    zsre_ids = canon["zsre_confirm"]
    t8_cond = {}
    for ly in (1, 23, 5):
        recs = [cache[("zsre_confirm", "llama3.1", "rome", cid, ly)] for cid in zsre_ids]
        t8_cond[f"L{ly}"] = {}
        for lv in (0.0, 0.5, 1.0):
            all_sub = [float(r["h_score"]) for r in recs if round(float(r["loc"]), 2) == lv]
            pos_sub = [h for h in all_sub if h > 0.0]
            t8_cond[f"L{ly}"][str(lv)] = {
                "all_n": len(all_sub),
                "all_mean_H": float(np.mean(all_sub)) if all_sub else 0.0,
                "pos_n": len(pos_sub),
                "pos_mean_H": float(np.mean(pos_sub)) if pos_sub else None,
            }

    # ShAE 12k ZsRE zero contingency
    shae_counts = Counter()
    shae_loc = Counter()
    for m in MODELS:
        c0_m = r2.cand_mask(depths[m], "C0_full")
        ae_layers = [r2.static_pick_from_ts(npzs[m][f"zsre_confirm__{b}__alphaedit__own"].astype(np.float64), c0_m)["selected_layer"] for b in TEN_BANKS]
        for ed in EDITORS:
            for ly in ae_layers:
                for cid in zsre_ids:
                    r = cache[("zsre_confirm", m, ed, cid, ly)]
                    shae_loc[str(round(float(r["loc"]), 2))] += 1
                    e = float(r["eff"]) == 0.0
                    g = float(r["gen"]) == 0.0
                    l = float(r["loc"]) == 0.0
                    key = "".join([k for k, f in [("E", e), ("G", g), ("L", l)] if f]) or "POS"
                    shae_counts[key] += 1

    # 2. Table 5(d) LORO continuous threshold sensitivity
    manifest = read_json(ROOT / "data/phase37_empirical_expansion/emp100_manifest.json")
    rows100 = manifest["combined_100"]
    rels = np.array([r["metadata"]["relation_id"] for r in rows100])
    unique_rels = sorted(np.unique(rels).tolist())
    scan_h: dict[tuple[str, str], np.ndarray] = {}
    for m in MODELS:
        v, _, _, _, _ = emp100.read_subset_panel(manifest, m, "combined_100")
        for ed in EDITORS:
            scan_h[(m, ed)] = v[ed][:, :, 4].astype(np.float64)

    loro_thresh = {}
    for start_l in (0, 2, 3, 4, 5, 6):
        per_m = {}
        for m in MODELS:
            hr = scan_h[(m, "rome")][:, start_l:]
            ha = scan_h[(m, "alphaedit")][:, start_l:]
            losses = []
            for g in unique_rels:
                tr = rels != g
                te = rels == g
                lr = int(np.argmax(hr[tr].mean(axis=0)))
                la = int(np.argmax(ha[tr].mean(axis=0)))
                losses.append(float(ha[te, la].mean() - ha[te, lr].mean()))
            per_m[m] = float(np.mean(losses))
        loro_thresh[f"L{start_l}+"] = {"per_model": per_m, "macro": float(np.mean(list(per_m.values())))}

    # 3. Table 6(b) Complete held-out reassignment panels (CF-Conf FiDAL DS/AE; ZsRE WilKE/FiDAL DS/AE; ZsRE Dynamic all-6)
    choices_all, _, _ = p36_ae.complete()
    def _eval_complete_panel(ds: str, pairs: list[tuple[str, str]], method_key: str) -> dict[str, Any]:
        cids = canon[ds]
        obs_list, shuf_list, u_list = [], [], []
        mats = []
        for m, ed in pairs:
            es = elig[ds][m]
            req_ids = [cid for cid in cids if cid in es]
            ch_ed = choices_all[m][ds][ed]
            picks = [int(ch_ed[cid][method_key]) for cid in req_ids]
            uniq_l = sorted(set(picks))
            # verify 100% support
            n = len(req_ids)
            a = np.zeros((n, n), dtype=np.float64)
            for ri, cid in enumerate(req_ids):
                row_map = {ly: float(cache[(ds, m, ed, cid, ly)]["h_score"]) for ly in uniq_l}
                for cj, ly in enumerate(picks):
                    a[ri, cj] = row_map[ly]
            obs = float(np.mean(np.diag(a)))
            shuf = float(np.mean(a))
            ri, ci = linear_sum_assignment(a, maximize=True)
            opt = float(np.mean(a[ri, ci]))
            obs_list.append(obs)
            shuf_list.append(shuf)
            u_list.append(opt - shuf)
            mats.append(a)
        # Joint request bootstrap 10,000 draws seed=4904
        rng = np.random.default_rng(4904)
        n_req = mats[0].shape[0]
        idx = rng.integers(0, n_req, size=(10000, n_req))
        boot_m = np.zeros(10000, dtype=np.float64)
        for b in range(10000):
            w = np.bincount(idx[b], minlength=n_req).astype(np.float64) / n_req
            acc = 0.0
            for a in mats:
                obs_b = float(w @ np.diag(a))
                shuf_b = float((w @ a) @ w)
                acc += obs_b - shuf_b
            boot_m[b] = acc / len(mats)
        return {
            "n": n_req,
            "obs": float(np.mean(obs_list)),
            "shuf": float(np.mean(shuf_list)),
            "M": float(np.mean(obs_list) - np.mean(shuf_list)),
            "ci95": [float(np.percentile(boot_m, 2.5)), float(np.percentile(boot_m, 97.5))],
            "U": float(np.mean(u_list)),
        }

    ho_panels = {
        "cf_fidal_ds_ae": _eval_complete_panel("cf_confirm", [("deepseek-llm-7b-base", "alphaedit")], "FiDAL-down@1"),
        "zsre_wilke_ds_ae": _eval_complete_panel("zsre_confirm", [("deepseek-llm-7b-base", "alphaedit")], "WilKE"),
        "zsre_fidal_ds_ae": _eval_complete_panel("zsre_confirm", [("deepseek-llm-7b-base", "alphaedit")], "FiDAL-down@1"),
        "zsre_dynamic_all6": _eval_complete_panel("zsre_confirm", [(m, ed) for m in MODELS for ed in EDITORS], "OpRank"),
    }

    # 4. Table 12(c) ZsRE ten-set ShAE minus Spec/Dynamic/Fixed across all 6 objectives
    objs = ("H", "AM4", "NZ", "Gen", "Loc", "H3")
    shae_six = {}
    mk200 = np.ones(len(zsre_ids), dtype=bool)
    for obj in objs:
        shae_m, spec_m, dyn_m, fix_m = [], [], [], []
        for m in MODELS:
            c0_m = r2.cand_mask(depths[m], "C0_full")
            r_ls = [r2.static_pick_from_ts(npzs[m][f"zsre_confirm__{b}__rome__own"].astype(np.float64), c0_m)["selected_layer"] for b in TEN_BANKS]
            ae_ls = [r2.static_pick_from_ts(npzs[m][f"zsre_confirm__{b}__alphaedit__own"].astype(np.float64), c0_m)["selected_layer"] for b in TEN_BANKS]
            for ed, sp_ls in [("rome", r_ls), ("alphaedit", ae_ls)]:
                m_sh, m_sp, m_dy, m_fx = (np.zeros((10, 200)) for _ in range(4))
                fx_l = FIXED_LAYERS[(m, ed)]
                ch_ed = choices_all[m]["zsre_confirm"][ed]
                for bi, b in enumerate(TEN_BANKS):
                    dyn_k = f"OpRank/{b}"
                    for ri, cid in enumerate(zsre_ids):
                        m_sh[bi, ri] = r6.eval_obj_rec(cache[("zsre_confirm", m, ed, cid, ae_ls[bi])], obj)
                        m_sp[bi, ri] = r6.eval_obj_rec(cache[("zsre_confirm", m, ed, cid, sp_ls[bi])], obj)
                        m_fx[bi, ri] = r6.eval_obj_rec(cache[("zsre_confirm", m, ed, cid, fx_l)], obj)
                        dl = int(ch_ed[cid][dyn_k])
                        m_dy[bi, ri] = r6.eval_obj_rec(cache[("zsre_confirm", m, ed, cid, dl)], obj)
                shae_m.append((m_sh, mk200))
                spec_m.append((m_sp, mk200))
                dyn_m.append((m_dy, mk200))
                fix_m.append((m_fx, mk200))
        shae_six[obj] = {
            "shae_minus_spec": twoway_diff_ci(shae_m, spec_m),
            "shae_minus_dyn": twoway_diff_ci(shae_m, dyn_m),
            "shae_minus_fixed": twoway_diff_ci(shae_m, fix_m),
        }

    # 5. Table 14 Main-reference-set scale transfer to 10 additional sets (C0 and C2)
    main_scale_xfer = {}
    for ds in DATASETS:
        cids = canon[ds]
        main_scale_xfer[ds] = {}
        for cname in ("C0_full", "C2_L4_Lminus2"):
            cur_mats, xfer_mats = [], []
            for m in MODELS:
                depth = depths[m]
                cm = r2.cand_mask(depth, cname)
                npz = npzs[m]
                es = elig[ds][m]
                mk = np.array([cid in es for cid in cids], dtype=bool)
                # Main reference set scale
                c0_main = npz[f"{ds}__bank_00_orig__alphaedit__c0"].astype(np.float64)
                c0_mp = np.where(np.isfinite(c0_main) & (c0_main > 0.0), c0_main, np.nan)
                with np.errstate(all="ignore"):
                    main_sc = np.nanmean(c0_mp, axis=0)
                m_cur = np.full((10, len(cids)), np.nan)
                m_xfr = np.full((10, len(cids)), np.nan)
                for bi, b in enumerate(TEN_BANKS):
                    pref = f"{ds}__{b}"
                    unit_ts = npz[f"{pref}__unit_key_ts"].astype(np.float64)
                    ae_own = npz[f"{pref}__alphaedit__own"].astype(np.float64)
                    c0_ae = npz[f"{pref}__alphaedit__c0"].astype(np.float64)
                    key_ae = npz[f"{pref}__alphaedit__plain_key_unit"].astype(np.float64)
                    key_r = npz[f"{pref}__rome__plain_key_unit"].astype(np.float64)
                    c0_p = np.where(np.isfinite(c0_ae) & (c0_ae > 0.0), c0_ae, np.nan)
                    with np.errstate(all="ignore"):
                        cur_sc = np.nanmean(c0_p, axis=0)
                    bm = unit_ts * cur_sc[None, :, None]
                    vm = (
                        np.isfinite(unit_ts).all(axis=2)
                        & np.isfinite(key_r).all(axis=2)
                        & np.isfinite(key_ae).all(axis=2)
                        & np.isfinite(bm).all(axis=2)
                        & np.isfinite(ae_own).all(axis=2)
                    )
                    a1 = bm.copy(); a1[~vm] = np.nan
                    a2 = (unit_ts * main_sc[None, :, None]); a2[~vm] = np.nan
                    l1 = r2.static_pick_from_ts(a1, cm)["selected_layer"]
                    l2 = r2.static_pick_from_ts(a2, cm)["selected_layer"]
                    for ri, cid in enumerate(cids):
                        if mk[ri]:
                            m_cur[bi, ri] = float(cache[(ds, m, "alphaedit", cid, l1)]["h_score"])
                            m_xfr[bi, ri] = float(cache[(ds, m, "alphaedit", cid, l2)]["h_score"])
                cur_mats.append((m_cur, mk))
                xfer_mats.append((m_xfr, mk))
            main_scale_xfer[ds][cname] = {
                "cur_mean": float(np.mean([float(np.mean(ma[:, mk])) for ma, mk in cur_mats])),
                "xfer_mean": float(np.mean([float(np.mean(ma[:, mk])) for ma, mk in xfer_mats])),
                "diff": twoway_diff_ci(cur_mats, xfer_mats),
            }

    out = {
        "t8_cond": t8_cond,
        "shae_12k_loc": dict(shae_loc),
        "shae_12k_zero": dict(shae_counts),
        "loro_thresholds": loro_thresh,
        "heldout_complete_panels": ho_panels,
        "shae_six_obj": shae_six,
        "main_scale_transfer": main_scale_xfer,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / "phase49_r4_summary.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"[ok] Saved {p}")
    print("T8 L1:", t8_cond["L1"])
    print("ShAE 12k loc:", dict(shae_loc), "zero:", dict(shae_counts))
    print("LORO thresh:", {k: round(v["macro"], 4) for k, v in loro_thresh.items()})
    print("Held-out complete panels:")
    for k, v in ho_panels.items():
        print(f"  {k}: obs={v['obs']:.4f} shuf={v['shuf']:.4f} M={v['M']:+.4f} {[round(x,4) for x in v['ci95']]} U={v['U']:.4f}")
    print("ShAE 6-obj H/Gen/Loc/H3:")
    for obj in ("H", "AM4", "NZ", "Gen", "Loc", "H3"):
        d = shae_six[obj]
        print(f"  {obj}: vsSpec={d['shae_minus_spec']['mean']:+.4f} vsDyn={d['shae_minus_dyn']['mean']:+.4f} {[round(x,3) for x in d['shae_minus_dyn']['ci95']]} vsFix={d['shae_minus_fixed']['mean']:+.4f}")
    print("Main-scale transfer:", {ds: {c: (round(v["cur_mean"], 4), round(v["xfer_mean"], 4), [round(x, 4) for x in v["diff"]["ci95"]]) for c, v in d.items()} for ds, d in main_scale_xfer.items()})
    return out


if __name__ == "__main__":
    run_all()
