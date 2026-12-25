"""Phase 49 Round 2 Reproducible Zero-GPU Analyses (Packages A, B, C).

Writes strictly to results/phase49_r2/phase49_r2_summary.json; never overwrites
historical Phase 48 summaries or frozen assets.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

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
from locweak.phase48_experiments import run_round6_analyses as r6

OUT_DIR = ROOT / "results/phase49_r2"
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
REL_PRESET_LAYERS = {
    ("deepseek-llm-7b-base", "rome"): 5,
    ("deepseek-llm-7b-base", "alphaedit"): 6,
    ("llama3.1", "rome"): 5,
    ("llama3.1", "alphaedit"): 6,
    ("qwen3-8B", "rome"): 6,
    ("qwen3-8B", "alphaedit"): 7,
}


def load_eval_ids() -> tuple[dict[str, list[str]], dict[str, dict[str, set[str]]]]:
    """Return canonical 200 request IDs per dataset and eligible ID sets per (ds, model)."""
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


def get_h_matrix(
    cache: dict[tuple[str, str, str, str, int], dict[str, Any]],
    ds: str,
    model: str,
    editor: str,
    canon_ids: list[str],
    elig_set: set[str],
    layers_by_bank: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Build [B, N] H matrix (NaN for ineligible) and [N] eligibility mask."""
    n_b = len(layers_by_bank)
    n_r = len(canon_ids)
    mat = np.full((n_b, n_r), np.nan, dtype=np.float64)
    mask = np.array([cid in elig_set for cid in canon_ids], dtype=bool)
    for bi, layer in enumerate(layers_by_bank):
        for ri, cid in enumerate(canon_ids):
            if not mask[ri]:
                continue
            rec = cache.get((ds, model, editor, cid, int(layer)))
            if rec is None:
                raise KeyError(f"Missing endpoint: {(ds, model, editor, cid, int(layer))}")
            mat[bi, ri] = float(rec["h_score"])
    return mat, mask


def twoway_diff_ci(
    pair_mats_a: list[tuple[np.ndarray, np.ndarray]],
    pair_mats_b: list[tuple[np.ndarray, np.ndarray]],
    draws: int = 10000,
    seed: int = 202761,
) -> dict[str, Any]:
    """Shared-index two-way resampling over banks and request IDs across pairs."""
    n_b, n_r = pair_mats_a[0][0].shape
    rng = np.random.default_rng(seed)
    # Observed equal-weight macro over pairs
    obs_pairs = []
    for (ma, mask), (mb, _) in zip(pair_mats_a, pair_mats_b, strict=True):
        obs_pairs.append(float(np.mean(ma[:, mask] - mb[:, mask])))
    obs = float(np.mean(obs_pairs))

    # Pre-replace NaN with 0 and track integer eligibility weights
    diffs = []
    masks = []
    for (ma, mask), (mb, _) in zip(pair_mats_a, pair_mats_b, strict=True):
        d = np.where(mask[None, :], ma - mb, 0.0)
        diffs.append(d)
        masks.append(mask.astype(np.float64))

    b_idx = rng.integers(0, n_b, size=(draws, n_b))
    r_idx = rng.integers(0, n_r, size=(draws, n_r))

    # Efficient vectorized draw via frequency weights
    boot = np.zeros(draws, dtype=np.float64)
    for bi_draw in range(draws):
        bw = np.bincount(b_idx[bi_draw], minlength=n_b).astype(np.float64) / n_b
        rw = np.bincount(r_idx[bi_draw], minlength=n_r).astype(np.float64)
        acc = 0.0
        for d, m in zip(diffs, masks, strict=True):
            w_eff = rw * m
            denom = float(w_eff.sum())
            if denom <= 0:
                continue
            acc += float((bw @ d) @ w_eff) / denom
        boot[bi_draw] = acc / len(diffs)
    return {
        "mean": obs,
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "per_pair": obs_pairs,
    }


def _pick_single_channel(arr: np.ndarray, mask_l: np.ndarray, negate: bool = False) -> dict[str, Any]:
    """Static voting using a single scalar channel [M, L] (for T-only or B-only)."""
    a = arr.astype(np.float64).copy()
    if negate:
        a = -a
    a[:, ~mask_l] = np.nan
    picks = []
    ranks_all = np.full_like(a, np.nan)
    for i in range(a.shape[0]):
        row = a[i]
        r = rank_norm(row)
        ranks_all[i] = r
        good = np.where(np.isfinite(r))[0]
        if len(good) == 0:
            continue
        best_val = np.max(r[good])
        best_l = int(good[np.where(r[good] == best_val)[0][0]])
        picks.append(best_l)
    means = [float(np.nanmean(ranks_all[:, l])) if np.isfinite(ranks_all[:, l]).any() else -1e9 for l in range(a.shape[1])]
    cnt = Counter(picks)
    max_c = max(cnt.values())
    tied = [l for l, c in cnt.items() if c == max_c]
    sel = sorted(tied, key=lambda l: (-means[l], l))[0]
    return {"selected_layer": int(sel), "top1_votes": int(cnt[sel]), "picks": [int(x) for x in picks]}


def run_all() -> dict[str, Any]:
    verify_frozen_oprank_hash()
    cache = r2.load_all_endpoints()
    canon, elig = load_eval_ids()
    npzs = {m: np.load(ROOT / f"results/phase48_experiments/exp1_raw_{m}.npz") for m in MODELS}
    depths = {m: int(npzs[m]["cf_confirm__bank_00_orig__alphaedit__c0"].shape[1]) for m in MODELS}

    # Load 100-request empirical scan panels
    manifest = read_json(ROOT / "data/phase37_empirical_expansion/emp100_manifest.json")
    rows100 = manifest["combined_100"]
    rels = np.array([r["metadata"]["relation_id"] for r in rows100])
    unique_rels = sorted(np.unique(rels).tolist())
    scan_h: dict[tuple[str, str], np.ndarray] = {}
    for m in MODELS:
        v, _, _, _, _ = emp100.read_subset_panel(manifest, m, "combined_100")
        for ed in EDITORS:
            scan_h[(m, ed)] = v[ed][:, :, 4].astype(np.float64)

    # Scan-best per pair
    scan_best = {pair: int(np.argmax(scan_h[pair].mean(axis=0))) for pair in PAIRS}
    scan_best_l4 = {pair: int(4 + np.argmax(scan_h[pair][:, 4:].mean(axis=0))) for pair in PAIRS}
    scan_random_no_last = float(np.mean([scan_h[pair][:, :-1].mean() for pair in PAIRS]))
    scan_random_all = float(np.mean([scan_h[pair].mean() for pair in PAIRS]))

    # =========================================================================
    # PACKAGE A & B: Held-out 10-set strategy comparisons & 2x3 Direction x Scale
    # =========================================================================
    pkg_a: dict[str, Any] = {
        "scan_best_layers": {f"{m}/{ed}": scan_best[(m, ed)] for m, ed in PAIRS},
        "scan_best_l4_layers": {f"{m}/{ed}": scan_best_l4[(m, ed)] for m, ed in PAIRS},
        "scan_random_all": scan_random_all,
        "scan_random_no_last": scan_random_no_last,
        "datasets": {},
    }
    pkg_b: dict[str, Any] = {"direction_scale_c0": {}, "rank_shifts_c0": {}, "probe_ablations": {}}

    # Precompute bank picks for Full, Simplified, Unit+L4+, and 2x3 AE controls
    for ds in DATASETS:
        cids = canon[ds]
        full_mats, simp_mats, unit_l4_mats, fixed_mats, rel_mats, scan_mats = [], [], [], [], [], []
        ae_2x3_mats: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
            k: [] for k in ("bare_unit", "proj_unit", "bare_mean", "proj_mean", "bare_native", "proj_native")
        }
        ae_c1_mats: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
            k: [] for k in ("bare_unit", "bare_mean", "bare_native", "proj_native")
        }
        ae_probes_c0: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
            k: [] for k in ("full", "t_only", "bare_t_b")
        }
        ae_probes_c2: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
            k: [] for k in ("full", "t_only", "b_only", "bare_t_b")
        }

        rank_shift_rows = {}
        t_only_c0_llama_layers = []

        for m in MODELS:
            depth = depths[m]
            npz = npzs[m]
            c0_m = r2.cand_mask(depth, "C0_full")
            c1_m = r2.cand_mask(depth, "C1_L4plus")
            c2_m = r2.cand_mask(depth, "C2_L4_Lminus2")

            # Rank shift accumulators (Key-R -> Key-AE on C0)
            dt_early, db_early, dt_late, db_late = [], [], [], []
            votes_early_r, votes_early_ae = 0, 0

            # Per-editor layer lists across 10 banks
            full_r_l, full_ae_l = [], []
            unit_r_l, unit_ae_l4_l = [], []
            ae_2x3_l: dict[str, list[int]] = {k: [] for k in ae_2x3_mats}
            ae_c1_l: dict[str, list[int]] = {k: [] for k in ae_c1_mats}
            ae_p_c0_l: dict[str, list[int]] = {k: [] for k in ae_probes_c0}
            ae_p_c2_l: dict[str, list[int]] = {k: [] for k in ae_probes_c2}

            for b in TEN_BANKS:
                pref = f"{ds}__{b}"
                unit_ts = npz[f"{pref}__unit_key_ts"].astype(np.float64)
                ae_own = npz[f"{pref}__alphaedit__own"].astype(np.float64)
                r_own = npz[f"{pref}__rome__own"].astype(np.float64)
                c0_ae = npz[f"{pref}__alphaedit__c0"].astype(np.float64)
                key_ae = npz[f"{pref}__alphaedit__plain_key_unit"].astype(np.float64)
                key_r = npz[f"{pref}__rome__plain_key_unit"].astype(np.float64)

                # MeanSc on bank
                c0_pos = np.where(np.isfinite(c0_ae) & (c0_ae > 0.0), c0_ae, np.nan)
                with np.errstate(all="ignore"):
                    layer_mean_c0 = np.nanmean(c0_pos, axis=0)
                bare_mean = np.full_like(unit_ts, np.nan)
                proj_unit = np.full_like(ae_own, np.nan)
                proj_mean = np.full_like(ae_own, np.nan)
                for l in range(depth):
                    if np.isfinite(layer_mean_c0[l]) and layer_mean_c0[l] > 0.0:
                        bare_mean[:, l, :] = unit_ts[:, l, :] * layer_mean_c0[l]
                ok_c0 = np.isfinite(c0_ae) & (c0_ae > 0.0)
                proj_unit[ok_c0] = ae_own[ok_c0] / c0_ae[ok_c0, None]
                for l in range(depth):
                    if np.isfinite(layer_mean_c0[l]) and layer_mean_c0[l] > 0.0:
                        ok_l = ok_c0[:, l]
                        proj_mean[ok_l, l, :] = proj_unit[ok_l, l, :] * layer_mean_c0[l]

                bare_t_b = ae_own.copy()
                bare_t_b[:, :, 0] = np.where(np.isfinite(c0_ae), c0_ae, np.nan)

                # Common 5-way valid mask (exact same as Round 6!) + verify proj_unit/proj_mean finite
                valid_5way = (
                    np.isfinite(unit_ts).all(axis=2)
                    & np.isfinite(key_r).all(axis=2)
                    & np.isfinite(key_ae).all(axis=2)
                    & np.isfinite(bare_mean).all(axis=2)
                    & np.isfinite(ae_own).all(axis=2)
                    & np.isfinite(proj_unit).all(axis=2)
                    & np.isfinite(proj_mean).all(axis=2)
                )

                def _apply_vm(arr: np.ndarray) -> np.ndarray:
                    out = arr.copy()
                    out[~valid_5way] = np.nan
                    return out

                # Full (native per-editor)
                full_r_l.append(r2.static_pick_from_ts(r_own, c0_m)["selected_layer"])
                full_ae_l.append(r2.static_pick_from_ts(ae_own, c0_m)["selected_layer"])
                unit_r_l.append(r2.static_pick_from_ts(unit_ts, c0_m)["selected_layer"])
                unit_ae_l4_l.append(r2.static_pick_from_ts(unit_ts, c1_m)["selected_layer"])

                # 2x3 Direction x Scale on C0 with exact common valid mask
                ae_2x3_l["bare_unit"].append(r2.static_pick_from_ts(_apply_vm(unit_ts), c0_m)["selected_layer"])
                ae_2x3_l["proj_unit"].append(r2.static_pick_from_ts(_apply_vm(proj_unit), c0_m)["selected_layer"])
                ae_2x3_l["bare_mean"].append(r2.static_pick_from_ts(_apply_vm(bare_mean), c0_m)["selected_layer"])
                ae_2x3_l["proj_mean"].append(r2.static_pick_from_ts(_apply_vm(proj_mean), c0_m)["selected_layer"])
                ae_2x3_l["bare_native"].append(r2.static_pick_from_ts(_apply_vm(key_ae), c0_m)["selected_layer"])
                ae_2x3_l["proj_native"].append(r2.static_pick_from_ts(_apply_vm(ae_own), c0_m)["selected_layer"])

                # C1 MeanSc vs Unit
                ae_c1_l["bare_unit"].append(r2.static_pick_from_ts(_apply_vm(unit_ts), c1_m)["selected_layer"])
                ae_c1_l["bare_mean"].append(r2.static_pick_from_ts(_apply_vm(bare_mean), c1_m)["selected_layer"])
                ae_c1_l["bare_native"].append(r2.static_pick_from_ts(_apply_vm(key_ae), c1_m)["selected_layer"])
                ae_c1_l["proj_native"].append(r2.static_pick_from_ts(_apply_vm(ae_own), c1_m)["selected_layer"])

                # Probe ablations on C0 and C2 (using ae_own native mask)
                ae_p_c0_l["full"].append(r2.static_pick_from_ts(ae_own, c0_m)["selected_layer"])
                t_c0_pick = _pick_single_channel(ae_own[:, :, 0], c0_m, negate=False)["selected_layer"]
                ae_p_c0_l["t_only"].append(t_c0_pick)
                if m == "llama3.1":
                    t_only_c0_llama_layers.append(t_c0_pick)
                ae_p_c0_l["bare_t_b"].append(r2.static_pick_from_ts(bare_t_b, c0_m)["selected_layer"])

                ae_p_c2_l["full"].append(r2.static_pick_from_ts(ae_own, c2_m)["selected_layer"])
                ae_p_c2_l["t_only"].append(_pick_single_channel(ae_own[:, :, 0], c2_m, negate=False)["selected_layer"])
                ae_p_c2_l["b_only"].append(_pick_single_channel(ae_own[:, :, 1], c2_m, negate=True)["selected_layer"])
                ae_p_c2_l["bare_t_b"].append(r2.static_pick_from_ts(bare_t_b, c2_m)["selected_layer"])

                # Rank shifts Key-R -> Key-AE on C0
                kr_vm = _apply_vm(key_r)
                ka_vm = _apply_vm(key_ae)
                for i in range(kr_vm.shape[0]):
                    rt_r = rank_norm(kr_vm[i, :, 0])
                    rb_r = rank_norm(-kr_vm[i, :, 1])
                    rt_a = rank_norm(ka_vm[i, :, 0])
                    rb_a = rank_norm(-ka_vm[i, :, 1])
                    s_r = rt_r + rb_r
                    s_a = rt_a + rb_a
                    if int(np.nanargmax(s_r)) < 4:
                        votes_early_r += 1
                    if int(np.nanargmax(s_a)) < 4:
                        votes_early_ae += 1
                    dt_early.append(float(np.nanmean(rt_a[:4] - rt_r[:4])))
                    db_early.append(float(np.nanmean(rb_a[:4] - rb_r[:4])))
                    dt_late.append(float(np.nanmean(rt_a[4:] - rt_r[4:])))
                    db_late.append(float(np.nanmean(rb_a[4:] - rb_r[4:])))

            rank_shift_rows[m] = {
                "early_dR_T": float(np.mean(dt_early)),
                "early_dR_negB": float(np.mean(db_early)),
                "late_dR_T": float(np.mean(dt_late)),
                "late_dR_negB": float(np.mean(db_late)),
                "early_votes_key_r": int(votes_early_r),
                "early_votes_key_ae": int(votes_early_ae),
            }

            # Assemble 6-pair matrices (ROME, then AE)
            es = elig[ds][m]
            for ed, f_l, s_l, u_l in [
                ("rome", full_r_l, unit_r_l, unit_r_l),
                ("alphaedit", full_ae_l, ae_2x3_l["bare_mean"], unit_ae_l4_l),
            ]:
                full_mats.append(get_h_matrix(cache, ds, m, ed, cids, es, f_l))
                simp_mats.append(get_h_matrix(cache, ds, m, ed, cids, es, s_l))
                unit_l4_mats.append(get_h_matrix(cache, ds, m, ed, cids, es, u_l))
                fixed_mats.append(get_h_matrix(cache, ds, m, ed, cids, es, [FIXED_LAYERS[(m, ed)]] * 10))
                rel_mats.append(get_h_matrix(cache, ds, m, ed, cids, es, [REL_PRESET_LAYERS[(m, ed)]] * 10))
                scan_mats.append(get_h_matrix(cache, ds, m, ed, cids, es, [scan_best[(m, ed)]] * 10))

            for k in ae_2x3_mats:
                ae_2x3_mats[k].append(get_h_matrix(cache, ds, m, "alphaedit", cids, es, ae_2x3_l[k]))
            for k in ae_c1_mats:
                ae_c1_mats[k].append(get_h_matrix(cache, ds, m, "alphaedit", cids, es, ae_c1_l[k]))
            for k in ae_probes_c0:
                ae_probes_c0[k].append(get_h_matrix(cache, ds, m, "alphaedit", cids, es, ae_p_c0_l[k]))
            for k in ae_probes_c2:
                ae_probes_c2[k].append(get_h_matrix(cache, ds, m, "alphaedit", cids, es, ae_p_c2_l[k]))

        # Summarize Package A for ds
        def _macro_mean(mlist):
            return float(np.mean([float(np.mean(ma[:, mk])) for ma, mk in mlist]))

        pkg_a["datasets"][ds] = {
            "means": {
                "Fixed": _macro_mean(fixed_mats),
                "RelativePreset": _macro_mean(rel_mats),
                "UnitEarlyExcl": _macro_mean(unit_l4_mats),
                "ScanBest": _macro_mean(scan_mats),
                "Simplified": _macro_mean(simp_mats),
                "Full": _macro_mean(full_mats),
            },
            "full_minus_fixed": twoway_diff_ci(full_mats, fixed_mats),
            "full_minus_rel_preset": twoway_diff_ci(full_mats, rel_mats),
            "full_minus_unit_l4": twoway_diff_ci(full_mats, unit_l4_mats),
            "full_minus_scan_best": twoway_diff_ci(full_mats, scan_mats),
            "full_minus_simplified": twoway_diff_ci(full_mats, simp_mats),
            "per_pair_full_minus_scan": [
                twoway_diff_ci([full_mats[i]], [scan_mats[i]]) for i in range(6)
            ],
            "per_pair_full_minus_unit_l4": [
                twoway_diff_ci([full_mats[i]], [unit_l4_mats[i]]) for i in range(6)
            ],
            "ae_meansc_minus_unit_c0": twoway_diff_ci(ae_2x3_mats["bare_mean"], ae_2x3_mats["bare_unit"]),
            "ae_meansc_minus_unit_c1": twoway_diff_ci(ae_c1_mats["bare_mean"], ae_c1_mats["bare_unit"]),
            "ae_meansc_minus_unit_c1_no_llama": twoway_diff_ci(
                [ae_c1_mats["bare_mean"][0], ae_c1_mats["bare_mean"][2]],
                [ae_c1_mats["bare_unit"][0], ae_c1_mats["bare_unit"][2]],
            ),
        }

        # Summarize Package B for ds
        # Interaction I = (H_{P,A} - H_{P,U}) - (H_{K,A} - H_{K,U})
        inter_nat = [
            ((ae_2x3_mats["proj_native"][i][0] - ae_2x3_mats["proj_unit"][i][0]), ae_2x3_mats["proj_native"][i][1])
            for i in range(3)
        ]
        inter_nat_b = [
            ((ae_2x3_mats["bare_native"][i][0] - ae_2x3_mats["bare_unit"][i][0]), ae_2x3_mats["bare_native"][i][1])
            for i in range(3)
        ]
        inter_mean = [
            ((ae_2x3_mats["proj_mean"][i][0] - ae_2x3_mats["proj_unit"][i][0]), ae_2x3_mats["proj_mean"][i][1])
            for i in range(3)
        ]
        inter_mean_b = [
            ((ae_2x3_mats["bare_mean"][i][0] - ae_2x3_mats["bare_unit"][i][0]), ae_2x3_mats["bare_mean"][i][1])
            for i in range(3)
        ]

        pkg_b["direction_scale_c0"][ds] = {
            "means": {k: _macro_mean(v) for k, v in ae_2x3_mats.items()},
            "proj_minus_bare_unit": twoway_diff_ci(ae_2x3_mats["proj_unit"], ae_2x3_mats["bare_unit"]),
            "proj_minus_bare_mean": twoway_diff_ci(ae_2x3_mats["proj_mean"], ae_2x3_mats["bare_mean"]),
            "proj_minus_bare_native": twoway_diff_ci(ae_2x3_mats["proj_native"], ae_2x3_mats["bare_native"]),
            "interaction_native_vs_unit": twoway_diff_ci(inter_nat, inter_nat_b),
            "interaction_mean_vs_unit": twoway_diff_ci(inter_mean, inter_mean_b),
        }
        pkg_b["rank_shifts_c0"][ds] = rank_shift_rows
        pkg_b["probe_ablations"][ds] = {
            "c0_means": {k: _macro_mean(v) for k, v in ae_probes_c0.items()},
            "c0_full_minus_t_only": twoway_diff_ci(ae_probes_c0["full"], ae_probes_c0["t_only"]),
            "c0_t_only_llama_layers": dict(Counter(t_only_c0_llama_layers)),
            "c2_means": {k: _macro_mean(v) for k, v in ae_probes_c2.items()},
            "c2_full_minus_t_only": twoway_diff_ci(ae_probes_c2["full"], ae_probes_c2["t_only"]),
            "c2_full_minus_b_only": twoway_diff_ci(ae_probes_c2["full"], ae_probes_c2["b_only"]),
            "c2_full_minus_bare_t_b": twoway_diff_ci(ae_probes_c2["full"], ae_probes_c2["bare_t_b"]),
        }

    # =========================================================================
    # PACKAGE C: Leave-one-relation-out & Leave-one-model-out influence + 10-set per-model
    # =========================================================================
    _, loc_picks = r4._load_all_900_locator_scores(manifest)  # dict[m][loc] -> (100,) int layers
    loc_names = ("CT", "WilKE", "FiDAL-down@1")

    def _compute_shuffle_and_loro(keep_mask: np.ndarray, models_sub: list[str]) -> dict[str, float]:
        r_sub = rels[keep_mask]
        u_sub = sorted(np.unique(r_sub).tolist())
        # Shuffle
        gm_all, wr_all, gm_r, gm_ae = [], [], [], []
        for m in models_sub:
            for ed in EDITORS:
                h_sub = scan_h[(m, ed)][keep_mask]
                for loc in loc_names:
                    p_sub = loc_picks[m][loc][keep_mask]
                    gm, _, wr = r4._within_rel_matching(h_sub, p_sub, r_sub)
                    gm_all.append(gm)
                    wr_all.append(wr)
                    if ed == "rome":
                        gm_r.append(gm)
                    else:
                        gm_ae.append(gm)
        # LORO cross-editor transfer with full re-selection
        r2ae_full, ae2r_full, r2ae_l4 = [], [], []
        for m in models_sub:
            hr = scan_h[(m, "rome")][keep_mask]
            ha = scan_h[(m, "alphaedit")][keep_mask]
            for g in u_sub:
                tr = r_sub != g
                te = r_sub == g
                lr = int(np.argmax(hr[tr].mean(axis=0)))
                la = int(np.argmax(ha[tr].mean(axis=0)))
                r2ae_full.append(float(ha[te, la].mean() - ha[te, lr].mean()))
                ae2r_full.append(float(hr[te, lr].mean() - hr[te, la].mean()))
                lr4 = int(4 + np.argmax(hr[tr, 4:].mean(axis=0)))
                la4 = int(4 + np.argmax(ha[tr, 4:].mean(axis=0)))
                r2ae_l4.append(float(ha[te, la4].mean() - ha[te, lr4].mean()))
        r2ae_m = float(np.mean(r2ae_full))
        ae2r_m = float(np.mean(ae2r_full))
        l4_m = float(np.mean(r2ae_l4))
        return {
            "global_matching": float(np.mean(gm_all)),
            "within_rel_matching": float(np.mean(wr_all)),
            "rome_matching": float(np.mean(gm_r)),
            "ae_matching": float(np.mean(gm_ae)),
            "r_to_ae_loss": r2ae_m,
            "ae_to_r_loss": ae2r_m,
            "asymmetry": r2ae_m - ae2r_m,
            "r_to_ae_l4_loss": l4_m,
            "early_reduction": r2ae_m - l4_m,
        }

    all_mask = np.ones(len(rows100), dtype=bool)
    base_inf = _compute_shuffle_and_loro(all_mask, MODELS)
    drop_rel_inf = {g: _compute_shuffle_and_loro(rels != g, MODELS) for g in unique_rels}
    drop_mod_inf = {m: _compute_shuffle_and_loro(all_mask, [x for x in MODELS if x != m]) for m in MODELS}
    rel_ranges = {
        k: [min(v[k] for v in drop_rel_inf.values()), max(v[k] for v in drop_rel_inf.values())]
        for k in base_inf
    }

    # Ten-set per-model decomposition & drop-Llama (Spec, ShAE, Fixed, Dynamic)
    # Load dynamic per-request picks from phase21_oprank / phase35_deepseek or round6 summary
    r6_sum = read_json(ROOT / "results/phase48_experiments/phase48_round6_summary.json")
    ten_model_decomp: dict[str, Any] = {}
    drop_llama_ten: dict[str, Any] = {}

    for ds in DATASETS:
        cids = canon[ds]
        ten_model_decomp[ds] = {}
        # Build Spec, ShAE, Fixed matrices for each model (2 editors each)
        spec_by_m, shae_by_m, fix_by_m, dyn_by_m = {}, {}, {}, {}
        for m in MODELS:
            npz = npzs[m]
            c0_m = r2.cand_mask(depths[m], "C0_full")
            es = elig[ds][m]
            r_layers = [r2.static_pick_from_ts(npz[f"{ds}__{b}__rome__own"].astype(np.float64), c0_m)["selected_layer"] for b in TEN_BANKS]
            ae_layers = [r2.static_pick_from_ts(npz[f"{ds}__{b}__alphaedit__own"].astype(np.float64), c0_m)["selected_layer"] for b in TEN_BANKS]

            spec_by_m[m] = [
                get_h_matrix(cache, ds, m, "rome", cids, es, r_layers),
                get_h_matrix(cache, ds, m, "alphaedit", cids, es, ae_layers),
            ]
            shae_by_m[m] = [
                get_h_matrix(cache, ds, m, "rome", cids, es, ae_layers),
                get_h_matrix(cache, ds, m, "alphaedit", cids, es, ae_layers),
            ]
            fix_by_m[m] = [
                get_h_matrix(cache, ds, m, "rome", cids, es, [FIXED_LAYERS[(m, "rome")]] * 10),
                get_h_matrix(cache, ds, m, "alphaedit", cids, es, [FIXED_LAYERS[(m, "alphaedit")]] * 10),
            ]

            # Dynamic OpRank picks across 10 banks (from multibank JSONL)
            dyn_layers_ed: dict[str, list[list[int]]] = {"rome": [], "alphaedit": []}
            mb_path = (
                ROOT / f"results/phase35_deepseek/multibank/oprank_dynamic_{ds}.jsonl"
                if m == "deepseek-llm-7b-base"
                else ROOT / f"results/phase21_oprank/multibank/oprank_dynamic_{ds}_{m}.jsonl"
            )
            by_bed: dict[tuple[str, str, str], int] = {}
            if mb_path.exists():
                for line in mb_path.read_text().splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    by_bed[(rec["bank_id"], rec["editor"], str(rec["case_id"]))] = int(rec["selected_layer"])
            # Assemble [10, N] directly for Dynamic if available
            dyn_m_list = []
            for ed in EDITORS:
                mat = np.full((10, len(cids)), np.nan, dtype=np.float64)
                mk = np.array([cid in es for cid in cids], dtype=bool)
                for bi, b in enumerate(TEN_BANKS):
                    for ri, cid in enumerate(cids):
                        if not mk[ri]:
                            continue
                        ly = by_bed.get((b, ed, cid))
                        if ly is not None:
                            mat[bi, ri] = float(cache[(ds, m, ed, cid, ly)]["h_score"])
                dyn_m_list.append((mat, mk))
            dyn_by_m[m] = dyn_m_list

            # Per-model submetrics (H, Gen, Loc, Zero%) for Fixed, Spec, ShAE
            def _submetrics_for(ed_layers_map: dict[str, list[int]]) -> dict[str, float]:
                hs, gs, ls, zs = [], [], [], []
                for ed, llist in ed_layers_map.items():
                    h_ed, g_ed, l_ed, z_ed = [], [], [], []
                    for ly in llist:
                        for cid in cids:
                            if cid not in es:
                                continue
                            rec = cache[(ds, m, ed, cid, int(ly))]
                            h_ed.append(float(rec["h_score"]))
                            g_ed.append(float(rec["gen"]))
                            l_ed.append(float(rec["loc"]))
                            z_ed.append(1.0 if float(rec["h_score"]) == 0.0 else 0.0)
                    hs.append(float(np.mean(h_ed)))
                    gs.append(float(np.mean(g_ed)))
                    ls.append(float(np.mean(l_ed)))
                    zs.append(100.0 * float(np.mean(z_ed)))
                return {"H": float(np.mean(hs)), "Gen": float(np.mean(gs)), "Loc": float(np.mean(ls)), "Zero_pct": float(np.mean(zs))}

            ten_model_decomp[ds][m] = {
                "Fixed": _submetrics_for({"rome": [FIXED_LAYERS[(m, "rome")]] * 10, "alphaedit": [FIXED_LAYERS[(m, "alphaedit")]] * 10}),
                "Spec": _submetrics_for({"rome": r_layers, "alphaedit": ae_layers}),
                "ShAE": _submetrics_for({"rome": ae_layers, "alphaedit": ae_layers}),
            }

        # Drop-Llama ten-set comparisons
        no_ll_spec = spec_by_m["deepseek-llm-7b-base"] + spec_by_m["qwen3-8B"]
        no_ll_fix = fix_by_m["deepseek-llm-7b-base"] + fix_by_m["qwen3-8B"]
        no_ll_shae = shae_by_m["deepseek-llm-7b-base"] + shae_by_m["qwen3-8B"]
        drop_llama_ten[ds] = {
            "spec_minus_fixed": twoway_diff_ci(no_ll_spec, no_ll_fix),
            "spec_minus_shae": twoway_diff_ci(no_ll_spec, no_ll_shae),
        }

    pkg_c = {
        "scan_base": base_inf,
        "scan_drop_relation_ranges": rel_ranges,
        "scan_drop_relation_detail": drop_rel_inf,
        "scan_drop_model": drop_mod_inf,
        "ten_set_per_model": ten_model_decomp,
        "ten_set_drop_llama": drop_llama_ten,
    }

    out = {"package_a": pkg_a, "package_b": pkg_b, "package_c": pkg_c}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "phase49_r2_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[ok] Wrote {out_path}")

    # Compact verification readout
    for ds in DATASETS:
        print(f"\n=== {ds} Package A ===")
        print("Means:", {k: round(v, 4) for k, v in pkg_a["datasets"][ds]["means"].items()})
        for k in ("full_minus_fixed", "full_minus_rel_preset", "full_minus_unit_l4", "full_minus_scan_best", "full_minus_simplified", "ae_meansc_minus_unit_c0", "ae_meansc_minus_unit_c1", "ae_meansc_minus_unit_c1_no_llama"):
            d = pkg_a["datasets"][ds][k]
            print(f"  {k}: {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
        print(f"=== {ds} Package B (2x3 C0) ===")
        b0 = pkg_b["direction_scale_c0"][ds]
        print("  Means:", {k: round(v, 4) for k, v in b0["means"].items()})
        print("  Interaction native:", round(b0["interaction_native_vs_unit"]["mean"], 4), [round(x, 4) for x in b0["interaction_native_vs_unit"]["ci95"]])
        print("  Probes C2:", {k: round(v, 4) for k, v in pkg_b["probe_ablations"][ds]["c2_means"].items()})
        print("  Probes C0:", {k: round(v, 4) for k, v in pkg_b["probe_ablations"][ds]["c0_means"].items()}, "LL T-only layers:", pkg_b["probe_ablations"][ds]["c0_t_only_llama_layers"])
        print("  Rank shifts:", {m: (round(v["early_dR_T"], 3), round(v["early_dR_negB"], 3), v["early_votes_key_r"], v["early_votes_key_ae"]) for m, v in pkg_b["rank_shifts_c0"][ds].items()})
    print("\n=== Package C (Drop-relation ranges & Drop-model) ===")
    for k, rng in rel_ranges.items():
        print(f"  {k}: base={base_inf[k]:+.4f}, drop_rel=[{rng[0]:+.4f}, {rng[1]:+.4f}], no_LL={drop_mod_inf['llama3.1'][k]:+.4f}")
    print("\n=== Package C (Ten-set Drop-Llama) ===")
    for ds in DATASETS:
        for k, d in drop_llama_ten[ds].items():
            print(f"  {ds} {k}: {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
    return out


if __name__ == "__main__":
    run_all()
