"""Phase 15 Suite A offline statistical analysis (zero GPU).

Evaluates on Dev-100 (100 subjects x 6 cells = 600 instances):
  1. Complete baseline comparison table (Native, Random, Strong-Fixed, LGA, CT,
     WilKE, FiDAL, OpRank-AllL, DSV-Raw, DSV-Smoothed, ROS-Unit-AllL [CAL20],
     ROS-Unit-AllL [WikiBank48], ROS-Unit-AllL+Smooth [optional extension]).
  2. Calibration independence: WikiBank48 vs CAL20, plus Wiki24_A & Wiki24_B splits.
  3. Operator specificity: Editor dual vs PlainKey vs RandomDir (5 seeds) vs
     ShuffledDual (5 seeds) vs SwappedEditor (all on AllL).
  4. Robust radius ablations: ROS-Unit vs ROS-Mid vs Iso vs IsoTrace vs Diag vs
     NoDenom vs BgCov (on ROME).
  5. Negative-sample necessity (Gen3 fixed): NoNeg vs WikiBank48 vs CAL20.
  6. Knowledge Retention (KR) & catastrophic failure audit (H=0, Loc=0, Loc<0.5).
  7. Per-model, per-editor, excl-Llama breakdowns + 10,000-draw paired subject
     Bootstrap 95% CIs + paired sign-flip p-values.
  8. Request-level matching vs static depth preference (dSwap1k, within-relation
     swap, ROS-Modal static comparator, LOSO static vs residual decomposition).
  9. Computational efficiency summary (live ROS timing/VRAM vs baselines).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..dsv_prod.registry import ROOT
from ..phase14 import common as cm, dev100 as d14, m3_smoothing as m3
from ..phase4_utils import atomic_write
from .core import ros_mid_radius, ros_unit_nodenom, ros_unit_radius, select_best_layer

SUITE_A_DIR = ROOT / "results/phase15_ros/suite_a"
OUT_DIR = ROOT / "results/phase15_ros"
ROS_VERIFY_DIR = ROOT / "results/phase11_method_v3/ros_verify"

CELLS = ("JR", "JA", "LR", "LA", "QR", "QA")
TAG_OF = {"J": "gpt-j-6b", "L": "llama3.1", "Q": "qwen3-8B"}
ED_OF = {"R": "rome", "A": "alphaedit"}
NATIVE_MAP = {"JR": 5, "JA": 5, "LR": 5, "LA": 6, "QR": 5, "QA": 6}
IDX_M = {m: i for i, m in enumerate(cm.OUTCOMES)}


def paired_inference(
    subj_a: np.ndarray,
    subj_b: np.ndarray,
    *,
    draws: int = 10000,
    seed: int = 42,
) -> dict:
    """Whole-subject paired bootstrap 95% CI and two-sided paired sign-flip p-value."""
    diff = np.asarray(subj_a, float) - np.asarray(subj_b, float)
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    signs = rng.choice((-1.0, 1.0), size=(draws, n))
    flips = (signs * diff[None, :]).mean(axis=1)
    p = float((np.sum(np.abs(flips) >= abs(obs) - 1e-12) + 1) / (draws + 1))
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n - wins - losses)
    return {
        "delta": obs,
        "ci95": [float(lo), float(hi)],
        "p": p,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _load_suite_a(tag: str, editor: str, ids: list[str]) -> list[dict]:
    path = SUITE_A_DIR / f"{tag}_{editor}.jsonl"
    rows = {}
    with path.open() as fh:
        for line in fh:
            r = json.loads(line)
            rows[r["case_id"]] = r
    return [rows[i] for i in ids]


def _load_ros_verify(tag: str, editor: str, ids: list[str]) -> list[dict]:
    path = ROS_VERIFY_DIR / f"{tag}_{editor}.jsonl"
    rows = {}
    with path.open() as fh:
        for line in fh:
            r = json.loads(line)
            rows[r["case_id"]] = r
    return [rows[i] for i in ids]


def _extract_scores_from_suite_a(rows: list[dict], depth: int) -> dict[str, np.ndarray]:
    """Build [N, L] score arrays (or [N, K, L] for 5-seed controls) from Suite A JSONL."""
    n = len(rows)
    names_1d = [
        "ROS-Unit-Wiki48",
        "ROS-Unit-Wiki48-NoNeg",
        "ROS-Unit-Wiki48-P95",
        "ROS-Unit-Wiki24A",
        "ROS-Unit-Wiki24B",
        "ROS-Mid-Wiki48",
        "ROS-Unit-IsoRaw",
        "ROS-Unit-IsoTrace",
        "ROS-Unit-Diag",
        "ROS-Unit-NoDenom",
        "SwappedEditor-Wiki48",
        "PlainKey-Wiki48",
    ]
    out = {k: np.full((n, depth), np.nan, float) for k in names_1d}
    out["RandomDir-Wiki48"] = np.full((n, 5, depth), np.nan, float)
    out["ShuffledDual-Wiki48"] = np.full((n, 5, depth), np.nan, float)

    def _put(arr, i, l, val):
        if val is not None and math.isfinite(val):
            arr[i, l] = val

    for i, r in enumerate(rows):
        for l in range(depth):
            ld = r["layers"][str(l)]
            own = ld["own"]
            pos = own["pos"]
            b48 = own["neg_wiki48_max"]
            s48 = own["sigma_wiki48"]

            _put(out["ROS-Unit-Wiki48"], i, l, ros_unit_radius(pos, s48, b48))
            _put(out["ROS-Unit-Wiki48-NoNeg"], i, l, ros_unit_radius(pos, s48, None))
            _put(out["ROS-Unit-Wiki48-P95"], i, l, ros_unit_radius(pos, s48, own["neg_wiki48_p95"]))
            _put(out["ROS-Unit-Wiki24A"], i, l, ros_unit_radius(pos, own["sigma_wiki24a"], own["neg_wiki24a_max"]))
            _put(out["ROS-Unit-Wiki24B"], i, l, ros_unit_radius(pos, own["sigma_wiki24b"], own["neg_wiki24b_max"]))
            _put(out["ROS-Mid-Wiki48"], i, l, ros_mid_radius(pos, s48, b48))
            _put(out["ROS-Unit-IsoRaw"], i, l, ros_unit_radius(pos, own["sigma_iso_raw"], b48))
            _put(out["ROS-Unit-IsoTrace"], i, l, ros_unit_radius(pos, own["sigma_iso_trace"], b48))
            _put(out["ROS-Unit-Diag"], i, l, ros_unit_radius(pos, own["sigma_diag"], b48))
            _put(out["ROS-Unit-NoDenom"], i, l, ros_unit_nodenom(pos, b48))

            sw = ld["swapped"]
            _put(out["SwappedEditor-Wiki48"], i, l, ros_unit_radius(sw["pos"], sw["sigma_wiki48"], sw["neg_wiki48_max"]))

            pk = ld["plain_key"]
            _put(out["PlainKey-Wiki48"], i, l, ros_unit_radius(pk["pos"], pk["sigma_wiki48"], pk["neg_wiki48_max"]))

            for k_seed, item in enumerate(ld["random_dir"]):
                v = ros_unit_radius(item["pos"], item["sigma_wiki48"], item["neg_wiki48_max"])
                if v is not None and math.isfinite(v):
                    out["RandomDir-Wiki48"][i, k_seed, l] = v

            for k_seed, item in enumerate(ld["shuffled_dual"]):
                v = ros_unit_radius(item["pos"], item["sigma_wiki48"], item["neg_wiki48_max"])
                if v is not None and math.isfinite(v):
                    out["ShuffledDual-Wiki48"][i, k_seed, l] = v
    return out


def _extract_cal20_ablations(rows: list[dict], depth: int, editor: str) -> dict[str, np.ndarray]:
    """Extract CAL20-based ROS-Unit-AllL ablations (Gen3 + Ctx + BgCov) from cached ros_verify."""
    n = len(rows)
    keys = [
        "ROS-Unit-CAL20-Ctx",
        "ROS-Unit-CAL20-Gen3-CalNeg",
        "ROS-Unit-CAL20-Gen3-NoNeg",
        "ROS-Mid-CAL20-Ctx",
        "ROS-Unit-CAL20-IsoRaw",
        "ROS-Unit-CAL20-IsoTrace",
        "ROS-Unit-CAL20-Diag",
        "ROS-Unit-CAL20-NoDenom",
    ]
    if editor == "rome":
        keys.append("ROS-Unit-CAL20-BgCov")
    out = {k: np.full((n, depth), np.nan, float) for k in keys}

    def _put(arr, i, l, val):
        if val is not None and math.isfinite(val):
            arr[i, l] = val

    for i, r in enumerate(rows):
        for l in range(depth):
            ld = r["layers"][str(l)]
            p_ctx = [ld["pos"][0], ld["pos"][1], ld["pos"][3]]
            p_gen3 = ld["pos"][:3]
            b_cal = ld["neg_orig2_max"]
            s_ctx = ld["sigma_ctx"]
            s_gen3 = ld["sigma_gen3"]
            _put(out["ROS-Unit-CAL20-Ctx"], i, l, ros_unit_radius(p_ctx, s_ctx, b_cal))
            _put(out["ROS-Unit-CAL20-Gen3-CalNeg"], i, l, ros_unit_radius(p_gen3, s_gen3, b_cal))
            _put(out["ROS-Unit-CAL20-Gen3-NoNeg"], i, l, ros_unit_radius(p_gen3, s_gen3, None))
            _put(out["ROS-Mid-CAL20-Ctx"], i, l, ros_mid_radius(p_ctx, s_ctx, b_cal))
            _put(out["ROS-Unit-CAL20-IsoRaw"], i, l, ros_unit_radius(p_ctx, ld["dual_norm"], b_cal))
            _put(out["ROS-Unit-CAL20-IsoTrace"], i, l, ros_unit_radius(p_ctx, ld["sigma_iso_ctx"], b_cal))
            _put(out["ROS-Unit-CAL20-Diag"], i, l, ros_unit_radius(p_ctx, ld["sigma_diag_ctx"], b_cal))
            _put(out["ROS-Unit-CAL20-NoDenom"], i, l, ros_unit_nodenom(p_ctx, b_cal))
            if editor == "rome" and ld.get("sigma_bg") is not None:
                _put(out["ROS-Unit-CAL20-BgCov"], i, l, ros_unit_radius(p_ctx, ld["sigma_bg"], b_cal))
    return out


def _eval_picks_cell(Y: np.ndarray, picks: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-subject arrays [N] for H, Eff, Gen, Loc, KR, H0, Loc0, LocLt5."""
    rows = np.arange(len(picks))
    if picks.ndim == 2:
        # K-seed control: average outcomes across seeds per subject
        res = {k: np.zeros(len(picks), float) for k in ("H", "Eff", "Gen", "Loc", "KR", "H0", "Loc0", "LocLt5")}
        K = picks.shape[1]
        for k in range(K):
            sub = _eval_picks_cell(Y, picks[:, k])
            for m in res:
                res[m] += sub[m] / K
        return res
    out = {m: Y[rows, picks, IDX_M[m]].astype(float) for m in cm.OUTCOMES}
    out["H0"] = (out["H"] == 0.0).astype(float)
    out["Loc0"] = (out["Loc"] == 0.0).astype(float)
    out["LocLt5"] = (out["Loc"] < 0.5).astype(float)
    return out


def _eval_random_cell(Y: np.ndarray) -> dict[str, np.ndarray]:
    out = {m: Y[:, :, IDX_M[m]].mean(axis=1).astype(float) for m in cm.OUTCOMES}
    out["H0"] = (Y[:, :, IDX_M["H"]] == 0.0).mean(axis=1).astype(float)
    out["Loc0"] = (Y[:, :, IDX_M["Loc"]] == 0.0).mean(axis=1).astype(float)
    out["LocLt5"] = (Y[:, :, IDX_M["Loc"]] < 0.5).mean(axis=1).astype(float)
    return out


def _dswap_and_loso(Y_h: np.ndarray, picks: np.ndarray, relations: np.ndarray) -> dict:
    """Compute exact global & within-relation swap gain (dSwap) and LOSO static/residual split."""
    n = len(picks)
    obs = Y_h[np.arange(n), picks]
    # Exact off-diagonal global swap expectation
    global_swap = np.array(
        [(Y_h[i, picks].sum() - Y_h[i, picks[i]]) / (n - 1) for i in range(n)],
        float,
    )
    # Within-relation exact swap (excluding singletons)
    wr_obs, wr_swap = [], []
    for rel in np.unique(relations):
        idx = np.flatnonzero(relations == rel)
        if len(idx) < 2:
            continue
        p_rel = picks[idx]
        for j, i in enumerate(idx):
            wr_obs.append(Y_h[i, picks[i]])
            wr_swap.append((Y_h[i, p_rel].sum() - Y_h[i, picks[i]]) / (len(idx) - 1))
    wr_obs = np.asarray(wr_obs, float)
    wr_swap = np.asarray(wr_swap, float)

    # Modal static layer on this cell (in-sample modal comparator)
    vals, counts = np.unique(picks, return_counts=True)
    modal_layer = int(vals[np.argmax(counts)])
    modal_h = Y_h[:, modal_layer]

    # LOSO static vs residual decomposition relative to cell mean
    # For each subject i, mu_{-i}(l) = mean_{j!=i} Y_h[j, l]
    col_sum = Y_h.sum(axis=0)
    mu_loso = (col_sum[None, :] - Y_h) / (n - 1)
    static_at_pick = mu_loso[np.arange(n), picks]
    resid_at_pick = obs - static_at_pick

    return {
        "global_swap_subj": obs - global_swap,
        "within_rel_obs": wr_obs,
        "within_rel_swap": wr_swap,
        "modal_layer": modal_layer,
        "modal_h_subj": modal_h,
        "static_loso_subj": static_at_pick,
        "resid_loso_subj": resid_at_pick,
        "unique_layers": int(len(vals)),
    }


def _pick_2d(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return np.array([select_best_layer(arr[i]) for i in range(arr.shape[0])], dtype=int)
    # [N, K, L]
    return np.array(
        [[select_best_layer(arr[i, k]) for k in range(arr.shape[1])] for i in range(arr.shape[0])],
        dtype=int,
    )


def _aggregate_subject(per_cell: dict[str, dict[str, np.ndarray]], cells: tuple[str, ...], metric: str) -> np.ndarray:
    return np.mean([per_cell[c][metric] for c in cells], axis=0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = d14.load()
    ids = list(panel.ids)
    relations = np.asarray(panel.relations)
    lock = json.loads((ROOT / "results/phase8_eval/protocol_lock.json").read_text())
    lga_map = lock["lga"]

    # Gather per-cell outcomes for every method
    method_outcomes: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    method_picks: dict[str, dict[str, np.ndarray]] = {}
    infeasible_rates: dict[str, dict[str, float]] = {}

    def register(name: str, cell: str, picks: np.ndarray | None, scores_arr: np.ndarray | None = None):
        method_outcomes.setdefault(name, {})
        method_picks.setdefault(name, {})
        if picks is None:
            method_outcomes[name][cell] = _eval_random_cell(panel.y[cell])
        else:
            method_picks[name][cell] = picks
            method_outcomes[name][cell] = _eval_picks_cell(panel.y[cell], picks)
        if scores_arr is not None and scores_arr.ndim == 2:
            infeasible_rates.setdefault(name, {})[cell] = float(
                np.mean(np.nanmax(scores_arr, axis=1) <= 0.0)
            )

    for cell in CELLS:
        tag = TAG_OF[cell[0]]
        ed = ED_OF[cell[1]]
        depth = panel.y[cell].shape[1]

        # Static & external baselines
        register("Random", cell, None)
        register("Native (L5/L6)", cell, np.full(len(ids), NATIVE_MAP[cell], int))
        register("Strong-Fixed (CAL20)", cell, np.full(len(ids), panel.fixed[cell], int))
        register("LGA (CAL20)", cell, np.full(len(ids), lga_map[tag], int))
        for key, label in (
            (cm.CT, "CT"),
            (cm.WILKE, "WilKE"),
            (cm.OUT, "FiDAL (down@1)"),
            (cm.OP, "OpRank-AllL"),
            (cm.DSV, "DSV-Raw"),
        ):
            register(label, cell, cm.pick(panel.scores[cell][key]))
        dsv_s = m3.geo(np.where(panel.scores[cell][cm.DSV] >= 0, panel.scores[cell][cm.DSV], np.nan), True)
        register("DSV-Smoothed (frozen)", cell, cm.pick(dsv_s))

        # Suite A WikiBank48 ROS & controls
        rows_a = _load_suite_a(tag, ed, ids)
        sa = _extract_scores_from_suite_a(rows_a, depth)
        for mname, arr in sa.items():
            register(mname, cell, _pick_2d(arr), arr)
        # Optional smoothing extension for ROS-Unit-Wiki48 and ROS-Unit-CAL20
        ros_w48_sm = m3.geo(sa["ROS-Unit-Wiki48"])
        register("ROS-Unit-Wiki48+Smooth", cell, cm.pick(ros_w48_sm))

        # Cached CAL20 ROS ablations
        rows_cal = _load_ros_verify(tag, ed, ids)
        sc = _extract_cal20_ablations(rows_cal, depth, ed)
        for mname, arr in sc.items():
            register(mname, cell, _pick_2d(arr), arr)
        ros_cal_sm = m3.geo(sc["ROS-Unit-CAL20-Ctx"])
        register("ROS-Unit-CAL20+Smooth", cell, cm.pick(ros_cal_sm))

    # Build comprehensive Markdown & JSON report
    md = ["# Phase 15 · ROS-Unit-AllL Comprehensive Verification Report (Dev-100, 600 Instances)\n"]
    md.append("All CIs use 10,000-draw whole-subject paired bootstrap (`seed=42`); p-values are two-sided paired sign flips.\n")

    def table_for(names: list[str], subset_cells: tuple[str, ...], title: str) -> list[str]:
        lines = [
            f"## {title}\n",
            "| Method | H | Eff | Gen | Loc | KR | H=0 | Loc=0 | Loc<0.5 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for nm in names:
            if nm not in method_outcomes or not all(c in method_outcomes[nm] for c in subset_cells):
                continue
            vals = {
                k: float(_aggregate_subject(method_outcomes[nm], subset_cells, k).mean())
                for k in ("H", "Eff", "Gen", "Loc", "KR", "H0", "Loc0", "LocLt5")
            }
            lines.append(
                f"| {nm} | {vals['H']:.5f} | {vals['Eff']:.5f} | {vals['Gen']:.5f} | "
                f"{vals['Loc']:.5f} | {vals['KR']:.5f} | {vals['H0']:.4f} | {vals['Loc0']:.4f} | {vals['LocLt5']:.4f} |"
            )
        lines.append("")
        return lines

    main_methods = [
        "Random",
        "Native (L5/L6)",
        "Strong-Fixed (CAL20)",
        "LGA (CAL20)",
        "CT",
        "WilKE",
        "FiDAL (down@1)",
        "OpRank-AllL",
        "DSV-Raw",
        "DSV-Smoothed (frozen)",
        "ROS-Unit-Wiki48",
        "ROS-Unit-CAL20-Ctx",
        "ROS-Unit-Wiki48+Smooth",
        "ROS-Unit-CAL20+Smooth",
    ]
    md.extend(table_for(main_methods, CELLS, "1. Main Comparison (All 6 Cells: 3 Models × ROME & Single-Layer AlphaEdit)"))
    md.extend(table_for(main_methods, ("JR", "JA", "QR", "QA"), "1b. Excl-Llama Sensitivity (GPT-J + Qwen3-8B, 4 Cells)"))
    md.extend(table_for(main_methods, ("LR", "LA", "QR", "QA"), "1c. Excl-GPT-J Sensitivity (Llama-3.1 + Qwen3-8B, 4 Cells)"))

    # Paired contrasts table
    contrasts = [
        ("ROS-Unit-Wiki48 vs Strong-Fixed", "ROS-Unit-Wiki48", "Strong-Fixed (CAL20)"),
        ("ROS-Unit-Wiki48 vs Native (L5/L6)", "ROS-Unit-Wiki48", "Native (L5/L6)"),
        ("ROS-Unit-Wiki48 vs FiDAL (down@1)", "ROS-Unit-Wiki48", "FiDAL (down@1)"),
        ("ROS-Unit-Wiki48 vs WilKE", "ROS-Unit-Wiki48", "WilKE"),
        ("ROS-Unit-Wiki48 vs CT", "ROS-Unit-Wiki48", "CT"),
        ("ROS-Unit-Wiki48 vs LGA (CAL20)", "ROS-Unit-Wiki48", "LGA (CAL20)"),
        ("ROS-Unit-Wiki48 vs OpRank-AllL", "ROS-Unit-Wiki48", "OpRank-AllL"),
        ("ROS-Unit-Wiki48 vs DSV-Raw", "ROS-Unit-Wiki48", "DSV-Raw"),
        ("ROS-Unit-Wiki48 vs DSV-Smoothed", "ROS-Unit-Wiki48", "DSV-Smoothed (frozen)"),
        ("ROS-Unit-Wiki48 vs ROS-Unit-CAL20-Ctx", "ROS-Unit-Wiki48", "ROS-Unit-CAL20-Ctx"),
        ("ROS-Unit-CAL20-Ctx vs Strong-Fixed", "ROS-Unit-CAL20-Ctx", "Strong-Fixed (CAL20)"),
        ("ROS-Unit-Wiki48+Smooth vs Strong-Fixed", "ROS-Unit-Wiki48+Smooth", "Strong-Fixed (CAL20)"),
        ("ROS-Unit-Wiki48+Smooth vs ROS-Unit-Wiki48", "ROS-Unit-Wiki48+Smooth", "ROS-Unit-Wiki48"),
        ("ROS-Unit-CAL20+Smooth vs Strong-Fixed", "ROS-Unit-CAL20+Smooth", "Strong-Fixed (CAL20)"),
        # Operator specificity
        ("OpSpec: Wiki48 vs PlainKey", "ROS-Unit-Wiki48", "PlainKey-Wiki48"),
        ("OpSpec: Wiki48 vs RandomDir-5", "ROS-Unit-Wiki48", "RandomDir-Wiki48"),
        ("OpSpec: Wiki48 vs ShuffledDual-5", "ROS-Unit-Wiki48", "ShuffledDual-Wiki48"),
        ("OpSpec: Wiki48 vs SwappedEditor", "ROS-Unit-Wiki48", "SwappedEditor-Wiki48"),
        # Robust radius ablations (Wiki48)
        ("Ablation: Wiki48 Unit vs Mid (no 0.5)", "ROS-Unit-Wiki48", "ROS-Mid-Wiki48"),
        ("Ablation: Wiki48 CtxCov vs IsoRaw (I)", "ROS-Unit-Wiki48", "ROS-Unit-IsoRaw"),
        ("Ablation: Wiki48 CtxCov vs IsoTrace", "ROS-Unit-Wiki48", "ROS-Unit-IsoTrace"),
        ("Ablation: Wiki48 CtxCov vs Diag", "ROS-Unit-Wiki48", "ROS-Unit-Diag"),
        ("Ablation: Wiki48 CtxCov vs NoDenom", "ROS-Unit-Wiki48", "ROS-Unit-NoDenom"),
        # Negative necessity
        ("NegNec (Wiki48): Wiki48Neg vs NoNeg", "ROS-Unit-Wiki48", "ROS-Unit-Wiki48-NoNeg"),
        ("NegNec (CAL20 Gen3): CalNeg vs NoNeg", "ROS-Unit-CAL20-Gen3-CalNeg", "ROS-Unit-CAL20-Gen3-NoNeg"),
        # Bank stability
        ("BankSplit: Wiki24A vs Wiki24B", "ROS-Unit-Wiki24A", "ROS-Unit-Wiki24B"),
        ("BankSplit: Wiki48 vs Wiki24A", "ROS-Unit-Wiki48", "ROS-Unit-Wiki24A"),
        ("BankSplit: Wiki48 vs Wiki24B", "ROS-Unit-Wiki48", "ROS-Unit-Wiki24B"),
    ]
    md.append("## 2. Paired Subject Contrasts (100 Subjects, 6 Cells Macro)\n")
    md.append("| Contrast | ΔH | 95% CI | p(H) | ΔLoc | ΔKR | p(KR) | W/L/T (H) |")
    md.append("|---|---:|---|---:|---:|---:|---:|---|")
    contrast_json = {}
    for label, a, b in contrasts:
        ha = _aggregate_subject(method_outcomes[a], CELLS, "H")
        hb = _aggregate_subject(method_outcomes[b], CELLS, "H")
        la = _aggregate_subject(method_outcomes[a], CELLS, "Loc")
        lb = _aggregate_subject(method_outcomes[b], CELLS, "Loc")
        ka = _aggregate_subject(method_outcomes[a], CELLS, "KR")
        kb = _aggregate_subject(method_outcomes[b], CELLS, "KR")
        inf_h = paired_inference(ha, hb)
        inf_k = paired_inference(ka, kb)
        d_loc = float((la - lb).mean())
        contrast_json[label] = {"H": inf_h, "KR": inf_k, "delta_Loc": d_loc}
        md.append(
            f"| {label} | {inf_h['delta']:+.5f} | [{inf_h['ci95'][0]:+.5f}, {inf_h['ci95'][1]:+.5f}] | "
            f"{inf_h['p']:.4f} | {d_loc:+.5f} | {inf_k['delta']:+.5f} | {inf_k['p']:.4f} | "
            f"{inf_h['wins']}/{inf_h['losses']}/{inf_h['ties']} |"
        )
    md.append("")

    # Ablation tables
    ablation_methods = [
        "ROS-Unit-Wiki48",
        "ROS-Unit-Wiki48-NoNeg",
        "ROS-Unit-Wiki48-P95",
        "ROS-Unit-Wiki24A",
        "ROS-Unit-Wiki24B",
        "ROS-Mid-Wiki48",
        "ROS-Unit-IsoRaw",
        "ROS-Unit-IsoTrace",
        "ROS-Unit-Diag",
        "ROS-Unit-NoDenom",
        "PlainKey-Wiki48",
        "RandomDir-Wiki48",
        "ShuffledDual-Wiki48",
        "SwappedEditor-Wiki48",
    ]
    md.extend(table_for(ablation_methods, CELLS, "3. WikiBank48 Operator-Specificity, Robust-Radius & Negative-Sample Ablations (AllL)"))

    cal_ablation_methods = [
        "ROS-Unit-CAL20-Ctx",
        "ROS-Unit-CAL20-Gen3-CalNeg",
        "ROS-Unit-CAL20-Gen3-NoNeg",
        "ROS-Mid-CAL20-Ctx",
        "ROS-Unit-CAL20-IsoRaw",
        "ROS-Unit-CAL20-IsoTrace",
        "ROS-Unit-CAL20-Diag",
        "ROS-Unit-CAL20-NoDenom",
    ]
    md.extend(table_for(cal_ablation_methods, CELLS, "3b. CAL20 Robust-Radius & Negative-Sample Ablations (AllL)"))
    # BgCov on ROME 3 cells only
    md.extend(
        table_for(
            ["ROS-Unit-CAL20-Ctx", "ROS-Unit-Wiki48", "ROS-Unit-CAL20-BgCov", "Strong-Fixed (CAL20)"],
            ("JR", "LR", "QR"),
            "3c. Background Second Moment C_l vs Context Covariance Sigma_l (ROME 3 Cells Only)",
        )
    )

    # Per-cell breakdown for key methods
    md.append("## 4. Per-Model × Per-Editor Breakdown (H / Loc / KR)\n")
    md.append("| Cell | SF | Native | FiDAL | DSV-Raw | DSV-Sm | ROS-Wiki48 | ROS-CAL20 | ROS-Wiki48+Sm |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    per_cell_json = {}
    for c in CELLS:
        row_d = {}
        vals = []
        for nm in (
            "Strong-Fixed (CAL20)",
            "Native (L5/L6)",
            "FiDAL (down@1)",
            "DSV-Raw",
            "DSV-Smoothed (frozen)",
            "ROS-Unit-Wiki48",
            "ROS-Unit-CAL20-Ctx",
            "ROS-Unit-Wiki48+Smooth",
        ):
            h = float(method_outcomes[nm][c]["H"].mean())
            loc = float(method_outcomes[nm][c]["Loc"].mean())
            kr = float(method_outcomes[nm][c]["KR"].mean())
            row_d[nm] = {"H": h, "Loc": loc, "KR": kr}
            vals.append(f"{h:.4f}")
        per_cell_json[c] = row_d
        md.append(f"| {c} | " + " | ".join(vals) + " |")
    md.append("")

    # Request matching vs static depth preference
    md.append("## 5. Request-Level Matching vs Static Layer Preference\n")
    md.append("| Method | Mean H | Modal-Static H | Δ vs Modal (95% CI, p) | Global dSwap (95% CI, p) | Within-Rel Swap (95% CI, p) | LOSO Static / Resid vs SF |")
    md.append("|---|---:|---:|---|---|---|---|")
    matching_json = {}
    for nm in ("ROS-Unit-Wiki48", "ROS-Unit-CAL20-Ctx", "ROS-Unit-Wiki48+Smooth", "DSV-Raw", "DSV-Smoothed (frozen)"):
        gs_cells, wr_o_cells, wr_s_cells, mod_cells, st_cells, rs_cells = [], [], [], [], [], []
        sf_st_cells = []
        for c in CELLS:
            Y_h = panel.y[c]["H"] if isinstance(panel.y[c], dict) else panel.y[c][:, :, IDX_M["H"]]
            res = _dswap_and_loso(Y_h, method_picks[nm][c], relations)
            sf_res = _dswap_and_loso(Y_h, method_picks["Strong-Fixed (CAL20)"][c], relations)
            gs_cells.append(res["global_swap_subj"])
            wr_o_cells.append(res["within_rel_obs"])
            wr_s_cells.append(res["within_rel_swap"])
            mod_cells.append(res["modal_h_subj"])
            st_cells.append(res["static_loso_subj"] - sf_res["static_loso_subj"])
            rs_cells.append(res["resid_loso_subj"] - sf_res["resid_loso_subj"])
            sf_st_cells.append(sf_res["static_loso_subj"])
        obs_h = _aggregate_subject(method_outcomes[nm], CELLS, "H")
        mod_h = np.mean(mod_cells, axis=0)
        inf_mod = paired_inference(obs_h, mod_h)
        gs_subj = np.mean(gs_cells, axis=0)
        inf_gs = paired_inference(gs_subj, np.zeros_like(gs_subj))
        wr_o = np.mean(wr_o_cells, axis=0)
        wr_s = np.mean(wr_s_cells, axis=0)
        inf_wr = paired_inference(wr_o, wr_s)
        d_st = float(np.mean(st_cells))
        d_rs = float(np.mean(rs_cells))
        matching_json[nm] = {
            "mean_H": float(obs_h.mean()),
            "modal_H": float(mod_h.mean()),
            "vs_modal": inf_mod,
            "global_swap": inf_gs,
            "within_rel_swap": inf_wr,
            "loso_static_vs_sf": d_st,
            "loso_resid_vs_sf": d_rs,
        }
        md.append(
            f"| {nm} | {obs_h.mean():.5f} | {mod_h.mean():.5f} | "
            f"{inf_mod['delta']:+.4f} ([{inf_mod['ci95'][0]:+.4f},{inf_mod['ci95'][1]:+.4f}], p={inf_mod['p']:.4f}) | "
            f"{inf_gs['delta']:+.4f} ([{inf_gs['ci95'][0]:+.4f},{inf_gs['ci95'][1]:+.4f}], p={inf_gs['p']:.4f}) | "
            f"{inf_wr['delta']:+.4f} ([{inf_wr['ci95'][0]:+.4f},{inf_wr['ci95'][1]:+.4f}], p={inf_wr['p']:.4f}) | "
            f"{d_st:+.4f} / {d_rs:+.4f} |"
        )
    md.append("")

    # Efficiency table from Suite A meta
    md.append("## 6. Live Computational Efficiency & Peak VRAM (WikiBank48 ROS-Unit-AllL)\n")
    md.append("| Model | WikiBank48 One-Time (s) | WikiBank48 Peak VRAM (MiB) | Editor | Forward Gen3 (s) | Dual All-L (s) | Scoring (s) | Total Loc (s) | Peak VRAM (MiB) |")
    md.append("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    eff_json = {}
    for tag in ("gpt-j-6b", "llama3.1", "qwen3-8B"):
        meta = json.loads((SUITE_A_DIR / f"{tag}_meta.json").read_text())
        eff_json[tag] = meta
        wb = meta["wikibank48"]
        for ed in ("rome", "r_rome", "alphaedit"):
            t = meta["timing"][ed]
            md.append(
                f"| {tag} | {wb['wikibank48_time_s']:.2f} | {wb['wikibank48_peak_vram_mb']:.0f} | "
                f"{ed} | {t['forward_gen3_s']:.4f} | {t['dual_all_layers_s']:.4f} | "
                f"{t['scoring_all_layers_s']:.4f} | {t['total_standalone_s']:.4f} | {t['peak_vram_mb']:.0f} |"
            )
    md.append("")

    # r-ROME vs ROME dual & pick divergence check (before running GPU Suite B!)
    md.append("## 7. Pre-Edit r-ROME vs ROME Dual & Selection Divergence Audit (Dev-100)\n")
    md.append("| Model | Mean γ = (k0·u)/(k_avg·u) | p5–p95 γ | |γ−1| > 10% | ROS-Wiki48 Pick Diff vs ROME |")
    md.append("|---|---:|---|---:|---:|")
    rrome_audit = {}
    for tag in ("gpt-j-6b", "llama3.1", "qwen3-8B"):
        rows_r = _load_suite_a(tag, "rome", ids)
        rows_rr = _load_suite_a(tag, "r_rome", ids)
        depth = len(rows_r[0]["layers"])
        s_r = _extract_scores_from_suite_a(rows_r, depth)["ROS-Unit-Wiki48"]
        s_rr = _extract_scores_from_suite_a(rows_rr, depth)["ROS-Unit-Wiki48"]
        p_r = _pick_2d(s_r)
        p_rr = _pick_2d(s_rr)
        gammas = np.array([g for r in rows_rr for g in r["gamma_r_over_rome"]], float)
        diff_rate = float(np.mean(p_r != p_rr))
        rrome_audit[tag] = {
            "mean_gamma": float(np.nanmean(gammas)),
            "p5": float(np.nanpercentile(gammas, 5)),
            "p95": float(np.nanpercentile(gammas, 95)),
            "gt10_frac": float(np.mean(np.abs(gammas - 1.0) > 0.10)),
            "pick_diff_rate": diff_rate,
        }
        md.append(
            f"| {tag} | {rrome_audit[tag]['mean_gamma']:.4f} | "
            f"[{rrome_audit[tag]['p5']:.4f}, {rrome_audit[tag]['p95']:.4f}] | "
            f"{rrome_audit[tag]['gt10_frac']*100:.1f}% | {diff_rate*100:.1f}% |"
        )
    md.append("")

    report_md = "\n".join(md).encode("utf-8")
    report_json = json.dumps(
        {
            "contrasts": contrast_json,
            "per_cell": per_cell_json,
            "matching": matching_json,
            "efficiency": eff_json,
            "r_rome_audit": rrome_audit,
            "infeasible_rates": infeasible_rates,
        },
        indent=2,
    ).encode("utf-8")
    atomic_write(OUT_DIR / "report_suite_a.md", lambda s, t=report_md: s.write(t))
    atomic_write(OUT_DIR / "report_suite_a.json", lambda s, t=report_json: s.write(t))
    print(f"Wrote {OUT_DIR / 'report_suite_a.md'}", flush=True)


if __name__ == "__main__":
    main()
