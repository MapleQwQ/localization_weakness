"""Phase 15 Suite B: Faithful Gupta et al. (2024) r-ROME evaluation.

Modes:
  --mode cal20   : Scan all legal layers on CAL20 (20 subjects x L layers) to obtain
                   leak-free r-ROME Strong-Fixed and exact endpoint-level ROME vs r-ROME diff.
  --mode dev100  : Execute real r-ROME edits on the union of layers selected by all comparators
                   across all 100 Dev-100 subjects (reusing identical PreparedMMLUPanel &
                   evaluate_factual_batched protocol as ROME/AlphaEdit).
  --mode evaluate: Aggregate CAL20 Strong-Fixed + Dev-100 r-ROME results & 3-editor summary.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS, load_model_bf16, rome_config_for
from ..empirical.fast_eval import PreparedMMLUPanel, compute_target_nll, evaluate_factual_batched
from ..empirical.journal import journal, merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..empirical.runner import _cov
from ..empirical.splits import load_requests
from ..method_v11.panels import CAL_20_IDS, DEV_80_IDS, PILOT_20_IDS
from ..phase14 import common as cm, dev100 as d14, m3_smoothing as m3
from ..phase4_utils import atomic_write, file_sha, fingerprint
from ..types import LocalizationResult
from .analyze_suite_a import _extract_scores_from_suite_a, _load_suite_a, _pick_2d, paired_inference
from .r_rome_editor import RROMEEditor

OUT_DIR = ROOT / "results/phase15_ros/r_rome"
DEV100_IDS = sorted(set(DEV_80_IDS) | set(PILOT_20_IDS), key=int)
NATIVE_ROME = 5


def _load_dev100_requests(tag: str, load_meta: dict) -> dict[str, tuple]:
    """Load exact Dev-100 (100 verified subjects) requests + base-correct neighbors."""
    from ..dsv_prod.registry import development
    from ..types import EditRequest

    _, cases, base_models = development()
    if load_meta != base_models[tag]:
        raise ValueError("Loaded model differs from base-correct screening model")
    out = {}
    for cid in DEV100_IDS:
        row = cases[cid]
        req = EditRequest(**{k: v for k, v in row.items() if k != "base_correct_loc_indices"})
        out[cid] = (req, row["base_correct_loc_indices"][tag])
    return out


def _r_rome_editor(tag: str) -> tuple[RROMEEditor, Path, dict]:
    directory, cov_meta = _cov(tag)
    hp = rome_config_for(tag, directory, None)
    if not hp.mom2_adjustment or hp.mom2_ridge != cov_meta["ridge"]:
        raise ValueError("r-ROME requires matching covariance ridge")
    return RROMEEditor(hp), directory, cov_meta


def _run_endpoint(model, tok, request, neighbors, editor, layer, before, panel) -> dict:
    location = LocalizationResult("r_rome", (layer,))
    with editor.edit(model, tok, request, location, allow_zero=True, device_snapshot=True) as edit:
        eval_start = perf_counter()
        after = compute_target_nll(model, tok, request.prompt, request.target)
        values = evaluate_factual_batched(model, tok, request, neighbors)
        kr, base, retained = panel.evaluate_kr(model, edited_layer=layer)
        values.update(
            kr=kr,
            n_mmlu_base_correct=base,
            n_mmlu_retained=retained,
            h_score=compute_empirical_h(values["eff"], values["gen"], values["loc"], kr),
            nll_before=before,
            nll_after=after,
            nll_gain=before - after,
            param_update_norm=edit.delta_l2,
            edit_time_s=edit.cost.time_s,
            eval_time_s=perf_counter() - eval_start,
        )
    if not edit.weight_restored:
        raise AssertionError("r-ROME weight restoration failed")
    return values


def _cal20_strong_fixed(tag: str) -> dict:
    rows = merged(OUT_DIR / "cal20", tag, ("case_id", "layer"))
    depth = PHASE7_MODELS[tag].depth
    expected = {(i, l) for i in CAL_20_IDS for l in range(depth)}
    if set(rows) != expected:
        raise ValueError(f"Incomplete CAL20 r-ROME scan for {tag}: {len(rows)}/{len(expected)}")
    by_layer = {}
    for l in range(depth):
        hs = [rows[(i, l)]["h_score"] for i in CAL_20_IDS]
        by_layer[l] = float(np.mean(hs))
    best_l = min(range(depth), key=lambda l: (-by_layer[l], l))
    return {"strong_fixed_layer": best_l, "cal_h_by_layer": by_layer, "cal_best_h": by_layer[best_l]}


def _dev100_plans(tag: str) -> dict[str, dict[str, int]]:
    """Compute frozen Dev-100 layer picks for every comparator on r-ROME (before seeing endpoints)."""
    panel = d14.load()
    ids = list(panel.ids)
    cell_r = {"gpt-j-6b": "JR", "llama3.1": "LR", "qwen3-8B": "QR"}[tag]
    depth = PHASE7_MODELS[tag].depth
    lock = json.loads((ROOT / "results/phase8_eval/protocol_lock.json").read_text())
    lga_l = int(lock["lga"][tag])
    sf_l = _cal20_strong_fixed(tag)["strong_fixed_layer"]

    # Deterministic Random draw per subject for r-ROME
    rng = np.random.default_rng(1500 + {"gpt-j-6b": 1, "llama3.1": 2, "qwen3-8B": 3}[tag])
    rand_picks = rng.integers(0, depth, size=len(ids))

    # Suite A r-ROME scores + exact algebraic CAL20 scaling (d_rrome = gamma * d_rome)
    rows_rr = _load_suite_a(tag, "r_rome", ids)
    sa = _extract_scores_from_suite_a(rows_rr, depth)
    ros_w48 = _pick_2d(sa["ROS-Unit-Wiki48"])
    ros_w48_noneg = _pick_2d(sa["ROS-Unit-Wiki48-NoNeg"])
    ros_w48_mid = _pick_2d(sa["ROS-Mid-Wiki48"])
    ros_w48_iso = _pick_2d(sa["ROS-Unit-IsoRaw"])
    ros_w48_pk = _pick_2d(sa["PlainKey-Wiki48"])
    ros_w48_sm = cm.pick(m3.geo(sa["ROS-Unit-Wiki48"]))

    from .analyze_suite_a import _load_ros_verify
    from .core import ros_unit_radius

    rows_cal = _load_ros_verify(tag, "rome", ids)
    cal_ctx_arr = np.full((len(ids), depth), np.nan, float)
    cal_gen3_arr = np.full((len(ids), depth), np.nan, float)
    for i, (r_rr, r_c) in enumerate(zip(rows_rr, rows_cal, strict=True)):
        gammas = r_rr["gamma_r_over_rome"]
        for l in range(depth):
            g = float(gammas[l])
            if not np.isfinite(g) or g <= 0:
                continue
            ld_c = r_c["layers"][str(l)]
            p_ctx = [g * ld_c["pos"][0], g * ld_c["pos"][1], g * ld_c["pos"][3]]
            p_g3 = [g * ld_c["pos"][0], g * ld_c["pos"][1], g * ld_c["pos"][2]]
            b_cal = abs(g) * ld_c["neg_orig2_max"]
            v_ctx = ros_unit_radius(p_ctx, abs(g) * ld_c["sigma_ctx"], b_cal)
            v_g3 = ros_unit_radius(p_g3, abs(g) * ld_c["sigma_gen3"], b_cal)
            if v_ctx is not None and np.isfinite(v_ctx):
                cal_ctx_arr[i, l] = v_ctx
            if v_g3 is not None and np.isfinite(v_g3):
                cal_gen3_arr[i, l] = v_g3
    ros_cal_ctx = _pick_2d(cal_ctx_arr)
    ros_cal_gen3 = _pick_2d(cal_gen3_arr)
    ros_cal_sm = cm.pick(m3.geo(cal_ctx_arr))

    # External editor-agnostic locators (CT, WilKE, FiDAL) + ROME-space internal comparators
    # Note: OpRank & DSV were recorded for ROME; we include them clearly labeled as ROME-dual transfer
    plans: dict[str, dict[str, int]] = {}
    ct_p = cm.pick(panel.scores[cell_r][cm.CT])
    wk_p = cm.pick(panel.scores[cell_r][cm.WILKE])
    fd_p = cm.pick(panel.scores[cell_r][cm.OUT])
    op_p = cm.pick(panel.scores[cell_r][cm.OP])
    dsv_raw_p = cm.pick(panel.scores[cell_r][cm.DSV])
    dsv_sm_p = cm.pick(m3.geo(np.where(panel.scores[cell_r][cm.DSV] >= 0, panel.scores[cell_r][cm.DSV], np.nan), True))

    for idx, cid in enumerate(ids):
        plans[cid] = {
            "Random": int(rand_picks[idx]),
            "Native (L5)": NATIVE_ROME,
            "Strong-Fixed (CAL20)": int(sf_l),
            "LGA (CAL20)": lga_l,
            "CT": int(ct_p[idx]),
            "WilKE": int(wk_p[idx]),
            "FiDAL (down@1)": int(fd_p[idx]),
            "OpRank-AllL (ROME-dual)": int(op_p[idx]),
            "DSV-Raw (ROME-dual)": int(dsv_raw_p[idx]),
            "DSV-Smoothed (ROME-dual)": int(dsv_sm_p[idx]),
            "ROS-Unit-Wiki48": int(ros_w48[idx]),
            "ROS-Unit-Wiki48-NoNeg": int(ros_w48_noneg[idx]),
            "ROS-Mid-Wiki48": int(ros_w48_mid[idx]),
            "ROS-Unit-IsoRaw": int(ros_w48_iso[idx]),
            "PlainKey-Wiki48": int(ros_w48_pk[idx]),
            "ROS-Unit-Wiki48+Smooth": int(ros_w48_sm[idx]),
            "ROS-Unit-CAL20-Gen3": int(ros_cal_gen3[idx]),
            "ROS-Unit-CAL20-Ctx": int(ros_cal_ctx[idx]),
            "ROS-Unit-CAL20+Smooth": int(ros_cal_sm[idx]),
        }
    return plans


def run_gpu(tag: str, mode: str, device: str, shard: int, shards: int) -> None:
    model, tok, load_meta = load_model_bf16(tag, device_map={"": device})
    editor, cov_dir, cov_meta = _r_rome_editor(tag)
    if cov_meta.get("checkpoint_identity") != load_meta.get("checkpoint_identity"):
        raise ValueError("Checkpoint mismatch")
    depth = PHASE7_MODELS[tag].depth
    hp = editor.config(model, LocalizationResult("r_rome", (0,)))
    identity = {
        "mode": mode,
        "model": tag,
        "editor": "r_rome",
        "checkpoint": load_meta["checkpoint_identity"],
        "cov_sha256": fingerprint(cov_meta),
        "code_sha": file_sha(Path(__file__).parent / "r_rome_editor.py"),
        "hparams": hp,
    }

    if mode == "cal20":
        req_map = {r.id: (r, n) for r, n in load_requests("calibration", tag, load_meta)}
        needed = [(cid, l) for cid in CAL_20_IDS for l in range(depth)]
        dest = OUT_DIR / "cal20"
    else:
        req_map = _load_dev100_requests(tag, load_meta)
        plans = _dev100_plans(tag)
        needed = sorted({(cid, l) for cid, m2l in plans.items() for l in m2l.values()}, key=lambda x: (x[1], int(x[0])))
        dest = OUT_DIR / "dev100"

    dest.mkdir(parents=True, exist_ok=True)
    with journal(dest, tag, identity, ("case_id", "layer"), shard=shard, shards=shards) as (seen, append):
        # Shard by layer-sorted order for balanced work and MMLU cache locality
        ordered = sorted(needed, key=lambda x: (x[1], int(x[0])))
        todo = [k for k in ordered[shard::shards] if k not in seen]
        print(f"[r-ROME {tag} {mode}] needed={len(needed)} pending_on_shard_{shard}={len(todo)}", flush=True)
        if not todo:
            return
        panel = PreparedMMLUPanel(model, tok, batch_size=64)
        # Pre-cache W0 keys/outputs per subject for the needed layers
        by_cid: dict[str, list[int]] = {}
        for cid, l in todo:
            by_cid.setdefault(cid, []).append(l)
        prepared = {}
        for cid, ls in by_cid.items():
            req, neighbors = req_map[cid]
            before = compute_target_nll(model, tok, req.prompt, req.target)
            cache = editor.w0_cache(model, tok, req, sorted(set(ls)))
            req_c = replace(req, metadata={**req.metadata, "_w0_rome_cache": cache})
            prepared[cid] = (req_c, neighbors, before)

        by_layer: dict[int, list[str]] = {}
        for cid, l in todo:
            by_layer.setdefault(l, []).append(cid)

        done = 0
        for l in sorted(by_layer):
            panel.prepare_layer(model, l)
            for cid in by_layer[l]:
                req_c, neighbors, before = prepared[cid]
                vals = _run_endpoint(model, tok, req_c, neighbors, editor, l, before, panel)
                append(
                    {
                        "model": tag,
                        "editor": "r_rome",
                        "mode": mode,
                        "case_id": cid,
                        "layer": l,
                        "weight_restored": True,
                        **vals,
                    }
                )
                done += 1
                if done % 25 == 0 or done == len(todo):
                    print(f"[r-ROME {tag} {mode} s{shard}] {done}/{len(todo)} (layer {l})", flush=True)


def evaluate() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Compare CAL20 r-ROME vs ROME directly (1,920 matched endpoints)
    md = ["# Phase 15 · Suite B: r-ROME (Gupta et al. 2024) Verification & 3-Editor Summary\n"]
    md.append("## 1. CAL20 Direct Comparison: r-ROME vs Asymmetric ROME (1,920 Matched Endpoints)\n")
    md.append("| Model | ROME SF Layer (CAL H) | r-ROME SF Layer (CAL H) | Mean |ΔH| (All Layers) | Changed H Endpoints | Mean |ΔNorm| / Norm | Max ROME Norm vs r-ROME Norm |")
    md.append("|---|---|---|---:|---:|---:|---|")
    cal_summary = {}
    for tag in ("gpt-j-6b", "llama3.1", "qwen3-8B"):
        sf_rr = _cal20_strong_fixed(tag)
        rr_rows = merged(OUT_DIR / "cal20", tag, ("case_id", "layer"))
        # Load ROME CAL20 scan
        rome_rows = merged(ROOT / "results/phase7_empirical/scans", f"{tag}_rome_calibration", ("case_id", "layer"))
        depth = PHASE7_MODELS[tag].depth
        rome_by_l = {l: float(np.mean([rome_rows[(i, l)]["h_score"] for i in CAL_20_IDS])) for l in range(depth)}
        rome_sf = min(range(depth), key=lambda l: (-rome_by_l[l], l))

        dh, chg, rel_dn, r_norms, rr_norms = [], 0, [], [], []
        for i in CAL_20_IDS:
            for l in range(depth):
                a = rome_rows[(i, l)]
                b = rr_rows[(i, l)]
                diff = abs(a["h_score"] - b["h_score"])
                dh.append(diff)
                if diff > 1e-6:
                    chg += 1
                rn, rrn = a["param_update_norm"], b["param_update_norm"]
                r_norms.append(rn)
                rr_norms.append(rrn)
                if rn > 1e-8:
                    rel_dn.append(abs(rrn - rn) / rn)
        cal_summary[tag] = {
            "rome_sf": rome_sf,
            "rome_cal_h": rome_by_l[rome_sf],
            "r_rome_sf": sf_rr["strong_fixed_layer"],
            "r_rome_cal_h": sf_rr["cal_best_h"],
            "mean_abs_dh": float(np.mean(dh)),
            "changed_frac": chg / len(dh),
            "mean_rel_dnorm": float(np.mean(rel_dn)),
            "max_rome_norm": float(np.max(r_norms)),
            "max_rrome_norm": float(np.max(rr_norms)),
        }
        cs = cal_summary[tag]
        md.append(
            f"| {tag} | L{cs['rome_sf']} ({cs['rome_cal_h']:.4f}) | L{cs['r_rome_sf']} ({cs['r_rome_cal_h']:.4f}) | "
            f"{cs['mean_abs_dh']:.4f} | {cs['changed_frac']*100:.1f}% ({chg}/{len(dh)}) | "
            f"{cs['mean_rel_dnorm']*100:.1f}% | {cs['max_rome_norm']:.2f} vs {cs['max_rrome_norm']:.2f} |"
        )
    md.append("")

    # 2. Dev-100 r-ROME evaluation across all 3 models (300 instances)
    methods = [
        "Random",
        "Native (L5)",
        "Strong-Fixed (CAL20)",
        "LGA (CAL20)",
        "CT",
        "WilKE",
        "FiDAL (down@1)",
        "OpRank-AllL (ROME-dual)",
        "DSV-Raw (ROME-dual)",
        "DSV-Smoothed (ROME-dual)",
        "ROS-Unit-Wiki48",
        "ROS-Unit-CAL20-Gen3",
        "ROS-Unit-CAL20-Ctx",
        "ROS-Unit-Wiki48-NoNeg",
        "ROS-Mid-Wiki48",
        "ROS-Unit-IsoRaw",
        "PlainKey-Wiki48",
        "ROS-Unit-Wiki48+Smooth",
        "ROS-Unit-CAL20+Smooth",
    ]
    per_model = {m: {} for m in methods}
    for tag in ("gpt-j-6b", "llama3.1", "qwen3-8B"):
        plans = _dev100_plans(tag)
        pts = merged(OUT_DIR / "dev100", tag, ("case_id", "layer"))
        for m in methods:
            arrs = {k: [] for k in ("H", "Eff", "Gen", "Loc", "KR", "H0", "Loc0", "LocLt5")}
            for cid in DEV100_IDS:
                p = pts[(cid, plans[cid][m])]
                arrs["H"].append(p["h_score"])
                arrs["Eff"].append(p["eff"])
                arrs["Gen"].append(p["gen"])
                arrs["Loc"].append(p["loc"])
                arrs["KR"].append(p["kr"])
                arrs["H0"].append(float(p["h_score"] == 0.0))
                arrs["Loc0"].append(float(p["loc"] == 0.0))
                arrs["LocLt5"].append(float(p["loc"] < 0.5))
            per_model[m][tag] = {k: np.asarray(v, float) for k, v in arrs.items()}

    md.append("## 2. Dev-100 r-ROME Main Comparison (300 Instances: 100 Subjects × 3 Models)\n")
    md.append("| Method | H (Macro) | Eff | Gen | Loc | KR | H=0 | Loc<0.5 | GPT-J H | Llama H | Qwen H |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rrome_table = {}
    for m in methods:
        macro = {k: float(np.mean([per_model[m][t][k].mean() for t in ("gpt-j-6b", "llama3.1", "qwen3-8B")])) for k in ("H", "Eff", "Gen", "Loc", "KR", "H0", "LocLt5")}
        by_m = {t: float(per_model[m][t]["H"].mean()) for t in ("gpt-j-6b", "llama3.1", "qwen3-8B")}
        rrome_table[m] = {"macro": macro, "by_model": by_m}
        md.append(
            f"| {m} | {macro['H']:.5f} | {macro['Eff']:.5f} | {macro['Gen']:.5f} | "
            f"{macro['Loc']:.5f} | {macro['KR']:.5f} | {macro['H0']:.4f} | {macro['LocLt5']:.4f} | "
            f"{by_m['gpt-j-6b']:.4f} | {by_m['llama3.1']:.4f} | {by_m['qwen3-8B']:.4f} |"
        )
    md.append("")

    md.append("## 3. r-ROME Paired Subject Contrasts (100 Subjects, 3-Model Macro)\n")
    md.append("| Contrast | ΔH | 95% CI | p(H) | ΔLoc | ΔKR | p(KR) | W/L/T |")
    md.append("|---|---:|---|---:|---:|---:|---:|---|")
    rrome_contrasts = {}
    for label, a, b in [
        ("ROS-Unit-Wiki48 vs Strong-Fixed", "ROS-Unit-Wiki48", "Strong-Fixed (CAL20)"),
        ("ROS-Unit-CAL20-Gen3 vs Strong-Fixed", "ROS-Unit-CAL20-Gen3", "Strong-Fixed (CAL20)"),
        ("ROS-Unit-CAL20-Ctx vs Strong-Fixed", "ROS-Unit-CAL20-Ctx", "Strong-Fixed (CAL20)"),
        ("ROS-Unit-CAL20+Smooth vs Strong-Fixed", "ROS-Unit-CAL20+Smooth", "Strong-Fixed (CAL20)"),
        ("ROS-Unit-Wiki48 vs Native (L5)", "ROS-Unit-Wiki48", "Native (L5)"),
        ("ROS-Unit-Wiki48 vs FiDAL (down@1)", "ROS-Unit-Wiki48", "FiDAL (down@1)"),
        ("ROS-Unit-Wiki48 vs WilKE", "ROS-Unit-Wiki48", "WilKE"),
        ("ROS-Unit-Wiki48 vs CT", "ROS-Unit-Wiki48", "CT"),
        ("ROS-Unit-Wiki48 vs LGA", "ROS-Unit-Wiki48", "LGA (CAL20)"),
        ("ROS-Unit-Wiki48 vs DSV-Raw", "ROS-Unit-Wiki48", "DSV-Raw (ROME-dual)"),
        ("ROS-Unit-Wiki48 vs DSV-Smoothed", "ROS-Unit-Wiki48", "DSV-Smoothed (ROME-dual)"),
        ("ROS-Unit-Wiki48 vs PlainKey", "ROS-Unit-Wiki48", "PlainKey-Wiki48"),
        ("ROS-Unit-Wiki48 vs ROS-Mid", "ROS-Unit-Wiki48", "ROS-Mid-Wiki48"),
        ("ROS-Unit-Wiki48 vs IsoRaw", "ROS-Unit-Wiki48", "ROS-Unit-IsoRaw"),
        ("ROS-Unit-Wiki48 vs NoNeg", "ROS-Unit-Wiki48", "ROS-Unit-Wiki48-NoNeg"),
        ("ROS-Unit-Wiki48+Smooth vs Strong-Fixed", "ROS-Unit-Wiki48+Smooth", "Strong-Fixed (CAL20)"),
    ]:
        ha = np.mean([per_model[a][t]["H"] for t in ("gpt-j-6b", "llama3.1", "qwen3-8B")], axis=0)
        hb = np.mean([per_model[b][t]["H"] for t in ("gpt-j-6b", "llama3.1", "qwen3-8B")], axis=0)
        la = np.mean([per_model[a][t]["Loc"] for t in ("gpt-j-6b", "llama3.1", "qwen3-8B")], axis=0)
        lb = np.mean([per_model[b][t]["Loc"] for t in ("gpt-j-6b", "llama3.1", "qwen3-8B")], axis=0)
        ka = np.mean([per_model[a][t]["KR"] for t in ("gpt-j-6b", "llama3.1", "qwen3-8B")], axis=0)
        kb = np.mean([per_model[b][t]["KR"] for t in ("gpt-j-6b", "llama3.1", "qwen3-8B")], axis=0)
        ih = paired_inference(ha, hb)
        ik = paired_inference(ka, kb)
        dl = float((la - lb).mean())
        rrome_contrasts[label] = {"H": ih, "KR": ik, "delta_Loc": dl}
        md.append(
            f"| {label} | {ih['delta']:+.5f} | [{ih['ci95'][0]:+.5f}, {ih['ci95'][1]:+.5f}] | "
            f"{ih['p']:.4f} | {dl:+.5f} | {ik['delta']:+.5f} | {ik['p']:.4f} | "
            f"{ih['wins']}/{ih['losses']}/{ih['ties']} |"
        )
    md.append("")

    md_text = "\n".join(md).encode("utf-8")
    json_text = json.dumps({"cal20": cal_summary, "dev100": rrome_table, "contrasts": rrome_contrasts}, indent=2).encode("utf-8")
    atomic_write(ROOT / "results/phase15_ros/report_r_rome.md", lambda s, t=md_text: s.write(t))
    atomic_write(ROOT / "results/phase15_ros/report_r_rome.json", lambda s, t=json_text: s.write(t))
    print("Wrote results/phase15_ros/report_r_rome.md", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("cal20", "dev100", "evaluate"))
    parser.add_argument("--model", choices=tuple(PHASE7_MODELS.keys()))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "evaluate":
        evaluate()
    else:
        if not args.model:
            raise ValueError("--model required")
        run_gpu(args.model, args.mode, args.device, args.shard, args.shards)


if __name__ == "__main__":
    main()
