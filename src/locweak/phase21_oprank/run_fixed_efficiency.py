"""Bug-fixed unified efficiency & GPU peak-VRAM benchmark on identical 20 WikiCF requests.

Fixes the nested `torch.cuda.reset_peak_memory_stats` bug in `run_unified_efficiency.py`
by wrapping EVERY timed interval inside `locweak.model_utils.measure_cost(model)`, which
accumulates parent peak VRAM before any inner context resets CUDA peak stats.

Separately records:
  - Localization-only median/p95 latency & true peak VRAM (`loc_peak_vram_gib`)
  - End-to-end (loc + chosen-layer edit) median latency & true peak VRAM (`e2e_peak_vram_gib`)
  - Full one-time `OpRank-Static` offline setup time & peak VRAM (per editor, resident & streaming)
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from ..dsv_prod.registry import ROOT
from ..editors.rome_editor import ROMEEditor
from ..empirical.alphaedit_editor import SingleLayerAlphaEditEditor
from ..empirical.config import PHASE7_MODELS, alphaedit_config_for, load_model_bf16, rome_config_for
from ..empirical.runner import _cov
from ..locators.fidal_loc import FiDALLocator
from ..locators.rome_ct import ROMECTLocator
from ..locators.wilke import WilKELocator
from ..method_v9 import trajectory as tr
from ..model_utils import get_num_layers, measure_cost
from ..phase4_utils import atomic_write
from ..phase16_eval.datasets import to_edit_request, to_locator_input
from ..phase16_eval.r_rome_upstream import RROMEUpstreamEditor
from ..phase16_eval.ros_frozen import gen3_contexts
from ..phase16_eval.run_cal import build_dataset_bank_factors, capture_keys_all_layers
from ..phase16_eval.screen_knowedit import ensure_gpu_ready
from ..types import EditRequest, LocalizationResult
from .oprank_frozen import compute_transfer_spillover_single_layer, select_oprank_static_from_bank
from .prepare_m2_splits import P21_OUT_DIR
from .run_m1_m2_locators import _extract_duals_at_layer, load_dataset_payload
from .run_unified_efficiency import _time_oprank_one, _time_ros_one

EFF_DIR = P21_OUT_DIR / "efficiency"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _single_edit_measured(model, tok, editor, req, layer: int) -> tuple[float, int]:
    """Run one edit + restore inside measure_cost, returning (elapsed_s, true_peak_vram_bytes)."""
    with measure_cost(model) as c:
        _sync()
        t0 = perf_counter()
        loc = LocalizationResult("bench", (int(layer),))
        with editor.edit(model, tok, req, loc, allow_zero=True, device_snapshot=True):
            _sync()
        dt = perf_counter() - t0
    return dt, int(c.peak_vram_bytes)


def _time_static_full_setup(
    model, tok, bank_rows: list[dict[str, Any]], depth: int,
    hp_rome, hp_ae, editor_name: str, resident_factors: list[torch.Tensor] | None,
) -> dict[str, Any]:
    """Measure COMPLETE one-time OpRank-Static offline setup for a single editor."""
    device = next(model.parameters()).device
    m_bank = len(bank_rows)
    with measure_cost(model) as c:
        _sync()
        t0 = perf_counter()
        bank_pairs = [(b["subject"], q) for b in bank_rows for q in gen3_contexts(b["prompt"])]
        bank_chunks = [capture_keys_all_layers(model, tok, bank_pairs[i : i + 24], depth) for i in range(0, len(bank_pairs), 24)]
        bank_keys_all = torch.cat(bank_chunks, dim=0).view(m_bank, 3, depth, -1)
        bare_all = bank_keys_all[:, 0, :, :]

        bank_reqs = [
            EditRequest(id=str(b["case_id"]), task="factual", subject=str(b["subject"]), prompt=str(b["prompt"]), target=" placeholder")
            for b in bank_rows
        ]
        ed_key_kind = "alphaedit" if editor_name == "alphaedit" else "rome"
        hp_ed = hp_ae if editor_name == "alphaedit" else hp_rome
        bank_ed_keys = [tr.w0_cache(model, tok, r, ed_key_kind, hp_ed)["keys"] for r in bank_reqs]

        bank_t = np.full((m_bank, depth), np.nan)
        bank_p = np.full((m_bank, depth), np.nan)
        for l in range(depth):
            if resident_factors is not None:
                fac = resident_factors[l]
            elif editor_name == "alphaedit":
                fac = torch.load(Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
            else:
                fac = torch.load(Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True).to(device)

            bare_l = bare_all[:, l, :]
            for j in range(m_bank):
                if editor_name == "alphaedit":
                    ak = bank_ed_keys[j][l].float()
                    u_ae = fac @ (fac.T @ ak.to(fac.dtype))
                    u_ae = u_ae.float()
                    d_vec = u_ae / (float(hp_ae.l2) + torch.dot(ak, u_ae))
                else:
                    rk = torch.stack(bank_ed_keys[j][l])  # [3, d_ff]
                    k_avg = rk.mean(0).float()
                    u_r = torch.cholesky_solve(k_avg.to(fac.dtype)[:, None], fac).squeeze(1).float()
                    u_r = torch.nn.functional.normalize(u_r, dim=0)
                    denom = float(torch.dot(rk[0].float(), u_r).item()) if editor_name == "rome" else float(torch.dot(k_avg, u_r).item())
                    d_vec = (u_r / denom) if abs(denom) >= 1e-8 else torch.full_like(u_r, float("nan"))
                other_mask = [k for k in range(m_bank) if k != j]
                tv, pv = compute_transfer_spillover_single_layer(bank_keys_all[j, 1:3, l, :], bare_l[other_mask], d_vec)
                bank_t[j, l] = tv
                bank_p[j, l] = pv
            if resident_factors is None:
                del fac

        best_l, _, _ = select_oprank_static_from_bank(bank_t, bank_p)
        _sync()
        dt = perf_counter() - t0
    return {
        "selected_layer": int(best_l),
        "time_s": float(dt),
        "peak_vram_gib": float(c.peak_vram_bytes / (1024**3)),
    }


def _pack(ts: list[float], loc_pk_bytes: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    arr = np.asarray(ts, dtype=np.float64)
    out: dict[str, Any] = {
        "n": int(len(arr)),
        "mean_s": float(arr.mean()),
        "median_s": float(np.median(arr)),
        "p95_s": float(np.percentile(arr, 95)),
        "loc_peak_vram_gib": float(loc_pk_bytes / (1024**3)),
    }
    if extra:
        out.update(extra)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=tuple(PHASE7_MODELS.keys()))
    ap.add_argument("--n-requests", type=int, default=20)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    EFF_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EFF_DIR / f"fixed_efficiency_{args.model}.json"
    ensure_gpu_ready(args.device, min_free_gb=25.0)
    model, tok, _ = load_model_bf16(args.model, device_map={"": args.device})
    depth = get_num_layers(model)

    payload = load_dataset_payload("wiki_cf")
    rows = payload["test"][: args.n_requests]
    warmup_row = payload["test"][args.n_requests]
    reqs = [to_edit_request(r) for r in rows]
    inps = [to_locator_input(r) for r in rows]
    w_req = to_edit_request(warmup_row)
    w_inp = to_locator_input(warmup_row)

    cov_dir, _ = _cov(args.model)
    hp_rome = rome_config_for(args.model, cov_dir)
    hp_ae = alphaedit_config_for(args.model, cov_dir)
    editors = {
        "rome": ROMEEditor(hp_rome),
        "r_rome": RROMEUpstreamEditor(hp_rome),
        "alphaedit": SingleLayerAlphaEditEditor(hp_ae),
    }

    report: dict[str, Any] = {
        "model": args.model,
        "dataset": "wiki_cf",
        "n_requests": len(rows),
        "vram_accounting": "nested_measure_cost_accumulated_separating_loc_and_e2e",
        "gpu_name": torch.cuda.get_device_name(0),
    }

    # 1. One-time bank bare-key build & ROS bank factor build
    with measure_cost(model) as c_b:
        _sync()
        t0 = perf_counter()
        bare_pairs = [(b["subject"], b["prompt"]) for b in payload["bank"]]
        bare_chunks = [capture_keys_all_layers(model, tok, bare_pairs[i : i + 24], depth) for i in range(0, len(bare_pairs), 24)]
        bank_bare_all = torch.cat(bare_chunks, dim=0)
        bank_bare_list = [bank_bare_all[:, l, :].contiguous() for l in range(depth)]
        _sync()
        dt_b = perf_counter() - t0
    report["oprank_bank20_bare_keys"] = {"time_s": dt_b, "peak_vram_gib": float(c_b.peak_vram_bytes / (1024**3))}

    with measure_cost(model) as c_rb:
        _sync()
        t0 = perf_counter()
        bank_factors = build_dataset_bank_factors(model, tok, payload["bank"], depth)
        _sync()
        dt_rb = perf_counter() - t0
    report["ros_bank20_build"] = {"time_s": dt_rb, "peak_vram_gib": float(c_rb.peak_vram_bytes / (1024**3))}

    # 2. Full OpRank-Static offline setup (streaming mode)
    report["oprank_static_setup_streaming"] = {}
    for ed in ("rome", "alphaedit"):
        report["oprank_static_setup_streaming"][ed] = _time_static_full_setup(
            model, tok, payload["bank"], depth, hp_rome, hp_ae, ed, None
        )
        print(f"[eff-fix] {args.model} OpRank-Static stream ({ed}): {report['oprank_static_setup_streaming'][ed]}", flush=True)

    # 3. Streaming OpRank localization (warmup + timed)
    report["oprank_streaming"] = {}
    for ed in ("rome", "alphaedit"):
        _time_oprank_one(model, tok, w_req, w_inp, depth, hp_rome, hp_ae, bank_bare_list, ed, None)
        ts, pk_loc = [], 0
        for req, inp in zip(reqs, inps, strict=True):
            with measure_cost(model) as c:
                dt, _ = _time_oprank_one(model, tok, req, inp, depth, hp_rome, hp_ae, bank_bare_list, ed, None)
            ts.append(dt)
            pk_loc = max(pk_loc, int(c.peak_vram_bytes))
        report["oprank_streaming"][ed] = _pack(ts, pk_loc)

    # 4. External baselines (CT, FiDAL, WilKE) — SEPARATE loc_peak and e2e_peak!
    report["baselines"] = {}
    ext_specs = [
        ("CT", ROMECTLocator(samples=10, window=10, seed=42)),
        ("FiDAL", FiDALLocator(steps=60, lr=1e-4, seed=42, top_k=1, formula="eq4")),
        ("WilKE", WilKELocator(scanning_ceiling=PHASE7_MODELS[args.model].wilke_ceiling, rome_config=hp_rome)),
    ]
    for name, loc in ext_specs:
        w_req_copy = to_edit_request(warmup_row)
        if name == "WilKE":
            w_req_copy.metadata["_w0_rome_cache"] = loc.rome.w0_cache(model, tok, w_req_copy, range(loc.scanning_ceiling))
        _ = loc.locate(model, tok, w_req_copy)
        _sync()

        loc_ts, e2e_rome_ts, e2e_ae_ts = [], [], []
        pk_loc, pk_e2e_rome, pk_e2e_ae = 0, 0, 0
        for row_item in rows:
            req = to_edit_request(row_item)
            with measure_cost(model) as c_loc:
                _sync()
                t0 = perf_counter()
                if name == "WilKE":
                    req.metadata["_w0_rome_cache"] = loc.rome.w0_cache(model, tok, req, range(loc.scanning_ceiling))
                res = loc.locate(model, tok, req)
                _sync()
                dt_loc = perf_counter() - t0
            pk_loc = max(pk_loc, int(c_loc.peak_vram_bytes))
            l_pick = int((res.metadata or {}).get("eq4_picks", {}).get("down@1", res.selected_layers[0])) if name == "FiDAL" else int(res.selected_layers[0])
            loc_ts.append(dt_loc)

            req_e = to_edit_request(row_item)
            dt_r, pk_r = _single_edit_measured(model, tok, editors["rome"], req_e, l_pick)
            dt_a, pk_a = _single_edit_measured(model, tok, editors["alphaedit"], req_e, l_pick)
            e2e_rome_ts.append(dt_loc + dt_r)
            e2e_ae_ts.append(dt_loc + dt_a)
            pk_e2e_rome = max(pk_e2e_rome, int(c_loc.peak_vram_bytes), pk_r)
            pk_e2e_ae = max(pk_e2e_ae, int(c_loc.peak_vram_bytes), pk_a)

        report["baselines"][name] = _pack(
            loc_ts,
            pk_loc,
            extra={
                "e2e_rome_median_s": float(np.median(e2e_rome_ts)),
                "e2e_alphaedit_median_s": float(np.median(e2e_ae_ts)),
                "e2e_rome_peak_vram_gib": float(pk_e2e_rome / (1024**3)),
                "e2e_alphaedit_peak_vram_gib": float(pk_e2e_ae / (1024**3)),
            },
        )
        print(
            f"[eff-fix] {args.model} {name}: loc={np.median(loc_ts):.2f}s ({pk_loc/1024**3:.1f}G), "
            f"e2e_R={np.median(e2e_rome_ts):.2f}s ({pk_e2e_rome/1024**3:.1f}G), "
            f"e2e_AE={np.median(e2e_ae_ts):.2f}s ({pk_e2e_ae/1024**3:.1f}G)",
            flush=True,
        )

    # 5. Pure single-layer Edit timing at Native layer
    native_l = {"rome": 5, "r_rome": 5, "alphaedit": 5 if args.model == "gpt-j-6b" else 6}
    report["edit_native"] = {}
    for ed in ("rome", "r_rome", "alphaedit"):
        _single_edit_measured(model, tok, editors[ed], w_req, native_l[ed])
        ts, pk_e = [], 0
        for req in reqs:
            dt, pk = _single_edit_measured(model, tok, editors[ed], req, native_l[ed])
            ts.append(dt)
            pk_e = max(pk_e, pk)
        report["edit_native"][ed] = _pack(ts, pk_e)

    # 6. Resident-factor mode: OpRank-Static full setup + OpRank-AllL + ROS
    report["oprank_static_setup_resident"] = {}
    report["oprank_resident"] = {}
    report["ros_resident"] = {}
    for ed in ("rome", "r_rome", "alphaedit"):
        gc.collect()
        torch.cuda.empty_cache()
        with measure_cost(model) as c_pre:
            _sync()
            t_pre = perf_counter()
            if ed == "alphaedit":
                res_facs = [
                    torch.load(Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True).to(args.device)
                    for l in range(depth)
                ]
            else:
                res_facs = [
                    torch.load(Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True).to(args.device)
                    for l in range(depth)
                ]
            _sync()
            preload_s = perf_counter() - t_pre

        if ed in ("rome", "alphaedit"):
            report["oprank_static_setup_resident"][ed] = _time_static_full_setup(
                model, tok, payload["bank"], depth, hp_rome, hp_ae, ed, res_facs
            )
            print(f"[eff-fix] {args.model} OpRank-Static resident ({ed}): {report['oprank_static_setup_resident'][ed]}", flush=True)

        # OpRank Resident
        _time_oprank_one(model, tok, w_req, w_inp, depth, hp_rome, hp_ae, bank_bare_list, ed, res_facs)
        loc_ts, e2e_ts, pk_loc, pk_e2e = [], [], 0, 0
        for req, inp in zip(reqs, inps, strict=True):
            with measure_cost(model) as c_l:
                dt_l, pick_l = _time_oprank_one(model, tok, req, inp, depth, hp_rome, hp_ae, bank_bare_list, ed, res_facs)
            dt_e, pk_e = _single_edit_measured(model, tok, editors[ed], req, pick_l)
            loc_ts.append(dt_l)
            e2e_ts.append(dt_l + dt_e)
            pk_loc = max(pk_loc, int(c_l.peak_vram_bytes))
            pk_e2e = max(pk_e2e, int(c_l.peak_vram_bytes), pk_e)
        report["oprank_resident"][ed] = _pack(
            loc_ts,
            pk_loc,
            extra={
                "factor_preload_s": preload_s,
                "preload_peak_vram_gib": float(c_pre.peak_vram_bytes / (1024**3)),
                "e2e_median_s": float(np.median(e2e_ts)),
                "e2e_peak_vram_gib": float(pk_e2e / (1024**3)),
            },
        )

        # ROS Resident
        _time_ros_one(model, tok, w_req, w_inp, depth, hp_rome, hp_ae, bank_factors, ed, res_facs)
        loc_ts, e2e_ts, pk_loc, pk_e2e = [], [], 0, 0
        for req, inp in zip(reqs, inps, strict=True):
            with measure_cost(model) as c_l:
                dt_l, pick_l = _time_ros_one(model, tok, req, inp, depth, hp_rome, hp_ae, bank_factors, ed, res_facs)
            dt_e, pk_e = _single_edit_measured(model, tok, editors[ed], req, pick_l)
            loc_ts.append(dt_l)
            e2e_ts.append(dt_l + dt_e)
            pk_loc = max(pk_loc, int(c_l.peak_vram_bytes))
            pk_e2e = max(pk_e2e, int(c_l.peak_vram_bytes), pk_e)
        report["ros_resident"][ed] = _pack(
            loc_ts,
            pk_loc,
            extra={
                "factor_preload_s": preload_s,
                "preload_peak_vram_gib": float(c_pre.peak_vram_bytes / (1024**3)),
                "e2e_median_s": float(np.median(e2e_ts)),
                "e2e_peak_vram_gib": float(pk_e2e / (1024**3)),
            },
        )

        print(
            f"[eff-fix] {args.model} {ed} Res: OpRank loc={report['oprank_resident'][ed]['median_s']:.3f}s "
            f"(locG={report['oprank_resident'][ed]['loc_peak_vram_gib']:.1f}, e2eG={report['oprank_resident'][ed]['e2e_peak_vram_gib']:.1f}) | "
            f"ROS loc={report['ros_resident'][ed]['median_s']:.3f}s "
            f"(locG={report['ros_resident'][ed]['loc_peak_vram_gib']:.1f}, e2eG={report['ros_resident'][ed]['e2e_peak_vram_gib']:.1f})",
            flush=True,
        )
        del res_facs
        gc.collect()
        torch.cuda.empty_cache()

    atomic_write(out_path, lambda s, b=json.dumps(report, indent=2).encode(): s.write(b))
    print(f"[ok] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
