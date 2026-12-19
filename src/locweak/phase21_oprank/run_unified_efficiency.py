"""Unified matched-request efficiency benchmark on identical 20 WikiCF requests (NVIDIA A100-80GB).

Guarantees strictly uniform protocol across EVERY method:
  - Identical hardware (dedicated A100-SXM4-80GB), identical 20 requests (wiki_cf[:20]).
  - Explicit warmup pass (1 request) BEFORE timed loop for EVERY method (OpRank, ROS, CT, FiDAL, WilKE, Edit).
  - Measures localization time, actual end-to-end time (localization + single-layer edit at chosen layer),
    and peak allocated GPU VRAM for both Resident and Streaming factor modes.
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
from ..model_utils import get_num_layers
from ..phase4_utils import atomic_write
from ..phase16_eval.datasets import PREP_DIR as P16_PREP_DIR, to_edit_request, to_locator_input
from ..phase16_eval.r_rome_upstream import RROMEUpstreamEditor
from ..phase16_eval.ros_frozen import (
    gen3_contexts,
    score_layer_from_dual,
    select_best_layer_strict,
)
from ..phase16_eval.run_cal import build_dataset_bank_factors, capture_keys_all_layers
from ..phase16_eval.screen_knowedit import ensure_gpu_ready
from ..types import LocalizationResult
from .oprank_frozen import compute_transfer_spillover_single_layer, score_oprank_from_arrays
from .prepare_m2_splits import P21_OUT_DIR

EFF_DIR = P21_OUT_DIR / "efficiency"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _stats(times: list[float], peak_bytes: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    arr = np.array(times, dtype=np.float64)
    out = {
        "n": len(times),
        "mean_s": float(arr.mean()),
        "median_s": float(np.median(arr)),
        "p95_s": float(np.percentile(arr, 95)),
        "min_s": float(arr.min()),
        "max_s": float(arr.max()),
        "peak_vram_gib": float(peak_bytes / (1024**3)),
    }
    if extra:
        out.update(extra)
    return out


def _single_edit_once(model, tok, editor, req, layer: int) -> float:
    _sync()
    t0 = perf_counter()
    with editor.edit(model, tok, req, LocalizationResult("eff", (int(layer),)), allow_zero=True):
        pass
    _sync()
    return perf_counter() - t0


def _time_oprank_one(model, tok, req, inp, depth: int, hp_rome, hp_ae, bank_bare_list, ed: str, resident_factors=None) -> tuple[float, int]:
    """One forward-only OpRank-AllL pass (zero covariance Sigma_l, 2 non-bare prefixes + 20 bank bare keys)."""
    _sync()
    t0 = perf_counter()
    with torch.no_grad():
        nb_ctxs = gen3_contexts(inp.prompt)[1:3]
        pk_nb = capture_keys_all_layers(model, tok, [(inp.subject, q) for q in nb_ctxs], depth)  # [2, L, d_ff]
        ed_key_type = "alphaedit" if ed == "alphaedit" else "rome"
        hp = hp_ae if ed == "alphaedit" else hp_rome
        ed_keys = tr.w0_cache(model, tok, req, ed_key_type, hp)["keys"]

        tr_arr = np.full(depth, np.nan)
        sp_arr = np.full(depth, np.nan)
        for l in range(depth):
            if ed == "alphaedit":
                basis = resident_factors[l] if resident_factors is not None else torch.load(
                    Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True
                ).to(pk_nb.device)
                ak = ed_keys[l].float()
                u = basis @ (basis.T @ ak)
                d = u / (hp_ae.l2 + torch.dot(ak, u))
            else:
                fac = resident_factors[l] if resident_factors is not None else torch.load(
                    Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True
                ).to(pk_nb.device)
                rk = torch.stack(ed_keys[l])
                k_avg = rk.mean(0).float()
                u = torch.cholesky_solve(k_avg.to(fac.dtype)[:, None], fac).squeeze(1).float()
                u = torch.nn.functional.normalize(u, dim=0)
                den = float(torch.dot(rk[0].float() if ed == "rome" else k_avg, u).item())
                d = (u / den) if abs(den) >= 1e-8 else torch.full_like(u, float("nan"))
            tv, pv = compute_transfer_spillover_single_layer(pk_nb[:, l, :], bank_bare_list[l], d)
            tr_arr[l] = tv
            sp_arr[l] = pv
        sc = score_oprank_from_arrays(tr_arr, sp_arr)["OpRank-AllL"]
        best_l = select_best_layer_strict(sc).selected_layer
    _sync()
    return (perf_counter() - t0, int(best_l if best_l is not None else 0))


def _time_ros_one(model, tok, req, inp, depth: int, hp_rome, hp_ae, bank_factors, ed: str, resident_factors=None) -> tuple[float, int]:
    _sync()
    t0 = perf_counter()
    with torch.no_grad():
        ctxs = gen3_contexts(inp.prompt)
        pk = capture_keys_all_layers(model, tok, [(inp.subject, q) for q in ctxs], depth)  # [3, L, d_ff]
        ed_key_type = "alphaedit" if ed == "alphaedit" else "rome"
        hp = hp_ae if ed == "alphaedit" else hp_rome
        ed_keys = tr.w0_cache(model, tok, req, ed_key_type, hp)["keys"]

        scores = []
        for l in range(depth):
            if ed == "alphaedit":
                basis = resident_factors[l] if resident_factors is not None else torch.load(
                    Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True
                ).to(pk.device)
                ak = ed_keys[l].float()
                u = basis @ (basis.T @ ak)
                d = u / (hp_ae.l2 + torch.dot(ak, u))
            else:
                fac = resident_factors[l] if resident_factors is not None else torch.load(
                    Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True
                ).to(pk.device)
                rk = torch.stack(ed_keys[l])
                k_avg = rk.mean(0).float()
                u = torch.cholesky_solve(k_avg.to(fac.dtype)[:, None], fac).squeeze(1).float()
                u = torch.nn.functional.normalize(u, dim=0)
                den = float(torch.dot(rk[0].float() if ed == "rome" else k_avg, u).item())
                d = (u / den) if abs(den) >= 1e-8 else torch.full_like(u, float("nan"))
            scores.append(score_layer_from_dual(pk[:, l, :], d, bank_factors[l])["ros_unit"])
        best_l = select_best_layer_strict(scores).selected_layer
    _sync()
    return (perf_counter() - t0, int(best_l if best_l is not None else 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-requests", type=int, default=20)
    args = ap.parse_args()

    EFF_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EFF_DIR / f"unified_efficiency_{args.model}.json"
    if out_path.exists():
        print(f"[skip] {out_path.name} exists", flush=True)
        return

    ensure_gpu_ready(args.device, min_free_gb=35.0)
    dev_idx = int(args.device.split(":")[1]) if ":" in args.device else 0
    model, tok, _ = load_model_bf16(args.model, device_map={"": args.device})
    depth = get_num_layers(model)
    cov_dir, _ = _cov(args.model)
    hp_rome = rome_config_for(args.model, cov_dir, None)
    hp_ae = alphaedit_config_for(args.model, cov_dir, None)

    editors = {
        "rome": ROMEEditor(hp_rome),
        "r_rome": RROMEUpstreamEditor(hp_rome),
        "alphaedit": SingleLayerAlphaEditEditor(hp_ae),
    }

    payload = json.loads((P16_PREP_DIR / "wiki_cf.json").read_text())
    rows = payload["test"][: args.n_requests]
    warmup_row = payload["test"][args.n_requests]  # strictly disjoint warmup request #20!
    reqs = [to_edit_request(r) for r in rows]
    inps = [to_locator_input(r) for r in rows]
    w_req = to_edit_request(warmup_row)
    w_inp = to_locator_input(warmup_row)

    report: dict[str, Any] = {
        "model": args.model,
        "dataset": "wiki_cf",
        "n_requests": len(rows),
        "warmup_policy": "explicit_1_request_warmup_for_every_method",
        "gpu_name": torch.cuda.get_device_name(dev_idx),
    }

    # 1. One-time bank builds (OpRank bare-only 20 keys vs ROS 60 keys + Sigma_l)
    torch.cuda.reset_peak_memory_stats(dev_idx)
    _sync()
    t0 = perf_counter()
    with torch.no_grad():
        bare_pairs = [(b["subject"], b["prompt"]) for b in payload["bank"]]
        bare_keys = capture_keys_all_layers(model, tok, bare_pairs, depth)  # [20, L, d_ff]
        bank_bare_list = [bare_keys[:, l, :].float().contiguous() for l in range(depth)]
    _sync()
    report["oprank_bank20_build"] = {
        "time_s": perf_counter() - t0,
        "peak_vram_gib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024**3)),
    }

    torch.cuda.reset_peak_memory_stats(dev_idx)
    _sync()
    t0 = perf_counter()
    bank_factors = build_dataset_bank_factors(model, tok, payload["bank"], depth)
    _sync()
    report["ros_bank20_build"] = {
        "time_s": perf_counter() - t0,
        "peak_vram_gib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024**3)),
    }

    # 2. Streaming mode for OpRank & ROS (with explicit warmup!)
    report["oprank_streaming"] = {}
    report["ros_streaming"] = {}
    for ed in ("rome", "alphaedit"):
        _time_oprank_one(model, tok, w_req, w_inp, depth, hp_rome, hp_ae, bank_bare_list, ed, None)
        torch.cuda.reset_peak_memory_stats(dev_idx)
        ts = []
        for req, inp in zip(reqs, inps, strict=True):
            dt, _ = _time_oprank_one(model, tok, req, inp, depth, hp_rome, hp_ae, bank_bare_list, ed, None)
            ts.append(dt)
        report["oprank_streaming"][ed] = _stats(ts, torch.cuda.max_memory_allocated(dev_idx))

        _time_ros_one(model, tok, w_req, w_inp, depth, hp_rome, hp_ae, bank_factors, ed, None)
        torch.cuda.reset_peak_memory_stats(dev_idx)
        ts = []
        for req, inp in zip(reqs, inps, strict=True):
            dt, _ = _time_ros_one(model, tok, req, inp, depth, hp_rome, hp_ae, bank_factors, ed, None)
            ts.append(dt)
        report["ros_streaming"][ed] = _stats(ts, torch.cuda.max_memory_allocated(dev_idx))

    # 3. External baselines (CT, FiDAL, WilKE) — EVERY method gets explicit 1-request warmup + end-to-end timing!
    report["baselines"] = {}
    ext_specs = [
        ("CT", ROMECTLocator(samples=10, window=10, seed=42)),
        ("FiDAL", FiDALLocator(steps=60, lr=1e-4, seed=42, top_k=1, formula="eq4")),
        ("WilKE", WilKELocator(scanning_ceiling=PHASE7_MODELS[args.model].wilke_ceiling, rome_config=hp_rome)),
    ]
    for name, loc in ext_specs:
        # Explicit warmup (using same W0 cache policy as formal runs for WilKE!)
        w_req_copy = to_edit_request(warmup_row)
        if name == "WilKE":
            w_req_copy.metadata["_w0_rome_cache"] = loc.rome.w0_cache(model, tok, w_req_copy, range(loc.scanning_ceiling))
        _ = loc.locate(model, tok, w_req_copy)
        _sync()
        torch.cuda.reset_peak_memory_stats(dev_idx)
        loc_ts, e2e_rome_ts, e2e_ae_ts = [], [], []
        for row_item in rows:
            req = to_edit_request(row_item)
            _sync()
            t0 = perf_counter()
            if name == "WilKE":
                req.metadata["_w0_rome_cache"] = loc.rome.w0_cache(model, tok, req, range(loc.scanning_ceiling))
            res = loc.locate(model, tok, req)
            _sync()
            dt_loc = perf_counter() - t0
            if name == "FiDAL":
                l_pick = int((res.metadata or {}).get("eq4_picks", {}).get("down@1", res.selected_layers[0]))
            else:
                l_pick = int(res.selected_layers[0])
            loc_ts.append(dt_loc)
            # Measure actual edit at chosen layer for end-to-end timing (ROME + AE)
            req_e = to_edit_request(row_item)
            dt_r = _single_edit_once(model, tok, editors["rome"], req_e, l_pick)
            dt_a = _single_edit_once(model, tok, editors["alphaedit"], req_e, l_pick)
            e2e_rome_ts.append(dt_loc + dt_r)
            e2e_ae_ts.append(dt_loc + dt_a)
        pk_mem = torch.cuda.max_memory_allocated(dev_idx)
        report["baselines"][name] = _stats(
            loc_ts,
            pk_mem,
            extra={
                "e2e_rome_median_s": float(np.median(e2e_rome_ts)),
                "e2e_alphaedit_median_s": float(np.median(e2e_ae_ts)),
            },
        )
        print(f"[eff] {args.model} {name}: loc_med={np.median(loc_ts):.2f}s, e2e_R={np.median(e2e_rome_ts):.2f}s, e2e_AE={np.median(e2e_ae_ts):.2f}s", flush=True)

    # 4. Pure single-layer Edit timing at Native layer (with explicit warmup)
    native_l = {"rome": 5, "r_rome": 5, "alphaedit": 5 if args.model == "gpt-j-6b" else 6}
    report["edit_native"] = {}
    for ed in ("rome", "r_rome", "alphaedit"):
        _single_edit_once(model, tok, editors[ed], w_req, native_l[ed])
        torch.cuda.reset_peak_memory_stats(dev_idx)
        ts = [_single_edit_once(model, tok, editors[ed], req, native_l[ed]) for req in reqs]
        report["edit_native"][ed] = _stats(ts, torch.cuda.max_memory_allocated(dev_idx))

    # 5. Resident-factor mode for OpRank (no Sigma_l) and ROS (with Sigma_l) — localization + end-to-end!
    report["oprank_resident"] = {}
    report["ros_resident"] = {}
    for ed in ("rome", "r_rome", "alphaedit"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev_idx)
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

        # OpRank Resident (warmup + timed loc + timed actual edit at chosen layer)
        _time_oprank_one(model, tok, w_req, w_inp, depth, hp_rome, hp_ae, bank_bare_list, ed, res_facs)
        torch.cuda.reset_peak_memory_stats(dev_idx)
        loc_ts, e2e_ts = [], []
        for req, inp in zip(reqs, inps, strict=True):
            dt_l, pick_l = _time_oprank_one(model, tok, req, inp, depth, hp_rome, hp_ae, bank_bare_list, ed, res_facs)
            dt_e = _single_edit_once(model, tok, editors[ed], req, pick_l)
            loc_ts.append(dt_l)
            e2e_ts.append(dt_l + dt_e)
        report["oprank_resident"][ed] = _stats(
            loc_ts,
            torch.cuda.max_memory_allocated(dev_idx),
            extra={"factor_preload_s": preload_s, "e2e_median_s": float(np.median(e2e_ts))},
        )

        # ROS Resident (warmup + timed loc + timed actual edit at chosen layer)
        _time_ros_one(model, tok, w_req, w_inp, depth, hp_rome, hp_ae, bank_factors, ed, res_facs)
        torch.cuda.reset_peak_memory_stats(dev_idx)
        loc_ts, e2e_ts = [], []
        for req, inp in zip(reqs, inps, strict=True):
            dt_l, pick_l = _time_ros_one(model, tok, req, inp, depth, hp_rome, hp_ae, bank_factors, ed, res_facs)
            dt_e = _single_edit_once(model, tok, editors[ed], req, pick_l)
            loc_ts.append(dt_l)
            e2e_ts.append(dt_l + dt_e)
        report["ros_resident"][ed] = _stats(
            loc_ts,
            torch.cuda.max_memory_allocated(dev_idx),
            extra={"factor_preload_s": preload_s, "e2e_median_s": float(np.median(e2e_ts))},
        )
        print(
            f"[eff] {args.model} {ed} Resident: OpRank loc={report['oprank_resident'][ed]['median_s']:.3f}s "
            f"(e2e={report['oprank_resident'][ed]['e2e_median_s']:.2f}s) | "
            f"ROS loc={report['ros_resident'][ed]['median_s']:.3f}s (e2e={report['ros_resident'][ed]['e2e_median_s']:.2f}s)",
            flush=True,
        )
        del res_facs
        gc.collect()
        torch.cuda.empty_cache()

    atomic_write(out_path, lambda s, b=json.dumps(report, indent=2).encode(): s.write(b))
    print(f"[ok] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
