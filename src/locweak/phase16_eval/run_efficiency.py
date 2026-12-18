"""Phase 17 Stage 4: Matched-request wall-clock efficiency & VRAM benchmark.

Benchmarks on the EXACT SAME 20 blind test requests (wiki_cf test[:20]) on the EXACT SAME GPU:
  - ROS-Unit-AllL (20-Bank Gen3, All-20-Neg):
      * Streaming mode (low VRAM, loads each layer factor on demand)
      * Resident-factor mode (factors preloaded on GPU; reports cold-start preload time + resident VRAM)
      * One-time 20-Bank build time
  - Published dynamic locators: CT, FiDAL (60 steps), WilKE (disclosed ceilings)
  - Internal comparator: DSV (ROME + AlphaEdit)
  - Actual single-layer edit execution: ROME, Single-Layer AlphaEdit, r-ROME
Reports median, mean, p95 latency, cold-start overhead, and peak allocated VRAM (GiB).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..dsv_prod import rank_one as dsv_r1
from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS, alphaedit_config_for, load_model_bf16, rome_config_for
from ..empirical.runner import _cov
from ..locators.fidal_loc import FiDALLocator
from ..locators.rome_ct import ROMECTLocator
from ..locators.wilke import WilKELocator
from ..method_v9 import trajectory as tr
from ..model_utils import get_num_layers
from ..phase4_utils import atomic_write
from ..types import LocalizationResult
from .datasets import PREP_DIR, to_edit_request, to_locator_input
from .ros_frozen import gen3_contexts, score_layer_from_dual, select_best_layer_strict
from .run_cal import NATIVE_LAYER, _make_editor, build_dataset_bank_factors, capture_keys_all_layers
from .screen_knowedit import ensure_gpu_ready

EFF_OUT_DIR = ROOT / "results/phase16_formal/efficiency"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _summ(times: list[float]) -> dict[str, float]:
    arr = np.asarray(times, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_s": float(arr.mean()),
        "median_s": float(np.median(arr)),
        "p95_s": float(np.percentile(arr, 95)),
        "min_s": float(arr.min()),
        "max_s": float(arr.max()),
    }


def _run_ros_single_streaming(model, tok, inp, req, editor, hp, bank_factors, depth, device):
    """One full ROS-Unit-AllL localization loading layer factors on demand (low VRAM)."""
    pk = capture_keys_all_layers(model, tok, [(inp.subject, q) for q in gen3_contexts(inp.prompt)], depth)
    # pk shape [3, L, d_ff]
    ed_cache = tr.w0_cache(model, tok, req, "rome" if editor != "alphaedit" else "alphaedit", hp)["keys"]
    scores = []
    for l in range(depth):
        if editor == "alphaedit":
            ak = ed_cache[l].float()
            basis = torch.load(Path(hp.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
            u = basis @ (basis.T @ ak)
            d = u / (hp.l2 + torch.dot(ak, u))
            del basis
        else:
            rk = torch.stack(ed_cache[l])
            k_avg = rk.mean(0).float()
            fac = torch.load(Path(hp.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
            u = torch.cholesky_solve(k_avg.to(fac.dtype)[:, None], fac).squeeze(1).float()
            u = torch.nn.functional.normalize(u, dim=0)
            den = float(torch.dot(rk[0].float() if editor == "rome" else k_avg, u).item())
            d = (u / den) if abs(den) >= 1e-8 else torch.full_like(u, float("nan"))
            del fac
        scores.append(score_layer_from_dual(pk[:, l, :], d, bank_factors[l])["ros_unit"])
    return select_best_layer_strict(scores)


def _run_ros_single_resident(model, tok, inp, req, editor, hp, bank_factors, resident_factors, depth):
    """One full ROS-Unit-AllL localization with factors preloaded on GPU."""
    pk = capture_keys_all_layers(model, tok, [(inp.subject, q) for q in gen3_contexts(inp.prompt)], depth)
    ed_cache = tr.w0_cache(model, tok, req, "rome" if editor != "alphaedit" else "alphaedit", hp)["keys"]
    scores = []
    for l in range(depth):
        fac = resident_factors[l]
        if editor == "alphaedit":
            ak = ed_cache[l].float()
            u = fac @ (fac.T @ ak)
            d = u / (hp.l2 + torch.dot(ak, u))
        else:
            rk = torch.stack(ed_cache[l])
            k_avg = rk.mean(0).float()
            u = torch.cholesky_solve(k_avg.to(fac.dtype)[:, None], fac).squeeze(1).float()
            u = torch.nn.functional.normalize(u, dim=0)
            den = float(torch.dot(rk[0].float() if editor == "rome" else k_avg, u).item())
            d = (u / den) if abs(den) >= 1e-8 else torch.full_like(u, float("nan"))
        scores.append(score_layer_from_dual(pk[:, l, :], d, bank_factors[l])["ros_unit"])
    return select_best_layer_strict(scores)


def run_benchmark(tag: str, device_str: str = "cuda:0", n_reqs: int = 20) -> None:
    EFF_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EFF_OUT_DIR / f"matched_efficiency_{tag}.json"
    if out_path.exists():
        print(f"[skip] {out_path} exists", flush=True)
        return

    ensure_gpu_ready(device_str, min_free_gb=50.0)
    dev = torch.device(device_str)
    model, tok, _ = load_model_bf16(tag, device_map={"": device_str})
    depth = get_num_layers(model)
    cov_dir, _ = _cov(tag)
    hp_rome = rome_config_for(tag, cov_dir, None)
    hp_ae = alphaedit_config_for(tag, cov_dir, None)

    payload = json.loads((PREP_DIR / "wiki_cf.json").read_text())
    rows = payload["test"][:n_reqs]
    inps = [to_locator_input(r) for r in rows]
    reqs = [to_edit_request(r) for r in rows]

    report: dict = {"model": tag, "dataset": "wiki_cf", "n_requests": len(rows), "gpu_name": torch.cuda.get_device_name(dev)}

    # 1. One-time 20-Bank build time & peak VRAM
    torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    t0 = perf_counter()
    bank_factors = build_dataset_bank_factors(model, tok, payload["bank"], depth)
    _sync(dev)
    report["bank20_build"] = {
        "time_s": perf_counter() - t0,
        "peak_vram_gib": torch.cuda.max_memory_allocated(dev) / (1024**3),
    }

    # 2. ROS Streaming (low VRAM) for ROME, r-ROME, AlphaEdit
    report["ros_streaming"] = {}
    for ed, hp in (("rome", hp_rome), ("r_rome", hp_rome), ("alphaedit", hp_ae)):
        # 1 warmup
        _run_ros_single_streaming(model, tok, inps[0], reqs[0], ed, hp, bank_factors, depth, dev)
        torch.cuda.reset_peak_memory_stats(dev)
        times = []
        for inp, req in zip(inps, reqs, strict=True):
            _sync(dev)
            t0 = perf_counter()
            _run_ros_single_streaming(model, tok, inp, req, ed, hp, bank_factors, depth, dev)
            _sync(dev)
            times.append(perf_counter() - t0)
        report["ros_streaming"][ed] = {**_summ(times), "peak_vram_gib": torch.cuda.max_memory_allocated(dev) / (1024**3)}

    # 3. Published external locators (CT, FiDAL, WilKE) + DSV on the EXACT SAME 20 requests
    ct_loc = ROMECTLocator(samples=10, window=10, seed=42)
    fidal_loc = FiDALLocator(steps=60, lr=1e-4, seed=42, top_k=1, formula="eq4")
    wilke_loc = WilKELocator(scanning_ceiling=PHASE7_MODELS[tag].wilke_ceiling, rome_config=hp_rome)

    report["baselines"] = {}
    for name, fn in (
        ("CT", lambda r: ct_loc.locate(model, tok, r)),
        ("FiDAL", lambda r: fidal_loc.locate(model, tok, r)),
        ("WilKE", lambda r: wilke_loc.locate(model, tok, r)),
    ):
        torch.cuda.reset_peak_memory_stats(dev)
        times = []
        for req in reqs:
            _sync(dev)
            t0 = perf_counter()
            fn(req)
            _sync(dev)
            times.append(perf_counter() - t0)
        report["baselines"][name] = {**_summ(times), "peak_vram_gib": torch.cuda.max_memory_allocated(dev) / (1024**3)}

    # DSV (WikiBank48 preload + per-request ROME & AlphaEdit)
    _sync(dev)
    t0 = perf_counter()
    dsv_bank = dsv_r1.bank_keys(model, tok)
    _sync(dev)
    dsv_bank_t = perf_counter() - t0
    for ed, hp in (("rome", hp_rome), ("alphaedit", hp_ae)):
        torch.cuda.reset_peak_memory_stats(dev)
        times = []
        for req in reqs:
            _sync(dev)
            t0 = perf_counter()
            dsv_r1.locate(model, tok, req, ed, hp, bank=dsv_bank)
            _sync(dev)
            times.append(perf_counter() - t0)
        report["baselines"][f"DSV_{ed}"] = {
            **_summ(times),
            "bank_preload_s": dsv_bank_t,
            "peak_vram_gib": torch.cuda.max_memory_allocated(dev) / (1024**3),
        }
    del dsv_bank
    torch.cuda.empty_cache()

    # 4. Actual single-layer edit times (ROME, AlphaEdit, r-ROME) at Native layer
    report["edit_execution"] = {}
    for ed in ("rome", "alphaedit", "r_rome"):
        editor_obj = _make_editor(tag, ed)
        layer = NATIVE_LAYER[(tag, ed)]
        torch.cuda.reset_peak_memory_stats(dev)
        times = []
        for req in reqs:
            _sync(dev)
            t0 = perf_counter()
            with editor_obj.edit(model, tok, req, LocalizationResult(ed, (layer,)), allow_zero=True, device_snapshot=True) as res:
                pass
            assert res.weight_restored
            _sync(dev)
            times.append(perf_counter() - t0)
        report["edit_execution"][ed] = {**_summ(times), "peak_vram_gib": torch.cuda.max_memory_allocated(dev) / (1024**3)}

    # 5. ROS Resident-Factor Mode (preload one editor family at a time so peak VRAM is exact per editor!)
    report["ros_resident"] = {}
    for ed, hp in (("rome", hp_rome), ("r_rome", hp_rome), ("alphaedit", hp_ae)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        _sync(dev)
        t_load0 = perf_counter()
        if ed == "alphaedit":
            res_facs = [
                torch.load(Path(hp.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True).to(dev)
                for l in range(depth)
            ]
        else:
            res_facs = [
                torch.load(Path(hp.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True).to(dev)
                for l in range(depth)
            ]
        _sync(dev)
        preload_s = perf_counter() - t_load0

        # Warmup
        _run_ros_single_resident(model, tok, inps[0], reqs[0], ed, hp, bank_factors, res_facs, depth)
        times = []
        for inp, req in zip(inps, reqs, strict=True):
            _sync(dev)
            t0 = perf_counter()
            _run_ros_single_resident(model, tok, inp, req, ed, hp, bank_factors, res_facs, depth)
            _sync(dev)
            times.append(perf_counter() - t0)
        report["ros_resident"][ed] = {
            **_summ(times),
            "factor_preload_s": preload_s,
            "peak_vram_gib": torch.cuda.max_memory_allocated(dev) / (1024**3),
        }
        del res_facs
        torch.cuda.empty_cache()

    atomic_write(out_path, lambda s, b=json.dumps(report, indent=2).encode("utf-8"): s.write(b))
    print(f"[eff] Saved {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(PHASE7_MODELS.keys()), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-reqs", type=int, default=20)
    args = ap.parse_args()
    run_benchmark(args.model, args.device, args.n_reqs)


if __name__ == "__main__":
    main()
