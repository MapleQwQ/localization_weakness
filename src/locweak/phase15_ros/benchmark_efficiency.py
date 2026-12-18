"""Phase 15 Efficiency Benchmark: Resident-cache ROS-Unit-AllL latency & VRAM vs baselines."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..dsv_prod.bank import WIKIBANK48, contexts as bank_contexts
from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9 import data, trajectory as tr
from ..method_v11.panels import DEV_80_IDS, FACTS, PILOT_20_IDS
from ..model_utils import get_num_layers
from ..phase4_utils import atomic_write
from .collect_suite_a import _sync, build_wikibank_factors, capture_prompt_keys
from .r_rome_editor import extract_r_rome_dual

DEV100_IDS = sorted(set(DEV_80_IDS) | set(PILOT_20_IDS), key=int)
OUT_DIR = ROOT / "results/phase15_ros/efficiency"


@torch.no_grad()
def benchmark_model(tag: str, device_str: str) -> dict:
    device = torch.device(device_str)
    model, tok, _ = load_model_bf16(tag, device_map={"": device_str})
    depth = get_num_layers(model)
    f48, _, _, bank_meta = build_wikibank_factors(model, tok, depth, device)

    hp_rome = data.load_hparams(tag, "rome")
    hp_ae = data.load_hparams(tag, "alphaedit")

    # Pre-load Cholesky / Null-space factors resident on GPU (standard ROME/AlphaEdit deployment)
    t_load0 = perf_counter()
    chol_factors = [
        torch.load(Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location=device, weights_only=True)
        for l in range(depth)
    ]
    null_bases = [
        torch.load(Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location=device, weights_only=True)
        for l in range(depth)
    ]
    _sync(device)
    factor_load_s = perf_counter() - t_load0

    sample_ids = DEV100_IDS[:10]
    # Warmup
    wf = FACTS[sample_ids[0]]
    _ = capture_prompt_keys(model, tok, [(wf.subject, q) for q in bank_contexts(wf.prompt)], depth)
    _sync(device)

    out = {"model": tag, "depth": depth, "wikibank48": bank_meta, "factor_preload_s": factor_load_s, "editors": {}}
    for editor in ("rome", "r_rome", "alphaedit"):
        hp = hp_rome if editor in ("rome", "r_rome") else hp_ae
        base_ed = "rome" if editor in ("rome", "r_rome") else "alphaedit"
        fwd_t, dual_t, score_t, tot_t, peaks = [], [], [], [], []
        for cid in sample_ids:
            fact = FACTS[cid]
            torch.cuda.reset_peak_memory_stats(device)
            _sync(device)
            t0 = perf_counter()
            pos_keys = capture_prompt_keys(
                model, tok, [(fact.subject, q) for q in bank_contexts(fact.prompt)], depth
            )  # [3, L, d_ff]
            _sync(device)
            t1 = perf_counter()

            # Resident dual computation (no disk I/O!)
            cache = tr.w0_cache(model, tok, fact, base_ed, hp)
            duals = []
            for l in range(depth):
                if editor == "r_rome":
                    d = extract_r_rome_dual(cache["keys"][l], l, hp, factor=chol_factors[l])
                elif editor == "rome":
                    k_avg = torch.stack(cache["keys"][l]).mean(0).float()
                    f = chol_factors[l]
                    u = torch.cholesky_solve(k_avg.to(f.dtype)[:, None], f).squeeze(1).float()
                    u = torch.nn.functional.normalize(u, dim=0)
                    d = u / torch.dot(cache["keys"][l][0].float(), u)
                else:
                    k = cache["keys"][l].float()
                    u_mat = null_bases[l]
                    u = u_mat @ (u_mat.T @ k)
                    d = u / (hp.l2 + torch.dot(k, u))
                duals.append(d.float())
            _sync(device)
            t2 = perf_counter()

            best_l, best_r = 0, -1e30
            for l in range(depth):
                d = duals[l]
                p = pos_keys[:, l, :] @ d
                if float(p[0]) < 0:
                    p = -p
                if float(p[0]) <= 0:
                    continue
                sig = float(f48[l].sigma(d))
                if sig <= 0:
                    continue
                b = float((f48[l].bare_neg @ d).abs().max())
                r = min(float(p.min()) - 0.5, 0.5 - b) / sig
                if r > best_r:
                    best_r, best_l = r, l
            _sync(device)
            t3 = perf_counter()
            fwd_t.append(t1 - t0)
            dual_t.append(t2 - t1)
            score_t.append(t3 - t2)
            tot_t.append(t3 - t0)
            peaks.append(torch.cuda.max_memory_allocated(device) / (1024**2))
            _ = best_l

        out["editors"][editor] = {
            "forward_gen3_s": float(np.mean(fwd_t)),
            "dual_resident_s": float(np.mean(dual_t)),
            "scoring_s": float(np.mean(score_t)),
            "total_resident_s": float(np.mean(tot_t)),
            "peak_vram_mb": float(np.max(peaks)),
        }
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=tuple(PHASE7_MODELS.keys()))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = benchmark_model(args.model, args.device)
    raw = json.dumps(res, indent=2).encode("utf-8")
    atomic_write(OUT_DIR / f"{args.model}_resident.json", lambda s, b=raw: s.write(b))
    print(f"[{args.model}] Resident timing:", json.dumps(res["editors"]), flush=True)


if __name__ == "__main__":
    main()
