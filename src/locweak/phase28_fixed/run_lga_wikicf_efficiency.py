"""Measure full upstream WikiCF LGA setup on an exclusive GPU."""

from __future__ import annotations

import argparse
import os
import subprocess
from statistics import median
from time import perf_counter

import torch

from ..empirical.config import load_model_bf16
from ..locators.lga_loc import compute_lga_layer_scores, select_lga_layer
from ..phase4_utils import save
from ..phase16_eval.datasets import PREP_DIR
from ..phase16_eval.screen_knowedit import ensure_gpu_ready
from .common import (
    MODELS,
    P16,
    P28_OUT_DIR,
    WIKICF_LGA,
    Record,
    read,
    verify_frozen_oprank_hash,
)


def check_exclusive(device: str) -> None:
    # Use the physical UUID even with CUDA_VISIBLE_DEVICES remapping.
    uuid = str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
    output = subprocess.check_output(
        ["nvidia-smi", "-i", f"GPU-{uuid}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    if {int(pid) for pid in output.split()} != {os.getpid()}:
        raise RuntimeError(f"Expected exclusive GPU {device}, observed PIDs {output.strip()}")


def run(tag: str, device: str) -> None:
    verify_frozen_oprank_hash()
    path = P28_OUT_DIR / f"efficiency/lga_wikicf_{tag}.json"
    expected = read(P16 / "cal/static_picks.json")["models"][tag]["wiki_cf"]["lga_layer"]
    if expected != WIKICF_LGA[tag]:
        raise AssertionError(f"Unexpected saved WikiCF layer for {tag}")
    if path.exists():
        cached = read(path)
        if cached["selected_layer"] != expected or cached["model"] != tag or cached["n_requests"] != 20:
            raise AssertionError(f"Stale timing {path}")
        return
    cal = read(PREP_DIR / "wiki_cf.json")["cal"]
    if len(cal) != 20 or len({r["subject"] for r in cal}) != 20:
        raise ValueError("Expected 20 WikiCF calibration subjects")
    ensure_gpu_ready(device, min_free_gb=25.0)
    model, tok, _ = load_model_bf16(tag, device_map={"": device})

    def profile(row: Record) -> list[float]:
        return compute_lga_layer_scores(
            model,
            tok,
            row["prompt"],
            row.get("original_target") or row["target"],
            row["target"],
            convention="upstream",
        )

    profile(cal[0])
    torch.cuda.synchronize(device)
    check_exclusive(device)
    torch.cuda.reset_peak_memory_stats(device)
    times: list[float] = []
    profiles: list[list[float]] = []
    start = perf_counter()
    for row in cal:
        t = perf_counter()
        profiles.append(profile(row))
        torch.cuda.synchronize(device)
        times.append(perf_counter() - t)
    selected = select_lga_layer(profiles)
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 1024**3
    check_exclusive(device)
    print(f"{tag} WikiCF LGA L{selected} in {elapsed:.3f}s")
    if selected != expected:
        raise AssertionError(f"WikiCF LGA L{selected} != saved L{expected}")
    save(
        path,
        {
            "model": tag,
            "dataset": "wiki_cf",
            "gpu_name": torch.cuda.get_device_name(device),
            "n_requests": len(cal),
            "offline_setup_s": elapsed,
            "median_s": median(times),
            "peak_allocated_gib": peak,
            "selected_layer": selected,
            "request_times_s": times,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    with torch.cuda.device(args.device):
        run(args.model, args.device)


if __name__ == "__main__":
    main()
