"""Run exact frozen ROMECTLocator(samples=10, window=10, seed=42) on the EXACT SAME
20 main unlabeled reference prompts (cf_sealed & zsre banks) used by OpRank-Static,
and compute Static-CT majority-vote layer selection (tie-breaking by mean CT score,
then lowest layer index). Zero target answers used.
"""

from __future__ import annotations

import argparse
from collections import Counter
import time

import numpy as np
import torch

from ..assets import ROOT
from ..empirical.config import load_model_bf16
from ..locators.rome_ct import ROMECTLocator
from ..model_utils import get_num_layers
from ..phase4_utils import save
from ..phase21_oprank.run_m1_m2_locators import load_dataset_payload
from ..phase35_deepseek import config as p35c
from ..phase46_experiments.run_exp_b_locate import ALL_MODELS, acquire_gpu
from ..types import EditRequest

OUT_DIR = ROOT / "results/phase48_experiments"


def run_model(tag: str, device: str) -> None:
    acquire_gpu(device, min_free_gb=30.0)
    t0 = time.monotonic()
    if tag == "deepseek-llm-7b-base":
        model, tok = p35c.load_model(device)
        depth = p35c.DEPTH
    else:
        model, tok, _ = load_model_bf16(tag, device_map={"": device})
        depth = get_num_layers(model)

    locator = ROMECTLocator(samples=10, window=10, seed=42)
    out = {"model": tag, "depth": depth, "datasets": {}}

    for ds_key, orig_key in (("cf_confirm", "cf_sealed"), ("zsre_confirm", "zsre")):
        bank = load_dataset_payload(orig_key)["bank"]
        picks = []
        scores_mat = np.zeros((len(bank), depth), dtype=np.float64)
        for i, b in enumerate(bank):
            req = EditRequest(
                id=str(b["case_id"]),
                task="factual",
                subject=b["subject"],
                prompt=b["prompt"],
                target="",
            )
            res = locator.locate(model, tok, req)
            for l in range(depth):
                scores_mat[i, l] = float(res.per_layer_scores[l])
            best_v = np.max(scores_mat[i])
            picks.append(int(np.where(scores_mat[i] == best_v)[0][0]))

        cnt = Counter(picks)
        max_c = max(cnt.values())
        tied = [l for l, c in cnt.items() if c == max_c]
        mean_sc = [float(scores_mat[:, l].mean()) for l in range(depth)]
        sel_vote = sorted(tied, key=lambda l: (-mean_sc[l], l))[0]
        max_ms = max(mean_sc)
        sel_mean = min(l for l, v in enumerate(mean_sc) if v == max_ms)

        out["datasets"][ds_key] = {
            "selected_layer_vote": int(sel_vote),
            "selected_layer_mean": int(sel_mean),
            "top1_votes": int(cnt[sel_vote]),
            "vote_counts": {str(k): int(v) for k, v in sorted(cnt.items())},
            "picks": picks,
            "mean_scores": mean_sc,
        }
        print(
            f"[static-ct][{tag}][{ds_key}] vote=L{sel_vote} ({cnt[sel_vote]}/20), mean=L{sel_mean}, counts={dict(cnt)}",
            flush=True,
        )

    out["elapsed_s"] = time.monotonic() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save(OUT_DIR / f"exp_b2_static_ct_{tag}.json", out)
    print(f"[ok] Saved exp_b2_static_ct_{tag}.json in {out['elapsed_s']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=ALL_MODELS, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    with torch.cuda.device(args.device):
        run_model(args.model, args.device)


if __name__ == "__main__":
    main()
