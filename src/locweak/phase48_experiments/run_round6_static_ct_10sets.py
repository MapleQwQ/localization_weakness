"""Run exact frozen ROMECTLocator(samples=10, window=10, seed=42) on ALL 10 mutually disjoint
20-prompt reference sets (bank_01..bank_10) from multibank_manifest.json for both
CounterFact (cf_banks -> cf_confirm) and ZsRE (zsre_banks -> zsre_confirm), with target=""
(zero target answers used).

Writes to a NEW file `exp_r6_static_ct_10sets_{tag}.json` (never overwriting main-set
`exp_b2_static_ct_{tag}.json`). Strictly uses the caller-specified single GPU device.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import time

import numpy as np
import torch

from ..assets import ROOT, read_json
from ..empirical.config import load_model_bf16
from ..locators.rome_ct import ROMECTLocator
from ..model_utils import get_num_layers
from ..phase4_utils import save
from ..phase35_deepseek import config as p35c
from ..phase46_experiments.analyze_exp_b_alphaedit_scale import BANK_IDS
from ..phase46_experiments.run_exp_b_locate import ALL_MODELS, acquire_gpu
from ..types import EditRequest

OUT_DIR = ROOT / "results/phase48_experiments"
MANIFEST_PATH = ROOT / "data/phase21_oprank/multibank_manifest.json"
EXPECTED_MANIFEST_SHA256 = "f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715"


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_model(tag: str, device: str) -> None:
    m_sha = _sha256_file(MANIFEST_PATH)
    assert m_sha == EXPECTED_MANIFEST_SHA256, f"Manifest SHA mismatch: {m_sha}"
    manifest = read_json(MANIFEST_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"exp_r6_static_ct_10sets_{tag}.json"
    existing = read_json(out_path) if out_path.exists() else None

    acquire_gpu(device, min_free_gb=30.0)
    t0 = time.monotonic()
    if tag == "deepseek-llm-7b-base":
        model, tok = p35c.load_model(device)
        depth = p35c.DEPTH
    else:
        model, tok, _ = load_model_bf16(tag, device_map={"": device})
        depth = get_num_layers(model)

    locator = ROMECTLocator(samples=10, window=10, seed=42)
    out = existing if existing and existing.get("model") == tag else {
        "model": tag,
        "depth": int(depth),
        "manifest_sha256": m_sha,
        "locator_config": {"name": "ROMECTLocator", "samples": 10, "window": 10, "seed": 42, "target": ""},
        "datasets": {"cf_confirm": {}, "zsre_confirm": {}},
    }

    for ds_key, mb_key in (("cf_confirm", "cf_banks"), ("zsre_confirm", "zsre_banks")):
        out["datasets"].setdefault(ds_key, {})
        for bid in BANK_IDS:
            if bid in out["datasets"][ds_key] and len(out["datasets"][ds_key][bid].get("picks", [])) == 20:
                print(f"[r6-static-ct][{tag}][{ds_key}][{bid}] already cached -> L{out['datasets'][ds_key][bid]['selected_layer_vote']}", flush=True)
                continue
            tb = time.monotonic()
            bank = manifest[mb_key][bid]
            assert len(bank) == 20, f"Expected 20 prompts in {mb_key}/{bid}, got {len(bank)}"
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

            out["datasets"][ds_key][bid] = {
                "selected_layer_vote": int(sel_vote),
                "selected_layer_mean": int(sel_mean),
                "top1_votes": int(cnt[sel_vote]),
                "vote_counts": {str(k): int(v) for k, v in sorted(cnt.items())},
                "picks": picks,
                "mean_scores": mean_sc,
                "scores_20xL": scores_mat.tolist(),
                "bank_elapsed_s": float(time.monotonic() - tb),
            }
            save(out_path, out)
            print(
                f"[r6-static-ct][{tag}][{ds_key}][{bid}] vote=L{sel_vote} ({cnt[sel_vote]}/20) "
                f"mean=L{sel_mean} counts={dict(cnt)} ({time.monotonic()-tb:.1f}s, total {time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    out["elapsed_s"] = float(time.monotonic() - t0)
    save(out_path, out)
    print(f"[ok] Completed {out_path.name} in {out['elapsed_s']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=ALL_MODELS, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    with torch.cuda.device(args.device):
        run_model(args.model, args.device)


if __name__ == "__main__":
    main()
