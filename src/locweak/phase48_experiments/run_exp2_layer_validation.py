"""Phase 48 Experiment 2 Step 1: Forward-only extraction of frozen OpRank layer signals
(Transfer T_l, Spillover B_l, rank score S_l, bare response c_0, valid mask) on the
100 CounterFact empirical scan requests (combined_100 in emp100_manifest.json), using the
exact frozen 20-prompt CounterFact reference bank (cf_sealed) and cached editor factors.

Zero real edits are run (the 19,600 true editing outcomes are already cached on disk).
Zero modifications to oprank_frozen.py.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ..assets import ROOT, read_json
from ..empirical.config import alphaedit_config_for, load_model_bf16, rome_config_for
from ..empirical.runner import _cov
from ..method_v9 import trajectory as tr
from ..model_utils import get_num_layers
from ..phase4_utils import save
from ..phase16_eval.ros_frozen import FrozenContextFactor, gen3_contexts
from ..phase16_eval.run_cal import build_dataset_bank_factors, capture_keys_all_layers
from ..phase21_oprank.oprank_frozen import (
    compute_transfer_spillover_single_layer,
    score_oprank_from_arrays,
)
from ..phase21_oprank.run_m1_m2_locators import _extract_duals_at_layer, load_dataset_payload
from ..phase28_fixed.common import EDITORS, FROZEN_OPRANK_SHA256, verify_frozen_oprank_hash
from ..phase35_deepseek import config as p35c
from ..phase35_deepseek.run_oprank_ros_multibank import (
    capture as p35_capture,
    factors_for as p35_factors_for,
)
from ..phase46_experiments.run_exp_b_locate import ALL_MODELS, acquire_gpu
from ..types import EditRequest

OUT_DIR = ROOT / "results/phase48_experiments"
EMP100_MANIFEST = ROOT / "data/phase37_empirical_expansion/emp100_manifest.json"


@torch.no_grad()
def run_model(tag: str, device: str) -> None:
    verify_frozen_oprank_hash()
    manifest = read_json(EMP100_MANIFEST)
    emp_rows = manifest["combined_100"]
    bank_rows = load_dataset_payload("cf_sealed")["bank"]

    # Verify strict subject-disjointness between empirical scan requests and reference bank
    emp_subjs = {r["subject"].strip().lower() for r in emp_rows}
    bank_subjs = {b["subject"].strip().lower() for b in bank_rows}
    overlap = emp_subjs & bank_subjs
    if overlap:
        raise AssertionError(f"Subject overlap between EMP100 and cf_sealed bank: {overlap}")

    acquire_gpu(device, min_free_gb=35.0)
    t0 = time.monotonic()

    n_req = len(emp_rows)
    if tag == "deepseek-llm-7b-base":
        model, tok = p35c.load_model(device)
        editors = p35c.make_editors()
        factors = [p35_factors_for(layer, device) for layer in range(p35c.DEPTH)]
        depth = p35c.DEPTH
        bank_probes, _ = p35_capture(model, tok, bank_rows, editors)
        bank_contexts = [FrozenContextFactor.build(bank_probes[:, :, layer]) for layer in range(depth)]
        # Adapt EMP100 rows to capture signature (needs case_id key)
        req_adapted = [{"case_id": str(r["id"]), "subject": r["subject"], "prompt": r["prompt"]} for r in emp_rows]
        req_probes, req_keys = p35_capture(model, tok, req_adapted, editors)
        ae_l2 = editors["alphaedit"].hparams.l2
    else:
        model, tok, _ = load_model_bf16(tag, device_map={"": device})
        depth = get_num_layers(model)
        cov, _ = _cov(tag)
        rome_hp = rome_config_for(tag, cov, None)
        ae_hp = alphaedit_config_for(tag, cov, None)
        ae_l2 = ae_hp.l2
        rome_factors = [
            torch.load(Path(rome_hp.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
            for l in range(depth)
        ]
        ae_factors = [
            torch.load(Path(ae_hp.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
            for l in range(depth)
        ]
        bank_contexts = build_dataset_bank_factors(model, tok, bank_rows, depth)
        pairs = [(r["subject"], q) for r in emp_rows for q in gen3_contexts(r["prompt"])]
        req_probes = torch.cat(
            [capture_keys_all_layers(model, tok, pairs[i : i + 24], depth) for i in range(0, len(pairs), 24)]
        ).view(n_req, 3, depth, -1)
        req_keys = []
        for r in emp_rows:
            req = EditRequest(
                id=str(r["id"]),
                task="factual",
                subject=r["subject"],
                prompt=r["prompt"],
                target=" placeholder",
            )
            req_keys.append(
                {
                    "rome": tr.w0_cache(model, tok, req, "rome", rome_hp)["keys"],
                    "alphaedit": tr.w0_cache(model, tok, req, "alphaedit", ae_hp)["keys"],
                }
            )
        factors = list(zip(rome_factors, ae_factors, strict=True))

    arrays: dict[str, np.ndarray] = {}
    for ed in EDITORS:
        t_arr = np.full((n_req, depth), np.nan, dtype=np.float64)
        b_arr = np.full((n_req, depth), np.nan, dtype=np.float64)
        s_arr = np.full((n_req, depth), np.nan, dtype=np.float64)
        c0_arr = np.full((n_req, depth), np.nan, dtype=np.float64)

        for layer in range(depth):
            rf, basis = factors[layer]
            neg = bank_contexts[layer].bare_neg  # All 20 subject-disjoint reference prompts
            for i in range(n_req):
                dual = _extract_duals_at_layer(
                    req_keys[i]["rome"][layer], req_keys[i]["alphaedit"][layer], rf, basis, ae_l2
                )[ed]
                pk = req_probes[i, :, layer, :]
                t_val, b_val = compute_transfer_spillover_single_layer(pk[1:3], neg, dual)
                t_arr[i, layer] = t_val
                b_arr[i, layer] = b_val
                if torch.isfinite(dual).all() and torch.isfinite(pk[0]).all():
                    c0_val = float(torch.dot(dual.float(), pk[0].float()).item())
                    c0_arr[i, layer] = c0_val if math.isfinite(c0_val) else float("nan")

        for i in range(n_req):
            sc = score_oprank_from_arrays(t_arr[i], b_arr[i])["OpRank-AllL"]
            for l, v in enumerate(sc):
                if v is not None and math.isfinite(v):
                    s_arr[i, l] = float(v)

        arrays[f"{ed}__T"] = t_arr
        arrays[f"{ed}__B"] = b_arr
        arrays[f"{ed}__S"] = s_arr
        arrays[f"{ed}__c0"] = c0_arr
        valid_pct = 100.0 * float(np.isfinite(s_arr).mean())
        print(f"[exp2][{tag}][{ed}] extracted {n_req}x{depth} signals (valid={valid_pct:.2f}%)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"exp2_emp100_signals_{tag}.npz", **arrays)
    save(
        OUT_DIR / f"exp2_emp100_meta_{tag}.json",
        {
            "model": tag,
            "depth": depth,
            "n_requests": n_req,
            "case_ids": [str(r["id"]) for r in emp_rows],
            "bank_case_ids": [str(b["case_id"]) for b in bank_rows],
            "oprank_sha256": FROZEN_OPRANK_SHA256,
            "elapsed_s": time.monotonic() - t0,
        },
    )
    print(f"[ok] Saved exp2_emp100_signals_{tag}.npz in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=ALL_MODELS, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    with torch.cuda.device(args.device):
        run_model(args.model, args.device)


if __name__ == "__main__":
    main()
