"""Phase 48 Experiment 1 Step 1: Forward-only replay saving FULL raw [20, L, 2] (T, B),
bare-prompt response c_0 [20, L], and unit-norm bare-key [20, L, 2] arrays across:
  - 3 models (DeepSeek-LLM-7B-Base, Llama-3.1-8B-Instruct, Qwen3-8B)
  - 2 families (cf_confirm / cf_sealed, zsre_confirm / zsre)
  - 11 reference sets (bank_00_orig + bank_01..bank_10)

Enables exact CPU evaluation of:
  1. Restricted candidate sets C0={0..L-1}, C1={4..L-1}, C2={4..L-2}
  2. Full OpRank, Key with AE scale, Key with ROME scale, Rescaled swap
  3. Same-protocol static controls: Bare-T (c_0 replacing 2-prefix T), Mean-scale
     (bank-mean valid c_0 per layer on fixed bare-key direction), Bare-only (max c_0)

Verifies 100% exact layer-selection parity on bank_00_orig and all 10 additional banks
against Phase 46 exp_b_locate_{model}.json. Zero edits to oprank_frozen.py.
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
from ..phase4_utils import file_sha, save
from ..phase16_eval.ros_frozen import FrozenContextFactor, gen3_contexts, plain_key_dual
from ..phase16_eval.run_cal import build_dataset_bank_factors, capture_keys_all_layers
from ..phase21_oprank.oprank_frozen import (
    compute_oprank_controls_single_layer,
    compute_transfer_spillover_single_layer,
)
from ..phase21_oprank.run_m1_m2_locators import _extract_duals_at_layer, load_dataset_payload
from ..phase28_fixed.common import (
    EDITORS,
    FROZEN_OPRANK_SHA256,
    STATIC,
    opposite,
    verify_frozen_oprank_hash,
)
from ..phase28_fixed.run_static_ablations_locate import summarize_components
from ..phase35_deepseek import config as p35c
from ..phase35_deepseek.run_oprank_ros_multibank import (
    capture as p35_capture,
    factors_for as p35_factors_for,
    iter_duals as p35_iter_duals,
)
from ..phase46_experiments.run_exp_b_locate import (
    ALL_MODELS,
    BANK_IDS,
    MB_MANIFEST,
    acquire_gpu,
)
from ..types import EditRequest

OUT_DIR = ROOT / "results/phase48_experiments"
P46_DIR = ROOT / "results/phase46_experiments"


def _compute_unit_bare_key_ts(pk: torch.Tensor, neg: torch.Tensor) -> tuple[float, float]:
    """Compute (T, B) for unit-scaled bare prompt key d = k0 / ||k0||^2 (bare response = 1)."""
    k0 = pk[0].float()
    d_unit = plain_key_dual(k0, 1.0)
    if not torch.isfinite(d_unit).all():
        return (float("nan"), float("nan"))
    return compute_transfer_spillover_single_layer(pk[1:3].float(), neg.float(), d_unit)


def _compute_c0(dual: torch.Tensor, pk: torch.Tensor) -> float:
    d = dual.float()
    k0 = pk[0].float()
    if not (torch.isfinite(d).all() and torch.isfinite(k0).all()):
        return float("nan")
    val = float(torch.dot(d, k0).item())
    return val if math.isfinite(val) else float("nan")


@torch.no_grad()
def replay_bank_llama_or_qwen(
    model: Any,
    tok: Any,
    bank: list[dict[str, Any]],
    depth: int,
    rome_hp: Any,
    ae_hp: Any,
    rome_factors: list[torch.Tensor],
    ae_factors: list[torch.Tensor],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray], np.ndarray]:
    factors = build_dataset_bank_factors(model, tok, bank, depth)
    pairs = [(b["subject"], q) for b in bank for q in gen3_contexts(b["prompt"])]
    probes = torch.cat(
        [capture_keys_all_layers(model, tok, pairs[i : i + 24], depth) for i in range(0, len(pairs), 24)]
    ).view(20, 3, depth, -1)
    keys = []
    for b in bank:
        req = EditRequest(
            id=str(b["case_id"]),
            task="factual",
            subject=b["subject"],
            prompt=b["prompt"],
            target=" placeholder",
        )
        keys.append(
            (
                tr.w0_cache(model, tok, req, "rome", rome_hp)["keys"],
                tr.w0_cache(model, tok, req, "alphaedit", ae_hp)["keys"],
            )
        )
    buf = {
        ed: {
            k: np.full((20, depth, 2), np.nan, dtype=np.float64)
            for k in ("own", "swapped_raw", "swapped_unit", "plain_key_unit")
        }
        for ed in EDITORS
    }
    c0_buf = {ed: np.full((20, depth), np.nan, dtype=np.float64) for ed in EDITORS}
    unit_key_ts = np.full((20, depth, 2), np.nan, dtype=np.float64)

    for layer, factor in enumerate(factors):
        rf = rome_factors[layer]
        basis = ae_factors[layer]
        for i, (rk, ak) in enumerate(keys):
            dual = _extract_duals_at_layer(rk[layer], ak[layer], rf, basis, ae_hp.l2)
            pk = probes[i, :, layer, :]
            neg = factor.bare_neg[[j for j in range(20) if j != i]]
            unit_key_ts[i, layer] = _compute_unit_bare_key_ts(pk, neg)
            for ed in EDITORS:
                c0_buf[ed][i, layer] = _compute_c0(dual[ed], pk)
                vals = compute_oprank_controls_single_layer(
                    pk, neg, dual[ed], dual[opposite(ed)]
                )
                for k, v in vals.items():
                    buf[ed][k][i, layer] = v
    return buf, c0_buf, unit_key_ts


@torch.no_grad()
def replay_bank_deepseek(
    model: Any,
    tok: Any,
    bank: list[dict[str, Any]],
    editors: dict[str, Any],
    factors: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray], np.ndarray]:
    depth = p35c.DEPTH
    probes, keys = p35_capture(model, tok, bank, editors)
    contexts = [FrozenContextFactor.build(probes[:, :, layer]) for layer in range(depth)]
    buf = {
        ed: {
            k: np.full((20, depth, 2), np.nan, dtype=np.float64)
            for k in ("own", "swapped_raw", "swapped_unit", "plain_key_unit")
        }
        for ed in EDITORS
    }
    c0_buf = {ed: np.full((20, depth), np.nan, dtype=np.float64) for ed in EDITORS}
    unit_key_ts = np.full((20, depth, 2), np.nan, dtype=np.float64)

    for layer, i, pk, dual in p35_iter_duals(
        probes, keys, factors, editors["alphaedit"].hparams.l2
    ):
        neg = contexts[layer].bare_neg[[j for j in range(20) if j != i]]
        unit_key_ts[i, layer] = _compute_unit_bare_key_ts(pk, neg)
        for ed in EDITORS:
            c0_buf[ed][i, layer] = _compute_c0(dual[ed], pk)
            vals = compute_oprank_controls_single_layer(
                pk, neg, dual[ed], dual[opposite(ed)]
            )
            for k, v in vals.items():
                buf[ed][k][i, layer] = v
    return buf, c0_buf, unit_key_ts


def run_model(tag: str, device: str) -> None:
    verify_frozen_oprank_hash()
    if file_sha(MB_MANIFEST) != p35c.BANK_SHA:
        raise ValueError("multibank_manifest.json hash mismatch")
    manifest = read_json(MB_MANIFEST)
    p46_ref = read_json(P46_DIR / f"exp_b_locate_{tag}.json")

    dataset_specs = [
        ("cf_confirm", "cf_sealed", "cf_banks"),
        ("zsre_confirm", "zsre", "zsre_banks"),
    ]

    acquire_gpu(device, min_free_gb=35.0)
    t0 = time.monotonic()

    if tag == "deepseek-llm-7b-base":
        model, tok = p35c.load_model(device)
        editors = p35c.make_editors()
        factors = [p35_factors_for(layer, device) for layer in range(p35c.DEPTH)]
        depth = p35c.DEPTH
    else:
        model, tok, _ = load_model_bf16(tag, device_map={"": device})
        depth = get_num_layers(model)
        cov, _ = _cov(tag)
        rome_hp = rome_config_for(tag, cov, None)
        ae_hp = alphaedit_config_for(tag, cov, None)
        rome_factors = [
            torch.load(Path(rome_hp.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
            for l in range(depth)
        ]
        ae_factors = [
            torch.load(Path(ae_hp.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
            for l in range(depth)
        ]

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "model": tag,
        "depth": depth,
        "oprank_sha256": FROZEN_OPRANK_SHA256,
        "multibank_sha256": p35c.BANK_SHA,
        "datasets": {},
    }

    for ds_key, orig_key, mb_key in dataset_specs:
        orig_bank = load_dataset_payload(orig_key)["bank"]
        banks = [("bank_00_orig", orig_bank)] + [(bid, manifest[mb_key][bid]) for bid in BANK_IDS]
        ref_banks = p46_ref["datasets"][ds_key]["banks"]
        ds_meta = {"banks": {}, "parity_checked": 0, "linear_scale_max_err": 0.0}

        for bid, bank_rows in banks:
            if tag == "deepseek-llm-7b-base":
                buf, c0_buf, unit_key_ts = replay_bank_deepseek(model, tok, bank_rows, editors, factors)
            else:
                buf, c0_buf, unit_key_ts = replay_bank_llama_or_qwen(
                    model, tok, bank_rows, depth, rome_hp, ae_hp, rome_factors, ae_factors
                )

            # Verify linear scaling identity: plain_key_unit[ed] == c0[ed] * unit_key_ts wherever c0 > 0
            for ed in EDITORS:
                c0 = c0_buf[ed]
                pos = np.isfinite(c0) & (c0 > 0.0) & np.isfinite(unit_key_ts).all(axis=2)
                recon = unit_key_ts * c0[:, :, None]
                diff = np.abs(buf[ed]["plain_key_unit"][pos] - recon[pos])
                if len(diff):
                    err = float(np.max(diff))
                    ds_meta["linear_scale_max_err"] = max(ds_meta["linear_scale_max_err"], err)
                    if err > 1e-4:
                        raise AssertionError(f"Linear scale identity error {err} on {tag}/{ds_key}/{bid}/{ed}")

            # Verify 100% exact parity against Phase 46 exp_b_locate_{tag}.json
            res = {ed: summarize_components(buf[ed]) for ed in EDITORS}
            rb = ref_banks[bid]
            checks = [
                (res["alphaedit"][STATIC]["selected_layer"], rb["alphaedit"]["full"]["selected_layer"], "ae_full"),
                (res["alphaedit"]["Static-PlainKeyUnit"]["selected_layer"], rb["alphaedit"]["key_ae_scale"]["selected_layer"], "ae_key"),
                (res["rome"]["Static-PlainKeyUnit"]["selected_layer"], rb["alphaedit"]["key_rome_scale"]["selected_layer"], "rome_key"),
                (res["alphaedit"]["Static-SwappedUnit"]["selected_layer"], rb["alphaedit"]["rescaled_swap"]["selected_layer"], "ae_rs"),
                (res["rome"][STATIC]["selected_layer"], rb["rome"]["full"]["selected_layer"], "r_full"),
                (res["rome"]["Static-SwappedUnit"]["selected_layer"], rb["rome"]["rescaled_swap"]["selected_layer"], "r_rs"),
            ]
            for got, want, cname in checks:
                if int(got) != int(want):
                    raise AssertionError(f"Parity mismatch {tag}/{ds_key}/{bid}/{cname}: got={got} want={want}")
            ds_meta["parity_checked"] += 1

            prefix = f"{ds_key}__{bid}"
            arrays[f"{prefix}__unit_key_ts"] = unit_key_ts
            for ed in EDITORS:
                arrays[f"{prefix}__{ed}__c0"] = c0_buf[ed]
                for k in ("own", "swapped_raw", "swapped_unit", "plain_key_unit"):
                    arrays[f"{prefix}__{ed}__{k}"] = buf[ed][k]

            ds_meta["banks"][bid] = {"case_ids": [str(b["case_id"]) for b in bank_rows]}
            print(
                f"[exp1][{tag}][{ds_key}] {bid}: parity OK (max_lin_err={ds_meta['linear_scale_max_err']:.2e})",
                flush=True,
            )

        meta["datasets"][ds_key] = ds_meta

    meta["elapsed_s"] = time.monotonic() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"exp1_raw_{tag}.npz", **arrays)
    save(OUT_DIR / f"exp1_meta_{tag}.json", meta)
    print(f"[ok] Saved exp1_raw_{tag}.npz in {meta['elapsed_s']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=ALL_MODELS, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    with torch.cuda.device(args.device):
        run_model(args.model, args.device)


if __name__ == "__main__":
    main()
