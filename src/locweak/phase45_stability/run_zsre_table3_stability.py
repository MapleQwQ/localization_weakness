"""Replay Full OpRank-Static and Rescaled swap across the 10 disjoint ZsRE reference sets.

Uses the exact frozen OpRank pipeline (zero modifications to oprank_frozen.py or
multibank_manifest.json), verifies 100% parity on the main reference set (bank_00_orig)
and on Full OpRank-Static across bank_01..bank_10, then joins selected layers with
cached ZsRE-Conf ROME edit endpoints to evaluate both layer-selection stability and
editing-quality stability.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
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
from ..phase16_eval.ros_frozen import gen3_contexts
from ..phase16_eval.run_cal import build_dataset_bank_factors, capture_keys_all_layers
from ..phase21_oprank.oprank_frozen import compute_oprank_controls_single_layer
from ..phase21_oprank.run_m1_m2_locators import _extract_duals_at_layer, load_dataset_payload
from ..phase28_fixed.common import (
    EDITORS,
    FROZEN_OPRANK_SHA256,
    STATIC,
    opposite,
    read_replay,
    verify_frozen_oprank_hash,
)
from ..phase28_fixed.run_static_ablations_locate import summarize_components
from ..phase35_deepseek import config as p35c
from ..phase35_deepseek.run_oprank_ros_multibank import (
    capture as p35_capture,
    factors_for as p35_factors_for,
    iter_duals as p35_iter_duals,
    record_controls as p35_record_controls,
)
from ..phase16_eval.ros_frozen import FrozenContextFactor
from ..types import EditRequest

OUT_DIR = ROOT / "results/phase45_stability"
MB_MANIFEST = ROOT / "data/phase21_oprank/multibank_manifest.json"
BANK_IDS = tuple(f"bank_{b:02d}" for b in range(1, 11))
ALL_MODELS = ("deepseek-llm-7b-base", "llama3.1", "qwen3-8B")


def acquire_gpu(device: str, min_free_gb: float = 32.0, timeout_s: float = 90.0) -> None:
    """Allocate a tiny CUDA tensor to trigger idle-GPU auto-release and wait for memory."""
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    probe = torch.zeros(1024, device=dev)
    t0 = time.monotonic()
    while True:
        free_b, total_b = torch.cuda.mem_get_info(dev)
        free_gb = free_b / (1024**3)
        if free_gb >= min_free_gb:
            print(f"[gpu] {device} ready: {free_gb:.1f}/{total_b/(1024**3):.1f} GiB free", flush=True)
            del probe
            return
        if time.monotonic() - t0 > timeout_s:
            del probe
            raise RuntimeError(f"Timed out waiting for {min_free_gb} GiB on {device} (only {free_gb:.1f} GiB free)")
        time.sleep(2.0)


def _compact_policy(rec: dict[str, Any]) -> dict[str, Any]:
    counts = {int(k): int(v) for k, v in rec["bank_pick_counts"].items()}
    sel = int(rec["selected_layer"])
    top1 = counts[sel]
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top2 = ordered[1][1] if len(ordered) > 1 else 0
    return {
        "selected_layer": sel,
        "top1_votes": int(top1),
        "top2_votes": int(top2),
        "vote_margin": int(rec["vote_margin"]),
        "had_modal_tie": len(rec["modal_ties"]) > 1,
        "modal_ties": [int(x) for x in rec["modal_ties"]],
        "bank_picks": [int(x) for x in rec["bank_picks"]],
        "bank_pick_counts": {str(k): int(v) for k, v in sorted(counts.items())},
        "selected_mean_score": float(rec["bank_mean_scores"][sel]),
        "bank_mean_scores": [float(x) for x in rec["bank_mean_scores"]],
    }


@torch.no_grad()
def replay_bank_llama_or_qwen(
    model: Any,
    tok: Any,
    tag: str,
    bank: list[dict[str, Any]],
    depth: int,
    rome_hp: Any,
    ae_hp: Any,
    rome_factors: list[torch.Tensor],
    ae_factors: list[torch.Tensor],
) -> dict[str, Any]:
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
            k: np.full((20, depth, 2), np.nan)
            for k in ("own", "swapped_raw", "swapped_unit", "plain_key_unit")
        }
        for ed in EDITORS
    }
    for layer, factor in enumerate(factors):
        rf = rome_factors[layer]
        basis = ae_factors[layer]
        for i, (rk, ak) in enumerate(keys):
            dual = _extract_duals_at_layer(rk[layer], ak[layer], rf, basis, ae_hp.l2)
            neg = factor.bare_neg[[j for j in range(20) if j != i]]
            for ed in EDITORS:
                vals = compute_oprank_controls_single_layer(
                    probes[i, :, layer, :], neg, dual[ed], dual[opposite(ed)]
                )
                for k, v in vals.items():
                    buf[ed][k][i, layer] = v
    return {ed: summarize_components(buf[ed]) for ed in EDITORS}


@torch.no_grad()
def replay_bank_deepseek(
    model: Any,
    tok: Any,
    bank: list[dict[str, Any]],
    editors: dict[str, Any],
    factors: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    depth = p35c.DEPTH
    probes, keys = p35_capture(model, tok, bank, editors)
    contexts = [FrozenContextFactor.build(probes[:, :, layer]) for layer in range(depth)]
    buf = {
        ed: {
            k: np.full((20, depth, 2), np.nan)
            for k in ("own", "swapped_raw", "swapped_unit", "plain_key_unit")
        }
        for ed in EDITORS
    }
    for layer, i, pk, dual in p35_iter_duals(
        probes, keys, factors, editors["alphaedit"].hparams.l2
    ):
        neg = contexts[layer].bare_neg[[j for j in range(20) if j != i]]
        p35_record_controls(buf, i, layer, pk, neg, dual)
    return {ed: summarize_components(buf[ed]) for ed in EDITORS}


def run_model(tag: str, device: str) -> None:
    verify_frozen_oprank_hash()
    if file_sha(MB_MANIFEST) != p35c.BANK_SHA:
        raise ValueError("multibank_manifest.json hash mismatch")
    manifest = read_json(MB_MANIFEST)
    zsre_orig_bank = load_dataset_payload("zsre")["bank"]
    banks = [("bank_00_orig", zsre_orig_bank)] + [(bid, manifest["zsre_banks"][bid]) for bid in BANK_IDS]

    # Reference saved outputs for strict parity checks
    if tag == "deepseek-llm-7b-base":
        saved_orig = read_json(p35c.LOC / "oprank_ros_zsre.json")["original"]["mechanism"]
        saved_mb = read_json(p35c.MULTIBANK)["datasets"]["zsre"]["banks"]
    else:
        saved_orig = read_replay(tag)["zsre"]
        saved_mb = read_json(ROOT / f"results/phase21_oprank/multibank/static_banks_{tag}.json")["zsre"]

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

    out_banks: dict[str, Any] = {}
    parity_checks: dict[str, Any] = {"orig_exact": False, "mb_full_exact_count": 0}

    for bid, bank_rows in banks:
        if tag == "deepseek-llm-7b-base":
            res = replay_bank_deepseek(model, tok, bank_rows, editors, factors)
        else:
            res = replay_bank_llama_or_qwen(
                model, tok, tag, bank_rows, depth, rome_hp, ae_hp, rome_factors, ae_factors
            )

        # Verify exact parity
        if bid == "bank_00_orig":
            for ed in EDITORS:
                for pol in (STATIC, "Static-SwappedRaw", "Static-SwappedUnit", "Static-PlainKeyUnit"):
                    ref = saved_orig[ed][pol]
                    got = res[ed][pol]
                    if (
                        got["selected_layer"] != ref["selected_layer"]
                        or got["bank_picks"] != ref["bank_picks"]
                    ):
                        raise AssertionError(f"Orig parity failed {tag}/{ed}/{pol}: got={got['selected_layer']} ref={ref['selected_layer']}")
            parity_checks["orig_exact"] = True
        else:
            for ed in EDITORS:
                ref_l = int(saved_mb[bid]["editors"][ed]["selected_layer"])
                got_l = int(res[ed][STATIC]["selected_layer"])
                if got_l != ref_l:
                    raise AssertionError(f"Multibank Full parity failed {tag}/{bid}/{ed}: got={got_l} ref={ref_l}")
            parity_checks["mb_full_exact_count"] += 1

        out_banks[bid] = {
            "case_ids": [str(b["case_id"]) for b in bank_rows],
            "rome": {
                "full": _compact_policy(res["rome"][STATIC]),
                "swapped_raw": _compact_policy(res["rome"]["Static-SwappedRaw"]),
                "rescaled_swap": _compact_policy(res["rome"]["Static-SwappedUnit"]),
                "rescaled_key": _compact_policy(res["rome"]["Static-PlainKeyUnit"]),
            },
            "alphaedit": {
                "full": _compact_policy(res["alphaedit"][STATIC]),
                "swapped_raw": _compact_policy(res["alphaedit"]["Static-SwappedRaw"]),
                "rescaled_swap": _compact_policy(res["alphaedit"]["Static-SwappedUnit"]),
                "rescaled_key": _compact_policy(res["alphaedit"]["Static-PlainKeyUnit"]),
            },
        }
        r_full = out_banks[bid]["rome"]["full"]
        r_rs = out_banks[bid]["rome"]["rescaled_swap"]
        print(
            f"[{tag}] {bid}: ROME Full=L{r_full['selected_layer']}({r_full['top1_votes']}/20,m={r_full['vote_margin']}) "
            f"| RescaledSwap=L{r_rs['selected_layer']}({r_rs['top1_votes']}/20,m={r_rs['vote_margin']}) "
            f"| same={r_full['selected_layer'] == r_rs['selected_layer']}",
            flush=True,
        )

    payload = {
        "model": tag,
        "depth": depth,
        "oprank_sha256": FROZEN_OPRANK_SHA256,
        "multibank_sha256": p35c.BANK_SHA,
        "elapsed_s": time.monotonic() - t0,
        "parity_checks": parity_checks,
        "banks": out_banks,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save(OUT_DIR / f"zsre_table3_stability_{tag}.json", payload)
    print(f"[ok] Saved {OUT_DIR / f'zsre_table3_stability_{tag}.json'} in {payload['elapsed_s']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=ALL_MODELS, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    with torch.cuda.device(args.device):
        run_model(args.model, args.device)


if __name__ == "__main__":
    main()
