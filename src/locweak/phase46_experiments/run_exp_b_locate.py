"""Experiment B (Phase 46) Step 1: Forward-only replay across the 10 disjoint CounterFact
and 10 disjoint ZsRE reference sets (+ main bank_00_orig parity checks) for:
  - Full OpRank-Static (AlphaEdit)
  - Key with ROME scale (bare prompt key scaled to ROME's c_0)
  - Key with AlphaEdit scale (bare prompt key scaled to AlphaEdit's c_0)

Also tracks exact numerical candidate validity masks (finite Transfer & Spillover for each
control at each prompt x layer) and verifies common-candidate consistency whenever any
prompt-layer pair differs in validity across controls!

Zero modifications to oprank_frozen.py or multibank_manifest.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
from ..phase16_eval.ros_frozen import FrozenContextFactor, gen3_contexts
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
from ..types import EditRequest

OUT_DIR = ROOT / "results/phase46_experiments"
MB_MANIFEST = ROOT / "data/phase21_oprank/multibank_manifest.json"
BANK_IDS = tuple(f"bank_{b:02d}" for b in range(1, 11))
ALL_MODELS = ("deepseek-llm-7b-base", "llama3.1", "qwen3-8B")


def acquire_gpu(device: str, min_free_gb: float = 35.0, timeout_s: float = 120.0) -> None:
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
    }


def _vote_from_components(arr: np.ndarray) -> dict[str, Any]:
    """Exact voting via summarize_components on a (20, depth, 2) [T, B] array."""
    rec = summarize_components({k: arr for k in ("own", "swapped_raw", "swapped_unit", "plain_key_unit")})[STATIC]
    return _compact_policy(rec)


def _extract_bank_record(buf: dict[str, dict[str, np.ndarray]], depth: int) -> dict[str, Any]:
    """Summarize all controls, candidate availability masks, and common-candidate consistency."""
    res = {ed: summarize_components(buf[ed]) for ed in EDITORS}

    # Three core AlphaEdit controls + ROME controls for parity
    ae_full_arr = buf["alphaedit"]["own"]
    ae_key_arr = buf["alphaedit"]["plain_key_unit"]
    r_key_arr = buf["rome"]["plain_key_unit"]

    m_ae_full = np.isfinite(ae_full_arr).all(axis=2)  # (20, depth)
    m_ae_key = np.isfinite(ae_key_arr).all(axis=2)
    m_r_key = np.isfinite(r_key_arr).all(axis=2)
    m_common_3 = m_ae_full & m_ae_key & m_r_key
    m_common_key2 = m_ae_key & m_r_key

    total_slots = 20 * depth
    avail = {
        "total_slots": int(total_slots),
        "ae_full_valid": int(m_ae_full.sum()),
        "ae_key_valid": int(m_ae_key.sum()),
        "rome_key_valid": int(m_r_key.sum()),
        "common_3_valid": int(m_common_3.sum()),
        "common_key2_valid": int(m_common_key2.sum()),
        "identical_3": bool(np.array_equal(m_ae_full, m_ae_key) and np.array_equal(m_ae_full, m_r_key)),
        "identical_key2": bool(np.array_equal(m_ae_key, m_r_key)),
    }

    # Common-candidate consistency check (mask to common_3 and common_key2)
    def masked_vote(arr: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        tmp = arr.copy()
        tmp[~mask] = np.nan
        return _vote_from_components(tmp)

    common_check: dict[str, Any] = {}
    if not avail["identical_3"]:
        c3_full = masked_vote(ae_full_arr, m_common_3)
        c3_ae_key = masked_vote(ae_key_arr, m_common_3)
        c3_r_key = masked_vote(r_key_arr, m_common_3)
        common_check["common_3"] = {
            "ae_full_layer": c3_full["selected_layer"],
            "ae_key_layer": c3_ae_key["selected_layer"],
            "rome_key_layer": c3_r_key["selected_layer"],
            "unchanged_all": (
                c3_full["selected_layer"] == int(res["alphaedit"][STATIC]["selected_layer"])
                and c3_ae_key["selected_layer"] == int(res["alphaedit"]["Static-PlainKeyUnit"]["selected_layer"])
                and c3_r_key["selected_layer"] == int(res["rome"]["Static-PlainKeyUnit"]["selected_layer"])
            ),
        }
    if not avail["identical_key2"]:
        c2_ae_key = masked_vote(ae_key_arr, m_common_key2)
        c2_r_key = masked_vote(r_key_arr, m_common_key2)
        common_check["common_key2"] = {
            "ae_key_layer": c2_ae_key["selected_layer"],
            "rome_key_layer": c2_r_key["selected_layer"],
            "unchanged_both": (
                c2_ae_key["selected_layer"] == int(res["alphaedit"]["Static-PlainKeyUnit"]["selected_layer"])
                and c2_r_key["selected_layer"] == int(res["rome"]["Static-PlainKeyUnit"]["selected_layer"])
            ),
        }

    return {
        "res": res,
        "availability": avail,
        "common_check": common_check,
        "record": {
            "availability": avail,
            "common_check": common_check,
            "alphaedit": {
                "full": _compact_policy(res["alphaedit"][STATIC]),
                "key_ae_scale": _compact_policy(res["alphaedit"]["Static-PlainKeyUnit"]),
                "key_rome_scale": _compact_policy(res["rome"]["Static-PlainKeyUnit"]),
                "rescaled_swap": _compact_policy(res["alphaedit"]["Static-SwappedUnit"]),
            },
            "rome": {
                "full": _compact_policy(res["rome"][STATIC]),
                "rescaled_swap": _compact_policy(res["rome"]["Static-SwappedUnit"]),
                "rescaled_key": _compact_policy(res["rome"]["Static-PlainKeyUnit"]),
            },
        },
    }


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
) -> dict[str, dict[str, np.ndarray]]:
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
    return buf


@torch.no_grad()
def replay_bank_deepseek(
    model: Any,
    tok: Any,
    bank: list[dict[str, Any]],
    editors: dict[str, Any],
    factors: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, dict[str, np.ndarray]]:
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
    return buf


def run_model(tag: str, device: str) -> None:
    verify_frozen_oprank_hash()
    if file_sha(MB_MANIFEST) != p35c.BANK_SHA:
        raise ValueError("multibank_manifest.json hash mismatch")
    manifest = read_json(MB_MANIFEST)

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

    datasets_out: dict[str, Any] = {}
    for ds_key, orig_key, mb_key in dataset_specs:
        orig_bank = load_dataset_payload(orig_key)["bank"]
        banks = [("bank_00_orig", orig_bank)] + [(bid, manifest[mb_key][bid]) for bid in BANK_IDS]

        if tag == "deepseek-llm-7b-base":
            saved_orig = read_json(p35c.LOC / f"oprank_ros_{orig_key}.json")["original"]["mechanism"]
            mb_all = read_json(p35c.MULTIBANK)["datasets"]
            saved_mb = mb_all.get(orig_key, mb_all.get("cf" if orig_key == "cf_sealed" else orig_key))["banks"]
        else:
            saved_orig = read_replay(tag)[orig_key]
            mb_all = read_json(ROOT / f"results/phase21_oprank/multibank/static_banks_{tag}.json")
            saved_mb = mb_all["cf" if orig_key == "cf_sealed" else orig_key]

        ds_banks: dict[str, Any] = {}
        parity = {"orig_exact": False, "mb_full_exact": 0}
        for bid, bank_rows in banks:
            if tag == "deepseek-llm-7b-base":
                buf = replay_bank_deepseek(model, tok, bank_rows, editors, factors)
            else:
                buf = replay_bank_llama_or_qwen(
                    model, tok, bank_rows, depth, rome_hp, ae_hp, rome_factors, ae_factors
                )
            extracted = _extract_bank_record(buf, depth)
            res = extracted["res"]

            if bid == "bank_00_orig":
                for ed in EDITORS:
                    for pol in (STATIC, "Static-SwappedRaw", "Static-SwappedUnit", "Static-PlainKeyUnit"):
                        ref = saved_orig[ed][pol]
                        got = res[ed][pol]
                        if got["selected_layer"] != ref["selected_layer"] or got["bank_picks"] != ref["bank_picks"]:
                            raise AssertionError(f"Orig parity failed {tag}/{ds_key}/{ed}/{pol}: got={got['selected_layer']} ref={ref['selected_layer']}")
                parity["orig_exact"] = True
            else:
                for ed in EDITORS:
                    ref_l = int(saved_mb[bid]["editors"][ed]["selected_layer"])
                    got_l = int(res[ed][STATIC]["selected_layer"])
                    if got_l != ref_l:
                        raise AssertionError(f"Multibank parity failed {tag}/{ds_key}/{bid}/{ed}: got={got_l} ref={ref_l}")
                parity["mb_full_exact"] += 1

            ds_banks[bid] = {
                "case_ids": [str(b["case_id"]) for b in bank_rows],
                **extracted["record"],
            }
            ae = ds_banks[bid]["alphaedit"]
            av = ds_banks[bid]["availability"]
            print(
                f"[{tag}][{ds_key}] {bid}: AE Full=L{ae['full']['selected_layer']:2d} | "
                f"KeyAE=L{ae['key_ae_scale']['selected_layer']:2d} | KeyROME=L{ae['key_rome_scale']['selected_layer']:2d} | "
                f"avail_id3={av['identical_3']} ({av['common_3_valid']}/{av['total_slots']})",
                flush=True,
            )

        datasets_out[ds_key] = {"parity": parity, "banks": ds_banks}

    payload = {
        "model": tag,
        "depth": depth,
        "oprank_sha256": FROZEN_OPRANK_SHA256,
        "multibank_sha256": p35c.BANK_SHA,
        "elapsed_s": time.monotonic() - t0,
        "datasets": datasets_out,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save(OUT_DIR / f"exp_b_locate_{tag}.json", payload)
    print(f"[ok] Saved {OUT_DIR / f'exp_b_locate_{tag}.json'} in {payload['elapsed_s']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=ALL_MODELS, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    with torch.cuda.device(args.device):
        run_model(args.model, args.device)


if __name__ == "__main__":
    main()
