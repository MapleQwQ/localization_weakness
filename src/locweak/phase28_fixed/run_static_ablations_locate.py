"""Replay the four original unlabeled banks. Use --summarize-missing on CPU afterwards."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..empirical.config import alphaedit_config_for, load_model_bf16, rome_config_for
from ..empirical.runner import _cov
from ..method_v9 import trajectory as tr
from ..model_utils import get_num_layers
from ..phase4_utils import save
from ..phase16_eval.ros_frozen import gen3_contexts, select_best_layer_strict
from ..phase16_eval.run_cal import build_dataset_bank_factors, capture_keys_all_layers
from ..phase16_eval.screen_knowedit import ensure_gpu_ready
from ..phase21_oprank.oprank_frozen import (
    compute_oprank_controls_single_layer,
    score_oprank_from_arrays,
    select_oprank_static_from_bank,
)
from ..phase21_oprank.run_m1_m2_locators import (
    _extract_duals_at_layer,
    load_dataset_payload,
)
from ..types import EditRequest
from .common import (
    BUNDLES,
    CONFIRM,
    CONTROLS,
    DATASETS,
    EDITORS,
    FROZEN_OPRANK_SHA256,
    MODELS,
    P21,
    P28_OUT_DIR,
    PRIMARY,
    STATIC,
    UNFILTERED_LGA_CF_LAYERS,
    Job,
    Record,
    family,
    load_merged_primary_endpoints,
    opposite,
    read,
    read_replay,
    replay_path,
    rows,
    verify_frozen_oprank_hash,
)


def select_static_modal_layer(scores: list[list[float | None]]) -> Record:
    """Apply the modal tie-break embedded in select_oprank_static_from_bank to any score."""
    decisions = [select_best_layer_strict(s) for s in scores]
    picks = [d.selected_layer for d in decisions]
    valid = [p for p in picks if p is not None]
    if not valid:
        raise ValueError("No valid bank picks")
    matrix = np.asarray(scores, dtype=float)
    means = [float(np.nanmean(col)) if np.isfinite(col).any() else -1.0 for col in matrix.T]
    counts = Counter(valid)
    order = sorted(range(len(means)), key=lambda i: (-counts[i], -means[i], i))
    best = order[0]
    ties = sorted(i for i in counts if counts[i] == counts[best])
    return {
        "selected_layer": best,
        "bank_picks": picks,
        "bank_pick_counts": dict(counts),
        "bank_mean_scores": means,
        "modal_ties": ties,
        "vote_margin": counts[best] - (counts[order[1]] if len(order) > 1 else 0),
        "mean_score_margin_among_tied": means[best] - means[order[1]] if len(ties) > 1 else None,
        "item_margins": [
            float(best_two[-1] - best_two[-2]) if len(best_two) > 1 else None
            for best_two in (np.sort(row[np.isfinite(row)])[-2:] for row in matrix)
        ],
        "item_tie_counts": [d.tie_count for d in decisions],
        "scores": scores,
        "available": np.isfinite(matrix).tolist(),
    }


def summarize_components(components: dict[str, np.ndarray]) -> Record:
    out: Record = {}
    for key, name in (
        ("own", STATIC),
        ("swapped_raw", "Static-SwappedRaw"),
        ("swapped_unit", "Static-SwappedUnit"),
        ("plain_key_unit", "Static-PlainKeyUnit"),
    ):
        values = components[key]
        scores = [score_oprank_from_arrays(pair[:, 0], pair[:, 1]) for pair in values]
        out[name] = select_static_modal_layer([s["OpRank-AllL"] for s in scores])
        out[name]["transfer_spillover"] = np.where(np.isfinite(values), values, None).tolist()
        if key == "own":
            for suffix in ("TransferOnly", "SpilloverOnly"):
                out[f"Static-{suffix}"] = select_static_modal_layer([s[f"OpRank-{suffix}"] for s in scores])
            expected = select_oprank_static_from_bank(values[:, :, 0], values[:, :, 1])
            if (
                out[name]["selected_layer"],
                out[name]["bank_picks"],
                out[name]["bank_mean_scores"],
            ) != expected:
                raise AssertionError("Full voting differs from frozen selector")
    return out


@torch.no_grad()
def replay_bank(model: Any, tok: Any, tag: str, ds: str) -> Record:
    bank = load_dataset_payload(ds)["bank"]
    if len(bank) != 20 or len({str(b["case_id"]) for b in bank}) != 20:
        raise ValueError(f"Invalid bank for {ds}")
    depth = get_num_layers(model)
    cov, _ = _cov(tag)
    rome, ae = rome_config_for(tag, cov, None), alphaedit_config_for(tag, cov, None)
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
                tr.w0_cache(model, tok, req, "rome", rome)["keys"],
                tr.w0_cache(model, tok, req, "alphaedit", ae)["keys"],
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
        rf = torch.load(
            Path(rome.proxy_mom2_cache) / f"layer_{layer}.pt", map_location="cpu", weights_only=True
        ).to(probes.device)
        basis = torch.load(
            Path(ae.cov_cache_dir) / f"null_u_layer_{layer}.pt", map_location="cpu", weights_only=True
        ).to(probes.device)
        for i, (rk, ak) in enumerate(keys):
            dual = _extract_duals_at_layer(rk[layer], ak[layer], rf, basis, ae.l2)
            neg = factor.bare_neg[[j for j in range(20) if j != i]]
            for ed in EDITORS:
                vals = compute_oprank_controls_single_layer(
                    probes[i, :, layer, :], neg, dual[ed], dual[opposite(ed)]
                )
                for k, v in vals.items():
                    buf[ed][k][i, layer] = v
        del rf, basis
    result: Record = {ed: summarize_components(buf[ed]) for ed in EDITORS}
    result["case_ids"] = [str(b["case_id"]) for b in bank]
    for ed in EDITORS:
        if result[ed]["Static-SwappedRaw"] != result[opposite(ed)][STATIC]:
            raise AssertionError("Raw swap does not match opposite editor")
        for other, label in zip(EDITORS, ("SharedROME", "SharedAE")):
            result[ed][f"Static-{label}"] = result[other][STATIC]
    return result


def check_parity(tag: str, ds: str, result: Record, saved: Record) -> None:
    locs = list(rows(P21 / f"locators/oprank_{ds}_{tag}.jsonl"))
    ids = {str(r["case_id"]) for r in load_dataset_payload(ds)["test"]}
    if len(locs) != len(ids) or {str(r["case_id"]) for r in locs} != ids:
        raise ValueError(f"Incomplete locator coverage {ds}/{tag}")
    for ed in EDITORS:
        ref = saved[tag][ds][ed]
        full = result[ed][STATIC]
        if (
            full["selected_layer"] != ref["oprank_static_layer"]
            or full["bank_picks"] != ref["bank_picks"]
            or {str(k): v for k, v in full["bank_pick_counts"].items()} != ref["bank_pick_counts"]
            or full["bank_mean_scores"] != ref["bank_mean_scores"]
            or any(r["editors"][ed]["picks"][STATIC] != full["selected_layer"] for r in locs)
        ):
            raise AssertionError(f"Frozen static parity failed {ds}/{tag}/{ed}")


def locate(tag: str, device: str) -> None:
    saved = read(P21 / "oprank_complete_report.json")["oprank_static_layers"]
    done = read_replay(tag)
    for ds, result in done.items():
        check_parity(tag, ds, result, saved)
    if set(done) == set(PRIMARY):
        return
    ensure_gpu_ready(device, min_free_gb=25.0)
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    for ds in PRIMARY:
        if ds in done:
            continue
        result = replay_bank(model, tok, tag, ds)
        check_parity(tag, ds, result, saved)
        done[ds] = result
        save(replay_path(tag), {"model": tag, "sha256": FROZEN_OPRANK_SHA256, "datasets": done})
        print(tag, ds, "parity verified", flush=True)


def bundle_layers(ds: str, model: str, picks: Record) -> dict[str, set[int]]:
    layers = {
        "uniform_l5": {5},
        "uniform_l6": {6},
        "static_shared_raw": {
            picks[f"Static-{k}"]["selected_layer"] for k in ("SwappedRaw", "SharedROME", "SharedAE")
        },
    }
    if family(ds) == "cf_sealed":
        layers["unfiltered_lga_cf"] = {UNFILTERED_LGA_CF_LAYERS[model]}
    suffix = "confirm" if ds in CONFIRM else "primary"
    layers[f"static_ablations_{suffix}"] = {
        picks[f"Static-{k}"]["selected_layer"] for k in CONTROLS if k != "SwappedRaw"
    }
    return layers


def summarize_missing() -> None:
    bundles: dict[str, set[Job]] = {b: set() for b in BUNDLES}
    for model in MODELS:
        replay = read_replay(model)
        if set(replay) != set(PRIMARY):
            raise ValueError(f"Complete the static bank replay for {model} first")
        for ds in DATASETS:
            ids = [str(r["case_id"]) for r in load_dataset_payload(ds)["test"]]
            for ed in EDITORS:
                cache = load_merged_primary_endpoints(ds, model, ed)
                for name, layers in bundle_layers(ds, model, replay[family(ds)][ed]).items():
                    bundles[name].update(
                        (ds, model, ed, cid, l) for cid in ids for l in layers if (cid, l) not in cache
                    )
    union = set().union(*bundles.values())
    counts = {k: len(v) for k, v in bundles.items()}
    save(
        P28_OUT_DIR / "missing_endpoints_manifest.json",
        {
            "sha256": FROZEN_OPRANK_SHA256,
            "fields": ["dataset", "model", "editor", "case_id", "layer"],
            "counts": counts,
            "bundles": {k: sorted(v) for k, v in bundles.items()},
            "union": sorted(union),
            "union_count": len(union),
        },
    )
    print(f"{'Bundle':30} {'Missing':>8}")
    for k, n in {**counts, "Deduplicated union": len(union)}.items():
        print(f"{k:30} {n:8d}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--device")
    parser.add_argument("--summarize-missing", action="store_true")
    args = parser.parse_args()
    verify_frozen_oprank_hash()
    if args.summarize_missing:
        summarize_missing()
    elif args.model and args.device:
        with torch.cuda.device(args.device):
            locate(args.model, args.device)
    else:
        parser.error("Provide --model and --device or --summarize-missing")


if __name__ == "__main__":
    main()
