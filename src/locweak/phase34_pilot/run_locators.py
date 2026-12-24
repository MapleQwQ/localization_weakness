"""Frozen OpRank over unlabeled prompts. --extra-banks [N] adds disjoint 20-prompt replicates."""

import argparse
from collections import Counter
from hashlib import sha256

import numpy as np
import torch

from ..method_v9 import trajectory
from ..phase4_utils import fingerprint, save
from ..phase16_eval.ros_frozen import gen3_contexts, select_best_layer_strict
from ..phase16_eval.run_cal import capture_keys_all_layers
from ..phase21_oprank.oprank_frozen import (
    compute_transfer_spillover_single_layer,
    score_oprank_from_arrays,
    select_oprank_static_from_bank,
)
from ..types import EditRequest
from .datasets import DATASETS, read, unlabeled
from .editors import make_editor
from .prepare import manifest_path, models
from .registry import (
    EDITORS,
    FIXED_LAYERS,
    P34_RESULTS_DIR,
    PILOT_MODELS,
    checked_cov,
    load_pilot_model_bf16,
    verify_frozen_oprank,
)

METHODS = ("Random", "Fixed", "OpRank-Static", "Dynamic OpRank")


def locator_path(ds, tag):
    return P34_RESULTS_DIR / "locators" / f"{ds}_{tag}.json"


def random_layer(ds, tag, ed, cid):
    h = sha256(f"Phase34-Random-v1|{ds}|{tag}|{ed}|{cid}".encode()).digest()
    return int.from_bytes(h[:8], "big") % PILOT_MODELS[tag].depth


def static_summary(transfer, spillover):
    layer, picks, means = select_oprank_static_from_bank(transfer, spillover)
    if len(picks) != 20:
        raise ValueError("Expected 20 valid LOO votes")
    return {
        "layer": layer,
        "bank_picks": picks,
        "bank_pick_counts": {str(k): v for k, v in Counter(picks).items()},
        "bank_mean_scores": means,
    }


def load_manifest(ds, tag):
    if tag not in models(ds):
        raise ValueError((ds, tag))
    manifest = read(manifest_path(ds))
    if manifest["oprank_sha256"] != verify_frozen_oprank() or manifest["dataset"] != ds:
        raise ValueError("Manifest mismatch")
    return manifest


def load_checked_model(manifest, tag, device):
    model, tok, meta = load_pilot_model_bf16(tag, device_map={"": device})
    identity = meta["checkpoint_identity"]
    if identity != manifest["model_identities"][tag]:
        raise ValueError("W0 checkpoint changed")
    return model, tok, checked_cov(tag, identity)


def capture(model, tok, rows, depth, editors):
    pairs = [(r["subject"], q) for r in rows for q in gen3_contexts(r["prompt"])]
    keys = torch.cat(
        [
            capture_keys_all_layers(model, tok, pairs[i : i + 24], depth)
            for i in range(0, len(pairs), 24)
        ]
    ).view(len(rows), 3, depth, -1)
    cached = []
    for row in rows:
        req = EditRequest(
            id=row["case_id"],
            task="factual",
            subject=row["subject"],
            prompt=row["prompt"],
        )
        # Discard logits and all intermediate outputs. Only editor keys enter dual extraction.
        caches = {
            ed: {"keys": editor.w0_cache(model, tok, req, range(depth))["keys"]}
            for ed, editor in editors.items()
        }
        cached.append((req, caches))
    return keys, cached


def score_bank(model, tok, ds, tag, editors, bank, test):
    depth = PILOT_MODELS[tag].depth
    if len(bank) != 20:
        raise ValueError("Expected a full bank")
    bank_keys, bank_cache = capture(model, tok, bank, depth, editors)
    pos_keys, pos_cache = test
    keys = torch.cat([bank_keys, pos_keys])
    cache = bank_cache + pos_cache
    result = {}
    for ed, editor in editors.items():
        scores = np.full((len(cache), depth, 2), np.nan)
        for layer in range(depth):
            negatives = bank_keys[:, 0, layer]
            for i, (req, caches) in enumerate(cache):
                try:
                    dual = trajectory.extract_editor_dual(
                        model, tok, req, layer, ed, editor.hparams, caches[ed]
                    )
                except ValueError as exc:
                    if str(exc) != "Singular ROME projection":
                        raise
                    continue
                neg = (
                    torch.cat([negatives[:i], negatives[i + 1 :]])
                    if i < 20
                    else negatives
                )
                scores[i, layer] = compute_transfer_spillover_single_layer(
                    keys[i, 1:, layer], neg, dual
                )
        static = static_summary(scores[:20, :, 0], scores[:20, :, 1])
        cases = {}
        for (req, _), values in zip(pos_cache, scores[20:], strict=True):
            sc = score_oprank_from_arrays(*values.T)["OpRank-AllL"]
            layer = select_best_layer_strict(sc).selected_layer
            if layer is None:
                raise ValueError(f"No valid OpRank layer for {req.id}")
            picks = {
                "Random": random_layer(ds, tag, ed, req.id),
                "Fixed": FIXED_LAYERS[tag, ed],
                "OpRank-Static": static["layer"],
                "Dynamic OpRank": int(layer),
            }
            cases[req.id] = {"OpRank-AllL": sc, "picks": picks}
        result[ed] = {"static": static, "cases": cases}
    return {"bank_ids": [b["case_id"] for b in bank], "editors": result}


@torch.no_grad()
def run(ds, tag, device="cuda:0", extra_banks=0):
    manifest = load_manifest(ds, tag)
    extra = manifest["extra_bank_pool"]
    if extra_banks < 0 or 20 * extra_banks > len(extra):
        raise ValueError("Insufficient disjoint extra bank prompts")
    model, tok, cov = load_checked_model(manifest, tag, device)
    editors = {ed: make_editor(tag, ed, cov) for ed in EDITORS}
    test = capture(
        model,
        tok,
        [unlabeled(r) for r in manifest["test"] + manifest["preservation_fallback"]],
        PILOT_MODELS[tag].depth,
        editors,
    )
    banks = [manifest["bank"]] + [
        extra[i : i + 20] for i in range(0, extra_banks * 20, 20)
    ]
    results = [score_bank(model, tok, ds, tag, editors, bank, test) for bank in banks]
    verify_frozen_oprank()
    save(
        locator_path(ds, tag),
        dict(
            manifest_hash=fingerprint(manifest), **results[0], extra_banks=results[1:]
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True, choices=PILOT_MODELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--extra-banks", nargs="?", type=int, const=4, default=0)
    args = parser.parse_args()
    run(args.dataset, args.model, args.device, args.extra_banks)
