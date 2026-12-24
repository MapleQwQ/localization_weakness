"""Forward-only frozen Gen3 locators. Capture each request and each family bank once."""

import argparse
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from ..assets import read_json
from ..phase4_utils import file_sha, fingerprint, lock, save
from ..phase16_eval.ros_frozen import (
    FrozenContextFactor,
    gen3_contexts,
    score_layer_from_dual,
    select_best_layer_strict,
)
from ..phase16_eval.run_cal import capture_keys_all_layers
from ..phase21_oprank.oprank_frozen import (
    compute_oprank_controls_single_layer,
    compute_transfer_spillover_single_layer,
    score_oprank_from_arrays,
    select_oprank_static_from_bank,
)
from ..phase21_oprank.run_m1_m2_locators import _extract_duals_at_layer
from ..phase28_fixed.common import STATIC, family, opposite
from ..phase28_fixed.run_static_ablations_locate import summarize_components
from ..types import EditRequest
from .config import (
    ALL_DATASETS,
    BANK_IDS,
    BANK_MANIFEST,
    BANK_SHA,
    DEEPSEEK_COV_DIR,
    DEPTH,
    EDITORS,
    LOC,
    MULTIBANK,
    MULTIBANK_DATASETS,
    ORIGINAL,
    PRIMARY_DATASETS,
    checked_output,
    load_dataset_payload,
    load_manifest,
    load_model,
    make_editors,
    valid_rows,
    verify_frozen_oprank,
)

SWAPS = {
    "swapped_raw": "OpRank-Swapped-Raw",
    "swapped_unit": "OpRank-Swapped-Unit",
    "plain_key_unit": "OpRank-PlainKey-Unit",
}


def extra_banks():
    if file_sha(BANK_MANIFEST) != BANK_SHA:
        raise ValueError("Changed multibank manifest")
    data = read_json(BANK_MANIFEST)
    families = {"cf_sealed": data["cf_banks"], "zsre": data["zsre_banks"]}
    for banks in families.values():
        if set(banks) != set(BANK_IDS) or any(len(b) != 20 for b in banks.values()):
            raise ValueError("Invalid ten-bank panel")
    return families


def capture(model, tok, rows, editors):
    pairs = [(r["subject"], q) for r in rows for q in gen3_contexts(r["prompt"])]
    probes = torch.cat(
        [
            capture_keys_all_layers(model, tok, pairs[i : i + 24], DEPTH)
            for i in range(0, len(pairs), 24)
        ]
    ).view(len(rows), 3, DEPTH, -1)
    keys = []
    for r in rows:
        req = EditRequest(
            id=r["case_id"], task="factual", subject=r["subject"], prompt=r["prompt"]
        )
        keys.append(
            {
                ed: editor.w0_cache(model, tok, req, range(DEPTH))["keys"]
                for ed, editor in editors.items()
            }
        )
    return probes, keys


def factors_for(layer, device):
    return tuple(
        torch.load(
            DEEPSEEK_COV_DIR / f"{name}_{layer}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        ).to(device)
        for name in ("layer", "null_u_layer")
    )


def iter_duals(probes, keys, factors, l2):
    for layer in range(DEPTH):
        pair = factors[layer] if factors else factors_for(layer, probes.device)
        for i, k in enumerate(keys):
            dual = _extract_duals_at_layer(
                k["rome"][layer], k["alphaedit"][layer], *pair, l2
            )
            yield layer, i, probes[i, :, layer], dual


def components(n):
    return {
        ed: {key: np.full((n, DEPTH, 2), np.nan) for key in ("own", *SWAPS)}
        for ed in EDITORS
    }


def record_controls(buf, i, layer, pk, neg, dual):
    for ed in EDITORS:
        controls = compute_oprank_controls_single_layer(
            pk, neg, dual[ed], dual[opposite(ed)]
        )
        for name, pair in controls.items():
            buf[ed][name][i, layer] = pair


def static_summary(values):
    layer, picks, means = select_oprank_static_from_bank(
        values[:, :, 0], values[:, :, 1]
    )
    if len(picks) != 20:
        raise ValueError("Expected 20 LOO votes")
    counts = Counter(picks)
    ties = sorted(k for k, v in counts.items() if v == counts[layer])
    return {
        "selected_layer": layer,
        "bank_picks": picks,
        "bank_pick_counts": dict(counts),
        "bank_mean_scores": means,
        "modal_ties": ties,
        "had_modal_tie": len(ties) > 1,
    }


def score_bank(model, tok, bank, editors, factors, original):
    start = perf_counter()
    if len(bank) != 20 or len({b["case_id"] for b in bank}) != 20:
        raise ValueError("Invalid bank")
    probes, keys = capture(model, tok, bank, editors)
    contexts = [
        FrozenContextFactor.build(probes[:, :, layer]) for layer in range(DEPTH)
    ]
    bare = torch.stack([c.bare_neg for c in contexts], dim=1)
    buf = components(20)
    for layer, i, pk, dual in iter_duals(
        probes, keys, factors, editors["alphaedit"].hparams.l2
    ):
        neg = contexts[layer].bare_neg[[j for j in range(20) if j != i]]
        if original:
            record_controls(buf, i, layer, pk, neg, dual)
        else:
            for ed in EDITORS:
                buf[ed]["own"][i, layer] = compute_transfer_spillover_single_layer(
                    pk[1:], neg, dual[ed]
                )
    votes = {ed: static_summary(buf[ed]["own"]) for ed in EDITORS}
    summary = {"editors": votes, "bank_ids": [r["case_id"] for r in bank]}
    if original:
        replay = {ed: summarize_components(buf[ed]) for ed in EDITORS}
        for ed in EDITORS:
            if (
                replay[ed]["Static-SwappedRaw"] != replay[opposite(ed)][STATIC]
                or replay[ed][STATIC]["bank_picks"] != votes[ed]["bank_picks"]
                or replay[ed][STATIC]["selected_layer"] != votes[ed]["selected_layer"]
            ):
                raise ValueError("Original bank replay mismatch")
        summary["mechanism"] = replay
    summary["offline_both_editors_s"] = perf_counter() - start
    return summary, bare, contexts


def choose(scores):
    layer = select_best_layer_strict(scores).selected_layer
    if layer is None:
        raise ValueError("No finite locator score")
    return int(layer)


def dynamic_picks(values, ros):
    scores = score_oprank_from_arrays(*values["own"].T)
    for key, name in SWAPS.items():
        scores[name] = score_oprank_from_arrays(*values[key].T)["OpRank-AllL"]
    scores["ROS-Unit-AllL"] = ros
    return {name: choose(s) for name, s in scores.items()}


def score_requests(model, tok, rows, editors, factors, contexts, bare):
    probes, keys = capture(model, tok, rows, editors)
    n = len(rows)
    buf = components(n)
    ros = {ed: [[None] * DEPTH for _ in rows] for ed in EDITORS}
    spill = {ed: {bid: np.full((n, DEPTH), np.nan) for bid in bare} for ed in EDITORS}
    for layer, i, pk, dual in iter_duals(
        probes, keys, factors, editors["alphaedit"].hparams.l2
    ):
        context = contexts[layer]
        record_controls(buf, i, layer, pk, context.bare_neg, dual)
        for ed in EDITORS:
            d = dual[ed]
            ros[ed][i][layer] = score_layer_from_dual(pk, d, context)["ros_unit"]
            # Control A uses the same transfer for every bank. Keep the per-bank
            # matvec layout of run_targeted_controls, including the bank-zero replay.
            if bare and np.isfinite(buf[ed]["own"][i, layer, 0]):
                for bid, bk in bare.items():
                    spill[ed][bid][i, layer] = (bk[:, layer, :] @ d).abs().mean().item()
    picks = {ed: {} for ed in EDITORS}
    matched = {ed: {bid: {} for bid in BANK_IDS} for ed in EDITORS}
    for i, row in enumerate(rows):
        cid = row["case_id"]
        for ed in EDITORS:
            values = {k: v[i] for k, v in buf[ed].items()}
            picks[ed][cid] = dynamic_picks(values, ros[ed][i])
            for bid, neg in spill[ed].items():
                scores = score_oprank_from_arrays(values["own"][:, 0], neg[i])
                layer = choose(scores["OpRank-AllL"])
                if bid == ORIGINAL:
                    if layer != picks[ed][cid]["OpRank-AllL"]:
                        raise ValueError(f"Control A bank-zero mismatch {ed}/{cid}")
                else:
                    matched[ed][bid][cid] = layer
    return picks, matched


@torch.no_grad()
def run(device, datasets=ALL_DATASETS):
    manifest = load_manifest()
    digest = fingerprint(manifest)
    extra = extra_banks()
    model, tok = load_model(device)
    editors = make_editors()
    # Preload on 80 GB A100s. Stream layer by layer on smaller devices.
    factors = (
        [factors_for(layer, device) for layer in range(DEPTH)]
        if torch.cuda.mem_get_info(device)[0] > 40 * 2**30
        else []
    )
    for fam in PRIMARY_DATASETS:
        targets = [ds for ds in datasets if family(ds) == fam]
        if not targets:
            continue
        bank = load_dataset_payload(fam)["bank"]
        original, b0, contexts = score_bank(model, tok, bank, editors, factors, True)
        summaries, bare = {}, {}
        if fam in MULTIBANK_DATASETS:
            bare[ORIGINAL] = b0
            for bid in BANK_IDS:
                summaries[bid], bare[bid], _ = score_bank(
                    model, tok, extra[fam][bid], editors, factors, False
                )
        for ds in targets:
            if load_dataset_payload(ds)["bank"] != bank:
                raise ValueError(f"Bank inheritance changed {ds}")
            test = valid_rows(manifest, ds)
            picks, matched = score_requests(
                model, tok, test, editors, factors, contexts, bare
            )
            verify_frozen_oprank()
            save(
                LOC / f"oprank_ros_{ds}.json",
                {
                    "manifest_hash": digest,
                    "dataset": ds,
                    "original": original,
                    "picks": picks,
                },
            )
            if bare:
                with lock(MULTIBANK.with_suffix(".lock")):
                    out = (
                        checked_output(MULTIBANK, digest)
                        if MULTIBANK.exists()
                        else {
                            "manifest_hash": digest,
                            "manifest_sha256": BANK_SHA,
                            "datasets": {},
                        }
                    )
                    out["datasets"][ds] = {
                        "banks": summaries,
                        "same_bank_alll": matched,
                        "bank0_parity_checked": len(test) * 2,
                        "bank0_parity_mismatches": 0,
                    }
                    save(MULTIBANK, out)
            print(
                ds,
                len(test),
                {ed: original["editors"][ed]["selected_layer"] for ed in EDITORS},
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--datasets", nargs="+", choices=ALL_DATASETS, default=ALL_DATASETS
    )
    args = parser.parse_args()
    run(args.device, args.datasets)
