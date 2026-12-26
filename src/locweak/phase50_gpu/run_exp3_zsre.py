"""Llama/ROME ZsRE decoding audit and independent bank-only Spillover replay."""

import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ..phase4_utils import lock, norm_text, save
from ..phase16_eval import datasets
from ..phase21_oprank.oprank_frozen import select_oprank_static_from_bank
from ..phase28_fixed.run_missing_endpoints import checkpoint
from ..phase48_experiments import run_exp1_restricted_replay as replay
from .plan_and_load import (
    LL,
    OUT,
    ROOT,
    TEN_BANKS,
    ZS,
    R,
    check_device,
    endpoint_key,
    r2,
    read_json,
    records,
    require,
    scan,
    yield_and_acquire_gpu,
)
from .run_parity_gate import Evaluator, compare, require_gate

GEN = OUT / "exp3/generations"
PROBES = OUT / "exp3/probe_diagnostics"
LAYERS = (1, 23, 5)
BANKS = ["bank_00_orig", *TEN_BANKS]
CONDITIONS = ("orig_19_other", "sub_2_other", "same_2_rel")


def targets():
    rows = replay.load_dataset_payload(ZS)["test"]
    require(
        len(rows) == 200
        and sum(len(r["base_correct_loc_indices"][LL]) for r in rows) == 27,
        ZS,
    )
    return {str(r["case_id"]): r for r in sorted(rows, key=lambda r: r["case_id"])}


def screening_batches(rows):
    """Reconstruct the W0 batch companions and order from the original screen."""
    screen = read_json(ROOT / "data/phase16_formal/screening/screen_llama3.1.json")[
        "datasets"
    ]["zsre"]
    raw = {r["case_id"]: r for r in datasets.load_raw_knowedit("zsre")[0]}
    wanted = {r["orig_case_id"]: r for r in rows.values()}
    jobs = []
    for screen_row in screen:
        orig = screen_row["case_id"]
        if orig in wanted:
            for field in ("base_loc_outputs", "base_correct_loc_indices"):
                require(screen_row[field] == wanted[orig][field][LL], (orig, field))
            require(raw[orig]["locality"] == wanted[orig]["locality"], orig)
        if "base_loc_outputs" in screen_row:
            for j, item in enumerate(raw[orig]["locality"]):
                jobs.append(
                    (
                        wanted[orig]["case_id"] if orig in wanted else None,
                        j,
                        item["prompt"],
                    )
                )
    require(sum(cid is not None for cid, _, _ in jobs) == 400, "Incomplete W0 screen")
    for i in range(0, len(jobs), 32):
        batch = jobs[i : i + 32]
        if any(cid is not None for cid, _, _ in batch):
            yield batch


def correctness(row, texts):
    return [
        datasets.matches_any_alias(t, item["targets"])
        for t, item in zip(texts, row["locality"], strict=True)
    ]


def base_generations(ev, rows):
    outputs = {cid: [None, None] for cid in rows}
    for batch in screening_batches(rows):
        texts = datasets.generate_text(
            ev.model, ev.tok, [x[2] for x in batch], 12, use_cache=True
        )
        for (cid, j, _), text in zip(batch, texts, strict=True):
            if cid is not None:
                outputs[cid][j] = text
    for cid, row in rows.items():
        texts = outputs[cid]
        prefixes = {
            str(j): " ".join(
                t.casefold().split()[
                    : max(1, len(row["locality"][j]["targets"][0].split()))
                ]
            )
            for j, t in enumerate(texts)
        }
        require(prefixes == row["base_loc_outputs"][LL], ("base prefixes", cid))
        correct = [i for i, ok in enumerate(correctness(row, texts)) if ok]
        require(
            correct == row["base_correct_loc_indices"][LL], ("base correctness", cid)
        )
    return outputs


def capture_post(ev, key, row, base):
    generated = []
    original = datasets.generate_text
    start = 1 + len(row["generalization_prompts"])

    def capture(model, tok, prompts, *args, **kwargs):
        texts = original(model, tok, prompts, *args, **kwargs)
        require(
            prompts[start : start + 2] == [x["prompt"] for x in row["locality"]], key
        )
        generated.extend(texts[start : start + 2])
        return texts

    with patch.object(datasets, "generate_text", capture):
        rec = ev.evaluate(key)
    prefixes = row["base_loc_outputs"][LL]
    retained = [
        datasets.FactualEvaluator.matches_target(t, prefixes[str(i)])
        for i, t in enumerate(generated)
    ]
    require(len(generated) == 2 and sum(retained) == rec["n_loc_retained"], key)
    return dict(
        **rec,
        loc_indices=[0, 1],
        base_loc_outputs=base,
        base_prefixes=prefixes,
        base_loc_correct=correctness(row, base),
        post_loc_outputs=generated,
        post_loc_correct=correctness(row, generated),
        post_loc_retained=retained,
    )


def run_3a(shard, device):
    rows = targets()
    cache = r2.load_all_endpoints()
    path = GEN / f"exp3a_llama3.1_rome_s{shard}.jsonl"
    jobs = [(ZS, LL, R, cid, l) for l in LAYERS for cid in list(rows)[shard::4]]
    for rec in records(path):
        key = endpoint_key(rec)
        compare(rec, cache[key])
        jobs.remove(key)
    if not jobs:
        return
    ev = Evaluator(LL, device)
    base = base_generations(ev, rows)
    save(GEN / f"base_llama3.1_s{shard}.json", base)
    for key in jobs:
        cid = key[3]
        rec = capture_post(ev, key, rows[cid], base[cid])
        compare(rec, cache[key])
        checkpoint(path, rec)
        if cid == list(rows)[shard::4][-1]:
            print(f"3a shard {shard} L{key[-1]} complete", flush=True)


def reference_banks():
    """Only raw IDs from the reference manifests can index Relation_Specificity."""
    extra = read_json(replay.MB_MANIFEST)["zsre_banks"]
    raw = read_json(ROOT / "data/phase16_formal/raw/zsre_test.json")
    banks = {
        BANKS[0]: replay.load_dataset_payload("zsre")["bank"],
        **{b: extra[b] for b in TEN_BANKS},
    }
    seen = set()
    for bid, bank in banks.items():
        require(len(bank) == 20, bid)
        for row in bank:
            rid = row.get("raw_id", row["case_id"])
            require(rid.startswith("zsre_") and rid not in seen, rid)
            seen.add(rid)
            src = raw[int(rid.removeprefix("zsre_"))]
            require(all(src[k].strip() == row[k] for k in ("subject", "prompt")), rid)
            prompts = [
                x["prompt"].strip() for x in src["locality"]["Relation_Specificity"]
            ]
            require(
                len(prompts) == 2 and all(row["subject"] in p for p in prompts), rid
            )
            row["same_subject"] = prompts
    return banks


def audit_disjoint(banks):
    # Only identity fields participate in the leakage check.
    held = replay.load_dataset_payload(ZS)["test"]
    ids = {r["orig_case_id"] for r in held}
    subjects = {norm_text(r["subject"]) for r in held}
    for bank in banks.values():
        for r in bank:
            require(
                r.get("raw_id", r["case_id"]) not in ids
                and norm_text(r["subject"]) not in subjects,
                f"Reference overlap: {r['case_id']}",
            )


def expected_layers():
    with np.load(replay.OUT_DIR / f"exp1_raw_{LL}.npz") as data:
        picks = {
            b: r2.static_pick_from_ts(
                data[f"{ZS}__{b}__rome__own"], r2.cand_mask(32, "C0_full")
            )["selected_layer"]
            for b in BANKS
        }
    require(
        picks[BANKS[0]] == 23 and Counter(picks[b] for b in TEN_BANKS) == {1: 9, 2: 1},
        picks,
    )
    return picks


@torch.no_grad()
def replay_conditions(model, tok, bid, bank, factors):
    depth = scan.DEPTHS[LL]
    pairs = [(r["subject"], q) for r in bank for q in r["same_subject"]]
    same = torch.cat(
        [
            replay.capture_keys_all_layers(model, tok, pairs[i : i + 24], depth)
            for i in range(0, len(pairs), 24)
        ]
    ).view(20, 2, depth, -1)
    subsets = []
    for row in bank:
        seed = hashlib.sha256(f"phase50_3b|{bid}|{row['case_id']}".encode()).hexdigest()
        subsets.append(sorted(random.Random(int(seed, 16)).sample(range(19), 2)))

    # Observe the frozen replay at its control function. Its layer/item/editor loop
    # supplies the actual Gen3 probes, leave-one-out negatives and extracted duals.
    original = replay.compute_oprank_controls_single_layer
    count = 0
    extra = np.full((2, 20, depth, 2), np.nan)

    def observe(pk, neg, dual, swapped):
        nonlocal count
        pair, ed = divmod(count, len(replay.EDITORS))
        layer, i = divmod(pair, 20)
        count += 1
        vals = original(pk, neg, dual, swapped)
        if replay.EDITORS[ed] == R:
            for j, nk in enumerate((neg[subsets[i]], same[i, :, layer])):
                extra[j, i, layer] = replay.compute_transfer_spillover_single_layer(
                    pk[1:3], nk, dual
                )
        return vals

    with patch.object(replay, "compute_oprank_controls_single_layer", observe):
        buf, _, _ = replay.replay_bank_llama_or_qwen(model, tok, bank, depth, *factors)
    require(count == 20 * depth * 2, bid)
    orig = buf[R]["own"]
    results = {}
    for name, ts in zip(CONDITIONS, (orig, *extra), strict=True):
        require(
            np.array_equal(ts[:, :, 0], orig[:, :, 0], equal_nan=True)
            and np.array_equal(np.isfinite(ts), np.isfinite(orig)),
            f"Transfer or candidate drift {bid}",
        )
        sel, picks, scores = select_oprank_static_from_bank(orig[:, :, 0], ts[:, :, 1])
        results[name] = {"selected_layer": sel, "picks": picks, "mean_scores": scores}
    return {"bank_id": bid, "conditions": results, "other_subset_positions": subsets}


def run_3b(shard, device):
    banks = reference_banks()
    audit_disjoint(banks)
    expected = expected_layers()
    path = PROBES / f"exp3b_llama3.1_rome_s{shard}.jsonl"
    todo = BANKS[3 * shard : 3 * shard + 3]
    for r in records(path):
        require(
            r["conditions"][CONDITIONS[0]]["selected_layer"] == expected[r["bank_id"]],
            path,
        )
        todo.remove(r["bank_id"])
    if not todo:
        return
    model, tok = scan.load_model(LL, device)
    cov, _ = replay._cov(LL)
    rhp = replay.rome_config_for(LL, cov, None)
    ahp = replay.alphaedit_config_for(LL, cov, None)

    def load(folder, stem):
        return [
            torch.load(
                Path(folder) / f"{stem}{l}.pt", map_location="cpu", weights_only=True
            ).to(device)
            for l in range(scan.DEPTHS[LL])
        ]

    factors = (
        rhp,
        ahp,
        load(rhp.proxy_mom2_cache, "layer_"),
        load(ahp.cov_cache_dir, "null_u_layer_"),
    )
    for bid in todo:
        rec = replay_conditions(model, tok, bid, banks[bid], factors)
        require(
            rec["conditions"][CONDITIONS[0]]["selected_layer"] == expected[bid], bid
        )
        checkpoint(path, rec)
        print(
            bid,
            {k: v["selected_layer"] for k, v in rec["conditions"].items()},
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("3a", "3b"), required=True)
    parser.add_argument("--shard-id", type=int, choices=range(4), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    check_device(args.device, args.shard_id)
    require_gate()
    folder, run = (GEN, run_3a) if args.mode == "3a" else (PROBES, run_3b)
    with lock(folder / f"shard_{args.shard_id}.lock"):
        yield_and_acquire_gpu(args.device)
        run(args.shard_id, args.device)


if __name__ == "__main__":
    main()
