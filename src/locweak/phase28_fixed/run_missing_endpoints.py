"""Execute selected manifest bundles with one writer per model and atomic JSONL checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..empirical.fast_eval import PreparedMMLUPanel
from ..empirical.metrics_v7 import compute_empirical_h
from ..phase4_utils import atomic_write
from ..phase16_eval.datasets import evaluate_post_edit_unified, to_edit_request
from ..phase16_eval.run_cal import _make_editor
from ..phase16_eval.screen_knowedit import ensure_gpu_ready
from ..phase21_oprank.run_m1_m2_locators import load_dataset_payload
from ..types import EditRequest, LocalizationResult
from .common import (
    BUNDLES,
    DATASETS,
    EDITORS,
    FROZEN_OPRANK_SHA256,
    MODELS,
    P28_OUT_DIR,
    Job,
    Record,
    load_merged_primary_endpoints,
    read,
    verify_frozen_oprank_hash,
)


def pending_jobs(manifest: Record, tag: str, bundles: set[str]) -> list[Job]:
    if manifest["sha256"] != FROZEN_OPRANK_SHA256:
        raise ValueError("Stale manifest")
    if not bundles or bundles.difference(BUNDLES):
        raise ValueError(f"Choose bundles from {BUNDLES}")
    jobs: set[Job] = set()
    for name in bundles:
        for ds, m, ed, cid, layer in manifest["bundles"][name]:
            if m != tag:
                continue
            if ds not in DATASETS or ed not in EDITORS or not 0 <= layer < PHASE7_MODELS[m].depth:
                raise ValueError(f"Invalid job in {name}")
            jobs.add((ds, m, ed, str(cid), layer))
    done = {(ds, e): load_merged_primary_endpoints(ds, tag, e) for ds, e in {(j[0], j[2]) for j in jobs}}
    return sorted(j for j in jobs if (j[3], j[4]) not in done[j[0], j[2]])


def checkpoint(path: Path, record: Record) -> None:
    # A rename protects concurrent readers and leaves no truncated last line after a crash.
    previous = path.read_bytes() if path.exists() else b""
    if previous and not previous.endswith(b"\n"):
        previous += b"\n"
    line = json.dumps(record, allow_nan=False).encode() + b"\n"
    atomic_write(path, lambda stream: stream.write(previous + line))


def prepare_request(
    row: Record, model: Any, tok: Any, editor: Any, ed: str, layers: list[int]
) -> EditRequest:
    req = to_edit_request(row)
    cache_key = "_w0_alphaedit_cache" if ed == "alphaedit" else "_w0_rome_cache"
    req.metadata[cache_key] = editor.w0_cache(model, tok, req, layers)
    return req


def evaluate_one(
    job: Job, row: Record, model: Any, tok: Any, editor: Any, panel: PreparedMMLUPanel, req: EditRequest
) -> Record:
    ds, tag, ed, cid, layer = job
    eval_row = {**row, "dataset": "zsre"} if ds == "zsre_confirm" else row
    with editor.edit(
        model, tok, req, LocalizationResult(ed, (layer,)), allow_zero=True, device_snapshot=True
    ) as edit:
        start = perf_counter()
        vals = evaluate_post_edit_unified(
            model,
            tok,
            eval_row,
            row["base_correct_loc_indices"][tag],
            base_loc_outputs=(row.get("base_loc_outputs") or {}).get(tag),
        )
        kr, base_n, ret_n = panel.evaluate_kr(model, edited_layer=layer)
        h = compute_empirical_h(vals["eff"], vals["gen"], vals["loc"], kr)
        elapsed = perf_counter() - start
    if not edit.weight_restored:
        raise AssertionError(f"Weight restoration failed {job}")
    if h is None:
        raise ValueError(f"Invalid H {job}")
    return dict(
        dataset=ds,
        model=tag,
        editor=ed,
        case_id=cid,
        layer=layer,
        h_score=h,
        kr=kr,
        weight_restored=True,
        n_mmlu_base_correct=base_n,
        n_mmlu_retained=ret_n,
        edit_time_s=edit.cost.time_s,
        eval_time_s=elapsed,
        param_update_norm=edit.delta_l2,
        **vals,
    )


def run(tag: str, device: str, bundles: set[str]) -> None:
    verify_frozen_oprank_hash()
    manifest = read(P28_OUT_DIR / "missing_endpoints_manifest.json")
    directory = P28_OUT_DIR / "endpoints"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{tag}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = pending_jobs(manifest, tag, bundles)
        print(f"{tag}: {len(jobs)} remaining", flush=True)
        if not jobs:
            return
        grouped: dict[tuple[str, int], list[Job]] = defaultdict(list)
        needed: dict[tuple[str, str, str], list[int]] = defaultdict(list)
        data = {
            ds: {str(r["case_id"]): r for r in load_dataset_payload(ds)["test"]}
            for ds in {j[0] for j in jobs}
        }
        for job in jobs:
            ds, _, ed, cid, layer = job
            if cid not in data[ds]:
                raise ValueError(f"Unknown case {job}")
            grouped[ed, layer].append(job)
            needed[ed, ds, cid].append(layer)
        ensure_gpu_ready(device, min_free_gb=25.0)
        model, tok, _ = load_model_bf16(tag, device_map={"": device})
        panel = PreparedMMLUPanel(model, tok)
        editors = {ed: _make_editor(tag, ed) for ed in {j[2] for j in jobs}}
        requests: dict[tuple[str, str, str], EditRequest] = {}
        # The editor loaders cache their factors by path and device. Keep each layer contiguous.
        for (ed, layer), batch in sorted(grouped.items()):
            panel.prepare_layer(model, layer)
            for job in batch:
                ds, _, _, cid, _ = job
                key = ed, ds, cid
                if key not in requests:
                    requests[key] = prepare_request(data[ds][cid], model, tok, editors[ed], ed, needed[key])
                rec = evaluate_one(job, data[ds][cid], model, tok, editors[ed], panel, requests[key])
                checkpoint(directory / f"{ds}_{tag}_{ed}.jsonl", rec)
                if layer == needed[key][-1]:
                    del requests[key]
            print(f"{tag}/{ed} L{layer}: {len(batch)} completed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--device", required=True)
    parser.add_argument("--bundles", required=True, help=", ".join(BUNDLES))
    args = parser.parse_args()
    requested = {b.strip() for b in args.bundles.split(",")}
    if requested.difference(BUNDLES):
        parser.error(f"Unknown bundles: {requested.difference(BUNDLES)}")
    with torch.cuda.device(args.device):
        run(args.model, args.device, requested)


if __name__ == "__main__":
    main()
