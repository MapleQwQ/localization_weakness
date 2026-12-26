"""Replay the ten pinned endpoints, publishing only complete per-model reports."""

import argparse
import gc

import torch

from ..phase4_utils import file_sha, lock, save
from ..phase21_oprank.run_m1_m2_locators import load_dataset_payload
from ..phase28_fixed.run_missing_endpoints import evaluate_one, prepare_request
from ..phase35_deepseek import config as p35c
from ..phase48_experiments.run_exp1_missing_edits import _eval_deepseek_one
from .plan_and_load import (
    DS,
    MANIFEST,
    MODELS,
    OUT,
    PARITY,
    check_device,
    parity_targets,
    provenance,
    r2,
    read_json,
    require,
    scan,
    validate_endpoint,
    yield_and_acquire_gpu,
)


class Evaluator:
    """One W0 and one prepared MMLU panel per model."""

    def __init__(self, tag, device):
        self.tag = tag
        self.model, self.tok = scan.load_model(tag, device)
        self.panel = scan.panel_for(tag, self.model, self.tok)
        self.editors = scan.make_editors(tag)
        self.manifest = p35c.load_manifest() if tag == DS else None
        self.rows = {}
        self.layer = None

    def prepare(self, layer):
        if self.layer != layer:
            self.panel.prepare_layer(self.model, layer)
            self.layer = layer

    def evaluate(self, key):
        ds, tag, ed, cid, layer = key
        require(tag == self.tag, key)
        self.prepare(layer)
        if ds not in self.rows:
            rows = (
                p35c.valid_rows(self.manifest, ds)
                if tag == DS
                else load_dataset_payload(ds)["test"]
            )
            self.rows[ds] = {str(row["case_id"]): row for row in rows}
        row = self.rows[ds][cid]
        args = self.model, self.tok, self.editors[ed]
        if tag == DS:
            rec = _eval_deepseek_one(ds, ed, cid, layer, row, *args, self.panel)
        else:
            req = prepare_request(row, *args, ed, [layer])
            # evaluate_one maps zsre_confirm to zsre and indexes base_loc_outputs by tag.
            rec = evaluate_one(key, row, *args, self.panel, req)
        require(
            validate_endpoint(rec) == key
            and rec["n_mmlu_base_correct"] == scan.MMLU[tag],
            key,
        )
        return rec


def compare(rec, ref):
    key = validate_endpoint(rec)
    for field in ("eff", "gen", "loc", "kr", "h_score"):
        if not abs(rec[field] - ref[field]) < 1e-6:
            raise AssertionError((key, field, rec[field], ref[field]))
    for field in (
        "n_mmlu_base_correct",
        "n_mmlu_retained",
        "n_loc_base_correct",
        "n_loc_retained",
    ):
        if rec[field] != ref[field]:
            raise AssertionError((key, field, rec[field], ref[field]))
    require(rec["n_mmlu_base_correct"] == scan.MMLU[key[1]], key)


def report_path(tag):
    return OUT / "parity" / f"parity_{tag}.json"


def require_gate(cache=None):
    manifest = read_json(MANIFEST)
    require(manifest["provenance"] == provenance(), "Stale provenance")
    refs = {tuple(r["key"]): r for r in manifest["parity"]}
    for tag in MODELS:
        report = read_json(report_path(tag))
        require(
            report["manifest_sha256"] == file_sha(MANIFEST), f"Repeat gate for {tag}"
        )
        rows = report["passed"]
        require(
            [validate_endpoint(r) for r in rows] == [k for k in PARITY if k[1] == tag],
            tag,
        )
        for r in rows:
            key = validate_endpoint(r)
            compare(r, refs[key])
            if cache is not None:
                compare(r, cache[key])


def run(tag, device, cache):
    path = report_path(tag)
    with lock(path.with_suffix(".lock")):
        save(path, {"passed": [], "manifest_sha256": file_sha(MANIFEST)})
        evaluator = Evaluator(tag, device)
        rows = []
        for key in PARITY:
            if key[1] == tag:
                rec = evaluator.evaluate(key)
                compare(rec, cache[key])
                rows.append(rec)
                print("PASS", key, flush=True)
        save(path, {"passed": rows, "manifest_sha256": file_sha(MANIFEST)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(*MODELS, "all"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    check_device(args.device)
    manifest = read_json(MANIFEST)
    require(manifest["provenance"] == provenance(), "Stale manifest")
    cache = r2.load_all_endpoints()
    require(manifest["parity"] == parity_targets(cache), "Parity targets changed")
    yield_and_acquire_gpu(args.device)
    for tag in MODELS if args.model == "all" else [args.model]:
        run(tag, args.device, cache)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
