"""One resumable writer per external locator, dataset and zero-based shard."""

import argparse
from time import perf_counter

from ..locators.fidal_loc import FiDALLocator
from ..locators.rome_ct import ROMECTLocator
from ..locators.wilke import WilKELocator
from ..phase4_utils import fingerprint, lock, save
from ..phase16_eval.datasets import to_edit_request
from ..phase28_fixed.common import rows
from ..phase28_fixed.run_missing_endpoints import checkpoint
from .config import (
    ALL_DATASETS,
    DEEPSEEK_COV_DIR,
    LOC,
    MODEL,
    WILKE_CEILING,
    check_shard,
    load_manifest,
    load_model,
    pilot_rome_config,
    valid_rows,
)

FIELDS = {"ct": ("CT",), "fidal": ("FiDAL-down@1", "FiDAL-all@1"), "wilke": ("WilKE",)}


def make_locator(name):
    if name == "ct":
        return ROMECTLocator(samples=10, window=10, seed=42)
    if name == "fidal":
        return FiDALLocator(steps=60, lr=1e-4, seed=42, top_k=1, formula="eq4")
    if name == "wilke":
        hp = pilot_rome_config(MODEL, DEEPSEEK_COV_DIR)
        return WilKELocator(scanning_ceiling=WILKE_CEILING, rome_config=hp)
    raise ValueError(name)


def locate(name, locator, model, tok, row):
    req = to_edit_request(row)
    if name == "wilke":
        req.metadata["_w0_rome_cache"] = locator.rome.w0_cache(
            model, tok, req, range(WILKE_CEILING)
        )
    result = locator.locate(model, tok, req)
    if name == "fidal":
        meta = result.metadata
        return {
            **{f"FiDAL-{k}": int(meta["eq4_picks"][k]) for k in ("down@1", "all@1")},
            "selected_modules": meta["selected_modules"],
        }
    return {FIELDS[name][0]: int(result.selected_layers[0])}


def run(name, idx, count, device, datasets=ALL_DATASETS):
    check_shard(idx, count)
    manifest = load_manifest()
    digest = fingerprint(manifest)
    locator = make_locator(name)
    model = tok = None
    for ds in datasets:
        path = LOC / f"ext_{ds}_{name}_s{idx}of{count}.jsonl"
        shard = valid_rows(manifest, ds)[idx::count]
        with lock(path.with_suffix(".lock")):
            path.touch(exist_ok=True)
            done = list(rows(path))
            if len(done) > len(shard) or any(
                rec["case_id"] != row["case_id"]
                or rec["manifest_hash"] != digest
                or rec["dataset"] != ds
                or rec["model"] != MODEL
                for rec, row in zip(done, shard)
            ):
                raise ValueError(f"Stale external locator shard {path}")
            for i, row in enumerate(shard[len(done) :], len(done) + 1):
                if model is None:
                    model, tok = load_model(device)
                start = perf_counter()
                picks = locate(name, locator, model, tok, row)
                checkpoint(
                    path,
                    dict(
                        dataset=ds,
                        model=MODEL,
                        case_id=row["case_id"],
                        manifest_hash=digest,
                        time_s=perf_counter() - start,
                        **picks,
                    ),
                )
                print(path.name, i, len(shard), flush=True)
            save(path.with_suffix(".done"), {"manifest_hash": digest, "n": len(shard)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locator", required=True, choices=FIELDS)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--datasets", nargs="+", choices=ALL_DATASETS, default=ALL_DATASETS
    )
    args = parser.parse_args()
    run(args.locator, args.shard_idx, args.num_shards, args.device, args.datasets)
