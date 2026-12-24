"""Upstream LGA on four independent calibration splits."""

import argparse
from time import perf_counter

import numpy as np

from ..assets import ROOT, read_json
from ..locators.lga_loc import compute_lga_layer_scores, select_lga_layer
from ..phase4_utils import fingerprint, save
from ..phase28_fixed.common import family
from .config import (
    CONFIRM_DATASETS,
    DEPTH,
    LGA,
    PRIMARY_DATASETS,
    checked_output,
    load_dataset_payload,
    load_manifest,
    load_model,
)


def calibration(ds):
    if ds == "cf_sealed":
        return read_json(ROOT / "data/phase7_empirical/splits.json")["calibration"]
    return load_dataset_payload(ds)["cal"]


def summarize(profiles):
    profiles = np.asarray(profiles, dtype=float)
    if profiles.shape != (20, DEPTH):
        raise ValueError("Expected 20 by 30 LGA matrix")
    q1, q3 = np.percentile(profiles, [25, 75], axis=0)
    keep = (profiles >= 2 * q1 - q3) & (profiles <= 2 * q3 - q1)
    within = np.nanmean(np.where(keep, profiles, np.nan), axis=0)
    return {
        "lga_layer": select_lga_layer(profiles),
        "unfiltered_layer": int(profiles.mean(0).argmax()),
        "within_layer_iqr_layer": int(within.argmax()),
        "profiles": profiles.tolist(),
    }


def run(device):
    digest = fingerprint(load_manifest())
    output = (
        checked_output(LGA, digest)
        if LGA.exists()
        else {"manifest_hash": digest, "datasets": {}}
    )
    model = tok = None
    splits = output["datasets"]
    for ds in PRIMARY_DATASETS:
        cal = calibration(ds)
        if ds in splits:
            if splits[ds]["cal_hash"] != fingerprint(cal):
                raise ValueError(f"Calibration changed {ds}")
            continue
        if model is None:
            model, tok = load_model(device)
        start = perf_counter()
        profiles = [
            compute_lga_layer_scores(
                model,
                tok,
                r["prompt"],
                r.get("original_target") or r["target"],
                r["target"],
                convention="upstream",
            )
            for r in cal
        ]
        splits[ds] = dict(
            **summarize(profiles),
            cal_hash=fingerprint(cal),
            wall_time_s=perf_counter() - start,
        )
        save(LGA, output)
        print(ds, splits[ds]["lga_layer"], flush=True)
    for ds in CONFIRM_DATASETS:
        splits[ds] = dict(**splits[family(ds)], inherited_from=family(ds))
    save(LGA, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args().device)
