"""Screen confirmation requests and freeze the six-split W0 manifest."""

import argparse

from ..assets import ROOT, read_json
from ..phase4_utils import fingerprint, freeze, lock
from ..phase28_fixed.common import rows
from ..phase28_fixed.run_missing_endpoints import checkpoint
from ..phase34_pilot.registry import P34_DATA_DIR
from ..phase34_pilot.screening import screen_batch, validate_prefix
from .config import (
    ALL_DATASETS,
    CHECKPOINT,
    CONFIRM_DATASETS,
    MANIFEST,
    MODEL,
    P35_DATA_DIR,
    PRIMARY_DATASETS,
    load_dataset_payload,
    load_model,
    provenance,
)

OVERLAP = ROOT / "results/phase21_oprank/SCREENING_OVERLAP_AUDIT.json"
EXPECTED = dict(zip(PRIMARY_DATASETS, (147, 98, 95, 100)))


def exclusion_reasons(rec, ds):
    if not rec["aligned"]:
        return ["subject_alignment_failed"]
    reasons = []
    if rec["already_target_new"] is not False:
        reasons.append("already_target_new")
    if ds.startswith("cf_") and rec["base_knows_old"] is not True:
        reasons.append("base_knows_old_false")
    if ds.startswith("zsre"):
        if not rec["base_loc_outputs"]:
            reasons.append("no_base_loc_outputs")
    elif not rec["base_correct_loc_indices"]:
        reasons.append("no_base_correct_locality")
    return reasons


def screen_path(ds):
    root = P34_DATA_DIR if ds in PRIMARY_DATASETS else P35_DATA_DIR
    return root / f"screening/{ds}_{MODEL}.jsonl"


def build_split(ds):
    data = load_dataset_payload(ds)
    test = data["test"]
    ids = [r["case_id"] for r in test]
    journal = list(rows(screen_path(ds)))
    records = {r["case_id"]: r for r in journal}
    if len(records) != len(journal):
        raise ValueError(f"Duplicate screening record {ds}")
    expected = 200 if ds in CONFIRM_DATASETS else 150 if ds == "cf_sealed" else 100
    if len(ids) != expected or len(set(ids)) != expected or set(ids) != set(records):
        raise ValueError(f"Invalid screening coverage {ds}")
    # Pilot screening used a hash-sorted order. Preserve formal request order here.
    validate_prefix(test, [records[cid] for cid in ids], CHECKPOINT)
    pilot, overlap = set(), set()
    if ds in PRIMARY_DATASETS:
        a = read_json(P34_DATA_DIR / f"prepared/pilot_a_{ds}.json")
        pilot = {r["case_id"] for r in a["test"]}
        if len(pilot) != 20 or a["model_identities"][MODEL] != CHECKPOINT:
            raise ValueError(f"Invalid pilot manifest {ds}")
    if ds == "cf_confirm" and OVERLAP.exists():
        overlap = set(read_json(OVERLAP)["cf_confirm_prior_screening_cases"])
        if len(overlap) != 10 or not overlap.issubset(ids):
            raise ValueError("Unexpected CF screening overlap")
    valid, excluded = [], {}
    for cid in ids:
        rec = records[cid]
        rec.update(
            pilot_a=cid in pilot,
            pilot_b=ds == "cf_sealed" and cid in pilot,
            screening_overlap_10=cid in overlap,
        )
        reasons = exclusion_reasons(rec, ds)
        if reasons:
            excluded[cid] = reasons
        else:
            valid.append(cid)
    if (
        not valid
        or not pilot.issubset(valid)
        or len(valid) != EXPECTED.get(ds, len(valid))
    ):
        raise ValueError(f"Unexpected validity counts {ds}")
    return {
        "valid": valid,
        "excluded": excluded,
        "screening": records,
        "payload_hash": fingerprint(data),
    }


def run(device):
    pins = provenance()
    model = tok = None
    for ds in CONFIRM_DATASETS:
        path = screen_path(ds)
        test = load_dataset_payload(ds)["test"]
        with lock(path.with_suffix(".lock")):
            done = list(rows(path)) if path.exists() else []
            validate_prefix(test, done, CHECKPOINT)
            for start in range(len(done), len(test), 16):
                if model is None:
                    model, tok = load_model(device)
                for rec in screen_batch(model, tok, test[start : start + 16]):
                    checkpoint(path, dict(rec, checkpoint_identity=CHECKPOINT))
    splits = {ds: build_split(ds) for ds in ALL_DATASETS}
    freeze(
        MANIFEST,
        dict(**pins, datasets=splits, overlap_audit_available=OVERLAP.exists()),
    )
    print({ds: len(data["valid"]) for ds, data in splits.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args().device)
