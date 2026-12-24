"""Frozen inputs, provenance and paths shared by the Phase 35 runners."""

import hashlib
from dataclasses import asdict

from ..assets import ROOT, read_json
from ..phase4_utils import file_sha, fingerprint
from ..phase34_pilot.editors import (
    make_editor,
    pilot_alphaedit_config,
    pilot_rome_config,
)
from ..phase34_pilot.registry import (
    checked_cov,
    load_pilot_model_bf16,
    verify_frozen_oprank,
)

MODEL = "deepseek-llm-7b-base"
CHECKPOINT = "37dce2524d49e152366224ce3b974fdd16698f1dc1def32d73ee09dc5fee7b2f"
DEPTH = 30
WILKE_CEILING = 15
FIXED_LAYERS = {"rome": 5, "alphaedit": 6}
EDITORS = tuple(FIXED_LAYERS)
PRIMARY_DATASETS = ("cf_sealed", "wiki_cf", "wiki_recent", "zsre")
CONFIRM_DATASETS = ("cf_confirm", "zsre_confirm")
ALL_DATASETS = PRIMARY_DATASETS + CONFIRM_DATASETS
MULTIBANK_DATASETS = ("cf_sealed", "zsre", "cf_confirm", "zsre_confirm")
P35_DATA_DIR = ROOT / "data/phase35_deepseek"
P35_RESULTS_DIR = ROOT / "results/phase35_deepseek"
DEEPSEEK_COV_DIR = ROOT / "data/phase34_pilot/cov_cache/deepseek-llm-7b-base"
MANIFEST = P35_DATA_DIR / "prepared/deepseek_eval_manifest.json"
LOC = P35_RESULTS_DIR / "locators"
LGA = LOC / f"lga_{MODEL}.json"
MULTIBANK = LOC / f"multibank_{MODEL}.json"
BANK_MANIFEST = ROOT / "data/phase21_oprank/multibank_manifest.json"
BANK_SHA = "f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715"
BANK_IDS = tuple(f"bank_{b:02d}" for b in range(1, 11))
ORIGINAL = "bank_00_orig"


def load_dataset_payload(ds):
    if ds not in ALL_DATASETS:
        raise ValueError(ds)
    phase = "phase16_formal" if ds in PRIMARY_DATASETS else "phase21_oprank"
    data = read_json(ROOT / f"data/{phase}/prepared/{ds}.json")
    if data["dataset"] != ds or any(r["dataset"] != ds for r in data["test"]):
        raise ValueError(f"Dataset mismatch {ds}")
    return data


def deterministic_random_layer(ds, editor, case_id):
    prefix = "Phase16-Random-v1" if ds in PRIMARY_DATASETS else "Phase21-Random-v1"
    digest = hashlib.sha256(
        f"{prefix}|{ds}|{MODEL}|{editor}|{case_id}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") % DEPTH


def load_model(device):
    verify_frozen_oprank()
    model, tok, meta = load_pilot_model_bf16(MODEL, device_map={"": device})
    if (
        meta["checkpoint_identity"] != CHECKPOINT
        or meta["attn_implementation"] != "sdpa"
    ):
        raise ValueError("DeepSeek checkpoint or attention implementation changed")
    checked_cov(MODEL, CHECKPOINT)
    return model, tok


def make_editors():
    return {ed: make_editor(MODEL, ed, DEEPSEEK_COV_DIR) for ed in EDITORS}


def provenance():
    cov = checked_cov(MODEL, CHECKPOINT)
    configs = {
        "rome": pilot_rome_config(MODEL, cov),
        "alphaedit": pilot_alphaedit_config(MODEL, cov),
    }
    return {
        "model": MODEL,
        "checkpoint_identity": CHECKPOINT,
        "oprank_sha256": verify_frozen_oprank(),
        "cov_sha256": file_sha(cov / "metadata.json"),
        "hp_sha256": {ed: fingerprint(asdict(hp)) for ed, hp in configs.items()},
        "multibank_sha256": BANK_SHA,
    }


def load_manifest():
    manifest = read_json(MANIFEST)
    pins = provenance()
    if (
        any(manifest[k] != v for k, v in pins.items())
        or file_sha(BANK_MANIFEST) != BANK_SHA
    ):
        raise ValueError("Frozen inputs changed")
    for ds in ALL_DATASETS:
        if (
            fingerprint(load_dataset_payload(ds))
            != manifest["datasets"][ds]["payload_hash"]
        ):
            raise ValueError(f"Changed payload {ds}")
    return manifest


def valid_rows(manifest, ds):
    split = manifest["datasets"][ds]
    source = {r["case_id"]: r for r in load_dataset_payload(ds)["test"]}
    return [{**source[cid], **split["screening"][cid]} for cid in split["valid"]]


def check_shard(idx, count):
    if not 0 <= idx < count:
        raise ValueError(f"Invalid zero-based shard {idx} of {count}")


def checked_output(path, manifest_hash):
    output = read_json(path)
    if output["manifest_hash"] != manifest_hash:
        raise ValueError(f"Stale locator file {path}")
    return output
