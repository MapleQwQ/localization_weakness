"""Shared read-only cache joins and isolated Phase 28 outputs."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..dsv_prod.registry import ROOT

FROZEN_OPRANK_SHA256 = "6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5"
MODELS = ("gpt-j-6b", "llama3.1", "qwen3-8B")
EDITORS = ("rome", "alphaedit")
PRIMARY = ("cf_sealed", "wiki_cf", "wiki_recent", "zsre")
CONFIRM = ("cf_confirm", "zsre_confirm")
DATASETS = PRIMARY + CONFIRM
FIXED_LAYERS = {
    (m, e): 6 if e == "alphaedit" and m != "gpt-j-6b" else 5 for m in MODELS for e in (*EDITORS, "r_rome")
}
UNFILTERED_LGA_CF_LAYERS = {"gpt-j-6b": 2, "llama3.1": 1, "qwen3-8B": 6}
WIKICF_LGA = {"gpt-j-6b": 0, "llama3.1": 4, "qwen3-8B": 3}
P28_OUT_DIR = ROOT / "results/phase28_fixed"
P21 = ROOT / "results/phase21_oprank"
P16 = ROOT / "results/phase16_formal"
STATIC = "OpRank-Static"
DYNAMIC = "OpRank"
CONTROLS = ("TransferOnly", "SpilloverOnly", "SwappedRaw", "SwappedUnit", "PlainKeyUnit")
BUNDLES = (
    "uniform_l5",
    "uniform_l6",
    "unfiltered_lga_cf",
    "static_shared_raw",
    "static_ablations_confirm",
    "static_ablations_primary",
)
Record = dict[str, Any]
Endpoints = dict[tuple[str, int], Record]
Job = tuple[str, str, str, str, int]


def verify_frozen_oprank_hash() -> None:
    path = ROOT / "src/locweak/phase21_oprank/oprank_frozen.py"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != FROZEN_OPRANK_SHA256:
        raise RuntimeError(f"Frozen OpRank SHA-256 mismatch: {actual}")


def read(path: Path) -> Record:
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def family(ds: str) -> str:
    return {"cf_confirm": "cf_sealed", "zsre_confirm": "zsre"}.get(ds, ds)


def opposite(editor: str) -> str:
    return EDITORS[1 - EDITORS.index(editor)]


def load_merged_primary_endpoints(dataset: str, model_tag: str, editor: str) -> Endpoints:
    """Keep the first occurrence, checking the entire range of duplicate scores."""
    stem = f"{dataset}_{model_tag}_{editor}"
    paths = [
        *sorted((P16 / "endpoints").glob(f"ep_{stem}_s*.jsonl")),
        *sorted((P21 / "endpoints").glob(f"ep_{stem}_s*.jsonl")),
        P21 / f"multibank/endpoints/{stem}.jsonl",
        P21 / f"controls/endpoints/ep_{stem}.jsonl",
        P28_OUT_DIR / f"endpoints/{stem}.jsonl",
    ]
    merged: Endpoints = {}
    limits: dict[tuple[str, int], tuple[float, float]] = {}
    for path in paths:
        if not path.exists():
            continue
        for row in rows(path):
            key = str(row["case_id"]), int(row["layer"])
            if any(
                row.get(k, v) != v
                for k, v in zip(("dataset", "model", "editor"), (dataset, model_tag, editor))
            ):
                raise ValueError(f"Wrong endpoint cell {path} {key}")
            h = row.get("h_score")
            if not isinstance(h, (int, float)) or not math.isfinite(h):
                raise ValueError(f"Nonfinite H at {path} {key}")
            lo, hi = limits.get(key, (h, h))
            limits[key] = min(lo, h), max(hi, h)
            if limits[key][1] - limits[key][0] > 1e-6:
                raise ValueError(f"Conflicting H at {path} {key}: {limits[key]}")
            merged.setdefault(key, row)
    return merged


def replay_path(model: str) -> Path:
    return P28_OUT_DIR / f"static_ablation_picks_{model}.json"


def read_replay(model: str) -> Record:
    path = replay_path(model)
    if not path.exists():
        return {}
    data = read(path)
    if data["model"] != model or data["sha256"] != FROZEN_OPRANK_SHA256:
        raise ValueError(f"Stale replay {path}")
    saved = read(P21 / f"locators/oprank_static_{model}.json")
    for ds, cell in data["datasets"].items():
        for ed in EDITORS:
            full = cell[ed][STATIC]
            if (
                full["selected_layer"] != saved[ds][ed]["oprank_static_layer"]
                or full["bank_picks"] != saved[ds][ed]["bank_picks"]
                or cell[ed]["Static-SwappedRaw"]["selected_layer"]
                != saved[ds][opposite(ed)]["oprank_static_layer"]
            ):
                raise ValueError(f"Static parity failed for {ds}/{model}/{ed}")
    return data["datasets"]
