"""Allowlisted prefixes of the frozen Phase 7 manifest."""

import json
from dataclasses import dataclass, fields
from hashlib import sha256

from ..assets import ROOT
from ..empirical.config import DATA_DIR

OUT = ROOT / "results/phase8_method/iter1"
DATA = ROOT / "data/phase8_method"
# Verified Phase 7 scan descriptor and hashes of ONLY the two allowed arrays.
SCAN_SPLIT_SHA = "817dfc578327d31d02d793c72abb184ea388411df1859b57646bc104f37e42d1"
PANELS = {
    "empirical": "f2016837cc251bcea08310c53fa284d29b9204bacc2d6df61d017660865603fc",
    "calibration": "eb1e4c714352b6d1a6ebdfadf679982fe6c035f1e129dabb98fa2bc25823e888",
}


def guard(split):
    if split not in PANELS:
        raise ValueError(f"Iteration 1 forbids split {split!r}")


def panel(split):
    guard(split)
    # Byte ranges belong to the pinned pretty-printed manifest. Read exactly
    # one array body, including when calibration alone is requested.
    offset, length = {"empirical": (19, 88502), "calibration": (88545, 34137)}[split]
    with (DATA_DIR / "splits.json").open("rb", buffering=0) as stream:
        stream.seek(offset)
        data = stream.read(length)
    if sha256(data).hexdigest() != PANELS[split]:
        raise ValueError("Frozen panel changed")
    return json.loads(b"[" + data + b"]")


@dataclass(frozen=True, slots=True)
class SelectorInput:
    id: str
    prompt: str
    subject: str
    original_target: str
    target: str

    @classmethod
    def strip(cls, row):
        return cls(**{f.name: row[f.name] for f in fields(cls)})


def check(request):
    if type(request) is not SelectorInput:
        raise TypeError("Expected stripped SelectorInput")
