"""Development validation only. IDs frozen from the five registered r6_blind panels."""

import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PHASE = ROOT / "results/phase12_method_v4"
OUT = PHASE / "dsv_prod"
TAGS = ("gpt-j-6b", "llama3.1", "qwen3-8B")
MANIFEST_SHA = "817dfc578327d31d02d793c72abb184ea388411df1859b57646bc104f37e42d1"
AUDIT_SHA = "cc3b428c7a0bbdea1b3cf61e3e719ce38db2a300837c51f2baebc33319cade18"
PILOT20 = (
    "677",
    "13923",
    "20805",
    "14055",
    "7005",
    "15960",
    "3052",
    "10743",
    "10832",
    "21835",
    "5098",
    "6353",
    "14877",
    "15684",
    "19026",
    "11046",
    "7275",
    "13416",
    "13488",
    "21351",
)
FRESH20 = (
    "4593",
    "1756",
    "14270",
    "13365",
    "7623",
    "18049",
    "8528",
    "13634",
    "18521",
    "6834",
    "21791",
    "9626",
    "20345",
    "15883",
    "9902",
    "20711",
    "9613",
    "9352",
    "18955",
    "5189",
)


def development():
    directory = ROOT / "data/phase7_empirical"
    raw = (directory / "splits.json").read_bytes()
    audit = (directory / "split_audit.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA or sha256(audit).hexdigest() != AUDIT_SHA:
        raise ValueError("Development manifest or subject audit changed")
    manifest, audit = json.loads(raw), json.loads(audit)
    groups = ("empirical", "independent_eval")
    if audit["policy"] != "all_history_subject_disjoint" or any(
        audit["overlaps"][g]["test"]["subjects"] != 0 for g in groups
    ):
        raise AssertionError("Historical subject overlap")
    cases = {r["id"]: r for g in groups for r in manifest[g]}
    if len(cases) != 100 or len({r["subject"].casefold() for r in cases.values()}) != 100:
        raise AssertionError("Expected 100 distinct development subjects")
    dev80 = tuple(sorted(cases.keys() - set(PILOT20), key=int))
    rep60 = tuple(sorted(set(dev80) - set(FRESH20), key=int))
    if len(dev80) != 80 or len(rep60) != 60 or not set(FRESH20) <= set(dev80):
        raise AssertionError("Incorrect development panels")
    panels = {
        "pilot20": PILOT20,
        "fresh20": FRESH20,
        "rep60": rep60,
        "dev80": dev80,
        "dev100": PILOT20 + dev80,
    }
    return panels, cases, audit["base_models"]
