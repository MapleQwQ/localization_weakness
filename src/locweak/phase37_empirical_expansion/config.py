"""Frozen inputs and paths for Phase 37 Empirical-100 expansion."""

import argparse

from ..assets import ROOT, read_json
from ..phase4_utils import file_sha, fingerprint
from ..phase36_deepseek_paper import config as p36

DEEP = p36.DEEP
MODELS = p36.MODELS
DEPTHS = p36.DEPTHS
MMLU = p36.MMLU
FIXED_LAYERS = p36.FIXED_LAYERS
PRIMARY = p36.PRIMARY

DATA = ROOT / "data/phase37_empirical_expansion"
OUT = ROOT / "results/phase37_empirical_expansion"
EMP100 = OUT / "emp100"
MANIFEST = DATA / "emp100_manifest.json"
PROTOCOL_VERSION = "Phase37-EMP100-v1"

# Pin Phase 36 EMP50 manifest as an additional immutable ancestor.
EMP50_MANIFEST_SHA = "0fd2f9d3e3eeb0af2e25d5f8a9bff5452584b642630d4f5c24fd17af53bf6db4"


def verify_frozen():
    pins = p36.verify_frozen()
    emp50 = p36.load_emp50()
    if emp50["manifest_hash"] != EMP50_MANIFEST_SHA:
        raise ValueError("Phase 36 EMP50 manifest hash changed")
    return {
        **pins,
        str(p36.MANIFEST.relative_to(ROOT)): file_sha(p36.MANIFEST),
        "emp50_manifest_hash": emp50["manifest_hash"],
    }


def load_emp100():
    pins = verify_frozen()
    panel = read_json(MANIFEST)
    h = panel.pop("manifest_hash")
    if fingerprint(panel) != h or panel["provenance"]["frozen"] != pins:
        raise ValueError("Changed EMP100 manifest")
    return dict(**panel, manifest_hash=h)


def parser(models=True):
    p = argparse.ArgumentParser()
    if models:
        p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    return p


load_model = p36.load_model
cov_dir = p36.cov_dir
make_editors = p36.make_editors
panel_for = p36.panel_for
weight = p36.weight
journal = p36.journal
collect = p36.collect
records = p36.records
publish = p36.publish
