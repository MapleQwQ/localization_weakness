"""The only dataset entry point. independent_eval is demoted historical_dev."""
import json
from collections import Counter
from hashlib import sha256
from inspect import signature
from itertools import product
from statistics import mean

from ..assets import ROOT
from ..editors.rome_editor import ROMEConfig
from ..empirical.alphaedit_editor import AlphaEditConfig
from ..empirical.config import PHASE7_MODELS

EMP10 = ["677", "13923", "20805", "14055", "7005", "15960", "3052", "10743", "10832", "21835"]
HIST10 = ["5098", "6353", "14877", "15684", "19026", "11046", "7275", "13416", "13488", "21351"]
PILOT_20_IDS = EMP10 + HIST10
EDITORS = ("rome", "alphaedit")
CELLS = tuple(product(PHASE7_MODELS, EDITORS))
SPLITS = ROOT / "data/phase7_empirical/splits.json"
MANIFEST_SHA = "817dfc578327d31d02d793c72abb184ea388411df1859b57646bc104f37e42d1"
P7 = ROOT / "results/phase7_empirical"
P8 = ROOT / "results/phase8_eval"
OUT = ROOT / "results/phase9_method_v2"
BANK = OUT / "probes/pilot20_probes.json"
SOURCES = ("calibration", "empirical", "historical_holdout")


def load_splits():
    raw = SPLITS.read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected development manifest")
    data = json.loads(raw)
    historical_dev = data["independent_eval"]
    panels = dict(calibration=data["calibration"], empirical=data["empirical"],
                  historical_holdout=historical_dev)
    ids = {s: {r["id"] for r in rows} for s, rows in panels.items()}
    if (len(set.union(*ids.values())) != 120 or not set(EMP10) <= ids["empirical"]
            or not set(HIST10) <= ids["historical_holdout"]):
        raise ValueError("Pilot split mismatch")
    return dict(**panels, dev100=panels["empirical"] + historical_dev)


def pilot():
    dev = {r["id"]: r for r in load_splits()["dev100"]}
    return {i: dev[i] for i in PILOT_20_IDS}


def identity(model, editor):
    if (model, editor) not in CELLS:
        raise ValueError("Unknown cell")
    path = P7 / "scans" / f"{model}_{editor}_empirical.identity.json"
    obj = json.loads(path.read_text())
    if (obj["model"]["model_tag"], obj["editor"], obj["split"], obj["splits_sha256"]) != (
            model, editor, "empirical", MANIFEST_SHA):
        raise ValueError(f"Incorrect identity in {path}")
    return obj


def load_hparams(model, editor):
    config = ROMEConfig if editor == "rome" else AlphaEditConfig
    src = identity(model, editor)["hyperparameters"]
    # Include InitVar (ROME proxy cache), which dataclasses.fields omits.
    values = {k: src[k] for k in signature(config).parameters}
    values["context_templates"] = tuple(tuple(x) if isinstance(x, list) else x
                                        for x in values["context_templates"])
    return config(**values)


def jsonl(paths):
    for path in sorted(paths):
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def load_scans(cells=CELLS, splits=SOURCES):
    panels, lookup = load_splits(), {}
    for model, editor in cells:
        if (model, editor) not in CELLS:
            raise ValueError("Unknown cell")
        stem = f"{model}_{editor}"
        for split in splits:
            if split not in SOURCES:
                raise ValueError(split)
            paths = ([P8 / "scans" / f"{stem}.jsonl"] if split == "historical_holdout"
                     else (P7 / "scans").glob(f"{stem}_{split}*.jsonl"))
            pending = {(r["id"], l) for r in panels[split] for l in range(PHASE7_MODELS[model].depth)}
            for row in jsonl(paths):
                key = row["case_id"], row["layer"]
                if (key not in pending or type(key[1]) is not int or row["weight_restored"] is not True
                        or row.get("model", model) != model or row.get("editor", editor) != editor
                        or row.get("split", split) != split):
                    raise ValueError(f"Duplicate, invalid or unrestored {stem} {split} {key}")
                pending.remove(key)
                lookup[(model, editor, *key)] = row
            if pending:
                raise ValueError(f"Missing {len(pending)} endpoints in {stem} {split}")
    return lookup


def calibration(model, editor, scans=None):
    if scans is None:
        scans = load_scans([(model, editor)], ["calibration"])
    ids = [r["id"] for r in load_splits()["calibration"]]
    depth = PHASE7_MODELS[model].depth
    rank = sorted(range(depth), key=lambda l: (
        -mean(scans[model, editor, i, l]["h_score"] for i in ids), l))
    return rank, list(range(0, depth, 4))


def load_baselines(model, editor, rank):
    """Dev-Modal is the Dev100 mode of frozen OpRank-AllL decisions."""
    panels = load_splits()
    depth = PHASE7_MODELS[model].depth
    picks = {r["id"]: {"Strong-Fixed": rank[0]} for r in panels["dev100"]}
    lock = json.loads((P8 / "protocol_lock.json").read_text())
    for split in ("empirical", "historical_holdout"):
        emp = split == "empirical"
        sources = {"ct": "CT", "wilke": "WilKE", "fidal": "FiDAL out@1", "lga": "LGA", "op": "OpRank"}
        for key, label in sources.items():
            if key == "op":
                stem = f"{model}_{editor}"
                paths = ([ROOT / f"results/phase8_method/iter3/oprank_{stem}_empirical.jsonl"]
                         if emp else [P8 / f"oprank/{stem}.jsonl"])
            elif key == "lga" and not emp:
                for r in panels[split]:
                    picks[r["id"]][label] = lock["lga"][model]
                continue
            else:
                paths = ((P7 / "locators").glob(f"{model}_empirical_{key}*.jsonl")
                         if emp else [P8 / f"localizers/{model}_{key}.jsonl"])
            pending = {r["id"] for r in panels[split]}
            for row in jsonl(paths):
                i = row["case_id"]
                pending.remove(i)
                if key == "op":
                    names = ["OpRank-AllL", "OpRank-Top2"]
                    layers = row["warm_picks"] if emp else [row["picks"][n] for n in names]
                    if layers[1] not in rank[:2]:
                        raise ValueError(f"Invalid restricted decision {i}")
                    picks[i].update(zip(names, layers, strict=True))
                else:
                    layer = row["out@1"]["layer"] if key == "fidal" and not emp else row["layer"]
                    picks[i][label] = layer
            if pending:
                raise ValueError(f"Incomplete {model} {split} {label}")
    counts = Counter(p["OpRank-AllL"] for p in picks.values())
    mode = min(counts, key=lambda l: (-counts[l], l))
    for p in picks.values():
        p["Dev-Modal Static"] = mode
        if any(type(x) is not int or not 0 <= x < depth for x in p.values()):
            raise ValueError(f"Invalid cached selection {p}")
    return picks
