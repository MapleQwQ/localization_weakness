"""Measure one Phase 11 cell. Only CAL20 scans are accessible to selection."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..mech_v10.observables import weight_norms
from ..method_v9 import data, trajectory
from ..method_v9.pilot_runner import atomic, digest, writer
from . import observables_v11 as obs, probes_v11, scores
from .panels import FACTS, PANELS, ROUND2_DONOR_IDS

OUT = data.ROOT / "results/phase11_method_v3"


def cell_path(panel, model, editor):
    return OUT / panel / f"{model}_{editor}.jsonl"


def signature(panel, model, editor, rank):
    sources = ("panels", "probes_v11", "scores", "qp_solver", "observables_v11", "run_v11")
    code = {s: hashlib.sha256(Path(__file__).with_name(s + ".py").read_bytes()).hexdigest()
            for s in sources}
    return dict(version=1, panel=panel, model=model, editor=editor, cal_rank=list(rank),
                signature=digest(dict(code=code, ids=PANELS[panel], manifest=data.MANIFEST_SHA,
                                      editors=[data.identity(model, e) for e in data.EDITORS],
                                      probes={i: probes_v11.contexts(f) for i, f in FACTS.items()})))


def read_records(path, stamp):
    records = {}
    rank = stamp["cal_rank"]
    for row in data.jsonl([path]):
        i = row["case_id"]
        if (i in records or i not in PANELS[stamp["panel"]]
                or any(row.get(k) != v for k, v in stamp.items())
                or row.get("record_sha") != digest({k: v for k, v in row.items() if k != "record_sha"})
                or set(row["layers"]) != set(map(str, rank))
                or row["negatives"] != probes_v11.negatives(i, row["cal_margins"])
                or row["n_neg"] != len(row["negatives"])
                or row["n_same_rel"] != sum(d["same_relation"] for d in row["negatives"])
                or len(row["base_margins"]) != 3 + row["n_neg"]
                or any(m <= 0 for m in row["base_margins"][3:])
                or (records and row["cal_margins"] != next(iter(records.values()))["cal_margins"])):
            raise ValueError(f"Invalid or stale record {i} in {path}")
        layers = {int(l): v for l, v in row["layers"].items()}
        if scores.select(layers, rank) != (row["picks"], row["fallback"]):
            raise ValueError(f"Selection mismatch for {i} in {path}")
        records[i] = row
    return records


def run_cell(panel, tag, editor, device, resume):
    path = cell_path(panel, tag, editor)
    if path.exists() and not resume:
        raise FileExistsError(f"{path} already exists, use --resume")
    rank = data.calibration(tag, editor)[0]
    stamp = signature(panel, tag, editor, rank)
    records = read_records(path, stamp) if path.exists() else {}
    pending = [i for i in PANELS[panel] if i not in records]
    if not pending:
        return
    model, tok, meta = load_model_bf16(tag, device_map={"": device})
    for e in data.EDITORS:
        identity = data.identity(tag, e)["model"]
        for key in ("checkpoint_identity", "dtype", "attn_implementation"):
            if meta[key] != identity[key]:
                raise ValueError(f"Changed {tag} {key}")
    start = trajectory.clock(model)
    norms = weight_norms(model)
    cal = obs.calibrate(model, tok)
    if records and cal.margins != next(iter(records.values()))["cal_margins"]:
        raise ValueError("Changed W0 CAL20 margins")
    ready = trajectory.clock(model)
    duals, eta = obs.preload(model, tok, tag, editor, pending)
    midpoint = trajectory.clock(model)
    other = next(e for e in data.EDITORS if e != editor)
    swapped, _ = obs.preload(model, tok, tag, other, pending)
    setup = dict(calibration_and_norms=ready - start, duals=midpoint - ready,
                 swapped_duals=trajectory.clock(model) - midpoint, n_pending=len(pending))
    for i in pending:
        result = obs.measure(model, tok, tag, editor, i, rank, duals.pop(i), swapped.pop(i),
                             eta[i], norms, cal)
        row = dict(**stamp, case_id=i, round2_donor=i in ROUND2_DONOR_IDS, setup=setup, **result)
        row["record_sha"] = digest(row)
        records[i] = row
        atomic(path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in records.values()))
        print(f"{tag} {editor} {panel} {i} {len(records)}/{len(PANELS[panel])}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PHASE7_MODELS)
    parser.add_argument("--editor", required=True, choices=data.EDITORS)
    parser.add_argument("--panel", default="fresh20", choices=PANELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    with writer(cell_path(args.panel, args.model, args.editor)):
        run_cell(args.panel, args.model, args.editor, torch.device(args.device), args.resume)


if __name__ == "__main__":
    main()
