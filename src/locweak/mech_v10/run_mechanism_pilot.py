"""Freeze probes on CPU, or measure a single visible GPU cell without outcomes."""
import argparse
import json
import os
from time import monotonic
from types import SimpleNamespace

from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9 import data, trajectory
from ..method_v9.pilot_runner import atomic, digest, wait_for_gpu_free, writer
from ..method_v9.replay import verify_replay_matches_weight_edit
from ..model_utils import get_num_layers
from . import observables as obs, probes_mech as probes

VERSION = 1


def cell_path(tag, editor):
    return probes.OUT / "pilot" / f"{tag}_{editor}.jsonl"


def signature(tag, editor, bank):
    return dict(model=tag, editor=editor, version=VERSION, bank_sha=digest(bank),
                identity_sha=digest(data.identity(tag, editor)))


def read_records(path, stamp):
    records = {}
    depth = PHASE7_MODELS[stamp["model"]].depth
    for row in data.jsonl([path]):
        i = row["case_id"]
        if (i in records or i not in data.PILOT_20_IDS
                or row.get("record_sha") != digest({k: v for k, v in row.items() if k != "record_sha"})
                or any(row[k] != v for k, v in stamp.items())
                or set(row["layers"]) != set(map(str, range(depth)))
                or (i == data.PILOT_20_IDS[0] and
                    (len(row["audits"]) != 2 or not all(0 <= e < 1. for e in row["audits"].values())))):
            raise ValueError(f"Invalid or stale record {i} in {path}")
        records[i] = row
    return records


def preload_duals(model, tok, requests, editor, hp):
    """Use the editors' device LRUs layer-major, caching the small duals for the cell.

    The covariance bank alone can exceed available VRAM. Extract every subject's
    dual while that factor is resident, before advancing to the next factor.
    """
    caches = {i: trajectory.w0_cache(model, tok, r, editor, hp) for i, r in requests.items()}
    duals = {i: {} for i in requests}
    for layer in range(get_num_layers(model)):
        for i, r in requests.items():
            try:
                d = trajectory.extract_editor_dual(model, tok, r, layer, editor, hp, caches[i])
            except ValueError as exc:
                if str(exc) != "Singular ROME projection":
                    raise
                # Zero coupling forces the explicit degeneracy path, keeping the endpoint.
                d = caches[i]["keys"][layer][0].new_zeros(caches[i]["keys"][layer][0].shape)
            duals[i][layer] = d
    return duals


def run_cell(tag, editor):
    path = cell_path(tag, editor)
    bank = probes.load_manifest()
    stamp = signature(tag, editor, bank)
    records = read_records(path, stamp) if path.exists() else {}
    pending = {i: SimpleNamespace(id=i, subject=r["subject"], **r["P0"])
               for i, r in bank["records"].items() if i not in records}
    if not pending:
        return
    if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 or not os.getenv("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one GPU")
    hp = data.load_hparams(tag, editor)
    wait_for_gpu_free(min_free_gib=35.0)
    model, tok, meta = load_model_bf16(tag)
    identity = data.identity(tag, editor)["model"]
    for key in ("checkpoint_identity", "dtype", "attn_implementation"):
        if meta[key] != identity[key]:
            raise ValueError(f"Changed {tag} {key}")
    start = monotonic()
    norms = obs.weight_norms(model)
    duals = preload_duals(model, tok, pending, editor, hp)
    ready = monotonic()
    print(f"{tag} {editor} dual preload {ready - start:.1f}s", flush=True)
    for n, i in enumerate(pending, 1):
        before = monotonic()
        queries = probes.queries(bank["records"][i])
        result, rays, batch = obs.compute_tangent_mechanisms(model, tok, queries, duals[i], norms)
        audits = {}
        if i == data.PILOT_20_IDS[0]:
            sites = sorted(rays)
            if len(sites) < 2:
                raise ValueError("Need two non-degenerate rays for BF16 verification")
            for l in (sites[0], sites[len(sites) // 2]):
                audits[l] = verify_replay_matches_weight_edit(
                    model, tok, l, rays[l].dual, .5 * rays[l].delta, batch, tolerance=1.)
                print(f"Layer {l} BF16 max token margin error {audits[l]}", flush=True)
        obs.compute_h1_calibrated_transfer(model, tok, result, rays, batch)
        # Use string keys before hashing so the canonical sort survives a JSON round trip.
        result["layers"] = {str(l): row for l, row in result["layers"].items()}
        records[i] = dict(**stamp, case_id=i, **result, audits={str(l): e for l, e in audits.items()},
                          seconds=monotonic() - before)
        records[i]["record_sha"] = digest(records[i])
        atomic(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in records.values()))
        print(f"{tag} {editor} {i} {records[i]['seconds']:.1f}s ({len(records)}/20)", flush=True)
        if n == 2:
            projected = ready - start + (monotonic() - ready) * len(pending) / n
            print(f"Two-subject smoke passed, projected run time {projected / 60:.1f} min", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("probes", "run"))
    parser.add_argument("--model", choices=PHASE7_MODELS)
    parser.add_argument("--editor", choices=data.EDITORS)
    args = parser.parse_args(argv)
    if args.stage == "probes":
        with writer(probes.BANK):
            probes.freeze()
    else:
        if not args.model or not args.editor:
            parser.error("--stage run requires --model and --editor")
        with writer(cell_path(args.model, args.editor)):
            run_cell(args.model, args.editor)


if __name__ == "__main__":
    main()
