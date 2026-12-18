"""Run one Pilot-20 cell on one visible GPU. Only calibration ranks enter measurement."""
import argparse
import json
from time import monotonic
from types import SimpleNamespace

from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9 import data, trajectory
from ..method_v9.pilot_runner import atomic, digest, wait_for_gpu_free, writer
from ..model_utils import get_num_layers
from . import observables, probes_mech as probes, round2_observables as obs

OUT = probes.OUT / "round2"
FREEZE_SHA = "3fc016dbec327a7b23c07b96c79fa9b5db859346e2cbe22d1e04b61b21aa6246"


def cell_path(tag, editor):
    return OUT / "pilot" / f"{tag}_{editor}.jsonl"


def signature(tag, editor, bank, top4, scope):
    if bank["freeze_sha"] != FREEZE_SHA:
        raise ValueError("Expected the frozen mechanism Pilot-20 probes")
    return dict(model=tag, editor=editor, version=2, r2_scope=scope, top4=list(top4),
                bank_sha=digest(bank), identity_sha=digest(data.identity(tag, editor)))


def read_records(path, stamp):
    records = {}
    depth = PHASE7_MODELS[stamp["model"]].depth
    for row in data.jsonl([path]):
        i = row["case_id"]
        if (i in records or i not in data.PILOT_20_IDS
                or row.get("record_sha") != digest({k: v for k, v in row.items() if k != "record_sha"})
                or any(row.get(k) != v for k, v in stamp.items())
                or set(row["layers"]) != set(map(str, range(depth)))):
            raise ValueError(f"Invalid or stale record {i} in {path}")
        for key, values in row["layers"].items():
            layer = int(key)
            expected = obs.ray_names(layer, depth, stamp["top4"], stamp["r2_scope"])
            if (set(values["rays"]) != set(expected)
                    or (layer in stamp["top4"]) != ("trajectory" in values)):
                raise ValueError(f"Wrong layer coverage for {i} layer {key}")
        records[i] = row
    return records


def preload_duals(model, tok, requests, editor, hp, top4):
    """Keep the W0 state needed for checkpoints while each layer factor is loaded only once."""
    caches = {i: trajectory.w0_cache(model, tok, r, editor, hp) for i, r in requests.items()}
    duals = {i: {} for i in requests}
    for layer in range(get_num_layers(model)):
        for i, request in requests.items():
            cache = caches[i]
            try:
                d = trajectory.extract_editor_dual(model, tok, request, layer, editor, hp, cache)
            except ValueError as exc:
                if str(exc) != "Singular ROME projection" or layer in top4:
                    raise
                d = cache["keys"][layer][0].new_zeros(cache["keys"][layer][0].shape)
            duals[i][layer] = d
            del cache["keys"][layer]
            if layer not in top4:
                del cache["outputs" if editor == "rome" else "layer_outputs"][layer]
    return duals, caches


def run_cell(tag, editor, scope="last_quarter"):
    path = cell_path(tag, editor)
    bank = probes.load_manifest()
    top4 = data.calibration(tag, editor)[0][:4]
    stamp = signature(tag, editor, bank, top4, scope)
    records = read_records(path, stamp) if path.exists() else {}
    pending = {i: SimpleNamespace(id=i, subject=r["subject"], **r["P0"])
               for i, r in bank["records"].items() if i not in records}
    if not pending:
        return
    hp = data.load_hparams(tag, editor)
    wait_for_gpu_free(min_free_gib=35.0)
    model, tok, meta = load_model_bf16(tag)
    identity = data.identity(tag, editor)["model"]
    for key in ("checkpoint_identity", "dtype", "attn_implementation"):
        if meta[key] != identity[key]:
            raise ValueError(f"Changed {tag} {key}")
    start = monotonic()
    norms = observables.weight_norms(model)
    duals, caches = preload_duals(model, tok, pending, editor, hp, top4)
    ready = monotonic()
    print(f"{tag} {editor} dual preload {ready - start:.1f}s", flush=True)
    for n, (i, request) in enumerate(pending.items(), 1):
        before = trajectory.clock(model)
        queries = probes.queries(bank["records"][i])
        result, geometry, batch = obs.extract_rays_and_geometry(model, tok, queries, duals.pop(i), norms)
        result["sweep_seconds"] = trajectory.clock(model) - before
        obs.evaluate_ray_calibration(model, result, geometry, batch, top4, scope)
        result["ray_seconds"] = trajectory.clock(model) - before
        cache = caches.pop(i)
        for layer in top4:
            result["layers"][layer]["trajectory"] = obs.run_first_crossing_benchmark(
                model, tok, request, layer, editor, hp, cache, geometry[layer], batch, result["base"])
        result["layers"] = {str(k): v for k, v in result["layers"].items()}
        total_backwards = result["backward_passes"] + sum(
            result["layers"][str(layer)]["trajectory"]["backward_passes"] for layer in top4)
        records[i] = dict(**stamp, case_id=i, **result, total_backward_passes=total_backwards,
                          seconds=trajectory.clock(model) - before)
        records[i]["record_sha"] = digest(records[i])
        atomic(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in records.values()))
        print(f"{tag} {editor} {i} {records[i]['seconds']:.1f}s ({len(records)}/20)", flush=True)
        if n == 2:
            estimate = ready - start + (monotonic() - ready) * len(pending) / n
            print(f"Two-subject smoke passed, projected run time {estimate / 60:.1f} min", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PHASE7_MODELS)
    parser.add_argument("--editor", required=True, choices=data.EDITORS)
    parser.add_argument("--r2-scope", choices=("last_quarter", "all"), default="last_quarter")
    args = parser.parse_args(argv)
    with writer(cell_path(args.model, args.editor)):
        run_cell(args.model, args.editor, args.r2_scope)


if __name__ == "__main__":
    main()
