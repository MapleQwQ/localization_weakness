"""R8-A. One checkpoint, two independent context banks, no endpoint reads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9 import data
from ..method_v9.trajectory import clock
from ..method_v11.panels import DEV_80_IDS
from . import r3_bank, r6_runner as pilot, r8_banks as banks
from .adapters import RankOneAdapter
from .probes import request

OUT = pilot.ROOT / "r8"
IDS = pilot.IDS + tuple(DEV_80_IDS)
EDITORS = data.EDITORS
EPS = 1e-12


def stamp(tag):
    base = pilot.stamp(tag)
    digest = sha256(base["signature"].encode())
    for name in ("r8_runner", "r8_banks", "r3_bank", "r2_probes", "probes"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return dict(model=tag, identity=base["identity"], editors=list(EDITORS), ids=list(IDS),
                panel="dev100", contexts=["bare", "gp1", "gp2"], manifest=data.MANIFEST_SHA,
                signature=digest.hexdigest())


def project(bank, duals):
    """[N,E,L,D] duals. Average over contexts within entity, then over entities."""
    projected = torch.einsum("lmqd,neld->nelmq", bank.delta, duals)
    variance = projected.square().mean(-1)
    raw = variance.mean(-1)
    isotropic = bank.trace_mean.mean(-1) * duals.square().sum(-1)
    return raw.sqrt(), (.9 * raw + .1 * isotropic).sqrt(), variance[0]


@torch.no_grad()
def collect_arrays(model, tok, tag, requests):
    start = clock(model)
    factors = {}
    for name, bank in banks.BANKS.items():
        keys = r3_bank.capture_keys(model, tok, banks.pairs(bank)).unflatten(1, (24, 3)).double()
        # Translation before centering guarantees exact zero for identical keys,
        # even if the device implements mean as multiplication by a reciprocal.
        factors[name] = r3_bank.Bank.from_keys(keys - keys[:, :, :1])
        del keys
    timing = dict(banks_s=clock(model) - start)
    editors = []
    for editor in EDITORS:
        begin = clock(model)
        prepared = RankOneAdapter(editor, data.load_hparams(tag, editor)).prepare(model, tok, requests)
        layers = range(PHASE7_MODELS[tag].depth)
        editors.append(torch.stack([torch.stack([prepared[r.id][1][l] for l in layers])
                                    for r in requests]))
        del prepared
        timing[editor + "_s"] = clock(model) - begin
    duals = torch.stack(editors, 1).double()
    del editors
    begin = clock(model)
    fields = {}
    for name, bank in factors.items():
        raw, shrunk, first = project(bank, duals)
        fields[f"sigma_{name}_raw"] = raw
        fields[f"sigma_{name}_shrunk"] = shrunk
        # Keep entity identities for sparse outliers and distinguish truly
        # constant keys from a zero projection onto the first request's dual.
        fields[f"bank_{name}_variance0"] = first.clone()
        fields[f"bank_{name}_nonzero_entities"] = (first > EPS).sum(-1)
        fields[f"bank_{name}_varying_keys"] = bank.trace_mean > 0
    del factors
    # Preserve the three-row R5 capture batch for each request.
    phi = []
    for r, d in zip(requests, duals, strict=True):
        pairs = [(r.subject, q) for q in r3_bank.contexts(r.prompt)]
        keys = r3_bank.capture_keys(model, tok, pairs)
        phi.append(torch.einsum("lqd,eld->elq", keys.double(), d))
    fields["phi_pos"] = torch.stack(phi)
    arrays = {k: v.cpu().numpy() for k, v in fields.items()}
    timing.update(project_s=clock(model) - begin, total_s=clock(model) - start)
    return arrays, timing


def validate(arrays, tag):
    n, e, depth = len(IDS), len(EDITORS), PHASE7_MODELS[tag].depth
    shapes = {"phi_pos": ((n, e, depth, 3), np.float64)}
    for name in banks.BANKS:
        for kind in ("raw", "shrunk"):
            shapes[f"sigma_{name}_{kind}"] = ((n, e, depth), np.float64)
        shapes[f"bank_{name}_variance0"] = ((e, depth, 24), np.float64)
        shapes[f"bank_{name}_nonzero_entities"] = ((e, depth), np.int64)
        shapes[f"bank_{name}_varying_keys"] = ((depth, 24), np.bool_)
    if arrays.keys() != shapes.keys():
        raise ValueError("Unexpected R8 fields")
    for key, (shape, dtype) in shapes.items():
        x = arrays[key]
        if x.shape != shape or x.dtype != dtype or (key != "phi_pos" and (x < 0).any()):
            raise ValueError(f"Invalid {tag} {key}")
    for name in banks.BANKS:
        first = arrays[f"bank_{name}_variance0"]
        counts = arrays[f"bank_{name}_nonzero_entities"]
        if (not np.array_equal((first > EPS).sum(-1), counts)
                or not np.allclose(np.sqrt(first.mean(-1)), arrays[f"sigma_{name}_raw"][0],
                                   atol=0, rtol=1e-12, equal_nan=True)):
            raise ValueError(f"Inconsistent variance diagnostics for {tag}/{name}")
    return arrays


def read(path, tag):
    expected = stamp(tag)
    with np.load(path, allow_pickle=False) as cache:
        meta = json.loads(str(cache["meta"]))
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Stale R8 cache {path}")
        return validate({k: cache[k] for k in cache.files if k != "meta"}, tag)


def collect(tag, device, root=OUT, resume=False):
    banks.audit_overlap()
    path = root / "dev100" / f"{tag}.npz"
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        read(path, tag)
        print(f"Reusing {path}", flush=True)
        return
    meta = stamp(tag)
    start = perf_counter()
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(device)})
    if identity != meta["identity"]:
        raise ValueError("Checkpoint mismatch")
    meta["load_s"] = clock(model) - start
    for bank in banks.BANKS.values():
        banks.validate_tokens(tok, bank)
    arrays, meta["timing"] = collect_arrays(model, tok, tag, [request(i) for i in IDS])
    pilot.save(path, validate(arrays, tag), meta)
    counts = {name: arrays[f"bank_{name}_nonzero_entities"][:, 0].tolist() for name in banks.BANKS}
    print(path, meta["timing"], "L0 nonzero entities", counts, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PHASE7_MODELS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    collect(args.model, args.device, args.out, args.resume)


if __name__ == "__main__":
    main()
