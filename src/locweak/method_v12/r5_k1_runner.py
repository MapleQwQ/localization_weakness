"""Collect native first displacements and three PREFIX views on a frozen panel."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9.trajectory import clock
from ..model_utils import device_of
from . import r3_bank, r3_runner, r5_runner as legacy, r5_rtep
from .probes import PANELS, request
from .r2_functional import numpy_fields
from .r2_probes import subject_span
from .r2_runner import read as read_npz
from .r4_runner import R3, substitutions
from .runner import EDITORS, OUT as PHASE12, save

OUT = PHASE12 / "r5_k1"
PREFIX = ("bare", "gp1", "gp2")
POSITIVES = ("phi_pos", "b_pos", "b_pos_subj")


def stamp(tag, panel):
    digest = sha256(legacy.stamp(tag, panel)["signature"].encode())
    digest.update(r3_runner.stamp(tag, panel)["signature"].encode())
    for name in ("r5_k1_runner", "r2_runner", "runner"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return dict(model=tag, panel=panel, editors=list(EDITORS), steps=[1],
                view_order=list(PREFIX), signature=digest.hexdigest())


def views(req):
    return dict(zip(PREFIX, r3_bank.contexts(req.prompt), strict=True))


def validate(path, a, meta):
    tag, panel = meta["model"], meta["panel"]
    req = request(path.stem)
    e, depth = len(EDITORS), PHASE7_MODELS[tag].depth
    shapes = dict(psi_bg=(e, depth, 8, 3), psi_sub=(e, depth, 4),
                  iso_trace_bg=(e, depth), sigma_bg8=(e, depth),
                  dual_norm=(e, depth), v_norm=(e, depth))
    shapes.update(dict.fromkeys(POSITIVES, (e, depth, 3)))
    identity = meta.get("identity", {})
    probes = meta.get("quality", {}).get("probes", [])
    left, right = subject_span(req.prompt, req.subject)
    if (path.stem not in PANELS[panel] or meta["case_id"] != req.id
            or meta["steps"] != [1] or meta["view_order"] != list(PREFIX)
            or meta["editors"] != list(EDITORS)
            or identity.get("model_tag") != tag or not identity.get("checkpoint_identity")
            or meta.get("subject") != req.subject or meta.get("target") != req.target
            or meta.get("views") != views(req) or tuple(meta["views"]) != PREFIX
            or len(probes) != 4 or any(not p.get("subject") or p.get("prompt") !=
                req.prompt[:left] + p["subject"] + req.prompt[right:] for p in probes)
            or a.keys() != shapes.keys()):
        raise ValueError(f"Malformed k=1 cache {path}")
    for key, shape in shapes.items():
        dtype = np.float64 if key in ("iso_trace_bg", "sigma_bg8") else np.float32
        x = a[key]
        if (x.shape != shape or x.dtype != dtype or np.isinf(x).any()
                or (key in ("iso_trace_bg", "sigma_bg8", "dual_norm", "v_norm") and (x < 0).any())):
            raise ValueError(f"Invalid {key} in {path}")
    return a, meta


def validate_fast(path, a, meta):
    native = meta["native"]
    costs = [meta["peak_vram_mb"], meta["setup_peak_vram_mb"], *meta["setup"].values()]
    costs.extend(meta["timing"][k] for k in ("native", "keys", "positive", "request"))
    for row in native.values():
        costs.extend((row["seconds"], row["peak_vram_mb"]))
    origin = meta["quality"]["origin"]
    if ((origin != "r3" and not (origin == "r5" and meta["panel"] == "pilot20"))
            or set(native) != set(EDITORS) or any(s["backward_count"] != 1 for s in native.values())
            or meta["backward_count"] != meta["probe_backward_count"] + len(EDITORS)
            or meta["probe_backward_count"] < len(PREFIX)
            or type(meta["cold"]) is not bool or meta["setup_requests"] < 1
            or not all(np.isfinite(x) and x >= 0 for x in costs)):
        raise ValueError(f"Incomplete k=1 metadata {path}")
    return validate(path, a, meta)


def read(path, expected):
    try:
        return validate_fast(path, *read_npz(path, expected))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Malformed k=1 cache {path}") from exc


def read_legacy(path, expected):
    """Validate the original stamp before projecting into the compact array schema."""
    a, meta = legacy.read(path, expected)
    first = r5_rtep.STEPS.index(1)
    del a["v_cos_1_3"]
    a["v_norm"] = a["v_norm"][:, first]
    for key in POSITIVES:
        a[key] = np.take(a[key][:, first], r5_rtep.PREFIX, axis=-1)
    return validate(path, a, dict(meta, views={k: meta["views"][k] for k in PREFIX},
                                  view_order=list(PREFIX), steps=[1]))


def cached_sub4(tag, panel, req):
    """Preflight all sources before loading weights. Never allow a generation fallback."""
    path = R3 / panel / tag / f"{req.id}.npz"
    if panel == "pilot20" and not path.exists():
        # R3 did not collect Pilot. Reuse the archived substitution texts only.
        path = legacy.OUT / panel / tag / path.name
        _, meta = legacy.read(path, legacy.stamp(tag, panel))
        quality = dict(origin="r5", probes=meta["quality"]["probes"])
    else:
        expected = r3_runner.stamp(tag, panel)
        expected.pop("with_descent")
        _, meta = r3_runner.read(path, expected)
        quality = substitutions(None, None, req, path)
    return quality, meta["identity"]


def native(model, tok, req, prepared):
    groups, stats = [], {}
    dev = device_of(model)
    for adapter, caches in prepared:
        ready = caches.pop(req.id)
        if ready[0]["prompts"][0] != req.prompt:
            raise ValueError("Mismatched native bare cache")
        legacy.reset(dev)
        start = clock(model)
        groups.append(adapter.compute_first_displacement(model, tok, req, prepared=ready))
        stats[adapter.editor] = dict(seconds=clock(model)-start, backward_count=1,
                                     peak_vram_mb=legacy.peak(dev))
    duals = torch.stack([torch.stack([op.dual for op in ops]) for ops in groups])
    values = torch.stack([torch.stack([op.v1 for op in ops]) for ops in groups])
    return groups, duals, values, stats


def collect_request(model, tok, req, prepared, bank, quality):
    start = clock(model)
    groups, duals, values, stats = native(model, tok, req, prepared)
    ready = clock(model)
    dev = device_of(model)
    legacy.reset(dev)
    sub = r3_bank.capture_keys(model, tok, [(p["subject"], p["prompt"]) for p in quality["probes"]])
    fields = legacy.nuisance(bank, sub, duals)
    prompts = views(req)
    keys = r3_bank.capture_keys(model, tok, [(req.subject, q) for q in prompts.values()])
    fields.update(v_norm=values.norm(dim=-1), phi_pos=torch.einsum("lqd,eld->elq", keys, duals))
    projected = clock(model)
    # Preserve R5's exact contraction dimensions and fp32 reduction order. The
    # second lane is padding with the same first step, with no trajectory work.
    padded = torch.stack((values, values), dim=1)
    rows = [legacy.positive(model, tok, req, q, groups, duals, padded) for q in prompts.values()]
    for j, key in enumerate(("b_pos", "b_pos_subj"), 1):
        fields[key] = torch.stack([row[j][:, 0] for row in rows], -1)
    arrays = numpy_fields(**fields)
    end = clock(model)
    count = sum(row[-1] for row in rows)
    timing = dict(native=ready-start, keys=projected-ready, positive=end-projected, request=end-start)
    meta = dict(case_id=req.id, subject=req.subject, target=req.target, quality=quality, views=prompts,
                native=stats, timing=timing, probe_backward_count=count, backward_count=count+len(groups),
                peak_vram_mb=max(legacy.peak(dev), *(s["peak_vram_mb"] for s in stats.values())))
    return arrays, meta


def collect(tag, panel, root, device, resume):
    directory = root / panel / tag
    expected = stamp(tag, panel)
    pending, sources = [], {}
    begin = perf_counter()
    for i in PANELS[panel]:
        path = directory / f"{i}.npz"
        if path.exists():
            if not resume:
                raise FileExistsError(f"{path} exists, use --resume")
            _, meta = read(path, expected)
            identity = meta["identity"]
        else:
            req = request(i)
            sources[i], identity = cached_sub4(tag, panel, req)
            pending.append(req)
        if expected.setdefault("identity", identity) != identity:
            raise ValueError(f"Changed checkpoint at {path}")
    if not pending:
        return
    checked = perf_counter()
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(device)})
    if expected["identity"] != identity:
        raise ValueError("Changed checkpoint")
    loaded = clock(model)
    bank = legacy.background(model, tok)
    setup = dict(preflight=checked-begin, load=loaded-checked, bank=clock(model)-loaded)
    prepared, times = legacy.prepare(model, tok, tag, pending)
    setup.update(times)
    setup_peak = legacy.peak(device_of(model))
    print(f"{tag} {panel} setup {setup}, peak {setup_peak:.0f} MiB", flush=True)
    for j, req in enumerate(pending):
        a, meta = collect_request(model, tok, req, prepared, bank, sources[req.id])
        meta.update(expected, setup=setup, setup_requests=len(pending), setup_peak_vram_mb=setup_peak,
                    cold=j == 0)
        path = directory / f"{req.id}.npz"
        validate_fast(path, a, meta)
        save(path, a, meta)
        print(f"{tag} {panel} {req.id} {j+1}/{len(pending)} {meta['timing']} "
              f"peak {meta['peak_vram_mb']:.0f} MiB", flush=True)
    print(f"{tag} {panel} elapsed {perf_counter()-begin:.2f}s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PHASE7_MODELS, required=True)
    parser.add_argument("--panel", choices=PANELS, default="rep60")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    collect(args.model, args.panel, args.out, args.device, args.resume)


if __name__ == "__main__":
    main()
