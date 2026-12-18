"""R7-A. Pilot-20 only, frozen R6 displacements and archived probes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..editors.rome_editor import ROMEEditor
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9 import data, trajectory as tr
from ..method_v9.pilot_runner import digest, load_bank
from ..method_v9.probes import NEG, PREFIXES
from ..model_utils import device_of, get_mlp_down_proj_name, get_num_layers
from ..weight_guard import WeightGuard
from . import r6_runner as r6
from .adapters import RankOneAdapter
from .r2_probes import BACKGROUND
from .r3_bank import contexts
from .r7_suffix import ProbeScores

OUT = r6.ROOT / "r7/pilot20"
IDS, EDITORS = r6.IDS, r6.EDITORS
STEPS = (1, 3, 5, 10, 20)
BG = tuple(prompt for _, prompt in BACKGROUND)
AUDIT_STEP = 10
BF16_TOL = 1.0  # Apply the Phase 9 token margin tolerance to logits as well.


def stamp(tag):
    parent = r6.stamp(tag)
    code = sha256()
    for name in ("r7_runner", "r7_suffix", "r3_bank", "r2_probes", "../method_v9/replay"):
        code.update(Path(__file__).parent.joinpath(name+".py").read_bytes())
    return dict(panel="pilot20", model=tag, identity=parent["identity"], editors=list(EDITORS),
                steps=list(STEPS), signature=code.hexdigest(), r6_signature=parent["signature"],
                bank_sha=r6.PROBE_SHA)


def source(tag, case, expected, bank=None):
    """Load only v for collection or only linear predictions for evaluation."""
    if case not in IDS or tag not in PHASE7_MODELS:
        raise ValueError("Pilot-20 only")
    path = r6.OUT / tag / f"{case}.npz"
    with np.load(path, allow_pickle=False) as archive:
        m = json.loads(str(archive["meta"]))
        check = dict(expected, case_id=case, steps=[*STEPS, "stop"], active=r6.K,
                     signature=expected["r6_signature"])
        del check["r6_signature"]
        if any(m.get(k) != v for k, v in check.items()) or len(m["sub4"]) != 4:
            raise ValueError(f"Stale R6 source {path}")
        depth = PHASE7_MODELS[tag].depth
        if bank is None:
            a = {key: archive[key] for key in ("m0", "margins")}
            q = len(m["kinds"]) + 7
            if (a["m0"].shape != (q,) or a["margins"].shape != (2, 6, depth, q)
                    or not all(np.isfinite(x).all() for x in a.values())):
                raise ValueError(f"Malformed linear predictions {path}")
            return a, m
        v = archive["v"]
    if (v.ndim != 4 or v.shape[:3] != (2, 6, depth) or not np.isfinite(v).all()
            or not np.array_equal(v[:, -1], v[:, -2])):
        raise ValueError(f"Invalid displacements or stop != t20 in {path}")
    pos = bank["records"][case]["positives"]
    probes = pos + bank["backbones"][tag][case]["kept"]
    bare = pos[0]["prompt"].removeprefix(PREFIXES["c0_enc"])
    if (pos[0]["kind"] != "c0_enc" or pos[0]["subject"] != m["subject"]
            or contexts(bare)[1] != pos[0]["prompt"]
            or ["edit", *(p["kind"] for p in probes)] != m["kinds"]):
        raise ValueError(f"Probe mismatch {path}")
    req = SimpleNamespace(id=case, prompt=bare, subject=m["subject"], target=m["target"])
    pairs = [(bare, req.target)] + [(p["prompt"], p.get("y_base", req.target)) for p in probes]
    return req, pairs, v[:, :len(STEPS)], m


def probe_batch(model, tok, req, pairs, m, small):
    # Keep the exact R6 column order, including bare in both regimes.
    prefix = [(prompt, req.target) for prompt in contexts(req.prompt)]
    if small:
        return ProbeScores(model, tok, prefix, extras=m["sub4"])
    contrasts = [j for j, kind in enumerate(m["kinds"]) if kind == NEG]
    return ProbeScores(model, tok, pairs + prefix, contrasts, [*m["sub4"], *BG])


@torch.no_grad()
def audit(model, batch, duals, values):
    """Only this diagnostic writes weights, always under byte-verified restoration."""
    depth = get_num_layers(model)
    tol = BF16_TOL if model.dtype == torch.bfloat16 else 1e-5
    results = []
    for j, editor in enumerate(EDITORS):
        for layer in (0, depth//2, depth-1):
            d, v = duals[j][layer], values[j, STEPS.index(AUDIT_STEP), layer]
            z = batch.cache.suffix_nonlinear_replay(layer, d, v)
            name = get_mlp_down_proj_name(model, layer) + ".weight"
            with WeightGuard(model, [name], allow_zero=True, device_snapshot=True) as guard:
                ROMEEditor.apply_rank_one(tr.down(model, layer), d.float(), v.float())
                ref = model(**batch.inputs).logits[batch.positions]
            pred, actual = batch.score(z), batch.score(ref)
            err = max((getattr(pred, key)-getattr(actual, key)).abs().max().item()
                      for key in ("token_margins", "margins"))
            logits = (z.float()-ref.float()).abs().max().item()
            if not (guard.weight_restored and err < tol and logits < tol):
                raise ArithmeticError(f"{editor} layer {layer} weight audit failed: {err=}, {logits=}")
            results.append(dict(editor=editor, layer=layer, step=AUDIT_STEP, tolerance=tol,
                                max_margin_error=err, max_logit_error=logits, restored=True))
    return results


@torch.no_grad()
def transport(model, tok, req, pairs, m, duals, values, *, small=False):
    r6.peak(model, reset=True)
    start = tr.clock(model)
    batch = probe_batch(model, tok, req, pairs, m, small)
    base_time = tr.clock(model)-start
    depth = get_num_layers(model)
    shape = (len(EDITORS), len(STEPS), depth)
    outputs = {key: x.new_empty(*shape, x.numel()) for key, x in vars(batch.base).items()
               if key != "token_margins"}
    for j in range(len(EDITORS)):
        for k in range(len(STEPS)):
            for layer in range(depth):
                z = batch.cache.suffix_nonlinear_replay(layer, duals[j][layer], values[j, k, layer])
                scores = batch.score(z)
                for key, dst in outputs.items():
                    dst[j, k, layer] = getattr(scores, key)
    elapsed = tr.clock(model)-start
    n = len(batch.contrasts)
    kl = outputs.pop("kl")
    arrays = dict(m0_pos=batch.base.margins, nl_margins=outputs["margins"],
                  nl_first_margin=outputs["first_margin"], nl_mean_logp=outputs["mean_logp"],
                  nl_contrast_kl=kl[..., :n], nl_sub_kl=kl[..., n:n+4], nl_bg_kl=kl[..., n+4:])
    timing = dict(probes=len(batch.inputs["input_ids"]), base_s=base_time, suffix_s=elapsed-base_time,
                  total_s=elapsed, peak_mb=r6.peak(model))
    return arrays, timing, batch


def validate(a, m, depth):
    n = len(m["kinds"])
    common = (2, len(STEPS), depth)
    q = n + 7 + len(BG)
    shapes = dict(m0_pos=(q,), nl_margins=(*common, q), nl_first_margin=(*common, n+3),
                  nl_mean_logp=(*common, n+3), nl_sub_kl=(*common, 4), nl_bg_kl=(*common, 8),
                  nl_contrast_kl=(*common, m["kinds"].count(NEG)))
    if (m["case_id"] not in IDS or m["panel"] != "pilot20" or m["kinds"][0] != "edit"
            or len(m["sub4"]) != 4 or m["steps"] != list(STEPS) or m["editors"] != list(EDITORS)
            or set(a) != set(shapes) or any(a[k].shape != s or not np.isfinite(a[k]).all()
                                          for k, s in shapes.items())
            or any((a[k] < 0).any() for k in shapes if k.endswith("_kl"))):
        raise ValueError(f"Malformed R7 cache for {m['case_id']}")
    times = m["timing"]
    batches = {"full": q}
    if m["case_id"] == IDS[0]:
        batches["B"] = 7
        checks = [(e, l) for e in EDITORS for l in (0, depth//2, depth-1)]
        if ([(x["editor"], x["layer"]) for x in m["audit"]] != checks
                or any(not x["restored"] or x["step"] != AUDIT_STEP
                       or not 0 <= x["max_margin_error"] < x["tolerance"] <= BF16_TOL
                       or not 0 <= x["max_logit_error"] < x["tolerance"] for x in m["audit"])):
            raise ValueError("Invalid weight parity audit")
    for name, probes in batches.items():
        row = times[name]
        if row["probes"] != probes or not all(np.isfinite(row[k]) and row[k] >= 0
                                              for k in ("base_s", "suffix_s", "total_s", "peak_mb")):
            raise ValueError("Invalid R7 timing")
    return a, m


def read(path, expected):
    with np.load(path, allow_pickle=False) as archive:
        m = json.loads(str(archive["meta"]))
        if m["case_id"] != path.stem or any(m.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Stale R7 cache {path}")
        return validate({k: archive[k] for k in archive.files if k != "meta"}, m,
                        PHASE7_MODELS[m["model"]].depth)


@torch.no_grad()
def collect(tag, device, resume):
    expected = stamp(tag)
    bank = load_bank(data.BANK)
    if digest(bank) != r6.PROBE_SHA:
        raise ValueError("Phase 9 probe drift")
    pending = []
    for case in IDS:
        path = OUT / tag / f"{case}.npz"
        if path.exists():
            if not resume:
                raise FileExistsError(path)
            read(path, expected)
        else:
            pending.append(source(tag, case, expected, bank))
    if not pending:
        return
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(device)})
    if identity != expected["identity"]:
        raise ValueError("Checkpoint mismatch")
    start = tr.clock(model)
    r6.peak(model, reset=True)
    prepared = []
    for e in EDITORS:
        adapter = RankOneAdapter(e, data.load_hparams(tag, e))
        caches = adapter.prepare(model, tok, [x[0] for x in pending])
        prepared.append({case: duals for case, (_, duals) in caches.items()})
        del caches
    setup = dict(dual_s=tr.clock(model)-start, requests=len(pending), peak_mb=r6.peak(model))
    for req, pairs, v, parent in pending:
        values = torch.as_tensor(v, device=device_of(model))
        duals = [p.pop(req.id) for p in prepared]
        if values.shape[-1] != model.config.hidden_size or not all(
                torch.isfinite(torch.stack(list(d.values()))).all() for d in duals):
            raise ValueError("Invalid displacement dimension or singular dual")
        times = {}
        checks = []
        args = model, tok, req, pairs, parent, duals, values
        if req.id == IDS[0]:
            small, times["B"], batch = transport(*args, small=True)
            del small, batch
        tensors, times["full"], batch = transport(*args)
        if req.id == IDS[0]:
            start = tr.clock(model)
            checks = audit(model, batch, duals, values)
            times["audit_s"] = tr.clock(model)-start
        arrays = {k: x.cpu().numpy() for k, x in tensors.items()}
        del tensors, batch
        meta = dict(expected, case_id=req.id, kinds=parent["kinds"], sub4=parent["sub4"],
                    setup=setup, timing=times, audit=checks)
        validate(arrays, meta, get_num_layers(model))
        r6.save(OUT / tag / f"{req.id}.npz", arrays, meta)
        print(tag, req.id, times, checks, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PHASE7_MODELS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    collect(args.model, args.device, args.resume)


if __name__ == "__main__":
    main()
