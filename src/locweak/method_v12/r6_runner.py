"""R6-A. Pilot-20 only, one model per process, no selection or outcome reads."""
import argparse
from contextlib import ExitStack
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..editors.rome_editor import rewrite_batch
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9 import data, trajectory as tr
from ..method_v9.pilot_runner import digest, load_bank
from ..model_utils import (device_of, encode_completion, freeze_model, get_num_layers,
                           module_hook, subject_tokens, tokenize)
from . import r3_bank, r6_surrogate as lds
from .adapters import RankOneAdapter
from .r2_probes import BACKGROUND, subject_span

ROOT = data.ROOT / "results/phase12_method_v4"
OUT = ROOT / "r6/pilot20"
IDS = tuple(data.PILOT_20_IDS)
EDITORS = data.EDITORS
TIMES = (*lds.STEPS, "stop")
K = 7
R5_SIGNATURE = "83ed65f3ecbbe0864bd1f65d9ba8d606a5f25556e59b63fc1676b5f7639723e6"
PROBE_SHA = "eaac2b8cecf90870069146d1003c280a463c8e47bd14716245a4f3ffcf7e905a"


def stamp(tag):
    signature = sha256()
    for name in ("r6_runner", "r6_surrogate", "adapters", "../method_v9/trajectory",
                 "../model_utils", "../editors/rome_editor", "../empirical/alphaedit_editor"):
        signature.update(Path(__file__).parent.joinpath(name+".py").read_bytes())
    identities = [data.identity(tag, e) for e in EDITORS]
    if identities[0]["model"] != identities[1]["model"]:
        raise ValueError("Conflicting endpoint models")
    signature.update(digest(identities).encode())
    return dict(panel="pilot20", model=tag, identity=identities[0]["model"], editors=list(EDITORS),
                steps=list(TIMES), active=K, signature=signature.hexdigest(), bank_sha=PROBE_SHA)


def sources(tag, case, bank, identity):
    if case not in IDS:
        raise ValueError("R6-A is restricted to Pilot-20")
    path = ROOT / "r5/pilot20" / tag / (case+".npz")
    with np.load(path, allow_pickle=False) as archive:
        m = json.loads(str(archive["meta"]))
        geometry = {key: archive[key] for key in ("psi_bg", "psi_sub", "sigma_bg8")}
        geometry["phi"] = archive["phi_pos"][:, 0, :, :][:, :, [0, 1, 4]]
    expected = dict(case_id=case, panel="pilot20", model=tag, identity=identity,
                    editors=list(EDITORS), signature=R5_SIGNATURE)
    req = SimpleNamespace(id=case, prompt=m["views"]["bare"], target=m["target"], subject=m["subject"])
    pos = bank["records"][case]["positives"]
    probes = pos + bank["backbones"][tag][case]["kept"]
    sub = [x["prompt"] for x in m["quality"]["probes"]]
    left, right = subject_span(req.prompt, req.subject)
    if (any(m.get(k) != v for k, v in expected.items()) or len(sub) != 4
            or pos[0]["subject"] != req.subject or not pos[0]["prompt"].endswith(req.prompt)
            or any(x["prompt"] != req.prompt[:left]+x["subject"]+req.prompt[right:]
                   for x in m["quality"]["probes"])):
        raise ValueError(f"Invalid Pilot sources {path}")
    return req, probes, sub, geometry


def save(path, arrays, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, meta=json.dumps(meta, allow_nan=False), **arrays)
    tmp.replace(path)


def peak(model, reset=False):
    dev = device_of(model)
    if dev.type != "cuda":
        return 0.
    if reset:
        torch.cuda.reset_peak_memory_stats(dev)
    return torch.cuda.max_memory_allocated(dev) / 2**20


@torch.enable_grad()
def background(model, tok):
    """One-time local output model at each of 24 Bg8 subject positions."""
    pairs = [(s, q) for s, bare in BACKGROUND for q in r3_bank.contexts(bare)]
    batch = tokenize(tok, model, [q for _, q in pairs], padding=True, padding_side="right")
    pos = [subject_tokens(tok, q, s)[-1] for s, q in pairs]
    with freeze_model(model), ExitStack() as stack:
        leaves = lds.insertions(stack, model, pos, "rome")
        logits = model(**batch, use_cache=False).logits
        idx = list(range(len(pairs)))
        last = logits[idx, batch.attention_mask.sum(-1)-1].float()
        f, _ = lds.compress(last, k=K)
        jac = lds.jacobian(f, leaves, idx, [0]*len(idx), 1)
    return f.detach(), jac


def bg_kl(bg, psi, values):
    f, jac = bg
    shift = torch.einsum("lbcd,etld->etlbc", jac, values)
    pred = f + shift * psi.flatten(-2)[:, None, :, :, None]
    return lds.kl(pred.log_softmax(-1), f.log_softmax(-1)).clamp_min(0).mean(-1)


@torch.enable_grad()
def deployment(model, tok, req, probes, sub, duals):
    """One batched margin VJP. Return [editor,layer,probe,hidden] derivatives."""
    pairs = [(req.prompt, req.target)] + [(p["prompt"], p.get("y_base", req.target)) for p in probes]
    pairs.extend((q, req.target) for q in r3_bank.contexts(req.prompt))
    encoded = [encode_completion(tok, model, *p) for p in pairs]
    # Unlabeled substitutions preserve the base top token against its runner-up.
    extra = [tokenize(tok, model, q).input_ids[0] for q in sub]
    batch = rewrite_batch(tok, encoded, extra)
    with freeze_model(model), ExitStack() as stack:
        outputs, gammas = [], []

        def capture(module, args, out):
            d = duals[:, len(outputs)]
            gammas.append(torch.einsum("bti,ei->ebt", args[0].detach().float(), d))
            outputs.append(out.requires_grad_(True))

        for layer in range(get_num_layers(model)):
            stack.enter_context(module_hook(tr.down(model, layer), capture))
        z = model(**batch).logits
        margins = []
        for b, (ids, start) in enumerate(encoded):
            y = ids[0, start:, None]
            f = z[b, start-1:ids.size(1)-1].float()
            rivals = f.detach().scatter(1, y, -torch.inf).max(-1).indices
            delta = f.gather(1, y).flatten() - f.gather(1, rivals[:, None]).flatten()
            margins.append(delta.min(0).values)  # first worst base position as in Phase 9
        for i, ids in enumerate(extra):
            top = z[len(encoded)+i, ids.numel()-1].float().topk(2).values
            margins.append(top[0]-top[1])
        margins = torch.stack(margins)
        adjoints = torch.autograd.grad(margins.sum(), outputs)
        deriv = torch.stack([torch.einsum("ebt,btd->ebd", gamma, g.float())
                             for gamma, g in zip(gammas, adjoints, strict=True)], 1)
    return margins.detach(), deriv


def project(m0, deriv, values):
    return m0 + torch.einsum("elqd,etld->etlq", deriv, values)


def collect_request(model, tok, source, prepared, bg, audit):
    req, probes, sub, geometry = source
    start = tr.clock(model)
    tensors, stats = {}, {}
    values, stops, truth, duals = [], [], [], []
    stride = list(range(0, get_num_layers(model), 4))
    for adapter, caches in prepared:
        e, hp = adapter.editor, adapter.hp
        cache, d = caches.pop(req.id)
        duals.append(torch.stack([d[l] for l in range(get_num_layers(model))]))
        peak(model, reset=True)
        begin = tr.clock(model)
        train, info = lds.extract(model, tok, req, e, hp, cache, K)
        info.update(jacobian_s=tr.clock(model)-begin, jacobian_peak_mb=peak(model))
        for field in fields(train):
            tensor = getattr(train, field.name)
            if tensor is not None:
                tensors[e+"."+field.name] = tensor
        if audit:
            begin = tr.clock(model)
            native = tr.extract_all_layer_first_step(model, tok, req, e, hp, cache, duals=d)
            true = torch.stack([native[l]["g0"] for l in range(len(d))])
            raw = train.gradient(hp, e, raw=True)
            info["raw_row_error"] = lds.relative_error(raw, true)
            g = train.gradient(hp, e)
            info.update(parity=lds.relative_error(g, true), audit_s=tr.clock(model)-begin,
                        audit_backwards=1, raw_row_pass=info["raw_row_error"] < 1e-4)
            if not info["parity"] < 1e-4:
                raise ArithmeticError(f"{req.id}/{e} failed native origin gate: {info}")
        begin = tr.clock(model)
        v, stop = lds.rollout(train, hp, e)
        info["rollout_s"] = tr.clock(model)-begin
        values.append(v)
        stops.append(stop)
        begin = tr.clock(model)
        real = [tr.run_trajectory_checkpoints(model, tok, req, l, e, hp, cache, (1, 3, 5))
                for l in stride]
        truth.append(torch.stack([torch.stack([r[f"delta_{t}"] for r in real]) for t in (1, 3, 5)]))
        info.update(truth_s=tr.clock(model)-begin, truth_backwards=sum(r["stopped_step"] or 5 for r in real),
                    peak_mb=peak(model))
        stats[e] = info
    begin = tr.clock(model)
    peak(model, reset=True)
    v = torch.stack(values)
    m0, deriv = deployment(model, tok, req, probes, sub, torch.stack(duals))
    tensors.update(v=v, stop=torch.stack(stops), truth=torch.stack(truth), m0=m0, deriv=deriv,
                   margins=project(m0, deriv, v),
                   bg_kl=bg_kl(bg, torch.as_tensor(geometry["psi_bg"], device=v.device), v))
    timing = {k: sum(x.get(k, 0.) for x in stats.values())
              for k in ("jacobian_s", "rollout_s", "truth_s", "audit_s")}
    timing["deploy_s"] = tr.clock(model)-begin
    arrays = {**geometry, **{k: x.detach().cpu().numpy() for k, x in tensors.items()}}
    timing["total_s"] = tr.clock(model)-start
    backwards = 1 + sum(x["row_backwards"] + x["joint_backwards"] + x["truth_backwards"]
                        + x.get("audit_backwards", 0) for x in stats.values())
    meta = dict(case_id=req.id, subject=req.subject, target=req.target, stride=stride, native=stats,
                kinds=["edit", *(p["kind"] for p in probes)], sub4=sub, timing=timing,
                backward_count=backwards, deploy_backwards=1,
                peak_mb=max(peak(model), *(x["peak_mb"] for x in stats.values())))
    return arrays, meta


def validate(a, m, depth):
    q = len(m["kinds"])+7
    d = a["v"].shape[-1]
    stride = list(range(0, depth, 4))
    common = (2, len(TIMES), depth)
    shapes = dict(v=(*common, d), stop=(2, depth), truth=(2, 3, len(stride), d),
                  margins=(*common, q), deriv=(2, depth, q, d), m0=(q,), bg_kl=common,
                  psi_bg=(2, depth, 8, 3), psi_sub=(2, depth, 4), phi=(2, depth, 3),
                  sigma_bg8=(2, depth))
    if (m["case_id"] not in IDS or m["panel"] != "pilot20" or m["steps"] != list(TIMES)
            or m["editors"] != list(EDITORS) or m["stride"] != stride or m["active"] != K
            or m["kinds"][0] != "edit" or len(m["sub4"]) != 4 or m["deploy_backwards"] != 1):
        raise ValueError("Invalid Pilot-20 metadata")
    expected_count = m["deploy_backwards"]
    for e in EDITORS:
        n = len(a[e+".f"])
        info = m["native"][e]
        expected_count += sum(info.get(k, 0) for k in ("row_backwards", "joint_backwards",
                                                       "audit_backwards", "truth_backwards"))
        if (info["row_backwards"] != (K+1)*info["max_target_len"]
                or info["joint_backwards"] != int(e+".origin" in a)
                or not np.isclose(a[e+".weights"].sum(), 1.)
                or (a[e+".norm"] <= 0).any()
                or (m["case_id"] == IDS[0] and not 0 <= info["parity"] < 1e-4)):
            raise ValueError(f"Invalid {e} audit")
        for k, shape in dict(f=(n, K+1), jac=(depth, n, K+1, d), weights=(n-1,),
                             norm=(depth,), base=(K+1,), ids=(n, K)).items():
            shapes[e+"."+k] = shape
        if e+".origin" in a:
            shapes[e+".origin"] = (depth, d)
    if (expected_count != m["backward_count"]
            or not all(np.isfinite(x) and x >= 0 for x in m["timing"].values())
            or set(a) != set(shapes)
            or any(a[k].shape != s or not np.isfinite(a[k]).all() for k, s in shapes.items())
            or np.any((a["stop"] < 0) | (a["stop"] > 20)) or np.any(a["bg_kl"] < 0)
            or not np.array_equal(a["v"][:, -1], a["v"][:, -2])):
        raise ValueError(f"Malformed R6 arrays for {m['case_id']}")
    return a, m


def read(path, expected):
    with np.load(path, allow_pickle=False) as archive:
        m = json.loads(str(archive["meta"]))
        if path.stem != m["case_id"] or any(m.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Stale R6 cache {path}")
        return validate({k: archive[k] for k in archive.files if k != "meta"}, m,
                        PHASE7_MODELS[m["model"]].depth)


def reproject(a, configs, bg, k=4):
    """Offline ablation. Keep the deployment probes and background model fixed."""
    v, stops = [], []
    for e, hp in zip(EDITORS, configs, strict=True):
        train = lds.Training(**{key.split(".")[1]: torch.from_numpy(x)
                                for key, x in a.items() if key.startswith(e+".")})
        states, stop = lds.rollout(train.slice(k), hp, e)
        v.append(states)
        stops.append(stop)
    values = torch.stack(v)
    return dict(a, v=values.numpy(), stop=torch.stack(stops).numpy(),
                margins=project(torch.from_numpy(a["m0"]), torch.from_numpy(a["deriv"]), values).numpy(),
                bg_kl=bg_kl(bg, torch.from_numpy(a["psi_bg"]), values).numpy())


def collect(tag, device, resume):
    expected = stamp(tag)
    bank = load_bank(data.BANK)
    if digest(bank) != PROBE_SHA:
        raise ValueError("Phase 9 probe drift")
    pending = []
    bg_path = OUT / "bg8" / (tag+".npz")
    for i in IDS:
        path = OUT / tag / (i+".npz")
        if path.exists():
            if not resume:
                raise FileExistsError(path)
            read(path, expected)
        else:
            pending.append(sources(tag, i, bank, expected["identity"]))
    if not pending and bg_path.exists():
        return
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(device)})
    if identity != expected["identity"]:
        raise ValueError("Checkpoint mismatch")
    start = tr.clock(model)
    bg = background(model, tok)
    setup = dict(bg_s=tr.clock(model)-start, bg_backwards=K+1)
    save(bg_path, dict(f=bg[0].cpu().numpy(), jac=bg[1].cpu().numpy()), expected)
    if not pending:
        return
    prepared = []
    for e in EDITORS:
        start = tr.clock(model)
        adapter = RankOneAdapter(e, data.load_hparams(tag, e))
        prepared.append((adapter, adapter.prepare(model, tok, [x[0] for x in pending])))
        setup[e+"_s"] = tr.clock(model)-start
    setup.update(requests=len(pending), peak_mb=peak(model))
    print(tag, setup, flush=True)
    for source in pending:
        i = source[0].id
        a, m = collect_request(model, tok, source, prepared, bg, i == IDS[0])
        m.update(expected, setup=setup)
        validate(a, m, PHASE7_MODELS[tag].depth)
        save(OUT / tag / (i+".npz"), a, m)
        print(tag, i, m["timing"], m["native"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PHASE7_MODELS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    collect(args.model, args.device, args.resume)


if __name__ == "__main__":
    main()
