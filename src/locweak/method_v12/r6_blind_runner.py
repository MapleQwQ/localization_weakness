"""R6-B. Collect only PREFIX and cached Sub4 for a frozen development panel."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..editors.rome_editor import rewrite_batch
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9 import data, trajectory as tr
from ..model_utils import encode_completion, freeze_model, get_num_layers, module_hook, tokenize
from . import r3_bank, r3_runner as r3, r6_runner as pilot, r6_surrogate as lds
from .adapters import RankOneAdapter
from .probes import PANELS as DEVELOPMENT, request
from .r2_probes import subject_span
from .r2_runner import read as read_npz

OUT = pilot.ROOT / "r6_blind"
PANELS = {p: DEVELOPMENT[p] for p in ("fresh20", "rep60")}
EDITORS = data.EDITORS
PREFIX = ("bare", "gp1", "gp2")
PROBES = (*PREFIX, "sub0", "sub1", "sub2", "sub3")
TIMES = (*lds.STEPS, "stop")
K = 7
COMPONENTS = ("jacobian_s", "rollout_k7_s", "rollout_k4_s", "audit_s")


def stamp(tag, panel):
    if panel not in PANELS:
        raise ValueError("Expected Fresh-20 or Rep-60")
    base = pilot.stamp(tag)  # hashes native code and both frozen editor configurations
    source = r3.stamp(tag, panel)["signature"]
    signature = sha256(Path(__file__).read_bytes())
    signature.update((base["signature"] + source).encode())
    return dict(panel=panel, model=tag, identity=base["identity"], editors=list(EDITORS),
                steps=list(TIMES), active=[K, 4], probes=list(PROBES),
                signature=signature.hexdigest(), r3_signature=source)


def check_quality(req, quality):
    left, right = subject_span(req.prompt, req.subject)
    seen = {req.subject.casefold()}
    if (set(quality) != {"probes", "collisions"} or type(quality["collisions"]) is not int
            or quality["collisions"] < 0 or not isinstance(quality["probes"], list)
            or len(quality["probes"]) != 4):
        raise ValueError(f"Malformed Sub4 record for {req.id}")
    for p in quality["probes"]:
        name = p["subject"]
        if (set(p) != {"source", "subject", "old_id", "prompt"} or not name.strip()
                or name.casefold() in seen or p["source"] not in ("generated", "fallback")
                or type(p["old_id"]) is not int or p["old_id"] < 0
                or p["prompt"] != req.prompt[:left] + name + req.prompt[right:]
                or subject_span(p["prompt"], name) != (left, left + len(name))):
            raise ValueError(f"Invalid Sub4 probe for {req.id}")
        seen.add(name.casefold())


def preflight(tag, panel):
    """Check every R3 source, including already collected requests, before model load."""
    expected = dict(r3.stamp(tag, panel), identity=stamp(tag, panel)["identity"])
    records = {}
    for case in PANELS[panel]:
        path = r3.OUT / panel / tag / f"{case}.npz"
        try:
            a, m = r3.read(path, expected)
            if (a["psi_neg_sub"].shape != (2, PHASE7_MODELS[tag].depth, 4)
                    or a["psi_neg_sub"].dtype != np.float32 or (a["psi_neg_sub"] < 0).any()
                    or any(not np.isfinite(x).all() for x in a.values())):
                raise ValueError("Invalid R3 arrays")
            check_quality(request(case), m["quality"])
            records[case] = m["quality"]
        except (KeyError, IndexError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid R3 source {path}") from exc
    return records


@torch.enable_grad()
def deployment(model, tok, req, sub, duals):
    """Exactly seven right-padded rows and one backward shared by both operators."""
    if len(sub) != 4:
        raise ValueError("Expected four substitutions")
    encoded = [encode_completion(tok, model, q, req.target) for q in r3_bank.contexts(req.prompt)]
    extra = [tokenize(tok, model, q).input_ids[0] for q in sub]
    batch = rewrite_batch(tok, encoded, extra)
    outputs, gammas = [], []

    def capture(module, args, out):
        d = duals[:, len(outputs)]
        gammas.append(torch.einsum("bti,ei->ebt", args[0].detach().float(), d))
        outputs.append(out.requires_grad_(True))

    with freeze_model(model), ExitStack() as hooks:
        for layer in range(get_num_layers(model)):
            hooks.enter_context(module_hook(tr.down(model, layer), capture))
        logits = model(**batch).logits
        margins = []
        for b, (ids, start) in enumerate(encoded):
            y = ids[0, start:, None]
            f = logits[b, start-1:ids.size(1)-1].float()
            rival = f.detach().scatter(1, y, -torch.inf).max(-1, keepdim=True).indices
            # min(dim) chooses the first worst position at a tie.
            margins.append((f.gather(1, y) - f.gather(1, rival)).flatten().min(0).values)
        for b, ids in enumerate(extra, len(encoded)):
            top = logits[b, ids.numel()-1].float().topk(2).values
            margins.append(top[0] - top[1])
        m0 = torch.stack(margins)
        grads = torch.autograd.grad(m0.sum(), outputs)
        deriv = torch.stack([torch.einsum("ebt,btd->ebd", gamma, g.float())
                             for gamma, g in zip(gammas, grads, strict=True)], 1)
    return m0.detach(), deriv


def collect_request(model, tok, req, quality, prepared, cold):
    pilot.peak(model, reset=True)
    start = tr.clock(model)
    stats, duals = {}, []
    values, stops = {7: [], 4: []}, {7: [], 4: []}
    for adapter, caches in prepared:
        e, hp = adapter.editor, adapter.hp
        cache, d = caches.pop(req.id)
        duals.append(torch.stack([d[l] for l in range(get_num_layers(model))]))
        begin = tr.clock(model)
        train, info = lds.extract(model, tok, req, e, hp, cache, k=K)
        info["jacobian_s"] = tr.clock(model) - begin
        if cold:
            begin = tr.clock(model)
            native = tr.extract_all_layer_first_step(model, tok, req, e, hp, cache, duals=d)
            true = torch.stack([native[l]["g0"] for l in range(len(d))])
            info["raw_row_error"] = lds.relative_error(train.gradient(hp, e, raw=True), true)
            info["parity"] = lds.relative_error(train.gradient(hp, e), true)
            info.update(audit_s=tr.clock(model)-begin, audit_backwards=1)
            if not info["parity"] < 1e-4:
                raise ArithmeticError(f"{req.id}/{e} failed native origin gate: {info}")
        for k in values:
            begin = tr.clock(model)
            v, stop = lds.rollout(train if k == K else train.slice(k), hp, e)
            info[f"rollout_k{k}_s"] = tr.clock(model) - begin
            values[k].append(v)
            stops[k].append(stop)
        stats[e] = info
        del train, cache

    begin = tr.clock(model)
    sub = [p["prompt"] for p in quality["probes"]]
    m0, deriv = deployment(model, tok, req, sub, torch.stack(duals))
    tensors = dict(m0=m0)
    for k in values:
        states = torch.stack(values[k])
        tensors[f"margins_k{k}"] = pilot.project(m0, deriv, states)
        tensors[f"stop_k{k}"] = torch.stack(stops[k]).int()
        if k == K:
            tensors["v_norm_k7"] = states.norm(dim=-1)
    timing = {key: sum(x.get(key, 0.) for x in stats.values()) for key in COMPONENTS}
    timing["deploy_s"] = tr.clock(model) - begin
    arrays = {key: x.detach().cpu().numpy() for key, x in tensors.items()}
    timing["total_s"] = tr.clock(model) - start
    backwards = 1 + sum(x["row_backwards"] + x["joint_backwards"] + x.get("audit_backwards", 0)
                        for x in stats.values())
    return arrays, dict(case_id=req.id, subject=req.subject, target=req.target, prompt=req.prompt,
                        quality=quality, cold=cold, native=stats, timing=timing, peak_mb=pilot.peak(model),
                        deploy_backwards=1, backward_count=backwards)


def validate(a, m, depth):
    case = m["case_id"]
    if (case not in PANELS[m["panel"]] or m["steps"] != list(TIMES) or m["active"] != [K, 4]
            or m["editors"] != list(EDITORS) or m["probes"] != list(PROBES)
            or type(m["cold"]) is not bool or m["deploy_backwards"] != 1
            or set(m["native"]) != set(EDITORS)
            or set(m["setup"]) != {"load_s", "rome_s", "alphaedit_s", "requests", "peak_mb"}
            or type(m["setup"]["requests"]) is not int
            or not 1 <= m["setup"]["requests"] <= len(PANELS[m["panel"]])):
        raise ValueError(f"Invalid metadata for {case}")
    req = request(case)
    if (m["subject"], m["prompt"], m["target"]) != (req.subject, req.prompt, req.target):
        raise ValueError(f"Request mismatch for {case}")
    check_quality(req, m["quality"])
    common = (2, len(TIMES), depth)
    shapes = dict(m0=(7,), margins_k7=(*common, 7), margins_k4=(*common, 7),
                  stop_k7=(2, depth), stop_k4=(2, depth), v_norm_k7=common)
    if a.keys() != shapes.keys():
        raise ValueError(f"Invalid array keys for {case}")
    for key, shape in shapes.items():
        x = a[key]
        stop = key.startswith("stop")
        if (x.shape != shape or x.dtype != (np.int32 if stop else np.float32)
                or not np.isfinite(x).all() or (stop and ((x < 1) | (x > 20)).any())
                or (x.ndim >= 3 and not np.array_equal(x[:, -1], x[:, -2]))):
            raise ValueError(f"Invalid {key} for {case}")
    if (a["v_norm_k7"] < 0).any() or (a["m0"][3:] < 0).any():
        raise ValueError(f"Negative norm or base gap for {case}")
    timing = m["timing"]
    costs = [m["peak_mb"], *timing.values(), *m["setup"].values()]
    count = 1
    for e, s in m["native"].items():
        fields = {"max_target_len", "row_backwards", "joint_backwards", "jacobian_s",
                  "rollout_k7_s", "rollout_k4_s"}
        if m["cold"]:
            fields.update(("audit_s", "audit_backwards", "raw_row_error", "parity"))
        if (set(s) != fields or type(s["max_target_len"]) is not int or s["max_target_len"] < 1
                or s["row_backwards"] != (K+1)*s["max_target_len"] or s["joint_backwards"] not in (0, 1)
                or s.get("audit_backwards", 0) != int(m["cold"])):
            raise ValueError(f"Invalid backward counts for {case}/{e}")
        count += s["row_backwards"] + s["joint_backwards"] + int(m["cold"])
        costs.extend(s[k] for k in COMPONENTS if k != "audit_s" or m["cold"])
        if m["cold"]:
            costs.append(s["raw_row_error"])
            if not 0 <= s["parity"] < 1e-4:
                raise ValueError(f"Invalid parity for {case}/{e}")
    if (count != m["backward_count"] or set(timing) != {*COMPONENTS, "deploy_s", "total_s"}
            or any(not np.isfinite(v) or v < 0 for v in costs)
            or any(timing[k] != sum(s.get(k, 0.) for s in m["native"].values()) for k in COMPONENTS)
            or timing["total_s"] < sum(timing[k] for k in (*COMPONENTS, "deploy_s"))):
        raise ValueError(f"Invalid timing or audit for {case}")
    return a, m


def read(path, expected):
    try:
        a, m = read_npz(path, expected)
        if path.stat().st_size >= 50_000:
            raise ValueError(f"Oversized blind cache {path}")
        return validate(a, m, PHASE7_MODELS[m["model"]].depth)
    except (KeyError, AttributeError, TypeError, IndexError) as exc:
        raise ValueError(f"Malformed blind cache {path}") from exc


def collect(tag, panel, device, resume, out=OUT):
    expected = stamp(tag, panel)
    sources = preflight(tag, panel)
    directory = out / panel / tag
    pending = []
    for case, quality in sources.items():
        path = directory / f"{case}.npz"
        if path.exists():
            if not resume:
                raise FileExistsError(path)
            read(path, dict(expected, quality=quality))
        else:
            pending.append(request(case))
    if not pending:
        return
    start = perf_counter()
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(device)})
    if identity != expected["identity"]:
        raise ValueError("Checkpoint mismatch")
    setup = dict(load_s=tr.clock(model) - start)
    prepared = []
    for e in EDITORS:
        begin = tr.clock(model)
        adapter = RankOneAdapter(e, data.load_hparams(tag, e))
        prepared.append((adapter, adapter.prepare(model, tok, pending)))
        setup[e+"_s"] = tr.clock(model) - begin
    setup.update(requests=len(pending), peak_mb=pilot.peak(model))
    print(tag, panel, setup, flush=True)
    for j, req in enumerate(pending):
        a, m = collect_request(model, tok, req, sources[req.id], prepared, cold=j == 0)
        m.update(expected, setup=setup)
        validate(a, m, PHASE7_MODELS[tag].depth)
        pilot.save(directory / f"{req.id}.npz", a, m)
        print(tag, panel, req.id, m["timing"], m["native"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PHASE7_MODELS, required=True)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    collect(args.model, args.panel, args.device, args.resume, args.out)


if __name__ == "__main__":
    main()
