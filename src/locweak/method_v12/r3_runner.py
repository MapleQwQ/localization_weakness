"""Collect W0 DROL caches per panel and model, or analyze frozen caches offline."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from ..editors.rome_editor import rewrite_batch, rewrite_nll
from ..empirical.config import (PHASE7_MODELS, RESULTS_DIR, alphaedit_config_for,
                                load_model_bf16, rome_config_for)
from ..method_v9.trajectory import clock, down
from ..model_utils import (encode_completion, freeze_model, get_layer_module, get_num_layers,
                           hidden, module_hook)
from . import r2_probes as probes, r3_bank as bank
from .adapters import RankOneAdapter
from .functional import margin
from .probes import PANELS, request
from .r2_runner import read as read_npz
from .runner import EDITORS, OUT as PHASE12, save

OUT = PHASE12 / "r3"


def stamp(tag, panel, with_descent=True):
    digest = sha256()
    for name in ("adapters", "functional", "r2_probes", "r3_bank", "r3_runner", "r3_drol"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return dict(model=tag, panel=panel, editors=list(EDITORS), signature=digest.hexdigest(),
                with_descent=with_descent)


def read(path, expected):
    arrays, meta = read_npz(path, expected)
    e, depth = len(EDITORS), arrays["phi_pos"].shape[1]
    shapes = dict(phi_pos=(e, depth, 3), psi_neg_sub=(e, depth, 4), sigma_univ20=(e, depth),
                  sigma_bg8=(e, depth), sigma_self=(e, depth), sigma_loo20=(e, 20, depth),
                  sigma_loo8=(e, 8, depth))
    if meta["with_descent"]:
        shapes["bare_descent_ok"] = (e, depth)
    if arrays.keys() != shapes.keys() or any(arrays[k].shape != v for k, v in shapes.items()):
        raise ValueError(f"Malformed cache {path}")
    return arrays, meta


@torch.no_grad()
def substitutions(model, tok, req):
    """Keep the Round 2 greedy target-collision check, batching candidate forwards."""
    left, right = probes.subject_span(req.prompt, req.subject)
    line = probes.generate(model, tok, req.subject)
    ids, start = encode_completion(tok, model, req.prompt, req.target)
    target = int(ids[0, start])

    def candidates():
        for source, entity in probes.candidates(req.subject, line):
            prompt = req.prompt[:left] + entity + req.prompt[right:]
            try:
                probes.subject_span(prompt, entity)
            except ValueError:
                continue
            yield source, entity, prompt

    stream = candidates()
    accepted, records, collisions = [], [], 0
    while len(accepted) < 4:
        batch = list(islice(stream, 4 - len(accepted)))
        if not batch:
            raise ValueError(f"Fewer than four verified substitutions for {req.id}")
        keys, greedy = bank.capture_keys(model, tok, [(s, q) for _, s, q in batch], greedy=True)
        for j, (source, entity, prompt) in enumerate(batch):
            if greedy[j] == target:
                collisions += 1
                continue
            accepted.append(keys[:, j])
            records.append(dict(source=source, subject=entity, prompt=prompt, old_id=greedy[j]))
    return torch.stack(accepted, dim=1), dict(probes=records, collisions=collisions)


def bare_descent(model, tok, req, adapters, caches, duals):
    """One joint VJP with independent rows for bare margin and native step-zero losses.

    Each native gradient is read only at its own injection sites and rows.
    The bare row contracts the resulting rank-one update over *all* tokens.
    """
    bare = encode_completion(tok, model, req.prompt, req.target)
    rewriting = [[encode_completion(tok, model, q, req.target) for q in c["prompts"]]
                 for c in caches]
    alpha = caches[1]
    batch = rewrite_batch(tok, [bare, *rewriting[0], *rewriting[1]], alpha["kl_inputs"]["input_ids"])
    keys, outputs, blocks = [], [], []

    def mlp(module, args, output):
        keys.append(args[0][0].detach().float())
        outputs.append(output.requires_grad_(True))

    def block(module, args, output):
        blocks.append(hidden(output))

    depth = get_num_layers(model)
    with torch.enable_grad(), freeze_model(model), ExitStack() as hooks:
        for layer in range(depth):
            hooks.enter_context(module_hook(down(model, layer), mlp))
            hooks.enter_context(module_hook(get_layer_module(model, layer), block))
        z = model(**batch).logits
        ids, start = bare
        objective = margin(z[0, start-1:ids.size(1)-1].float(), ids[0, start:]).mean()
        offset = 1
        for group in rewriting:
            objective = objective + rewrite_nll(z[offset:offset+len(group)], group)
            offset += len(group)
        logp = z[-1:, alpha["kl_position"]].float().log_softmax(-1)
        objective = objective + adapters[1].hp.kl_factor * F.kl_div(
            alpha["kl_distr_init"], logp, reduction="batchmean", log_target=True)
        grads = torch.autograd.grad(objective, [*outputs, *blocks])

    # First Adam step from zero. Weight decay has zero derivative at the origin.
    # A positive radial clamp cannot change a strict sign.
    directions = []
    offset = 1
    for adapter, cache, group in zip(adapters, caches, (grads[:depth], grads[depth:]), strict=True):
        positions = list(cache["positions"])
        if adapter.editor == "alphaedit":
            positions.append(cache["kl_position"])
        rows = torch.arange(offset, offset + len(positions), device=z.device)
        pos = torch.tensor(positions, device=z.device)
        values = torch.stack([g[rows, pos] for g in group])
        # ROME casts delta before broadcasting, AlphaEdit adds in float32.
        grad = values.sum(1).float() if adapter.editor == "rome" else values.float().sum(1)
        directions.append(-adapter.hp.v_lr * grad / (grad.abs() + 1e-8))
        offset += len(positions)
    phi = torch.einsum("ltd,eld->elt", torch.stack(keys), duals)
    adjoint = torch.stack([g[0].float() for g in grads[:depth]])
    response = torch.einsum("lth,elh->elt", adjoint, torch.stack(directions))
    return (phi * response).sum(-1) > 0


def collect_request(model, tok, req, adapters, prepared, universal, *, with_descent=True):
    start = clock(model)
    caches, vectors = zip(*prepared, strict=True)
    duals = torch.stack([torch.stack([v[l] for l in range(get_num_layers(model))]) for v in vectors])
    positive = bank.capture_keys(model, tok, [(req.subject, q) for q in bank.contexts(req.prompt)])
    fields = universal.sigmas(duals)
    fields["phi_pos"] = torch.einsum("lqd,eld->elq", positive, duals)
    own = bank.Bank.from_keys(positive[:, None])
    fields["sigma_self"] = own.entity_variances(duals)[:, 0].sqrt()
    arrays = {k: v.cpu().numpy() for k, v in fields.items()}
    ready = clock(model)
    negative, quality = substitutions(model, tok, req)
    arrays["psi_neg_sub"] = torch.einsum("lqd,eld->elq", negative, duals).abs().cpu().numpy()
    forward = clock(model)
    timing = dict(drol=ready-start, sub=forward-ready, forward=forward-start)
    if with_descent:
        ok = bare_descent(model, tok, req, adapters, caches, duals)
        arrays["bare_descent_ok"] = ok.cpu().numpy()
        timing["descent"] = clock(model) - forward
        timing["drol_descent"] = timing["drol"] + timing["descent"]
    return arrays, dict(case_id=req.id, timing=timing, quality=quality)


def collect(tag, panel, directory, device, resume, with_descent=True):
    directory = directory / tag
    expected = stamp(tag, panel, with_descent)
    requests = []
    for i in PANELS[panel]:
        path = directory / f"{i}.npz"
        if path.exists():
            if not resume:
                raise FileExistsError(f"{path} exists, use --resume")
            _, meta = read(path, expected)
            expected.update(identity=meta["identity"])
        else:
            requests.append(request(i))
    if not requests:
        return
    begin = perf_counter()
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(device)})
    if expected.get("identity", identity) != identity:
        raise ValueError("Changed checkpoint")
    expected.update(identity=identity)
    loaded = clock(model)
    universal = bank.capture_bank(model, tok)
    setup = dict(load=loaded-begin, bank=clock(model)-loaded)
    cov = RESULTS_DIR / "cov_cache" / tag
    adapters = [RankOneAdapter("rome", rome_config_for(tag, cov)),
                RankOneAdapter("alphaedit", alphaedit_config_for(tag, cov))]
    prepared = []
    for adapter in adapters:
        start = clock(model)
        prepared.append(adapter.prepare(model, tok, requests))
        setup[adapter.editor] = clock(model)-start
    for j, req in enumerate(requests):
        arrays, meta = collect_request(model, tok, req, adapters, [p.pop(req.id) for p in prepared],
                                       universal, with_descent=with_descent)
        meta.update(expected, setup=setup, setup_requests=len(requests), cold=j == 0)
        save(directory / f"{req.id}.npz", arrays, meta)
        print(f"{tag} {panel} {req.id} {j+1}/{len(requests)} {meta['timing']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("collect")
    run.add_argument("--model", choices=PHASE7_MODELS, required=True)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--resume", action="store_true")
    descent = run.add_mutually_exclusive_group()
    descent.add_argument("--with-descent", action="store_true", default=True)
    descent.add_argument("--no-descent", dest="with_descent", action="store_false",
                         help="Pure forward collection, omit DROL-Descent")
    analyze = commands.add_parser("analyze")
    for sub in (run, analyze):
        panels = list(PANELS) + (["dev80"] if sub is analyze else [])
        sub.add_argument("--panel", choices=panels, default="fresh20")
        sub.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    directory = args.out / args.panel
    if args.command == "collect":
        collect(args.model, args.panel, directory, args.device, args.resume, args.with_descent)
    else:
        from .r3_evaluate import analyze_panel
        return analyze_panel(args.panel, directory)


if __name__ == "__main__":
    main()
