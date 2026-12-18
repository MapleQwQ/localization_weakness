"""Live capped-20 ROME and AlphaEdit forecasts using their native W0 key operators."""

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch

from ..editors.rome_editor import ROMEEditor, rewrite_batch, rewrite_key
from ..empirical.alphaedit_editor import SingleLayerAlphaEditEditor, _basis
from ..model_utils import (
    encode_completion,
    freeze_model,
    get_num_layers,
    module_hook,
    tokenize,
)
from .bank import EXAMPLES, contexts
from .core import locate_subject_last, profile, subject_span
from .dynamics import down, rank_training, rollout


@torch.no_grad()
def bank_keys(model, tok):
    batch = tokenize(tok, model, [q for _, q in EXAMPLES], padding=True, padding_side="right")
    positions = [locate_subject_last(tok, q, s) for s, q in EXAMPLES]
    keys = []
    with ExitStack() as stack:
        for i in range(get_num_layers(model)):

            def capture(module, args):
                keys.append(args[0][range(len(positions)), positions].float())

            stack.enter_context(module_hook(down(model, i), capture, pre=True))
        model.base_model(**batch, use_cache=False)
    return torch.stack(keys).double().unflatten(1, (48, 3))


@torch.no_grad()
def direction(cache, layer, hp, editor):
    keys = cache["keys"][layer]
    if editor == "rome":
        d, scale = rewrite_key(torch.stack(keys), layer, hp)
        return d / scale if scale.abs() >= 1e-8 else torch.full_like(d, torch.nan)
    path = Path(hp.cov_cache_dir) / f"null_u_layer_{layer}.pt"
    basis = _basis(path, keys.device, path.stat().st_mtime_ns)
    u = basis @ (basis.T @ keys.float())
    return u / (hp.l2 + keys.float().dot(u))


@torch.enable_grad()
def locate(model, tok, req, editor, hp, bank=None):
    editor = editor.lower()
    native = {"rome": ROMEEditor, "alphaedit": SingleLayerAlphaEditEditor}[editor](hp)
    if locate_subject_last(tok, req.prompt, req.subject) is None:
        return {"status": "unsupported_missing_subject", "anchor": None}
    left, right = subject_span(req.prompt, req.subject)
    req = replace(req, subject=req.prompt[left:right])
    layers = range(get_num_layers(model))
    cache = native.w0_cache(model, tok, req, layers)
    ds = torch.stack([direction(cache, i, hp, editor) for i in layers])
    train, _ = rank_training(model, tok, req, editor, hp, cache)
    z = rollout(train, hp, editor, (20,), horizon=20)[0][-1]
    prompts = contexts(req.prompt)
    pos = [locate_subject_last(tok, p, req.subject) for p in prompts]
    encoded = [encode_completion(tok, model, p, req.target) for p in prompts]
    outputs, keys = [], []
    with freeze_model(model), ExitStack() as stack:
        for i in layers:

            def capture(module, args, out):
                keys.append(args[0].detach().float())
                outputs.append(out.requires_grad_(True))

            stack.enter_context(module_hook(down(model, i), capture))
        logits = model(**rewrite_batch(tok, encoded)).logits
        margins = []
        for b, (ids, start) in enumerate(encoded):
            y = ids[0, start:, None]
            f = logits[b, start - 1 : ids.size(1) - 1].float()
            rival = f.detach().scatter(1, y, -torch.inf).argmax(-1, keepdim=True)
            margins.append((f.gather(1, y) - f.gather(1, rival)).flatten().min(0).values)
        margins = torch.stack(margins)
        grad = torch.stack(torch.autograd.grad(margins.sum(), outputs)).float()
    x = torch.stack(keys)
    gamma = torch.einsum("lqti,li->lqt", x, ds)
    shift = torch.einsum("lqtd,lqt,ld->lq", grad, gamma, z)
    gain = (margins.detach() + shift).double().sigmoid().mean(1)
    phi = torch.einsum("lqd,ld->lq", x[:, range(3), pos].double(), ds.double())
    bank = bank_keys(model, tok) if bank is None else bank
    noise = torch.einsum("lmqd,ld->lmq", bank - bank[:, :, :1], ds.double())
    sigma = (noise - noise.mean(-1, keepdim=True)).square().mean((1, 2)).sqrt()
    return profile(*(v.cpu().numpy() for v in (phi[:, 0].abs(), phi, sigma, gain)))
