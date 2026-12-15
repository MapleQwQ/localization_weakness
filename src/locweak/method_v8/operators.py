"""Frozen editor operators and exact step-one displacements."""

from contextlib import ExitStack, contextmanager
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import torch

from ..editors.rome_editor import ROMEEditor, rewrite_batch, rewrite_key, rewrite_nll
from ..empirical.alphaedit_editor import _basis
from ..model_utils import (
    encode_completion,
    freeze_model,
    get_layer_module,
    get_mlp_down_proj_name,
    hidden,
    module_hook,
    replace_hidden,
)
from ..types import LocalizationResult
from .data import check


def down(model, layer):
    return model.get_submodule(get_mlp_down_proj_name(model, layer))


def operators(model, tok, request, editor, layers, *, factors=None):
    check(request)
    cache = editor.w0_cache(model, tok, request, layers)
    means, duals, scales = {}, {}, {}
    for l in layers:
        if isinstance(editor, ROMEEditor):
            keys = torch.stack(cache["keys"][l])
            key, denom = rewrite_key(keys, l, editor.hparams, factor=None if factors is None else factors[l])
            if denom.abs() < 1e-8:
                raise ValueError("Singular ROME operator")
            means[l], duals[l], scales[l] = keys.mean(0), key / denom, denom
            torch.testing.assert_close(keys[0] @ duals[l], denom.new_ones(()), atol=1e-4, rtol=0)
        else:
            k = cache["keys"][l]
            path = Path(editor.hparams.cov_cache_dir) / f"null_u_layer_{l}.pt"
            basis = (_basis(path, k.device, path.stat().st_mtime_ns) if factors is None
                     else factors[l].to(k.device, non_blocking=True))
            u = basis @ (basis.T @ k)
            means[l], duals[l], scales[l] = k, u / (editor.hparams.l2 + k @ u), 1
    return SimpleNamespace(cache=cache, means=means, duals=duals, scales=scales, editor=editor)


def one_step(model, tok, request, op):
    check(request)
    cache, hp = op.cache, op.editor.hparams
    rewriting = [encode_completion(tok, model, p, request.target) for p in cache["prompts"]]
    # Retain the reference batch shape for identical kernel selection.
    batch = rewrite_batch(tok, rewriting, cache["kl_inputs"]["input_ids"])
    pos = [*cache["positions"], cache["kl_position"]]
    rows = torch.arange(len(pos), device=batch["input_ids"].device)
    variables, radii = {}, {}
    rome = isinstance(op.editor, ROMEEditor)
    with ExitStack() as stack, freeze_model(model), torch.enable_grad():
        for l in op.duals:
            initial = cache["outputs"][l][0] if rome else cache["layer_outputs"][l]
            radii[l] = initial.norm().clamp_min(1e-6 if rome else 1e-12) * hp.clamp_norm_factor
            delta = variables[l] = torch.zeros_like(initial, requires_grad=True)

            def insert(module, args, output, d=delta):
                states = hidden(output).clone()
                if rome:
                    states[rows, pos] += d.to(states.dtype)
                else:
                    states[rows, pos] = (states[rows, pos].float() + d).to(states.dtype)
                return replace_hidden(output, states)

            stack.enter_context(
                module_hook(down(model, l) if rome else get_layer_module(model, l), insert)
            )
        logits = model(**batch).logits
        loss = rewrite_nll(logits, rewriting)
        if not rome:
            # AlphaEdit computes KL even on step zero. Finite precision and different
            # padding can leave a residual, especially on a rewrite-disconnected layer.
            current = logits[-1:, pos[-1]].float().log_softmax(-1)
            loss = loss + hp.kl_factor * torch.nn.functional.kl_div(
                cache["kl_distr_init"], current, reduction="batchmean", log_target=True
            )
        gradients = torch.autograd.grad(loss, tuple(variables.values()))
    result = {}
    for l, g in zip(variables, gradients, strict=True):
        step = -hp.v_lr * g / (g.abs() + 1e-8)
        result[l] = step * (radii[l] / step.norm().clamp_min(1e-12)).clamp_max(1)
    return result


@contextmanager
def full_edit(model, tok, request, op, layer):
    check(request)
    editor = copy(op.editor)
    rome = isinstance(editor, ROMEEditor)
    method = "rank_one" if rome else "compute_delta"
    original = getattr(editor, method)
    captured = []

    def capture(*args, **kwargs):
        module, key, value = original(*args, **kwargs)
        captured.append(value * op.scales[layer])
        return module, key, value

    setattr(editor, method, capture)
    cache_key = "_w0_rome_cache" if rome else "_w0_alphaedit_cache"
    adapter = SimpleNamespace(
        prompt=request.prompt,
        subject=request.subject,
        target=request.target,
        metadata={cache_key: op.cache},
    )
    with editor.edit(
        model, tok, adapter, LocalizationResult("audit", (layer,)), allow_zero=True
    ) as record:
        yield captured[0], record
    if not record.weight_restored:
        raise RuntimeError("Base weight restoration failed")
