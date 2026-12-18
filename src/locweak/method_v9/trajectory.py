"""Exact editor trajectories. Step numbers count completed Adam updates."""
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from ..editors.rome_editor import ROMEEditor, rewrite_batch, rewrite_key, rewrite_nll
from ..empirical.alphaedit_editor import SingleLayerAlphaEditEditor, _basis
from ..model_utils import (device_of, encode_completion, freeze_model, get_layer_module,
                           get_mlp_down_proj_name, get_num_layers, hidden, module_hook, replace_hidden)


def clock(model):
    device = device_of(model)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def down(model, layer):
    return model.get_submodule(get_mlp_down_proj_name(model, layer))


def w0_cache(model, tokenizer, request, editor_name, hp):
    editor = {"rome": ROMEEditor, "alphaedit": SingleLayerAlphaEditEditor}[editor_name](hp)
    return editor.w0_cache(model, tokenizer, request, range(get_num_layers(model)))


@torch.no_grad()
def extract_editor_dual(model, tokenizer, request, layer, editor_name, hp, base_cache):
    if base_cache is None:
        base_cache = w0_cache(model, tokenizer, request, editor_name, hp)
    keys = base_cache["keys"][layer]
    if editor_name == "rome":
        direction, scale = rewrite_key(torch.stack(keys), layer, hp)
        if scale.abs() < 1e-8:
            raise ValueError("Singular ROME projection")
        return direction / scale
    if editor_name != "alphaedit":
        raise ValueError(editor_name)
    k = keys.float()
    path = Path(hp.cov_cache_dir) / f"null_u_layer_{layer}.pt"
    basis = _basis(path, k.device, path.stat().st_mtime_ns)
    u = basis @ (basis.T @ k)
    return u / (hp.l2 + k.dot(u))


def _optimize(model, tokenizer, request, layers, editor_name, hp, cache, checkpoints, terminal):
    """Multiple insertion sites are valid together only at the common origin."""
    if len(layers) > 1 and (terminal or max(checkpoints) != 1):
        raise ValueError("Joint trajectories diverge after step one")
    if editor_name not in ("rome", "alphaedit") or min(checkpoints) < 1:
        raise ValueError("Invalid editor or checkpoint")
    start = clock(model)
    rome = editor_name == "rome"
    rewriting = [encode_completion(tokenizer, model, p, request.target) for p in cache["prompts"]]
    batch = rewrite_batch(tokenizer, rewriting, cache["kl_inputs"]["input_ids"])
    pos = [*cache["positions"], cache["kl_position"]]
    rows = torch.arange(len(pos), device=device_of(model))
    deltas, norms, adam, clipped = {}, {}, {}, {}
    result = {l: {"diagnostics": {}} for l in layers}

    def capture(label, stopped=None):
        # Loss is from the last reference loss evaluation. Do not add extra forwards.
        elapsed = clock(model) - start
        for l, d in deltas.items():
            result[l][f"delta_{label}"] = d.detach().clone()
            result[l]["diagnostics"][str(label)] = dict(
                loss_nll=nll.item(), loss_kl=kl.item(), loss_step=step,
                delta_norm=d.detach().norm().item(), clipped=bool(clipped[l]),
                stopped_step=stopped, opt_time_s=elapsed)

    updates = 0
    with ExitStack() as hooks, freeze_model(model), torch.enable_grad():
        for l in layers:
            initial = cache["outputs"][l][0] if rome else cache["layer_outputs"][l]
            norms[l] = initial.norm().clamp_min(1e-6 if rome else 1e-12)
            delta = deltas[l] = torch.zeros_like(initial, requires_grad=True)
            adam[l] = torch.optim.Adam([delta], lr=hp.v_lr)
            clipped[l] = False

            def insert(module, args, output, d=delta):
                states = hidden(output).clone()
                if rome:
                    states[rows, pos] += d.to(states.dtype)
                else:
                    states[rows, pos] = (states[rows, pos].float() + d).to(states.dtype)
                return replace_hidden(output, states)

            site = down(model, l) if rome else get_layer_module(model, l)
            hooks.enter_context(module_hook(site, insert))

        for step in range(hp.v_num_grad_steps):
            for opt in adam.values():
                opt.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            loss = nll = rewrite_nll(logits, rewriting)
            kl = loss.new_zeros(())
            if step or not rome:
                current = logits[-1:, pos[-1]].float().log_softmax(-1)
                kl = F.kl_div(cache["kl_distr_init"], current, reduction="batchmean", log_target=True)
                loss = loss + hp.kl_factor * kl
                for l, d in deltas.items():
                    loss = loss + hp.v_weight_decay * d.norm() / norms[l].square()
            final_read = not rome and step == hp.v_num_grad_steps - 1
            if step and (final_read or loss.item() < hp.v_stop_loss):
                break
            loss.backward()
            if step == 0:
                for l, d in deltas.items():
                    result[l]["g0"] = d.grad.detach().clone()
            if final_read:  # AlphaEdit configured for a single loss read.
                break
            for l, d in deltas.items():
                adam[l].step()
                with torch.no_grad():
                    scale = hp.clamp_norm_factor * norms[l] / d.norm().clamp_min(1e-12)
                    clipped[l] = scale < 1
                    d.mul_(scale.clamp_max(1))
            updates += 1
            if updates in checkpoints:
                capture(updates)
            if not terminal and updates == max(checkpoints):
                break

        stopped = updates if terminal or updates < max(checkpoints) else None
        for k in checkpoints:
            if k > updates:
                capture(k, updates)
        if terminal:
            capture("final", updates)
        for item in result.values():
            item["stopped_step"] = stopped
    return result


def run_trajectory_checkpoints(model, tokenizer, request, layer, editor_name, hp, base_cache,
                               checkpoints=(1, 3, 5), run_to_terminal=False):
    cache = base_cache or w0_cache(model, tokenizer, request, editor_name, hp)
    return _optimize(model, tokenizer, request, [layer], editor_name, hp, cache,
                     checkpoints, run_to_terminal)[layer]


def extract_all_layer_first_step(model, tokenizer, request, editor_name, hp, base_cache, *, duals=None):
    layers = range(get_num_layers(model))
    cache = base_cache or w0_cache(model, tokenizer, request, editor_name, hp)
    result = _optimize(model, tokenizer, request, layers, editor_name, hp, cache, (1,), False)
    for l in layers:
        result[l]["d_l"] = (duals[l] if duals is not None else
                            extract_editor_dual(model, tokenizer, request, l, editor_name, hp, cache))
    return result
