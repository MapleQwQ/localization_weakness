"""One right-padded deployment batch and one reverse pass for all eleven margins."""

from contextlib import ExitStack
from dataclasses import dataclass

import torch

from ..editors.rome_editor import rewrite_batch
from ..model_utils import (
    encode_completion,
    freeze_model,
    get_layer_module,
    hidden,
    module_hook,
    replace_hidden,
    tokenize,
)
from . import adapters as ds
from . import editors as ed
from .bank import contexts
from .core import locate_subject_last, nullable
from .covariance import clock, dual
from .espe import det_sub4, selections


@dataclass
class Batch:
    inputs: dict
    encoded: list
    subjects: list

    @classmethod
    def build(cls, model, tok, req, sub):
        if len(sub) != 4:
            raise ValueError("Expected four frozen substitutions")
        prompts = contexts(req.prompt)
        encoded = [encode_completion(tok, model, q, req.target) for q in prompts]
        extra = [tokenize(tok, model, q).input_ids[0] for q in (*det_sub4(req), *sub)]
        return cls(
            rewrite_batch(tok, encoded, extra),
            encoded,
            [locate_subject_last(tok, q, req.subject) for q in prompts],
        )

    @torch.no_grad()
    def contrasts(self, logits):
        """Freeze the first worst token and rival, or the prompt-last top pair, at W0."""
        columns, high, low = [], [], []
        for b, (ids, start) in enumerate(self.encoded):
            y = ids[0, start:, None]
            f = logits[b, start - 1 : ids.size(1) - 1].float()
            rival = f.scatter(1, y, -torch.inf).argmax(-1, keepdim=True)
            j = (f.gather(1, y) - f.gather(1, rival)).flatten().argmin()
            columns.append(start - 1 + j)
            high.append(y[j, 0])
            low.append(rival[j, 0])
        last = self.inputs["attention_mask"][3:].sum(1) - 1
        # Match the R6 vector topk tie convention even in low precision.
        top = torch.stack([logits[b, j].float().topk(2).indices for b, j in enumerate(last, 3)])
        return (
            torch.cat([torch.stack(columns), last]),
            torch.cat([torch.stack(high), top[:, 0]]),
            torch.cat([torch.stack(low), top[:, 1]]),
        )


def margins(logits, contrasts):
    col, high, low = contrasts
    rows = torch.arange(len(col), device=col.device)
    return logits[rows, col, high].float() - logits[rows, col, low].float()


@torch.enable_grad()
def deployment(model, tok, req, configs, bank, sub):
    batch = Batch.build(model, tok, req, sub)
    with freeze_model(model), ds.trace(model, configs) as (raw, outputs):
        logits = model(**batch.inputs).logits
        contrasts = batch.contrasts(logits)
        m = margins(logits, contrasts)
        g = ds.vjp(m.sum(), outputs)
        x = {name: torch.stack(values).float() for name, values in raw.items()}
    last = [start - 1 for _, start in batch.encoded]
    pos = {name: last if name == ds.BLOCK else batch.subjects for name in x}
    return ds.Probes(x, g, pos, bank.keys, m.detach(), batch.inputs), contrasts


@torch.no_grad()
def window_deltas(probes, hp, duals, z, editor, anchor):
    """Independently replay a single frozen command for the forward-difference audit."""
    m = hp.modules[1]
    layers = hp.layers(anchor, len(z))
    command = z[layers[-1]]
    delivered = torch.zeros_like(command)
    responses = torch.einsum("lqti,li->lqt", probes.x[m], duals)
    changes = {}
    for _ in range(hp.max_iterations - 1 if editor == "NSE" else 1):
        if editor == "NSE" and not hp.gate(command - delivered):
            break
        for j, layer in enumerate(layers):
            value = ed.share(command - delivered, hp.width - j, editor)
            delta = responses[layer, ..., None] * value
            changes[layer, m] = changes.get((layer, m), 0) + delta
            delivered = delivered + delta[0, probes.pos[m][0]]
    return changes


@torch.no_grad()
def difference(model, probes, contrasts, changes, eps=1e-3):
    """Perturb outputs simultaneously with fixed W0 displacements at every token."""
    with ExitStack() as stack:
        for (layer, site), delta in changes.items():
            block = get_layer_module(model, layer)
            module = block if site == ds.BLOCK else block.get_submodule(site)

            def inject(module, args, output, delta=delta):
                h = hidden(output)
                return replace_hidden(output, (h.float() + eps * delta).to(h))

            stack.enter_context(module_hook(module, inject))
        shifted = margins(model(**probes.batch).logits, contrasts)
    return (shifted - probes.margins) / eps


def fidelity(model, probes, contrasts, hp, duals, z, action, editor, anchor):
    changes = window_deltas(probes, hp, duals, z, editor, anchor)
    pred = action.shift[anchor]
    explicit = sum(
        ((probes.g[m][layer] * delta).sum((-1, -2)) for (layer, m), delta in changes.items()),
        torch.zeros_like(pred),
    )
    fd = difference(model, probes, contrasts, changes)
    return {
        "anchor": anchor,
        "eps": 1e-3,
        "dtype": str(model.dtype),
        "vjp": pred.tolist(),
        "fd": fd.tolist(),
        "explicit_contraction_max_error": float((pred - explicit).abs().max()),
        "max_abs_error": float((pred - fd).abs().max()),
        "zero_direction": not any(bool(delta.any()) for delta in changes.values()),
        "relative_l2": float((pred - fd).norm() / pred.norm().clamp_min(1e-12)),
    }


def profile(action, probes, plan=None):
    a, phi, sigma, _ = action.components(probes.margins)
    if plan is not None:
        a[:] = [float(bool(v)) for v in plan["local"]]
    shift = action.shift.detach()
    m = (probes.margins[:3] + shift[:, :3]).cpu().numpy()
    d = {"DetSub4": shift[:, 3:7].cpu().numpy(), "Sub4": shift[:, 7:].cpu().numpy()}
    choices = selections(a, phi, sigma, m, d)
    return {
        "A": nullable(a),
        "phi_pos": nullable(phi),
        "sigma_ctx": nullable(sigma),
        "m_pos": nullable(m),
        "d_sub": {k: nullable(v) for k, v in d.items()},
        "picks": {k: v.anchor for k, v in choices.items()},
        "status": {k: v.status for k, v in choices.items()},
    }


def locate(model, tok, req, configs, bank, moments, templates, preservation, plan, sub, *, audit=False):
    device = ds.device_of(model)
    start = clock(device)
    origin = ds.extract(model, tok, req, configs, templates)
    deploy = clock(device)
    probes, contrasts = deployment(model, tok, req, configs, bank, sub)
    ready = clock(device)
    result, solved = {}, {}
    for name, hp in configs.items():
        begin = clock(device)
        timing = {}
        if name == "FT":
            action = ds.ft_adam_action(origin, probes, hp)
        elif name == "LoRA":
            action = ds.lora_action(origin, probes, hp, req.id)
        elif name == "KN":
            action = ds.kn_action(probes, hp.modules[1], plan, ed.kn_vector(model, tok, req, plan))
        elif name == "UnKE-k10":
            z = ds.command(origin.residual[name], hp)
            action = ds.unke_action(model, tok, req, hp, z, preservation, probes, bank, timing)
        elif name in ("MEMIT", "PMET", "NSE"):
            z = ds.pmet_command(origin, hp) if name == "PMET" else ds.command(origin.residual["window"], hp)
            key = hp.mass, hp.mom2
            if key not in solved:
                solve = clock(device)
                solved[key] = torch.stack(
                    [dual(c, k, hp, timing)[0] for c, k in zip(moments, origin.keys, strict=True)]
                )
                timing["dual_s"] = clock(device) - solve
            action = ds.window_action(probes, hp.modules[1], solved[key], z, hp, name)
        else:
            raise ValueError(name)
        row = profile(action, probes, plan if name == "KN" else None)
        timing["solver_s"] = clock(device) - begin
        if name == "NSE":
            norms = action.command.norm(dim=-1)
            row["gate"] = {
                "norms": norms.tolist(),
                "lower": hp.lower_bound,
                "upper": hp.upper_bound,
                "low": int((norms <= hp.lower_bound).sum()),
                "high": int((norms >= hp.upper_bound).sum()),
            }
        if audit and name in ("MEMIT", "PMET", "NSE"):
            check = clock(device)
            # Largest predicted vector avoids testing a closed gate whenever possible.
            anchor = int(action.shift.norm(dim=1).argmax())
            row["fidelity"] = fidelity(model, probes, contrasts, hp, solved[key], z, action, name, anchor)
            timing["audit_s"] = clock(device) - check
        result[name] = dict(**row, timing=timing)
        del action
    return {
        "case_id": req.id,
        "decisions": result,
        "origin_s": deploy - start,
        "deployment_s": ready - deploy,
        "wall_s": clock(device) - start,
        "m0": probes.margins.tolist(),
    }
