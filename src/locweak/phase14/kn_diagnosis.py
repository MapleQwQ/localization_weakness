"""KN diagnostics on single-token facts. Attribution labels never change the write vector's old token."""

from contextlib import ExitStack
from dataclasses import dataclass

import torch

from ..dsv_prod import editors as ed
from ..dsv_prod import step6_v3_runner as native
from ..editors.rome_editor import rewrite_nll
from ..model_utils import (
    encode_completion,
    freeze_model,
    generate_text,
    get_layer_module,
    get_mlp_down_proj_name,
    get_num_layers,
    module_hook,
    tokenize,
)
from ..weight_guard import WeightGuard
from .stage2 import METRICS

ARMS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "Global-GT")


def truth(req):
    label = req.metadata.get("target_true", req.original_target)
    if not label or (req.original_target and label != req.original_target):
        raise ValueError("Missing or conflicting authorized old fact")
    return label


def single_token(model, tok, req, answer):
    ids, start = encode_completion(tok, model, req.prompt, answer)
    if ids.size(1) != start + 1:
        raise ValueError("Single-token KN diagnosis only")
    return int(ids[0, start])


def labelled_ig(model, tok, prompt, hp, label):
    """Same prompt-last preactivation path and cached strict prefix as ed.kn_ig."""
    batch = tokenize(tok, model, prompt)
    depth = get_num_layers(model)
    name = "mlp.fc_in" if hp.modules[1] == "mlp.fc_out" else "mlp.gate_proj"
    sites = [get_layer_module(model, i).get_submodule(name) for i in range(depth)]
    base = []
    with torch.no_grad(), ExitStack() as hooks:
        for site in sites:
            hooks.enter_context(
                module_hook(site, lambda m, a, h: base.append(h[0, -1].float().clone()))
            )
        cache = model.base_model(**batch, use_cache=True).past_key_values
    cache.crop(-1)
    cache.batch_repeat_interleave(depth * hp.steps)
    base = torch.stack(base)
    scales = torch.linspace(0, 1, hp.steps, device=base.device)
    path = (base[:, None] * scales[None, :, None]).requires_grad_()
    with freeze_model(model), ExitStack() as hooks:
        for i, site in enumerate(sites):

            def patch(module, args, h, i=i):
                out = h.clone()
                out[i * hp.steps : (i + 1) * hp.steps, -1] = path[i].to(h)
                return out

            hooks.enter_context(module_hook(site, patch))
        last = batch.input_ids[:, -1:].expand(depth * hp.steps, -1)
        logits = (
            model(input_ids=last, past_key_values=cache, use_cache=True)
            .logits[:, -1]
            .float()
        )
        grad = torch.autograd.grad(logits.softmax(-1)[:, label].sum(), path)[0]
    attr = base * grad.mean(1)
    if not torch.isfinite(attr).all():
        raise FloatingPointError("Invalid IG")
    return attr


@dataclass
class Arm:
    columns: dict
    vector: torch.Tensor
    label: int

    @property
    def count(self):
        return sum(map(len, self.columns.values()))


def arms(attr, gt, layer, threshold, new, old, greedy, label):
    def cols(row):
        return (row > threshold * row.max()).nonzero().flatten().tolist()

    local = cols(attr[layer])
    v = new - 2 * old
    scores = attr[layer].tolist()
    top = sorted(local, key=lambda j: (-scores[j], j))[:4]
    random = torch.randperm(attr.size(1), generator=torch.Generator().manual_seed(14))[
        : len(local)
    ].tolist()
    multi = {
        i: c
        for i, row in enumerate(gt)
        if (c := (row > threshold * gt.max()).nonzero().flatten().tolist())
    }
    return {
        "A0": Arm({layer: local}, v, greedy),
        "A1": Arm({layer: cols(gt[layer])}, v, label),
        "A2": Arm({layer: local}, new - old, greedy),
        "A3": Arm({layer: local}, 8 * new - old, greedy),
        "A4": Arm({layer: top}, v, greedy),
        "A5": Arm({layer: local}, v / max(1, len(local)) ** 0.5, greedy),
        "A6": Arm({layer: random}, v, greedy),
        "Global-GT": Arm(multi, v, label),
    }


def prepare(model, tok, req, hp, layer, plan):
    new = single_token(model, tok, req, req.target)
    label = single_token(model, tok, req, truth(req))
    attr, greedy = ed.kn_ig(model, tok, req.prompt, hp)
    gt = attr if label == greedy else labelled_ig(model, tok, req.prompt, hp, label)
    emb = model.get_input_embeddings().weight.detach()
    result = arms(
        attr,
        gt,
        layer,
        hp.threshold,
        emb[new].float(),
        emb[greedy].float(),
        greedy,
        label,
    )
    if (
        plan["original_tokens"] != [greedy]
        or plan["local"][layer] != result["A0"].columns[layer]
        or not torch.equal(result["A0"].vector, ed.kn_vector(model, tok, req, plan))
    ):
        raise ValueError("Production KN plan mismatch")
    return result


def target_gradient(model, tok, req, layers):
    """Store only prompt activations and output cotangents, even for a global write."""
    batch = ed.training_batch(model, tok, req)
    x, h = {}, {}
    with freeze_model(model), ExitStack() as hooks:
        for i in layers:

            def capture(m, a, out, i=i):
                x[i] = a[0].detach()[0]
                h[i] = out.requires_grad_(True)

            hooks.enter_context(module_hook(ed.down(model, i), capture))
        nll = rewrite_nll(model(**batch.inputs).logits, batch.rewriting)
        grads = torch.autograd.grad(-nll, [h[i] for i in layers])
    return nll.item(), {i: (x[i], g[0]) for i, g in zip(layers, grads, strict=True)}


def measure(model, tok, req, neighbors, panel, arm, gradient, cached=None):
    before, grads = gradient
    names = {
        i: get_mlp_down_proj_name(model, i) + ".weight" for i in arm.columns or [0]
    }
    first = min(names)
    if cached is None:
        panel.prepare_layer(model, first)
    derivative = activation = 0.0
    with WeightGuard(
        model, names.values(), allow_zero=True, device_snapshot=True
    ) as guard:
        with torch.no_grad():
            for i, cols in arm.columns.items():
                w = model.get_parameter(names[i])
                x, g = grads[i]
                # The final input is the single target token, predicted at -2.
                activation += x[-2, cols].double().sum().item()
                for start in range(0, len(cols), 1024):
                    js = cols[start : start + 1024]
                    orig = w[:, js].float()
                    w[:, js] = (orig + arm.vector[:, None]).to(w)
                    delta = w[:, js].float() - orig
                    derivative += (
                        ((g.T @ x[:, js]).double() * delta.double()).sum().item()
                    )
        norm = guard.measure()
        if cached is None:
            values = native.evaluate_factual_batched(model, tok, req, neighbors)
            kr, _, _ = panel.evaluate_kr(model, edited_layer=first)
            values.update(
                kr=kr,
                h_score=native.compute_empirical_h(
                    values["eff"], values["gen"], values["loc"], kr
                ),
            )
            after = native.compute_target_nll(model, tok, req.prompt, req.target)
        else:
            if abs(cached["param_update_norm"] - norm) > 1e-6 * max(1, norm) or cached[
                "layers"
            ] != list(arm.columns):
                raise ValueError("KN action differs from cached endpoint")
            values = cached
            after = cached["nll_after"]
        prompts = [
            req.prompt,
            *req.generalization_prompts,
            *(req.locality[j][0] for j in neighbors),
        ]
        completion = generate_text(model, tok, prompts, 12, use_cache=True)[0]
    if not guard.weight_restored:
        raise AssertionError("KN restoration failed")
    return dict(
        **{k: values[k] for k in METRICS},
        n_cols=arm.count,
        layers=list(arm.columns),
        ig_label=arm.label,
        update_norm=norm,
        nll_before=before,
        nll_after=after,
        directional_derivative=derivative,
        activation_sum=activation,
        completion=completion,
        cached=cached is not None,
        weight_restored=True,
    )
