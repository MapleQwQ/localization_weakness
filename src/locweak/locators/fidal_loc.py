"""FiDAL probing with multiplicative rank-one modulation."""

from contextlib import ExitStack

import torch
import torch.nn.functional as F

from ..model_utils import (answer_log_probs, encode_completion, freeze_model, get_layer_module,
                           get_num_layers, is_conv1d_weight, module_hook)
from ..types import LocalizationResult
from .base import BaseLocator


def module_scores(left_grad, right_grad):
    m, n = left_grad.numel(), right_grad.numel()
    a, b = left_grad.square().sum(), right_grad.square().sum()
    return dict(M=m, N=n, A=a.item(), B=b.item(), legacy_score=(a + b).item() / n,
                eq4_score=a.item() + (m / n) * b.item())


class FiDALLocator(BaseLocator):
    name = "FiDAL"

    def __init__(self, *, steps=5, lr=0.1, seed=42, top_k=1, init_std=0.02, formula="legacy"):
        if formula not in ("eq4", "legacy"):
            raise ValueError("Unknown FiDAL score formula")
        self.formula = formula
        if steps < 1 or lr <= 0 or top_k < 1 or init_std <= 0:
            raise ValueError("FiDAL requires positive steps, learning rate, top_k and initialization scale")
        self.steps, self.lr, self.seed, self.top_k, self.init_std = steps, lr, seed, top_k, init_std

    def _locate(self, model, tokenizer, request, cost):
        ids, start = encode_completion(tokenizer, model, request.prompt, request.target)
        generator = torch.Generator(device=ids.device).manual_seed(self.seed)
        probes = {}

        def register(stack, layer, name, module):
            conv = is_conv1d_weight(module)
            weight = module.weight.detach().T if conv else module.weight.detach()
            left, right = [
                (torch.randn(size, device=weight.device, generator=generator) * self.init_std).requires_grad_()
                for size in weight.shape
            ]
            probes[layer, name] = (left, right)

            def modulate(module, args, output):
                # W * (1 + h w^T) applied as Wx + diag(h) W diag(w)x.
                projected = F.linear(args[0] * right.to(weight.dtype), weight)
                return output + projected * left.to(weight.dtype)

            stack.enter_context(module_hook(module, modulate))

        with ExitStack() as stack, torch.enable_grad():
            stack.enter_context(freeze_model(model))
            for layer in range(get_num_layers(model)):
                for name, module in get_layer_module(model, layer).mlp.named_modules():
                    if isinstance(module, torch.nn.Linear) or is_conv1d_weight(module):
                        register(stack, layer, name, module)
            variables = [vector for pair in probes.values() for vector in pair]
            optimizer = torch.optim.SGD(variables, lr=self.lr)

            def probe():
                optimizer.zero_grad(set_to_none=True)
                logits = model(input_ids=ids, use_cache=False).logits
                (-answer_log_probs(logits, ids, start).mean()).backward()
                cost.backward_passes += 1

            for _ in range(self.steps):
                probe()
                optimizer.step()
            probe()
            stats = {f"{layer}.{name}": module_scores(left.grad, right.grad)
                     for (layer, name), (left, right) in probes.items()}
        scores_by_module = {k: v[self.formula + "_score"] for k, v in stats.items()}
        aggregates = {k: {} for k in ("down@1", "all@1", "layer-sum")}
        for layer in range(get_num_layers(model)):
            values = {name: stats[f"{l}.{name}"]["eq4_score"] for l, name in probes if l == layer}
            down = "down_proj" if "down_proj" in values else "c_proj"
            aggregates["down@1"][layer] = values[down]
            aggregates["all@1"][layer] = max(values.values())
            aggregates["layer-sum"][layer] = sum(values.values())
        scores = {layer: scores_by_module[f"{layer}.{name}"] for layer, name in probes
                  if name in {"down_proj", "c_proj"}}
        selected = tuple(sorted(scores, key=scores.get, reverse=True)[:self.top_k])
        return LocalizationResult(self.name, selected, per_layer_scores=scores, metadata={
            "per_module_fisher": scores_by_module, "layer_score": "W_V empirical Fisher",
            "formula": self.formula, "module_stats": stats, "eq4_layer_scores": aggregates,
            "eq4_picks": {name: max(values, key=values.get) for name, values in aggregates.items()},
            "steps": self.steps, "lr": self.lr, "seed": self.seed, "top_k": self.top_k,
            "init_std": self.init_std,
        })
