"""FiDAL probing with multiplicative rank-one modulation."""

from contextlib import ExitStack

import torch
import torch.nn.functional as F

from ..model_utils import (answer_log_probs, encode_completion, freeze_model, get_layer_module,
                           get_num_layers, is_conv1d_weight, module_hook)
from ..types import LocalizationResult
from .base import BaseLocator


class FiDALLocator(BaseLocator):
    name = "FiDAL"

    def __init__(self, *, steps=5, lr=0.1, seed=42, top_k=1, init_std=0.02):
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
            # FiDAL Eqs. (2), (4), (9) and Algorithm 1, measured after probing.
            scores_by_module = {
                f"{layer}.{name}": (left.grad.square().sum() + right.grad.square().sum()).item() / right.numel()
                for (layer, name), (left, right) in probes.items()
            }
        # The study compares single W_V edits, so rank the FiDAL W_V scores.
        scores = {layer: scores_by_module[f"{layer}.{name}"] for layer, name in probes
                  if name in {"down_proj", "c_proj"}}
        selected = tuple(sorted(scores, key=scores.get, reverse=True)[:self.top_k])
        return LocalizationResult(self.name, selected, per_layer_scores=scores, metadata={
            "per_module_fisher": scores_by_module, "layer_score": "W_V empirical Fisher",
            "steps": self.steps, "lr": self.lr, "seed": self.seed, "top_k": self.top_k,
            "init_std": self.init_std,
        })
