"""Integrated gradients on feed-forward neuron activations."""

from collections import Counter

import torch

from ..model_utils import (encode_completion, freeze_model, get_mlp_down_proj_name, get_num_layers,
                           last_token_logits, module_hook)
from ..types import LocalizationResult
from .base import BaseLocator


class KNLocator(BaseLocator):
    name = "KN"

    def __init__(self, steps=20, adaptive_threshold=0.3, refinement_fraction=0.5):
        if steps < 1 or not 0 <= adaptive_threshold < 1 or not 0 <= refinement_fraction < 1:
            raise ValueError("Invalid integrated-gradients configuration")
        self.steps = steps
        self.threshold = adaptive_threshold
        self.refinement = refinement_fraction

    def _locate(self, model, tokenizer, request, cost):
        depth = get_num_layers(model)
        modules = [model.get_submodule(get_mlp_down_proj_name(model, layer)) for layer in range(depth)]
        reference = request.original_target or request.target
        # Optional dedicated localization paraphrases keep outcome paraphrases held out.
        prompts = (request.prompt, *request.metadata.get("localization_paraphrases", ()))
        selected_count = Counter()
        maxima = {layer: [] for layer in range(depth)}
        with freeze_model(model), torch.enable_grad():
            for prompt in prompts:
                ids, start = encode_completion(tokenizer, model, prompt, reference)
                by_layer = []
                for layer, module in enumerate(modules):
                    token_scores = []
                    for idx in range(start, ids.shape[1]):
                        prefix = ids[:, :idx]
                        captured = []

                        def capture(module, args):
                            captured.append(args[0][0, -1].detach().float())

                        with torch.no_grad(), module_hook(module, capture, pre=True):
                            last_token_logits(model, input_ids=prefix)
                        activation = captured[0]
                        alpha = torch.arange(1, self.steps + 1, device=ids.device) / self.steps
                        grad_sum = torch.zeros_like(activation)
                        chunk_size = 4
                        for offset in range(0, self.steps, chunk_size):
                            points = (alpha[offset:offset + chunk_size, None] * activation).requires_grad_()

                            def replace(module, args, _points=points):
                                value = args[0].clone()
                                value[:, -1] = _points.to(value.dtype)
                                return (value, *args[1:])

                            with module_hook(module, replace, pre=True):
                                logits = last_token_logits(model, input_ids=prefix.expand(points.shape[0], -1))
                                objective = logits.softmax(-1)[:, ids[0, idx]].sum()
                                grad, = torch.autograd.grad(objective, points)
                                cost.backward_passes += 1
                            grad_sum.add_(grad.sum(0))
                        token_scores.append(activation * (grad_sum / self.steps))
                    values = torch.stack(token_scores).mean(0)
                    by_layer.append(values)
                    maxima[layer].append(values.max().item())
                cutoff = max(values.max().item() for values in by_layer) * self.threshold
                for layer, values in enumerate(by_layer):
                    indices = (values > max(cutoff, 0)).nonzero().flatten().tolist()
                    selected_count.update((layer, index) for index in indices)
        neurons = {layer: tuple(index for (current, index), count in sorted(selected_count.items())
                               if current == layer and count > len(prompts) * self.refinement)
                   for layer in range(depth)}
        neurons = {layer: indices for layer, indices in neurons.items() if indices}
        scores = {layer: sum(values) / len(values) for layer, values in maxima.items()}
        return LocalizationResult(self.name, tuple(neurons), neurons, scores, {
            "steps": self.steps, "adaptive_threshold": self.threshold,
            "refinement_fraction": self.refinement, "localization_prompt_count": len(prompts),
        })
