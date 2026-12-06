from contextlib import ExitStack

import torch

from ..model_utils import (get_layer_module, get_num_layers, last_token_logits, module_hook,
                           subject_tokens, tokenize)
from ..types import LocalizationResult
from .base import BaseLocator


class ROMECTLocator(BaseLocator):
    name = "ROME-CT"

    def __init__(self, samples=10, window=10, noise_scale=None, seed=42):
        if samples < 1 or window < 1:
            raise ValueError("samples and window must be positive")
        self.samples = samples
        self.window = window
        self.noise_scale = noise_scale
        self.seed = seed

    @torch.no_grad()
    def _locate(self, model, tokenizer, request, cost):
        positions = subject_tokens(tokenizer, request.prompt, request.subject)
        depth = get_num_layers(model)
        values = tokenize(tokenizer, model, [request.prompt] * (self.samples + 1))
        embedding = model.get_input_embeddings()
        embeddings = embedding(values.input_ids[:1])[0, list(positions)].float()
        scale = self.noise_scale if self.noise_scale is not None else 3 * embeddings.std(unbiased=False).item()
        generator = torch.Generator(device=embeddings.device).manual_seed(self.seed)
        noise = torch.randn(self.samples, *embeddings.shape, device=embeddings.device,
                            generator=generator) * scale
        clean = last_token_logits(model, input_ids=values.input_ids[:1]).softmax(-1)
        answer = clean[0].argmax().item()

        def corrupt(module, inputs, output):
            output = output.clone()
            output[1:, list(positions)] += noise.to(output.dtype)
            return output

        def restore_at(token):
            def restore(module, inputs, output):
                output = output.clone()
                output[1:, token] = output[0, token]
                return output
            return restore

        # Meng et al., experiments/causal_trace.py:133-187,403-430. Intervene at
        # individual token positions across a centered window of MLP blocks.
        with module_hook(embedding, corrupt):
            corrupt_p = last_token_logits(model, **values).softmax(-1)[1:, answer].mean().item()
            profiles = {}
            scores = {}
            for layer in range(depth):
                start = max(0, layer - self.window // 2)
                stop = min(depth, layer - self.window // 2 + self.window)
                probabilities = []
                for token in positions:
                    with ExitStack() as hooks:
                        for index in range(start, stop):
                            hooks.enter_context(module_hook(get_layer_module(model, index).mlp, restore_at(token)))
                        prob = last_token_logits(model, **values).softmax(-1)[1:, answer].mean()
                        probabilities.append(prob.item() - corrupt_p)
                profiles[layer] = probabilities
                scores[layer] = max(probabilities)
        return LocalizationResult(self.name, (max(scores, key=scores.get),), per_layer_scores=scores,
                                  metadata={"subject_tokens": positions, "noise_scale": scale,
                                            "window": self.window, "samples": self.samples,
                                            "seed": self.seed, "answer_token_id": answer,
                                            "clean_probability": clean[0, answer].item(),
                                            "corrupted_probability": corrupt_p,
                                            "per_subject_token_restoration": profiles})
