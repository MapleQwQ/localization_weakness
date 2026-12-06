import torch

from ..model_utils import (generate_tokens, get_layer_module, get_num_layers, hidden,
                           module_hook, replace_hidden, tokenize)
from ..types import LocalizationResult
from .base import BaseLocator


class CREMELocator(BaseLocator):
    name = "CREME-Loc"

    def __init__(self, evaluator, n_samples=5, seed=42, temperature=0.2, top_p=0.95):
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        self.evaluator = evaluator
        self.n_samples = n_samples
        self.seed = seed
        self.temperature = temperature
        self.top_p = top_p

    @torch.no_grad()
    def _locate(self, model, tokenizer, request, cost):
        clean_task = request.metadata["clean_task"]
        inputs = tokenize(tokenizer, model, [request.clean_prompt] + [request.prompt] * self.n_samples,
                          padding=True, padding_side="left")
        device = inputs.input_ids.device
        devices = [device.index] if device.type == "cuda" else []

        def pass_ratio(batch, start):
            # Common random numbers across interventions.
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(self.seed)
                if devices:
                    torch.cuda.default_generators[device.index].manual_seed(self.seed)
                tokens = generate_tokens(
                    model, tokenizer, batch, self.evaluator.max_new_tokens,
                    do_sample=True, temperature=self.temperature, top_p=self.top_p,
                )[start:]
            completions = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            return sum(self.evaluator.check(clean_task, value) for value in completions) / len(completions)

        clean_batch = {key: value[:1].expand(self.n_samples, -1).contiguous()
                       for key, value in inputs.items()}
        pert_batch = {key: value[1:] for key, value in inputs.items()}
        clean_rate = pass_ratio(clean_batch, 0)
        pert_rate = pass_ratio(pert_batch, 0)

        def patch(module, args, output):
            state = hidden(output)
            if state.shape[1] <= 1:
                return output
            state = state.clone()
            state[1:] = state[:1]
            return replace_hidden(output, state)

        # CREME/creme/causal_trace.py:28-51,54-174 uses post-block
        # prefill patching and the whole padded hidden-state L2 as tiebreaker.
        paired = {key: value[:2] for key, value in inputs.items()}
        initial = model(**paired, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        l2 = {layer: (state[0].float() - state[1].float()).norm().item()
              for layer, state in enumerate(initial.hidden_states[1:])}
        pass_rates = {}
        for layer in range(get_num_layers(model)):
            with module_hook(get_layer_module(model, layer), patch):
                pass_rates[layer] = pass_ratio(inputs, 1)
        gap = clean_rate - pert_rate
        restoration = {layer: max(0.0, (rate - pert_rate) / gap) if gap > 0 else 0.0
                       for layer, rate in pass_rates.items()}
        maximum = max(restoration.values())
        rank = restoration if maximum > 0 else pass_rates
        tied = tuple(layer for layer, value in rank.items() if value == max(rank.values()))
        selected = max(tied, key=l2.get)
        return LocalizationResult(self.name, (selected,), per_layer_scores=dict(rank), metadata={
            "per_layer_restoration": restoration, "max_restoration": maximum,
            "tied_layers": tied, "tie_count": len(tied), "used_l2_tiebreak": len(tied) > 1,
            "per_layer_l2_dist": l2, "per_layer_pass_at_1": pass_rates,
            "clean_pass_at_1": clean_rate, "perturbed_pass_at_1": pert_rate,
            "used_pass_rate_fallback": maximum == 0, "n_samples": self.n_samples,
            "seed": self.seed, "temperature": self.temperature, "top_p": self.top_p,
        })
