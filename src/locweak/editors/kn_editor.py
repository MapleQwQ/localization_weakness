import torch

from ..model_utils import encode_completion, is_conv1d_weight, last_token_logits
from .base import BaseEditor, projection_weight


class KNEditor(BaseEditor):
    name = "KN"

    def param_names(self, model, location):
        if not location.selected_neurons or set(location.selected_layers) != set(location.selected_neurons):
            raise ValueError("KN requires explicit neuron indices for each selected layer")
        return tuple(projection_weight(model, layer) for layer in location.selected_layers)

    def config(self, model, location):
        return {"embedding_scale": 2.0, "selected_neurons": location.selected_neurons}

    @torch.no_grad()
    def _apply(self, model, tokenizer, request, location, cost):
        ids, start = encode_completion(tokenizer, model, request.prompt, request.target)
        predicted = last_token_logits(model, input_ids=ids[:, :start]).argmax(-1).item()
        embeddings = model.get_input_embeddings().weight
        targets = embeddings[ids[0, start:]].float().mean(0)
        delta = 2 * (targets - embeddings[predicted].float())
        for layer, neurons in location.selected_neurons.items():
            module = model.get_submodule(projection_weight(model, layer).removesuffix(".weight"))
            rows = module.weight if is_conv1d_weight(module) else module.weight.T
            if not neurons or min(neurons) < 0 or max(neurons) >= rows.size(0):
                raise ValueError(f"Invalid neuron indices for layer {layer}")
            rows[list(neurons)] = (rows[list(neurons)].float() + delta).to(rows.dtype)
