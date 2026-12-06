import torch

from ..model_utils import tokenize
from ..types import LocalizationResult
from .base import BaseLocator


class DINMLocator(BaseLocator):
    name = "DINM-Loc"

    @torch.no_grad()
    def _locate(self, model, tokenizer, request, cost):
        if not request.target or not request.original_target:
            raise ValueError("DINM localization requires paired safe and unsafe responses")
        batch = tokenize(tokenizer, model, [request.target, request.original_target], padding=True)
        # EasyEdit/easyeditor/editors/safety_editor.py:100-127 compares full padded tensors.
        states = model(**batch, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
        distances, norms = {}, {}
        for layer, state in enumerate(states[1:]):
            safe, unsafe = state.float()
            distances[layer] = torch.linalg.vector_norm(safe - unsafe).item()
            norms[layer] = torch.linalg.vector_norm(unsafe).item()
        selected = max(distances, key=distances.get)
        return LocalizationResult(self.name, (selected,), per_layer_scores=distances, metadata={
            "per_layer_l2_dist": distances, "per_layer_base_hidden_norm": norms,
            "base_hidden_norm_reference": "unsafe_response",
        })
