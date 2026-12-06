"""WilKE relative update alignment score using the ROME rank-one solver."""

import torch

from ..editors.base import projection_weight
from ..editors.rome_editor import ROMEEditor
from ..model_utils import get_num_layers
from ..types import LocalizationResult
from ..weight_guard import WeightGuard
from .base import BaseLocator


class WilKELocator(BaseLocator):
    name = "WilKE"

    def __init__(self, scanning_ceiling=None, rome_config=None):
        self.scanning_ceiling = scanning_ceiling
        self.rome = ROMEEditor(rome_config)

    def _locate(self, model, tokenizer, request, cost):
        depth = get_num_layers(model)
        ceiling = depth if self.scanning_ceiling is None else self.scanning_ceiling
        if not 0 < ceiling <= depth:
            raise ValueError("scanning_ceiling must be positive and within model depth")
        alignments = {}
        # ChenhuiHu/WilKE@2aa874b, wilke/wilke_main.py:49-68,86-91:
        # trial a rank-one update, minimize ||(W' - W) / ||W||_F||_F, then roll back.
        for layer in range(ceiling):
            name = projection_weight(model, layer)
            module, key, value = self.rome.rank_one(model, tokenizer, request, layer, cost)
            norm = torch.linalg.vector_norm(module.weight.detach().float()).item()
            if norm == 0:
                raise ValueError(f"WilKE alignment is undefined for zero weight {name}")
            with WeightGuard(model, (name,), allow_zero=True) as guard:
                self.rome.apply_rank_one(module, key, value)
                alignments[layer] = guard.measure() / norm
        selected = min(alignments, key=alignments.get)
        result = LocalizationResult(self.name, (selected,), per_layer_scores={
            layer: -alignment for layer, alignment in alignments.items()
        }, metadata={"per_layer_alignment": alignments, "scanning_ceiling": ceiling,
                     "trial_weights_restored": True})
        result.metadata["trial_rome_config"] = self.rome.config(model, result)
        return result
