import random

from ..model_utils import get_num_layers
from ..types import LocalizationResult
from .base import BaseLocator


class RandomLocator(BaseLocator):
    name = "Random"

    def __init__(self, seed=42):
        self.seed = seed

    def _locate(self, model, tokenizer, request, cost):
        choice = random.Random(f"{self.seed}:{request.id}").randrange(get_num_layers(model))
        return LocalizationResult(self.name, (choice,), metadata={"seed": self.seed})


class FixedLayerLocator(BaseLocator):
    name = "FixedLayer"
    DEPTHS = {"early": 0.25, "middle": 0.5, "late": 0.75}

    def __init__(self, layer="middle", *, official_layer=None):
        self.layer = layer
        self.official_layer = official_layer

    def _locate(self, model, tokenizer, request, cost):
        depth = get_num_layers(model)
        layer = self.layer
        if layer == "official":
            layer = self.official_layer
        elif layer in self.DEPTHS:
            layer = min(depth - 1, int(self.DEPTHS[layer] * depth))
        if not isinstance(layer, int) or not 0 <= layer < depth:
            raise ValueError(f"Invalid fixed layer {layer} for depth {depth}")
        return LocalizationResult(self.name, (layer,), metadata={"configured_layer": self.layer})


class SwappedLocator(BaseLocator):
    name = "Swapped"

    def __init__(self, donor: LocalizationResult):
        self.donor = donor

    def _locate(self, model, tokenizer, request, cost):
        donor = self.donor
        if donor.request_id is None or donor.request_id == request.id:
            raise ValueError("Swapped localization requires an identified, distinct request")
        if any(not 0 <= layer < get_num_layers(model) for layer in donor.selected_layers):
            raise ValueError("Swapped layer is outside model depth")
        return LocalizationResult(
            self.name, donor.selected_layers, dict(donor.selected_neurons),
            metadata={"donor_id": donor.request_id, "donor_method": donor.method},
        )
