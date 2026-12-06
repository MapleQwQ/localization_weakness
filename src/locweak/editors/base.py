from abc import ABC, abstractmethod
from contextlib import contextmanager

from ..model_utils import get_mlp_down_proj_name, measure_cost
from ..types import EditRecord, EditRequest, LocalizationResult
from ..weight_guard import WeightGuard


def projection_weight(model, layer):
    return get_mlp_down_proj_name(model, layer) + ".weight"


def single_layer(location):
    if len(location.selected_layers) != 1:
        raise ValueError("This editor expects exactly one selected layer")
    return location.selected_layers[0]


class BaseEditor(ABC):
    name: str

    @contextmanager
    def edit(self, model, tokenizer, request: EditRequest, location: LocalizationResult, *,
             allow_zero: bool = False, device_snapshot: bool = False):
        """Expose the edited model inside the context and restore it on exit."""
        names = self.param_names(model, location)
        config = self.config(model, location)
        guard = WeightGuard(model, names, allow_zero=allow_zero, device_snapshot=device_snapshot)
        record = None
        try:
            with guard:
                with measure_cost(model) as cost:
                    self._apply(model, tokenizer, request, location, cost)
                    delta_l2 = guard.measure()
                record = EditRecord(self.name, names, config, cost, delta_l2)
                yield record
        finally:
            if record is not None:
                record.weight_restored = guard.weight_restored

    def param_names(self, model, location) -> tuple[str, ...]:
        return (projection_weight(model, single_layer(location)),)

    @abstractmethod
    def config(self, model, location) -> dict:
        raise NotImplementedError

    @abstractmethod
    def _apply(self, model, tokenizer, request, location, cost):
        raise NotImplementedError
