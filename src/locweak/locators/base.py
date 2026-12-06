from abc import ABC, abstractmethod

from ..model_utils import measure_cost
from ..types import EditRequest, LocalizationResult


class BaseLocator(ABC):
    name: str

    def locate(self, model, tokenizer, request: EditRequest) -> LocalizationResult:
        with measure_cost(model) as cost:
            result = self._locate(model, tokenizer, request, cost)
        result.cost = cost
        result.request_id = request.id
        return result

    @abstractmethod
    def _locate(self, model, tokenizer, request, cost) -> LocalizationResult:
        raise NotImplementedError
