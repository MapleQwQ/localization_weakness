"""Two independent multiplicative probes. Only the block probe includes attention."""

import math
from types import SimpleNamespace

from ..locators.fidal_loc import FiDALLocator
from ..model_utils import get_num_layers


class BlockProbe(FiDALLocator):
    def _modules(self, block):
        return block.named_modules()


def scores(model, tok, req, configs, *, block=False):
    """Algorithm 1 and Eq. 4, with a final gradient read after 60 SGD updates.

    Score down writes by the down matrix (sum over windows). For adapters
    and whole blocks the FFN comparator selects the highest-scoring FFN
    matrix's layer. The block extension sums over the actual write footprint.
    """
    locator = (BlockProbe if block else FiDALLocator)(steps=60, lr=1e-4, formula="eq4")
    cost = SimpleNamespace(backward_passes=0)
    with locator._probe(model, tok, req, cost, locator.lr, locator.seed) as (variables, backward, opt):
        for _ in range(locator.steps):
            backward()
            opt.step()
        backward()
        values = {name: row["eq4_score"] for name, row in locator._stats(variables).items()}
    if not all(map(math.isfinite, values.values())):
        raise FloatingPointError("Nonfinite Fisher gradient")
    layers = range(get_num_layers(model))
    if block:
        return {
            "LoRA": [sum(values[f"{i}.{m}"] for m in configs["LoRA"].modules) for i in layers],
            "UnKE-k10": [sum(v for k, v in values.items() if k.startswith(f"{i}.")) for i in layers],
        }
    down = configs["FT"].modules[1].split(".")[-1]
    ft = [values[f"{i}.{down}"] for i in layers]
    best = [max(v for k, v in values.items() if k.startswith(f"{i}.")) for i in layers]
    return {
        e: best
        if e in ("LoRA", "UnKE-k10")
        else [sum(ft[i : i + hp.width]) for i in range(len(ft) - hp.width + 1)]
        for e, hp in configs.items()
    }
