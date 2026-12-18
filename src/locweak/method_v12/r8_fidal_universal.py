"""One Eq. 4 trajectory with the attention projections included for LoRA and UnKE."""
import math

from ..locators.fidal_loc import FiDALLocator
from ..model_utils import get_mlp_down_proj_name, get_num_layers, measure_cost


class BlockProbe(FiDALLocator):
    def _modules(self, block):
        return block.named_modules()


def scores(model, tok, req, hp):
    locator = BlockProbe(steps=60, lr=1e-4, top_k=1, formula="eq4")
    with measure_cost(model) as cost:
        with locator._probe(model, tok, req, cost, locator.lr, locator.seed) as (variables, backward, opt):
            for _ in range(locator.steps):
                backward()
                opt.step()
            backward()
            stats = locator._stats(variables)
    layers = range(get_num_layers(model))
    down = "mlp." + get_mlp_down_proj_name(model, 0).split(".")[-1]
    values = {name: row["eq4_score"] for name, row in stats.items()}
    if not all(map(math.isfinite, values.values())):
        raise FloatingPointError("Nonfinite Fisher gradient")
    ft = [values[f"{i}.{down}"] for i in layers]
    return dict(FT=ft,
                LoRA=[sum(values[f"{i}.{m}"] for m in hp.modules) for i in layers],
                MEMIT=[sum(ft[i:i+hp.width]) for i in range(len(ft)-hp.width+1)],
                UnKE=[sum(v for k, v in values.items() if k.startswith(f"{i}.")) for i in layers])
