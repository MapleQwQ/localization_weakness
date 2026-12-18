"""Native first variations at W0. Each candidate can touch multiple linear sites."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Protocol, Sequence

import torch

from ..method_v9 import trajectory
from ..model_utils import get_mlp_down_proj_name, get_num_layers

if TYPE_CHECKING:
    from .probes import Request

# Module name -> (all token inputs, all output adjoints).
Capture = Mapping[str, tuple[torch.Tensor, torch.Tensor]]


class EditorDisplacement(Protocol):
    sites: tuple[str, ...]
    tau_max: float
    beta_max: float
    frobenius: float

    def contract(self, capture: Capture) -> torch.Tensor:
        """Scalar <grad, U>, summing contributions across the candidate's sites."""
        ...


class EditorAdapter(Protocol):
    """Step 6 extension point. Return candidates in physical order.

    FT and UnKE can contract dense updates, LoRA low-rank factors, KN sparse
    columns (budget one), and MEMIT, PMET and NSE sums across multiple sites.
    Only the adapter knows how to construct and contract these displacements.
    """
    def compute_first_displacement(self, model, tokenizer, request: "Request"
                                   ) -> Sequence[EditorDisplacement]: ...


@dataclass(frozen=True)
class RankOne:
    site: str
    v1: torch.Tensor
    dual: torch.Tensor
    tau_max: float

    @property
    def sites(self):
        return (self.site,)

    @property
    def beta_max(self):
        return self.tau_max

    @property
    def frobenius(self):
        return float(self.v1.norm() * self.dual.norm())

    def contract(self, capture):
        k, g = capture[self.site]
        return ((k @ self.dual) * (g @ self.v1)).sum()


def swap_operator(editor):
    """Other adapters can opt into an explicit control pair when scoring."""
    return {"rome": "alphaedit", "alphaedit": "rome"}.get(editor)


@dataclass(frozen=True)
class RankOneAdapter:
    editor: str
    hp: object

    def prepare(self, model, tokenizer, requests):
        """Read each large covariance factor once, in layer-major order."""
        if self.editor not in ("rome", "alphaedit"):
            raise ValueError(self.editor)
        caches = {r.id: trajectory.w0_cache(model, tokenizer, r, self.editor, self.hp)
                  for r in requests}
        duals = {r.id: {} for r in requests}
        for layer in range(get_num_layers(model)):
            for r in requests:
                cache = caches[r.id]
                try:
                    # rewrite_key normalizes before division by the bare dot.
                    # AlphaEdit uses the native group mean and implicit null U U'.
                    d = trajectory.extract_editor_dual(model, tokenizer, r, layer, self.editor,
                                                       self.hp, cache)
                except ValueError as exc:
                    if str(exc) != "Singular ROME projection":
                        raise
                    # Undefined operator, distinct from a valid zero response.
                    d = torch.full_like(cache["keys"][layer][0], torch.nan)
                duals[r.id][layer] = d
                del cache["keys"][layer]
        return {i: (caches[i], duals[i]) for i in caches}

    def compute_first_displacement(self, model, tokenizer, request, *, prepared=None):
        if prepared is None:
            prepared = self.prepare(model, tokenizer, [request])[request.id]
        cache, duals = prepared
        # Reuse the audited all-layer native zero-delta batch. Independent leaves
        # share a single loss backward only at step 1. ROME injects at fc_out /
        # down_proj and omits initial regularizers. AlphaEdit injects at the
        # block output and includes KL and decay. Actual torch Adam preserves
        # rounding of -lr*g/(abs(g)+1e-8), followed by the native radial clamp.
        steps = trajectory.extract_all_layer_first_step(
            model, tokenizer, request, self.editor, self.hp, cache, duals=duals)
        result = []
        for layer in range(get_num_layers(model)):
            v = steps[layer]["delta_1"]
            if self.editor == "rome":
                norm = cache["outputs"][layer][0].norm().clamp_min(1e-6)
            else:
                norm = cache["layer_outputs"][layer].norm().clamp_min(1e-12)
            radius = self.hp.clamp_norm_factor * norm
            # Preregistered budget is v_num_grad_steps, including AlphaEdit's
            # final loss read. It is not a prediction of the early stop time.
            budget = (radius / (v.norm() + 1e-12)).clamp_max(self.hp.v_num_grad_steps)
            result.append(RankOne(get_mlp_down_proj_name(model, layer), v,
                                  steps[layer]["d_l"], float(budget)))
        return result
