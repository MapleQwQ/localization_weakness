"""FiDAL probing with multiplicative rank-one modulation."""

from contextlib import ExitStack, contextmanager
import math
from time import perf_counter

import torch
import torch.nn.functional as F

from ..model_utils import (answer_log_probs, encode_completion, freeze_model, get_layer_module,
                           get_num_layers, is_conv1d_weight, measure_cost, module_hook)
from ..types import LocalizationResult
from .base import BaseLocator


def module_scores(left_grad, right_grad):
    m, n = left_grad.numel(), right_grad.numel()
    a, b = left_grad.square().sum(), right_grad.square().sum()
    return dict(M=m, N=n, A=a.item(), B=b.item(), legacy_score=(a + b).item() / n,
                eq4_score=a.item() + (m / n) * b.item())


class FiDALLocator(BaseLocator):
    name = "FiDAL"

    def __init__(self, *, steps=5, lr=0.1, seed=42, top_k=1, init_std=0.02, formula="legacy"):
        if formula not in ("eq4", "legacy"):
            raise ValueError("Unknown FiDAL score formula")
        self.formula = formula
        if steps < 1 or lr <= 0 or top_k < 1 or init_std <= 0:
            raise ValueError("FiDAL requires positive steps, learning rate, top_k and initialization scale")
        self.steps, self.lr, self.seed, self.top_k, self.init_std = steps, lr, seed, top_k, init_std

    def _modules(self, block):
        return block.mlp.named_modules()

    @contextmanager
    def _probe(self, model, tokenizer, request, cost, lr, seed):
        ids, start = encode_completion(tokenizer, model, request.prompt, request.target)
        generator = torch.Generator(device=ids.device).manual_seed(seed)
        probes = {}

        def register(stack, layer, name, module):
            conv = is_conv1d_weight(module)
            weight = module.weight.detach().T if conv else module.weight.detach()
            left, right = [
                (torch.randn(size, device=weight.device, generator=generator) * self.init_std).requires_grad_()
                for size in weight.shape
            ]
            probes[layer, name] = (left, right)

            def modulate(module, args, output):
                # W * (1 + h w^T) applied as Wx + diag(h) W diag(w)x.
                projected = F.linear(args[0] * right.to(weight.dtype), weight)
                return output + projected * left.to(weight.dtype)

            stack.enter_context(module_hook(module, modulate))

        with ExitStack() as stack, torch.enable_grad():
            stack.enter_context(freeze_model(model))
            for layer in range(get_num_layers(model)):
                for name, module in self._modules(get_layer_module(model, layer)):
                    if isinstance(module, torch.nn.Linear) or is_conv1d_weight(module):
                        register(stack, layer, name, module)
            variables = [vector for pair in probes.values() for vector in pair]
            optimizer = torch.optim.SGD(variables, lr=lr)

            def probe():
                optimizer.zero_grad(set_to_none=True)
                logits = model(input_ids=ids, use_cache=False).logits
                (-answer_log_probs(logits, ids, start).mean()).backward()
                cost.backward_passes += 1

            yield probes, probe, optimizer

    @staticmethod
    def _stats(probes):
        return {f"{layer}.{name}": module_scores(left.grad, right.grad)
                for (layer, name), (left, right) in probes.items()}

    @staticmethod
    def _aggregates(stats):
        layers = {}
        for module, row in stats.items():
            layer, name = module.split(".", 1)
            layers.setdefault(int(layer), {})[name] = row["eq4_score"]
        aggregates = {k: {} for k in ("down@1", "all@1", "layer-sum")}
        modules = {}
        for layer, values in layers.items():
            down = next(name for name in ("down_proj", "fc_out", "c_proj") if name in values)
            best = max(values, key=values.get)
            aggregates["down@1"][layer] = values[down]
            aggregates["all@1"][layer] = values[best]
            aggregates["layer-sum"][layer] = sum(values.values())
            modules[layer] = {"down@1": down, "all@1": best, "layer-sum": "mlp"}
        picks = {name: max(scores, key=scores.get) for name, scores in aggregates.items()}
        return aggregates, picks, {name: modules[layer][name] for name, layer in picks.items()}

    def locate_trajectory(self, model, tokenizer, request, *, checkpoints=(5, 20, 40, 60),
                          lr=None, seed=None):
        """Read Eq. 4 after each requested update count on one SGD path.

        Counts and costs include the Fisher read. Layer-sum selects a whole MLP
        and consequently has no individual winning module.
        """
        points = sorted(set(checkpoints))
        if not points or any(type(t) is not int or t < 1 for t in points):
            raise ValueError("Checkpoints must be positive integer update counts")
        lr = self.lr if lr is None else lr
        seed = self.seed if seed is None else seed
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("Expected a finite positive learning rate")
        result = {}
        with measure_cost(model) as cost:
            start = perf_counter()
            with self._probe(model, tokenizer, request, cost, lr, seed) as (probes, probe, optimizer):
                device = next(iter(probes.values()))[0].device
                for t in range(points[-1] + 1):
                    probe()
                    if t in points:
                        stats = self._stats(probes)
                        scores, picks, modules = self._aggregates(stats)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        # A and B are sums of squares: any nonfinite gradient propagates.
                        finite = (all(math.isfinite(v) for row in stats.values() for v in row.values())
                                  and all(math.isfinite(v) for row in scores.values() for v in row.values()))
                        result[t] = dict(steps=t, lr=lr, seed=seed, init_std=self.init_std,
                                         module_stats=stats, eq4_layer_scores=scores, eq4_picks=picks,
                                         selected_modules=modules, finite=finite,
                                         time_s=perf_counter() - start, forward_passes=cost.forward_passes,
                                         backward_passes=cost.backward_passes,
                                         peak_vram_bytes=(torch.cuda.max_memory_allocated(device)
                                                          if device.type == "cuda" else 0))
                    if t < points[-1]:
                        optimizer.step()
        return result

    def _locate(self, model, tokenizer, request, cost):
        with self._probe(model, tokenizer, request, cost, self.lr, self.seed) as (probes, probe, optimizer):
            for _ in range(self.steps):
                probe()
                optimizer.step()
            probe()
            stats = self._stats(probes)
        scores_by_module = {k: v[self.formula + "_score"] for k, v in stats.items()}
        aggregates, picks, modules = self._aggregates(stats)
        scores = {}
        for layer in aggregates["down@1"]:
            name = next(n for n in ("down_proj", "fc_out", "c_proj") if (layer, n) in probes)
            scores[layer] = scores_by_module[f"{layer}.{name}"]
        selected = tuple(sorted(scores, key=scores.get, reverse=True)[:self.top_k])
        return LocalizationResult(self.name, selected, per_layer_scores=scores, metadata={
            "per_module_fisher": scores_by_module, "layer_score": "W_V empirical Fisher",
            "formula": self.formula, "module_stats": stats, "eq4_layer_scores": aggregates,
            "eq4_picks": picks, "selected_modules": modules,
            "eq4_all_at_1": {"layer": picks["all@1"], "module": modules["all@1"],
                             "score": aggregates["all@1"][picks["all@1"]]},
            "steps": self.steps, "lr": self.lr, "seed": self.seed, "top_k": self.top_k,
            "init_std": self.init_std,
        })
