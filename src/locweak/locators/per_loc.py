"""按原生编辑器首步的可达进展与预测漂移预算定位。"""

from contextlib import ExitStack
from dataclasses import dataclass
import math
from time import perf_counter
from weakref import WeakKeyDictionary

import torch
import torch.nn.functional as F

from ..editors.creme_editor import clean_continuation
from ..editors.rome_editor import rewrite_batch, rewrite_nll, subject_lookups
from ..model_utils import (answer_log_probs, encode_completion, get_layer_module,
                           get_mlp_down_proj_name, get_num_layers, hidden, is_conv1d_weight,
                           module_hook, tokenize)
from ..types import CostRecord, LocalizationResult
from .anchor_bank import _eval_mode, projection_factors
from .base import BaseLocator


def adam_first(gradient, lr, weight=None, decay=0.0):
    if decay:
        gradient = gradient.add(weight, alpha=decay)
    return gradient.div(gradient.abs().add_(1e-8)).mul_(-lr)


@dataclass
class VirtualStep:
    layer: int
    factors: tuple
    progress: float

    def dense(self):
        return self.factors[0] if len(self.factors) == 1 else torch.outer(*self.factors)

    def norm(self):
        return math.prod(v.norm().item() for v in self.factors)


class PERLocator(BaseLocator):
    name = "PER"

    def __init__(self, editor, fisher_cache, *, kappa=1e-3, lam=0.1,
                 creme_response_tokens=32, tie_order=None, history_bank=None):
        if editor.name not in ("ROME", "DINM", "CREME"):
            raise ValueError(f"未知编辑器 {editor.name}")
        if not (0 <= lam <= 1 and math.isfinite(kappa) and kappa >= 0 and creme_response_tokens > 0):
            raise ValueError("预算、收缩系数或续写长度无效")
        self.editor, self.fisher_cache = editor, fisher_cache
        self.kappa, self.lam = kappa, lam
        self.creme_response_tokens = creme_response_tokens
        self.tie_order = None if tie_order is None else tuple(tie_order)
        self.history_bank = history_bank
        self._continuations = WeakKeyDictionary()
        self._covariances = {}

    def inputs(self, model, tokenizer, request):
        continuation, elapsed = None, 0.0
        if self.editor.name == "CREME" or (request.task == "code" and not request.target):
            if not request.clean_prompt:
                raise ValueError("代码续写需要清洁提示")
            clean = tokenize(tokenizer, model, request.clean_prompt)
            supplied = request.metadata.get("prism_clean_continuation")
            cache = self._continuations.setdefault(model, {})
            key = (tokenizer, request.clean_prompt, self.creme_response_tokens)
            if supplied is not None:
                continuation = clean_continuation(model, tokenizer, request, clean, self.creme_response_tokens)
            elif key in cache:
                continuation = cache[key].to(clean.input_ids)
            else:
                start = perf_counter()
                continuation = clean_continuation(model, tokenizer, request, clean, self.creme_response_tokens)
                cache[key] = continuation.cpu()
                elapsed = perf_counter() - start
        if continuation is not None and not request.target and self.fisher_cache is not None:
            # Retain the base continuation for future history prefixes after a successful edit.
            self.fisher_cache.metadata.setdefault("clean_continuations", {})[request.clean_prompt] = (
                continuation.detach().cpu().flatten().tolist())
        if request.target:
            ids, start = encode_completion(tokenizer, model, request.prompt, request.target)
        else:
            if continuation is None or not continuation.numel():
                raise ValueError("行为目标不能为空")
            prompt = tokenize(tokenizer, model, request.prompt).input_ids
            ids, start = torch.cat((prompt, continuation), 1), prompt.size(1)
        return ids, start, continuation, elapsed

    def _rome_context(self, model, tokenizer, request, cost):
        prompts, positions = subject_lookups(tokenizer, request, self.editor.hparams)
        rows = [encode_completion(tokenizer, model, p, request.target) for p in prompts]
        def lookup(tensor):
            return tensor[range(len(rows)), positions]
        with projection_factors(model, lookup) as (keys, grads, outputs):
            logits = model(**rewrite_batch(tokenizer, rows)).logits
            rewrite_nll(logits, rows).backward()
            cost.backward_passes += 1
        return keys, grads, outputs

    def _rome_step(self, context, layer):
        hp = self.editor.hparams
        keys, grads, outputs = (values[layer].float() for values in context)
        key = keys.mean(0)
        if hp.mom2_adjustment:
            if not hp.mom2_path:
                raise ValueError("协方差调整需要逐层矩阵路径")
            path = hp.mom2_path.format(layer=layer)
            cache_key = (path, hp.mom2_ridge)
            if cache_key not in self._covariances:
                cov = torch.load(path, weights_only=True, map_location="cpu").float()
                if cov.shape != (key.numel(), key.numel()):
                    raise ValueError(f"协方差形状不匹配 {path}")
                cov.diagonal().add_(hp.mom2_ridge)
                self._covariances[cache_key] = cov
            key = torch.linalg.solve(self._covariances[cache_key].to(key.device), key)
        key = F.normalize(key, dim=0)
        denom = torch.dot(keys[0], key)
        delta = adam_first(grads.sum(0), hp.v_lr)
        radius = outputs[0].norm().clamp_min(1e-6) * hp.clamp_norm_factor
        delta.mul_((radius / delta.norm().clamp_min(1e-12)).clamp_max(1))
        return (torch.zeros_like(delta) if denom.abs().item() < 1e-8 else delta / denom, key)

    @staticmethod
    @torch.no_grad()
    def _creme_context(model, tokenizer, request, continuation):
        length = continuation.size(1)
        def capture(prompt, need_inputs):
            blocks, projections = {}, {}
            tokens = tokenize(tokenizer, model, prompt).input_ids
            with ExitStack() as stack:
                for l in range(get_num_layers(model)):
                    def block(m, args, out, l=l):
                        blocks[l] = hidden(out)[0, -length:].clone()
                    stack.enter_context(module_hook(get_layer_module(model, l), block))
                    if need_inputs:
                        def proj(m, args, out, l=l):
                            projections[l] = args[0][0, -length:].clone()
                        module = model.get_submodule(get_mlp_down_proj_name(model, l))
                        stack.enter_context(module_hook(module, proj))
                model(input_ids=torch.cat((tokens, continuation), 1), use_cache=False, logits_to_keep=1)
            return blocks, projections

        clean, _ = capture(request.clean_prompt, False)
        pert, inputs = capture(request.prompt, True)
        return clean, pert, inputs

    def virtual_steps(self, model, tokenizer, request, *, inputs=None, layers=None, cost=None):
        """逐层产出规范矩阵方向及行为进展，允许审计端只物化所需层。"""
        cost = CostRecord() if cost is None else cost
        with _eval_mode(model):
            ids, start, continuation, _ = inputs or self.inputs(model, tokenizer, request)
            with projection_factors(model) as (hs, us, _):
                loss = -answer_log_probs(model(input_ids=ids, use_cache=False).logits, ids, start).mean()
                loss.backward()
                cost.backward_passes += 1
            if self.editor.name == "ROME":
                context = self._rome_context(model, tokenizer, request, cost)
            elif self.editor.name == "CREME":
                clean, pert, xs = self._creme_context(model, tokenizer, request, continuation)
        for l in range(get_num_layers(model)) if layers is None else layers:
            h, u = hs[l][0].float(), us[l][0].float()
            if self.editor.name == "ROME":
                left, right = self._rome_step(context, l)
                yield VirtualStep(l, (left, right), -((u @ left) * (h @ right)).sum().item())
            else:
                opts = self.editor.options
                base = u.T @ h
                if self.editor.name == "DINM":
                    grad = base * opts["kl_factor"]
                else:
                    diff = pert[l].float() - clean[l].float()
                    grad = (diff.T @ xs[l].float()).mul_(2 / diff.numel())
                module = model.get_submodule(get_mlp_down_proj_name(model, l))
                weight = module.weight.detach()
                weight = weight.T if is_conv1d_weight(module) else weight
                step = adam_first(grad, opts["lr"], weight, opts["weight_decay"])
                if opts.get("norm_constraint") is not None:
                    step.clamp_(-opts["norm_constraint"], opts["norm_constraint"])
                progress = -(base * step).sum().item()
                del grad, base
                yield VirtualStep(l, (step,), progress)
                del step

    def score(self, step):
        l = step.layer
        def curvature(cache):
            fn = cache.curvature_rank1 if len(step.factors) == 2 else cache.curvature_dense
            return fn(l, *step.factors, lam=self.lam)
        if self.history_bank:
            banks = self.history_bank if isinstance(self.history_bank, (list, tuple)) else [self.history_bank]
            base = self.fisher_cache._curvature(l, step.factors, self.lam)
            q = (base + sum(curvature(bank) for bank in banks) / len(banks)) / 2
        else:
            q = curvature(self.fisher_cache)
        norm = step.norm()
        valid = self.fisher_cache.mean_fisher_trace[l] != 0
        if not all(map(math.isfinite, (step.progress, q, norm))):
            raise FloatingPointError(f"第 {l} 层的 PER 估计非有限值")
        scale = 0.
        if valid and step.progress > 0 and norm > 0:
            scale = 1. if q <= 0 else min(1., math.sqrt(2 * self.kappa / q))
        return step.progress * scale, q, scale, norm

    def _locate(self, model, tokenizer, request, cost):
        if self.fisher_cache.history_cache or self.history_bank:
            self.fisher_cache.refresh(model)
            banks = self.history_bank if isinstance(self.history_bank, (list, tuple)) else [self.history_bank]
            for bank in banks:
                if bank is not None:
                    bank.refresh(model)
        with _eval_mode(model):
            inputs = self.inputs(model, tokenizer, request)
        scores, a, q, scale, norms = {}, {}, {}, {}, {}
        for step in self.virtual_steps(model, tokenizer, request, inputs=inputs, cost=cost):
            l = step.layer
            scores[l], q[l], scale[l], norms[l] = self.score(step)
            a[l] = step.progress
            del step
        order = tuple(scores) if self.tie_order is None else self.tie_order
        if sorted(order) != sorted(scores):
            raise ValueError("平局顺序应为全部层号的排列")
        best = max(scores.values())
        tied = [l for l in order if scores[l] == best]
        return LocalizationResult(self.name, (tied[0],) if best > 0 else (),
                                  per_layer_scores=scores, metadata=dict(
            per_layer_a=a, per_layer_q=q, per_layer_step_scale=scale, per_layer_v_norm=norms,
            tie_count=len(tied), kappa=self.kappa, lam=self.lam, no_positive_layer=best <= 0,
            clean_gen_time_s=inputs[-1], invalid_reference_layers=[
                l for l in order if self.fisher_cache.mean_fisher_trace[l] == 0]))
