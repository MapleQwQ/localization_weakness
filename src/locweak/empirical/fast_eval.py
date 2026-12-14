"""Prepared, exact post-edit evaluation on frozen base-correct panels."""

import torch

from ..assets import read_json
from ..eval.factual_eval import FactualEvaluator
from ..eval.mmlu_eval import MMLUEvaluator
from ..locators.exact_kl_bank import ExactReferenceKLCache, generate_r2_reference_bank
from ..model_utils import (
    answer_log_probs,
    encode_completion,
    generate_text,
    last_token_logits,
    tokenize,
)
from .config import MMLU_EVAL_PATH


class _LayerCaptured(Exception):
    pass


def _transformer_parts(model):
    if hasattr(model, "model") and hasattr(model.model, "layers") and hasattr(model.model, "norm") and hasattr(model, "lm_head"):
        if getattr(model.model, "has_sliding_layers", False):
            return None
        return model.model.layers, model.model.norm, model.lm_head
    if hasattr(model, "transformer") and hasattr(model.transformer, "h") and hasattr(model.transformer, "ln_f") and hasattr(model, "lm_head"):
        return model.transformer.h, model.transformer.ln_f, model.lm_head
    return None


class PreparedMMLUPanel:
    def __init__(self, model, tokenizer, rows=None, batch_size=64):
        rows = read_json(MMLU_EVAL_PATH) if rows is None else rows
        evaluator = MMLUEvaluator(rows, batch_size)
        self.labels = [tokenizer.encode(f" {c}", add_special_tokens=False)[0] for c in "ABCD"]
        self._layer_cache = None
        all_prompts = [evaluator.prompt(r) for r in rows]
        all_lengths = tokenizer(all_prompts, return_length=True)["length"] if all_prompts else []
        all_ordered = sorted(range(len(rows)), key=all_lengths.__getitem__)

        max_tokens = max(batch_size * 128, 256)
        max_items = max(batch_size, 96) if batch_size >= 16 else batch_size

        def _build_batches(indices):
            groups, cur = [], []
            for idx in indices:
                length = all_lengths[idx]
                if cur and (len(cur) >= max_items or (len(cur) + 1) * length > max_tokens):
                    groups.append(cur)
                    cur = []
                cur.append(idx)
            if cur:
                groups.append(cur)
            out = []
            for group in groups:
                inputs = tokenize(
                    tokenizer, model, [all_prompts[i] for i in group], padding=True, padding_side="left"
                )
                inputs.pop("token_type_ids", None)
                inputs["position_ids"] = (inputs.attention_mask.cumsum(-1) - 1).clamp_min(0)
                answers = torch.tensor([rows[i]["answer_idx"] for i in group], device=inputs.input_ids.device)
                out.append((inputs, answers, group))
            return out

        base_correct = set()
        for inputs, answers, group in _build_batches(all_ordered):
            preds = self._predict(model, inputs)
            for idx, ok in zip(group, (preds == answers).tolist(), strict=True):
                if ok:
                    base_correct.add(idx)
        # Iterate repacking to a fixed point so KR(W0) is identically 1.0 under the exact post-edit batching.
        current = [i for i in all_ordered if i in base_correct]
        while True:
            self.batches = _build_batches(current)
            exact_correct = set()
            for inputs, answers, group in self.batches:
                preds = self._predict(model, inputs)
                for idx, ok in zip(group, (preds == answers).tolist(), strict=True):
                    if ok:
                        exact_correct.add(idx)
            next_current = [i for i in current if i in exact_correct]
            if len(next_current) == len(current):
                break
            current = next_current
        self.base_correct_indices = sorted(current)

    @torch.no_grad()
    def prepare_layer(self, model, layer: int):
        """Cache exact W0 activations entering `layer` so post-edit eval skips layers 0..layer-1."""
        parts = _transformer_parts(model)
        if parts is None:
            self._layer_cache = None
            return
        blocks, _, _ = parts
        if self._layer_cache is not None and self._layer_cache[0] == layer:
            return
        if self._layer_cache is not None and self._layer_cache[0] < layer:
            prev_layer, prev_items = self._layer_cache
            advanced = []
            for h, kw, answers, indices in prev_items:
                cur = h
                for idx in range(prev_layer, layer):
                    out = blocks[idx](cur, **kw)
                    cur = out[0] if isinstance(out, tuple) else out
                advanced.append((cur.detach(), kw, answers, indices))
            self._layer_cache = (layer, advanced)
            return
        cached = []
        for inputs, answers, indices in self.batches:
            captured = {}

            def capture(module, args, kwargs):
                captured["h"] = args[0].detach()
                captured["kw"] = dict(kwargs)
                raise _LayerCaptured()

            handle = blocks[layer].register_forward_pre_hook(capture, with_kwargs=True)
            try:
                model(**inputs, use_cache=False)
            except _LayerCaptured:
                pass
            finally:
                handle.remove()
            if "h" not in captured:
                self._layer_cache = None
                return
            cached.append((captured["h"], captured["kw"], answers, indices))
        self._layer_cache = (layer, cached)

    @torch.no_grad()
    def _predict_from_layer(self, model, layer: int, h, kw):
        blocks, norm, head = _transformer_parts(model)
        cur = h
        for blk in blocks[layer:]:
            out = blk(cur, **kw)
            cur = out[0] if isinstance(out, tuple) else out
        logits = head(norm(cur[:, -1])).float()
        return logits.log_softmax(-1)[:, self.labels].argmax(-1)

    @torch.no_grad()
    def _predict(self, model, inputs):
        logits = last_token_logits(model, **inputs)
        return logits.log_softmax(-1)[:, self.labels].argmax(-1)

    def predictions(self, model, *, edited_layer: int | None = None):
        """Original panel indices and predictions for the pilot's exact parity check."""
        if edited_layer is not None and self._layer_cache is not None and self._layer_cache[0] == edited_layer:
            return {
                i: p
                for h, kw, _, indices in self._layer_cache[1]
                for i, p in zip(indices, self._predict_from_layer(model, edited_layer, h, kw).tolist(), strict=True)
            }
        return {
            i: p
            for inputs, _, indices in self.batches
            for i, p in zip(indices, self._predict(model, inputs).tolist(), strict=True)
        }

    def evaluate_kr(self, model, *, edited_layer: int | None = None):
        if edited_layer is not None and self._layer_cache is not None and self._layer_cache[0] == edited_layer:
            counts = [
                (self._predict_from_layer(model, edited_layer, h, kw) == answers).sum()
                for h, kw, answers, _ in self._layer_cache[1]
            ]
        else:
            counts = [(self._predict(model, inputs) == answers).sum() for inputs, answers, _ in self.batches]
        retained = int(sum(counts))
        n = len(self.base_correct_indices)
        return retained / n if n else None, n, retained


def evaluate_factual_batched(model, tokenizer, request, base_correct_loc_indices, max_new_tokens=12):
    neighbors = [request.locality[i] for i in base_correct_loc_indices]
    prompts = [request.prompt, *request.generalization_prompts, *(p for p, _ in neighbors)]
    outputs = generate_text(model, tokenizer, prompts, max_new_tokens, use_cache=True)
    n_gen = len(request.generalization_prompts)
    matches = FactualEvaluator.matches_target
    correct = sum(matches(text, request.target) for text in outputs[1 : n_gen + 1])
    retained = sum(
        matches(text, target) for text, (_, target) in zip(outputs[n_gen + 1 :], neighbors, strict=True)
    )
    return dict(
        eff=int(matches(outputs[0], request.target)),
        gen=correct / n_gen if n_gen else None,
        loc=retained / len(neighbors) if neighbors else None,
        n_gen=n_gen,
        n_loc_base_correct=len(neighbors),
        n_loc_retained=retained,
    )


@torch.no_grad()
def compute_target_nll(model, tokenizer, prompt, target):
    ids, start = encode_completion(tokenizer, model, prompt, target)
    logits = model(input_ids=ids, use_cache=False).logits
    return -answer_log_probs(logits, ids, start).mean().item()


def reference_cache(model, tokenizer):
    return ExactReferenceKLCache.build(
        model, tokenizer, generate_r2_reference_bank("estimation_r2", 42), batch_size=24, keep_on_device=True
    )
