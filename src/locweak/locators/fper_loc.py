"""以原生编辑器的有限步行为进展及完整参考分布漂移选择写入层。"""

from dataclasses import replace
import math
from time import perf_counter
from weakref import WeakKeyDictionary

import torch

from ..editors.creme_editor import clean_continuation
from ..model_utils import answer_log_probs, device_of, encode_completion, get_num_layers, tokenize
from ..types import LocalizationResult
from .anchor_bank import AnchorPrefixes, _eval_mode
from . import witness
from .base import BaseLocator
from .exact_kl_bank import ExactReferenceKLCache


VARIANT_SCORES = ("score_g_only", "score_hard", "score_smooth")


def coarse_grid(depth: int) -> tuple[int, ...]:
    if depth <= 12:
        return tuple(range(depth))
    return tuple(sorted({0, depth // 8, depth // 4, depth // 2, 3 * depth // 4,
                         7 * depth // 8, depth - 2, depth - 1}))


def fine_neighbors(ranked_layers, evaluated, depth):
    seen = set(evaluated)
    fine = []
    for layer in tuple(ranked_layers)[:2]:
        for other in (layer - 1, layer + 1):
            if 0 <= other < depth and other not in seen:
                seen.add(other)
                fine.append(other)
    return tuple(fine)


def rank_layers(records, score="J"):
    if any(not math.isfinite(r[k]) for r in records.values() for k in (score, "K")):
        raise FloatingPointError("逐层排序包含非有限值")
    return sorted(records, key=lambda l: (-records[l][score], records[l]["K"], l))


def _search(evaluate, depth, eps, candidates=None):
    layers = coarse_grid(depth) if candidates is None else candidates
    if not layers or len(layers) != len(set(layers)) or any(not 0 <= l < depth for l in layers):
        raise ValueError("候选层须非空、互异且在模型范围内")
    records = {l: evaluate(l) for l in layers}
    if candidates is None:
        for l in fine_neighbors(rank_layers(records), records, depth):
            records[l] = evaluate(l)
    best = rank_layers(records)[0]
    selected = (best,) if records[best]["J"] > eps else ()
    meta = dict(evaluated_layers=list(records), n_evaluated=len(records), abstained=not selected,
                per_layer_variants={l: {k: r[k] for k in VARIANT_SCORES if k in r} for l, r in records.items()})
    meta.update({f"per_layer_{k}": {l: r[k] for l, r in records.items()}
                 for k in ("G", "K", "J", "S", "delta_norm") if k in records[best]})
    if "steps_run" in records[best]:
        meta["per_layer_steps_run"] = {l: r["steps_run"] for l, r in records.items()}
    meta.update({k: records[best][k] for k in ("m_steps", "T_steps", "tau") if k in records[best]})
    return dict(selected_layers=selected, per_layer_scores=meta["per_layer_J"], metadata=meta)


def replay_coarse_to_fine(full_layer_records: dict[int, dict], depth: int, *, eps: float = 1e-6):
    records = {int(l): r for l, r in full_layer_records.items()}
    if set(records) != set(range(depth)):
        raise ValueError("回放需要完整的逐层审计数据")
    return _search(records.__getitem__, depth, eps)


def replay_coarse_grid(full_layer_records, depth, *, score_key="score_smooth", eps=1e-6):
    records = {int(l): r for l, r in full_layer_records.items()}
    if set(records) != set(range(depth)):
        raise ValueError("回放需要完整的逐层审计数据")
    def evaluate(layer):
        row = dict(records[layer], J=records[layer][score_key])
        if "S" in row:
            row["S"] = row["J"]
        return row
    return _search(evaluate, depth, eps, coarse_grid(depth))


@torch.no_grad()
def target_loss(model, target_inputs):
    ids, start = target_inputs
    logits = model(input_ids=ids, use_cache=False).logits
    loss = -answer_log_probs(logits, ids, start).mean().item()
    if not math.isfinite(loss):
        raise FloatingPointError("行为目标损失非有限")
    return loss


class FPERLocator(BaseLocator):
    name = "F-PER"

    def __init__(self, editor, kl_cache: ExactReferenceKLCache | AnchorPrefixes, *, tau: float = 0.02,
                 horizon_ratio: float = 0.25, min_steps: int = 3, eps: float = 1e-6,
                 score_mode: str = "sqrt", search_mode: str = "coarse_to_fine",
                 accelerate: bool = False, kl_chunk_size: int = 4, creme_response_tokens: int = 32,
                 candidates_override: tuple[int, ...] | None = None):
        if editor.name not in ("ROME", "DINM", "DINM-Official", "CREME"):
            raise ValueError(f"未知编辑器 {editor.name}")
        if editor.name == "DINM-Official" and accelerate:
            raise ValueError("DINM-Official probes require accelerate=False")
        if not (0 < tau < math.inf and 0 < horizon_ratio <= 1 and min_steps >= 1
                and 0 <= eps < math.inf and 1 <= creme_response_tokens <= 32):
            raise ValueError("步数、预算、阈值或续写长度无效")
        if score_mode not in ("sqrt", "smooth") or search_mode not in ("coarse_to_fine", "coarse_only"):
            raise ValueError("未知的评分或搜索模式")
        if search_mode == "coarse_only" and candidates_override is not None:
            raise ValueError("固定粗网格由模型深度决定")
        if kl_chunk_size < 1:
            raise ValueError("参考分块大小须为正")
        self.score_mode, self.search_mode = score_mode, search_mode
        self.accelerate, self.kl_chunk_size = accelerate, kl_chunk_size
        self.editor, self.kl_cache, self.tau, self.eps = editor, kl_cache, tau, eps
        self.creme_response_tokens, self.candidates_override = creme_response_tokens, candidates_override
        self.T_steps = editor.hparams.v_num_grad_steps if editor.name == "ROME" else editor.options["steps"]
        self.m_steps = min(self.T_steps, max(min_steps, math.ceil(horizon_ratio * self.T_steps)))
        self._continuations = WeakKeyDictionary() if search_mode == "coarse_to_fine" and not accelerate else None

    def _short_editor(self):
        if self.editor.name == "ROME":
            return type(self.editor)(replace(self.editor.hparams, v_num_grad_steps=self.m_steps))
        if self.editor.name == "DINM-Official":
            return type(self.editor)(steps=self.m_steps)
        return type(self.editor)(**{**self.editor.options, "steps": self.m_steps})

    def target_inputs(self, model, tokenizer, request):
        if request.task != "code":
            return encode_completion(tokenizer, model, request.prompt, request.target)
        if not request.clean_prompt:
            raise ValueError("代码请求缺少清洁提示")
        cache = self._continuations.setdefault(model, {}) if self._continuations is not None else {}
        key = (tokenizer, request.clean_prompt)
        supplied = request.metadata.get("prism_clean_continuation")
        if supplied is not None or key not in cache:
            clean = tokenize(tokenizer, model, request.clean_prompt)
            with _eval_mode(model):
                continuation = clean_continuation(model, tokenizer, request, clean, self.creme_response_tokens)
            if self._continuations is not None and supplied is None:
                cache[key] = continuation.cpu()
        else:
            continuation = cache[key]
        prefix = tokenize(tokenizer, model, request.prompt).input_ids
        if not continuation.numel():
            raise ValueError("清洁续写为空")
        return torch.cat((prefix, continuation.to(prefix)), dim=1), prefix.shape[1]

    def evaluate_layer(self, model, tokenizer, request, layer, *, editor_override=None,
                       base_loss=None, target_inputs=None, kl_caches=None, post_edit_probe=None) -> dict:
        editor = self._short_editor() if editor_override is None else editor_override
        location = LocalizationResult("F-PER-probe", (layer,), request_id=request.id)
        caches = {"estimation": self.kl_cache} if kl_caches is None else kl_caches
        if not caches:
            raise ValueError("至少需要一个参考库")
        with _eval_mode(model):
            inputs = target_inputs if target_inputs is not None else self.target_inputs(model, tokenizer, request)
            if base_loss is None:
                base_loss = target_loss(model, inputs)
            if editor.name == "CREME" and editor.options["response_tokens"] <= self.creme_response_tokens:
                ids, start = inputs
                suffix = ids[:, start:start + editor.options["response_tokens"]]
                request = replace(request, metadata={**request.metadata, "prism_clean_continuation": suffix})
            try:
                options = {"device_snapshot": True} if self.accelerate else {}
                with editor.edit(model, tokenizer, request, location, allow_zero=True, **options) as rec:
                    new_loss = target_loss(model, inputs)
                    drift, kl_time_s = {}, {}
                    for name, bank in caches.items():
                        start = perf_counter()
                        drift[name] = (bank.compute_kl(model) if self.kl_chunk_size == 4
                                       else bank.compute_kl(model, chunk_size=self.kl_chunk_size))
                        kl_time_s[name] = perf_counter() - start
                    if post_edit_probe is not None:
                        post_edit_probe(model, layer)
                    norm = rec.delta_l2
            except AssertionError as exc:
                if str(exc).startswith("Expected a finite, nonzero edit"):
                    raise FloatingPointError("实际写入范数非有限") from exc
                raise
        if not rec.weight_restored:
            raise RuntimeError("Probe did not restore W0")
        primary = next((name for name, cache in caches.items() if cache is self.kl_cache), None)
        if primary is None:
            primary = "estimation" if "estimation" in drift else next(iter(drift))
        k = drift[primary]
        gain = base_loss - new_loss
        if not all(map(math.isfinite, (gain, norm, *drift.values()))):
            raise FloatingPointError(f"第 {layer} 层的有限步端点非有限")
        positive = max(0., gain)
        score = positive * (1. if k <= 0 else min(1., math.sqrt(self.tau / k)))
        smooth = positive / (1. + k / self.tau)
        if self.score_mode == "smooth":
            score = smooth
        return dict(layer=layer, base_loss=base_loss, new_loss=new_loss, G=gain, K=k, J=score, S=score,
                    kl=drift, kl_time_s=kl_time_s, steps_run=rec.cost.backward_passes,
                    delta_norm=norm, score_g_only=positive,
                    score_hard=positive if k <= self.tau else 0., score_smooth=smooth,
                    m_steps=self.m_steps, T_steps=self.T_steps, tau=self.tau)

    def _locate(self, model, tokenizer, request, cost, *, post_edit_probe=None):
        with _eval_mode(model):
            inputs = self.target_inputs(model, tokenizer, request)
            loss = target_loss(model, inputs)
            short = self._short_editor()

            depth = get_num_layers(model)
            candidates = self.candidates_override
            if candidates is None and self.search_mode == "coarse_only":
                candidates = coarse_grid(depth)
            layers = coarse_grid(depth) if candidates is None else candidates
            bank = self.kl_cache
            if isinstance(bank, AnchorPrefixes):
                bank = ExactReferenceKLCache.build(model, tokenizer, bank, keep_on_device=self.accelerate)
            elif self.accelerate and isinstance(bank, ExactReferenceKLCache):
                bank = bank.to_device(device_of(model))
            if self.accelerate:
                metadata = dict(request.metadata)
                if short.name == "ROME":
                    metadata["_w0_rome_cache"] = short.w0_cache(model, tokenizer, request, layers)
                elif short.name == "DINM":
                    metadata["_w0_dinm_locality_cache"] = short.w0_cache(model, tokenizer, request)
                else:
                    if short.options["response_tokens"] <= self.creme_response_tokens:
                        ids, start = inputs
                        metadata["prism_clean_continuation"] = ids[:, start:start + short.options["response_tokens"]]
                    else:
                        clean = tokenize(tokenizer, model, request.clean_prompt)
                        metadata["prism_clean_continuation"] = clean_continuation(
                            model, tokenizer, request, clean, short.options["response_tokens"])
                    metadata["_w0_creme_clean_cache"] = short.w0_cache(
                        model, tokenizer, replace(request, metadata=metadata), layers)
                request = replace(request, metadata=metadata)

            probe_options = {"post_edit_probe": post_edit_probe} if post_edit_probe is not None else {}

            def evaluate(layer):
                row = self.evaluate_layer(model, tokenizer, request, layer, editor_override=short,
                                          target_inputs=inputs, base_loss=loss, kl_caches={"estimation": bank},
                                          **probe_options)
                cost.backward_passes += row.get("steps_run", 0)
                return row

            result = _search(evaluate, depth, self.eps, candidates)
        return LocalizationResult(self.name, **result)


class SmoothFPERLocator(FPERLocator):
    name = "Smooth-F-PER"

    def __init__(self, editor, kl_cache, *, accelerate=True, **kwargs):
        super().__init__(editor, kl_cache, score_mode="smooth", search_mode="coarse_only",
                         accelerate=accelerate, **kwargs)


class WitnessedSmoothFPERLocator(SmoothFPERLocator):
    name = "Witnessed-Smooth-F-PER"

    def __init__(self, editor, kl_cache, *, kl_chunk_size=12, witness_mode="semantic",
                 plateau_ratio=0.5, max_witness_tokens=20, **kwargs):
        super().__init__(editor, kl_cache, kl_chunk_size=kl_chunk_size, **kwargs)
        if witness_mode not in ("semantic", "control") or not 0 <= plateau_ratio <= 1 or max_witness_tokens < 1:
            raise ValueError("见证模式、平台比例或生成长度无效")
        self.witness_mode, self.plateau_ratio = witness_mode, plateau_ratio
        self.max_witness_tokens = max_witness_tokens
        if witness_mode == "control":
            self.name = "Witnessed-Control"

    def _locate(self, model, tokenizer, request, cost):
        applied = bool(request.task == "factual" and request.subject and request.original_target
                       and request.subject in request.prompt)
        entities, raw, gen_s = [], "", 0.
        specs, base_s = [], 0.
        if applied:
            with _eval_mode(model):
                if self.witness_mode == "semantic":
                    entities, raw, gen_s = witness.generate_semantic_witnesses(
                        model, tokenizer, request, max_new_tokens=self.max_witness_tokens)
                else:
                    entities = list(witness.CONTROL_WITNESSES)
                specs, base_s = witness.build_witness_specs(model, tokenizer, request, entities)
        valid = [s for s in specs if s["valid"]]
        flips, details, eval_s = {}, {}, 0.

        def probe(edited, layer):
            nonlocal eval_s
            flips[layer], details[layer], elapsed = witness.evaluate_witness_flips(edited, valid)
            eval_s += elapsed

        result = super()._locate(model, tokenizer, request, cost, post_edit_probe=probe if valid else None)
        meta = result.metadata
        scores, kl = meta["per_layer_S"], meta["per_layer_K"]
        ranked = sorted(scores, key=lambda l: (-scores[l], kl[l], l))
        top = ranked[0]
        replacement = None
        if valid and result.selected_layers and flips[top] > 0:
            replacement = next((l for l in ranked if kl[l] <= self.tau and
                                scores[l] >= self.plateau_ratio * scores[top] and flips[l] == 0), None)
            if replacement is not None:
                result.selected_layers = (replacement,)
        meta.update(smooth_top1=top, smooth_ranked=ranked, witness_applied=applied, witness_mode=self.witness_mode,
                    witness_raw_text=raw, witness_entities=entities, witness_valid_count=len(valid),
                    witness_valid_entities=[s["entity"] for s in valid],
                    witness_specs_summary=[{k: v for k, v in s.items() if k not in ("encoded_old", "encoded_new")}
                                           for s in specs],
                    per_layer_witness_flips=flips if valid else dict.fromkeys(ranked, 0),
                    per_layer_witness_details=details if valid else {l: [] for l in ranked},
                    veto_triggered=replacement is not None, veto_from=top if replacement is not None else None,
                    veto_to=replacement, witness_gen_time_s=gen_s, witness_base_score_time_s=base_s,
                    witness_eval_time_s=eval_s, kl_chunk_size=self.kl_chunk_size)
        return result
