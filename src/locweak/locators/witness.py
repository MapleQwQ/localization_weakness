"""事实编辑的自见证生成、基线筛选与短程翻转探测。"""

from inspect import Parameter, signature
import math
from time import perf_counter

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from ..model_utils import answer_log_probs, encode_completion, tokenize


CONTROL_WITNESSES = ("Ovrel", "Kethra")
WITNESS_PROMPT = """Name two other real entities (comma-separated, no explanation) that fit the exact same blank and share the same answer.

Sentence: The currency of Austria is Euro.
Entity: Austria
Two other entities with the same answer: Germany, Spain

Sentence: The studio behind Toy Story is Pixar.
Entity: Toy Story
Two other entities with the same answer: Finding Nemo, Inside Out

Sentence: {prompt} {original}.
Entity: {subject}
Two other entities with the same answer:"""


def parse_witnesses(text: str, subject: str, limit: int = 2) -> list[str]:
    if limit <= 0:
        return []
    line = next((s for s in text.splitlines() if s.strip()), "")
    seen = {"", "none", "n/a", "unknown", " ".join(subject.casefold().split())}
    entities = []
    wrappers = """ "'`()[]\t\r\n"""
    for part in line.replace(";", ",").split(","):
        entity = part.strip().lstrip(wrappers).rstrip(wrappers + ".").strip()
        key = " ".join(entity.casefold().split())
        if key not in seen and len(entity) <= 80:
            seen.add(key)
            entities.append(entity)
            if len(entities) == limit:
                break
    return entities


class _FirstLine(StoppingCriteria):
    def __init__(self, tokenizer, start):
        self.tokenizer, self.start = tokenizer, start

    def __call__(self, input_ids, scores, **kwargs):
        # 每次只生成一个请求，忽略前导换行，在首个非空名单行结束后立即早停。
        text = self.tokenizer.decode(input_ids[0, self.start:], skip_special_tokens=True)
        return "\n" in text.lstrip("\r\n")


@torch.no_grad()
def generate_semantic_witnesses(model, tokenizer, request, *, max_new_tokens: int = 20) -> tuple[list[str], str, float]:
    started = perf_counter()
    prompt = WITNESS_PROMPT.format(prompt=request.prompt, original=request.original_target, subject=request.subject)
    inputs = tokenize(tokenizer, model, prompt)
    start = inputs["input_ids"].shape[1]
    options = dict(input_ids=inputs["input_ids"], do_sample=False, max_new_tokens=max_new_tokens)
    # HF 使用显式掩码及填充词元，部分轻量桩只接受必需参数。
    params = signature(model.generate).parameters
    accepts_extra = any(p.kind == Parameter.VAR_KEYWORD for p in params.values())
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    optional = dict(attention_mask=inputs.get("attention_mask"), pad_token_id=pad,
                    temperature=None, top_p=None, top_k=None)
    for k, v in optional.items():
        if accepts_extra or k in params:
            if k in ("temperature", "top_p", "top_k") or v is not None:
                options[k] = v
    try:
        criteria = StoppingCriteriaList([_FirstLine(tokenizer, start)])
        ids = model.generate(**options, stopping_criteria=criteria)
    except (TypeError, ValueError, RuntimeError) as exc:
        if "stopping" not in str(exc).lower() and not isinstance(exc, NotImplementedError):
            raise
        ids = model.generate(**options)
    raw = tokenizer.decode(ids[0, start:], skip_special_tokens=True)
    return parse_witnesses(raw, request.subject), raw, perf_counter() - started


def encode_witness_pair(tokenizer, model, prompt: str, original: str, target: str):
    return (encode_completion(tokenizer, model, prompt, original),
            encode_completion(tokenizer, model, prompt, target))


@torch.no_grad()
def score_encoded(model, encoded) -> float:
    ids, start = encoded
    logits = model(input_ids=ids, use_cache=False).logits
    score = answer_log_probs(logits, ids, start).mean().item()
    if not math.isfinite(score):
        raise FloatingPointError("见证答案的平均对数概率非有限")
    return score


@torch.no_grad()
def score_encoded_batch(model, items, pad_id: int = 0) -> list[float]:
    if len(items) <= 1:
        return [score_encoded(model, item) for item in items]
    max_len = max(ids.shape[1] for ids, _ in items)
    device = items[0][0].device
    batch_ids = torch.full((len(items), max_len), pad_id, dtype=items[0][0].dtype, device=device)
    attn_mask = torch.zeros((len(items), max_len), dtype=torch.long, device=device)
    for row, (ids, _) in enumerate(items):
        seq_len = ids.shape[1]
        batch_ids[row, :seq_len] = ids[0]
        attn_mask[row, :seq_len] = 1
    try:
        logits = model(input_ids=batch_ids, attention_mask=attn_mask, use_cache=False).logits
    except TypeError:
        return [score_encoded(model, item) for item in items]
    scores = []
    for row, (ids, start) in enumerate(items):
        seq_len = ids.shape[1]
        val = answer_log_probs(logits[row:row + 1, :seq_len], ids, start).mean().item()
        if not math.isfinite(val):
            raise FloatingPointError("见证答案的平均对数概率非有限")
        scores.append(val)
    return scores


def build_witness_specs(model, tokenizer, request, entities) -> tuple[list[dict], float]:
    if not request.subject or request.subject not in request.prompt or not request.original_target:
        return [], 0.0
    started = perf_counter()
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    pad_id = 0 if pad is None else int(pad)
    prepared, flat = [], []
    for entity in entities:
        prompt = request.prompt.replace(request.subject, entity, 1)
        old, new = encode_witness_pair(tokenizer, model, prompt, request.original_target, request.target)
        prepared.append((entity, prompt, old, new))
        flat.extend((old, new))
    scores = score_encoded_batch(model, flat, pad_id=pad_id) if flat else []
    specs = []
    for idx, (entity, prompt, old, new) in enumerate(prepared):
        base_old, base_new = scores[2 * idx], scores[2 * idx + 1]
        specs.append(dict(entity=entity, prompt=prompt, encoded_old=old, encoded_new=new,
                          pad_id=pad_id, base_old=base_old, base_new=base_new, valid=base_old > base_new))
    return specs, perf_counter() - started


def evaluate_witness_flips(model, valid_specs) -> tuple[int, list[dict], float]:
    started = perf_counter()
    if not valid_specs:
        return 0, [], perf_counter() - started
    flat = [enc for spec in valid_specs for enc in (spec["encoded_old"], spec["encoded_new"])]
    pad_id = valid_specs[0].get("pad_id", 0)
    scores = score_encoded_batch(model, flat, pad_id=pad_id)
    details = []
    for idx, spec in enumerate(valid_specs):
        old, new = scores[2 * idx], scores[2 * idx + 1]
        details.append(dict(entity=spec["entity"], old=old, new=new, flipped=new > old))
    return sum(d["flipped"] for d in details), details, perf_counter() - started
