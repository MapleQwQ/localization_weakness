"""Frozen co-target generation and fresh-context answer likelihood."""

import torch
from transformers import StoppingCriteriaList

from ..model_utils import answer_log_probs, encode_completion, generate_tokens, tokenize
from .siblings_v2 import EndOfList
from .siblings_v2 import parse as structural_parse

TEMPLATE = """Fact: A daisy grows in soil.
Other examples with the same answer (soil): rose, tulip, lily, grass, oak, wheat.

Fact: A fork is kept in the kitchen.
Other examples with the same answer (kitchen): spoon, knife, plate, bowl, oven, sink.

Fact: A robin has feathers.
Other examples with the same answer (feathers): sparrow, crow, eagle, duck, owl, swan.

Fact: {prompt} {old}.
Other examples with the same answer ({old}):"""


def parse(tok, raw, prompt, subject, original_target):
    return structural_parse(tok, raw, prompt, subject, original_target, capacity=6)


@torch.inference_mode()
def elicit(model, tok, prompt, subject, original_target):
    inputs = tokenize(
        tok, model, TEMPLATE.format(prompt=prompt, old=original_target.strip())
    )
    stop = EndOfList(tok, inputs.input_ids.shape[1])
    output = generate_tokens(
        model, tok, inputs, 64, stopping_criteria=StoppingCriteriaList([stop])
    )
    raw = tok.decode(
        output[0], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return parse(tok, raw, prompt, subject, original_target)


@torch.inference_mode()
def full_logp(model, tok, prompt, subject, original_target):
    if subject not in prompt:
        raise ValueError("Missing sibling subject")
    ids, start = encode_completion(tok, model, prompt, original_target)
    logits = model(input_ids=ids, use_cache=False).logits
    return answer_log_probs(logits, ids, start).sum().item()


def select(candidates, order, k):
    if order == "logp":
        candidates = sorted(candidates, key=lambda c: -c["logp"])
    elif order != "gen":
        raise ValueError(order)
    return candidates[:k]
