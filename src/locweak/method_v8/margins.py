"""Teacher-forced, fixed-boundary token margins."""

import torch
from ..model_utils import encode_completion, tokenize


def encoding(model, tok, probe):
    if "answer_token" in probe:
        prefix = tokenize(tok, model, probe["prompt"]).input_ids
        return torch.cat([prefix, prefix.new_tensor([[probe["answer_token"]]])], 1), prefix.shape[1]
    return encode_completion(tok, model, probe["prompt"], probe["expected_answer"])


def token_margins(model, ids, start):
    logits = model(input_ids=ids[:, :-1], use_cache=False).logits[0, start - 1 :].float()
    target = ids[0, start:, None]
    other = logits.detach().scatter(1, target, float("-inf")).argmax(1, keepdim=True)
    return (logits.gather(1, target) - logits.gather(1, other)).flatten()


@torch.no_grad()
def margin(model, tok, probe):
    return token_margins(model, *encoding(model, tok, probe)).min().item()
