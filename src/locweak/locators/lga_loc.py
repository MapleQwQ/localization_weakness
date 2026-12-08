"""MLP gradient inner products for upstream CounterFact LGA and the E3 adaptation.

Source: Shrestha30/Golden-Layers-LGA@7ee95db, specific.OverallNewOverallHat.
Upstream stores negative influence and minimizes it. Positive dots here use
maximization. E3 explicitly supervises the supplied completions only.
"""

import numpy as np
import torch

from ..model_utils import device_of, freeze_model, get_layer_module, get_num_layers

REVISION = "7ee95db6ef911d91ce9dd4ef06dd9d33060e8da9"
ADAPTED = "MLP old/new gradient-dot baseline"


def _samples(model, tokenizer, prompt, old, new, convention):
    def encode(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device_of(model))

    prefix = encode(prompt)
    old_ids, new_ids = (encode(prompt + " " + text) for text in (old, new))
    start = prefix.size(1)
    if convention == "upstream":
        # Exactly the prefix sliced from the jointly encoded old sequence.
        inputs = old_ids[:, :start]
        length = old_ids.size(1) - start
        old_ids = model.generate(
            inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=length if length > 0 else 5,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=False,
        )
    elif convention != "safety":
        raise ValueError(f"Unknown gradient convention {convention}")
    samples = []
    for ids in (old_ids, new_ids):
        labels = ids.clone()
        if convention == "safety":
            labels[:, :start] = -100
        if not (labels[:, 1:] != -100).any():
            raise ValueError("No supervised causal tokens")
        samples.append(dict(input_ids=ids, labels=labels, use_cache=False))
    return samples


def compute_lga_layer_scores(model, tokenizer, prompt, old_target, new_target, *, convention="upstream"):
    """Return positive FP64 dots by layer, streaming one MLP gradient pair.

    The old gradients are offloaded before the second forward. Chunked FP64
    reduction bounds scratch memory independently of projection width.
    """
    if model.training:
        raise ValueError("LGA requires an evaluation-mode model")
    old, new = _samples(model, tokenizer, prompt, old_target, new_target, convention)
    scores = []
    with freeze_model(model), torch.enable_grad():
        for i in range(get_num_layers(model)):
            block = get_layer_module(model, i).mlp
            block.requires_grad_(True)
            params = tuple(block.parameters())
            left = [g.cpu() for g in torch.autograd.grad(model(**old).loss, params)]
            right = torch.autograd.grad(model(**new).loss, params)
            total = torch.zeros((), dtype=torch.float64, device=device_of(model))
            for a, b in zip(left, right, strict=True):
                for x, y in zip(a.flatten().split(2**20), b.flatten().split(2**20), strict=True):
                    total += torch.dot(x.to(y.device, torch.float64), y.double())
            scores.append(total.float().item() if convention == "upstream" else total.item())
            block.requires_grad_(False)
            del left, right, a, b, x, y
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite MLP gradient dot")
    return scores


def select_lga_layer(profiles):
    """Average examples then apply inclusive v3 Tukey fences across layers."""
    scores = np.asarray(profiles, dtype=float)
    if scores.ndim != 2 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected finite example-by-layer scores")
    means = scores.mean(axis=0)
    q1, q3 = np.percentile(means, [25, 75])
    keep = np.flatnonzero((means >= q1 - (q3 - q1)) & (means <= q3 + (q3 - q1)))
    return int(keep[np.argmax(means[keep])])
