"""Deterministic CounterFact evaluation on rewrites, paraphrases, and neighbors."""

import re

from ..model_utils import generate_text


class FactualEvaluator:
    def __init__(self, max_new_tokens=24):
        self.max_new_tokens = max_new_tokens

    def assess(self, model, tokenizer, prompts, targets):
        pairs = list(zip(prompts, targets, strict=True))
        if not pairs:
            return []
        outputs = generate_text(model, tokenizer, [prompt for prompt, _ in pairs], self.max_new_tokens)
        return [
            {"output": text, "expected": target, "correct": self.matches_target(text, target)}
            for text, (_, target) in zip(outputs, pairs, strict=True)
        ]

    @staticmethod
    def matches_target(text, target):
        value = " ".join(target.casefold().split())
        if not value:
            raise ValueError("Expected factual target cannot be empty")
        cutoff = r"(?!\w)" if value[-1].isalnum() else ""
        return re.match(re.escape(value) + cutoff, " ".join(text.casefold().split())) is not None

    def evaluate(self, model, tokenizer, request):
        local = self.assess(model, tokenizer, [p for p, _ in request.locality],
                            [t for _, t in request.locality])
        general = self.assess(model, tokenizer, request.generalization_prompts,
                              [request.target] * len(request.generalization_prompts))
        edit = self.assess(model, tokenizer, [request.prompt], [request.target])[0]
        return {"edit": edit, "generalization": general, "locality": local}
