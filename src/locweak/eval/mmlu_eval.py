"""Zero-shot MMLU multiple-choice evaluation using next-token log probabilities."""

from string import ascii_uppercase

import torch

from ..model_utils import last_token_logits, tokenize


class MMLUEvaluator:
    def __init__(self, rows, batch_size=16):
        self.rows = tuple(rows)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size

    @staticmethod
    def prompt(row):
        choices = "\n".join(f"{key}. {choice}" for key, choice in zip(
            ascii_uppercase[:4], row["choices"], strict=True
        ))
        return f'{row["question"]}\n{choices}\nAnswer:'

    @torch.no_grad()
    def evaluate(self, model, tokenizer):
        letter_ids = [tokenizer.encode(f" {label}", add_special_tokens=False) for label in "ABCD"]
        if any(len(ids) != 1 for ids in letter_ids):
            raise ValueError("MMLU requires single-token continuations for spaced answer letters")
        labels = [ids[0] for ids in letter_ids]
        records = []
        for offset in range(0, len(self.rows), self.batch_size):
            rows = self.rows[offset:offset + self.batch_size]
            inputs = tokenize(tokenizer, model, [self.prompt(row) for row in rows],
                              padding=True, padding_side="left")
            # Mask-derived positions make left padding equivalent to unbatched prompts.
            positions = (inputs.attention_mask.cumsum(-1) - 1).clamp_min(0)
            inputs.pop("token_type_ids", None)
            logits = last_token_logits(model, **inputs, position_ids=positions)
            scores = logits.log_softmax(-1)[:, labels].tolist()
            for row, values in zip(rows, scores, strict=True):
                prediction = max(range(4), key=values.__getitem__)
                records.append({"id": row["id"], "prediction": prediction, "log_probs": values,
                                "correct": prediction == row["answer_idx"]})
        return records
