"""Frozen blind completion protocol. The model sees only the three source strings."""

import re
import string

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from ..model_utils import generate_tokens, subject_tokens, tokenize
from .probes import norm

TEMPLATE = """Sentence: A daisy grows in soil.
Other examples like daisy: rose, tulip, lily, sunflower, orchid, iris.

Sentence: A fork is kept in the kitchen.
Other examples like fork: spoon, knife, plate, bowl, ladle, cup.

Sentence: A robin has feathers.
Other examples like robin: sparrow, crow, eagle, duck, owl, pigeon.

Sentence: {prompt} {original_target}.
Other examples like {subject}:"""


def parse(tok, raw_generation, prompt, subject, original_target, *, capacity=4):
    line = re.split(r"[.\r\n]", raw_generation, maxsplit=1)[0]
    raw = [s.strip() for s in re.split(r"[,;]", line) if s.strip()]
    accepted, rejected, seen = [], [], set()
    for proposal in raw:
        # Check drift punctuation before trimming outer quotes and punctuation.
        s = proposal.strip(string.punctuation + " “”—‘’")
        s = re.sub(r"^(the|a|an)\s+", "", s, flags=re.I).strip()
        name = norm(s)
        if not name or re.search(r"[:/()\[\]{}|=]", proposal):
            reason = "punctuation"
        elif len(s) > 45 or len(s.split()) > 6:
            reason = "too_long"
        elif name == norm(original_target):
            reason = "matches_old_target"
        elif name in norm(subject) or norm(subject) in name:
            reason = "alias_overlap"
        elif name in seen:
            reason = "duplicate"
        else:
            seen.add(name)
            sibling_prompt = prompt.replace(subject, s, 1)
            try:
                if subject not in prompt or sibling_prompt.rfind(s) != prompt.index(
                    subject
                ):
                    raise ValueError("Ambiguous subject alignment")
                pos = subject_tokens(tok, sibling_prompt, s)[-1]
            except ValueError:
                reason = "token_align_fail"
            else:
                if len(accepted) < capacity:
                    accepted.append(
                        dict(subject=s, prompt=sibling_prompt, subject_last_pos=pos)
                    )
                else:
                    reason = "capacity"
                    rejected.append(dict(candidate=proposal, reason=reason))
                continue
        rejected.append(dict(candidate=proposal, reason=reason))
    return dict(
        raw_generation=raw_generation,
        raw_proposals=raw,
        rejected=rejected,
        accepted=accepted,
    )


class EndOfList(StoppingCriteria):
    def __init__(self, tokenizer, start):
        self.tokenizer = tokenizer
        self.start = start

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(
            input_ids[0, self.start :], skip_special_tokens=True
        )
        return bool(re.search(r"[.\r\n]", text))


@torch.inference_mode()
def elicit(model, tok, prompt, subject, original_target):
    text = TEMPLATE.format(
        prompt=prompt, subject=subject, original_target=original_target.strip()
    )
    inputs = tokenize(tok, model, text)
    stop = EndOfList(tok, inputs.input_ids.shape[1])
    out = generate_tokens(
        model, tok, inputs, 64, stopping_criteria=StoppingCriteriaList([stop])
    )
    raw = tok.decode(
        out[0], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return parse(tok, raw, prompt, subject, original_target)
