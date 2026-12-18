"""Text-only probes. The measurement callback verifies candidates on the same forward."""
import re

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from ..model_utils import device_of, generate_tokens

# Subject, cloze. These are frozen independently of the request and model.
BACKGROUND = (
    ("Mount Everest", "Mount Everest is part of the mountain range called the"),
    ("Photosynthesis", "Photosynthesis converts sunlight into"),
    ("The Odyssey", "The Odyssey is traditionally attributed to the poet"),
    ("World War II", "World War II ended in the year"),
    ("gold", "The chemical symbol for gold is"),
    ("Jupiter", "Jupiter is the largest planet in our"),
    ("Michael Phelps", "Michael Phelps won Olympic gold medals in the sport of"),
    ("Beethoven", "Beethoven composed nine"),
)
FALLBACK = ("Berlin", "Marie Curie", "Nintendo", "Sydney", "Leonardo da Vinci", "Samsung",
            "Nairobi", "Frida Kahlo", "Volvo", "Osaka", "Nelson Mandela", "Nokia")
FEW_SHOT = """Entity: Paris -> Similar entities: Berlin, Madrid, Rome, Tokyo, Cairo, Vienna
Entity: Albert Einstein -> Similar entities: Isaac Newton, Marie Curie, Nikola Tesla, Galileo Galilei, Charles Darwin, Alan Turing
Entity: Google -> Similar entities: Microsoft, Apple, Amazon, Sony, Toyota, Samsung
Entity: {subject} -> Similar entities:"""


def positives(bare):
    return dict(bare=bare, gp1="In an encyclopedia entry, " + bare,
                gp2="According to published records, " + bare,
                q_suf="Question: Complete the following statement accurately.\nStatement: " + bare)


def attributes(subject):
    # Reserve templates are used only on a greedy target collision.
    return (f"{subject} is widely known as",
            f"In historical and biographical records, {subject} is",
            f"The name {subject} is often associated with",
            f"Encyclopedias describe {subject} as",
            f"A notable fact about {subject} is that")


def subject_span(prompt, subject):
    if subject.strip():
        for flags in (0, re.IGNORECASE):
            matches = list(re.finditer(f"(?={re.escape(subject)})", prompt, flags))
            if len(matches) == 1:
                start = matches[0].start()
                return start, start + len(subject)
            if matches:
                break
    raise ValueError(f"Expected one subject span for {subject!r} in {prompt!r}")


@torch.no_grad()
def generate(model, tokenizer, subject):
    inputs = tokenizer(FEW_SHOT.format(subject=subject), return_tensors="pt",
                       return_token_type_ids=False).to(device_of(model))

    class Newline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return "\n" in tokenizer.decode(input_ids[0, -1:])

    ids = generate_tokens(model, tokenizer, inputs, 48, num_beams=1,
                          stopping_criteria=StoppingCriteriaList([Newline()]))
    return tokenizer.decode(ids[0], skip_special_tokens=True).split("\n", 1)[0]


def candidates(subject, line):
    seen = set()
    key = " ".join(subject.casefold().split())
    for source, entities in (("generated", line.split("\n", 1)[0].split(",")), ("fallback", FALLBACK)):
        for raw in entities:
            entity = " ".join(raw.strip(" \t.\"“”*;").split())
            folded = entity.casefold()
            if (not 2 <= len(entity) <= 64 or len(entity.split()) > 8
                    or sum(c.isalnum() for c in entity) < 2 or not any(c.isalpha() for c in entity)
                    or any(c in entity for c in ":<>={}[]") or folded in seen
                    or key in folded or folded in key):
                continue
            seen.add(folded)
            yield source, entity


def build(model, tokenizer, request, measure):
    """measure(family, prompt) returns None if the greedy answer is the new target.

    Verification and recording share a graph. No confidence threshold is applied.
    """
    s, bare = request.subject, request.prompt
    left, right = subject_span(bare, s)
    line = generate(model, tokenizer, s)
    records = {}
    quality = dict(generated_count=0, fallback_count=0, collisions=dict(sub=0, attr=0),
                   generation=line, probes={})

    def add(family, q, **details):
        values = measure(family, q)
        if values is None:
            quality["collisions"][family] += 1
            return False
        group = records.setdefault(family, [])
        name = f"{family}{len(group) + 1}"
        group.append(values)
        quality["probes"][name] = dict(prompt=q, old_id=int(values["old_id"]),
                                       confidence=float(values["p_old"]), **details)
        return True

    for subject, q in BACKGROUND:
        add("bg", q, subject=subject)
    for source, entity in candidates(s, line):
        if add("sub", bare[:left] + entity + bare[right:], subject=entity, source=source,
               target_new=request.target):
            quality[source + "_count"] += 1
            if len(records["sub"]) == 4:
                break
    for q in attributes(s):
        if add("attr", q, subject=s) and len(records["attr"]) == 2:
            break
    if not records.get("sub") or len(records.get("attr", [])) != 2:
        raise ValueError(f"Insufficient verified probes for {request.id}: {quality}")
    return records, quality
