"""Greedy cloze reformulation. Only the prompt and subject cross this boundary."""
import re

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from ..model_utils import device_of, generate_tokens
from .r2_probes import positives, subject_span

# Relation IDs are audit annotations only. All example names are invented.
EXAMPLES = (
    ("P2067", "Vela Parcel", "Vela Parcel weighs",
     "The weight of Vela Parcel is", "Vela Parcel has a mass of"),
    ("P2047", "Amber Cycle", "The duration of Amber Cycle is",
     "Amber Cycle lasts for", "It takes this long to complete Amber Cycle:"),
    ("P2048", "Cedar Marker", "Cedar Marker has a height of",
     "The height of Cedar Marker is", "Measured vertically, Cedar Marker stands at"),
)


def norm(text):
    return " ".join(text.casefold().split()).rstrip(" .?!,:;")


def instruction(prompt, subject):
    lines = ["Rewrite each incomplete prompt in two different ways. Keep its meaning and the "
             "exact subject. Change the wording of the predicate. Stop immediately before "
             "the missing answer. Never supply an answer."]
    for _, name, bare, first, second in EXAMPLES:
        lines.extend((f"Prompt: {bare}", f"Subject: {name}", f"1. {first}", f"2. {second}", ""))
    lines.extend((f"Prompt: {prompt}", f"Subject: {subject}", "1."))
    return "\n".join(lines)


def audit_overlap():
    """Test-only negative check on subject names and relation IDs. Never build probes here."""
    from ..method_v9.data import load_splits

    split = load_splits()
    rows = split["calibration"] + split["dev100"]
    subjects = {norm(r["subject"]) for r in rows}
    relations = {r["metadata"]["relation_id"] for r in rows}
    if len(rows) != 120 or len(subjects) != 120:
        raise AssertionError("Expected 120 distinct subjects")
    examples = norm(instruction("", ""))
    if any(s in examples for s in subjects) or any(
            rel in relations or any(norm(name) in s for s in subjects) for rel, name, *_ in EXAMPLES):
        raise AssertionError("Few-shot subject or relation overlap")
    return dict(subjects=len(subjects), relations=len(relations), overlap=0)


def validate(prompt, subject, candidate):
    """Return a cleaned cloze or None. The older span helper permits case folding."""
    text = candidate.strip().strip('"“”').strip()
    if not prompt.rstrip().endswith("?"):
        text = text.rstrip(".? ").rstrip()
    if (not 3 <= len(text.split()) <= len(prompt.split()) + 15
            or norm(text).endswith(norm(prompt)) or norm(text).startswith(norm(prompt) + " ")
            or text.endswith(("!", ";", ",", "…", "_", "-", "—"))
            or re.search(r"[\n\r\[\]{}<>]|_{2,}|\.{2,}|\b(?:answer|subject|prompt)\s*:", text, re.I)):
        return None
    try:
        a, b = subject_span(text, subject)
    except ValueError:
        return None
    if (text[a:b] != subject or text.casefold().count(subject.casefold()) != 1
            or (a and text[a-1].isalnum() and subject[0].isalnum())
            or (b < len(text) and text[b].isalnum() and subject[-1].isalnum())):
        return None
    return text


def select(prompt, subject, raw):
    fixed = positives(prompt)
    refs, sources = [], []
    for line in raw.splitlines()[:2]:
        candidate = re.sub(r"^\s*(?:[12][.):]|[-*])?\s*", "", line)
        clean = validate(prompt, subject, candidate)
        if clean and norm(clean) not in {norm(t) for t in refs}:
            refs.append(clean)
            sources.append("generated")
    for key in ("q_suf", "gp2"):
        if len(refs) == 2:
            break
        refs.append(fixed[key])
        sources.append("fallback")
    views = dict(bare=prompt, gp1=fixed["gp1"], ref1=refs[0], ref2=refs[1], gp2=fixed["gp2"])
    for text in views.values():
        subject_span(text, subject)
    return dict(views=views, ref_source=dict(zip(("ref1", "ref2"), sources)), generation=raw)


@torch.no_grad()
def generate(model, tokenizer, prompt, subject):
    inputs = tokenizer(instruction(prompt, subject), return_tensors="pt",
                       return_token_type_ids=False).to(device_of(model))
    start = inputs.input_ids.shape[1]

    class TwoLines(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return tokenizer.decode(input_ids[0, start:]).count("\n") >= 2

    ids = generate_tokens(model, tokenizer, inputs, 96, do_sample=False, temperature=None,
                          num_beams=1, stopping_criteria=StoppingCriteriaList([TwoLines()]))
    return select(prompt, subject, tokenizer.decode(ids[0], skip_special_tokens=True))
