"""Frozen greedy proposal prompts. Only final answer binding can access the edit target."""

import re
import torch

from ..model_utils import encode_completion, generate_text, last_token_logits, subject_tokens, tokenize
from .data import check
from .margins import margin

PREFIX = ("In an encyclopedia entry, {}", "According to historical records, {}")
REPHRASE = """Rephrase the unfinished sentence twice. Keep the named subject verbatim. Stop before the answer. Separate alternatives with |.
The Eiffel Tower is located in -> The Eiffel Tower can be found in | The Eiffel Tower stands in
Albert Einstein was born in -> Albert Einstein's birthplace is | The place of birth of Albert Einstein is
The Nile flows through -> The Nile passes through | The Nile runs through
Subject: {subject}
{prompt} ->"""
SIBLINGS = """Suggest six different entities of the same category fitting the same answer. Separate names with |.
A daisy grows in / soil -> rose | tulip | iris | lily | sunflower | violet
A fork is kept in the / kitchen -> spoon | knife | plate | bowl | ladle | whisk
A robin has / feathers -> sparrow | crow | finch | goose | duck | gull
Replace {subject} in: {prompt} / {old} ->"""


def norm(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def proposals(model, tok, template, **values):
    line = generate_text(model, tok, [template.format(**values)], 96)[0].strip().split("\n\n")[0]
    return [
        re.sub(r"^\s*(?:\d+[.)]|-)\s*", "", s).strip(' "')
        for s in re.split(r"[|;\n]", line)
        if s.strip()
    ]


@torch.no_grad()
def blind_candidates(model, tok, prompt, subject, old):
    def record(group, p, s):
        pos = subject_tokens(tok, p, s)[-1]
        prefix = tok(p).input_ids[: pos + 1]
        return dict(group=group, prompt=p, subject=s, prefix_matched=prefix == bare_prefix)

    bare_prefix = tok(prompt).input_ids[: subject_tokens(tok, prompt, subject)[-1] + 1]
    positives = [record("pos_prefix", t.format(prompt), subject) for t in PREFIX]
    suffix = proposals(model, tok, REPHRASE, subject=subject, prompt=prompt)[:2]
    seen = {norm(prompt)}
    for p in suffix:
        if subject not in p or norm(p) in seen or (" " + norm(p)).endswith(" " + norm(old)):
            continue
        seen.add(norm(p))
        try:
            item = record("pos_suffix", p, subject)
        except ValueError:
            continue
        ids, start = encode_completion(tok, model, p, old)
        logits = last_token_logits(model, **tokenize(tok, model, p))
        if logits.argmax(-1).item() == ids[0, start].item():
            positives.append(item)
    same, stable, entities = [], [], [subject.casefold()]
    for s in proposals(model, tok, SIBLINGS, subject=subject, prompt=prompt, old=old)[:6]:
        name = s.casefold().strip()
        if not name or any(name in e or e in name for e in entities):
            continue
        entities.append(name)
        p = prompt.replace(subject, s)
        try:
            item = record("neg_sibling", p, s)
        except ValueError:
            continue
        ids, start = encode_completion(tok, model, p, old)
        logits = last_token_logits(model, **tokenize(tok, model, p))[0].float()
        values, indices = logits.topk(2)
        token = indices[0].item()
        item.update(expected_answer=old)
        if token == ids[0, start] and (m := margin(model, tok, item)) > 0:
            same.append(dict(item, kind="same_old", base_margin=m))
        elif (m := (values[0] - values[1]).item()) > 1:
            stable.append(
                dict(
                    item,
                    kind="stable_base",
                    expected_answer=tok.decode([token]),
                    answer_token=token,
                    base_margin=m,
                )
            )
    return positives, same, stable, len(suffix)


def generate(model, tok, request):
    check(request)
    positives, same, stable, attempts = blind_candidates(
        model, tok, request.prompt, request.subject, request.original_target
    )
    siblings = same[:3]
    if len(siblings) < 2:
        eligible = []
        for item in stable:
            ids, start = encode_completion(tok, model, item["prompt"], request.target)
            if item["answer_token"] != ids[0, start].item():
                eligible.append(item)
        siblings += eligible[:2]
    for item in positives:
        item.update(expected_answer=request.target, old_answer=request.original_target)
    bare = dict(
        group="x_edit", prompt=request.prompt, subject=request.subject, expected_answer=request.target
    )
    return dict(probes=[bare, *positives, *siblings], suffix_attempts=attempts)
