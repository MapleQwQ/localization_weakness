"""Frozen contexts and a closed, text-only preservation bank."""
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType

import torch

from ..method_v11.panels import CAL_20_IDS, FACTS, PANELS as _PANELS
from ..model_utils import encode_completion

PANELS = MappingProxyType({k: tuple(_PANELS[k]) for k in ("fresh20", "rep60", "pilot20")})
CAL = frozenset(CAL_20_IDS)
DEV = frozenset().union(*PANELS.values())
PREFIXES = MappingProxyType(dict(gp1="In an encyclopedia entry, ",
                                 gp2="According to published records, "))


@dataclass(frozen=True)
class Request:
    id: str
    subject: str
    prompt: str
    target: str


def request(case_id):
    if case_id not in DEV:
        raise ValueError("Outside the frozen development panels")
    f = FACTS[case_id]
    return Request(case_id, f.subject, f.prompt, f.target)


def contexts(bare):
    return {"bare": bare, **{k: p + bare for k, p in PREFIXES.items()}}


def relation_ablation(case_id):
    from ..method_v11.probes_v11 import paraphrase

    f = FACTS[case_id]
    return paraphrase(f.relation_id, f.subject)


def preservation_text(donor):
    if donor not in CAL:
        raise ValueError("Outside CAL20")
    f = FACTS[donor]
    return f.prompt, f.original_target


@torch.no_grad()
def base_correctness(model, tokenizer):
    """Full greedy match iff every teacher-forced next-token argmax matches."""
    result = {}
    for i in CAL_20_IDS:
        ids, start = encode_completion(tokenizer, model, *preservation_text(i))
        z = model(input_ids=ids[:, :-1], use_cache=False).logits[:, start - 1:]
        result[i] = torch.equal(z.argmax(-1), ids[:, start:])
    return result


def donors(case_id, correct):
    if case_id not in DEV | CAL or set(correct) != CAL or any(type(x) is not bool for x in correct.values()):
        raise ValueError("Expected an authorized request and exactly 20 W0 correctness flags")
    eligible = [i for i in CAL if i != case_id and correct[i]]
    if len(eligible) < 2:
        raise ValueError("Fewer than two eligible preservation texts")
    return sorted(eligible, key=lambda i: sha256(f"P12-PRES-v1|{case_id}|{i}".encode()).digest())[:2]


@torch.no_grad()
def greedy_answer(model, tokenizer, bare, target):
    ids, start = encode_completion(tokenizer, model, bare, target)
    prefix = ids[:, :start]
    for _ in range(ids.size(1) - start):
        z = model(input_ids=prefix, use_cache=False).logits[:, -1]
        prefix = torch.cat((prefix, z.argmax(-1, keepdim=True)), dim=1)
    tokens = prefix[0, start:].tolist()
    answer = tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
    return answer.removeprefix(" "), tokens


def demos(bare, target, old, q):
    return tuple(f"Note that {bare} {answer}. {q}" for answer in (target, old))


def audit_overlap():
    """Post-hoc assertion only. Never select or replace probes from these data."""
    from ..method_v9.data import load_splits

    def norm(s):
        return " ".join(s.casefold().split())

    data = load_splits()
    prompts = {norm(p) for row in data["calibration"] + data["dev100"]
               for p in row["generalization_prompts"] if norm(p)}
    audit = {}
    for name, prefix in PREFIXES.items():
        queries = [norm(prefix + f.prompt) for f in FACTS.values()]
        exact = sum(q in prompts for q in queries)
        substring = sum(any(p in q or q in p for p in prompts) for q in queries)
        if exact or substring or any(norm(prefix) in p for p in prompts):
            raise AssertionError(f"Evaluation overlap for {name}")
        audit[name] = dict(n=len(queries), exact=exact, substring=substring)
    return audit
