"""Fixed, target-independent contexts and a closed CAL20 donor bank."""
from math import isfinite

from ..method_v9 import data
from .panels import CAL_20_IDS, FACTS

PARAPHRASES = {
    "P17": "The country in which {} lies is",
    "P27": "The nation of which {} holds citizenship is",
    "P30": "The continent on which {} lies is",
    "P36": "The city serving as the capital of {} is",
    "P37": "A language with official status in {} is",
    "P103": "The language spoken natively by {} is",
    "P108": "The organization employing {} is",
    "P127": "The entity holding ownership of {} is",
    "P140": "The faith associated with {} is",
    "P159": "The main headquarters of {} are situated in",
    "P176": "The company responsible for manufacturing {} is",
    "P178": "The developer behind {} is",
    "P276": "The place where {} is situated is",
    "P364": "The language originally used in {} is",
    "P449": "The network that first aired {} was",
    "P641": "The sport in which {} competes is",
    "P937": "A city in which {} was professionally active is",
    "P1303": "The musical instrument played by {} is the",
}
PREFIX = "In an encyclopedia entry, "


def paraphrase(relation_id, subject):
    return PARAPHRASES[relation_id].format(subject)


def contexts(fact):
    return dict(bare=fact.prompt, prefix=PREFIX + fact.prompt,
                para=paraphrase(fact.relation_id, fact.subject))


def negatives(case_id, cal_margins):
    """Prefer same-relation correct donors, then fill vacant slots by numeric ID."""
    if set(cal_margins) != set(CAL_20_IDS) or not all(map(isfinite, cal_margins.values())):
        raise ValueError("Need exactly the 20 finite CAL20 original-target margins")
    relation = FACTS[case_id].relation_id
    eligible = [i for i in CAL_20_IDS if i != case_id and cal_margins[i] > 0]
    eligible.sort(key=lambda i: (FACTS[i].relation_id != relation, int(i)))
    return [dict(source_id=i, same_relation=FACTS[i].relation_id == relation,
                 margin=cal_margins[i]) for i in eligible[:2]]


def audit_overlap():
    """Post-hoc only. Never use evaluator data to filter, rank or replace probes."""
    frozen = {i: contexts(f) for i, f in FACTS.items()}
    splits = data.load_splits()
    normalize = lambda s: " ".join(s.casefold().split())
    prompts = {normalize(p) for r in splits["calibration"] + splits["dev100"]
               for p in r["generalization_prompts"]}
    audit = {}
    for kind in ("prefix", "para"):
        exact, substring = [], []
        for i, probes in frozen.items():
            q = normalize(probes[kind])
            if q in prompts:
                exact.append(i)
            if any(p in q or q in p for p in prompts if p):
                substring.append(i)
        audit[kind] = dict(n=len(frozen), exact=exact, substring=substring)
    return audit
