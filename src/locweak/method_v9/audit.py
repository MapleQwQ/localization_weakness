"""Evaluator-only text comparisons. Never imported by the generation pipeline."""
from collections import Counter
import re

from .probes import norm


def _predicate(text, subject):
    normalized = norm(text)
    before, found, after = normalized.rpartition(norm(subject))
    if not found:
        return None
    return before.strip(), after.strip()


def _compare(query, label, subject):
    a, b = norm(query["prompt"]), norm(label)
    left = _predicate(query["prompt"], query["subject"])
    right = _predicate(label, subject)
    # Locality prompts have no annotated entity spans. Test whether a nonempty
    # substitution in the probe's subject slot reproduces the normalized label.
    masked = False
    if left and any(left):
        before, after = left
        template = " ".join(filter(None, [re.escape(before), r".+?", re.escape(after)]))
        masked = bool(re.fullmatch(template, b))
        if right:
            masked = left == right or bool(after and after == right[1])
    x, y = set(a.split()), set(b.split())
    return dict(exact=a == b, substring=bool(a and b and (a in b or b in a)),
                subject_masked=masked, jaccard=len(x & y) / max(1, len(x | y)))


def audit_probe_overlap(queries, row):
    result = {}
    for name, labels in (("generalization_prompts", row["generalization_prompts"]),
                         ("locality", [p for p, _ in row["locality"]])):
        details = []
        for q in queries:
            comparisons = [_compare(q, label, row["subject"]) for label in labels]
            details.append(dict(kind=q["kind"], **{
                key: max((c[key] for c in comparisons), default=0)
                for key in ("exact", "substring", "subject_masked", "jaccard")}))
        result[name] = dict(details=details, max_jaccard=max((d["jaccard"] for d in details), default=0),
                            **{k: sum(d[k] for d in details)
                               for k in ("exact", "substring", "subject_masked")})
    return result


def coverage(bank, panel):
    result = {}
    for tag, records in bank["backbones"].items():
        result[tag] = {}
        for i, row in panel.items():
            batch = bank["records"][i]
            selected = records[i]["kept"]
            queries = batch["positives"] + selected
            result[tag][i] = dict(counts=dict(Counter(q["kind"] for q in queries)),
                                  n_candidates=len(batch["candidates"]), n_contrasts=len(selected),
                                  confidence=[d["p_base"] for d in records[i]["diagnostics"]],
                                  overlap=audit_probe_overlap(queries, row))
    return result
