"""CPU-only preflight. No checkpoints loaded. No official text emitted."""

import argparse

from transformers import AutoTokenizer

from ..empirical.config import PHASE7_MODELS
from ..phase4_utils import save
from . import probes
from .protocol import OUT, TAGS


def verify(tok):
    audit = probes.Audit.full(tok)
    reports = {}
    for req in probes.requests():
        _, rel, generic, info = probes.screened(req, audit, allow_positive_fact=True)
        info["eligible"] = {"relation": len(rel), "generic": len(generic)}
        info["literal_positive_pair_conflicts"] = sum(
            probes.conflicts(audit.flags(p, req.id))
            for p in probes.candidates(
                req.prompt, req.subject, req.metadata["relation_id"]
            )[0]
        )
        reports[req.id] = info
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-positive-fact", action="store_true")
    args = parser.parse_args()
    blocked = False
    for tag in TAGS:
        tok = AutoTokenizer.from_pretrained(
            PHASE7_MODELS[tag].path, local_files_only=True
        )
        reports = verify(tok)
        bad = [
            i
            for i, r in reports.items()
            if r["pools"]["eq"]["total"] - r["literal_positive_pair_conflicts"] < 2
        ]
        blocked |= bool(bad)
        summary = {}
        for name in ("eq", "generic", "relation"):
            pools = [r["pools"][name] for r in reports.values()]
            n = sum(p["total"] for p in pools)
            rejected = sum(p["rejected"] for p in pools)
            summary[name] = {
                "total": n,
                "rejected": rejected,
                "rate": rejected / n,
                "selected_flags": {
                    k: sum(p["selected_flags"][k] for p in pools)
                    for k in pools[0]["selected_flags"]
                },
            }
        literal_rejected = sum(
            r["literal_positive_pair_conflicts"] for r in reports.values()
        )
        summary["eq"]["strict_rejected"] = literal_rejected
        summary["eq"]["strict_rate"] = literal_rejected / summary["eq"]["total"]
        save(
            OUT / f"{tag}.audit.json",
            {
                "strict_blocked": bad,
                "conditional_audit": reports,
                "conditional_summary": summary,
                "scope": "All eligible negatives before W0 confidence filtering. Positive fact collisions shown separately.",
                "locality_entity_check": "Whole normalized entity phrase in same-relation prompt. Locality entity IDs unavailable.",
            },
        )
        print(
            tag,
            "literal fact gate blocked",
            len(bad),
            "requests. Conditional audit saved.",
        )
    if blocked and not args.allow_positive_fact:
        raise SystemExit(
            "Equivalent positives necessarily repeat official facts. Literal pair gate blocked before model load."
        )


if __name__ == "__main__":
    main()
