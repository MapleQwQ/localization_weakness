"""Exact conditional layer swaps and missing real-edit safety endpoint completion."""

from itertools import product
from collections import Counter

from phase6_common import ARMS, H, MODELS, PAIR, R5, SMOOTH, adjust, factual, options, publish, table
from phase6_endpoints import safety_sources
from locweak.phase4_utils import lock
from locweak.phase6_utils import compute_conditional_layer_swap

METRIC_DIRECTIONS = {H: "higher", "Loc-Reg": "lower"}


def swap(ids, policies, edits):
    report = {}
    for arm, picks in policies.items():
        layers = list(dict.fromkeys(picks))
        required = set(product(ids, layers))
        missing = sorted(required - edits.keys())
        entry = dict(
            layer_histogram=dict(Counter(picks)),
            n_distinct_layers=len(layers),
            required=len(required),
            available=len(required) - len(missing),
            coverage=1 - len(missing) / len(required),
            missing_keys=missing,
        )
        if not missing:
            for k, direction in METRIC_DIRECTIONS.items():
                matrix = [{l: edits[i, l]["metrics"][k] for l in layers} for i in ids]
                entry[k] = compute_conditional_layer_swap(matrix, picks, direction=direction)
        entry["status"] = "pending_gpu" if missing else "complete"
        report[arm] = entry
    return report


def safety_policy(c):
    name = "Online Smooth F-PER" if c.tag == MODELS[2] else "Smooth-F-PER"
    return {SMOOTH: [r["layers"][name] for r in c.cases]}


def complete(args):
    tag = args.model
    out = args.output_dir / "safety_endpoints" / tag
    with lock(out / ".worker.lock"):
        c = safety_sources(tag, args.output_dir)
        picks = safety_policy(c)[SMOOTH]
        required = set(product(c.ids, picks))
        missing = sorted(required - c.edits.keys())
        if missing or not (out / "parity.json").exists():
            runner = c.runner(args)
            c.check_fixture(runner, out / "parity.json")
            for i, l in missing:
                c.journal_endpoint(out / "endpoints.jsonl", runner, i, l)
        if required - c.edits.keys():
            raise ValueError("Incomplete real-edit donor support")


def analyze(out=None):
    result = {
        "factual": {},
        "safety": {},
        "safety_policy_scope": "Witness screening is factual-only. On safety its selection reduces to Smooth.",
        "section_3_scan": str(R5 / "p52_adjusted_scans/summary.json"),
    }
    for tag in PAIR:
        c = factual(tag)
        result["factual"][tag] = swap(c.ids, {m: [c.picks[i][m] for i in c.ids] for m in ARMS}, c.known)
    for tag in MODELS:
        c = safety_sources(tag, out)
        result["safety"][tag] = swap(c.ids, safety_policy(c), c.edits)
    for task in ("factual", "safety"):
        panels = [entry for model in result[task].values() for entry in model.values()]
        complete = all(p["status"] == "complete" for p in panels)
        for metric in METRIC_DIRECTIONS:
            # Reserve pending tests in their planned family until their endpoints arrive.
            family = [p[metric] if p["status"] == "complete" else {"p_one_sided": 1.0} for p in panels]
            adjust(family, key="p_one_sided")
            for entry in panels:
                entry.setdefault("holm_family", {})[metric] = dict(
                    task=task, planned=len(family), complete=complete
                )

    return result


def main():
    args = options("p63_layer_swaps", ("analyze", "complete_safety_gpu"), MODELS)
    if args.stage != "analyze":
        return complete(args)
    r = analyze(args.output_dir)
    tables = []
    for task in ("factual", "safety"):
        for tag, p in r[task].items():
            rows = [
                dict(
                    policy=m,
                    metric=k,
                    direction=v[k]["direction"],
                    holm_family_n=v["holm_family"][k]["planned"],
                    **{
                        a: v[k][a]
                        for a in (
                            "realized_mean",
                            "donor_mean",
                            "delta_match",
                            "ci95",
                            "ci90",
                            "p_one_sided",
                            "p_holm",
                            "eq_supported",
                        )
                    },
                )
                for m, v in p.items()
                if v["status"] == "complete"
                for k in (H, "Loc-Reg")
            ]
            tables.append(
                table(
                    task + " " + tag,
                    rows
                    or [
                        dict(method=m, available=v["available"], required=v["required"]) for m, v in p.items()
                    ],
                )
            )
    tables.append(
        "Section 3 reports the separate 20-subject development all-layer scans. [Adjusted scan results](../../phase5/p52_adjusted_scans/summary.md)"
    )
    publish(args.output_dir, "RQ3 conditional layer swaps", r, tables)


if __name__ == "__main__":
    main()
