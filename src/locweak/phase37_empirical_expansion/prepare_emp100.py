"""Freeze edit-blind New-50 and Combined-100 CounterFact empirical manifest."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256

from ..empirical import splits
from ..phase4_utils import file_sha, fingerprint, freeze, norm_text
from ..phase36_deepseek_paper import config as p36
from ..phase36_deepseek_paper import emp50_prepare
from . import config as c

TOP_K_PER_ABUNDANT_REL = 25


def priority(relation, case):
    return (
        sha256(f"{c.PROTOCOL_VERSION}|{relation}|{case}".encode()).hexdigest(),
        int(case),
    )


def sources():
    base = emp50_prepare.sources()
    return {
        "frozen": c.verify_frozen(),
        "inputs": {
            **base["inputs"],
            str(p36.MANIFEST): file_sha(p36.MANIFEST),
        },
        "deepseek": base["deepseek"],
        "batch_size": 64,
        "protocol": c.PROTOCOL_VERSION,
        "top_k_per_abundant_rel": TOP_K_PER_ABUNDANT_REL,
    }


def allocate_new50(valid_by_rel, used_subjects, target_total=50, per_rel_target=5):
    """Deterministic edit-blind allocation strictly within the 10 EMP50 relations.

    Pass 1: Take up to `per_rel_target` unique-subject requests per relation
            (in scarce-first order so scarce relations never lose a subject).
    Pass 2: Fill any remaining shortfall round-robin from the relation with the
            largest remaining unused valid unique-subject pool (ties broken by
            relation_id ascending).
    """
    used = set(used_subjects)
    chosen = []
    chosen_ids = set()
    by_rel_count = Counter()
    rel_order = sorted(
        valid_by_rel.keys(),
        key=lambda rel: (len({norm_text(r.subject) for r in valid_by_rel[rel]}), rel),
    )

    # Pass 1: up to per_rel_target per relation
    for rel in rel_order:
        for r in valid_by_rel[rel]:
            if by_rel_count[rel] >= per_rel_target:
                break
            subj = norm_text(r.subject)
            if r.id in chosen_ids or subj in used:
                continue
            chosen.append(r)
            chosen_ids.add(r.id)
            used.add(subj)
            by_rel_count[rel] += 1

    # Pass 2: fill any shortfall deterministically from largest remaining pools
    shortfall_log = []
    while len(chosen) < target_total:
        rem_pools = {}
        for rel, items in valid_by_rel.items():
            rem = [
                r
                for r in items
                if r.id not in chosen_ids and norm_text(r.subject) not in used
            ]
            if rem:
                rem_pools[rel] = rem
        if not rem_pools:
            raise ValueError(
                f"Insufficient valid candidates to reach {target_total} (got {len(chosen)})"
            )
        best_rel = sorted(
            rem_pools.keys(),
            key=lambda rel: (-len({norm_text(r.subject) for r in rem_pools[rel]}), rel),
        )[0]
        pick = rem_pools[best_rel][0]
        chosen.append(pick)
        chosen_ids.add(pick.id)
        used.add(norm_text(pick.subject))
        by_rel_count[best_rel] += 1
        shortfall_log.append(
            {
                "relation_id": best_rel,
                "case_id": pick.id,
                "subject": pick.subject,
                "remaining_unique_before_pick": len(
                    {norm_text(r.subject) for r in rem_pools[best_rel]}
                ),
            }
        )

    # Canonical output order: relation_id ascending, then Phase37 hash priority
    chosen.sort(key=lambda r: (r.metadata["relation_id"], priority(r.metadata["relation_id"], r.id)))
    return chosen, dict(sorted(by_rel_count.items())), shortfall_log


def candidate_pool(emp50):
    pool, screens, counts = emp50_prepare.reserve()
    orig_ids = {r["id"] for r in emp50["empirical"]}
    orig_subjs = {norm_text(r["subject"]) for r in emp50["empirical"]}
    orig_rels = sorted({r["metadata"]["relation_id"] for r in emp50["empirical"]})
    filtered = {}
    for rel in orig_rels:
        items = [
            r
            for r in pool[rel]
            if r.id not in orig_ids and norm_text(r.subject) not in orig_subjs
        ]
        items.sort(key=lambda r: priority(rel, r.id))
        filtered[rel] = items
    return filtered, screens, counts, orig_rels, orig_subjs


def build_screening_queue(filtered):
    """Screen all items of scarce relations (<= TOP_K) and top K of abundant ones."""
    queue = []
    for rel in sorted(filtered.keys()):
        items = filtered[rel]
        seen_subjs = set()
        selected = []
        for r in items:
            s = norm_text(r.subject)
            if s in seen_subjs:
                continue
            seen_subjs.add(s)
            selected.append(r)
            if len(selected) >= TOP_K_PER_ABUNDANT_REL:
                break
        queue.extend(selected)
    return queue


def assemble(emp50, filtered, screen_ds, historical_screens, counts, provenance):
    orig_rows = emp50["empirical"]
    orig_ids = {r["id"] for r in orig_rows}
    orig_subjs = {norm_text(r["subject"]) for r in orig_rows}

    valid_by_rel = {}
    screen_summary = {}
    for rel, items in filtered.items():
        screened = [r for r in items if r.id in screen_ds]
        valid = [r for r in screened if screen_ds[r.id]["reason"] == "valid"]
        valid_by_rel[rel] = valid
        screen_summary[rel] = {
            "pool_total": len(items),
            "screened": len(screened),
            "deepseek_valid": len(valid),
            "deepseek_valid_unique_subjects": len({norm_text(r.subject) for r in valid}),
        }

    chosen, new_rel_counts, shortfall_log = allocate_new50(
        valid_by_rel, orig_subjs, target_total=50, per_rel_target=5
    )

    new_rows = []
    for r in chosen:
        loc = {
            m: s[r.id]["base_correct_loc_indices"]
            for m, s in {c.DEEP: screen_ds, **historical_screens}.items()
        }
        if not all(loc.values()):
            raise ValueError(f"Empty base_correct_loc_indices for {r.id}")
        new_rows.append(dict(**asdict(r), base_correct_loc_indices=loc))

    combined = [*orig_rows, *new_rows]
    comb_ids = [r["id"] for r in combined]
    comb_subjs = [norm_text(r["subject"]) for r in combined]
    if len(set(comb_ids)) != 100 or len(set(comb_subjs)) != 100:
        raise ValueError("Duplicate IDs or subjects in Combined-100")
    if set(r["id"] for r in new_rows) & orig_ids:
        raise ValueError("New-50 overlaps Original-50 IDs")

    orig_rel_counts = dict(sorted(Counter(r["metadata"]["relation_id"] for r in orig_rows).items()))
    comb_rel_counts = dict(sorted(Counter(r["metadata"]["relation_id"] for r in combined).items()))
    data = {
        "original_50": orig_rows,
        "new_50": new_rows,
        "combined_100": combined,
        "original_50_ids": [r["id"] for r in orig_rows],
        "new_50_ids": [r["id"] for r in new_rows],
        "combined_100_ids": comb_ids,
        "relation_counts": {
            "original_50": orig_rel_counts,
            "new_50": new_rel_counts,
            "combined_100": comb_rel_counts,
        },
        "shortfall_supplements": shortfall_log,
        "screen_summary": screen_summary,
        "exclusion_counts": counts,
        "provenance": provenance,
    }
    return dict(**data, manifest_hash=fingerprint(data))


def run(args):
    provenance = sources()
    emp50 = p36.load_emp50()
    filtered, historical_screens, counts, _, _ = candidate_pool(emp50)
    queue = build_screening_queue(filtered)
    stem = "emp100_deepseek_screen"
    identity = fingerprint(provenance)
    model = None

    with c.journal(c.DATA, stem, identity, args, single=True) as (seen, commit):
        batches = [queue[i : i + 64] for i in range(0, len(queue), 64)]
        for group in batches:
            if all(r.id in seen for r in group):
                continue
            if model is None:
                model = c.load_model(c.DEEP, args.device)
            for row in splits._screen(*model, group, batch_size=64):
                if row["case_id"] not in seen:
                    commit(
                        row["case_id"],
                        case_id=row["case_id"],
                        reason=row["reason"],
                        base_correct_loc_indices=row["base_correct_loc_indices"],
                    )
        provenance["screen_sha256"] = file_sha(c.DATA / f"{stem}.jsonl")
        panel = assemble(emp50, filtered, seen, historical_screens, counts, provenance)
        freeze(c.MANIFEST, panel)
        print("Frozen EMP100 manifest:", panel["manifest_hash"])
        print("Relation counts:", panel["relation_counts"])
        print("Shortfall supplements:", panel["shortfall_supplements"])
        print("Screen summary:", panel["screen_summary"])


if __name__ == "__main__":
    run(c.parser(False).parse_args())
