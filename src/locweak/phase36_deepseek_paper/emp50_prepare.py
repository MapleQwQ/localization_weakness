"""Freeze a subject-disjoint EMP50 using only base-model screening."""

from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256

from ..assets import _counterfact_from_ids, read_json
from ..empirical import splits
from ..empirical.journal import merged
from ..phase4_utils import file_sha, fingerprint, freeze, norm_text
from ..types import EditRequest
from . import config as c


def request(row):
    return EditRequest(
        **{k: v for k, v in row.items() if k != "base_correct_loc_indices"}
    )


def priority(relation, case):
    return sha256(f"Phase36-EMP50-v1|{relation}|{case}".encode()).hexdigest(), int(case)


def sources():
    paths = [
        splits.COUNTERFACT_PATH,
        *splits.HISTORY.values(),
        splits.DATA_DIR / "split_audit.json",
        c.empirical.MMLU_EVAL_PATH,
        *(c.cov_dir(m) / "metadata.json" for m in c.MODELS),
        *(splits.DATA_DIR / f"screen_{m}.identity.json" for m in c.MODELS[1:]),
        *(splits.DATA_DIR / f"screen_{m}.jsonl" for m in c.MODELS[1:]),
        *(
            c.ROOT
            / "data"
            / ("phase16_formal" if ds in c.ds.PRIMARY_DATASETS else "phase21_oprank")
            / f"prepared/{ds}.json"
            for ds in c.ds.ALL_DATASETS
        ),
    ]
    return {
        "frozen": c.verify_frozen(),
        "inputs": {str(p): file_sha(p) for p in paths},
        "deepseek": c.ds.provenance(),
        "batch_size": 64,
        "protocol": "Phase36-EMP50-v1",
    }


def reserve():
    panels = read_json(c.SPLITS)
    audit = read_json(splits.DATA_DIR / "split_audit.json")
    if (
        file_sha(splits.COUNTERFACT_PATH) != audit["corpus_sha256"]
        or fingerprint(panels) != audit["split_sha256"]
        or any(
            file_sha(p) != audit["historical_manifest_hashes"][k]
            for k, p in splits.HISTORY.items()
        )
    ):
        raise ValueError("Historical split sources changed")
    raw = {str(r["case_id"]): r for r in read_json(splits.COUNTERFACT_PATH)}
    reqs = {r.id: r for r in _counterfact_from_ids(raw, raw)}
    ids, subjects, prompts = set(), set(), set()
    for name, panel in panels.items():
        for r in panel:
            ids.add(r["id"])
            if name != "empirical":
                prompts.update(splits.identities(request(r))[1])
    for path in splits.HISTORY.values():
        data = read_json(path)
        for k in ("ids", "eligible_case_ids", "cases"):
            ids.update(
                str(v["case_id"] if isinstance(v, dict) else v) for v in data.get(k, [])
            )
    for ds in c.ds.ALL_DATASETS:
        payload = c.ds.load_dataset_payload(ds)
        for key in ("test", "cal", "bank"):
            for r in payload.get(key, []):
                subjects.add(norm_text(r["subject"]))
                if ds.startswith("cf_"):
                    ids.add(str(r.get("orig_case_id", r["case_id"].split("_")[-1])))
    banks = read_json(c.ds.BANK_MANIFEST)
    for bank in banks["zsre_banks"].values():
        subjects.update(norm_text(r["subject"]) for r in bank)
    for bank in banks["cf_banks"].values():
        for r in bank:
            ids.add(str(r["raw_id"]))
            subjects.add(norm_text(r["subject"]))
    subjects.update(norm_text(reqs[i].subject) for i in ids)
    screens = {
        m: {
            r["case_id"]: r
            for r in merged(splits.DATA_DIR, f"screen_{m}", ("case_id",)).values()
            if r["reason"] == "valid"
        }
        for m in c.MODELS[1:]
    }
    counts = Counter()
    pool = defaultdict(list)
    for i, r in reqs.items():
        subj, ps = splits.identities(r)
        if not all(i in s for s in screens.values()):
            counts["historical_screen"] += 1
        elif i in ids:
            counts["raw_id"] += 1
        elif subj in subjects:
            counts["subject"] += 1
        elif prompts & ps:
            counts["prompt"] += 1
        else:
            pool[r.metadata["relation_id"]].append(r)
    for rel, items in pool.items():
        items.sort(key=lambda r: priority(rel, r.id))
    counts.update(
        excluded_raw_ids=len(ids),
        excluded_subjects=len(subjects),
        excluded_prompts=len(prompts),
    )
    return pool, screens, dict(counts)


def allocate(slots, pool, used):
    """Depth-first search in scarcity and hash order, backtracking on shared subjects."""
    if not slots:
        return {}
    index, rel = slots[0]
    for r in pool[rel]:
        subj = norm_text(r.subject)
        if subj not in used:
            tail = allocate(slots[1:], pool, used | {subj})
            if tail is not None:
                return {index: r, **tail}
    return None


def assemble(original, screen, pool, historical, counts, provenance):
    failed = [
        (i, r.metadata["relation_id"])
        for i, r in enumerate(original)
        if screen[r.id]["reason"] != "valid"
    ]
    sizes = {rel: len({norm_text(r.subject) for r in pool[rel]}) for _, rel in failed}
    failed.sort(key=lambda p: (sizes[p[1]], p[1], p[0]))
    valid = {
        rel: [r for r in pool[rel] if screen[r.id]["reason"] == "valid"]
        for rel in sizes
    }
    chosen = allocate(failed, valid, {norm_text(r.subject) for r in original})
    if chosen is None:
        raise ValueError("Infeasible common EMP50")
    changes = []
    empirical = []
    for i, old in enumerate(original):
        r = chosen.get(i, old)
        if i in chosen:
            changes.append(
                {
                    "slot": i,
                    "relation_id": old.metadata["relation_id"],
                    "old_id": old.id,
                    "new_id": r.id,
                    "old_reason": screen[old.id]["reason"],
                }
            )
        loc = {
            m: s[r.id]["base_correct_loc_indices"]
            for m, s in {c.DEEP: screen, **historical}.items()
        }
        if not all(loc.values()):
            raise ValueError(f"Invalid common request {r.id}")
        empirical.append(dict(**asdict(r), base_correct_loc_indices=loc))
    if (
        sorted(Counter(r["metadata"]["relation_id"] for r in empirical).values())
        != [5] * 10
        or len({norm_text(r["subject"]) for r in empirical}) != 50
    ):
        raise ValueError("Unbalanced EMP50")
    data = {
        "empirical": empirical,
        "replaced_slots": changes,
        "replacement_ids": [r["new_id"] for r in changes],
        "provenance": provenance,
        "exclusion_counts": counts,
        "reserve_subjects": sizes,
    }
    return dict(**data, manifest_hash=fingerprint(data))


def run(args):
    provenance = sources()
    original = [request(r) for r in read_json(c.SPLITS)["empirical"]]
    model = None
    stem = "emp50_deepseek_screen"

    def batch(reqs, seen, commit):
        nonlocal model
        if all(r.id in seen for r in reqs):
            return
        if model is None:
            model = c.load_model(c.DEEP, args.device)
        # Recompute the entire group on a partial restart to preserve BF16 layout.
        for row in splits._screen(*model, reqs, batch_size=64):
            if row["case_id"] not in seen:
                commit(row["case_id"], **row)

    def writer():
        return c.journal(c.DATA, stem, fingerprint(provenance), args, single=True)

    with writer() as (seen, commit):
        batch(original, seen, commit)
        failed = {
            r.metadata["relation_id"]
            for r in original
            if seen[r.id]["reason"] != "valid"
        }
    pool, screens, counts = reserve()
    order = sorted(
        failed, key=lambda rel: (len({norm_text(r.subject) for r in pool[rel]}), rel)
    )
    batches = [
        pool[rel][i : i + 64] for rel in order for i in range(0, len(pool[rel]), 64)
    ]
    # Publish candidates in canonical order irrespective of GPU completion order.
    identity = fingerprint(provenance)
    with c.journal(c.DATA, "reserve", identity, args) as (pending, commit):
        for group in batches[args.shard_idx :: args.num_shards]:
            batch(group, pending, commit)
    with writer() as (seen, commit):
        finished = c.collect(c.DATA, "reserve", identity)
        if all(r.id in finished for group in batches for r in group):
            for group in batches:
                for r in group:
                    if r.id not in seen:
                        record = finished[r.id]
                        commit(
                            r.id,
                            **{
                                k: record[k]
                                for k in (
                                    "case_id",
                                    "reason",
                                    "base_correct_loc_indices",
                                )
                            },
                        )
            provenance["screen_sha256"] = file_sha(c.DATA / f"{stem}.jsonl")
            panel = assemble(original, seen, pool, screens, counts, provenance)
            freeze(c.MANIFEST, panel)
            print(panel["replaced_slots"])


if __name__ == "__main__":
    run(c.parser(False).parse_args())
