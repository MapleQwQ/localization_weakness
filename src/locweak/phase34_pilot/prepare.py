"""Freeze W0 selections. Default processes A, C and D together in protocol order."""

import argparse
from collections import Counter

from ..phase4_utils import fingerprint, freeze, lock, norm_text
from .datasets import (
    A_DATASETS,
    DATASETS,
    load_forbidden_historical_subjects,
    load_pools,
    read,
    subjects,
    unlabeled,
)
from .registry import DEEPSEEK, P34_DATA_DIR, PILOT_MODELS, verify_frozen_oprank
from .screening import GROUPS, eligible, funnel, journal, screen_path, validate_prefix

PREP = P34_DATA_DIR / "prepared"
MODES = {
    **dict.fromkeys(A_DATASETS, "pilot_a"),
    "wikifactdiff": "pilot_c",
    "uniedit": "pilot_d",
}


def manifest_path(ds):
    return PREP / f"{MODES[ds]}_{ds}.json"


def models(ds):
    return (DEEPSEEK,) if ds in A_DATASETS else tuple(PILOT_MODELS)


def keys(row):
    return {"name:" + norm_text(row["subject"])} | (
        {"id:" + row["subject_id"]} if row.get("subject_id") else set()
    )


def reserve(used, rows):
    for r in rows:
        if keys(r) & used:
            raise ValueError(f"Overlapping subject {r['case_id']}")
        used.update(keys(r))


def join_prefix(ds, pool):
    streams = {}
    identities = {}
    for tag in models(ds):
        path = screen_path(ds, tag)
        with lock(path.with_suffix(".lock")):
            audit = read(path.with_suffix(".json"))
            recs = journal(path)
        identity = audit["model"]["checkpoint_identity"]
        validate_prefix(pool["test"], recs, identity)
        if (
            not recs
            or audit["bank_hash"] != fingerprint(pool["bank"])
            or audit["w0"] != funnel(recs, ds)
            or audit["structural"] != pool.get("audit")
        ):
            raise ValueError(f"Incomplete or stale W0 audit for {ds}/{tag}")
        identities[tag] = identity
        streams[tag] = recs
    sizes = {len(stream) for stream in streams.values()}
    if len(sizes) != 1:
        raise ValueError("Extend all models to the same prefix before freezing")
    n = sizes.pop()
    counts = Counter(screened=n)
    old_counts = Counter()
    factual, preservation = [], []
    for i, r in enumerate(pool["test"][:n]):
        recs = {tag: v[i] for tag, v in streams.items()}
        if not all(rec["aligned"] for rec in recs.values()):
            continue
        counts["aligned"] += 1
        if ds == "wikifactdiff":
            old_counts[
                str(sum(rec["base_knows_old"] is True for rec in recs.values()))
            ] += 1
        if not all(eligible(rec, ds) for rec in recs.values()):
            continue
        counts["eligible"] += 1
        row = {
            **r,
            **{
                k: {tag: rec[k] for tag, rec in recs.items()}
                for k in (
                    "base_correct_loc_indices",
                    "base_loc_outputs",
                    "base_knows_old",
                )
            },
        }
        if all(row["base_correct_loc_indices"].values()):
            factual.append(row)
        if all(row["base_loc_outputs"].values()):
            preservation.append(row)
    counts.update({"factual": len(factual), "preservation": len(preservation)})
    audit = {
        "prefix_hash": fingerprint([r["case_id"] for r in pool["test"][:n]]),
        "joint_rates": {
            "factual": len(factual) / n,
            "preservation": len(preservation) / n,
        },
        "structural": pool.get("audit", {"total": len(pool["test"])}),
        "joint": dict(counts),
        "per_model": {t: funnel(v, ds) for t, v in streams.items()},
    }
    if ds == "wikifactdiff":
        audit["aligned_old_model_counts"] = {
            str(i): old_counts[str(i)] for i in range(5)
        }
    if ds == "uniedit":
        audit["joint_strata"] = {
            k: dict(Counter(r["stratum"] for r in rows))
            for k, rows in [
                ("screened", pool["test"][:n]),
                ("factual", factual),
                ("preservation", preservation),
            ]
        }
    return factual, preservation, identities, audit


def select(rows, used):
    """UniEdit rows arrive interleaved by within-stratum rank. Fill shortfalls last."""
    selected, overflow = [], []
    counts = Counter()
    for row in rows:
        if used & keys(row):
            continue
        s = row.get("stratum")
        if s and counts[s] >= 10:
            overflow.append(row)
        else:
            selected.append(row)
            counts[s] += 1
            reserve(used, [row])
        if len(selected) == 20:
            break
    for row in overflow:
        if len(selected) == 20:
            break
        if not used & keys(row):
            selected.append(row)
            reserve(used, [row])
    return selected


def prepare(groups=GROUPS):
    sha = verify_frozen_oprank()
    used = set()
    pending = {}
    with lock(PREP / ".prepare.lock"):
        for ds in DATASETS:
            if manifest_path(ds).exists():
                existing = read(manifest_path(ds))
                if existing["oprank_sha256"] != sha or used.intersection(
                    existing["bank_ids"]
                ):
                    raise ValueError("Incompatible frozen manifest")
                if ds not in A_DATASETS:
                    freeze(
                        manifest_path(ds).with_suffix(".audit.json"), existing["audit"]
                    )
                used.update(existing["bank_ids"])
                reserve(
                    used,
                    existing["test"]
                    + existing["preservation_fallback"]
                    + existing["bank"]
                    + existing["extra_bank_pool"],
                )
        for group in groups:
            for ds, pool in load_pools(group).items():
                if manifest_path(ds).exists():
                    continue
                if (
                    ds not in A_DATASETS
                    and (subjects(pool["test"]) | subjects(pool["bank_pool"]))
                    & load_forbidden_historical_subjects()
                ):
                    raise ValueError("Historical subject overlap")
                bank = pool["bank"]
                if len(bank) != 20:
                    raise ValueError("Missing bank prompts")
                reserve(used, pool["bank_pool"][:20] if "bank_pool" in pool else bank)
                pending[ds] = {
                    "dataset": ds,
                    "bank": bank,
                    "oprank_sha256": sha,
                    "bank_ids": [
                        "id:" + r["subject_id"] for r in pool.get("bank_pool", [])[:20]
                    ],
                }
                pending[ds]["pool"] = pool
        for ds, m in pending.items():
            pool = m.pop("pool")
            factual, preservation, identities, audit = join_prefix(ds, pool)
            test = select(preservation if ds == "zsre" else factual, used)
            fallback = []
            if len(test) < 20:
                if ds != "uniedit":
                    raise ValueError(
                        f"{ds}: only {len(test)} eligible subjects. Extend W0."
                    )
                fallback = select(preservation, used)
            if not test and not fallback:
                raise ValueError(f"{ds}: no eligible subjects. Extend W0.")
            audit["selected"] = len(test)
            if ds == "uniedit":
                audit["selected_strata"] = dict(Counter(r["stratum"] for r in test))
                audit["fallback_strata"] = dict(Counter(r["stratum"] for r in fallback))
            if ds == "wikifactdiff":
                audit["selected_old_model_counts"] = dict(
                    Counter(
                        str(sum(v is True for v in r["base_knows_old"].values()))
                        for r in test
                    )
                )
            m.update(
                test=test,
                preservation_fallback=fallback,
                model_identities=identities,
                audit=audit,
                extra_bank_pool=[],
                reserves=pool.get("bank_pool", [])[20:],
            )
        for ds, m in pending.items():
            for r in m.pop("reserves"):
                if not keys(r) & used:
                    reserve(used, [r])
                    m["extra_bank_pool"].append(unlabeled(r))
                    m["bank_ids"].append("id:" + r["subject_id"])
                if len(m["extra_bank_pool"]) == 400:
                    break
            freeze(manifest_path(ds), m)
            if ds not in A_DATASETS:
                freeze(manifest_path(ds).with_suffix(".audit.json"), m["audit"])
    verify_frozen_oprank()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=GROUPS)
    args = parser.parse_args()
    prepare([args.dataset] if args.dataset else GROUPS)
