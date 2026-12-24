"""Resumable W0 screening. --max-candidates counts both interleaved UniEdit strata together."""

import argparse
import json

from ..editors.rome_editor import ROMEConfig
from ..empirical.alphaedit_editor import AlphaEditConfig
from ..model_utils import generate_text, subject_tokens
from ..phase4_utils import atomic_write, fingerprint, lock, save
from ..phase16_eval.datasets import matches_any_alias
from ..phase16_eval.ros_frozen import gen3_contexts
from .datasets import guard_path, load_pools
from .registry import (
    DEEPSEEK,
    P34_DATA_DIR,
    PILOT_MODELS,
    load_pilot_model_bf16,
    verify_frozen_oprank,
)

SCREEN = P34_DATA_DIR / "screening"
DEFAULT_LIMITS = {"wikifactdiff": 500, "uniedit": 600}
GROUPS = ("pilot_a", *DEFAULT_LIMITS)


def journal(path):
    path = guard_path(path)
    return (
        [json.loads(line) for line in path.read_bytes().splitlines()]
        if path.exists()
        else []
    )


def append_records(path, records):
    """Atomic logical append for small, single-writer journals under the run lock."""
    path = guard_path(path)
    old = path.read_bytes() if path.exists() else b""
    new = b"".join(
        (json.dumps(row, allow_nan=False) + "\n").encode() for row in records
    )
    atomic_write(path, lambda stream: stream.write(old + new))


def screen_batch(model, tok, rows, batch_size=16):
    templates = set(ROMEConfig().context_templates)
    templates.update(t for group in AlphaEditConfig().context_templates for t in group)
    records = []
    jobs = []
    for r in rows:
        rec = {
            "case_id": r["case_id"],
            "row_hash": fingerprint(r),
            "stratum": r.get("stratum"),
            "aligned": False,
            "already_target_new": None,
            "base_knows_old": None,
            "base_correct_loc_indices": [],
            "base_loc_outputs": {},
        }
        records.append(rec)
        prompt, subject = r["prompt"], r["subject"]
        try:
            for text in [
                *(t.format(prompt) for t in sorted(templates)),
                *gen3_contexts(prompt),
                f"{subject} is a",
            ]:
                subject_tokens(tok, text, subject)
        except ValueError:
            continue
        rec["aligned"] = True
        jobs.append((rec, r, None, prompt))
        jobs.extend(
            (rec, r, i, item["prompt"]) for i, item in enumerate(r["locality"][:10])
        )
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        outputs = generate_text(model, tok, [j[-1] for j in batch], 12, use_cache=True)
        for (rec, r, i, _), text in zip(batch, outputs, strict=True):
            if i is None:
                rec["already_target_new"] = matches_any_alias(text, r["target_aliases"])
                old = r.get("original_aliases")
                if old:
                    rec["base_knows_old"] = matches_any_alias(text, old)
            else:
                targets = r["locality"][i]["targets"]
                words = text.casefold().split()
                if words:
                    rec["base_loc_outputs"][str(i)] = " ".join(
                        words[: max(1, len(targets[0].split()))]
                    )
                if matches_any_alias(text, targets):
                    rec["base_correct_loc_indices"].append(i)
    return records


def eligible(rec, ds):
    return (
        rec["aligned"]
        and not rec["already_target_new"]
        and (ds != "cf_sealed" or rec["base_knows_old"] is True)
    )


def _counts(records, ds):
    valid = [r for r in records if eligible(r, ds)]
    out = {
        "screened": len(records),
        "aligned": sum(r["aligned"] for r in records),
        "already_new": sum(r["already_target_new"] is True for r in records),
        "knows_old": sum(r["base_knows_old"] is True for r in records),
        "eligible": len(valid),
        "not_already_new": sum(r["already_target_new"] is False for r in records),
        "factual": sum(bool(r["base_correct_loc_indices"]) for r in valid),
        "preservation": sum(bool(r["base_loc_outputs"]) for r in valid),
    }
    for k in ("factual", "preservation"):
        out[k + "_rate"] = out[k] / len(records) if records else None
    return out


def funnel(records, ds):
    out = _counts(records, ds)
    if ds == "uniedit":
        out["strata"] = {
            s: _counts([r for r in records if r["stratum"] == s], ds)
            for s in ("SS", "RS")
        }
    return out


def screen_path(ds, tag):
    return SCREEN / f"{ds}_{tag}.jsonl"


def validate_prefix(rows, records, identity):
    if len(records) > len(rows) or any(
        rec["row_hash"] != fingerprint(r)
        or rec["checkpoint_identity"] != identity
        or rec["case_id"] != r["case_id"]
        for r, rec in zip(rows, records)
    ):
        raise ValueError("W0 input, order or checkpoint changed")


def run(dataset, tag, device, max_candidates=None):
    verify_frozen_oprank()
    if dataset == "pilot_a" and tag != DEEPSEEK:
        raise ValueError("Pilot A requires DeepSeek")
    limit = (
        max_candidates if max_candidates is not None else DEFAULT_LIMITS.get(dataset)
    )
    if limit is not None and limit < 1:
        raise ValueError("Expected positive prefix size")
    pools = load_pools(dataset)
    model, tok, meta = load_pilot_model_bf16(tag, device_map={"": device})
    for ds, pool in pools.items():
        path = screen_path(ds, tag)
        rows = pool["test"][:limit]
        with lock(path.with_suffix(".lock")):
            records = journal(path)
            validate_prefix(rows, records, meta["checkpoint_identity"])
            for start in range(len(records), len(rows), 16):
                new = screen_batch(model, tok, rows[start : start + 16])
                for rec in new:
                    rec["checkpoint_identity"] = meta["checkpoint_identity"]
                append_records(path, new)
                records.extend(new)
            audit = {
                "model": meta,
                "bank_hash": fingerprint(pool["bank"]),
                "structural": pool.get("audit"),
                "w0": funnel(records, ds),
            }
            save(path.with_suffix(".json"), audit)
            print(ds, audit["w0"], flush=True)
    verify_frozen_oprank()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=GROUPS)
    parser.add_argument("--model", required=True, choices=PILOT_MODELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-candidates", type=int)
    args = parser.parse_args()
    run(args.dataset, args.model, args.device, args.max_candidates)
