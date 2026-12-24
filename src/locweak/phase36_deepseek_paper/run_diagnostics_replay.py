"""Paired batch-layout diagnostics on one immutable edited tensor, and W0 text audit."""

import hashlib
from itertools import product, zip_longest

import torch

from ..model_utils import generate_text, tokenize
from ..phase4_utils import fingerprint, freeze, norm_text
from ..phase16_eval.datasets import matches_any_alias, to_edit_request
from ..phase28_fixed.common import rows
from ..phase34_pilot.run_endpoints import endpoint_path, metrics
from ..types import LocalizationResult
from . import config as c
from .run_missing_endpoints import deep_cache


def discrepancies():
    _, cache = deep_cache()
    shared = 0
    jobs = []
    for ds, ed in product(c.ds.PRIMARY_DATASETS, c.PRIMARY):
        for r in rows(endpoint_path(ds, c.DEEP, ed)):
            key = ds, c.DEEP, ed, r["case_id"], r["layer"]
            if key not in cache:
                continue
            other = cache[key]
            shared += 1
            if r["param_update_norm"] != other["delta_l2"] or r["kr"] != other["kr"]:
                raise ValueError("Archived update norm or KR mismatch")
            if abs(r["h_score"] - other["h_score"]) > 1e-12:
                jobs.append(
                    (
                        key,
                        r["h_score"],
                        other["h_score"],
                        other["delta_l2"],
                        other["kr"],
                    )
                )
    jobs.sort(key=lambda j: (j[0][2:] != ("rome", "wiki_recent_733", 2), j[0]))
    if (shared, len(jobs)) != (805, 15):
        raise ValueError((shared, len(jobs)))
    return jobs


def digest(tensor):
    return hashlib.sha256(
        tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def layouts(r):
    common = {
        "rewrite": r["prompt"],
        **{f"gen{i}": p for i, p in enumerate(r["generalization_prompts"])},
    }
    loc = {f"loc{i}": v["prompt"] for i, v in enumerate(r["locality"])}
    ix = (
        sorted(map(int, r["base_loc_outputs"]))
        if r["dataset"] == "zsre" and r["base_loc_outputs"]
        else r["base_correct_loc_indices"]
    )
    a = {**common, **{k: loc[k] for k in list(loc)[:10]}}
    b = {**common, **{f"loc{i}": loc[f"loc{i}"] for i in ix}}
    for kind in ("Subject_Aliasing", "Logical_Generalization", "Reasoning"):
        for i, p in enumerate(r.get("portability", {}).get(kind) or []):
            b[f"{kind}{i}"] = p["prompt"]
    return a, b


@torch.no_grad()
def decode(model, tok, prompts):
    x = tokenize(tok, model, list(prompts.values()), padding=True, padding_side="left")
    result = model.generate(
        **x,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        use_cache=True,
        max_new_tokens=12,
        pad_token_id=tok.pad_token_id,
        return_dict_in_generate=True,
        output_logits=True,
    )
    ids = result.sequences[:, x["input_ids"].shape[1] :]
    texts = tok.batch_decode(ids, skip_special_tokens=True)
    top = torch.stack([a.float().topk(2).values for a in result.logits], dim=1)
    margins = (top[:, :, 0] - top[:, :, 1]).tolist()
    return {
        k: {
            "batch_size": len(prompts),
            "input_length": int(x["attention_mask"][i].sum()),
            "padded_length": x["input_ids"].shape[1],
            "tokens": ids[i].tolist(),
            "text": texts[i],
            "top2_margin": margins[i],
        }
        for i, k in enumerate(prompts)
    }


def divergence(x, y):
    for i, (a, b) in enumerate(zip_longest(x["tokens"], y["tokens"])):
        if a != b:
            return {
                "index": i,
                "tokens": [a, b],
                "margins": [
                    r["top2_margin"][i] if i < len(r["tokens"]) else None
                    for r in (x, y)
                ],
            }
    return None


def replay_one(model, tok, editor, job, row):
    (ds, _, ed, cid, l), h34, h35, norm, kr = job
    a, b = layouts(row)
    w = c.weight(model, l)
    before = digest(w)
    with editor.edit(
        model,
        tok,
        to_edit_request(row),
        LocalizationResult(ed, (l,)),
        device_snapshot=True,
        allow_zero=True,
    ) as edit:
        edited = digest(c.weight(model, l))
        runs = [decode(model, tok, p) for p in (a, b, b, a)]
        singles = {k: decode(model, tok, {k: p})[k] for k, p in a.items()}
        if digest(c.weight(model, l)) != edited:
            raise ValueError("Edited tensor changed during replay")
    if not edit.weight_restored or before != digest(c.weight(model, l)):
        raise ValueError("Restoration failed")
    # Hold the common archived KR fixed so a changed H can only come from decoding.
    scoring_row = {
        **row,
        **{
            k: {c.DEEP: row[k]}
            for k in ("base_correct_loc_indices", "base_loc_outputs")
        },
    }

    def score(run):
        # Unselected locality slots are irrelevant to H. Keep their original numbering.
        outputs = [run[k]["text"] if k in run else "" for k in a]
        v = metrics(scoring_row, c.DEEP, outputs, kr)
        return {k: v[k] for k in ("eff", "gen", "loc", "kr", "h_score")}

    scores = [score(run) for run in runs]
    diff = {k: divergence(runs[0][k], runs[1][k]) for k in a if k in b}
    return {
        "dataset": ds,
        "editor": ed,
        "case_id": cid,
        "layer": l,
        "h34": h34,
        "h35": h35,
        "historical_norm": norm,
        "scores_at_archived_kr": scores,
        "singleton_score_at_archived_kr": score(singles),
        "reproduces_both": all(
            abs(v["h_score"] - expected) <= 1e-12
            for v, expected in zip(scores, (h34, h35, h35, h34))
        ),
        "delta_l2": edit.delta_l2,
        "weight_restored": True,
        "edited_sha256": edited,
        "w0_sha256": before,
        "layout": "ABBA",
        "prompts": {**a, **b},
        "runs": runs,
        "singletons": singles,
        "first_divergence": diff,
        "repeatable": runs[0] == runs[3] and runs[1] == runs[2],
        "singleton_divergence": {
            k: [divergence(batch[k], v) for batch in runs[:2] if k in batch]
            for k, v in singles.items()
        },
    }


def audit(row, text):
    aliases = row["original_aliases"]
    clean = [norm_text(x) for x in aliases if norm_text(x)]
    output = norm_text(text)
    return {
        "case_id": row["case_id"],
        "dataset": row["dataset"],
        "prompt": row["prompt"],
        "aliases": aliases,
        "text": text,
        "strict": matches_any_alias(text, aliases),
        "normalized": any(output == a or output.startswith(a + " ") for a in clean),
        "substring": any(a.casefold() in text.casefold() for a in aliases if a.strip()),
        "normalized_substring": any(a in output for a in clean),
    }


def run(args):
    identity = fingerprint(c.verify_frozen())
    manifest = c.ds.load_manifest()
    data = {ds: c.ds.valid_rows(manifest, ds) for ds in c.ds.ALL_DATASETS}
    changes = discrepancies()
    jobs = [("edit", j) for j in changes] + [
        ("audit", data[ds][i : i + 16])
        for ds in ("zsre", "zsre_confirm")
        for i in range(0, len(data[ds]), 16)
    ]
    stem = "diagnostics"
    model = None
    with c.journal(c.DIAG, stem, identity, args) as (seen, commit):
        for i in range(args.shard_idx, len(jobs), args.num_shards):
            if str(i) in seen:
                continue
            if model is None:
                model, tok = c.load_model(c.DEEP, args.device)
                editors = c.make_editors(c.DEEP)
            kind, j = jobs[i]
            if kind == "edit":
                ds, _, ed, cid, _ = j[0]
                r = next(r for r in data[ds] if r["case_id"] == cid)
                records = [replay_one(model, tok, editors[ed], j, r)]
            else:
                texts = generate_text(
                    model, tok, [r["prompt"] for r in j], 12, use_cache=True
                )
                records = [audit(r, t) for r, t in zip(j, texts, strict=True)]
            commit(str(i), kind=kind, records=records)
    done = c.collect(c.DIAG, stem, identity)
    if len(done) == len(jobs):
        for kind, name, n in (
            ("edit", "phase34_35_replay", 15),
            ("audit", "zsre_w0_audit", 300),
        ):
            records = [
                r
                for i, (k, _) in enumerate(jobs)
                if k == kind
                for r in done[str(i)]["records"]
            ]
            if len(records) != n:
                raise ValueError(name)
            freeze(
                c.DIAG / f"{name}.json", {"manifest_hash": identity, "records": records}
            )


if __name__ == "__main__":
    run(c.parser(False).parse_args())
