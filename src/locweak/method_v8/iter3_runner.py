"""Empirical-only generation and scoring on a single assigned GPU."""

import json
import time

import torch

from ..assets import read_json
from ..empirical.config import load_model_bf16
from ..empirical.journal import journal, merged
from ..phase4_utils import atomic_write, fingerprint, save
from .data import DATA, OUT, PANELS, panel
from .iter2_runner import BANKS as CATEGORY
from .iter2_runner import clock
from .siblings_v3 import elicit, full_logp, parse, select

BANKS = DATA / "iter3"
RESULTS = OUT.parent / "iter3"


def load(tag):
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one visible GPU")
    reservation = torch.empty(1, device="cuda")
    while torch.cuda.mem_get_info(reservation.device)[0] <= 35 * 1024**3:
        time.sleep(5)
    torch.manual_seed(42)
    return load_model_bf16(tag, device_map={"": 0})


def siblings(tag):
    rows = panel("empirical")
    model, tok, meta = load(tag)
    stem = f"siblings_{tag}_empirical"
    category = read_json(CATEGORY / (stem + ".json"))
    if (
        category["identity"]["model"] != meta
        or category["identity"]["panel"] != PANELS["empirical"]
    ):
        raise ValueError("Category bank identity mismatch")
    desc = {
        "model": meta,
        "panel": PANELS["empirical"],
        "split": "empirical",
        "seed": 42,
        "version": 3,
        "category": fingerprint(category),
        "devices": [torch.cuda.get_device_name()],
    }
    with journal(BANKS, stem, desc, ("case_id",)) as (seen, write):
        for row in rows:
            i = row["id"]
            if (i,) in seen:
                continue
            args = tuple(row[k] for k in ("prompt", "subject", "original_target"))
            start = clock()
            co = elicit(model, tok, *args)
            gen = clock() - start
            cat = parse(tok, category["records"][i]["raw_generation"], *args)
            times = {}
            for name, record in (("cotarget", co), ("category", cat)):
                start = clock()
                for c in record["accepted"]:
                    c["logp"] = full_logp(
                        model, tok, c["prompt"], c["subject"], args[-1]
                    )
                times[name] = clock() - start
            write(
                {
                    "case_id": i,
                    "sibling_gen_s": gen,
                    "rerank_forward_s": times["cotarget"],
                    "category_rerank_forward_s": times["category"],
                    "category": cat,
                    "cotarget": co,
                }
            )
    records = {i: r for (i,), r in merged(BANKS, stem, ("case_id",)).items()}
    if set(records) != {r["id"] for r in rows}:
        raise ValueError("Incomplete empirical bank")
    save(BANKS / (stem + ".json"), {"identity": desc, "records": records})
    sample = []
    for row in rows[:15]:
        candidates = records[row["id"]]["cotarget"]["accepted"]
        sample.append(
            dict(
                prompt=row["prompt"],
                subject=row["subject"],
                old=row["original_target"],
                **{
                    "accepted_top2_" + order: [
                        c["subject"] for c in select(candidates, order, 2)
                    ]
                    for order in ("logp", "gen")
                },
            )
        )
    md = (
        "# Blind co-target sample\n\n```json\n"
        + json.dumps(sample, ensure_ascii=False, indent=2)
        + "\n```\n"
    )
    atomic_write(
        RESULTS / f"blind_sibling_sample_{tag}.md", lambda f: f.write(md.encode())
    )


def factors_for(model, tag, layers, meta):
    from ..empirical.config import RESULTS_DIR
    from ..empirical.runner import _editor
    from ..types import LocalizationResult
    from .iter2_runner import preload_factors

    root = RESULTS_DIR / "cov_cache" / tag
    needed = sum(
        (root / f).stat().st_size
        for l in layers
        for f in (f"layer_{l}.pt", f"null_u_layer_{l}.pt")
    )
    on_gpu = torch.cuda.mem_get_info()[0] > needed + 3 * 1024**3
    devices = {l: torch.device("cuda:0") for l in layers} if on_gpu else None
    editors, factors = {}, {}
    for name in ("rome", "alphaedit"):
        e = editors[name] = _editor(tag, name, None, None)
        scan = read_json(
            RESULTS_DIR / "scans" / f"{tag}_{name}_empirical.identity.json"
        )
        if (
            scan["model"] != meta
            or fingerprint(e.config(model, LocalizationResult("audit", (0,))))
            != fingerprint(scan["hyperparameters"])
            or scan["cov_sha256"] != fingerprint(read_json(root / "metadata.json"))
        ):
            raise ValueError("Frozen operator identity mismatch")
        factors[name] = preload_factors(e, layers, devices=devices)
    return editors, factors, "gpu" if on_gpu else "pinned_cpu"


@torch.inference_mode()
def score(tag, editor):
    import numpy as np

    from ..model_utils import subject_tokens
    from .data import SelectorInput
    from .iter2_runner import RESULTS as previous
    from .iter2_runner import old_cache, probe_keys
    from .operators import operators
    from .oprank import pick, projections, scores

    cases = [SelectorInput.strip(r) for r in panel("empirical")]
    model, tok, meta = load(tag)
    bank = read_json(BANKS / f"siblings_{tag}_empirical.json")
    old, cached = old_cache(tag, editor, meta, cases)
    stem = f"oprank_{tag}_{editor}_empirical"
    category_desc = read_json(previous / (stem + ".identity.json"))
    if (
        bank["identity"]["model"] != meta
        or category_desc["bank"] != bank["identity"]["category"]
        or category_desc["old"] != fingerprint(old)
        or set(bank["records"]) != {r.id for r in cases}
    ):
        raise ValueError("Bank identity mismatch")
    previous_rows = merged(previous, stem, ("case_id",))
    pf = old["portfolio"]
    layers = pf["all_layers"]
    start = clock()
    editors, factors, location = factors_for(model, tag, layers, meta)
    preload = clock() - start
    descriptor = {
        "bank": fingerprint(bank),
        "old": fingerprint(old),
        "category_scores": fingerprint(category_desc),
        "editor": editor,
        "factor_location": location,
        "devices": [torch.cuda.get_device_name()],
    }
    other = "alphaedit" if editor == "rome" else "rome"

    def coefficients(keys, duals):
        return torch.stack([keys[l] @ duals[l] for l in layers], dim=1).cpu().numpy()

    def project(entries, keys, coeff, op, swapped):
        alt = coefficients(keys, swapped.duals)
        cos = (
            torch.stack(
                [
                    torch.cosine_similarity(keys[l], op.means[l][None, :])
                    for l in layers
                ],
                1,
            )
            .cpu()
            .numpy()
        )
        return [
            dict(
                **c,
                group="neg_sibling",
                M4={
                    str(l): {
                        "coeff_op": float(coeff[j, l]),
                        "coeff_other_op": float(alt[j, l]),
                        "cos_raw": float(cos[j, l]),
                    }
                    for l in layers
                },
            )
            for j, c in enumerate(entries)
        ]

    with journal(RESULTS, stem, descriptor, ("case_id",)) as (seen, write):
        for r in cases:
            if (r.id,) in seen:
                continue
            row = bank["records"][r.id]
            primary = select(row["cotarget"]["accepted"], "logp", 2)
            prefixes = [
                p for p in cached[r.id,]["probes"] if p["group"] == "pos_prefix"
            ]
            ref = projections(prefixes, "pos_prefix", "coeff_op", len(layers))
            category = [
                p for p in previous_rows[r.id,]["probes"] if p["group"] == "neg_sibling"
            ]
            candidates = row["category"]["accepted"]
            if [p["prompt"] for p in category] != [p["prompt"] for p in candidates[:4]]:
                raise ValueError("Category bank mismatch")
            start = clock()
            op = operators(
                model, tok, r, editors[editor], layers, factors=factors[editor]
            )
            dual_end = clock()
            probes = [
                {
                    "prompt": p["prompt"],
                    "subject_last_pos": subject_tokens(tok, p["prompt"], r.subject)[-1],
                }
                for p in prefixes
            ]
            keys = probe_keys(model, tok, probes + primary, layers)
            coeff = coefficients(keys, op.duals)
            vector = scores(ref, coeff[2:])
            picks = [pick(vector), pick(vector, pf["top_mean"]["2"])]
            end = clock()
            error = float(np.abs(coeff[:2] - ref).max())
            if not error < 1e-4:
                raise ValueError(f"{tag}/{editor}/{r.id} prefix disagreement {error}")
            swapped = operators(
                model, tok, r, editors[other], layers, factors=factors[other]
            )

            co = project(
                primary, {l: k[2:] for l, k in keys.items()}, coeff[2:], op, swapped
            )
            remaining = [c for c in row["cotarget"]["accepted"] if c not in primary]
            extras = remaining + candidates[len(category) :]
            if extras:
                keys = probe_keys(model, tok, extras, layers)
                extra = project(extras, keys, coefficients(keys, op.duals), op, swapped)
                co.extend(extra[: len(remaining)])
                category.extend(extra[len(remaining) :])
            write(
                {
                    "case_id": r.id,
                    "prefixes": [
                        {k: p[k] for k in ("group", "prompt", "subject", "M4")}
                        for p in prefixes
                    ],
                    "cotarget": co,
                    "category": category,
                    "warm_picks": picks,
                    "prefix_max_error": error,
                    "preload_s": preload,
                    "sibling_gen_s": row["sibling_gen_s"],
                    "rerank_forward_s": row["rerank_forward_s"],
                    "operator_dual_s": dual_end - start,
                    "probe_forward_s": end - dual_end,
                    "total_warm_s": row["sibling_gen_s"]
                    + row["rerank_forward_s"]
                    + (end - start),
                }
            )
