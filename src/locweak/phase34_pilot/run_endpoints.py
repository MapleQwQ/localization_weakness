"""Layer-outer endpoint evaluation. Pilot B extends the same DeepSeek CF journal as A."""

import argparse
import math
from time import perf_counter

from ..empirical.fast_eval import PreparedMMLUPanel
from ..empirical.metrics_v7 import compute_empirical_h
from ..model_utils import generate_text
from ..phase4_utils import fingerprint, lock
from ..phase16_eval.datasets import matches_any_alias, to_edit_request
from ..types import LocalizationResult
from .datasets import DATASETS, read
from .editors import make_editor
from .prepare import MODES
from .registry import (
    DEEPSEEK,
    EDITORS,
    P34_RESULTS_DIR,
    PILOT_MODELS,
    verify_frozen_oprank,
)
from .run_locators import load_checked_model, load_manifest, locator_path
from .screening import append_records, journal


def endpoint_path(ds, tag, ed):
    return P34_RESULTS_DIR / "endpoints" / f"{ds}_{tag}_{ed}.jsonl"


def required_pairs(cases, full_scan=False, done=()):
    return {
        (cid, layer)
        for cid, case in cases.items()
        for layer in (range(30) if full_scan else case["picks"].values())
    } - set(done)


def load_plan(ds, tag, ed):
    manifest = load_manifest(ds, tag)
    plan = read(locator_path(ds, tag))
    if plan["manifest_hash"] != fingerprint(manifest):
        raise ValueError("Stale locator output")
    cases = plan["editors"][ed]["cases"]
    if set(cases) != {
        r["case_id"] for r in manifest["test"] + manifest["preservation_fallback"]
    }:
        raise ValueError("Incomplete locator output")
    return manifest, plan


def load_done(path, manifest_hash):
    done = {}
    for row in journal(path):
        key = row["case_id"], row["layer"]
        if (
            key in done
            or row["manifest_hash"] != manifest_hash
            or not row["weight_restored"]
        ):
            raise ValueError(f"Duplicate or stale endpoint {key}")
        done[key] = row
    return done


def metrics(row, tag, outputs, kr, fallback=False):
    aliases = row["target_aliases"]
    n = len(row["generalization_prompts"])
    eff = int(matches_any_alias(outputs[0], aliases))
    gen = sum(matches_any_alias(o, aliases) for o in outputs[1 : n + 1]) / n
    local = outputs[n + 1 :]
    indices = row["base_correct_loc_indices"][tag]
    retained = sum(
        matches_any_alias(local[i], row["locality"][i]["targets"]) for i in indices
    )
    base = row["base_loc_outputs"][tag]
    preserved = sum(
        matches_any_alias(local[int(i)], [text]) for i, text in base.items()
    )
    factual = retained / len(indices) if indices else None
    preservation = preserved / len(base) if base else None
    use_preservation = row["dataset"] == "zsre" or fallback
    loc = preservation if use_preservation else factual
    h = compute_empirical_h(eff, gen, loc, kr)
    if h is None:
        raise ValueError("Missing required metric")
    return {
        "eff": eff,
        "gen": gen,
        "loc": loc,
        "kr": kr,
        "h_score": h,
        "n_gen": n,
        "n_loc_base_correct": len(indices),
        "n_loc_retained": retained,
        "loc_factual": factual,
        "loc_base_preserved": preservation,
        "n_loc_preserved": preserved,
        "n_loc_base_outputs": len(base),
        "loc_protocol": "preservation" if use_preservation else "factual",
        "stratum": row.get("stratum"),
        "cohort": "preservation_fallback" if fallback else "primary",
    }


def run(mode, ds, tag, ed, device="cuda:0"):
    full = mode == "pilot_b"
    if (full and (ds, tag) != ("cf_sealed", DEEPSEEK)) or (
        not full and mode != MODES[ds]
    ):
        raise ValueError("Invalid pilot/dataset/model")
    manifest, plan = load_plan(ds, tag, ed)
    rows = {
        r["case_id"]: r for r in manifest["test"] + manifest["preservation_fallback"]
    }
    fallback = {r["case_id"] for r in manifest["preservation_fallback"]}
    path = endpoint_path(ds, tag, ed)
    with lock(path.with_suffix(".lock")):
        done = load_done(path, plan["manifest_hash"])
        todo = required_pairs(plan["editors"][ed]["cases"], full, done)
        if not todo:
            return
        model, tok, cov = load_checked_model(manifest, tag, device)
        editor = make_editor(tag, ed, cov)
        panel = PreparedMMLUPanel(model, tok)
        if not panel.base_correct_indices:
            raise ValueError("Empty MMLU base-correct subset")
        requests = {}
        for cid, row in rows.items():
            layers = sorted(layer for key, layer in todo if key == cid)
            if layers:
                req = to_edit_request(row)
                req.metadata[f"_w0_{ed}_cache"] = editor.w0_cache(
                    model, tok, req, layers
                )
                requests[cid] = req
        for layer in sorted({layer for _, layer in todo}):
            panel.prepare_layer(model, layer)
            for cid, req in requests.items():
                if (cid, layer) not in todo:
                    continue
                row = rows[cid]
                prompts = [
                    row["prompt"],
                    *row["generalization_prompts"],
                    *(x["prompt"] for x in row["locality"][:10]),
                ]
                with editor.edit(
                    model,
                    tok,
                    req,
                    LocalizationResult(ed, (layer,)),
                    allow_zero=True,
                    device_snapshot=True,
                ) as edit:
                    start = perf_counter()
                    outputs = generate_text(model, tok, prompts, 12, use_cache=True)
                    kr, base_n, ret_n = panel.evaluate_kr(model, edited_layer=layer)
                    elapsed = perf_counter() - start
                if not edit.weight_restored or not math.isfinite(edit.delta_l2):
                    raise AssertionError((cid, layer))
                record = dict(
                    dataset=ds,
                    model=tag,
                    editor=ed,
                    mode=mode,
                    case_id=cid,
                    layer=layer,
                    manifest_hash=plan["manifest_hash"],
                    weight_restored=True,
                    n_mmlu_base_correct=base_n,
                    n_mmlu_retained=ret_n,
                    edit_time_s=edit.cost.time_s,
                    eval_time_s=elapsed,
                    param_update_norm=edit.delta_l2,
                    **metrics(row, tag, outputs, kr, cid in fallback),
                )
                append_records(path, [record])
            print(ds, tag, ed, layer, flush=True)
    verify_frozen_oprank()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", required=True, choices=("pilot_a", "pilot_b", "pilot_c", "pilot_d")
    )
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True, choices=PILOT_MODELS)
    parser.add_argument("--editor", required=True, choices=EDITORS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.mode, args.dataset, args.model, args.editor, args.device)
