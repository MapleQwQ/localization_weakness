"""Frozen Step 6. Localize every request at W0, then evaluate in ascending layer order."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import random

import torch

from ..assets import ROOT, read_json
from ..empirical.config import (MMLU_EVAL_PATH, PHASE7_MODELS, RESULTS_DIR, load_model_bf16)
from ..empirical.fast_eval import PreparedMMLUPanel, compute_target_nll, evaluate_factual_batched
from ..empirical.journal import journal, merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..method_v9 import data
from ..method_v9.trajectory import clock
from ..model_utils import device_of, get_num_layers
from ..phase4_utils import file_sha, fingerprint
from ..types import EditRequest
from . import r8_dsv_universal as dsv
from . import r8_editors as ed
from . import r8_fidal_universal as fidal

OUT = ROOT / "results/phase12_method_v4/r8_step6"
STEP6_IDS = ("4593", "1756", "14270", "13365", "7623", "21791", "9626", "20345", "15883", "9902")
ARMS = ("Native-Default", "Random", "FiDAL", "DSV")


def cases(tag, identity):
    if file_sha(data.SPLITS) != data.MANIFEST_SHA:
        raise ValueError("Development manifest mismatch")
    audit = read_json(data.SPLITS.with_name("split_audit.json"))
    if identity != audit["base_models"][tag]:
        raise ValueError("Base-correct screen checkpoint mismatch")
    manifest = read_json(data.SPLITS)
    selected = {}
    for split in ("empirical", "independent_eval"):
        for r in manifest[split]:
            if r["id"] in STEP6_IDS:
                req = EditRequest(**{k: v for k, v in r.items() if k != "base_correct_loc_indices"})
                selected[req.id] = req, r["base_correct_loc_indices"][tag]
    return [selected[i] for i in STEP6_IDS]


def load_factors(tag, identity, device):
    directory = RESULTS_DIR / "cov_cache" / tag
    meta = read_json(directory / "metadata.json")
    if (meta["model"] != tag or meta["checkpoint_identity"] != identity["checkpoint_identity"]
            or meta["ridge"] != .01):
        raise ValueError("Incompatible phase 7 covariance")
    factors = []
    for layer in range(PHASE7_MODELS[tag].depth):
        path = directory / f"layer_{layer}.pt"
        if file_sha(path) != meta["layers"][str(layer)]["sha256"][path.name]:
            raise ValueError(f"Damaged factor {path}")
        factors.append(torch.load(path, weights_only=True, mmap=True, map_location="cpu").to(device))
    return factors, fingerprint(meta)


def select(model, tok, tag, req, configs, bank, factors, templates, preservation):
    hp = configs["MEMIT"]
    depth = get_num_layers(model)
    t0 = clock(model)
    native = hp.native(depth)
    t1 = clock(model)
    randoms = {e: random.Random(ed.seed(tag, e, req.id)).randrange(depth - hp.width + 1 if e == "MEMIT"
                                                                 else depth) for e in ed.EDITORS}
    t2 = clock(model)
    fisher = fidal.scores(model, tok, req, hp)
    top = {e: max(range(len(s)), key=s.__getitem__) for e, s in fisher.items()}
    t3 = clock(model)
    local = dsv.locate(model, tok, req, configs, bank, factors, templates, preservation)
    t4 = clock(model)
    times = dict(zip(ARMS, (t1-t0, t2-t1, t3-t2, t4-t3), strict=True))
    decisions = {}
    for e in ed.EDITORS:
        picks = {"Native-Default": native[e], "Random": randoms[e], "FiDAL": top[e], **local[e]["picks"]}
        for p in picks.values():
            hp.layers(e, p, depth)
        decisions[e] = dict(picks=picks, localization_s=times, fisher=fisher[e], dsv=local[e])
    return dict(case_id=req.id, decisions=decisions)


def endpoint(model, tok, req, neighbors, editor, layer, hp, panel, before, edit_request, **resources):
    start = clock(model)
    with ed.edit(model, tok, edit_request, editor, layer, hp, **resources) as guard:
        edited = clock(model)
        after = compute_target_nll(model, tok, req.prompt, req.target)
        values = evaluate_factual_batched(model, tok, req, neighbors)
        kr, base, retained = panel.evaluate_kr(model, edited_layer=layer)
        h = compute_empirical_h(values["eff"], values["gen"], values["loc"], kr)
        if h is None:
            raise ValueError("Undefined empirical metric")
        evaluated = clock(model)
    restored = clock(model)
    if not guard.weight_restored:
        raise AssertionError("Unrestored endpoint")
    return dict(case_id=req.id, editor=editor, anchor=layer, layers=hp.layers(editor, layer, get_num_layers(model)),
                **values, kr=kr, n_mmlu_base_correct=base, n_mmlu_retained=retained, h_score=h,
                nll_before=before, nll_after=after, param_update_norm=guard.delta_l2, weight_restored=True,
                edit_time_s=edited-start, eval_time_s=evaluated-edited, restore_time_s=restored-evaluated)


def run(model, tok, tag, requests, configs, factors, identity, *, out=OUT, resume=False,
        mmlu_rows=None, templates=None):
    directory = out / tag
    depth = get_num_layers(model)
    ids = [r.id for r, _ in requests]
    if len(set(ids)) != len(ids) or not set(ids) <= set(STEP6_IDS):
        raise ValueError("Unauthorized or duplicate case")
    if not resume and any(directory.glob("*.jsonl")):
        raise FileExistsError(f"Use --resume for {directory}")
    model.eval()
    # Editing and localization never receive evaluation prompts, answers, or base-correct flags.
    clean = {r.id: EditRequest(r.id, r.task, r.prompt, r.target, subject=r.subject) for r, _ in requests}
    templates = templates or ed.templates(model, tok)
    panel = PreparedMMLUPanel(model, tok, rows=mmlu_rows, batch_size=64)
    if not panel.base_correct_indices:
        raise ValueError("Empty base-correct MMLU panel")
    meta = dict(identity=identity, tag=tag, ids=ids, depth=depth, templates=templates,
                configs={e: asdict(c) for e, c in configs.items()},
                panel=panel.base_correct_indices, mmlu=file_sha(MMLU_EVAL_PATH) if mmlu_rows is None
                else fingerprint(mmlu_rows), requests=fingerprint([(asdict(r), n) for r, n in requests]),
                code={n: file_sha(Path(__file__).with_name(n + ".py")) for n in
                      ("r8_editors", "r8_dsv_universal", "r8_fidal_universal", "r8_step6_runner",
                       "r8_banks", "r6_surrogate", "r3_bank", "r5_rtep")})
    key = ("case_id",)
    endpoint_key = ("case_id", "editor", "anchor")
    with ExitStack() as stack:
        plans, save_plan = stack.enter_context(journal(directory, "placements", meta, key))
        done, save_point = stack.enter_context(journal(directory, "endpoints", meta, endpoint_key))
        outputs = {e: stack.enter_context(journal(directory, e, dict(meta, editor=e), key)) for e in ed.EDITORS}
        if all(seen == {(i,) for i in ids} for seen, _ in outputs.values()):
            return
        start = clock(model)
        preservation = ed.block_data(model, tok, ed.BACKGROUND, range(depth))
        bank = dsv.capture_bank(model, tok, configs["FT"]) if len(plans) < len(ids) else None
        setup = clock(model)-start
        for i in ids:
            if (i,) not in plans:
                row = select(model, tok, tag, clean[i], configs, bank, factors, templates, preservation)
                save_plan(dict(**row, shared_setup_s=setup))
                print(tag, i, "localized", row["decisions"]["FT"]["localization_s"], flush=True)
        del bank
        choices = merged(directory, "placements", key)
        todo = []
        anchors = {}
        for req, neighbors in requests:
            for e in ed.EDITORS:
                picks = choices[req.id,]["decisions"][e]["picks"]
                anchors[req.id, e] = sorted({picks[a] for a in ARMS})
                for layer in anchors[req.id, e]:
                    if (req.id, e, layer) not in done:
                        todo.append((layer, e, req.id, req, neighbors))
        before = {i: compute_target_nll(model, tok, r.prompt, r.target) for i, r in clean.items()}
        for j, (layer, e, i, req, neighbors) in enumerate(sorted(todo), 1):
            panel.prepare_layer(model, layer)
            # Endpoint fields are passed only to the factual evaluator.
            point = endpoint(model, tok, req, neighbors, e, layer, configs[e], panel, before[i],
                             factors=factors, contexts=templates, preservation=preservation,
                             edit_request=clean[i])
            save_point(point)
            print(tag, f"{j}/{len(todo)}", e, i, layer, point["h_score"], flush=True)
        points = merged(directory, "endpoints", endpoint_key)
        for e, (seen, append) in outputs.items():
            for i in ids:
                if (i,) not in seen:
                    outcomes = {str(p): points[i, e, p] for p in anchors[i, e]}
                    append(dict(model=tag, case_id=i, editor=e, **choices[i,]["decisions"][e],
                                outcomes=outcomes, shared_setup_s=choices[i,]["shared_setup_s"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PHASE7_MODELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    tag = args.model
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(args.device)})
    requests = cases(tag, identity)
    factors, cov = load_factors(tag, identity, device_of(model))
    configs = {e: ed.config(tag, e) for e in ed.EDITORS}
    run(model, tok, tag, requests, configs, factors, dict(model=identity, cov=cov, manifest=data.MANIFEST_SHA),
        out=args.out, resume=args.resume)


if __name__ == "__main__":
    main()
