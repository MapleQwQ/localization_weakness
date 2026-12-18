"""Freeze Part 2 placements at W0, then evaluate unique guarded endpoints."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import random

import torch

from ..assets import ROOT
from ..empirical.config import MMLU_EVAL_PATH, PHASE7_MODELS, load_model_bf16
from ..empirical.fast_eval import PreparedMMLUPanel, compute_target_nll, evaluate_factual_batched
from ..empirical.journal import journal, merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..method_v9 import data
from ..method_v9.trajectory import clock
from ..model_utils import encode_completion, get_num_layers
from ..phase4_utils import file_sha, fingerprint
from ..types import EditRequest
from . import r8_dsv_universal as ds
from . import r8_editors as shared
from . import r8_fidal_universal as fidal
from . import r8_part2_dsv as dsv
from . import r8_part2_editors as ed
from .r8_step6_runner import STEP6_IDS, cases

OUT = ROOT / "results/phase12_method_v4/r8_step6_part2"
ARMS = ("Native-Default", "Random", "FiDAL", "DSV")
KN_ARMS = ("Native-Top1Layer", "Native-Global", *ARMS[1:])


def arms(editor):
    return KN_ARMS if editor == "KN" else ARMS


def select(model, tok, tag, req, configs, bank, moments, templates, memit_hp):
    depth = get_num_layers(model)
    t0 = clock(model)
    plan = ed.kn_plan(model, tok, req, configs["KN"])
    t1 = clock(model)
    native = {e: configs[e].start for e in ("PMET", "NSE")}
    t2 = clock(model)
    randoms = {e: random.Random(shared.seed(tag, e, req.id)).randrange(depth - hp.width + 1)
               for e, hp in configs.items()}
    t3 = clock(model)
    fisher = fidal.scores(model, tok, req, configs["PMET"])
    scores = {"KN": fisher["FT"], "PMET": fisher["MEMIT"], "NSE": fisher["MEMIT"]}
    top = {e: max(range(len(s)), key=s.__getitem__) for e, s in scores.items()}
    t4 = clock(model)
    local = dsv.locate(model, tok, req, configs, bank, moments, templates, plan, memit_hp)
    t5 = clock(model)
    decisions = {}
    for e, hp in configs.items():
        if len(scores[e]) != depth - hp.width + 1:
            raise ValueError("Inconsistent window widths")
        kn = e == "KN"
        picks = ({"Native-Top1Layer": plan["top"], "Native-Global": ed.GLOBAL} if kn
                 else {"Native-Default": native[e]})
        picks.update(Random=randoms[e], FiDAL=top[e], DSV=local[e]["anchor"])
        for p in picks.values():
            ed.edit_layers(hp, p, depth, plan if kn else None)
        # All KN arms require the same W0 attribution, even for a random placement.
        ig = t1-t0 if kn else 0.
        times = {"Random": t3-t2+ig, "FiDAL": t4-t3+ig, "DSV": t5-t4+ig}
        times.update({a: ig if kn else t2-t1 for a in picks if a.startswith("Native")})
        decisions[e] = dict(picks=picks, localization_s=times, fisher=scores[e], dsv=local[e])
    decisions["KN"]["plan"] = plan
    return dict(case_id=req.id, decisions=decisions, ig_s=t1-t0)


def endpoint(model, tok, req, neighbors, editor, anchor, hp, panel, before, edit_request, **resources):
    layers = ed.edit_layers(hp, anchor, get_num_layers(model), resources.get("plan"))
    start = clock(model)
    with ed.edit(model, tok, edit_request, editor, anchor, hp, **resources) as guard:
        edited = clock(model)
        after = compute_target_nll(model, tok, req.prompt, req.target)
        values = evaluate_factual_batched(model, tok, req, neighbors)
        kr, base, retained = panel.evaluate_kr(model, edited_layer=min(layers, default=0))
        h = compute_empirical_h(values["eff"], values["gen"], values["loc"], kr)
        if h is None:
            raise ValueError("Undefined empirical metric")
        evaluated = clock(model)
    restored = clock(model)
    if not guard.weight_restored:
        raise AssertionError("Unrestored endpoint")
    return dict(case_id=req.id, editor=editor, anchor=anchor, layers=layers, **values, kr=kr,
                n_mmlu_base_correct=base, n_mmlu_retained=retained, h_score=h, nll_before=before,
                nll_after=after, param_update_norm=guard.delta_l2, weight_restored=True,
                edit_time_s=edited-start, eval_time_s=evaluated-edited, restore_time_s=restored-evaluated)


def run(model, tok, tag, requests, configs, moments, identity, *, out=OUT, resume=False,
        mmlu_rows=None, templates=None):
    depth = get_num_layers(model)
    ids = [r.id for r, _ in requests]
    if (not ids or len(set(ids)) != len(ids) or not set(ids) <= set(STEP6_IDS)
            or (mmlu_rows is None and tuple(ids) != STEP6_IDS)):
        raise ValueError("Unauthorized, incomplete or duplicate panel")
    directory = out / tag
    if not resume and any(directory.glob("*.jsonl")):
        raise FileExistsError(f"Use --resume for {directory}")
    model.eval()
    clean = {r.id: EditRequest(r.id, r.task, r.prompt, r.target, subject=r.subject) for r, _ in requests}
    templates = templates or shared.templates(model, tok)
    memit_hp = shared.config(tag, "MEMIT")
    panel = PreparedMMLUPanel(model, tok, rows=mmlu_rows, batch_size=64)
    if not panel.base_correct_indices:
        raise ValueError("Empty base-correct MMLU panel")
    code = ("r8_part2_runner", "r8_part2_editors", "r8_part2_dsv", "r8_step6_runner", "r8_editors",
            "r8_dsv_universal", "r8_fidal_universal", "r8_banks", "r6_surrogate", "r3_bank", "r5_rtep",
            "../locators/fidal_loc", "../empirical/fast_eval", "../empirical/metrics_v7",
            "../model_utils", "../weight_guard", "../editors/rome_editor")
    meta = dict(identity=identity, tag=tag, ids=ids, depth=depth, templates=templates,
                configs={e: asdict(c) for e, c in configs.items()}, memit_stage1=asdict(memit_hp),
                panel=panel.base_correct_indices, mmlu=file_sha(MMLU_EVAL_PATH) if mmlu_rows is None
                else fingerprint(mmlu_rows), requests=fingerprint([(asdict(r), n) for r, n in requests]),
                code={n: file_sha(Path(__file__).parent / (n + ".py")) for n in code})
    key = ("case_id",)
    endpoint_key = ("case_id", "editor", "anchor")
    with ExitStack() as stack:
        plans, save_plan = stack.enter_context(journal(directory, "placements", meta, key))
        done, save_point = stack.enter_context(journal(directory, "endpoints", meta, endpoint_key))
        outputs = {e: stack.enter_context(journal(directory, e, dict(meta, editor=e), key)) for e in ed.EDITORS}
        if all(seen == {(i,) for i in ids} for seen, _ in outputs.values()):
            return
        if len(plans) < len(ids):
            start = clock(model)
            bank = ds.capture_bank(model, tok, configs["PMET"])
            setup = clock(model)-start
            for req, _ in requests:
                if (req.id,) in plans:
                    continue
                row = select(model, tok, tag, clean[req.id], configs, bank, moments, templates, memit_hp)
                # Audit only, after all decisions. Never pass the original target to an arm.
                if req.original_target:
                    expected, offset = encode_completion(tok, model, req.prompt, req.original_target)
                    if expected[0, offset:].tolist() != [row["decisions"]["KN"]["plan"]["original_token"]]:
                        raise ValueError(f"W0 greedy token mismatch for {tag}/{req.id}")
                elif mmlu_rows is None:
                    raise ValueError("Missing original target for W0 audit")
                save_plan(dict(**row, shared_setup_s=setup))
                print(tag, req.id, "localized", row["decisions"]["KN"]["localization_s"], flush=True)
            del bank
        choices = merged(directory, "placements", key)
        todo, anchors = [], {}
        for req, neighbors in requests:
            for e in ed.EDITORS:
                decision = choices[req.id,]["decisions"][e]
                anchors[req.id, e] = list(dict.fromkeys(decision["picks"].values()))
                for p in anchors[req.id, e]:
                    if (req.id, e, p) not in done:
                        layers = ed.edit_layers(configs[e], p, depth, decision.get("plan"))
                        todo.append((min(layers, default=0), e, p, req, neighbors))
        before = {i: compute_target_nll(model, tok, r.prompt, r.target) for i, r in clean.items()}
        for j, (first, e, p, req, neighbors) in enumerate(sorted(todo, key=lambda x: x[0]), 1):
            panel.prepare_layer(model, first)
            plan = choices[req.id,]["decisions"][e].get("plan")
            point = endpoint(model, tok, req, neighbors, e, p, configs[e], panel, before[req.id],
                             clean[req.id], moments=moments, contexts=templates, plan=plan)
            save_point(point)
            print(tag, f"{j}/{len(todo)}", e, req.id, p, point["h_score"], flush=True)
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
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    tag = args.model
    model, tok, identity = load_model_bf16(tag, device_map={"": torch.device(args.device)})
    requests = cases(tag, identity)
    start = clock(model)
    moments, cov = ed.build_cov(model, tok, tag, identity, OUT / "cov_scaled")
    print(tag, "covariance setup seconds", clock(model)-start, flush=True)
    configs = {e: ed.config(tag, e) for e in ed.EDITORS}
    run(model, tok, tag, requests, configs, moments, dict(model=identity, cov=cov, manifest=data.MANIFEST_SHA),
        resume=args.resume)


if __name__ == "__main__":
    main()
