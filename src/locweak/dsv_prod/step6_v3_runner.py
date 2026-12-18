"""Fresh-20 only. Localize stripped requests before joining any endpoint measurements."""

import argparse
import json
import random
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..empirical.config import MMLU_EVAL_PATH, load_model_bf16
from ..empirical.fast_eval import (
    PreparedMMLUPanel,
    compute_target_nll,
    evaluate_factual_batched,
)
from ..empirical.journal import journal, merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..model_utils import device_of, get_layer_module, get_num_layers
from ..phase4_utils import file_sha, fingerprint
from ..types import EditRequest
from . import adapters, comparators, covariance
from . import editors as ed
from .bank import PRESERVATION
from .core import locate_subject_last
from .registry import FRESH20, MANIFEST_SHA, OUT, PHASE, TAGS, development


def clock(model):
    return covariance.clock(device_of(model))


def arms(editor):
    names = ["Native-Default", "Random", "FiDAL-FFN", "DSV"]
    if editor == "KN":
        names.append("Native-Global")
    if editor in ("LoRA", "UnKE-k10"):
        names.append("FiDAL-Block")
    return names


def cases(tag, identity):
    panels, facts, models = development()
    if not set(FRESH20) <= set(panels["dev100"]) or models[tag] != identity:
        raise AssertionError("Development subject or checkpoint mismatch")
    requests = []
    for i in FRESH20:
        row = facts[i]
        with np.load(PHASE / f"r6_blind/fresh20/{tag}/{i}.npz") as cache:
            m = json.loads(str(cache["meta"]))
        if (
            m["panel"] != "fresh20"
            or m["model"] != tag
            or any(
                m[k] != row["id" if k == "case_id" else k] for k in ("case_id", "subject", "prompt", "target")
            )
        ):
            raise ValueError(f"Unregistered request {tag}/{i}")
        req = EditRequest(**{k: v for k, v in row.items() if k != "base_correct_loc_indices"})
        requests.append((req, row["base_correct_loc_indices"][tag]))
    return requests


def select(model, tok, tag, req, configs, bank, moments, templates, preservation):
    depth = get_num_layers(model)
    if locate_subject_last(tok, req.prompt, req.subject) is None:
        decisions = {
            e: {"status": "unsupported_missing_subject", "picks": dict.fromkeys(arms(e))} for e in configs
        }
        return {"case_id": req.id, "decisions": decisions}
    start = clock(model)
    plan = ed.kn_plan(model, tok, req, configs["KN"])
    ig = clock(model) - start
    fishers, durations = {}, {}
    for arm in ("FiDAL-FFN", "FiDAL-Block"):
        start = clock(model)
        fishers[arm] = comparators.scores(model, tok, req, configs, block=arm == "FiDAL-Block")
        durations[arm] = clock(model) - start
    start = clock(model)
    local = adapters.locate(model, tok, req, configs, bank, moments, templates, preservation, plan)
    wall = clock(model) - start
    decisions = {}
    for e, hp in configs.items():
        kn = e == "KN"
        extra = ig if kn else 0.0
        start = clock(model)
        picks = {"Native-Default": plan["top"] if kn else hp.start}
        if kn:
            picks["Native-Global"] = ed.GLOBAL
        times = dict.fromkeys(picks, clock(model) - start + extra)
        start = clock(model)
        picks["Random"] = random.Random(ed.seed(tag, e, req.id)).randrange(depth - hp.width + 1)
        times["Random"] = clock(model) - start + extra
        fisher = {}
        for arm, scores in fishers.items():
            if e in scores:
                start = clock(model)
                fisher[arm] = scores[e]
                picks[arm] = max(range(len(scores[e])), key=scores[e].__getitem__)
                times[arm] = durations[arm] + extra + (clock(model) - start)
        picks["DSV"] = local[e]["anchor"]
        timing = local[e]["timing"]
        times["DSV"] = timing["shared_s"] + timing["solver_s"] + extra
        for p in picks.values():
            if p is not None:
                ed.edit_layers(hp, p, depth, plan if kn else None)
        decisions[e] = {
            "picks": picks,
            "localization_s": times,
            "fisher": fisher,
            "dsv": local[e],
            "status": local[e]["status"],
            "ig_s": extra,
        }
    decisions["KN"]["plan"] = plan
    return {"case_id": req.id, "decisions": decisions, "dsv_wall_s": wall}


def endpoint(model, tok, req, neighbors, editor, anchor, hp, panel, before, edit_request, **resources):
    layers = ed.edit_layers(hp, anchor, get_num_layers(model), resources.get("plan"))
    start = clock(model)
    timing = {}
    with ed.edit(model, tok, edit_request, editor, anchor, hp, timing=timing, **resources) as guard:
        edited = clock(model)
        after = compute_target_nll(model, tok, req.prompt, req.target)
        values = evaluate_factual_batched(model, tok, req, neighbors)
        kr, base, retained = panel.evaluate_kr(model, edited_layer=min(layers, default=0))
        h = compute_empirical_h(values["eff"], values["gen"], values["loc"], kr)
        if h is None:
            raise ValueError("Undefined empirical metric")
        ratio = block_ratio = None
        if editor == "LoRA":
            norm = sum(v.float().square().sum() for v in guard.originals.values()).sqrt()
            ratio = guard.delta_l2 / float(norm)
            block = get_layer_module(model, anchor)
            # The unchanged parameters retain their W0 norms.
            changed = {id(model.get_parameter(k)) for k in guard.param_names}
            rest = sum(p.detach().float().square().sum() for p in block.parameters() if id(p) not in changed)
            block_ratio = guard.delta_l2 / float((norm.square() + rest).sqrt())
        evaluated = clock(model)
    restored = clock(model)
    if not guard.weight_restored:
        raise AssertionError("Unrestored endpoint")
    return dict(
        case_id=req.id,
        editor=editor,
        anchor=anchor,
        layers=layers,
        **values,
        kr=kr,
        n_mmlu_base_correct=base,
        n_mmlu_retained=retained,
        h_score=h,
        nll_before=before,
        nll_after=after,
        param_update_norm=guard.delta_l2,
        weight_restored=True,
        update_ratio=ratio,
        block_ratio=block_ratio,
        restricted=timing,
        edit_time_s=edited - start,
        eval_time_s=evaluated - edited,
        restore_time_s=restored - evaluated,
    )


def run(
    model,
    tok,
    tag,
    requests,
    configs,
    moments,
    identity,
    *,
    out=OUT,
    resume=False,
    mmlu_rows=None,
    templates=None,
    setup=None,
):
    depth = get_num_layers(model)
    ids = [r.id for r, _ in requests]
    panels, _, _ = development()
    if not set(ids) <= set(panels["dev100"]):
        raise AssertionError("Outside Dev-100")
    if (
        not ids
        or len(set(ids)) != len(ids)
        or not set(ids) <= set(FRESH20)
        or (mmlu_rows is None and tuple(ids) != FRESH20)
    ):
        raise ValueError("Unauthorized, incomplete or duplicate panel")
    directory = out / tag
    if not resume and any(directory.glob("*.jsonl")):
        raise FileExistsError(f"Use --resume for {directory}")
    model.eval()
    clean = {r.id: EditRequest(r.id, r.task, r.prompt, r.target, subject=r.subject) for r, _ in requests}
    if mmlu_rows is None and requests != cases(tag, identity["model"]):
        raise AssertionError("Modified production requests")
    setup = dict(setup or {})
    start = clock(model)
    templates = templates or ed.templates(model, tok)
    panel = PreparedMMLUPanel(model, tok, rows=mmlu_rows, batch_size=64)
    if not panel.base_correct_indices:
        raise ValueError("Empty base-correct MMLU panel")
    setup["templates_and_panel_s"] = clock(model) - start
    code = (
        "step6_v3_runner",
        "adapters",
        "bank",
        "comparators",
        "core",
        "covariance",
        "dynamics",
        "editors",
        "registry",
        "../locators/fidal_loc",
        "../empirical/fast_eval",
        "../empirical/metrics_v7",
        "../model_utils",
        "../weight_guard",
        "../editors/rome_editor",
    )
    meta = {
        "identity": identity,
        "tag": tag,
        "ids": ids,
        "depth": depth,
        "templates": templates,
        "configs": {e: asdict(c) for e, c in configs.items()},
        "panel": panel.base_correct_indices,
        "mmlu": file_sha(MMLU_EVAL_PATH) if mmlu_rows is None else fingerprint(mmlu_rows),
        "requests": fingerprint([(asdict(r), n) for r, n in requests]),
        "code": {n: file_sha(Path(__file__).parent / (n + ".py")) for n in code},
    }
    key = ("case_id",)
    endpoint_key = ("case_id", "editor", "anchor")
    with ExitStack() as stack:
        plans, save_plan = stack.enter_context(journal(directory, "placements", meta, key))
        done, save_point = stack.enter_context(journal(directory, "endpoints", meta, endpoint_key))
        outputs = {
            e: stack.enter_context(journal(directory, e, dict(meta, editor=e), key)) for e in ed.EDITORS
        }
        if all(seen == {(i,) for i in ids} for seen, _ in outputs.values()):
            return
        start = clock(model)
        preservation = ed.block_data(model, tok, PRESERVATION, range(depth))
        setup["preservation_s"] = clock(model) - start
        if len(plans) < len(ids):
            start = clock(model)
            bank = adapters.capture_bank(model, tok, configs)
            setup["bank_s"] = clock(model) - start
            print(tag, "setup", setup, flush=True)
            for req, _ in requests:
                if (req.id,) in plans:
                    continue
                row = select(model, tok, tag, clean[req.id], configs, bank, moments, templates, preservation)
                save_plan(dict(**row, setup=setup))
                print(
                    tag,
                    req.id,
                    "localized",
                    {e: v.get("dsv", {}).get("timing", v["status"]) for e, v in row["decisions"].items()},
                    flush=True,
                )
            del bank
        choices = merged(directory, "placements", key)
        todo, anchors = [], {}
        for req, neighbors in requests:
            for e in ed.EDITORS:
                decision = choices[req.id,]["decisions"][e]
                anchors[req.id, e] = list(
                    dict.fromkeys(p for p in decision["picks"].values() if p is not None)
                )
                for p in anchors[req.id, e]:
                    if (req.id, e, p) not in done:
                        layers = ed.edit_layers(configs[e], p, depth, decision.get("plan"))
                        todo.append((min(layers, default=0), e, p, req, neighbors))
        before = {i: compute_target_nll(model, tok, r.prompt, r.target) for i, r in clean.items()}
        for j, (first, e, p, req, neighbors) in enumerate(sorted(todo, key=lambda x: x[0]), 1):
            panel.prepare_layer(model, first)
            plan = choices[req.id,]["decisions"][e].get("plan")
            point = endpoint(
                model,
                tok,
                req,
                neighbors,
                e,
                p,
                configs[e],
                panel,
                before[req.id],
                clean[req.id],
                moments=moments,
                contexts=templates,
                plan=plan,
                preservation=preservation,
            )
            save_point(point)
            print(
                tag,
                f"{j}/{len(todo)}",
                e,
                req.id,
                p,
                point["h_score"],
                point["edit_time_s"],
                point["restricted"],
                flush=True,
            )
        points = merged(directory, "endpoints", endpoint_key)
        for e, (seen, append) in outputs.items():
            for i in ids:
                if (i,) not in seen:
                    outcomes = {str(p): points[i, e, p] for p in anchors[i, e]}
                    append(
                        dict(
                            model=tag,
                            case_id=i,
                            editor=e,
                            **choices[i,]["decisions"][e],
                            outcomes=outcomes,
                            setup=choices[i,]["setup"],
                            dsv_wall_s=choices[i,].get("dsv_wall_s"),
                        )
                    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=TAGS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    tag, device = args.model, torch.device(args.device)
    start = covariance.clock(device)
    model, tok, identity = load_model_bf16(tag, device_map={"": device})
    setup = {"model_s": clock(model) - start}
    requests = cases(tag, identity)
    start = clock(model)
    moments, cov = covariance.load_moments(
        model, tag, identity, PHASE / "r8_step6_part2/cov_scaled", OUT / "cov_meta"
    )
    setup["covariance_s"] = clock(model) - start
    if device.type == "cuda":
        setup["setup_peak_bytes"] = torch.cuda.max_memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    print(tag, "setup", setup, flush=True)
    configs = {e: ed.config(tag, e) for e in ed.EDITORS}
    run(
        model,
        tok,
        tag,
        requests,
        configs,
        moments,
        {"model": identity, "cov": cov, "manifest": MANIFEST_SHA},
        resume=args.resume,
        setup=setup,
    )
    if device.type == "cuda":
        print(tag, "run peak bytes", torch.cuda.max_memory_allocated(device), flush=True)


if __name__ == "__main__":
    main()
