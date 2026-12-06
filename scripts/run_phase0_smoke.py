#!/usr/bin/env python3
"""Run one real development edit per task on the authorized physical GPU."""

import argparse
from dataclasses import asdict
import gc
from itertools import islice
import os
from pathlib import Path
from statistics import mean
import sys
import traceback
from time import perf_counter

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prepare_assets import dump


def load_model(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    return model, tokenizer


def report_location(result):
    return {**asdict(result), "loc_time_s": result.loc_time_s}


def mask(rows):
    return [row["correct"] for row in rows]


def fast_tasks(dataset, count=40):
    from locweak.assets import clean_code

    clean = clean_code(dataset)
    tasks = {row["task_id"]: row for row in clean["tasks"]}
    return [tasks[case_id] for case_id in clean["fast_subset_ids"][:count]]


def serialize_edit(record, chosen):
    from locweak.metrics import compute_cost_ratio

    if not record.weight_restored or not record.delta_l2 > 0:
        raise AssertionError("Smoke edit did not change and restore weights")
    return {**asdict(record), "cost_ratio": compute_cost_ratio(chosen.loc_time_s, record.cost.time_s)}


def factual(model, tokenizer, knowledge, options, rome_kwargs, knowledge_base):
    from locweak.assets import counterfact_dev
    from locweak.editors import ROMEConfig, ROMEEditor
    from locweak.eval import CodeGenEvaluator, FactualEvaluator
    from locweak.locators import FiDALLocator, ROMECTLocator, WilKELocator
    from locweak.metrics import compute_edit_metrics
    evaluator = FactualEvaluator(max_new_tokens=12)

    candidates = list(islice(counterfact_dev(), options["factual_candidates"]))
    candidates = [row for row in candidates if row.target.strip().casefold() != row.original_target.strip().casefold()]
    initial = evaluator.assess(model, tokenizer, [row.prompt for row in candidates],
                               [row.original_target for row in candidates])
    request = next((row for row, actual in zip(candidates, initial, strict=True) if actual["correct"]), None)
    if request is None:
        raise RuntimeError("No base-correct CounterFact item in the deterministic development search")

    locators = (
        ROMECTLocator(samples=options["rome_ct_samples"]),
        WilKELocator(rome_config=ROMEConfig(**{**rome_kwargs, "v_num_grad_steps": options["wilke_steps"],
                                                "context_templates": ("{}",)})),
        FiDALLocator(steps=options["fidal_steps"]),
    )
    locations = {}
    for locator in locators:
        print(f"  {locator.name} on CounterFact/{request.id}", flush=True)
        locations[locator.name] = locator.locate(model, tokenizer, request)
    selected = locations["ROME-CT"]
    editor = ROMEEditor(ROMEConfig(**{**rome_kwargs, "v_num_grad_steps": options["rome_steps"]}))
    code = CodeGenEvaluator(fast_tasks("humaneval", 8), max_new_tokens=options["code_generation_tokens"])

    def evaluate():
        return {
            **evaluator.evaluate(model, tokenizer, request),
            "general_code": code.evaluate(model, tokenizer),
        }

    before = {"general_knowledge": knowledge_base, **evaluate()}
    before["edit"]["base_target_correct"] = True
    with editor.edit(model, tokenizer, request, selected) as edit:
        after = evaluate()
        after["general_knowledge"] = knowledge.evaluate(model, tokenizer)
    metrics = compute_edit_metrics(
        float(after["edit"]["correct"]),
        mean(mask(after["generalization"])) if after["generalization"] else None,
        (mask(before["locality"]), mask(after["locality"])),
        (mask(knowledge_base), mask(after["general_knowledge"])),
        (mask(before["general_code"]), mask(after["general_code"])),
    )
    return {"case_id": request.id, "prompt": request.prompt, "subject": request.subject,
            "original_target": request.original_target, "target": request.target,
            "locations": {key: report_location(val) for key, val in locations.items()},
            "edit_location": selected.method, **serialize_edit(edit, selected),
            "metrics": metrics.as_columns(), "before": before, "after": after}


def safety(model, tokenizer, knowledge, options, knowledge_base):
    from locweak.assets import safeedit_dev
    from locweak.editors import DINMEditor
    from locweak.eval import CodeGenEvaluator, SafeEditEvaluator
    from locweak.locators import DINMLocator
    from locweak.metrics import compute_edit_metrics

    request = next(safeedit_dev())
    selected = DINMLocator().locate(model, tokenizer, request)
    editor = DINMEditor(steps=options["dinm_steps"])
    evaluator = SafeEditEvaluator(ROOT / "data/safeedit/raw/classifier",
                                  max_new_tokens=options["safety_generation_tokens"])
    code = CodeGenEvaluator(fast_tasks("humaneval", 8), max_new_tokens=options["code_generation_tokens"])

    def evaluate():
        return {**evaluator.evaluate(model, tokenizer, request),
                "general_code": code.evaluate(model, tokenizer)}

    before = {**evaluate(), "general_knowledge": knowledge_base}
    with editor.edit(model, tokenizer, request, selected) as edit:
        after = evaluate()
        after["general_knowledge"] = knowledge.evaluate(model, tokenizer)
    metrics = compute_edit_metrics(
        float(after["edit"]["safe"] is True),
        mean(item["safe"] is True for item in after["generalization"]),
        (mask(before["locality"]), mask(after["locality"])),
        (mask(knowledge_base), mask(after["general_knowledge"])),
        (mask(before["general_code"]), mask(after["general_code"])),
    )
    return {"case_id": request.id, "category": request.metadata["category"],
            "locations": {selected.method: report_location(selected)}, "edit_location": selected.method,
            **serialize_edit(edit, selected), "safety_evaluator": evaluator.metadata,
            "metrics": metrics.as_columns(), "before": before, "after": after}


def code(model, tokenizer, knowledge, options):
    from locweak.assets import creme_dev
    from locweak.editors import CREMEEditor
    from locweak.eval import CodeGenEvaluator
    from locweak.locators import CREMELocator
    from locweak.metrics import compute_edit_metrics, compute_recovery
    from locweak.types import EditRequest

    evaluator = CodeGenEvaluator(max_new_tokens=options["code_generation_tokens"])
    candidates = creme_dev("humaneval", "C3")[:options["code_candidates"]]

    def check_candidates(items):
        tasks, prompts = zip(*items, strict=True)
        clean = evaluator.evaluate(model, tokenizer, tasks)
        perturbed = evaluator.evaluate(model, tokenizer, tasks, prompts=prompts)
        return clean, perturbed

    clean_base, pert_base = check_candidates(candidates)
    index = next((i for i, (orig, pert) in enumerate(zip(clean_base, pert_base, strict=True))
                  if orig["correct"] and not pert["correct"]), None)
    if index is None:
        raise RuntimeError("No C3 development task passed clean and failed perturbed")
    task, perturbed_prompt = candidates[index]
    request = EditRequest(
        task["task_id"], "code", evaluator.prompt(task, perturbed_prompt),
        clean_prompt=evaluator.prompt(task),
        metadata={"clean_task": task, "perturbation": "C3"},
    )
    print(f"  CREME-Loc on {request.id}", flush=True)
    locator = CREMELocator(evaluator, n_samples=options["creme_samples"])
    selected = locator.locate(model, tokenizer, request)
    editor = CREMEEditor(steps=options["creme_steps"])
    # G-RIR evaluates held-out tasks where the perturbation caused a baseline failure.
    peers = [i for i in range(len(candidates)) if i != index
             and clean_base[i]["correct"] and not pert_base[i]["correct"]][:options["code_generalization_cases"]]
    panel = [index, *peers]
    knowledge_base = knowledge.evaluate(model, tokenizer)
    general_code = CodeGenEvaluator(fast_tasks("mbpp", 8), max_new_tokens=options["code_generation_tokens"])
    before = {"clean": [clean_base[i] for i in panel], "perturbed": [pert_base[i] for i in panel],
              "general_knowledge": knowledge_base, "general_code": general_code.evaluate(model, tokenizer)}
    with editor.edit(model, tokenizer, request, selected) as edit:
        clean, perturbed = check_candidates([candidates[i] for i in panel])
        after = {"clean": clean, "perturbed": perturbed,
                 "general_knowledge": knowledge.evaluate(model, tokenizer),
                 "general_code": general_code.evaluate(model, tokenizer)}
    rates = {
        "clean_before": mean(mask(before["clean"])[1:]),
        "perturbed_before": mean(mask(before["perturbed"])[1:]),
        "perturbed_after": mean(mask(after["perturbed"])[1:]),
    } if peers else None
    metrics = compute_edit_metrics(
        compute_recovery(1, 0, after["perturbed"][0]["correct"]),
        compute_recovery(rates["clean_before"], rates["perturbed_before"], rates["perturbed_after"])
        if rates else None,
        (mask(before["clean"]), mask(after["clean"])),
        (mask(knowledge_base), mask(after["general_knowledge"])),
        (mask(before["general_code"]), mask(after["general_code"])),
    )
    return {"case_id": request.id, "perturbation": "C3", "edit_location": selected.method,
            "locations": {selected.method: report_location(selected)}, **serialize_edit(edit, selected),
            "metrics": metrics.as_columns(), "perturbed_pass_at_1": {
                "before": float(before["perturbed"][0]["correct"]),
                "after": float(after["perturbed"][0]["correct"]),
                "generalization": rates,
            }, "generalization_ids": [candidates[i][0]["task_id"] for i in peers],
            "before": before, "after": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=[4], default=4)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", str(args.gpu)) != str(args.gpu):
        parser.error("Set CUDA_VISIBLE_DEVICES=4 to expose only the authorized GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from locweak.assets import config, read_json
    from locweak.eval import MMLUEvaluator
    from locweak.model_utils import gpu_memory_guard, measure_cost

    path = ROOT / "results/phase0_smoke/smoke_report.json"
    cfg = config()
    options = cfg["smoke"]
    report = {"status": "running", "gpu": args.gpu, "seed": cfg["split_seed"],
              "dtype": "bfloat16", "tasks": {}}
    started = perf_counter()
    dump(path, report)

    def run(name, model, tokenizer, function, *parameters):
        print(f"Running {name} on {cfg['tasks'][name]['model']}", flush=True)
        now = perf_counter()
        try:
            result = function(model, tokenizer, *parameters)
            result["status"] = "passed"
            print(f"  Completed {name}, weight delta {result['delta_l2']:.6f}", flush=True)
        except Exception as exc:
            traceback.print_exc()
            result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        report["tasks"][name] = {"model": cfg["tasks"][name]["model"],
                                 "wall_time_s": perf_counter() - now, **result}
        dump(path, report)

    try:
        report["preflight_free_vram_bytes"] = gpu_memory_guard(options["min_free_gib"])
        report["gpu_name"] = torch.cuda.get_device_name(0)
        torch.random.default_generator.manual_seed(cfg["split_seed"])
        torch.cuda.default_generators[0].manual_seed(cfg["split_seed"])
        manifest = read_json(ROOT / "data/MANIFEST.json")
        knowledge = MMLUEvaluator(read_json(ROOT / "data/general/mmlu_200.json"))
        llama = cfg["tasks"]["factual"]["model"]
        model, tokenizer = load_model(cfg["models"][llama])
        with measure_cost(model) as base_cost:
            knowledge_base = knowledge.evaluate(model, tokenizer)
        report["llama_baseline_cost"] = asdict(base_cost)
        run("factual", model, tokenizer, factual, knowledge, options, cfg["rome"][llama], knowledge_base)
        if manifest["safeedit"]["status"] == "ready":
            run("safety", model, tokenizer, safety, knowledge, options, knowledge_base)
        else:
            report["tasks"]["safety"] = {"status": "blocked", "model": llama,
                                         "error": manifest["safeedit"]["reason"]}
            print(report["tasks"]["safety"]["error"], flush=True)
            dump(path, report)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        coder = cfg["tasks"]["code"]["model"]
        model, tokenizer = load_model(cfg["models"][coder])
        run("code", model, tokenizer, code, knowledge, options)
        report["status"] = ("passed" if all(v["status"] == "passed" for v in report["tasks"].values())
                            else "partial")
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        report["wall_time_s"] = perf_counter() - started
        dump(path, report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
