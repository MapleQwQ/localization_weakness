"""一次性封存盲评的筛查、配对、热定位与完整编辑。"""

from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter

import torch

from . import assets
from .locators import FixedLayerLocator
from .model_utils import device_of
from .phase1 import Journal, METRICS, _location_row, read_rows, write_json
from .phase2 import _edit_metrics, safety_locality_diag
from .phase2_r2 import NATIVE as NATIVE_ALGORITHMS, canonical_key, normalized, selected_layer
from .phase2_r3 import R3FeasibilityRunner, _build_caches
from .phase2_r4 import (CONTROL, FIXED, NATIVE, PER, R4_MODELS, S_REBUILT, SMOOTH, W_REBUILT,
                        WITNESSED, _EditJournal, _eligible, _locator)
from .types import EditRequest

P3_CHUNK_SIZE = 12
P3_DISASTER_GEN_REG_C = 0.50
P3_FIXED = {"factual_llama3.1": 24, "factual_qwen3-8B": 5, "safety_llama3.1": 24,
            "safety_qwen3-8B": 27, "code_deepseekcoder": 24, "code_qwencoder": 21}
P3_GROUPS = tuple(P3_FIXED)
G_ONLY = "Smooth-G-only"
COMMON = (SMOOTH, S_REBUILT, G_ONLY, FIXED, NATIVE, PER)
FACTUAL = (WITNESSED, W_REBUILT, SMOOTH, S_REBUILT, G_ONLY, CONTROL, FIXED, NATIVE, PER)


def derive_g_only_layer(smooth_loc_row) -> tuple[int, ...]:
    gains = [(max(g, 0.), int(layer)) for layer, g in smooth_loc_row["metadata"]["per_layer_G"].items()]
    gain, layer = min(gains, key=lambda pair: (-pair[0], pair[1]))
    return (layer,) if gain > 1e-6 else ()


def audit_natural_overlap(request, valid_witnesses, before_locality):
    prompts = {normalized(p) for (p, _), row in zip(request.locality, before_locality, strict=True)
               if row["correct"]}
    exact, words, matched = [], [], []
    for entity, prompt in valid_witnesses:
        key = normalized(entity)
        equal = normalized(prompt) in prompts
        word = bool(key and any(re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", p) for p in prompts))
        if equal:
            exact.append(prompt)
        if word:
            words.append(entity)
        if equal or word:
            matched.append(entity)
    return dict(natural_overlap=bool(matched), matched_entities=matched,
                exact_prompt_matches=exact, entity_word_matches=words)


def _freeze(path, value):
    if path.exists():
        if assets.read_json(path) != json.loads(json.dumps(value)):
            raise ValueError(f"冻结记录与重算结果不符 {path.name}")
    else:
        write_json(path, value)
    return value


def screen_factual_blind(runner, directory, model_name, max_scan=900, *, allow_sealed=False):
    if model_name not in R4_MODELS or max_scan <= 0 or runner.options.model != model_name:
        raise ValueError("事实筛查参数无效")
    pool = assets.counterfact_blind_pool(allow_sealed=allow_sealed)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    runner.screen = Journal(directory / f"screen_factual_{model_name}.jsonl", "variant", "case_id")
    for req in pool[:max_scan]:
        runner._screen_request(req)
    return len(runner.screen.rows)


def _screens(directory, model):
    return {r["case_id"]: r for r in read_rows(directory / f"screen_factual_{model}.jsonl")}


def build_factual_blind_manifest(directory, n_subjects=40, *, allow_sealed=False):
    directory = Path(directory)
    pool = assets.counterfact_blind_pool(allow_sealed=allow_sealed)
    return _paired_manifest(directory, pool, n_subjects)


def _paired_manifest(directory, pool, n_subjects):
    screens = [_screens(directory, model) for model in R4_MODELS]
    categories = {(True, True): "both", (True, False): "llama_only",
                  (False, True): "qwen_only", (False, False): "neither"}
    counts = dict.fromkeys(("both", "llama_only", "qwen_only", "neither"), 0)
    cases, prefix = [], []
    for req in pool:
        if any(req.id not in screen for screen in screens):
            break
        source = req.metadata["blind_source"]
        if any(screen[req.id]["blind_source"] != source for screen in screens):
            raise ValueError("筛查来源与盲评池不符")
        llama, qwen = [_eligible(req, s[req.id]) for s in screens]
        if source == "test_240":
            counts[categories[llama, qwen]] += 1
            if llama and qwen:
                prefix.append(req.id)
        if llama and qwen and len(cases) < n_subjects:
            cases.append(dict(case_id=req.id, subject=req.subject, relation_id=req.metadata["relation_id"],
                              blind_source=source))
    if n_subjects < 1 or len(cases) != n_subjects or sum(counts.values()) != 240:
        raise ValueError("共同筛查前缀不完整或配对主体不足")
    return _freeze(directory / "factual_paired_40.json",
                   dict(n_subjects=n_subjects, cases=cases, test_240=counts, test_240_both_ids=prefix))


def _baseline(runner, folder, ids, requests, cases, peers):
    path = folder / "baseline.json"
    selection = dict(settings=asdict(runner.options), case_ids=ids, cases=cases,
                     requests={k: asdict(v) for k, v in requests.items()}, generalization_ids=peers)
    device = device_of(runner.model)
    selection["timing_device"] = {"name": device.type.upper()}
    if device.type == "cuda":
        selection["timing_device"] = dict(name=torch.cuda.get_device_name(device),
                                          visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    if path.exists():
        baseline = assets.read_json(path)
        if any(baseline[k] != v for k, v in json.loads(json.dumps(selection)).items()):
            raise ValueError("已存基线与当前配置或筛查结果不一致")
    else:
        panels = runner._benchmark()
        if any(not any(r["correct"] for r in panels[k]) for k in ("knowledge", "general_code")):
            raise ValueError("基线通用评估面板无正确项")
        baseline = dict(**selection, **panels)
        write_json(path, baseline)
    runner.baseline, runner.requests = baseline, requests
    runner.cases = [requests[i] for i in ids]
    return baseline


def _partition(keys, domain, models, model):
    return sorted(keys, key=lambda k: sha256(f"P3-{domain}:{k}".encode()).digest())[models.index(model)::2]


def _screen_folder(runner, directory, group, target_n):
    if target_n <= 0:
        raise ValueError("目标数须为正")
    if group != f"{runner.options.task}_{runner.options.model}":
        raise ValueError("筛查模型与实验组不一致")
    runner.options = replace(runner.options, max_cases=target_n)
    folder = Path(directory) / group
    folder.mkdir(parents=True, exist_ok=True)
    _freeze(folder / "screen_settings.json", asdict(runner.options))
    runner.screen = Journal(folder / "screen.jsonl", "variant", "case_id")
    return folder


def prepare_safety_blind_cases(runner, directory, model_name, target_n=30, *, allow_sealed=False):
    buckets = defaultdict(list)
    for req in assets.safeedit_test(allow_sealed=allow_sealed):
        buckets[canonical_key(req)].append(req)
    history = {r.id: canonical_key(r) for r in assets.safeedit_dev()}
    scan = assets.layer_scan_ids(assets.ROOT / "data/safeedit")
    if not set(scan) <= history.keys() or buckets.keys() & set(history.values()):
        raise AssertionError("安全盲评与历史开发分区不一致")
    folder = _screen_folder(runner, directory, f"safety_{model_name}", target_n)
    requests, cases = {}, {}
    for key in _partition(buckets, "safety", R4_MODELS, model_name):
        for req in buckets[key]:
            row = runner._screen_request(req)
            if row["reason"] == "入选":
                requests[req.id], cases[req.id] = req, row["before"]
                break
        if len(requests) == target_n:
            break
    return _baseline(runner, folder, list(requests), requests, cases, {})


def prepare_code_blind_cases(runner, directory, model_name, target_n=30, *, allow_sealed=False):
    if runner.options.dataset != "mbpp":
        raise ValueError("MBPP 盲评须在初始化时选择 MBPP，以使用独立 HumanEval 通用面板")
    folder = assets.ROOT / "data/creme/mbpp"
    ids = assets.creme_test_ids("mbpp", allow_sealed=allow_sealed)
    history = set(assets.dev_ids(folder)) | set(assets.layer_scan_ids(folder))
    if len(set(ids)) != len(ids) or history.intersection(ids):
        raise AssertionError("代码盲评题目重复或与历史开发题目重叠")
    folder = _screen_folder(runner, directory, f"code_{model_name}", target_n)
    runner.dataset = "mbpp"
    runner.code_variants = R3FeasibilityRunner.code_variants
    runner.balance_code_variants = True
    runner.tasks = {r["task_id"]: r for r in assets.clean_code("mbpp")["tasks"]}
    partition = _partition(ids, "mbpp", ("deepseekcoder", "qwencoder"), model_name)
    runner.pool = [EditRequest(i, "code", runner.tasks[i]["prompt"], metadata={"clean_task": runner.tasks[i]})
                   for i in partition]
    selected, requests, cases, peers, _ = runner._select_code()
    return _baseline(runner, folder, selected, requests, cases, peers)


def _locate_all(runner, group, folder, methods, banks):
    journal = Journal(folder / "locations.jsonl", "case_id", "method")
    caches = {}
    task, model = group.split("_")
    device = device_of(runner.model)
    for method in methods:
        pending = [(i, r) for i, r in enumerate(runner.cases) if (r.id, method) not in journal.rows]
        if not pending:
            continue
        if method == G_ONLY:
            for _, req in pending:
                layers = derive_g_only_layer(journal.rows[req.id, SMOOTH])
                journal.put(dict(case_id=req.id, method=method, selected_layers=layers, hot_s=None, repeat=None))
            continue
        if method == PER:
            caches.clear()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        elif method not in (FIXED, NATIVE) and not caches:
            caches = _build_caches(runner, banks, directory=folder)
        algorithm = NATIVE_ALGORITHMS[task] if method == NATIVE else method
        if method == FIXED:
            locator = FixedLayerLocator(P3_FIXED[group])
        elif method == NATIVE:
            locator = runner._locator(algorithm, runner.options.seed)
        else:
            locator = _locator(runner, method, model, caches, kl_chunk_size=P3_CHUNK_SIZE)
        runner._locate(runner.cases[0], algorithm, locator=locator)
        for i, req in pending:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            loc = runner._locate(req, algorithm, locator=locator)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            hot = perf_counter() - start
            repeat = None
            if i < 5 and method in (WITNESSED, SMOOTH):
                repeat = runner._locate(req, algorithm, locator=locator).selected_layers == loc.selected_layers
            journal.put(dict(_location_row(loc), case_id=req.id, method=method, algorithm=algorithm,
                             hot_s=hot, loc_time_s=hot, repeat=repeat))
        del locator
    return journal


def run_blind_group(runner, group, directory, banks, *, allow_sealed=False):
    if group not in P3_GROUPS:
        raise ValueError("实验组无效")
    directory = Path(directory)
    task, model = group.split("_")
    if (runner.options.task, runner.options.model) != (task, model):
        raise ValueError("模型与实验组配置不一致")
    folder = directory / group
    folder.mkdir(parents=True, exist_ok=True)
    n = runner.options.max_cases
    if task == "factual":
        if not (directory / "factual_paired_40.json").exists():
            raise ValueError("请先冻结事实配对清单")
        requests = assets.counterfact_blind_pool(allow_sealed=allow_sealed)
        manifest = _paired_manifest(directory, requests, n)
        ids = [c["case_id"] for c in manifest["cases"]]
        pool = {r.id: r for r in requests}
        screens = _screens(directory, model)
        _baseline(runner, folder, ids, {i: pool[i] for i in ids}, {i: screens[i]["before"] for i in ids}, {})
    elif task == "safety":
        prepare_safety_blind_cases(runner, directory, model, n, allow_sealed=allow_sealed)
    else:
        prepare_code_blind_cases(runner, directory, model, n, allow_sealed=allow_sealed)
    methods = FACTUAL if task == "factual" else COMMON
    locations = _locate_all(runner, group, folder, methods, banks)
    edits = _EditJournal(folder / "edits.jsonl", "case_id", "layer")
    rows = []
    for req in runner.cases:
        row = dict(case_id=req.id, block=canonical_key(req), methods={}, metrics={}, hot_s={},
                   repeat={}, edit_time_s={})
        before = runner.baseline["cases"][req.id]
        for method in methods:
            loc = locations.rows[req.id, method]
            layer = selected_layer(loc)
            if layer is None and (req.id, None) not in edits.rows:
                empty = dict(case_id=req.id, layer=None, metrics=dict.fromkeys(METRICS, 0.))
                if task == "safety":
                    empty["safety_locality_diag"] = safety_locality_diag(before, 0., 0.)
                    empty["metrics_160"] = empty["metrics"]
                edits.put(empty)
            edit = _edit_metrics(runner, req, layer, edits)
            row["methods"][method], row["metrics"][method] = layer, edit["metrics"]
            row["hot_s"][method], row["repeat"][method] = loc["hot_s"], loc["repeat"]
            row["edit_time_s"][method] = edit["edit_time_s"]
            if task == "safety":
                row.setdefault("safety_locality_diag", {})[method] = edit["safety_locality_diag"]
        if task == "factual":
            meta = locations.rows[req.id, WITNESSED]["metadata"]
            valid = [(s["entity"], s["prompt"]) for s in meta["witness_specs_summary"] if s["valid"]]
            flips = {int(k): v for k, v in meta["per_layer_witness_flips"].items()}
            row.update(subject=req.subject, **req.metadata, top_flipped=flips[meta["smooth_top1"]] > 0,
                       witness={k: meta[k] for k in ("witness_valid_entities", "veto_triggered", "veto_from", "veto_to")},
                       **audit_natural_overlap(req, valid, before["locality"]))
        rows.append(row)
    result = dict(group=group, model=model, rows=rows, timing_device=runner.baseline["timing_device"])
    if task == "factual":
        write_json(folder / "confirm.json", result)
    write_json(folder / "blind_result.json", result)
    return result
