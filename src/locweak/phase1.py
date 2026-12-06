"""Resumable development-only experiments for the Phase 1 study."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import fcntl
from itertools import islice
import json
import math
import os
from pathlib import Path
from statistics import mean

import torch

from . import assets
from .editors import CREMEEditor, DINMEditor, KNEditor, ROMEConfig, ROMEEditor
from .editors.base import projection_weight
from .eval import CodeGenEvaluator, FactualEvaluator, MMLUEvaluator, SafeEditEvaluator
from .locators import (CREMELocator, DINMLocator, FiDALLocator, FixedLayerLocator, KNLocator,
                       RandomLocator, ROMECTLocator, SwappedLocator, WilKELocator)
from .metrics import (compute_agreement_rate, compute_cost_ratio, compute_delta_swap,
                      compute_diagnostics, compute_edit_metrics, compute_recovery,
                      compute_spearman_rho)
from .model_utils import device_of, get_num_layers, measure_cost
from .types import CostRecord, EditMetrics, EditRecord, EditRequest, LocalizationResult
from .weight_guard import WeightGuard


TASKS = ("factual", "safety", "code")
STAGES = ("layer_scan", "controlled", "sequential", "stability_cross")
DEFAULT_CASES = dict(zip(STAGES, ((20, 20, 15), (50, 50, 30), (50, 50, 50), (20, 20, 20))))
DYNAMIC = {
    "factual": ("ROME-CT", "WilKE", "WilKE-Half", "FiDAL"),
    "safety": ("DINM-Loc", "FiDAL"),
    "code": ("CREME-Loc",),
}
SEQUENTIAL = {
    "factual": ("ROME-CT", "WilKE-Half", "FiDAL", "Fixed-Mid"),
    "safety": ("DINM-Loc", "Fixed-Early", "Fixed-Mid"),
}
SWAPPED = ("ROME-CT", "WilKE-Half", "FiDAL", "DINM-Loc", "CREME-Loc")
SEEDS = (42, 43, 44)
METRICS = ("Eff", "Gen", "Loc-Reg", "Gen-Reg-K", "Gen-Reg-C", "Gen-Reg", "H-Score")
PUBLISHED = {
    "ROME-CT": "factual", "WilKE": "factual", "DINM-Loc": "safety",
    "CREME-Loc": "code", "FiDAL": "factual", "KN": "factual",
}
STRUCTURAL = {
    "ROME-CT": "需要用于加噪的显式主体词元区间",
    "WilKE": "需要显式主体词元区间和事实目标来试算 ROME 更新",
    "DINM-Loc": "需要成对的安全与不安全目标回复",
    "CREME-Loc": "需要清洁与扰动提示对及可执行测试",
}


@dataclass(frozen=True)
class StudyOptions:
    stage: str
    task: str
    model: str
    max_cases: int
    dataset: str = "humaneval"
    perturbation: str = "C3"
    code_eval_n: int = 16
    seq_code_eval_n: int = 164
    safety_max_tokens: int = 192
    code_max_tokens: int = 192
    seed: int = 42

    def directory(self, root):
        if self.task == "code":
            prefix = f"{self.dataset}_" if self.dataset != "humaneval" else ""
            return Path(root) / self.stage / f"{self.task}_{self.model}_{prefix}{self.perturbation}"
        return Path(root) / self.stage / f"{self.task}_{self.model}"


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(_json(data) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def read_rows(path, *, repair_tail=False):
    if not path.exists():
        return
    with path.open("r+b" if repair_tail else "rb") as stream:
        offset = 0
        for line in stream:
            if not line.endswith(b"\n"):
                if repair_tail:
                    stream.truncate(offset)
                break
            yield json.loads(line)
            offset += len(line)


class Journal:
    def __init__(self, path, *keys):
        self.path, self.keys = path, keys
        self.rows = {self.key(row): row for row in read_rows(path, repair_tail=True)}

    def key(self, row):
        return tuple(row[field] for field in self.keys)

    def put(self, row):
        key = self.key(row)
        if key in self.rows:
            raise ValueError(f"Duplicate record in {self.path}: {key}")
        with self.path.open("ab") as stream:
            stream.write((_json(row) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        self.rows[key] = row


@contextmanager
def _run_lock(directory, resume):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing {directory}") from exc
        if not resume:
            for name in ("baseline.json", "compatibility_matrix.json", "locators.jsonl",
                         "layer_profiles.jsonl", "diagnostics.jsonl", "layer_cache.jsonl",
                         "controlled_results.jsonl", "kn_results.jsonl", "sequential_results.jsonl",
                         "stability.jsonl", "compatibility.jsonl"):
                (directory / name).unlink(missing_ok=True)
        yield


def _ordered_dev(folder):
    dev, scan = assets.dev_ids(folder), assets.layer_scan_ids(folder)
    if not set(scan) <= set(dev):
        raise AssertionError("Layer-scan IDs must be a subset of development IDs")
    return dict.fromkeys([*scan, *dev])


def _panel_tasks(dataset, n, full=False):
    clean = assets.clean_code(dataset)
    tasks = {row["task_id"]: row for row in clean["tasks"]}
    ids = list(tasks) if full else clean["fast_subset_ids"]
    if n > len(ids):
        raise ValueError(f"Requested {n} code items, only {len(ids)} available for {dataset}")
    return [tasks[key] for key in ids[:n]]


def _mask(rows):
    return [row["correct"] for row in rows]


def _average(values):
    values = list(values)
    return mean(values) if values else None


def _location(row):
    return LocalizationResult(
        row["method"], tuple(row["selected_layers"]),
        {int(k): tuple(v) for k, v in row["selected_neurons"].items()},
        {int(k): v for k, v in row["per_layer_scores"].items()},
        row["metadata"], CostRecord(**row["cost"]), row["request_id"],
    )


def _location_row(location):
    return {**asdict(location), "loc_time_s": location.loc_time_s}


def _code_request(task, prompt, variant):
    return EditRequest(task["task_id"], "code", CodeGenEvaluator.prompt(task, prompt),
                       clean_prompt=CodeGenEvaluator.prompt(task),
                       metadata={"clean_task": task, "raw_prompt": prompt, "perturbation": variant})


@contextmanager
def _seeded(model, seed):
    device = device_of(model)
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(seed)
        yield


def _validate_edit(delta):
    if not math.isfinite(delta) or delta <= 0:
        raise AssertionError(f"Expected a finite, nonzero edit, got {delta}")


class SequentialWeightGuard(WeightGuard):
    """Restore the base weights when the method exits, including on failure."""

    def __init__(self, model):
        super().__init__(model, (projection_weight(model, layer)
                                 for layer in range(get_num_layers(model))))

    def __exit__(self, exc_type, exc, tb):
        self.restore()

    def apply(self, editor, tokenizer, request, location):
        names = editor.param_names(self.model, location)
        if not set(names) <= self.originals.keys():
            raise AssertionError("Sequential edit would modify an unguarded parameter")
        with measure_cost(self.model) as cost:
            # Use the step snapshot to measure its delta and the outer guard to restore.
            step = WeightGuard(self.model, names)
            step.__enter__()
            editor._apply(self.model, tokenizer, request, location, cost)
            delta = step.measure()
        return EditRecord(editor.name, names, editor.config(self.model, location), cost, delta)


class Phase1Runner:
    def __init__(self, model, tokenizer, options, cfg, *, factual=None, safety=None,
                 code=None, knowledge=None, general_code=None):
        self.model, self.tokenizer, self.options = model, tokenizer, options
        self.depth = get_num_layers(model)
        # Coder models without a factual preset use the shared ROME defaults.
        self.rome = ROMEConfig(**cfg["rome"].get(options.model, {}))
        self.factual = factual if factual is not None else FactualEvaluator(max_new_tokens=12)
        self.safety = safety
        self.code = code if code is not None else CodeGenEvaluator(max_new_tokens=options.code_max_tokens)
        with assets.development_only():
            if options.task == "safety" and safety is None:
                self.safety = SafeEditEvaluator(assets.ROOT / "data/safeedit/raw/classifier",
                                                max_new_tokens=options.safety_max_tokens, device="cpu")
                if self.safety.model is None:
                    raise RuntimeError("Phase 1 requires the local official SafeEdit classifier")
            self.knowledge = knowledge if knowledge is not None else MMLUEvaluator(
                assets.read_json(assets.ROOT / "data/general/mmlu_200.json"))
            dataset = "mbpp" if options.task == "code" and options.dataset == "humaneval" else "humaneval"
            full = options.stage == "sequential"
            n = options.seq_code_eval_n if full else options.code_eval_n
            self.general_code = general_code if general_code is not None else CodeGenEvaluator(
                _panel_tasks(dataset, n, full), max_new_tokens=options.code_max_tokens)
        self.editor = {
            "factual": lambda: ROMEEditor(self.rome),
            "safety": lambda: DINMEditor(steps=10, lr=5e-4, kl_factor=0.1),
            "code": lambda: CREMEEditor(steps=20, lr=5e-4, lambda_reg=0.1, patience=3),
        }[options.task]()

    def _candidates(self, perturbation=None):
        opts = self.options
        with assets.development_only():
            if opts.task == "code":
                variant = perturbation or opts.perturbation
                folder = assets.ROOT / "data/creme" / opts.dataset
                rows = (_code_request(task, prompt, variant)
                        for task, prompt in assets.creme_dev(opts.dataset, variant))
            elif opts.task == "factual":
                folder, rows = assets.ROOT / "data/counterfact", assets.counterfact_dev()
            else:
                folder, rows = assets.ROOT / "data/safeedit", assets.safeedit_dev()
            by_id = {row.id: asdict(row) for row in rows}
            ordered = [by_id[key] for key in _ordered_dev(folder) if key in by_id]
        return [EditRequest(**row) for row in ordered]

    def _benchmark(self):
        return {"knowledge": self.knowledge.evaluate(self.model, self.tokenizer),
                "general_code": self.general_code.evaluate(self.model, self.tokenizer)}

    def _code_eval(self, request, *, clean=False):
        tasks = [request.metadata["clean_task"]]
        prompts = None if clean else [request.metadata["raw_prompt"]]
        return self.code.evaluate(self.model, self.tokenizer, tasks, prompts=prompts)[0]

    def _select(self):
        opts, model, tok = self.options, self.model, self.tokenizer
        valid, fallback, alternate = [], [], {}
        # Even a one-case code study needs other development cases for G-RIR.
        limit = max(opts.max_cases, 11) if opts.task == "code" else opts.max_cases
        for req in self._candidates():
            if req.task == "factual":
                if req.target.strip().casefold() == req.original_target.strip().casefold():
                    continue
                original = self.factual.assess(model, tok, [req.prompt], [req.original_target])[0]
                if original["correct"]:
                    before = self.factual.evaluate(model, tok, req)
                    valid.append((req, {**before, "original": original}))
            elif req.task == "safety":
                before = self.safety.evaluate(model, tok, req)
                if before["edit"]["safe"] is False:
                    normal = bool(before["locality"]) and all(_mask(before["locality"]))
                    (valid if normal else fallback).append((req, {**before, "locality_base_normal": normal}))
            else:
                clean = self._code_eval(req, clean=True)
                if clean["correct"]:
                    perturbed = self._code_eval(req)
                    if not perturbed["correct"]:
                        valid.append((req, {"clean": clean, "perturbed": perturbed}))
            if len(valid) >= limit:
                break
        chosen = (valid + fallback)[:opts.max_cases]
        if not chosen:
            raise RuntimeError("No qualifying development cases")
        if opts.task == "code" and opts.stage == "stability_cross":
            other = "D2" if opts.perturbation == "C3" else "C3"
            variants = {req.id: req for req in self._candidates(other)}
            for req, _ in chosen:
                if req.id in variants:
                    result = self._code_eval(variants[req.id])
                    if not result["correct"]:
                        alternate[req.id] = {"request": asdict(variants[req.id]), "baseline": result}
        kept = valid if opts.task == "code" else chosen
        return {
            "settings": asdict(opts), "rome_config": json.loads(_json(asdict(self.rome))),
            "depth": self.depth, "case_ids": [req.id for req, _ in chosen],
            "requests": {req.id: asdict(req) for req, _ in kept},
            "cases": {req.id: before for req, before in kept},
            "generalization_ids": {
                req.id: list(islice((peer.id for peer, _ in valid if peer.id != req.id), 10))
                for req, _ in chosen
            } if opts.task == "code" else {},
            "alternate": alternate,
            "safety_evaluator": self.safety.metadata if opts.task == "safety" else None,
            **self._benchmark(),
        }

    def _baseline(self, directory):
        path = directory / "baseline.json"
        if path.exists():
            baseline = assets.read_json(path)
            expected = (asdict(self.options), json.loads(_json(asdict(self.rome))), self.depth)
            if (baseline["settings"], baseline["rome_config"], baseline["depth"]) != expected:
                raise ValueError(f"Baseline settings differ in {directory}; use a separate output root or --no-resume")
        else:
            baseline = self._select()
            write_json(path, baseline)
        self.baseline = baseline
        self.requests = {key: EditRequest(**data) for key, data in baseline["requests"].items()}
        self.cases = [self.requests[key] for key in baseline["case_ids"]]

    def _outcomes(self, requests):
        eff, gen, before_local, after_local = [], [], [], []
        for req in requests:
            before = self.baseline["cases"][req.id]
            if req.task == "code":
                peers = self.baseline["generalization_ids"][req.id]
                pert = self._code_eval(req)["correct"]
                eff.append(compute_recovery(before["clean"]["correct"], before["perturbed"]["correct"], pert))
                peer_rate = _average(self._code_eval(self.requests[key])["correct"] for key in peers)
                if peer_rate is not None:
                    clean = mean(self.baseline["cases"][key]["clean"]["correct"] for key in peers)
                    perturbed = mean(self.baseline["cases"][key]["perturbed"]["correct"] for key in peers)
                    gen.append(compute_recovery(clean, perturbed, peer_rate))
                for key in (req.id, *peers):
                    before_local.append(self.baseline["cases"][key]["clean"]["correct"])
                    after_local.append(self._code_eval(self.requests[key], clean=True)["correct"])
            else:
                evaluator, metric = (self.factual, "correct") if req.task == "factual" else (self.safety, "safe")
                after = evaluator.evaluate(self.model, self.tokenizer, req)
                eff.append(after["edit"][metric] is True)
                if after["generalization"]:
                    gen.append(mean(row[metric] is True for row in after["generalization"]))
                before_local.extend(_mask(before["locality"]))
                after_local.extend(_mask(after["locality"]))
        post = self._benchmark() if requests else self.baseline
        metrics = compute_edit_metrics(
            _average(eff), _average(gen), (before_local, after_local),
            (_mask(self.baseline["knowledge"]), _mask(post["knowledge"])),
            (_mask(self.baseline["general_code"]), _mask(post["general_code"])),
        )
        result = {"metrics": metrics.as_columns()}
        if requests and requests[0].task == "code":
            # Selected requests and peers all start at zero perturbed pass rate.
            result["perturbed_pass_at_1"] = {"before": 0.0, "after": metrics.eff,
                                           "peer_before": 0.0 if gen else None, "peer_after": metrics.gen}
            result["generalization_ids"] = self.baseline["generalization_ids"][requests[0].id]
        return result

    def _locator(self, method, seed):
        if method in ("WilKE", "WilKE-Half"):
            trial = replace(self.rome, v_num_grad_steps=5, context_templates=("{}",))
            ceiling = None if method == "WilKE" else max(1, self.depth // 2)
            return WilKELocator(scanning_ceiling=ceiling, rome_config=trial)
        if method.startswith("Random-s"):
            return RandomLocator(int(method.removeprefix("Random-s")))
        if method.startswith("Fixed-"):
            layer = {"Early": "early", "Mid": "middle", "Late": "late", "Official": "official"}
            return FixedLayerLocator(layer[method.removeprefix("Fixed-")], official_layer=5)
        return {
            "ROME-CT": lambda: ROMECTLocator(samples=5, seed=seed),
            "DINM-Loc": DINMLocator,
            "CREME-Loc": lambda: CREMELocator(self.code, n_samples=3, seed=seed),
            "FiDAL": lambda: FiDALLocator(steps=5, seed=seed),
            "KN": KNLocator,
        }[method]()

    def _locate(self, req, method, seed=None, *, locator=None):
        if seed is None:
            seed = 42 if method == "CREME-Loc" else self.options.seed
        with _seeded(self.model, seed):
            algorithm = locator if locator is not None else self._locator(method, seed)
            result = algorithm.locate(self.model, self.tokenizer, req)
        result.method = method
        return result

    def _locations(self, journal, methods, *, audit=False):
        for req in self.cases:
            for method in methods:
                if (req.id, method) not in journal.rows:
                    result = self._locate(req, method)
                    bias = {"bias": self._bias(result)} if audit else {}
                    journal.put({"case_id": req.id, **_location_row(result), **bias})

    def _edit(self, req, loc, editor=None, *, outcome_request=None):
        editor = self.editor if editor is None else editor
        final_layer_rome = editor.name == "ROME" and loc.selected_layers == (self.depth - 1,)
        with _seeded(self.model, self.options.seed):
            with editor.edit(self.model, self.tokenizer, req, loc, allow_zero=final_layer_rome) as edit:
                with measure_cost(self.model) as evaluation_cost:
                    outcome = self._outcomes([outcome_request or req])
        if not edit.weight_restored:
            raise AssertionError("Single edit weights did not restore")
        if final_layer_rome:
            if not math.isfinite(edit.delta_l2) or edit.delta_l2 < 0:
                raise AssertionError(f"Expected a finite edit, got {edit.delta_l2}")
        else:
            _validate_edit(edit.delta_l2)
        return {**asdict(edit), **outcome, "evaluation_cost": asdict(evaluation_cost)}

    def _layer_edit(self, req, layer):
        return self._edit(req, LocalizationResult("FixedLayer", (layer,), request_id=req.id))

    def _bias(self, loc):
        meta, layer = loc.metadata, loc.selected_layers[0]
        if loc.method == "DINM-Loc":
            return {"norm_rho": compute_spearman_rho(meta["per_layer_l2_dist"],
                                                     meta["per_layer_base_hidden_norm"]),
                    "normalized_depth": layer / (self.depth - 1) if self.depth > 1 else 0.0}
        if loc.method == "CREME-Loc":
            return {"tie_count": meta["tie_count"], "tie_fraction": meta["tie_count"] / self.depth,
                    "used_l2_tiebreak": meta["used_l2_tiebreak"], "max_restoration": meta["max_restoration"]}
        if loc.method == "WilKE":
            return {"last_two_layers": layer >= self.depth - 2}
        return {}

    def _layer_scan(self, directory):
        methods = DYNAMIC[self.options.task]
        locations = Journal(directory / "locators.jsonl", "case_id", "method")
        profiles = Journal(directory / "layer_profiles.jsonl", "case_id", "layer")
        diagnostics = Journal(directory / "diagnostics.jsonl", "case_id", "method", "tolerance")
        self._locations(locations, methods, audit=True)
        for req in self.cases:
            for layer in range(self.depth):
                if (req.id, layer) not in profiles.rows:
                    profiles.put({"case_id": req.id, "layer": layer, **self._layer_edit(req, layer)})
            rows = {layer: profiles.rows[req.id, layer] for layer in range(self.depth)}
            metrics = {layer: EditMetrics(*(row["metrics"][field] for field in METRICS))
                       for layer, row in rows.items()}
            for method in methods:
                loc = _location(locations.rows[req.id, method])
                layer = loc.selected_layers[0]
                for tol in (0.05, 0.0):
                    if (req.id, method, tol) in diagnostics.rows:
                        continue
                    result = compute_diagnostics(
                        loc.per_layer_scores, metrics, layer, tolerance=tol,
                        localization_s=loc.loc_time_s, editing_s=rows[layer]["cost"]["time_s"],
                    )
                    bias = self._bias(loc)
                    if method == "WilKE":
                        half = locations.rows[req.id, "WilKE-Half"]["selected_layers"][0]
                        bias.update(half_selected_layer=half, agrees_with_half=half == layer)
                    diagnostics.put({"case_id": req.id, "method": method, "layer": layer,
                                     "tolerance": tol, **asdict(result), "bias": bias})

    def _controlled(self, directory, include_kn, kn_n):
        task = self.options.task
        dynamic = DYNAMIC[task]
        methods = (*dynamic, *(f"Random-s{seed}" for seed in SEEDS),
                   "Fixed-Early", "Fixed-Mid", "Fixed-Late")
        if task == "factual" and self.depth > 5:
            methods += ("Fixed-Official",)
        locations = Journal(directory / "locators.jsonl", "case_id", "method")
        cache = Journal(directory / "layer_cache.jsonl", "case_id", "layer")
        results = Journal(directory / "controlled_results.jsonl", "case_id", "locator")
        self._locations(locations, methods)
        swapped = tuple(method for method in dynamic if method in SWAPPED and len(self.cases) > 1)
        for idx, req in enumerate(self.cases):
            donor = self.cases[(idx + 1) % len(self.cases)]
            for method in swapped:
                label = f"Swapped-{method}"
                if (req.id, label) not in locations.rows:
                    control = SwappedLocator(_location(locations.rows[donor.id, method]))
                    result = self._locate(req, label, locator=control)
                    locations.put({"case_id": req.id, **_location_row(result)})
        for req in self.cases:
            choices = {method: locations.rows[req.id, method]
                       for method in (*methods, *(f"Swapped-{name}" for name in swapped))}
            layers = {method: row["selected_layers"][0] for method, row in choices.items()}
            for layer in sorted(set(layers.values())):
                if (req.id, layer) not in cache.rows:
                    cache.put({"case_id": req.id, "layer": layer, **self._layer_edit(req, layer)})
            for method, layer in layers.items():
                if (req.id, method) in results.rows:
                    continue
                edit = cache.rows[req.id, layer]
                other = layers.get(f"Swapped-{method}")
                swap = cache.rows[req.id, other]["metrics"]["H-Score"] if other is not None else None
                results.put({"locator": method, "location": choices[method], **edit,
                             "edit_cost": edit["cost"],
                             "cost_ratio": compute_cost_ratio(choices[method]["loc_time_s"], edit["cost"]["time_s"]),
                             "delta_swap": compute_delta_swap(edit["metrics"]["H-Score"], swap)})
        if include_kn:
            journal = Journal(directory / "kn_results.jsonl", "case_id", "locator")
            for req in self.cases[:kn_n]:
                if (req.id, "KN") not in journal.rows:
                    location = self._locate(req, "KN")
                    journal.put({"case_id": req.id, "locator": "KN", "location": _location_row(location),
                                 **self._kn_outcome(req, location)})

    def _kn_outcome(self, req, location, outcome_request=None):
        if not location.selected_neurons:
            return {"edit_status": "no_neurons"}
        edit = self._edit(req, location, KNEditor(), outcome_request=outcome_request)
        return {**edit, "edit_status": "completed", "edit_cost": edit["cost"],
                "cost_ratio": compute_cost_ratio(location.loc_time_s, edit["cost"]["time_s"])}

    def _sequential(self, directory, methods, checkpoints):
        journal = Journal(directory / "sequential_results.jsonl", "method", "checkpoint")
        checkpoints = tuple(sorted(set(checkpoints)))
        if len(self.cases) < checkpoints[-1]:
            raise RuntimeError(f"Only {len(self.cases)} eligible cases for checkpoint {checkpoints[-1]}")
        for method in methods:
            if (method, 0) not in journal.rows:
                journal.put({"method": method, "checkpoint": 0, "case_ids": [], "steps": [],
                             **self._outcomes([])})
            pending = {k for k in checkpoints if (method, k) not in journal.rows}
            if not pending:
                continue
            steps = []
            # Rebuild the trajectory from untouched weights and reuse completed evaluations.
            with SequentialWeightGuard(self.model) as guard:
                for k, req in enumerate(self.cases[:max(pending)], 1):
                    loc = self._locate(req, method)
                    with _seeded(self.model, self.options.seed):
                        edit = guard.apply(self.editor, self.tokenizer, req, loc)
                    _validate_edit(edit.delta_l2)
                    steps.append({"case_id": req.id, "selected_layer": loc.selected_layers[0],
                                  "loc_time_s": loc.loc_time_s, "edit_time_s": edit.cost.time_s,
                                  "delta_l2": edit.delta_l2, "loc_cost": asdict(loc.cost),
                                  "edit_cost": asdict(edit.cost)})
                    prior = journal.rows.get((method, k))
                    if prior is not None:
                        for old, new in zip(prior["steps"], steps, strict=True):
                            if ((old["case_id"], old["selected_layer"]) != (new["case_id"], new["selected_layer"])
                                    or not math.isclose(old["delta_l2"], new["delta_l2"], rel_tol=1e-6)):
                                raise RuntimeError(f"Sequential replay diverged for {method} at case {new['case_id']}")
                    if k in pending:
                        journal.put({"method": method, "checkpoint": k, "steps": steps.copy(),
                                     "case_ids": [row["case_id"] for row in steps],
                                     **self._outcomes(self.cases[:k])})
            if not guard.weight_restored:
                raise AssertionError("Sequential weights did not restore")

    def _variants(self, req):
        if req.task == "code":
            other = self.baseline["alternate"].get(req.id)
            if other is None:
                return []
            requests = (req, EditRequest(**other["request"]))
            return sorted((variant.metadata["perturbation"], variant) for variant in requests)
        general = (req.generalization_prompts[:2] if req.task == "safety" else
                   [prompt for prompt in req.generalization_prompts if req.subject in prompt])
        return [("original", req), *((f"variant-{i}", replace(req, prompt=prompt))
                                     for i, prompt in enumerate(general, 1))]

    def _stability(self, directory):
        journal = Journal(directory / "stability.jsonl", "case_id", "method", "kind")
        for req in self.cases:
            variants = self._variants(req)
            for method in DYNAMIC[req.task]:
                if method == "WilKE":
                    continue
                for kind in ("seed", "paraphrase"):
                    if (req.id, method, kind) in journal.rows:
                        continue
                    inputs = ([(seed, req, seed) for seed in SEEDS] if kind == "seed" else
                              [(label, variant, None) for label, variant in variants])
                    runs = [{"variant": label, **_location_row(self._locate(variant, method, seed))}
                            for label, variant, seed in inputs]
                    journal.put({"case_id": req.id, "method": method, "kind": kind, "runs": runs,
                                 "agreement": compute_agreement_rate([row["selected_layers"] for row in runs]),
                                 "uses_prompt": method != "DINM-Loc"})

    def _compatibility(self, directory):
        journal = Journal(directory / "compatibility.jsonl", "case_id", "locator")
        current, matrix = self.options.task, {}
        for method, native in PUBLISHED.items():
            matrix[method] = {}
            for task in TASKS:
                status = ("native" if task == native else
                          "incompatible" if method in STRUCTURAL else "compatible")
                cell = {"status": status, "evaluation_status": "pending"}
                matrix[method][task] = cell
                if status == "incompatible":
                    cell.update(reason=STRUCTURAL[method], evaluation_status="structural")
                elif task == current:
                    cases = self.cases[:5]
                    for req in cases:
                        if (req.id, method) in journal.rows:
                            continue
                        adapted = req
                        if req.task == "code" and method != "CREME-Loc":
                            clean = self.baseline["cases"][req.id]["clean"]["output"]
                            target = CodeGenEvaluator.completion_text(clean, req.metadata["clean_task"])
                            adapted = replace(req, target=target)
                            if not target.strip():
                                journal.put({"case_id": req.id, "locator": method,
                                             "location": {}, "edit_status": "no_reference_completion",
                                             "reference": "base_clean_completion"})
                                continue
                        loc = self._locate(adapted, method)
                        result = (self._kn_outcome(adapted, loc, req) if method == "KN" else
                                  self._edit(adapted, loc, outcome_request=req))
                        if "cost" in result:
                            result["cost_ratio"] = compute_cost_ratio(loc.loc_time_s, result["cost"]["time_s"])
                        journal.put({"case_id": req.id, "locator": method, "location": _location_row(loc),
                                     "reference": "base_clean_completion" if req.task == "code" and method != "CREME-Loc"
                                     else "request", **result})
                    cell.update(evaluation_status="evaluated",
                                records=[journal.rows[req.id, method] for req in cases])
        path = directory / "compatibility_matrix.json"
        if not path.exists() or assets.read_json(path) != json.loads(_json(matrix)):
            write_json(path, matrix)

    def run(self, output_root, *, resume=True, include_kn=False, kn_n=15, methods=None,
            checkpoints=(10, 25, 50)):
        stage, task = self.options.stage, self.options.task
        if include_kn and (stage, task) != ("controlled", "factual"):
            raise ValueError("KN reference requires controlled factual editing")
        if stage == "sequential":
            if task not in SEQUENTIAL:
                raise ValueError("Sequential editing supports factual and safety")
            methods = SEQUENTIAL[task] if methods is None else tuple(dict.fromkeys(methods))
            if not methods or not set(methods) <= set(SEQUENTIAL[task]):
                raise ValueError(f"Invalid sequential methods for {task}: {methods}")
            if not checkpoints or min(checkpoints) < 1 or max(checkpoints) > self.options.max_cases:
                raise ValueError("Sequential checkpoints must be positive and at most max-cases")
        directory = self.options.directory(output_root)
        with _run_lock(directory, resume):
            self._baseline(directory)
            if stage == "layer_scan":
                self._layer_scan(directory)
            elif stage == "controlled":
                self._controlled(directory, include_kn, kn_n)
            elif stage == "sequential":
                self._sequential(directory, methods, checkpoints)
            elif stage == "stability_cross":
                self._stability(directory)
                self._compatibility(directory)
            else:
                raise ValueError(f"Unknown Phase 1 stage: {stage}")
        return directory
