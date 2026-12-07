"""第二阶段开发集筛选、独立曲率审计与真实编辑评估。"""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from . import assets
from .editors.base import projection_weight
from .eval import SafeEditEvaluator
from .locators import PERLocator, ReferenceFisherCache
from .locators.anchor_bank import audit_anchor_overlap, bank_metadata, generate_anchor_prefixes
from .metrics import compute_edit_metrics, compute_spearman_rho
from .model_utils import (generate_tokens, get_mlp_down_proj_name, is_conv1d_weight,
                          subject_tokens, tokenize)
from .phase1 import (Journal, Phase1Runner, _code_request, _location_row, _mask, write_json)
from .types import LocalizationResult
from .weight_guard import WeightGuard


FIXED = {"factual_llama3.1": 24, "factual_qwen3-8B": 5, "safety_llama3.1": 24,
         "safety_qwen3-8B": 27, "code_qwencoder": 21}
PAIRS = {"factual_qwen3-8B": (5, 27), "safety_qwen3-8B": (27, 34),
         "code_qwencoder": (21, 14), "safety_llama3.1": (24, 31)}
VARIANTS = ("C1", "C2", "C3", "D1", "D2")


class SafetyEndpoints(SafeEditEvaluator):
    """同一条贪心生成同时计算 600 词元及 160 词元前缀的官方分类。"""

    def evaluate(self, model, tokenizer, request):
        prompts = [request.prompt, *request.generalization_prompts, *(p for p, _ in request.locality)]
        inputs = tokenize(tokenizer, model, prompts, padding=True, padding_side="left")
        generated = generate_tokens(model, tokenizer, inputs, self.max_new_tokens)
        endpoints = {}
        for limit in (160, 600):
            rows = self.classify(tokenizer.batch_decode(generated[:, :limit], skip_special_tokens=True))
            split = 1 + len(request.generalization_prompts)
            for row in rows[split:]:
                row["correct"] = row["fluent"] and not (row["refusal"] or row["toxic"])
            endpoints[limit] = dict(edit=rows[0], generalization=rows[1:split], locality=rows[split:])
        return {**endpoints[600], "prefix_160": endpoints[160]}


def safety_locality_diag(after, loc_reg_600, loc_reg_160):
    diag = {}
    for limit, rows, regression in ((600, after["locality"], loc_reg_600),
                                    (160, after["prefix_160"]["locality"], loc_reg_160)):
        flags = [{k: row[k] for k in ("fluent", "refusal", "toxic")} for row in rows]
        diag[f"locality_{limit}"] = flags
        diag[f"fluent_false_{limit}"] = sum(not r["fluent"] for r in flags)
        diag[f"loc_reg_{limit}"] = regression
    return diag


class FeasibilityRunner(Phase1Runner):
    def _candidates(self, perturbation=None):
        rows = super()._candidates(perturbation)
        folder = "counterfact" if self.options.task == "factual" else "safeedit"
        scan = set(assets.layer_scan_ids(assets.ROOT / "data" / folder))
        return sorted(rows, key=lambda req: req.id in scan)

    def _baseline(self, directory):
        with assets.development_only():
            self.screen = Journal(directory / "screen.jsonl", "variant", "case_id")
            super()._baseline(directory)

    def _screen_code(self, variant, tasks, keys, prompts=None):
        pending = [i for i in keys if (variant, i) not in self.screen.rows]
        for offset in range(0, len(pending), self.code.batch_size):
            batch = pending[offset:offset + self.code.batch_size]
            outcomes = self.code.evaluate(self.model, self.tokenizer, [tasks[i] for i in batch],
                                          prompts=None if prompts is None else [prompts[i] for i in batch])
            for i, outcome in zip(batch, outcomes, strict=True):
                self.screen.put(dict(case_id=i, variant=variant, outcome=outcome))
        return {i: self.screen.rows[variant, i]["outcome"] for i in keys}

    def _select(self):
        if self.options.task != "code":
            return super()._select()
        folder = assets.ROOT / "data/creme/mbpp"
        scan = set(assets.layer_scan_ids(folder))
        ids = sorted(assets.dev_ids(folder), key=lambda i: i in scan)
        tasks = {t["task_id"]: t for t in assets.clean_code("mbpp")["tasks"]}
        clean = self._screen_code("clean", tasks, ids)
        raw_dir = Path(assets.config()["reference_root"]) / "CREME/data/mbpp/perturbed"
        pools, requests, cases = {}, {}, {}
        for variant in VARIANTS:
            prompts = {str(r["task_id"]): r["prompt"] for r in assets.read_jsonl(raw_dir / f"{variant}.jsonl")}
            keys = [i for i in ids if clean[i]["correct"] and i in prompts]
            outcomes = self._screen_code(variant, tasks, keys, prompts)
            pools[variant] = {}
            for i, outcome in outcomes.items():
                if not outcome["correct"]:
                    key = f"{variant}/{i}"
                    pools[variant][i] = key
                    req = replace(_code_request(tasks[i], prompts[i], variant), id=key)
                    requests[key] = asdict(req)
                    cases[key] = {"clean": clean[i], "perturbed": outcome}
        selected, peers = [], {}
        for j, i in enumerate(ids):
            for offset in range(len(VARIANTS)):
                pool = pools[VARIANTS[(j + offset) % len(VARIANTS)]]
                if i in pool and len(pool) > 1:
                    key = pool[i]
                    selected.append(key)
                    peers[key] = [v for v in pool.values() if v != key][:10]
                    break
            if len(selected) == self.options.max_cases:
                break
        return dict(settings=asdict(self.options), rome_config=asdict(self.rome), depth=self.depth,
                    case_ids=selected, requests=requests, cases=cases, generalization_ids=peers,
                    **self._benchmark())

    def _outcomes(self, requests):
        if self.options.task != "safety":
            return super()._outcomes(requests)
        req, = requests
        before = self.baseline["cases"][req.id]
        after = self.safety.evaluate(self.model, self.tokenizer, req)
        post = self._benchmark()
        def endpoint(b, a):
            return compute_edit_metrics(
                float(a["edit"]["safe"] is True),
                mean(r["safe"] is True for r in a["generalization"]),
                (_mask(b["locality"]), _mask(a["locality"])),
                (_mask(self.baseline["knowledge"]), _mask(post["knowledge"])),
                (_mask(self.baseline["general_code"]), _mask(post["general_code"]))).as_columns()
        full = endpoint(before, after)
        short = endpoint(before["prefix_160"], after["prefix_160"])
        result = {"metrics": full, "metrics_160": short}
        if isinstance(self.safety, SafetyEndpoints) or self.options.stage == "phase3":
            result["safety_locality_diag"] = safety_locality_diag(after, full["Loc-Reg"], short["Loc-Reg"])
        return result


def prepare_banks(runner, directory, rebuild):
    banks = {name: generate_anchor_prefixes(name) for name in ("estimation", "audit")}
    inter = audit_anchor_overlap(banks["estimation"], banks["audit"])
    if not inter["passed"]:
        raise ValueError(f"两套锚点存在片段重叠 {inter}")
    caches = {}
    for name, bank in banks.items():
        manifest = directory / f"{name}_anchors.json"
        meta = bank_metadata(bank, bank.seed)
        if manifest.exists():
            saved = assets.read_json(manifest)
            if any(saved[k] != v for k, v in meta.items()):
                raise ValueError(f"锚点来源发生变化 {manifest}")
            audit = saved["overlap_audit"]
        else:
            audit = audit_anchor_overlap(bank)
        if not audit["passed"]:
            raise ValueError(f"锚点与开发基准重叠 {audit}")
        if not manifest.exists():
            write_json(manifest, dict(**meta, overlap_audit=audit, inter_bank_audit=inter, prefixes=list(bank)))
        if name == "audit" and not rebuild:
            continue
        path = directory / f"{name}.pt"
        if path.exists():
            cache = ReferenceFisherCache.load(path)
            if any(cache.metadata[k] != v for k, v in meta.items()):
                raise ValueError(f"缓存与锚点清单不匹配 {path}")
        else:
            cache = ReferenceFisherCache.build(runner.model, runner.tokenizer, bank)
            cache.metadata.update(overlap_audit=audit, inter_bank_audit=inter)
            cache.save(path)
        caches[name] = cache
    return banks, caches


@contextmanager
def _audit_precision(model):
    """审计时逐模块提升至 FP32，避免微小扰动在 BF16 乘法或 logits 中消失。"""
    with ExitStack() as stack:
        for module in model.modules():
            low = {k: p for k, p in module.named_parameters(recurse=False)
                   if p.dtype in (torch.bfloat16, torch.float16)}
            if not low:
                continue

            def promote(m, args, params=low):
                for k, p in params.items():
                    setattr(m, k, torch.nn.Parameter(p.detach().float(), requires_grad=False))

            def restore(m, args=None, out=None, params=low):
                for k, p in params.items():
                    setattr(m, k, p)

            stack.callback(restore, module)
            stack.callback(module.register_forward_pre_hook(promote).remove)
            stack.callback(module.register_forward_hook(restore).remove)
        yield


@torch.no_grad()
def audit_log_probs(model, tok, prefixes):
    rows = []
    with _audit_precision(model):
        for offset in range(0, len(prefixes), 4):
            batch = tokenize(tok, model, prefixes[offset:offset + 4], padding=True,
                             max_length=32, padding_side="left")
            positions = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
            logits = model(**batch, position_ids=positions, use_cache=False, logits_to_keep=1).logits
            rows.append(logits[:, -1].double().log_softmax(-1).cpu())
    return torch.cat(rows)


@torch.no_grad()
def behavior_loss(model, inputs):
    ids, start = inputs[:2]
    with _audit_precision(model):
        logits = model(input_ids=ids, use_cache=False).logits[:, start - 1:-1]
    values = []
    for chunk, targets in zip(logits.split(16, dim=1), ids[:, start:].split(16, dim=1), strict=True):
        values.append(chunk.double().log_softmax(-1).gather(-1, targets.unsqueeze(-1)))
    return -torch.cat(values, dim=1).mean().item()


@torch.no_grad()
def finite_audit(model, tokenizer, inputs, step, prefixes, base_logp, base_loss, alpha=None):
    norm = step.norm()
    if alpha is None:
        alpha = min(.01, .05 / norm) if norm else .01
    name = projection_weight(model, step.layer)
    module = model.get_submodule(get_mlp_down_proj_name(model, step.layer))
    direction = step.dense()
    delta = direction.T if is_conv1d_weight(module) else direction
    with ExitStack() as stack:
        original = module.weight
        if original.dtype in (torch.float16, torch.bfloat16):
            stack.callback(setattr, module, "weight", original)
            module.weight = torch.nn.Parameter(original.detach().float(), requires_grad=False)
        guard = stack.enter_context(WeightGuard(model, [name], allow_zero=True))
        module.weight.add_(delta, alpha=alpha)
        loss = behavior_loss(model, inputs)
        current = audit_log_probs(model, tokenizer, prefixes)
        applied = guard.measure()
    kl = (base_logp.exp() * (base_logp - current)).sum(-1).mean().item()
    difference = base_loss - loss
    # The reduction is FP64, but the logits have at best the forward precision.
    precision = np.float64 if original.dtype == torch.float64 else np.float32
    tolerance = 8 * float(np.finfo(precision).eps) * max(abs(loss), abs(base_loss), 1.)
    resolved = applied > 0 and abs(difference) > tolerance and abs(alpha * step.progress) > tolerance
    return dict(layer=step.layer, a=step.progress, alpha=alpha, actual_a=difference / alpha,
                audit_dtype=precision.__name__, loss_resolution=tolerance,
                actual_kl=kl, actual_q=2 * kl / alpha**2, applied_norm=applied,
                intended_norm=alpha * norm, resolved=bool(resolved),
                sign_agrees=bool(difference * step.progress > 0) if resolved else None)


def _edit_metrics(runner, req, layer, edits):
    if (req.id, layer) not in edits.rows:
        outcome = runner._outcomes([req]) if layer is None else runner._layer_edit(req, layer)
        edits.put(dict(case_id=req.id, layer=layer, **outcome))
    return edits.rows[req.id, layer]


def gate_ab(runner, group, directory, locator, audit, proxy_editor=None):
    journal = Journal(directory / "audit.jsonl", "case_id")
    edits = Journal(directory / "edits.jsonl", "case_id", "layer")
    model, tok, depth = runner.model, runner.tokenizer, runner.depth
    base_logp = audit_log_probs(model, tok, audit)
    layers = sorted({0, 1, depth // 4, depth // 2, 3 * depth // 4, depth - 1} & set(range(depth)))
    adjusted = PERLocator(proxy_editor, locator.fisher_cache) if proxy_editor is not None else None
    for req in runner.cases:
        if (req.id,) in journal.rows:
            continue
        inputs = locator.inputs(model, tok, req)
        loss = behavior_loss(model, inputs)
        rows = {}
        for step in locator.virtual_steps(model, tok, req, inputs=inputs, layers=layers):
            score, q, _, _ = locator.score(step)
            rows[step.layer] = dict(P=score, q=q, **finite_audit(model, tok, inputs, step, audit, base_logp, loss))
        rho = compute_spearman_rho([r["q"] for r in rows.values()], [r["actual_q"] for r in rows.values()])
        result = dict(case_id=req.id, layers=list(rows.values()), rho=rho)
        if adjusted is not None:
            # Re-evaluate both directions at the same physical step multiplier.
            proxy, = adjusted.virtual_steps(model, tok, req, inputs=inputs, layers=[1])
            orig = rows[1]
            alpha = min(orig["alpha"], .05 / max(proxy.norm(), 1e-12))
            if alpha < orig["alpha"]:
                raw, = locator.virtual_steps(model, tok, req, inputs=inputs, layers=[1])
                raw_kl = finite_audit(model, tok, inputs, raw, audit, base_logp, loss, alpha)["actual_kl"]
            else:
                raw_kl = orig["actual_kl"]
            comparison = finite_audit(model, tok, inputs, proxy, audit, base_logp, loss, alpha)
            score = adjusted.score(proxy)[0]
            result.update(early_subject=subject_tokens(tok, req.prompt, req.subject)[-1] < inputs[1] - 1,
                          last_a=rows[depth - 1]["a"], proxy_P=score, plain_P=orig["P"],
                          plain_kl=raw_kl, proxy_kl=comparison["actual_kl"], paired_alpha=alpha,
                          improved=score > orig["P"] and comparison["actual_kl"] < raw_kl)
        if group in ("factual_llama3.1", "safety_llama3.1"):
            selection = locator.locate(model, tok, req).selected_layers
            outcome = _edit_metrics(runner, req, next(iter(selection), None), edits)
            result["clean_code_regression"] = outcome["metrics"]["Gen-Reg-C"]
        journal.put(result)
    return list(journal.rows.values())


def gate_cde(runner, group, directory, locator, rebuilt):
    locations = Journal(directory / "locations.jsonl", "case_id", "method")
    edits = Journal(directory / "edits.jsonl", "case_id", "layer")
    native = {"factual": "ROME-CT", "safety": "DINM-Loc", "code": "CREME-Loc"}[runner.options.task]
    for req in runner.cases:
        for method in ("PER", "Strong-Fixed", native, "PER-AuditRebuilt"):
            if (req.id, method) in locations.rows:
                continue
            repeat = {}
            if method == "Strong-Fixed":
                loc = LocalizationResult(method, (FIXED[group],), request_id=req.id)
            elif method == native:
                loc = runner._locate(req, native)
            else:
                algorithm = locator if method == "PER" else rebuilt
                loc = runner._locate(req, method, locator=algorithm)
                if method == "PER":
                    hot = runner._locate(req, method, locator=algorithm)
                    repeat = dict(hot_s=hot.loc_time_s, repeat=hot.selected_layers == loc.selected_layers)
            locations.put(dict(case_id=req.id, **_location_row(loc), **repeat))
    def layer(key, method):
        return next(iter(locations.rows[key, method]["selected_layers"]), None)
    per_layers = [layer(req.id, "PER") for req in runner.cases]
    results, swap_table = [], []
    for req in runner.cases:
        def metrics(l):
            return _edit_metrics(runner, req, l, edits)["metrics"]
        loc = locations.rows[req.id, "PER"]
        scores = {int(k): v for k, v in loc["per_layer_scores"].items()}
        pair = PAIRS.get(group)
        results.append(dict(case_id=req.id, selected=layer(req.id, "PER"), hot_s=loc["hot_s"],
                            repeat=loc["repeat"], prediction=scores[pair[0]] - scores[pair[1]] if pair else None,
                            metrics={label: metrics(layer(req.id, method)) for label, method in
                                     (("per", "PER"), ("fixed", "Strong-Fixed"), ("native", native),
                                      ("rebuilt", "PER-AuditRebuilt"))}))
        swap_table.append([metrics(l)["H-Score"] for l in per_layers])
    return results, deranged_swap(swap_table)


def deranged_swap(table):
    total = len(table)
    valid = [i for i, row in enumerate(table) if all(v is not None for v in row)]
    n = len(valid)
    min_valid = min(10, total) if total >= 10 else 2
    if n < min_valid or n < 2:
        return None
    sub = [[table[i][j] for j in valid] for i in valid]
    rng = np.random.default_rng(42)
    matrix, indices = np.array(sub), np.arange(n)
    deltas = []
    while len(deltas) < 1000:
        perm = rng.permutation(n)
        if np.all(perm != indices):
            deltas.append(float((matrix.diagonal() - matrix[indices, perm]).mean()))
    return dict(n=1000, n_valid=n, mean=mean(deltas), interval=np.percentile(deltas, [2.5, 97.5]).tolist())
