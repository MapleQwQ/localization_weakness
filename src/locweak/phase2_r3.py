"""第三轮开发池、固定网格审计、热定位和配对完整编辑。"""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from struct import pack

from . import assets
from .locators import PERLocator, ReferenceFisherCache, SmoothFPERLocator, replay_coarse_grid
from .locators.anchor_bank import generate_anchor_prefixes
from .locators.exact_kl_bank import ExactReferenceKLCache, audit_r2_banks, generate_r2_reference_bank
from .locators.fper_loc import coarse_grid
from .model_utils import device_of
from .phase1 import Journal, Phase1Runner, _location_row, read_rows, write_json
from .phase2 import _edit_metrics
from .phase2_r2 import (R2_FIXED, R2_GROUPS, R2FeasibilityRunner, _exposure_ids, _location,
                        canonical_key, gate_abd as audit_layers, normalized,
                        original_id, selected_layer)
from .types import EditRequest


MAIN_GROUPS = ("factual_llama3.1", "factual_qwen3-8B", "safety_llama3.1")
HOLDOUTS = ("safety_qwen3-8B", "code_qwencoder_humaneval")
PRIMARY = SmoothFPERLocator.name
REBUILT = PRIMARY + "-Rebuilt"
METHODS = (PRIMARY, REBUILT, "Strong-Fixed", "Native", "PER-R1")


def groups_for(mode):
    if mode == "bench_r2":
        return R2_GROUPS, ()
    if mode == "fresh_r3":
        return MAIN_GROUPS, HOLDOUTS
    raise ValueError("未知验证模式")


def safety_pool(requests, assigned, excluded):
    by_id = {r.id: r for r in requests}
    seen = {normalized(p) for i in excluded if i in by_id
            for p in (by_id[i].prompt, *by_id[i].generalization_prompts, *(p for p, _ in by_id[i].locality))}
    buckets = defaultdict(list)
    for i, key in assigned:
        req = by_id[i]
        if canonical_key(req) != key:
            raise ValueError("规范原问题与第二轮清单不一致")
        prompt = normalized(req.prompt)
        if i not in excluded and prompt not in seen:
            seen.add(prompt)
            buckets[key].append(req)
    return [bucket[j] for j in range(max(map(len, buckets.values()), default=0))
            for bucket in buckets.values() if j < len(bucket)]


def prepare_pool(options, group, directory):
    with assets.development_only():
        history = assets.ROOT / "results/phase2_r2"
        tasks = {}
        if options.task == "factual":
            dataset = "counterfact"
            requests = list(assets.counterfact_dev_r3())
            requests.sort(key=lambda r: sha256(("FPER-R3-v1:counterfact:" + canonical_key(r)).encode()).digest())
            if len(requests) != len({canonical_key(r) for r in requests}):
                raise ValueError("第三轮事实开发集含重复主体")
            pool = requests[int(options.model == "qwen3-8B")::2]
        else:
            dataset = "safeedit" if options.task == "safety" else "humaneval"
            # 第二轮清单已经封存了历史主请求、扫描与泛化暴露以及跨模型分区。
            manifest = assets.read_json(history / group / "pool.json")
            assigned, excluded = manifest["pool"], set(manifest["exposed"])
            sources = ("safety_llama3.1", "safety_qwen3-8B") if dataset == "safeedit" else (group,)
            for source in sources:
                path = history / source / "baseline.json"
                if path.exists():
                    excluded.update(original_id(i) for i in _exposure_ids(assets.read_json(path)))
                if dataset == "safeedit":
                    excluded.update(r["case_id"] for r in assets.read_jsonl(history / source / "screen.jsonl"))
            if dataset == "safeedit":
                pool = safety_pool(assets.safeedit_dev(), assigned, excluded)
            else:
                tasks = {t["task_id"]: t for t in assets.clean_code(dataset)["tasks"]}
                pool = [EditRequest(i, "code", tasks[i]["prompt"], metadata={"clean_task": tasks[i]})
                        for i, _ in assigned if i not in excluded]
        manifest = dict(dataset=dataset, model=options.model, pool=[[r.id, canonical_key(r)] for r in pool])
        path = directory / "pool.json"
        if path.exists() and assets.read_json(path) != manifest:
            raise ValueError("开发池已变化，请使用新目录")
        write_json(path, manifest)
        return dataset, tasks, pool


def import_rows(source, journal, transform):
    """只读历史日志，把可复用的记录写入本轮日志。"""
    if not source.is_file():
        raise FileNotFoundError(f"缺少第二轮日志 {source}")
    for row in read_rows(source):
        row = transform(row)
        if row is not None and journal.key(row) not in journal.rows:
            journal.put(row)


class R3FeasibilityRunner(R2FeasibilityRunner):
    balance_code_variants = True
    code_variants = ("C2", "C3", "D1")

    def prepare(self, directory, group, mode):
        self.history = assets.ROOT / "results/phase2_r2" / group
        self.allow_short_pool = mode == "fresh_r3" and group in HOLDOUTS
        if mode == "fresh_r3":
            self.dataset, self.tasks, self.pool = prepare_pool(self.options, group, directory)
            self.screen = Journal(directory / "screen.jsonl", "variant", "case_id")
            Phase1Runner._baseline(self, directory)
        else:
            baseline = assets.read_json(self.history / "baseline.json")
            settings = asdict(self.options)
            rome = {**asdict(self.rome), "context_templates": list(self.rome.context_templates)}
            if (baseline["depth"] != self.depth or baseline["rome_config"] != rome
                    or any(baseline["settings"][k] != v for k, v in settings.items() if k not in ("stage", "max_cases"))):
                raise ValueError("复测模型、编辑配置或评估面板与第二轮不一致")
            self.baseline = baseline
            self.requests = {i: EditRequest(**r) for i, r in baseline["requests"].items()}
            ids = baseline["case_ids"][:self.options.max_cases]
            if len(ids) != self.options.max_cases:
                raise ValueError("第二轮基线的请求数不足")
            self.cases = [self.requests[i] for i in ids]
            self.bench_early = [r["case_id"] for r in assets.read_json(self.history / "gate_abd.json")["mechanism"]]
            write_json(directory / "baseline.json", {**baseline, "case_ids": ids})
            edits = Journal(directory / "edits.jsonl", "case_id", "layer")
            selected = set(ids)
            import_rows(self.history / "edits.jsonl", edits, lambda r: r if r["case_id"] in selected else None)
            locations = Journal(directory / "locations.jsonl", "case_id", "method")
            import_rows(self.history / "locations.jsonl", locations,
                        lambda r: r if r["case_id"] in selected and r["method"] in METHODS[2:] else None)

    def early_requests(self, n):
        if hasattr(self, "bench_early"):
            return [self.requests[i] for i in self.bench_early[:n]]
        return super().early_requests(n)


def reference_banks():
    banks = {key: generate_r2_reference_bank(key + "_r2") for key in ("estimation", "audit")}
    if not audit_r2_banks(*banks.values())["passed"]:
        raise ValueError("独立参考库重叠审计失败")
    return banks


def _build_caches(runner, banks, *, keep_on_device=True, directory=None):
    caches = {}
    for k, b in banks.items():
        cache = ExactReferenceKLCache.build(runner.model, runner.tokenizer, b, keep_on_device=keep_on_device)
        caches[k] = cache
        if directory is not None:
            write_json(directory / f"{b.bank_name}.json", {
                **cache.metadata, "prefixes": list(b), "domains": b.domains, "families": b.families,
                "cache_bytes": cache.cache_bytes, "peak_cache_bytes": cache.peak_cache_bytes,
                "build_time_s": cache.build_time_s,
            })
    return caches


def smooth_location(runner, req, method, journal, caches):
    key = req.id, method
    if key not in journal.rows:
        cache = caches["estimation" if method == PRIMARY else "audit"]
        locator = SmoothFPERLocator(runner.editor, cache)
        loc = runner._locate(req, method, locator=locator)
        row = _location_row(loc)
        if method == PRIMARY:
            hot = runner._locate(req, method, locator=locator)
            row.update(hot_s=hot.loc_time_s, hot_peak_vram_bytes=hot.cost.peak_vram_bytes,
                       repeat=hot.selected_layers == loc.selected_layers,
                       hot_layers=hot.metadata["evaluated_layers"])
        journal.put(dict(case_id=req.id, **row))
    return journal.rows[key]


def gate_abd(runner, group, directory, banks, n_audit, mode):
    if mode == "bench_r2":
        journal = Journal(directory / "full_audit.jsonl", "case_id", "layer", "mode", "horizon")
        ids = {r.id for r in runner.cases[:n_audit]} | set(runner.bench_early[:n_audit])
        import_rows(runner.history / "full_audit.jsonl", journal,
                    lambda r: dict(r, J=r["score_smooth"], S=r["score_smooth"]) if r["case_id"] in ids else None)
    caches = _build_caches(runner, banks, keep_on_device=True, directory=directory)
    locations = Journal(directory / "locations.jsonl", "case_id", "method")
    return audit_layers(runner, group, directory, caches, min(n_audit, len(runner.cases)),
                        make_locator=SmoothFPERLocator, replay_search=replay_coarse_grid,
                        locate_primary=lambda r: smooth_location(runner, r, PRIMARY, locations, caches))


def compare_layers(fast, reference, *, archived=False):
    """逐层比较二进制浮点值；第二轮存档仅保存了四项端点量。"""
    layers = fast["metadata"]["evaluated_layers"]
    old = reference["metadata"]
    keys = ("G", "K", "J", "delta_norm") if archived else ("G", "K", "J", "delta_norm", "steps_run")
    reference_layers = old["evaluated_layers"]
    if not set(layers) <= set(reference_layers) or (not archived and layers != reference_layers):
        raise ValueError("等价核验的逐层记录不齐")
    diffs, exact, scores = {}, True, {}
    for key in keys:
        actual = {int(l): v for l, v in fast["metadata"]["per_layer_" + key].items()}
        expected = ({int(l): v["score_smooth"] for l, v in old["per_layer_variants"].items()}
                    if archived and key == "J" else {int(l): v for l, v in old["per_layer_" + key].items()})
        diffs[key] = max(abs(expected[l] - actual[l]) for l in layers)
        exact &= all(pack(">d", expected[l]) == pack(">d", actual[l]) for l in layers)
        scores[key] = expected
    best = min(layers, key=lambda l: (-scores["J"][l], scores["K"][l], l))
    selected = (best,) if scores["J"][best] > 1e-6 else ()
    if not archived:
        selected = tuple(reference["selected_layers"])
    same = tuple(fast["selected_layers"]) == selected
    return dict(max_abs=diffs, same_selection=same, exact=exact and same)


def gate_ce(runner, group, directory, banks, mode, kl_chunk_size=4):
    locations = Journal(directory / "locations.jsonl", "case_id", "method")
    edits = Journal(directory / "edits.jsonl", "case_id", "layer")
    bench = mode == "bench_r2"
    if bench:
        archived = {r["case_id"]: r for r in read_rows(runner.history / "locations.jsonl") if r["method"] == "F-PER"}
        checks = Journal(directory / "equivalence.jsonl", "case_id")
    # 模型级参考库一次性常驻设备，不计入逐请求热定位时钟；慢路径对照使用 CPU 基线库。
    caches = _build_caches(runner, banks, keep_on_device=True, directory=directory)
    slow_cache = None
    # 先完成两库定位与同硬件对照，避免冻结 PER-R1 的 Fisher 常驻显存计入热定位峰值。
    for index, req in enumerate(runner.cases):
        fast = smooth_location(runner, req, PRIMARY, locations, caches)
        rebuilt = smooth_location(runner, req, REBUILT, locations, caches)
        grids = [fast["metadata"]["evaluated_layers"], fast["hot_layers"], rebuilt["metadata"]["evaluated_layers"]]
        if any(tuple(grid) != coarse_grid(runner.depth) for grid in grids):
            raise ValueError("定位层集合偏离冻结网格")
        if bench and (req.id,) not in checks.rows:
            result = dict(case_id=req.id, archive=compare_layers(fast, archived[req.id], archived=True))
            if index < 2:
                def compare(accelerate, chunk):
                    nonlocal slow_cache
                    if not accelerate and slow_cache is None:
                        slow_cache = ExactReferenceKLCache.build(runner.model, runner.tokenizer,
                                                                 banks["estimation"], keep_on_device=False)
                    locator = SmoothFPERLocator(runner.editor, caches["estimation"] if accelerate else slow_cache,
                                                accelerate=accelerate, kl_chunk_size=chunk)
                    other = runner._locate(req, PRIMARY, locator=locator)
                    return dict(**compare_layers(fast, _location_row(other)), time_s=other.loc_time_s)
                result["reference"] = compare(False, 4)
                if kl_chunk_size != 4:
                    result["chunk"] = dict(size=kl_chunk_size, **compare(True, kl_chunk_size))
            checks.put(result)
    fisher = None
    if any((r.id, "PER-R1") not in locations.rows for r in runner.cases):
        cache = ReferenceFisherCache.build(runner.model, runner.tokenizer, generate_anchor_prefixes("estimation"))
        fisher = PERLocator(runner.editor, cache.to(device_of(runner.model)))
    rows = []
    for req in runner.cases:
        methods, metrics = {}, {}
        for method in METHODS:
            loc = (locations.rows[req.id, method] if method in (PRIMARY, REBUILT)
                   else _location(runner, req, method, locations, {}, fisher, R2_FIXED.get(group, 21)))
            methods[method] = selected_layer(loc)
            metrics[method] = _edit_metrics(runner, req, methods[method], edits)["metrics"]
        fast = locations.rows[req.id, PRIMARY]
        rows.append(dict(case_id=req.id, methods=methods, metrics=metrics, repeat=fast["repeat"],
                         canonical=canonical_key(req), hot_s=fast["hot_s"], n_evaluated=len(fast["hot_layers"]),
                         peak_vram_bytes=fast["hot_peak_vram_bytes"]))
    return dict(rows=rows)
