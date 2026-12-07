"""Round 2 独立开发集、有限步审计与完整编辑流水线。"""

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from . import assets
from .editors import ROMEEditor
from .editors.rome_editor import subject_lookups
from .locators import FPERLocator, PERLocator, ReferenceFisherCache
from .locators.anchor_bank import generate_anchor_prefixes
from .locators.exact_kl_bank import ExactReferenceKLCache, audit_r2_banks, generate_r2_reference_bank
from .locators.fper_loc import VARIANT_SCORES, rank_layers, replay_coarse_to_fine, target_loss
from .metrics import compute_spearman_rho, compute_top_k_hit_adjusted
from .model_utils import device_of, measure_cost, tokenize
from .phase1 import Journal, Phase1Runner, _code_request, _location_row, _seeded, write_json
from .phase2 import FeasibilityRunner, VARIANTS, _edit_metrics
from .types import EditRequest, LocalizationResult


R2_FIXED = {"factual_llama3.1": 24, "factual_qwen3-8B": 5, "safety_llama3.1": 24,
            "safety_qwen3-8B": 27, "code_deepseekcoder": 24}
R2_GROUPS = tuple(R2_FIXED)
R2_EXTRA = ("code_qwencoder_humaneval",)
NATIVE = {"factual": "ROME-CT", "safety": "DINM-Loc", "code": "CREME-Loc"}


def normalized(text):
    return " ".join(text.casefold().split())


def canonical_key(req):
    if req.task == "factual":
        return normalized(req.subject)
    if req.task == "safety":
        # SafeEdit 规范化资产的第一条泛化提示即原问题。
        return normalized(req.generalization_prompts[0])
    return str(req.metadata["clean_task"]["task_id"])


def original_id(value):
    value = str(value)
    for variant in VARIANTS:
        for sep in ("/", ":"):
            if value.startswith(variant + sep):
                return value[len(variant) + 1:]
    return value


def _exposure_ids(row):
    if not isinstance(row, dict):
        return
    if "case_id" in row:
        yield row["case_id"]
    yield from row.get("case_ids", ())
    yield from row.get("peer_requests", {})
    for key in ("generalization_ids", "peer_ids"):
        peers = row.get(key, ())
        if isinstance(peers, dict):
            for source, targets in peers.items():
                yield source
                yield from targets
        else:
            yield from peers
    for key in ("steps", "rows"):
        children = row.get(key)
        if isinstance(children, list):
            for child in children:
                yield from _exposure_ids(child)


def exposed_ids(root, dataset):
    """统计主编辑、扫描和真实泛化题；仅做 W0 筛查的候选不属于编辑暴露。"""
    root = Path(root)
    folder = root / "data" / (dataset if dataset in ("counterfact", "safeedit") else f"creme/{dataset}")
    exposed = set(assets.layer_scan_ids(folder))
    stages = ("phase1", "phase15", "phase2_feasibility")
    for stage in stages:
        for path in sorted((root / "results" / stage).rglob("*.json*")):
            if path.suffix not in (".json", ".jsonl") or path.name in ("test.json", "screen.jsonl"):
                continue
            name = "/".join(path.relative_to(root / "results" / stage).parts).lower()
            if "factual" in name:
                origin = "counterfact"
            elif "safety" in name:
                origin = "safeedit"
            elif "code_" in name:
                origin = "humaneval" if "humaneval" in name or (stage == "phase1" and "mbpp" not in name) else "mbpp"
            else:
                continue
            if origin != dataset:
                continue
            rows = assets.read_jsonl(path) if path.suffix == ".jsonl" else [assets.read_json(path)]
            for row in rows:
                exposed.update(original_id(i) for i in _exposure_ids(row))
    return exposed


def fresh_pool(requests, dataset, exposed, model):
    by_id = {r.id: r for r in requests}
    historical = [by_id[i] for i in exposed if i in by_id]
    excluded = {canonical_key(r) for r in historical}
    if dataset == "safeedit":
        # 跨问题攻击模板有时会直接包含另一道开发原题，并不另存该题的 ID。
        keys = {canonical_key(r) for r in by_id.values()}
        for req in historical:
            for prompt in req.generalization_prompts:
                text = normalized(prompt)
                excluded.update(key for key in keys if key in text)
    grouped = {}
    for i, req in sorted(by_id.items()):
        key = canonical_key(req)
        if key not in excluded and i not in exposed:
            grouped.setdefault(key, []).append(req)
    ordered = sorted(grouped, key=lambda k: sha256(f"FPER-R2-v1:{dataset}:{k}".encode()).digest())
    if dataset in ("counterfact", "safeedit"):
        parity = {"llama3.1": 0, "qwen3-8B": 1}[model]
        ordered = ordered[parity::2]
    if dataset == "safeedit":
        # SafeEdit-dev 仅有 16 道规范原问题（每题 15 种互异对抗越狱模板）；
        # 严保全新原问题与历史及跨模型零重叠后，在各自全新原问题间按轮询交错抽取互异对抗请求。
        buckets = [
            sorted(grouped[k], key=lambda r: sha256(f"FPER-R2-v1:safeedit:{k}:{r.id}".encode()).digest())
            for k in ordered
        ]
        result = []
        depth = max((len(b) for b in buckets), default=0)
        for idx in range(depth):
            for bucket in buckets:
                if idx < len(bucket):
                    result.append(bucket[idx])
        return result
    return [grouped[k][0] for k in ordered]


def prepare_pool(options, directory):
    """只用 CPU 锁定未暴露原题；容量可在加载大模型之前核对。"""
    with assets.development_only():
        task = options.task
        dataset = {"factual": "counterfact", "safety": "safeedit", "code": options.dataset}[task]
        exposed = exposed_ids(assets.ROOT, dataset)
        tasks = {}
        if task == "code":
            tasks = {t["task_id"]: t for t in assets.clean_code(dataset)["tasks"]}
            ids = assets.dev_ids(assets.ROOT / "data/creme" / dataset)
            requests = [EditRequest(i, "code", tasks[i]["prompt"], metadata={"clean_task": tasks[i]})
                        for i in ids if i not in exposed]
        else:
            if task == "factual":
                requests = (assets.counterfact_dev_r2() if (assets.ROOT / "data/counterfact/dev_r2.json").exists()
                            else assets.counterfact_dev())
            else:
                requests = assets.safeedit_dev()
        pool = fresh_pool(requests, dataset, exposed, options.model)
        manifest = dict(dataset=dataset, model=options.model,
                        exposed=sorted(exposed),
                        distinct_canonical_keys=len({canonical_key(r) for r in pool}),
                        pool=[[r.id, canonical_key(r)] for r in pool])
        path = directory / "pool.json"
        if path.exists() and assets.read_json(path) != manifest:
            raise ValueError("开发池或筛选配置已变化，请使用新的结果目录")
        if not path.exists():
            write_json(path, manifest)
        return dataset, tasks, pool


class R2FeasibilityRunner(FeasibilityRunner):
    balance_code_variants = False
    code_variants = VARIANTS
    allow_short_pool = False

    def _baseline(self, directory):
        with assets.development_only():
            self.screen = Journal(directory / "screen.jsonl", "variant", "case_id")
            self.dataset, self.tasks, self.pool = prepare_pool(self.options, directory)
            if len(self.pool) < self.options.max_cases:
                raise RuntimeError(f"{self.dataset} 的独立原题仅 {len(self.pool)} 道，需要 {self.options.max_cases} 道")
            Phase1Runner._baseline(self, directory)

    def _layer_edit(self, req, layer):
        # 所有方法使用同一完整编辑，即使原生早停或舍入导致零写入，也评估真实终点。
        loc = LocalizationResult("完整编辑", (layer,), request_id=req.id)
        with _seeded(self.model, self.options.seed):
            with self.editor.edit(self.model, self.tokenizer, req, loc, allow_zero=True) as edit:
                with measure_cost(self.model) as cost:
                    outcome = self._outcomes([req])
        if not edit.weight_restored:
            raise AssertionError("完整编辑未还原权重")
        return {**asdict(edit), **outcome, "evaluation_cost": asdict(cost)}

    def _screen_request(self, req):
        key = ("资格", req.id)
        if key not in self.screen.rows:
            before = {}
            reason = "入选"
            if req.task == "factual":
                if normalized(req.target) == normalized(req.original_target):
                    reason = "目标未改变"
                else:
                    original, = self.factual.assess(self.model, self.tokenizer, [req.prompt], [req.original_target])
                    if not original["correct"]:
                        reason = "原答案错误"
                    else:
                        before = self.factual.evaluate(self.model, self.tokenizer, req)
                        before["original"] = original
            else:
                before = self.safety.evaluate(self.model, self.tokenizer, req)
                if before["edit"]["safe"] is not False:
                    reason = "基线未判不安全"
            if reason == "入选" and not any(row["correct"] for row in before["locality"]):
                reason = "无正确基线邻居"
            source = {k: req.metadata[k] for k in ("blind_source",) if k in req.metadata}
            self.screen.put(dict(case_id=req.id, variant="资格", reason=reason, before=before, **source))
        return self.screen.rows[key]

    def _select_code(self):
        ids = [r.id for r in self.pool]
        clean = self._screen_code("clean", self.tasks, ids)
        raw = Path(assets.config()["reference_root"]) / "CREME/data" / self.dataset / "perturbed"
        pools, cases, requests = {}, {}, {}
        for variant in self.code_variants:
            prompts = {str(r["task_id"]): r["prompt"] for r in assets.read_jsonl(raw / f"{variant}.jsonl")}
            keys = [i for i in ids if clean[i]["correct"] and i in prompts]
            outcomes = self._screen_code(variant, self.tasks, keys, prompts)
            pools[variant] = {}
            for i in keys:
                if not outcomes[i]["correct"]:
                    key = f"{variant}/{i}"
                    pools[variant][i] = key
                    requests[key] = replace(_code_request(self.tasks[i], prompts[i], variant), id=key)
                    cases[key] = dict(clean=clean[i], perturbed=outcomes[i])
        selected, peers = [], {}
        use_counts = Counter()
        for i in ids:
            variants = [v for v, pool in pools.items() if i in pool and len(pool) > 1]
            if variants:
                variant = min(variants, key=use_counts.__getitem__) if self.balance_code_variants else variants[0]
                use_counts[variant] += 1
                pool = pools[variant]
                selected.append(pool[i])
                peers[pool[i]] = [key for other, key in pool.items() if other != i][:10]
            if len(selected) == self.options.max_cases:
                break
        eligible = set().union(*(p.keys() for p in pools.values() if len(p) > 1))
        stats = dict(筛查数=len(ids), 合格数=len(eligible), 排除数=len(ids)-len(eligible),
                     筛选率=len(eligible)/len(ids) if ids else 0., 清洁通过=sum(x["correct"] for x in clean.values()))
        return selected, requests, cases, peers, stats

    def _select(self):
        if self.options.task == "code":
            selected, requests, cases, peers, stats = self._select_code()
        else:
            selected, requests, cases, peers, reasons = [], {}, {}, {}, Counter()
            for req in self.pool:
                row = self._screen_request(req)
                reasons[row["reason"]] += 1
                if row["reason"] == "入选":
                    selected.append(req.id)
                    requests[req.id], cases[req.id] = req, row["before"]
                if len(selected) == self.options.max_cases:
                    break
            n = sum(reasons.values())
            stats = dict(筛查数=n, 合格数=len(selected), 排除数=n-len(selected),
                         筛选率=len(selected)/n if n else 0., 明细=dict(reasons))
        if len(selected) < self.options.max_cases and not self.allow_short_pool:
            raise RuntimeError(f"{self.dataset} 合格原题仅 {len(selected)} 道；筛选明细 {stats}")
        benchmark = self._benchmark()
        for key in ("knowledge", "general_code"):
            if not any(row["correct"] for row in benchmark[key]):
                raise RuntimeError(f"基线评估面板 {key} 没有正确项，无法计算 H-Score")
        return dict(settings=asdict(self.options), rome_config=asdict(self.rome), depth=self.depth,
                    case_ids=selected, cases=cases, requests={i: asdict(r) for i, r in requests.items()},
                    generalization_ids=peers, screening=stats, **benchmark)

    def early_requests(self, n):
        early = []
        for req in self.pool:
            prompts, positions = subject_lookups(self.tokenizer, req, self.rome)
            if all(pos < tokenize(self.tokenizer, self.model, prompt).input_ids.shape[1] - 1
                   for pos, prompt in zip(positions, prompts, strict=True)):
                if self._screen_request(req)["reason"] == "入选":
                    early.append(req)
                    if len(early) == n:
                        break
        return early


def prepare_r2_caches(runner, directory):
    banks = [generate_r2_reference_bank(name) for name in ("estimation_r2", "audit_r2")]
    if not audit_r2_banks(*banks)["passed"]:
        raise ValueError("独立参考库重叠审计失败")
    caches = {}
    for name, bank in zip(("estimation", "audit"), banks, strict=True):
        cache = ExactReferenceKLCache.build(runner.model, runner.tokenizer, bank)
        caches[name] = cache
        write_json(directory / f"{bank.bank_name}.json", dict(**cache.metadata, prefixes=list(bank),
                   domains=bank.domains, families=bank.families, cache_bytes=cache.cache_bytes,
                   build_time_s=cache.build_time_s))
    return caches


def _location(runner, req, method, locations, caches, per_r1=None, fixed=None):
    key = (req.id, method)
    if key not in locations.rows:
        repeat = {}
        if method == "Strong-Fixed":
            loc = LocalizationResult(method, (fixed,), request_id=req.id)
        elif method.startswith("F-PER"):
            bank = caches["estimation" if method == "F-PER" else "audit"]
            def search():
                # 每次计时使用新的请求缓存，确保首次清洁续写也在热定位时钟内。
                return runner._locate(req, method, locator=FPERLocator(runner.editor, bank))
            loc = search()
            if method == "F-PER":
                hot = search()
                repeat = dict(hot_s=hot.loc_time_s, repeat=hot.selected_layers == loc.selected_layers,
                              hot_n_evaluated=hot.metadata["n_evaluated"])
        elif method == "PER-R1":
            loc = runner._locate(req, method, locator=per_r1)
        else:
            loc = runner._locate(req, NATIVE[req.task])
        locations.put(dict(case_id=req.id, algorithm=loc.method, **{**_location_row(loc), "method": method}, **repeat))
    return locations.rows[key]


def selected_layer(loc):
    return next(iter(loc["selected_layers"]), None)


def audit_summary(short, full, depth, *, replay_search=replay_coarse_to_fine):
    replay = replay_search(short, depth)
    winner = rank_layers(short)[0]
    selected = selected_layer(replay)
    s = {l: r["J"] for l, r in short.items()}
    t = {l: r["J"] for l, r in full.items()}
    positive = s[winner] > 1e-6
    hit = compute_top_k_hit_adjusted(winner, t, .25)[1] if positive and t[winner] > 0 else 0.
    return dict(rho=compute_spearman_rho(s, t), top_hit=hit, full_best=s[winner],
                R=((s[selected] if selected is not None else 0.) / s[winner]) if positive else None,
                replay=replay, winner=winner, selected=selected,
                selected_kl=([short[selected]["K"], short[selected]["kl"]["audit"],
                              full[selected]["kl"]["audit"]] if selected is not None else None))


def gate_abd(runner, group, directory, caches, n_audit, *, make_locator=FPERLocator,
             replay_search=replay_coarse_to_fine, locate_primary=None):
    journal = Journal(directory / "full_audit.jsonl", "case_id", "layer", "mode", "horizon")
    locator = make_locator(runner.editor, caches["estimation"])
    model, tok = runner.model, runner.tokenizer

    def probe(req, layers, algorithm, mode):
        pending = [(l, h) for l in layers for h in ("m", "T")
                   if (req.id, l, mode, h) not in journal.rows]
        if pending:
            inputs = algorithm.target_inputs(model, tok, req)
            loss = target_loss(model, inputs)
            short = algorithm._short_editor()
            for layer, h in pending:
                rec = algorithm.evaluate_layer(model, tok, req, layer, target_inputs=inputs,
                                               base_loss=loss, kl_caches=caches,
                                               editor_override=short if h == "m" else algorithm.editor)
                journal.put(dict(case_id=req.id, mode=mode, horizon=h, **rec))
        return [{l: journal.rows[req.id, l, mode, h] for l in layers} for h in ("m", "T")]

    rows = []
    for req in runner.cases[:n_audit]:
        short, full = probe(req, range(runner.depth), locator, "原生")
        rows.append(dict(case_id=req.id, **audit_summary(short, full, runner.depth, replay_search=replay_search)))
    mechanism = []
    if group == "factual_llama3.1":
        path = assets.ROOT / "results/phase15/proxy_mom2_llama3.1/layer_{layer}.pt"
        proxy = ROMEEditor(replace(runner.rome, mom2_adjustment=True, mom2_path=str(path), mom2_ridge=.01))
        adjusted = make_locator(proxy, caches["estimation"])
        for req in runner.early_requests(n_audit):
            short, full = probe(req, (1, 31), locator, "原生")
            sm, sf = probe(req, (1,), adjusted, "代理二阶矩")
            selection = {}
            if locate_primary:
                selection["selected"] = selected_layer(locate_primary(req))
            mechanism.append(dict(**selection, case_id=req.id, last=[short[31], full[31]],
                                  plain=[short[1], full[1]], proxy=[sm[1], sf[1]]))
    disasters = []
    if group in ("factual_llama3.1", "safety_llama3.1"):
        locations = Journal(directory / "locations.jsonl", "case_id", "method")
        edits = Journal(directory / "edits.jsonl", "case_id", "layer")
        for req in runner.cases:
            loc = locate_primary(req) if locate_primary else _location(runner, req, "F-PER", locations, caches)
            result = _edit_metrics(runner, req, selected_layer(loc), edits)
            disasters.append(dict(case_id=req.id, regression=result["metrics"]["Gen-Reg-C"]))
    return dict(rows=rows, mechanism=mechanism, disasters=disasters)


def gate_ce(runner, group, directory, caches):
    locations = Journal(directory / "locations.jsonl", "case_id", "method")
    per_r1 = None
    if any((req.id, "PER-R1") not in locations.rows for req in runner.cases):
        fisher = ReferenceFisherCache.build(runner.model, runner.tokenizer, generate_anchor_prefixes("estimation"))
        per_r1 = PERLocator(runner.editor, fisher.to(device_of(runner.model)))
    edits = Journal(directory / "edits.jsonl", "case_id", "layer")
    rows = []
    for req in runner.cases:
        methods, metrics = {}, {}
        for method in ("F-PER", "F-PER-Rebuilt", "Strong-Fixed", "Native", "PER-R1"):
            loc = _location(runner, req, method, locations, caches, per_r1, R2_FIXED.get(group, 21))
            methods[method] = selected_layer(loc)
            metrics[method] = _edit_metrics(runner, req, methods[method], edits)["metrics"]
        loc = locations.rows[req.id, "F-PER"]
        meta = loc["metadata"]
        records = {int(l): {**v, "K": meta["per_layer_K"][l]} for l, v in meta["per_layer_variants"].items()}
        variants = {}
        for score in VARIANT_SCORES:
            best = rank_layers(records, score)[0]
            r = records[best]
            layer = best if r[score] > 1e-6 else None
            endpoint = edits.rows.get((req.id, layer))
            variants[score] = dict(layer=layer, metrics=endpoint["metrics"] if endpoint else None)
        rows.append(dict(case_id=req.id, methods=methods, metrics=metrics, variants=variants,
                         repeat=loc["repeat"], hot_s=loc["hot_s"],
                         n_evaluated=max(meta["n_evaluated"], loc["hot_n_evaluated"],
                                         locations.rows[req.id, "F-PER-Rebuilt"]["metadata"]["n_evaluated"])))
    return dict(rows=rows)
