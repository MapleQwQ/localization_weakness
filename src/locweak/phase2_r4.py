"""第四轮开发集联合筛查、冻结配对及模型级定位和完整编辑。"""

from collections import Counter
from dataclasses import asdict
import fcntl
from itertools import islice
from pathlib import Path

import numpy as np

from . import assets
from .locators import (FixedLayerLocator, PERLocator, ReferenceFisherCache, SmoothFPERLocator,
                       WitnessedSmoothFPERLocator)
from .locators.anchor_bank import generate_anchor_prefixes
from .model_utils import device_of
from .phase1 import Journal, _location_row, read_rows, write_json
from .phase2 import _edit_metrics
from .phase2_r2 import normalized, selected_layer
from .phase2_r3 import _build_caches
from .types import EditRequest


R4_CHUNK_SIZE = 12
R4_FIXED = {"factual_llama3.1": 24, "factual_qwen3-8B": 5}
R4_METHODS = ("Witnessed-Smooth-F-PER", "Witnessed-Smooth-F-PER-Rebuilt", "Smooth-F-PER",
              "Smooth-F-PER-Rebuilt", "Witnessed-Control", "Strong-Fixed", "Native", "PER-R1")
R4_MODELS = ("llama3.1", "qwen3-8B")
WITNESSED, W_REBUILT, SMOOTH, S_REBUILT, CONTROL, FIXED, NATIVE, PER = R4_METHODS
REGRESSION_METHODS = (WITNESSED, W_REBUILT, SMOOTH, CONTROL)


def screen_dev_r4(runner, directory, model_name, max_scan=None):
    if model_name not in R4_MODELS or (max_scan is not None and max_scan < 1):
        raise ValueError("模型或筛查上限无效")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    runner.screen = Journal(directory / f"screen_{model_name}.jsonl", "variant", "case_id")
    with assets.development_only():
        for req in islice(assets.counterfact_dev_r4(), max_scan):
            runner._screen_request(req)
    return len(runner.screen.rows)


def _screens(directory, model):
    return {r["case_id"]: r for r in read_rows(directory / f"screen_{model}.jsonl")}


def _eligible(req, row):
    before = row["before"]
    return (row["reason"] == "入选" and normalized(req.target) != normalized(req.original_target)
            and before["original"]["correct"] and any(n["correct"] for n in before["locality"]))


def build_paired_manifest(directory, n_subjects=30):
    directory = Path(directory)
    if n_subjects < 1:
        raise ValueError("配对主体数须为正")
    screens = [_screens(directory, model) for model in R4_MODELS]
    with assets.development_only():
        pool = list(assets.counterfact_dev_r4())
        history = {normalized(req.subject) for loader in (assets.counterfact_dev, assets.counterfact_dev_r2,
                                                          assets.counterfact_dev_r3) for req in loader()}
    subjects = {normalized(r.subject) for r in pool}
    if len(subjects) != len(pool) or len({r.id for r in pool}) != len(pool) or subjects & history:
        raise ValueError("开发池主体重复或与既有开发集重叠")
    cases = []
    for req in pool:
        if any(req.id not in screen for screen in screens):
            break  # 缺失资格的前缀不能越过，否则续跑可能改变已选样本。
        if all(_eligible(req, screen[req.id]) for screen in screens):
            cases.append(dict(case_id=req.id, subject=req.subject, relation_id=req.metadata["relation_id"]))
            if len(cases) == n_subjects:
                break
    if len(cases) != n_subjects:
        raise ValueError(f"共同筛查前缀仅有 {len(cases)} 个合格主体，需要 {n_subjects} 个")
    manifest = dict(n_subjects=n_subjects, cases=cases, relation_counts=dict(Counter(r["relation_id"] for r in cases)))
    path = directory / "paired_30.json"
    with (directory / ".paired.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if assets.read_json(path) != manifest:
                raise ValueError("配对清单与冻结版本不一致")
        else:
            write_json(path, manifest)
    return manifest


def _locator(runner, method, model_name, caches, *, kl_chunk_size=R4_CHUNK_SIZE):
    if method == FIXED:
        return FixedLayerLocator(R4_FIXED[f"factual_{model_name}"])
    if method == NATIVE:
        return None
    if method == PER:
        bank = ReferenceFisherCache.build(runner.model, runner.tokenizer, generate_anchor_prefixes("estimation"))
        return PERLocator(runner.editor, bank.to(device_of(runner.model)))
    bank = caches["audit" if method in (W_REBUILT, S_REBUILT) else "estimation"]
    if method in (SMOOTH, S_REBUILT):
        return SmoothFPERLocator(runner.editor, bank, kl_chunk_size=kl_chunk_size)
    return WitnessedSmoothFPERLocator(runner.editor, bank, kl_chunk_size=kl_chunk_size,
                                      witness_mode="control" if method == CONTROL else "semantic")


def _locations(runner, model_name, folder, methods, banks):
    journal = Journal(folder / "locations.jsonl", "case_id", "method")
    pending = {m: [req for req in runner.cases if (req.id, m) not in journal.rows] for m in methods}
    caches = {}
    if any(pending[m] for m in methods if m in R4_METHODS[:5]):
        caches = _build_caches(runner, banks, directory=folder)
        runner._locate(runner.cases[0], WITNESSED, locator=_locator(runner, WITNESSED, model_name, caches))
    for method in methods:
        if not pending[method]:
            continue
        if method == PER:
            caches.clear()
        locator = _locator(runner, method, model_name, caches)
        algorithm = "ROME-CT" if method == NATIVE else method
        for req in pending[method]:
            loc = runner._locate(req, algorithm, locator=locator)
            hot, repeat = loc, None
            if method in (WITNESSED, SMOOTH, CONTROL):
                hot = runner._locate(req, algorithm, locator=locator)
                repeat = hot.selected_layers == loc.selected_layers
            row = _location_row(loc)
            row.update(method=method, algorithm=algorithm, hot_s=hot.loc_time_s, repeat=repeat,
                       hot_peak_vram_bytes=hot.cost.peak_vram_bytes)
            journal.put(dict(case_id=req.id, **row))
    return journal


class _EditJournal(Journal):
    def put(self, row):
        # 原生编辑器单独测量写入时间，离线端点评测有独立时钟。
        elapsed = 0. if row["layer"] is None else row["cost"]["time_s"]
        super().put(dict(row, edit_time_s=elapsed))


def _run(runner, model_name, folder, banks, methods, archive=None):
    folder.mkdir(parents=True, exist_ok=True)
    locations = _locations(runner, model_name, folder, methods, banks)
    edits = _EditJournal(folder / "edits.jsonl", "case_id", "layer")
    if archive is not None:
        # 历史行仅进入内存索引，本轮日志只追加缺失层。
        for row in read_rows(archive / "edits.jsonl"):
            elapsed = 0. if row["layer"] is None else row["cost"]["time_s"]
            edits.rows.setdefault(edits.key(row), dict(row, edit_time_s=elapsed))
    rows = []
    for req in runner.cases:
        layers, metrics, hot, edit_times = {}, {}, {}, {}
        for method in methods:
            loc = locations.rows[req.id, method]
            layers[method] = layer = selected_layer(loc)
            edit = _edit_metrics(runner, req, layer, edits)
            metrics[method], edit_times[method], hot[method] = edit["metrics"], edit["edit_time_s"], loc["hot_s"]
        witness = locations.rows[req.id, WITNESSED]["metadata"]
        rows.append(dict(case_id=req.id, subject=req.subject, relation_id=req.metadata["relation_id"],
                         methods=layers, metrics=metrics, hot_s=hot, edit_time_s=edit_times,
                         witness={k: witness[k] for k in ("witness_valid_entities", "smooth_top1", "veto_triggered",
                                                          "veto_from", "veto_to")}))
    return dict(model=model_name, rows=rows)


def run_confirm_model(runner, model_name, directory, banks):
    directory = Path(directory)
    manifest = assets.read_json(directory / "paired_30.json")
    ids = [r["case_id"] for r in manifest["cases"]]
    subjects = {normalized(c["subject"]) for c in manifest["cases"]}
    if len(subjects) != len(ids) or len(ids) != len(set(ids)) or len(ids) != manifest["n_subjects"]:
        raise ValueError("配对清单请求数无效")
    screens = _screens(directory, model_name)
    requests = {r.id: r for r in assets.counterfact_dev_r4()}
    runner.cases = [requests[i] for i in ids]
    runner.requests = {r.id: r for r in runner.cases}
    for case, req in zip(manifest["cases"], runner.cases, strict=True):
        if (case["subject"] != req.subject or case["relation_id"] != req.metadata["relation_id"]
                or not _eligible(req, screens[req.id])):
            raise ValueError("冻结配对主体与基线不一致")
    folder = directory / f"factual_{model_name}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "baseline.json"
    before = {i: screens[i]["before"] for i in ids}
    if path.exists():
        runner.baseline = assets.read_json(path)
        if runner.baseline["case_ids"] != ids or runner.baseline["cases"] != before:
            raise ValueError("已存基线与配对清单不一致")
    else:
        runner.baseline = dict(case_ids=ids, cases=before,
                               requests={i: asdict(requests[i]) for i in ids}, **runner._benchmark())
        write_json(path, runner.baseline)
    data = _run(runner, model_name, folder, banks, R4_METHODS)
    write_json(folder / "confirm.json", data)
    return data


def run_regress_r3(runner, model_name, directory, banks):
    group = f"factual_{model_name}"
    archive = assets.ROOT / "results/phase2_r3" / group
    folder = Path(directory) / "regress_r3" / group
    if folder.resolve().is_relative_to((assets.ROOT / "results/phase2_r3").resolve()):
        raise ValueError("第三轮存档仅供读取")
    runner.baseline = assets.read_json(archive / "baseline.json")
    ids = runner.baseline["case_ids"]
    if len(set(ids)) != 12 or len(ids) != 12:
        raise ValueError("回归校验需要第三轮原有的十二题")
    runner.requests = {i: EditRequest(**runner.baseline["requests"][i]) for i in ids}
    runner.cases = [runner.requests[i] for i in ids]
    data = _run(runner, model_name, folder, banks, REGRESSION_METHODS, archive)
    old = {r["case_id"]: selected_layer(r) for r in read_rows(archive / "locations.jsonl") if r["method"] == SMOOTH}
    rows = data["rows"]
    for r in rows:
        r["archived_smooth"] = old[r["case_id"]]
        before, after = r["methods"][SMOOTH], r["methods"][WITNESSED]
        w = r["witness"]
        r["veto_consistent"] = ((before, after) == (w["veto_from"], w["veto_to"]) and before != after
                                if w["veto_triggered"] else before == after)
    veto_diffs = [r["metrics"][WITNESSED]["Loc-Reg"] - r["metrics"][SMOOTH]["Loc-Reg"]
                  for r in rows if r["witness"]["veto_triggered"]]
    data["checks"] = dict(
        n=len(rows), smooth_reproduced=sum(r["methods"][SMOOTH] == r["archived_smooth"] for r in rows),
        vetoes=sum(r["witness"]["veto_triggered"] for r in rows),
        veto_consistent=sum(r["veto_consistent"] for r in rows),
        saved=sum(d < 0 for d in veto_diffs), harmed=sum(d > 0 for d in veto_diffs),
        bank_agreement=sum(r["methods"][WITNESSED] == r["methods"][W_REBUILT] for r in rows),
        hot_percentiles={m: np.percentile([r["hot_s"][m] for r in rows], [50, 95]).tolist()
                         for m in REGRESSION_METHODS})
    write_json(folder / "regress.json", data)
    return data
