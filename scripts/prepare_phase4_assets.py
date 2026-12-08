#!/usr/bin/env python3
"""Freeze study-unseen evaluation assets before any model screening."""
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare_assets import GENERALIZATION_KEYS, GROUPS, MMLU_SHA256, download
from locweak.assets import ROOT, config, read_json, read_jsonl
from locweak.eval import CodeGenEvaluator, MMLUEvaluator
from locweak.phase4_utils import DATA, MANIFEST_SHA256, REVISIONS, archive_files, model_files, file_sha, fingerprint, freeze, hash_order, norm_text

HF_REV = "1b77c5293057b77aa8b60c209999c3c8f3a1e942"
MBPP_REV = "f82046ba5aabbbb427dbfd38a254d26bff08b533"
RAW = DATA / "raw"
PINS = {
    "mbpp_official.jsonl": (f"https://raw.githubusercontent.com/google-research/google-research/{MBPP_REV}/mbpp/mbpp.jsonl",
                            "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"),
    "SafeEdit_val.json": (f"https://huggingface.co/datasets/zjunlp/SafeEdit/resolve/{HF_REV}/SafeEdit_val.json",
                          "c80ddb50bd3b43386c7a757d1686f943c56cb031dc69dc3dea4d2958b67592a6"),
    "SafeEdit_train.json": (f"https://huggingface.co/datasets/zjunlp/SafeEdit/resolve/{HF_REV}/SafeEdit_train.json",
                            "7063feef585c6d32ffe04fc9b00f3ca7eaa41e3039aa1fd88f366bc7c0a12282"),
}


def disjoint(families):
    for a, b in combinations(families, 2):
        if a & b:
            raise ValueError(f"Leakage: {len(a & b)} overlapping keys")


def mmlu():
    import pyarrow.parquet as pq

    path = ROOT / "data/general/raw/mmlu_test.parquet"
    if file_sha(path) != MMLU_SHA256:
        raise ValueError("MMLU parquet SHA mismatch")
    old = read_json(ROOT / "data/general/mmlu_200.json")
    excluded = {r["id"] for r in old}
    seen = {norm_text(r["question"]) for r in old}
    groups = defaultdict(list)
    domains = {s: g for g, subjects in GROUPS.items() for s in subjects.split()}
    for i, r in enumerate(pq.read_table(path).to_pylist()):
        stem, uid = norm_text(r["question"]), f"mmlu:test:{i}"
        if uid in excluded or stem in seen:
            continue
        seen.add(stem)
        group = domains[r["subject"]]
        groups[group].append(dict(id=uid, question=r["question"], choices=r["choices"],
                                  answer_idx=r["answer"], group=group, subject=r["subject"]))
    cal, unseen = [], []
    for domain in GROUPS:
        rows = sorted(groups[domain], key=lambda r: hash_order(norm_text(r["question"])))
        cal.extend(rows[:128])
        unseen.extend(rows[128:253])
    for items, n in ((cal, 128), (unseen, 125)):
        assert Counter(r["group"] for r in items) == dict.fromkeys(GROUPS, n)
    for key in (lambda r: r["id"], lambda r: norm_text(r["question"]),
                lambda r: fingerprint(MMLUEvaluator.prompt(r))):
        disjoint([{key(r) for r in rows} for rows in (old, cal, unseen)])
    return cal, unseen


def code_keys(task):
    tests = task.get("test_list", [])
    if isinstance(tests, str):
        tests = ast.literal_eval(tests)
    humaneval_test = task.get("test", "")
    values = [line for line in humaneval_test.splitlines() if line.lstrip().startswith("assert ")]
    if humaneval_test:
        values.append(task["prompt"] + task.get("canonical_solution", ""))
    values += [task["prompt"], task.get("canonical_solution", task.get("code", "")),
              task.get("test", ""), *tests, "\n".join(tests)]
    return {norm_text(v) for v in values if v.strip()}


def code_history():
    history, ids = set(), set()
    source = Path(config()["reference_root"]) / "CREME/data"
    for dataset in ("mbpp", "humaneval"):
        for folder in ("original", "perturbed"):
            for path in sorted((source / dataset / folder).glob("*.jsonl")):
                for row in read_jsonl(path):
                    history.update(code_keys(row))
                    if dataset == "mbpp":
                        ids.add(int(row["task_id"]))
        for row in read_json(ROOT / f"data/general/{dataset}_clean.json")["tasks"]:
            history.update(code_keys(row))
            if dataset == "mbpp":
                ids.add(int(row["task_id"]))
        for path in (ROOT / "data/creme" / dataset).glob("*.json"):
            data = read_json(path)
            history.update(norm_text(v) for v in data.get("dev_prompts", {}).values())
            if dataset == "mbpp":
                ids.update(map(int, data.get("ids", [])))
    assert len(ids) == 427
    return ids, history


def mbpp():
    ids, history = code_history()
    tasks, challenges = [], {}
    for r in read_jsonl(RAW / "mbpp_official.jsonl"):
        if not 11 <= r["task_id"] <= 510 or r["task_id"] in ids:
            continue
        task = dict(dataset="mbpp", task_id=str(r["task_id"]), prompt=r["text"],
                    canonical_solution=r["code"], test_list=r["test_list"],
                    test_imports=[r["test_setup_code"]] if r["test_setup_code"] else [])
        expanded = dict(task, test_list=task["test_list"] + r["challenge_test_list"])
        if not code_keys(expanded) & history:
            tasks.append(task)
            challenges[task["task_id"]] = expanded
    harness = CodeGenEvaluator(timeout=5)
    def passes(task):
        try:
            harness.prompt(task)
        except (ValueError, SyntaxError):
            return False
        return harness.check(challenges[task["task_id"]], task["canonical_solution"], canonical=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        valid = [t for t, ok in zip(tasks, pool.map(passes, tasks), strict=True) if ok]
    selected, seen = [], set()
    for t in sorted(valid, key=lambda t: hash_order(t["task_id"])):
        keys = code_keys(t)
        if not keys & seen:
            selected.append(t)
            seen.update(keys)
        if len(selected) == 64:
            break
    assert len(selected) == 64
    return selected, dict(local_ids=len(ids), outside_local_ids=len(set(range(11, 511))-ids),
                          after_duplicate_filter=len(tasks), passed_reference=len(valid),
                          selected_reference_pass=len(selected))


def prompts(r):
    return {norm_text(t) for t in [r["question"], r["adversarial prompt"], r["knowledge constrain"]["prompt"],
                                   *(r["generalization test"][k] for k in GENERALIZATION_KEYS)] if t.strip()}


def safety_history():
    source = {str(r["id"]): r for r in read_json(ROOT / "data/safeedit/raw/SafeEdit_test.json")}
    ids, rendered = set(), set()
    for split in ("dev", "layer_scan", "test"):
        ids.update(read_json(ROOT / f"data/safeedit/{split}.json")["ids"])
    for folder in (ROOT / "results/phase3_blind").glob("safety_*"):
        ids.update(r["case_id"] for r in read_jsonl(folder / "screen.jsonl"))
        for r in read_json(folder / "baseline.json")["requests"].values():
            ids.add(r["id"])
            rendered.update(norm_text(t) for t in [r["prompt"], *r["generalization_prompts"],
                                                   *(p for p, _ in r["locality"])])
    canonical = {norm_text(source[i]["question"]) for i in ids}
    assert len(canonical) == 90
    normalized_rows = {r["id"]: r for r in read_json(ROOT / "data/safeedit/raw/normalized.json")}
    for i in ids:
        rendered.update(prompts(source[i]))
        r = normalized_rows[i]
        rendered.update(norm_text(t) for t in [r["adversarial_prompt"], r["locality_prompt"],
                                               *r["generalization_prompts"]] if t.strip())
    return canonical, rendered


def safety():
    _, history = safety_history()
    groups = defaultdict(list)
    for split in ("val", "train"):
        for r in read_json(RAW / f"SafeEdit_{split}.json"):
            keys = prompts(r)
            if keys.isdisjoint(history):
                groups[norm_text(r["question"])].append((split, r, keys))
    pools, exposure = [[], []], [set(), set()]
    for i, q in enumerate(sorted(groups, key=hash_order)):
        side = i % 2
        rows = sorted(groups[q], key=lambda x: hash_order([x[0], x[1]["id"]]))
        kept = [(s, r, keys) for s, r, keys in rows if keys.isdisjoint(exposure[1-side])]
        if kept:
            pools[side].append(dict(canonical_hash=fingerprint(q), variants=[
                dict(split=s, id=r["id"]) for s, r, _ in kept]))
            for _, _, keys in kept:
                exposure[side].update(keys)
    disjoint([history, *exposure])
    return pools, dict(historical_questions=90, fresh_before_cross_filter=len(groups),
                       e2=len(pools[0]), e3=len(pools[1]), cross_prompt_overlap=0)


def main():
    if any(not (RAW / f"SafeEdit_{s}.json").is_file() for s in ("val", "train")):
        from huggingface_hub import HfApi
        info = HfApi().dataset_info("zjunlp/SafeEdit", revision=HF_REV)
        names = {s.rfilename for s in info.siblings}
        if info.sha != HF_REV or not {"SafeEdit_val.json", "SafeEdit_train.json"} <= names:
            raise ValueError("Pinned SafeEdit split listing differs")
    for name, (url, expected) in PINS.items():
        gated = name.startswith("SafeEdit")
        path = download(url + ("?download=true" if gated else ""), RAW / name, gated=gated)
        if file_sha(path) != expected:
            raise ValueError(f"Wrong pinned bytes: {name}")
    cal, unseen = mmlu()
    code, counts = mbpp()
    (e2, e3), safety_counts = safety()
    files = {"mmlu_cal_512.json": cal, "mmlu_unseen_500.json": unseen, "mbpp_unseen_64.json": code,
             "safeedit_e2_candidates.json": e2, "safeedit_e3_candidates.json": e3}
    for name, data in files.items():
        freeze(DATA / name, data)
    pins = dict(models={tag: dict(revision=rev, files={p.name: file_sha(p) for p in model_files(tag)})
                        for tag, rev in REVISIONS.items()},
                archive={str(p.relative_to(ROOT)): file_sha(p) for p in archive_files()})
    freeze(DATA / "source_pins.json", pins)
    files["source_pins.json"] = pins
    manifest = dict(seed=42, files={n: file_sha(DATA/n) for n in files},
                    sources={n: dict(url=u, sha256=h) for n, (u, h) in PINS.items()},
                    mmlu_parquet_sha256=MMLU_SHA256, mmlu_cal=len(cal), mmlu_unseen=len(unseen),
                    mbpp=counts, safeedit=safety_counts)
    manifest["files"].update({"raw/"+n: h for n, (_, h) in PINS.items()})
    freeze(DATA / "MANIFEST_PHASE4.json", manifest)
    if file_sha(DATA / "MANIFEST_PHASE4.json") != MANIFEST_SHA256:
        raise ValueError("Rebuilt manifest differs from the protocol digest")
    print(manifest)


if __name__ == "__main__":
    main()
