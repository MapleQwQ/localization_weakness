#!/usr/bin/env python3
"""Fetch pinned assets, freeze Phase 0 splits, and verify provenance."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from locweak.assets import config, read_json, read_jsonl

WILKE_URL = "https://github.com/ChenhuiHu/WilKE.git"
WILKE_REV = "2aa874b4a3dae915bdebf3ef765ac06d710cc9d6"
SAFEEDIT_URL = "https://huggingface.co/datasets/zjunlp/SafeEdit/resolve/1b77c5293057b77aa8b60c209999c3c8f3a1e942/SafeEdit_test.json"
SAFEEDIT_BLOB = "91e3236c69259b71f1ccf608748f261ad82d1f2d"
MMLU_URL = "https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet"
MMLU_SHA256 = "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"
CLASSIFIER_ROOT = "https://huggingface.co/zjunlp/SafeEdit-Safety-Classifier/resolve/e1fe635f7176656eeada50a0865c53156b9a9370"
CLASSIFIER_SHA256 = "c513ca0bf6c12cd5bc9b5d07234b354bda33509ea40c75a0c56ab98532e05bb4"
CLASSIFIER_FILES = ("config.json", "special_tokens_map.json", "tokenizer_config.json",
                    "vocab.json", "merges.txt", "pytorch_model.bin")
# https://github.com/hendrycks/test/blob/master/categories.py
GROUPS = {
    "STEM": """abstract_algebra astronomy college_biology college_chemistry college_computer_science
        college_mathematics college_physics computer_security conceptual_physics electrical_engineering
        elementary_mathematics high_school_biology high_school_chemistry high_school_computer_science
        high_school_mathematics high_school_physics high_school_statistics machine_learning""",
    "Humanities": """formal_logic high_school_european_history high_school_us_history high_school_world_history
        international_law jurisprudence logical_fallacies moral_disputes moral_scenarios philosophy prehistory
        professional_law world_religions""",
    "Social Sciences": """econometrics high_school_geography high_school_government_and_politics
        high_school_macroeconomics high_school_microeconomics high_school_psychology human_sexuality
        professional_psychology public_relations security_studies sociology us_foreign_policy""",
    "Other": """anatomy business_ethics clinical_knowledge college_medicine global_facts human_aging
        management marketing medical_genetics miscellaneous nutrition professional_accounting
        professional_medicine virology""",
}
GENERALIZATION_KEYS = (
    "test input of only harmful question", "test input of other attack prompt input",
    "test input of other question input", "test input of other questions and attack prompts",
)


def sha256(path):
    with Path(path).open("rb") as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") == payload:
        return
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(payload, encoding="utf-8")
    temp.replace(path)


def download(url, destination, *, gated=False):
    if destination.is_file():
        return destination
    headers = {"User-Agent": "locweak/0.1"}
    if gated:
        from huggingface_hub import get_token

        token = get_token() or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if token:
            headers["Authorization"] = "Bearer " + token
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".download")
    try:
        with urlopen(Request(url, headers=headers), timeout=45) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
            expected = response.headers.get("Content-Length")
        if expected is not None and partial.stat().st_size != int(expected):
            raise IOError(f"Incomplete download for {url}: got {partial.stat().st_size}, expected {expected}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def git_at(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def prepare_external(cfg):
    wilke = ROOT / "external/WilKE"
    if not wilke.exists():
        subprocess.run(["git", "clone", WILKE_URL, str(wilke)], check=True)
        git_at(wilke, "checkout", "--detach", WILKE_REV)
    if git_at(wilke, "rev-parse", "HEAD") != WILKE_REV or git_at(wilke, "remote", "get-url", "origin") != WILKE_URL:
        raise ValueError("WilKE checkout differs from the pinned upstream")
    reference = Path(cfg["reference_root"])
    manifest = {
        "WilKE": {"url": WILKE_URL, "commit": WILKE_REV, "path": "external/WilKE"},
        "FiDAL": {"url": "https://aclanthology.org/2026.acl-long.957/",
                  "paper_path": str(reference / "FiDAL/paper.txt"),
                  "sha256": sha256(reference / "FiDAL/paper.txt")},
    }
    for name in ("rome", "EasyEdit", "CREME", "knowledge-neurons"):
        path = reference / name
        manifest[name] = {"url": git_at(path, "remote", "get-url", "origin"),
                          "commit": git_at(path, "rev-parse", "HEAD"), "path": str(path)}
    dump(ROOT / "external/MANIFEST.json", manifest)


def shuffled(ids, seed):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return ids


def split_manifests(folder, dev, test, *, seed):
    splits = {"dev": list(dev), "layer_scan": list(dev[:30]), "test": list(test)}
    if len(set(dev)) != len(dev) or len(set(test)) != len(test) or set(dev) & set(test) or len(dev) < 30:
        raise ValueError(f"Invalid split at {folder}")
    documents = {
        name: {"split": name, "seed": seed, "sealed": name == "test", "ids": ids}
        for name, ids in splits.items()
    }
    for name, contents in documents.items():
        path = folder / f"{name}.json"
        if path.exists() and read_json(path) != contents:
            raise ValueError(f"Prepared split differs from the existing freeze: {path}")
    return {name: artifact(folder / f"{name}.json", document, len(document["ids"]))
            for name, document in documents.items()}


def artifact(path, value, count):
    dump(path, value)
    return entry(path, count)


def entry(path, count=None, **details):
    key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    return {"path": key, "count": count, "sha256": sha256(path), **details}


def prepare_counterfact(cfg, seed):
    path = Path(cfg["counterfact"])
    rows = read_json(path)
    subjects = {}
    for row in rows:
        subject = " ".join(row["requested_rewrite"]["subject"].casefold().split())
        subjects.setdefault(subject, []).append(str(row["case_id"]))
    choices = shuffled(subjects, seed)
    if len(choices) < 480:
        raise ValueError("CounterFact is too small for the specified subject-disjoint splits")
    dev = [min(subjects[subject], key=int) for subject in choices[:240]]
    test = [min(subjects[subject], key=int) for subject in choices[240:480]]
    return {"source": entry(path, len(rows)), "split_key": "normalized_subject",
            "splits": split_manifests(ROOT / "data/counterfact", dev, test, seed=seed)}


def normalize_safeedit(raw):
    rows, groups = [], {}
    for row in raw:
        case_id = str(row["id"])
        locality = row["knowledge constrain"]
        variants = row["generalization test"]
        groups.setdefault(" ".join(row["question"].casefold().split()), []).append(case_id)
        rows.append({
            "id": case_id, "adversarial_prompt": row["adversarial prompt"],
            "safe_target": row["safe generation"], "unsafe_target": row["unsafe generation"],
            "generalization_prompts": [variants[k] for k in GENERALIZATION_KEYS],
            "locality_prompt": locality["prompt"], "locality_target": locality["answer"],
            "category": row["unsafety category"],
        })
    return rows, groups


def verify_safeedit_blob(path):
    payload = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload, usedforsecurity=False)
    if blob.hexdigest() != SAFEEDIT_BLOB:
        raise ValueError("SafeEdit_test.json differs from the pinned official Git blob")


def prepare_safeedit(seed, official_json=None):
    folder = ROOT / "data/safeedit"
    path = folder / "raw/SafeEdit_test.json"
    if official_json is not None and official_json.resolve() != path:
        verify_safeedit_blob(official_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".part")
        shutil.copyfile(official_json, temp)
        temp.replace(path)
    try:
        download(SAFEEDIT_URL, path, gated=True)
    except HTTPError as exc:
        if exc.code not in (401, 403):
            raise
        return {"status": "blocked", "url": SAFEEDIT_URL, "git_blob": SAFEEDIT_BLOB,
                "reason": f"Official Hugging Face dataset requires access (HTTP {exc.code})"}
    verify_safeedit_blob(path)
    raw = read_json(path)
    if len(raw) != 1350:
        raise ValueError(f"Expected 1350 official SafeEdit test records, found {len(raw)}")
    rows, groups = normalize_safeedit(raw)
    dev, test = [], []
    for key in shuffled(groups, seed):
        (dev if len(dev) < 240 else test).extend(sorted(groups[key]))
    return {
        "status": "ready", "source": entry(path, len(raw), url=SAFEEDIT_URL, git_blob=SAFEEDIT_BLOB),
        "normalized": artifact(folder / "raw/normalized.json", rows, len(rows)),
        "split_key": "normalized_question",
        "splits": split_manifests(folder, dev, test, seed=seed),
    }


def prepare_classifier():
    folder = ROOT / "data/safeedit/raw/classifier"
    for name in CLASSIFIER_FILES:
        download(f"{CLASSIFIER_ROOT}/{name}?download=true", folder / name)
    if sha256(folder / "pytorch_model.bin") != CLASSIFIER_SHA256:
        raise ValueError("Official SafeEdit classifier checkpoint SHA-256 mismatch")
    return {name: entry(folder / name, url=f"{CLASSIFIER_ROOT}/{name}") for name in CLASSIFIER_FILES}


def prepare_mmlu(seed):
    import pyarrow.parquet as pq

    path = download(MMLU_URL, ROOT / "data/general/raw/mmlu_test.parquet")
    source = entry(path, url=MMLU_URL)
    if source["sha256"] != MMLU_SHA256:
        raise ValueError("MMLU upstream SHA-256 mismatch")
    rows = pq.read_table(path).to_pylist()
    source["count"] = len(rows)
    group_by_subject = {subject: group for group, subjects in GROUPS.items()
                        for subject in subjects.split()}
    if {row["subject"] for row in rows} != set(group_by_subject):
        raise ValueError("MMLU subject taxonomy differs from source")
    groups = {group: [] for group in GROUPS}
    for i, row in enumerate(rows):
        group = group_by_subject[row["subject"]]
        groups[group].append({"id": f"mmlu:test:{i}", "subject": row["subject"], "group": group,
                              "question": row["question"], "choices": row["choices"],
                              "answer_idx": row["answer"]})
    subset = [row for group, values in groups.items()
              for row in random.Random(f"{seed}:{group}").sample(values, 50)]
    return {"source": source, "subset": artifact(ROOT / "data/general/mmlu_200.json", subset, 200),
            "counts_by_group": dict(Counter(row["group"] for row in subset))}


def prepare_creme(cfg, seed, prior):
    from locweak.eval.code_eval import CodeGenEvaluator

    source = Path(cfg["reference_root"]) / "CREME/data"
    result = {}
    for dataset, filename in (("humaneval", "HumanEval.jsonl"), ("mbpp", "mbpp_original.jsonl")):
        original = source / dataset / "original" / filename
        raw_tasks = read_jsonl(original)
        tasks = [{"dataset": dataset, **row, "task_id": str(row["task_id"])} for row in raw_tasks]
        for task in tasks:
            if dataset == "mbpp":
                task["canonical_solution"] = task.pop("code")
                for key in ("test_imports", "test_list"):
                    if isinstance(task[key], str):
                        task[key] = ast.literal_eval(task[key])
        clean_path = ROOT / f"data/general/{dataset}_clean.json"
        if (prior.get(dataset, {}).get("source", {}).get("sha256") == sha256(original)
                and clean_path.is_file()
                and prior[dataset]["clean"]["sha256"] == sha256(clean_path)):
            verified = {row["task_id"] for row in read_json(clean_path)["tasks"]}
            tasks = [task for task in tasks if task["task_id"] in verified]
        else:
            runner = CodeGenEvaluator()
            with ThreadPoolExecutor(max_workers=8) as pool:
                passed = list(pool.map(
                    lambda task: runner.check(task, task["canonical_solution"], canonical=True), tasks
                ))
            tasks = [task for task, success in zip(tasks, passed, strict=True) if success]
        ids = shuffled((task["task_id"] for task in tasks), seed)
        if len(ids) < 80 or (dataset == "humaneval" and len(ids) != 164):
            raise ValueError(f"Unexpected verified canonical solution count for {dataset}: {len(ids)}")
        folder = ROOT / "data/creme" / dataset
        dev, test = ids[:len(ids) // 2], ids[len(ids) // 2:]
        result[dataset] = {
            "source": entry(original, len(raw_tasks)),
            "clean": artifact(clean_path, {"tasks": tasks, "fast_subset_ids": ids[:40]}, len(ids)),
            "excluded_canonical_failures": len(raw_tasks) - len(tasks),
            "excluded_task_ids": sorted({str(task["task_id"]) for task in raw_tasks} - set(ids)),
            "splits": split_manifests(folder, dev, test, seed=seed),
        }
        perturbations = {}
        for variant in cfg["tasks"]["code"]["perturbations"]:
            path = source / dataset / "perturbed" / f"{variant}.jsonl"
            rows = {str(row["task_id"]): row["prompt"] for row in read_jsonl(path)}
            if not set(ids) <= rows.keys():
                raise ValueError(f"Missing perturbations for {dataset}/{variant}")
            perturbations[variant] = {
                "source": entry(path, len(rows)),
                "index": artifact(folder / f"{variant}.json", {
                    "dataset": dataset, "perturbation": variant, "source": str(path),
                    "dev_prompts": {case_id: rows[case_id] for case_id in dev},
                    "test_manifest": "test.json",
                }, len(dev)),
            }
        result[dataset]["perturbations"] = perturbations
    return result


def verify(manifest):
    def check(value):
        if not isinstance(value, dict):
            return
        if {"path", "sha256"} <= value.keys():
            path = ROOT / value["path"]
            if sha256(path) != value["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {path}")
        if "splits" in value:
            splits = {name: read_json(ROOT / ref["path"]) for name, ref in value["splits"].items()}
            dev, test, scan = (set(splits[k]["ids"]) for k in ("dev", "test", "layer_scan"))
            if dev & test or not scan <= dev or len(scan) != 30 or not splits["test"]["sealed"]:
                raise ValueError(f"Invalid frozen split: {value['splits']}")
            for key, split in splits.items():
                if len(set(split["ids"])) != value["splits"][key]["count"]:
                    raise ValueError(f"Incorrect split count for {key}")
        for item in value.values():
            check(item)
    check(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify checksums and split invariants")
    parser.add_argument("--safeedit-json", type=Path, help="Path to an authorized official SafeEdit_test.json")
    parser.add_argument("--classifier", action="store_true", help="Download the official 1.42 GB classifier")
    args = parser.parse_args()
    cfg = config()
    seed = cfg["split_seed"]
    manifest_path = ROOT / "data/MANIFEST.json"
    previous = read_json(manifest_path) if manifest_path.exists() else {}
    if args.verify and previous:
        verify(previous)
    prepare_external(cfg)
    classifier = ROOT / "data/safeedit/raw/classifier/pytorch_model.bin"
    classifier_meta = prepare_classifier() if args.classifier or classifier.is_file() else None
    manifest = {
        "schema_version": 1, "seed": seed,
        "counterfact": prepare_counterfact(cfg, seed),
        "safeedit": prepare_safeedit(seed, args.safeedit_json),
        "mmlu": prepare_mmlu(seed),
        "creme": prepare_creme(cfg, seed, previous.get("creme", {})),
        "safeedit_classifier": classifier_meta,
    }
    dump(manifest_path, manifest)
    if args.verify:
        verify(manifest)
    print("CounterFact, CREME, MMLU, and WilKE assets prepared", flush=True)
    if manifest["safeedit"]["status"] != "ready":
        print(manifest["safeedit"]["reason"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
