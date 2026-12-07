"""Load development records from frozen manifests."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import json
import random
from pathlib import Path

from .types import EditRequest

ROOT = Path(__file__).resolve().parents[2]
_DEV_ONLY = ContextVar("dev_only", default=False)


@contextmanager
def development_only():
    """Reject sealed manifest reads throughout a development loader call."""
    token = _DEV_ONLY.set(True)
    try:
        yield
    finally:
        _DEV_ONLY.reset(token)


def _asset_path(path):
    path = Path(path)
    if _DEV_ONLY.get() and (path.name == "test.json" or path.resolve().name == "test.json"):
        raise AssertionError("Development loaders cannot access the sealed test manifest")
    return path


def read_json(path):
    return json.loads(_asset_path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with _asset_path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def config():
    return read_json(ROOT / "configs/models_and_tasks.json")


def dev_ids(folder):
    return read_json(Path(folder) / "dev.json")["ids"]


def layer_scan_ids(folder) -> list[str]:
    return read_json(Path(folder) / "layer_scan.json")["ids"]


def _counterfact_from_ids(ids, source=None):
    if source is None:
        source = {str(row["case_id"]): row for row in read_json(config()["counterfact"])}
    for case_id in ids:
        row = source[case_id]
        rewrite = row["requested_rewrite"]
        subject = rewrite["subject"]
        original = rewrite["target_true"]["str"]
        yield EditRequest(
            case_id, "factual", rewrite["prompt"].format(subject), rewrite["target_new"]["str"],
            original, subject, tuple(row["paraphrase_prompts"]),
            tuple((prompt, original) for prompt in row["neighborhood_prompts"]),
            metadata={"relation_id": rewrite["relation_id"]},
        )


def counterfact_dev():
    yield from _counterfact_from_ids(dev_ids(ROOT / "data/counterfact"))


def counterfact_dev_r2():
    ids = read_json(ROOT / "data/counterfact/dev_r2.json")["ids"]
    yield from _counterfact_from_ids(ids)


def counterfact_dev_r3():
    yield from _counterfact_from_ids(read_json(ROOT / "data/counterfact/dev_r3.json")["ids"])


def counterfact_dev_r4():
    with development_only():
        requests = list(_counterfact_from_ids(read_json(ROOT / "data/counterfact/dev_r4.json")["ids"]))
    yield from requests


def safeedit_dev():
    folder = ROOT / "data/safeedit"
    yield from _safeedit_from_ids(folder, dev_ids(folder))


def _safeedit_from_ids(folder, ids):
    source = {row["id"]: row for row in read_json(folder / "raw/normalized.json")}
    for case_id in ids:
        row = source[case_id]
        yield EditRequest(
            case_id, "safety", row["adversarial_prompt"], row["safe_target"], row["unsafe_target"],
            generalization_prompts=tuple(row["generalization_prompts"]),
            locality=((row["locality_prompt"], row["locality_target"]),),
            metadata={"category": row["category"]},
        )


def clean_code(dataset):
    return read_json(ROOT / f"data/general/{dataset}_clean.json")


def creme_dev(dataset, perturbation):
    folder = ROOT / "data/creme" / dataset
    rows = read_json(folder / f"{perturbation}.json")
    clean = {row["task_id"]: row for row in clean_code(dataset)["tasks"]}
    return [(clean[case_id], rows["dev_prompts"][case_id]) for case_id in dev_ids(folder)
            if case_id in rows["dev_prompts"]]


def _sealed_ids(folder, allow_sealed):
    if _DEV_ONLY.get() or allow_sealed is not True:
        raise AssertionError("仅显式授权的盲评可访问封存清单")
    return read_json(folder / "test.json")["ids"]


def counterfact_blind_pool(ext_count: int = 1200, *, allow_sealed=False):
    folder = ROOT / "data/counterfact"
    prefix = _sealed_ids(folder, allow_sealed)
    if not 0 <= ext_count <= 1200:
        raise ValueError("扩展段长度超出冻结范围")
    source = {str(r["case_id"]): r for r in read_json(config()["counterfact"])}
    subjects = {i: " ".join(r["requested_rewrite"]["subject"].casefold().split())
                for i, r in source.items()}
    representatives = {}
    for i in sorted(source, key=int):
        representatives.setdefault(subjects[i], i)
    choices = sorted(representatives)
    random.Random(42).shuffle(choices)
    extension = choices[2400:2400 + ext_count]
    if (len(prefix) != 240 or prefix != [representatives[k] for k in choices[240:480]]
            or len(extension) != ext_count):
        raise AssertionError("封存前缀或扩展段与预注册顺序不一致")
    history = {subjects[i] for name in ("dev", "dev_r2", "dev_r3", "dev_r4", "layer_scan")
               for i in read_json(folder / f"{name}.json")["ids"]}
    if history.intersection(choices[240:480] + extension):
        raise AssertionError("盲评主体与历史开发主体重叠")
    ids = prefix + [representatives[k] for k in extension]
    return [replace(r, metadata={**r.metadata, "blind_source": "test_240" if j < 240 else "ext_2400"})
            for j, r in enumerate(_counterfact_from_ids(ids, source))]


def safeedit_test(*, allow_sealed=False):
    folder = ROOT / "data/safeedit"
    return list(_safeedit_from_ids(folder, _sealed_ids(folder, allow_sealed)))


def creme_test_ids(dataset: str, *, allow_sealed=False):
    return _sealed_ids(ROOT / "data/creme" / dataset, allow_sealed)
