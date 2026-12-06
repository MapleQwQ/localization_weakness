"""Load development records from frozen manifests."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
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


def _counterfact_from_ids(ids):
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
    ids = dev_ids(folder)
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
