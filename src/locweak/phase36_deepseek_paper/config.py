"""Frozen inputs, common loaders and restartable Phase 36 journals."""

import argparse
import fcntl
import json
import os
from contextlib import contextmanager

from ..assets import ROOT, read_json
from ..empirical import config as empirical
from ..empirical.fast_eval import PreparedMMLUPanel
from ..model_utils import get_mlp_down_proj_name
from ..phase4_utils import file_sha, fingerprint, lock
from ..phase4_utils import save as save_json
from ..phase16_eval.r_rome_upstream import RROMEUpstreamEditor
from ..phase16_eval.run_cal import _make_editor
from ..phase34_pilot.editors import pilot_rome_config
from ..phase35_deepseek import config as ds

DEEP = ds.MODEL
MODELS = (DEEP, "llama3.1", "qwen3-8B")
DEPTHS = dict(zip(MODELS, (30, 32, 36)))
MMLU = dict(zip(MODELS, (204, 349, 376)))
FIXED_LAYERS = {"rome": 5, "alphaedit": 6, "r_rome": 5}
PRIMARY = ds.EDITORS
DATA = ROOT / "data/phase36_deepseek_paper"
OUT = ROOT / "results/phase36_deepseek_paper"
EMP = OUT / "emp50"
REPLAY = OUT / "eval_replay"
DIAG = OUT / "diagnostics"
EFF = OUT / "efficiency"
MANIFEST = DATA / "emp50_manifest.json"
SPLITS = empirical.DATA_DIR / "splits.json"
OPRANK = ROOT / "src/locweak/phase21_oprank/oprank_frozen.py"
PINS = {
    OPRANK: "6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5",
    ds.BANK_MANIFEST: "f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715",
    SPLITS: "817dfc578327d31d02d793c72abb184ea388411df1859b57646bc104f37e42d1",
    ds.MANIFEST: "f2aaeb75c4f83cbc70cf4bf095a43458880af7287fdfca3434d67add20791a16",
}


def verify_frozen():
    for path, digest in PINS.items():
        if file_sha(path) != digest:
            raise ValueError(f"Frozen asset changed: {path}")
    return {str(p.relative_to(ROOT)): h for p, h in PINS.items()}


def load_model(tag, device):
    verify_frozen()
    if tag == DEEP:
        return ds.load_model(device)
    model, tok, meta = empirical.load_model_bf16(tag, device_map={"": device})
    if meta != read_json(empirical.DATA_DIR / "split_audit.json")["base_models"][tag]:
        raise ValueError("Historical model identity mismatch")
    return model, tok


def cov_dir(tag):
    return (
        ds.DEEPSEEK_COV_DIR
        if tag == DEEP
        else empirical.RESULTS_DIR / "cov_cache" / tag
    )


def make_editors(tag):
    if tag != DEEP:
        return {ed: _make_editor(tag, ed) for ed in FIXED_LAYERS}
    return {
        **ds.make_editors(),
        "r_rome": RROMEUpstreamEditor(pilot_rome_config(tag, cov_dir(tag))),
    }


def panel_for(tag, model, tok):
    panel = PreparedMMLUPanel(model, tok, batch_size=64)
    if len(panel.base_correct_indices) != MMLU[tag]:
        raise ValueError("Changed base-correct MMLU-500")
    return panel


def weight(model, layer):
    return model.get_submodule(get_mlp_down_proj_name(model, layer)).weight.detach()


def parser(models=True):
    p = argparse.ArgumentParser()
    if models:
        p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    return p


def load_emp50():
    pins = verify_frozen()
    panel = read_json(MANIFEST)
    h = panel.pop("manifest_hash")
    if fingerprint(panel) != h or panel["provenance"]["frozen"] != pins:
        raise ValueError("Changed EMP50 manifest")
    return dict(**panel, manifest_hash=h)


def selected(panel, tag):
    return [
        r
        for r in panel["empirical"]
        if tag == DEEP or r["id"] in panel["replacement_ids"]
    ]


def append_jsonl(path, row):
    """Called under the journal's writer lock."""
    with path.open("ab") as f:
        f.write((json.dumps(row, allow_nan=False) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())


def records(path):
    # A crash before the newline never commits a record.
    with path.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield json.loads(line)


def collect(directory, stem, identity):
    seen = {}
    for path in sorted(directory.glob(stem + "_s*of*.jsonl")):
        for r in records(path):
            key = r["job_key"]
            if r["manifest_hash"] != identity or key in seen:
                raise ValueError(f"Stale or duplicate {path}/{key}")
            seen[key] = r
    return seen


@contextmanager
def journal(directory, stem, identity, args, *, single=False):
    """Share a shard layout while live. Allow re-sharding between launches."""
    i, n = args.shard_idx, args.num_shards
    ds.check_shard(i, n)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (stem + (".jsonl" if single else f"_s{i}of{n}.jsonl"))
    with (
        lock(path.with_suffix(".writer.lock")),
        (directory / f"{stem}.lease").open("a+") as lease,
    ):
        with lock(directory / f"{stem}.layout.lock"):
            lease.seek(0)
            if lease.read() != str(n):
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lease.truncate(0)
                lease.write(str(n))
                lease.flush()
            fcntl.flock(lease, fcntl.LOCK_SH)
        if path.exists():
            with path.open("rb+") as f:
                data = f.read()
                if not data.endswith(b"\n"):
                    f.truncate(data.rfind(b"\n") + 1)
        if single:
            seen = {}
            for r in records(path) if path.exists() else ():
                if r["manifest_hash"] != identity or r["job_key"] in seen:
                    raise ValueError(f"Invalid screen {path}")
                seen[r["job_key"]] = r
        else:
            seen = collect(directory, stem, identity)

        def commit(key, **values):
            if key in seen:
                raise ValueError(f"Duplicate {key}")
            row = dict(job_key=key, manifest_hash=identity, **values)
            append_jsonl(path, row)
            seen[key] = row

        yield seen, commit


def publish(path, data):
    with lock(path.with_suffix(".lock")):
        save_json(path, data)
