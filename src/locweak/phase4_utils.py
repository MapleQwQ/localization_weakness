"""Phase 4 identity, crash-safe storage, capability panels and covariance factors."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata

import numpy as np
import torch

from .assets import ROOT, read_json
from .eval import CodeGenEvaluator, MMLUEvaluator
from .model_utils import device_of, generate_tokens, get_mlp_down_proj_name, get_num_layers, tokenize

DATA = ROOT / "data/phase4"
RESULTS = ROOT / "results/phase4"
MANIFEST_SHA256 = "5ff39231696c01d2c0036e2c0a02e83dd52e461bc6f5e5c196af37c21a8c5977"
REVISIONS = {"llama3.1": "0e9e39f249a16976918f6564b8830bc894c89659",
             "qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
             "qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
             "gpt2-xl": "15ea56dee5df4983c59b2538573817e1667135e2"}


def norm_text(value):
    text = unicodedata.normalize("NFKC", value).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode()).hexdigest()


def hash_order(value):
    return fingerprint([42, value])


def file_sha(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save(path, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda f: f.write(data))


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def freeze(path, value):
    lock_path = RESULTS/"locks"/(path.name+".lock") if path.parent == DATA else path.with_suffix(".lock")
    with lock(lock_path):
        if path.exists():
            if fingerprint(read_json(path)) != fingerprint(value):
                raise ValueError(f"Frozen record changed: {path}")
        else:
            save(path, value)


def checked_asset(name):
    path = DATA / name
    manifest = DATA / "MANIFEST_PHASE4.json"
    if file_sha(manifest) != MANIFEST_SHA256:
        raise ValueError("Phase 4 manifest differs from the protocol freeze")
    expected = read_json(manifest)["files"][name]
    if file_sha(path) != expected:
        raise ValueError(f"Asset digest mismatch: {name}")
    return read_json(path)


class EndpointCache:
    """Lock through lookup, calculation and durable append. A newline commits a row."""
    def __init__(self, path):
        self.path = Path(path)

    def get_or_compute(self, model_id, case_id, editor_config, layer, panel_id, compute):
        key = [model_id, case_id, fingerprint(editor_config), layer, fingerprint(panel_id)]
        with lock(self.path.with_suffix(".lock")), self.path.open("a+b") as f:
            f.seek(0)
            for line in iter(f.readline, b""):
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                row = json.loads(line)
                if row["key"] == key:
                    return row["endpoint"]
            value = compute()
            line = json.dumps(dict(key=key, endpoint=value), allow_nan=False).encode() + b"\n"
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
            return value


class ParallelCodeEvaluator(CodeGenEvaluator):
    """Greedy left-padded batches. Concurrent workers each launch the historical sandbox."""
    def evaluate(self, model, tokenizer, tasks=None, *, prompts=None):
        tasks = self.tasks if tasks is None else tuple(tasks)
        texts = [self.prompt(t, p) for t, p in zip(tasks, prompts if prompts is not None
                                                   else [None] * len(tasks), strict=True)]
        work = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i in range(0, len(tasks), self.batch_size):
                inputs = tokenize(tokenizer, model, texts[i:i+self.batch_size],
                                  padding=True, padding_side="left")
                ids = generate_tokens(model, tokenizer, inputs, self.max_new_tokens)
                for task, output in zip(tasks[i:i+self.batch_size],
                                        tokenizer.batch_decode(ids, skip_special_tokens=True), strict=True):
                    work.append((task["task_id"], output, pool.submit(self.check, task, output)))
            return [dict(id=i, output=o, correct=f.result()) for i, o, f in work]


def unseen_evaluators():
    return (MMLUEvaluator(checked_asset("mmlu_unseen_500.json"), batch_size=16),
            ParallelCodeEvaluator(checked_asset("mbpp_unseen_64.json"), batch_size=8, max_new_tokens=192))


def masked_gram(x, mask):
    real = x.detach()[mask == 1].float()
    return real.T @ real, real.shape[0]


@torch.no_grad()
def build_or_load_proxy_mom2(model, tokenizer, model_tag):
    rows = checked_asset("mmlu_cal_512.json")
    directory = RESULTS / "mom2_cache" / model_tag
    meta_path = directory / "metadata.json"
    ident = dict(model_fingerprint=fingerprint([checked_asset("source_pins.json")["models"][model_tag],
                                               model.config.to_dict(), str(model.dtype)]),
                 corpus_sha256=file_sha(DATA / "mmlu_cal_512.json"), ridge=0.01,
                 implementation="masked-fp32-cholesky-v1", batch_size=16, max_length=256)
    prompts = [r["question"] + " " + " ".join(r["choices"]) for r in rows]
    device = device_of(model)
    with lock(directory / ".builder.lock"):
        meta = read_json(meta_path) if meta_path.exists() else dict(**ident, layers={})
        if any(meta[k] != v for k, v in ident.items()):
            raise ValueError("Incompatible proxy_mom2 cache")
        missing = []
        for layer in range(get_num_layers(model)):
            if str(layer) not in meta["layers"]:
                missing.append(layer)
            elif file_sha(directory / f"layer_{layer}.pt") != meta["layers"][str(layer)]["sha256"]:
                raise ValueError(f"Damaged factor at layer {layer}")
        # Four accumulators bound peak memory while sharing forwards across layers.
        for start in range(0, len(missing), 4):
            sums, counts = {}, {}
            with ExitStack() as stack:
                precision = torch.get_float32_matmul_precision()
                stack.callback(torch.set_float32_matmul_precision, precision)
                torch.set_float32_matmul_precision("highest")
                for layer in missing[start:start+4]:
                    module = model.get_submodule(get_mlp_down_proj_name(model, layer))
                    size = module.in_features
                    sums[layer] = torch.zeros(size, size, device=device, dtype=torch.float32)
                    counts[layer] = 0

                    def collect(module, args, layer=layer):
                        gram, n = masked_gram(args[0], inputs.attention_mask)
                        sums[layer].add_(gram)
                        counts[layer] += n

                    stack.callback(module.register_forward_pre_hook(collect).remove)
                for i in range(0, len(rows), 16):
                    inputs = tokenize(tokenizer, model, prompts[i:i+16], padding=True,
                                      padding_side="right", max_length=256)
                    model(**inputs, use_cache=False, logits_to_keep=1)
                for layer, total in sums.items():
                    path = directory / f"layer_{layer}.pt"
                    total.div_(counts[layer]).diagonal().add_(0.01)
                    factor = torch.linalg.cholesky(total)
                    key = torch.randn(total.shape[0], 1, device=device,
                                      generator=torch.Generator(device=device).manual_seed(42))
                    u = torch.cholesky_solve(key, factor)
                    residual = ((total @ u - key).norm() / key.norm()).item()
                    if not np.isfinite(residual) or residual > 1e-3:
                        total64 = total.double()
                        factor = torch.linalg.cholesky(total64)
                        key64 = key.double()
                        u64 = torch.cholesky_solve(key64, factor)
                        residual = ((total64 @ u64 - key64).norm() / key64.norm()).item()
                        del total64, key64, u64
                    if not np.isfinite(residual) or residual > 1e-3:
                        raise ValueError(f"Covariance solve residual {residual} at layer {layer}")
                    atomic_write(path, lambda stream: torch.save(factor.cpu(), stream))
                    meta["layers"][str(layer)] = dict(num_real_tokens=counts[layer], residual=residual,
                                                      factor_dtype=str(factor.dtype), sha256=file_sha(path))
                    save(meta_path, meta)
    return directory


def interval(values):
    values = np.array([v for v in values if v is not None], dtype=float)
    if not len(values):
        return dict(n=0, mean=None, ci95=None)
    draws = np.random.default_rng(42).choice(values, (10000, len(values))).mean(axis=1)
    return dict(n=len(values), mean=float(values.mean()), ci95=np.quantile(draws, [.025, .975]).tolist())


def model_files(tag):
    directory = Path("/data0/shuhanliu/models") / tag
    return sorted([*directory.glob("*.safetensors"), *directory.glob("*.json"),
                   *(p for p in [directory/"merges.txt", directory/"vocab.txt"] if p.is_file())])


def archive_files():
    p1, p3 = ROOT/"results/phase1", ROOT/"results/phase3_blind"
    paths = [ROOT/"data/general/mmlu_200.json", ROOT/"data/general/humaneval_clean.json",
             ROOT/"data/safeedit/raw/classifier/pytorch_model.bin", p3/"factual_paired_40.json"]
    for model in ("llama3.1", "qwen3-8B"):
        feasibility = ROOT/"results/phase2_feasibility"/f"factual_{model}"
        paths.extend(feasibility/f for f in ("baseline.json", "edits.jsonl"))
        for task in ("factual", "safety"):
            group = f"{task}_{model}"
            paths.extend(p1/"controlled"/group/f for f in ("baseline.json", "layer_cache.jsonl", "locators.jsonl"))
            paths.extend(p3/group/f for f in ("baseline.json", "edits.jsonl", "blind_result.json", "locations.jsonl"))
            if model == "llama3.1":
                paths.extend(p1/"layer_scan"/group/f for f in ("baseline.json", "layer_profiles.jsonl"))
    return paths


def verify_archive(path, pins):
    if file_sha(path) != pins["archive"][str(path.relative_to(ROOT))]:
        raise ValueError(f"Historical source changed: {path}")
