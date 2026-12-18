"""Single-visible-GPU pilot. Run probes once, then run one process per cell."""
import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..empirical.config import PHASE7_MODELS, checkpoint_identity, load_model_bf16
from . import data, probes, replay, trajectory as tr
from .selectors import summarize

AUX = Path("/data0/shuhanliu/models/llama3")
VERSION = 1


def wait_for_gpu_free(min_free_gib=35.0, timeout_s=180):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one assigned GPU")
    _ = torch.empty(1, device="cuda:0")
    del _
    end = monotonic() + timeout_s
    while True:
        free = torch.cuda.mem_get_info(0)[0] / 2**30
        if free >= min_free_gib:
            return free
        if monotonic() >= end:
            raise TimeoutError(f"Only {free:.2f} GiB free, need {min_free_gib:.2f} GiB")
        sleep(min(1, max(0, end - monotonic())))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _target(tag):
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    wait_for_gpu_free()
    model, tok, meta = load_model_bf16(tag)
    for editor in data.EDITORS:
        expected = data.identity(tag, editor)["model"]
        for key in ("checkpoint_identity", "dtype", "attn_implementation"):
            if meta[key] != expected[key]:
                raise ValueError(f"Drift from frozen {tag} {key}")
    return model, tok


def _generate(aux, inputs):
    if aux.resolve() in {spec.path.resolve() for spec in PHASE7_MODELS.values()}:
        raise ValueError("Auxiliary checkpoint cannot be a target")
    if not (aux / "config.json").is_file() or not any(
            p.is_file() for pat in ("*.safetensors", "*.bin") for p in aux.glob(pat)):
        raise FileNotFoundError(f"Missing local auxiliary config or weights in {aux}")
    wait_for_gpu_free()
    tokenizers = [AutoTokenizer.from_pretrained(s.path, local_files_only=True)
                  for s in PHASE7_MODELS.values()]
    tok = AutoTokenizer.from_pretrained(aux, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        aux, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0})
    generator = probes.ProbeGenerator(probes.Auxiliary(model, tok), tokenizers)
    return [generator.generate(prompt, subject) for prompt, subject in inputs]


def build_bank(aux):
    """Publish a target-free freeze before any behavioral scoring."""
    path = data.BANK
    if path.exists():
        if load_bank(path)["identity"]["aux"] != str(aux.resolve()):
            raise ValueError("Existing bank was frozen with another auxiliary checkpoint")
        return
    frozen = path.with_name("pilot20_frozen.json")
    signature = dict(version=VERSION, aux=str(aux.resolve()), checkpoint=checkpoint_identity(aux),
                     manifest=data.MANIFEST_SHA)
    if frozen.exists():
        bank = json.loads(frozen.read_text())
        if bank["identity"] != signature or digest(bank["records"]) != bank["freeze_sha"]:
            raise ValueError("Frozen generation identity mismatch")
    else:
        inputs = [(r["prompt"], r["subject"]) for r in data.pilot().values()]
        generated = _generate(aux, inputs)
        bank = dict(identity=signature, records=dict(zip(data.PILOT_20_IDS, generated, strict=True)))
        bank["freeze_sha"] = digest(bank["records"])
        atomic(frozen, json.dumps(bank, allow_nan=False))
    bank["backbones"] = {}
    for tag in PHASE7_MODELS:
        model, tok = _target(tag)
        bank["backbones"][tag] = {
            i: probes.score_contrasts(model, tok, bank["records"][i], r["target"])
            for i, r in data.pilot().items()}
        del model, tok
    atomic(path, json.dumps(bank, allow_nan=False))


def load_bank(path):
    bank = json.loads(path.read_text())
    if (bank["identity"]["version"] != VERSION or bank["identity"]["manifest"] != data.MANIFEST_SHA
            or digest(bank["records"]) != bank["freeze_sha"]
            or set(bank["records"]) != set(data.PILOT_20_IDS)
            or set(bank["backbones"]) != set(PHASE7_MODELS)
            or any(set(v) != set(data.PILOT_20_IDS) for v in bank["backbones"].values())):
        raise ValueError("Incomplete or changed pilot bank")
    return bank


def physics(item):
    vectors = {"-g0": -item["g0"]}
    vectors.update({k: v for k, v in item.items() if k.startswith("delta_")})
    norms = {k: v.norm().item() for k, v in vectors.items()}
    cosines, ratios = {}, {}
    for a, b in combinations(vectors, 2):
        product = norms[a] * norms[b]
        cosines[f"{a}/{b}"] = (vectors[a] @ vectors[b]).item() / product if product else None
        ratios[f"{a}/{b}"] = norms[a] / norms[b] if norms[b] else None
    return dict(cosines=cosines, norm_ratios=ratios, norms=norms, stopped_step=item["stopped_step"],
                diagnostics=item["diagnostics"])


def run_case(model, tokenizer, request, editor, hp, rank, stride, probes_for_case, *, audit=False):
    """No evaluator metadata is needed to produce a selection record."""
    times, audits = {}, {}

    def timed(name, fn, *args, **kwargs):
        start = tr.clock(model)
        value = fn(*args, **kwargs)
        times[name] = times.get(name, 0) + tr.clock(model) - start
        return value

    kinds = ["edit", *(q["kind"] for q in probes_for_case)]
    subjects = [request.subject, *(q["subject"] for q in probes_for_case)]
    pairs = [(request.prompt, request.target)] + [
        (q["prompt"], q.get("y_base", request.target)) for q in probes_for_case]
    batch = replay.ProbeBatch(model, tokenizer, pairs)
    base = timed("base", batch.score, model)
    args = model, tokenizer, request
    cache = timed("w0_cache", tr.w0_cache, *args, editor, hp)
    duals = {l: timed("dual", tr.extract_editor_dual, *args, l, editor, hp, cache) for l in sorted(rank)}
    first = timed("allL_m1", tr.extract_all_layer_first_step, *args, editor, hp, cache, duals=duals)
    candidates = set(rank[:4]) | set(stride)
    trajectories = dict(first)
    for l in sorted(candidates):
        trajectories[l] = tr.run_trajectory_checkpoints(
            *args, l, editor, hp, cache, run_to_terminal=l in rank[:4])
    if audit:
        for l in rank[:2]:
            error = replay.verify_replay_matches_weight_edit(
                model, tokenizer, l, duals[l], trajectories[l]["delta_final"], batch)
            audits[str(l)] = error
            print(f"{request.id} layer {l} max absolute token margin error {error}", flush=True)
    vectors = {l: {k[6:]: d for k, d in t.items() if k.startswith("delta_")}
               for l, t in trajectories.items()}
    linear = timed("first_order_allL", replay.eval_first_order_linear, model, tokenizer,
                   batch, duals, vectors, base=base)
    shortlist = sorted(rank, key=lambda l: (-summarize(kinds, linear[l]["1"], base)["H"], l))[:2]
    layers = {}
    for l, steps in vectors.items():
        item = layers[str(l)] = dict(physics=physics(trajectories[l]), scores={}, causal={},
                                    replay_s={})
        for step, d in steps.items():
            scores = item["scores"][step] = {"Linear": linear[l][step]}
            if l not in candidates and l not in shortlist:
                continue
            start = tr.clock(model)
            if step == "final" and l in rank[:2]:
                boundary = []
                item["causal"] = replay.eval_causal_decomposition(
                    model, tokenizer, l, duals[l], d, batch, subjects,
                    on_all_token=lambda: boundary.append(tr.clock(model)))
                scores["Nonlinear"] = item["causal"]["all_token"]
                elapsed = boundary[0] - start
                times["decomposition"] = times.get("decomposition", 0) + tr.clock(model) - boundary[0]
            else:
                scores["Nonlinear"] = replay.eval_nonlinear_replay(model, tokenizer, l, duals[l], d, batch)
                elapsed = tr.clock(model) - start
            item["replay_s"][step] = elapsed
            times["nonlinear_replay"] = times.get("nonlinear_replay", 0) + elapsed
        for step, diag in item["physics"]["diagnostics"].items():
            if l in candidates:
                label = "opt_final" if step == "final" else f"opt_m{step}"
                times[label] = times.get(label, 0) + diag["opt_time_s"]
    return dict(case_id=request.id, kinds=kinds, base=base, shortlist=shortlist,
                layers=layers, timing=times, audits=audits)


def load_records(path, model, editor, bank_sha):
    records = {}
    for row in data.jsonl([path]):
        i = row["case_id"]
        if (i not in data.PILOT_20_IDS or i in records or
                (row["model"], row["editor"], row["bank_sha"], row["version"]) !=
                (model, editor, bank_sha, VERSION)):
            raise ValueError(f"Invalid resume record {path} {i}")
        records[i] = row
    return records


def run_cell(tag, editor, path):
    bank = load_bank(data.BANK)
    sha = digest(bank)
    records = load_records(path, tag, editor, sha) if path.exists() else {}
    if len(records) == len(data.PILOT_20_IDS):
        return
    rank, stride = data.calibration(tag, editor)
    hp = data.load_hparams(tag, editor)
    model, tok = _target(tag)
    for i, r in data.pilot().items():
        if i in records:
            continue
        request = SimpleNamespace(**{k: r[k] for k in ("id", "prompt", "subject", "target")})
        queries = bank["records"][i]["positives"] + bank["backbones"][tag][i]["kept"]
        result = run_case(model, tok, request, editor, hp, rank, stride, queries,
                          audit=i in data.PILOT_20_IDS[:2])
        records[i] = dict(result, model=tag, editor=editor, bank_sha=sha, version=VERSION)
        atomic(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in records.values()))
        print(f"{tag} {editor} completed {i}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("probes", "run"), required=True)
    parser.add_argument("--aux-model", type=Path, default=AUX)
    parser.add_argument("--model", choices=PHASE7_MODELS)
    parser.add_argument("--editor", choices=data.EDITORS)
    args = parser.parse_args(argv)
    if args.stage == "probes":
        with writer(data.BANK):
            build_bank(args.aux_model)
    else:
        if not args.model or not args.editor:
            parser.error("--stage run requires --model and --editor")
        path = data.OUT / "pilot" / f"{args.model}_{args.editor}.jsonl"
        with writer(path):
            run_cell(args.model, args.editor, path)


if __name__ == "__main__":
    main()
