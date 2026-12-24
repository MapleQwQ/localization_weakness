"""Isolated model registry and DeepSeek preflight. CLI actions: cov, smoke."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..assets import ROOT, read_json
from ..empirical.config import RESULTS_DIR, checkpoint_identity, load_model_bf16
from ..phase4_utils import file_sha, freeze

DEEPSEEK = "deepseek-llm-7b-base"
P34_DATA_DIR = ROOT / "data/phase34_pilot"
P34_RESULTS_DIR = ROOT / "results/phase34_pilot"
P34_COV_ROOT = P34_DATA_DIR / "cov_cache"
OPRANK = ROOT / "src/locweak/phase21_oprank/oprank_frozen.py"
SHA = "6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5"


@dataclass(frozen=True)
class PilotModel:
    path: Path
    depth: int
    output_projection: str


PILOT_MODELS = MappingProxyType(
    {
        tag: PilotModel(Path("/data0/shuhanliu/models") / tag, depth, projection)
        for tag, depth, projection in [
            ("gpt-j-6b", 28, "fc_out"),
            ("llama3.1", 32, "down_proj"),
            ("qwen3-8B", 36, "down_proj"),
            (DEEPSEEK, 30, "down_proj"),
        ]
    }
)
EDITORS = ("rome", "alphaedit")
FIXED_LAYERS = MappingProxyType(
    {
        (tag, ed): 5 if ed == "rome" or tag == "gpt-j-6b" else 6
        for tag in PILOT_MODELS
        for ed in EDITORS
    }
)
# External EAMET reference only, for Pilot B analysis.
EAMET_REF_LAYERS = {"rome": (3,), "alphaedit": (3, 4)}


def verify_frozen_oprank():
    if file_sha(OPRANK) != SHA:
        raise ValueError("Frozen OpRank SHA-256 mismatch")
    return SHA


def sync_deepseek_tokens(model, tok):
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (
        100000,
        100001,
        100001,
    ):
        raise ValueError("Unexpected DeepSeek special tokens")
    ids = tok("Paris")["input_ids"]
    if ids[0] != 100000 or ids.count(100000) != 1:
        raise ValueError("Expected a single automatic BOS")
    for config in (model.config, model.generation_config):
        config.bos_token_id = tok.bos_token_id
        config.eos_token_id = tok.eos_token_id
        config.pad_token_id = tok.pad_token_id


def load_pilot_model_bf16(model_tag, *, device_map=None):
    spec = PILOT_MODELS[model_tag]
    if model_tag != DEEPSEEK:
        return load_model_bf16(model_tag, device_map=device_map)
    tok = AutoTokenizer.from_pretrained(
        spec.path, local_files_only=True, padding_side="left"
    )
    kwargs = {
        "local_files_only": True,
        "dtype": torch.bfloat16,
        "device_map": {"": 0} if device_map is None else device_map,
    }
    impl, reason = "sdpa", None
    try:
        model = AutoModelForCausalLM.from_pretrained(
            spec.path, attn_implementation=impl, **kwargs
        )
    except (ValueError, NotImplementedError) as exc:
        if not any(
            s in str(exc).lower()
            for s in ("sdpa", "scaled_dot_product", "scaled dot product")
        ):
            raise
        impl, reason = "eager", str(exc)
        model = AutoModelForCausalLM.from_pretrained(
            spec.path, attn_implementation=impl, **kwargs
        )
    sync_deepseek_tokens(model, tok)
    layers = model.model.layers
    if (
        model.config.num_hidden_layers != 30
        or len(layers) != 30
        or any(
            layer.mlp.down_proj.weight.shape != (4096, 11008)
            or layer.mlp.down_proj.weight.dtype != torch.bfloat16
            for layer in layers
        )
    ):
        raise ValueError("Unexpected DeepSeek architecture or precision")
    return (
        model.eval(),
        tok,
        {
            "model_tag": model_tag,
            "path": str(spec.path),
            "dtype": "bfloat16",
            "attn_implementation": impl,
            "fallback_reason": reason,
            "checkpoint_identity": checkpoint_identity(spec.path),
        },
    )


def cov_dir_for(model_tag):
    PILOT_MODELS[model_tag]
    return (
        P34_COV_ROOT if model_tag == DEEPSEEK else RESULTS_DIR / "cov_cache"
    ) / model_tag


def checked_cov(tag, identity):
    directory = cov_dir_for(tag)
    meta = read_json(directory / "metadata.json")
    if (
        meta["model"] != tag
        or set(meta["layers"]) != {str(i) for i in range(PILOT_MODELS[tag].depth)}
        or meta["ridge"] != 0.01
        or meta["nullspace_threshold"] != 2e-2
    ):
        raise ValueError("Incompatible covariance cache")
    pin = (
        read_json(directory / "deepseek_checkpoint_identity.json")
        if tag == DEEPSEEK
        else meta
    )
    if pin.get("checkpoint_identity") != identity:
        raise ValueError("Checkpoint identity changed")
    return directory


def build_deepseek_cov_and_nullspace(device="cuda:0"):
    from ..empirical import covariance

    model, tok, meta = load_pilot_model_bf16(DEEPSEEK, device_map={"": device})
    directory = cov_dir_for(DEEPSEEK)
    path = directory / "deepseek_checkpoint_identity.json"
    if (directory / "metadata.json").exists() and not path.exists():
        raise ValueError("Refusing to adopt unpinned DeepSeek cache")
    freeze(path, {"checkpoint_identity": meta["checkpoint_identity"]})
    covariance.build_or_load_cov_and_nullspace(
        model,
        tok,
        DEEPSEEK,
        cov_root=P34_COV_ROOT,
        ridge=0.01,
        nullspace_threshold=2e-2,
    )
    return checked_cov(DEEPSEEK, checkpoint_identity(PILOT_MODELS[DEEPSEEK].path))


def smoke_test_deepseek(device="cuda:0"):
    from ..empirical.fast_eval import PreparedMMLUPanel
    from ..model_utils import generate_text
    from ..phase16_eval.datasets import to_edit_request
    from ..types import LocalizationResult
    from .datasets import load_pilot_a_pools
    from .editors import make_editor

    verify_frozen_oprank()
    model, tok, meta = load_pilot_model_bf16(DEEPSEEK, device_map={"": device})
    directory = checked_cov(DEEPSEEK, meta["checkpoint_identity"])
    rows = load_pilot_a_pools()["cf_sealed"]["test"][:3]
    prompts = [r["prompt"] for r in rows]
    if generate_text(model, tok, prompts, 12, use_cache=True) != [
        generate_text(model, tok, [p], 12, use_cache=True)[0] for p in prompts
    ]:
        raise AssertionError("Greedy decoding parity failed")
    panel = PreparedMMLUPanel(model, tok)
    baseline = panel.predictions(model)
    n = len(panel.base_correct_indices)
    if not n or panel.evaluate_kr(model) != (1.0, n, n):
        raise AssertionError("Invalid MMLU baseline")
    report = {"n_mmlu_base_correct": n}
    for ed in EDITORS:
        layer = FIXED_LAYERS[DEEPSEEK, ed]
        panel.prepare_layer(model, layer)
        if panel.predictions(model, edited_layer=layer) != baseline:
            raise AssertionError("MMLU cache parity failed")
        editor = make_editor(DEEPSEEK, ed, directory)
        weight = model.model.layers[layer].mlp.down_proj.weight
        before = weight.detach().clone()
        with editor.edit(
            model,
            tok,
            to_edit_request(rows[0]),
            LocalizationResult(ed, (layer,)),
            allow_zero=True,
            device_snapshot=True,
        ) as edit:
            pass
        if (
            not edit.weight_restored
            or not torch.equal(before.view(torch.int16), weight.view(torch.int16))
            or not math.isfinite(edit.delta_l2)
        ):
            raise AssertionError(ed)
        report[ed] = edit.delta_l2
    verify_frozen_oprank()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cov", "smoke"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(
        (
            smoke_test_deepseek
            if args.action == "smoke"
            else build_deepseek_cov_and_nullspace
        )(args.device)
    )
