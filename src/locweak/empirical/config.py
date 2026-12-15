"""Frozen checkpoint registry, input assets, and editor hyperparameters."""

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..assets import ROOT, read_json
from ..editors.rome_editor import ROMEConfig
from ..model_utils import get_mlp_down_proj_name, get_num_layers
from ..phase4_utils import file_sha, fingerprint
from .alphaedit_editor import AlphaEditConfig

DATA_DIR = ROOT / "data/phase7_empirical"
RESULTS_DIR = ROOT / "results/phase7_empirical"
COUNTERFACT_PATH = Path(
    "/data0/shuhanliu/code/LLM-Guided_Localization/code/LLM_method/pre_experiment/E02/data/counterfact.json"
)
MMLU_CAL_PATH = ROOT / "data/phase4/mmlu_cal_512.json"
MMLU_EVAL_PATH = ROOT / "data/phase4/mmlu_unseen_500.json"


@dataclass(frozen=True)
class ModelSpec:
    path: Path
    depth: int
    output_projection: str
    wilke_ceiling: int


PHASE7_MODELS = MappingProxyType(
    {
        tag: ModelSpec(Path("/data0/shuhanliu/models") / tag, depth, projection, ceiling)
        for tag, depth, projection, ceiling in (
            ("gpt-j-6b", 28, "fc_out", 7),
            ("llama3.1", 32, "down_proj", 16),
            ("qwen3-8B", 36, "down_proj", 18),
        )
    }
)


def checkpoint_identity(path):
    """Pin tokenizer/config contents and the local generation of every weight shard."""
    weights = sorted([*path.glob("*.bin"), *path.glob("*.safetensors")])
    files = sorted([*path.glob("*.json"), *path.glob("*.txt"), *path.glob("*.model")])
    return fingerprint(
        dict(
            assets={p.name: file_sha(p) for p in files if p.is_file()},
            weights=[(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in weights],
        )
    )


def load_model_bf16(model_tag, *, device_map=None):
    spec = PHASE7_MODELS[model_tag]
    tokenizer = AutoTokenizer.from_pretrained(spec.path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16, device_map={"": 0} if device_map is None else device_map)
    impl, reason = "sdpa", None
    try:
        model = AutoModelForCausalLM.from_pretrained(spec.path, attn_implementation=impl, **kwargs)
    except (ValueError, NotImplementedError) as exc:
        if not any(k in str(exc).lower() for k in ("sdpa", "scaled_dot_product", "scaled dot product")):
            raise
        impl, reason = "eager", str(exc)
        model = AutoModelForCausalLM.from_pretrained(spec.path, attn_implementation=impl, **kwargs)
    if (
        get_num_layers(model) != spec.depth
        or get_mlp_down_proj_name(model, 0).split(".")[-1] != spec.output_projection
    ):
        raise ValueError(f"Checkpoint architecture differs from {model_tag} registry")
    return (
        model.eval(),
        tokenizer,
        dict(
            model_tag=model_tag,
            path=str(spec.path),
            dtype="bfloat16",
            attn_implementation=impl,
            fallback_reason=reason,
            checkpoint_identity=checkpoint_identity(spec.path),
        ),
    )


def _override(config, config_json, **fixed):
    values = read_json(config_json) if config_json else {}
    if "context_templates" in values:
        values["context_templates"] = tuple(
            tuple(x) if isinstance(x, list) else x for x in values["context_templates"]
        )
    if any(k in values and values[k] != v for k, v in fixed.items()):
        raise ValueError("Frozen config must use this model's covariance cache")
    return replace(config, **{**values, **fixed})


def rome_config_for(model_tag, cov_dir, config_json=None):
    PHASE7_MODELS[model_tag]
    return _override(
        ROMEConfig(
            mom2_adjustment=True, mom2_ridge=0.01, v_weight_decay=0.5 if model_tag == "gpt-j-6b" else 0.001
        ),
        config_json,
        proxy_mom2_cache=str(cov_dir),
    )


def alphaedit_config_for(model_tag, cov_dir, config_json=None):
    PHASE7_MODELS[model_tag]
    return _override(
        AlphaEditConfig(v_lr=0.5 if model_tag == "gpt-j-6b" else 0.1), config_json, cov_cache_dir=str(cov_dir)
    )
