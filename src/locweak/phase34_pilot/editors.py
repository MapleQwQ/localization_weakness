"""Frozen empirical editor settings, including the new Llama-style model."""

from ..editors.rome_editor import ROMEConfig, ROMEEditor
from ..empirical.alphaedit_editor import AlphaEditConfig, SingleLayerAlphaEditEditor
from .registry import PILOT_MODELS


def pilot_rome_config(model_tag, cov_dir):
    PILOT_MODELS[model_tag]
    return ROMEConfig(
        mom2_adjustment=True,
        mom2_ridge=0.01,
        v_weight_decay=0.5 if model_tag == "gpt-j-6b" else 0.001,
        proxy_mom2_cache=str(cov_dir),
    )


def pilot_alphaedit_config(model_tag, cov_dir):
    PILOT_MODELS[model_tag]
    return AlphaEditConfig(
        v_lr=0.5 if model_tag == "gpt-j-6b" else 0.1, cov_cache_dir=str(cov_dir)
    )


def make_editor(model_tag, editor_name, cov_dir):
    if editor_name == "rome":
        return ROMEEditor(pilot_rome_config(model_tag, cov_dir))
    if editor_name == "alphaedit":
        return SingleLayerAlphaEditEditor(pilot_alphaedit_config(model_tag, cov_dir))
    raise ValueError(editor_name)
