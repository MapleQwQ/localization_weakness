"""Model structure, token alignment, and device accounting."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import torch
from transformers.pytorch_utils import Conv1D

from .types import CostRecord


def layers_name(model) -> str:
    if hasattr(getattr(model, "model", None), "layers"):
        return "model.layers"
    if hasattr(getattr(model, "transformer", None), "h"):
        return "transformer.h"
    raise ValueError(f"Unsupported architecture: {type(model).__name__}")


def get_num_layers(model) -> int:
    return len(model.get_submodule(layers_name(model)))


def get_layer_name(model, layer: int) -> str:
    if not 0 <= layer < get_num_layers(model):
        raise IndexError(f"Layer {layer} is outside model depth")
    return f"{layers_name(model)}.{layer}"


def get_layer_module(model, layer: int):
    return model.get_submodule(get_layer_name(model, layer))


def get_mlp_down_proj_name(model, layer: int) -> str:
    name = get_layer_name(model, layer)
    mlp = getattr(get_layer_module(model, layer), "mlp", None)
    for proj in ("down_proj", "fc_out", "c_proj"):
        if hasattr(mlp, proj):
            return f"{name}.mlp.{proj}"
    raise ValueError(f"Unsupported MLP output projection at {name}")


def is_conv1d_weight(module) -> bool:
    return isinstance(module, Conv1D)


def device_of(model) -> torch.device:
    return model.get_input_embeddings().weight.device


def gpu_memory_guard(min_free_gib=30) -> int:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    free, _ = torch.cuda.mem_get_info(0)
    if free < min_free_gib * 1024**3:
        raise RuntimeError(f"GPU free VRAM {free / 1024**3:.2f} GiB is below {min_free_gib} GiB")
    return free


_active_costs = ContextVar("active_costs", default=())


@contextmanager
def measure_cost(model):
    cost = CostRecord()
    device = device_of(model)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        # 内层编辑会重置峰值，先为所有外层计时区间记下上一段峰值。
        for parent_device, parent in _active_costs.get():
            if device == parent_device:
                parent.peak_vram_bytes = max(parent.peak_vram_bytes, torch.cuda.max_memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
        token = _active_costs.set((*_active_costs.get(), (device, cost)))

    def count_forward(*_):
        cost.forward_passes += 1

    hook = model.register_forward_pre_hook(count_forward)
    started = perf_counter()
    try:
        yield cost
    finally:
        hook.remove()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            cost.peak_vram_bytes = max(cost.peak_vram_bytes, torch.cuda.max_memory_allocated(device))
            _active_costs.reset(token)
        cost.time_s = perf_counter() - started


def tokenize(tokenizer, model, texts, **kwargs):
    options = {"truncation": True, "max_length": 2048, "return_token_type_ids": False}
    options.update(kwargs)
    return tokenizer(texts, return_tensors="pt", **options).to(device_of(model))


def subject_tokens(tokenizer, prompt: str, subject: str) -> tuple[int, ...]:
    if not subject:
        raise ValueError("Subject-token localization requires a nonempty subject")
    start = prompt.rfind(subject)
    if start < 0:
        raise ValueError(f"Subject {subject!r} is absent from prompt")
    stop = start + len(subject)
    offsets = tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
    tokens = tuple(i for i, (lo, hi) in enumerate(offsets) if hi > start and lo < stop)
    if not tokens:
        raise ValueError("Subject does not correspond to any token")
    return tokens


def encode_completion(tokenizer, model, prompt, completion, *, separator=" "):
    """Keep the prompt boundary fixed for both training and inference."""
    prefix = tokenizer(prompt, return_tensors="pt").input_ids.to(device_of(model))
    continuation = completion if completion[:1].isspace() or prompt[-1:].isspace() else separator + completion
    target = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(prefix)
    if not prefix.numel() or not target.numel():
        raise ValueError("Both prompt and continuation must have at least one token")
    return torch.cat((prefix, target), dim=1), prefix.shape[1]


def answer_log_probs(logits: torch.Tensor, input_ids: torch.Tensor, start: int):
    log_probs = logits[:, start - 1:-1].float().log_softmax(-1)
    return log_probs.gather(-1, input_ids[:, start:].unsqueeze(-1)).squeeze(-1)


def hidden(output):
    return output[0] if isinstance(output, tuple) else output


def replace_hidden(output, replacement):
    return (replacement, *output[1:]) if isinstance(output, tuple) else replacement


def last_token_logits(model, **inputs):
    if (
        getattr(getattr(model, "config", None), "model_type", None) == "gptj"
        and hasattr(model, "transformer")
        and hasattr(model, "lm_head")
    ):
        hidden_states = model.transformer(**inputs, use_cache=False).last_hidden_state
        return model.lm_head(hidden_states[:, -1]).float()
    return model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()


@contextmanager
def freeze_model(model):
    parameters = list(model.parameters())
    flags = [p.requires_grad for p in parameters]
    try:
        for p in parameters:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(parameters, flags):
            p.requires_grad_(flag)


@contextmanager
def module_hook(module, hook, *, pre=False):
    handle = module.register_forward_pre_hook(hook) if pre else module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def generate_tokens(model, tokenizer, inputs, max_new_tokens, **kwargs):
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    options = {"do_sample": False, "max_new_tokens": max_new_tokens,
               "pad_token_id": pad}
    options.update(kwargs)
    if not options["do_sample"]:
        options.update(temperature=None, top_p=None, top_k=None)
    return model.generate(**inputs, **options)[:, inputs["input_ids"].shape[1]:]


@torch.no_grad()
def generate_text(model, tokenizer, prompts, max_new_tokens, **kwargs):
    values = tokenize(tokenizer, model, prompts, padding=True, padding_side="left")
    out = generate_tokens(model, tokenizer, values, max_new_tokens, **kwargs)
    return tokenizer.batch_decode(out, skip_special_tokens=True)
