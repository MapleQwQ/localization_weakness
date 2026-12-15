"""ROME key/value rank-one update with optional local second moments."""

from contextlib import ExitStack
from dataclasses import InitVar, asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from ..model_utils import (answer_log_probs, encode_completion, freeze_model, get_mlp_down_proj_name,
                           is_conv1d_weight, last_token_logits, module_hook, subject_tokens, tokenize)
from .base import BaseEditor, single_layer


@dataclass(frozen=True)
class ROMEConfig:
    v_num_grad_steps: int = 25
    v_lr: float = 0.5
    v_weight_decay: float = 0.001
    clamp_norm_factor: float = 4.0
    kl_factor: float = 0.0625
    v_stop_loss: float = 0.05
    mom2_adjustment: bool = False
    mom2_path: str | None = None
    mom2_ridge: float = 0.0001
    context_templates: tuple[str, ...] = ("{}", "The following is true: {}", "As a fact, {}")
    proxy_mom2_cache: InitVar[str | None] = None

    def __post_init__(self, proxy_mom2_cache):
        object.__setattr__(self, "proxy_mom2_cache", proxy_mom2_cache)


def subject_lookups(tokenizer, request, hp):
    prompts = [template.format(request.prompt) for template in hp.context_templates]
    positions = [subject_tokens(tokenizer, prompt, request.subject)[-1] for prompt in prompts]
    return prompts, positions


@lru_cache(maxsize=4)
def _load_proxy_factor(path, device, mtime_ns):
    # The file generation is part of the key when a factor is atomically replaced.
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True).to(device)


def rewrite_key(keys, layer, hp, *, factor=None):
    key = keys.mean(0)
    if hp.mom2_adjustment and hp.proxy_mom2_cache:
        if factor is None:
            path = Path(hp.proxy_mom2_cache) / f"layer_{layer}.pt"
            factor = _load_proxy_factor(path, key.device, path.stat().st_mtime_ns)
        else:
            factor = factor.to(key.device, non_blocking=True)
        key = torch.cholesky_solve(key.to(factor.dtype)[:, None], factor).squeeze(1).float()
    elif hp.mom2_adjustment:
        if not hp.mom2_path:
            raise ValueError("Set mom2_path to local layer-specific second-moment tensors")
        path = Path(hp.mom2_path.format(layer=layer))
        covariance = torch.load(path, map_location=key.device, weights_only=True).float()
        if covariance.shape != (key.numel(), key.numel()):
            raise ValueError(f"Unexpected covariance shape at {path}")
        covariance.diagonal().add_(hp.mom2_ridge)
        key = torch.linalg.solve(covariance, key)
    key = F.normalize(key, dim=0)
    return key, torch.dot(keys[0], key)


def rewrite_batch(tokenizer, rewriting, extra=()):
    rows = [ids[0] for ids, _ in rewriting] + list(extra)
    length = max(row.numel() for row in rows)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.stack([F.pad(row, (0, length - row.numel()), value=pad) for row in rows])
    attention_mask = torch.stack([torch.arange(length, device=row.device) < row.numel() for row in rows])
    return dict(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)


def rewrite_nll(logits, rewriting):
    return -torch.stack([
        answer_log_probs(logits[i:i + 1, :ids.shape[1]], ids, start).mean()
        for i, (ids, start) in enumerate(rewriting)
    ]).mean()


class ROMEEditor(BaseEditor):
    name = "ROME"

    def __init__(self, hparams=None):
        self.hparams = hparams or ROMEConfig()
        templates = self.hparams.context_templates
        if not templates or templates[0] != "{}" or self.hparams.v_num_grad_steps < 1:
            raise ValueError("ROME requires the bare prompt first and at least one optimization step")

    def config(self, model, location):
        options = asdict(self.hparams)
        if self.hparams.proxy_mom2_cache is not None:
            options["proxy_mom2_cache"] = self.hparams.proxy_mom2_cache
        return {**options, "fact_token": "subject_last",
                "v_loss_layer": "final_lm_head", "rewrite_layer": single_layer(location)}

    def _apply(self, model, tokenizer, request, location, cost):
        module, key, value = self.rank_one(model, tokenizer, request, single_layer(location), cost)
        self.apply_rank_one(module, key, value)

    @staticmethod
    @torch.no_grad()
    def apply_rank_one(module, key, value):
        left, right = (key, value) if is_conv1d_weight(module) else (value, key)
        # add_ casts the update at assignment, matching the reference edit on low precision weights.
        module.weight.add_(torch.outer(left, right))

    @torch.no_grad()
    def w0_cache(self, model, tokenizer, request, layers):
        prompts, positions = subject_lookups(tokenizer, request, self.hparams)
        keys, outputs = {l: [] for l in layers}, {l: [] for l in layers}
        with ExitStack() as stack:
            for layer in layers:
                module = model.get_submodule(get_mlp_down_proj_name(model, layer))
                def capture(module, inputs, output, layer=layer):
                    keys[layer].append(inputs[0][0, token].detach().float())
                    outputs[layer].append(output[0, token].detach().float())
                stack.enter_context(module_hook(module, capture))
            for prompt, token in zip(prompts, positions, strict=True):
                last_token_logits(model, **tokenize(tokenizer, model, prompt))
        kl_prompt = f"{request.subject} is a"
        kl_inputs = tokenize(tokenizer, model, kl_prompt)
        kl_position = subject_tokens(tokenizer, kl_prompt, request.subject)[-1]
        base_kl = model(**kl_inputs, use_cache=False).logits[:, kl_position].float().log_softmax(-1)
        return dict(prompts=prompts, positions=positions, keys=keys, outputs=outputs,
                    kl_inputs=kl_inputs, kl_position=kl_position, kl_distr_init=base_kl)

    def rank_one(self, model, tokenizer, request, layer, cost):
        hp = self.hparams
        module = model.get_submodule(get_mlp_down_proj_name(model, layer))
        baseline = request.metadata.get("_w0_rome_cache")
        if baseline is None or layer not in baseline["keys"]:
            baseline = self.w0_cache(model, tokenizer, request, (layer,))
        prompts, positions = baseline["prompts"], baseline["positions"]
        outputs = baseline["outputs"][layer]
        key, denominator = rewrite_key(torch.stack(baseline["keys"][layer]), layer, hp)
        if denominator.abs().item() < 1e-8:
            raise ValueError("ROME subject key has no projection on the edit direction")

        rewriting = [encode_completion(tokenizer, model, prompt, request.target) for prompt in prompts]
        kl_inputs, kl_position = baseline["kl_inputs"], baseline["kl_position"]
        base_kl = baseline["kl_distr_init"]
        delta = torch.zeros_like(outputs[0], requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=hp.v_lr)
        init_norm = outputs[0].norm().clamp_min(1e-6)
        radius = init_norm * hp.clamp_norm_factor
        batch = rewrite_batch(tokenizer, rewriting, (kl_inputs.input_ids[0],))
        batch_idx = torch.arange(batch["input_ids"].shape[0], device=delta.device)
        lookup = positions + [kl_position]

        def intervene(module, inputs, output):
            output = output.clone()
            output[batch_idx, lookup] += delta.to(output.dtype)
            return output

        with freeze_model(model), module_hook(module, intervene), torch.enable_grad():
            for step in range(hp.v_num_grad_steps):
                optimizer.zero_grad(set_to_none=True)
                logits = model(**batch).logits
                loss = rewrite_nll(logits, rewriting)
                # Both regularizers have zero initial gradient, including on disconnected layers.
                if step:
                    current_kl = logits[-1:, kl_position].float().log_softmax(-1)
                    kl = F.kl_div(base_kl, current_kl, log_target=True, reduction="batchmean")
                    loss = loss + hp.kl_factor * kl + hp.v_weight_decay * delta.norm() / init_norm.square()
                if loss.item() < hp.v_stop_loss and step > 0:
                    break
                loss.backward()
                cost.backward_passes += 1
                optimizer.step()
                with torch.no_grad():
                    delta.mul_((radius / delta.norm().clamp_min(1e-12)).clamp_max(1))
        return module, key, delta.detach() / denominator
