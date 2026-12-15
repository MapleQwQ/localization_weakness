"""Independent, single-layer AlphaEdit with an implicit null-space projector."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from ..editors.base import BaseEditor, single_layer
from ..editors.rome_editor import rewrite_batch, rewrite_nll
from ..model_utils import (
    encode_completion,
    freeze_model,
    get_layer_module,
    get_mlp_down_proj_name,
    hidden,
    is_conv1d_weight,
    module_hook,
    replace_hidden,
    subject_tokens,
    tokenize,
)


@dataclass(frozen=True)
class AlphaEditConfig:
    v_num_grad_steps: int = 25
    v_lr: float = 0.1
    v_weight_decay: float = 0.5
    clamp_norm_factor: float = 0.75
    kl_factor: float = 0.0625
    v_stop_loss: float = 0.05
    nullspace_threshold: float = 2e-2
    l2: float = 10.0
    context_templates: tuple[tuple[str, ...], ...] = (
        ("{}",),
        (
            "The following is true. {}",
            "As a matter of fact. {}",
            "It is widely known that. {}",
            "According to records. {}",
            "In recent reports. {}",
        ),
    )
    cov_cache_dir: str | None = None

    def __post_init__(self):
        if (
            self.context_templates[0] != ("{}",)
            or not all(self.context_templates)
            or self.l2 <= 0
            or self.v_num_grad_steps < 1
        ):
            raise ValueError("Expected a bare first group, nonempty groups, positive L2 and step count")


@lru_cache(maxsize=2)
def _basis(path, device, mtime_ns):
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu").to(device)


@torch.no_grad()
def apply_projected_update(module, k, delta, null_u, l2):
    k = k.float()
    u = null_u @ (null_u.T @ k)
    direction = u / (l2 + k.dot(u))
    update = torch.outer(delta.float(), direction)
    if is_conv1d_weight(module):
        update = update.T
    module.weight.add_(update.to(module.weight.dtype))


class SingleLayerAlphaEditEditor(BaseEditor):
    name = "AlphaEdit"
    apply_projected_update = staticmethod(apply_projected_update)

    def __init__(self, hparams=None, *, probe_steps=None):
        self.probe_steps = probe_steps
        self.hparams = hparams or AlphaEditConfig()

    def edit(self, model, tokenizer, request, location, *, allow_zero=True, device_snapshot=False):
        return super().edit(
            model, tokenizer, request, location, allow_zero=allow_zero, device_snapshot=device_snapshot
        )

    def config(self, model, location):
        return dict(
            **asdict(self.hparams),
            adaptation="single_layer_independent",
            cache_c="zero_independent",
            probe_steps=self.probe_steps,
            L2=self.hparams.l2,
            rewrite_layer=single_layer(location),
            fact_token="subject_last",
            v_loss_layer="final_lm_head",
        )

    @torch.no_grad()
    def w0_cache(self, model, tokenizer, request, layers):
        groups = self.hparams.context_templates
        prompts = [t.format(request.prompt) for group in groups for t in group]
        texts = [*prompts, f"{request.subject} is a"]
        pos = [subject_tokens(tokenizer, p, request.subject)[-1] for p in texts]
        inputs = tokenize(tokenizer, model, texts, padding=True, padding_side="right")
        rows = torch.arange(len(prompts), device=inputs.input_ids.device)
        keys, outputs = {}, {}
        with ExitStack() as hooks:
            for layer in layers:
                module = model.get_submodule(get_mlp_down_proj_name(model, layer))

                def capture_key(module, args, layer=layer):
                    values = args[0][rows.to(args[0].device), pos[:-1]].float()
                    keys[layer] = torch.stack([g.mean(0) for g in values.split(list(map(len, groups)))]).mean(
                        0
                    )

                def capture_output(module, args, out, layer=layer):
                    outputs[layer] = hidden(out)[0, pos[0]].float().clone()

                hooks.enter_context(module_hook(module, capture_key, pre=True))
                hooks.enter_context(module_hook(get_layer_module(model, layer), capture_output))
            logits = model(**inputs, use_cache=False).logits
        kl_length = int(inputs.attention_mask[-1].sum())
        kl_inputs = {"input_ids": inputs.input_ids[-1:, :kl_length]}
        return dict(
            prompts=prompts,
            positions=pos[:-1],
            keys=keys,
            layer_outputs=outputs,
            kl_inputs=kl_inputs,
            kl_position=pos[-1],
            kl_distr_init=logits[-1:, pos[-1]].float().log_softmax(-1),
        )

    def compute_delta(self, model, tokenizer, request, layer, cost, *, max_steps=None):
        hp = self.hparams
        cache = request.metadata.get("_w0_alphaedit_cache")
        if cache is None or layer not in cache["keys"]:
            cache = self.w0_cache(model, tokenizer, request, [layer])
        rewriting = [
            encode_completion(tokenizer, model, prompt, request.target) for prompt in cache["prompts"]
        ]
        batch = rewrite_batch(tokenizer, rewriting, cache["kl_inputs"]["input_ids"])
        initial = cache["layer_outputs"][layer]
        norm = initial.norm().clamp_min(1e-12)
        delta = torch.zeros_like(initial, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=hp.v_lr)
        lookup = [*cache["positions"], cache["kl_position"]]
        rows = torch.arange(len(lookup), device=initial.device)

        def intervene(module, args, output):
            states = hidden(output).clone()
            states[rows, lookup] = (states[rows, lookup].float() + delta).to(states.dtype)
            return replace_hidden(output, states)

        block = get_layer_module(model, layer)
        with torch.enable_grad(), freeze_model(model), module_hook(block, intervene):
            for step in range(max_steps if max_steps is not None else hp.v_num_grad_steps):
                optimizer.zero_grad(set_to_none=True)
                logits = model(**batch).logits
                current = logits[-1:, lookup[-1]].float().log_softmax(-1)
                kl = F.kl_div(cache["kl_distr_init"], current, reduction="batchmean", log_target=True)
                loss = (
                    rewrite_nll(logits, rewriting)
                    + hp.kl_factor * kl
                    + hp.v_weight_decay * delta.norm() / norm.square()
                )
                # Upstream compute_z reserves its final iteration for a loss read.
                # A fixed-step probe exits immediately after its m-th Adam update.
                if max_steps is None and (
                    step == hp.v_num_grad_steps - 1 or (step > 0 and loss.item() < hp.v_stop_loss)
                ):
                    break
                loss.backward()
                cost.backward_passes += 1
                optimizer.step()
                with torch.no_grad():
                    delta.mul_((hp.clamp_norm_factor * norm / delta.norm().clamp_min(1e-12)).clamp_max(1))
        return model.get_submodule(get_mlp_down_proj_name(model, layer)), cache["keys"][layer], delta.detach()

    def _apply(self, model, tokenizer, request, location, cost):
        layer = single_layer(location)
        module, key, delta = self.compute_delta(
            model, tokenizer, request, layer, cost, max_steps=self.probe_steps
        )
        path = Path(self.hparams.cov_cache_dir) / f"null_u_layer_{layer}.pt"
        self.apply_projected_update(
            module, key, delta, _basis(path, key.device, path.stat().st_mtime_ns), self.hparams.l2
        )
