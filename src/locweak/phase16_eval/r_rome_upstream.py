"""Upstream-aligned Gupta et al. (EMNLP 2024) r-ROME single-layer rank-one editor.

Matches scalable-model-editing/rebuilding-rome/rome/compute_v.py:
  1. Consistent averaged-key denominator: d_l = u / (k_avg^T u) where u = normalize(C_l^{-1} k_avg).
  2. Value optimization uses target_init = outputs[0] (bare rewriting prompt) for both
     weight-decay denominator and L2 clamping radius, reserves the final iteration for loss read,
     and forms the residual target = target_init + delta - mean_output (divided by k_avg^T u).
  3. Uses the same 3 frozen context templates as local ROME for fair apples-to-apples comparison.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..editors.base import single_layer
from ..editors.rome_editor import (
    ROMEEditor,
    rewrite_batch,
    rewrite_nll,
)
from ..model_utils import (
    encode_completion,
    freeze_model,
    get_mlp_down_proj_name,
    module_hook,
)
from ..phase15_ros.r_rome_editor import extract_r_rome_dual, rewrite_key_consistent


class RROMEUpstreamEditor(ROMEEditor):
    """Upstream-aligned r-ROME (Gupta et al., EMNLP 2024) with consistent averaged-key denominator."""

    name = "r-ROME"

    def config(self, model, location):
        cfg = super().config(model, location)
        cfg["variant"] = "r_rome_upstream_aligned"
        return cfg

    def rank_one(self, model, tokenizer, request, layer, cost, *, factor: torch.Tensor | None = None):
        hp = self.hparams
        module = model.get_submodule(get_mlp_down_proj_name(model, layer))
        baseline = request.metadata.get("_w0_rome_cache")
        if baseline is None or layer not in baseline["keys"]:
            baseline = self.w0_cache(model, tokenizer, request, (layer,))
        prompts, positions = baseline["prompts"], baseline["positions"]
        outputs = baseline["outputs"][layer]
        u, denominator = rewrite_key_consistent(
            torch.stack(baseline["keys"][layer]), layer, hp, factor=factor
        )
        if denominator.abs().item() < 1e-8:
            raise ValueError("r-ROME subject key has no projection on the edit direction")

        rewriting = [encode_completion(tokenizer, model, prompt, request.target) for prompt in prompts]
        kl_inputs, kl_position = baseline["kl_inputs"], baseline["kl_position"]
        base_kl = baseline["kl_distr_init"]

        # Upstream compute_v.py: target_init is captured from the first (bare) rewriting prompt.
        target_init = outputs[0].float()
        mean_output = torch.stack(outputs).mean(dim=0).float()
        delta = torch.zeros_like(target_init, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=hp.v_lr)
        init_norm = target_init.norm().clamp_min(1e-6)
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
                if step:
                    current_kl = logits[-1:, kl_position].float().log_softmax(-1)
                    kl = F.kl_div(base_kl, current_kl, log_target=True, reduction="batchmean")
                    loss = loss + hp.kl_factor * kl + hp.v_weight_decay * delta.norm() / init_norm.square()
                # Upstream compute_v.py breaks on stop_loss or final iteration (no step after last read).
                if (loss.item() < hp.v_stop_loss and step > 0) or step == hp.v_num_grad_steps - 1:
                    break
                loss.backward()
                cost.backward_passes += 1
                optimizer.step()
                with torch.no_grad():
                    delta.mul_((radius / delta.norm().clamp_min(1e-12)).clamp_max(1))

        # Upstream rebuilding-rome/rome/compute_v.py lines 190 & 209:
        #   target = target_init + delta
        #   right_vector = (target - cur_output_avg) / (cur_input_avg^T left_vector)
        target = target_init + delta.detach()
        right_vector = (target - mean_output) / denominator
        return module, u, right_vector

    def _apply(self, model, tokenizer, request, location, cost):
        module, u, value = self.rank_one(model, tokenizer, request, single_layer(location), cost)
        self.apply_rank_one(module, u, value)


__all__ = ["RROMEUpstreamEditor", "extract_r_rome_dual", "rewrite_key_consistent"]
