"""Faithful Gupta et al. (EMNLP 2024) r-ROME single-layer rank-one editor.

Fixes original Meng et al. ROME's asymmetric key bug (numerator using context-averaged
k_bar while denominator uses bare k_0) by using k_bar consistently in both numerator
and denominator:
    d_l^{r-ROME} = (C_l^{-1} k_bar) / (k_bar^T C_l^{-1} k_bar),
guaranteeing strictly positive PSD denominator k_bar^T C_l^{-1} k_bar > 0 and
exact context-averaged delivery d_l^{r-ROME}^T k_bar = 1.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from ..editors.rome_editor import (
    ROMEConfig,
    ROMEEditor,
    _load_proxy_factor,
    rewrite_batch,
    rewrite_nll,
)
from ..model_utils import (
    encode_completion,
    freeze_model,
    get_mlp_down_proj_name,
    module_hook,
)
from ..editors.base import single_layer


def rewrite_key_consistent(
    keys: torch.Tensor,
    layer: int,
    hp: ROMEConfig,
    *,
    factor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric r-ROME key solve: both numerator and denominator use k_avg."""
    k_avg = keys.mean(dim=0).float()
    if hp.mom2_adjustment and hp.proxy_mom2_cache:
        if factor is None:
            path = Path(hp.proxy_mom2_cache) / f"layer_{layer}.pt"
            factor = _load_proxy_factor(path, k_avg.device, path.stat().st_mtime_ns)
        else:
            factor = factor.to(k_avg.device, non_blocking=True)
        u = torch.cholesky_solve(k_avg.to(factor.dtype)[:, None], factor).squeeze(1).float()
    elif hp.mom2_adjustment:
        if not hp.mom2_path:
            raise ValueError("Set mom2_path to local layer-specific second-moment tensors")
        path = Path(hp.mom2_path.format(layer=layer))
        cov = torch.load(path, map_location=k_avg.device, weights_only=True).float()
        if cov.shape != (k_avg.numel(), k_avg.numel()):
            raise ValueError(f"Unexpected covariance shape at {path}")
        cov.diagonal().add_(hp.mom2_ridge)
        u = torch.linalg.solve(cov, k_avg)
    else:
        u = k_avg.clone()
    u = F.normalize(u, dim=0)
    return u, torch.dot(k_avg, u)


@torch.no_grad()
def extract_r_rome_dual(
    keys: torch.Tensor | list[torch.Tensor],
    layer: int,
    hp: ROMEConfig,
    *,
    factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return canonical unit-delivery dual d_l = u / (k_avg^T u) for r-ROME."""
    stacked = torch.stack(keys) if isinstance(keys, (list, tuple)) else keys
    u, denom = rewrite_key_consistent(stacked, layer, hp, factor=factor)
    if denom.abs().item() < 1e-8:
        raise ValueError("Singular r-ROME projection")
    return u / denom


class RROMEEditor(ROMEEditor):
    """Consistent-key r-ROME (Gupta et al., EMNLP 2024)."""

    name = "r-ROME"

    def config(self, model, location):
        cfg = super().config(model, location)
        cfg["variant"] = "r_rome_consistent_k_avg"
        return cfg

    def rank_one(self, model, tokenizer, request, layer, cost):
        hp = self.hparams
        module = model.get_submodule(get_mlp_down_proj_name(model, layer))
        baseline = request.metadata.get("_w0_rome_cache")
        if baseline is None or layer not in baseline["keys"]:
            baseline = self.w0_cache(model, tokenizer, request, (layer,))
        prompts, positions = baseline["prompts"], baseline["positions"]
        outputs = baseline["outputs"][layer]
        u, denominator = rewrite_key_consistent(torch.stack(baseline["keys"][layer]), layer, hp)
        if denominator.abs().item() < 1e-8:
            raise ValueError("r-ROME subject key has no projection on the edit direction")

        rewriting = [encode_completion(tokenizer, model, prompt, request.target) for prompt in prompts]
        kl_inputs, kl_position = baseline["kl_inputs"], baseline["kl_position"]
        base_kl = baseline["kl_distr_init"]
        mean_output = torch.stack(outputs).mean(dim=0)
        delta = torch.zeros_like(mean_output, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=hp.v_lr)
        init_norm = mean_output.norm().clamp_min(1e-6)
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
                if loss.item() < hp.v_stop_loss and step > 0:
                    break
                loss.backward()
                cost.backward_passes += 1
                optimizer.step()
                with torch.no_grad():
                    delta.mul_((radius / delta.norm().clamp_min(1e-12)).clamp_max(1))
        return module, u, delta.detach() / denominator

    def _apply(self, model, tokenizer, request, location, cost):
        module, u, value = self.rank_one(model, tokenizer, request, single_layer(location), cost)
        self.apply_rank_one(module, u, value)
