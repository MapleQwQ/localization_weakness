"""Stream real-token second moments and publish independently resumable layer factors."""

from contextlib import ExitStack
from pathlib import Path

import torch

from ..assets import read_json
from ..model_utils import (
    device_of,
    get_mlp_down_proj_name,
    get_num_layers,
    module_hook,
    tokenize,
)
from ..phase4_utils import atomic_write, file_sha, fingerprint, lock, save
from .config import MMLU_CAL_PATH, PHASE7_MODELS, checkpoint_identity


def _factor(matrix, ridge):
    matrix.diagonal().add_(ridge)
    rhs = torch.randn(
        len(matrix), 1, device=matrix.device, generator=torch.Generator(device=matrix.device).manual_seed(42)
    )
    for dtype in (torch.float32, torch.float64):
        system, key = matrix.to(dtype), rhs.to(dtype)
        factor, info = torch.linalg.cholesky_ex(system)
        if info.item() == 0:
            solution = torch.cholesky_solve(key, factor)
            residual = ((system @ solution - key).norm() / key.norm()).item()
            if residual <= 1e-3:
                return factor, residual
    raise ValueError("Regularized second moment failed the Cholesky solve residual check")


def _publish(directory, layer, total, count, ridge, threshold):
    total.div_(count)
    # For a symmetric Gram matrix the left singular vectors are its eigenvectors
    # (up to sign), and singular values are absolute eigenvalues.
    eigenvalues, vectors = torch.linalg.eigh(total)
    singular = eigenvalues.abs()
    basis = vectors[:, singular < threshold].contiguous()
    del vectors
    spectrum = singular.sort(descending=True).values
    factor, residual = _factor(total, ridge)
    hashes = {}
    for prefix, tensor in (("layer", factor), ("null_u_layer", basis), ("svd_s_layer", spectrum)):
        path = directory / f"{prefix}_{layer}.pt"
        atomic_write(path, lambda stream: torch.save(tensor.cpu(), stream))
        hashes[path.name] = file_sha(path)
    q = torch.quantile(spectrum, spectrum.new_tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])).tolist()
    return dict(
        dim=len(spectrum),
        r_null=basis.shape[1],
        nullspace_threshold=threshold,
        num_real_tokens=count,
        residual=residual,
        factor_dtype=str(factor.dtype),
        sha256=hashes,
        **dict(zip(("s_min", "s_p10", "s_p25", "s_median", "s_p75", "s_p90", "s_max"), q)),
    )


@torch.no_grad()
def build_or_load_cov_and_nullspace(
    model,
    tokenizer,
    model_tag,
    cov_root,
    *,
    ridge=0.01,
    nullspace_threshold=2e-2,
    batch_size=16,
    max_length=256,
    chunk_layers=4,
):
    """Return cov_root/model_tag; metadata commits a layer after all three files are durable."""
    if min(batch_size, max_length, chunk_layers, ridge) <= 0 or nullspace_threshold < 0:
        raise ValueError("Invalid covariance settings")
    directory = Path(cov_root) / model_tag
    path = directory / "metadata.json"
    options = dict(
        version=1,
        model=model_tag,
        model_config=fingerprint(model.config.to_dict()),
        dtype=str(model.dtype),
        corpus_sha256=file_sha(MMLU_CAL_PATH),
        ridge=ridge,
        batch_size=batch_size,
        max_length=max_length,
        nullspace_threshold=nullspace_threshold,
    )
    if model_tag in PHASE7_MODELS:
        options["checkpoint_identity"] = checkpoint_identity(PHASE7_MODELS[model_tag].path)
    prompts = [r["question"] + " " + " ".join(r["choices"]) for r in read_json(MMLU_CAL_PATH)]
    with lock(directory / ".builder.lock"), ExitStack() as precision:
        precision.callback(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision("highest")
        meta = read_json(path) if path.exists() else dict(**options, layers={})
        if any(meta.get(k) != v for k, v in options.items()):
            raise ValueError(f"Incompatible covariance cache at {path}")
        missing = []
        for layer in range(get_num_layers(model)):
            entry = meta["layers"].get(str(layer))
            if entry is None:
                missing.append(layer)
            elif any(file_sha(directory / k) != v for k, v in entry["sha256"].items()):
                raise ValueError(f"Damaged covariance cache at layer {layer}")
        for offset in range(0, len(missing), chunk_layers):
            sums = {}
            count = 0
            with ExitStack() as hooks:
                for layer in missing[offset : offset + chunk_layers]:
                    module = model.get_submodule(get_mlp_down_proj_name(model, layer))
                    dim = module.in_features
                    sums[layer] = torch.zeros(dim, dim, device=device_of(model), dtype=torch.float32)

                    def collect(module, args, layer=layer):
                        real = args[0][mask].float()
                        sums[layer].addmm_(real.T, real)

                    hooks.enter_context(module_hook(module, collect, pre=True))
                for start in range(0, len(prompts), batch_size):
                    batch = tokenize(
                        tokenizer,
                        model,
                        prompts[start : start + batch_size],
                        padding=True,
                        padding_side="right",
                        max_length=max_length,
                    )
                    mask = batch.attention_mask.bool()
                    count += int(mask.sum())
                    model(**batch, use_cache=False, logits_to_keep=1)
            for layer in list(sums):
                entry = _publish(directory, layer, sums.pop(layer), count, ridge, nullspace_threshold)
                meta["layers"][str(layer)] = entry
                save(path, meta)
                print(
                    f"layer {layer}: min/median/max S {entry['s_min']:.4g}/{entry['s_median']:.4g}/"
                    f"{entry['s_max']:.4g}, null {entry['r_null']}/{entry['dim']}",
                    flush=True,
                )
    return directory
