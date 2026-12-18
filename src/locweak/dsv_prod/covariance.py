"""Scaled second moments from existing packed triangles. No corpus pass or new tensor files."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from ..model_utils import device_of, get_mlp_down_proj_name, get_num_layers

CORPUS_HASH = "a7a890cdb88abc82075f429f31826034a4580aed99c1fc2406cab477167f6010"
RATIOS = (1e-5, 1e-4, 1e-3, 1e-2)
CHUNK = 1024


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def checksum(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unpack(packed, n, device):
    if packed.shape != (n * (n + 1) // 2,) or packed.dtype != torch.float32:
        raise ValueError("Unexpected packed covariance")
    # Bound index scratch independently of the full triangle size.
    raw = torch.empty(n, n, device=device)
    if raw.device.type == "cpu":
        values, matrix = packed.numpy(), raw.numpy()
        for i in range(n):
            matrix[i, : i + 1] = values[i * (i + 1) // 2 : (i + 1) * (i + 2) // 2]
        for i in range(0, n, 256):
            end = min(n, i + 256)
            matrix[i:end, end:] = matrix[end:, i:end].T
            block = matrix[i:end, i:end]
            r, c = torch.triu_indices(len(block), len(block), offset=1).numpy()
            block[r, c] = block[c, r]
        return raw
    for start in range(0, n, 256):
        stop = min(n, start + 256)
        i, j = torch.tril_indices(stop - start, stop, offset=start, device=device)
        i += start
        values = packed[start * (start + 1) // 2 : stop * (stop + 1) // 2].to(device)
        raw[i, j] = raw[j, i] = values
    return raw


def factorize(raw):
    scale = raw.diagonal().double().mean().item()
    if not 0 < scale < float("inf"):
        raise ValueError("Invalid moment scale")
    c = raw.to(torch.float64, copy=True)
    for ratio in RATIOS:
        jitter = ratio * scale
        c.diagonal().copy_(raw.diagonal()).add_(jitter)
        factor, info = torch.linalg.cholesky_ex(c)
        if int(info) == 0:
            return factor, jitter, ratio
        del factor
    raise torch.linalg.LinAlgError("Scaled covariance failed all jitter levels")


@dataclass
class Moment:
    inverse: torch.Tensor
    accepted_jitter: float
    accepted_jitter_ratio: float
    raw: torch.Tensor | None = None

    @classmethod
    @torch.no_grad()
    def build(cls, raw, *, keep=False, resident=True):
        factor, jitter, ratio = factorize(raw)
        inverse = torch.cholesky_inverse(factor).float()
        if not torch.isfinite(inverse).all():
            raise FloatingPointError("Nonfinite inverse")
        # Keep the original matrix for restricted solves. Never slice an inverse.
        return cls(inverse if resident else inverse.cpu(), jitter, ratio, raw.float().cpu() if keep else None)

    def multiply(self, key):
        if self.inverse.device == key.device:
            return self.inverse.mv(key.float())
        # One layer at a time on small GPUs, with bounded staging buffers.
        return torch.cat([block.to(key.device).mv(key.float()) for block in self.inverse.split(CHUNK)])


def nse_mask(key, mass):
    if mass == 1:
        return torch.ones_like(key, dtype=torch.bool)
    values, indices = key.abs().sort(descending=True)
    return torch.zeros_like(key, dtype=torch.bool).scatter_(
        0, indices, values.cumsum(0) <= mass * values.sum()
    )


@torch.no_grad()
def selected_dual(moment, key, hp, timing=None):
    """Full FP32 GEMV or restricted FP64 principal-submatrix solve."""
    if hp.mass == 1:
        idx = None
        v = moment.multiply(key)
        k = key.float()
    else:
        idx = nse_mask(key, hp.mass).nonzero().flatten()
        if not idx.numel():
            return idx, key[idx], key.new_zeros(())
        start = clock(key.device)
        k = key[idx].double()
        local = idx.to(moment.raw.device)
        c = k.new_empty(len(k), len(k))
        for j, rows in enumerate(local.split(CHUNK)):
            part = moment.raw[rows[:, None], local]
            if key.is_cuda and not part.is_cuda:
                # Pin just the selected rows, then cast to double on the GPU.
                part = part.pin_memory().to(key.device, non_blocking=True)
            c[j * CHUNK : (j + 1) * CHUNK].copy_(part)
        c.diagonal().add_(moment.accepted_jitter)
        ready = clock(key.device)
        factor = torch.linalg.cholesky(c)
        done = clock(key.device)
        if timing is not None:
            timing["submatrix_s"] = timing.get("submatrix_s", 0.0) + ready - start
            timing["cholesky_s"] = timing.get("cholesky_s", 0.0) + done - ready
        v = torch.cholesky_solve(k[:, None], factor).flatten()
    q = k.dot(v)
    return idx, (v / (hp.mom2 + q)).float(), q


def dual(moment, key, hp, timing=None):
    idx, d, q = selected_dual(moment, key, hp, timing)
    if idx is not None:
        d = torch.zeros_like(key).index_copy_(0, idx, d)
    return d, q


def load_moments(model, tag, identity, root, meta_dir):
    widths = [
        model.get_submodule(get_mlp_down_proj_name(model, i)).in_features
        for i in range(get_num_layers(model))
    ]
    return prepare(tag, identity, root, meta_dir, widths, device_of(model), str(model.dtype))


def prepare(tag, identity, root, meta_dir, widths, device, dtype, *, audit_only=False):
    """Audit mode checks actual FP64 factorizations one layer at a time without allocating inverses."""
    directory = Path(root) / tag
    path = directory / "metadata.json"
    meta = json.loads(path.read_text())
    depth = len(widths)
    expected = {
        "version": 1,
        "model": tag,
        "checkpoint": identity,
        "depth": depth,
        "dtype": dtype,
        "corpus_sha256": CORPUS_HASH,
        "batch_size": 16,
        "max_length": 256,
    }
    if any(meta.get(k) != v for k, v in expected.items()) or len(meta["layers"]) != depth:
        raise ValueError("Mismatched moment cache")
    size = sum(n * n * 4 for n in widths)
    resident = not audit_only
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        resident = total >= 50_000_000_000 and free >= size + (16 << 30)
        print(
            tag, "free/total bytes", free, total, "FP32 inverse bytes", size, "resident", resident, flush=True
        )
    record = {
        "source": checksum(path),
        "model": tag,
        "inverse_bytes": size,
        "resident": resident,
        "layers": {},
        "audit_only": audit_only,
    }
    moments = []
    for i, n in enumerate(widths):
        file = directory / f"layer_{i}.pt"
        if checksum(file) != meta["layers"][str(i)]["sha256"]:
            raise ValueError(f"Corrupt covariance {file}")
        packed = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        raw = unpack(packed, n, device)
        del packed
        if audit_only:
            factor, jitter, ratio = factorize(raw)
            del factor
            print(tag, i, jitter, ratio, flush=True)
        else:
            moment = Moment.build(raw, keep=tag == "gpt-j-6b", resident=resident)
            jitter, ratio = moment.accepted_jitter, moment.accepted_jitter_ratio
            moments.append(moment)
        del raw
        record["layers"][str(i)] = {"accepted_jitter": jitter, "accepted_jitter_ratio": ratio}
    dest = Path(meta_dir) / f"{tag}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    tmp.replace(dest)
    return moments, record
