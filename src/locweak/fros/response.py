"""Teacher-forced W0, W' and exact forward-mode responses at all decisions."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch.autograd import forward_ad
from torch.nn import functional as F

from ..editors.rome_editor import rewrite_batch
from ..method_v9.trajectory import down
from ..model_utils import encode_completion, module_hook, tokenize
from .probes import select


@contextmanager
def eager(model):
    # Use the same eager primal and mask construction for baseline, JVP and
    # real probe forwards. Restore native SDPA for editor and canonical NLL.
    original = model.config._attn_implementation
    try:
        model.config._attn_implementation = "eager"
        yield
    finally:
        model.config._attn_implementation = original


@dataclass
class Batch:
    inputs: dict
    rows: list
    cols: list
    lengths: list
    positive_ids: torch.Tensor
    take: list | None = None

    @classmethod
    def build(cls, model, tok, req, positive, negative):
        encoded = [encode_completion(tok, model, q, req.target) for q in positive]
        extra = [tokenize(tok, model, q).input_ids[0] for q in negative]
        inputs = rewrite_batch(tok, encoded, extra)
        rows, cols, labels, lengths = [], [], [], []
        for i, (ids, start) in enumerate(encoded):
            labels.append(ids[0, start:])
            lengths.append(ids.size(1) - start)
            rows.extend([i] * lengths[-1])
            cols.extend(range(start - 1, ids.size(1) - 1))
        for i, ids in enumerate(extra, len(encoded)):
            rows.append(i)
            cols.append(ids.numel() - 1)
            lengths.append(1)
        return cls(inputs, rows, cols, lengths, torch.cat(labels))


@torch.no_grad()
def logits(model, batch):
    with eager(model):
        h = model.base_model(**batch.inputs).last_hidden_state
        z = model.lm_head(h[batch.rows, batch.cols])
        return z if batch.take is None else z[batch.take]


@torch.no_grad()
def jvp(model, batch, layer, update):
    """Seed every sequence position at the projection. AD through its residual
    and the native suffix includes all cross-token attention paths. No KV cache.
    update is a dense (out,in) realized displacement or the two forecast factors.
    """

    def inject(module, args, out):
        dtype = torch.float64 if out.dtype == torch.float64 else torch.float32
        a = args[0].to(dtype)
        if isinstance(update, tuple):
            v, d = update
            tangent = (a @ d.to(dtype)).unsqueeze(-1) * v.to(dtype)
        else:
            tangent = F.linear(a, update.to(dtype))
        return forward_ad.make_dual(out, tangent.to(out.dtype))

    def align_layer_norm(module, args, out):
        # CUDA native_layer_norm can promote just the BF16 dual's tangent.
        p, t = forward_ad.unpack_dual(out)
        if t is not None and t.dtype != p.dtype:
            return forward_ad.make_dual(p, t.to(p.dtype))
        return out

    with forward_ad.dual_level(), ExitStack() as hooks:
        hooks.enter_context(module_hook(down(model, layer), inject))
        for module in model.modules():
            if isinstance(module, torch.nn.LayerNorm):
                hooks.enter_context(module_hook(module, align_layer_norm))
        primal, tangent = forward_ad.unpack_dual(logits(model, batch))
        if tangent is None:
            raise ArithmeticError("Missing full-vocabulary tangent")
        return primal, tangent


@torch.no_grad()
def prepare(model, tok, req, screen):
    positive, rel, generic, audit = screen
    candidates = list(dict.fromkeys(rel + generic))
    batch = Batch.build(model, tok, req, positive, candidates)
    base = logits(model, batch).float()
    if not base.isfinite().all():
        raise FloatingPointError("Nonfinite W0")
    neg = base[-len(candidates) :]
    top = neg.topk(2).values
    margin = dict(zip(candidates, (top[:, 0] - top[:, 1]).tolist(), strict=True))
    n_avail = {}
    chosen = select(rel, generic, margin, n_avail=n_avail)
    kept = list(dict.fromkeys(q for panel in chosen.values() if panel for q in panel))
    panels = {
        k: None if group is None else [3 + kept.index(q) for q in group]
        for k, group in chosen.items()
    }
    # Keep exactly the W0 screening decisions even if batch shape affects
    # low-precision arithmetic. In that case retain the original padded batch.
    indices = list(range(batch.positive_ids.numel())) + [
        batch.positive_ids.numel() + candidates.index(q) for q in kept
    ]
    base = base[indices]
    small = Batch.build(model, tok, req, positive, kept)
    compact = torch.equal(logits(model, small).float(), base)
    if compact:
        batch = small
    else:
        batch.take = indices
        batch.lengths = small.lengths
    y = torch.cat([batch.positive_ids, base[-len(kept) :].argmax(-1)])
    for name, group in chosen.items():
        if group is None:
            continue
        if len(set(group)) != 4 or (
            name.endswith("Conf1") and any(margin[q] < 1 for q in group)
        ):
            raise AssertionError("Invalid negative panel")
    meta = {
        "prompts": positive + kept,
        "labels": y.tolist(),
        "lengths": batch.lengths,
        "panels": panels,
        "n_avail": n_avail,
        "compact": compact,
        "base_negative_margins": [margin[q] for q in kept],
        "audit": audit,
    }
    return batch, base, y, meta
