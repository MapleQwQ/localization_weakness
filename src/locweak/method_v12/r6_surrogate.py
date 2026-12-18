"""Projected edit dynamics. The optimizer sees only small logits and linear maps."""
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..editors.rome_editor import rewrite_batch, rewrite_nll
from ..method_v9.trajectory import down
from ..model_utils import (device_of, encode_completion, freeze_model, get_layer_module,
                           get_num_layers, hidden, module_hook, replace_hidden)

STEPS = (1, 3, 5, 10, 20)


def compress(logits, targets=None, k=8):
    """[positions, vocab]. A negative target denotes a KL position."""
    if not 1 <= k < logits.shape[-1]:
        raise ValueError("Need at least one active class and a nonempty tail")
    if targets is None:
        targets = logits.new_full((len(logits),), -1, dtype=torch.long)
    # Stable prefix even at ties (topk tie breaking can change with k).
    with torch.no_grad():
        scores = logits.detach().clone()
        rows = targets >= 0
        scores[rows, targets[rows]] = torch.inf
        ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :k].contiguous()
    tail = logits.scatter(1, ids, -torch.inf).logsumexp(-1, keepdim=True)
    return torch.cat((logits.gather(1, ids), tail), -1), ids


def merge_tail(f, jac, k):
    """Rebucket cached logits [P,C] and derivatives [L,P,C,D] at the origin."""
    if not 1 <= k < f.size(-1):
        raise ValueError("Cannot recover dropped active logits")
    rest = f[:, k:]
    weights = rest.softmax(-1).nan_to_num()
    row = torch.einsum("pc,lpcd->lpd", weights, jac[:, :, k:])
    return (torch.cat((f[:, :k], rest.logsumexp(-1, keepdim=True)), -1),
            torch.cat((jac[:, :, :k], row.unsqueeze(2)), 2))


def kl(current, base):
    """Native F.kl_div(base, current, log_target=True), class axis last."""
    # Mask a structurally empty bucket before taking log differences.
    empty = current.isneginf()
    return (current.exp() * (current.masked_fill(empty, 0) - base.masked_fill(empty, 0))).sum(-1)


@dataclass
class Training:
    f: torch.Tensor              # P x (K+1), KL last
    jac: torch.Tensor            # L x P x (K+1) x D
    weights: torch.Tensor        # P-1, mean of per-prompt token means
    norm: torch.Tensor           # L
    base: torch.Tensor           # K+1, cached KL reference log probabilities
    ids: torch.Tensor            # P x K
    origin: torch.Tensor | None = None  # joint VJP for low-precision backbones

    def slice(self, k):
        f, jac = merge_tail(self.f, self.jac, k)
        base = torch.cat((self.base[:k], self.base[k:].logsumexp(0, keepdim=True)))
        return Training(f, jac, self.weights, self.norm, base, self.ids[:, :k], self.origin)

    def loss(self, z, hp, editor, step):
        pred = self.f + torch.einsum("lpcd,ld->lpc", self.jac, z)
        logp = pred.log_softmax(-1)
        loss = -(logp[:, :-1, 0] * self.weights).sum(-1)
        if step or editor == "alphaedit":
            loss = (loss + hp.kl_factor * kl(logp[:, -1], self.base)
                    + hp.v_weight_decay * z.norm(dim=-1) / self.norm.square())
        return loss

    def gradient(self, hp, editor, *, raw=False):
        """Initial gradient used by rollout, or the separately rounded row diagnostic."""
        if not raw and self.origin is not None:
            return self.origin
        with torch.enable_grad():
            z = torch.zeros_like(self.jac[:, 0, 0], requires_grad=True)
            return torch.autograd.grad(self.loss(z, hp, editor, 0).sum(), z)[0]


@torch.enable_grad()
def rollout(train, hp, editor, checkpoints=STEPS, horizon=20):
    """Independent Adam states in a single tensor. Carry stopped rows forward."""
    if editor not in ("rome", "alphaedit") or not 1 <= min(checkpoints) <= max(checkpoints) <= horizon:
        raise ValueError("Invalid editor or horizon")
    z = torch.zeros_like(train.jac[:, 0, 0], requires_grad=True)
    opt = torch.optim.Adam([z], lr=hp.v_lr, betas=(.9, .999), eps=1e-8)
    cap = min(horizon, hp.v_num_grad_steps - int(editor == "alphaedit"))
    stopped = torch.full_like(train.norm, cap, dtype=torch.long)
    states = {}
    for step in range(cap):
        if step:
            loss = train.loss(z, hp, editor, step)
            stopped.masked_fill_((stopped > step) & (loss.detach() < hp.v_stop_loss), step)
        # A joint bf16 VJP rounds once, unlike summing separately rounded rows.
        # Only use this equivalent chain rule at the common origin.
        z.grad = train.gradient(hp, editor) if not step else torch.autograd.grad(loss.sum(), z)[0]
        before = z.detach().clone()
        opt.step()
        with torch.no_grad():
            scale = hp.clamp_norm_factor * train.norm / z.norm(dim=-1).clamp_min(1e-12)
            z.mul_(scale.clamp_max(1)[:, None])
            z.copy_(torch.where((stopped > step)[:, None], z, before))
            if step + 1 in checkpoints:
                states[step + 1] = z.clone()
    final = z.detach()
    return torch.stack([states.get(t, final) for t in checkpoints] + [final]), stopped


def insertions(stack, model, positions, editor):
    """Independent batch-row leaves. All sites are simultaneous only at zero."""
    rows = torch.arange(len(positions), device=device_of(model))
    leaves = []
    rome = editor == "rome"

    def inject(module, args, output):
        h = hidden(output).clone()
        d = torch.zeros_like(h[rows, positions], dtype=torch.float32, requires_grad=True)
        leaves.append(d)
        if rome:
            h[rows, positions] += d.to(h.dtype)
        else:
            h[rows, positions] = (h[rows, positions].float() + d).to(h.dtype)
        return replace_hidden(output, h)

    for layer in range(get_num_layers(model)):
        site = down(model, layer) if rome else get_layer_module(model, layer)
        stack.enter_context(module_hook(site, inject))
    return leaves


def jacobian(rows, leaves, batches, offsets, length):
    """One row per independent prompt per rank and target offset. KL rides offset 0."""
    jac = rows.new_empty(len(leaves), len(rows), rows.size(-1), leaves[0].size(-1))
    for j in range(length):
        idx = [i for i, offset in enumerate(offsets) if offset == j]
        b = [batches[i] for i in idx]
        if len(b) != len(set(b)):
            raise ValueError("Merged prediction positions")
        for rank in range(rows.size(-1)):
            grad = torch.autograd.grad(rows[idx, rank].sum(), leaves,
                                       retain_graph=j+1 < length or rank+1 < rows.size(-1))
            jac[:, idx, rank] = torch.stack(grad)[:, b]
    return jac


@torch.enable_grad()
def extract(model, tok, req, editor, hp, cache, k=8):
    """Compute all training Jacobians with (K+1)*max_length shared backwards."""
    if editor not in ("rome", "alphaedit"):
        raise ValueError(editor)
    rewriting = [encode_completion(tok, model, p, req.target) for p in cache["prompts"]]
    inputs = rewrite_batch(tok, rewriting, cache["kl_inputs"]["input_ids"])
    pos = [*cache["positions"], cache["kl_position"]]
    indices = [(i, j-1, j-start, 1 / (len(rewriting) * (ids.size(1)-start)))
               for i, (ids, start) in enumerate(rewriting) for j in range(start, ids.size(1))]
    indices.append((len(rewriting), pos[-1], 0, 0.))
    batch, col, offsets, weights = map(list, zip(*indices))
    length = max(offsets)+1
    rome = editor == "rome"
    norm = torch.stack([(cache["outputs"][l][0] if rome else cache["layer_outputs"][l]).norm()
                        for l in range(get_num_layers(model))]).clamp_min(1e-6 if rome else 1e-12)
    with freeze_model(model), ExitStack() as stack:
        leaves = insertions(stack, model, pos, editor)
        logits = model(**inputs).logits
        y = inputs["input_ids"][batch[:-1], [c+1 for c in col[:-1]]]
        f, ids = compress(logits[batch, col].float(), F.pad(y, (0, 1), value=-1), k)
        ref = cache["kl_distr_init"][0]
        base = torch.cat((ref[ids[-1]], ref.scatter(0, ids[-1], -torch.inf).logsumexp(0).view(1)))
        low_precision = next(model.parameters()).dtype in (torch.bfloat16, torch.float16)
        joint = None
        if low_precision:
            # At zero, p_tail * softmax(tail) = p_full[tail]. Fuse this
            # product BEFORE the bf16 cast. Even fp32 regrouping of the
            # partition can move individual VJP seeds across bf16 midpoints.
            nll = rewrite_nll(logits, rewriting)
            if not rome:
                current = logits[-1:, pos[-1]].float().log_softmax(-1)
                nll = nll + hp.kl_factor * F.kl_div(ref[None], current, log_target=True, reduction="batchmean")
            g = torch.stack(torch.autograd.grad(nll, leaves, retain_graph=True))
            # In ROME the native shared delta is cast BEFORE expanding to the batch.
            joint = g.to(down(model, 0).weight.dtype).sum(1).float() if rome else g.sum(1)
        jac = jacobian(f, leaves, batch, offsets, length)
    train = Training(f.detach(), jac, f.new_tensor(weights[:-1]), norm, base, ids,
                     joint if low_precision else None)
    stats = dict(max_target_len=length, row_backwards=(k+1)*length,
                 joint_backwards=int(joint is not None))
    return train, stats


def relative_error(approx, true):
    return float((approx-true).norm() / true.norm().clamp_min(1e-30))


def gram_sgd(f0, gram, loss, lr, steps, l2=0.):
    """Linearized dense SGD on loss(f) + l2/2 * ||delta||², from zero."""
    shift = torch.zeros_like(f0)
    for _ in range(steps):
        with torch.enable_grad():
            f = (f0 + shift).detach().requires_grad_()
            grad = torch.autograd.grad(loss(f), f)[0]
        shift = (1 - lr*l2)*shift - lr*(gram @ grad)
    return f0 + shift
