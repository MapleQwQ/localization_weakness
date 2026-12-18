"""One W0 query graph, one all-site VJP per scalar, shared by every operator."""
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Sequence

import torch

from ..method_v9.trajectory import clock
from ..model_utils import encode_completion, freeze_model, module_hook
from .adapters import EditorDisplacement
from .probes import demos


def margin(logits, labels):
    index = labels.unsqueeze(-1)
    target = logits.gather(-1, index).squeeze(-1)
    others = logits.scatter(-1, index, -torch.inf)
    return target - others.logsumexp(-1)


def rademacher(states, count=8, seed=42):
    """IID signs on the flattened token x hidden space, common across layers.

    Repeating a single d-vector across tokens would introduce cross terms.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(2, (count, *states.shape), generator=gen)
    return signs.to(states).mul_(2).sub_(1)


def _precision(t):
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _forward(model, ids, start):
    # Input to the unembedding is the normalized final residual on all three
    # architectures. Omit the last answer token; position start-1 predicts y1.
    states = []

    def save(module, inputs):
        states.append(inputs[0])

    with module_hook(model.lm_head, save, pre=True):
        z = model(input_ids=ids[:, :-1], use_cache=False).logits
    h, = states
    return _precision(z[0, start - 1:]), _precision(h[0, start - 1:])


@dataclass(frozen=True)
class Teacher:
    vector: torch.Tensor
    diagnostics: dict


@torch.no_grad()
def teacher(model, tokenizer, request, old, q):
    suffix = tokenizer(" " + q, add_special_tokens=False, return_tensors="pt").input_ids
    states, logp, starts, answers = [], [], [], []
    aligned = True
    for prompt in demos(request.prompt, request.target, old, q):
        ids, start = encode_completion(tokenizer, model, prompt, request.target)
        starts.append(start - 1)
        aligned &= torch.equal(ids[:, start - suffix.size(1):start].cpu(), suffix)
        y = ids[0, start:]
        answers.append(y)
        z, h = _forward(model, ids, start)
        logp.append(float(z.log_softmax(-1).gather(-1, y[:, None]).sum()))
        states.append(h)
    aligned &= torch.equal(answers[0], answers[1])
    diag = dict(aligned=aligned, first_prediction_positions=starts, tokens=len(answers[0]),
                logp_pos=logp[0], logp_neg=logp[1], informative=aligned and logp[0] > logp[1])
    if not aligned:
        raise ValueError(f"Unaligned teacher query suffix for {request.id}: {diag}")
    return Teacher(states[0] - states[1], diag)


def measure(model, tokenizer, q, answer, operators: Sequence[Sequence[EditorDisplacement]],
            *, target=None, crt=True):
    """Produce compact arrays [operator, candidate, (token or projection)].

    A missing CRT target denotes a preservation query with exactly zero teacher.
    """
    start_time = clock(model)
    ids, start = encode_completion(tokenizer, model, q, answer)
    keys, outputs = {}, {}
    sites = dict.fromkeys(site for group in operators for op in group for site in op.sites)

    def hook(site):
        def capture(module, inputs, output):
            if site in outputs:
                raise ValueError(f"Shared module invoked twice: {site}")
            keys[site] = _precision(inputs[0].detach())
            # The earliest frozen projection has no autograd history yet.
            outputs[site] = output.requires_grad_(True)
        return capture

    def vjp(scalar, retain=True):
        gradients = torch.autograd.grad(scalar, tuple(outputs.values()), retain_graph=retain)
        pairs = {site: (keys[site], _precision(g)) for site, g in zip(outputs, gradients, strict=True)}
        return torch.stack([torch.stack([op.contract(pairs) for op in group]) for group in operators])

    with torch.enable_grad(), freeze_model(model), ExitStack() as hooks:
        for site in sites:
            hooks.enter_context(module_hook(model.get_submodule(site), hook(site)))
        z, h = _forward(model, ids, start)
        ready = clock(model)
        m = margin(z, ids[0, start:])
        a = torch.stack([vjp(mj) for mj in m], dim=-1)
        arrays = dict(m=m.detach(), a=a)
        ecpt_end = clock(model)
        r4_end = ecpt_end
        if crt:
            if target is None:
                dot, t2 = torch.zeros_like(a[..., 0]), h.new_zeros(())
            else:
                if target.shape != h.shape:
                    raise ValueError("Mismatched answer prediction positions")
                dot, t2 = vjp((h * target).sum()), target.square().sum()
            directions = rademacher(h)
            projections = []
            for j, r in enumerate(directions, 1):
                projections.append(vjp((h * r).sum(), retain=j < len(directions)))
                if j == 4:
                    r4_end = clock(model)
            arrays.update(dot=dot, t2=t2, proj=torch.stack(projections, dim=-1))
        end = clock(model)
    return ({k: x.cpu().numpy() for k, x in arrays.items()},
            dict(forward=ready - start_time, ecpt=ecpt_end - ready,
                 crt_r4=r4_end - ecpt_end, crt=end - ecpt_end))
