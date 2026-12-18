"""Shared W0 derivatives. Only the probability core is exact for a finite sign sample."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Sequence

import torch

from ..model_utils import device_of, encode_completion, freeze_model, last_token_logits, module_hook
from .adapters import Capture, EditorDisplacement
from .functional import _precision, margin, rademacher

Operators = Sequence[Sequence[EditorDisplacement]]


@contextmanager
def graph(model, operators: Operators):
    """Expose a scalar-to-all-sites VJP, with no parameter gradients."""
    keys, outputs = {}, {}

    def hook(site):
        def save(module, inputs, output):
            if site in outputs:
                raise ValueError(f"Shared module invoked twice: {site}")
            keys[site] = _precision(inputs[0].detach())
            outputs[site] = output.requires_grad_(True)
        return save

    def vjp(scalar):
        grads = torch.autograd.grad(scalar, tuple(outputs.values()), retain_graph=True)
        return {s: (keys[s], _precision(g)) for s, g in zip(outputs, grads, strict=True)}

    with torch.enable_grad(), freeze_model(model), ExitStack() as stack:
        sites = dict.fromkeys(s for group in operators for op in group for s in op.sites)
        for site in sites:
            stack.enter_context(module_hook(model.get_submodule(site), hook(site)))
        yield vjp


def contract(pairs: Capture, operators: Operators):
    return torch.stack([torch.stack([op.contract(pairs) for op in group]) for group in operators])


def numpy_fields(**fields):
    return {k: v.detach().cpu().numpy() for k, v in fields.items()}


def positive(model, tokenizer, prompt, target, operators):
    ids, start = encode_completion(tokenizer, model, prompt, target)
    with graph(model, operators) as vjp:
        z = model(input_ids=ids[:, :-1], use_cache=False).logits
        m = margin(_precision(z[0, start-1:]), ids[0, start:])
        a = torch.stack([contract(vjp(t), operators) for t in m], dim=-1)
        return numpy_fields(m=m, a=a, tokens=ids[0, start:])


@dataclass
class Fisher:
    """Detached VJPs can be reused across requests for the fixed background bank."""
    base: dict
    mean: Capture
    top: list[Capture]
    tail: list[Capture]
    extra: Capture | None
    new_index: int | None
    conditional: bool

    def measure(self, operators: Operators):
        h = torch.stack([contract(c, operators) for c in self.top])
        mu = contract(self.mean, operators)
        p = self.base["p_old"]
        if self.conditional:
            # Here 'mean' excludes the greedy token to avoid catastrophic
            # subtraction in (h_old - mu)/(1-p) near saturation.
            old = h[0] - mu
            centered = (h - h[0]) + self.base["rest"] * old
        else:
            centered = h - mu
            old = centered[0] / (1 - p)
        core = (self.base["top_p"][:, None, None] * centered.square()).sum(0)
        energy = core
        if self.tail:
            samples = torch.stack([contract(c, operators) for c in self.tail])
            energy = core + samples.square().mean(0)
        fields = dict(self.base, a_old=old, energy=energy, core=core,
                      binary_fisher=p * self.base["rest"] * old.square())
        if self.new_index is not None:
            if self.extra is None:
                delta = centered[self.new_index]
            else:
                h_new = contract(self.extra, operators)
                delta = h_new - h[0] + centered[0] if self.conditional else h_new - mu
            fields["a_new"] = delta / (1 - self.base["p_new"])
        return numpy_fields(**fields)


def linearize(z, vjp, *, target=None, top_m=4, k_rad=4, seed=42):
    """Apply vjp to 1 + M + K scalars, plus a possible out-of-core target.

    Detached probabilities make the tail projection's derivative
    sum_R sign_v sqrt(p_v) (h_v - mu). Squaring and averaging cancels
    off-diagonal terms in expectation, regardless of top mass.
    """
    if top_m < 1 or k_rad < 1:
        raise ValueError("Positive core size and sign count required")
    z = _precision(z)
    logits = z.detach()
    p = logits.softmax(0)
    old = logits.argmax()
    others = logits.scatter(0, old[None], -torch.inf)
    # topk alone can break ties differently from greedy argmax.
    top = torch.cat((old[None], others.topk(min(top_m, len(z)) - 1).indices))
    m_old = logits[old] - others.logsumexp(0)
    rest = torch.sigmoid(-m_old)
    base = dict(old_id=old, p_old=p[old], m_old=m_old, rest=rest, top_p=p[top])
    index = extra = None
    if target is not None:
        y = torch.as_tensor(target, device=z.device)
        base.update(new_id=y, p_new=p[y], m_new=margin(logits, y))
        tokens = top.tolist()
        if target in tokens:
            index = tokens.index(target)
        else:
            index, extra = len(tokens), vjp(z[y])

    mean = p @ z
    conditional = bool(p[old] > .9)
    mean_pairs = vjp(others.softmax(0) @ z if conditional else mean)
    core = [vjp(value) for value in z[top].unbind()]
    tail = []
    if len(top) < len(z):
        root = p.scatter(0, top, 0.).sqrt()
        signs = rademacher(root, count=k_rad, seed=seed)
        projected = (signs * root) @ (z - mean)
        tail = [vjp(value) for value in projected.unbind()]
    return Fisher(base, mean_pairs, core, tail, extra, index, conditional)


def preservation(model, tokenizer, prompt, operators, *, exclude=None, intrusion=False,
                 seed=42, bank=None, top_m=4, k_rad=4):
    """bank is local to one frozen model and its background prompts."""
    if bank is not None and prompt in bank:
        return bank[prompt].measure(operators)
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device_of(model))
    with graph(model, operators) as vjp:
        z = last_token_logits(model, input_ids=ids)[0]
        if exclude is not None and int(z.detach().argmax()) == exclude:
            return None
        fisher = linearize(z, vjp, target=exclude if intrusion else None,
                           seed=seed, top_m=top_m, k_rad=k_rad)
    if bank is not None:
        bank[prompt] = fisher
    return fisher.measure(operators)
