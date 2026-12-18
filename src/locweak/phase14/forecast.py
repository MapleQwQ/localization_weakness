"""Materialize only the chosen W0 action. Never serialize displacements."""

from dataclasses import dataclass

import torch

from ..dsv_prod import adapters as ds
from ..dsv_prod import covariance, dynamics, rank_one
from ..dsv_prod import editors as ed
from ..model_utils import (
    freeze_model,
    get_layer_module,
    get_layer_name,
    get_mlp_down_proj_name,
    get_num_layers,
)
from ..types import LocalizationResult
from ..weight_guard import WeightGuard


def down_name(model, i):
    return get_mlp_down_proj_name(model, i) + ".weight"


@torch.no_grad()
def diff(model, originals):
    return {
        name: model.get_parameter(name).float() - w.float()
        for name, w in originals.items()
    }


class GateTrace:
    """Observe actual pass-boundary decisions without changing ed.write_window."""

    def __init__(self, hp):
        self.hp = hp
        self.events = []

    def __getattr__(self, key):
        return getattr(self.hp, key)

    def gate(self, residual):
        active = self.hp.gate(residual)
        self.events.append(bool(active))
        return active


def real(model, tok, req, editor, p, hp, **resources):
    trace = GateTrace(hp) if editor == "NSE" else None
    with ed.edit(model, tok, req, editor, p, trace or hp, **resources) as guard:
        delta = diff(model, guard.originals)
    if not guard.weight_restored:
        raise AssertionError("Real action restoration failed")
    return delta, trace.events if trace else []


def rank_pair(model, tok, req, editor, p):
    hp = editor.hparams
    kind = editor.name.lower()
    cache = editor.w0_cache(model, tok, req, range(get_num_layers(model)))
    d = rank_one.direction(cache, p, hp, kind)
    train, _ = dynamics.rank_training(model, tok, req, kind, hp, cache)
    v = dynamics.rollout(train, hp, kind, (20,), horizon=20)[0][-1, p]
    name = down_name(model, p)
    proxy = {name: torch.outer(v, d)}
    original = {name: model.get_parameter(name).detach().clone()}
    with editor.edit(
        model,
        tok,
        req,
        LocalizationResult("DSV", (p,)),
        allow_zero=True,
        device_snapshot=True,
    ) as record:
        actual = diff(model, original)
    if not record.weight_restored:
        raise AssertionError("Rank-one restoration failed")
    return proxy, actual


@dataclass
class IdentityProbe:
    """Lazy basis probe for adapter.apply(I). Avoid allocating I or all layers' B @ A."""

    layer: int
    shape: tuple
    right: torch.Tensor | None = None

    def flatten(self, start, end):
        if (start, end) != (1, -2):
            raise ValueError("Unexpected adapter layout")
        return self

    def __matmul__(self, matrix):
        if matrix.ndim == 2:  # FT applies I @ delta.T at a single site
            return matrix
        if self.right is None:  # LoRA applies I @ A.T @ B.T
            return IdentityProbe(self.layer, self.shape, matrix[self.layer])
        return self.right @ matrix[self.layer]


class DirectProbe:
    def __init__(self, origin, p):
        self.origin = origin
        self.p = p
        self.weights = {}

    def action(self, m, apply):
        n = self.origin.x[m].size(-1)
        update = apply(IdentityProbe(self.p, (1, n, n))).reshape(n, -1).T.contiguous()
        self.weights[m] = update
        # lora_action concatenates probe summaries after calling apply for both sites.
        empty = update.new_empty(0)
        return ds.Action(empty, empty, empty)


def direct(origin, editor, hp, p, case):
    probe = DirectProbe(origin, p)
    if editor == "FT":
        m = hp.modules[1]
        ds._adam_layer(origin.f, origin.x[m][p], origin.g[m][p], probe, m, hp)
    elif editor == "LoRA":
        ds.lora_action(origin, probe, hp, case)
    else:
        raise ValueError(editor)
    return probe.weights


def window(model, editor, p, hp, origin, probes, moments):
    z = (
        ds.pmet_command(origin, hp)
        if editor == "PMET"
        else ds.command(origin.residual["window"], hp)
    )
    layers = hp.layers(p, len(z))
    m = hp.modules[1]
    duals = torch.zeros_like(origin.keys)
    for i in layers:
        duals[i] = covariance.dual(moments[i], origin.keys[i], hp)[0]
    response = torch.einsum("lqti,li->lqt", probes.x[m], duals)
    cmd = z[layers[-1]]
    delivered = torch.zeros_like(cmd)
    changes = {
        down_name(model, i): torch.zeros_like(
            ed.down(model, i).weight, dtype=torch.float32
        )
        for i in layers
    }
    gates = []
    for _ in range(hp.max_iterations - 1 if editor == "NSE" else 1):
        if editor == "NSE":
            gates.append(bool(hp.gate(cmd - delivered)))
            if not gates[-1]:
                break
        for j, i in enumerate(layers):
            value = ed.share(cmd - delivered, hp.width - j, editor)
            changes[down_name(model, i)].add_(torch.outer(value, duals[i]))
            delivered = delivered + response[i, 0, probes.pos[m][0]] * value
    return changes, gates


def proxy(model, tok, req, editor, p, hp, origin, probes, moments, plan, preservation):
    prefix = get_layer_name(model, p)
    if editor in ("FT", "LoRA"):
        weights = direct(origin, editor, hp, p, req.id)
        return {f"{prefix}.{m}.weight": w for m, w in weights.items()}, []
    if editor == "KN":
        v = ed.kn_vector(model, tok, req, plan)
        delta = torch.zeros_like(ed.down(model, p).weight, dtype=torch.float32)
        delta[:, plan["local"][p]] = v[:, None]
        return {down_name(model, p): delta}, []
    if editor == "UnKE-k10":
        z = ds.command(origin.residual[editor], hp)
        block = get_layer_module(model, p)
        args, kwargs, y = ed.block_data(model, tok, [req.prompt], [p])[p]
        y[0, -1] = (y[0, -1].float() + z[p]).to(y)
        names = [f"{prefix}.{n}" for n, _ in block.named_parameters()]
        with (
            WeightGuard(model, names, allow_zero=True, device_snapshot=True) as guard,
            freeze_model(block),
        ):
            ed.fit_block(block, (args, kwargs, y), preservation[p], hp, hp.local_steps)
            delta = diff(model, guard.originals)
        if not guard.weight_restored:
            raise AssertionError("UnKE restoration failed")
        return delta, []
    return window(model, editor, p, hp, origin, probes, moments)


def nse_audit(pred, actual, proxy_gates, real_gates):
    confusion = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    for a, b in zip(proxy_gates, real_gates):
        confusion[("T" if a == b else "F") + ("P" if a else "N")] += 1
    union = intersection = 0
    for name, x in pred.items():
        a, b = x.ne(0).any(0), actual[name].ne(0).any(0)
        union += int((a | b).sum())
        intersection += int((a & b).sum())
    return {
        "proxy": proxy_gates,
        "real": real_gates,
        "gate_confusion": confusion,
        "support_union": union,
        "support_intersection": intersection,
        "jaccard": intersection / union if union else None,
    }
