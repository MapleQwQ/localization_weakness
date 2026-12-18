"""Seven editor forecasts at the unedited checkpoint. See rank_one for ROME and AlphaEdit."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from ..editors.rome_editor import rewrite_batch
from ..model_utils import (
    device_of,
    encode_completion,
    freeze_model,
    get_layer_module,
    get_num_layers,
    hidden,
    module_hook,
    tokenize,
)
from ..weight_guard import WeightGuard
from . import dynamics
from . import editors as ed
from .bank import EXAMPLES, contexts
from .core import locate_subject_last, nullable, profile
from .covariance import clock, dual

BLOCK = "block"


@dataclass
class Action:
    # Modules are stacked along their feature dimension. Bank and positive
    # displacements have a common feature axis, even with grouped-query attention.
    positive: torch.Tensor  # P x 3 x D
    bank: torch.Tensor  # P x 144 x D
    shift: torch.Tensor  # P x 3, contraction over ALL causal tokens
    command: torch.Tensor | None = None

    def components(self, margins):
        norm = self.positive[:, 0].double().norm(dim=-1)
        unit = self.positive[:, 0].double() / norm.clamp_min(torch.finfo(torch.float64).tiny)[:, None]
        a = torch.ones_like(norm)
        if self.command is not None:
            scale = self.command.double().norm(dim=-1)
            a = torch.where(scale > 0, norm / scale, 0.0)
        phi = (self.positive.double() @ unit[..., None]).squeeze(-1)
        bank = self.bank.double().unflatten(1, (48, 3))
        # Translate before projection so constant features give exact zeros.
        noise = torch.einsum("lmqd,ld->lmq", bank - bank[:, :, :1], unit)
        sigma = (noise - noise.mean(-1, keepdim=True)).square().mean((1, 2)).sqrt()
        gain = (margins + self.shift).double().sigmoid().mean(-1)
        return tuple(x.detach().cpu().numpy() for x in (a, phi, sigma, gain))


def sites(configs):
    return tuple(dict.fromkeys((*configs["LoRA"].modules, *configs["PMET"].modules, BLOCK)))


@contextmanager
def trace(model, configs):
    """Index by site name and physical layer, independent of module execution order."""
    depth = get_num_layers(model)
    inputs = {m: [None] * depth for m in sites(configs)}
    outputs = {m: [None] * depth for m in inputs}
    with ExitStack() as stack:
        for i in range(depth):
            block = get_layer_module(model, i)
            for m, buffers in inputs.items():

                def capture(module, args, output, i=i, m=m, buffers=buffers):
                    buffers[i] = args[0].detach()
                    outputs[m][i] = hidden(output).requires_grad_(True)

                stack.enter_context(module_hook(block if m == BLOCK else block.get_submodule(m), capture))
        yield inputs, outputs


def vjp(value, outputs, retain=False):
    flat = [h for layers in outputs.values() for h in layers]
    grads = iter(torch.autograd.grad(value, flat, retain_graph=retain))
    return {m: torch.stack([next(grads) for _ in layers]).float() for m, layers in outputs.items()}


@dataclass
class Bank:
    keys: dict
    blocks: dict
    last: torch.Tensor


@torch.no_grad()
def capture_bank(model, tok, configs):
    prompts = [q for _, q in EXAMPLES]
    batch = tokenize(tok, model, prompts, padding=True, padding_side="right")
    subject = [locate_subject_last(tok, q, s) for s, q in EXAMPLES]
    last = batch.attention_mask.sum(1) - 1
    rows = torch.arange(len(prompts), device=last.device)
    keys = {m: [] for m in sites(configs) if m != BLOCK}
    with ExitStack() as stack:
        for i in range(get_num_layers(model)):
            for m, buffers in keys.items():

                def capture(module, args, buffers=buffers):
                    buffers.append(args[0][rows, subject].float())

                stack.enter_context(
                    module_hook(get_layer_module(model, i).get_submodule(m), capture, pre=True)
                )
        blocks = ed.block_data(model, tok, prompts, range(get_num_layers(model)), batch=batch)
    return Bank({m: torch.stack(v) for m, v in keys.items()}, blocks, last)


@dataclass
class Origin:
    f: torch.Tensor
    x: dict
    g: dict
    residual: dict
    keys: torch.Tensor
    joint: torch.Tensor
    norms: torch.Tensor
    lengths: tuple


def layout(rewriting):
    """Return row-to-prompt indices, prediction columns and one key row per prompt."""
    lengths = tuple(ids.size(1) - start for ids, start in rewriting)
    if not lengths or min(lengths) <= 0:
        raise ValueError("Expected nonempty continuations")
    owners, columns, first, weights = [], [], [], []
    for b, ((_, start), n) in enumerate(zip(rewriting, lengths, strict=True)):
        first.append(len(owners))
        owners.extend([b] * n)
        columns.extend(range(start - 1, start - 1 + n))
        weights.extend([1 / (len(lengths) * n)] * n)
    return lengths, owners, columns, first, weights


@torch.enable_grad()
def extract(model, tok, req, configs, templates):
    """Independent rows for every prompt/target offset and one final KL row.
    All editors share eight origin VJPs. Only bare offsets enter the direct edits.
    """
    batch = ed.training_batch(model, tok, req, templates)
    lengths, owners, cols, first, weights = layout(batch.rewriting)
    n = lengths[0]
    owners.append(len(lengths))
    cols.append(batch.positions[-1])
    rows = torch.arange(len(owners), device=device_of(model))
    inputs = {k: batch.inputs[k][owners] for k in ("input_ids", "attention_mask")}
    y = inputs["input_ids"][rows[:-1], [j + 1 for j in cols[:-1]]]
    positions = [batch.positions[b] for b in owners]
    last = batch.rewriting[0][1] - 1
    stop = batch.rewriting[0][0].size(1)
    modules = configs["PMET"].modules
    down = modules[1]
    with freeze_model(model), trace(model, configs) as (raw, outputs):
        logits = model(**inputs, use_cache=False).logits[rows, cols].float()
        f, ids = dynamics.compress(logits, torch.nn.functional.pad(y, (0, 1), value=-1))
        x = {m: torch.stack([h[0, :stop] for h in raw[m]]).float() for m in {*configs["LoRA"].modules, down}}
        keys = ed.pooled(torch.stack([h[first, batch.positions[:-1]] for h in raw[down]]).float())

        def norms(m, pos):
            return torch.stack([h[0, pos].detach() for h in outputs[m]]).float().norm(dim=-1).clamp_min(1e-12)

        g = {m: [] for m in x}
        jac = {m: [] for m in (*modules, BLOCK)}
        unke = []
        for c in range(8):
            grad = vjp(f[:, c].sum(), outputs, retain=c < 7)
            for m, group in g.items():
                group.append(grad[m][:, :n, :stop].clone())
            for m, group in jac.items():
                group.append(grad[m][:, rows, positions])
            unke.append(grad[BLOCK][:, :n, last].clone())
        g = {m: torch.stack(gs, 2).flatten(1, 2) for m, gs in g.items()}
    f = f.detach()
    base = f[-1].log_softmax(-1)
    residual = {}
    residual["window"] = dynamics.Training(
        f, torch.stack(jac[BLOCK], 2), f.new_tensor(weights), norms(BLOCK, positions[0]), base, ids
    )
    u = torch.stack(unke, 2)
    residual["UnKE-k10"] = dynamics.Training(
        torch.cat((f[:n], f[-1:])),
        torch.cat((u, torch.zeros_like(u[:, :1])), 1),
        f.new_full((n,), 1 / n),
        norms(BLOCK, last),
        base,
        torch.cat((ids[:n], ids[-1:])),
    )
    joint = torch.stack([torch.stack(jac[m], 2) for m in modules], 3)
    return Origin(
        f[:n], x, g, residual, keys, joint, torch.stack([norms(m, positions[0]) for m in modules], 1), lengths
    )


def prompt_means(lp, lengths):
    """PMET per-prompt target NLL and best individual log probability (exclude tail)."""

    def means(x):
        return torch.stack([v.mean(1) for v in x.split(lengths, 1)], 1)

    return means(-lp[:, :-1, 0]), means(lp[:, :-1, :-1].amax(-1))


def pmet_command(origin, hp):
    train = origin.residual["window"]

    def objective(z, step):
        lp = (train.f + torch.einsum("lpcmd,lmd->lpc", origin.joint, z)).log_softmax(-1)
        kl = dynamics.kl(lp[:, -1], train.base) if step else z.new_zeros(len(z))
        return *prompt_means(lp, origin.lengths), kl

    z = train.f.new_zeros(len(origin.keys), 2, origin.joint.size(-1), requires_grad=True)
    return ed.joint_adam(hp, z, origin.norms, objective)[:, 1]


@dataclass
class Probes:
    x: dict
    g: dict
    pos: dict
    bank: dict
    margins: torch.Tensor
    batch: dict

    def action(self, m, apply):
        shift = apply(self.x[m])
        pos = shift[:, range(3), self.pos[m]]
        return Action(pos, apply(self.bank[m]), (self.g[m] * shift).sum((-1, -2)))


@torch.enable_grad()
def deployment(model, tok, req, hp, bank):
    prompts = contexts(req.prompt)
    encoded = [encode_completion(tok, model, p, req.target) for p in prompts]
    subject = [locate_subject_last(tok, p, req.subject) for p in prompts]
    last = [start - 1 for _, start in encoded]
    batch = rewrite_batch(tok, encoded)
    with freeze_model(model), trace(model, hp) as (raw, outputs):
        z = model(**batch).logits
        margins = []
        for b, (ids, start) in enumerate(encoded):
            y = ids[0, start:, None]
            f = z[b, start - 1 : ids.size(1) - 1].float()
            rival = f.detach().scatter(1, y, -torch.inf).argmax(-1, keepdim=True)
            margins.append((f.gather(1, y) - f.gather(1, rival)).flatten().min(0).values)
        margins = torch.stack(margins)
        g = vjp(margins.sum(), outputs)
        x = {m: torch.stack(layers).float() for m, layers in raw.items()}
    return Probes(x, g, {m: last if m == BLOCK else subject for m in raw}, bank.keys, margins.detach(), batch)


@torch.no_grad()
def _adam_layer(f, x, g, probes, m, hp):
    # Only one O x I parameter and its optimizer state live at a time.
    delta = x.new_zeros(g.size(-1), x.size(-1))
    opt = torch.optim.Adam([delta], lr=hp.ft_lr, betas=(0.9, 0.999), eps=1e-8, fused=delta.is_cuda)

    def deploy():
        return probes.action(m, lambda v: v @ delta.T)

    for step in range(hp.ft_steps):
        shift = torch.einsum("cto,to->c", g, x @ delta.T)
        logp = (f + shift.view_as(f)).log_softmax(-1)
        if -logp[:, 0].mean() < hp.ft_stop:
            break
        grad = logp.exp()
        grad[:, 0] -= 1
        left = torch.einsum("c,cto->to", grad.flatten() / len(f), g)
        delta.grad = left.T @ x
        opt.step()
        opt.zero_grad(set_to_none=True)
    return deploy()


def _stack(actions):
    return Action(
        *(torch.cat([getattr(a, field) for a in actions]) for field in ("positive", "bank", "shift"))
    )


def ft_adam_action(origin, probes, hp):
    """Return the stopped Adam action in physical layer order."""
    m = hp.modules[1]
    final = []
    for i, (x, g) in enumerate(zip(origin.x[m], origin.g[m], strict=True)):

        def one(field, i=i):
            return {m: field[m][i : i + 1]}

        local = Probes(
            one(probes.x), one(probes.g), probes.pos, one(probes.bank), probes.margins, probes.batch
        )
        stop = _adam_layer(origin.f, x, g, local, m, hp)
        final.append(stop)
    return _stack(final)


@torch.enable_grad()
def lora_action(origin, probes, hp, case_id):
    """Factor-space Adam on f0 + sum_m J_m vec(scale B_m A_m), B0=0.

    Retain A and B explicitly. This accounts for the changing tangent after
    B moves, without forming a single dense effective weight or Jacobian.
    """
    ms = hp.modules
    x, g = origin.x, origin.g
    rng = torch.Generator(device=origin.f.device).manual_seed(ed.seed("dropout", case_id))
    initial = ed.init_lora(hp, [x[m].size(-1) for m in ms], origin.f.device, case_id)
    depth = len(x[ms[0]])
    a = {m: v.repeat(depth, 1, 1).requires_grad_() for m, v in zip(ms, initial, strict=True)}
    b = {m: origin.f.new_zeros((depth, g[m].size(-1), hp.rank), requires_grad=True) for m in ms}
    opt = torch.optim.Adam([*a.values(), *b.values()], lr=hp.lora_lr)

    def apply(m, v):
        out = v.flatten(1, -2) @ a[m].mT @ b[m].mT
        return out.view(*v.shape[:-1], -1) * (hp.alpha / hp.rank)

    active = torch.ones(depth, dtype=torch.bool, device=origin.f.device)
    params = [*a.values(), *b.values()]
    for _ in range(hp.lora_steps):
        opt.zero_grad(set_to_none=True)
        shift = sum(torch.einsum("lcto,lto->lc", g[m], apply(m, ed.lora_dropout(x[m], hp, rng))) for m in ms)
        pred = origin.f + shift.view(depth, *origin.f.shape)
        loss = -pred.log_softmax(-1)[:, :, 0].mean(1)
        active &= loss.detach() >= hp.ft_stop
        (loss * active).sum().backward()
        before = [p.detach().clone() for p in params]
        opt.step()
        with torch.no_grad():
            for p, old in zip(params, before, strict=True):
                p.copy_(torch.where(active[:, None, None], p, old))
    with torch.no_grad():
        actions = [probes.action(m, lambda v, m=m: apply(m, v)) for m in ms]
        return Action(
            torch.cat([q.positive for q in actions], -1),
            torch.cat([q.bank for q in actions], -1),
            sum(q.shift for q in actions),
        )


def kn_action(probes, m, plan, vector):
    mask = vector.new_zeros(len(plan["local"]), probes.x[m].size(-1))
    for i, indices in enumerate(plan["local"]):
        mask[i, indices] = 1

    def apply(x):
        return torch.einsum("l...d,ld->l...", x, mask)[..., None] * vector

    return probes.action(m, apply)


def window_action(probes, m, duals, z, hp, editor):
    """Frozen-key additive residual forecast, with the native pass boundary gate."""
    command = z[hp.width - 1 :]
    response = torch.einsum("lqti,li->lqt", probes.x[m], duals)
    positive = response[:, range(3), probes.pos[m]]
    nuisance = torch.einsum("lbi,li->lb", probes.bank[m], duals)
    adj = torch.einsum("lqt,lqto->lqo", response, probes.g[m])
    delivered = torch.zeros_like(command)
    pos = bank = shift = 0
    nse = editor == "NSE"
    for _ in range(hp.max_iterations - 1 if nse else 1):
        active = hp.gate(command - delivered)[:, None] if nse else 1
        for j in range(hp.width):
            span = slice(j, j + len(command))
            value = active * ed.share(command - delivered, hp.width - j, editor)
            pos = pos + positive[span, :, None] * value[:, None]
            bank = bank + nuisance[span, :, None] * value[:, None]
            delivered = pos[:, 0]
            shift = shift + torch.einsum("lqo,lo->lq", adj[span], value)
    return Action(pos, bank, shift, command)


@torch.no_grad()
def block_delta(block, data):
    args, kwargs, y = data
    return hidden(block(*args, **kwargs)).float() - y.float()


def unke_action(model, tok, req, hp, z, preservation, probes, bank, timing):
    """Guarded nonlinear k10 block forecast at fixed inputs, projected at prompt-last.
    Stage one and the downstream margin remain linearized. Real edits use 50 fit steps.
    """
    layers = range(get_num_layers(model))
    edits = ed.block_data(model, tok, [req.prompt], layers)
    batch = {k: v for k, v in probes.batch.items() if k != "use_cache"}
    positive = ed.block_data(model, tok, None, layers, batch=batch)
    rows = torch.arange(len(bank.last), device=z.device)
    actions = []
    start = clock(z.device)
    for i in layers:
        block = get_layer_module(model, i)
        args, kwargs, y = edits[i]
        y[0, -1] = (y[0, -1].float() + z[i]).to(y)
        with (
            WeightGuard(
                block, [n for n, _ in block.named_parameters()], allow_zero=True, device_snapshot=True
            ),
            freeze_model(block),
            torch.enable_grad(),
        ):
            ed.fit_block(block, (args, kwargs, y), preservation[i], hp, hp.local_steps)
            delta = block_delta(block, positive[i])
            noise = block_delta(block, bank.blocks[i])
            shift = (probes.g[BLOCK][i] * delta).sum((-1, -2))
            actions.append(
                Action(delta[range(3), probes.pos[BLOCK]][None], noise[rows, bank.last][None], shift[None])
            )
    timing["local_fit_s"] = clock(z.device) - start
    action = _stack(actions)
    action.command = z
    return action


def command(train, hp):
    # KL is stationary at the origin. Use the unregularized initial derivative.
    train.origin = train.gradient(hp, "rome", raw=True)
    states, _ = dynamics.rollout(train, hp, "alphaedit", (1,), horizon=hp.v_num_grad_steps - 1)
    return states[-1]


def locate(model, tok, req, configs, bank, moments, templates, preservation, plan=None):
    """Profile each editor separately. Shared extraction is charged once per request."""
    if locate_subject_last(tok, req.prompt, req.subject) is None:
        return {e: {"status": "unsupported_missing_subject", "anchor": None} for e in configs}
    device = device_of(model)
    start = clock(device)
    origin = extract(model, tok, req, configs, templates)
    probes = deployment(model, tok, req, configs, bank)
    shared = clock(device) - start
    result, solved = {}, {}
    for name, hp in configs.items():
        timing = {
            "shared_s": shared,
            "local_fit_s": 0.0,
            "submatrix_s": 0.0,
            "cholesky_s": 0.0,
            "dual_s": 0.0,
        }
        reused = 0.0
        start = clock(device)
        if name == "FT":
            action = ft_adam_action(origin, probes, hp)
        elif name == "LoRA":
            action = lora_action(origin, probes, hp, req.id)
        elif name == "UnKE-k10":
            z = command(origin.residual[name], hp)
            action = unke_action(model, tok, req, hp, z, preservation, probes, bank, timing)
        elif name == "KN":
            if plan is None:
                plan = ed.kn_plan(model, tok, req, hp)
            action = kn_action(probes, hp.modules[1], plan, ed.kn_vector(model, tok, req, plan))
        elif name in ("MEMIT", "PMET", "NSE"):
            z = pmet_command(origin, hp) if name == "PMET" else command(origin.residual["window"], hp)
            key = hp.mass, hp.mom2
            if key not in solved:
                begin = clock(device)
                pairs = [dual(moment, k, hp, timing) for moment, k in zip(moments, origin.keys, strict=True)]
                ds, qs = (torch.stack(x) for x in zip(*pairs))
                solved[key] = ds, qs, clock(device) - begin
            else:
                reused = solved[key][2]
            ds, qs, timing["dual_s"] = solved[key]
            action = window_action(probes, hp.modules[1], ds, z, hp, name)
        else:
            raise ValueError(name)
        a, phi, sigma, gain = action.components(probes.margins)
        if name == "KN":
            a = np.array([float(bool(indices)) for indices in plan["local"]])
        row = profile(a, phi, sigma, gain)
        if name in ("MEMIT", "PMET", "NSE"):
            row["q"] = nullable(qs.cpu().numpy())
        timing["solver_s"] = clock(device) - start + reused
        timing["reused_dual_s"] = reused
        result[name] = dict(**row, timing=timing)
        del action
    return result
