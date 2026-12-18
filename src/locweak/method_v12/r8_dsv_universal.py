"""Step 6. All actions are local first variations at the same unedited checkpoint."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from ..editors.rome_editor import rewrite_batch
from ..model_utils import (device_of, encode_completion, freeze_model, get_layer_module,
                           get_num_layers, hidden, module_hook, subject_tokens, tokenize)
from . import r6_surrogate as r6
from . import r8_editors as ed
from .r3_bank import contexts
from .r5_rtep import adjacency
from .r8_banks import WIKIBANK24_A, WIKIBANK24_B, pairs

WIKIBANK48 = WIKIBANK24_A + WIKIBANK24_B
EPS = 1e-12
BLOCK = "block"


def score_dsv(A, phi_pos, sigma_ctx, G_stop, *, smooth=True):
    """In physical anchor order. NaN marks an excluded placement, never imputed."""
    a, phi, sigma, gain = (np.asarray(x, float) for x in (A, phi_pos, sigma_ctx, G_stop))
    if sigma.ndim != 1 or phi.shape != (len(sigma), 3) or a.shape != sigma.shape or gain.shape != a.shape:
        raise ValueError("Expected [P,3] positive projections and three [P] vectors")
    if not all(np.isfinite(x).all() for x in (a, phi, sigma, gain)):
        raise FloatingPointError("Nonfinite local action")
    oriented = (np.sign(phi[:, :1]) * phi).min(-1)
    s = np.divide(oriented, sigma, out=np.full_like(sigma, np.nan), where=sigma > EPS)
    r = a * s * gain
    return adjacency(np.where(r >= 0, r, np.nan)) if smooth else r


def winner(scores):
    if not np.isfinite(scores).any():
        raise ValueError("No valid DSV placement")
    return int(np.nanargmax(scores))


@dataclass
class Action:
    # Modules are stacked along their feature dimension. Bank and positive
    # displacements have a common feature axis, even with grouped-query attention.
    positive: torch.Tensor   # P x 3 x D
    bank: torch.Tensor       # P x 144 x D
    shift: torch.Tensor      # P x 3, contraction over ALL causal tokens
    command: torch.Tensor | None = None

    def components(self, margins):
        norm = self.positive[:, 0].double().norm(dim=-1)
        unit = self.positive[:, 0].double() / norm.clamp_min(torch.finfo(torch.float64).tiny)[:, None]
        a = torch.ones_like(norm)
        if self.command is not None:
            scale = self.command.double().norm(dim=-1)
            a = torch.where(scale > 0, norm / scale, 0.)
        phi = (self.positive.double() @ unit[..., None]).squeeze(-1)
        bank = self.bank.double().unflatten(1, (48, 3))
        # Translate before projection so constant features give exact zeros.
        noise = torch.einsum("lmqd,ld->lmq", bank - bank[:, :, :1], unit)
        sigma = (noise - noise.mean(-1, keepdim=True)).square().mean((1, 2)).sqrt()
        gain = (margins + self.shift).double().sigmoid().mean(-1)
        return tuple(x.detach().cpu().numpy() for x in (a, phi, sigma, gain))


def sites(hp):
    return tuple(dict.fromkeys((*hp.modules, down_name(hp), BLOCK)))


def down_name(hp):
    return "mlp.fc_out" if "mlp.fc_out" in hp.modules else "mlp.down_proj"


@contextmanager
def trace(model, hp, *, grad=True):
    """Index by site name and physical layer, independent of module execution order."""
    depth = get_num_layers(model)
    inputs = {m: [None]*depth for m in sites(hp)}
    outputs = {m: [None]*depth for m in inputs}
    with ExitStack() as stack:
        for i in range(depth):
            block = get_layer_module(model, i)
            for m in inputs:
                def capture(module, args, output, i=i, m=m):
                    inputs[m][i] = args[0].detach()
                    if grad:
                        outputs[m][i] = hidden(output).requires_grad_(True)
                stack.enter_context(module_hook(block if m == BLOCK else block.get_submodule(m), capture))
        yield inputs, outputs


def vjp(value, outputs, retain=False):
    flat = [h for layers in outputs.values() for h in layers]
    grads = iter(torch.autograd.grad(value, flat, retain_graph=retain))
    return {m: torch.stack([next(grads) for _ in layers]).float() for m, layers in outputs.items()}


@torch.no_grad()
def capture_bank(model, tok, hp):
    examples = pairs(WIKIBANK48)
    prompts = [q for _, q in examples]
    batch = tokenize(tok, model, prompts, padding=True, padding_side="right")
    subject = [subject_tokens(tok, q, s)[-1] for s, q in examples]
    last = batch.attention_mask.sum(1) - 1
    rows = torch.arange(len(prompts), device=last.device)
    with trace(model, hp, grad=False) as (x, _):
        model.base_model(**batch, use_cache=False)
        return {m: torch.stack([h[rows, last if m == BLOCK else subject] for h in layers]).float()
                for m, layers in x.items()}


@dataclass
class Origin:
    f: torch.Tensor
    x: dict
    g: dict
    residual: dict
    keys: torch.Tensor


@torch.enable_grad()
def extract(model, tok, req, hp, templates):
    """One independent batch row per prediction, hence exactly eight shared VJPs.

    The bare rows supply FT, LoRA and UnKE. All rows supply MEMIT.
    Separating offsets prevents cross-token terms from a summed logit adjoint.
    """
    batch = ed.training_batch(model, tok, req, templates)
    indices = [(b, t-1, ids[0, t]) for b, (ids, start) in enumerate(batch.rewriting)
               for t in range(start, ids.size(1))]
    n = batch.rewriting[0][0].size(1) - batch.rewriting[0][1]
    indices.append((len(batch.prompts), batch.positions[-1], indices[0][2].new_tensor(-1)))
    b, col, y = zip(*indices)
    rows = torch.arange(len(b), device=device_of(model))
    inputs = {k: batch.inputs[k][list(b)] for k in ("input_ids", "attention_mask")}
    mem_pos = [batch.positions[i] for i in b]
    last = batch.rewriting[0][1]-1
    # Keep the final (causally unused) input token for exact mask alignment
    # with LoRA training, even when MEMIT's other rows require extra padding.
    stop = batch.rewriting[0][0].size(1)
    down = down_name(hp)
    with freeze_model(model), trace(model, hp) as (raw, outputs):
        logits = model(**inputs, use_cache=False).logits[rows, list(col)].float()
        f, ids = r6.compress(logits, torch.stack(y), k=7)
        x = {m: torch.stack([h[0, :stop] for h in layers]).float() for m, layers in raw.items()}
        keys = ed.pooled(torch.stack([h[rows[:-1:n], batch.positions[:-1]] for h in raw[down]], 0).float())
        h0 = torch.stack([h[0].detach() for h in outputs[BLOCK]]).float()
        g = {m: [] for m in raw if m != BLOCK}
        mem, unke = [], []
        for c in range(8):
            grad = vjp(f[:, c].sum(), outputs, retain=c < 7)
            for m in g:
                g[m].append(grad[m][:, :n, :stop].clone())
            mem.append(grad[BLOCK][:, rows, mem_pos])
            unke.append(grad[BLOCK][:, :n, last].clone())
        g = {m: torch.stack(gs, 2).flatten(1, 2) for m, gs in g.items()}
    f = f.detach()
    base = f[-1].log_softmax(-1)
    residual = {}
    for name, jac, pos in (("MEMIT", mem, mem_pos[0]), ("UnKE", unke, last)):
        # Training always reserves its last row for KL. UnKE has no KL loss.
        jac = torch.stack(jac, 2)
        if name == "UnKE":
            jac = torch.cat((jac, torch.zeros_like(jac[:, :1])), 1)
        size = jac.size(1)-1
        residual[name] = r6.Training(torch.cat((f[:size], f[-1:])), jac,
                                     f.new_full((size,), 1/size), h0[:, pos].norm(dim=-1).clamp_min(1e-12),
                                     base, torch.cat((ids[:size], ids[-1:])))
    return Origin(f[:n], x, g, residual, keys)


@dataclass
class Probes:
    x: dict
    g: dict
    pos: dict
    bank: dict
    margins: torch.Tensor

    def action(self, m, apply):
        shift = apply(self.x[m])
        pos = shift[:, range(3), self.pos[m]]
        return Action(pos, apply(self.bank[m]), (self.g[m] * shift).sum((-1, -2)))


@torch.enable_grad()
def deployment(model, tok, req, hp, bank):
    prompts = contexts(req.prompt)
    encoded = [encode_completion(tok, model, p, req.target) for p in prompts]
    subject = [subject_tokens(tok, p, req.subject)[-1] for p in prompts]
    last = [start - 1 for _, start in encoded]
    with freeze_model(model), trace(model, hp) as (raw, outputs):
        z = model(**rewrite_batch(tok, encoded)).logits
        margins = []
        for b, (ids, start) in enumerate(encoded):
            y = ids[0, start:, None]
            f = z[b, start-1:ids.size(1)-1].float()
            rival = f.detach().scatter(1, y, -torch.inf).argmax(-1, keepdim=True)
            margins.append((f.gather(1, y) - f.gather(1, rival)).flatten().min(0).values)
        margins = torch.stack(margins)
        g = vjp(margins.sum(), outputs)
        x = {m: torch.stack(layers).float() for m, layers in raw.items()}
    return Probes(x, g, {m: last if m == BLOCK else subject for m in raw}, bank, margins.detach())


def weight_gram(x, g):
    """Exact JJ^T. Sum token pairs *after* forming the Hadamard products.

    g[L,C,T,O], x[L,T,I]. Each logit derivative is sum_t g_ct x_t^T.
    """
    gram = 0
    for m, adj in g.items():
        projected = (x[m] @ x[m].mT)[:, None] @ adj
        gram = gram + projected.flatten(2) @ adj.flatten(2).mT
    return gram


def ft_actions(origin, probes, hp):
    m = down_name(hp)
    x, g, f = origin.x[m], origin.g[m], origin.f
    gram = weight_gram({m: x}, {m: g})
    coef = f.new_zeros((len(x), f.numel()))
    active = torch.ones(len(x), device=x.device, dtype=torch.bool)
    for step in range(hp.ft_steps):
        logits = f + (gram @ coef[..., None]).view(len(x), *f.shape)
        logp = logits.log_softmax(-1)
        active &= -logp[:, :, 0].mean(1) >= hp.ft_stop
        grad = logp.exp()
        grad[:, :, 0] -= 1
        coef -= hp.ft_lr * active[:, None] * grad.flatten(1) / len(f)
        if step in (0, hp.ft_steps-1):
            left = torch.einsum("lc,lcto->lto", coef, g)
            yield probes.action(m, lambda v: (v.flatten(1, -2) @ x.mT @ left).view(*v.shape[:-1], -1))


@torch.enable_grad()
def lora_actions(origin, probes, hp, case_id):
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

    for step in range(hp.lora_steps):
        opt.zero_grad(set_to_none=True)
        shift = sum(torch.einsum("lcto,lto->lc", g[m], apply(m, ed.lora_dropout(x[m], hp, rng)))
                    for m in ms)
        pred = origin.f + shift.view(depth, *origin.f.shape)
        (-pred.log_softmax(-1)[:, :, 0].mean(1).sum()).backward()
        opt.step()
        if step in (0, hp.lora_steps-1):
            with torch.no_grad():
                actions = [probes.action(m, lambda v: apply(m, v)) for m in ms]
                yield Action(torch.cat([q.positive for q in actions], -1),
                             torch.cat([q.bank for q in actions], -1), sum(q.shift for q in actions))


def memit_action(probes, m, duals, z, width):
    """Frozen-key, residual-distributed response. Recompute the remaining bare
    residual in the additive stream. For gain use each site's own full VJP.
    """
    count = len(z) - width + 1
    command = z[width-1:]
    response = torch.einsum("lqti,li->lqt", probes.x[m], duals)
    positive = response[:, range(3), probes.pos[m]]
    nuisance = torch.einsum("lbi,li->lb", probes.bank[m], duals)
    adj = torch.einsum("lqt,lqto->lqo", response, probes.g[m])
    delivered = torch.zeros_like(command)
    pos = bank = shift = 0
    for j in range(width):
        span = slice(j, j+count)
        value = (command - delivered) / (width-j)
        pos = pos + positive[span, :, None] * value[:, None]
        bank = bank + nuisance[span, :, None] * value[:, None]
        delivered = pos[:, 0]
        shift = shift + torch.einsum("lqo,lo->lq", adj[span], value)
    return Action(pos, bank, shift, command)


def fit_response(origin, preservation, probes):
    """Minimum-Frobenius linear block fit with the two native mean MSE terms.

    For Y with only its last edit row nonzero, X^+ Y is obtained from one
    column of the pseudoinverse. The background and other prompt tokens
    constrain this response without using an MLP or a covariance dual.
    """
    bg = torch.stack([preservation[i][0][0].flatten(0, 1) for i in range(len(preservation))]).double()
    n = origin.x[BLOCK].size(1) - len(origin.f)
    edit = origin.x[BLOCK][:, :n].double()
    design = torch.cat((bg / bg.size(1)**.5, edit / n**.5), 1)
    gram = design @ design.mT
    weights = torch.linalg.pinv(gram, hermitian=True)[:, :, -1:]
    column = (design.mT @ weights).squeeze(-1) / n**.5
    return (torch.einsum("lqtd,ld->lqt", probes.x[BLOCK].double(), column).float(),
            torch.einsum("lbd,ld->lb", probes.bank[BLOCK].double(), column).float())


def unke_action(probes, response, z):
    gain, bank = response
    pos = gain[:, range(3), probes.pos[BLOCK]]
    return Action(pos[:, :, None] * z[:, None], bank[:, :, None] * z[:, None],
                  torch.einsum("lqt,lqto,lo->lq", gain, probes.g[BLOCK], z), z)


def locate(model, tok, req, configs, bank, factors, templates, preservation):
    hp = configs["MEMIT"]
    origin = extract(model, tok, req, hp, templates)
    probes = deployment(model, tok, req, hp, bank)
    duals = torch.stack([ed.dual(factors[i], k, hp.mom2) for i, k in enumerate(origin.keys)])
    fit = fit_response(origin, preservation, probes)
    actions = dict(FT=list(ft_actions(origin, probes, configs["FT"])),
                   LoRA=list(lora_actions(origin, probes, configs["LoRA"], req.id)))
    for name in ("MEMIT", "UnKE"):
        # At the origin KL has identically zero derivative. Avoid amplifying
        # softmax roundoff in disconnected rows on Adam step one.
        train = origin.residual[name]
        train.origin = train.gradient(configs[name], "rome")
        states, _ = r6.rollout(train, configs[name], "alphaedit", (1,),
                               horizon=configs[name].v_num_grad_steps-1)
        actions[name] = [memit_action(probes, down_name(hp), duals, z, hp.width) if name == "MEMIT"
                         else unke_action(probes, fit, z) for z in states]
    result = {}
    for name, path in actions.items():
        a, phi, sigma, g = path[-1].components(probes.margins)
        scores = score_dsv(a, phi, sigma, g)
        picks = {"DSV": winner(scores), "DSV-NoDel": winner(score_dsv(np.ones_like(a), phi, sigma, g)),
                 "DSV-Nom": winner(score_dsv(a, phi, sigma, g, smooth=False)),
                 "DSV-t1": winner(score_dsv(*path[0].components(probes.margins)))}
        result[name] = dict(picks=picks, A=a.tolist(), phi_pos=phi.tolist(), sigma_ctx=sigma.tolist(),
                            G_stop=g.tolist(), scores=[float(v) if np.isfinite(v) else None for v in scores])
    return result
