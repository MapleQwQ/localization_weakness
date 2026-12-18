"""Step 6 Part 2 actions. Scoring and physical adjacency live in r8_dsv_universal."""
import numpy as np
import torch

from ..model_utils import device_of, freeze_model
from . import r6_surrogate as r6
from . import r8_dsv_universal as ds
from . import r8_editors as shared
from . import r8_part2_editors as ed


@torch.enable_grad()
def commands(model, tok, req, templates, hp, memit_hp):
    """Eight shared VJPs at the block, attention output and down projection.

    The frozen panel has exactly one target token per prompt. Put KL in the
    final batch row, so every row requires just one independent prediction.
    """
    batch = shared.training_batch(model, tok, req, templates)
    rows = torch.arange(len(batch.positions), device=device_of(model))
    if any(ids.size(1) - start != 1 for ids, start in batch.rewriting):
        raise ValueError("Expected the Step 6 single-token panel")
    cols = [start - 1 for _, start in batch.rewriting] + [batch.positions[-1]]
    targets = torch.stack([ids[0, start] for ids, start in batch.rewriting])
    with freeze_model(model), ds.trace(model, hp) as (inputs, outputs):
        logits = model(**batch.inputs).logits[rows, cols].float()
        f, ids = r6.compress(logits, torch.nn.functional.pad(targets, (0, 1), value=-1), k=7)
        keys = shared.pooled(torch.stack([h[rows[:-1], batch.positions[:-1]]
                                         for h in inputs[hp.modules[1]]]).float())
        jac = {m: [] for m in outputs}
        norms = {m: torch.stack([h[0, batch.positions[0]].detach() for h in group])
                 .float().norm(dim=-1).clamp_min(1e-12) for m, group in outputs.items()}
        for c in range(8):
            grad = ds.vjp(f[:, c].sum(), outputs, retain=c < 7)
            for m in jac:
                jac[m].append(grad[m][:, rows, batch.positions])
        jac = {m: torch.stack(g, 2) for m, g in jac.items()}
    f = f.detach()
    base = f[-1].log_softmax(-1)
    train = r6.Training(f, jac[ds.BLOCK], f.new_full((len(targets),), 1/len(targets)),
                        norms[ds.BLOCK], base, ids)
    train.origin = train.gradient(memit_hp, "rome")
    path, _ = r6.rollout(train, memit_hp, "alphaedit", (1,), horizon=memit_hp.v_num_grad_steps-1)
    joint = torch.stack([jac[m] for m in hp.modules], 3)
    norm = torch.stack([norms[m] for m in hp.modules], 1)

    def objective(z, step):
        logits = f + torch.einsum("lpcmd,lmd->lpc", joint, z)
        lp = logits.log_softmax(-1)
        kl = r6.kl(lp[:, -1], base) if step else z.new_zeros(len(z))
        # The log-sum-exp tail is not an individual competing token.
        return -lp[:, :-1, 0], lp[:, :-1, :-1].amax(-1), kl

    delta = f.new_zeros(len(keys), 2, joint.size(-1), requires_grad=True)
    mlp = ed.joint_adam(hp, delta, norm, objective)[:, 1]
    return keys, mlp, path[-1]


def kn_action(probes, m, plan, vector):
    mask = vector.new_zeros(len(plan["local"]), probes.x[m].size(-1))
    for i, indices in enumerate(plan["local"]):
        mask[i, indices] = 1

    def apply(x):
        return torch.einsum("l...d,ld->l...", x, mask)[..., None] * vector

    return probes.action(m, apply)


def window_action(probes, m, duals, z, hp, editor):
    """Frozen-key additive residual forecast, with the native pass boundary gate."""
    command = z[hp.width-1:]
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
            span = slice(j, j+len(command))
            value = active * ed.share(command - delivered, hp.width - j, editor)
            pos = pos + positive[span, :, None] * value[:, None]
            bank = bank + nuisance[span, :, None] * value[:, None]
            delivered = pos[:, 0]
            shift = shift + torch.einsum("lqo,lo->lq", adj[span], value)
    return ds.Action(pos, bank, shift, command)


def score(action, margins, plan=None):
    a, phi, sigma, gain = action.components(margins)
    if plan is not None:
        a = np.array([float(bool(indices)) for indices in plan["local"]])
    scores = ds.score_dsv(a, phi, sigma, gain)
    return dict(anchor=ds.winner(scores), A=a.tolist(), phi_pos=phi.tolist(), sigma_ctx=sigma.tolist(),
                G_stop=gain.tolist(), scores=[float(v) if np.isfinite(v) else None for v in scores])


def locate(model, tok, req, configs, bank, moments, templates, plan, memit_hp):
    hp = configs["PMET"]
    m = hp.modules[1]
    keys, mlp, block = commands(model, tok, req, templates, hp, configs["NSE"])
    probes = ds.deployment(model, tok, req, hp, bank)
    kn = kn_action(probes, m, plan, ed.kn_vector(model, tok, req, plan))
    result = {"KN": score(kn, probes.margins, plan)}
    solved = {}
    for editor, z in (("PMET", mlp), ("NSE", block)):
        cfg = configs[editor]
        key = (cfg.mass, cfg.mom2)
        if key not in solved:
            pairs = [ed.dual(moment, k, cfg) for moment, k in zip(moments, keys, strict=True)]
            solved[key] = tuple(torch.stack(values) for values in zip(*pairs))
        duals, q = solved[key]
        action = window_action(probes, m, duals, z, cfg, editor)
        result[editor] = dict(**score(action, probes.margins), q=q.tolist(),
                              self_response=(q / (cfg.mom2 + q)).tolist())
    return result
