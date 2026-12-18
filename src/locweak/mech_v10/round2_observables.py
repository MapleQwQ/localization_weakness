"""Paired physical rays and exact editor checkpoints on the frozen Pilot-20 probes."""
from contextlib import ExitStack
from dataclasses import dataclass
from math import ceil, isclose, sqrt

import torch

from ..method_v9 import selectors, trajectory
from ..method_v9.replay import ProbeBatch
from ..model_utils import freeze_model, get_layer_module, get_num_layers, hidden, module_hook, subject_tokens
from . import observables as obs

BASE_RHO = (1 / 32, 1 / 8, 1 / 2, 1., 2., 4.)
RAYS = ("R0", "R1", "R2")
CHECKPOINTS = ("first_cross_discrete", "first_cross_interp", "m5", "terminal")


@dataclass
class Geometry:
    dual: torch.Tensor  # actual editor dual, including AlphaEdit shrinkage
    d_tilde: torch.Tensor | None
    directions: dict[str, torch.Tensor]
    h0: float
    h_block: float
    weight_norm: float


class FrozenBatch(ProbeBatch):
    """Keep all prompts, even rejected negatives. Pad short banks with ignored bare rows."""

    def __init__(self, model, tokenizer, queries):
        super().__init__(model, tokenizer, [(q["prompt"], q["target"]) for q in queries])
        self.kinds = [q["kind"] for q in queries]
        self.size = max(len(BASE_RHO), len(queries))
        self.grid_inputs = dict(self.inputs)
        for name in ("input_ids", "attention_mask"):
            x = self.inputs[name]
            extra = self.size - len(queries)
            self.inputs[name] = torch.cat((x, x[:1].expand(extra, -1)))
            self.grid_inputs[name] = x[:1].expand(self.size, -1).contiguous()
        self.targets = self.inputs["input_ids"][self.rows, self.cols + 1]
        self.bare_cols = self.cols[:self.lengths[0]]
        self.bare_targets = self.targets[:self.lengths[0]]


def cosine(a, b):
    if a is None or b is None:
        return None
    norm = float(a.norm() * b.norm())
    return float(a @ b) / norm if norm else None


def directions_and_diagnostics(g, b, mlp, block):
    g, b = g.float(), b.float()
    gn, bn = float(g.norm()), float(b.norm())
    directions = {}
    diagnostics = dict(grad_norm=gn, b_x_norm=bn, l1_l2_ratio=None, top1_grad_share=None,
                       top1pct_grad_share=None, eff_dim=None, outlier_act_grad_share=None,
                       outlier_act_grad_share_mlp=None)
    if gn >= 1e-12:
        sign = g.sign()
        directions.update(R0=g / gn, R1=sign / sign.norm())
        energy = directions["R0"].square()
        k = ceil(g.numel() / 100)
        top = energy.topk(k).values
        diagnostics.update(
            l1_l2_ratio=float(g.abs().sum()) / (sqrt(g.numel()) * gn),
            top1_grad_share=float(top[0]), top1pct_grad_share=float(top.sum()),
            eff_dim=float(1 / energy.square().sum()),
            outlier_act_grad_share=float(energy[block.abs().topk(k).indices].sum()),
            outlier_act_grad_share_mlp=float(energy[mlp.abs().topk(k).indices].sum()))
    if bn > 0:
        directions["R2"] = b / bn
    for a, c in (("R0", "R1"), ("R0", "R2"), ("R1", "R2")):
        diagnostics[f"cos_{a}_{c}"] = cosine(directions.get(a), directions.get(c))
    return directions, diagnostics


@torch.enable_grad()
def extract_rays_and_geometry(model, tokenizer, queries, duals, norms=None):
    """Differentiate only the worst bare margin. Probe keys and baselines are forward-only."""
    if queries[0]["kind"] != "edit" or set(duals) != set(range(get_num_layers(model))):
        raise ValueError("Expected bare edit first and one editor dual per layer")
    batch = FrozenBatch(model, tokenizer, queries)
    norms = obs.weight_norms(model) if norms is None else norms
    pos = [subject_tokens(tokenizer, q["prompt"], q["subject"])[-1] for q in queries]
    rows = torch.arange(len(pos), device=batch.rows.device)
    blocks, mlps, keys, gradients = {}, {}, {}, {}

    def projection(layer):
        def collect(module, args, output):
            if not output.requires_grad:
                output.requires_grad_(True)
            with torch.no_grad():
                x = args[0]
                dual = duals[layer].float()
                c = x[0, pos[0]].float() @ dual
                dt = dual / torch.where(c.abs() >= obs.EPS, c, 1.)
                keys[layer] = c, dt, x[rows, pos].float() @ dt
                coupling = x[0].float() @ dt
                mlps[layer] = output[0, pos[0]].float().clone()

            def contract(grad):
                g = grad[0].float()
                gradients[layer] = g[pos[0]].clone(), coupling @ g

            output.register_hook(contract)
        return collect

    with freeze_model(model), ExitStack() as hooks:
        for layer in duals:
            def block_hook(module, args, out, layer=layer):
                blocks[layer] = hidden(out)[0, pos[0]].detach().float().clone()

            hooks.enter_context(module_hook(trajectory.down(model, layer), projection(layer)))
            hooks.enter_context(module_hook(get_layer_module(model, layer), block_hook))
        z = model(**batch.inputs).logits[batch.rows, batch.cols].float()
        m, rivals = obs.margins(z, batch.targets)
        worst = int(m[:batch.lengths[0]].argmin())
        m[worst].backward()

    z, m = z.detach(), m.detach()
    y, rival = int(batch.targets[worst]), int(rivals[worst])
    p, r = obs.promotion_suppression(z[worst], y, rival)
    base, rejected, layers, geometry = {}, {}, {}, {}
    start = 0
    for q, length in zip(queries, batch.lengths, strict=True):
        name = q["kind"]
        j = int(m[start:start + length].argmin()) + start
        ref = dict(m0=float(m[j]), worst=j - start, target_id=int(batch.targets[j]),
                   rival_id=int(rivals[j]))
        start += length
        if name == "edit":
            ref.update(P0=float(p), R0=float(r))
        elif name.startswith("neg"):
            ref["source_id"] = q.get("source_id")
            if ref["m0"] <= 0:
                rejected[name] = ref
                continue
        else:
            ref["rival_changed"] = ref["rival_id"] != rival
        base[name] = ref

    for layer, dual in duals.items():
        c, dt, probe_keys = keys[layer]
        g, b = gradients[layer]
        mlp, block = mlps[layer], blocks[layer]
        h0, h_block = float(mlp.norm()), float(block.norm())
        valid = abs(float(c)) >= obs.EPS
        if not valid:
            dt, b = None, torch.zeros_like(b)
        directions, diag = directions_and_diagnostics(g, b, mlp, block)
        if not valid or not h0 or not norms[layer]:
            directions.clear()
        geometry[layer] = Geometry(dual.detach().float(), dt, directions, h0, h_block, norms[layer])
        values = dict(zip(batch.kinds, probe_keys.tolist(), strict=True)) if valid else {}
        layers[layer] = dict(**diag, h0=h0, h_block=h_block, coupling=float(c),
                             d_tilde_norm=float(dt.norm()) if valid else None, weight_norm=norms[layer],
                             key_coupling=obs.average([values.get(k) for k in ("prefix", "para")]),
                             key_coupling_neg=obs.average([values[k] for k in base
                                                           if valid and k.startswith("neg")]), rays={})
    return dict(base=base, rejected_negatives=rejected, layers=layers, backward_passes=1,
                batch_shape=list(batch.inputs["input_ids"].shape)), geometry, batch


def extended_alphas(h0, h_block):
    grid = []
    for a in sorted((8 * h0, 16 * h0, .5 * h_block, h_block)):
        if a > 4 * h0 and not isclose(a, grid[-1] if grid else 4 * h0, rel_tol=.01):
            grid.append(a)
    return grid


def _refine(lo, ml, hi, mh, evaluate):
    """Maintain a nonnegative upper endpoint. Aim inside the band to allow for rounding."""
    history = []
    for _ in range(4):
        if mh <= .25:
            break
        fraction = (.125 - ml) / (mh - ml)
        if not .1 <= fraction <= .9:
            fraction = .5
        point = lo + fraction * (hi - lo)
        margin = evaluate(point)
        history.append((point, margin))
        if margin < 0:
            lo, ml = point, margin
        else:
            hi, mh = point, margin
    return hi, mh, history


def _dose(alpha, h0, h_block):
    return dict(alpha=alpha, rho_h0=alpha / h0, rho_res=alpha / h_block if h_block else None)


def calibrate_ray(m0, h0, h_block, evaluate):
    """evaluate(alphas) returns one logit/margin record per physical dose."""
    result = dict(base_crossed=False, crossed_on_grid=False, accepted=False, accepted_loose=False,
                  first_bracket=None, grid=[], refinement=[], alpha_star=None)
    lo, ml = 0., m0
    for stage in ("base", "extended"):
        doses = [r * h0 for r in BASE_RHO] if stage == "base" else extended_alphas(h0, h_block)
        points = [dict(stage=stage, **_dose(a, h0, h_block), **point)
                  for a, point in zip(doses, evaluate(doses), strict=True)]
        result["grid"].extend(points)
        for point in points:
            hi, mh = point["alpha"], point["m_x"]
            if ml < 0 <= mh:
                result.update(base_crossed=stage == "base", crossed_on_grid=True,
                              first_bracket=[lo, hi])
                alpha, margin, steps = _refine(lo, ml, hi, mh, lambda a: evaluate([a])[0]["m_x"])
                result.update(refinement=steps, final_hi=alpha, final_margin=margin,
                              accepted=0 <= margin <= .25, accepted_loose=0 <= margin <= 1.,
                              alpha_star=alpha if 0 <= margin <= 1. else None)
                return result
            lo, ml = hi, mh
    return result


@torch.no_grad()
def _forward(model, layer, dual, delta, inputs):
    def inject(module, args, out):
        scale = torch.einsum("bsd,d->bs", args[0].float(), dual)
        return out + (scale[..., None] * delta[:, None, :]).to(out.dtype)

    with module_hook(trajectory.down(model, layer), inject):
        return model(**inputs).logits


@torch.no_grad()
def _grid(model, layer, geo, direction, batch, doses):
    # Identical B, S and injection arithmetic on grids, refinement and final scoring.
    padded = doses + [doses[0]] * (batch.size - len(doses))
    delta = direction.new_tensor(padded)[:, None] * direction
    # Scalar refinement can also use the actual probe tokens and attention masks.
    inputs = batch.inputs if len(doses) == 1 else batch.grid_inputs
    logits = _forward(model, layer, geo.d_tilde, delta, inputs)
    z = logits[:len(doses), batch.bare_cols].float()
    targets = batch.bare_targets.expand(len(doses), -1)
    m, rivals = obs.margins(z.flatten(0, 1), targets.flatten())
    j = m.view_as(targets).argmin(1)
    rows = torch.arange(len(doses), device=z.device)
    rival = rivals.view_as(targets)[rows, j]
    values = torch.stack((m.view_as(targets)[rows, j], z[rows, j, targets[rows, j]],
                          z[rows, j, rival], rival, j), 1).tolist()
    return [dict(m_x=m, z_target=t, z_rival=r, rival_id=int(i), worst=int(w))
            for m, t, r, i, w in values]


@torch.no_grad()
def _score(model, layer, dual, delta, batch, base):
    logits = _forward(model, layer, dual, delta.expand(batch.size, -1), batch.inputs)
    z = logits[batch.rows, batch.cols].float()
    m, _ = obs.margins(z, batch.targets)
    edit = base["edit"]
    p, r = obs.promotion_suppression(z[edit["worst"]], edit["target_id"], edit["rival_id"])
    # One device synchronization for every margin and both decomposition terms.
    p0, r0, *values = torch.stack([p, r, *(part.min() for part in m.split(batch.lengths))]).tolist()
    by_kind = dict(zip(batch.kinds, values, strict=True))
    dp, dr = p0 - edit["P0"], r0 - edit["R0"]
    score = obs.transfer(base, [by_kind[k] for k in base])
    # Same soft harmonic rule as phase 9, using Pmin only (never Pverified).
    kinds = [k for k in base if k != "pver"]
    soft = selectors.summarize([selectors.NEG if k.startswith("neg") else k for k in kinds],
                               [dict(min_margin=by_kind[k]) for k in kinds],
                               [dict(min_margin=base[k]["m0"]) for k in kinds])
    mx = values[0]
    score.update(replay_margin=mx, strict_accepted=0 <= mx <= .25, loose_accepted=0 <= mx <= 1.,
                 S4_finite=obs.ratio(dp, dp + dr), E=soft["E_soft"], G=soft["G"], L=soft["L_soft"],
                 HM=soft["H"], n_loc=soft["n_loc"])
    return score


def ray_names(layer, depth, top4, scope):
    if scope not in ("last_quarter", "all"):
        raise ValueError(scope)
    return RAYS if scope == "all" or layer >= 3 * depth // 4 or layer in top4 else RAYS[:2]


@torch.no_grad()
def evaluate_ray_calibration(model, result, geometry, batch, top4, r2_scope="last_quarter"):
    base = result["base"]
    for layer, geo in geometry.items():
        row = result["layers"][layer]
        for name in ray_names(layer, len(geometry), top4, r2_scope):
            ray = row["rays"][name] = dict(degenerate=name not in geo.directions,
                                            strict_accepted=False, loose_accepted=False)
            if ray["degenerate"]:
                continue
            start = trajectory.clock(model)
            direction = geo.directions[name]

            def evaluate(doses):
                return _grid(model, layer, geo, direction, batch, doses)

            def score(alpha):
                scores = _score(model, layer, geo.d_tilde, alpha * direction, batch, base)
                scores.update(**_dose(alpha, geo.h0, geo.h_block),
                              E_param=alpha * row["d_tilde_norm"] / geo.weight_norm)
                return scores

            ray.update(calibrate_ray(base["edit"]["m0"], geo.h0, geo.h_block, evaluate))
            ray["fixed"] = score(.5 * geo.h0)
            if ray["accepted_loose"]:
                calibrated = ray["calibrated"] = score(ray["alpha_star"])
                for key in ("strict_accepted", "loose_accepted", "replay_margin", "E_param",
                            "rho_h0", "rho_res", "S4_finite", "T_pmin", "T_prefix", "T_para",
                            "T_pver", "I_pmin"):
                    ray[key] = calibrated[key]
                ray["replay_in_band"] = ray["strict_accepted"]
            ray["seconds"] = trajectory.clock(model) - start
    return result


def run_first_crossing_benchmark(model, tokenizer, request, layer, editor, hp, cache, geo, batch, base):
    """Save small Adam vectors in one exact run, then replay in order with optimizer hooks removed."""
    start = trajectory.clock(model)
    path = trajectory.run_trajectory_checkpoints(
        model, tokenizer, request, layer, editor, hp, cache,
        checkpoints=tuple(range(1, hp.v_num_grad_steps + 1)), run_to_terminal=True)
    optimized = trajectory.clock(model)
    final = path["delta_final"]
    n = path["stopped_step"]
    scores = {}

    def score(delta):
        return _score(model, layer, geo.dual, delta, batch, base)

    def checkpoint(t):
        if t not in scores:
            scores[t] = score(path[f"delta_{t}"] if t else torch.zeros_like(final))
        return scores[t]

    # The optimization logits have only a subject-site intervention. Neither editor's
    # row zero contains the all-token parameter replay. Continue through terminal on misses.
    margins = [base["edit"]["m0"]]
    first = 0 if margins[0] >= 0 else None
    if first is None:
        for t in range(1, n + 1):
            margins.append(checkpoint(t)["replay_margin"])
            if margins[-1] >= 0:
                first = t
                break
    checked = trajectory.clock(model)
    discrete = interp = delta = lam = None
    steps = []
    if first is not None:
        discrete = checkpoint(first)
        delta = path[f"delta_{first}"] if first else torch.zeros_like(final)
        interp, lam = discrete, 1.
        if first and margins[-1] > .25:
            prev = path[f"delta_{first-1}"] if first > 1 else torch.zeros_like(final)
            candidates = {1.: discrete}

            def evaluate(fraction):
                value = score((1 - fraction) * prev + fraction * delta)
                candidates[fraction] = value
                return value["replay_margin"]

            lam, _, steps = _refine(0., margins[-2], 1., margins[-1], evaluate)
            interp = candidates[lam]
    refined = trajectory.clock(model)
    # As in the reference trajectory, stopped paths are held constant after convergence.
    m5, terminal = checkpoint(min(5, n)), checkpoint(n)
    r0, r1 = (geo.directions.get(k) for k in ("R0", "R1"))
    return dict(first_cross_discrete=discrete, first_cross_interp=interp, m5=m5, terminal=terminal,
                t_star=first, t_final=n, m5_step=min(5, n), non_crossing=first is None,
                step_ratio=first / n if first is not None and n else None,
                overshoot=margins[-1] if first is not None else None, margins=margins,
                interpolation_lambda=lam, refinement=steps,
                cos_R0_first=cosine(r0, delta), cos_R1_first=cosine(r1, delta),
                cos_R0_final=cosine(r0, final), cos_R1_final=cosine(r1, final),
                cos_first_final=cosine(delta, final), backward_passes=n,
                replay_forwards=len(scores) + len(steps),
                first_opt_seconds=(path["diagnostics"][str(first)]["opt_time_s"] if first else
                                   (0. if first == 0 else None)),
                m5_opt_seconds=path["diagnostics"][str(min(5, n))]["opt_time_s"] if n else 0.,
                opt_seconds=optimized - start, detection_seconds=checked - optimized,
                interpolation_seconds=refined - checked, seconds=trajectory.clock(model) - start)
