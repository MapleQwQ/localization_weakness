"""Pre-edit measurements. All perturbations act on every token of one projection."""
from contextlib import ExitStack
from dataclasses import dataclass
from statistics import fmean

import torch

from ..method_v9.replay import ProbeBatch
from ..method_v9.trajectory import down
from ..model_utils import freeze_model, get_num_layers, module_hook, subject_tokens

GRID = (1 / 32, 1 / 8, 1 / 2, 2., 4.)
EPS = 1e-8


def margins(z, y):
    """One strongest non-target per row, with deterministic first-index tie breaking."""
    z = z.float()
    other = z.scatter(1, y[:, None], -torch.inf)
    best, rivals = other.max(-1)
    return z.gather(1, y[:, None]).flatten() - best, rivals


def promotion_suppression(z, y, r0):
    z = z.float()
    background = z.clone()
    background[..., y] = background[..., r0] = -torch.inf
    b = background.logsumexp(-1)
    return z[..., y] - b, b - z[..., r0]


def ratio(numerator, denominator):
    if abs(denominator) >= EPS:
        return numerator / denominator
    return None


def average(values):
    return fmean(values) if values and None not in values else None


@dataclass
class Ray:
    dual: torch.Tensor
    v_hat: torch.Tensor
    h0: float
    weight_norm: float

    @property
    def delta(self):
        return self.h0 * self.v_hat


def weight_norms(model):
    return {l: down(model, l).weight.detach().float().norm().item()
            for l in range(get_num_layers(model))}


@torch.enable_grad()
def _sweep(model, ids, start, position, duals, bare):
    """Independent bare rows differentiate m, P and R in a single backward.

    Each hook keeps just the scalar coupling sequence until backward, then
    contracts immediately. The first output needs a gradient even with W frozen.
    """
    captured = {}
    copies = 3 if bare else 1

    def hook(layer):
        def observe(module, args, out):
            if not out.requires_grad:
                out.requires_grad_(True)
            with torch.no_grad():
                coupling = args[0][0].float() @ duals[layer].float()
                c = coupling[position].clone()
                if bare:
                    coupling = coupling / torch.where(c.abs() >= EPS, c, 1.)
                h0 = out[0, position].float().norm()

            def contract(grad):
                projected = coupling @ grad.float()
                captured[layer] = (c, h0, grad[0, position].float().clone(), projected)

            out.register_hook(contract)
        return observe

    with ExitStack() as hooks:
        for l in duals:
            hooks.enter_context(module_hook(down(model, l), hook(l)))
        # Omit the unused final answer token. No padding in a sweep.
        inputs = ids[:, :-1].expand(copies, -1)
        z = model(input_ids=inputs, use_cache=False).logits[:, start - 1:].float()
        ys = ids[0, start:]
        m, rivals = margins(z[0], ys)
        j = int(m.argmin())
        y, rival = int(ys[j]), int(rivals[j])
        ref = dict(m0=m[j].item(), worst=j, target_id=y, rival_id=rival)
        loss = m[j]
        if bare:
            p, r = promotion_suppression(z[:, j], y, rival)
            ref.update(P0=p[0].item(), R0=r[0].item())
            loss = loss + p[1] + r[2]
        loss.backward()
    return ref, captured


def _cosine(a, b):
    norm = float(a.norm() * b.norm())
    return float(a @ b) / norm if norm else None


def compute_tangent_mechanisms(model, tokenizer, queries, duals, norms=None):
    """Return JSON-ready measurements and temporary, device-resident unit rays."""
    if queries[0]["kind"] != "edit" or set(duals) != set(range(get_num_layers(model))):
        raise ValueError("Need the bare edit first and every layer")
    norms = weight_norms(model) if norms is None else norms
    batch = ProbeBatch(model, tokenizer, [(q["prompt"], q["target"]) for q in queries])
    base, layers, rays, normalized, rejected = {}, {}, {}, {}, {}
    with freeze_model(model):
        for index, (q, (ids, start)) in enumerate(zip(queries, batch.encoded, strict=True)):
            kind = q["kind"]
            pos = subject_tokens(tokenizer, q["prompt"], q["subject"])[-1]
            ref, projected = _sweep(model, ids, start, pos, normalized if index else duals, not index)
            base[kind] = ref
            if not index:
                bare = projected
                gamma = max(0., -ref["m0"])
                for l, (c, h0, g, b) in bare.items():
                    d = duals[l].detach().float()
                    coupling, gn, dn = float(c), float(g.norm()), float(d.norm())
                    valid = abs(coupling) >= EPS
                    dt = normalized[l] = d / c if valid else torch.zeros_like(d)
                    dt_norm = float(dt.norm())
                    raw = gn * abs(coupling)
                    row = layers[l] = dict(
                        coupling=coupling, h0=float(h0), grad_norm=gn, dual_norm=dn,
                        d_tilde_norm=dt_norm if valid else None, weight_norm=norms[l],
                        S3_subj_raw=raw, S3_subj=raw / dn if dn else None,
                        S3=norms[l] * float(b[0].norm()) / (gamma * dt_norm)
                        if gamma and dt_norm else None,
                        degenerate=not valid or gn < 1e-12 or not h0 or not norms[l],
                        base_rival_id=ref["rival_id"], probes={})
                    if row["degenerate"]:
                        continue
                    ray = rays[l] = Ray(dt, g / gn, float(h0), norms[l])
                    ax, ap, ar = (b @ ray.v_hat).tolist()
                    dp, dr = ray.h0 * ap, ray.h0 * ar
                    row.update(a_x=ax, dP_tan=dp, dR_tan=dr, denom_tan=dp + dr,
                               S4_tan=ratio(dp, dp + dr))
                continue

            neg = kind.startswith("neg")
            if neg:
                ref["source_id"] = q["source_id"]
                if not ref["m0"] > 0:
                    rejected[kind] = base.pop(kind)
                    continue
            else:
                ref["rival_changed"] = ref["rival_id"] != base["edit"]["rival_id"]
            for l, row in layers.items():
                key, _, g, b = projected[l]
                _, _, gx, bx = bare[l]
                ax = row.get("a_x")
                aq = float(b[0] @ rays[l].v_hat) if l in rays else None
                row["probes"][kind] = dict(
                    a_q=aq, key_coupling=float(key) if row["d_tilde_norm"] else None,
                    h2_full_ratio=(max(0., -aq) if neg else aq) / ax
                    if ax is not None and ax > EPS else None,
                    h2_op_cosine=_cosine(b[0], bx[0]), h2_val_cosine=_cosine(g, gx))

    if rejected:
        if not any(k.startswith("neg") for k in base):
            raise ValueError(f"No valid negative with positive W0 margin: {rejected}")
        batch = ProbeBatch(model, tokenizer, [pair for q, pair in zip(queries, batch.pairs, strict=True)
                                              if q["kind"] not in rejected])
    for row in layers.values():
        probes = row["probes"]
        for name in ("a_q", "key_coupling", "h2_full_ratio", "h2_op_cosine", "h2_val_cosine"):
            row[name] = average([probes.get(k, {}).get(name) for k in ("prefix", "para")])
            row[name + "_neg"] = average([v[name] for k, v in probes.items() if k.startswith("neg")])
    return dict(base=base, layers=layers, rejected_negatives=rejected), rays, batch


def calibrate(m0, grid_margins, evaluate):
    """Refine only the first negative-to-nonnegative interval. Keep loose hits separate."""
    points = [(0., m0), *zip(GRID, grid_margins, strict=True)]
    intervals = list(zip(points, points[1:]))
    bracket = next(((a, b) for a, b in intervals if a[1] < 0 <= b[1]), None)
    result = dict(grid_margins=list(grid_margins), crossed_on_grid=bracket is not None,
                  monotone_on_grid=all(a[1] <= b[1] for a, b in intervals),
                  max_grid_margin=max(grid_margins), first_bracket=bracket,
                  refinement=[], accepted=False, accepted_loose=False, rho_star=None)
    if bracket is None:
        return result
    (lo, ml), (hi, mh) = bracket
    for _ in range(5):
        if mh <= .25:
            break
        width = hi - lo
        step = lo - ml * width / (mh - ml)
        if not lo + .1 * width < step < hi - .1 * width:
            step = (lo + hi) / 2
        margin = evaluate(step)
        result["refinement"].append((step, margin))
        if margin < 0:
            lo, ml = step, margin
        else:
            hi, mh = step, margin
    result.update(accepted=0 <= mh <= .25, accepted_loose=0 <= mh <= 1.,
                  rho_star=hi if 0 <= mh <= .25 else None, final_hi=hi, final_margin=mh)
    return result


@torch.no_grad()
def replay(model, layer, ray, batch, doses, *, fixed_ref=None):
    """Replay one dose per batch row. Recompute worst tokens and rivals at each dose."""
    if len(doses) != len(batch.pairs):
        raise ValueError("Expected one dose per sequence")
    delta = ray.delta
    dose = delta.new_tensor(doses)[:, None]

    def inject(module, args, out):
        scale = (args[0].float() @ ray.dual) * dose
        return out + (scale[..., None] * delta).to(out.dtype)

    with module_hook(down(model, layer), inject):
        z = model(**batch.inputs).logits[batch.rows, batch.cols].float()
    y = batch.inputs["input_ids"][batch.rows, batch.cols + 1]
    m, _ = margins(z, y)
    values = torch.stack([group.min() for group in m.split(batch.lengths)]).tolist()
    if fixed_ref is None:
        return values
    # P and R always refer to the base worst token, even if another token is now worst.
    p, r = promotion_suppression(z[fixed_ref["worst"]], fixed_ref["target_id"], fixed_ref["rival_id"])
    return values, float(p), float(r)


def transfer(base, values):
    mx = values[0]
    gain = mx - base["edit"]["m0"]
    probes, damages = {}, []
    for (kind, ref), margin in zip(list(base.items())[1:], values[1:], strict=True):
        change = margin - ref["m0"]
        if kind.startswith("neg"):
            drop = max(0., -change)
            damage = ratio(drop, gain)
            damages.append(damage)
            probes[kind] = dict(m=margin, drop=drop, flip=int(margin <= 0), I=damage)
        else:
            probes[kind] = dict(m=margin, flip=int(margin > 0), T=ratio(change, gain),
                                rival_changed=ref["rival_changed"])
    prefix, para = probes["prefix"]["T"], probes["para"]["T"]
    return dict(m_x=mx, gain=gain, probes=probes, T_prefix=prefix, T_para=para,
                T_pmin=average([prefix, para]), T_pver=probes.get("pver", {}).get("T"),
                I_pmin=average(damages))


@torch.no_grad()
def compute_h1_calibrated_transfer(model, tokenizer, result, rays, batch):
    base = result["base"]
    edit = base["edit"]
    grid = ProbeBatch(model, tokenizer, [batch.pairs[0]] * len(GRID))
    single = ProbeBatch(model, tokenizer, batch.pairs[:1])
    for l, row in result["layers"].items():
        row.update(accepted=False, accepted_loose=False, rho_star=None)
        if l not in rays:
            continue
        ray = rays[l]
        observed = replay(model, l, ray, grid, GRID)
        row.update(calibrate(edit["m0"], observed,
                             lambda dose: replay(model, l, ray, single, [dose])[0]))
        fixed = transfer(base, replay(model, l, ray, batch, [.5] * len(base)))
        row.update(fixed=fixed, T_fixed05=fixed["T_pmin"], I_fixed05=fixed["I_pmin"],
                   m_x_fixed05=fixed["m_x"])
        if not row["accepted"]:
            continue
        rho = row["rho_star"]
        values, p, r = replay(model, l, ray, batch, [rho] * len(base), fixed_ref=edit)
        # BF16 batch shape can shift a boundary. Keep its calibration diagnostics
        # but never include an out-of-band replay in the primary contrast.
        row.update(replay_in_band=0 <= values[0] <= .25, replay_margin=values[0])
        if not row["replay_in_band"]:
            row.update(accepted=False, accepted_loose=0 <= values[0] <= 1., rho_star=None)
            continue
        calibrated = transfer(base, values)
        effort = rho * ray.h0 * row["d_tilde_norm"] / ray.weight_norm
        dp, dr = p - edit["P0"], r - edit["R0"]
        row.update(E_param=effort, inv_effort=1 / effort, dP=dp, dR=dr,
                   S4_finite=ratio(dp, dp + dr), calibrated=calibrated)
        for key in ("T_prefix", "T_para", "T_pmin", "T_pver", "I_pmin"):
            row[key] = calibrated[key]
    return result
