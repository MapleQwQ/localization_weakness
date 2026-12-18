"""Pure maximin scoring. No editor, layer, or outcome inputs."""

import math

import torch

from .probes import PRIMARY


def winner(layers, scores):
    if not all(map(math.isfinite, scores)):
        raise FloatingPointError("Nonfinite ranking")
    return min(zip(layers, scores, strict=True), key=lambda p: (-p[1], p[0]))[0]


def margins(z, y):
    rivals = z.scatter(1, y[:, None], -torch.inf)
    value, index = rivals.max(-1)
    return z.gather(1, y[:, None]).flatten() - value, index


def radius(m):
    return float(m.min()) / 2


def decomposition(pred, linear, real):
    return {"action": linear - pred, "propagation": real - linear, "total": real - pred}


def _reduce(t, lengths, op):
    return torch.stack([op(x) for x in t.split(lengths)])


def _errors(e):
    return {
        "linf": float(e.abs().max()),
        "half_range": float(((e.amax(-1) - e.amin(-1)) / 2).max()),
    }


@torch.no_grad()
def measure(base, real, pred, linear, y, lengths, panels):
    """Flat [decision,vocab] arrays. Groups 0,1,2 are bare,eq1,eq2."""
    if not all(z.isfinite().all() for z in (base, real, pred, linear)):
        raise FloatingPointError("Nonfinite logit")
    m0, r0 = margins(base, y)
    mr, rr = margins(real, y)
    mp, rp = margins(pred, y)
    ml, _ = margins(linear, y)

    def worst(m):
        return _reduce(m, lengths, torch.min)

    b, r, p, lin = map(worst, (m0, mr, mp, ml))
    # Stable rank for tied base logits, excluding the forced target.
    ids = base.scatter(1, y[:, None], -torch.inf).argsort(
        dim=-1, descending=True, stable=True
    )[:, : min(32, base.size(1) - 1)]
    target = pred.gather(1, y[:, None]).flatten()
    restricted = pred.gather(1, ids)
    best = restricted.amax(-1)
    # Resolve tied restricted rivals by the same lowest-token rule as max().
    rival32 = ids.masked_fill(restricted != best[:, None], base.size(1)).amin(-1)
    mt = target - best
    mf = target - pred.gather(1, r0[:, None]).flatten()
    offsets = torch.cat(
        [
            part.argmin().reshape(1) + start
            for part, start in zip(m0.split(lengths), _starts(lengths), strict=True)
        ]
    )
    logp = real.log_softmax(-1)
    log0 = base.log_softmax(-1)
    ll = logp.gather(1, y[:, None]).flatten()
    prob = _reduce(ll.exp(), lengths, torch.mean)
    ce = _reduce(ll, lengths, torch.mean)
    kl = _reduce((log0.exp() * (log0 - logp)).sum(-1), lengths, torch.mean)
    groups = [0, 1, 2, *panels[PRIMARY]]
    step4 = {}
    for name, neg in panels.items():
        if neg is None and name.endswith("Conf1"):
            step4[name] = None
            continue
        all_ids = [0, 1, 2, *neg]
        weak = neg[int(b[neg].argmin())]
        step4[name] = {
            "R_real": radius(r[all_ids]),
            "no_bare": radius(r[all_ids[1:]]),
            "MeanProb_real": float(prob[all_ids].mean()),
            "MeanNegCE_real": float(ce[all_ids].mean()),
            "NegKL_real": -float(kl[neg].mean()),
            "NegRMSDrift_real": -float((r[neg] - b[neg]).square().mean().sqrt()),
            "weakest_base": float(b[weak]),
            "positive_min": float(r[:3].min()),
            "negative_min": float(r[neg].min()),
            "negative_bottleneck": bool(r[neg].min() <= r[:3].min()),
            "weakest_bottleneck": bool(r[weak] == r[all_ids].min()),
            "drop_weakest": radius(r[[i for i in all_ids if i != weak]]),
        }
    primary = [i for i, g in enumerate(_groups(lengths)) if g in groups]
    variants = {
        "FROS_Exact": radius(p[groups]),
        "FROS_Top32": radius(worst(mt)[groups]),
        "FROS_FixedW0": radius(mf[offsets][groups]),
        "rival_only": radius(mp[offsets][groups]),
        "real_action": radius(lin[groups]),
    }
    rivals = {
        "n": len(primary),
        "switched": int((rr != r0)[primary].sum()),
        "recall32": int((ids == rr[:, None]).any(-1)[primary].sum()),
        "predicted32": int((ids == rp[:, None]).any(-1)[primary].sum()),
        "hit": int((rr == rp)[primary].sum()),
        "top32_hit": int((rr == rival32)[primary].sum()),
        "fixed_hit": int((rr == r0)[primary].sum()),
        "max_missed": float((mt - mp)[primary].max()),
        "max_real_missed": float(
            (real.gather(1, rr[:, None]).flatten() - real.gather(1, ids).amax(1))[
                primary
            ].max()
        ),
    }
    errors = {
        k: _errors(e)
        for k, e in decomposition(pred[primary], linear[primary], real[primary]).items()
    }
    # Retain token-level audit evidence, never vocab arrays.
    tokens = {
        k: x.tolist()
        for k, x in {
            "m0": m0,
            "real": mr,
            "proxy": mp,
            "linear": ml,
            "r0": r0,
            "rr": rr,
            "rp": rp,
        }.items()
    }
    return {
        "step4": step4,
        "pos_only": radius(r[:3]),
        "proxy": variants,
        "rivals": rivals,
        "errors": errors,
        "tokens": tokens,
    }


def _starts(lengths):
    start = 0
    for length in lengths:
        yield start
        start += length


def _groups(lengths):
    for i, n in enumerate(lengths):
        yield from [i] * n
