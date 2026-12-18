"""Shared W0 measurements. No edits, optimization, or development endpoints."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch

from ..editors.rome_editor import _load_proxy_factor
from ..empirical.alphaedit_editor import _basis
from ..mech_v10.observables import margins
from ..method_v9 import data, trajectory as tr
from ..model_utils import encode_completion, freeze_model, get_num_layers, module_hook, subject_tokens
from . import probes_v11 as probes, scores
from .panels import CAL_20_IDS, FACTS


def _survival(keys, layer, editor, hp):
    """Use the editor's context mean for both k' C^-1 k / k'k and ||Pk||² / k'k."""
    if editor == "rome":
        k = torch.stack(keys).mean(0)
        path = Path(hp.proxy_mom2_cache) / f"layer_{layer}.pt"
        factor = _load_proxy_factor(path, k.device, path.stat().st_mtime_ns)
        numerator = k @ torch.cholesky_solve(k.to(factor.dtype)[:, None], factor)[:, 0].float()
    else:
        k = keys.float()
        path = Path(hp.cov_cache_dir) / f"null_u_layer_{layer}.pt"
        u = _basis(path, k.device, path.stat().st_mtime_ns)
        numerator = (u @ (u.T @ k)).square().sum()
    return float(numerator / k.dot(k)) if k.dot(k) else None


@torch.no_grad()
def preload(model, tok, tag, editor, ids):
    """Layer-major reuse of editor factor LRUs. Keep only the exact keys from W0."""
    duals = {i: {} for i in ids}
    eta = {i: {} for i in ids}
    hp = data.load_hparams(tag, editor)
    caches = {i: dict(keys=tr.w0_cache(model, tok, FACTS[i], editor, hp)["keys"]) for i in ids}
    for layer in range(get_num_layers(model)):
        for i in ids:
            cache = caches[i]
            try:
                d = tr.extract_editor_dual(model, tok, FACTS[i], layer, editor, hp, cache)
            except ValueError as exc:
                if str(exc) != "Singular ROME projection":
                    raise
                d = torch.zeros_like(cache["keys"][layer][0])
            duals[i][layer] = d
            eta[i][layer] = _survival(cache["keys"].pop(layer), layer, editor, hp)
    return duals, eta


@dataclass
class Sweep:
    margin: float
    span: tuple
    prompt_length: int
    keys: dict
    gradients: dict
    forward: float
    backward: float

    def subject_key(self, layer):
        return self.keys[layer][self.span[-1]]


def sweep(model, tok, prompt, subject, target, layers, *, backward=True):
    """Capture all tokens including teacher-forced history, excluding the last answer."""
    begin = tr.clock(model)
    ids, start = encode_completion(tok, model, prompt, target)
    span = subject_tokens(tok, prompt, subject)
    keys, gradients = {}, {}

    def capture(layer):
        def observe(module, args, out):
            keys[layer] = args[0][0].detach().float()
            if backward:
                if not out.requires_grad:
                    out.requires_grad_(True)

                def save(grad):
                    gradients[layer] = grad[0].detach().float()
                out.register_hook(save)
        return observe

    with freeze_model(model), torch.set_grad_enabled(backward), ExitStack() as hooks:
        for layer in layers:
            hooks.enter_context(module_hook(tr.down(model, layer), capture(layer)))
        logits = model(input_ids=ids[:, :-1], use_cache=False).logits
        values, _ = margins(logits[0, start - 1:], ids[0, start:])
        worst = values[values.argmin()]
        mid = tr.clock(model)
        if backward:
            worst.backward()
        end = tr.clock(model)
    return Sweep(float(worst.detach()), span, start, keys, gradients, mid - begin, end - mid)


@dataclass
class Calibration:
    factors: dict
    margins: dict


def calibrate(model, tok):
    """No pool argument by design. Exactly 20 x 3 forward-only observations."""
    layers = range(get_num_layers(model))
    keys, original = {layer: [] for layer in layers}, {}
    for i in CAL_20_IDS:
        fact = FACTS[i]
        contexts = []
        for kind, text in probes.contexts(fact).items():
            x = sweep(model, tok, text, fact.subject, fact.original_target, layers, backward=False)
            if kind == "bare":
                original[i] = x.margin
            contexts.append({layer: x.subject_key(layer).clone() for layer in layers})
        for layer in layers:
            keys[layer].append(torch.stack([q[layer] for q in contexts]))
    return Calibration({l: scores.covariance_factor(torch.stack(v)) for l, v in keys.items()}, original)


def measure(model, tok, tag, editor, case_id, rank, duals, swapped, eta, norms, cal):
    begin = tr.clock(model)
    fact = FACTS[case_id]
    top = rank[:4]
    donors = probes.negatives(case_id, cal.margins)
    positive = {kind: sweep(model, tok, prompt, fact.subject, fact.target, rank)
                for kind, prompt in probes.contexts(fact).items()}
    negative = {}
    for donor in donors:
        f = FACTS[donor["source_id"]]
        x = sweep(model, tok, f.prompt, f.subject, f.original_target, rank)
        if x.margin <= 0:
            raise ValueError(f"W0 correctness changed for CAL20 donor {f.id}")
        negative[f.id] = x
    all_queries = [*positive.values(), *negative.values()]
    bare = positive["bare"]
    layers = {l: dict(scores={}, weight_norm=norms[l], proj_survival_eta=eta[l]) for l in rank}
    start = tr.clock(model)
    for l, row in layers.items():
        d = duals[l]
        args = bare.keys[l], bare.gradients[l], bare.span
        values = row["scores"]
        values["SOA-Top4"], diag = scores.soa(*args, d)
        row.update(diag)
        values["SOA-Swapped"] = scores.soa(*args, swapped[l])[0]
        shuffled = scores.shuffled_dual(d, tag, editor, case_id, l)
        values["SOA-Shuffled"] = scores.soa(*args, shuffled)[0]
    soa_end = tr.clock(model)

    deployed = {}
    for l, row in layers.items():
        fidelities = row["fidelity"] = {}
        deployed[l] = []
        for kind, x in positive.items():
            if l not in top and kind != "bare":
                continue
            args = x.keys[l], x.gradients[l], x.span, x.prompt_length
            b, own, control = scores.transport(*args, duals[l])
            deployed[l].append(b)
            other = scores.transport(*args, swapped[l])[1]
            fidelities[kind] = (own, control, other)
        row["scores"]["SMTE-Bare"] = fidelities["bare"][0]
        if l in top:
            row["scores"].update(scores.smte(fidelities.values()))
    smte_end = tr.clock(model)

    for l, row in layers.items():
        p = torch.stack([x.subject_key(l) for x in positive.values()])
        n = torch.stack([x.subject_key(l) for x in negative.values()]) if negative else p[:0]
        values, row["ros"] = scores.ros(p, n, duals[l], cal.factors[l])
        row["scores"].update(values)
    scores.rank_ros(layers, rank)
    ros_end = tr.clock(model)

    base = [x.margin for x in all_queries]
    for l in top:
        row = layers[l]
        g = torch.stack([x.gradients[l][x.span[-1]] for x in positive.values()])
        b = deployed[l] + [(x.keys[l] @ duals[l]) @ x.gradients[l] for x in negative.values()]
        values, row["ecjf"] = scores.ecjf(g.cpu().numpy(), torch.stack(b).cpu().numpy(),
                                          base, row["dual_norm"], norms[l])
        row["scores"].update(values)
    picks, fallback = scores.select(layers, rank)
    end = tr.clock(model)

    # Shared sweep components are charged only to methods that require them.
    # Fused B contractions are timed in SMTE and reused for ECJF.
    pos_time = sum(x.forward + x.backward for x in positive.values())
    times = dict(SOA=bare.forward + bare.backward + soa_end - start,
                 SMTE=pos_time + smte_end - soa_end,
                 ROS=sum(x.forward for x in all_queries) + ros_end - smte_end,
                 ECJF=sum(x.forward + x.backward for x in all_queries) + smte_end - soa_end + end - ros_end)
    return dict(layers={str(l): row for l, row in layers.items()}, picks=picks, fallback=fallback,
                base_margins=base, negatives=donors, n_neg=len(donors),
                n_same_rel=sum(d["same_relation"] for d in donors),
                cal_margins=cal.margins, times=times, seconds=end - begin,
                sweep_times=[dict(forward=x.forward, backward=x.backward) for x in all_queries])
