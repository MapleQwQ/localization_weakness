"""Synthetic endpoint scoring. Each output probe follows the frozen bank order."""

from contextlib import ExitStack
from time import perf_counter
import torch
import torch.nn.functional as F

from ..model_utils import device_of, freeze_model, module_hook, subject_tokens
from .data import check
from .margins import encoding, margin, token_margins
from .operators import down, full_edit, one_step


def timestamp(model):
    device = device_of(model)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def actual(model, tok, request, probes, op, layer):
    check(request)
    start = timestamp(model)
    with full_edit(model, tok, request, op, layer) as (delta, record):
        edited = timestamp(model)
        values = [margin(model, tok, p) for p in probes]
        audited = timestamp(model)
    end = timestamp(model)
    return delta, dict(
        margins=values,
        edit_time_s=edited - start,
        audit_time_s=audited - edited,
        restore_time_s=end - audited,
        weight_restored=record.weight_restored,
    )


def geometry(model, tok, request, probe, op, other):
    check(request)
    out = {}
    pos = subject_tokens(tok, probe["prompt"], probe["subject"])[-1]
    with torch.no_grad(), ExitStack() as hooks:
        for l in op.duals:

            def capture(module, args, layer=l):
                k = args[0][0, pos].float()
                out[layer] = torch.stack(
                    [
                        op.duals[layer] @ k,
                        other.duals[layer] @ k,
                        F.cosine_similarity(op.means[layer], k, dim=0),
                    ]
                )

            hooks.enter_context(module_hook(down(model, l), capture, pre=True))
        ids, start = encoding(model, tok, probe)
        model(input_ids=ids[:, :start], use_cache=False)
    return {l: dict(zip(("coeff_op", "coeff_other_op", "cos_raw"), v.tolist())) for l, v in out.items()}


def linearize(model, tok, request, probe, duals, displacements):
    """One shared forward, one VJP per answer token, across all layers and both delta families."""
    check(request)
    pos = subject_tokens(tok, probe["prompt"], probe["subject"])[-1]
    states, coeffs = {}, {}
    start_time = timestamp(model)
    with freeze_model(model), ExitStack() as hooks, torch.enable_grad():
        for l, d in duals.items():

            def capture(module, args, output, layer=l, dual=d):
                states[layer] = output.requires_grad_(True)
                coeffs[layer] = args[0][0].detach().float() @ dual

            hooks.enter_context(module_hook(down(model, l), capture))
        margins = token_margins(model, *encoding(model, tok, probe))
        base = margins.detach().tolist()
        worst = min(range(len(base)), key=base.__getitem__)
        result = {name: {l: {} for l in ds} for name, ds in displacements.items()}
        order = [worst, *(j for j in range(len(base)) if j != worst)]
        full_contraction_s = 0.0
        for index, j in enumerate(order):
            grads = torch.autograd.grad(
                margins[j], tuple(states.values()), retain_graph=index + 1 < len(base)
            )
            for name, ds in displacements.items():
                if name == "M2":
                    full_start = timestamp(model)
                for (l, coeff), grad in zip(coeffs.items(), grads, strict=True):
                    if l not in ds:
                        continue
                    terms = (grad[0].float() @ ds[l]) * coeff
                    both = torch.stack([terms.sum(), terms[pos]]) + base[j]
                    row = result[name][l]
                    row["minimum"] = both if not index else torch.minimum(row["minimum"], both)
                    if not index:
                        row["one_pass"] = both
                if name == "M2":
                    full_contraction_s += timestamp(model) - full_start
            if not index:
                one_time = timestamp(model) - start_time - full_contraction_s
    exact_time = timestamp(model) - start_time - full_contraction_s
    for layers in result.values():
        for l, row in layers.items():
            layers[l] = dict(
                zip(
                    ("all", "subject", "one_pass_all", "one_pass_subject"),
                    torch.cat([row["minimum"], row["one_pass"]]).tolist(),
                )
            )
    return result, dict(base_tokens=base, one_pass_s=one_time, exact_s=exact_time)


def score(model, tok, request, probes, op, other, candidates):
    check(request)
    start = timestamp(model)
    steps = one_step(model, tok, request, op)
    step_time = timestamp(model) - start
    audit, full = {}, {}
    for l in candidates:
        full[l], audit[l] = actual(model, tok, request, probes, op, l)
    rows = []
    for p in probes:
        geom = geometry(model, tok, request, p, op, other)
        pred, timing = linearize(model, tok, request, p, op.duals, {"M2": full, "M3": steps})
        rows.append(dict(**p, **pred, M4=geom, **timing))
    return dict(case_id=request.id, M1=audit, probes=rows, one_step_s=step_time)
