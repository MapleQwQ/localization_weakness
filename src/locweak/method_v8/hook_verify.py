"""Token-site interventions on the same displacement as the guarded real edit."""

import torch
from ..model_utils import module_hook, subject_tokens
from .data import check
from .operators import down
from .margins import margin
from .scorers import actual


def verify(model, tok, request, probes, op, layers):
    check(request)
    results = {}
    for l in layers:
        delta, audit = actual(model, tok, request, probes, op, l)
        row = results[l] = dict(bf16_actual=audit["margins"])
        module = down(model, l)
        before = module.weight.detach().clone()
        for mode in ("all_tokens", "subject_only", "non_subject"):
            values = row["hook_" + mode] = []
            for p in probes:
                pos = subject_tokens(tok, p["prompt"], p["subject"])[-1]

                def inject(module, args, output):
                    coeff = args[0].float() @ op.duals[l]
                    if mode != "all_tokens":
                        mask = torch.arange(coeff.shape[1], device=coeff.device) == pos
                        coeff *= mask if mode == "subject_only" else ~mask
                    return (output.float() + coeff.unsqueeze(-1) * delta).to(output.dtype)

                with module_hook(module, inject):
                    values.append(margin(model, tok, p))
            if not torch.equal(before, module.weight):
                raise RuntimeError("Hook changed base weights")
        row["base"] = [margin(model, tok, p) for p in probes]
    return dict(
        case_id=request.id,
        layers=results,
        probes=probes,
        weight_dtype=str(module.weight.dtype),
        hook_arithmetic="float32",
        weight_restored=True,
    )
