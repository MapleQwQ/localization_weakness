"""Numerical gate only. No endpoint scans or candidate selection."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..editors.rome_editor import ROMEEditor
from ..method_v9.trajectory import down
from ..model_utils import encode_completion, get_layer_module, get_num_layers, hidden, module_hook, tokenize
from ..weight_guard import WeightGuard
from . import r4_ret, r4_runner as runner
from .evaluate import correlation
from .functional import margin

IDS = ("4593", "1756", "14270")


def probes(model, tok, a, meta):
    """Match collector sequence lengths exactly. Never re-greedy after editing."""
    for j, text in enumerate(meta["eval_view"]):
        ids, start = encode_completion(tok, model, text, meta["target"])
        mask = a["mask"][j]
        labels = ids[0, start:]
        if labels.tolist() != a["tokens"][j, mask].tolist():
            raise ValueError("Changed completion")
        yield f"q{j}", ids[:, :-1], labels, a["m0_pos"][j, mask], a["T_pos"][:, :, j][..., mask]
    for f in ("bg", "sub"):
        texts = meta["bg"] if f == "bg" else meta["negative_prompts"][f]
        for b, text in enumerate(texts):
            ids = tokenize(tok, model, text).input_ids
            labels = torch.as_tensor(a["old_id_" + f][b:b+1], device=ids.device)
            yield (f + str(b), ids, labels, a["m0_neg_" + f][b:b+1],
                   a["T_neg_" + f][:, :, b, :, None])


@torch.no_grad()
def affine_check(model, ids, layer, ops):
    """Replay a real frozen block at a fixed input with the residual add in FP32.

    Compare dense linear U applied inside the block to the factored output
    change. Isolate this identity from rounding W+U back to the checkpoint dtype.
    """
    block = get_layer_module(model, layer)
    saved = []
    handle = block.register_forward_pre_hook(lambda m, x, kw: saved.append((x, kw)), with_kwargs=True)
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    (args, kwargs), = saved
    keys = []

    def promote(module, inputs, output):
        keys.append(inputs[0].float())
        return output.float()

    with module_hook(down(model, layer), promote):
        base = hidden(block(*args, **kwargs))
    k, = keys
    errors = []
    for op in ops:
        dense = torch.outer(op.v1, op.dual)

        def inject(module, inputs, output):
            return output.float() + F.linear(inputs[0].float(), dense)

        with module_hook(down(model, layer), inject):
            change = hidden(block(*args, **kwargs)) - base
        predicted = (k @ op.dual).unsqueeze(-1) * op.v1
        error = (change - predicted).abs().amax()
        # Residual cancellation is relative to the original state magnitude.
        tolerance = 8 * torch.finfo(torch.float32).eps * (1 + base.abs().amax() + predicted.abs().amax())
        errors.append(dict(max_abs=float(error), tolerance=float(tolerance), passed=bool(error <= tolerance)))
    return errors


@torch.no_grad()
def forward(model, ids, labels, layers):
    states = {}
    with ExitStack() as hooks:
        for l in layers:
            def projection(m, x, out, j=l):
                states[j] = [x[0], out]

            def block(m, x, out, j=l):
                states[j].append(hidden(out))

            hooks.enter_context(module_hook(down(model, l), projection))
            hooks.enter_context(module_hook(get_layer_module(model, l), block))
        z = model(input_ids=ids, use_cache=False).logits[0, -len(labels):].float()
    return margin(z, labels).cpu().numpy(), states


@torch.no_grad()
def exact(model, queries, baseline, op, layer, editor, scale):
    name = op.site + ".weight"
    module = down(model, layer)
    value = scale * op.v1
    errors, changes = [], []
    with WeightGuard(model, [name], allow_zero=True, device_snapshot=True) as guard:
        if editor == "rome":
            ROMEEditor.apply_rank_one(module, op.dual, value)
        else:
            # Match apply_projected_update: AlphaEdit rounds U before adding.
            module.weight.add_(torch.outer(value, op.dual).to(module.weight))
        for (label, ids, tokens, base, _), states in zip(queries, baseline, strict=True):
            edited, after = forward(model, ids, tokens, [layer])
            changes.extend((edited - base).tolist())
            k, y, h = states[layer]
            _, y1, h1 = after[layer]
            dh = h1.float() - h.float()
            expected = (k.float() @ op.dual).unsqueeze(-1) * value
            errors.append(torch.stack([(dh - expected).abs().amax(),
                                       (dh - (y1.float() - y.float())).abs().amax()]))
    if not guard.weight_restored:
        raise AssertionError(f"WeightGuard did not restore {name}")
    ideal, residual = torch.stack(errors).amax(0).tolist()
    return dict(exact=changes, weight_delta_l2=guard.delta_l2, max_restoration_byte_diff=0.,
                max_block_vs_ideal_abs=ideal, max_block_vs_projection_abs=residual)


def summarize(rows):
    x = np.concatenate([r["exact"] for r in rows])
    y = np.concatenate([r["predicted"] for r in rows])
    large = np.abs(x) >= .05
    rho = correlation(x, y, ranks=True)
    sign = float((np.sign(x[large]) == np.sign(y[large])).mean()) if large.any() else None
    diff = max(r["max_restoration_byte_diff"] for r in rows)
    passed = (np.isfinite(x).all() and np.isfinite(y).all() and rho is not None and rho >= .8
              and sign is not None and sign >= .85 and diff == 0)
    return dict(n=x.size, nontrivial=int(large.sum()), spearman=rho, sign_agreement=sign,
                max_restoration_byte_diff=diff, status="PASS" if passed else "FAIL")


def verify(model, tok, tag, requests, layers):
    bank = runner.background(model, tok, count=4)
    adapters, prepared, _ = runner.prepare(model, tok, tag, requests)
    rows, affine, issues, cases = [], [], [], {}
    for req in requests:
        groups = runner.native(model, tok, req, adapters, prepared)
        a, meta = runner.measure(model, tok, req, groups, bank,
                                 runner.R3 / "fresh20" / tag / f"{req.id}.npz", diagnostic=False)
        queries = list(probes(model, tok, a, meta))
        cases[req.id] = dict(meta, probes={label: dict(tokens=tokens.tolist(), m0=base.tolist())
                                          for label, _, tokens, base, _ in queries})
        baseline = []
        for label, ids, tokens, base, _ in queries:
            m, states = forward(model, ids, tokens, layers)
            np.testing.assert_allclose(m, base, rtol=0, atol=1e-5)
            baseline.append(states)
        for l in layers:
            for e, editor in enumerate(runner.EDITORS):
                ops = [group[l] for group in groups[3*e:3*e+3]]
                valid = np.isfinite(a["frobenius"][e, :, l]) & np.isfinite(a["tau_max"][e, :, l])
                if not valid.all():
                    issues.append(dict(case_id=req.id, editor=editor, layer=l, invalid=np.where(~valid)[0].tolist()))
                    continue
                errors = affine_check(model, queries[0][1], l, ops)
                affine.append(dict(case_id=req.id, layer=l, editor=editor, sources=errors))
                for i, op in enumerate(ops):
                    for variant, threshold in (("RET", None), ("RET-Cal0", 0.), ("RET-Cal2", 2.)):
                        scale = 1. if threshold is None else float(r4_ret.dose(a, e, threshold)[i, l])
                        result = exact(model, queries, baseline, op, l, editor, scale)
                        pred = np.concatenate([p[e, i, l] for *_, p in queries]).astype(float) * scale
                        rows.append(dict(case_id=req.id, editor=editor, layer=l, source=i, variant=variant,
                                         scale=scale, predicted=pred.tolist(), **result,
                                         probes=[label for label, _, tokens, *_ in queries for _ in tokens]))
        print(f"{tag} {req.id} checked", flush=True)
    gates = {}
    for variant in ("RET", "RET-Cal0", "RET-Cal2"):
        selected = [r for r in rows if r["variant"] == variant]
        if selected:
            gates[variant] = summarize(selected)
            for editor in runner.EDITORS:
                group = [r for r in selected if r["editor"] == editor]
                if group:
                    gates[variant + "/" + editor] = summarize(group)
    passed = (not issues and all(s["passed"] for r in affine for s in r["sources"])
              and all(g["status"] == "PASS" for g in gates.values()))
    return dict(model=tag, layers=layers, status="PASS" if passed else "FAIL", gates=gates,
                invalid=issues, affine_fp32=affine, cases=cases, measurements=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=runner.PHASE7_MODELS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=runner.OUT / "verify")
    args = parser.parse_args(argv)
    model, tok, identity = runner.load_model_bf16(args.model, device_map={"": torch.device(args.device)})
    depth = get_num_layers(model)
    report = verify(model, tok, args.model, [runner.request(i) for i in IDS], [1, depth//2, depth-3])
    report.update(identity=identity, **{k: v for k, v in runner.stamp(args.model, "fresh20").items()
                                      if k != "model"})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.model}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], report["gates"])
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
