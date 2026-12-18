"""Single-model Pilot-20 collector. No outcome-based decisions."""

import argparse
import json
import math
from dataclasses import replace

import torch
from transformers import AutoTokenizer

from ..editors.rome_editor import ROMEEditor
from ..empirical.alphaedit_editor import SingleLayerAlphaEditEditor
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..empirical.fast_eval import compute_target_nll
from ..method_v9 import data
from ..method_v9 import trajectory as tr
from ..method_v12 import r6_surrogate as lds
from ..phase4_utils import file_sha, fingerprint, lock
from ..types import LocalizationResult
from . import probes, response, scores
from .protocol import (
    EDITORS,
    OUT,
    TAGS,
    canonical,
    commit,
    fixed,
    identity,
    keys,
    layers,
    mismatches,
    read,
    signature,
)


def frozen_editor(tag, name, model, meta):
    hp = data.load_hparams(tag, name)
    editor = ROMEEditor(hp) if name == "rome" else SingleLayerAlphaEditEditor(hp)
    src = data.identity(tag, name)
    cfg = editor.config(model, LocalizationResult("scan", (0,)))
    cov = data.P7 / "cov_cache" / tag
    info = json.loads((cov / "metadata.json").read_text())
    if (
        meta != src["model"]
        or fingerprint(cfg) != identity(tag, name, 0)["config"]
        or info["checkpoint_identity"] != meta["checkpoint_identity"]
        or fingerprint(info) != src["cov_sha256"]
    ):
        raise ValueError(f"Checkpoint, covariance or editor mismatch {tag}/{name}")
    for p in layers(tag):
        filename = ("layer_" if name == "rome" else "null_u_layer_") + f"{p}.pt"
        if file_sha(cov / filename) != info["layers"][str(p)]["sha256"][filename]:
            raise ValueError(f"Covariance drift {filename}")
    return editor


def forecast(model, tok, req, name, hp):
    cache = tr.w0_cache(model, tok, req, name, hp)
    training, _ = lds.extract(model, tok, req, name, hp, cache, k=7)
    v, stops = lds.rollout(training, hp, name, horizon=20)
    return cache, v[-1], stops


def replay(model, tok, req, editor, p, batch):
    location = LocalizationResult("scan", (p,))
    w = tr.down(model, p).weight.detach()
    original = w.clone()
    # BaseEditor.edit owns the byte-checking WeightGuard. Measure the actual
    # assigned BF16 displacement, which need not itself be rank one.
    with editor.edit(
        model, tok, req, location, allow_zero=True, device_snapshot=True
    ) as edit:
        nll = compute_target_nll(model, tok, req.prompt, req.target)
        real = response.logits(model, batch).float()
        delta = w.float() - original.float()
    if not edit.weight_restored or not torch.equal(
        w.view(torch.uint8), original.view(torch.uint8)
    ):
        raise AssertionError("Unrestored editor weight")
    if not math.isfinite(nll):
        raise FloatingPointError("Nonfinite NLL")
    return (
        real,
        delta,
        {
            "weight_restored": True,
            "config": fingerprint(edit.config),
            "param_update_norm": edit.delta_l2,
            "nll_after": nll,
            "relative_norm": edit.delta_l2 / float(original.float().norm()),
        },
    )


def endpoint(model, tok, req, editor, prepared, probe, row, official):
    batch, base, y, meta = probe
    name, p = row["editor"], row["layer"]
    cache, v, stops, setup = prepared
    start = tr.clock(model)
    try:
        d = tr.extract_editor_dual(model, tok, req, p, name, editor.hparams, cache)
    except ValueError as exc:
        if str(exc) != "Singular ROME projection":
            raise
        row.update(failure="undefined_action", reason=str(exc))
        return
    primal, shift = response.jvp(model, batch, p, (v[p], d))
    if not torch.equal(primal.float(), base):
        raise ArithmeticError("JVP primal mismatch")
    pred = base + shift.float()
    # Time the actual selector including full-vocabulary rival selection.
    primary = [0, 1, 2, *meta["panels"][probes.PRIMARY]]
    predicted_radius = scores.radius(
        torch.cat(
            [
                m
                for i, m in enumerate(scores.margins(pred, y)[0].split(meta["lengths"]))
                if i in primary
            ]
        )
    )
    predicted = tr.clock(model)
    request = replace(req, metadata={**req.metadata, f"_w0_{name}_cache": cache})
    try:
        real, delta, info = replay(model, tok, request, editor, p, batch)
    except AssertionError as exc:
        # WeightGuard restores in finally. Never suppress a restoration error.
        if not str(exc).startswith("Expected a finite, nonzero edit"):
            raise
        raise FloatingPointError(str(exc)) from exc
    edited = tr.clock(model)
    row.update(info, source=official["fingerprint"])
    bad = mismatches(row, official)
    if bad:
        row.update(
            failure="pairing",
            fields=bad,
            expected={k: official[k] for k in ("param_update_norm", "nll_after")},
        )
        return
    primal, shift = response.jvp(model, batch, p, delta)
    if not torch.equal(primal.float(), base):
        raise ArithmeticError("Real-action primal mismatch")
    linear = base + shift.float()
    result = scores.measure(
        base, real, pred, linear, y, meta["lengths"], meta["panels"]
    )
    if result["proxy"]["FROS_Exact"] != predicted_radius:
        raise AssertionError("Proxy changed after real edit")
    if not torch.isfinite(v[p]).all():
        raise FloatingPointError("Nonfinite forecast")
    row.update(
        result,
        probe=meta,
        v_norm=float(v[p].norm()),
        stop=int(stops[p]),
        timing=dict(
            **setup,
            proxy=predicted - start,
            edit=edited - predicted,
            diagnosis=tr.clock(model) - edited,
        ),
    )


def collect(tag, *, allow_positive_fact=False):
    rows = read(tag)
    todo = keys(tag) - rows.keys()
    print(
        tag,
        "shared",
        layers(tag),
        "count",
        len(layers(tag)),
        "SF",
        fixed(tag),
        "remaining",
        len(todo),
    )
    if not todo:
        return
    official = canonical(tag)
    stamp = signature(tag)
    tokenizer = AutoTokenizer.from_pretrained(
        PHASE7_MODELS[tag].path, local_files_only=True
    )
    audit = probes.Audit.full(tokenizer)
    pending = [r for r in probes.requests() if any(k[1] == r.id for k in todo)]
    screens = {
        r.id: probes.screened(r, audit, allow_positive_fact=allow_positive_fact)
        for r in pending
    }
    model, tok, meta = load_model_bf16(tag, device_map={"": torch.device("cuda:0")})
    ready = {}
    for req in pending:
        start = tr.clock(model)
        try:
            probe = response.prepare(model, tok, req, screens[req.id])
        except (FloatingPointError, ValueError) as exc:
            for name, i, p in sorted(todo):
                if i == req.id:
                    rows[name, i, p] = {
                        "tag": tag,
                        "editor": name,
                        "case_id": i,
                        "layer": p,
                        "signature": stamp,
                        "failure": "probe",
                        "reason": str(exc),
                        "audit": screens[i][-1],
                    }
            commit(tag, rows)
            print(tag, req.id, "probe failure", exc)
            continue
        ready[req.id] = (probe, tr.clock(model) - start)
    for name in EDITORS:
        editor = frozen_editor(tag, name, model, meta)
        prepared = {}
        for req in pending:
            if req.id in ready and any((name, req.id, p) in todo for p in layers(tag)):
                start = tr.clock(model)
                forecast_data = forecast(model, tok, req, name, editor.hparams)
                setup = {"forecast": tr.clock(model) - start, "base": ready[req.id][1]}
                prepared[req.id] = (*forecast_data, setup)
        # Layer-major order matches the canonical covariance cache usage.
        for p in layers(tag):
            for req in pending:
                key = name, req.id, p
                if key not in todo or req.id not in prepared:
                    continue
                row = {
                    "tag": tag,
                    "model": meta,
                    "editor": name,
                    "case_id": req.id,
                    "layer": p,
                    "signature": stamp,
                }
                try:
                    endpoint(
                        model,
                        tok,
                        req,
                        editor,
                        prepared[req.id],
                        ready[req.id][0],
                        row,
                        official[key],
                    )
                except FloatingPointError as exc:
                    row.update(failure="nonfinite", reason=str(exc))
                rows[key] = row
                commit(tag, rows)
                print(tag, key, row.get("failure", "paired"), len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=TAGS, required=True)
    parser.add_argument("--allow-positive-fact", action="store_true")
    args = parser.parse_args()
    tag = args.model
    with lock(OUT / f"{tag}.lock"):
        collect(tag, allow_positive_fact=args.allow_positive_fact)


if __name__ == "__main__":
    main()
