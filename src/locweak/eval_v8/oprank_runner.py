"""Generate blind sibling banks and seal every selection before any outcome join."""

import random

import numpy as np
import torch

from ..assets import read_json
from ..empirical.config import PHASE7_MODELS
from ..empirical.journal import journal
from ..empirical.runner import _editor
from ..method_v8 import siblings_v2, siblings_v3
from ..method_v8.analyze_iter3 import factorial
from ..method_v8.data import check
from ..method_v8.iter2_runner import preload_factors, probe_keys
from ..method_v8.operators import operators
from ..method_v8.oprank import pick, projections, scores
from ..model_utils import subject_tokens
from ..phase4_utils import atomic_write, fingerprint, freeze
from . import protocol as p
from .scan_runner import factor_files, load


def generate(model, tok, prompt, subject, original_target, bank):
    args = (prompt, subject, original_target)
    if bank == "cotarget":
        return siblings_v3.elicit(model, tok, *args)
    if bank != "category":
        raise ValueError(f"Unknown sibling bank {bank}")
    raw = siblings_v2.elicit(model, tok, *args)["raw_generation"]
    return siblings_v3.parse(tok, raw, *args)


def rerank(model, tok, accepted, old):
    for c in accepted:
        c["logp"] = siblings_v3.full_logp(model, tok, c["prompt"], c["subject"], old)
    return siblings_v3.select(accepted, "logp", 2)


def siblings(tag):
    lock = p.checked_lock()
    _, requests = p.load_holdout_panel()
    model, tok, meta = load(tag)
    desc = dict(lock=lock, model=meta, split=p.SPLIT)
    with journal(p.DATA, tag, desc, ("case_id",)) as (seen, append):
        for r in requests:
            if (r.id,) in seen:
                continue
            row = {}
            for name in ("cotarget", "category"):
                record = generate(
                    model, tok, r.prompt, r.subject, r.original_target, name
                )
                rerank(model, tok, record["accepted"], r.original_target)
                row[name] = record
            append(dict(case_id=r.id, **row))
    records = {
        i: r for (i,), r in p.strict_records(p.DATA, tag, ("case_id",), desc).items()
    }
    if set(records) != {r.id for r in requests}:
        raise ValueError("Incomplete sibling bank")
    freeze(p.DATA / f"bank_{tag}.json", dict(identity=desc, records=records))

    def cell(text):
        return " ".join(str(text).splitlines()).replace("|", "\\|")

    lines = [
        "# Blind sibling review",
        "",
        "Mark whether each sibling prompt admits the original answer.",
    ]
    for r in random.Random(p.SEED).sample(requests, 15):
        lines.extend(
            [
                "",
                f"## {cell(r.id)}",
                "",
                cell(r.prompt),
                "",
                f"Subject {cell(r.subject)} · Original answer {cell(r.original_target)}",
                "",
                "| Bank | Sibling prompt | Selected in top two | Valid sibling? |",
                "| --- | --- | --- | --- |",
            ]
        )
        for name in ("cotarget", "category"):
            accepted = records[r.id][name]["accepted"]
            selected = siblings_v3.select(accepted, "logp", 2)
            for c in accepted:
                lines.append(
                    f"| {name} | {cell(c['prompt'])} | {'yes' if c in selected else 'no'} | |"
                )
            if not accepted:
                lines.append(f"| {name} | No accepted siblings | | |")
    sheet = "\n".join(lines) + "\n"
    atomic_write(
        p.OUT / f"blind_sibling_sample_{tag}.md", lambda f: f.write(sheet.encode())
    )


def preload(tag, meta, names):
    layers = range(PHASE7_MODELS[tag].depth)
    paths = [path for name in names for path in factor_files(tag, name, meta, layers)]
    size = sum(path.stat().st_size for path in paths)
    # Leave space for online forward passes and a committed edit on the timing GPU.
    gpu = torch.cuda.mem_get_info(0)[0] > size + 10 * 2**30
    devices = dict.fromkeys(layers, torch.device("cuda:0")) if gpu else None
    editors = {name: _editor(tag, name, None, None) for name in names}
    factors = {
        name: preload_factors(e, layers, devices=devices) for name, e in editors.items()
    }
    return editors, factors, "gpu" if gpu else "pinned_cpu"


def prefixes(tok, r):
    check(r)
    return [
        dict(
            prompt=text,
            subject=r.subject,
            subject_last_pos=subject_tokens(tok, text, r.subject)[-1],
        )
        for text in (template.format(r.prompt) for template in p.PREFIXES)
    ]


@torch.inference_mode()
def project(model, tok, entries, layers, op, other=None):
    keys = probe_keys(model, tok, entries, layers)

    def coeff(duals):
        return torch.stack([keys[l] @ duals[l] for l in layers], dim=1).cpu().tolist()

    values = {"coeff_op": coeff(op.duals)}
    if other is not None:
        values["coeff_other_op"] = coeff(other.duals)
        values["cos_raw"] = (
            torch.stack(
                [
                    torch.cosine_similarity(keys[l], op.means[l][None, :])
                    for l in layers
                ],
                dim=1,
            )
            .cpu()
            .tolist()
        )
    return [
        dict(**c, M4={str(l): {k: v[i][l] for k, v in values.items()} for l in layers})
        for i, c in enumerate(entries)
    ]


def primary_picks(projected, depth, pair):
    c = projections(projected[:2], "pos_prefix", "coeff_op", depth)
    b = projections(projected[2:], "neg_sibling", "coeff_op", depth)
    vector = scores(c, b)
    return [pick(vector), pick(vector, pair)]


def primary_entries(tok, r, selected):
    return [
        *(dict(**c, group="pos_prefix") for c in prefixes(tok, r)),
        *(dict(**c, group="neg_sibling") for c in selected),
    ]


@torch.inference_mode()
def scored_request(model, tok, r, record, editor, editors, factors, layers, pair):
    check(r)
    other = next(name for name in editors if name != editor)
    op = operators(model, tok, r, editors[editor], layers, factors=factors[editor])
    swapped = operators(model, tok, r, editors[other], layers, factors=factors[other])
    accepted = record["cotarget"]["accepted"]
    chosen = siblings_v3.select(accepted, "logp", 2)
    primary = project(model, tok, primary_entries(tok, r, chosen), layers, op, swapped)
    remaining = [c for c in accepted if c not in chosen]
    extras = [
        dict(**c, group="neg_sibling")
        for c in remaining + record["category"]["accepted"]
    ]
    extra = project(model, tok, extras, layers, op, swapped) if extras else []
    row = dict(
        case_id=r.id,
        prefixes=primary[:2],
        cotarget=primary[2:] + extra[: len(remaining)],
        category=extra[len(remaining) :],
    )
    variants, signals = factorial(
        row, record, {"all_layers": list(layers), "top_mean": {"2": pair}}
    )
    picks = {k.removeprefix(p.PRIMARY + " "): v for k, v in variants.items()}
    if primary_picks(primary, len(layers), pair) != [
        picks["OpRank-AllL"],
        picks["OpRank-Top2"],
    ]:
        raise ValueError("Primary scoring and ablation path disagree")
    row.update(
        picks=picks,
        signals={
            k: v.tolist() if np.isfinite(v).all() else None for k, v in signals.items()
        },
    )
    return row


def score(tag, editor):
    lock = p.checked_lock()
    _, requests = p.load_holdout_panel()
    model, tok, meta = load(tag)
    bank = read_json(p.DATA / f"bank_{tag}.json")
    desc = dict(lock=lock, model=meta, split=p.SPLIT)
    if bank["identity"] != desc or set(bank["records"]) != {r.id for r in requests}:
        raise ValueError("Bank panel or identity mismatch")
    desc.update(editor=editor, bank=fingerprint(bank))
    directory = p.OUT / "oprank"
    stem = f"{tag}_{editor}"
    with journal(directory, stem, desc, ("case_id",)) as (seen, append):
        pending = [r for r in requests if (r.id,) not in seen]
        if pending:
            editors, factors, _ = preload(tag, meta, p.EDITORS)
            layers = range(PHASE7_MODELS[tag].depth)
            for r in pending:
                append(
                    scored_request(
                        model,
                        tok,
                        r,
                        bank["records"][r.id],
                        editor,
                        editors,
                        factors,
                        layers,
                        p.TOP2[tag][editor],
                    )
                )
    records = p.strict_records(directory, stem, ("case_id",), desc)
    if set(records) != {(r.id,) for r in requests}:
        raise ValueError("Incomplete score panel")
    freeze(
        directory / (stem + ".seal.json"),
        dict(
            identity=desc, sha256={i: fingerprint(row) for (i,), row in records.items()}
        ),
    )
