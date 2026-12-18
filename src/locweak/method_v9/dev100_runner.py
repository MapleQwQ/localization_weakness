"""Single-GPU CORE-Loc confirmation and forward-only calibration-free shortlisting."""
import argparse
from contextlib import ExitStack
import json
from types import SimpleNamespace

from scipy.stats import rankdata
import torch

from ..editors.rome_editor import ROMEEditor
from ..empirical.alphaedit_editor import SingleLayerAlphaEditEditor
from ..model_utils import (get_mlp_down_proj_name, get_num_layers, last_token_logits,
                           module_hook, subject_tokens, tokenize)
from ..weight_guard import WeightGuard
from . import data, probes_v2 as bank_io, replay, selectors, trajectory as tr
from .pilot_runner import _target, atomic, digest, writer

DEV = "dev100"
FREE = "calfree-pilot"


def other_editor(editor):
    return {"rome": "alphaedit", "alphaedit": "rome"}[editor]


def candidate_union(rank, donor_rank):
    return sorted(set(rank[:4]) | set(donor_rank[:4]))


def audit_ids():
    splits = data.load_splits()
    return {r["id"] for s in ("empirical", "historical_holdout") for r in splits[s][:3]}


def edit_request(row):
    return SimpleNamespace(**{k: row[k] for k in ("id", "prompt", "subject", "target")})


def w0_cache(model, tok, request, editor, hp, layers):
    cls = {"rome": ROMEEditor, "alphaedit": SingleLayerAlphaEditEditor}[editor]
    return cls(hp).w0_cache(model, tok, request, layers)


def probe_batch(model, tok, request, queries):
    kinds = ["edit", *(q["kind"] for q in queries)]
    pairs = [(request.prompt, request.target)] + [
        (q["prompt"], q.get("y_base", request.target)) for q in queries]
    return kinds, replay.ProbeBatch(model, tok, pairs)


def winner(kinds, base, by_layer):
    return selectors.R2_Counterfactual_H({
        l: selectors.summarize(kinds, scores, base) for l, scores in by_layer.items()})


def bf16_audit(kinds, base, hook, actual):
    if hook.keys() != actual.keys():
        raise ValueError("Audit support mismatch")
    errors, flips = [], 0
    for layer in hook:
        for a, b in zip(hook[layer], actual[layer], strict=True):
            errors.extend(abs(x - y) for x, y in zip(a["token_margins"], b["token_margins"], strict=True))
            flips += int((a["min_margin"] > 0) != (b["min_margin"] > 0))
    predicted, materialized = (winner(kinds, base, v) for v in (hook, actual))
    return dict(max_token_margin_error=max(errors), sign_flip_count=flips,
                hook_winner=predicted, bf16_winner=materialized,
                winner_matches_bf16=predicted == materialized)


def materialized_scores(model, layer, dual, delta, batch):
    name = get_mlp_down_proj_name(model, layer) + ".weight"
    with WeightGuard(model, [name], allow_zero=True, device_snapshot=True):
        ROMEEditor.apply_rank_one(tr.down(model, layer), dual.float(), delta.float())
        return batch.score(model)


def oprank_top4(transfer, spillover):
    quality = rankdata([-v for v in transfer]) + rankdata(spillover)
    return sorted(range(len(quality)), key=lambda l: (quality[l], l))[:4]


@torch.no_grad()
def oprank(model, tok, prompt, subject, frozen, editor, hp):
    """No label or target-filtered prompts. All keys are bare last-subject activations."""
    layers = range(get_num_layers(model))
    blind = SimpleNamespace(prompt=prompt, subject=subject)
    cache = w0_cache(model, tok, blind, editor, hp, layers)
    duals = {l: tr.extract_editor_dual(model, tok, blind, l, editor, hp, cache) for l in layers}
    contexts = {q["kind"]: q["prompt"] for q in frozen["positives"]}
    pairs = [(prompt, subject), (contexts["c0_enc"], subject), (contexts["c0_rec"], subject)]
    pairs.extend((q["prompt"], q["subject"]) for q in frozen["candidates"])
    inputs = tokenize(tok, model, [p for p, _ in pairs], padding=True, padding_side="right")
    positions = [subject_tokens(tok, p, s)[-1] for p, s in pairs]
    rows = torch.arange(len(pairs), device=inputs.input_ids.device)
    projections = {}

    with ExitStack() as stack:
        for l in layers:
            def capture(module, args, layer=l):
                projections[layer] = args[0][rows, positions].float() @ duals[layer].float()

            stack.enter_context(module_hook(tr.down(model, l), capture, pre=True))
        last_token_logits(model, **inputs)
    dots = torch.stack([projections[l] for l in layers])
    if not torch.isfinite(dots).all() or (dots[:, 0] == 0).any():
        raise ValueError("Undefined OpRank coupling")
    relative = dots / dots[:, :1]
    transfer = relative[:, 1:3].mean(1).tolist()
    # Absent contrasts give every layer the same spillover midrank.
    spill = relative[:, 3:].abs().mean(1).tolist() if len(pairs) > 3 else [0.] * len(layers)
    return dict(oprank_top4=oprank_top4(transfer, spill), transfer=transfer, spillover=spill,
                n_candidates=len(pairs) - 3, stride_4=list(layers[::4])), cache, duals


def run_case(model, tok, request, editor, hp, queries, *, rank=None, donor_rank=None,
             audit=False, frozen=None, reuse=None):
    dev = rank is not None
    if dev and (donor_rank is None or reuse is not None):
        raise ValueError("DEV requires a donor ranking and fresh trajectories")
    args = model, tok, request
    layers, details = {}, {}
    if dev:
        support = candidate_union(rank, donor_rank)
        cache = w0_cache(*args, editor, hp, support)
        duals = {l: tr.extract_editor_dual(*args, l, editor, hp, cache) for l in support}
        details.update(top4=rank[:4], donor_top4=donor_rank[:4])
    else:
        details, cache, duals = oprank(model, tok, request.prompt, request.subject, frozen, editor, hp)
        support = sorted(set(details["oprank_top4"]) | set(details["stride_4"]))
        details["reused"] = []
    kinds, batch = probe_batch(*args, queries)
    base = reuse["base"] if reuse else batch.score(model)
    deltas, actual, hook = {}, {}, {}
    for l in support:
        item = layers[str(l)] = {}
        if not dev and reuse and str(l) in reuse["layers"]:
            item["final"] = reuse["layers"][str(l)]["final"]
            details["reused"].append(l)
            continue
        traj = tr.run_trajectory_checkpoints(
            *args, l, editor, hp, cache, checkpoints=(5,), run_to_terminal=True)
        if dev:
            item["m5"] = replay.eval_nonlinear_replay(model, tok, l, duals[l], traj["delta_5"], batch)
        delta = traj["delta_final"]
        if dev and request.id in data.PILOT_20_IDS and l in rank[:2]:
            subjects = [request.subject, *(q["subject"] for q in queries)]
            sites = replay.eval_causal_decomposition(model, tok, l, duals[l], delta, batch, subjects)
            item["final"] = sites["all_token"]
            item["causal"] = sites
        else:
            item["final"] = replay.eval_nonlinear_replay(model, tok, l, duals[l], delta, batch)
        if dev and l in rank[:4]:
            deltas[l] = delta
            if audit:
                hook[l] = item["final"]
                actual[l] = materialized_scores(model, l, duals[l], delta, batch)
    if dev:
        linear = replay.eval_first_order_linear(
            model, tok, batch, {l: duals[l] for l in deltas}, deltas, base=base)
        for l, scores in linear.items():
            layers[str(l)]["linear"] = scores
        if audit:
            details["audit"] = bf16_audit(kinds, base, hook, actual)
    return dict(case_id=request.id, kinds=kinds, base=base, layers=layers, **details)


def result_path(mode, tag, editor):
    folder = {DEV: "dev100", FREE: "calfree_pilot"}[mode]
    return bank_io.OUT / folder / f"{tag}_{editor}.jsonl"


def record_identity(mode, tag, editor, bank, i):
    # A pilot row may come from either bank. Bind the entire per-backbone slice.
    sha = digest([bank["identity"], bank["records"][i], bank["backbones"][tag][i]])
    return dict(version=bank_io.VERSION, model=tag, editor=editor, mode=mode, probe_sha=sha)


def load_records(mode, tag, editor, bank, rank=None, donor_rank=None, *, complete=False):
    path = result_path(mode, tag, editor)
    ids = set(bank["records"] if mode == DEV else data.PILOT_20_IDS)
    records = {}
    audited = audit_ids() if mode == DEV else set()
    for row in data.jsonl([path] if path.exists() else []):
        i = row["case_id"]
        if i not in ids or i in records or any(
                row.get(k) != v for k, v in record_identity(mode, tag, editor, bank, i).items()):
            raise ValueError(f"Invalid resume record {path} {i}")
        kinds = ["edit", *(q["kind"] for q in bank_io.queries(bank, tag, i))]
        if row["kinds"] != kinds or len(row["base"]) != len(kinds):
            raise ValueError(f"Invalid batch {i}")
        if mode == DEV:
            if (row["top4"] != rank[:4] or row["donor_top4"] != donor_rank[:4]
                    or ("audit" in row) != (i in audited)):
                raise ValueError(f"Changed calibration or audit panel {i}")
            support = candidate_union(rank, donor_rank)
        else:
            depth = data.PHASE7_MODELS[tag].depth
            if (row["stride_4"] != list(range(0, depth, 4)) or len(row["transfer"]) != depth
                    or row["oprank_top4"] != oprank_top4(row["transfer"], row["spillover"])):
                raise ValueError(f"Invalid calibration-free support {i}")
            support = set(row["stride_4"]) | set(row["oprank_top4"])
        if set(row["layers"]) != set(map(str, support)):
            raise ValueError(f"Incomplete layer union {i}")
        for l in support:
            item = row["layers"][str(l)]
            keys = ["final"]
            if mode == DEV:
                keys.append("m5")
                if l in rank[:4]:
                    keys.append("linear")
                if i in data.PILOT_20_IDS and l in rank[:2]:
                    causal = item.get("causal", {})
                    if (causal.get("all_token") != item["final"]
                            or any(len(causal.get(s, [])) != len(kinds) for s in replay.SITES)):
                        raise ValueError(f"Missing decomposition {i}")
            if any(len(item[k]) != len(kinds) for k in keys):
                raise ValueError(f"Incomplete scores {i}")
        records[i] = row
    if complete and set(records) != ids:
        raise ValueError(f"Incomplete cell {path}")
    return records


def reusable_dev(tag, editor, bank):
    """Reuse only matching final margins. No ranking or calibration input is loaded."""
    path = result_path(DEV, tag, editor)
    if not path.exists():
        return {}
    result = {}
    for row in data.jsonl([path]):
        i = row["case_id"]
        if i not in data.PILOT_20_IDS or any(
                row.get(k) != v for k, v in record_identity(DEV, tag, editor, bank, i).items()):
            continue
        kinds = ["edit", *(q["kind"] for q in bank_io.queries(bank, tag, i))]
        if (i in result or row["kinds"] != kinds or len(row["base"]) != len(kinds)
                or any(len(layer["final"]) != len(kinds) for layer in row["layers"].values())):
            raise ValueError(f"Invalid reusable DEV scores {i}")
        result[i] = row
    return result


def run_cell(mode, tag, editor):
    path = result_path(mode, tag, editor)
    if mode == DEV:
        bank = bank_io.load_bank("dev100")
        rank, _ = data.calibration(tag, editor)
        donor_rank, _ = data.calibration(tag, other_editor(editor))
        audited, reuse = audit_ids(), {}
    else:
        bank = bank_io.pilot_bank()
        rank = donor_rank = None
        audited, reuse = set(), reusable_dev(tag, editor, bank)
    rows = bank_io.panel("dev100" if mode == DEV else "pilot20")
    records = load_records(mode, tag, editor, bank, rank, donor_rank)
    if len(records) == len(rows):
        return
    lines = [json.dumps(r, allow_nan=False) + "\n" for r in records.values()]
    hp = data.load_hparams(tag, editor)
    model, tok = _target(tag)
    for i, row in rows.items():
        if i in records:
            continue
        result = run_case(model, tok, edit_request(row), editor, hp, bank_io.queries(bank, tag, i),
                          rank=rank, donor_rank=donor_rank, audit=i in audited,
                          frozen=bank["records"][i], reuse=reuse.get(i))
        record = dict(result, **record_identity(mode, tag, editor, bank, i))
        lines.append(json.dumps(record, allow_nan=False) + "\n")
        atomic(path, "".join(lines))
        print(f"{mode} {tag} {editor} completed {i}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=(DEV, FREE), required=True)
    parser.add_argument("--model", choices=data.PHASE7_MODELS, required=True)
    parser.add_argument("--editor", choices=data.EDITORS, required=True)
    args = parser.parse_args(argv)
    with writer(result_path(args.mode, args.model, args.editor)):
        run_cell(args.mode, args.model, args.editor)


if __name__ == "__main__":
    main()
