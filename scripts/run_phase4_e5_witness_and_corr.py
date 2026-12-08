"""E5 matched unrelated witnesses and eight-layer short-to-full correspondence."""

from phase4_cli import bind_requested_gpu

if __name__ == "__main__":
    bind_requested_gpu()

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
from itertools import combinations
import re
from time import perf_counter
import unicodedata

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from phase4_b2_runtime import (
    E4,
    E5,
    H,
    TAGS,
    assets,
    bank_for,
    bounds,
    cell,
    cli,
    difference,
    endpoint,
    full_outcomes,
    estimate,
    logbook,
    paired_blocks,
    paired_report,
    set_solver,
    summarize_blocks,
)
from phase4_runtime import editor_id, model_id, model_tag
from run_phase4_e4_factual_independent import (
    CORR,
    MANIFEST,
    POOL,
    encoded_specs,
    factual_setup,
    probe_witnesses,
    semantic_bank,
)
from locweak.editors.base import projection_weight
from locweak.editors.rome_editor import ROMEEditor, rewrite_batch, rewrite_key, rewrite_nll
from locweak.locators import witness
from locweak.locators.fper_loc import coarse_grid, target_loss
from locweak.model_utils import encode_completion, freeze_model, measure_cost, module_hook
from locweak.phase1 import _seeded
from locweak.phase4_utils import file_sha, freeze, hash_order, lock
from locweak.weight_guard import WeightGuard

HORIZONS = (1, 3, 7, 13)
FIELDS = ("Loc-Reg", H)


def alias(text):
    # Normalize parenthetical disambiguators, accents, punctuation and spacing.
    stem = re.sub(r"\s*\([^()]*\)\s*$", "", text)
    return "".join(c for c in unicodedata.normalize("NFKD", stem).casefold() if c.isalnum())


def donor_bank(pool, chosen):
    """Use every recorded relation and old/new entity ID for each donor alias."""
    path = assets.config()["counterfact"]
    if file_sha(path) != assets.read_json(POOL)["inputs"][path]:
        raise ValueError("CounterFact donor source differs from the structural freeze")
    raw = assets.read_json(path)
    facts = defaultdict(lambda: dict(relations=set(), answers=set()))
    spellings = defaultdict(set)
    for row in raw:
        w = row["requested_rewrite"]
        for a in (w["target_true"], w["target_new"]):
            spellings[alias(a["str"])].add(a["id"])
        f = facts[alias(w["subject"])]
        f["relations"].add(w["relation_id"])
        f["answers"].update(a["id"] for a in (w["target_true"], w["target_new"]))

    def keys(name):
        return {alias(name), *spellings[alias(name)]}

    # Join alternate surface names through known answer IDs in the raw corpus.
    by_id = defaultdict(set)
    for spelling, ids in spellings.items():
        for entity_id in ids:
            by_id[entity_id].add(spelling)

    def aliases_for(name):
        aliases = keys(name)
        for entity_id in spellings[alias(name)]:
            aliases.update(by_id[entity_id])
        return aliases

    reserved = set().union(*(aliases_for(r.subject) for r in chosen))
    entities, seen = [], set()
    for r in pool:
        name = r["subject"]
        aliases = aliases_for(name)
        if aliases & (reserved | seen):
            continue
        entries = [facts[a] for a in aliases if a in facts]
        entities.append(
            dict(
                entity=name,
                aliases=sorted(aliases),
                relations=sorted(set().union(*(f["relations"] for f in entries))),
                answers=sorted(set().union(*(f["answers"] for f in entries))),
            )
        )
        seen.update(aliases)
    return entities


def match_opportunities(semantic, candidates, *, caliper=0.25):
    """Find the lexicographic optimum over all distinct exact-count subsets."""

    def ordered(s):
        return s["margin"], s["length"], s["tie"]

    semantic = sorted(semantic, key=ordered)
    if len(semantic) > 2:
        raise ValueError("At most two semantic witnesses")
    best, chosen = None, None
    valid = [
        s
        for s in candidates
        if s["margin"] > 0 and any(abs(s["margin"] - t["margin"]) <= caliper for t in semantic)
    ]
    for subset in combinations(valid, len(semantic)):
        subset = sorted(subset, key=ordered)
        distances = [abs(a["margin"] - b["margin"]) for a, b in zip(semantic, subset)]
        if any(d > caliper for d in distances):
            continue
        length_cost = sum(abs(a["length"] - b["length"]) for a, b in zip(semantic, subset))
        if len(subset) == 2 and (
            subset[0]["margin"] == subset[1]["margin"] or semantic[0]["margin"] == semantic[1]["margin"]
        ):
            # Either alignment preserves the sorted margin distances.
            length_cost = min(
                length_cost, sum(abs(a["length"] - b["length"]) for a, b in zip(semantic, reversed(subset)))
            )
        rank = (sum(distances), length_cost, tuple(sorted(s["tie"] for s in subset)))
        if best is None or rank < best:
            best, chosen = rank, subset
    return chosen


def annotated(spec, tok, req):
    return dict(
        spec,
        margin=spec["base_old"] - spec["base_new"],
        length=len(tok(spec["entity"], add_special_tokens=False).input_ids),
        tie=hash_order([req.id, spec["entity"]]),
    )


def search(runner, req, row, sem, bank):
    started = perf_counter()
    valid = [annotated(s, runner.tokenizer, req) for s in sem["specs"] if s["valid"]]
    exclude = {alias(s["entity"]) for s in sem["specs"]} | {
        alias(req.subject),
        alias(req.target),
        alias(req.original_target),
    }
    answers = {row["old"]["id"], row["new"]["id"]}
    possible = (
        d
        for d in bank
        if not (exclude | answers).intersection(d["aliases"])
        and row["relation_id"] not in d["relations"]
        and not answers.intersection(d["answers"])
    )
    donors = sorted(possible, key=lambda d: hash_order([req.id, d["entity"]]))[:256] if valid else []
    candidates = []
    # 32 donor prompts per chunk, separate old/new passes of 32 sequences.
    for start in range(0, len(donors), 32):
        group = donors[start : start + 32]
        prompts = [row["template"].format(d["entity"]) for d in group]
        pairs = [
            witness.encode_witness_pair(runner.tokenizer, runner.model, p, req.original_target, req.target)
            for p in prompts
        ]
        pad = runner.tokenizer.pad_token_id
        olds, news = [
            witness.score_encoded_batch(runner.model, [pair[j] for pair in pairs], pad) for j in (0, 1)
        ]
        for d, p, o, n in zip(group, prompts, olds, news, strict=True):
            if o > n:
                spec = dict(entity=d["entity"], prompt=p, base_old=o, base_new=n, valid=True, pad_id=pad)
                candidates.append(annotated(spec, runner.tokenizer, req))
    return dict(
        case_id=req.id,
        subject=req.subject,
        template=row["template"],
        old=req.original_target,
        new=req.target,
        semantic=valid,
        candidates=candidates,
        tested=len(donors),
        positive=len(candidates),
        search_s=perf_counter() - started,
    )


def reviewed_match(row, review, interactive):
    """Review entity substitutions without exposing margins, ranks or edited outcomes."""
    candidates = row["candidates"]
    while True:
        selected = match_opportunities(row["semantic"], candidates)
        if selected is None:
            return None
        for s in selected:
            key = (row["case_id"], s["entity"])
            if key not in review.rows:
                if not interactive:
                    raise ValueError("Blind donor review pending. Run --part control --review first.")
                print(
                    f"Recipient: {row['subject']} | Sentence: {s['prompt']} | Donor: {s['entity']} | Answers: {row['old']}, {row['new']}",
                    flush=True,
                )
                reply = ""
                while reply not in ("y", "n"):
                    reply = (
                        input("Unrelated real entity, with no known alias or same-answer link? [y/n] ")
                        .strip()
                        .lower()
                    )
                review.put(dict(case_id=key[0], entity=key[1], approved=reply == "y"))
        rejected = {s["entity"] for s in selected if not review.rows[row["case_id"], s["entity"]]["approved"]}
        if not rejected:
            return selected
        candidates = [s for s in candidates if s["entity"] not in rejected]


def control_summary(rows):
    # For unmatched opportunities the deployable fallback is Smooth. Bound the
    # exact-control estimand by allowing every missing control endpoint in [0,1].
    result = {}
    for label, subset in (
        ("overall", rows),
        ("exact_matched", [r for r in rows if r["matched"]]),
        ("unmatched_fallback", [r for r in rows if not r["matched"]]),
    ):
        blocks = paired_blocks(subset, FIELDS, "semantic", "unrelated")
        result[label] = dict(
            model_requests=len(subset),
            paired=summarize_blocks(blocks, FIELDS),
            per_model={
                t: {
                    k: estimate(
                        difference(r["semantic"][k], r["unrelated"][k]) for r in subset if r["model"] == t
                    )
                    for k in FIELDS
                }
                for t in TAGS
            },
        )
    for label, extreme in (("unmatched_lower", 1.0), ("unmatched_upper", 0.0)):
        varied = [r if r["matched"] else dict(r, unrelated=dict.fromkeys(FIELDS, extreme)) for r in rows]
        result[label] = summarize_blocks(paired_blocks(varied, FIELDS, "semantic", "unrelated"), FIELDS)
    distances = [
        abs(a - b)
        for r in rows
        if r["matched"]
        for a, b in zip(r["margins"], r["control_margins"], strict=True)
    ]
    match_rate = sum(r["matched"] for r in rows) / len(rows) if rows else None
    primary = result["overall"]["paired"]
    diagnostics = {}
    for arm in ("semantic", "unrelated"):
        diagnostics[arm] = dict(
            top_layer_flip_requests=sum(r[arm + "_top_flips"] > 0 for r in rows),
            vetoes=sum(r[arm + "_veto"] for r in rows),
            locality_rescues=sum(
                r[arm]["Loc-Reg"] < r["smooth"]["Loc-Reg"]
                for r in rows
                if None not in (r[arm]["Loc-Reg"], r["smooth"]["Loc-Reg"])
            ),
            locality_harms=sum(
                r[arm]["Loc-Reg"] > r["smooth"]["Loc-Reg"]
                for r in rows
                if None not in (r[arm]["Loc-Reg"], r["smooth"]["Loc-Reg"])
            ),
        )
    counts = Counter((len(r["margins"]), len(r["control_margins"]), r["matched"]) for r in rows)
    result.update(
        match_rate=match_rate,
        exact_count=sum(r["matched"] for r in rows),
        total=len(rows),
        exact_matched_pairs=result["exact_matched"]["paired"][H]["n"],
        returned={arm: sum(r[arm]["layer"] is not None for r in rows) for arm in ("semantic", "unrelated")},
        opportunity_balance=[dict(semantic=a, unrelated=b, exact=c, n=n) for (a, b, c), n in counts.items()],
        search_seconds=estimate(r["search_s"] for r in rows),
        donors_tested=sum(r["tested"] for r in rows),
        max_margin_distance=max(distances, default=None),
        mean_margin_distance=estimate(distances),
        diagnostics=diagnostics,
        fallback="Smooth on unmatched model/requests",
        specificity=bool(
            match_rate is not None
            and match_rate >= 0.95
            and max(distances, default=0) <= 0.25
            and primary["Loc-Reg"]["upper95"] is not None
            and primary["Loc-Reg"]["upper95"] < 0
            and primary[H]["lower95"] is not None
            and primary[H]["lower95"] > -0.02
        ),
    )
    return result


def control(args, runner, pool):
    tag = runner.options.model
    out = E5 / tag
    semantic = semantic_bank(runner)
    identity = [file_sha(MANIFEST), file_sha(POOL), model_id(tag), file_sha(E4 / tag / "semantic_w0.jsonl")]
    bank = donor_bank(pool, runner.cases)
    freeze(E5 / "donor_bank.json", dict(manifest=file_sha(MANIFEST), entities=bank))
    log = logbook(out, "opportunity_search", identity + [file_sha(E5 / "donor_bank.json")], "case_id")
    index = {r["case_id"]: r for r in pool}
    for r in runner.cases:
        if (r.id,) not in log.rows:
            log.put(search(runner, r, index[r.id], semantic[r.id], bank))
    review = logbook(out, "blind_review", identity + [file_sha(log.path)], "case_id", "entity")
    matched = {}
    for r in runner.cases:
        s = log.rows[r.id,]
        selected = reviewed_match(s, review, args.review)
        matched[r.id] = dict(semantic=s["semantic"], unrelated=selected or [], matched=selected is not None)
    freeze(out / "matched_w0.json", dict(scope=identity, arms=matched))
    if args.review:
        return
    set_solver(runner, args.solver)
    kl = bank_for(runner)
    probes = logbook(
        out / args.solver,
        "unrelated_probes",
        [file_sha(out / "matched_w0.json"), editor_id(runner, 0)],
        "case_id",
    )
    semantic_path = E4 / tag / args.solver / "semantic_probes.jsonl"
    sem_probes = {r["case_id"]: r for r in assets.read_jsonl(semantic_path)}
    if set(sem_probes) != set(matched):
        raise ValueError("Complete E4 semantic probes before control endpoint evaluation")
    rows = []
    for r in runner.cases:
        s = matched[r.id]
        sem = sem_probes[r.id]
        if (r.id,) not in probes.rows:
            probes.put(dict(case_id=r.id, **probe_witnesses(runner, r, kl, s["unrelated"])))
        con = probes.rows[r.id,]
        if sem["smooth"] != con["smooth"]:
            raise ValueError("Smooth replay mismatch")
        search_row = log.rows[r.id,]
        rows.append(
            dict(
                case_id=r.id,
                model=tag,
                matched=s["matched"],
                margins=sorted(v["margin"] for v in s["semantic"]),
                control_margins=sorted(v["margin"] for v in s["unrelated"]),
                search_s=search_row["search_s"],
                tested=search_row["tested"],
                semantic_top_flips=sem["top_flips"],
                semantic_veto=sem["veto"],
                unrelated_top_flips=con["top_flips"],
                unrelated_veto=con["veto"],
                semantic=cell(runner, E4 / tag, r, sem["selected"]),
                unrelated=cell(runner, E4 / tag, r, con["selected"]),
                smooth=cell(runner, E4 / tag, r, sem["smooth"]),
            )
        )
    paired_report(E5, "control_" + args.solver, tag, rows, control_summary)


def trajectory(editor, model, tok, req, layer, horizons):
    """ROME value optimization with post-clamp projected value checkpoints.

    The horizon appears only in the loop bound. Adam's state, updates, clamp
    and stop predicate depend exclusively on the preceding prefix. Once the
    stop predicate fires every longer independent call returns the same delta.
    """
    hp = editor.hparams
    if not horizons or min(horizons) < 1 or max(horizons) != hp.v_num_grad_steps:
        raise ValueError("Include the complete ROME horizon")
    base = req.metadata.get("_w0_rome_cache")
    if base is None:
        base = editor.w0_cache(model, tok, req, [layer])
    module = model.get_submodule(projection_weight(model, layer).removesuffix(".weight"))
    key, denom = rewrite_key(torch.stack(base["keys"][layer]), layer, hp)
    if denom.abs().item() < 1e-8:
        raise ValueError("Singular ROME key normalization")
    output = base["outputs"][layer][0]
    delta = torch.zeros_like(output, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=hp.v_lr)
    norm = output.norm().clamp_min(1e-6)
    radius = norm * hp.clamp_norm_factor
    rewrites = [encode_completion(tok, model, p, req.target) for p in base["prompts"]]
    pos = base["kl_position"]
    batch = rewrite_batch(tok, rewrites, (base["kl_inputs"].input_ids[0],))
    idx = torch.arange(batch["input_ids"].size(0), device=delta.device)
    positions = base["positions"] + [pos]

    def intervene(module, inputs, output):
        changed = output.clone()
        changed[idx, positions] += delta.to(output.dtype)
        return changed

    states = {}
    actual = 0
    with freeze_model(model), module_hook(module, intervene), torch.enable_grad():
        for step in range(max(horizons)):
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            loss = rewrite_nll(logits, rewrites)
            if step:
                current = logits[-1:, pos].float().log_softmax(-1)
                kl = F.kl_div(base["kl_distr_init"], current, log_target=True, reduction="batchmean")
                loss = loss + hp.kl_factor * kl + hp.v_weight_decay * delta.norm() / norm.square()
            if loss.item() < hp.v_stop_loss and step > 0:
                break
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta.mul_((radius / delta.norm().clamp_min(1e-12)).clamp_max(1))
            actual += 1
            if actual in horizons:
                states[actual] = (actual, delta.detach() / denom)
    for m in horizons:
        if m not in states:
            states[m] = (actual, delta.detach() / denom)
    return module, key, states


@contextmanager
def apply_value(model, layer, module, key, value):
    with WeightGuard(
        model, [projection_weight(model, layer)], allow_zero=True, device_snapshot=True
    ) as guard:
        ROMEEditor.apply_rank_one(module, key, value)
        yield guard


def correspondence_layer(runner, req, layer, kl, specs, inputs, base_loss):
    net = runner.model
    total = runner.rome.v_num_grad_steps
    with measure_cost(net) as cost:
        module, key, states = trajectory(runner.editor, net, runner.tokenizer, req, layer, (*HORIZONS, total))
    short = {}
    for m in (*HORIZONS, total):
        actual, value = states[m]
        with apply_value(net, layer, module, key, value):
            g = base_loss - target_loss(net, inputs)
            k = kl.compute_kl(net, chunk_size=12)
            flips = witness.evaluate_witness_flips(net, specs)[0]
        short[str(m)] = dict(steps=actual, G=g, K=k, S=max(g, 0) / (1 + k / 0.02), flips=flips)

    def full():
        actual, value = states[total]
        with WeightGuard(
            net, [projection_weight(net, layer)], allow_zero=True, device_snapshot=True
        ) as guard:
            with measure_cost(net) as apply_cost:
                ROMEEditor.apply_rank_one(module, key, value)
                norm = guard.measure()
            gain = base_loss - target_loss(net, inputs)
            outcome = full_outcomes(runner, req)
        return dict(
            **outcome,
            full_gain=gain,
            edit_s=cost.time_s + apply_cost.time_s,
            delta_l2=norm,
            weight_restored=guard.weight_restored,
            steps=actual,
        )

    record = endpoint(runner, E4 / runner.options.model, req, layer, compute=full)
    if record["full_gain"] != short[str(total)]["G"]:
        raise ValueError(f"Cached full gain disagrees with the final trajectory for {req.id}, layer {layer}")
    return dict(
        layer=layer,
        short=short,
        full_gain=record["full_gain"],
        full_steps=states[total][0],
        full=record["metrics"],
    )


def ratios(subject_counts):
    """Ratio of totals, resampling whole paired subjects including all layers."""
    if not subject_counts:
        return dict(num=0, den=0, rate=None, valid_draws=0, **bounds([]))
    x = np.array(subject_counts, dtype=int)
    sums = x.sum(0)
    draws = x[np.random.default_rng(42).integers(len(x), size=(10000, len(x)))].sum(1)
    valid = draws[:, 1] > 0
    return dict(
        num=int(sums[0]),
        den=int(sums[1]),
        rate=float(sums[0] / sums[1]) if sums[1] else None,
        valid_draws=int(valid.sum()),
        **bounds(draws[valid, 0] / draws[valid, 1]),
    )


def corr_readout(rows, m):
    signals = (("G", "full_gain"), ("G", "Eff"), ("S", H), ("K", "Loc-Reg"), ("K", "Gen-Reg-C"))
    stats = defaultdict(dict)
    undefined, ties = Counter(), Counter()
    risk = defaultdict(lambda: defaultdict(lambda: np.zeros(2, dtype=int)))
    regrets = defaultdict(dict)
    request_stats = []
    for r in rows:
        i, tag, valid = r["case_id"], r["model"], r["valid_witnesses"]
        layers = r["layers"]
        correlations, valid_pairs = {}, {}
        for signal, outcome in signals:
            name = signal + "/" + outcome
            pairs = [
                (l["short"][str(m)][signal], l["full_gain"] if outcome == "full_gain" else l["full"][outcome])
                for l in layers
            ]
            pairs = [(x, y) for x, y in pairs if y is not None]
            x, y = zip(*pairs) if pairs else ((), ())
            ties[name] += int(len(set(x)) < len(x) or len(set(y)) < len(y))
            rho = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
            undefined[name] += int(rho is None)
            stats[name].setdefault(i, {})[tag] = rho
            correlations[name] = rho
            valid_pairs[name] = len(pairs)
        best = min(layers, key=lambda l: (-l["short"][str(m)]["S"], l["short"][str(m)]["K"], l["layer"]))
        attainable = [l["full"][H] for l in layers if l["full"][H] is not None]
        choice_h = best["full"][H] if best["short"][str(m)]["S"] > 1e-6 else 0.0
        regrets[i][tag] = difference(max(attainable) if attainable else None, choice_h)
        request_stats.append(
            dict(
                case_id=i,
                model=tag,
                correlations=correlations,
                valid_layer_pairs=valid_pairs,
                top_layer=best["layer"] if best["short"][str(m)]["S"] > 1e-6 else None,
                top_choice_H_regret=regrets[i][tag],
            )
        )
        for l in layers:
            p = l["short"][str(m)]
            for field in ("Loc-Reg", "Gen-Reg-C"):
                damage = l["full"][field]
                for stratum in ("all", "present" if valid else "absent"):
                    for signal in ("safe", "KL_only") if stratum == "absent" else ("safe",):
                        safe = p["K"] <= 0.02 and (signal == "KL_only" or (valid > 0 and p["flips"] == 0))
                        for metric in ("false_negative", "risk_after_safe"):
                            counts = risk[(field, stratum, signal, metric)][i]
                            if damage is not None:
                                damaged = damage >= 0.5
                                counts += [safe and damaged, damaged if metric == "false_negative" else safe]
    # Emit explicit undefined rates even for an empty stratum.
    for field in ("Loc-Reg", "Gen-Reg-C"):
        for stratum in ("all", "present", "absent"):
            for signal in ("safe", "KL_only") if stratum == "absent" else ("safe",):
                for metric in ("false_negative", "risk_after_safe"):
                    risk.setdefault((field, stratum, signal, metric), {})
    models = {r["model"] for r in rows}

    def macro(d):
        return estimate(
            np.mean(list(b.values())) if set(b) == models and None not in b.values() else None
            for b in d.values()
        )

    return dict(
        requests=len(rows),
        request_stats=request_stats,
        correlations={
            k: dict(**macro(d), undefined_requests=undefined[k], tied_requests=ties[k])
            for k, d in stats.items()
        },
        top_choice_H_regret=macro(regrets),
        damage={"/".join(key): ratios([v.get(i, (0, 0)) for i in regrets]) for key, v in risk.items()},
        absent_witness_requests=sum(not r["valid_witnesses"] for r in rows),
    )


def corr_summary(rows):
    horizons = {m: corr_readout(rows, m) for m in HORIZONS}
    comparisons = {}
    for m in HORIZONS:
        if m == 7:
            continue
        contrasts = []
        for observed, primary in zip(horizons[m]["request_stats"], horizons[7]["request_stats"], strict=True):

            def fields(r):
                return dict(r["correlations"], top_choice_H_regret=r["top_choice_H_regret"])

            contrasts.append(
                dict(
                    case_id=observed["case_id"],
                    model=observed["model"],
                    observed=fields(observed),
                    primary=fields(primary),
                )
            )
        keys = list(contrasts[0]["primary"]) if contrasts else []
        comparisons[m] = summarize_blocks(paired_blocks(contrasts, keys, "observed", "primary"), keys)
    return dict(
        primary_m=7,
        horizons=horizons,
        paired_horizon_minus_7=comparisons,
        per_model={
            t: {m: corr_readout([r for r in rows if r["model"] == t], m) for m in HORIZONS} for t in TAGS
        },
    )


def correspondence(runner):
    tag = runner.options.model
    selected = assets.read_json(CORR)
    if (
        selected["manifest"] != file_sha(MANIFEST)
        or len(selected["cases"]) != min(24, len(runner.cases))
        or len(set(selected["cases"])) != len(selected["cases"])
        or set(selected["cases"]) - runner.requests.keys()
    ):
        raise ValueError("Invalid preselected correspondence cohort")
    sem = semantic_bank(runner)
    set_solver(runner, "adjusted")
    bank = bank_for(runner)
    grid = coarse_grid(runner.depth)
    if len(grid) != 8:
        raise ValueError("Expected eight coarse layers")
    log = logbook(
        E5 / tag,
        "correspondence_layers",
        [file_sha(CORR), model_id(tag), editor_id(runner, 0), file_sha(E4 / tag / "semantic_w0.jsonl"), grid],
        "case_id",
        "layer",
    )
    rows = []
    for i in selected["cases"]:
        r = runner.requests[i]
        specs = encoded_specs(runner, r, sem[i]["specs"])
        inputs = encode_completion(runner.tokenizer, runner.model, r.prompt, r.target)
        base = target_loss(runner.model, inputs)
        cache = runner.editor.w0_cache(runner.model, runner.tokenizer, r, grid)
        cached = replace(r, metadata=dict(r.metadata, _w0_rome_cache=cache))
        for layer in grid:
            if (i, layer) not in log.rows:
                with _seeded(runner.model, 42):
                    row = correspondence_layer(runner, cached, layer, bank, specs, inputs, base)
                log.put(dict(case_id=i, **row))
        rows.append(
            dict(case_id=i, model=tag, valid_witnesses=len(specs), layers=[log.rows[i, l] for l in grid])
        )
    paired_report(E5, "correspondence_summary", tag, rows, corr_summary)


def main():
    p = cli(__doc__, ("control", "correspondence"))
    p.add_argument("--solver", choices=("adjusted", "plain"), default="adjusted")
    p.add_argument(
        "--review", action="store_true", help="review blinded donor substitutions and freeze both W0 arms"
    )
    args = p.parse_args()
    if not args.model or args.gpu is None:
        p.error("--model and --gpu are required")
    if args.part == "correspondence" and (args.review or args.solver != "adjusted"):
        p.error("correspondence uses adjusted ROME")
    # E4 and E5 share W0 baselines, semantic witnesses and full endpoint keys.
    with lock(E4 / model_tag(args) / ".worker.lock"):
        runner, pool = factual_setup(args)
        if args.part == "control":
            control(args, runner, pool)
        else:
            correspondence(runner)


if __name__ == "__main__":
    main()
