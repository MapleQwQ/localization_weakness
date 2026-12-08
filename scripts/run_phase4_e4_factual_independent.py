"""E4 independent subject- and prompt-disjoint factual confirmation."""

from phase4_cli import bind_requested_gpu

if __name__ == "__main__":
    bind_requested_gpu()

from collections import Counter, defaultdict, deque
from pathlib import Path
import random
import re

import numpy as np

from phase4_b2_runtime import (
    E4,
    H,
    TAGS,
    assets,
    bank_for,
    baseline,
    cell,
    cli,
    difference,
    estimate,
    families,
    freeze_data,
    logbook,
    paired_blocks,
    paired_report,
    runner_for,
    set_solver,
    summarize_blocks,
    bounds,
)
from phase4_runtime import editor_id, locate, model_id, model_tag
from locweak.eval import FactualEvaluator
from locweak.locators import FiDALLocator, SmoothFPERLocator
from locweak.locators import witness
from locweak.model_utils import subject_tokens
from locweak.phase1 import METRICS, _seeded
from locweak.phase2_r4 import FIXED, SMOOTH, WITNESSED
from locweak.phase4_utils import DATA, file_sha, fingerprint, hash_order, lock, norm_text
from locweak.types import EditRequest

POOL = DATA / "e4_structural_pool.json"
MANIFEST = DATA / "e4_factual_manifest.json"
CORR = DATA / "e5_correspondence_24.json"


def pool_inputs():
    path = Path(assets.config()["counterfact"])
    source = {str(r["case_id"]): r for r in assets.read_json(path)}
    representatives = {}
    for i in sorted(source, key=int):
        subject = source[i]["requested_rewrite"]["subject"]
        representatives.setdefault(" ".join(subject.casefold().split()), i)
    choices = sorted(representatives)
    random.Random(42).shuffle(choices)
    order = [representatives[s] for s in choices]
    historical = set(order[:3600])
    files = {str(path): file_sha(path)}
    for name in ("dev", "dev_r2", "dev_r3", "dev_r4", "layer_scan"):
        p = assets.ROOT / f"data/counterfact/{name}.json"
        files[str(p.relative_to(assets.ROOT))] = file_sha(p)
        historical.update(assets.read_json(p)["ids"])
    history = list(assets._counterfact_from_ids(sorted(historical), source))
    return source, order[3600:], history, files


def build_pool():
    source, order, history, files = pool_inputs()
    old_subjects = {norm_text(r.subject) for r in history}
    old_prompts = set().union(*(families(r) for r in history))
    rows = []
    for req in assets._counterfact_from_ids(order, source):
        if norm_text(req.subject) in old_subjects or families(req) & old_prompts:
            continue
        w = source[req.id]["requested_rewrite"]
        rows.append(
            dict(
                case_id=req.id,
                subject=req.subject,
                template=w["prompt"],
                relation_id=w["relation_id"],
                old=w["target_true"],
                new=w["target_new"],
                paraphrases=req.generalization_prompts,
                neighbors=[p for p, _ in req.locality],
            )
        )
    relations = Counter(r["relation_id"] for r in rows)
    if (len(rows), len(relations), len({norm_text(r["subject"]) for r in rows})) != (3543, 33, 3543):
        raise ValueError("Unexpected structural pool census")
    prompts = set().union(*(families(request(r)) for r in rows))
    audit = dict(
        n=len(rows),
        relations=len(relations),
        historical_cases=len(history),
        historical_prompt_families=len(old_prompts),
        prompt_overlap=len(prompts & old_prompts),
        subject_overlap=len({norm_text(r["subject"]) for r in rows} & old_subjects),
    )
    if audit["subject_overlap"] or audit["prompt_overlap"]:
        raise AssertionError(audit)
    freeze_data(POOL, dict(inputs=files, audit=audit, relation_counts=relations, cases=rows), E4)
    print(audit, flush=True)


def request(r):
    old = r["old"]["str"]
    return EditRequest(
        r["case_id"],
        "factual",
        r["template"].format(r["subject"]),
        r["new"]["str"],
        old,
        r["subject"],
        tuple(r["paraphrases"]),
        tuple((p, old) for p in r["neighbors"]),
        metadata=dict(relation_id=r["relation_id"]),
    )


def batched_assess(model, tok, pairs):
    evaluator = FactualEvaluator(max_new_tokens=12)
    result = []
    for start in range(0, len(pairs), 32):
        prompts, targets = zip(*pairs[start : start + 32])
        result.extend(evaluator.assess(model, tok, prompts, targets))
    return result


def screen_group(model, tok, requests):
    # Generate the rewrite once and apply both historical prefix matchers.
    output = {}
    pending, pairs = [], []
    for req in requests:
        if norm_text(req.original_target) == norm_text(req.target):
            output[req.id] = dict(eligible=False, reason="identical targets")
            continue
        try:
            subject_tokens(tok, req.prompt, req.subject)
        except ValueError:
            output[req.id] = dict(eligible=False, reason="unalignable subject")
            continue
        pending.append(req)
    rewrites = batched_assess(model, tok, [(r.prompt, r.original_target) for r in pending])
    for req, original in zip(pending, rewrites, strict=True):
        correct = FactualEvaluator.matches_target(original["output"], req.target)
        before = dict(
            original=original, edit=dict(output=original["output"], expected=req.target, correct=correct)
        )
        reason = (
            "old answer incorrect" if not original["correct"] else "new answer correct" if correct else None
        )
        output[req.id] = dict(eligible=False, reason=reason, before=before)
        if reason is None:
            pairs.extend((req.id, "locality", p, t) for p, t in req.locality)
            pairs.extend((req.id, "generalization", p, req.target) for p in req.generalization_prompts)
            before.update(locality=[], generalization=[])
    answers = batched_assess(model, tok, [(p, t) for _, _, p, t in pairs])
    for (i, key, _, _), answer in zip(pairs, answers, strict=True):
        output[i]["before"][key].append(answer)
    for row in output.values():
        if row["reason"] is None:
            row["eligible"] = any(v["correct"] for v in row["before"]["locality"])
            row["reason"] = "eligible" if row["eligible"] else "no W0-correct neighbor"
    return output


def screen_identity(tag):
    return dict(model=model_id(tag), pool=file_sha(POOL), tokens=12, batch=32, scoring="historical-prefix-v1")


def screen_path(tag):
    return E4 / ("screen_" + tag.lower() + ".jsonl")


def screen(args):
    tag = model_tag(args)
    runner = runner_for(args, tag, "factual")
    log = logbook(E4, screen_path(tag).stem, screen_identity(tag), "case_id")
    cases = [request(r) for r in assets.read_json(POOL)["cases"]]
    for start in range(0, len(cases), 32):
        batch = cases[start : start + 32]
        if all((r.id,) in log.rows for r in batch):
            continue
        for i, row in screen_group(runner.model, runner.tokenizer, batch).items():
            record = dict(case_id=i, **row)
            if (i,) not in log.rows:
                log.put(record)
            elif log.rows[i,] != record:
                raise ValueError(f"Partial batch replay disagrees for {i}")


def round_robin(rows, n):
    queues = defaultdict(deque)
    for r in sorted(rows, key=lambda r: hash_order(norm_text(r["subject"]))):
        queues[r["relation_id"]].append(r)
    used, subjects, chosen = set(), set(), []
    for _ in range(4):
        for relation in sorted(queues, key=hash_order):
            while queues[relation]:
                row = queues[relation].popleft()
                prompts = families(request(row))
                subject = norm_text(row["subject"])
                if subject in subjects or prompts & used:
                    continue
                used.update(prompts)
                subjects.add(subject)
                chosen.append(row)
                break
            if len(chosen) == n:
                return chosen
    return chosen


def read_screen(tag, pool):
    p = screen_path(tag)
    if assets.read_json(p.with_name(p.stem + "_settings.json")) != screen_identity(tag):
        raise ValueError("Stale model screen")
    rows = assets.read_jsonl(p)
    index = {r["case_id"]: r for r in rows}
    if len(rows) != len(pool) or set(index) != {r["case_id"] for r in pool}:
        raise ValueError(f"Incomplete or duplicate {tag} screen")
    return index


def manifest():
    pool = assets.read_json(POOL)["cases"]
    a, b = (read_screen(t, pool) for t in TAGS)
    table = defaultdict(lambda: dict.fromkeys(("both", "llama_only", "qwen_only", "neither"), 0))
    eligible = []
    for r in pool:
        i = r["case_id"]
        flags = (a[i]["eligible"], b[i]["eligible"])
        table[r["relation_id"]][("neither", "qwen_only", "llama_only", "both")[2 * flags[0] + flags[1]]] += 1
        if all(flags):
            eligible.append(r)
    chosen = round_robin(eligible, 64)
    frozen = dict(
        pool_sha256=file_sha(POOL),
        screens={t: file_sha(screen_path(t)) for t in TAGS},
        eligible=len(eligible),
        eligible_case_ids=[r["case_id"] for r in eligible],
        selected_relation_counts=dict(Counter(r["relation_id"] for r in chosen)),
        n=len(chosen),
        shortfall=64 - len(chosen),
        by_relation=table,
        reasons={t: dict(Counter(r["reason"] for r in s.values())) for t, s in zip(TAGS, (a, b))},
        cases=[r["case_id"] for r in chosen],
    )
    freeze_data(MANIFEST, frozen, E4)
    freeze_data(
        CORR, dict(manifest=file_sha(MANIFEST), cases=[r["case_id"] for r in round_robin(chosen, 24)]), E4
    )
    print(f"Frozen {len(chosen)} of {len(eligible)} jointly eligible subjects", flush=True)


def factual_setup(args):
    tag = model_tag(args)
    frozen = assets.read_json(MANIFEST)
    if frozen["pool_sha256"] != file_sha(POOL) or frozen["screens"][tag] != file_sha(screen_path(tag)):
        raise ValueError("E4 input digest mismatch")
    pool = assets.read_json(POOL)["cases"]
    rows = {r["case_id"]: r for r in pool}
    screen_rows = read_screen(tag, pool)
    requests = [request(rows[i]) for i in frozen["cases"]]
    if any(not screen_rows[r.id]["eligible"] for r in requests):
        raise ValueError("Frozen case failed W0 screening")
    runner = runner_for(args, tag, "factual")
    baseline(runner, E4 / tag, requests, {r.id: screen_rows[r.id]["before"] for r in requests})
    return runner, pool


def semantic_bank(runner):
    tag = runner.options.model
    log = logbook(E4 / tag, "semantic_w0", [model_id(tag), file_sha(MANIFEST)], "case_id")
    for r in runner.cases:
        if (r.id,) not in log.rows:
            with _seeded(runner.model, 42):
                entities, raw, elapsed = witness.generate_semantic_witnesses(
                    runner.model, runner.tokenizer, r
                )
                specs, base_s = witness.build_witness_specs(runner.model, runner.tokenizer, r, entities)
            log.put(
                dict(
                    case_id=r.id,
                    raw=raw,
                    generation_s=elapsed,
                    base_s=base_s,
                    specs=[{k: v for k, v in s.items() if not k.startswith("encoded_")} for s in specs],
                )
            )
    return {r["case_id"]: r for r in log.rows.values()}


def encoded_specs(runner, req, specs):
    valid = []
    for s in specs:
        if s["valid"]:
            old, new = witness.encode_witness_pair(
                runner.tokenizer, runner.model, s["prompt"], req.original_target, req.target
            )
            valid.append(dict(**s, encoded_old=old, encoded_new=new))
    return valid


def witness_choice(scores, kl, flips, smooth):
    ranked = sorted(scores, key=lambda l: (-scores[l], kl[l], l))
    if smooth is not None and flips[smooth] > 0:
        return next(
            (l for l in ranked if kl[l] <= 0.02 and scores[l] >= 0.5 * scores[smooth] and flips[l] == 0),
            smooth,
        )
    return smooth


def probe_witnesses(runner, req, bank, specs):
    locator = SmoothFPERLocator(runner.editor, bank, kl_chunk_size=12)
    valid = encoded_specs(runner, req, specs)
    flips = {}

    def probe(model, layer):
        flips[layer] = witness.evaluate_witness_flips(model, valid)[0]

    from locweak.model_utils import measure_cost

    with _seeded(runner.model, 42), measure_cost(runner.model) as cost:
        result = locator._locate(runner.model, runner.tokenizer, req, cost, post_edit_probe=probe)
    m = result.metadata
    top = next(iter(result.selected_layers), None)
    selected = witness_choice(m["per_layer_S"], m["per_layer_K"], flips, top)
    return dict(
        smooth=top,
        selected=selected,
        top_flips=flips.get(top, 0),
        flips=flips,
        veto=selected != top,
        smooth_profile=m,
        cost=vars(cost),
    )


def natural_overlap(req, specs, before):
    neighbors = {
        norm_text(p) for (p, _), v in zip(req.locality, before["locality"], strict=True) if v["correct"]
    }
    return any(
        norm_text(s["prompt"]) in neighbors
        or any(re.search(r"(?<!\w)" + re.escape(norm_text(s["entity"])) + r"(?!\w)", n) for n in neighbors)
        for s in specs
        if s["valid"]
    )


def relation_inference(blocks, relations, field):
    groups = defaultdict(list)
    for i, block in blocks.items():
        if block[field] is not None:
            groups[relations[i]].append(block[field])
    if not groups:
        return dict(n_relations=0, mean=None, **bounds([]))
    # Draw relations equally, then draw subjects independently for each sampled
    # occurrence, including repeated occurrences of the same relation.
    rng = np.random.default_rng(42)
    values = [np.asarray(groups[k]) for k in sorted(groups)]
    picks = rng.integers(len(values), size=(10000, len(values)))
    means = np.empty_like(picks, dtype=float)
    for j, x in enumerate(values):
        mask = picks == j
        means[mask] = rng.choice(x, (int(mask.sum()), len(x))).mean(1)
    return dict(
        n_relations=len(values), mean=float(np.mean([x.mean() for x in values])), **bounds(means.mean(1))
    )


def inference(rows):
    fields = ("Loc-Reg", H)
    relations = {r["case_id"]: r["relation"] for r in rows}
    summary, mode_blocks = {}, {}
    for mode in ("adjusted", "plain"):
        cells = [dict(**{k: r[k] for k in ("case_id", "relation", "model")}, **r[mode]) for r in rows]
        blocks = paired_blocks(cells, fields, WITNESSED, SMOOTH)
        mode_blocks[mode] = blocks

        def subset(ids):
            return summarize_blocks({i: blocks[i] for i in ids}, fields)

        primary = subset(blocks)
        rels = sorted(set(relations.values()))
        overlap = {r["case_id"] for r in rows if r["overlap"]}
        by_rel = {k: subset(i for i in blocks if relations[i] == k) for k in rels}
        summary[mode] = dict(
            subject_macro=primary,
            n_relations=len(rels),
            relation_subjects=dict(Counter(relations.values())),
            upper_locality_pass=primary["Loc-Reg"]["upper95"] is not None
            and primary["Loc-Reg"]["upper95"] < 0,
            lower_H_pass=primary[H]["lower95"] is not None and primary[H]["lower95"] > -0.02,
            equal_relation_cluster={k: relation_inference(blocks, relations, k) for k in fields},
            per_relation=by_rel,
            leave_one_relation_out={
                k: subset(i for i in blocks if relations[i] != k) for k in sorted(set(rels) | {"P103"})
            },
            overlap_subjects=sorted(overlap),
            excluding_natural_overlap=subset(set(blocks) - overlap),
            per_model={
                t: {
                    k: estimate(difference(c[WITNESSED][k], c[SMOOTH][k]) for c in cells if c["model"] == t)
                    for k in fields
                }
                for t in TAGS
            },
            arms={
                t: {
                    name: {
                        k: estimate(r[mode][name][k] for r in rows if r["model"] == t)
                        for k in (*METRICS, "disaster")
                    }
                    for name in (rows[0][mode] if rows else [])
                }
                for t in TAGS
            },
        )
        for tag, methods in summary[mode]["arms"].items():
            for name, arm in methods.items():
                selected = [r[mode][name] for r in rows if r["model"] == tag]
                arm["attempted"] = len(selected)
                arm["returned"] = sum(c["layer"] is not None for c in selected)
                arm["disaster_count"] = sum(c["disaster"] or 0 for c in selected)
        summary[mode]["confirmed"] = summary[mode]["upper_locality_pass"] and summary[mode]["lower_H_pass"]
    interaction = {
        i: {k: difference(b[k], mode_blocks["plain"][i][k]) for k in fields}
        for i, b in mode_blocks["adjusted"].items()
    }
    summary["adjusted_minus_plain_witness_contrast"] = summarize_blocks(interaction, fields)
    summary["structural_relations"] = 33
    summary["unrepresented_relations"] = 33 - len(set(relations.values()))
    return summary


def run(args):
    runner, _ = factual_setup(args)
    tag = runner.options.model
    sem = semantic_bank(runner)
    bank = bank_for(runner)
    bank_identity = fingerprint(bank.metadata)
    rows = {
        r.id: dict(
            case_id=r.id,
            model=tag,
            relation=r.metadata["relation_id"],
            overlap=natural_overlap(r, sem[r.id]["specs"], runner.baseline["cases"][r.id]),
        )
        for r in runner.cases
    }
    for mode in ("adjusted", "plain"):
        set_solver(runner, mode)
        out = E4 / tag / mode
        identity = [
            file_sha(MANIFEST),
            model_id(tag),
            editor_id(runner, 0),
            bank_identity,
            file_sha(E4 / tag / "semantic_w0.jsonl"),
        ]
        log = logbook(out, "locations", identity, "case_id", "method")
        probes = logbook(out, "semantic_probes", identity, "case_id")
        for r in runner.cases:
            if (r.id,) not in probes.rows:
                probes.put(dict(case_id=r.id, **probe_witnesses(runner, r, bank, sem[r.id]["specs"])))
            pr = probes.rows[r.id,]
            picks = {SMOOTH: pr["smooth"], WITNESSED: pr["selected"]}
            if mode == "adjusted":
                picks[FIXED] = 24 if tag == TAGS[0] else 5
                for name, locator in (
                    ("Adapted ROME-CT", runner._locator("ROME-CT", 42)),
                    ("WilKE", runner._locator("WilKE", 42)),
                    ("FiDAL-Eq4 down@1", FiDALLocator(formula="eq4")),
                ):
                    loc = locate(runner, r, name, locator, log)
                    picks[name] = loc["selected_layers"][0]
                    if name == "WilKE":
                        half = {
                            int(l): v
                            for l, v in loc["metadata"]["per_layer_alignment"].items()
                            if int(l) < runner.depth // 2
                        }
                        picks["WilKE-Half"] = min(half, key=lambda l: (half[l], l))
            rows[r.id][mode] = {name: cell(runner, E4 / tag, r, layer) for name, layer in picks.items()}
    paired_report(E4, "paired_summary", tag, list(rows.values()), inference)


def main():
    p = cli(__doc__, ("pool", "screen", "manifest", "run"))
    args = p.parse_args()
    if args.part in ("pool", "manifest"):
        return (build_pool if args.part == "pool" else manifest)()
    if not args.model or args.gpu is None:
        p.error("screen and run require --model and --gpu")
    with lock(E4 / model_tag(args) / ".worker.lock"):
        (screen if args.part == "screen" else run)(args)


if __name__ == "__main__":
    main()
