"""Model-resident, single-request timing and cold adjusted development calibration."""

from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from phase6_common import (
    H,
    MODELS,
    NAMES,
    PAIR,
    R5,
    ROOT,
    SMOOTH,
    WIT,
    estimate,
    factual,
    options,
    publish,
    read,
    readlines,
    table,
)
from phase4_b2_runtime import full_outcomes, logbook
from run_phase5_p54_decomposition import checked_history, indexed
from locweak.locators import SmoothFPERLocator, WitnessedSmoothFPERLocator, witness
from locweak.model_utils import device_of
from locweak.phase1 import _seeded, read_rows
from locweak.phase2_r2 import canonical_key
from locweak.phase4_utils import file_sha, fingerprint, freeze, lock
from locweak.phase6_utils import amortized_cost_table, solve_crossover
from locweak.types import EditRequest, LocalizationResult

STAGES = ("witness_gen_time_s", "witness_base_score_time_s", "witness_eval_time_s")
TIMES = (*STAGES, "T_loc", "T_edit", "T_e2e")


def now(net):
    torch.cuda.synchronize(device_of(net))
    return perf_counter()


@contextmanager
def synchronized_witness(net):
    # Instrument existing stages without changing their tokens, ranks or batching.
    def timed(fn):
        def call(*args, **kwargs):
            start = now(net)
            result = fn(*args, **kwargs)
            return (*result[:-1], now(net) - start)

        return call

    with ExitStack() as stack:
        for name in ("generate_semantic_witnesses", "build_witness_specs", "evaluate_witness_flips"):
            stack.enter_context(patch.object(witness, name, timed(getattr(witness, name))))
        yield


def serving(r, locator, req):
    net = r.model
    with _seeded(net, 42):
        start = now(net)
        loc = locator.locate(net, r.tokenizer, req)
        split = now(net)
        l = next(iter(loc.selected_layers), None)
        if l is None:
            end = split
        else:
            with r.editor.edit(net, r.tokenizer, req, loc, allow_zero=True) as edit:
                end = now(net)
            if not edit.weight_restored:
                raise ValueError("Serving replay failed to restore W0")
    return dict(
        layer=l,
        T_loc=split - start,
        T_edit=end - split,
        T_e2e=end - start,
        restored=True,
        **{k: loc.metadata.get(k, 0.0) for k in STAGES},
    )


def witness_e2e(ctx, out):
    r = ctx.runner
    log = logbook(out, "serving", [ctx.identity, "serving-v1"], "case_id", "policy")
    cal = checked_history(ROOT, f"results/phase3_blind/factual_{ctx.tag}/baseline.json")
    warm = EditRequest(**cal["requests"][cal["case_ids"][0]])
    with synchronized_witness(r.model):
        for policy, cls in ((SMOOTH, SmoothFPERLocator), (WIT, WitnessedSmoothFPERLocator)):
            loc = cls(r.editor, ctx.bank, kl_chunk_size=12)
            missing = [i for i in ctx.ids if (i, policy) not in log.rows]
            if missing:
                serving(r, loc, warm)
            for i in missing:
                v = serving(r, loc, ctx.requests[i])
                if v["layer"] != ctx.picks[i][policy]:
                    raise ValueError(f"Serving pick mismatch at {i}/{policy}")
                log.put(dict(case_id=i, policy=policy, **v))


def dev_sweep(ctx, out):
    tag = ctx.tag
    kind = "layer_scan" if tag == PAIR[0] else "controlled"
    base = checked_history(ROOT, f"results/phase1/{kind}/factual_{tag}/baseline.json")
    folder = R5 / "p54_decomposition" / tag
    ref = indexed(readlines(folder / "dev_scan.jsonl"), "case_id", "layer")
    ids = base["case_ids"][:20]
    if read(folder / "dev_scan_settings.json") != [ctx.editor, fingerprint(base), ids]:
        raise ValueError("Development scan settings mismatch")
    if set(ref) != {(i, l) for i in ids for l in ctx.grid} or set(ids) & set(ctx.ids):
        raise ValueError("Dev-sweep cohort mismatch")
    scope = [ctx.identity, fingerprint(base), file_sha(folder / "dev_scan.jsonl")]
    log = logbook(out, "dev_cells", scope, "case_id", "layer")
    if (out / "dev_sweep.json").exists():
        saved = read(out / "dev_sweep.json")
        if saved["scope"] != scope or set(log.rows) != set(ref):
            raise ValueError("Completed development journal has changed")
        return
    r = ctx.runner
    net, tok = r.model, r.tokenizer
    requests = {i: EditRequest(**base["requests"][i]) for i in ids}
    r.baseline = base
    baseline_file = out / "dev_baseline.json"
    checkpoint = None
    if not baseline_file.exists() or set(log.rows) != set(ref):
        # Exclude one full call for kernel warmup. Timed W0 setup then
        # starts from an empty baseline cache with the model already resident.
        # Use a development subject for warmup, keeping held-out data out of calibration.
        warm = requests[ids[0]]
        r.baseline = base
        with (
            _seeded(net, 42),
            r.editor.edit(net, tok, warm, LocalizationResult("warmup", (ctx.grid[0],)), allow_zero=True) as e,
        ):
            full_outcomes(r, warm)
        if not e.weight_restored:
            raise ValueError("Warmup did not restore W0")
        r.baseline = base
    if not baseline_file.exists():
        start = now(net)
        panels = r._benchmark()
        cases = {i: r.factual.evaluate(net, tok, req) for i, req in requests.items()}
        elapsed = now(net) - start
        for k, v in panels.items():
            if [(a["id"], a["correct"]) for a in v] != [(a["id"], a["correct"]) for a in base[k]]:
                raise ValueError("Dev W0 capability baseline mismatch")
        for i, v in cases.items():
            if [a["correct"] for a in v["locality"]] != [a["correct"] for a in base["cases"][i]["locality"]]:
                raise ValueError("Dev W0 locality mismatch")
        checkpoint = start + elapsed
        freeze(baseline_file, dict(scope=scope, seconds=elapsed, cases=cases, panels=panels))
    base_log = read(baseline_file)
    if base_log["scope"] != scope:
        raise ValueError("Dev baseline scope mismatch")
    r.baseline = dict(base, cases=base_log["cases"], **base_log["panels"])
    for i, req in requests.items():
        for l in ctx.grid:
            if (i, l) in log.rows:
                continue
            start = now(net)
            if checkpoint is None:
                checkpoint = start
            with (
                _seeded(net, 42),
                r.editor.edit(
                    net, tok, req, LocalizationResult("dev", (l,), request_id=i), allow_zero=True
                ) as edit,
            ):
                split = now(net)
                h = full_outcomes(r, req)["metrics"][H]
                scored = now(net)
            if not edit.weight_restored or (h is None) != (ref[i, l]["H"] is None):
                raise ValueError("Invalid development endpoint")
            finish = now(net)
            log.put(
                dict(
                    case_id=i,
                    layer=l,
                    H=h,
                    edit_s=split - start,
                    score_s=scored - split,
                    restore_s=finish - scored,
                    wall_s=finish - start,
                    active_wall_s=finish - checkpoint,
                    restored=True,
                )
            )
            checkpoint = finish
    start = now(net)

    def means(data):
        return {l: np.mean([data[i, l]["H"] for i in ids if data[i, l]["H"] is not None]) for l in ctx.grid}

    actual = means(log.rows)
    best = min(actual, key=lambda l: (-actual[l], l))
    end = now(net)
    argmax_s = end - start
    finalize_s = end - (start if checkpoint is None else checkpoint)
    if best != dict(zip(PAIR, (0, 9)))[tag] or max(abs(actual[l] - v) for l, v in means(ref).items()) > 1e-4:
        raise ValueError("Cold sweep disagrees with the frozen development scan")
    stages = {
        k: sum(x[k] for x in log.rows.values())
        for k in ("edit_s", "score_s", "restore_s", "wall_s", "active_wall_s")
    }
    result = dict(
        scope=scope,
        selected_layer=best,
        layer_means=actual,
        n=20,
        cells=160,
        w0_s=base_log["seconds"],
        argmax_s=argmax_s,
        finalize_s=finalize_s,
        **stages,
        T_setup=base_log["seconds"] + stages["active_wall_s"] + finalize_s,
    )
    if not (out / "dev_sweep.json").exists():
        freeze(out / "dev_sweep.json", result)


def historical(task, tag):
    folder = f"results/phase1/controlled/{task}_{tag}"
    base = checked_history(ROOT, folder + "/baseline.json")
    rows = [r for r in checked_history(ROOT, folder + "/locators.jsonl") if r["method"].startswith("Fixed-")]
    edits = indexed(checked_history(ROOT, folder + "/layer_cache.jsonl"), "case_id", "layer")
    keys = {(r["case_id"], r["selected_layers"][0]) for r in rows}
    unique = {k: edits[k] for k in keys}
    stages = dict(
        localization_s=sum(r["loc_time_s"] for r in rows),
        edit_s=sum(r["cost"]["time_s"] for r in unique.values()),
        evaluation_s=sum(r["evaluation_cost"]["time_s"] for r in unique.values()),
    )
    return dict(
        **stages,
        T_setup=sum(stages.values()),
        n_dev=len({i for i, l in unique}),
        n_independent=len({canonical_key(EditRequest(**base["requests"][i])) for i, l in unique}),
        n_cells=len(unique),
        layers=sorted({l for i, l in unique}),
        basis="Archived controlled fixed-family stage sum; W0 setup and orchestration unmeasured",
    )


def latency(setup, loc, edit, n, budget, **extra):
    return dict(
        T_setup=setup,
        T_loc=loc,
        T_edit=edit,
        T_e2e=loc + edit,
        e2e_basis="component sum",
        n_observed=n,
        amortized=amortized_cost_table(setup, loc, edit, n_observed=n),
        offline_information=budget,
        **extra,
    )


def analyze(out):
    report, tables = {}, []
    for tag in MODELS:
        prior = read(R5 / "p53_deployment" / tag / "model_summary.json")["report"]
        for task in ("factual", "safety"):
            if task not in prior:
                continue
            arms, detail = {}, {}
            for m, v in prior[task]["arms"].items():
                label = NAMES.get(m, m)
                setup = v["setup_s"]
                budget = "0 target examples"
                if "FewShot" in m:
                    budget = "5 target calibration examples and frozen 24-sequence bank"
                if m in ("Online Smooth F-PER", "Smooth-F-PER", "Witnessed-Smooth-F-PER"):
                    budget = "0 target examples, frozen 24-sequence bank"
                if m.startswith("MLP old/new"):
                    budget = "5 labeled target calibration examples"
                if m == "Strong-Fixed":
                    history = historical(task, tag)
                    detail["historical_family_sweep"] = history
                    setup = history["T_setup"]
                    budget = f"{history['n_dev']} development requests, {history['n_cells']} fixed-family endpoints"
                    budget += f", {history['n_independent']} distinct subjects or canonical questions"
                    label = "Legacy-Fixed" if task == "factual" else "Strong-Fixed"
                if m in ("Literal transfer", "Relative-depth transfer"):
                    budget = "0 target examples, source-model fixed-family sweep"
                arms[label] = latency(setup, v["hot_s"], v["edit_s"], v["n"], budget)
            if task == "factual":
                c = factual(tag)
                dev_path = out / tag / "dev_sweep.json"
                l = dict(zip(PAIR, (0, 9)))[tag]
                label = f"Strong-Fixed (adjusted C8 dev L{l})"
                arms[label] = dict(
                    status="pending_gpu", offline_information="20 development subjects, 160 scored edits"
                )
                if dev_path.exists():
                    detail["cold_dev_sweep"] = dev = read(dev_path)
                    if dev["scope"][0] != c.identity or dev["selected_layer"] != l or dev["cells"] != 160:
                        raise ValueError("Dev timing census mismatch")
                    arms[label] = latency(
                        dev["T_setup"],
                        0.0,
                        np.mean([c.known[i, l]["edit_s"] for i in c.ids]),
                        49,
                        "20 development subjects, 160 scored edits",
                    )
                cells = indexed(list(read_rows(out / tag / "serving.jsonl")), "case_id", "policy")
                if cells and read(out / tag / "serving_settings.json") != [c.identity, "serving-v1"]:
                    raise ValueError("Serving timing scope mismatch")
                for m in (SMOOTH, WIT):
                    subset = [cells[i, m] for i in c.ids if (i, m) in cells]
                    if any(v["layer"] != c.picks[v["case_id"]][m] or not v["restored"] for v in subset):
                        raise ValueError("Unverified serving record")
                    if len(subset) < 49:
                        arms[m].update(e2e_replay="pending_gpu", n_replayed=len(subset))
                        continue
                    means = {k: np.mean([r[k] for r in subset]) for k in TIMES}
                    arms[m] = latency(
                        arms[m]["T_setup"],
                        means["T_loc"],
                        means["T_edit"],
                        49,
                        "0 target examples, frozen 24-sequence bank",
                    )
                    arms[m].update(
                        means,
                        e2e_basis="synchronized outer clock",
                        warmups_excluded=1,
                        p50_p95={k: np.percentile([r[k] for r in subset], [50, 95]).tolist() for k in TIMES},
                    )
                if len(cells) == 98:
                    detail["paired_Witnessed_minus_Smooth"] = {
                        k: estimate(cells[i, WIT][k] - cells[i, SMOOTH][k] for i in c.ids) for k in TIMES
                    }
            online = arms["Online Smooth F-PER" if tag == MODELS[2] else SMOOTH]
            cross = {
                m: solve_crossover(
                    v["T_setup"],
                    v["T_loc"] + v["T_edit"],
                    online["T_setup"],
                    online["T_loc"] + online["T_edit"],
                )
                for m, v in arms.items()
                if "T_setup" in v
            }
            report[task + "/" + tag] = dict(arms=arms, crossover_vs_online=cross, **detail)
            tables.append(
                table(
                    task + " " + tag,
                    [
                        dict(
                            policy=m,
                            T_setup=v.get("T_setup"),
                            T_loc=v.get("T_loc"),
                            T_edit=v.get("T_edit"),
                            T_e2e=v.get("T_e2e"),
                            basis=v.get("e2e_basis", v.get("status")),
                            offline_information=v["offline_information"],
                            first_cheaper_N=cross.get(m, {}).get("first_integer"),
                            **{
                                str(a["N"]): f"{a['T_bar']:.8g}"
                                + (" (projection)" if a["is_projection"] else "")
                                for a in v.get("amortized", [])
                            },
                        )
                        for m, v in arms.items()
                    ],
                )
            )
    return report, tables


def main():
    args = options("p66_timing", ("analyze", "witness_e2e", "dev_sweep"), PAIR)
    if args.stage == "analyze":
        report, tables = analyze(args.output_dir)
        return publish(args.output_dir, "RQ3 amortized latency", report, tables)
    out = args.output_dir / args.model
    ctx = factual(args.model)
    ctx.args.device = args.device
    with lock(out / ".worker.lock"):
        (dev_sweep if args.stage == "dev_sweep" else witness_e2e)(ctx, out)


if __name__ == "__main__":
    main()
