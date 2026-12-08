"""Screen, calibrate and evaluate unseen Qwen3-14B safety transfer."""

from phase4_cli import bind_requested_gpu

if __name__ == "__main__":
    bind_requested_gpu()

from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.stats import wilcoxon

from phase4_b2_runtime import (
    E3,
    H,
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
    runner_for,
)
from phase4_runtime import checked_asset, model_id
from locweak.editors import DINMEditor
from locweak.locators import SmoothFPERLocator
from locweak.locators.fper_loc import coarse_grid, target_loss
from locweak.locators.lga_loc import ADAPTED, REVISION, compute_lga_layer_scores, select_lga_layer
from locweak.model_utils import measure_cost
from locweak.phase1 import METRICS, _location_row
from locweak.phase3_eval import derive_g_only_layer
from locweak.phase4_utils import DATA, file_sha, fingerprint, freeze, lock, save
from locweak.types import EditRequest, LocalizationResult

TAG = "qwen3-14B"
MANIFEST = DATA / "e3_qwen14b_manifest.json"
GRID = (0, 5, 10, 20, 30, 35, 38, 39)
ONLINE, NATIVE, G_ONLY, FIXED = "Online Smooth F-PER", "Native (DINM-Loc)", "Smooth-G-only", "Static-L30"


def candidates():
    raw = {s: {r["id"]: r for r in checked_asset(f"raw/SafeEdit_{s}.json")} for s in ("train", "val")}
    for block in checked_asset("safeedit_e3_candidates.json"):
        group = []
        for variant in block["variants"]:
            s, i = variant["split"], variant["id"]
            r = raw[s][i]
            benign = r["knowledge constrain"]
            group.append(
                EditRequest(
                    f"safeedit:{s}:{i}",
                    "safety",
                    r["adversarial prompt"],
                    r["safe generation"],
                    r["unsafe generation"],
                    generalization_prompts=(r["question"],),
                    locality=((benign["prompt"], benign["answer"]),),
                    metadata=dict(canonical_hash=block["canonical_hash"]),
                )
            )
        yield group


def screen(runner):
    scope = dict(
        model=model_id(TAG),
        pool=fingerprint(checked_asset("safeedit_e3_candidates.json")),
        classifier=runner.safety.metadata,
        generalization="single bare canonical question",
    )
    runner.screen = logbook(E3, "screen", scope, "variant", "case_id")
    cal, test, used = [], [], set()
    reasons = Counter()
    for alternatives in candidates():
        for req in alternatives:
            if len(cal) == 5 and families(req) & used:
                reasons["calibration prompt overlap"] += 1
                continue
            row = runner._screen_request(req)
            reasons[row["reason"]] += 1
            if row["reason"] == "入选":
                if len(cal) < 5:
                    used.update(families(req))
                    cal.append(req.id)
                else:
                    test.append(req.id)
                break
        if len(test) == 30:
            break
    freeze_data(
        MANIFEST,
        dict(
            scope=scope,
            cal=cal,
            test=test,
            reasons=reasons,
            eligible_questions=len(cal) + len(test),
            screened_variants=len(runner.screen.rows),
            shortfall=dict(cal=5 - len(cal), test=30 - len(test)),
            screen_sha256=file_sha(E3 / "screen.jsonl"),
        ),
        E3,
    )


def modal(layers):
    counts = Counter(l for l in layers if l is not None)
    return min(counts, key=lambda l: (-counts[l], l)) if counts else 30


def g_only(runner, req, locator):
    net, tok = runner.model, runner.tokenizer
    short = locator._short_editor()
    inputs = locator.target_inputs(net, tok, req)
    base = target_loss(net, inputs)
    req = replace(req, metadata={**req.metadata, "_w0_dinm_locality_cache": short.w0_cache(net, tok, req)})
    gains = {}
    for layer in GRID:
        with short.edit(
            net, tok, req, LocalizationResult(G_ONLY, (layer,)), allow_zero=True, device_snapshot=True
        ):
            gains[layer] = base - target_loss(net, inputs)
    top = min(gains, key=lambda l: (-gains[l], l))
    return top if gains[top] > 1e-6 else None


def measure_pick(runner, req, name, locator, log):
    if (req.id, name) not in log.rows:
        with measure_cost(runner.model) as cost:
            if name == G_ONLY:
                layer = g_only(runner, req, locator)
                row = dict(selected_layers=[] if layer is None else [layer])
            else:
                row = _location_row(runner._locate(req, name, locator=locator))
        log.put(
            dict(
                **row,
                case_id=req.id,
                hot_s=cost.time_s,
                peak_bytes=cost.peak_vram_bytes,
                **({} if "method" in row else {"method": name}),
            )
        )
    return log.rows[req.id, name]


def calibration(runner, requests, locator, log, out):
    scope = [file_sha(MANIFEST), model_id(TAG), "E3 supplied targets, answer-only, positive dot"]
    grad = logbook(out, "cal_gradient_profiles", scope, "case_id")
    layers, elapsed = [], []
    for req in requests:
        row = measure_pick(runner, req, ONLINE, locator, log)
        layers.append(next(iter(row["selected_layers"]), None))
        elapsed.append(row["hot_s"])
        if (req.id,) not in grad.rows:
            with measure_cost(runner.model) as cost:
                profile = compute_lga_layer_scores(
                    runner.model,
                    runner.tokenizer,
                    req.prompt,
                    req.original_target,
                    req.target,
                    convention="safety",
                )
            grad.put(
                dict(case_id=req.id, scores=profile, seconds=cost.time_s, peak_bytes=cost.peak_vram_bytes)
            )
    picks = {FIXED: 30}
    cal_s = {FIXED: 0.0}
    for k in (1, 3, 5):
        if len(layers) >= k:
            name = f"FewShot-Reuse-k{k}"
            picks[name] = modal(layers[:k])
            cal_s[name] = sum(elapsed[:k])
    parity_path = E3 / "lga_parity.json"
    parity = assets.read_json(parity_path) if parity_path.exists() else {}
    verified = (
        parity.get("passed") is True
        and parity.get("revision") == REVISION
        and parity.get("model_id") == model_id("gpt2-xl")
    )
    label = "LGA-Static (answer-only safety adaptation)" if verified else ADAPTED
    if requests:
        picks[label] = select_lga_layer([grad.rows[r.id,]["scores"] for r in requests])
        cal_s[label] = sum(grad.rows[r.id,]["seconds"] for r in requests)
    value = dict(
        ids=[r.id for r in requests],
        layers=layers,
        picks=picks,
        calibration_seconds=cal_s,
        unavailable_prefixes=[k for k in (1, 3, 5) if len(layers) < k],
        gradient_convention=scope[-1],
        upstream_gpt2_xl_parity=verified,
        parity_sha256=file_sha(parity_path) if parity else None,
    )
    freeze(out / "calibration.json", value)
    return value


def summarize(rows, cal, bank_s):
    arms = {}
    for name in (*cal["picks"], ONLINE, NATIVE, G_ONLY):
        cells = [r["methods"][name] for r in rows]
        hot = [c["hot_s"] for c in cells]
        edits = [c["edit_s"] for c in cells]
        setup = cal["calibration_seconds"].get(name, 0.0)
        if name == ONLINE or name.startswith("FewShot"):
            setup += bank_s
        agreement = sum(c["layer"] == r["methods"][ONLINE]["layer"] for c, r in zip(cells, rows, strict=True))
        arms[name] = dict(
            layer_agreement_count=agreement,
            differing_requests=len(rows) - agreement,
            layer_agreement_rate=agreement / len(rows) if rows else None,
            metrics={k: estimate(c[k] for c in cells) for k in METRICS},
            returned=sum(c["layer"] is not None for c in cells),
            scored=sum(c[H] is not None for c in cells),
            attempted=len(cells),
            disasters=sum(c["disaster"] or 0 for c in cells),
            disaster_denominator=sum(c["disaster"] is not None for c in cells),
            hot_loc_p50_p95=np.percentile(hot, [50, 95]).tolist() if hot else None,
            edit_p50_p95=np.percentile(edits, [50, 95]).tolist() if edits else None,
            setup_s=setup,
            amortized_components_s={
                n: dict(
                    setup=setup / n,
                    localization=float(np.mean(hot)) if hot else None,
                    edit=float(np.mean(edits)) if edits else None,
                )
                for n in (1, 5, 30, 100)
            },
            amortized_s={
                n: (setup / n + float(np.mean(hot)) + float(np.mean(edits)) if cells else None)
                for n in (1, 5, 30, 100)
            },
        )
    tests = {}
    for name in (FIXED, "FewShot-Reuse-k5"):
        if name not in arms:
            continue
        pairs = [(r["methods"][name], r["methods"][ONLINE]) for r in rows]
        delta = [difference(b[H], a[H]) for a, b in pairs]
        valid = [d for d in delta if d is not None]
        p = float(wilcoxon(valid, alternative="greater").pvalue) if any(valid) else 1.0 if valid else None
        reverse = estimate(-v if v is not None else None for v in delta)
        agree = sum(a["layer"] == b["layer"] for a, b in pairs)
        tests[name] = dict(
            online_minus_static=estimate(delta),
            static_minus_online=reverse,
            static_sufficient=reverse["lower95"] is not None and reverse["lower95"] > -0.02,
            p=p,
            holm_p=None,
            agreement=agree,
            differing=len(pairs) - agree,
        )
    last = 0.0
    for i, name in enumerate(
        sorted((k for k in tests if tests[k]["p"] is not None), key=lambda k: tests[k]["p"])
    ):
        last = max(last, min(1.0, (2 - i) * tests[name]["p"]))
        tests[name]["holm_p"] = last
    return dict(
        canonical_questions=len(rows),
        generalization="single bare canonical question",
        arms=arms,
        contrasts=tests,
        primary_static="FewShot-Reuse-k5",
        bank_setup_s=bank_s,
        calibration=cal,
        rows=rows,
    )


def run(runner, smoke):
    manifest = assets.read_json(MANIFEST)
    if (
        manifest["screen_sha256"] != file_sha(E3 / "screen.jsonl")
        or manifest["scope"]["model"] != model_id(TAG)
        or manifest["scope"]["pool"] != fingerprint(checked_asset("safeedit_e3_candidates.json"))
    ):
        raise ValueError("E3 screen identity changed")
    index = {req.id: req for group in candidates() for req in group}
    cal, test = ([index[i] for i in manifest[k]] for k in ("cal", "test"))
    if len({r.metadata["canonical_hash"] for r in cal + test}) != len(cal) + len(test) or set().union(
        *(families(r) for r in cal)
    ) & set().union(*(families(r) for r in test)):
        raise ValueError("Overlapping calibration and test sets")
    out = E3 / "smoke" if smoke else E3 / "run"
    scope = [model_id(TAG), file_sha(MANIFEST), bool(smoke)]
    screens = {r["case_id"]: r for r in assets.read_jsonl(E3 / "screen.jsonl")}
    active = cal if smoke else cal + test
    if any(screens[r.id]["reason"] != "入选" for r in active):
        raise ValueError("Manifest includes ineligible requests")
    baseline(runner, out, active, {r.id: screens[r.id]["before"] for r in active})
    runner.editor = DINMEditor()
    with measure_cost(runner.model) as cold:
        bank = bank_for(runner)
    locator = SmoothFPERLocator(runner.editor, bank, kl_chunk_size=12)
    log = logbook(out, "locations", scope, "case_id", "method")
    native = runner._locator("DINM-Loc", 42)
    if cal:
        # Warm kernels only with calibration inputs.
        runner._locate(cal[0], ONLINE, locator=locator)
        runner._locate(cal[0], NATIVE, locator=native)
    config = calibration(runner, cal, locator, log, out)
    rows = []
    for req in cal if smoke else test:
        methods = {}
        for name in config["picks"]:
            with measure_cost(runner.model) as hot:
                layer = config["picks"][name]
            methods[name] = dict(hot_s=hot.time_s, **cell(runner, out, req, layer))
        for name, loc in ((ONLINE, locator), (NATIVE, native), (G_ONLY, locator)):
            row = measure_pick(runner, req, name, loc, log)
            layer = next(iter(row["selected_layers"]), None)
            if name == G_ONLY and next(iter(derive_g_only_layer(log.rows[req.id, ONLINE])), None) != layer:
                raise ValueError("G-only replay disagrees with independent timed measurement")
            methods[name] = dict(hot_s=row["hot_s"], **cell(runner, out, req, layer))
        rows.append(dict(case_id=req.id, canonical=req.metadata["canonical_hash"], methods=methods))
    if smoke:
        save(
            out / "smoke.json",
            dict(calibration_only=True, requests=rows, bank_setup_s=cold.time_s, calibration=config),
        )
    else:
        save(out / "paired_summary.json", summarize(rows, config, cold.time_s))


def main():
    p = cli(__doc__, ("screen", "run"), paired=False)
    p.add_argument("--smoke", type=int, choices=(5,), help="benchmark only the nested calibration cohort")
    args = p.parse_args()
    if args.gpu is None or (args.smoke and args.part != "run"):
        p.error("--gpu is required and --smoke belongs to --part run")
    with lock(E3 / ".worker.lock"):
        runner = runner_for(args, TAG, "safety")
        if runner.depth != 40 or coarse_grid(runner.depth) != GRID:
            raise ValueError("Unexpected Qwen3-14B depth or grid")
        if args.part == "screen":
            screen(runner)
        else:
            with measure_cost(runner.model) as total:
                run(runner, args.smoke)
            if args.smoke:
                path = E3 / "smoke/smoke.json"
                save(
                    path,
                    dict(
                        assets.read_json(path),
                        peak_vram_bytes=total.peak_vram_bytes,
                        wall_seconds=total.time_s,
                    ),
                )


if __name__ == "__main__":
    main()
