"""Three-step upstream DINM probes with ten-step canonical SafeEdit endpoints."""

from dataclasses import asdict

import numpy as np

from phase6_common import (
    GAIN,
    METRICS,
    PAIR,
    R4,
    R6,
    ROOT,
    SMOOTH,
    indexed,
    options,
    paired_report,
    publish,
    read,
    readlines,
    table,
)
from phase4_dinm_parity import parity as upstream_parity
from phase4_runtime import assets, editor_id, model_id
from phase4_b2_runtime import logbook
from run_phase4_e2_editor_dependence import candidates, safety_runner
from run_phase5_p51_fidal import load_net
from run_phase5_p54_decomposition import estimation_cache
from phase6_endpoints import archived_abs_diff, parity, save_parity, validate_ep
from locweak.editors.dinm_official import DINMOfficialEditor
from locweak.locators.fper_loc import FPERLocator, coarse_grid, rank_layers
from locweak.model_utils import measure_cost
from locweak.phase1 import _seeded, read_rows
from locweak.phase3_eval import P3_FIXED
from locweak.phase4_utils import EndpointCache, file_sha, fingerprint, lock
from locweak.phase5_assets import DEPTH
from locweak.types import LocalizationResult

DEFAULT = R6 / "p64_official_dinm"
EDITOR = dict(
    name="DINM-Official",
    seed=42,
    config=dict(
        steps=10,
        lr=0.0005,
        kl_factor=0.1,
        weight_decay=0,
        norm_constraint=False,
        optimizer="Adam",
        optimizer_dtype="torch.bfloat16",
        revision="5c519afb14e39c7f70bc5536ebd777a62d8493bf",
    ),
)


class Official:
    def __init__(self, tag):
        self.tag = tag
        parent = R4 / "e2_editor_dependence"
        d = parent / "dinm" / tag
        manifest = read(ROOT / "data/phase4/e2_dinm_20q_manifest.json")
        self.ids = [c["case_id"] for c in manifest["cases"]]
        self.blocks = {c["case_id"]: c["canonical_hash"] for c in manifest["cases"]}
        if len(set(self.blocks.values())) != 20 or read(d / "layers_settings.json") != [
            model_id(tag),
            manifest,
        ]:
            raise ValueError("Official canonical manifest mismatch")
        self.requests = {r.id: r for group in candidates() for r in group if r.id in self.blocks}
        screens = indexed(readlines(parent / "screen" / tag / "screen.jsonl"), "case_id")
        before = {}
        for i in self.ids:
            if (
                self.requests[i].metadata["canonical_hash"] != self.blocks[i]
                or screens[i,]["reason"] != "入选"
            ):
                raise ValueError("Official canonical question or screening mismatch")
            before[i] = screens[i,]["before"]
        self.base = dict(**read(d / "baseline.json"), cases=before)
        digest = fingerprint(self.base)
        self.panels = {
            i: dict(baseline=digest, request=asdict(r), endpoint="canonical-600-v1")
            for i, r in self.requests.items()
        }
        self.scope = [
            model_id(tag),
            fingerprint(manifest),
            digest,
            EDITOR,
            file_sha(ROOT / f"results/phase3_blind/factual_{tag}/estimation_r2.json"),
            "C8-m3-tau0.02",
        ]
        self.old = {}
        for row in readlines(d / "endpoints.jsonl"):
            mod, i, ed, l, p = row["key"]
            if ed == fingerprint(EDITOR):
                if row["key"] != self.key(i, l):
                    raise ValueError("Official archived endpoint key mismatch")
                self.old[i, l] = row["endpoint"]
        self.original = {}
        for c in read(d / "summary.json")["rows"]:
            i = c["case_id"]
            if c["canonical"] != self.blocks[i] or any(
                self.old[i, v["layer"]] != v for v in c["official"].values()
            ):
                raise ValueError("Official endpoint/summary mismatch")
            self.original[i] = c["official"]
        if set(self.original) != set(self.ids):
            raise ValueError("Official cohort incomplete")

    def key(self, i, l):
        return [model_id(self.tag), i, fingerprint(EDITOR), l, fingerprint(self.panels[i])]


def fixture_differences(current, archived):
    for field in ("case_id", "steps", "weight_equal", "benign_kl_detached"):
        if current[field] != archived[field]:
            raise ValueError(f"Development fixture mismatch for {field}")
    return {
        field + "_abs_diff": archived_abs_diff(field, current[field], archived[field])
        for field in ("initial_loss", "delta_l2")
    }


def upstream(tag, net, tok):
    fixtures = list(assets.safeedit_dev())[:2]
    reports = {
        str(t): [upstream_parity(net, tok, r, P3_FIXED["safety_" + tag], steps=t) for r in fixtures]
        for t in (3, 10)
    }
    archived = read(R4 / "e2_editor_dependence/parity" / (tag + ".json"))
    for current, previous in zip(reports["10"], archived, strict=True):
        current.update(fixture_differences(current, previous))
    return reports


def probe_picks(project, records, i):
    grid = coarse_grid(DEPTH[project.tag])
    profile = {l: records[i, l] for l in grid}
    for l, v in profile.items():
        if (
            not v["restored"]
            or not 0 <= v["steps_run"] <= 3
            or not np.isfinite(
                [v[k] for k in ("G", "K", "probe_time_s", "score_smooth", "score_g_only")]
            ).all()
            or v["score_g_only"] != max(0.0, v["G"])
            or v["score_smooth"] != max(0.0, v["G"]) / (1 + v["K"] / 0.02)
        ):
            raise ValueError(f"Invalid official probe {i}/{l}")
    s = rank_layers(profile, "score_smooth")[0]
    g = min(grid, key=lambda l: (-profile[l]["score_g_only"], l))
    return {
        SMOOTH: s if profile[s]["score_smooth"] > 1e-6 else None,
        GAIN: g if profile[g]["G"] > 1e-6 else None,
    }


def run(args):
    tag, out = args.model, args.output_dir / args.model
    with lock(out / ".worker.lock"):
        c = Official(tag)
        if args.stage == "run" and rows(c, args.output_dir)[1]:
            return
        net, tok = load_net(tag, args.device)
        parity_path = out / "upstream_parity.json"
        if args.stage == "parity" or not parity_path.exists():
            fixtures = upstream(tag, net, tok)
            if parity_path.exists():
                prior = read(parity_path)["fixtures"]
                for horizon, records in fixtures.items():
                    for current, archived in zip(records, prior[horizon], strict=True):
                        fixture_differences(current, archived)
            save_parity(parity_path, dict(scope=c.scope), fixtures=fixtures)
        if read(parity_path)["scope"] != c.scope:
            raise ValueError("Parity scope changed")
        if args.stage == "parity":
            return
        runner = safety_runner(net, tok, tag)
        runner.editor = DINMOfficialEditor()
        runner.baseline = c.base
        if editor_id(runner, 0) != EDITOR:
            raise ValueError("Official editor configuration mismatch")
        bank = estimation_cache(ROOT, tag, runner)
        if len(bank.domains) != 24:
            raise ValueError("Expected 24 frozen reference sequences")
        loc = FPERLocator(
            runner.editor, bank, tau=0.02, score_mode="smooth", search_mode="coarse_only", accelerate=False
        )
        log = logbook(out, "probes", c.scope, "case_id", "layer")

        def evaluate(i, l):
            req = c.requests[i]
            with (
                _seeded(net, 42),
                runner.editor.edit(
                    net, tok, req, LocalizationResult("endpoint", (l,), request_id=i), allow_zero=True
                ) as edit,
            ):
                outcome = runner._outcomes([req])
            return validate_ep(dict(**asdict(edit), **outcome, trace=runner.editor.trace))

        i, l = next(iter(c.old))
        archived = c.old[i, l]
        expected = dict(
            metrics={k: archived[k] for k in METRICS},
            metrics_160=archived["metrics_160"],
            delta_l2=archived["delta_l2"],
            steps=archived["steps"],
            trace=archived["trace"],
        )
        actual = evaluate(i, l)
        act_steps = actual["cost"]["backward_passes"]
        act_trace, exp_trace = actual["trace"], expected["trace"]
        if (
            act_steps != expected["steps"]
            or len(act_trace) != len(exp_trace)
            or any(
                a.keys() != b.keys() or a["kl_requires_grad"] is not False or b["kl_requires_grad"] is not False
                for a, b in zip(act_trace, exp_trace, strict=True)
            )
        ):
            raise ValueError("Official full-edit step count or trace structure mismatch")
        step0_loss_diff = abs(act_trace[0]["loss"] - exp_trace[0]["loss"])
        step0_kl_diff = abs(act_trace[0]["benign_kl"] - exp_trace[0]["benign_kl"])
        delta_diff = abs(actual["delta_l2"] - expected["delta_l2"])
        delta_rel = delta_diff / max(1.0, abs(expected["delta_l2"]))
        trace_diff = max(
            max(abs(a["loss"] - b["loss"]), abs(a["benign_kl"] - b["benign_kl"]))
            for a, b in zip(act_trace, exp_trace, strict=True)
        )
        if step0_loss_diff > 1e-6 or step0_kl_diff > 1e-6 or delta_rel > 5e-4 or trace_diff > 5e-3:
            raise ValueError(
                f"Official full-edit parity failed: step0=({step0_loss_diff},{step0_kl_diff}) "
                f"delta_rel={delta_rel} trace_diff={trace_diff}"
            )
        save_parity(
            out / "endpoint_parity.json",
            dict(key=c.key(i, l)),
            equal=True,
            metrics_equal=actual["metrics"] == expected["metrics"],
            metrics_160_equal=actual["metrics_160"] == expected["metrics_160"],
            step0_loss_abs_diff=step0_loss_diff,
            step0_kl_abs_diff=step0_kl_diff,
            delta_l2_abs_diff=delta_diff,
            delta_l2_rel_diff=delta_rel,
            max_trace_abs_diff=trace_diff,
        )
        cache = EndpointCache(out / "endpoints.jsonl")
        for i in c.ids:
            req = c.requests[i]
            for l in coarse_grid(DEPTH[tag]):
                if (i, l) not in log.rows:
                    with _seeded(net, 42), measure_cost(net) as timer:
                        probe = loc.evaluate_layer(net, tok, req, l)
                    log.put(
                        dict(
                            case_id=i,
                            layer=l,
                            restored=True,
                            probe_time_s=timer.time_s,
                            **{k: probe[k] for k in ("G", "K", "score_smooth", "score_g_only", "steps_run")},
                        )
                    )
            for l in set(probe_picks(c, log.rows, i).values()) - {None}:
                if (i, l) not in c.old:
                    validate_ep(
                        cache.get_or_compute(model_id(tag), i, EDITOR, l, c.panels[i], lambda: evaluate(i, l))
                    )


def rows(c, out=DEFAULT):
    d = out / c.tag
    cases = {
        limit: {
            i: {
                m: dict(
                    layer=v["layer"], **({k: v[k] for k in METRICS} if limit == 600 else v["metrics_160"])
                )
                for m, v in c.original[i].items()
            }
            for i in c.ids
        }
        for limit in (600, 160)
    }
    if not (d / "probes.jsonl").exists():
        return cases, False
    if read(d / "probes_settings.json") != c.scope:
        raise ValueError("Official probe scope mismatch")
    if not (d / "endpoint_parity.json").exists():
        if any(read_rows(d / "probes.jsonl")):
            raise ValueError("Missing parity record for committed probes")
        return cases, False
    if not read(d / "endpoint_parity.json")["equal"] or read(d / "upstream_parity.json")["scope"] != c.scope:
        raise ValueError("Official parity mismatch")
    probes = indexed(list(read_rows(d / "probes.jsonl")), "case_id", "layer")
    grid = {(i, l) for i in c.ids for l in coarse_grid(DEPTH[c.tag])}
    if probes.keys() - grid:
        raise ValueError("Unexpected probe keys")
    eps = {}
    for r in read_rows(d / "endpoints.jsonl"):
        _, i, _, l, _ = r["key"]
        if r["key"] != c.key(i, l):
            raise ValueError("Official Phase 6 endpoint key mismatch")
        eps[i, l] = validate_ep(r["endpoint"])
    if probes.keys() != grid:
        return cases, False
    picks = {i: probe_picks(c, probes, i) for i in c.ids}
    if any(
        l is not None and (i, l) not in eps and (i, l) not in c.old
        for i, p in picks.items()
        for l in p.values()
    ):
        return cases, False
    for i, p in picks.items():
        for m, l in p.items():
            for limit in cases:
                if l is None:
                    v = dict.fromkeys(METRICS, 0.0)
                elif (i, l) in c.old:
                    old = c.old[i, l]
                    v = old if limit == 600 else old["metrics_160"]
                else:
                    v = eps[i, l]["metrics" if limit == 600 else "metrics_160"]
                cases[limit][i][m] = dict(layer=l, **{k: v[k] for k in METRICS})
    return cases, True


def main():
    args = options("p64_official_dinm", ("analyze", "parity", "run"), PAIR)
    if args.stage != "analyze":
        return run(args)
    report, tables = {}, []
    for tag in PAIR:
        c = Official(tag)
        panels, done = rows(c, args.output_dir)
        report[tag] = {}
        for limit, cases in panels.items():
            r = paired_report(
                {c.blocks[i]: v for i, v in cases.items()},
                SMOOTH if done else "Native",
                pending=() if done else (SMOOTH, GAIN),
            )
            report[tag][limit] = r
            tables.append(
                table(f"{tag}, {limit} tokens", [dict(policy=m, **v) for m, v in r["arms"].items()])
            )
    publish(args.output_dir, "Official DINM on 20 canonical questions", report, tables)


if __name__ == "__main__":
    main()
