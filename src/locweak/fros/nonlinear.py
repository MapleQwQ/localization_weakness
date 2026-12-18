"""Frozen Pilot-20 nonlinear replay. Only the offline join uses outcomes."""

import argparse
import json
import math
import random
from copy import deepcopy

import numpy as np
import torch
from transformers import AutoTokenizer

from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9 import trajectory as tr
from ..model_utils import module_hook
from ..phase4_utils import atomic_write, file_sha, fingerprint, save
from ..weight_guard import WeightGuard
from . import evaluate as ev
from . import probes, protocol, response, runner, scores
from .probes import PANELS, PRIMARY
from .protocol import EDITORS, METRICS, OUT, TAGS, fixed, keys, layers
from .statistics import association, auc, loso, mean, paired

NL = "FROS_NL"
NO_BARE = "FROS_NL_no_bare"
POS = "FROS_NL_pos_only"
DIAGNOSTICS = {f"{NL}_{panel}": panel for panel in PANELS[1:]}
LINEAR = (ev.EXACT, "FROS_FixedW0", "real_action")
FIXED = "Strong-Fixed"
CELLS = dict(zip(ev.CELLS, ("JR", "JA", "LR", "LA", "QR", "QA"), strict=True))


@torch.no_grad()
def inject(model, batch, layer, v, d):
    """Apply the forecast at every position, including the full padded prefix."""

    def add(module, args, out):
        dtype = torch.float64 if out.dtype == torch.float64 else torch.float32
        shift = (args[0].to(dtype) @ d.to(dtype)).unsqueeze(-1) * v.to(dtype)
        # Use the same BF16 displacement as the frozen JVP and R7 replay.
        return out + shift.to(out.dtype)

    with module_hook(tr.down(model, layer), add):
        return response.logits(model, batch)


@torch.no_grad()
def explicit_check(model, batch, layer, v, d, y, margins):
    """Use a private projection for the dense reference. Never write model weights."""
    projection = tr.down(model, layer)
    reference = deepcopy(projection)
    with WeightGuard(
        reference, ["weight"], device_snapshot=True, allow_zero=True
    ) as guard:
        reference.weight.add_(torch.outer(v, d))
        with module_hook(projection, lambda module, args, out: reference(*args)):
            dense = response.logits(model, batch).float()
    if not guard.weight_restored or not torch.isfinite(dense).all():
        raise ArithmeticError("Invalid guarded dense reference")
    # Rounding W + vd^T to BF16 and rounding after projection need not commute.
    return float((scores.margins(dense, y)[0] - margins).abs().max())


def check_base(batch, base, y, meta, saved):
    if batch.take is None or meta["compact"] is not False or meta != saved["probe"]:
        raise ValueError("Padded batch or probe mismatch")
    m0, r0 = scores.margins(base, y)
    if y.tolist() != meta["labels"] or m0.tolist() != saved["tokens"]["m0"]:
        raise ValueError("W0 label or m0 mismatch")
    if r0.tolist() != saved["tokens"]["r0"]:
        raise ValueError("W0 rival mismatch")


def panel_scores(margins, probe):
    """Token minimum within prompt, then prompt minimum within each panel."""
    parts = np.split(np.asarray(margins), np.cumsum(probe["lengths"])[:-1])
    worst = [float(part.min()) for part in parts]
    panels = probe["panels"]
    result = {POS: min(worst[:3]) / 2}
    for name, panel in [(NL, PRIMARY), *DIAGNOSTICS.items()]:
        ids = panels[panel]
        if ids is None:
            result[name] = None
            continue
        negative = min(worst[i] for i in ids)
        result[name] = min(*worst[:3], negative) / 2
        if name == NL:
            result[NO_BARE] = min(*worst[1:3], negative) / 2
    return result


def stamp(tag):
    return fingerprint([file_sha(OUT / f"{tag}.jsonl"), file_sha(__file__)])


def sample(tag):
    return random.Random(42).choice(sorted(keys(tag)))


def check_forecast(saved, norm, stop):
    if not math.isfinite(norm) or norm != saved["v_norm"] or stop != saved["stop"]:
        raise ValueError(
            f"Frozen forecast mismatch for {saved['case_id']} L{saved['layer']}"
        )


def collect(tag):
    saved = protocol.read(tag)
    if saved.keys() != keys(tag) or any(r.get("failure") for r in saved.values()):
        raise ValueError(f"Incomplete Phase 13 source for {tag}")
    signature = stamp(tag)
    requests = probes.requests()
    audit = probes.Audit.full(
        AutoTokenizer.from_pretrained(PHASE7_MODELS[tag].path, local_files_only=True)
    )
    screens = {
        r.id: probes.screened(r, audit, allow_positive_fact=True) for r in requests
    }
    model, tok, meta = load_model_bf16(tag, device_map={"": torch.device("cuda:0")})
    physical = layers(tag)
    ready = {}
    for req in requests:
        start = tr.clock(model)
        batch, base, y, probe = response.prepare(model, tok, req, screens[req.id])
        ready[req.id] = batch, y, probe, tr.clock(model) - start
        first = saved[EDITORS[0], req.id, physical[0]]
        check_base(batch, base, y, probe, first)
        for name in EDITORS:
            for p in physical:
                row = saved[name, req.id, p]
                if row["probe"] != probe or any(
                    row["tokens"][k] != first["tokens"][k] for k in ("m0", "r0")
                ):
                    raise ValueError(f"Inconsistent W0 for {tag}/{req.id}")

    sampled = sample(tag)
    rows = {}
    for name in EDITORS:
        hp = runner.frozen_editor(tag, name, model, meta).hparams
        prepared = {}
        for req in requests:
            start = tr.clock(model)
            cache, v, stops = runner.forecast(model, tok, req, name, hp)
            prepared[req.id] = cache, v, stops, tr.clock(model) - start
        # Match the frozen layer-major covariance access order.
        for p in physical:
            for req in requests:
                key = name, req.id, p
                cache, v, stops, setup = prepared[req.id]
                norm, stop = float(v[p].norm()), int(stops[p])
                check_forecast(saved[key], norm, stop)
                batch, y, probe, base_time = ready[req.id]
                start = tr.clock(model)
                d = tr.extract_editor_dual(model, tok, req, p, name, hp, cache)
                forward = tr.clock(model)
                z = inject(model, batch, p, v[p], d).float()
                if not torch.isfinite(z).all():
                    raise FloatingPointError(f"Nonfinite NL logits {tag}/{key}")
                margins, rivals = scores.margins(z, y)
                values = margins.tolist()
                proxy = panel_scores(values, probe)
                elapsed = tr.clock(model) - forward
                rows[key] = {
                    "tag": tag,
                    "editor": name,
                    "case_id": req.id,
                    "layer": p,
                    "signature": signature,
                    "v_norm": norm,
                    "stop": stop,
                    "margins": values,
                    "rivals": rivals.tolist(),
                    "proxy": proxy,
                    "timing": {
                        "base": base_time,
                        "setup": setup,
                        "dual": forward - start,
                        "nl_forward": elapsed,
                    },
                }
                if key == sampled:
                    diff = explicit_check(model, batch, p, v[p], d, y, margins)
                    rows[key]["max_abs_margin_diff"] = diff
                    print(tag, key, "max_abs_margin_diff", diff)
            print(tag, name, p, len(rows))
    if rows.keys() != saved.keys():
        raise ValueError("Incomplete NL collection")
    raw = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows.values())
    atomic_write(OUT / f"nl_{tag}.jsonl", lambda f: f.write(raw.encode()))


def load():
    cells, failures = ev.load()  # Checks source signatures and canonical pairing.
    if failures:
        raise ValueError(f"Invalid Phase 13 source: {failures[0]}")
    checks = {}
    for tag in TAGS:
        signature = stamp(tag)
        sampled = sample(tag)
        rows = {}
        with (OUT / f"nl_{tag}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row["editor"], row["case_id"], row["layer"]
                if key in rows or row["tag"] != tag or row["signature"] != signature:
                    raise ValueError(f"Duplicate or stale NL endpoint {tag}/{key}")
                rows[key] = row
        if rows.keys() != keys(tag):
            raise ValueError(f"Wrong NL endpoint set for {tag}")
        for name in EDITORS:
            for group in cells[tag, name]:
                for source in group:
                    key = name, source["case_id"], source["layer"]
                    row = rows[key]
                    check_forecast(source, row["v_norm"], row["stop"])
                    n = sum(source["probe"]["lengths"])
                    if (
                        source["probe"]["compact"] is not False
                        or len(row["rivals"]) != n
                        or len(row["margins"]) != n
                        or not np.isfinite(row["margins"]).all()
                        or row["proxy"] != panel_scores(row["margins"], source["probe"])
                        or ("max_abs_margin_diff" in row) != (key == sampled)
                    ):
                        raise ValueError(f"NL audit mismatch {tag}/{key}")
                    source["nl"] = row
        diff = rows[sampled]["max_abs_margin_diff"]
        if not math.isfinite(diff) or diff < 0:
            raise ValueError("Nonfinite explicit check")
        checks[tag] = {
            "editor": sampled[0],
            "case_id": sampled[1],
            "layer": sampled[2],
            "max_abs_margin_diff": diff,
            "within_v9_tolerance": diff < 1.0,
        }
    return cells, checks


def ranks(x, y):
    return {
        mode + "_" + k: v
        for mode, a, b in (("raw", x, y), ("loso", loso(x), loso(y)))
        for k, v in association(a, b).items()
    }


def fidelity(x, real, h):
    idx = np.arange(len(x))
    pick = x.argmax(1)
    diff = 2 * (x - real)
    return {
        **ranks(x, real),
        "MAE": abs(diff).mean(1),
        "bias": diff.mean(1),
        "P90": np.percentile(abs(diff), 90, axis=1),
        "P95": np.percentile(abs(diff), 95, axis=1),
        "sign_flip": (np.sign(x) != np.sign(real)).mean(1),
        "margin_regret": 2 * (real.max(1) - real[idx, pick]),
        "H_regret": h.max(1) - h[idx, pick],
    }


def token_stats(rows):
    """All primary decisions for rivals. Minima are per endpoint, before halving."""
    negative = {}
    rivals = {}
    for r in rows:
        probe, tok, nl = r["probe"], r["tokens"], r["nl"]
        groups = np.repeat(np.arange(len(probe["lengths"])), probe["lengths"])
        primary = (groups < 3) | np.isin(groups, probe["panels"][PRIMARY])
        rr, r0 = (np.asarray(tok[k])[primary] for k in ("rr", "r0"))
        switched = rr != r0
        for name, pred in (
            (ev.EXACT, tok["rp"]),
            ("FROS_FixedW0", tok["r0"]),
            (NL, nl["rivals"]),
        ):
            p = np.asarray(pred)[primary]
            hit = p == rr
            rivals.setdefault(name, []).append(
                [
                    len(rr),
                    switched.sum(),
                    (p != r0).sum(),
                    hit.sum(),
                    (hit & switched).sum(),
                ]
            )
        for name, margins in (
            (ev.REAL, tok["real"]),
            (ev.EXACT, tok["proxy"]),
            ("real_action", tok["linear"]),
            (NL, nl["margins"]),
            (NO_BARE, nl["margins"]),
            *((k, nl["margins"]) for k in DIAGNOSTICS),
        ):
            ids = probe["panels"][DIAGNOSTICS.get(name, PRIMARY)]
            if ids is None:
                continue
            m = np.asarray(margins)
            pos = m[(groups >= int(name == NO_BARE)) & (groups < 3)].min()
            neg = m[np.isin(groups, ids)].min()
            negative.setdefault(name, []).append([pos, neg, neg <= pos])
    return negative, rivals


def cell_stats(cell, grid, other):
    tag, editor = cell
    physical = np.array(layers(tag))
    depth = 1 + 4 * physical // PHASE7_MODELS[tag].depth
    idx = np.arange(len(grid))

    def matrix(fn, rows=grid):
        return np.array([[fn(r) for r in group] for group in rows], float)

    values = {k: matrix(lambda r, k=k: r[k]) for k in METRICS}
    h = values["H"]
    real = matrix(lambda r: r["step4"][PRIMARY][ev.REAL])
    methods = {
        ev.REAL: real,
        **{k: matrix(lambda r, k=k: r["proxy"][k]) for k in LINEAR},
        **{
            k: matrix(lambda r, k=k: r["nl"]["proxy"][k])
            for k in (NL, NO_BARE, POS, *DIAGNOSTICS)
        },
    }
    selection, picks, capability, fidelity_table = {}, {}, {}, {}

    def select(key, subjects, pick):
        layer = physical[pick]
        selected = {m: v[subjects, pick] for m, v in values.items()}
        selection[key] = {m: np.full(len(grid), np.nan) for m in selected}
        for m, v in selected.items():
            selection[key][m][subjects] = v
        picks[key] = {
            "layer": layer,
            "Q1": depth[pick] == 1,
            "Loc=0": selected["Loc"] == 0,
        }

    # Sorted physical columns give lowest-layer ties throughout, including swaps.
    select(FIXED, idx, np.full(len(grid), layers(tag).index(fixed(tag)[editor])))
    select("Oracle", idx, h.argmax(1))
    for key, radii in methods.items():
        valid = np.isfinite(radii)
        if (valid.any(1) != valid.all(1)).any() or (
            key not in DIAGNOSTICS and not valid.all()
        ):
            raise ValueError(f"Incomplete ranking {cell}/{key}")
        subjects = idx[valid.all(1)]
        x = radii[subjects]
        select(key, subjects, x.argmax(1))
        for m in ("H", "Gen", "Loc"):
            for k, v in ranks(x, values[m][subjects]).items():
                selection[key][m + "_" + k] = v
        capability[key] = {
            m: auc(s, target[subjects])
            for m, s, target in (
                ("Eff", x, values["Eff"]),
                ("Gen>0", x, values["Gen"] > 0),
                ("Loc=1", x, values["Loc"] == 1),
                ("Loc<0.5", -x, values["Loc"] < 0.5),
                ("Gen", x, values["Gen"]),
                ("Loc", x, values["Loc"]),
            )
        }
        if key == ev.REAL:
            continue
        for q in range(5):
            mask = depth == q if q else np.ones_like(depth, bool)
            label = f"{key} Q{q}" if q else key
            fidelity_table[label] = fidelity(
                x[:, mask], real[subjects][:, mask], h[subjects][:, mask]
            )

    swapped = matrix(lambda r: r["nl"]["proxy"][NL], other)
    swap = {"H": selection[NL]["H"] - h[idx, swapped.argmax(1)]}
    for k, v in ranks(swapped, real).items():
        swap[k] = fidelity_table[NL][k] - v

    times = {
        k: matrix(lambda r, k=k: r["nl"]["timing"][k])
        for k in ("base", "setup", "dual", "nl_forward")
    }
    base = times["base"][:, 0]
    forecast = times["setup"][:, 0] + times["dual"].sum(1)
    forward = times["nl_forward"].sum(1)
    timing = {
        "base": base,
        "forecast": forecast,
        "nl_forward": forward,
        "total_pre_edit": base + forecast + forward,
    }
    return {
        "selection": selection,
        "capability_auc": capability,
        "fidelity": fidelity_table,
        "seconds_per_request": {"timing": timing},
        "swap": {"paired": swap},
    }, picks


RULE = (
    "Advance only if both 95% lower bounds (LOSO rho vs R_real and its gain over "
    "FROS_Exact) exceed zero, selected macro H >= Strong-Fixed, and macro Loc "
    ">= R_real and > FROS_Exact. Only the primary panel decides."
)


def decision(table, tests):
    def positive(test):
        lower = test["ci95"][0]
        return lower is not None and lower > 0

    passed = {
        "residual_fidelity": all(positive(test) for test in tests.values()),
        "competitive_H": table[NL]["H"] >= table[FIXED]["H"],
        "locality": table[NL]["Loc"] >= table[ev.REAL]["Loc"]
        and table[NL]["Loc"] > table[ev.EXACT]["Loc"],
    }
    return {
        "rule": RULE,
        "passed": passed,
        "tests": tests,
        "verdict": "Advance F-ROS-NL"
        if all(passed.values())
        else "Fail and retire F-ROS",
    }


def report(cells, checks):
    stats, by_cell_picks = {}, {}
    for cell, label in CELLS.items():
        tag, e = cell
        other = EDITORS[1 - EDITORS.index(e)]
        stats[label], by_cell_picks[label] = cell_stats(
            cell, cells[cell], cells[tag, other]
        )
    groups = {
        "Macro": list(stats.values()),
        "excl_LA": [v for k, v in stats.items() if k != "LA"],
    }
    tables = {k: ev.summary(v) for k, v in groups.items()}
    table = tables["Macro"]["selection"]
    for name, row in table.items():
        row.update(
            {k: float(mean(v["selection"][name]["H"])) for k, v in stats.items()}
        )
        row["n"] = sum(len(v[name]["layer"]) for v in by_cell_picks.values())

    def vector(section, name, metric):
        return np.stack([s[section][name][metric] for s in stats.values()])

    comparisons = {}
    for metric in ("H", "Loc"):
        comparisons[metric] = {
            name: {
                ref: paired(
                    vector("selection", name, metric) - vector("selection", ref, metric)
                )
                for ref in (FIXED, ev.REAL, ev.EXACT)
                if ref != name
            }
            for name in table
        }
    rho = vector("fidelity", NL, "loso_rho")
    tests = {
        "loso_rho": paired(rho),
        "gain_over_linear": paired(rho - vector("fidelity", ev.EXACT, "loso_rho")),
    }
    swap = {
        k: {
            m: paired(np.stack([s["swap"]["paired"][m] for s in group]))
            for m in group[0]["swap"]["paired"]
        }
        for k, group in groups.items()
    }
    picks = {}
    for name in table:
        rows = [v[name] for v in by_cell_picks.values()]
        selected = np.concatenate([r["layer"] for r in rows])
        picks[name] = {
            "n": len(selected),
            "mean_layer": float(selected.mean()),
            "L0": int((selected == 0).sum()),
            "L4": int((selected == 4).sum()),
            "Q1": int(sum(r["Q1"].sum() for r in rows)),
            "L12+": int((selected >= 12).sum()),
            "Loc=0": int(sum(r["Loc=0"].sum() for r in rows)),
        }
    flat = [r for grid in cells.values() for group in grid for r in group]
    negative, rivals = token_stats(flat)
    bottlenecks = {}
    for name, rows in negative.items():
        pos, neg, rate = np.mean(rows, axis=0)
        bottlenecks[name] = {
            "n": len(rows),
            "positive_min": pos,
            "negative_min": neg,
            "negative_bottleneck": rate,
        }
    switching = {}
    for name, rows in rivals.items():
        n, switched, predicted, hits, switch_hits = np.sum(rows, axis=0).tolist()
        switching[name] = {
            "n": n,
            "switched": switched,
            "real_switch_rate": switched / n,
            "predicted_switch_rate": predicted / n,
            "hit": hits / n,
            "switch_hit": switch_hits / switched if switched else None,
        }
    pooled = {}
    depth = np.array(
        [1 + 4 * r["layer"] // PHASE7_MODELS[r["tag"]].depth for r in flat]
    )
    real = np.array([r["step4"][PRIMARY][ev.REAL] for r in flat])
    for key in (*LINEAR, NL):
        pred = np.array([(r["nl"] if key == NL else r)["proxy"][key] for r in flat])
        for q in range(1, 5):
            mask = depth == q
            pooled[f"{key} Q{q}"] = {
                "n": int(mask.sum()),
                **ev.errors(2 * (pred - real)[mask]),
                "sign_flip": float((np.sign(pred[mask]) != np.sign(real[mask])).mean()),
            }
    timing = {
        k: {m: float(mean(t)) for m, t in v["seconds_per_request"]["timing"].items()}
        for k, v in stats.items()
    }
    timing["Macro"] = tables["Macro"]["seconds_per_request"]["timing"]
    return ev.clean(
        {
            "primary": PRIMARY,
            "paired": len(flat),
            "instances": table[NL]["n"],
            "tables": tables,
            "comparisons": comparisons,
            "swap": swap,
            "picks": picks,
            "negative": bottlenecks,
            "rival_switching": switching,
            "timing": timing,
            "explicit_checks": checks,
            "pooled_errors": pooled,
            "decision": decision(table, tests),
        }
    )


def markdown(doc):
    macro = doc["tables"]["Macro"]
    verdict = doc["decision"]
    lines = [
        "# F-ROS-NL · frozen Pilot-20",
        "",
        (
            f"**{verdict['verdict']}** · {doc['instances']} instances, {doc['paired']} paired endpoints. "
            f"Primary panel {PRIMARY}. No new real edits."
        ),
        "",
        verdict["rule"],
        "",
        " · ".join(
            f"{k} {'pass' if v else 'fail'}" for k, v in verdict["passed"].items()
        ),
    ]

    def fmt(v):
        return "NA" if v is None else str(v) if isinstance(v, str) else f"{v:.6g}"

    def table(title, rows, cols=None):
        cols = cols or list(next(iter(rows.values())))
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "| Method | " + " | ".join(cols) + " |",
                "|---|" + "---:|" * len(cols),
            ]
        )
        for k, r in rows.items():
            lines.append(
                "| " + k + " | " + " | ".join(fmt(r.get(c)) for c in cols) + " |"
            )

    def interval(test):
        return {
            "estimate": test["estimate"],
            "low": test["ci95"][0],
            "high": test["ci95"][1],
            "p": test["p"],
        }

    table(
        "Primary fidelity tests", {k: interval(t) for k, t in verdict["tests"].items()}
    )
    table(
        "Head-to-head",
        macro["selection"],
        [
            "n",
            *METRICS,
            "H_raw_rho",
            "H_loso_rho",
            "H_raw_auc",
            "H_loso_auc",
            "Gen_loso_auc",
            "Loc_loso_auc",
            *CELLS.values(),
        ],
    )
    lines.extend(
        [
            "",
            (
                "FROS_Exact, FROS_FixedW0 and real_action are linear. R_real uses saved post-edit margins. "
                "J/L/Q denote GPT-J, Llama and Qwen3. R/A denote ROME and AlphaEdit. The six columns show H."
            ),
            "",
            (
                "Within each cell, average eligible requests, then average cells. LOSO subtracts other eligible "
                "subjects’ means at each layer from both variables. NA denotes undefined statistics. "
                "Unavailable confidence panels are omitted without replacement."
            ),
        ]
    )
    for metric, rows in doc["comparisons"].items():
        table(
            f"Paired Δ{metric} · method minus reference",
            {
                f"{name} − {ref}": interval(t)
                for name, refs in rows.items()
                for ref, t in refs.items()
            },
        )
    lines.append(
        "\nAll intervals use 10,000 subject-cluster bootstrap draws (seed 42). "
        "Two-sided sign flips share signs across cells (10,000 draws, seed 43)."
    )
    table(
        "Fidelity vs primary R_real",
        macro["fidelity"],
        [
            "raw_rho",
            "loso_rho",
            "loso_tau_b",
            "MAE",
            "bias",
            "P90",
            "P95",
            "sign_flip",
            "margin_regret",
            "H_regret",
        ],
    )
    lines.append(
        "\nErrors use unhalved minimum margins, forecast minus real. P90 and P95 average request "
        "absolute-error quantiles. Quartiles restrict rankings, errors and both regrets to the same "
        "physical depth range. Single-layer slices have undefined ranks."
    )
    table("Pooled endpoint errors by depth", doc["pooled_errors"])
    lines.append(
        "\nNL residuals include forecast action error and low-precision rounding."
    )
    table("Bottlenecks across eligible endpoints", doc["negative"])
    lines.append("\nMeans of per-endpoint minima. Ties count as negative bottlenecks.")
    table("Physical layer selections", doc["picks"])
    table("Capability detection AUC", macro["capability_auc"])
    lines.append(
        "\nLoc<0.5 uses the negated score. Gen and Loc use continuous outcomes."
    )
    table("Rival switching on primary tokens", doc["rival_switching"])
    lines.append(
        "\nHit compares against the real rival. Switch hit conditions on a real change from W0."
    )
    table(
        "ROME ↔ AlphaEdit · own minus swapped NL",
        {
            f"{g} {m}": interval(t)
            for g, rows in doc["swap"].items()
            for m, t in rows.items()
        },
    )
    table("Pre-edit seconds per request", doc["timing"])
    lines.append(
        "\nBase includes W0 screening once per request. Forecast includes dual extraction for all "
        "layers. NL forward includes full-vocabulary scoring. Loading, integrity checks and the "
        "dense comparison are excluded."
    )
    table("Guarded explicit forecast comparison", doc["explicit_checks"])
    lines.append(
        "\nOne seeded endpoint per model. BF16 rounds dense weights and injected outputs at different stages. "
        "The v9 replay check reports whether the maximum absolute token-margin difference is below "
        "one logit. It does not affect selection."
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=TAGS)
    mode.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.model:
        collect(args.model)
        return
    doc = report(*load())
    md = markdown(doc).encode()
    save(OUT / "report_fros_nl.json", doc)
    atomic_write(OUT / "report_fros_nl.md", lambda f: f.write(md))
    print(doc["decision"]["verdict"])


if __name__ == "__main__":
    main()
