"""Load complete frozen panels, join shard journals, and publish the three CPU studies."""

from collections import Counter
from pathlib import Path

import numpy as np

from ..assets import read_json
from ..phase4_utils import atomic_write, file_sha, save
from .config import DATA_DIR, PHASE7_MODELS, RESULTS_DIR
from .journal import merged
from .metrics_v7 import compute_empirical_h
from .studies import (
    LOCALIZERS,
    METRICS,
    correct_swaps,
    dependence,
    study1,
    study2,
    study3,
)

EDITORS = ("rome", "alphaedit")
FILES = ("study1_effectiveness", "study2_matching", "study3_signals")


def _load_scans(root, stem, cases, depth, split_hash):
    rows = merged(root, stem, ("case_id", "layer"))
    ident = read_json(root / (stem + ".identity.json"))
    if ident["splits_sha256"] != split_hash:
        raise ValueError(f"{stem} uses a different split")
    if set(rows) != {(r["id"], l) for r in cases for l in range(depth)}:
        raise ValueError(f"Incomplete or unexpected case/layer coverage in {stem}")
    arrays = {
        k: np.empty((len(cases), depth)) for k in (*METRICS, "nll_gain", "param_update_norm", "kl_global")
    }
    for i, case in enumerate(cases):
        for l in range(depth):
            row = rows[case["id"], l]
            if row["weight_restored"] is not True or row["relation_id"] != case["metadata"]["relation_id"]:
                raise ValueError(f"Invalid endpoint in {stem}")
            h = compute_empirical_h(*(row[k] for k in METRICS[:4]))
            if h != row["h_score"]:
                raise ValueError(f"Inconsistent endpoint H in {stem}")
            for k, a in arrays.items():
                a[i, l] = row[k]
    return arrays, ident


def _frame(root, tag, name, splits, depth, split_hash):
    cases = splits["empirical"]
    ids = [r["id"] for r in cases]
    cal, cid = _load_scans(
        root / "scans", f"{tag}_{name}_calibration", splits["calibration"], depth, split_hash
    )
    values, eid = _load_scans(root / "scans", f"{tag}_{name}_empirical", cases, depth, split_hash)
    if {k: v for k, v in cid.items() if k != "split"} != {k: v for k, v in eid.items() if k != "split"}:
        raise ValueError("Calibration and empirical run configurations differ")
    frame = dict(
        output_projection=PHASE7_MODELS[tag].output_projection,
        ids=ids,
        relations=np.array([r["metadata"]["relation_id"] for r in cases]),
        cal_h=cal["h_score"],
        values=values,
        picks={},
        scores={},
    )
    for method in (*LOCALIZERS, "lga"):
        stem = f"{tag}_empirical_{method}"
        directory = root / "locators"
        descriptor = read_json(directory / (stem + ".identity.json"))
        if descriptor["splits_sha256"] != split_hash or descriptor["model"] != eid["model"]:
            raise ValueError(f"{stem} split mismatch")
        rows = merged(directory, stem, ("case_id",))
        if set(rows) != {(i,) for i in ids}:
            raise ValueError(f"Incomplete locator panel for {stem}")
        ordered = [rows[i,] for i in ids]
        p = frame["picks"][method] = np.array([r["layer"] for r in ordered], dtype=int)
        if np.any((p < 0) | (p >= depth)):
            raise ValueError(f"Invalid layer in {stem}")
        if method in LOCALIZERS:
            scores = np.full((len(ids), depth), np.nan)
            ceiling = PHASE7_MODELS[tag].wilke_ceiling if method == "wilke" else depth
            for i, row in enumerate(ordered):
                layers = {int(l): v for l, v in row["scores"].items()}
                if (
                    set(layers) != set(range(ceiling))
                    or p[i] not in layers
                    or not np.isfinite(list(layers.values())).all()
                ):
                    raise ValueError(f"Invalid locator search space in {stem}")
                for l, v in layers.items():
                    scores[i, l] = v
            frame["scores"][method] = scores
        if method == "fidal":
            frame["fidal_all"] = [
                (r["metadata"]["eq4_picks"]["all@1"], r["metadata"]["selected_modules"]["all@1"])
                for r in ordered
            ]
    directory = root / "short_probes"
    stem = f"short_probe_{tag}_{name}"
    if (directory / (stem + ".identity.json")).exists():
        ident = read_json(directory / (stem + ".identity.json"))
        if ident["probe_steps"] != 7 or ident["splits_sha256"] != split_hash:
            raise ValueError(f"Invalid fixed probe for {stem}")
        for key in ("model", "cov_sha256", "config_json_sha256"):
            if ident[key] != eid[key]:
                raise ValueError(f"{stem} differs from full scan in {key}")
        probes = merged(directory, stem, ("case_id", "layer"))
        first = {}
        for case in cases:
            first.setdefault(case["metadata"]["relation_id"], case["id"])
        if set(probes) != {(i, l) for i in first.values() for l in range(depth)}:
            raise ValueError(f"Incomplete frozen probe panel for {stem}")
        frame["probe"] = {
            k: np.full_like(values["loc"], np.nan) for k in ("short_nll_gain", "short_kl_global")
        }
        for (case, l), row in probes.items():
            if not row["weight_restored"]:
                raise ValueError(f"Unrestored probe {stem}")
            for k, a in frame["probe"].items():
                a[ids.index(case), l] = row[k]
    return frame


def _native(value):
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_native(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _fmt(v):
    return "undefined" if v is None else f"{v:.3f}"


def _estimate(row):
    ci = row["ci95"]
    bounds = f" [{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else ""
    return f"{_fmt(row['mean'])}{bounds} (n={row['n']})"


def _reports(root, reports, draws):
    master = [
        "# Phase 7 empirical study",
        "",
        f"Subject bootstrap and randomization draws: {draws}. Seed 42.",
        "",
    ]
    for index, (name, report) in enumerate(zip(FILES, reports, strict=True), 1):
        save(root / (name + ".json"), report)
        lines = [f"# Study {index}", ""]
        for panel, r in report["panels"].items():
            lines += [f"## {panel}", ""]
            if index == 1:
                lines += [
                    "| Policy | Eff | Gen | Loc | KR | H | Oracle regret |",
                    "|---|---|---|---|---|---|---|",
                ]
                for method, entry in r["policies"].items():
                    cells = [_estimate(entry["metrics"][k]) for k in METRICS]
                    lines.append(
                        "| " + " | ".join([method, *cells, _estimate(entry["regret"]["total"])]) + " |"
                    )
                lines += [
                    "",
                    "| Policy | Baseline | Paired H difference (95% CI) | Holm p |",
                    "|---|---|---|---:|",
                ]
                for method, entry in r["policies"].items():
                    for baseline, tests in entry["comparisons"].items():
                        test = tests["h_score"]
                        lines.append(
                            f"| {method} | {baseline} | {_estimate(test)} | {_fmt(test['p_holm'])} |"
                        )
                regret = r["policies"]["wilke"]["regret"]
                lines += [
                    "",
                    f"WilKE search-space regret {_estimate(regret['search_space'])}. Ranking regret {_estimate(regret['ranking'])}.",
                    f"FiDAL layer agreement {_fmt(r['fidal']['layer_agreement'])} over {r['fidal']['n']} requests.",
                ]
                master.append(
                    f"- {panel} request-Oracle H {_estimate(r['policies']['oracle']['metrics']['h_score'])}."
                )
            elif index == 2:
                for level, entry in r["headroom"].items():
                    lines.append(
                        f"- {level} Oracle H {_estimate(entry['h_score'])}, Loc {_estimate(entry['loc'])}."
                    )
                for pair, differences in r["paired_differences"].items():
                    lines.append(
                        f"- {pair} paired H difference {_estimate(differences['h_score'])}, "
                        f"Loc difference {_estimate(differences['loc'])}."
                    )
                lines += [
                    "",
                    "| Swap | Locator | Metric | Match advantage | CI | Holm p (18) | Valid donor pairs |",
                    "|---|---|---|---:|---|---:|---:|",
                ]
                for mode, methods in r["swaps"].items():
                    for method, entries in methods.items():
                        for k in ("h_score", "loc"):
                            t = entries[k]
                            lines.append(
                                f"| {mode} | {method} | {k} | {_fmt(t['delta_match'])} | {t['ci95']} | "
                                f"{_fmt(t['p_holm_family'])} | {t['valid_swaps']} |"
                            )
            else:
                for method, metrics in r["raw"].items():
                    lines.append(
                        f"- {method} vs H, raw {_estimate(metrics['h_score'])}, "
                        f"residualized {_estimate(r['residualized'][method]['h_score'])}."
                    )
                for group, metrics in r["gain"].items():
                    failure = metrics["successful_high_damage"]
                    joint = r["drift"][group]["low_kl_high_local_damage"]["absolute_0.5"]["joint"]
                    lines.append(
                        f"- {group} endpoints, gain vs Loc {_estimate(metrics['loc']['within'])}. "
                        f"Successful high damage {failure['count']}/{failure['n']}. "
                        f"Low KL and local damage ≥0.5: {joint['count']}/{joint['n']}."
                    )
                    drift = r["drift"][group]["kl_global"]
                    lines.append(
                        f"- {group} global KL AUROC for high local damage {_estimate(drift['loc']['auc'])}, "
                        f"for high MMLU damage {_estimate(drift['kr']['auc'])}."
                    )
                if "short_probe" in r:
                    for signal, values in r["short_probe"].items():
                        lines.append(f"- Seven-step {signal} vs full-edit H {_estimate(values['h_score'])}.")
            lines.append("")
        if index == 3:
            for tag, d in report["editor_dependence"].items():
                lines += [f"## {tag} cross-editor transfer", ""]
                h = d["profiles"]["h_score"]
                lines.append(
                    f"H profile Spearman ρ within requests {_estimate(h['within'])}, "
                    f"across layer means {_fmt(h['layer_mean_rho'])}. "
                    f"Exact optimal-layer agreement {_fmt(h['agreement']['0']['rate'])}."
                )
                lines.append("")
                for direction, by_level in d["transfer"].items():
                    lines.append(
                        f"- {direction} transfer loss, request Oracle {_estimate(by_level['request'])}, "
                        f"model Oracle {_estimate(by_level['model'])}, Strong-Fixed {_estimate(by_level['strong_fixed'])}."
                    )
                lines.append("")
        for filename in (name + ".md", f"study{index}_summary.md"):
            atomic_write(root / filename, lambda stream: stream.write("\n".join(lines).encode()))
        master += ["", f"[Study {index} details]({name}.md)", ""]
    atomic_write(root / "master_summary.md", lambda f: f.write("\n".join(master).encode()))


def analyze(root=RESULTS_DIR, split_path=DATA_DIR / "splits.json", *, draws=10000):
    from .plotting import figures

    root = Path(root)
    splits = read_json(split_path)
    relation_counts = Counter(r["metadata"]["relation_id"] for r in splits["empirical"])
    if len(relation_counts) != 10 or set(relation_counts.values()) != {5} or len(splits["calibration"]) != 20:
        raise ValueError("Study analysis requires the full 20-case calibration and 10-by-5 empirical panels")
    digest = file_sha(split_path)
    panels = [{}, {}, {}]
    cross = {}
    for tag, spec in PHASE7_MODELS.items():
        aligned = []
        for editor in EDITORS:
            frame = _frame(root, tag, editor, splits, spec.depth, digest)
            aligned.append(frame)
            for out, func in zip(panels, (study1, study2, study3), strict=True):
                out[f"{tag}/{editor}"] = func(frame, draws)
        cross[tag] = dependence(*aligned, draws)
    correct_swaps(panels[1])
    reports = [dict(seed=42, draws=draws, panels=p) for p in panels]
    reports[0]["holm_family"] = "Policies versus each baseline within model, editor and metric; two-sided."
    reports[1]["permutation_test"] = (
        "Upper-tail matched performance; fixed histogram within each swap stratum."
    )
    reports[0]["oracle_ties"] = "Choose the lowest layer index among finite maximizing H values."
    reports[1]["donor_support"] = "Complete donor support per recipient and stratum; exclude self as donor."
    reports[2]["gain_cutoff"] = "Median target NLL gain in each model-editor endpoint subset."
    reports[2]["editor_dependence"] = cross
    reports = _native(reports)
    _reports(root, reports, draws)
    figures(root / "figures", list(PHASE7_MODELS), reports)
    return reports
