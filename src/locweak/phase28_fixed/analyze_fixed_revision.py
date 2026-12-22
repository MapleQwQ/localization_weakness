"""CPU-only, request-paired reanalysis from the archived scans and locator choices."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from ..empirical.analysis import _load_scans
from ..empirical.config import PHASE7_MODELS
from ..empirical.journal import merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..empirical.statistics import conditional_swap, holm, paired_test
from ..empirical.studies import METRICS
from ..locators.lga_loc import select_lga_layer
from ..phase4_utils import atomic_write, file_sha, norm_text, save
from ..phase16_eval.run_endpoints import deterministic_random_layer as random16
from ..phase16_eval.stats import holm_bonferroni, stratified_paired_inference
from ..phase21_oprank.run_m1_m2_endpoints import deterministic_random_layer as random21
from ..phase21_oprank.run_m1_m2_locators import load_dataset_payload
from .common import (
    CONFIRM,
    CONTROLS,
    DATASETS,
    DYNAMIC,
    EDITORS,
    FIXED_LAYERS,
    FROZEN_OPRANK_SHA256,
    MODELS,
    P16,
    P21,
    P28_OUT_DIR,
    PRIMARY,
    ROOT,
    STATIC,
    UNFILTERED_LGA_CF_LAYERS,
    WIKICF_LGA,
    Endpoints,
    Record,
    family,
    load_merged_primary_endpoints,
    opposite,
    read,
    read_replay,
    rows,
    verify_frozen_oprank_hash,
)

EMP = ROOT / "results/phase7_empirical"
LABELS = ("Eff", "Gen", "Loc", "KR", "H")
FIDAL = "FiDAL-down@1"
PUBLISHED = ("LGA", "CT", FIDAL, "WilKE")
FOCAL = (STATIC, DYNAMIC)
BASES = ("Random", "Fixed", *PUBLISHED, "ROS")
METHODS = (*BASES, "FiDAL-all@1", *FOCAL)
LOCATORS = {"CT": "ct", "WilKE": "wilke", FIDAL: "fidal", "LGA": "lga"}
COLUMNS = {
    "CF-150": ("cf_sealed",),
    "WikiCF": ("wiki_cf",),
    "WikiRec": ("wiki_recent",),
    "ZsRE": ("zsre",),
    "KE Avg.": ("wiki_cf", "wiki_recent", "zsre"),
    "CF-Conf": ("cf_confirm",),
    "ZsRE-Conf": ("zsre_confirm",),
}
REGIMES = ("CF-150", "KE Avg.", "CF-Conf", "ZsRE-Conf")
TEN = ("CF-150", "CF-Conf", "ZsRE", "ZsRE-Conf")
BANDS = ("Early", "Middle", "Late")
DRAWS = 10000


def metrics(a: np.ndarray) -> Record:
    flat = a.reshape(-1, 5)
    if not len(flat) or not np.isfinite(flat).all():
        raise ValueError("Incomplete metric panel")
    return dict(zip(LABELS, flat.mean(axis=0).tolist()), **{"H=0%": float(100 * np.mean(flat[:, 4] == 0))})


def empirical_family(
    outcomes: dict[str, np.ndarray], baseline: np.ndarray, metric: int = 4, exclude: str = "Fixed"
) -> Record:
    tests = {
        name: paired_test(v[:, metric] - baseline[:, metric], DRAWS)
        for name, v in outcomes.items()
        if name != exclude
    }
    holm(list(tests.values()), "p_holm")
    return tests


def counts(tests: list[Record]) -> Record:
    return {
        "n": len(tests),
        "positive": sum(t["mean"] > 0 for t in tests),
        "wins": sum(t["mean"] > 0 and t["p_holm"] < 0.05 for t in tests),
        "deficits": sum(t["mean"] < 0 and t["p_holm"] < 0.05 for t in tests),
    }


def lga_layers(tag: str) -> dict[str, int]:
    profiles = np.asarray([r["scores"] for r in rows(EMP / f"locators/{tag}_golden_calibration.jsonl")])
    if profiles.shape != (20, PHASE7_MODELS[tag].depth):
        raise ValueError("Invalid LGA panel")
    q1, q3 = np.percentile(profiles, [25, 75], axis=0)
    keep = (profiles >= 2 * q1 - q3) & (profiles <= 2 * q3 - q1)
    within = np.nanmean(np.where(keep, profiles, np.nan), axis=0)
    unfiltered = int(profiles.mean(0).argmax())
    if unfiltered != UNFILTERED_LGA_CF_LAYERS[tag]:
        raise AssertionError("Unexpected unfiltered LGA layer")
    return {
        "LGA": select_lga_layer(profiles),
        "LGA unfiltered": unfiltered,
        "LGA within-layer": int(within.argmax()),
    }


def reconstruct_wilke(tag: str, norms: np.ndarray) -> np.ndarray:
    # Phase 11 serialized W0 Frobenius norms. Only this request-independent field is used.
    ceiling = PHASE7_MODELS[tag].wilke_ceiling
    first = next(rows(ROOT / f"results/phase11_method_v3/pilot20/{tag}_rome.jsonl"))
    weights = np.array([first["layers"][str(i)]["weight_norm"] for i in range(ceiling)])
    if first["model"] != tag or not np.isfinite(weights).all() or min(weights) <= 0:
        raise ValueError(f"Invalid projection norms for {tag}")
    return (norms[:, :ceiling] / weights).argmin(1)


def donor_gain(matrix: np.ndarray, groups: np.ndarray) -> tuple[float, int]:
    """Rows are recipients, columns donors. Same-layer choices remain eligible."""
    total, n, pairs = 0.0, 0, 0
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        if len(ix) < 2:
            continue
        block = matrix[np.ix_(ix, ix)]
        total += (np.diag(block)[:, None] - block).sum() / (len(ix) - 1)
        pairs += len(ix) * (len(ix) - 1)
        n += len(ix)
    return float(total / n), pairs


def empirical_swaps(a: np.ndarray, picks: dict[str, np.ndarray], rel: np.ndarray, saved: Record) -> Record:
    out: Record = {}
    for name in ("CT", "WilKE", FIDAL):
        choice = picks[name]
        donor = a[:, choice, 4]
        actual, random, expected = (
            float(donor.trace() / len(rel)),
            float(a[:, :, 4].mean()),
            float(donor.mean()),
        )
        result: Record = {
            "ordinary_including_self": {
                "total": actual - random,
                "preference": expected - random,
                "matching": actual - expected,
            }
        }
        for mode, groups in (("global", np.zeros(len(rel))), ("within_relation", rel)):
            result[mode] = {}
            for col, key in ((4, "h_score"), (2, "loc")):
                gain, n = donor_gain(a[:, choice, col], groups)
                ref = saved[mode][LOCATORS[name]][key]
                test = conditional_swap(a[:, :, col], choice, groups, DRAWS)
                if (
                    abs(gain - ref["delta_match"]) > 1e-12
                    or n != ref["valid_swaps"]
                    or ref["n"] != len(rel)
                    or test["p"] != ref["p"]
                    or not np.allclose(test["ci95"], ref["ci95"], rtol=0, atol=1e-12)
                ):
                    raise AssertionError(f"Donor parity failed {mode}/{name}/{key}")
                result[mode][LABELS[col]] = {
                    "delta": gain,
                    "ordered_pairs": n,
                    "ci95": test["ci95"],
                    "p": test["p"],
                    "p_holm": ref["p_holm_family"],
                }
        out[name] = result
    return out


def summarize_swaps(panels: Record) -> Record:
    all_rows = [v for p in panels.values() for v in p.values()]
    out: Record = {
        "panels": panels,
        "macro_ordinary_including_self": {
            k: float(np.mean([r["ordinary_including_self"][k] for r in all_rows]))
            for k in ("total", "preference", "matching")
        },
    }
    for mode in ("global", "within_relation"):
        out[mode] = {}
        for metric in ("H", "Loc"):
            tests = [r[mode][metric] for r in all_rows]
            archived = [t["p_holm"] for t in tests]
            holm(tests, "p_holm")
            if archived != [t["p_holm"] for t in tests]:
                raise AssertionError(f"Swap Holm mismatch {mode}/{metric}")
            out[mode][metric] = {
                "n": len(tests),
                "positive": sum(t["delta"] > 0 for t in tests),
                "significant_positive": sum(t["delta"] > 0 and t["p_holm"] < 0.05 for t in tests),
                "mean_gain": float(np.mean([t["delta"] for t in tests])),
            }
    return out


def examples(cases: list[Record], h: np.ndarray, picks: dict[str, np.ndarray]) -> Record:
    ix = [[r["id"] for r in cases].index(cid) for cid in ("7005", "10443")]
    return {
        name: [
            {
                "case_id": cases[i]["id"],
                "prompt": cases[i]["prompt"],
                "target": cases[i]["target"],
                "original": cases[i]["original_target"],
                "relation": cases[i]["metadata"]["relation_id"],
                "layer": int(picks[name][i]),
                "H": float(h[i, picks[name][i]]),
                "swapped_layer": int(picks[name][j]),
                "swapped_H": float(h[i, picks[name][j]]),
            }
            for i, j in (ix, ix[::-1])
        ]
        for name in ("CT", "WilKE")
    }


def band_analysis(profiles: dict[str, dict[str, np.ndarray]], rel: np.ndarray, thirds: bool) -> Record:
    out: Record = {}
    family_tests = []
    for tag, by_ed in profiles.items():
        depth = by_ed["rome"].shape[1]
        layers = np.arange(depth)
        bands = (
            np.split(layers, [round(depth / 3), round(2 * depth / 3)])
            if thirds
            else np.split(layers, [depth // 4, 3 * depth // 4])
        )
        means = {ed: np.stack([h[:, ix].mean(1) for ix in bands]) for ed, h in by_ed.items()}
        tests: Record = {}
        for i, j in combinations(range(3), 2):
            r, a = means["rome"], means["alphaedit"]
            delta = (r[i] - r[j]) - (a[i] - a[j])
            stat = paired_test(delta, DRAWS)
            family_tests.append(stat)
            if not thirds and tag == "llama3.1" and (i, j) == (0, 1):
                grouped = np.array([delta[rel == g].mean() for g in np.unique(rel)])
                signs = np.array(list(product((-1, 1), repeat=len(grouped))))
                stat["relation_exact_p"] = float(np.mean(abs(signs @ grouped) >= abs(grouped.sum()) - 1e-12))
                stat["relation_groups"] = len(grouped)
            tests[f"{BANDS[i]}-{BANDS[j]}"] = stat
        out[tag] = {
            "layers": {k: b.tolist() for k, b in zip(BANDS, bands)},
            "means": {ed: dict(zip(BANDS, v.mean(1).tolist())) for ed, v in means.items()},
            "interactions": tests,
        }
    holm(family_tests, "p_holm")
    return out


def relation_transfer(by_ed: dict[str, np.ndarray], rel: np.ndarray) -> Record:
    out: Record = {}
    for ed, h in by_ed.items():
        folds: Record = {}
        for g in np.unique(rel):
            held = rel == g
            own, other = [int(by_ed[e][~held].mean(0).argmax()) for e in (ed, opposite(ed))]
            folds[str(g)] = {
                "own_layer": own,
                "transferred_layer": other,
                "own": float(h[held, own].mean()),
                "transferred": float(h[held, other].mean()),
            }
        out[ed] = dict(
            folds=folds, **{k: float(np.mean([v[k] for v in folds.values()])) for k in ("own", "transferred")}
        )
    return out


def empirical() -> Record:
    path = ROOT / "data/phase7_empirical/splits.json"
    cases = read(path)["empirical"]
    ids = [c["id"] for c in cases]
    rel = np.array([c["metadata"]["relation_id"] for c in cases])
    shards = list((EMP / "scans").glob("*_empirical_shard*.jsonl"))
    if len(set(ids)) != 50 or sorted(Counter(rel).values()) != [5] * 10 or len(shards) != 16:
        raise ValueError("Unexpected Empirical-50 split or shards")
    unique = set()
    for shard in shards:
        for row in rows(shard):
            key = row["model"], row["editor"], row["case_id"], row["layer"]
            if key in unique or not shard.name.startswith(f"{key[0]}_{key[1]}_empirical_"):
                raise ValueError(f"Duplicate or misplaced edit {key}")
            unique.add(key)
    if len(unique) != 9600:
        raise ValueError("Expected 9,600 unique empirical edits")
    reference = read(EMP / "study2_matching.json")["panels"]
    panels: Record = {}
    swaps: Record = {}
    profiles: dict[str, dict[str, np.ndarray]] = {}
    fixed, low = [], []
    checks: dict[str, list[Record]] = defaultdict(list)
    illustrative: Record = {}
    for tag, spec in PHASE7_MODELS.items():
        picks: dict[str, np.ndarray] = {}
        for name, stem in LOCATORS.items():
            records = merged(EMP / "locators", f"{tag}_empirical_{stem}", ("case_id",))
            picks[name] = np.array([records[cid,]["layer"] for cid in ids])
            if len(records) != 50 or min(picks[name]) < 0 or max(picks[name]) >= spec.depth:
                raise ValueError(f"Invalid locator {tag}/{name}")
        lga = lga_layers(tag)
        if not np.all(picks["LGA"] == lga["LGA"]):
            raise AssertionError("LGA parity failure")
        profiles[tag] = {}
        for ed in EDITORS:
            key = f"{tag}/{ed}"
            values, ident = _load_scans(
                EMP / "scans", f"{tag}_{ed}_empirical", cases, spec.depth, file_sha(path)
            )
            if any(not np.isfinite(v).all() for v in values.values()):
                raise ValueError(f"Nonfinite scan {key}")
            a = np.stack([values[k] for k in METRICS], axis=-1)
            h = profiles[tag][ed] = a[:, :, 4]
            if ed == "rome":
                hp = ident["hyperparameters"]
                if hp["v_num_grad_steps"] != 25 or hp["v_weight_decay"] != (
                    0.5 if tag == MODELS[0] else 0.001
                ):
                    raise ValueError(f"Unexpected ROME protocol {tag}")
                reconstructed = reconstruct_wilke(tag, values["param_update_norm"])
                if tag == MODELS[0]:
                    illustrative = examples(cases, h, picks)
            low.append(np.stack([values[k].ravel() for k in ("eff", "kl_global", "loc")]))
            idx = np.arange(len(ids))
            layer = FIXED_LAYERS[tag, ed]
            outcomes = {
                "Random": a.mean(1),
                "Fixed": a[:, layer],
                **{k: a[idx, v] for k, v in picks.items()},
                "Oracle": a[idx, h.argmax(1)],
            }
            fixed.append(outcomes["Fixed"])
            vs_random = empirical_family(outcomes, outcomes["Random"], exclude="Random")
            checks["Random"].extend(vs_random[m] for m in PUBLISHED)
            variants = {"Fixed": outcomes["Fixed"], "Uniform L5": a[:, 5], "Uniform L6": a[:, 6]}
            sensitivity: Record = {}
            for variant, base in variants.items():
                tests = empirical_family(outcomes, base)
                checks[variant].extend(tests[m] for m in PUBLISHED)
                sensitivity[variant] = {
                    "metrics": metrics(base),
                    "comparisons": tests,
                    "minus_fixed": paired_test(base[:, 4] - outcomes["Fixed"][:, 4], DRAWS),
                }
            alternatives: Record = {}
            for name, p in {
                "WilKE": reconstructed,
                **{k: np.full(len(ids), v) for k, v in lga.items() if k != "LGA"},
            }.items():
                method = name.split()[0]
                alt = a[idx, p]
                tests = empirical_family({**outcomes, method: alt}, outcomes["Fixed"])
                checks[name].extend(tests[m] for m in PUBLISHED)
                alternatives[name] = {
                    "metrics": metrics(alt),
                    "changed": int(np.sum(p != picks[method])),
                    "picks": p.tolist(),
                    "vs_fixed": tests[method],
                    "replacement_family": tests,
                }
            panels[key] = {
                "fixed_layer": layer,
                "means": {k: metrics(v) for k, v in outcomes.items()},
                "vs_random": vs_random,
                "submetrics_vs_fixed": {
                    label: empirical_family(outcomes, outcomes["Fixed"], metric=i)
                    for i, label in enumerate(LABELS[:4])
                },
                "presets": sensitivity,
                "alternatives": alternatives,
            }
            swaps[key] = empirical_swaps(a, picks, rel, reference[key]["swaps"])
    f = np.concatenate(fixed)
    eff, kl, loc = np.concatenate(low, axis=1)
    mask = (eff == 1) & (kl <= 0.02)
    rho = {
        tag: {
            label: float(spearmanr(*(by_ed[e].mean(0)[start:] for e in EDITORS)).statistic)
            for label, start in (("all", 0), ("excluding_L0_L3", 4))
        }
        for tag, by_ed in profiles.items()
    }
    return {
        "audit": {
            "n": 50,
            "shards": len(shards),
            "unique_edits": len(unique),
            "missing": 0,
            "unrestored": 0,
            "nonfinite": 0,
        },
        "finding1": {
            "panels": panels,
            "localizer_counts": {k: counts(v) for k, v in checks.items()},
            "wilke_reconstruction": "ROME scan update norm divided by Phase 11 W0 projection norm. 25 steps, decay 0.5 GPT-J and 0.001 Llama/Qwen.",
        },
        "finding2": dict(**summarize_swaps(swaps), illustrative_post_hoc=illustrative),
        "finding3": {
            "quarters": band_analysis(profiles, rel, False),
            "thirds": band_analysis(profiles, rel, True),
            "spearman": rho,
            "leave_one_relation_out": {k: relation_transfer(v, rel) for k, v in profiles.items()},
        },
        "fixed_endpoints": dict(
            n=len(f),
            **metrics(f),
            zero_H=int(sum(f[:, 4] == 0)),
            zero_among_zero_H={
                k: int(sum((f[:, 4] == 0) & (f[:, i] == 0))) for i, k in enumerate(LABELS[:4])
            },
        ),
        "low_KL": {
            "efficacious": int(sum(eff == 1)),
            "cutoff": 0.02,
            "low": int(sum(mask)),
            "loc_le_half": int(sum(mask & (loc <= 0.5))),
            "loc_le_point7": int(sum(mask & (loc <= 0.7))),
            "loc_zero": int(sum(mask & (loc == 0))),
        },
    }


# Each evaluation cube is [request, model-editor cell, metric]. The final three
# cells are kept separate for the r-ROME replacement analysis.
CELLS = tuple(product(MODELS, EDITORS)) + tuple((m, "r_rome") for m in MODELS)
MAIN = list(range(6))
REPLACEMENT = [i for i, (_, ed) in enumerate(CELLS) if ed != "rome"]
PRESETS = ("Fixed", "Uniform L5", "Uniform L6")
LGA_ALT = "LGA unfiltered"
DYNAMIC_KEYS = dict(
    zip(
        CONTROLS,
        (
            "OpRank-TransferOnly",
            "OpRank-SpilloverOnly",
            "OpRank-Swapped-Raw",
            "OpRank-Swapped-Unit",
            "OpRank-PlainKey-Unit",
        ),
    )
)
SHARED = ("SharedROME", "SharedAE")
Keys = list[tuple[str, str]]
Cubes = dict[str, np.ndarray]


@dataclass
class Panel:
    keys: Keys
    subjects: list[str]
    values: Cubes
    banks: Cubes
    donors: dict[str, np.ndarray]
    cache_size: int


def index_locators(paths: list[Path], ids: list[str]) -> dict[str, Record]:
    found: dict[str, Record] = {}
    for path in paths:
        for row in rows(path):
            cid = str(row["case_id"])
            if cid in found and row != found[cid]:
                raise ValueError(f"Duplicate locator record {path}/{cid}")
            found[cid] = row
    if sorted(found) != ids:
        raise ValueError(f"Locator case IDs do not match {paths}")
    return found


def external(ds: str, tag: str, ids: list[str]) -> dict[str, Record]:
    if ds in PRIMARY:
        directory = P16 / "locators"
        patterns = [f"ext_{stem}_{ds}_{tag}_s*.jsonl" for stem in ("ct_fidal", "wilke")]
    else:
        directory = P21 / "locators"
        patterns = [f"ext_{ds}_{tag}_{stem}_s*.jsonl" for stem in ("ct", "fidal", "wilke")]
    records: dict[str, Record] = {cid: {} for cid in ids}
    for pattern in patterns:
        for cid, r in index_locators(sorted(directory.glob(pattern)), ids).items():
            records[cid].update({k: r[k] for k in ("CT", FIDAL, "FiDAL-all@1", "WilKE") if k in r})
    return records


def control_name(method: str, suffix: str) -> str:
    return ("Static-" if method == STATIC else "Dynamic-") + suffix


def plans_for_case(
    ds: str, tag: str, ed: str, cid: str, ext: Record, op: Record, ros: Record, lga: int, replay: Record
) -> dict[str, int]:
    p = op[ed]["picks"]
    random_layer = random16 if ds in PRIMARY else random21
    plan = {
        **ext,
        "Fixed": FIXED_LAYERS[tag, ed],
        "Random": random_layer(ds, tag, ed, cid, PHASE7_MODELS[tag].depth),
        "LGA": lga,
        "ROS": ros[ed]["picks"]["ROS-Unit-AllL"],
        STATIC: p[STATIC],
        DYNAMIC: p["OpRank-AllL"],
    }
    if ed == "r_rome":
        return plan
    plan.update({"Uniform L5": 5, "Uniform L6": 6})
    if family(ds) == "cf_sealed":
        plan[LGA_ALT] = UNFILTERED_LGA_CF_LAYERS[tag]
    if p["OpRank-Swapped-Raw"] != op[opposite(ed)]["picks"]["OpRank-AllL"]:
        raise ValueError(f"Raw dual swap mismatch {ds}/{tag}/{ed}/{cid}")
    for name, key in DYNAMIC_KEYS.items():
        plan[control_name(DYNAMIC, name)] = p[key]
    for method, key in ((STATIC, STATIC), (DYNAMIC, "OpRank-AllL")):
        for suffix, source in zip(SHARED, EDITORS):
            plan[control_name(method, suffix)] = op[source]["picks"][key]
        plan[control_name(method, "SwappedRaw")] = op[opposite(ed)]["picks"][key]
    # Shared/raw policies are algebraically recoverable even before replay.
    if replay:
        for suffix in (*CONTROLS, *SHARED):
            name = control_name(STATIC, suffix)
            layer = replay[ed][name]["selected_layer"]
            if name in plan and layer != plan[name]:
                raise AssertionError(f"Replay mismatch {name}")
            plan[name] = layer
    return plan


def endpoint_values(cache: Endpoints) -> dict[tuple[str, int], tuple[float, ...]]:
    result = {}
    for key, r in cache.items():
        values = tuple(float(r[k]) for k in METRICS)
        h = compute_empirical_h(*values[:4])
        if h is None or abs(values[4] - h) > 1e-6 or r.get("weight_restored", True) is not True:
            raise ValueError(f"Invalid endpoint {key}")
        result[key] = values
    return result


def load_panel(ds: str, multibank: Record, controls: Record, replay: Record) -> Panel:
    test = load_dataset_payload(ds)["test"]
    records = {str(r["case_id"]): r for r in test}
    ids = sorted(records)
    n = len(ids)
    if n != len(test) or n != (200 if ds in CONFIRM else 150 if ds == "cf_sealed" else 100):
        raise ValueError(f"Unexpected request coverage {ds}")
    groups: dict[str, list[int]] = defaultdict(list)
    for i, cid in enumerate(ids):
        groups[str(records[cid]["relation_id"]) if family(ds) == "cf_sealed" else ds].append(i)
    donors = {g: np.zeros((len(ix), len(ix))) for g, ix in groups.items() if len(ix) > 1}
    optional = [control_name(m, s) for m in FOCAL for s in (*CONTROLS, *SHARED)]
    values = {k: np.full((n, len(CELLS), 5), np.nan) for k in (*METHODS, *PRESETS[1:], LGA_ALT, *optional)}
    fam = "cf" if family(ds) == "cf_sealed" else "zsre"
    banks = {m: np.empty((10, n, 6, 5)) for m in FOCAL} if ds in ("cf_sealed", "zsre", *CONFIRM) else {}
    cache_size = 0
    for tag in MODELS:
        ext = external(ds, tag, ids)
        op = index_locators([P21 / f"locators/oprank_{ds}_{tag}.jsonl"], ids)
        ros = index_locators([P16 / f"locators/ros_{ds}_{tag}.jsonl"], ids) if ds in PRIMARY else op
        lga = read(P16 / f"cal/lga_and_bank_{tag}.json")["datasets"][family(ds)]["lga_layer"]
        ref = read(P21 / f"locators/oprank_static_{tag}.json")[family(ds)]
        for ed in (*EDITORS, "r_rome"):
            cell = CELLS.index((tag, ed))
            ep = endpoint_values(load_merged_primary_endpoints(ds, tag, ed))
            if ed in EDITORS:
                cache_size += len(ep)
            chosen = []
            for i, cid in enumerate(ids):
                plan = plans_for_case(
                    ds,
                    tag,
                    ed,
                    cid,
                    ext[cid],
                    op[cid]["editors"],
                    ros[cid]["editors"],
                    lga,
                    replay[tag].get(family(ds), {}),
                )
                if plan[STATIC] != ref[ed]["oprank_static_layer"]:
                    raise AssertionError(f"Static family mismatch {ds}/{tag}/{ed}")
                for name, layer in plan.items():
                    if (cid, layer) in ep:
                        values[name][i, cell] = ep[cid, layer]
                    elif name in METHODS or name.startswith("Dynamic-"):
                        raise ValueError(f"Missing required {name} endpoint {ds}/{tag}/{ed}/{cid}/{layer}")
                chosen.append(plan[DYNAMIC])
            if ed == "r_rome":
                continue
            for g, matrix in donors.items():
                ix = groups[g]
                matrix += np.array([[ep[ids[i], chosen[j]][4] for j in ix] for i in ix]) / 6
            if banks:
                static = multibank[tag][fam]
                if static["bank_00_orig"]["editors"][ed]["selected_layer"] != ref[ed]["oprank_static_layer"]:
                    raise AssertionError("Original bank parity failure")
                for b in range(10):
                    key = f"bank_{b + 1:02d}"
                    layer = static[key]["editors"][ed]["selected_layer"]
                    dynamic = controls[tag]["datasets"][ds]["same_bank_alll"][ed][key]
                    if sorted(dynamic) != ids:
                        raise ValueError(f"Bank alignment failure {ds}/{tag}/{ed}/{key}")
                    for i, cid in enumerate(ids):
                        banks[STATIC][b, i, cell] = ep[cid, layer]
                        banks[DYNAMIC][b, i, cell] = ep[cid, dynamic[cid]]
    return Panel(
        [(ds, cid) for cid in ids],
        [norm_text(records[c]["subject"]) for c in ids],
        values,
        banks,
        donors,
        cache_size,
    )


def load_panels() -> dict[str, Panel]:
    multibank = {m: read(P21 / f"multibank/static_banks_{m}.json") for m in MODELS}
    controls = {m: read(P21 / f"controls/targeted_controls_{m}.json") for m in MODELS}
    digest = file_sha(ROOT / "data/phase21_oprank/multibank_manifest.json")
    if any(d["manifest_sha256"] != digest for d in (*multibank.values(), *controls.values())):
        raise AssertionError("Mismatched bank manifests")
    replay = {m: read_replay(m) for m in MODELS}
    return {ds: load_panel(ds, multibank, controls, replay) for ds in DATASETS}


def infer(keys: Keys, a: np.ndarray, b: np.ndarray, seed: int = 2027) -> Record:
    if a.shape != b.shape or a.shape != (len(keys),) or not np.isfinite([a, b]).all():
        raise ValueError("Incomplete paired request vectors")
    strata = [k[0] for k in keys]
    return stratified_paired_inference(
        keys, a, b, strata=strata if len(set(strata)) > 1 else None, seed=seed, draws=DRAWS
    )


def adjust(tests: dict[str, Record]) -> dict[str, Record]:
    adjusted = holm_bonferroni({k: v["p_two_sided"] for k, v in tests.items()})
    for k, test in tests.items():
        test.update(p_holm=adjusted[k], family_size=len(tests))
    return tests


def vectors(values: Cubes, cells: list[int]) -> Cubes:
    return {name: arr[:, cells, 4].mean(1) for name, arr in values.items()}


def comparison_table(keys: Keys, values: Cubes, cells: list[int], seed: int = 2027) -> Record:
    v = vectors(values, cells)
    return {
        "n": len(keys),
        "means": {m: metrics(values[m][:, cells]) for m in METHODS},
        "paired": {m: adjust({b: infer(keys, v[m], v[b], seed) for b in BASES}) for m in FOCAL},
        "dynamic_minus_static": infer(keys, v[DYNAMIC], v[STATIC], seed),
    }


def bank_summary(panel: Panel) -> Record:
    values = {k: v[:, MAIN] for k, v in panel.values.items() if k in METHODS}
    values.update({m: v.mean(0) for m, v in panel.banks.items()})
    table = comparison_table(panel.keys, values, MAIN, 202705)
    # Zero rates are over individual endpoints, before averaging banks.
    bank_h = {m: v[:, :, :, 4].mean(2) for m, v in panel.banks.items()}
    for m in FOCAL:
        table["means"][m] = metrics(panel.banks[m])
    table["stability"] = {
        m: {"sd": float(h.mean(1).std(ddof=1)), "means": h.mean(1).tolist()} for m, h in bank_h.items()
    }
    for base in ("Fixed", "LGA"):
        bank_h[base] = np.broadcast_to(values[base][:, :, 4].mean(1), (10, len(panel.keys)))
    table["bank_tests"] = {}
    for label, x, y in (
        ("S>Fixed", STATIC, "Fixed"),
        ("D>Fixed", DYNAMIC, "Fixed"),
        ("D>S", DYNAMIC, STATIC),
        ("S>LGA", STATIC, "LGA"),
    ):
        tests = adjust(
            {str(i + 1): infer(panel.keys, bank_h[x][i], bank_h[y][i], 202705 + i + 1) for i in range(10)}
        )
        table["bank_tests"][label] = {
            "positive": sum(t["delta"] > 0 for t in tests.values()),
            "significant_positive": sum(t["delta"] > 0 and t["p_holm"] < 0.05 for t in tests.values()),
            "significant_negative": sum(t["delta"] < 0 and t["p_holm"] < 0.05 for t in tests.values()),
            "tests": tests,
        }
    return table


def sensitivity(keys: Keys, values: Cubes, name: str) -> Record:
    missing = int(np.isnan(values[name][:, MAIN, 4]).sum())
    if missing:
        return {"complete": False, "missing_endpoints": missing}
    v = vectors(values, MAIN)
    return {
        "complete": True,
        "missing_endpoints": 0,
        "means": metrics(values[name][:, MAIN]),
        "paired": {m: infer(keys, v[m], v[name]) for m in FOCAL},
    }


def interaction_tests(keys: Keys, values: Cubes, method: str) -> Record:
    result = {}
    for base in (*PUBLISHED, "Fixed"):
        delta = values[method][:, :6, 4] - values[base][:, :6, 4]
        r, a = delta[:, ::2].mean(1), delta[:, 1::2].mean(1)
        result[base] = infer(keys, a, r)
    return result


def ablations(keys: Keys, values: Cubes, method: str, scope: str) -> Record:
    cells = [i for i in MAIN if scope == "both" or CELLS[i][1] == scope]
    v = vectors(values, cells)
    tests: dict[str, Record] = {}
    for suffix in CONTROLS if scope != "both" else (*SHARED, *CONTROLS):
        control = v[control_name(method, suffix)]
        if np.isfinite(control).all():
            tests[suffix] = dict(complete=True, **infer(keys, v[method], control))
        else:
            tests[suffix] = {"complete": False, "reason": "bank replay or endpoints pending"}
    if all(tests[s]["complete"] for s in CONTROLS):
        adjust({s: tests[s] for s in CONTROLS})
    return tests


def swap_simulation(groups: list[np.ndarray], strict: bool) -> Record:
    """Simulate a common donor assignment across cells in each stratum."""
    rng = np.random.default_rng(2027)
    blocks = [(np.arange(len(matrix)), matrix) for matrix in groups]
    n = sum(map(len, groups))
    observed = sum(x.trace() for x in groups) / n
    null = np.empty(DRAWS - int(strict))
    for i in range(len(null)):
        total = 0.0
        for ix, matrix in blocks:
            perm = rng.permutation(len(ix))
            while strict and (ix == perm).any():
                perm = rng.permutation(len(ix))
            total += matrix[ix, perm].sum()
        null[i] = total / n
    center = float(null.mean())
    gain = float(observed - center)
    eps = 0 if strict else 1e-12
    return {
        "draws": len(null),
        "null_mean": center,
        "delta": gain,
        "simulation_reference_interval95": np.percentile(observed - null, [2.5, 97.5]).tolist(),
        "p_two_sided": (1 + int(np.sum(abs(null - center) >= abs(gain) - eps))) / (1 + len(null)),
    }


def dynamic_swaps(panels: dict[str, Panel]) -> Record:
    out: Record = {}
    for label, datasets in COLUMNS.items():
        blocks = [matrix for ds in datasets for _, matrix in sorted(panels[ds].donors.items())]
        n = sum(map(len, blocks))
        observed = sum(m.trace() for m in blocks) / n
        donor = sum((m.sum() - m.trace()) / (len(m) - 1) for m in blocks) / n
        out[label] = {
            "n_active": n,
            "observed": float(observed),
            "exact_leave_self_out": float(donor),
            "exact_gain": float(observed - donor),
            "ordinary": swap_simulation(blocks, False),
            "derangement": swap_simulation(blocks, True),
        }
    for mode in ("ordinary", "derangement"):
        adjust({k: out[k][mode] for k in REGIMES})
    return out


def factorization(a: np.ndarray) -> Record:
    h = a[..., 4]
    positive = h > 0
    terms = a[..., [0, 1, 3]]
    with np.errstate(divide="ignore"):
        reduced = 3 / np.sum(1 / terms, axis=-1)
    return {
        "n": h.size,
        "mean_H": float(h.mean()),
        "p_positive": float(positive.mean()),
        "conditional_mean": float(h[positive].mean()) if positive.any() else None,
        "H_no_Loc": float(reduced.mean()),
    }


def zero_scores(panel: Panel) -> Record:
    result: Record = {}
    for matched in (False, True):
        values = {}
        for name in ("Fixed", *FOCAL):
            original = panel.values[name][None, :, MAIN, :]
            if matched:
                values[name] = panel.banks[name] if name in FOCAL else np.repeat(original, 10, axis=0)
            else:
                values[name] = original
        stats = {k: factorization(v) for k, v in values.items()}
        reduced = {}
        for k, a in values.items():
            with np.errstate(divide="ignore"):
                reduced[k] = (3 / np.sum(1 / a[..., [0, 1, 3]], axis=-1)).mean((0, 2))
        stats["dynamic_minus_static_no_Loc"] = infer(
            panel.keys, reduced[DYNAMIC], reduced[STATIC], 202705 if matched else 2027
        )
        result["matched_10" if matched else "original"] = stats
    return result


def efficiency() -> Record:
    out: Record = {}
    for tag in MODELS:
        d = read(P21 / f"efficiency/fixed_efficiency_{tag}.json")
        path = P28_OUT_DIR / f"efficiency/lga_wikicf_{tag}.json"
        lga = read(path) if path.exists() else None
        if lga and (
            lga["selected_layer"] != WIKICF_LGA[tag] or lga["n_requests"] != 20 or lga["model"] != tag
        ):
            raise ValueError(f"Invalid LGA timing {path}")
        methods: Record = {
            "Fixed": {"offline_setup_s": 0, "online_median_s": 0},
            "LGA": dict(complete=lga is not None, online_median_s=0, **(lga or {})),
        }
        for name in ("CT", "FiDAL", "WilKE"):
            b = d["baselines"][name]
            methods[name] = dict(
                offline_setup_s=0,
                online_median_s=b["median_s"],
                peak_allocated_gib=b["loc_peak_vram_gib"],
                **b,
            )
        for mode in ("resident", "streaming"):
            for ed in EDITORS:
                static = d[f"oprank_static_setup_{mode}"][ed]
                dynamic = d[f"oprank_{mode}"][ed]
                preload = dynamic.get("factor_preload_s", 0)
                methods[f"{STATIC}/{mode}/{ed}"] = {
                    "offline_setup_s": static["time_s"],
                    "online_median_s": 0,
                    "peak_allocated_gib": static["peak_vram_gib"],
                    "factor_preload_s": preload,
                    "selected_layer": static["selected_layer"],
                }
                methods[f"{DYNAMIC}/{mode}/{ed}"] = dict(
                    offline_setup_s=d["oprank_bank20_bare_keys"]["time_s"],
                    online_median_s=dynamic["median_s"],
                    peak_allocated_gib=dynamic["loc_peak_vram_gib"],
                    **dynamic,
                )
        out[tag] = {
            "gpu": d["gpu_name"],
            "dataset": d["dataset"],
            "n": d["n_requests"],
            "methods": methods,
            "edit_only": {e: d["edit_native"][e] for e in EDITORS},
        }
    return out


def robustness(keys: Keys, values: Cubes) -> Record:
    result = {}
    for label, excluded in (
        ("LOPO Llama-AE", [("llama3.1", "alphaedit")]),
        ("LOMO Llama", [("llama3.1", e) for e in EDITORS]),
    ):
        v = vectors(values, [i for i in MAIN if CELLS[i] not in excluded])
        result[label] = {m: {b: infer(keys, v[m], v[b]) for b in (*PUBLISHED, "Fixed")} for m in FOCAL}
    return result


def cohort_sensitivity(panels: dict[str, Panel]) -> Record:
    panel = panels["cf_confirm"]
    excluded = set(read(P21 / "SCREENING_OVERLAP_AUDIT.json")["cf_confirm_prior_screening_cases"])
    keep = [i for i, (_, cid) in enumerate(panel.keys) if cid not in excluded]
    if len(keep) != 190:
        raise ValueError("Unexpected screening overlap")
    v = vectors(panel.values, MAIN)
    screened = {m: infer([panel.keys[i] for i in keep], v[m][keep], v["Fixed"][keep]) for m in FOCAL}
    grouped: dict[str, list[int]] = defaultdict(list)
    ke = COLUMNS["KE Avg."]
    for i, s in enumerate(s for ds in ke for s in panels[ds].subjects):
        grouped[s].append(i)
    clustered = {}
    for m in (*FOCAL, "Fixed"):
        a = np.concatenate([panels[d].values[m][:, :6, 4].mean(1) for d in ke])
        clustered[m] = np.array([a[ix].mean() for ix in grouped.values()])
    keys = [("cluster", s) for s in grouped]
    return {
        "cf_confirm_excluding_screened": screened,
        "ke_normalized_subjects": {m: infer(keys, clustered[m], clustered["Fixed"]) for m in FOCAL},
    }


def evaluation(panels: dict[str, Panel]) -> Record:
    original: Record = {}
    replacement: Record = {}
    presets: Record = {}
    lga: Record = {}
    interactions: Record = {m: {} for m in FOCAL}
    omit: Record = {}
    mechanism: Record = {}
    for label, datasets in COLUMNS.items():
        keys = [key for ds in datasets for key in panels[ds].keys]
        values = {
            name: np.concatenate([panels[d].values[name] for d in datasets])
            for name in panels[datasets[0]].values
        }
        original[label] = comparison_table(keys, values, MAIN)
        replacement[label] = comparison_table(keys, values, REPLACEMENT)
        presets[label] = {k: sensitivity(keys, values, k) for k in PRESETS}
        if label in ("CF-150", "CF-Conf"):
            v = vectors(values, [i for i in MAIN if CELLS[i][0] != "qwen3-8B"])
            lga[label] = {
                "unfiltered": sensitivity(keys, values, LGA_ALT),
                "excluding_qwen_static_minus_lga": infer(keys, v[STATIC], v["LGA"]),
            }
        mechanism[label] = {
            m: {scope: ablations(keys, values, m, scope) for scope in ("both", *EDITORS)} for m in FOCAL
        }
        if label in REGIMES:
            omit[label] = robustness(keys, values)
            for m in FOCAL:
                interactions[m][label] = interaction_tests(keys, values, m)
    for m in FOCAL:
        for bases in (PUBLISHED, ("Fixed",)):
            adjust({f"{label}/{b}": interactions[m][label][b] for label in REGIMES for b in bases})
    ten = {label: bank_summary(panels[COLUMNS[label][0]]) for label in TEN}
    for table in (original, ten, replacement):
        adjust({k: v["dynamic_minus_static"] for k, v in table.items()})
    cells = {
        f"{ds}/{tag}/{ed}": {name: metrics(p.values[name][:, i]) for name in METHODS}
        for ds, p in panels.items()
        for i, (tag, ed) in enumerate(CELLS)
    }
    return {
        "unique_primary_endpoints": sum(p.cache_size for p in panels.values()),
        "original": original,
        "matched_10": ten,
        "per_cell": cells,
        "fixed_sensitivity": presets,
        "lga_cf_sensitivity": lga,
        "editor_interactions": interactions,
        "leave_out": omit,
        "mechanism": mechanism,
        "r_rome_replacement": replacement,
        "zero_scores_zsre_confirm": zero_scores(panels["zsre_confirm"]),
        "cohorts": cohort_sensitivity(panels),
        "dynamic_swaps": dynamic_swaps(panels),
        "efficiency": efficiency(),
    }


def fmt(x: Any) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.6f}"
    if isinstance(x, list):
        return "[" + ", ".join(map(fmt, x)) + "]"
    return str(x)


def markdown(report: Record) -> str:
    e, v = report["empirical"], report["evaluation"]
    f1, f2, f3 = (e[f"finding{i}"] for i in (1, 2, 3))
    lines = [
        "# Fixed revision analysis",
        "",
        *report["protocol"].values(),
        "",
        f"Frozen OpRank SHA-256 `{FROZEN_OPRANK_SHA256}`",
        "",
    ]

    def table(title: str, headers: list[str], data: list[list[Any]]) -> None:
        lines.extend([f"### {title}", "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
        lines.extend("| " + " | ".join(map(fmt, row)) + " |" for row in data)
        lines.append("")

    def paired(title: str, data: list[tuple[str, Record]]) -> None:
        table(
            title,
            ["Contrast", "Δ", "95% CI", "Raw p", "Holm p", "Family size"],
            [
                [
                    label,
                    t.get("delta", t.get("mean")),
                    t["ci95"],
                    t.get("p_two_sided", t.get("p")),
                    t.get("p_holm"),
                    t.get("family_size"),
                ]
                for label, t in data
            ],
        )

    def means(title: str, panels: Record) -> None:
        table(
            title,
            ["Panel", "Method", *LABELS, "H=0%"],
            [
                [k, m, *[stats[col] for col in (*LABELS, "H=0%")]]
                for k, p in panels.items()
                for m, stats in p.items()
            ],
        )

    lines.extend(["## Empirical study", ""])
    table("Scan audit", list(e["audit"]), [list(e["audit"].values())])
    table(
        "Finding 1. Published localizers against Random, each preset, or Fixed with one locator replaced",
        ["Variant", "Comparisons", "Positive", "Significant wins", "Significant deficits"],
        [[k, d["n"], d["positive"], d["wins"], d["deficits"]] for k, d in f1["localizer_counts"].items()],
    )
    means("Mean endpoint scores", {k: p["means"] for k, p in f1["panels"].items()})
    paired(
        "Endpoint submetrics against Fixed, six comparisons per metric and panel",
        [
            (f"{k} / {metric} / {m}", dict(t, family_size=6))
            for k, p in f1["panels"].items()
            for metric, tests in p["submetrics_vs_fixed"].items()
            for m, t in tests.items()
        ],
    )
    for base in PRESETS:
        paired(
            f"Six comparisons per panel against {base}",
            [
                (f"{k} / {m}", dict(t, family_size=6))
                for k, p in f1["panels"].items()
                for m, t in p["presets"][base]["comparisons"].items()
            ],
        )
    lines.extend([f1["wilke_reconstruction"], ""])
    table(
        "Preset and locator sensitivity",
        ["Panel", "Variant", "H", "Changed picks", "Δ vs Fixed", "95% CI", "Raw p", "Holm p"],
        [
            [k, m, d["metrics"]["H"], d.get("changed"), t["mean"], t["ci95"], t["p"], t.get("p_holm")]
            for k, p in f1["panels"].items()
            for m, d in {**p["presets"], **p["alternatives"]}.items()
            for t in [d.get("vs_fixed", d.get("minus_fixed"))]
        ],
    )
    macro = f2["macro_ordinary_including_self"]
    lines.extend(
        [
            "## Finding 2. Conditional layer swaps",
            "",
            f"Ordinary permutations include self. Macro gain {macro['total']:+.6f} = depth preference {macro['preference']:+.6f} + matching {macro['matching']:+.6f}.",
            "",
            "Donor gains below exclude self. The archived upper-tail tests and bootstrap intervals use separate 18-test families by mode and metric.",
            "",
        ]
    )
    table(
        "Swap summary",
        ["Mode", "Metric", "Positive", "Significant positive", "Mean gain"],
        [
            [mode, m, t["positive"], t["significant_positive"], t["mean_gain"]]
            for mode in ("global", "within_relation")
            for m, t in f2[mode].items()
        ],
    )
    table(
        "Verified donor gains",
        ["Panel", "Method", "Mode", "Metric", "Pairs", "Gain", "95% CI", "Raw p", "Holm p"],
        [
            [k, m, mode, metric, t["ordered_pairs"], t["delta"], t["ci95"], t["p"], t["p_holm"]]
            for k, p in f2["panels"].items()
            for m, d in p.items()
            for mode in ("global", "within_relation")
            for metric, t in d[mode].items()
        ],
    )
    table(
        "Post-hoc CounterFact examples on GPT-J/ROME",
        ["Method", "Case", "Prompt", "Target", "Layer", "H", "Swapped layer", "Swapped H"],
        [
            [
                m,
                r["case_id"],
                r["prompt"],
                r["target"],
                r["layer"],
                r["H"],
                r["swapped_layer"],
                r["swapped_H"],
            ]
            for m, items in f2["illustrative_post_hoc"].items()
            for r in items
        ],
    )
    lines.extend(
        [
            "## Finding 3. Architecture-normalized depth bands",
            "",
            "Early covers [0, 25%), middle [25%, 75%) and late [75%, 100%). Interactions subtract AlphaEdit contrasts from ROME contrasts.",
            "",
        ]
    )
    for partition in ("quarters", "thirds"):
        table(
            partition.capitalize(),
            ["Model", "Editor", *BANDS, "ρ", "ρ excluding L0–L3"],
            [
                [tag, ed, *[d["means"][ed][b] for b in BANDS], *f3["spearman"][tag].values()]
                for tag, d in f3[partition].items()
                for ed in EDITORS
            ],
        )
        paired(
            f"Nine {partition} interactions",
            [
                (f"{tag} / {k}", dict(t, family_size=9))
                for tag, d in f3[partition].items()
                for k, t in d["interactions"].items()
            ],
        )
    exact = f3["quarters"]["llama3.1"]["interactions"]["Early-Middle"]["relation_exact_p"]
    lines.extend([f"Llama Early–Middle exact ten-relation sign-flip p = {exact:.8f}.", ""])
    table(
        "Leave one relation out with overlapping training folds",
        ["Model", "Editor", "Own H", "Transferred H"],
        [
            [tag, ed, t["own"], t["transferred"]]
            for tag, d in f3["leave_one_relation_out"].items()
            for ed, t in d.items()
        ],
    )
    fixed = e["fixed_endpoints"]
    table(
        "Fixed endpoints",
        ["N", *LABELS, "Zero H", "Zero H and zero Gen"],
        [[fixed["n"], *[fixed[k] for k in LABELS], fixed["zero_H"], fixed["zero_among_zero_H"]["Gen"]]],
    )
    table("Low KL among efficacious edits", list(e["low_KL"]), [list(e["low_KL"].values())])
    lines.extend(
        ["## Evaluation", "", f"Merged primary-editor endpoints {v['unique_primary_endpoints']:,}.", ""]
    )
    for name, title in (
        ("original", "Original bank"),
        ("matched_10", "Matched ten banks"),
        ("r_rome_replacement", "r-ROME with AlphaEdit"),
    ):
        data = v[name]
        table(title, ["Mean H", *data], [[m, *[p["means"][m]["H"] for p in data.values()]] for m in METHODS])
        means(f"{title} submetrics", {k: p["means"] for k, p in data.items()})
        for m in FOCAL:
            paired(
                f"{title} – {m} minus comparator",
                [(f"{k} / {b}", t) for k, p in data.items() for b, t in p["paired"][m].items()],
            )
        paired(f"{title} – Dynamic minus Static", [(k, p["dynamic_minus_static"]) for k, p in data.items()])
    table(
        "Individual banks with ten-test correction",
        [
            "Dataset",
            "Contrast",
            "Positive",
            "Significant positive",
            "Significant negative",
            "Static SD",
            "Dynamic SD",
        ],
        [
            [
                k,
                b,
                t["positive"],
                t["significant_positive"],
                t["significant_negative"],
                p["stability"][STATIC]["sd"],
                p["stability"][DYNAMIC]["sd"],
            ]
            for k, p in v["matched_10"].items()
            for b, t in p["bank_tests"].items()
        ],
    )
    sensitivity_rows = [(k, b, t) for k, p in v["fixed_sensitivity"].items() for b, t in p.items()]
    sensitivity_rows += [(k, LGA_ALT, p["unfiltered"]) for k, p in v["lga_cf_sensitivity"].items()]
    table(
        "Sensitivity coverage",
        ["Column", "Policy", "Complete", "Missing", "H"],
        [
            [k, b, t["complete"], t["missing_endpoints"], t.get("means", {}).get("H")]
            for k, b, t in sensitivity_rows
        ],
    )
    paired(
        "Sensitivity comparisons",
        [(f"{k} / {m} minus {b}", s) for k, b, t in sensitivity_rows for m, s in t.get("paired", {}).items()]
        + [
            (f"{k} / Static minus LGA excluding Qwen", t["excluding_qwen_static_minus_lga"])
            for k, t in v["lga_cf_sensitivity"].items()
        ],
    )
    paired(
        "Cohort sensitivity against Fixed",
        [(f"{k} / {m}", t) for k, p in v["cohorts"].items() for m, t in p.items()],
    )
    paired(
        "AlphaEdit minus ROME difference in gains",
        [
            (f"{m} / {k} / {b}", t)
            for m, p in v["editor_interactions"].items()
            for k, s in p.items()
            for b, t in s.items()
        ],
    )
    paired(
        "Leave one model or pair out",
        [
            (f"{k} / {ex} / {m} minus {b}", t)
            for k, p in v["leave_out"].items()
            for ex, s in p.items()
            for m, q in s.items()
            for b, t in q.items()
        ],
    )
    lines.extend(
        [
            "## Shared geometry and mechanism",
            "",
            "Each five-control Holm family requires complete coverage. Shared choices are separate descriptive contrasts. Pending rows lack bank picks or endpoint coverage.",
            "",
        ]
    )
    for m in FOCAL:
        table(
            f"{m} minus control",
            ["Column", "Editor", "Control", "Control H", "Δ", "95% CI", "Raw p", "Holm p"],
            [
                [
                    k,
                    scope,
                    b,
                    t.get("mean_b", "pending"),
                    t.get("delta"),
                    t.get("ci95"),
                    t.get("p_two_sided"),
                    t.get("p_holm"),
                ]
                for k, p in v["mechanism"].items()
                for scope, s in p[m].items()
                for b, t in s.items()
            ],
        )
    table(
        "Dynamic swaps with simulation reference intervals",
        [
            "Column",
            "Active",
            "Exact donor H",
            "Exact gain",
            "Simulation",
            "Gain",
            "95% reference range",
            "Raw p",
            "Holm p",
        ],
        [
            [
                k,
                d["n_active"],
                d["exact_leave_self_out"],
                d["exact_gain"],
                mode,
                t["delta"],
                t["simulation_reference_interval95"],
                t["p_two_sided"],
                t.get("p_holm"),
            ]
            for k, d in v["dynamic_swaps"].items()
            for mode in ("ordinary", "derangement")
            for t in [d[mode]]
        ],
    )
    table(
        "ZsRE-Conf zero-score factorization",
        ["Bank", "Method", "N", "Mean H", "P(H>0)", "Mean positive H", "Unconditional H without Loc"],
        [
            [k, m, t["n"], t["mean_H"], t["p_positive"], t["conditional_mean"], t["H_no_Loc"]]
            for k, p in v["zero_scores_zsre_confirm"].items()
            for m in ("Fixed", *FOCAL)
            for t in [p[m]]
        ],
    )
    paired(
        "Dynamic minus Static without Loc",
        [(k, p["dynamic_minus_static_no_Loc"]) for k, p in v["zero_scores_zsre_confirm"].items()],
    )
    table(
        "WikiCF timing with factor preload listed separately",
        ["Model", "Selector", "Setup s", "Preload s", "Online median s", "Peak GiB", "LGA request median s"],
        [
            [
                tag,
                m,
                d.get("offline_setup_s", "pending"),
                d.get("factor_preload_s"),
                d["online_median_s"],
                d.get("peak_allocated_gib"),
                d.get("median_s") if m == "LGA" else None,
            ]
            for tag, p in v["efficiency"].items()
            for m, d in p["methods"].items()
        ],
    )
    means("Per-cell endpoint metrics", v["per_cell"])
    return "\n".join(lines)


def main() -> None:
    verify_frozen_oprank_hash()
    protocol = {
        "preset": "Fixed uses L5 for ROME and r-ROME, and L5/L6/L6 for AlphaEdit on GPT-J/Llama/Qwen. This revision is retrospective.",
        "empirical": "Empirical-50 uses analytic uniform Random, seed 42, 9,999 flips plus observed and 10,000 bootstrap draws. The six comparisons include Random and Oracle.",
        "evaluation": "Evaluation uses the archived deterministic Random policies and six cells per request. KE Avg. weights datasets equally. Paired tests use 10,000 bootstrap draws and 10,000 two-sided sign flips with a plus-one correction.",
        "banks": "Original seed 2027. Matched ten-bank estimates condition on banks 01–10, with seed 202705 after averaging each request across banks. Individual bank b uses 202705 + b. Baselines retain their original definitions.",
        "families": "Each focal policy has seven comparators per column. Dynamic minus Static uses separate seven- and four-column families. Each focal policy has separate 16-test published and four-test Fixed interaction families.",
        "swaps": "Dynamic swaps use CF relations and otherwise datasets as strata. Simulation ranges describe the assignment null distribution. Paired confidence intervals use request resampling.",
    }
    print("Verifying empirical scans and paired results", flush=True)
    study = empirical()
    print("Joining endpoint caches and evaluating original and matched banks", flush=True)
    result = evaluation(load_panels())
    report = {"sha256": FROZEN_OPRANK_SHA256, "protocol": protocol, "empirical": study, "evaluation": result}
    content = markdown(report).encode()
    verify_frozen_oprank_hash()
    save(P28_OUT_DIR / "fixed_revision_report.json", report)
    atomic_write(P28_OUT_DIR / "fixed_revision_report.md", lambda f: f.write(content))
    print(f"Saved JSON and Markdown to {P28_OUT_DIR}")


if __name__ == "__main__":
    main()
