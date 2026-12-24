"""Rebuild the three-model evaluation from keyed endpoints, excluding all other models."""

from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np

from ..assets import read_json
from ..empirical.studies import METRICS
from ..phase4_utils import fingerprint, norm_text
from ..phase28_fixed import analyze_fixed_revision as ref
from ..phase28_fixed.common import (
    CONTROLS,
    DYNAMIC,
    P21,
    STATIC,
    family,
    load_merged_primary_endpoints,
    read_replay,
)
from ..phase35_deepseek import analyze as p35
from ..phase35_deepseek.statistics import comparison, metrics
from ..phase35_deepseek.statistics import paired_inference as paired
from . import config as c
from .run_eval_forward_replay import CTRL, RR, TRANSFER, transfer_path
from .run_missing_endpoints import (
    BARE,
    EP,
    INTEGER,
    deep_cache,
    historical_plan,
    inputs,
    read_plan,
    replay,
    strata,
)

CELLS = list(product(c.MODELS, c.PRIMARY))
ALL = list(range(6))
SCOPES = {"Mean": ALL, "ROME": [0, 2, 4], "AlphaEdit": [1, 3, 5]}
COHORTS = ("full_valid", "common_valid")


def complete():
    plan, digest = read_plan()
    choices, cache, vectors = inputs()
    if fingerprint(choices) != plan["choices_hash"]:
        raise ValueError("Plan picks changed")
    remaining = set(map(tuple, plan["jobs"]))
    for stem in plan["assignments"]:
        for row in c.collect(EP, stem, digest).values():
            job = tuple(
                row[k] for k in ("dataset", "model", "editor", "case_id", "layer")
            )
            if (
                job in cache
                or job not in remaining
                or not row["weight_restored"]
                or row["n_mmlu_base_correct"] != c.MMLU[row["model"]]
            ):
                raise ValueError(job)
            remaining.remove(job)
            cache[job] = row
    if remaining:
        raise ValueError(f"Missing {len(remaining)} planned endpoints")
    return choices, cache, vectors


def panels(
    choices, cache, common=False, *, replacement=False, base_only=False, exclude=False
):
    result = {}
    manifest = c.ds.load_manifest()
    for ds in c.ds.ALL_DATASETS:
        ids = sorted(choices[c.DEEP if common else c.MODELS[1]][ds]["rome"])
        if exclude:
            screen = manifest["datasets"][ds]["screening"]
            ids = [
                cid
                for cid in ids
                if not (screen[cid]["pilot_a"] or screen[cid]["screening_overlap_10"])
            ]
        names = list(ref.METHODS)
        if not base_only:
            names.append(INTEGER)
            if not replacement:
                names.extend(["Uniform L5", "Uniform L6", BARE])
                if family(ds) == "cf_sealed":
                    names.append(ref.LGA_ALT)
                names.extend(
                    ref.control_name(m, s)
                    for m, s in product(ref.FOCAL, (*CONTROLS, *ref.SHARED))
                )
        values = {k: np.full((len(ids), 6, 5), np.nan) for k in names}
        banks = {}
        if not replacement and ds in c.ds.MULTIBANK_DATASETS:
            for m in ref.FOCAL if base_only else (*ref.FOCAL, TRANSFER):
                banks[m] = np.full((10, len(ids), 6, 5), np.nan)
        for j, (tag, ed) in enumerate(CELLS):
            if replacement and ed == "rome":
                ed = RR
            policies = choices[tag][ds][ed]
            for i, cid in enumerate(ids):
                if cid not in policies:
                    if (
                        tag != c.DEEP
                        or common
                        or cid not in manifest["datasets"][ds]["excluded"]
                    ):
                        raise ValueError(f"Unknown missing cell {tag}/{ds}/{cid}")
                    continue
                p = policies[cid]

                def outcome(name, tag=tag, ed=ed, cid=cid, p=p, ds=ds):
                    r = cache[ds, tag, ed, cid, p[name]]
                    v = [r[k] for k in METRICS]
                    if (
                        not np.isfinite(v).all()
                        or not r.get("weight_restored", True)
                        or abs(ref.compute_empirical_h(*v[:4]) - v[4]) > 1e-6
                    ):
                        raise ValueError(f"Bad endpoint {ds}/{tag}/{ed}/{cid}")
                    return v

                for m in names:
                    if m != BARE or ed == "alphaedit":
                        values[m][i, j] = outcome(m)
                for m, bank in banks.items():
                    for b, bid in enumerate(c.ds.BANK_IDS):
                        bank[b, i, j] = outcome(f"{m}/{bid}")
        result[ds] = p35.Panel([(ds, cid) for cid in ids], values, banks)
    return result


def combined(group, splits):
    keys = [k for ds in splits for k in group[ds].keys]
    names = set.intersection(*(set(group[d].values) for d in splits))
    return keys, {
        m: np.concatenate([group[ds].values[m] for ds in splits]) for m in sorted(names)
    }


def assert_plan_b(group, cohort):
    reference = read_json(c.ds.P35_RESULTS_DIR / "phase35_report.json")["comparison"][
        cohort
    ]["plans"]["B"]
    if tuple(reference["models"]) != c.MODELS:
        raise ValueError("Plan B order")
    errors = []
    for label, splits in ref.COLUMNS.items():
        keys, values = combined(group, splits)
        for mode in ("original", "matched_10") if label in ref.TEN else ("original",):
            for m in ref.METHODS:
                a = (
                    group[splits[0]].banks[m]
                    if mode == "matched_10" and m in ref.FOCAL
                    else values[m]
                )
                target = reference[mode][label]["means"][m]["H"]
                err = abs(metrics(keys, a)["H"] - target)
                if not err <= 1e-12:
                    raise ValueError(f"Plan B drift {cohort}/{mode}/{label}/{m}: {err}")
                errors.append(err)
    return {"checked": len(errors), "max_error": max(errors)}


def historical_parity():
    """Independent CPU regression usable before Phase 36 GPU results exist."""
    deep, cache = deep_cache()
    choices = {c.DEEP: deep}
    for tag in c.MODELS[1:]:
        choices[tag], _ = historical_plan(tag)
        for ds, ed in product(c.ds.ALL_DATASETS, c.PRIMARY):
            cache.update(
                {
                    (ds, tag, ed, cid, l): r
                    for (cid, l), r in load_merged_primary_endpoints(
                        ds, tag, ed
                    ).items()
                }
            )
    return {
        name: assert_plan_b(panels(choices, cache, common, base_only=True), name)
        for common, name in enumerate(COHORTS)
    }


def original_tables(group, cells=ALL):
    tables = {}
    for label, splits in ref.COLUMNS.items():
        keys, v = combined(group, splits)
        tables[label] = comparison(keys, {m: v[m][:, cells] for m in ref.METHODS})
    ref.adjust({k: t["dynamic_minus_static"] for k, t in tables.items()})
    return tables


def transfer_stability(keys, full, transfer):
    """Bank-first H arrays [10, request, cell], with equal-weight valid cells."""
    if (
        full.shape != transfer.shape
        or full.shape[0] != 10
        or full.shape[1] != len(keys)
    ):
        raise ValueError("Expected ten aligned extra banks")
    if not np.array_equal(np.isnan(full), np.isnan(transfer)) or not np.all(
        np.isnan(full) == np.isnan(full[:1])
    ):
        raise ValueError("Transfer coverage mismatch")
    # A model-only slice can have no valid cells for a full-cohort ID.
    keep = np.flatnonzero(np.isfinite(full[0]).any(1))
    keys = [keys[i] for i in keep]
    full, transfer = full[:, keep], transfer[:, keep]
    out = {}
    for name, a in ((STATIC, full), (TRANSFER, transfer)):
        h = np.nanmean(a, axis=1).mean(1)
        out[name] = {
            "means": h.tolist(),
            "mean": h.mean(),
            "sd": h.std(ddof=1),
            "range": [h.min(), h.max()],
        }
    out["full_minus_transfer"] = paired(keys, full.mean(0), transfer.mean(0), 202705)
    out["by_bank"] = ref.adjust(
        {
            bid: paired(keys, full[i], transfer[i], 202706 + i)
            for i, bid in enumerate(c.ds.BANK_IDS)
        }
    )
    return out


def stability(group, choices):
    out = {}
    for label in ref.TEN:
        ds = ref.COLUMNS[label][0]
        p = group[ds]
        shifts = {}
        for j, (tag, ed) in enumerate(CELLS):
            policy = next(iter(choices[tag][ds][ed].values()))
            row = shifts[f"{tag}/{ed}"] = {
                "original_layer": policy[STATIC],
                "layers": [policy[f"{STATIC}/{b}"] for b in c.ds.BANK_IDS],
            }
            for m in (*ref.FOCAL, TRANSFER):
                h = np.nanmean(p.banks[m][:, :, j, 4], axis=1)
                row[m] = {
                    "original": np.nanmean(p.values[m][:, j, 4]),
                    "matched": h.mean(),
                    "sd": h.std(ddof=1),
                    "means": h.tolist(),
                }
            row["static_shift"] = row[STATIC]["matched"] - row[STATIC]["original"]
            row["dynamic_lead"] = row[DYNAMIC]["matched"] - row[STATIC]["matched"]
        for name in ("static_shift", "dynamic_lead"):
            total = sum(r[name] for r in shifts.values())
            for r in shifts.values():
                r[name + "_share_pct"] = 100 * r[name] / total if total else None
        out[label] = {
            "pairs": shifts,
            "transfer": {
                scope: transfer_stability(
                    p.keys, p.banks[STATIC][:, :, ix, 4], p.banks[TRANSFER][:, :, ix, 4]
                )
                for scope, ix in {
                    **SCOPES,
                    **{m: [2 * i, 2 * i + 1] for i, m in enumerate(c.MODELS)},
                }.items()
            },
            "ten_minus_original": {
                m: paired(
                    p.keys, p.banks[m][:, :, :, 4].mean(0), p.values[m][:, :, 4], 202705
                )
                for m in (*ref.FOCAL, TRANSFER)
            },
        }
    return out


def votes():
    out = {}
    for tag in c.MODELS:
        banks = replay(transfer_path(tag))["banks"]
        orig = (
            read_replay(tag)
            if tag != c.DEEP
            else {
                d: read_json(c.ds.LOC / f"oprank_ros_{d}.json")["original"]["mechanism"]
                for d in c.ds.PRIMARY_DATASETS
            }
        )
        for fam, bank in banks.items():
            for ed, method in product(c.PRIMARY, (STATIC, TRANSFER)):
                entries = {
                    "original": orig[fam][ed][method],
                    **{bid: bank[bid][ed][method] for bid in c.ds.BANK_IDS},
                }
                rows = {
                    bid: {
                        k: v[k]
                        for k in (
                            "selected_layer",
                            "bank_pick_counts",
                            "modal_ties",
                            "vote_margin",
                            "item_tie_counts",
                            "item_margins",
                        )
                    }
                    for bid, v in entries.items()
                }
                extra = [rows[b] for b in c.ds.BANK_IDS]
                out[f"{tag}/{fam}/{ed}/{method}"] = {
                    "banks": rows,
                    "ten_counts": Counter(r["selected_layer"] for r in extra),
                    "ten_modal_ties": sum(len(r["modal_ties"]) > 1 for r in extra),
                    "mean_margin": np.mean([r["vote_margin"] for r in extra]),
                }
    return out


def controls(group, choices):
    out = {}
    for label, splits in ref.COLUMNS.items():
        keys, v = combined(group, splits)
        h = {k: a[:, :, 4] for k, a in v.items()}
        entry = out[label] = {}
        for scope, ix in SCOPES.items():
            entry[scope] = {}
            for m in ref.FOCAL:
                tests = {
                    s: paired(keys, h[m][:, ix], h[ref.control_name(m, s)][:, ix])
                    for s in (*CONTROLS, *ref.SHARED)
                }
                ref.adjust({s: tests[s] for s in CONTROLS})
                entry[scope][m] = tests
        entry["sensitivity"] = {
            m: {
                k: paired(keys, h[m], h[k])
                for k in ("Uniform L5", "Uniform L6", "FiDAL-all@1", ref.LGA_ALT)
                if k in h
            }
            for m in ref.FOCAL
        }
        entry["omit_qwen"] = {
            m: {
                k: paired(keys, h[m][:, :4], h[k][:, :4])
                for k in ("LGA", ref.LGA_ALT)
                if k in h
            }
            for m in ref.FOCAL
        }
        entry["integer"] = paired(keys, h[INTEGER], h[DYNAMIC])
        entry["bare_ae"] = paired(keys, h[DYNAMIC][:, 1::2], h[BARE][:, 1::2])
        entry["bare_ae"]["mean_layer"] = np.mean(
            [
                np.mean(
                    [
                        choices[tag][ds]["alphaedit"][cid][BARE]
                        for _, cid in group[ds].keys
                        if cid in choices[tag][ds]["alphaedit"]
                    ]
                )
                for ds, tag in product(splits, c.MODELS)
            ]
        )
    return out


def contributions(group):
    out = {}
    for label, splits in ref.COLUMNS.items():
        for mode in ("original", "matched_10") if label in ref.TEN else ("original",):

            def means(ds, m, mode=mode):
                p = group[ds]
                a = (
                    p.banks[m].mean(0)
                    if mode == "matched_10" and m in ref.FOCAL
                    else p.values[m]
                )
                return np.nanmean(a[:, :, 4], axis=0)

            h = {m: np.mean([means(d, m) for d in splits], axis=0) for m in ref.METHODS}
            block = out[f"{label}/{mode}"] = {}
            for i, tag in enumerate(c.MODELS):
                x = {m: v[2 * i : 2 * i + 2] for m, v in h.items()}
                s = (x[STATIC] - x["Fixed"]).mean()
                d = (x[DYNAMIC] - x[STATIC]).mean()
                block[tag] = {
                    "by_editor": {
                        ed: {m: v[j] for m, v in x.items()}
                        for j, ed in enumerate(c.PRIMARY)
                    },
                    "static_minus_fixed": s,
                    "dynamic_minus_static": d,
                    "static_contribution": s / 3,
                    "dynamic_contribution": d / 3,
                }
    return out


def evaluation_swaps(choices, cache):
    panels_by_split = {}
    for ds in c.ds.ALL_DATASETS:
        groups = strata(ds, choices[c.DEEP][ds]["rome"])
        matrices = {}
        for g, ids in groups.items():
            matrix = np.zeros((len(ids), len(ids)))
            for tag, ed in CELLS:
                layers = [choices[tag][ds][ed][cid][DYNAMIC] for cid in ids]
                matrix += (
                    np.array(
                        [
                            [cache[ds, tag, ed, cid, l]["h_score"] for l in layers]
                            for cid in ids
                        ]
                    )
                    / 6
                )
            matrices[g] = matrix
        panels_by_split[ds] = SimpleNamespace(donors=matrices)
    out = ref.dynamic_swaps(panels_by_split)
    if sum(out[k]["n_active"] for k in ref.REGIMES) != 821:
        raise ValueError("Active swap population changed")
    return out


def zsre(group, choices):
    ds = "zsre_confirm"
    panel = group[ds]
    rows = {r["case_id"]: r for r in c.ds.load_dataset_payload(ds)["test"]}
    screen = c.ds.load_manifest()["datasets"][ds]["screening"]
    generic, short = [], []
    for _, cid in panel.keys:
        row = rows[cid]
        outputs = {**row["base_loc_outputs"], c.DEEP: screen[cid]["base_loc_outputs"]}
        generic.append(
            any(
                s.strip().casefold() in ("a", "the")
                for m in c.MODELS
                for s in outputs[m].values()
            )
        )
        short.append(len(row["locality"][0]["targets"][0].split()) == 1)
    result = ref.zero_scores(panel)
    for mode, seed in (("original", 2027), ("matched_10", 202705)):
        x = result[mode]
        matched = mode == "matched_10"
        arrays = {
            m: panel.banks[m] if matched else panel.values[m][None] for m in ref.FOCAL
        }
        if x[STATIC]["n"] != (12000 if matched else 1200):
            raise ValueError("ZsRE-Conf coverage")
        x["metrics"] = {
            label: paired(
                panel.keys,
                arrays[DYNAMIC][:, :, :, i].mean(0),
                arrays[STATIC][:, :, :, i].mean(0),
                seed,
            )
            for i, label in enumerate(ref.LABELS)
        }
        dif = arrays[DYNAMIC][:, :, :, 4] - arrays[STATIC][:, :, :, 4]
        x["strata"] = {}
        for name, mask in (
            ("one_word", short),
            ("multi_word", np.logical_not(short)),
            ("exclude_generic", np.logical_not(generic)),
            ("generic", generic),
        ):
            ix = np.flatnonzero(mask)
            if len(ix):
                x["strata"][name] = paired(
                    [panel.keys[i] for i in ix],
                    arrays[DYNAMIC][..., 4][:, ix].mean(0),
                    arrays[STATIC][..., 4][:, ix].mean(0),
                    seed,
                )
        layers = {
            m: np.array(
                [
                    [
                        [choices[tag][ds][ed][cid][m + suffix] for tag, ed in CELLS]
                        for _, cid in panel.keys
                    ]
                    for suffix in (
                        ["/" + b for b in c.ds.BANK_IDS] if matched else [""]
                    )
                ]
            )
            for m in ref.FOCAL
        }
        x["transitions"] = {}
        for cut in range(3):
            for left, right in product((True, False), repeat=2):
                mask = ((layers[STATIC] <= cut) == left) & (
                    (layers[DYNAMIC] <= cut) == right
                )
                x["transitions"][
                    f"L0-{cut}/{'early' if left else 'later'}_to_{'early' if right else 'later'}"
                ] = {
                    "n": int(mask.sum()),
                    "contribution": dif[mask].sum() / dif.size,
                    "share_pct": 100 * dif[mask].sum() / dif.sum()
                    if dif.sum()
                    else None,
                }
    return result


def vector_audit(vectors, cache):
    out = {}
    for group, eds, n in (("primary", c.PRIMARY, 5054), (RR, (RR,), 2527)):
        changes = []
        counts = Counter()
        for tag, ds, ed in product(c.MODELS, c.ds.ALL_DATASETS, eds):
            for cid, v in vectors[tag][ds].items():
                rec = v[ed]
                counts["vectors"] += 1
                counts["ties"] += int(rec["integer_ties"] > 1)
                if rec["layer"] != rec["integer_layer"]:
                    h = [
                        cache[ds, tag, ed, cid, rec[k]]["h_score"]
                        for k in ("layer", "integer_layer")
                    ]
                    changes.append(
                        {
                            "model": tag,
                            "dataset": ds,
                            "editor": ed,
                            "case_id": cid,
                            "old": rec["layer"],
                            "new": rec["integer_layer"],
                            "delta": h[1] - h[0],
                        }
                    )
        if counts["vectors"] != n:
            raise ValueError("Incomplete vector coverage")
        out[group] = dict(**counts, n_changed=len(changes), changes=changes)
    ctrl = replay(CTRL)
    out["normalization"] = {c.DEEP: ctrl["normalization"]}
    for tag in c.MODELS[1:]:
        data = read_json(P21 / f"controls/targeted_controls_{tag}.json")
        out["normalization"][tag] = {
            ds: v["rome_bare_delivery_audit"] for ds, v in data["datasets"].items()
        }
    audits = [row for tag in c.MODELS[1:] for row in out["normalization"][tag].values()]
    ds_norm = ctrl["normalization"]
    out["normalization"]["overall"] = {
        "entries": ds_norm["same_key"]["n"] + sum(a["n_valid_entries"] for a in audits),
        "same_key_max": max(
            ds_norm["same_key"]["max"],
            *(a["same_key_max_abs_err_from_1"] for a in audits),
        ),
        "gen3_max": max(
            ds_norm["gen3"]["max"],
            *(a["cross_batch_max_abs_err_from_1"] for a in audits),
        ),
    }
    out["placeholder_parity"] = ctrl["placeholder_parity"]
    out["dynamic_parity"] = ctrl["dynamic_parity"]
    return out


def bank_isolation():
    result = {}
    extra = read_json(c.ds.BANK_MANIFEST)
    for fam, confirm in (("cf_sealed", "cf_confirm"), ("zsre", "zsre_confirm")):
        base = c.ds.load_dataset_payload(fam)
        confirm_data = c.ds.load_dataset_payload(confirm)
        banks = extra[fam.split("_")[0] + "_banks"]
        groups = [
            base["test"],
            confirm_data["test"],
            base["bank"],
            *(banks[b] for b in c.ds.BANK_IDS),
        ]
        flat = [r for group in groups for r in group]
        ids = [r["case_id"].split("_")[-1] for r in flat]
        subjects = [norm_text(r["subject"]) for r in flat]
        if (
            base["bank"] != confirm_data["bank"]
            or len(set(ids)) != len(flat)
            or len(set(subjects)) != len(flat)
            or any(len(g) != 20 for g in groups[2:])
        ):
            raise ValueError(f"Split or bank overlap {fam}")
        result[fam] = {
            "main": len(groups[0]),
            "confirm": len(groups[1]),
            "original": 20,
            "extra": 200,
            "unique_subjects": len(set(subjects)),
            "unique_raw_ids": len(set(ids)),
        }
    return result


def deep_checks(choices, cache):
    manifest = c.ds.load_manifest()
    checks = {"bank_isolation": bank_isolation()}
    for ds in ("cf_sealed", "cf_confirm"):
        eds = choices[c.DEEP][ds]
        ids = sorted(eds["rome"])
        keys = [(ds, i) for i in ids]

        def h(ed, m, eds=eds, ids=ids, ds=ds):
            return np.array(
                [cache[ds, c.DEEP, ed, cid, eds[ed][cid][m]]["h_score"] for cid in ids]
            )

        loss = np.stack([h(ed, STATIC) - h(ed, DYNAMIC) for ed in c.PRIMARY])
        late = np.array(
            [[eds[ed][cid][DYNAMIC] >= 15 for cid in ids] for ed in c.PRIMARY]
        )
        checks[ds] = {
            "total_loss": loss.sum(),
            "late_by_editor": {
                ed: {
                    "selected": int(late[i].sum()),
                    "n": len(ids),
                    "loss": loss[i, late[i]].sum(),
                    "editor_total_loss": loss[i].sum(),
                }
                for i, ed in enumerate(c.PRIMARY)
            },
            "late_loss": loss[late].sum(),
            "late_pct": 100 * loss[late].sum() / loss.sum(),
            "ae_late_pct": 100 * loss[1, late[1]].sum() / loss.sum(),
            "ae_only_pct": 100 * loss[1, late[1]].sum() / loss[1].sum(),
            "direct_L2_L7": paired(
                keys,
                h("rome", "L2") - h("rome", "L7"),
                h("alphaedit", "L2") - h("alphaedit", "L7"),
            ),
            "static_minus_fixed": paired(
                keys,
                *[
                    np.stack([h(ed, m) for ed in c.PRIMARY], axis=1)
                    for m in (STATIC, "Fixed")
                ],
            ),
        }
    checks["screening"] = {}
    for ds in ("zsre", "zsre_confirm"):
        rows = c.ds.valid_rows(manifest, ds)
        checks["screening"][ds] = {
            "n": len(rows),
            "aliases": sum(bool(r.get("original_aliases")) for r in rows),
            "known": sum(r["base_knows_old"] is True for r in rows),
            "any_correct_locality": sum(
                bool(r["base_correct_loc_indices"]) for r in rows
            ),
        }
    return checks


def diagnostic_summary():
    a = replay(c.DIAG / "zsre_w0_audit.json")["records"]
    b = replay(c.DIAG / "phase34_35_replay.json")["records"]
    if (
        len({r["case_id"] for r in a}) != 300
        or len(b) != 15
        or not all(r["weight_restored"] for r in b)
    ):
        raise ValueError("Incomplete diagnostics")
    return {
        "zsre_w0_audit": {
            ds: {
                k: sum(r[k] for r in a if r["dataset"] == ds)
                for k in ("strict", "normalized", "substring", "normalized_substring")
            }
            for ds in ("zsre", "zsre_confirm")
        },
        "phase34_35_replay": {
            "shared": 805,
            "changed": len(b),
            "restored": len(b),
            "repeatable": sum(r["repeatable"] for r in b),
            "reproduces_both": sum(r["reproduces_both"] for r in b),
            "token_divergence": sum(any(r["first_divergence"].values()) for r in b),
            "text_divergence": sum(
                any(
                    r["runs"][0][k]["text"] != r["runs"][1][k]["text"]
                    for k in r["first_divergence"]
                )
                for r in b
            ),
            "norm_matches": sum(r["delta_l2"] == r["historical_norm"] for r in b),
        },
    }


def editor_interactions(group):
    results = {}
    for focal in ref.FOCAL:
        tests = results[focal] = {}
        for label in ref.REGIMES:
            keys, v = combined(group, ref.COLUMNS[label])
            tests[label] = {}
            for base in (*ref.PUBLISHED, "Fixed"):
                delta = v[focal][:, :, 4] - v[base][:, :, 4]
                tests[label][base] = paired(keys, delta[:, 1::2], delta[:, ::2])
        for bases in (ref.PUBLISHED, ("Fixed",)):
            ref.adjust(
                {
                    f"{label}/{base}": tests[label][base]
                    for label, base in product(ref.REGIMES, bases)
                }
            )
    return results


def cohort_results(choices, cache, cohort):
    common = cohort == "common_valid"
    group = panels(choices, cache, common)
    rr = panels(choices, cache, common, replacement=True)
    reduced = panels(choices, cache, common, exclude=True)
    result = dict(
        parity=assert_plan_b(group, cohort),
        **p35.tables(group, ALL),
        contributions=contributions(group),
        editor_interactions=editor_interactions(group),
        per_cell={
            f"{ds}/{tag}/{ed}": {
                m: ref.metrics(p.values[m][np.isfinite(p.values[m][:, i, 4]), i])
                for m in ref.METHODS
            }
            for ds, p in group.items()
            for i, (tag, ed) in enumerate(CELLS)
        },
        leave_llama_out=p35.tables(group, [0, 1, 4, 5], False),
        leave_llama_alphaedit_out=p35.tables(group, [0, 1, 2, 4, 5], False),
        exclusions=p35.tables(reduced, ALL, False),
        app_ablations=controls(group, choices),
        app_rrome=original_tables(rr),
        bank_stability=stability(group, choices),
    )
    for label, splits in ref.COLUMNS.items():
        keys, v = combined(rr, splits)
        result["app_rrome"][label]["integer"] = paired(
            keys, v[INTEGER][:, :, 4], v[DYNAMIC][:, :, 4]
        )
        result["app_rrome"][label]["integer_rrome_only"] = paired(
            keys, v[INTEGER][:, ::2, 4], v[DYNAMIC][:, ::2, 4]
        )
    result["app_controls"] = {
        label: {
            "bare_ae": entry["bare_ae"],
            **(
                {
                    "matched_10": result["matched_10"][label]["dynamic_minus_static"],
                    "stability": result["matched_10"][label]["stability"],
                }
                if label in ref.TEN
                else {}
            ),
        }
        for label, entry in result["app_ablations"].items()
    }
    if not common:
        result["app_zsre_decomp"] = zsre(group, choices)
        result["app_zsre_pairs"] = result["bank_stability"]["ZsRE-Conf"]["pairs"]
    return result


def evaluation():
    choices, cache, vectors = complete()
    result = {name: cohort_results(choices, cache, name) for name in COHORTS}
    result.update(
        app_swaps=evaluation_swaps(choices, cache),
        votes=votes(),
        ties=vector_audit(vectors, cache),
        checks={**deep_checks(choices, cache), **diagnostic_summary()},
        static_layers={
            tag: {
                ds: {ed: next(iter(p.values()))[STATIC] for ed, p in eds.items()}
                for ds, eds in sets.items()
            }
            for tag, sets in choices.items()
        },
    )
    return result
