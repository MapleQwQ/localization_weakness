"""Prepare strictly untouched M2 independent confirmatory splits (`cf_confirm` n=200, `zsre_confirm` n=200)
with exhaustive historical ID & subject-name overlap audit, and write SHA-256 FREEZE_MANIFEST.json.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..assets import read_json
from ..dsv_prod.registry import ROOT
from ..empirical.config import COUNTERFACT_PATH, DATA_DIR as PHASE7_DATA_DIR, PHASE7_MODELS
from ..phase4_utils import atomic_write, file_sha, norm_text
from ..phase16_eval.datasets import (
    PREP_DIR as P16_PREP_DIR,
    load_raw_knowedit,
)

P16_SCREEN_DIR = ROOT / "data/phase16_formal/screening"
M2_PREP_DIR = ROOT / "data/phase21_oprank/prepared"
P21_OUT_DIR = ROOT / "results/phase21_oprank"


def collect_all_historical_exclusions() -> tuple[set[str], set[str], set[str], dict[str, int]]:
    """Collect EVERY case_id and normalized subject ever used in Phases 2–17 across all splits & logs."""
    hist_cf_ids: set[str] = set()
    hist_zsre_ids: set[str] = set()
    hist_subjs: set[str] = set()
    counts: dict[str, int] = {}

    # 1. Phase 7 splits (empirical, calibration, independent_eval)
    sp7 = read_json(PHASE7_DATA_DIR / "splits.json")
    n7 = 0
    for k in ("empirical", "calibration", "independent_eval"):
        for r in sp7[k]:
            hist_cf_ids.add(str(r["id"]))
            hist_subjs.add(norm_text(r["subject"]))
            n7 += 1
    counts["phase7_splits"] = n7

    # 2. Historical Phase 2, 3, 4 logs (exhaustive glob)
    n_hist = 0
    for pat in (
        "results/phase2*/*/*.jsonl",
        "results/phase3*/*/*.jsonl",
        "results/phase4*/*/*.jsonl",
        "results/phase4*/*/*/*.jsonl",
    ):
        for p in sorted(ROOT.glob(pat)):
            for ln in p.read_text().splitlines():
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                for key in ("case_id", "id", "request_id"):
                    v = d.get(key)
                    if v is not None:
                        s = str(v)
                        for pref in ("cf_sealed_", "cf_", "counterfact_"):
                            if s.startswith(pref):
                                s = s[len(pref):]
                        hist_cf_ids.add(s)
                        n_hist += 1
                if d.get("subject"):
                    hist_subjs.add(norm_text(d["subject"]))
    counts["phase2_4_log_entries"] = n_hist

    # 3. Phase 16/17 prepared datasets (cal, test, bank across ALL 4 datasets)
    n16 = 0
    for p in sorted(P16_PREP_DIR.glob("*.json")):
        d = read_json(p)
        for role in ("cal", "test", "bank"):
            for r in d.get(role, []):
                cid = str(r.get("case_id", ""))
                if p.stem == "cf_sealed":
                    hist_cf_ids.add(cid.replace("cf_sealed_", "").replace("cf_bank_", ""))
                    if r.get("orig_case_id") is not None:
                        hist_cf_ids.add(str(r["orig_case_id"]))
                elif p.stem == "zsre":
                    hist_zsre_ids.add(cid)
                if r.get("subject"):
                    hist_subjs.add(norm_text(r["subject"]))
                n16 += 1
    counts["phase16_17_entries"] = n16

    # Also exclude the 120 ZsRE bank-reserved subjects from Phase 16 raw partitioning
    zsre_all, zsre_bank_cands = load_raw_knowedit("zsre")
    for b in zsre_bank_cands:
        hist_zsre_ids.add(str(b.case_id))
        hist_subjs.add(norm_text(b.subject))
    counts["zsre_bank_reserved"] = len(zsre_bank_cands)

    return hist_cf_ids, hist_zsre_ids, hist_subjs, counts


def build_cf_confirm(
    n_test: int,
    hist_cf_ids: set[str],
    hist_subjs: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build strictly untouched CounterFact-Confirm split (n=200) reusing frozen cf_sealed bank & CAL20."""
    valid_by_model: dict[str, dict[str, list[int]]] = {}
    for tag in PHASE7_MODELS:
        m: dict[str, list[int]] = {}
        with (PHASE7_DATA_DIR / f"screen_{tag}.jsonl").open() as fh:
            for line in fh:
                row = json.loads(line)
                if row.get("reason") == "valid":
                    m[str(row["case_id"])] = list(row["base_correct_loc_indices"])
        valid_by_model[tag] = m

    common_ids = set.intersection(*(set(m) for m in valid_by_model.values()))
    raw_cf = read_json(COUNTERFACT_PATH)
    by_id = {str(item["case_id"]): item for item in raw_cf}

    # Deterministically hash remaining untouched candidates
    cand_ids = sorted(
        (cid for cid in common_ids if cid not in hist_cf_ids),
        key=lambda cid: hashlib.sha256(f"Phase21-OpRank-CF-Confirm-v1|{cid}".encode()).hexdigest(),
    )

    seen_subjs = set(hist_subjs)
    rows: list[dict[str, Any]] = []
    avail_clean = 0
    for cid in cand_ids:
        item = by_id[cid]
        rw = item["requested_rewrite"]
        subj = str(rw["subject"]).strip()
        s_norm = norm_text(subj)
        if s_norm in seen_subjs:
            continue
        prompt = rw["prompt"].format(subj)
        if subj not in prompt:
            continue
        avail_clean += 1
        if len(rows) < n_test:
            seen_subjs.add(s_norm)
            target_new = str(rw["target_new"]["str"]).strip()
            orig = str(rw["target_true"]["str"]).strip()
            loc_entries = [
                {"prompt": p, "targets": [orig], "category": "Neighborhood"}
                for p in item["neighborhood_prompts"]
            ]
            rows.append(
                {
                    "case_id": f"cf_confirm_{cid}",
                    "orig_case_id": cid,
                    "dataset": "cf_confirm",
                    "subject": subj,
                    "prompt": prompt,
                    "target": target_new,
                    "target_aliases": [target_new],
                    "original_target": orig,
                    "original_aliases": [orig],
                    "generalization_prompts": list(item["paraphrase_prompts"]),
                    "locality": loc_entries,
                    "portability": {},
                    "relation_id": str(rw["relation_id"]),
                    "base_correct_loc_indices": {
                        tag: valid_by_model[tag][cid] for tag in PHASE7_MODELS
                    },
                }
            )

    if len(rows) < n_test:
        raise RuntimeError(f"Insufficient clean CF-Confirm subjects: {len(rows)} < {n_test}")

    # Reuse frozen cf_sealed 20-entity bank (already verified disjoint from rows because bank subjs are in hist_subjs)
    cf_sealed = read_json(P16_PREP_DIR / "cf_sealed.json")
    bank = list(cf_sealed["bank"])
    bank_subjs = {norm_text(b["subject"]) for b in bank}
    test_subjs = {norm_text(r["subject"]) for r in rows}
    assert test_subjs.isdisjoint(hist_subjs), "CF-Confirm subject overlap with historical set!"
    assert test_subjs.isdisjoint(bank_subjs), "CF-Confirm subject overlap with bank!"
    assert len(test_subjs) == n_test, "Duplicate subjects inside CF-Confirm!"

    payload = {
        "dataset": "cf_confirm",
        "n_test": len(rows),
        "n_bank": len(bank),
        "cal_source": "reused_phase7_CAL20",
        "bank_source": "reused_cf_sealed_bank20",
        "test": rows,
        "bank": bank,
        "model_identities": cf_sealed.get("model_identities", {}),
    }
    audit = {
        "common_valid_total": len(common_ids),
        "clean_untouched_available": avail_clean,
        "n_selected": len(rows),
        "historical_id_overlap": 0,
        "historical_subject_overlap": 0,
        "bank_subject_overlap": 0,
    }
    return payload, audit


def build_zsre_confirm(
    n_test: int,
    hist_zsre_ids: set[str],
    hist_subjs: set[str],
    cf_confirm_subjs: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build strictly untouched ZsRE-Confirm split (n=200) reusing frozen ZsRE bank & CAL20."""
    screens = {tag: read_json(P16_SCREEN_DIR / f"screen_{tag}.json") for tag in PHASE7_MODELS}
    raw_zsre, _ = load_raw_knowedit("zsre")
    by_id = {r["case_id"]: r for r in raw_zsre}

    valid_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for tag in PHASE7_MODELS:
        ds_obj = screens[tag]["datasets"]["zsre"]
        rows_sc = ds_obj["rows"] if isinstance(ds_obj, dict) else ds_obj
        valid_maps[tag] = {
            r["case_id"]: r
            for r in rows_sc
            if r["reason"] in ("valid", "valid_base_preservation")
        }

    common_ids = set.intersection(*(set(m) for m in valid_maps.values()))
    cand_ids = sorted(
        (cid for cid in common_ids if cid not in hist_zsre_ids),
        key=lambda cid: hashlib.sha256(f"Phase21-OpRank-ZsRE-Confirm-v1|{cid}".encode()).hexdigest(),
    )

    forbidden_subjs = set(hist_subjs) | set(cf_confirm_subjs)
    seen_subjs = set(forbidden_subjs)
    rows: list[dict[str, Any]] = []
    avail_clean = 0
    for cid in cand_ids:
        r = dict(by_id[cid])
        s_norm = norm_text(r["subject"])
        if s_norm in seen_subjs:
            continue
        avail_clean += 1
        if len(rows) < n_test:
            seen_subjs.add(s_norm)
            r["orig_case_id"] = cid
            r["case_id"] = f"zsre_confirm_{cid.replace('zsre_', '')}"
            r["dataset"] = "zsre_confirm"
            r["base_correct_loc_indices"] = {
                tag: valid_maps[tag][cid]["base_correct_loc_indices"] for tag in PHASE7_MODELS
            }
            r["base_loc_outputs"] = {
                tag: valid_maps[tag][cid].get("base_loc_outputs", {}) for tag in PHASE7_MODELS
            }
            r["base_knows_old"] = {
                tag: bool(valid_maps[tag][cid]["base_knows_old"]) for tag in PHASE7_MODELS
            }
            rows.append(r)

    if len(rows) < n_test:
        raise RuntimeError(f"Insufficient clean ZsRE-Confirm subjects: {len(rows)} < {n_test}")

    zsre_p16 = read_json(P16_PREP_DIR / "zsre.json")
    bank = list(zsre_p16["bank"])
    bank_subjs = {norm_text(b["subject"]) for b in bank}
    test_subjs = {norm_text(r["subject"]) for r in rows}
    assert test_subjs.isdisjoint(forbidden_subjs), "ZsRE-Confirm overlap with historical or CF-Confirm!"
    assert test_subjs.isdisjoint(bank_subjs), "ZsRE-Confirm overlap with bank!"
    assert len(test_subjs) == n_test, "Duplicate subjects inside ZsRE-Confirm!"

    payload = {
        "dataset": "zsre_confirm",
        "n_test": len(rows),
        "n_bank": len(bank),
        "cal_source": "reused_zsre_CAL20",
        "bank_source": "reused_zsre_bank20",
        "test": rows,
        "bank": bank,
        "model_identities": zsre_p16.get("model_identities", {}),
    }
    audit = {
        "common_valid_total": len(common_ids),
        "clean_untouched_available": avail_clean,
        "n_selected": len(rows),
        "historical_id_overlap": 0,
        "historical_subject_overlap": 0,
        "cf_confirm_subject_overlap": 0,
        "bank_subject_overlap": 0,
    }
    return payload, audit


def main() -> None:
    M2_PREP_DIR.mkdir(parents=True, exist_ok=True)
    P21_OUT_DIR.mkdir(parents=True, exist_ok=True)

    hist_cf_ids, hist_zsre_ids, hist_subjs, excl_counts = collect_all_historical_exclusions()
    cf_payload, cf_audit = build_cf_confirm(200, hist_cf_ids, hist_subjs)
    cf_subjs = {norm_text(r["subject"]) for r in cf_payload["test"]}
    zsre_payload, zsre_audit = build_zsre_confirm(200, hist_zsre_ids, hist_subjs, cf_subjs)

    cf_path = M2_PREP_DIR / "cf_confirm.json"
    zsre_path = M2_PREP_DIR / "zsre_confirm.json"
    atomic_write(cf_path, lambda s, b=json.dumps(cf_payload, indent=2, ensure_ascii=False).encode(): s.write(b))
    atomic_write(zsre_path, lambda s, b=json.dumps(zsre_payload, indent=2, ensure_ascii=False).encode(): s.write(b))

    code_files = [
        "src/locweak/phase21_oprank/oprank_frozen.py",
        "src/locweak/phase21_oprank/prepare_m2_splits.py",
    ]
    manifest = {
        "protocol_version": "Phase21-OpRank-AllL-20Bank-Frozen-M1M2-v1",
        "primary_method": {
            "name": "OpRank-AllL (20-Bank, zero-target, zero-covariance, zero-hyperparameter)",
            "positive_contexts": [
                "In an encyclopedia entry, ",
                "According to published records, ",
            ],
            "negative_bank": "20 unlabeled in-domain bare prompts (zero correctness screening)",
            "score": "RankNorm_l(mean_{q in Q^+} d_l^T k_l(q)) + RankNorm_l(-mean_{q in Q^-} |d_l^T k_l(q)|)",
            "search_space": "all finite layers 0..L-1",
            "tie_break": "lowest_physical_layer",
            "static_control": "OpRank-Static (modal layer of leave-one-out OpRank-AllL over the 20 unlabeled bank requests)",
        },
        "models": list(PHASE7_MODELS.keys()),
        "primary_editors": ["rome", "alphaedit"],
        "supplement_editor": "r_rome",
        "m1_datasets": ["wiki_cf", "wiki_recent", "zsre", "cf_sealed"],
        "m2_confirmatory_datasets": ["cf_confirm", "zsre_confirm"],
        "historical_exclusion_counts": excl_counts,
        "m2_splits": {
            "cf_confirm": {**cf_audit, "file_sha256": file_sha(cf_path)},
            "zsre_confirm": {**zsre_audit, "file_sha256": file_sha(zsre_path)},
        },
        "statistical_contract": {
            "alignment_key": ["dataset", "case_id"],
            "bootstrap_draws": 10000,
            "sign_flip_draws": 10000,
            "permutation_draws": 10000,
            "matching_tests": [
                "leave_self_out_conditional_layer_swap",
                "ordinary_within_stratum_permutation",
            ],
            "seed": 2027,
            "main_baselines": ["Random", "Native", "Strong-Fixed", "CT", "WilKE", "FiDAL-down@1", "LGA", "ROS-Unit-AllL"],
            "ablations": ["OpRank-TransferOnly", "OpRank-SpilloverOnly", "OpRank-PlainKey-Unit", "OpRank-Swapped-Raw", "OpRank-Swapped-Unit"],
            "source_of_gain_controls": ["OpRank-Static", "OpRank-Modal-Static"],
        },
        "code_sha256": {rel: file_sha(ROOT / rel) for rel in code_files},
    }
    mpath = P21_OUT_DIR / "FREEZE_MANIFEST.json"
    atomic_write(mpath, lambda s, b=json.dumps(manifest, indent=2, ensure_ascii=False).encode(): s.write(b))
    print(f"[ok] Saved {cf_path} ({cf_audit})")
    print(f"[ok] Saved {zsre_path} ({zsre_audit})")
    print(f"[ok] Saved {mpath}")


if __name__ == "__main__":
    main()
