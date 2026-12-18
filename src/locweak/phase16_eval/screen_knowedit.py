"""Phase 16: Base-model-only (W0, zero edits) KnowEdit screening & disjoint split generation.

Screens wiki_cf, wiki_recent, and zsre across gpt-j-6b, llama3.1, and qwen3-8B using
ONLY W0 forward passes (subject tokenization, non-trivial target_new, and base-correct
locality prompts). Then deterministically allocates strictly disjoint:
  - bank (20 unlabeled in-domain entities, zero correctness screening)
  - cal  (20 screened entities for Strong-Fixed / SF-FiniteSigma / LGA)
  - test (N_test blind test entities)
plus the sealed CounterFact pool (150 blind test entities from the 1,385 untouched pool +
fresh 20-entity unlabeled CounterFact bank).

Usage:
    python -m locweak.phase16_eval.screen_knowedit --mode screen --model gpt-j-6b --device cuda:0
    python -m locweak.phase16_eval.screen_knowedit --mode finalize
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..phase4_utils import atomic_write, file_sha, norm_text
from .datasets import (
    KNOWEDIT_DATASETS,
    PREP_DIR,
    RAW_DIR,
    load_raw_knowedit,
    load_sealed_counterfact_pool,
    screen_candidates_for_model,
)
from .ros_frozen import BANK_SIZE, deterministic_bank_sample

SCREEN_DIR = ROOT / "data/phase16_formal/screening"
FREEZE_DIR = ROOT / "results/phase16_formal"


def ensure_gpu_ready(device_str: str = "cuda:0", min_free_gb: float = 25.0, max_wait_s: int = 90) -> None:
    """Trigger placeholder exit with a tiny allocation and wait until >= min_free_gb is free."""
    if not device_str.startswith("cuda") or not torch.cuda.is_available():
        return
    dev = torch.device(device_str)
    # Tiny touch triggers user's auto-yield placeholder script
    try:
        x = torch.zeros(1024, device=dev)
        del x
        torch.cuda.synchronize(dev)
    except Exception:
        pass
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        free_b, total_b = torch.cuda.mem_get_info(dev)
        if free_b >= min_free_gb * (1024**3):
            return
        # Re-touch gently and wait
        try:
            x = torch.zeros(1024, device=dev)
            del x
        except Exception:
            pass
        time.sleep(2.0)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    print(f"[warn] Proceeding with {free_b / 1024**3:.1f}/{total_b / 1024**3:.1f} GiB free on {device_str}", flush=True)


def run_screen(tag: str, device: str, batch_size: int = 32, *, only_zsre: bool = False) -> None:
    SCREEN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SCREEN_DIR / f"screen_{tag}.json"
    if out_path.exists() and not only_zsre:
        print(f"[skip] {out_path} already exists", flush=True)
        return
    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = time.time()
    model, tok, load_meta = load_model_bf16(tag, device_map={"": device})
    report: dict = json.loads(out_path.read_text()) if (out_path.exists() and only_zsre) else {"model": tag, "load_meta": load_meta, "datasets": {}}
    dsets = ("zsre",) if only_zsre else KNOWEDIT_DATASETS
    for ds in dsets:
        eval_rows, _ = load_raw_knowedit(ds)
        t_ds = time.time()
        res = screen_candidates_for_model(model, tok, eval_rows, batch_size=batch_size)
        valid_n = sum(1 for r in res if r["reason"] in ("valid", "valid_base_preservation"))
        knows_old = sum(1 for r in res if r["reason"] in ("valid", "valid_base_preservation") and r["base_knows_old"])
        print(
            f"[{tag}] {ds}: total={len(res)}, valid={valid_n}, valid_and_knows_old={knows_old} ({time.time()-t_ds:.1f}s)",
            flush=True,
        )
        report["datasets"][ds] = res
    payload = json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
    atomic_write(out_path, lambda s: s.write(payload))
    print(f"[{tag}] Screening saved to {out_path} ({time.time()-t0:.1f}s total)", flush=True)


def run_finalize(n_cal: int = 20, n_test_knowedit: int = 100, n_test_cf: int = 150) -> None:
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    screens = {tag: json.loads((SCREEN_DIR / f"screen_{tag}.json").read_text()) for tag in PHASE7_MODELS}

    splits_summary: dict = {}
    for ds in KNOWEDIT_DATASETS:
        eval_rows, bank_cands = load_raw_knowedit(ds)
        by_id = {r["case_id"]: r for r in eval_rows}

        valid_maps: dict[str, dict[str, dict]] = {}
        accepted_reasons = ("valid", "valid_base_preservation") if ds == "zsre" else ("valid",)
        for tag in PHASE7_MODELS:
            valid_maps[tag] = {
                r["case_id"]: r for r in screens[tag]["datasets"][ds] if r["reason"] in accepted_reasons
            }

        common_ids = set.intersection(*(set(m) for m in valid_maps.values()))
        # Deterministic SHA-256 ordering
        ordered_ids = sorted(
            common_ids,
            key=lambda cid: hashlib.sha256(f"Phase16-FormalSplit-v1|{ds}|{cid}".encode()).hexdigest(),
        )

        # Verify unique subjects & build cal + test
        selected_rows: list[dict] = []
        used_subjs: set[str] = set()
        for cid in ordered_ids:
            row = dict(by_id[cid])
            sn = norm_text(row["subject"])
            if sn in used_subjs:
                continue
            used_subjs.add(sn)
            row["base_correct_loc_indices"] = {
                tag: valid_maps[tag][cid]["base_correct_loc_indices"] for tag in PHASE7_MODELS
            }
            if ds == "zsre":
                row["base_loc_outputs"] = {
                    tag: valid_maps[tag][cid].get("base_loc_outputs", {}) for tag in PHASE7_MODELS
                }
            row["base_knows_old"] = {
                tag: bool(valid_maps[tag][cid]["base_knows_old"]) for tag in PHASE7_MODELS
            }
            selected_rows.append(row)

        avail = len(selected_rows)
        actual_test = min(n_test_knowedit, avail - n_cal)
        if actual_test < 50:
            raise RuntimeError(f"Too few common-valid subjects for {ds}: avail={avail}")

        cal_rows = selected_rows[:n_cal]
        test_rows = selected_rows[n_cal : n_cal + actual_test]

        # Ensure bank candidates are 100% disjoint from cal + test subjects AND tokenize cleanly
        # Note: bank selection uses ZERO correctness screening (only subject tokenization validity)
        forbidden = {norm_text(r["subject"]) for r in cal_rows} | {norm_text(r["subject"]) for r in test_rows}
        # Filter bank_cands only for strict subject presence (already checked in load_raw_knowedit)
        bank = deterministic_bank_sample(
            bank_cands,
            dataset_name=ds,
            forbidden_subjects=forbidden,
            size=BANK_SIZE,
        )

        # Verify zero overlap
        cal_subjs = {norm_text(r["subject"]) for r in cal_rows}
        test_subjs = {norm_text(r["subject"]) for r in test_rows}
        bank_subjs = {norm_text(b.subject) for b in bank}
        assert cal_subjs.isdisjoint(test_subjs)
        assert bank_subjs.isdisjoint(cal_subjs)
        assert bank_subjs.isdisjoint(test_subjs)

        ds_payload = {
            "dataset": ds,
            "common_valid_total": avail,
            "n_cal": len(cal_rows),
            "n_test": len(test_rows),
            "n_bank": len(bank),
            "cal": cal_rows,
            "test": test_rows,
            "bank": [b.__dict__ for b in bank],
            "model_identities": {tag: screens[tag]["load_meta"] for tag in PHASE7_MODELS},
        }
        out_file = PREP_DIR / f"{ds}.json"
        atomic_write(out_file, lambda s, b=json.dumps(ds_payload, indent=2, ensure_ascii=False).encode("utf-8"): s.write(b))
        splits_summary[ds] = {
            "common_valid_total": avail,
            "n_cal": len(cal_rows),
            "n_test": len(test_rows),
            "n_bank": len(bank),
            "file_sha256": file_sha(out_file),
        }
        print(
            f"[finalize] {ds}: common_valid={avail} -> cal={len(cal_rows)}, test={len(test_rows)}, bank={len(bank)}",
            flush=True,
        )

    # Sealed CounterFact extension
    cf_payload = load_sealed_counterfact_pool(n_test=n_test_cf)
    cf_payload["model_identities"] = {tag: screens[tag]["load_meta"] for tag in PHASE7_MODELS}
    cf_file = PREP_DIR / "cf_sealed.json"
    atomic_write(cf_file, lambda s, b=json.dumps(cf_payload, indent=2, ensure_ascii=False).encode("utf-8"): s.write(b))
    splits_summary["cf_sealed"] = {
        "total_sealed_pool": cf_payload["total_sealed_pool"],
        "n_cal": 20,
        "cal_source": "reused_phase7_CAL20",
        "n_test": len(cf_payload["test"]),
        "n_bank": len(cf_payload["bank"]),
        "file_sha256": file_sha(cf_file),
    }
    print(
        f"[finalize] cf_sealed: pool={cf_payload['total_sealed_pool']} -> test={len(cf_payload['test'])}, bank={len(cf_payload['bank'])}",
        flush=True,
    )

    # Write Phase 16 FREEZE_MANIFEST.json with hashes of code, raw data, splits, and protocol
    code_files = [
        "src/locweak/phase16_eval/ros_frozen.py",
        "src/locweak/phase16_eval/r_rome_upstream.py",
        "src/locweak/phase16_eval/datasets.py",
        "src/locweak/phase16_eval/stats.py",
        "src/locweak/phase16_eval/screen_knowedit.py",
        "tests/test_phase16_freeze.py",
    ]
    manifest = {
        "protocol_version": "Phase16-ROS-Unit-AllL-20Bank-Gen3-All20Neg-v1",
        "primary_method": {
            "name": "ROS-Unit-AllL (20-Bank Gen3, All-20-Neg, unsmoothed)",
            "boundary": 0.5,
            "shrinkage_alpha": 0.1,
            "positive_contexts": ["", "In an encyclopedia entry, ", "According to published records, "],
            "bank_size": BANK_SIZE,
            "bank_screening": "unlabeled_zero_correctness_screening",
            "negative_rule": "all_20_bare_bank_keys",
            "search_space": "all_legal_layers_with_valid_positive_delivery_and_positive_finite_sigma",
            "smoothing": False,
            "cal_topk": False,
            "tie_break": "lowest_physical_layer",
            "no_valid_layer_policy": "record_infeasible_no_silent_L0",
        },
        "primary_estimand": {
            "datasets": list(KNOWEDIT_DATASETS),
            "models": list(PHASE7_MODELS.keys()),
            "editors": ["rome", "alphaedit"],
            "weighting": "equal_weight_across_datasets_models_editors",
            "metric": "per_request_4way_harmonic_mean_H(Eff, Gen, Loc, KR)",
            "dataset_metric_mappings": {
                "wiki_cf": {"Gen": "rephrase", "Loc": "base_correct_factual_retention(RSA+FA)", "KR": "MMLU-500"},
                "wiki_recent": {"Gen": "rephrase", "Loc": "base_correct_factual_retention(RSA+FA)", "KR": "MMLU-500"},
                "zsre": {"Gen": "rephrase_prompt", "Loc": "EasyEdit/FiDAL_base_output_preservation(RSA)", "KR": "MMLU-500"},
                "cf_sealed": {"Gen": "generalization_prompts(2)", "Loc": "base_correct_factual_retention(neighborhood)", "KR": "MMLU-500"},
            },
            "primary_comparator": "Strong-Fixed",
            "alpha": 0.05,
        },
        "secondary_extensions": {
            "r_rome_replacement": ["r_rome", "alphaedit"],
            "all_3_editors_descriptive": ["rome", "r_rome", "alphaedit"],
            "sealed_counterfact_extension": "cf_sealed",
            "fidal_native_metrics": ["Eff", "SAA", "LGA", "RA", "RSA", "FA"],
        },
        "statistical_contract": {
            "alignment_key": ["dataset", "case_id"],
            "bootstrap_draws": 10000,
            "bootstrap_type": "stratified_whole_subject_paired",
            "randomization_test": "two_sided_paired_sign_flip_10000",
            "permutation_test": "ordinary_within_stratum_assignment_permutation_10000",
            "holm_families": [
                "comparators: SF-FiniteSigma, Native, Random, CT, WilKE, LGA, FiDAL-down@1, FiDAL-all@1, OpRank, DSV-Raw",
                "mechanisms: PlainKey, SwappedEditor-Unit, ShuffledDual-Unit, RandomDir-Unit, ROS-Mid, IsoRaw, IsoTrace, Diag, NoNeg",
            ],
            "noninferiority_margins": {"KR": -0.005, "Loc": -0.015},
            "seed": 2027,
        },
        "claim_withdrawal_rules": {
            "primary_superiority": "Withdraw if unsmoothed ROS vs Strong-Fixed fails p<0.05 or 95% CI includes 0; smoothing cannot rescue.",
            "architectural_generality": "Restrict if leave-one-model-out delta <= 0 for any model family.",
            "operator_direction_specificity": "Restrict if scale-matched PlainKey and SwappedEditor-Unit are not both beaten at p<0.05.",
            "offdiag_covariance": "Restrict to layer-dependent context normalization if full Sigma does not beat Diag and IsoTrace at p<0.05.",
            "negative_samples": "Restrict if All-20-Neg does not beat NoNeg at p<0.05.",
            "preservation": "Withdraw if KR or Loc noninferiority guardrail fails.",
        },
        "code_sha256": {rel: file_sha(ROOT / rel) for rel in code_files},
        "raw_data_sha256": {p.name: file_sha(p) for p in sorted(RAW_DIR.glob("*.json"))},
        "splits": splits_summary,
    }
    mf_path = FREEZE_DIR / "FREEZE_MANIFEST.json"
    atomic_write(mf_path, lambda s, b=json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"): s.write(b))
    print(f"[finalize] Wrote frozen manifest to {mf_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("screen", "finalize"), required=True)
    ap.add_argument("--model", choices=tuple(PHASE7_MODELS.keys()))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-cal", type=int, default=20)
    ap.add_argument("--n-test-knowedit", type=int, default=100)
    ap.add_argument("--n-test-cf", type=int, default=150)
    ap.add_argument("--only-zsre", action="store_true")
    args = ap.parse_args()
    if args.mode == "screen":
        if not args.model:
            raise ValueError("--model required for screen mode")
        run_screen(args.model, args.device, args.batch_size, only_zsre=args.only_zsre)
    else:
        run_finalize(args.n_cal, args.n_test_knowedit, args.n_test_cf)


if __name__ == "__main__":
    main()
