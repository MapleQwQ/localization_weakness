"""Multi-bank stability evaluation for frozen zero-label OpRank-Static.

Pre-specifies 10 disjoint unlabeled 20-prompt banks each for CounterFact and ZsRE
(strictly disjoint from all evaluation, calibration, empirical, and original-bank subjects),
runs frozen `select_oprank_static_from_bank` across all 3 models x 2 primary editors
(ROME and Single-Layer AlphaEdit), times full offline setup, and executes only uncached
static-layer endpoints on CF-150, CF-Confirm, ZsRE, and ZsRE-Confirm.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from ..assets import read_json
from ..dsv_prod.registry import ROOT
from ..empirical.config import (
    COUNTERFACT_PATH,
    DATA_DIR as PHASE7_DATA_DIR,
    PHASE7_MODELS,
    alphaedit_config_for,
    load_model_bf16,
    rome_config_for,
)
from ..empirical.fast_eval import PreparedMMLUPanel
from ..empirical.metrics_v7 import compute_empirical_h
from ..empirical.runner import _cov
from ..method_v9 import trajectory as tr
from ..model_utils import get_num_layers, measure_cost, subject_tokens
from ..phase4_utils import atomic_write, file_sha, norm_text
from ..phase16_eval.datasets import (
    PREP_DIR as P16_PREP_DIR,
    evaluate_post_edit_unified,
    load_raw_knowedit,
    to_edit_request,
)
from ..phase16_eval.ros_frozen import gen3_contexts
from ..phase16_eval.run_cal import _make_editor, capture_keys_all_layers
from ..phase16_eval.screen_knowedit import ensure_gpu_ready
from ..types import EditRequest, LocalizationResult
from .analyze_oprank import _load_merged_endpoints
from .oprank_frozen import compute_transfer_spillover_single_layer, select_oprank_static_from_bank
from .prepare_m2_splits import M2_PREP_DIR, P21_OUT_DIR
from .run_m1_m2_locators import _extract_duals_at_layer, load_dataset_payload

MB_DIR = P21_OUT_DIR / "multibank"
MB_MANIFEST = ROOT / "data/phase21_oprank/multibank_manifest.json"
MODELS = tuple(PHASE7_MODELS.keys())
EDITORS = ("rome", "alphaedit")
N_BANKS = 10
BANK_SIZE = 20


def _sha_key(tag: str, cid: str) -> str:
    return hashlib.sha256(f"MultiBank-v1|{tag}|{cid}".encode()).hexdigest()


def _can_tokenize_all(toks: dict[str, Any], subject: str, prompt: str) -> bool:
    """Check subject tokenization only (zero correctness or target screening)."""
    if not subject or subject not in prompt:
        return False
    for tok in toks.values():
        try:
            for q in gen3_contexts(prompt):
                subject_tokens(tok, q, subject)
            for pref in ("The ", "In fact, ", "Recently, ", "According to reports, "):
                subject_tokens(tok, pref + prompt, subject)
        except Exception:
            return False
    return True


def prepare_multibanks() -> dict[str, Any]:
    """Deterministically build 10 disjoint 20-prompt unlabeled banks for CF and ZsRE."""
    excl_subjs: set[str] = set()
    excl_cf_ids: set[str] = set()
    excl_zsre_ids: set[str] = set()

    sp7 = read_json(PHASE7_DATA_DIR / "splits.json")
    for k in ("empirical", "calibration", "independent_eval"):
        for r in sp7[k]:
            excl_cf_ids.add(str(r["id"]))
            excl_subjs.add(norm_text(r["subject"]))

    for p in (
        P16_PREP_DIR / "cf_sealed.json",
        P16_PREP_DIR / "wiki_cf.json",
        P16_PREP_DIR / "wiki_recent.json",
        P16_PREP_DIR / "zsre.json",
        M2_PREP_DIR / "cf_confirm.json",
        M2_PREP_DIR / "zsre_confirm.json",
    ):
        d = read_json(p)
        for role in ("cal", "test", "bank"):
            for r in d.get(role, []):
                subj = norm_text(r.get("subject", ""))
                if subj:
                    excl_subjs.add(subj)
                cid = str(r.get("case_id", ""))
                if "cf" in p.name:
                    excl_cf_ids.add(cid.replace("cf_sealed_", "").replace("cf_confirm_", "").replace("cf_", ""))
                if "zsre" in p.name:
                    excl_zsre_ids.add(cid)

    toks = {
        tag: AutoTokenizer.from_pretrained(spec.path, use_fast=True)
        for tag, spec in PHASE7_MODELS.items()
    }

    # 1. CounterFact 10 disjoint 20-prompt banks from raw CounterFact
    raw_cf = read_json(COUNTERFACT_PATH)
    cf_cands: list[dict[str, Any]] = []
    seen_cf_subjs: set[str] = set()
    for r in raw_cf:
        cid = str(r["case_id"])
        rw = r["requested_rewrite"]
        subj = str(rw["subject"]).strip()
        ns = norm_text(subj)
        if not ns or cid in excl_cf_ids or ns in excl_subjs or ns in seen_cf_subjs:
            continue
        prompt = rw["prompt"].format(subj)
        cf_cands.append({"case_id": f"mb_cf_{cid}", "raw_id": cid, "subject": subj, "prompt": prompt})
        seen_cf_subjs.add(ns)
    cf_cands.sort(key=lambda x: _sha_key("cf", x["raw_id"]))

    cf_valid: list[dict[str, Any]] = []
    for item in cf_cands:
        if _can_tokenize_all(toks, item["subject"], item["prompt"]):
            cf_valid.append(item)
            if len(cf_valid) >= N_BANKS * BANK_SIZE:
                break
    assert len(cf_valid) == N_BANKS * BANK_SIZE, f"Not enough CF bank items: {len(cf_valid)}"
    cf_banks = {f"bank_{b:02d}": cf_valid[(b - 1) * BANK_SIZE : b * BANK_SIZE] for b in range(1, N_BANKS + 1)}

    # 2. ZsRE 10 disjoint 20-prompt banks from raw ZsRE
    raw_zsre, _ = load_raw_knowedit("zsre")
    zs_cands: list[dict[str, Any]] = []
    seen_zs_subjs: set[str] = set()
    for r in raw_zsre:
        cid = str(r["case_id"])
        subj = str(r["subject"]).strip()
        ns = norm_text(subj)
        if not ns or cid in excl_zsre_ids or ns in excl_subjs or ns in seen_zs_subjs:
            continue
        prompt = str(r["prompt"])
        zs_cands.append({"case_id": f"mb_zsre_{cid}", "raw_id": cid, "subject": subj, "prompt": prompt})
        seen_zs_subjs.add(ns)
    zs_cands.sort(key=lambda x: _sha_key("zsre", x["raw_id"]))

    zs_valid: list[dict[str, Any]] = []
    for item in zs_cands:
        if _can_tokenize_all(toks, item["subject"], item["prompt"]):
            zs_valid.append(item)
            if len(zs_valid) >= N_BANKS * BANK_SIZE:
                break
    assert len(zs_valid) == N_BANKS * BANK_SIZE, f"Not enough ZsRE bank items: {len(zs_valid)}"
    zs_banks = {f"bank_{b:02d}": zs_valid[(b - 1) * BANK_SIZE : b * BANK_SIZE] for b in range(1, N_BANKS + 1)}

    cf_mb_set = {norm_text(x["subject"]) for b in cf_banks.values() for x in b}
    zs_mb_set = {norm_text(x["subject"]) for b in zs_banks.values() for x in b}
    assert len(cf_mb_set) == N_BANKS * BANK_SIZE
    assert len(zs_mb_set) == N_BANKS * BANK_SIZE
    assert len(cf_mb_set & excl_subjs) == 0
    assert len(zs_mb_set & excl_subjs) == 0

    manifest = {
        "protocol": "MultiBank-OpRankStatic-v1",
        "n_banks": N_BANKS,
        "bank_size": BANK_SIZE,
        "excluded_subject_count": len(excl_subjs),
        "cf_banks": cf_banks,
        "zsre_banks": zs_banks,
        "audit": {
            "cf_unique_subjects": len(cf_mb_set),
            "zsre_unique_subjects": len(zs_mb_set),
            "cf_overlap_with_excluded": len(cf_mb_set & excl_subjs),
            "zsre_overlap_with_excluded": len(zs_mb_set & excl_subjs),
            "cf_zsre_overlap": len(cf_mb_set & zs_mb_set),
        },
    }
    MB_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(MB_MANIFEST, lambda s, b=json.dumps(manifest, indent=2).encode(): s.write(b))
    print(f"[ok] Wrote {MB_MANIFEST} (sha256={file_sha(MB_MANIFEST)[:16]}..., audit={manifest['audit']})", flush=True)
    return manifest


def _compute_static_for_one_bank(
    model,
    tok,
    bank_rows: list[dict[str, Any]],
    depth: int,
    hp_rome,
    hp_ae,
    rome_factors: list[torch.Tensor] | None,
    ae_factors: list[torch.Tensor] | None,
) -> dict[str, Any]:
    """Run exact frozen leave-one-out OpRank-Static over 20 unlabeled bank prompts."""
    device = next(model.parameters()).device
    m_bank = len(bank_rows)

    with measure_cost(model) as cost:
        torch.cuda.synchronize(device)
        t0 = perf_counter()
        bank_pairs = [(b["subject"], q) for b in bank_rows for q in gen3_contexts(b["prompt"])]
        bank_chunks = [capture_keys_all_layers(model, tok, bank_pairs[i : i + 24], depth) for i in range(0, len(bank_pairs), 24)]
        bank_keys_all = torch.cat(bank_chunks, dim=0).view(m_bank, 3, depth, -1)
        bare_keys_all = bank_keys_all[:, 0, :, :]

        bank_reqs = [
            EditRequest(id=str(b["case_id"]), task="factual", subject=str(b["subject"]), prompt=str(b["prompt"]), target=" placeholder")
            for b in bank_rows
        ]
        bank_rome_keys: list[dict | None] = []
        bank_ae_keys: list[dict | None] = []
        for r in bank_reqs:
            try:
                bank_rome_keys.append(tr.w0_cache(model, tok, r, "rome", hp_rome)["keys"])
                bank_ae_keys.append(tr.w0_cache(model, tok, r, "alphaedit", hp_ae)["keys"])
            except Exception:
                bank_rome_keys.append(None)
                bank_ae_keys.append(None)

        bank_t = {ed: np.full((m_bank, depth), np.nan) for ed in EDITORS}
        bank_p = {ed: np.full((m_bank, depth), np.nan) for ed in EDITORS}

        for l in range(depth):
            rf = rome_factors[l] if rome_factors is not None else torch.load(
                Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True
            ).to(device)
            af = ae_factors[l] if ae_factors is not None else torch.load(
                Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True
            ).to(device)
            bank_bare_l = bare_keys_all[:, l, :]
            for j in range(m_bank):
                if bank_rome_keys[j] is None or bank_ae_keys[j] is None:
                    continue
                duals_b = _extract_duals_at_layer(bank_rome_keys[j][l], bank_ae_keys[j][l], rf, af, hp_ae.l2)
                other_mask = [k for k in range(m_bank) if k != j]
                neg_loo = bank_bare_l[other_mask]
                pk_nb = bank_keys_all[j, 1:3, l, :]
                for ed in EDITORS:
                    tv, pv = compute_transfer_spillover_single_layer(pk_nb, neg_loo, duals_b[ed])
                    bank_t[ed][j, l] = tv
                    bank_p[ed][j, l] = pv
            if rome_factors is None:
                del rf
            if ae_factors is None:
                del af

        per_ed = {}
        for ed in EDITORS:
            best_l, picks, mean_scores = select_oprank_static_from_bank(bank_t[ed], bank_p[ed])
            cnt = Counter(picks)
            top2 = cnt.most_common(2)
            top1_votes = int(top2[0][1]) if top2 else 0
            top2_votes = int(top2[1][1]) if len(top2) > 1 else 0
            tied_layers = sorted([l for l, c in cnt.items() if c == top1_votes])
            per_ed[ed] = {
                "selected_layer": int(best_l),
                "picks": [int(x) for x in picks],
                "vote_counts": {str(k): int(v) for k, v in sorted(cnt.items())},
                "top1_votes": top1_votes,
                "top2_votes": top2_votes,
                "vote_margin": top1_votes - top2_votes,
                "had_modal_tie": len(tied_layers) > 1,
                "tied_layers": tied_layers,
                "selected_mean_score": float(mean_scores[best_l]),
            }
        torch.cuda.synchronize(device)
        elapsed_s = perf_counter() - t0

    return {
        "editors": per_ed,
        "full_setup_both_editors_s": float(elapsed_s),
        "peak_vram_gib": float(cost.peak_vram_bytes / (1024**3)),
    }


def run_locate_stage(tag: str, device: str) -> None:
    MB_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MB_DIR / f"static_banks_{tag}.json"
    manifest = read_json(MB_MANIFEST)
    ensure_gpu_ready(device, min_free_gb=25.0)
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    depth = get_num_layers(model)
    cov_dir, _ = _cov(tag)
    hp_rome = rome_config_for(tag, cov_dir)
    hp_ae = alphaedit_config_for(tag, cov_dir)

    rome_facs = [
        torch.load(Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
        for l in range(depth)
    ]
    ae_facs = [
        torch.load(Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True).to(device)
        for l in range(depth)
    ]

    saved_b0 = read_json(P21_OUT_DIR / f"locators/oprank_static_{tag}.json")
    cf_b0 = load_dataset_payload("cf_sealed")["bank"]
    zs_b0 = load_dataset_payload("zsre")["bank"]

    results: dict[str, Any] = {
        "model": tag,
        "depth": depth,
        "manifest_sha256": file_sha(MB_MANIFEST),
        "cf": {},
        "zsre": {},
    }

    for b_id, rows in [("bank_00_orig", cf_b0)] + list(manifest["cf_banks"].items()):
        res = _compute_static_for_one_bank(model, tok, rows, depth, hp_rome, hp_ae, rome_facs, ae_facs)
        results["cf"][b_id] = res
        if b_id == "bank_00_orig":
            for ed in EDITORS:
                got = res["editors"][ed]["selected_layer"]
                exp = int(saved_b0["cf_sealed"][ed]["oprank_static_layer"])
                assert got == exp, f"CF Bank 0 mismatch {tag} {ed}: got={got} exp={exp}"
        print(
            f"[mb] {tag} CF {b_id}: R=L{res['editors']['rome']['selected_layer']}(m={res['editors']['rome']['vote_margin']}) "
            f"AE=L{res['editors']['alphaedit']['selected_layer']}(m={res['editors']['alphaedit']['vote_margin']}) "
            f"t={res['full_setup_both_editors_s']:.2f}s",
            flush=True,
        )

    for b_id, rows in [("bank_00_orig", zs_b0)] + list(manifest["zsre_banks"].items()):
        res = _compute_static_for_one_bank(model, tok, rows, depth, hp_rome, hp_ae, rome_facs, ae_facs)
        results["zsre"][b_id] = res
        if b_id == "bank_00_orig":
            for ed in EDITORS:
                got = res["editors"][ed]["selected_layer"]
                exp = int(saved_b0["zsre"][ed]["oprank_static_layer"])
                assert got == exp, f"ZsRE Bank 0 mismatch {tag} {ed}: got={got} exp={exp}"
        print(
            f"[mb] {tag} ZsRE {b_id}: R=L{res['editors']['rome']['selected_layer']}(m={res['editors']['rome']['vote_margin']}) "
            f"AE=L{res['editors']['alphaedit']['selected_layer']}(m={res['editors']['alphaedit']['vote_margin']}) "
            f"t={res['full_setup_both_editors_s']:.2f}s",
            flush=True,
        )

    atomic_write(out_path, lambda s, b=json.dumps(results, indent=2).encode(): s.write(b))
    print(f"[ok] Saved {out_path}", flush=True)


def run_missing_endpoints(tag: str, editor_name: str, dataset: str, device: str) -> None:
    """Execute ONLY uncached static-layer endpoints needed by bank_01..bank_10."""
    family = "cf" if dataset in ("cf_sealed", "cf_confirm") else "zsre"
    sb = read_json(MB_DIR / f"static_banks_{tag}.json")
    needed_layers = sorted({
        int(sb[family][f"bank_{b:02d}"]["editors"][editor_name]["selected_layer"])
        for b in range(1, N_BANKS + 1)
    })

    existing = _load_merged_endpoints(dataset, tag, editor_name)
    ep_dir = MB_DIR / "endpoints"
    ep_dir.mkdir(parents=True, exist_ok=True)
    out_path = ep_dir / f"{dataset}_{tag}_{editor_name}.jsonl"
    if out_path.exists():
        for ln in out_path.read_text().splitlines():
            if ln.strip():
                o = json.loads(ln)
                existing[(str(o["case_id"]), int(o["layer"]))] = o

    payload = load_dataset_payload(dataset)
    test_rows = {str(r["case_id"]): r for r in payload["test"]}
    by_layer: dict[int, list[str]] = defaultdict(list)
    for cid in sorted(test_rows):
        for l in needed_layers:
            if (cid, l) not in existing:
                by_layer[l].append(cid)

    total_todo = sum(len(v) for v in by_layer.values())
    print(
        f"[mb-ep] {dataset} {tag} {editor_name}: layers={needed_layers}, missing={total_todo}",
        flush=True,
    )
    if total_todo == 0:
        return

    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = perf_counter()
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    editor = _make_editor(tag, editor_name)
    panel = PreparedMMLUPanel(model, tok)

    reqs: dict[str, Any] = {}
    cache_key = "_w0_alphaedit_cache" if editor_name == "alphaedit" else "_w0_rome_cache"
    need_by_cid: dict[str, list[int]] = defaultdict(list)
    for l, cids in by_layer.items():
        for cid in cids:
            need_by_cid[cid].append(l)
    for cid, ls in need_by_cid.items():
        req = to_edit_request(test_rows[cid])
        req.metadata[cache_key] = editor.w0_cache(model, tok, req, sorted(ls))
        reqs[cid] = req

    completed = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for layer in sorted(by_layer):
            panel.prepare_layer(model, layer)
            for cid in by_layer[layer]:
                row = test_rows[cid]
                eval_row = {**row, "dataset": "zsre"} if dataset == "zsre_confirm" else row
                req = reqs[cid]
                loc_idx = row["base_correct_loc_indices"][tag]
                location = LocalizationResult(editor_name, (layer,))
                with editor.edit(model, tok, req, location, allow_zero=True, device_snapshot=True) as edit:
                    ev_t0 = perf_counter()
                    vals = evaluate_post_edit_unified(
                        model, tok, eval_row, loc_idx,
                        base_loc_outputs=(row.get("base_loc_outputs") or {}).get(tag),
                    )
                    kr, base_n, ret_n = panel.evaluate_kr(model, edited_layer=layer)
                    h_score = compute_empirical_h(vals["eff"], vals["gen"], vals["loc"], kr)
                    ev_s = perf_counter() - ev_t0
                if not edit.weight_restored:
                    raise AssertionError(f"Weight restoration failed on {dataset}/{tag}/{editor_name}/{cid}/L{layer}")
                rec = {
                    "dataset": dataset,
                    "model": tag,
                    "editor": editor_name,
                    "case_id": cid,
                    "layer": int(layer),
                    "h_score": float(h_score),
                    "kr": float(kr),
                    "n_mmlu_base_correct": int(base_n),
                    "n_mmlu_retained": int(ret_n),
                    "edit_time_s": float(edit.cost.time_s),
                    "eval_time_s": float(ev_s),
                    "param_update_norm": float(edit.delta_l2),
                    **vals,
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                completed += 1
            print(
                f"[mb-ep] {dataset}/{tag}/{editor_name} L{layer} done ({completed}/{total_todo}, {perf_counter()-t0:.1f}s)",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("prepare", "locate", "endpoints"), required=True)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--editor", choices=EDITORS)
    ap.add_argument("--dataset", choices=("cf_sealed", "cf_confirm", "zsre", "zsre_confirm"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.stage == "prepare":
        prepare_multibanks()
    elif args.stage == "locate":
        assert args.model
        run_locate_stage(args.model, args.device)
    elif args.stage == "endpoints":
        assert args.model and args.editor and args.dataset
        run_missing_endpoints(args.model, args.editor, args.dataset, args.device)


if __name__ == "__main__":
    main()
