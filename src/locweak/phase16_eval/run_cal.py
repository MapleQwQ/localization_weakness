"""Phase 17 Stage 1: Calibration scans for Strong-Fixed, SF-FiniteSigma, and LGA.

- For wiki_cf, wiki_recent, zsre (N_cal = 20 each):
    * Runs LGA (compute_lga_layer_scores + select_lga_layer) on the 20 cal subjects.
    * Builds the dataset's 20-Bank Gen3 FrozenContextFactor to determine valid finite-sigma layers.
    * Runs full-layer calibration scans for ROME, Single-Layer AlphaEdit, and upstream-aligned r-ROME.
      Outer loop = layer (so PreparedMMLUPanel.prepare_layer and editor covariance/null-space factor
      are loaded ONCE per layer -> maximum throughput!).
- For cf_sealed:
    * Reuses frozen Phase 7 CAL20 scans for ROME, AlphaEdit, and LGA.
    * Runs upstream-aligned RROMEUpstreamEditor on CAL20 (20 subjects x L layers) for exact upstream r-ROME Strong-Fixed.
    * Computes valid finite-sigma layers from cf_sealed's fresh 20-Bank Gen3.

Supports full per-(case_id, layer) checkpoint/resume and multi-GPU sharding by layer.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..dsv_prod.registry import ROOT
from ..editors.rome_editor import ROMEEditor
from ..empirical.alphaedit_editor import SingleLayerAlphaEditEditor
from ..empirical.config import PHASE7_MODELS, alphaedit_config_for, load_model_bf16, rome_config_for
from ..empirical.fast_eval import PreparedMMLUPanel, compute_target_nll
from ..empirical.metrics_v7 import compute_empirical_h
from ..empirical.runner import _cov
from ..locators.lga_loc import compute_lga_layer_scores, select_lga_layer
from ..method_v9 import trajectory as tr
from ..method_v11.panels import CAL_20_IDS
from ..model_utils import get_num_layers, module_hook, subject_tokens, tokenize
from ..phase4_utils import atomic_write
from ..types import LocalizationResult
from .datasets import (
    ALL_DATASETS,
    KNOWEDIT_DATASETS,
    PREP_DIR,
    evaluate_post_edit_unified,
    to_edit_request,
)
from .r_rome_upstream import RROMEUpstreamEditor
from .ros_frozen import FrozenContextFactor, gen3_contexts
from .screen_knowedit import ensure_gpu_ready

CAL_OUT_DIR = ROOT / "results/phase16_formal/cal"
NATIVE_LAYER = {
    ("gpt-j-6b", "rome"): 5,
    ("gpt-j-6b", "r_rome"): 5,
    ("gpt-j-6b", "alphaedit"): 5,
    ("llama3.1", "rome"): 5,
    ("llama3.1", "r_rome"): 5,
    ("llama3.1", "alphaedit"): 6,
    ("qwen3-8B", "rome"): 5,
    ("qwen3-8B", "r_rome"): 5,
    ("qwen3-8B", "alphaedit"): 6,
}


@torch.no_grad()
def capture_keys_all_layers(model, tokenizer, pairs: list[tuple[str, str]], depth: int) -> torch.Tensor:
    """Capture subject-last MLP down_proj input keys [N, L, d_ff] in float32."""
    positions = [subject_tokens(tokenizer, prompt, subject)[-1] for subject, prompt in pairs]
    inputs = tokenize(tokenizer, model, [prompt for _, prompt in pairs], padding=True, padding_side="right")
    rows = torch.arange(len(pairs), device=inputs.input_ids.device)
    pos_t = torch.tensor(positions, device=inputs.input_ids.device)
    captured: dict[int, torch.Tensor] = {}
    with ExitStack() as stack:
        for l in range(depth):
            def _hook(module, args, layer=l):
                captured[layer] = args[0][rows.to(args[0].device), pos_t.to(args[0].device)].detach().float()
            stack.enter_context(module_hook(tr.down(model, l), _hook, pre=True))
        model(**inputs, use_cache=False)
    return torch.stack([captured[l] for l in range(depth)], dim=1)


@torch.no_grad()
def build_dataset_bank_factors(model, tokenizer, bank_items: list[dict], depth: int) -> list[FrozenContextFactor]:
    """Build per-layer FrozenContextFactor from 20 unlabeled bank items under Gen3 contexts."""
    pairs: list[tuple[str, str]] = []
    for item in bank_items:
        for q in gen3_contexts(item["prompt"]):
            pairs.append((item["subject"], q))
    chunks = []
    for start in range(0, len(pairs), 24):
        chunks.append(capture_keys_all_layers(model, tokenizer, pairs[start : start + 24], depth))
    flat = torch.cat(chunks, dim=0)  # [20*3, L, d_ff]
    keys = flat.view(len(bank_items), 3, depth, -1)
    return [FrozenContextFactor.build(keys[:, :, l, :]) for l in range(depth)]


def _load_done_keys(path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not path.exists():
        return done
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done.add((str(r["case_id"]), int(r["layer"])))
    return done


def _make_editor(tag: str, editor_name: str):
    cov_dir, _ = _cov(tag)
    if editor_name == "rome":
        return ROMEEditor(rome_config_for(tag, cov_dir, None))
    if editor_name == "r_rome":
        return RROMEUpstreamEditor(rome_config_for(tag, cov_dir, None))
    if editor_name == "alphaedit":
        return SingleLayerAlphaEditEditor(alphaedit_config_for(tag, cov_dir, None))
    raise ValueError(f"Unknown editor: {editor_name}")


def run_lga_and_bank_valid(tag: str, device: str) -> None:
    """Compute LGA static layers and valid finite-sigma layers for all 4 datasets (1 model)."""
    CAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CAL_OUT_DIR / f"lga_and_bank_{tag}.json"
    if out_path.exists():
        print(f"[skip] {out_path} exists", flush=True)
        return
    ensure_gpu_ready(device, min_free_gb=25.0)
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    depth = get_num_layers(model)

    out = {"model": tag, "depth": depth, "datasets": {}}
    for ds in ALL_DATASETS:
        payload = json.loads((PREP_DIR / f"{ds}.json").read_text())
        factors = build_dataset_bank_factors(model, tok, payload["bank"], depth)
        valid_sigma = [l for l, f in enumerate(factors) if f.valid]

        if ds == "cf_sealed":
            # Reuse Phase 7/8 frozen LGA on CAL20
            lock = json.loads((ROOT / "results/phase8_eval/protocol_lock.json").read_text())
            lga_layer = int(lock["lga"][tag])
            out["datasets"][ds] = {
                "valid_sigma_layers": valid_sigma,
                "lga_layer": lga_layer,
                "lga_source": "reused_phase7_CAL20",
            }
            print(f"[{tag}] {ds}: valid_sigma={len(valid_sigma)}/{depth}, lga=L{lga_layer} (reused)", flush=True)
            continue

        # Run LGA on the 20 cal subjects for KnowEdit dataset
        profiles = []
        for row in payload["cal"]:
            old_t = row.get("original_target") or ""
            # For insertion datasets without original_target (wiki_recent), upstream LGA uses greedy model generation
            # of length = len(target_new) as old completion (already built into compute_lga_layer_scores convention='upstream'!)
            old_arg = old_t if old_t else row["target"]
            sc = compute_lga_layer_scores(model, tok, row["prompt"], old_arg, row["target"], convention="upstream")
            profiles.append(sc)
        lga_layer = select_lga_layer(profiles)
        out["datasets"][ds] = {
            "valid_sigma_layers": valid_sigma,
            "lga_layer": lga_layer,
            "lga_cal_n": len(profiles),
        }
        print(f"[{tag}] {ds}: valid_sigma={len(valid_sigma)}/{depth}, lga=L{lga_layer}", flush=True)

    atomic_write(out_path, lambda s, b=json.dumps(out, indent=2).encode("utf-8"): s.write(b))


def run_cal_scan(
    tag: str,
    dataset: str,
    editor_name: str,
    device: str,
    shard: int = 0,
    shards: int = 1,
) -> None:
    """Full-layer calibration edit scan (outer loop = layer for fast cached MMLU + factor reuse)."""
    CAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CAL_OUT_DIR / f"scan_{dataset}_{tag}_{editor_name}_s{shard}of{shards}.jsonl"

    if dataset == "cf_sealed":
        if editor_name != "r_rome":
            print(f"[skip] cf_sealed {editor_name} reuses Phase 7 CAL20 scans", flush=True)
            return
        from ..empirical.splits import load_requests

        # Load Phase 7 CAL20 requests + base-correct indices
        splits = json.loads((ROOT / "data/phase7_empirical/splits.json").read_text())
        cal_raw = splits["calibration"]
        cal_rows = []
        for r in cal_raw:
            cal_rows.append(
                {
                    "case_id": str(r["id"]),
                    "dataset": "cf_sealed",
                    "subject": r["subject"],
                    "prompt": r["prompt"],
                    "target": r["target"],
                    "target_aliases": [r["target"]],
                    "original_target": r["original_target"],
                    "generalization_prompts": r["generalization_prompts"],
                    "locality": [{"prompt": p, "targets": [t], "category": "Neighborhood"} for p, t in r["locality"]],
                    "portability": {},
                    "base_correct_loc_indices": r["base_correct_loc_indices"],
                }
            )
    else:
        payload = json.loads((PREP_DIR / f"{dataset}.json").read_text())
        cal_rows = payload["cal"]

    depth = PHASE7_MODELS[tag].depth
    my_layers = [l for l in range(depth) if l % shards == shard]
    done = _load_done_keys(out_path)
    todo_count = sum(1 for l in my_layers for r in cal_rows if (str(r["case_id"]), l) not in done)
    if todo_count == 0:
        print(f"[skip] {out_path.name} already complete ({len(done)} rows)", flush=True)
        return

    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = perf_counter()
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    editor = _make_editor(tag, editor_name)
    panel = PreparedMMLUPanel(model, tok)

    # Precompute W0 caches for all 20 cal requests across my_layers
    reqs = {str(r["case_id"]): to_edit_request(r) for r in cal_rows}
    befores = {cid: compute_target_nll(model, tok, req.prompt, req.target) for cid, req in reqs.items()}
    w0_caches = {cid: editor.w0_cache(model, tok, req, my_layers) for cid, req in reqs.items()}
    cache_key = "_w0_alphaedit_cache" if editor_name == "alphaedit" else "_w0_rome_cache"
    for cid, req in reqs.items():
        req.metadata[cache_key] = w0_caches[cid]

    completed = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for layer in my_layers:
            pending_rows = [r for r in cal_rows if (str(r["case_id"]), layer) not in done]
            if not pending_rows:
                continue
            panel.prepare_layer(model, layer)
            for row in pending_rows:
                cid = str(row["case_id"])
                req = reqs[cid]
                loc_idx = row["base_correct_loc_indices"][tag]
                location = LocalizationResult(editor_name, (layer,))
                with editor.edit(model, tok, req, location, allow_zero=True, device_snapshot=True) as edit:
                    ev_t0 = perf_counter()
                    after = compute_target_nll(model, tok, req.prompt, req.target)
                    vals = evaluate_post_edit_unified(
                        model, tok, row, loc_idx,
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
                    "layer": layer,
                    "h_score": h_score,
                    "kr": kr,
                    "n_mmlu_base_correct": base_n,
                    "n_mmlu_retained": ret_n,
                    "nll_before": befores[cid],
                    "nll_after": after,
                    "edit_time_s": edit.cost.time_s,
                    "eval_time_s": ev_s,
                    **vals,
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                completed += 1
            elapsed = perf_counter() - t0
            print(
                f"[cal] {dataset}/{tag}/{editor_name} s{shard}/{shards} L{layer} done ({completed}/{todo_count}, {elapsed:.1f}s)",
                flush=True,
            )


def summarize_static_picks() -> None:
    """Aggregate calibration scans + LGA + valid_sigma into frozen static_picks.json."""
    out: dict = {"models": {}}
    for tag in PHASE7_MODELS:
        depth = PHASE7_MODELS[tag].depth
        lb = json.loads((CAL_OUT_DIR / f"lga_and_bank_{tag}.json").read_text())
        out["models"][tag] = {}
        for ds in ALL_DATASETS:
            valid_sigma = set(lb["datasets"][ds]["valid_sigma_layers"])
            lga_layer = int(lb["datasets"][ds]["lga_layer"])
            ds_entry: dict = {
                "valid_sigma_layers": sorted(valid_sigma),
                "lga_layer": lga_layer,
                "editors": {},
            }
            for ed in ("rome", "alphaedit", "r_rome"):
                by_layer: dict[int, list[float]] = {l: [] for l in range(depth)}
                if ds == "cf_sealed" and ed in ("rome", "alphaedit"):
                    # Reuse Phase 7 CAL20 scans
                    p7_dir = ROOT / "results/phase7_empirical/scans"
                    for p in sorted(p7_dir.glob(f"{tag}_{ed}_calibration*.jsonl")):
                        with p.open() as fh:
                            for line in fh:
                                r = json.loads(line)
                                if str(r["case_id"]) in CAL_20_IDS:
                                    by_layer[int(r["layer"])].append(float(r["h_score"]))
                else:
                    for p in sorted(CAL_OUT_DIR.glob(f"scan_{ds}_{tag}_{ed}_s*.jsonl")):
                        with p.open() as fh:
                            for line in fh:
                                r = json.loads(line)
                                by_layer[int(r["layer"])].append(float(r["h_score"]))
                means = {}
                for l in range(depth):
                    if len(by_layer[l]) != 20:
                        raise ValueError(f"Incomplete cal scan {ds}/{tag}/{ed} L{l}: {len(by_layer[l])}/20")
                    means[l] = float(np.mean(by_layer[l]))
                sf_all = min(range(depth), key=lambda l: (-means[l], l))
                sf_fin = min(sorted(valid_sigma), key=lambda l: (-means[l], l))
                ds_entry["editors"][ed] = {
                    "strong_fixed_layer": sf_all,
                    "strong_fixed_cal_h": means[sf_all],
                    "sf_finite_sigma_layer": sf_fin,
                    "sf_finite_sigma_cal_h": means[sf_fin],
                    "native_layer": NATIVE_LAYER[(tag, ed)],
                    "cal_h_by_layer": {str(l): means[l] for l in range(depth)},
                }
                print(
                    f"[static] {ds}/{tag}/{ed}: SF=L{sf_all} ({means[sf_all]:.4f}), SF-Fin=L{sf_fin} ({means[sf_fin]:.4f}), LGA=L{lga_layer}, Nat=L{NATIVE_LAYER[(tag, ed)]}",
                    flush=True,
                )
            out["models"][tag][ds] = ds_entry

    dest = CAL_OUT_DIR / "static_picks.json"
    atomic_write(dest, lambda s, b=json.dumps(out, indent=2).encode("utf-8"): s.write(b))
    print(f"[static] Saved {dest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("lga_bank", "scan", "summarize"), required=True)
    ap.add_argument("--model", choices=tuple(PHASE7_MODELS.keys()))
    ap.add_argument("--dataset", choices=ALL_DATASETS)
    ap.add_argument("--editor", choices=("rome", "alphaedit", "r_rome"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "lga_bank":
        run_lga_and_bank_valid(args.model, args.device)
    elif args.mode == "scan":
        run_cal_scan(args.model, args.dataset, args.editor, args.device, args.shard, args.shards)
    else:
        summarize_static_picks()


if __name__ == "__main__":
    main()
