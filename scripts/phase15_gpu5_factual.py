#!/usr/bin/env python3
"""Phase 1.5 GPU 5 Track: Factual Deep Mechanism & Fidelity Audit (Llama-3.1-8B-Instruct)
Part A: 8 dev cases across L0/L1/L2/L16/L24/L31 comparing:
  - ROME (mom2=False) vs ROME (mom2=True, local proxy second-moment covariance C)
  - Recording Eff, Gen, Loc-Reg, Gen-Reg-K, Gen-Reg-C, H-Score, delta_l2, relative norm ||dW||/||W||,
    and untargeted hidden-state drift on MMLU prompts (directly explaining L1 cliff & L31!).
  - WilKE 5 vs 20 grad steps, mom2=False vs mom2=True, ceilings 8/16/32.
  - ROME-CT 5 vs 10 noise samples & single-request vs corpus-subject noise scale.
Part B: Sequential ROME causal isolation (2 fixed edit orders x k=1,5,10) comparing:
  - Fixed-Mid (L16), ROME-CT, Fixed-Late (L24) under mom2=False vs mom2=True (proxy C)
    vs norm-capped step (||dW|| capped to 2.0).
"""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def build_proxy_mom2(model, tok, mmlu_rows, layers, cache_dir):
    """Estimate uncentered input second-moment C = E[k k^T] on 128 MMLU prompts (local proxy)."""
    import torch
    from locweak.model_utils import get_mlp_down_proj_name, module_hook, tokenize

    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [l for l in layers if not (cache_dir / f"layer_{l}.pt").exists()]
    if not missing:
        return
    print(f"[Proxy mom2] Computing local covariance proxy on 128 MMLU prompts for {len(missing)} layers...", flush=True)
    sums = {}
    counts = {l: 0 for l in missing}
    hooks = []

    def make_hook(l):
        def _hook(mod, inputs, output):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            gram = x.T @ x
            if l not in sums:
                sums[l] = gram.cpu()
            else:
                sums[l].add_(gram.cpu())
            counts[l] += x.shape[0]
        return _hook

    from contextlib import ExitStack
    with torch.no_grad(), ExitStack() as stack:
        for l in missing:
            mod = model.get_submodule(get_mlp_down_proj_name(model, l))
            stack.enter_context(module_hook(mod, make_hook(l)))
        prompts = [f"{r['question']} " + " ".join(r["choices"]) for r in mmlu_rows[:128]]
        for offset in range(0, len(prompts), 8):
            batch = tokenize(tok, model, prompts[offset:offset + 8], padding=True, truncation=True, max_length=256)
            model(**batch, use_cache=False, logits_to_keep=1)
    for l in missing:
        cov = (sums[l] / max(counts[l], 1)).to(torch.float32)
        torch.save(cov, cache_dir / f"layer_{l}.pt")
    print(f"[Proxy mom2] Saved proxy covariance matrices (avg tokens/layer={mean(counts.values()):.0f}).", flush=True)


def measure_untargeted_drift(model, tok, probe_prompts, base_logits):
    """Mean KL(base || edited) and cosine drift on 16 held-out MMLU prompts' final-token logits."""
    import torch
    import torch.nn.functional as F
    from locweak.model_utils import last_token_logits, tokenize

    with torch.no_grad():
        inp = tokenize(tok, model, probe_prompts, padding=True, padding_side="left")
        pos = (inp.attention_mask.cumsum(-1) - 1).clamp_min(0)
        cur = last_token_logits(model, **inp, position_ids=pos)
        cur_logp = cur.log_softmax(-1)
        kl = F.kl_div(cur_logp, base_logits.softmax(-1), reduction="batchmean").item()
        l2 = (cur - base_logits).norm(dim=-1).mean().item()
    return {"mmlu_logit_kl": kl, "mmlu_logit_l2": l2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=(4, 5), default=5)
    parser.add_argument("--min-free-gib", type=int, default=22)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from locweak import assets
    from locweak.editors import ROMEConfig, ROMEEditor
    from locweak.editors.base import projection_weight
    from locweak.eval import CodeGenEvaluator, FactualEvaluator, MMLUEvaluator
    from locweak.locators import ROMECTLocator, WilKELocator
    from locweak.metrics import compute_edit_metrics
    from locweak.model_utils import get_num_layers, gpu_memory_guard, last_token_logits, subject_tokens, tokenize
    from locweak.phase1 import Journal, SequentialWeightGuard, _mask, _panel_tasks, _seeded, write_json
    from locweak.types import CostRecord, EditRequest, LocalizationResult
    from run_phase0_smoke import load_model

    gpu_memory_guard(min_free_gib=args.min_free_gib)
    cfg = assets.config()
    out_dir = ROOT / "results/phase15"
    out_dir.mkdir(parents=True, exist_ok=True)
    cov_dir = out_dir / "proxy_mom2_llama3.1"

    model, tok = load_model(cfg["models"]["llama3.1"])
    depth = get_num_layers(model)
    mmlu_rows = assets.read_json(ROOT / "data/general/mmlu_200.json")
    knowledge = MMLUEvaluator(mmlu_rows)
    general_code = CodeGenEvaluator(_panel_tasks("humaneval", 16, False), max_new_tokens=192)
    factual_eval = FactualEvaluator(max_new_tokens=12)

    # Reuse exact first 8 cases from Phase 1 layer_scan/factual_llama3.1 + 10 cases from controlled for sequential
    scan_base = json.loads((ROOT / "results/phase1/layer_scan/factual_llama3.1/baseline.json").read_text(encoding="utf-8"))
    ctrl_base = json.loads((ROOT / "results/phase1/controlled/factual_llama3.1/baseline.json").read_text(encoding="utf-8"))
    case_ids_8 = scan_base["case_ids"][:8]
    reqs_8 = [EditRequest(**scan_base["requests"][cid]) for cid in case_ids_8]
    base_k_mask = _mask(scan_base["knowledge"])
    base_c_mask = _mask(scan_base["general_code"])

    # Compute proxy mom2 for all 32 layers so WilKE & sequential & L0/L1/L2/L16/L24/L31 can all use it!
    build_proxy_mom2(model, tok, mmlu_rows, list(range(depth)), cov_dir)
    mom2_template = str(cov_dir / "layer_{layer}.pt")

    # Precompute base MMLU probe logits for untargeted drift measurement
    probe_prompts = [MMLUEvaluator.prompt(r) for r in mmlu_rows[:16]]
    with torch.no_grad():
        pinp = tokenize(tok, model, probe_prompts, padding=True, padding_side="left")
        ppos = (pinp.attention_mask.cumsum(-1) - 1).clamp_min(0)
        base_probe_logits = last_token_logits(model, **pinp, position_ids=ppos)

    # ------------------------------------------------------------------
    # PART A1: L0/L1/L2/L16/L24/L31 mechanism audit (mom2=False vs True)
    # ------------------------------------------------------------------
    mech_journal = Journal(out_dir / "factual_layer_mechanism.jsonl", "case_id", "layer", "mom2")
    check_layers = (0, 1, 2, 16, 24, 31)
    base_rome_kw = cfg["rome"]["llama3.1"]
    ed_nomom2 = ROMEEditor(ROMEConfig(**{**base_rome_kw, "mom2_adjustment": False}))
    ed_mom2 = ROMEEditor(ROMEConfig(**{**base_rome_kw, "mom2_adjustment": True,
                                       "mom2_path": mom2_template, "mom2_ridge": 1e-2}))

    print("\n[Factual A1] Layer mechanism audit (8 cases x 6 layers x mom2 False/True)...", flush=True)
    for req in reqs_8:
        base_loc_mask = _mask(scan_base["cases"][req.id]["locality"])
        for layer in check_layers:
            w_norm = torch.linalg.vector_norm(model.get_parameter(projection_weight(model, layer)).detach().float()).item()
            for use_mom2, ed in ((False, ed_nomom2), (True, ed_mom2)):
                if (req.id, layer, use_mom2) in mech_journal.rows:
                    continue
                loc_obj = LocalizationResult("Audit", (layer,), request_id=req.id)
                allow_zero = (layer == depth - 1)
                with _seeded(model, 42), ed.edit(model, tok, req, loc_obj, allow_zero=allow_zero) as edit:
                    drift = measure_untargeted_drift(model, tok, probe_prompts, base_probe_logits)
                    after = factual_eval.evaluate(model, tok, req)
                    k_after = knowledge.evaluate(model, tok)
                    c_after = general_code.evaluate(model, tok)
                assert edit.weight_restored
                metrics = compute_edit_metrics(
                    float(after["edit"]["correct"]),
                    mean(_mask(after["generalization"])) if after["generalization"] else None,
                    (base_loc_mask, _mask(after["locality"])),
                    (base_k_mask, _mask(k_after)),
                    (base_c_mask, _mask(c_after)),
                ).as_columns()
                mech_journal.put({
                    "case_id": req.id, "layer": layer, "mom2": use_mom2,
                    "weight_norm": w_norm, "delta_l2": edit.delta_l2,
                    "rel_delta_norm": edit.delta_l2 / max(w_norm, 1e-8),
                    **drift, "metrics": metrics,
                })
        print(f"  Finished mechanism audit for case {req.id}", flush=True)

    # ------------------------------------------------------------------
    # PART A2: WilKE 5 vs 20 steps, mom2 False vs True, ceilings 8/16/32
    # ------------------------------------------------------------------
    wilke_journal = Journal(out_dir / "factual_wilke_fidelity.jsonl", "case_id", "steps", "mom2")
    print("\n[Factual A2] WilKE fidelity audit (8 cases x 5/20 steps x mom2 False/True)...", flush=True)
    for req in reqs_8:
        for steps in (5, 20):
            for use_mom2 in (False, True):
                if (req.id, steps, use_mom2) in wilke_journal.rows:
                    continue
                rc = ROMEConfig(**{
                    **base_rome_kw, "v_num_grad_steps": steps, "context_templates": ("{}",),
                    "mom2_adjustment": use_mom2,
                    "mom2_path": mom2_template if use_mom2 else None,
                    "mom2_ridge": 1e-2,
                })
                loc = WilKELocator(scanning_ceiling=depth, rome_config=rc)
                with _seeded(model, 42):
                    res = loc.locate(model, tok, req)
                align = {int(k): v for k, v in res.metadata["per_layer_alignment"].items()}
                best_by_ceil = {
                    str(c): min(range(c), key=lambda l: align[l]) for c in (8, 16, 32)
                }
                wilke_journal.put({
                    "case_id": req.id, "steps": steps, "mom2": use_mom2,
                    "loc_time_s": res.loc_time_s,
                    "best_by_ceiling": best_by_ceil,
                    "per_layer_alignment": align,
                })
                print(f"  WilKE {req.id} steps={steps:2d} mom2={str(use_mom2):5s} -> ceil(8/16/32)={best_by_ceil}", flush=True)

    # ------------------------------------------------------------------
    # PART A3: ROME-CT 5 vs 10 samples & single vs corpus subject noise scale
    # ------------------------------------------------------------------
    ct_journal = Journal(out_dir / "factual_romect_fidelity.jsonl", "case_id", "samples", "noise_mode")
    print("\n[Factual A3] ROME-CT fidelity audit (8 cases x 5/10 samples x single/corpus noise)...", flush=True)
    # Compute corpus-level subject embedding std across 50 dev subjects
    emb_layer = model.get_input_embeddings()
    all_subj_embs = []
    with torch.no_grad():
        for cid in ctrl_base["case_ids"][:50]:
            r = EditRequest(**ctrl_base["requests"][cid])
            pos = subject_tokens(tok, r.prompt, r.subject)
            ids = tokenize(tok, model, r.prompt).input_ids
            all_subj_embs.append(emb_layer(ids)[0, list(pos)].float())
    corpus_scale = 3.0 * torch.cat(all_subj_embs, dim=0).std(unbiased=False).item()
    for req in reqs_8:
        for samples in (5, 10):
            for noise_mode, scale in (("single_req", None), ("corpus_50", corpus_scale)):
                if (req.id, samples, noise_mode) in ct_journal.rows:
                    continue
                loc = ROMECTLocator(samples=samples, noise_scale=scale, seed=42)
                with _seeded(model, 42):
                    res = loc.locate(model, tok, req)
                ct_journal.put({
                    "case_id": req.id, "samples": samples, "noise_mode": noise_mode,
                    "noise_scale": res.metadata["noise_scale"],
                    "selected_layer": res.selected_layers[0],
                    "loc_time_s": res.loc_time_s,
                })

    # ------------------------------------------------------------------
    # PART B: Sequential ROME causal isolation (2 orders x k=1,5,10)
    # ------------------------------------------------------------------
    seq_journal = Journal(out_dir / "factual_sequential_isolation.jsonl", "order", "regime", "method", "checkpoint")
    print("\n[Factual B] Sequential ROME causal isolation (2 orders x k=1,5,10)...", flush=True)
    seq_ids_a = ctrl_base["case_ids"][:10]
    seq_ids_b = ctrl_base["case_ids"][10:20]
    orders = [("order_A", seq_ids_a), ("order_B", seq_ids_b)]
    regimes = [
        ("no_mom2", ROMEConfig(**{**base_rome_kw, "mom2_adjustment": False})),
        ("proxy_mom2", ROMEConfig(**{**base_rome_kw, "mom2_adjustment": True,
                                     "mom2_path": mom2_template, "mom2_ridge": 1e-2})),
        ("proxy_mom2_clamp2", ROMEConfig(**{**base_rome_kw, "mom2_adjustment": True,
                                            "mom2_path": mom2_template, "mom2_ridge": 1e-2,
                                            "clamp_norm_factor": 2.0})),
    ]
    methods = ("Fixed-Mid", "Fixed-Late", "ROME-CT")
    checkpoints = (1, 5, 10)
    base_ctrl_k_mask = _mask(ctrl_base["knowledge"])
    base_ctrl_c_mask = _mask(ctrl_base["general_code"])

    for order_name, ids in orders:
        reqs = [EditRequest(**ctrl_base["requests"][cid]) for cid in ids]
        for regime_name, rcfg in regimes:
            ed = ROMEEditor(rcfg)
            for method in methods:
                pending = {k for k in checkpoints if (order_name, regime_name, method, k) not in seq_journal.rows}
                if not pending:
                    continue
                step_deltas = []
                with SequentialWeightGuard(model) as guard:
                    for k, req in enumerate(reqs[:max(pending)], 1):
                        if method == "Fixed-Mid":
                            loc_res = LocalizationResult(method, (16,), request_id=req.id)
                        elif method == "Fixed-Late":
                            loc_res = LocalizationResult(method, (24,), request_id=req.id)
                        else:
                            with _seeded(model, 42):
                                loc_res = ROMECTLocator(samples=5, seed=42).locate(model, tok, req)
                        with _seeded(model, 42):
                            edit = guard.apply(ed, tok, req, loc_res)
                        step_deltas.append({"k": k, "case_id": req.id, "layer": loc_res.selected_layers[0],
                                            "delta_l2": edit.delta_l2})
                        if k in pending:
                            effs, gens, bl, al = [], [], [], []
                            for prev in reqs[:k]:
                                aft = factual_eval.evaluate(model, tok, prev)
                                effs.append(aft["edit"]["correct"])
                                if aft["generalization"]:
                                    gens.append(mean(_mask(aft["generalization"])))
                                bl.extend(_mask(ctrl_base["cases"][prev.id]["locality"]))
                                al.extend(_mask(aft["locality"]))
                            k_after = knowledge.evaluate(model, tok)
                            c_after = general_code.evaluate(model, tok)
                            m = compute_edit_metrics(
                                mean(effs), mean(gens) if gens else None, (bl, al),
                                (base_ctrl_k_mask, _mask(k_after)),
                                (base_ctrl_c_mask, _mask(c_after)),
                            ).as_columns()
                            seq_journal.put({
                                "order": order_name, "regime": regime_name, "method": method,
                                "checkpoint": k, "metrics": m, "steps": step_deltas.copy(),
                                "mean_delta_l2": mean(s["delta_l2"] for s in step_deltas),
                                "max_delta_l2": max(s["delta_l2"] for s in step_deltas),
                            })
                            h_str = f"{m['H-Score']:.3f}" if m['H-Score'] is not None else "None"
                            print(f"  {order_name} {regime_name:17s} {method:10s} k={k:2d}: "
                                  f"Eff={m['Eff']:.2f} GenRK={m['Gen-Reg-K']:.3f} GenRC={m['Gen-Reg-C']:.3f} "
                                  f"H={h_str} max_dL2={max(s['delta_l2'] for s in step_deltas):.2f}", flush=True)
                assert guard.weight_restored

    print("Phase 1.5 GPU 5 track completed!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
