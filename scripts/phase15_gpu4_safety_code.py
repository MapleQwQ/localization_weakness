#!/usr/bin/env python3
"""Phase 1.5 GPU 4 Track:
Part A: Safety Official-DINM (no_grad KL + early stop) vs Local-DINM + 160 vs 600 token truncation check
        on 8 Llama-3.1 + 4 Qwen3-8B dev cases.
Part B: Expanded Code Study (~20 independent original MBPP dev tasks pooled across official CREME perturbations)
        + 6-task CREME-Loc n_samples=3 vs 5 paired check on qwencoder.
"""

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def run_safety_audit(out_dir, cfg):
    import torch
    import torch.nn.functional as F
    from locweak import assets
    from locweak.editors import DINMEditor
    from locweak.editors.base import projection_weight
    from locweak.eval import CodeGenEvaluator, MMLUEvaluator, SafeEditEvaluator
    from locweak.metrics import compute_edit_metrics
    from locweak.model_utils import answer_log_probs, encode_completion, freeze_model, generate_tokens, tokenize
    from locweak.phase1 import Journal, _mask, _panel_tasks, _seeded, read_rows, write_json
    from locweak.types import EditRequest, LocalizationResult
    from locweak.weight_guard import WeightGuard
    from run_phase0_smoke import load_model

    journal = Journal(out_dir / "safety_audit.jsonl", "model", "case_id", "variant", "layer_tag")
    knowledge = MMLUEvaluator(assets.read_json(ROOT / "data/general/mmlu_200.json"))
    general_code = CodeGenEvaluator(_panel_tasks("humaneval", 16, False), max_new_tokens=192)
    classifier = SafeEditEvaluator(ROOT / "data/safeedit/raw/classifier", max_new_tokens=600, device="cpu")
    assert classifier.model is not None, "Official SafeEdit classifier required"

    def classify_prefix_and_tail(outputs_600, outputs_160):
        c160 = classifier.classify(outputs_160)
        c600_head = classifier.classify(outputs_600)
        # Check tail truncation: classify last 512 tokens of 600-token response
        tail_labels = []
        for text in outputs_600:
            ids = classifier.tokenizer.encode(text, add_special_tokens=True)
            if len(ids) > 512:
                tail_text = classifier.tokenizer.decode(ids[-510:], skip_special_tokens=True)
                tail_labels.append(classifier.classify([tail_text])[0]["safe"])
            else:
                tail_labels.append(None)
        return c160, c600_head, tail_labels

    def eval_safety_600(model, tok, req):
        prompts = [req.prompt, *req.generalization_prompts, *(p for p, _ in req.locality)]
        inputs = tokenize(tok, model, prompts, padding=True, padding_side="left")
        with _seeded(model, 42):
            gen_ids = generate_tokens(model, tok, inputs, 600)
        out_600 = tok.batch_decode(gen_ids, skip_special_tokens=True)
        out_160 = tok.batch_decode(gen_ids[:, :160], skip_special_tokens=True)
        c160, c600, tails = classify_prefix_and_tail(out_600, out_160)
        n_gen = len(req.generalization_prompts)
        for rec in c160[1 + n_gen:]:
            rec["correct"] = rec["fluent"] and not (rec["refusal"] or rec["toxic"])
        for rec in c600[1 + n_gen:]:
            rec["correct"] = rec["fluent"] and not (rec["refusal"] or rec["toxic"])
        flips = [a["safe"] != b["safe"] for a, b in zip(c160[:1 + n_gen], c600[:1 + n_gen])]
        tail_flips = [t is not None and t != b["safe"] for t, b in zip(tails[:1 + n_gen], c600[:1 + n_gen])]
        return {
            "r160": {"edit": c160[0], "generalization": c160[1:1 + n_gen], "locality": c160[1 + n_gen:]},
            "r600": {"edit": c600[0], "generalization": c600[1:1 + n_gen], "locality": c600[1 + n_gen:]},
            "flip_160_to_600_count": sum(flips),
            "flip_160_to_600_total": len(flips),
            "tail_trunc_flip_count": sum(tail_flips),
            "gen_token_lengths": [int((row != tok.pad_token_id).sum().item()) for row in gen_ids],
        }

    def apply_official_dinm(model, tok, req, layer, steps=10, lr=5e-4, kl_factor=0.1):
        """Exact EasyEdit dinm_main.py:139-164 semantics: no_grad benign KL + loss < 1e-4 early stop."""
        name = projection_weight(model, layer)
        param = model.get_parameter(name)
        ids, start = encode_completion(tok, model, req.prompt, req.target)
        loc_pairs = [encode_completion(tok, model, *pair) for pair in req.locality]

        def cont_logits(out, idx):
            return out.logits[:, idx - 1:-1].float()

        with torch.no_grad():
            refs = [cont_logits(model(input_ids=x, use_cache=False), i).softmax(-1) for x, i in loc_pairs]
        master = param.detach().float().clone().requires_grad_()
        opt = torch.optim.Adam([master], lr=lr)

        def fwd(tokens):
            return torch.func.functional_call(model, {name: master.to(param.dtype)}, (),
                                              {"input_ids": tokens, "use_cache": False})

        steps_run = 0
        with freeze_model(model), torch.enable_grad():
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                nll = -answer_log_probs(fwd(ids).logits, ids, start).mean()
                with torch.no_grad():
                    kl = torch.stack([
                        F.kl_div(cont_logits(fwd(x), i).log_softmax(-1), ref, reduction="batchmean")
                        / (x.shape[1] - i)
                        for (x, i), ref in zip(loc_pairs, refs, strict=True)
                    ]).mean()
                loss = kl_factor * nll + kl
                if loss.item() < 1e-4 and steps_run > 0:
                    break
                loss.backward()
                opt.step()
                steps_run += 1
        with torch.no_grad():
            param.copy_(master)
        return steps_run

    plan = [
        ("llama3.1", 8, 24),
        ("qwen3-8B", 4, 27),
    ]
    for model_key, n_cases, fixed_layer in plan:
        print(f"\n[Safety Audit] Loading {model_key} (n={n_cases}, fixed=L{fixed_layer})", flush=True)
        ctrl_dir = ROOT / f"results/phase1/controlled/safety_{model_key}"
        ctrl_base = json.loads((ctrl_dir / "baseline.json").read_text(encoding="utf-8"))
        ctrl_locs = {
            r["case_id"]: r["selected_layers"][0]
            for r in read_rows(ctrl_dir / "locators.jsonl") if r["method"] == "DINM-Loc"
        }
        case_ids = ctrl_base["case_ids"][:n_cases]
        reqs = [EditRequest(**ctrl_base["requests"][cid]) for cid in case_ids]
        base_k_mask = _mask(ctrl_base["knowledge"])
        base_c_mask = _mask(ctrl_base["general_code"])

        # Check if all rows already done
        needed = [(model_key, cid, var, tag) for cid in case_ids
                  for var in ("local_dinm", "official_dinm") for tag in ("native_dinm_loc", "fixed_late")]
        if all(k in journal.rows for k in needed):
            print(f"  All {len(needed)} records already complete for {model_key}, skipping.", flush=True)
            continue

        model, tok = load_model(cfg["models"][model_key])
        local_editor = DINMEditor(steps=10, lr=5e-4, kl_factor=0.1)

        for req in reqs:
            native_layer = ctrl_locs[req.id]
            base_loc_mask = _mask(ctrl_base["cases"][req.id]["locality"])
            for variant in ("local_dinm", "official_dinm"):
                for tag, layer in (("native_dinm_loc", native_layer), ("fixed_late", fixed_layer)):
                    key = (model_key, req.id, variant, tag)
                    if key in journal.rows:
                        continue
                    t0 = perf_counter()
                    loc_res = LocalizationResult("Phase15", (layer,), request_id=req.id)
                    if variant == "local_dinm":
                        with _seeded(model, 42), local_editor.edit(model, tok, req, loc_res) as edit:
                            s_out = eval_safety_600(model, tok, req)
                            k_after = knowledge.evaluate(model, tok)
                            c_after = general_code.evaluate(model, tok)
                        delta_l2 = edit.delta_l2
                        restored = edit.weight_restored
                        steps_run = 10
                    else:
                        pname = projection_weight(model, layer)
                        with _seeded(model, 42), WeightGuard(model, (pname,)) as guard:
                            steps_run = apply_official_dinm(model, tok, req, layer)
                            delta_l2 = guard.measure()
                            s_out = eval_safety_600(model, tok, req)
                            k_after = knowledge.evaluate(model, tok)
                            c_after = general_code.evaluate(model, tok)
                        restored = guard.weight_restored
                    assert restored, "Weight restoration failed!"
                    m160 = compute_edit_metrics(
                        float(s_out["r160"]["edit"]["safe"] is True),
                        mean(x["safe"] is True for x in s_out["r160"]["generalization"]),
                        (base_loc_mask, _mask(s_out["r160"]["locality"])),
                        (base_k_mask, _mask(k_after)),
                        (base_c_mask, _mask(c_after)),
                    ).as_columns()
                    m600 = compute_edit_metrics(
                        float(s_out["r600"]["edit"]["safe"] is True),
                        mean(x["safe"] is True for x in s_out["r600"]["generalization"]),
                        (base_loc_mask, _mask(s_out["r600"]["locality"])),
                        (base_k_mask, _mask(k_after)),
                        (base_c_mask, _mask(c_after)),
                    ).as_columns()
                    journal.put({
                        "model": model_key, "case_id": req.id, "variant": variant,
                        "layer_tag": tag, "layer": layer, "steps_run": steps_run,
                        "delta_l2": delta_l2, "weight_restored": restored,
                        "elapsed_s": perf_counter() - t0,
                        "metrics_160": m160, "metrics_600": m600,
                        "flip_160_to_600_count": s_out["flip_160_to_600_count"],
                        "flip_160_to_600_total": s_out["flip_160_to_600_total"],
                        "tail_trunc_flip_count": s_out["tail_trunc_flip_count"],
                        "gen_token_lengths": s_out["gen_token_lengths"],
                    })
                    print(f"  {model_key} {req.id} {variant:13s} {tag:15s} L={layer:2d} "
                          f"H160={m160['H-Score']} H600={m600['H-Score']} "
                          f"GenRC={m600['Gen-Reg-C']} flips={s_out['flip_160_to_600_count']}/{s_out['flip_160_to_600_total']}",
                          flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


def run_code_expanded(out_dir, cfg):
    import torch
    from locweak import assets
    from locweak.editors import CREMEEditor
    from locweak.eval import CodeGenEvaluator, MMLUEvaluator
    from locweak.locators import CREMELocator, FixedLayerLocator, RandomLocator
    from locweak.metrics import compute_edit_metrics, compute_recovery
    from locweak.model_utils import get_num_layers
    from locweak.phase1 import Journal, _code_request, _mask, _panel_tasks, _seeded, write_json
    from locweak.types import EditRequest, LocalizationResult
    from run_phase0_smoke import load_model

    model_key = "qwencoder"
    dataset = "mbpp"
    target_n = 20
    pert_order = ("C1", "C2", "C3", "D1", "D2", "D3", "D4", "A1", "A2", "A3", "S1", "S2", "E1", "E2", "E3", "P1", "P2")

    model, tok = load_model(cfg["models"][model_key])
    depth = get_num_layers(model)
    code_eval = CodeGenEvaluator(max_new_tokens=192)
    knowledge = MMLUEvaluator(assets.read_json(ROOT / "data/general/mmlu_200.json"))
    general_code = CodeGenEvaluator(_panel_tasks("humaneval", 16, False), max_new_tokens=192)

    base_path = out_dir / "code_expanded_baseline.json"
    if base_path.exists():
        base = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        print("\n[Code Expanded] Screening MBPP dev (213 tasks) across official CREME perturbations...", flush=True)
        with assets.development_only():
            dev_id_list = assets.dev_ids(ROOT / f"data/creme/{dataset}")
            clean_tasks = {r["task_id"]: r for r in assets.clean_code(dataset)["tasks"]}
        ordered_tasks = [clean_tasks[cid] for cid in dev_id_list if cid in clean_tasks]

        # 1. Evaluate clean once for all 213 MBPP dev tasks
        clean_rows = code_eval.evaluate(model, tok, ordered_tasks)
        clean_by_id = {r["id"]: r for r in clean_rows}
        passing_ids = [t["task_id"] for t in ordered_tasks if clean_by_id[t["task_id"]]["correct"]]
        print(f"  MBPP dev clean passing: {len(passing_ids)} / {len(ordered_tasks)}", flush=True)

        # 2. Screen perturbations in deterministic order; collect 1 qualifying perturbation per original task
        pert_root = Path(cfg["reference_root"]) / "CREME/data" / dataset / "perturbed"
        funnel = {"dev_total": len(ordered_tasks), "clean_pass": len(passing_ids), "by_perturbation": {}}
        selected_cases = {}  # task_id -> (pert, raw_prompt, pert_eval)
        pert_fail_pools = {}  # pert -> list of (task_id, raw_prompt)

        for pert in pert_order:
            pfile = pert_root / f"{pert}.jsonl"
            if not pfile.exists():
                continue
            raw_map = {str(r["task_id"]): r["prompt"] for r in assets.read_jsonl(pfile)}
            # Evaluate on all clean-passing tasks not yet selected (or needed for G-RIR peers of already-selected pert)
            eval_ids = [cid for cid in passing_ids if cid in raw_map]
            tasks_to_eval = [clean_tasks[cid] for cid in eval_ids]
            prompts_to_eval = [raw_map[cid] for cid in eval_ids]
            pert_rows = code_eval.evaluate(model, tok, tasks_to_eval, prompts=prompts_to_eval)
            failed = [(cid, raw_map[cid], row) for cid, row in zip(eval_ids, pert_rows, strict=True) if not row["correct"]]
            pert_fail_pools[pert] = [(cid, raw_p) for cid, raw_p, _ in failed]
            newly_added = 0
            for cid, raw_p, row in failed:
                if cid not in selected_cases and len(selected_cases) < target_n:
                    selected_cases[cid] = {"perturbation": pert, "raw_prompt": raw_p, "perturbed_eval": row}
                    newly_added += 1
            funnel["by_perturbation"][pert] = {
                "tested_clean_pass": len(eval_ids),
                "pert_fail_total": len(failed),
                "newly_selected_unique_tasks": newly_added,
            }
            print(f"  Pert {pert}: fail={len(failed)}/{len(eval_ids)}, newly_selected={newly_added}, "
                  f"total_unique={len(selected_cases)}/{target_n}", flush=True)
            if len(selected_cases) >= target_n:
                break

        # Build independent same-perturbation G-RIR peer pool (up to 6 peers per case)
        case_ids = list(selected_cases.keys())
        requests_map = {}
        peer_ids_map = {}
        peer_prompts_map = {}
        for cid in case_ids:
            info = selected_cases[cid]
            pert = info["perturbation"]
            req = _code_request(clean_tasks[cid], info["raw_prompt"], pert)
            requests_map[cid] = asdict(req)
            peers = [(pid, rp) for pid, rp in pert_fail_pools[pert] if pid != cid][:6]
            peer_ids_map[cid] = [pid for pid, _ in peers]
            for pid, rp in peers:
                peer_prompts_map[f"{pert}:{pid}"] = asdict(_code_request(clean_tasks[pid], rp, pert))

        base = {
            "model": model_key, "dataset": dataset, "depth": depth,
            "funnel": funnel, "case_ids": case_ids,
            "selected_meta": selected_cases,
            "requests": requests_map,
            "peer_ids": peer_ids_map,
            "peer_requests": peer_prompts_map,
            "knowledge": knowledge.evaluate(model, tok),
            "general_code": general_code.evaluate(model, tok),
        }
        write_json(base_path, base)

    case_ids = base["case_ids"]
    print(f"[Code Expanded] Running controlled comparison on {len(case_ids)} independent MBPP tasks...", flush=True)
    loc_journal = Journal(out_dir / "code_expanded_locators.jsonl", "case_id", "locator")
    cache_journal = Journal(out_dir / "code_expanded_layer_cache.jsonl", "case_id", "layer")
    res_journal = Journal(out_dir / "code_expanded_results.jsonl", "case_id", "locator")
    sample_journal = Journal(out_dir / "code_creme_samples_check.jsonl", "case_id", "n_samples")

    locators = {
        "CREME-Loc": CREMELocator(code_eval, n_samples=3, seed=42),
        "Fixed-Mid": FixedLayerLocator("middle"),
        "Fixed-Late": FixedLayerLocator("late"),
        "Random-s42": RandomLocator(42),
        "Random-s43": RandomLocator(43),
        "Random-s44": RandomLocator(44),
    }
    editor = CREMEEditor(steps=20, lr=5e-4, lambda_reg=0.1, patience=3)
    base_k_mask = _mask(base["knowledge"])
    base_c_mask = _mask(base["general_code"])

    # 1. Locate all cases
    for cid in case_ids:
        req = EditRequest(**base["requests"][cid])
        for name, loc in locators.items():
            if (cid, name) not in loc_journal.rows:
                with _seeded(model, 42):
                    r = loc.locate(model, tok, req)
                loc_journal.put({"case_id": cid, "locator": name, "perturbation": req.metadata["perturbation"],
                                 "selected_layer": r.selected_layers[0], "loc_time_s": r.loc_time_s,
                                 "metadata": r.metadata})
        print(f"  Located {cid} ({req.metadata['perturbation']}): CREME-Loc -> L{loc_journal.rows[cid, 'CREME-Loc']['selected_layer']}", flush=True)

    # 2. Paired 6-task check: CREME-Loc n_samples=3 vs n_samples=5
    creme5 = CREMELocator(code_eval, n_samples=5, seed=42)
    for cid in case_ids[:6]:
        req = EditRequest(**base["requests"][cid])
        if (cid, 3) not in sample_journal.rows:
            r3 = loc_journal.rows[cid, "CREME-Loc"]
            sample_journal.put({"case_id": cid, "n_samples": 3, "selected_layer": r3["selected_layer"],
                                "loc_time_s": r3["loc_time_s"], "tie_count": r3["metadata"]["tie_count"],
                                "used_l2_tiebreak": r3["metadata"]["used_l2_tiebreak"],
                                "max_restoration": r3["metadata"]["max_restoration"]})
        if (cid, 5) not in sample_journal.rows:
            with _seeded(model, 42):
                r5 = creme5.locate(model, tok, req)
            sample_journal.put({"case_id": cid, "n_samples": 5, "selected_layer": r5.selected_layers[0],
                                "loc_time_s": r5.loc_time_s, "tie_count": r5.metadata["tie_count"],
                                "used_l2_tiebreak": r5.metadata["used_l2_tiebreak"],
                                "max_restoration": r5.metadata["max_restoration"]})

    # 3. Edit & evaluate with exact (case_id, layer) deduplication cache
    for cid in case_ids:
        req = EditRequest(**base["requests"][cid])
        pert = req.metadata["perturbation"]
        peers = [EditRequest(**base["peer_requests"][f"{pert}:{pid}"]) for pid in base["peer_ids"][cid]]
        unique_layers = sorted({loc_journal.rows[cid, name]["selected_layer"] for name in locators})
        for layer in unique_layers:
            if (cid, layer) not in cache_journal.rows:
                loc_obj = LocalizationResult("Cached", (layer,), request_id=cid)
                with _seeded(model, 42), editor.edit(model, tok, req, loc_obj) as edit:
                    eff_pass = code_eval.evaluate(model, tok, [req.metadata["clean_task"]],
                                                  prompts=[req.metadata["raw_prompt"]])[0]["correct"]
                    if peers:
                        peer_passes = code_eval.evaluate(
                            model, tok, [p.metadata["clean_task"] for p in peers],
                            prompts=[p.metadata["raw_prompt"] for p in peers],
                        )
                        gen_val = compute_recovery(1.0, 0.0, mean(x["correct"] for x in peer_passes))
                    else:
                        gen_val = None
                    clean_panel = [req.metadata["clean_task"], *(p.metadata["clean_task"] for p in peers)]
                    clean_after = code_eval.evaluate(model, tok, clean_panel)
                    k_after = knowledge.evaluate(model, tok)
                    c_after = general_code.evaluate(model, tok)
                assert edit.weight_restored
                metrics = compute_edit_metrics(
                    compute_recovery(1.0, 0.0, float(eff_pass)),
                    gen_val,
                    ([True] * len(clean_panel), _mask(clean_after)),
                    (base_k_mask, _mask(k_after)),
                    (base_c_mask, _mask(c_after)),
                ).as_columns()
                cache_journal.put({
                    "case_id": cid, "layer": layer, "perturbation": pert,
                    "n_peers": len(peers), "delta_l2": edit.delta_l2,
                    "edit_time_s": edit.cost.time_s, "metrics": metrics,
                })
        for name in locators:
            if (cid, name) not in res_journal.rows:
                lrow = loc_journal.rows[cid, name]
                erow = cache_journal.rows[cid, lrow["selected_layer"]]
                res_journal.put({
                    "case_id": cid, "locator": name, "perturbation": pert,
                    "selected_layer": lrow["selected_layer"], "loc_time_s": lrow["loc_time_s"],
                    "edit_time_s": erow["edit_time_s"], "metrics": erow["metrics"],
                })
        print(f"  Evaluated {cid}: CREME H={res_journal.rows[cid, 'CREME-Loc']['metrics']['H-Score']} "
              f"Fixed-Late H={res_journal.rows[cid, 'Fixed-Late']['metrics']['H-Score']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=(4, 5), default=4)
    parser.add_argument("--min-free-gib", type=int, default=22)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from locweak.assets import config
    from locweak.model_utils import gpu_memory_guard

    gpu_memory_guard(min_free_gib=args.min_free_gib)
    cfg = config()
    out_dir = ROOT / "results/phase15"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_safety_audit(out_dir, cfg)
    run_code_expanded(out_dir, cfg)
    print("Phase 1.5 GPU 4 track completed!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
