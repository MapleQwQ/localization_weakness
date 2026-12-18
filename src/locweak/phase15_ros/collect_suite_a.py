"""Phase 15 Suite A: Zero-edit forward-only capture for WikiBank48 ROS-Unit-AllL,
operator-specificity controls (PlainKey, RandomDir, ShuffledDual, SwappedEditor),
r-ROME duals, and live GPU timing/VRAM benchmarks on authorized Dev-100.

Usage:
    python -m locweak.phase15_ros.collect_suite_a --model gpt-j-6b --device cuda:0
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import torch

from ..dsv_prod.bank import WIKIBANK24_A, WIKIBANK24_B, WIKIBANK48, contexts as bank_contexts
from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..method_v9 import data, trajectory as tr
from ..method_v11.panels import DEV_80_IDS, FACTS, PILOT_20_IDS
from ..model_utils import get_num_layers, module_hook, subject_tokens, tokenize
from ..phase4_utils import atomic_write
from .core import (
    ContextFactor,
    orient_positive,
    plain_key_dual,
    random_unit_duals,
    shuffled_duals,
)
from .r_rome_editor import extract_r_rome_dual

OUT_DIR = ROOT / "results/phase15_ros/suite_a"
DEV100_IDS = sorted(set(DEV_80_IDS) | set(PILOT_20_IDS), key=int)
TIMING_N = 10
SEEDS = (0, 1, 2, 3, 4)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def capture_prompt_keys(
    model,
    tokenizer,
    pairs: list[tuple[str, str]],
    depth: int,
) -> torch.Tensor:
    """Capture subject-last MLP down_proj input keys [N, L, d_ff] in float32 (forward-only)."""
    positions = [subject_tokens(tokenizer, prompt, subject)[-1] for subject, prompt in pairs]
    inputs = tokenize(
        tokenizer,
        model,
        [prompt for _, prompt in pairs],
        padding=True,
        padding_side="right",
    )
    rows = torch.arange(len(pairs), device=inputs.input_ids.device)
    pos_t = torch.tensor(positions, device=inputs.input_ids.device)
    captured: dict[int, torch.Tensor] = {}

    with ExitStack() as stack:
        for l in range(depth):
            def _hook(module, args, layer=l):
                captured[layer] = args[0][rows.to(args[0].device), pos_t.to(args[0].device)].detach().float()

            stack.enter_context(module_hook(tr.down(model, l), _hook, pre=True))
        model(**inputs, use_cache=False)

    return torch.stack([captured[l] for l in range(depth)], dim=1)  # [N, L, d_ff]


@torch.no_grad()
def build_wikibank_factors(model, tokenizer, depth: int, device: torch.device):
    """Capture 48x3 unedited WikiBank48 keys once and build ContextFactors per layer."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    t0 = perf_counter()

    # Batched in chunks of 24 prompts (8 entities x 3 contexts) to keep VRAM minimal
    all_pairs: list[tuple[str, str]] = []
    for subj, bare in WIKIBANK48:
        for q in bank_contexts(bare):
            all_pairs.append((subj, q))

    chunks = []
    batch_size = 24
    for start in range(0, len(all_pairs), batch_size):
        chunks.append(capture_prompt_keys(model, tokenizer, all_pairs[start : start + batch_size], depth))
    flat = torch.cat(chunks, dim=0)  # [144, L, d_ff]
    keys = flat.view(len(WIKIBANK48), 3, depth, -1)  # [48, 3, L, d_ff]

    factors_48 = [ContextFactor.build(keys[:, :, l, :]) for l in range(depth)]
    n_a = len(WIKIBANK24_A)
    assert n_a == 24 and len(WIKIBANK24_B) == 24
    factors_24a = [ContextFactor.build(keys[:n_a, :, l, :]) for l in range(depth)]
    factors_24b = [ContextFactor.build(keys[n_a:, :, l, :]) for l in range(depth)]

    _sync(device)
    elapsed = perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    return (
        factors_48,
        factors_24a,
        factors_24b,
        {"wikibank48_time_s": elapsed, "wikibank48_peak_vram_mb": peak_mb},
    )


@torch.no_grad()
def preload_all_duals(model, tokenizer, tag: str, depth: int):
    """Extract exact W0 duals for ROME, r-ROME, and Single-Layer AlphaEdit across Dev-100."""
    hp_rome = data.load_hparams(tag, "rome")
    hp_ae = data.load_hparams(tag, "alphaedit")
    rome_caches = {i: tr.w0_cache(model, tokenizer, FACTS[i], "rome", hp_rome)["keys"] for i in DEV100_IDS}
    ae_caches = {i: tr.w0_cache(model, tokenizer, FACTS[i], "alphaedit", hp_ae)["keys"] for i in DEV100_IDS}

    duals = {ed: {i: {} for i in DEV100_IDS} for ed in ("rome", "r_rome", "alphaedit")}
    gamma_stats: dict[str, list[float]] = {i: [] for i in DEV100_IDS}

    for l in range(depth):
        for i in DEV100_IDS:
            rk = rome_caches[i].pop(l)
            try:
                d_rome = tr.extract_editor_dual(
                    model, tokenizer, FACTS[i], l, "rome", hp_rome, {"keys": {l: rk}}
                )
            except ValueError as exc:
                if str(exc) != "Singular ROME projection":
                    raise
                d_rome = torch.zeros_like(rk[0])
            try:
                d_rrome = extract_r_rome_dual(rk, l, hp_rome)
            except ValueError:
                d_rrome = torch.zeros_like(rk[0])

            k_avg = torch.stack(rk).mean(0).float()
            # gamma = d_rrome / d_rome = (k0^T u) / (k_avg^T u) = 1 / (d_rome^T k_avg)
            denom = float(torch.dot(d_rome.float(), k_avg))
            gamma_stats[i].append(1.0 / denom if abs(denom) > 1e-8 else float("nan"))

            ak = ae_caches[i].pop(l)
            d_ae = tr.extract_editor_dual(
                model, tokenizer, FACTS[i], l, "alphaedit", hp_ae, {"keys": {l: ak}}
            )
            duals["rome"][i][l] = d_rome.float()
            duals["r_rome"][i][l] = d_rrome.float()
            duals["alphaedit"][i][l] = d_ae.float()

    return duals, gamma_stats


def _eval_dual_bundle(
    pos_keys: torch.Tensor,  # [3, d_ff]
    d: torch.Tensor,  # [d_ff]
    f48: ContextFactor,
    f24a: ContextFactor,
    f24b: ContextFactor,
) -> dict:
    """Compute exact projections, negative spillovers, and covariance denominators for one dual."""
    p = (pos_keys @ d).tolist()
    p_oriented = orient_positive(p)
    neg48 = (f48.bare_neg @ d).abs()
    neg24a = (f24a.bare_neg @ d).abs()
    neg24b = (f24b.bare_neg @ d).abs()
    ctrls = f48.sigma_controls(d)
    return {
        "pos_raw": p,
        "pos": p_oriented,
        "neg_wiki48_max": float(neg48.max()),
        "neg_wiki48_p95": float(torch.quantile(neg48, 0.95)),
        "neg_wiki24a_max": float(neg24a.max()),
        "neg_wiki24b_max": float(neg24b.max()),
        "sigma_wiki48": float(f48.sigma(d)),
        "sigma_wiki24a": float(f24a.sigma(d)),
        "sigma_wiki24b": float(f24b.sigma(d)),
        "sigma_iso_raw": float(ctrls["iso_raw"]),
        "sigma_iso_trace": float(ctrls["iso_trace"]),
        "sigma_diag": float(ctrls["diag"]),
        "dual_norm": float(d.norm()),
    }


def _eval_batch_duals(
    pos_keys: torch.Tensor,  # [3, d_ff]
    duals_b: torch.Tensor,  # [K, d_ff]
    f48: ContextFactor,
) -> list[dict]:
    """Evaluate K random/shuffled duals in one vectorized batch."""
    p_mat = duals_b @ pos_keys.T  # [K, 3]
    neg_max = (duals_b @ f48.bare_neg.T).abs().max(dim=-1).values  # [K]
    sigmas = f48.sigma(duals_b)  # [K]
    out = []
    for k in range(duals_b.size(0)):
        p = p_mat[k].tolist()
        out.append(
            {
                "pos_raw": p,
                "pos": orient_positive(p),
                "neg_wiki48_max": float(neg_max[k]),
                "sigma_wiki48": float(sigmas[k]),
            }
        )
    return out


@torch.no_grad()
def benchmark_live_ros(
    model,
    tokenizer,
    tag: str,
    depth: int,
    device: torch.device,
    factors_48: list[ContextFactor],
) -> dict:
    """Measure live standalone wall-clock time and peak VRAM for ROS-Unit-AllL (WikiBank48)."""
    hp_rome = data.load_hparams(tag, "rome")
    hp_ae = data.load_hparams(tag, "alphaedit")
    sample_ids = DEV100_IDS[:TIMING_N]
    # Warmup 1 request
    warm_fact = FACTS[sample_ids[0]]
    warm_pairs = [(warm_fact.subject, q) for q in bank_contexts(warm_fact.prompt)]
    _ = capture_prompt_keys(model, tokenizer, warm_pairs, depth)
    _sync(device)

    results = {}
    for editor, hp in (("rome", hp_rome), ("r_rome", hp_rome), ("alphaedit", hp_ae)):
        fwd_times, dual_times, score_times, total_times, peaks = [], [], [], [], []
        for cid in sample_ids:
            fact = FACTS[cid]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _sync(device)
            t0 = perf_counter()
            pairs = [(fact.subject, q) for q in bank_contexts(fact.prompt)]
            pos_keys = capture_prompt_keys(model, tokenizer, pairs, depth)  # [3, L, d_ff]
            _sync(device)
            t1 = perf_counter()

            # Compute editor dual across all L layers (using editor's exact key cache)
            base_ed = "rome" if editor in ("rome", "r_rome") else "alphaedit"
            cache = tr.w0_cache(model, tokenizer, fact, base_ed, hp)
            d_list = []
            for l in range(depth):
                if editor == "r_rome":
                    d = extract_r_rome_dual(cache["keys"][l], l, hp)
                else:
                    d = tr.extract_editor_dual(model, tokenizer, fact, l, base_ed, hp, cache)
                d_list.append(d.float())
            _sync(device)
            t2 = perf_counter()

            # Score all L layers via ROS-Unit-AllL (WikiBank48)
            best_l, best_r = 0, -1e30
            for l in range(depth):
                d = d_list[l]
                p = pos_keys[:, l, :] @ d
                if float(p[0]) < 0:
                    p = -p
                if float(p[0]) <= 0:
                    continue
                sig = float(factors_48[l].sigma(d))
                if sig <= 0:
                    continue
                b = float((factors_48[l].bare_neg @ d).abs().max())
                a = float(p.min())
                r = min(a - 0.5, 0.5 - b) / sig
                if r > best_r:
                    best_r = r
                    best_l = l
            _sync(device)
            t3 = perf_counter()
            fwd_times.append(t1 - t0)
            dual_times.append(t2 - t1)
            score_times.append(t3 - t2)
            total_times.append(t3 - t0)
            peaks.append(torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0)
            _ = best_l

        results[editor] = {
            "n_requests": len(sample_ids),
            "forward_gen3_s": sum(fwd_times) / len(fwd_times),
            "dual_all_layers_s": sum(dual_times) / len(dual_times),
            "scoring_all_layers_s": sum(score_times) / len(score_times),
            "total_standalone_s": sum(total_times) / len(total_times),
            "peak_vram_mb": max(peaks),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=tuple(PHASE7_MODELS.keys()))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, tokenizer, identity = load_model_bf16(args.model, device_map={"": args.device})
    depth = get_num_layers(model)

    print(f"[{args.model}] Building WikiBank48 factors ({depth} layers)...", flush=True)
    f48, f24a, f24b, bank_meta = build_wikibank_factors(model, tokenizer, depth, device)
    print(f"[{args.model}] WikiBank48 done in {bank_meta['wikibank48_time_s']:.2f}s "
          f"(peak {bank_meta['wikibank48_peak_vram_mb']:.0f} MiB)", flush=True)

    print(f"[{args.model}] Preloading ROME, r-ROME, and AlphaEdit duals for Dev-100...", flush=True)
    duals, gamma_stats = preload_all_duals(model, tokenizer, args.model, depth)

    print(f"[{args.model}] Capturing Dev-100 Gen3 positive keys & evaluating all ROS controls...", flush=True)
    pos_keys_by_id: dict[str, torch.Tensor] = {}
    for cid in DEV100_IDS:
        fact = FACTS[cid]
        pairs = [(fact.subject, q) for q in bank_contexts(fact.prompt)]
        pos_keys_by_id[cid] = capture_prompt_keys(model, tokenizer, pairs, depth)  # [3, L, d_ff]

    for editor in ("rome", "r_rome", "alphaedit"):
        swap_ed = "alphaedit" if editor in ("rome", "r_rome") else "rome"
        out_path = OUT_DIR / f"{args.model}_{editor}.jsonl"
        lines = []
        for cid in DEV100_IDS:
            pk = pos_keys_by_id[cid]  # [3, L, d_ff]
            layers_out = {}
            for l in range(depth):
                pk_l = pk[:, l, :]  # [3, d_ff]
                d = duals[editor][cid][l]
                d_swap = duals[swap_ed][cid][l]
                d_plain = plain_key_dual(pk_l[0])
                d_rand = random_unit_duals(pk_l[0], args.model, editor, cid, l, SEEDS)
                d_shuf = shuffled_duals(d, args.model, editor, cid, l, SEEDS)

                layers_out[str(l)] = {
                    "own": _eval_dual_bundle(pk_l, d, f48[l], f24a[l], f24b[l]),
                    "swapped": _eval_dual_bundle(pk_l, d_swap, f48[l], f24a[l], f24b[l]),
                    "plain_key": _eval_dual_bundle(pk_l, d_plain, f48[l], f24a[l], f24b[l]),
                    "random_dir": _eval_batch_duals(pk_l, d_rand, f48[l]),
                    "shuffled_dual": _eval_batch_duals(pk_l, d_shuf, f48[l]),
                }
            row = {
                "model": args.model,
                "editor": editor,
                "case_id": cid,
                "layers": layers_out,
            }
            if editor == "r_rome":
                row["gamma_r_over_rome"] = gamma_stats[cid]
            lines.append(json.dumps(row))
        text = ("\n".join(lines) + "\n").encode("utf-8")
        atomic_write(out_path, lambda s, t=text: s.write(t))
        print(f"[{args.model}] Wrote {out_path} ({len(lines)} rows)", flush=True)

    print(f"[{args.model}] Benchmarking live standalone latency & VRAM...", flush=True)
    timing = benchmark_live_ros(model, tokenizer, args.model, depth, device, f48)
    meta = {
        "model": args.model,
        "depth": depth,
        "checkpoint": identity,
        "n_dev100": len(DEV100_IDS),
        "wikibank48": bank_meta,
        "timing": timing,
    }
    meta_text = json.dumps(meta, indent=2).encode("utf-8")
    atomic_write(OUT_DIR / f"{args.model}_meta.json", lambda s, t=meta_text: s.write(t))
    print(f"[{args.model}] Suite A COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
