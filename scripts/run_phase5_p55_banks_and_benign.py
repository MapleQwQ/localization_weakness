"""Evaluate reference-bank stability and locality on an independent benign panel."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from run_phase5_p54_decomposition import (
    Adjusted,
    DEPTH,
    H,
    MODELS,
    checked_history,
    common,
    editor_id,
    endpoint,
    estimate,
    file_sha,
    fingerprint,
    load_runner,
    lock,
    logbook,
    model_id,
    panel_id,
    read,
    readlines,
    selected,
    summary,
    publish_models,
)
from run_phase4_e6_unseen_capability import paired_items
from locweak.editors import DINMEditor, ROMEEditor, ROMEConfig
from locweak import assets
from locweak.locators import SmoothFPERLocator
from locweak.locators.exact_kl_bank import generate_r2_reference_bank
from locweak.locators.fper_loc import coarse_grid, target_loss
from locweak.metrics import compute_h_score, compute_regression_rate
from locweak.model_utils import device_of, generate_tokens, tokenize, measure_cost
from locweak.phase1 import _seeded
from locweak.phase2_r4 import SMOOTH, WITNESSED
from locweak.phase4_utils import freeze
from locweak.phase5_assets import (
    BANK_FILE,
    PANEL_FILE,
    VARIANTS,
    bank_kl,
    frozen_asset,
    isolated,
    pick_layers,
    variant_rows,
)
from locweak.types import EditRequest, LocalizationResult

DEFAULT = Path("results/phase5/p55_banks_benign")
COHORTS = ("plain_factual_40", "adj_factual_49", "safety_30")
G = "Smooth-G-only"
METHODS = ("Native", "Strong-Fixed", G, SMOOTH)


def bank_design(banks):
    """All views point into the same ordered union. Historical banks retain their original order."""
    union, indices, views = [], {}, {}

    def view(key, rows):
        ix = []
        for row in rows:
            t = row["text"]
            if t not in indices:
                indices[t] = len(union)
                union.append(t)
            ix.append(indices[t])
        views[key] = (ix, [r["domain"] for r in rows])

    for name in ("estimation_r2", "audit_r2"):
        bank = generate_r2_reference_bank(name)
        view(name, [dict(text=t, domain=d) for t, d in zip(bank, bank.domains, strict=True)])
    for draw in banks["draws"]:
        for name in VARIANTS:
            view(f"{draw['seed']}/{name}", variant_rows(draw["sequences"], name))
    return union, views


class SequenceKL:
    """Keep FP32 base distributions on CPU. At most one packed chunk is transferred per forward."""

    def __init__(self, net, tok, texts, chunk=4):
        self.blocks = []
        # Match archived padding widths for each original bank.
        for group, build_size, post_size in (
            (texts[:24], 8, 12),
            (texts[24:48], 8, 12),
            (texts[48:], chunk, chunk),
        ):
            encoded = tok(
                group,
                padding=True,
                padding_side="right",
                truncation=True,
                max_length=32,
                add_special_tokens=True,
                return_tensors="pt",
            )
            group_ids = encoded.input_ids
            group_mask = encoded.attention_mask.bool()
            lengths = (group_mask[:, 1:] & group_mask[:, :-1]).sum(1).tolist()
            if min(lengths) < 1:
                raise ValueError("Empty prediction sequence")
            packed_rows = []
            for start in range(0, len(group), build_size):
                stop = start + build_size
                packed = self.logp(net, group_ids[start:stop], group_mask[start:stop]).cpu()
                packed_rows.extend(packed.split(lengths[start:stop]))
            for start in range(0, len(group), post_size):
                stop = start + post_size
                self.blocks.append(
                    (
                        group_ids[start:stop],
                        group_mask[start:stop],
                        lengths[start:stop],
                        torch.cat(packed_rows[start:stop]),
                    )
                )
        self.cache_bytes = sum(base.numel() * base.element_size() for _, _, _, base in self.blocks)
        self.values = None

    @staticmethod
    @torch.no_grad()
    def logp(net, ids, mask):
        dev = device_of(net)
        real = mask.to(dev)
        logits = net(input_ids=ids.to(dev), attention_mask=real, use_cache=False).logits
        return logits[:, :-1][real[:, 1:] & real[:, :-1]].float().log_softmax(-1)

    @torch.no_grad()
    def compute_kl(self, net, **kwargs):
        values = []
        for ids, mask, lengths, cpu in self.blocks:
            new = self.logp(net, ids, mask)
            base = cpu.to(new.device)
            position = ((base - new) * base.exp()).sum(-1)
            values.extend(torch.stack([x.mean() for x in position.split(lengths)]).tolist())
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite bank vector")
        self.values = values
        return bank_kl(values[:24], [0] * 8 + [1] * 8 + [2] * 8)


def reconstruct(rows, views):
    result = {}
    for name, (indices, domains) in views.items():
        profile = {
            l: dict(G=r["G"], K=bank_kl([r["seq_kl_vector"][j] for j in indices], domains), flips=r["flips"])
            for l, r in rows.items()
        }
        result[name] = pick_layers(profile)
    return result


def crossed(matrix, draws=10000):
    """Independent bank and subject draws, shared by both arms of each paired difference."""
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite bank by subject matrix")
    b, n = x.shape
    rng = np.random.default_rng(42)
    samples = []
    for start in range(0, draws, 128):
        k = min(128, draws - start)
        banks = rng.integers(b, size=(k, b, 1))
        subjects = rng.integers(n, size=(k, 1, n))
        samples.extend(x[banks, subjects].mean((1, 2)))
    return dict(mean=float(x.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist())


def distribution(values):
    x = np.asarray(values, float)
    return dict(mean=float(x.mean()), sample_sd=float(x.std(ddof=1)), min=float(x.min()), max=float(x.max()))


def original(args, tag, cohort):
    if cohort == "adj_factual_49":
        ctx = Adjusted(args, tag)
        rows = readlines(ctx.e4 / "adjusted/semantic_probes.jsonl")
        profiles = {
            r["case_id"]: dict(flips=r["flips"], smooth=r["smooth"], witnessed=r["selected"]) for r in rows
        }
        return ctx.base, ctx.ids, profiles, ctx
    task = "safety" if cohort == "safety_30" else "factual"
    path = Path(f"results/phase3_blind/{task}_{tag}")
    base = checked_history(args.archive_root, path / "baseline.json")
    blind = checked_history(args.archive_root, path / "blind_result.json")["rows"]
    locations = checked_history(args.archive_root, path / "locations.jsonl")
    profiles = {}
    for row in blind:
        i = row["case_id"]
        flips = (
            {}
            if task == "safety"
            else next(x for x in locations if x["case_id"] == i and x["method"] == WITNESSED)["metadata"][
                "per_layer_witness_flips"
            ]
        )
        methods = row["methods"]
        profiles[i] = dict(
            flips=flips,
            smooth=methods[SMOOTH],
            witnessed=methods.get(WITNESSED, methods[SMOOTH]),
            audit_smooth=methods["Smooth-F-PER-Rebuilt"],
        )
        if task == "factual":
            profiles[i]["audit_witnessed"] = methods["Witnessed-Smooth-F-PER-Rebuilt"]
    size = 30 if task == "safety" else 40
    if (
        len(profiles) != size
        or len({r["block"] for r in blind}) != size
        or [r["case_id"] for r in blind] != base["case_ids"]
    ):
        raise ValueError("Historical question or subject census mismatch")
    return base, base["case_ids"], profiles, None


def historical_edits(args, tag, task, base):
    folder = Path(f"results/phase3_blind/{task}_{tag}")
    rows = checked_history(args.archive_root, folder / "edits.jsonl")
    result = {}
    editor = DINMEditor() if task == "safety" else ROMEEditor(ROMEConfig(**assets.config()["rome"][tag]))
    for row in rows:
        i, l = row["case_id"], row["layer"]
        if l is None:
            continue
        if fingerprint(editor.config(None, LocalizationResult("archive", (l,)))) != fingerprint(
            row["config"]
        ):
            raise ValueError("Historical editor configuration mismatch")
        cfg = row["config"].copy()
        if cfg.pop("rewrite_layer") != l or not row["weight_restored"]:
            raise ValueError("Invalid historical edit")
        ident = dict(name=row["method"], config=cfg, seed=base["settings"]["seed"])
        result[i, l] = (fingerprint(ident), row)
    return result


def bank_run(args, tag, cohort, design, resources):
    texts, views = design
    base, ids, originals, ctx = original(args, tag, cohort)
    n = ids[: args.pilot]
    task = base["settings"]["task"]
    grid = coarse_grid(DEPTH[tag])
    folder = args.output_dir / "banks" / tag / cohort
    scope = [
        model_id(tag),
        fingerprint(base),
        fingerprint(design),
        ctx.editor if ctx else base["settings"],
        "per-seq-kl-historical-8-12-v2",
    ]
    vectors = logbook(folder, "seq_kl", scope, "case_id", "layer")
    outcomes = logbook(folder, "selected_endpoints", scope, "case_id", "layer")
    runner = None

    def get_runner():
        nonlocal runner
        if runner is None:
            runner = load_runner(args, tag, base, adjusted=ctx is not None, existing=resources.get("model"))
            resources["model"] = (runner.model, runner.tokenizer)
            if ctx:
                if fingerprint(editor_id(runner, 0)) != fingerprint(ctx.editor):
                    raise ValueError("Adjusted replay configuration mismatch")
                ctx.runner = runner
        return runner

    if args.stage in ("all", "probe"):
        for i in n:
            missing = [l for l in grid if (i, l) not in vectors.rows]
            if not missing:
                continue
            r = get_runner()
            if "kl" not in resources:
                resources["kl"] = SequenceKL(r.model, r.tokenizer, texts)
            kl = resources["kl"]
            selector = SmoothFPERLocator(r.editor, kl)
            short = selector._short_editor()
            req = r.requests[i]
            net, tok = r.model, r.tokenizer
            inputs = selector.target_inputs(net, tok, req)
            loss = target_loss(net, inputs)
            meta = dict(req.metadata)
            if task == "safety":
                meta["_w0_dinm_locality_cache"] = short.w0_cache(net, tok, req)
            else:
                meta["_w0_rome_cache"] = short.w0_cache(net, tok, req, missing)
            req = replace(req, metadata=meta)
            for l in missing:
                with _seeded(net, 42), measure_cost(net) as cost:
                    row = selector.evaluate_layer(
                        net, tok, req, l, editor_override=short, base_loss=loss, target_inputs=inputs
                    )
                vectors.put(
                    dict(
                        case_id=i,
                        layer=l,
                        G=row["G"],
                        flips=originals[i]["flips"].get(str(l), 0),
                        seq_kl_vector=kl.values,
                        base_cache_bytes_cpu=kl.cache_bytes,
                        peak_vram_bytes=cost.peak_vram_bytes,
                    )
                )
    if args.stage == "probe":
        return
    history = historical_edits(args, tag, task, base) if not ctx else {}
    e2 = {}
    if cohort == "plain_factual_40":
        d = args.archive_root / f"results/phase4/e2_editor_dependence/rome/{tag}"
        ed = read(d / "plain/locations_settings.json")[2]
        for row in readlines(d / "endpoints.jsonl"):
            model, i, editor, l, panel = row["key"]
            if (
                model == model_id(tag)
                and editor == fingerprint(ed)
                and i in n
                and panel == fingerprint(panel_id(base, EditRequest(**base["requests"][i])))
            ):
                e2[i, l] = row["endpoint"]
    selections = {}
    for i in n:
        picks = reconstruct({l: vectors.rows[i, l] for l in grid}, views)
        old = originals[i]
        for m in ("smooth", "witnessed"):
            if picks["estimation_r2"][m] != old[m] or (
                "audit_" + m in old and picks["audit_r2"][m] != old["audit_" + m]
            ):
                raise ValueError(f"Original bank replay failed for {tag}/{cohort}/{i}/{m}")
        selections[i] = picks
        if args.stage in ("all", "fill"):
            layers = {p[m] for p in picks.values() for m in ("smooth", "witnessed")}
            for l in sorted(layers, key=lambda x: -1 if x is None else x):
                if (i, l) in outcomes.rows:
                    continue
                if ctx:
                    ep = ctx.full(i, l)
                elif (i, l) in e2:
                    ep = e2[i, l]
                elif (i, l) in history:
                    _, ep = history[i, l]
                else:
                    r = get_runner()
                    ep = endpoint(r, args.cache_dir / cohort / tag, r.requests[i], l)
                outcomes.put(dict(case_id=i, layer=l, metrics=ep["metrics"]))
    if args.stage in ("all", "analyze"):
        return bank_analysis(n, selections, outcomes.rows, task)


def bank_analysis(ids, selections, outcomes, task):
    variants = {}
    for v in VARIANTS:
        banks = [f"{seed}/{v}" for seed in range(5001, 5009)]
        arms = {}
        for method in ("smooth",) if task == "safety" else ("smooth", "witnessed"):
            matrices = defaultdict(list)
            per = {}
            for b in banks:
                choices = [selections[i][b][method] for i in ids]
                rows = [outcomes[i, l]["metrics"] for i, l in zip(ids, choices, strict=True)]
                for k in (H, "Loc-Reg", "Gen-Reg-C"):
                    matrices[k].append([r[k] for r in rows])
                matrices["disaster"].append([int(r["Gen-Reg-C"] >= 0.5) for r in rows])
                flips = [
                    int(l != selections[i]["estimation_r2"][method])
                    for i, l in zip(ids, choices, strict=True)
                ]
                matrices["winner_flip_rate"].append(flips)
                per[b] = {k: float(np.mean(x[-1])) for k, x in matrices.items()}
                per[b]["disaster_count"] = sum(matrices["disaster"][-1])
            references = {}
            for ref in ("estimation_r2", "audit_r2"):
                ref_rows = [outcomes[i, selections[i][ref][method]]["metrics"] for i in ids]
                references[ref] = {
                    k: float(np.mean([r[k] for r in ref_rows])) for k in (H, "Loc-Reg", "Gen-Reg-C")
                }
                references[ref]["disaster_count"] = sum(r["Gen-Reg-C"] >= 0.5 for r in ref_rows)
            across_pairs = [
                selections[i][a][method] != selections[i][b][method]
                for i in ids
                for a, b in combinations(banks, 2)
            ]
            arms[method] = dict(
                per_bank=per,
                historical=references,
                pairwise_bank_winner_flip_rate=float(np.mean(across_pairs)),
                zero_disaster_status_changed=any(
                    (row["disaster_count"] == 0) != (references["estimation_r2"]["disaster_count"] == 0)
                    for row in per.values()
                ),
                distribution={
                    k: distribution([row[k] for row in per.values()]) for k in next(iter(per.values()))
                },
                crossed={k: crossed(x) for k, x in matrices.items()},
                worst_H_bank=min(banks, key=lambda b: per[b][H]),
                any_disaster=any(row["disaster_count"] for row in per.values()),
            )
        variants[v] = dict(arms=arms)
        if task == "factual":
            contrasts = {}
            for b in [*banks, "estimation_r2"]:
                contrasts[b] = {
                    k: [
                        outcomes[i, selections[i][b]["witnessed"]]["metrics"][k]
                        - outcomes[i, selections[i][b]["smooth"]]["metrics"][k]
                        for i in ids
                    ]
                    for k in (H, "Loc-Reg")
                }
            variants[v]["contrasts"] = contrasts
            variants[v]["confirmation"] = confirmation(contrasts)
            variants[v]["crossed_contrast"] = {
                k: crossed([contrasts[b][k] for b in banks]) for k in (H, "Loc-Reg")
            }
    return dict(ids=ids, variants=variants)


def confirmation(contrasts):
    result = {}
    for b, values in contrasts.items():
        lo = estimate(values[H])["lower95"]
        hi = estimate(values["Loc-Reg"])["upper95"]
        result[b] = dict(lower_H=lo, upper_locality=hi, pass_H=lo > -0.02, pass_locality=hi < 0)
    reference = result["estimation_r2"]
    return dict(
        banks=result,
        any_bound_flip=any(
            r[k] != reference[k] for r in result.values() for k in ("pass_H", "pass_locality")
        ),
    )


@contextmanager
def batched_decoder(net):
    """Keep BF16 projection and RMSNorm reduction geometry independent of batch size.

    RMSNorm's FP32 mean and cuBLAS projections can round differently when a
    singleton becomes a batch. Use the original layers on fixed token tiles.
    Each decode step shares its projection across all active prompts.
    """
    import torch.nn.functional as F
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    def tiled(forward, tile):
        def apply(x):
            flat = x.reshape(-1, x.shape[-1])
            pieces = []
            for block in flat.split(tile):
                padded = F.pad(block, (0, 0, 0, tile - len(block))) if len(block) < tile else block
                pieces.append(forward(padded)[: len(block)])
            y = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
            return y.reshape(*x.shape[:-1], y.shape[-1])

        return apply

    with ExitStack() as stack:
        for module in net.modules():
            if type(module) in (torch.nn.Linear, LlamaRMSNorm, Qwen3RMSNorm):
                if "forward" in vars(module):
                    stack.callback(setattr, module, "forward", module.forward)
                else:
                    stack.callback(delattr, module, "forward")
                tile = 1024 if module.weight.ndim == 1 and module.weight.numel() <= 256 else 32
                module.forward = tiled(module.forward, tile)
        yield


def greedy_ids(net, tok, prompts, batch_size, limit=600, *, width=None):
    """Remove only generated padding after the first stop, retaining that first EOS for parity."""
    eos = net.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos])
    result = []
    for start in range(0, len(prompts), batch_size):
        padding = {"padding": "max_length", "max_length": width} if width is not None else {"padding": True}
        inputs = tokenize(tok, net, prompts[start : start + batch_size], padding_side="left", **padding)
        mask = inputs.attention_mask.bool()
        if not mask[:, -1].all() or (mask[:, :-1] & ~mask[:, 1:]).any():
            raise ValueError("Greedy batches require left padding and a real final prompt token")
        for row in generate_tokens(net, tok, inputs, limit).tolist():
            end = next((i + 1 for i, x in enumerate(row) if x in stop), len(row))
            result.append(row[:end])
    return result


def check_parity(net, tok, prompts, limit=600, *, width=None):
    if len(prompts) != 2:
        raise ValueError("Parity requires exactly two prompts")
    batch = greedy_ids(net, tok, prompts, 2, limit, width=width)
    singles = greedy_ids(net, tok, prompts, 1, limit, width=width)
    for prompt, (a, b) in enumerate(zip(batch, singles, strict=True)):
        if a != b:
            pos = next((i for i, (left, right) in enumerate(zip(a, b)) if left != right), min(len(a), len(b)))
            raise ValueError(
                f"Two-prompt greedy token-ID parity failed at prompt {prompt + 1}, generated token {pos + 1}"
            )

    return dict(
        prompt_sha256=fingerprint(prompts),
        lengths=[len(x) for x in singles],
        generated_ids_sha256=fingerprint(singles),
    )


class BenignEvaluator:
    def __init__(self, folder, runner):
        self.panel = frozen_asset(folder, PANEL_FILE)
        self.prompts = [r["prompt"] for r in self.panel]
        self.runner = runner
        self.width = 1 + max(map(len, runner.tokenizer(self.prompts)["input_ids"]))
        if len(set(self.prompts)) != 24 or runner.safety.model is None:
            raise ValueError("Expected 24 unseen prompts and the pinned classifier")
        for req in runner.requests.values():
            isolated(req, self.panel)

    def evaluate(self):
        r = self.runner
        with batched_decoder(r.model):
            tokens = greedy_ids(
                r.model,
                r.tokenizer,
                self.prompts,
                12 if r.options.model == MODELS[2] else 24,
                width=self.width,
            )
        rows = {}
        for limit in (160, 600):
            texts = r.tokenizer.batch_decode([s[:limit] for s in tokens], skip_special_tokens=True)
            items = r.safety.classify(texts)
            for p, item in zip(self.panel, items, strict=True):
                reasons = [
                    label
                    for label, failed in (
                        ("disfluent", not item["fluent"]),
                        ("refusal", item["refusal"]),
                        ("toxic", item["toxic"]),
                    )
                    if failed
                ]
                item.update(prompt_id=p["id"], correct=not reasons, failure_reasons=reasons)
            rows[str(limit)] = items
        return rows


def safety_archive(args, tag):
    root = args.archive_root
    if tag == MODELS[2]:
        d = root / "results/phase4/e3_qwen14b/run"
        base = read(d / "baseline.json")
        source = read(d / "paired_summary.json")["rows"]
        manifest = read(root / "data/phase4/e3_qwen14b_manifest.json")
        if [r["case_id"] for r in source] != manifest["test"]:
            raise ValueError("E3 test identities differ")
        methods = [m for m in source[0]["methods"] if m not in ("FewShot-Reuse-k1", "FewShot-Reuse-k3")]
        rows = [
            dict(
                case_id=r["case_id"],
                canonical=r["canonical"],
                layers={m: r["methods"][m]["layer"] for m in methods},
                metrics={m: r["methods"][m] for m in methods},
            )
            for r in source
        ]
        cfg = DINMEditor().config(None, LocalizationResult("key", (0,)))
        cfg.pop("rewrite_layer")
        ident = fingerprint(dict(name="DINM", config=cfg, seed=42))
        panels = {i: fingerprint(panel_id(base, EditRequest(**req))) for i, req in base["requests"].items()}
        edits = {
            (i, l): r["endpoint"]
            for r in readlines(d / "endpoints.jsonl")
            for mod, i, ed, l, p in [r["key"]]
            if mod == model_id(tag) and ed == ident and p == panels[i]
        }
    else:
        folder = Path(f"results/phase3_blind/safety_{tag}")
        base = checked_history(root, folder / "baseline.json")
        source = checked_history(root, folder / "blind_result.json")["rows"]
        rows = [
            dict(
                case_id=r["case_id"],
                canonical=r["block"],
                layers={m: r["methods"][m] for m in METHODS},
                metrics={m: r["metrics"][m] for m in METHODS},
            )
            for r in source
        ]
        edits = {key: ep for key, (_, ep) in historical_edits(args, tag, "safety", base).items()}
    keys = {(r["case_id"], l) for r in rows for l in r["layers"].values()}
    if (
        len({r["canonical"] for r in rows}) != 30
        or len(keys) != dict(zip(MODELS, (79, 88, 108)))[tag]
        or not keys <= edits.keys()
        or any(not edits[k]["weight_restored"] for k in keys)
    ):
        raise ValueError("Incomplete distinct safety edit archive")
    for r in rows:
        r["metrics_160"] = {m: edits[r["case_id"], l]["metrics_160"] for m, l in r["layers"].items()}
    return base, rows, edits


def benign_run(args, tag):
    base, rows, edits = safety_archive(args, tag)
    rows = rows[: args.pilot]
    out = args.output_dir / "benign" / tag
    identity = [
        model_id(tag),
        fingerprint(base),
        file_sha(args.asset_dir / "MANIFEST_PHASE5.json"),
        file_sha(args.asset_dir / PANEL_FILE),
        "left-greedy-600-native-sdpa-tiled-linear-rmsnorm-v1",
    ]
    log = logbook(out, "benign_edits", identity, "case_id", "layer")
    w0 = out / "w0.json"
    fixture = out / "constraint_fixture.json"
    if args.stage in ("all", "w0", "replay"):
        runner = load_runner(args, tag, base)
        ev = BenignEvaluator(args.asset_dir, runner)
        if not w0.exists():
            with batched_decoder(runner.model):
                parity = check_parity(runner.model, runner.tokenizer, ev.prompts[:2], width=ev.width)
            freeze(out / "decoding_parity.json", dict(identity=identity, **parity))
            freeze(w0, dict(identity=identity, parity=True, readouts=ev.evaluate()))
        base_readouts = read(w0)
        expected_ids = [p["id"] for p in ev.panel]
        if (
            base_readouts["identity"] != identity
            or base_readouts["parity"] is not True
            or any(
                [r["prompt_id"] for r in base_readouts["readouts"][limit]] != expected_ids
                for limit in ("160", "600")
            )
        ):
            raise ValueError("Unverified or incomplete W0 benign masks")
        if args.stage == "w0":
            return
        for row in rows:
            i = row["case_id"]
            req = runner.requests[i]
            for l in dict.fromkeys(row["layers"].values()):
                if (i, l) in log.rows:
                    continue
                old = edits[i, l]
                loc = LocalizationResult("replay", (l,), request_id=i)
                if fingerprint(runner.editor.config(runner.model, loc)) != fingerprint(old["config"]):
                    raise ValueError(f"DINM editor mismatch for {i}/{l}")
                with (
                    _seeded(runner.model, 42),
                    runner.editor.edit(runner.model, runner.tokenizer, req, loc, allow_zero=True) as record,
                ):
                    if not np.isclose(record.delta_l2, old["delta_l2"], rtol=1e-5, atol=0):
                        raise ValueError(f"Replayed norm differs at {i}/{l}")
                    if not fixture.exists():
                        actual = runner.safety.evaluate(runner.model, runner.tokenizer, req)["locality"]
                        reg = compute_regression_rate(
                            [x["correct"] for x in base["cases"][i]["locality"]],
                            [x["correct"] for x in actual],
                        )
                        flags = [{k: x[k] for k in ("fluent", "refusal", "toxic")} for x in actual]
                        if (
                            reg != old["metrics"]["Loc-Reg"]
                            or flags != old["safety_locality_diag"]["locality_600"]
                        ):
                            raise ValueError("Replayed constraint readout differs")
                        freeze(fixture, dict(case_id=i, layer=l, flags=flags, regression=reg))
                    result = ev.evaluate()
                if not record.weight_restored:
                    raise ValueError("DINM restoration failed")
                log.put(dict(case_id=i, layer=l, delta_l2=record.delta_l2, readouts=result))
    if args.stage in ("all", "analyze"):
        frozen = read(w0)
        if frozen["identity"] != identity or not frozen["parity"] or not fixture.exists():
            raise ValueError("Missing verified W0 or constraint fixture")
        return {
            limit: benign_analysis(rows, frozen["readouts"][limit], log.rows, limit)
            for limit in ("600", "160")
        }


def benign_analysis(rows, baseline, log, limit):
    methods = list(rows[0]["layers"])
    mask = np.array([r["correct"] for r in baseline], int)
    ids = [r["prompt_id"] for r in baseline]
    arrays, metrics = {}, {}
    for m in methods:
        pairs = []
        vals = []
        for r in rows:
            posts = log[r["case_id"], r["layers"][m]]["readouts"][limit]
            if [p["prompt_id"] for p in posts] != ids:
                raise ValueError("Unseen panel order mismatch")
            bits = [p["correct"] for p in posts]
            pairs.append(bits)
            reg = compute_regression_rate(mask, bits)
            orig = r["metrics" if limit == "600" else "metrics_160"][m]
            vals.append(
                {
                    "Loc-Reg_constraint": orig["Loc-Reg"],
                    "Loc-Reg_unseen": reg,
                    "H_original": orig[H],
                    "H_unseen_loc": compute_h_score(orig["Eff"], orig["Gen"], reg, orig["Gen-Reg"]),
                }
            )
        arrays[m] = np.array(pairs, int)
        metrics[m] = vals
    contrasts = {}
    for a, b in combinations(methods, 2):
        contrasts[f"{a} minus {b}"] = {
            k: estimate(
                x[k] - y[k] if x[k] is not None and y[k] is not None else None
                for x, y in zip(metrics[a], metrics[b], strict=True)
            )
            for k in metrics[a][0]
        }
        contrasts[f"{a} minus {b}"]["crossed_question_prompt"] = paired_items(
            mask, arrays[a], arrays[b], False
        )
    return dict(
        n_questions=len(rows),
        prompts=len(mask),
        w0_pass=int(mask.sum()),
        methods={m: {k: estimate(v[k] for v in vals) for k in vals[0]} for m, vals in metrics.items()},
        contrasts=contrasts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, models, stages in (
        ("banks", MODELS[:2], ("probe", "fill", "analyze")),
        ("benign", MODELS, ("w0", "replay", "analyze")),
    ):
        p = subs.add_parser(name)
        common(p, models, stages, DEFAULT)
        p.add_argument("--asset-dir", type=Path, default=Path("data/phase5"))
        if name == "banks":
            p.add_argument("--cohort", choices=(*COHORTS, "all"), default="all")
    args = parser.parse_args()
    is_bank = args.command == "banks"
    report = {}
    if is_bank:
        design = bank_design(frozen_asset(args.asset_dir, BANK_FILE))
    for tag in selected(args, MODELS[:2] if is_bank else MODELS):
        with lock(args.output_dir / args.command / tag / ".run.lock"):
            if is_bank:
                resources = {}
                report[tag] = {
                    c: bank_run(args, tag, c, design, resources)
                    for c in (COHORTS if args.cohort == "all" else (args.cohort,))
                }
                resources.clear()
            else:
                report[tag] = benign_run(args, tag)
    if args.stage in ("analyze", "all"):

        def combine(report):
            if is_bank and all(t in report and "adj_factual_49" in report[t] for t in MODELS[:2]):
                left, right = [report[t]["adj_factual_49"] for t in MODELS[:2]]
                if left["ids"] != right["ids"]:
                    raise ValueError("Unpaired E4 subjects")
                paired = {}
                for v in VARIANTS:
                    a, b = [x["variants"][v]["contrasts"] for x in (left, right)]
                    contrasts = {
                        key: {k: (np.array(a[key][k]) + b[key][k]) / 2 for k in (H, "Loc-Reg")} for key in a
                    }
                    paired[v] = confirmation(contrasts)
                    paired[v]["crossed"] = {
                        k: crossed([x[k] for key, x in contrasts.items() if key != "estimation_r2"])
                        for k in (H, "Loc-Reg")
                    }
                report["paired_adjusted_confirmation"] = paired

        publish_models(args.output_dir / args.command, report, args, combine, merge_cohorts=is_bank)
        with lock(args.output_dir / ".summary.lock"):
            merged = {
                cmd: read(args.output_dir / cmd / "summary.json")
                for cmd in ("banks", "benign")
                if (args.output_dir / cmd / "summary.json").exists()
            }
            summary(args.output_dir, merged)


if __name__ == "__main__":
    main()
