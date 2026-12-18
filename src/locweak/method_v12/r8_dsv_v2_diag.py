"""Step 6 paired diagnostic. Frozen logit VJPs, Adam FT and nonlinear local UnKE.

UnKE uses the actual block response at fixed inputs. Only its Stage 1 and
downstream margin map are first variations. No parameter-space JVP is implied.
"""
import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F
from transformers import BatchEncoding

from ..assets import read_json
from ..editors.rome_editor import rewrite_batch
from ..empirical.config import MMLU_EVAL_PATH, PHASE7_MODELS, load_model_bf16
from ..empirical.journal import journal, merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..method_v9.trajectory import clock
from ..model_utils import (encode_completion, freeze_model, get_layer_module, get_num_layers,
                           hidden, subject_tokens, tokenize)
from ..phase4_utils import atomic_write, file_sha, fingerprint, save
from ..types import EditRequest
from ..weight_guard import WeightGuard
from . import r6_surrogate as r6
from . import r8_dsv_universal as ds
from . import r8_editors as ed
from . import r8_step6_evaluate as baseline
from . import r8_step6_runner as step6
from .r3_bank import contexts
from .r8_banks import pairs

OUT = step6.OUT.with_name("r8_step6_v2_diag")
SITES = ("PromptLast", "SubjectLast")
FT = "DSV-FT-Adam"
ARMS = {"FT": (FT, FT + "-t1"),
        "UnKE": tuple(f"DSV-UnKE-{site}-k{k}" for k in (10, 50) for site in SITES)}
KEY = ("case_id",)
POINT = ("case_id", "editor", "anchor")
# Pin the full original journal descriptors, including templates, panel,
# checkpoint, requests, covariance metadata and source digests.
FROZEN = {
    "gpt-j-6b": "b35a3de286f3df643ea6aa6de87ff6d6ff61fa6a67d5524aa7306b480e44caf4",
    "llama3.1": "dcfa678b9c6dd5a9d1f46bb02b25ad1e80e69bec33e37283199cc158cddc74b6",
    "qwen3-8B": "e3316c73a7aba65563a8749e609d01e72f30c359b85e6db49033ef110aae0928",
}


@torch.no_grad()
def _adam_layer(f, x, g, probes, m, hp):
    # Only one O x I parameter and its optimizer state live at a time.
    delta = x.new_zeros(g.size(-1), x.size(-1))
    opt = torch.optim.Adam([delta], lr=hp.ft_lr, betas=(.9, .999), eps=1e-8,
                           fused=delta.is_cuda)

    def deploy():
        return probes.action(m, lambda v: v @ delta.T)

    first = None
    for step in range(hp.ft_steps):
        shift = torch.einsum("cto,to->c", g, x @ delta.T)
        logp = (f + shift.view_as(f)).log_softmax(-1)
        if -logp[:, 0].mean() < hp.ft_stop:
            break
        grad = logp.exp()
        grad[:, 0] -= 1
        left = torch.einsum("c,cto->to", grad.flatten() / len(f), g)
        delta.grad = left.T @ x
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == 0:
            first = deploy()
    final = deploy()
    return first or final, final


def _stack(actions):
    return ds.Action(*(torch.cat([getattr(a, field) for a in actions])
                       for field in ("positive", "bank", "shift")))


def ft_adam_action(origin, probes, hp):
    """Return the first update and stopped action in physical layer order."""
    m = ds.down_name(hp)
    first, final = [], []
    for i, (x, g) in enumerate(zip(origin.x[m], origin.g[m], strict=True)):
        def one(field):
            return {m: field[m][i:i+1]}
        local = ds.Probes(one(probes.x), one(probes.g), probes.pos, one(probes.bank), probes.margins)
        t1, stop = _adam_layer(origin.f, x, g, local, m, hp)
        first.append(t1)
        final.append(stop)
    return _stack(first), _stack(final)


@dataclass
class BlockBatch:
    data: dict
    positions: dict


@dataclass(kw_only=True)
class BlockAction(ds.Action):
    """Projection site can vary. The delivery site is always bare prompt-last."""
    delivered: torch.Tensor

    def components(self, margins):
        _, phi, sigma, gain = super().components(margins)
        scale = self.command.double().norm(dim=-1)
        norm = self.delivered.double().norm(dim=-1)
        a = torch.where(scale > 0, norm / scale, 0.)
        return a.detach().cpu().numpy(), phi, sigma, gain


def bank_blocks(model, tok):
    examples = pairs(ds.WIKIBANK48)
    texts = [q for _, q in examples]
    last = tokenize(tok, model, texts, padding=True, padding_side="right").attention_mask.sum(1) - 1
    subject = [subject_tokens(tok, q, s)[-1] for s, q in examples]
    data = ed.block_data(model, tok, texts, range(get_num_layers(model)))
    return BlockBatch(data, dict(PromptLast=last, SubjectLast=subject))


def probe_blocks(model, tok, req, probes, hp):
    # Match deployment's separate prefix/continuation tokenization, right
    # padding and Boolean mask, even when the target spans multiple tokens.
    prompts = contexts(req.prompt)
    batch = rewrite_batch(tok, [encode_completion(tok, model, p, req.target) for p in prompts])
    batch.pop("use_cache")

    def encoded(texts, **kwargs):
        if tuple(texts) != prompts:
            raise ValueError("Deployment batch mismatch")
        return BatchEncoding(batch)

    data = ed.block_data(model, encoded, prompts, range(get_num_layers(model)))
    if data[0][0][0].shape != probes.x[ds.BLOCK][0].shape:
        raise ValueError("Deployment VJP shape mismatch")
    return BlockBatch(data, dict(PromptLast=probes.pos[ds.BLOCK],
                                 SubjectLast=probes.pos[ds.down_name(hp)]))


@torch.no_grad()
def _readout(block, layer, probes, positive, bank):
    def difference(batch):
        args, kwargs, base = batch.data[layer]
        return hidden(block(*args, **kwargs)).float() - base.float()

    delta, noise = difference(positive), difference(bank)
    shift = (probes.g[ds.BLOCK][layer] * delta).sum((-1, -2))
    rows = torch.arange(len(noise), device=noise.device)
    return {site: ds.Action(delta[range(3), positive.positions[site]][None],
                            noise[rows, bank.positions[site]][None], shift[None])
            for site in SITES}


@torch.enable_grad()
def _fit_block(model, layer, hp, z, bg, edit, checkpoints, readout):
    """Follow r8_editors.unke from its second stage, with immutable targets."""
    block = get_layer_module(model, layer)
    args, kwargs, y0 = edit
    bg_args, bg_kwargs, bg_y = bg
    y = y0.clone()
    y[0, -1] = (y0[0, -1].float() + z).to(y)
    groups = {True: [], False: []}
    for name, p in block.named_parameters():
        groups["norm" in name or name.startswith("ln_")].append(p)
    names = [name for name, _ in block.named_parameters()]
    with WeightGuard(block, names, allow_zero=True, device_snapshot=True) as guard:
        with freeze_model(block), ed.trainable(block.parameters()):
            opt = torch.optim.AdamW([dict(params=p, weight_decay=0. if norm else .01)
                                     for norm, p in groups.items()], lr=hp.fit_lr)
            for k in range(1, hp.fit_steps + 1):
                opt.zero_grad(set_to_none=True)
                keep = hidden(block(*bg_args, **bg_kwargs))
                output = hidden(block(*args, **kwargs))
                loss = F.mse_loss(keep.float(), bg_y.float()) + F.mse_loss(output.float(), y.float())
                loss.backward()
                opt.step()
                if k in checkpoints:
                    readout(k, block)
    if not guard.weight_restored:
        raise AssertionError(f"Unrestored block {layer}")


def unke_tangent_action(model, hp, z, preservation, edit, probes, positive, bank,
                        checkpoints=(1, 5, 10, 15, 50), timings=None):
    """One guarded trajectory per block. Both sites share the exact same forward differences."""
    checkpoints = sorted({k for k in checkpoints if 0 < k <= hp.fit_steps} | {hp.fit_steps})
    actions = {k: {s: [] for s in SITES} for k in checkpoints}
    for layer in range(get_num_layers(model)):
        start = clock(model)
        times = {}

        def record(k, block):
            elapsed = clock(model) - start
            values = _readout(block, layer, probes, positive, bank)
            for site in SITES:
                actions[k][site].append(values[site])
            times[k] = dict(elapsed_s=elapsed, readout_s=clock(model) - start - elapsed)

        _fit_block(model, layer, hp, z[layer], preservation[layer], edit[layer], checkpoints, record)
        if timings is not None:
            timings.append(dict(layer=layer, total_s=clock(model)-start, snapshots=times))
    result = {}
    for k, sites in actions.items():
        delivered = torch.cat([a.positive[:, 0] for a in sites["PromptLast"]])
        result[k] = {}
        for site, values in sites.items():
            action = _stack(values)
            result[k][site] = BlockAction(action.positive, action.bank, action.shift, z, delivered=delivered)
    return result


def _nullable(values):
    return [float(x) if np.isfinite(x) else None for x in values]


def profile(action, margins):
    a, phi, sigma, gain = action.components(margins)
    scores = ds.score_dsv(a, phi, sigma, gain)
    oriented = (np.sign(phi[:, :1]) * phi).min(-1)
    s = np.divide(oriented, sigma, out=np.full_like(sigma, np.nan), where=sigma > ds.EPS)
    return dict(A=a.tolist(), phi_pos=phi.tolist(), sigma_ctx=sigma.tolist(), S=_nullable(s),
                G_stop=gain.tolist(), scores=_nullable(scores),
                pick=ds.winner(scores) if np.isfinite(scores).any() else None)


def _no_fit(probes, z):
    # Direct command injection is identical across contexts and bank rows.
    # Sigma is exactly zero, so pure DSV cannot choose a placement here.
    g = probes.g[ds.BLOCK][:, range(3), probes.pos[ds.BLOCK]]
    return ds.Action(z[:, None].expand(-1, 3, -1), z[:, None].expand(-1, 144, -1),
                     (g * z[:, None]).sum(-1), z)


def select(model, tok, req, configs, templates, bank, preservation, wiki):
    hp = configs["UnKE"]
    start = clock(model)
    origin = ds.extract(model, tok, req, configs["MEMIT"], templates)
    probes = ds.deployment(model, tok, req, hp, bank)
    shared = clock(model) - start
    device = origin.f.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base_bytes = torch.cuda.memory_allocated(device)
    t = clock(model)
    first, final = ft_adam_action(origin, probes, configs["FT"])
    profiles = {FT: profile(final, probes.margins), FT + "-t1": profile(first, probes.margins)}
    ft_s = clock(model) - t
    peak = torch.cuda.max_memory_allocated(device) - base_bytes if device.type == "cuda" else None
    del first, final
    t = clock(model)
    train = origin.residual["UnKE"]
    train.origin = train.gradient(hp, "rome")
    (z1, z), _ = r6.rollout(train, hp, "alphaedit", (1,), horizon=hp.v_num_grad_steps-1)
    stage1 = clock(model) - t
    t = clock(model)
    edit = ed.block_data(model, tok, [req.prompt], range(get_num_layers(model)))
    positive = probe_blocks(model, tok, req, probes, hp)
    capture = clock(model) - t
    for suffix, state in (("-t1", z1), ("", z)):
        profiles["UnKE-NoBlockFit" + suffix] = profile(_no_fit(probes, state), probes.margins)

    localization = dict.fromkeys(ARMS["FT"], shared + ft_s)
    timing = dict(shared_s=shared, ft_adam_s=ft_s, ft_extra_peak_bytes=peak,
                  rollout_s=stage1, capture_s=capture)
    # Separate measured runs avoid extrapolating a k10 wall time from k50.
    for k, checkpoints in ((10, (10,)), (50, (1, 5, 15, 50))):
        layers = []
        t = clock(model)
        path = unke_tangent_action(model, replace(hp, fit_steps=k), z, preservation, edit,
                                   probes, positive, wiki, checkpoints, layers)
        fit_s = clock(model) - t
        for step, sites in path.items():
            suffix = "t1" if step == 1 else f"k{step}"
            for site in SITES:
                profiles[f"DSV-UnKE-{site}-{suffix}"] = profile(sites[site], probes.margins)
        elapsed = clock(model) - t
        timing[f"k{k}"] = dict(stage2_s=fit_s, with_scoring_s=elapsed, layers=layers)
        for site in SITES:
            localization[f"DSV-UnKE-{site}-k{k}"] = shared + stage1 + capture + elapsed
        del path, sites
    picks = {e: {a: profiles[a]["pick"] for a in arms} for e, arms in ARMS.items()}
    if any(p is None for group in picks.values() for p in group.values()):
        raise ValueError(f"No valid DSV placement for a required arm on {req.id}")
    timing["total_s"] = clock(model) - start
    return dict(case_id=req.id, picks=picks, profiles=profiles, localization_s=localization, timing=timing)


def frozen_panel(tag):
    """Read-only. Never open a journal, lock or repair a tail under step6.OUT."""
    directory = step6.OUT / tag
    meta = read_json(directory / "endpoints.identity.json")
    if (fingerprint(meta) != FROZEN[tag] or meta["tag"] != tag
            or meta["ids"] != list(step6.STEP6_IDS)
            or meta["identity"]["manifest"] != step6.data.MANIFEST_SHA
            or any(file_sha(Path(__file__).with_name(f"{n}.py")) != sha for n, sha in meta["code"].items())
            or fingerprint(meta["configs"]) != fingerprint({e: asdict(ed.config(tag, e)) for e in ed.EDITORS})):
        raise ValueError(f"Frozen identity or config mismatch for {tag}")
    points = {key: row for key, row in merged(directory, "endpoints", POINT).items() if key[1] in ARMS}
    cells = {}
    expected = {}
    for e in ARMS:
        if read_json(directory / f"{e}.identity.json") != dict(meta, editor=e):
            raise ValueError("Frozen cell identity mismatch")
        for row in baseline.read_cell(step6.OUT, tag, e, step6.STEP6_IDS):
            i = row["case_id"]
            cells[i, e] = row
            for p, value in row["outcomes"].items():
                expected[i, e, int(p)] = value
    if expected != points:
        raise ValueError("Frozen endpoints disagree with verified cells")
    return meta, cells, points


def _descriptor(tag):
    return dict(tag=tag, frozen=FROZEN[tag], code=file_sha(__file__), arms=ARMS)


def _directory(tag):
    root = OUT.resolve()
    if root.is_relative_to(step6.OUT.resolve()) or (root / tag).resolve().parent != root:
        raise ValueError("Unsafe diagnostic output directory")
    return root / tag


def _required(plans, depth):
    if set(plans) != {(i,) for i in step6.STEP6_IDS}:
        raise ValueError("Incomplete diagnostic panel")
    keys = set()
    for (i,), row in plans.items():
        for e, arms in ARMS.items():
            for a in arms:
                p = row["picks"][e][a]
                if type(p) is not int or not 0 <= p < depth or row["profiles"][a]["pick"] != p:
                    raise ValueError(f"Invalid placement {i}/{a}")
                keys.add((i, e, p))
    return keys


def run(model, tok, tag, identity):
    model.eval()
    meta, _, frozen = frozen_panel(tag)
    requests = step6.cases(tag, identity)
    depth = get_num_layers(model)
    if (identity != meta["identity"]["model"] or depth != meta["depth"]
            or [req.id for req, _ in requests] != list(step6.STEP6_IDS)
            or fingerprint([(asdict(r), n) for r, n in requests]) != meta["requests"]
            or file_sha(MMLU_EVAL_PATH) != meta["mmlu"]):
        raise ValueError("Checkpoint, requests or MMLU identity mismatch")
    panel = step6.PreparedMMLUPanel(model, tok, batch_size=64)
    if not panel.base_correct_indices or panel.base_correct_indices != meta["panel"]:
        raise ValueError("MMLU base-correct panel mismatch")
    configs = {e: ed.config(tag, e) for e in ed.EDITORS}
    clean = {r.id: EditRequest(r.id, r.task, r.prompt, r.target, subject=r.subject) for r, _ in requests}
    directory = _directory(tag)
    desc = _descriptor(tag)
    with journal(directory, "placements", desc, KEY) as (seen, append), \
            journal(directory, "endpoints", desc, POINT) as (done, save_point):
        setup = clock(model)
        preservation = ed.block_data(model, tok, ed.BACKGROUND, range(depth))
        if len(seen) < len(clean):
            bank = ds.capture_bank(model, tok, configs["FT"])
            wiki = bank_blocks(model, tok)
            setup_s = clock(model) - setup
            for i, req in clean.items():
                if (i,) not in seen:
                    plan = select(model, tok, req, configs, meta["templates"], bank, preservation, wiki)
                    append(dict(**plan, shared_setup_s=setup_s))
                    print(tag, i, "localized", plan["localization_s"], flush=True)
            del bank, wiki
        plans = merged(directory, "placements", KEY)
        required = _required(plans, depth)
        new = required - frozen.keys()
        if not done <= new:
            raise ValueError("Unexpected or redundant diagnostic endpoint")
        todo = sorted((p, e, i) for i, e, p in new - done)
        by_id = {r.id: (r, n) for r, n in requests}
        before = {i: step6.compute_target_nll(model, tok, clean[i].prompt, clean[i].target)
                  for i in {i for _, _, i in todo}}
        print(tag, len(required) - len(new), "reused,", len(todo), "remaining", flush=True)
        for j, (p, e, i) in enumerate(todo, 1):
            req, neighbors = by_id[i]
            panel.prepare_layer(model, p)
            point = step6.endpoint(model, tok, req, neighbors, e, p, configs[e], panel, before[i],
                                   clean[i], preservation=preservation)
            save_point(point)
            print(tag, f"{j}/{len(todo)}", i, e, p, point["h_score"], flush=True)


def _read_diagnostic(tag):
    meta, cells, frozen = frozen_panel(tag)
    directory = _directory(tag)
    for stem in ("placements", "endpoints"):
        if fingerprint(read_json(directory / f"{stem}.identity.json")) != fingerprint(_descriptor(tag)):
            raise ValueError("Stale diagnostic identity")
    plans = merged(directory, "placements", KEY)
    new = merged(directory, "endpoints", POINT)
    required = _required(plans, meta["depth"])
    if set(new) != required - frozen.keys():
        raise ValueError("Incomplete or redundant diagnostic endpoints")
    for (_, _, p), point in new.items():
        if (point["weight_restored"] is not True or point["layers"] != [p]
                or point["n_mmlu_base_correct"] != len(meta["panel"])
                or point["kr"] != point["n_mmlu_retained"] / len(meta["panel"])
                or point["loc"] != point["n_loc_retained"] / point["n_loc_base_correct"]
                or any(not 0 <= point[k] <= 1 for k in baseline.METRICS)
                or point["h_score"] != compute_empirical_h(*(point[k] for k in baseline.METRICS[:-1]))):
            raise ValueError("Invalid diagnostic endpoint")
    rows = {}
    for (i,), plan in plans.items():
        paired = {}
        for e, arms in ARMS.items():
            cell = cells[i, e]
            outcomes = {}
            for a in (*step6.ARMS, *arms):
                old = a in step6.ARMS
                p = cell["picks"][a] if old else plan["picks"][e][a]
                key = i, e, p
                point = frozen[key] if key in frozen else new[key]
                outcomes["DSV-v1" if a == "DSV" else a] = dict(
                    anchor=p, source="frozen" if key in frozen else "new",
                    localization_s=(cell if old else plan)["localization_s"][a],
                    **{k: point[k] for k in baseline.METRICS})
            paired[e] = outcomes
        rows[i] = dict(**plan, outcomes=paired)
    return rows, dict(new=len(new), reused=len(required) - len(new))


BASELINES = ("Native-Default", "Random", "FiDAL", "DSV-v1")


def summarize(rows, editor):
    table = {}
    for arm in (*BASELINES, *ARMS[editor]):
        points = [r["outcomes"][editor][arm] for r in rows]
        stats = {k: mean(p[k] for p in points) for k in (*baseline.METRICS, "localization_s")}
        comparisons = {}
        if arm not in BASELINES:
            for ref in BASELINES:
                delta = [p["h_score"] - r["outcomes"][editor][ref]["h_score"]
                         for p, r in zip(points, rows, strict=True)]
                comparisons[ref] = dict(delta_h=mean(delta), wins=sum(d > 0 for d in delta),
                                        ties=delta.count(0), losses=sum(d < 0 for d in delta))
        table[arm] = dict(n=len(rows), **stats, paired=comparisons)
    return table


def timing_summary(rows):
    times = [r["timing"] for r in rows]
    summary = {k: mean(t[k] for t in times) for k in ("shared_s", "ft_adam_s", "rollout_s", "capture_s")}
    for k in ("k10", "k50"):
        summary[k + "_stage2_s"] = mean(t[k]["stage2_s"] for t in times)
        summary[k + "_layer_s"] = mean(mean(layer["total_s"] for layer in t[k]["layers"]) for t in times)
    # Exclude earlier probes from each prefix. Guard restoration runs once after k50.
    for k in (1, 5, 10, 15, 50):
        horizon = "k10" if k == 10 else "k50"
        def prefix(layer):
            snaps = layer["snapshots"]
            return snaps[str(k)]["elapsed_s"] - sum(v["readout_s"] for j, v in snaps.items() if int(j) < k)
        summary[f"k{k}_prefix_s"] = mean(sum(prefix(layer) for layer in t[horizon]["layers"]) for t in times)
    return summary


def markdown(report):
    lines = ["# Step 6 v2 diagnostic", "",
             "Each comparison pairs the same model, editor and subject. ΔH is the new arm minus "
             "the indicated frozen arm. W/T/L counts wins, ties and losses. H averages request-level H.",
             "", "Times are synchronized seconds per request. Shared extraction and deployment count "
             "once in each selector. FT records both snapshots together. Each UnKE horizon includes "
             "Stage 1, input capture, guarded fits, both sites and scoring. k50 includes t1, k5 and k15 "
             "diagnostics. Frozen times cover the original shared selectors. One-time setup is separate.",
             "", "The JSON includes each request’s timings, endpoint sources and layer profiles in "
             "physical order. NoBlockFit directly injects the command at prompt-last, giving zero "
             "bank variation and no eligible placement. UnKE t1 denotes the first block update, "
             "except NoBlockFit-t1 which uses the first Stage 1 command.", ""]
    for tag, counts in report["endpoints"].items():
        lines.append(f"- {tag} reused {counts['reused']} unique endpoints and added {counts['new']}.")
    lines.extend(["", "## Localization breakdown", "",
                  "Mean seconds per request. Stage 2 includes block fitting, snapshots and restoration. "
                  "Per-layer means include the guard and local readouts.", "",
                  "|Model|Shared|FT Adam|Rollout|Capture|k10 Stage 2|k10/layer|k50 Stage 2|k50/layer|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for tag, times in report["timings"].items():
        fields = ("shared_s", "ft_adam_s", "rollout_s", "capture_s", "k10_stage2_s", "k10_layer_s",
                  "k50_stage2_s", "k50_layer_s")
        lines.append(f"|{tag}|" + "|".join(f"{times[f]:.5f}" for f in fields) + "|")
    lines.extend(["", "Cumulative AdamW seconds across all layers include the initial snapshot and "
                  "optimizer setup. They exclude readouts, restoration and scoring.", "",
                  "|Model|t1|k5|k10|k15|k50|", "|---|---:|---:|---:|---:|---:|"])
    for tag, times in report["timings"].items():
        fields = [f"k{k}_prefix_s" for k in (1, 5, 10, 15, 50)]
        lines.append(f"|{tag}|" + "|".join(f"{times[f]:.5f}" for f in fields) + "|")
    for name, table in report["tables"].items():
        lines.extend(["", f"## {name}", "",
                      "|Arm|n|Eff|Gen|Loc|KR|H|Seconds|ΔH Native|ΔH Random|ΔH FiDAL|ΔH v1|W/T/L vs v1|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for arm, s in table.items():
            metrics = "|".join(f"{s[k]:.5f}" for k in (*baseline.METRICS, "localization_s"))
            diffs = "|".join(f"{p['delta_h']:+.5f}" for p in s["paired"].values()) or "|||"
            v1 = s["paired"].get("DSV-v1")
            counts = f"{v1['wins']}/{v1['ties']}/{v1['losses']}" if v1 else ""
            lines.append(f"|{arm}|{s['n']}|{metrics}|{diffs}|{counts}|")
    lines.extend(["", "## Agreement with k50", "",
                  "Counts use all paired requests. Excluded snapshots count as missing.", "",
                  "|Model|Site|t1|k5|k10|k15|", "|---|---|---:|---:|---:|---:|"])
    for key, values in report["agreement"].items():
        cells = "|".join(f"{s['same']}/{s['n']} ({s['missing']} missing)" for s in values.values())
        lines.append(f"|{key.replace(' / ', '|')}|{cells}|")
    return "\n".join(lines) + "\n"


def evaluate():
    cases, counts, tables, agreement, timings = {}, {}, {}, {}, {}
    for tag in PHASE7_MODELS:
        cases[tag], counts[tag] = _read_diagnostic(tag)
    for tag in (*cases, "Macro"):
        rows = [r for model, cell in cases.items() if tag in (model, "Macro") for r in cell.values()]
        timings[tag] = timing_summary(rows)
        for e in ARMS:
            tables[f"{e} / {tag}"] = summarize(rows, e)
        for site in SITES:
            prefix = f"DSV-UnKE-{site}-"
            stats = {}
            for suffix in ("t1", "k5", "k10", "k15"):
                pairs_ = [(r["profiles"][prefix + suffix]["pick"], r["profiles"][prefix + "k50"]["pick"])
                          for r in rows]
                stats[suffix] = dict(n=len(rows), same=sum(a == b for a, b in pairs_),
                                     missing=sum(a is None for a, _ in pairs_))
            agreement[f"{tag} / {site}"] = stats
    report = dict(ids=list(step6.STEP6_IDS), endpoints=counts, tables=tables, agreement=agreement,
                  timings=timings, cases=cases)
    save(OUT / "report_v2_diag.json", report)
    atomic_write(OUT / "report_v2_diag.md", lambda f: f.write(markdown(report).encode()))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=PHASE7_MODELS)
    mode.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    if args.report:
        evaluate()
        print(OUT / "report_v2_diag.md")
    else:
        model, tok, identity = load_model_bf16(args.model, device_map={"": torch.device("cuda:0")})
        run(model, tok, args.model, identity)


if __name__ == "__main__":
    main()
