"""Phase 11 ROS verification. Run once per model, then run the offline analysis.

python -m locweak.method_v11.ros_verify --mode collect --model gpt-j-6b --device cuda:0
python -m locweak.method_v11.ros_verify --mode analyze
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from ..editors.rome_editor import _load_proxy_factor
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..mech_v10 import statistics as stats
from ..mech_v10.observables import margins
from ..method_v9 import data, trajectory as tr
from ..method_v9.pilot_runner import atomic, writer
from ..model_utils import encode_completion, get_num_layers, module_hook, subject_tokens
from ..phase4_utils import fingerprint
from . import analyze_v11 as r1, observables_v11, probes_v11, run_v11, scores
from .panels import (CAL_20_IDS, DEV_80_IDS, FACTS, FRESH_20_IDS, PILOT_20_IDS,
                     REP_38_NON_DONOR_IDS, REP_60_IDS)

OUT = run_v11.OUT / "ros_verify"
DEV100 = sorted(set(DEV_80_IDS) | set(PILOT_20_IDS), key=int)
PANELS = dict(dev80=DEV_80_IDS, rep60=REP_60_IDS, rep38=REP_38_NON_DONOR_IDS,
              fresh20=FRESH_20_IDS, pilot20=PILOT_20_IDS, dev100=DEV100,
              non_gptj_dev80=DEV_80_IDS)
GENERIC_PREFIX_1 = "In an encyclopedia entry, "
GENERIC_PREFIX_2 = "According to published records, "
CONTEXTS = {"ctx": [0, 1, 3], "gen3": [0, 1, 2], "gen2": [0, 1]}
SEEDS = range(5)
SF = "Strong-Fixed"
FINITE = "SF-FiniteSigma"
GEN = "ROS-Gen3-NoNeg"
BG = "ROS-BgROME"
METRICS = r1.METRICS
NI_MARGIN = -0.005


def contexts(fact):
    return dict(bare=fact.prompt, gp1=GENERIC_PREFIX_1 + fact.prompt,
                gp2=GENERIC_PREFIX_2 + fact.prompt,
                para=probes_v11.paraphrase(fact.relation_id, fact.subject))


def audit_overlap():
    """Evaluator prompts are used only for this post-hoc, all-pairs audit."""
    splits = data.load_splits()
    rows = splits["calibration"] + splits["dev100"]
    if len(rows) != 120 or {r["id"] for r in rows} != set(FACTS):
        raise ValueError("Unexpected audit panel")

    def normal(s):
        return " ".join(s.casefold().split())

    prompts = {normal(p) for r in rows for p in r["generalization_prompts"] if p.strip()}
    result = {}
    for kind in ("gp1", "gp2"):
        queries = {i: normal(contexts(f)[kind]) for i, f in FACTS.items()}
        result[kind] = dict(n=len(queries), exact=[i for i, q in queries.items() if q in prompts],
                            substring=[i for i, q in queries.items()
                                       if any(p in q or q in p for p in prompts)])
    return result


def random_negatives(case_id, seed):
    """Hash-rank the closed bank without replacement. Same pair across cells."""
    def key(donor):
        return sha256(f"{case_id}|random-neg|{seed}|{donor}".encode()).digest()
    return sorted(CAL_20_IDS, key=key)[:2]


def donor_indices(case_id, cal_margins):
    return [CAL_20_IDS.index(d["source_id"]) for d in probes_v11.negatives(case_id, cal_margins)]


def shuffled_duals(d, model, editor, case_id, layer):
    indices = []
    for seed in SEEDS:
        raw = sha256(f"{model}|{editor}|{case_id}|{layer}|shuffle|{seed}".encode()).digest()
        rng = torch.Generator().manual_seed(int.from_bytes(raw[:8], "big"))
        indices.append(torch.randperm(d.numel(), generator=rng))
    return d[torch.stack(indices).to(d.device)]


def orient(pos):
    return [-v for v in pos] if pos[0] < 0 else pos


def positive(x):
    return x is not None and math.isfinite(x) and x > 0


def radius(pos, sigma, neg=None, *, unit=False):
    """pos is the chosen subset, already oriented (or kept physical for shuffles)."""
    if not positive(pos[0]) or not positive(sigma):
        return None
    a = min(pos)
    if unit:
        return (a - .5 if neg is None else min(a - .5, .5 - neg)) / sigma
    return a / sigma if neg is None else (a - neg) / (2 * sigma)


def original(pos):
    return [pos[0], pos[1], pos[3]]


def best(rank, values):
    valid = [l for l in rank if values[l] is not None and math.isfinite(values[l])]
    return max(valid, key=values.get) if valid else rank[0]


@dataclass
class Factor:
    x: torch.Tensor
    trace: torch.Tensor
    per_cal: torch.Tensor
    diag: torch.Tensor

    @classmethod
    def build(cls, keys):
        x, trace = scores.covariance_factor(keys)
        squares = x.square()
        return cls(x, trace, squares.view_as(keys).mean((1, 2)), .9 * squares.mean(0) + .1 * trace)

    def variance(self, d):
        """Accept one dual or a batch of row duals. Last output axis indexes CAL."""
        # Use the same matrix-vector product and norm reduction as Round 1.
        z2 = (self.x @ d if d.ndim == 1 else d @ self.x.T).square()
        s = z2.unflatten(-1, (len(self.per_cal), -1)).mean(-1)
        norm2 = d.dot(d) if d.ndim == 1 else d.square().sum(-1)
        variance = .9 * z2.mean(-1) + .1 * self.trace * norm2
        return variance, s

    def controls(self, d):
        return self.trace.sqrt() * d.norm(), (self.diag @ d.square()).sqrt()


def sigma_bg(chol, d, ridge):
    """empirical.covariance._factor stores L for C + ridge I, never the inverse.

    For row duals use ||d L||² - ridge ||d||². Accumulate the subtraction in
    double precision. The regularized system is not the background moment.
    """
    projected = d.to(chol.dtype) @ chol
    total = projected.double().square().sum(-1)
    correction = ridge * d.double().square().sum(-1)
    if (total < correction - 1e-5 * (total + correction)).any():
        raise ValueError("Negative background quadratic form, check factor and ridge")
    return (total - correction).clamp_min(0).sqrt()


def background(tag, duals, depth):
    # AlphaEdit uses only null_u. Its basis cannot specify a full moment.
    hp = data.load_hparams(tag, "rome")
    directory = Path(hp.proxy_mom2_cache)
    meta = json.loads((directory / "metadata.json").read_text())
    if (fingerprint(meta) != data.identity(tag, "rome")["cov_sha256"]
            or meta["ridge"] != hp.mom2_ridge):
        raise ValueError("Background factor metadata changed")
    values = {i: {} for i in duals}
    for l in range(depth):
        d = torch.stack([layers[l] for layers in duals.values()])
        path = directory / f"layer_{l}.pt"
        chol = _load_proxy_factor(path, d.device, path.stat().st_mtime_ns)
        for i, value in zip(duals, sigma_bg(chol, d, meta["ridge"]).tolist(), strict=True):
            values[i][l] = value
    return values, meta["ridge"]


@torch.no_grad()
def capture(model, tok, case_id):
    """Match Round 1 teacher-forced input shapes, retaining only [4,L,d_ff]."""
    fact = FACTS[case_id]
    cal = case_id in CAL_20_IDS
    target = fact.original_target if cal else fact.target
    layers = range(get_num_layers(model))
    keys, times, margin = {}, {}, None
    for kind, prompt in contexts(fact).items():
        begin = tr.clock(model)
        ids, start = encode_completion(tok, model, prompt, target)
        token = subject_tokens(tok, prompt, fact.subject)[-1]
        captured = {}

        def save(module, args, layer):
            captured[layer] = args[0][0, token].detach().float()

        with ExitStack() as hooks:
            for l in layers:
                hooks.enter_context(module_hook(tr.down(model, l),
                                                lambda m, a, l=l: save(m, a, l), pre=True))
            logits = model(input_ids=ids[:, :-1], use_cache=False).logits
        if cal and kind == "bare":
            margin = float(margins(logits[0, start - 1:], ids[0, start:])[0].min())
        keys[kind] = torch.stack([captured[l] for l in layers])
        del logits
        times[kind] = tr.clock(model) - begin
    return keys, times, margin


def calibrate(model, tok):
    rows, cal_margins = [], {}
    for i in CAL_20_IDS:
        keys, _, cal_margins[i] = capture(model, tok, i)
        rows.append(torch.stack(list(keys.values())))
    if not all(map(positive, cal_margins.values())):
        raise ValueError("Expected 20/20 correct bare original targets")
    bank = torch.stack(rows)
    factors = [{k: Factor.build(bank[:, ix, l]) for k, ix in CONTEXTS.items()}
               for l in range(bank.size(2))]
    return bank[:, 0].contiguous(), factors, cal_margins


def standalone(model, case_id, keys, times, duals, rank, factors, bank, cal_margins, generic):
    """Time just the Top4 selector on cached duals and three individually timed sweeps."""
    begin = tr.clock(model)
    kind = "gen3" if generic else "ctx"
    names = ("bare", "gp1", "gp2" if generic else "para")
    donors = None if generic else donor_indices(case_id, cal_margins)
    values = {}
    for l in rank[:4]:
        d, f = duals[l], factors[l][kind]
        pos = orient((torch.stack([keys[k][l] for k in names]) @ d).tolist())
        sigma = math.sqrt(float(scores.variance((f.x, f.trace), d)))
        neg = None if generic else float((bank[donors, l] @ d).abs().max())
        values[l] = radius(pos, sigma, neg)
    pick = best(rank[:4], values)
    scoring = tr.clock(model) - begin
    forward = sum(times[k] for k in names)
    return dict(forward=forward, scoring=scoring, total=forward + scoring, pick=pick)


def shuffle_controls(ds, keys, bank, donors, factors):
    pos = ds @ keys.T
    neg = (ds @ bank[donors].T).abs().amax(1)
    ctx, gen = (factors[k].variance(ds)[0].sqrt() for k in ("ctx", "gen3"))
    values = torch.cat([pos, torch.stack([neg, ctx, gen], 1)], 1).tolist()
    controls = []
    for *raw, spill, sc, sg in values:
        row = dict(pos_shuf=raw, neg_orig2_max_shuf=spill, sigma_ctx_shuf=sc, sigma_gen3_shuf=sg)
        for name, p in (("physical", raw), ("abs", orient(raw))):
            row[name] = dict(ros_ctx=radius(original(p), sc, spill),
                             ros_gen3_noneg=radius(p[:3], sg))
        controls.append(row)
    return controls


def layer_record(keys, bank, d, factors, donors, bg, shuffle=None):
    """Four positive keys and 20 bare keys for one layer, shared by both editors."""
    tensors = dict(pos=keys @ d, neg_all20_abs=(bank @ d).abs(), dual_norm=d.norm())
    for kind, f in factors.items():
        variance, s = f.variance(d)
        tensors[f"var_{kind}"] = variance
        if kind != "gen2":
            iso, diag = f.controls(d)
            tensors[f"sigma_iso_{kind}"] = iso
            tensors[f"sigma_diag_{kind}"] = diag
            if shuffle is not None:
                tensors[f"cal_loo_{kind}_s"] = s
    # One host synchronization for all unshuffled projections and controls.
    packed = torch.cat([v.reshape(-1) for v in tensors.values()]).tolist()
    row, offset = {}, 0
    for name, value in tensors.items():
        end = offset + value.numel()
        row[name] = packed[offset:end] if value.ndim else packed[offset]
        offset = end
    # Preserve Round 1's Python sqrt of the FP32 variance for the decision.
    for kind in factors:
        row[f"sigma_{kind}"] = math.sqrt(row.pop(f"var_{kind}"))
    row.update(pos=orient(row["pos"]), sigma_bg=bg,
               neg_orig2_max=max(row["neg_all20_abs"][j] for j in donors))
    if shuffle is not None:
        row["shuffled"] = shuffle_controls(shuffle, keys, bank, donors, factors)
    return row


def measure(model, tag, i, keys, times, duals, ranks, factors, bank, cal_margins, bg):
    donors = donor_indices(i, cal_margins)
    records = {}
    for editor, rank in ranks.items():
        timings = {name: standalone(model, i, keys, times, duals[editor][i], rank, factors,
                                    bank, cal_margins, name == GEN) for name in ("ROS", GEN)}
        records[editor] = dict(model=tag, editor=editor, case_id=i, layers={}, timings=timings,
                               forward_seconds=times)
    for l, fs in enumerate(factors):
        p = torch.stack([x[l] for x in keys.values()])
        for editor, rank in ranks.items():
            d = duals[editor][i][l]
            shuffle = shuffled_duals(d, tag, editor, i, l) if l in rank[:8] else None
            records[editor]["layers"][str(l)] = layer_record(
                p, bank[:, l], d, fs, donors, bg[i][l] if editor == "rome" else None, shuffle)
        # Identical probes and donor IDs. Reuse the other dual's actual projections,
        # always restricting the swapped selector to the receiving editor's CAL rank.
        for editor, other in (("rome", "alphaedit"), ("alphaedit", "rome")):
            swapped = records[other]["layers"][str(l)]
            fields = ("pos", "neg_orig2_max", "sigma_ctx", "sigma_gen3", "sigma_iso_ctx")
            records[editor]["layers"][str(l)]["swapped"] = {k: swapped[k] for k in fields}
    return records


def meta_path(tag):
    return OUT / f"{tag}_meta.json"


def cell_path(tag, editor):
    return OUT / f"{tag}_{editor}.jsonl"


@torch.no_grad()
def collect(tag, device):
    ranks = {e: data.calibration(tag, e)[0] for e in data.EDITORS}
    model, tok, identity = load_model_bf16(tag, device_map={"": device})
    for e in data.EDITORS:
        expected = data.identity(tag, e)["model"]
        if any(identity[k] != expected[k] for k in ("checkpoint_identity", "dtype", "attn_implementation")):
            raise ValueError(f"Checkpoint drift for {tag} {e}")
    start = tr.clock(model)
    bank, factors, cal_margins = calibrate(model, tok)
    setup = dict(calibration=tr.clock(model) - start, preload={})
    duals = {}
    for e in data.EDITORS:
        begin = tr.clock(model)
        duals[e], _ = observables_v11.preload(model, tok, tag, e, DEV100)
        setup["preload"][e] = tr.clock(model) - begin
    begin = tr.clock(model)
    bg, ridge = background(tag, duals["rome"], len(factors))
    setup["background"] = tr.clock(model) - begin
    meta = dict(version=1, model=tag, identity=identity, cal_ids=CAL_20_IDS, cal_rank=ranks,
                cal_margins=cal_margins, ridge_removed=ridge, setup_seconds=setup,
                manifest=data.MANIFEST_SHA, contexts=list(contexts(FACTS[DEV100[0]])),
                prefixes=[GENERIC_PREFIX_1, GENERIC_PREFIX_2], hashes={})
    for kind in ("ctx", "gen3"):
        meta[f"trace_mean_{kind}_per_cal"] = [f[kind].per_cal.tolist() for f in factors]
    lines = {e: [] for e in data.EDITORS}
    timings = {e: [] for e in data.EDITORS}
    for n, i in enumerate(DEV100, 1):
        keys, times, _ = capture(model, tok, i)
        rows = measure(model, tag, i, keys, times, duals, ranks, factors, bank, cal_margins, bg)
        for e, row in rows.items():
            timings[e].append(row["timings"])
            lines[e].append(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        if n % 10 == 0:
            print(f"{tag} {n}/{len(DEV100)}", flush=True)
    meta["elapsed_after_load"] = tr.clock(model) - start
    meta["mean_seconds_per_request"] = {
        e: {name: {key: fmean(t[name][key] for t in times) for key in ("forward", "scoring", "total")}
            for name in ("ROS", GEN)} for e, times in timings.items()}
    for e, items in lines.items():
        content = "".join(items)
        meta["hashes"][e] = sha256(content.encode()).hexdigest()
        atomic(cell_path(tag, e), content)
    atomic(meta_path(tag), json.dumps(meta, allow_nan=False, indent=2) + "\n")


# Offline selection. A tuple represents independent seeds, never a layer average.
PORTABLE = ("ROS-Gen3-OrigNeg", "ROS-Gen3-RandomNeg", GEN, "ROS-Gen2-NoNeg",
            "ROS-Orig-NoNeg", "MinSigma-Ctx", "MinSigma-Gen3")
COV_CONTROLS = {"ROS-IsoTrace": "sigma_iso_ctx", "ROS-Diag": "sigma_diag_ctx",
                "ROS-IsoRaw": "dual_norm", "ROS-GenericCov": "sigma_gen3", BG: "sigma_bg"}
BASELINES = (SF, FINITE, "Dev-Modal", "OpRank-AllL", "OpRank-Top2", "ROS-Modal")
UNIT = tuple(f"{prefix}-{support}" for prefix in ("ROS-Unit", "ROS-Unit-Gen3-NoNeg")
             for support in ("Top4", "Top8", "AllL"))


def layer_scores(row, random_pairs, rome):
    p, n = row["pos"], row["neg_orig2_max"]
    a, g = original(p), p[:3]
    sc, sg = row["sigma_ctx"], row["sigma_gen3"]
    other = row["swapped"]
    values = {
        "ROS": radius(a, sc, n),
        "ROS-Swapped": radius(original(other["pos"]), other["sigma_ctx"], other["neg_orig2_max"]),
        GEN + "-Swapped": radius(other["pos"][:3], other["sigma_gen3"]),
        "ROS-Gen3-OrigNeg": radius(g, sg, n),
        GEN: radius(g, sg),
        "ROS-Gen2-NoNeg": radius(p[:2], row["sigma_gen2"]),
        "ROS-Orig-NoNeg": radius(a, sc),
        "MinSigma-Ctx": -sc if positive(sc) else None,
        "MinSigma-Gen3": -sg if positive(sg) else None,
        "ROS-Unit": radius(a, sc, n, unit=True),
        "ROS-Unit-Gen3-NoNeg": radius(g, sg, unit=True),
    }
    for name, field in COV_CONTROLS.items():
        if name == BG and not rome:
            continue
        # A nonzero alternative denominator cannot bring layer zero back.
        if random_pairs and values["ROS"] is not None and not positive(row[field]):
            raise ValueError(f"{name} would change matched support")
        values[name] = radius(a, row[field], n) if values["ROS"] is not None else None
    if random_pairs:
        # The preregistered random-negative score uses sigma, without the
        # constant factor two of the original free-boundary radius.
        values["ROS-Gen3-RandomNeg"] = tuple(
            (min(g) - max(row["neg_all20_abs"][j] for j in pair)) / sg
            if values[GEN] is not None else None for pair in random_pairs)
        for name, field in (("ROS", "ros_ctx"), (GEN, "ros_gen3_noneg")):
            if values[name] is None:
                values[name + "-Swapped"] = None
            for sign in ("physical", "abs"):
                values[f"{name}-Shuffled-5-{sign}"] = tuple(
                    shuf[sign][field] if values[name] is not None else None for shuf in row["shuffled"])
    return values


def select(row, rank, baseline):
    i = row["case_id"]
    pairs = [[CAL_20_IDS.index(d) for d in random_negatives(i, s)] for s in SEEDS]
    layers = {l: row["layers"][str(l)] for l in rank}
    values = {l: layer_scores(layers[l], pairs if l in rank[:4] else None, row["editor"] == "rome")
              for l in rank}
    picks = {SF: rank[0], FINITE: next((l for l in rank[:4] if positive(layers[l]["sigma_ctx"])), rank[0]),
             "Dev-Modal": baseline["Dev-Modal Static"], "OpRank-AllL": baseline["OpRank-AllL"],
             "OpRank-Top2": baseline["OpRank-Top2"]}
    infeasible, fallback = {}, {}
    methods = {k: (k, rank[:4]) for k in values[rank[0]] if not k.startswith("ROS-Unit")}
    methods["ROS-AllL"] = ("ROS", rank)
    for name in UNIT:
        key, support = name.rsplit("-", 1)
        methods[name] = (key, rank[:{"Top4": 4, "Top8": 8, "AllL": len(rank)}[support]])
    for name, (key, support) in methods.items():
        # A physical shuffle can reverse every bare sign. Use the first
        # eligible CAL layer for that seed, never an excluded zero-sigma layer.
        if "-Shuffled-" in name or name.endswith("-Swapped"):
            base = GEN if name.startswith(GEN) else "ROS"
            support = [l for l in support if values[l][base] is not None] or support
        v = {l: values[l][key] for l in support}
        if isinstance(v[support[0]], tuple):
            by_seed = [{l: x[s] for l, x in v.items()} for s in SEEDS]
            picks[name] = tuple(best(support, x) for x in by_seed)
            fallback[name] = fmean(all(y is None for y in x.values()) for x in by_seed)
        else:
            picks[name] = best(support, v)
            fallback[name] = all(y is None for y in v.values())
            if name in UNIT:
                infeasible[name] = not positive(v[picks[name]])
    return picks, dict(infeasible=infeasible, fallback=fallback)


def load_records():
    records, metadata, ranks = {}, {}, {}
    for tag, spec in PHASE7_MODELS.items():
        meta = metadata[tag] = json.loads(meta_path(tag).read_text())
        if (meta["version"] != 1 or meta["model"] != tag or meta["manifest"] != data.MANIFEST_SHA
                or meta["prefixes"] != [GENERIC_PREFIX_1, GENERIC_PREFIX_2]
                or meta["contexts"] != ["bare", "gp1", "gp2", "para"]
                or meta["cal_ids"] != CAL_20_IDS or set(meta["cal_margins"]) != set(CAL_20_IDS)
                or not all(map(positive, meta["cal_margins"].values()))):
            raise ValueError(f"Invalid CAL metadata for {tag}")
        for e in data.EDITORS:
            cell = tag, e
            rank = ranks[cell] = data.calibration(*cell)[0]
            content = cell_path(*cell).read_bytes()
            if (rank != meta["cal_rank"][e] or len(rank) != spec.depth
                    or sha256(content).hexdigest() != meta["hashes"][e]):
                raise ValueError(f"Stale or damaged {cell}")
            rows = records[cell] = {}
            for line in content.splitlines():
                row = json.loads(line)
                i = row["case_id"]
                if (i not in DEV100 or i in rows or (row["model"], row["editor"]) != cell
                        or set(row["layers"]) != set(map(str, rank))):
                    raise ValueError(f"Unexpected record {cell} {i}")
                donors = donor_indices(i, meta["cal_margins"])
                for l in rank:
                    x = row["layers"][str(l)]
                    if (len(x["pos"]) != 4 or len(x["neg_all20_abs"]) != 20
                            or x["neg_orig2_max"] != max(x["neg_all20_abs"][j] for j in donors)
                            or (l in rank[:8] and len(x["shuffled"]) != 5)
                            or (x["sigma_bg"] is None) != (e == "alphaedit")):
                        raise ValueError(f"Invalid projections {cell} {i} {l}")
                rows[i] = row
            if set(rows) != set(DEV100):
                raise ValueError(f"Incomplete collection {cell}")
    return records, metadata, ranks


def round1_picks(ranks):
    frozen = {}
    for cell, rank in ranks.items():
        frozen[cell] = {}
        for panel in ("fresh20", "rep60", "pilot20"):
            stamp = run_v11.signature(panel, *cell, rank)
            rows = run_v11.read_records(run_v11.cell_path(panel, *cell), stamp)
            if set(rows) != set(PANELS[panel]):
                raise ValueError(f"Incomplete Round 1 freeze {cell} {panel}")
            frozen[cell].update({i: row["picks"]["ROS"] for i, row in rows.items()})
    return frozen


def freeze(records, ranks, baselines, frozen):
    picks, diagnostics = {}, {}
    for c, rows in records.items():
        picks[c], diagnostics[c] = {}, {}
        for i, row in rows.items():
            p, diag = select(row, ranks[c], baselines[c][i])
            if p["ROS"] != frozen[c][i]:
                raise AssertionError(f"Round 1 mismatch {c} {i}: {p['ROS']} != {frozen[c][i]}")
            for name in ("ROS", GEN):
                if p[name] != row["timings"][name]["pick"]:
                    raise AssertionError(f"Standalone selector mismatch {c} {i} {name}")
            picks[c][i], diagnostics[c][i] = p, diag
    reproduced = {panel: sum(picks[c][i]["ROS"] == frozen[c][i] for c in picks for i in ids)
                  for panel, ids in PANELS.items() if panel != "non_gptj_dev80"}
    if reproduced["dev80"] != 480 or reproduced["dev100"] != 600:
        raise AssertionError(f"Incomplete Round 1 reproduction {reproduced}")
    return picks, diagnostics, reproduced


def cal_variance(s, t, norm, weights):
    """Last axis runs over CAL donors. First output axis runs over resamples."""
    contributions = .9 * np.asarray(s) + .1 * np.asarray(t) * np.square(np.asarray(norm))[..., None]
    weights = np.asarray(weights, float)
    return np.einsum("bm,...m->b...", weights / weights.sum(1, keepdims=True), contributions)


def distribution(x):
    return dict(mean=float(np.mean(x)), min=float(np.min(x)), max=float(np.max(x)),
                std=float(np.std(x)), ci95=stats.interval(x))


def resample_cal(records, metadata, ranks, picks, truth, draws=1000):
    """Perturb covariance alone. Same CAL multiplicities for all cells and requests."""
    loo = 1 - np.eye(len(CAL_20_IDS))
    weights = np.vstack([loo, stats.bootstrap_counts(len(CAL_20_IDS), draws)])
    cases = [(c, i) for c in records for i in DEV_80_IDS]
    result = {}
    for kind, name in (("ctx", "ROS"), ("gen3", GEN)):
        s, t, norm, numerator, h, chosen, fixed = [], [], [], [], [], [], []
        for c, i in cases:
            top = ranks[c][:4]
            rows = [records[c][i]["layers"][str(l)] for l in top]
            s.append([r[f"cal_loo_{kind}_s"] for r in rows])
            t.append([metadata[c[0]][f"trace_mean_{kind}_per_cal"][l] for l in top])
            norm.append([r["dual_norm"] for r in rows])
            numerator.append([((min(original(r["pos"])) - r["neg_orig2_max"]) / 2
                               if kind == "ctx" else min(r["pos"][:3]))
                              if positive(r["pos"][0]) else -np.inf for r in rows])
            h.append([truth[c][i, l]["h_score"] for l in top])
            chosen.append(top.index(picks[c][i][name]))
            fixed.append(h[-1][0])
        sigma = np.sqrt(cal_variance(s, t, norm, weights))
        values = np.divide(numerator, sigma, out=np.full_like(sigma, -np.inf), where=sigma > 0)
        # Stable CAL order, including index zero for all-invalid rows.
        ix = values.argmax(-1)
        delta = (np.asarray(h)[np.arange(len(cases)), ix] - fixed).mean(1)
        unchanged = (ix == chosen).mean(1) * 100
        n = len(loo)
        result[name] = dict(
            jackknife=dict(delta_H=distribution(delta[:n]), unchanged_pct=distribution(unchanged[:n]),
                           folds={i: dict(delta_H=float(delta[j]), unchanged_pct=float(unchanged[j]))
                                  for j, i in enumerate(CAL_20_IDS)}),
            bootstrap=dict(draws=draws, delta_H=distribution(delta[n:]),
                           unchanged_pct=distribution(unchanged[n:])))
    return result


def hypotheses():
    yield "H1", [("ROS", k) for k in BASELINES]
    yield "H2", [(name, name + suffix) for name in ("ROS", GEN)
                 for suffix in ("-Swapped", "-Shuffled-5-physical", "-Shuffled-5-abs")]
    yield "H3", [("ROS", k) for k in COV_CONTROLS]
    yield "H4", [(name, k) for name in PORTABLE for k in (SF, FINITE, "ROS")]
    yield "H5", [(name, k) for name in UNIT for k in (SF, "ROS", "ROS-AllL")]
    yield "H6", [("ROS", "ROS-Orig-NoNeg"), ("ROS-Gen3-OrigNeg", GEN), ("ROS-Gen3-RandomNeg", GEN)]


def endpoint(truth, i, pick):
    if isinstance(pick, tuple):
        return np.mean([endpoint(truth, i, l) for l in pick], axis=0)
    return [truth[i, pick][k] for k in METRICS.values()]


def paired(delta, counts, signs):
    result = r1.paired(delta, counts, signs)
    loc = delta[:, list(METRICS).index("Loc")]
    null = np.einsum("bn,n->b", signs, loc) / len(loc)
    result["p_loc"] = (1 + int((np.abs(null) >= abs(loc.mean()) - 1e-12).sum())) / (1 + len(null))
    return result


def panel_analysis(ids, cells, picks, diagnostics, records, truth, draws):
    """Axes are subject, cell, metric. Seeds are averaged before any inference."""
    local = {c: {i: dict(picks[c][i]) for i in ids} for c in cells}
    tables, outcomes, timing, spillover = {}, {}, {}, {}
    for c in cells:
        label = "/".join(c)
        mode = r1._mode(local[c][i]["ROS"] for i in ids)
        for i in ids:
            local[c][i]["ROS-Modal"] = mode
        outcomes[c], tables[label] = {}, {}
        for name in local[c][ids[0]]:
            selected = [local[c][i][name] for i in ids]
            v = outcomes[c][name] = np.array([endpoint(truth[c], i, l)
                                               for i, l in zip(ids, selected, strict=True)], float)
            if not np.isfinite(v).all():
                raise ValueError(f"Missing endpoint {c} {name}")
            row = tables[label][name] = dict(zip(METRICS, v.mean(0).tolist(), strict=True))
            row["layers"] = dict(Counter(l for pick in selected
                                         for l in (pick if isinstance(pick, tuple) else (pick,))))
            if name in UNIT:
                row["infeasible"] = fmean(diagnostics[c][i]["infeasible"][name] for i in ids)
            if name in diagnostics[c][ids[0]]["fallback"]:
                row["fallback"] = fmean(diagnostics[c][i]["fallback"][name] for i in ids)
        timing[label] = {}
        for name in ("ROS", GEN):
            timing[label][name] = {k: fmean(records[c][i]["timings"][name][k] for i in ids)
                                   for k in ("forward", "scoring", "total")}
        spillover[label] = {}
        for name in ("ROS", GEN, "ROS-Gen3-OrigNeg", "ROS-Orig-NoNeg"):
            neg = np.array([records[c][i]["layers"][str(local[c][i][name])]["neg_all20_abs"] for i in ids])
            spillover[label][name] = dict(mean20=float(neg.mean()), mean_max20=float(neg.max(1).mean()))

    macro = tables["macro"] = {}
    for name, example in tables["/".join(cells[0])].items():
        values = [table[name] for label, table in tables.items() if label != "macro" and name in table]
        macro[name] = {k: fmean(v[k] for v in values) for k in example if k != "layers"}
        macro[name]["n_cells"] = len(values)
    timing["macro"] = {name: {k: fmean(v[name][k] for v in timing.values())
                              for k in ("forward", "scoring", "total")} for name in ("ROS", GEN)}
    counts = stats.bootstrap_counts(len(ids), draws)
    signs = 2 * np.random.default_rng(stats.SEED + 1).integers(2, size=counts.shape) - 1
    tests = {}
    for group, pairs in hypotheses():
        tests[group] = {}
        for name, ref in pairs:
            subset = [c for c in cells if ref in outcomes[c]]
            delta = np.stack([outcomes[c][name] - outcomes[c][ref] for c in subset], 1)
            mean = delta.mean(1)
            contrast = tests[group][f"{name} vs {ref}"] = paired(mean, counts, signs)
            contrast["per_cell"] = {"/".join(c): paired(delta[:, j], counts, signs)
                                    for j, c in enumerate(subset)}
            contrast["nonnegative_cells"] = int((delta.mean(0)[:, -1] >= 0).sum())
            contrast["layer_change_rate"] = fmean(
                np.mean(np.not_equal(local[c][i][name], local[c][i][ref])) for c in subset for i in ids)
            if group == "H4" and ref == "ROS":
                contrast["noninferiority"] = dict(
                    threshold=NI_MARGIN, point=contrast["delta"]["H_emp"] >= NI_MARGIN,
                    lower_ci=contrast["ci95"]["H_emp"][0] >= NI_MARGIN)
            if group == "H1":
                h = mean[:, -1]
                q1, median, q3 = np.percentile(h, [25, 50, 75])
                contrast["concentration"] = dict(
                    **r1.concentration(ids, mean), median=float(median), iqr=float(q3 - q1),
                    top3_net_share=float(np.sort(h)[-3:].sum() / h.sum()) if h.sum() else None,
                    q1=float(q1), q3=float(q3), wins=int((h > 0).sum()),
                    losses=int((h < 0).sum()), ties=int((h == 0).sum()))
    swaps = {k: r1.swap(ids, cells, local, truth, "ROS", within, draws)
             for k, within in (("global_swap", False), ("within_relation", True))}
    within_p = swaps["within_relation"]["p_permutation"]
    matched_lower = tests["H1"][f"ROS vs {FINITE}"]["ci95"]["H_emp"][0]
    return dict(ids=ids, tables=tables, hypotheses=tests, swaps=swaps, timing_seconds=timing,
                h1_pass=matched_lower > 0 and within_p is not None and within_p < .05,
                selected_spillover=spillover)


def analyze(draws=10_000, cal_draws=1000):
    records, metadata, ranks = load_records()
    baselines = {c: data.load_baselines(*c, rank) for c, rank in ranks.items()}
    picks, diagnostics, reproduction = freeze(records, ranks, baselines, round1_picks(ranks))
    scans = data.load_scans(data.CELLS, ("empirical", "historical_holdout"))
    truth = {c: {(i, l): scans[c + (i, l)] for i in DEV100 for l in ranks[c]} for c in records}
    panels = {}
    for name, ids in PANELS.items():
        cells = [c for c in records if name != "non_gptj_dev80" or c[0] != "gpt-j-6b"]
        panels[name] = panel_analysis(ids, cells, picks, diagnostics, records, truth, draws)
    return dict(seed=stats.SEED, draws=draws, overlap=audit_overlap(), reproduction=reproduction,
                setup_seconds={tag: m["setup_seconds"] for tag, m in metadata.items()},
                cal_rank={"/".join(c): v for c, v in ranks.items()},
                cal_dev80=resample_cal(records, metadata, ranks, picks, truth, cal_draws),
                panels=panels)


def markdown(report):
    fmt = r1.fmt
    counts = report["reproduction"]
    lines = [
        "# Phase 11 · ROS verification",
        "",
        f"Round 1 Top4 agreement on Dev-80 was {counts['dev80']}/480 and on Dev-100 "
        f"was {counts['dev100']}/600. All CAL20 bare margins were positive.",
        "",
        f"Intervals use {report['draws']:,} whole-subject bootstrap draws with seed {report['seed']}. "
        "Two-sided paired sign flips use the same subject across cells. Five-seed controls average "
        "endpoints before inference. Swaps use exact off-diagonal expectations and ordinary "
        "permutation p-values. Within-relation swaps exclude singleton relations.",
        "",
        "ROS denotes Top4. CAL order resolves ties, with Strong-Fixed on empty support. "
        "Swaps and shuffles use the receiving method’s finite support and fall back to its "
        "first eligible CAL layer if every control score is invalid. "
        "SF-FiniteSigma takes the first positive finite context σ in Top4. H3 controls share "
        "ROS support. GenericCov changes only the denominator to Gen3 σ. "
        "BgROME uses only ROME cells and removes the cached ridge. "
        "Dev-Modal uses all Dev-100 OpRank decisions. ROS-Modal uses the displayed panel.",
        "",
        "Unit uses min(min positive − 0.5, 0.5 − max absolute negative) / σ, dropping the "
        "negative constraint for Gen3. Infeasible means the best radius is nonpositive or absent. "
        "H4 compares ΔH with −0.005 at the point estimate and lower 95% bound. "
        "H6 reports locality with negatives minus locality without negatives.",
        "",
    ]
    for k, v in report["overlap"].items():
        lines.append(f"- {k} had {len(v['exact'])} exact and {len(v['substring'])} substring matches "
                     f"across {v['n']} subjects.")
    lines += ["", "## H3 · CAL20 covariance sensitivity on Dev-80", "",
              "Donor identities, candidate order and evaluation subjects stay fixed. "
              "Each resample shares CAL weights across requests and cells.", "",
              "|Method|Resampling|Mean ΔH vs SF|Min|Max|SD|2.5–97.5%|Mean unchanged|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, sensitivity in report["cal_dev80"].items():
        for method, row in sensitivity.items():
            x = row["delta_H"]
            n = row.get("draws", len(CAL_20_IDS))
            lines.append(f"|{name}|{method} ({n})|{fmt(x['mean'])}|{fmt(x['min'])}|{fmt(x['max'])}|"
                         f"{fmt(x['std'])}|{', '.join(map(fmt, x['ci95']))}|{row['unchanged_pct']['mean']:.2f}%|")
    lines += ["", "## Standalone Top4 latency on Dev-100", "",
              "Seconds per request include three synchronized context captures and isolated selection "
              "on cached duals and CAL factors. Preload is a separate per-request amortization over "
              "100 subjects. Calibration, background and diagnostic controls are excluded.", "",
              "|Cell|Selector|Forward|Scoring|Total|Preload / 100|", "|---|---|---:|---:|---:|---:|"]
    for label, timing in report["panels"]["dev100"]["timing_seconds"].items():
        for name, t in timing.items():
            preload = None
            if label != "macro":
                tag, editor = label.split("/")
                preload = report["setup_seconds"][tag]["preload"][editor] / len(DEV100)
            lines.append(f"|{label}|{name}|{fmt(t['forward'])}|{fmt(t['scoring'])}|"
                         f"{fmt(t['total'])}|{fmt(preload)}|")
    for panel, part in report["panels"].items():
        lines += ["", f"## {panel} · {len(part['ids'])} subjects", "",
                  "|Method|Cells|Eff|Gen|Loc|KR|H|Infeasible|Fallback|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, row in part["tables"]["macro"].items():
            vals = [name, str(row["n_cells"]), *(fmt(row[k]) for k in METRICS),
                    fmt(row.get("infeasible")), fmt(row.get("fallback"))]
            lines.append("|" + "|".join(vals) + "|")
        lines += ["", "### H1 · ROS vs Strong-Fixed", "",
                  "|Cell|SF layer|Finite layer(s)|ΔH|95% CI|ΔEff|ΔGen|ΔLoc|p|",
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        h1 = part["hypotheses"]["H1"]["ROS vs Strong-Fixed"]
        for label, row in h1["per_cell"].items():
            table = part["tables"][label]
            d = row["delta"]
            lines.append(f"|{label}|{next(iter(table[SF]['layers']))}|{table[FINITE]['layers']}|"
                         f"{fmt(d['H_emp'])}|{', '.join(map(fmt, row['ci95']['H_emp']))}|"
                         f"{fmt(d['Eff'])}|{fmt(d['Gen'])}|{fmt(d['Loc'])}|{fmt(row['p_sign_flip'])}|")
        con = h1["concentration"]
        verdict = "passed" if part["h1_pass"] else "failed"
        lines += ["", f"H1 {verdict} (requires a positive matched lower bound and within-relation p < 0.05). "
                  f"Top-three absolute share {fmt(con['absolute_share'])}. "
                  f"Three largest gains divided by net gain {fmt(con['top3_net_share'])}. "
                  f"Excluding those subjects, ΔH was {fmt(con['excluding_top3']['H_emp'])}. "
                  f"Median {fmt(con['median'])}, IQR {fmt(con['iqr'])}. "
                  f"Wins/losses/ties {con['wins']}/{con['losses']}/{con['ties']}.", ""]
        for k, row in part["swaps"].items():
            lines.append(f"- {k} ({row['n_subjects']} subjects) ΔH {fmt(row['delta_H'])}, "
                         f"95% CI [{', '.join(map(fmt, row['ci95'] or []))}], "
                         f"p {fmt(row['p_permutation'])}.")
        lines += ["", "### Paired contrasts", "",
                  "|Test|Contrast|ΔH|95% CI|ΔEff|ΔGen|ΔLoc|p(H)|p(Loc)|Layer change|Cells ≥ 0|NI point / lower|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for group, pairs in part["hypotheses"].items():
            for pair, row in pairs.items():
                d, ni = row["delta"], row.get("noninferiority")
                check = f"{ni['point']} / {ni['lower_ci']}" if ni else "—"
                lines.append(f"|{group}|{pair}|{fmt(d['H_emp'])}|{', '.join(map(fmt, row['ci95']['H_emp']))}|"
                             f"{fmt(d['Eff'])}|{fmt(d['Gen'])}|{fmt(d['Loc'])}|{fmt(row['p_sign_flip'])}|"
                             f"{fmt(row['p_loc'])}|{fmt(row['layer_change_rate'])}|"
                             f"{row['nonnegative_cells']}/{len(row['per_cell'])}|{check}|")
        lines += ["", "### H5 · Unit delivery by cell", "",
                  "|Cell|Method|Eff|Infeasible|H|ΔH vs SF|ΔH vs ROS|ΔH vs ROS-AllL|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for label, table in part["tables"].items():
            if label == "macro":
                continue
            for name in UNIT:
                row = table[name]
                diffs = [fmt(row["H_emp"] - table[ref]["H_emp"]) for ref in (SF, "ROS", "ROS-AllL")]
                lines.append(f"|{label}|{name}|{fmt(row['Eff'])}|{fmt(row['infeasible'])}|"
                             f"{fmt(row['H_emp'])}|{'|'.join(diffs)}|")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("collect", "analyze"))
    parser.add_argument("--model", choices=PHASE7_MODELS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.mode == "collect":
        if not args.model:
            parser.error("--model is required for collection")
        with writer(meta_path(args.model)):
            collect(args.model, torch.device(args.device))
    else:
        path = OUT / "report_ros_verify.json"
        with writer(path):
            report = analyze()
            summary = markdown(report)
            atomic(path, json.dumps(report, indent=2, allow_nan=False) + "\n")
            atomic(path.with_suffix(".md"), summary)


if __name__ == "__main__":
    main()
