"""Fresh-5 BF16 action audit, FP32 numerical and functional checks, and KN diagnosis."""

import json
import math
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import rankdata
from transformers import AutoModelForCausalLM

from ..dsv_prod import adapters as ds
from ..dsv_prod import editors as ed
from ..dsv_prod.bank import EXAMPLES, PRESERVATION, contexts
from ..dsv_prod.espe import det_sub4
from ..dsv_prod.registry import FRESH20, PHASE, TAGS, development
from ..dsv_prod.verify_dev100 import CELLS, freeze
from ..editors.rome_editor import rewrite_batch
from ..empirical.config import PHASE7_MODELS, RESULTS_DIR
from ..empirical.journal import journal
from ..empirical.runner import _editor
from ..eval_v8.scan_runner import factor_files
from ..model_utils import encode_completion, freeze_model, tokenize
from ..phase4_utils import fingerprint
from ..types import LocalizationResult
from ..weight_guard import WeightGuard
from . import forecast
from . import kn_diagnosis as kn
from . import stage2 as st
from .raw_fresh20 import scans

IDS = FRESH20[:5]
EDITORS = (*st.RANK, *ed.EDITORS)
STEPS = (1e-2, 3e-3, 1e-3)
KEY = ("case_id", "kind", "name")
FACTS = (
    "A leap year has a total of",
    "The freezing point of pure water in degrees Celsius is",
    "A regular hexagon has exactly",
    "The deepest ocean trench on Earth is the",
)
GROUPS = {"target": slice(0, 5), "preservation": slice(5, 13)}


def chunks(a, b):
    if a.shape != b.shape:
        raise ValueError("Mismatched displacement")
    return zip(a.reshape(-1).split(1 << 20), b.reshape(-1).split(1 << 20), strict=True)


@torch.no_grad()
def parameter_metrics(proxy, real):
    if not real or proxy.keys() != real.keys():
        raise ValueError("Inconsistent parameter support")
    sums = next(iter(real.values())).new_zeros(4, dtype=torch.float64)
    for name, x in proxy.items():
        for a, b in chunks(x, real[name]):
            u, v = a.double(), b.double()
            diff = u - v
            sums += torch.stack((u @ u, v @ v, u @ v, diff @ diff))
    aa, bb, ab, ee = sums.tolist()
    if not all(map(math.isfinite, (aa, bb, ab, ee))):
        raise FloatingPointError("Nonfinite displacement")
    a, b = math.sqrt(aa), math.sqrt(bb)
    status = "active" if a and b else "action_mismatch" if a or b else "exact_zero"
    ratio = a / b if b else None
    return {
        "status": status,
        "proxy_norm": a,
        "real_norm": b,
        "c_W": ab / (a * b) if a and b else None,
        "r_W": ratio,
        "E_W": math.sqrt(ee) / b if b else None,
        "abs_log2_r_W": abs(math.log2(ratio)) if ratio else None,
    }


@contextmanager
def full_precision():
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    old = matmul.allow_tf32, cudnn.allow_tf32
    try:
        matmul.allow_tf32 = cudnn.allow_tf32 = False
        yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = old


def check_fp32(model, direction):
    if any(p.dtype != torch.float32 for p in model.parameters()) or any(
        x.dtype != torch.float32 or x.shape != model.get_parameter(n).shape
        for n, x in direction.items()
    ):
        raise ValueError("FP32 model and full FP32 directions required")


def analytic(model, fn, directions):
    """One reverse pass per scalar. Retain no dense Jacobian."""
    names = list(directions[0])
    for d in directions:
        check_fp32(model, d)
        if d.keys() != directions[0].keys():
            raise ValueError("Mismatched parameters")
    with full_precision(), freeze_model(model), torch.enable_grad():
        params = [model.get_parameter(n).requires_grad_(True) for n in names]
        values = fn().reshape(-1)
        rows = []
        for j, val in enumerate(values):
            grads = torch.autograd.grad(val, params, retain_graph=j + 1 < len(values))
            dots = values.new_zeros(len(directions), dtype=torch.float64)
            for name, g in zip(names, grads, strict=True):
                for k, d in enumerate(directions):
                    for a, b in chunks(g, d[name]):
                        dots[k] += a.double() @ b.double()
            rows.append(dots)
            del grads
    return torch.stack(rows, 1)


@torch.no_grad()
def shifted(model, fn, direction, step):
    check_fp32(model, direction)
    with (
        full_precision(),
        WeightGuard(model, direction, allow_zero=True, device_snapshot=True) as guard,
    ):
        for name, x in direction.items():
            model.get_parameter(name).add_(x, alpha=step)
        result = fn().double().clone()
    if not guard.weight_restored:
        raise AssertionError("FP32 restoration failed")
    return result


def audit_fd(model, fn, direction, vjp, norm):
    scale = norm if norm > 50 else 1.0
    truth = vjp.double()
    size = float(truth.norm())
    errors = []
    for h in STEPS:
        plus, minus = (
            shifted(model, fn, direction, sign * h / scale) for sign in (1, -1)
        )
        fd = (plus - minus) * (scale / (2 * h))
        diff = fd - truth
        absolute = float(diff.norm())
        errors.append(
            {
                "h": h,
                "fd": fd.tolist(),
                "absolute_l2": absolute,
                "max_abs": float(diff.abs().max()),
                "relative_l2": absolute / size if size else None,
            }
        )
    near = size < 1e-4
    passed = (
        None
        if near
        else (
            errors[1]["relative_l2"] <= 0.05
            and sum(x["relative_l2"] <= 0.10 for x in errors) >= 2
        )
    )
    return {
        "steps": errors,
        "rescale": scale,
        "analytic_norm": size,
        "near_zero": near,
        "passed": passed,
    }


def agreement(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)

    def cosine(a, b):
        scale = np.linalg.norm(a) * np.linalg.norm(b)
        return float(a @ b / scale) if scale else None

    def corr(a, b):
        return cosine(a - a.mean(), b - b.mean())

    size = np.linalg.norm(y)
    return {
        "cosine": cosine(x, y),
        "pearson": corr(x, y),
        "spearman": corr(rankdata(x), rankdata(y)),
        "relative_l2": float(np.linalg.norm(x - y) / size) if size else None,
        "sign_agreement": float(np.mean(np.sign(x) == np.sign(y))),
    }


def prompts(req):
    targets = (
        *contexts(req.prompt),
        "It is widely known that " + req.prompt,
        "In summary, " + req.prompt,
    )
    subs = tuple(
        "UNESCO has its headquarters in"
        if q == "The headquarters of UNESCO is in"
        else q
        for q in det_sub4(req)
    )
    keep = (*subs, *FACTS)
    facts = development()[1]
    forbidden = {
        q
        for r in facts.values()
        for q in (
            r["prompt"],
            *r["generalization_prompts"],
            *(p for p, _ in r["locality"]),
        )
    }
    if (
        set(keep) & forbidden
        or set(keep) & {q for _, q in EXAMPLES}
        or len(set(targets + keep)) != 13
    ):
        raise ValueError("Overlapping probe")
    return targets, keep


class Probes:
    def __init__(self, model, tok, req):
        targets, keep = prompts(req)
        encoded = [encode_completion(tok, model, q, req.target) for q in targets]
        extra = [tokenize(tok, model, q).input_ids[0] for q in keep]
        self.model = model
        self.batch = rewrite_batch(tok, encoded, extra)
        with full_precision(), torch.no_grad():
            logits = model(**self.batch).logits
            cols, high = [], []
            for i, (ids, start) in enumerate(encoded):
                y = ids[0, start:]
                z = logits[i, start - 1 : ids.size(1) - 1]
                rival = z.scatter(1, y[:, None], -torch.inf).amax(1)
                j = int((z.gather(1, y[:, None]).flatten() - rival).argmin())
                cols.append(start - 1 + j)
                high.append(int(y[j]))
            for i, row in enumerate(extra, len(encoded)):
                cols.append(len(row) - 1)
                high.append(int(logits[i, cols[-1]].argmax()))
            self.rows = torch.arange(len(cols), device=logits.device)
            self.cols = torch.tensor(cols, device=logits.device)
            self.high = torch.tensor(high, device=logits.device)
            z = logits[self.rows, self.cols]
            self.low = self.rivals(z)
            self.base = self.values(z, self.low)

    def rivals(self, z):
        return z.scatter(1, self.high[:, None], -torch.inf).argmax(1)

    def values(self, z, rival):
        return z[self.rows, self.high] - z[self.rows, rival]

    def __call__(self, dynamic=False):
        z = self.model(**self.batch).logits[self.rows, self.cols]
        fixed = self.values(z, self.low)
        if not dynamic:
            return fixed
        rival = self.rivals(z)
        return torch.stack((fixed, self.values(z, rival), (rival != self.low).float()))


def functional(model, probes, proxy, real, metrics):
    directions = [proxy, real]
    linear = analytic(model, probes, directions)
    fd = {}
    vectors = {}
    for label, d, v in zip(("proxy", "real"), directions, linear, strict=True):
        fd[label] = audit_fd(model, probes, d, v, metrics[label + "_norm"])
        fixed, dynamic, switch = shifted(model, lambda: probes(True), d, 1.0)
        vectors["L_" + label] = v
        vectors["F_" + label] = fixed - probes.base
        vectors["dynamic_" + label] = dynamic - probes.base
        vectors["switch_" + label] = switch
    groups = {}
    for name, sl in GROUPS.items():
        x = {k: v[sl].tolist() for k, v in vectors.items()}
        pairs = [
            ("L_proxy", "L_real"),
            ("F_proxy", "F_real"),
            ("L_proxy", "F_proxy"),
            ("L_real", "F_real"),
            ("L_proxy", "F_real"),
            ("dynamic_proxy", "dynamic_real"),
        ]
        comparisons = {a + "_vs_" + b: agreement(x[a], x[b]) for a, b in pairs}
        for label in ("proxy", "real"):
            err = np.array(x["dynamic_" + label]) - x["F_" + label]
            comparisons[label + "_rival_switch"] = {
                "count": int(sum(x["switch_" + label])),
                "mae": float(np.abs(err).mean()),
                "max_abs": float(np.abs(err).max()),
            }
        groups[name] = {"vectors": x, "comparisons": comparisons}
    return {
        "F1": metrics,
        "F2": fd,
        "F3": groups,
        "contrast": {
            "columns": probes.cols.tolist(),
            "high": probes.high.tolist(),
            "low": probes.low.tolist(),
            "base": probes.base.tolist(),
        },
    }


def anchors(src):
    canonical = freeze(development()[0])
    saved = json.loads((PHASE / "dsv_prod/dev100_canonical.json").read_text())[
        "placements"
    ]
    placements = {}
    for i in IDS:
        for j, e in enumerate(st.RANK):
            cell = CELLS[2 * TAGS.index(src.tag) + j]
            p = canonical[cell][i]["DSV"]
            if p != saved[cell][i]["DSV"]:
                raise ValueError("Changed rank-one placement")
            placements[i, e] = p
        for e in ed.EDITORS:
            placements[i, e] = src.base[i, e]["picks"]["DSV"]
    return placements


def rank_resources(src, placements):
    editors = {}
    points = {}
    for e in st.RANK:
        name = e.lower()
        editor = editors[e] = _editor(src.tag, name, None, None)
        meta = json.loads(
            (
                RESULTS_DIR / f"scans/{src.tag}_{name}_empirical.identity.json"
            ).read_text()
        )
        params = editor.config(None, LocalizationResult("scan", (0,)))
        cov = json.loads(
            (RESULTS_DIR / f"cov_cache/{src.tag}/metadata.json").read_text()
        )
        if meta["hyperparameters"] != json.loads(json.dumps(params)) or meta[
            "cov_sha256"
        ] != fingerprint(cov):
            raise ValueError("Rank-one configuration changed")
        factor_files(
            src.tag,
            name,
            src.meta["identity"]["model"],
            sorted({placements[i, e] for i in IDS}),
        )
        data = scans(src.tag, e)
        for i in IDS:
            points[i, e] = data[i, placements[i, e]]
    return editors, points


def diagnosis(src, model, tok, requests, panel, ids, seen, append):
    for i in ids:
        todo = [a for a in kn.ARMS if (i, "kn", a) not in seen]
        if not todo:
            continue
        req, neighbors = requests[i]
        saved = src.base[i, "KN"]
        p = saved["picks"]["DSV"]
        arms = kn.prepare(model, tok, req, src.configs["KN"], p, saved["plan"])
        layers = sorted({layer for a in todo for layer in arms[a].columns} | {p})
        gradient = kn.target_gradient(model, tok, req, layers)
        for name in todo:
            arm = arms[name]
            cached = None
            if arm.columns == arms["A0"].columns and torch.equal(
                arm.vector, arms["A0"].vector
            ):
                cached = src.points[i, "KN", p]
            elif name == "Global-GT" and arm.columns == {
                j: c for j, c in enumerate(saved["plan"]["multi"]) if c
            }:
                cached = src.points[i, "KN", ed.GLOBAL]
            result = kn.measure(
                model, tok, req, neighbors, panel, arm, gradient, cached
            )
            append(
                dict(
                    case_id=i,
                    kind="kn",
                    name=name,
                    anchor=p if name != "Global-GT" else ed.GLOBAL,
                    greedy=arms["A0"].label,
                    truth=arms["A1"].label,
                    **result,
                )
            )
            print(src.tag, i, name, "H", result["h_score"], flush=True)


def audit_case(
    src,
    model,
    tok,
    fp32,
    moments,
    templates,
    preservation,
    rank,
    reference,
    placements,
    i,
    todo,
    append,
):
    req = src.records[i].req
    plan = src.base[i, "KN"]["plan"]
    probes = Probes(fp32, tok, req)
    origin = deployment = None
    if set(todo) - set(st.RANK) - {"KN"}:
        origin = ds.extract(model, tok, req, src.configs, templates)
    if set(todo) & {"MEMIT", "PMET", "NSE"}:
        deployment = ds.deployment(
            model, tok, req, src.configs, SimpleNamespace(keys={})
        )
    for e in todo:
        p = placements[i, e]
        extra = {}
        if e in st.RANK:
            proxy, actual = forecast.rank_pair(model, tok, req, rank[e], p)
            cached = reference[i, e]
        else:
            hp = src.configs[e]
            # The BF16 and FP32 models coexist. Stage only this editor's inverse window.
            active = {}
            if e in ("MEMIT", "PMET", "NSE"):
                for j in hp.layers(p, src.depth):
                    m = moments[j]
                    active[j] = replace(m, inverse=m.inverse.to(model.device))
            proxy, pg = forecast.proxy(
                model,
                tok,
                req,
                e,
                p,
                hp,
                origin,
                deployment,
                active,
                plan,
                preservation,
            )
            actual, rg = forecast.real(
                model,
                tok,
                req,
                e,
                p,
                hp,
                moments=active,
                contexts=templates,
                plan=plan,
                preservation=preservation,
            )
            del active
            if e == "NSE":
                extra["NSE"] = forecast.nse_audit(proxy, actual, pg, rg)
            cached = src.points[i, e, p]
        metrics = parameter_metrics(proxy, actual)
        if not math.isclose(
            metrics["real_norm"],
            cached["param_update_norm"],
            rel_tol=1e-5,
            abs_tol=1e-7,
        ):
            raise ValueError(
                f"Real displacement differs from verified endpoint {i}/{e}/{p}"
            )
        results = functional(fp32, probes, proxy, actual, metrics)
        append(
            dict(
                case_id=i,
                kind="pair",
                name=e,
                anchor=p,
                weight_restored=True,
                **results,
                **extra,
            )
        )
        print(src.tag, i, e, p, metrics, flush=True)
        del proxy, actual


def expected():
    return {
        (i, k, a)
        for i in IDS
        for k, names in (("pair", EDITORS), ("kn", kn.ARMS))
        for a in names
    }


def run(src, args):
    ids = IDS[args.shard :: args.shards]
    placements = anchors(src)
    with journal(
        st.DEST / "fidelity",
        src.tag,
        src.identity("fidelity"),
        KEY,
        shard=args.shard,
        shards=args.shards,
    ) as (seen, append):
        if not seen <= expected():
            raise ValueError("Unexpected fidelity records")
        if not any(i in ids for i, _, _ in expected() - seen):
            return
        rank, reference = rank_resources(src, placements)
        model, tok, requests, moments, templates, panel = st.live(
            src, args.device, "fidelity", args.shard
        )
        # Retain host copies only for windows this worker will actually visit.
        required = {
            layer
            for i in ids
            for e in ("MEMIT", "PMET", "NSE")
            if (i, "pair", e) not in seen
            for layer in src.configs[e].layers(placements[i, e], src.depth)
        }
        moments = {
            j: replace(moments[j], inverse=moments[j].inverse.cpu()) for j in required
        }
        diagnosis(src, model, tok, requests, panel, ids, seen, append)
        del panel
        if all((i, "pair", e) in seen for i in ids for e in EDITORS):
            return
        torch.cuda.empty_cache()
        fp32 = AutoModelForCausalLM.from_pretrained(
            PHASE7_MODELS[src.tag].path,
            local_files_only=True,
            dtype=torch.float32,
            device_map={"": args.device},
            attn_implementation=src.meta["identity"]["model"]["attn_implementation"],
        ).eval()
        check_fp32(fp32, {})
        preservation = ed.block_data(model, tok, PRESERVATION, range(src.depth))
        for i in ids:
            todo = [e for e in EDITORS if (i, "pair", e) not in seen]
            if todo:
                audit_case(
                    src,
                    model,
                    tok,
                    fp32,
                    moments,
                    templates,
                    preservation,
                    rank,
                    reference,
                    placements,
                    i,
                    todo,
                    append,
                )


def averages(rows):
    return {
        k: float(np.mean(v))
        if (v := [r[k] for r in rows if r[k] is not None])
        else None
        for k in rows[0]
    }


def summarize(pairs, arms):
    summary = {}
    for e in EDITORS:
        rows = [r for r in pairs if r["name"] == e]
        fd = [v for r in rows for v in r["F2"].values()]
        result = summary[e] = {
            "n": len(rows),
            "status": Counter(r["F1"]["status"] for r in rows),
            "F1": averages(
                [{k: v for k, v in r["F1"].items() if k != "status"} for r in rows]
            ),
            "F2": {
                "passed": sum(v["passed"] is True for v in fd),
                "failed": sum(v["passed"] is False for v in fd),
                "near_zero": sum(v["near_zero"] for v in fd),
            },
            "F3": {},
        }
        for g in GROUPS:
            comps = [r["F3"][g]["comparisons"] for r in rows]
            result["F3"][g] = {k: averages([c[k] for c in comps]) for k in comps[0]}
        if e == "NSE":
            result["gate_confusion"] = sum(
                (Counter(r["NSE"]["gate_confusion"]) for r in rows), Counter()
            )
            result["support"] = averages(
                [{"jaccard": r["NSE"]["jaccard"]} for r in rows]
            )
    fields = (
        *st.METRICS,
        "n_cols",
        "update_norm",
        "nll_before",
        "nll_after",
        "directional_derivative",
        "activation_sum",
    )
    kn_table = {
        a: averages([{k: r[k] for k in fields} for r in arms if r["name"] == a])
        for a in kn.ARMS
    }
    return summary, kn_table


def evaluate():
    pairs, arms = [], []
    for tag in TAGS:
        src = st.source(tag)
        rows = st.read(src, "fidelity", KEY)
        placement = anchors(src)
        if rows.keys() != expected():
            raise ValueError("Incomplete fidelity or KN journals")
        for (i, k, a), r in rows.items():
            p = (
                placement[i, a]
                if k == "pair"
                else ed.GLOBAL
                if a == "Global-GT"
                else placement[i, "KN"]
            )
            if not r["weight_restored"] or r["anchor"] != p:
                raise ValueError("Invalid fidelity record")
            (pairs if k == "pair" else arms).append(dict(model=tag, **r))
    summary, kn_table = summarize(pairs, arms)
    lines = [
        "# Fresh-5 · 135 action pairs and 120 KN diagnoses",
        "",
        "F1 compares production forecasts to observed BF16 weight differences with FP64 contractions. Undefined ratios and correlations are omitted from means.",
        "F2 uses FP32 with TF32 disabled, primary h = 0.003. For norms above 50 the unit-direction differences are rescaled by the recorded norm. Near-zero VJPs are reported separately.",
        "F3 uses fixed worst-token contrasts for targets and W0 top-two contrasts for preservation. Dynamic margins retain the W0 positive token. The UNESCO headquarters substitution is rephrased to avoid WikiBank48.",
        "",
        "|Editor|c_W|r_W|E_W|abs log2 ratio|Both zero|Mismatch|FD pass|Fail|Near zero|",
        "|---|" + "---:|" * 9,
    ]
    for e, r in summary.items():
        vals = [r["F1"][k] for k in ("c_W", "r_W", "E_W", "abs_log2_r_W")]
        lines.append(
            f"|{e}|"
            + "|".join(map(st.fmt, vals))
            + f"|{r['status']['exact_zero']}|{r['status']['action_mismatch']}|"
            + "|".join(map(str, r["F2"].values()))
            + "|"
        )
    lines += [
        "",
        f"NSE jointly observed pass gates {dict(summary['NSE']['gate_confusion'])}. Mean active-column Jaccard {st.fmt(summary['NSE']['support']['jaccard'])}.",
    ]
    for g in GROUPS:
        lines += [
            "",
            f"## F3 · {g}",
            "",
            "|Editor|Comparison|Cosine|Pearson|Spearman|Rel L2|Sign|",
            "|---|---|" + "---:|" * 5,
        ]
        for e, r in summary.items():
            for k, v in r["F3"][g].items():
                if "_vs_" in k:
                    lines.append(f"|{e}|{k}|" + "|".join(map(st.fmt, v.values())) + "|")
    lines += [
        "",
        "## KN",
        "",
        f"Greedy and old-fact labels coincide on {sum(r['name'] == 'A0' and r['greedy'] == r['truth'] for r in arms)}/15 requests.",
        "",
        "|Arm|H|Eff|Gen|Loc|KR|Columns|Norm|NLL before|NLL after|Derivative|Activation sum|",
        "|---|" + "---:|" * 11,
    ]
    for a, r in kn_table.items():
        lines.append(f"|{a}|" + "|".join(map(st.fmt, r.values())) + "|")
    probe_texts = {i: prompts(src.records[i].req) for i in IDS}
    st.report(
        "fidelity_kn",
        {
            "summary": summary,
            "kn": kn_table,
            "probes": probe_texts,
            "pairs": pairs,
            "arms": arms,
        },
        lines,
    )


if __name__ == "__main__":
    st.cli(run, evaluate)
