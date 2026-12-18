"""Read-only reuse of verified production endpoints. Journal only new Fresh-20 work."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, time_ns

import torch

from ..empirical.journal import journal, merged
from ..model_utils import get_num_layers
from ..phase4_utils import file_sha, fingerprint, save
from . import adapters, covariance, r9_probes
from . import editors as ed
from . import step6_v3_evaluate as baseline
from . import step6_v3_runner as native
from .bank import PRESERVATION
from .espe import selections
from .r9_data import DEST, trajectories
from .registry import FRESH20, MANIFEST_SHA, OUT, PHASE, TAGS, development

KEY = ("case_id",)
POINT = ("case_id", "editor", "anchor")
AUDIT = FRESH20[:2]
WINDOW = ("MEMIT", "PMET", "NSE")
# SHA-256 of the identity, endpoint data and placement data respectively.
FROZEN = {
    "gpt-j-6b": (
        "6c299e7c45bc709715499e191ecfa23724f4a0b3720dd214328684d8ae49b5b4",
        "8b8603dc68d69e33cb16442a97bf226a71d4957916c260698749c376d4ab906c",
        "8a673647b9aa5c2d02b5c72e1d11a2e62d7106d11091f71030de64b992bc5025",
    ),
    "llama3.1": (
        "d5d2c1e376c3ebb2f2971afbc0f3e2ca2699a06392aed87ab5d446098af2986b",
        "cbe444ee5ecd15b67ea64ef9e0418c720e279b762130a32146c05ffa03f8d156",
        "0769a95383fa6b0b9a140d851264979050230cfea361b2f7067f1034dfd37389",
    ),
    "qwen3-8B": (
        "2d065251d50dedde2726987b95c3ab728322c23c1c2ff22fa7246fbd3c1825bd",
        "b37c54719d6ed402bacbfcc479510dcb3f5b670ca3084ec679e6756f92ff9048",
        "c4fb7d58b9e84e876b215cda00e71147b34476272cfbe795ae33656ed9957fa5",
    ),
}


def frozen(tag, root=OUT):
    path = root / tag
    files = ("endpoints.identity.json", "endpoints.jsonl", "placements.jsonl")
    if tuple(file_sha(path / f) for f in files) != FROZEN[tag]:
        raise ValueError(f"Changed frozen journals {tag}")
    meta = json.loads((path / files[0]).read_text())
    configs = {e: ed.config(tag, e) for e in ed.EDITORS}
    model = development()[2][tag]
    requests = native.cases(tag, model)
    if (
        meta["identity"]["model"] != model
        or meta["identity"]["manifest"] != MANIFEST_SHA
        or meta["requests"] != fingerprint([(asdict(r), n) for r, n in requests])
        or meta["configs"] != json.loads(json.dumps({e: asdict(c) for e, c in configs.items()}))
        or meta["mmlu"] != file_sha(native.MMLU_EVAL_PATH)
        or any(file_sha(Path(__file__).parent / (k + ".py")) != v for k, v in meta["code"].items())
    ):
        raise ValueError(f"Frozen configuration mismatch {tag}")
    rows = baseline.read_model(root, tag, FRESH20)
    points = merged(path, "endpoints", POINT)
    return meta, {(r["case_id"], r["editor"]): r for r in rows}, points


def descriptor(tag, records):
    files = ("espe", "r9_probes", "r9_data", "r9_fresh20_runner")
    return {
        "tag": tag,
        "ids": list(FRESH20),
        "audit": list(AUDIT),
        "frozen": list(FROZEN[tag]),
        "sub": fingerprint({i: r.sub for i, r in records.items()}),
        "code": {k: file_sha(Path(__file__).with_name(k + ".py")) for k in files},
    }


def check_live(meta, identity, cov, depth, templates, panel):
    if (
        meta["identity"] != {"model": identity, "cov": cov, "manifest": MANIFEST_SHA}
        or depth != meta["depth"]
        or list(templates) != meta["templates"]
        or list(panel.base_correct_indices) != meta["panel"]
    ):
        raise ValueError("Live configuration differs from frozen endpoints")


def verify_choices(plans, ids, configs, depth):
    if set(plans) != {(i,) for i in ids}:
        raise ValueError("Incomplete selections")
    keys = set()
    for (i,), plan in plans.items():
        if plan["decisions"].keys() != configs.keys():
            raise ValueError("Wrong editors")
        for e, r in plan["decisions"].items():
            hp = configs[e]
            results = selections(*(r[k] for k in ("A", "phi_pos", "sigma_ctx", "m_pos", "d_sub")))
            if (
                len(r["A"]) != depth - hp.width + 1
                or r["picks"] != {a: v.anchor for a, v in results.items()}
                or r["status"] != {a: v.status for a, v in results.items()}
                or ("fidelity" in r) != (i in AUDIT and e in WINDOW)
            ):
                raise ValueError(f"Placement mismatch {i}/{e}")
            if e == "NSE":
                gate = r["gate"]
                norms = gate["norms"]
                if (
                    (gate["lower"], gate["upper"]) != (hp.lower_bound, hp.upper_bound)
                    or len(norms) != len(r["A"])
                    or sum(n <= hp.lower_bound for n in norms) != gate["low"]
                    or sum(n >= hp.upper_bound for n in norms) != gate["high"]
                    or any(
                        a != 0 and not hp.lower_bound < n < hp.upper_bound
                        for n, a in zip(norms, r["A"], strict=True)
                    )
                ):
                    raise ValueError(f"Inconsistent initial gate for {i}")
            for p in r["picks"].values():
                if p is not None:
                    hp.layers(p, depth)
                    keys.add((i, e, p))
    return keys


def validate_points(points, expected, configs, depth, panel_size):
    if set(points) != expected:
        raise ValueError("Unexpected or missing Round 9 endpoints")
    for (i, e, p), point in points.items():
        if (
            point["weight_restored"] is not True
            or point["layers"] != list(configs[e].layers(p, depth))
            or any(not 0 <= point[k] <= 1 for k in baseline.METRICS)
            or point[baseline.METRICS[-1]]
            != baseline.compute_empirical_h(*(point[k] for k in baseline.METRICS[:-1]))
            or point["n_mmlu_base_correct"] != panel_size
            or point["kr"] != point["n_mmlu_retained"] / panel_size
            or point["loc"] != point["n_loc_retained"] / point["n_loc_base_correct"]
        ):
            raise ValueError(f"Invalid new endpoint {i}/{e}/{p}")


def execute(
    model, tok, requests, records, configs, moments, panel, templates, base, points, directory, meta
):
    """Recover torn lines under the writer locks. Localize stripped requests before joining outcomes."""
    depth = get_num_layers(model)
    ids = tuple(r.id for r, _ in requests)
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(FRESH20) or set(ids) != records.keys():
        raise ValueError("Expected unique registered Fresh-20 requests")
    cases = {r.id: (r, n) for r, n in requests}
    with (
        journal(directory, "placements", meta, KEY) as (seen, append),
        journal(directory, "endpoints", meta, POINT) as (done, save_point),
    ):
        preservation = None
        if len(seen) < len(ids):
            preservation = ed.block_data(model, tok, PRESERVATION, range(depth))
            bank = adapters.capture_bank(model, tok, configs)
            for i in ids:
                if (i,) in seen:
                    continue
                rec = records[i]
                row = r9_probes.locate(
                    model,
                    tok,
                    rec.req,
                    configs,
                    bank,
                    moments,
                    templates,
                    preservation,
                    base[i, "KN"]["plan"],
                    rec.sub,
                    audit=i in AUDIT,
                )
                append(row)
                print(meta["tag"], i, "localized", row["wall_s"], flush=True)
            del bank
        plans = merged(directory, "placements", KEY)
        needed = verify_choices(plans, ids, configs, depth) - points.keys()
        if not done <= needed:
            raise ValueError("Unrequested or duplicate edit")
        todo = sorted(needed - done, key=lambda k: (k[2], k[1], k[0]))
        if todo and preservation is None:
            preservation = ed.block_data(model, tok, PRESERVATION, range(depth))
        before = {}
        for j, (i, e, p) in enumerate(todo, 1):
            req, neighbors = cases[i]
            if i not in before:
                before[i] = native.compute_target_nll(model, tok, req.prompt, req.target)
            panel.prepare_layer(model, p)
            point = native.endpoint(
                model,
                tok,
                req,
                neighbors,
                e,
                p,
                configs[e],
                panel,
                before[i],
                records[i].req,
                moments=moments,
                contexts=templates,
                plan=base[i, e].get("plan"),
                preservation=preservation,
            )
            save_point(point)
            print(meta["tag"], f"{j}/{len(todo)}", e, i, p, flush=True)
        extra = merged(directory, "endpoints", POINT)
        validate_points(extra, needed, configs, depth, len(panel.base_correct_indices))
    return len(extra)


def run(tag, device):
    started_ns = time_ns()
    start = perf_counter()
    meta, base, points = frozen(tag)
    records = trajectories(tag, fresh_only=True)
    identity = descriptor(tag, records)
    directory = DEST / "fresh20" / tag
    model, tok, checkpoint = native.load_model_bf16(tag, device_map={"": device})
    requests = native.cases(tag, checkpoint)
    configs = {e: ed.config(tag, e) for e in ed.EDITORS}
    moments, cov = covariance.load_moments(
        model, tag, checkpoint, PHASE / "r8_step6_part2/cov_scaled", DEST / "cov_meta"
    )
    templates = ed.templates(model, tok)
    panel = native.PreparedMMLUPanel(model, tok, batch_size=64)
    check_live(meta, checkpoint, cov, get_num_layers(model), templates, panel)
    ready = native.clock(model)
    count = execute(
        model, tok, requests, records, configs, moments, panel, templates, base, points, directory, identity
    )
    elapsed = native.clock(model) - start
    save(
        directory / "timing.json",
        {
            "identity": fingerprint(identity),
            "started_ns": started_ns,
            "finished_ns": time_ns(),
            "setup_s": ready - start,
            "wall_s": elapsed,
            "reused": len(points),
            "new": count,
        },
    )
    print(tag, "verified", len(points), "frozen", count, "new", elapsed, "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=TAGS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.model, torch.device(args.device))
