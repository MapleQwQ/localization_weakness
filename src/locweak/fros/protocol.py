"""Immutable panel, canonical endpoints and replay checks."""

import json
import math
from hashlib import sha256
from pathlib import Path

from ..dsv_prod.registry import PILOT20, ROOT, TAGS
from ..empirical.config import PHASE7_MODELS
from ..method_v9 import data
from ..phase4_utils import atomic_write, fingerprint

OUT = ROOT / "results/phase13_fros"
EDITORS = data.EDITORS
TOLERANCE = {
    "param_update_norm": {"rel_tol": 0.01, "abs_tol": 0.0},
    "nll_after": {"rel_tol": 0.01, "abs_tol": 0.001},
}
METRICS = {"H": "h_score", "Eff": "eff", "Gen": "gen", "Loc": "loc", "KR": "kr"}


def protocol():
    return json.loads((data.P8 / "protocol_lock.json").read_text())


def fixed(tag):
    return {e: protocol()["top_mean_2"][tag][e][0] for e in EDITORS}


def layers(tag):
    depth = PHASE7_MODELS[tag].depth
    shared = sorted(set(range(0, depth, 4)) | set(fixed(tag).values()))
    if len(shared) != (7, 9, 11)[TAGS.index(tag)] or not set(shared) <= set(
        range(depth)
    ):
        raise ValueError(f"Changed shared layer set: {tag} {shared}")
    return shared


def keys(tag):
    if tuple(data.PILOT_20_IDS) != PILOT20:
        raise ValueError("Inconsistent Pilot-20")
    shared = layers(tag)
    return {(e, i, p) for e in EDITORS for i in PILOT20 for p in shared}


def canonical(tag):
    """Only Pilot rows from the two historical development scans."""
    expected = keys(tag)
    rows = {}
    for editor in EDITORS:
        ident = data.identity(tag, editor)
        stem = f"{tag}_{editor}"
        for phase in (7, 8):
            directory = (data.P7 if phase == 7 else data.P8) / "scans"
            if phase == 7:
                paths = directory.glob(stem + "_empirical_shard*.jsonl")
                cases = data.EMP10
                src = ident
            else:
                paths = [directory / (stem + ".jsonl")]
                cases = data.HIST10
                src = json.loads((directory / (stem + ".identity.json")).read_text())
                if (
                    src["lock"] != fingerprint(protocol())
                    or src["split"] != "independent_eval"
                    or any(
                        src[k] != ident[k]
                        for k in ("model", "editor", "hyperparameters")
                    )
                ):
                    raise ValueError(f"Inconsistent phase 8 identity {stem}")
            digest = fingerprint(src)
            for r in data.jsonl(paths):
                key = (editor, r["case_id"], r["layer"])
                if key not in expected:
                    continue
                if (
                    key in rows
                    or key[1] not in cases
                    or r["fingerprint"] != digest
                    or r["weight_restored"] is not True
                    or r.get("model", tag) != tag
                    or r.get("editor", editor) != editor
                    or r.get("split", src["split"]) != src["split"]
                ):
                    raise ValueError(f"Invalid official endpoint {tag} {key}")
                rows[key] = r
    if rows.keys() != expected:
        raise ValueError(f"Missing Pilot endpoints for {tag}")
    return rows


def identity(tag, editor, layer):
    src = data.identity(tag, editor)
    return {
        "model": src["model"],
        "config": fingerprint(dict(src["hyperparameters"], rewrite_layer=layer)),
    }


def mismatches(row, official):
    """Do not access outcome metrics here."""
    bad = []
    if (row["case_id"], row["layer"]) != (official["case_id"], official["layer"]):
        bad.append("endpoint")
    for k, v in identity(row["tag"], row["editor"], row["layer"]).items():
        if row.get(k) != v:
            bad.append(k)
    if row.get("weight_restored") is not True:
        bad.append("weight_restored")
    if row.get("source") != official["fingerprint"]:
        bad.append("source")
    for k, opts in TOLERANCE.items():
        if not math.isfinite(row[k]) or not math.isclose(row[k], official[k], **opts):
            bad.append(k)
    return bad


def signature(tag):
    # Reject stale, mixed partial runs after any collector change.
    digest = sha256()
    for name in ("protocol", "probes", "runner", "response", "scores"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    for name in (
        "method_v12/r6_surrogate",
        "method_v9/trajectory",
        "model_utils",
        "editors/rome_editor",
        "empirical/alphaedit_editor",
        "editors/base",
        "empirical/config",
        "empirical/fast_eval",
        "weight_guard",
    ):
        digest.update(
            (Path(__file__).resolve().parents[1] / (name + ".py")).read_bytes()
        )
    return fingerprint(
        [tag, layers(tag), digest.hexdigest(), data.MANIFEST_SHA, TOLERANCE]
    )


def read(tag):
    path = OUT / f"{tag}.jsonl"
    if not path.exists():
        return {}
    valid, stamp = keys(tag), signature(tag)
    rows = {}
    for row in data.jsonl([path]):
        key = row["editor"], row["case_id"], row["layer"]
        if (
            key not in valid
            or key in rows
            or row["tag"] != tag
            or row["signature"] != stamp
        ):
            raise ValueError(f"Unexpected, duplicate or stale record {key}")
        rows[key] = row
    return rows


def commit(tag, rows):
    raw = "".join(
        json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
        for row in rows.values()
    ).encode()
    if len(raw) > 45_000_000:
        raise ValueError("Per-model journal budget exceeded")
    atomic_write(OUT / f"{tag}.jsonl", lambda f: f.write(raw))
