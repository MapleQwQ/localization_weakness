"""Resume by request. Publish complete model-specific banks under an inter-shard lock."""

from collections import Counter

import torch
from ..assets import read_json
from ..empirical.config import RESULTS_DIR, load_model_bf16
from ..empirical.journal import journal, merged
from ..empirical.runner import _editor
from ..phase4_utils import fingerprint, freeze, lock, save
from ..types import LocalizationResult
from .data import DATA, OUT, PANELS, SCAN_SPLIT_SHA, SelectorInput, guard, panel
from .hook_verify import verify
from .operators import operators
from .portfolio import calibrated
from .probes import generate
from .scorers import score, timestamp


def balanced(rows):
    first = {}
    for r in rows:
        first.setdefault(r["metadata"]["relation_id"], r)
    if len(first) != 10:
        raise ValueError("Expected ten empirical relations")
    return list(first.values())


def coverage(records):
    totals = Counter()
    for record in records.values():
        probes = record["probes"]
        for kind in ("pos_prefix", "pos_suffix", "same_old", "stable_base"):
            count = sum(p.get("kind", p["group"]) == kind for p in probes)
            totals[kind] += int(count > 0)
            totals[kind + "_probes"] += count
        totals["suffix_attempts"] += record["suffix_attempts"]
    return dict(
        **totals,
        requests=len(records),
        suffix_pass_rate=(
            totals["pos_suffix_probes"] / totals["suffix_attempts"]
            if totals["suffix_attempts"]
            else None
        ),
    )


def run(task, model_tag, editor, split, shard_idx, num_shards):
    guard(split)
    if not 0 <= shard_idx < num_shards:
        raise ValueError("Invalid shard")
    if task != "probes" and split != "empirical":
        raise ValueError("Scoring and verification require empirical cases")
    rows = panel(split)
    cases = [SelectorInput.strip(r) for r in (balanced(rows) if task == "hook-verify" else rows)]
    model, tok, meta = load_model_bf16(model_tag)
    torch.manual_seed(42)
    bank_stem = f"probes_{model_tag}_{split}"
    bank_path = DATA / (bank_stem + ".json")
    identity = dict(version=1, model=meta, panel=PANELS[split], split=split, seed=42)
    directory, stem = DATA, bank_stem
    if task != "probes":
        bank = read_json(bank_path)
        if bank["identity"] != identity or set(bank["records"]) != {r["id"] for r in rows}:
            raise ValueError("Invalid probe bank")
        pf = calibrated(model_tag, editor)
        freeze(OUT / f"portfolio_{model_tag}_{editor}.json", pf)
        candidates = sorted(set(pf["greedy_complementary"]["8"] + pf["top_mean"]["2"]))
        editors = {}
        for name in ("rome", "alphaedit"):
            editors[name] = _editor(model_tag, name, None, None)
            scan = read_json(RESULTS_DIR / "scans" / f"{model_tag}_{name}_empirical.identity.json")
            cov = read_json(RESULTS_DIR / "cov_cache" / model_tag / "metadata.json")
            config = editors[name].config(model, LocalizationResult("audit", (0,)))
            if (
                scan["model"] != meta
                or fingerprint(scan["hyperparameters"]) != fingerprint(config)
                or fingerprint(cov) != scan["cov_sha256"]
                or scan["splits_sha256"] != SCAN_SPLIT_SHA
            ):
                raise ValueError("Editor, covariance or checkpoint differs from scan")
        identity = dict(**identity, editor=editor, portfolio=pf, bank=fingerprint(bank))
        directory, stem = OUT, f"{task}_{model_tag}_{editor}_{split}"
    with journal(directory, stem, identity, ("case_id",), shard=shard_idx, shards=num_shards) as (
        seen,
        write,
    ):
        for r in cases[shard_idx::num_shards]:
            if (r.id,) in seen:
                continue
            if task == "probes":
                write(dict(case_id=r.id, **generate(model, tok, r)))
                continue
            probes = bank["records"][r.id]["probes"]
            layers = pf["greedy_complementary"]["2"] if task == "hook-verify" else pf["all_layers"]
            start = timestamp(model)
            op = operators(model, tok, r, editors[editor], layers)
            setup_s = timestamp(model) - start
            if task == "hook-verify":
                write(verify(model, tok, r, probes, op, layers))
            else:
                other = operators(
                    model, tok, r, editors["alphaedit" if editor == "rome" else "rome"], layers
                )
                write(
                    dict(
                        **score(model, tok, r, probes, op, other, candidates), operator_setup_s=setup_s
                    )
                )
    if task == "probes":
        with lock(DATA / (stem + ".publish.lock")):
            joined = merged(DATA, stem, ("case_id",))
            if len(joined) == len(cases):
                records = {r.id: joined[r.id,] for r in cases}
                save(bank_path, dict(identity=identity, records=records, coverage=coverage(records)))
