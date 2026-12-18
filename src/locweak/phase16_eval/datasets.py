"""Dataset normalization, W0 base-only screening, disjoint bank/cal/test splitting,
and dual-protocol evaluation (Unified Empirical + FiDAL-native) for Phase 16-17.

Supported datasets:
  - wiki_cf     : KnowEdit WikiDataCounterfact (test_cf.json + train_cf.json for unlabeled bank)
  - wiki_recent : KnowEdit WikiDataRecent (recent_test.json + recent_train.json for unlabeled bank)
  - zsre        : KnowEdit ZsRE (ZsRE-test-all.json, partitioned into strictly disjoint bank / cal / test)
  - cf_sealed   : CounterFact 1,385 sealed common-valid pool (CAL20 reused; fresh unlabeled bank from raw CF)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from ..assets import ROOT, read_json
from ..editors.rome_editor import ROMEConfig
from ..empirical.alphaedit_editor import AlphaEditConfig
from ..empirical.config import COUNTERFACT_PATH, DATA_DIR as PHASE7_DATA_DIR, PHASE7_MODELS
from ..eval.factual_eval import FactualEvaluator
from ..model_utils import generate_text, subject_tokens
from ..phase4_utils import atomic_write, norm_text
from ..types import EditRequest
from .ros_frozen import BANK_SIZE, LocatorInput, deterministic_bank_sample, gen3_contexts

RAW_DIR = ROOT / "data/phase16_formal/raw"
PREP_DIR = ROOT / "data/phase16_formal/prepared"

KNOWEDIT_DATASETS = ("wiki_cf", "wiki_recent", "zsre")
ALL_DATASETS = ("wiki_cf", "wiki_recent", "zsre", "cf_sealed")

MAX_LOC_PROMPTS = 10
MAX_PORT_PROMPTS_PER_CAT = 3


def flatten_aliases(val: Any) -> list[str]:
    """Flatten KnowEdit's nested str / list[str] / list[list[str]] target representations."""
    out: list[str] = []

    def _rec(x: Any) -> None:
        if x is None:
            return
        if isinstance(x, str):
            s = " ".join(x.split())
            if s:
                out.append(s)
        elif isinstance(x, (list, tuple)):
            for item in x:
                _rec(item)

    _rec(val)
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for s in out:
        k = s.casefold()
        if k not in seen:
            seen.add(k)
            uniq.append(s)
    return uniq


def matches_any_alias(output_text: str, aliases: list[str]) -> bool:
    """Exact prefix/word-boundary match (FactualEvaluator.matches_target) against any accepted alias."""
    matches = FactualEvaluator.matches_target
    return any(matches(output_text, alias) for alias in aliases if alias.strip())


def _parse_knowedit_row(dataset: str, idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize one KnowEdit JSON entry into unified + FiDAL-native schema."""
    subject = str(row.get("subject") or "").strip()
    prompt = str(row.get("prompt") or "").strip()
    target_new_list = flatten_aliases(row.get("target_new"))
    if not subject or not prompt or not target_new_list:
        return None
    target_new = target_new_list[0]
    if subject not in prompt:
        return None

    old_aliases = flatten_aliases(row.get("ground_truth"))
    original_target = old_aliases[0] if old_aliases else ""

    rephrase_raw = row.get("rephrase") or row.get("rephrase_prompt") or ""
    rephrase_list = flatten_aliases(rephrase_raw)
    gen_prompts = [p for p in rephrase_list if p.strip()]
    if not gen_prompts:
        return None

    # Locality prompts: preserve RSA / FA categories for FiDAL-native breakdown
    loc_entries: list[dict[str, Any]] = []
    loc_dict = row.get("locality") or {}
    for cat in ("Relation_Specificity", "Forgetfulness"):
        items = loc_dict.get(cat) or []
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            lp = str(item.get("prompt") or "").strip()
            aliases = flatten_aliases(item.get("ground_truth"))
            if lp and aliases:
                loc_entries.append({"prompt": lp, "targets": aliases, "category": cat})
            if len(loc_entries) >= MAX_LOC_PROMPTS:
                break
        if len(loc_entries) >= MAX_LOC_PROMPTS:
            break

    if not loc_entries:
        return None

    # Portability prompts: SAA, LGA, RA for FiDAL-native reporting
    port_entries: dict[str, list[dict[str, Any]]] = {}
    port_dict = row.get("portability") or {}
    for cat in ("Subject_Aliasing", "Logical_Generalization", "Reasoning"):
        items = port_dict.get(cat) or []
        parsed_cat: list[dict[str, Any]] = []
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                pp = str(item.get("prompt") or "").strip()
                aliases = flatten_aliases(item.get("ground_truth"))
                if pp and aliases:
                    parsed_cat.append({"prompt": pp, "targets": aliases})
                if len(parsed_cat) >= MAX_PORT_PROMPTS_PER_CAT:
                    break
        if parsed_cat:
            port_entries[cat] = parsed_cat

    return {
        "case_id": f"{dataset}_{idx}",
        "dataset": dataset,
        "subject": subject,
        "prompt": prompt,
        "target": target_new,
        "target_aliases": target_new_list,
        "original_target": original_target,
        "original_aliases": old_aliases,
        "generalization_prompts": gen_prompts,
        "locality": loc_entries,  # [{prompt, targets: [str], category}]
        "portability": port_entries,  # {cat: [{prompt, targets: [str]}]}
        "relation_id": dataset,  # KnowEdit has no explicit Wikidata P-id; dataset-level stratum
    }


def load_raw_knowedit(dataset: str) -> tuple[list[dict[str, Any]], list[LocatorInput]]:
    """Return (test_candidates, unlabeled_bank_candidates) with strictly disjoint subjects."""
    if dataset == "wiki_cf":
        test_raw = json.loads((RAW_DIR / "wiki_counterfact_test.json").read_text())
        train_raw = json.loads((RAW_DIR / "wiki_counterfact_train.json").read_text())
        test_rows = [r for i, x in enumerate(test_raw) if (r := _parse_knowedit_row(dataset, i, x)) is not None]
        # Deduplicate test rows by normalized subject deterministically
        test_dedup = _dedup_by_subject(test_rows)
        test_subjs = {norm_text(r["subject"]) for r in test_dedup}
        bank_cands = []
        for i, x in enumerate(train_raw):
            s = str(x.get("subject") or "").strip()
            p = str(x.get("prompt") or "").strip()
            if s and p and s in p and norm_text(s) not in test_subjs:
                bank_cands.append(LocatorInput(case_id=f"wiki_cf_train_{i}", subject=s, prompt=p))
        return test_dedup, bank_cands

    if dataset == "wiki_recent":
        test_raw = json.loads((RAW_DIR / "wiki_recent_test.json").read_text())
        train_raw = json.loads((RAW_DIR / "wiki_recent_train.json").read_text())
        test_rows = [r for i, x in enumerate(test_raw) if (r := _parse_knowedit_row(dataset, i, x)) is not None]
        test_dedup = _dedup_by_subject(test_rows)
        test_subjs = {norm_text(r["subject"]) for r in test_dedup}
        bank_cands = []
        for i, x in enumerate(train_raw):
            s = str(x.get("subject") or "").strip()
            p = str(x.get("prompt") or "").strip()
            if s and p and s in p and norm_text(s) not in test_subjs:
                bank_cands.append(LocatorInput(case_id=f"wiki_recent_train_{i}", subject=s, prompt=p))
        return test_dedup, bank_cands

    if dataset == "zsre":
        all_raw = json.loads((RAW_DIR / "zsre_test.json").read_text())
        parsed = [r for i, x in enumerate(all_raw) if (r := _parse_knowedit_row(dataset, i, x)) is not None]
        dedup = _dedup_by_subject(parsed)
        # Deterministically split into bank pool (first 120 hashed unique subjects) vs cal+test pool
        hashed = sorted(
            dedup,
            key=lambda r: hashlib.sha256(f"Phase16-ZsRE-Partition-v1|{r['case_id']}|{r['subject']}".encode()).hexdigest(),
        )
        bank_pool = hashed[:120]
        eval_pool = hashed[120:]
        bank_cands = [
            LocatorInput(case_id=r["case_id"], subject=r["subject"], prompt=r["prompt"]) for r in bank_pool
        ]
        return eval_pool, bank_cands

    raise ValueError(f"Unknown KnowEdit dataset: {dataset}")


def _dedup_by_subject(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        key = norm_text(r["subject"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def to_edit_request(row: dict[str, Any]) -> EditRequest:
    """Convert a normalized formal-eval record to EditRequest (for editors & locators)."""
    # Locality list of (prompt, first_alias) for EditRequest compatibility; full alias lists
    # are stored in metadata["locality_full"] for exact evaluation.
    loc_pairs = [(x["prompt"], x["targets"][0]) for x in row["locality"]]
    return EditRequest(
        id=str(row["case_id"]),
        task="factual",
        prompt=row["prompt"],
        target=row["target"],
        original_target=row.get("original_target", ""),
        subject=row["subject"],
        generalization_prompts=list(row["generalization_prompts"]),
        locality=loc_pairs,
        clean_prompt="",
        metadata={
            "dataset": row["dataset"],
            "relation_id": row.get("relation_id", row["dataset"]),
            "target_aliases": row.get("target_aliases", [row["target"]]),
            "locality_full": row["locality"],
            "portability": row.get("portability", {}),
        },
    )


def to_locator_input(row: dict[str, Any]) -> LocatorInput:
    """Extract ONLY locator-visible fields (data-isolation boundary for frozen ROS)."""
    return LocatorInput(
        case_id=str(row["case_id"]),
        subject=str(row["subject"]),
        prompt=str(row["prompt"]),
    )


def screen_candidates_for_model(
    model,
    tokenizer,
    rows: list[dict[str, Any]],
    *,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Base-model-only W0 screening (zero edits!).

    Checks:
      1. Subject tokens locate cleanly under ROME, AlphaEdit, and ROS Gen3 templates + KL prompt.
      2. W0 does NOT already predict target_new on prompt (non-trivial edit).
      3. >= 1 locality prompt is answered correctly by W0 (non-vacuous Loc).
      4. Records whether W0 already predicts original_target (informative stratum, not forced on insertion).
    """
    templates = set(ROMEConfig().context_templates)
    templates.update(t for group in AlphaEditConfig().context_templates for t in group)

    ready: list[dict[str, Any]] = []
    results: dict[str, dict[str, Any]] = {}

    for r in rows:
        cid = r["case_id"]
        res = results[cid] = {
            "case_id": cid,
            "reason": "subject_tokens",
            "base_correct_loc_indices": [],
            "base_knows_old": False,
        }
        try:
            all_ctx = [*(t.format(r["prompt"]) for t in templates), *gen3_contexts(r["prompt"]), f"{r['subject']} is a"]
            for p in all_ctx:
                subject_tokens(tokenizer, p, r["subject"])
        except ValueError:
            continue
        ready.append(r)

    if ready:
        # 1. Check base model generation on edit prompt (batched)
        for start in range(0, len(ready), batch_size):
            batch = ready[start : start + batch_size]
            outs = generate_text(model, tokenizer, [r["prompt"] for r in batch], 12, use_cache=True)
            for r, text in zip(batch, outs, strict=True):
                cid = r["case_id"]
                if matches_any_alias(text, r["target_aliases"]):
                    results[cid]["reason"] = "already_target_new"
                    continue
                if r.get("original_aliases"):
                    results[cid]["base_knows_old"] = matches_any_alias(text, r["original_aliases"])
                results[cid]["reason"] = "neighborhood_pending"

        # 2. Check base model accuracy & base outputs on locality prompts
        local_jobs: list[tuple[str, int, str, list[str]]] = []
        for r in ready:
            cid = r["case_id"]
            if results[cid]["reason"] == "neighborhood_pending":
                results[cid]["base_loc_outputs"] = {}
                for idx, loc_item in enumerate(r["locality"]):
                    local_jobs.append((cid, idx, loc_item["prompt"], loc_item["targets"]))

        for start in range(0, len(local_jobs), batch_size):
            group = local_jobs[start : start + batch_size]
            outs = generate_text(model, tokenizer, [p for _, _, p, _ in group], 12, use_cache=True)
            for (cid, idx, _, aliases), text in zip(group, outs, strict=True):
                norm_out = " ".join(text.casefold().split())
                if norm_out:
                    # Store first k words (matching EasyEdit's target-length base output preservation)
                    gt_words = max(1, len(aliases[0].split())) if aliases else 1
                    results[cid]["base_loc_outputs"][str(idx)] = " ".join(norm_out.split()[:gt_words])
                if matches_any_alias(text, aliases):
                    results[cid]["base_correct_loc_indices"].append(idx)

        for r in ready:
            cid = r["case_id"]
            if results[cid]["reason"] == "neighborhood_pending":
                if results[cid]["base_correct_loc_indices"]:
                    results[cid]["reason"] = "valid"
                elif r["dataset"] == "zsre" and results[cid].get("base_loc_outputs"):
                    # EasyEdit/FiDAL official ZsRE locality convention: pre-to-post base output preservation
                    results[cid]["reason"] = "valid_base_preservation"
                else:
                    results[cid]["reason"] = "no_base_correct_loc"

    return [results[r["case_id"]] for r in rows]


def evaluate_post_edit_unified(
    model,
    tokenizer,
    row: dict[str, Any],
    base_correct_loc_indices: list[int],
    *,
    max_new_tokens: int = 12,
    base_loc_outputs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Single batched greedy-generation pass computing BOTH Unified Empirical and FiDAL-native metrics.

    On wiki_cf, wiki_recent, and cf_sealed: Loc checks ground-truth factual retention on
    base_correct_loc_indices. On zsre (following EasyEdit/FiDAL official ZsRE locality convention):
    when base_loc_outputs is supplied, Loc checks pre-to-post base output preservation across
    all non-empty locality prompts.
    """
    prompts: list[str] = [row["prompt"]]
    n_gen = len(row["generalization_prompts"])
    prompts.extend(row["generalization_prompts"])

    use_base_pres = (row.get("dataset") == "zsre") and bool(base_loc_outputs)
    if use_base_pres:
        loc_indices = sorted(int(k) for k in base_loc_outputs)
        loc_items = [row["locality"][i] for i in loc_indices]
    else:
        loc_indices = list(base_correct_loc_indices)
        loc_items = [row["locality"][i] for i in loc_indices]
    n_loc = len(loc_items)
    prompts.extend(item["prompt"] for item in loc_items)

    # Portability prompts (FiDAL-native)
    port_slices: dict[str, tuple[int, int, list[list[str]]]] = {}
    cursor = 1 + n_gen + n_loc
    for cat in ("Subject_Aliasing", "Logical_Generalization", "Reasoning"):
        items = row.get("portability", {}).get(cat) or []
        if items:
            prompts.extend(x["prompt"] for x in items)
            port_slices[cat] = (cursor, cursor + len(items), [x["targets"] for x in items])
            cursor += len(items)

    outputs = generate_text(model, tokenizer, prompts, max_new_tokens, use_cache=True)

    target_aliases = row.get("target_aliases") or [row["target"]]
    eff = int(matches_any_alias(outputs[0], target_aliases))

    gen_outs = outputs[1 : 1 + n_gen]
    gen_ok = sum(matches_any_alias(t, target_aliases) for t in gen_outs)
    gen = gen_ok / n_gen if n_gen else None

    loc_outs = outputs[1 + n_gen : 1 + n_gen + n_loc]
    if use_base_pres:
        loc_hits = [
            int(FactualEvaluator.matches_target(t, base_loc_outputs[str(idx)]))
            for t, idx in zip(loc_outs, loc_indices, strict=True)
        ]
    else:
        loc_hits = [
            int(matches_any_alias(t, item["targets"]))
            for t, item in zip(loc_outs, loc_items, strict=True)
        ]
    loc = sum(loc_hits) / n_loc if n_loc else None

    # FiDAL-native locality breakdown: RSA & FA
    rsa_hits = [h for h, item in zip(loc_hits, loc_items, strict=True) if item.get("category") == "Relation_Specificity"]
    fa_hits = [h for h, item in zip(loc_hits, loc_items, strict=True) if item.get("category") == "Forgetfulness"]
    rsa = sum(rsa_hits) / len(rsa_hits) if rsa_hits else None
    fa = sum(fa_hits) / len(fa_hits) if fa_hits else None

    # FiDAL-native portability breakdown: SAA, LGA, RA
    port_scores: dict[str, float | None] = {}
    for cat in ("Subject_Aliasing", "Logical_Generalization", "Reasoning"):
        if cat in port_slices:
            lo_i, hi_i, alias_lists = port_slices[cat]
            hits = [matches_any_alias(t, als) for t, als in zip(outputs[lo_i:hi_i], alias_lists, strict=True)]
            port_scores[cat] = sum(hits) / len(hits)
        else:
            port_scores[cat] = None

    return {
        "eff": eff,
        "gen": gen,
        "loc": loc,
        "n_gen": n_gen,
        "n_loc_base_correct": n_loc,
        "n_loc_retained": int(sum(loc_hits)),
        "fidal_rsa": rsa,
        "fidal_rsa_n": len(rsa_hits),
        "fidal_fa": fa,
        "fidal_fa_n": len(fa_hits),
        "fidal_saa": port_scores["Subject_Aliasing"],
        "fidal_lga": port_scores["Logical_Generalization"],
        "fidal_ra": port_scores["Reasoning"],
    }


def load_sealed_counterfact_pool(n_test: int = 150) -> dict[str, Any]:
    """Load disjoint CounterFact-Sealed test split (from the 1,385 untouched common-valid pool)
    and a brand-new 20-entity unlabeled CounterFact bank strictly disjoint from CAL20, Dev-100, and test.
    """
    splits = read_json(PHASE7_DATA_DIR / "splits.json")
    used_ids = {str(r["id"]) for k in ("empirical", "calibration", "independent_eval") for r in splits[k]}
    used_subjs = {norm_text(r["subject"]) for k in ("empirical", "calibration", "independent_eval") for r in splits[k]}

    # Intersect valid IDs across all 3 models' Phase 7 W0 screening journals
    valid_by_model: dict[str, dict[str, list[int]]] = {}
    for tag in PHASE7_MODELS:
        m: dict[str, list[int]] = {}
        with (PHASE7_DATA_DIR / f"screen_{tag}.jsonl").open() as fh:
            for line in fh:
                row = json.loads(line)
                if row.get("reason") == "valid":
                    m[str(row["case_id"])] = list(row["base_correct_loc_indices"])
        valid_by_model[tag] = m

    common_ids = set.intersection(*(set(m) for m in valid_by_model.values()))
    sealed_ids = sorted(common_ids - used_ids, key=int)

    raw_cf = read_json(COUNTERFACT_PATH)
    by_id = {str(item["case_id"]): item for item in raw_cf}

    # Build normalized sealed candidates with unique subjects disjoint from CAL20/Dev-100
    sealed_rows: list[dict[str, Any]] = []
    seen_subjs = set(used_subjs)
    hashed_ids = sorted(
        sealed_ids,
        key=lambda cid: hashlib.sha256(f"Phase16-CF-Sealed-v1|{cid}".encode()).hexdigest(),
    )
    for cid in hashed_ids:
        item = by_id[cid]
        rw = item["requested_rewrite"]
        subj = str(rw["subject"]).strip()
        s_norm = norm_text(subj)
        if s_norm in seen_subjs:
            continue
        prompt = rw["prompt"].format(subj)
        if subj not in prompt:
            continue
        seen_subjs.add(s_norm)
        target_new = str(rw["target_new"]["str"]).strip()
        orig = str(rw["target_true"]["str"]).strip()
        loc_entries = [
            {"prompt": p, "targets": [orig], "category": "Neighborhood"}
            for p in item["neighborhood_prompts"]
        ]
        sealed_rows.append(
            {
                "case_id": f"cf_sealed_{cid}",
                "orig_case_id": cid,
                "dataset": "cf_sealed",
                "subject": subj,
                "prompt": prompt,
                "target": target_new,
                "target_aliases": [target_new],
                "original_target": orig,
                "original_aliases": [orig],
                "generalization_prompts": list(item["paraphrase_prompts"]),
                "locality": loc_entries,
                "portability": {},
                "relation_id": str(rw["relation_id"]),
                "base_correct_loc_indices": {
                    tag: valid_by_model[tag][cid] for tag in PHASE7_MODELS
                },
            }
        )
        if len(sealed_rows) >= n_test:
            break

    if len(sealed_rows) < n_test:
        raise ValueError(f"Only {len(sealed_rows)} unique sealed CF subjects available (< {n_test})")

    # Build fresh 20-entity unlabeled bank from unscreened raw CounterFact strictly disjoint from all used+test subjects
    forbidden = set(seen_subjs)
    bank_cands: list[LocatorInput] = []
    for item in raw_cf:
        cid = str(item["case_id"])
        rw = item["requested_rewrite"]
        subj = str(rw["subject"]).strip()
        prompt = rw["prompt"].format(subj)
        if subj and prompt and subj in prompt and norm_text(subj) not in forbidden:
            bank_cands.append(LocatorInput(case_id=f"cf_bank_{cid}", subject=subj, prompt=prompt))

    bank = deterministic_bank_sample(
        bank_cands,
        dataset_name="cf_sealed",
        forbidden_subjects=forbidden,
        size=BANK_SIZE,
    )

    return {
        "dataset": "cf_sealed",
        "total_sealed_pool": len(sealed_ids),
        "test": sealed_rows,
        "bank": [b.__dict__ for b in bank],
        "cal_source": "reused_phase7_CAL20",
    }
