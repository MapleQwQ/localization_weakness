"""Base-model-only screening and allocation of disjoint CounterFact panels."""

import random
from collections import Counter, defaultdict
from dataclasses import asdict

from ..assets import ROOT, _counterfact_from_ids, read_json
from ..editors.rome_editor import ROMEConfig
from ..eval.factual_eval import FactualEvaluator
from ..model_utils import generate_text, subject_tokens
from ..phase4_utils import file_sha, fingerprint, freeze, lock, norm_text, save
from ..types import EditRequest
from .alphaedit_editor import AlphaEditConfig
from .config import COUNTERFACT_PATH, DATA_DIR, PHASE7_MODELS, load_model_bf16
from .journal import journal, merged

DEV = ("dev", "dev_r2", "dev_r3", "dev_r4", "layer_scan")
HISTORY = {k: ROOT / f"data/counterfact/{k}.json" for k in (*DEV, "test")}
HISTORY.update(
    e4=ROOT / "data/phase4/e4_factual_manifest.json",
    paired=ROOT / "results/phase3_blind/factual_paired_40.json",
)


def identities(req):
    prompts = [req.prompt, *req.generalization_prompts, *(p for p, _ in req.locality)]
    return norm_text(req.subject), frozenset(norm_text(p) for p in prompts)


def historical(ident):
    history = {}
    for name, path in HISTORY.items():
        data = read_json(path)
        ids = set(map(str, data.get("ids", []))) | set(map(str, data.get("eligible_case_ids", [])))
        ids.update(str(r["case_id"] if isinstance(r, dict) else r) for r in data.get("cases", []))
        history[name] = (set(), set())
        for case in ids:
            subject, prompts = ident[case]
            history[name][0].add(subject)
            history[name][1].update(prompts)
    return history


def _screen(model, tok, requests, batch_size):
    templates = set(ROMEConfig().context_templates)
    templates.update(t for group in AlphaEditConfig().context_templates for t in group)
    matches = FactualEvaluator.matches_target
    ready, results = [], {}
    for r in requests:
        row = results[r.id] = dict(case_id=r.id, reason="targets", base_correct_loc_indices=[])
        old, new = norm_text(r.original_target), norm_text(r.target)
        if not old or not new or old == new:
            continue
        row["reason"] = "paraphrase"
        if not any(p.strip() for p in r.generalization_prompts):
            continue
        try:
            for p in [*(t.format(r.prompt) for t in templates), f"{r.subject} is a"]:
                subject_tokens(tok, p, r.subject)
        except ValueError:
            row["reason"] = "subject_tokens"
            continue
        ready.append(r)
    if ready:
        texts = generate_text(model, tok, [r.prompt for r in ready], 12, use_cache=True)
        local = []
        for r, text in zip(ready, texts, strict=True):
            row = results[r.id]
            if not matches(text, r.original_target) or matches(text, r.target):
                row["reason"] = "rewrite"
                continue
            row["reason"] = "neighborhood"
            local.extend((r.id, i, p, t) for i, (p, t) in enumerate(r.locality))
        for i in range(0, len(local), batch_size):
            group = local[i : i + batch_size]
            texts = generate_text(model, tok, [p for _, _, p, _ in group], 12, use_cache=True)
            for (case, index, _, target), text in zip(group, texts, strict=True):
                if matches(text, target):
                    results[case]["base_correct_loc_indices"].append(index)
                    results[case]["reason"] = "valid"
    return results.values()


def _allocate(pool, ident, requests):
    """Binary feasibility problem. Each shared prompt can belong to just one split."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    relations, subjects, prompts = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, case in enumerate(pool):
        relations[requests[case].metadata["relation_id"]].append(i)
        subject, tokens = ident[case]
        subjects[subject].append(i)
        for p in sorted(tokens):
            prompts[p].append(i)
    counts = {r: len({ident[pool[i]][0] for i in ids}) for r, ids in relations.items()}
    audit = dict(candidates=len(pool), distinct_subjects=len(subjects), by_relation=counts)
    if len(subjects) < 120 or sum(n >= 5 for n in counts.values()) < 10:
        return None, audit
    n = len(pool)
    rows, cols, values, lower, upper = [], [], [], [], []

    def constraint(items, lo, hi):
        for j, v in items:
            rows.append(len(lower))
            cols.append(j)
            values.append(v)
        lower.append(lo)
        upper.append(hi)

    # First n variables select empirical cases, next n calibration, last n independent.
    for s, size in enumerate((50, 20, 50)):
        constraint(((s * n + i, 1) for i in range(n)), size, size)
    for ids in subjects.values():
        constraint(((s * n + i, 1) for s in range(3) for i in ids), 0, 1)
    width = 3 * n
    for ids in relations.values():
        constraint([*((i, 1) for i in ids), (width, -5)], 0, 0)
        width += 1
    for ids in prompts.values():
        if len(ids) < 2:
            continue
        for s in range(3):
            constraint([*((s * n + i, 1) for i in ids), (width + s, -len(ids))], -np.inf, 0)
        constraint(((width + s, 1) for s in range(3)), 0, 1)
        width += 3
    matrix = coo_matrix((values, (rows, cols)), shape=(len(lower), width)).tocsc()
    result = milp(
        np.zeros(width),
        integrality=np.ones(width),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
    )
    if result.status == 2:
        return None, {**audit, "infeasible": True}
    if not result.success:
        raise RuntimeError(result.message)
    selected = {
        name: [pool[i] for i in range(n) if result.x[s * n + i] > 0.5]
        for s, name in enumerate(("empirical", "calibration", "independent_eval"))
    }
    return selected, audit


def prepare(models, max_scan_candidates=None, batch_size=32):
    split_path, audit_path = DATA_DIR / "splits.json", DATA_DIR / "split_audit.json"
    if split_path.exists():
        audit = read_json(audit_path)
        if (
            fingerprint(read_json(split_path)) != audit["split_sha256"]
            or file_sha(COUNTERFACT_PATH) != audit["corpus_sha256"]
            or any(file_sha(p) != audit["historical_manifest_hashes"][k] for k, p in HISTORY.items())
        ):
            raise ValueError("Frozen splits or their source assets have changed")
        print(f"Verified frozen splits at {split_path}")
        return
    source = {str(r["case_id"]): r for r in read_json(COUNTERFACT_PATH)}
    requests = {r.id: r for r in _counterfact_from_ids(source, source)}
    ident = {i: identities(r) for i, r in requests.items()}
    history = historical(ident)
    pool = sorted(requests, key=int)
    random.Random(42).shuffle(pool)
    if max_scan_candidates is not None:
        if max_scan_candidates < 1:
            raise ValueError("Candidate limit must be positive")
        pool = pool[:max_scan_candidates]
    corpus = file_sha(COUNTERFACT_PATH)
    for tag in models:
        model, tok, meta = load_model_bf16(tag)
        identity = dict(
            version=1,
            model=meta,
            corpus=corpus,
            max_new_tokens=12,
            batch_size=batch_size,
            templates=[ROMEConfig().context_templates, AlphaEditConfig().context_templates],
        )
        with journal(DATA_DIR, "screen_" + tag, identity, ("case_id",)) as (seen, append):
            pending = [i for i in pool if (i,) not in seen]
            for start in range(0, len(pending), batch_size):
                for row in _screen(
                    model, tok, [requests[i] for i in pending[start : start + batch_size]], batch_size
                ):
                    append(row)
        del model, tok
    screens, funnel = {}, {}
    for tag in PHASE7_MODELS:
        path = DATA_DIR / f"screen_{tag}.identity.json"
        if not path.exists():
            print(f"Awaiting screen for {tag}")
            return
        if read_json(path)["corpus"] != corpus:
            raise ValueError("Screen source has changed")
        rows = merged(DATA_DIR, "screen_" + tag, ("case_id",))
        if any((i,) not in rows for i in pool):
            raise ValueError(f"Incomplete candidate screen for {tag}")
        screens[tag] = {i: rows[i,] for i in pool}
        reasons = Counter(rows[i,]["reason"] for i in pool)
        remaining = len(pool)
        funnel[tag] = {"screened": remaining, "excluded_by_reason": dict(reasons)}
        for stage in ("targets", "paraphrase", "subject_tokens", "rewrite", "neighborhood"):
            remaining -= reasons[stage]
            funnel[tag]["passed_" + stage] = remaining
    common = [i for i in pool if all(s[i]["reason"] == "valid" for s in screens.values())]
    audit = dict(
        seed=42,
        corpus_sha256=corpus,
        corpus_size=len(source),
        screened=len(pool),
        common_valid=len(common),
        screening_outcomes=funnel,
        attempts={},
        historical_manifest_hashes={k: file_sha(p) for k, p in HISTORY.items()},
    )
    for policy, names, check_prompts in (
        ("all_history", list(history), True),
        ("dev_only", DEV, True),
        ("all_history_subject_disjoint", list(history), False),
    ):
        subjects = set.union(*(history[n][0] for n in names))
        prompts = set.union(*(history[n][1] for n in names))
        available = [
            i
            for i in common
            if ident[i][0] not in subjects and (not check_prompts or prompts.isdisjoint(ident[i][1]))
        ]
        selected, audit["attempts"][policy] = _allocate(available, ident, requests)
        if selected is not None:
            break
    else:
        with lock(DATA_DIR / ".publish.lock"):
            if not split_path.exists():
                save(audit_path, dict(**audit, status="insufficient_coverage"))
        raise ValueError(f"No feasible panels among {len(common)} common valid cases; see {audit_path}")
    audit.update(policy=policy, overlaps={})
    panels = {}
    for split, ids in selected.items():
        subjects = {ident[i][0] for i in ids}
        prompts = set.union(*(set(ident[i][1]) for i in ids))
        audit["overlaps"][split] = {
            name: dict(subjects=len(subjects & s), prompts=len(prompts & p))
            for name, (s, p) in history.items()
        }
        panels[split] = [
            dict(
                **asdict(requests[i]),
                base_correct_loc_indices={
                    tag: s[i]["base_correct_loc_indices"] for tag, s in screens.items()
                },
            )
            for i in ids
        ]
    audit["between_splits"] = {}
    for left, right in (
        ("empirical", "calibration"),
        ("empirical", "independent_eval"),
        ("calibration", "independent_eval"),
    ):
        sides = [[ident[i] for i in selected[group]] for group in (left, right)]
        subject_sets = [{s for s, _ in group} for group in sides]
        prompt_sets = [set().union(*(p for _, p in group)) for group in sides]
        shared = dict(
            subjects=len(set.intersection(*subject_sets)), prompts=len(set.intersection(*prompt_sets))
        )
        if any(shared.values()):
            raise AssertionError("Split allocation contains shared evaluation material")
        audit["between_splits"][f"{left}/{right}"] = shared
    audit["base_models"] = {
        tag: read_json(DATA_DIR / f"screen_{tag}.identity.json")["model"] for tag in PHASE7_MODELS
    }
    audit["screen_identities"] = {
        tag: file_sha(DATA_DIR / f"screen_{tag}.identity.json") for tag in PHASE7_MODELS
    }
    audit["split_sha256"] = fingerprint(panels)
    with lock(DATA_DIR / ".publish.lock"):
        if split_path.exists():
            freeze(split_path, panels)
            freeze(audit_path, audit)
        else:
            # A failed, capped screening attempt may already have published an audit.
            # The immutable split is the final commit of the successful allocation.
            save(audit_path, audit)
            freeze(split_path, panels)


def load_requests(split, tag, load_meta=None):
    if split not in ("calibration", "empirical"):
        raise ValueError("Phase 7 runs use calibration and empirical panels only")
    panels = read_json(DATA_DIR / "splits.json")
    audit = read_json(DATA_DIR / "split_audit.json")
    if fingerprint(panels) != audit["split_sha256"]:
        raise ValueError("Frozen split contents changed")
    if load_meta is not None and load_meta != audit["base_models"][tag]:
        raise ValueError("Loaded model differs from base-correct screening model")
    rows = panels[split]
    return [
        (
            EditRequest(**{k: v for k, v in row.items() if k != "base_correct_loc_indices"}),
            row["base_correct_loc_indices"][tag],
        )
        for row in rows
    ]
