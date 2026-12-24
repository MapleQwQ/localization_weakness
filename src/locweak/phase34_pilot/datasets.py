"""Read-only structural audit. Run as a module to print both real-data funnels."""

import json
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path

from ..assets import ROOT
from ..empirical.config import COUNTERFACT_PATH
from ..phase4_utils import norm_text
from ..phase16_eval.datasets import flatten_aliases
from .registry import P34_DATA_DIR

A_DATASETS = ("cf_sealed", "wiki_cf", "wiki_recent", "zsre")
DATASETS = (*A_DATASETS, "wikifactdiff", "uniedit")
P16 = ROOT / "data/phase16_formal"
RAW = P34_DATA_DIR / "raw"
WFD = RAW / "wikifactdiff/20210104-20230227_legacy/train.parquet"
UE = RAW / "uniedit"


def guard_path(path):
    path = Path(path)
    for name in ("cf_confirm", "zsre_confirm"):
        if name in str(path).casefold() or name in str(path.resolve()).casefold():
            raise ValueError("Confirmation panel access forbidden")
    return path


def read(path):
    return json.loads(guard_path(path).read_bytes())


def digest(key):
    return sha256(key.encode()).hexdigest()


def subjects(rows):
    return {norm_text(r["subject"]) for r in rows}


def load_forbidden_historical_subjects():
    splits = read(ROOT / "data/phase7_empirical/splits.json")
    blocked = subjects(
        r for k in ("empirical", "calibration", "independent_eval") for r in splits[k]
    )
    for ds in A_DATASETS:
        data = read(P16 / "prepared" / f"{ds}.json")
        blocked.update(
            subjects(r for k in ("test", "cal", "bank") for r in data.get(k, []))
        )
    blocked.update(subjects(r["requested_rewrite"] for r in read(COUNTERFACT_PATH)))
    blocked.update(subjects(read(P16 / "raw/zsre_test.json")))
    return blocked


def load_pilot_a_pools():
    out = {}
    for ds in A_DATASETS:
        data = read(P16 / "prepared" / f"{ds}.json")
        if len(data["bank"]) != 20:
            raise ValueError(ds)
        out[ds] = {
            "bank": data["bank"],
            "test": sorted(
                data["test"], key=lambda r: digest(f"Phase34-A-v1|{ds}|{r['case_id']}")
            ),
        }
    return out


def unique_subjects(rows):
    ids, names = set(), set()
    for row in rows:
        sid, name = row["subject_id"], norm_text(row["subject"])
        if name and sid and sid not in ids and name not in names:
            ids.add(sid)
            names.add(name)
            yield row


def unlabeled(row):
    return {k: row[k] for k in ("case_id", "subject", "prompt")}


def _pool(rows, bank, counts, namespace, blocked):
    bank.sort(key=lambda r: digest(f"Phase34-{namespace}-Bank-v1|{r['case_id']}"))
    if (
        subjects(bank) & subjects(rows)
        or (subjects(rows) | subjects(bank)) & blocked
        or ({r["subject_id"] for r in rows} & {r["subject_id"] for r in bank})
    ):
        raise ValueError("Overlapping pools")
    counts.update(
        {
            "candidates": len(rows),
            "bank_pool": len(bank),
            "bank_draw": min(20, len(bank)),
        }
    )
    return {
        "test": rows,
        "bank": [unlabeled(r) for r in bank[:20]],
        "bank_pool": bank,
        "audit": dict(counts),
    }


def clean_blank(value):
    text = (value or "").rstrip()
    if not text.endswith("____") or "____" in text[:-1]:
        return None
    return text[:-4].rstrip() or None


def wfd_bank_subject(subject):
    return int(digest(f"Phase34-WFD-Part-v1|{norm_text(subject)}"), 16) % 10 == 0


def _field(item, key):
    return (item.get(key) or "").strip()


def normalize_wfd(row, index, counts):
    if row.get("is_replace") is not True:
        return
    counts["replace"] += 1
    objects = row.get("objects") or []
    if Counter(o["decision"] for o in objects) != {"new": 1, "obsolete": 1}:
        return
    counts["one_new_one_obsolete"] += 1
    if any(not _field(o, "id") for o in objects):
        counts["missing_object_id"] += 1
        return
    pair = {o["decision"]: o for o in objects}
    for key in ("label", "id"):
        a, b = (_field(o, key) for o in objects)
        if not a or not b or a == b:
            return
    counts["distinct_pair"] += 1
    new, old = (_field(pair[k], "label") for k in ("new", "obsolete"))
    subject, sid = (_field(row["subject"], k) for k in ("label", "id"))
    prompt = clean_blank(row.get("update_prompt"))
    if not prompt or not sid or not subject or subject not in prompt:
        return
    counts["edit_prompt"] += 1
    gen = list(
        dict.fromkeys(
            p
            for raw in row.get("generalization_prompts") or []
            if (p := clean_blank(raw)) and p != prompt
        )
    )
    if not gen:
        return
    counts["generalization"] += 1
    grouped = {}
    for neighbor in row.get("neighborhood") or []:
        other = neighbor.get("subject") or {}
        if _field(other, "id") == sid or norm_text(_field(other, "label")) == norm_text(
            subject
        ):
            continue
        for entry in neighbor.get("objects") or []:
            p = clean_blank(entry.get("prompt"))
            label = _field(entry.get("object") or {}, "label")
            if p and p != prompt and label and (p in grouped or len(grouped) < 10):
                grouped.setdefault(p, []).append(label)
    if not grouped:
        return
    counts["neighborhood"] += 1
    return {
        "dataset": "wikifactdiff",
        "case_id": f"wfd_{index}",
        "subject_id": sid,
        "subject": subject,
        "prompt": prompt,
        "target": new,
        "target_aliases": [new],
        "original_target": old,
        "original_aliases": [old],
        "generalization_prompts": gen,
        "locality": [
            {"prompt": p, "targets": flatten_aliases(labels)}
            for p, labels in grouped.items()
        ],
    }


def parse_wikifactdiff_raw(parquet_path=WFD):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    source = pq.ParquetFile(guard_path(parquet_path))
    counts = Counter(
        total=source.metadata.num_rows,
        bank_historical_overlap=0,
        eval_historical_overlap=0,
    )

    def records():
        offset = 0
        for batch in source.iter_batches(batch_size=4096):
            mask = batch.column("is_replace")
            indices = pc.indices_nonzero(mask).to_pylist()
            for i, raw in zip(indices, batch.filter(mask).to_pylist(), strict=True):
                if r := normalize_wfd(raw, offset + i, counts):
                    yield r
            offset += len(batch)

    rows = list(unique_subjects(records()))
    counts["unique"] = len(rows)
    blocked = load_forbidden_historical_subjects()
    bank, test = [], []
    for r in rows:
        is_bank = wfd_bank_subject(r["subject"])
        prefix = "bank" if is_bank else "eval"
        counts[prefix + "_before_history"] += 1
        if norm_text(r["subject"]) in blocked:
            counts[prefix + "_historical_overlap"] += 1
        else:
            (bank if is_bank else test).append(r)
    test.sort(key=lambda r: digest(f"Phase34-WFD-Eval-v1|{r['case_id']}"))
    return _pool(test, bank, counts, "WFD", blocked)


def item_id(hop):
    tail = hop["tail_entity"]
    return tail["value"]["id"] if tail["datatype"] == "wikibase-item" else None


def patterns(query, edit=None):
    """UniEdit dataset/llm.py get_gen_patterns (no edit) or get_loc_patterns."""
    double = query["path_type"] == "double"
    branches = [query["single_path1"], query["single_path2"]] if double else [query]
    paths = [p for b in branches for p in b["paths"]]
    hops = [h for b in branches for h in b["one_hops"]]
    result = {
        "multi-hop": any(len(b["paths"]) >= 2 for b in branches),
        "same entity reason": double,
    }
    if edit is None:
        triple = ["h_e", "r_e", "t_e"]
        relevant = [h for h in hops if h["path"] == triple]
        result["rephrase"] = (
            query["path_type"] == "single"
            and len(paths) == 1
            and paths[0] in [triple + ["f", k] for k in ("s", "m")]
        )
        result["relation reverse"] = any(
            p[:4] == ["t_e", "r_e", "h_e", "b"] for p in paths
        )
        result["subject alias"] = any(
            h["head_entity"].get("aliases")
            and h["subject"] != h["head_entity"]["label"]
            for h in relevant
        )
        result["object alias"] = any(
            item_id(h)
            and h["tail_entity"]["value"].get("aliases")
            and h["target"] != h["tail_entity"]["value"]["label"]
            for h in relevant
        )
    else:
        head, prop = edit["head_entity"]["id"], edit["property"]["id"]
        entities = {v for h in hops for v in (h["head_entity"]["id"], item_id(h)) if v}
        result["subject specificity"] = head in entities
        result["relation specificity"] = any(h["property"]["id"] == prop for h in hops)
        result["object specificity"] = item_id(edit) in entities
        result["1-N forgotten"] = any(
            h["head_entity"]["id"] == head and h["property"]["id"] == prop for h in hops
        )
    return result


def canonical(hop):
    tail = hop["tail_entity"]
    if tail["datatype"] == "wikibase-item":
        value = tail["value"]
        label = _field(value, "label")
        return label, flatten_aliases([label, value.get("aliases")]) if label else []
    target = _field(hop, "target")
    return target, [target] if target else []


def triple(hop):
    return (
        hop["head_entity"]["id"],
        hop["property"]["id"],
        hop["tail_entity"]["datatype"],
        item_id(hop) or hop["tail_entity"]["value"],
    )


def normalize_uniedit(raw, cid, counts):
    counts["total"] += 1
    if not isinstance(raw.get("edit"), dict) or any(
        set(raw.get(k, {})) != {"0"} for k in ("generality", "locality")
    ):
        return
    counts["singleton"] += 1
    ed, g, lq = raw["edit"], raw["generality"]["0"], raw["locality"]["0"]
    gp = patterns(g)
    if not gp["rephrase"] or len(g["one_hops"]) != 1:
        return
    counts["forward_rephrase"] += 1
    gh = g["one_hops"][0]
    if (
        any(v for k, v in gp.items() if k != "rephrase")
        or gh["path"] != ["h_e", "r_e", "t_e"]
        or triple(ed) != triple(gh)
    ):
        return
    counts["clean_rephrase"] += 1
    if (
        lq["path_type"] != "single"
        or len(lq["paths"]) != 1
        or lq["paths"][0][3:4] != ["f"]
        or len(lq["one_hops"]) != 1
    ):
        return
    counts["forward_locality"] += 1
    lp = patterns(lq, ed)
    if any(
        lp[k]
        for k in (
            "multi-hop",
            "same entity reason",
            "object specificity",
            "1-N forgotten",
        )
    ):
        return
    counts["clean_locality"] += 1
    lh = lq["one_hops"][0]
    head, prop = triple(ed)[:2]
    same_head, same_prop = lh["head_entity"]["id"] == head, lh["property"]["id"] == prop
    if same_head and not same_prop and not lp["relation specificity"]:
        stratum = "SS"
    elif same_prop and not same_head and not lp["subject specificity"]:
        stratum = "RS"
    else:
        return
    counts["exclusive"] += 1
    target, aliases = canonical(ed)
    gt, _ = canonical({**gh, "target": g.get("target", gh.get("target"))})
    lt, la = canonical({**lh, "target": lq.get("target", lh.get("target"))})
    if not target or not gt or not lt or norm_text(target) != norm_text(gt):
        return
    counts["canonical_targets"] += 1
    subject = _field(ed, "subject")
    prompts = [_field(q, "prompt") for q in (ed, g, lq)]
    if (
        not all(prompts)
        or len(set(prompts)) != 3
        or not subject
        or subject not in prompts[0]
    ):
        return
    counts["distinct_prompts"] += 1
    return {
        "dataset": "uniedit",
        "case_id": cid,
        "subject": subject,
        "subject_id": head,
        "stratum": stratum,
        "datatype": ed["tail_entity"]["datatype"],
        "prompt": prompts[0],
        "target": target,
        "target_aliases": aliases,
        "generalization_prompts": [prompts[1]],
        "locality": [
            {"prompt": prompts[2], "targets": la, "target": lt, "target_aliases": la}
        ],
    }


def parse_uniedit_raw(raw_dir=UE):
    raw_dir = guard_path(raw_dir)
    counts = Counter(train_test_overlap=0, bank_historical_overlap=0)
    blocked = load_forbidden_historical_subjects()
    test_names, test_ids = set(), set()

    def records(split):
        files = sorted(guard_path(raw_dir / split).glob("*.json"))
        counts[split + "_files"] = len(files)
        if raw_dir == UE and len(files) != {"test": 25, "train": 5}[split]:
            raise ValueError(f"Incomplete UniEdit {split}")
        for path in files:
            for key, raw in read(path).items():
                yield f"ue_{split}_{path.stem}_{key}", raw

    def candidates():
        for cid, raw in records("test"):
            ed = raw.get("edit")
            if not isinstance(ed, dict):
                counts["total"] += 1
                continue
            test_names.add(norm_text(ed["subject"]))
            test_ids.add(ed["head_entity"]["id"])
            if r := normalize_uniedit(raw, cid, counts):
                yield r

    test = list(unique_subjects(candidates()))
    counts["unique"] = len(test)
    test = [r for r in test if norm_text(r["subject"]) not in blocked]
    counts["eval_historical_overlap"] = counts["unique"] - len(test)

    def train():
        for cid, raw in records("train"):
            counts["train_total"] += 1
            ed = raw["edit"]
            name, prompt = _field(ed, "subject"), _field(ed, "prompt")
            sid = ed["head_entity"]["id"]
            if not name or name not in prompt or not sid:
                continue
            counts["train_literal"] += 1
            if sid in test_ids or norm_text(name) in test_names:
                counts["train_test_overlap"] += 1
                continue
            if norm_text(name) in blocked:
                counts["bank_historical_overlap"] += 1
                continue
            yield {"case_id": cid, "subject": name, "subject_id": sid, "prompt": prompt}

    bank = list(unique_subjects(train()))
    strata = []
    for s in ("SS", "RS"):
        group = [r for r in test if r["stratum"] == s]
        group.sort(key=lambda r: digest(f"Phase34-UE-Eval-v1|{s}|{r['case_id']}"))
        counts[s] = len(group)
        strata.append(group)
    rows = [r for pair in zip_longest(*strata) for r in pair if r]
    out = _pool(rows, bank, counts, "UE", blocked)
    out["audit"]["datatypes"] = dict(Counter(r["datatype"] for r in rows))
    return out


def load_pools(dataset):
    if dataset == "pilot_a":
        return load_pilot_a_pools()
    return {
        dataset: {"wikifactdiff": parse_wikifactdiff_raw, "uniedit": parse_uniedit_raw}[
            dataset
        ]()
    }


if __name__ == "__main__":
    for name in ("wikifactdiff", "uniedit"):
        print(name, json.dumps(load_pools(name)[name]["audit"]), flush=True)
