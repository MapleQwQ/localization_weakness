"""Outcome-blind probe construction. Only the authorized manifest supplies facts."""
import json
import re

from transformers import AutoTokenizer

from ..empirical.config import PHASE7_MODELS
from ..method_v9 import data
from ..method_v9.pilot_runner import atomic, digest
from ..model_utils import subject_tokens

OUT = data.ROOT / "results/phase10_mechanism"
BANK = OUT / "mech_pilot20_probes.json"
SOURCE = data.OUT / "round2/probes_pilot20_v2.json"

# Audit the entire source template, including the answer slot. No fuzzy fallback.
PARA = {
    "{S}, a citizen of": "{S} holds citizenship in",
    "{S}, who is a citizen of": "{S} holds citizenship in",
    "{S} is developed by": "{S} was created by",
    "{S}, produced by": "{S} is manufactured by",
    "{S}, developed by": "{S} was engineered by",
    "{S}, a product created by": "{S} is a product made by",
    "The capital of {S} is": "{S}'s capital city is",
    "{S}'s capital city is": "The capital city of {S} is",
    "{S} is a native speaker of": "The first language of {S} is",
    "The mother tongue of {S} is": "{S}'s native language is",
    "{S} belongs to the continent of": "{S} is situated on the continent of",
    "{S} is located in the country of": "{S} lies within the country of",
    "{S}, whose headquarters are in": "{S} is headquartered in",
    "{S} follows the religion of": "{S} practices the religion of",
    "What sport does {S} play? They play": "{S} plays the sport of",
}

# 5098, 7275, 13488 have only drifted candidates, 21351 has none.
VERIFIED = {
    "677": "The country of citizenship for Ike Ekweremadu is",
    "13923": "Microsoft OneNote is created by",
    "20805": "The manufacturer of the Honda VFR800 is",
    "14055": "The Chrysler K platform was developed by",
    "7005": "Iraq's capital is",
    "15960": "Jean Sorel's first language is",
    "3052": "The capital city of the Finnish Socialist Workers' Republic is",
    "10743": "Roger Hanin's mother tongue is",
    "10832": "The continent of which Debenham Glacier is a part is",
    "21835": "The country where Ostermundigen is located is",
    "6353": "Paolo Chiavenna, who holds citizenship in",
    "14877": "The creator of Adobe Acrobat is",
    "15684": "The headquarters of the FTSE Group are located in",
    "19026": "The religion of Khan Abdul Ghaffar Khan is",
    "11046": "The Boeing 367-80 was developed by",
    "13416": "Nikolay Dobrolyubov's mother tongue is",
}


def check_alignment(tokenizer, text, subject):
    if text.count(subject) != 1:
        raise ValueError((text, subject))
    pos = subject_tokens(tokenizer, text, subject)
    offsets = tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
    if text[offsets[pos[0]][0]:offsets[pos[-1]][1]].strip() != subject:
        raise ValueError(f"Subject crosses token boundaries in {text}")


def _tokens(subject, tokenizers):
    tokens = set(re.findall(r"\w+", subject.casefold()))
    for tag, tok in tokenizers.items():
        for prefix in ("", " "):
            tokens.update((tag, t) for t in tok.encode(prefix + subject, add_special_tokens=False))
    return tokens


def _negatives(r, pool, tokens, excluded):
    matches, others = [], []
    for q in pool:
        if (q["prompt"] in excluded or q["original_target"].casefold() == r["target"].casefold()
                or tokens[q["id"]] & tokens[r["id"]]):
            continue
        same = q["metadata"]["relation_id"] == r["metadata"]["relation_id"]
        (matches if same else others).append(dict(
            source_id=q["id"], subject=q["subject"], prompt=q["prompt"],
            target=q["original_target"], same_relation=same))
    selected = []
    for q in matches or others:
        if all(q["subject"] != p["subject"] for p in selected):
            selected.append(q)
        if len(selected) == 2:
            break
    if not selected:
        raise ValueError(f"No eligible negative for {r['id']}")
    return selected


def build_manifest():
    tokenizers = {tag: AutoTokenizer.from_pretrained(s.path, local_files_only=True)
                  for tag, s in PHASE7_MODELS.items()}
    source = json.loads(SOURCE.read_text())["records"]
    panels = data.load_splits()
    authorized = panels["calibration"] + panels["dev100"]
    pool = sorted((r for r in authorized if r["id"] not in data.PILOT_20_IDS),
                  key=lambda r: int(r["id"]))
    tokens = {r["id"]: _tokens(r["subject"], tokenizers) for r in authorized}
    records = {}
    for i, r in data.pilot().items():
        subject, prompt = r["subject"], r["prompt"]
        excluded = set(r["generalization_prompts"]) | {q for q, _ in r["locality"]}
        para = PARA[prompt.replace(subject, "{S}")].format(S=subject)
        verified = VERIFIED.get(i)
        if verified and not any(q["kind"] in {"p1_matched_prefix", "s_move"}
                                and q["prompt"] == verified and q["subject"] == subject
                                for q in source[i]["positives"]):
            raise ValueError(f"Unverified whitelist entry {i}")
        negatives = _negatives(r, pool, tokens, excluded)
        prefix = "In an encyclopedia entry, " + prompt
        for text in filter(None, [prefix, para, verified]):
            if text in excluded:
                raise ValueError(f"Evaluator overlap {i}")
            for tok in tokenizers.values():
                check_alignment(tok, text, subject)
        for neg in negatives:
            for tok in tokenizers.values():
                check_alignment(tok, neg["prompt"], neg["subject"])
        records[i] = dict(subject=subject, P0=dict(prompt=prompt, target=r["target"]),
                          Pmin=dict(pmin_prefix=prefix, pmin_para=para, pmin_neg=negatives),
                          Pverified=verified)
    return dict(records=records, splits_sha=data.MANIFEST_SHA, tokenizers=list(tokenizers),
                verified_count=len(VERIFIED), freeze_sha=digest(records))


def freeze():
    bank = build_manifest()
    if BANK.exists():
        if load_manifest() != bank:
            raise ValueError("Refusing to overwrite different frozen probes")
    else:
        atomic(BANK, json.dumps(bank, indent=2, ensure_ascii=False) + "\n")
    print(f"Pmin {len(bank['records'])}/20, Pverified {bank['verified_count']}/20")


def load_manifest():
    bank = json.loads(BANK.read_text())
    if (set(bank["records"]) != set(data.PILOT_20_IDS) or bank["splits_sha"] != data.MANIFEST_SHA
            or digest(bank["records"]) != bank["freeze_sha"]):
        raise ValueError("Damaged probe manifest")
    return bank


def queries(record):
    x, p = record["P0"], record["Pmin"]
    result = [dict(kind="edit", subject=record["subject"], **x)]
    for kind, text in (("prefix", p["pmin_prefix"]), ("para", p["pmin_para"]),
                       ("pver", record["Pverified"])):
        if text:
            result.append(dict(kind=kind, prompt=text, target=x["target"], subject=record["subject"]))
    result.extend(dict(kind=f"neg{j}", **q) for j, q in enumerate(p["pmin_neg"]))
    return result
