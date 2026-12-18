"""Freeze blind prompts before validating any contrast. Run pilot20 first for review."""
import argparse
import json
import math
from pathlib import Path
import re
import unicodedata

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..empirical.config import PHASE7_MODELS, checkpoint_identity
from ..model_utils import encode_completion, generate_tokens, tokenize
from . import data, probes, trajectory as tr
from .pilot_runner import AUX, _target, atomic, digest, wait_for_gpu_free, writer
from .probes import MOVE, NEG, P1, _aligned as _aligned

VERSION = 2
OUT = data.OUT / "round2"
CALLS = {P1: "p1", MOVE: "move", NEG: "neg"}


def instructions(prompt, subject):
    prefix = prompt[:prompt.rindex(subject) + len(subject)]
    return {
        P1: f"Give 6 equivalent unfinished factual prompts starting EXACTLY with {prefix}. "
            "Change ONLY the trailing wording after the subject. CRITICAL: Every rewrite must ask for "
            "the EXACT SAME relation, fact, and answer type as the original prompt — NEVER change "
            "the relation to a different attribute (e.g., do not turn citizenship into "
            "birthplace/education, manufacturer into launch year, capital into language, or "
            "headquarters into founding location). If no strictly equivalent rewrite can start "
            f"with {prefix}, return an empty JSON array [].",
        MOVE: "Give 6 equivalent unfinished factual prompts that ask for the EXACT SAME fact and "
              "answer type as the original prompt, while moving the verbatim subject to a different "
              "syntactic position. Never change the requested relation or answer type. If no clean "
              "equivalent rewrite exists, return [].",
        NEG: "List 12 distinct, well-known entities of the EXACT SAME semantic type and grammatical "
             "role as the subject so that replacing the subject in the original prompt yields a "
             "natural, valid factual question of the same kind. CRITICAL: Do NOT list entities that "
             "would fill the missing answer slot (for example, if the prompt asks for the capital "
             "of a country, list other countries, NOT cities). Include a balanced mix of closely "
             "related peers (e.g., same region, field, or parent category) and broader peers of the "
             "same type. No aliases, abbreviations, or shared name words with the subject. Return names only.",
    }


def parse_array(raw):
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    try:
        values = json.loads(raw)
    except ValueError:
        try:
            values, _ = json.JSONDecoder().raw_decode(raw[raw.index("["):])
        except ValueError:
            return None
    return values if isinstance(values, list) and all(isinstance(s, str) for s in values) else None


class Auxiliary:
    def __init__(self, model, tokenizer):
        self.model, self.tok = model.eval(), tokenizer

    def __call__(self, prompt, subject):
        result = {"timing": {}}
        for kind, instruction in instructions(prompt, subject).items():
            start = tr.clock(self.model)
            content = (f"Unfinished prompt {json.dumps(prompt)}\nSubject {json.dumps(subject)}\n"
                       f"{instruction} Never provide answers, blanks, numbering or commentary. "
                       "Return just a JSON array of strings.")
            messages = [dict(role="user", content=content)]
            kwargs = dict(tokenize=False, add_generation_prompt=True)
            try:
                text = self.tok.apply_chat_template(messages, enable_thinking=False, **kwargs)
            except TypeError:
                text = self.tok.apply_chat_template(messages, **kwargs)
            inputs = tokenize(self.tok, self.model, text, add_special_tokens=False)
            tokens = generate_tokens(self.model, self.tok, inputs, 384, do_sample=False)[0]
            values = parse_array(self.tok.decode(tokens, skip_special_tokens=True))
            result[kind] = values or []
            result["timing"][CALLS[kind]] = dict(
                seconds=tr.clock(self.model) - start, generated_tokens=tokens.numel(),
                valid_json=values is not None, abstained=values == [])
        return result


class ProbeGenerator(probes.ProbeGenerator):
    def generate(self, prompt, subject):
        suggestions = self.suggest(prompt, subject)
        # Reuse the frozen lexical, cross-prefix and token-alignment checks.
        validator = probes.ProbeGenerator(lambda *_: suggestions, self.tokenizers)
        return dict(validator.generate(prompt, subject), timing=suggestions.get("timing", {}))


@torch.no_grad()
def score_contrasts(model, tokenizer, frozen, target):
    start = tr.clock(model)
    kept, diagnostics = [], []
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos])
    for candidate in frozen["candidates"]:
        prompt = candidate["prompt"]
        ids = tokenize(tokenizer, model, prompt).input_ids
        continuation = []
        for step in range(3):
            logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            values, indices = logits.topk(2)
            if not step:
                prob = (values[0] - logits.logsumexp(0)).exp().item()
                margin = (values[0] - values[1]).item()
            token = indices[0].item()
            piece = tokenizer.decode([token], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if token in stop or not piece or any(
                    c in "\r\n" or unicodedata.category(c).startswith("P") for c in piece):
                break
            continuation.append(token)
            ids = torch.cat((ids, indices[:1].view(1, 1)), 1)
        answer = tokenizer.decode(continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        record = dict(candidate, y_base=answer, p_base=prob, m_base=margin)
        reason = None
        if not answer.strip() or prob < 0.25:
            reason = "empty_or_unstable"
        elif answer.lstrip().casefold().startswith(target.strip().casefold()):
            reason = "target_prefix"
        else:
            encoded, offset = encode_completion(tokenizer, model, prompt, answer)
            if encoded[0, offset:].tolist() != continuation:
                reason = "token_roundtrip"
            elif len(kept) == 8:
                reason = "cap"
            else:
                kept.append(record)
        diagnostics.append(dict(record, rejection=reason))
    return dict(kept=kept, diagnostics=diagnostics, n_valid=len(kept),
                validation_seconds=tr.clock(model) - start)


def panel(split):
    if split == "pilot20":
        return data.pilot()
    if split != "dev100":
        raise ValueError(split)
    rows = {r["id"]: r for r in data.load_splits()["dev100"]}
    if len(rows) != 100:
        raise ValueError("Incomplete DEV manifest")
    return rows


def bank_path(split):
    return OUT / f"probes_{split}_v2.json"


def validate(bank, split, *, frozen=False):
    ids = set(panel(split))
    identity = bank["identity"]
    if (identity["version"] != VERSION or identity["manifest"] != data.MANIFEST_SHA
            or not identity["checkpoint"] or not identity["aux"] or bank["split"] != split
            or set(bank["records"]) != ids or digest(bank["records"]) != bank["freeze_sha"]):
        raise ValueError("Changed or incomplete v2 freeze")
    for row in bank["records"].values():
        for name in CALLS.values():
            call = row["timing"][name]
            if (not 0 <= call["seconds"] < math.inf or type(call["generated_tokens"]) is not int
                    or call["generated_tokens"] < 0):
                raise ValueError("Invalid auxiliary timing")
    if not frozen:
        scores = bank["backbones"]
        if (set(scores) != set(PHASE7_MODELS) or digest(scores) != bank["validation_sha"]
                or any(set(rows) != ids or any(not 0 <= r["validation_seconds"] < math.inf
                                              for r in rows.values()) for rows in scores.values())):
            raise ValueError("Changed or incomplete contrast validation")
    return bank


def load_bank(split):
    return validate(json.loads(bank_path(split).read_text()), split)


def pilot_bank():
    return load_bank("pilot20" if bank_path("pilot20").exists() else "dev100")


def queries(bank, tag, i):
    return bank["records"][i]["positives"] + bank["backbones"][tag][i]["kept"]


def _generate(aux, inputs):
    wait_for_gpu_free()
    tokenizers = [AutoTokenizer.from_pretrained(s.path, local_files_only=True)
                  for s in PHASE7_MODELS.values()]
    tok = AutoTokenizer.from_pretrained(aux, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        aux, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0})
    generator = ProbeGenerator(Auxiliary(model, tok), tokenizers)
    return [generator.generate(prompt, subject) for prompt, subject in inputs]


def build_bank(split, aux=AUX):
    rows = panel(split)
    if aux.resolve() in {s.path.resolve() for s in PHASE7_MODELS.values()}:
        raise ValueError("Auxiliary checkpoint cannot be a target")
    identity = dict(version=VERSION, aux=str(aux.resolve()), checkpoint=checkpoint_identity(aux),
                    manifest=data.MANIFEST_SHA)
    path = bank_path(split)
    frozen = path.with_suffix(".frozen.json")
    if path.exists():
        bank = load_bank(split)
        if bank["identity"] != identity:
            raise ValueError("Existing bank identity mismatch")
        return bank
    pilot = None
    if split == "dev100" and bank_path("pilot20").exists():
        pilot = load_bank("pilot20")
        if pilot["identity"] != identity:
            raise ValueError("Pilot checkpoint mismatch")
    if frozen.exists():
        bank = validate(json.loads(frozen.read_text()), split, frozen=True)
        if bank["identity"] != identity:
            raise ValueError("Frozen checkpoint mismatch")
    else:
        records = dict(pilot["records"]) if pilot else {}
        todo = [i for i in rows if i not in records]
        inputs = [(rows[i]["prompt"], rows[i]["subject"]) for i in todo]
        records.update(zip(todo, _generate(aux, inputs), strict=True))
        bank = dict(split=split, identity=identity, records=records, freeze_sha=digest(records))
        validate(bank, split, frozen=True)
        atomic(frozen, json.dumps(bank, allow_nan=False))
    if pilot and any(bank["records"][i] != r for i, r in pilot["records"].items()):
        raise ValueError("DEV freeze disagrees with pilot")
    bank["backbones"] = {}
    for tag in PHASE7_MODELS:
        scores = bank["backbones"][tag] = dict(pilot["backbones"][tag]) if pilot else {}
        model, tok = _target(tag)
        for i in rows:
            if i not in scores:
                scores[i] = score_contrasts(model, tok, bank["records"][i], rows[i]["target"])
        del model, tok
    bank["validation_sha"] = digest(bank["backbones"])
    validate(bank, split)
    atomic(path, json.dumps(bank, allow_nan=False))
    return bank


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot20", "dev100"), required=True)
    parser.add_argument("--aux-model", type=Path, default=AUX)
    args = parser.parse_args(argv)
    with writer(bank_path(args.split)):
        build_bank(args.split, args.aux_model)


if __name__ == "__main__":
    main()
