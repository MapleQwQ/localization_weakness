"""Target-blind construction. Only score_contrasts receives the scoring target."""
from collections import Counter
import json
import re
import unicodedata

import torch

from ..model_utils import encode_completion, generate_tokens, subject_tokens, tokenize

PREFIXES = {
    "c0_enc": "In an encyclopedia entry, ",
    "c0_rec": "According to historical records, ",
    "c0_topic": "Turning to another topic. ",
    "c0_note": "In a separate note. ",
}
CROSS = ("c0_enc", "c0_topic")
P1 = "p1_matched_prefix"
CROSSED = "crossed_c1_p1"
MOVE = "s_move"
NEG = "contrasts"


def norm(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def context_shifts(prompt, subject):
    if not subject or subject not in prompt:
        raise ValueError("Missing subject")
    return {name: prefix + prompt for name, prefix in PREFIXES.items()}


def _unfinished(text, prompt, subject):
    # A closed inventory of slot endings rejects filled slots without answer access.
    return (isinstance(text, str) and text == text.strip() and text.count(subject) == 1
            and len(text) <= 2 * len(prompt) + 32 and norm(text) != norm(prompt)
            and text.count("?") <= prompt.count("?")
            and text.count(".") <= prompt.count(".")
            and not re.search(r'[\n\r<>_={}\[\]:;|…]|\.\.|\b(answer|blank|mask|placeholder)\b', text, re.I)
            and bool(re.search(r"\b(is|are|was|were|by|in|of|from|as|at|to|for|on|"
                               r"speaks?|plays?|follows?|uses?|practices?|practises?|"
                               r"represents?|called|named|include[s]?|remains?)$", text, re.I)))


def validate_matched_prefix(prompt, subject, candidate):
    end = prompt.rindex(subject) + len(subject)
    return (_unfinished(candidate, prompt, subject) and candidate.startswith(prompt[:end])
            and candidate[end:end+1] in (" ", ",", "'", "’")
            and bool(norm(candidate[end:])) and norm(candidate[end:]) != norm(prompt[end:]))


def _entity(candidate, subject):
    if not isinstance(candidate, str) or not re.fullmatch(r"[\w][\w .,'’&()+/-]{0,78}", candidate):
        return False
    a, b = norm(subject).split(), norm(candidate).split()
    if not b or set(a) & set(b) or len(b) > 10 or candidate.endswith((".", ",")):
        return False
    x, y = "".join(a), "".join(b)
    return (x != y and y != "".join(w[0] for w in a) and x != "".join(w[0] for w in b)
            and "alias" not in b and "aka" not in b)


def _aligned(tokenizers, text, subject, reference=None):
    for tok in tokenizers:
        try:
            pos = subject_tokens(tok, text, subject)[-1]
            if reference is not None:
                base = subject_tokens(tok, reference, subject)[-1]
                if tok(text).input_ids[:pos+1] != tok(reference).input_ids[:base+1]:
                    return False
        except ValueError:
            return False
    return True


class ProbeGenerator:
    """Resources are fixed at construction. No request objects or evaluator fields."""
    def __init__(self, suggest, tokenizers):
        self.suggest = suggest
        self.tokenizers = tuple(tokenizers)

    def generate(self, prompt, subject):
        c0 = context_shifts(prompt, subject)
        for text in c0.values():
            _aligned(self.tokenizers, text, subject)
        suggestions = self.suggest(prompt, subject)
        positives = [dict(kind=k, prompt=v, subject=subject) for k, v in c0.items()]
        seen = {norm(t) for t in [prompt, *c0.values()]}
        for kind in (P1, MOVE):
            n = 0
            for text in suggestions[kind]:
                if not _unfinished(text, prompt, subject) or norm(text) in seen:
                    continue
                if kind == P1:
                    if not validate_matched_prefix(prompt, subject, text):
                        continue
                    if not all(_aligned(self.tokenizers, prefix + text, subject, prefix + prompt)
                               for prefix in ("", *(PREFIXES[k] for k in CROSS))):
                        continue
                elif text.index(subject) == prompt.index(subject):
                    continue
                if not _aligned(self.tokenizers, text, subject):
                    continue
                positives.append(dict(kind=kind, prompt=text, subject=subject, variant=n))
                seen.add(norm(text))
                if kind == P1:
                    for context in CROSS:
                        crossed = PREFIXES[context] + text
                        positives.append(dict(kind=CROSSED, prompt=crossed, subject=subject,
                                              variant=n, context=context))
                        seen.add(norm(crossed))
                n += 1
                if n == 2:
                    break
        candidates = []
        for cand in suggestions[NEG][:12]:
            if not _entity(cand, subject):
                continue
            text = prompt.replace(subject, cand)
            if norm(text) in seen or text.count(cand) != 1:
                continue
            if not _aligned(self.tokenizers, text, cand):
                continue
            candidates.append(dict(kind=NEG, prompt=text, subject=cand))
            seen.add(norm(text))
        counts = Counter(q["kind"] for q in positives)
        return dict(positives=positives, candidates=candidates,
                    counts={k: counts[k] for k in (*PREFIXES, P1, CROSSED, MOVE)},
                    n_candidates=len(candidates))


class Auxiliary:
    def __init__(self, model, tokenizer):
        self.model, self.tok = model.eval(), tokenizer

    def __call__(self, prompt, subject):
        prefix = prompt[:prompt.rindex(subject) + len(subject)]
        instructions = {
            P1: f"Give 6 equivalent unfinished facts starting exactly with {json.dumps(prefix)}. "
                "Change only the trailing predicate. Keep the same missing answer slot.",
            MOVE: "Give 6 equivalent unfinished facts. Move the verbatim subject to a different "
                  "character offset by changing syntax. Keep the same missing answer slot.",
            NEG: "List 12 distinct, well-known entities of the exact same type as the subject "
                 "that make sense in its place. No aliases, translations, abbreviations of the "
                 "subject or shared name tokens. Names only.",
        }
        result = {}
        for kind, instruction in instructions.items():
            content = (f"Unfinished prompt {json.dumps(prompt)}\nSubject {json.dumps(subject)}\n"
                       f"{instruction} Never provide answers, blanks, numbering or commentary. "
                       "Return just a JSON array of strings.")
            try:
                text = self.tok.apply_chat_template([dict(role="user", content=content)],
                                                    tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
            except TypeError:
                text = self.tok.apply_chat_template([dict(role="user", content=content)],
                                                    tokenize=False, add_generation_prompt=True)
            inputs = tokenize(self.tok, self.model, text, add_special_tokens=False)
            tokens = generate_tokens(self.model, self.tok, inputs, 384, do_sample=False)
            raw = re.sub(r"<think>.*?</think>", "", self.tok.decode(tokens[0], skip_special_tokens=True), flags=re.S)
            try:
                values, _ = json.JSONDecoder().raw_decode(raw[raw.index("["):])
            except ValueError:
                values = []
            result[kind] = values if isinstance(values, list) else []
        return result


@torch.no_grad()
def score_contrasts(model, tokenizer, frozen, target):
    """Score already frozen prompts, independently for each unedited backbone."""
    kept, diagnostics = [], []
    for candidate in frozen["candidates"]:
        prompt = candidate["prompt"]
        inputs = tokenize(tokenizer, model, prompt)
        ids = inputs.input_ids
        continuation = []
        eos = model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos])
        for step in range(3):
            logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            values, indices = logits.topk(2)
            if not step:
                prob = (values[0] - logits.logsumexp(0)).exp().item()
                margin = (values[0] - values[1]).item()
            tok_id = indices[0].item()
            if tok_id in stop:
                break
            piece = tokenizer.decode([tok_id], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if continuation and (not piece or any(c in piece for c in ".,;:!?\n\r()[]\"'")):
                break
            continuation.append(tok_id)
            ids = torch.cat((ids, indices[:1].view(1, 1)), 1)
        answer = tokenizer.decode(continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        record = dict(**candidate, y_base=answer, p_base=prob, m_base=margin)
        reason = None
        if not answer.strip() or prob < 0.25:
            reason = "empty_or_unstable"
        elif answer.lstrip().casefold().startswith(target.strip().casefold()):
            reason = "target_prefix"
        else:
            encoded, start = encode_completion(tokenizer, model, prompt, answer)
            if encoded[0, start:].tolist() != continuation:
                reason = "token_roundtrip"
            elif len(kept) == 8:
                reason = "cap"
            else:
                kept.append(record)
        diagnostics.append(dict(**record, rejection=reason))
    return dict(kept=kept, diagnostics=diagnostics, n_valid=len(kept),
                confidence=[r["p_base"] for r in diagnostics])
