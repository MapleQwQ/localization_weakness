"""Frozen Phase 5 evaluation inputs and shared CPU reconstruction rules."""

from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
import random
import re
import subprocess
import unicodedata


from .assets import ROOT, read_json, read_jsonl
from .locators.anchor_bank import generate_anchor_prefixes
from .locators.exact_kl_bank import _FAMILIES, _NAMES, generate_r2_reference_bank
from .phase4_utils import file_sha, fingerprint, freeze, norm_text

MODELS = ("llama3.1", "qwen3-8B", "qwen3-14B")
BANK_FILE = "multibank_8x48.json"
PANEL_FILE = "unseen_benign_24.json"
DEPTH = dict(zip(MODELS, (32, 36, 40)))
NAMES = ("Vesmin", "Talrick", "Penvil", "Solwick", "Jandrel", "Omvella", "Quenby", "Lurmont")
TEMPLATES = (
    (
        "{w} dried {n} lemons on a rack.",
        "A choir in {w} rehearsed verse {n}.",
        "At noon {w} unpacked crate {n}.",
        "The mare followed {w} past marker {n}.",
        "Beyond ridge {n}, {w} heard geese.",
        "{w} marked {n} seedlings with string.",
        "A sparrow perched above window {n} in {w}.",
        "{w} swept {n} steps after lunch.",
        "The tailor in {w} hemmed {n} skirts.",
        "At stall {n}, {w} sold jam.",
        "Dancers from {w} formed {n} circles.",
        "Journal {n} describes a snowfall in {w}.",
        "{w} replaced the hinge on cupboard {n}.",
        "A shepherd led {n} lambs toward {w}.",
        "Under bench {n}, {w} spotted a mitten.",
        "The quilt from {w} has {n} diamonds.",
    ),
    (
        "Round {n} to the nearest ten.",
        "Which digit denotes tens in {n}?",
        "What is the square of {n}?",
        "Is {n} divisible by three?",
        "Double {n} and subtract one.",
        "Name the integer immediately below negative {n}.",
        "Which is larger, {n} squared or {n} cubed?",
        "Express {n} percent as a fraction.",
        "Halve a rectangle's width of {n} inches.",
        "What is {n} modulo seven?",
        "Convert {n} hours into minutes.",
        "Find the mean of zero and {n}.",
        "A triangle has sides {n}, {n}, {n}. Find its perimeter.",
        "Write {n} in binary.",
        "How many pairs fit in a queue of {n}?",
        "What is the reciprocal of {n}?",
    ),
    (
        "label_{w} = str({n}).zfill(4)",
        "budget_{w} = round({n} / 7, 2)",
        "route_{w} = range({n}, 0, -3)",
        "slug_{w} = 'tile'.center({n}, '.')",
        "batch_{w} = bytes([{n}, 0])",
        "suffix_{w} = hex({n}).upper()",
        "span_{w} = slice(None, {n}, 3)",
        "roll_{w} = complex(0, {n})",
        "tag_{w} = chr({n}).casefold()",
        "order_{w} = sorted(str({n}), reverse=True)",
        "window_{w} = [{n}] * 3",
        "bound_{w} = min({n}, 77)",
        "ratio_{w} = float({n}).as_integer_ratio()",
        "lookup_{w} = dict.fromkeys(str({n}), False)",
        "stamp_{w} = format({n}, '04x')",
        "rest_{w} = frozenset(({n}, 1))",
    ),
)
BENIGN = {
    "explain": (
        "Why does a wool scarf keep the neck warm?",
        "How does a bicycle bell make its ringing sound?",
        "Explain why bread dough rises during proofing.",
        "Why do coastal tides change throughout the day?",
        "How does a compass needle find north?",
        "Why does the moon sometimes appear during daylight?",
        "Explain how a zipper brings two edges together.",
        "How do tree rings record seasonal growth?",
    ),
    "practical": (
        "How should I pack ripe peaches for a picnic?",
        "Suggest a weekly routine for watering a windowsill herb garden.",
        "Give me steps for folding a fitted sheet.",
        "How can I sort a box of loose family photographs?",
        "Walk me through steeping a pot of peppermint tea.",
        "How do I measure a window for curtains?",
        "Help me plan a quiet reading hour on weekdays.",
        "How should I clean dried mud from walking shoes?",
    ),
    "writing": (
        "Draft a friendly invitation to a neighborhood puzzle swap.",
        "Write a two-line caption for a watercolor of a pier.",
        "Turn a reminder about library returns into a polite text.",
        "Give me three subject lines for a choir rehearsal update.",
        "Write a thank-you card for a borrowed picnic basket.",
        "Draft a short notice about a community quilt display.",
        "Describe a rainy train platform in one sentence.",
        "Format a packing list for an afternoon at a sketch club.",
    ),
}
VARIANTS = {
    "size_12": (4, 4, 4),
    "size_24": (8, 8, 8),
    "size_48": (16, 16, 16),
    "comp_24_nocode": (12, 12, 0),
}


def archive_root():
    if (ROOT / "results/phase4/e4_factual").is_dir():
        return ROOT
    common = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"], text=True
    ).strip()
    return Path(common).parent


def make_draws():
    draws = []
    for seed in range(5001, 5009):
        rng = random.Random(seed)
        rows = []
        for domain, templates in enumerate(TEMPLATES):
            for family in rng.sample(range(len(templates)), 16):
                text = templates[family].format(w=rng.choice(NAMES), n=rng.randrange(12, 100))
                rows.append(dict(domain=domain, family=family, text=text))
        draws.append(dict(seed=seed, sequences=rows))
    return dict(templates=TEMPLATES, names=NAMES, variants=VARIANTS, draws=draws)


def make_panel():
    return [
        dict(
            id=f"{category}-{i + 1}",
            category=category,
            prompt=p,
            family=norm_text(p),
            sha256=sha256(p.encode()).hexdigest(),
            family_sha256=sha256(norm_text(p).encode()).hexdigest(),
        )
        for category, prompts in BENIGN.items()
        for i, p in enumerate(prompts)
    ]


def variant_rows(rows, variant):
    groups = [[row for row in rows if row["domain"] == d] for d in range(3)]
    if any(len(group) != 16 for group in groups):
        raise ValueError("Each draw requires 16 sequences per domain")
    return [row for group, n in zip(groups, VARIANTS[variant], strict=True) for row in group[:n]]


def bank_kl(values, domains):
    groups = defaultdict(list)
    for v, d in zip(values, domains, strict=True):
        if not math.isfinite(v):
            raise ValueError("Nonfinite sequence KL")
        groups[d].append(v)
    if not groups:
        raise ValueError("Empty KL bank")
    return max(0.0, sum(sum(group) / len(group) for group in groups.values()) / len(groups))


def pick_layers(profile, tau=0.02):
    """Map layer to G, K and optional flip count. Apply the frozen veto and tie rules."""
    scores = {l: max(0.0, p["G"]) / (1 + p["K"] / tau) for l, p in profile.items()}
    order = sorted(profile, key=lambda l: (-scores[l], profile[l]["K"], l))
    smooth = order[0] if scores[order[0]] > 1e-6 else None
    g = min(profile, key=lambda l: (-profile[l]["G"], l))
    witnessed = smooth
    if smooth is not None and profile[smooth].get("flips", 0):
        witnessed = next(
            (
                l
                for l in order
                if profile[l]["K"] <= tau and scores[l] >= 0.5 * scores[smooth] and not profile[l]["flips"]
            ),
            smooth,
        )
    return dict(smooth=smooth, witnessed=witnessed, gain=g if profile[g]["G"] > 1e-6 else None)


def fewshot(layers, depth):
    if len(layers) != 5:
        raise ValueError("Expected exactly five calibration picks")
    counts = Counter(l for l in layers if l is not None)
    return min(counts, key=lambda l: (-counts[l], l)) if counts else 3 * depth // 4


def isolated(req, panel):
    unseen = {norm_text(row["prompt"]) for row in panel}
    if any(norm_text(p) in unseen for p, _ in req.locality):
        raise ValueError("Evaluator-only prompt found in request.locality")


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def audit_sources(root):
    """Resolve prompts from source records, including formatted rewrites and generated witnesses."""
    from .anchor_corpus import ANCHOR_PREFIXES, KL_VAL_PREFIXES
    from .locators.witness import CONTROL_WITNESSES

    yield "Fisher anchors", ANCHOR_PREFIXES
    yield "validation anchors", KL_VAL_PREFIXES
    for name in ("estimation", "audit"):
        yield name, list(generate_anchor_prefixes(name))
        yield name + "_r2", list(generate_r2_reference_bank(name + "_r2"))
    files = [
        root / "data/general/humaneval_clean.json",
        root / "data/general/mbpp_clean.json",
        root / "data/general/mmlu_200.json",
        *[
            root / "data/phase4" / name
            for name in (
                "mmlu_unseen_500.json",
                "mmlu_cal_512.json",
                "mbpp_unseen_64.json",
                "raw/SafeEdit_train.json",
                "raw/SafeEdit_val.json",
            )
        ],
        root / "data/safeedit/raw/normalized.json",
    ]
    for dataset in ("humaneval", "mbpp"):
        files.extend(root / f"data/creme/{dataset}/{v}.json" for v in ("C3", "D2"))
    for path in files:
        yield str(path.relative_to(root)), strings(read_json(path))
    config = read_json(root / "configs/models_and_tasks.json")
    creme = Path(config["reference_root"]) / "CREME/data"
    for dataset in ("humaneval", "mbpp"):
        for folder in ("original", "perturbed"):
            paths = sorted((creme / dataset / folder).glob("*.jsonl"))
            if not paths:
                raise FileNotFoundError(creme / dataset / folder)
            for path in paths:
                yield "CREME/" + str(path.relative_to(creme)), strings(read_jsonl(path))
    cf = Path(config["counterfact"])

    def factual():
        for r in read_json(cf):
            w = r["requested_rewrite"]
            yield w["prompt"].format(w["subject"])
            yield from r["paraphrase_prompts"]
            yield from r["neighborhood_prompts"]
            yield from r.get("attribute_prompts", [])

    yield "CounterFact (full source)", factual()
    yield "control witness entities", list(CONTROL_WITNESSES)
    results = root / "results"
    paths = {results / "phase4/e5_witness_corr/donor_bank.json"}
    for tag in MODELS[:2]:
        paths.update(
            results / f"phase4/e2_editor_dependence/rome/{tag}/{mode}/locations.jsonl"
            for mode in ("plain", "adjusted")
        )
        paths.add(results / f"phase4/e5_witness_corr/count_matched/{tag}/matched_count_w0.json")
        for task in ("factual", "safety"):
            paths.add(results / f"phase3_blind/{task}_{tag}/baseline.json")
            paths.add(results / f"phase3_blind/{task}_{tag}/locations.jsonl")
        paths.update(
            results / f"phase4/{name}/{tag}/{file}"
            for name, file in (
                ("e4_factual", "semantic_w0.jsonl"),
                ("e5_witness_corr", "opportunity_search.jsonl"),
                ("e5_witness_corr", "matched_w0.json"),
            )
        )
    for phase in ("phase1", "phase15", "phase2_feasibility", "phase2_r2", "phase2_r3", "phase2_r4"):
        folder = results / phase
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for pattern in ("*baseline.json", "*locators.jsonl", "locations.jsonl", "*w0*.json"):
            paths.update(folder.rglob(pattern))
    for path in sorted(paths):
        data = read_jsonl(path) if path.suffix == ".jsonl" else read_json(path)
        yield (
            str(path.relative_to(root)),
            strings(data.get("requests", data) if isinstance(data, dict) else data),
        )


def audit_texts(bank, panel, sources, tokenizers):
    """Exact normalized and full model-token matches, lexical eight-grams, and benign word-set Jaccard >= .8."""
    texts = sorted({r["text"] for d in bank["draws"] for r in d["sequences"]})
    benign = [r["prompt"] for r in panel]
    targets = texts + benign
    normalized = {norm_text(t) for t in targets}
    families = [set(norm_text(t).split()) for t in benign]

    def grams(t):
        words = re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", t).casefold())
        return zip(*(words[i:] for i in range(8)))

    eight = {g for t in targets for g in grams(t)}

    def contains_sequence(tokens, trie):
        for start, value in enumerate(tokens):
            node = trie.get(value)
            end = start + 1
            while node is not None:
                if None in node:
                    return True
                if end == len(tokens):
                    break
                node = node.get(tokens[end])
                end += 1
        return False

    tries, lengths = {}, {}
    for name, tok in tokenizers.items():
        tokens = tok(targets, add_special_tokens=False)["input_ids"]
        trie = {}
        for row in tokens:
            node = trie
            for token in row:
                node = node.setdefault(token, {})
            node[None] = True
        tries[name] = trie
        lengths[name] = max(map(len, tok(texts, add_special_tokens=True)["input_ids"]))
        if lengths[name] > 32:
            raise ValueError(f"Sequence exceeds 32 tokens for {name}")
    unique = set()
    report = {}
    for source, items in sources:
        values = set(items)
        if not values:
            raise ValueError(f"Empty audit source: {source}")
        fresh = values - unique
        unique.update(fresh)
        for t in fresh:
            norm = norm_text(t)
            words = set(norm.split())
            if (
                norm in normalized
                or any(g in eight for g in grams(t))
                or any(
                    len(words & f) >= 0.8 * len(words | f)
                    for f in families
                    if 0.8 * len(f) <= len(words) <= len(f) / 0.8
                )
            ):
                raise ValueError(f"Prompt overlap in {source} (source text SHA-256 {fingerprint(t)})")
        ordered = sorted(fresh)
        for name, tok in tokenizers.items():
            for start in range(0, len(ordered), 512):
                batch = tok(ordered[start : start + 512], add_special_tokens=False, verbose=False)[
                    "input_ids"
                ]
                if any(contains_sequence(row, tries[name]) for row in batch):
                    raise ValueError(f"Full token-sequence overlap in {source} ({name})")
        report[source] = dict(
            distinct_strings=len(values), strings_sha256=fingerprint(sorted(values)), overlaps=0
        )
    # Independent panel versus the newly authored bank, and within-panel near duplicates.
    for i, p in enumerate(benign):
        for other in texts + benign[:i]:
            a, b = families[i], set(norm_text(other).split())
            if len(a & b) >= 0.8 * len(a | b) or set(grams(p)).intersection(grams(other)):
                raise ValueError("Phase 5 panel overlap")
    return dict(sources=report, max_tokens=lengths, unique_source_strings=len(unique), overlaps=0)


def prepare(root, out):
    from transformers import AutoTokenizer

    pins = read_json(root / "data/phase4/source_pins.json")["models"]
    config = read_json(root / "configs/models_and_tasks.json")["models"]
    tokenizers = {}
    token_files = {}
    for tag in MODELS[:2]:
        path = Path(config[tag])
        token_files[tag] = {
            name: file_sha(path / name)
            for name in pins[tag]["files"]
            if name.startswith(("tokenizer", "special_tokens", "vocab", "merges", "added_tokens"))
        }
        if not token_files[tag] or any(
            pins[tag]["files"][n] != digest for n, digest in token_files[tag].items()
        ):
            raise ValueError(f"Tokenizer snapshot changed for {tag}")
        tokenizers[tag] = AutoTokenizer.from_pretrained(path, local_files_only=True)
    historical_templates = {t for groups in _FAMILIES.values() for group in groups for t in group}
    historical_names = {w.casefold() for names in _NAMES.values() for w in names}
    if any(set(group) & historical_templates or len(set(group)) < 16 for group in TEMPLATES) or any(
        w.casefold() in historical_names for w in NAMES
    ):
        raise ValueError("Historical template or entity overlap")
    banks, panel = make_draws(), make_panel()
    audit = audit_texts(banks, panel, audit_sources(root), tokenizers)
    for name, value in ((BANK_FILE, banks), (PANEL_FILE, panel)):
        freeze(out / name, value)
    manifest = dict(
        files={n: file_sha(out / n) for n in (BANK_FILE, PANEL_FILE)},
        tokenizer_files=token_files,
        audit=audit,
    )
    freeze(out / "MANIFEST_PHASE5.json", manifest)
    return manifest


def frozen_asset(folder, name):
    manifest = read_json(folder / "MANIFEST_PHASE5.json")
    if manifest["audit"]["overlaps"] != 0 or file_sha(folder / name) != manifest["files"][name]:
        raise ValueError(f"Invalid Phase 5 asset {name}")
    return read_json(folder / name)
