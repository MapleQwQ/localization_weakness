"""Frozen unlabeled contexts and matrix-free all-layer covariance factors."""
from contextlib import ExitStack
from dataclasses import dataclass

import torch

from ..model_utils import device_of, get_mlp_down_proj_name, get_num_layers, module_hook
from .r2_probes import BACKGROUND, positives, subject_span

UNIV20 = BACKGROUND + (
    ("Sahara Desert", "The Sahara Desert lies in northern"),
    ("Great Barrier Reef", "The Great Barrier Reef lies off the coast of"),
    ("Machu Picchu", "Machu Picchu is an Inca site in"),
    ("Eiffel Tower", "The Eiffel Tower stands in the city of"),
    ("Isaac Newton", "Isaac Newton formulated the laws of"),
    ("Marie Curie", "Marie Curie pioneered the study of"),
    ("Charles Darwin", "Charles Darwin proposed evolution by natural"),
    ("DNA", "The two strands of DNA form a double"),
    ("Chlorophyll", "Chlorophyll gives leaves their characteristic color of"),
    ("Hamlet", "The tragedy Hamlet was written by"),
    ("Mona Lisa", "The Mona Lisa was painted by"),
    ("The Starry Night", "The Starry Night was painted by Vincent van"),
)


def contexts(bare):
    prompts = positives(bare)
    return tuple(prompts[k] for k in ("bare", "gp1", "gp2"))


def audit_univ20_overlap():
    """Text-only audit outside collection. The manifest calls neighborhoods locality."""
    from ..method_v9.data import load_splits

    def norm(text):
        return " ".join(text.casefold().split())

    splits = load_splits()
    rows = splits["calibration"] + splits["dev100"]
    if len(rows) != 120 or len({norm(r["subject"]) for r in rows}) != 120:
        raise AssertionError("Incomplete overlap audit")
    reference = {norm(text) for r in rows for text in (
        r["subject"], r["prompt"], *r["generalization_prompts"],
        *r.get("neighborhood_prompts", ()), *(pair[0] for pair in r.get("locality", ())))
        if norm(text)}
    audit = {}
    columns = zip(*[(s, *contexts(q)) for s, q in UNIV20], strict=True)
    for name, texts in zip(("subject", "bare", "gp1", "gp2"), columns, strict=True):
        for query in map(norm, texts):
            for text in reference:
                if query in text or text in query:
                    raise AssertionError(f"{name} overlap between {query!r} and {text!r}")
        audit[name] = dict(n=len(texts), exact=0, substring=0)
    return audit


@torch.no_grad()
def capture_keys(model, tokenizer, pairs, *, greedy=False):
    """One right-padded backbone pass, [layer, text, d_ff]. No full-vocab bank logits."""
    subjects, prompts = zip(*pairs, strict=True)
    inputs = tokenizer(list(prompts), padding=True, padding_side="right", return_tensors="pt",
                       return_offsets_mapping=True, return_token_type_ids=False)
    spans = [subject_span(q, s) for s, q in pairs]
    offsets = inputs.pop("offset_mapping").tolist()
    inputs = inputs.to(device_of(model))
    positions = [max(j for j, (a, b) in enumerate(tokens) if b > left and a < right)
                 for (left, right), tokens in zip(spans, offsets, strict=True)]
    rows = torch.arange(len(subjects), device=device_of(model))
    positions = torch.tensor(positions, device=rows.device)
    keys = []

    def capture(module, args):
        keys.append(args[0][rows, positions].float())

    with ExitStack() as hooks:
        for layer in range(get_num_layers(model)):
            site = model.get_submodule(get_mlp_down_proj_name(model, layer))
            hooks.enter_context(module_hook(site, capture, pre=True))
        hidden = model.base_model(**inputs, use_cache=False).last_hidden_state
    if len(keys) != get_num_layers(model):
        raise ValueError("Expected exactly one MLP projection per layer")
    if greedy:
        last = hidden[rows, inputs.attention_mask.sum(-1) - 1]
        return torch.stack(keys), model.lm_head(last).argmax(-1).tolist()
    return torch.stack(keys)


@dataclass(frozen=True)
class Bank:
    delta: torch.Tensor  # [L, M, Q, D]
    trace_mean: torch.Tensor  # [L, M], trace per feature within each entity

    @classmethod
    def from_keys(cls, keys):
        delta = keys - keys.mean(-2, keepdim=True)
        return cls(delta, delta.square().mean((-1, -2)))

    def entity_variances(self, duals):
        """[editor, L, D] -> [editor, M, L]. Shrinkage is linear in entity moments."""
        projections = torch.einsum("lmqd,eld->emlq", self.delta, duals)
        isotropic = self.trace_mean.T * duals.square().sum(-1)[:, None, :]
        return .9 * projections.square().mean(-1) + .1 * isotropic

    def sigmas(self, duals):
        moments = self.entity_variances(duals).double()
        result = {}
        for n, key in ((20, "univ20"), (8, "bg8")):
            group = moments[:, :n]
            total = group.sum(1, keepdim=True)
            result["sigma_" + key] = (total[:, 0] / n).sqrt()
            result[f"sigma_loo{n}"] = ((total - group) / (n - 1)).clamp_min(0).sqrt()
        return result


def capture_bank(model, tokenizer):
    pairs = [(s, q) for s, bare in UNIV20 for q in contexts(bare)]
    return Bank.from_keys(capture_keys(model, tokenizer, pairs).unflatten(1, (20, 3)))
