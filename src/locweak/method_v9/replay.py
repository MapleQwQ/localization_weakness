"""Right-padded, teacher-forced rank-one replay and directional derivatives."""
from contextlib import ExitStack
import math
import warnings

import torch

from ..editors.rome_editor import ROMEEditor, rewrite_batch
from ..model_utils import (encode_completion, freeze_model, get_mlp_down_proj_name,
                           module_hook, subject_tokens)
from ..weight_guard import WeightGuard
from .trajectory import down

SITES = ("all_token", "subject_only", "non_subject_only", "bare_key_restored")


class ProbeBatch:
    def __init__(self, model, tokenizer, probes):
        self.pairs = list(probes)
        self.encoded = [encode_completion(tokenizer, model, *pair) for pair in self.pairs]
        self.inputs = rewrite_batch(tokenizer, self.encoded)
        indices = [(i, j - 1) for i, (ids, start) in enumerate(self.encoded)
                   for j in range(start, ids.size(1))]
        self.rows, self.cols = torch.tensor(indices, device=self.inputs["input_ids"].device).T
        self.lengths = [ids.size(1) - start for ids, start in self.encoded]

    @torch.no_grad()
    def score(self, model):
        y = self.inputs["input_ids"][self.rows, self.cols + 1]
        z = model(**self.inputs).logits[self.rows, self.cols].float()
        target = z.gather(1, y[:, None]).flatten()
        logp = target - z.logsumexp(-1)
        z.scatter_(1, y[:, None], -torch.inf)
        rival, rival_ids = z.max(-1)
        stats = torch.stack((target - rival, logp, rival_ids.float()), -1).cpu()
        scores = []
        for group in stats.split(self.lengths):
            margins, logs, rivals = group.T
            worst = margins.argmin().item()
            scores.append(dict(min_margin=margins[worst].item(), first_margin=margins[0].item(),
                               mean_logp=logs.mean().item(), exact_tf_match=bool(margins[worst] > 0),
                               token_margins=margins.tolist(), worst=worst,
                               competitors=rivals.long().tolist()))
        return scores


def _batch(model, tokenizer, probes):
    return probes if isinstance(probes, ProbeBatch) else ProbeBatch(model, tokenizer, probes)


def score_probes(model, tokenizer, probes):
    return _batch(model, tokenizer, probes).score(model)


@torch.no_grad()
def eval_nonlinear_replay(model, tokenizer, layer, d_l, delta, probes, *, use_suffix_cache=False,
                          site="all_token", positions=None, bare_gamma=None, capture=None):
    if use_suffix_cache:
        warnings.warn("Suffix replay is unaudited for these backbones. Using full forward.", stacklevel=2)
    if site not in SITES:
        raise ValueError(site)
    batch = _batch(model, tokenizer, probes)

    def replay(module, args, out):
        gamma = torch.einsum("bsd,d->bs", args[0].float(), d_l.float())
        if positions is not None:
            mask = torch.arange(gamma.size(1), device=gamma.device)[None] == positions[:, None]
            if capture is not None:
                capture.append(gamma.gather(1, positions[:, None]).flatten())
            if site == "subject_only":
                gamma = gamma * mask
            elif site == "non_subject_only":
                gamma = gamma * ~mask
            elif site == "bare_key_restored":
                gamma = mask * bare_gamma
        elif site != "all_token":
            raise ValueError("Ablations require subject positions")
        return out + (gamma.unsqueeze(-1) * delta.float()).to(out.dtype)

    with module_hook(down(model, layer), replay):
        return batch.score(model)


@torch.no_grad()
def verify_replay_matches_weight_edit(model, tokenizer, layer, d_l, delta, probes, *, tolerance=1.0):
    batch = _batch(model, tokenizer, probes)
    predicted = eval_nonlinear_replay(model, tokenizer, layer, d_l, delta, batch)
    name = get_mlp_down_proj_name(model, layer) + ".weight"
    with WeightGuard(model, [name], allow_zero=True, device_snapshot=True):
        ROMEEditor.apply_rank_one(down(model, layer), d_l.float(), delta.float())
        actual = batch.score(model)
    differences = [abs(x - y) for a, b in zip(actual, predicted, strict=True)
                   for x, y in zip(a["token_margins"], b["token_margins"], strict=True)]
    error = max(differences) if all(map(math.isfinite, differences)) else math.inf
    if not error < tolerance:
        raise AssertionError(f"Layer {layer} max absolute token margin error {error} >= {tolerance}")
    return error


@torch.no_grad()
def eval_causal_decomposition(model, tokenizer, layer, d_l, delta, probes, subjects, bare_gamma=None,
                              *, on_all_token=None):
    """If omitted, the first row must be the bare edit. Contrasts have their own subjects."""
    batch = _batch(model, tokenizer, probes)
    if isinstance(subjects, str):
        subjects = [subjects] * len(batch.pairs)
    positions = torch.tensor([subject_tokens(tokenizer, p, s)[-1]
                              for (p, _), s in zip(batch.pairs, subjects, strict=True)], device=d_l.device)
    result, captured = {}, []
    for site in SITES:
        result[site] = eval_nonlinear_replay(
            model, tokenizer, layer, d_l, delta, batch, site=site, positions=positions,
            bare_gamma=bare_gamma, capture=captured if site == "all_token" else None)
        if site == "all_token" and on_all_token is not None:
            on_all_token()
        if bare_gamma is None:
            bare_gamma = captured[0][0]
    gamma = captured[0]
    result.update(bare_gamma=float(bare_gamma), gamma_subj=gamma.tolist(),
                  gamma_ratio=(gamma / bare_gamma).tolist() if bare_gamma else [None] * len(gamma))
    return result


@torch.enable_grad()
def eval_first_order_linear(model, tokenizer, probes, duals, deltas, *, base=None):
    """One backward per probe for all layers and displacements.

    deltas maps layer to vector or {checkpoint: vector}. Two independent
    copies of the same prompt differentiate worst and first margins together.
    Scalar gates have separate rows, so differentiating their sum yields both
    derivatives without vmap support in attention backward kernels.
    """
    batch = _batch(model, tokenizer, probes)
    base = batch.score(model) if base is None else base
    vectors = {l: ds if isinstance(ds, dict) else {None: ds} for l, ds in deltas.items()}
    predictions = {l: {k: [] for k in ds} for l, ds in vectors.items()}
    matrices = {l: torch.stack(list(ds.values())).detach().float() for l, ds in vectors.items()}
    with freeze_model(model):
        for (ids, start), ref in zip(batch.encoded, base, strict=True):
            gates = {}
            with ExitStack() as hooks:
                for l, matrix in matrices.items():
                    gate = gates[l] = torch.zeros(2, len(matrix), device=ids.device, requires_grad=True)

                    def insert(module, args, out, g=gate, shifts=matrix, dual=duals[l]):
                        # Stop gradients through the direction, evaluated at W0.
                        gamma = args[0].detach().float() @ dual.detach().float()
                        shift = gamma[..., None] * (g @ shifts)[:, None, :]
                        return out + shift.to(out.dtype)

                    hooks.enter_context(module_hook(down(model, l), insert))
                inputs = ids.expand(2, -1)
                logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs, dtype=torch.bool),
                               use_cache=False).logits
                j = ref["worst"]
                cols = torch.tensor([j, 0], device=ids.device) + start
                rows = torch.arange(2, device=ids.device)
                rivals = [ref["competitors"][j], ref["competitors"][0]]
                margins = (logits[rows, cols-1, inputs[rows, cols]].float()
                           - logits[rows, cols-1, rivals].float())
                derivs = torch.autograd.grad(margins.sum(), tuple(gates.values()))
                packed = torch.cat(derivs, dim=1).T.tolist()
                for (l, k), (dm, df) in zip(((l, k) for l, ds in vectors.items() for k in ds),
                                            packed, strict=True):
                    m = ref["min_margin"] + dm
                    predictions[l][k].append(dict(min_margin=m, first_margin=ref["first_margin"] + df,
                                                   exact_tf_match=m > 0, d_min=dm, d_first=df))
                del logits, margins
    return {l: pred[None] if None in pred else pred for l, pred in predictions.items()}
