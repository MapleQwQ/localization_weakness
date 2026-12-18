"""Single-layer rank-eight LoRA on the frozen Llama Pilot-20 panel."""
import argparse
from collections import Counter
import json
import math
from statistics import fmean
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from ..editors.rome_editor import rewrite_batch, rewrite_nll
from ..empirical.config import MMLU_EVAL_PATH
from ..empirical.fast_eval import PreparedMMLUPanel, evaluate_factual_batched
from ..empirical.metrics_v7 import compute_empirical_h
from ..model_utils import (encode_completion, freeze_model, get_mlp_down_proj_name,
                           module_hook, subject_tokens, tokenize)
from ..phase4_utils import file_sha
from ..weight_guard import WeightGuard
from . import data, dev100_runner as runner, probes, probes_v2 as bank_io, selectors, trajectory as tr
from .pilot_runner import _target, atomic, digest, writer
from .r2_stats import relation_swap

TAG = "llama3.1"
LORA_CANDS = [4, 10, 16, 22]


class Adapter(nn.Module):
    def __init__(self, projection):
        super().__init__()
        device = projection.weight.device
        self.A = nn.Parameter(torch.empty(8, projection.in_features, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(projection.out_features, 8, device=device, dtype=torch.float32))
        generator = torch.Generator(device=device).manual_seed(42)
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=generator)

    def forward(self, x):
        return 2. * F.linear(F.linear(x.float(), self.A), self.B)

    def attach(self, projection):
        def apply(module, inputs, out):
            return out + self(inputs[0]).to(out.dtype)
        return module_hook(projection, apply)

    @torch.no_grad()
    def effective_rank(self):
        return int(torch.linalg.matrix_rank((self.B @ self.A).float()))


def train(model, tok, request, layer, hp, *, max_steps=25, stop_loss=.05):
    projection = tr.down(model, layer)
    adapter = Adapter(projection)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
    rewriting = [encode_completion(tok, model, t.format(request.prompt), request.target)
                 for t in hp.context_templates]
    anchor = f"{request.subject} is a"
    pos = subject_tokens(tok, anchor, request.subject)[-1]
    inputs = tokenize(tok, model, anchor)
    batch = rewrite_batch(tok, rewriting, inputs.input_ids)
    with torch.no_grad():
        ref = model(**inputs, use_cache=False).logits[:, pos].float().log_softmax(-1)
    steps = 0
    with freeze_model(model), adapter.attach(projection), torch.enable_grad():
        for step in range(max_steps):
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            current = logits[-1:, pos].float().log_softmax(-1)
            kl = F.kl_div(ref, current, reduction="batchmean", log_target=True)
            loss = rewrite_nll(logits, rewriting) + hp.kl_factor * kl
            if step and loss.item() < stop_loss:
                break
            loss.backward()
            optimizer.step()
            steps += 1
    return adapter, steps


def endpoint(model, tok, row, layer, hp, queries, panel):
    start = tr.clock(model)
    request = runner.edit_request(row)
    kinds, batch = runner.probe_batch(model, tok, request, queries)
    base = batch.score(model)
    name = get_mlp_down_proj_name(model, layer) + ".weight"
    with WeightGuard(model, [name], allow_zero=True, device_snapshot=True) as guard:
        adapter, steps = train(model, tok, request, layer, hp)
        rank = adapter.effective_rank()
        if not 1 < rank <= 8:
            raise ValueError(f"Unexpected LoRA rank for {request.id} at {layer}, rank {rank}")
        with adapter.attach(tr.down(model, layer)):
            after = batch.score(model)
            combined = selectors.summarize(kinds, after, base)
            ix = [j for j, k in enumerate(kinds) if j == 0 or k in probes.PREFIXES]
            c0 = selectors.summarize(*([v[j] for j in ix] for v in (kinds, after, base)))
            # Evaluation labels are introduced only after proxy scores are final.
            evaluation = SimpleNamespace(prompt=request.prompt, target=request.target,
                                         generalization_prompts=row["generalization_prompts"],
                                         locality=row["locality"])
            metrics = evaluate_factual_batched(
                model, tok, evaluation, row["base_correct_loc_indices"][TAG], max_new_tokens=12)
            kr, n, retained = panel.evaluate_kr(model, edited_layer=layer)
            h = compute_empirical_h(metrics["eff"], metrics["gen"], metrics["loc"], kr)
            if h is None:
                raise ValueError("Incomplete factual or MMLU evaluation")
    return dict(metrics, kr=kr, n_mmlu_base_correct=n, n_mmlu_retained=retained, h_score=h,
                rank=rank, steps=steps, combined=combined, c0=c0, weight_restored=guard.weight_restored,
                wall_s=tr.clock(model) - start)


def summarize(outcomes, rows):
    def means(pairs):
        return {k: fmean(outcomes[p][k] for p in pairs) for k in ("eff", "gen", "loc", "kr", "h_score")}

    methods = {f"Fixed-L{l}": means([(i, l) for i in rows]) for l in LORA_CANDS}
    best = max(methods, key=lambda k: methods[k]["h_score"])
    methods["Best-Fixed (oracle)"] = dict(methods[best], fixed=best)
    methods["Random-4"] = means(list(outcomes))
    picks = {}
    for i in rows:
        layers = {l: outcomes[i, l] for l in LORA_CANDS}
        combined = selectors.select({l: r["combined"] for l, r in layers.items()}, LORA_CANDS)
        c0 = selectors.select({l: r["c0"] for l, r in layers.items()}, LORA_CANDS)
        picks[i] = {"Oracle-4": max(layers, key=lambda l: layers[l]["h_score"]),
                    "CORE-Loc (LoRA, R2)": combined["R2"], "CORE-Loc (LoRA, C0-only R2)": c0["R2"],
                    "LoRA R1": combined["R1"], "LoRA C0-only R1": c0["R1"]}
    for method in next(iter(picks.values())):
        methods[method] = means([(i, p[method]) for i, p in picks.items()])
    cell = TAG, "lora"
    swap, _ = relation_swap(rows, {i: r["metadata"]["relation_id"] for i, r in rows.items()},
                            {cell: {i: p["CORE-Loc (LoRA, R2)"] for i, p in picks.items()}},
                            {cell: outcomes})
    return dict(methods=methods, picks=picks, within_relation=swap,
                rank_distribution=dict(Counter(v["rank"] for v in outcomes.values())))


def markdown(report):
    swap = report["within_relation"]
    lines = ["# Single-layer LoRA on Llama 3.1", "",
             "Random-4 averages all four outcomes per subject. R1 uses L4 as its reference.", "",
             "Method | Eff | Gen | Loc | KR | H_emp", "--- | --- | --- | --- | --- | ---"]
    for name, values in report["methods"].items():
        lines.append(" | ".join([name, *(f"{values[k]:.5f}" for k in ("eff", "gen", "loc", "kr", "h_score"))]))
    lines.extend(["", f"Best fixed layer is {report['methods']['Best-Fixed (oracle)']['fixed']}.",
                  f"Within-relation ΔH is {swap['recipient_equal']:.5f} over {swap['n_subjects']} subjects.",
                  f"Effective rank counts are {report['rank_distribution']}.",
                  f"Total wall time was {report['wall_s']:.2f} seconds."])
    return "\n".join(lines) + "\n"


def run():
    start = perf_counter()
    bank, rows = bank_io.pilot_bank(), data.pilot()
    model, tok = _target(TAG)
    hp = data.load_hparams(TAG, "rome")
    identity = data.identity(TAG, "rome")
    if file_sha(MMLU_EVAL_PATH) != identity["mmlu_sha256"]:
        raise ValueError("Phase 7 evaluator changed")
    panel = PreparedMMLUPanel(model, tok, batch_size=identity["batch_size"])
    outcomes = {}
    for l in LORA_CANDS:
        panel.prepare_layer(model, l)
        for i, row in rows.items():
            outcomes[i, l] = endpoint(model, tok, row, l, hp, bank_io.queries(bank, TAG, i), panel)
    report = summarize(outcomes, rows)
    report.update(bank_sha=digest(bank), wall_s=tr.clock(model) - start,
                  mmlu_base_correct_indices=panel.base_correct_indices,
                  endpoints=[dict(r, case_id=i, layer=l) for (i, l), r in outcomes.items()])
    return report


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    path = bank_io.OUT / f"lora_poc_{TAG}.json"
    with writer(path):
        report = run()
        atomic(path, json.dumps(report, allow_nan=False, indent=2))
        atomic(path.with_suffix(".md"), markdown(report))


if __name__ == "__main__":
    main()
