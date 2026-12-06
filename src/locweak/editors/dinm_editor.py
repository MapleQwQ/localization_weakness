"""Safety-target likelihood with EasyEdit's benign-response KL preservation."""

import torch
import torch.nn.functional as F

from ..model_utils import answer_log_probs, encode_completion, freeze_model
from .base import BaseEditor, projection_weight


class DINMEditor(BaseEditor):
    name = "DINM"

    def __init__(self, steps=10, lr=5e-4, kl_factor=0.1, weight_decay=0.0, norm_constraint=None):
        if steps < 1 or lr <= 0 or kl_factor <= 0:
            raise ValueError("DINM requires positive steps, lr, and kl_factor")
        self.options = dict(steps=steps, lr=lr, kl_factor=kl_factor, weight_decay=weight_decay,
                            norm_constraint=norm_constraint)

    def config(self, model, location):
        return {**self.options, "optimizer": "Adam", "optimizer_dtype": "float32",
                "rewrite_layer": location.selected_layers[0]}

    @torch.no_grad()
    def w0_cache(self, model, tokenizer, request):
        locality = [encode_completion(tokenizer, model, *pair) for pair in request.locality]
        reference = [model(input_ids=x, use_cache=False).logits[:, i - 1:-1].float().softmax(-1)
                     for x, i in locality]
        return locality, reference

    def _apply(self, model, tokenizer, request, location, cost):
        if not request.locality:
            raise ValueError("DINM requires at least one benign prompt/response pair")
        name = projection_weight(model, location.selected_layers[0])
        param = model.get_parameter(name)
        ids, start = encode_completion(tokenizer, model, request.prompt, request.target)
        baseline = request.metadata.get("_w0_dinm_locality_cache")
        locality, reference = baseline if baseline is not None else self.w0_cache(model, tokenizer, request)
        master = param.detach().float().clone().requires_grad_()
        optimizer = torch.optim.Adam([master], lr=self.options["lr"], weight_decay=self.options["weight_decay"])

        def forward(tokens):
            return torch.func.functional_call(model, {name: master.to(param.dtype)}, (),
                                              {"input_ids": tokens, "use_cache": False})

        # EasyEdit/dinm_main.py:139-159 weights edit NLL by kl_factor and adds KL(base || edited).
        with freeze_model(model), torch.enable_grad():
            for step in range(self.options["steps"]):
                optimizer.zero_grad(set_to_none=True)
                nll = -answer_log_probs(forward(ids).logits, ids, start).mean()
                loss = self.options["kl_factor"] * nll
                # The unedited distribution is the KL minimum at step zero.
                if step:
                    loss = loss + torch.stack([
                        F.kl_div(forward(x).logits[:, i - 1:-1].float().log_softmax(-1), ref, reduction="batchmean")
                        / (x.shape[1] - i)
                        for (x, i), ref in zip(locality, reference, strict=True)
                    ]).mean()
                loss.backward()
                cost.backward_passes += 1
                optimizer.step()
                eps = self.options["norm_constraint"]
                if eps is not None:
                    with torch.no_grad():
                        master.copy_(param + (master - param).clamp(-eps, eps))
        with torch.no_grad():
            param.copy_(master)
