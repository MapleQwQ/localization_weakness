"""Align perturbed and clean response representations through the selected W_V."""

from contextlib import ExitStack

import torch
import torch.nn.functional as F

from ..model_utils import (freeze_model, generate_tokens, get_layer_module, hidden, module_hook,
                           tokenize)
from .base import BaseEditor, projection_weight, single_layer


def clean_continuation(model, tokenizer, request, clean, response_tokens):
    cached = request.metadata.get("prism_clean_continuation")
    if cached is None:
        return generate_tokens(model, tokenizer, clean, response_tokens)
    continuation = torch.as_tensor(cached, dtype=torch.long, device=clean.input_ids.device)
    if continuation.ndim == 1:
        continuation = continuation.unsqueeze(0)
    if continuation.ndim != 2 or continuation.shape[0] != 1 or not 0 < continuation.shape[1] <= response_tokens:
        raise ValueError("Invalid cached CREME continuation")
    return continuation


class CREMEEditor(BaseEditor):
    name = "CREME"

    def __init__(self, steps=20, lr=5e-4, lambda_reg=0.1, weight_decay=0.0,
                 response_tokens=32, patience=3):
        if min(steps, response_tokens, patience) < 1 or lr <= 0:
            raise ValueError("CREME requires positive steps, response_tokens, patience, and lr")
        self.options = dict(steps=steps, lr=lr, lambda_reg=lambda_reg, weight_decay=weight_decay,
                            response_tokens=response_tokens, patience=patience)

    def config(self, model, location):
        return {**self.options, "optimizer": "Adam", "optimizer_dtype": "float32",
                "rewrite_layer": single_layer(location)}

    @torch.no_grad()
    def w0_cache(self, model, tokenizer, request, layers):
        clean = tokenize(tokenizer, model, request.clean_prompt)
        continuation = clean_continuation(model, tokenizer, request, clean, self.options["response_tokens"])
        references = {}
        with ExitStack() as stack:
            for layer in layers:
                def capture(module, inputs, output, layer=layer):
                    references[layer] = hidden(output)[:, -continuation.shape[1]:].float()
                stack.enter_context(module_hook(get_layer_module(model, layer), capture))
            model(input_ids=torch.cat((clean.input_ids, continuation), dim=1), use_cache=False, logits_to_keep=1)
        return references

    def _apply(self, model, tokenizer, request, location, cost):
        if not request.clean_prompt:
            raise ValueError("CREME requires the clean version of the perturbed prompt")
        layer = single_layer(location)
        name = projection_weight(model, layer)
        param = model.get_parameter(name)
        clean = tokenize(tokenizer, model, request.clean_prompt)
        pert = tokenize(tokenizer, model, request.prompt)
        continuation = clean_continuation(model, tokenizer, request, clean, self.options["response_tokens"])
        if continuation.numel() == 0:
            raise ValueError("CREME clean prompt yielded no continuation tokens")
        clean_ids = torch.cat((clean.input_ids, continuation), dim=1)
        pert_ids = torch.cat((pert.input_ids, continuation), dim=1)
        captured = []

        def capture(module, inputs, output):
            captured.append(hidden(output)[:, -continuation.shape[1]:])

        master = param.detach().float().clone().requires_grad_()
        optimizer = torch.optim.Adam([master], lr=self.options["lr"], weight_decay=self.options["weight_decay"])

        def forward(ids):
            torch.func.functional_call(
                model, {name: master.to(param.dtype)}, (),
                {"input_ids": ids, "use_cache": False, "logits_to_keep": 1},
            )
            return captured.pop().float()

        with ExitStack() as stack:
            stack.enter_context(freeze_model(model))
            stack.enter_context(module_hook(get_layer_module(model, layer), capture))
            references = request.metadata.get("_w0_creme_clean_cache", {})
            if layer in references:
                reference = references[layer]
            else:
                with torch.no_grad():
                    model(input_ids=clean_ids, use_cache=False, logits_to_keep=1)
                    reference = captured.pop().float()
            last_loss, no_improvement = float("inf"), 0
            with torch.enable_grad():
                for _ in range(self.options["steps"]):
                    optimizer.zero_grad(set_to_none=True)
                    align = F.mse_loss(forward(pert_ids), reference)
                    preserve = F.mse_loss(forward(clean_ids), reference)
                    loss = align + self.options["lambda_reg"] * preserve
                    value = loss.item()
                    no_improvement = 0 if value < last_loss else no_improvement + 1
                    last_loss = min(last_loss, value)
                    if no_improvement >= self.options["patience"]:
                        break
                    loss.backward()
                    cost.backward_passes += 1
                    optimizer.step()
        with torch.no_grad():
            param.copy_(master)
