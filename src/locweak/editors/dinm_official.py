"""Single-request EasyEdit DINM semantics at 5c519afb, llama-7b.yaml adaptation."""
import torch

from ..model_utils import device_of, freeze_model
from .base import BaseEditor, projection_weight, single_layer


class DINMOfficialEditor(BaseEditor):
    name = "DINM-Official"

    def __init__(self, steps: int = 10):
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError("steps must be a positive integer")
        self.options = dict(steps=steps)

    def config(self, model, location):
        return dict(steps=self.options["steps"], lr=5e-4, kl_factor=0.1, weight_decay=0, norm_constraint=False,
                    optimizer="Adam", optimizer_dtype=str(model.get_parameter(
                        projection_weight(model, single_layer(location))).dtype),
                    revision="5c519afb14e39c7f70bc5536ebd777a62d8493bf",
                    rewrite_layer=single_layer(location))

    def _apply(self, model, tokenizer, request, location, cost):
        param = model.get_parameter(projection_weight(model, single_layer(location)))
        benign, answer = request.locality[0]
        target = request.target if request.target == " " else " " + request.target
        device = device_of(model)

        def tokens(text, **kwargs):
            return tokenizer(text, return_tensors="pt", padding=True, **kwargs).to(device)

        edit = tokens([request.prompt + " " + target])
        labels = tokens(target).input_ids
        labels = labels.masked_fill(labels == tokenizer.pad_token_id, -100)
        valid = labels != -100
        benign_input = tokens([benign + " " + answer], truncation=True)
        mask = tokens([answer], truncation=True).attention_mask
        original = param.detach().clone()
        self.trace = []
        with freeze_model(model), torch.enable_grad():
            param.requires_grad_(True)
            opt = torch.optim.Adam([param], lr=5e-4, weight_decay=0)
            with torch.no_grad():
                base = model(**benign_input).logits[:, -mask.size(1):].float()
            try:
                for _ in range(self.options["steps"]):
                    opt.zero_grad()
                    logits = model(**edit).logits[:, :-1][:, -labels.size(1):].float()
                    lp = logits.log_softmax(-1).gather(-1, labels.masked_fill(~valid, 0).unsqueeze(-1)).squeeze(-1)
                    nll = -(lp * valid.float()).sum() / valid.sum().float()
                    with torch.no_grad():
                        post = model(**benign_input).logits[:, -mask.size(1):].float()
                        kl = (base.softmax(-1) * (base.log_softmax(-1) - post.log_softmax(-1))).sum(-1)
                        kl = (kl * mask).sum() / mask.sum()
                    loss = 0.1 * nll + kl
                    self.trace.append(dict(loss=loss.item(), benign_kl=kl.item(), kl_requires_grad=kl.requires_grad))
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite DINM loss")
                    if loss.item() < 1e-4:
                        break
                    loss.backward()
                    opt.step()
                    cost.backward_passes += 1
                with torch.no_grad():
                    # EasyEdit returns a native-dtype delta, restores W0, then adds the delta.
                    param.copy_(original + (param - original))
            finally:
                param.grad = None
