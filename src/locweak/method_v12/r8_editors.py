"""Step 6 single-request editors. See docs/phase12_r8_step6.md for the config audit."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from unicodedata import normalize

import torch
from torch.nn import functional as F

from ..editors.rome_editor import rewrite_batch, rewrite_nll
from ..empirical.config import PHASE7_MODELS
from ..method_v9.trajectory import down
from ..model_utils import (device_of, encode_completion, freeze_model, get_layer_module,
                           get_layer_name, get_mlp_down_proj_name, get_num_layers, hidden,
                           module_hook, replace_hidden, subject_tokens, tokenize)
from ..weight_guard import WeightGuard
from .r3_bank import UNIV20

EDITORS = ("FT", "LoRA", "MEMIT", "UnKE")
BACKGROUND = tuple(q for _, q in UNIV20)


@dataclass(frozen=True)
class Config:
    ft_layer: int
    modules: tuple[str, str]
    lora_steps: int
    memit_start: int
    width: int
    ft_steps: int = 25
    ft_lr: float = 5e-4
    ft_stop: float = 1e-2
    rank: int = 8
    alpha: int = 32
    dropout: float = .1
    lora_lr: float = .005
    mom2: float = 15000
    unke_layer: int = 7
    fit_steps: int = 50
    fit_lr: float = 2e-4
    v_num_grad_steps: int = 25
    v_lr: float = .5
    clamp_norm_factor: float = 4.
    v_weight_decay: float = .001
    kl_factor: float = .0625
    v_stop_loss: float = .05

    def native(self, depth):
        return dict(FT=self.ft_layer, LoRA=depth // 2, MEMIT=self.memit_start, UnKE=self.unke_layer)

    def layers(self, editor, anchor, depth):
        width = self.width if editor == "MEMIT" else 1
        if editor not in EDITORS or not 0 <= anchor <= depth - width:
            raise ValueError(f"Illegal {editor} placement {anchor} at depth {depth}")
        return tuple(range(anchor, anchor + width))


def config(tag, editor):
    PHASE7_MODELS[tag]
    gpt = tag == "gpt-j-6b"
    qwen = tag == "qwen3-8B"
    settings = {}
    if editor == "UnKE":
        settings.update(kl_factor=0., v_stop_loss=-1.)
    elif editor == "MEMIT" and gpt:
        settings.update(clamp_norm_factor=.75, v_weight_decay=.5)
    return Config(27 if qwen else 21, ("mlp.fc_in", "mlp.fc_out") if gpt else
                  ("self_attn.q_proj", "self_attn.v_proj"), 60 if qwen else 50,
                  3 if gpt else 4, 6 if gpt else 5, **settings)


def seed(*parts):
    return int.from_bytes(sha256("|".join(parts).encode()).digest()[:8], "big")


@torch.no_grad()
def templates(model, tok):
    """MEMIT's two groups. Draw once with a private generator, top five, total length ten."""
    prefixes = []
    rng = torch.Generator(device=device_of(model)).manual_seed(42)
    for text in ("The", "Therefore", "Because", "I", "You"):
        ids = tokenize(tok, model, text).input_ids
        while ids.size(1) < 10:
            values, indices = model(input_ids=ids, use_cache=False).logits[:, -1].float().topk(5)
            sample = torch.multinomial(values.softmax(-1), 1, generator=rng)
            ids = torch.cat((ids, indices.gather(1, sample)), 1)
        prefix = normalize("NFKD", tok.decode(ids[0], skip_special_tokens=True))
        prefix = prefix.replace("\n\n", " ").replace("<|endoftext|>", "").replace("{", " ").replace("}", " ")
        prefixes.append(prefix + ". {}")
    return ("{}", *prefixes)


@dataclass
class Batch:
    rewriting: list
    inputs: dict
    positions: list
    prompts: list


def training_batch(model, tok, req, contexts=None):
    memit = contexts is not None
    prompts = [p.format(req.prompt) for p in contexts] if memit else [req.prompt]
    rewriting = [encode_completion(tok, model, q, req.target) for q in prompts]
    extra = []
    positions = [rewriting[0][1] - 1]
    if memit:
        kl = req.subject + " is a"
        extra = [tokenize(tok, model, kl).input_ids[0]]
        positions = [subject_tokens(tok, q, req.subject)[-1] for q in (*prompts, kl)]
    return Batch(rewriting, rewrite_batch(tok, rewriting, extra), positions, prompts)


def optimize_delta(model, layer, batch, hp):
    """EasyEdit compute_z on the final residual stream. Last iteration is read-only."""
    initial = reference = None
    delta = torch.zeros(model.config.hidden_size, device=device_of(model), requires_grad=True)
    opt = torch.optim.Adam([delta], lr=hp.v_lr)
    rows = torch.arange(len(batch.positions), device=delta.device)

    def inject(module, args, output):
        nonlocal initial
        h = hidden(output).clone()
        if initial is None:
            initial = h[0, batch.positions[0]].detach().float().clone()
        h[rows, batch.positions] += delta.to(h.dtype)
        return replace_hidden(output, h)

    with module_hook(get_layer_module(model, layer), inject):
        for step in range(hp.v_num_grad_steps):
            logits = model(**batch.inputs).logits
            norm = initial.norm().clamp_min(1e-12)
            loss = rewrite_nll(logits, batch.rewriting) + hp.v_weight_decay * delta.norm() / norm.square()
            if hp.kl_factor:
                logp = logits[-1:, batch.positions[-1]].float().log_softmax(-1)
                if reference is None:
                    reference = logp.detach()
                else:
                    loss = loss + hp.kl_factor * F.kl_div(reference, logp, log_target=True, reduction="batchmean")
            if step == hp.v_num_grad_steps - 1 or loss.item() < hp.v_stop_loss:
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.mul_((hp.clamp_norm_factor * norm / delta.norm().clamp_min(1e-12)).clamp_max(1))
    return initial + delta.detach()


def dual(factor, key, mom2):
    """Sherman-Morrison solve (mom2 C + k k^T)^-1 k with the cached chol(C)."""
    k = key.to(factor)
    v = torch.cholesky_solve(k[:, None], factor).flatten()
    return (v / (mom2 + k.dot(v))).float()


def pooled(keys):
    return (keys[..., 0, :] + keys[..., 1:, :].mean(-2)) / 2


def memit(model, tok, req, layers, hp, factors, contexts):
    batch = training_batch(model, tok, req, contexts)
    end = layers[-1]
    target = optimize_delta(model, end, batch, hp)
    inputs = tokenize(tok, model, batch.prompts, padding=True, padding_side="right")
    rows = torch.arange(len(batch.prompts), device=target.device)
    with torch.no_grad():
        for layer in layers:
            # Remeasure both keys and the remaining residual after each real write.
            values = {}
            site = down(model, layer)

            def capture_key(module, args):
                values["k"] = pooled(args[0][rows, batch.positions[:-1]].float())

            def capture_exit(module, args, output):
                values["z"] = hidden(output)[0, batch.positions[0]].float()

            with module_hook(site, capture_key, pre=True), module_hook(get_layer_module(model, end), capture_exit):
                model.base_model(**inputs, use_cache=False)
            d = dual(factors[layer], values["k"], hp.mom2)
            residual = (target - values["z"]) / (end - layer + 1)
            site.weight.copy_(site.weight.float().addr(residual, d))


@torch.no_grad()
def block_data(model, tok, texts, layers):
    """Keep native masks, rotary embeddings and other architecture-specific arguments."""
    batch = tokenize(tok, model, list(texts), padding=True, padding_side="right")
    saved = {}

    def capture(layer, module, args, kwargs, output):
        saved[layer] = (args, kwargs, hidden(output).detach().clone())

    with ExitStack() as stack:
        for layer in layers:
            block = get_layer_module(model, layer)
            hook = block.register_forward_hook(
                lambda *a, i=layer: capture(i, *a), with_kwargs=True)
            stack.callback(hook.remove)
        model.base_model(**batch, use_cache=False)
    return saved


@contextmanager
def trainable(params):
    """Only the declared parameters receive gradients. Preserve any caller gradients."""
    params = list(params)
    old = [p.grad for p in params]
    try:
        for p in params:
            p.grad = None
            p.requires_grad_(True)
        yield
    finally:
        for p, grad in zip(params, old, strict=True):
            p.grad = grad
            p.requires_grad_(False)


def unke(model, tok, req, layer, hp, preservation):
    target = optimize_delta(model, layer, training_batch(model, tok, req), hp)
    args, kwargs, y = block_data(model, tok, [req.prompt], [layer])[layer]
    y[0, -1] = target.to(y)
    bg_args, bg_kwargs, bg = preservation[layer]
    block = get_layer_module(model, layer)
    groups = {True: [], False: []}
    for name, p in block.named_parameters():
        groups["norm" in name or name.startswith("ln_")].append(p)
    with trainable(block.parameters()):
        opt = torch.optim.AdamW([dict(params=p, weight_decay=0. if norm else .01)
                                 for norm, p in groups.items()], lr=hp.fit_lr)
        for _ in range(hp.fit_steps):
            opt.zero_grad(set_to_none=True)
            keep = hidden(block(*bg_args, **bg_kwargs))
            edit = hidden(block(*args, **kwargs))
            loss = F.mse_loss(keep.float(), bg.float()) + F.mse_loss(edit.float(), y.float())
            loss.backward()
            opt.step()


def init_lora(hp, sizes, device, case_id):
    rng = torch.Generator(device=device).manual_seed(seed("LoRA", case_id))
    return [torch.empty(hp.rank, size, device=device).uniform_(-size**-.5, size**-.5, generator=rng)
            for size in sizes]


def lora_dropout(x, hp, rng):
    """Share one inverted dropout mask across candidate layers, redrawn every step."""
    mask = torch.rand(x.shape[-2:], device=x.device, generator=rng) >= hp.dropout
    return x * mask / (1 - hp.dropout)


def direct(model, tok, req, editor, names, hp):
    weights = [model.get_parameter(n) for n in names]
    lora = editor == "LoRA"
    batch = training_batch(model, tok, req)
    with ExitStack() as stack:
        if lora:
            rng = torch.Generator(device=device_of(model)).manual_seed(seed("dropout", req.id))
            a = init_lora(hp, [w.size(1) for w in weights], device_of(model), req.id)
            b = [w.new_zeros((w.size(0), hp.rank), dtype=torch.float32) for w in weights]
            for name, left, right in zip(names, b, a, strict=True):
                def adapt(module, args, output, left=left, right=right):
                    x = lora_dropout(args[0].float(), hp, rng)
                    shift = F.linear(F.linear(x, right), left) * (hp.alpha / hp.rank)
                    return output + shift.to(output)
                stack.enter_context(module_hook(model.get_submodule(name.removesuffix(".weight")), adapt))
            params = a + b
        else:
            params = weights
        stack.enter_context(trainable(params))
        opt = torch.optim.Adam(params, lr=hp.lora_lr if lora else hp.ft_lr)
        for _ in range(hp.lora_steps if lora else hp.ft_steps):
            opt.zero_grad(set_to_none=True)
            loss = rewrite_nll(model(**batch.inputs).logits, batch.rewriting)
            if not lora and loss.item() < hp.ft_stop:
                break
            loss.backward()
            opt.step()
    if lora:
        with torch.no_grad():
            for w, left, right in zip(weights, b, a, strict=True):
                w.copy_(w.float().addmm(left, right, alpha=hp.alpha / hp.rank))


@contextmanager
def edit(model, tok, req, editor, anchor, hp, *, factors=None, contexts=None, preservation=None):
    layers = hp.layers(editor, anchor, get_num_layers(model))
    prefix = get_layer_name(model, anchor)
    if editor == "UnKE":
        names = [f"{prefix}.{n}" for n, _ in get_layer_module(model, anchor).named_parameters()]
    elif editor == "LoRA":
        names = [f"{prefix}.{m}.weight" for m in hp.modules]
    else:
        names = [get_mlp_down_proj_name(model, i) + ".weight" for i in layers]
    # A subject-last residual can be disconnected from the loss at the last layer.
    # Keep genuine zero edits in the denominator.
    with WeightGuard(model, names, allow_zero=True, device_snapshot=True) as guard:
        with torch.enable_grad(), freeze_model(model):
            if editor == "MEMIT":
                memit(model, tok, req, layers, hp, factors, contexts)
            elif editor == "UnKE":
                unke(model, tok, req, anchor, hp, preservation)
            else:
                direct(model, tok, req, editor, names, hp)
        guard.measure()
        yield guard
    if not guard.weight_restored:
        raise AssertionError("WeightGuard failed")
