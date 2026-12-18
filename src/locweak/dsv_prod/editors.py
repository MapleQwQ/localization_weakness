"""Single-request writes. Every comparator uses the same guarded editor at its chosen anchor."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from unicodedata import normalize

import torch
from torch.nn import functional as F

from ..editors.rome_editor import rewrite_batch, rewrite_nll
from ..model_utils import (
    device_of,
    encode_completion,
    freeze_model,
    get_layer_module,
    get_layer_name,
    get_mlp_down_proj_name,
    get_num_layers,
    hidden,
    module_hook,
    replace_hidden,
    tokenize,
)
from ..weight_guard import WeightGuard
from .core import locate_subject_last
from .covariance import selected_dual
from .dynamics import down

EDITORS = ("FT", "LoRA", "MEMIT", "PMET", "NSE", "UnKE-k10", "KN")
GLOBAL = "global"


@dataclass(frozen=True)
class Config:
    modules: tuple[str, str]
    start: int
    width: int = 1
    ft_steps: int = 25
    ft_lr: float = 5e-4
    ft_stop: float = 0.01
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.1
    lora_lr: float = 5e-4
    lora_steps: int = 25
    fit_steps: int = 50
    fit_lr: float = 2e-4
    local_steps: int = 10
    v_num_grad_steps: int = 25
    v_lr: float = 0.5
    clamp_norm_factor: float = 0.75
    v_weight_decay: float = 0.5
    kl_factor: float = 0.0625
    v_stop_loss: float = 0.05
    mom2: float = 15000.0
    mass: float = 1.0
    lower_bound: float = 2.5
    upper_bound: float = 50.0
    max_iterations: int = 3
    steps: int = 20
    threshold: float = 0.2

    def layers(self, anchor, depth):
        if type(anchor) is not int or not 0 <= anchor <= depth - self.width:
            raise ValueError(f"Illegal anchor {anchor} at depth {depth}")
        return tuple(range(anchor, anchor + self.width))

    def gate(self, residual):
        norm = residual.norm(dim=-1)
        return (norm > self.lower_bound) & (norm < self.upper_bound)


def config(tag, editor):
    depth = {"gpt-j-6b": 28, "llama3.1": 32, "qwen3-8B": 36}[tag]
    gpt = tag == "gpt-j-6b"
    modules = ("attn.out_proj", "mlp.fc_out") if gpt else ("self_attn.o_proj", "mlp.down_proj")
    window = Config(modules, 3, 6) if gpt else Config(modules, 4, 5)
    if editor == "FT":
        return Config(modules, 27 if depth == 36 else 21)
    if editor == "LoRA":
        return Config(
            ("mlp.fc_in", "mlp.fc_out") if gpt else ("self_attn.q_proj", "self_attn.v_proj"), depth // 2
        )
    if editor == "UnKE-k10":
        return Config(
            modules, 7, clamp_norm_factor=4.0, v_weight_decay=0.001, kl_factor=0.0, v_stop_loss=-1.0
        )
    if editor == "KN":
        return Config(modules, 0, threshold=0.1 if gpt else 0.2)
    if editor == "MEMIT":
        return window if gpt else replace(window, clamp_norm_factor=4.0, v_weight_decay=0.001)
    if editor == "PMET":
        return (
            replace(window, v_num_grad_steps=30, v_lr=0.2, kl_factor=1.0)
            if gpt
            else replace(window, clamp_norm_factor=1.0)
        )
    if editor == "NSE":
        return (
            replace(window, mass=0.8, lower_bound=15.0, upper_bound=100.0)
            if gpt
            else replace(window, v_lr=0.1)
        )
    raise ValueError(editor)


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
        positions = [locate_subject_last(tok, q, req.subject) for q in (*prompts, kl)]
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
                    loss = loss + hp.kl_factor * F.kl_div(
                        reference, logp, log_target=True, reduction="batchmean"
                    )
            if step == hp.v_num_grad_steps - 1 or loss.item() < hp.v_stop_loss:
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.mul_((hp.clamp_norm_factor * norm / delta.norm().clamp_min(1e-12)).clamp_max(1))
    return initial + delta.detach()


def pooled(keys):
    if keys.size(-2) == 1:
        return keys[..., 0, :]
    return (keys[..., 0, :] + keys[..., 1:, :].mean(-2)) / 2


@torch.no_grad()
def block_data(model, tok, texts, layers, *, batch=None):
    """Keep native masks, rotary embeddings and other architecture-specific arguments."""
    if batch is None:
        batch = tokenize(tok, model, list(texts), padding=True, padding_side="right")
    saved = {}

    def capture(layer, module, args, kwargs, output):
        saved[layer] = (args, kwargs, hidden(output).detach().clone())

    with ExitStack() as stack:
        for layer in layers:
            block = get_layer_module(model, layer)
            hook = block.register_forward_hook(lambda *a, i=layer: capture(i, *a), with_kwargs=True)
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
    fit_block(get_layer_module(model, layer), (args, kwargs, y), preservation[layer], hp, hp.fit_steps)


def fit_block(block, edit, preservation, hp, steps):
    args, kwargs, y = edit
    bg_args, bg_kwargs, bg = preservation
    groups = {True: [], False: []}
    for name, p in block.named_parameters():
        groups["norm" in name or name.startswith("ln_")].append(p)
    with trainable(block.parameters()):
        opt = torch.optim.AdamW(
            [{"params": p, "weight_decay": 0.0 if norm else 0.01} for norm, p in groups.items()], lr=hp.fit_lr
        )
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            keep = hidden(block(*bg_args, **bg_kwargs))
            edit = hidden(block(*args, **kwargs))
            loss = F.mse_loss(keep.float(), bg.float()) + F.mse_loss(edit.float(), y.float())
            loss.backward()
            opt.step()


def init_lora(hp, sizes, device, case_id):
    rng = torch.Generator(device=device).manual_seed(seed("LoRA", case_id))
    return [
        torch.empty(hp.rank, size, device=device).uniform_(-(size**-0.5), size**-0.5, generator=rng)
        for size in sizes
    ]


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
            if loss.item() < hp.ft_stop:
                break
            loss.backward()
            opt.step()
    if lora:
        with torch.no_grad():
            for w, left, right in zip(weights, b, a, strict=True):
                w.copy_(w.float().addmm(left, right, alpha=hp.alpha / hp.rank))


@torch.enable_grad()
def kn_ig(model, tok, prompt, hp):
    """EasyEdit IG. Each (layer, alpha) row replaces exactly one preactivation."""
    inputs = tokenize(tok, model, prompt)
    depth = get_num_layers(model)
    name = "mlp.fc_in" if hp.modules[1] == "mlp.fc_out" else "mlp.gate_proj"
    sites = [get_layer_module(model, i).get_submodule(name) for i in range(depth)]
    base = []
    with freeze_model(model), ExitStack() as hooks:
        for site in sites:
            hooks.enter_context(module_hook(site, lambda m, a, h: base.append(h[0, -1].float().clone())))
        baseline = model.base_model(**inputs, use_cache=True)
        original = model.lm_head(baseline.last_hidden_state[:, -1])[0].argmax()
    # No prompt-last intervention can change the strict causal prefix.
    cache = baseline.past_key_values
    cache.crop(-1)
    cache.batch_repeat_interleave(depth * hp.steps)
    base = torch.stack(base)
    scales = torch.linspace(0, 1, hp.steps, device=base.device)
    path = (base[:, None] * scales[None, :, None]).requires_grad_()
    with freeze_model(model), ExitStack() as hooks:
        for layer, site in enumerate(sites):

            def patch(module, args, h, layer=layer):
                out = h.clone()
                start = layer * hp.steps
                out[start : start + hp.steps, -1] = path[layer].to(h)
                return out

            hooks.enter_context(module_hook(site, patch))
        last = inputs.input_ids[:, -1:].expand(depth * hp.steps, -1)
        logits = model(input_ids=last, past_key_values=cache, use_cache=True).logits[:, -1].float()
        (grad,) = torch.autograd.grad(logits.softmax(-1)[:, original].sum(), path)
    attr = base * grad.mean(1)
    if not torch.isfinite(attr).all():
        raise FloatingPointError("Nonfinite attribution")
    return attr, original.item()


def kn_plan(model, tok, req, hp):
    """Mean prompt-last IG along W0 greedy prefixes (knowledge_neurons.py:506-638)."""
    ids, start = encode_completion(tok, model, req.prompt, req.target)
    prompt, scores, originals = req.prompt, [], []
    for _ in range(ids.size(1) - start):
        attr, original = kn_ig(model, tok, prompt, hp)
        scores.append(attr)
        originals.append(original)
        prompt += tok.decode([original])
    attr = torch.stack(scores).mean(0)
    maxima = attr.amax(1)
    local = attr > hp.threshold * maxima[:, None]
    multi = attr > hp.threshold * maxima.max()
    return {
        "original_token": originals[0],
        "original_tokens": originals,
        "top": maxima.argmax().item(),
        "maxima": maxima.tolist(),
        "local": [row.nonzero().flatten().tolist() for row in local],
        "multi": [row.nonzero().flatten().tolist() for row in multi],
    }


@torch.no_grad()
def kn_vector(model, tok, req, plan):
    """EasyEdit knowledge_neurons.py:924-939 delegates to the weight edit.
    Lines 147-196 trace greedy tokens, 823-831 index embeddings, 874-883
    subtract each original and add each target for multi-token columns.
    A scalar original is doubled. The target is always a list. Use the
    repository continuation boundary to exclude prompt and BOS tokens.
    """
    ids, start = encode_completion(tok, model, req.prompt, req.target)
    embedding = model.get_input_embeddings().weight
    new = embedding[ids[0, start:]].float().sum(0)
    originals = plan["original_tokens"]
    if len(originals) != ids.size(1) - start:
        raise ValueError("Stale KN plan")
    old = embedding[originals].float().sum(0)
    return new - (2 * old if len(originals) == 1 else old)


def edit_layers(hp, anchor, depth, plan=None):
    if anchor == GLOBAL and plan is not None:
        return tuple(i for i, indices in enumerate(plan["multi"]) if indices)
    return hp.layers(anchor, depth)


@torch.enable_grad()
def joint_adam(hp, delta, norms, objective):
    """Joint PMET optimizer for one real edit or a batch of independent forecasts.

    delta has shape [layers, 2, hidden]. objective returns per-prompt token means
    (target NLL and best-token log probability) and the KL divergence per layer.
    """
    opt = torch.optim.Adam([delta], lr=hp.v_lr)
    active = torch.ones(len(delta), device=delta.device, dtype=torch.bool)
    scale = delta.new_ones(len(delta))
    for step in range(hp.v_num_grad_steps):
        opt.zero_grad(set_to_none=True)
        nll, best, kl = objective(delta, step)
        penalty = (delta.norm(dim=-1) / norms.square()).sum(1)
        kl_loss = hp.kl_factor * kl
        loss = scale * nll.mean(1) + kl_loss + hp.v_weight_decay * penalty
        with torch.no_grad():
            solved = best.exp().mean(1) == (-nll).exp().mean(1)
            active &= ~((loss < hp.v_stop_loss) | (solved & (kl_loss <= 0.01)))
            scale = torch.where(solved, 0.1, 1.0)
        if step == hp.v_num_grad_steps - 1 or not active.any():
            break
        loss.sum().backward()
        with torch.no_grad():
            before = delta.clone()
            opt.step()
            cap = hp.clamp_norm_factor * norms / delta.norm(dim=-1).clamp_min(1e-12)
            delta.mul_(cap.clamp_max(1)[..., None])
            delta.copy_(torch.where(active[:, None, None], delta, before))
    return delta.detach()


def pmet_targets(model, layer, batch, hp):
    """Compute both targets at the window end. Only the MLP target is written."""
    device = device_of(model)
    delta = torch.zeros(1, 2, model.config.hidden_size, device=device, requires_grad=True)
    norms = delta.new_empty(1, 2)
    rows = torch.arange(len(batch.positions), device=device)
    initial = {}
    reference = None

    def objective(z, step):
        nonlocal reference
        with ExitStack() as hooks:
            for j, name in enumerate(hp.modules):

                def inject(module, args, h, j=j):
                    if j not in initial:
                        initial[j] = h[0, batch.positions[0]].detach().float().clone()
                        norms[0, j] = initial[j].norm().clamp_min(1e-12)
                    out = h.clone()
                    out[rows, batch.positions] += z[0, j].to(h)
                    return out

                hooks.enter_context(module_hook(get_layer_module(model, layer).get_submodule(name), inject))
            logits = model(**batch.inputs).logits
        logp = logits[-1, batch.positions[-1]].float().log_softmax(-1)
        if step == 0:
            reference = logp.detach()
            kl = logp.new_zeros(1)
        else:
            kl = torch.nn.functional.kl_div(reference, logp, log_target=True, reduction="sum")[None]
        nll, best = [], []
        for i, (ids, start) in enumerate(batch.rewriting):
            lp = logits[i, start - 1 : ids.size(1) - 1].float().log_softmax(-1)
            nll.append(-lp.gather(1, ids[0, start:, None]).mean())
            best.append(lp.amax(-1).mean())
        return torch.stack(nll)[None], torch.stack(best)[None], kl

    result = joint_adam(hp, delta, norms, objective)
    return torch.stack([initial[0], initial[1]]) + result[0]


def share(residual, remaining, editor):
    return residual / (remaining**0.5 if editor == "PMET" else remaining)


def write_window(model, tok, req, layers, hp, moments, contexts, editor, timing=None):
    batch = training_batch(model, tok, req, contexts)
    end = layers[-1]
    nse = editor == "NSE"
    if editor != "PMET":
        target = optimize_delta(model, end, batch, hp)
        output = get_layer_module(model, end)
    else:
        target = pmet_targets(model, end, batch, hp)[1]
        output = down(model, end)
    inputs = tokenize(tok, model, batch.prompts, padding=True, padding_side="right")
    rows = torch.arange(len(batch.prompts), device=target.device)
    with torch.no_grad():
        for _ in range(hp.max_iterations - 1 if nse else 1):
            for layer in layers:
                values = {}
                site = down(model, layer)

                def key(module, args, values=values):
                    values["k"] = pooled(args[0][rows, batch.positions[:-1]].float())

                def current(module, args, h, values=values):
                    values["h"] = hidden(h)[0, batch.positions[0]].float()

                with module_hook(site, key, pre=True), module_hook(output, current):
                    model.base_model(**inputs, use_cache=False)
                residual = target - values["h"]
                if nse and layer == layers[0] and not hp.gate(residual):
                    return
                idx, d, _ = selected_dual(moments[layer], values["k"], hp, timing)
                value = share(residual, end - layer + 1, editor)
                w = site.weight
                if idx is None:
                    w.copy_(w.float().addr(value, d))
                else:
                    w.index_copy_(1, idx, w.index_select(1, idx).float().addr(value, d).to(w))


@contextmanager
def edit(
    model,
    tok,
    req,
    editor,
    anchor,
    hp,
    *,
    moments=None,
    contexts=None,
    plan=None,
    preservation=None,
    timing=None,
):
    if editor not in EDITORS or (anchor == GLOBAL and editor != "KN"):
        raise ValueError((editor, anchor))
    if editor == "KN" and plan is None:
        plan = kn_plan(model, tok, req, hp)
    layers = edit_layers(hp, anchor, get_num_layers(model), plan)
    prefix = get_layer_name(model, layers[0]) if layers else None
    if editor == "UnKE-k10":
        names = [f"{prefix}.{n}" for n, _ in get_layer_module(model, anchor).named_parameters()]
    elif editor == "LoRA":
        names = [f"{prefix}.{m}.weight" for m in hp.modules]
    else:
        names = [get_mlp_down_proj_name(model, i) + ".weight" for i in layers or (0,)]
    with WeightGuard(model, names, allow_zero=True, device_snapshot=True) as guard:
        with torch.enable_grad(), freeze_model(model):
            if editor in ("FT", "LoRA"):
                direct(model, tok, req, editor, names, hp)
            elif editor == "UnKE-k10":
                unke(model, tok, req, anchor, hp, preservation)
            elif editor == "KN":
                v = kn_vector(model, tok, req, plan)
                selection = plan["multi" if anchor == GLOBAL else "local"]
                with torch.no_grad():
                    for i in layers:
                        w = down(model, i).weight
                        cols = selection[i]
                        w[:, cols] = (w[:, cols].float() + v[:, None]).to(w)
            else:
                write_window(model, tok, req, layers, hp, moments, contexts, editor, timing)
        guard.measure()
        yield guard
    if not guard.weight_restored:
        raise AssertionError("WeightGuard failed")
