"""Independent Step 6 Part 2 edits at W0. All layer numbers are zero-based."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from ..assets import read_json
from ..empirical.config import MMLU_CAL_PATH, PHASE7_MODELS
from ..method_v9.trajectory import down
from ..model_utils import (device_of, encode_completion, freeze_model, get_layer_module,
                           get_mlp_down_proj_name, get_num_layers, hidden,
                           module_hook, tokenize)
from ..phase4_utils import atomic_write, file_sha, fingerprint, lock, save
from ..weight_guard import WeightGuard
from . import r8_editors as shared

EDITORS = ("KN", "PMET", "NSE")
GLOBAL = "global"
CAL_SHA256 = "a7a890cdb88abc82075f429f31826034a4580aed99c1fc2406cab477167f6010"
JITTER_RATIO = 1e-5


@dataclass(frozen=True)
class Config:
    modules: tuple[str, str]  # attention output, MLP output
    start: int
    width: int
    v_num_grad_steps: int = 25
    v_lr: float = .5
    clamp_norm_factor: float = .75
    v_weight_decay: float = .5
    kl_factor: float = .0625
    v_stop_loss: float = .05
    mom2: float = 15000.
    mass: float = 1.
    alpha: float = 2.5
    upper_bound: float = 50.
    max_iterations: int = 3
    steps: int = 20
    threshold: float = .2

    def layers(self, anchor, depth):
        if type(anchor) is not int or not 0 <= anchor <= depth - self.width:
            raise ValueError(f"Illegal anchor {anchor} at depth {depth}")
        return tuple(range(anchor, anchor + self.width))

    def gate(self, residual):
        norm = residual.norm(dim=-1)
        return (norm > self.alpha) & (norm < self.upper_bound)


def config(tag, editor):
    if tag not in PHASE7_MODELS or editor not in EDITORS:
        raise ValueError((tag, editor))
    gpt = tag == "gpt-j-6b"
    modules = ("attn.out_proj", "mlp.fc_out") if gpt else ("self_attn.o_proj", "mlp.down_proj")
    if editor == "KN":
        return Config(modules, 0, 1, threshold=.1 if gpt else .2)
    if editor == "PMET":
        return (Config(modules, 3, 6, v_num_grad_steps=30, v_lr=.2, kl_factor=1.) if gpt else
                Config(modules, 4, 5, clamp_norm_factor=1.))
    return (Config(modules, 3, 6, mass=.8, alpha=15., upper_bound=100.) if gpt else
            Config(modules, 4, 5, v_lr=.1))


@dataclass
class Moment:
    factor: torch.Tensor
    covariance: torch.Tensor | None = None  # needed only for a proper subset of columns

    @classmethod
    def build(cls, raw, keep):
        c = raw.to(torch.float64, copy=True)
        scale = c.diagonal().mean().item()
        if not scale > 0:
            raise ValueError("Degenerate second moment")
        prev = 0.0
        for ratio in (JITTER_RATIO, 1e-4, 1e-3, 1e-2):
            c.diagonal().add_((ratio - prev) * scale)
            prev = ratio
            factor, info = torch.linalg.cholesky_ex(c)
            if int(info) == 0:
                return cls(factor.cpu(), c.cpu() if keep else None)
        raise torch.linalg.LinAlgError("Failed to Cholesky-factor second moment even at 1e-2 jitter")


@torch.no_grad()
def build_cov(model, tok, tag, identity, root, *, corpus=MMLU_CAL_PATH, chunk_layers=12):
    """Cache losslessly packed FP32 lower triangles. Keep factors off the IG device."""
    directory = Path(root) / tag
    path = directory / "metadata.json"
    depth = get_num_layers(model)
    opts = dict(version=1, model=tag, checkpoint=identity, depth=depth, dtype=str(model.dtype),
                corpus_sha256=file_sha(corpus), jitter_ratio=JITTER_RATIO, batch_size=16, max_length=256)
    if corpus == MMLU_CAL_PATH and opts["corpus_sha256"] != CAL_SHA256:
        raise ValueError("Phase 7 calibration corpus mismatch")
    prompts = [r["question"] + " " + " ".join(r["choices"]) for r in read_json(corpus)]
    device = device_of(model)
    moments = {}
    with lock(directory / ".builder.lock"):
        meta = read_json(path) if path.exists() else dict(**opts, layers={})
        if any(meta.get(k) != v for k, v in opts.items()):
            raise ValueError("Incompatible scaled covariance cache")
        missing = []
        for layer in range(depth):
            entry = meta["layers"].get(str(layer))
            if entry is None:
                missing.append(layer)
                continue
            file = directory / f"layer_{layer}.pt"
            if file_sha(file) != entry["sha256"]:
                raise ValueError(f"Damaged covariance {file}")
            packed = torch.load(file, weights_only=True, map_location=device)
            n = down(model, layer).in_features
            rows, cols = torch.tril_indices(n, n, device=device)
            raw = packed.new_empty(n, n)
            raw[rows, cols] = raw[cols, rows] = packed
            moments[layer] = Moment.build(raw, tag == "gpt-j-6b")
            del raw, packed, rows, cols
        for start in range(0, len(missing), chunk_layers):
            sums = {}
            count = 0
            with ExitStack() as hooks:
                for layer in missing[start:start+chunk_layers]:
                    site = down(model, layer)
                    n = site.in_features
                    sums[layer] = torch.zeros(n, n, dtype=torch.float64, device=device)

                    def collect(module, args, layer=layer):
                        x = args[0][mask].double()
                        sums[layer].addmm_(x.T, x)

                    hooks.enter_context(module_hook(site, collect, pre=True))
                for j in range(0, len(prompts), 16):
                    batch = tokenize(tok, model, prompts[j:j+16], padding=True,
                                     padding_side="right", max_length=256)
                    mask = batch.attention_mask.bool()
                    count += int(mask.sum())
                    model.base_model(**batch, use_cache=False)
            for layer in list(sums):
                raw = sums.pop(layer).div_(count).float()
                moments[layer] = Moment.build(raw, tag == "gpt-j-6b")
                file = directory / f"layer_{layer}.pt"
                packed = raw[tuple(torch.tril_indices(*raw.shape, device=device))].cpu()
                atomic_write(file, lambda stream: torch.save(packed, stream))
                meta["layers"][str(layer)] = dict(sha256=file_sha(file), num_real_tokens=count,
                                                  jitter=JITTER_RATIO * raw.diagonal().double().mean().item())
                save(path, meta)
                print(tag, "scaled covariance", layer, flush=True)
                del raw, packed
    return [moments[i] for i in range(depth)], fingerprint(meta)


def nse_mask(key, mass):
    if mass == 1:
        return torch.ones_like(key, dtype=torch.bool)
    values, indices = key.abs().sort(descending=True)
    return torch.zeros_like(key, dtype=torch.bool).scatter_(0, indices, values.cumsum(0) <= mass * values.sum())


def selected_dual(moment, key, hp):
    """Return column indices (None for the whole matrix), selected entries and q."""
    if hp.mass == 1:
        return None, *full_dual(moment.factor.to(key.device), key, hp.mom2)
    idx = nse_mask(key, hp.mass).nonzero().flatten()
    if not idx.numel():
        return idx, key[idx], key.new_zeros(())
    c = moment.covariance.to(key.device).index_select(0, idx).index_select(1, idx)
    return idx, *full_dual(torch.linalg.cholesky(c), key[idx], hp.mom2)


def dual(moment, key, hp):
    """Return the zero-extended dual and q = k_M' C_MM^-1 k_M."""
    idx, d, q = selected_dual(moment, key, hp)
    if idx is not None:
        d = torch.zeros_like(key).index_copy_(0, idx, d)
    return d, q


def full_dual(factor, key, mom2):
    k = key.to(factor)
    v = torch.cholesky_solve(k[:, None], factor).flatten()
    q = k.dot(v)
    return (v / (mom2 + q)).to(key), q


@torch.enable_grad()
def kn_ig(model, tok, req, hp):
    """EasyEdit IG. Each (layer, alpha) row replaces exactly one preactivation."""
    inputs = tokenize(tok, model, req.prompt)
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
                out[start:start+hp.steps, -1] = path[layer].to(h)
                return out
            hooks.enter_context(module_hook(site, patch))
        last = inputs.input_ids[:, -1:].expand(depth * hp.steps, -1)
        logits = model(input_ids=last, past_key_values=cache, use_cache=True).logits[:, -1].float()
        grad, = torch.autograd.grad(logits.softmax(-1)[:, original].sum(), path)
    attr = base * grad.mean(1)
    if not torch.isfinite(attr).all():
        raise FloatingPointError("Nonfinite attribution")
    return attr, original.item()


def kn_plan(model, tok, req, hp):
    attr, original = kn_ig(model, tok, req, hp)
    maxima = attr.amax(1)
    local = attr > hp.threshold * maxima[:, None]
    multi = attr > hp.threshold * maxima.max()
    return dict(original_token=original, top=maxima.argmax().item(), maxima=maxima.tolist(),
                local=[row.nonzero().flatten().tolist() for row in local],
                multi=[row.nonzero().flatten().tolist() for row in multi])


@torch.no_grad()
def kn_vector(model, tok, req, plan):
    ids, start = encode_completion(tok, model, req.prompt, req.target)
    if ids.shape[1] != start + 1:
        raise ValueError("Step 6 KN requires a single continuation token")
    embedding = model.get_input_embeddings().weight
    return embedding[ids[0, start]].float() - 2 * embedding[plan["original_token"]].float()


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
            active &= ~((loss < hp.v_stop_loss) | (solved & (kl_loss <= .01)))
            scale = torch.where(solved, .1, 1.)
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
            lp = logits[i, start-1:ids.size(1)-1].float().log_softmax(-1)
            nll.append(-lp.gather(1, ids[0, start:, None]).mean())
            best.append(lp.amax(-1).mean())
        return torch.stack(nll)[None], torch.stack(best)[None], kl

    result = joint_adam(hp, delta, norms, objective)
    return torch.stack([initial[0], initial[1]]) + result[0]


def share(residual, remaining, editor):
    return residual / (remaining ** .5 if editor == "PMET" else remaining)


def write_window(model, tok, req, layers, hp, moments, contexts, editor):
    batch = shared.training_batch(model, tok, req, contexts)
    end = layers[-1]
    nse = editor == "NSE"
    if nse:
        target = shared.optimize_delta(model, end, batch, hp)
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

                def key(module, args):
                    values["k"] = shared.pooled(args[0][rows, batch.positions[:-1]].float())

                def current(module, args, h):
                    values["h"] = hidden(h)[0, batch.positions[0]].float()

                with module_hook(site, key, pre=True), module_hook(output, current):
                    model.base_model(**inputs, use_cache=False)
                residual = target - values["h"]
                if nse and layer == layers[0] and not hp.gate(residual):
                    return
                idx, d, _ = selected_dual(moments[layer], values["k"], hp)
                value = share(residual, end - layer + 1, editor)
                w = site.weight
                if idx is None:
                    w.copy_(w.float().addr(value, d))
                else:
                    w.index_copy_(1, idx, w.index_select(1, idx).float().addr(value, d).to(w))


@contextmanager
def edit(model, tok, req, editor, anchor, hp, *, moments=None, contexts=None, plan=None):
    if editor not in EDITORS or (anchor == GLOBAL and editor != "KN"):
        raise ValueError((editor, anchor))
    if editor == "KN" and plan is None:
        plan = kn_plan(model, tok, req, hp)
    layers = edit_layers(hp, anchor, get_num_layers(model), plan)
    names = [get_mlp_down_proj_name(model, i) + ".weight" for i in layers or (0,)]
    with WeightGuard(model, names, allow_zero=True, device_snapshot=True) as guard:
        with torch.enable_grad(), freeze_model(model):
            if editor == "KN":
                v = kn_vector(model, tok, req, plan)
                selection = plan["multi" if anchor == GLOBAL else "local"]
                with torch.no_grad():
                    for i in layers:
                        w = down(model, i).weight
                        cols = selection[i]
                        w[:, cols] = (w[:, cols].float() + v[:, None]).to(w)
            else:
                write_window(model, tok, req, layers, hp, moments, contexts, editor)
        guard.measure()
        yield guard
    if not guard.weight_restored:
        raise AssertionError("WeightGuard failed")
