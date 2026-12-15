"""Forward-only production of journaled, identity-checked OpRank inputs."""

import json
from contextlib import ExitStack
from time import perf_counter

import torch
from ..assets import read_json
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..empirical.journal import journal, merged
from ..phase4_utils import atomic_write, fingerprint, save
from .data import DATA, OUT, PANELS, guard, panel
from .siblings_v2 import elicit

BANKS = DATA / "iter2"
RESULTS = OUT.parent / "iter2"


def clock():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)
    return perf_counter()


def load(tag):
    # Explicit contiguous placement avoids spilling any decoder blocks to host.
    devices = torch.cuda.device_count()
    placement = None
    if devices > 1:
        gptj = tag == "gpt-j-6b"
        prefix = "transformer" if gptj else "model"
        layers = "h" if gptj else "layers"
        depth = PHASE7_MODELS[tag].depth
        placement = {
            f"{prefix}.{layers}.{i}": i * devices // depth for i in range(depth)
        }
        placement[prefix + (".wte" if gptj else ".embed_tokens")] = 0
        placement[prefix + (".ln_f" if gptj else ".norm")] = devices - 1
        placement["lm_head"] = devices - 1
        if not gptj:
            placement["model.rotary_emb"] = 0
    torch.manual_seed(42)
    return load_model_bf16(tag, device_map=placement)


def identity(meta, split):
    return dict(model=meta, panel=PANELS[split], split=split, seed=42, version=2)


def siblings(tag, split):
    guard(split)
    rows = panel(split)
    model, tok, meta = load(tag)
    stem = f"siblings_{tag}_{split}"
    descriptor = identity(meta, split)
    descriptor["devices"] = [
        torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
    ]
    with journal(BANKS, stem, descriptor, ("case_id",)) as (seen, write):
        for r in rows:
            if (r["id"],) in seen:
                continue
            start = clock()
            record = elicit(model, tok, r["prompt"], r["subject"], r["original_target"])
            write(dict(case_id=r["id"], sibling_gen_s=clock() - start, **record))
    records = {i: row for (i,), row in merged(BANKS, stem, ("case_id",)).items()}
    if set(records) != {r["id"] for r in rows}:
        raise ValueError("Sibling panel mismatch")
    save(BANKS / (stem + ".json"), dict(identity=descriptor, records=records))
    sample = [
        {k: r[k] for k in ("prompt", "subject", "original_target")}
        | {"accepted_siblings": [s["subject"] for s in records[r["id"]]["accepted"]]}
        for r in rows[:15]
    ]
    name = f"blind_sibling_sample_{tag}" + (
        "" if split == "empirical" else "_calibration"
    )
    report = (
        "# Blind sibling sample\n\n```json\n"
        + json.dumps(sample, indent=2, ensure_ascii=False)
        + "\n```\n"
    )
    atomic_write(RESULTS / (name + ".md"), lambda f: f.write(report.encode()))


def preload_factors(editor, layers, pin=True, devices=None):
    from pathlib import Path
    from ..editors.rome_editor import ROMEEditor

    rome = isinstance(editor, ROMEEditor)
    root = Path(
        editor.hparams.proxy_mom2_cache if rome else editor.hparams.cov_cache_dir
    )
    factors = {}
    for layer in layers:
        filename = f"layer_{layer}.pt" if rome else f"null_u_layer_{layer}.pt"
        value = torch.load(root / filename, map_location="cpu", weights_only=True)
        if devices is not None:
            factors[layer] = value.to(devices[layer])
        else:
            factors[layer] = value.pin_memory() if pin else value
    return factors


def old_cache(tag, editor, meta, cases):
    from ..empirical.config import RESULTS_DIR
    from .data import SCAN_SPLIT_SHA

    stem = f"score_{tag}_{editor}_empirical"
    descriptor = read_json(OUT / (stem + ".identity.json"))
    old_bank = read_json(DATA / f"probes_{tag}_empirical.json")
    scan = read_json(RESULTS_DIR / "scans" / f"{tag}_{editor}_empirical.identity.json")
    expected = dict(identity(meta, "empirical"), version=1)
    if (
        old_bank["identity"] != expected
        or descriptor
        != dict(
            expected,
            editor=editor,
            portfolio=read_json(OUT / f"portfolio_{tag}_{editor}.json"),
            bank=fingerprint(old_bank),
        )
        or scan["model"] != meta
        or scan["splits_sha256"] != SCAN_SPLIT_SHA
    ):
        raise ValueError("Cached operator or bank identity mismatch")
    rows = merged(OUT, stem, ("case_id",))
    if set(rows) != {(r.id,) for r in cases}:
        raise ValueError("Cached score panel mismatch")
    return descriptor, rows


class PrefixShapes(torch.overrides.TorchFunctionMode):
    """Match Iteration 1 singleton BF16 GEMM and SDPA shapes for both prefixes.

    The model and hooks run once on a right-padded batch. Only the two
    reference rows need singleton kernel shapes. Siblings stay batched.
    """

    def __init__(self, lengths):
        self.lengths = lengths[:2]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        import torch.nn.functional as F

        kwargs = kwargs or {}
        if func not in (F.linear, F.scaled_dot_product_attention, torch.Tensor.mean):
            return func(*args, **kwargs)
        x = args[0]
        if x.shape[0] == 1 or len(self.lengths) == 1:
            return func(*args, **kwargs)
        if func is torch.Tensor.mean:
            # RMSNorm reduction order can also depend on the number of rows.
            if x.ndim not in (3, 4) or args[1:] != (-1,) or not kwargs.get("keepdim"):
                return func(*args, **kwargs)
            parts = []
            for i, n in enumerate(self.lengths):
                v = func(x[i : i + 1, :n].contiguous(), *args[1:], **kwargs)
                padding = (0, 0) * (v.ndim - 2) + (0, x.shape[1] - n)
                parts.append(F.pad(v, padding))
            if len(x) > len(self.lengths):
                parts.append(func(x[len(self.lengths) :], *args[1:], **kwargs))
            return torch.cat(parts)
        outputs = []
        attention = func is F.scaled_dot_product_attention
        for i, n in enumerate(self.lengths):
            if attention:
                qkv = [v[i : i + 1, :, :n].contiguous() for v in args[:3]]
                local = kwargs.copy()
                mask = local.get("attn_mask")
                if mask is not None:
                    row = min(i, len(mask) - 1)
                    local["attn_mask"] = mask[row : row + 1, :, :n, :n].contiguous()
                result = func(*qkv, *args[3:], **local)
            else:
                result = func(x[i : i + 1, :n], *args[1:], **kwargs)
            outputs.append(F.pad(result, (0, 0, 0, x.shape[-2] - n)))
        if x.shape[0] > len(self.lengths):
            tail = slice(len(self.lengths), None)
            head = [v[tail] for v in args[:3]] if attention else [x[tail]]
            if (
                attention
                and kwargs.get("attn_mask") is not None
                and len(kwargs["attn_mask"]) > 1
            ):
                kwargs = dict(kwargs, attn_mask=kwargs["attn_mask"][tail])
            outputs.append(func(*head, *args[len(head) :], **kwargs))
        return torch.cat(outputs)


def reference_attention(original, lengths):
    """Keep GPT-J eager softmax reductions at the reference key length."""

    def compute(q, k, v, mask=None, head_mask=None):
        pieces = []
        for i, n in enumerate(lengths[:2]):
            local_mask = (
                None
                if mask is None
                else mask[min(i, len(mask) - 1) : min(i, len(mask) - 1) + 1, :, :n, :n]
            )
            out, _ = original(
                q[i : i + 1, :, :n],
                k[i : i + 1, :, :n],
                v[i : i + 1, :, :n],
                local_mask,
                head_mask,
            )
            pieces.append(torch.nn.functional.pad(out, (0, 0, 0, q.shape[-2] - n)))
        if len(q) > 2:
            tail_mask = mask[2:] if mask is not None and len(mask) > 1 else mask
            pieces.append(original(q[2:], k[2:], v[2:], tail_mask, head_mask)[0])
        return torch.cat(pieces), None

    return compute


@torch.inference_mode()
def probe_keys(model, tok, probes, layers):
    from ..model_utils import module_hook, tokenize
    from .operators import down

    inputs = tokenize(
        tok, model, [p["prompt"] for p in probes], padding=True, padding_side="right"
    )
    pos = [p["subject_last_pos"] for p in probes]
    keys = {}
    with ExitStack() as hooks:
        for layer in layers:

            def capture(module, args, layer=layer):
                keys[layer] = args[0][range(len(pos)), pos].float()

            hooks.enter_context(module_hook(down(model, layer), capture, pre=True))
        # With right padding, the causal mask alone protects every real token.
        lengths = inputs.attention_mask.sum(1).tolist()
        if len(lengths) > 1 and model.config.model_type == "gptj":
            from unittest.mock import patch

            for block in model.transformer.h:
                attn = block.attn
                hooks.enter_context(
                    patch.object(
                        attn, "_attn", reference_attention(attn._attn, lengths)
                    )
                )
        with PrefixShapes(lengths):
            model(input_ids=inputs.input_ids, use_cache=False)
    return keys


@torch.inference_mode()
def score(tag, editor):
    import numpy as np
    from ..empirical.config import RESULTS_DIR
    from ..empirical.runner import _editor
    from ..model_utils import subject_tokens
    from ..types import LocalizationResult
    from .data import SelectorInput
    from .operators import down, operators
    from .oprank import pick, scores
    from .probes import PREFIX

    cases = [SelectorInput.strip(r) for r in panel("empirical")]
    model, tok, meta = load(tag)
    bank = read_json(BANKS / f"siblings_{tag}_empirical.json")
    base = identity(meta, "empirical")
    if any(bank["identity"].get(k) != v for k, v in base.items()) or set(
        bank["records"]
    ) != {r.id for r in cases}:
        raise ValueError("Invalid sibling bank")
    old, rows = old_cache(tag, editor, meta, cases)
    pf = old["portfolio"]
    layers = list(range(PHASE7_MODELS[tag].depth))
    if layers != pf["all_layers"]:
        raise ValueError("Incomplete candidate depth")
    other = "alphaedit" if editor == "rome" else "rome"
    editors, factors = {}, {}
    start = clock()
    root = RESULTS_DIR / "cov_cache" / tag
    devices = {l: down(model, l).weight.device for l in layers}
    # Leave room for solver workspaces and model activations.
    for device in set(devices.values()):
        needed = sum(
            (root / filename).stat().st_size
            for l in layers
            if devices[l] == device
            for filename in (f"layer_{l}.pt", f"null_u_layer_{l}.pt")
        )
        if torch.cuda.mem_get_info(device)[0] < needed + 3 * 1024**3:
            devices = None
            break
    for name in (editor, other):
        e = editors[name] = _editor(tag, name, None, None)
        scan = read_json(
            RESULTS_DIR / "scans" / f"{tag}_{name}_empirical.identity.json"
        )
        if fingerprint(
            e.config(model, LocalizationResult("audit", (0,)))
        ) != fingerprint(scan["hyperparameters"]) or scan["cov_sha256"] != fingerprint(
            read_json(RESULTS_DIR / "cov_cache" / tag / "metadata.json")
        ):
            raise ValueError("Frozen editor configuration mismatch")
        factors[name] = preload_factors(e, layers, devices=devices)
    preload_s = clock() - start
    descriptor = dict(
        base,
        editor=editor,
        old=fingerprint(old),
        bank=fingerprint(bank),
        factor_location="gpu" if devices else "pinned_cpu",
        devices=[
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ],
    )
    stem = f"oprank_{tag}_{editor}_empirical"
    with journal(RESULTS, stem, descriptor, ("case_id",)) as (seen, write):
        for r in cases:
            if (r.id,) in seen:
                continue
            record = bank["records"][r.id]
            prefixes = [p for p in rows[r.id,]["probes"] if p["group"] == "pos_prefix"]
            if [(p["prompt"], p["subject"]) for p in prefixes] != [
                (t.format(r.prompt), r.subject) for t in PREFIX
            ]:
                raise ValueError("Frozen positive prefixes mismatch")
            cached = np.array(
                [[p["M4"][str(l)]["coeff_op"] for l in layers] for p in prefixes]
            )
            start = clock()
            op = operators(
                model, tok, r, editors[editor], layers, factors=factors[editor]
            )
            dual_end = clock()
            probes = [
                dict(
                    prompt=p["prompt"],
                    subject=p["subject"],
                    subject_last_pos=subject_tokens(tok, p["prompt"], r.subject)[-1],
                )
                for p in prefixes
            ]
            probes.extend(record["accepted"])
            keys = probe_keys(model, tok, probes, layers)
            coeff = torch.stack(
                [(keys[l] @ op.duals[l]).cpu() for l in layers], dim=1
            ).numpy()
            ranks = scores(coeff[:2], coeff[2:])
            picks = [pick(ranks), pick(ranks, pf["top_mean"]["2"])]
            end = clock()
            error = float(np.max(np.abs(coeff[:2] - cached)))
            if not error < 1e-4:
                raise ValueError(
                    f"{tag}/{editor}/{r.id} prefix disagreement {error:.8g} (limit 1e-4)"
                )
            swapped = operators(
                model, tok, r, editors[other], layers, factors=factors[other]
            )
            cos = torch.stack(
                [
                    torch.cosine_similarity(keys[l], op.means[l][None, :]).cpu()
                    for l in layers
                ],
                1,
            )
            alt = torch.stack([(keys[l] @ swapped.duals[l]).cpu() for l in layers], 1)
            siblings_out = [
                dict(
                    **p,
                    group="neg_sibling",
                    M4={
                        str(l): dict(
                            coeff_op=float(coeff[j, l]),
                            coeff_other_op=float(alt[j, l]),
                            cos_raw=float(cos[j, l]),
                        )
                        for l in layers
                    },
                )
                for j, p in enumerate(record["accepted"], 2)
            ]
            write(
                dict(
                    case_id=r.id,
                    probes=[
                        {k: p[k] for k in ("subject", "prompt", "group", "M4")}
                        for p in prefixes
                    ]
                    + siblings_out,
                    prefix_max_error=error,
                    warm_picks=picks,
                    preload_s=preload_s,
                    sibling_gen_s=record["sibling_gen_s"],
                    operator_dual_s=dual_end - start,
                    probe_forward_s=end - dual_end,
                    total_warm_s=record["sibling_gen_s"] + end - start,
                )
            )
