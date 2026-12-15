"""Official layer-outer scans and blind baseline localizations."""

from dataclasses import asdict, replace
from time import monotonic, sleep
from types import SimpleNamespace

import torch

from ..assets import read_json
from ..empirical.config import DATA_DIR, PHASE7_MODELS, load_model_bf16, rome_config_for
from ..empirical.fast_eval import PreparedMMLUPanel, compute_target_nll, reference_cache
from ..empirical.journal import journal
from ..empirical.runner import _cov, _editor, _endpoint
from ..locators.fidal_loc import FiDALLocator
from ..locators.rome_ct import ROMECTLocator
from ..locators.wilke import WilKELocator
from ..method_v8.data import check
from ..model_utils import measure_cost
from ..phase4_utils import file_sha
from ..types import LocalizationResult
from . import protocol as p


def wait_for_gpu(min_free_gib=35.0, timeout_s=60):
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose one GPU per worker")
    deadline = monotonic() + timeout_s
    poked = False
    while torch.cuda.mem_get_info(0)[0] < min_free_gib * 2**30:
        if timeout_s > 0 and not poked:
            try:
                _ = torch.empty(1, device="cuda:0")
                del _
            except RuntimeError:
                pass
            poked = True
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for GPU memory")
        sleep(min(2, remaining))
    if poked:
        sleep(1)


def load(tag):
    wait_for_gpu()
    torch.manual_seed(p.SEED)
    model, tok, meta = load_model_bf16(tag, device_map={"": 0})
    if meta != read_json(DATA_DIR / "split_audit.json")["base_models"][tag]:
        raise ValueError("Loaded checkpoint differs from screening checkpoint")
    return model, tok, meta


def factor_files(tag, name, meta, layers):
    directory, cov = _cov(tag)
    if meta["checkpoint_identity"] != cov["checkpoint_identity"]:
        raise ValueError("Covariance checkpoint mismatch")
    paths = []
    for layer in layers:
        filename = f"layer_{layer}.pt" if name == "rome" else f"null_u_layer_{layer}.pt"
        path = directory / filename
        if file_sha(path) != cov["layers"][str(layer)]["sha256"][filename]:
            raise ValueError(f"Covariance checksum mismatch for {filename}")
        paths.append(path)
    return paths


def check_kr(row, tag):
    base, retained = row["n_mmlu_base_correct"], row["n_mmlu_retained"]
    if (
        base != p.DENOM[tag]
        or type(retained) is not int
        or not 0 <= retained <= base
        or row["kr"] != retained / base
        or row["weight_restored"] is not True
    ):
        raise ValueError("Invalid retention counts or weight restoration")


def scan(tag, editor_name, shard_idx=0, num_shards=1):
    lock = p.checked_lock()
    rows, _ = p.load_holdout_panel()
    model, tok, meta = load(tag)
    editor = _editor(tag, editor_name, None, None)
    layers = range(PHASE7_MODELS[tag].depth)
    desc = dict(
        lock=lock,
        split=p.SPLIT,
        model=meta,
        editor=editor_name,
        batch_size=64,
        hyperparameters=editor.config(model, LocalizationResult("scan", (0,))),
    )
    with journal(
        p.OUT / "scans",
        f"{tag}_{editor_name}",
        desc,
        ("case_id", "layer"),
        shard=shard_idx,
        shards=num_shards,
    ) as (seen, append):
        work = []
        for row in rows[shard_idx::num_shards]:
            pending = [i for i in layers if (row["id"], i) not in seen]
            if pending:
                work.append((row, pending))
        if not work:
            return
        execute_scan(tag, editor_name, model, tok, meta, editor, work, append)


def execute_scan(tag, editor_name, model, tok, meta, editor, work, append):
    active_layers = {layer for _, pending in work for layer in pending}
    factor_files(tag, editor_name, meta, sorted(active_layers))
    bank = reference_cache(model, tok)
    panel = PreparedMMLUPanel(model, tok, batch_size=64)
    expected = (1.0, p.DENOM[tag], p.DENOM[tag])
    if panel.evaluate_kr(model) != expected:
        raise ValueError("Base MMLU fixed point mismatch")
    prepared = []
    for row, pending in work:
        req = p.request_from(row)
        before = compute_target_nll(model, tok, req.prompt, req.target)
        cache = editor.w0_cache(model, tok, req, pending)
        req = replace(req, metadata={**req.metadata, f"_w0_{editor_name}_cache": cache})
        prepared.append(
            (req, row["base_correct_loc_indices"][tag], before, set(pending))
        )
    for layer in sorted(active_layers):
        panel.prepare_layer(model, layer)
        w0 = panel.evaluate_kr(model, edited_layer=layer)
        if w0 != expected:
            raise ValueError(f"Layer {layer} base MMLU fixed point mismatch")
        for req, neighbors, before, pending in prepared:
            if layer in pending:
                values = _endpoint(
                    model,
                    tok,
                    req,
                    neighbors,
                    editor,
                    layer,
                    before,
                    bank,
                    panel,
                    probe_steps=None,
                    verify_parity=False,
                )
                row = dict(
                    case_id=req.id,
                    layer=layer,
                    w0_kr=w0[0],
                    w0_base_correct=w0[1],
                    w0_retained=w0[2],
                    weight_restored=True,
                    **values,
                )
                check_kr(row, tag)
                append(row)


def baseline(tag, name, meta):
    if name == "ct":
        return ROMECTLocator(samples=10, window=10, seed=42)
    if name == "fidal":
        return FiDALLocator(
            steps=60, lr=1e-4, seed=42, top_k=1, init_std=0.02, formula="eq4"
        )
    if name != "wilke":
        raise ValueError(name)
    ceiling = PHASE7_MODELS[tag].wilke_ceiling
    factor_files(tag, "rome", meta, range(ceiling))
    directory, cov = _cov(tag)
    hp = replace(
        rome_config_for(tag, directory), v_num_grad_steps=20, v_weight_decay=0.5
    )
    if hp.mom2_ridge != cov["ridge"]:
        raise ValueError("WilKE ridge mismatch")
    return WilKELocator(ceiling, hp)


def localize(locator, name, model, tok, request):
    check(request)
    if name == "wilke":
        # Include the W0 cache build in the peak, including allocations released
        # before the nested locator resets CUDA's peak counter.
        with measure_cost(model) as cost:
            cache = locator.rome.w0_cache(
                model, tok, request, range(locator.scanning_ceiling)
            )
            request = SimpleNamespace(
                **asdict(request), metadata={"_w0_rome_cache": cache}
            )
            result = locator.locate(model, tok, request)
        cost.backward_passes = result.cost.backward_passes
        result.cost = cost
    else:
        result = locator.locate(model, tok, request)
    row = dict(
        case_id=request.id,
        layer=result.selected_layers[0],
        scores=result.per_layer_scores,
        metadata=result.metadata,
        cost=asdict(result.cost),
    )
    if name == "wilke" and result.metadata["trial_weights_restored"] is not True:
        raise ValueError("WilKE trial restoration failed")
    if name == "fidal":
        for label, key in (("out@1", "down@1"), ("all@1", "all@1")):
            row[label] = dict(
                layer=result.metadata["eq4_picks"][key],
                module=result.metadata["selected_modules"][key],
            )
        if row["layer"] != row["out@1"]["layer"]:
            raise ValueError("FiDAL output projection mismatch")
    return row


def baselines(tag, shard_idx=0, num_shards=1):
    lock = p.checked_lock()
    _, requests = p.load_holdout_panel()
    model, tok, meta = load(tag)
    for name in ("ct", "wilke", "fidal"):
        desc = dict(lock=lock, split=p.SPLIT, model=meta, locator=name)
        with journal(
            p.OUT / "localizers",
            f"{tag}_{name}",
            desc,
            ("case_id",),
            shard=shard_idx,
            shards=num_shards,
        ) as (seen, append):
            pending = [
                r for r in requests[shard_idx::num_shards] if (r.id,) not in seen
            ]
            if pending:
                locator = baseline(tag, name, meta)
                for req in pending:
                    append(localize(locator, name, model, tok, req))
