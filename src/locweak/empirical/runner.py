"""Shared endpoint and locator execution for scans, fixed-step probes and pilots."""

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from ..assets import read_json
from ..editors.rome_editor import ROMEEditor
from ..eval.mmlu_eval import MMLUEvaluator
from ..locators.fidal_loc import FiDALLocator
from ..locators.lga_loc import compute_lga_layer_scores, select_lga_layer
from ..locators.rome_ct import ROMECTLocator
from ..locators.wilke import WilKELocator
from ..model_utils import generate_text
from ..phase4_utils import file_sha, fingerprint, lock, save
from ..types import LocalizationResult
from .alphaedit_editor import SingleLayerAlphaEditEditor
from .config import (
    DATA_DIR,
    MMLU_EVAL_PATH,
    PHASE7_MODELS,
    RESULTS_DIR,
    alphaedit_config_for,
    load_model_bf16,
    rome_config_for,
)
from .fast_eval import (
    PreparedMMLUPanel,
    compute_target_nll,
    evaluate_factual_batched,
    reference_cache,
)
from .journal import journal, merged
from .metrics_v7 import compute_empirical_h
from .splits import load_requests


def _cov(tag):
    directory = RESULTS_DIR / "cov_cache" / tag
    meta = read_json(directory / "metadata.json")
    if meta["model"] != tag or len(meta["layers"]) != PHASE7_MODELS[tag].depth:
        raise ValueError(f"Incomplete covariance cache for {tag}")
    return directory, meta


def _editor(tag, name, config_json, steps):
    directory, meta = _cov(tag)
    if name == "rome":
        hp = rome_config_for(tag, directory, config_json)
        if not hp.mom2_adjustment or hp.mom2_ridge != meta["ridge"]:
            raise ValueError("ROME requires matching covariance ridge")
        if steps:
            hp = replace(hp, v_num_grad_steps=steps, v_stop_loss=-1, proxy_mom2_cache=str(directory))
        return ROMEEditor(hp)
    hp = alphaedit_config_for(tag, directory, config_json)
    if hp.nullspace_threshold != meta["nullspace_threshold"]:
        raise ValueError("AlphaEdit requires matching null-space threshold")
    return SingleLayerAlphaEditEditor(hp, probe_steps=steps)


def probe_subset(cases, n_cases):
    by_relation = {}
    for r, indices in cases:
        by_relation.setdefault(r.metadata["relation_id"], (r, indices))
    if not 1 <= n_cases <= len(by_relation):
        raise ValueError("Probe requires one subject per relation")
    return list(by_relation.values())[:n_cases]


def _pilot_parity(model, tok, req, neighbors, panel, kr_counts, values):
    from ..eval.factual_eval import FactualEvaluator

    prompts = [req.prompt, *req.generalization_prompts, *(req.locality[i][0] for i in neighbors)]
    targets = [req.target, *([req.target] * len(req.generalization_prompts)), *(req.locality[i][1] for i in neighbors)]
    sequential = [generate_text(model, tok, [p], 12, use_cache=True)[0] for p in prompts]
    matches = FactualEvaluator.matches_target
    n_gen = len(req.generalization_prompts)
    seq_eff = int(matches(sequential[0], targets[0]))
    seq_gen = sum(matches(t, g) for t, g in zip(sequential[1 : n_gen + 1], targets[1 : n_gen + 1], strict=True)) / n_gen if n_gen else None
    seq_loc = sum(matches(t, g) for t, g in zip(sequential[n_gen + 1 :], targets[n_gen + 1 :], strict=True)) / len(neighbors) if neighbors else None
    if seq_eff != values["eff"] or (
        seq_gen is not None and values["gen"] is not None and abs(values["gen"] - seq_gen) > 0.5
    ) or (
        seq_loc is not None and values["loc"] is not None and abs(values["loc"] - seq_loc) > 0.25
    ):
        raise ValueError(
            f"Batched factual metrics diverge beyond BF16 tie tolerance on {req.id}: "
            f"batched={(values['eff'], values['gen'], values['loc'])} vs seq={(seq_eff, seq_gen, seq_loc)}"
        )
    rows = read_json(MMLU_EVAL_PATH)
    expected = MMLUEvaluator([rows[i] for i in panel.base_correct_indices], batch_size=1).evaluate(model, tok)
    seq_kr = sum(r["correct"] for r in expected) / len(expected) if expected else None
    if kr_counts[0] is not None and seq_kr is not None and abs(kr_counts[0] - seq_kr) > 0.05:
        raise ValueError(
            f"Prepared and sequential MMLU KR diverge beyond BF16 tie tolerance on {req.id}: "
            f"prepared={kr_counts[0]:.4f} vs seq={seq_kr:.4f}"
        )
    return dict(
        eff_match=(values["eff"] == seq_eff),
        gen_abs_diff=abs(values["gen"] - seq_gen) if seq_gen is not None and values["gen"] is not None else 0.0,
        loc_abs_diff=abs(values["loc"] - seq_loc) if seq_loc is not None and values["loc"] is not None else 0.0,
        kr_abs_diff=abs(kr_counts[0] - seq_kr) if seq_kr is not None and kr_counts[0] is not None else 0.0,
    )


def _endpoint(
    model, tok, request, neighbors, editor, layer, before, bank, panel, *, probe_steps, verify_parity
):
    """Return endpoint measurements only after the edited weight passes byte verification."""
    location = LocalizationResult("scan", (layer,))
    start = perf_counter()
    with editor.edit(model, tok, request, location, allow_zero=True, device_snapshot=True) as edit:
        eval_start = perf_counter()
        after = compute_target_nll(model, tok, request.prompt, request.target)
        drift = bank.compute_kl(model, chunk_size=24)
        if probe_steps:
            values = dict(
                short_nll_gain=before - after,
                short_kl_global=drift,
                short_param_norm=edit.delta_l2,
                probe_steps=probe_steps,
                probe_time_s=perf_counter() - start,
            )
        else:
            values = evaluate_factual_batched(model, tok, request, neighbors)
            kr, base, retained = panel.evaluate_kr(model, edited_layer=layer)
            values.update(
                kr=kr,
                n_mmlu_base_correct=base,
                n_mmlu_retained=retained,
                h_score=compute_empirical_h(values["eff"], values["gen"], values["loc"], kr),
                nll_before=before,
                nll_after=after,
                nll_gain=before - after,
                kl_global=drift,
                param_update_norm=edit.delta_l2,
                edit_time_s=edit.cost.time_s,
                eval_time_s=perf_counter() - eval_start,
            )
            if verify_parity:
                values["parity_audit"] = _pilot_parity(
                    model, tok, request, neighbors, panel, (kr, base, retained), values
                )
                values["sequential_parity"] = True
    if not edit.weight_restored:
        raise AssertionError("Endpoint weight restoration failed")
    return values


def scan(
    model,
    tok,
    load_meta,
    name,
    split,
    *,
    case_start=0,
    case_end=-1,
    layer_mod=1,
    layer_rem=0,
    shard_id=0,
    num_shards=1,
    config_json=None,
    probe_steps=None,
    n_cases=10,
    pilot_layers=None,
    batch_size=64,
):
    tag = load_meta["model_tag"]
    depth = PHASE7_MODELS[tag].depth
    if not 0 <= layer_rem < layer_mod or not 0 <= shard_id < num_shards or case_start < 0:
        raise ValueError("Invalid layer or case shard")
    cases = load_requests(split, tag, load_meta)
    if probe_steps is not None:
        if split != "empirical" or probe_steps <= 0:
            raise ValueError("Fixed probes require positive steps on empirical cases")
        cases = probe_subset(cases, n_cases)
    stop = len(cases) if case_end == -1 else case_end
    if not case_start <= stop <= len(cases):
        raise ValueError("Invalid case range")
    layers = [i for i in range(depth) if i % layer_mod == layer_rem]
    mode = "scans"
    stem = f"{tag}_{name}_{split}"
    if pilot_layers is not None:
        if split != "calibration" or any(not -depth <= i < depth for i in pilot_layers):
            raise ValueError("Pilot requires valid calibration layers")
        layers = list(dict.fromkeys(i % depth for i in pilot_layers))
        mode = "pilot"
    if probe_steps:
        mode, stem = "short_probes", f"short_probe_{tag}_{name}"
    editor = _editor(tag, name, config_json, probe_steps)
    directory, cov_meta = _cov(tag)
    if cov_meta.get("checkpoint_identity") != load_meta.get("checkpoint_identity"):
        raise ValueError("Covariance and loaded checkpoint identities differ")
    hp = editor.config(model, LocalizationResult("scan", (0,)))
    identity = dict(
        version=1,
        model=load_meta,
        editor=name,
        split=split,
        hyperparameters=hp,
        config_json_sha256=file_sha(config_json) if config_json else None,
        splits_sha256=file_sha(DATA_DIR / "splits.json"),
        cov_sha256=fingerprint(cov_meta),
        mmlu_sha256=file_sha(MMLU_EVAL_PATH),
        bank="estimation_r2",
        seed=42,
        batch_size=batch_size,
        probe_steps=probe_steps,
    )
    with journal(
        RESULTS_DIR / mode, stem, identity, ("case_id", "layer"), shard=shard_id, shards=num_shards
    ) as (seen, append):
        work = []
        for i in range(case_start, stop):
            req, neighbors = cases[i]
            pending = [l for l in layers if (req.id, l) not in seen]
            if pending and i % num_shards == shard_id:
                work.append((req, neighbors, pending))
        if not work:
            return
        # Hash once per used file, before any edit or resumed append.
        for l in {l for _, _, pending in work for l in pending}:
            filename = f"layer_{l}.pt" if name == "rome" else f"null_u_layer_{l}.pt"
            if file_sha(directory / filename) != cov_meta["layers"][str(l)]["sha256"][filename]:
                raise ValueError(f"Damaged {filename}")
        bank = reference_cache(model, tok)
        panel = None if probe_steps else PreparedMMLUPanel(model, tok, batch_size=batch_size)
        done, total, started = 0, sum(len(p) for _, _, p in work), perf_counter()
        if panel is not None and pilot_layers is None:
            # Layer-outer loop keeps both MMLU prefix activations and covariance/nullspace factors hot in cache.
            prepared = []
            for req, neighbors, pending in work:
                before = compute_target_nll(model, tok, req.prompt, req.target)
                cache = editor.w0_cache(model, tok, req, pending)
                request = replace(req, metadata={**req.metadata, f"_w0_{name}_cache": cache})
                prepared.append((request, neighbors, set(pending), before))
            active_layers = sorted({l for _, _, pending, _ in prepared for l in pending})
            for layer in active_layers:
                panel.prepare_layer(model, layer)
                for request, neighbors, pending_set, before in prepared:
                    if layer not in pending_set:
                        continue
                    values = _endpoint(
                        model,
                        tok,
                        request,
                        neighbors,
                        editor,
                        layer,
                        before,
                        bank,
                        panel,
                        probe_steps=probe_steps,
                        verify_parity=False,
                    )
                    append(
                        dict(
                            model=tag,
                            editor=name,
                            split=split,
                            case_id=request.id,
                            layer=layer,
                            relation_id=request.metadata["relation_id"],
                            weight_restored=True,
                            **values,
                        )
                    )
                    done += 1
                rate = done / (perf_counter() - started)
                print(
                    f"{tag} {name} L{layer} {done}/{total}, {rate:.3f} edits/s, ETA {(total - done) / rate:.0f}s",
                    flush=True,
                )
        else:
            for req, neighbors, pending in work:
                before = compute_target_nll(model, tok, req.prompt, req.target)
                cache = editor.w0_cache(model, tok, req, pending)
                request = replace(req, metadata={**req.metadata, f"_w0_{name}_cache": cache})
                for layer in pending:
                    if panel is not None:
                        panel.prepare_layer(model, layer)
                    values = _endpoint(
                        model,
                        tok,
                        request,
                        neighbors,
                        editor,
                        layer,
                        before,
                        bank,
                        panel,
                        probe_steps=probe_steps,
                        verify_parity=pilot_layers is not None,
                    )
                    append(
                        dict(
                            model=tag,
                            editor=name,
                            split=split,
                            case_id=req.id,
                            layer=layer,
                            relation_id=req.metadata["relation_id"],
                            weight_restored=True,
                            **values,
                        )
                    )
                    done += 1
                rate = done / (perf_counter() - started)
                print(
                    f"{tag} {name} {done}/{total}, {rate:.3f} edits/s, ETA {(total - done) / rate:.0f}s",
                    flush=True,
                )


def _golden(model, tok, tag, identity):
    cases = load_requests("calibration", tag)
    directory = RESULTS_DIR / "locators"
    stem = tag + "_golden_calibration"
    with journal(directory, stem, identity, ("case_id",)) as (seen, append):
        for req, _ in cases:
            if (req.id,) not in seen:
                profile = compute_lga_layer_scores(
                    model, tok, req.prompt, req.original_target, req.target, convention="upstream"
                )
                append(dict(case_id=req.id, scores=profile))
        profiles = merged(directory, stem, ("case_id",))
    rows = [profiles[r.id,]["scores"] for r, _ in cases]
    return select_lga_layer(rows), np.mean(rows, axis=0).tolist()


def locators(model, tok, load_meta, split, methods, *, shard_id=0, num_shards=1, limit=None, pilot=False):
    tag = load_meta["model_tag"]
    cases = load_requests(split, tag, load_meta)[:limit]
    base = dict(version=1, model=load_meta, splits_sha256=file_sha(DATA_DIR / "splits.json"))
    for name in methods:
        config = {}
        if name == "ct":
            locator = ROMECTLocator(samples=10, window=10, seed=42)
            config = vars(locator)
        elif name == "wilke":
            directory, meta = _cov(tag)
            if meta.get("checkpoint_identity") != load_meta.get("checkpoint_identity"):
                raise ValueError("Covariance and loaded checkpoint identities differ")
            hp = replace(
                rome_config_for(tag, directory),
                v_num_grad_steps=20,
                v_weight_decay=0.5,
                proxy_mom2_cache=str(directory),
            )
            locator = WilKELocator(PHASE7_MODELS[tag].wilke_ceiling, hp)
            if hp.mom2_ridge != meta["ridge"]:
                raise ValueError("WilKE trial ridge differs from covariance cache")
            for layer in range(locator.scanning_ceiling):
                filename = f"layer_{layer}.pt"
                if file_sha(directory / filename) != meta["layers"][str(layer)]["sha256"][filename]:
                    raise ValueError(f"Damaged WilKE trial factor {filename}")
            config = dict(**asdict(hp), ceiling=locator.scanning_ceiling, cov_sha256=fingerprint(meta))
        elif name == "fidal":
            locator = FiDALLocator(steps=60, lr=1e-4, seed=42, top_k=1, init_std=0.02, formula="eq4")
            config = vars(locator)
        elif name == "lga":
            golden, profile = _golden(model, tok, tag, {**base, "convention": "upstream"})
            config = dict(convention="upstream", golden=golden)
        else:
            raise ValueError(f"Unknown locator {name}")
        with journal(
            RESULTS_DIR / ("pilot" if pilot else "locators"),
            f"{tag}_{split}_{name}",
            dict(**base, locator=name, config=config, split=split),
            ("case_id",),
            shard=shard_id,
            shards=num_shards,
        ) as (seen, append):
            for i, (req, _) in enumerate(cases):
                if i % num_shards != shard_id or (req.id,) in seen:
                    continue
                if name == "lga":
                    result = LocalizationResult("LGA", (golden,), per_layer_scores=dict(enumerate(profile)))
                else:
                    if name == "wilke":
                        cache = locator.rome.w0_cache(model, tok, req, range(locator.scanning_ceiling))
                        req = replace(req, metadata={**req.metadata, "_w0_rome_cache": cache})
                    result = locator.locate(model, tok, req)
                append(
                    dict(
                        case_id=req.id,
                        model=tag,
                        split=split,
                        method=name,
                        layer=result.selected_layers[0],
                        scores=result.per_layer_scores,
                        metadata=result.metadata,
                        cost=asdict(result.cost),
                    )
                )


def _pilot_model(tag, n_cases, layers):
    started = perf_counter()
    output = RESULTS_DIR / "pilot"
    model, tok, meta = load_model_bf16(tag)
    ids = {r.id for r, _ in load_requests("calibration", tag, meta)[:n_cases]}
    locators(model, tok, meta, "calibration", ("ct", "wilke", "fidal", "lga"), limit=n_cases, pilot=True)
    report = dict(load=meta, covariance=_cov(tag)[1]["layers"], editors={}, locators={})
    for method in ("ct", "wilke", "fidal", "lga"):
        rows = merged(output, f"{tag}_calibration_{method}", ("case_id",))
        report["locators"][method] = {i: rows[i,]["layer"] for i in sorted(ids)}
    for name in ("rome", "alphaedit"):
        scan(model, tok, meta, name, "calibration", case_end=n_cases, pilot_layers=layers)
        selected = {i % PHASE7_MODELS[tag].depth for i in layers}
        rows = merged(output, f"{tag}_{name}_calibration", ("case_id", "layer"))
        endpoints = [r for (i, layer), r in rows.items() if i in ids and layer in selected]
        mean_edit = np.mean([r["edit_time_s"] for r in endpoints])
        mean_eval = np.mean([r["eval_time_s"] for r in endpoints])
        report["editors"][name] = dict(
            endpoints=len(endpoints),
            mean_eff=np.mean([r["eff"] for r in endpoints]),
            all_restored=all(r["weight_restored"] for r in endpoints),
            sequential_parity=all(r["sequential_parity"] for r in endpoints),
            mean_edit_s=mean_edit,
            mean_eval_s=mean_eval,
            edits_per_compute_second=1 / (mean_edit + mean_eval),
        )
    return dict(**report, status="completed", wall_time_s=perf_counter() - started)


def pilot(tags, n_cases, layers):
    if not 1 <= n_cases <= 20:
        raise ValueError("Pilot case count must be in [1,20]")
    output = RESULTS_DIR / "pilot"
    path = output / "pilot_report.json"
    for tag in tags:
        report = dict(status="interrupted")
        try:
            report = _pilot_model(tag, n_cases, layers)
        except Exception as error:
            report = dict(status="failed", error_type=type(error).__name__, message=str(error))
            raise
        finally:
            with lock(output / ".pilot_report.lock"):
                existing = read_json(path) if path.exists() else {}
                save(path, {**existing, tag: report})
