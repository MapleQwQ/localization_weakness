"""Collect deterministic probe shifts without edits, then replay the registered scans."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from inspect import signature
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from ..editors.rome_editor import ROMEConfig, ROMEEditor
from ..empirical.alphaedit_editor import AlphaEditConfig, SingleLayerAlphaEditEditor
from ..empirical.config import load_model_bf16
from ..empirical.journal import journal, merged
from ..model_utils import freeze_model, get_num_layers, module_hook
from ..phase4_utils import atomic_write, file_sha, fingerprint, save
from . import dynamics, rank_one
from .core import score_dsv
from .covariance import clock
from .espe import score_espe
from .inference import paired, resamples, swap
from .r9_data import DEST, overlap, trajectories
from .r9_probes import Batch, margins
from .registry import MANIFEST_SHA, PHASE, ROOT, TAGS, development
from .verify_dev100 import CELLS, EDITORS, GROUPS, METRICS, TIMES, endpoints

KEY = ("case_id",)
SF = "Strong-Fixed"
RANK_IDENTITIES = {
    "gpt-j-6b": "e5407c04f572372538453884b48fb16d59ca715dbc1ac405f45ebb81b31d78a6",
    "llama3.1": "aaf528675aadc1d65160470482f5a6cea6941f105cb63f2d33a9fdeafbf47092",
    "qwen3-8B": "003b3a1c67734a59a87c4933c4ce731c17fea3d1fae686bba1c59f5af6c683c1",
}


def descriptor(tag, records):
    identity = development()[2][tag]
    cov = ROOT / f"results/phase7_empirical/cov_cache/{tag}/metadata.json"
    cov_hash = fingerprint(json.loads(cov.read_text()))
    identities = []
    configs = {}
    for editor in EDITORS:
        path = ROOT / f"results/phase7_empirical/scans/{tag}_{editor}_empirical.identity.json"
        meta = json.loads(path.read_text())
        identities.append(meta)
        if (
            meta["model"] != identity
            or meta["editor"] != editor
            or meta["split"] != "empirical"
            or meta["splits_sha256"] != MANIFEST_SHA
            or meta["cov_sha256"] != cov_hash
        ):
            raise ValueError(f"Rank configuration mismatch {path}")
        configs[editor] = meta["hyperparameters"]
    if fingerprint(identities) != RANK_IDENTITIES[tag]:
        raise ValueError(f"Changed editor configuration for {tag}")
    sources = (
        "r9_dev100",
        "r9_data",
        "r9_probes",
        "espe",
        "rank_one",
        "dynamics",
        "bank",
        "core",
        "../editors/rome_editor",
        "../empirical/alphaedit_editor",
        "../model_utils",
    )
    return {
        "tag": tag,
        "identity": identity,
        "configs": configs,
        "manifest": MANIFEST_SHA,
        "sources": {k: file_sha(Path(__file__).parent / (k + ".py")) for k in sources},
        "probes": fingerprint({i: r.sub for i, r in records.items()}),
    }


def prepare(model, tok, records, configs):
    """Layer-major solves share the native factor cache across all pending requests."""
    layers = range(get_num_layers(model))
    prepared = {}
    for e, cls, native in (
        ("rome", ROMEConfig, ROMEEditor),
        ("alphaedit", AlphaEditConfig, SingleLayerAlphaEditEditor),
    ):
        kwargs = {k: configs[e][k] for k in signature(cls).parameters}
        kwargs["context_templates"] = tuple(
            tuple(x) if isinstance(x, list) else x for x in kwargs["context_templates"]
        )
        hp = cls(**kwargs)
        editor = native(hp)
        caches = {i: editor.w0_cache(model, tok, row.req, layers) for i, row in records.items()}
        duals = {i: [] for i in records}
        for layer in layers:
            for i, c in caches.items():
                duals[i].append(rank_one.direction(c, layer, hp, e))
                del c["keys"][layer]
        prepared[e] = hp, caches, duals
    return prepared


def displacement(model, tok, row, prepared):
    vectors, duals = [], []
    t = TIMES.index(20)
    with np.load(row.path) as data:
        if row.pilot:
            vectors = torch.as_tensor(data["v"][:, t], device=model.device)
        for index, e in enumerate(EDITORS):
            hp, caches, d = prepared[e]
            cache = caches.pop(row.req.id)
            duals.append(torch.stack(d.pop(row.req.id)))
            if not row.pilot:
                train, _ = dynamics.rank_training(model, tok, row.req, e, hp, cache, k=7)
                states, stop = dynamics.rollout(train, hp, e)
                np.testing.assert_array_equal(stop.cpu().numpy(), data["stop_k7"][index])
                np.testing.assert_allclose(
                    states.norm(dim=-1).cpu().numpy(), data["v_norm_k7"][index], rtol=1e-6, atol=1e-7
                )
                vectors.append(states[t])
    return torch.stack(duals), vectors if row.pilot else torch.stack(vectors)


@torch.enable_grad()
def deploy_rank(model, tok, row, duals, vectors):
    batch = Batch.build(model, tok, row.req, row.sub)
    outputs, responses = [], []

    def capture(module, args, out):
        responses.append(torch.einsum("bti,ei->ebt", args[0].detach().float(), duals[:, len(outputs)]))
        outputs.append(out.requires_grad_(True))

    with freeze_model(model), ExitStack() as stack:
        for layer in range(get_num_layers(model)):
            stack.enter_context(module_hook(dynamics.down(model, layer), capture))
        logits = model(**batch.inputs).logits
        m0 = margins(logits, batch.contrasts(logits))
        grads = torch.autograd.grad(m0.sum(), outputs)
        deriv = torch.stack(
            [torch.einsum("ebt,btd->ebd", r, g.float()) for r, g in zip(responses, grads, strict=True)], 1
        )
    return m0.detach(), torch.einsum("elqd,eld->elq", deriv, vectors)


def collect(tag, device):
    rows = trajectories(tag)
    meta = descriptor(tag, rows)
    directory = DEST / "dev100" / tag
    with journal(directory, "shifts", meta, KEY) as (done, append):
        pending = {i: r for i, r in rows.items() if (i,) not in done}
        if not pending:
            return
        start = clock(device)
        model, tok, identity = load_model_bf16(tag, device_map={"": device})
        if identity != meta["identity"]:
            raise ValueError("Checkpoint mismatch")
        prepared = prepare(model, tok, pending, meta["configs"])
        print(tag, "prepared", clock(device) - start, flush=True)
        for i, row in pending.items():
            start = clock(device)
            duals, vectors = displacement(model, tok, row, prepared)
            ready = clock(device)
            m0, shift = deploy_rank(model, tok, row, duals, vectors)
            # Preserve the original cached positive and Sub4 batch rounding in the replay.
            append(
                {
                    "case_id": i,
                    "d_sub": shift[..., 3:7].tolist(),
                    "joint_sub4": shift[..., 7:].tolist(),
                    "joint_m_pos": (m0[:3] + shift[..., :3]).tolist(),
                    "m0": m0.tolist(),
                    "sub_max_drift": float((shift[..., 7:] - shift.new_tensor(row.d_sub)).abs().max()),
                    "pos_max_drift": float(
                        (m0[:3] + shift[..., :3] - shift.new_tensor(row.m_pos)).abs().max()
                    ),
                    "reconstruction_s": ready - start,
                    "deployment_s": clock(device) - ready,
                }
            )
            print(tag, i, "collected", flush=True)


def read_shifts(tag, rows):
    path = DEST / "dev100" / tag
    if json.loads((path / "shifts.identity.json").read_text()) != descriptor(tag, rows):
        raise ValueError("Stale probe journal")
    shifts = merged(path, "shifts", KEY)
    if set(shifts) != {(i,) for i in rows}:
        raise ValueError("Incomplete probe journal")
    return {i: r for (i,), r in shifts.items()}


def freeze(tag, rows, shifts):
    with np.load(PHASE / f"r8/dev100/{tag}.npz") as bank:
        meta = json.loads(str(bank["meta"]))
        ids = meta["ids"]
        if (
            meta["identity"] != development()[2][tag]
            or meta["manifest"] != MANIFEST_SHA
            or meta["model"] != tag
            or meta["editors"] != list(EDITORS)
            or meta["panel"] != "dev100"
            or len(ids) != 100
            or set(ids) != rows.keys()
            or meta["contexts"] != ["bare", "gp1", "gp2"]
        ):
            raise ValueError("Unexpected bank identity")
        phi, a, b = (bank[k] for k in ("phi_pos", "sigma_A_raw", "sigma_B_raw"))
    banks = {"Wiki48": np.sqrt((a * a + b * b) / 2), "WikiA": a, "WikiB": b}
    subs = {"Sub4": np.stack([rows[i].d_sub for i in ids]).astype(float)}
    if shifts is not None:
        subs["DetSub4"] = np.asarray([shifts[i]["d_sub"] for i in ids], float)
    depth = {}
    for name, d in subs.items():
        if d.shape != (*phi.shape[:-1], 4) or not np.isfinite(d).all():
            raise ValueError("Invalid probe shifts")
        d2 = (d * d).mean(-1)
        depth[name] = np.maximum(0, (d2.sum(0) - d2) / (len(ids) - 1))
    picks = {}
    for j, i in enumerate(ids):
        for e in range(2):
            pos = phi[j, e]
            m = rows[i].m_pos[e].astype(float)
            choices = {}
            for name, sig in banks.items():
                args = np.abs(pos[:, 0]), pos, sig[j, e]
                arms = {
                    "DSV": score_dsv(*args, expit(m).mean(1)).anchor,
                    "ESPE": score_espe(*args, m, subs["Sub4"][j, e], ablation="ESPE").anchor,
                }
                for probe, d in subs.items():
                    inputs = (*args, m, d[j, e])
                    arms[f"ESPE-V ({probe})"] = score_espe(*inputs).anchor
                    arms[f"Inside-Logistic ({probe})"] = score_espe(
                        *inputs, ablation="Inside-Logistic"
                    ).anchor
                    arms[f"ESPE-V-NoSmooth ({probe})"] = score_espe(*inputs, ablation="Nom").anchor
                    arms[f"LOSO-depth ({probe})"] = score_espe(*inputs, depth_d2=depth[probe][j, e]).anchor
                if None in arms.values():
                    raise ValueError(f"Missing placement {tag}/{e}/{i}/{name}")
                choices[name] = arms
            picks[i, e] = choices
    return picks


def panel_table(group, ids, facts, picks, y, fixed, draws):
    ix = [ids.index(i) for i in group]
    counts, signs = resamples(len(ix), draws)
    relations = defaultdict(list)
    for j, i in enumerate(group):
        relations[facts[i]["metadata"]["relation_id"]].append(j)

    def outcomes(layers):
        return np.stack([y[c][ix, ps] for c, ps in zip(CELLS, layers, strict=True)])

    baseline = outcomes([fixed[c] for c in CELLS])
    tables = {}
    for arm in (SF, *picks["JR"][group[0]]["Wiki48"]):

        def layers(bank, arm=arm):
            return np.array(
                [[fixed[c] if arm == SF else picks[c][i][bank][arm] for i in group] for c in CELLS]
            )

        ps = layers("Wiki48")
        values = outcomes(ps)
        h = values[:, :, -1]
        other = outcomes(ps[[1, 0, 3, 2, 5, 4]])[:, :, -1]
        left, right = layers("WikiA"), layers("WikiB")
        gap = np.abs(left - right)
        cross = np.stack([y[c][ix][:, p, -1] for c, p in zip(CELLS, ps, strict=True)])
        within = swap(cross.mean(0, keepdims=True), relations.values(), draws, 43)[0]
        tables[arm] = dict(
            **dict(zip(METRICS, values.mean((0, 1)).tolist(), strict=True)),
            cells={
                c: dict(zip(METRICS, v.mean(0).tolist(), strict=True), zero_loc=int((v[:, 2] == 0).sum()))
                for c, v in zip(CELLS, values, strict=True)
            },
            vs_sf=paired((h - baseline[:, :, -1]).mean(0), counts, signs),
            within_relation=within,
            swap={
                k: paired((h[g] - other[g]).mean(0), counts, signs)
                for k, g in GROUPS.items()
                if k in ("macro", "non-LA", "non-Llama")
            },
            stability={
                "abs_delta_H": float(
                    abs(outcomes(left)[:, :, -1].mean() - outcomes(right)[:, :, -1].mean())
                ),
                "exact": float((gap == 0).mean()),
                "within_one": float((gap <= 1).mean()),
            },
        )
    return tables


def analyze(*, include_det=True, draws=10000):
    panels, facts, _ = development()
    rows = {tag: trajectories(tag) for tag in TAGS}
    picks, diagnostics = {}, {}
    for tag, prefix in zip(TAGS, "JLQ", strict=True):
        shifts = read_shifts(tag, rows[tag]) if include_det else None
        if shifts:
            diagnostics[tag] = {
                i: {k: v for k, v in r.items() if k.endswith(("_drift", "_s"))} for i, r in shifts.items()
            }
        selected = freeze(tag, rows[tag], shifts)
        for e, suffix in enumerate("RA"):
            picks[prefix + suffix] = {i: selected[i, e] for i in panels["dev100"]}
    audit = overlap(rows)
    panels.update(clean95=audit["clean95"], clean_global=audit["clean_global"])
    ids = panels["dev100"]
    y, fixed = endpoints(ids)
    tables = {p: panel_table(group, ids, facts, picks, y, fixed, draws) for p, group in panels.items()}
    return {
        "ids": panels,
        "overlap": audit,
        "placements": picks,
        "fixed": fixed,
        "panels": tables,
        "draws": draws,
        "diagnostics": diagnostics,
    }


def markdown(report):
    audit = report["overlap"]
    lines = [
        "# ESPE-V on Dev-100",
        "",
        (
            "Frozen capped-20 positive and Sub4 margins. DetSub4 uses the joint eleven-row VJP. "
            "LOSO replaces squared interference by the other 99 subjects’ mean at each cell and layer."
        ),
        (
            f"DetSub4 has zero matches across all base-correct prompts. Sub4 has {len(audit['paired'])} "
            f"same-case/model matches (clean95) and {len(audit['global_hits'])} across the union "
            f"({len(audit['clean_global'])} subjects remain)."
        ),
        (
            f"Subject bootstrap seed 42, paired two-sided sign flips and within-relation permutations "
            f"seed 43, {report['draws']} draws. Swap exchanges editor placements within model."
        ),
        "Wiki stability compares the two 24-entity banks. All H columns are means.",
        "",
    ]
    for panel, table in report["panels"].items():
        lines += [
            f"## {panel}",
            "",
            "|Arm|H|"
            + "|".join(CELLS)
            + "|QR Loc=0|QA Loc=0|Δ SF|95% CI|Wiki abs ΔH|Exact|±1|Within-Rel p|non-LA Swap p|non-Llama Swap p|",
            "|---|" + "---:|" * 17,
        ]
        for arm, r in table.items():
            s = r["stability"]
            cells = "".join(f"{r['cells'][c][METRICS[-1]]:.6f}|" for c in CELLS)
            lo, hi = r["vs_sf"]["ci95"]
            lines.append(
                f"|{arm}|{r[METRICS[-1]]:.6f}|{cells}{r['cells']['QR']['zero_loc']}|"
                f"{r['cells']['QA']['zero_loc']}|{r['vs_sf']['delta_H']:+.6f}|[{lo:.5f}, {hi:.5f}]|"
                f"{s['abs_delta_H']:.6f}|{s['exact']:.2%}|{s['within_one']:.2%}|"
                f"{r['within_relation']['p_permutation']}|{r['swap']['non-LA']['p_sign_flip']:.6f}|"
                f"{r['swap']['non-Llama']['p_sign_flip']:.6f}|"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=TAGS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.model:
        collect(args.model, torch.device(args.device))
    else:
        report = analyze()
        save(DEST / "dev100_r9.json", report)
        atomic_write(DEST / "dev100_r9.md", lambda f: f.write(markdown(report).encode()))
        print(DEST / "dev100_r9.md")


if __name__ == "__main__":
    main()
