"""The three preregistered CPU studies over aligned request-by-layer matrices."""

from collections import Counter

import numpy as np

from .statistics import (
    conditional_swap,
    distribution,
    finite_mean,
    holm,
    paired_test,
    row_auc,
    row_rho,
    summary,
)

METRICS = ("eff", "gen", "loc", "kr", "h_score")
LOCALIZERS = ("ct", "wilke", "fidal")
SIGNALS = (*LOCALIZERS, "nll_gain", "param_update_norm", "kl_global")


def best(a):
    """Lowest-index finite maximum, -1 for an undefined oracle."""
    return np.where(np.isfinite(a).any(axis=-1), np.where(np.isfinite(a), a, -np.inf).argmax(axis=-1), -1)


def selected(a, picks):
    return np.where(picks >= 0, a[np.arange(len(a)), picks], np.nan)


def oracles(frame):
    h, relations = frame["values"]["h_score"], frame["relations"]
    model = np.full(len(h), best(finite_mean(h, 0)))
    relation = np.full(len(h), -1)
    for rel in np.unique(relations):
        mask = relations == rel
        relation[mask] = best(finite_mean(h[mask], 0))
    return dict(model=model, relation=relation, request=best(h))


def policies(frame):
    h = frame["values"]["h_score"]
    return {
        **frame["picks"],
        "strong_fixed": np.full(len(h), best(finite_mean(frame["cal_h"], 0))),
        "oracle": best(h),
    }


def study1(frame, draws):
    values, h = frame["values"], frame["values"]["h_score"]
    picks = policies(frame)
    realized = {name: {k: selected(values[k], p) for k in METRICS} for name, p in picks.items()}
    realized["random"] = {k: values[k].mean(axis=1) for k in METRICS}
    sampled = np.random.default_rng(42).integers(h.shape[1], size=len(h))
    report = {}
    for policy, outcomes in realized.items():
        support = np.isfinite(frame["scores"]["wilke"]) if policy == "wilke" else np.ones_like(h, bool)
        valid_h = selected(h, best(np.where(support, h, np.nan)))
        oracle = realized["oracle"]["h_score"]
        paired = np.isfinite(outcomes["h_score"]) & np.isfinite(valid_h) & np.isfinite(oracle)
        regret = dict(
            total=oracle - outcomes["h_score"],
            search_space=oracle - valid_h,
            ranking=valid_h - outcomes["h_score"],
        )
        if policy == "random":
            dist = dict(
                kind="analytic_uniform",
                distinct=h.shape[1],
                tied_modes=list(range(h.shape[1])),
                entropy_bits=float(np.log2(h.shape[1])),
                boundary_fraction=len({0, 1, h.shape[1] - 1}) / h.shape[1],
                probabilities=[1 / h.shape[1]] * h.shape[1],
                seeded_draw=distribution(sampled, h.shape[1]),
            )
        else:
            dist = distribution(picks[policy], h.shape[1])
        report[policy] = dict(
            metrics={k: summary(v, draws) for k, v in outcomes.items()},
            selection=dist,
            regret={k: summary(v[paired], draws) for k, v in regret.items()},
            comparisons={},
        )
        for baseline in ("random", "strong_fixed"):
            if baseline != policy:
                report[policy]["comparisons"][baseline] = {
                    k: paired_test(v - realized[baseline][k], draws) for k, v in outcomes.items()
                }
        if policy != "random":
            report[policy]["seeded_random_check"] = paired_test(
                outcomes["h_score"] - selected(h, sampled), draws
            )
    for metric in METRICS:
        for baseline in ("random", "strong_fixed"):
            family = [
                p["comparisons"][baseline][metric] for p in report.values() if baseline in p["comparisons"]
            ]
            holm(family, "p_holm")
    unrestricted = frame["fidal_all"]
    return dict(
        policies=report,
        fidal=dict(
            n=len(h),
            layer_agreement=float(
                np.mean(
                    [layer == pick for (layer, _), pick in zip(unrestricted, picks["fidal"], strict=True)]
                )
            ),
            projection_agreement=float(
                np.mean(
                    [
                        layer == pick and module == frame["output_projection"]
                        for (layer, module), pick in zip(unrestricted, picks["fidal"], strict=True)
                    ]
                )
            ),
            winning_modules=dict(Counter(module for _, module in unrestricted)),
        ),
        layer_profiles={m: [summary(col, draws) for col in values[m].T] for m in METRICS},
    )


def study2(frame, draws):
    values = frame["values"]
    picks = oracles(frame)
    levels = {level: {k: selected(values[k], p) for k in ("h_score", "loc")} for level, p in picks.items()}
    headroom = {
        level: {k: summary(v, draws) for k, v in outcomes.items()} for level, outcomes in levels.items()
    }
    diffs = {
        f"{a}_minus_{b}": {k: summary(levels[a][k] - levels[b][k], draws) for k in levels[a]}
        for a, b in (("request", "relation"), ("relation", "model"), ("request", "model"))
    }
    swaps = {}
    for mode, groups in (
        ("global", np.zeros(len(frame["relations"]))),
        ("within_relation", frame["relations"]),
    ):
        swaps[mode] = {}
        for method in LOCALIZERS:
            p = frame["picks"][method]
            swaps[mode][method] = dict(
                selection=distribution(p, values["loc"].shape[1]),
                **{k: conditional_swap(values[k], p, groups, draws) for k in levels["model"]},
            )
    return dict(headroom=headroom, paired_differences=diffs, swaps=swaps)


def correct_swaps(reports):
    for mode in ("global", "within_relation"):
        for metric in ("h_score", "loc"):
            family = []
            for panel in reports.values():
                rows = [panel["swaps"][mode][method][metric] for method in LOCALIZERS]
                holm(rows, "p_holm_panel")
                family.extend(rows)
            holm(family, "p_holm_family")


def _rate(mask, condition):
    n = int(mask.sum())
    count = int((mask & condition).sum())
    return dict(n=n, count=count, rate=count / n if n else None)


def _correlations(signals, values, draws):
    return {s: {m: summary(row_rho(x, y), draws) for m, y in values.items()} for s, x in signals.items()}


def study3(frame, draws):
    a = frame["values"]
    signals = {**frame["scores"], **{k: a[k] for k in SIGNALS[3:]}}
    outcomes = {k: a[k] for k in METRICS}
    raw = _correlations(signals, outcomes, draws)

    def center_layers(matrix):
        # Subtract a finite origin first so a constant decimal-valued column
        # has exactly zero residual even when its direct float mean rounds.
        first = np.argmax(np.isfinite(matrix), axis=0)
        shifted = matrix - matrix[first, np.arange(matrix.shape[1])]
        return shifted - finite_mean(shifted, 0)

    residual = _correlations(
        {k: center_layers(x) for k, x in signals.items()},
        {k: center_layers(y) for k, y in outcomes.items()},
        draws,
    )
    gain, drift = {}, {}
    median_kl = float(np.median(a["kl_global"][np.isfinite(a["kl_global"])]))
    for label, mask in (("all", np.ones_like(a["eff"], bool)), ("successful", a["eff"] == 1)):
        x = np.where(mask, a["nll_gain"], np.nan)
        gain[label] = {}
        for k, v in outcomes.items():
            rho = row_rho(x, v)
            valid = np.isfinite(x) & np.isfinite(v)
            pooled = row_rho(x.ravel(), v.ravel())
            gain[label][k] = dict(
                within=summary(rho, draws),
                pooled=float(pooled) if np.isfinite(pooled) else None,
                n_endpoints=int(valid.sum()),
                per_subject=dict(zip(frame["ids"], rho.tolist())),
            )
        damage_known = np.isfinite(a["loc"]) & np.isfinite(a["kr"])
        damaged = (a["loc"] <= 0.5) | (a["kr"] <= 0.9)
        complete = mask & damage_known & np.isfinite(a["eff"]) & np.isfinite(x)
        gain[label]["successful_high_damage"] = _rate(complete, (a["eff"] == 1) & damaged)
        # Median is a descriptive gain cutoff, recomputed in each named subset.
        median_gain = np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else np.nan
        gain[label]["high_gain_high_damage"] = dict(
            cutoff=median_gain, **_rate(complete & (x >= median_gain), (a["eff"] == 1) & damaged)
        )
        drift[label] = {}
        for name, signal in signals.items():
            signal = np.where(mask, signal, np.nan)
            drift[label][name] = {}
            for metric, retention_cutoff in (("loc", 0.5), ("kr", 0.9)):
                damage = 1 - a[metric]
                drift[label][name][metric] = dict(
                    rho=summary(row_rho(signal, damage), draws),
                    auc=summary(row_auc(signal, damage, 1 - retention_cutoff), draws),
                    damage_threshold=1 - retention_cutoff,
                )
        drift[label]["low_kl_high_local_damage"] = {}
        for cutoff_label, cutoff in (("absolute", 0.02), ("median", median_kl)):
            for d in (0.3, 0.5):
                valid = mask & np.isfinite(a["kl_global"]) & np.isfinite(a["loc"])
                low = a["kl_global"] <= cutoff
                high = 1 - a["loc"] >= d
                drift[label]["low_kl_high_local_damage"][f"{cutoff_label}_{d}"] = dict(
                    kl_cutoff=cutoff,
                    damage_cutoff=d,
                    joint=_rate(valid, low & high),
                    among_low=_rate(valid & low, high),
                )
    result = dict(raw=raw, residualized=residual, gain=gain, drift=drift)
    if frame.get("probe") is not None:
        result["short_probe"] = _correlations(
            frame["probe"], {k: outcomes[k] for k in ("eff", "loc", "kr", "h_score")}, draws
        )
    return result


def dependence(rome, alpha, draws):
    report = {}
    for k in ("h_score", "loc", "kr"):
        r, a = rome["values"][k], alpha["values"][k]
        rp, ap = best(r), best(a)
        gap = abs(ap - rp)
        valid = (ap >= 0) & (rp >= 0)
        layer_rho = row_rho(finite_mean(r, 0), finite_mean(a, 0))
        report[k] = dict(
            within=summary(row_rho(r, a), draws),
            layer_mean_rho=layer_rho,
            agreement={str(d): _rate(valid, gap <= d) for d in (0, 1, 2)},
        )
    transfer = {}
    for label, source, dest in (("rome_to_alphaedit", rome, alpha), ("alphaedit_to_rome", alpha, rome)):
        transfer[label] = {}
        ps, pd = oracles(source), oracles(dest)
        ps["strong_fixed"], pd["strong_fixed"] = (policies(f)["strong_fixed"] for f in (source, dest))
        for level in ("request", "model", "strong_fixed"):
            h = dest["values"]["h_score"]
            transfer[label][level] = summary(selected(h, pd[level]) - selected(h, ps[level]), draws)
    policy_shift = {}
    for method in (*LOCALIZERS, "lga"):
        policy_shift[method] = {
            k: summary(
                selected(alpha["values"][k], alpha["picks"][method])
                - selected(rome["values"][k], rome["picks"][method]),
                draws,
            )
            for k in METRICS
        }

    def signal(frame, s):
        return frame["scores"][s] if s in LOCALIZERS else frame["values"][s]

    shifts = {}
    for s in SIGNALS:
        shifts[s] = {
            k: summary(
                row_rho(signal(alpha, s), alpha["values"][k]) - row_rho(signal(rome, s), rome["values"][k]),
                draws,
            )
            for k in METRICS
        }
    return dict(profiles=report, transfer=transfer, locator_shift=policy_shift, signal_rho_shift=shifts)
