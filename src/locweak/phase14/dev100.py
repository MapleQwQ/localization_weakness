"""Replay only the verified development trajectories and existing locator journals."""

import json
from collections import Counter

import numpy as np
from scipy.special import expit

from ..dsv_prod.core import score_dsv
from ..dsv_prod.espe import score_espe
from ..dsv_prod.r9_data import trajectories
from ..dsv_prod.registry import PHASE, ROOT, TAGS, development
from ..dsv_prod.verify_dev100 import CELLS, EDITORS, TIMES, endpoints, freeze
from ..method_v8.oprank import projections
from ..method_v8.oprank import scores as oprank
from .common import (
    ALL,
    CT,
    DSV,
    ESPE,
    GEN,
    LDS,
    LOCATORS,
    OP,
    OUT,
    ROS,
    SG,
    WILKE,
    Panel,
    pick,
)
from .m3_smoothing import geo

RESULTS = ROOT / "results"
P7 = RESULTS / "phase7_empirical/locators"
P8 = RESULTS / "phase8_eval"
ROS_PATH = RESULTS / "phase11_method_v3/ros_verify"


def records(paths, ids, tag, editor=None):
    rows = {}
    for path in paths:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                i = row["case_id"]
                if (
                    i not in ids
                    or i in rows
                    or row.get("model", tag) != tag
                    or row.get("editor", editor) != editor
                ):
                    raise ValueError(f"Unexpected record {path}/{i}")
                rows[i] = row
    if set(rows) != set(ids):
        raise ValueError(f"Incomplete journal {paths}")
    return [rows[i] for i in ids]


def check(name, s, expected):
    np.testing.assert_array_equal(pick(s), expected, err_msg=name)


def external(ids, tag, depth):
    result = {}
    for name in ("ct", "wilke", "fidal"):
        rows = records(
            [
                *P7.glob(f"{tag}_empirical_{name}*.jsonl"),
                P8 / f"localizers/{tag}_{name}.jsonl",
            ],
            ids,
            tag,
        )
        for key in {"ct": [CT], "wilke": [WILKE], "fidal": [OUT, ALL]}[name]:
            typ = "all@1" if key == ALL else "down@1"
            arrays = []
            expected = []
            for r in rows:
                if name == "fidal":
                    meta = r["metadata"]
                    v = meta["eq4_layer_scores"][typ]
                    layer = meta["eq4_picks"][typ]
                    if layer != (
                        r["layer"] if key == OUT else meta["eq4_all_at_1"]["layer"]
                    ):
                        raise ValueError("FiDAL pick mismatch")
                else:
                    v, layer = r["scores"], r["layer"]
                size = {28: 7, 32: 16, 36: 18}[depth] if key == WILKE else depth
                if set(v) != set(map(str, range(size))):
                    raise ValueError(f"Bad support {key}")
                arrays.append([v.get(str(j)) for j in range(depth)])
                expected.append(layer)
            result[key] = np.array(arrays, float)
            check(key, result[key], expected)
    return result


def baselines(ids, tag, editor, depth):
    stem = f"{tag}_{editor}"
    rows = records(
        [
            RESULTS / f"phase8_method/iter3/oprank_{stem}_empirical.jsonl",
            P8 / f"oprank/{stem}.jsonl",
        ],
        ids,
        tag,
        editor,
    )

    def score(r):
        neg = sorted(r["cotarget"], key=lambda a: -a["logp"])[:2]
        return oprank(
            projections(r["prefixes"], "pos_prefix", "coeff_op", depth),
            projections(neg, "neg_sibling", "coeff_op", depth),
        )

    s = np.stack([score(r) for r in rows])
    check(
        OP,
        s,
        [r["warm_picks"][0] if "warm_picks" in r else r["picks"][OP] for r in rows],
    )
    rows = records([ROS_PATH / f"{stem}.jsonl"], ids, tag, editor)

    def radius(row):
        p = row["pos"]

        def unit(x, sigma):
            return (
                x / sigma if p[0] > 0 and sigma > 0 and np.isfinite(sigma) else np.nan
            )

        return (
            unit(
                min(min(p[0], p[1], p[3]) - 0.5, 0.5 - row["neg_orig2_max"]),
                row["sigma_ctx"],
            ),
            unit(min(p[:3]) - 0.5, row["sigma_gen3"]),
        )

    r, g = np.moveaxis(
        np.array([[radius(r["layers"][str(j)]) for j in range(depth)] for r in rows]),
        -1,
        0,
    )
    swapped = np.array(
        [
            [radius(row["layers"][str(j)]["swapped"]) for j in range(depth)]
            for row in rows
        ]
    )
    return {OP: s, ROS: r, GEN: g}, swapped


def load():
    panels, facts, _ = development()
    ids = panels["dev100"]
    # Reuse the verifier verbatim, including bank, manifest, trajectory and ablation checks.
    verified = freeze(panels)
    canonical = json.loads((PHASE / "dsv_prod/dev100_canonical.json").read_text())[
        "placements"
    ]
    r9 = json.loads((PHASE / "r9_espe/dev100_r9_cpu.json").read_text())["placements"]
    r6 = json.loads((PHASE / "r6_blind/dev100/report_r6_blind.json").read_text())[
        "picks"
    ]
    ros = json.loads((ROS_PATH / "report_ros_verify.json").read_text())["panels"][
        "dev100"
    ]["tables"]
    scores = {}
    matches = Counter()

    def verify_picks(name, array, expected):
        check(name, array, expected)
        matches[name] += len(expected)

    for t, tag in enumerate(TAGS):
        rows = trajectories(tag)
        with np.load(PHASE / f"r8/dev100/{tag}.npz") as bank:
            index = json.loads(str(bank["meta"]))["ids"]
            phi = bank["phi_pos"]
            sigma = np.sqrt((bank["sigma_A_raw"] ** 2 + bank["sigma_B_raw"] ** 2) / 2)
        depth = phi.shape[2]
        shared = external(ids, tag, depth)
        mirrored = {}
        for e, editor in enumerate(EDITORS):
            cell = CELLS[2 * t + e]
            auxiliary, mirrored[e] = baselines(ids, tag, editor, depth)
            s = scores[cell] = {**shared, **auxiliary}
            raw = []
            for i in ids:
                row = rows[i]
                j = index.index(i)
                pos = phi[j, e]
                args = np.abs(pos[:, 0]), pos, sigma[j, e]
                m = row.m_pos[e].astype(float)
                gain = expit(m).mean(1)
                d = score_dsv(*args, gain, ablation="Nom")
                sg = score_dsv(*args, gain, ablation="NoDel")
                energy = score_espe(*args, m, row.d_sub[e], ablation="ESPE")
                with np.load(row.path) as cache:
                    ten = cache["margins" if row.pilot else "margins_k7"][
                        e, TIMES.index(10), :, -7:
                    ].astype(float)
                    drift = ten[:, 3:] - cache["m0"][-4:].astype(float)
                lds = expit(ten[:, :3]).mean(1) / (1 + np.sqrt((drift**2).mean(1)))
                ref = canonical[cell][i]
                if (
                    any(ref[k] != v for k, v in verified[cell][i].items())
                    or d.anchor != ref["Nom"]
                    or sg.anchor != ref["NoDel"]
                    or energy.anchor != r9[cell][i]["Wiki48"]["ESPE"]
                    or pick(lds) != r6[cell][i]["LDS-SFT-Nom-t10"]
                ):
                    raise ValueError(f"Canonical mismatch {cell}/{i}")
                raw.append((d.R, sg.R, energy.U, lds))
            s.update(
                zip((DSV, SG, ESPE, LDS), np.moveaxis(np.array(raw), 1, 0), strict=True)
            )
            if set(s) != set(LOCATORS) or any(
                x.shape != (100, depth) or np.isinf(x).any() for x in s.values()
            ):
                raise ValueError(f"Invalid score grid {cell}")

            for key, alias in (
                (ROS, ROS),
                (CT, CT),
                (WILKE, WILKE),
                (OP, OP),
                (OUT, "FiDAL"),
                (LDS, "LDS-SFT-Nom-t10"),
            ):
                verify_picks(key, s[key], [r6[cell][i][alias] for i in ids])
            for key, ref in ((DSV, "DSV"), (SG, "NoDel")):
                prod = geo(np.where(s[key] >= 0, s[key], np.nan), production=True)
                verify_picks(key, prod, [canonical[cell][i][ref] for i in ids])
            verify_picks(
                "DSV nominal", s[DSV], [canonical[cell][i]["Nom"] for i in ids]
            )
            verify_picks(
                ESPE, geo(s[ESPE]), [r9[cell][i]["Wiki48"]["ESPE"] for i in ids]
            )
            verify_picks(
                "LDS-SFT smoothed",
                geo(s[LDS]),
                [r6[cell][i]["LDS-SFT-t10"] for i in ids],
            )
            # The original Eq. 4 all@1 pick was already checked against both metadata fields.
            matches[ALL] += len(s[ALL])
        for e in range(2):
            s = scores[CELLS[2 * t + e]]
            np.testing.assert_array_equal(
                np.stack((s[ROS], s[GEN]), axis=2), mirrored[1 - e]
            )
            verify_picks(GEN, s[GEN], pick(mirrored[1 - e][:, :, 1]))
    if any(matches[k] != 6 * len(ids) for k in LOCATORS):
        raise ValueError("Incomplete locator replay")
    values, fixed = endpoints(ids)
    y = {c: a[..., [4, 0, 1, 2, 3]] for c, a in values.items()}
    for j, c in enumerate(CELLS):
        ref = ros[f"{TAGS[j // 2]}/{EDITORS[j % 2]}"]
        for key in (ROS, GEN):
            p = pick(scores[c][key])
            table = ref[key if key == ROS else key + "-AllL"]
            if Counter(map(str, p)) != table["layers"]:
                raise ValueError(f"ROS histogram mismatch {c}/{key}")
            np.testing.assert_allclose(
                y[c][np.arange(100), p].mean(0),
                [table[k] for k in ("H_emp", "Eff", "Gen", "Loc", "KR")],
                rtol=0,
                atol=1e-12,
            )
    audit = {
        "endpoints": sum(x.shape[0] * x.shape[1] for x in y.values()),
        "canonical_DSV_matches": matches[DSV],
        "nominal_DSV_matches": matches["DSV nominal"],
        "verified_picks": dict(matches),
        "references": "DSV and NoDel production, ESPE Wiki48 smoothed, r6 nominal LDS, ROS-Unit-AllL, OpRank, CT, WilKE and FiDAL out picks. FiDAL all uses Eq. 4 metadata. Both ROS grids match mirrored editor records exactly and both sets of layer counts and five endpoint means match ros_verify. Gen3 has no separate per-subject pick archive.",
    }
    return Panel(
        ids,
        np.array([facts[i]["metadata"]["relation_id"] for i in ids]),
        scores,
        y,
        fixed,
        audit,
    )
