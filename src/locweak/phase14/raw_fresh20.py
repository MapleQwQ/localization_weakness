"""Complete the union of raw and smoothed decisions after the M5 grid is committed."""

import json

import numpy as np

from ..dsv_prod import editors as ed
from ..dsv_prod.registry import FRESH20, ROOT, TAGS, development
from ..empirical.journal import merged
from ..phase4_utils import fingerprint
from . import dev100
from . import m5_multilayer as m5
from . import stage2 as st
from .common import CELLS, DSV, ESPE, OUT, OUTCOMES, pick
from .m3_smoothing import geo

BLOCK = ("LoRA", "UnKE-k10")
RAW = "DSV Raw (production)"
SIGNED = "DSV Raw (fair signed-translation)"
SMOOTH = "DSV Smoothed (production)"
FAIR = "DSV Smoothed (fair signed-translation)"
SCOPE = "FiDAL-Scope"
DEFAULT = "Native-Default"
HYBRID = "Native-Default + rank-one Strong-Fixed"
FFN = "FiDAL-FFN"
FB = "FiDAL-Block"


def score_choices(s):
    masked = np.where(s >= 0, s, np.nan)
    return {
        RAW: int(pick(masked)),
        SIGNED: int(pick(s)),
        SMOOTH: int(pick(geo(masked, True))),
        FAIR: int(pick(geo(s))),
    }


def choices(src):
    result = {}
    for (i, e), row in src.base.items():
        d = score_choices(st.raw_scores(row))
        picks = row["picks"]
        if d[SMOOTH] != picks["DSV"] or d[SIGNED] != row["dsv"]["ablations"]["Nom"]:
            raise ValueError("Inconsistent DSV replay")
        d.update({k: picks[k] for k in (DEFAULT, "Random", FFN)})
        if e in BLOCK:
            d[FB] = picks[FB]
        d[SCOPE] = d[FB if e in BLOCK else FFN]
        d[ESPE] = src.plans[i,]["decisions"][e]["picks"][ESPE]
        if None in d.values():
            raise ValueError("Missing decision")
        result[i, e] = d
    return result


def missing(decisions, points):
    return {
        (i, e, a) for (i, e), picks in decisions.items() for a in picks.values()
    } - points.keys()


def run(src, args):
    st.complete(src, "raw", missing(choices(src), m5.joined(src)), args)


def rows_for(tag, decisions, points):
    if missing(decisions, points):
        raise ValueError("Incomplete endpoint coverage")
    return {
        (tag, e, i): {
            arm: [points[i, e, a][k] for k in st.METRICS] for arm, a in picks.items()
        }
        for (i, e), picks in decisions.items()
    }


def scans(tag, editor):
    """Verify both generations of the canonical rank-one scan journals."""
    root = ROOT / "results"
    lock = json.loads((root / "phase8_eval/protocol_lock.json").read_text())
    model = development()[2][tag]
    rows = {}
    stem = f"{tag}_{editor.lower()}"
    for folder, name, split in (
        ("phase7_empirical", stem + "_empirical", "empirical"),
        ("phase8_eval", stem, "independent_eval"),
    ):
        path = root / folder / "scans"
        meta = json.loads((path / f"{name}.identity.json").read_text())
        if (
            meta["model"] != model
            or meta["editor"] != editor.lower()
            or meta["split"] != split
            or (folder == "phase8_eval" and meta["lock"] != fingerprint(lock))
        ):
            raise ValueError("Rank-one identity mismatch")
        for key, r in merged(path, name, ("case_id", "layer")).items():
            if key[0] in FRESH20:
                if key in rows or not r["weight_restored"]:
                    raise ValueError("Invalid rank-one endpoint")
                rows[key] = r
    return rows


def rank_rows():
    panel = dev100.load()
    rows = {}
    for t, tag in enumerate(TAGS):
        for j, e in enumerate(st.RANK):
            cell = CELLS[2 * t + j]
            verified = scans(tag, e)
            for i in FRESH20:
                ix = panel.ids.index(i)
                y = panel.y[cell][ix]
                np.testing.assert_array_equal(
                    y, [[verified[i, a][k] for k in st.METRICS] for a in range(len(y))]
                )
                s = panel.scores[cell]
                d = score_choices(s[DSV][ix])
                d[ESPE] = pick(geo(s[ESPE][ix]))
                d[SCOPE] = d[FFN] = pick(s[OUT][ix])
                d[HYBRID] = panel.fixed[cell]
                rows[tag, e, i] = {
                    **{k: y[a] for k, a in d.items()},
                    "Random": y.mean(0),
                }
    return rows


def aggregate(rows, editors):
    """Require all 60 instances per included editor, including zero outcomes."""
    table = {}
    for arm in (
        DEFAULT,
        HYBRID,
        "Random",
        FFN,
        FB,
        SCOPE,
        RAW,
        SIGNED,
        SMOOTH,
        FAIR,
        ESPE,
    ):
        group = [e for e in editors if arm != FB or e in BLOCK]
        combined = bool(set(group) & set(st.RANK))
        if (
            not group
            or (arm == DEFAULT and combined)
            or (arm == HYBRID and not combined)
        ):
            continue
        values = []
        for e in group:
            name = DEFAULT if arm == HYBRID and e not in st.RANK else arm
            values.append([rows[t, e, i][name] for t in TAGS for i in FRESH20])
        a = np.asarray(values, float)
        if a.shape != (len(group), 60, 5) or not np.isfinite(a).all():
            raise ValueError("Incomplete editor table")
        table[arm] = {
            "n": len(group) * 60,
            "missing": 0,
            "metrics": dict(zip(OUTCOMES, a.mean(1).mean(0), strict=True)),
        }
    return table


def tables(rows, combined=False):
    groups = {
        "All 7": (),
        "6 excluding KN": ("KN",),
        "6 excluding FT": ("FT",),
        "4 excluding FT, LoRA, KN": ("FT", "LoRA", "KN"),
        "5 excluding FT, LoRA": ("FT", "LoRA"),
    }
    result = {
        name: aggregate(rows, [e for e in ed.EDITORS if e not in exclude])
        for name, exclude in groups.items()
    }
    if combined:
        nine = (*st.RANK, *ed.EDITORS)
        result["All 9"] = aggregate(rows, nine)
        for exclude in (("FT", "LoRA"), ("FT", "LoRA", "KN")):
            result[f"{9 - len(exclude)} of 9 excluding " + ", ".join(exclude)] = (
                aggregate(rows, [e for e in nine if e not in exclude])
            )
    return result


def evaluate():
    rows = {}
    audit = {}
    for tag in TAGS:
        src = st.source(tag)
        d = choices(src)
        points = m5.joined(src)
        extra = st.read(src, "raw")
        src.validate(extra, missing(d, points))
        rows.update(rows_for(tag, d, points | extra))
        raw_missing = {
            (i, e, picks[arm]) for (i, e), picks in d.items() for arm in (RAW, SIGNED)
        } - src.points.keys()
        audit[tag] = {
            "raw_missing_before_m5": sorted(raw_missing),
            "raw_covered_by_m5": sorted(raw_missing & points.keys()),
            "raw_after_m5": sorted(raw_missing - points.keys()),
            "additional_smoothing": sorted(extra.keys() - raw_missing),
            "new": len(extra),
            "new_keys": sorted(extra),
            "decisions": {f"{i}/{e}": v for (i, e), v in d.items()},
        }
    rows.update(rank_rows())
    summary = tables(rows, True)
    lines = [
        "# Fresh-20 · complete endpoint comparison",
        "",
        "All groups weight editors equally. FiDAL-Block covers only LoRA and UnKE. Scope uses FFN elsewhere.",
        "ROME and AlphaEdit have no registered native default. The combined fixed comparison explicitly uses their frozen Strong-Fixed placements. Their Random value averages all layers. Other editors use registered draws.",
        "Removing FT and LoRA from nine leaves seven. The six-editor active subset also removes KN.",
    ]
    for name, table in summary.items():
        lines += [
            "",
            f"## {name}",
            "",
            "|Method|N|Missing|H|Eff|Gen|Loc|KR|",
            "|---|" + "---:|" * 7,
        ]
        for k, r in table.items():
            lines.append(
                f"|{k}|{r['n']}|0|" + "|".join(map(st.fmt, r["metrics"].values())) + "|"
            )
    st.report(
        "fresh20_complete",
        {"instances": 420, "ids": FRESH20, "audit": audit, "tables": summary},
        lines,
    )


if __name__ == "__main__":
    st.cli(run, evaluate)
