"""Pre-unblinding constants, artifact authentication and official split boundary."""

from collections import Counter
from dataclasses import asdict

from ..assets import ROOT, _counterfact_from_ids, read_json
from ..empirical import splits
from ..empirical.config import COUNTERFACT_PATH, DATA_DIR, PHASE7_MODELS, RESULTS_DIR
from ..empirical.journal import read_rows
from ..locators.lga_loc import select_lga_layer
from ..method_v8.data import SCAN_SPLIT_SHA, SelectorInput
from ..method_v8.probes import PREFIX
from ..phase4_utils import file_sha, fingerprint, freeze, norm_text
from ..types import EditRequest

OUT = ROOT / "results/phase8_eval"
DATA = ROOT / "data/phase8_eval"
SPLIT = "independent_eval"
PRIMARY = "cotarget/logp/K=2"
PREFIXES = PREFIX
SCORE = "0.5 * [R(C) + R(-B)]"
EMPTY_SPILLOVER_RANK = 0.5
EDITORS = ("rome", "alphaedit")
TOP2 = {
    "gpt-j-6b": {"rome": (0, 1), "alphaedit": (0, 1)},
    "llama3.1": {"rome": (0, 2), "alphaedit": (21, 16)},
    "qwen3-8B": {"rome": (5, 4), "alphaedit": (7, 6)},
}
LGA = {"gpt-j-6b": 1, "llama3.1": 3, "qwen3-8B": 34}
DENOM = {"gpt-j-6b": 121, "llama3.1": 349, "qwen3-8B": 376}
ALPHA, DRAWS, SEED = 0.05, 10000, 42
PAIRED = (
    ("OpRank-AllL", "CT"),
    ("OpRank-AllL", "WilKE"),
    ("OpRank-AllL", "FiDAL out@1"),
    ("OpRank-AllL", "LGA"),
    ("OpRank-Top2", "Strong-Fixed"),
    ("OpRank-AllL", "Swapped-Operator-AllL"),
    ("OpRank-AllL", "Transfer-Only-AllL"),
    ("OpRank-AllL", "Spillover-Only-AllL"),
)
SWAP_TEST = "OpRank-Top2 within-relation H_emp"

PINNED = {
    "data/phase7_empirical/splits.json": SCAN_SPLIT_SHA,
    "docs/phase8_eval_protocol_frozen.md": "85bdca15ccf284545d53302bad02430bbd03ec256beedaa70935120153176a02",
    "data/phase4/mmlu_unseen_500.json": "8533b4360f1d74d3e4e94aa4fe7107a9a1937850a560938a4edebee38740570b",
    "data/phase4/mmlu_cal_512.json": "a7a890cdb88abc82075f429f31826034a4580aed99c1fc2406cab477167f6010",
    "results/phase8_method/iter1/portfolio_gpt-j-6b_alphaedit.json": "594c20057597b5f243a7cbc3769f6670125affcfde07f0bbff42a2e599dc6aa7",
    "results/phase8_method/iter1/portfolio_gpt-j-6b_rome.json": "5a118ed37db88e20c436bfd89c5a952cb2cc296aa19fdef7c27b2d650e301d9d",
    "results/phase8_method/iter1/portfolio_llama3.1_alphaedit.json": "3c6404a1d8d5f22ef36eaaaf2339127a49a1e641e2eb4625b3963e2b3558dcc6",
    "results/phase8_method/iter1/portfolio_llama3.1_rome.json": "b4e3bef3f3d008ccd9ede438513402aabd74e7165c5b203924fb0a607f956aa2",
    "results/phase8_method/iter1/portfolio_qwen3-8B_alphaedit.json": "56d7804879330430bae672161767931f4835892659d713f269a09e14027b469a",
    "results/phase8_method/iter1/portfolio_qwen3-8B_rome.json": "efe178ca2f6985a43e0815366b5c76949b8abc0fc66d33578b08bf61faa116be",
    "results/phase7_empirical/locators/gpt-j-6b_golden_calibration.jsonl": "a1baaa86ee6c521a54187966e2c7ddf770a6543750bb8b9a12fb0d24853ac615",
    "results/phase7_empirical/locators/llama3.1_golden_calibration.jsonl": "43e0001240a2ec32f88953b25775083d445488c418995fab3de56e2733b45507",
    "results/phase7_empirical/locators/qwen3-8B_golden_calibration.jsonl": "c0f81c2d3a6b4f75e376a4b05586cadbb5914d09c0ae9ee74ead79f041228142",
    "results/phase7_empirical/cov_cache/gpt-j-6b/metadata.json": "84c3000e23ff1d28fc1610d2ed129dd56fc24526ba0bef110b1ba1bc76fa5f0e",
    "results/phase7_empirical/cov_cache/llama3.1/metadata.json": "547c330487affe1bc943f6a215b4680d110d6f401f971dc6f1e47320c81471a7",
    "results/phase7_empirical/cov_cache/qwen3-8B/metadata.json": "02f04f3d3bfbbaa4b28d4427342145e84b8f03a6b5174e51bf65138e0a1668cd",
    "src/locweak/method_v8/oprank.py": "0025b4e41fa59de0e64fe3e98f77a3b787aff2dafe0e938bb165674323cc5b42",
    "src/locweak/method_v8/siblings_v3.py": "61276e9c6b48769505f48e021a953e66a7cfd990be6b8647fa294d1f9afc666d",
    "src/locweak/method_v8/siblings_v2.py": "59df6b94c1af0e92de818110756024d0079f27e9bffe2f11fd0489d7e34045b6",
    "src/locweak/method_v8/probes.py": "26b66e910b6db8a4f2f2b54b0b283d0994b4ab0b7fef8a4f89d7329a8d1b9dd3",
    "src/locweak/method_v8/operators.py": "ef684b00795cbc1938432e4de05f3d11f78f062bde14d4e4e2670a55eb7f03f9",
    "src/locweak/method_v8/iter2_runner.py": "d62034d9568bcd4070acc244817c825859adf304acad3b947e8630a55e032749",
    "src/locweak/method_v8/analyze_iter3.py": "617064643035230d00a6438c86ff298432c11ff8d0eaa8572cd96668665acf5e",
}


def verify_hashes(root, expected):
    for name, digest in expected.items():
        if file_sha(root / name) != digest:
            raise ValueError(f"Frozen artifact hash mismatch for {name}")
    return dict(expected)


def strict_records(directory, stem, keys, expected=None):
    """Verify every committed row, including identical duplicates across shards."""
    identity = read_json(directory / (stem + ".identity.json"))
    if expected and any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Journal identity mismatch for {stem}")
    digest = fingerprint(identity)
    paths = [
        directory / (stem + ".jsonl"),
        *sorted(directory.glob(stem + "_shard*of*.jsonl")),
    ]
    result = {}
    for path in paths:
        if path.exists():
            for row in read_rows(path):
                key = tuple(row[k] for k in keys)
                if key in result or row["fingerprint"] != digest:
                    raise ValueError(f"Duplicate or stale {key} in {path}")
                result[key] = row
    return result


def strip_panel(rows, size=50):
    selectors = [SelectorInput.strip(row) for row in rows]
    if (
        len(rows) != size
        or len({norm_text(r.subject) for r in selectors}) != size
        or len({norm_text(r.id) for r in selectors}) != size
    ):
        raise ValueError("Invalid holdout size or duplicate subjects/IDs")
    for row in rows:
        for tag in PHASE7_MODELS:
            inds = row["base_correct_loc_indices"][tag]
            if (
                not inds
                or len(set(inds)) != len(inds)
                or any(
                    type(i) is not int or not 0 <= i < len(row["locality"])
                    for i in inds
                )
            ):
                raise ValueError(f"Invalid locality screen for {tag}")
    return rows, selectors


def load_holdout_panel():
    verify_hashes(ROOT, {"data/phase7_empirical/splits.json": SCAN_SPLIT_SHA})
    return strip_panel(read_json(DATA_DIR / "splits.json")[SPLIT])


def request_from(row):
    return EditRequest(
        **{k: v for k, v in row.items() if k != "base_correct_loc_indices"}
    )


def overlap_keys(rows):
    requests = [request_from(row) for row in rows]
    normalized = [splits.identities(r) for r in requests]
    return dict(
        ids={r.id for r in requests},
        subjects={r.subject for r in requests},
        prompts={
            p
            for r in requests
            for p in (r.prompt, *r.generalization_prompts, *(x for x, _ in r.locality))
        },
        normalized_ids={norm_text(r.id) for r in requests},
        normalized_subjects={s for s, _ in normalized},
        normalized_prompts=set().union(*(p for _, p in normalized)),
    )


def artifact_lock():
    hashes = verify_hashes(ROOT, PINNED)
    implementation = ROOT / "src/locweak"
    paths = [
        ROOT / "scripts/run_phase8_eval.py",
        DATA_DIR / "split_audit.json",
        *sorted((implementation / "eval_v8").glob("*.py")),
    ]
    for name in (
        "assets",
        "phase4_utils",
        "model_utils",
        "weight_guard",
        "types",
        "anchor_corpus",
        "editors/base",
        "editors/rome_editor",
        "empirical/runner",
        "empirical/fast_eval",
        "empirical/config",
        "empirical/alphaedit_editor",
        "empirical/metrics_v7",
        "empirical/splits",
        "empirical/statistics",
        "empirical/journal",
        "locators/base",
        "locators/rome_ct",
        "locators/wilke",
        "locators/fidal_loc",
        "locators/lga_loc",
        "locators/exact_kl_bank",
        "eval/mmlu_eval",
        "eval/factual_eval",
        "method_v8/analyze_iter2",
        "method_v8/data",
    ):
        paths.append(implementation / (name + ".py"))
    for tag in PHASE7_MODELS:
        for name in EDITORS:
            directory = RESULTS_DIR / "scans"
            stem = f"{tag}_{name}_calibration"
            paths.append(directory / (stem + ".identity.json"))
            paths.extend(directory.glob(stem + "*.jsonl"))
    for path in paths:
        hashes[str(path.relative_to(ROOT))] = file_sha(path)
    return dict(
        sha256=hashes,
        method=PRIMARY,
        prefixes=list(PREFIXES),
        score=SCORE,
        empty_spillover_rank=EMPTY_SPILLOVER_RANK,
        top_mean_2={
            tag: {name: list(pair) for name, pair in pairs.items()}
            for tag, pairs in TOP2.items()
        },
        lga=LGA,
        mmlu_base_correct=DENOM,
        primary_tests=[*[f"{a} vs {b}" for a, b in PAIRED], SWAP_TEST],
        seed=SEED,
        draws=DRAWS,
        alpha=ALPHA,
    )


def audit_holdout_split():
    manifest = artifact_lock()
    panels = read_json(DATA_DIR / "splits.json")
    rows, _ = strip_panel(panels[SPLIT])
    original = read_json(DATA_DIR / "split_audit.json")
    if (
        fingerprint(panels) != original["split_sha256"]
        or file_sha(COUNTERFACT_PATH) != original["corpus_sha256"]
    ):
        raise ValueError("Phase 7 manifest or corpus mismatch")
    catalog = {str(r["case_id"]): r for r in read_json(COUNTERFACT_PATH)}
    for row in rows:
        source = next(_counterfact_from_ids([row["id"]], catalog))
        if fingerprint(asdict(source)) != fingerprint(asdict(request_from(row))):
            raise ValueError(
                f"Holdout ID is misaligned with corpus request {row['id']}"
            )
    compares = {s: panels[s] for s in ("calibration", "empirical")}
    for name, path in splits.HISTORY.items():
        if file_sha(path) != original["historical_manifest_hashes"][name]:
            raise ValueError(f"Changed historical manifest {name}")
        data = read_json(path)
        ids = set(map(str, data.get("ids", []))) | set(
            map(str, data.get("eligible_case_ids", []))
        )
        ids.update(
            str(r["case_id"] if isinstance(r, dict) else r)
            for r in data.get("cases", [])
        )
        compares[name] = [
            asdict(r) for r in _counterfact_from_ids(sorted(ids), catalog)
        ]
    keys = overlap_keys(rows)
    overlaps = {
        s: {k: sorted(keys[k] & v) for k, v in overlap_keys(group).items()}
        for s, group in compares.items()
    }
    for s in ("calibration", "empirical"):
        if any(overlaps[s].values()):
            raise ValueError(f"Holdout overlaps {s}")
    for name in splits.HISTORY:
        expected = original["overlaps"][SPLIT][name]
        actual = overlaps[name]
        if (
            len(actual["normalized_subjects"]) != expected["subjects"]
            or len(actual["normalized_prompts"]) != expected["prompts"]
        ):
            raise ValueError(
                f"Historical overlap differs from Phase 7 audit for {name}"
            )
    for tag, spec in PHASE7_MODELS.items():
        profiles = strict_records(
            RESULTS_DIR / "locators", tag + "_golden_calibration", ("case_id",)
        )
        if (
            set(profiles) != {(r["id"],) for r in panels["calibration"]}
            or select_lga_layer([v["scores"] for v in profiles.values()]) != LGA[tag]
        ):
            raise ValueError(f"Frozen LGA mismatch for {tag}")
        for editor in EDITORS:
            pf = read_json(
                ROOT / f"results/phase8_method/iter1/portfolio_{tag}_{editor}.json"
            )
            pair = TOP2[tag][editor]
            if (
                pf["all_layers"] != list(range(spec.depth))
                or pf["top_mean"]["2"] != list(pair)
                or pf["strong_fixed"] != pair[0]
            ):
                raise ValueError("Frozen portfolio mismatch")
    audit = dict(
        n=len(rows),
        unique_ids=len(keys["ids"]),
        unique_subjects=len(keys["normalized_subjects"]),
        relation_sizes=dict(Counter(r["metadata"]["relation_id"] for r in rows)),
        historical_policy=original["policy"],
        overlaps=overlaps,
    )
    freeze(OUT / "split_audit_holdout.json", audit)
    freeze(OUT / "protocol_lock.json", manifest)
    return audit


def checked_lock():
    published = read_json(OUT / "protocol_lock.json")
    if published != artifact_lock():
        raise ValueError("Evaluation protocol lock changed")
    return fingerprint(published)
