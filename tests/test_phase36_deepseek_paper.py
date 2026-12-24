"""CPU-only tests. Historical archives are always opened read-only."""

import hashlib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from locweak.assets import read_json
from locweak.phase4_utils import fingerprint, norm_text
from locweak.phase16_eval.r_rome_upstream import RROMEUpstreamEditor
from locweak.phase28_fixed.common import STATIC
from locweak.phase35_deepseek.run_external_locators import make_locator
from locweak.phase36_deepseek_paper import analyze_empirical as emp
from locweak.phase36_deepseek_paper import analyze_evaluation as ev
from locweak.phase36_deepseek_paper import config as c
from locweak.phase36_deepseek_paper import emp50_prepare as prep
from locweak.phase36_deepseek_paper import run_diagnostics_replay as diag
from locweak.phase36_deepseek_paper import run_eval_forward_replay as replay
from locweak.phase36_deepseek_paper import run_missing_endpoints as ep
from locweak.phase36_deepseek_paper.run_efficiency_deepseek import factor_sizes
from locweak.phase36_deepseek_paper.run_emp50_locators import locator
from locweak.phase36_deepseek_paper.run_emp50_scan import scan_jobs
from locweak.types import EditRequest


@pytest.fixture(scope="module", autouse=True)
def unchanged_history():
    def snapshot():
        paths = set(c.PINS)
        for name in (
            "paper_ACL",
            "src/locweak",
            "data/phase7_empirical",
            "data/phase35_deepseek",
            *(
                f"results/phase{x}"
                for x in (
                    "7_empirical",
                    "16_formal",
                    "21_oprank",
                    "28_fixed",
                    "34_pilot",
                    "35_deepseek",
                )
            ),
        ):
            paths.update(
                p
                for p in (c.ROOT / name).rglob("*")
                if p.is_file()
                and "__pycache__" not in p.parts
                and "phase36_deepseek_paper" not in p.parts
            )
        return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}

    before = snapshot()
    yield
    assert before == snapshot()
    c.verify_frozen()


def test_pins_and_paths(monkeypatch):
    assert c.MODELS == ("deepseek-llm-7b-base", "llama3.1", "qwen3-8B")
    assert list(c.DEPTHS.values()) == [30, 32, 36]
    assert c.FIXED_LAYERS == {"rome": 5, "alphaedit": 6, "r_rome": 5}
    assert len(c.verify_frozen()) == 4
    assert c.PINS[c.OPRANK].startswith("6a9e9e04")
    assert c.PINS[c.ds.BANK_MANIFEST].startswith("f306e2a3")
    assert c.MANIFEST.parent == c.ROOT / "data/phase36_deepseek_paper"
    assert all(
        p.is_relative_to(c.ROOT / "results/phase36_deepseek_paper")
        for p in (c.DIAG, c.EFF, ep.PLAN, ep.EP, c.EMP, replay.CTRL, replay.RR_PATH)
    )
    monkeypatch.setitem(c.PINS, c.OPRANK, "stale")
    with pytest.raises(ValueError, match="Frozen"):
        c.verify_frozen()


def test_journal_torn_tail_and_reshard():
    c.OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=c.OUT) as tmp:
        root = Path(tmp)
        args = SimpleNamespace(shard_idx=0, num_shards=2)
        with c.journal(root, "scan_llama3.1", "id", args) as (seen, commit):
            assert not seen
            commit("a", case_id="a")
            with pytest.raises(ValueError, match="Duplicate"):
                commit("a")
            with pytest.raises(ValueError):
                commit("bad", metric=float("nan"))
        path = next(root.glob("*.jsonl"))
        with path.open("ab") as f:
            f.write(b'{"broken"')
        with c.journal(root, "scan_llama3.1", "id", args) as (seen, commit):
            assert list(seen) == ["a"]
            commit("b")
        args.num_shards = 1
        with c.journal(root, "scan_llama3.1", "id", args) as (seen, _):
            assert set(seen) == {"a", "b"}
        with pytest.raises(ValueError, match="Stale"):
            c.collect(root, "scan_llama3.1", "changed")


def test_backtrack_normalized_subject():
    def req(cid, s):
        return EditRequest(cid, "factual", "p", subject=s)

    pool = {
        "A": [req("1", "shared"), req("2", "free")],
        "B": [req("3", "Shared!"), req("4", "blocked")],
    }
    slots = [(7, "A"), (3, "B")]
    found = prep.allocate(slots, pool, {"blocked"})
    assert [found[i].id for i, _ in slots] == ["2", "3"]
    assert prep.allocate(slots, pool, {"blocked", "free"}) is None


def test_real_reserve_and_synthetic_screening():
    pool, old, counts = prep.reserve()
    splits = read_json(c.SPLITS)
    original = [prep.request(r) for r in splits["empirical"]]
    blocked = {norm_text(r["subject"]) for split in splits.values() for r in split}
    blocked.update(
        norm_text(r["subject"])
        for bank in read_json(c.ds.BANK_MANIFEST)["cf_banks"].values()
        for r in bank
    )
    prompts = set().union(
        *(
            prep.splits.identities(prep.request(r))[1]
            for name in ("calibration", "independent_eval")
            for r in splits[name]
        )
    )
    assert len(pool["P937"]) == 5 and len(pool["P30"]) >= 43
    candidates = []
    for rel in ("P937", "P30"):
        candidates.extend(pool[rel])
        assert pool[rel] == sorted(
            pool[rel],
            key=lambda r: hashlib.sha256(
                f"Phase36-EMP50-v1|{rel}|{r.id}".encode()
            ).digest(),
        )
        for r in pool[rel]:
            assert norm_text(r.subject) not in blocked
            assert not prompts.intersection(prep.splits.identities(r)[1])
            assert all(s[r.id]["reason"] == "valid" for s in old.values())
    failed = {
        "13196": "neighborhood",
        "21411": "rewrite",
        pool["P937"][0].id: "rewrite",
    }
    screen = {
        r.id: {"reason": failed.get(r.id, "valid"), "base_correct_loc_indices": [0]}
        for r in original + candidates
    }
    panel = prep.assemble(original, screen, pool, old, counts, {})
    assert set(panel["replacement_ids"]) == {pool["P937"][1].id, pool["P30"][0].id}
    assert all(
        r["id"] == o.id or o.id in failed for o, r in zip(original, panel["empirical"])
    )
    assert all(
        set(r["base_correct_loc_indices"]) == set(c.MODELS) for r in panel["empirical"]
    )
    h = panel.pop("manifest_hash")
    assert fingerprint(panel) == h
    screen["13196"]["reason"] = "valid"
    assert (
        len(prep.assemble(original, screen, pool, old, counts, {})["replacement_ids"])
        == 1
    )


@pytest.mark.parametrize(("tag", "count"), list(zip(c.MODELS, (3000, 128, 144))))
def test_balanced_incremental(tag, count):
    panel = {"empirical": [{"id": i} for i in range(50)], "replacement_ids": [7, 21]}
    shards = [list(scan_jobs(panel, tag, i, 8)) for i in range(8)]
    assert len({j[0] for s in shards for j in s}) == sum(map(len, shards)) == count
    assert max(map(len, shards)) - min(map(len, shards)) <= 2
    assert all([j[3] for j in s] == sorted(j[3] for j in s) for s in shards)
    assert isinstance(c.make_editors(tag)["r_rome"], RROMEUpstreamEditor)
    wilke = locator(tag, "wilke")
    hp = wilke.rome.hparams
    assert wilke.scanning_ceiling == c.DEPTHS[tag] // 2
    assert (hp.v_num_grad_steps, hp.v_weight_decay, hp.mom2_ridge) == (20, 0.5, 0.01)
    assert hp.proxy_mom2_cache == str(c.cov_dir(tag))
    assert len(factor_sizes(tag)["rome"]["layer_bytes"]) == c.DEPTHS[tag]


def test_separate_bench_protocol():
    hp = make_locator("wilke").rome.hparams
    assert (hp.v_num_grad_steps, hp.v_weight_decay) == (25, 0.001)
    rows = c.ds.load_dataset_payload("wiki_cf")
    assert "wiki_cf_161" in [r["case_id"] for r in rows["test"][:20]]
    assert rows["test"][20]["case_id"] == "wiki_cf_598"
    assert len(rows["cal"]) == 20


def test_static_regret_and_direct_interaction():
    h = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert emp.static_regret(h, h[:, 0]) == pytest.approx(0)
    assert emp.static_regret(h, h[:, 1]) == pytest.approx(0.1)
    assert emp.static_regret(h, h.max(1)) == pytest.approx(-0.3)
    assert np.allclose(emp.direct_interaction(h, h[:, ::-1], 0, 1), [1.6, -1.2])
    assert emp.rank_stability(h, 1)["rank"] == 2


def test_matching_algebra():
    matrix = np.array(
        [[1.0, 0, 1, 0], [0.1, 0.3, 0.1, 0.3], [0, 0.2, 0, 0.2], [0.6, 0.8, 0.6, 0.8]]
    )
    for groups, n in ((np.zeros(4), 4), (np.array([1, 1, 2, 2]), 2)):
        result = emp.decomposition(matrix, 0.2, groups)
        for v in result.values():
            assert v["total"] == pytest.approx(matrix.trace() / 4 - 0.2)
            assert v["matching"] + v["preference"] == pytest.approx(v["total"])
        assert result["leave_self_out"]["matching"] == pytest.approx(
            result["ordinary"]["matching"] * n / (n - 1)
        )
    assert emp.contrast_bootstrap([matrix, -matrix], True, 100)[
        "plugin_ci95"
    ] == pytest.approx([0, 0])


def test_integer_tie_and_vote_parity():
    a = replay.integer_tie([None, 1.0, np.nextafter(1.0, 2.0), 0.0])
    assert (a["integer_layer"], a["integer_ties"]) == (1, 2)
    assert not a["valid_mask"][0]
    with pytest.raises(ValueError):
        replay.integer_tie([None])
    full = {"bank_picks": [0] * 20, "selected_layer": 0}
    replay.check_votes(full, {"picks": [0] * 20, "selected_layer": 0})
    with pytest.raises(ValueError):
        replay.check_votes(full, {"picks": [0] * 19 + [1], "selected_layer": 0})


def test_transfer_only_inference():
    keys = [("x", str(i)) for i in range(4)]
    x = np.broadcast_to(np.arange(10.0)[:, None, None], (10, 4, 2)).copy()
    x[:, 0, :] = np.nan
    out = ev.transfer_stability(keys, x, x - 0.1)
    assert out[STATIC]["mean"] == 4.5
    assert out[STATIC]["sd"] == pytest.approx(np.std(np.arange(10.0), ddof=1))
    assert out["full_minus_transfer"]["delta"] == pytest.approx(0.1)
    assert out["full_minus_transfer"]["n_subjects"] == 3
    assert all(t["family_size"] == 10 for t in out["by_bank"].values())
    with pytest.raises(ValueError):
        ev.transfer_stability(keys, x[:9], x[:9])


def test_missing_plan_dedup():
    a, b, d = [("zsre", c.DEEP, "rome", "case", i) for i in range(3)]
    jobs, counts = ep.deduplicate({"one": [a, a, b], "two": [b, d]}, {a})
    assert jobs == [b, d]
    assert counts["one"] == {
        "requested": 3,
        "unique": 2,
        "already_cached": 1,
        "new_unique": 1,
        "overlap": 0,
    }
    assert counts["two"]["overlap"] == counts["two"]["new_unique"] == 1
    assigned = ep.assignments(jobs, 3)[f"{c.DEEP}_primary"]
    assert sorted(map(len, assigned)) == [0, 0, 2]


def test_historical_deepseek_diagnostics():
    choices, cache = ep.deep_cache()
    assert len(cache) == 19143
    assert len(set(ep.swap_jobs(choices)) - cache.keys()) == 10679
    assert (
        sum(
            len(ids)
            for ds, v in choices.items()
            for ids in ep.strata(ds, v["rome"]).values()
        )
        == 821
    )
    checks = ev.deep_checks({c.DEEP: choices}, cache)
    for ds, share, delta in (
        ("cf_sealed", 77.28, 0.3045),
        ("cf_confirm", 81.62, 0.3001),
    ):
        assert checks[ds]["late_pct"] == pytest.approx(share, abs=0.005)
        assert checks[ds]["direct_L2_L7"]["delta"] == pytest.approx(delta, abs=0.00005)
    jobs = diag.discrepancies()
    assert len(jobs) == 15 and jobs[0][0][2:] == ("rome", "wiki_recent_733", 2)


def test_audit_and_divergence():
    row = {
        "original_aliases": ["New York"],
        "case_id": "x",
        "dataset": "zsre",
        "prompt": "p",
    }
    x = diag.audit(row, "-- New York.")
    assert x["normalized"] and x["substring"] and not x["strict"]
    x = diag.audit(row, "The city of New York")
    assert x["substring"] and not x["normalized"]
    assert diag.divergence(
        {"tokens": [1, 2], "top2_margin": [0.4, 0.2]},
        {"tokens": [1, 3], "top2_margin": [0.2, 0.1]},
    ) == {"index": 1, "tokens": [2, 3], "margins": [0.2, 0.1]}
    assert diag.digest(torch.ones(2, dtype=torch.bfloat16)) != diag.digest(
        torch.zeros(2, dtype=torch.bfloat16)
    )


def test_plan_b_recomputed_from_archived_endpoints():
    parity = ev.historical_parity()
    for cohort in ev.COHORTS:
        assert parity[cohort]["checked"] == 110
        assert parity[cohort]["max_error"] <= 1e-12


def test_replay_keeps_batch_order_and_recomputes_target(monkeypatch):
    batches = []
    targets = []
    engine = object.__new__(replay.Replay)
    engine.model = engine.tok = None
    engine.depth = 3

    def capture(model, tok, pairs, depth):
        batches.append(pairs)
        return torch.tensor(
            [[[i + 1.0, float(len(q))] for i in range(depth)] for _, q in pairs]
        )

    def w0(model, tok, req, layers):
        targets.append(req.target)
        return {"keys": {i: [torch.tensor([1.0, 1.0])] * 3 for i in layers}}

    def ae(model, tok, req, layers):
        return {"keys": {i: torch.tensor([1.0, 1.0]) for i in layers}}

    engine.editors = {
        "rome": SimpleNamespace(w0_cache=w0),
        "alphaedit": SimpleNamespace(w0_cache=ae, hparams=SimpleNamespace(l2=10)),
    }
    engine.factors_for = lambda l: (torch.eye(2), torch.eye(2))
    monkeypatch.setattr(replay, "capture_keys_all_layers", capture)
    bank = [
        {"subject": str(i), "prompt": f"Hello {i}", "case_id": str(i), "target": "new"}
        for i in range(20)
    ]
    result, contexts = engine.bank(bank, c.PRIMARY)
    assert list(map(len, batches)) == [24, 24, 12]
    for ed in c.PRIMARY:
        assert len(result[ed][replay.TRANSFER]["bank_picks"]) == 20
    vectors, errors = engine.vectors(bank[:9], contexts)
    other = engine.vectors(bank[:9], contexts, True)
    assert targets[-9:] == ["__PLACEHOLDER__"] * 9
    assert list(map(len, batches[3:])) == [24, 3, 24, 3]
    for cid, v in vectors.items():
        assert v["rome"] == other[cid]["rome"]
        assert v["alphaedit"] == other[cid]["alphaedit"]
        assert len(v["r_rome"]["S"]) == 3
    assert np.max(errors["same_key"]) < 1e-6


def test_zsre_strata_follow_request_axis(monkeypatch):
    ds = "zsre_confirm"
    rows = c.ds.load_dataset_payload(ds)["test"]
    keys = [(ds, r["case_id"]) for r in rows]
    base = np.full((200, 6, 5), 0.6)
    methods = ("Fixed", STATIC, ev.DYNAMIC)
    arr = {m: base.copy() for m in methods}
    arr[ev.DYNAMIC][:, :, 4] = 0.7
    banks = {m: np.stack([arr[m]] * 10) for m in (STATIC, ev.DYNAMIC)}
    panel = ev.p35.Panel(keys, arr, banks)
    policy = {
        m + suffix: int(m == ev.DYNAMIC) * 5
        for m in methods
        for suffix in ["", *["/" + b for b in c.ds.BANK_IDS]]
    }
    choices = {
        m: {ds: {e: {cid: policy for _, cid in keys} for e in c.PRIMARY}}
        for m in c.MODELS
    }
    monkeypatch.setattr(ev.ref, "DRAWS", 20)
    results = ev.zsre({ds: panel}, choices)
    assert results["original"][STATIC]["n"] == 1200
    matched = results["matched_10"]
    assert matched[STATIC]["n"] == 12000
    assert matched["strata"]["one_word"]["n_subjects"] == 97
    assert matched["strata"]["multi_word"]["delta"] == pytest.approx(0.1)
    assert matched["transitions"]["L0-1/early_to_later"]["n"] == 12000


def test_rrome_endpoint_remap_and_skip(monkeypatch):
    ds = "zsre_confirm"
    cid = c.ds.load_manifest()["datasets"][ds]["valid"][0]
    stem = f"{c.DEEP}_r_rome"
    args = SimpleNamespace(
        model=c.DEEP, device="cpu", editor_group="r_rome", num_shards=1, shard_idx=0
    )
    job = (ds, c.DEEP, "r_rome", cid, 5)
    plan = {"num_shards": 1, "jobs": [job], "assignments": ep.assignments([job], 1)}
    calls = []

    @contextmanager
    def edit(model, tok, req, loc, **kwargs):
        assert kwargs == {"device_snapshot": True, "allow_zero": True}
        assert req.metadata["dataset"] == ds and req.metadata["_w0_rome_cache"] == [5]
        calls.append(loc.selected_layers)
        record = SimpleNamespace(
            delta_l2=1.0, cost=SimpleNamespace(time_s=0.1), weight_restored=False
        )
        yield record
        record.weight_restored = True

    def evaluate(model, tok, row, indices, base_loc_outputs):
        assert row["dataset"] == "zsre" and base_loc_outputs
        return {"eff": 1, "gen": 1.0, "loc": 1.0}

    editor = SimpleNamespace(edit=edit, w0_cache=lambda model, tok, req, layers: layers)
    panel = SimpleNamespace(
        prepare_layer=lambda model, l: None,
        evaluate_kr=lambda model, edited_layer: (1.0, 204, 204),
    )
    monkeypatch.setattr(c, "panel_for", lambda *args: panel)
    monkeypatch.setattr(c, "make_editors", lambda tag: {"r_rome": editor})
    monkeypatch.setattr(c, "load_model", lambda *args: (None, None))
    monkeypatch.setattr(ep.old, "evaluate_post_edit_unified", evaluate)
    c.OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=c.OUT) as tmp:
        monkeypatch.setattr(ep, "EP", Path(tmp))
        ep.execute(args, plan, "digest")
        ep.execute(args, plan, "digest")
        assert calls == [(5,)]
        record = next(iter(c.collect(Path(tmp), stem, "digest").values()))
        assert (
            record["dataset"] == ds
            and record["weight_restored"]
            and record["h_score"] == 1.0
        )


def test_abba_runs_use_one_tensor(monkeypatch):
    w = torch.zeros(3)
    row = next(
        r
        for r in c.ds.valid_rows(c.ds.load_manifest(), "wiki_recent")
        if r["case_id"] == "wiki_recent_733"
    )
    job = (("wiki_recent", c.DEEP, "rome", row["case_id"], 2), 0.9, 0.0, 0.5, 0.96)
    order = []

    @contextmanager
    def edit(*args, **kwargs):
        order.append("edit")
        w.fill_(1.0)
        yield SimpleNamespace(weight_restored=True, delta_l2=0.5)
        w.zero_()

    def decode(model, tok, prompts):
        assert (w == 1).all()
        order.append(len(prompts))
        return {k: {"tokens": [1], "text": "x", "top2_margin": [0.1]} for k in prompts}

    monkeypatch.setattr(diag, "decode", decode)
    monkeypatch.setattr(c, "weight", lambda *args: w)
    result = diag.replay_one(None, None, SimpleNamespace(edit=edit), job, row)
    a, b = map(len, diag.layouts(row))
    assert order == ["edit", a, b, b, a] + [1] * a
    assert result["weight_restored"] and result["edited_sha256"] != result["w0_sha256"]
