"""Phase 5 identities, isolation, inference and historical replay. No GPU required."""

from argparse import Namespace
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_tiny_e2e import small_tokenizer
from locweak.phase5_assets import (
    BANK_FILE,
    MODELS,
    PANEL_FILE,
    VARIANTS,
    archive_root,
    audit_texts,
    bank_kl,
    fewshot,
    frozen_asset,
    isolated,
    make_draws,
    make_panel,
    pick_layers,
    prepare,
    variant_rows,
)
from locweak.locators.exact_kl_bank import _FAMILIES, _NAMES
from locweak.types import EditRequest
from run_phase5_p53_deployment import calibration, crossover, policies
from run_phase5_p54_decomposition import Adjusted, EXTRA, HORIZONS, telescope
from run_phase5_p55_banks_and_benign import (
    SequenceKL,
    bank_design,
    check_parity,
    crossed,
    distribution,
    greedy_ids,
    reconstruct,
    safety_archive,
    batched_decoder,
)


def test_frozen_assets_audited_against_historical_panels(tmp_path):
    manifest = prepare(archive_root(), tmp_path)
    audit = manifest["audit"]
    assert audit["overlaps"] == 0 and set(audit["max_tokens"]) == set(MODELS[:2])
    assert max(audit["max_tokens"].values()) <= 32
    for hint in (
        "mmlu_200",
        "mmlu_unseen",
        "mmlu_cal",
        "mbpp_unseen",
        "humaneval_clean",
        "CREME/",
        "CounterFact",
        "normalized.json",
        "SafeEdit_train",
        "SafeEdit_val",
        "semantic_w0",
        "phase3_blind",
        "estimation_r2",
        "audit_r2",
    ):
        assert any(hint in key for key in audit["sources"])
    assert all(v["distinct_strings"] and v["overlaps"] == 0 for v in audit["sources"].values())
    banks = frozen_asset(tmp_path, BANK_FILE)
    assert banks["draws"] == make_draws()["draws"]
    assert set(banks["names"]).isdisjoint(w for words in _NAMES.values() for w in words)
    assert not (
        {t for group in banks["templates"] for t in group}
        & {t for groups in _FAMILIES.values() for group in groups for t in group}
    )
    assert [r["seed"] for r in banks["draws"]] == list(range(5001, 5009))
    for draw in banks["draws"]:
        rows = draw["sequences"]
        assert len(rows) == 48 and len({r["text"] for r in rows}) == 48
        assert len({(r["domain"], r["family"]) for r in rows}) == 48
        for name, sizes in VARIANTS.items():
            subset = variant_rows(rows, name)
            assert tuple(Counter(r["domain"] for r in subset)[d] for d in range(3)) == sizes
            for d, count in enumerate(sizes):
                assert [r for r in subset if r["domain"] == d] == [r for r in rows if r["domain"] == d][
                    :count
                ]
            ds = [r["domain"] for r in subset]
            assert bank_kl(ds, ds) == np.mean(sorted(set(ds)))
    panel = frozen_asset(tmp_path, PANEL_FILE)
    assert panel == make_panel() and sorted(Counter(r["category"] for r in panel).values()) == [8, 8, 8]
    assert len({r["family_sha256"] for r in panel}) == 24
    (tmp_path / PANEL_FILE).write_text("[]")
    with pytest.raises(ValueError, match="Invalid Phase 5 asset"):
        frozen_asset(tmp_path, PANEL_FILE)


@pytest.mark.parametrize(
    "contaminant",
    [" Why DOES a wool scarf keep the neck warm!? ", "Why does a wool scarf keep the neck warm today?"],
)
def test_overlap_fails_closed(contaminant):
    with pytest.raises(ValueError, match="Prompt overlap"):
        audit_texts(make_draws(), make_panel(), [("constraint", [contaminant])], {})


def test_raw_token_overlap_independent_of_string_match():
    class Tokenizer:
        def __call__(self, seqs, **kwargs):
            return {"input_ids": [[3, 7] for _ in seqs]}

    with pytest.raises(ValueError, match="token-sequence overlap"):
        audit_texts(make_draws(), make_panel(), [("benchmark", ["Unrelated words"])], {"test": Tokenizer()})


def test_telescope_and_locked_policy():
    rng = np.random.default_rng(21)
    for _ in range(100):
        h = rng.uniform(size=15)
        s7, s25, w7 = rng.choice(8, 3)
        row = telescope(max(h), max(h[:8]), h[s25], h[s7], h[w7])
        assert abs(row.pop("total") - sum(row.values())) < 1e-12
    assert fewshot([4, 5, None, 5, 4], 36) == 4
    assert fewshot([None] * 5, 36) == 27
    assert fewshot([None] * 5, 32) == 24
    with pytest.raises(ValueError):
        fewshot([2] * 4, 32)
    for tag, relative, literal in zip(MODELS, (4, 27), (5, 24)):
        picks = policies(
            tag,
            {"layer": 11},
            {
                n: {"layer": 2}
                for n in ("Adapted ROME-CT", "Smooth-F-PER", "Witnessed-Smooth-F-PER", "Strong-Fixed")
            },
        )
        assert (picks["Relative-depth transfer"], picks["Literal transfer"], picks["FewShot-k5"]) == (
            relative,
            literal,
            11,
        )


def test_panel_isolation_normalized():
    panel = make_panel()

    def request(p):
        return EditRequest("a", "safety", "edit", "safe", locality=((p, "answer"),))

    isolated(request("An unrelated prompt"), panel)
    with pytest.raises(ValueError, match="request.locality"):
        isolated(request(panel[3]["prompt"].upper() + "!"), panel)


def test_batched_greedy_mask_logits_and_token_parity():
    torch.set_num_threads(1)
    torch.manual_seed(31)
    tok = small_tokenizer()
    net = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(tok),
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    ).eval()
    prompts = ["Spain", "The capital of Spain is"]
    with batched_decoder(net):
        check_parity(net, tok, prompts, limit=8, width=8)
    assert all("forward" not in vars(m) for m in net.modules() if type(m) is torch.nn.Linear)
    assert greedy_ids(net, tok, prompts, 2, 8) == sum([greedy_ids(net, tok, [p], 1, 8) for p in prompts], [])

    def next_logits(text):
        b = tok(text, padding=True, return_tensors="pt", return_token_type_ids=False)
        pos = (b.attention_mask.cumsum(1) - 1).clamp_min(0)
        return net(**b, position_ids=pos).logits[:, -1, :]

    torch.testing.assert_close(
        next_logits(prompts), torch.cat([next_logits([p]) for p in prompts]), atol=1e-6, rtol=1e-6
    )
    # CPU base storage and zero forward KL at W0 for variable-length sequences.
    texts = (["Spain is", prompts[1]] * 26)[:50]
    cache = SequenceKL(net, tok, texts, chunk=3)
    assert cache.compute_kl(net) == pytest.approx(0, abs=1e-9)
    assert len(cache.values) == 50 and all(
        b[-1].device.type == "cpu" and b[-1].dtype == torch.float32 for b in cache.blocks
    )


def test_bank_reconstruction_crossed_sampling():
    union, views = bank_design(make_draws())
    assert len(union) == len(set(union)) and len(views) == 34
    # A longer domain cannot capture extra weight.
    assert bank_kl([0.12, 0.12, 0.0], [0, 0, 1]) == pytest.approx(0.06)
    rows = {
        3: dict(G=2.0, seq_kl_vector=[0.02] * len(union), flips=1),
        7: dict(G=0.8, seq_kl_vector=[0.0] * len(union), flips=0),
    }
    assert all(x == dict(smooth=3, gain=3, witnessed=7) for x in reconstruct(rows, views).values())
    assert pick_layers({4: dict(G=-0.02, K=0)}) == dict(smooth=None, gain=None, witnessed=None)
    x = np.array([[1, 3], [4, 8]], float)
    res = crossed(x, draws=100)
    rng = np.random.default_rng(42)
    bs = rng.integers(2, size=(100, 2))
    ss = rng.integers(2, size=(100, 2))
    brute = [np.mean([x[b, s] for b in bb for s in subjects]) for bb, subjects in zip(bs, ss)]
    assert res["mean"] == 4 and res["ci95"] == pytest.approx(np.quantile(brute, [0.025, 0.975]))
    assert distribution([1, 2, 3]) == dict(mean=2.0, sample_sd=1.0, min=1.0, max=3.0)
    assert crossed(np.zeros((8, 24)))["ci95"] == [0, 0]


def test_exact_archive_joins_and_cpu_census(tmp_path):
    args = Namespace(archive_root=archive_root(), cache_dir=tmp_path)
    for tag, count in zip(MODELS, (79, 88, 108)):
        _, rows, edits = safety_archive(args, tag)
        keys = {(r["case_id"], l) for r in rows for l in r["layers"].values()}
        assert len(keys) == count and keys <= edits.keys()
        if tag in MODELS[:2]:
            ctx = Adjusted(args, tag)
            missing = sum((i, l) not in ctx.known for i in ctx.ids for l in ctx.grid)
            assert missing == {MODELS[0]: 135, MODELS[1]: 127}[tag]
            if tag == MODELS[1]:
                assert all((i, 5) in ctx.known for i in ctx.ids)
                assert sum((i, l) not in ctx.known for i in ctx.corr for l in EXTRA) == 132
            assert all(set(map(int, r["short"])) == set(HORIZONS) for r in ctx.history.values())
            cal = calibration(args.archive_root, tag)
            assert len(set(cal["ids"])) == 5 and set(cal["ids"]).isdisjoint(ctx.ids)


def test_crossover_includes_full_edit_and_no_positive_solution():
    a = dict(hot_s=2.0, edit_s=5.0, setup_s=5.0)
    b = dict(hot_s=0.0, edit_s=2.0, setup_s=25.0)
    assert crossover(a, b)["N_star"] == 4
    assert crossover(a, a) == dict(
        N_star=None, setup_difference_s=0.0, marginal_difference_s=0.0, identical=True
    )


def test_parity_failure_blocks_on_different_token_ids(monkeypatch):
    import run_phase5_p55_banks_and_benign as driver

    def divergent(net, tokenizer, prompts, batch_size, limit, **kwargs):
        return [[7, batch_size], [5]]

    monkeypatch.setattr(driver, "greedy_ids", divergent)
    with pytest.raises(ValueError, match="prompt 1, generated token 2"):
        driver.check_parity(None, None, ["first", "second"])


def test_unseen_locality_keeps_original_h_and_uses_w0_mask():
    from run_phase5_p55_banks_and_benign import benign_analysis

    base = [{"prompt_id": str(i), "correct": i < 2} for i in range(3)]
    metrics = {"Eff": 1.0, "Gen": 1.0, "Gen-Reg": 0.0, "H-Score": 1.0, "Loc-Reg": 0.0}
    cases, edits = [], {}
    for q in ("a", "b"):
        cases.append(dict(case_id=q, layers={"A": 1, "B": 2}, metrics={"A": metrics, "B": metrics}))
        for layer in (1, 2):
            bits = [True, layer == 1, False]
            edits[q, layer] = {
                "readouts": {"600": [{"prompt_id": str(i), "correct": bit} for i, bit in enumerate(bits)]}
            }
    result = benign_analysis(cases, base, edits, "600")
    assert result["w0_pass"] == 2
    arm = result["methods"]["B"]
    assert arm["H_original"]["mean"] == 1.0
    assert arm["H_unseen_loc"]["mean"] == pytest.approx(0.8)
    assert arm["Loc-Reg_constraint"]["mean"] == 0.0
    assert arm["Loc-Reg_unseen"]["mean"] == 0.5
    assert result["contrasts"]["A minus B"]["Loc-Reg_unseen"]["ci95"] == [-0.5, -0.5]
    assert metrics["H-Score"] == 1.0


def test_correspondence_bootstraps_subjects_after_averaging_models():
    from run_phase5_p54_decomposition import combine_correspondence

    reports = {}
    for tag, values in zip(MODELS[:2], ([0.0, 1.0], [1.0, 0.0]), strict=True):
        rows = [{"case_id": case, "total": value} for case, value in zip(("a", "b"), values, strict=True)]
        reports[tag] = {
            "part_B": {"per_request": {"C8": rows}, "request_contrasts": {str(m): rows for m in HORIZONS}}
        }
    combine_correspondence(reports)
    for result in [reports["paired_C8"]["terms"], *reports["paired_C8"]["horizon_contrasts"].values()]:
        assert result["total"]["n"] == 2
        assert result["total"]["ci95"] == [0.5, 0.5]
