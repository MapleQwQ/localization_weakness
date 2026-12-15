import inspect
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import test_phase7_empirical
import torch

from locweak.method_v8.analyze_iter3 import factorial, freeze
from locweak.method_v8.siblings_v3 import TEMPLATE, elicit, full_logp, parse, select
from locweak.model_utils import encode_completion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_phase8_iter3 import main

tiny = test_phase7_empirical.tiny


@pytest.mark.parametrize("task", ["siblings", "score", "overlap-audit", "analyze"])
@pytest.mark.parametrize("split", ["independent_eval", "calibration"])
def test_guard(task, split):
    with (
        patch("builtins.open", side_effect=AssertionError("split read")),
        pytest.raises(ValueError, match=split),
    ):
        main([task, "--split", split])


def test_completion(tiny):
    _model, tok, _ = tiny
    text = TEMPLATE.format(prompt="Spain is in", old="Europe")
    assert text.count("Fact:") == 4 and text.endswith(
        "Fact: Spain is in Europe.\nOther examples with the same answer (Europe):"
    )
    assert tuple(inspect.signature(elicit).parameters)[2:] == (
        "prompt",
        "subject",
        "original_target",
    )
    r = parse(
        tok,
        "Spain, Europe, A:B, Cuba, Cuba, Mali, Peru, Chad, Spainville, Fiji, Togo, Benin. Never",
        "Spain is in",
        "Spain",
        "Europe",
    )
    assert [x["subject"] for x in r["accepted"]] == [
        "Cuba",
        "Mali",
        "Peru",
        "Chad",
        "Fiji",
        "Togo",
    ]
    assert [x["reason"] for x in r["rejected"]] == [
        "alias_overlap",
        "matches_old_target",
        "punctuation",
        "duplicate",
        "alias_overlap",
        "capacity",
    ]


def test_logp(tiny):
    model, tok, _ = tiny
    prompt, old = "The capital of Spain is", "Madrid London"
    ids, start = encode_completion(tok, model, prompt, old)
    assert ids.shape[1] - start >= 2
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits.log_softmax(-1)
        expected = sum(
            float(logits[0, j - 1, ids[0, j]]) for j in range(start, ids.shape[1])
        )
    with patch.object(model, "forward", wraps=model.forward) as forward:
        assert full_logp(model, tok, prompt, "Spain", old) == pytest.approx(expected)
        assert torch.equal(forward.call_args.kwargs["input_ids"], ids)
    cs = [{"subject": str(i), "logp": v} for i, v in enumerate([-4, -2, -2, -1])]
    assert select(cs, "logp", 2) == [cs[3], cs[1]]
    assert select(cs[:1], "logp", 2) == cs[:1] and select([], "gen", 2) == []


def test_factorial():
    def probe(group, name, values):
        return {
            "prompt": name,
            "group": group,
            "M4": {
                str(l): dict.fromkeys(("coeff_op", "coeff_other_op", "cos_raw"), v)
                for l, v in enumerate(values)
            },
        }

    row = {"prefixes": [probe("pos_prefix", "p", [1, 1])] * 2}
    record = {}
    for bank, shift in [("category", 0), ("cotarget", 5)]:
        row[bank] = [probe("neg_sibling", str(i), [shift + i, i * i]) for i in range(3)]
        record[bank] = {
            "accepted": [{"prompt": str(i), "logp": i - 3} for i in range(3)]
        }
    picks, signals = factorial(
        row, record, {"all_layers": [0, 1], "top_mean": {"2": [0, 1]}}
    )
    for bank, shift in [("category", 0), ("cotarget", 5)]:
        np.testing.assert_equal(signals[f"{bank}/gen/K=2"], [-shift - 0.5, -0.5])
        np.testing.assert_equal(signals[f"{bank}/logp/K=2"], [-shift - 1.5, -2.5])
    assert len(picks) == 26


@pytest.mark.parametrize(
    "n,rho,gain,all_h,top_h,passes",
    [
        (45, 0.15, 0.0001, 0.5989, 0.6165, True),
        (44, 0.15, 0.01, 0.6, 0.62, False),
        (45, 0.149, 0.01, 0.6, 0.62, False),
        (45, 0.15, 0, 0.6, 0.62, False),
        (45, 0.15, 0.01, 0.5988, 0.62, False),
        (45, 0.15, 0.01, 0.6, 0.6164, False),
    ],
)
def test_freeze(n, rho, gain, all_h, top_h, passes):
    f = freeze({"gpt-j-6b": n, "llama3.1": 50, "qwen3-8B": 50}, rho, gain, all_h, top_h)
    assert f["verdict"].startswith("PROMOTE" if passes else "FALLBACK")


def test_residuals_center_only_common_ids():
    from locweak.method_v8.analyze_iter3 import correlations

    signal = np.array(
        [[1.0, 3.0, 2.0], [3.0, 2.0, 4.0], [2.0, 8.0, 5.0], [1e6, -1e6, 0.0]]
    )
    other = signal.copy()
    other[-1] = np.nan
    values = {"loc": signal.copy(), "h_score": signal.copy(), "kl_global": -signal}
    rho, mask = correlations({"category": signal, "cotarget": other}, values)
    assert mask.tolist() == [True, True, True, False]
    for endpoints in rho.values():
        for v in endpoints.values():
            np.testing.assert_allclose(v[:3], 1)
            assert np.isnan(v[3])
