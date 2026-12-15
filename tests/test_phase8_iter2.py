from dataclasses import asdict
import inspect
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

import test_phase7_empirical

from locweak.editors.rome_editor import ROMEEditor, ROMEConfig
from locweak.empirical.alphaedit_editor import (
    SingleLayerAlphaEditEditor,
    AlphaEditConfig,
)
from locweak.method_v8.analyze_iter2 import block_summary
from locweak.method_v8.data import SelectorInput, panel
from locweak.method_v8.iter2_runner import preload_factors, probe_keys
from locweak.method_v8.operators import operators
from locweak.method_v8.oprank import scores, midrank, pick
from locweak.method_v8.siblings_v2 import parse, elicit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_phase8_iter2 import main

tiny_model = test_phase7_empirical.tiny


@pytest.mark.parametrize("task", ["score", "siblings", "analyze", "overlap-audit"])
def test_panel_boundary(task):
    with pytest.raises(ValueError, match="independent_eval"):
        main([task, "--split", "independent_eval"])
    with pytest.raises(ValueError):
        panel("independent_eval")


def test_blind_input(tiny_model):
    request = SelectorInput.strip(asdict(tiny_model[2]) | {"oracle": 5})
    assert set(asdict(request)) == {
        "id",
        "prompt",
        "subject",
        "original_target",
        "target",
    }
    assert list(inspect.signature(elicit).parameters)[2:] == [
        "prompt",
        "subject",
        "original_target",
    ]


def test_midrank_and_restriction():
    np.testing.assert_equal(midrank([1, 2, 2, 3]), [0.125, 0.5, 0.5, 0.875])
    c = [[0, 3, 1, 2]] * 2
    np.testing.assert_equal(scores(c, []), (midrank(c[0]) + 0.5) / 2)
    np.testing.assert_equal(scores(c, [], "Spillover-Only"), [0.5] * 4)
    b = [[1, 2, 3, 0]]
    vector = scores(c, b)
    assert pick(vector) == 3
    assert pick(vector, [0, 1]) == 1
    assert pick(scores(np.array(c)[:, :2], np.array(b)[:, :2]), [0, 1]) == 0
    assert pick([0, 0]) == 0 and pick([0, 0], [1, 0]) == 1


def test_completion_filter(tiny_model):
    tok = tiny_model[1]
    raw = " Microsoft, “Microsoft Word”, the Microsoft Word; WINDOWS, A:B, x/y, x(z), one two three four five six seven, Excel, PowerPoint, Access, Project. Next sentence"
    r = parse(tok, raw, "Microsoft OneNote is by", "Microsoft OneNote", "Windows")
    assert r["raw_generation"] == raw
    assert [p["subject"] for p in r["accepted"]] == [
        "Microsoft Word",
        "Excel",
        "PowerPoint",
        "Access",
    ]
    assert [p["reason"] for p in r["rejected"]] == [
        "alias_overlap",
        "duplicate",
        "matches_old_target",
        "punctuation",
        "punctuation",
        "punctuation",
        "too_long",
        "capacity",
    ]
    assert (
        parse(tok, "Copper\nTin", "Missing", "Iron", "metal")["rejected"][0]["reason"]
        == "token_align_fail"
    )


@pytest.mark.parametrize("name", ["rome", "alphaedit"])
def test_preload_equivalence(tiny_model, tmp_path, name):
    m, t, raw = tiny_model
    r = SelectorInput.strip(asdict(raw))
    for l in range(2):
        torch.save(torch.diag(torch.arange(1, 25).float()), tmp_path / f"layer_{l}.pt")
        torch.save(torch.eye(24)[:, :15], tmp_path / f"null_u_layer_{l}.pt")
    editor = (
        ROMEEditor(ROMEConfig(mom2_adjustment=True, proxy_mom2_cache=str(tmp_path)))
        if name == "rome"
        else SingleLayerAlphaEditEditor(AlphaEditConfig(cov_cache_dir=str(tmp_path)))
    )
    original = operators(m, t, r, editor, range(2))
    factors = preload_factors(editor, range(2), pin=False)
    for p in tmp_path.glob("*.pt"):
        p.unlink()
    warm = operators(m, t, r, editor, range(2), factors=factors)
    for l in range(2):
        torch.testing.assert_close(original.duals[l], warm.duals[l], rtol=0, atol=0)
    probes = [
        dict(prompt="Spain is", subject_last_pos=0),
        dict(prompt="The capital of Spain", subject_last_pos=3),
        dict(prompt="The capital of Madrid is", subject_last_pos=3),
        dict(prompt="London is", subject_last_pos=0),
    ]
    from locweak.model_utils import module_hook

    calls = []
    with module_hook(m, lambda *_: calls.append(1)):
        keys = probe_keys(m, t, probes, range(2))
    assert len(calls) == 1
    for i, p in enumerate(probes):
        single = probe_keys(m, t, [p], range(2))
        for l in range(2):
            torch.testing.assert_close(keys[l][i], single[l][0])


def test_shared_id_bootstrap():
    v = np.arange(50, dtype=float)
    x = np.array([v, -v] * 3)
    assert block_summary(x, 1000) == dict(n=50, mean=0.0, ci95=[0.0, 0.0])
