"""Execute pinned upstream functions without EasyEdit's unrelated trainer imports."""
import ast
from copy import deepcopy
import io
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from locweak.assets import config
from locweak.editors.base import projection_weight
from locweak.editors.dinm_official import DINMOfficialEditor
from locweak.model_utils import device_of, freeze_model
from locweak.phase4_utils import file_sha
from locweak.types import LocalizationResult
from locweak.weight_guard import WeightGuard


def parity(net, tok, req, layer, *, steps=10):
    root = Path(config()["reference_root"])/"EasyEdit/easyeditor"
    scope = dict(torch=torch, F=F, deepcopy=deepcopy, normalize_device=lambda d: d)
    # Compile original function bodies verbatim; suppress package-level imports only.
    for path, digest in [(root/"trainer/losses.py", "8058428cefa68c07811ed6c598db339e107255a63f2af0749b328916be301fff"),
                         (root/"models/dinm/dinm_main.py", "5d3a55565c1456b2582db8c3095782386f092832f2e7b12ab4f0df7ee0c72b42")]:
        if file_sha(path) != digest:
            raise ValueError("Upstream parity source changed")
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        import __future__
        exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), scope)
    losses, kls = [], []
    edit_loss, kl_loss = scope["masked_log_probs"], scope["kl_loc_loss"]

    def capture_edit(*args, **kwargs):
        out = edit_loss(*args, **kwargs)
        losses.append(out["nll"].detach())
        return out

    def capture_kl(*args, **kwargs):
        out = kl_loss(*args, **kwargs)
        assert not out.requires_grad
        kls.append(out)
        return out

    scope.update(masked_log_probs=capture_edit, kl_loc_loss=capture_kl)
    name = projection_weight(net, layer)
    hp = SimpleNamespace(device=device_of(net), layers=[layer], rewrite_module_tmp=name, lr=5e-4,
                         weight_decay=0, kl_factor=.1, norm_constraint=False, num_steps=steps,
                         model_class=type(net).__name__)
    p, a = req.locality[0]
    request = dict(prompt=req.prompt, target_new=req.target,
                   locality={"general knowledge constraint": dict(prompt=p, ground_truth=a)})
    with WeightGuard(net, [name], allow_zero=True), freeze_model(net), redirect_stdout(io.StringIO()):
        delta = scope["execute_dinm"](net, tok, [request], hp)[name]
    param = net.get_parameter(name)
    param.grad = None
    expected = param.detach() + delta
    editor = DINMOfficialEditor(steps=steps)
    with editor.edit(net, tok, req, LocalizationResult("audit", (layer,)), allow_zero=True) as rec:
        torch.testing.assert_close(param, expected, rtol=0, atol=0)
    assert rec.weight_restored
    assert [k.item() for k in kls] == [r["benign_kl"] for r in editor.trace]
    expected_trace = [(.1*n + k).item() for n, k in zip(losses, kls, strict=True)]
    assert expected_trace == [r["loss"] for r in editor.trace]
    assert rec.cost.backward_passes == sum(l >= 1e-4 for l in expected_trace)
    return dict(case_id=req.id, initial_loss=expected_trace[0], steps=rec.cost.backward_passes,
                benign_kl_detached=True, weight_equal=True, delta_l2=rec.delta_l2)
