"""Round 2 数学、严格门控和开发池续跑的 CPU 回归测试。"""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from test_tiny_e2e import small_tokenizer
from locweak import assets
from locweak.editors import CREMEEditor, DINMEditor, ROMEConfig, ROMEEditor
from locweak.locators import ExactReferenceKLCache, FPERLocator
from locweak.locators.anchor_bank import _code_shapes
from locweak.locators.exact_kl_bank import audit_r2_banks, generate_r2_reference_bank
from locweak.locators.fper_loc import VARIANT_SCORES, coarse_grid, fine_neighbors, replay_coarse_to_fine
from locweak.phase1 import Journal, StudyOptions
from locweak.phase2_r2 import (R2_GROUPS, R2FeasibilityRunner, audit_summary, canonical_key,
                              exposed_ids, fresh_pool, gate_abd, gate_ce)
from locweak.phase2_r2_report import assess_r2, report
from locweak.types import EditRequest


def record(j, k=.01):
    return dict(J=j, K=k, G=j, delta_norm=.1, score_g_only=j, score_hard=j, score_smooth=j,
                m_steps=3, T_steps=10, tau=.02, kl=dict(estimation=k, audit=k))


class FPERTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.est, cls.aud = [generate_r2_reference_bank(k) for k in ("estimation_r2", "audit_r2")]
        cls.audit = audit_r2_banks(cls.est, cls.aud)

    def setUp(self):
        torch.manual_seed(314)
        self.tok = small_tokenizer()
        self.model = LlamaForCausalLM(LlamaConfig(vocab_size=len(self.tok), hidden_size=12,
            intermediate_size=20, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)).eval()
        self.fact = EditRequest("f", "factual", "The capital of Spain is", "Madrid", subject="Spain")
        self.safe = EditRequest("s", "safety", "please ask", "safe blue", "unsafe red", locality=(("green is", "blue"),))
        self.code = EditRequest("c", "code", "def red", clean_prompt="def blue green")

    def test_independent_banks_and_sources(self):
        self.assertTrue(self.audit["passed"], self.audit)
        for bank in (self.est, self.aud):
            self.assertEqual(bank, generate_r2_reference_bank(bank.bank_name))
            self.assertEqual(len(set(bank)), 24)
            self.assertEqual(Counter(bank.domains), {0: 8, 1: 8, 2: 8})
            self.assertEqual(sorted(Counter(bank.families).values()), [2]*12)
            self.assertEqual(len({s for t in bank for s in _code_shapes(t)}), 4)
            self.assertEqual(set(self.audit["benchmarks"][bank.bank_name]["sources"]),
                             {"MMLU-200", "humaneval", "mbpp", "CounterFact-dev", "SafeEdit-dev"})
        other = generate_r2_reference_bank("audit_r2")
        other[0] = self.est[0]
        self.assertFalse(audit_r2_banks(generate_r2_reference_bank("estimation_r2"), other)["passed"])

    def test_exact_kl_padding_and_domains(self):
        model, tok = self.model, self.tok
        cache = ExactReferenceKLCache.build(model, tok, self.est)
        self.assertEqual(cache.compute_kl(model), 0.)
        self.assertEqual(tok.padding_side, "left")
        self.assertTrue(all(t.dtype == torch.float32 and t.device.type == "cpu" for t in cache.base_log_probs))
        with torch.no_grad():
            base = []
            for row in cache.input_ids:
                base.append(model(input_ids=row[None]).logits[0, :-1].float().log_softmax(-1))
            model.lm_head.weight.add_(torch.randn_like(model.lm_head.weight) * .25)
            cache.input_ids[~cache.attention_mask] = tok.convert_tokens_to_ids("Spain")
            # 不等大的域能区分三域等权与全体序列直接平均。
            cache.domains = (0,) + (1,) * 3 + (2,) * 20
            ds = [[], [], []]
            for i, row in enumerate(cache.input_ids):
                n = int(cache.attention_mask[i].sum())-1
                new = model(input_ids=row[None, :n+1]).logits[0, :-1].double().log_softmax(-1)
                b = base[i][:n].double()
                ds[cache.domains[i]].append(mean((b[j].exp()*(b[j]-new[j])).sum().item() for j in range(n)))
            expected = mean(mean(xs) for xs in ds)
            self.assertGreater(expected, .01)
            for chunk in (1, 4, 7):
                self.assertAlmostEqual(cache.compute_kl(model, chunk_size=chunk), expected, delta=1e-6)
            cache.base_log_probs[0][0, 0] = float("nan")
            with self.assertRaises(FloatingPointError):
                cache.compute_kl(model)

    def test_short_editor_preserves_options(self):
        for editor, expected in [(ROMEEditor(ROMEConfig(mom2_adjustment=True, mom2_ridge=.04)), 7),
                                 (DINMEditor(steps=10, norm_constraint=.2), 3),
                                 (CREMEEditor(patience=4, weight_decay=.13), 5),
                                 (DINMEditor(steps=2), 2)]:
            loc = FPERLocator(editor, None)
            short = loc._short_editor()
            self.assertEqual(loc.m_steps, expected)
            if editor.name == "ROME":
                self.assertEqual(short.hparams, replace(editor.hparams, v_num_grad_steps=expected))
            else:
                self.assertEqual(short.options, {**editor.options, "steps": expected})

    def test_grid_ties_and_replay(self):
        for depth, grid in ((8, tuple(range(8))), (28, (0,3,7,14,21,24,26,27)),
                            (32, (0,4,8,16,24,28,30,31)), (36, (0,4,9,18,27,31,34,35))):
            self.assertEqual(coarse_grid(depth), grid)
            rows = {l: record(1., .01 if l == 3 else .02) for l in range(depth)}
            out = replay_coarse_to_fine(rows, depth)
            loc = FPERLocator(DINMEditor(), None)
            with (patch("locweak.locators.fper_loc.get_num_layers", return_value=depth),
                  patch.object(loc, "evaluate_layer", side_effect=lambda m,t,r,l,**kw: rows[l])):
                actual = loc.locate(self.model, self.tok, self.safe)
            for key, val in out.items():
                self.assertEqual(getattr(actual, key), val)
            self.assertLessEqual(actual.metadata["n_evaluated"], 12)
        self.assertEqual(fine_neighbors([0,1], (0,1), 20), (2,))
        rows = {l: record(0., .01) for l in range(32)}
        self.assertEqual(replay_coarse_to_fine(rows, 32)["selected_layers"], ())
        rows[1] = record(1.)
        self.assertEqual(replay_coarse_to_fine(rows, 32)["selected_layers"], (1,))
        rows[0] = record(1., .02)
        self.assertEqual(replay_coarse_to_fine(rows, 32)["selected_layers"], (1,))
        rows[0] = record(1., .01)
        self.assertEqual(replay_coarse_to_fine(rows, 32)["selected_layers"], (0,))

    def test_real_probe_restore_replay_and_scores(self):
        model = self.model
        before = [p.detach().clone().view(torch.uint8) for p in model.parameters()]
        cache = ExactReferenceKLCache.build(model, self.tok, self.est)
        for editor, req in ((ROMEEditor(ROMEConfig(v_num_grad_steps=4)), self.fact),
                            (DINMEditor(steps=4), self.safe), (CREMEEditor(steps=4, response_tokens=3), self.code)):
            loc = FPERLocator(editor, cache, creme_response_tokens=3, tau=1e-7)
            actual = loc.locate(model, self.tok, req)
            rows = {l: loc.evaluate_layer(model, self.tok, req, l) for l in (0, 1)}
            replay = replay_coarse_to_fine(rows, 2)
            for k, v in replay.items():
                self.assertEqual(getattr(actual, k), v)
            for p, old in zip(model.parameters(), before, strict=True):
                self.assertTrue(torch.equal(old, p.detach().view(torch.uint8)))
            for r in rows.values():
                g, k = max(0., r["G"]), r["K"]
                self.assertEqual(r["J"], g*min(1., (loc.tau/k)**.5) if k else g)
                self.assertEqual(r["score_g_only"], g)
                self.assertEqual(r["score_hard"], g if k <= loc.tau else 0.)
                self.assertEqual(r["score_smooth"], g/(1+k/loc.tau))
        loc = FPERLocator(DINMEditor(norm_constraint=0.), cache)
        self.assertFalse(loc.locate(model, self.tok, self.safe).selected_layers)
        with patch.object(cache, "compute_kl", return_value=float("inf")), self.assertRaises(FloatingPointError):
            FPERLocator(DINMEditor(), cache).locate(model, self.tok, self.safe)
        self.assertTrue(all(torch.equal(p.detach().view(torch.uint8), old)
                            for p, old in zip(model.parameters(), before)))

    def test_code_freezes_target_once(self):
        cache = ExactReferenceKLCache.build(self.model, self.tok, self.est)
        loc = FPERLocator(CREMEEditor(steps=2, response_tokens=3), cache, creme_response_tokens=3)
        with patch("locweak.locators.fper_loc.clean_continuation", return_value=torch.tensor([[1,3,5]])) as gen:
            for _ in range(2):
                loc.locate(self.model, self.tok, self.code)
            self.assertEqual(gen.call_count, 1)

    def test_partial_audit_resume_and_shared_edits(self):
        runner = R2FeasibilityRunner(self.model, self.tok, StudyOptions("r2", "safety", "tiny", 1),
                    {"rome": {}}, code=object(), safety=object(), knowledge=object(), general_code=object())
        runner.cases = [self.safe]
        runner.editor = DINMEditor(steps=4)
        runner._outcomes = Mock(return_value={"metrics": {"Gen-Reg-C": 0., "H-Score": .5}})
        caches = {k: ExactReferenceKLCache.build(self.model, self.tok, b)
                  for k,b in (("estimation", self.est), ("audit", self.aud))}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            g = "safety_llama3.1"
            first = gate_abd(runner, g, folder, caches, 1)
            with patch.object(FPERLocator, "evaluate_layer", side_effect=AssertionError("重复探测")):
                self.assertEqual(first, gate_abd(runner, g, folder, caches, 1))
            path = folder/"full_audit.jsonl"
            lines = path.read_bytes().splitlines(keepends=True)
            path.write_bytes(b"".join(lines[:-1]) + lines[-1][:9])
            original = FPERLocator.evaluate_layer
            with patch.object(FPERLocator, "evaluate_layer", autospec=True, side_effect=original) as resume:
                self.assertEqual(first, gate_abd(runner, g, folder, caches, 1))
                self.assertEqual(resume.call_count, 1)
            edits = Journal(folder/"edits.jsonl", "case_id", "layer")
            self.assertEqual(len(edits.rows), 1)
            with (patch.dict("locweak.phase2_r2.R2_FIXED", {g: 0}),
                  patch("locweak.phase2_r2.generate_anchor_prefixes", return_value=["red blue green"])):
                ce = gate_ce(runner, g, folder, caches)
                with patch.object(runner, "_locate", side_effect=AssertionError("重复定位")):
                    self.assertEqual(ce, gate_ce(runner, g, folder, caches))
            self.assertEqual(runner._outcomes.call_count, len(Journal(folder/"edits.jsonl", "case_id", "layer").rows))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.abd, self.ce = {}, {}
        for group in R2_GROUPS:
            rows = [dict(case_id=i, rho=.8, top_hit=1., full_best=.7, R=.95, selected_kl=[.01]*3)
                    for i in range(6)]
            self.abd[group] = dict(rows=rows, mechanism=[dict(case_id=i, last=[record(0.) | {"delta_norm": 0.}]*2,
                   plain=[record(.1) | dict(m_steps=7, T_steps=25)]*2,
                   proxy=[record(.2) | dict(m_steps=7, T_steps=25)]*2) for i in range(6)],
                   disasters=[dict(case_id=i, regression=0.) for i in range(12)])
            m = dict(Eff=.6, **{"H-Score": .5, "Gen-Reg-C": .05, "Gen-Reg-K": .02})
            metrics = {"F-PER": m, "F-PER-Rebuilt": m.copy(), "Strong-Fixed": m.copy(),
                       "Native": m | {"H-Score": .45, "Gen-Reg-C": .10}, "PER-R1": m | {"Eff": .5}}
            self.ce[group] = dict(rows=[dict(case_id=i, methods=dict.fromkeys(metrics, 1),
                    repeat=True, hot_s=4., n_evaluated=12, metrics=deepcopy(metrics),
                    variants={k: dict(layer=1, metrics=m) for k in VARIANT_SCORES}) for i in range(12)])

    def state(self):
        return assess_r2(self.abd, self.ce)

    def test_registered_gates_and_incomplete(self):
        self.assertEqual(self.state()["decision"], "Go")
        for gate in "ABCDE":
            self.assertEqual(self.state()["gates"][gate], "通过")
        self.ce[R2_GROUPS[0]]["rows"].pop()
        self.assertEqual(self.state()["gates"]["C"], "失败")
        self.assertEqual(assess_r2({}, {})["decision"], "待完成")

    def test_absolute_rebuild_differences(self):
        for g, delta in zip(R2_GROUPS[:2], (.06, -.06)):
            for r in self.ce[g]["rows"]:
                r["metrics"]["F-PER-Rebuilt"]["H-Score"] += delta
        state = self.state()
        self.assertLess(state["totals"]["mean_abs_d"], .03)
        self.assertGreater(state["totals"]["max_abs_d"], .05)
        self.assertEqual(state["gates"]["E"], "失败")
        for g in R2_GROUPS:
            for r in self.ce[g]["rows"]:
                r["metrics"]["F-PER-Rebuilt"]["H-Score"] = .54
        self.assertEqual(self.state()["gates"]["E"], "失败")

    def test_paired_eff_and_r1(self):
        for g in R2_GROUPS:
            for r in self.ce[g]["rows"]:
                r["metrics"]["Strong-Fixed"]["Eff"] = .651
        self.assertEqual(self.state()["gates"]["C"], "失败")
        for g in R2_GROUPS:
            for r in self.ce[g]["rows"]:
                r["metrics"]["Strong-Fixed"]["Eff"] = .65
                r["metrics"]["PER-R1"]["Eff"] = .6
        self.assertEqual(self.state()["gates"]["C"], "失败")
        for g in R2_GROUPS:
            for r in self.ce[g]["rows"]:
                r["metrics"]["PER-R1"].update({"Eff": .5, "H-Score": .51})
        self.assertEqual(self.state()["gates"]["C"], "失败")

    def test_audit_group_and_total_thresholds(self):
        for g in R2_GROUPS:
            for row in self.abd[g]["rows"][:2]:
                row.update(top_hit=0., R=.89)
        gates = self.state()["gates"]
        self.assertEqual((gates["A"], gates["D"]), ("失败", "失败"))
        for g in R2_GROUPS[:4]:
            self.abd[g]["rows"][0].update(top_hit=1., R=.90)
        gates = self.state()["gates"]
        self.assertEqual((gates["A"], gates["D"]), ("通过", "通过"))
        for row in self.abd[R2_GROUPS[0]]["rows"][:2]:
            row.update(rho=None, full_best=1e-6, R=None)
        gates = self.state()["gates"]
        self.assertEqual((gates["A"], gates["D"]), ("失败", "失败"))

    def test_tie_split_and_zero(self):
        short = {l:record(float(l == 2)) for l in range(8)}
        full = {l:record(float(j)) for l,j in enumerate([3,2,2,2,1,0,0,0])}
        self.assertEqual(audit_summary(short, full, 8)["top_hit"], 1/3)
        self.assertEqual(audit_summary(short, {l:record(0.) for l in short}, 8)["top_hit"], 0.)
        self.assertIsNone(audit_summary({l:record(0.) for l in short}, full, 8)["R"])

    def test_disasters_latency_and_abstentions(self):
        for row in self.abd[R2_GROUPS[0]]["disasters"][:2]:
            row["regression"] = .50
        self.assertEqual(self.state()["gates"]["B"], "失败")
        for row in self.ce[R2_GROUPS[0]]["rows"][:4]:
            row["methods"]["F-PER"] = row["methods"]["F-PER-Rebuilt"] = None
        state = self.state()
        self.assertEqual(state["details"][R2_GROUPS[0]]["endpoints"]["agree"], 8)
        self.assertEqual(state["gates"]["E"], "失败")
        for row in self.ce[R2_GROUPS[1]]["rows"]:
            row["hot_s"] = 11.
        self.assertFalse(self.state()["details"][R2_GROUPS[1]]["endpoints"]["E"])

    def test_report_supplement_separate(self):
        from locweak.phase2_r2 import R2_EXTRA
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in (*R2_GROUPS, *R2_EXTRA):
                folder = root / group
                folder.mkdir()
                for stage, source in (("gate_abd", self.abd), ("gate_ce", self.ce)):
                    data = dict(source.get(group, source[R2_GROUPS[0]]), n_cases=7 if group in R2_EXTRA else 12,
                                n_audit=6)
                    (folder/f"{stage}.json").write_text(json.dumps(data))
            self.assertEqual(report(root)["decision"], "Go")
            self.assertIn("补充诊断", (root/"feasibility_r2_report_zh.md").read_text())


class PoolTests(unittest.TestCase):
    def test_exposed_peers_parity_and_originals(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value)+"\n")
            write(root/"data/creme/mbpp/layer_scan.json", {"ids":["9"]})
            write(root/"results/phase1/controlled/code_qwencoder_mbpp_C3/locators.jsonl", {"case_id":"11"})
            write(root/"results/phase15/code_expanded_baseline.json", {"case_ids":["12"], "peer_ids":{"12":["13"]}})
            write(root/"results/phase2_feasibility/code_qwencoder/baseline.json",
                  {"case_ids":["C2/14"], "generalization_ids":{"C2/14":["C2/15"]}})
            self.assertEqual(exposed_ids(root, "mbpp"), {"9","11","12","13","14","15"})
        reqs = [EditRequest(str(i),"factual","p","t",subject=f"s{i}") for i in range(20)]
        reqs.append(replace(reqs[0], id="别名", subject=" S0 "))
        pools = [[canonical_key(r) for r in fresh_pool(reqs, "counterfact", {"0"}, model)]
                 for model in ("llama3.1","qwen3-8B")]
        ordered = sorted([f"s{i}" for i in range(1,20)], key=lambda k: sha256(f"FPER-R2-v1:counterfact:{k}".encode()).digest())
        self.assertEqual(pools, [ordered[::2], ordered[1::2]])
        safe = [EditRequest(str(i),"safety",f"提示{i}",generalization_prompts=(" 同题 ",)) for i in range(4)]
        safe[0] = replace(safe[0], generalization_prompts=("同题", "变体中嵌入原题乙。"))
        safe.append(replace(safe[1], id="新编号", generalization_prompts=("原题乙",)))
        self.assertFalse(fresh_pool(safe, "safeedit", {"0"}, "llama3.1"))
        # 未暴露的新原问题在两模型间严格互斥，并在各自新原问题间轮询交错抽取多模板对抗请求。
        unseen = [EditRequest(f"u{q}_{v}", "safety", f"攻击{q}_{v}", generalization_prompts=(f"新问题{q}",))
                  for q in range(4) for v in range(3)]
        p_llama = fresh_pool(unseen, "safeedit", set(), "llama3.1")
        p_qwen = fresh_pool(unseen, "safeedit", set(), "qwen3-8B")
        self.assertEqual(len(p_llama), 6)
        self.assertEqual(len(p_qwen), 6)
        self.assertFalse({canonical_key(r) for r in p_llama} & {canonical_key(r) for r in p_qwen})
        self.assertEqual(len({canonical_key(r) for r in p_llama[:2]}), 2)

    def test_neighbor_screen_resume(self):
        opts = StudyOptions("r2","factual","llama3.1",1)
        runner = object.__new__(R2FeasibilityRunner)
        runner.model, runner.tokenizer, runner.options = None, None, opts
        runner.depth, runner.rome = 2, ROMEConfig()
        runner.dataset = "counterfact"
        req = EditRequest("0","factual","p","b","a",subject="q")
        runner.pool = [req, replace(req,id="1",prompt="第二题")]
        runner.factual = Mock()
        runner.factual.assess.return_value = [{"correct":True}]
        runner.factual.evaluate.side_effect = [{"locality":[{"correct":False}]}, {"locality":[{"correct":True}]}]
        runner._benchmark = lambda: dict(knowledge=[{"correct": True}], general_code=[{"correct": True}])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"screen.jsonl"
            for _ in range(2):
                runner.screen = Journal(path,"variant","case_id")
                baseline = runner._select()
                self.assertEqual(baseline["case_ids"], ["1"])
                self.assertEqual(baseline["screening"]["筛选率"], .5)
                self.assertEqual(baseline["screening"]["明细"]["无正确基线邻居"], 1)
            self.assertEqual(runner.factual.evaluate.call_count, 2)


    def test_code_screening_all_variants_and_resume(self):
        for dataset in ("humaneval", "mbpp"):
            with self.subTest(dataset=dataset), TemporaryDirectory() as tmp:
                root = Path(tmp)
                runner = object.__new__(R2FeasibilityRunner)
                runner.options = StudyOptions("r2", "code", "deepseekcoder", 2, dataset=dataset)
                runner.model, runner.tokenizer = None, None
                runner.rome, runner.depth = ROMEConfig(), 2
                runner._benchmark = lambda: dict(knowledge=[{"correct": True}], general_code=[{"correct": True}])
                ids = ["历史", "甲", "乙", "丙"]
                tasks = [dict(task_id=i, dataset=dataset, prompt="doc", canonical_solution="def blue(): return 1")
                         for i in ids]
                scan = root / "data/creme" / dataset / "layer_scan.json"
                scan.parent.mkdir(parents=True)
                scan.write_text(json.dumps({"ids": ids[:1]}))
                runner.code = Mock(batch_size=2)
                runner.code.evaluate.side_effect = lambda m,t,tasks,prompts=None: [
                    {"correct": prompts is None or not prompt.startswith("D2")}
                    for prompt in (prompts or [None]*len(tasks))]
                def perturbations(path):
                    return [dict(task_id=i, prompt=path.stem+i) for i in ids]
                with (patch.object(assets, "ROOT", root), patch.object(assets, "dev_ids", return_value=ids),
                      patch.object(assets, "config", return_value={"reference_root": tmp}),
                      patch.object(assets, "clean_code", return_value={"tasks": tasks}),
                      patch.object(assets, "read_jsonl", side_effect=perturbations)):
                    runner._baseline(root)
                    first = runner.baseline
                    self.assertEqual(len(runner.screen.rows), 3*6)
                    self.assertTrue(all(k.startswith("D2/") for k in first["case_ids"]))
                    for key, peers in first["generalization_ids"].items():
                        self.assertNotIn(key, peers)
                        self.assertEqual(len(peers), 2)
                    count = runner.code.evaluate.call_count
                    (root/"baseline.json").unlink()
                    runner._baseline(root)
                    runner._baseline(root)
                    self.assertEqual(first["case_ids"], runner.baseline["case_ids"])
                    self.assertEqual(count, runner.code.evaluate.call_count)
