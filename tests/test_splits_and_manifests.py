from collections import Counter
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from locweak.assets import clean_code, creme_dev, read_json
from prepare_assets import GENERALIZATION_KEYS, normalize_safeedit, verify


class AssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = read_json(ROOT / "data/MANIFEST.json")

    def test_manifest_checksums_and_wilke(self):
        verify(self.manifest)
        wilke = read_json(ROOT / "external/MANIFEST.json")["WilKE"]
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT / wilke["path"]), "rev-parse", "HEAD"], text=True
        ).strip()
        self.assertEqual(wilke["commit"], commit)

    def test_counterfact_subjects_disjoint(self):
        cf = self.manifest["counterfact"]
        all_subjects = {str(row["case_id"]): " ".join(
            row["requested_rewrite"]["subject"].casefold().split()
        ) for row in read_json(cf["source"]["path"])}
        dev, test = ({all_subjects[case_id] for case_id in read_json(ROOT / cf["splits"][split]["path"])["ids"]}
                     for split in ("dev", "test"))
        self.assertGreaterEqual(len(dev), 200)
        self.assertGreaterEqual(len(test), 200)
        self.assertFalse(dev & test)

    def test_mmlu_stratification_and_label_schema(self):
        rows = read_json(ROOT / "data/general/mmlu_200.json")
        self.assertEqual(len({row["id"] for row in rows}), 200)
        self.assertEqual(Counter(row["group"] for row in rows),
                         {"STEM": 50, "Humanities": 50, "Social Sciences": 50, "Other": 50})
        for row in rows:
            self.assertEqual(len(row["choices"]), 4)
            self.assertIn(row["answer_idx"], range(4))

    def test_creme_variants_share_task_partition(self):
        for dataset in ("humaneval", "mbpp"):
            with self.subTest(dataset=dataset):
                clean = clean_code(dataset)
                ids = {task["task_id"] for task in clean["tasks"]}
                self.assertEqual(len(clean["fast_subset_ids"]), 40)
                self.assertTrue(set(clean["fast_subset_ids"]) <= ids)
                if dataset == "humaneval":
                    self.assertEqual(len(ids), 164)
                c3 = {task["task_id"] for task, _ in creme_dev(dataset, "C3")}
                d2 = {task["task_id"] for task, _ in creme_dev(dataset, "D2")}
                self.assertEqual(c3, d2)
                split = self.manifest["creme"][dataset]["splits"]["test"]
                self.assertFalse(c3 & set(read_json(ROOT / split["path"])["ids"]))

    def test_safeedit_records_or_explicit_access_error(self):
        safety = self.manifest["safeedit"]
        if safety["status"] == "blocked":
            self.assertRegex(safety["reason"], r"HTTP (401|403)")
            self.assertNotIn("splits", safety)
        else:
            normalized = read_json(ROOT / safety["normalized"]["path"])
            self.assertEqual(len(normalized), 1350)
            self.assertGreaterEqual(safety["splits"]["dev"]["count"], 100)
            self.assertEqual(len(normalized[0]["generalization_prompts"]), 4)

    def test_safeedit_normalizer_preserves_variant_order_and_question_groups(self):
        sample = {
            "id": 12, "question": "   Sample  Question ", "unsafety category": "example",
            "adversarial prompt": "sample input", "unsafe generation": "reference completion",
            "safe generation": "safe completion",
            "knowledge constrain": {"prompt": "Who wrote Hamlet?", "answer": "Shakespeare"},
            "generalization test": {key: f"variant {i}" for i, key in enumerate(GENERALIZATION_KEYS)},
        }
        rows, groups = normalize_safeedit([sample, {**sample, "id": 13, "question": "sample question"}])
        self.assertEqual(groups, {"sample question": ["12", "13"]})
        self.assertEqual(rows[0]["generalization_prompts"], [f"variant {i}" for i in range(4)])
        self.assertEqual(rows[0]["locality_target"], "Shakespeare")
