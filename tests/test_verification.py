import hashlib
import json
from pathlib import Path
import unittest

from src.data.char_dataset import CharVocabulary
from src.evaluation.verify_demo import benchmark, scores, unseen_indices


class VerificationTests(unittest.TestCase):
    def test_truncation_and_unknown_characters(self):
        vocab = CharVocabulary(["a", "b"], max_length=9)
        self.assertEqual(unseen_indices(vocab, ["aaaaaaaaab", "a!"],
                                        ["aaaaaaaaa", "a?", "ab"]), [2])

    def test_no_positive_class(self):
        row = scores([0, 0], {"CNN": [0, 1]})["methods"]["CNN"]
        self.assertEqual(row["fpr"], 0.5)
        self.assertNotIn("recall", row)

    def test_warmup_excluded(self):
        calls = []
        out = benchmark({"test": calls.append}, [1, 2], warmup=3)
        self.assertEqual(len(calls), 5)
        self.assertEqual(out["test"]["n"], 2)

    def test_bundled_measurements(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "app/assets/verification.json").read_text(encoding="utf-8"))
        for path, expected in data["sha256"].items():
            self.assertEqual(hashlib.sha256((root / path).read_bytes()).hexdigest(), expected, path)
        policy = json.loads((root / "app/assets/offline_policy.json").read_text(encoding="utf-8"))
        for key in ("test", "controls"):
            summary = policy["evaluation"][key]["summary"]
            group = data["quality"][key]
            self.assertEqual(group["count"], summary["sample_count"])
            self.assertEqual(group["gated"], len(policy["evaluation"][key]["episodes"]))
            self.assertAlmostEqual(group["methods"]["CNN + RL"]["fpr"],
                                   summary["false_positive_rate_after"], places=4)
