import json
import unittest
from pathlib import Path

from src.evaluation.phase6 import audit, summarize


ROOT = Path(__file__).resolve().parents[1] / "outputs"


class Phase6Tests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "phase5/42/ddqn"
        self.rows = [json.loads(line) for line in
                     (folder / "test_episodes.jsonl").read_bytes().splitlines()]
        self.test = json.loads((folder / "metrics.json").read_bytes())["test"]

    def test_published_results(self):
        report = summarize(ROOT / "phase5")
        self.assertEqual(report, json.loads((ROOT / "phase6/summary.json").read_bytes()))
        first = report["runs"][0]
        self.assertEqual((first["gated"], first["decisions"]), (41, 42))
        self.assertEqual((first["skip_only"], first["actions"]["skip"]), (11, 12))

    def test_duplicate(self):
        self.rows[1]["row"] = self.rows[0]["row"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(self.rows, self.test)

    def test_changed_prediction(self):
        self.rows[0]["steps"][-1]["score"] = .5
        with self.assertRaisesRegex(ValueError, "disagree"):
            audit(self.rows, self.test)

    def test_outside_gate(self):
        self.test["ddqn"]["fp"] += 1
        self.test["ddqn"]["fn"] -= 1
        with self.assertRaisesRegex(ValueError, "outside gate"):
            audit(self.rows, self.test)
