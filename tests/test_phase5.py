import json
from pathlib import Path
import unittest

import torch
from streamlit.testing.v1 import AppTest

from src.evaluation.phase5_attention import without_attention
from src.evaluation.phase5_summary import summarize
from src.models.paper_cnn import ChannelGate, PaperCNN
from src.models.train_paper import digest
from src.rl.train_phase3 import load_agent, target_interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/phase5"


class Phase5Tests(unittest.TestCase):
    def test_small_replay_target_interval(self):
        self.assertEqual(target_interval(14522, 6), 50)
        self.assertEqual(target_interval(125, 6), 2)
        self.assertEqual(target_interval(9, 6), 1)

    def test_sensitivity_preserves_original(self):
        original = PaperCNN().eval()
        clone = without_attention(original)
        for src, dst in zip(original.branches, clone.branches):
            self.assertIsInstance(src[-1], ChannelGate)
            self.assertIsInstance(dst[-1], torch.nn.Identity)
            self.assertTrue(torch.equal(src[0].weight, dst[0].weight))

    def test_duplicate_seeds_rejected(self):
        with self.assertRaises(ValueError):
            summarize([dict(seed=42)] * 3)

    def test_results_and_weights(self):
        summary = json.loads((OUT/"summary.json").read_text())
        self.assertEqual(summary["statistics"], summarize(summary["rows"]))
        for row in summary["rows"]:
            folder = OUT / str(row["seed"])
            cnn = folder/"calibrated.pt"
            agent = folder/"ddqn/best.pt"
            self.assertEqual(digest(cnn), row["cnn_sha256"])
            self.assertEqual(digest(agent), row["agent_sha256"])
            load_agent(agent, cnn)
            result = json.loads((folder/"ddqn/metrics.json").read_text())["test"]
            self.assertEqual(result["total"], 40000)
            self.assertEqual(result["ddqn"]["f1"], row["ddqn"])
            self.assertEqual(result["cnn"]["f1"], row["calibrated"])
            self.assertEqual(result["cnn"]["fp"] + result["cnn"]["fn"]
                             - result["ddqn"]["fp"] - result["ddqn"]["fn"],
                             row["fixed_errors"] - row["new_errors"])
            self.assertAlmostEqual(row["ddqn"] - row["calibrated"], row["rl_gain"])
            self.assertAlmostEqual(row["calibrated"] - row["raw"], row["bn_gain"])

    def test_switch_model(self):
        ui = AppTest.from_file(str(ROOT/"app/cnn_demo.py"), default_timeout=90).run()
        selector = ui.selectbox(key="phase5_model")
        selector.select(selector.options[1]).run()
        ui.text_area(key="ddqn_text").input("laptop")
        next(b for b in ui.button if b.label == "Chạy CLCNN + Double DQN").click().run()
        self.assertFalse(ui.exception)
        hashes, result, _ = ui.session_state["ddqn_result"]
        self.assertEqual(hashes[0], digest(OUT/"42/calibrated.pt"))
        self.assertIn(result["label"], (0, 1))
