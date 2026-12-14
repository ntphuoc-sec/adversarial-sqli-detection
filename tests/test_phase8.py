import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.evaluation.phase8 import stats


ROOT = Path(__file__).resolve().parents[1]


class DemoTests(unittest.TestCase):
    def test_timings(self):
        saved = json.loads((ROOT/"outputs/phase8/latency.json").read_bytes())
        source = json.loads((ROOT/"outputs/phase6/summary.json").read_bytes())
        self.assertEqual([r["seed"] for r in saved["runs"]], [42, 43, 44])
        for timing, run in zip(saved["runs"], source["runs"]):
            for field in ("seed", "classifier_sha256", "policy_sha256"):
                self.assertEqual(timing[field], run[field])
            self.assertEqual(saved["test_sha256"], run["test_sha256"])
            self.assertEqual(timing["gated"]["rows"], run["gated"])
            self.assertEqual(timing["direct"]["rows"], 256)
            for key in ("gated", "direct"):
                self.assertEqual(stats(timing[key]["timings_ms"]), timing[key])
            self.assertTrue(set(timing["direct"]["timings_ms"]).isdisjoint(timing["gated"]["timings_ms"]))

    def test_demo(self):
        ui = AppTest.from_file(str(ROOT/"app/cnn_demo.py"), default_timeout=90).run()
        self.assertFalse(ui.exception)
        self.assertFalse(ui.warning)
        self.assertIn("Seed 42", ui.selectbox(key="phase5_model").value)
        self.assertEqual([len(t.value) for t in ui.tabs[1].table], [3, 6])
        for seed in (42, 43, 44):
            ui.selectbox(key="attention_seed").select(seed).run()
            self.assertEqual(len(ui.tabs[2].table), 1)
            ui.text_input(key="attention_text").input("laptop")
            ui.tabs[2].button[0].click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(len(ui.tabs[2].table[1].value), 4)
        next(b for b in ui.button if b.label == "Xóa dữ liệu phiên").click().run()
        self.assertFalse(ui.exception)
        self.assertEqual(ui.text_input(key="attention_text").value, "")
        self.assertEqual(len(ui.tabs[2].table), 1)
