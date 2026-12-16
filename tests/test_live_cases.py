import hashlib
import json
import statistics
import sys
import unittest

from streamlit.testing.v1 import AppTest

from app.live_cases import ROOT, examples, matches_log, working_set
from src.evaluation.demo_resources import NAMES, paths
from src.rl.phase3_predict import HybridPredictor


class LiveCases(unittest.TestCase):
    def test_adversarial_training_report(self):
        report = json.loads((ROOT / "outputs/adversarial_training/summary.json").read_bytes())
        self.assertEqual(report["config"]["paper_attempts"], 10)
        self.assertEqual(report["config"]["paper_max_mutations"], 10)
        self.assertEqual(len(report["history"]), 3)
        self.assertEqual([r["round"] for r in report["history"]], [1, 2, 3])
        self.assertGreater(report["history"][0]["attacks"], 0)
        self.assertGreater(report["history"][0]["attack_recall_after"],
                           report["history"][0]["attack_recall_before"])
        self.assertTrue((ROOT / "outputs/adversarial_training/figure7_recall.png").is_file())
        self.assertTrue((ROOT / "outputs/adversarial_training/figure8_f1.png").is_file())

    def test_paper_parity_audit(self):
        report = json.loads((ROOT / "outputs/paper_parity.json").read_bytes())
        self.assertTrue(report["status"]["provenance_verified"])
        self.assertTrue(report["status"]["architecture_verified"])
        self.assertFalse(report["status"]["exact_paper_reproduction"])
        self.assertEqual(report["corpus"]["selected_rows"], 200000)
        self.assertEqual(report["rl"]["actions"], ["skip", "case_fold", "pool_spaces"])

    def test_adversarial_benchmark_report(self):
        report = json.loads((ROOT / "outputs/adversarial_benchmark/table_iii_iv_local.json").read_bytes())
        self.assertEqual(report["attempts"], 10)
        self.assertEqual(report["max_mutations"], 10)
        self.assertEqual({row["suite"] for row in report["rows"]},
                         {"author_reference", "all_local", "surface", "semantic"})
        self.assertTrue(any(row["attacks"] > 0 for row in report["rows"]))
        self.assertTrue((ROOT / "outputs/adversarial_benchmark/figure7_attack_suites.png").is_file())
        self.assertTrue((ROOT / "outputs/adversarial_benchmark/figure8_clean_f1.png").is_file())

    def test_resource_measurements(self):
        report = json.loads((ROOT / "outputs/phase8/resources.json").read_bytes())
        config = json.loads((ROOT / "outputs/phase3/config.json").read_bytes())
        self.assertEqual(report["test_sha256"], config["data_sha256"]["test"])
        self.assertEqual(len(set(report["rows"])), 512)
        self.assertEqual([m["name"] for m in report["results"]], list(NAMES))
        for m in report["results"]:
            self.assertEqual(m["sha256"], [hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in paths(m["name"])])
            self.assertEqual(len(m["timings_ms"]), 512)
            self.assertEqual(len(m["memory_mib"]), 32)
            self.assertEqual(m["mean_ms"], statistics.mean(m["timings_ms"]))
            self.assertEqual(m["p95_ms"], sorted(m["timings_ms"])[486])
            rss, private = zip(*m["memory_mib"])
            self.assertEqual(m["rss_mib"], statistics.mean(rss))
            self.assertEqual(m["private_mib"], statistics.mean(private))

    def test_examples(self):
        for seed in (42, 43, 44):
            folder = ROOT / f"outputs/phase5/{seed}"
            model = HybridPredictor(folder / "calibrated.pt", folder / "ddqn/best.pt")
            cases = examples(seed)
            self.assertTrue({"fixed", "harmed", "unchanged", "direct_0", "direct_1"} <= cases.keys())
            for name, case in cases.items():
                with self.subTest(seed=seed, name=name):
                    pred = model.predict_encoded(case["ids"])
                    truth = case["label"]
                    if name.startswith("direct"):
                        self.assertFalse(pred["steps"])
                        self.assertEqual(pred["label"], truth)
                        self.assertEqual(truth, int(name[-1]))
                    else:
                        self.assertTrue(matches_log(pred, case, folder / "ddqn/test_episodes.jsonl"))
                        if name == "two_steps":
                            self.assertEqual(len(pred["steps"]), 2)
                        else:
                            self.assertEqual((pred["before"] > .5) == truth, name == "harmed")
                            self.assertEqual(pred["label"] == truth, name == "fixed")

    @unittest.skipUnless(sys.platform == "win32", "Windows process counters")
    def test_memory(self):
        self.assertGreater(working_set(), 0)

    def test_session(self):
        ui = AppTest.from_file(str(ROOT / "app/cnn_demo.py"), default_timeout=90).run()
        self.assertFalse(ui.exception)
        self.assertTrue(any(t.label == "Đối chiếu bài báo" for t in ui.tabs))
        resources = next(t for t in ui.tabs if t.label == "Tài nguyên")
        self.assertEqual(len(resources.table[0].value), 5)
        resources.radio[0].set_value("RAM (MiB)").run()
        self.assertFalse(ui.exception)
        ui.button(key="run_case").click().run()
        self.assertFalse(ui.exception)
        self.assertFalse(ui.warning)
        self.assertIn("Sửa đúng", ui.tabs[0].success[0].value)
        ui.button(key="measure_case").click().run()
        self.assertGreater(ui.session_state["demo_cost"][0], 0)
        ui.selectbox(key="case_42").select("RL làm sai thêm").run()
        self.assertNotIn("demo_cost", ui.session_state)
        ui.button(key="run_case").click().run()
        self.assertIn("Sai thêm", ui.tabs[0].info[0].value)
        selector = ui.selectbox(key="phase5_model")
        selector.select(selector.options[2]).run()
        self.assertNotIn("live_case", ui.session_state)
        ui.button(key="run_case").click().run()
        next(b for b in ui.button if b.label == "Xóa dữ liệu phiên").click().run()
        self.assertNotIn("live_case", ui.session_state)
        self.assertNotIn("ddqn_result", ui.session_state)
        self.assertFalse(ui.exception)
