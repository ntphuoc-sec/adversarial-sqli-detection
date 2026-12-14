import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from streamlit.testing.v1 import AppTest
from app.demo_inference import classify, read_policy


def tab(ui, label):
    return next(t for t in ui.tabs if t.label == label)


class ReleaseDemoTests(unittest.TestCase):
    def test_day5_bundle(self):
        import hashlib
        root = Path(__file__).resolve().parents[1]
        digest = hashlib.md5((root / "results/cnn/best.pt").read_bytes()).hexdigest()
        policy, error = read_policy(root / "results/day5_rl_policy.json", digest)
        self.assertIsNotNone(policy, error)
        def load(name):
            data = json.loads((root / name).read_text(encoding="utf-8"))
            self.assertEqual(data["checkpoint_md5"], digest)
            return data
        train = load("data/adversarial/train.json")["samples"]
        test = load("data/adversarial/test.json")["samples"]
        log = load("results/day5_rl_eval.json")
        for samples in (train, test, log["episodes"]):
            self.assertEqual(len(samples), 300)
            self.assertEqual(sum(s["true_label"] for s in samples), 150)
        self.assertCountEqual([(s["id"], s["true_label"]) for s in test],
                              [(e["id"], e["true_label"]) for e in log["episodes"]])
        for stage, tp, fp in (("before", 33, 49), ("after", 37, 33)):
            for label, target, metric in ((1, tp, "recall"), (0, fp, "false_positive_rate")):
                count = sum(e["label_" + stage] for e in log["episodes"] if e["true_label"] == label)
                self.assertEqual(count, target)
                self.assertEqual(round(count / 150, 4), log["summary"][metric + "_" + stage])

    def test_live_day5(self):
        root = Path(__file__).resolve().parents[1]
        ui = AppTest.from_file(str(root / "app/cnn_demo.py"), default_timeout=60).run()
        for label in ("Điền mẫu benign Ngày 5", "Phân loại"):
            next(b for b in ui.button if b.label == label).click().run()
            self.assertFalse(ui.exception)
        self.assertEqual(ui.session_state["history"][0]["Nguồn"], "RL Ngày 5")
        result = ui.session_state["prediction"]
        self.assertEqual((result.initial.label, result.final.label), (1, 0))

    def test_manual_history_and_reset(self):
        root = Path(__file__).resolve().parents[1]
        ui = AppTest.from_file(str(root / "app/cnn_demo.py"), default_timeout=60).run()
        self.assertEqual(len(tab(ui, "So sánh mô hình").table), 5)

        def click(label):
            next(b for b in ui.button if b.label == label).click().run()
            self.assertFalse(ui.exception)

        click("Phân loại")
        self.assertTrue(any("Hãy nhập" in w.value for w in ui.warning))
        ui.text_area(key="payload").input("laptop")
        click("Phân loại")
        self.assertEqual(ui.metric[0].value, "Benign")
        self.assertEqual(len(ui.dataframe[0].value), 1)
        click("Kiểm tra hai mẫu có nhãn từ tập test")
        self.assertEqual(len(tab(ui, "Kiểm tra đối chứng").table[0].value), 2)
        click("Chạy mẫu đối chứng")
        self.assertEqual(ui.metric[0].value, "Benign")
        self.assertEqual(len(ui.dataframe[0].value), 1)
        ui.text_area(key="payload").input("a" * 201)
        click("Phân loại")
        self.assertTrue(any("200 ký tự" in w.value for w in ui.warning))
        self.assertEqual(len(ui.dataframe[0].value), 2)
        click("Xóa dữ liệu phiên")
        self.assertFalse(tab(ui, "Phân loại").metric)
        self.assertFalse(tab(ui, "Kiểm tra đối chứng").metric)
        self.assertFalse(ui.dataframe)
        self.assertFalse(tab(ui, "Kiểm tra đối chứng").table)
        self.assertEqual(ui.text_area(key="payload").value, "")

    def test_offline_policy_in_manual_form(self):
        from unittest.mock import patch
        from app.demo_inference import read_policy
        root = Path(__file__).resolve().parents[1]
        def without_day5(path, *args, **kwargs):
            if path.name == "day5_rl_policy.json":
                return None, "Thiếu policy Ngày 5."
            return read_policy(path, *args, **kwargs)

        with patch("app.demo_inference.read_policy", side_effect=without_day5):
            ui = AppTest.from_file(str(root / "app/cnn_demo.py"), default_timeout=60).run()
            next(b for b in ui.button if b.label.startswith("Điền mẫu")).click().run()
            self.assertTrue(ui.checkbox[1].value)
            next(b for b in ui.button if b.label == "Phân loại").click().run()
            self.assertFalse(ui.exception)
            result = ui.session_state["prediction"]
            self.assertFalse(result.catalog)
            self.assertTrue(result.steps)
            self.assertEqual((result.initial.label, result.final.label), (1, 0))
            self.assertEqual(ui.session_state["history"][0]["Nguồn"], "RL demo")

    def test_unavailable_policy_keeps_cnn(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            for content in (None, "{", '{"scope":"cnn_checkpoint","checkpoint_md5":"other"}',
                            '{"scope":"cnn_checkpoint","checkpoint_md5":"abc","q_table":{}}'):
                if content is not None:
                    path.write_text(content, encoding="utf-8")
                policy, error = read_policy(path, "abc")
                self.assertIsNone(policy)
                self.assertTrue(error)
                result = classify(lambda _: {"label": 0, "sqli_confidence": 0.45}, "tea", policy)
                self.assertEqual(result.reason, "missing_policy")
                self.assertEqual(result.initial, result.final)

    def test_live_catalog_policy_matches_saved_episode(self):
        root = Path(__file__).resolve().parents[1]
        asset = json.loads((root / "app/assets/catalog_policy.json").read_text(encoding="utf-8"))
        episode = asset["demo_episode"]
        ui = AppTest.from_file(str(root / "app/cnn_demo.py"), default_timeout=60).run()
        button = next(b for b in ui.button if b.label == "Chạy agent RL trên mẫu danh mục")
        button.click().run()
        self.assertFalse(ui.exception)
        self.assertEqual(tab(ui, "Phân loại").code[-2].value, episode["transitions"][0]["payload_before"])
        self.assertEqual(tab(ui, "Phân loại").code[-1].value.strip(), episode["transitions"][-1]["payload_after"].strip())
        self.assertEqual(tab(ui, "Phân loại").metric[-1].value, f"{episode['confidence_before']:.2%}")
        actions = " → ".join(step["action"] for step in episode["transitions"])
        self.assertTrue(any(actions in item.value for item in ui.markdown))
        self.assertTrue(any(f"Benign · Điểm SQLi {episode['confidence_after']:.2%}" in item.value
                            for item in ui.markdown))
