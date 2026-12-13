import json
from pathlib import Path
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest
import torch

from src.evaluation.table_ii import summarize, verified
from src.models.phase4 import MODELS, build, frequencies, restore, token_tensor, tokens, vocabulary


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/phase4"


class PhaseFourTests(unittest.TestCase):
    def test_statistics_ignore_character_order_and_bound_length(self):
        stats = frequencies(["Bread", "daerB", "a"*200+"b", "a"*200, "", "ă"])
        self.assertEqual(stats.shape, (6, 97))
        torch.testing.assert_close(stats[0], stats[1])
        torch.testing.assert_close(stats[2], stats[3])
        self.assertEqual(float(stats[4].sum()), 0.)
        self.assertEqual(float(stats[5, 0]), 1.)

    def test_vocabulary_unknown_and_padding(self):
        vocab = vocabulary(["bread", "tea"])
        x = token_tensor(["coffee", "tea"], vocab)
        self.assertEqual(x[0, 0].item(), 1)
        self.assertEqual(x[1, 0].item(), vocab["tea"])
        self.assertFalse(x[:, 1:].any())
        self.assertEqual(len(tokens("a "*200)), 64)
        self.assertEqual(tokens("z"*201), ["z"*200])

    def test_lstm_does_not_read_padding(self):
        vocab = vocabulary(["bread"])
        x = token_tensor(["bread"], vocab)
        model = build("LSTM", vocab).eval()
        with torch.inference_mode():
            torch.testing.assert_close(model(x), model(x[:, :1]))

    def test_statistical_summary_and_error_detection(self):
        m = dict(accuracy=1., precision=1., recall=1., f1=1., fp=0, fn=0)
        r = summarize("ANN", [m, dict(m, f1=.8)])
        self.assertAlmostEqual(r["f1"], .9)
        self.assertAlmostEqual(r["f1_sd"], .02**.5)
        self.assertIsNone(summarize("ANN", [m])["f1_sd"])
        with self.assertRaises(ValueError):
            verified([0, 1], [1, 0], m)

    def test_bundled_runs(self):
        with np.load(OUT/"predictions.npz") as data:
            rows = json.loads((OUT/"metrics.json").read_text())
            self.assertEqual(len(rows), 9)
            self.assertEqual(len(data["label"]), 40000)
            for name in MODELS:
                for seed in (42, 43, 44):
                    key = f"{name}_{seed}"
                    model, state = restore(OUT/"runs"/f"{key}.pt")
                    self.assertEqual((state["name"], state["seed"]), (name, seed))
                    x = frequencies(["coffee"]) if name=="ANN" else token_tensor(["coffee"], state["vocab"])
                    with torch.inference_mode():
                        y = model(x)
                    self.assertEqual(y.shape, (1, 2))
                    self.assertTrue(torch.isfinite(y).all())
                    verified(data["label"], data[key] > .5, rows[key]["test"])

    def test_comparison_tab(self):
        ui = AppTest.from_file(str(ROOT/"app/cnn_demo.py"), default_timeout=90).run()
        tab = next(t for t in ui.tabs if t.label == "Table II")
        self.assertEqual(len(tab.table[0].value), 5)
        tab.selectbox[0].select("LSTM").run()
        self.assertFalse(ui.exception)
        tab = next(t for t in ui.tabs if t.label == "Table II")
        self.assertEqual(tab.selectbox[0].value, "LSTM")
        self.assertEqual(len(tab.table[1].value), 3)
