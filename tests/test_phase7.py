import json
import unittest

import numpy as np
import torch

from src.evaluation.metrics import binary_metrics
from src.evaluation.phase7 import contrast, load_run, summarize
from src.models.paper_cnn import ChannelGate
from src.models.train_phase7 import CELLS, OUT, build, hashes


class Phase7Tests(unittest.TestCase):
    def test_pairing(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            off = build(False)
            first = torch.randperm(100)
            torch.manual_seed(42)
            on = build(True)
            self.assertTrue(torch.equal(first, torch.randperm(100)))
        self.assertEqual(sum(isinstance(m, ChannelGate) for m in on.modules()), 5)
        self.assertFalse(any(isinstance(m, ChannelGate) for m in off.modules()))
        weights = on.state_dict()
        for key, tensor in off.state_dict().items():
            self.assertTrue(torch.equal(tensor, weights[key]), key)

    def test_direction(self):
        self.assertEqual(contrast(dict(A=1, B=3, C=5, D=2)),
                         dict(off=4, on=-1, interaction=-5))

    def test_incomplete_design(self):
        with self.assertRaises(ValueError):
            summarize([dict(seed=42, cell="A")]*12)

    def test_checkpoints(self):
        self.assertEqual(json.loads((OUT / "config.json").read_bytes())["sha256"], hashes())
        history = json.loads((OUT / "history.json").read_bytes())
        self.assertEqual(len(history), 12)
        for record in history:
            self.assertFalse(load_run(OUT, record).training)

    def test_published_scores(self):
        report = json.loads((OUT / "summary.json").read_bytes())
        runs = report["runs"]
        with np.load(OUT / "scores.npz") as scores:
            y = scores["label"]
            np.testing.assert_array_equal(scores["row"], np.arange(1, 6033))
            self.assertEqual(len(set(scores["timing_rows"])), report["timing_rows"])
            for r in runs:
                p = scores[f"{r['seed']}_{r['cell']}"]
                self.assertTrue(((0 <= p) & (p <= 1)).all())
                gate = (p >= .4) & (p <= .6)
                self.assertEqual(gate.sum(), r["in_band"])
                self.assertEqual(gate.mean(), r["gate_rate"])
                self.assertEqual((p[y == 0] > .5).mean(), r["fpr"])
                for key, value in binary_metrics(y, p > .5).items():
                    self.assertAlmostEqual(value, r[key])
        summary = summarize(runs)
        self.assertEqual(set(summary["cells"]), set(CELLS))
        for key, value in summary.items():
            self.assertEqual(json.loads(json.dumps(value)), report[key])
