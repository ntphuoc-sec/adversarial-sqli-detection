import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from src.data.paper_data import clean
from src.evaluation.paper_figures import load_checkpoint
from src.evaluation.paper_bn_check import recalibrate_head
from src.models.paper_cnn import PaperCNN, encode, objective
from src.models.train_paper import measure


class PaperCNNTests(unittest.TestCase):
    def test_character_mapping(self):
        self.assertEqual(encode(" !~é", 6), [1, 2, 95, 0, 0, 0])
        self.assertEqual(encode("abc", 2), encode("ab", 2))
        self.assertEqual(len(encode("")), 200)

    def test_duplicate_and_conflicting_model_inputs(self):
        table = pd.DataFrame({"payload": ["apple", " apple ", "é", "z"*200+"x", "z"*200+"y",
                                         "pear", "unknown", ""],
                              "label": [0, 0, 0, 0, 1, 1, "bad", 0]})
        retained, summary = clean(table)
        self.assertEqual(retained.payload.tolist(), ["apple", "pear"])
        self.assertEqual(summary, {"invalid": 3, "conflicting_rows": 2, "redundant_rows": 1})

    def test_attention_paths_and_shapes(self):
        model = PaperCNN().eval()
        x = torch.tensor([encode("catalog"), encode("coffee")])
        logits, features = model(x, return_features=True)
        self.assertEqual(logits.shape, (2, 2))
        self.assertEqual(features.shape, (2, 200, 5))
        torch.testing.assert_close(logits, model(x))
        features.sum().backward()
        self.assertIsNotNone(model.spatial.weight.grad)
        self.assertIsNotNone(model.branches[0][-1].project[0].weight.grad)

    def test_confidence_loss(self):
        logits = torch.tensor([[0., 0.], [1., -1.]], requires_grad=True)
        labels = torch.tensor([0, 1])
        raw = objective(logits, labels, 0)
        penalized = objective(logits, labels, 0.3)
        expected = 0.3 * (0.5 + torch.sigmoid(torch.tensor(2.))) / 2
        torch.testing.assert_close(penalized - raw, expected)
        penalized.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_round_trip(self):
        model = PaperCNN().eval()
        x = torch.tensor([encode("bread"), encode("rice")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pt"
            torch.save({"model_state": model.state_dict(), "config": {"architecture": "paper_cnn_v1"}}, path)
            loaded = load_checkpoint(path)
            torch.testing.assert_close(model(x), loaded(x))
            metrics, probs = measure(loaded, (x, torch.tensor([0, 1])))
            self.assertEqual(sum(map(sum, metrics["matrix"])), 2)
            torch.testing.assert_close(probs, model(x).softmax(1)[:, 1])

    def test_diagnostic_changes_only_head_statistics(self):
        model = PaperCNN().eval()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        recalibrate_head(model, torch.tensor([encode("cat"), encode("pear"), encode("apple")]))
        changed = {key for key, value in model.state_dict().items() if not torch.equal(before[key], value)}
        self.assertEqual(changed, {"classifier.1.running_mean", "classifier.1.running_var"})
        self.assertFalse(model.training)
