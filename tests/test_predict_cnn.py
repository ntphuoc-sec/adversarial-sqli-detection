"""Checks for the CNN inference contract using a temporary checkpoint."""

import tempfile
import unittest
from pathlib import Path

import torch
from src.models.char_cnn import CharCNN
from src.models.predict_cnn import CNNPredictor


class PredictionTests(unittest.TestCase):
    def test_inference_contract(self):
        config = {"embedding_dim": 4, "channels": 3, "kernels": [1, 3, 5, 7, 9],
                  "dropout": 0.2, "max_length": 12}
        model = CharCNN(4, config["embedding_dim"], config["channels"], tuple(config["kernels"]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"model_state": model.state_dict(), "characters": ["a", "b"], "config": config}, path)
            predictor = CNNPredictor(path)
            result = predictor.predict("ab?" * 20)
            self.assertIn(result["label"], (0, 1))
            self.assertTrue(0 <= result["sqli_confidence"] <= 1)
            self.assertEqual(result, predictor.predict("ab?" * 20))
            with self.assertRaises(TypeError):
                predictor.predict(None)


if __name__ == "__main__":
    unittest.main()
