"""Evaluate a trained CNN checkpoint on a labeled CSV split."""

import argparse
import json
from pathlib import Path
from sklearn.metrics import confusion_matrix
from src.data.char_dataset import load_split
from src.evaluation.metrics import binary_metrics
from src.models.predict_cnn import CNNPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/cnn/best.pt"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/cnn/test_metrics.json"))
    args = parser.parse_args()
    frame = load_split(args.test)
    predictor = CNNPredictor(args.checkpoint)
    predictions = [predictor.predict(payload)["label"] for payload in frame.payload]
    metrics = {"count": len(frame), **binary_metrics(frame.label, predictions),
               "confusion_matrix": confusion_matrix(frame.label, predictions, labels=[0, 1]).tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
