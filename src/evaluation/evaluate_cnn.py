"""Evaluate a trained CNN checkpoint on a labeled CSV split."""

import argparse
import json
from pathlib import Path
from sklearn.metrics import confusion_matrix
from src.data.char_dataset import load_split
from src.evaluation.metrics import binary_metrics
from src.models.predict_cnn import CNNPredictor


def save_confusion_figure(matrix, path: Path) -> None:
    import matplotlib
    from sklearn.metrics import ConfusionMatrixDisplay

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots()
    display = ConfusionMatrixDisplay(matrix, display_labels=["Benign", "SQLi"])
    display.plot(ax=axes, cmap="Blues", values_format="d", colorbar=False)
    axes.set(xlabel="Predicted label", ylabel="True label", title="Character-Level CNN on the test split")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/cnn/best.pt"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/cnn/test_metrics.json"))
    parser.add_argument("--figure", type=Path, help="Optional path for the confusion matrix figure.")
    args = parser.parse_args()
    frame = load_split(args.test)
    predictor = CNNPredictor(args.checkpoint)
    predictions = [predictor.predict(payload)["label"] for payload in frame.payload]
    matrix = confusion_matrix(frame.label, predictions, labels=[0, 1])
    metrics = {"count": len(frame), **binary_metrics(frame.label, predictions), "confusion_matrix": matrix.tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.figure is not None:
        save_confusion_figure(matrix, args.figure)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
