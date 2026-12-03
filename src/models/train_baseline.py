"""Train a reproducible Character TF-IDF + Logistic Regression SQLi baseline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline


RANDOM_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Day 1 SQLi baseline.")
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/processed/val.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--model-output", type=Path, default=Path("results/baseline.joblib"))
    parser.add_argument("--metrics-output", type=Path, default=Path("results/baseline_metrics.json"))
    parser.add_argument("--figure-output", type=Path, default=Path("results/baseline_confusion_matrix.png"))
    return parser.parse_args()


def load_split(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = {"payload", "label"}
    if not expected.issubset(frame.columns):
        raise ValueError(f"{path} must include columns: {sorted(expected)}")
    return frame.dropna(subset=["payload", "label"])


def metrics(y_true: pd.Series, y_pred: list[int]) -> dict[str, object]:
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["benign", "sqli"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_sqli": report["sqli"]["precision"],
        "recall_sqli": report["sqli"]["recall"],
        "f1_sqli": report["sqli"]["f1-score"],
        "macro_f1": report["macro avg"]["f1-score"],
        "support": {"benign": int(report["benign"]["support"]), "sqli": int(report["sqli"]["support"])},
    }


def main() -> None:
    args = parse_args()
    train = load_split(args.train)
    validation = load_split(args.val)
    test = load_split(args.test)

    model = Pipeline(
        steps=[
            ("features", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    model.fit(train["payload"], train["label"])

    val_predictions = model.predict(validation["payload"])
    test_predictions = model.predict(test["payload"])
    outcome = {
        "model": "Character TF-IDF (2-5 gram) + Logistic Regression",
        "random_seed": RANDOM_SEED,
        "validation": metrics(validation["label"], val_predictions),
        "test": metrics(test["label"], test_predictions),
    }

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.figure_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_output)
    args.metrics_output.write_text(json.dumps(outcome, indent=2), encoding="utf-8")

    matrix = confusion_matrix(test["label"], test_predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(matrix, display_labels=["benign", "sqli"])
    display.plot(cmap="Blues", values_format="d")
    plt.title("Day 1 baseline: Character TF-IDF + Logistic Regression")
    plt.tight_layout()
    plt.savefig(args.figure_output, dpi=160)
    plt.close()

    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
