"""Shared metrics for binary classification with SQLi as the positive class."""

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def binary_metrics(labels, predictions) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=1, zero_division=0,
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
