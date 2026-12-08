"""Check CNN false positives before and after normalization on benign controls."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

from src.data.normalize_input import normalize_for_detection
from src.models.predict_cnn import CNNPredictor
from src.rl.environment import NormalizationEnvironment


# These fixtures have known provenance and normalization context.
SQLITE_DEMO_CONTROL = "SELECT 'Fresh  bread' /* menu note */ FROM Catalog"
CONTROLS = {
    "url_encoded": ("winter%20coat", "Caf%C3%A9", "C%2B%2B", "sale%2520today", "color%ZZ"),
    "sqlite_text": (
        " SELECT  Name FROM Catalog ",
        SQLITE_DEMO_CONTROL,
        "SELECT [Product Name] FROM Catalog",
        "SELECT 'Text that ends early",
    ),
    "plain_text": ("laptop", "C++ guide", "size  M"),
}


def replay_normalization_control(predict):
    """Replay a fixed sequence on one known benign control."""
    environment = NormalizationEnvironment(
        predict, SQLITE_DEMO_CONTROL, sqlite_text=True, replay_control=True,
    )
    actions = ("remove_comments", "normalize_case", "normalize_whitespace", "skip")
    return [environment.step(action) for action in actions]


def evaluate_controls(predictor: CNNPredictor) -> dict:
    cases = []
    groups = {}
    for context, inputs in CONTROLS.items():
        changed = Counter()
        before_count = after_count = 0
        for payload in inputs:
            sample = normalize_for_detection(
                payload, label=0, url_encoded=context == "url_encoded", sqlite_text=context == "sqlite_text",
            )
            before = predictor.predict(sample.payload)
            after = predictor.predict(sample.normalized_payload)
            before_count += before["label"]
            after_count += after["label"]
            changed.update(step.action for step in sample.steps if step.status == "changed")
            cases.append({**asdict(sample), "context": context, "before": before, "after": after})

        groups[context] = {
            "count": len(inputs),
            "changed_steps": dict(changed),
            "false_positives_before": before_count,
            "false_positives_after": after_count,
        }
    return {"groups": groups, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/cnn/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/day3_normalization_controls.json"))
    args = parser.parse_args()
    report = evaluate_controls(CNNPredictor(args.checkpoint))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["groups"], indent=2))


if __name__ == "__main__":
    main()
