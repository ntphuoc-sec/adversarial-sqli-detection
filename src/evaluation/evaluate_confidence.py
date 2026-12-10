"""Audit CNN confidence by label and record a defensive normalization replay."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median

from src.data.char_dataset import load_split
from src.evaluation.check_normalization import replay_normalization_control
from src.models.predict_cnn import CNNPredictor
from src.rl.environment import UNCERTAINTY_BAND, is_uncertain


def audit_confidence(frame, predict) -> dict:
    cases = [
        {"record": number, "true_label": int(row.label), **predict(row.payload)}
        for number, row in enumerate(frame.itertuples(index=False), start=1)
    ]
    lower, upper = UNCERTAINTY_BAND
    distribution = {}
    examples = {}
    for label in (0, 1):
        group = [case for case in cases if case["true_label"] == label]
        scores = [case["sqli_confidence"] for case in group]
        distribution[label] = {
            "count": len(scores),
            "below_band": sum(score < lower for score in scores),
            "in_band": sum(is_uncertain(score) for score in scores),
            "above_band": sum(score > upper for score in scores),
            "min": min(scores, default=None),
            "median": median(scores) if scores else None,
            "max": max(scores, default=None),
        }
        correct = [case for case in group if case["label"] == label]
        examples[label] = {
            "representative": min(
                correct,
                key=lambda case: abs(case["sqli_confidence"] - distribution[label]["median"]),
                default=None,
            ),
            "closest_to_boundary": min(
                group, key=lambda case: abs(case["sqli_confidence"] - 0.5), default=None,
            ),
        }
    return {
        "uncertainty_band": UNCERTAINTY_BAND,
        "distribution": distribution,
        "demo_cases": examples,
        "in_band_cases": [case for case in cases if is_uncertain(case["sqli_confidence"])],
        "false_negatives": [case for case in cases if case["true_label"] == 1 and case["label"] == 0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/cnn/best.pt"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/day4_confidence.json"))
    args = parser.parse_args()

    predictor = CNNPredictor(args.checkpoint)
    report = audit_confidence(load_split(args.test), predictor.predict)
    report["test_split"] = str(args.test)
    report["checkpoint"] = str(args.checkpoint)
    report["benign_control_replay"] = [
        asdict(transition) for transition in replay_normalization_control(predictor.predict)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["distribution"], indent=2))
    print(f'False negatives: {len(report["false_negatives"])}')
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
