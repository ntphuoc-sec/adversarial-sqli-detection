"""So sánh CNN gốc, chuỗi chuẩn hóa cố định và policy RL trên tập adversarial (T15).

Chạy sau `build_adversarial_set` và `train_policy`, dùng cùng một checkpoint.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.normalize_input import normalize_for_detection
from src.models.predict_cnn import CNNPredictor
from src.rl.significance_test import mcnemar


NAMES = {"cnn": "CNN gốc", "fixed": "CNN + chuẩn hóa cố định", "rl": "CNN + agent RL"}


def rates(truth, predicted) -> dict:
    sqli = [p for t, p in zip(truth, predicted) if t == 1]
    benign = [p for t, p in zip(truth, predicted) if t == 0]
    return {"recall": sum(sqli) / len(sqli), "false_positive_rate": sum(benign) / len(benign)}


def paired(truth, before, after, label: int) -> dict:
    """McNemar trên một lớp: sai→đúng và đúng→sai khi đổi từ `before` sang `after`."""
    rows = [(x, y) for t, x, y in zip(truth, before, after) if t == label]
    fixed = sum(x != label and y == label for x, y in rows)
    broken = sum(x == label and y != label for x, y in rows)
    return mcnemar(fixed, broken)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/cnn/best.pt"))
    parser.add_argument("--test-set", type=Path, default=Path("data/adversarial/test.json"))
    parser.add_argument("--rl-eval", type=Path, default=Path("results/day5_rl_eval.json"))
    parser.add_argument("--output", type=Path, default=Path("results/day5_comparison.json"))
    parser.add_argument("--figure", type=Path, default=Path("docs/images/day5_comparison.png"))
    args = parser.parse_args()

    samples = json.loads(args.test_set.read_text(encoding="utf-8"))["samples"]
    episodes = json.loads(args.rl_eval.read_text(encoding="utf-8"))["episodes"]
    if [s["id"] for s in samples] != [e["id"] for e in episodes]:
        raise ValueError("Tập test và kết quả RL không khớp; hãy chạy lại train_policy.")

    predictor = CNNPredictor(args.checkpoint)
    truth = [s["true_label"] for s in samples]
    predictions = {
        "cnn": [predictor.predict(s["payload"])["label"] for s in samples],
        "fixed": [
            predictor.predict(normalize_for_detection(
                s["payload"], s["true_label"],
                url_encoded=s["url_encoded"], sqlite_text=s["sqlite_text"],
            ).normalized_payload)["label"]
            for s in samples
        ],
        "rl": [e["label_after"] for e in episodes],
    }
    if predictions["cnn"] != [e["label_before"] for e in episodes]:
        raise ValueError("Checkpoint khác với lúc đánh giá RL; hãy chạy lại train_policy.")

    methods = {key: rates(truth, value) for key, value in predictions.items()}
    tests = {
        f"{a}_to_{b}": {
            "recall": paired(truth, predictions[a], predictions[b], 1),
            "false_positive": paired(truth, predictions[a], predictions[b], 0),
        }
        for a, b in (("cnn", "rl"), ("cnn", "fixed"), ("rl", "fixed"))
    }
    result = {"sample_count": len(samples), "methods": methods, "mcnemar": tests}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for axis, metric, title in (
        (axes[0], "recall", "Recall SQLi (cao hơn là tốt)"),
        (axes[1], "false_positive_rate", "Báo nhầm benign (thấp hơn là tốt)"),
    ):
        values = [methods[key][metric] * 100 for key in NAMES]
        bars = axis.bar(["CNN gốc", "Cố định", "Agent RL"], values,
                        color=["#8a8f98", "#2a7ab9", "#e08a2e"])
        axis.bar_label(bars, fmt="%.1f%%", padding=2)
        axis.set_title(title)
        axis.set_ylim(0, 50)
    axes[0].set_ylabel("%")
    figure.suptitle(f"Tập adversarial tổng hợp (N = {len(samples)})")
    figure.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=160)
    plt.close(figure)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
