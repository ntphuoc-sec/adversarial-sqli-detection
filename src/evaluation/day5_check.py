"""Check published paired counts separately from a fresh offline control run."""
import json
from pathlib import Path
from random import Random

import torch
from scipy.stats import binomtest

from src.evaluation.verify_demo import methods, scores
from src.models.predict_cnn import CNNPredictor
from src.rl.environment import is_uncertain
from src.rl.significance_test import mcnemar
from src.rl.train_demo_policy import catalog_queries
from src.rl.train_offline_demo import ROOT, BatchPredictor, split_samples
from src.rl.train_policy import _file_md5, evaluate, run_training


def paired(b, c):
    return {**mcnemar(b, c), "exact_two_sided": float(binomtest(b, b + c).pvalue) if b + c else 1.0}


def published():
    # Transcribed aggregate counts only. No individual predictions recovered.
    counts = {"cnn": (33, 49), "rl": (37, 33), "fixed": (51, 13)}
    comparisons = {}
    for left, right, tp, fp in [
        ("cnn", "rl", (4, 0), (17, 1)),
        ("cnn", "fixed", (18, 0), (36, 0)),
        ("rl", "fixed", (14, 0), (20, 0)),
    ]:
        if (counts[right][0] - counts[left][0], counts[left][1] - counts[right][1]) != (
                tp[0] - tp[1], fp[0] - fp[1]):
            raise ValueError("Inconsistent published counts")
        comparisons[f"{left}_to_{right}"] = {"recall": paired(*tp), "false_positives": paired(*fp)}
    return {"source": "docs/history/DAY5_TV1.md", "raw_data_reproduced": False,
            "per_class": 150, "methods": {k: {"tp": t, "fp": f, "recall": t / 150, "fpr": f / 150}
                                          for k, (t, f) in counts.items()}, "paired": comparisons}


def main():
    torch.set_num_threads(1)
    checkpoint = ROOT / "results/cnn/best.pt"
    model = CNNPredictor(checkpoint)
    train = split_samples("train") + catalog_queries(("bread", "pears", "milk", "beans", "tea", "rice", "salt", "coffee"))
    predictor = BatchPredictor(model, train)
    gated = [s for s in train if is_uncertain(predictor.predict(s["payload"])["sqli_confidence"])]
    table, training = run_training(gated, predictor, Random(42))
    policy = {"scope": "offline_demo", "checkpoint_md5": _file_md5(checkpoint),
              "seed": 42, "training": training, "q_table": table}
    saved = json.loads((ROOT / "app/assets/offline_policy.json").read_text(encoding="utf-8"))
    results = {"published_counts_only": published(), "fresh_offline_run": {
        "matches_bundled_demo": all(saved[k] == v for k, v in policy.items()),
        "gated_train_count": len(gated), "splits": {}}}
    logs = {}
    for name, samples in (("val", split_samples("val")), ("test", split_samples("test")),
                          ("benign_controls", catalog_queries(("oats", "apples", "cocoa", "pepper")))):
        batch = BatchPredictor(model, samples)
        summary, episodes = evaluate(samples, batch, table)
        fixed = methods(batch, None, None, policy)["CNN + fixed"]
        truth = [s["true_label"] for s in samples]
        predictions = {"cnn": [e["label_before"] for e in episodes],
                       "rl": [e["label_after"] for e in episodes], "fixed": [fixed(s) for s in samples]}
        group = scores(truth, predictions)
        group["gated"] = len(samples) - summary["bypassed_count"]
        group["actions"] = summary["action_distribution"]
        group["paired"] = {}
        for label, metric in ((0, "false_positives"), (1, "recall")):
            if label in truth:
                pairs = [(a, b) for y, a, b in zip(truth, predictions["cnn"], predictions["rl"]) if y == label]
                group["paired"][metric] = paired(sum(a != label and b == label for a, b in pairs),
                                                  sum(a == label and b != label for a, b in pairs))
        results["fresh_offline_run"]["splits"][name] = group
        logs[name] = [e for e in episodes if not e["bypassed"]]
    out = ROOT / "outputs/day5-check"
    out.mkdir(exist_ok=True, parents=True)
    for name, data in (("comparison", results), ("offline_policy", policy), ("gated_episodes", logs)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(results["fresh_offline_run"]))


if __name__ == "__main__":
    main()
