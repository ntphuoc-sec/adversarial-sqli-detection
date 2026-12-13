"""Measure sequential, warmed single-input classification on the shared CPU checkpoint."""

import json
import platform
from time import perf_counter_ns

import numpy as np
import torch

from src.data.char_dataset import load_split
from src.models.predict_cnn import CNNPredictor
from src.rl.environment import NormalizationEnvironment


def main():
    torch.set_num_threads(1)
    predictor = CNNPredictor("results/cnn/best.pt")
    sample = load_split("data/processed/test.csv").sample(n=1020, random_state=42)
    durations = []
    uncertain = 0
    correct = 0
    for index, row in enumerate(sample.itertuples(index=False)):
        start = perf_counter_ns()
        episode = NormalizationEnvironment(predictor.predict, row.payload)
        elapsed = (perf_counter_ns() - start) / 1_000_000
        if index >= 20:
            durations.append(elapsed)
            uncertain += int(episode.stop_reason is None)
            correct += int(episode.observation.label == row.label)
    print(json.dumps({
        "sample_count": len(durations), "warmup": 20, "seed": 42,
        "device": "cpu", "threads": torch.get_num_threads(),
        "processor": platform.processor(), "torch": str(torch.__version__),
        "python": platform.python_version(), "uncertain": uncertain, "correct": correct,
        "mean_ms": float(np.mean(durations)), "p50_ms": float(np.median(durations)),
        "p95_ms": float(np.percentile(durations, 95)),
    }, indent=2))


if __name__ == "__main__":
    main()
