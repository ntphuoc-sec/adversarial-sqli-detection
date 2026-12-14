"""Measure both paths of the offline demo, excluding disk and Streamlit."""
import argparse
import json
import platform
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from src.data.char_dataset import load_split
from src.models.train_paper import digest, write
from src.rl.phase3_data import CORPUS
from src.rl.phase3_predict import HybridPredictor

REPEATS = 5
WARMUP = 20


def stats(samples):
    values = np.array(list(samples.values()))
    if values.shape != (len(samples), REPEATS) or not samples or not np.all(values > 0):
        raise ValueError("Invalid timings")
    return dict(rows=len(samples), calls=values.size, mean_ms=float(values.mean()),
                p50_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                timings_ms=samples)


def benchmark(entry, frame):
    seed = entry["seed"]
    folder = Path("outputs/phase5") / str(seed)
    cnn, agent = folder/"calibrated.pt", folder/"ddqn/best.pt"
    if (digest(cnn), digest(agent)) != (entry["classifier_sha256"], entry["policy_sha256"]):
        raise ValueError("Checkpoint mismatch")
    model = HybridPredictor(cnn, agent)
    episodes = [json.loads(line) for line in (folder/"ddqn/test_episodes.jsonl").read_bytes().splitlines()]
    gated = {e["row"]: [] for e in episodes}
    if len(gated) != entry["gated"]:
        raise ValueError("Missing episodes")
    rng = random.Random(42)
    direct = {i: [] for i in rng.sample([i for i in range(1, len(frame)+1) if i not in gated], 256)}
    inputs = {i: frame.payload.iloc[i-1] for i in [*direct, *gated]}
    for i in range(WARMUP):
        model.predict(inputs[rng.choice(list(gated if i % 2 else direct))])
    ids = list(inputs)
    for _ in range(REPEATS):
        rng.shuffle(ids)
        for i in ids:
            text = inputs[i]
            start = perf_counter_ns()
            result = model.predict(text)
            elapsed = (perf_counter_ns()-start)/1e6
            if bool(result["steps"]) != (i in gated):
                raise ValueError(f"Routing mismatch at row {i}")
            (gated if i in gated else direct)[i].append(elapsed)
    return dict(seed=seed, classifier_sha256=digest(cnn), policy_sha256=digest(agent),
                direct=stats(direct), gated=stats(gated))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/phase8"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    test = CORPUS/"test.csv"
    frame = load_split(test)
    sha = digest(test)
    runs = []
    for entry in json.loads(Path("outputs/phase6/summary.json").read_bytes())["runs"]:
        if entry["test_sha256"] != sha or entry["total"] != len(frame):
            raise ValueError("Wrong test data")
        runs.append(benchmark(entry, frame))
        print(entry["seed"], runs[-1]["gated"]["p95_ms"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out/"latency.json", dict(runs=runs, test_sha256=sha, repeats=REPEATS,
          warmup=WARMUP, threads=4, cpu=platform.processor(), system=platform.platform(),
          python=platform.python_version(), torch=str(torch.__version__)))


if __name__ == "__main__":
    main()
