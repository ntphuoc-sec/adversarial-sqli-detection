"""Compare direct DDQN decisions with the offline batch run and a single-rule control."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.char_dataset import load_split
from src.models.train_paper import digest, write
from src.rl.phase3_data import CPU, CACHE, CORPUS
from src.rl.phase3_predict import HybridPredictor
from src.rl.train_phase3 import metrics, read_split


def check(out, checkpoint, cache, corpus):
    agent = HybridPredictor(checkpoint, out/"best.pt")
    summary = json.loads((out/"metrics.json").read_text())
    if summary["policy_sha256"] != digest(out/"best.pt"):
        raise ValueError("Policy changed")
    data = read_split(cache, "test", digest(checkpoint), agent.hashes)
    if digest(corpus/"test.csv") != agent.hashes["test"]:
        raise ValueError("Test split changed")
    df = load_split(corpus/"test.csv")
    traces = [json.loads(line) for line in (out/"test_episodes.jsonl").read_text().splitlines()]
    gate = data["gate"]
    if [t["row"]-1 for t in traces] != gate.tolist():
        raise ValueError("Trace identities do not match")
    cnn = (data["base"] > .5).long()
    simple, learned = cnn.clone(), cnn.clone()
    simple[gate] = (data["scores"][:, 2] > .5).long()
    learned[gate] = torch.tensor([int(t["steps"][-1]["score"] > .5) for t in traces])
    if metrics(data["labels"], learned) != summary["test"]["ddqn"]:
        raise ValueError("Saved test metrics do not match predictions")
    changed = [t for t in traces if t["steps"][0]["action"] != "skip"]
    skipped = [t for t in traces if t["steps"][0]["action"] == "skip"]
    rng = np.random.default_rng(42)
    outside = np.setdiff1d(np.arange(len(df)), gate.numpy())
    chosen = rng.choice(outside, min(len(outside), 128), replace=False)
    checks = [(int(i), []) for i in chosen]
    checks += [(t["row"]-1, t["steps"]) for t in changed + list(rng.choice(skipped, min(len(skipped),128), replace=False))]
    groups = {"outside": [], "skip": [], "changed": []}
    for _ in range(8):
        agent.predict("laptop")
    for i, steps in checks:
        result = agent.predict(df.payload.iloc[i])
        if ([s["action"] for s in result["steps"]] != [s["action"] for s in steps]
                or result["label"] != int(learned[i])
                or abs(result["before"]-float(data["base"][i])) > 1e-4
                or any(abs(s["score"]-t["score"]) > 1e-4 for s, t in zip(steps, result["steps"]))):
            raise ValueError(f"Single-request drift on row {i+1}")
        group = "outside" if not steps else "skip" if steps[0]["action"] == "skip" else "changed"
        groups[group].append(result["elapsed_ms"])
    report = dict(direct_checked=len(checks), changed=len(changed),
                  pool_only=metrics(data["labels"], simple), differing_labels=int((simple != learned).sum()),
                  differing_actions=int((torch.tensor([t["steps"][0]["action"]=="pool_spaces" for t in traces])
                                         != data["valid"][:, 1]).sum()),
                  cpu_threads=torch.get_num_threads(),
                  timings={k:dict(n=len(v), mean_ms=float(np.mean(v)), p95_ms=float(np.percentile(v,95)))
                           for k, v in groups.items() if v})
    print(json.dumps(report))
    write(out/"checks.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/phase3"))
    parser.add_argument("--checkpoint", type=Path, default=CPU)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--data", type=Path, default=CORPUS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check(args.out, args.checkpoint, args.cache, args.data)
