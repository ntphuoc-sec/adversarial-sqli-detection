"""Validate three matched runs and report paired differences in percentage points."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from src.evaluation.check_phase3 import check
from src.models.train_paper import digest, write
from src.rl.phase3_data import CPU, CORPUS
from src.rl.train_phase3 import evaluate, load_agent, read_split


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder, cache):
    run = folder/"ddqn"
    seed = int(folder.name)
    cnn = folder/"calibrated.pt"
    raw = CPU if seed == 42 else folder/"raw.pt"
    base = read(folder/"baseline.json")
    stats = read(run/"metrics.json")
    cfg = read(run/"config.json")
    history = read(run/"history.json")
    parent = digest(cnn)
    if (cfg["seed"] != seed or base["seed"] != seed or base["calibrated"] != parent
            or cfg["checkpoint_sha256"] != parent or digest(raw) != base["parent"]):
        raise ValueError("Mismatched models")
    a, b = [torch.load(p, map_location="cpu", weights_only=True) for p in (raw, cnn)]
    changed = {k for k, v in a["model_state"].items() if not torch.equal(v, b["model_state"][k])}
    if changed != {"classifier.1.running_mean", "classifier.1.running_var"}:
        raise ValueError("Unexpected calibration changes")
    if b["parent_sha256"] != base["parent"] or b["config"]["sha256"] != cfg["data_sha256"]:
        raise ValueError("Mismatched source")
    if len(history) != cfg["epochs"] or max(history, key=lambda r: r["validation"]["ddqn"]["f1"])["epoch"] != stats["epoch"]:
        raise ValueError("Unexpected validation selection")
    agent = load_agent(run/"best.pt", cnn)
    for split, key in (("val", "validation"), ("test", "test")):
        data = read_split(cache, split, parent, cfg["data_sha256"])
        if evaluate(agent, data) != stats[key]:
            raise ValueError(f"Replay mismatch on {split}")
    check(run, cnn, cache, CORPUS)
    traces = [json.loads(line) for line in (run/"test_episodes.jsonl").read_text().splitlines()]
    learned = torch.tensor([t["steps"][-1]["score"] > .5 for t in traces])
    fixed = data["scores"][:, 3] > .5
    test = stats["test"]
    before = base["test"]
    if seed == 42:
        prev = read(CPU.parent/"lambda_0.3_bn_check.json")["test_after"]
        if prev["f1"] != test["cnn"]["f1"] or prev["in_band"] != test["gated"]:
            raise ValueError("Seed 42 calibration differs from previous experiment")
    return dict(seed=seed, raw=before["f1"], calibrated=test["cnn"]["f1"],
                ddqn=test["ddqn"]["f1"], fixed=test["fixed"]["f1"],
                differing_from_fixed=int((learned != fixed).sum()),
                raw_fp=before["matrix"][0][1], raw_fn=before["matrix"][1][0],
                fp=test["ddqn"]["fp"], fn=test["ddqn"]["fn"],
                initial_band=before["in_band"], gated=test["gated"],
                fixed_errors=test["fixed_errors"], new_errors=test["new_errors"],
                validation_delta=stats["validation"]["ddqn"]["f1"]-stats["validation"]["cnn"]["f1"],
                bn_gain=test["cnn"]["f1"]-before["f1"],
                rl_gain=test["ddqn"]["f1"]-test["cnn"]["f1"],
                cnn_sha256=parent, agent_sha256=stats["policy_sha256"])


def summarize(rows):
    if sorted(r["seed"] for r in rows) != [42, 43, 44]:
        raise ValueError("Expected seeds 42, 43, 44")
    fields = ("raw", "calibrated", "fixed", "ddqn", "bn_gain", "rl_gain")
    return {k: dict(mean=mean(r[k] for r in rows), sd=stdev(r[k] for r in rows)) for k in fields}


def plot(rows, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    for i, (key, label, color) in enumerate([("raw", "CLCNN", "#728196"),
                                            ("calibrated", "+ BatchNorm", "#08796d"),
                                            ("ddqn", "+ DDQN", "#3050a0")]):
        left.bar([j+(i-1)*.25 for j in range(3)], [100*r[key] for r in rows],
                 width=.23, label=label, color=color)
    left.set(xticks=range(3), xticklabels=[r["seed"] for r in rows], xlabel="Seed",
             ylabel="F1 (%)", ylim=(0, 120), title="F1 trên 40.000 mẫu test")
    left.legend(ncol=3, fontsize=8, frameon=False)
    for j, r in enumerate(rows):
        for x, key, c in ((j-.17, "fixed_errors", "#08796d"), (j+.17, "new_errors", "#b34e30")):
            right.bar(x, r[key], width=.32, color=c)
            right.text(x, r[key]+.05, str(r[key]), ha="center")
    right.set(xticks=range(3), xticklabels=[r["seed"] for r in rows], xlabel="Seed",
              ylabel="Số mẫu", title="Thay đổi do Double DQN", ylim=(0, max(max(r["fixed_errors"], r["new_errors"]) for r in rows)+2))
    right.legend(["Sửa đúng", "Sai thêm"], frameon=False, loc="upper center", ncol=2)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/phase5"))
    ap.add_argument("--cache", type=Path, default=Path("tmp/phase5"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    rows = [verify(args.out/str(s), args.cache/str(s)) for s in (42, 43, 44)]
    result = dict(rows=rows, statistics=summarize(rows))
    plot(rows, args.out/"comparison.png")
    write(args.out/"summary.json", result)
    print(result["statistics"])
