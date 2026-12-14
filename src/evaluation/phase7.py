"""Compare the four matched HTTP classifiers on the same held-out rows."""
import argparse
import json
import platform
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns

import numpy as np
import torch

from src.models.train_paper import digest, measure, tensors, write
from src.models.train_phase7 import CELLS, DATA, OUT, SEEDS, build, hashes


def contrast(values):
    off = values["C"] - values["A"]
    on = values["D"] - values["B"]
    return dict(off=off, on=on, interaction=on-off)


def summarize(runs):
    indexed = {(r["seed"], r["cell"]): r for r in runs}
    if len(indexed) != len(runs) or set(indexed) != {(s, c) for s in SEEDS for c in CELLS}:
        raise ValueError("Expected one run per seed and cell")
    pairs = {}
    for seed in SEEDS:
        cells = {c: indexed[seed, c] for c in CELLS}
        pairs[seed] = contrast({c: 100*r["gate_rate"] for c, r in cells.items()})
    averages = {}
    for cell in CELLS:
        averages[cell] = {}
        for metric in ("gate_rate", "f1", "recall", "fpr", "mean_ms", "p50_ms", "p95_ms"):
            values = [indexed[s, cell][metric] for s in SEEDS]
            averages[cell][metric] = dict(mean=mean(values), sample_sd=stdev(values))
    effects = [p["interaction"] for p in pairs.values()]
    return dict(cells=averages, effects_pp=pairs,
                interaction_pp=dict(mean=mean(effects), sample_sd=stdev(effects)))


@torch.inference_mode()
def latency(model, inputs):
    model.eval()
    for x in inputs[:20]:
        model(x).softmax(1)
    times = []
    for x in inputs:
        start = perf_counter_ns()
        model(x).softmax(1)
        times.append((perf_counter_ns()-start)/1e6)
    return dict(mean_ms=mean(times), p50_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)))


def load_run(root, entry):
    seed, cell = entry["seed"], entry["cell"]
    path = root / f"{seed}_{cell}.pt"
    if digest(path) != entry["sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["seed"], state["cell"], state["attention"], state["penalty"]) != (seed, cell, *CELLS[cell]):
        raise ValueError("Checkpoint configuration mismatch")
    model = build(state["attention"])
    model.load_state_dict(state["model_state"])
    return model.eval()


def plot(runs, path):
    from matplotlib.figure import Figure

    counts = {(r["seed"], r["cell"]): r["in_band"] for r in runs}
    fig = Figure(figsize=(9, 3.8), layout="constrained")
    axes = fig.subplots(1, len(SEEDS), sharey=True)
    for ax, seed in zip(axes, SEEDS):
        for pair, label, color, offset in (("AC", "Tắt Attention", "#0a706c", -.085),
                                           ("BD", "Bật Attention", "#a74814", .085)):
            values = [counts[seed, c] for c in pair]
            xs = [offset, 1+offset]
            ax.plot(xs, values, "o-", color=color, label=label, linewidth=2)
            for x, value in zip(xs, values):
                ax.annotate(str(value), (x, value), xytext=(0, 7), textcoords="offset points",
                            ha="center", color=color, weight="bold")
        ax.set_title(f"Seed {seed}")
        ax.set_xticks([0, 1], ["λ = 0", "λ = 0,3"])
        ax.set(xlim=(-.32, 1.32), ylim=(-.25, max(counts.values())*1.22+1))
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Số mẫu trong vùng RL")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    fig.suptitle("Ảnh hưởng của Confidence Penalty trên 6.032 mẫu test", weight="bold")
    fig.savefig(path, dpi=160)


def evaluate(root, out):
    config = json.loads((root / "config.json").read_bytes())
    if config["sha256"] != hashes():
        raise ValueError("Training and evaluation data differ")
    torch.set_num_threads(config["threads"])
    history = json.loads((root / "history.json").read_bytes())
    x, y = tensors(DATA / "test.csv")
    ids = np.random.RandomState(42).choice(len(x), 256, replace=False)
    inputs = x[ids].split(1)
    scores = dict(row=np.arange(1, len(x)+1), label=y.numpy(), timing_rows=ids+1)
    runs = []
    for entry in history:
        model = load_run(root, entry)
        stats, p = measure(model, (x, y))
        seed, cell = entry["seed"], entry["cell"]
        scores[f"{seed}_{cell}"] = p.numpy()
        tn, fp = stats["matrix"][0]
        runs.append(dict(seed=seed, cell=cell, **stats, gate_rate=stats["in_band"]/len(x),
                         fpr=fp/(tn+fp), **latency(model, inputs)))
        print(seed, cell, stats["in_band"], stats["f1"], flush=True)
    report = summarize(runs)
    out.mkdir(exist_ok=True, parents=True)
    plot(runs, out / "interaction.png")
    np.savez_compressed(out / "scores.npz", **scores)
    write(out / "summary.json", dict(runs=runs, **report, cpu=platform.processor(),
                                     timing_rows=len(ids), warmup=20, batch=1, threads=config["threads"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    evaluate(args.source, args.out)
