"""Verify saved checkpoints and plot held-out predictions without raw text."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
import torch

from src.models.paper_cnn import PaperCNN
from src.models.train_paper import digest, measure, tensors, write


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"]["architecture"] != "paper_cnn_v1":
        raise ValueError("Unexpected architecture")
    model = PaperCNN()
    model.load_state_dict(state["model_state"])
    return model.eval()


def plot(out, data_dir):
    config = json.loads((out/"config.json").read_text())
    metrics = json.loads((out/"metrics.json").read_text())
    data_dir = data_dir or Path(config["data"])
    for split in ("test", "val"):
        if digest(data_dir/f"{split}.csv") != config["sha256"][split]:
            raise ValueError("Split checksum mismatch")
    test = tensors(data_dir/"test.csv")
    y = test[1].numpy()
    x = np.arange(1, len(y)+1)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
    fig.suptitle(f"Điểm SQLi trên {len(y):,} mẫu test  •  CLCNN", fontsize=16, weight="bold")
    matrix, panels = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    matrix.suptitle("Ma trận nhầm lẫn trên tập test", fontsize=15, weight="bold")
    predictions = {}
    for ax, panel, penalty in zip(axes, panels, (0.0, 0.3)):
        name = f"lambda_{penalty:.1f}"
        path = out/f"{name}.pt"
        if digest(path) != metrics[name]["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        result, probs = measure(load_checkpoint(path), test)
        if result["matrix"] != metrics[name]["test"]["matrix"] or result["in_band"] != metrics[name]["test"]["in_band"]:
            raise ValueError("Metrics differ from training run")
        p = probs.numpy()
        predictions[name] = p
        title = f"λ = {penalty:.1f}   ·   F1 {result['f1']:.2%}"
        ax.set_title(title + f"   ·   Vùng 40–60% có {result['in_band']:,} mẫu", loc="left")
        ax.axhspan(0.4, 0.6, color="#ffe6a6", alpha=.72)
        ax.axhline(.5, linestyle="--", color="#58451c", linewidth=.7)
        for label, color, text in [(0, "#156198", "Benign"), (1, "#c04038", "SQLi")]:
            use = y == label
            ax.scatter(x[use], p[use], s=3, linewidths=0, alpha=.55, color=color, label=text)
        ax.set(ylabel="Điểm SQLi", ylim=(-.03, 1.03), xlim=(0, len(y)+1))
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, markerscale=4)
        ConfusionMatrixDisplay(np.array(result["matrix"]), display_labels=["Benign","SQLi"]).plot(
            ax=panel, colorbar=False, values_format="d", cmap="Blues")
        panel.set(title=title, xlabel="Nhãn dự đoán", ylabel="Nhãn thật")
    axes[-1].set_xlabel("Thứ tự mẫu trong tập test")
    fig.savefig(out/"figure6.png", dpi=155)
    matrix.savefig(out/"confusion.png", dpi=155)
    plt.close("all")
    np.savez_compressed(out/"test_scores.npz", row=x, label=y, **predictions)
    a, b = (p > .5 for p in predictions.values())
    write(out/"paired.json", {
        "fixed": int(((a != y) & (b == y)).sum()),
        "introduced": int(((a == y) & (b != y)).sum()),
        "both_wrong": int(((a != y) & (b != y)).sum()),
        "both_correct": int(((a == y) & (b == y)).sum()),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    plot(args.out, args.data)
