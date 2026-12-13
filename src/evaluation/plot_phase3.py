"""Plot the validation history without reading test scores."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(out):
    rows = json.loads((out/"history.json").read_text())
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    fig.suptitle("Double DQN  ·  Huấn luyện và kiểm tra trên validation", weight="bold")
    for ax, key, label, color in zip(axes[:2], ["loss", "mean_episode_reward"],
                                     ["Loss có trọng số", "Reward trung bình mỗi lượt"],
                                     ["#135684", "#00796b"]):
        ax.plot(epochs, [r[key] for r in rows], color=color, marker="o")
        ax.set_title(label)
    for key, name, color in (("ddqn", "CNN + DDQN", "#00695c"), ("cnn", "CNN", "#ad5318")):
        axes[2].plot(epochs, [100*r["validation"][key]["f1"] for r in rows],
                     marker="o", color=color, label=name)
    axes[2].set_title("F1 validation (%)")
    axes[2].legend(loc="center", frameon=False)
    axes[2].margins(y=.5)
    for ax in axes:
        ax.set(xticks=epochs, xlabel="Epoch")
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out/"training.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", nargs="?", type=Path, default=Path("outputs/phase3"))
    plot(parser.parse_args().out)
