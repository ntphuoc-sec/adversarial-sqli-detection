"""Plot the local multi-round adversarial-training evidence."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make(root):
    report = json.loads((root / "summary.json").read_bytes())
    history = report["history"]
    rounds = [0] + [row["round"] for row in history]
    attack = [None] + [row["attack_recall_after"] for row in history]
    clean_recall = [history[0]["clean_before"]["recall"]] + [row["clean_after"]["recall"] for row in history]
    clean_f1 = [history[0]["clean_before"]["f1"]] + [row["clean_after"]["f1"] for row in history]
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    ax.plot(rounds[1:], [x * 100 if x is not None else math.nan for x in attack[1:]],
            marker="o", label="Recall attack sau huấn luyện")
    ax.plot(rounds, [x * 100 for x in clean_recall], marker="x", label="Recall clean test")
    ax.set(xlabel="Vòng adversarial training", ylabel="Recall (%)", ylim=(0, 105),
           title="AdvSQLi(R)-style · Recall theo vòng")
    ax.legend(loc="lower right")
    fig.savefig(root / "figure7_recall.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    ax.plot(rounds, [x * 100 for x in clean_f1], marker="o", color="#b33c48")
    ax.set(xlabel="Vòng adversarial training", ylabel="F1 clean test (%)", ylim=(0, 105),
           title="AdvSQLi(R)-style · F1 trên tập chuẩn")
    for x, y in zip(rounds, clean_f1):
        ax.annotate(f"{y:.2%}", (x, y * 100), textcoords="offset points", xytext=(0, 7), ha="center")
    fig.savefig(root / "figure8_f1.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/adversarial_training"))
    make(parser.parse_args().root)
