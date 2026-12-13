"""Audit saved, row-aligned predictions and compare with Yu et al., Table II."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.data.char_dataset import load_split
from src.evaluation.metrics import binary_metrics
from src.models.phase4 import MODELS, frequencies, restore, token_tensor
from src.models.train_paper import digest, write


# Yu et al., IEEE TDSC vol. 23, p. 6916, DOI 10.1109/TDSC.2026.3669652.
FIELDS = ("accuracy", "precision", "recall", "f1")
PAPER = {
    "ANN": (.9366, .9505, .8834, .9157),
    "LSTM": (.9729, .9837, .9462, .9646),
    "TextCNN": (.9730, .9882, .9421, .9646),
    "CLCNN": (.9736, .9679, .9643, .9661),
    "CLCNN + RL": (.9721, .9637, .9647, .9642),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified(labels, predicted, reported):
    if len(predicted) != len(labels):
        raise ValueError("Wrong number of predictions")
    metrics = binary_metrics(labels, predicted)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1]).tolist()
    if any(abs(metrics[key] - reported[key]) > 1e-10 for key in FIELDS):
        raise ValueError("Metrics differ from predictions")
    if "matrix" in reported and matrix != reported["matrix"]:
        raise ValueError("Confusion matrix mismatch")
    if "fp" in reported and (reported["fp"], reported["fn"]) != (matrix[0][1], matrix[1][0]):
        raise ValueError("Error counts differ")
    return dict(**metrics, fp=matrix[0][1], fn=matrix[1][0], matrix=matrix)


def summarize(name, rows):
    result = {"model": name, "runs": len(rows)}
    for k in (*FIELDS, "fp", "fn"):
        sample = [r[k] for r in rows]
        result[k] = float(mean(sample))
        result[k+"_sd"] = float(stdev(sample)) if len(rows) > 1 else None
    reference = dict(zip(FIELDS, PAPER[name]))
    result["paper"] = reference
    result["delta_f1_pp"] = (result["f1"]-reference["f1"])*100
    return result


def collect(root, out):
    cfg = read(out/"config.json")
    original = root/"phase12/aggregate"
    hybrid = root/"phase3"
    data = root/"phase12/corpus"
    hashes = {s:digest(data/f"{s}.csv") for s in ("train", "val", "test")}
    if not (hashes == cfg["sha256"] == read(original/"config.json")["sha256"]
            == read(hybrid/"config.json")["data_sha256"]):
        raise ValueError("Models were trained or evaluated on different splits")
    frame = load_split(data/"test.csv")
    labels = frame.label.to_numpy()
    sample = np.random.default_rng(42).choice(len(frame), 128, replace=False)
    sample_texts = frame.payload.iloc[sample].tolist()
    runs, curves = [], {}
    metadata = read(out/"metrics.json")
    with np.load(out/"predictions.npz") as p:
        if not np.array_equal(labels, p["label"]):
            raise ValueError("Test row order changed")
        for name in MODELS:
            curves[name] = []
            for seed in cfg["seeds"]:
                key = f"{name}_{seed}"
                path = out/"runs"/(key+".pt")
                hist = read(path.with_suffix(".json"))
                record = metadata[key]
                best = max(hist, key=lambda step: step["val"]["f1"])
                if record["checkpoint_sha256"] != digest(path):
                    raise ValueError("Changed checkpoint: "+key)
                model, state = restore(path)
                if (not best["epoch"] == state["epoch"] == record["epoch"] or state["config"] != cfg
                        or state["name"] != name or state["seed"] != seed or len(hist) != cfg["epochs"]):
                    raise ValueError("Inconsistent checkpoint: "+key)
                features = frequencies(sample_texts) if name == "ANN" else token_tensor(sample_texts, state["vocab"])
                with torch.inference_mode():
                    values = model(features).softmax(1)[:, 1].numpy()
                np.testing.assert_allclose(values, p[key][sample], atol=1e-5, rtol=1e-5)
                metrics = verified(labels, p[key] > .5, record["test"])
                runs.append(dict(model=name, seed=seed, epoch=best["epoch"], **metrics))
                curves[name].append([step["val"]["f1"] for step in hist])
    baseline = read(original/"metrics.json")["lambda_0.3"]
    agent = read(hybrid/"metrics.json")
    if (digest(original/"lambda_0.3.pt") != baseline["sha256"]
            or baseline["sha256"] != read(hybrid/"config.json")["checkpoint_sha256"]
            or digest(hybrid/"best.pt") != agent["policy_sha256"]):
        raise ValueError("Inconsistent classifier or agent")
    with np.load(original/"test_scores.npz") as p:
        if not np.array_equal(labels, p["label"]):
            raise ValueError("Phase 2 label mismatch")
        scores = p["lambda_0.3"]
    runs.append(dict(model="CLCNN", seed=read(original/"config.json")["seed"], epoch=baseline["epoch"],
                     **verified(labels, scores > .5, baseline["test"])))
    episodes = [json.loads(line) for line in (hybrid/"test_episodes.jsonl").read_text().splitlines()]
    gate = np.flatnonzero((scores >= .4) & (scores <= .6))
    if [e["row"]-1 for e in episodes] != gate.tolist():
        raise ValueError("Incorrect set of gated predictions")
    if any(e["label"] != labels[i] or abs(e["before"]-scores[i]) > .0001 for i, e in zip(gate, episodes)):
        raise ValueError("Episode input mismatch")
    scores[gate] = [e["steps"][-1]["score"] for e in episodes]
    runs.append(dict(model="CLCNN + RL", seed=read(hybrid/"config.json")["seed"], epoch=agent["epoch"],
                     **verified(labels, scores > .5, agent["test"]["ddqn"])))
    return runs, curves


def plots(out, runs, curves):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained", sharey=True)
    for ax, (name, lines) in zip(axes, curves.items()):
        for r, values in zip([r for r in runs if r["model"] == name], lines):
            x = np.arange(len(values))+1
            ax.plot(x, np.array(values)*100, marker="o", label=f"Seed {r['seed']}")
        ax.set(title=name, xlabel="Epoch", xticks=x)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("F1 validation (%)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("F1 theo epoch trên cùng 40.000 mẫu validation", weight="bold")
    fig.savefig(out/"validation.png", dpi=155)
    plt.close(fig)
    rows = [r for r in runs if r["model"] in MODELS]
    n = len(rows)//3
    fig, axes = plt.subplots(3, n, figsize=(3.6*n, 10.5), layout="constrained", squeeze=False)
    for ax, row in zip(axes.flat, rows):
        ConfusionMatrixDisplay(np.array(row["matrix"]), display_labels=["Benign","SQLi"]).plot(
            ax=ax, colorbar=False, values_format="d", cmap="Blues")
        ax.set(title=f"{row['model']} · seed {row['seed']}", xlabel="Dự đoán", ylabel="Nhãn thật")
    fig.suptitle("Ma trận nhầm lẫn trên tập test", weight="bold")
    fig.savefig(out/"confusion.png", dpi=145)
    plt.close(fig)


def export(out, runs, curves):
    summary = [summarize(name, [r for r in runs if r["model"] == name]) for name in PAPER]
    write(out/"comparison.json", dict(summary=summary, runs=runs))
    fields = ["model", "seed", "epoch", *FIELDS, "fp", "fn"]
    with (out/"runs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv_out = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        csv_out.writeheader()
        csv_out.writerows(runs)
    lines = ["# Đối chiếu Table II · 40.000 mẫu test", "",
             "Chỉ số trung bình của mỗi mô hình trên bộ dữ liệu tái dựng. Dấu ± là độ lệch chuẩn mẫu "
             "giữa các seed. Chênh lệch F1 tính bằng điểm phần trăm so với bảng II, trang 6916 của "
             "[Yu và cộng sự](https://doi.org/10.1109/TDSC.2026.3669652).", "",
             "| Mô hình | Lần chạy | Accuracy | Precision | Recall | F1 | F1 bài báo | Chênh lệch |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        values = [f"{100*r[k]:.3f}" + (f" ± {100*r[k+'_sd']:.3f}" if r["runs"] > 1 else "")+"%" for k in FIELDS]
        lines.append(f"| {r['model']} | {r['runs']} | " + " | ".join(values)
                     + f" | {r['paper']['f1']:.2%} | {r['delta_f1_pp']:+.3f} |")
    lines.extend(["", "CLCNN dùng λ = 0,3 trước hiệu chỉnh BatchNorm. CLCNN + RL dùng Double DQN "
                  "rút gọn với cùng checkpoint. Hai dòng này dùng lại seed 42, chưa đo biến thiên giữa các seed.",
                  "", "Cùng tập test không có nghĩa là cùng dữ liệu hoặc cấu hình với bài báo. "
                  "Không dùng chênh lệch này để kết luận mô hình vượt tác giả. Ba WAF chưa được tái hiện.",
                  "", "[Từng lần chạy](runs.csv) · [Ma trận nhầm lẫn](confusion.png) · [Đường học](validation.png)"])
    (out/"TABLE_II.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    plots(out, runs, curves)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/phase4"))
    args = parser.parse_args()
    export(args.out, *collect(Path("outputs"), args.out))
