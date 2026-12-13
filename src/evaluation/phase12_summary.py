"""Audit the two trained pairs and render a compact Markdown results table."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from src.models.train_paper import digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(directory):
    config = read(directory/"config.json")
    history = read(directory/"history.json")
    audit = read(directory/"data_check.json")
    metrics = read(directory/"metrics.json")
    lines = []
    for split, expected in config["sha256"].items():
        if expected != audit["splits"][split]["sha256"]:
            raise ValueError(f"Data changed: {split}")
    with np.load(directory/"test_scores.npz") as scores:
        for penalty in (0., 0.3):
            key = f"lambda_{penalty:.1f}"
            trials = [r for r in history if r["penalty"] == penalty]
            best = max(trials, key=lambda r: r["validation"]["f1"])
            result = metrics[key]
            if (len(trials) != config["epochs"] or best["epoch"] != result["epoch"]
                    or result["sha256"] != digest(directory/(key+".pt"))):
                raise ValueError("Incomplete or inconsistent training records")
            cm = confusion_matrix(scores["label"], scores[key] > .5, labels=[0, 1])
            test = result["test"]
            if cm.tolist() != test["matrix"] or test["count"] != audit["splits"]["test"]["rows"]:
                raise ValueError("Test predictions disagree with metrics")
            lines.append(f"| {penalty:.1f} | {result['epoch']} | {result['val']['f1']:.3%} | "
                         f"{test['accuracy']:.3%} | {test['precision']:.3%} | {test['recall']:.3%} | "
                         f"{test['f1']:.3%} | {cm[0,1]} | {cm[1,0]} | "
                         f"{test['in_band']:,} ({test['in_band']/test['count']:.2%}) |")
    pair = read(directory/"paired.json")
    if sum(pair.values()) != test["count"]:
        raise ValueError("Missing paired predictions")
    lines.extend(["", f"Đổi từ λ = 0 sang 0,3 sửa đúng {pair['fixed']:,} mẫu và làm sai thêm "
                  f"{pair['introduced']:,} mẫu. Hai cấu hình cùng sai {pair['both_wrong']:,} mẫu.",
                  "", f"[Phân bố điểm]({directory.name}/figure6.png) · "
                  f"[Ma trận nhầm lẫn]({directory.name}/confusion.png) · "
                  f"[Nhật ký]({directory.name}/history.json) · [Chỉ số]({directory.name}/metrics.json)", ""])
    if directory.name == "aggregate":
        lines.extend(["### Phép đo bổ sung sau hiệu chỉnh BatchNorm", "",
                      "Đây là phân tích bổ sung sau khi đã xem kết quả chính. Thống kê lớp BatchNorm "
                      "ở đầu phân loại được tính lại từ 4.096 dòng train khi tắt dropout. "
                      "Không thay trọng số đã học. Tập test đã dùng lại nên cần xác nhận trên dữ liệu độc lập.",
                      "", "| λ | F1 validation | F1 test | Precision | Recall | Báo nhầm | Bỏ sót | Vùng bất định |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for key in ("lambda_0.0", "lambda_0.3"):
            diag = read(directory/f"{key}_bn_check.json")
            if digest(directory/"calibrated"/f"{key}.pt") != diag["calibrated_sha256"]:
                raise ValueError("Changed candidate")
            t = diag["test_after"]
            lines.append(f"| {key[-3:]} | {diag['validation_after']['f1']:.3%} | {t['f1']:.3%} | "
                         f"{t['precision']:.3%} | {t['recall']:.3%} | {t['matrix'][0][1]} | "
                         f"{t['matrix'][1][0]} | {t['in_band']} |")
        lines.append("")
    return lines


if __name__ == "__main__":
    root = Path("outputs/phase12")
    lines = ["# Kết quả kiểm chứng CLCNN", "",
             "Mỗi cấu hình dùng seed 42. Chọn epoch theo F1 validation cao nhất, ưu tiên epoch sớm "
             "khi bằng điểm. Các chỉ số sau cột F1 validation đều đo trên test. "
             "Vùng bất định gồm cả hai biên 40% và 60%.", ""]
    for folder, name in (("aggregate", "Tập tổng hợp tái dựng · 200.000 dòng"),
                         ("http", "HttpParamsDataset · 30.156 dòng")):
        lines.extend([f"## {name}", "", "| λ | Epoch | F1 validation | Accuracy | Precision | Recall | "
                      "F1 test | Báo nhầm | Bỏ sót | Vùng bất định |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        lines.extend(summarize(root/folder))
    lines.extend(["Không so sánh trực tiếp điểm của hai tập vì dữ liệu và số epoch khác nhau. "
                  "Lượt nằm trong vùng bất định chỉ là ứng viên cho RL. Chưa chạy RL trên các checkpoint này.",
                  "", "[Nguồn và mã kiểm tra](corpus/manifest.json)"])
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
