"""T18 - Do latency va ra soat loi demo.

Do latency cua ham predict() tren tap test chuan va tren mot bo case bien
(empty string, payload qua dai, unicode, ky tu dac biet...), ghi log loi
va xuat bao cao JSON + Markdown.

Cach chay (tu thu muc goc repo, sau khi kich hoat .venv):

    python -m src.evaluation.measure_latency \
        --checkpoint results/cnn/best.pt \
        --data data/processed/test.csv \
        --n-samples 500 \
        --output results/day6_latency.json \
        --report docs/DAY6_LATENCY_REPORT.md

Script nay import CNNPredictor tu src/models/predict_cnn.py. Neu vi tri file
thay doi sau nay, sua lai dong import ben duoi cho khop.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from src.models.predict_cnn import CNNPredictor


PAYLOAD_COL_CANDIDATES = ["payload", "query", "text", "sample", "input"]
LABEL_COL_CANDIDATES = ["label", "target", "class", "y"]

EDGE_CASES: list[tuple[str, str]] = [
    ("empty_string", ""),
    ("whitespace_only", "   "),
    ("very_long_201_chars", "a" * 201),
    ("very_long_1000_chars", "' OR '1'='1" * 90),
    ("unicode_basic", "SELECT * FROM users WHERE name='Nguyễn Văn A'"),
    ("unicode_emoji", "admin' OR 1=1 -- 😀🔥"),
    ("sql_comment_obfuscated", "SeLeCt/**/*  FrOm  users--"),
    ("url_encoded", "%27%20OR%20%271%27%3D%271"),
    ("null_byte_like", "admin'%00OR 1=1"),
    ("mixed_special_chars", "'; DROP TABLE users; --\t\n\r"),
]


def detect_column(fieldnames: list[str], candidates: list[str], fallback_index: int) -> str:
    lower_map = {name.lower(): name for name in fieldnames}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    if fallback_index < len(fieldnames):
        return fieldnames[fallback_index]
    raise ValueError(f"Khong tim duoc cot phu hop trong {fieldnames}")


def load_payloads(csv_path: Path, n_samples: int | None, payload_col: str | None) -> list[str]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"File {csv_path} khong co header hop le")
        col = payload_col or detect_column(reader.fieldnames, PAYLOAD_COL_CANDIDATES, 0)
        payloads = [row[col] for row in reader if row.get(col) is not None]
    if n_samples is not None and n_samples < len(payloads):
        # lay mau rai deu thay vi chi lay N dong dau, de dai dien hon
        step = max(1, len(payloads) // n_samples)
        payloads = payloads[::step][:n_samples]
    return payloads


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def summarize(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"count": 0}
    return {
        "count": len(latencies_ms),
        "mean_ms": round(statistics.mean(latencies_ms), 4),
        "median_ms": round(statistics.median(latencies_ms), 4),
        "stdev_ms": round(statistics.stdev(latencies_ms), 4) if len(latencies_ms) > 1 else 0.0,
        "min_ms": round(min(latencies_ms), 4),
        "p95_ms": round(percentile(latencies_ms, 95), 4),
        "p99_ms": round(percentile(latencies_ms, 99), 4),
        "max_ms": round(max(latencies_ms), 4),
        "total_s": round(sum(latencies_ms) / 1000, 4),
    }


def time_predict(predictor: CNNPredictor, payload: str) -> tuple[float, dict[str, Any] | None, str | None]:
    """Tra ve (latency_ms, result, error_message). result=None neu loi."""
    start = time.perf_counter()
    try:
        result = predictor.predict(payload)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return elapsed_ms, result, None
    except Exception as exc:  # noqa: BLE001 - muon bat moi loi de log lai, khong de crash script
        elapsed_ms = (time.perf_counter() - start) * 1000
        error_message = f"{type(exc).__name__}: {exc}"
        return elapsed_ms, None, error_message


def run_warmup(predictor: CNNPredictor, warmup_rounds: int) -> None:
    for _ in range(warmup_rounds):
        try:
            predictor.predict("SELECT * FROM warmup_table WHERE id=1")
        except Exception:  # noqa: BLE001 - warmup khong can quan tam loi
            pass


def measure_dataset(predictor: CNNPredictor, payloads: list[str]) -> tuple[list[float], list[dict[str, Any]]]:
    latencies: list[float] = []
    errors: list[dict[str, Any]] = []
    for idx, payload in enumerate(payloads):
        elapsed_ms, result, error_message = time_predict(predictor, payload)
        if error_message is not None:
            errors.append({
                "index": idx,
                "payload_preview": payload[:80],
                "payload_length": len(payload),
                "error": error_message,
            })
            continue
        latencies.append(elapsed_ms)
    return latencies, errors


def measure_edge_cases(predictor: CNNPredictor) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for name, payload in EDGE_CASES:
        elapsed_ms, result, error_message = time_predict(predictor, payload)
        if error_message is not None:
            errors.append({
                "case": name,
                "payload_preview": payload[:80],
                "payload_length": len(payload),
                "error": error_message,
                "traceback": traceback.format_exc(limit=3),
            })
            continue
        results.append({
            "case": name,
            "payload_length": len(payload),
            "latency_ms": round(elapsed_ms, 4),
            "label": result["label"],
            "sqli_confidence": round(result["sqli_confidence"], 6),
        })
    return results, errors


def write_markdown_report(report_path: Path, dataset_stats: dict, edge_results: list[dict],
                           dataset_errors: list[dict], edge_errors: list[dict],
                           dataset_name: str, n_samples: int) -> None:
    lines = [
        "# T18 - Latency va ra soat loi demo",
        "",
        f"Tap du lieu: `{dataset_name}` ({n_samples} mau).",
        "",
        "## Latency tren tap test chuan",
        "",
        "| Chi so | Gia tri |",
        "|---|---:|",
    ]
    for key, label in [
        ("count", "So mau"), ("mean_ms", "Trung binh (ms)"),
        ("median_ms", "Median (ms)"), ("stdev_ms", "Do lech chuan (ms)"),
        ("min_ms", "Min (ms)"), ("p95_ms", "P95 (ms)"),
        ("p99_ms", "P99 (ms)"), ("max_ms", "Max (ms)"),
    ]:
        if key in dataset_stats:
            lines.append(f"| {label} | {dataset_stats[key]} |")

    lines += ["", "## Ket qua tren cac case bien (edge cases)", "",
              "| Case | Do dai payload | Latency (ms) | Nhan | Confidence SQLi |",
              "|---|---:|---:|---|---:|"]
    for r in edge_results:
        lines.append(
            f"| {r['case']} | {r['payload_length']} | {r['latency_ms']} | "
            f"{r['label']} | {r['sqli_confidence']:.6f} |"
        )

    all_errors = dataset_errors + edge_errors
    lines += ["", f"## Loi phat hien ({len(all_errors)})", ""]
    if not all_errors:
        lines.append("Khong phat hien loi nao trong lan chay nay.")
    else:
        lines += ["| Nguon | Payload (rut gon) | Do dai | Loi |", "|---|---|---:|---|"]
        for e in dataset_errors:
            lines.append(
                f"| test set #{e['index']} | `{e['payload_preview']}` | "
                f"{e['payload_length']} | {e['error']} |"
            )
        for e in edge_errors:
            lines.append(
                f"| edge case: {e['case']} | `{e['payload_preview']}` | "
                f"{e['payload_length']} | {e['error']} |"
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="results/cnn/best.pt")
    parser.add_argument("--data", default="data/processed/test.csv")
    parser.add_argument("--payload-col", default=None, help="Ten cot payload, auto-detect neu bo trong")
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="results/day6_latency.json")
    parser.add_argument("--report", default="docs/DAY6_LATENCY_REPORT.md")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    data_path = Path(args.data)
    output_path = Path(args.output)
    report_path = Path(args.report)

    if not checkpoint_path.exists():
        print(f"[LOI] Khong tim thay checkpoint: {checkpoint_path}", file=sys.stderr)
        return 1
    if not data_path.exists():
        print(f"[LOI] Khong tim thay du lieu: {data_path}", file=sys.stderr)
        return 1

    print(f"Dang nap checkpoint: {checkpoint_path} ...")
    predictor = CNNPredictor(checkpoint_path, device=args.device)

    print(f"Dang nap du lieu tu: {data_path} ...")
    payloads = load_payloads(data_path, args.n_samples, args.payload_col)
    print(f"Da nap {len(payloads)} payload de do latency.")

    print(f"Warmup {args.warmup} lan...")
    run_warmup(predictor, args.warmup)

    print("Dang do latency tren tap test chuan...")
    latencies, dataset_errors = measure_dataset(predictor, payloads)
    dataset_stats = summarize(latencies)

    print("Dang chay cac edge case...")
    edge_results, edge_errors = measure_edge_cases(predictor)

    result_payload = {
        "data_source": str(data_path),
        "checkpoint": str(checkpoint_path),
        "device": args.device,
        "n_samples_requested": args.n_samples,
        "n_samples_actual": len(payloads),
        "dataset_latency_stats": dataset_stats,
        "dataset_errors": dataset_errors,
        "edge_case_results": edge_results,
        "edge_case_errors": edge_errors,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Da luu ket qua JSON: {output_path}")

    write_markdown_report(report_path, dataset_stats, edge_results, dataset_errors,
                           edge_errors, str(data_path), len(payloads))
    print(f"Da luu bao cao Markdown: {report_path}")

    print("\n=== TOM TAT ===")
    print(json.dumps(dataset_stats, ensure_ascii=False, indent=2))
    total_errors = len(dataset_errors) + len(edge_errors)
    print(f"Tong so loi phat hien: {total_errors}")
    if total_errors > 0:
        print("[CANH BAO] Co loi xay ra khi chay demo, xem chi tiet trong file bao cao.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())