"""Render the offline Day 1 baseline dashboard as a standalone HTML page."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path


def render_dashboard(metrics: dict, matrix_png: bytes) -> str:
    columns = ("accuracy", "precision_sqli", "recall_sqli", "f1_sqli")
    rows = []
    for key, label in (("validation", "Validation"), ("test", "Test")):
        values = "".join(f"<td>{metrics[key][column]:.2%}</td>" for column in columns)
        rows.append(f'<tr><th scope="row">{label}</th>{values}</tr>')
    matrix = base64.b64encode(matrix_png).decode("ascii")
    return f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Baseline phát hiện SQL Injection</title>
  <style>
    * {{ box-sizing: border-box }}
    body {{ margin: 0; background: #eff5f3; color: #102923; font: 1rem/1.55 system-ui, sans-serif }}
    main {{ max-width: 56rem; margin: auto; padding: clamp(1rem, 5vw, 3rem) }}
    h1 {{ font-size: clamp(1.7rem, 5vw, 2.5rem); margin: 0; line-height: 1.15 }}
    h2 {{ font-size: 1.15rem; margin: 0 0 .75rem }}
    header p {{ color: #405d55; margin: .5rem 0 1.5rem }}
    section {{ background: #fff; padding: clamp(1rem, 4vw, 1.75rem); margin-bottom: 1rem;
               border: 1px solid #cbddd7; border-radius: .8rem }}
    .table-scroll {{ overflow-x: auto }}
    table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums }}
    th, td {{ padding: .45rem .65rem; text-align: right; white-space: nowrap }}
    th:first-child {{ text-align: left }}
    thead {{ background: #e4f2ed }}
    tbody tr + tr {{ border-top: 1px solid #cbddd7 }}
    img {{ display: block; max-width: 100%; height: auto; margin: auto }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Baseline phát hiện SQL Injection</h1>
      <p>Character TF-IDF và Logistic Regression trên HttpParamsDataset</p>
    </header>
    <section aria-labelledby="metrics">
      <h2 id="metrics">Kết quả Ngày 1</h2>
      <div class="table-scroll" tabindex="0" role="region" aria-labelledby="metrics">
        <table>
          <thead><tr><th scope="col">Tập dữ liệu</th><th scope="col">Accuracy</th>
            <th scope="col">Precision SQLi</th><th scope="col">Recall SQLi</th>
            <th scope="col">F1 SQLi</th></tr></thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </section>
    <section aria-labelledby="matrix">
      <h2 id="matrix">Ma trận nhầm lẫn trên tập test</h2>
      <img src="data:image/png;base64,{matrix}" alt="Ma trận nhầm lẫn của baseline trên tập test">
    </section>
  </main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/day1_demo.html"))
    args = parser.parse_args()

    metrics = json.loads((args.results_dir / "baseline_metrics.json").read_text(encoding="utf-8"))
    matrix = (args.results_dir / "baseline_confusion_matrix.png").read_bytes()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_dashboard(metrics, matrix), encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
