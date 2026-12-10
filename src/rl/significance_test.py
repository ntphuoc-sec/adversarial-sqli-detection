"""McNemar test cho paired binary (label_before vs label_after) từ day5_rl_eval.json.

McNemar phù hợp vì mỗi mẫu test sinh ra 2 quan sát phụ thuộc (trước/sau),
và ta muốn biết policy có làm thay đổi phân bố đúng/sai một cách có ý nghĩa
hay không. Không dùng two-proportion z-test vì hai mẫu không độc lập.
"""
import json
import math
from pathlib import Path


def mcnemar(b: int, c: int) -> dict:
    """b: before-wrong→after-right. c: before-right→after-wrong."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n": 0, "stat": 0.0, "p_value": 1.0}
    # McNemar với continuity correction
    stat = (abs(b - c) - 1) ** 2 / n
    # p-value từ chi-square 1 bậc tự do
    p = math.erfc(math.sqrt(stat / 2))
    return {"b": b, "c": c, "n": n, "stat": round(stat, 4), "p_value": round(p, 6)}


def analyze(episodes: list[dict]) -> dict:
    sqli = [e for e in episodes if e["true_label"] == 1]
    benign = [e for e in episodes if e["true_label"] == 0]

    # Recall: đúng là label_after == 1
    sqli_b = sum(1 for e in sqli if e["label_before"] == 0 and e["label_after"] == 1)
    sqli_c = sum(1 for e in sqli if e["label_before"] == 1 and e["label_after"] == 0)
    # FPR: "đúng" là label_after == 0 (không nhầm)
    fp_b = sum(1 for e in benign if e["label_before"] == 1 and e["label_after"] == 0)
    fp_c = sum(1 for e in benign if e["label_before"] == 0 and e["label_after"] == 1)

    return {
        "sqli_n": len(sqli),
        "recall_improved": sqli_b,
        "recall_worsened": sqli_c,
        "recall_mcnemar": mcnemar(sqli_b, sqli_c),
        "benign_n": len(benign),
        "fp_fixed": fp_b,
        "fp_introduced": fp_c,
        "fp_mcnemar": mcnemar(fp_b, fp_c),
    }


def main() -> None:
    path = Path("results/day5_rl_eval.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    result = analyze(data["episodes"])
    print(json.dumps(result, indent=2))
    out = Path("results/day5_rl_significance.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved:", out)


if __name__ == "__main__":
    main()