"""Evaluate several local attack families before/after adversarial training.

This produces a reproducible Table III-IV-style local benchmark.  It is
deliberately labelled as local: the official paper's external AdvSQLi/WAF
outputs are not part of the public source tree.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data.char_dataset import load_split
from src.evaluation.adversarial_training import (
    MUTATION_OPERATORS,
    _load_model,
    attack_recall,
    evaluate,
    generate_attacks,
)
from src.models.train_paper import digest
from src.rl.author_actions import AUTHOR_ACTIONS


ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "outputs/phase12/corpus"
BASELINE = ROOT / "outputs/phase12/aggregate/lambda_0.3.pt"
ROBUST = ROOT / "outputs/adversarial_training/round_02.pt"
OUT = ROOT / "outputs/adversarial_benchmark"

SUITES = {
    "author_reference": AUTHOR_ACTIONS,
    "all_local": MUTATION_OPERATORS,
    "surface": ("insert_comment", "randomize_case", "add_whitespace", "percent_encode",
                 "whitespace_substitute"),
    "semantic": ("keyword_split", "comment_rewrite", "operator_swap", "number_shuffle"),
}


def _sources(model, validation, limit):
    from src.evaluation.adversarial_training import _score_many
    candidates = [(i + 1, row.payload) for i, row in enumerate(validation.itertuples(index=False))
                  if int(row.label) == 1]
    scores = _score_many(model, [payload for _, payload in candidates])
    ranked = sorted(zip(scores, candidates), key=lambda item: item[0])
    return [pair[1] for pair in ranked if pair[0] >= 0.5][:limit]


def run(out=OUT, corpus=CORPUS, baseline=BASELINE, robust=ROBUST, source_limit=64,
        attempts=10, max_mutations=10, seed=42):
    out.mkdir(parents=True, exist_ok=True)
    data = {name: load_split(corpus / f"{name}.csv") for name in ("val", "test")}
    before, _ = _load_model(baseline)
    after, _ = _load_model(robust)
    sources = _sources(before, data["val"], source_limit)
    clean_before = evaluate(before, data["test"])
    clean_after = evaluate(after, data["test"])
    rows = []
    for suite, operators in SUITES.items():
        attacks = generate_attacks(before, sources, seed, attempts, max_mutations, operators)
        rows.append({
            "suite": suite,
            "operators": list(operators),
            "source_count": len(sources),
            "attacks": len(attacks),
            "attack_recall_before": attack_recall(before, attacks),
            "attack_recall_after_round_02": attack_recall(after, attacks),
            "clean_before": clean_before,
            "clean_after_round_02": clean_after,
            "attack_log_sha256": digest(out / f"{suite}_attacks.json") if (out / f"{suite}_attacks.json").exists() else None,
        })
        (out / f"{suite}_attacks.json").write_text(
            json.dumps({"suite": suite, "samples": [a.__dict__ for a in attacks]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rows[-1]["attack_log_sha256"] = digest(out / f"{suite}_attacks.json")

    report = {
        "protocol": "Table III-IV-style local adversarial benchmark",
        "baseline_checkpoint": str(baseline),
        "robust_checkpoint": str(robust),
        "baseline_sha256": digest(baseline),
        "robust_sha256": digest(robust),
        "corpus_sha256": {name: digest(corpus / f"{name}.csv") for name in ("val", "test")},
        "attempts": attempts,
        "max_mutations": max_mutations,
        "source_limit": source_limit,
        "seed": seed,
        "note": "Local mutation suites only; not the official external AdvSQLi/WAF-A-MoLE/GPTFuzzer evaluation.",
        "rows": rows,
    }
    (out / "table_iii_iv_local.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot(out, rows)
    return report


def _plot(out, rows):
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    x = range(len(frame))
    ax.bar([i - 0.18 for i in x], frame.attack_recall_before.fillna(0) * 100, width=.36, label="Trước")
    ax.bar([i + 0.18 for i in x], frame.attack_recall_after_round_02.fillna(0) * 100, width=.36, label="Sau round 02")
    ax.set_xticks(list(x), frame.suite)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Recall attack (%)")
    ax.set_title("Local adversarial suites · attack recall")
    ax.legend()
    fig.savefig(out / "figure7_attack_suites.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    ax.bar([i - 0.18 for i in x], [m["f1"] * 100 for m in frame.clean_before], width=.36, label="Clean trước")
    ax.bar([i + 0.18 for i in x], [m["f1"] * 100 for m in frame.clean_after_round_02], width=.36, label="Clean sau round 02")
    ax.set_xticks(list(x), frame.suite)
    ax.set_ylim(0, 105)
    ax.set_ylabel("F1 clean test (%)")
    ax.set_title("Local adversarial suites · clean F1")
    ax.legend()
    fig.savefig(out / "figure8_clean_f1.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--robust", type=Path, default=ROBUST)
    parser.add_argument("--source-limit", type=int, default=64)
    parser.add_argument("--attempts", type=int, default=10)
    parser.add_argument("--max-mutations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(**vars(args))
