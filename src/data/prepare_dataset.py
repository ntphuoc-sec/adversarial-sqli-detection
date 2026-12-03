"""Build a reproducible binary benign-vs-SQLi dataset from HttpParamsDataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42
LABEL_MAP = {"norm": 0, "sqli": 1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a binary SQLi dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/http_params_payload_full.csv"),
        help="Source CSV from HttpParamsDataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for train.csv, val.csv, and test.csv.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("results/dataset_summary.json"),
        help="Path for the dataset summary JSON.",
    )
    return parser.parse_args()


def validate_and_clean(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"payload"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required source columns: {sorted(missing)}")

    # HttpParamsDataset stores detailed classes (including `sqli`) in
    # `attack_type`; its `label` only distinguishes norm/anom. Prefer the
    # detailed column so XSS, command injection, and path traversal do not
    # accidentally become SQLi examples.
    class_column = "attack_type" if "attack_type" in frame.columns else "label"
    clean = frame.loc[frame[class_column].isin(LABEL_MAP), ["payload", class_column]].copy()
    clean = clean.rename(columns={class_column: "label"})
    clean["payload"] = clean["payload"].fillna("").astype(str).str.strip()
    clean = clean[clean["payload"].ne("")]
    clean["label"] = clean["label"].map(LABEL_MAP).astype(int)

    # Identical strings must not occur in both train and test sets.
    conflicting = clean.groupby("payload")["label"].nunique()
    conflicted_payloads = conflicting[conflicting > 1].index
    clean = clean[~clean["payload"].isin(conflicted_payloads)]
    clean = clean.drop_duplicates(subset=["payload"], keep="first").reset_index(drop=True)
    return clean


def split_dataset(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train, temporary = train_test_split(
        frame,
        test_size=0.40,
        random_state=RANDOM_SEED,
        stratify=frame["label"],
    )
    validation, test = train_test_split(
        temporary,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temporary["label"],
    )
    return {"train": train, "val": validation, "test": test}


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(
            f"Dataset not found: {args.input}. Download the source described in data/DATASET.md."
        )

    source = pd.read_csv(args.input)
    clean = validate_and_clean(source)
    splits = split_dataset(clean)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split = split.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
        split.to_csv(args.output_dir / f"{name}.csv", index=False)

    summary = {
        "source_rows": int(len(source)),
        "binary_rows_after_cleaning": int(len(clean)),
        "random_seed": RANDOM_SEED,
        "labels": {"0": "benign/norm", "1": "SQL injection/sqli"},
        "splits": {
            name: {
                "rows": int(len(split)),
                "benign": int((split["label"] == 0).sum()),
                "sqli": int((split["label"] == 1).sum()),
            }
            for name, split in splits.items()
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
