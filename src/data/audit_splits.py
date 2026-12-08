"""Report label balance and overlap between prepared dataset splits."""

import argparse
from itertools import combinations
import json
from pathlib import Path

from src.data.char_dataset import CharVocabulary, load_split


def audit(data_dir: Path, max_length: int = 200) -> dict:
    splits = {name: load_split(data_dir / f"{name}.csv") for name in ("train", "val", "test")}
    for name, frame in splits.items():
        if list(frame.columns) != ["payload", "label"]:
            raise ValueError(f"{name}.csv must have columns payload,label in that order")

    vocabulary = CharVocabulary.build(splits["train"].payload, max_length)
    payloads = {name: set(frame.payload) for name, frame in splits.items()}
    model_inputs = {
        name: {tuple(vocabulary.encode(payload).tolist()) for payload in frame.payload}
        for name, frame in splits.items()
    }
    return {
        "max_length": max_length,
        "splits": {
            name: {
                "rows": len(frame),
                "benign": int(frame.label.eq(0).sum()),
                "sqli": int(frame.label.eq(1).sum()),
                "blank_payloads": int(frame.payload.str.strip().eq("").sum()),
                "duplicate_rows": len(frame) - len(payloads[name]),
            }
            for name, frame in splits.items()
        },
        "overlap": {
            f"{first}/{second}": {
                "exact_payloads": len(payloads[first] & payloads[second]),
                "model_inputs": len(model_inputs[first] & model_inputs[second]),
            }
            for first, second in combinations(splits, 2)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("results/day2_data_audit.json"))
    parser.add_argument("--max-length", type=int, default=200)
    args = parser.parse_args()

    report = audit(args.data_dir, args.max_length)
    content = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(content)
    if any(split["blank_payloads"] or split["duplicate_rows"] for split in report["splits"].values()):
        parser.exit(1, "Blank or duplicate payloads found within splits.\n")
    if any(pair["exact_payloads"] for pair in report["overlap"].values()):
        parser.exit(1, "Exact duplicates found across splits.\n")


if __name__ == "__main__":
    main()
