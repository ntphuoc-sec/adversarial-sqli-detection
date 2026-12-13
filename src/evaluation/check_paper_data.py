"""Verify the encoded corpus independently of the generation pipeline."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from src.data.char_dataset import load_split
from src.data.paper_data import RAW, OUT, sha
from src.models.paper_cnn import encode


def inspect(directory):
    sets = {}
    report = {"splits": {}, "encoded_overlap": {}}
    for split in ("train", "val", "test"):
        path = directory / (split + ".csv")
        data = load_split(path)
        ids = [bytes(encode(s)) for s in data.payload]
        sets[split] = set(ids)
        report["splits"][split] = {
            "rows": len(data), "benign": int((data.label == 0).sum()),
            "sqli": int(data.label.sum()), "blank": int(data.payload.str.strip().eq("").sum()),
            "truncated": int(data.payload.str.len().gt(200).sum()),
            "identical_encoded_rows": len(ids)-len(sets[split]),
            "sha256": sha(path),
        }
    for a, b in combinations(sets, 2):
        report["encoded_overlap"][a+"/"+b] = len(sets[a] & sets[b])
    return report


def verify(manifest, report):
    for split, values in report["splits"].items():
        if values["blank"] or values["identical_encoded_rows"]:
            raise ValueError(f"Invalid or duplicate rows in {split}")
        for field in ("rows", "benign", "sqli", "truncated", "sha256"):
            if values[field] != manifest["splits"][split][field]:
                raise ValueError(f"Mismatch in {split}: {field}")
    if any(report["encoded_overlap"].values()):
        raise ValueError("Encoded overlap between splits")
    counts = Counter()
    for values in report["splits"].values():
        counts.update({k:values[k] for k in ("benign","sqli")})
    if counts != {"benign":120000, "sqli":80000}:
        raise ValueError("The expected 120,000/80,000 class counts were not reproduced")


if __name__ == "__main__":
    manifest = json.loads((OUT/"manifest.json").read_text())
    for filename, info in manifest["inputs"].items():
        if sha(RAW/filename) != info["sha256"]:
            raise ValueError(f"Input differs: {filename}")
    for label, directory in (("http", Path("data/processed")), ("aggregate", OUT)):
        result = inspect(directory)
        if label == "aggregate":
            verify(manifest, result)
        (OUT.parent/label).mkdir(exist_ok=True)
        (OUT.parent/label/"data_check.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        print(label, result["encoded_overlap"])
