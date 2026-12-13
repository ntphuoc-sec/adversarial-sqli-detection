"""Build a two-class, encoding-disjoint evaluation corpus from public labeled files."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from src.data.prepare_dataset import split_dataset
from src.models.paper_cnn import encode


RAW = Path("data/raw/phase12")
OUT = Path("outputs/phase12/corpus")
CNN_SQL = "450b3f92edc7aa863b13fd8998809dd027431e17"
KAGGLE = {"syedsaqlainhussain": "sql-injection-dataset", "sajid576": "sql-injection-dataset",
          "alextrinity": "sqli-xss-dataset", "ispangler": "csic-2010-web-application-attacks"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv(archive, name, encoding="utf-8"):
    with ZipFile(RAW / (archive + ".zip")) as z, z.open(name) as f:
        return pd.read_csv(f, dtype=str, keep_default_na=False, encoding=encoding)


def sources():
    for name in ("sqli.csv", "sqliv2.csv", "SQLiV3.csv"):
        d = csv("syedsaqlainhussain", name, "utf-16" if name.startswith("sqli") else "utf-8")
        yield name, d.Sentence, d.Label
    d = csv("sajid576", "Modified_SQL_Dataset.csv")
    yield "modified", d.Query, d.Label
    d = csv("alextrinity", "SQLInjection_XSS_CommandInjection_MixDataset.1.0.0.csv")
    flags = d[["Normal", "SQLInjection", "XSS", "CommandInjection"]].astype(float)
    mask = (flags.sum(axis=1) == 1) & ((flags.Normal == 1) | (flags.SQLInjection == 1))
    yield "mixed_binary_only", d.Sentence[mask], flags.SQLInjection[mask]
    d = csv("ispangler", "csic_database.csv")
    # CSIC anomaly labels do not distinguish SQLi. Retain confirmed normal records only.
    d = d[(d.iloc[:, 0] == "Normal") & (d.classification == "0")]
    fields = pd.concat([d.content, d.URL.str.partition("?")[2]], ignore_index=True)
    yield "csic_normal", fields, 0
    for split in ("train", "validation", "test"):
        for label, suffix in enumerate(("normal", "sql")):
            path = RAW / f"{split}_{suffix}.txt"
            yield path.stem, pd.Series(path.read_text(encoding="utf-8-sig").split("\n")), label


def clean(frame):
    frame = frame.copy()
    frame["payload"] = frame.payload.str.strip()
    labels = pd.to_numeric(frame.label, errors="coerce")
    keep = labels.isin([0, 1]) & frame.payload.ne("") & ~frame.payload.str.contains("\x00", regex=False)
    frame = frame.loc[keep].copy()
    frame["label"] = labels[keep].astype("int64")
    frame["key"] = frame.payload.map(lambda s: bytes(encode(s)))
    frame = frame[frame.key != bytes(200)]
    conflict = frame.groupby("key", sort=False).label.transform("nunique").gt(1)
    unique = frame[~conflict].drop_duplicates("key")
    return unique, {"invalid": len(keep)-len(frame), "conflicting_rows": int(conflict.sum()),
                    "redundant_rows": len(frame)-int(conflict.sum())-len(unique)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    urls = {user+".zip": f"https://www.kaggle.com/datasets/{user}/{slug}" for user, slug in KAGGLE.items()}
    for split in ("train", "test", "validation"):
        for suffix in ("sql", "normal"):
            file = f"{split}_{suffix}.txt"
            urls[file] = f"https://raw.githubusercontent.com/fishyyh/CNN-SQL/{CNN_SQL}/CNN_SQL/data/{file}"
    inputs = {name: {"source": url, "sha256": sha(RAW/name)} for name, url in urls.items()}
    frames = [pd.DataFrame(dict(payload=texts, label=labels, source=name)) for name, texts, labels in sources()]
    raw = pd.concat(frames, ignore_index=True)
    unique, rejects = clean(raw)
    # Keep a 60:40 class ratio without manufacturing duplicate observations.
    available = unique.label.value_counts()
    blocks = min(40000, int(available[0])//3, int(available[1])//2)
    selected = pd.concat([unique[unique.label == label].sample(n=blocks*n, random_state=1)
                          for label, n in enumerate((3, 2))]).sample(frac=1, random_state=1)
    parts = split_dataset(selected)
    summary = {"inputs": inputs, "input_rows": len(raw), "excluded": rejects,
               "available_unique": {str(k): int(v) for k, v in available.items()},
               "selected": len(selected), "splits": {}, "encoded_overlap": {}}
    for name, frame in parts.items():
        path = OUT / f"{name}.csv"
        frame[["payload", "label"]].to_csv(path, index=False, lineterminator="\r\n")
        back = pd.read_csv(path, keep_default_na=False, dtype={"payload":str})
        if not back.equals(frame[["payload", "label"]].reset_index(drop=True)):
            raise ValueError("CSV round-trip failed: " + name)
        summary["splits"][name] = {
            "sha256": sha(path), "rows": len(frame), "benign": int((frame.label==0).sum()),
            "sqli": int(frame.label.sum()), "truncated": int((frame.payload.str.len()>200).sum()),
            "by_source": pd.crosstab(frame.source, frame.label).rename(columns={0:"benign",1:"sqli"}).to_dict("index")}
    for a, b in (("train","val"), ("train","test"), ("val","test")):
        n = len(set(parts[a].key) & set(parts[b].key))
        if n:
            raise ValueError("Shared encoded inputs")
        summary["encoded_overlap"][a+"/"+b] = n
    (OUT/"manifest.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(len(raw), rejects, available.to_dict(), len(selected))


if __name__ == "__main__":
    main()
