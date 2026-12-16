"""Build a small offline evaluation fixture. Run python -m scripts.demo_cases."""
import hashlib
import json
from pathlib import Path

from src.data.char_dataset import load_split
from src.models.paper_cnn import encode
from src.models.train_paper import digest
from src.rl.phase3_predict import HybridPredictor


def main():
    out = Path("outputs")
    test = out / "phase12/corpus/test.csv"
    frame = load_split(test)
    fixture = {}
    for run in json.loads((out / "phase6/summary.json").read_bytes())["runs"]:
        seed = run["seed"]
        folder = out / f"phase5/{seed}"
        log = folder / "ddqn/test_episodes.jsonl"
        log_sha = hashlib.sha256(log.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if digest(test) != run["test_sha256"] or log_sha != run["log_sha256"]:
            raise ValueError("Evaluation data changed")
        model = HybridPredictor(folder / "calibrated.pt", folder / "ddqn/best.pt")
        episodes = [json.loads(line) for line in log.read_bytes().splitlines()]
        cases = {}

        def add(name, i):
            row = frame.iloc[i - 1]
            cases[name] = dict(row=i, label=int(row.label), ids=encode(row.payload))

        for i, row in enumerate(frame.itertuples(index=False), 1):
            name = "direct_" + str(row.label)
            if name not in cases and row.payload.strip():
                p = model.predict(row.payload)
                if not p["steps"] and p["label"] == row.label:
                    add(name, i)
            if len(cases) == 2:
                break
        for e in episodes:
            start, end = e["before"] > .5, e["steps"][-1]["score"] > .5
            if start != end:
                name = "fixed" if end == e["label"] else "harmed"
            elif end != e["label"]:
                name = "unchanged"
            elif len(e["steps"]) == 2:
                name = "two_steps"
            else:
                continue
            if name not in cases:
                add(name, e["row"])
                if cases[name]["label"] != e["label"]:
                    raise ValueError("Label mismatch")
        fixture[str(seed)] = dict(test_sha256=run["test_sha256"], cases=cases)
    Path("app/assets/demo_cases.json").write_text(json.dumps(fixture), encoding="utf-8")


if __name__ == "__main__":
    main()
