"""Build an independent demo policy from the original split and benign controls."""
import json
from pathlib import Path
from random import Random

import torch

from src.data.char_dataset import load_split
from src.models.predict_cnn import CNNPredictor
from src.rl.environment import is_uncertain
from src.rl.train_demo_policy import catalog_queries
from src.rl.train_policy import _file_md5, evaluate, run_training


ROOT = Path(__file__).resolve().parents[2]


def split_samples(split):
    frame = load_split(ROOT / "data" / "processed" / f"{split}.csv")
    return [{"id": f"{split}-{i}", "payload": row.payload, "true_label": int(row.label),
             "sqlite_text": False, "url_encoded": False}
            for i, row in enumerate(frame.itertuples(index=False))]


class BatchPredictor:
    def __init__(self, model, samples):
        self.model = model
        self.cache = {}
        with torch.inference_mode():
            for start in range(0, len(samples), 64):
                texts = [s["payload"] for s in samples[start:start + 64]]
                batch = torch.stack([model.vocabulary.encode(text) for text in texts])
                scores = model.model(batch).softmax(dim=1)[:, 1].tolist()
                for text, score in zip(texts, scores):
                    if 0.39 <= score <= 0.61:
                        self.cache[text] = model.predict(text)
                    else:
                        self.cache[text] = {"label": int(score > 0.5), "sqli_confidence": score}

    def predict(self, text):
        return self.cache.get(text) or self.model.predict(text)


def main():
    torch.set_num_threads(1)
    checkpoint = ROOT / "results/cnn/best.pt"
    model = CNNPredictor(checkpoint)
    train = split_samples("train")
    controls = catalog_queries(("bread", "pears", "milk", "beans", "tea", "rice", "salt", "coffee"))
    candidates = train + controls
    predictor = BatchPredictor(model, candidates)
    gated = [s for s in candidates if is_uncertain(predictor.predict(s["payload"])["sqli_confidence"])]
    if {s["true_label"] for s in gated} != {0, 1}:
        raise ValueError("Expected both classes in the training band")
    table, training = run_training(gated, predictor, Random(42))
    result = {
        "scope": "offline_demo", "checkpoint_md5": _file_md5(checkpoint), "seed": 42,
        "train_count": len(train), "control_count": len(controls),
        "gated_by_label": [sum(s["true_label"] == label for s in gated) for label in (0, 1)],
        "training": training, "q_table": table, "evaluation": {},
    }
    for name, samples in [
        ("test", split_samples("test")),
        ("controls", catalog_queries(("oats", "apples", "cocoa", "pepper"))),
    ]:
        summary, episodes = evaluate(samples, BatchPredictor(model, samples), table)
        result["evaluation"][name] = {
            "summary": summary, "episodes": [e for e in episodes if not e["bypassed"]]
        }
        print(name, summary)
    path = ROOT / "app/assets/offline_policy.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
