"""Fit and verify the offline demonstration policy on labelled catalog queries."""

import json
from pathlib import Path
from random import Random

import torch

from src.models.predict_cnn import CNNPredictor
from src.rl.environment import is_uncertain
from src.rl.train_policy import _file_md5, evaluate, run_training


def catalog_queries(products):
    samples = []
    for product in products:
        for style in ("line", "block"):
            for note in ("menu note", "daily report", "catalog", "price list", "1", "item", "2026"):
                comment = f"-- {note}" if style == "line" else f"/*{note}*/"
                payload = f"SELECT '{product}' {comment}"
                samples.append({
                    "id": f"{product}-{style}-{note}", "true_label": 0, "payload": payload,
                    "sqlite_text": True, "url_encoded": False,
                })
    return samples


def main():
    torch.set_num_threads(1)
    checkpoint = Path("results/cnn/best.pt")
    model = CNNPredictor(checkpoint)
    train = catalog_queries(("bread", "pears", "milk", "beans", "tea", "rice", "salt", "coffee"))
    test = catalog_queries(("oats", "apples", "cocoa", "pepper"))
    gated = [s for s in train if is_uncertain(model.predict(s["payload"])["sqli_confidence"])]
    if not gated:
        raise RuntimeError("No training control opened the gate for this checkpoint")
    q_table, training = run_training(gated, model, Random(42))
    summary, episodes = evaluate(test, model, q_table)
    demo = next((e for e in episodes if any(t["status"] == "changed" for t in e["transitions"])), None)
    if demo is None:
        raise RuntimeError("No held-out control produced a normalization step")
    result = {"checkpoint_md5": _file_md5(checkpoint), "scope": "benign_catalog_controls",
              "train_count": len(train), "gated_train_count": len(gated), "training": training,
              "q_table": q_table, "evaluation": summary, "demo_episode": demo}
    output = Path("app/assets/catalog_policy.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("train_count", "gated_train_count", "evaluation")}))


if __name__ == "__main__":
    main()
