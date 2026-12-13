"""Compare the shared checkpoint before and after one epoch of embedding-weight FGM."""

import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from src.data.char_dataset import PayloadDataset, load_split
from src.evaluation.metrics import binary_metrics
from src.models.predict_cnn import CNNPredictor


@torch.inference_mode()
def score(model, loader):
    model.eval()
    truth, predictions = [], []
    for inputs, labels in loader:
        predictions.extend(model(inputs).argmax(1).tolist())
        truth.extend(labels.tolist())
    return binary_metrics(truth, predictions)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    checkpoint = Path("results/cnn/best.pt")
    predictor = CNNPredictor(checkpoint)
    model = predictor.model
    loaders = {}
    for split in ("train", "val", "test"):
        dataset = PayloadDataset(load_split(Path(f"data/processed/{split}.csv")), predictor.vocabulary)
        loaders[split] = DataLoader(dataset, batch_size=64, shuffle=split == "train")
    before = {s: score(model, loaders[s]) for s in ("val", "test")}
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    weight = model.embedding.weight
    for inputs, labels in loaders["train"]:
        optimizer.zero_grad()
        clean = cross_entropy(model(inputs), labels)
        (clean / 2).backward()
        with torch.no_grad():
            original = weight.clone()
            weight.add_(0.5 * weight.grad / weight.grad.norm().clamp_min(1e-12))
        try:
            (cross_entropy(model(inputs), labels) / 2).backward()
        finally:
            with torch.no_grad():
                weight.copy_(original)
        optimizer.step()
    after = {s: score(model, loaders[s]) for s in ("val", "test")}
    out = Path("results/robust")
    out.mkdir(parents=True, exist_ok=True)
    variant = torch.load(checkpoint, map_location="cpu", weights_only=True)
    variant.update(model_state=model.state_dict(), parent_checkpoint=str(checkpoint),
                   finetune_epochs=1, finetune_validation=after["val"])
    torch.save(variant, out / "candidate.pt")
    report = {"method": "embedding-weight FGM", "seed": 42, "epochs": 1, "epsilon_l2": 0.5,
              "learning_rate": 0.0001, "train_count": len(loaders["train"].dataset),
              "before": before, "after": after}
    (out / "finetune_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
