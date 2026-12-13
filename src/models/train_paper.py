"""Paired CLCNN experiment. Keep the legacy Streamlit checkpoint untouched."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from sklearn.metrics import confusion_matrix

from src.data.char_dataset import load_split
from src.evaluation.metrics import binary_metrics
from src.models.paper_cnn import PaperCNN, encode, objective


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def tensors(path):
    df = load_split(path)
    return torch.tensor([encode(x) for x in df.payload]), torch.tensor(df.label.tolist())


@torch.inference_mode()
def measure(model, data):
    model.eval()
    x, y = data
    device = next(model.parameters()).device
    p = torch.cat([model(b.to(device)).softmax(1)[:, 1].cpu() for b in x.split(128)])
    pred = (p > 0.5).long()
    band = (p >= 0.4) & (p <= 0.6)
    result = binary_metrics(y.tolist(), pred.tolist())
    result.update(count=len(y), matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
                  in_band=int(band.sum()), in_band_sqli=int((band & (y == 1)).sum()),
                  mean_confidence=float(torch.maximum(p, 1-p).mean()))
    return result, p


def train(args):
    if min(args.epochs, args.threads) < 1 or args.batch < 2 or args.lr <= 0:
        raise ValueError("Invalid training parameters")
    torch.set_num_threads(args.threads)
    files = {k: args.data / (k + ".csv") for k in ("train", "val", "test")}
    data = {k: tensors(path) for k, path in files.items()}
    x, y = data["train"]
    args.out.mkdir(exist_ok=False, parents=True)
    config = {"architecture": "paper_cnn_v1", "seed": args.seed, "batch": args.batch,
              "epochs": args.epochs, "lr": args.lr, "device": args.device, "threads": args.threads,
              "torch": str(torch.__version__), "data": str(args.data),
              "sha256": {k: digest(p) for k, p in files.items()},
              "model_sha256": digest(Path(__file__).with_name("paper_cnn.py")),
              "selection": "max validation F1, earliest tie", "loss_input": "softmax",
              "spatial_training": "deferred to sequence task"}
    write(args.out / "config.json", config)
    history = []
    for penalty in (0.0, 0.3):
        torch.manual_seed(args.seed)
        model = PaperCNN().to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        best = -1
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            model.train()
            total = 0.0
            indices = torch.randperm(len(x)).split(args.batch)
            if len(indices[-1]) == 1:
                indices = (*indices[:-2], torch.cat(indices[-2:]))
            for ids in indices:
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model(x[ids].to(args.device)), y[ids].to(args.device), penalty)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(ids)
            metrics, _ = measure(model, data["val"])
            row = dict(epoch=epoch, penalty=penalty, loss=total/len(x), validation=metrics,
                       seconds=round(perf_counter()-start, 2))
            history.append(row)
            print(json.dumps(row), flush=True)
            write(args.out / "history.json", history)
            if metrics["f1"] > best:
                best = metrics["f1"]
                torch.save(dict(config=config, epoch=epoch, penalty=penalty, model_state=model.state_dict()),
                           args.out / f"lambda_{penalty:.1f}.pt")
    evaluate(args.out, data)


def evaluate(out, data):
    summary = {}
    for path in sorted(out.glob("lambda_*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = PaperCNN()
        model.load_state_dict(state["model_state"])
        entry = dict(epoch=state["epoch"], sha256=digest(path))
        for split in ("val", "test"):
            entry[split], _ = measure(model, data[split])
        summary[path.stem] = entry
    write(out / "metrics.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train(parser.parse_args())
