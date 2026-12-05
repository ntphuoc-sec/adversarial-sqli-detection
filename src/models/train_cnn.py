"""Train a character CNN; select the checkpoint using validation F1."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader

from src.data.char_dataset import CharVocabulary, PayloadDataset, load_split
from src.models.char_cnn import CharCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/processed/val.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/cnn"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size and learning-rate must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, val = load_split(args.train), load_split(args.val)
    vocab = CharVocabulary.build(train.payload, args.max_length)
    train_loader = DataLoader(PayloadDataset(train, vocab), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(PayloadDataset(val, vocab), batch_size=args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharCNN(len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {"embedding_dim": 32, "channels": 64, "kernels": [1, 3, 5, 7, 9],
              "dropout": 0.2, "max_length": args.max_length, "seed": args.seed,
              "batch_size": args.batch_size, "learning_rate": args.learning_rate, "epochs": args.epochs}
    history, best_f1 = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        model.eval()
        truth, predictions = [], []
        with torch.no_grad():
            for x, y in val_loader:
                predictions.extend(model(x.to(device)).argmax(dim=1).cpu().tolist())
                truth.extend(y.tolist())
        precision, recall, f1, _ = precision_recall_fscore_support(truth, predictions, average="binary", zero_division=0)
        row = {"epoch": epoch, "train_loss": total_loss / len(train),
               "val_accuracy": accuracy_score(truth, predictions), "val_precision": precision,
               "val_recall": recall, "val_f1": f1}
        history.append(row)
        print(json.dumps(row), flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model_state": model.state_dict(), "characters": vocab.characters,
                        "config": config, "epoch": epoch, "validation": row}, args.output_dir / "best.pt")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
