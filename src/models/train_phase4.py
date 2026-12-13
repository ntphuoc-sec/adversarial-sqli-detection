"""Fit three reference models, validating on the frozen phase 2 split."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from src.data.char_dataset import load_split
from src.models.phase4 import MODELS, build, frequencies, restore, token_tensor, vocabulary
from src.models.train_paper import digest, measure, write


def train_one(name, seed, vocab, train, val, config, folder):
    torch.manual_seed(seed)
    model = build(name, vocab)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    idx_rng = torch.Generator().manual_seed(seed)
    x, y = train
    best, history = -1., []
    path = folder/f"{name}_{seed}.pt"
    for epoch in range(1, config["epochs"]+1):
        start = perf_counter()
        model.train()
        total = 0.
        for ids in torch.randperm(len(x), generator=idx_rng).split(config["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(model(x[ids]), y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += len(ids)*loss.item()
        validation, _ = measure(model, val)
        row = dict(epoch=epoch, loss=total/len(x), seconds=round(perf_counter()-start, 2), val=validation)
        history.append(row)
        write(path.with_suffix(".json"), history)
        print(name, seed, epoch, round(validation["f1"], 6), row["seconds"], flush=True)
        if validation["f1"] > best:
            best = validation["f1"]
            torch.save(dict(name=name, seed=seed, epoch=epoch, vocab=vocab, config=config,
                            model=model.state_dict()), path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/phase12"))
    parser.add_argument("--out", type=Path, default=Path("outputs/phase4"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected positive epoch count and distinct seeds")
    torch.set_num_threads(args.threads)
    hashes = json.loads((args.root/"aggregate/config.json").read_text())["sha256"]
    files = {k: args.root/"corpus"/f"{k}.csv" for k in ("train", "val", "test")}
    if {k: digest(p) for k, p in files.items()} != hashes:
        raise ValueError("Phase 2 data mismatch")
    folder = args.out/"runs"
    folder.mkdir(parents=True, exist_ok=False)
    config = dict(sha256=hashes, seeds=args.seeds, epochs=args.epochs, batch=256, lr=.001,
                  torch=str(torch.__version__), threads=args.threads, selection="max val F1, earliest tie",
                  model_sha256=digest(Path(__file__).with_name("phase4.py")))
    write(args.out/"config.json", config)
    frames = [load_split(files[k]) for k in ("train", "val")]
    labels = [torch.tensor(df.label.tolist()) for df in frames]
    texts = [df.payload.tolist() for df in frames]
    paths = []
    vocab = {}
    for name in MODELS:
        if name == "ANN":
            pairs = [(frequencies(t), y) for t, y in zip(texts, labels)]
        elif not vocab:
            vocab = vocabulary(texts[0])
            pairs = [(token_tensor(t, vocab), y) for t, y in zip(texts, labels)]
        for seed in args.seeds:
            paths.append(train_one(name, seed, vocab, *pairs, config, folder))
    # Open the held-out split only after the final checkpoint has been selected.
    df = load_split(files["test"])
    texts, y = df.payload.tolist(), torch.tensor(df.label.tolist())
    features = {"ANN": frequencies(texts), "token": token_tensor(texts, vocab)}
    results, predictions = {}, {"label": y.numpy()}
    for path in paths:
        model, state = restore(path)
        name = state["name"]
        test, scores = measure(model, (features["ANN" if name=="ANN" else "token"], y))
        results[path.stem] = dict(name=name, seed=state["seed"], epoch=state["epoch"],
                                  parameters=sum(p.numel() for p in model.parameters()),
                                  checkpoint_sha256=digest(path), test=test)
        predictions[path.stem] = scores.numpy()
        print(path.stem, test["f1"], flush=True)
    np.savez_compressed(args.out/"predictions.npz", **predictions)
    write(args.out/"metrics.json", results)


if __name__ == "__main__":
    main()
