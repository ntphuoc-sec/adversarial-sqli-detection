"""Paired factorial experiment on the original HTTP splits."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.evaluation.paper_bn_check import recalibrate_head
from src.models.paper_cnn import PaperCNN, objective
from src.models.train_paper import digest, measure, tensors, write

CELLS = {"A": (False, 0.), "B": (True, 0.), "C": (False, .3), "D": (True, .3)}
SEEDS = (42, 43, 44)
DATA = Path("data/processed")
OUT = Path("outputs/phase7")


def build(attention):
    model = PaperCNN()
    # Remove gates after initialization to preserve shared weights and RNG state.
    if not attention:
        for branch in model.branches:
            branch[-1] = nn.Identity()
    return model


def hashes():
    expected = json.loads(Path("outputs/phase12/http/config.json").read_bytes())["sha256"]
    if any(digest(DATA / f"{s}.csv") != expected[s] for s in ("train", "val", "test")):
        raise ValueError("HTTP split changed")
    return expected


def train(out):
    torch.set_num_threads(4)
    config = dict(sha256=hashes(), seeds=SEEDS, cells=CELLS, epochs=1, batch=64,
                  optimizer="AdamW", lr=.0002, weight_decay=.01, calibration_seed=42,
                  calibration_rows=4096, selection="fixed epoch 1", threads=4,
                  torch=str(torch.__version__), model_sha256=digest(Path(__file__).with_name("paper_cnn.py")))
    x, y = tensors(DATA / "train.csv")
    val = tensors(DATA / "val.csv")
    calibration = x[np.random.RandomState(42).choice(len(x), 4096, replace=False)]
    out.mkdir(parents=True, exist_ok=False)
    write(out / "config.json", config)
    history = []
    for seed in SEEDS:
        for cell, (attention, penalty) in CELLS.items():
            start = perf_counter()
            torch.manual_seed(seed)
            model = build(attention)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=.01)
            total = 0.
            for ids in torch.randperm(len(x)).split(config["batch"]):
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model(x[ids]), y[ids], penalty)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(ids)
            recalibrate_head(model, calibration)
            validation, _ = measure(model, val)
            path = out / f"{seed}_{cell}.pt"
            torch.save(dict(seed=seed, cell=cell, attention=attention, penalty=penalty,
                            model_state=model.state_dict()), path)
            history.append(dict(seed=seed, cell=cell, validation=validation, loss=total/len(x),
                                sha256=digest(path), seconds=round(perf_counter()-start, 2)))
            write(out / "history.json", history)
            print(seed, cell, validation["f1"], history[-1]["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    train(parser.parse_args().out)
