"""Paired sensitivity check on frozen seed 42 features, never using test labels."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.evaluation.paper_bn_check import recalibrate_head
from src.models.train_paper import digest, measure, tensors, write
from src.rl.phase3_data import CPU, CORPUS, classifier


def sample(split, seed, size=4096):
    data = tensors(CORPUS/f"{split}.csv")
    ids = np.random.RandomState(seed).choice(len(data[0]), size=size, replace=False)
    return tuple(t[ids] for t in data)


def without_attention(model):
    clone = deepcopy(model)
    for branch in clone.branches:
        branch[-1] = nn.Identity()
    return clone.eval()


def sensitivity(out):
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)
    train = sample("train", 42)[0]
    val = sample("val", 43)
    result = []
    for penalty in (0., .3):
        path = CPU.with_name(f"lambda_{penalty:.1f}.pt")
        model, hashes = classifier(path)
        if any(digest(CORPUS/f"{split}.csv") != hashes[split] for split in ("train", "val")):
            raise ValueError("Mismatched data")
        for attention, net in [(False, without_attention(model)), (True, model)]:
            recalibrate_head(net, train)
            stats, _ = measure(net, val)
            result.append(dict(penalty=penalty, attention=attention, checkpoint=digest(path),
                               validation=stats))
            print(penalty, attention, stats["f1"], stats["in_band"], flush=True)
    write(out/"sensitivity.json", dict(seed=42, calibration_seed=42, validation_seed=43,
                                     calibration_rows=len(train), frozen=True, runs=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/phase5"))
    sensitivity(parser.parse_args().out)
