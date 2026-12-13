"""Cache frozen classifier outputs and sequences. No strings enter replay."""
import argparse
import json
from pathlib import Path

import torch

from src.models.paper_cnn import PaperCNN
from src.models.train_paper import digest, tensors, write


CPU = Path("outputs/phase12/aggregate/lambda_0.3.pt")
CORPUS = Path("outputs/phase12/corpus")
CACHE = Path("tmp/phase3/features")
ACTIONS = ("skip", "case_fold", "pool_spaces")
VERSION = 1


def in_band(scores):
    return (scores >= .4) & (scores <= .6)


def views(ids):
    """Only pool repeated ASCII spaces and fold case on the 200 encoded positions."""
    folded = torch.where((ids >= 34) & (ids <= 59), ids + 32, ids)
    keep = torch.ones_like(ids, dtype=torch.bool)
    keep[:, 1:] = ~((ids[:, :-1] == 1) & (ids[:, 1:] == 1))
    positions = keep.long().cumsum(1) - 1

    def pool(row):
        return torch.zeros_like(row).scatter_add_(1, positions, row * keep)

    return torch.stack((ids, folded, pool(ids), pool(folded)), dim=1)


def classifier(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["config"]["architecture"] != "paper_cnn_v1":
        raise ValueError("Expected phase 2 PaperCNN")
    model = PaperCNN()
    model.load_state_dict(checkpoint["model_state"])
    return model.eval().requires_grad_(False), checkpoint["config"]["sha256"]


@torch.no_grad()
def extract(model, ids):
    """Score original records once and cache only changed alternatives for gated rows."""
    base, feats = model(ids, raw_sequence=True)
    p = base.softmax(1)[:, 1]
    active = in_band(p)
    variants = views(ids[active])
    changed = (variants != variants[:, :1]).any(-1)
    valid = changed[:, 1:3]
    # The two transforms commute. When one is redundant, reuse the other result.
    changed[:, 3] = valid.all(1)
    seq = feats[active, None].expand(-1, 4, -1, -1).clone()
    scores = p[active, None].expand(-1, 4).clone()
    if changed.any():
        extra, new_feats = model(variants[changed], raw_sequence=True)
        seq[changed] = new_feats
        scores[changed] = extra.softmax(1)[:, 1]
    for i in (1, 2):
        single = valid[:, i-1] & ~changed[:, 3]
        seq[single, 3] = seq[single, i]
        scores[single, 3] = scores[single, i]
    return p, scores, seq, valid.clone()


def build(model, file, sha, parent, dest):
    if digest(file) != sha:
        raise ValueError(f"Dataset fingerprint mismatch: {file}")
    x, labels = tensors(file)
    rows = [extract(model, ids) for ids in x.split(128)]
    base, scores, sequence, valid = [torch.cat(items) for items in zip(*rows)]
    gate = in_band(base).nonzero().flatten()
    data = dict(base=base, gate=gate, scores=scores, sequence=sequence, valid=valid, labels=labels,
                checkpoint_sha256=parent, data_sha256=sha, version=VERSION, split=file.stem)
    torch.save(data, dest)
    return dict(rows=len(x), gated=len(gate), gated_sqli=int(labels[gate].sum()),
                actionable=int(valid.any(1).sum()), both=int(valid.all(1).sum()), sha256=digest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CPU)
    parser.add_argument("--data", type=Path, default=CORPUS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    torch.set_num_threads(5)
    args.cache.mkdir(exist_ok=False, parents=True)
    model, hashes = classifier(args.checkpoint)
    parent = digest(args.checkpoint)
    manifest = {}
    for split in ("train", "val", "test"):
        manifest[split] = build(model, args.data/f"{split}.csv", hashes[split], parent,
                                args.cache/f"{split}.pt")
        print(split, json.dumps(manifest[split]), flush=True)
        write(args.cache/"manifest.json", manifest)
