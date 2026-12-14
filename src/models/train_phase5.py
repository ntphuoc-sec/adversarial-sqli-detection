"""Phase 5: matched epoch-one CLCNNs, train-only BN calibration and paired DDQN."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from src.evaluation.paper_bn_check import recalibrate_head
from src.models.paper_cnn import PaperCNN, objective
from src.models.train_paper import digest, measure, tensors, write
from src.rl.phase3_data import CPU, CORPUS, build, classifier

OUT = Path("outputs/phase5")


def fit(train, config):
    x, y = train
    torch.manual_seed(config["seed"])
    model = PaperCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=.01)
    loss_sum = 0.
    for i, rows in enumerate(torch.randperm(len(x)).split(config["batch"])):
        opt.zero_grad(set_to_none=True)
        loss = objective(model(x[rows]), y[rows], .3)
        loss.backward()
        opt.step()
        loss_sum += loss.item() * len(rows)
        if (i+1) % 375 == 0:
            print(config["seed"], i+1, loss_sum/((i+1)*config["batch"]), flush=True)
    return model.eval(), loss_sum/len(x)


def run(seed, root, cache):
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    source = CPU if seed == 42 else folder/"raw.pt"
    cfg = json.loads((CPU.parent/"config.json").read_text())
    for name, sha in cfg["sha256"].items():
        if digest(CORPUS/f"{name}.csv") != sha:
            raise ValueError(name)
    if seed == 42 and digest(source) != json.loads((CPU.parent/"metrics.json").read_text())["lambda_0.3"]["sha256"]:
        raise ValueError("Original checkpoint changed")
    torch.set_num_threads(cfg["threads"])
    if not source.exists():
        cfg.update(seed=seed, epochs=1, selection="fixed epoch 1")
        start = perf_counter()
        model, loss = fit(tensors(CORPUS/"train.csv"), cfg)
        torch.save(dict(config=cfg, epoch=1, penalty=.3, model_state=model.state_dict(),
                        loss=loss, seconds=perf_counter()-start), source)
    state = torch.load(source, map_location="cpu", weights_only=True)
    if (state["epoch"], state["penalty"], state["config"]["seed"], state["config"]["sha256"]) != (1, .3, seed, cfg["sha256"]):
        raise ValueError("Unexpected training configuration")
    candidate = folder/"calibrated.pt"
    if not candidate.exists():
        model, _ = classifier(source)
        train = tensors(CORPUS/"train.csv")[0]
        ids = np.random.RandomState(42).choice(len(train), size=4096, replace=False)
        recalibrate_head(model, train[ids])
        del train
        torch.save(dict(state, model_state=model.state_dict(), parent_sha256=digest(source),
                        calibration=dict(rows=4096, seed=42, layer="classifier.1")), candidate)
    model, hashes = classifier(candidate)
    if torch.load(candidate, map_location="cpu", weights_only=True)["parent_sha256"] != digest(source):
        raise ValueError("Calibration parent changed")
    dest = cache/str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    index = dest/"manifest.json"
    manifest = json.loads(index.read_text()) if index.exists() else {}
    for split in ("train", "val", "test"):
        target = dest/f"{split}.pt"
        if not target.exists() or manifest.get(split, {}).get("sha256") != digest(target):
            manifest[split] = build(model, CORPUS/f"{split}.csv", hashes[split], digest(candidate), target)
            write(index, manifest)
        print(seed, split, manifest[split], flush=True)
    if not (folder/"ddqn/metrics.json").exists():
        subprocess.run([sys.executable, "-m", "src.rl.train_phase3", "--seed", str(seed),
                        "--cache", str(dest), "--checkpoint", str(candidate),
                        "--out", str(folder/"ddqn")], check=True)
    if (folder/"baseline.json").exists():
        return
    raw, _ = classifier(source)
    report = dict(seed=seed, parent=digest(source), calibrated=digest(candidate), cache=manifest)
    for split in ("val", "test"):
        report[split] = measure(raw, tensors(CORPUS/f"{split}.csv"))[0]
    write(folder/"baseline.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[43, 44, 42])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=Path("tmp/phase5"))
    args = parser.parse_args()
    for seed in args.seeds:
        run(seed, args.out, args.cache)
