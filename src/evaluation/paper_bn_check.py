"""Separate diagnostic for inference-time statistics after dropout. No gradient updates."""
import argparse
from pathlib import Path
import json
import torch

from src.data.char_dataset import load_split
from src.evaluation.paper_figures import load_checkpoint
from src.models.paper_cnn import encode
from src.models.train_paper import digest, measure, tensors, write


@torch.inference_mode()
def recalibrate_head(model, calibration):
    """Estimate the two moments from pooled train features with dropout disabled."""
    model.eval()
    moments = []
    head_bn = model.classifier[1]
    hook = head_bn.register_forward_pre_hook(lambda _, inputs: moments.append(inputs[0].detach()))
    try:
        for batch in calibration.split(64):
            model(batch)
    finally:
        hook.remove()
    variance, mean = torch.var_mean(torch.cat(moments), dim=0)
    head_bn.running_mean.copy_(mean)
    head_bn.running_var.copy_(variance)


def diagnose(out, keys, candidates=False):
    cfg = json.loads((out / "config.json").read_text())
    data = Path(cfg["data"])
    for name in ("train", "val"):
        if digest(data/f"{name}.csv") != cfg["sha256"][name]:
            raise ValueError("Training data changed")
    sample = load_split(data/"train.csv").sample(n=4096, random_state=42)
    calibration = torch.tensor([encode(s) for s in sample.payload])
    validation = tensors(data/"val.csv")
    if candidates:
        if digest(data/"test.csv") != cfg["sha256"]["test"]:
            raise ValueError("Test data changed")
        test = tensors(data/"test.csv")
        recorded = json.loads((out/"metrics.json").read_text())
        (out/"calibrated").mkdir(exist_ok=True)
    for key in keys:
        path = out/f"{key}.pt"
        before_hash = digest(path)
        model = load_checkpoint(path)
        if candidates:
            if before_hash != recorded[key]["sha256"]:
                raise ValueError("Parent checkpoint changed")
            before = recorded[key]["val"]
        else:
            before, _ = measure(model, validation)
        recalibrate_head(model, calibration)
        after, _ = measure(model, validation)
        if before_hash != digest(path):
            raise ValueError("Checkpoint changed during diagnostic")
        result = dict(checkpoint_sha256=before_hash, calibration_rows=len(sample), seed=42,
                      validation_before=before, validation_after=after)
        if candidates:
            state = torch.load(path, map_location="cpu", weights_only=True)
            state.update(model_state=model.state_dict(), parent_sha256=before_hash,
                         calibration={"rows": len(sample), "seed": 42, "layer": "classifier.1"})
            candidate = out/"calibrated"/path.name
            torch.save(state, candidate)
            result["calibrated_sha256"] = digest(candidate)
            result["test_after"], _ = measure(load_checkpoint(candidate), test)
            print(key, result["test_after"], flush=True)
        destination = out/f"{key}_bn_check.json"
        if not candidates and destination.exists() and "test_after" in json.loads(destination.read_text()):
            destination = out/f"{key}_bn_validation.json"
        write(destination, result)
        print(key, "validation F1", before["f1"], after["f1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--candidates", action="store_true")
    parser.add_argument("--keys", nargs="+", default=["lambda_0.0", "lambda_0.3"],
                        choices=["lambda_0.0", "lambda_0.3"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    diagnose(args.out, args.keys, args.candidates)
