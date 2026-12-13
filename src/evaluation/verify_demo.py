"""Paired offline quality checks and warmed, single-request CPU timings."""
import hashlib
import json
import platform
from pathlib import Path
from random import Random
from time import perf_counter_ns

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from app.demo_inference import classify, read_policy
from src.data.audit_splits import audit
from src.data.char_dataset import load_split
from src.data.normalize_input import normalize_for_detection
from src.evaluation.metrics import binary_metrics
from src.models.predict_cnn import CNNPredictor
from src.models.train_baseline import fit_baseline
from src.rl.environment import is_uncertain
from src.rl.train_demo_policy import catalog_queries
from src.rl.train_offline_demo import BatchPredictor, split_samples
from src.rl.train_policy import _file_md5


DATA = Path("data/processed")
CNN = Path("results/cnn/best.pt")
FGM = Path("results/robust/candidate.pt")
POLICY = Path("app/assets/offline_policy.json")


def unseen_indices(vocabulary, reference, texts):
    seen = {vocabulary.encode(text).numpy().tobytes() for text in reference}
    return [i for i, text in enumerate(texts)
            if vocabulary.encode(text).numpy().tobytes() not in seen]


def methods(model, candidate, baseline, policy):
    def fixed(sample):
        text = sample["payload"]
        initial = model.predict(text)
        if not is_uncertain(initial["sqli_confidence"]):
            return initial["label"]
        normalized = normalize_for_detection(text, label=initial["label"],
                                             sqlite_text=sample["sqlite_text"],
                                             url_encoded=sample["url_encoded"]).normalized_payload
        return model.predict(normalized)["label"]

    def agent(sample):
        return classify(model.predict, sample["payload"], policy, sqlite_text=sample["sqlite_text"],
                        url_encoded=sample["url_encoded"]).final.label

    return {
        "Baseline": lambda s: int(baseline.predict([s["payload"]])[0]),
        "CNN": lambda s: model.predict(s["payload"])["label"],
        "CNN + RL": agent,
        "CNN + fixed": fixed,
        "FGM": lambda s: candidate.predict(s["payload"])["label"],
    }


def scores(truth, predictions):
    output = {}
    for name, labels in predictions.items():
        fp = sum(t == 0 and p == 1 for t, p in zip(truth, labels))
        fn = sum(t == 1 and p == 0 for t, p in zip(truth, labels))
        output[name] = {"fp": fp, "fn": fn, "fpr": fp / truth.count(0) if 0 in truth else None}
        if 1 in truth:
            output[name].update(binary_metrics(truth, labels))
    return {"count": len(truth), "sqli": truth.count(1), "methods": output}


def benchmark(functions, samples, warmup=20):
    times = {name: [] for name in functions}
    rng = Random(42)
    order = list(functions.items())
    for index, sample in enumerate(rng.choices(samples, k=warmup) + samples):
        rng.shuffle(order)
        for name, fn in order:
            start = perf_counter_ns()
            fn(sample)
            ms = (perf_counter_ns() - start) / 1e6
            if index >= warmup:
                times[name].append(ms)
    return {name: {"n": len(values), "mean_ms": float(np.mean(values)),
                   "p50_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95))}
            for name, values in times.items()}


def main():
    torch.set_num_threads(1)
    model, candidate = CNNPredictor(CNN), CNNPredictor(FGM)
    policy, error = read_policy(POLICY, _file_md5(CNN), offline=True)
    if error:
        raise ValueError(error)
    audit_result = audit(DATA, model.vocabulary.max_length)
    if any(p["exact_payloads"] for p in audit_result["overlap"].values()) or any(
        s["blank_payloads"] or s["duplicate_rows"] for s in audit_result["splits"].values()
    ):
        raise ValueError("Unexpected blank or duplicate sample")
    train, val = (load_split(DATA / f"{name}.csv") for name in ("train", "val"))
    baseline = fit_baseline(train)
    test = split_samples("test")
    controls = catalog_queries(("oats", "apples", "cocoa", "pepper"))
    keep = unseen_indices(model.vocabulary, train.payload.tolist() + val.payload.tolist(),
                          [s["payload"] for s in test])
    quality = {}
    for name, samples in (("test", test), ("controls", controls)):
        batched = BatchPredictor(model, samples)
        funcs = methods(batched, BatchPredictor(candidate, samples), baseline, policy)
        truth = [s["true_label"] for s in samples]
        preds = {key: [fn(s) for s in samples] for key, fn in funcs.items()}
        quality[name] = scores(truth, preds)
        gated = [s for s in samples if is_uncertain(batched.predict(s["payload"])["sqli_confidence"])]
        quality[name]["gated"] = len(gated)
        if name == "test":
            quality["unseen"] = scores([truth[i] for i in keep],
                                       {k: [v[i] for i in keep] for k, v in preds.items()})
        else:
            if not gated:
                raise ValueError("No gated controls available for timings")
            repeated = [gated[i % len(gated)] for i in range(1000)]
    print(json.dumps(quality), flush=True)
    live = methods(model, candidate, baseline, policy)
    result = {
        "sha256": {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [CNN, FGM, POLICY, *sorted(DATA.glob("*.csv"))]},
        "python": platform.python_version(), "torch": str(torch.__version__),
        "cpu": platform.processor(), "threads": 1, "warmup": 20, "seed": 42,
        "audit": audit_result, "quality": quality,
        "latency": {"test": benchmark(live, Random(42).sample(test, 1000)),
                    "gated_controls": benchmark(live, repeated)},
    }
    path = Path("app/assets/verification.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["latency"]))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
