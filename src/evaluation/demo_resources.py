"""Compare the five Table II checkpoints in separate Windows CPU processes."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
NAMES = ("ANN", "LSTM", "TextCNN", "CLCNN", "CLCNN + Double DQN")
CNN = OUT / "phase12/aggregate/lambda_0.3.pt"
AGENT = OUT / "phase3/best.pt"


def paths(name):
    if name == NAMES[-1]:
        return [CNN, AGENT]
    if name == "CLCNN":
        return [CNN]
    return [OUT / f"phase4/runs/{name}_42.pt"]


def memory():
    class Counters(ct.Structure):
        _fields_ = [("size", ct.c_ulong), ("faults", ct.c_ulong), ("peak", ct.c_size_t),
                    ("rss", ct.c_size_t), ("other", ct.c_size_t * 6), ("private", ct.c_size_t)]

    info = Counters()
    info.size = ct.sizeof(info)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(info), info.size):
        raise OSError("Cannot read Windows process counters")
    return info.rss / 2**20, info.private / 2**20


def worker(name, texts):
    import torch
    from src.models.phase4 import MODELS, frequencies, restore, token_tensor
    from src.models.paper_cnn import encode
    from src.rl.phase3_data import classifier
    from src.rl.phase3_predict import HybridPredictor

    torch.set_num_threads(4)
    files = paths(name)
    if name in MODELS:
        model, state = restore(files[0])
        vocab = state["vocab"]
        del state

        def predict(text):
            x = frequencies([text]) if name == "ANN" else token_tensor([text], vocab)
            return float(model(x).softmax(1)[0, 1])
    elif name == "CLCNN":
        model, _ = classifier(CNN)

        def predict(text):
            return float(model(torch.tensor([encode(text)])).softmax(1)[0, 1])
    else:
        model = HybridPredictor(CNN, AGENT)

        def predict(text):
            return model.predict(text)["score"]

    timings, samples = [], []
    with torch.inference_mode():
        for text in texts[:20]:
            predict(text)
        cpu = time.process_time()
        for i, text in enumerate(texts, 1):
            start = time.perf_counter_ns()
            predict(text)
            timings.append((time.perf_counter_ns() - start) / 1e6)
            if i % 16 == 0:
                samples.append(memory())
        cpu_ms = (time.process_time() - cpu) * 1000 / len(texts)
    rss, private = zip(*samples)
    return dict(name=name, rss_mib=statistics.mean(rss), private_mib=statistics.mean(private),
                mean_ms=statistics.mean(timings), p95_ms=sorted(timings)[(95*len(texts)-1)//100],
                cpu_ms=cpu_ms, timings_ms=timings, memory_mib=samples,
                sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files])


def main():
    from src.data.char_dataset import load_split
    test = OUT / "phase12/corpus/test.csv"
    digest = hashlib.sha256(test.read_bytes()).hexdigest()
    config = json.loads((OUT / "phase3/config.json").read_bytes())
    if digest != config["data_sha256"]["test"]:
        raise ValueError("Unexpected test set")
    frame = load_split(test)
    rows = random.Random(42).sample(range(1, len(frame)+1), 512)
    texts = [frame.payload.iloc[i-1] for i in rows]
    results = []
    for name in NAMES:
        proc = subprocess.run([sys.executable, "-m", "src.evaluation.demo_resources", name],
                              input=json.dumps(texts), text=True, stdout=subprocess.PIPE,
                              cwd=ROOT, check=True)
        results.append(json.loads(proc.stdout))
        print(name, results[-1]["mean_ms"], results[-1]["rss_mib"], flush=True)
    report = dict(rows=rows, test_sha256=digest, seed=42, threads=4, warmup=20,
                  cpu=platform.processor(), python=platform.python_version(), results=results)
    (OUT / "phase8/resources.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in NAMES:
        print(json.dumps(worker(sys.argv[1], json.load(sys.stdin))))
    else:
        main()
