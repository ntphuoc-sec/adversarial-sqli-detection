"""Audit saved phase 5 test decisions without loading models or raw samples."""
import argparse
import hashlib
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ACTIONS = ("skip", "case_fold", "pool_spaces")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(rows, test):
    total, gated = test["total"], test["gated"]
    require(total > 0 and len(rows) == gated <= total, "Invalid episode count")
    seen, actions = set(), Counter()
    errors = {"cnn": Counter(), "ddqn": Counter()}
    fixed = harmed = changed = positives = 0
    for record in rows:
        row, label = record["row"], record["label"]
        require(1 <= row <= total and row not in seen, "Invalid or duplicate row")
        seen.add(row)
        positives += label
        score, steps = record["before"], record["steps"]
        # The upper boundary in the original tensor is float32(0.6).
        require(label in (0, 1) and .4 <= score <= .6000000238418579 and steps,
                "Invalid gated episode")
        before = score > .5
        for step in steps:
            action, score = step["action"], step["score"]
            require(action in ACTIONS and 0 <= score <= 1, "Invalid decision")
            actions[action] += 1
        changed += any(step["action"] != "skip" for step in steps)
        after = score > .5
        for name, prediction in (("cnn", before), ("ddqn", after)):
            if prediction != label:
                errors[name]["fp" if prediction else "fn"] += 1
        fixed += before != label and after == label
        harmed += before == label and after != label

    require(positives == test["gated_sqli"] and actions == Counter(test["actions"])
            and (fixed, harmed) == (test["fixed_errors"], test["new_errors"]),
            "Episode totals disagree with metrics")
    outside, accuracy = {}, {}
    for name, counts in errors.items():
        group, full = test["gated_" + name], test[name]
        for key in ("fp", "fn"):
            require(group[key] == counts[key] <= full[key], "Error count mismatch")
            outside[name, key] = full[key] - counts[key]
        for subset, size in ((group, gated), (full, total)):
            correct = size - subset["fp"] - subset["fn"]
            require(0 <= correct <= size and (not size or isclose(correct / size, subset["accuracy"])),
                    "Accuracy mismatch")
        accuracy[name] = dict(full=full["accuracy"], gated=group["accuracy"] if gated else None)
    require(all(outside["cnn", k] == outside["ddqn", k] for k in ("fp", "fn")),
            "Errors outside gate changed")
    return dict(total=total, direct=total-gated, gated=gated, gate_rate=gated/total,
                transformed=changed, skip_only=gated-changed, decisions=sum(actions.values()),
                actions={key: actions[key] for key in ACTIONS}, accuracy=accuracy,
                fixed=fixed, harmed=harmed, delta_accuracy_pp=100*(fixed-harmed)/total)


def summarize(root):
    runs = []
    for seed in (42, 43, 44):
        folder = root / str(seed) / "ddqn"
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        log = (folder / "test_episodes.jsonl").read_bytes()
        require(config["seed"] == seed, "Wrong seed")
        result = audit([json.loads(line) for line in log.splitlines()], metrics["test"])
        runs.append(dict(seed=seed, test_sha256=config["data_sha256"]["test"],
                         classifier_sha256=config["checkpoint_sha256"],
                         policy_sha256=metrics["policy_sha256"],
                         log_sha256=hashlib.sha256(log.replace(b"\r\n", b"\n")).hexdigest(),
                         **result))
    require(len({(r["test_sha256"], r["total"]) for r in runs}) == 1, "Different test sets")
    summary = {}
    for key in ("gate_rate", "delta_accuracy_pp", "fixed", "harmed"):
        values = [r[key] for r in runs]
        summary[key] = dict(mean=mean(values), sample_sd=stdev(values))
    return dict(runs=runs, across_seeds=summary)


def plot(runs, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 3.3), layout="constrained")
    ax = fig.subplots()
    left = [0] * len(runs)
    for action, color in zip(ACTIONS, ("#52657a", "#087b78", "#f7bd59")):
        counts = [r["actions"][action] for r in runs]
        bars = ax.barh([str(r["seed"]) for r in runs], counts, left=left,
                       label=action, color=color, height=.6)
        ax.bar_label(bars, labels=[str(n) if n else "" for n in counts],
                     label_type="center", color="black" if action == "pool_spaces" else "white")
        left = [x+y for x, y in zip(left, counts)]
    ax.invert_yaxis()
    ax.set(ylabel="Seed", xlabel="Số quyết định (một mẫu có thể có nhiều bước)")
    ax.set_title("Double DQN trên tập test tái dựng", loc="left", weight="bold")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.25), frameon=False)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("outputs/phase5"))
    parser.add_argument("--out", type=Path, default=Path("outputs/phase6"))
    args = parser.parse_args()
    report = summarize(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    plot(report["runs"], args.out / "actions.png")
    (args.out / "summary.json").write_bytes((json.dumps(report, indent=2)+"\n").encode("utf-8"))


if __name__ == "__main__":
    main()
