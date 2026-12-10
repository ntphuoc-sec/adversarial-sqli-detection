"""Train a tabular Q-learning policy for defensive normalization (T14).

Uses the real CNNPredictor checkpoint and the synthetic adversarial sets
built by build_adversarial_set.py (train.json / test.json). The reward used
for learning is shaped from the sample's true label (was the CNN right
before vs after the action), not the environment's raw confidence-delta
reward, because the raw reward does not know the ground truth and would
happily reward raising SQLi confidence on a benign sample.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random

from src.models.predict_cnn import CNNPredictor
from src.rl.environment import ACTIONS, NormalizationEnvironment


LEARNING_RATE = 0.3
DISCOUNT = 0.9
EPSILON_START = 0.3
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.95  # per epoch
STEP_PENALTY = 0.01
EPOCHS = 60

# Regex dùng cho _technique_flags. Chỉ cần nhận diện "có hay không" một kiểu
# obfuscation chính; không tách token chi tiết vì state tabular phải nhỏ.
_COMMENT_RE = re.compile(r"--|/\*")
_URL_ENC_RE = re.compile(r"%[0-9a-fA-F]{2}")
_WS_RE = re.compile(r"\s\s|\t")
_CASE_RE = re.compile(r"\b(?:[A-Z]{2,}[a-z]|[a-z]+[A-Z])[A-Za-z]*\b")


def _technique_flags(payload: str) -> str:
    """Trả về class obfuscation chính theo thứ tự ưu tiên.

    Một mẫu có thể có nhiều kiểu obfuscation cùng lúc (build_adversarial_set
    áp nhiều action liên tiếp). Gộp thành một nhãn duy nhất giữ state space
    nhỏ; agent học chain thông qua việc state đổi class sau mỗi action.
    """
    if _COMMENT_RE.search(payload):
        return "cmt"
    if _URL_ENC_RE.search(payload):
        return "url"
    if _WS_RE.search(payload):
        return "ws"
    if _CASE_RE.search(payload):
        return "case"
    return "clean"

def state_key(observation, flags: str) -> str:
    """5 bin trong band [0.4, 0.6]; ngoài band episode đã dừng nên không cần."""
    confidence_bin = min(4, max(0, int((observation.sqli_confidence - 0.4) * 25)))
    return f"{observation.label}:{confidence_bin}:{observation.remaining_actions}:{flags}"


def greedy_action(q_table: dict, observation, flags: str) -> str:
    """Greedy action. Fallback về `skip` cho state chưa thăm để policy non
    không bắn normalization bừa trước khi học được gì."""
    values = q_table.get(state_key(observation, flags))
    if not values:
        return "skip"
    return max(ACTIONS, key=lambda action: values.get(action, 0.0))


def epsilon_at(epoch: int) -> float:
    return max(EPSILON_MIN, EPSILON_START * (EPSILON_DECAY ** epoch))


def train_episode(environment, true_label, q_table, rng, epsilon, stats, flags):
    while environment.stop_reason is None:
        observation = environment.observation
        state = state_key(observation, flags)

        if rng.random() < epsilon:
            action = rng.choice(ACTIONS)
        else:
            action = greedy_action(q_table, observation, flags)

        step = environment.step(action)
        stats["actions"][action] += 1

        correct_before = int(step.before.label == true_label)
        correct_after = int(step.after.label == true_label)
        reward = correct_after - correct_before

        # Partial credit: đang sai nhưng confidence tiến về phía đúng.
        # Chỉ thưởng khi action thực sự làm thay đổi input (tránh reward action rỗng).
        if action != "skip" and step.status == "changed":
            if true_label == 1 and correct_before == 0 and correct_after == 0:
                reward += (step.after.sqli_confidence - step.before.sqli_confidence) * 0.5
            elif true_label == 0 and correct_before == 1 and correct_after == 1:
                reward += (step.before.sqli_confidence - step.after.sqli_confidence) * 0.5

        if action != "skip":
            reward -= STEP_PENALTY
        stats["total_reward"] += reward

        future_value = 0.0
        if step.stop_reason is None:
            next_values = q_table.get(state_key(step.after, flags), {})
            future_value = max((next_values.get(a, 0.0) for a in ACTIONS), default=0.0)

        values = q_table.setdefault(state, {})
        previous = values.get(action, 0.0)
        values[action] = previous + LEARNING_RATE * (reward + DISCOUNT * future_value - previous)

        if step.stop_reason is not None:
            stats["stop_reasons"][step.stop_reason] += 1


def _greedy_episode(environment, q_table, flags):
    """Roll out greedy policy, track (action, step) để có action name."""
    transitions = []
    while environment.stop_reason is None:
        action = greedy_action(q_table, environment.observation, flags)
        step = environment.step(action)
        transitions.append((action, step))
    return transitions


def _file_md5(path: Path):
    if not path.exists():
        return None
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_adversarial_set(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_environment(predictor, sample):
    return NormalizationEnvironment(
        predictor.predict, sample["payload"],
        url_encoded=sample["url_encoded"], sqlite_text=sample["sqlite_text"],
    )


def run_training(samples, predictor, rng) -> tuple[dict, dict]:
    q_table: dict = {}
    skipped_out_of_band = 0
    episodes_trained = 0
    stats = {"actions": Counter(), "stop_reasons": Counter(), "total_reward": 0.0}

    for epoch in range(EPOCHS):
        epsilon = epsilon_at(epoch)
        rng.shuffle(samples)
        for sample in samples:
            env = make_environment(predictor, sample)
            if env.stop_reason is not None:
                # Checkpoint khác với lúc build tập adversarial, mẫu không còn
                # trong vùng bất định nữa. Bỏ qua thay vì ép vào episode rỗng.
                skipped_out_of_band += 1
                continue
            flags = _technique_flags(sample["payload"])
            train_episode(env, sample["true_label"], q_table, rng, epsilon, stats, flags)
            episodes_trained += 1

    train_summary = {
        "epochs": EPOCHS,
        "episodes_trained": episodes_trained,
        "skipped_out_of_band": skipped_out_of_band,
        "num_states": len(q_table),
        "total_reward": round(stats["total_reward"], 4),
        "avg_reward_per_step": round(
            stats["total_reward"] / max(1, sum(stats["actions"].values())), 6),
        "action_distribution": dict(stats["actions"]),
        "stop_reason_distribution": dict(stats["stop_reasons"]),
        "epsilon_start": EPSILON_START,
        "epsilon_end": round(epsilon_at(EPOCHS - 1), 4),
    }
    if skipped_out_of_band:
        print(f"[canh bao] {skipped_out_of_band} luot bi bo qua vi mau khong con trong vung bat dinh.")
    return q_table, train_summary


def _safe_rate(values):
    return round(sum(values) / len(values), 4) if values else None


def evaluate(samples, predictor, q_table):
    episodes = []
    recall_before, recall_after = [], []
    fp_before, fp_after = [], []
    conf_before_sqli, conf_after_sqli = [], []
    conf_before_benign, conf_after_benign = [], []
    action_counts: Counter = Counter()
    stop_reasons: Counter = Counter()
    bypassed = 0
    per_tech = defaultdict(lambda: {
        "sqli": 0, "sqli_recall_before": 0, "sqli_recall_after": 0,
        "benign": 0, "benign_fp_before": 0, "benign_fp_after": 0,
    })

    for sample in samples:
        env = make_environment(predictor, sample)
        obs0 = env.observation
        label_before = obs0.label
        conf_before = obs0.sqli_confidence
        was_bypassed = env.stop_reason is not None
        if was_bypassed:
            transitions, reason = [], env.stop_reason
            bypassed += 1
        else:
            flags = _technique_flags(sample["payload"])
            transitions = _greedy_episode(env, q_table, flags)
            reason = env.stop_reason
        label_after = env.observation.label
        conf_after = env.observation.sqli_confidence
        true_label = sample["true_label"]

        for action, _step in transitions:
            action_counts[action] += 1
        stop_reasons[reason or "unknown"] += 1

        if true_label == 1:
            recall_before.append(int(label_before == 1))
            recall_after.append(int(label_after == 1))
            conf_before_sqli.append(conf_before)
            conf_after_sqli.append(conf_after)
        else:
            fp_before.append(int(label_before == 1))
            fp_after.append(int(label_after == 1))
            conf_before_benign.append(conf_before)
            conf_after_benign.append(conf_after)

        # set(): mỗi mẫu chỉ tính 1 lần cho mỗi technique dù techniques tuple
        # có thể lặp (obfuscation chain áp cùng action nhiều lần).
        for tech in set(sample.get("techniques", ())):
            bucket = per_tech[tech]
            if true_label == 1:
                bucket["sqli"] += 1
                bucket["sqli_recall_before"] += int(label_before == 1)
                bucket["sqli_recall_after"] += int(label_after == 1)
            else:
                bucket["benign"] += 1
                bucket["benign_fp_before"] += int(label_before == 1)
                bucket["benign_fp_after"] += int(label_after == 1)

        episodes.append({
            "id": sample["id"],
            "true_label": true_label,
            "techniques": list(sample.get("techniques", ())),
            "label_before": label_before,
            "label_after": label_after,
            "confidence_before": round(conf_before, 6),
            "confidence_after": round(conf_after, 6),
            "bypassed": was_bypassed,
            "stop_reason": reason,
            "transitions": [
                {"action": action, **asdict(step)} for action, step in transitions
            ],
        })

    per_tech_summary = {}
    for tech, b in per_tech.items():
        per_tech_summary[tech] = {
            "sqli_count": b["sqli"],
            "recall_before": round(b["sqli_recall_before"] / b["sqli"], 4) if b["sqli"] else None,
            "recall_after": round(b["sqli_recall_after"] / b["sqli"], 4) if b["sqli"] else None,
            "benign_count": b["benign"],
            "false_positive_rate_before": round(b["benign_fp_before"] / b["benign"], 4) if b["benign"] else None,
            "false_positive_rate_after": round(b["benign_fp_after"] / b["benign"], 4) if b["benign"] else None,
        }

    summary = {
        "sample_count": len(samples),
        "sqli_count": len(recall_before),
        "benign_count": len(fp_before),
        "bypassed_count": bypassed,
        "recall_before": _safe_rate(recall_before),
        "recall_after": _safe_rate(recall_after),
        "false_positive_rate_before": _safe_rate(fp_before),
        "false_positive_rate_after": _safe_rate(fp_after),
        "avg_confidence_sqli_before": round(sum(conf_before_sqli) / len(conf_before_sqli), 6) if conf_before_sqli else None,
        "avg_confidence_sqli_after": round(sum(conf_after_sqli) / len(conf_after_sqli), 6) if conf_after_sqli else None,
        "avg_confidence_benign_before": round(sum(conf_before_benign) / len(conf_before_benign), 6) if conf_before_benign else None,
        "avg_confidence_benign_after": round(sum(conf_after_benign) / len(conf_after_benign), 6) if conf_after_benign else None,
        "avg_steps": round(sum(len(ep["transitions"]) for ep in episodes) / max(1, len(episodes)), 3),
        "action_distribution": dict(action_counts),
        "stop_reason_distribution": dict(stop_reasons),
        "per_technique": per_tech_summary,
    }
    return summary, episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/cnn/best.pt"))
    parser.add_argument("--train-set", type=Path, default=Path("data/adversarial/train.json"))
    parser.add_argument("--test-set", type=Path, default=Path("data/adversarial/test.json"))
    parser.add_argument("--policy-output", type=Path, default=Path("results/day5_rl_policy.json"))
    parser.add_argument("--eval-output", type=Path, default=Path("results/day5_rl_eval.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = Random(args.seed)
    predictor = CNNPredictor(args.checkpoint)
    checkpoint_md5 = _file_md5(args.checkpoint)

    train_payload = load_adversarial_set(args.train_set)
    test_payload = load_adversarial_set(args.test_set)
    train_samples = train_payload["samples"]
    test_samples = test_payload["samples"]

    q_table, train_summary = run_training(train_samples, predictor, rng)

    args.policy_output.parent.mkdir(parents=True, exist_ok=True)
    args.policy_output.write_text(json.dumps({
        "scope": "cnn_checkpoint",
        "checkpoint": str(args.checkpoint),
        "checkpoint_md5": checkpoint_md5,
        "train_set": str(args.train_set),
        "train_sample_count": len(train_samples),
        "actions": list(ACTIONS),
        "hyperparams": {
            "learning_rate": LEARNING_RATE,
            "discount": DISCOUNT,
            "epsilon_start": EPSILON_START,
            "epsilon_min": EPSILON_MIN,
            "epsilon_decay_per_epoch": EPSILON_DECAY,
            "step_penalty": STEP_PENALTY,
            "epochs": EPOCHS,
            "seed": args.seed,
        },
        "train_summary": train_summary,
        "q_table": q_table,
    }, indent=2), encoding="utf-8")

    summary, episodes = evaluate(test_samples, predictor, q_table)
    args.eval_output.parent.mkdir(parents=True, exist_ok=True)
    args.eval_output.write_text(json.dumps({
        "checkpoint": str(args.checkpoint),
        "checkpoint_md5": checkpoint_md5,
        "test_set": str(args.test_set),
        "test_sample_count": len(test_samples),
        "summary": summary,
        "episodes": episodes,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("Policy saved:", args.policy_output)
    print("Evaluation saved:", args.eval_output)


if __name__ == "__main__":
    main()