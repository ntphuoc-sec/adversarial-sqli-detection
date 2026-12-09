import json
from pathlib import Path
from random import Random

from src.rl.environment import NormalizationEnvironment
from src.rl.run_episode import run_episode


ACTIONS = ("skip", "normalize_whitespace")


def state_key(observation):
    confidence_bin = min(19, int(observation.sqli_confidence * 20))
    return f"{observation.label}:{confidence_bin}:{observation.remaining_actions}"


def greedy_action(q_table, observation):
    values = q_table.get(state_key(observation), {})
    return max(ACTIONS, key=lambda action: values.get(action, 0.0))


def train_episode(environment, true_label, q_table, rng):
    while environment.stop_reason is None:
        observation = environment.observation
        state = state_key(observation)

        if rng.random() < 0.35:
            action = rng.choice(ACTIONS)
        else:
            action = greedy_action(q_table, observation)

        step = environment.step(action)
        correct_before = int(step.before.label == true_label)
        correct_after = int(step.after.label == true_label)
        reward = correct_after - correct_before
        if action != "skip":
            reward -= 0.01

        future_value = 0.0
        if step.stop_reason is None:
            next_values = q_table.get(state_key(step.after), {})
            future_value = max(next_values.get(a, 0.0) for a in ACTIONS)

        values = q_table.setdefault(state, {})
        previous = values.get(action, 0.0)
        values[action] = previous + 0.3 * (reward + 0.9 * future_value - previous)


def simulated_predict(text):
    normalized = "  " not in text
    if "Name" in text:
        # Tình huống giả lập: chuẩn hóa làm phát sinh cảnh báo nhầm.
        return {"label": int(normalized), "sqli_confidence": 0.55 if normalized else 0.43}

    # Tình huống giả lập: chuẩn hóa sửa được dự đoán sai.
    return {"label": int(normalized), "sqli_confidence": 0.80 if normalized else 0.49}


def main():
    samples = (
        ("benign_control", "SELECT  Name FROM Catalog", 0),
        ("simulated_miss", "SELECT  Price FROM Catalog", 1),
    )
    rng = Random(42)
    q_table = {}

    for _ in range(100):
        for _, text, label in samples:
            env = NormalizationEnvironment(simulated_predict, text, sqlite_text=True)
            train_episode(env, label, q_table, rng)

    output = Path("results/day5_policy_smoke.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"scope": "simulated", "q_table": q_table}, indent=2),
        encoding="utf-8",
    )
    restored = json.loads(output.read_text(encoding="utf-8"))["q_table"]

    for name, text, _ in samples:
        env = NormalizationEnvironment(simulated_predict, text, sqlite_text=True)
        steps, reason = run_episode(env, lambda obs: greedy_action(restored, obs))
        print(name, [step.action for step in steps], "label =", env.observation.label, "stop =", reason)

    print("Saved:", output)


if __name__ == "__main__":
    main()