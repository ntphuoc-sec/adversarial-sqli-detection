from src.evaluation.check_normalization import SQLITE_DEMO_CONTROL
from src.models.predict_cnn import CNNPredictor
from src.rl.environment import NormalizationEnvironment


def run_episode(environment, choose_action):
    transitions = []
    while environment.stop_reason is None:
        action = choose_action(environment.observation)
        transitions.append(environment.step(action))
    return transitions, environment.stop_reason


def main():
    predictor = CNNPredictor("results/cnn/best.pt")
    fixed_actions = iter(
        ("remove_comments", "normalize_case", "normalize_whitespace", "skip")
    )
    policies = {
        "skip": lambda observation: "skip",
        "fixed": lambda observation: next(fixed_actions, "skip"),
    }

    for name, policy in policies.items():
        environment = NormalizationEnvironment(
            predictor.predict,
            SQLITE_DEMO_CONTROL,
            sqlite_text=True,
            replay_control=True,
        )
        steps, reason = run_episode(environment, policy)
        print(name, "stop_reason =", reason)
        for step in steps:
            print(
                step.action,
                step.status,
                f"{step.before.sqli_confidence:.4%}",
                f"{step.after.sqli_confidence:.4%}",
                f"reward={step.reward:+.6f}",
            )


if __name__ == "__main__":
    main()