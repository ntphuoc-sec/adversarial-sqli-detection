"""Offline inference for the Streamlit demo."""

from dataclasses import dataclass
import json
from math import isfinite
from time import perf_counter

from src.rl.environment import ACTIONS, NormalizationEnvironment, Observation, Transition
from src.rl.train_policy import _greedy_episode, _technique_flags


@dataclass(frozen=True)
class Prediction:
    payload: str
    initial: Observation
    steps: tuple[Transition, ...]
    reason: str
    elapsed_ms: float
    catalog: bool

    @property
    def final(self):
        return self.steps[-1].after if self.steps else self.initial


def read_policy(path, digest, *, catalog=False, offline=False):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        expected = "benign_catalog_controls" if catalog else ("offline_demo" if offline else "cnn_checkpoint")
        if data["scope"] != expected:
            return None, "Policy không đúng phạm vi sử dụng."
        if data["checkpoint_md5"] != digest:
            return None, "Policy và checkpoint CNN không khớp."
        table = data["q_table"]
        if not isinstance(table, dict) or not table:
            raise ValueError
        for values in table.values():
            if not isinstance(values, dict) or not values:
                raise ValueError
            for action, value in values.items():
                if action not in ACTIONS or type(value) not in (float, int) or not isfinite(value):
                    raise ValueError
        if catalog:
            payload = data["demo_episode"]["transitions"][0]["payload_before"]
            if not isinstance(payload, str) or not payload.strip():
                raise ValueError
        return data, ""
    except FileNotFoundError:
        return None, f"Thiếu {path.name}."
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError):
        return None, f"Không đọc được dữ liệu trong {path.name}."


def classify(predict, payload, policy, *, catalog=False, url_encoded=False, sqlite_text=False):
    if catalog:
        payload = policy["demo_episode"]["transitions"][0]["payload_before"]
        sqlite_text, url_encoded = True, False
    started = perf_counter()
    env = NormalizationEnvironment(predict, payload, url_encoded=url_encoded, sqlite_text=sqlite_text)
    initial = env.observation
    steps = ()
    if env.stop_reason is None and policy is not None:
        steps = tuple(step for _, step in _greedy_episode(env, policy["q_table"], _technique_flags(payload)))
    return Prediction(payload, initial, steps, env.stop_reason or "missing_policy",
                      (perf_counter() - started) * 1000, catalog)
