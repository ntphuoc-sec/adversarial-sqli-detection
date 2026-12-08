"""Run bounded defensive normalization episodes around CNN inference."""

from dataclasses import dataclass
from typing import Callable, Optional

from src.data.normalize_input import NORMALIZATION_ACTIONS, normalize_action


UNCERTAINTY_BAND = (0.4, 0.6)
MAX_ACTIONS = 5
ACTIONS = (*NORMALIZATION_ACTIONS, "skip")
NO_CHANGE_PENALTY = -0.01


def is_uncertain(confidence: float) -> bool:
    lower, upper = UNCERTAINTY_BAND
    return lower <= confidence <= upper


@dataclass(frozen=True)
class Observation:
    label: int
    sqli_confidence: float
    remaining_actions: int


@dataclass(frozen=True)
class Transition:
    action: str
    status: str
    payload_before: str
    payload_after: str
    before: Observation
    after: Observation
    reward: float
    stop_reason: Optional[str]


class NormalizationEnvironment:
    """One input per episode. The caller supplies the action at each step."""

    def __init__(
        self, predict: Callable[[str], dict], payload: str, *,
        url_encoded: bool = False, sqlite_text: bool = False, replay_control: bool = False,
    ) -> None:
        self._predict = predict
        self._url_pending = url_encoded
        self._sqlite_text = sqlite_text
        self._payload = payload
        initial = predict(payload)
        self.observation = Observation(initial["label"], initial["sqli_confidence"], MAX_ACTIONS)
        self.stop_reason = None
        if not replay_control and not is_uncertain(self.observation.sqli_confidence):
            self.stop_reason = "outside_uncertainty_band"

    def step(self, action: str) -> Transition:
        if self.stop_reason is not None:
            raise RuntimeError("The episode has ended")
        if action not in ACTIONS:
            raise ValueError(f"Unknown action: {action}")

        before = self.observation
        payload_before = self._payload
        payload_after = payload_before
        label = before.label
        confidence = before.sqli_confidence
        remaining = before.remaining_actions - 1
        stop_reason = None

        if action == "skip":
            status, reward, stop_reason = "skipped", 0.0, "skip"
        else:
            payload_after, normalization = normalize_action(
                payload_before, action, url_encoded=self._url_pending,
                sqlite_text=self._sqlite_text and not self._url_pending,
            )
            status = normalization.status
            reward = NO_CHANGE_PENALTY
            if status == "changed":
                prediction = self._predict(payload_after)
                label = prediction["label"]
                confidence = prediction["sqli_confidence"]
                reward = confidence - before.sqli_confidence
            if action == "url_decode" and status != "skipped":
                self._url_pending = False
            if remaining == 0:
                stop_reason = "max_actions"

        after = Observation(label, confidence, remaining)
        self._payload = payload_after
        self.observation = after
        self.stop_reason = stop_reason
        return Transition(action, status, payload_before, payload_after, before, after, reward, stop_reason)
