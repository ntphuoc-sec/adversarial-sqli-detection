import unittest

from src.rl.environment import MAX_ACTIONS, NO_CHANGE_PENALTY, NormalizationEnvironment


def predict_with(confidence):
    return lambda payload: {"label": int(confidence > 0.5), "sqli_confidence": confidence}


class NormalizationEnvironmentTests(unittest.TestCase):
    def test_gate_is_inclusive(self):
        for confidence in (0.39, 0.4, 0.6, 0.61):
            with self.subTest(confidence=confidence):
                environment = NormalizationEnvironment(predict_with(confidence), "winter coat")
                if 0.4 <= confidence <= 0.6:
                    step = environment.step("skip")
                    self.assertEqual((step.reward, step.stop_reason), (0.0, "skip"))
                else:
                    self.assertEqual(environment.stop_reason, "outside_uncertainty_band")
                with self.assertRaises(RuntimeError):
                    environment.step("skip")

    def test_applies_only_requested_action_and_scores_new_text(self):
        source = " SELECT 'Keep  spaces' /* note */ FROM Inventory "
        expected = " SELECT 'Keep  spaces'   FROM Inventory "
        calls = []

        def predict(payload):
            calls.append(payload)
            confidence = 0.45 if payload == source else 0.55
            return predict_with(confidence)(payload)

        environment = NormalizationEnvironment(predict, source, sqlite_text=True)
        step = environment.step("remove_comments")
        self.assertEqual(calls, [source, expected])
        self.assertEqual((step.payload_before, step.payload_after), (source, expected))
        self.assertEqual((step.before.label, step.after.label), (0, 1))
        self.assertAlmostEqual(step.reward, 0.10)
        self.assertEqual(step.after.remaining_actions, MAX_ACTIONS - 1)
        self.assertIsNone(step.stop_reason)

    def test_decodes_once_and_stops_at_action_limit(self):
        environment = NormalizationEnvironment(predict_with(0.5), "sale%2520today", url_encoded=True)
        first = environment.step("url_decode")
        self.assertEqual(first.payload_after, "sale%20today")
        for _ in range(MAX_ACTIONS - 1):
            step = environment.step("url_decode")
            self.assertEqual(step.payload_after, first.payload_after)
            self.assertEqual((step.status, step.reward), ("skipped", NO_CHANGE_PENALTY))
        self.assertEqual((step.after.remaining_actions, step.stop_reason), (0, "max_actions"))
        with self.assertRaises(RuntimeError):
            environment.step("skip")

    def test_requires_context_and_preserves_state_on_unknown_action(self):
        environment = NormalizationEnvironment(predict_with(0.5), " SELECT Name FROM Inventory ")
        with self.assertRaises(ValueError):
            environment.step("unknown")
        self.assertEqual(environment.observation.remaining_actions, MAX_ACTIONS)
        step = environment.step("normalize_case")
        self.assertEqual(step.status, "skipped")
        self.assertEqual(step.payload_after, step.payload_before)

    def test_requires_successful_decode_for_encoded_sqlite_text(self):
        environment = NormalizationEnvironment(
            predict_with(0.5), "SELECT%ZZ", url_encoded=True, sqlite_text=True,
        )
        self.assertEqual(environment.step("normalize_case").status, "skipped")
        self.assertEqual(environment.step("url_decode").status, "skipped")
        self.assertEqual(environment.step("normalize_case").status, "skipped")
