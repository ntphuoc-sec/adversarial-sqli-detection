from collections import Counter
from random import Random
import unittest

from src.rl.environment import NormalizationEnvironment
from src.rl.train_policy import state_key, train_episode


class PolicyRewardTests(unittest.TestCase):
    def test_partial_credit_requires_a_persisting_error(self):
        for initial, final, expected in ((0.58, 0.54, 0.01), (0.46, 0.42, -0.01)):
            with self.subTest(initial=initial):
                def predict(value):
                    score = initial if "/*" in value else final
                    return {"label": int(score >= 0.5), "sqli_confidence": score}

                env = NormalizationEnvironment(predict, "SELECT 'tea' /* menu */", sqlite_text=True)
                table = {state_key(env.observation, "cmt"): {"remove_comments": 1.0}}
                stats = {"actions": Counter(), "stop_reasons": Counter(), "total_reward": 0.0}
                train_episode(env, 0, table, Random(42), 0, stats, "cmt")
                self.assertAlmostEqual(stats["total_reward"], expected)
