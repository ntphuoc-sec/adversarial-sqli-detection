import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest
import torch

from src.models.paper_cnn import encode
from src.rl.double_dqn import Learner, QNetwork, Replay, legal, reward, rollout, target_values
from src.rl.phase3_data import CPU, classifier, extract, views
from src.rl.phase3_predict import HybridPredictor
from src.rl.train_phase3 import load_agent


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/"outputs/phase3"


class PhaseThreeTests(unittest.TestCase):
    def test_view_mask_and_padding(self):
        ids = torch.tensor([encode("Milk  Tea"), encode("tea")])
        matrix = views(ids)
        self.assertTrue(torch.equal(matrix[0, 3], torch.tensor(encode("milk tea"))))
        self.assertTrue(torch.equal(matrix[:, 0], ids))
        valid = (matrix[:, 1:3] != matrix[:, :1]).any(-1)
        self.assertEqual(legal(valid, torch.tensor([1, 0])).tolist(),
                         [[True, False, True], [True, False, False]])

    def test_double_q_mask_and_terminal(self):
        outputs = torch.tensor([[1., 2., 9.], [1., 2., 9.]])
        target = torch.tensor([[6., 3., 8.], [6., 3., 8.]])
        mask = torch.tensor([[True, True, False]]*2)
        result = target_values(outputs, target, mask, torch.ones(2), torch.tensor([False, True]), .5)
        torch.testing.assert_close(result, torch.tensor([2.5, 1.]))

    def test_rewards_use_correct_class(self):
        values = reward(torch.tensor([.5, .5]), torch.tensor([.6, .6]), torch.tensor([0, 1]))
        self.assertLess(values[0].item(), 0)
        self.assertGreater(values[1].item(), 0)

    def test_ring_wrap_and_priority(self):
        bank = Replay(np.random.default_rng(42), capacity=3)
        bank.add(torch.tensor([[0, 0, 0], [1, 0, 0]]))
        bank.add(torch.tensor([[2, 0, 0], [3, 0, 0]]))
        self.assertEqual(bank.items[:, 0].tolist(), [3, 1, 2])
        bank.update([1], torch.tensor([-10.]))
        self.assertGreater(bank.priorities[1], bank.priorities[0])
        idx, _, weights = bank.sample(128, 1)
        self.assertGreater((idx == 1).sum(), (idx == 0).sum())
        self.assertLessEqual(float(weights.max()), 1.)

    def test_two_steps_without_labels(self):
        net = QNetwork()
        with torch.no_grad():
            net.head.weight.zero_()
            net.head.bias.copy_(torch.tensor([0., 2., 1.]))
        data = {"valid": torch.ones(2, 2, dtype=torch.bool), "sequence": torch.zeros(2, 4, 200, 5),
                "scores": torch.full((2, 4), .5)}
        data["scores"][1, 1] = .1
        selected, steps = rollout(net, data, torch.arange(2))
        self.assertEqual(selected.tolist(), [3, 1])
        self.assertEqual(len(steps), 2)
        with self.assertRaises(ValueError):
            Learner({"split": "test"}, 42)

    def test_training_updates_spatial_and_syncs_target(self):
        torch.manual_seed(42)
        dummy = dict(split="train", valid=torch.ones(1, 2, dtype=torch.bool),
                     sequence=torch.rand(1, 4, 200, 5), gate=torch.tensor([0]),
                     labels=torch.tensor([1]), scores=torch.tensor([[.5, .54, .55, .7]]))
        learner = Learner(dummy, 42, sync=2)
        learner.replay.add(torch.tensor([[0, 0, 1]]))
        learner.step(2, 1.)
        self.assertFalse(torch.equal(learner.online.spatial.weight, learner.target.spatial.weight))
        learner.step(2, 1.)
        torch.testing.assert_close(learner.online.spatial.weight, learner.target.spatial.weight)
        self.assertFalse(learner.target.spatial.weight.requires_grad)

    def test_checkpoint_and_cached_predictions(self):
        with TemporaryDirectory() as tmp:
            fake = Path(tmp)/"other.pt"
            fake.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                load_agent(RUN/"best.pt", fake)
        model = HybridPredictor(ROOT/CPU, RUN/"best.pt")
        inputs = ["laptop", "Coffee  shop", "Tea", "milk"]
        base, scores, features, valid = extract(model.cnn, torch.tensor([encode(t) for t in inputs]))
        self.assertEqual(features.shape[1:], (4, 200, 5))
        with self.assertRaises(ValueError):
            model.predict("  ")
        for text, p in zip(inputs, base):
            self.assertAlmostEqual(model.predict(text)["before"], float(p), places=4)

    def test_tab(self):
        ui = AppTest.from_file(str(ROOT/"app/cnn_demo.py"), default_timeout=60).run()
        self.assertEqual(ui.tabs[-1].label, "Double DQN")
        ui.text_area(key="ddqn_text").input("laptop")
        next(b for b in ui.button if b.label == "Chạy CLCNN + Double DQN").click().run()
        self.assertFalse(ui.exception)
        self.assertIn(ui.session_state["ddqn_result"][1]["label"], (0, 1))
        self.assertEqual(len(ui.tabs[-1].table), 1)

    def test_episode_totals(self):
        test = json.loads((RUN/"metrics.json").read_text())["test"]
        traces = [json.loads(s) for s in (RUN/"test_episodes.jsonl").read_text().splitlines()]
        self.assertEqual(len(traces), test["gated"])
        self.assertEqual(sum(len(t["steps"]) for t in traces), sum(test["actions"].values()))
        self.assertTrue(all(1 <= len(t["steps"]) <= 2 for t in traces))
