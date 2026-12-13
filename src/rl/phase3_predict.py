"""Label-free, single-request inference for the separate phase 3 pair."""
from pathlib import Path
from time import perf_counter

import torch

from src.models.paper_cnn import encode
from src.rl.double_dqn import legal
from src.rl.phase3_data import ACTIONS, CPU, classifier, in_band, views
from src.rl.train_phase3 import load_agent


class HybridPredictor:
    def __init__(self, checkpoint=CPU, agent=Path("outputs/phase3/best.pt")):
        self.cnn, self.hashes = classifier(checkpoint)
        self.agent = load_agent(agent, checkpoint)

    @torch.inference_mode()
    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected nonempty input")
        start = perf_counter()
        ids = torch.tensor([encode(text)])
        logits, sequence = self.cnn(ids, raw_sequence=True)
        initial = score = logits.softmax(1)[0, 1]
        steps = []
        if in_band(initial):
            variants = views(ids)
            valid = (variants[:, 1:3] != variants[:, :1]).any(-1)
            node = 0
            for _ in range(2):
                mask = legal(valid, torch.tensor([node]))
                action = int(self.agent(sequence).masked_fill(~mask, -torch.inf).argmax(1).item())
                node |= action
                if action:
                    logits, sequence = self.cnn(variants[:, node], raw_sequence=True)
                    score = logits.softmax(1)[0, 1]
                steps.append({"action": ACTIONS[action], "score": float(score)})
                if not action or not in_band(score) or not legal(valid, torch.tensor([node]))[:, 1:].any():
                    break
        return dict(before=float(initial), score=float(score), label=int(score > .5),
                    steps=steps, elapsed_ms=1000*(perf_counter()-start))
