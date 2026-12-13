"""Defensive sequential classifier. Policy selection never receives ground truth."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from src.rl.phase3_data import ACTIONS, in_band


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv1d(2, 1, 7, padding=3, bias=False)
        self.rnn = nn.RNN(5, 16, num_layers=2, batch_first=True)
        self.head = nn.Linear(16, len(ACTIONS))

    def forward(self, state):
        summary = torch.stack([state.mean(-1), state.amax(-1)], 1)
        weighted = state * self.spatial(summary).sigmoid().transpose(1, 2)
        outputs, _ = self.rnn(weighted)
        return self.head(outputs.mean(1))


def legal(valid, node):
    """Two bits record which internal feature views have already been applied."""
    return torch.stack([torch.ones_like(node, dtype=torch.bool),
                        valid[:, 0] & ((node & 1) == 0),
                        valid[:, 1] & ((node & 2) == 0)], dim=1)


def reward(before, after, truth):
    return torch.expm1(torch.where(truth == 1, after-before, before-after))


def target_values(online, target, mask, returns, terminal, gamma):
    action = online.masked_fill(~mask, -torch.inf).argmax(1, keepdim=True)
    value = target.gather(1, action).squeeze(1)
    return returns + gamma * value.masked_fill(terminal, 0)


class Replay:
    """Prioritized ring buffer. Transitions reference immutable training features."""
    def __init__(self, rng, capacity=8192):
        self.rng = rng
        self.items = torch.empty((capacity, 3), dtype=torch.long)
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.size = self.cursor = 0

    def add(self, triples):
        n = len(triples)
        if n > len(self.items):
            raise ValueError("Block is larger than replay capacity")
        slots = (np.arange(n) + self.cursor) % len(self.items)
        self.items[slots] = triples
        self.priorities[slots] = max(self.priorities.max(), 1.)
        self.size = min(len(self.items), self.size + n)
        self.cursor = (self.cursor + n) % len(self.items)

    def sample(self, batch, beta):
        p = self.priorities[:self.size] ** .6
        p /= p.sum()
        i = self.rng.choice(self.size, batch, p=p)
        w = (self.size*p[i]) ** (-beta)
        return i, self.items[i], torch.tensor(w/w.max(), dtype=torch.float32)

    def update(self, indices, td):
        self.priorities[indices] = td.detach().abs().numpy() + 1e-5


@torch.no_grad()
def rollout(net, data, rows, epsilon=0.):
    """Run the same label-free logic during training, validation and inference."""
    node = torch.zeros_like(rows)
    active = torch.arange(len(rows))
    steps = []
    for _ in range(2):
        if not len(active):
            break
        idx = rows[active]
        current = node[active]
        mask = legal(data["valid"][idx], current)
        q = net(data["sequence"][idx, current])
        if epsilon:
            explore = torch.rand(len(active), 1) < epsilon
            q = torch.where(explore, torch.rand_like(q), q)
        action = q.masked_fill(~mask, -torch.inf).argmax(1)
        steps.append(torch.stack((idx, current, action), 1))
        nxt = current | action
        node[active] = nxt
        active = active[(action != 0) & in_band(data["scores"][idx, nxt])
                        & legal(data["valid"][idx], nxt)[:, 1:].any(1)]
    return node, steps


class Learner:
    def __init__(self, data, seed, gamma=.9, sync=50, lr=.001):
        if data["split"] != "train":
            raise ValueError("Replay accepts training data only")
        self.data, self.gamma, self.sync = data, gamma, sync
        self.online = QNetwork()
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.replay = Replay(np.random.default_rng(seed))
        self.updates = 0

    def step(self, batch, beta):
        indices, items, weights = self.replay.sample(batch, beta)
        i, src, action = items.T
        dst = src | action
        d = self.data
        before, after = d["scores"][i, src], d["scores"][i, dst]
        returns = reward(before, after, d["labels"][d["gate"][i]])
        mask = legal(d["valid"][i], dst)
        done = (action == 0) | ~in_band(after) | ~mask[:, 1:].any(1)
        with torch.no_grad():
            target = returns.clone()
            live = ~done
            if live.any():
                x = d["sequence"][i[live], dst[live]]
                target[live] = target_values(self.online(x), self.target(x), mask[live],
                                             returns[live], done[live], self.gamma)
        q = self.online(d["sequence"][i, src]).gather(1, action[:, None]).squeeze(1)
        td = target - q
        loss = (td.square() * weights).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5., error_if_nonfinite=True)
        self.optimizer.step()
        self.replay.update(indices, td)
        self.updates += 1
        if self.updates % self.sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()
