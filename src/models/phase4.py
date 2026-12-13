"""Three offline reference models. Fit the token vocabulary on train only."""
from collections import Counter
import re

import numpy as np
import torch
from torch import nn


TOKEN = re.compile(r"[A-Za-z]+|[0-9]+| +|[^A-Za-z0-9 ]")
MAX_CHARS = 200
MAX_TOKENS = 64
MODELS = ("ANN", "TextCNN", "LSTM")


def tokens(text):
    return TOKEN.findall(text[:MAX_CHARS])[:MAX_TOKENS]


def vocabulary(train):
    counts = Counter()
    for text in train:
        counts.update(tokens(text))
    # Keep the two reserved indices separate from all real strings.
    return {token: i for i, (token, _) in enumerate(counts.most_common(4094), start=2)}


def token_tensor(texts, vocab):
    rows = np.zeros((len(texts), MAX_TOKENS), dtype=np.int64)
    for i, text in enumerate(texts):
        ids = [vocab.get(t, 1) for t in tokens(text)]
        rows[i, :len(ids)] = ids
    return torch.from_numpy(rows)


def frequencies(texts):
    """Normalized frequencies for ASCII and unknown, plus relative length."""
    result = np.zeros((len(texts), 97), dtype=np.float32)
    for i, text in enumerate(texts):
        text = text[:MAX_CHARS]
        row = result[i]
        for char, count in Counter(text).items():
            row[ord(char)-31 if " " <= char <= "~" else 0] += count
        row[:96] /= max(len(text), 1)
        row[96] = len(text)/MAX_CHARS
    return torch.from_numpy(result)


class TextCNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 32, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(32, 32, k) for k in (3, 4, 5))
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(96, 2))

    def forward(self, x):
        vectors = self.embedding(x).transpose(1, 2)
        pooled = [layer(vectors).relu().amax(-1) for layer in self.filters]
        return self.head(torch.cat(pooled, dim=1))


class LSTM(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 32, padding_idx=0)
        self.sequence = nn.LSTM(32, 32, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(32, 2))

    def forward(self, x):
        output, _ = self.sequence(self.embedding(x))
        last = x.ne(0).sum(1).clamp_min(1) - 1
        return self.head(output[torch.arange(len(x), device=x.device), last])


def build(name, vocab):
    if name == "ANN":
        return nn.Sequential(nn.Linear(97, 128), nn.ReLU(), nn.Dropout(.2),
                             nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
    return {"LSTM": LSTM, "TextCNN": TextCNN}[name](len(vocab)+2)


def restore(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = build(state["name"], state["vocab"])
    model.load_state_dict(state["model"])
    return model.eval(), state
