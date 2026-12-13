"""Character classifier with separate classification and sequence feature heads."""
import torch
from torch import nn
from torch.nn import functional as F


def encode(text, length=200):
    # Paper section III: printable ASCII 1..95, 0 for padding/unknown.
    ids = [ord(c) - 31 if ' ' <= c <= '~' else 0 for c in text[:length]]
    return ids + [0] * (length - len(ids))


class ChannelGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(64, 32, bias=False), nn.ReLU(),
                                     nn.Linear(32, 64, bias=False))

    def forward(self, x):
        weights = self.project(x.mean(-1)) + self.project(x.amax(-1))
        return x * weights.sigmoid().unsqueeze(-1)


class PaperCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(100, 32)
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(32, 64, k, padding=k // 2),
                          nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.5), ChannelGate())
            for k in (1, 3, 5, 7, 9)
        ])
        self.classifier = nn.Sequential(nn.Linear(320, 64), nn.BatchNorm1d(64),
                                        nn.Dropout(0.5), nn.Linear(64, 2))
        # Spatial weighting is on the sequence path only (paper, Fig. 4).
        self.spatial = nn.Conv1d(2, 1, 7, padding=3, bias=False)

    def forward(self, ids, return_features=False, *, raw_sequence=False):
        x = self.embedding(ids).transpose(1, 2)
        maps = [branch(x) for branch in self.branches]
        logits = self.classifier(torch.cat([m.amax(-1) for m in maps], dim=1))
        if not return_features and not raw_sequence:
            return logits
        sequence = torch.stack([m.mean(1) for m in maps], dim=1)
        if raw_sequence:
            # The DDQN owns the trainable spatial gate. The classifier stays frozen.
            return logits, sequence.transpose(1, 2)
        descriptors = torch.stack((sequence.mean(1), sequence.amax(1)), dim=1)
        return logits, (sequence * self.spatial(descriptors).sigmoid()).transpose(1, 2)


def objective(logits, labels, penalty):
    # The authors' public classifier passes softmax outputs to CrossEntropyLoss.
    probs = logits.softmax(dim=1)
    return F.cross_entropy(probs, labels) + penalty * probs.max(1).values.mean()
