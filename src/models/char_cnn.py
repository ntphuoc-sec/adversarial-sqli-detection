"""Multi-scale character CNN for binary SQLi classification."""

import torch
from torch import nn


class CharCNN(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 32, channels: int = 64,
                 kernels: tuple = (1, 3, 5, 7, 9), dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embedding_dim, channels, kernel_size=kernel) for kernel in kernels
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(kernels), 2)

    def forward(self, inputs):
        embedded = self.embedding(inputs).transpose(1, 2)
        features = [torch.relu(conv(embedded)).amax(dim=2) for conv in self.convolutions]
        return self.classifier(self.dropout(torch.cat(features, dim=1)))
