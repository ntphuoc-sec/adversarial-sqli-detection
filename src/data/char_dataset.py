"""Character vocabulary and datasets for the SQLi classifier."""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


class CharVocabulary:
    PAD = 0
    UNK = 1

    def __init__(self, characters: list[str], max_length: int = 200):
        if max_length < 9:
            raise ValueError("max_length must be at least 9")
        self.characters = characters
        self.max_length = max_length
        self.indices = {char: index + 2 for index, char in enumerate(characters)}

    @classmethod
    def build(cls, payloads, max_length: int = 200):
        return cls(sorted(set("".join(payloads))), max_length)

    def encode(self, payload: str) -> torch.Tensor:
        ids = [self.indices.get(char, self.UNK) for char in payload[:self.max_length]]
        ids.extend([self.PAD] * (self.max_length - len(ids)))
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return len(self.characters) + 2


def load_split(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False, dtype={"payload": str})
    if not {"payload", "label"}.issubset(frame.columns):
        raise ValueError(f"{path} must contain payload and label columns")
    if frame.empty or not frame["label"].isin([0, 1]).all():
        raise ValueError(f"{path} must contain rows with binary labels 0 or 1")
    return frame


class PayloadDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, vocabulary: CharVocabulary):
        self.payloads = frame["payload"].tolist()
        self.labels = frame["label"].astype(int).tolist()
        self.vocabulary = vocabulary

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.vocabulary.encode(self.payloads[index]), self.labels[index]
