"""Load a trained CNN once and predict labels and SQLi confidence."""

from __future__ import annotations

from pathlib import Path
import torch
from src.data.char_dataset import CharVocabulary
from src.models.char_cnn import CharCNN


class CNNPredictor:
    def __init__(self, checkpoint_path: str | Path, device: str = "cpu"):
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        config = checkpoint["config"]
        self.vocabulary = CharVocabulary(checkpoint["characters"], config["max_length"])
        self.model = CharCNN(len(self.vocabulary), config["embedding_dim"], config["channels"],
                             tuple(config["kernels"]), config["dropout"]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def predict(self, payload: str) -> dict:
        if not isinstance(payload, str):
            raise TypeError("payload must be a string")
        with torch.inference_mode():
            logits = self.model(self.vocabulary.encode(payload).unsqueeze(0).to(self.device))
            probabilities = logits.softmax(dim=1)[0]
        return {"label": int(probabilities.argmax().item()),
                "sqli_confidence": float(probabilities[1].item())}
