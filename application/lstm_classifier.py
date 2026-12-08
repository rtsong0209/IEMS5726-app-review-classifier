"""Load and run a trained LSTM checkpoint for application inference."""

from io import BytesIO
from pathlib import Path

import torch

from source_code.lstm_model import ReviewLSTM, encode_review, pad_reviews


class LSTMClassifier:
    """Small sklearn-like wrapper around the saved PyTorch LSTM checkpoint."""

    def __init__(self, checkpoint_path: Path):
        torch.set_num_threads(2)
        checkpoint_bytes = checkpoint_path.read_bytes()
        checkpoint = torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
        metadata = checkpoint.get("validation", {})
        required = {"labels", "model_settings", "max_tokens", "batch_size"}
        if not required.issubset(metadata):
            raise ValueError("The LSTM checkpoint is missing inference metadata.")

        self.classes_ = list(metadata["labels"])
        if len(self.classes_) != 4 or len(set(self.classes_)) != 4:
            raise ValueError("The LSTM checkpoint must contain the four project labels.")

        self.vocabulary = checkpoint["vocabulary"]
        self.max_tokens = int(metadata["max_tokens"])
        self.batch_size = int(metadata["batch_size"])
        self.model = ReviewLSTM(
            len(self.vocabulary),
            len(self.classes_),
            **metadata["model_settings"],
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, reviews: list[str]) -> list[str]:
        if not reviews:
            return []

        predictions = []
        for start in range(0, len(reviews), self.batch_size):
            batch = reviews[start : start + self.batch_size]
            sequences = [
                encode_review(review, self.vocabulary, self.max_tokens)
                for review in batch
            ]
            tokens, lengths = pad_reviews(sequences)
            indices = self.model(tokens, lengths).argmax(dim=1).tolist()
            predictions.extend(self.classes_[index] for index in indices)
        return predictions
