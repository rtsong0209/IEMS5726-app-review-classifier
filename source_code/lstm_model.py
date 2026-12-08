"""Shared LSTM architecture and text preprocessing for training and inference."""

from collections import Counter
import re

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


PAD_ID = 0
UNKNOWN_ID = 1
MAX_TOKENS = 96
MIN_TOKEN_COUNT = 2
MODEL_SETTINGS = {"embedding_dim": 64, "hidden_size": 64, "dropout": 0.25}
TOKEN_PATTERN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")


def tokenize(review: str) -> list[str]:
    return TOKEN_PATTERN.findall(review.casefold())


def build_vocabulary(reviews: list[str]) -> dict[str, int]:
    counts = Counter(token for review in reviews for token in tokenize(review))
    vocabulary = {"<pad>": PAD_ID, "<unk>": UNKNOWN_ID}
    for token, count in sorted(counts.items()):
        if count >= MIN_TOKEN_COUNT:
            vocabulary[token] = len(vocabulary)
    return vocabulary


def encode_review(review: str, vocabulary: dict[str, int], max_tokens: int = MAX_TOKENS) -> torch.Tensor:
    ids = [vocabulary.get(token, UNKNOWN_ID) for token in tokenize(review)[:max_tokens]]
    return torch.tensor(ids or [UNKNOWN_ID], dtype=torch.long)


def pad_reviews(sequences: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = pad_sequence(sequences, batch_first=True, padding_value=PAD_ID)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    return tokens, lengths


class ReviewLSTM(nn.Module):
    def __init__(self, vocab_size: int, num_labels: int, embedding_dim: int, hidden_size: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, num_labels)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embeddings = self.dropout(self.embedding(tokens))
        sequence_output, _ = self.lstm(embeddings)
        batch_positions = torch.arange(tokens.shape[0], device=tokens.device)
        last_valid_output = sequence_output[batch_positions, lengths - 1]
        return self.linear(self.dropout(last_valid_output))
