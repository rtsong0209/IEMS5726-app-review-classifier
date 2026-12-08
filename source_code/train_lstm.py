"""Train a word-level LSTM and select a checkpoint on validation Macro-F1."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from train_baseline import DEFAULT_DATA_DIR, ROOT, evaluate, load_reviews


DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "lstm"
SEED = 5726
PAD_ID = 0
UNKNOWN_ID = 1
MAX_TOKENS = 96
MIN_TOKEN_COUNT = 2
BATCH_SIZE = 32
PATIENCE = 5
LEARNING_RATE = 0.002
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


def encode_review(review: str, vocabulary: dict[str, int], max_tokens: int) -> torch.Tensor:
    ids = [vocabulary.get(token, UNKNOWN_ID) for token in tokenize(review)[:max_tokens]]
    return torch.tensor(ids or [UNKNOWN_ID], dtype=torch.long)


def pad_reviews(sequences):
    tokens = pad_sequence(sequences, batch_first=True, padding_value=PAD_ID)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    return tokens, lengths


def collate_batch(batch):
    sequences, labels = zip(*batch)
    tokens, lengths = pad_reviews(sequences)
    return tokens, lengths, torch.tensor(labels, dtype=torch.long)


class ReviewLSTM(nn.Module):
    def __init__(self, vocab_size, num_labels, embedding_dim, hidden_size, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, num_labels)

    def forward(self, tokens, lengths):
        embeddings = self.dropout(self.embedding(tokens))
        sequence_output, _ = self.lstm(embeddings)
        batch_positions = torch.arange(tokens.shape[0], device=tokens.device)
        last_valid_output = sequence_output[batch_positions, lengths - 1]
        return self.linear(self.dropout(last_valid_output))


def train_epoch(model, loader, optimizer, criterion) -> float:
    model.train()
    total_loss = 0.0
    total_weight = 0.0
    for tokens, lengths, targets in loader:
        optimizer.zero_grad()
        logits = model(tokens, lengths)
        loss_sum = criterion(logits, targets)
        batch_weight = criterion.weight[targets].sum().item()
        (loss_sum / batch_weight).backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss_sum.item()
        total_weight += batch_weight
    return total_loss / total_weight


@torch.inference_mode()
def evaluate_model(model, loader, criterion, labels: list[str]) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    actual = []
    predicted = []
    for tokens, lengths, targets in loader:
        logits = model(tokens, lengths)
        total_loss += criterion(logits, targets).item()
        total_weight += criterion.weight[targets].sum().item()
        actual.extend(labels[index] for index in targets.tolist())
        predicted.extend(labels[index] for index in logits.argmax(dim=1).tolist())

    return total_loss / total_weight, evaluate(actual, predicted, labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    train_reviews, train_labels = load_reviews(args.data_dir / "train.csv")
    validation_reviews, validation_labels = load_reviews(args.data_dir / "validation.csv")
    labels = sorted(set(train_labels))
    if set(validation_labels).difference(labels):
        raise ValueError("The validation split contains a label absent from training.")
    label_ids = {label: index for index, label in enumerate(labels)}
    vocabulary = build_vocabulary(train_reviews)
    train_examples = [
        (encode_review(review, vocabulary, MAX_TOKENS), label_ids[label])
        for review, label in zip(train_reviews, train_labels)
    ]
    validation_examples = [
        (encode_review(review, vocabulary, MAX_TOKENS), label_ids[label])
        for review, label in zip(validation_reviews, validation_labels)
    ]
    train_loader = DataLoader(
        train_examples,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        collate_fn=collate_batch,
    )
    validation_loader = DataLoader(
        validation_examples, batch_size=BATCH_SIZE, collate_fn=collate_batch
    )

    model = ReviewLSTM(len(vocabulary), len(labels), **MODEL_SETTINGS)
    train_counts = Counter(train_labels)
    weights = torch.tensor(
        [len(train_labels) / (len(labels) * train_counts[label]) for label in labels],
        dtype=torch.float32,
    )
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=args.output_dir))
    print(f"Artifacts: {run_dir}", flush=True)
    print(
        f"Train: {len(train_reviews)} | Validation: {len(validation_reviews)} "
        f"| Vocabulary: {len(vocabulary)} | Device: CPU",
        flush=True,
    )
    metadata = {
        "seed": SEED,
        "labels": labels,
        "model_settings": MODEL_SETTINGS,
        "max_tokens": MAX_TOKENS,
        "min_token_count": MIN_TOKEN_COUNT,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "patience": PATIENCE,
        "max_epochs": args.epochs,
        "train_rows": len(train_reviews),
        "validation_rows": len(validation_reviews),
        "class_weights": dict(zip(labels, weights.tolist())),
    }
    best_epoch = 0
    best_score = -1.0
    history_fields = (
        "epoch", "train_loss", "validation_loss", "validation_macro_f1", "validation_accuracy"
    )
    with (run_dir / "training_history.csv").open("w", encoding="utf-8", newline="") as history:
        writer = csv.DictWriter(history, fieldnames=history_fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, criterion)
            validation_loss, metrics = evaluate_model(model, validation_loader, criterion, labels)
            validation_f1 = metrics["macro_f1"]
            improved = validation_f1 > best_score
            if improved:
                best_epoch = epoch
                best_score = validation_f1
                best_result = {
                    **metadata,
                    "split": "validation",
                    "best_epoch": best_epoch,
                    "validation_loss": validation_loss,
                    **metrics,
                }
                temporary_checkpoint = run_dir / ".model.pt.tmp"
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "vocabulary": vocabulary,
                        "validation": best_result,
                    },
                    temporary_checkpoint,
                )
                temporary_checkpoint.replace(run_dir / "model.pt")

            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "validation_macro_f1": validation_f1,
                    "validation_accuracy": metrics["accuracy"],
                }
            )
            history.flush()
            marker = " | checkpoint saved" if improved else ""
            print(
                f"Epoch {epoch:02d} | Train loss {train_loss:.4f} | "
                f"Val loss {validation_loss:.4f} | Val Macro-F1 {validation_f1:.4f}{marker}",
                flush=True,
            )
            if epoch - best_epoch >= PATIENCE:
                print(f"Early stop at epoch {epoch}.", flush=True)
                break

    (run_dir / "validation_metrics.json").write_text(
        json.dumps(best_result, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Best epoch: {best_epoch} | Validation Macro-F1: {best_score:.4f}")


if __name__ == "__main__":
    main()
