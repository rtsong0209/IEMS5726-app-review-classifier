"""Compare the saved classifiers on the held-out review test split."""

import argparse
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import mkdtemp

import joblib
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import torch

from train_baseline import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR as BASELINE_DIR, ROOT, evaluate
from lstm_model import ReviewLSTM, encode_review, pad_reviews


MODEL_NAMES = {
    "tfidf_logistic_regression": "TF-IDF + Logistic Regression",
    "lstm": "LSTM",
}


@torch.inference_mode()
def predict_lstm(checkpoint: dict, reviews: list[str]) -> list[str]:
    metadata = checkpoint["validation"]
    labels = metadata["labels"]
    vocabulary = checkpoint["vocabulary"]
    model = ReviewLSTM(len(vocabulary), len(labels), **metadata["model_settings"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    predicted = []
    batch_size = metadata["batch_size"]
    for start in range(0, len(reviews), batch_size):
        sequences = [
            encode_review(review, vocabulary, metadata["max_tokens"])
            for review in reviews[start : start + batch_size]
        ]
        tokens, lengths = pad_reviews(sequences)
        indices = model(tokens, lengths).argmax(dim=1).tolist()
        predicted.extend(labels[index] for index in indices)
    return predicted


def plot_confusion_matrices(results: dict, labels: list[str], size: int, path: Path) -> None:
    figure = Figure(figsize=(12, 5.6), facecolor="white")
    figure.set_layout_engine("constrained", h_pad=0.10, w_pad=0.12)
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    label_ticks = range(len(labels))
    x_labels = [label.replace("_", "\n").capitalize() for label in labels]
    y_labels = [label.replace("_", " ").capitalize() for label in labels]
    for axis, (key, name) in zip(axes, MODEL_NAMES.items(), strict=True):
        result = results[key]
        counts = result["confusion_matrix"]
        shares = []
        for row in counts:
            total = sum(row)
            shares.append([count / total if total else 0.0 for count in row])

        image = axis.imshow(shares, vmin=0, vmax=1, cmap="Blues")
        axis.set_title(f"{name}\nMacro-F1 {result['macro_f1']:.3f}", loc="left", pad=12)
        axis.set_xticks(label_ticks, labels=x_labels)
        axis.set_yticks(label_ticks, labels=y_labels)
        axis.tick_params(length=0)
        for row, share_row in enumerate(shares):
            for column, share in enumerate(share_row):
                axis.text(
                    column,
                    row,
                    f"{counts[row][column]}\n{share:.0%}",
                    ha="center",
                    va="center",
                    color="white" if share >= 0.72 else "black",
                    fontsize=10,
                )

    axes[0].set_ylabel("True label")
    figure.supxlabel("Predicted label")
    figure.suptitle(f"Held-out test set · {size} reviews", fontsize=15, fontweight="bold")
    figure.colorbar(
        image,
        ax=axes,
        shrink=0.85,
        label="Share within true class",
        format=PercentFormatter(xmax=1),
    )
    figure.savefig(path, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-data", type=Path, default=DEFAULT_DATA_DIR / "test.csv")
    parser.add_argument("--baseline-model", type=Path, default=BASELINE_DIR / "model.joblib")
    parser.add_argument("--lstm-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "evaluation")
    args = parser.parse_args()
    torch.set_num_threads(2)

    test_bytes = args.test_data.read_bytes()
    reader = csv.DictReader(StringIO(test_bytes.decode("utf-8"), newline=""))
    if not {"review_id", "review", "label"}.issubset(reader.fieldnames or []):
        raise ValueError("The test CSV must contain review_id, review, and label columns.")
    rows = list(reader)
    if not rows:
        raise ValueError("The test CSV contains no reviews.")
    reviews = [row["review"] for row in rows]
    actual = [row["label"] for row in rows]

    baseline_bytes = args.baseline_model.read_bytes()
    lstm_bytes = args.lstm_model.read_bytes()
    baseline = joblib.load(BytesIO(baseline_bytes))
    checkpoint = torch.load(BytesIO(lstm_bytes), map_location="cpu", weights_only=True)
    labels = checkpoint["validation"]["labels"]
    if set(baseline.classes_) != set(labels):
        raise ValueError("The checkpoints must predict the same classes.")
    if set(actual).difference(labels):
        raise ValueError("The test split contains a label absent from the checkpoints.")

    baseline_predictions = baseline.predict(reviews).tolist()
    lstm_predictions = predict_lstm(checkpoint, reviews)
    results = {
        "tfidf_logistic_regression": evaluate(actual, baseline_predictions, labels),
        "lstm": evaluate(actual, lstm_predictions, labels),
    }
    metrics = {
        "split": "test",
        "test_rows": len(rows),
        "labels": labels,
        "lstm_epoch": checkpoint["validation"]["best_epoch"],
        "sha256": {
            "test_csv": hashlib.sha256(test_bytes).hexdigest(),
            "baseline_checkpoint": hashlib.sha256(baseline_bytes).hexdigest(),
            "lstm_checkpoint": hashlib.sha256(lstm_bytes).hexdigest(),
        },
        "models": results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=args.output_dir))
    plot_confusion_matrices(results, labels, len(rows), run_dir / "test_confusion_matrices.png")
    with (run_dir / "test_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("review_id", "true_label", "baseline_prediction", "lstm_prediction"))
        writer.writerows(
            zip(
                (row["review_id"] for row in rows),
                actual,
                baseline_predictions,
                lstm_predictions,
                strict=True,
            )
        )
    (run_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Test reviews: {len(rows)}")
    for key, name in MODEL_NAMES.items():
        result = results[key]
        print(f"{name}: accuracy={result['accuracy']:.4f}, macro_f1={result['macro_f1']:.4f}")
    print(f"Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
