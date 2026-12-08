"""Serve the app review classifier with selectable baseline and LSTM models."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import csv
from io import StringIO
import os
from pathlib import Path
import unicodedata

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
import joblib
from pydantic import BaseModel, Field

from application.lstm_classifier import LSTMClassifier


APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DEFAULT_BASELINE_MODEL = ROOT / "artifacts" / "baseline" / "model.joblib"
DEFAULT_LSTM_MODEL = ROOT / "artifacts" / "lstm" / "selected" / "model.pt"
MAX_REVIEW_LENGTH = 10_000
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 5_000
REVIEW_LABELS = {"bug_report", "feature_request", "user_experience", "rating"}
MODEL_NAMES = {"baseline": "TF-IDF + Logistic Regression", "lstm": "LSTM"}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    models = {}
    baseline_path = Path(os.environ.get("REVIEW_CLASSIFIER_MODEL", DEFAULT_BASELINE_MODEL))
    lstm_path = Path(os.environ.get("REVIEW_CLASSIFIER_LSTM_MODEL", DEFAULT_LSTM_MODEL))

    if baseline_path.is_file():
        baseline = joblib.load(baseline_path)
        if set(getattr(baseline, "classes_", ())) != REVIEW_LABELS:
            raise RuntimeError("The baseline checkpoint must predict the four project labels.")
        models["baseline"] = baseline

    if lstm_path.is_file():
        try:
            lstm = LSTMClassifier(lstm_path)
            if set(lstm.classes_) != REVIEW_LABELS:
                raise RuntimeError("The LSTM checkpoint must predict the four project labels.")
            models["lstm"] = lstm
        except Exception as error:
            raise RuntimeError(f"Could not load LSTM checkpoint at {lstm_path}: {error}") from error

    if not models:
        raise RuntimeError(
            "No model checkpoint found. Train or download the baseline model, then set "
            "REVIEW_CLASSIFIER_MODEL if it is stored outside artifacts/baseline/."
        )
    app.state.models = models
    yield


app = FastAPI(title="App Review Classifier", lifespan=lifespan)


class ReviewInput(BaseModel):
    review: str = Field(min_length=1, max_length=MAX_REVIEW_LENGTH)
    model: str = Field(default="baseline", pattern="^(baseline|lstm)$")


class ClassifiedRow(BaseModel):
    row: int
    review: str
    label: str | None = None


def normalize_review(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def get_model(request: Request, model_name: str):
    models = request.app.state.models
    if model_name not in models:
        available = ", ".join(models)
        raise HTTPException(
            status_code=503,
            detail=f"{MODEL_NAMES.get(model_name, model_name)} is not configured. Available models: {available}.",
        )
    return models[model_name]


def read_csv_rows(raw: bytes) -> list[ClassifiedRow]:
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(413, "Choose a CSV file of 5 MB or less.")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HTTPException(422, "Save the CSV file with UTF-8 encoding and try again.") from error

    rows = []
    try:
        reader = csv.DictReader(StringIO(content, newline=""), strict=True)
        if (reader.fieldnames or []).count("review") != 1:
            raise HTTPException(422, 'The CSV must have one column named "review".')
        for index, row in enumerate(reader, start=1):
            if index > MAX_CSV_ROWS:
                raise HTTPException(413, "Split the CSV into batches of up to 5,000 reviews.")
            if None in row or any(value is None for value in row.values()):
                raise HTTPException(422, f"Check the number of fields in review row {index}.")
            review = normalize_review(row["review"])
            if len(review) > MAX_REVIEW_LENGTH:
                raise HTTPException(422, f"Review row {index} exceeds 10,000 characters.")
            rows.append(ClassifiedRow(row=index, review=review))
    except csv.Error as error:
        raise HTTPException(422, "The CSV could not be read. Check the delimiters and quotes.") from error

    if not rows:
        raise HTTPException(422, "Add at least one review row below the CSV header.")
    return rows


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(APP_DIR / "index.html")


@app.get("/api/models")
def list_models(request: Request) -> dict:
    models = request.app.state.models
    return {
        "models": [
            {"id": key, "name": MODEL_NAMES[key], "default": key == "baseline"}
            for key in ("baseline", "lstm") if key in models
        ],
        "default": "baseline" if "baseline" in models else next(iter(models)),
    }


@app.post("/api/predict")
def predict(data: ReviewInput, request: Request) -> dict[str, str]:
    review = normalize_review(data.review)
    if not review:
        raise HTTPException(422, "Enter a review to classify.")
    if len(review) > MAX_REVIEW_LENGTH:
        raise HTTPException(422, "Keep the review within 10,000 characters.")
    classifier = get_model(request, data.model)
    label = classifier.predict([review])[0]
    return {"label": str(label), "model": data.model}


@app.post("/api/predict-batch")
def predict_batch(
    file: UploadFile,
    request: Request,
    model: str = "baseline",
) -> list[ClassifiedRow]:
    if model not in {"baseline", "lstm"}:
        raise HTTPException(422, "Choose baseline or lstm as the model.")
    classifier = get_model(request, model)
    rows = read_csv_rows(file.file.read(MAX_CSV_BYTES + 1))
    non_empty = [row for row in rows if row.review]
    if non_empty:
        labels = classifier.predict([row.review for row in non_empty])
        for row, label in zip(non_empty, labels, strict=True):
            row.label = str(label)
    return rows
