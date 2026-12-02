"""Training, evaluation, and inference helpers."""

from pathlib import Path
from typing import Dict, Iterable, Tuple

import csv
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from sms_spam.preprocessing import tokenize_and_stem

_LABELS = {"ham": "ham", "0": "ham", "spam": "spam", "1": "spam"}
_CLASSES = ("ham", "spam")


def _build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=tokenize_and_stem,
                    token_pattern=None,
                    lowercase=False,
                    ngram_range=(1, 2),
                ),
            ),
            ("classifier", MultinomialNB()),
        ]
    )


def load_dataset(csv_path: Path) -> Tuple[list, list]:
    """Read and validate a CSV containing `label` and `text` columns."""
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            columns = set(reader.fieldnames or [])
            missing_columns = {"label", "text"} - columns
            if missing_columns:
                raise ValueError(
                    "Training CSV is missing required column(s): "
                    + ", ".join(sorted(missing_columns))
                )
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ValueError(f"Unable to read training CSV '{csv_path}': {exc}") from exc

    if not rows:
        raise ValueError("Training CSV contains no rows.")

    texts = []
    labels = []
    for row_number, row in enumerate(rows, start=2):
        raw_label = row.get("label")
        raw_text = row.get("text")
        label = (raw_label or "").strip().lower()
        text = (raw_text or "").strip()
        if label not in _LABELS:
            raise ValueError(
                f"Unsupported label on CSV row {row_number}: {raw_label!r}. "
                "Use ham/spam or 0/1."
            )
        if not text:
            raise ValueError(f"SMS text is empty on CSV row {row_number}.")
        labels.append(_LABELS[label])
        texts.append(text)

    if set(labels) != set(_CLASSES):
        raise ValueError("Training data must contain both ham and spam examples.")
    if min(labels.count(label) for label in _CLASSES) < 2:
        raise ValueError("Training data needs at least two examples of each class.")
    return texts, labels


def train_model(csv_path: Path, model_path: Path) -> Dict[str, object]:
    """Evaluate on a holdout when feasible, then save a full-data fitted model."""
    texts, labels = load_dataset(csv_path)
    test_count = max(2, round(len(texts) * 0.2))
    can_split = len(texts) >= 10 and min(labels.count(label) for label in _CLASSES) >= 2
    if can_split and len(texts) - test_count >= 2:
        x_train, x_test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=test_count,
            random_state=42,
            stratify=labels,
        )
        evaluation_model = _build_pipeline()
        evaluation_model.fit(x_train, y_train)
        predictions = evaluation_model.predict(x_test)
        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "report": classification_report(
                y_test, predictions, labels=list(_CLASSES), zero_division=0
            ),
        }
    else:
        metrics = {"accuracy": None, "report": "Not enough data for a holdout."}

    model = _build_pipeline()
    model.fit(texts, labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return metrics


def load_model(model_path: Path) -> Pipeline:
    """Load a previously trained local model."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = joblib.load(model_path)
    if not isinstance(model, Pipeline) or "classifier" not in model.named_steps:
        raise ValueError(f"File does not contain a compatible SMS model: {model_path}")
    return model


def classify(model: Pipeline, texts: Iterable[str]) -> list:
    """Return advisory label and class probability for each message."""
    results = []
    for text in texts:
        probabilities = model.predict_proba([text])[0]
        class_index = int(probabilities.argmax())
        label = str(model.classes_[class_index])
        results.append(
            {
                "label": label,
                "confidence": float(probabilities[class_index]),
                "advisory": "Likely spam" if label == "spam" else "Likely legitimate",
            }
        )
    return results
