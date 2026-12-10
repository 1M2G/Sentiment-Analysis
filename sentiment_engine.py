"""Pure-Python training and inference utilities for sentiment classification."""

from __future__ import annotations

import csv
import json
import html
import math
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "datasets" / "chat_dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.json"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
SUPPORTED_LABELS = ("Negative", "Neutral", "Positive")
_FORMAT_VERSION = 1

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
_TOKEN_RE = re.compile(r"(?u)\b\w+\b")
_CONTRACTION_RE = re.compile(r"\b(\w+)n't\b", flags=re.IGNORECASE)
_CONTRACTION_ROOTS = {"ca": "can", "sha": "shall", "wo": "will"}


def preprocess_text(text: Any) -> str:
    """Normalize social text while keeping negations and hashtag words."""
    if text is None:
        return ""
    normalized = unicodedata.normalize("NFKC", html.unescape(str(text)))
    normalized = _URL_RE.sub(" ", normalized)
    normalized = _MENTION_RE.sub(" ", normalized)
    normalized = _HASHTAG_RE.sub(r" \1 ", normalized)
    normalized = normalized.replace("’", "'")

    def expand_contraction(match: re.Match[str]) -> str:
        root = match.group(1).casefold()
        return f"{_CONTRACTION_ROOTS.get(root, root)} not"

    normalized = _CONTRACTION_RE.sub(expand_contraction, normalized)
    normalized = normalized.casefold()
    normalized = re.sub(r"[^\w\s!?]", " ", normalized, flags=re.UNICODE)
    return re.sub(r"\s+", " ", normalized).strip()


def _tokens(text: str) -> list[str]:
    words = _TOKEN_RE.findall(preprocess_text(text))
    return words + [f"{left} {right}" for left, right in zip(words, words[1:])]


def _normalize_label(label: str) -> str:
    normalized = label.strip().casefold()
    labels = {value.casefold(): value for value in SUPPORTED_LABELS}
    if normalized not in labels:
        raise ValueError(
            f"Unsupported sentiment label {label!r}; expected "
            f"{', '.join(SUPPORTED_LABELS)}."
        )
    return labels[normalized]


def load_labelled_data(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    text_column: str = "message",
    label_column: str = "sentiment",
) -> tuple[list[dict[str, str]], int]:
    """Load, validate, normalize, and deduplicate a labelled CSV."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Labelled dataset not found: {path}")

    with path.open(encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        if not reader.fieldnames:
            raise ValueError("The labelled dataset must include a header row.")
        missing_columns = {text_column, label_column}.difference(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"Dataset is missing required column(s): {', '.join(sorted(missing_columns))}. "
                f"Available columns: {', '.join(map(str, reader.fieldnames))}."
            )
        rows = list(reader)

    normalized_rows: list[dict[str, str]] = []
    for row in rows:
        text = (row.get(text_column) or "").strip()
        label = (row.get(label_column) or "").strip()
        if text and label:
            normalized_rows.append(
                {"text": text, "sentiment": _normalize_label(label)}
            )
    if not normalized_rows:
        raise ValueError("The labelled dataset has no non-empty text rows.")

    labels_by_text: dict[str, set[str]] = {}
    for row in normalized_rows:
        labels_by_text.setdefault(row["text"], set()).add(row["sentiment"])
    conflicts = [text for text, labels in labels_by_text.items() if len(labels) > 1]
    if conflicts:
        examples = ", ".join(repr(text) for text in conflicts[:3])
        raise ValueError(
            f"Found {len(conflicts)} message(s) with conflicting sentiment labels. "
            f"Examples: {examples}"
        )

    unique_rows = list(
        {row["text"]: row for row in reversed(normalized_rows)}.values()
    )
    counts = Counter(row["sentiment"] for row in unique_rows)
    if len(counts) < 2:
        raise ValueError("Training requires at least two distinct sentiment classes.")
    if min(counts.values()) < 2:
        raise ValueError("Every sentiment class needs at least two unique examples.")
    return unique_rows, len(rows) - len(unique_rows)


class TfidfEncoder:
    """Small, serializable TF-IDF encoder supporting word unigrams and bigrams."""

    def __init__(
        self, vocabulary: dict[str, int], inverse_document_frequency: list[float]
    ) -> None:
        self.vocabulary = vocabulary
        self.inverse_document_frequency = inverse_document_frequency

    @classmethod
    def fit(cls, texts: list[str], max_features: int = 20_000) -> TfidfEncoder:
        document_frequency: Counter[str] = Counter()
        corpus_frequency: Counter[str] = Counter()
        for text in texts:
            terms = _tokens(text)
            corpus_frequency.update(terms)
            document_frequency.update(set(terms))

        if not corpus_frequency:
            raise ValueError("No usable words remain after text preprocessing.")

        terms = sorted(corpus_frequency, key=lambda term: (-corpus_frequency[term], term))
        vocabulary = {
            term: index for index, term in enumerate(terms[:max_features])
        }
        document_count = len(texts)
        inverse_document_frequency = [
            math.log((1 + document_count) / (1 + document_frequency[term])) + 1
            for term, _ in sorted(vocabulary.items(), key=lambda item: item[1])
        ]
        return cls(vocabulary, inverse_document_frequency)

    def transform(self, text: str) -> dict[int, float]:
        term_counts = Counter(
            self.vocabulary[term]
            for term in _tokens(text)
            if term in self.vocabulary
        )
        weighted = {
            index: (1 + math.log(count)) * self.inverse_document_frequency[index]
            for index, count in term_counts.items()
        }
        norm = math.sqrt(sum(weight * weight for weight in weighted.values()))
        if norm:
            weighted = {index: weight / norm for index, weight in weighted.items()}
        return weighted


class SentimentModel:
    """TF-IDF and multinomial Naive Bayes model loaded from a JSON artifact."""

    def __init__(
        self,
        encoder: TfidfEncoder,
        classes: list[str],
        log_priors: list[float],
        log_likelihoods: list[list[float]],
    ) -> None:
        self.encoder = encoder
        self.classes = classes
        self.log_priors = log_priors
        self.log_likelihoods = log_likelihoods

    def _scores(self, text: str) -> list[float]:
        vector = self.encoder.transform(text)
        return [
            prior
            + sum(weights[index] * value for index, value in vector.items())
            for prior, weights in zip(self.log_priors, self.log_likelihoods)
        ]

    def predict(self, texts: list[str]) -> list[str]:
        return [
            self.classes[max(range(len(scores)), key=scores.__getitem__)]
            for scores in (self._scores(text) for text in texts)
        ]

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        probabilities = []
        for scores in (self._scores(text) for text in texts):
            maximum = max(scores)
            exponentials = [math.exp(score - maximum) for score in scores]
            total = sum(exponentials)
            probabilities.append([value / total for value in exponentials])
        return probabilities


def _fit_naive_bayes(
    vectors: list[dict[int, float]],
    labels: list[str],
    classes: list[str],
    vocabulary_size: int,
    alpha: float = 1.0,
) -> tuple[list[float], list[list[float]]]:
    class_counts = Counter(labels)
    feature_totals = [[0.0] * vocabulary_size for _ in classes]
    for vector, label in zip(vectors, labels):
        class_index = classes.index(label)
        for feature_index, value in vector.items():
            feature_totals[class_index][feature_index] += value

    log_priors = [
        math.log(class_counts[label] / len(labels)) for label in classes
    ]
    log_likelihoods = []
    for counts in feature_totals:
        denominator = sum(counts) + alpha * vocabulary_size
        log_likelihoods.append(
            [math.log((count + alpha) / denominator) for count in counts]
        )
    return log_priors, log_likelihoods


def _stratified_split(
    data: list[dict[str, str]], test_size: float, random_state: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    randomizer = random.Random(random_state)
    by_label: dict[str, list[dict[str, str]]] = {}
    for row in data:
        by_label.setdefault(row["sentiment"], []).append(row)

    train: list[dict[str, str]] = []
    test: list[dict[str, str]] = []
    for label in sorted(by_label):
        rows = by_label[label][:]
        randomizer.shuffle(rows)
        test_count = min(len(rows) - 1, max(1, round(len(rows) * test_size)))
        test.extend(rows[:test_count])
        train.extend(rows[test_count:])
    randomizer.shuffle(train)
    randomizer.shuffle(test)
    return train, test


def _evaluate(
    expected: list[str], predicted: list[str], labels: list[str]
) -> dict[str, Any]:
    confusion = [[0 for _ in labels] for _ in labels]
    per_class: dict[str, dict[str, float | int]] = {}
    f1_scores = []
    for actual, guess in zip(expected, predicted):
        confusion[labels.index(actual)][labels.index(guess)] += 1

    for index, label in enumerate(labels):
        true_positive = confusion[index][index]
        false_positive = sum(row[index] for row in confusion) - true_positive
        false_negative = sum(confusion[index]) - true_positive
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        support = sum(confusion[index])
        f1_scores.append(f1)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": support,
        }

    correct = sum(confusion[index][index] for index in range(len(labels)))
    macro_f1 = sum(f1_scores) / len(f1_scores)
    per_class["macro avg"] = {
        "precision": sum(item["precision"] for item in per_class.values())
        / len(labels),
        "recall": sum(item["recall"] for item in per_class.values()) / len(labels),
        "f1-score": macro_f1,
        "support": len(expected),
    }
    per_class["accuracy"] = correct / len(expected) if expected else 0.0
    return {
        "accuracy": correct / len(expected) if expected else 0.0,
        "precision_macro": per_class["macro avg"]["precision"],
        "recall_macro": per_class["macro avg"]["recall"],
        "f1_macro": macro_f1,
        "classification_report": per_class,
        "confusion_matrix": confusion,
    }


def train_model(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate the classifier on a stratified holdout and save its full-data fit."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    data, rows_removed = load_labelled_data(dataset_path)
    train_rows, test_rows = _stratified_split(data, test_size, random_state)
    classes = sorted({row["sentiment"] for row in data})
    encoder = TfidfEncoder.fit([row["text"] for row in train_rows])
    train_vectors = [encoder.transform(row["text"]) for row in train_rows]
    train_labels = [row["sentiment"] for row in train_rows]
    priors, likelihoods = _fit_naive_bayes(
        train_vectors, train_labels, classes, len(encoder.vocabulary)
    )
    holdout_model = SentimentModel(encoder, classes, priors, likelihoods)
    expected = [row["sentiment"] for row in test_rows]
    predicted = holdout_model.predict([row["text"] for row in test_rows])
    score = _evaluate(expected, predicted, classes)
    score["model"] = "Multinomial Naive Bayes"

    full_encoder = TfidfEncoder.fit([row["text"] for row in data])
    full_vectors = [full_encoder.transform(row["text"]) for row in data]
    full_labels = [row["sentiment"] for row in data]
    full_priors, full_likelihoods = _fit_naive_bayes(
        full_vectors, full_labels, classes, len(full_encoder.vocabulary)
    )

    model_output = Path(model_path)
    metrics_output = Path(metrics_path)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    model_artifact = {
        "format_version": _FORMAT_VERSION,
        "classes": classes,
        "vocabulary": full_encoder.vocabulary,
        "inverse_document_frequency": full_encoder.inverse_document_frequency,
        "log_priors": full_priors,
        "log_likelihoods": full_likelihoods,
    }
    metrics = {
        "dataset": Path(dataset_path).name,
        "rows_used": len(data),
        "rows_removed": rows_removed,
        "class_distribution": {
            label: sum(row["sentiment"] == label for row in data)
            for label in classes
        },
        "encoding": "TF-IDF word unigrams and bigrams; max_features=20000",
        "holdout": {
            "test_size": test_size,
            "random_state": random_state,
            "rows": len(test_rows),
        },
        "evaluation_metric": "macro F1",
        "model": score["model"],
        "models": [score],
    }
    model_output.write_text(
        json.dumps(model_artifact, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    metrics_output.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> SentimentModel:
    """Load a trained JSON model, raising useful errors when unavailable."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `py train.py` first."
        )
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if artifact.get("format_version") != _FORMAT_VERSION:
            raise ValueError("Unsupported model artifact format version.")
        encoder = TfidfEncoder(
            artifact["vocabulary"], artifact["inverse_document_frequency"]
        )
        model = SentimentModel(
            encoder,
            artifact["classes"],
            artifact["log_priors"],
            artifact["log_likelihoods"],
        )
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid sentiment model artifact at {path}: {error}") from error
    if not model.classes or not model.encoder.vocabulary:
        raise ValueError(f"Invalid sentiment model artifact at {path}: model is empty.")
    return model


def predict_texts(
    model: SentimentModel, texts: list[str]
) -> list[dict[str, str | float]]:
    """Predict sentiment and posterior confidence for a batch of texts."""
    if not texts:
        raise ValueError("Provide at least one non-empty text to classify.")
    cleaned = [str(text).strip() for text in texts]
    if any(not text for text in cleaned):
        raise ValueError("Text inputs cannot be empty.")

    predictions = model.predict(cleaned)
    probabilities = model.predict_proba(cleaned)
    return [
        {
            "text": text,
            "sentiment": sentiment,
            "confidence": max(probability),
        }
        for text, sentiment, probability in zip(cleaned, predictions, probabilities)
    ]
