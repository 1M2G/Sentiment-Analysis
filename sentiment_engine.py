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
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "datasets" / "chat_dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.json"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
SUPPORTED_LABELS = ("Negative", "Neutral", "Positive")
_FORMAT_VERSION = 2

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
_TOKEN_RE = re.compile(r"(?u)\b\w+\b")
_CONTRACTION_RE = re.compile(r"\b(\w+)n't\b", flags=re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+")
_CONTRACTION_ROOTS = {"ca": "can", "sha": "shall", "wo": "will"}
_TOPIC_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "was", "were",
    "with",
}
_TOPIC_CATEGORY_TERMS = {
    "science": {
        "science", "scientific", "research", "researcher", "researchers",
        "experiment", "experiments", "physics", "biology", "chemistry",
        "astronomy", "astronomers", "scientist", "scientists",
    },
    "technology": {
        "technology", "tech", "software", "device", "digital", "internet",
        "computer", "smartphone", "app", "robot", "robotics",
    },
    "art culture": {
        "art", "culture", "music", "film", "movie", "painting", "artist",
        "design", "creative", "literature", "book",
    },
    "soccer": {
        "soccer", "football", "goal", "match", "striker", "goalkeeper",
        "fifa", "team", "player",
    },
    "entertainment": {
        "entertainment", "celebrity", "concert", "cinema", "series", "actor",
        "show", "music", "movie",
    },
    "gaming": {
        "gaming", "game", "videogame", "gameplay", "console", "gamer",
        "xbox", "playstation", "nintendo",
    },
    "business": {
        "business", "company", "market", "stock", "startup", "finance",
        "economy", "revenue", "profit",
    },
    "politics": {
        "politics", "government", "election", "president", "parliament",
        "policy", "politician",
    },
    "health": {
        "health", "medical", "healthcare", "doctor", "disease", "hospital",
        "wellness", "medicine",
    },
    "climate": {
        "climate", "weather", "emissions", "carbon", "warming", "environment",
        "renewable", "pollution",
    },
    "education": {
        "education", "school", "university", "student", "teacher", "learning",
        "classroom",
    },
    "world news": {
        "world", "international", "global", "conflict", "country", "nation",
    },
}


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
    topic_column: str = "topic",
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
        has_topic_column = topic_column in reader.fieldnames
        rows = list(reader)

    normalized_rows: list[dict[str, str]] = []
    for row in rows:
        text = (row.get(text_column) or "").strip()
        label = (row.get(label_column) or "").strip()
        if text and label:
            topic = (row.get(topic_column) or "").strip() if has_topic_column else ""
            normalized_rows.append(
                {
                    "text": text,
                    "sentiment": _normalize_label(label),
                    "topic": topic,
                }
            )
    if not normalized_rows:
        raise ValueError("The labelled dataset has no non-empty text rows.")

    topic_values = [row["topic"] for row in normalized_rows]
    if any(topic_values) and not all(topic_values):
        raise ValueError(
            f"Column '{topic_column}' must have a topic for every labelled row, "
            "or be omitted entirely."
        )

    labels_by_text: dict[tuple[str, str], set[str]] = {}
    for row in normalized_rows:
        key = (row["topic"].casefold(), row["text"])
        labels_by_text.setdefault(key, set()).add(row["sentiment"])
    conflicts = [key for key, labels in labels_by_text.items() if len(labels) > 1]
    if conflicts:
        examples = ", ".join(repr(text) for _, text in conflicts[:3])
        raise ValueError(
            f"Found {len(conflicts)} message/topic pair(s) with conflicting sentiment labels. "
            f"Examples: {examples}"
        )

    unique_rows = list({
        (row["topic"].casefold(), row["text"]): row
        for row in reversed(normalized_rows)
    }.values())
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
    """TF-IDF sentiment model supporting the persisted candidate model formats."""

    def __init__(
        self,
        encoder: TfidfEncoder,
        classes: list[str],
        model_name: str,
        parameters: dict[str, Any],
        topic_supervised: bool = False,
    ) -> None:
        self.encoder = encoder
        self.classes = classes
        self.model_name = model_name
        self.parameters = parameters
        self.topic_supervised = topic_supervised

    def _tree_probabilities(
        self, tree: dict[str, Any], vector: dict[int, float]
    ) -> list[float]:
        node = tree
        while node["feature"] is not None:
            branch = "present" if node["feature"] in vector else "absent"
            node = node[branch]
        counts = node["counts"]
        total = sum(counts) + len(self.classes)
        return [(count + 1) / total for count in counts]

    def _scores(self, text: str) -> list[float]:
        vector = self.encoder.transform(text)
        if self.model_name == "Random Forest":
            forest = [
                self._tree_probabilities(tree, vector)
                for tree in self.parameters["trees"]
            ]
            return [
                sum(tree[index] for tree in forest) / len(forest)
                for index in range(len(self.classes))
            ]

        weights = self.parameters["weights"]
        scores = [
            bias
            + sum(weights[class_index].get(str(feature), 0.0) * value
                  for feature, value in vector.items())
            for class_index, bias in enumerate(self.parameters["bias"])
        ]
        if self.parameters.get("score_mode") == "negative_linear":
            scores = [-score for score in scores]
        return scores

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
) -> dict[str, Any]:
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
    complement_weights = []
    for class_index, counts in enumerate(feature_totals):
        denominator = sum(counts) + alpha * vocabulary_size
        log_likelihoods.append({
            str(index): math.log((count + alpha) / denominator)
            for index, count in enumerate(counts)
        })

        other_counts = [
            sum(feature_totals[other][index] for other in range(len(classes))
                if other != class_index)
            for index in range(vocabulary_size)
        ]
        complement_total = sum(other_counts) + alpha * vocabulary_size
        complement_weights.append({
            str(index): math.log((count + alpha) / complement_total)
            for index, count in enumerate(other_counts)
        })

    return {
        "Multinomial Naive Bayes": {
            "weights": log_likelihoods,
            "bias": log_priors,
            "score_mode": "linear",
        },
        "Complement Naive Bayes": {
            "weights": complement_weights,
            "bias": [0.0] * len(classes),
            "score_mode": "negative_linear",
        },
    }


def _fit_linear_model(
    vectors: list[dict[int, float]],
    labels: list[str],
    classes: list[str],
    vocabulary_size: int,
    model_name: str,
    random_state: int,
) -> dict[str, Any]:
    """Fit sparse multiclass SGD/logistic or one-vs-rest hinge classifiers."""
    weights = [[0.0] * vocabulary_size for _ in classes]
    biases = [0.0] * len(classes)
    class_counts = Counter(labels)
    class_scale = {
        label: len(labels) / (len(classes) * count)
        for label, count in class_counts.items()
    }
    randomizer = random.Random(random_state)
    examples = list(zip(vectors, labels))
    epochs = 90 if model_name == "Logistic Regression" else 60
    regularization = 0.0004 if model_name != "SGD Classifier" else 0.001

    for epoch in range(epochs):
        randomizer.shuffle(examples)
        learning_rate = 0.18 / math.sqrt(epoch + 1)
        for vector, label in examples:
            correct = classes.index(label)
            scores = [
                biases[class_index]
                + sum(weights[class_index][index] * value
                      for index, value in vector.items())
                for class_index in range(len(classes))
            ]
            if model_name == "Linear SVM":
                other = max(
                    (index for index in range(len(classes)) if index != correct),
                    key=scores.__getitem__,
                )
                violation = max(0.0, 1.0 + scores[other] - scores[correct])
                if violation:
                    norm_squared = 1.0 + sum(value * value for value in vector.values())
                    step = min(1.0, violation / (2 * norm_squared))
                    step = min(1.0, step * class_scale[label])
                    for feature_index, value in vector.items():
                        weights[correct][feature_index] += step * value
                        weights[other][feature_index] -= step * value
                    biases[correct] += step
                    biases[other] -= step
                continue
            else:
                maximum = max(scores)
                exponentials = [math.exp(score - maximum) for score in scores]
                total = sum(exponentials)
                gradients = [
                    exponentials[index] / total - (index == correct)
                    for index in range(len(classes))
                ]

            for class_index, gradient in enumerate(gradients):
                gradient *= class_scale[label]
                biases[class_index] -= learning_rate * gradient
                for feature_index, value in vector.items():
                    weights[class_index][feature_index] *= (
                        1 - learning_rate * regularization
                    )
                    weights[class_index][feature_index] -= (
                        learning_rate * gradient * value
                    )

    return {
        "weights": [
            {str(index): value for index, value in enumerate(class_weights) if value}
            for class_weights in weights
        ],
        "bias": biases,
        "score_mode": "linear",
    }


def _gini(counts: list[int]) -> float:
    total = sum(counts)
    if not total:
        return 0.0
    return 1 - sum((count / total) ** 2 for count in counts)


def _fit_random_forest(
    vectors: list[dict[int, float]],
    labels: list[str],
    classes: list[str],
    random_state: int,
    tree_count: int = 32,
    max_depth: int = 8,
) -> dict[str, Any]:
    """Fit a bagged forest of randomized binary word-presence decision trees."""
    randomizer = random.Random(random_state)
    trees: list[dict[str, Any]] = []
    for _ in range(tree_count):
        sample = [
            randomizer.randrange(len(labels)) for _ in range(len(labels))
        ]

        def grow(indices: list[int], depth: int) -> dict[str, Any]:
            counts = [
                sum(labels[index] == label for index in indices)
                for label in classes
            ]
            node: dict[str, Any] = {"feature": None, "counts": counts}
            if depth >= max_depth or len(indices) < 6 or sum(count > 0 for count in counts) < 2:
                return node

            active_features = set().union(
                *(vectors[index].keys() for index in indices)
            )
            feature_limit = min(32, max(4, int(math.sqrt(len(active_features)))))
            features = randomizer.sample(
                sorted(active_features),
                min(feature_limit, len(active_features)),
            )
            parent_impurity = _gini(counts)
            best_gain = 0.0
            best_feature = None
            best_absent: list[int] = []
            best_present: list[int] = []
            for feature in features:
                absent = [index for index in indices if feature not in vectors[index]]
                present = [index for index in indices if feature in vectors[index]]
                if min(len(absent), len(present)) < 2:
                    continue
                absent_counts = [
                    sum(labels[index] == label for index in absent)
                    for label in classes
                ]
                present_counts = [
                    sum(labels[index] == label for index in present)
                    for label in classes
                ]
                gain = parent_impurity - (
                    len(absent) * _gini(absent_counts)
                    + len(present) * _gini(present_counts)
                ) / len(indices)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_absent = absent
                    best_present = present
            if best_feature is None:
                return node
            node["feature"] = best_feature
            node["absent"] = grow(best_absent, depth + 1)
            node["present"] = grow(best_present, depth + 1)
            return node

        trees.append(grow(sample, 0))
    return {"trees": trees}


def _row_text(row: dict[str, str], topic_supervised: bool) -> str:
    if topic_supervised:
        return f"topic {row['topic']} comment {row['text']}"
    return row["text"]


def _fit_candidate(
    name: str,
    vectors: list[dict[int, float]],
    labels: list[str],
    classes: list[str],
    vocabulary_size: int,
    random_state: int,
) -> dict[str, Any]:
    if name in {"Multinomial Naive Bayes", "Complement Naive Bayes"}:
        return _fit_naive_bayes(vectors, labels, classes, vocabulary_size)[name]
    if name in {"Logistic Regression", "Linear SVM", "SGD Classifier"}:
        return _fit_linear_model(
            vectors, labels, classes, vocabulary_size, name, random_state
        )
    if name == "Random Forest":
        return _fit_random_forest(vectors, labels, classes, random_state)
    raise ValueError(f"Unknown sentiment model candidate: {name}")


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
    text_column: str = "message",
    label_column: str = "sentiment",
    topic_column: str = "topic",
) -> dict[str, Any]:
    """Compare lightweight classifiers and save the best holdout performer."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    data, rows_removed = load_labelled_data(
        dataset_path, text_column, label_column, topic_column
    )
    topic_supervised = all(row["topic"] for row in data)
    train_rows, test_rows = _stratified_split(data, test_size, random_state)
    classes = sorted({row["sentiment"] for row in data})
    encoder = TfidfEncoder.fit(
        [_row_text(row, topic_supervised) for row in train_rows]
    )
    train_vectors = [
        encoder.transform(_row_text(row, topic_supervised)) for row in train_rows
    ]
    train_labels = [row["sentiment"] for row in train_rows]
    test_texts = [_row_text(row, topic_supervised) for row in test_rows]
    test_vectors = [encoder.transform(text) for text in test_texts]
    expected = [row["sentiment"] for row in test_rows]
    candidates = [
        "Multinomial Naive Bayes",
        "Complement Naive Bayes",
        "Logistic Regression",
        "Linear SVM",
        "SGD Classifier",
        "Random Forest",
    ]
    scores = []
    best_name = ""
    best_score = -1.0
    for name in candidates:
        parameters = _fit_candidate(
            name, train_vectors, train_labels, classes,
            len(encoder.vocabulary), random_state,
        )
        holdout_model = SentimentModel(encoder, classes, name, parameters)
        predicted = holdout_model.predict(test_texts)
        score = _evaluate(expected, predicted, classes)
        score["model"] = name
        scores.append(score)
        if score["f1_macro"] > best_score:
            best_name = name
            best_score = score["f1_macro"]

    full_texts = [_row_text(row, topic_supervised) for row in data]
    full_encoder = TfidfEncoder.fit(full_texts)
    full_vectors = [full_encoder.transform(text) for text in full_texts]
    full_labels = [row["sentiment"] for row in data]
    full_parameters = _fit_candidate(
        best_name, full_vectors, full_labels, classes,
        len(full_encoder.vocabulary), random_state,
    )

    model_output = Path(model_path)
    metrics_output = Path(metrics_path)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    model_artifact = {
        "format_version": _FORMAT_VERSION,
        "classes": classes,
        "model_name": best_name,
        "parameters": full_parameters,
        "topic_supervised": topic_supervised,
        "vocabulary": full_encoder.vocabulary,
        "inverse_document_frequency": full_encoder.inverse_document_frequency,
    }
    neural_status = (
        "Not evaluated: PyTorch and Transformers are not installed; the available "
        "labelled dataset is too small to train a reliable neural classifier."
    )
    metrics = {
        "dataset": Path(dataset_path).name,
        "rows_used": len(data),
        "rows_removed": rows_removed,
        "topic_column": topic_column if topic_supervised else None,
        "topic_supervision": topic_supervised,
        "topic_supervision_note": (
            "The classifier was trained with labelled topic/comment pairs."
            if topic_supervised
            else "No topic column was supplied; the classifier predicts general comment "
            "tone and cannot learn topic-specific polarity."
        ),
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
        "selection_rule": "Highest stratified holdout macro F1; ties use listed order.",
        "model": best_name,
        "models": scores,
        "not_evaluated": {
            "LSTM": neural_status,
            "DistilBERT": neural_status,
            "BERT": neural_status,
            "Sentence Transformer": neural_status,
        },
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
            artifact["model_name"],
            artifact["parameters"],
            artifact.get("topic_supervised", False),
        )
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid sentiment model artifact at {path}: {error}") from error
    if not model.classes or not model.encoder.vocabulary:
        raise ValueError(f"Invalid sentiment model artifact at {path}: model is empty.")
    return model


def predict_texts(
    model: SentimentModel,
    texts: list[str],
    topic: str | None = None,
    topics: list[str | None] | None = None,
) -> list[dict[str, str | float | None]]:
    """Return overall tone and only claim target sentiment when context supports it."""
    if not texts:
        raise ValueError("Provide at least one non-empty text to classify.")
    cleaned = [str(text).strip() for text in texts]
    if any(not text for text in cleaned):
        raise ValueError("Text inputs cannot be empty.")
    if topics is not None and len(topics) != len(cleaned):
        raise ValueError("Per-message topics must have the same number of entries as texts.")

    message_topics = [
        (str(topics[index]).strip() if topics and topics[index] else "")
        or (topic or "").strip()
        for index in range(len(cleaned))
    ]

    predictions = model.predict(cleaned)
    probabilities = model.predict_proba(cleaned)
    results = []
    for text, sentiment, probability, message_topic in zip(
        cleaned, predictions, probabilities, message_topics
    ):
        result: dict[str, str | float | None] = {
            "text": text,
            "sentiment": sentiment,
            "confidence": max(probability),
            "topic": message_topic or None,
            "topic_sentiment": None,
            "topic_confidence": None,
            "topic_evidence": None,
        }
        if not message_topic:
            result["topic_status"] = "No topic supplied; showing overall comment tone."
        elif model.topic_supervised:
            contextual_text = f"topic {message_topic} comment {text}"
            topic_scores = model.predict_proba([contextual_text])[0]
            topic_prediction = model.predict([contextual_text])[0]
            result.update({
                "topic_sentiment": topic_prediction,
                "topic_confidence": max(topic_scores),
                "topic_evidence": text,
                "topic_status": "Topic-conditioned model trained on labelled topic/comment pairs.",
            })
        else:
            evidence = _topic_context(text, message_topic)
            if evidence:
                topic_scores = model.predict_proba([evidence])[0]
                result.update({
                    "topic_sentiment": model.predict([evidence])[0],
                    "topic_confidence": max(topic_scores),
                    "topic_evidence": evidence,
                    "topic_status": (
                        "Topic mentioned in the comment. The model was not trained on "
                        "topic labels; this is a topic-matched text estimate."
                    ),
                })
            else:
                result["topic_status"] = (
                    "Topic not mentioned in the comment; topic-specific sentiment "
                    "cannot be determined from this text."
                )
        results.append(result)
    return results


@lru_cache(maxsize=256)
def _topic_terms(topic: str) -> frozenset[str]:
    normalized_topic = " ".join(_TOKEN_RE.findall(preprocess_text(topic)))
    category_terms = _TOPIC_CATEGORY_TERMS.get(normalized_topic, set())
    tokens = set(_TOKEN_RE.findall(preprocess_text(topic))) | category_terms
    return frozenset(
        token
        for token in tokens
        if token not in _TOPIC_STOP_WORDS
    )


def _topic_context(text: str, topic: str) -> str:
    """Keep sentences mentioning topic words; never infer a topic absent from text."""
    terms = _topic_terms(topic)
    if not terms:
        return ""
    sentences = _SENTENCE_RE.split(text)
    matches = [
        sentence.strip()
        for sentence in sentences
        if terms.intersection(_TOKEN_RE.findall(preprocess_text(sentence)))
    ]
    return " ".join(matches)
