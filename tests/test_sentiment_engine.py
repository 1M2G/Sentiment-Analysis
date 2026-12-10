import csv
import tempfile
import unittest
from pathlib import Path

from app import extract_csv_rows, extract_csv_texts
from sentiment_engine import (
    load_labelled_data,
    load_model,
    predict_texts,
    preprocess_text,
    train_model,
)


class SentimentEngineTests(unittest.TestCase):
    def test_preprocessing_keeps_negation_and_hashtag_words(self):
        text = preprocess_text("I wouldn't recommend #BadService https://example.com")

        self.assertIn("not recommend", text)
        self.assertIn("badservice", text)
        self.assertNotIn("https", text)

    def test_csv_loader_detects_message_column_and_keeps_quoted_commas(self):
        texts, column = extract_csv_texts(
            'id,message\n1,"I love this, really!"\n2,"The service was poor."\n'
        )

        self.assertEqual(column, "message")
        self.assertEqual(texts, ["I love this, really!", "The service was poor."])

    def test_csv_loader_reads_row_topics(self):
        rows, text_column, topic_column = extract_csv_rows(
            'message,topic\n"The screen is beautiful",phone\n"The battery is poor",battery\n'
        )

        self.assertEqual(text_column, "message")
        self.assertEqual(topic_column, "topic")
        self.assertEqual([row["topic"] for row in rows], ["phone", "battery"])

    def test_training_saves_a_reusable_model_and_scores_batch(self):
        examples = [
            ("I love this excellent and wonderful experience", "positive"),
            ("This is great and I feel very happy", "positive"),
            ("Amazing quality and fantastic service", "positive"),
            ("I hate this awful and terrible experience", "negative"),
            ("This is bad and I feel very upset", "negative"),
            ("Horrible quality and dreadful service", "negative"),
            ("The meeting starts at three this afternoon", "neutral"),
            ("The package arrived on Tuesday morning", "neutral"),
            ("I read the report and saved the document", "neutral"),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset_path = root / "training.csv"
            with dataset_path.open("w", encoding="utf-8", newline="") as dataset_file:
                writer = csv.writer(dataset_file)
                writer.writerow(["message", "sentiment"])
                writer.writerows(examples)
            model_path = root / "model.json"
            metrics_path = root / "metrics.json"

            metrics = train_model(
                dataset_path=dataset_path,
                model_path=model_path,
                metrics_path=metrics_path,
                test_size=0.33,
                random_state=7,
            )

            model = load_model(model_path)
            results = predict_texts(
                model,
                [
                    "Amazing quality and fantastic service",
                    "The package arrived on Tuesday morning",
                ],
            )
            self.assertTrue(model_path.is_file())
            self.assertTrue(metrics_path.is_file())
            self.assertEqual(metrics["rows_used"], len(examples))
            self.assertEqual(len(metrics["models"]), 6)
            self.assertEqual(len(results), 2)
            self.assertEqual(
                {row["sentiment"] for row in results}, {"Neutral", "Positive"}
            )
            self.assertTrue(
                all(0 <= row["confidence"] <= 1 for row in results)
            )
            self.assertIn(
                metrics["model"],
                {score["model"] for score in metrics["models"]},
            )
            self.assertEqual(
                metrics["model"],
                max(metrics["models"], key=lambda score: score["f1_macro"])["model"],
            )
            self.assertFalse(metrics["topic_supervision"])

    def test_topic_prediction_only_scores_text_that_mentions_target(self):
        examples = [
            ("The phone is excellent and fast", "positive"),
            ("The phone works great and reliably", "positive"),
            ("The phone is terrible and slow", "negative"),
            ("The phone broke and feels awful", "negative"),
            ("The phone arrived on Tuesday", "neutral"),
            ("The phone is available today", "neutral"),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset_path = root / "training.csv"
            with dataset_path.open("w", encoding="utf-8", newline="") as dataset_file:
                writer = csv.writer(dataset_file)
                writer.writerow(["message", "sentiment"])
                writer.writerows(examples)
            model_path = root / "model.json"

            train_model(
                dataset_path=dataset_path,
                model_path=model_path,
                metrics_path=root / "metrics.json",
                random_state=7,
            )
            model = load_model(model_path)
            results = predict_texts(
                model,
                [
                    "The phone feels excellent. The delivery was awful.",
                    "The service was excellent.",
                ],
                topic="phone",
            )

            self.assertEqual(results[0]["topic_evidence"], "The phone feels excellent.")
            self.assertIsNotNone(results[0]["topic_sentiment"])
            self.assertEqual(results[0]["topic_sentiment"], "Positive")
            self.assertEqual(results[0]["sentiment"], "Negative")
            self.assertIsNone(results[1]["topic_sentiment"])
            self.assertIn("not mentioned", results[1]["topic_status"])

            science_result = predict_texts(
                model,
                ["Scientists shared a discovery. Delivery was awful."],
                topic="Science",
            )[0]
            self.assertEqual(
                science_result["topic_evidence"],
                "Scientists shared a discovery.",
            )

    def test_topic_supervised_training_persists_topic_mode(self):
        examples = [
            ("phone", "The screen is beautiful", "positive"),
            ("phone", "This phone is fantastic", "positive"),
            ("phone", "The phone screen is awful", "negative"),
            ("phone", "This phone is dreadful", "negative"),
            ("phone", "The phone arrived today", "neutral"),
            ("phone", "The phone is available now", "neutral"),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset_path = root / "training.csv"
            with dataset_path.open("w", encoding="utf-8", newline="") as dataset_file:
                writer = csv.writer(dataset_file)
                writer.writerow(["topic", "message", "sentiment"])
                writer.writerows(examples)
            model_path = root / "model.json"

            metrics = train_model(
                dataset_path=dataset_path,
                model_path=model_path,
                metrics_path=root / "metrics.json",
                random_state=7,
            )

            result = predict_texts(
                load_model(model_path),
                ["The screen is beautiful"],
                topic="phone",
            )[0]
            self.assertTrue(metrics["topic_supervision"])
            self.assertIsNotNone(result["topic_sentiment"])
            self.assertIn("trained on labelled", result["topic_status"])

    def test_training_rejects_unknown_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "training.csv"
            with dataset_path.open("w", encoding="utf-8", newline="") as dataset_file:
                writer = csv.writer(dataset_file)
                writer.writerow(["message", "sentiment"])
                writer.writerows(
                    [
                        ("Message one", "positive"),
                        ("Message two", "negative"),
                        ("Message three", "mixed"),
                    ]
                )

            with self.assertRaisesRegex(ValueError, "Unsupported sentiment label"):
                train_model(dataset_path=dataset_path)

    def test_loader_removes_exact_duplicates_and_rejects_conflicting_labels(self):
        examples = [
            ("A lovely day outside", "positive"),
            ("A lovely day outside", "positive"),
            ("The sunshine feels wonderful", "positive"),
            ("A terrible day outside", "negative"),
            ("A dreadful day outside", "negative"),
            ("The meeting is tomorrow", "neutral"),
            ("The meeting starts tomorrow", "neutral"),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "training.csv"
            with dataset_path.open("w", encoding="utf-8", newline="") as dataset_file:
                writer = csv.writer(dataset_file)
                writer.writerow(["message", "sentiment"])
                writer.writerows(examples)

            data, removed = load_labelled_data(dataset_path)
            self.assertEqual(len(data), 6)
            self.assertEqual(removed, 1)

            with dataset_path.open("a", encoding="utf-8", newline="") as dataset_file:
                csv.writer(dataset_file).writerow(
                    ("A lovely day outside", "negative")
                )
            with self.assertRaisesRegex(ValueError, "conflicting sentiment labels"):
                load_labelled_data(dataset_path)


if __name__ == "__main__":
    unittest.main()
