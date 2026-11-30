import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

import app as marketplace_app
from marketplace_fraud_detection.config import (
    FRAUD_LABELS,
    LIME_BATCH_SIZE,
    LIME_NUM_SAMPLES,
)
from marketplace_fraud_detection.services.ollama_classifier import OllamaClassifier


class OllamaClassifierTests(unittest.TestCase):
    def test_api_scores_are_validated_and_mapped_to_fraud_labels(self):
        scores = [0.25 for _ in FRAUD_LABELS]
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps({"results": [{"fraud_scores": scores}]})
                }
            }
        ).encode()
        classifier = OllamaClassifier(model="test-model")

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ) as urlopen:
            result = classifier.score_texts(["A short listing."])

        self.assertEqual(
            result,
            [dict.fromkeys(FRAUD_LABELS, 0.25)],
        )
        request = urlopen.call_args.args[0]
        request_body = json.loads(request.data)
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(request_body["model"], "test-model")
        self.assertEqual(request_body["options"]["temperature"], 0)
        self.assertEqual(request_body["keep_alive"], "10m")

    def test_invalid_scores_are_rejected(self):
        scores = [0.25 for _ in FRAUD_LABELS]
        scores[0] = 1.5
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps({"results": [{"fraud_scores": scores}]})
                }
            }
        ).encode()
        classifier = OllamaClassifier()

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ):
            with self.assertRaisesRegex(RuntimeError, "0-1 range"):
                classifier.score_texts(["A short listing."])

    def test_compact_fraud_scores_use_schema_and_return_risk_values(self):
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"results": [{"fraud_score": 0.63}]}
                    )
                }
            }
        ).encode()
        classifier = OllamaClassifier()

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ) as urlopen:
            scores = classifier.score_fraud_texts(["A short listing."])

        request_body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(scores, [0.63])
        self.assertEqual(
            request_body["format"]["properties"]["results"]["items"]["required"],
            ["fraud_score"],
        )

    def test_ollama_connection_error_is_actionable(self):
        classifier = OllamaClassifier()
        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            side_effect=URLError("connection refused"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Start Ollama"):
                classifier.score_texts(["A short listing."])

    def test_texts_are_split_into_small_ollama_request_batches(self):
        classifier = OllamaClassifier(batch_size=8)
        batches = []

        def fake_score_batch(texts):
            batches.append(texts)
            return [{label: 0.1 for label in FRAUD_LABELS} for _ in texts]

        with patch.object(classifier, "_score_batch", side_effect=fake_score_batch):
            results = classifier.score_texts(
                [f"listing {index}" for index in range(19)]
            )

        self.assertEqual(len(results), 19)
        self.assertEqual([len(batch) for batch in batches], [8, 8, 3])

    def test_lime_batches_short_listing_perturbations_in_one_model_request(self):
        classifier = OllamaClassifier()
        batch_sizes = []

        def fake_score_batch(texts):
            batch_sizes.append(len(texts))
            return [
                0.9 if "deposit" in text.lower() else 0.1
                for text in texts
            ]

        with patch.object(
            classifier,
            "_score_fraud_batch",
            side_effect=fake_score_batch,
        ):
            explanation = marketplace_app.explain_with_lime(
                "Pay a deposit. Collection only.",
                0.9,
                classifier,
            )

        self.assertTrue(explanation["available"], explanation.get("message"))
        self.assertEqual(LIME_NUM_SAMPLES, 12)
        self.assertEqual(LIME_BATCH_SIZE, 12)
        self.assertEqual(batch_sizes, [11])

    def test_lime_batches_large_inputs_to_fit_prompt_context(self):
        classifier = OllamaClassifier()
        batch_sizes = []

        def fake_score_batch(texts):
            batch_sizes.append(len(texts))
            return [0.1 for _ in texts]

        with patch.object(
            classifier,
            "_score_fraud_batch",
            side_effect=fake_score_batch,
        ):
            scores = classifier.score_fraud_texts(["x" * 6000 for _ in range(4)])

        self.assertEqual(scores, [0.1, 0.1, 0.1, 0.1])
        self.assertEqual(batch_sizes, [2, 2])


if __name__ == "__main__":
    unittest.main()
