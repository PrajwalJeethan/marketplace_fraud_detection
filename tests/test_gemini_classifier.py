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
from marketplace_fraud_detection.services.gemini_classifier import GeminiClassifier
from marketplace_fraud_detection.services.model_service import get_classifier


def response_for(results):
    return io.BytesIO(
        json.dumps(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": json.dumps({"results": results})}]
                        }
                    }
                ]
            }
        ).encode()
    )


class GeminiClassifierTests(unittest.TestCase):
    def test_application_uses_gemini_classifier(self):
        self.assertIsInstance(get_classifier(), GeminiClassifier)

    def test_api_scores_are_validated_and_mapped_to_fraud_labels(self):
        classifier = GeminiClassifier(model="test-model", api_key="test-key")

        with patch(
            "marketplace_fraud_detection.services.gemini_classifier.urlopen",
            return_value=response_for(
                [{"fraud_scores": [0.25 for _ in FRAUD_LABELS]}]
            ),
        ) as urlopen:
            result = classifier.score_texts(["A short listing."])

        self.assertEqual(result, [dict.fromkeys(FRAUD_LABELS, 0.25)])
        request = urlopen.call_args.args[0]
        request_body = json.loads(request.data)
        self.assertEqual(
            request.full_url,
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "test-model:generateContent",
        )
        self.assertEqual(
            {name.lower(): value for name, value in request.header_items()}[
                "x-goog-api-key"
            ],
            "test-key",
        )
        self.assertEqual(request_body["generationConfig"]["temperature"], 0)
        self.assertEqual(
            request_body["generationConfig"]["responseMimeType"],
            "application/json",
        )

    def test_missing_api_key_is_actionable(self):
        classifier = GeminiClassifier(api_key=None)

        with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
            classifier.score_texts(["A short listing."])

    def test_invalid_scores_are_rejected(self):
        scores = [0.25 for _ in FRAUD_LABELS]
        scores[0] = 1.5

        with patch(
            "marketplace_fraud_detection.services.gemini_classifier.urlopen",
            return_value=response_for([{"fraud_scores": scores}]),
        ):
            with self.assertRaisesRegex(RuntimeError, "0-1 range"):
                GeminiClassifier(api_key="test-key").score_texts(
                    ["A short listing."]
                )

    def test_compact_fraud_scores_use_schema_and_return_risk_values(self):
        classifier = GeminiClassifier(api_key="test-key")

        with patch(
            "marketplace_fraud_detection.services.gemini_classifier.urlopen",
            return_value=response_for([{"fraud_score": 0.63}]),
        ) as urlopen:
            scores = classifier.score_fraud_texts(["A short listing."])

        request_body = json.loads(urlopen.call_args.args[0].data)
        schema = request_body["generationConfig"]["responseSchema"]
        self.assertEqual(scores, [0.63])
        self.assertEqual(
            schema["properties"]["results"]["items"]["required"],
            ["fraud_score"],
        )

    def test_api_connection_error_is_actionable(self):
        with patch(
            "marketplace_fraud_detection.services.gemini_classifier.urlopen",
            side_effect=URLError("connection refused"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Could not reach the Gemini API"):
                GeminiClassifier(api_key="test-key").score_texts(
                    ["A short listing."]
                )

    def test_texts_are_split_into_small_api_request_batches(self):
        classifier = GeminiClassifier(batch_size=8)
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
        classifier = GeminiClassifier(api_key="test-key")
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
        classifier = GeminiClassifier(api_key="test-key")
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
