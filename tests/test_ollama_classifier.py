import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from marketplace_fraud_detection.config import FRAUD_LABELS, OLLAMA_TEMPERATURE
from marketplace_fraud_detection.services.ollama_classifier import OllamaClassifier


class OllamaClassifierTests(unittest.TestCase):
    def test_tax_refund_email_is_included_in_cross_channel_prompt_and_schema(self):
        tax_label = next(
            label for label in FRAUD_LABELS
            if label.startswith("tax or government impersonation")
        )
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "results": [
                                {
                                    "assessment": "potential_warning_signs",
                                    "risk_patterns": [tax_label],
                                }
                            ]
                        }
                    )
                }
            }
        ).encode()
        text = (
            "Dear Taxpayer,\n"
            "After the last annual calculations of your fiscal activity, we have "
            "determined that you are eligible to receive a tax refund of $3,847.00.\n"
            "Please submit the tax refund request and allow us 3-5 business days "
            "to process it.\n"
            "Click here to claim your refund.\n"
            "Internal Revenue Service"
        )
        classifier = OllamaClassifier()

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ) as urlopen:
            result = classifier.score_texts([text])

        prompt = json.loads(urlopen.call_args.args[0].data)["messages"][1]["content"]
        self.assertIn("email, SMS or WhatsApp message", prompt)
        self.assertIn(tax_label, prompt)
        self.assertIn(json.dumps(text), prompt)
        self.assertEqual(
            result[0],
            {"assessment": "potential_warning_signs", "risk_patterns": [tax_label]},
        )

    def test_api_assessments_and_patterns_are_validated(self):
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "results": [
                                {
                                    "assessment": "uncertain",
                                    "risk_patterns": [FRAUD_LABELS[0]],
                                }
                            ]
                        }
                    )
                }
            }
        ).encode()
        classifier = OllamaClassifier(
            model="test-model",
            base_url="http://127.0.0.1:11434",
        )

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ) as urlopen:
            result = classifier.score_texts(["A short listing."])

        self.assertEqual(
            result,
            [{"assessment": "uncertain", "risk_patterns": [FRAUD_LABELS[0]]}],
        )
        request = urlopen.call_args.args[0]
        request_body = json.loads(request.data)
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(request_body["model"], "test-model")
        self.assertEqual(
            request_body["options"]["temperature"],
            OLLAMA_TEMPERATURE,
        )
        self.assertNotIn("seed", request_body["options"])
        self.assertEqual(request_body["keep_alive"], "10m")
        self.assertIsNone(request.get_header("Authorization"))

    def test_classifier_prompt_requests_qualitative_assessment(self):
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "results": [
                                {
                                    "assessment": "uncertain",
                                    "risk_patterns": [],
                                }
                            ]
                        }
                    )
                }
            }
        ).encode()
        classifier = OllamaClassifier()

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ) as urlopen:
            classifier.score_texts(
                ["A seller requests a deposit but also offers payment on collection."]
            )

        prompt = json.loads(urlopen.call_args.args[0].data)["messages"][1]["content"]
        self.assertIn("no_clear_signals", prompt)
        self.assertIn("uncertain", prompt)
        self.assertIn("potential_warning_signs", prompt)
        self.assertIn("risk_patterns", prompt)

    def test_api_key_is_sent_as_a_bearer_token(self):
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "results": [
                                {
                                    "assessment": "no_clear_signals",
                                    "risk_patterns": [],
                                }
                            ]
                        }
                    )
                }
            }
        ).encode()
        classifier = OllamaClassifier(api_key="test-token")

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ) as urlopen:
            classifier.score_texts(["A short listing."])

        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer test-token")

    def test_unsupported_risk_patterns_are_rejected(self):
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "results": [
                                {
                                    "assessment": "potential_warning_signs",
                                    "risk_patterns": ["unsupported pattern"],
                                }
                            ]
                        }
                    )
                }
            }
        ).encode()
        classifier = OllamaClassifier()

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ):
            with self.assertRaisesRegex(RuntimeError, "malformed risk patterns"):
                classifier.score_texts(["A short listing."])

    def test_inconsistent_assessment_is_downgraded_to_uncertain(self):
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "results": [
                                {
                                    "assessment": "no_clear_signals",
                                    "risk_patterns": [FRAUD_LABELS[0]],
                                }
                            ]
                        }
                    )
                }
            }
        ).encode()
        classifier = OllamaClassifier()

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ):
            result = classifier.score_texts(["A short listing."])

        self.assertEqual(
            result[0],
            {"assessment": "uncertain", "risk_patterns": [FRAUD_LABELS[0]]},
        )

    def test_llm_explanation_returns_only_input_grounded_quotes(self):
        explanation = {
            "summary": "The text asks for an advance payment and a verification code.",
            "evidence": [
                {
                    "quote": "GBP 50 deposit",
                    "reason": "It requests an upfront transfer.",
                }
            ],
        }
        response_body = json.dumps(
            {"message": {"content": json.dumps(explanation)}}
        ).encode()
        classifier = OllamaClassifier(api_key="test-token")

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ) as urlopen:
            result = classifier.generate_explanation(
                "Pay a GBP 50 deposit.",
                "potential_warning_signs",
                ["advance payment scam"],
            )

        request = urlopen.call_args.args[0]
        request_body = json.loads(request.data)
        self.assertEqual(result, explanation)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-token")
        self.assertEqual(request_body["format"]["required"], ["summary", "evidence"])
        self.assertIn("potential_warning_signs", request_body["messages"][1]["content"])
        self.assertIn("advance payment scam", request_body["messages"][1]["content"])

    def test_llm_explanation_rejects_quotes_not_present_in_listing(self):
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "summary": "The text is suspicious.",
                            "evidence": [
                                {
                                    "quote": "Send your bank code",
                                    "reason": "It requests sensitive information.",
                                }
                            ],
                        }
                    )
                }
            }
        ).encode()
        classifier = OllamaClassifier()

        with patch(
            "marketplace_fraud_detection.services.ollama_classifier.urlopen",
            return_value=io.BytesIO(response_body),
        ):
            with self.assertRaisesRegex(RuntimeError, "malformed explanation evidence"):
                classifier.generate_explanation(
                    "A normal listing.",
                    "no_clear_signals",
                    [],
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
            return [
                {"assessment": "no_clear_signals", "risk_patterns": []}
                for _ in texts
            ]

        with patch.object(classifier, "_score_batch", side_effect=fake_score_batch):
            results = classifier.score_texts(
                [f"listing {index}" for index in range(19)]
            )

        self.assertEqual(len(results), 19)
        self.assertEqual([len(batch) for batch in batches], [8, 8, 3])

if __name__ == "__main__":
    unittest.main()
