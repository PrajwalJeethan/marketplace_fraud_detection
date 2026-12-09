import unittest

from marketplace_fraud_detection.services.explainability import (
    explain_with_lime,
    explain_with_shap,
)


class KeywordClassifier:
    def __init__(self):
        self.calls = 0

    def score_texts(self, texts):
        self.calls += 1
        return [
            {
                "assessment": (
                    "potential_warning_signs"
                    if "deposit" in text.casefold()
                    else "no_clear_signals"
                ),
                "risk_patterns": [],
            }
            for text in texts
        ]


class ExplainabilityTests(unittest.TestCase):
    def test_lime_returns_local_features_and_calls_classifier_on_perturbations(self):
        classifier = KeywordClassifier()

        result = explain_with_lime(
            "Pay a deposit before collection.",
            "potential_warning_signs",
            classifier,
        )

        self.assertEqual(result["assessment"], "potential_warning_signs")
        self.assertEqual(result["method"], "LIME local text explanation")
        self.assertTrue(result["features"])
        self.assertGreater(classifier.calls, 0)
        self.assertIn("not independent evidence", result["limitation"])

    def test_shap_returns_local_attributions_and_calls_classifier_on_perturbations(self):
        classifier = KeywordClassifier()

        result = explain_with_shap(
            "Pay a deposit before collection.",
            "potential_warning_signs",
            classifier,
        )

        self.assertEqual(result["assessment"], "potential_warning_signs")
        self.assertEqual(result["method"], "SHAP local text attribution")
        self.assertTrue(result["features"])
        self.assertGreater(classifier.calls, 0)
        self.assertIn("hard labels", result["limitation"])
