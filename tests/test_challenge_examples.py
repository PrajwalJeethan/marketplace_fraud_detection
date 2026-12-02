import unittest
from unittest.mock import patch

from scripts import evaluate_challenge_examples
from marketplace_fraud_detection.config import FRAUD_LABELS


class ChallengeExampleTests(unittest.TestCase):
    def test_dataset_has_balanced_scenario_groups(self):
        examples = evaluate_challenge_examples.load_examples()
        self.assertEqual(len(examples), 40)
        self.assertEqual(
            {
                scenario: sum(example["scenario"] == scenario for example in examples)
                for scenario in {example["scenario"] for example in examples}
            },
            {
                "scam": 10,
                "ordinary_sale": 10,
                "nonnative_english_legitimate": 10,
                "urgent_but_legitimate": 10,
            },
        )

    def test_evaluator_reports_qualitative_assessment_outcomes(self):
        examples = [
            {"id": "S01", "scenario": "scam", "expected_fraud": "true", "text": "scam"},
            {"id": "L01", "scenario": "ordinary_sale", "expected_fraud": "false", "text": "sale"},
            {"id": "L02", "scenario": "ordinary_sale", "expected_fraud": "false", "text": "sale"},
        ]
        mocked_groups = [
            {
                "assessment": "potential_warning_signs",
                "risk_patterns": [FRAUD_LABELS[0]],
            },
            {"assessment": "uncertain", "risk_patterns": []},
            {"assessment": "no_clear_signals", "risk_patterns": []},
        ]

        with patch.object(
            evaluate_challenge_examples,
            "classify_texts",
            return_value=mocked_groups,
        ):
            results = evaluate_challenge_examples.evaluate_examples(
                examples,
                classifier=object(),
            )

        self.assertEqual(
            [result["assessment"] for result in results],
            [
                "potential_warning_signs",
                "uncertain",
                "no_clear_signals",
            ],
        )
        self.assertEqual(
            [result["review_required"] for result in results],
            ["false", "true", "false"],
        )
        self.assertEqual(
            [result["outcome"] for result in results],
            ["true_positive", "needs_review", "true_negative"],
        )


if __name__ == "__main__":
    unittest.main()
