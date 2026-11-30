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

    def test_evaluator_reports_flag_review_and_legitimate_decisions(self):
        examples = [
            {"id": "S01", "scenario": "scam", "expected_fraud": "true", "text": "scam"},
            {"id": "L01", "scenario": "ordinary_sale", "expected_fraud": "false", "text": "sale"},
            {"id": "L02", "scenario": "ordinary_sale", "expected_fraud": "false", "text": "sale"},
        ]
        fraud_scores = (0.70, 0.31, 0.30)
        mocked_groups = [
            {label: score for label in FRAUD_LABELS}
            for score in fraud_scores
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
            [result["decision"] for result in results],
            [
                "potentially_fraudulent",
                "human_review_required",
                "likely_legitimate",
            ],
        )
        self.assertEqual(
            [result["outcome"] for result in results],
            ["true_positive", "true_negative", "true_negative"],
        )


if __name__ == "__main__":
    unittest.main()
