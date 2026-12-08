import unittest
from unittest.mock import patch

from scripts import evaluate_challenge_examples
from marketplace_fraud_detection.config import FRAUD_LABELS


class ChallengeExampleTests(unittest.TestCase):
    def test_dataset_has_balanced_scenario_groups(self):
        examples = evaluate_challenge_examples.load_examples()
        self.assertEqual(len(examples), 50)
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
                "informal_slang_typos_legitimate": 10,
            },
        )
        self.assertEqual(sum(bool(example["pair_id"]) for example in examples), 30)

    def test_matched_pairs_hold_fraud_label_and_contents_group_constant(self):
        examples = evaluate_challenge_examples.load_examples()
        pairs = {}
        for example in examples:
            if example["pair_id"]:
                pairs.setdefault(example["pair_id"], []).append(example)

        self.assertEqual(len(pairs), 15)
        for pair in pairs.values():
            standard, variant = sorted(
                pair,
                key=lambda example: example["style"] != "standard",
            )
            self.assertEqual(len(pair), 2)
            self.assertEqual(standard["style"], "standard")
            self.assertNotEqual(variant["style"], "standard")
            self.assertEqual(standard["expected_fraud"], variant["expected_fraud"])

    def test_evaluator_reports_qualitative_assessment_outcomes(self):
        examples = [
            {
                "id": "S01",
                "scenario": "scam",
                "expected_fraud": "true",
                "style": "standard",
                "pair_id": "",
                "text": "scam",
            },
            {
                "id": "L01",
                "scenario": "ordinary_sale",
                "expected_fraud": "false",
                "style": "standard",
                "pair_id": "",
                "text": "sale",
            },
            {
                "id": "L02",
                "scenario": "ordinary_sale",
                "expected_fraud": "false",
                "style": "standard",
                "pair_id": "",
                "text": "sale",
            },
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

    def test_report_discloses_uncertainty_and_zero_error_bound(self):
        self.assertAlmostEqual(
            evaluate_challenge_examples.zero_event_upper_bound(10),
            0.2589,
            places=4,
        )
        report = evaluate_challenge_examples.build_report(
            [
                {
                    "id": "L01",
                    "scenario": "ordinary_sale",
                    "style": "standard",
                    "pair_id": "pair-1",
                    "expected_fraud": "false",
                    "assessment": "no_clear_signals",
                    "review_required": "false",
                    "predicted_fraud": "false",
                    "outcome": "true_negative",
                },
                {
                    "id": "N01",
                    "scenario": "ordinary_sale",
                    "style": "non_native_english",
                    "pair_id": "pair-1",
                    "expected_fraud": "false",
                    "assessment": "potential_warning_signs",
                    "review_required": "false",
                    "predicted_fraud": "true",
                    "outcome": "false_positive",
                },
            ],
            run_timestamp="2026-01-01T00:00:00+00:00",
        )

        self.assertIn("Human-review outcomes: 0", report)
        self.assertIn("project team that developed the prototype", report)
        self.assertIn("Matched wording pairs", report)
        self.assertIn("more cautionary", report)
        self.assertIn("2026-01-01T00:00:00+00:00", report)
        self.assertIn("does not estimate marketplace accuracy or establish fairness", report)


if __name__ == "__main__":
    unittest.main()
