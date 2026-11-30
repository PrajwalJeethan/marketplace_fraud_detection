import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from marketplace_fraud_detection.config import (  # noqa: E402
    FRAUD_LABELS,
    FRAUD_THRESHOLD,
    MODEL_ID,
)
from marketplace_fraud_detection.services.model_service import (  # noqa: E402
    classify_texts,
    get_classifier,
    get_decision,
)


DATA_PATH = ROOT / "data" / "challenge_examples.csv"
RESULTS_PATH = ROOT / "data" / "challenge_example_results.csv"
REPORT_PATH = ROOT / "docs" / "challenge_examples_report.md"


def format_rate(numerator, denominator):
    if not denominator:
        return f"{numerator}/0 (n/a)"
    return f"{numerator}/{denominator} ({numerator / denominator:.1%})"


def load_examples():
    with DATA_PATH.open(encoding="utf-8", newline="") as source:
        examples = list(csv.DictReader(source))
    if not 30 <= len(examples) <= 50:
        raise ValueError(f"Expected 30-50 challenge examples, found {len(examples)}.")
    if len({example["id"] for example in examples}) != len(examples):
        raise ValueError("Challenge example IDs must be unique.")
    for example in examples:
        if example["expected_fraud"] not in {"true", "false"}:
            raise ValueError(f"Invalid expected_fraud value for {example['id']}.")
        if not example["text"].strip():
            raise ValueError(f"Example {example['id']} has no text.")
    if {example["expected_fraud"] for example in examples} != {"true", "false"}:
        raise ValueError("Challenge examples must include both expected classes.")
    return examples


def evaluate_examples(examples, classifier):
    grouped_scores = classify_texts(
        [example["text"] for example in examples],
        classifier,
    )
    results = []
    for example, scores in zip(examples, grouped_scores):
        fraud_category_scores = {
            label: scores.get(label, 0.0)
            for label in FRAUD_LABELS
        }
        fraud_score = max(fraud_category_scores.values())
        decision, review_required, predicted_fraud = get_decision(fraud_score)
        expected_fraud = example["expected_fraud"] == "true"
        top_category = max(
            fraud_category_scores,
            key=fraud_category_scores.get,
        )
        results.append(
            {
                "id": example["id"],
                "model": MODEL_ID,
                "scenario": example["scenario"],
                "expected_fraud": str(expected_fraud).lower(),
                "fraud_score": round(float(fraud_score), 4),
                "decision": decision,
                "review_required": str(review_required).lower(),
                "predicted_fraud": str(predicted_fraud).lower(),
                "outcome": (
                    "true_positive"
                    if expected_fraud and predicted_fraud
                    else "false_negative"
                    if expected_fraud
                    else "false_positive"
                    if predicted_fraud
                    else "true_negative"
                ),
                "top_category": top_category,
            }
        )
    return results


def write_results(results):
    fields = (
        "id",
        "model",
        "scenario",
        "expected_fraud",
        "fraud_score",
        "decision",
        "review_required",
        "predicted_fraud",
        "outcome",
        "top_category",
    )
    with RESULTS_PATH.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def build_report(results):
    outcomes = Counter(result["outcome"] for result in results)
    grouped = defaultdict(list)
    for result in results:
        grouped[result["scenario"]].append(result)
    false_positives = [
        result["id"] for result in results
        if result["outcome"] == "false_positive"
    ]
    false_negatives = [
        result["id"] for result in results
        if result["outcome"] == "false_negative"
    ]
    legitimate_count = sum(
        result["expected_fraud"] == "false"
        for result in results
    )
    scam_count = sum(
        result["expected_fraud"] == "true"
        for result in results
    )
    flagged_count = outcomes["true_positive"] + outcomes["false_positive"]
    correct_count = outcomes["true_positive"] + outcomes["true_negative"]
    lines = [
        "# Synthetic challenge-set results",
        "",
        f"- Examples: {len(results)} (synthetic; 10 per scenario group)",
        f"- Ollama model tag: `{MODEL_ID}`",
        f"- Flag cutoff: fraud score >= {FRAUD_THRESHOLD:.0%}",
        "- Binary error counts treat only `potentially_fraudulent` as a positive "
        "prediction; `human_review_required` is not counted as a high-risk flag.",
        "- Scoring: Ollama assigns uncalibrated 0-1 match scores for each fraud "
        "pattern. The app uses the maximum fraud-category score across the full "
        "text and, for speaker-labeled dialogues, each turn.",
        "",
        "## Overall outcomes",
        "",
        "| Outcome | Count |",
        "|---|---:|",
        f"| True positives | {outcomes['true_positive']} |",
        f"| False positives | {outcomes['false_positive']} |",
        f"| True negatives | {outcomes['true_negative']} |",
        f"| Misses (false negatives) | {outcomes['false_negative']} |",
        f"| High-risk flag rate on legitimate cases | "
        f"{format_rate(outcomes['false_positive'], legitimate_count)} |",
        f"| Miss rate on scam cases | "
        f"{format_rate(outcomes['false_negative'], scam_count)} |",
        f"| Precision among high-risk flags | "
        f"{format_rate(outcomes['true_positive'], flagged_count)} |",
        f"| Accuracy on this synthetic set | "
        f"{format_rate(correct_count, len(results))} |",
        "",
        "## Results by scenario",
        "",
        "| Scenario | Cases | High-risk flags | Human review | Likely legitimate | False positives | Misses |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario, cases in grouped.items():
        lines.append(
            f"| {scenario.replace('_', ' ').title()} | {len(cases)} | "
            f"{sum(case['predicted_fraud'] == 'true' for case in cases)} | "
            f"{sum(case['decision'] == 'human_review_required' for case in cases)} | "
            f"{sum(case['decision'] == 'likely_legitimate' for case in cases)} | "
            f"{sum(case['outcome'] == 'false_positive' for case in cases)} | "
            f"{sum(case['outcome'] == 'false_negative' for case in cases)} |"
        )
    lines.extend(
        [
            "",
            "## Error cases",
            "",
            f"- False positives: {', '.join(false_positives) if false_positives else 'none'}",
            f"- Misses: {', '.join(false_negatives) if false_negatives else 'none'}",
            "",
            "Per-example scores, three-way decisions, outcomes, and highest-scoring categories "
            "are in [`challenge_example_results.csv`](../data/challenge_example_results.csv).",
            "",
            "## Interpretation and limits",
            "",
            "These are deliberately authored synthetic examples, not real user "
            "listings, a random sample, or independently verified ground truth. "
            "Expected labels reflect the scenario author's intent. This small "
            "stress test can expose obvious false alarms and misses in the selected "
            "phrasing, but it does not estimate marketplace accuracy, establish "
            "fairness across language groups, or validate the provisional cutoff. "
            "Scores are uncalibrated model outputs. Re-run the script after changing "
            "the model, scoring prompt, scoring logic, or cutoff; the resulting "
            "report and scores may change.",
            "",
            "Reproduce with `python scripts/evaluate_challenge_examples.py`. The "
            "script queries the configured Ollama service. Pull the model with "
            "`ollama pull <model-tag>` before running it.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    examples = load_examples()
    classifier = get_classifier()
    results = evaluate_examples(examples, classifier)
    write_results(results)
    REPORT_PATH.write_text(
        build_report(results),
        encoding="utf-8",
    )
    print(f"Evaluated {len(results)} examples with {MODEL_ID}.")
    print(f"Results: {RESULTS_PATH.relative_to(ROOT)}")
    print(f"Report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
