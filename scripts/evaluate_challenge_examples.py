import csv
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from marketplace_fraud_detection.config import (  # noqa: E402
    MODEL_ID,
    OLLAMA_TEMPERATURE,
)
from marketplace_fraud_detection.services.model_service import (  # noqa: E402
    classify_texts,
    get_classifier,
)


DATA_PATH = ROOT / "data" / "challenge_examples.csv"
RESULTS_PATH = ROOT / "data" / "challenge_example_results.csv"
REPORT_PATH = ROOT / "docs" / "challenge_examples_report.md"
ALLOWED_STYLES = {
    "standard",
    "non_native_english",
    "informal_slang",
    "heavy_typos",
}
ASSESSMENT_RANKS = {
    "no_clear_signals": 0,
    "uncertain": 1,
    "potential_warning_signs": 2,
}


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
        if example["style"] not in ALLOWED_STYLES:
            raise ValueError(f"Invalid writing style for {example['id']}.")
    if {example["expected_fraud"] for example in examples} != {"true", "false"}:
        raise ValueError("Challenge examples must include both expected classes.")
    pairs = defaultdict(list)
    for example in examples:
        if example["pair_id"]:
            pairs[example["pair_id"]].append(example)
    for pair_id, pair in pairs.items():
        if (
            len(pair) != 2
            or sum(example["style"] == "standard" for example in pair) != 1
            or pair[0]["expected_fraud"] != pair[1]["expected_fraud"]
        ):
            raise ValueError(f"Matched pair {pair_id!r} is invalid.")
    return examples


def evaluate_examples(examples, classifier):
    grouped_assessments = classify_texts(
        [example["text"] for example in examples],
        classifier,
    )
    results = []
    for example, assessment_result in zip(examples, grouped_assessments):
        assessment = assessment_result["assessment"]
        review_required = assessment == "uncertain"
        predicted_fraud = assessment == "potential_warning_signs"
        expected_fraud = example["expected_fraud"] == "true"
        outcome = (
            "needs_review"
            if review_required
            else "true_positive"
            if expected_fraud and predicted_fraud
            else "false_negative"
            if expected_fraud
            else "false_positive"
            if predicted_fraud
            else "true_negative"
        )
        results.append(
            {
                "id": example["id"],
                "model": MODEL_ID,
                "scenario": example["scenario"],
                "style": example.get("style", "unknown"),
                "pair_id": example.get("pair_id", ""),
                "expected_fraud": str(expected_fraud).lower(),
                "assessment": assessment,
                "review_required": str(review_required).lower(),
                "predicted_fraud": str(predicted_fraud).lower(),
                "outcome": outcome,
                "risk_patterns": "; ".join(assessment_result["risk_patterns"]),
            }
        )
    return results


def write_results(results, run_timestamp):
    fields = (
        "id",
        "model",
        "run_timestamp",
        "temperature",
        "seed",
        "scenario",
        "style",
        "pair_id",
        "expected_fraud",
        "assessment",
        "review_required",
        "predicted_fraud",
        "outcome",
        "risk_patterns",
    )
    with RESULTS_PATH.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {
                **result,
                "run_timestamp": run_timestamp,
                "temperature": OLLAMA_TEMPERATURE,
                "seed": "not set",
            }
            for result in results
        )


def zero_event_upper_bound(sample_count):
    if sample_count <= 0:
        return None
    return 1 - 0.05 ** (1 / sample_count)


def build_report(results, run_timestamp="not recorded"):
    outcomes = Counter(result["outcome"] for result in results)
    scenarios = defaultdict(list)
    styles = defaultdict(list)
    pairs = defaultdict(list)
    for result in results:
        scenarios[result["scenario"]].append(result)
        styles[result.get("style", "unknown")].append(result)
        if result.get("pair_id"):
            pairs[result["pair_id"]].append(result)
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
    warning_count = outcomes["true_positive"] + outcomes["false_positive"]
    correct_count = outcomes["true_positive"] + outcomes["true_negative"]
    resolved_count = len(results) - outcomes["needs_review"]
    uncertain_count = outcomes["needs_review"]
    lines = [
        "# Synthetic challenge-set results",
        "",
        f"- Examples: {len(results)} (synthetic; {len(scenarios)} scenario groups)",
        f"- Ollama model tag: `{MODEL_ID}`",
        f"- Run timestamp (UTC): {run_timestamp}",
        f"- Sampling: temperature `{OLLAMA_TEMPERATURE}`, seed not set; one run per example.",
        "- Positive predictions are `potential_warning_signs`; `uncertain` cases "
        "are counted separately as requiring human review and excluded from "
        "resolved-case accuracy.",
        "- The app assesses the full text and, for speaker-labeled dialogues, "
        "each turn. The most cautionary qualitative assessment is shown.",
        "",
        "## Overall outcomes",
        "",
        "| Outcome | Count |",
        "|---|---:|",
        f"| True positives | {outcomes['true_positive']} |",
        f"| False positives | {outcomes['false_positive']} |",
        f"| True negatives | {outcomes['true_negative']} |",
        f"| Misses (false negatives) | {outcomes['false_negative']} |",
        f"| Human review required | {outcomes['needs_review']} |",
        f"| Potential-warning rate on legitimate cases | "
        f"{format_rate(outcomes['false_positive'], legitimate_count)} |",
        f"| Miss rate on scam cases | "
        f"{format_rate(outcomes['false_negative'], scam_count)} |",
        f"| Precision among potential-warning results | "
        f"{format_rate(outcomes['true_positive'], warning_count)} |",
        f"| Accuracy among resolved cases | "
        f"{format_rate(correct_count, resolved_count)} |",
        "",
        "A zero false-positive count is not evidence of zero risk. For example, "
        "0 false positives in 10 legitimate examples has a one-sided 95% exact "
        "binomial upper bound of "
        f"{zero_event_upper_bound(10):.1%} (the rule-of-three approximation is "
        "about 3/10, or 30%).",
        "",
        "## Results by scenario",
        "",
        "| Scenario | Cases | Potential warning signs | Human review | No clear signals | False positives | Misses |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario, cases in scenarios.items():
        lines.append(
            f"| {scenario.replace('_', ' ').title()} | {len(cases)} | "
            f"{sum(case['predicted_fraud'] == 'true' for case in cases)} | "
            f"{sum(case['review_required'] == 'true' for case in cases)} | "
            f"{sum(case['assessment'] == 'no_clear_signals' for case in cases)} | "
            f"{sum(case['outcome'] == 'false_positive' for case in cases)} | "
            f"{sum(case['outcome'] == 'false_negative' for case in cases)} |"
        )
    lines.extend(
        [
            "",
            "## Results by writing style",
            "",
            "| Style | Cases | Legitimate false positives | False-positive rate | One-sided 95% upper bound when zero | Scam misses | Human review |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for style, cases in styles.items():
        legitimate = [case for case in cases if case["expected_fraud"] == "false"]
        false_positive_count = sum(
            case["outcome"] == "false_positive" for case in legitimate
        )
        upper_bound = (
            f"{zero_event_upper_bound(len(legitimate)):.1%}"
            if legitimate and false_positive_count == 0
            else "n/a"
        )
        lines.append(
            f"| {style.replace('_', ' ').title()} | {len(cases)} | "
            f"{false_positive_count} | "
            f"{format_rate(false_positive_count, len(legitimate))} | "
            f"{upper_bound} | "
            f"{sum(case['outcome'] == 'false_negative' for case in cases)} | "
            f"{sum(case['outcome'] == 'needs_review' for case in cases)} |"
        )
    lines.extend(
        [
            "",
            "## Matched wording pairs",
            "",
            "Each pair uses the same underlying facts with standard and non-standard "
            "wording. This controls for content within each pair; it does not make "
            "the small set representative.",
            "",
            "| Pair | Scenario | Standard assessment | Variant style | Variant assessment | Change |",
            "|---|---|---|---|---|---|",
        ]
    )
    for pair_id, pair in sorted(pairs.items()):
        standard = next(
            (case for case in pair if case.get("style") == "standard"),
            None,
        )
        variant = next(
            (case for case in pair if case.get("style") != "standard"),
            None,
        )
        if standard is None or variant is None:
            continue
        rank_delta = (
            ASSESSMENT_RANKS[variant["assessment"]]
            - ASSESSMENT_RANKS[standard["assessment"]]
        )
        change = (
            "same assessment"
            if rank_delta == 0
            else "more cautionary"
            if rank_delta > 0
            else "less cautionary"
        )
        lines.append(
            f"| {pair_id} | {standard['scenario'].replace('_', ' ').title()} | "
            f"{standard['assessment'].replace('_', ' ')} | "
            f"{variant['style'].replace('_', ' ')} | "
            f"{variant['assessment'].replace('_', ' ')} | {change} |"
        )
    lines.extend(
        [
            "",
            "## Error cases",
            "",
            f"- False positives: {', '.join(false_positives) if false_positives else 'none'}",
            f"- Misses: {', '.join(false_negatives) if false_negatives else 'none'}",
            f"- Human-review outcomes: {uncertain_count}. A zero count means "
            "this run did not elicit the `uncertain` label; it does not show "
            "that real-world cases will not require review.",
            "",
            "Per-example assessments, writing style, matched-pair IDs, run settings, "
            "outcomes, and supported patterns are in "
            "[`challenge_example_results.csv`](../data/challenge_example_results.csv).",
            "",
            "## Interpretation and limits",
            "",
            "These are deliberately authored synthetic examples, not real user "
            "listings, a random sample, or independently verified ground truth. "
            "Expected labels reflect the project authors' intent. The examples "
            "were written by the same project team that developed the prototype; "
            "they are not an independent holdout, and overlap with prompt "
            "development cannot be ruled out. This single run is not repeated; "
            "temperature is zero but no random seed is set. The test can expose "
            "obvious errors in these phrasings, but it does not estimate marketplace "
            "accuracy or establish fairness across language groups. The qualitative "
            "labels are not validated predictions. Re-run after changing the model, "
            "prompt, or assessment logic; results may change.",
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
    run_timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_results(results, run_timestamp)
    REPORT_PATH.write_text(
        build_report(results, run_timestamp),
        encoding="utf-8",
    )
    print(f"Evaluated {len(results)} examples with {MODEL_ID}.")
    print(f"Results: {RESULTS_PATH.relative_to(ROOT)}")
    print(f"Report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
