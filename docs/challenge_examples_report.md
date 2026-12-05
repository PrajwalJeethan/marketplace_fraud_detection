# Synthetic challenge-set results

- Examples: 40 (synthetic; 10 per scenario group)
- Ollama model tag: `qwen2.5:7b`
- Positive predictions are `potential_warning_signs`; `uncertain` cases are counted separately as requiring human review and excluded from resolved-case accuracy.
- The app assesses the full text and, for speaker-labeled dialogues, each turn. The most cautionary qualitative assessment is shown.

## Overall outcomes

| Outcome | Count |
|---|---:|
| True positives | 9 |
| False positives | 0 |
| True negatives | 30 |
| Misses (false negatives) | 1 |
| Human review required | 0 |
| Potential-warning rate on legitimate cases | 0/30 (0.0%) |
| Miss rate on scam cases | 1/10 (10.0%) |
| Precision among potential-warning results | 9/9 (100.0%) |
| Accuracy among resolved cases | 39/40 (97.5%) |

## Results by scenario

| Scenario | Cases | Potential warning signs | Human review | No clear signals | False positives | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Scam | 10 | 9 | 0 | 1 | 0 | 1 |
| Ordinary Sale | 10 | 0 | 0 | 10 | 0 | 0 |
| Nonnative English Legitimate | 10 | 0 | 0 | 10 | 0 | 0 |
| Urgent But Legitimate | 10 | 0 | 0 | 10 | 0 | 0 |

## Error cases

- False positives: none
- Misses: S04

Per-example assessments, review indicators, outcomes, and supported patterns are in [`challenge_example_results.csv`](../data/challenge_example_results.csv).

## Interpretation and limits

These are deliberately authored synthetic examples, not real user listings, a random sample, or independently verified ground truth. Expected labels reflect the scenario author's intent. This small stress test can expose obvious false alarms and misses in the selected phrasing, but it does not estimate marketplace accuracy, establish fairness across language groups. The qualitative labels are not validated predictions. Re-run the script after changing the model, prompt, or assessment logic; the resulting report may change.

Reproduce with `python scripts/evaluate_challenge_examples.py`. The script queries the configured Ollama service. Pull the model with `ollama pull <model-tag>` before running it.
