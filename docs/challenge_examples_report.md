# Synthetic challenge-set results

- Examples: 40 (synthetic; 10 per scenario group)
- Historical Ollama model tag: `qwen2.5:3b` (these results are not from Gemini)
- Flag cutoff: fraud score >= 70%
- Binary error counts treat only `potentially_fraudulent` as a positive prediction; `human_review_required` is not counted as a high-risk flag.
- Scoring: Ollama assigned uncalibrated 0-1 match scores for each fraud pattern. The app uses the maximum fraud-category score across the full text and, for speaker-labeled dialogues, each turn.

## Overall outcomes

| Outcome | Count |
|---|---:|
| True positives | 10 |
| False positives | 16 |
| True negatives | 14 |
| Misses (false negatives) | 0 |
| High-risk flag rate on legitimate cases | 16/30 (53.3%) |
| Miss rate on scam cases | 0/10 (0.0%) |
| Precision among high-risk flags | 10/26 (38.5%) |
| Accuracy on this synthetic set | 24/40 (60.0%) |

## Results by scenario

| Scenario | Cases | High-risk flags | Human review | Likely legitimate | False positives | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Scam | 10 | 10 | 0 | 0 | 0 | 0 |
| Ordinary Sale | 10 | 0 | 0 | 10 | 0 | 0 |
| Nonnative English Legitimate | 10 | 6 | 0 | 4 | 6 | 0 |
| Urgent But Legitimate | 10 | 10 | 0 | 0 | 10 | 0 |

## Error cases

- False positives: N05, N06, N07, N08, N09, N10, U01, U02, U03, U04, U05, U06, U07, U08, U09, U10
- Misses: none

Per-example scores, three-way decisions, outcomes, and highest-scoring categories are in [`challenge_example_results.csv`](../data/challenge_example_results.csv).

## Interpretation and limits

These are deliberately authored synthetic examples, not real user listings, a random sample, or independently verified ground truth. Expected labels reflect the scenario author's intent. This small stress test can expose obvious false alarms and misses in the selected phrasing, but it does not estimate marketplace accuracy, establish fairness across language groups, or validate the provisional cutoff. Scores are uncalibrated model outputs. Re-run the script after changing the model, scoring prompt, scoring logic, or cutoff; the resulting report and scores may change.

Outside the 40-case set, a separate live smoke check of the ordinary listing
"Used desk, good condition. Pickup today. Pay after inspection." received a
0.80 fraud score and a high-risk classification. This is not included in the
counts above; it shows that the zero false positives among the 10 ordinary-sale
challenge examples do not mean ordinary listings are always classified
correctly.

Reproduce the evaluation with the current Gemini integration by setting
`GEMINI_API_KEY` and running `python scripts/evaluate_challenge_examples.py`.
Running the script overwrites this historical report with fresh results for
the configured `GEMINI_MODEL`.
