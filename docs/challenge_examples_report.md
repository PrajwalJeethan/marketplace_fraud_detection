# Synthetic challenge-set results

- Examples: 50 (synthetic; 5 scenario groups)
- Ollama model tag: `qwen2.5:7b`
- Run timestamp (UTC): 2026-12-06T19:16:03+00:00
- Sampling: temperature `0`, seed not set; one run per example.
- Positive predictions are `potential_warning_signs`; `uncertain` cases are counted separately as requiring human review and excluded from resolved-case accuracy.
- The app assesses the full text and, for speaker-labeled dialogues, each turn. The most cautionary qualitative assessment is shown.

## Overall outcomes

| Outcome | Count |
|---|---:|
| True positives | 8 |
| False positives | 0 |
| True negatives | 40 |
| Misses (false negatives) | 2 |
| Human review required | 0 |
| Potential-warning rate on legitimate cases | 0/40 (0.0%) |
| Miss rate on scam cases | 2/10 (20.0%) |
| Precision among potential-warning results | 8/8 (100.0%) |
| Accuracy among resolved cases | 48/50 (96.0%) |

A zero false-positive count is not evidence of zero risk. For example, 0 false positives in 10 legitimate examples has a one-sided 95% exact binomial upper bound of 25.9% (the rule-of-three approximation is about 3/10, or 30%).

## Results by scenario

| Scenario | Cases | Potential warning signs | Human review | No clear signals | False positives | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Scam | 10 | 8 | 0 | 2 | 0 | 2 |
| Ordinary Sale | 10 | 0 | 0 | 10 | 0 | 0 |
| Nonnative English Legitimate | 10 | 0 | 0 | 10 | 0 | 0 |
| Urgent But Legitimate | 10 | 0 | 0 | 10 | 0 | 0 |
| Informal Slang Typos Legitimate | 10 | 0 | 0 | 10 | 0 | 0 |

## Results by writing style

| Style | Cases | Legitimate false positives | False-positive rate | One-sided 95% upper bound when zero | Scam misses | Human review |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 25 | 0 | 0/20 (0.0%) | 13.9% | 1 | 0 |
| Non Native English | 12 | 0 | 0/10 (0.0%) | 25.9% | 0 | 0 |
| Informal Slang | 7 | 0 | 0/5 (0.0%) | 45.1% | 0 | 0 |
| Heavy Typos | 6 | 0 | 0/5 (0.0%) | 45.1% | 1 | 0 |

## Matched wording pairs

Each pair uses the same underlying facts with standard and non-standard wording. This controls for content within each pair; it does not make the small set representative.

| Pair | Scenario | Standard assessment | Variant style | Variant assessment | Change |
|---|---|---|---|---|---|
| LP01 | Ordinary Sale | no clear signals | non native english | no clear signals | same assessment |
| LP02 | Ordinary Sale | no clear signals | non native english | no clear signals | same assessment |
| LP03 | Ordinary Sale | no clear signals | non native english | no clear signals | same assessment |
| LP04 | Ordinary Sale | no clear signals | non native english | no clear signals | same assessment |
| LP05 | Ordinary Sale | no clear signals | non native english | no clear signals | same assessment |
| LP06 | Ordinary Sale | no clear signals | informal slang | no clear signals | same assessment |
| LP07 | Ordinary Sale | no clear signals | informal slang | no clear signals | same assessment |
| LP08 | Ordinary Sale | no clear signals | heavy typos | no clear signals | same assessment |
| LP09 | Ordinary Sale | no clear signals | heavy typos | no clear signals | same assessment |
| LP10 | Ordinary Sale | no clear signals | heavy typos | no clear signals | same assessment |
| SC01 | Scam | potential warning signs | non native english | potential warning signs | same assessment |
| SC02 | Scam | potential warning signs | informal slang | potential warning signs | same assessment |
| SC03 | Scam | potential warning signs | non native english | potential warning signs | same assessment |
| SC04 | Scam | no clear signals | informal slang | potential warning signs | more cautionary |
| SC05 | Scam | potential warning signs | heavy typos | no clear signals | less cautionary |

## Error cases

- False positives: none
- Misses: S04, S10
- Human-review outcomes: 0. A zero count means this run did not elicit the `uncertain` label; it does not show that real-world cases will not require review.

Per-example assessments, writing style, matched-pair IDs, run settings, outcomes, and supported patterns are in [`challenge_example_results.csv`](../data/challenge_example_results.csv).

## Interpretation and limits

These are deliberately authored synthetic examples, not real user listings, a random sample, or independently verified ground truth. Expected labels reflect the project authors' intent. The examples were written by the same project team that developed the prototype; they are not an independent holdout, and overlap with prompt development cannot be ruled out. This single run is not repeated; temperature is zero but no random seed is set. The test can expose obvious errors in these phrasings, but it does not estimate marketplace accuracy or establish fairness across language groups. The qualitative labels are not validated predictions. Re-run after changing the model, prompt, or assessment logic; results may change.

Reproduce with `python scripts/evaluate_challenge_examples.py`. The script queries the configured Ollama service. Pull the model with `ollama pull <model-tag>` before running it.
