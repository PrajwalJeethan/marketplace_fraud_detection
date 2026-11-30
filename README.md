# Marketplace Fraud Detection

## Assignment documentation

The [Responsible AI Task 1 write-up](docs/responsible_ai_task1.md) defines the
recommended assignment title, explains the EU Trustworthy AI and human-centred
AI framework choices, maps those principles to the prototype, and discusses
real-world cases, sources, bias origins, evaluation, limitations, and the
presentation structure.

## Project structure

- `app.py` — backward-compatible local development entry point.
- `src/marketplace_fraud_detection/` — installable Python package.
- `src/marketplace_fraud_detection/config.py` — environment settings and constants.
- `src/marketplace_fraud_detection/routes/` — Flask HTTP blueprints.
- `src/marketplace_fraud_detection/services/` — model and asynchronous job services.
- `src/marketplace_fraud_detection/repositories/` — SQLite persistence.
- `src/marketplace_fraud_detection/templates/` and `static/` — browser interface.
- `tests/` — API and behavior tests.

Install the package in a virtual environment with
`python -m pip install -e .`, then run `python app.py`.

## Run the text analysis app

The Flask app classifies listing text using the Gemini API. Set `GEMINI_API_KEY`
in your environment (or your hosting provider's secret settings); the default
model is `gemini-2.5-flash`, configurable with `GEMINI_MODEL`. Gemini processes
the submitted listing text, so do not submit sensitive information. Check
Google's current API terms and quotas before deployment; free-tier availability
and limits may change.
Scores are prompt-generated, uncalibrated judgments, not probabilities or
verified findings. The default model is not trained specifically for
marketplace fraud. For `Buyer:`/`Seller:` conversations, it scores the full
conversation and each turn, then uses the highest fraud-pattern score; this
may increase false positives.

The **Explain result** control offers two on-demand methods: a text-omission
check for up to three sentence/phrase groups, and LIME, which estimates
word-level contributions from perturbed-text scores. LIME uses 12 perturbations
and sends short listings in one compact batched request; long inputs are split
to fit the model context. It reuses the original analysis score and keeps the
model loaded for 10 minutes. These are approximate local explanations, not
causal effects or hidden model reasoning; LIME contributions are not
probabilities.

```bash
python -m pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"
gunicorn app:app
```

Create an API key in [Google AI Studio](https://aistudio.google.com/app/apikey);
never commit it to the repository. For local development, run `python app.py`
instead. The JSON API is `POST /api/analyze` with a body
such as `{"text": "Listing description..."}`. It queues analysis and returns
a job ID; poll `GET /api/analyze/<job_id>` for the uncalibrated `fraud_score`,
coarse label, and highest-scoring fraud-risk categories. Explanations run only when
requested. `POST /api/analyze/<job_id>/explain` accepts
`{"method": "omission"}` (the backward-compatible default) or
`{"method": "lime"}`; poll the same endpoint with `?method=...` for results.

The prototype keeps the human in control: it offers a risk signal only and
does not take action on a listing. Reviewers can record a decision to confirm
the warning, mark the listing legitimate, or escalate it. Review metadata
(model, score, outcome, timestamp, and optional reviewer ID/rationale) is saved
in `instance/review_decisions.sqlite3`; raw listing text is not included. Set
`REVIEW_DB_PATH` to choose another local database path. The demo has no login or
reviewer authentication, so do not use it for real cases or sensitive
identifiers. Review records do not automatically retrain the model. The
separate Yes/No usefulness feedback is saved locally with the analysis job ID.

The prototype also includes a participant evaluation form for 3–5 user or
representative participants. It requests informed consent and records ratings
for understanding, perceived control, appropriate trust, and feedback ease.
Use pseudonymous participant IDs rather than names. `GET /api/evaluation/summary`
returns aggregate results, while `GET /api/evaluation/export.csv` downloads the
study responses and `GET /api/reviews/export.csv` downloads recorded human
decisions. These exports do not include listing text. Participant responses and
review decisions are prototype evidence only; recruiting and obtaining informed
consent remain a researcher responsibility.

Listing text is sent to Google through the Gemini API and is held in server
memory while its async job runs; this app does not write it to disk. Google's
API data handling policies apply. Job records expire after 15 minutes and are
pruned on the next request; without another request, they may remain until the
app restarts. Avoid entering personal information.

Scores strictly above 30% and below 70% are labeled `human_review_required`;
scores at or above 70% are `potentially_fraudulent`. Scores at or below 30% are
`likely_legitimate`. These thresholds are
provisional and have not been calibrated on representative marketplace data.

For Task 1, the design follows a human-centred AI approach: the model provides
an assistive signal, while the user retains the decision. It makes the model
name, fraud-pattern matches, provisional cutoff, and limitations visible.
This is a prototype design rationale, not a claim of formal certification.

A `GET /favicon.ico` 404 in the server log is a separate browser request for a
site icon; it does not indicate that the analysis API failed. The analysis
endpoint accepts `POST` requests, not `GET` requests.

This general-purpose model is not trained specifically on marketplace fraud.
Its score is not a calibrated probability or a measure of accuracy, and it can
make mistakes. Treat results as a first-pass signal, not proof; evaluate and
fine-tune on representative, labeled marketplace listings before relying on
automated decisions. For the assignment evaluation, test with 3-5 users or user
representatives, ask whether they understand the output and feel in control,
and record their actual feedback. Do not present model scores or this app's
automated tests as evidence of user trust or real-world accuracy.

## Synthetic challenge-set evidence

The [challenge examples](data/challenge_examples.csv) contain 40 short,
synthetic listings and conversations covering scams, ordinary sales,
non-native English, and urgent but legitimate wording. The evaluation shown
below is from the earlier local Ollama version:

The checked-in historical Ollama/`qwen2.5:3b` run flagged 16/30
author-labeled legitimate cases
(all 10 urgent cases and 6/10 non-native-English cases) and all 10 authored
scams. These are synthetic stress-test outcomes, not real-world accuracy
estimates. A separate ordinary-listing smoke check also received a 0.80
fraud score; see the full [report](docs/challenge_examples_report.md).

```bash
python scripts/evaluate_challenge_examples.py
```

The script calls the configured Gemini API and regenerates the per-example CSV
and report. The API key must be available as `GEMINI_API_KEY`.

For a free hosting plan, configure `GEMINI_API_KEY` as a secret environment
variable and use `gunicorn app:app` as the start command. Free plans may sleep,
have limited runtime, or use ephemeral storage; the app's in-memory jobs and
local SQLite review database may be lost on restart. Gemini API quotas and
free-tier terms are separate from the hosting plan and may change.

## Get marketplace scam data

The closest Hugging Face match for Facebook Marketplace-style scam detection is
[`useKled/marketplace-scam-listings`](https://huggingface.co/datasets/useKled/marketplace-scam-listings).
It describes labeled screenshots of suspected scam listings from Facebook
Marketplace, Shopee, Lazada, and similar platforms. It is not eBay-specific.

This dataset is gated, and its Hugging Face card states that the data files are
delivered by the provider rather than stored in the repository. Request access
on the dataset page and request a sample from the provider; Hugging Face access
alone may not provide the data files.

Install the downloader dependency and authenticate with an account that has
access:

```bash
python -m pip install -r requirements.txt
hf auth login
python scripts/download_marketplace_data.py
```

Alternatively, set `HF_TOKEN` to a Hugging Face access token. The script
downloads available repository files to `data/marketplace-scam-listings` and
reports clearly if the repository contains only its dataset card. If the
provider supplies the data separately, place those files in that directory.
