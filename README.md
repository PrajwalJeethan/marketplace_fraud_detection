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

The Flask app screens text from emails, SMS/WhatsApp messages, chats,
marketplace listings, invoices, and other financial communications using the
configured Ollama model. It prompts for common financial-fraud signals such as
tax-refund impersonation, phishing, fake payments, investment scams, and
marketplace courier scams. This broader, prompt-based scope does not mean the
model can detect every fraud. By default it uses `qwen2.5:3b`; set
`OLLAMA_MODEL` to another locally installed Ollama model and `OLLAMA_BASE_URL`
if the Ollama service is not at
`http://127.0.0.1:11434`. For an Ollama server behind an Nginx bearer-token
proxy, set `OLLAMA_BASE_URL` to the proxy origin (for example,
`https://ollama.example.com`) and `OLLAMA_API_KEY` to the token. The app adds
`Authorization: Bearer <token>` to its server-to-server Ollama requests. Keep
the token in the application server's environment or secret manager; do not put
it in browser code or commit it to the repository. Use HTTPS between the app
and Nginx.
Qualitative assessments are prompt-generated, unvalidated judgments, not
verified findings. The default model is not specifically trained or validated
as a financial-fraud detector. The app now returns a qualitative assessment:
no clear signals, uncertain (human review recommended), or potential warning
signs. For `Buyer:`/`Seller:` conversations, it assesses the full conversation
and each turn, then shows the most cautionary assessment and supported patterns;
this may increase false positives.

The **Explain result** control requests one on-demand, LLM-generated post-hoc
explanation: a short summary and up to three verbatim quotes from the submitted
text with brief reasons. The explanation is not a faithful record of internal
reasoning and may be wrong, even when its quotes are copied from the input.
Review the original message before making a decision.

```bash
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
python app.py
```

For example, in PowerShell, configure a remote Nginx-proxied Ollama endpoint
before starting the app:

```powershell
$env:OLLAMA_BASE_URL = "https://ollama.example.com"
$env:OLLAMA_API_KEY = "your-bearer-token"
$env:OLLAMA_MODEL = "qwen2.5:3b"
python app.py
```

`OLLAMA_BASE_URL` is the proxy base URL, not the `/api/chat` endpoint; the app
appends `/api/chat` itself.

Install Ollama from <https://ollama.com/download> if it is not already
installed, and ensure its service is running. Open
<http://127.0.0.1:5000>. The JSON API is `POST /api/analyze` with a body
such as `{"text": "Paste an email, message, or listing..."}`. It queues
analysis and returns
a job ID; poll `GET /api/analyze/<job_id>` for the qualitative `assessment`
and any identified `risk_patterns`. Explanations run only when
requested. `POST /api/analyze/<job_id>/explain` accepts
`{"method": "llm"}`; poll the same endpoint with `?method=llm` for results.

The prototype keeps the human in control: it offers a risk signal only and
does not take action on a message, account, or listing. Reviewers can record a
decision to confirm the warning, mark the message legitimate, or escalate it. Review metadata
(model assessment, outcome, timestamp, and optional reviewer ID/rationale) is saved
in `instance/review_decisions.sqlite3`; submitted text is not included. Set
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
decisions. These exports do not include submitted text. Participant responses and
review decisions are prototype evidence only; recruiting and obtaining informed
consent remain a researcher responsibility.

Submitted text is sent to the configured Ollama endpoint, held in this app's
server memory while its async job runs, and not written to disk by this app.
When the Ollama endpoint is remote, that server receives the text. Job records
expire after 15 minutes and are pruned on the next request; without another
request, they may remain until the app restarts. Avoid entering personal information.

The qualitative assessment is a model judgment, not a probability or confirmed
finding. `uncertain` indicates that human review is recommended;
`potential_warning_signs` identifies patterns for closer inspection. The
reviewer makes the final decision.

For Task 1, the design follows a human-centred AI approach: the model provides
an assistive signal, while the user retains the decision. It makes the model
name, qualitative assessment, risk patterns, and limitations visible.
This is a prototype design rationale, not a claim of formal certification.

A `GET /favicon.ico` 404 in the server log is a separate browser request for a
site icon; it does not indicate that the analysis API failed. The analysis
endpoint accepts `POST` requests, not `GET` requests.

This general-purpose model is not trained specifically for financial-fraud
detection. Its assessment is not validated evidence of fraud or safety, and it
can make mistakes. Treat results as a first-pass signal, not proof;
evaluate on representative, labeled examples across channels and scam types
before relying on automated decisions. The included challenge set only tests
synthetic marketplace listings and conversations; it does not validate tax,
banking, investment, or other non-marketplace scam detection. For the assignment
evaluation, test with 3-5 users or user
representatives, ask whether they understand the output and feel in control,
and record their actual feedback. Do not present model labels or this app's
automated tests as evidence of user trust or real-world accuracy.

## Synthetic challenge-set evidence

The [challenge examples](data/challenge_examples.csv) contain 40 short,
synthetic listings and conversations covering scams, ordinary sales,
non-native English, and urgent but legitimate wording. Reproduce the evaluation
with Ollama running:

The checked-in report and per-example CSV are from the previous numeric-score
version and do not describe the current qualitative assessment. No fresh
qualitative run has been recorded yet; see the [report](docs/challenge_examples_report.md)
and rerun the evaluator to produce current results.

```bash
python scripts/evaluate_challenge_examples.py
```

The script calls the configured Ollama service and regenerates the
per-example CSV and report.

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
