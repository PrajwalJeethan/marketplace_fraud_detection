# Marketplace Fraud Detection

A human-centred decision-support prototype that helps people review text for
possible financial-fraud warning signs. It uses a language model served by
[Ollama](https://ollama.com/) to assess messages and listings, but it does not
verify that fraud occurred or make decisions on behalf of a user.

> **Prototype, not a fraud detector.** Results are unvalidated model judgments
and may be wrong. Treat them as a prompt for careful human review, never as
proof that a message is safe or fraudulent. Do not use this project to make
automated decisions or enter sensitive personal information.

## What it does

- Accepts text from marketplace listings, buyer/seller conversations, emails,
  and other financial communications.
- Returns one qualitative assessment:
  - `no_clear_signals` — no clear indicators found; this does not prove safety.
  - `uncertain` — the evidence is incomplete or mixed; human review is advised.
  - `potential_warning_signs` — one or more supported fraud patterns warrant a
    closer look.
- Assesses a buyer/seller conversation as a whole and by speaker turn, then
  shows the most cautionary assessment.
- Can generate an optional, post-hoc explanation with up to three quotes from
  the submitted text. This is not a record of the model's internal reasoning
  and can itself be inaccurate.
- Lets a reviewer record a decision to confirm suspicion, mark a message
  legitimate, or escalate it.
- Includes usefulness feedback and an optional participant usability
  evaluation form, with summary and CSV export endpoints.

The default model tag is `qwen2.5:7b`. The model is not specifically trained
or validated for financial-fraud detection. The app does not automatically
remove listings, contact users, or retrain the model from review feedback.

## Architecture

```mermaid
flowchart LR
    Person[Reviewer / participant] -->|Browser| UI[Flask templates and static assets]
    UI --> Routes[Flask routes and JSON API]
    Routes -->|Validate and queue| Jobs[In-memory job manager]
    Jobs -->|Background task| Service[Model service]
    Service --> Classifier[Ollama classifier]
    Classifier -->|HTTP /api/chat| Ollama[Configured Ollama server]
    Ollama --> Classifier
    Classifier --> Service
    Service --> Jobs
    Jobs --> Routes
    Routes -->|Results and exports| UI
    Routes -->|Review decisions, feedback, usability responses| SQLite[(Local SQLite database)]
    Evaluator[Challenge-set evaluator] --> Classifier
    Evaluator -->|CSV results and Markdown report| Artifacts[data/ and docs/]
```

The analysis request is asynchronous: the API returns a job ID, and the browser
polls for the result. Submitted text is held in the app's memory while a job is
active; it is not saved in the SQLite review database. Text is sent to the
configured Ollama server, so a remote server will receive it. Analysis jobs
expire after 15 minutes and are pruned on a later request; completed jobs can
remain in memory until that pruning happens or the app restarts. Review,
feedback, and participant evaluation metadata are stored locally in SQLite.
Review records do not include the submitted text.

## Get started

### Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/download), with a model available to the Ollama
  server

Create and activate a virtual environment, then install the project:

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the application and download the default model:

```bash
python -m pip install -e .
ollama pull qwen2.5:7b
```

Configure the Ollama endpoint explicitly before starting the app. For a local
Ollama service, use `http://127.0.0.1:11434`:

```powershell
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:OLLAMA_MODEL = "qwen2.5:7b"
python app.py
```

For macOS/Linux:

```bash
export OLLAMA_BASE_URL="http://127.0.0.1:11434"
export OLLAMA_MODEL="qwen2.5:7b"
python app.py
```

The UI is available at <http://127.0.0.1:5000>. `app.py` enables Flask debug
mode for local development, and the prototype has no reviewer authentication;
do not expose it directly to the public internet or use it for real cases.

### Configuration

| Variable | Purpose | Default |
|---|---|---|
| `OLLAMA_BASE_URL` | Base URL of the Ollama server; the app appends `/api/chat`. | A preset value in `src/marketplace_fraud_detection/config.py` (not necessarily local); override it with a local or trusted endpoint. |
| `OLLAMA_MODEL` | Model tag available to that Ollama server. | `qwen2.5:7b` |
| `OLLAMA_API_KEY` | Optional bearer token for an authenticated Ollama proxy. | Unset |
| `REVIEW_DB_PATH` | SQLite file path for review, feedback, and evaluation data. | `instance/review_decisions.sqlite3` |

Keep credentials in environment variables or a secret manager, never in source
code. Use HTTPS for a remote Ollama endpoint and only send text to a service
you trust.

## API

- `POST /api/analyze` — submit `{"text": "..."}`; returns a job ID.
- `GET /api/analyze/<job_id>` — poll for the assessment and supported patterns.
- `POST /api/analyze/<job_id>/explain` — request an LLM-generated post-hoc
  explanation; poll `GET /api/analyze/<job_id>/explain?method=llm`.
- `POST /api/analyze/<job_id>/review` — save a human review decision.
- `POST /api/analyze/<job_id>/feedback` — save usefulness feedback.
- `POST /api/evaluation` — save a consented usability response.
- `GET /api/evaluation/summary` — retrieve aggregate usability and feedback
  results.
- `GET /api/evaluation/export.csv` and `GET /api/reviews/export.csv` — download
  evaluation and human-review records.

For example:

```bash
curl -X POST http://127.0.0.1:5000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"Paste a message or listing here"}'
```

The API limits submitted text to 5,000 characters and keeps at most 20 analysis
jobs at once.

## Testing and build

Install the package and its runtime dependencies, then run the test suite:

```bash
python -m pip install -e .
python -m unittest discover --start-directory tests --verbose
```

The tests mock model responses and do not require a running Ollama server.
Build distributable source and wheel packages with:

```bash
python -m pip install build
python -m build
```

GitHub Actions runs the unit tests and package build on pushes and pull
requests.

## Synthetic challenge examples

The repository includes 40 authored, synthetic examples covering scams,
ordinary sales, non-native English, and urgent but legitimate wording. Run the
evaluator with Ollama available and the selected model pulled:

```bash
python scripts/evaluate_challenge_examples.py
```

This writes per-example results to
[`data/challenge_example_results.csv`](data/challenge_example_results.csv) and
a summary to [`docs/challenge_examples_report.md`](docs/challenge_examples_report.md).
The checked-in outputs may reflect an earlier model or prompt version; rerun
the evaluator to produce results for the current configuration.

This small, synthetic set is not representative production data, independently
verified ground truth, or evidence of real-world accuracy or fairness.

## Project layout

```text
app.py                                      Local development entry point
src/marketplace_fraud_detection/
  routes/                                   Flask pages and API endpoints
  services/                                 Model integration and job management
  repositories/                             SQLite persistence
  templates/ and static/                    Browser interface
scripts/evaluate_challenge_examples.py      Synthetic-set evaluator
tests/                                      Unit and behavior tests
data/                                       Synthetic examples and results
docs/                                       Reports and Responsible AI write-up
```

For the design rationale and framework mapping, see the
[Responsible AI Task 1 write-up](docs/responsible_ai_task1.md).
