# Marketplace Fraud Detection

A human-centred decision-support prototype that helps people review text for
possible financial-fraud warning signs. It uses a language model served by
[Ollama](https://ollama.com/) to assess messages and listings. Ollama can run
locally or on an Oracle Cloud host behind an Nginx reverse proxy. The model
does not verify that fraud occurred or make decisions on behalf of a user.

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
    Person[Reviewer / participant] -->|Browser| UI[Flask UI]
    UI --> Routes[Flask routes and JSON API]
    Routes -->|Validate and queue| Jobs[In-memory job manager]
    Jobs -->|One background worker| Service[Model service]
    Service --> Classifier[Ollama classifier]
    Classifier -->|HTTPS /api/chat and optional bearer token| Nginx[Oracle Cloud Nginx reverse proxy]
    Nginx -->|Private network or loopback HTTP| Ollama[Ollama service on Oracle Cloud]
    Ollama --> Nginx
    Nginx --> Classifier
    Classifier --> Service
    Service --> Jobs
    Jobs --> Routes
    Routes -->|Results| UI
    Routes -->|Review, feedback, evaluation metadata| Database[(Local SQLite)]
    Evaluator[Challenge-set evaluator] --> Service
    Evaluator -->|CSV results and report| Artifacts[data/ and docs/]
```

The analysis request is asynchronous: the API returns a job ID, and the browser
polls for the result. The Flask app queues analysis through one background
worker, so concurrent users wait in line rather than running model requests in
parallel. Submitted text is held in the app's memory while a job is active; it
is not saved in the SQLite review database. Text is sent to the configured
Ollama endpoint, so the Oracle Cloud host receives it. Analysis jobs expire
after 15 minutes and are pruned on a later request; completed jobs can remain
in memory until that pruning happens or the app restarts. Review, feedback,
and participant evaluation metadata are stored in a local SQLite file. Review records do not
include the submitted text.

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

Install the application:

```bash
python -m pip install -e .
```

### Use Ollama on Oracle Cloud behind Nginx

Install and pull the model on the Oracle Cloud host where Ollama runs:

```bash
ollama pull qwen2.5:7b
```

Configure Nginx to terminate TLS and proxy requests to Ollama on the private
host or loopback interface. For example, these directives belong inside the
appropriate HTTPS `server` and `location` blocks:

```nginx
location / {
    proxy_pass http://127.0.0.1:11434;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header Authorization $http_authorization;
    proxy_connect_timeout 30s;
    proxy_send_timeout 180s;
    proxy_read_timeout 180s;
}
```

This is a proxy example, not a complete internet-facing Nginx configuration:
configure TLS and enforce access control (for example, bearer-token
validation, an allowlist, or a VPN) separately. Forwarding an
`Authorization` header does not by itself authenticate requests. Keep Ollama's
port `11434` private; expose only the protected HTTPS proxy.

Set `OLLAMA_BASE_URL` to the Nginx HTTPS origin, **without** `/api/chat`; the
app adds that path. Set `OLLAMA_API_KEY` only when Nginx is configured to
validate the bearer token. For example, in Windows PowerShell:

```powershell
$env:OLLAMA_BASE_URL = "https://ollama.example.com"
$env:OLLAMA_MODEL = "qwen2.5:7b"
$secureKey = Read-Host "Nginx bearer token" -AsSecureString
$env:OLLAMA_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
python app.py
```

When you stop the app, remove the token from the current shell:

```powershell
Remove-Item Env:OLLAMA_API_KEY
Remove-Variable secureKey
```

For macOS/Linux:

```bash
export OLLAMA_BASE_URL="https://ollama.example.com"
export OLLAMA_MODEL="qwen2.5:7b"
read -rsp "Nginx bearer token: " OLLAMA_API_KEY
export OLLAMA_API_KEY
echo
python app.py
unset OLLAMA_API_KEY
```

Omit the token prompt and `export OLLAMA_API_KEY` if Nginx does not require a
bearer token. After stopping the app, the final command clears the token from
the current shell.

The UI is available at <http://127.0.0.1:5000>. `app.py` enables Flask debug
mode for local development, and the prototype has no reviewer authentication;
do not expose it directly to the public internet or use it for real cases.
For local Ollama instead, set `OLLAMA_BASE_URL` to
`http://127.0.0.1:11434`.

### Configuration

| Variable | Purpose | Default |
|---|---|---|
| `OLLAMA_BASE_URL` | Base URL of Ollama or its Nginx proxy; the app appends `/api/chat`. | A source-configured plain-HTTP address; override it with your local URL or HTTPS Nginx origin. |
| `OLLAMA_MODEL` | Model tag available to that Ollama server. | `qwen2.5:7b` |
| `OLLAMA_API_KEY` | Optional bearer token sent in the `Authorization` header. The proxy must validate it. | Unset |
| `OLLAMA_TIMEOUT_SECONDS` | Maximum wait for each Ollama request. This is currently a code setting, not an environment variable. | 120 seconds |
| `OLLAMA_BATCH_SIZE` | Texts sent in each classification request. This is currently a code setting, not an environment variable. | 4 |
| `REVIEW_DB_PATH` | Local SQLite file path for review and evaluation metadata. | `instance/review_decisions.sqlite3` |

The default client timeout is 120 seconds. Set Nginx's `proxy_read_timeout`
above that (for example, 180 seconds) so Nginx does not return a 504 first. If
the app's 120-second client timeout is reached, increasing only Nginx's timeout
will not make the app wait longer; the Python setting must also be raised.
Reducing `OLLAMA_BATCH_SIZE` to 1 or 2 in `config.py` can reduce per-request
work on a CPU-hosted model, but makes more requests and may increase total run
time. It may not prevent a timeout if one example alone is slow.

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
  results, plus reviewer agreement and override counts and rates by model
  assessment. An override is a human decision that differs from the aligned
  decision for that assessment.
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

## Synthetic fairness challenge examples

The repository includes 50 authored synthetic examples covering scams,
ordinary sales, non-native English, urgent but legitimate messages, and
informal slang or heavy typos. Fifteen matched pairs compare standard and
non-standard wording while keeping the expected label and underlying facts
constant. Run the evaluator with Ollama available and the selected model pulled:

```bash
python scripts/evaluate_challenge_examples.py
```

This writes per-example results to
[`data/challenge_example_results.csv`](data/challenge_example_results.csv) and
a summary to [`docs/challenge_examples_report.md`](docs/challenge_examples_report.md).
The checked-in outputs may reflect an earlier model or prompt version; rerun
the evaluator to produce results for the current configuration. The report
records the model, run time, temperature, and that no seed is set; it is a
single run, not a repeated-trial estimate.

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
