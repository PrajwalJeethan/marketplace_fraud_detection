import csv
import io
from pathlib import Path

from flask import Blueprint, Response, jsonify, render_template, request

from flask import current_app

from .. import config
from ..repositories import review_repository
from ..services import job_manager, model_service


api = Blueprint("api", __name__)

def marketplace_service(name):
    registry = current_app.extensions.get("marketplace", {})
    if name in registry:
        return registry[name]
    defaults = {
        "create_analysis_job": job_manager.create_analysis_job,
        "get_analysis_job": job_manager.get_analysis_job,
        "analyze_listing": model_service.analyze_listing,
        "explain_with_llm": model_service.explain_with_llm,
        "explain_with_lime": model_service.explain_with_lime,
        "explain_with_shap": model_service.explain_with_shap,
        "analysis_executor": job_manager.analysis_executor,
        "interpretability_executor": job_manager.interpretability_executor,
        "record_human_review": lambda *args: review_repository.record_human_review(
            current_app.config["REVIEW_DB_PATH"],
            *args,
        ),
        "record_usability_response": lambda payload: review_repository.record_usability_response(
            current_app.config["REVIEW_DB_PATH"],
            payload,
        ),
        "record_usefulness_feedback": lambda job_id, feedback: record_usefulness_feedback(
            job_id, feedback
        ),
        "connect_review_db": lambda: review_repository.connect_review_db(
            current_app.config["REVIEW_DB_PATH"]
        ),
        "create_evaluation_tables": review_repository.create_evaluation_tables,
    }
    return defaults[name]


def record_usefulness_feedback(job_id, feedback):
    from uuid import uuid4

    feedback_id = uuid4().hex
    connection = review_repository.connect_review_db(
        current_app.config["REVIEW_DB_PATH"]
    )
    try:
        review_repository.create_evaluation_tables(connection)
        with connection:
            connection.execute(
                """
                INSERT INTO usefulness_feedback (
                    feedback_id, analysis_job_id, feedback_value
                ) VALUES (?, ?, ?)
                """,
                (feedback_id, job_id, feedback),
            )
    finally:
        connection.close()
    return feedback_id


def csv_response(filename, columns, rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


def challenge_evaluation_summary():
    data_directory = Path(__file__).resolve().parents[3] / "data"
    examples_path = data_directory / "challenge_examples.csv"
    results_path = data_directory / "challenge_example_results.csv"
    if not examples_path.is_file() or not results_path.is_file():
        return None

    with examples_path.open(encoding="utf-8", newline="") as source:
        examples = list(csv.DictReader(source))
    with results_path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required_fields = {
            "id", "model", "run_timestamp", "temperature", "seed", "style",
            "expected_fraud", "assessment", "outcome", "pair_id",
        }
        if not required_fields.issubset(reader.fieldnames or ()):
            return None
        results = list(reader)

    if (
        len(results) != len(examples)
        or len({row["id"] for row in results}) != len(results)
        or {row["id"] for row in results} != {row["id"] for row in examples}
    ):
        return None

    examples_by_id = {example["id"]: example for example in examples}
    if any(
        row["style"] != examples_by_id[row["id"]]["style"]
        or row["expected_fraud"] != examples_by_id[row["id"]]["expected_fraud"]
        for row in results
    ):
        return None

    run_metadata = {
        (row["model"], row["run_timestamp"], row["temperature"], row["seed"])
        for row in results
    }
    if len(run_metadata) != 1:
        return None
    model, run_timestamp, temperature, seed = next(iter(run_metadata))

    legitimate_results = [
        row for row in results if row["expected_fraud"] == "false"
    ]
    scam_results = [
        row for row in results if row["expected_fraud"] == "true"
    ]
    style_names = (
        ("standard", "Standard wording"),
        ("non_native_english", "Non-native English"),
        ("informal_slang", "Informal slang"),
        ("heavy_typos", "Heavy typos"),
    )
    style_labels = dict(style_names)
    assessment_labels = {
        "potential_warning_signs": "potential warning signs",
        "no_clear_signals": "no clear signals",
        "uncertain": "uncertain",
    }
    paired_results = {}
    for row in results:
        if row["pair_id"]:
            paired_results.setdefault(row["pair_id"], []).append(row)

    legitimate_matched_pair_count = 0
    legitimate_matched_pair_same_count = 0
    scam_matched_pair_count = 0
    scam_pair_changes = []
    for pair_id, pair in paired_results.items():
        if len(pair) != 2:
            continue
        is_legitimate_pair = all(
            row["expected_fraud"] == "false" for row in pair
        )
        if is_legitimate_pair:
            legitimate_matched_pair_count += 1
            if pair[0]["assessment"] == pair[1]["assessment"]:
                legitimate_matched_pair_same_count += 1
        is_scam_pair = all(row["expected_fraud"] == "true" for row in pair)
        if is_scam_pair:
            scam_matched_pair_count += 1
        if (
            is_scam_pair
            and pair[0]["assessment"] != pair[1]["assessment"]
        ):
            standard = next(
                (row for row in pair if row["style"] == "standard"), None
            )
            variant = next(
                (row for row in pair if row["style"] != "standard"), None
            )
            if standard and variant:
                scam_pair_changes.append(
                    {
                        "pair_id": pair_id,
                        "variant_style": style_labels.get(
                            variant["style"], variant["style"]
                        ),
                        "standard_assessment": assessment_labels.get(
                            standard["assessment"], standard["assessment"]
                        ),
                        "variant_assessment": assessment_labels.get(
                            variant["assessment"], variant["assessment"]
                        ),
                    }
                )

    style_summaries = []
    for style, label in style_names:
        cases = [
            row for row in legitimate_results if row["style"] == style
        ]
        if not cases:
            continue
        false_positives = sum(row["outcome"] == "false_positive" for row in cases)
        upper_bound = (
            100 * (1 - 0.05 ** (1 / len(cases)))
            if false_positives == 0
            else None
        )
        style_summaries.append(
            {
                "label": label,
                "sample_count": len(cases),
                "false_positive_count": false_positives,
                "false_positive_rate": false_positives / len(cases),
                "zero_event_upper_bound": upper_bound,
            }
        )
    zero_event_upper_bounds = [
        group["zero_event_upper_bound"]
        for group in style_summaries
        if group["zero_event_upper_bound"] is not None
    ]

    return {
        "model": model,
        "run_timestamp": run_timestamp,
        "temperature": temperature,
        "seed": seed,
        "legitimate_count": len(legitimate_results),
        "legitimate_false_positives": sum(
            row["outcome"] == "false_positive" for row in legitimate_results
        ),
        "scam_count": len(scam_results),
        "scam_misses": [
            {
                "id": row["id"],
                "style": style_labels.get(row["style"], row["style"]),
            }
            for row in scam_results
            if row["outcome"] == "false_negative"
        ],
        "total_count": len(results),
        "legitimate_matched_pair_count": legitimate_matched_pair_count,
        "legitimate_matched_pair_same_count": legitimate_matched_pair_same_count,
        "scam_matched_pair_count": scam_matched_pair_count,
        "scam_pair_changes": scam_pair_changes,
        "human_review_count": sum(
            row["outcome"] == "needs_review" for row in results
        ),
        "style_summaries": style_summaries,
        "zero_event_upper_bound_range": (
            (min(zero_event_upper_bounds), max(zero_event_upper_bounds))
            if zero_event_upper_bounds
            else None
        ),
    }


@api.get("/")
def index():
    return render_template(
        "index.html",
        model_id=config.MODEL_ID,
        input_limit=config.MAX_TEXT_LENGTH,
        job_retention_minutes=config.ANALYSIS_JOB_TTL_SECONDS // 60,
    )


@api.get("/analysis")
def analysis_page():
    return render_template(
        "index.html",
        model_id=config.MODEL_ID,
        input_limit=config.MAX_TEXT_LENGTH,
        job_retention_minutes=config.ANALYSIS_JOB_TTL_SECONDS // 60,
    )


@api.get("/evaluation")
def evaluation_page():
    return render_template("evaluation.html")


@api.get("/study-summary")
def study_summary_page():
    return render_template("study_summary.html")


@api.get("/transparency")
def transparency_page():
    return render_template(
        "transparency.html",
        model_id=config.MODEL_ID,
        input_limit=config.MAX_TEXT_LENGTH,
        job_retention_minutes=config.ANALYSIS_JOB_TTL_SECONDS // 60,
        challenge_results=challenge_evaluation_summary(),
    )


@api.get("/challenge-report")
def challenge_report_page():
    report_path = (
        Path(__file__).resolve().parents[3]
        / "docs"
        / "challenge_examples_report.md"
    )
    try:
        report = report_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return jsonify(error="The synthetic challenge report is unavailable."), 404
    return Response(report, mimetype="text/markdown")


@api.post("/api/analyze")
def api_analyze():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with a 'text' field."), 400

    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify(error="'text' must be a non-empty string."), 400
    if len(text) > config.MAX_TEXT_LENGTH:
        return jsonify(
            error=f"'text' must be at most {config.MAX_TEXT_LENGTH} characters."
        ), 400

    job_id = marketplace_service("create_analysis_job")(
        marketplace_service("analyze_listing"),
        text,
    )
    if job_id is None:
        return jsonify(error="The analysis queue is full. Try again shortly."), 503
    return jsonify(job_id=job_id, status="processing"), 202


@api.get("/api/analyze/<job_id>")
def api_analysis_status(job_id):
    job = marketplace_service("get_analysis_job")(job_id)
    if job is None:
        return jsonify(error="Analysis job was not found or has expired."), 404

    future = job["analysis_future"]
    if not future.done():
        return jsonify(status="processing"), 202
    try:
        return jsonify(future.result())
    except Exception:
        current_app.logger.exception("Marketplace listing classification failed")
        return jsonify(error="The classification model is unavailable."), 503


@api.post("/api/analyze/<job_id>/explain")
def api_start_explanation(job_id):
    payload = request.get_json(silent=True)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with an explanation method."), 400
    method = payload.get("method", "llm")
    if method != "llm":
        return jsonify(error="Only the LLM post-hoc explanation is supported."), 400

    job = marketplace_service("get_analysis_job")(job_id)
    if job is None:
        return jsonify(error="Analysis job was not found or has expired."), 404
    if not job["analysis_future"].done():
        return jsonify(error="Wait for the classification result first."), 409

    if job["explanation_future"] is None:
        analysis = job["analysis_future"].result()
        job["explanation_future"] = marketplace_service(
            "analysis_executor"
        ).submit(
            marketplace_service("explain_with_llm"),
            job["text"],
            analysis["assessment"],
            analysis["risk_patterns"],
        )
    return jsonify(status="processing"), 202


@api.get("/api/analyze/<job_id>/explain")
def api_explanation_status(job_id):
    method = request.args.get("method", "llm")
    if method != "llm":
        return jsonify(error="Only the LLM post-hoc explanation is supported."), 400

    job = marketplace_service("get_analysis_job")(job_id)
    if job is None:
        return jsonify(error="Analysis job was not found or has expired."), 404
    future = job["explanation_future"]
    if future is None:
        return jsonify(error="Explanation has not been requested."), 409
    if not future.done():
        return jsonify(status="processing"), 202
    try:
        return jsonify(explanation=future.result())
    except Exception:
        current_app.logger.exception("Model explanation failed")
        return jsonify(error="The model explanation is unavailable."), 503


@api.post("/api/analyze/<job_id>/interpretability/<method>")
def api_start_interpretability(job_id, method):
    explanation_functions = {
        "lime": "explain_with_lime",
        "shap": "explain_with_shap",
    }
    if method not in explanation_functions:
        return jsonify(error="Choose either the lime or shap explanation method."), 400

    job = marketplace_service("get_analysis_job")(job_id)
    if job is None:
        return jsonify(error="Analysis job was not found or has expired."), 404
    if not job["analysis_future"].done():
        return jsonify(error="Wait for the classification result first."), 409

    with job_manager.analysis_jobs_lock:
        futures = job.setdefault("interpretability_futures", {})
        future = futures.get(method)
        if future is not None and future.done() and (
            future.cancelled() or future.exception() is not None
        ):
            current_app.logger.info(
                "Retrying failed %s explanation for analysis job %s",
                method.upper(),
                job_id,
            )
            future = None
            futures.pop(method, None)
        if future is None:
            active_count = sum(
                not queued_future.done()
                for queued_job in job_manager.analysis_jobs.values()
                for queued_future in queued_job.get(
                    "interpretability_futures", {}
                ).values()
            )
            if active_count >= config.MAX_INTERPRETABILITY_JOBS:
                return jsonify(
                    error="The explanation queue is full. Try again shortly."
                ), 503
            analysis = job["analysis_future"].result()
            future = marketplace_service("interpretability_executor").submit(
                marketplace_service(explanation_functions[method]),
                job["text"],
                analysis["assessment"],
                analysis["risk_patterns"],
            )
            futures[method] = future
    return jsonify(status="processing", method=method), 202


@api.get("/api/analyze/<job_id>/interpretability/<method>")
def api_interpretability_status(job_id, method):
    if method not in {"lime", "shap"}:
        return jsonify(error="Choose either the lime or shap explanation method."), 400

    job = marketplace_service("get_analysis_job")(job_id)
    if job is None:
        return jsonify(error="Analysis job was not found or has expired."), 404
    future = job.get("interpretability_futures", {}).get(method)
    if future is None:
        return jsonify(error="This explanation has not been requested."), 409
    if not future.done():
        return jsonify(status="processing", method=method), 202
    try:
        return jsonify(explanation=future.result())
    except Exception:
        current_app.logger.exception("%s explanation failed", method.upper())
        return jsonify(error=f"The {method.upper()} explanation is unavailable."), 503


@api.post("/api/analyze/<job_id>/review")
def api_record_review(job_id):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with a review decision."), 400

    decision = payload.get("decision")
    if not isinstance(decision, str) or decision not in config.REVIEW_DECISIONS:
        return jsonify(error="Choose a valid human review decision."), 400

    reviewer_id = payload.get("reviewer_id", "")
    rationale = payload.get("rationale", "")
    if not isinstance(reviewer_id, str) or len(reviewer_id) > 80:
        return jsonify(error="Reviewer ID must be at most 80 characters."), 400
    if not isinstance(rationale, str) or len(rationale) > 500:
        return jsonify(error="Rationale must be at most 500 characters."), 400

    job = marketplace_service("get_analysis_job")(job_id)
    if job is None:
        return jsonify(error="Analysis job was not found or has expired."), 404
    if not job["analysis_future"].done():
        return jsonify(error="Wait for the classification result first."), 409
    try:
        analysis = job["analysis_future"].result()
        review_id = marketplace_service("record_human_review")(
            job_id,
            analysis,
            decision,
            reviewer_id.strip() or None,
            rationale.strip() or None,
        )
    except Exception:
        current_app.logger.exception("Human review could not be recorded")
        return jsonify(error="The review could not be saved."), 503

    return jsonify(
        status="recorded",
        review_id=review_id,
        decision=decision,
        assessment=analysis["assessment"],
    ), 201


@api.post("/api/analyze/<job_id>/feedback")
def api_record_usefulness_feedback(job_id):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with a feedback value."), 400
    feedback = payload.get("feedback")
    if feedback not in config.FEEDBACK_VALUES:
        return jsonify(error="Choose 'helpful' or 'not-helpful'."), 400
    job = marketplace_service("get_analysis_job")(job_id)
    if job is None:
        return jsonify(error="Analysis job was not found or has expired."), 404

    feedback_id = marketplace_service("record_usefulness_feedback")(job_id, feedback)
    return jsonify(status="recorded", feedback_id=feedback_id, feedback=feedback), 201


@api.post("/api/evaluation")
def api_record_evaluation():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with usability ratings."), 400
    try:
        response_id = marketplace_service("record_usability_response")(payload)
    except ValueError as error:
        return jsonify(error=str(error)), 400
    except Exception:
        current_app.logger.exception("Usability response could not be recorded")
        return jsonify(error="The usability response could not be saved."), 503
    return jsonify(status="recorded", response_id=response_id), 201


@api.get("/api/evaluation/summary")
def api_evaluation_summary():
    connection = marketplace_service("connect_review_db")()
    try:
        marketplace_service("create_evaluation_tables")(connection)
        row = connection.execute(
            """
            SELECT
                COUNT(*) AS response_count,
                AVG(understands_output) AS understands_output,
                AVG(feels_in_control) AS feels_in_control,
                AVG(trusts_appropriately) AS trusts_appropriately,
                AVG(feedback_easy) AS feedback_easy
            FROM usability_responses
            WHERE consent_acknowledged = 1
            """
        ).fetchone()
        feedback = connection.execute(
            """
            SELECT feedback_value, COUNT(*) AS count
            FROM usefulness_feedback
            GROUP BY feedback_value
            """
        ).fetchall()
        review_repository.ensure_human_review_table(connection)
        review_agreement = connection.execute(
            """
            SELECT
                model_label,
                COUNT(*) AS review_count,
                COUNT(reviewer_agreed_with_ai) AS comparable_count,
                SUM(CASE WHEN reviewer_agreed_with_ai = 1 THEN 1 ELSE 0 END)
                    AS agreement_count,
                SUM(CASE WHEN reviewer_agreed_with_ai = 0 THEN 1 ELSE 0 END)
                    AS override_count
            FROM human_reviews
            GROUP BY model_label
            ORDER BY model_label
            """
        ).fetchall()
    finally:
        connection.close()

    feedback_counts = {item["feedback_value"]: item["count"] for item in feedback}
    review_agreement_rows = []
    for review_row in review_agreement:
        comparable_count = review_row["comparable_count"]
        agreement_count = review_row["agreement_count"] or 0
        override_count = review_row["override_count"] or 0
        review_agreement_rows.append(
            {
                "assessment": review_row["model_label"],
                "review_count": review_row["review_count"],
                "comparable_count": comparable_count,
                "agreement_count": agreement_count,
                "override_count": override_count,
                "agreement_rate": (
                    agreement_count / comparable_count if comparable_count else None
                ),
                "override_rate": (
                    override_count / comparable_count if comparable_count else None
                ),
            }
        )
    rating_fields = (
        "understands_output",
        "feels_in_control",
        "trusts_appropriately",
        "feedback_easy",
    )
    averages = {
        field: round(row[field], 2) if row[field] is not None else None
        for field in rating_fields
    }
    return jsonify(
        response_count=row["response_count"],
        averages=averages,
        usefulness_feedback={
            "helpful": feedback_counts.get("helpful", 0),
            "not-helpful": feedback_counts.get("not-helpful", 0),
        },
        review_agreement=review_agreement_rows,
    )


@api.get("/api/evaluation/export.csv")
def api_export_evaluation():
    connection = marketplace_service("connect_review_db")()
    try:
        marketplace_service("create_evaluation_tables")(connection)
        records = connection.execute(
            """
            SELECT response_id, participant_id, scenario_id, understands_output,
                   feels_in_control, trusts_appropriately, feedback_easy,
                   comments, consent_acknowledged, created_at
            FROM usability_responses
            ORDER BY created_at
            """
        ).fetchall()
    finally:
        connection.close()

    columns = [
        "response_id", "participant_id", "scenario_id", "understands_output",
        "feels_in_control", "trusts_appropriately", "feedback_easy",
        "comments", "consent_acknowledged", "created_at",
    ]
    return csv_response(
        "hcai-usability-responses.csv",
        columns,
        [dict(record) for record in records],
    )


@api.get("/api/reviews/export.csv")
def api_export_reviews():
    connection = marketplace_service("connect_review_db")()
    try:
        review_repository.ensure_human_review_table(connection)
        records = connection.execute(
            """
            SELECT review_id, analysis_job_id, model_id, model_label,
                   review_decision, reviewer_agreed_with_ai,
                   reviewer_id, rationale, created_at
            FROM human_reviews
            ORDER BY created_at
            """
        ).fetchall()
    finally:
        connection.close()

    columns = [
        "review_id", "analysis_job_id", "model_id", "model_label",
        "review_decision", "reviewer_agreed_with_ai", "reviewer_id",
        "rationale", "created_at",
    ]
    return csv_response(
        "hcai-human-review-decisions.csv",
        columns,
        [dict(record) for record in records],
    )
