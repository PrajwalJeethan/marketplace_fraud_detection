import os
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from concurrent.futures import Future
from unittest.mock import Mock, patch

import app as marketplace_app
from marketplace_fraud_detection.repositories import review_repository


class ImmediateExecutor:
    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        return future


def classifier_with(assessment, risk_patterns=()):
    classifier = Mock()
    classifier.score_texts.return_value = [
        {"assessment": assessment, "risk_patterns": list(risk_patterns)}
    ]
    return classifier


class MarketplaceAppTests(unittest.TestCase):
    def setUp(self):
        marketplace_app.app.config["TESTING"] = True
        self.client = marketplace_app.app.test_client()
        with marketplace_app.analysis_jobs_lock:
            marketplace_app.analysis_jobs.clear()
        self.executor_patch = patch.object(
            marketplace_app, "analysis_executor", ImmediateExecutor()
        )
        self.executor_patch.start()
        self.interpretability_executor_patch = patch.object(
            marketplace_app, "interpretability_executor", ImmediateExecutor()
        )
        self.interpretability_executor_patch.start()
        self.review_directory = tempfile.TemporaryDirectory()
        self.review_db_patch = patch.object(
            marketplace_app,
            "REVIEW_DB_PATH",
            os.path.join(self.review_directory.name, "review_decisions.sqlite3"),
        )
        self.review_db_patch.start()

    def tearDown(self):
        self.review_db_patch.stop()
        self.review_directory.cleanup()
        self.interpretability_executor_patch.stop()
        self.executor_patch.stop()

    def analyze(self, text):
        queued = self.client.post("/api/analyze", json={"text": text})
        self.assertEqual(queued.status_code, 202)
        self.assertEqual(queued.json["status"], "processing")
        return self.client.get(f"/api/analyze/{queued.json['job_id']}")

    def test_homepage_renders_listing_form(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Financial Scam Risk Review", response.data)
        self.assertIn(b"does not write raw text to disk", response.data)
        self.assertIn(b"data-feedback", response.data)
        self.assertIn(b"Explain result", response.data)
        self.assertNotIn(b"Scores above", response.data)
        self.assertNotIn(b"Warning label cutoff", response.data)
        self.assertNotIn(b"first analysis may take longer", response.data)
        self.assertIn(b"LLM-generated post-hoc explanation", response.data)
        self.assertIn(b"LIME", response.data)
        self.assertIn(b"SHAP", response.data)
        self.assertNotIn(b"Text omission", response.data)
        self.assertIn(b"human review recommended", response.data)
        self.assertNotIn(b"fraud-risk score", response.data)
        self.assertNotIn(b"score:", response.data)
        self.assertIn(b"Transparency and data use", response.data)
        self.assertIn(marketplace_app.MODEL_ID.encode(), response.data)
        self.assertIn(b"held in this app's server memory", response.data)
        self.assertIn(b"Human review decision", response.data)
        self.assertIn(b"Record human decision", response.data)
        self.assertIn(b"Optional model-attribution tools", response.data)
        self.assertIn(b"independent evidence", response.data)
        self.assertIn(
            b'id="escalation-tools" class="escalation-tools" hidden',
            response.data,
        )

    def test_transparency_page_describes_affected_groups_and_links_challenge_evidence(self):
        response = self.client.get("/transparency")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Fairness and bias", response.data)
        self.assertIn(b"Non-native English", response.data)
        self.assertIn(b"Informal slang", response.data)
        self.assertIn(b"/challenge-report", response.data)
        self.assertIn(b"0/40 legitimate examples", response.data)
        self.assertIn(b"Non-native English 0/10", response.data)
        self.assertIn(b"45.1%", response.data)
        self.assertIn(b"cases were marked uncertain", response.data)
        self.assertIn(b"10/10 legitimate pairs", response.data)
        self.assertIn(b"2/5", response.data)

    def test_challenge_report_route_serves_the_current_report(self):
        response = self.client.get("/challenge-report")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "text/markdown")
        self.assertIn(b"Synthetic challenge-set results", response.data)

    def test_evaluation_page_renders_required_five_point_radio_groups(self):
        response = self.client.get("/evaluation")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data.count(b'type="radio"'), 20)
        self.assertNotIn(
            b"Obtain informed consent before participants enter a response.",
            response.data,
        )
        self.assertNotIn(b"Participant ID", response.data)
        self.assertNotIn(b"Scenario ID", response.data)
        self.assertNotIn(b"Download usability CSV", response.data)
        self.assertNotIn(b"Download human-review CSV", response.data)
        for field in (
            b"understands_output",
            b"feels_in_control",
            b"trusts_appropriately",
            b"feedback_easy",
        ):
            self.assertEqual(response.data.count(b'name="' + field + b'"'), 5)
        self.assertNotIn(b'type="number"', response.data)

    def test_analysis_returns_qualitative_assessment_and_patterns(self):
        mock_classifier = classifier_with(
            "potential_warning_signs",
            (
                "a potentially fraudulent financial message, email, chat, or online listing",
                "advance payment scam",
            ),
        )
        with patch.object(marketplace_app, "get_classifier", return_value=mock_classifier):
            response = self.analyze("Pay outside the platform; urgent cash only.")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["assessment"], "potential_warning_signs")
        self.assertEqual(response.json["risk_patterns"], [
            "a potentially fraudulent financial message, email, chat, or online listing",
            "advance payment scam",
        ])
        self.assertIn("not a verified fraud finding", response.json["disclaimer"])
        self.assertNotIn("buyer/seller", response.json["disclaimer"])
        self.assertNotIn("explanation", response.json)
        self.assertNotIn("model_influence", response.json)
        self.assertNotIn("fraud_score", response.json)
        self.assertNotIn("threshold", response.json)

    def test_analysis_returns_legitimate_label(self):
        mock_classifier = classifier_with("no_clear_signals")
        with patch.object(marketplace_app, "get_classifier", return_value=mock_classifier):
            response = self.analyze("Collection only, payment on pickup.")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["assessment"], "no_clear_signals")
        self.assertEqual(response.json["risk_patterns"], [])
        self.assertNotIn("explanation", response.json)

    def test_analysis_assesses_speaker_turns_and_uses_most_cautionary_result(self):
        conversation = (
            "Buyer: Hi, is the laptop available?\n"
            "Seller: Yes.\n"
            "Buyer: Please pay a refundable insurance fee by bank transfer."
        )
        fee_label = marketplace_app.FRAUD_LABELS[-1]
        classifier_inputs = []

        def score_texts(texts):
            classifier_inputs.extend(texts)
            results = []
            for text in texts:
                if "refundable insurance fee" in text:
                    results.append({
                        "assessment": "potential_warning_signs",
                        "risk_patterns": [fee_label],
                    })
                else:
                    results.append({
                        "assessment": "no_clear_signals",
                        "risk_patterns": [],
                    })
            return results

        mock_classifier = Mock()
        mock_classifier.score_texts.side_effect = score_texts
        result = marketplace_app.analyze_listing(conversation, mock_classifier)

        self.assertIn(conversation, classifier_inputs)
        self.assertIn(
            "Buyer: Please pay a refundable insurance fee by bank transfer.",
            classifier_inputs,
        )
        self.assertEqual(result["assessment"], "potential_warning_signs")
        self.assertEqual(result["risk_patterns"], [fee_label])

    def test_assessments_have_no_numeric_threshold_policy(self):
        cases = (
            ("no_clear_signals", "no_clear_signals"),
            ("uncertain", "uncertain"),
            ("potential_warning_signs", "potential_warning_signs"),
        )
        for assessment, expected in cases:
            with self.subTest(assessment=assessment):
                mock_classifier = classifier_with(
                    assessment,
                    ["advance payment scam"]
                    if assessment == "potential_warning_signs"
                    else [],
                )
                with patch.object(
                    marketplace_app, "get_classifier", return_value=mock_classifier
                ):
                    response = self.analyze("A marketplace listing description.")

                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["assessment"], expected)
                self.assertNotIn("fraud_score", response.json)
                self.assertNotIn("threshold", response.json)

    def test_model_explanation_runs_only_after_explain_is_requested(self):
        mock_classifier = classifier_with(
            "potential_warning_signs", ["advance payment scam"]
        )
        explanation = {
            "available": True,
            "method": "LLM-generated post-hoc explanation",
            "assessment": "potential_warning_signs",
            "summary": "The text asks for an upfront deposit.",
            "evidence": [
                {"quote": "Pay a deposit", "reason": "It requests payment in advance."}
            ],
        }
        listing = "Pay a deposit. Collection only."

        with (
            patch.object(marketplace_app, "get_classifier", return_value=mock_classifier),
            patch.object(marketplace_app, "explain_with_llm", return_value=explanation) as explain,
        ):
            queued = self.client.post("/api/analyze", json={"text": listing})
            result = self.client.get(f"/api/analyze/{queued.json['job_id']}")

            self.assertEqual(result.status_code, 200)
            self.assertNotIn("explanation", result.json)
            explain.assert_not_called()

            started = self.client.post(
                f"/api/analyze/{queued.json['job_id']}/explain",
                json={"method": "llm"},
            )
            explanation_response = self.client.get(
                f"/api/analyze/{queued.json['job_id']}/explain"
            )

        self.assertEqual(started.status_code, 202)
        self.assertEqual(explanation_response.status_code, 200)
        self.assertEqual(explanation_response.json["explanation"], explanation)
        explain.assert_called_once_with(
            listing,
            "potential_warning_signs",
            ["advance payment scam"],
        )

    def test_invalid_explanation_method_is_rejected(self):
        for method in ("unknown", "omission", "lime"):
            with self.subTest(method=method):
                response = self.client.post(
                    "/api/analyze/not-a-job/explain",
                    json={"method": method},
                )
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.json)

    def test_lime_and_shap_are_queued_and_polled_as_optional_attributions(self):
        listing = "Pay a deposit before collection."
        lime_result = {
            "method": "LIME local text explanation",
            "assessment": "potential_warning_signs",
            "features": [{"text": "deposit", "weight": 0.4, "direction": "supports this assessment"}],
            "limitation": "Approximate attribution, not evidence.",
        }
        shap_result = {
            "method": "SHAP local text attribution",
            "assessment": "potential_warning_signs",
            "features": [{"text": "deposit", "weight": 0.3, "direction": "supports this assessment"}],
            "limitation": "Approximate attribution, not evidence.",
        }
        mock_classifier = classifier_with(
            "potential_warning_signs", ["advance payment scam"]
        )

        with (
            patch.object(marketplace_app, "get_classifier", return_value=mock_classifier),
            patch.object(marketplace_app, "explain_with_lime", return_value=lime_result) as lime,
            patch.object(marketplace_app, "explain_with_shap", return_value=shap_result) as shap,
        ):
            queued = self.client.post("/api/analyze", json={"text": listing})
            self.client.get(f"/api/analyze/{queued.json['job_id']}")
            responses = {}
            for method, expected in (("lime", lime_result), ("shap", shap_result)):
                started = self.client.post(
                    f"/api/analyze/{queued.json['job_id']}/interpretability/{method}"
                )
                result = self.client.get(
                    f"/api/analyze/{queued.json['job_id']}/interpretability/{method}"
                )
                responses[method] = (started, result, expected)

        for method, (started, result, expected) in responses.items():
            with self.subTest(method=method):
                self.assertEqual(started.status_code, 202)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json["explanation"], expected)
        lime.assert_called_once_with(listing, "potential_warning_signs", ["advance payment scam"])
        shap.assert_called_once_with(listing, "potential_warning_signs", ["advance payment scam"])

    def test_interpretability_status_reports_processing(self):
        pending_future = Future()
        mock_classifier = classifier_with("uncertain")
        with (
            patch.object(marketplace_app, "get_classifier", return_value=mock_classifier),
            patch.object(marketplace_app, "explain_with_lime"),
            patch.object(
                marketplace_app.interpretability_executor,
                "submit",
                return_value=pending_future,
            ),
        ):
            queued = self.client.post("/api/analyze", json={"text": "A message."})
            self.client.get(f"/api/analyze/{queued.json['job_id']}")
            started = self.client.post(
                f"/api/analyze/{queued.json['job_id']}/interpretability/lime"
            )
            status = self.client.get(
                f"/api/analyze/{queued.json['job_id']}/interpretability/lime"
            )

        self.assertEqual(started.status_code, 202)
        self.assertEqual(status.status_code, 202)
        self.assertEqual(status.json["status"], "processing")

    def test_job_is_not_pruned_while_interpretability_is_running(self):
        job_id = marketplace_app.create_analysis_job(lambda text: {}, "A message.")
        job = marketplace_app.get_analysis_job(job_id)
        pending_future = Future()
        job["interpretability_futures"]["lime"] = pending_future
        job["created_at"] = (
            time.monotonic() - marketplace_app.ANALYSIS_JOB_TTL_SECONDS - 1
        )

        marketplace_app.prune_analysis_jobs()

        self.assertIs(marketplace_app.get_analysis_job(job_id), job)
        pending_future.set_result({"features": []})
        marketplace_app.prune_analysis_jobs()
        self.assertIsNone(marketplace_app.get_analysis_job(job_id))

    def test_invalid_interpretability_method_is_rejected(self):
        response = self.client.post(
            "/api/analyze/not-a-job/interpretability/unknown"
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.json)

    def test_human_review_persists_decision_without_listing_text(self):
        listing = "Private listing text is not part of the review record."
        mock_classifier = classifier_with("uncertain")
        with patch.object(marketplace_app, "get_classifier", return_value=mock_classifier):
            queued = self.client.post("/api/analyze", json={"text": listing})
            analysis_response = self.client.get(
                f"/api/analyze/{queued.json['job_id']}"
            )
            review_response = self.client.post(
                f"/api/analyze/{queued.json['job_id']}/review",
                json={
                    "decision": "marked_legitimate",
                    "reviewer_id": "reviewer-01",
                    "rationale": "Manual review found no suspicious payment request.",
                },
            )

        self.assertEqual(analysis_response.status_code, 200)
        self.assertEqual(review_response.status_code, 201)
        self.assertEqual(review_response.json["status"], "recorded")
        self.assertEqual(review_response.json["assessment"], "uncertain")
        self.assertNotIn("fraud_score", review_response.json)
        with closing(sqlite3.connect(marketplace_app.REVIEW_DB_PATH)) as connection:
            schema = connection.execute("PRAGMA table_info(human_reviews)").fetchall()
            columns = {row[1] for row in schema}
            score_column = next(row for row in schema if row[1] == "fraud_score")
            record = connection.execute(
                "SELECT review_decision, reviewer_id, rationale, fraud_score, "
                "reviewer_agreed_with_ai "
                "FROM human_reviews"
            ).fetchone()

        self.assertIn("fraud_score", columns)
        self.assertEqual(score_column[3], 0)
        self.assertNotIn("listing_text", columns)
        self.assertNotIn("text", columns)
        self.assertEqual(
            record,
            (
                "marked_legitimate",
                "reviewer-01",
                "Manual review found no suspicious payment request.",
                None,
                0,
            ),
        )

    def test_existing_required_score_is_migrated_without_losing_review(self):
        connection = review_repository.connect_review_db(marketplace_app.REVIEW_DB_PATH)
        try:
            connection.execute(
                """
                CREATE TABLE human_reviews (
                    review_id TEXT PRIMARY KEY,
                    analysis_job_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_label TEXT NOT NULL,
                    fraud_score REAL NOT NULL,
                    review_decision TEXT NOT NULL,
                    reviewer_id TEXT,
                    rationale TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                INSERT INTO human_reviews (
                    review_id, analysis_job_id, model_id, model_label, fraud_score,
                    review_decision, reviewer_id, rationale
                ) VALUES ('old', 'job', 'model', 'old-label', 0.72,
                          'confirmed_suspicious', NULL, NULL)
                """
            )
            connection.execute(
                """
                INSERT INTO human_reviews (
                    review_id, analysis_job_id, model_id, model_label, fraud_score,
                    review_decision
                ) VALUES ('aligned', 'job', 'model', 'potential_warning_signs', 0.91,
                          'confirmed_suspicious')
                """
            )
            connection.commit()

            review_repository.ensure_human_review_table(connection)
            schema = connection.execute(
                "PRAGMA table_info(human_reviews)"
            ).fetchall()
            records = connection.execute(
                "SELECT review_id, fraud_score, reviewer_agreed_with_ai "
                "FROM human_reviews ORDER BY review_id"
            ).fetchall()
        finally:
            connection.close()

        score_column = next(row for row in schema if row["name"] == "fraud_score")
        self.assertEqual(score_column["notnull"], 0)
        self.assertEqual(
            [tuple(record) for record in records],
            [("aligned", 0.91, 1), ("old", 0.72, None)],
        )

    def test_invalid_human_review_decision_is_rejected(self):
        response = self.client.post(
            "/api/analyze/not-a-job/review",
            json={"decision": "auto_delete_listing"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.json)

    def test_llm_post_hoc_explanation_keeps_quoted_evidence(self):
        classifier = Mock()
        classifier.generate_explanation.return_value = {
            "summary": "The text asks for an upfront deposit.",
            "evidence": [
                {
                    "quote": "Pay a deposit",
                    "reason": "It requests payment before delivery.",
                }
            ],
        }

        explanation = marketplace_app.explain_with_llm(
            "Pay a deposit.",
            "uncertain",
            ["advance payment scam"],
            classifier,
        )

        self.assertTrue(explanation["available"])
        self.assertEqual(explanation["method"], "LLM-generated post-hoc explanation")
        self.assertEqual(explanation["evidence"][0]["quote"], "Pay a deposit")
        classifier.generate_explanation.assert_called_once_with(
            "Pay a deposit.",
            "uncertain",
            ["advance payment scam"],
        )

    def test_review_csv_export_omits_legacy_numeric_score(self):
        connection = review_repository.connect_review_db(marketplace_app.REVIEW_DB_PATH)
        try:
            connection.execute(
                """
                CREATE TABLE human_reviews (
                    review_id TEXT PRIMARY KEY,
                    analysis_job_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_label TEXT NOT NULL,
                    fraud_score REAL NOT NULL,
                    review_decision TEXT NOT NULL,
                    reviewer_id TEXT,
                    rationale TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                INSERT INTO human_reviews (
                    review_id, analysis_job_id, model_id, model_label, fraud_score,
                    review_decision
                ) VALUES ('old', 'job', 'model', 'old-label', 0.72,
                          'confirmed_suspicious')
                """
            )
            connection.commit()
        finally:
            connection.close()

        response = self.client.get("/api/reviews/export.csv")

        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"fraud_score", response.data)
        self.assertIn(b"reviewer_agreed_with_ai", response.data)
        self.assertIn(b"old-label", response.data)

    def test_analysis_status_is_processing_while_job_runs(self):
        pending_future = Future()
        with patch.object(marketplace_app, "analysis_executor") as executor:
            executor.submit.return_value = pending_future
            queued = self.client.post("/api/analyze", json={"text": "A listing."})

        self.assertEqual(queued.status_code, 202)
        status = self.client.get(f"/api/analyze/{queued.json['job_id']}")
        self.assertEqual(status.status_code, 202)
        self.assertEqual(status.json["status"], "processing")

    def test_empty_text_is_rejected(self):
        response = self.client.post("/api/analyze", json={"text": "  "})

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.json)

    def test_overlong_text_is_rejected(self):
        response = self.client.post(
            "/api/analyze",
            json={"text": "x" * (marketplace_app.MAX_TEXT_LENGTH + 1)},
        )
        self.assertEqual(response.status_code, 400)

    def test_usefulness_feedback_is_persisted(self):
        mock_classifier = classifier_with("uncertain")
        with patch.object(marketplace_app, "get_classifier", return_value=mock_classifier):
            queued = self.client.post("/api/analyze", json={"text": "A listing."})
            job_id = queued.json["job_id"]
            self.client.get(f"/api/analyze/{job_id}")
            response = self.client.post(
                f"/api/analyze/{job_id}/feedback",
                json={"feedback": "helpful"},
            )

        self.assertEqual(response.status_code, 201)
        with closing(sqlite3.connect(marketplace_app.REVIEW_DB_PATH)) as connection:
            record = connection.execute(
                "SELECT analysis_job_id, feedback_value FROM usefulness_feedback"
            ).fetchone()
        self.assertEqual(record, (job_id, "helpful"))

    def test_usability_response_validation_and_summary(self):
        invalid = self.client.post(
            "/api/evaluation",
            json={
                "understands_output": 5,
                "feels_in_control": 4,
                "trusts_appropriately": 3,
                "feedback_easy": 5,
                "consent_acknowledged": False,
            },
        )
        self.assertEqual(invalid.status_code, 400)

        valid = self.client.post(
            "/api/evaluation",
            json={
                "participant_id": "P1",
                "scenario_id": "S1",
                "understands_output": 5,
                "feels_in_control": 4,
                "trusts_appropriately": 3,
                "feedback_easy": 5,
                "comments": "Clear explanation.",
                "consent_acknowledged": True,
            },
        )
        self.assertEqual(valid.status_code, 201)
        summary = self.client.get("/api/evaluation/summary")
        self.assertEqual(summary.status_code, 200)
        self.assertEqual(summary.json["response_count"], 1)
        self.assertEqual(summary.json["averages"]["understands_output"], 5)

    def test_study_summary_reports_agreement_and_override_rates_by_assessment(self):
        for index in range(10):
            review_repository.record_human_review(
                marketplace_app.REVIEW_DB_PATH,
                f"warning-{index}",
                {"model": "test-model", "assessment": "potential_warning_signs"},
                "marked_legitimate" if index < 3 else "confirmed_suspicious",
                None,
                None,
            )
        review_repository.record_human_review(
            marketplace_app.REVIEW_DB_PATH,
            "clear",
            {"model": "test-model", "assessment": "no_clear_signals"},
            "marked_legitimate",
            None,
            None,
        )
        review_repository.record_human_review(
            marketplace_app.REVIEW_DB_PATH,
            "uncertain",
            {"model": "test-model", "assessment": "uncertain"},
            "escalated",
            None,
            None,
        )

        summary = self.client.get("/api/evaluation/summary")

        self.assertEqual(summary.status_code, 200)
        rows = {
            row["assessment"]: row
            for row in summary.json["review_agreement"]
        }
        warning_signs = rows["potential_warning_signs"]
        self.assertEqual(warning_signs["comparable_count"], 10)
        self.assertEqual(warning_signs["agreement_count"], 7)
        self.assertEqual(warning_signs["override_count"], 3)
        self.assertEqual(warning_signs["agreement_rate"], 0.7)
        self.assertEqual(warning_signs["override_rate"], 0.3)
        self.assertEqual(rows["no_clear_signals"]["agreement_count"], 1)
        self.assertEqual(rows["uncertain"]["agreement_count"], 1)

    def test_evaluation_csv_export(self):
        self.client.post(
            "/api/evaluation",
            json={
                "participant_id": "P1",
                "understands_output": 4,
                "feels_in_control": 4,
                "trusts_appropriately": 3,
                "feedback_easy": 5,
                "consent_acknowledged": True,
            },
        )
        response = self.client.get("/api/evaluation/export.csv")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "text/csv")
        self.assertIn(b"participant_id", response.data)
        self.assertIn(b"P1", response.data)


if __name__ == "__main__":
    unittest.main()
