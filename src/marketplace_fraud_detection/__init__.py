import os

from flask import Flask

from .config import (
    ANALYSIS_JOB_TTL_SECONDS,
    FEEDBACK_VALUES,
    FRAUD_LABELS,
    MAX_ANALYSIS_JOBS,
    MAX_TEXT_LENGTH,
    MODEL_ID,
    REVIEW_DECISIONS,
)
from .routes.api import api


def create_app(registry=None):
    app = Flask(__name__)
    app.config["REVIEW_DB_PATH"] = os.getenv(
        "REVIEW_DB_PATH",
        os.path.join(app.instance_path, "review_decisions.sqlite3"),
    )
    app.extensions["marketplace"] = registry or {}
    app.register_blueprint(api)
    return app
