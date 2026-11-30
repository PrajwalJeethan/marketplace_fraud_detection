import os


MODEL_ID = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_TIMEOUT_SECONDS = 120
OLLAMA_KEEP_ALIVE = "10m"
OLLAMA_BATCH_SIZE = 8
OLLAMA_LIME_MAX_BATCH_CHARS = 12000
BASE_FRAUD_LABELS = (
    "a potentially fraudulent marketplace listing",
    "advance payment scam",
    "phishing scam",
    "fake payment verification request",
    "fake courier service scam",
)
CONVERSATION_FRAUD_LABELS = (
    "an upfront-fee scam where the seller pays an insurance or release fee to receive payment",
    "a fake courier payment scam where the seller pays a fee before item collection",
    "a buyer pressuring a seller to pay a bank-transfer fee before collection",
)
FRAUD_LABELS = (*BASE_FRAUD_LABELS, *CONVERSATION_FRAUD_LABELS)
BASE_LEGITIMATE_LABELS = (
    "legitimate marketplace sale",
    "a legitimate marketplace listing",
)
CONVERSATION_LEGITIMATE_LABELS = (
    "a legitimate sale with no fee required from the seller before receiving payment",
    "a safe courier collection where the buyer pays the seller through the marketplace",
)
CANDIDATE_LABELS = [
    *BASE_FRAUD_LABELS,
    *BASE_LEGITIMATE_LABELS,
    *CONVERSATION_FRAUD_LABELS,
    *CONVERSATION_LEGITIMATE_LABELS,
]

FRAUD_THRESHOLD = 0.7
HUMAN_REVIEW_LOWER_THRESHOLD = 0.3
HUMAN_REVIEW_UPPER_THRESHOLD = FRAUD_THRESHOLD
MAX_TEXT_LENGTH = 5000
MAX_ANALYSIS_JOBS = 20
ANALYSIS_JOB_TTL_SECONDS = 900
MAX_EXPLANATION_SEGMENTS = 3
CLASSIFIER_BATCH_SIZE = OLLAMA_BATCH_SIZE
LIME_NUM_SAMPLES = 12
LIME_BATCH_SIZE = 12

REVIEW_DECISIONS = {
    "confirmed_suspicious",
    "marked_legitimate",
    "escalated",
}
FEEDBACK_VALUES = {"helpful", "not-helpful"}
