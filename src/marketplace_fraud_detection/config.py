import os


MODEL_ID = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://141.147.90.117")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY") or None
OLLAMA_TIMEOUT_SECONDS = 120
OLLAMA_KEEP_ALIVE = "10m"
OLLAMA_BATCH_SIZE = 4
OLLAMA_TEMPERATURE = 0
BASE_FRAUD_LABELS = (
    "a potentially fraudulent financial message, email, chat, or online listing",
    "advance payment scam",
    "phishing or theft of passwords, one-time codes, or financial information",
    "fake payment verification request",
    "fake courier service scam",
    "tax or government impersonation scam involving a fake refund, benefit, or fee",
    "bank or financial institution impersonation scam",
    "fake invoice, payment, overpayment, or refund scam",
    "investment, cryptocurrency, or guaranteed-return scam",
    "loan, grant, debt-relief, or benefit scam seeking money or sensitive information",
    "romance, employment, or task scam seeking money or financial information",
)
CONVERSATION_FRAUD_LABELS = (
    "an upfront-fee scam where the seller pays an insurance or release fee to receive payment",
    "a fake courier payment scam where the seller pays a fee before item collection",
    "a buyer pressuring a seller to pay a bank-transfer fee before collection",
)
FRAUD_LABELS = (*BASE_FRAUD_LABELS, *CONVERSATION_FRAUD_LABELS)
ASSESSMENTS = (
    "no_clear_signals",
    "uncertain",
    "potential_warning_signs",
)
MAX_TEXT_LENGTH = 5000
MAX_ANALYSIS_JOBS = 20
MAX_INTERPRETABILITY_JOBS = 2
ANALYSIS_JOB_TTL_SECONDS = 900

REVIEW_DECISIONS = {
    "confirmed_suspicious",
    "marked_legitimate",
    "escalated",
}
FEEDBACK_VALUES = {"helpful", "not-helpful"}
