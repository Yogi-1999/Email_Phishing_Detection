"""
Central configuration for the Email Spam and Phishing Detection application.
"""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
SAMPLE_EMAIL_DIR = PROJECT_ROOT / "sample_emails"

# Saved model artefacts
BEST_MODEL_PATH = MODEL_DIR / "best_model.pkl"
TFIDF_VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
NUMERIC_FEATURES_PATH = MODEL_DIR / "numeric_features.pkl"
CHI2_SELECTOR_PATH = MODEL_DIR / "chi2_selector.pkl"

# Application settings
APP_TITLE = "Email Spam and Phishing Detection"
APP_ICON = "📧"

LEGITIMATE_LABEL = 0
PHISHING_LABEL = 1

LABEL_NAMES = {
    LEGITIMATE_LABEL: "Legitimate",
    PHISHING_LABEL: "Spam / Phishing",
}

MAX_TEXT_LENGTH = 10_000
ALLOWED_UPLOAD_TYPES = ["txt", "eml"]
MAX_UPLOAD_SIZE_MB = 5

# Files required by the deployed Linear SVM pipeline
REQUIRED_MODEL_FILES = [
    BEST_MODEL_PATH,
    TFIDF_VECTORIZER_PATH,
    SCALER_PATH,
    NUMERIC_FEATURES_PATH,
]


def validate_project_files() -> None:
    """Raise an error when a required model artefact is missing."""

    missing_files = [
        str(path)
        for path in REQUIRED_MODEL_FILES
        if not path.exists()
    ]

    if missing_files:
        missing_text = "\n".join(f"- {path}" for path in missing_files)

        raise FileNotFoundError(
            "Required model files are missing:\n"
            f"{missing_text}"
        )


if __name__ == "__main__":
    validate_project_files()

    print("Configuration validated successfully.")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Model folder: {MODEL_DIR}")
