"""
Text preprocessing and feature engineering utilities.

The functions in this module reproduce the processing performed in the
training notebooks:

1. Combine subject and body.
2. Clean and lemmatise the email text.
3. Generate the 40 engineered numeric features.
4. Return phishing indicators for the user interface.
"""

from __future__ import annotations

import re
import string
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

import contractions
import nltk
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from config import MAX_TEXT_LENGTH


# ---------------------------------------------------------------------------
# Constants used during training
# ---------------------------------------------------------------------------

SHORTENERS = [
    "bit.ly",
    "tinyurl",
    "goo.gl",
    "ow.ly",
    "buff.ly",
    "is.gd",
    "t.co",
    "cutt.ly",
]

FREE_EMAILS = [
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "live.com",
    "icloud.com",
]

PHISHING_WORDS = [
    "verify",
    "urgent",
    "bank",
    "password",
    "account",
    "confirm",
    "security",
    "login",
    "click",
    "invoice",
    "payment",
    "gift",
    "winner",
    "bitcoin",
    "crypto",
    "reset",
    "limited",
    "suspended",
    "free",
    "bonus",
]

SECURITY_WORDS = [
    "password",
    "invoice",
    "login",
    "bank",
    "paypal",
    "credit",
    "bitcoin",
    "wallet",
    "otp",
    "security",
]

ATTACHMENT_TERMS = [
    "pdf",
    "zip",
    "rar",
    "doc",
    "docx",
    "xls",
    "xlsx",
    "exe",
    "html",
]

NUMERIC_FEATURE_NAMES = [
    "subject_length",
    "body_length",
    "text_length",
    "word_count",
    "average_word_length",
    "url_count",
    "contains_url",
    "contains_ip",
    "contains_shortened_url",
    "contains_email",
    "digit_count",
    "uppercase_count",
    "special_character_count",
    "keyword_count",
    "contains_keyword",
    "is_free_email",
    "sender_name_length",
    "http_count",
    "https_count",
    "max_url_length",
    "domain_count",
    "contains_re",
    "contains_fw",
    "contains_urgent",
    "subject_uppercase_ratio",
    "exclamation_count",
    "question_count",
    "currency_symbol_count",
    "contains_password",
    "contains_invoice",
    "contains_login",
    "contains_bank",
    "contains_paypal",
    "contains_credit",
    "contains_bitcoin",
    "contains_wallet",
    "contains_otp",
    "contains_security",
    "html_tag_count",
    "contains_attachment",
]


URL_PATTERN = re.compile(r"http[s]?://\S+|www\.\S+", re.IGNORECASE)
HTTP_URL_PATTERN = re.compile(r"http[s]?://\S+", re.IGNORECASE)
IP_PATTERN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EMAIL_PATTERN = re.compile(r"\S+@\S+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")


# ---------------------------------------------------------------------------
# NLTK setup
# ---------------------------------------------------------------------------

def _ensure_nltk_resource(resource_path: str, package_name: str) -> None:
    """Download an NLTK resource when it is not already installed."""

    try:
        nltk.data.find(resource_path)
    except LookupError:
        downloaded = nltk.download(package_name, quiet=True)

        if not downloaded:
            raise RuntimeError(
                f"Unable to download the required NLTK resource: "
                f"{package_name}"
            )


@lru_cache(maxsize=1)
def get_nlp_resources() -> tuple[set[str], WordNetLemmatizer]:
    """Return the cached stopword collection and WordNet lemmatiser."""

    _ensure_nltk_resource("corpora/stopwords", "stopwords")
    _ensure_nltk_resource("corpora/wordnet", "wordnet")
    _ensure_nltk_resource("corpora/omw-1.4", "omw-1.4")

    stop_words = set(stopwords.words("english"))
    lemmatiser = WordNetLemmatizer()

    return stop_words, lemmatiser


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def safe_text(value: Any) -> str:
    """Convert a value into a usable string."""

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value)


def combine_email_text(subject: Any, body: Any) -> str:
    """
    Combine subject and body using the same format used during training.
    """

    return f"{safe_text(subject)} {safe_text(body)}"


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def clean_email_text(text: Any) -> str:
    """
    Apply the cleaning operations used during dataset preprocessing.
    """

    text_value = safe_text(text).lower()

    if not text_value:
        return ""

    # Expand contractions such as "can't" -> "cannot".
    text_value = contractions.fix(text_value)

    # Remove HTML while retaining separation between elements.
    text_value = BeautifulSoup(
        text_value,
        "html.parser",
    ).get_text(separator=" ")

    # Remove URLs, email addresses and clear IP addresses.
    text_value = re.sub(r"http\S+|www\S+", " ", text_value)
    text_value = re.sub(r"\S+@\S+", " ", text_value)
    text_value = IP_PATTERN.sub(" ", text_value)

    # Remove numbers.
    text_value = re.sub(r"\d+", " ", text_value)

    # Remove punctuation exactly as performed during model training.
    text_value = text_value.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Collapse repeated whitespace.
    return re.sub(r"\s+", " ", text_value).strip()


def preprocess_text(text: Any) -> str:
    """
    Clean, remove stopwords and lemmatise an email.

    Whitespace tokenisation is intentional because the training notebook
    used text.split() instead of NLTK's punkt tokenizer.
    """

    cleaned_text = clean_email_text(text)

    if not cleaned_text:
        return ""

    stop_words, lemmatiser = get_nlp_resources()

    processed_words = [
        lemmatiser.lemmatize(word)
        for word in cleaned_text.split()
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(processed_words)


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def count_urls(text: str) -> int:
    """Return the number of URLs found in the text."""

    return len(URL_PATTERN.findall(text))


def contains_shortened_url(text: str) -> int:
    """Return 1 when a recognised URL-shortening domain is present."""

    lowered = text.lower()

    return int(any(shortener in lowered for shortener in SHORTENERS))


def contains_ip_address(text: str) -> int:
    """Return 1 when the text contains an IPv4-style address."""

    return int(bool(IP_PATTERN.search(text)))


def contains_email_address(text: str) -> int:
    """Return 1 when the text contains an email address."""

    return int(bool(EMAIL_PATTERN.search(text)))


def extract_sender_domain(sender: Any) -> str:
    """Extract the domain portion of a sender address."""

    sender_text = safe_text(sender).lower().strip()

    if "@" not in sender_text:
        return "unknown"

    domain = sender_text.rsplit("@", maxsplit=1)[-1]

    # Remove common trailing characters from formatted sender fields.
    return domain.strip(" >)]}\"'")


def uppercase_ratio(text: Any) -> float:
    """Return the proportion of characters that are uppercase."""

    text_value = safe_text(text)

    if not text_value:
        return 0.0

    uppercase_total = sum(
        character.isupper()
        for character in text_value
    )

    return uppercase_total / len(text_value)


def maximum_url_length(text: str) -> int:
    """Return the length of the longest HTTP(S) URL."""

    urls = HTTP_URL_PATTERN.findall(text)

    if not urls:
        return 0

    return max(len(url) for url in urls)


def unique_domain_count(text: str) -> int:
    """Return the number of unique domains present in HTTP(S) URLs."""

    domains: set[str] = set()

    for url in HTTP_URL_PATTERN.findall(text):
        try:
            domain = urlparse(url).netloc

            if domain:
                domains.add(domain)
        except ValueError:
            continue

    return len(domains)


def suspicious_keyword_count(text: str) -> int:
    """
    Count occurrences of the phishing words using the same substring-based
    method used during training.
    """

    lowered = text.lower()

    return sum(
        lowered.count(word)
        for word in PHISHING_WORDS
    )


def attachment_indicator(text: str) -> int:
    """Return 1 when attachment-related text or extensions are present."""

    lowered = text.lower()

    return int(
        any(term in lowered for term in ATTACHMENT_TERMS)
    )


# ---------------------------------------------------------------------------
# Main feature extraction
# ---------------------------------------------------------------------------

def extract_numeric_features(
    sender: Any = "",
    subject: Any = "",
    body: Any = "",
) -> tuple[pd.DataFrame, str, str]:
    """
    Generate the 40 engineered model features for one email.

    Returns
    -------
    feature_frame:
        One-row DataFrame containing the model's numeric features.

    processed_text:
        Cleaned and lemmatised text truncated to MAX_TEXT_LENGTH. This is
        the text that must be passed to the TF-IDF vectorizer.

    raw_text:
        Subject and body combined and truncated to MAX_TEXT_LENGTH.
    """

    sender_text = safe_text(sender)
    subject_text = safe_text(subject)
    body_text = safe_text(body)

    # This mirrors the Stage 1 combination: subject + one space + body.
    full_raw_text = combine_email_text(subject_text, body_text)

    # Initial engineered features were calculated before Stage 3.1
    # truncated extremely large messages.
    full_processed_text = preprocess_text(full_raw_text)
    processed_words = full_processed_text.split()

    url_total = count_urls(full_raw_text)
    keyword_total = suspicious_keyword_count(full_raw_text)

    sender_domain = extract_sender_domain(sender_text)

    features: dict[str, int | float] = {
        "subject_length": len(subject_text),
        "body_length": len(body_text),
        "text_length": len(full_processed_text),
        "word_count": len(processed_words),
        "average_word_length": (
            float(np.mean([len(word) for word in processed_words]))
            if processed_words
            else 0.0
        ),
        "url_count": url_total,
        "contains_url": int(url_total > 0),
        "contains_ip": contains_ip_address(full_raw_text),
        "contains_shortened_url": contains_shortened_url(full_raw_text),
        "contains_email": contains_email_address(full_raw_text),
        "digit_count": sum(
            character.isdigit()
            for character in full_raw_text
        ),
        "uppercase_count": sum(
            character.isupper()
            for character in full_raw_text
        ),
        "special_character_count": sum(
            character in string.punctuation
            for character in full_raw_text
        ),
        "keyword_count": keyword_total,
        "contains_keyword": int(keyword_total > 0),
        "is_free_email": int(sender_domain in FREE_EMAILS),
        "sender_name_length": len(sender_text),
    }

    # Stage 3.1 truncated these fields before generating enhanced features.
    truncated_raw_text = full_raw_text[:MAX_TEXT_LENGTH]
    truncated_processed_text = full_processed_text[:MAX_TEXT_LENGTH]

    lowered_subject = subject_text.lower()
    lowered_processed = truncated_processed_text.lower()

    features.update(
        {
            "http_count": truncated_raw_text.lower().count("http://"),
            "https_count": truncated_raw_text.lower().count("https://"),
            "max_url_length": maximum_url_length(truncated_raw_text),
            "domain_count": unique_domain_count(truncated_raw_text),
            "contains_re": int(lowered_subject.startswith("re:")),
            "contains_fw": int(lowered_subject.startswith("fw:")),
            "contains_urgent": int("urgent" in lowered_subject),
            "subject_uppercase_ratio": uppercase_ratio(subject_text),
            "exclamation_count": body_text.count("!"),
            "question_count": body_text.count("?"),
            "currency_symbol_count": sum(
                body_text.count(symbol)
                for symbol in ("$", "£", "€", "₹")
            ),
        }
    )

    for word in SECURITY_WORDS:
        features[f"contains_{word}"] = int(
            word in lowered_processed
        )

    features["html_tag_count"] = len(
        HTML_TAG_PATTERN.findall(truncated_raw_text)
    )

    features["contains_attachment"] = attachment_indicator(
        truncated_raw_text
    )

    missing_features = [
        name
        for name in NUMERIC_FEATURE_NAMES
        if name not in features
    ]

    if missing_features:
        raise RuntimeError(
            "Feature extraction failed. Missing features: "
            + ", ".join(missing_features)
        )

    # Enforce the exact order expected by the scaler and model.
    ordered_features = {
        feature_name: features[feature_name]
        for feature_name in NUMERIC_FEATURE_NAMES
    }

    feature_frame = pd.DataFrame(
        [ordered_features],
        columns=NUMERIC_FEATURE_NAMES,
    )

    return (
        feature_frame,
        truncated_processed_text,
        truncated_raw_text,
    )


# ---------------------------------------------------------------------------
# User-facing explanation helpers
# ---------------------------------------------------------------------------

def identify_risk_indicators(
    feature_frame: pd.DataFrame,
) -> list[str]:
    """Translate model features into understandable risk indicators."""

    if feature_frame.empty:
        return []

    values = feature_frame.iloc[0]
    indicators: list[str] = []

    checks = [
        ("contains_url", "Contains one or more links"),
        ("contains_ip", "Contains a clear IP address"),
        (
            "contains_shortened_url",
            "Contains a shortened URL",
        ),
        (
            "contains_urgent",
            "Uses urgent language in the subject",
        ),
        (
            "contains_keyword",
            "Contains suspicious phishing terminology",
        ),
        (
            "is_free_email",
            "Sender uses a free email provider",
        ),
        (
            "contains_attachment",
            "Mentions an attachment or executable file",
        ),
        ("contains_password", "Mentions a password"),
        ("contains_login", "Mentions account login"),
        ("contains_bank", "Mentions banking"),
        ("contains_paypal", "Mentions PayPal"),
        ("contains_credit", "Mentions credit information"),
        ("contains_bitcoin", "Mentions Bitcoin"),
        ("contains_wallet", "Mentions a digital wallet"),
        ("contains_otp", "Mentions an OTP"),
        ("contains_invoice", "Mentions an invoice"),
    ]

    for feature_name, description in checks:
        if int(values.get(feature_name, 0)) == 1:
            indicators.append(description)

    if int(values.get("html_tag_count", 0)) > 0:
        indicators.append("Contains HTML markup")

    if int(values.get("exclamation_count", 0)) >= 3:
        indicators.append("Uses repeated exclamation marks")

    if float(values.get("subject_uppercase_ratio", 0.0)) >= 0.5:
        indicators.append("Subject uses excessive capitalisation")

    return indicators


# ---------------------------------------------------------------------------
# Local test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_features, sample_processed, _ = extract_numeric_features(
        sender="Security Team <alerts@example-security.com>",
        subject="URGENT: Verify your account",
        body=(
            "Your account will be suspended. "
            "Click https://example-security.com/login immediately!"
        ),
    )

    print("Utilities validated successfully.")
    print(f"Feature shape: {sample_features.shape}")
    print(f"Processed text: {sample_processed}")
    print("Indicators:")

    for indicator in identify_risk_indicators(sample_features):
        print(f"- {indicator}")
