"""
Streamlit interface for the Email Spam and Phishing Detection system.
"""

from __future__ import annotations

from email import policy
from email.parser import BytesParser
from pathlib import Path

import streamlit as st
from bs4 import BeautifulSoup

from config import (
    ALLOWED_UPLOAD_TYPES,
    APP_ICON,
    APP_TITLE,
    MAX_UPLOAD_SIZE_MB,
)
from predictor import EmailPhishingPredictor, PredictionResult


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading phishing detection model...")
def load_predictor() -> EmailPhishingPredictor:
    """Load the prediction engine once per Streamlit session."""

    return EmailPhishingPredictor()


# ---------------------------------------------------------------------------
# Email file parsing
# ---------------------------------------------------------------------------

def decode_uploaded_text(file_bytes: bytes) -> str:
    """Decode a text file using common encodings."""

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    return file_bytes.decode("utf-8", errors="replace")


def html_to_text(html_content: str) -> str:
    """Convert HTML email content into readable plain text."""

    return BeautifulSoup(
        html_content,
        "html.parser",
    ).get_text(separator=" ", strip=True)


def extract_eml_body(message) -> str:
    """Extract readable text from a parsed .eml message."""

    plain_parts: list[str] = []
    html_parts: list[str] = []

    if message.is_multipart():
        for part in message.walk():
            content_disposition = (
                part.get_content_disposition()
            )

            if content_disposition == "attachment":
                continue

            content_type = part.get_content_type()

            try:
                content = part.get_content()
            except Exception:
                continue

            if not isinstance(content, str):
                continue

            if content_type == "text/plain":
                plain_parts.append(content)
            elif content_type == "text/html":
                html_parts.append(content)
    else:
        try:
            content = message.get_content()
        except Exception:
            content = ""

        if isinstance(content, str):
            if message.get_content_type() == "text/html":
                html_parts.append(content)
            else:
                plain_parts.append(content)

    if plain_parts:
        return "\n".join(plain_parts).strip()

    if html_parts:
        return html_to_text(
            "\n".join(html_parts)
        )

    return ""


def parse_uploaded_email(
    uploaded_file,
) -> tuple[str, str, str]:
    """
    Parse an uploaded TXT or EML file.

    Returns
    -------
    sender, subject, body
    """

    file_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix.lower()

    size_mb = len(file_bytes) / (1024 * 1024)

    if size_mb > MAX_UPLOAD_SIZE_MB:
        raise ValueError(
            f"The uploaded file is {size_mb:.2f} MB. "
            f"The maximum allowed size is "
            f"{MAX_UPLOAD_SIZE_MB} MB."
        )

    if suffix == ".txt":
        body = decode_uploaded_text(file_bytes)

        return "", uploaded_file.name, body

    if suffix == ".eml":
        message = BytesParser(
            policy=policy.default,
        ).parsebytes(file_bytes)

        sender = str(message.get("From", ""))
        subject = str(message.get("Subject", ""))
        body = extract_eml_body(message)

        return sender, subject, body

    raise ValueError(
        "Unsupported file type. Upload a TXT or EML file."
    )


# ---------------------------------------------------------------------------
# Result display
# ---------------------------------------------------------------------------

def render_result(result: PredictionResult) -> None:
    """Render a model prediction in the Streamlit interface."""

    st.divider()

    if result.is_phishing:
        st.error(
            "🚨 Spam / Phishing email detected",
            icon="⚠️",
        )
    else:
        st.success(
            "✅ Email classified as legitimate",
            icon="✅",
        )

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric(
        label="Classification",
        value=result.label_name,
    )

    metric_col2.metric(
        label="Decision strength",
        value=result.decision_strength,
    )

    metric_col3.metric(
        label="Decision margin",
        value=f"{result.decision_margin:.3f}",
    )

    st.caption(
        "The decision margin measures the model's distance from "
        "the classification boundary. It is not a calibrated "
        "probability percentage."
    )

    st.subheader("Detected indicators")

    if result.indicators:
        for indicator in result.indicators:
            st.markdown(f"- {indicator}")
    else:
        st.info(
            "No predefined phishing indicators were detected. "
            "The final prediction also considers the full TF-IDF "
            "text representation."
        )

    with st.expander("Processed text used by the model"):
        st.code(
            result.processed_text or "(empty processed text)",
            language=None,
        )

    with st.expander("Engineered feature values"):
        feature_rows = [
            {
                "Feature": feature_name,
                "Value": feature_value,
            }
            for feature_name, feature_value
            in result.engineered_features.items()
        ]

        st.dataframe(
            feature_rows,
            use_container_width=True,
            hide_index=True,
        )


def perform_prediction(
    predictor: EmailPhishingPredictor,
    sender: str,
    subject: str,
    body: str,
) -> None:
    """Validate input, run the classifier and display the result."""

    if not any(
        value.strip()
        for value in (sender, subject, body)
    ):
        st.warning(
            "Enter or upload an email before selecting Predict."
        )
        return

    try:
        with st.spinner("Analysing the email..."):
            result = predictor.predict(
                sender=sender,
                subject=subject,
                body=body,
            )

        render_result(result)

    except Exception as error:
        st.exception(error)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

def main() -> None:
    """Render the complete Streamlit application."""

    st.title(f"{APP_ICON} {APP_TITLE}")

    st.write(
        "Analyse an email using a Linear Support Vector Machine "
        "trained on TF-IDF text features and 40 engineered "
        "cybersecurity indicators."
    )

    try:
        predictor = load_predictor()
    except Exception as error:
        st.error(
            "The prediction engine could not be loaded."
        )
        st.exception(error)
        st.stop()

    with st.sidebar:
        st.header("About the system")

        st.markdown(
            """
            **Best model:** Linear SVM

            **Test accuracy:** 99.60%

            **Text representation:** 15,000 TF-IDF features

            **Engineered indicators:** 40

            **Classes:**
            - Legitimate
            - Spam / Phishing
            """
        )

        st.info(
            "This application is an assistive classification "
            "tool. Users should still verify suspicious senders, "
            "links and attachments independently."
        )

    manual_tab, upload_tab = st.tabs(
        [
            "✍️ Paste an email",
            "📤 Upload an email",
        ]
    )

    with manual_tab:
        st.subheader("Enter email information")

        sender = st.text_input(
            "Sender",
            placeholder=(
                "Example: Microsoft Security "
                "<alerts@example.com>"
            ),
        )

        subject = st.text_input(
            "Subject",
            placeholder="Example: Urgent account verification",
        )

        body = st.text_area(
            "Email body",
            height=280,
            placeholder=(
                "Paste the complete email body here..."
            ),
        )

        if st.button(
            "Analyse pasted email",
            type="primary",
            use_container_width=True,
        ):
            perform_prediction(
                predictor=predictor,
                sender=sender,
                subject=subject,
                body=body,
            )

    with upload_tab:
        st.subheader("Upload TXT or EML")

        uploaded_file = st.file_uploader(
            "Choose an email file",
            type=ALLOWED_UPLOAD_TYPES,
            help=(
                f"Supported formats: TXT and EML. "
                f"Maximum size: {MAX_UPLOAD_SIZE_MB} MB."
            ),
        )

        if uploaded_file is not None:
            try:
                (
                    uploaded_sender,
                    uploaded_subject,
                    uploaded_body,
                ) = parse_uploaded_email(uploaded_file)

                st.success(
                    f"Loaded: {uploaded_file.name}"
                )

                preview_col1, preview_col2 = st.columns(2)

                preview_col1.text_input(
                    "Detected sender",
                    value=uploaded_sender,
                    disabled=True,
                    key="uploaded_sender_preview",
                )

                preview_col2.text_input(
                    "Detected subject",
                    value=uploaded_subject,
                    disabled=True,
                    key="uploaded_subject_preview",
                )

                st.text_area(
                    "Extracted email body",
                    value=uploaded_body,
                    height=250,
                    disabled=True,
                    key="uploaded_body_preview",
                )

                if st.button(
                    "Analyse uploaded email",
                    type="primary",
                    use_container_width=True,
                ):
                    perform_prediction(
                        predictor=predictor,
                        sender=uploaded_sender,
                        subject=uploaded_subject,
                        body=uploaded_body,
                    )

            except Exception as error:
                st.error(
                    "The uploaded file could not be processed."
                )
                st.exception(error)


if __name__ == "__main__":
    main()
