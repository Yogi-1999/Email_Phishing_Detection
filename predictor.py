"""
Prediction engine for the Email Spam and Phishing Detection application.

The deployed model is the Linear SVM trained using:

    15,000 TF-IDF features
    +
    40 standardised engineered features

LinearSVC provides a decision margin rather than a calibrated probability.
The application therefore reports model decision strength honestly instead
of presenting the margin as a probability.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from config import (
    BEST_MODEL_PATH,
    LABEL_NAMES,
    NUMERIC_FEATURES_PATH,
    PHISHING_LABEL,
    SCALER_PATH,
    TFIDF_VECTORIZER_PATH,
    validate_project_files,
)
from utils import (
    extract_numeric_features,
    identify_risk_indicators,
)


@dataclass(frozen=True)
class PredictionResult:
    """Structured result returned by the prediction engine."""

    label: int
    label_name: str
    is_phishing: bool
    decision_score: float
    decision_margin: float
    decision_strength: str
    indicators: list[str]
    processed_text: str
    engineered_features: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""

        return asdict(self)


class EmailPhishingPredictor:
    """Load the trained artefacts and classify new emails."""

    def __init__(self) -> None:
        validate_project_files()

        self.model = joblib.load(BEST_MODEL_PATH)
        self.vectorizer = joblib.load(TFIDF_VECTORIZER_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.numeric_features = list(
            joblib.load(NUMERIC_FEATURES_PATH)
        )

        self._validate_loaded_artefacts()

    def _validate_loaded_artefacts(self) -> None:
        """Confirm that saved artefacts are mutually compatible."""

        if len(self.numeric_features) != 40:
            raise ValueError(
                "Expected 40 engineered features, but the saved "
                f"feature list contains {len(self.numeric_features)}."
            )

        tfidf_feature_count = len(
            self.vectorizer.get_feature_names_out()
        )

        expected_total = (
            tfidf_feature_count + len(self.numeric_features)
        )

        model_feature_count = getattr(
            self.model,
            "n_features_in_",
            None,
        )

        if (
            model_feature_count is not None
            and model_feature_count != expected_total
        ):
            raise ValueError(
                "Model feature mismatch. "
                f"Model expects {model_feature_count} features, "
                f"but preprocessing creates {expected_total}."
            )

    def _create_model_input(
        self,
        sender: str,
        subject: str,
        body: str,
    ):
        """
        Reproduce the complete feature pipeline for one new email.
        """

        feature_frame, processed_text, _ = (
            extract_numeric_features(
                sender=sender,
                subject=subject,
                body=body,
            )
        )

        missing_features = [
            name
            for name in self.numeric_features
            if name not in feature_frame.columns
        ]

        if missing_features:
            raise ValueError(
                "Missing engineered features: "
                + ", ".join(missing_features)
            )

        # Preserve the exact feature order saved during training.
        ordered_numeric = feature_frame[
            self.numeric_features
        ]

        scaled_numeric = self.scaler.transform(
            ordered_numeric
        )

        text_features = self.vectorizer.transform(
            [processed_text]
        )

        model_input = hstack(
            [
                text_features,
                csr_matrix(scaled_numeric),
            ],
            format="csr",
        )

        return model_input, feature_frame, processed_text

    @staticmethod
    def _decision_strength(margin: float) -> str:
        """
        Convert the absolute SVM margin into a qualitative description.

        These values are not calibrated probabilities.
        """

        if margin < 0.50:
            return "Weak"

        if margin < 1.50:
            return "Moderate"

        return "Strong"

    def predict(
        self,
        sender: str = "",
        subject: str = "",
        body: str = "",
    ) -> PredictionResult:
        """Classify one email."""

        if not any(
            value and value.strip()
            for value in (sender, subject, body)
        ):
            raise ValueError(
                "Provide at least a sender, subject, or email body."
            )

        model_input, feature_frame, processed_text = (
            self._create_model_input(
                sender=sender,
                subject=subject,
                body=body,
            )
        )

        predicted_label = int(
            self.model.predict(model_input)[0]
        )

        decision_output = self.model.decision_function(
            model_input
        )

        decision_score = float(
            np.asarray(decision_output).reshape(-1)[0]
        )

        decision_margin = abs(decision_score)

        engineered_features = {
            name: float(feature_frame.iloc[0][name])
            for name in self.numeric_features
        }

        return PredictionResult(
            label=predicted_label,
            label_name=LABEL_NAMES.get(
                predicted_label,
                f"Class {predicted_label}",
            ),
            is_phishing=(
                predicted_label == PHISHING_LABEL
            ),
            decision_score=decision_score,
            decision_margin=decision_margin,
            decision_strength=self._decision_strength(
                decision_margin
            ),
            indicators=identify_risk_indicators(
                feature_frame
            ),
            processed_text=processed_text,
            engineered_features=engineered_features,
        )


if __name__ == "__main__":
    predictor = EmailPhishingPredictor()

    sample_result = predictor.predict(
        sender="Microsoft Security <alerts@security-check.example>",
        subject="URGENT: Verify your account immediately",
        body=(
            "Your account will be suspended today. "
            "Click https://security-check.example/login "
            "and confirm your password immediately!"
        ),
    )

    print("Prediction engine validated successfully.")
    print(
        json.dumps(
            sample_result.to_dict(),
            indent=2,
        )
    )
