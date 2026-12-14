"""Inference pipeline for fraud detection."""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from fraud_detection.pipeline.preprocessing import (
    validate_features,
)


class FraudPredictor:
    """Generate fraud predictions using a trained model."""

    def __init__(
        self,
        model: XGBClassifier,
        threshold: float,
    ) -> None:

        if not isinstance(model, XGBClassifier):
            raise TypeError("Model must be an XGBClassifier.")

        if not 0 < threshold < 1:
            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        self.model = model
        self.threshold = float(threshold)

    def predict_proba(
        self,
        data: pd.DataFrame,
    ) -> np.ndarray:
        """Return fraud probability scores."""

        validated = validate_features(data)

        probabilities = self.model.predict_proba(
            validated
        )[:, 1]

        return probabilities

    def predict(
        self,
        data: pd.DataFrame,
    ) -> np.ndarray:
        """Return binary fraud predictions."""

        probabilities = self.predict_proba(data)

        return (
            probabilities >= self.threshold
        ).astype(np.int8)

    def predict_batch(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return probabilities and labels for transactions."""

        probabilities = self.predict_proba(data)

        predictions = (
            probabilities >= self.threshold
        ).astype(np.int8)

        return pd.DataFrame(
            {
                "Fraud_Probability": probabilities,
                "Predicted": predictions,
                "Is_Fraud": predictions.astype(bool),
            },
            index=data.index,
        )

    def predict_single(
        self,
        transaction: dict[str, float],
    ) -> dict:
        """Generate a prediction for a single transaction."""

        data = pd.DataFrame([transaction])

        result = self.predict_batch(data).iloc[0]

        return {
            "fraud_probability": float(
                result["Fraud_Probability"]
            ),
            "predicted_class": int(
                result["Predicted"]
            ),
            "is_fraud": bool(
                result["Is_Fraud"]
            ),
            "threshold": self.threshold,
        }