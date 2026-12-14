"""Training pipeline for the fraud detection model."""

import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from xgboost import XGBClassifier

from fraud_detection.evaluation import (
    calculate_dataset_fingerprint,
)
from fraud_detection.pipeline.config import (
    MODEL_PARAMS,
    THRESHOLD_CONFIG_PATH,
)
from fraud_detection.pipeline.preprocessing import (
    split_dataset,
    validate_features,
)


def build_model() -> XGBClassifier:
    """Create an XGBoost classifier using the selected parameters."""
    return XGBClassifier(**MODEL_PARAMS)


def load_decision_threshold(
    config_path: Path = THRESHOLD_CONFIG_PATH,
) -> float:
    """Load the previously optimized decision threshold."""

    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)

    threshold = float(config["selected_threshold"])

    if not 0 < threshold < 1:
        raise ValueError(
            "Decision threshold must be between 0 and 1."
        )

    return threshold


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> XGBClassifier:
    """Train the final model using validated training data."""

    X_train = validate_features(X_train)

    if not isinstance(y_train, pd.Series):
        raise TypeError("Target must be a pandas Series.")

    if not X_train.index.equals(y_train.index):
        raise ValueError("Feature and target indices must match.")

    if y_train.isna().any():
        raise ValueError("Missing target values detected.")

    if not y_train.isin([0, 1]).all():
        raise ValueError("Target labels must be binary.")

    if y_train.nunique() != 2:
        raise ValueError("Both target classes are required.")

    model = build_model()

    model.fit(X_train, y_train)

    return model


def run_training() -> tuple[XGBClassifier, dict]:
    """Execute the production training pipeline."""

    X_train, _, y_train, _ = split_dataset()

    threshold = load_decision_threshold()

    start_time = perf_counter()

    model = train_model(X_train, y_train)

    training_time = perf_counter() - start_time

    metadata = {
        "model": "XGBoost",
        "feature_count": X_train.shape[1],
        "feature_names": X_train.columns.tolist(),
        "training_samples": len(X_train),
        "fraud_samples": int(y_train.sum()),
        "decision_threshold": threshold,
        "training_time_seconds": training_time,
        "dataset_fingerprint": calculate_dataset_fingerprint(
            X_train,
            y_train,
        ),
        "model_parameters": MODEL_PARAMS.copy(),
    }

    return model, metadata