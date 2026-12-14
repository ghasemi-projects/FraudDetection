"""Model serialization for production deployment."""

import json
from pathlib import Path

import joblib
from xgboost import XGBClassifier

from fraud_detection.pipeline.config import (
    ARTIFACTS_DIR,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
)
from fraud_detection.pipeline.inference import FraudPredictor

FINAL_EVALUATION_DIR = (
    ARTIFACTS_DIR / "experiments" / "final_evaluation"
)

MODEL_VERSION = "1.0.0"


def save_model(
    model: XGBClassifier,
    metadata: dict,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> None:
    """Save the trained model and its metadata."""

    if not isinstance(model, XGBClassifier):
        raise TypeError("Expected an XGBClassifier.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path, compress=3)

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            allow_nan=False,
        )


def load_model(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[XGBClassifier, dict]:
    """Load a trusted production model and its metadata."""

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}"
        )

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata["feature_names"] != list(FEATURE_COLUMNS):
        raise ValueError("Model feature schema mismatch.")

    threshold = float(metadata["decision_threshold"])

    if not 0 < threshold < 1:
        raise ValueError("Invalid decision threshold.")

    model = joblib.load(model_path)

    if not isinstance(model, XGBClassifier):
        raise TypeError("Invalid model type.")

    if model.n_features_in_ != len(FEATURE_COLUMNS):
        raise ValueError("Model feature count mismatch.")

    if model.get_booster().feature_names != list(FEATURE_COLUMNS):
        raise ValueError("Model feature names mismatch.")

    return model, metadata


def load_predictor(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> FraudPredictor:
    """Load a production-ready fraud predictor."""

    model, metadata = load_model(
        model_path,
        metadata_path,
    )

    return FraudPredictor(
        model=model,
        threshold=float(metadata["decision_threshold"]),
    )


def export_final_model() -> None:
    """Export the evaluated model for production use."""

    source_model_path = (
        FINAL_EVALUATION_DIR / "final_model.joblib"
    )

    source_metadata_path = (
        FINAL_EVALUATION_DIR / "final_metadata.json"
    )

    model, metadata = load_model(
        source_model_path,
        source_metadata_path,
    )

    production_metadata = {
        **metadata,
        "model_version": MODEL_VERSION,
        "serialization_format": "joblib",
    }

    save_model(model, production_metadata)

    print("Production model exported successfully.")
    print(f"Model: {MODEL_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    print(f"Version: {MODEL_VERSION}")
    print(f"Threshold: {metadata['decision_threshold']}")


if __name__ == "__main__":
    export_final_model()