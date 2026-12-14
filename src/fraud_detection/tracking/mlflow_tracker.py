"""MLflow experiment tracking for fraud detection."""

import json

import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier

from fraud_detection.pipeline.config import (
    ARTIFACTS_DIR,
    MODEL_PARAMS,
)

TRACKING_DIR = ARTIFACTS_DIR / "mlflow"
TRACKING_DATABASE = TRACKING_DIR / "tracking.db"

FINAL_EVALUATION_DIR = (
    ARTIFACTS_DIR / "experiments" / "final_evaluation"
)

EXPERIMENT_NAME = "FraudDetection"


def configure_tracking() -> None:
    """Configure the local MLflow tracking backend."""

    TRACKING_DIR.mkdir(parents=True, exist_ok=True)

    tracking_uri = (
        f"sqlite:///{TRACKING_DATABASE.as_posix()}"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_final_model() -> str:
    """Register the evaluated model and its results."""

    import joblib

    configure_tracking()

    metadata_path = FINAL_EVALUATION_DIR / "final_metadata.json"
    model_path = FINAL_EVALUATION_DIR / "final_model.joblib"

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    model = joblib.load(model_path)

    if not isinstance(model, XGBClassifier):
        raise TypeError("Expected a trained XGBoost model.")

    with mlflow.start_run(
        run_name="Final XGBoost Model"
    ) as run:

        mlflow.log_params(MODEL_PARAMS)

        mlflow.log_params(
            {
                "feature_set": metadata["feature_set"],
                "feature_count": metadata["feature_count"],
                "training_samples": metadata["training_samples"],
                "test_samples": metadata["test_samples"],
                "decision_threshold": metadata["decision_threshold"],
                "calibration_applied": metadata["calibration_applied"],
                "ensemble_used": metadata["ensemble_used"],
            }
        )

        mlflow.log_metrics(metadata["test_metrics"])

        mlflow.log_metrics(
            metadata["confusion_matrix"]
        )

        mlflow.log_metric(
            "training_time_seconds",
            metadata["training_time_seconds"],
        )

        mlflow.set_tags(
            {
                "project": "FraudDetection",
                "model": "XGBoost",
                "model_version": "1.0.0",
                "task": "binary_classification",
                "primary_metric": "average_precision",
                "evaluation": "held_out_test",
                "dataset_fingerprint": metadata["dataset_fingerprint"],
            }
        )

        mlflow.log_artifact(str(metadata_path))

        mlflow.log_artifact(
            str(FINAL_EVALUATION_DIR / "test_metrics.csv")
        )

        mlflow.log_artifact(
            str(FINAL_EVALUATION_DIR / "confusion_matrix.csv")
        )

        mlflow.xgboost.log_model(
            xgb_model=model,
            name="model",
        )

        return run.info.run_id


def main() -> None:
    """Execute MLflow experiment tracking."""

    run_id = log_final_model()

    print("MLflow tracking completed successfully.")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Run ID: {run_id}")


if __name__ == "__main__":
    main()