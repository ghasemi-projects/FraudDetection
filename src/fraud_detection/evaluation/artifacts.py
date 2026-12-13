"""Persistence utilities for model evaluation experiments."""

import hashlib
import json
import platform
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from numpy.typing import ArrayLike

from fraud_detection.evaluation.cross_validation import (
    CrossValidationResult,
)
from fraud_detection.evaluation.metrics import (
    PRIMARY_METRIC,
    calculate_confusion_matrix,
    calculate_metrics,
)
from fraud_detection.evaluation.oof import (
    _validate_features,
    validate_oof_predictions,
)
from fraud_detection.evaluation.results import (
    compare_cv_and_oof,
    summarize_fold_results,
    summarize_model,
    summarize_oof_metrics,
)

ARTIFACT_SCHEMA_VERSION = 1

REQUIRED_ARTIFACTS = (
    "cv_fold_results.csv",
    "cv_summary.csv",
    "oof_predictions.csv",
    "oof_summary.csv",
    "cv_oof_comparison.csv",
    "model_summary.json",
    "metadata.json",
    "cv_result.joblib",
)

MANIFEST_FILENAME = "manifest.json"


def _file_sha256(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _write_json(
    path: Path,
    content: dict[str, Any],
) -> None:
    """Write JSON content using UTF-8 encoding."""
    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            content,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


def _read_json(
    path: Path,
) -> dict[str, Any]:
    """Read and validate a JSON object."""
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        content = json.load(file)

    if not isinstance(content, dict):
        raise ValueError(
            f"{path.name} must contain a JSON object."
        )

    return content


def calculate_dataset_fingerprint(
    X: pd.DataFrame | np.ndarray,
    y: ArrayLike,
) -> str:
    """Calculate a fingerprint of features and target labels."""
    labels = _validate_features(X, y)

    if isinstance(X, pd.DataFrame):
        features = X
    else:
        features = pd.DataFrame(X)

    digest = hashlib.sha256()

    schema = {
        "shape": list(features.shape),
        "columns": [
            repr(column)
            for column in features.columns
        ],
        "dtypes": [
            str(dtype)
            for dtype in features.dtypes
        ],
        "index_dtype": str(features.index.dtype),
    }

    digest.update(
        json.dumps(
            schema,
            sort_keys=True,
        ).encode("utf-8")
    )

    feature_hashes = pd.util.hash_pandas_object(
        features,
        index=True,
    ).to_numpy(dtype=np.uint64)

    digest.update(
        feature_hashes.astype("<u8").tobytes()
    )

    digest.update(
        labels.astype(np.int8).tobytes()
    )

    return digest.hexdigest()


def _validate_result(
    result: CrossValidationResult,
) -> None:
    """Validate an evaluation result before persistence."""
    if not isinstance(result, CrossValidationResult):
        raise TypeError(
            "result must be a CrossValidationResult."
        )

    if not isinstance(result.model_name, str):
        raise TypeError("Model name must be a string.")

    if not result.model_name.strip():
        raise ValueError("Model name must not be empty.")

    if len(result.estimators) != result.n_splits:
        raise ValueError(
            "Estimator count does not match CV splits."
        )

    if len(result.fold_results) != result.n_splits:
        raise ValueError(
            "Fold results do not match CV splits."
        )

    if (
        not np.isfinite(result.elapsed_seconds)
        or result.elapsed_seconds < 0
    ):
        raise ValueError("Invalid elapsed time.")

    summarize_fold_results(result.fold_results)
    summarize_oof_metrics(result)

    oof = result.oof_predictions

    validate_oof_predictions(
        oof,
        oof["Actual"],
        result.cv_splits,
    )

    expected_metrics = calculate_metrics(
        y_true=oof["Actual"],
        y_pred=oof["Predicted"],
        y_proba=oof["Fraud_Probability"],
    )

    if set(expected_metrics) != set(result.oof_metrics):
        raise ValueError(
            "Unexpected OOF metric names."
        )

    for metric, expected_value in expected_metrics.items():
        if not np.isclose(
            result.oof_metrics[metric],
            expected_value,
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError(
                f"Inconsistent OOF metric: {metric}."
            )

    expected_confusion = calculate_confusion_matrix(
        oof["Actual"],
        oof["Predicted"],
    )

    if result.confusion_matrix != expected_confusion:
        raise ValueError(
            "Inconsistent confusion matrix."
        )


def _validate_dataset_alignment(
    result: CrossValidationResult,
    X: pd.DataFrame | np.ndarray,
    y: ArrayLike,
) -> None:
    """Verify that the supplied dataset matches OOF records."""
    labels = _validate_features(X, y)

    if len(result.oof_predictions) != len(labels):
        raise ValueError(
            "Dataset size does not match OOF predictions."
        )

    if not np.array_equal(
        result.oof_predictions["Actual"].to_numpy(),
        labels,
    ):
        raise ValueError(
            "Dataset labels do not match OOF labels."
        )

    if isinstance(X, pd.DataFrame):
        expected_index = X.index
    elif isinstance(y, pd.Series):
        expected_index = y.index
    else:
        expected_index = pd.RangeIndex(len(labels))

    if not result.oof_predictions.index.equals(
        expected_index
    ):
        raise ValueError(
            "Dataset indices do not match OOF indices."
        )


def _build_metadata(
    result: CrossValidationResult,
    X: pd.DataFrame | np.ndarray,
    y: ArrayLike,
    experiment_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build reproducibility metadata for an experiment."""
    labels = _validate_features(X, y)

    if isinstance(X, pd.DataFrame):
        feature_names = [
            str(column)
            for column in X.columns
        ]
    else:
        feature_names = [
            f"feature_{index}"
            for index in range(X.shape[1])
        ]

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_name": result.model_name,
        "created_at": datetime.now(
            UTC
        ).isoformat(),
        "primary_metric": PRIMARY_METRIC,
        "cv_folds": result.n_splits,
        "training_samples": len(labels),
        "normal_samples": int(np.sum(labels == 0)),
        "fraud_samples": int(np.sum(labels == 1)),
        "fraud_prevalence": float(np.mean(labels)),
        "feature_count": X.shape[1],
        "feature_names": feature_names,
        "dataset_fingerprint": (
            calculate_dataset_fingerprint(X, y)
        ),
        "mean_fit_time": result.mean_fit_time,
        "total_fit_time": result.total_fit_time,
        "mean_score_time": result.mean_score_time,
        "elapsed_seconds": result.elapsed_seconds,
        "experiment_config": experiment_config or {},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }


def _build_manifest(
    directory: Path,
) -> dict[str, Any]:
    """Build a checksum manifest for saved artifacts."""
    files = {}

    for filename in REQUIRED_ARTIFACTS:
        path = directory / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        files[filename] = {
            "size_bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        }

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "files": files,
    }


def verify_experiment_artifacts(
    directory: str | Path,
) -> pd.DataFrame:
    """Verify saved artifact existence, size, and checksums."""
    directory = Path(directory)

    if not directory.is_dir():
        raise NotADirectoryError(directory)

    manifest = _read_json(
        directory / MANIFEST_FILENAME
    )

    if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported artifact schema version."
        )

    files = manifest.get("files")

    if not isinstance(files, dict):
        raise ValueError("Invalid artifact manifest.")

    if set(files) != set(REQUIRED_ARTIFACTS):
        raise ValueError(
            "Manifest does not match required artifacts."
        )

    rows = []

    for filename in REQUIRED_ARTIFACTS:
        path = directory / filename
        expected = files[filename]

        exists = path.is_file()

        actual_size = (
            path.stat().st_size
            if exists
            else 0
        )

        size_matches = (
            exists
            and actual_size > 0
            and actual_size == expected["size_bytes"]
        )

        checksum_matches = (
            exists
            and _file_sha256(path) == expected["sha256"]
        )

        rows.append(
            {
                "File": filename,
                "Exists": exists,
                "Size (Bytes)": actual_size,
                "Size Matches": size_matches,
                "Checksum Matches": checksum_matches,
                "Passed": (
                    exists
                    and size_matches
                    and checksum_matches
                ),
            }
        )

    return pd.DataFrame(rows)


def save_experiment(
    result: CrossValidationResult,
    directory: str | Path,
    X: pd.DataFrame | np.ndarray,
    y: ArrayLike,
    *,
    experiment_config: dict[str, Any] | None = None,
) -> Path:
    """Persist a validated experiment without overwriting."""
    _validate_result(result)
    _validate_dataset_alignment(result, X, y)

    if (
        experiment_config is not None
        and not isinstance(experiment_config, dict)
    ):
        raise TypeError(
            "experiment_config must be a dictionary."
        )

    directory = Path(directory)

    if directory.exists():
        raise FileExistsError(
            f"Experiment already exists: {directory}"
        )

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_directory = Path(
        tempfile.mkdtemp(
            prefix=".experiment-",
            dir=directory.parent,
        )
    )

    try:
        result.fold_results.to_csv(
            temporary_directory / "cv_fold_results.csv",
            index=False,
        )

        summarize_fold_results(
            result.fold_results
        ).to_csv(
            temporary_directory / "cv_summary.csv",
            index=False,
        )

        result.oof_predictions.to_csv(
            temporary_directory / "oof_predictions.csv",
            index=True,
        )

        summarize_oof_metrics(result).to_csv(
            temporary_directory / "oof_summary.csv",
            index=False,
        )

        compare_cv_and_oof(result).to_csv(
            temporary_directory / "cv_oof_comparison.csv",
            index=False,
        )

        _write_json(
            temporary_directory / "model_summary.json",
            summarize_model(result),
        )

        metadata = _build_metadata(
            result,
            X,
            y,
            experiment_config,
        )

        _write_json(
            temporary_directory / "metadata.json",
            metadata,
        )

        joblib.dump(
            result,
            temporary_directory / "cv_result.joblib",
            compress=3,
        )

        manifest = _build_manifest(
            temporary_directory
        )

        _write_json(
            temporary_directory / MANIFEST_FILENAME,
            manifest,
        )

        verification = verify_experiment_artifacts(
            temporary_directory
        )

        if not verification["Passed"].all():
            raise ValueError(
                "Artifact integrity verification failed."
            )

        if directory.exists():
            raise FileExistsError(directory)

        temporary_directory.rename(directory)

    finally:
        if temporary_directory.exists():
            shutil.rmtree(temporary_directory)

    return directory


def load_experiment_metadata(
    directory: str | Path,
) -> dict[str, Any]:
    """Load experiment metadata without deserializing models."""
    directory = Path(directory)

    verification = verify_experiment_artifacts(
        directory
    )

    if not verification["Passed"].all():
        raise ValueError(
            "Artifact integrity verification failed."
        )

    metadata = _read_json(
        directory / "metadata.json"
    )

    if metadata.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported metadata schema version."
        )

    return metadata


def load_experiment(
    directory: str | Path,
    *,
    trusted: bool = False,
) -> CrossValidationResult:
    """Load an experiment from a trusted local source only."""
    if trusted is not True:
        raise ValueError(
            "Loading serialized models requires trusted=True."
        )

    directory = Path(directory)

    metadata = load_experiment_metadata(
        directory
    )

    result = joblib.load(
        directory / "cv_result.joblib"
    )

    _validate_result(result)

    if result.model_name != metadata["model_name"]:
        raise ValueError(
            "Model name does not match metadata."
        )

    if result.n_splits != metadata["cv_folds"]:
        raise ValueError(
            "CV fold count does not match metadata."
        )

    if (
        len(result.oof_predictions)
        != metadata["training_samples"]
    ):
        raise ValueError(
            "Sample count does not match metadata."
        )

    return result


def verify_experiment_dataset(
    directory: str | Path,
    X: pd.DataFrame | np.ndarray,
    y: ArrayLike,
) -> bool:
    """Check whether a dataset matches saved metadata."""
    metadata = load_experiment_metadata(
        directory
    )

    current_fingerprint = (
        calculate_dataset_fingerprint(X, y)
    )

    return (
        current_fingerprint
        == metadata["dataset_fingerprint"]
    )