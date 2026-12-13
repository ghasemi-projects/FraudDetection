"""Reusable cross-validation evaluation for fraud detection."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_validate

from fraud_detection.evaluation.metrics import (
    METRIC_NAMES,
    calculate_confusion_matrix,
    calculate_metrics,
    get_scoring,
)
from fraud_detection.evaluation.oof import (
    _validate_features,
    generate_oof_predictions,
)
from fraud_detection.evaluation.validation import (
    DEFAULT_N_SPLITS,
    DEFAULT_RANDOM_STATE,
    CVSplit,
    create_cv_splits,
    validate_cv_splits,
)


@dataclass
class CrossValidationResult:
    """Store cross-validation outputs and fitted estimators."""

    model_name: str
    cv_splits: list[CVSplit]
    estimators: list[BaseEstimator]
    fold_results: pd.DataFrame
    oof_predictions: pd.DataFrame
    oof_metrics: dict[str, float]
    confusion_matrix: dict[str, int]
    elapsed_seconds: float

    @property
    def n_splits(self) -> int:
        """Return the number of cross-validation folds."""
        return len(self.cv_splits)

    @property
    def mean_fit_time(self) -> float:
        """Return the mean fitting time across folds."""
        return float(
            self.fold_results["fit_time"].mean()
        )

    @property
    def total_fit_time(self) -> float:
        """Return the sum of fitting times across folds."""
        return float(
            self.fold_results["fit_time"].sum()
        )

    @property
    def mean_score_time(self) -> float:
        """Return the mean scoring time across folds."""
        return float(
            self.fold_results["score_time"].mean()
        )

    @property
    def mean_average_precision(self) -> float:
        """Return the mean cross-validation Average Precision."""
        return float(
            self.fold_results["average_precision"].mean()
        )


def _validate_estimator(
    estimator: BaseEstimator,
) -> None:
    """Validate the estimator interface."""
    required_methods = (
        "fit",
        "predict",
        "predict_proba",
        "get_params",
    )

    for method in required_methods:
        if not callable(
            getattr(estimator, method, None)
        ):
            raise TypeError(
                f"Estimator must implement {method}."
            )


def _validate_n_jobs(
    n_jobs: int,
) -> int:
    """Validate the number of parallel workers."""
    if isinstance(n_jobs, (bool, np.bool_)):
        raise TypeError("n_jobs must be an integer.")

    if not isinstance(n_jobs, Integral):
        raise TypeError("n_jobs must be an integer.")

    if n_jobs == 0:
        raise ValueError("n_jobs must not be zero.")

    return int(n_jobs)


def _resolve_model_name(
    estimator: BaseEstimator,
    model_name: str | None,
) -> str:
    """Resolve a non-empty experiment model name."""
    if model_name is None:
        return type(estimator).__name__

    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")

    model_name = model_name.strip()

    if not model_name:
        raise ValueError("model_name must not be empty.")

    return model_name


def _build_fold_results(
    cv_results: dict,
    n_splits: int,
) -> pd.DataFrame:
    """Convert raw cross-validation outputs into a table."""
    results = {
        "Fold": np.arange(
            1,
            n_splits + 1,
        )
    }

    for metric in METRIC_NAMES:
        key = f"test_{metric}"

        if key not in cv_results:
            raise ValueError(
                f"Missing cross-validation metric: {metric}."
            )

        values = np.asarray(
            cv_results[key],
            dtype=np.float64,
        )

        if values.shape != (n_splits,):
            raise ValueError(
                f"Invalid result shape for metric: {metric}."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found for metric: {metric}."
            )

        lower_bound = -1.0 if metric == "mcc" else 0.0

        if (
            np.any(values < lower_bound - 1e-10)
            or np.any(values > 1.0 + 1e-10)
        ):
            raise ValueError(
                f"Out-of-range values for metric: {metric}."
            )

        results[metric] = values

    for timing_key in ("fit_time", "score_time"):
        if timing_key not in cv_results:
            raise ValueError(
                f"Missing timing result: {timing_key}."
            )

        timing_values = np.asarray(
            cv_results[timing_key],
            dtype=np.float64,
        )

        if timing_values.shape != (n_splits,):
            raise ValueError(
                f"Invalid shape for {timing_key}."
            )

        if not np.isfinite(timing_values).all():
            raise ValueError(
                f"Non-finite values in {timing_key}."
            )

        if np.any(timing_values < 0):
            raise ValueError(
                f"Negative values in {timing_key}."
            )

        results[timing_key] = timing_values

    return pd.DataFrame(results)


def evaluate_cross_validation(
    estimator: BaseEstimator,
    X: pd.DataFrame | np.ndarray,
    y: ArrayLike,
    *,
    model_name: str | None = None,
    cv_splits: Sequence[CVSplit] | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = 1,
) -> CrossValidationResult:
    """Evaluate a binary classifier using cross-validation.

    Each estimator is fitted once per fold. Fitted estimators
    are reused to generate out-of-fold predictions.

    When explicit CV splits are supplied, they take precedence
    over n_splits and random_state.

    Any learned preprocessing or resampling must be included
    inside the estimator pipeline to prevent data leakage.
    """
    _validate_estimator(estimator)
    _validate_features(X, y)

    n_jobs = _validate_n_jobs(n_jobs)

    model_name = _resolve_model_name(
        estimator,
        model_name,
    )

    if cv_splits is None:
        resolved_splits = create_cv_splits(
            y,
            n_splits=n_splits,
            random_state=random_state,
        )
    else:
        resolved_splits = list(cv_splits)

        validate_cv_splits(
            resolved_splits,
            y,
        )

    resolved_splits = [
        (
            np.asarray(train_idx, dtype=np.int64).copy(),
            np.asarray(val_idx, dtype=np.int64).copy(),
        )
        for train_idx, val_idx in resolved_splits
    ]

    start_time = perf_counter()

    cv_results = cross_validate(
        estimator=estimator,
        X=X,
        y=y,
        cv=resolved_splits,
        scoring=get_scoring(),
        n_jobs=n_jobs,
        return_train_score=False,
        return_estimator=True,
        error_score="raise",
    )

    fold_results = _build_fold_results(
        cv_results,
        n_splits=len(resolved_splits),
    )

    estimators = list(
        cv_results["estimator"]
    )

    if len(estimators) != len(resolved_splits):
        raise ValueError(
            "The number of fitted estimators does not "
            "match the number of CV folds."
        )

    oof_predictions = generate_oof_predictions(
        estimators=estimators,
        X=X,
        y=y,
        cv_splits=resolved_splits,
    )

    oof_metrics = calculate_metrics(
        y_true=oof_predictions["Actual"],
        y_pred=oof_predictions["Predicted"],
        y_proba=oof_predictions["Fraud_Probability"],
    )

    confusion_counts = calculate_confusion_matrix(
        y_true=oof_predictions["Actual"],
        y_pred=oof_predictions["Predicted"],
    )

    elapsed_seconds = (
        perf_counter() - start_time
    )

    return CrossValidationResult(
        model_name=model_name,
        cv_splits=resolved_splits,
        estimators=estimators,
        fold_results=fold_results,
        oof_predictions=oof_predictions,
        oof_metrics=oof_metrics,
        confusion_matrix=confusion_counts,
        elapsed_seconds=elapsed_seconds,
    )