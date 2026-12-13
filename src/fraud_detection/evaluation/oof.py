"""Out-of-fold prediction utilities for fraud detection."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from fraud_detection.evaluation.metrics import (
    FRAUD_CLASS,
    _validate_binary_labels,
    _validate_probabilities,
)
from fraud_detection.evaluation.validation import (
    CVSplit,
    validate_cv_splits,
)

OOF_COLUMNS = (
    "Actual",
    "Predicted",
    "Fraud_Probability",
    "Fold",
)


def _select_rows(
    X: pd.DataFrame | np.ndarray,
    indices: np.ndarray,
) -> pd.DataFrame | np.ndarray:
    """Select samples using positional indices."""
    if isinstance(X, pd.DataFrame):
        return X.iloc[indices]

    return X[indices]


def _validate_features(
    X: pd.DataFrame | np.ndarray,
    y: ArrayLike,
) -> np.ndarray:
    """Validate feature and target alignment."""
    if not isinstance(X, (pd.DataFrame, np.ndarray)):
        raise TypeError(
            "X must be a pandas DataFrame or NumPy array."
        )

    if X.ndim != 2:
        raise ValueError("X must be two-dimensional.")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must not be empty.")

    labels = _validate_binary_labels(
        y,
        "y",
        require_both_classes=True,
    )

    if len(X) != len(labels):
        raise ValueError("X and y must have equal lengths.")

    if isinstance(X, pd.DataFrame):
        if not X.index.is_unique:
            raise ValueError("X must have a unique index.")

        if isinstance(y, pd.Series):
            if not X.index.equals(y.index):
                raise ValueError("X and y indices must match.")

    return labels


def extract_fraud_probabilities(
    estimator: BaseEstimator,
    X: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """Extract probabilities associated with the fraud class."""
    check_is_fitted(estimator)

    if not callable(getattr(estimator, "predict_proba", None)):
        raise TypeError(
            "Estimator must implement predict_proba."
        )

    if not hasattr(estimator, "classes_"):
        raise ValueError(
            "Estimator must expose fitted class labels."
        )

    classes = _validate_binary_labels(
        estimator.classes_,
        "Estimator classes",
        require_both_classes=True,
    )

    if len(classes) != 2:
        raise ValueError(
            "Estimator must contain exactly two classes."
        )

    fraud_indices = np.flatnonzero(
        classes == FRAUD_CLASS
    )

    fraud_index = int(fraud_indices[0])

    probabilities = np.asarray(
        estimator.predict_proba(X)
    )

    expected_shape = (
        len(X),
        len(classes),
    )

    if probabilities.shape != expected_shape:
        raise ValueError(
            "Unexpected probability prediction shape."
        )

    _validate_probabilities(
        probabilities.ravel()
    )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        rtol=1e-6,
        atol=1e-6,
    ):
        raise ValueError(
            "Class probabilities must sum to one."
        )

    return _validate_probabilities(
        probabilities[:, fraud_index]
    )


def validate_oof_predictions(
    oof_predictions: pd.DataFrame,
    y: ArrayLike,
    cv_splits: Sequence[CVSplit],
) -> None:
    """Validate out-of-fold predictions and fold assignments."""
    if not isinstance(oof_predictions, pd.DataFrame):
        raise TypeError(
            "OOF predictions must be a pandas DataFrame."
        )

    labels = _validate_binary_labels(
        y,
        "y",
        require_both_classes=True,
    )

    validate_cv_splits(
        cv_splits,
        labels,
    )

    if tuple(oof_predictions.columns) != OOF_COLUMNS:
        raise ValueError(
            "Unexpected OOF prediction columns."
        )

    if len(oof_predictions) != len(labels):
        raise ValueError(
            "OOF predictions must cover all samples."
        )

    if not oof_predictions.index.is_unique:
        raise ValueError(
            "OOF prediction indices must be unique."
        )

    if isinstance(y, pd.Series):
        if not oof_predictions.index.equals(y.index):
            raise ValueError(
                "OOF prediction and target indices must match."
            )

    if oof_predictions.isna().any().any():
        raise ValueError(
            "OOF predictions contain missing values."
        )

    actual = _validate_binary_labels(
        oof_predictions["Actual"],
        "Actual labels",
    )

    _validate_binary_labels(
        oof_predictions["Predicted"],
        "Predicted labels",
    )

    _validate_probabilities(
        oof_predictions["Fraud_Probability"]
    )

    if not np.array_equal(actual, labels):
        raise ValueError(
            "OOF actual labels do not match target labels."
        )

    fold_assignments = (
        oof_predictions["Fold"].to_numpy()
    )

    if fold_assignments.dtype.kind not in "iu":
        raise TypeError(
            "Fold assignments must be integers."
        )

    expected_folds = np.zeros(
        len(labels),
        dtype=np.int64,
    )

    for fold, (_, val_idx) in enumerate(
        cv_splits,
        start=1,
    ):
        expected_folds[val_idx] = fold

    if not np.array_equal(
        fold_assignments,
        expected_folds,
    ):
        raise ValueError(
            "OOF fold assignments are inconsistent."
        )


def generate_oof_predictions(
    estimators: Sequence[BaseEstimator],
    X: pd.DataFrame | np.ndarray,
    y: ArrayLike,
    cv_splits: Sequence[CVSplit],
) -> pd.DataFrame:
    """Generate OOF predictions without refitting estimators."""
    labels = _validate_features(
        X,
        y,
    )

    validate_cv_splits(
        cv_splits,
        labels,
    )

    if len(estimators) != len(cv_splits):
        raise ValueError(
            "The number of estimators must match "
            "the number of CV splits."
        )

    n_samples = len(labels)

    oof_probabilities = np.full(
        n_samples,
        np.nan,
        dtype=np.float64,
    )

    oof_labels = np.full(
        n_samples,
        -1,
        dtype=np.int8,
    )

    oof_folds = np.zeros(
        n_samples,
        dtype=np.int64,
    )

    prediction_counts = np.zeros(
        n_samples,
        dtype=np.int64,
    )

    for fold, ((_, val_idx), estimator) in enumerate(
        zip(cv_splits, estimators, strict=True),
        start=1,
    ):
        check_is_fitted(estimator)

        X_val = _select_rows(
            X,
            val_idx,
        )

        probabilities = extract_fraud_probabilities(
            estimator,
            X_val,
        )

        predictions = _validate_binary_labels(
            estimator.predict(X_val),
            "Predicted labels",
        )

        if len(predictions) != len(val_idx):
            raise ValueError(
                f"Fold {fold} returned an invalid "
                "number of predictions."
            )

        oof_probabilities[val_idx] = probabilities
        oof_labels[val_idx] = predictions
        oof_folds[val_idx] = fold
        prediction_counts[val_idx] += 1

    if not np.all(prediction_counts == 1):
        raise ValueError(
            "Each sample must receive exactly one "
            "out-of-fold prediction."
        )

    if isinstance(X, pd.DataFrame):
        index = X.index.copy()
    elif isinstance(y, pd.Series):
        index = y.index.copy()
    else:
        index = pd.RangeIndex(n_samples)

    oof_predictions = pd.DataFrame(
        {
            "Actual": labels,
            "Predicted": oof_labels,
            "Fraud_Probability": oof_probabilities,
            "Fold": oof_folds,
        },
        index=index,
    )

    oof_predictions.index.name = "Sample_ID"

    validate_oof_predictions(
        oof_predictions,
        y,
        cv_splits,
    )

    return oof_predictions