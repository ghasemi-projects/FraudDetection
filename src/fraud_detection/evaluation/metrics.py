"""Classification metrics for binary fraud detection."""

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

NORMAL_CLASS = 0
FRAUD_CLASS = 1

PRIMARY_METRIC = "average_precision"
DEFAULT_THRESHOLD = 0.5

METRIC_NAMES = (
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "f2",
    "balanced_accuracy",
    "mcc",
    "specificity",
    "accuracy",
)


def _validate_binary_labels(
    values: ArrayLike,
    name: str,
    *,
    require_both_classes: bool = False,
) -> np.ndarray:
    """Validate a one-dimensional binary label array."""
    labels = np.asarray(values)

    if labels.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if labels.size == 0:
        raise ValueError(f"{name} must not be empty.")

    if labels.dtype.kind not in "biuf":
        raise TypeError(f"{name} must contain numeric labels.")

    if not np.isfinite(labels).all():
        raise ValueError(f"{name} must contain finite values.")

    if not np.isin(labels, [NORMAL_CLASS, FRAUD_CLASS]).all():
        raise ValueError(f"{name} must contain only 0 and 1.")

    if require_both_classes and np.unique(labels).size != 2:
        raise ValueError(f"{name} must contain both classes.")

    return labels.astype(np.int8)


def _validate_probabilities(
    values: ArrayLike,
) -> np.ndarray:
    """Validate fraud probability estimates."""
    probabilities = np.asarray(values)

    if probabilities.ndim != 1:
        raise ValueError("Probabilities must be one-dimensional.")

    if probabilities.size == 0:
        raise ValueError("Probabilities must not be empty.")

    if probabilities.dtype.kind not in "iuf":
        raise TypeError("Probabilities must be numeric.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities must contain finite values.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Probabilities must be between 0 and 1.")

    return probabilities.astype(np.float64)


def _validate_threshold(threshold: float) -> float:
    """Validate a binary classification threshold."""
    if isinstance(threshold, (bool, np.bool_)):
        raise TypeError("Threshold must be a real number.")

    if not isinstance(threshold, Real):
        raise TypeError("Threshold must be a real number.")

    threshold = float(threshold)

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    return threshold


def _validate_equal_lengths(
    *arrays: np.ndarray,
) -> None:
    """Ensure all input arrays have the same length."""
    if len({len(array) for array in arrays}) != 1:
        raise ValueError("Input arrays must have equal lengths.")


def get_scoring() -> dict:
    """Return scoring definitions for cross-validation."""
    return {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "precision": make_scorer(
            precision_score,
            pos_label=FRAUD_CLASS,
            zero_division=0,
        ),
        "recall": make_scorer(
            recall_score,
            pos_label=FRAUD_CLASS,
            zero_division=0,
        ),
        "f1": make_scorer(
            f1_score,
            pos_label=FRAUD_CLASS,
            zero_division=0,
        ),
        "f2": make_scorer(
            fbeta_score,
            beta=2,
            pos_label=FRAUD_CLASS,
            zero_division=0,
        ),
        "balanced_accuracy": "balanced_accuracy",
        "mcc": "matthews_corrcoef",
        "specificity": make_scorer(
            recall_score,
            pos_label=NORMAL_CLASS,
            zero_division=0,
        ),
        "accuracy": "accuracy",
    }


def predict_from_probabilities(
    probabilities: ArrayLike,
    threshold: float = DEFAULT_THRESHOLD,
) -> np.ndarray:
    """Convert fraud probabilities into binary predictions."""
    probabilities = _validate_probabilities(probabilities)
    threshold = _validate_threshold(threshold)

    return (probabilities >= threshold).astype(np.int8)


def calculate_confusion_matrix(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> dict[str, int]:
    """Return confusion matrix counts for binary classification."""
    y_true = _validate_binary_labels(y_true, "y_true")
    y_pred = _validate_binary_labels(y_pred, "y_pred")

    _validate_equal_lengths(y_true, y_pred)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[NORMAL_CLASS, FRAUD_CLASS],
    ).ravel()

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def calculate_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike,
) -> dict[str, float]:
    """Calculate classification and ranking metrics."""
    y_true = _validate_binary_labels(
        y_true,
        "y_true",
        require_both_classes=True,
    )

    y_pred = _validate_binary_labels(y_pred, "y_pred")
    y_proba = _validate_probabilities(y_proba)

    _validate_equal_lengths(y_true, y_pred, y_proba)

    metrics = {
        "average_precision": average_precision_score(
            y_true,
            y_proba,
        ),
        "roc_auc": roc_auc_score(
            y_true,
            y_proba,
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            pos_label=FRAUD_CLASS,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            pos_label=FRAUD_CLASS,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            pos_label=FRAUD_CLASS,
            zero_division=0,
        ),
        "f2": fbeta_score(
            y_true,
            y_pred,
            beta=2,
            pos_label=FRAUD_CLASS,
            zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred,
        ),
        "mcc": matthews_corrcoef(
            y_true,
            y_pred,
        ),
        "specificity": recall_score(
            y_true,
            y_pred,
            pos_label=NORMAL_CLASS,
            zero_division=0,
        ),
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
    }

    return {
        name: float(value)
        for name, value in metrics.items()
    }


def evaluate_at_threshold(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, float]:
    """Evaluate fraud probabilities at a specified threshold."""
    y_pred = predict_from_probabilities(
        y_proba,
        threshold=threshold,
    )

    return calculate_metrics(
        y_true,
        y_pred,
        y_proba,
    )