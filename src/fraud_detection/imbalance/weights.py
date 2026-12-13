"""Class imbalance utilities for binary fraud detection."""

from numbers import Real

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

NORMAL_CLASS = 0
FRAUD_CLASS = 1


def _validate_labels(y) -> np.ndarray:
    """Validate binary classification labels."""
    labels = np.asarray(y)

    if labels.ndim != 1:
        raise ValueError("Labels must be one-dimensional.")

    if labels.size == 0:
        raise ValueError("Labels must not be empty.")

    if labels.dtype.kind not in "iuf":
        raise TypeError("Labels must be numeric.")

    if not np.isfinite(labels).all():
        raise ValueError("Labels must contain finite values.")

    if not np.isin(labels, [NORMAL_CLASS, FRAUD_CLASS]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    if np.unique(labels).size != 2:
        raise ValueError("Both classes must be present.")

    return labels.astype(np.int64)


def _validate_weight(weight: Real) -> float:
    """Validate a positive and finite class weight."""
    if isinstance(weight, (bool, np.bool_)):
        raise TypeError("Class weight must be numeric.")

    if not isinstance(weight, Real):
        raise TypeError("Class weight must be numeric.")

    weight = float(weight)

    if not np.isfinite(weight):
        raise ValueError("Class weight must be finite.")

    if weight <= 0:
        raise ValueError("Class weight must be positive.")

    return weight


def get_class_distribution(y) -> dict[int, int]:
    """Return the number of samples belonging to each class."""
    labels = _validate_labels(y)

    counts = np.bincount(labels, minlength=2)

    return {
        NORMAL_CLASS: int(counts[NORMAL_CLASS]),
        FRAUD_CLASS: int(counts[FRAUD_CLASS]),
    }


def get_imbalance_ratio(y) -> float:
    """Calculate the normal-to-fraud sample ratio."""
    distribution = get_class_distribution(y)

    return (
        distribution[NORMAL_CLASS]
        / distribution[FRAUD_CLASS]
    )


def get_fraud_prevalence(y) -> float:
    """Calculate the proportion of fraudulent samples."""
    distribution = get_class_distribution(y)

    total_samples = sum(distribution.values())

    return distribution[FRAUD_CLASS] / total_samples


def get_balanced_class_weights(y) -> dict[int, float]:
    """Calculate inverse-frequency balanced class weights."""
    labels = _validate_labels(y)

    classes = np.array([NORMAL_CLASS, FRAUD_CLASS])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels,
    )

    return {
        int(label): float(weight)
        for label, weight in zip(
            classes,
            weights,
            strict=True,
        )
    }


def get_custom_class_weights(
    fraud_weight: float,
    normal_weight: float = 1.0,
) -> dict[int, float]:
    """Create validated custom class weights."""
    return {
        NORMAL_CLASS: _validate_weight(normal_weight),
        FRAUD_CLASS: _validate_weight(fraud_weight),
    }


def get_positive_class_weight(y) -> float:
    """Calculate the frequency-based positive class weight."""
    return get_imbalance_ratio(y)


def get_sample_weights(
    y,
    class_weights: dict[int, float] | None = None,
) -> np.ndarray:
    """Assign a weight to each training sample."""
    labels = _validate_labels(y)

    if class_weights is None:
        class_weights = get_balanced_class_weights(labels)

    if not isinstance(class_weights, dict):
        raise TypeError("Class weights must be a dictionary.")

    if set(class_weights) != {NORMAL_CLASS, FRAUD_CLASS}:
        raise ValueError(
            "Class weights must contain keys 0 and 1."
        )

    normal_weight = _validate_weight(
        class_weights[NORMAL_CLASS]
    )

    fraud_weight = _validate_weight(
        class_weights[FRAUD_CLASS]
    )

    return np.where(
        labels == FRAUD_CLASS,
        fraud_weight,
        normal_weight,
    ).astype(np.float64)