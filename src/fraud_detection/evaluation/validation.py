"""Cross-validation configuration and split validation."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.model_selection import StratifiedKFold

from fraud_detection.evaluation.metrics import (
    FRAUD_CLASS,
    NORMAL_CLASS,
    _validate_binary_labels,
)

DEFAULT_N_SPLITS = 5
DEFAULT_RANDOM_STATE = 42

CVSplit = tuple[np.ndarray, np.ndarray]


def create_cv(
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> StratifiedKFold:
    """Create a reproducible stratified cross-validator."""
    if isinstance(n_splits, (bool, np.bool_)):
        raise TypeError("n_splits must be an integer.")

    if not isinstance(n_splits, Integral):
        raise TypeError("n_splits must be an integer.")

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    if isinstance(random_state, (bool, np.bool_)):
        raise TypeError("random_state must be an integer.")

    if not isinstance(random_state, Integral):
        raise TypeError("random_state must be an integer.")

    if not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state is outside the valid range.")

    return StratifiedKFold(
        n_splits=int(n_splits),
        shuffle=True,
        random_state=int(random_state),
    )


def _validate_indices(
    indices: ArrayLike,
    n_samples: int,
    name: str,
) -> np.ndarray:
    """Validate positional sample indices."""
    indices = np.asarray(indices)

    if indices.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if indices.size == 0:
        raise ValueError(f"{name} must not be empty.")

    if indices.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integer indices.")

    if np.any(indices < 0) or np.any(indices >= n_samples):
        raise ValueError(f"{name} contains out-of-range indices.")

    if np.unique(indices).size != indices.size:
        raise ValueError(f"{name} contains duplicate indices.")

    return indices.astype(np.int64)


def validate_cv_splits(
    cv_splits: Sequence[CVSplit],
    y: ArrayLike,
) -> None:
    """Validate cross-validation partitions and sample coverage."""
    labels = _validate_binary_labels(
        y,
        "y",
        require_both_classes=True,
    )

    n_samples = len(labels)

    if len(cv_splits) < 2:
        raise ValueError("At least two CV splits are required.")

    validation_counts = np.zeros(
        n_samples,
        dtype=np.int64,
    )

    for fold, (train_idx, val_idx) in enumerate(
        cv_splits,
        start=1,
    ):
        train_idx = _validate_indices(
            train_idx,
            n_samples,
            f"Fold {fold} training indices",
        )

        val_idx = _validate_indices(
            val_idx,
            n_samples,
            f"Fold {fold} validation indices",
        )

        if np.intersect1d(train_idx, val_idx).size:
            raise ValueError(
                f"Fold {fold} contains overlapping indices."
            )

        if len(train_idx) + len(val_idx) != n_samples:
            raise ValueError(
                f"Fold {fold} does not cover all samples."
            )

        if np.unique(labels[train_idx]).size != 2:
            raise ValueError(
                f"Fold {fold} training set lacks both classes."
            )

        if np.unique(labels[val_idx]).size != 2:
            raise ValueError(
                f"Fold {fold} validation set lacks both classes."
            )

        validation_counts[val_idx] += 1

    if not np.all(validation_counts == 1):
        raise ValueError(
            "Each sample must appear exactly once "
            "in the validation folds."
        )


def create_cv_splits(
    y: ArrayLike,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[CVSplit]:
    """Generate and validate reproducible stratified splits."""
    labels = _validate_binary_labels(
        y,
        "y",
        require_both_classes=True,
    )

    cv = create_cv(
        n_splits=n_splits,
        random_state=random_state,
    )

    class_counts = np.bincount(
        labels,
        minlength=2,
    )

    if class_counts.min() < cv.n_splits:
        raise ValueError(
            "Each class must contain at least n_splits samples."
        )

    placeholder = np.zeros(
        (len(labels), 1),
        dtype=np.int8,
    )

    cv_splits = list(
        cv.split(placeholder, labels)
    )

    validate_cv_splits(
        cv_splits,
        labels,
    )

    return cv_splits


def summarize_cv_splits(
    cv_splits: Sequence[CVSplit],
    y: ArrayLike,
) -> pd.DataFrame:
    """Summarize class distributions across CV folds."""
    labels = _validate_binary_labels(
        y,
        "y",
        require_both_classes=True,
    )

    validate_cv_splits(
        cv_splits,
        labels,
    )

    rows = []

    for fold, (train_idx, val_idx) in enumerate(
        cv_splits,
        start=1,
    ):
        y_train = labels[train_idx]
        y_val = labels[val_idx]

        rows.append(
            {
                "Fold": fold,
                "Train Samples": len(train_idx),
                "Validation Samples": len(val_idx),
                "Train Normal": int(
                    np.sum(y_train == NORMAL_CLASS)
                ),
                "Train Fraud": int(
                    np.sum(y_train == FRAUD_CLASS)
                ),
                "Validation Normal": int(
                    np.sum(y_val == NORMAL_CLASS)
                ),
                "Validation Fraud": int(
                    np.sum(y_val == FRAUD_CLASS)
                ),
                "Train Fraud Rate (%)": float(
                    np.mean(y_train == FRAUD_CLASS) * 100
                ),
                "Validation Fraud Rate (%)": float(
                    np.mean(y_val == FRAUD_CLASS) * 100
                ),
            }
        )

    return pd.DataFrame(rows)