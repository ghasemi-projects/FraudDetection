"""Data preparation and validation for the production pipeline."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_detection.data.loader import load_dataset
from fraud_detection.pipeline.config import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def validate_features(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and reorder transaction features."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input data cannot be empty.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate feature columns detected.")

    expected = set(FEATURE_COLUMNS)
    received = set(data.columns)

    missing = expected - received
    unexpected = received - expected

    if missing:
        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    if unexpected:
        raise ValueError(
            f"Unexpected features: {sorted(unexpected)}"
        )

    # Preserve the expected feature order.
    validated = data.loc[:, list(FEATURE_COLUMNS)].copy()

    # Validate numeric data types.
    for column in FEATURE_COLUMNS:
        if (
            not pd.api.types.is_numeric_dtype(validated[column])
            or pd.api.types.is_bool_dtype(validated[column])
            or pd.api.types.is_complex_dtype(validated[column])
        ):
            raise ValueError(
                f"Feature '{column}' must be numeric."
            )

    if validated.isna().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(
        validated.to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Infinite values detected.")

    if (validated["Amount"] < 0).any():
        raise ValueError("Amount cannot be negative.")

    if (validated["Time"] < 0).any():
        raise ValueError("Time cannot be negative.")

    return validated


def prepare_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load, clean, and validate the training dataset."""

    data = (
        load_dataset()
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if TARGET_COLUMN not in data.columns:
        raise ValueError("Target column is missing.")

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN].copy()

    if y.isna().any():
        raise ValueError("Missing target values detected.")

    if not y.isin([0, 1]).all():
        raise ValueError("Target labels must be binary.")

    X = validate_features(X)

    return X, y


def split_dataset() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Reconstruct the original stratified train-test split."""

    X, y = prepare_dataset()

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )