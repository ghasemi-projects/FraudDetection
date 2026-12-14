import numpy as np
import pandas as pd
import pytest

from fraud_detection.pipeline.config import FEATURE_COLUMNS
from fraud_detection.pipeline.preprocessing import validate_features


@pytest.fixture
def valid_features():
    """Create a valid synthetic transaction dataset."""
    return pd.DataFrame(
        np.zeros((3, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )


def test_validate_valid_features(valid_features):
    """Accept valid transaction features."""
    result = validate_features(valid_features)

    assert result.shape == (3, 30)
    assert list(result.columns) == list(FEATURE_COLUMNS)


def test_validate_reordered_features(valid_features):
    """Restore the expected feature order."""
    shuffled = valid_features[
        list(reversed(FEATURE_COLUMNS))
    ]

    result = validate_features(shuffled)

    assert list(result.columns) == list(FEATURE_COLUMNS)


def test_reject_non_dataframe():
    """Reject unsupported input types."""
    with pytest.raises((TypeError, ValueError)):
        validate_features([1, 2, 3])


def test_reject_empty_dataframe(valid_features):
    """Reject empty datasets."""
    with pytest.raises(ValueError):
        validate_features(valid_features.iloc[:0])


@pytest.mark.parametrize("column", ["Time", "V1", "Amount"])
def test_reject_missing_feature(valid_features, column):
    """Reject missing required features."""
    invalid = valid_features.drop(columns=[column])

    with pytest.raises(ValueError):
        validate_features(invalid)


def test_reject_unexpected_feature(valid_features):
    """Reject unexpected columns."""
    valid_features["Unexpected"] = 1.0

    with pytest.raises(ValueError):
        validate_features(valid_features)


def test_reject_duplicate_columns(valid_features):
    """Reject duplicate feature names."""
    invalid = pd.concat(
        [valid_features, valid_features[["V1"]]],
        axis=1,
    )

    with pytest.raises(ValueError):
        validate_features(invalid)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_reject_non_finite_values(valid_features, value):
    """Reject missing and infinite values."""
    valid_features.loc[0, "V1"] = value

    with pytest.raises(ValueError):
        validate_features(valid_features)


@pytest.mark.parametrize(
    "value",
    ["invalid", True, 1 + 2j],
)
def test_reject_invalid_data_types(valid_features, value):
    """Reject non-real-numeric feature values."""
    valid_features["V1"] = value

    with pytest.raises((TypeError, ValueError)):
        validate_features(valid_features)


@pytest.mark.parametrize("column", ["Time", "Amount"])
def test_reject_negative_values(valid_features, column):
    """Reject negative time and transaction amounts."""
    valid_features.loc[0, column] = -1.0

    with pytest.raises(ValueError):
        validate_features(valid_features)


def test_accept_negative_pca_features(valid_features):
    """Allow negative values in PCA-transformed features."""
    valid_features.loc[0, "V1"] = -10.0

    result = validate_features(valid_features)

    assert result.loc[0, "V1"] == -10.0