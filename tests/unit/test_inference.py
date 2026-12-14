import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from fraud_detection.pipeline.config import (
    DECISION_THRESHOLD,
    FEATURE_COLUMNS,
)
from fraud_detection.pipeline.inference import FraudPredictor


@pytest.fixture
def features():
    """Create synthetic transaction features."""
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(40, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )

    X["Time"] = X["Time"].abs()
    X["Amount"] = X["Amount"].abs()

    return X


@pytest.fixture
def model(features):
    """Train a lightweight test classifier."""
    y = np.array([0] * 30 + [1] * 10)

    model = XGBClassifier(
        n_estimators=5,
        max_depth=2,
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )

    model.fit(features, y)

    return model


@pytest.fixture
def predictor(model):
    """Create a fraud predictor."""
    return FraudPredictor(
        model=model,
        threshold=DECISION_THRESHOLD,
    )


def test_predictor_initialization(predictor):
    """Initialize the predictor with a valid threshold."""
    assert predictor.threshold == DECISION_THRESHOLD


def test_reject_invalid_model():
    """Reject unsupported model types."""
    with pytest.raises((TypeError, ValueError)):
        FraudPredictor(
            model=None,
            threshold=DECISION_THRESHOLD,
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 0.0, 1.0, 1.1],
)
def test_reject_invalid_threshold(model, threshold):
    """Reject invalid decision thresholds."""
    with pytest.raises(ValueError):
        FraudPredictor(
            model=model,
            threshold=threshold,
        )


def test_predict_proba_shape(predictor, features):
    """Return one fraud probability per transaction."""
    probabilities = predictor.predict_proba(features)

    assert probabilities.shape == (len(features),)


def test_predict_proba_range(predictor, features):
    """Return probabilities within the valid range."""
    probabilities = predictor.predict_proba(features)

    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


def test_predict_proba_matches_model(
    predictor, model, features
):
    """Match the underlying classifier probabilities."""
    expected = model.predict_proba(features)[:, 1]
    actual = predictor.predict_proba(features)

    np.testing.assert_allclose(actual, expected)


def test_predict_binary_labels(predictor, features):
    """Return binary classification labels."""
    predictions = predictor.predict(features)

    assert predictions.shape == (len(features),)
    assert set(predictions).issubset({0, 1})


def test_predict_applies_threshold(predictor, features):
    """Apply the configured decision threshold."""
    probabilities = predictor.predict_proba(features)

    expected = (
        probabilities >= DECISION_THRESHOLD
    ).astype(np.int8)

    actual = predictor.predict(features)

    np.testing.assert_array_equal(actual, expected)


def test_predict_batch_columns(predictor, features):
    """Return the expected batch output columns."""
    result = predictor.predict_batch(features)

    assert list(result.columns) == [
        "Fraud_Probability",
        "Predicted",
        "Is_Fraud",
    ]

    assert len(result) == len(features)


def test_predict_batch_preserves_index(
    predictor, features
):
    """Preserve transaction indices."""
    features.index = range(100, 140)

    result = predictor.predict_batch(features)

    assert result.index.equals(features.index)


def test_predict_batch_consistency(
    predictor, features
):
    """Keep batch probabilities and labels consistent."""
    result = predictor.predict_batch(features)

    np.testing.assert_allclose(
        result["Fraud_Probability"],
        predictor.predict_proba(features),
    )

    np.testing.assert_array_equal(
        result["Predicted"],
        predictor.predict(features),
    )

    np.testing.assert_array_equal(
        result["Is_Fraud"],
        result["Predicted"].astype(bool),
    )


def test_predict_single(predictor, features):
    """Return the expected single prediction fields."""
    transaction = features.iloc[0].to_dict()

    result = predictor.predict_single(transaction)

    assert set(result) == {
        "fraud_probability",
        "predicted_class",
        "is_fraud",
        "threshold",
    }

    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["predicted_class"] in {0, 1}
    assert result["threshold"] == DECISION_THRESHOLD
    assert result["is_fraud"] == bool(
        result["predicted_class"]
    )


def test_single_and_batch_consistency(
    predictor, features
):
    """Return consistent single and batch predictions."""
    single = predictor.predict_single(
        features.iloc[0].to_dict()
    )

    batch = predictor.predict_batch(
        features.iloc[[0]]
    ).iloc[0]

    assert single["fraud_probability"] == pytest.approx(
        batch["Fraud_Probability"]
    )

    assert single["predicted_class"] == batch["Predicted"]
    assert single["is_fraud"] == batch["Is_Fraud"]


def test_reject_missing_features(predictor, features):
    """Reject incomplete transaction features."""
    invalid = features.drop(columns=["V1"])

    with pytest.raises(ValueError):
        predictor.predict(invalid)


def test_reject_empty_input(predictor, features):
    """Reject empty prediction inputs."""
    with pytest.raises(ValueError):
        predictor.predict(features.iloc[:0])


def test_reject_invalid_single_transaction(
    predictor, features
):
    """Reject incomplete single transactions."""
    transaction = features.iloc[0].to_dict()
    del transaction["Amount"]

    with pytest.raises(ValueError):
        predictor.predict_single(transaction)