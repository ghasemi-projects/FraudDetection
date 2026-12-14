import json

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from fraud_detection.pipeline.config import (
    DECISION_THRESHOLD,
    FEATURE_COLUMNS,
    MODEL_PARAMS,
)
from fraud_detection.pipeline.training import (
    build_model,
    load_decision_threshold,
    train_model,
)


@pytest.fixture
def training_data():
    """Create a small synthetic training dataset."""
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(40, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )

    X["Time"] = X["Time"].abs()
    X["Amount"] = X["Amount"].abs()

    y = pd.Series(
        [0] * 30 + [1] * 10,
        index=X.index,
        name="Class",
    )

    return X, y


def test_build_model_type():
    """Return an XGBoost classifier."""
    model = build_model()

    assert isinstance(model, XGBClassifier)


def test_build_model_parameters():
    """Use the selected production configuration."""
    model = build_model()
    params = model.get_params()

    for name, expected in MODEL_PARAMS.items():
        assert params[name] == expected


def test_build_model_independent_instances():
    """Create independent model instances."""
    assert build_model() is not build_model()


def test_load_decision_threshold(tmp_path):
    """Load the selected threshold from JSON."""
    config_path = tmp_path / "threshold_config.json"

    config_path.write_text(
        json.dumps(
            {"selected_threshold": DECISION_THRESHOLD}
        ),
        encoding="utf-8",
    )

    threshold = load_decision_threshold(config_path)

    assert threshold == DECISION_THRESHOLD


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 0.0, 1.0, 1.1],
)
def test_reject_invalid_threshold(tmp_path, threshold):
    """Reject thresholds outside the valid range."""
    config_path = tmp_path / "threshold_config.json"

    config_path.write_text(
        json.dumps({"selected_threshold": threshold}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_decision_threshold(config_path)


def test_train_model(training_data, monkeypatch):
    """Train a lightweight model on synthetic data."""
    X, y = training_data

    monkeypatch.setitem(MODEL_PARAMS, "n_estimators", 5)
    monkeypatch.setitem(MODEL_PARAMS, "max_depth", 2)
    monkeypatch.setitem(MODEL_PARAMS, "n_jobs", 1)

    model = train_model(X, y)

    assert isinstance(model, XGBClassifier)
    assert model.n_features_in_ == len(FEATURE_COLUMNS)
    assert model.predict_proba(X).shape == (40, 2)


def test_reject_invalid_features(training_data):
    """Reject incomplete training features."""
    X, y = training_data

    with pytest.raises(ValueError):
        train_model(X.drop(columns=["V1"]), y)


def test_reject_invalid_target_labels(training_data):
    """Reject non-binary target labels."""
    X, y = training_data
    y.iloc[0] = 2

    with pytest.raises(ValueError):
        train_model(X, y)


def test_reject_missing_target_values(training_data):
    """Reject missing target values."""
    X, y = training_data
    y = y.astype(float)
    y.iloc[0] = np.nan

    with pytest.raises(ValueError):
        train_model(X, y)


@pytest.mark.parametrize("label", [0, 1])
def test_reject_single_class_target(training_data, label):
    """Require both target classes."""
    X, y = training_data
    y[:] = label

    with pytest.raises(ValueError):
        train_model(X, y)


def test_reject_misaligned_target(training_data):
    """Reject mismatched feature and target indices."""
    X, y = training_data
    y.index = y.index + 1

    with pytest.raises(ValueError):
        train_model(X, y)


def test_reject_target_length_mismatch(training_data):
    """Reject inconsistent sample counts."""
    X, y = training_data

    with pytest.raises(ValueError):
        train_model(X, y.iloc[:-1])