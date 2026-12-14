import json

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from fraud_detection.pipeline.config import (
    DECISION_THRESHOLD,
    FEATURE_COLUMNS,
)
from fraud_detection.pipeline.inference import FraudPredictor
from fraud_detection.pipeline.serialization import (
    load_model,
    load_predictor,
    save_model,
)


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
    """Train a lightweight test model."""
    y = np.array([0] * 30 + [1] * 10)

    classifier = XGBClassifier(
        n_estimators=5,
        max_depth=2,
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )

    classifier.fit(features, y)

    return classifier


@pytest.fixture
def metadata():
    """Create valid model metadata."""
    return {
        "model": "XGBoost",
        "model_version": "1.0.0",
        "feature_count": len(FEATURE_COLUMNS),
        "feature_names": list(FEATURE_COLUMNS),
        "decision_threshold": DECISION_THRESHOLD,
        "serialization_format": "joblib",
    }


@pytest.fixture
def saved_artifacts(tmp_path, model, metadata):
    """Save temporary model artifacts."""
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"

    save_model(
        model,
        metadata,
        model_path=model_path,
        metadata_path=metadata_path,
    )

    return model_path, metadata_path


def test_save_model_creates_files(saved_artifacts):
    """Create both production artifact files."""
    model_path, metadata_path = saved_artifacts

    assert model_path.is_file()
    assert metadata_path.is_file()
    assert model_path.stat().st_size > 0
    assert metadata_path.stat().st_size > 0


def test_saved_metadata_content(saved_artifacts, metadata):
    """Preserve model metadata during serialization."""
    _, metadata_path = saved_artifacts

    saved_metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert saved_metadata == metadata


def test_load_model(saved_artifacts, metadata):
    """Restore the serialized classifier and metadata."""
    model_path, metadata_path = saved_artifacts

    loaded_model, loaded_metadata = load_model(
        model_path=model_path,
        metadata_path=metadata_path,
    )

    assert isinstance(loaded_model, XGBClassifier)
    assert loaded_metadata == metadata
    assert loaded_model.n_features_in_ == len(FEATURE_COLUMNS)


def test_prediction_consistency(
    saved_artifacts, model, features
):
    """Preserve probabilities after serialization."""
    model_path, metadata_path = saved_artifacts

    loaded_model, _ = load_model(
        model_path=model_path,
        metadata_path=metadata_path,
    )

    expected = model.predict_proba(features)
    actual = loaded_model.predict_proba(features)

    np.testing.assert_array_equal(actual, expected)


def test_load_predictor(saved_artifacts):
    """Create a production-ready predictor."""
    model_path, metadata_path = saved_artifacts

    predictor = load_predictor(
        model_path=model_path,
        metadata_path=metadata_path,
    )

    assert isinstance(predictor, FraudPredictor)
    assert predictor.threshold == DECISION_THRESHOLD


def test_loaded_predictor_consistency(
    saved_artifacts, model, features
):
    """Preserve predictions after loading a predictor."""
    model_path, metadata_path = saved_artifacts

    original = FraudPredictor(
        model=model,
        threshold=DECISION_THRESHOLD,
    )

    loaded = load_predictor(
        model_path=model_path,
        metadata_path=metadata_path,
    )

    np.testing.assert_array_equal(
        original.predict(features),
        loaded.predict(features),
    )


def test_reject_missing_model(saved_artifacts):
    """Reject missing model artifacts."""
    model_path, metadata_path = saved_artifacts
    model_path.unlink()

    with pytest.raises(FileNotFoundError):
        load_model(
            model_path=model_path,
            metadata_path=metadata_path,
        )


def test_reject_missing_metadata(saved_artifacts):
    """Reject missing metadata artifacts."""
    model_path, metadata_path = saved_artifacts
    metadata_path.unlink()

    with pytest.raises(FileNotFoundError):
        load_model(
            model_path=model_path,
            metadata_path=metadata_path,
        )


def test_reject_invalid_feature_names(
    saved_artifacts, metadata
):
    """Reject incompatible feature schemas."""
    model_path, metadata_path = saved_artifacts

    metadata["feature_names"] = ["Invalid"]

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_model(
            model_path=model_path,
            metadata_path=metadata_path,
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 0.0, 1.0, 1.1],
)
def test_reject_invalid_metadata_threshold(
    saved_artifacts, metadata, threshold
):
    """Reject invalid serialized decision thresholds."""
    model_path, metadata_path = saved_artifacts

    metadata["decision_threshold"] = threshold

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_model(
            model_path=model_path,
            metadata_path=metadata_path,
        )


def test_reject_invalid_model_type(tmp_path, metadata):
    """Reject unsupported model types."""
    with pytest.raises((TypeError, ValueError)):
        save_model(
            None,
            metadata,
            model_path=tmp_path / "model.joblib",
            metadata_path=tmp_path / "metadata.json",
        )