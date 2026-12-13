"""Tests for the reusable evaluation framework."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

from fraud_detection.evaluation import (
    METRIC_NAMES,
    calculate_confusion_matrix,
    calculate_metrics,
    create_cv_splits,
    evaluate_cross_validation,
    load_experiment,
    predict_from_probabilities,
    save_experiment,
    summarize_fold_results,
    validate_cv_splits,
    verify_experiment_artifacts,
    verify_experiment_dataset,
)


@pytest.fixture(scope="module")
def sample_data():
    """Create a small imbalanced classification dataset."""
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=5,
        weights=[0.90, 0.10],
        random_state=42,
    )

    X = pd.DataFrame(
        X,
        columns=[f"Feature_{i}" for i in range(10)],
    )

    y = pd.Series(y, index=X.index, name="Class")

    return X, y


@pytest.fixture(scope="module")
def evaluation_result(sample_data):
    """Reuse one cross-validation experiment across tests."""
    X, y = sample_data

    return evaluate_cross_validation(
        estimator=DecisionTreeClassifier(
            max_depth=3,
            random_state=42,
        ),
        X=X,
        y=y,
        model_name="Test Decision Tree",
        n_splits=3,
        random_state=42,
        n_jobs=1,
    )


def test_perfect_classification_metrics():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    y_proba = [0.1, 0.2, 0.8, 0.9]

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_proba,
    )

    assert set(metrics) == set(METRIC_NAMES)

    for value in metrics.values():
        assert value == pytest.approx(1.0)


def test_confusion_matrix():
    result = calculate_confusion_matrix(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 0, 1],
    )

    assert result == {
        "tn": 1,
        "fp": 1,
        "fn": 1,
        "tp": 1,
    }


def test_probability_threshold():
    predictions = predict_from_probabilities(
        [0.1, 0.49, 0.5, 0.9],
        threshold=0.5,
    )

    np.testing.assert_array_equal(
        predictions,
        [0, 0, 1, 1],
    )


@pytest.mark.parametrize(
    "probabilities",
    [
        [-0.1, 0.5],
        [0.5, 1.1],
        [0.5, np.nan],
        [0.5, np.inf],
        [],
    ],
)
def test_invalid_probabilities(probabilities):
    with pytest.raises(ValueError):
        predict_from_probabilities(probabilities)


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, np.inf],
)
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        predict_from_probabilities(
            [0.2, 0.8],
            threshold=threshold,
        )


def test_cv_reproducibility(sample_data):
    _, y = sample_data

    first = create_cv_splits(
        y,
        n_splits=3,
        random_state=42,
    )

    second = create_cv_splits(
        y,
        n_splits=3,
        random_state=42,
    )

    for (train_a, val_a), (train_b, val_b) in zip(
        first,
        second,
        strict=True,
    ):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(val_a, val_b)


def test_cv_rejects_overlapping_indices(sample_data):
    _, y = sample_data

    splits = create_cv_splits(y, n_splits=3)

    train_idx, val_idx = splits[0]

    invalid_splits = splits.copy()

    invalid_splits[0] = (
        np.append(train_idx, val_idx[0]),
        val_idx,
    )

    with pytest.raises(ValueError):
        validate_cv_splits(invalid_splits, y)


def test_cv_rejects_insufficient_minority_samples():
    y = [0] * 100 + [1] * 2

    with pytest.raises(ValueError):
        create_cv_splits(y, n_splits=5)


def test_cross_validation_result(evaluation_result):
    result = evaluation_result

    assert result.n_splits == 3
    assert len(result.estimators) == 3
    assert len(result.fold_results) == 3
    assert set(result.oof_metrics) == set(METRIC_NAMES)
    assert result.elapsed_seconds >= 0


def test_oof_predictions(sample_data, evaluation_result):
    X, y = sample_data

    oof = evaluation_result.oof_predictions

    assert len(oof) == len(X)
    assert oof.index.equals(X.index)
    assert oof.index.is_unique
    assert not oof.isna().any().any()
    assert oof["Fraud_Probability"].between(0, 1).all()

    np.testing.assert_array_equal(
        oof["Actual"].to_numpy(),
        y.to_numpy(),
    )


def test_fold_summary(evaluation_result):
    summary = summarize_fold_results(
        evaluation_result.fold_results
    )

    assert len(summary) == len(METRIC_NAMES)

    assert (
        summary["Min"] <= summary["Mean"]
    ).all()

    assert (
        summary["Mean"] <= summary["Max"]
    ).all()

    assert (summary["Std"] >= 0).all()


def test_experiment_round_trip(
    tmp_path,
    sample_data,
    evaluation_result,
):
    X, y = sample_data

    directory = tmp_path / "experiment"

    save_experiment(
        result=evaluation_result,
        directory=directory,
        X=X,
        y=y,
    )

    verification = verify_experiment_artifacts(directory)

    assert verification["Passed"].all()

    assert verify_experiment_dataset(
        directory,
        X,
        y,
    )

    restored = load_experiment(
        directory,
        trusted=True,
    )

    assert restored.model_name == evaluation_result.model_name
    assert restored.oof_metrics == evaluation_result.oof_metrics

    assert_frame_equal(
        restored.oof_predictions,
        evaluation_result.oof_predictions,
    )

    X_modified = X.copy()
    X_modified.iloc[0, 0] += 1

    assert not verify_experiment_dataset(
        directory,
        X_modified,
        y,
    )


def test_artifact_tampering(
    tmp_path,
    sample_data,
    evaluation_result,
):
    X, y = sample_data

    directory = tmp_path / "experiment"

    save_experiment(
        result=evaluation_result,
        directory=directory,
        X=X,
        y=y,
    )

    artifact = directory / "cv_summary.csv"

    with artifact.open("a", encoding="utf-8") as file:
        file.write("\nmodified")

    verification = verify_experiment_artifacts(directory)

    assert not verification["Passed"].all()