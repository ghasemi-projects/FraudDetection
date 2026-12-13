"""Unit tests for class imbalance utilities."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.imbalance import (
    get_balanced_class_weights,
    get_class_distribution,
    get_custom_class_weights,
    get_fraud_prevalence,
    get_imbalance_ratio,
    get_positive_class_weight,
    get_sample_weights,
)


@pytest.fixture
def labels():
    """Create an imbalanced binary target."""
    return np.array([0] * 90 + [1] * 10)


class TestClassDistribution:

    def test_class_distribution(self, labels):
        assert get_class_distribution(labels) == {
            0: 90,
            1: 10,
        }

    def test_imbalance_ratio(self, labels):
        assert get_imbalance_ratio(labels) == pytest.approx(9.0)

    def test_fraud_prevalence(self, labels):
        assert get_fraud_prevalence(labels) == pytest.approx(0.1)

    def test_positive_class_weight(self, labels):
        assert get_positive_class_weight(labels) == pytest.approx(9.0)

    def test_balanced_distribution(self):
        assert get_imbalance_ratio([0, 0, 1, 1]) == 1.0

    def test_pandas_series(self, labels):
        assert get_class_distribution(pd.Series(labels)) == {
            0: 90,
            1: 10,
        }

    def test_float_labels(self):
        assert get_class_distribution([0.0, 1.0]) == {
            0: 1,
            1: 1,
        }


class TestBalancedClassWeights:

    def test_balanced_weights(self, labels):
        weights = get_balanced_class_weights(labels)

        assert weights[0] == pytest.approx(100 / 180)
        assert weights[1] == pytest.approx(5.0)

    def test_equal_class_weights(self):
        weights = get_balanced_class_weights([0, 0, 1, 1])

        assert weights == {0: 1.0, 1: 1.0}

    def test_weight_ratio(self, labels):
        weights = get_balanced_class_weights(labels)

        assert weights[1] / weights[0] == pytest.approx(9.0)

    def test_equal_weighted_class_totals(self, labels):
        weights = get_balanced_class_weights(labels)

        assert 90 * weights[0] == pytest.approx(
            10 * weights[1]
        )


class TestCustomClassWeights:

    def test_default_normal_weight(self):
        assert get_custom_class_weights(10) == {
            0: 1.0,
            1: 10.0,
        }

    def test_custom_normal_weight(self):
        assert get_custom_class_weights(
            fraud_weight=10,
            normal_weight=2,
        ) == {
            0: 2.0,
            1: 10.0,
        }

    @pytest.mark.parametrize(
        "weight",
        [0, -1, np.nan, np.inf, -np.inf],
    )
    def test_invalid_numeric_weights(self, weight):
        with pytest.raises(ValueError):
            get_custom_class_weights(weight)

    @pytest.mark.parametrize(
        "weight",
        ["10", None, True, np.bool_(False)],
    )
    def test_invalid_weight_types(self, weight):
        with pytest.raises(TypeError):
            get_custom_class_weights(weight)

    def test_invalid_normal_weight(self):
        with pytest.raises(ValueError):
            get_custom_class_weights(
                fraud_weight=10,
                normal_weight=0,
            )


class TestSampleWeights:

    def test_custom_sample_weights(self):
        labels = [0, 1, 0, 1]

        weights = get_sample_weights(
            labels,
            class_weights={0: 1.0, 1: 10.0},
        )

        np.testing.assert_array_equal(
            weights,
            [1.0, 10.0, 1.0, 10.0],
        )

    def test_default_balanced_weights(self, labels):
        weights = get_sample_weights(labels)

        assert weights.shape == labels.shape
        assert weights[0] == pytest.approx(100 / 180)
        assert weights[-1] == pytest.approx(5.0)

    def test_sample_weight_dtype(self, labels):
        weights = get_sample_weights(labels)

        assert weights.dtype == np.float64

    def test_input_labels_unchanged(self, labels):
        original = labels.copy()

        get_sample_weights(labels)

        np.testing.assert_array_equal(labels, original)

    @pytest.mark.parametrize(
        "class_weights",
        [
            {},
            {0: 1},
            {1: 10},
            {0: 1, 1: 10, 2: 5},
        ],
    )
    def test_invalid_weight_keys(self, labels, class_weights):
        with pytest.raises(ValueError):
            get_sample_weights(labels, class_weights)

    def test_invalid_weight_container(self, labels):
        with pytest.raises(TypeError):
            get_sample_weights(labels, [1, 10])

    def test_invalid_sample_weight_value(self, labels):
        with pytest.raises(ValueError):
            get_sample_weights(labels, {0: 1, 1: -10})


class TestLabelValidation:

    def test_empty_labels(self):
        with pytest.raises(ValueError):
            get_class_distribution([])

    def test_multidimensional_labels(self):
        with pytest.raises(ValueError):
            get_class_distribution([[0, 1]])

    @pytest.mark.parametrize(
        "labels",
        [
            ["0", "1"],
            [True, False],
            [0j, 1j],
        ],
    )
    def test_invalid_label_types(self, labels):
        with pytest.raises(TypeError):
            get_class_distribution(labels)

    @pytest.mark.parametrize(
        "labels",
        [
            [0, 1, np.nan],
            [0, 1, np.inf],
            [0, 1, -np.inf],
        ],
    )
    def test_non_finite_labels(self, labels):
        with pytest.raises(ValueError):
            get_class_distribution(labels)

    @pytest.mark.parametrize(
        "labels",
        [
            [0, 1, 2],
            [-1, 0, 1],
            [0, 0.5, 1],
        ],
    )
    def test_non_binary_labels(self, labels):
        with pytest.raises(ValueError):
            get_class_distribution(labels)

    @pytest.mark.parametrize(
        "labels",
        [
            [0, 0, 0],
            [1, 1, 1],
        ],
    )
    def test_missing_class(self, labels):
        with pytest.raises(ValueError):
            get_class_distribution(labels)