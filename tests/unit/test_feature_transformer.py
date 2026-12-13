
"""Unit tests for the fraud feature engineering transformer."""

from itertools import product

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from fraud_detection.features import FraudFeatureTransformer


@pytest.fixture
def sample_data():
    """Create a small synthetic transaction dataset."""
    data = {
        "Time": [0.0, 21600.0, 43200.0, 86400.0],
    }

    for i in range(1, 29):
        data[f"V{i}"] = [
            float(i),
            -float(i),
            0.0,
            float(i) / 2,
        ]

    data["Amount"] = [0.0, 100.0, 250.0, 1000.0]

    return pd.DataFrame(
        data,
        index=[10, 20, 30, 40],
    )


class TestInitialization:
    """Test transformer initialization."""

    def test_default_parameters(self):
        transformer = FraudFeatureTransformer()

        assert transformer.include_time is True
        assert transformer.include_amount is True
        assert transformer.include_pca is True

    def test_custom_parameters(self):
        transformer = FraudFeatureTransformer(
            include_time=False,
            include_amount=True,
            include_pca=False,
        )

        assert transformer.include_time is False
        assert transformer.include_amount is True
        assert transformer.include_pca is False

    @pytest.mark.parametrize(
        "parameter",
        ["include_time", "include_amount", "include_pca"],
    )
    @pytest.mark.parametrize(
        "value",
        [None, 1, "True"],
    )
    def test_invalid_parameters(
        self,
        sample_data,
        parameter,
        value,
    ):
        transformer = FraudFeatureTransformer(
            **{parameter: value}
        )

        with pytest.raises(TypeError, match=parameter):
            transformer.fit(sample_data)


class TestFit:
    """Test transformer fitting."""

    def test_fit_returns_self(self, sample_data):
        transformer = FraudFeatureTransformer()

        assert transformer.fit(sample_data) is transformer

    def test_number_of_input_features(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        assert transformer.n_features_in_ == 30

    def test_input_feature_names(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        np.testing.assert_array_equal(
            transformer.feature_names_in_,
            sample_data.columns.to_numpy(),
        )

    def test_fit_accepts_target(self, sample_data):
        target = pd.Series(
            [0, 1, 0, 1],
            index=sample_data.index,
        )

        transformer = FraudFeatureTransformer()

        assert transformer.fit(
            sample_data,
            target,
        ) is transformer


class TestTransformation:
    """Test general transformation behavior."""

    def test_output_shape(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert result.shape == (4, 42)

    def test_output_is_dataframe(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert isinstance(result, pd.DataFrame)

    def test_original_features_preserved(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        pd.testing.assert_frame_equal(
            result[sample_data.columns],
            sample_data,
        )

    def test_input_not_modified(self, sample_data):
        original = sample_data.copy(deep=True)

        FraudFeatureTransformer().fit_transform(
            sample_data
        )

        pd.testing.assert_frame_equal(
            sample_data,
            original,
        )

    def test_index_preserved(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert result.index.equals(sample_data.index)

    def test_no_missing_values(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert not result.isna().any().any()

    def test_all_values_finite(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert np.isfinite(
            result.to_numpy(dtype=np.float64)
        ).all()

    def test_deterministic_transformation(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        first = transformer.transform(sample_data)
        second = transformer.transform(sample_data)

        pd.testing.assert_frame_equal(first, second)

    def test_target_column_not_generated(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert "Class" not in result.columns

    def test_single_transaction(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        result = transformer.transform(
            sample_data.iloc[[0]]
        )

        assert result.shape == (1, 42)

    def test_single_transaction_consistency(
        self,
        sample_data,
    ):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        batch_result = transformer.transform(sample_data)

        single_result = transformer.transform(
            sample_data.iloc[[0]]
        )

        pd.testing.assert_frame_equal(
            single_result,
            batch_result.iloc[[0]],
        )


class TestTimeFeatures:
    """Test relative and cyclical time features."""

    def test_time_hour(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["Time_Hour"],
            [0.0, 6.0, 12.0, 0.0],
        )

    def test_time_sine(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["Time_Sin"],
            [0.0, 1.0, 0.0, 0.0],
            atol=1e-10,
        )

    def test_time_cosine(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["Time_Cos"],
            [1.0, 0.0, -1.0, 1.0],
            atol=1e-10,
        )

    def test_cyclical_unit_circle(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["Time_Sin"] ** 2
            + result["Time_Cos"] ** 2,
            np.ones(len(sample_data)),
            atol=1e-10,
        )

    def test_time_hour_range(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert (result["Time_Hour"] >= 0).all()
        assert (result["Time_Hour"] < 24).all()

    def test_day_wraparound(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert result.loc[10, "Time_Hour"] == (
            result.loc[40, "Time_Hour"]
        )


class TestAmountFeatures:
    """Test transaction amount features."""

    def test_amount_log(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["Amount_Log"],
            np.log1p(sample_data["Amount"]),
        )

    def test_zero_amount_log(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert result.loc[10, "Amount_Log"] == 0.0

    def test_zero_amount_indicator(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_array_equal(
            result["Amount_Is_Zero"],
            [1, 0, 0, 0],
        )

    def test_zero_amount_indicator_dtype(
        self,
        sample_data,
    ):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert result["Amount_Is_Zero"].dtype == np.int8


class TestPCAFeatures:
    """Test row-wise PCA statistical features."""

    def test_pca_mean(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["PCA_Mean"],
            [14.5, -14.5, 0.0, 7.25],
        )

    def test_pca_std(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        expected_std = np.sqrt((28**2 - 1) / 12)

        np.testing.assert_allclose(
            result["PCA_Std"],
            [
                expected_std,
                expected_std,
                0.0,
                expected_std / 2,
            ],
        )

    def test_pca_min(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["PCA_Min"],
            [1.0, -28.0, 0.0, 0.5],
        )

    def test_pca_max(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["PCA_Max"],
            [28.0, -1.0, 0.0, 14.0],
        )

    def test_pca_absolute_mean(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["PCA_Abs_Mean"],
            [14.5, 14.5, 0.0, 7.25],
        )

    def test_pca_absolute_max(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        np.testing.assert_allclose(
            result["PCA_Abs_Max"],
            [28.0, 28.0, 0.0, 14.0],
        )

    def test_pca_l2_norm(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        expected_norm = np.sqrt(
            sum(i**2 for i in range(1, 29))
        )

        np.testing.assert_allclose(
            result["PCA_L2_Norm"],
            [
                expected_norm,
                expected_norm,
                0.0,
                expected_norm / 2,
            ],
        )

    def test_pca_zero_vector(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        pca_features = list(
            FraudFeatureTransformer.PCA_FEATURES
        )

        np.testing.assert_allclose(
            result.loc[30, pca_features].to_numpy(
                dtype=np.float64
            ),
            np.zeros(7),
        )

    def test_pca_norm_dependency(self, sample_data):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        expected_norm = np.sqrt(
            28
            * (
                result["PCA_Std"] ** 2
                + result["PCA_Mean"] ** 2
            )
        )

        np.testing.assert_allclose(
            result["PCA_L2_Norm"],
            expected_norm,
        )


class TestFeatureConfigurations:
    """Test configurable feature groups."""

    @pytest.mark.parametrize(
        "include_time,include_amount,include_pca",
        list(product([False, True], repeat=3)),
    )
    def test_all_configurations(
        self,
        sample_data,
        include_time,
        include_amount,
        include_pca,
    ):
        transformer = FraudFeatureTransformer(
            include_time=include_time,
            include_amount=include_amount,
            include_pca=include_pca,
        )

        result = transformer.fit_transform(sample_data)

        expected_count = (
            30
            + 3 * include_time
            + 2 * include_amount
            + 7 * include_pca
        )

        assert result.shape[1] == expected_count

        for enabled, features in [
            (include_time, transformer.TIME_FEATURES),
            (include_amount, transformer.AMOUNT_FEATURES),
            (include_pca, transformer.PCA_FEATURES),
        ]:
            for feature in features:
                assert (feature in result.columns) == enabled

        np.testing.assert_array_equal(
            transformer.get_feature_names_out(),
            result.columns.to_numpy(),
        )

    def test_all_groups_disabled(self, sample_data):
        transformer = FraudFeatureTransformer(
            include_time=False,
            include_amount=False,
            include_pca=False,
        )

        result = transformer.fit_transform(sample_data)

        pd.testing.assert_frame_equal(
            result,
            sample_data,
        )


class TestFeatureNames:
    """Test feature name management."""

    def test_output_feature_names(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        expected = [
            *sample_data.columns,
            "Time_Hour",
            "Time_Sin",
            "Time_Cos",
            "Amount_Log",
            "Amount_Is_Zero",
            "PCA_Mean",
            "PCA_Std",
            "PCA_Min",
            "PCA_Max",
            "PCA_Abs_Mean",
            "PCA_Abs_Max",
            "PCA_L2_Norm",
        ]

        np.testing.assert_array_equal(
            transformer.get_feature_names_out(),
            expected,
        )

    def test_unique_feature_names(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        names = transformer.get_feature_names_out()

        assert len(names) == len(set(names))

    def test_explicit_input_feature_names(
        self,
        sample_data,
    ):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        np.testing.assert_array_equal(
            transformer.get_feature_names_out(
                sample_data.columns
            ),
            transformer.get_feature_names_out(),
        )

    def test_invalid_input_feature_names(
        self,
        sample_data,
    ):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        with pytest.raises(
            ValueError,
            match="input_features",
        ):
            transformer.get_feature_names_out(
                ["invalid_feature"]
            )


class TestInputValidation:
    """Test rejection of invalid input data."""

    def test_non_dataframe_input(self):
        transformer = FraudFeatureTransformer()

        with pytest.raises(TypeError, match="DataFrame"):
            transformer.fit(np.zeros((4, 30)))

    def test_empty_dataframe(self, sample_data):
        with pytest.raises(ValueError, match="empty"):
            FraudFeatureTransformer().fit(
                sample_data.iloc[:0]
            )

    @pytest.mark.parametrize(
        "column",
        ["Time", "Amount", "V1", "V28"],
    )
    def test_missing_required_column(
        self,
        sample_data,
        column,
    ):
        invalid = sample_data.drop(columns=[column])

        with pytest.raises(
            ValueError,
            match="Missing required features",
        ):
            FraudFeatureTransformer().fit(invalid)

    def test_unexpected_column(self, sample_data):
        invalid = sample_data.assign(Unknown=1.0)

        with pytest.raises(
            ValueError,
            match="Unexpected features",
        ):
            FraudFeatureTransformer().fit(invalid)

    def test_target_column_rejected(self, sample_data):
        invalid = sample_data.assign(Class=0)

        with pytest.raises(ValueError, match="Class"):
            FraudFeatureTransformer().fit(invalid)

    def test_duplicate_column_names(self, sample_data):
        invalid = pd.concat(
            [sample_data, sample_data[["V1"]]],
            axis=1,
        )

        with pytest.raises(ValueError, match="Duplicate"):
            FraudFeatureTransformer().fit(invalid)

    @pytest.mark.parametrize(
        "column",
        ["Time", "Amount", "V1"],
    )
    def test_missing_values(self, sample_data, column):
        invalid = sample_data.copy()

        invalid.loc[10, column] = np.nan

        with pytest.raises(
            ValueError,
            match="missing values",
        ):
            FraudFeatureTransformer().fit(invalid)

    @pytest.mark.parametrize(
        "value",
        [np.inf, -np.inf],
    )
    def test_infinite_values(self, sample_data, value):
        invalid = sample_data.copy()

        invalid.loc[10, "V1"] = value

        with pytest.raises(
            ValueError,
            match="non-finite",
        ):
            FraudFeatureTransformer().fit(invalid)

    @pytest.mark.parametrize(
        "value",
        ["invalid", True, 1 + 2j],
    )
    def test_invalid_data_types(self, sample_data, value):
        invalid = sample_data.copy()

        invalid["V1"] = value

        with pytest.raises(
            TypeError,
            match="Invalid numeric features",
        ):
            FraudFeatureTransformer().fit(invalid)

    @pytest.mark.parametrize(
        "column",
        ["Time", "Amount"],
    )
    def test_negative_values(self, sample_data, column):
        invalid = sample_data.copy()

        invalid.loc[10, column] = -1.0

        with pytest.raises(
            ValueError,
            match="non-negative",
        ):
            FraudFeatureTransformer().fit(invalid)

    def test_negative_pca_values_allowed(
        self,
        sample_data,
    ):
        result = FraudFeatureTransformer().fit_transform(
            sample_data
        )

        assert result.loc[20, "V1"] == -1.0

    def test_invalid_transform_input(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        invalid = sample_data.copy()
        invalid.loc[10, "Amount"] = np.nan

        with pytest.raises(
            ValueError,
            match="missing values",
        ):
            transformer.transform(invalid)

    def test_non_finite_generated_features(
        self,
        sample_data,
    ):
        invalid = sample_data.copy()

        invalid.loc[10, "V1"] = 1e308

        transformer = FraudFeatureTransformer().fit(
            invalid
        )

        with np.errstate(over="ignore", invalid="ignore"):
            with pytest.raises(
                ValueError,
                match="non-finite",
            ):
                transformer.transform(invalid)


class TestFittedState:
    """Test fitted state and schema consistency."""

    def test_transform_before_fit(self, sample_data):
        transformer = FraudFeatureTransformer()

        with pytest.raises(NotFittedError):
            transformer.transform(sample_data)

    def test_feature_names_before_fit(self):
        transformer = FraudFeatureTransformer()

        with pytest.raises(NotFittedError):
            transformer.get_feature_names_out()

    def test_changed_column_order(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        reordered = sample_data[
            sample_data.columns[::-1]
        ]

        with pytest.raises(
            ValueError,
            match="order",
        ):
            transformer.transform(reordered)

    def test_missing_column_after_fit(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        invalid = sample_data.drop(columns=["V1"])

        with pytest.raises(
            ValueError,
            match="Missing required features",
        ):
            transformer.transform(invalid)


class TestScikitLearnCompatibility:
    """Test Scikit-learn integration."""

    def test_pipeline_compatibility(self, sample_data):
        pipeline = Pipeline([
            (
                "feature_engineering",
                FraudFeatureTransformer(),
            ),
        ])

        result = pipeline.fit_transform(sample_data)

        expected = (
            FraudFeatureTransformer()
            .fit_transform(sample_data)
        )

        pd.testing.assert_frame_equal(
            result,
            expected,
        )

    def test_pipeline_feature_names(self, sample_data):
        pipeline = Pipeline([
            (
                "feature_engineering",
                FraudFeatureTransformer(),
            ),
        ])

        result = pipeline.fit_transform(sample_data)

        np.testing.assert_array_equal(
            pipeline.get_feature_names_out(),
            result.columns.to_numpy(),
        )

    def test_clone_preserves_parameters(self):
        transformer = FraudFeatureTransformer(
            include_time=False,
            include_amount=True,
            include_pca=False,
        )

        cloned = clone(transformer)

        assert cloned.get_params() == (
            transformer.get_params()
        )

        assert cloned is not transformer

    def test_clone_is_unfitted(self, sample_data):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        cloned = clone(transformer)

        with pytest.raises(NotFittedError):
            cloned.transform(sample_data)

    def test_set_params(self, sample_data):
        transformer = FraudFeatureTransformer()

        transformer.set_params(
            include_time=False,
            include_pca=False,
        )

        result = transformer.fit_transform(sample_data)

        assert result.shape[1] == 32


class TestSerialization:
    """Test transformer persistence."""

    def test_joblib_round_trip(
        self,
        sample_data,
        tmp_path,
    ):
        transformer = FraudFeatureTransformer().fit(
            sample_data
        )

        expected = transformer.transform(sample_data)

        file_path = tmp_path / "transformer.joblib"

        joblib.dump(transformer, file_path)

        loaded_transformer = joblib.load(file_path)

        actual = loaded_transformer.transform(
            sample_data
        )

        pd.testing.assert_frame_equal(
            actual,
            expected,
        )

        assert loaded_transformer.get_params() == (
            transformer.get_params()
        )

        np.testing.assert_array_equal(
            loaded_transformer.get_feature_names_out(),
            transformer.get_feature_names_out(),
        )
