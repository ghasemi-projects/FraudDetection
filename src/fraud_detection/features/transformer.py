
"""Reusable feature engineering transformer for fraud detection."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class FraudFeatureTransformer(TransformerMixin, BaseEstimator):
    """Generate deterministic features for fraud detection."""

    PCA_COLUMNS = tuple(f"V{i}" for i in range(1, 29))

    ORIGINAL_FEATURES = (
        "Time",
        *PCA_COLUMNS,
        "Amount",
    )

    TIME_FEATURES = (
        "Time_Hour",
        "Time_Sin",
        "Time_Cos",
    )

    AMOUNT_FEATURES = (
        "Amount_Log",
        "Amount_Is_Zero",
    )

    PCA_FEATURES = (
        "PCA_Mean",
        "PCA_Std",
        "PCA_Min",
        "PCA_Max",
        "PCA_Abs_Mean",
        "PCA_Abs_Max",
        "PCA_L2_Norm",
    )

    SECONDS_PER_HOUR = 3600
    HOURS_PER_DAY = 24

    def __init__(
        self,
        include_time: bool = True,
        include_amount: bool = True,
        include_pca: bool = True,
    ):
        self.include_time = include_time
        self.include_amount = include_amount
        self.include_pca = include_pca

    def fit(self, X: pd.DataFrame, y=None):
        """Validate input and record the feature schema."""
        self._validate_parameters()
        self._validate_input(X)

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object,
        )

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Generate enabled feature groups."""
        check_is_fitted(
            self,
            ["feature_names_in_", "n_features_in_"],
        )

        self._validate_parameters()
        self._validate_input(X)

        if not np.array_equal(
            X.columns.to_numpy(),
            self.feature_names_in_,
        ):
            raise ValueError(
                "Input feature names or order differ "
                "from the fitted schema."
            )

        result = X.copy()

        if self.include_time:
            self._add_time_features(result)

        if self.include_amount:
            self._add_amount_features(result)

        if self.include_pca:
            self._add_pca_features(result)

        if not np.isfinite(
            result.to_numpy(dtype=np.float64)
        ).all():
            raise ValueError(
                "Feature engineering produced non-finite values."
            )

        return result

    def get_feature_names_out(
        self,
        input_features=None,
    ) -> np.ndarray:
        """Return output feature names in transformation order."""
        check_is_fitted(self, "feature_names_in_")

        self._validate_parameters()

        if input_features is not None:
            input_features = np.asarray(
                input_features,
                dtype=object,
            )

            if not np.array_equal(
                input_features,
                self.feature_names_in_,
            ):
                raise ValueError(
                    "input_features must match feature_names_in_."
                )

        feature_names = self.feature_names_in_.tolist()

        if self.include_time:
            feature_names.extend(self.TIME_FEATURES)

        if self.include_amount:
            feature_names.extend(self.AMOUNT_FEATURES)

        if self.include_pca:
            feature_names.extend(self.PCA_FEATURES)

        return np.asarray(
            feature_names,
            dtype=object,
        )

    def _validate_parameters(self) -> None:
        """Validate feature group configuration."""
        parameters = {
            "include_time": self.include_time,
            "include_amount": self.include_amount,
            "include_pca": self.include_pca,
        }

        for name, value in parameters.items():
            if not isinstance(value, bool):
                raise TypeError(
                    f"{name} must be a boolean."
                )

    @classmethod
    def _validate_input(cls, X: pd.DataFrame) -> None:
        """Validate the raw transaction feature schema."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if X.empty:
            raise ValueError(
                "Input DataFrame must not be empty."
            )

        if X.columns.duplicated().any():
            raise ValueError(
                "Duplicate column names are not allowed."
            )

        if "Class" in X.columns:
            raise ValueError(
                "Target column 'Class' must not be included."
            )

        missing_columns = [
            column
            for column in cls.ORIGINAL_FEATURES
            if column not in X.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required features: {missing_columns}"
            )

        unexpected_columns = [
            column
            for column in X.columns
            if column not in cls.ORIGINAL_FEATURES
        ]

        if unexpected_columns:
            raise ValueError(
                f"Unexpected features: {unexpected_columns}"
            )

        invalid_columns = [
            column
            for column in X.columns
            if (
                not pd.api.types.is_numeric_dtype(X[column])
                or pd.api.types.is_bool_dtype(X[column])
                or pd.api.types.is_complex_dtype(X[column])
            )
        ]

        if invalid_columns:
            raise TypeError(
                f"Invalid numeric features: {invalid_columns}"
            )

        if X.isna().any().any():
            raise ValueError(
                "Input contains missing values."
            )

        if not np.isfinite(
            X.to_numpy(dtype=np.float64)
        ).all():
            raise ValueError(
                "Input contains non-finite values."
            )

        if (X["Amount"] < 0).any():
            raise ValueError(
                "Transaction amounts must be non-negative."
            )

        if (X["Time"] < 0).any():
            raise ValueError(
                "Transaction times must be non-negative."
            )

    @classmethod
    def _add_time_features(
        cls,
        dataset: pd.DataFrame,
    ) -> None:
        """Generate relative and cyclical time features."""
        dataset["Time_Hour"] = (
            dataset["Time"] / cls.SECONDS_PER_HOUR
        ) % cls.HOURS_PER_DAY

        angle = (
            2 * np.pi * dataset["Time_Hour"]
            / cls.HOURS_PER_DAY
        )

        dataset["Time_Sin"] = np.sin(angle)
        dataset["Time_Cos"] = np.cos(angle)

    @staticmethod
    def _add_amount_features(
        dataset: pd.DataFrame,
    ) -> None:
        """Generate transaction amount features."""
        dataset["Amount_Log"] = np.log1p(
            dataset["Amount"]
        )

        dataset["Amount_Is_Zero"] = (
            dataset["Amount"] == 0
        ).astype("int8")

    @classmethod
    def _add_pca_features(
        cls,
        dataset: pd.DataFrame,
    ) -> None:
        """Generate row-wise PCA statistical features."""
        pca_data = dataset[list(cls.PCA_COLUMNS)]

        dataset["PCA_Mean"] = pca_data.mean(axis=1)

        dataset["PCA_Std"] = pca_data.std(
            axis=1,
            ddof=0,
        )

        dataset["PCA_Min"] = pca_data.min(axis=1)

        dataset["PCA_Max"] = pca_data.max(axis=1)

        dataset["PCA_Abs_Mean"] = (
            pca_data.abs().mean(axis=1)
        )

        dataset["PCA_Abs_Max"] = (
            pca_data.abs().max(axis=1)
        )

        dataset["PCA_L2_Norm"] = np.linalg.norm(
            pca_data.to_numpy(dtype=np.float64),
            axis=1,
        )
