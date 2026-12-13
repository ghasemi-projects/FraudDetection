"""Aggregation and comparison of model evaluation results."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from fraud_detection.evaluation.cross_validation import (
    CrossValidationResult,
)
from fraud_detection.evaluation.metrics import (
    METRIC_NAMES,
    PRIMARY_METRIC,
)

METRIC_DISPLAY_NAMES = {
    "average_precision": "Average Precision",
    "roc_auc": "ROC-AUC",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "f2": "F2",
    "balanced_accuracy": "Balanced Accuracy",
    "mcc": "MCC",
    "specificity": "Specificity",
    "accuracy": "Accuracy",
}


def _validate_fold_results(
    fold_results: pd.DataFrame,
) -> None:
    """Validate cross-validation result tables."""
    if not isinstance(fold_results, pd.DataFrame):
        raise TypeError(
            "fold_results must be a pandas DataFrame."
        )

    if len(fold_results) < 2:
        raise ValueError(
            "At least two fold results are required."
        )

    if not fold_results.columns.is_unique:
        raise ValueError(
            "Fold result columns must be unique."
        )

    required_columns = {
        "Fold",
        *METRIC_NAMES,
        "fit_time",
        "score_time",
    }

    missing_columns = required_columns.difference(
        fold_results.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}."
        )

    folds = fold_results["Fold"].to_numpy()

    if folds.dtype.kind not in "iu":
        raise TypeError("Fold identifiers must be integers.")

    if not np.array_equal(
        np.sort(folds),
        np.arange(1, len(fold_results) + 1),
    ):
        raise ValueError("Invalid fold identifiers.")

    for column in (*METRIC_NAMES, "fit_time", "score_time"):
        values = fold_results[column].to_numpy()

        if values.dtype.kind not in "iuf":
            raise TypeError(
                f"{column} must contain numeric values."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                f"{column} contains non-finite values."
            )

        if column in ("fit_time", "score_time"):
            if np.any(values < 0):
                raise ValueError(
                    f"{column} contains negative values."
                )

        else:
            lower_bound = -1.0 if column == "mcc" else 0.0

            if (
                np.any(values < lower_bound - 1e-10)
                or np.any(values > 1.0 + 1e-10)
            ):
                raise ValueError(
                    f"{column} contains out-of-range values."
                )


def _validate_results(
    results: Sequence[CrossValidationResult],
) -> None:
    """Validate a collection of model evaluation results."""
    if not results:
        raise ValueError(
            "At least one evaluation result is required."
        )

    model_names = []

    for result in results:
        if not isinstance(result, CrossValidationResult):
            raise TypeError(
                "All results must be CrossValidationResult objects."
            )

        _validate_fold_results(result.fold_results)

        if len(result.fold_results) != result.n_splits:
            raise ValueError(
                "Fold results do not match the number of splits."
            )

        model_names.append(result.model_name)

    if len(set(model_names)) != len(model_names):
        raise ValueError("Model names must be unique.")

    reference = results[0]

    for result in results[1:]:
        if result.n_splits != reference.n_splits:
            raise ValueError(
                "Models must use the same number of CV folds."
            )

        for reference_split, current_split in zip(
            reference.cv_splits,
            result.cv_splits,
            strict=True,
        ):
            if not all(
                np.array_equal(left, right)
                for left, right in zip(
                    reference_split,
                    current_split,
                    strict=True,
                )
            ):
                raise ValueError(
                    "Models must use identical CV splits."
                )

        if not result.oof_predictions.index.equals(
            reference.oof_predictions.index
        ):
            raise ValueError(
                "Models must use identical sample indices."
            )

        if not np.array_equal(
            result.oof_predictions["Actual"].to_numpy(),
            reference.oof_predictions["Actual"].to_numpy(),
        ):
            raise ValueError(
                "Models must use identical target labels."
            )


def summarize_fold_results(
    fold_results: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize evaluation metrics across CV folds."""
    _validate_fold_results(fold_results)

    rows = []

    for metric in METRIC_NAMES:
        values = fold_results[metric]

        rows.append(
            {
                "Metric": metric,
                "Mean": float(values.mean()),
                "Std": float(values.std(ddof=1)),
                "Min": float(values.min()),
                "Max": float(values.max()),
            }
        )

    return pd.DataFrame(rows)


def summarize_oof_metrics(
    result: CrossValidationResult,
) -> pd.DataFrame:
    """Convert pooled OOF metrics into a summary table."""
    rows = []

    for metric in METRIC_NAMES:
        if metric not in result.oof_metrics:
            raise ValueError(
                f"Missing OOF metric: {metric}."
            )

        value = float(result.oof_metrics[metric])

        if not np.isfinite(value):
            raise ValueError(
                f"Non-finite OOF metric: {metric}."
            )

        lower_bound = -1.0 if metric == "mcc" else 0.0

        if not lower_bound - 1e-10 <= value <= 1.0 + 1e-10:
            raise ValueError(
                f"Out-of-range OOF metric: {metric}."
            )

        rows.append(
            {
                "Metric": metric,
                "OOF Score": value,
            }
        )

    return pd.DataFrame(rows)


def compare_cv_and_oof(
    result: CrossValidationResult,
) -> pd.DataFrame:
    """Compare mean fold metrics with pooled OOF metrics."""
    cv_summary = summarize_fold_results(
        result.fold_results
    )

    oof_summary = summarize_oof_metrics(result)

    comparison = cv_summary[
        ["Metric", "Mean", "Std"]
    ].merge(
        oof_summary,
        on="Metric",
        validate="one_to_one",
    )

    comparison = comparison.rename(
        columns={
            "Mean": "CV Mean",
            "Std": "CV Std",
        }
    )

    comparison["Difference"] = (
        comparison["OOF Score"]
        - comparison["CV Mean"]
    )

    return comparison


def summarize_model(
    result: CrossValidationResult,
) -> dict[str, str | float | int]:
    """Create a consolidated model performance record."""
    _validate_fold_results(result.fold_results)

    record = {
        "Model": result.model_name,
        "CV Folds": result.n_splits,
    }

    for metric in METRIC_NAMES:
        display_name = METRIC_DISPLAY_NAMES[metric]

        record[display_name] = float(
            result.fold_results[metric].mean()
        )

    record["AP Std"] = float(
        result.fold_results[PRIMARY_METRIC].std(ddof=1)
    )

    record["OOF Average Precision"] = float(
        result.oof_metrics[PRIMARY_METRIC]
    )

    record["Mean Fit Time (s)"] = result.mean_fit_time
    record["Total Fit Time (s)"] = result.total_fit_time
    record["Mean Score Time (s)"] = result.mean_score_time
    record["Elapsed Time (s)"] = result.elapsed_seconds

    return record


def compare_models(
    results: Sequence[CrossValidationResult],
    primary_metric: str = PRIMARY_METRIC,
) -> pd.DataFrame:
    """Compare and rank models evaluated on identical CV splits."""
    _validate_results(results)

    if primary_metric not in METRIC_NAMES:
        raise ValueError(
            f"Unsupported primary metric: {primary_metric}."
        )

    comparison = pd.DataFrame(
        [
            summarize_model(result)
            for result in results
        ]
    )

    metric_column = METRIC_DISPLAY_NAMES[
        primary_metric
    ]

    comparison = comparison.sort_values(
        metric_column,
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "Rank",
        comparison[metric_column].rank(
            method="min",
            ascending=False,
        ).astype(int),
    )

    return comparison


def summarize_model_stability(
    results: Sequence[CrossValidationResult],
    metric: str = PRIMARY_METRIC,
) -> pd.DataFrame:
    """Summarize variability across cross-validation folds."""
    _validate_results(results)

    if metric not in METRIC_NAMES:
        raise ValueError(
            f"Unsupported stability metric: {metric}."
        )

    rows = []

    for result in results:
        values = result.fold_results[metric]

        mean = float(values.mean())
        std = float(values.std(ddof=1))

        relative_variability = (
            std / mean * 100
            if mean > 0
            else np.nan
        )

        rows.append(
            {
                "Model": result.model_name,
                "Metric": metric,
                "Mean": mean,
                "Std": std,
                "Min": float(values.min()),
                "Max": float(values.max()),
                "Coefficient of Variation (%)": (
                    relative_variability
                ),
            }
        )

    stability = pd.DataFrame(rows)

    stability["Stability Rank"] = stability[
        "Std"
    ].rank(
        method="min",
        ascending=True,
    ).astype(int)

    return stability.sort_values(
        "Stability Rank",
        kind="stable",
    ).reset_index(drop=True)


def summarize_computational_efficiency(
    results: Sequence[CrossValidationResult],
) -> pd.DataFrame:
    """Compare observed fitting and scoring costs."""
    _validate_results(results)

    rows = []

    for result in results:
        rows.append(
            {
                "Model": result.model_name,
                "Average Precision": (
                    result.mean_average_precision
                ),
                "Mean Fit Time (s)": result.mean_fit_time,
                "Total CV Fit Time (s)": result.total_fit_time,
                "Mean Score Time (s)": result.mean_score_time,
                "Elapsed Time (s)": result.elapsed_seconds,
            }
        )

    efficiency = pd.DataFrame(rows)

    fastest_fit_time = efficiency[
        "Mean Fit Time (s)"
    ].min()

    if fastest_fit_time > 0:
        efficiency["Relative Training Cost"] = (
            efficiency["Mean Fit Time (s)"]
            / fastest_fit_time
        )
    else:
        efficiency["Relative Training Cost"] = np.nan

    efficiency["Efficiency Rank"] = efficiency[
        "Mean Fit Time (s)"
    ].rank(
        method="min",
        ascending=True,
    ).astype(int)

    return efficiency.sort_values(
        "Efficiency Rank",
        kind="stable",
    ).reset_index(drop=True)


def compare_against_benchmark(
    result: CrossValidationResult,
    benchmark_score: float,
    metric: str = PRIMARY_METRIC,
) -> dict[str, str | float | bool]:
    """Compare a model with an existing performance benchmark."""
    _validate_fold_results(result.fold_results)

    if metric not in METRIC_NAMES:
        raise ValueError(
            f"Unsupported benchmark metric: {metric}."
        )

    if isinstance(benchmark_score, (bool, np.bool_)):
        raise TypeError(
            "Benchmark score must be numeric."
        )

    if not isinstance(
        benchmark_score,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(
            "Benchmark score must be numeric."
        )

    benchmark_score = float(benchmark_score)

    if not np.isfinite(benchmark_score):
        raise ValueError(
            "Benchmark score must be finite."
        )

    lower_bound = -1.0 if metric == "mcc" else 0.0

    if not lower_bound <= benchmark_score <= 1.0:
        raise ValueError(
            "Benchmark score is outside the valid range."
        )

    model_score = float(
        result.fold_results[metric].mean()
    )

    difference = model_score - benchmark_score

    relative_improvement = (
        difference / benchmark_score * 100
        if benchmark_score > 0
        else np.nan
    )

    return {
        "Model": result.model_name,
        "Metric": metric,
        "Model Score": model_score,
        "Benchmark Score": benchmark_score,
        "Absolute Improvement": difference,
        "Relative Improvement (%)": relative_improvement,
        "Benchmark Exceeded": model_score > benchmark_score,
    }