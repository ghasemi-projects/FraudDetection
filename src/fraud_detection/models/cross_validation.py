from pathlib import Path

import joblib
import pandas as pd
import torch

from fraud_detection.evaluation import (
    calculate_dataset_fingerprint,
    validate_cv_splits,
)
from fraud_detection.models.mlp import FraudMLP
from fraud_detection.models.trainer import (
    TrainingResult,
    train_mlp,
)


def run_mlp_cross_validation(
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: list,
    config: dict,
    device: torch.device,
    checkpoint_dir: str | Path,
    completed_results: list[TrainingResult] | None = None,
    verbose: bool = True,
) -> list[TrainingResult]:
    """Run stratified cross-validation for the MLP model."""

    validate_cv_splits(cv_splits, y)

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    completed_results = list(completed_results or [])

    if len(completed_results) > len(cv_splits):
        raise ValueError(
            "Too many completed fold results."
        )

    results = []

    for fold_number, (train_idx, val_idx) in enumerate(
        cv_splits,
        start=1,
    ):
        X_fold_train = X.iloc[train_idx]
        y_fold_train = y.iloc[train_idx]

        checkpoint_path = (
            checkpoint_dir / f"fold_{fold_number:02d}.joblib"
        )

        metadata = {
            "fold": fold_number,
            "dataset_fingerprint": calculate_dataset_fingerprint(
                X_fold_train,
                y_fold_train,
            ),
            "config": config.copy(),
            "validation_indices": val_idx.tolist(),
        }

        if verbose:
            print(
                f"\n{'=' * 60}\n"
                f"MLP | Fold {fold_number}/{len(cv_splits)}\n"
                f"{'=' * 60}"
            )

        if checkpoint_path.exists():
            # Load only trusted, locally generated checkpoints.
            checkpoint = joblib.load(checkpoint_path)

            if checkpoint["metadata"] != metadata:
                raise ValueError(
                    f"Incompatible checkpoint: {checkpoint_path}"
                )

            result = checkpoint["result"]

            if verbose:
                print("Existing checkpoint loaded.")

        elif fold_number <= len(completed_results):
            previous_result = completed_results[
                fold_number - 1
            ]

            result = TrainingResult(
                model=previous_result.model,
                scaler=previous_result.scaler,
                history=previous_result.history,
                best_epoch=previous_result.best_epoch,
                best_average_precision=(
                    previous_result.best_average_precision
                ),
                elapsed_seconds=previous_result.elapsed_seconds,
            )

        else:
            result = train_mlp(
                X=X_fold_train,
                y=y_fold_train,
                config=config,
                device=device,
                verbose=verbose,
            )

        if not isinstance(result.model, FraudMLP):
            raise TypeError(
                f"Incorrect model architecture in fold "
                f"{fold_number}."
            )

        result.model.cpu()
        result.model.eval()

        if not checkpoint_path.exists():
            temporary_path = checkpoint_path.with_suffix(
                ".tmp"
            )

            joblib.dump(
                {
                    "metadata": metadata,
                    "result": result,
                },
                temporary_path,
                compress=3,
            )

            temporary_path.replace(checkpoint_path)

            if verbose:
                print("Checkpoint saved.")

        results.append(result)

        if verbose:
            print(
                f"Best epoch: {result.best_epoch}\n"
                f"Best validation AP: "
                f"{result.best_average_precision:.6f}\n"
                f"Training time: "
                f"{result.elapsed_seconds / 60:.2f} min"
            )

    return results