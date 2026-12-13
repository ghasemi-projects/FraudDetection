"""Training pipeline for the fraud detection neural network."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fraud_detection.models.mlp import FraudMLP


@dataclass
class TrainingResult:
    """Store the trained model and training information."""

    model: FraudMLP
    scaler: RobustScaler
    history: pd.DataFrame
    best_epoch: int
    best_average_precision: float
    elapsed_seconds: float


def create_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    random_state: int = 42,
) -> DataLoader:
    """Convert NumPy arrays into a PyTorch DataLoader."""

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )

    generator = torch.Generator()
    generator.manual_seed(random_state)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        drop_last=shuffle and len(dataset) % batch_size == 1,
    )


def train_one_epoch(
    model: FraudMLP,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0
    total_samples = 0

    for features, labels in dataloader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(features)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

    return total_loss / total_samples


@torch.inference_mode()
def validate_model(
    model: FraudMLP,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Calculate validation loss and Average Precision."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    probabilities = []
    targets = []

    for features, labels in dataloader:
        features = features.to(device)
        labels = labels.to(device)

        logits = model(features)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

        probabilities.append(
            torch.sigmoid(logits).cpu().numpy()
        )

        targets.append(labels.cpu().numpy())

    y_true = np.concatenate(targets)
    y_proba = np.concatenate(probabilities)

    average_precision = average_precision_score(
        y_true,
        y_proba,
    )

    return (
        total_loss / total_samples,
        float(average_precision),
    )


@torch.inference_mode()
def predict_probabilities(
    model: FraudMLP,
    X: pd.DataFrame,
    scaler: RobustScaler,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    """Predict fraud probabilities for unseen transactions."""

    model.to(device)
    model.eval()

    X_scaled = scaler.transform(X)

    features = torch.tensor(
        X_scaled,
        dtype=torch.float32,
    )

    dataloader = DataLoader(
        TensorDataset(features),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    probabilities = []

    for (batch,) in dataloader:
        logits = model(batch.to(device))

        probabilities.append(
            torch.sigmoid(logits).cpu().numpy()
        )

    return np.concatenate(probabilities)


def train_mlp(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
    device: torch.device,
    verbose: bool = True,
) -> TrainingResult:
    """Train an MLP using an internal validation split."""

    start_time = perf_counter()

    random_state = config["random_state"]

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(random_state)

    # Internal validation split for early stopping.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X,
        y,
        test_size=config["validation_size"],
        random_state=random_state,
        stratify=y,
    )

    # Fit preprocessing only on the internal training data.
    scaler = RobustScaler()

    X_fit_scaled = scaler.fit_transform(X_fit)
    X_val_scaled = scaler.transform(X_val)

    train_loader = create_dataloader(
        X_fit_scaled,
        y_fit.to_numpy(),
        batch_size=config["batch_size"],
        shuffle=True,
        random_state=random_state,
    )

    val_loader = create_dataloader(
        X_val_scaled,
        y_val.to_numpy(),
        batch_size=config["batch_size"],
    )

    model = FraudMLP(
        input_dim=X.shape[1],
    ).to(device)

    positive_weight = torch.tensor(
        [config["positive_weight"]],
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config["scheduler_factor"],
        patience=config["scheduler_patience"],
    )

    best_score = -np.inf
    best_epoch = 0
    best_state = None

    patience_counter = 0
    history = []

    for epoch in range(1, config["max_epochs"] + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_loss, val_ap = validate_model(
            model,
            val_loader,
            criterion,
            device,
        )

        learning_rate = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "Epoch": epoch,
                "Train Loss": train_loss,
                "Validation Loss": val_loss,
                "Validation AP": val_ap,
                "Learning Rate": learning_rate,
            }
        )

        scheduler.step(val_ap)

        if verbose:
            print(
                f"Epoch {epoch:02d} | "
                f"Train Loss: {train_loss:.5f} | "
                f"Val Loss: {val_loss:.5f} | "
                f"Val AP: {val_ap:.5f}"
            )

        if val_ap > best_score + config["min_delta"]:
            best_score = val_ap
            best_epoch = epoch

            best_state = deepcopy(model.state_dict())

            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= config["patience"]:
            if verbose:
                print(f"Early stopping at epoch {epoch}.")

            break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was created.")

    model.load_state_dict(best_state)
    model.to("cpu")
    model.eval()

    return TrainingResult(
        model=model,
        scaler=scaler,
        history=pd.DataFrame(history),
        best_epoch=best_epoch,
        best_average_precision=float(best_score),
        elapsed_seconds=perf_counter() - start_time,
    )