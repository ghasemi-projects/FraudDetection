"""Multilayer perceptron for binary fraud detection."""

import torch
from torch import nn


class FraudMLP(nn.Module):
    """Feedforward neural network for fraud classification."""

    def __init__(self, input_dim: int = 30) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one raw logit per transaction."""
        return self.network(x).squeeze(-1)