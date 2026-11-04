import torch
from torch import nn


class CNNRegressor(nn.Module):
    """1D CNN for fixed-window C-MAPSS RUL regression.

    Input shape: (batch, sequence_length, features)
    Conv1d expects: (batch, channels, sequence_length)
    """

    def __init__(
        self,
        input_size: int,
        channels: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(input_size, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        self.head = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, time, features) -> (batch, features, time)
        x = x.transpose(1, 2)
        return self.head(self.features(x)).squeeze(-1)
