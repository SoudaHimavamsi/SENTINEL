import torch
from torch import nn


class MultiStepLSTMRegressor(nn.Module):
    """LSTM regressor that predicts a fixed RUL horizon.

    Input shape is ``(batch, sequence_length, features)`` and output shape is
    ``(batch, horizon)``. Each output column is the predicted RUL at one future
    cycle offset.
    """

    def __init__(
        self,
        input_size: int,
        horizon: int = 5,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.horizon = int(horizon)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, self.horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(x)
        return self.head(sequence_output[:, -1, :])
