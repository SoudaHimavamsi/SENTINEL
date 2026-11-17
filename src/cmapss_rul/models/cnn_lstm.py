import torch
from torch import nn


class CNNLSTMRegressor(nn.Module):
    """CNN feature extraction followed by LSTM temporal modelling.

    Input:  (batch, sequence_length, features)
    Output: (batch,) predicted RUL in cycles
    """

    def __init__(
        self,
        input_size: int,
        channels: int = 32,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            input_size=channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, time, features) -> (batch, features, time)
        x = x.transpose(1, 2)

        # Convolutions preserve sequence length.
        x = self.cnn(x)

        # Restore (batch, time, channels) for the LSTM.
        x = x.transpose(1, 2)
        sequence_output, _ = self.lstm(x)

        return self.head(sequence_output[:, -1, :]).squeeze(-1)
