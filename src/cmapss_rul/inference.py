from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .contracts import (
    ForecastResult,
    PredictionResult,
    UncertaintyEstimate,
    utc_now_iso,
)
from .models import (
    CNNLSTMRegressor,
    CNNRegressor,
    LSTMRegressor,
    MultiStepLSTMRegressor,
)


MODEL_CONSTRUCTORS = {
    "lstm": LSTMRegressor,
    "cnn": CNNRegressor,
    "cnn_lstm": CNNLSTMRegressor,
    "lstm_multistep": MultiStepLSTMRegressor,
}


def build_model_from_checkpoint(checkpoint: dict[str, Any]) -> tuple[nn.Module, str, dict]:
    model_type = checkpoint.get("model_type", "lstm")
    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing a valid model_config.")
    if model_type not in MODEL_CONSTRUCTORS:
        raise ValueError(f"Unsupported checkpoint model_type: {model_type}")
    return MODEL_CONSTRUCTORS[model_type](**config), model_type, config


def _as_batch(window: np.ndarray | torch.Tensor, input_size: int) -> torch.Tensor:
    array = torch.as_tensor(window, dtype=torch.float32)
    if array.ndim == 2:
        array = array.unsqueeze(0)
    if array.ndim != 3 or array.shape[2] != input_size:
        raise ValueError(
            f"Expected window shape (sequence, {input_size}) or "
            f"(batch, sequence, {input_size}); got {tuple(array.shape)}."
        )
    if not torch.isfinite(array).all():
        raise ValueError("Sensor window contains NaN or infinite values.")
    return array


@contextmanager
def _mc_dropout_mode(model: nn.Module):
    """Keep normal evaluation behavior while enabling stochastic dropout."""
    was_training = {module: module.training for module in model.modules()}
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            module.train()
        elif isinstance(module, nn.LSTM) and module.dropout > 0:
            module.train()
    try:
        yield
    finally:
        for module, training in was_training.items():
            module.train(training)


def _uncertainty(samples: np.ndarray, confidence: float) -> UncertaintyEstimate:
    alpha = (1.0 - confidence) / 2.0
    return UncertaintyEstimate(
        std=np.std(samples, axis=0, ddof=1),
        lower=np.quantile(samples, alpha, axis=0),
        upper=np.quantile(samples, 1.0 - alpha, axis=0),
        samples=samples.shape[0],
        confidence=confidence,
    )


class RULPredictor:
    """Load a saved checkpoint and expose scalar, multi-step, and MC inference."""

    def __init__(
        self,
        model: nn.Module,
        model_type: str,
        model_config: dict[str, Any],
        device: str | torch.device | None = None,
        model_version: str = "unknown",
    ):
        self.model = model
        self.model_type = model_type
        self.model_config = dict(model_config)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_version = model_version
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
    ) -> "RULPredictor":
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        resolved_device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint = torch.load(
            checkpoint_path, map_location=resolved_device, weights_only=False
        )
        model, model_type, config = build_model_from_checkpoint(checkpoint)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        version = str(checkpoint.get("model_version", checkpoint_path.stem))
        return cls(model, model_type, config, resolved_device, version)

    @property
    def input_size(self) -> int:
        return int(self.model_config["input_size"])

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "model_config": self.model_config,
            "model_version": self.model_version,
            "input_size": self.input_size,
            "device": str(self.device),
        }

    def _forward(self, window: np.ndarray | torch.Tensor) -> np.ndarray:
        batch = _as_batch(window, self.input_size).to(self.device)
        self.model.eval()
        with torch.inference_mode():
            output = self.model(batch).detach().cpu().numpy()
        return np.asarray(output, dtype=np.float32)

    def _forecast_output(self, output: np.ndarray, horizon: int) -> np.ndarray:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        output = np.asarray(output, dtype=np.float32)
        if output.ndim == 2 and output.shape[1] > 1:
            if horizon > output.shape[1]:
                raise ValueError(
                    f"Requested horizon {horizon} exceeds checkpoint horizon "
                    f"{output.shape[1]}."
                )
            return output[:, :horizon]
        scalar = output.reshape(-1, 1)
        offsets = np.arange(1, horizon + 1, dtype=np.float32)
        return np.maximum(scalar - offsets[None, :], 0.0)

    def predict(
        self,
        window: np.ndarray | torch.Tensor,
        engine_id: int,
        timestamp: str | None = None,
    ) -> PredictionResult:
        output = self._forward(window)
        if output.ndim == 2:
            output = output[:, 0]
        output = output.reshape(-1)
        if len(output) != 1:
            raise ValueError("predict requires exactly one sensor window.")
        return PredictionResult(
            engine_id=engine_id,
            predicted_rul=float(max(output[0], 0.0)),
            timestamp=timestamp or utc_now_iso(),
            model_version=self.model_version,
            model_type=self.model_type,
        )

    def forecast(
        self,
        window: np.ndarray | torch.Tensor,
        engine_id: int,
        horizon: int,
        timestamp: str | None = None,
    ) -> ForecastResult:
        output = self._forecast_output(self._forward(window), horizon)
        if output.shape[0] != 1:
            raise ValueError("forecast requires exactly one sensor window.")
        return ForecastResult(
            engine_id=engine_id,
            predictions=output[0],
            offsets=np.arange(1, horizon + 1),
            timestamp=timestamp or utc_now_iso(),
            model_version=self.model_version,
            model_type=self.model_type,
        )

    def _mc_samples(
        self,
        window: np.ndarray | torch.Tensor,
        samples: int,
        horizon: int | None,
    ) -> np.ndarray:
        if samples < 2:
            raise ValueError("samples must be >= 2.")
        batch = _as_batch(window, self.input_size).to(self.device)
        outputs = []
        with _mc_dropout_mode(self.model):
            with torch.no_grad():
                for _ in range(samples):
                    raw = self.model(batch).detach().cpu().numpy()
                    if horizon is None:
                        values = raw[:, :1] if raw.ndim == 2 else raw.reshape(-1, 1)
                    else:
                        values = self._forecast_output(raw, horizon)
                    outputs.append(np.maximum(values, 0.0))
        return np.concatenate(outputs, axis=0).astype(np.float32)

    def predict_mc_dropout(
        self,
        window: np.ndarray | torch.Tensor,
        engine_id: int,
        samples: int = 30,
        confidence: float = 0.95,
        timestamp: str | None = None,
    ) -> PredictionResult:
        draws = self._mc_samples(window, samples, horizon=None)
        estimate = _uncertainty(draws, confidence)
        return PredictionResult(
            engine_id=engine_id,
            predicted_rul=float(np.mean(draws[:, 0])),
            timestamp=timestamp or utc_now_iso(),
            model_version=self.model_version,
            model_type=self.model_type,
            uncertainty=estimate,
        )

    def forecast_mc_dropout(
        self,
        window: np.ndarray | torch.Tensor,
        engine_id: int,
        horizon: int,
        samples: int = 30,
        confidence: float = 0.95,
        timestamp: str | None = None,
    ) -> ForecastResult:
        draws = self._mc_samples(window, samples, horizon=horizon)
        estimate = _uncertainty(draws, confidence)
        return ForecastResult(
            engine_id=engine_id,
            predictions=np.mean(draws, axis=0),
            offsets=np.arange(1, horizon + 1),
            timestamp=timestamp or utc_now_iso(),
            model_version=self.model_version,
            model_type=self.model_type,
            uncertainty=estimate,
        )
