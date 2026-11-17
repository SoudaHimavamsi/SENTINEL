from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite_vector(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a non-empty finite numeric vector.")
    return array


@dataclass(frozen=True)
class SensorObservation:
    engine_id: int
    values: np.ndarray
    timestamp: str
    feature_names: tuple[str, ...]

    def __post_init__(self):
        if int(self.engine_id) < 1:
            raise ValueError("engine_id must be positive.")
        values = _finite_vector(self.values, "values")
        if len(values) != len(self.feature_names):
            raise ValueError("values and feature_names must have equal length.")
        if not self.timestamp:
            raise ValueError("timestamp must be non-empty.")
        object.__setattr__(self, "values", values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": int(self.engine_id),
            "values": self.values.tolist(),
            "timestamp": self.timestamp,
            "feature_names": list(self.feature_names),
        }


@dataclass(frozen=True)
class UncertaintyEstimate:
    std: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    samples: int
    confidence: float

    def __post_init__(self):
        std = _finite_vector(self.std, "std")
        lower = _finite_vector(self.lower, "lower")
        upper = _finite_vector(self.upper, "upper")
        if not (len(std) == len(lower) == len(upper)):
            raise ValueError("Uncertainty arrays must have equal length.")
        if self.samples < 2:
            raise ValueError("samples must be >= 2.")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        object.__setattr__(self, "std", std)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def to_dict(self) -> dict[str, Any]:
        return {
            "std": self.std.tolist(),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "samples": int(self.samples),
            "confidence": float(self.confidence),
        }


@dataclass(frozen=True)
class PredictionResult:
    engine_id: int
    predicted_rul: float
    timestamp: str
    model_version: str
    model_type: str
    uncertainty: UncertaintyEstimate | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "engine_id": int(self.engine_id),
            "predicted_rul": float(self.predicted_rul),
            "timestamp": self.timestamp,
            "model_version": self.model_version,
            "model_type": self.model_type,
        }
        if self.uncertainty is not None:
            result["uncertainty"] = self.uncertainty.to_dict()
        return result


@dataclass(frozen=True)
class ForecastResult:
    engine_id: int
    predictions: np.ndarray
    offsets: np.ndarray
    timestamp: str
    model_version: str
    model_type: str
    uncertainty: UncertaintyEstimate | None = None

    def __post_init__(self):
        predictions = _finite_vector(self.predictions, "predictions")
        offsets = np.asarray(self.offsets, dtype=np.int64).reshape(-1)
        if len(predictions) != len(offsets) or len(predictions) == 0:
            raise ValueError("predictions and offsets must have equal non-zero length.")
        if (offsets < 1).any() or np.any(np.diff(offsets) <= 0):
            raise ValueError("offsets must be strictly increasing positive integers.")
        object.__setattr__(self, "predictions", np.maximum(predictions, 0.0))
        object.__setattr__(self, "offsets", offsets)

    def to_dict(self) -> dict[str, Any]:
        result = {
            "engine_id": int(self.engine_id),
            "predictions": self.predictions.tolist(),
            "offsets": self.offsets.tolist(),
            "timestamp": self.timestamp,
            "model_version": self.model_version,
            "model_type": self.model_type,
        }
        if self.uncertainty is not None:
            result["uncertainty"] = self.uncertainty.to_dict()
        return result


@dataclass(frozen=True)
class PredictionHistoryEvent:
    event_id: int | None
    engine_id: int
    timestamp: str
    kind: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "engine_id": int(self.engine_id),
            "timestamp": self.timestamp,
            "kind": self.kind,
            "payload": self.payload,
        }
