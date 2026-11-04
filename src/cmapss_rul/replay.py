import csv
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import pandas as pd

from .contracts import ForecastResult, PredictionResult, utc_now_iso
from .history import PredictionHistory
from .inference import RULPredictor


@dataclass(frozen=True)
class ReplayRecord:
    engine_id: int
    timestamp: str
    values: np.ndarray


class RollingWindowInference:
    """Maintain independent per-engine windows and run online RUL inference."""

    def __init__(
        self,
        predictor: RULPredictor,
        feature_names: list[str] | tuple[str, ...],
        window_size: int,
        history: PredictionHistory | None = None,
        scaler: Any | None = None,
    ):
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if len(feature_names) != predictor.input_size:
            raise ValueError("feature_names must match model input_size.")
        self.predictor = predictor
        self.feature_names = tuple(feature_names)
        self.window_size = int(window_size)
        self.history = history
        self.scaler = scaler
        self._windows: dict[int, deque[np.ndarray]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )

    def _values(self, values: Mapping[str, float] | Any) -> np.ndarray:
        if isinstance(values, Mapping):
            missing = [name for name in self.feature_names if name not in values]
            if missing:
                raise ValueError(f"Missing sensor features: {missing}")
            array = np.asarray(
                [values[name] for name in self.feature_names], dtype=np.float32
            )
        else:
            array = np.asarray(values, dtype=np.float32).reshape(-1)
        if array.shape != (len(self.feature_names),):
            raise ValueError(
                f"Expected {len(self.feature_names)} sensor values; got {array.shape}."
            )
        if not np.isfinite(array).all():
            raise ValueError("Sensor observation contains NaN or infinite values.")
        if self.scaler is not None:
            scaler_input = array.reshape(1, -1)
            if hasattr(self.scaler, "feature_names_in_"):
                scaler_input = pd.DataFrame(
                    scaler_input, columns=self.feature_names
                )
            scaled = np.asarray(self.scaler.transform(scaler_input), dtype=np.float32)
            if scaled.shape != (1, len(self.feature_names)):
                raise ValueError(
                    "Scaler returned an unexpected feature shape: "
                    f"{scaled.shape}."
                )
            array = scaled[0]
            if not np.isfinite(array).all():
                raise ValueError("Scaler produced NaN or infinite values.")
        return array

    def _window(self, engine_id: int, values: np.ndarray) -> np.ndarray:
        if engine_id < 1:
            raise ValueError("engine_id must be positive.")
        window = self._windows[int(engine_id)]
        if not window:
            for _ in range(self.window_size - 1):
                window.append(values.copy())
        window.append(values.copy())
        return np.stack(tuple(window), axis=0).astype(np.float32)

    def ingest(
        self,
        engine_id: int,
        values: Mapping[str, float] | Any,
        timestamp: str | None = None,
        horizon: int | None = None,
        mc_samples: int | None = None,
    ) -> PredictionResult | ForecastResult:
        timestamp = timestamp or utc_now_iso()
        window = self._window(int(engine_id), self._values(values))
        if horizon is None:
            if mc_samples is None:
                result = self.predictor.predict(window, engine_id, timestamp)
            else:
                result = self.predictor.predict_mc_dropout(
                    window, engine_id, samples=mc_samples, timestamp=timestamp
                )
        elif mc_samples is None:
            result = self.predictor.forecast(
                window, engine_id, horizon=horizon, timestamp=timestamp
            )
        else:
            result = self.predictor.forecast_mc_dropout(
                window,
                engine_id,
                horizon=horizon,
                samples=mc_samples,
                timestamp=timestamp,
            )
        if self.history is not None:
            self.history.append(
                engine_id=engine_id,
                kind="forecast" if horizon is not None else "prediction",
                payload=result.to_dict(),
                timestamp=timestamp,
            )
        return result

    def clear_engine(self, engine_id: int) -> None:
        self._windows.pop(int(engine_id), None)

    def clear(self) -> None:
        self._windows.clear()

    def window_for_engine(self, engine_id: int) -> np.ndarray:
        """Return the current standardized window for an engine."""
        window = self._windows.get(int(engine_id))
        if window is None or not window:
            raise KeyError(f"No observations recorded for engine {engine_id}.")
        return np.stack(tuple(window), axis=0).astype(np.float32)


def read_sensor_csv(
    path: str | Path,
    feature_names: list[str] | tuple[str, ...],
    engine_column: str = "engine_id",
    timestamp_column: str = "timestamp",
) -> Iterator[ReplayRecord]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Sensor replay file not found: {path}")
    feature_names = tuple(feature_names)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {engine_column, timestamp_column, *feature_names}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Replay CSV is missing columns: {missing}")
        for row_number, row in enumerate(reader, start=2):
            try:
                engine_id = int(row[engine_column])
                values = np.asarray(
                    [float(row[name]) for name in feature_names], dtype=np.float32
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid replay row {row_number}.") from exc
            if not np.isfinite(values).all():
                raise ValueError(f"Replay row {row_number} contains non-finite values.")
            yield ReplayRecord(
                engine_id=engine_id,
                timestamp=row[timestamp_column] or utc_now_iso(),
                values=values,
            )


def replay_sensor_csv(
    path: str | Path,
    rolling: RollingWindowInference,
    horizon: int | None = None,
    mc_samples: int | None = None,
) -> list[PredictionResult | ForecastResult]:
    results = []
    for record in read_sensor_csv(path, rolling.feature_names):
        results.append(
            rolling.ingest(
                record.engine_id,
                record.values,
                timestamp=record.timestamp,
                horizon=horizon,
                mc_samples=mc_samples,
            )
        )
    return results
