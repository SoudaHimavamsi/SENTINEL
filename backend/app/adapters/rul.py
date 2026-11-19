from __future__ import annotations

import importlib
import sqlite3
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from backend.app.contracts import SensorEnvelope


class RULAdapter:
    """Lazy adapter for the existing C-MAPSS RULService.

    SKAB observations are rejected before the RUL implementation is called.
    This prevents an incompatible eight-channel anomaly window from being
    mistaken for a C-MAPSS feature window.
    """

    def __init__(
        self,
        *,
        rul_root: Path,
        checkpoint: Path | None,
        manifest: Path | None,
        scaler: Path | None,
        history: Path,
    ) -> None:
        self.rul_root = rul_root
        self.checkpoint = checkpoint
        self.manifest = manifest
        self.scaler_path = scaler
        self.history = history
        self._service: Any | None = None
        self._error: str | None = None
        self._feature_names: tuple[str, ...] = ()
        self._window_size: int | None = None
        self._rul_cap: float | None = None

    @property
    def configured(self) -> bool:
        return self.checkpoint is not None and self.manifest is not None

    def artifact_status(self) -> dict[str, Any]:
        paths = {
            "checkpoint": self.checkpoint,
            "manifest": self.manifest,
            "scaler": self.scaler_path,
        }
        missing = {
            name: str(path)
            for name, path in paths.items()
            if path is None or not path.is_file()
        }
        return {
            "configured": self.configured,
            "paths": {name: str(path) if path is not None else None for name, path in paths.items()},
            "missing": missing,
        }

    def _load(self) -> Any:
        if self._service is not None:
            return self._service
        if not self.configured:
            raise RuntimeError(
                "RUL is not configured. Set SENTINEL_RUL_CHECKPOINT and "
                "SENTINEL_RUL_MANIFEST."
            )
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"RUL checkpoint not found: {self.checkpoint}")
        if not self.manifest.is_file():
            raise FileNotFoundError(f"RUL manifest not found: {self.manifest}")
        if self.scaler_path is None or not self.scaler_path.is_file():
            raise FileNotFoundError(f"RUL scaler not found: {self.scaler_path}")

        import json

        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        feature_names = manifest.get("feature_columns") or manifest.get("feature_names")
        window_size = manifest.get("window_size")
        if not isinstance(feature_names, list) or not feature_names:
            raise ValueError("RUL manifest must define feature_columns or feature_names.")
        if not isinstance(window_size, int) or window_size < 1:
            raise ValueError("RUL manifest must define a positive window_size.")
        if manifest.get("n_features") not in (None, len(feature_names)):
            raise ValueError(
                "RUL manifest n_features does not match feature_columns."
            )

        src = str(self.rul_root / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        api = importlib.import_module("cmapss_rul.api")
        scaler = None
        if self.scaler_path is not None:
            import joblib

            scaler = joblib.load(self.scaler_path)
        self._service = api.RULService.from_checkpoint(
            checkpoint=self.checkpoint,
            feature_names=feature_names,
            window_size=window_size,
            history_path=self.history,
            scaler=scaler,
        )
        if self._service.predictor.input_size != len(feature_names):
            raise ValueError(
                "RUL checkpoint input_size does not match manifest feature count: "
                f"{self._service.predictor.input_size} != {len(feature_names)}."
            )
        if getattr(scaler, "n_features_in_", len(feature_names)) != len(feature_names):
            raise ValueError(
                "RUL scaler feature count does not match manifest feature count."
            )
        self._feature_names = tuple(feature_names)
        self._window_size = window_size
        self._rul_cap = float(manifest["rul_cap"]) if manifest.get("rul_cap") is not None else None
        return self._service

    def status(self) -> dict[str, Any]:
        if not self.configured:
            return {
                "status": "not_configured",
                "available": False,
                "reason": "RUL artifact paths are not configured.",
                "artifacts": self.artifact_status(),
            }
        artifacts = self.artifact_status()
        if artifacts["missing"]:
            return {
                "status": "artifact_missing",
                "available": False,
                "reason": "One or more configured RUL artifacts are missing.",
                "artifacts": artifacts,
            }
        try:
            service = self._load()
            history = self.history_summary()
            return {
                "status": "ready",
                "available": True,
                "prediction_status": (
                    "available" if history["count"] else "compatible_window_unavailable"
                ),
                "history": history,
                "metadata": {
                    **service.metadata(),
                    "rul_cap": self._rul_cap,
                    "dataset": "C-MAPSS FD004",
                },
                "artifacts": artifacts,
            }
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            return {
                "status": "initialization_failed",
                "available": False,
                "reason": self._error,
                "prediction_status": "inference_unavailable",
                "artifacts": artifacts,
            }

    def history_summary(self) -> dict[str, Any]:
        if str(self.history) == ":memory:":
            return {"count": 0, "latest_timestamp": None}
        if not self.history.exists():
            return {"count": 0, "latest_timestamp": None}
        connection = sqlite3.connect(str(self.history))
        try:
            row = connection.execute(
                "SELECT COUNT(*), MAX(timestamp) FROM prediction_events"
            ).fetchone()
        except sqlite3.OperationalError:
            return {"count": 0, "latest_timestamp": None}
        finally:
            connection.close()
        return {
            "count": int(row[0]),
            "latest_timestamp": row[1],
        }

    def _window(self, envelope: SensorEnvelope) -> np.ndarray:
        if envelope.source_dataset.strip().lower() not in {
            "cmapss",
            "c-mapss",
            "nasa-cmapss",
            "nasa_cmapss",
        }:
            raise ValueError(
                "RUL requires a C-MAPSS source_dataset; SKAB observations are "
                "not compatible with C-MAPSS RUL models."
            )
        service = self._load()
        names = self._feature_names or tuple(service.feature_names)
        missing = [name for name in names if name not in envelope.sensor_values]
        extra = [name for name in envelope.sensor_values if name not in names]
        if missing or extra:
            raise ValueError(
                "C-MAPSS feature schema mismatch: "
                f"missing={missing}, unexpected={extra}."
            )
        values = np.asarray(
            [envelope.sensor_values[name] for name in names],
            dtype=np.float32,
        )
        if not np.isfinite(values).all():
            raise ValueError("C-MAPSS sensor values must be finite.")
        return values

    def observe(
        self,
        envelope: SensorEnvelope,
        *,
        horizon: int | None = None,
        mc_samples: int | None = None,
    ) -> dict[str, Any]:
        values = self._window(envelope)
        service = self._load()
        try:
            engine_id = int(envelope.asset_id)
        except ValueError:
            import re
            digits = re.findall(r"\d+", str(envelope.asset_id))
            if digits:
                engine_id = int(digits[-1])
            else:
                raise ValueError(f"Cannot extract integer engine_id from asset_id: {envelope.asset_id}")
        return service.ingest(
            engine_id,
            values,
            timestamp=envelope.timestamp,
            horizon=horizon,
            mc_samples=mc_samples,
        )

    def reset_engine(self, engine_id: int) -> None:
        if int(engine_id) < 1:
            raise ValueError("engine_id must be positive.")
        self._load().rolling.clear_engine(int(engine_id))

    def replay(
        self,
        engine_id: int,
        observations: list[SensorEnvelope],
        *,
        horizon: int | None = None,
        mc_samples: int | None = None,
    ) -> dict[str, Any]:
        if not observations:
            raise ValueError("At least one C-MAPSS replay observation is required.")

        service = self._load()
        values: list[tuple[dict[str, float], str]] = []
        for envelope in observations:
            self._window(envelope)
            values.append((dict(envelope.sensor_values), envelope.timestamp))
        return service.replay(
            int(engine_id),
            values,
            horizon=horizon,
            mc_samples=mc_samples,
        )

    def predict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        service = self._load()
        return service.predict_window(
            int(payload["engine_id"]),
            payload["window"],
            timestamp=payload.get("timestamp"),
            mc_samples=payload.get("mc_samples"),
        )

    def forecast(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        service = self._load()
        return service.forecast_window(
            int(payload["engine_id"]),
            payload["window"],
            horizon=int(payload["horizon"]),
            timestamp=payload.get("timestamp"),
            mc_samples=payload.get("mc_samples"),
        )

    def history_events(self, engine_id: int | None, limit: int) -> list[dict[str, Any]]:
        return self._load().history_events(engine_id=engine_id, limit=limit)
