import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from typing import Any

import numpy as np

from .history import PredictionHistory
from .inference import RULPredictor
from .replay import RollingWindowInference


class RULService:
    """Standalone service facade for future SENTINEL integration."""

    def __init__(
        self,
        predictor: RULPredictor,
        feature_names: list[str] | tuple[str, ...],
        window_size: int,
        history: PredictionHistory | None = None,
        scaler: Any | None = None,
    ):
        self.predictor = predictor
        self.feature_names = tuple(feature_names)
        self.scaler = scaler
        self.history = history or PredictionHistory(":memory:")
        self.rolling = RollingWindowInference(
            predictor,
            self.feature_names,
            window_size,
            self.history,
            scaler,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        feature_names: list[str] | tuple[str, ...],
        window_size: int,
        history_path: str | Path = "runs/rul_prediction_history.sqlite3",
        scaler: Any | None = None,
        device: str | None = None,
    ) -> "RULService":
        return cls(
            RULPredictor.from_checkpoint(checkpoint, device=device),
            feature_names,
            window_size,
            PredictionHistory(history_path),
            scaler,
        )

    def predict_window(
        self,
        engine_id: int,
        window: Any,
        timestamp: str | None = None,
        mc_samples: int | None = None,
    ) -> dict[str, Any]:
        if mc_samples is None:
            result = self.predictor.predict(window, engine_id, timestamp)
        else:
            result = self.predictor.predict_mc_dropout(
                window, engine_id, samples=mc_samples, timestamp=timestamp
            )
        payload = result.to_dict()
        self.history.append(
            engine_id, "prediction", payload, payload["timestamp"]
        )
        return payload

    def forecast_window(
        self,
        engine_id: int,
        window: Any,
        horizon: int,
        timestamp: str | None = None,
        mc_samples: int | None = None,
    ) -> dict[str, Any]:
        if mc_samples is None:
            result = self.predictor.forecast(
                window, engine_id, horizon, timestamp
            )
        else:
            result = self.predictor.forecast_mc_dropout(
                window,
                engine_id,
                horizon,
                samples=mc_samples,
                timestamp=timestamp,
            )
        payload = result.to_dict()
        self.history.append(engine_id, "forecast", payload, payload["timestamp"])
        return payload

    def ingest(
        self,
        engine_id: int,
        values: Any,
        timestamp: str | None = None,
        horizon: int | None = None,
        mc_samples: int | None = None,
    ) -> dict[str, Any]:
        result = self.rolling.ingest(
            engine_id,
            values,
            timestamp=timestamp,
            horizon=horizon,
            mc_samples=mc_samples,
        )
        return result.to_dict()

    def replay(
        self,
        engine_id: int,
        observations: list[tuple[Any, str | None]],
        horizon: int | None = None,
        mc_samples: int | None = None,
    ) -> dict[str, Any]:
        """Build one rolling engine window, then infer only at its final row."""
        if not observations:
            raise ValueError("At least one replay observation is required.")

        self.rolling.clear_engine(int(engine_id))
        final_timestamp: str | None = None
        for values, timestamp in observations:
            self.rolling._window(
                int(engine_id),
                self.rolling._values(values),
            )
            final_timestamp = timestamp

        window = self.rolling.window_for_engine(int(engine_id))
        if horizon is None:
            return self.predict_window(
                int(engine_id),
                window,
                timestamp=final_timestamp,
                mc_samples=mc_samples,
            )
        return self.forecast_window(
            int(engine_id),
            window,
            horizon=int(horizon),
            timestamp=final_timestamp,
            mc_samples=mc_samples,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            **self.predictor.metadata,
            "feature_names": list(self.feature_names),
            "window_size": self.rolling.window_size,
            "history": "sqlite",
            "scaler_configured": self.scaler is not None,
        }

    def history_events(
        self, engine_id: int | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        return [
            event.to_dict()
            for event in self.history.list(engine_id=engine_id, limit=limit)
        ]


def _json_response(handler: BaseHTTPRequestHandler, status: int, payload: Any):
    encoded = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(encoded)))
    handler.end_headers()
    handler.wfile.write(encoded)


def make_handler(service: RULService):
    class Handler(BaseHTTPRequestHandler):
        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("Request body is required.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")
            return payload

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/v1/health":
                return _json_response(self, 200, {"status": "ok"})
            if parsed.path == "/v1/metadata":
                return _json_response(self, 200, service.metadata())
            if parsed.path == "/v1/history":
                query = parse_qs(parsed.query)
                engine = query.get("engine_id", [None])[0]
                limit = int(query.get("limit", ["100"])[0])
                return _json_response(
                    self,
                    200,
                    service.history_events(
                        engine_id=int(engine) if engine is not None else None,
                        limit=limit,
                    ),
                )
            return _json_response(self, 404, {"error": "not_found"})

        def do_POST(self):
            try:
                payload = self._body()
                path = urlparse(self.path).path
                engine_id = int(payload["engine_id"])
                if path == "/v1/predict":
                    result = service.predict_window(
                        engine_id,
                        payload["window"],
                        payload.get("timestamp"),
                        payload.get("mc_samples"),
                    )
                elif path == "/v1/forecast":
                    result = service.forecast_window(
                        engine_id,
                        payload["window"],
                        int(payload["horizon"]),
                        payload.get("timestamp"),
                        payload.get("mc_samples"),
                    )
                elif path == "/v1/observe":
                    result = service.ingest(
                        engine_id,
                        payload["values"],
                        payload.get("timestamp"),
                        payload.get("horizon"),
                        payload.get("mc_samples"),
                    )
                else:
                    return _json_response(self, 404, {"error": "not_found"})
                return _json_response(self, 200, result)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                return _json_response(
                    self, 400, {"error": "invalid_request", "message": str(exc)}
                )
            except Exception as exc:
                return _json_response(
                    self, 500, {"error": "inference_failed", "message": str(exc)}
                )

        def log_message(self, *_args):
            return

    return Handler


def serve(service: RULService, host: str = "127.0.0.1", port: int = 8000):
    server = ThreadingHTTPServer((host, port), make_handler(service))
    server.serve_forever()
