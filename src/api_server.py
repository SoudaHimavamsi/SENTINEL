"""
SENTINEL FastAPI adapter.

Run from the project root:
    python -m uvicorn src.api_server:app --reload

This adapter reuses the existing trained models and pipeline. It does not train
models or alter the existing preprocessing/detector implementation.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import sys
import threading
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.data_stream import SENSOR_COLUMNS, SensorStream
from src.agreement_engine import AgreementEngine
from src.fault_memory import FaultMemory
from src.hitl import VALID_ACTIONS, VALID_DIAGNOSES
from src.isolation_forest import load_detector
from src.preprocess import ModelRouter, Preprocessor, resolve_dataset_root
from src.sentinel_decision_pipeline import SentinelDecisionPipeline
from src.review_store import ReviewStore
from src.temp_CNN import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = ROOT
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from backend.app.adapters.rul import RULAdapter
from backend.app.config import SentinelPaths
from backend.app.contracts import SensorEnvelope

load_dotenv(ROOT / ".env")

DATASET_ROOT = resolve_dataset_root(ROOT / "data" / "SKAB")
CNN_CHECKPOINT = ROOT / "models" / "temp_cnn.pt"
IF_CHECKPOINT = ROOT / "models" / "isolation_forest_local.joblib"
MEMORY_DIR = ROOT / "memory" / "chromadb"
DEVICE = "cuda" if torch.cuda.is_available() and os.getenv("SENTINEL_DEVICE", "").lower() == "cuda" else "cpu"


def to_jsonable(value: Any) -> Any:
    """Convert pipeline values into JSON-safe values, omitting large arrays only where requested."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


class StartRequest(BaseModel):
    experiment: str = "valve1/1.csv"
    realtime: bool = True
    delay_seconds: float = Field(default=0.25, ge=0.0, le=10.0)
    max_windows: int | None = Field(default=None, ge=1, le=100000)


class HITLRequest(BaseModel):
    action: str
    override_diagnosis: str | None = None
    resolution: str | None = None


class RULWindowRequest(BaseModel):
    engine_id: int = Field(ge=1)
    window: list[list[float]]
    timestamp: str | None = None
    mc_samples: int | None = Field(default=None, ge=2)


class RULForecastRequest(RULWindowRequest):
    horizon: int = Field(ge=1)


class RULObservationRequest(BaseModel):
    asset_id: str
    timestamp: str
    source_dataset: str
    sensor_values: dict[str, float]
    sequence_id: str | None = None
    operating_conditions: dict[str, float] | None = None
    horizon: int | None = Field(default=None, ge=1)
    mc_samples: int | None = Field(default=None, ge=2)


class RULReplayRequest(BaseModel):
    engine_id: int = Field(ge=1)
    observations: list[RULObservationRequest] = Field(min_length=1)
    horizon: int | None = Field(default=None, ge=1)
    mc_samples: int | None = Field(default=None, ge=2)


class RULSimulationStepRequest(BaseModel):
    engine_id: int = Field(ge=1)
    observation: RULObservationRequest
    horizon: int | None = Field(default=None, ge=1)
    mc_samples: int | None = Field(default=None, ge=2)


class SentinelEngine:
    def __init__(self) -> None:
        if not CNN_CHECKPOINT.is_file():
            raise FileNotFoundError(f"CNN checkpoint not found: {CNN_CHECKPOINT}")
        if not IF_CHECKPOINT.is_file():
            raise FileNotFoundError(f"Isolation Forest checkpoint not found: {IF_CHECKPOINT}")

        device = torch.device(DEVICE)
        self.cnn_model, self.cnn_artifact = load_checkpoint(CNN_CHECKPOINT, device)
        self.if_detector, self.if_artifact = load_detector(IF_CHECKPOINT)

        cnn_norm = self.cnn_artifact["normalization"]
        if_norm = self.if_artifact["normalization"]
        mean = np.asarray(cnn_norm["mean"], dtype=np.float64)
        std = np.asarray(cnn_norm["std"], dtype=np.float64)
        if not (
            np.allclose(mean, np.asarray(if_norm["mean"]))
            and np.allclose(std, np.asarray(if_norm["std"]))
        ):
            raise RuntimeError("CNN and Isolation Forest normalization statistics do not match.")

        self.cnn_threshold = float(self.cnn_artifact.get("decision_threshold", 0.5))
        self.cnn_temperature = float(self.cnn_artifact.get("calibration_temperature", 1.0))
        self.window_size = int(self.cnn_artifact["window_size"])
        self.stride = int(self.cnn_artifact["stride"])

        self.preprocessor = Preprocessor(
            mean=mean,
            std=std,
            window_size=self.window_size,
            stride=self.stride,
            device=DEVICE,
        )
        self.router = ModelRouter(
            temp_cnn=self.cnn_model,
            isolation_forest=self.if_detector.model,
            device=DEVICE,
            cnn_threshold=self.cnn_threshold,
            cnn_temperature=self.cnn_temperature,
        )
        self.agreement_engine = AgreementEngine()
        paths = SentinelPaths.from_workspace(WORKSPACE_ROOT)
        self.rul = RULAdapter(
            rul_root=paths.rul_root,
            checkpoint=paths.rul_checkpoint,
            manifest=paths.rul_manifest,
            scaler=paths.rul_scaler,
            history=paths.rul_history,
        )
        self.review_store = ReviewStore(paths.rul_history)

        self.pipeline: SentinelDecisionPipeline | None = None
        self.pipeline_error: str | None = None
        if os.getenv("GROQ_API_KEY"):
            try:
                memory = FaultMemory(db_dir=str(MEMORY_DIR))
                self.pipeline = SentinelDecisionPipeline(fault_memory=memory, top_k=3)
            except Exception as exc:
                self.pipeline_error = f"Pipeline initialization failed: {exc}"
        else:
            self.pipeline_error = "GROQ_API_KEY is not configured; detector-only telemetry is available."

        self.clients: set[WebSocket] = set()
        self.lock = threading.RLock()
        self.worker_task: asyncio.Task | None = None
        self.pause_event = asyncio.Event()
        self.pause_event.set()
        self.running = False
        self.paused = False
        self.experiment = "valve1/1.csv"
        self.windows_processed = 0
        self.max_windows: int | None = None
        self.latest: dict[str, Any] | None = None
        self.pending_cases: dict[str, dict[str, Any]] = self.review_store.load_all()
        self.tiebreaker_inflight: set[str] = set()
        self.last_error: str | None = None
        self.stream_started_at: str | None = None
        self.stream: SensorStream | None = None
        self._stop_requested = False

    def experiment_path(self, relative: str) -> Path:
        candidate = (DATASET_ROOT / relative).resolve()
        try:
            candidate.relative_to(DATASET_ROOT.resolve())
        except ValueError as exc:
            raise ValueError("Experiment path must be inside the SKAB dataset directory.") from exc
        if candidate.suffix.lower() != ".csv" or not candidate.is_file():
            raise FileNotFoundError(f"SKAB experiment not found: {relative}")
        return candidate

    def available_experiments(self) -> list[str]:
        return sorted(p.relative_to(DATASET_ROOT).as_posix() for p in DATASET_ROOT.rglob("*.csv"))

    async def broadcast(self, message: dict[str, Any]) -> None:
        payload = to_jsonable(message)
        dead: list[WebSocket] = []
        for client in list(self.clients):
            try:
                await client.send_json(payload)
            except Exception:
                dead.append(client)
        for client in dead:
            self.clients.discard(client)

    async def stop_worker(self) -> None:
        self._stop_requested = True
        self.pause_event.set()
        task = self.worker_task
        if task and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.worker_task = None
        self.running = False

    async def start(self, request: StartRequest) -> None:
        try:
            path = self.experiment_path(request.experiment)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        await self.stop_worker()
        self._stop_requested = False
        self.experiment = path.relative_to(DATASET_ROOT).as_posix()
        self.stream = SensorStream(path, realtime=False)
        self.preprocessor.reset()
        self.windows_processed = 0
        self.max_windows = request.max_windows
        self.last_error = None
        self.pending_cases.clear()
        self.latest = None
        self.stream_started_at = datetime.now().isoformat()
        self.paused = False
        self.pause_event.set()
        self.running = True
        self.worker_task = asyncio.create_task(
            self._run_stream(request.delay_seconds), name="sentinel-skab-replay"
        )
        await self.broadcast({"type": "stream_status", **self.status()})

    def status(self) -> dict[str, Any]:
        rul_status = self.rul.status()
        return {
            "running": self.running,
            "paused": self.paused,
            "is_running": self.running,
            "is_paused": self.paused,
            "experiment": self.experiment,
            "windows_processed": self.windows_processed,
            "current_window": self.windows_processed,
            "completed_windows": self.windows_processed,
            "total_windows": self.max_windows or 0,
            "max_windows": self.max_windows,
            "window_size": self.window_size,
            "stride": self.stride,
            "cnn_threshold": self.cnn_threshold,
            "cnn_temperature": self.cnn_temperature,
            "isolation_forest_threshold": 0.0,
            "thresholds": {
                "cnn": self.cnn_threshold,
                "isolation_forest": 0.0,
            },
            "device": DEVICE,
            "pipeline_available": self.pipeline is not None,
            "pipeline_note": self.pipeline_error,
            "models": {
                "temporal_cnn": {
                    "available": self.cnn_model is not None,
                    "checkpoint": str(CNN_CHECKPOINT),
                },
                "cnn": {
                    "loaded": self.cnn_model is not None,
                    "status": "loaded" if self.cnn_model is not None else "unavailable",
                    "threshold": self.cnn_threshold,
                },
                "isolation_forest": {
                    "loaded": self.if_detector is not None,
                    "available": self.if_detector is not None,
                    "status": "loaded" if self.if_detector is not None else "unavailable",
                    "feature_count": len(SENSOR_COLUMNS) * 4,
                    "sensor_columns": list(SENSOR_COLUMNS),
                    "window_size": self.window_size,
                    "score_method": "sklearn.decision_function",
                    "score_direction": "lower_is_more_anomalous",
                    "threshold": 0.0,
                    "checkpoint": str(IF_CHECKPOINT),
                },
                "rul": rul_status,
            },
            "data_sources": {
                "skab": {"available": DATASET_ROOT.is_dir()},
                "cmapss": {"available": rul_status["available"]},
            },
            "last_error": self.last_error,
            "started_at": self.stream_started_at,
        }

    async def _run_stream(self, delay_seconds: float) -> None:
        assert self.stream is not None
        iterator = iter(self.stream.stream())

        def next_sample():
            try:
                return next(iterator)
            except StopIteration:
                return None

        try:
            while not self._stop_requested:
                await self.pause_event.wait()
                if self._stop_requested:
                    break

                sample = await asyncio.to_thread(next_sample)
                if sample is None:
                    break

                processed = self.preprocessor.process(sample)
                if processed is None:
                    if delay_seconds:
                        await asyncio.sleep(delay_seconds)
                    continue

                model_results: dict[str, Any] = {}
                for model_name, runner, input_value in (
                    ("temp_cnn", self.router.run_temp_cnn, processed["cnn_input"]),
                    ("isolation_forest", self.router.run_isolation_forest, processed["if_features"]),
                ):
                    try:
                        model_results[model_name] = await asyncio.to_thread(
                            runner, input_value
                        )
                    except Exception as exc:
                        model_results[model_name] = {
                            "status": "inference_error",
                            "model": model_name,
                            "error": f"{type(exc).__name__}: {exc}",
                        }

                cnn = model_results["temp_cnn"]
                isolation = model_results["isolation_forest"]
                if (
                    cnn.get("status") != "valid"
                    or isolation.get("status") != "valid"
                ):
                    message = {
                        "type": "telemetry",
                        "timestamp": to_jsonable(processed["timestamp_end"]),
                        "experiment": self.experiment,
                        "window_index": processed["window_index"],
                        "case_id": result.get("case_id") if result else None,
                        "sensors": sample["sensors"],
                        "ground_truth": processed["ground_truth"],
                        "models": model_results,
                        "agreement": {
                            "status": "UNAVAILABLE",
                            "reason": "One or more detector inferences failed.",
                            "is_agreement": False,
                        },
                        "decision": {
                            "agreement_status": "UNAVAILABLE",
                            "next_stage": "DETECTORS_UNAVAILABLE",
                        },
                        "final_decision": "UNAVAILABLE",
                    }
                    self.last_error = "; ".join(
                        value["error"]
                        for value in model_results.values()
                        if value.get("status") != "valid"
                    )
                    self.latest = message
                    self.windows_processed += 1
                    await self.broadcast(message)
                    if self.max_windows and self.windows_processed >= self.max_windows:
                        break
                    if delay_seconds:
                        await asyncio.sleep(delay_seconds)
                    continue

                result: dict[str, Any] | None = None
                if self.pipeline is not None:
                    result = await asyncio.to_thread(
                        self.pipeline.process,
                        cnn_prediction=cnn["prediction"],
                        isolation_forest_prediction=isolation["prediction"],
                        cnn_score=cnn["score"],
                        isolation_forest_score=isolation["decision_function"],
                        cnn_evidence=cnn,
                        isolation_forest_evidence=isolation,
                        features=processed["if_features"],
                        sensor_window=processed["window"],
                        timestamp=processed["timestamp_end"],
                        window_start=processed["timestamp_start"],
                        window_end=processed["timestamp_end"],
                        ground_truth=processed["ground_truth"],
                        dataset_info={
                            "dataset": "SKAB",
                            "experiment": self.experiment,
                            "asset_id": self.experiment,
                            "window_index": processed["window_index"],
                        },
                        force_review=True,
                        invoke_tiebreaker=False,
                    )
                else:
                    agreement = self.agreement_engine.compare(
                        cnn_prediction=cnn["prediction"],
                        isolation_forest_prediction=isolation["prediction"],
                        cnn_score=cnn["score"],
                        isolation_forest_score=isolation["decision_function"],
                        features=processed["if_features"],
                        sensor_window=processed["window"],
                        timestamp=processed["timestamp_end"],
                        window_start=processed["timestamp_start"],
                        window_end=processed["timestamp_end"],
                        cnn_evidence=cnn,
                        isolation_forest_evidence=isolation,
                        dataset_info={
                            "dataset": "SKAB",
                            "experiment": self.experiment,
                            "asset_id": self.experiment,
                            "window_index": processed["window_index"],
                        },
                        create_event=True,
                    )
                    result = {
                        "agreement_status": agreement.status,
                        "cnn_prediction": agreement.cnn_prediction,
                        "isolation_forest_prediction": agreement.isolation_forest_prediction,
                        "reason": agreement.reason,
                        "next_stage": (
                            "RUL"
                            if agreement.is_agreement
                            else "FAULT_MEMORY_UNAVAILABLE"
                        ),
                        "fault_memory_cases": [],
                        "tiebreaker": None,
                        "event": agreement.event,
                    }

                if result and result.get("agreement_status") == "DISAGREE":
                    event = result.get("event") or {}
                    case_id = str(event.get("case_id") or f"{self.experiment}:{processed['window_index']}")
                    event["case_id"] = case_id
                    event["experiment"] = self.experiment
                    event["window_index"] = processed["window_index"]
                    result["case_id"] = case_id
                    stored = self.review_store.put_pending(
                        case_id=case_id,
                        event=event,
                        event_key=case_id,
                        result=result,
                    )
                    self.pending_cases[case_id] = stored

                sensors = sample["sensors"]
                message = {
                    "type": "telemetry",
                    "timestamp": to_jsonable(processed["timestamp_end"]),
                    "experiment": self.experiment,
                    "window_index": processed["window_index"],
                    "sensors": sensors,
                    "sensor_history_point": sensors,
                    "ground_truth": processed["ground_truth"],
                    "cnn": {
                        "prediction": cnn["prediction"],
                        "prediction_label": cnn["prediction_label"],
                        "prediction_value": cnn["prediction"],
                        "anomaly_probability": cnn["anomaly_probability"],
                        "normal_probability": cnn["normal_probability"],
                        "threshold": cnn["threshold"],
                    },
                    "isolation_forest": {
                        "prediction": isolation["prediction"],
                        "prediction_label": "ANOMALY" if isolation["prediction"] else "NORMAL",
                        "prediction_value": isolation["prediction"],
                        "decision_function": isolation["decision_function"],
                        "decision_score": isolation["decision_function"],
                        "score": isolation["decision_function"],
                        "score_samples": isolation.get("score_samples"),
                        "raw_prediction": isolation.get("raw_prediction"),
                        "threshold": 0.0,
                        "score_is_probability": False,
                    },
                    "agreement": {
                        "status": result.get("agreement_status") if result else "UNAVAILABLE",
                        "reason": result.get("reason") if result else self.pipeline_error,
                        "is_agreement": (
                            result.get("agreement_status") == "AGREE"
                            if result
                            else False
                        ),
                    },
                    "tiebreaker": result.get("tiebreaker") if result else None,
                    "final_decision": (
                        (
                            "ANOMALY"
                            if cnn["prediction"]
                            else "NORMAL"
                        )
                        if result and result.get("agreement_status") == "AGREE"
                        else "PENDING_REVIEW"
                        if result and result.get("agreement_status") == "DISAGREE"
                        else "UNAVAILABLE"
                    ),
                    "decision": {
                        "agreement_status": result.get("agreement_status") if result else "UNAVAILABLE",
                        "reason": result.get("reason") if result else self.pipeline_error,
                        "next_stage": result.get("next_stage") if result else "DETECTORS_ONLY",
                        "tiebreaker": result.get("tiebreaker") if result else None,
                        "fault_memory_cases": result.get("fault_memory_cases", []) if result else [],
                        "case_id": result.get("case_id") if result else None,
                    },
                    "rul": {
                        "status": "not_applicable",
                        "reason": (
                            "SKAB sensor channels are not compatible with the "
                            "C-MAPSS RUL model."
                        ),
                    },
                }
                self.latest = message
                self.windows_processed += 1
                await self.broadcast(message)

                if self.max_windows and self.windows_processed >= self.max_windows:
                    break
                if delay_seconds:
                    await asyncio.sleep(delay_seconds)

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            await self.broadcast({"type": "stream_error", "error": self.last_error})
        finally:
            self.running = False
            self.paused = False
            await self.broadcast({"type": "stream_status", **self.status()})


engine: SentinelEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = SentinelEngine()
    yield
    if engine:
        await engine.stop_worker()
        engine.review_store.close()


app = FastAPI(title="SENTINEL API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_engine() -> SentinelEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="SENTINEL engine is starting.")
    return engine


@app.get("/")
def root():
    return {"name": "SENTINEL API", "docs": "/docs", "status": "/api/status"}


@app.get("/api/status")
def api_status():
    return get_engine().status()


@app.get("/api/experiments")
def api_experiments():
    e = get_engine()
    return {"dataset_root": str(DATASET_ROOT), "experiments": e.available_experiments()}


@app.post("/api/stream/start")
async def start_stream(request: StartRequest):
    e = get_engine()
    await e.start(request)
    return {"ok": True, **e.status()}


@app.post("/api/stream/pause")
async def pause_stream():
    e = get_engine()
    if not e.running:
        raise HTTPException(status_code=409, detail="No stream is currently running.")
    e.paused = True
    e.pause_event.clear()
    await e.broadcast({"type": "stream_status", **e.status()})
    return {"ok": True, **e.status()}


@app.post("/api/stream/resume")
async def resume_stream():
    e = get_engine()
    if not e.running:
        raise HTTPException(status_code=409, detail="No stream is currently running.")
    e.paused = False
    e.pause_event.set()
    await e.broadcast({"type": "stream_status", **e.status()})
    return {"ok": True, **e.status()}


@app.post("/api/stream/stop")
async def stop_stream():
    e = get_engine()
    await e.stop_worker()
    await e.broadcast({"type": "stream_status", **e.status()})
    return {"ok": True, **e.status()}


@app.post("/api/stream/reset")
async def reset_stream():
    e = get_engine()
    await e.stop_worker()
    e.preprocessor.reset()
    e.windows_processed = 0
    e.latest = None
    e.pending_cases.clear()
    e.pending_cases.update(e.review_store.load_all())
    e.last_error = None
    e.paused = False
    await e.broadcast({"type": "stream_status", **e.status()})
    return {"ok": True, **e.status()}


@app.get("/api/telemetry/latest")
def latest_telemetry():
    e = get_engine()
    return e.latest or {"message": "No telemetry yet. Start a stream first."}


@app.get("/api/rul/status")
def rul_status():
    return get_engine().rul.status()


@app.post("/api/rul/predict")
def rul_predict(request: RULWindowRequest):
    try:
        return to_jsonable(get_engine().rul.predict(request.model_dump()))
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/rul/forecast")
def rul_forecast(request: RULForecastRequest):
    try:
        return to_jsonable(get_engine().rul.forecast(request.model_dump()))
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/rul/observe")
def rul_observe(request: RULObservationRequest):
    try:
        envelope = SensorEnvelope(
            asset_id=request.asset_id,
            timestamp=request.timestamp,
            source_dataset=request.source_dataset,
            sensor_values=request.sensor_values,
            sequence_id=request.sequence_id,
            operating_conditions=request.operating_conditions,
        )
        return to_jsonable(
            get_engine().rul.observe(
                envelope,
                horizon=request.horizon,
                mc_samples=request.mc_samples,
            )
        )
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/rul/history")
def rul_history(engine_id: int | None = None, limit: int = 100):
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 1000.")
    try:
        return to_jsonable(get_engine().rul.history_events(engine_id, limit))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/rul/replay/fd004")
def fd004_replay(engine_id: int | None = None):
    """Return checked-in FD004 rows using the manifest feature contract."""
    e = get_engine()
    replay_path = ROOT / "data" / "C-MAPSS" / "replay" / "FD004_replay.csv"
    if not replay_path.is_file():
        raise HTTPException(status_code=404, detail=f"FD004 replay file not found: {replay_path}")
    if e.rul.manifest is None or not e.rul.manifest.is_file():
        raise HTTPException(status_code=503, detail="FD004 preprocessing manifest is unavailable.")

    manifest = json.loads(e.rul.manifest.read_text(encoding="utf-8"))
    feature_names = manifest.get("feature_columns")
    if not isinstance(feature_names, list) or len(feature_names) != 24:
        raise HTTPException(status_code=503, detail="FD004 manifest does not define the expected 24 features.")

    rows: list[dict[str, Any]] = []
    engine_ids: set[int] = set()
    with replay_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected = {"engine_id", "timestamp", *feature_names}
        missing = sorted(expected - set(reader.fieldnames or []))
        if missing:
            raise HTTPException(
                status_code=503,
                detail=f"FD004 replay schema is missing columns: {missing}",
            )
        for row in reader:
            current_engine = int(row["engine_id"])
            engine_ids.add(current_engine)
            if engine_id is not None and current_engine != engine_id:
                continue
            rows.append({
                "asset_id": str(current_engine),
                "timestamp": row["timestamp"],
                "source_dataset": "C-MAPSS",
                "sensor_values": {
                    name: float(row[name]) for name in feature_names
                },
                "sequence_id": f"FD004:{current_engine}:{len(rows) + 1}",
            })

    if engine_id is not None and not rows:
        raise HTTPException(status_code=404, detail=f"FD004 engine {engine_id} was not found.")
    return {
        "dataset": "FD004",
        "filename": replay_path.name,
        "feature_names": feature_names,
        "window_size": manifest.get("window_size"),
        "engine_ids": sorted(engine_ids),
        "engine_id": engine_id,
        "observations": rows,
    }


@app.post("/api/rul/replay")
def rul_replay(request: RULReplayRequest):
    """Process an explicit C-MAPSS observation sequence, never SKAB telemetry."""
    e = get_engine()
    try:
        envelopes: list[SensorEnvelope] = []
        for observation in request.observations:
            if observation.source_dataset.strip().lower() not in {
                "cmapss",
                "c-mapss",
                "nasa-cmapss",
                "nasa_cmapss",
            }:
                raise ValueError(
                    "RUL replay accepts only C-MAPSS observations; SKAB is not compatible."
                )
            envelopes.append(SensorEnvelope(
                asset_id=str(request.engine_id),
                timestamp=observation.timestamp,
                source_dataset=observation.source_dataset,
                sensor_values=observation.sensor_values,
                sequence_id=observation.sequence_id,
                operating_conditions=observation.operating_conditions,
            ))
        result = e.rul.replay(
            request.engine_id,
            envelopes,
            horizon=request.horizon,
            mc_samples=request.mc_samples,
        )
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "source_dataset": "C-MAPSS",
        "engine_id": request.engine_id,
        "processed": len(envelopes),
        "results": [to_jsonable(result)],
    }


@app.post("/api/rul/simulation/reset")
def reset_rul_simulation(engine_id: int = Query(..., ge=1)):
    try:
        get_engine().rul.reset_engine(engine_id)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"source_dataset": "C-MAPSS", "engine_id": engine_id, "reset": True}


@app.post("/api/rul/simulation/step")
def rul_simulation_step(request: RULSimulationStepRequest):
    observation = request.observation
    if observation.source_dataset.strip().lower() not in {
        "cmapss", "c-mapss", "nasa-cmapss", "nasa_cmapss",
    }:
        raise HTTPException(
            status_code=400,
            detail="RUL simulation accepts only C-MAPSS observations.",
        )
    try:
        envelope = SensorEnvelope(
            asset_id=str(request.engine_id),
            timestamp=observation.timestamp,
            source_dataset=observation.source_dataset,
            sensor_values=observation.sensor_values,
            sequence_id=observation.sequence_id,
            operating_conditions=observation.operating_conditions,
        )
        result = get_engine().rul.observe(
            envelope,
            horizon=request.horizon,
            mc_samples=request.mc_samples,
        )
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "source_dataset": "C-MAPSS",
        "engine_id": request.engine_id,
        "result": to_jsonable(result),
    }


@app.get("/api/reviews")
def list_reviews():
    e = get_engine()
    reviews = []
    for case_id, item in e.pending_cases.items():
        if item.get("status") not in {"AWAITING_REVIEW", "PENDING"}:
            continue
        event = item.get("event") or {}
        cnn_prediction = event.get("cnn_prediction")
        if_prediction = event.get("isolation_forest_prediction")
        if cnn_prediction == if_prediction:
            continue
        tiebreaker = item.get("tiebreaker") or {}
        reviews.append({
            "case_id": case_id,
            "experiment": event.get("experiment"),
            "window_index": event.get("window_index"),
            "timestamp": to_jsonable(event.get("timestamp")),
            "window_start": to_jsonable(event.get("window_start")),
            "window_end": to_jsonable(event.get("window_end")),
            "cnn_prediction": cnn_prediction,
            "cnn_score": event.get("cnn_score"),
            "cnn_evidence": to_jsonable(event.get("cnn_evidence")),
            "isolation_forest_prediction": if_prediction,
            "isolation_forest_score": event.get("isolation_forest_score"),
            "isolation_forest_evidence": to_jsonable(
                event.get("isolation_forest_evidence")
            ),
            "agreement_status": "DISAGREE",
            "recommendation": tiebreaker.get("recommendation"),
            "rationale": tiebreaker.get("rationale"),
            "uncertainty": tiebreaker.get("uncertainty"),
            "tiebreaker_status": (
                "READY"
                if tiebreaker.get("response_status") == "VALID"
                else "FAILED"
                if tiebreaker
                else "NOT_REQUESTED"
            ),
            "tiebreaker_error": (
                tiebreaker.get("validation_error")
                or tiebreaker.get("response_status")
                if tiebreaker
                else None
            ),
            "historical_cases": to_jsonable(
                tiebreaker.get("historical_cases")
                or item["result"].get("fault_memory_cases", [])
            ),
            "status": (
                "AWAITING_REVIEW"
                if item.get("status") in {"AWAITING_REVIEW", "PENDING"}
                else item.get("status")
            ),
        })
    return {"reviews": reviews, "count": len(reviews)}


@app.get("/api/reviews/reconciliation")
def review_reconciliation():
    """Report inconsistent in-memory records without mutating or deleting them."""
    e = get_engine()
    inconsistent = []
    for case_id, item in e.pending_cases.items():
        event = item.get("event") or {}
        cnn = event.get("cnn_prediction")
        if_prediction = event.get("isolation_forest_prediction")
        if cnn in (0, 1) and if_prediction in (0, 1) and cnn == if_prediction:
            inconsistent.append({
                "case_id": case_id,
                "cnn_prediction": cnn,
                "isolation_forest_prediction": if_prediction,
                "status": item.get("status", "PENDING"),
                "action": "manual_review_required",
            })
    return {
        "stored_records": len(e.pending_cases),
        "pending_records": sum(
            item.get("status") in {"AWAITING_REVIEW", "PENDING"}
            for item in e.pending_cases.values()
        ),
        "genuine_disagreements": len(list_reviews()["reviews"]),
        "inconsistent_records": inconsistent,
        "mutated": False,
    }


@app.post("/api/hitl/{case_id:path}/ask-tiebreaker")
async def ask_tiebreaker(case_id: str):
    e = get_engine()
    if e.pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=e.pipeline_error or "Tiebreaker service unavailable.",
        )
    item = e.pending_cases.get(case_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Review case not found.")
    event = item.get("event") or {}
    if event.get("cnn_prediction") == event.get("isolation_forest_prediction"):
        raise HTTPException(
            status_code=409,
            detail="Tiebreaker requires a genuine detector disagreement.",
        )

    cached = item.get("tiebreaker")
    if cached and cached.get("response_status") == "VALID":
        return {"ok": True, "cached": True, **to_jsonable(cached)}

    with e.lock:
        if case_id in e.tiebreaker_inflight:
            raise HTTPException(
                status_code=429,
                detail="A Tiebreaker request is already active for this case.",
            )
        e.tiebreaker_inflight.add(case_id)

    try:
        historical_cases = item.get("result", {}).get("fault_memory_cases") or None
        result = await asyncio.to_thread(
            e.pipeline.ask_tiebreaker,
            event,
            historical_cases,
        )
        item["tiebreaker"] = result
        history_entry = {
            "status": result.get("response_status", "UNKNOWN"),
            "recommendation": result.get("recommendation"),
            "rationale": result.get("rationale"),
        }
        item.setdefault("tiebreaker_history", []).append(history_entry)
        e.review_store.update_tiebreaker(case_id, result, history_entry)
        response_status = str(result.get("response_status", ""))
        if response_status.startswith("API_ERROR:"):
            category = response_status.split(":", 1)[1]
            status_code = 429 if "rate limit" in category else 504 if "timeout" in category else 502
            raise HTTPException(
                status_code=status_code,
                detail=result.get("rationale") or f"Tiebreaker failed: {category}.",
            )
        return {"ok": True, "cached": False, **to_jsonable(result)}
    finally:
        with e.lock:
            e.tiebreaker_inflight.discard(case_id)


@app.post("/api/reviews/{case_id:path}/resolve")
def resolve_review(case_id: str, request: HITLRequest):
    e = get_engine()
    if e.pipeline is None:
        raise HTTPException(status_code=503, detail=e.pipeline_error or "Decision pipeline unavailable.")
    if case_id not in e.pending_cases:
        raise HTTPException(status_code=404, detail="Review case not found or already resolved.")

    action = request.action.strip().upper()
    if action not in VALID_ACTIONS:
        raise HTTPException(status_code=422, detail=f"action must be one of {sorted(VALID_ACTIONS)}")

    item = e.pending_cases[case_id]
    tiebreaker = item.get("tiebreaker") or {}
    recommendation = tiebreaker.get("recommendation")
    if not recommendation:
        raise HTTPException(status_code=422, detail="This case has no valid Tiebreaker recommendation.")

    if action == "OVERRIDE":
        if not request.override_diagnosis:
            raise HTTPException(status_code=422, detail="override_diagnosis is required for OVERRIDE.")
        if request.override_diagnosis.strip().upper() not in VALID_DIAGNOSES:
            raise HTTPException(status_code=422, detail=f"override_diagnosis must be one of {sorted(VALID_DIAGNOSES)}")
        if not request.resolution or not request.resolution.strip():
            raise HTTPException(status_code=422, detail="resolution/rationale is required for OVERRIDE.")

    try:
        result = e.pipeline.resolve_hitl(
            item["event"],
            tiebreaker_recommendation=recommendation,
            action=action,
            override_diagnosis=request.override_diagnosis,
            resolution=request.resolution,
            case_id=case_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Keep escalated cases visible in this process; resolved cases leave the pending queue.
    if action != "ESCALATE":
        e.review_store.update_status(case_id, "RESOLVED")
        e.pending_cases.pop(case_id, None)
    else:
        item["status"] = "ESCALATED_PENDING"
        e.review_store.update_status(case_id, "ESCALATED_PENDING")
    return {"ok": True, **to_jsonable(result)}


@app.get("/api/evaluation")
def evaluation_data():
    """Return available existing result CSVs; does not recompute metrics."""
    results_dir = ROOT / "results"
    files = []
    if results_dir.exists():
        for path in sorted(results_dir.rglob("*.csv")):
            try:
                relative = path.relative_to(results_dir).as_posix()
                files.append({
                    "name": relative,
                    "rows": sum(1 for _ in path.open("r", encoding="utf-8-sig", errors="replace")) - 1,
                    "path": str(path),
                })
            except OSError:
                continue
    return {
        "source": "Existing saved evaluation outputs; no metrics are recomputed by this endpoint.",
        "files": files,
        "cnn_threshold": get_engine().cnn_threshold,
        "isolation_forest_threshold": 0.0,
    }


@app.websocket("/ws/telemetry")
async def telemetry_socket(websocket: WebSocket):
    await websocket.accept()
    e = get_engine()
    e.clients.add(websocket)
    try:
        await websocket.send_json({"type": "stream_status", **e.status()})
        if e.latest:
            await websocket.send_json(to_jsonable(e.latest))
        while True:
            # Keep connection alive and allow simple client ping messages.
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        e.clients.discard(websocket)
