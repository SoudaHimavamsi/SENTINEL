"""
SENTINEL FastAPI adapter.

Run from the project root:
    python -m uvicorn src.api_server:app --reload

This adapter reuses the existing trained models and pipeline. It does not train
models or alter the existing preprocessing/detector implementation.
"""

from __future__ import annotations

import asyncio
import os
import threading
import csv
import json
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.data_stream import SENSOR_COLUMNS, SensorStream
from src.fault_memory import FaultMemory
from src.hitl import VALID_ACTIONS, VALID_DIAGNOSES
from src.isolation_forest import load_detector
from src.preprocess import ModelRouter, Preprocessor, resolve_dataset_root
from src.sentinel_decision_pipeline import SentinelDecisionPipeline
from src.temp_CNN import load_checkpoint
from backend.app.adapters.rul import RULAdapter
from backend.app.contracts import SensorEnvelope
from backend.app.config import SentinelPaths

ROOT = Path(__file__).resolve().parent.parent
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
        paths = SentinelPaths.from_workspace(ROOT)
        self.rul = RULAdapter(
            rul_root=paths.rul_root,
            checkpoint=paths.rul_checkpoint,
            manifest=paths.rul_manifest,
            scaler=paths.rul_scaler,
            history=paths.rul_history,
        )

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
        self.pending_cases: dict[str, dict[str, Any]] = {}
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
        return {
            "running": self.running,
            "paused": self.paused,
            "experiment": self.experiment,
            "windows_processed": self.windows_processed,
            "max_windows": self.max_windows,
            "window_size": self.window_size,
            "stride": self.stride,
            "cnn_threshold": self.cnn_threshold,
            "cnn_temperature": self.cnn_temperature,
            "isolation_forest_threshold": 0.0,
            "device": DEVICE,
            "pipeline_available": self.pipeline is not None,
            "pipeline_note": self.pipeline_error,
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

                model_results = await asyncio.to_thread(self.router.run, processed)
                cnn = model_results["temp_cnn"]
                isolation = model_results["isolation_forest"]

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
                            "window_index": processed["window_index"],
                        },
                    )

                if result and result.get("agreement_status") == "DISAGREE":
                    event = result.get("event") or {}
                    case_id = str(event.get("case_id") or f"{self.experiment}:{processed['window_index']}")
                    self.pending_cases[case_id] = {
                        "event": event,
                        "tiebreaker": result.get("tiebreaker") or {},
                        "result": result,
                    }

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
                        "prediction": cnn["prediction_label"],
                        "prediction_value": cnn["prediction"],
                        "anomaly_probability": cnn["anomaly_probability"],
                        "normal_probability": cnn["normal_probability"],
                        "threshold": cnn["threshold"],
                    },
                    "isolation_forest": {
                        "prediction": "ANOMALY" if isolation["prediction"] else "NORMAL",
                        "prediction_value": isolation["prediction"],
                        "decision_function": isolation["decision_function"],
                        "threshold": 0.0,
                        "score_is_probability": False,
                    },
                    "decision": {
                        "agreement_status": result.get("agreement_status") if result else "UNAVAILABLE",
                        "reason": result.get("reason") if result else self.pipeline_error,
                        "next_stage": result.get("next_stage") if result else "DETECTORS_ONLY",
                        "tiebreaker": result.get("tiebreaker") if result else None,
                        "fault_memory_cases": result.get("fault_memory_cases", []) if result else [],
                        "case_id": next(
                            (key for key, value in self.pending_cases.items()
                             if value.get("event") is (result or {}).get("event")),
                            None,
                        ) if result else None,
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
    if engine is None:
        engine = SentinelEngine()
    yield
    if engine:
        await engine.stop_worker()


app = FastAPI(title="SENTINEL API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://sentinel-frontend-foxi.onrender.com",
        "http://192.168.0.100:3000",
        "http://192.168.0.106:3000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)


def get_engine() -> SentinelEngine:
    global engine
    if engine is None:
        engine = SentinelEngine()
    return engine

def build_rul_envelope(request: RULObservationRequest) -> SensorEnvelope:
    return SensorEnvelope(
        asset_id=request.asset_id,
        timestamp=request.timestamp,
        source_dataset=request.source_dataset,
        sensor_values=request.sensor_values,
        sequence_id=request.sequence_id,
        operating_conditions=request.operating_conditions,
    )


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
    e.last_error = None
    e.paused = False
    await e.broadcast({"type": "stream_status", **e.status()})
    return {"ok": True, **e.status()}


@app.get("/api/telemetry/latest")
def latest_telemetry():
    e = get_engine()
    return e.latest or {"message": "No telemetry yet. Start a stream first."}


@app.get("/api/reviews")
def list_reviews():
    e = get_engine()
    reviews = []
    for case_id, item in e.pending_cases.items():
        if item.get("status") == "ESCALATED_PENDING":
            continue
        event = item.get("event") or {}
        tiebreaker = item.get("tiebreaker") or {}
        reviews.append({
            "case_id": case_id,
            "timestamp": to_jsonable(event.get("timestamp")),
            "window_start": to_jsonable(event.get("window_start")),
            "window_end": to_jsonable(event.get("window_end")),
            "cnn_prediction": event.get("cnn_label"),
            "cnn_score": event.get("cnn_score"),
            "isolation_forest_prediction": event.get("isolation_forest_label"),
            "isolation_forest_score": event.get("isolation_forest_score"),
            "agreement_status": "DISAGREE",
            "recommendation": tiebreaker.get("recommendation"),
            "rationale": tiebreaker.get("rationale"),
            "uncertainty": tiebreaker.get("uncertainty"),
            "historical_cases": to_jsonable(item["result"].get("fault_memory_cases", [])),
            "status": "AWAITING_REVIEW",
        })
    return {"reviews": reviews, "count": len(reviews)}


@app.post("/api/reviews/{case_id:path}/resolve")
def resolve_review(case_id: str, request: HITLRequest):
    import urllib.parse
    case_id = urllib.parse.unquote(case_id)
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
        e.pending_cases.pop(case_id, None)
    else:
        item["status"] = "ESCALATED_PENDING"
    return {"ok": True, **to_jsonable(result)}

@app.get("/api/rul/status")
def rul_status():
    return to_jsonable(get_engine().rul.status())


@app.post("/api/rul/predict")
def rul_predict(request: RULWindowRequest):
    try:
        result = get_engine().rul.predict(request.model_dump())
        return to_jsonable(result)
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/rul/forecast")
def rul_forecast(request: RULForecastRequest):
    try:
        result = get_engine().rul.forecast(request.model_dump())
        return to_jsonable(result)
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/rul/observe")
def rul_observe(request: RULObservationRequest):
    try:
        envelope = build_rul_envelope(request)
        result = get_engine().rul.observe(
            envelope,
            horizon=request.horizon,
            mc_samples=request.mc_samples,
        )
        return to_jsonable(result)
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/rul/history")
def rul_history(
    engine_id: int | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
):
    try:
        result = get_engine().rul.history_events(engine_id, limit)
        return to_jsonable(result)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/rul/replay/fd004")
def rul_replay_fd004(engine_id: int | None = None):
    """Return FD004 replay observations from the local CSV catalog."""
    replay_csv = ROOT / "data" / "C-MAPSS" / "replay" / "FD004_replay.csv"
    if not replay_csv.is_file():
        raise HTTPException(status_code=503, detail="FD004 replay CSV not found.")

    # Read manifest for feature info
    manifest_path = ROOT / "data" / "C-MAPSS" / "processed" / "fd004_seed42_w50" / "FD004_preprocessing_manifest.json"
    feature_names = ["setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
    window_size = 50
    rul_cap = 125
    if manifest_path.is_file():
        try:
            with open(manifest_path, encoding="utf-8") as _f:
                _manifest = json.load(_f)
            feature_names = _manifest.get("feature_columns", feature_names)
            window_size = _manifest.get("window_size", window_size)
            rul_cap = _manifest.get("rul_cap", rul_cap)
        except Exception:
            pass

    observations = []
    engine_ids_seen: list[int] = []
    try:
        with open(replay_csv, newline="", encoding="utf-8") as _f:
            reader = csv.DictReader(_f)
            for row in reader:
                eid = int(row["engine_id"])
                if eid not in engine_ids_seen:
                    engine_ids_seen.append(eid)
                if engine_id is not None and eid != engine_id:
                    continue
                sensor_values: dict[str, float] = {}
                for col in feature_names:
                    if col in row:
                        try:
                            sensor_values[col] = float(row[col])
                        except (ValueError, TypeError):
                            sensor_values[col] = 0.0
                observations.append({
                    "asset_id": f"FD004-engine-{eid}",
                    "timestamp": row.get("timestamp", ""),
                    "source_dataset": "C-MAPSS",
                    "sensor_values": sensor_values,
                    "sequence_id": str(eid),
                    "operating_conditions": None,
                })
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read replay CSV: {exc}")

    return {
        "dataset": "C-MAPSS",
        "filename": "FD004_replay.csv",
        "feature_names": feature_names,
        "window_size": window_size,
        "rul_cap": rul_cap,
        "engine_ids": engine_ids_seen,
        "engine_id": engine_id,
        "observations": observations,
    }


@app.post("/api/rul/simulation/reset")
def rul_simulation_reset(engine_id: int = Query(..., ge=1)):
    """Reset the rolling window for the given engine."""
    try:
        get_engine().rul.reset_engine(engine_id)
        return {"ok": True, "engine_id": engine_id, "message": f"Engine {engine_id} rolling window reset."}
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/rul/simulation/step")
def rul_simulation_step(request: RULSimulationStepRequest):
    """Ingest one observation for the given engine and return the current RUL prediction."""
    e = get_engine()
    # Override asset_id with engine_id so the adapter can cast it to int internally.
    obs = request.observation
    obs_with_engine = RULObservationRequest(
        asset_id=str(request.engine_id),
        timestamp=obs.timestamp,
        source_dataset=obs.source_dataset,
        sensor_values=obs.sensor_values,
        sequence_id=obs.sequence_id if obs.sequence_id is not None else str(request.engine_id),
        operating_conditions=obs.operating_conditions,
        horizon=obs.horizon,
        mc_samples=obs.mc_samples,
    )
    try:
        envelope = build_rul_envelope(obs_with_engine)
        result = e.rul.observe(
            envelope,
            horizon=request.horizon,
            mc_samples=request.mc_samples,
        )
        return to_jsonable(result)
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/rul/replay")
def rul_replay(request: RULReplayRequest):
    """Run bulk replay of observations for the given engine."""
    e = get_engine()
    try:
        # Build SensorEnvelope list; asset_id must be the engine_id string for int() cast in adapter.
        envelopes = [
            build_rul_envelope(
                RULObservationRequest(
                    asset_id=str(request.engine_id),
                    timestamp=obs.timestamp,
                    source_dataset=obs.source_dataset,
                    sensor_values=obs.sensor_values,
                    sequence_id=obs.sequence_id if obs.sequence_id is not None else str(request.engine_id),
                    operating_conditions=obs.operating_conditions,
                    horizon=obs.horizon,
                    mc_samples=obs.mc_samples,
                )
            )
            for obs in request.observations
        ]
        result = e.rul.replay(
            request.engine_id,
            envelopes,
            horizon=request.horizon,
            mc_samples=request.mc_samples,
        )
        return to_jsonable(result)
    except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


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
