# SENTINEL Integration Audit

## Scope

This audit covers the two existing implementations in this workspace and the
provided `SENTINEL Walkthrough.pdf`. The PDF remains the
authoritative visual/functional reference and is intentionally retained in its
original location.

## Existing structure

- `src/cmapss_rul/`: standalone C-MAPSS RUL package, checkpoints, manifests,
  replay scripts, SQLite history, and RUL HTTP API.
- `src/`: SKAB anomaly models, agreement/fault-memory/
  Tiebreaker/HITL pipeline, FastAPI/WebSocket adapter, React dashboard,
  checkpoints, ChromaDB, and evaluation outputs.
- `backend/app/`: new application-level contracts and adapters. Existing
  model implementations remain in their original repositories.

## Implemented functionality

### RUL

`cmapss_rul.api.RULService` wraps `RULPredictor`, `RollingWindowInference`,
MC Dropout, and `PredictionHistory`. It supports `/v1/health`, `/v1/metadata`,
`/v1/predict`, `/v1/forecast`, `/v1/observe`, and `/v1/history`. The RUL
adapter delegates to these interfaces and validates the manifest feature order.

### Anomaly and decision support

`src/preprocess.py` preserves the eight-channel SKAB window, normalization,
`[1, 8, window_size]` Temporal CNN input, and 32-feature Isolation Forest
input. `src/agreement_engine.py` compares binary decisions. On disagreement,
`src/sentinel_decision_pipeline.py` performs fault-memory retrieval,
Tiebreaker resolution, and HITL persistence through the existing modules.

### Dashboard

The existing React dashboard consumes the existing FastAPI `/api/*` and
`/ws/telemetry` contracts. It already provides stream controls, sensor cards,
live detector output, review actions, and evaluation output.

## Existing dependencies and storage

- RUL: NumPy, pandas, scikit-learn, PyTorch-compatible runtime, joblib as
  required for the saved scaler, and SQLite history.
- Anomaly: NumPy, pandas, SciPy, scikit-learn, PyTorch, joblib, ChromaDB,
  sentence-transformers, Groq client, matplotlib, and python-dotenv.
- Frontend: React/Vite/TypeScript with the existing package lock.
- Artifacts and data are retained in their original locations; no datasets,
  checkpoints, SQLite databases, or ChromaDB files were moved or duplicated.

## Integration gaps addressed

1. Added `SensorEnvelope` as a correlation envelope without replacing either
   model schema.
2. Added a lazy `RULAdapter` with explicit C-MAPSS feature/order validation.
3. Added unified RUL status, predict, forecast, observe, and history routes to
   the existing FastAPI server.
4. Added RUL and data-source availability to `/api/status`.
5. Ensured SKAB telemetry is explicitly marked RUL-incompatible.
6. Preserved detector agreement results when Groq/fault-memory services are
   unavailable; disagreement is reported as requiring unavailable decision
   support rather than being silently resolved.

## Existing implementations preserved

The RUL model classes, preprocessing algorithms, replay implementation,
checkpoints, manifests, anomaly model classes, fault-memory implementation,
Tiebreaker implementation, HITL resolver, frontend components, and stored
artifacts remain in place. Integration changes add routing, persistence, and
status handling without replacing those implementations.

## Incomplete or environment-dependent functionality

- RUL defaults to the verified FD004 checkpoint/manifest/scaler trio and
  reports missing or incompatible artifacts explicitly.
- Fault memory requires the existing ChromaDB and embedding dependencies.
- Tiebreaker calls require `GROQ_API_KEY`; detector agreement remains available
  without it.
- SKAB data cannot produce a C-MAPSS RUL prediction and is never coerced into
  one.
