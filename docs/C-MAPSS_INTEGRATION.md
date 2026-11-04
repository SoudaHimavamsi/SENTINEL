# Standalone RUL Integration Contract

This repository is the standalone RUL development module for SENTINEL. It
does not implement anomaly detection, agreement/disagreement routing, fault
memory, human review, a dashboard, or a central SENTINEL orchestrator.

The public integration surface is intentionally limited to RUL inference,
sensor replay, rolling per-engine state, and prediction history.

## Public Python interfaces

```python
from cmapss_rul.api import RULService
from cmapss_rul.inference import RULPredictor
from cmapss_rul.history import PredictionHistory
from cmapss_rul.replay import RollingWindowInference, replay_sensor_csv
```

`RULPredictor.from_checkpoint(path)` loads an existing checkpoint and exposes:

- `predict(window, engine_id, timestamp=None)`
- `forecast(window, engine_id, horizon, timestamp=None)`
- `predict_mc_dropout(window, engine_id, samples=30, confidence=0.95)`
- `forecast_mc_dropout(window, engine_id, horizon, samples=30, confidence=0.95)`

`RULService` combines a predictor, feature ordering, rolling per-engine
windows, optional `StandardScaler`, and SQLite prediction history.

## Sensor contract

Each observation must include:

- `engine_id`: positive integer.
- `timestamp`: ISO-8601 string. The service does not reinterpret timezone data.
- `values`: either an array in exactly the manifest `feature_columns` order or
  an object keyed by those exact feature names.

The feature order and window size come from the preprocessing manifest:

```json
{
  "feature_names": ["setting_1", "setting_2", "setting_3", "sensor_1"],
  "window_size": 50
}
```

When a scaler is configured and `values` is an object, the service applies the
saved scaler before storing the row in the rolling window. If no scaler is
configured, callers must supply already scaled values. The model input width
must equal the manifest feature count.

## Prediction contracts

Single-step response:

```json
{
  "engine_id": 7,
  "predicted_rul": 81.4,
  "timestamp": "2026-11-01T12:00:00+00:00",
  "model_version": "best_model",
  "model_type": "lstm"
}
```

Multi-step response:

```json
{
  "engine_id": 7,
  "predictions": [80.4, 79.4, 78.4, 77.4, 76.4],
  "offsets": [1, 2, 3, 4, 5],
  "timestamp": "2026-11-01T12:00:00+00:00",
  "model_version": "best_model",
  "model_type": "lstm_multistep"
}
```

The current scalar checkpoints remain supported. For a scalar checkpoint,
multi-step inference provides a nonnegative cycle-ahead rollout by subtracting
the requested offsets from the scalar prediction. A checkpoint with
`model_type: "lstm_multistep"` provides direct horizon outputs.

MC Dropout responses add:

```json
{
  "uncertainty": {
    "std": [2.1, 2.4],
    "lower": [74.0, 76.2],
    "upper": [82.1, 85.7],
    "samples": 30,
    "confidence": 0.95
  }
}
```

MC Dropout is inference-time stochastic sampling. The model is put in
evaluation mode except for dropout layers and LSTM dropout.

## Prediction history

`PredictionHistory` stores events in SQLite. The default service path is
`runs/rul_prediction_history.sqlite3`; callers can provide another path.

Each event has:

```json
{
  "event_id": 12,
  "engine_id": 7,
  "timestamp": "2026-11-01T12:00:00+00:00",
  "kind": "prediction",
  "payload": {}
}
```

History is RUL-local storage. It is not coupled to the future dashboard or
anomaly repository.

## HTTP API

Start the standard-library server:

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate ml
python scripts/serve_rul.py \
  --checkpoint runs/fd004_lstm_huber10_w50_seed42/best_model.pt \
  --manifest data/processed/fd004_seed42_w50/FD004_preprocessing_manifest.json \
  --scaler data/processed/fd004_seed42_w50/FD004_scaler.joblib \
  --history runs/fd004_lstm_huber10_w50_seed42/prediction_history.sqlite3
```

Endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/health` | Liveness |
| GET | `/v1/metadata` | Model, feature, device, and window metadata |
| POST | `/v1/predict` | Predict from one complete scaled window |
| POST | `/v1/forecast` | Forecast from one complete scaled window |
| POST | `/v1/observe` | Add one raw/scaled observation to an engine rolling window |
| GET | `/v1/history?engine_id=7&limit=100` | Retrieve persisted events |

`/v1/predict` request:

```json
{
  "engine_id": 7,
  "window": [[0.0, 0.1, 0.2]],
  "timestamp": "2026-11-01T12:00:00+00:00",
  "mc_samples": 30
}
```

`/v1/forecast` adds `"horizon": 5`. `/v1/observe` replaces `window` with
`"values"` and may include `"horizon"` and `"mc_samples"`. A mapping of raw
feature names is scaled when `--scaler` was supplied.

Errors return JSON with `error` and `message`. Invalid client data is HTTP
400; unexpected inference failures are HTTP 500.

## Historical replay

Replay CSV files must contain `engine_id`, `timestamp`, and every manifest
feature column:

```bash
python scripts/replay_sensors.py \
  --input sensor_replay.csv \
  --checkpoint runs/fd004_lstm_huber10_w50_seed42/best_model.pt \
  --manifest data/processed/fd004_seed42_w50/FD004_preprocessing_manifest.json \
  --scaler data/processed/fd004_seed42_w50/FD004_scaler.joblib \
  --horizon 5 \
  --output replay_results.json
```

Rows from different engines are kept in independent rolling windows. Initial
windows are padded by repeating the first observation, matching the existing
short-trajectory padding convention.

## Horizon-wise evaluation

`cmapss_rul.evaluation.horizon_wise_metrics(y_true, y_pred)` accepts equal
two-dimensional `(samples, horizon)` arrays and returns metrics for each
horizon plus mean MAE, RMSE, and NASA score. It does not use official test
data for checkpoint selection.

## Integration guidance

### Anomaly detection module

The future anomaly component can consume `PredictionResult` or
`ForecastResult` messages as an independent signal. It should correlate
`engine_id` and `timestamp`, but should not import anomaly implementation
details into this repository. RUL errors are explicit JSON errors and should
be routed by the future orchestrator according to its own policy.

### Dashboard module

The dashboard can consume the HTTP responses or a future gateway can translate
prediction-history events into WebSocket messages. This repository does not
implement WebSockets or React components.

### Central SENTINEL orchestrator

The orchestrator should own service discovery, authentication, retries,
cross-module correlation, and lifecycle management. The RUL service owns only
model loading, feature/scaler compatibility, rolling windows, inference, and
RUL history.

## Model and environment requirements

- Activate the existing `ml` Conda environment.
- Use a checkpoint whose `model_config.input_size` equals manifest `n_features`.
- Use the matching manifest feature order and window size.
- Use the matching saved scaler when sending raw feature values.
- Python 3.12 and the installed PyTorch build are the verified environment.
- The HTTP implementation uses only the Python standard library in addition
  to the existing RUL dependencies.
