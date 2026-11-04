# Runtime Debugging Findings

## Isolation Forest

The trained detector is loaded from
`models/isolation_forest_local.joblib`. Its loader
validates the artifact type, saved sensor order, eight-channel normalization,
window size, stride, and the 32-feature representation. Inference uses the
original ordered per-sensor mean/std/min/max feature vector.

The detector uses `predict()` for the native label and
`decision_function()` for the displayed score. Scikit-learn's policy remains
unchanged: values below `0.0` are outliers and values at or above `0.0` are
inliers. Decisions are made from the unrounded value. The dashboard previously
read `decision_score`/`score`, while the backend telemetry supplied only
`decision_function`, so the frontend fell back to a fabricated `0.0` display.
The response now supplies and consumes the native score explicitly and shows
more precision.

Model status now distinguishes loaded, unavailable, and inference-error
states. Detector inference failures are reported in telemetry instead of being
shown as an inlier.

## HITL queue

The authoritative queue is the `hitl_review_cases` table in the existing
SQLite history database; `SentinelEngine.pending_cases` is only its loaded
process cache. The server previously exposed every in-memory record as
`DISAGREE` without rechecking the stored detector outputs. New records are now
created only for unequal canonical predictions. Records with equal stored
outputs are preserved but excluded from the active disagreement queue and
reported by `GET /api/reviews/reconciliation`. That endpoint is report-only
and does not delete or rewrite historical cases.

## On-demand Tiebreaker

Replay disagreement processing now stops after agreement comparison and fault
memory retrieval. Groq is not called automatically. Operators call:

`POST /api/hitl/{case_id}/ask-tiebreaker`

Successful results are attached to the selected case and returned from
`GET /api/reviews`. A successful result is cached. An active duplicate request
returns HTTP 429; provider rate limits return HTTP 429, timeouts return 504,
and other provider failures return 502. Failed attempts are retained in the
case's in-memory `tiebreaker_history` and may be retried. Human approval,
override, or escalation still uses the existing HITL and fault-memory flow.

## RUL artifacts

The discovered compatible FD004 configuration is:

- Checkpoint:
  `runs/fd004_lstm_huber10_w50_seed42/best_model.pt`
- Manifest:
  `data/C-MAPSS/processed/fd004_seed42_w50/FD004_preprocessing_manifest.json`
- Scaler:
  `data/C-MAPSS/processed/fd004_seed42_w50/FD004_scaler.joblib`
- Model input: 24 features, window size 50, LSTM checkpoint.

These are now the integration defaults and remain overridable with
`SENTINEL_RUL_CHECKPOINT`, `SENTINEL_RUL_MANIFEST`, and
`SENTINEL_RUL_SCALER`. Status distinguishes ready, artifact missing, and
initialization failure. SKAB observations are rejected before reaching the
C-MAPSS adapter.
