# SENTINEL API

The existing anomaly/dashboard routes remain available:

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/status` | Model, data-source, replay, and pipeline status |
| GET | `/api/experiments` | Available SKAB experiments |
| POST | `/api/stream/start` | Start manual SKAB replay |
| POST | `/api/stream/pause` | Pause replay |
| POST | `/api/stream/resume` | Resume replay |
| POST | `/api/stream/stop` | Stop replay |
| POST | `/api/stream/reset` | Reset replay state |
| GET | `/api/telemetry/latest` | Latest detector telemetry |
| GET | `/api/reviews` | Pending HITL cases |
| GET | `/api/reviews/reconciliation` | Report inconsistent preserved records |
| POST | `/api/reviews/{case_id}/resolve` | Approve, override, or escalate |
| POST | `/api/hitl/{case_id}/ask-tiebreaker` | Explicitly invoke the existing Tiebreaker |
| GET | `/api/evaluation` | Existing saved evaluation metadata |
| WS | `/ws/telemetry` | Replay status and detector telemetry |

Added RUL routes delegate to the existing `cmapss_rul.api.RULService`:

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/rul/status` | Lazy RUL availability and metadata |
| POST | `/api/rul/predict` | Existing scalar-window prediction |
| POST | `/api/rul/forecast` | Existing multi-step forecast |
| POST | `/api/rul/observe` | Dataset-validated rolling observation |
| GET | `/api/rul/replay/fd004` | FD004 replay metadata and one engine's observations |
| POST | `/api/rul/replay` | Explicit C-MAPSS observation replay |
| POST | `/api/rul/simulation/reset` | Reset one engine's rolling simulation window |
| POST | `/api/rul/simulation/step` | Advance one C-MAPSS observation and return its forecast |
| GET | `/api/rul/history` | Existing SQLite prediction history |

The standalone `/v1/*` RUL server remains unchanged and is still supported.

`POST /api/rul/replay` accepts:

```json
{
  "engine_id": 1,
  "horizon": 5,
  "mc_samples": 30,
  "observations": [
    {
      "timestamp": "2026-01-01T00:00:00Z",
      "source_dataset": "C-MAPSS",
      "sensor_values": {"setting_1": 0.0}
    }
  ]
}
```

The `sensor_values` object must contain exactly the feature names from the
configured FD004 manifest. SKAB observations are rejected.

The RUL dashboard obtains the available engine IDs from
`GET /api/rul/replay/fd004`, then requests one engine with
`GET /api/rul/replay/fd004?engine_id=<id>`. The returned observations are sent
unchanged to `POST /api/rul/replay`; no SKAB telemetry is used.
The replay endpoint consumes the full selected engine sequence to build its
rolling window but performs the requested prediction/forecast once at the
final observation, avoiding one model invocation per CSV row.
