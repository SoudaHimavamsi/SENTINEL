# SENTINEL

SENTINEL is a predictive-maintenance application with three intelligence
layers: **detection** (SKAB Temporal CNN and Isolation Forest),
**prediction** (NASA C-MAPSS RUL with MC Dropout), and **decision support**
(fault memory, Tiebreaker, and HITL).

The application is arranged at the repository root. `src/` contains the
SENTINEL API, anomaly detectors, HITL workflow, and the `cmapss_rul` package;
`frontend/` contains the dashboard; `backend/app/` supplies shared contracts
and the lazy C-MAPSS adapter.

SKAB and C-MAPSS are intentionally separate datasets. SKAB has eight anomaly
sensors; C-MAPSS uses its manifest-defined operating settings and sensor
features. The adapter rejects incompatible sources and never fabricates
channels.

## Main paths

```text
docs/                         Integration and manual-testing documentation
backend/app/                  Shared contracts and existing-model adapters
src/                          SENTINEL API, anomaly workflow, and RUL package
frontend/                     React dashboard
data/SKAB/                    SKAB anomaly replay data
data/C-MAPSS/                 NASA C-MAPSS raw and processed data
models/                       Existing anomaly model artifacts
runs/                         Existing RUL checkpoints and history
```

Configure optional RUL artifacts with `.env` based on `.env.example`. The
backend is started from the repository root with
`python -m uvicorn src.api_server:app --reload --host 127.0.0.1 --port 8000`.
The dashboard is started separately from `frontend/` with `npm run dev`.
This integration task did not start services, install dependencies, run
inference, or execute tests.

See `docs/API_DOCUMENTATION.md`, `docs/ARCHITECTURE.md`, and
`docs/KNOWN_LIMITATIONS.md` for the integrated contracts and boundaries.
