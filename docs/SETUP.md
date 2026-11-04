# SENTINEL Setup

No dependencies are installed by the integration work. Use the existing
environments and lockfiles when performing setup manually.

Set RUL paths in the repository `.env` (see `.env.example`) only when using
matching C-MAPSS artifacts. For example, the checkpoint, preprocessing
manifest, and scaler must belong to the same feature configuration and
window size.

The backend is started from the repository root with the command documented in
`howtorun.txt`. The React dashboard uses the commands documented in
`frontend/README.md`.
