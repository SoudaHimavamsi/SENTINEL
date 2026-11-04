# SENTINEL integration layer

`backend/app` contains only application contracts and adapters. It does not
reimplement either model. The current FastAPI entry point remains
`src/api_server.py`, which imports this package through
the workspace root and exposes the unified routes.
