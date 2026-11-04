# Known Limitations

- The current dashboard is centered on SKAB replay and detector/HITL views.
  C-MAPSS RUL data must be supplied through the new RUL routes; SKAB telemetry
  is explicitly not RUL-compatible.
- RUL configuration is opt-in because no single checkpoint can safely be
  assumed to match every stored manifest. The integration currently defaults
  to the verified FD004 checkpoint/manifest/scaler trio and reports missing or
  incompatible artifacts explicitly.
- HITL cases are persisted in the existing RUL SQLite history database under
  the `hitl_review_cases` table. The reconciliation endpoint reports
  inconsistent records without deleting them; it does not rewrite historical
  decisions.
- The C-MAPSS replay endpoint accepts explicit manifest-shaped observations.
  It intentionally does not reinterpret SKAB CSV rows as C-MAPSS features.
- Fault-memory retrieval and Tiebreaker behavior depend on their existing
  optional services and credentials.
- Existing model artifacts are loaded only when the application is manually
  started; this task did not run inference or startup.
