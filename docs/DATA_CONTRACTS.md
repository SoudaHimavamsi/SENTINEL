# SENTINEL Data Contracts

`backend.app.contracts.SensorEnvelope` contains `asset_id`, `timestamp`,
`source_dataset`, `sensor_values`, optional `sequence_id`, and optional
`operating_conditions`.

The anomaly contract remains the existing SKAB contract: eight ordered sensors,
normalized rolling windows, Temporal CNN input `[batch, 8, time]`, and
Isolation Forest features `[batch, 32]`.

The RUL contract remains the existing C-MAPSS manifest contract. The adapter
requires the exact manifest feature names and order and rejects all other
schemas before calling `RULService`.
