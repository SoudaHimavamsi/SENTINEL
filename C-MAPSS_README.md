# Multi-cutoff validation update

This patch adds actual end-cycle metadata to preprocessed train/validation windows and evaluates several fixed pre-failure cutoffs per held-out validation engine. Targets are reconstructed as `engine_max_cycle - selected_end_cycle` using actual cycle values, without the training RUL cap. Checkpoint selection and early stopping use RMSE over the same fixed multi-cutoff points.

Apply the ZIP into the project root and merge/overwrite the included files. Keep prior run directories unchanged.

Run:
```bash
python -m pytest tests/test_validation_protocol.py tests/test_preprocessing.py -v
python scripts/preprocess_data.py --subset FD001
mkdir -p data/processed/fd001_sensor_only
cp data/processed/FD001_windows.npz data/processed/fd001_sensor_only/
cp data/processed/FD001_scaler.joblib data/processed/fd001_sensor_only/
cp data/processed/FD001_preprocessing_manifest.json data/processed/fd001_sensor_only/
python scripts/train.py --data data/processed/fd001_sensor_only/FD001_windows.npz --run-dir runs/fd001_sensor_only_v4 --seed 42 --epochs 100 --batch-size 128 --patience 12
```

Default cutoff fractions are 0.50, 0.60, 0.70, 0.80, and 0.90 of each engine's maximum cycle. A cutoff is snapped to the latest available window at or before that requested cycle, and duplicate cycle selections are removed. Use the same fractions for every feature configuration. This is a reproducible approximation of truncation, not the official test set.

## FD004 baseline

The FD004 baseline requires these existing raw files under `data/raw/`:
`train_FD004.txt`, `test_FD004.txt`, and `RUL_FD004.txt`. Use the existing
Conda environment for every command:

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate ml
python scripts/validate_data.py --subset FD004 --raw-dir data/raw --report-dir reports
python scripts/preprocess_data.py --subset FD004 --raw-dir data/raw \
  --output-dir data/processed/fd004_seed42_w50 --window-size 50 \
  --val-fraction 0.2 --seed 42 --rul-cap 125 --include-operating-settings
python scripts/train.py \
  --data data/processed/fd004_seed42_w50/FD004_windows.npz \
  --run-dir runs/fd004_lstm_huber10_w50_seed42 --seed 42 --epochs 100 \
  --batch-size 128 --hidden-size 64 --num-layers 2 --dropout 0.2 \
  --lr 0.001 --patience 12 --loss huber --huber-delta 10 \
  --model lstm --cutoff-fractions 0.50,0.60,0.70,0.80,0.90
python scripts/evaluate.py \
  --data data/processed/fd004_seed42_w50/FD004_windows.npz \
  --checkpoint runs/fd004_lstm_huber10_w50_seed42/best_model.pt \
  --manifest data/processed/fd004_seed42_w50/FD004_preprocessing_manifest.json \
  --output runs/fd004_lstm_huber10_w50_seed42/official_test_metrics.json \
  --target-mode official-uncapped
python -m pytest tests/test_preprocessing.py tests/test_validation_protocol.py -v
```

Preprocessing artifacts are in `data/processed/fd004_seed42_w50/`; training
and evaluation artifacts are in `runs/fd004_lstm_huber10_w50_seed42/`.
Training and pseudo-terminal validation labels are capped at 125 cycles,
while official evaluation uses the uncapped labels from `RUL_FD004.txt`.

## Standalone online RUL interfaces

This repository remains RUL-only; anomaly detection, agreement/tiebreaker
logic, fault memory, HITL, and the dashboard are separate components. The
standalone online interfaces are documented in [INTEGRATION.md](INTEGRATION.md).

The RUL module now provides:

- `RULPredictor` for single-step, direct multi-step, and MC Dropout inference.
- `MultiStepLSTMRegressor` for fixed-horizon output when trained with
  `--model lstm_multistep --forecast-horizon H`.
- `RollingWindowInference` for independent per-engine windows.
- `replay_sensor_csv` and `scripts/replay_sensors.py` for historical replay.
- `PredictionHistory` backed by SQLite.
- A standard-library HTTP service in `scripts/serve_rul.py`.
- `horizon_wise_metrics` for per-offset evaluation.

For existing scalar checkpoints, multi-step requests use a documented
nonnegative cycle-ahead rollout. Direct horizon predictions require a
`lstm_multistep` checkpoint.
