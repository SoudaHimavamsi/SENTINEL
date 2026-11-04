#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np

from cmapss_rul.evaluation import horizon_wise_metrics
from cmapss_rul.inference import RULPredictor


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a direct multi-step RUL checkpoint horizon by horizon."
    )
    parser.add_argument("--data", required=True, help="NPZ with X_val and y_val.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be >= 1")

    with np.load(args.data) as data:
        required = {"X_val", "y_val"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Dataset is missing arrays: {sorted(missing)}")
        X_val = data["X_val"].astype(np.float32)
        y_val = data["y_val"].astype(np.float32).reshape(-1)

    predictor = RULPredictor.from_checkpoint(args.checkpoint)
    if predictor.model_type != "lstm_multistep":
        raise ValueError(
            "Horizon evaluation requires a checkpoint with model_type "
            "'lstm_multistep'."
        )
    offsets = np.arange(1, args.horizon + 1, dtype=np.float32)
    y_true = np.maximum(y_val[:, None] - offsets[None, :], 0.0)
    predictions = []
    for window in X_val:
        predictions.append(
            predictor.forecast(window, engine_id=1, horizon=args.horizon).predictions
        )
    result = horizon_wise_metrics(y_true, np.asarray(predictions))
    result.update({
        "data": str(Path(args.data)),
        "checkpoint": str(Path(args.checkpoint)),
        "horizon": args.horizon,
        "target_convention": "validation RUL minus future cycle offsets, clipped at zero",
    })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
