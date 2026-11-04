#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from cmapss_rul.models.lstm import LSTMRegressor
from cmapss_rul.models.cnn import CNNRegressor
from cmapss_rul.models.cnn_lstm import CNNLSTMRegressor
from cmapss_rul.models.multistep_lstm import MultiStepLSTMRegressor
from cmapss_rul.metrics import regression_metrics


def build_model(checkpoint):
    model_type = checkpoint.get("model_type", "lstm")
    config = checkpoint.get("model_config")

    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing a valid model_config.")

    constructors = {
        "lstm": LSTMRegressor,
        "cnn": CNNRegressor,
        "cnn_lstm": CNNLSTMRegressor,
        "lstm_multistep": MultiStepLSTMRegressor,
    }

    if model_type not in constructors:
        raise ValueError(f"Unsupported checkpoint model_type: {model_type}")

    return constructors[model_type](**config), model_type, config


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an LSTM, CNN, or CNN-LSTM C-MAPSS checkpoint."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--target-mode",
        choices=["official-uncapped", "capped-125"],
        default="official-uncapped",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional preprocessing manifest JSON to validate.",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    data_path = Path(args.data)
    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    with np.load(data_path) as data:
        required = {"X_test", "y_test", "test_units"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Dataset is missing arrays: {sorted(missing)}")

        X_test = data["X_test"].astype(np.float32)
        y_raw = data["y_test"].astype(np.float32).reshape(-1)
        test_units = data["test_units"].astype(np.int64).reshape(-1)

    if X_test.ndim != 3:
        raise ValueError(f"Expected X_test to be 3D; got shape {X_test.shape}")

    if not (len(X_test) == len(y_raw) == len(test_units)):
        raise ValueError("X_test, y_test, and test_units have inconsistent lengths.")

    if len(np.unique(test_units)) != len(test_units):
        raise ValueError("Duplicate test engine IDs detected.")

    if not np.isfinite(X_test).all() or not np.isfinite(y_raw).all():
        raise ValueError("Dataset contains NaN or infinite values.")

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else data_path.with_name(
            data_path.name.replace("_windows.npz", "_preprocessing_manifest.json")
        )
    )

    manifest = None
    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8") as f:
            manifest = json.load(f)

        expected_window = manifest.get("window_size")
        expected_features = manifest.get("n_features")

        if expected_window is not None and X_test.shape[1] != expected_window:
            raise ValueError(
                f"Window mismatch: dataset has {X_test.shape[1]}, "
                f"manifest expects {expected_window}."
            )
        if expected_features is not None and X_test.shape[2] != expected_features:
            raise ValueError(
                f"Feature mismatch: dataset has {X_test.shape[2]}, "
                f"manifest expects {expected_features}."
            )
        if (
            "feature_columns" in manifest
            and len(manifest["feature_columns"]) != X_test.shape[2]
        ):
            raise ValueError("Manifest feature_columns length is inconsistent.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )

    model, model_type, config = build_model(checkpoint)

    if X_test.shape[2] != config["input_size"]:
        raise ValueError(
            f"Checkpoint expects {config['input_size']} features, "
            f"but dataset has {X_test.shape[2]}."
        )
    if model_type == "lstm_multistep":
        raise ValueError(
            "Direct multi-step checkpoints require scripts/evaluate_horizon.py "
            "with validation horizon targets."
        )

    model = model.to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    y_true = np.minimum(y_raw, 125) if args.target_mode == "capped-125" else y_raw

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    predictions = []
    with torch.inference_mode():
        for (xb,) in loader:
            predictions.append(model(xb.to(device)).cpu().numpy())

    y_pred = np.concatenate(predictions).reshape(-1)

    # RUL cannot be negative. Preserve predictions above 125 for uncapped
    # evaluation; only the target changes when capped-125 is selected.
    y_pred = np.maximum(y_pred, 0.0)

    metrics = regression_metrics(y_true, y_pred)
    metrics.update({
        "model_type": model_type,
        "model_config": config,
        "target_mode": args.target_mode,
        "prediction_min": float(y_pred.min()),
        "prediction_max": float(y_pred.max()),
        "true_rul_min": float(y_true.min()),
        "true_rul_max": float(y_true.max()),
        "checkpoint": str(checkpoint_path),
        "data": str(data_path),
        "manifest": str(manifest_path) if manifest is not None else None,
        "device": str(device),
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    pred_path = output_path.with_name(output_path.stem + "_predictions.csv")
    pd.DataFrame({
        "engine_id": test_units,
        "true_rul": y_true,
        "predicted_rul": y_pred,
        "error_pred_minus_true": y_pred - y_true,
    }).to_csv(pred_path, index=False)

    print(json.dumps(metrics, indent=2))
    print(f"Predictions: {pred_path}")


if __name__ == "__main__":
    main()
