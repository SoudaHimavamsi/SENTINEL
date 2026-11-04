from typing import Any

import numpy as np

from .metrics import regression_metrics


def horizon_wise_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Calculate scalar regression metrics independently for each horizon."""
    truth = np.asarray(y_true, dtype=np.float64)
    prediction = np.asarray(y_pred, dtype=np.float64)
    if truth.ndim != 2 or prediction.shape != truth.shape:
        raise ValueError(
            f"Expected equal 2D arrays; got y_true={truth.shape}, "
            f"y_pred={prediction.shape}."
        )
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Horizon arrays contain NaN or infinite values.")
    per_horizon = [
        regression_metrics(truth[:, index], prediction[:, index])
        for index in range(truth.shape[1])
    ]
    return {
        "horizon_count": int(truth.shape[1]),
        "per_horizon": per_horizon,
        "mean_mae": float(np.mean([item["mae"] for item in per_horizon])),
        "mean_rmse": float(np.mean([item["rmse"] for item in per_horizon])),
        "mean_nasa_score": float(
            np.mean([item["nasa_score"] for item in per_horizon])
        ),
    }
