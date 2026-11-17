import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}")
    error = y_pred - y_true
    # PHM08 convention: underestimation is penalized with scale 13,
    # overestimation with scale 10. Lower score is better.
    score_terms = np.where(error < 0, np.expm1(-error / 13.0), np.expm1(error / 10.0))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "nasa_score": float(np.sum(score_terms)),
        "mean_error_pred_minus_true": float(np.mean(error)),
        "late_prediction_fraction": float(np.mean(error > 0)),
        "n": int(len(y_true)),
    }

def constant_mean_predictor(y_train, n):
    return np.full(int(n), np.mean(np.asarray(y_train, dtype=np.float64)), dtype=np.float64)
