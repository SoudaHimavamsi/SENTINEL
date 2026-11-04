"""
isolation_forest.py

Isolation Forest component for the SKAB anomaly-detection pipeline.

PURPOSE
-------
This module trains an Isolation Forest using NORMAL training windows
only.

Each 60-sample x 8-sensor temporal window is converted into 32
statistical features:

    For each of the 8 sensors:
        mean
        standard deviation
        minimum
        maximum

Therefore:

    8 sensors x 4 statistics = 32 features

The resulting feature vector is supplied to Isolation Forest.

INFERENCE
---------
For a new window:

    60 x 8
       |
       v
    32 features
       |
       v
    Isolation Forest
       |
       v
    normality score
       |
       v
    empirical anomaly score [0, 1]

Higher IF anomaly score = more abnormal.

PIPELINE CONTRACT
-----------------
Input window:

    [batch, 8, 60]

Feature representation:

    [batch, 32]

Output:

    IF anomaly score [batch]

Score interpretation:

    0.0 -> strongly consistent with training-normal data
    1.0 -> highly unusual relative to training-normal data

IMPORTANT
---------
This model is UNSUPERVISED.

It does not use anomaly labels when fitting the forest.

Only windows labelled NORMAL from the training experiments are used
to fit Isolation Forest.

The anomaly labels are used only for evaluation.

EXPERIMENT SPLIT
----------------
Training and validation are split by EXPERIMENT, not by window.

This prevents overlapping windows from the same experiment appearing
in both training and validation.

NORMALIZATION
-------------
The same sensor normalization statistics used by the Temp CNN are
used here.

Statistics are calculated from training experiments only.

MODEL PERSISTENCE
-----------------
The saved .joblib file contains:

    - fitted Isolation Forest
    - sensor order
    - window size
    - stride
    - normalization mean/std
    - normal-reference IF scores
    - score quantiles
    - configuration
    - training experiment list
    - validation experiment list

The saved artifact therefore contains everything required for
consistent inference.

DEPENDENCIES
------------
numpy
pandas
scikit-learn
joblib
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

from src.data_stream import SENSOR_COLUMNS


# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_WINDOW_SIZE = 60
DEFAULT_STRIDE = 1

DEFAULT_TRAIN_RATIO = 0.80
DEFAULT_SEED = 42

DEFAULT_N_ESTIMATORS = 300
DEFAULT_MAX_SAMPLES = "auto"
DEFAULT_MAX_FEATURES = 1.0

# Isolation Forest is deliberately fitted to normal data only.
#
# contamination is therefore NOT used as the source of the final
# anomaly threshold. The empirical score distribution is used
# instead.

DEFAULT_CONTAMINATION = "auto"

EPSILON = 1e-8

EXPECTED_FEATURE_COUNT = (
    len(SENSOR_COLUMNS) * 4
)


# ============================================================
# REPRODUCIBILITY
# ============================================================


def set_seed(seed: int) -> None:
    """
    Set random seeds used by this module.
    """

    random.seed(seed)
    np.random.seed(seed)


# ============================================================
# CSV LOADING
# ============================================================


REQUIRED_COLUMNS = [
    "datetime",
    *SENSOR_COLUMNS,
    "anomaly",
    "changepoint",
]


def load_experiment(
    csv_path: Path,
) -> pd.DataFrame:
    """
    Load one labeled SKAB experiment.

    SKAB CSV files are semicolon-separated.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"SKAB experiment not found:\n{csv_path}"
        )

    df = pd.read_csv(
        csv_path,
        sep=";",
    )

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"\nCSV is missing required columns:\n"
            f"{csv_path}\n\n"
            + "\n".join(missing)
        )

    df = df[
        REQUIRED_COLUMNS
    ].copy()

    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce",
    )

    # --------------------------------------------------------
    # Sensors
    # --------------------------------------------------------

    for column in SENSOR_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    for column in (
        "anomaly",
        "changepoint",
    ):

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        df[column] = (
            df[column]
            .fillna(0)
            .astype(np.int64)
        )

    # --------------------------------------------------------
    # Remove invalid sensor rows
    # --------------------------------------------------------

    df = df.dropna(
        subset=SENSOR_COLUMNS
    ).reset_index(drop=True)

    if len(df) == 0:
        raise ValueError(
            f"No valid sensor rows remain in:\n{csv_path}"
        )

    # --------------------------------------------------------
    # Validate labels
    # --------------------------------------------------------

    if not df["anomaly"].isin([0, 1]).all():

        raise ValueError(
            f"Invalid anomaly labels found in:\n{csv_path}"
        )

    if not df["changepoint"].isin([0, 1]).all():

        raise ValueError(
            f"Invalid changepoint labels found in:\n{csv_path}"
        )

    return df


# ============================================================
# DATASET DISCOVERY
# ============================================================


def find_labeled_experiments(
    dataset_root: Path,
    exclude_parts: Iterable[str] = (),
) -> list[Path]:
    """
    Find labeled SKAB experiment CSV files.

    anomaly-free data is excluded because it does not contain
    anomaly/changepoint columns.
    """

    dataset_root = Path(
        dataset_root
    )

    if not dataset_root.exists():

        raise FileNotFoundError(
            f"Dataset root does not exist:\n"
            f"{dataset_root}"
        )

    csv_files = sorted(
        dataset_root.rglob("*.csv"),
        key=lambda path: path.as_posix(),
    )

    labeled_files: list[Path] = []
    excluded = {str(part) for part in exclude_parts}

    for path in csv_files:

        if "anomaly-free" in path.parts:
            continue

        if any(part in excluded for part in path.parts):
            continue

        labeled_files.append(path)

    if not labeled_files:

        raise FileNotFoundError(
            "No labeled SKAB experiments found under:\n"
            f"{dataset_root}"
        )

    return labeled_files


# ============================================================
# EXPERIMENT SPLIT
# ============================================================


def split_experiments(
    csv_files: list[Path],
    train_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    """
    Split experiments rather than windows.

    This is essential because neighboring temporal windows overlap
    heavily.

    Returns:

        training experiments
        validation experiments
    """

    if not 0.0 < train_ratio < 1.0:

        raise ValueError(
            "train_ratio must be between 0 and 1."
        )

    files = list(csv_files)

    if len(files) < 2:

        raise ValueError(
            "At least two experiments are required."
        )

    rng = random.Random(seed)

    rng.shuffle(files)

    train_count = int(
        len(files) * train_ratio
    )

    train_count = max(
        1,
        min(
            train_count,
            len(files) - 1,
        ),
    )

    train_files = sorted(
        files[:train_count],
        key=lambda path: path.as_posix(),
    )

    validation_files = sorted(
        files[train_count:],
        key=lambda path: path.as_posix(),
    )

    return (
        train_files,
        validation_files,
    )


# ============================================================
# NORMALIZATION STATISTICS
# ============================================================


def calculate_training_statistics(
    csv_files: Iterable[Path],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate per-sensor mean/std from TRAINING experiments only.
    """

    sensor_count = len(
        SENSOR_COLUMNS
    )

    total = np.zeros(
        sensor_count,
        dtype=np.float64,
    )

    total_squared = np.zeros(
        sensor_count,
        dtype=np.float64,
    )

    count = 0

    for csv_path in csv_files:

        df = load_experiment(
            csv_path
        )

        values = df[
            SENSOR_COLUMNS
        ].to_numpy(
            dtype=np.float64
        )

        total += values.sum(
            axis=0
        )

        total_squared += (
            np.square(values)
            .sum(axis=0)
        )

        count += len(values)

    if count == 0:

        raise RuntimeError(
            "Training experiments contain no samples."
        )

    mean = (
        total / count
    )

    variance = (
        total_squared / count
        - np.square(mean)
    )

    variance = np.maximum(
        variance,
        0.0,
    )

    std = np.sqrt(
        variance
    )

    std = np.maximum(
        std,
        EPSILON,
    )

    return (
        mean,
        std,
    )


def load_normalization_statistics(
    path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load explicit mean/std arrays from a JSON normalization file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Normalization file not found:\n{path}")

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict) or "mean" not in payload or "std" not in payload:
        raise ValueError("Normalization file must contain mean and std arrays.")

    mean = np.asarray(payload["mean"], dtype=np.float64)
    std = np.asarray(payload["std"], dtype=np.float64)
    expected_shape = (len(SENSOR_COLUMNS),)
    if mean.shape != expected_shape or std.shape != expected_shape:
        raise ValueError(
            f"Normalization arrays must have shape {expected_shape}."
        )
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Normalization arrays must be finite.")
    if np.any(std <= 0):
        raise ValueError("Normalization std values must be positive.")
    return mean, std


# ============================================================
# WINDOW EXTRACTION
# ============================================================


def create_normalized_windows(
    df: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create normalized windows.

    Returns:

        windows:
            [N, 8, window_size]

        labels:
            [N]

    Window label:

        1 if ANY anomaly exists inside the window.
        0 otherwise.
    """

    if window_size <= 0:

        raise ValueError(
            "window_size must be positive."
        )

    if stride <= 0:

        raise ValueError(
            "stride must be positive."
        )

    values = df[
        SENSOR_COLUMNS
    ].to_numpy(
        dtype=np.float32
    )

    labels = df[
        "anomaly"
    ].to_numpy(
        dtype=np.int64
    )

    if len(values) < window_size:

        return (
            np.empty(
                (
                    0,
                    len(SENSOR_COLUMNS),
                    window_size,
                ),
                dtype=np.float32,
            ),
            np.empty(
                (0,),
                dtype=np.int64,
            ),
        )

    normalized = (
        values.astype(
            np.float64
        )
        - mean
    ) / std

    normalized = normalized.astype(
        np.float32
    )

    windows: list[np.ndarray] = []

    window_labels: list[int] = []

    for start in range(
        0,
        len(normalized) - window_size + 1,
        stride,
    ):

        end = (
            start
            + window_size
        )

        window = normalized[
            start:end
        ]

        label_window = labels[
            start:end
        ]

        label = int(
            np.any(
                label_window == 1
            )
        )

        # [time, sensors]
        #
        # -> [sensors, time]

        window = window.T

        windows.append(
            window
        )

        window_labels.append(
            label
        )

    if not windows:

        return (
            np.empty(
                (
                    0,
                    len(SENSOR_COLUMNS),
                    window_size,
                ),
                dtype=np.float32,
            ),
            np.empty(
                (0,),
                dtype=np.int64,
            ),
        )

    X = np.stack(
        windows
    ).astype(
        np.float32,
        copy=False,
    )

    y = np.asarray(
        window_labels,
        dtype=np.int64,
    )

    return (
        X,
        y,
    )


# ============================================================
# FEATURE EXTRACTION
# ============================================================


def windows_to_features(
    windows: np.ndarray,
) -> np.ndarray:
    """
    Convert temporal windows to 32 statistical features.

    Input:

        [N, 8, T]

    Output:

        [N, 32]

    Feature order for each sensor:

        mean
        std
        min
        max

    Sensor order follows SENSOR_COLUMNS.
    """

    if windows.ndim != 3:

        raise ValueError(
            "windows must have shape "
            "[N, sensors, time]. "
            f"Received {windows.shape}"
        )

    if windows.shape[1] != len(
        SENSOR_COLUMNS
    ):

        raise ValueError(
            "Unexpected sensor count.\n"
            f"Expected: {len(SENSOR_COLUMNS)}\n"
            f"Received: {windows.shape[1]}"
        )

    if len(windows) == 0:

        return np.empty(
            (
                0,
                EXPECTED_FEATURE_COUNT,
            ),
            dtype=np.float32,
        )

    mean = windows.mean(
        axis=2
    )

    std = windows.std(
        axis=2
    )

    minimum = windows.min(
        axis=2
    )

    maximum = windows.max(
        axis=2
    )

    # Stack statistics for each sensor.
    #
    # Result:
    #
    # sensor 0:
    #   mean, std, min, max
    #
    # sensor 1:
    #   mean, std, min, max
    #
    # ...

    features = np.stack(
        (
            mean,
            std,
            minimum,
            maximum,
        ),
        axis=2,
    )

    features = features.reshape(
        len(windows),
        -1,
    )

    if features.shape[1] != (
        EXPECTED_FEATURE_COUNT
    ):

        raise RuntimeError(
            "Unexpected IF feature count.\n"
            f"Expected: {EXPECTED_FEATURE_COUNT}\n"
            f"Received: {features.shape[1]}"
        )

    if not np.isfinite(
        features
    ).all():

        raise RuntimeError(
            "Non-finite values detected in IF features."
        )

    return features.astype(
        np.float32,
        copy=False,
    )


# ============================================================
# DATASET BUILDING
# ============================================================


def build_feature_dataset(
    csv_files: list[Path],
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int,
    stride: int,
    normal_only: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build IF feature vectors from experiments.

    If normal_only=True, only windows whose window-level anomaly
    label is 0 are returned.

    This is used when fitting Isolation Forest.
    """

    feature_parts: list[np.ndarray] = []

    label_parts: list[np.ndarray] = []

    for csv_path in csv_files:

        df = load_experiment(
            csv_path
        )

        windows, labels = (
            create_normalized_windows(
                df=df,
                mean=mean,
                std=std,
                window_size=window_size,
                stride=stride,
            )
        )

        if len(windows) == 0:

            print(
                "Warning: skipping experiment "
                f"with fewer than {window_size} samples: "
                f"{csv_path}"
            )

            continue

        if normal_only:

            mask = (
                labels == 0
            )

            windows = windows[
                mask
            ]

            labels = labels[
                mask
            ]

            if len(windows) == 0:

                continue

        features = windows_to_features(
            windows
        )

        feature_parts.append(
            features
        )

        label_parts.append(
            labels
        )

    if not feature_parts:

        raise RuntimeError(
            "No IF feature vectors were generated."
        )

    X = np.concatenate(
        feature_parts,
        axis=0,
    )

    y = np.concatenate(
        label_parts,
        axis=0,
    )

    return (
        X,
        y,
    )


# ============================================================
# EMPIRICAL SCORE MODEL
# ============================================================


def calculate_reference_quantiles(
    normal_scores: np.ndarray,
) -> dict[str, float]:
    """
    Calculate robust quantile reference points from normal training
    scores.

    Isolation Forest decision_function:

        higher = more normal
        lower  = more abnormal

    We therefore retain the decision scores but convert them to
    anomaly scores during inference.

    The quantiles provide a stable reference distribution.
    """

    normal_scores = np.asarray(
        normal_scores,
        dtype=np.float64,
    )

    if normal_scores.ndim != 1:

        raise ValueError(
            "normal_scores must be one-dimensional."
        )

    if len(normal_scores) == 0:

        raise ValueError(
            "No normal scores were provided."
        )

    if not np.isfinite(
        normal_scores
    ).all():

        raise ValueError(
            "Normal reference scores contain non-finite values."
        )

    quantiles = {
        "q01": float(
            np.quantile(
                normal_scores,
                0.01,
            )
        ),

        "q05": float(
            np.quantile(
                normal_scores,
                0.05,
            )
        ),

        "q10": float(
            np.quantile(
                normal_scores,
                0.10,
            )
        ),

        "q25": float(
            np.quantile(
                normal_scores,
                0.25,
            )
        ),

        "q50": float(
            np.quantile(
                normal_scores,
                0.50,
            )
        ),

        "q75": float(
            np.quantile(
                normal_scores,
                0.75,
            )
        ),

        "q90": float(
            np.quantile(
                normal_scores,
                0.90,
            )
        ),

        "q95": float(
            np.quantile(
                normal_scores,
                0.95,
            )
        ),

        "q99": float(
            np.quantile(
                normal_scores,
                0.99,
            )
        ),

        "minimum": float(
            np.min(
                normal_scores
            )
        ),

        "maximum": float(
            np.max(
                normal_scores
            )
        ),
    }

    return quantiles


def decision_scores_to_anomaly_scores(
    decision_scores: np.ndarray,
    reference_quantiles: dict[str, float],
) -> np.ndarray:
    """
    Convert Isolation Forest decision_function values into
    normalized anomaly scores in [0, 1].

    IMPORTANT:

        IsolationForest.decision_function:
            higher = more normal
            lower  = more abnormal

    Therefore we reverse the direction.

    Reference range:

        q01 -> anomaly score 1
        q99 -> anomaly score 0

    Values below q01 are clipped to 1.
    Values above q99 are clipped to 0.

    This is an empirical NORMAL-reference score, not a probability.
    """

    scores = np.asarray(
        decision_scores,
        dtype=np.float64,
    )

    if scores.ndim == 0:

        scores = scores.reshape(1)

    if not np.isfinite(
        scores
    ).all():

        raise ValueError(
            "Decision scores contain non-finite values."
        )

    low = float(
        reference_quantiles["q01"]
    )

    high = float(
        reference_quantiles["q99"]
    )

    # It is possible, especially on small or highly concentrated
    # datasets, for q01 and q99 to be nearly identical.
    #
    # In that case a percentile-based scale is impossible.
    #
    # Use q05/q95 as a fallback.

    if high - low <= EPSILON:

        low = float(
            reference_quantiles["q05"]
        )

        high = float(
            reference_quantiles["q95"]
        )

    if high - low <= EPSILON:

        # All normal reference scores are effectively identical.
        #
        # We cannot infer a meaningful continuous scale.
        #
        # Use a conservative binary-like mapping around the common
        # score instead of dividing by zero.

        center = float(
            reference_quantiles["q50"]
        )

        anomaly_scores = np.where(
            scores < center,
            1.0,
            0.0,
        )

        return anomaly_scores.astype(
            np.float64
        )

    # Higher decision_function = more normal.
    #
    # Reverse the scale.

    anomaly_scores = (
        high - scores
    ) / (
        high - low
    )

    anomaly_scores = np.clip(
        anomaly_scores,
        0.0,
        1.0,
    )

    return anomaly_scores.astype(
        np.float64,
        copy=False,
    )


# ============================================================
# MODEL WRAPPER
# ============================================================


class IsolationForestDetector:
    """
    Saved/loaded Isolation Forest detector.

    This class contains:

        - fitted sklearn IsolationForest
        - normalization statistics
        - score-reference statistics
        - feature configuration
        - metadata
    """

    def __init__(
        self,
        model: IsolationForest,
        mean: np.ndarray,
        std: np.ndarray,
        window_size: int,
        stride: int,
        reference_quantiles: dict[str, float],
    ) -> None:

        self.model = model

        self.mean = np.asarray(
            mean,
            dtype=np.float64,
        )

        self.std = np.asarray(
            std,
            dtype=np.float64,
        )

        self.window_size = int(
            window_size
        )

        self.stride = int(
            stride
        )

        self.reference_quantiles = (
            dict(
                reference_quantiles
            )
        )

        self.sensor_columns = tuple(
            SENSOR_COLUMNS
        )

    # ========================================================
    # FEATURE VECTOR
    # ========================================================

    def window_to_features(
        self,
        window: np.ndarray,
    ) -> np.ndarray:
        """
        Convert one normalized window to [1, 32].
        """

        window = np.asarray(
            window,
            dtype=np.float32,
        )

        if window.ndim != 2:

            raise ValueError(
                "window must have shape "
                "[sensors, time]. "
                f"Received {window.shape}"
            )

        expected_shape = (
            len(SENSOR_COLUMNS),
            self.window_size,
        )

        if tuple(window.shape) != (
            expected_shape
        ):

            raise ValueError(
                "Incorrect window shape.\n"
                f"Expected: {expected_shape}\n"
                f"Received: {tuple(window.shape)}"
            )

        return windows_to_features(
            window[
                None,
                ...
            ]
        )

    # ========================================================
    # RAW DECISION FUNCTION
    # ========================================================

    def predict(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Return native sklearn labels: 1=inlier, -1=outlier.
        """
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                "features must have shape "
                f"[batch, {EXPECTED_FEATURE_COUNT}]. "
                f"Received {features.shape}"
            )
        if not np.isfinite(features).all():
            raise ValueError("Features contain non-finite values.")
        return self.model.predict(features)

    def predict_canonical(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """Return canonical project labels: 0=normal, 1=anomaly."""
        return (self.predict(features) == -1).astype(np.int64)

    def decision_function(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Return native Isolation Forest decision_function scores.

        Higher = more normal.
        Lower = more abnormal.
        """

        features = np.asarray(
            features,
            dtype=np.float32,
        )

        if features.ndim != 2:

            raise ValueError(
                "features must have shape "
                f"[batch, {EXPECTED_FEATURE_COUNT}]. "
                f"Received {features.shape}"
            )

        if features.shape[1] != (
            EXPECTED_FEATURE_COUNT
        ):

            raise ValueError(
                "Incorrect feature count.\n"
                f"Expected: {EXPECTED_FEATURE_COUNT}\n"
                f"Received: {features.shape[1]}"
            )

        if not np.isfinite(
            features
        ).all():

            raise ValueError(
                "Features contain non-finite values."
            )

        return self.model.decision_function(
            features
        )

    # ========================================================
    # ANOMALY SCORE
    # ========================================================

    def anomaly_score(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Return normalized anomaly scores.

        Higher = more anomalous.

        Range:

            [0, 1]
        """

        decision_scores = (
            self.decision_function(
                features
            )
        )

        anomaly_scores = (
            decision_scores_to_anomaly_scores(
                decision_scores,
                self.reference_quantiles,
            )
        )

        return anomaly_scores

    # ========================================================
    # WINDOW SCORE
    # ========================================================

    def score_window(
        self,
        normalized_window: np.ndarray,
    ) -> float:
        """
        Score one normalized [8, 60] window.
        """

        features = (
            self.window_to_features(
                normalized_window
            )
        )

        score = self.anomaly_score(
            features
        )

        return float(
            score[0]
        )


# ============================================================
# SAVE / LOAD
# ============================================================


def save_detector(
    path: Path,
    detector: IsolationForestDetector,
    train_files: list[Path],
    validation_files: list[Path],
    normal_training_windows: int,
    excluded_path_parts: Iterable[str] = (),
) -> None:
    """
    Save the detector using joblib.

    Only load this artifact if it was created by a trusted source.
    """

    path = Path(
        path
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = {
        "artifact_type": (
            "SKAB_IsolationForestDetector"
        ),

        "artifact_version": 1,

        "model": detector.model,

        "sensor_columns": list(
            detector.sensor_columns
        ),

        "window_size": int(
            detector.window_size
        ),

        "stride": int(
            detector.stride
        ),

        "normalization": {
            "mean": detector.mean.tolist(),
            "std": detector.std.tolist(),
        },

        "reference_quantiles": dict(
            detector.reference_quantiles
        ),

        "feature_definition": {
            "statistics": [
                "mean",
                "std",
                "min",
                "max",
            ],

            "features_per_sensor": 4,

            "total_features": (
                EXPECTED_FEATURE_COUNT
            ),
        },

        "training": {
            "normal_windows": int(
                normal_training_windows
            ),

            "train_experiments": [
                str(path)
                for path in train_files
            ],

            "validation_experiments": [
                str(path)
                for path in validation_files
            ],
            "excluded_path_parts": sorted(
                {str(part) for part in excluded_path_parts}
            ),
        },
    }

    joblib.dump(
        artifact,
        path,
    )


def load_detector(
    path: Path,
) -> tuple[IsolationForestDetector, dict]:
    """
    Load a saved detector.

    The file must have been produced by this script or another
    trusted compatible implementation.
    """

    path = Path(
        path
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Isolation Forest model not found:\n"
            f"{path}"
        )

    artifact = joblib.load(
        path
    )

    if not isinstance(
        artifact,
        dict,
    ):

        raise ValueError(
            "Invalid Isolation Forest artifact."
        )

    if artifact.get(
        "artifact_type"
    ) != "SKAB_IsolationForestDetector":

        raise ValueError(
            "Artifact type is not "
            "SKAB_IsolationForestDetector."
        )

    required = [
        "model",
        "sensor_columns",
        "window_size",
        "stride",
        "normalization",
        "reference_quantiles",
    ]

    missing = [
        key
        for key in required
        if key not in artifact
    ]

    if missing:

        raise ValueError(
            "Isolation Forest artifact is missing:\n"
            + "\n".join(missing)
        )

    sensor_columns = tuple(
        artifact["sensor_columns"]
    )

    expected_sensors = tuple(
        SENSOR_COLUMNS
    )

    if sensor_columns != expected_sensors:

        raise ValueError(
            "Saved sensor order does not match current "
            "SENSOR_COLUMNS.\n\n"
            f"Saved:   {sensor_columns}\n"
            f"Current: {expected_sensors}"
        )

    normalization = artifact[
        "normalization"
    ]

    mean = np.asarray(
        normalization["mean"],
        dtype=np.float64,
    )

    std = np.asarray(
        normalization["std"],
        dtype=np.float64,
    )

    if mean.shape != (
        len(SENSOR_COLUMNS),
    ):

        raise ValueError(
            "Saved normalization mean has incorrect shape."
        )

    if std.shape != (
        len(SENSOR_COLUMNS),
    ):

        raise ValueError(
            "Saved normalization std has incorrect shape."
        )

    if np.any(
        std <= 0
    ):

        raise ValueError(
            "Saved normalization std contains non-positive values."
        )

    model = artifact[
        "model"
    ]

    if not isinstance(
        model,
        IsolationForest,
    ):

        raise ValueError(
            "Saved model is not an IsolationForest."
        )

    detector = IsolationForestDetector(
        model=model,
        mean=mean,
        std=std,
        window_size=int(
            artifact["window_size"]
        ),
        stride=int(
            artifact["stride"]
        ),
        reference_quantiles=artifact[
            "reference_quantiles"
        ],
    )

    return (
        detector,
        artifact,
    )


# ============================================================
# TRAINING
# ============================================================


def train_detector(
    dataset_root: Path,
    output_path: Path,
    window_size: int,
    stride: int,
    train_ratio: float,
    seed: int,
    n_estimators: int,
    max_samples: str,
    max_features: float,
    exclude_parts: Iterable[str] = (),
    normalization_path: Path | None = None,
) -> None:
    """
    Train Isolation Forest using normal training windows only.
    """

    set_seed(
        seed
    )

    dataset_root = Path(
        dataset_root
    )

    output_path = Path(
        output_path
    )

    print("=" * 80)
    print("ISOLATION FOREST TRAINING")
    print("=" * 80)

    print(
        f"Dataset root       : {dataset_root}"
    )

    print(
        f"Window size        : {window_size}"
    )

    print(
        f"Stride             : {stride}"
    )

    print(
        f"Train ratio        : {train_ratio}"
    )

    print(
        f"Estimators         : {n_estimators}"
    )

    print(
        f"Max samples        : {max_samples}"
    )

    print(
        f"Max features       : {max_features}"
    )

    print(
        "Training principle : NORMAL WINDOWS ONLY"
    )

    print(
        "Feature count      : "
        f"{EXPECTED_FEATURE_COUNT}"
    )

    # --------------------------------------------------------
    # Find experiments
    # --------------------------------------------------------

    csv_files = find_labeled_experiments(
        dataset_root,
        exclude_parts=exclude_parts,
    )

    print()

    print(
        f"Labeled experiments found: "
        f"{len(csv_files)}"
    )

    excluded_parts = sorted({str(part) for part in exclude_parts})
    if excluded_parts:
        print(
            "Excluded dataset path parts: "
            + ", ".join(excluded_parts)
        )

    # --------------------------------------------------------
    # Split experiments
    # --------------------------------------------------------

    train_files, validation_files = (
        split_experiments(
            csv_files=csv_files,
            train_ratio=train_ratio,
            seed=seed,
        )
    )

    print(
        f"Training experiments   : "
        f"{len(train_files)}"
    )

    print(
        f"Validation experiments : "
        f"{len(validation_files)}"
    )

    # --------------------------------------------------------
    # Print training split
    # --------------------------------------------------------

    print()

    print(
        "TRAINING EXPERIMENTS"
    )

    for path in train_files:

        print(
            f"  {path}"
        )

    # --------------------------------------------------------
    # Print validation split
    # --------------------------------------------------------

    print()

    print(
        "VALIDATION EXPERIMENTS"
    )

    for path in validation_files:

        print(
            f"  {path}"
        )

    # --------------------------------------------------------
    # Normalization
    # --------------------------------------------------------

    print()

    print(
        "Calculating normalization statistics "
        "from training experiments..."
    )

    if normalization_path is None:
        mean, std = calculate_training_statistics(train_files)
        print("Normalization source: selected training experiments")
    else:
        mean, std = load_normalization_statistics(normalization_path)
        print(f"Normalization source: {normalization_path}")

    print(
        "Normalization statistics:"
    )

    for index, sensor in enumerate(
        SENSOR_COLUMNS
    ):

        print(
            f"  {index}: "
            f"{sensor:<25} "
            f"mean={mean[index]:.6f} "
            f"std={std[index]:.6f}"
        )

    # --------------------------------------------------------
    # Build NORMAL training feature dataset
    # --------------------------------------------------------

    print()

    print(
        "Building NORMAL training windows..."
    )

    X_train, y_train = (
        build_feature_dataset(
            csv_files=train_files,
            mean=mean,
            std=std,
            window_size=window_size,
            stride=stride,
            normal_only=True,
        )
    )

    print(
        f"Normal training windows: "
        f"{len(X_train)}"
    )

    print(
        f"Training feature shape : "
        f"{X_train.shape}"
    )

    if X_train.shape[1] != (
        EXPECTED_FEATURE_COUNT
    ):

        raise RuntimeError(
            "Incorrect IF feature shape."
        )

    if not np.all(
        y_train == 0
    ):

        raise RuntimeError(
            "Training data contamination detected: "
            "anomalous windows entered the IF training set."
        )

    # --------------------------------------------------------
    # Build validation dataset
    #
    # IMPORTANT:
    # Validation anomalies are retained.
    # They are NOT used to fit the forest.
    # --------------------------------------------------------

    print()

    print(
        "Building validation windows..."
    )

    X_val, y_val = (
        build_feature_dataset(
            csv_files=validation_files,
            mean=mean,
            std=std,
            window_size=window_size,
            stride=stride,
            normal_only=False,
        )
    )

    print(
        f"Validation windows: "
        f"{len(X_val)}"
    )

    validation_normal = int(
        np.sum(
            y_val == 0
        )
    )

    validation_anomaly = int(
        np.sum(
            y_val == 1
        )
    )

    print()

    print(
        "Validation distribution:"
    )

    print(
        f"  Normal windows  : "
        f"{validation_normal}"
    )

    print(
        f"  Anomaly windows : "
        f"{validation_anomaly}"
    )

    if validation_normal == 0:

        raise RuntimeError(
            "Validation set contains no normal windows."
        )

    if validation_anomaly == 0:

        raise RuntimeError(
            "Validation set contains no anomalous windows."
        )

    # --------------------------------------------------------
    # Feature sanity check
    # --------------------------------------------------------

    if not np.isfinite(
        X_train
    ).all():

        raise RuntimeError(
            "Training features contain non-finite values."
        )

    if not np.isfinite(
        X_val
    ).all():

        raise RuntimeError(
            "Validation features contain non-finite values."
        )

    # --------------------------------------------------------
    # Train Isolation Forest
    # --------------------------------------------------------

    print()

    print(
        "Fitting Isolation Forest..."
    )

    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        max_features=max_features,
        contamination=DEFAULT_CONTAMINATION,
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(
        X_train
    )

    print(
        "Isolation Forest fit: PASS"
    )

    # --------------------------------------------------------
    # Reference distribution
    # --------------------------------------------------------

    normal_training_decision_scores = (
        model.decision_function(
            X_train
        )
    )

    if not np.isfinite(
        normal_training_decision_scores
    ).all():

        raise RuntimeError(
            "Training decision scores contain non-finite values."
        )

    reference_quantiles = (
        calculate_reference_quantiles(
            normal_training_decision_scores
        )
    )

    print()

    print(
        "NORMAL TRAINING SCORE REFERENCE"
    )

    print(
        f"  Q01 : "
        f"{reference_quantiles['q01']:.8f}"
    )

    print(
        f"  Q05 : "
        f"{reference_quantiles['q05']:.8f}"
    )

    print(
        f"  Q10 : "
        f"{reference_quantiles['q10']:.8f}"
    )

    print(
        f"  Q50 : "
        f"{reference_quantiles['q50']:.8f}"
    )

    print(
        f"  Q90 : "
        f"{reference_quantiles['q90']:.8f}"
    )

    print(
        f"  Q95 : "
        f"{reference_quantiles['q95']:.8f}"
    )

    print(
        f"  Q99 : "
        f"{reference_quantiles['q99']:.8f}"
    )

    # --------------------------------------------------------
    # Construct detector
    # --------------------------------------------------------

    detector = IsolationForestDetector(
        model=model,
        mean=mean,
        std=std,
        window_size=window_size,
        stride=stride,
        reference_quantiles=reference_quantiles,
    )

    # --------------------------------------------------------
    # Validate score conversion
    # --------------------------------------------------------

    train_if_scores = (
        detector.anomaly_score(
            X_train
        )
    )

    val_if_scores = (
        detector.anomaly_score(
            X_val
        )
    )

    if not np.isfinite(
        train_if_scores
    ).all():

        raise RuntimeError(
            "Training IF anomaly scores contain non-finite values."
        )

    if not np.isfinite(
        val_if_scores
    ).all():

        raise RuntimeError(
            "Validation IF anomaly scores contain non-finite values."
        )

    if (
        (train_if_scores < 0).any()
        or (train_if_scores > 1).any()
    ):

        raise RuntimeError(
            "Training IF anomaly scores are outside [0,1]."
        )

    if (
        (val_if_scores < 0).any()
        or (val_if_scores > 1).any()
    ):

        raise RuntimeError(
            "Validation IF anomaly scores are outside [0,1]."
        )

    # --------------------------------------------------------
    # Basic diagnostic
    # --------------------------------------------------------

    normal_val_scores = (
        val_if_scores[
            y_val == 0
        ]
    )

    anomaly_val_scores = (
        val_if_scores[
            y_val == 1
        ]
    )

    print()

    print(
        "VALIDATION IF SCORE DIAGNOSTIC"
    )

    print(
        f"  Normal mean IF score  : "
        f"{normal_val_scores.mean():.6f}"
    )

    print(
        f"  Normal median         : "
        f"{np.median(normal_val_scores):.6f}"
    )

    print(
        f"  Anomaly mean IF score : "
        f"{anomaly_val_scores.mean():.6f}"
    )

    print(
        f"  Anomaly median        : "
        f"{np.median(anomaly_val_scores):.6f}"
    )

    print(
        f"  Normal Q90            : "
        f"{np.quantile(normal_val_scores, 0.90):.6f}"
    )

    print(
        f"  Anomaly Q50           : "
        f"{np.quantile(anomaly_val_scores, 0.50):.6f}"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_detector(
        path=output_path,
        detector=detector,
        train_files=train_files,
        validation_files=validation_files,
        normal_training_windows=len(
            X_train
        ),
        excluded_path_parts=exclude_parts,
    )

    print()

    print("=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)

    print(
        f"Model              : {output_path}"
    )

    print(
        f"Normal train windows: {len(X_train)}"
    )

    print(
        f"Validation windows  : {len(X_val)}"
    )

    print(
        "Feature vector      : "
        f"[N, {EXPECTED_FEATURE_COUNT}]"
    )

    print(
        "Output score        : [0,1]"
    )

    print(
        "Score direction     : "
        "higher = more anomalous"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "The IF anomaly score is an empirical abnormality score,"
    )

    print(
        "not a calibrated probability."
    )

    # --------------------------------------------------------
    # Reload verification
    # --------------------------------------------------------

    print()

    print(
        "Reloading saved detector..."
    )

    loaded_detector, loaded_artifact = (
        load_detector(
            output_path
        )
    )

    # Check that reloaded model produces the same score.

    original_scores = detector.anomaly_score(
        X_val[:100]
    )

    reloaded_scores = loaded_detector.anomaly_score(
        X_val[:100]
    )

    if not np.allclose(
        original_scores,
        reloaded_scores,
        rtol=1e-10,
        atol=1e-10,
    ):

        raise RuntimeError(
            "Reloaded Isolation Forest does not reproduce "
            "the original scores."
        )

    print(
        "Checkpoint reload: PASS"
    )

    print(
        "Isolation Forest training pipeline completed successfully."
    )


# ============================================================
# INFERENCE
# ============================================================


def run_inference(
    checkpoint_path: Path,
    csv_path: Path,
    max_windows: int,
) -> None:
    """
    Run saved Isolation Forest on one SKAB experiment.

    This uses the saved normalization statistics and saved
    score-reference distribution.
    """

    detector, artifact = (
        load_detector(
            checkpoint_path
        )
    )

    df = load_experiment(
        csv_path
    )

    windows, labels = (
        create_normalized_windows(
            df=df,
            mean=detector.mean,
            std=detector.std,
            window_size=detector.window_size,
            stride=detector.stride,
        )
    )

    if len(windows) == 0:

        raise RuntimeError(
            "No windows could be generated."
        )

    features = windows_to_features(
        windows
    )

    decision_scores = (
        detector.decision_function(
            features
        )
    )

    anomaly_scores = (
        detector.anomaly_score(
            features
        )
    )

    print("=" * 100)
    print("ISOLATION FOREST INFERENCE")
    print("=" * 100)

    print(
        f"Checkpoint     : {checkpoint_path}"
    )

    print(
        f"Experiment     : {csv_path}"
    )

    print(
        f"Window size    : {detector.window_size}"
    )

    print(
        f"Stride         : {detector.stride}"
    )

    print(
        f"Total windows  : {len(windows)}"
    )

    print()

    print(
        "Window | IF Decision | IF Anomaly Score | Ground Truth"
    )

    print(
        "-" * 100
    )

    count = min(
        max_windows,
        len(windows),
    )

    for index in range(
        count
    ):

        print(
            f"{index + 1:06d} | "
            f"{decision_scores[index]:+.8f} | "
            f"{anomaly_scores[index]:.8f}         | "
            f"{labels[index]:^12d}"
        )

    print()

    print(
        "IF score interpretation:"
    )

    print(
        "  0.00 -> looks normal relative to training-normal reference"
    )

    print(
        "  1.00 -> highly unusual relative to training-normal reference"
    )

    print()

    print(
        "NOTE: IF anomaly score is not a probability."
    )


# ============================================================
# FEATURE TEST
# ============================================================


def run_feature_test(
    window_size: int,
) -> None:
    """
    Verify the exact 60 x 8 -> 32 feature transformation.
    """

    rng = np.random.default_rng(
        12345
    )

    dummy = rng.normal(
        size=(
            2,
            len(SENSOR_COLUMNS),
            window_size,
        )
    ).astype(
        np.float32
    )

    features = windows_to_features(
        dummy
    )

    expected_shape = (
        2,
        EXPECTED_FEATURE_COUNT,
    )

    if tuple(features.shape) != (
        expected_shape
    ):

        raise RuntimeError(
            "Feature extraction test failed.\n"
            f"Expected: {expected_shape}\n"
            f"Received: {features.shape}"
        )

    if not np.isfinite(
        features
    ).all():

        raise RuntimeError(
            "Feature extraction produced non-finite values."
        )

    print(
        "Feature extraction test: PASS"
    )

    print(
        f"  Input : {dummy.shape}"
    )

    print(
        f"  Output: {features.shape}"
    )

    print(
        "  Features per sensor: mean, std, min, max"
    )


# ============================================================
# CLI
# ============================================================


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Train and test the SKAB Isolation Forest detector."
        )
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    parser.add_argument(
        "--dataset-root",
        default="data/SKAB",
        help=(
            "SKAB dataset root. "
            "Default: data/SKAB"
        ),
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    parser.add_argument(
        "--output",
        default="models/isolation_forest.joblib",
        help=(
            "Output detector path. "
            "Default: models/isolation_forest.joblib"
        ),
    )

    # --------------------------------------------------------
    # Windowing
    # --------------------------------------------------------

    parser.add_argument(
        "--window-size",
        type=int,
        default=DEFAULT_WINDOW_SIZE,
        help=(
            "Temporal window size. "
            "Default: 60"
        ),
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
        help=(
            "Window stride. "
            "Default: 1"
        ),
    )

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help=(
            "Training experiment ratio. "
            "Default: 0.80"
        ),
    )

    parser.add_argument(
        "--exclude-part",
        action="append",
        default=[],
        help=(
            "Exclude experiments containing this path component. "
            "Repeat for multiple components, e.g. --exclude-part valve1."
        ),
    )

    parser.add_argument(
        "--normalization-json",
        default=None,
        help=(
            "Optional JSON file containing the shared mean/std arrays. "
            "Use only with an explicitly approved training-time source."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            "Random seed. "
            "Default: 42"
        ),
    )

    # --------------------------------------------------------
    # Isolation Forest
    # --------------------------------------------------------

    parser.add_argument(
        "--n-estimators",
        type=int,
        default=DEFAULT_N_ESTIMATORS,
        help=(
            "Number of Isolation Forest trees. "
            "Default: 300"
        ),
    )

    parser.add_argument(
        "--max-samples",
        default=DEFAULT_MAX_SAMPLES,
        help=(
            "Maximum samples per tree. "
            "Default: auto"
        ),
    )

    parser.add_argument(
        "--max-features",
        type=float,
        default=DEFAULT_MAX_FEATURES,
        help=(
            "Fraction of features considered per tree. "
            "Default: 1.0"
        ),
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    parser.add_argument(
        "--test-checkpoint",
        default=None,
        help=(
            "Run inference using an existing detector."
        ),
    )

    parser.add_argument(
        "--test-csv",
        default="valve1/3.csv",
        help=(
            "CSV for inference. "
            "Default: valve1/3.csv"
        ),
    )

    parser.add_argument(
        "--max-test-windows",
        type=int,
        default=20,
        help=(
            "Number of inference windows to print. "
            "Default: 20"
        ),
    )

    # --------------------------------------------------------
    # Feature test
    # --------------------------------------------------------

    parser.add_argument(
        "--feature-test",
        action="store_true",
        help=(
            "Run only the feature extraction test."
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate arguments
    # --------------------------------------------------------

    if args.window_size <= 0:

        parser.error(
            "--window-size must be positive."
        )

    if args.stride <= 0:

        parser.error(
            "--stride must be positive."
        )

    if not 0.0 < args.train_ratio < 1.0:

        parser.error(
            "--train-ratio must be between 0 and 1."
        )

    if args.n_estimators <= 0:

        parser.error(
            "--n-estimators must be positive."
        )

    if not 0.0 < args.max_features <= 1.0:

        parser.error(
            "--max-features must be in (0,1]."
        )

    if args.max_test_windows <= 0:

        parser.error(
            "--max-test-windows must be positive."
        )

    # --------------------------------------------------------
    # Feature-only mode
    # --------------------------------------------------------

    if args.feature_test:

        run_feature_test(
            window_size=args.window_size
        )

        return

    # --------------------------------------------------------
    # Inference mode
    # --------------------------------------------------------

    if args.test_checkpoint is not None:

        checkpoint_path = Path(
            args.test_checkpoint
        )

        if not checkpoint_path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found:\n"
                f"{checkpoint_path}"
            )

        csv_path = (
            Path(
                args.dataset_root
            )
            / args.test_csv
        ).resolve()

        if not csv_path.exists():

            raise FileNotFoundError(
                f"Test CSV not found:\n"
                f"{csv_path}"
            )

        run_inference(
            checkpoint_path=checkpoint_path,
            csv_path=csv_path,
            max_windows=args.max_test_windows,
        )

        return

    # --------------------------------------------------------
    # Training mode
    # --------------------------------------------------------

    train_detector(
        dataset_root=Path(
            args.dataset_root
        ).resolve(),

        output_path=Path(
            args.output
        ),

        window_size=args.window_size,

        stride=args.stride,

        train_ratio=args.train_ratio,

        seed=args.seed,

        n_estimators=args.n_estimators,

        max_samples=args.max_samples,

        max_features=args.max_features,
        exclude_parts=args.exclude_part,
        normalization_path=(
            Path(args.normalization_json)
            if args.normalization_json is not None
            else None
        ),
    )


# ============================================================
# ENTRY POINT
# ============================================================


if __name__ == "__main__":
    main()