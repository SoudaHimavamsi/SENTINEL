"""
evaluate_fusion.py

Evaluate the existing Temp CNN and Isolation Forest together on the
same seven UNSEEN validation experiments.

The script does NOT train either model.

Pipeline:

    60 x 8 sensor window
            |
            +------------------------+
            |                        |
            v                        v
       Temp CNN                 Isolation Forest
            |                        |
            v                        v
     continuous score          continuous score
            |                        |
            +-----------+------------+
                        |
                        v
                     fusion
                        |
                        v
              final anomaly score

Three detectors/signals are evaluated independently:

    1. CNN score
    2. IF anomaly score
    3. Fused anomaly score

Metrics:

    ROC-AUC
    Average Precision
    Best F1
    Best-F1 precision
    Best-F1 recall

Evaluation is performed separately for each validation experiment,
followed by an unweighted macro-average across experiments.

IMPORTANT
---------
The CNN binary decision threshold is NOT used for fusion.

The continuous CNN score is used.

The IF native decision_function has:

    lower = more abnormal

so it is converted into:

    IF anomaly ranking = -decision_function(...)

For fusion, the CNN and IF scores are independently min-max normalized
within the validation experiment.

Default fusion:

    fused = CNN_WEIGHT * CNN + IF_WEIGHT * IF

Default:

    CNN_WEIGHT = 0.50
    IF_WEIGHT  = 0.50

These weights are NOT claimed to be optimized weights.

They are only a 50/50 diagnostic baseline.

DO NOT interpret the resulting best-F1 as a final unbiased test result,
because the best threshold is selected from the same validation
experiment.

The primary comparison is:

    CNN ROC-AUC
    IF ROC-AUC
    Fusion ROC-AUC

and similarly Average Precision.

Requirements
------------
    numpy
    pandas
    torch
    scikit-learn
    joblib

This file expects these existing project files:

    temp_CNN.py
    isolation_forest.py

and these checkpoints:

    models/temp_cnn.pt
    models/isolation_forest.joblib
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve,
)

# ------------------------------------------------------------------
# Import project definitions.
#
# We deliberately import the project modules instead of duplicating
# their feature/window logic. This prevents the fusion evaluator
# from silently using a different preprocessing implementation.
# ------------------------------------------------------------------

from src import temp_CNN
from src import isolation_forest


# ================================================================
# DEFAULT CONFIGURATION
# ================================================================

DEFAULT_CNN_CHECKPOINT = Path(
    "models/temp_cnn.pt"
)

DEFAULT_IF_CHECKPOINT = Path(
    "models/isolation_forest.joblib"
)

DEFAULT_DEVICE = "cpu"

DEFAULT_CNN_WEIGHT = 0.50
DEFAULT_IF_WEIGHT = 0.50

EPSILON = 1e-12


# ================================================================
# SENSOR DEFINITIONS
# ================================================================

EXPECTED_SENSORS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]


# ================================================================
# GENERIC NUMERIC HELPERS
# ================================================================


def as_numpy_1d(
    value: Any,
    name: str,
) -> np.ndarray:
    """
    Convert tensor/array/list-like data to a finite 1-D float array.
    """

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()

    array = np.asarray(
        value,
        dtype=np.float64,
    )

    array = np.squeeze(array)

    if array.ndim == 0:
        array = array.reshape(1)

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D after squeezing. "
            f"Received shape {array.shape}."
        )

    if not np.isfinite(array).all():
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

    return array


# ================================================================
# SCORE NORMALIZATION
# ================================================================


def minmax_normalize(
    scores: np.ndarray,
) -> np.ndarray:
    """
    Min-max normalize a continuous anomaly score to [0, 1].

    This is used ONLY to put CNN and IF scores onto a common scale
    before the diagnostic 50/50 fusion.

    If every score is identical, return 0.0 for all entries rather
    than creating NaNs.
    """

    scores = as_numpy_1d(
        scores,
        "scores",
    )

    minimum = float(
        np.min(scores)
    )

    maximum = float(
        np.max(scores)
    )

    spread = maximum - minimum

    if spread <= EPSILON:
        return np.zeros_like(
            scores,
            dtype=np.float64,
        )

    normalized = (
        scores - minimum
    ) / spread

    normalized = np.clip(
        normalized,
        0.0,
        1.0,
    )

    return normalized


# ================================================================
# BEST F1
# ================================================================


def best_f1_from_scores(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float | int]:
    """
    Find the threshold giving the highest F1 for a continuous
    anomaly score where larger = more anomalous.

    Returns the corresponding confusion-matrix statistics.

    This is diagnostic threshold optimization, NOT an unbiased
    test estimate.
    """

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )

    scores = as_numpy_1d(
        scores,
        "scores",
    )

    if len(y_true) != len(scores):
        raise ValueError(
            "y_true and scores have different lengths."
        )

    if len(y_true) == 0:
        raise ValueError(
            "Cannot calculate F1 from an empty dataset."
        )

    unique_labels = np.unique(
        y_true
    )

    if not np.array_equal(
        unique_labels,
        np.array([0, 1]),
    ):
        raise ValueError(
            "Best-F1 calculation requires both classes 0 and 1."
        )

    _, _, thresholds = precision_recall_curve(
        y_true,
        scores,
    )

    if len(thresholds) == 0:
        threshold = float(
            scores[0]
        )

        predictions = (
            scores >= threshold
        ).astype(
            np.int64
        )

        best_f1 = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        best_precision = precision_score(
            y_true,
            predictions,
            zero_division=0,
        )

        best_recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

    else:
        best_f1 = -1.0
        best_precision = 0.0
        best_recall = 0.0
        threshold = float(
            thresholds[0]
        )

        for candidate in thresholds:

            predictions = (
                scores >= candidate
            ).astype(
                np.int64
            )

            current_f1 = f1_score(
                y_true,
                predictions,
                zero_division=0,
            )

            current_precision = precision_score(
                y_true,
                predictions,
                zero_division=0,
            )

            current_recall = recall_score(
                y_true,
                predictions,
                zero_division=0,
            )

            # Deterministic tie-breaking:
            #
            # higher F1
            # then higher precision
            # then higher threshold

            if current_f1 > best_f1 + EPSILON:

                choose = True

            elif abs(
                current_f1 - best_f1
            ) <= EPSILON:

                if (
                    current_precision
                    > best_precision + EPSILON
                ):

                    choose = True

                elif abs(
                    current_precision
                    - best_precision
                ) <= EPSILON:

                    choose = (
                        candidate > threshold
                    )

                else:
                    choose = False

            else:
                choose = False

            if choose:

                best_f1 = float(
                    current_f1
                )

                best_precision = float(
                    current_precision
                )

                best_recall = float(
                    current_recall
                )

                threshold = float(
                    candidate
                )

    predictions = (
        scores >= threshold
    ).astype(
        np.int64
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "f1": float(best_f1),
        "precision": float(best_precision),
        "recall": float(best_recall),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


# ================================================================
# MODEL LOADING — ISOLATION FOREST
# ================================================================


def load_if_checkpoint(
    checkpoint_path: Path,
):
    """
    Load the existing Isolation Forest checkpoint.

    We deliberately support the project's existing loader if it
    exists, because the checkpoint is already known to work with
    the project's isolation_forest.py.

    Falls back to joblib directly.
    """

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Isolation Forest checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    # Preferred: use project's loader if available.
    loader = getattr(
        isolation_forest,
        "load_detector",
        None,
    )

    if callable(loader):

        loaded = loader(
            checkpoint_path
        )

        if isinstance(
            loaded,
            tuple,
        ):

            detector = loaded[0]
            artifact = (
                loaded[1]
                if len(loaded) > 1
                else {}
            )

        else:

            detector = loaded
            artifact = {}

        return detector, artifact

    # Fallback.
    artifact = joblib.load(
        checkpoint_path
    )

    # The project checkpoint normally stores the detector inside
    # an artifact dictionary. Support common layouts.

    if isinstance(
        artifact,
        dict,
    ):

        for key in (
            "detector",
            "model",
            "isolation_forest",
            "iforest",
        ):

            if key in artifact:

                return (
                    artifact[key],
                    artifact,
                )

    # If the object itself exposes the expected methods, use it.
    if hasattr(
        artifact,
        "decision_function",
    ):

        return (
            artifact,
            {},
        )

    raise RuntimeError(
        "Could not identify the Isolation Forest inside "
        f"{checkpoint_path}."
    )


# ================================================================
# MODEL LOADING — TEMP CNN
# ================================================================


def find_cnn_model_class():
    """
    Find the model class exposed by temp_CNN.py.

    The training script created a model capable of accepting:

        [N, 8, 60]

    and producing:

        [N]

    We look for common class names first and then inspect module
    attributes for an nn.Module class.
    """

    preferred_names = [
        "TempCNN",
        "TemporalCNN",
        "TempCNNModel",
        "TemperatureCNN",
        "CNNModel",
    ]

    for name in preferred_names:

        candidate = getattr(
            temp_CNN,
            name,
            None,
        )

        if isinstance(
            candidate,
            type,
        ):

            if issubclass(
                candidate,
                torch.nn.Module,
            ):

                return candidate

    # Generic fallback: find nn.Module subclasses.

    candidates = []

    for name in dir(
        temp_CNN
    ):

        if name.startswith("_"):
            continue

        candidate = getattr(
            temp_CNN,
            name,
        )

        if isinstance(
            candidate,
            type,
        ):

            try:

                if issubclass(
                    candidate,
                    torch.nn.Module,
                ):

                    candidates.append(
                        candidate
                    )

            except TypeError:
                pass

    if len(candidates) == 1:
        return candidates[0]

    names = [
        candidate.__name__
        for candidate in candidates
    ]

    raise RuntimeError(
        "Could not unambiguously find the CNN model class "
        "inside temp_CNN.py.\n"
        f"Candidate nn.Module classes: {names}\n\n"
        "The evaluator intentionally refuses to guess which "
        "architecture should be reconstructed."
    )


def instantiate_cnn(
    model_class,
    checkpoint: Any,
):
    """
    Reconstruct the CNN.

    First attempts to use checkpoint metadata.

    Then tries the standard constructor signatures used by the
    training script.
    """

    # ------------------------------------------------------------
    # If the checkpoint itself contains a complete nn.Module,
    # use it directly.
    # ------------------------------------------------------------

    if isinstance(
        checkpoint,
        torch.nn.Module,
    ):

        return checkpoint

    # ------------------------------------------------------------
    # Check common metadata containers.
    # ------------------------------------------------------------

    config = {}

    if isinstance(
        checkpoint,
        dict,
    ):

        for key in (
            "config",
            "model_config",
            "architecture",
            "model_kwargs",
        ):

            value = checkpoint.get(
                key
            )

            if isinstance(
                value,
                dict,
            ):

                config.update(
                    value
                )

    # ------------------------------------------------------------
    # Try metadata constructor.
    # ------------------------------------------------------------

    if config:

        try:

            return model_class(
                **config
            )

        except TypeError:
            pass

    # ------------------------------------------------------------
    # Try likely constructor forms.
    # ------------------------------------------------------------

    constructor_attempts = [
        {
            "input_channels": 8,
            "num_sensors": 8,
            "window_size": 60,
        },
        {
            "in_channels": 8,
            "window_size": 60,
        },
        {
            "input_channels": 8,
        },
        {
            "num_sensors": 8,
        },
        {},
    ]

    errors = []

    for kwargs in constructor_attempts:

        # Remove mutually redundant parameters.

        cleaned = dict(
            kwargs
        )

        if (
            "input_channels" in cleaned
            and "num_sensors" in cleaned
        ):
            cleaned.pop(
                "num_sensors"
            )

        try:

            return model_class(
                **cleaned
            )

        except TypeError as exc:

            errors.append(
                f"{cleaned}: {exc}"
            )

    raise RuntimeError(
        "Could not instantiate the Temp CNN.\n"
        "Constructor attempts:\n"
        + "\n".join(
            errors
        )
        + "\n\n"
        "This evaluator will not silently construct a different "
        "CNN architecture from the training model."
    )


def extract_state_dict(
    checkpoint: Any,
):
    """
    Extract a state_dict from common checkpoint layouts.
    """

    if isinstance(
        checkpoint,
        dict,
    ):

        for key in (
            "model_state_dict",
            "state_dict",
            "model",
            "weights",
        ):

            value = checkpoint.get(
                key
            )

            if isinstance(
                value,
                dict,
            ):

                # Confirm that this looks like a tensor state dict.

                tensor_values = [
                    value_item
                    for value_item in value.values()
                    if isinstance(
                        value_item,
                        torch.Tensor,
                    )
                ]

                if tensor_values:

                    return value

    if isinstance(
        checkpoint,
        dict,
    ):

        # Some training scripts save the state_dict itself.
        tensor_values = [
            value
            for value in checkpoint.values()
            if isinstance(
                value,
                torch.Tensor,
            )
        ]

        if tensor_values:

            return checkpoint

    raise RuntimeError(
        "Could not locate a PyTorch state_dict in the CNN checkpoint."
    )


def load_cnn_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
):
    """
    Load the Temp CNN checkpoint.

    The checkpoint is expected to be one of:
        - complete nn.Module
        - dictionary containing state_dict

    For a trusted locally-created checkpoint, weights_only=False may
    be required if the checkpoint contains Python objects. We first
    attempt weights_only=True, then provide a controlled fallback.
    """

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"CNN checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    # ------------------------------------------------------------
    # First try safe weights-only loading.
    # ------------------------------------------------------------

    try:

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )

    except Exception as safe_error:

        # Existing temp_CNN.py checkpoints may contain metadata or
        # objects that the restricted loader cannot reconstruct.
        #
        # This fallback should ONLY be used for a checkpoint you
        # created and trust locally.

        try:

            checkpoint = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=False,
            )

        except Exception as unsafe_error:

            raise RuntimeError(
                "Could not load the CNN checkpoint.\n\n"
                "weights_only=True error:\n"
                f"{safe_error}\n\n"
                "weights_only=False error:\n"
                f"{unsafe_error}"
            ) from unsafe_error

    # ------------------------------------------------------------
    # Complete model checkpoint.
    # ------------------------------------------------------------

    if isinstance(
        checkpoint,
        torch.nn.Module,
    ):

        model = checkpoint

        model.to(
            device
        )

        model.eval()

        return model

    # ------------------------------------------------------------
    # Dictionary checkpoint.
    # ------------------------------------------------------------

    model_class = find_cnn_model_class()

    model = instantiate_cnn(
        model_class,
        checkpoint,
    )

    state_dict = extract_state_dict(
        checkpoint
    )

    # ------------------------------------------------------------
    # Strip DataParallel prefix if present.
    # ------------------------------------------------------------

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith(
            "module."
        ):

            key = key[
                len("module.") :
            ]

        cleaned_state_dict[
            key
        ] = value

    # ------------------------------------------------------------
    # Load weights strictly.
    #
    # Strict loading is intentional. If the architecture does not
    # exactly match training, silently continuing would invalidate
    # the evaluation.
    # ------------------------------------------------------------

    try:

        model.load_state_dict(
            cleaned_state_dict,
            strict=True,
        )

    except RuntimeError as exc:

        raise RuntimeError(
            "The CNN architecture reconstructed by "
            "evaluate_fusion.py does not exactly match the "
            "saved checkpoint.\n\n"
            f"PyTorch error:\n{exc}\n\n"
            "Do NOT continue with a partially loaded model."
        ) from exc

    model.to(
        device
    )

    model.eval()

    return model


# ================================================================
# CNN OUTPUT
# ================================================================


def cnn_logits_to_anomaly_score(
    output: torch.Tensor,
) -> np.ndarray:
    """
    Convert the CNN output into a continuous anomaly score.

    Expected model output:

        [N]

    or:

        [N, 1]

    If the output already contains logits, sigmoid converts them
    to [0,1].

    The training output shown by the user was a single scalar per
    window, so this is the intended interface.
    """

    output = torch.as_tensor(
        output
    )

    if output.ndim == 2:

        if output.shape[1] != 1:

            raise ValueError(
                "Expected CNN output shape [N] or [N,1]. "
                f"Received {tuple(output.shape)}."
            )

        output = output[:, 0]

    elif output.ndim != 1:

        raise ValueError(
            "Expected CNN output shape [N] or [N,1]. "
            f"Received {tuple(output.shape)}."
        )

    # The training log showed values described as "Logit" and
    # "CNN Score", therefore the model output is treated as a logit.

    scores = torch.sigmoid(
        output
    )

    return (
        scores.detach()
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )


# ================================================================
# WINDOW EXTRACTION
# ================================================================


def load_csv_for_windows(
    csv_path: Path,
) -> pd.DataFrame:
    """
    Load one SKAB experiment.

    Supports the semicolon-delimited SKAB format.

    The function explicitly checks the expected 11-column structure.
    """

    if not csv_path.exists():

        raise FileNotFoundError(
            f"CSV not found:\n{csv_path}"
        )

    # ------------------------------------------------------------
    # First attempt: SKAB's semicolon format.
    # ------------------------------------------------------------

    df = pd.read_csv(
        csv_path,
        sep=";",
    )

    # ------------------------------------------------------------
    # Defensive fallback for comma-separated data.
    # ------------------------------------------------------------

    if len(df.columns) == 1:

        df = pd.read_csv(
            csv_path,
            sep=",",
        )

    # ------------------------------------------------------------
    # Required columns.
    # ------------------------------------------------------------

    required = [
        "datetime",
        *EXPECTED_SENSORS,
        "anomaly",
        "changepoint",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{csv_path} is missing required columns:\n"
            + "\n".join(
                f"  {column}"
                for column in missing
            )
            + "\n\n"
            f"Columns actually found:\n{list(df.columns)}"
        )

    # ------------------------------------------------------------
    # Convert sensor values to numeric.
    # ------------------------------------------------------------

    for sensor in EXPECTED_SENSORS:

        df[sensor] = pd.to_numeric(
            df[sensor],
            errors="coerce",
        )

    df["anomaly"] = (
        pd.to_numeric(
            df["anomaly"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )

    df["changepoint"] = (
        pd.to_numeric(
            df["changepoint"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )

    # ------------------------------------------------------------
    # Remove rows with invalid sensor values.
    #
    # We refuse to silently replace them with zero because that
    # would create artificial sensor behavior.
    # ------------------------------------------------------------

    invalid_sensor_rows = df[
        EXPECTED_SENSORS
    ].isna().any(
        axis=1
    )

    if invalid_sensor_rows.any():

        count = int(
            invalid_sensor_rows.sum()
        )

        raise ValueError(
            f"{csv_path} contains {count} rows with invalid "
            "sensor values."
        )

    return df


def create_windows_direct(
    df: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int,
    stride: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    """
    Create normalized windows directly.

    Output:

        windows:
            [N, 8, 60]

        labels:
            [N]

    Window label:

        anomaly = 1 if ANY sample in the window is anomalous.

    This matches the usual window-level anomaly interpretation
    required for CNN/IF comparison.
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
        EXPECTED_SENSORS
    ].to_numpy(
        dtype=np.float64
    )

    labels_raw = df[
        "anomaly"
    ].to_numpy(
        dtype=np.int64
    )

    if values.shape[1] != 8:

        raise RuntimeError(
            "Expected exactly 8 sensor columns."
        )

    mean = np.asarray(
        mean,
        dtype=np.float64,
    )

    std = np.asarray(
        std,
        dtype=np.float64,
    )

    if mean.shape != (8,):

        raise ValueError(
            f"Expected normalization mean shape (8,), "
            f"received {mean.shape}."
        )

    if std.shape != (8,):

        raise ValueError(
            f"Expected normalization std shape (8,), "
            f"received {std.shape}."
        )

    safe_std = np.where(
        np.abs(std) < EPSILON,
        1.0,
        std,
    )

    normalized = (
        values - mean
    ) / safe_std

    windows = []
    labels = []

    n_samples = len(
        normalized
    )

    if n_samples < window_size:

        return (
            np.empty(
                (
                    0,
                    8,
                    window_size,
                ),
                dtype=np.float32,
            ),
            np.empty(
                (0,),
                dtype=np.int64,
            ),
        )

    for start in range(
        0,
        n_samples - window_size + 1,
        stride,
    ):

        end = (
            start
            + window_size
        )

        window = normalized[
            start:end
        ]

        # [60,8] -> [8,60]
        window = window.T

        label = int(
            np.any(
                labels_raw[
                    start:end
                ] == 1
            )
        )

        windows.append(
            window.astype(
                np.float32
            )
        )

        labels.append(
            label
        )

    return (
        np.stack(
            windows,
            axis=0,
        ),
        np.asarray(
            labels,
            dtype=np.int64,
        ),
    )


# ================================================================
# IF FEATURE EXTRACTION
# ================================================================


def extract_if_features(
    windows_n8t: np.ndarray,
) -> np.ndarray:
    """
    Convert [N,8,60] windows into the EXACT 32-feature representation
    used by the current IF:

        mean
        std
        min
        max

    for each of 8 sensors.

    Result:

        [N,32]
    """

    windows = np.asarray(
        windows_n8t,
        dtype=np.float64,
    )

    if windows.ndim != 3:

        raise ValueError(
            "Expected windows shape [N,8,60]. "
            f"Received {windows.shape}."
        )

    n, sensors, time = (
        windows.shape
    )

    if sensors != 8:

        raise ValueError(
            f"Expected 8 sensors, received {sensors}."
        )

    if time != 60:

        raise ValueError(
            f"Expected window length 60, received {time}."
        )

    means = np.mean(
        windows,
        axis=2,
    )

    stds = np.std(
        windows,
        axis=2,
    )

    minimums = np.min(
        windows,
        axis=2,
    )

    maximums = np.max(
        windows,
        axis=2,
    )

    features = np.concatenate(
        [
            means,
            stds,
            minimums,
            maximums,
        ],
        axis=1,
    )

    if features.shape != (
        n,
        32,
    ):

        raise RuntimeError(
            "IF feature construction produced an unexpected shape:\n"
            f"Expected {(n, 32)}, received {features.shape}"
        )

    return features


# ================================================================
# IF SCORE
# ================================================================


def get_if_scores(
    detector: Any,
    features: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    """
    Return:

        raw anomaly ranking score
        empirical [0,1] anomaly score

    Raw ranking:

        -decision_function(features)

    so:

        higher = more anomalous
    """

    if not hasattr(
        detector,
        "decision_function",
    ):

        raise AttributeError(
            "Isolation Forest detector does not expose "
            "decision_function()."
        )

    raw_decision = detector.decision_function(
        features
    )

    raw_decision = as_numpy_1d(
        raw_decision,
        "IF decision_function",
    )

    anomaly_ranking = (
        -raw_decision
    )

    # ------------------------------------------------------------
    # If the project's detector provides anomaly_score(), use it.
    # Otherwise normalize the raw ranking.
    # ------------------------------------------------------------

    if hasattr(
        detector,
        "anomaly_score",
    ):

        empirical = detector.anomaly_score(
            features
        )

        empirical = as_numpy_1d(
            empirical,
            "IF empirical anomaly score",
        )

    else:

        empirical = minmax_normalize(
            anomaly_ranking
        )

    return (
        anomaly_ranking,
        empirical,
    )


# ================================================================
# EVALUATE ONE MODEL
# ================================================================


def calculate_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float | int]:
    """
    Calculate ranking and threshold diagnostics.
    """

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )

    scores = as_numpy_1d(
        scores,
        "scores",
    )

    if len(y_true) != len(scores):

        raise ValueError(
            "Labels and scores have different lengths."
        )

    if np.unique(
        y_true
    ).size != 2:

        raise ValueError(
            "ROC-AUC/AP require both normal and anomaly labels."
        )

    roc_auc = roc_auc_score(
        y_true,
        scores,
    )

    ap = average_precision_score(
        y_true,
        scores,
    )

    best = best_f1_from_scores(
        y_true,
        scores,
    )

    return {
        "roc_auc": float(
            roc_auc
        ),
        "average_precision": float(
            ap
        ),
        "best_f1": float(
            best["f1"]
        ),
        "best_precision": float(
            best["precision"]
        ),
        "best_recall": float(
            best["recall"]
        ),
        "threshold": float(
            best["threshold"]
        ),
        "tp": int(
            best["tp"]
        ),
        "fp": int(
            best["fp"]
        ),
        "fn": int(
            best["fn"]
        ),
        "tn": int(
            best["tn"]
        ),
    }


# ================================================================
# EVALUATE ONE EXPERIMENT
# ================================================================


def evaluate_experiment(
    csv_path: Path,
    cnn: torch.nn.Module,
    if_detector: Any,
    if_mean: np.ndarray,
    if_std: np.ndarray,
    window_size: int,
    stride: int,
    device: torch.device,
    cnn_weight: float,
    if_weight: float,
    max_windows: int | None = None,
) -> dict[str, Any]:
    """
    Evaluate CNN, IF and 50/50-style weighted fusion on one
    validation experiment.
    """

    df = load_csv_for_windows(
        csv_path
    )

    windows, labels = create_windows_direct(
        df=df,
        mean=if_mean,
        std=if_std,
        window_size=window_size,
        stride=stride,
    )
    if max_windows is not None and len(windows) > max_windows:
        # Select evenly spaced windows across the entire experiment
        indices = np.linspace(
            0, len(windows) - 1, num=max_windows, dtype=int
        )
        windows = windows[indices]
        labels = labels[indices]

    # ------------------------------------------------------------
    # CNN inference
    # ------------------------------------------------------------

    cnn_scores_parts = []

    batch_size = 256

    cnn.eval()

    with torch.no_grad():

        for start in range(
            0,
            len(windows),
            batch_size,
        ):

            batch = windows[
                start:
                start + batch_size
            ]

            tensor = torch.from_numpy(
                batch
            ).to(
                device=device,
                dtype=torch.float32,
            )

            output = cnn(
                tensor
            )

            batch_scores = (
                cnn_logits_to_anomaly_score(
                    output
                )
            )

            if len(batch_scores) != len(
                batch
            ):

                raise RuntimeError(
                    "CNN returned an unexpected number of scores:\n"
                    f"Input batch: {batch.shape}\n"
                    f"Output: {batch_scores.shape}"
                )

            cnn_scores_parts.append(
                batch_scores
            )

    cnn_scores = np.concatenate(
        cnn_scores_parts
    )

    # ------------------------------------------------------------
    # IF inference
    # ------------------------------------------------------------

    if_features = extract_if_features(
        windows
    )

    if_raw_scores, if_empirical_scores = (
        get_if_scores(
            if_detector,
            if_features,
        )
    )

    # ------------------------------------------------------------
    # Verify alignment
    # ------------------------------------------------------------

    n = len(labels)

    if len(cnn_scores) != n:
        raise RuntimeError(
            "CNN score count does not match window count."
        )

    if len(if_raw_scores) != n:
        raise RuntimeError(
            "IF score count does not match window count."
        )

    if len(if_empirical_scores) != n:
        raise RuntimeError(
            "IF empirical score count does not match window count."
        )

    # ------------------------------------------------------------
    # Normalize each continuous detector signal for fusion.
    #
    # This is deliberately per-experiment diagnostic normalization.
    #
    # It is NOT a calibrated probability conversion.
    # ------------------------------------------------------------

    cnn_fusion_score = minmax_normalize(
        cnn_scores
    )

    if_fusion_score = minmax_normalize(
        if_raw_scores
    )

    fused_scores = (
        cnn_weight
        * cnn_fusion_score
        +
        if_weight
        * if_fusion_score
    )

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    if np.unique(labels).size == 2:
        cnn_metrics = calculate_metrics(labels, cnn_scores)
        if_metrics = calculate_metrics(labels, if_raw_scores)
        fusion_metrics = calculate_metrics(labels, fused_scores)
    else:
        raise ValueError(
            f"{csv_path}: selected windows contain only one class "
            f"(labels={np.unique(labels).tolist()}). "
            "Increase --max-windows to include both normal and "
            "anomalous windows."
        )

    # ------------------------------------------------------------
    # Score means
    # ------------------------------------------------------------

    normal_mask = (
        labels == 0
    )

    anomaly_mask = (
        labels == 1
    )

    result = {
        "experiment": str(
            csv_path
        ),
        "windows": int(
            n
        ),
        "normal_windows": int(
            np.sum(
                normal_mask
            )
        ),
        "anomaly_windows": int(
            np.sum(
                anomaly_mask
            )
        ),

        # CNN
        "cnn_roc_auc": cnn_metrics[
            "roc_auc"
        ],
        "cnn_ap": cnn_metrics[
            "average_precision"
        ],
        "cnn_best_f1": cnn_metrics[
            "best_f1"
        ],
        "cnn_precision": cnn_metrics[
            "best_precision"
        ],
        "cnn_recall": cnn_metrics[
            "best_recall"
        ],
        "cnn_threshold": cnn_metrics[
            "threshold"
        ],

        # IF
        "if_roc_auc": if_metrics[
            "roc_auc"
        ],
        "if_ap": if_metrics[
            "average_precision"
        ],
        "if_best_f1": if_metrics[
            "best_f1"
        ],
        "if_precision": if_metrics[
            "best_precision"
        ],
        "if_recall": if_metrics[
            "best_recall"
        ],
        "if_threshold": if_metrics[
            "threshold"
        ],

        # Fusion
        "fusion_roc_auc": fusion_metrics[
            "roc_auc"
        ],
        "fusion_ap": fusion_metrics[
            "average_precision"
        ],
        "fusion_best_f1": fusion_metrics[
            "best_f1"
        ],
        "fusion_precision": fusion_metrics[
            "best_precision"
        ],
        "fusion_recall": fusion_metrics[
            "best_recall"
        ],
        "fusion_threshold": fusion_metrics[
            "threshold"
        ],

        # Diagnostics
        "cnn_normal_mean": float(
            np.mean(
                cnn_scores[
                    normal_mask
                ]
            )
        ),
        "cnn_anomaly_mean": float(
            np.mean(
                cnn_scores[
                    anomaly_mask
                ]
            )
        ),

        "if_normal_mean": float(
            np.mean(
                if_empirical_scores[
                    normal_mask
                ]
            )
        ),
        "if_anomaly_mean": float(
            np.mean(
                if_empirical_scores[
                    anomaly_mask
                ]
            )
        ),

        "fusion_normal_mean": float(
            np.mean(
                fused_scores[
                    normal_mask
                ]
            )
        ),
        "fusion_anomaly_mean": float(
            np.mean(
                fused_scores[
                    anomaly_mask
                ]
            )
        ),
    }

    # ------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------

    for key, value in result.items():

        if isinstance(
            value,
            (float, np.floating),
        ):

            if not np.isfinite(
                value
            ):

                raise RuntimeError(
                    f"Non-finite metric '{key}' "
                    f"for {csv_path}."
                )

    return result


# ================================================================
# PRINT RESULTS
# ================================================================


def short_experiment_name(
    path_string: str,
) -> str:
    """
    Display SKAB-relative experiment names.
    """

    normalized = path_string.replace(
        "\\",
        "/",
    )

    marker = "/data/SKAB/"

    if marker in normalized:

        return normalized.split(
            marker,
            1,
        )[1]

    return Path(
        normalized
    ).name


def print_main_table(
    results: list[dict[str, Any]],
) -> None:

    print()
    print(
        "=" * 140
    )
    print(
        "CNN vs ISOLATION FOREST vs FUSION"
    )
    print(
        "=" * 140
    )

    print(
        f"{'Experiment':<20}"
        f"{'Windows':>9}"
        f"{'Anom':>7}"
        f"{'CNN AUC':>10}"
        f"{'IF AUC':>10}"
        f"{'Fusion AUC':>12}"
        f"{'CNN AP':>10}"
        f"{'IF AP':>10}"
        f"{'Fusion AP':>12}"
    )

    print(
        "-" * 140
    )

    for result in results:

        name = short_experiment_name(
            result["experiment"]
        )

        print(
            f"{name:<20}"
            f"{result['windows']:>9d}"
            f"{result['anomaly_windows']:>7d}"
            f"{result['cnn_roc_auc']:>10.4f}"
            f"{result['if_roc_auc']:>10.4f}"
            f"{result['fusion_roc_auc']:>12.4f}"
            f"{result['cnn_ap']:>10.4f}"
            f"{result['if_ap']:>10.4f}"
            f"{result['fusion_ap']:>12.4f}"
        )


def print_f1_table(
    results: list[dict[str, Any]],
) -> None:

    print()
    print(
        "=" * 140
    )
    print(
        "BEST-F1 DIAGNOSTIC COMPARISON"
    )
    print(
        "=" * 140
    )

    print(
        f"{'Experiment':<20}"
        f"{'CNN F1':>10}"
        f"{'CNN P':>10}"
        f"{'CNN R':>10}"
        f"{'IF F1':>10}"
        f"{'IF P':>10}"
        f"{'IF R':>10}"
        f"{'Fusion F1':>12}"
        f"{'Fusion P':>10}"
        f"{'Fusion R':>10}"
    )

    print(
        "-" * 140
    )

    for result in results:

        name = short_experiment_name(
            result["experiment"]
        )

        print(
            f"{name:<20}"
            f"{result['cnn_best_f1']:>10.4f}"
            f"{result['cnn_precision']:>10.4f}"
            f"{result['cnn_recall']:>10.4f}"
            f"{result['if_best_f1']:>10.4f}"
            f"{result['if_precision']:>10.4f}"
            f"{result['if_recall']:>10.4f}"
            f"{result['fusion_best_f1']:>12.4f}"
            f"{result['fusion_precision']:>10.4f}"
            f"{result['fusion_recall']:>10.4f}"
        )


# ================================================================
# MACRO
# ================================================================


def macro_average(
    results: list[dict[str, Any]],
    prefix: str,
) -> float:
    """
    Unweighted mean over experiments.
    """

    values = np.asarray(
        [
            result[prefix]
            for result in results
        ],
        dtype=np.float64,
    )

    return float(
        np.mean(
            values
        )
    )


def print_macro(
    results: list[dict[str, Any]],
) -> None:

    metrics = [
        (
            "ROC-AUC",
            "roc_auc",
        ),
        (
            "Average Precision",
            "ap",
        ),
        (
            "Best F1",
            "best_f1",
        ),
        (
            "Precision",
            "precision",
        ),
        (
            "Recall",
            "recall",
        ),
    ]

    print()
    print(
        "=" * 100
    )
    print(
        "MACRO-AVERAGE ACROSS 7 VALIDATION EXPERIMENTS"
    )
    print(
        "=" * 100
    )

    print(
        f"{'Metric':<24}"
        f"{'CNN':>14}"
        f"{'IF':>14}"
        f"{'Fusion':>14}"
    )

    print(
        "-" * 100
    )

    for label, suffix in metrics:

        cnn = macro_average(
            results,
            f"cnn_{suffix}",
        )

        if_value = macro_average(
            results,
            f"if_{suffix}",
        )

        fusion = macro_average(
            results,
            f"fusion_{suffix}",
        )

        print(
            f"{label:<24}"
            f"{cnn:>14.4f}"
            f"{if_value:>14.4f}"
            f"{fusion:>14.4f}"
        )


# ================================================================
# IMPROVEMENT SUMMARY
# ================================================================


def print_improvement_summary(
    results: list[dict[str, Any]],
) -> None:

    cnn_auc = macro_average(
        results,
        "cnn_roc_auc",
    )

    if_auc = macro_average(
        results,
        "if_roc_auc",
    )

    fusion_auc = macro_average(
        results,
        "fusion_roc_auc",
    )

    cnn_ap = macro_average(
        results,
        "cnn_ap",
    )

    if_ap = macro_average(
        results,
        "if_ap",
    )

    fusion_ap = macro_average(
        results,
        "fusion_ap",
    )

    print()
    print(
        "=" * 100
    )
    print(
        "FUSION DELTA"
    )
    print(
        "=" * 100
    )

    print(
        f"Fusion ROC-AUC - CNN: "
        f"{fusion_auc - cnn_auc:+.4f}"
    )

    print(
        f"Fusion ROC-AUC - IF : "
        f"{fusion_auc - if_auc:+.4f}"
    )

    print(
        f"Fusion AP - CNN     : "
        f"{fusion_ap - cnn_ap:+.4f}"
    )

    print(
        f"Fusion AP - IF      : "
        f"{fusion_ap - if_ap:+.4f}"
    )

    print()

    if fusion_auc > max(
        cnn_auc,
        if_auc,
    ):

        print(
            "RESULT: Fusion has the highest macro ROC-AUC."
        )

    elif fusion_auc > min(
        cnn_auc,
        if_auc,
    ):

        print(
            "RESULT: Fusion is between the two individual detectors."
        )

    else:

        print(
            "RESULT: Fusion does not improve over either "
            "individual detector."
        )

    print()

    print(
        "IMPORTANT: This is a 50/50 diagnostic fusion."
    )

    print(
        "The fusion weights have NOT been tuned."
    )

    print(
        "The per-experiment score normalization is also "
        "diagnostic, not deployment calibration."
    )


# ================================================================
# SAVE RESULTS
# ================================================================


def save_results(
    results: list[dict[str, Any]],
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe = pd.DataFrame(
        results
    )

    dataframe.to_csv(
        output_path,
        index=False,
    )

    print()
    print(
        f"Detailed results saved to:\n"
        f"{output_path}"
    )


# ================================================================
# MAIN
# ================================================================


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Temp CNN, Isolation Forest and their "
            "continuous-score fusion."
        )
    )

    parser.add_argument(
        "--cnn-checkpoint",
        type=Path,
        default=DEFAULT_CNN_CHECKPOINT,
    )

    parser.add_argument(
        "--if-checkpoint",
        type=Path,
        default=DEFAULT_IF_CHECKPOINT,
    )

    parser.add_argument(
        "--device",
        choices=[
            "cpu",
            "cuda",
        ],
        default=DEFAULT_DEVICE,
    )

    parser.add_argument(
        "--cnn-weight",
        type=float,
        default=DEFAULT_CNN_WEIGHT,
    )

    parser.add_argument(
        "--if-weight",
        type=float,
        default=DEFAULT_IF_WEIGHT,
    )

    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help=(
            "Optional smoke-test limit per experiment. "
            "Leave unset for the real evaluation."
        ),
    )

    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Validate weights.
    # ------------------------------------------------------------

    if args.cnn_weight < 0:
        parser.error(
            "--cnn-weight cannot be negative."
        )

    if args.if_weight < 0:
        parser.error(
            "--if-weight cannot be negative."
        )

    weight_sum = (
        args.cnn_weight
        + args.if_weight
    )

    if weight_sum <= 0:
        parser.error(
            "At least one fusion weight must be positive."
        )

    # Normalize weights so the fusion remains on approximately
    # the same [0,1] scale even if the user passes 2 and 1.
    cnn_weight = (
        args.cnn_weight
        / weight_sum
    )

    if_weight = (
        args.if_weight
        / weight_sum
    )

    if (
        args.max_windows is not None
        and args.max_windows <= 0
    ):

        parser.error(
            "--max-windows must be positive."
        )

    # ------------------------------------------------------------
    # Device.
    # ------------------------------------------------------------

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA was requested but is not available."
        )

    device = torch.device(
        args.device
    )

    # ------------------------------------------------------------
    # Header.
    # ------------------------------------------------------------

    print(
        "=" * 100
    )

    print(
        "CNN + ISOLATION FOREST FUSION EVALUATION"
    )

    print(
        "=" * 100
    )

    print(
        f"CNN checkpoint : {args.cnn_checkpoint}"
    )

    print(
        f"IF checkpoint  : {args.if_checkpoint}"
    )

    print(
        f"Device         : {device}"
    )

    print(
        f"CNN weight     : {cnn_weight:.4f}"
    )

    print(
        f"IF weight      : {if_weight:.4f}"
    )

    # ------------------------------------------------------------
    # Load IF.
    # ------------------------------------------------------------

    print()
    print(
        "Loading Isolation Forest..."
    )

    if_detector, if_artifact = (
        load_if_checkpoint(
            args.if_checkpoint
        )
    )

    # ------------------------------------------------------------
    # Obtain normalization statistics.
    #
    # The IF checkpoint produced by your existing training script
    # contains these statistics. We prefer them to avoid changing
    # preprocessing.
    # ------------------------------------------------------------

    if hasattr(
        if_detector,
        "mean",
    ):

        if_mean = np.asarray(
            if_detector.mean,
            dtype=np.float64,
        )

    else:

        if_mean = None

    if hasattr(
        if_detector,
        "std",
    ):

        if_std = np.asarray(
            if_detector.std,
            dtype=np.float64,
        )

    else:

        if_std = None

    if (
        if_mean is None
        or if_std is None
    ):

        # Try common artifact layouts.

        candidates = []

        if isinstance(
            if_artifact,
            dict,
        ):

            candidates.extend(
                [
                    if_artifact,
                    if_artifact.get(
                        "normalization",
                        {},
                    ),
                    if_artifact.get(
                        "preprocessing",
                        {},
                    ),
                ]
            )

        found = False

        for candidate in candidates:

            if not isinstance(
                candidate,
                dict,
            ):
                continue

            candidate_mean = candidate.get(
                "mean"
            )

            candidate_std = candidate.get(
                "std"
            )

            if (
                candidate_mean is not None
                and candidate_std is not None
            ):

                if_mean = np.asarray(
                    candidate_mean,
                    dtype=np.float64,
                )

                if_std = np.asarray(
                    candidate_std,
                    dtype=np.float64,
                )

                found = True
                break

        if not found:

            raise RuntimeError(
                "Could not obtain the IF normalization mean/std "
                "from the saved checkpoint."
            )

    if_mean = np.asarray(
        if_mean,
        dtype=np.float64,
    )

    if_std = np.asarray(
        if_std,
        dtype=np.float64,
    )

    if if_mean.shape != (8,):

        raise RuntimeError(
            f"IF normalization mean must have shape (8,), "
            f"received {if_mean.shape}."
        )

    if if_std.shape != (8,):

        raise RuntimeError(
            f"IF normalization std must have shape (8,), "
            f"received {if_std.shape}."
        )

    # ------------------------------------------------------------
    # Determine window size and stride from detector.
    # ------------------------------------------------------------

    window_size = int(
        getattr(
            if_detector,
            "window_size",
            60,
        )
    )

    stride = int(
        getattr(
            if_detector,
            "stride",
            1,
        )
    )

    if window_size != 60:

        raise RuntimeError(
            "This fusion evaluator expects the trained 60-sample "
            f"window, but the IF checkpoint reports {window_size}."
        )

    # ------------------------------------------------------------
    # Load CNN.
    # ------------------------------------------------------------

    print(
        "Loading Temp CNN..."
    )

    cnn = load_cnn_checkpoint(
        checkpoint_path=args.cnn_checkpoint,
        device=device,
    )

    # ------------------------------------------------------------
    # CNN smoke test.
    # ------------------------------------------------------------

    smoke_input = torch.zeros(
        (
            2,
            8,
            60,
        ),
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():

        smoke_output = cnn(
            smoke_input
        )

    smoke_scores = cnn_logits_to_anomaly_score(
        smoke_output
    )

    if smoke_scores.shape != (
        2,
    ):

        raise RuntimeError(
            "CNN smoke test failed.\n"
            f"Expected output shape (2,), "
            f"received {smoke_scores.shape}"
        )

    print(
        "CNN smoke test: PASS"
    )

    print(
        f"  Input : (2, 8, 60)"
    )

    print(
        f"  Output: {tuple(smoke_scores.shape)}"
    )

    # ------------------------------------------------------------
    # Validation experiments.
    #
    # These are the exact seven validation experiments from the
    # current IF/CNN training split.
    # ------------------------------------------------------------

    validation_experiments = [
        Path(
            "data/SKAB/other/12.csv"
        ),
        Path(
            "data/SKAB/other/15.csv"
        ),
        Path(
            "data/SKAB/other/18.csv"
        ),
        Path(
            "data/SKAB/valve1/11.csv"
        ),
        Path(
            "data/SKAB/valve1/3.csv"
        ),
        Path(
            "data/SKAB/valve2/0.csv"
        ),
        Path(
            "data/SKAB/valve2/3.csv"
        ),
    ]

    missing = [
        path
        for path in validation_experiments
        if not path.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "The following validation experiments are missing:\n"
            + "\n".join(
                str(path)
                for path in missing
            )
        )

    print()
    print(
        f"Validation experiments: "
        f"{len(validation_experiments)}"
    )

    print(
        f"Window size          : "
        f"{window_size}"
    )

    print(
        f"Stride               : "
        f"{stride}"
    )

    print(
        "IF features          : 32"
    )

    print(
        "Fusion               : continuous CNN + continuous IF"
    )

    print(
        "CNN threshold        : NOT USED"
    )

    # ------------------------------------------------------------
    # Evaluate.
    # ------------------------------------------------------------

    results = []

    print()
    print(
        "=" * 100
    )

    print(
        "EVALUATION"
    )

    print(
        "=" * 100
    )

    for index, csv_path in enumerate(
        validation_experiments,
        start=1,
    ):

        print(
            f"[{index}/"
            f"{len(validation_experiments)}] "
            f"{csv_path}"
        )

        result = evaluate_experiment(
            csv_path=csv_path,
            cnn=cnn,
            if_detector=if_detector,
            if_mean=if_mean,
            if_std=if_std,
            window_size=window_size,
            stride=stride,
            device=device,
            cnn_weight=cnn_weight,
            if_weight=if_weight,
            max_windows=args.max_windows,
        )

        if (
            args.max_windows is not None
            and result["windows"]
            > args.max_windows
        ):

            raise RuntimeError(
                "Internal error: max-windows was not applied "
                "before evaluation."
            )

        results.append(
            result
        )

    # ------------------------------------------------------------
    # Tables.
    # ------------------------------------------------------------

    print_main_table(
        results
    )

    print_f1_table(
        results
    )

    print_macro(
        results
    )

    print_improvement_summary(
        results
    )

    # ------------------------------------------------------------
    # Save CSV.
    # ------------------------------------------------------------

    if args.output_csv is not None:

        save_results(
            results,
            args.output_csv,
        )

    # ------------------------------------------------------------
    # Completion.
    # ------------------------------------------------------------

    print()
    print(
        "=" * 100
    )

    print(
        "FUSION EVALUATION COMPLETE"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()