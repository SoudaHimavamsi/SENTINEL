"""
temp_CNN.py

Supervised Temporal CNN for SKAB anomaly detection.

PURPOSE
-------
The CNN receives one temporal snapshot containing:

    8 sensors x 60 time samples

and produces:

    1 raw anomaly logit

The sigmoid of that logit is exposed as the CNN anomaly score:

    CNN anomaly score in [0, 1]

Higher score = stronger evidence that the temporal snapshot is anomalous.

IMPORTANT
---------
The CNN is a WINDOW-LEVEL detector.

A 60-sample window is labelled anomalous if ANY sample inside
that window has anomaly == 1.

The CNN does NOT identify the exact anomalous timestamp.

PIPELINE CONTRACT
-----------------
Input:

    [batch, 8, 60]

Output:

    [batch]

The model returns RAW LOGITS.

Inference converts:

    probability = sigmoid(logit)

This keeps the model compatible with preprocess.py / ModelRouter.

TRAINING
--------
- Uses labeled SKAB experiments.
- Splits by EXPERIMENT, never by window.
- Calculates normalization statistics using training experiments only.
- Uses all 8 sensors.
- Uses rolling temporal windows.
- Uses BCEWithLogitsLoss.
- Does NOT use pos_weight because the window dataset is not severely
  imbalanced and the goal is to retain a more interpretable score.
- Selects the best checkpoint using validation F1.
- Separately searches for the best validation decision threshold.
- Saves normalization statistics and the selected threshold in the
  checkpoint.

INFERENCE
---------
For each window the model reports:

    Logit
    CNN score
    CNN decision
    Ground truth

The CNN score is the signal that should later be passed to the
fusion stage alongside the normalized Isolation Forest score.

This file is intentionally self-contained and does not require
preprocess.py for training or inference.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data_stream import SENSOR_COLUMNS


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_WINDOW_SIZE = 60
DEFAULT_STRIDE = 1

DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 40
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4

DEFAULT_TRAIN_RATIO = 0.80
DEFAULT_SEED = 42

DEFAULT_DROPOUT = 0.20

DEFAULT_THRESHOLD = 0.50

EPSILON = 1e-8


# ============================================================
# REPRODUCIBILITY
# ============================================================


def set_seed(seed: int) -> None:
    """
    Make training as reproducible as practical.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET DISCOVERY
# ============================================================


def find_labeled_experiments(
    dataset_root: Path,
) -> list[Path]:
    """
    Find all labeled SKAB experiment CSV files.

    The anomaly-free directory is excluded because its CSV does
    not contain anomaly/changepoint labels.
    """

    dataset_root = Path(dataset_root)

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset root does not exist:\n{dataset_root}"
        )

    csv_files = sorted(
        dataset_root.rglob("*.csv"),
        key=lambda path: path.as_posix(),
    )

    labeled_files: list[Path] = []

    for path in csv_files:

        if "anomaly-free" in path.parts:
            continue

        labeled_files.append(path)

    if not labeled_files:
        raise FileNotFoundError(
            "No labeled SKAB experiments found under:\n"
            f"{dataset_root}"
        )

    return labeled_files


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
    # Sensor values
    # --------------------------------------------------------

    for column in SENSOR_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    for column in [
        "anomaly",
        "changepoint",
    ]:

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

    invalid_anomaly = ~df["anomaly"].isin([0, 1])

    if invalid_anomaly.any():
        raise ValueError(
            f"Invalid anomaly labels found in:\n{csv_path}"
        )

    invalid_cp = ~df["changepoint"].isin([0, 1])

    if invalid_cp.any():
        raise ValueError(
            f"Invalid changepoint labels found in:\n{csv_path}"
        )

    return df


# ============================================================
# NORMALIZATION
# ============================================================


def calculate_training_statistics(
    csv_files: Iterable[Path],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate per-sensor mean and standard deviation using
    TRAINING experiments only.

    No validation experiment contributes to these statistics.
    """

    sensor_count = len(SENSOR_COLUMNS)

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

        df = load_experiment(csv_path)

        values = df[
            SENSOR_COLUMNS
        ].to_numpy(
            dtype=np.float64,
        )

        total += values.sum(axis=0)

        total_squared += (
            np.square(values)
            .sum(axis=0)
        )

        count += len(values)

    if count == 0:
        raise RuntimeError(
            "Training experiments contain no sensor samples."
        )

    mean = total / count

    variance = (
        total_squared / count
        - np.square(mean)
    )

    variance = np.maximum(
        variance,
        0.0,
    )

    std = np.sqrt(variance)

    std = np.maximum(
        std,
        EPSILON,
    )

    return mean, std


# ============================================================
# WINDOW EXTRACTION
# ============================================================


def create_windows(
    df: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert one experiment into normalized temporal windows.

    Input:
        dataframe

    Output:
        X:
            [num_windows, 8, window_size]

        y:
            [num_windows]

    Window label:

        1 if ANY anomaly label inside the window is 1.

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
        dtype=np.float32,
    )

    labels = df[
        "anomaly"
    ].to_numpy(
        dtype=np.int64,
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
                dtype=np.float32,
            ),
        )

    # --------------------------------------------------------
    # Normalize using training statistics
    # --------------------------------------------------------

    normalized = (
        values.astype(np.float64)
        - mean
    ) / std

    normalized = normalized.astype(
        np.float32
    )

    windows: list[np.ndarray] = []
    window_labels: list[float] = []

    for start in range(
        0,
        len(normalized) - window_size + 1,
        stride,
    ):

        end = start + window_size

        window = normalized[
            start:end
        ]

        label_window = labels[
            start:end
        ]

        # Window-level anomaly label.
        window_label = int(
            np.any(
                label_window == 1
            )
        )

        # [time, sensors]
        #
        # -> [sensors, time]
        window = window.T

        windows.append(window)

        window_labels.append(
            float(window_label)
        )

    X = np.stack(
        windows
    ).astype(
        np.float32,
        copy=False,
    )

    y = np.asarray(
        window_labels,
        dtype=np.float32,
    )

    return X, y


# ============================================================
# DATASET
# ============================================================


class WindowDataset(Dataset):
    """
    Dataset containing normalized temporal windows.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> None:

        if X.ndim != 3:
            raise ValueError(
                "X must have shape "
                "[samples, channels, time]. "
                f"Received {X.shape}"
            )

        if y.ndim != 1:
            raise ValueError(
                "y must have shape "
                f"[samples]. Received {y.shape}"
            )

        if len(X) != len(y):
            raise ValueError(
                "X and y contain different "
                "numbers of samples."
            )

        self.X = torch.from_numpy(X)

        self.y = torch.from_numpy(y)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        return (
            self.X[index],
            self.y[index],
        )


# ============================================================
# TEMPORAL CNN
# ============================================================


class TempCNN(nn.Module):
    """
    Temporal convolutional binary classifier.

    Input:
        [B, 8, T]

    Output:
        [B]

    Output values are RAW LOGITS.

    Apply sigmoid during inference to obtain the CNN anomaly
    score in [0, 1].
    """

    def __init__(
        self,
        input_channels: int = 8,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:

        super().__init__()

        if input_channels <= 0:
            raise ValueError(
                "input_channels must be positive."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropout must be in [0, 1)."
            )

        self.input_channels = input_channels

        # ----------------------------------------------------
        # Temporal feature extractor
        # ----------------------------------------------------

        self.features = nn.Sequential(

            # Input:
            # [B, 8, T]

            nn.Conv1d(
                in_channels=input_channels,
                out_channels=32,
                kernel_size=5,
                padding=2,
                bias=False,
            ),

            nn.BatchNorm1d(32),

            nn.ReLU(inplace=True),

            nn.MaxPool1d(
                kernel_size=2,
            ),

            # [B, 32, T/2]

            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2,
                bias=False,
            ),

            nn.BatchNorm1d(64),

            nn.ReLU(inplace=True),

            nn.MaxPool1d(
                kernel_size=2,
            ),

            # [B, 64, T/4]

            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm1d(128),

            nn.ReLU(inplace=True),

            # [B, 128, T/4]
            #
            # -> [B, 128, 1]

            nn.AdaptiveAvgPool1d(1),
        )

        # ----------------------------------------------------
        # Classification head
        # ----------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Flatten(),

            # [B, 128]

            nn.Linear(
                128,
                64,
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(
                p=dropout,
            ),

            # One binary classification logit.

            nn.Linear(
                64,
                1,
            ),
        )

        self._initialize_weights()

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def _initialize_weights(self) -> None:

        for module in self.modules():

            if isinstance(
                module,
                nn.Conv1d,
            ):

                nn.init.kaiming_normal_(
                    module.weight,
                    nonlinearity="relu",
                )

            elif isinstance(
                module,
                nn.Linear,
            ):

                nn.init.kaiming_normal_(
                    module.weight,
                    nonlinearity="relu",
                )

                if module.bias is not None:

                    nn.init.zeros_(
                        module.bias
                    )

            elif isinstance(
                module,
                nn.BatchNorm1d,
            ):

                nn.init.ones_(
                    module.weight
                )

                nn.init.zeros_(
                    module.bias
                )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.

        Input:
            [B, 8, T]

        Output:
            [B]

        Returns RAW LOGITS.
        """

        if x.ndim != 3:
            raise ValueError(
                "TempCNN input must have shape "
                "[batch, channels, time]. "
                f"Received {tuple(x.shape)}"
            )

        if x.shape[1] != self.input_channels:
            raise ValueError(
                "Incorrect number of input channels. "
                f"Expected {self.input_channels}, "
                f"received {x.shape[1]}."
            )

        x = self.features(x)

        x = self.classifier(x)

        # [B, 1] -> [B]

        return x.squeeze(-1)


# ============================================================
# METRICS
# ============================================================


def calculate_metrics(
    scores: torch.Tensor,
    targets: torch.Tensor,
    threshold: float,
) -> dict[str, float]:
    """
    Calculate binary classification metrics.

    scores:
        CNN anomaly scores in [0, 1]
    """

    predictions = (
        scores >= threshold
    ).long()

    targets = targets.long()

    tp = int(
        (
            (predictions == 1)
            & (targets == 1)
        )
        .sum()
        .item()
    )

    tn = int(
        (
            (predictions == 0)
            & (targets == 0)
        )
        .sum()
        .item()
    )

    fp = int(
        (
            (predictions == 1)
            & (targets == 0)
        )
        .sum()
        .item()
    )

    fn = int(
        (
            (predictions == 0)
            & (targets == 1)
        )
        .sum()
        .item()
    )

    precision_denominator = tp + fp

    recall_denominator = tp + fn

    precision = (
        tp / precision_denominator
        if precision_denominator > 0
        else 0.0
    )

    recall = (
        tp / recall_denominator
        if recall_denominator > 0
        else 0.0
    )

    if precision + recall > 0:

        f1 = (
            2.0
            * precision
            * recall
            / (precision + recall)
        )

    else:

        f1 = 0.0

    total = (
        tp
        + tn
        + fp
        + fn
    )

    accuracy = (
        (tp + tn) / total
        if total > 0
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def find_best_threshold(
    scores: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[float, dict[str, float]]:
    """
    Find the threshold that maximizes validation F1.

    The threshold is selected ONLY from validation data.

    The score itself remains continuous and is NOT replaced by
    this threshold.
    """

    best_threshold = DEFAULT_THRESHOLD

    best_metrics = calculate_metrics(
        scores,
        targets,
        best_threshold,
    )

    # Search a useful range.

    thresholds = np.linspace(
        0.05,
        0.95,
        181,
    )

    for threshold in thresholds:

        metrics = calculate_metrics(
            scores,
            targets,
            float(threshold),
        )

        if metrics["f1"] > best_metrics["f1"]:

            best_metrics = metrics

            best_threshold = float(
                threshold
            )

    return (
        best_threshold,
        best_metrics,
    )


# ============================================================
# TRAINING EPOCH
# ============================================================


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float]]:

    model.train()

    total_loss = 0.0
    total_samples = 0

    all_scores: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for X, y in loader:

        X = X.to(
            device,
            dtype=torch.float32,
        )

        y = y.to(
            device,
            dtype=torch.float32,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(X)

        loss = criterion(
            logits,
            y,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        batch_size = X.shape[0]

        total_loss += (
            loss.item()
            * batch_size
        )

        total_samples += batch_size

        scores = torch.sigmoid(
            logits.detach()
        )

        all_scores.append(
            scores.cpu()
        )

        all_targets.append(
            y.detach().cpu()
        )

    if total_samples == 0:
        raise RuntimeError(
            "Training loader produced zero samples."
        )

    average_loss = (
        total_loss
        / total_samples
    )

    scores = torch.cat(
        all_scores
    )

    targets = torch.cat(
        all_targets
    )

    metrics = calculate_metrics(
        scores,
        targets,
        DEFAULT_THRESHOLD,
    )

    return (
        average_loss,
        metrics,
    )


# ============================================================
# VALIDATION
# ============================================================


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[
    float,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Evaluate model and return:

        average loss
        scores
        targets
    """

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_scores: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for X, y in loader:

        X = X.to(
            device,
            dtype=torch.float32,
        )

        y = y.to(
            device,
            dtype=torch.float32,
        )

        logits = model(X)

        loss = criterion(
            logits,
            y,
        )

        batch_size = X.shape[0]

        total_loss += (
            loss.item()
            * batch_size
        )

        total_samples += batch_size

        scores = torch.sigmoid(
            logits
        )

        all_scores.append(
            scores.cpu()
        )

        all_targets.append(
            y.cpu()
        )

    if total_samples == 0:
        raise RuntimeError(
            "Validation loader produced zero samples."
        )

    average_loss = (
        total_loss
        / total_samples
    )

    return (
        average_loss,
        torch.cat(all_scores),
        torch.cat(all_targets),
    )


# ============================================================
# EXPERIMENT SPLIT
# ============================================================


def split_experiments(
    csv_files: list[Path],
    train_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    """
    Split experiments, NOT windows.

    This prevents leakage caused by overlapping windows from
    the same experiment appearing in both train and validation.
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
# DATASET BUILDING
# ============================================================


def build_dataset(
    csv_files: list[Path],
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build windows independently for every experiment.
    """

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    for csv_path in csv_files:

        df = load_experiment(
            csv_path
        )

        X, y = create_windows(
            df=df,
            mean=mean,
            std=std,
            window_size=window_size,
            stride=stride,
        )

        if len(X) == 0:

            print(
                "Warning: skipping experiment "
                f"with fewer than {window_size} "
                f"samples: {csv_path}"
            )

            continue

        X_parts.append(X)

        y_parts.append(y)

    if not X_parts:
        raise RuntimeError(
            "No windows were generated."
        )

    X_all = np.concatenate(
        X_parts,
        axis=0,
    )

    y_all = np.concatenate(
        y_parts,
        axis=0,
    )

    return (
        X_all,
        y_all,
    )


# ============================================================
# CHECKPOINT
# ============================================================


def save_checkpoint(
    path: Path,
    model: TempCNN,
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int,
    stride: int,
    epoch: int,
    best_val_f1: float,
    decision_threshold: float,
    train_files: list[Path],
    validation_files: list[Path],
    training_history: list[dict] | None = None,
) -> None:
    """
    Save model and everything required to reproduce inference.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),

        "model_name": "TempCNN",

        "model_config": {
            "input_channels": len(
                SENSOR_COLUMNS
            ),
            "dropout": DEFAULT_DROPOUT,
        },

        "sensor_columns": list(
            SENSOR_COLUMNS
        ),

        "window_size": int(
            window_size
        ),

        "stride": int(
            stride
        ),

        "normalization": {
            "mean": mean.tolist(),
            "std": std.tolist(),
        },

        "decision_threshold": float(
            decision_threshold
        ),

        "epoch": int(epoch),

        "best_validation_f1": float(
            best_val_f1
        ),

        "train_files": [
            str(path)
            for path in train_files
        ],

        "validation_files": [
            str(path)
            for path in validation_files
        ],
        "training_history": training_history or [],
    }

    torch.save(
        checkpoint,
        path,
    )


# ============================================================
# CHECKPOINT LOADING
# ============================================================


def load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[TempCNN, dict]:
    """
    Load a TempCNN checkpoint safely.

    The checkpoint is expected to contain only tensors and basic
    Python metadata created by this script.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{path}"
        )

    try:

        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=True,
        )

    except TypeError:

        # Compatibility fallback for older PyTorch versions that
        # do not support weights_only.

        checkpoint = torch.load(
            path,
            map_location=device,
        )

    if not isinstance(
        checkpoint,
        dict,
    ):
        raise ValueError(
            "Checkpoint must contain a dictionary."
        )

    required_keys = [
        "model_state_dict",
        "sensor_columns",
        "window_size",
        "normalization",
    ]

    missing = [
        key
        for key in required_keys
        if key not in checkpoint
    ]

    if missing:
        raise ValueError(
            "Checkpoint is missing required fields:\n"
            + "\n".join(missing)
        )

    checkpoint_sensors = tuple(
        checkpoint["sensor_columns"]
    )

    expected_sensors = tuple(
        SENSOR_COLUMNS
    )

    if checkpoint_sensors != expected_sensors:

        raise ValueError(
            "Checkpoint sensor order does not match "
            "the current data_stream.py sensor order.\n\n"
            f"Checkpoint: {checkpoint_sensors}\n"
            f"Current:    {expected_sensors}"
        )

    config = checkpoint.get(
        "model_config",
        {},
    )

    model = TempCNN(
        input_channels=int(
            config.get(
                "input_channels",
                len(SENSOR_COLUMNS),
            )
        ),
        dropout=float(
            config.get(
                "dropout",
                DEFAULT_DROPOUT,
            )
        ),
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)

    model.eval()

    return (
        model,
        checkpoint,
    )


# ============================================================
# SMOKE TEST
# ============================================================


@torch.inference_mode()
def run_model_smoke_test(
    model: TempCNN,
    window_size: int,
    device: torch.device,
) -> None:
    """
    Verify exact model input/output contract.
    """

    model.eval()

    dummy = torch.zeros(
        (
            2,
            len(SENSOR_COLUMNS),
            window_size,
        ),
        dtype=torch.float32,
        device=device,
    )

    output = model(
        dummy
    )

    expected_shape = (
        2,
    )

    if tuple(output.shape) != expected_shape:

        raise RuntimeError(
            "TempCNN output shape is incorrect.\n"
            f"Expected: {expected_shape}\n"
            f"Received: {tuple(output.shape)}"
        )

    scores = torch.sigmoid(
        output
    )

    if not torch.isfinite(
        output
    ).all():

        raise RuntimeError(
            "Model produced non-finite logits."
        )

    if not torch.isfinite(
        scores
    ).all():

        raise RuntimeError(
            "Model produced non-finite scores."
        )

    if (
        (scores < 0).any()
        or (scores > 1).any()
    ):

        raise RuntimeError(
            "Sigmoid scores are outside [0, 1]."
        )

    print(
        "Model smoke test: PASS"
    )

    print(
        f"  Input : {tuple(dummy.shape)}"
    )

    print(
        f"  Output: {tuple(output.shape)}"
    )

    print(
        "  Score : sigmoid(logit) in [0, 1]"
    )


# ============================================================
# TRAINING
# ============================================================


def train_model(
    dataset_root: Path,
    output_path: Path,
    window_size: int,
    stride: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    train_ratio: float,
    seed: int,
    device_name: str,
) -> None:
    """
    Complete training pipeline.
    """

    set_seed(seed)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if device_name == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

    device = torch.device(
        device_name
    )

    print("=" * 70)
    print("TEMP CNN TRAINING")
    print("=" * 70)

    print(
        f"Dataset root : {dataset_root}"
    )

    print(
        f"Device       : {device}"
    )

    print(
        f"Window size  : {window_size}"
    )

    print(
        f"Stride       : {stride}"
    )

    print(
        f"Batch size   : {batch_size}"
    )

    print(
        f"Epochs       : {epochs}"
    )

    print(
        f"Learning rate: {learning_rate}"
    )

    print(
        f"Weight decay : {weight_decay}"
    )

    print(
        "Loss         : BCEWithLogitsLoss"
    )

    print(
        "Class weight : disabled"
    )

    # --------------------------------------------------------
    # Find experiments
    # --------------------------------------------------------

    csv_files = find_labeled_experiments(
        dataset_root
    )

    print()

    print(
        f"Labeled experiments found: "
        f"{len(csv_files)}"
    )

    # --------------------------------------------------------
    # Split by experiment
    # --------------------------------------------------------

    train_files, validation_files = (
        split_experiments(
            csv_files,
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
    # Print split
    # --------------------------------------------------------

    print()

    print(
        "Training experiments:"
    )

    for path in train_files:
        print(
            f"  {path}"
        )

    print()

    print(
        "Validation experiments:"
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

    mean, std = (
        calculate_training_statistics(
            train_files
        )
    )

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
    # Training windows
    # --------------------------------------------------------

    print()

    print(
        "Building training windows..."
    )

    X_train, y_train = build_dataset(
        csv_files=train_files,
        mean=mean,
        std=std,
        window_size=window_size,
        stride=stride,
    )

    print(
        f"Training windows: "
        f"{len(X_train)}"
    )

    # --------------------------------------------------------
    # Validation windows
    # --------------------------------------------------------

    print(
        "Building validation windows..."
    )

    X_val, y_val = build_dataset(
        csv_files=validation_files,
        mean=mean,
        std=std,
        window_size=window_size,
        stride=stride,
    )

    print(
        f"Validation windows: "
        f"{len(X_val)}"
    )

    # --------------------------------------------------------
    # Verify shapes
    # --------------------------------------------------------

    expected_train_shape = (
        len(X_train),
        len(SENSOR_COLUMNS),
        window_size,
    )

    expected_val_shape = (
        len(X_val),
        len(SENSOR_COLUMNS),
        window_size,
    )

    if X_train.shape != expected_train_shape:

        raise RuntimeError(
            "Training tensor shape is incorrect.\n"
            f"Expected: {expected_train_shape}\n"
            f"Received: {X_train.shape}"
        )

    if X_val.shape != expected_val_shape:

        raise RuntimeError(
            "Validation tensor shape is incorrect.\n"
            f"Expected: {expected_val_shape}\n"
            f"Received: {X_val.shape}"
        )

    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

    train_positive = int(
        y_train.sum()
    )

    train_negative = (
        len(y_train)
        - train_positive
    )

    val_positive = int(
        y_val.sum()
    )

    val_negative = (
        len(y_val)
        - val_positive
    )

    print()

    print(
        "Training class distribution:"
    )

    print(
        f"  Normal windows  : "
        f"{train_negative}"
    )

    print(
        f"  Anomaly windows : "
        f"{train_positive}"
    )

    print()

    print(
        "Validation class distribution:"
    )

    print(
        f"  Normal windows  : "
        f"{val_negative}"
    )

    print(
        f"  Anomaly windows : "
        f"{val_positive}"
    )

    if train_positive == 0:
        raise RuntimeError(
            "Training set contains no anomalous windows."
        )

    if train_negative == 0:
        raise RuntimeError(
            "Training set contains no normal windows."
        )

    if val_positive == 0:
        raise RuntimeError(
            "Validation set contains no anomalous windows."
        )

    if val_negative == 0:
        raise RuntimeError(
            "Validation set contains no normal windows."
        )

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_dataset = WindowDataset(
        X_train,
        y_train,
    )

    val_dataset = WindowDataset(
        X_val,
        y_val,
    )

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = TempCNN(
        input_channels=len(
            SENSOR_COLUMNS
        ),
        dropout=DEFAULT_DROPOUT,
    )

    model.to(device)

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------
    #
    # IMPORTANT:
    #
    # We deliberately do NOT use the previous:
    #
    #     pos_weight = negative / positive
    #
    # calculation.
    #
    # The dataset is not severely imbalanced, and the CNN is
    # supposed to provide a useful continuous anomaly score.
    #
    # BCEWithLogitsLoss is numerically stable because it combines
    # sigmoid and BCE internally.

    criterion = nn.BCEWithLogitsLoss()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # --------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
    )

    # --------------------------------------------------------
    # Smoke test
    # --------------------------------------------------------

    print()

    run_model_smoke_test(
        model=model,
        window_size=window_size,
        device=device,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_val_f1 = -1.0
    best_epoch = 0
    training_history: list[dict] = []

    output_path = Path(
        output_path
    )

    print()

    print("=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(
        1,
        epochs + 1,
    ):

        train_loss, train_metrics = (
            train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
            )
        )

        val_loss, val_scores, val_targets = (
            evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
            )
        )

        # Use the normal 0.50 threshold during epoch monitoring.

        val_metrics = calculate_metrics(
            val_scores,
            val_targets,
            DEFAULT_THRESHOLD,
        )

        scheduler.step(
            val_metrics["f1"]
        )

        current_lr = optimizer.param_groups[0][
            "lr"
        ]

        training_history.append(
            {
                "epoch": epoch,
                "learning_rate": float(current_lr),
                "train_loss": float(train_loss),
                "train_f1": float(train_metrics["f1"]),
                "train_precision": float(train_metrics["precision"]),
                "train_recall": float(train_metrics["recall"]),
                "val_loss": float(val_loss),
                "val_f1": float(val_metrics["f1"]),
                "val_precision": float(val_metrics["precision"]),
                "val_recall": float(val_metrics["recall"]),
            }
        )

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"LR {current_lr:.2e} | "
            f"Train Loss {train_loss:.5f} | "
            f"Train F1 {train_metrics['f1']:.4f} | "
            f"Val Loss {val_loss:.5f} | "
            f"Val F1 {val_metrics['f1']:.4f} | "
            f"Val Precision {val_metrics['precision']:.4f} | "
            f"Val Recall {val_metrics['recall']:.4f}"
        )

        # ----------------------------------------------------
        # Save best checkpoint.
        #
        # At this stage threshold remains 0.50.
        # The best threshold is calculated after training.
        # ----------------------------------------------------

        if val_metrics["f1"] > best_val_f1:

            best_val_f1 = (
                val_metrics["f1"]
            )

            best_epoch = epoch

            # Temporarily save using 0.50.
            # The checkpoint will be overwritten after threshold
            # optimization.

            save_checkpoint(
                path=output_path,
                model=model,
                mean=mean,
                std=std,
                window_size=window_size,
                stride=stride,
                epoch=epoch,
                best_val_f1=best_val_f1,
                decision_threshold=DEFAULT_THRESHOLD,
                train_files=train_files,
                validation_files=validation_files,
                training_history=training_history,
            )

            print(
                f"  -> Saved best checkpoint "
                f"(Val F1={best_val_f1:.4f})"
            )

    # --------------------------------------------------------
    # Reload best model
    # --------------------------------------------------------

    print()

    print(
        "Reloading best checkpoint..."
    )

    best_model, checkpoint = load_checkpoint(
        output_path,
        device,
    )

    # --------------------------------------------------------
    # Re-evaluate best model
    # --------------------------------------------------------

    _, best_val_scores, best_val_targets = (
        evaluate(
            model=best_model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )
    )

    # --------------------------------------------------------
    # Find validation threshold
    # --------------------------------------------------------

    best_threshold, threshold_metrics = (
        find_best_threshold(
            best_val_scores,
            best_val_targets,
        )
    )

    # --------------------------------------------------------
    # Save final checkpoint with threshold
    # --------------------------------------------------------

    save_checkpoint(
        path=output_path,
        model=best_model,
        mean=mean,
        std=std,
        window_size=window_size,
        stride=stride,
        epoch=best_epoch,
        best_val_f1=best_val_f1,
        decision_threshold=best_threshold,
        train_files=train_files,
        validation_files=validation_files,
        training_history=training_history,
    )

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    print()

    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Best epoch                 : "
        f"{best_epoch}"
    )

    print(
        f"Best validation F1 @ 0.50  : "
        f"{best_val_f1:.4f}"
    )

    print(
        f"Selected decision threshold: "
        f"{best_threshold:.3f}"
    )

    print(
        f"Validation F1 @ threshold  : "
        f"{threshold_metrics['f1']:.4f}"
    )

    print(
        f"Validation precision       : "
        f"{threshold_metrics['precision']:.4f}"
    )

    print(
        f"Validation recall          : "
        f"{threshold_metrics['recall']:.4f}"
    )

    print(
        f"Checkpoint                 : "
        f"{output_path}"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "The CNN anomaly score is the continuous sigmoid output."
    )

    print(
        "The decision threshold is used only to convert that score"
    )

    print(
        "into a binary CNN decision."
    )

    # --------------------------------------------------------
    # Final smoke test
    # --------------------------------------------------------

    print()

    run_model_smoke_test(
        model=best_model,
        window_size=window_size,
        device=device,
    )

    print(
        "Checkpoint reload: PASS"
    )

    print()

    print(
        "Temp CNN training pipeline completed successfully."
    )


# ============================================================
# INFERENCE
# ============================================================


@torch.inference_mode()
def test_checkpoint_on_experiment(
    checkpoint_path: Path,
    csv_path: Path,
    max_windows: int,
    device_name: str,
) -> None:
    """
    Run a trained TempCNN on one experiment.

    Reports the continuous CNN anomaly score for each window.
    """

    if device_name == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

    device = torch.device(
        device_name
    )

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    window_size = int(
        checkpoint["window_size"]
    )

    stride = int(
        checkpoint["stride"]
    )

    normalization = checkpoint[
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

    decision_threshold = float(
        checkpoint.get(
            "decision_threshold",
            DEFAULT_THRESHOLD,
        )
    )

    df = load_experiment(
        csv_path
    )

    X, y = create_windows(
        df=df,
        mean=mean,
        std=std,
        window_size=window_size,
        stride=stride,
    )

    if len(X) == 0:
        raise RuntimeError(
            "No windows could be created."
        )

    print("=" * 80)
    print("TEMP CNN INFERENCE")
    print("=" * 80)

    print(
        f"Checkpoint         : {checkpoint_path}"
    )

    print(
        f"Experiment         : {csv_path}"
    )

    print(
        f"Window size        : {window_size}"
    )

    print(
        f"Stride             : {stride}"
    )

    print(
        f"Decision threshold : {decision_threshold:.3f}"
    )

    print(
        f"Total windows      : {len(X)}"
    )

    print()

    count = min(
        max_windows,
        len(X),
    )

    print(
        "Window | Logit      | CNN Score | "
        "Decision | Ground Truth"
    )

    print(
        "-" * 80
    )

    for index in range(count):

        input_tensor = (
            torch.from_numpy(
                X[index:index + 1]
            )
            .to(
                device,
                dtype=torch.float32,
            )
        )

        logits = model(
            input_tensor
        )

        logit = float(
            logits[0]
            .detach()
            .cpu()
            .item()
        )

        score = float(
            torch.sigmoid(
                logits[0]
            )
            .detach()
            .cpu()
            .item()
        )

        prediction = int(
            score >= decision_threshold
        )

        ground_truth = int(
            y[index]
        )

        print(
            f"{index + 1:06d} | "
            f"{logit:+.6f} | "
            f"{score:.6f}   | "
            f"{prediction:^8d} | "
            f"{ground_truth:^12d}"
        )

    print()

    print(
        "CNN Score interpretation:"
    )

    print(
        "  0.00 -> weak anomaly evidence"
    )

    print(
        "  0.50 -> intermediate evidence"
    )

    print(
        "  1.00 -> strong anomaly evidence"
    )

    print()

    print(
        "NOTE: CNN Score is a model confidence score, "
        "not a formally calibrated probability."
    )


# ============================================================
# CLI
# ============================================================


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Train and test the SKAB Temporal CNN."
        )
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    parser.add_argument(
        "--dataset-root",
        default="data/SKAB",
        help=(
            "Path to SKAB dataset root. "
            "Default: data/SKAB"
        ),
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    parser.add_argument(
        "--output",
        default="models/temp_cnn.pt",
        help=(
            "Output checkpoint path. "
            "Default: models/temp_cnn.pt"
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
    # Training
    # --------------------------------------------------------

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=(
            "Training batch size. "
            "Default: 64"
        ),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=(
            "Maximum training epochs. "
            "Default: 40"
        ),
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help=(
            "AdamW learning rate. "
            "Default: 0.001"
        ),
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
        help=(
            "AdamW weight decay. "
            "Default: 0.0001"
        ),
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help=(
            "Fraction of experiments used for training. "
            "Default: 0.80"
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

    parser.add_argument(
        "--device",
        default="cpu",
        choices=[
            "cpu",
            "cuda",
        ],
        help=(
            "Training/inference device. "
            "Default: cpu"
        ),
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    parser.add_argument(
        "--test-checkpoint",
        default=None,
        help=(
            "Test an existing checkpoint instead of training."
        ),
    )

    parser.add_argument(
        "--test-csv",
        default="valve1/1.csv",
        help=(
            "CSV used for checkpoint inference. "
            "Default: valve1/1.csv"
        ),
    )

    parser.add_argument(
        "--max-test-windows",
        type=int,
        default=10,
        help=(
            "Maximum number of windows shown during inference. "
            "Default: 10"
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

    if args.batch_size <= 0:

        parser.error(
            "--batch-size must be positive."
        )

    if args.epochs <= 0:

        parser.error(
            "--epochs must be positive."
        )

    if args.learning_rate <= 0:

        parser.error(
            "--learning-rate must be positive."
        )

    if args.weight_decay < 0:

        parser.error(
            "--weight-decay cannot be negative."
        )

    if not 0.0 < args.train_ratio < 1.0:

        parser.error(
            "--train-ratio must be between 0 and 1."
        )

    if args.max_test_windows <= 0:

        parser.error(
            "--max-test-windows must be positive."
        )

    # --------------------------------------------------------
    # Resolve paths
    # --------------------------------------------------------

    dataset_root = Path(
        args.dataset_root
    ).resolve()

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
            dataset_root
            / args.test_csv
        ).resolve()

        if not csv_path.exists():

            raise FileNotFoundError(
                f"Test CSV not found:\n"
                f"{csv_path}"
            )

        test_checkpoint_on_experiment(
            checkpoint_path=checkpoint_path,
            csv_path=csv_path,
            max_windows=args.max_test_windows,
            device_name=args.device,
        )

        return

    # --------------------------------------------------------
    # Training mode
    # --------------------------------------------------------

    train_model(
        dataset_root=dataset_root,
        output_path=Path(
            args.output
        ),
        window_size=args.window_size,
        stride=args.stride,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        train_ratio=args.train_ratio,
        seed=args.seed,
        device_name=args.device,
    )


# ============================================================
# ENTRY POINT
# ============================================================


if __name__ == "__main__":
    main()