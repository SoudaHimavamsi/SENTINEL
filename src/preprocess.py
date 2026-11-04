"""
preprocess.py

CAPSTONE preprocessing and model-routing layer.

Pipeline:
    data_stream.py
        -> one SKAB sample at a time
        -> rolling temporal window
        -> training-statistics normalization
        -> Temp CNN tensor [batch, channels, time]
        -> Isolation Forest feature vector [batch, features]
        -> optional model inference
        -> structured result for the future agreement layer

IMPORTANT:
    - The 8 sensor channels are the only ML features.
    - anomaly/changepoint are ground-truth metadata only.
    - No model is trained in this file.
    - Normalization statistics must come from training data.
    - Each SKAB CSV experiment must be processed independently.
"""

from __future__ import annotations

import argparse
import logging
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.data_stream import SENSOR_COLUMNS, SensorStream
from src.isolation_forest import windows_to_features


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 60
STRIDE = 1
EPSILON = 1e-8

SENSOR_FEATURE_ORDER = tuple(SENSOR_COLUMNS)

LOGGER = logging.getLogger("preprocess")


# ============================================================
# DATASET PATH HELPERS
# ============================================================

def resolve_dataset_root(
    dataset_root: str | Path | None = None,
) -> Path:
    """
    Resolve the SKAB dataset root.

    If dataset_root is supplied, use it directly.

    Otherwise check common project layouts:
        ./data/SKAB
        ./DataStream/data/SKAB
    """

    project_root = Path(__file__).resolve().parent

    if dataset_root is not None:
        candidates = [Path(dataset_root)]
    else:
        candidates = [
            project_root / "data" / "SKAB",
            project_root / "DataStream" / "data" / "SKAB",
        ]

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    checked = ", ".join(str(path) for path in candidates)

    raise FileNotFoundError(
        f"SKAB dataset not found. Checked: {checked}"
    )


def find_csv_files(dataset_root: Path) -> list[Path]:
    """Return all SKAB CSV experiments in deterministic order."""

    csv_files = sorted(
        dataset_root.rglob("*.csv"),
        key=lambda path: path.as_posix(),
    )

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found under: {dataset_root}"
        )

    return csv_files


# ============================================================
# TRAINING NORMALIZATION STATISTICS
# ============================================================

def calculate_statistics(
    csv_files: Sequence[Path],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate per-sensor mean and standard deviation.

    IMPORTANT:
        Call this only on designated TRAINING experiments.

    Never calculate these statistics from the holdout/test
    experiment during inference.
    """

    if not csv_files:
        raise ValueError(
            "No CSV files supplied for statistics."
        )

    feature_count = len(SENSOR_FEATURE_ORDER)

    total = np.zeros(
        feature_count,
        dtype=np.float64,
    )

    total_squared = np.zeros(
        feature_count,
        dtype=np.float64,
    )

    count = 0

    for csv_file in csv_files:

        stream = SensorStream(
            csv_file,
            realtime=False,
        )

        for sample in stream.stream():
            values = np.asarray(
                [
                    float(sample["sensors"][sensor])
                    for sensor in SENSOR_FEATURE_ORDER
                ],
                dtype=np.float64,
            )

            total += values
            total_squared += np.square(values)
            count += 1

    if count == 0:
        raise ValueError(
            "Training CSV files contain no valid sensor samples."
        )

    mean = total / count

    variance = np.maximum(
        total_squared / count - np.square(mean),
        0.0,
    )

    std = np.maximum(
        np.sqrt(variance),
        EPSILON,
    )

    return mean, std


# ============================================================
# PREPROCESSOR
# ============================================================

class Preprocessor:
    """
    Incremental online preprocessor.

    Input:
        one sample from SensorStream

    Internal:
        rolling [window_size, 8] sensor buffer

    Outputs:
        CNN input:
            torch.float32 tensor [1, 8, window_size]

        Isolation Forest features:
            numpy float32 array [1, 32]
            consisting of mean/std/min/max for each sensor

    Ground truth is preserved as metadata and is never used as
    a model feature.
    """

    def __init__(
        self,
        mean: Sequence[float],
        std: Sequence[float],
        window_size: int = WINDOW_SIZE,
        stride: int = STRIDE,
        device: str = "cpu",
    ) -> None:

        if window_size <= 0:
            raise ValueError(
                "window_size must be positive."
            )

        if stride <= 0:
            raise ValueError(
                "stride must be positive."
            )

        self.mean = np.asarray(
            mean,
            dtype=np.float64,
        )

        self.std = np.asarray(
            std,
            dtype=np.float64,
        )

        expected_shape = (
            len(SENSOR_FEATURE_ORDER),
        )

        if self.mean.shape != expected_shape:
            raise ValueError(
                f"mean must have shape {expected_shape}; "
                f"received {self.mean.shape}"
            )

        if self.std.shape != expected_shape:
            raise ValueError(
                f"std must have shape {expected_shape}; "
                f"received {self.std.shape}"
            )

        if not np.isfinite(self.mean).all():
            raise ValueError(
                "mean contains NaN or infinite values."
            )

        if not np.isfinite(self.std).all():
            raise ValueError(
                "std contains NaN or infinite values."
            )

        # Protect against zero standard deviations.
        self.std = np.maximum(
            self.std,
            EPSILON,
        )

        self.window_size = window_size
        self.stride = stride

        self.device = torch.device(device)

        self.values: deque[np.ndarray] = deque(
            maxlen=window_size
        )

        self.metadata: deque[dict[str, Any]] = deque(
            maxlen=window_size
        )

        self.samples_seen = 0
        self.windows_emitted = 0


    # ========================================================
    # RESET
    # ========================================================

    def reset(self) -> None:
        """
        Reset the rolling state.

        MUST be called between independent SKAB experiments if
        the same Preprocessor instance is reused.
        """

        self.values.clear()
        self.metadata.clear()

        self.samples_seen = 0
        self.windows_emitted = 0


    # ========================================================
    # SAMPLE VALIDATION
    # ========================================================

    def _sample_to_vector(
        self,
        sample: Mapping[str, Any],
    ) -> np.ndarray:
        """Extract the 8 sensors in the fixed required order."""

        sensors = sample.get("sensors")

        if not isinstance(sensors, Mapping):
            raise TypeError(
                "Sample must contain a 'sensors' mapping."
            )

        missing = [
            name
            for name in SENSOR_FEATURE_ORDER
            if name not in sensors
        ]

        if missing:
            raise KeyError(
                "Sample is missing sensor fields: "
                + ", ".join(missing)
            )

        try:
            vector = np.asarray(
                [
                    float(sensors[name])
                    for name in SENSOR_FEATURE_ORDER
                ],
                dtype=np.float64,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "All sensor values must be numeric."
            ) from exc

        if vector.shape != (
            len(SENSOR_FEATURE_ORDER),
        ):
            raise ValueError(
                "Sensor vector has incorrect shape: "
                f"{vector.shape}"
            )

        if not np.isfinite(vector).all():
            raise ValueError(
                "Sensor values must be finite."
            )

        return vector


    # ========================================================
    # ISOLATION FOREST FEATURES
    # ========================================================

    @staticmethod
    def extract_iforest_features(
        normalized_window: np.ndarray,
    ) -> np.ndarray:
        """
        Convert [time, sensors] into [1, 32].

        For each of the 8 sensors:
            mean
            standard deviation
            minimum
            maximum

        8 sensors * 4 statistics = 32 features.

        The same deterministic transformation must be used
        when fitting and when running the trained Isolation
        Forest.
        """

        expected = (
            normalized_window.ndim == 2
            and normalized_window.shape[1]
            == len(SENSOR_FEATURE_ORDER)
        )

        if not expected:
            raise ValueError(
                "normalized_window must have shape "
                f"[time, {len(SENSOR_FEATURE_ORDER)}]. "
                f"Received {normalized_window.shape}"
            )

        # Keep inference identical to the feature layout used when the
        # forest was trained: mean, std, min, max for each sensor.
        return windows_to_features(
            normalized_window.T[None, ...]
        )


    # ========================================================
    # CNN TENSOR
    # ========================================================

    def prepare_cnn_tensor(
        self,
        normalized_window: np.ndarray,
    ) -> torch.Tensor:
        """
        Convert [time, sensors] to PyTorch Conv1d format:

            [window, 8]
                ->
            [8, window]
                ->
            [1, 8, window]

        The final tensor is float32 on self.device.
        """

        expected_shape = (
            self.window_size,
            len(SENSOR_FEATURE_ORDER),
        )

        if normalized_window.shape != expected_shape:
            raise ValueError(
                "normalized_window has incorrect shape. "
                f"Expected {expected_shape}, "
                f"received {normalized_window.shape}"
            )

        tensor = torch.as_tensor(
            np.ascontiguousarray(
                normalized_window.T
            )[None, ...],
            dtype=torch.float32,
            device=self.device,
        )

        expected_tensor_shape = (
            1,
            len(SENSOR_FEATURE_ORDER),
            self.window_size,
        )

        if tuple(tensor.shape) != expected_tensor_shape:
            raise RuntimeError(
                "CNN tensor has incorrect shape. "
                f"Expected {expected_tensor_shape}, "
                f"received {tuple(tensor.shape)}"
            )

        return tensor


    # ========================================================
    # PROCESS ONE SAMPLE
    # ========================================================

    def process(
        self,
        sample: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """
        Consume one streamed sample.

        Returns None during warm-up.

        Once a complete window exists, returns a dictionary
        containing:
            - raw window
            - normalized window
            - CNN tensor
            - Isolation Forest features
            - ground truth metadata
            - window timestamps
        """

        vector = self._sample_to_vector(
            sample
        )

        self.values.append(vector)

        self.metadata.append(
            {
                "timestamp": sample.get(
                    "timestamp"
                ),
                "anomaly": int(
                    sample.get("anomaly", 0)
                ),
                "changepoint": int(
                    sample.get("changepoint", 0)
                ),
            }
        )

        self.samples_seen += 1

        # ----------------------------------------------------
        # Warm-up
        # ----------------------------------------------------

        if len(self.values) < self.window_size:
            return None

        # ----------------------------------------------------
        # Stride
        # ----------------------------------------------------

        samples_since_first_window = (
            self.samples_seen
            - self.window_size
        )

        if (
            samples_since_first_window
            % self.stride
            != 0
        ):
            return None

        # ----------------------------------------------------
        # Build chronological window
        # ----------------------------------------------------

        window = np.vstack(
            self.values
        ).astype(
            np.float32,
            copy=False,
        )

        expected_shape = (
            self.window_size,
            len(SENSOR_FEATURE_ORDER),
        )

        if window.shape != expected_shape:
            raise RuntimeError(
                "Internal window has incorrect shape. "
                f"Expected {expected_shape}, "
                f"received {window.shape}"
            )

        # ----------------------------------------------------
        # Normalize using TRAINING statistics only
        # ----------------------------------------------------

        normalized = (
            window.astype(
                np.float64,
                copy=False,
            )
            - self.mean
        ) / self.std

        normalized = normalized.astype(
            np.float32,
            copy=False,
        )

        # ----------------------------------------------------
        # Prepare model inputs
        # ----------------------------------------------------

        cnn_input = self.prepare_cnn_tensor(
            normalized
        )

        if_features = self.extract_iforest_features(
            normalized
        )

        # ----------------------------------------------------
        # Window ground truth
        #
        # Policy:
        # a window is labelled anomalous if ANY point inside
        # it is labelled anomalous.
        #
        # This policy is isolated here so evaluation can later
        # be changed without changing model inputs.
        # ----------------------------------------------------

        labels = list(
            self.metadata
        )

        window_anomaly = int(
            any(
                item["anomaly"]
                for item in labels
            )
        )

        window_changepoint = int(
            any(
                item["changepoint"]
                for item in labels
            )
        )

        self.windows_emitted += 1

        return {
            "sensor_columns": SENSOR_FEATURE_ORDER,

            "window": window,

            "normalized_window": normalized,

            "cnn_input": cnn_input,

            "if_features": if_features,

            "ground_truth": {
                "anomaly": window_anomaly,
                "changepoint": window_changepoint,
            },

            "timestamp_start": labels[0][
                "timestamp"
            ],

            "timestamp_end": labels[-1][
                "timestamp"
            ],

            "window_index": self.windows_emitted,
        }


# ============================================================
# MODEL ROUTER
# ============================================================

class ModelRouter:
    """
    Optional inference router.

    The models are supplied from outside this module.

    This class does NOT train either model.

    temp_cnn:
        Expected to accept:
            [batch, 8, window_size]

        and return a single logit per batch item.

    isolation_forest:
        Expected to already be fitted and accept:
            [batch, 32]

        through predict() and decision_function().
    """

    def __init__(
        self,
        temp_cnn: Any = None,
        isolation_forest: Any = None,
        device: str = "cpu",
        cnn_threshold: float = 0.5,
        cnn_temperature: float = 1.0,
    ) -> None:

        self.temp_cnn = temp_cnn
        self.isolation_forest = isolation_forest
        self.device = torch.device(device)
        self.cnn_threshold = float(
            cnn_threshold
        )
        self.cnn_temperature = float(
            cnn_temperature
        )

        if not np.isfinite(self.cnn_temperature) or self.cnn_temperature <= 0:
            raise ValueError(
                "cnn_temperature must be a finite positive value."
            )
        if not np.isfinite(self.cnn_threshold) or not 0.0 <= self.cnn_threshold <= 1.0:
            raise ValueError(
                "cnn_threshold must be a finite value in [0, 1]."
            )

        if self.temp_cnn is not None:

            if hasattr(
                self.temp_cnn,
                "to",
            ):
                self.temp_cnn.to(
                    self.device
                )

            if hasattr(
                self.temp_cnn,
                "eval",
            ):
                self.temp_cnn.eval()


    # ========================================================
    # ROUTE TO TEMP CNN
    # ========================================================

    def run_temp_cnn(
        self,
        cnn_input: torch.Tensor,
    ) -> dict[str, Any]:
        """
        Run Temp CNN inference.

        The CNN output is assumed to be a logit. Temperature scaling is
        applied before sigmoid when a fitted temperature is supplied.
        """

        if self.temp_cnn is None:
            raise RuntimeError(
                "Temp CNN is not connected."
            )

        if cnn_input.ndim != 3:
            raise ValueError(
                "Temp CNN input must be 3-D: "
                "[batch, channels, time]."
            )

        expected_channels = len(
            SENSOR_FEATURE_ORDER
        )

        if cnn_input.shape[1] != expected_channels:
            raise ValueError(
                "Temp CNN input has incorrect channel count. "
                f"Expected {expected_channels}, "
                f"received {cnn_input.shape[1]}"
            )

        with torch.inference_mode():

            output = self.temp_cnn(
                cnn_input
            )

        if not torch.is_tensor(output):
            raise TypeError(
                "Temp CNN must return a torch.Tensor."
            )
        if output.shape[0] != cnn_input.shape[0]:
            raise ValueError(
                "Temp CNN output batch size does not match input batch size."
            )

        # Accept [B] or [B, 1].
        if output.ndim == 2 and output.shape[1] == 1:
            output = output[:, 0]

        if output.ndim != 1:
            raise ValueError(
                "Temp CNN output must have shape "
                "[batch] or [batch, 1]. "
                f"Received {tuple(output.shape)}"
            )

        logit = float(
            output[0].detach().cpu().item()
        )
        if not np.isfinite(logit):
            raise ValueError("Temp CNN returned a non-finite logit.")

        calibrated_logit = logit / self.cnn_temperature

        score = float(
            torch.sigmoid(
                torch.tensor(calibrated_logit)
            ).item()
        )
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("Temp CNN returned an invalid anomaly probability.")

        prediction = int(
            score >= self.cnn_threshold
        )

        return {
            "status": "valid",
            "model": "temporal_cnn",
            "logit": logit,
            "calibrated_logit": calibrated_logit,
            "score": score,
            "anomaly_probability": score,
            "normal_probability": 1.0 - score,
            "predicted_class_probability": (
                score if prediction else 1.0 - score
            ),
            "probabilities": {
                "NORMAL": 1.0 - score,
                "ANOMALY": score,
            },
            "prediction": prediction,
            "prediction_label": "ANOMALY" if prediction else "NORMAL",
            "threshold": self.cnn_threshold,
            "temperature": self.cnn_temperature,
            "calibration_applied": self.cnn_temperature != 1.0,
            "score_definition": "sigmoid(calibrated_logit)=P(ANOMALY)",
        }


    # ========================================================
    # ROUTE TO ISOLATION FOREST
    # ========================================================

    def run_isolation_forest(
        self,
        if_features: np.ndarray,
    ) -> dict[str, Any]:
        """
        Run Isolation Forest inference.

        scikit-learn convention:
            predict() -> 1 for inlier, -1 for outlier

        decision_function():
            higher = more normal
            lower = more abnormal

        Do NOT interpret decision_function() as a probability.
        """

        if self.isolation_forest is None:
            raise RuntimeError(
                "Isolation Forest is not connected."
            )

        if if_features.ndim != 2:
            raise ValueError(
                "Isolation Forest input must be 2-D."
            )

        expected_features = (
            len(SENSOR_FEATURE_ORDER) * 4
        )

        if if_features.shape[1] != expected_features:
            raise ValueError(
                "Isolation Forest feature count is incorrect. "
                f"Expected {expected_features}, "
                f"received {if_features.shape[1]}"
            )

        prediction = int(
            self.isolation_forest.predict(
                if_features
            )[0]
        )

        decision_score = float(
            self.isolation_forest.decision_function(
                if_features
            )[0]
        )
        if not np.isfinite(decision_score):
            raise ValueError(
                "Isolation Forest returned a non-finite decision_function score."
            )

        score_samples = None
        if hasattr(self.isolation_forest, "score_samples"):
            score_samples = float(
                self.isolation_forest.score_samples(if_features)[0]
            )
            if not np.isfinite(score_samples):
                raise ValueError(
                    "Isolation Forest returned a non-finite score_samples value."
                )

        native_offset = getattr(self.isolation_forest, "offset_", None)
        if native_offset is not None:
            native_offset = float(np.asarray(native_offset).reshape(-1)[0])
            if not np.isfinite(native_offset):
                raise ValueError(
                    "Isolation Forest returned a non-finite offset_."
                )

        return {
            "status": "valid",
            "model": "isolation_forest",
            "raw_prediction": prediction,

            # Convert sklearn's:
            #     1  = inlier
            #    -1  = outlier
            #
            # into our internal:
            #     0 = normal
            #     1 = anomaly
            "prediction": int(
                prediction == -1
            ),

            "decision_function": decision_score,
            "score_samples": score_samples,
            "offset": native_offset,
            "score_method": "sklearn.decision_function",
            "score_direction": "lower_is_more_anomalous",
            "prediction_threshold": 0.0,
            "threshold_definition": (
                "sklearn.predict() classifies decision_function < 0 as outlier; "
                "offset_ is subtracted from score_samples and is not the "
                "decision_function threshold."
            ),
            "score_is_probability": False,
        }


    # ========================================================
    # RUN BOTH MODELS
    # ========================================================

    def run(
        self,
        processed: Mapping[str, Any],
    ) -> dict[str, Any]:
        """
        Route one completed preprocessed window to whichever
        models are connected.

        At least one model must be connected.
        """

        result: dict[str, Any] = {}

        if self.temp_cnn is not None:

            result["temp_cnn"] = (
                self.run_temp_cnn(
                    processed["cnn_input"]
                )
            )

        if self.isolation_forest is not None:

            result["isolation_forest"] = (
                self.run_isolation_forest(
                    processed["if_features"]
                )
            )

        if not result:

            raise RuntimeError(
                "No models are connected to ModelRouter."
            )

        return result


# ============================================================
# DEBUG / TEST MODE
# ============================================================

def run_preprocessing_test(
    csv_file: Path,
    window_size: int,
    stride: int,
    max_windows: int,
    device: str,
) -> None:
    """
    Test preprocessing without training or running either model.

    This proves:
        stream
            ->
        rolling window
            ->
        normalization
            ->
        CNN tensor
            ->
        IF features
    """

    print("=" * 70)
    print("PREPROCESSING PIPELINE TEST")
    print("=" * 70)

    print(f"Source       : {csv_file}")
    print(f"Window size  : {window_size}")
    print(f"Stride       : {stride}")
    print(f"Sensors      : {len(SENSOR_FEATURE_ORDER)}")
    print(f"Device       : {device}")

    print()
    print(
        "NOTE: This test calculates normalization statistics "
        "from the selected training experiments."
    )

    # --------------------------------------------------------
    # Find all experiments
    # --------------------------------------------------------

    dataset_root = csv_file.parents[1]

    # If the CSV is nested differently, fall back to the
    # project dataset root inferred from the path.
    try:
        all_csv_files = find_csv_files(
            dataset_root
        )
    except FileNotFoundError:
        all_csv_files = [csv_file]

    training_files = [
        path
        for path in all_csv_files
        if (
            path.resolve() != csv_file.resolve()
            and "anomaly-free" not in path.parts
        )
    ]

    # For a preprocessing-only smoke test, require at least
    # one separate training experiment so test statistics do
    # not come from the holdout experiment.
    if not training_files:
        raise ValueError(
            "No separate training experiments were found. "
            "Do not calculate inference normalization "
            "statistics from the holdout file."
        )

    mean, std = calculate_statistics(
        training_files
    )

    print()
    print(
        f"Training experiments used for statistics: "
        f"{len(training_files)}"
    )

    print()
    print("Sensor order:")
    for index, name in enumerate(
        SENSOR_FEATURE_ORDER
    ):
        print(
            f"  {index}: {name}"
        )

    # --------------------------------------------------------
    # Create preprocessor
    # --------------------------------------------------------

    preprocessor = Preprocessor(
        mean=mean,
        std=std,
        window_size=window_size,
        stride=stride,
        device=device,
    )

    # --------------------------------------------------------
    # Create stream
    # --------------------------------------------------------

    stream = SensorStream(
        csv_file,
        realtime=False,
    )

    # --------------------------------------------------------
    # Consume stream
    # --------------------------------------------------------

    windows_seen = 0

    for sample_number, sample in enumerate(
        stream.stream(),
        start=1,
    ):

        processed = preprocessor.process(
            sample
        )

        if processed is None:
            continue

        windows_seen += 1

        print()
        print("-" * 70)
        print(
            f"WINDOW {windows_seen}"
        )
        print("-" * 70)

        print(
            f"Samples consumed : {sample_number}"
        )

        print(
            f"Time range       : "
            f"{processed['timestamp_start']} "
            f"-> "
            f"{processed['timestamp_end']}"
        )

        print(
            f"Raw window       : "
            f"{processed['window'].shape}"
        )

        print(
            f"Normalized       : "
            f"{processed['normalized_window'].shape}"
        )

        print(
            f"Temp CNN input   : "
            f"{tuple(processed['cnn_input'].shape)}"
        )

        print(
            f"IF features      : "
            f"{processed['if_features'].shape}"
        )

        print(
            f"Ground truth     : "
            f"anomaly="
            f"{processed['ground_truth']['anomaly']}, "
            f"changepoint="
            f"{processed['ground_truth']['changepoint']}"
        )

        print(
            "CNN dtype/device : "
            f"{processed['cnn_input'].dtype} / "
            f"{processed['cnn_input'].device}"
        )

        if windows_seen >= max_windows:
            break

    print()
    print("=" * 70)
    print("PREPROCESSING TEST COMPLETE")
    print("=" * 70)

    print(
        f"Windows produced : {windows_seen}"
    )

    if windows_seen == 0:
        print(
            "No complete windows were produced."
        )


# ============================================================
# CLI
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "CAPSTONE SKAB streaming preprocessing test"
        )
    )

    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Path to the SKAB dataset root.",
    )

    parser.add_argument(
        "--csv",
        default="valve1/1.csv",
        help=(
            "Experiment path relative to dataset root. "
            "Default: valve1/1.csv"
        ),
    )

    parser.add_argument(
        "--window-size",
        type=int,
        default=WINDOW_SIZE,
        help="Temporal window length. Default: 60",
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=STRIDE,
        help="Window stride. Default: 1",
    )

    parser.add_argument(
        "--max-windows",
        type=int,
        default=3,
        help=(
            "Maximum complete windows to display. "
            "Default: 3"
        ),
    )

    parser.add_argument(
        "--device",
        default="cpu",
        help=(
            "PyTorch device, e.g. cpu or cuda. "
            "Default: cpu"
        ),
    )

    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=[
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
        ],
    )

    args = parser.parse_args()

    if args.window_size <= 0:
        parser.error(
            "--window-size must be positive."
        )

    if args.stride <= 0:
        parser.error(
            "--stride must be positive."
        )

    if args.max_windows <= 0:
        parser.error(
            "--max-windows must be positive."
        )

    logging.basicConfig(
        level=getattr(
            logging,
            args.log_level,
        ),
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
    )

    dataset_root = resolve_dataset_root(
        args.dataset_root
    )

    csv_file = (
        dataset_root / args.csv
    ).resolve()

    if not csv_file.exists():
        raise FileNotFoundError(
            f"SKAB CSV not found: {csv_file}"
        )

    run_preprocessing_test(
        csv_file=csv_file,
        window_size=args.window_size,
        stride=args.stride,
        max_windows=args.max_windows,
        device=args.device,
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
