"""
evaluate_isolation_forest.py

Evaluate a trained Isolation Forest on the UNSEEN validation
experiments used by the training split.

This script DOES NOT retrain the model.

It loads:
    models/isolation_forest.joblib

and evaluates the saved detector on every validation experiment
stored inside that artifact.

Metrics reported per experiment:
    - ROC-AUC
    - Average Precision (PR-AUC / AP)
    - Best F1
    - threshold producing best F1
    - precision at best F1
    - recall at best F1
    - normal/anomaly score statistics

IMPORTANT
---------
IsolationForest.decision_function():
    higher = more normal
    lower  = more abnormal

Therefore the evaluation anomaly-ranking score is:

    anomaly_score = -decision_function(X)

Higher value = more anomalous.

The saved detector's [0,1] empirical anomaly score is also reported,
but ROC-AUC/AP are calculated from the raw reversed decision score
because those metrics only require a ranking score and do not require
a calibrated probability.

This script evaluates EXPERIMENTS independently and then calculates
a macro-average across experiments.

It does NOT pool all windows into one giant metric as its primary
result, because overlapping windows within an experiment are highly
correlated.

Expected pipeline:

    60 x 8 window
          |
          v
    32 statistical features
          |
          v
    trained Isolation Forest
          |
          +--------------------------+
          |                          |
          v                          v
    decision_function          empirical [0,1]
          |                     anomaly score
          v
    negate score
          |
          v
    anomaly ranking score
          |
          +----------+-----------+
                     |
               ROC-AUC / AP /
               threshold scan
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.isolation_forest import (
    SENSOR_COLUMNS,
    IsolationForestDetector,
    create_normalized_windows,
    load_detector,
    load_experiment,
    windows_to_features,
)


# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_CHECKPOINT = (
    "models/isolation_forest.joblib"
)

DEFAULT_MAX_WINDOWS = None

EPSILON = 1e-12


# ============================================================
# NUMERIC HELPERS
# ============================================================


def safe_float(
    value: float,
) -> float:
    """
    Convert a numeric value to a regular Python float.

    Non-finite values become NaN.
    """

    value = float(value)

    if not np.isfinite(value):
        return float("nan")

    return value


# ============================================================
# BEST THRESHOLD
# ============================================================


def find_best_f1_threshold(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
) -> tuple[
    float,
    float,
    float,
    float,
    int,
    int,
    int,
]:
    """
    Find the threshold that maximizes F1.

    Higher anomaly score = more anomalous.

    Returns:

        threshold
        best_f1
        precision
        recall
        tp
        fp
        fn

    Notes
    -----
    precision_recall_curve returns thresholds corresponding to
    prediction scores.

    We additionally test the exact threshold candidates using
    sklearn's f1_score to ensure the reported confusion-matrix
    statistics correspond exactly to the selected threshold.
    """

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )

    anomaly_scores = np.asarray(
        anomaly_scores,
        dtype=np.float64,
    )

    if len(y_true) != len(
        anomaly_scores
    ):

        raise ValueError(
            "y_true and anomaly_scores must have identical lengths."
        )

    if len(y_true) == 0:

        raise ValueError(
            "Cannot determine threshold from empty arrays."
        )

    if not np.isfinite(
        anomaly_scores
    ).all():

        raise ValueError(
            "Anomaly scores contain non-finite values."
        )

    # --------------------------------------------------------
    # Candidate thresholds
    # --------------------------------------------------------

    precision_curve, recall_curve, thresholds = (
        precision_recall_curve(
            y_true,
            anomaly_scores,
        )
    )

    if len(thresholds) == 0:

        # This can happen if every score is identical.

        threshold = float(
            anomaly_scores[0]
        )

        predictions = (
            anomaly_scores >= threshold
        ).astype(
            np.int64
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        return (
            threshold,
            float(f1),
            float(precision),
            float(recall),
            int(tp),
            int(fp),
            int(fn),
        )

    # --------------------------------------------------------
    # Find candidate maximizing F1
    #
    # PR arrays contain one more precision/recall element than
    # threshold values. We calculate F1 directly for each
    # threshold instead of relying on the curve indexing.
    # --------------------------------------------------------

    best_f1 = -1.0

    best_threshold = float(
        thresholds[0]
    )

    best_precision = 0.0
    best_recall = 0.0
    best_tp = 0
    best_fp = 0
    best_fn = 0

    for threshold in thresholds:

        predictions = (
            anomaly_scores >= threshold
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

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        # Deterministic tie-breaking:
        #
        # 1. Higher F1 wins.
        # 2. If F1 ties, prefer higher precision.
        # 3. If still tied, prefer higher threshold.
        #
        # This avoids arbitrary threshold selection.

        better = False

        if current_f1 > best_f1 + EPSILON:

            better = True

        elif abs(
            current_f1 - best_f1
        ) <= EPSILON:

            if (
                current_precision
                > best_precision + EPSILON
            ):

                better = True

            elif abs(
                current_precision
                - best_precision
            ) <= EPSILON:

                if threshold > best_threshold:

                    better = True

        if better:

            best_f1 = float(
                current_f1
            )

            best_threshold = float(
                threshold
            )

            best_precision = float(
                current_precision
            )

            best_recall = float(
                current_recall
            )

            best_tp = int(
                tp
            )

            best_fp = int(
                fp
            )

            best_fn = int(
                fn
            )

    return (
        best_threshold,
        best_f1,
        best_precision,
        best_recall,
        best_tp,
        best_fp,
        best_fn,
    )


# ============================================================
# EXPERIMENT EVALUATION
# ============================================================


def evaluate_experiment(
    detector: IsolationForestDetector,
    csv_path: Path,
    max_windows: int | None = None,
) -> dict:
    """
    Evaluate one experiment.

    Returns a dictionary containing all metrics and diagnostics.
    """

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
            f"No windows generated for:\n{csv_path}"
        )

    # --------------------------------------------------------
    # Optional limit
    #
    # Normally evaluation uses ALL windows.
    # --max-windows is only useful for quick smoke tests.
    # --------------------------------------------------------

    if max_windows is not None:

        if max_windows <= 0:

            raise ValueError(
                "max_windows must be positive."
            )

        windows = windows[
            :max_windows
        ]

        labels = labels[
            :max_windows
        ]

    # --------------------------------------------------------
    # Feature extraction
    # --------------------------------------------------------

    features = windows_to_features(
        windows
    )

    if features.shape[1] != (
        len(SENSOR_COLUMNS) * 4
    ):

        raise RuntimeError(
            "Unexpected feature count:\n"
            f"{features.shape}"
        )

    # --------------------------------------------------------
    # Native IF decision function
    # --------------------------------------------------------

    decision_scores = (
        detector.decision_function(
            features
        )
    )

    # Isolation Forest:
    #
    # higher = more normal
    # lower  = more abnormal
    #
    # Reverse direction for anomaly ranking.

    anomaly_ranking_scores = (
        -decision_scores
    )

    # --------------------------------------------------------
    # Saved empirical [0,1] score
    # --------------------------------------------------------

    empirical_scores = (
        detector.anomaly_score(
            features
        )
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if not np.isfinite(
        anomaly_ranking_scores
    ).all():

        raise RuntimeError(
            "Non-finite raw IF anomaly scores detected."
        )

    if not np.isfinite(
        empirical_scores
    ).all():

        raise RuntimeError(
            "Non-finite empirical IF scores detected."
        )

    # --------------------------------------------------------
    # Class availability
    # --------------------------------------------------------

    normal_mask = (
        labels == 0
    )

    anomaly_mask = (
        labels == 1
    )

    normal_count = int(
        np.sum(
            normal_mask
        )
    )

    anomaly_count = int(
        np.sum(
            anomaly_mask
        )
    )

    if normal_count == 0:

        raise RuntimeError(
            f"{csv_path} contains no normal windows."
        )

    if anomaly_count == 0:

        raise RuntimeError(
            f"{csv_path} contains no anomaly windows."
        )

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    roc_auc = roc_auc_score(
        labels,
        anomaly_ranking_scores,
    )

    # --------------------------------------------------------
    # Average Precision
    # --------------------------------------------------------

    average_precision = (
        average_precision_score(
            labels,
            anomaly_ranking_scores,
        )
    )

    # --------------------------------------------------------
    # Best F1
    # --------------------------------------------------------

    (
        best_threshold,
        best_f1,
        best_precision,
        best_recall,
        tp,
        fp,
        fn,
    ) = find_best_f1_threshold(
        y_true=labels,
        anomaly_scores=anomaly_ranking_scores,
    )

    # --------------------------------------------------------
    # TN from counts
    # --------------------------------------------------------

    tn = (
        normal_count
        - fp
    )

    # --------------------------------------------------------
    # Score statistics
    # --------------------------------------------------------

    normal_raw = (
        anomaly_ranking_scores[
            normal_mask
        ]
    )

    anomaly_raw = (
        anomaly_ranking_scores[
            anomaly_mask
        ]
    )

    normal_empirical = (
        empirical_scores[
            normal_mask
        ]
    )

    anomaly_empirical = (
        empirical_scores[
            anomaly_mask
        ]
    )

    # --------------------------------------------------------
    # Threshold predictions
    # --------------------------------------------------------

    best_predictions = (
        anomaly_ranking_scores
        >= best_threshold
    ).astype(
        np.int64
    )

    # Sanity check against stored metrics.

    check_f1 = f1_score(
        labels,
        best_predictions,
        zero_division=0,
    )

    if abs(
        check_f1
        - best_f1
    ) > 1e-10:

        raise RuntimeError(
            "Best-F1 threshold verification failed."
        )

    return {
        "experiment": str(
            csv_path
        ),

        "windows": int(
            len(labels)
        ),

        "normal_windows": normal_count,

        "anomaly_windows": anomaly_count,

        "roc_auc": safe_float(
            roc_auc
        ),

        "average_precision": safe_float(
            average_precision
        ),

        "best_threshold": safe_float(
            best_threshold
        ),

        "best_f1": safe_float(
            best_f1
        ),

        "best_precision": safe_float(
            best_precision
        ),

        "best_recall": safe_float(
            best_recall
        ),

        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,

        "raw_normal_mean": safe_float(
            normal_raw.mean()
        ),

        "raw_anomaly_mean": safe_float(
            anomaly_raw.mean()
        ),

        "raw_normal_median": safe_float(
            np.median(
                normal_raw
            )
        ),

        "raw_anomaly_median": safe_float(
            np.median(
                anomaly_raw
            )
        ),

        "empirical_normal_mean": safe_float(
            normal_empirical.mean()
        ),

        "empirical_anomaly_mean": safe_float(
            anomaly_empirical.mean()
        ),

        "empirical_normal_median": safe_float(
            np.median(
                normal_empirical
            )
        ),

        "empirical_anomaly_median": safe_float(
            np.median(
                anomaly_empirical
            )
        ),
    }


# ============================================================
# PRINTING
# ============================================================


def print_experiment_table(
    results: list[dict],
) -> None:
    """
    Print compact per-experiment evaluation results.
    """

    print()

    print(
        "=" * 120
    )

    print(
        "ISOLATION FOREST — PER-EXPERIMENT VALIDATION"
    )

    print(
        "=" * 120
    )

    header = (
        f"{'Experiment':<22}"
        f"{'Windows':>9}"
        f"{'Anom':>8}"
        f"{'ROC-AUC':>10}"
        f"{'AP':>10}"
        f"{'Best F1':>10}"
        f"{'Prec':>9}"
        f"{'Recall':>9}"
        f"{'Threshold':>12}"
    )

    print(header)

    print(
        "-" * 120
    )

    for result in results:

        experiment = result[
            "experiment"
        ]

        # Make the displayed experiment name relative when
        # possible, while preserving useful folder information.

        experiment = experiment.replace(
            "\\",
            "/",
        )

        if "/data/SKAB/" in experiment:

            experiment = experiment.split(
                "/data/SKAB/",
                1,
            )[1]

        print(
            f"{experiment:<22}"
            f"{result['windows']:>9d}"
            f"{result['anomaly_windows']:>8d}"
            f"{result['roc_auc']:>10.4f}"
            f"{result['average_precision']:>10.4f}"
            f"{result['best_f1']:>10.4f}"
            f"{result['best_precision']:>9.4f}"
            f"{result['best_recall']:>9.4f}"
            f"{result['best_threshold']:>12.6f}"
        )


def print_score_diagnostics(
    results: list[dict],
) -> None:
    """
    Print score separation diagnostics.
    """

    print()

    print(
        "=" * 120
    )

    print(
        "SCORE SEPARATION DIAGNOSTICS"
    )

    print(
        "=" * 120
    )

    header = (
        f"{'Experiment':<22}"
        f"{'Raw Normal':>14}"
        f"{'Raw Anomaly':>14}"
        f"{'Emp Normal':>14}"
        f"{'Emp Anomaly':>14}"
        f"{'Emp Δ':>12}"
    )

    print(header)

    print(
        "-" * 120
    )

    for result in results:

        experiment = result[
            "experiment"
        ].replace(
            "\\",
            "/",
        )

        if "/data/SKAB/" in experiment:

            experiment = experiment.split(
                "/data/SKAB/",
                1,
            )[1]

        normal = result[
            "empirical_normal_mean"
        ]

        anomaly = result[
            "empirical_anomaly_mean"
        ]

        delta = (
            anomaly
            - normal
        )

        print(
            f"{experiment:<22}"
            f"{result['raw_normal_mean']:>14.6f}"
            f"{result['raw_anomaly_mean']:>14.6f}"
            f"{normal:>14.6f}"
            f"{anomaly:>14.6f}"
            f"{delta:>12.6f}"
        )


# ============================================================
# MACRO AVERAGE
# ============================================================


def calculate_macro_average(
    results: list[dict],
) -> dict:
    """
    Calculate unweighted macro-average across experiments.

    Each experiment contributes equally, regardless of the number
    of windows it contains.
    """

    if not results:

        raise ValueError(
            "Cannot average empty results."
        )

    metric_names = [
        "roc_auc",
        "average_precision",
        "best_f1",
        "best_precision",
        "best_recall",
    ]

    macro = {}

    for metric in metric_names:

        values = np.asarray(
            [
                result[metric]
                for result in results
            ],
            dtype=np.float64,
        )

        macro[metric] = float(
            np.mean(
                values
            )
        )

    return macro


def print_macro_average(
    macro: dict,
) -> None:
    """
    Print macro-average metrics.
    """

    print()

    print(
        "=" * 120
    )

    print(
        "MACRO-AVERAGE ACROSS VALIDATION EXPERIMENTS"
    )

    print(
        "=" * 120
    )

    print(
        f"ROC-AUC          : "
        f"{macro['roc_auc']:.4f}"
    )

    print(
        f"Average Precision: "
        f"{macro['average_precision']:.4f}"
    )

    print(
        f"Best F1          : "
        f"{macro['best_f1']:.4f}"
    )

    print(
        f"Best Precision   : "
        f"{macro['best_precision']:.4f}"
    )

    print(
        f"Best Recall      : "
        f"{macro['best_recall']:.4f}"
    )


# ============================================================
# SCORE INTERPRETATION
# ============================================================


def print_interpretation(
    macro: dict,
) -> None:
    """
    Print a deliberately conservative interpretation.
    """

    roc_auc = macro[
        "roc_auc"
    ]

    ap = macro[
        "average_precision"
    ]

    f1 = macro[
        "best_f1"
    ]

    print()

    print(
        "=" * 120
    )

    print(
        "INTERPRETATION"
    )

    print(
        "=" * 120
    )

    print(
        "These metrics evaluate the IF ranking ability on "
        "UNSEEN validation experiments."
    )

    print()

    if roc_auc < 0.50:

        print(
            "ROC-AUC: below random-ranking level."
        )

    elif roc_auc < 0.60:

        print(
            "ROC-AUC: weak separation."
        )

    elif roc_auc < 0.70:

        print(
            "ROC-AUC: modest separation."
        )

    elif roc_auc < 0.80:

        print(
            "ROC-AUC: useful separation."
        )

    elif roc_auc < 0.90:

        print(
            "ROC-AUC: strong separation."
        )

    else:

        print(
            "ROC-AUC: very strong separation."
        )

    print(
        f"ROC-AUC = {roc_auc:.4f}"
    )

    print(
        f"Average Precision = {ap:.4f}"
    )

    print(
        f"Best-F1 average = {f1:.4f}"
    )

    print()

    print(
        "IMPORTANT: Best F1 uses a threshold selected from the "
        "same validation experiment."
    )

    print(
        "Therefore Best F1 is useful diagnostically, but it should "
        "NOT be treated as an unbiased final test score."
    )

    print()

    print(
        "The primary question at this stage is whether anomalous "
        "windows receive systematically higher IF ranking scores "
        "than normal windows."
    )


# ============================================================
# SAVE CSV
# ============================================================


def save_results_csv(
    results: list[dict],
    output_path: Path,
) -> None:
    """
    Save detailed experiment results as CSV.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.DataFrame(
        results
    )

    df.to_csv(
        output_path,
        index=False,
    )

    print()

    print(
        f"Detailed results saved: "
        f"{output_path}"
    )


# ============================================================
# MAIN
# ============================================================


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a saved Isolation Forest on its "
            "unseen validation experiments."
        )
    )

    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=(
            "Isolation Forest checkpoint. "
            "Default: models/isolation_forest.joblib"
        ),
    )

    parser.add_argument(
        "--max-windows",
        type=int,
        default=DEFAULT_MAX_WINDOWS,
        help=(
            "Optional maximum number of windows per experiment. "
            "Default: all windows."
        ),
    )

    parser.add_argument(
        "--output-csv",
        default=None,
        help=(
            "Optional CSV path for detailed results."
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate CLI
    # --------------------------------------------------------

    checkpoint_path = Path(
        args.checkpoint
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    if (
        args.max_windows is not None
        and args.max_windows <= 0
    ):

        parser.error(
            "--max-windows must be positive."
        )

    # --------------------------------------------------------
    # Load detector
    # --------------------------------------------------------

    print(
        "=" * 120
    )

    print(
        "ISOLATION FOREST — VALIDATION EVALUATION"
    )

    print(
        "=" * 120
    )

    print(
        f"Checkpoint : {checkpoint_path}"
    )

    detector, artifact = (
        load_detector(
            checkpoint_path
        )
    )

    # --------------------------------------------------------
    # Read validation experiments stored inside checkpoint
    # --------------------------------------------------------

    training_info = artifact.get(
        "training",
        {},
    )

    validation_files_raw = (
        training_info.get(
            "validation_experiments",
            [],
        )
    )

    if not validation_files_raw:

        raise RuntimeError(
            "The checkpoint does not contain its validation "
            "experiment list."
        )

    project_root = Path(__file__).resolve().parent.parent
    dataset_root = project_root / "data" / "SKAB"

    validation_files = []

    for saved_path in validation_files_raw:
        path = Path(saved_path)

        if path.exists():
            validation_files.append(path)
        else:
            # Reuse the relative path within the SKAB dataset.
            parts = path.parts
            if "SKAB" in parts:
                relative_path = Path(*parts[parts.index("SKAB") + 1:])
                local_path = dataset_root / relative_path
            else:
                local_path = dataset_root / path.name

            validation_files.append(local_path)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    missing_files = [
        path
        for path in validation_files
        if not path.exists()
    ]

    if missing_files:

        raise FileNotFoundError(
            "Validation experiments stored in the checkpoint "
            "could not be found:\n"
            + "\n".join(
                str(path)
                for path in missing_files
            )
        )

    print(
        f"Validation experiments: "
        f"{len(validation_files)}"
    )

    print(
        f"Window size          : "
        f"{detector.window_size}"
    )

    print(
        f"Stride               : "
        f"{detector.stride}"
    )

    print(
        f"Features             : "
        f"{len(SENSOR_COLUMNS) * 4}"
    )

    print()

    print(
        "Scoring convention:"
    )

    print(
        "  native decision_function: lower = more abnormal"
    )

    print(
        "  evaluation score        : higher = more abnormal"
    )

    print()

    # --------------------------------------------------------
    # Evaluate experiments
    # --------------------------------------------------------

    results: list[dict] = []

    for index, csv_path in enumerate(
        validation_files,
        start=1,
    ):

        print(
            f"[{index}/{len(validation_files)}] "
            f"Evaluating {csv_path}"
        )

        result = evaluate_experiment(
            detector=detector,
            csv_path=csv_path,
            max_windows=args.max_windows,
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print_experiment_table(
        results
    )

    print_score_diagnostics(
        results
    )

    macro = calculate_macro_average(
        results
    )

    print_macro_average(
        macro
    )

    print_interpretation(
        macro
    )

    # --------------------------------------------------------
    # Optional CSV
    # --------------------------------------------------------

    if args.output_csv is not None:

        save_results_csv(
            results=results,
            output_path=Path(
                args.output_csv
            ),
        )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print()

    print(
        "=" * 120
    )

    print(
        "EVALUATION COMPLETE"
    )

    print(
        "=" * 120
    )


if __name__ == "__main__":
    main()