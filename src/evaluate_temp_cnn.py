"""
evaluate_temp_cnn.py

Evaluate a trained TempCNN separately on every SKAB experiment.

Purpose:
    Diagnose generalization across individual experiments.

IMPORTANT:
    - The checkpoint's normalization statistics are reused.
    - The model is NOT retrained.
    - Each experiment is evaluated independently.
    - Windows never cross experiment boundaries.
    - Metrics are reported per experiment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.temp_CNN import (
    SENSOR_COLUMNS,
    create_windows,
    find_labeled_experiments,
    load_checkpoint,
    load_experiment,
)


# ============================================================
# METRICS
# ============================================================


def calculate_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float]:

    predictions = predictions.astype(int)
    targets = targets.astype(int)

    tp = int(
        ((predictions == 1) & (targets == 1)).sum()
    )

    tn = int(
        ((predictions == 0) & (targets == 0)).sum()
    )

    fp = int(
        ((predictions == 1) & (targets == 0)).sum()
    )

    fn = int(
        ((predictions == 0) & (targets == 1)).sum()
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2.0 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    accuracy = (
        (tp + tn)
        / (tp + tn + fp + fn)
        if (tp + tn + fp + fn) > 0
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


# ============================================================
# EVALUATE ONE EXPERIMENT
# ============================================================


@torch.inference_mode()
def evaluate_experiment(
    model,
    csv_path: Path,
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int,
    stride: int,
    device: torch.device,
    threshold: float,
) -> dict:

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
            f"No windows generated for {csv_path}"
        )

    X_tensor = torch.from_numpy(
        X
    ).to(
        device,
        dtype=torch.float32,
    )

    logits = model(
        X_tensor
    )

    scores = torch.sigmoid(
        logits
    ).cpu().numpy()

    predictions = (
        scores >= threshold
    ).astype(int)

    metrics = calculate_metrics(
        predictions,
        y,
    )

    metrics["windows"] = len(X)
    metrics["positive_windows"] = int(
        y.sum()
    )

    metrics["mean_score_normal"] = (
        float(scores[y == 0].mean())
        if np.any(y == 0)
        else float("nan")
    )

    metrics["mean_score_anomaly"] = (
        float(scores[y == 1].mean())
        if np.any(y == 1)
        else float("nan")
    )

    return metrics


# ============================================================
# MAIN
# ============================================================


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate TempCNN per SKAB experiment."
        )
    )

    parser.add_argument(
        "--dataset-root",
        default="data/SKAB",
    )

    parser.add_argument(
        "--checkpoint",
        default="models/temp_cnn.pt",
    )

    parser.add_argument(
        "--device",
        default="cpu",
        choices=[
            "cpu",
            "cuda",
        ],
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    device = torch.device(
        args.device
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    checkpoint_path = Path(
        args.checkpoint
    )

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    # --------------------------------------------------------
    # Check checkpoint configuration
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Find experiments
    # --------------------------------------------------------

    dataset_root = Path(
        args.dataset_root
    ).resolve()

    csv_files = find_labeled_experiments(
        dataset_root
    )

    print("=" * 100)
    print("TEMP CNN — PER-EXPERIMENT EVALUATION")
    print("=" * 100)

    print(
        f"Checkpoint : {checkpoint_path}"
    )

    print(
        f"Device     : {device}"
    )

    print(
        f"Window     : {window_size}"
    )

    print(
        f"Stride     : {stride}"
    )

    print(
        f"Threshold  : {args.threshold}"
    )

    print(
        f"Experiments: {len(csv_files)}"
    )

    print()

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    print(
        f"{'Experiment':<30}"
        f"{'Windows':>9}"
        f"{'Anom':>8}"
        f"{'Prec':>9}"
        f"{'Recall':>9}"
        f"{'F1':>9}"
        f"{'Mean N':>11}"
        f"{'Mean A':>11}"
    )

    print("-" * 100)

    all_results = []

    # --------------------------------------------------------
    # Evaluate each experiment
    # --------------------------------------------------------

    for csv_path in csv_files:

        result = evaluate_experiment(
            model=model,
            csv_path=csv_path,
            mean=mean,
            std=std,
            window_size=window_size,
            stride=stride,
            device=device,
            threshold=args.threshold,
        )

        name = str(
            csv_path.relative_to(
                dataset_root
            )
        )

        all_results.append(
            result
        )

        print(
            f"{name:<30}"
            f"{result['windows']:>9}"
            f"{result['positive_windows']:>8}"
            f"{result['precision']:>9.4f}"
            f"{result['recall']:>9.4f}"
            f"{result['f1']:>9.4f}"
            f"{result['mean_score_normal']:>11.4f}"
            f"{result['mean_score_anomaly']:>11.4f}"
        )

    # --------------------------------------------------------
    # Macro-average across experiments
    # --------------------------------------------------------

    macro_precision = np.mean(
        [
            result["precision"]
            for result in all_results
        ]
    )

    macro_recall = np.mean(
        [
            result["recall"]
            for result in all_results
        ]
    )

    macro_f1 = np.mean(
        [
            result["f1"]
            for result in all_results
        ]
    )

    macro_accuracy = np.mean(
        [
            result["accuracy"]
            for result in all_results
        ]
    )

    print()
    print("=" * 100)
    print("MACRO-AVERAGE ACROSS EXPERIMENTS")
    print("=" * 100)

    print(
        f"Accuracy : {macro_accuracy:.4f}"
    )

    print(
        f"Precision: {macro_precision:.4f}"
    )

    print(
        f"Recall   : {macro_recall:.4f}"
    )

    print(
        f"F1       : {macro_f1:.4f}"
    )

    print()
    print(
        "Evaluation complete."
    )


if __name__ == "__main__":
    main()