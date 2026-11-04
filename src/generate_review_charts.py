"""Generate the four evidence figures for the SENTINEL review.

This script does not call Groq and does not retrain models. It uses:

1. ``models/temp_cnn.pt`` training history (requires one checkpoint
   created after history persistence was added).
2. Real CNN and Isolation Forest scores on one SKAB experiment.
3. Existing fusion validation results.
4. The first real CNN/Isolation Forest disagreement on that experiment.

Run from the repository root:

    python -m src.generate_review_charts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from src.data_stream import SensorStream
from src.isolation_forest import load_detector
from src.preprocess import ModelRouter, Preprocessor
from src.temp_CNN import load_checkpoint


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SENTINEL Capstone Review 2 figures."
    )
    parser.add_argument("--dataset-root", default="data/SKAB")
    parser.add_argument("--csv", default="valve1/1.csv")
    parser.add_argument(
    "--cnn-checkpoint",
    default="models/temp_cnn_review.pt",
    )
    parser.add_argument(
        "--if-checkpoint",
        default="models/isolation_forest_local.joblib",
    )
    parser.add_argument(
        "--fusion-results",
        default="results/fusion_validation.csv",
    )
    parser.add_argument("--output-dir", default="results/review_charts")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--max-windows",
        type=int,
        default=0,
        help="Optional limit; 0 processes the selected experiment fully.",
    )
    return parser.parse_args()


def _load_inference(args: argparse.Namespace):
    device = torch.device(args.device)
    cnn, cnn_artifact = load_checkpoint(
        Path(args.cnn_checkpoint),
        device,
    )
    detector, if_artifact = load_detector(Path(args.if_checkpoint))

    cnn_norm = cnn_artifact["normalization"]
    if_norm = if_artifact["normalization"]
    mean = np.asarray(cnn_norm["mean"], dtype=np.float64)
    std = np.asarray(cnn_norm["std"], dtype=np.float64)
    if not (
        np.allclose(mean, np.asarray(if_norm["mean"]))
        and np.allclose(std, np.asarray(if_norm["std"]))
    ):
        raise RuntimeError(
            "CNN and Isolation Forest normalization statistics differ."
        )

    preprocessor = Preprocessor(
        mean=mean,
        std=std,
        window_size=int(cnn_artifact["window_size"]),
        stride=int(cnn_artifact["stride"]),
        device=args.device,
    )
    router = ModelRouter(
        temp_cnn=cnn,
        isolation_forest=detector.model,
        device=args.device,
        cnn_threshold=float(cnn_artifact.get("decision_threshold", 0.5)),
        cnn_temperature=float(
            cnn_artifact.get("calibration_temperature", 1.0)
        ),
    )
    return preprocessor, router, cnn_artifact


def _collect_windows(args: argparse.Namespace) -> pd.DataFrame:
    preprocessor, router, _ = _load_inference(args)
    csv_path = Path(args.dataset_root) / args.csv
    rows = []

    for sample in SensorStream(csv_path, realtime=False).stream():
        processed = preprocessor.process(sample)
        if processed is None:
            continue

        outputs = router.run(processed)
        cnn = outputs["temp_cnn"]
        isolation = outputs["isolation_forest"]
        rows.append(
            {
                "window": processed["window_index"],
                "timestamp": processed["timestamp_end"],
                "truth": processed["ground_truth"]["anomaly"],
                "cnn_score": cnn["score"],
                "cnn_prediction": cnn["prediction"],
                "if_decision": isolation["decision_function"],
                "if_prediction": isolation["prediction"],
            }
        )
        if args.max_windows and len(rows) >= args.max_windows:
            break

    if not rows:
        raise RuntimeError("No complete windows were generated.")

    return pd.DataFrame(rows)


def _plot_training_curve(checkpoint_path: Path, output_dir: Path) -> None:
    _, checkpoint = load_checkpoint(checkpoint_path, torch.device("cpu"))
    history = checkpoint.get("training_history", [])
    if not history:
        raise RuntimeError(
            "The CNN checkpoint has no training_history. Retrain once with "
            "src.temp_CNN.py after the history-persistence update."
        )

    frame = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(frame["epoch"], frame["train_loss"], label="Train loss")
    axes[0].plot(frame["epoch"], frame["val_loss"], label="Validation loss")
    axes[0].set_title("TempCNN Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(frame["epoch"], frame["train_f1"], label="Train F1")
    axes[1].plot(frame["epoch"], frame["val_f1"], label="Validation F1")
    axes[1].set_title("TempCNN F1 Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle("SENTINEL Temporal CNN Training / Validation")
    fig.tight_layout()
    fig.savefig(output_dir / "01_tempcnn_training_validation.png", dpi=180)
    plt.close(fig)


def _plot_timeline(frame: pd.DataFrame, output_dir: Path) -> None:
    x = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(x, frame["cnn_score"], label="TempCNN anomaly score")
    ax.plot(
        x,
        frame["if_prediction"],
        label="Isolation Forest anomaly decision",
        alpha=0.75,
    )
    truth = frame["truth"].to_numpy(dtype=int)
    ax.scatter(
        x[truth == 1],
        np.full((truth == 1).sum(), 1.04),
        marker="|",
        color="red",
        label="Ground-truth anomaly window",
    )
    ax.set_title("Representative SKAB Experiment Anomaly Timeline")
    ax.set_xlabel("Window index")
    ax.set_ylabel("Score / binary decision")
    ax.set_ylim(-0.05, 1.12)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "02_anomaly_score_timeline.png", dpi=180)
    plt.close(fig)


def _plot_metrics(results_path: Path, output_dir: Path) -> None:
    results = pd.read_csv(results_path)
    metrics = {
        "ROC-AUC": ["cnn_roc_auc", "if_roc_auc", "fusion_roc_auc"],
        "Average Precision": ["cnn_ap", "if_ap", "fusion_ap"],
        "F1": ["cnn_best_f1", "if_best_f1", "fusion_best_f1"],
        "Recall": ["cnn_recall", "if_recall", "fusion_recall"],
    }
    names = ["TempCNN", "Isolation Forest", "Fusion"]
    values = np.array(
        [
            [results[column].mean() for column in columns]
            for columns in metrics.values()
        ]
    )

    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.24
    positions = np.arange(len(metrics))
    for index, name in enumerate(names):
        ax.bar(
            positions + (index - 1) * width,
            values[:, index],
            width,
            label=name,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(list(metrics))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean score")
    ax.set_title("Preliminary SKAB Validation Comparison (7 Experiments)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "03_metric_comparison.png", dpi=180)
    plt.close(fig)


def _plot_disagreement(frame: pd.DataFrame, output_dir: Path) -> None:
    disagreements = frame[
        frame["cnn_prediction"] != frame["if_prediction"]
    ]
    if disagreements.empty:
        raise RuntimeError(
            "No CNN/Isolation Forest disagreement was found in this "
            "experiment. Choose another --csv."
        )

    row = disagreements.iloc[0]
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [
    f"TempCNN score\n(pred={int(row['cnn_prediction'])})",
    f"Isolation Forest\n(pred={int(row['if_prediction'])})",
    ]
    values = [float(row["cnn_score"]), float(row["if_prediction"])]
    bars = ax.bar(labels, values, color=["#2878b5", "#d95f02"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("CNN anomaly score / IF binary prediction")
    ax.set_title(
    "Example Disagreement: "
    f"CNN {'ANOMALY' if int(row['cnn_prediction']) == 1 else 'NORMAL'} "
    "vs Isolation Forest "
    f"{'ANOMALY' if int(row['if_prediction']) == 1 else 'NORMAL'}"
    )
    ax.text(
        0.02,
        0.96,
        (
            f"Window {int(row['window'])} | "
            f"CNN={int(row['cnn_prediction'])} | "
            f"IF={int(row['if_prediction'])}"
        ),
        transform=ax.transAxes,
        va="top",
    )
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03,
            f"{value:.3f}",
            ha="center",
        )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "04_disagreement_example.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = _args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_training_curve(Path(args.cnn_checkpoint), output_dir)
    frame = _collect_windows(args)
    frame.to_csv(output_dir / "window_scores.csv", index=False)
    _plot_timeline(frame, output_dir)
    _plot_metrics(Path(args.fusion_results), output_dir)
    _plot_disagreement(frame, output_dir)
    print(f"Created review figures in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
