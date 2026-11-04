"""
SENTINEL Phase 1 -> Agreement Engine integration.

This script uses the REAL Phase 1 interfaces:
    SensorStream -> Preprocessor -> ModelRouter -> AgreementEngine

It loads the existing checkpoints and does not modify:
    data_stream.py
    preprocess.py
    temp_CNN.py
    isolation_forest.py

Run from the Phase1 directory:

    python test_agreement_integration.py

Optional:
    python test_agreement_integration.py --csv valve1/1.csv --max-windows 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.agreement_engine import AgreementEngine
from src.data_stream import SensorStream
from src.isolation_forest import load_detector
from src.preprocess import (
    ModelRouter,
    Preprocessor,
    calculate_statistics,
    find_csv_files,
    resolve_dataset_root,
)
from src.temp_CNN import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data/SKAB")
    parser.add_argument("--csv", default="valve1/1.csv")
    parser.add_argument("--cnn-checkpoint", default="models/temp_cnn.pt")
    parser.add_argument(
        "--if-checkpoint",
        default="models/isolation_forest_local.joblib",
    )
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-windows", type=int, default=10)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    print("=" * 70)
    print("SENTINEL AGREEMENT ENGINE INTEGRATION TEST")
    print("=" * 70)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    device = torch.device(args.device)

    dataset_root = resolve_dataset_root(args.dataset_root)
    csv_path = (dataset_root / args.csv).resolve()
    cnn_path = Path(args.cnn_checkpoint).resolve()
    if_path = Path(args.if_checkpoint).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found:\n{csv_path}")
    if not cnn_path.exists():
        raise FileNotFoundError(f"CNN checkpoint not found:\n{cnn_path}")
    if not if_path.exists():
        raise FileNotFoundError(f"IF checkpoint not found:\n{if_path}")

    # ------------------------------------------------------------
    # Load the existing trained models.
    # ------------------------------------------------------------
    print(f"Dataset root : {dataset_root}")
    print(f"Experiment   : {csv_path}")
    print(f"CNN model    : {cnn_path}")
    print(f"IF model     : {if_path}")
    print(f"Device       : {device}")

    cnn_model, cnn_artifact = load_checkpoint(
        cnn_path,
        device,
    )

    if_detector, if_artifact = load_detector(if_path)

    # ModelRouter expects a fitted sklearn IsolationForest object,
    # not the wrapper returned by load_detector().
    isolation_forest_model = if_detector.model

    cnn_threshold = float(
        cnn_artifact.get("decision_threshold", 0.5)
    )

    normalization = cnn_artifact["normalization"]
    mean = np.asarray(normalization["mean"], dtype=np.float64)
    std = np.asarray(normalization["std"], dtype=np.float64)
    if not (
        np.allclose(mean, np.asarray(if_artifact["normalization"]["mean"]))
        and np.allclose(std, np.asarray(if_artifact["normalization"]["std"]))
    ):
        raise RuntimeError(
            "CNN and Isolation Forest artifacts contain different "
            "normalization statistics."
        )

    preprocessor = Preprocessor(
        mean=mean,
        std=std,
        window_size=int(cnn_artifact["window_size"]),
        stride=int(cnn_artifact["stride"]),
        device=args.device,
    )

    router = ModelRouter(
        temp_cnn=cnn_model,
        isolation_forest=isolation_forest_model,
        device=args.device,
        cnn_threshold=cnn_threshold,
        cnn_temperature=float(
            cnn_artifact.get("calibration_temperature", 1.0)
        ),
    )

    agreement_engine = AgreementEngine()

    print()
    print("Normalization source: saved model artifacts")
    print(f"CNN decision threshold: {cnn_threshold:.3f}")
    print()

    # ------------------------------------------------------------
    # Stream windows and run the complete detector -> agreement path.
    # ------------------------------------------------------------
    stream = SensorStream(
        csv_path,
        realtime=False,
    )

    windows_seen = 0
    agreements = 0
    disagreements = 0

    for sample_number, sample in enumerate(
        stream.stream(),
        start=1,
    ):
        processed = preprocessor.process(sample)

        if processed is None:
            continue

        windows_seen += 1

        model_results = router.run(processed)

        cnn_result = model_results["temp_cnn"]
        if_result = model_results["isolation_forest"]

        agreement = agreement_engine.compare(
            cnn_prediction=cnn_result["prediction"],
            isolation_forest_prediction=if_result["prediction"],
            cnn_score=cnn_result["score"],
            features=processed["if_features"],
            sensor_window=processed["window"],
            timestamp=processed["timestamp_end"],
            dataset_info={
                "csv": str(csv_path),
                "window_index": windows_seen,
                "sample_number": sample_number,
            },
        )

        if agreement.is_agreement:
            agreements += 1
        else:
            disagreements += 1

        print("-" * 70)
        print(f"WINDOW {windows_seen}")
        print(f"Time              : {processed['timestamp_start']} -> "
              f"{processed['timestamp_end']}")
        print(
            f"CNN               : "
            f"{cnn_result['prediction']} "
            f"({'ANOMALY' if cnn_result['prediction'] else 'NORMAL'})"
        )
        print(f"CNN score         : {cnn_result['score']:.6f}")
        print(
            f"Isolation Forest  : "
            f"{if_result['prediction']} "
            f"({'ANOMALY' if if_result['prediction'] else 'NORMAL'})"
        )
        print(
            f"IF decision score : "
            f"{if_result['decision_function']:.6f}"
        )
        print(f"Agreement         : {agreement.status}")

        if agreement.is_disagreement:
            print("Disagreement event: CREATED")
        else:
            print("Disagreement event: NOT CREATED")

        if windows_seen >= args.max_windows:
            break

    print()
    print("=" * 70)
    print("INTEGRATION SUMMARY")
    print("=" * 70)
    print(f"Windows processed : {windows_seen}")
    print(f"Agreements        : {agreements}")
    print(f"Disagreements     : {disagreements}")

    if windows_seen == 0:
        raise RuntimeError("No complete windows were produced.")

    print()
    print("Agreement Engine integration: PASS")
    print()
    print("NOTE:")
    print("  AGREE -> later pipeline can continue automatically.")
    print("  DISAGREE -> event is ready for Fault Memory.")
    print("  Fault Memory/Tiebreaker are NOT called by this test yet.")


if __name__ == "__main__":
    main()
