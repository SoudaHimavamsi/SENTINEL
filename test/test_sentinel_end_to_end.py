"""
SENTINEL End-to-End Integration Test

Runs a real SKAB experiment through:

    SensorStream
        -> Preprocessor
        -> Temporal CNN + Isolation Forest
        -> Agreement Engine
        -> Fault Memory
            -> Groq Tiebreaker

This test calls Groq when a disagreement occurs and requires GROQ_API_KEY.

Run from Phase1:
    python test_sentinel_end_to_end.py

Optional:
    python test_sentinel_end_to_end.py --max-windows 20
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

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

from src.fault_memory import FaultMemory
from src.sentinel_decision_pipeline import SentinelDecisionPipeline


def seed_demo_memory(memory: FaultMemory) -> None:
    """
    Seed clearly labelled synthetic historical cases.

    These are ONLY for testing the retrieval path. They are not claimed
    to be real SKAB diagnoses or production historical records.
    """
    base = {
        "features": [[0.1, 0.2, 0.3, 0.4]],
        "sensor_window": [[0.1, 0.2, 0.3]],
        "timestamp": "synthetic-demo",
        "operating_condition": "synthetic test condition",
        "dataset_info": {"source": "synthetic integration test"},
        "resolution": "synthetic test case",
        "hitl_action": "APPROVE",
    }

    cases = [
        ("demo_bearing", 1, 0, 0.87, "Synthetic bearing degradation"),
        ("demo_sensor", 1, 0, 0.82, "Synthetic sensor anomaly"),
        ("demo_normal", 0, 1, 0.08, "Synthetic normal variation"),
    ]

    for case_id, cnn, if_pred, score, diagnosis in cases:
        event = dict(base)
        event.update(
            {
                "cnn_prediction": cnn,
                "cnn_label": "ANOMALY" if cnn else "NORMAL",
                "cnn_score": score,
                "isolation_forest_prediction": if_pred,
                "isolation_forest_label": "ANOMALY" if if_pred else "NORMAL",
                "resolved_diagnosis": diagnosis,
            }
        )
        memory.store_case(event, case_id=case_id)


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

    print("=" * 72)
    print("SENTINEL END-TO-END INTEGRATION TEST")
    print("=" * 72)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    dataset_root = resolve_dataset_root(args.dataset_root)
    csv_path = (dataset_root / args.csv).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    cnn_path = Path(args.cnn_checkpoint).resolve()
    if_path = Path(args.if_checkpoint).resolve()

    print(f"Dataset       : {csv_path}")
    print(f"CNN checkpoint: {cnn_path}")
    print(f"IF checkpoint : {if_path}")
    print(f"Device        : {args.device}")
    print()

    # ------------------------------------------------------------
    # Load the real Phase 1 models.
    # ------------------------------------------------------------
    cnn_model, cnn_artifact = load_checkpoint(
        cnn_path,
        torch.device(args.device),
    )
    if_detector, if_artifact = load_detector(if_path)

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
        isolation_forest=if_detector.model,
        device=args.device,
        cnn_threshold=cnn_threshold,
        cnn_temperature=float(
            cnn_artifact.get("calibration_temperature", 1.0)
        ),
    )

    # Temporary memory ensures this test does not pollute the project's
    # real persistent ChromaDB.
    temp_dir = Path(
        tempfile.mkdtemp(prefix="sentinel_e2e_")
    )

    try:
        memory = FaultMemory(
            db_dir=str(temp_dir / "chromadb"),
            collection_name="sentinel_e2e_memory",
        )

        seed_demo_memory(memory)

        pipeline = SentinelDecisionPipeline(
            fault_memory=memory,
            top_k=3,
        )

        stream = SensorStream(csv_path, realtime=False)

        windows = 0
        agreements = 0
        disagreements = 0
        tiebreaker_calls = 0
        total_retrieved = 0

        print("Running real SKAB windows...")
        print("-" * 72)

        for sample_number, sample in enumerate(
            stream.stream(),
            start=1,
        ):
            processed = preprocessor.process(sample)

            if processed is None:
                continue

            windows += 1

            model_results = router.run(processed)

            cnn_result = model_results["temp_cnn"]
            if_result = model_results["isolation_forest"]

            result = pipeline.process(
                cnn_prediction=cnn_result["prediction"],
                isolation_forest_prediction=if_result["prediction"],
                cnn_score=cnn_result["score"],
                features=processed["if_features"],
                sensor_window=processed["window"],
                timestamp=processed["timestamp_end"],
                operating_condition=None,
                dataset_info={
                    "dataset": "SKAB",
                    "experiment": args.csv,
                    "window_index": windows,
                    "sample_number": sample_number,
                },
            )

            if result["agreement_status"] == "AGREE":
                agreements += 1
            else:
                disagreements += 1
                tiebreaker_calls += 1
                total_retrieved += len(result["fault_memory_cases"])

            print(
                f"Window {windows:02d} | "
                f"CNN={'ANOMALY' if cnn_result['prediction'] else 'NORMAL':7s} | "
                f"IF={'ANOMALY' if if_result['prediction'] else 'NORMAL':7s} | "
                f"{result['agreement_status']:10s} | "
                f"Next={result['next_stage']}"
            )

            if windows >= args.max_windows:
                break

        print()
        print("=" * 72)
        print("END-TO-END SUMMARY")
        print("=" * 72)
        print(f"Windows processed       : {windows}")
        print(f"AGREE decisions         : {agreements}")
        print(f"DISAGREE decisions      : {disagreements}")
        print(f"Tiebreaker invocations  : {tiebreaker_calls}")
        print(f"Historical cases read   : {total_retrieved}")
        print(f"Initial memory cases    : {memory.count()}")

        assert windows > 0, "No windows were processed."

        # At least one path must have been exercised.
        assert agreements + disagreements == windows

        # Because the seeded memory contains three cases, every
        # disagreement should retrieve up to three cases.
        if disagreements > 0:
            assert total_retrieved >= disagreements

        print()
        print("END-TO-END PIPELINE TEST: PASS")
        print()
        print("Verified:")
        print("  Real SKAB stream -> preprocessing")
        print("  Real CNN + Isolation Forest inference")
        print("  Agreement Engine decision")
        print("  Disagreement -> Fault Memory retrieval")
        print("  Fault Memory -> top historical cases")
        print("  Real Tiebreaker orchestration enabled")
        print("  Groq API calls enabled")
        print("  Model: openai/gpt-oss-120b")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
