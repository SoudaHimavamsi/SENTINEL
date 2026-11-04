"""SENTINEL review runner for Points 1-12.

Run from the repository root:

    python main.py

The runner uses the real SKAB stream, saved model artifacts, ChromaDB
fault memory, Groq Tiebreaker, and interactive HITL review. It never
calls a provider for agreement cases.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dotenv import load_dotenv
from src.data_stream import SensorStream
from src.batch_review import ReviewPolicy, run_batch
from src.fault_memory import FaultMemory
from src.hitl import VALID_ACTIONS, VALID_DIAGNOSES
from src.isolation_forest import load_detector
from src.preprocess import ModelRouter, Preprocessor
from src.sentinel_decision_pipeline import SentinelDecisionPipeline
from src.temp_CNN import load_checkpoint

load_dotenv()

def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SENTINEL Points 1-12 review pipeline."
    )
    parser.add_argument("--dataset-root", default="data/SKAB")
    parser.add_argument("--csv", default="valve1/1.csv")
    parser.add_argument("--cnn-checkpoint", default="models/temp_cnn.pt")
    parser.add_argument(
        "--if-checkpoint",
        default="models/isolation_forest_local.joblib",
    )
    parser.add_argument("--memory-dir", default="memory/chromadb")
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Optional debugging limit. Batch mode defaults to all complete windows.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process every eligible complete window and export batch results.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/sentinel_batch",
        help="Batch export directory.",
    )
    parser.add_argument(
        "--disable-groq",
        action="store_true",
        help="Do detector-only batch evaluation without Groq review calls.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a batch from existing output files without duplicating windows.",
    )
    parser.add_argument(
        "--review-cnn-margin",
        type=float,
        default=0.0,
        help="Flag CNN probabilities within this distance of its threshold.",
    )
    parser.add_argument(
        "--review-if-margin",
        type=float,
        default=0.0,
        help="Flag IF decision scores within this distance of its native threshold.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print batch progress every N processed windows; 0 disables progress.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--cnn-temperature",
        type=float,
        default=None,
        help="Optional fitted CNN temperature; defaults to artifact metadata.",
    )
    parser.add_argument(
        "--evaluate-ground-truth",
        action="store_true",
        help="Include SKAB window annotations in the report for offline evaluation.",
    )
    parser.add_argument(
        "--continuous-review",
        action="store_true",
        help="Review every disagreement until the CSV ends or Ctrl+C is pressed.",
    )
    return parser.parse_args()


def _case_line(case: dict[str, Any]) -> str:
    metadata = case.get("metadata") or {}
    return (
        f"  {case.get('case_id')} | distance={case.get('distance')!r} | "
        f"diagnosis={metadata.get('resolved_diagnosis', '')} | "
        f"resolution={metadata.get('resolution', '')}"
    )


def _print_report(result: dict[str, Any]) -> None:
    event = result["event"]
    report = result["tiebreaker"]
    print("\n" + "=" * 80)
    print("SENTINEL TIEBREAKER REPORT - HUMAN REVIEW REQUIRED")
    print("=" * 80)
    print(f"Timestamp              : {event.get('timestamp')}")
    print(f"Window                 : {event.get('window_start')} -> {event.get('window_end')}")
    cnn = event.get("cnn_evidence") or {}
    isolation = event.get("isolation_forest_evidence") or {}
    print(f"MODEL_PREDICTION CNN   : {event.get('cnn_label')}")
    print(f"CNN probabilities      : {cnn.get('probabilities')}")
    print(f"CNN predicted prob.    : {cnn.get('predicted_class_probability', event.get('cnn_score'))}")
    print(f"CNN threshold          : {cnn.get('threshold')}")
    print(f"IF MODEL_PREDICTION    : {event.get('isolation_forest_label')}")
    print(f"IF score method        : {isolation.get('score_method', 'sklearn.decision_function')}")
    print(f"IF score (not prob.)   : {event.get('isolation_forest_score')}")
    print(f"IF threshold           : {isolation.get('prediction_threshold')}")
    print(f"Agent provider         : {report.get('provider')}")
    print(f"Agent model            : {report.get('model')}")
    print(f"AI_RECOMMENDATION      : {report.get('recommendation')}")
    print(f"Groq detector labels    : {report.get('detector_predictions')}")
    print(f"Groq response valid     : {report.get('response_valid')}")
    print(f"Groq response status    : {report.get('response_status')}")
    print(f"Groq finish reason      : {report.get('finish_reason')}")
    print(f"Groq response length    : {report.get('response_length')}")
    print(f"Groq usage              : {report.get('usage')}")
    print(f"Groq validation status  : {report.get('validation_error')}")
    print(f"AI uncertainty         : {report.get('uncertainty')}")
    print(f"Agent rationale        : {report.get('rationale')}")
    print(f"Historical evidence    : {result.get('historical_evidence_status')}")
    print("Historical cases       :")
    for case in result["fault_memory_cases"]:
        print(_case_line(case))
    print("=" * 80)
    if event.get("ground_truth") is not None:
        print(f"VERIFIED_GROUND_TRUTH  : {event.get('ground_truth')}")


def _prompt_hitl(recommendation: str) -> tuple[str, str | None, str | None]:
    actions = "/".join(sorted(VALID_ACTIONS))
    while True:
        action = input(f"Human action [{actions}]: ").strip().upper()
        if action in VALID_ACTIONS:
            break
        print(f"Invalid action. Choose one of: {actions}")

    override = None
    if action == "OVERRIDE":
        diagnoses = "/".join(sorted(VALID_DIAGNOSES))
        while True:
            override = input(f"Override diagnosis [{diagnoses}]: ").strip().upper()
            if override in VALID_DIAGNOSES:
                break
            print(f"Invalid diagnosis. Choose one of: {diagnoses}")

    resolution = input("Resolution (optional): ").strip() or None
    return action, override, resolution


def _build_pipeline(
    args: argparse.Namespace,
    *,
    require_groq: bool,
) -> tuple[SensorStream, Preprocessor, ModelRouter, SentinelDecisionPipeline | None]:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if require_groq and not os.getenv("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Set it before running main.py."
        )

    dataset_root = Path(args.dataset_root).resolve()
    csv_path = (dataset_root / args.csv).resolve()
    device = torch.device(args.device)
    cnn_model, cnn_artifact = load_checkpoint(
        Path(args.cnn_checkpoint).resolve(),
        device,
    )
    if_detector, if_artifact = load_detector(
        Path(args.if_checkpoint).resolve()
    )

    cnn_norm = cnn_artifact["normalization"]
    if_norm = if_artifact["normalization"]
    mean = np.asarray(cnn_norm["mean"], dtype=np.float64)
    std = np.asarray(cnn_norm["std"], dtype=np.float64)
    if not (
        np.allclose(mean, np.asarray(if_norm["mean"]))
        and np.allclose(std, np.asarray(if_norm["std"]))
    ):
        raise RuntimeError(
            "CNN and Isolation Forest artifacts contain different "
            "normalization statistics."
        )

    temperature = args.cnn_temperature
    if temperature is None:
        temperature = float(cnn_artifact.get("calibration_temperature", 1.0))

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
        cnn_threshold=float(cnn_artifact.get("decision_threshold", 0.5)),
        cnn_temperature=temperature,
    )
    pipeline = None
    if require_groq:
        memory = FaultMemory(db_dir=args.memory_dir)
        pipeline = SentinelDecisionPipeline(fault_memory=memory, top_k=3)
    return SensorStream(csv_path, realtime=False), preprocessor, router, pipeline


def main() -> None:
    args = _args()
    if args.max_windows is not None and args.max_windows < 1:
        raise ValueError("--max-windows must be at least 1.")

    if args.review_cnn_margin < 0 or args.review_if_margin < 0:
        raise ValueError("Review margins must be non-negative.")

    if args.batch:
        stream, preprocessor, router, pipeline = _build_pipeline(
            args,
            require_groq=not args.disable_groq,
        )
        summary = run_batch(
            stream=stream,
            preprocessor=preprocessor,
            router=router,
            pipeline=pipeline,
            output_dir=args.output_dir,
            max_windows=args.max_windows,
            review_policy=ReviewPolicy(
                cnn_probability_margin=args.review_cnn_margin,
                isolation_forest_score_margin=args.review_if_margin,
            ),
            disable_groq=args.disable_groq,
            evaluate_ground_truth=args.evaluate_ground_truth,
            resume=args.resume,
            dataset_info={
                "dataset": "SKAB",
                "experiment": args.csv,
            },
            progress_every=args.progress_every,
        )
        print(json.dumps(summary, indent=2, default=str))
        print(f"Batch exports: {Path(args.output_dir).resolve()}")
        return

    if args.max_windows is None and not args.continuous_review:
        args.max_windows = 10
    stream, preprocessor, router, pipeline = _build_pipeline(
        args,
        require_groq=True,
    )
    assert pipeline is not None
    agreements = 0
    disagreements = 0

    print("SENTINEL Points 1-12 review pipeline")
    print(f"Dataset: {args.dataset_root}/{args.csv}")
    print("Tiebreaker: Groq")

    try:
        for sample in stream.stream():
            processed = preprocessor.process(sample)
            if processed is None:
                continue

            model_results = router.run(processed)
            cnn = model_results["temp_cnn"]
            isolation = model_results["isolation_forest"]
            result = pipeline.process(
                cnn_prediction=cnn["prediction"],
                isolation_forest_prediction=isolation["prediction"],
                cnn_score=cnn["score"],
                isolation_forest_score=isolation["decision_function"],
                cnn_evidence=cnn,
                isolation_forest_evidence=isolation,
                features=processed["if_features"],
                sensor_window=processed["window"],
                timestamp=processed["timestamp_end"],
                window_start=processed["timestamp_start"],
                window_end=processed["timestamp_end"],
                ground_truth=(
                    processed["ground_truth"]
                    if args.evaluate_ground_truth
                    else None
                ),
                dataset_info={
                    "dataset": "SKAB",
                    "experiment": args.csv,
                    "window_index": processed["window_index"],
                },
            )

            if result["agreement_status"] == "AGREE":
                agreements += 1
            else:
                disagreements += 1
                _print_report(result)
                recommendation = result["tiebreaker"]["recommendation"]
                action, override, resolution = _prompt_hitl(recommendation)
                human_result = pipeline.resolve_hitl(
                    result["event"],
                    tiebreaker_recommendation=recommendation,
                    action=action,
                    override_diagnosis=override,
                    resolution=resolution,
                )
                print("\nFinal human decision")
                print(f"Action: {human_result['action']}")
                print(f"Diagnosis: {human_result['resolved_diagnosis']}")
                print(f"Resolution: {human_result['resolution']}")
                print(f"Stored case ID: {human_result['case_id']}")
                print(f"Requires follow-up: {human_result['requires_follow_up']}")
                if not args.continuous_review:
                    break

            if args.max_windows is not None and agreements + disagreements >= args.max_windows:
                break
    except KeyboardInterrupt:
        print("\nReview interrupted by Ctrl+C; completed decisions were preserved.")

    print(f"Windows checked: {agreements + disagreements}")
    print(f"Agreements: {agreements}")
    print(f"Disagreements: {disagreements}")


if __name__ == "__main__":
    main()
