"""Batch inference and uncertainty review for the SENTINEL CLI."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from src.sentinel_decision_pipeline import SentinelDecisionPipeline


ALL_COLUMNS = [
    "window_index",
    "window_start",
    "window_end",
    "cnn_label",
    "cnn_prediction",
    "cnn_anomaly_probability",
    "cnn_normal_probability",
    "cnn_predicted_class_probability",
    "cnn_threshold",
    "cnn_threshold_rule",
    "cnn_score_definition",
    "if_label",
    "if_prediction",
    "if_decision_score",
    "if_score_samples",
    "if_offset",
    "if_score_method",
    "if_score_direction",
    "if_prediction_threshold",
    "if_threshold_rule",
    "agreement_status",
    "review_required",
    "uncertainty_reasons",
    "recommendation_status",
    "ai_recommendation",
    "ai_uncertainty",
    "ai_rationale",
    "historical_evidence_status",
    "historical_count",
    "processing_error",
    "ground_truth_anomaly",
    "ground_truth_changepoint",
]

ERROR_COLUMNS = [
    "window_index",
    "window_start",
    "window_end",
    "review_required",
    "uncertainty_reasons",
    "processing_error",
]


@dataclass(frozen=True)
class ReviewPolicy:
    """Explicit, detector-output-only uncertainty policy."""

    cnn_probability_margin: float = 0.0
    isolation_forest_score_margin: float = 0.0

    def __post_init__(self) -> None:
        if self.cnn_probability_margin < 0:
            raise ValueError("cnn_probability_margin must be non-negative.")
        if self.isolation_forest_score_margin < 0:
            raise ValueError(
                "isolation_forest_score_margin must be non-negative."
            )


def eligible_window_count(sample_count: int, window_size: int, stride: int) -> int:
    """Return the number of complete sliding windows; partial tails are excluded."""
    if sample_count < window_size:
        return 0
    return 1 + (sample_count - window_size) // stride


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, rows: Iterable[Mapping[str, Any]], columns: list[str]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: (
                        _json(row[column])
                        if isinstance(row.get(column), (dict, list, tuple))
                        else row.get(column, "")
                    )
                    for column in columns
                }
            )


def _review_reasons(
    cnn: Mapping[str, Any],
    isolation: Mapping[str, Any],
    *,
    policy: ReviewPolicy,
) -> list[str]:
    reasons: list[str] = []
    if int(cnn["prediction"]) != int(isolation["prediction"]):
        reasons.append("DETECTOR_DISAGREEMENT")

    probability = cnn.get("anomaly_probability", cnn.get("score"))
    threshold = cnn.get("threshold")
    if not _finite(probability) or not _finite(threshold):
        reasons.append("INVALID_CNN_OUTPUT")
    elif (
        policy.cnn_probability_margin > 0
        and abs(float(probability) - float(threshold))
        <= policy.cnn_probability_margin
    ):
        reasons.append("CNN_NEAR_THRESHOLD")

    score = isolation.get("decision_function")
    if_threshold = isolation.get("prediction_threshold")
    if not _finite(score):
        reasons.append("INVALID_ISOLATION_FOREST_SCORE")
    elif (
        policy.isolation_forest_score_margin > 0
        and _finite(if_threshold)
        and abs(float(score) - float(if_threshold))
        <= policy.isolation_forest_score_margin
    ):
        reasons.append("ISOLATION_FOREST_NEAR_THRESHOLD")

    return reasons


def _base_row(
    processed: Mapping[str, Any],
    cnn: Mapping[str, Any],
    isolation: Mapping[str, Any],
    *,
    evaluate_ground_truth: bool,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "window_index": processed["window_index"],
        "window_start": processed["timestamp_start"],
        "window_end": processed["timestamp_end"],
        "cnn_label": cnn.get("prediction_label"),
        "cnn_prediction": cnn.get("prediction"),
        "cnn_anomaly_probability": cnn.get("anomaly_probability", cnn.get("score")),
        "cnn_normal_probability": cnn.get("normal_probability"),
        "cnn_predicted_class_probability": cnn.get(
            "predicted_class_probability"
        ),
        "cnn_threshold": cnn.get("threshold"),
        "cnn_threshold_rule": "ANOMALY if P(ANOMALY) >= threshold",
        "cnn_score_definition": cnn.get("score_definition"),
        "if_label": "ANOMALY" if isolation.get("prediction") else "NORMAL",
        "if_prediction": isolation.get("prediction"),
        "if_decision_score": isolation.get("decision_function"),
        "if_score_samples": isolation.get("score_samples"),
        "if_offset": isolation.get("offset"),
        "if_score_method": isolation.get("score_method"),
        "if_score_direction": isolation.get("score_direction"),
        "if_prediction_threshold": isolation.get("prediction_threshold"),
        "if_threshold_rule": "ANOMALY when sklearn.predict() returns -1",
        "agreement_status": (
            "AGREE"
            if int(cnn["prediction"]) == int(isolation["prediction"])
            else "DISAGREE"
        ),
        "review_required": False,
        "uncertainty_reasons": [],
        "recommendation_status": "NOT_REQUESTED",
        "ai_recommendation": "",
        "ai_uncertainty": "",
        "ai_rationale": "",
        "historical_evidence_status": "NOT_REQUESTED",
        "historical_count": 0,
        "processing_error": "",
        "ground_truth_anomaly": "",
        "ground_truth_changepoint": "",
    }
    if evaluate_ground_truth:
        truth = processed.get("ground_truth") or {}
        row["ground_truth_anomaly"] = truth.get("anomaly", "")
        row["ground_truth_changepoint"] = truth.get("changepoint", "")
    return row


def _metrics(rows: list[dict[str, Any]], prediction_key: str, truth_key: str) -> dict[str, Any]:
    usable = [
        row
        for row in rows
        if str(row.get(truth_key, "")) in {"0", "1"}
        and str(row.get(prediction_key, "")) in {"0", "1"}
    ]
    if not usable:
        return {
            "sample_count": 0,
            "confusion_matrix": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "false_positive_rate": None,
        }

    y_true = np.asarray([int(row[truth_key]) for row in usable], dtype=np.int64)
    y_pred = np.asarray([int(row[prediction_key]) for row in usable], dtype=np.int64)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "sample_count": len(usable),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def _reasons(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if not value:
        return []
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return [str(value)]
    return parsed if isinstance(parsed, list) else [str(parsed)]


def _summary(
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    *,
    evaluate_ground_truth: bool,
    expected_complete_windows: int | None,
) -> dict[str, Any]:
    agreements = sum(row["agreement_status"] == "AGREE" for row in rows)
    disagreements = sum(row["agreement_status"] == "DISAGREE" for row in rows)
    uncertain = sum(str(row["review_required"]).lower() == "true" for row in rows)
    result: dict[str, Any] = {
        "evaluation_mode": bool(evaluate_ground_truth),
        "windows_successfully_evaluated": len(rows),
        "expected_complete_windows": expected_complete_windows,
        "detector_agreements": agreements,
        "detector_disagreements": disagreements,
        "uncertain_windows": uncertain,
        "processing_errors": len(errors)
        + sum(bool(row.get("processing_error")) for row in rows),
        "groq_requests": sum(
            row.get("recommendation_status") in {"COMPLETED", "FAILED"}
            for row in rows
        ),
        "groq_failures": sum(
            row.get("recommendation_status") == "FAILED" for row in rows
        ),
        "review_reasons": {},
        "anomaly_prevalence": None,
        "changepoint_prevalence": None,
    }
    for row in rows:
        for reason in _reasons(row.get("uncertainty_reasons")):
            result["review_reasons"][reason] = (
                result["review_reasons"].get(reason, 0) + 1
            )

    if evaluate_ground_truth:
        labeled = [
            row for row in rows if str(row["ground_truth_anomaly"]) in {"0", "1"}
        ]
        result["anomaly_prevalence"] = (
            sum(int(row["ground_truth_anomaly"]) for row in labeled) / len(labeled)
            if labeled
            else None
        )
        cp_labeled = [
            row
            for row in rows
            if str(row["ground_truth_changepoint"]) in {"0", "1"}
        ]
        result["changepoint_prevalence"] = (
            sum(int(row["ground_truth_changepoint"]) for row in cp_labeled)
            / len(cp_labeled)
            if cp_labeled
            else None
        )
        if_predictions = np.asarray(
            [int(row["if_prediction"]) for row in rows], dtype=np.int64
        )
        cnn_predictions = np.asarray(
            [int(row["cnn_prediction"]) for row in rows], dtype=np.int64
        )
        for row, cnn_prediction, if_prediction in zip(
            rows, cnn_predictions, if_predictions
        ):
            row["combined_or_prediction"] = int(cnn_prediction or if_prediction)
            row["combined_and_prediction"] = int(cnn_prediction and if_prediction)

        result["metrics"] = {
            "cnn_anomaly": _metrics(
                rows, "cnn_prediction", "ground_truth_anomaly"
            ),
            "isolation_forest_anomaly": _metrics(
                rows, "if_prediction", "ground_truth_anomaly"
            ),
            "combined_or_anomaly": _metrics(
                rows,
                "combined_or_prediction",
                "ground_truth_anomaly",
            ),
            "combined_and_anomaly": _metrics(
                rows,
                "combined_and_prediction",
                "ground_truth_anomaly",
            ),
            "changepoint": {
                "sample_count": len(cp_labeled),
                "detector_predictions_available": False,
                "note": "The current detectors predict anomaly, not changepoint.",
            },
        }
        scores = np.asarray(
            [float(row["if_decision_score"]) for row in rows
             if _finite(row.get("if_decision_score"))],
            dtype=np.float64,
        )
        if len(scores):
            def score_stats(values: np.ndarray) -> dict[str, Any]:
                return {
                    "count": int(len(values)),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "percentiles": {
                        str(p): float(np.percentile(values, p))
                        for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)
                    },
                    "fraction_below_zero": float(np.mean(values < 0)),
                    "fraction_below_configured_threshold": float(
                        np.mean(values < 0)
                    ),
                    "fraction_classified_anomalous": float(
                        np.mean(
                            np.asarray(
                                [
                                    int(row["if_prediction"])
                                    for row in rows
                                    if _finite(row.get("if_decision_score"))
                                ],
                                dtype=np.int64,
                            )
                            == 1
                        )
                    ),
                }

            result["isolation_forest_score_distribution"] = {
                "count": int(len(scores)),
                "minimum": float(scores.min()),
                "maximum": float(scores.max()),
                "mean": float(scores.mean()),
                "std": float(scores.std()),
                "percentiles": {
                    str(p): float(np.percentile(scores, p))
                    for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)
                },
                "fraction_below_zero": float(np.mean(scores < 0)),
                "fraction_below_configured_threshold": float(
                    np.mean(scores < 0)
                ),
                "fraction_classified_anomalous": float(
                    np.mean(
                        np.asarray(
                            [int(row["if_prediction"]) for row in rows],
                            dtype=np.int64,
                        ) == 1
                    )
                ),
            }
            result["isolation_forest_score_by_ground_truth"] = {
                str(label): score_stats(
                    np.asarray(
                        [
                            float(row["if_decision_score"])
                            for row in rows
                            if str(row.get("ground_truth_anomaly")) == str(label)
                            and _finite(row.get("if_decision_score"))
                        ],
                        dtype=np.float64,
                    )
                )
                for label in (0, 1)
                if any(
                    str(row.get("ground_truth_anomaly")) == str(label)
                    and _finite(row.get("if_decision_score"))
                    for row in rows
                )
            }
    else:
        result["metrics"] = None
    return result


def run_batch(
    *,
    stream: Any,
    preprocessor: Any,
    router: Any,
    pipeline: SentinelDecisionPipeline | None,
    output_dir: str | Path,
    max_windows: int | None,
    review_policy: ReviewPolicy,
    disable_groq: bool,
    evaluate_ground_truth: bool,
    resume: bool,
    dataset_info: Mapping[str, Any],
    progress_every: int = 100,
) -> dict[str, Any]:
    """Process all complete windows and persist deterministic exports incrementally."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    all_path = output_path / "all_windows.csv"
    uncertain_path = output_path / "uncertain_windows.csv"
    errors_path = output_path / "processing_errors.csv"
    summary_path = output_path / "evaluation_summary.json"
    expected_complete_windows = None
    try:
        expected_complete_windows = eligible_window_count(
            len(stream),
            int(preprocessor.window_size),
            int(preprocessor.stride),
        )
    except (AttributeError, TypeError):
        pass

    rows = _read_rows(all_path) if resume else []
    uncertain_rows = _read_rows(uncertain_path) if resume else []
    errors = _read_rows(errors_path) if resume else []
    completed_keys = {
        (str(row.get("window_index")), str(row.get("window_end")))
        for row in rows
    }
    completed_keys.update(
        (str(row.get("window_index")), str(row.get("window_end")))
        for row in errors
    )

    for sample in stream.stream():
        processed = preprocessor.process(sample)
        if processed is None:
            continue
        window_key = (
            str(processed["window_index"]),
            str(processed["timestamp_end"]),
        )
        if window_key in completed_keys:
            continue
        if max_windows is not None and len(rows) + len(errors) >= max_windows:
            break

        try:
            model_results = router.run(processed)
            cnn = model_results["temp_cnn"]
            isolation = model_results["isolation_forest"]
            row = _base_row(
                processed,
                cnn,
                isolation,
                evaluate_ground_truth=evaluate_ground_truth,
            )
            reasons = _review_reasons(cnn, isolation, policy=review_policy)
            row["uncertainty_reasons"] = reasons
            row["review_required"] = bool(reasons)

            if reasons and not disable_groq:
                if pipeline is None:
                    raise RuntimeError("Groq review pipeline is not configured.")
                try:
                    review = pipeline.process(
                        cnn_prediction=cnn["prediction"],
                        isolation_forest_prediction=isolation["prediction"],
                        cnn_score=cnn.get("score"),
                        isolation_forest_score=isolation.get("decision_function"),
                        cnn_evidence=cnn,
                        isolation_forest_evidence=isolation,
                        features=processed["if_features"],
                        sensor_window=processed["window"],
                        timestamp=processed["timestamp_end"],
                        window_start=processed["timestamp_start"],
                        window_end=processed["timestamp_end"],
                        ground_truth=(
                            processed["ground_truth"]
                            if evaluate_ground_truth
                            else None
                        ),
                        dataset_info=dict(dataset_info),
                        force_review=True,
                    )
                    tiebreaker = review.get("tiebreaker") or {}
                    row["recommendation_status"] = "COMPLETED"
                    row["ai_recommendation"] = tiebreaker.get(
                        "recommendation", ""
                    )
                    row["ai_uncertainty"] = tiebreaker.get("uncertainty", "")
                    row["ai_rationale"] = tiebreaker.get("rationale", "")
                    row["historical_evidence_status"] = review.get(
                        "historical_evidence_status", ""
                    )
                    row["historical_count"] = len(
                        review.get("fault_memory_cases", [])
                    )
                    if not tiebreaker.get("response_valid", True):
                        row["recommendation_status"] = "INVALID"
                        row["uncertainty_reasons"] = reasons + [
                            "INVALID_GROQ_RESPONSE"
                        ]
                    if row["historical_evidence_status"].startswith(
                        "INSUFFICIENT_HISTORICAL_EVIDENCE"
                    ):
                        row["uncertainty_reasons"] = reasons + [
                            row["historical_evidence_status"]
                        ]
                except Exception as exc:
                    row["recommendation_status"] = "FAILED"
                    row["processing_error"] = f"{type(exc).__name__}: {exc}"
            elif reasons:
                row["recommendation_status"] = "DISABLED"
            rows.append(row)
            if row["review_required"]:
                uncertain_rows.append(row)
        except Exception as exc:
            error = {
                "window_index": processed.get("window_index"),
                "window_start": processed.get("timestamp_start"),
                "window_end": processed.get("timestamp_end"),
                "review_required": True,
                "uncertainty_reasons": ["PROCESSING_ERROR"],
                "processing_error": f"{type(exc).__name__}: {exc}",
            }
            errors.append(error)
            uncertain_rows.append(error)

        completed_keys.add(window_key)
        rows.sort(key=lambda row: (int(row["window_index"]), str(row["window_end"])))
        uncertain_rows.sort(
            key=lambda row: (int(row["window_index"]), str(row["window_end"]))
        )
        errors.sort(key=lambda row: (int(row["window_index"]), str(row["window_end"])))
        _write_rows(all_path, rows, ALL_COLUMNS)
        _write_rows(uncertain_path, uncertain_rows, ALL_COLUMNS)
        _write_rows(errors_path, errors, ERROR_COLUMNS)
        summary = _summary(
            rows,
            errors,
            evaluate_ground_truth=evaluate_ground_truth,
            expected_complete_windows=expected_complete_windows,
        )
        summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")

        processed_count = len(rows) + len(errors)
        if progress_every > 0 and processed_count % progress_every == 0:
            print(
                f"Batch progress: processed={processed_count} "
                f"successful={len(rows)} errors={len(errors)}"
            )

    summary = _summary(
        rows,
        errors,
        evaluate_ground_truth=evaluate_ground_truth,
        expected_complete_windows=expected_complete_windows,
    )
    _write_rows(all_path, rows, ALL_COLUMNS)
    _write_rows(uncertain_path, uncertain_rows, ALL_COLUMNS)
    _write_rows(errors_path, errors, ERROR_COLUMNS)
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary
