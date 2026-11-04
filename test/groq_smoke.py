"""Minimal opt-in Groq smoke test for the restored chat-completions path."""

from __future__ import annotations

import os

from src.tiebreaker_agent import TiebreakerAgent


def main() -> None:
    if not os.getenv("GROQ_API_KEY"):
        print("SKIPPED: GROQ_API_KEY is not configured.")
        return

    event = {
        "cnn_prediction": 1,
        "cnn_label": "ANOMALY",
        "cnn_score": 0.2996269464,
        "cnn_evidence": {
            "anomaly_probability": 0.2996269464,
            "normal_probability": 0.7003730536,
            "predicted_class_probability": 0.7003730536,
            "threshold": 0.205,
        },
        "isolation_forest_prediction": 0,
        "isolation_forest_label": "NORMAL",
        "isolation_forest_score": 0.0988087571,
        "isolation_forest_evidence": {
            "decision_function": 0.0988087571,
            "prediction_threshold": 0.0,
            "score_method": "sklearn.decision_function",
            "score_direction": "lower_is_more_anomalous",
        },
        "timestamp": "smoke-test",
        "dataset_info": {"dataset": "SKAB", "experiment": "smoke"},
    }
    result = TiebreakerAgent().resolve(event, [])
    if not result.response_valid:
        raise AssertionError(
            "Groq returned content, but SENTINEL rejected it: "
            f"status={result.response_status} "
            f"validation_error={result.validation_error} "
            f"finish_reason={result.finish_reason!r} "
            f"response_length={result.response_length}"
        )
    assert result.recommendation in {"ANOMALY", "NORMAL", "UNCERTAIN"}
    assert result.rationale.strip()
    assert result.detector_predictions == {
        "cnn": "ANOMALY",
        "isolation_forest": "NORMAL",
    }
    print(
        "PASS: Groq smoke request succeeded "
        f"model={result.model} status={result.response_status} "
        f"finish_reason={result.finish_reason!r}"
    )


if __name__ == "__main__":
    main()
