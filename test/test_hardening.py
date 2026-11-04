"""Regression tests for SENTINEL evidence and review hardening."""

from __future__ import annotations

import numpy as np
import torch

from src.fault_memory import FaultMemory
from src.hitl import HITLResolver
from src.isolation_forest import windows_to_features
from src.preprocess import ModelRouter, Preprocessor
from src.tiebreaker_agent import TiebreakerAgent


class ConstantLogitModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def to(self, _device):
        return self

    def eval(self):
        return self

    def __call__(self, inputs):
        return torch.full((inputs.shape[0],), self.value)


class NonFiniteLogitModel(ConstantLogitModel):
    def __init__(self) -> None:
        super().__init__(0.0)

    def __call__(self, inputs):
        return torch.full((inputs.shape[0],), float("nan"))


class FakeIsolationForest:
    offset_ = np.asarray([-0.1])

    def predict(self, _features):
        return np.asarray([-1])

    def decision_function(self, _features):
        return np.asarray([-0.2])


def main() -> None:
    cnn_router = ModelRouter(
        temp_cnn=ConstantLogitModel(np.log(0.8 / 0.2)),
        cnn_threshold=0.5,
    )
    cnn_result = cnn_router.run_temp_cnn(torch.zeros((1, 8, 60)))
    assert cnn_result["prediction_label"] == "ANOMALY"
    assert np.isclose(cnn_result["anomaly_probability"], 0.8)
    assert np.isclose(cnn_result["normal_probability"], 0.2)
    assert np.isclose(cnn_result["predicted_class_probability"], 0.8)
    assert cnn_result["score_definition"] == "sigmoid(calibrated_logit)=P(ANOMALY)"

    try:
        ModelRouter(temp_cnn=NonFiniteLogitModel()).run_temp_cnn(
            torch.zeros((1, 8, 60))
        )
    except ValueError as exc:
        assert "non-finite" in str(exc)
    else:
        raise AssertionError("Non-finite CNN output was accepted.")

    if_result = ModelRouter(
        isolation_forest=FakeIsolationForest()
    ).run_isolation_forest(np.zeros((1, 32), dtype=np.float32))
    assert if_result["prediction"] == 1
    assert if_result["score_method"] == "sklearn.decision_function"
    assert if_result["score_direction"] == "lower_is_more_anomalous"
    assert if_result["score_is_probability"] is False
    assert if_result["prediction_threshold"] == 0.0
    assert if_result["offset"] == -0.1

    normalized = np.arange(60 * 8, dtype=np.float32).reshape(60, 8)
    expected_features = windows_to_features(normalized.T[None, ...])
    actual_features = Preprocessor.extract_iforest_features(normalized)
    assert np.array_equal(actual_features, expected_features)

    cases = [
        {
            "distance": 0.0,
            "exact_match": True,
            "evidence_quality": "LOW_QUALITY_UNVERIFIED",
        }
    ]
    assert (
        FaultMemory.evidence_status(cases)
        == "INSUFFICIENT_HISTORICAL_EVIDENCE_EXACT_DUPLICATES"
    )
    assert FaultMemory.evidence_status([]) == "INSUFFICIENT_HISTORICAL_EVIDENCE"

    parsed = TiebreakerAgent._parse_response(
        '{"recommendation":"UNCERTAIN",'
        '"detector_predictions":{"cnn":"ANOMALY","isolation_forest":"NORMAL"},'
        '"rationale":"conflicting evidence",'
        '"uncertainty":"HIGH",'
        '"historical_evidence_status":"INSUFFICIENT_HISTORICAL_EVIDENCE",'
        '"evidence_references":["current.detector"]}'
    )
    assert parsed["response_valid"] is True
    assert parsed["uncertainty"] == "HIGH"
    mismatch = TiebreakerAgent._parse_response(
        '{"recommendation":"ANOMALY",'
        '"detector_predictions":{"cnn":"ANOMALY","isolation_forest":"ANOMALY"},'
        '"rationale":"both detectors agree",'
        '"uncertainty":"LOW"}',
        expected_detector_predictions={
            "cnn": "ANOMALY",
            "isolation_forest": "NORMAL",
        },
    )
    assert mismatch["recommendation"] == "UNCERTAIN"
    assert mismatch["response_valid"] is False
    extra = TiebreakerAgent._parse_response(
        '{"recommendation":"UNCERTAIN",'
        '"detector_predictions":{"cnn":"ANOMALY","isolation_forest":"NORMAL"},'
        '"rationale":"conflicting evidence",'
        '"uncertainty":"HIGH",'
        '"historical_evidence_status":"INSUFFICIENT_HISTORICAL_EVIDENCE",'
        '"evidence_references":[],"unexpected":"value"}'
    )
    assert extra["response_valid"] is False
    assert parsed["evidence_references"] == ["current.detector"]

    resolver = HITLResolver()
    try:
        resolver.resolve(
            tiebreaker_recommendation="ANOMALY",
            action="OVERRIDE",
            override_diagnosis="NORMAL",
        )
    except ValueError as exc:
        assert "rationale" in str(exc)
    else:
        raise AssertionError("OVERRIDE without rationale was accepted.")

    escalated = resolver.resolve(
        tiebreaker_recommendation="ANOMALY",
        action="ESCALATE",
    )
    assert escalated.resolved_diagnosis is None
    assert escalated.requires_follow_up is True

    print("ALL SENTINEL HARDENING TESTS PASSED")


if __name__ == "__main__":
    main()
