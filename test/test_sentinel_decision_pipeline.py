"""
Tests for SENTINEL Decision Pipeline.

These tests use a temporary ChromaDB database and an injected fake
Tiebreaker. No external LLM API is called.

Run:
    python test_sentinel_decision_pipeline.py
"""

import shutil
import tempfile
from pathlib import Path

from src.fault_memory import FaultMemory
from src.sentinel_decision_pipeline import SentinelDecisionPipeline
from src.tiebreaker_agent import TiebreakerResult


class FakeTiebreaker:
    def resolve(self, event, historical_cases):
        return TiebreakerResult(
            recommendation="UNCERTAIN",
            rationale="Offline structural test response.",
            provider="fake",
            model="test",
            historical_cases=historical_cases,
            raw_response='{"recommendation":"UNCERTAIN"}',
        )


def make_event_values():
    return {
        "cnn_prediction": 0,
        "isolation_forest_prediction": 1,
        "cnn_score": 0.10,
        "features": [[0.1, 0.2, 0.3, 0.4]],
        "sensor_window": [[0.1, 0.2, 0.3]],
        "timestamp": "2026-09-29T12:00:00",
        "operating_condition": "normal operating condition",
        "dataset_info": {
            "dataset": "SKAB",
            "experiment": "valve1/1.csv",
        },
    }


def seed_memory(memory):
    common = make_event_values()

    for case_id, diagnosis, cnn, if_pred in [
        ("historical_1", "Bearing degradation", 1, 0),
        ("historical_2", "Sensor anomaly", 1, 0),
        ("historical_3", "Normal operating variation", 0, 1),
    ]:
        event = dict(common)
        event["cnn_prediction"] = cnn
        event["isolation_forest_prediction"] = if_pred
        event["resolved_diagnosis"] = diagnosis
        event["resolution"] = "Resolved by HITL"
        event["hitl_action"] = "APPROVE"
        memory.store_case(event, case_id=case_id)


def main():
    temp_dir = Path(tempfile.mkdtemp(prefix="sentinel_pipeline_"))

    try:
        memory = FaultMemory(
            db_dir=str(temp_dir / "chromadb"),
            collection_name="pipeline_test_memory",
        )

        seed_memory(memory)
        assert memory.count() == 3
        print("PASS: seeded historical memory")

        pipeline = SentinelDecisionPipeline(
            fault_memory=memory,
            tiebreaker=FakeTiebreaker(),
            top_k=3,
        )

        # ----------------------------------------------------------
        # Agreement path
        # ----------------------------------------------------------
        result = pipeline.process(
            cnn_prediction=0,
            isolation_forest_prediction=0,
            cnn_score=0.05,
            **{
                "features": [[0.1, 0.2]],
                "sensor_window": [[0.1, 0.2]],
                "timestamp": "2026-09-29T12:10:00",
                "operating_condition": "normal",
                "dataset_info": {"dataset": "SKAB"},
            },
        )

        assert result["agreement_status"] == "AGREE"
        assert result["next_stage"] == "RUL"
        assert result["fault_memory_cases"] == []
        assert result["tiebreaker"] is None
        print("PASS: AGREE path bypasses Fault Memory and Tiebreaker")

        # ----------------------------------------------------------
        # Disagreement path
        # ----------------------------------------------------------
        result = pipeline.process(**make_event_values())

        assert result["agreement_status"] == "DISAGREE"
        assert result["next_stage"] == "HITL"
        assert len(result["fault_memory_cases"]) == 3

        tiebreaker = result["tiebreaker"]
        assert tiebreaker is not None
        assert tiebreaker["recommendation"] == "UNCERTAIN"
        assert tiebreaker["provider"] == "fake"

        print("PASS: DISAGREE path retrieves top-3 and reaches Tiebreaker")

        # ----------------------------------------------------------
        # Memory update after HITL resolution
        # ----------------------------------------------------------
        event = {
            **make_event_values(),
            "resolved_diagnosis": "Bearing degradation",
            "resolution": "Confirmed by human operator",
            "hitl_action": "APPROVE",
        }

        case_id = pipeline.store_resolved_case(
            event,
            resolved_diagnosis="Bearing degradation",
            resolution="Confirmed by human operator",
            hitl_action="APPROVE",
            case_id="new_resolved_case",
        )

        assert case_id == "new_resolved_case"
        assert memory.count() == 4
        print("PASS: resolved case stored back into Fault Memory")

        print("\nALL SENTINEL DECISION PIPELINE TESTS PASSED")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
