from src.hitl import HITLResolver
from src.fault_memory import FaultMemory
from src.sentinel_decision_pipeline import SentinelDecisionPipeline


def main():
    memory = FaultMemory(
        db_dir="memory/hitl_test_chromadb",
        collection_name="hitl_test_cases",
    )

    pipeline = SentinelDecisionPipeline(
        fault_memory=memory,
        top_k=3,
    )

    hitl = HITLResolver()

    event = {
        "cnn_prediction": 0,
        "cnn_label": "NORMAL",
        "cnn_score": 0.12,
        "isolation_forest_prediction": 1,
        "isolation_forest_label": "ANOMALY",
        "features": [0.2, 0.4, 0.6],
        "operating_condition": "normal",
        "dataset_info": {
            "source": "SKAB",
            "experiment": "valve1/1.csv",
        },
    }

    # Human reviews the Tiebreaker recommendation.
    hitl_result = hitl.resolve(
        tiebreaker_recommendation="ANOMALY",
        action="APPROVE",
        resolution="Human confirmed the suspected anomaly.",
    )

    # Store the human-resolved case back into Fault Memory.
    case_id = pipeline.store_resolved_case(
        event,
        resolved_diagnosis=hitl_result.resolved_diagnosis,
        resolution=hitl_result.resolution,
        hitl_action=hitl_result.action,
        case_id="hitl_test_case_001",
    )

    print("HITL action:", hitl_result.action)
    print("Resolved diagnosis:", hitl_result.resolved_diagnosis)
    print("Stored case ID:", case_id)
    print("Memory count:", memory.count())

    # Verify the stored case can be retrieved.
    matches = memory.search_similar_cases(event, top_k=1)

    assert len(matches) == 1
    assert matches[0]["case_id"] == "hitl_test_case_001"

    print("Retrieved resolved case:", matches[0]["case_id"])
    print()
    print("HITL -> Fault Memory test: PASS")


if __name__ == "__main__":
    main()