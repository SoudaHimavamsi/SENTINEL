from src.fault_memory import FaultMemory
from src.sentinel_decision_pipeline import SentinelDecisionPipeline

memory = FaultMemory(db_dir="memory/chromadb")

pipeline = SentinelDecisionPipeline(fault_memory=memory)

event_result = pipeline.process(
    cnn_prediction=1,
    isolation_forest_prediction=0,
    cnn_score=0.198852,
    isolation_forest_score=0.073512,
    ground_truth={"anomaly": 0},
    dataset_info={"dataset": "SKAB", "file": "valve1/1.csv"},
    window_start=98,
    window_end=98,
)

print("\nAgreement:", event_result["agreement_status"])
print("Historical cases retrieved:", len(event_result["fault_memory_cases"]))
print("Groq recommendation:", event_result["tiebreaker"]["recommendation"])
print("Groq rationale:", event_result["tiebreaker"]["rationale"])

if event_result["agreement_status"] == "DISAGREE":
    result = pipeline.resolve_hitl(
        event_result["event"],
        tiebreaker_recommendation=event_result["tiebreaker"]["recommendation"],
        action="OVERRIDE",
        override_diagnosis="NORMAL",
        resolution="SKAB ground truth is NORMAL; CNN false positive, Isolation Forest agrees.",
        verification_status="VERIFIED",
        verification_source="SKAB ground truth for valve1/1.csv window 98",
    )
    print("\nHITL result:", result)
    print("Stored cases:", memory.count())
else:
    print("\nExpected disagreement was not produced; no case stored.")
