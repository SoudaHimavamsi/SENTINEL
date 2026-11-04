"""
Tests for SENTINEL Fault Memory.

These tests use a temporary ChromaDB directory so they do not alter the
real project memory.

Run:
    python test_fault_memory.py

Dependencies:
    pip install sentence-transformers chromadb
"""

import shutil
import tempfile
from pathlib import Path

from src.fault_memory import FaultMemory


def make_event(
    cnn_prediction,
    if_prediction,
    diagnosis=None,
    timestamp="2026-09-29T10:00:00",
):
    return {
        "cnn_prediction": cnn_prediction,
        "cnn_label": "ANOMALY" if cnn_prediction else "NORMAL",
        "cnn_score": 0.87 if cnn_prediction else 0.08,
        "isolation_forest_prediction": if_prediction,
        "isolation_forest_label": "ANOMALY" if if_prediction else "NORMAL",
        "features": [
            [0.12, 0.21, 0.31, 0.41],
            [0.13, 0.22, 0.32, 0.42],
        ],
        "sensor_window": [
            [0.10, 0.20, 0.30],
            [0.11, 0.21, 0.31],
        ],
        "timestamp": timestamp,
        "operating_condition": "normal operating condition",
        "dataset_info": {
            "dataset": "SKAB",
            "experiment": "valve1/1.csv",
        },
        "resolved_diagnosis": diagnosis,
        "resolution": "HITL validated historical case"
        if diagnosis
        else None,
        "hitl_action": "APPROVE" if diagnosis else None,
    }


def main():
    temp_dir = Path(tempfile.mkdtemp(prefix="sentinel_fault_memory_"))

    try:
        memory = FaultMemory(
            db_dir=str(temp_dir / "chromadb"),
            collection_name="test_fault_memory",
        )

        # Store three resolved historical cases.
        memory.store_case(
            make_event(1, 0, "Bearing degradation"),
            case_id="case_bearing",
        )
        memory.store_case(
            make_event(1, 0, "Sensor anomaly"),
            case_id="case_sensor",
        )
        memory.store_case(
            make_event(0, 1, "Normal operating variation"),
            case_id="case_normal",
        )

        assert memory.count() == 3
        print("PASS: stored 3 historical cases")

        # Query a new disagreement and request exactly the top 3.
        current = make_event(
            1,
            0,
            diagnosis=None,
            timestamp="2026-09-29T11:00:00",
        )

        matches = memory.search_similar_cases(
            current,
            top_k=3,
        )

        assert len(matches) == 3
        assert all("case_id" in case for case in matches)
        assert all("distance" in case for case in matches)
        print("PASS: retrieved top-3 similar cases")

        # Verify persistence by opening the same directory again.
        memory_again = FaultMemory(
            db_dir=str(temp_dir / "chromadb"),
            collection_name="test_fault_memory",
        )

        assert memory_again.count() == 3
        print("PASS: persistent ChromaDB memory verified")

        print("\nALL FAULT MEMORY TESTS PASSED")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
