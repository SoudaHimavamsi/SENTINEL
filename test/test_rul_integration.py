import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pytest
from src.api_server import (
    api_status,
    api_experiments,
    rul_status,
    rul_replay_fd004,
    rul_simulation_reset,
    rul_simulation_step,
    rul_replay,
    rul_history,
    RULSimulationStepRequest,
    RULObservationRequest,
    RULReplayRequest,
)


def test_api_status():
    """Verify existing SKAB status endpoint still works."""
    st = api_status()
    assert "running" in st
    assert "cnn_threshold" in st


def test_api_experiments():
    """Verify existing SKAB experiments endpoint works."""
    exp = api_experiments()
    assert "experiments" in exp
    assert len(exp["experiments"]) > 0


def test_rul_status():
    """Verify RUL status endpoint returns ready and expected metadata."""
    rst = rul_status()
    assert rst["status"] == "ready"
    assert rst["available"] is True
    assert rst["metadata"]["dataset"] == "C-MAPSS FD004"
    assert rst["metadata"]["window_size"] == 50
    assert rst["metadata"]["rul_cap"] == 125.0
    assert len(rst["metadata"]["feature_names"]) == 24


def test_rul_replay_catalog_all():
    """Verify replay catalog endpoint returns available engines and observations."""
    cat = rul_replay_fd004()
    assert cat["dataset"] == "C-MAPSS"
    assert cat["filename"] == "FD004_replay.csv"
    assert len(cat["engine_ids"]) > 0
    assert 1 in cat["engine_ids"]
    assert len(cat["observations"]) > 0
    assert len(cat["feature_names"]) == 24


def test_rul_replay_catalog_single_engine():
    """Verify filtering replay catalog by engine_id."""
    cat = rul_replay_fd004(engine_id=1)
    assert cat["engine_id"] == 1
    assert all(obs["sequence_id"] == "1" for obs in cat["observations"])
    assert len(cat["observations"]) > 0


def test_rul_simulation_reset():
    """Verify simulation reset clears rolling window for an engine."""
    res = rul_simulation_reset(engine_id=1)
    assert res["ok"] is True
    assert res["engine_id"] == 1


def test_rul_simulation_reset_invalid_engine():
    """Verify simulation reset rejects invalid engine_id (<= 0)."""
    with pytest.raises(Exception):
        rul_simulation_reset(engine_id=0)


def test_rul_simulation_step_and_history():
    """Verify simulation step ingests observation, tracks rolling window, and returns predictions."""
    rul_simulation_reset(engine_id=1)
    cat = rul_replay_fd004(engine_id=1)
    observations = cat["observations"]

    # Step 1: Ingest first observation
    step_res = rul_simulation_step(
        RULSimulationStepRequest(
            engine_id=1,
            observation=RULObservationRequest(**observations[0]),
            horizon=5,
            mc_samples=5,
        )
    )
    assert "predictions" in step_res or "predicted_rul" in step_res

    # Ingest up to 50 observations so the rolling window is full
    for obs in observations[1:50]:
        final_step = rul_simulation_step(
            RULSimulationStepRequest(
                engine_id=1,
                observation=RULObservationRequest(**obs),
                horizon=5,
                mc_samples=5,
            )
        )

    assert "predictions" in final_step
    assert len(final_step["predictions"]) == 5
    assert "uncertainty" in final_step

    # Check history
    hist = rul_history(engine_id=1, limit=10)
    assert isinstance(hist, list)
    assert len(hist) > 0


def test_rul_bulk_replay():
    """Verify bulk replay processes observations and infers at final row."""
    cat = rul_replay_fd004(engine_id=1)
    bulk_obs = [RULObservationRequest(**o) for o in cat["observations"][:50]]
    res = rul_replay(
        RULReplayRequest(
            engine_id=1,
            observations=bulk_obs,
            horizon=5,
            mc_samples=5,
        )
    )
    assert "predictions" in res or "predicted_rul" in res


def test_rul_rejects_skab_dataset():
    """Verify that RUL observe rejects SKAB observations."""
    with pytest.raises(Exception) as excinfo:
        rul_simulation_step(
            RULSimulationStepRequest(
                engine_id=1,
                observation=RULObservationRequest(
                    asset_id="1",
                    timestamp="2026-01-01",
                    source_dataset="SKAB",
                    sensor_values={"Accelerometer1RMS": 1.0},
                ),
            )
        )
    assert "C-MAPSS" in str(excinfo.value)


def test_rul_rejects_invalid_features():
    """Verify that RUL observe rejects invalid or missing C-MAPSS feature schema."""
    with pytest.raises(Exception) as excinfo:
        rul_simulation_step(
            RULSimulationStepRequest(
                engine_id=1,
                observation=RULObservationRequest(
                    asset_id="1",
                    timestamp="2026-01-01",
                    source_dataset="C-MAPSS",
                    sensor_values={"setting_1": 1.0},
                ),
            )
        )
    assert "mismatch" in str(excinfo.value).lower()
