import numpy as np
import pandas as pd
import pytest
from cmapss_rul.preprocessing import (
    constant_sensor_columns,
    feature_columns_for_subset,
    make_test_windows,
    make_windows,
    split_engine_ids,
)

def test_windows_do_not_cross_engines_and_targets_align():
    frame = pd.DataFrame({
        "unit_id": [1, 1, 1, 2, 2, 2], "cycle": [1, 2, 3, 1, 2, 3],
        "sensor_2": [10, 20, 30, 100, 200, 300], "rul": [2, 1, 0, 2, 1, 0]
    })
    X, y, units = make_windows(frame, ["sensor_2"], window_size=2)
    assert X.shape == (4, 2, 1)
    assert y.tolist() == [1.0, 0.0, 1.0, 0.0]
    assert units.tolist() == [1, 1, 2, 2]
    assert X[0, :, 0].tolist() == [10.0, 20.0]
    assert X[2, :, 0].tolist() == [100.0, 200.0]

def test_engine_split_is_deterministic_and_disjoint():
    frame = pd.DataFrame({"unit_id": np.repeat(np.arange(1, 11), 2)})
    train_ids, val_ids = split_engine_ids(frame, 0.2, 42)
    assert len(val_ids) == 2
    assert set(train_ids).isdisjoint(val_ids)
    assert train_ids == split_engine_ids(frame, 0.2, 42)[0]

def test_fd004_constant_sensors_are_discovered_from_training_data():
    frame = pd.DataFrame({
        "setting_1": [0.0, 1.0], "setting_2": [0.0, 1.0], "setting_3": [0.0, 1.0],
        **{f"sensor_{i}": [float(i), float(i)] for i in range(1, 22)},
    })
    frame["sensor_2"] = [1.0, 2.0]
    assert constant_sensor_columns(frame) == [f"sensor_{i}" for i in range(1, 22) if i != 2]
    features = feature_columns_for_subset(
        frame, "FD004", include_operating_settings=True, drop_constant_sensors=True
    )
    assert features[:3] == ["setting_1", "setting_2", "setting_3"]
    assert "sensor_2" in features
    assert len(features) == 4

def test_window_cycle_metadata_and_short_test_padding():
    frame = pd.DataFrame({
        "unit_id": [1, 1, 1], "cycle": [1, 2, 3],
        "sensor_2": [10.0, 20.0, 30.0], "rul": [2.0, 1.0, 0.0],
    })
    X, y, units, cycles = make_windows(
        frame, ["sensor_2"], window_size=2, return_cycles=True
    )
    assert cycles.tolist() == [2, 3]
    test_X, test_y, test_units = make_test_windows(
        frame.drop(columns="rul"), ["sensor_2"], np.array([7.0]), window_size=5
    )
    assert test_X.shape == (1, 5, 1)
    assert test_X[0, :, 0].tolist() == [10.0, 10.0, 10.0, 20.0, 30.0]
    assert test_y.tolist() == [7.0]
    assert test_units.tolist() == [1]

def test_official_test_label_count_must_match_engine_count():
    frame = pd.DataFrame({
        "unit_id": [1, 1, 2, 2], "cycle": [1, 2, 1, 2],
        "sensor_2": [1.0, 2.0, 3.0, 4.0],
    })
    with pytest.raises(ValueError, match="Official RUL count"):
        make_test_windows(frame, ["sensor_2"], np.array([1.0]), window_size=2)
