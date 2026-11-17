from dataclasses import dataclass
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .data import add_training_rul, read_cmapss_file, read_official_test_rul

FD001_CONSTANT_SENSORS = {1, 5, 10, 16, 18, 19}

@dataclass
class PreparedData:
    train_frame: pd.DataFrame
    val_frame: pd.DataFrame
    test_frame: pd.DataFrame
    feature_columns: list[str]
    train_engine_ids: list[int]
    val_engine_ids: list[int]
    scaler: StandardScaler
    official_test_rul: np.ndarray

def constant_sensor_columns(train_df: pd.DataFrame) -> list[str]:
    """Return sensors constant across the supplied training rows."""
    sensors = [f"sensor_{i}" for i in range(1, 22)]
    return [column for column in sensors if train_df[column].nunique(dropna=False) <= 1]

def feature_columns_for_subset(
    train_df, subset, include_operating_settings=False, drop_constant_sensors=True
):
    subset = subset.upper()
    sensors = [f"sensor_{i}" for i in range(1, 22)]
    if drop_constant_sensors:
        if subset == "FD001":
            constant = {f"sensor_{i}" for i in FD001_CONSTANT_SENSORS}
        else:
            constant = set(constant_sensor_columns(train_df))
        sensors = [c for c in sensors if c not in constant]
    if include_operating_settings:
        return [f"setting_{i}" for i in range(1, 4)] + sensors
    return sensors

def split_engine_ids(train_df, val_fraction=0.2, seed=42):
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1.")
    ids = np.sort(train_df["unit_id"].unique())
    if len(ids) < 2:
        raise ValueError("At least two engines are required.")
    shuffled = np.random.default_rng(seed).permutation(ids)
    n_val = min(len(ids)-1, max(1, int(round(len(ids) * val_fraction))))
    val_ids = sorted(int(x) for x in shuffled[:n_val])
    train_ids = sorted(int(x) for x in shuffled[n_val:])
    if set(train_ids) & set(val_ids):
        raise RuntimeError("Engine leakage: train/validation IDs overlap.")
    return train_ids, val_ids

def prepare_frames(subset, raw_dir="data/C-MAPSS/raw", val_fraction=0.2, seed=42, rul_cap=125,
                   include_operating_settings=False, drop_constant_sensors=True):
    subset = subset.upper()
    raw_dir = Path(raw_dir)
    train = read_cmapss_file(raw_dir / f"train_{subset}.txt")
    test = read_cmapss_file(raw_dir / f"test_{subset}.txt")
    test_rul = read_official_test_rul(raw_dir / f"RUL_{subset}.txt")
    if len(test_rul) != test["unit_id"].nunique():
        raise ValueError(f"Official RUL labels ({len(test_rul)}) do not match test engines ({test['unit_id'].nunique()}).")
    labeled = add_training_rul(train, cap=rul_cap)
    train_ids, val_ids = split_engine_ids(labeled, val_fraction, seed)
    features = feature_columns_for_subset(train, subset, include_operating_settings, drop_constant_sensors)
    train_frame = labeled[labeled["unit_id"].isin(train_ids)].copy()
    val_frame = labeled[labeled["unit_id"].isin(val_ids)].copy()
    test_frame = test.copy()
    scaler = StandardScaler()
    scaler.fit(train_frame[features])
    for frame in (train_frame, val_frame, test_frame):
        scaled = scaler.transform(frame[features]).astype(np.float32)
        for i, col in enumerate(features):
            frame[col] = scaled[:, i]
    sort_cols = ["unit_id", "cycle"]
    return PreparedData(
        train_frame.sort_values(sort_cols).reset_index(drop=True),
        val_frame.sort_values(sort_cols).reset_index(drop=True),
        test_frame.sort_values(sort_cols).reset_index(drop=True),
        features, train_ids, val_ids, scaler, test_rul
    )

def make_windows(frame, feature_columns, window_size=30, target_column="rul", return_cycles=False):
    if window_size < 1:
        raise ValueError("window_size must be >= 1.")
    required = set(feature_columns + [target_column, "unit_id", "cycle"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    xs, ys, units, end_cycles = [], [], [], []
    for unit_id, group in frame.groupby("unit_id", sort=True):
        group = group.sort_values("cycle")
        features = group[feature_columns].to_numpy(dtype=np.float32)
        targets = group[target_column].to_numpy(dtype=np.float32)
        cycles = group["cycle"].to_numpy(dtype=np.int64)
        if not len(features):
            continue
        if len(features) < window_size:
            pad = np.repeat(features[:1], window_size-len(features), axis=0)
            xs.append(np.concatenate([pad, features], axis=0))
            ys.append(targets[-1])
            units.append(int(unit_id))
            end_cycles.append(int(cycles[-1]))
            continue
        for end in range(window_size, len(features)+1):
            xs.append(features[end-window_size:end])
            ys.append(targets[end-1])
            units.append(int(unit_id))
            end_cycles.append(int(cycles[end-1]))
    X = np.stack(xs).astype(np.float32) if xs else np.empty((0, window_size, len(feature_columns)), np.float32)
    y = np.asarray(ys, np.float32)
    u = np.asarray(units, np.int64)
    c = np.asarray(end_cycles, np.int64)
    return (X, y, u, c) if return_cycles else (X, y, u)

def make_test_windows(test_frame, feature_columns, official_test_rul, window_size=30):
    units = sorted(int(x) for x in test_frame["unit_id"].unique())
    if len(units) != len(official_test_rul):
        raise ValueError(f"Official RUL count {len(official_test_rul)} != test engine count {len(units)}.")
    xs = []
    for unit_id in units:
        group = test_frame[test_frame["unit_id"] == unit_id].sort_values("cycle")
        features = group[feature_columns].to_numpy(dtype=np.float32)
        if len(features) < window_size:
            features = np.concatenate([np.repeat(features[:1], window_size-len(features), axis=0), features], axis=0)
        xs.append(features[-window_size:])
    return np.stack(xs).astype(np.float32), np.asarray(official_test_rul, np.float32), np.asarray(units, np.int64)

def save_preprocessing_artifacts(prepared, output_dir="data/C-MAPSS/processed", subset="FD001",
                                 window_size=30, seed=42, rul_cap=125):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train, y_train, train_units, train_cycles = make_windows(
        prepared.train_frame, prepared.feature_columns, window_size, return_cycles=True)
    X_val, y_val, val_units, val_cycles = make_windows(
        prepared.val_frame, prepared.feature_columns, window_size, return_cycles=True)
    X_test, y_test, test_units = make_test_windows(
        prepared.test_frame, prepared.feature_columns, prepared.official_test_rul, window_size)
    np.savez_compressed(output_dir / f"{subset}_windows.npz",
        X_train=X_train, y_train=y_train, train_units=train_units, train_cycles=train_cycles,
        X_val=X_val, y_val=y_val, val_units=val_units, val_cycles=val_cycles,
        X_test=X_test, y_test=y_test, test_units=test_units)
    joblib.dump(prepared.scaler, output_dir / f"{subset}_scaler.joblib")
    manifest = {
        "subset": subset, "seed": seed, "rul_cap": rul_cap, "window_size": window_size,
        "feature_columns": prepared.feature_columns, "n_features": len(prepared.feature_columns),
        "excluded_constant_sensors": [
            f"sensor_{i}" for i in range(1, 22)
            if f"sensor_{i}" not in prepared.feature_columns
        ],
        "train_engine_ids": prepared.train_engine_ids, "validation_engine_ids": prepared.val_engine_ids,
        "train_windows_shape": list(X_train.shape), "validation_windows_shape": list(X_val.shape),
        "official_test_windows_shape": list(X_test.shape),
        "scaler_fit_on": "training engine rows only",
        "test_targets": "official uncapped final-cycle RUL labels",
        "validation_cycle_metadata": "actual end cycle stored for every train/validation window"
    }
    with (output_dir / f"{subset}_preprocessing_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
