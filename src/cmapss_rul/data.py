from pathlib import Path
import numpy as np
import pandas as pd

# Official layout: unit, cycle, 3 operating settings, and 21 sensors.
COLUMN_NAMES = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def read_cmapss_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing dataset file: {path}. Download/extract NASA C-MAPSS and "
            "place the matching train/test/RUL files in data/C-MAPSS/raw/."
        )
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(f"{path} has {df.shape[1]} columns; expected 26.")
    df.columns = COLUMN_NAMES
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError(f"{path} contains missing values in columns: {bad}")
    if not np.isfinite(df.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{path} contains NaN or infinite values.")
    df["unit_id"] = df["unit_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    if (df["unit_id"] <= 0).any() or (df["cycle"] <= 0).any():
        raise ValueError(f"{path} has non-positive engine IDs or cycle numbers.")
    return df

def read_official_test_rul(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing official test RUL file: {path}")
    values = pd.read_csv(path, sep=r"\s+", header=None, engine="python").to_numpy().reshape(-1)
    values = values.astype(np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{path} contains invalid RUL values.")
    return values

def add_training_rul(train_df: pd.DataFrame, cap: int | None = 125) -> pd.DataFrame:
    # Attach cycle-level labels to complete run-to-failure trajectories.
    result = train_df.copy()
    max_cycle = result.groupby("unit_id")["cycle"].transform("max")
    result["rul_uncapped"] = max_cycle - result["cycle"]
    if cap is None:
        result["rul"] = result["rul_uncapped"]
    else:
        if cap <= 0:
            raise ValueError("RUL cap must be positive or None.")
        result["rul"] = result["rul_uncapped"].clip(upper=cap)
    return result

def summarize_engines(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("unit_id")["cycle"]
        .agg(first_cycle="min", last_cycle="max", n_rows="size")
        .reset_index()
    )
    summary["contiguous_from_cycle_1"] = (
        (summary["first_cycle"] == 1)
        & (summary["n_rows"] == summary["last_cycle"])
    )
    return summary
