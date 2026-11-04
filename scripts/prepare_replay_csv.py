import json
from pathlib import Path

import pandas as pd

from cmapss_rul.data import read_cmapss_file

ROOT = Path(".")
RAW = ROOT / "data/C-MAPSS/raw"
PROCESSED = ROOT / "data/C-MAPSS/processed"
OUTPUT = ROOT / "data/replay"

OUTPUT.mkdir(parents=True, exist_ok=True)

for subset, data_dir in [
    ("FD001", "fd001_seed42_w50_uncapped"),
    ("FD004", "fd004_seed42_w50"),
]:
    manifest_path = PROCESSED / data_dir / f"{subset}_preprocessing_manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text())
    features = manifest["feature_columns"]

    frame = read_cmapss_file(RAW / f"test_{subset}.txt")

    frame = frame[["unit_id", "cycle"] + features].copy()
    frame.rename(columns={"unit_id": "engine_id"}, inplace=True)

    frame["timestamp"] = frame["cycle"].map(
        lambda cycle: f"2026-01-01T00:{int(cycle) % 60:02d}:00Z"
    )

    # Replay rows must be chronological within each engine.
    frame.sort_values(["engine_id", "cycle"], inplace=True)

    output_path = OUTPUT / f"{subset}_replay.csv"
    frame[["engine_id", "timestamp"] + features].to_csv(
        output_path, index=False
    )

    print(f"\n{subset}")
    print("Features:", len(features))
    print("Rows:", len(frame))
    print("Engines:", frame["engine_id"].nunique())
    print("Output:", output_path)
    print("Columns:", list(frame.columns))
