from pathlib import Path
import json
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

from .data import add_training_rul, read_cmapss_file, read_official_test_rul, summarize_engines

def validate_subset(subset: str, raw_dir: str | Path, report_dir: str | Path,
                    rul_cap: int | None = 125) -> dict:
    subset = subset.upper()
    if subset not in {"FD001", "FD002", "FD003", "FD004"}:
        raise ValueError("subset must be FD001, FD002, FD003, or FD004")
    raw_dir, report_dir = Path(raw_dir), Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    train_path = raw_dir / f"train_{subset}.txt"
    test_path = raw_dir / f"test_{subset}.txt"
    rul_path = raw_dir / f"RUL_{subset}.txt"
    train = read_cmapss_file(train_path)
    test = read_cmapss_file(test_path)
    official_test_rul = read_official_test_rul(rul_path)
    train_summary = summarize_engines(train)
    test_summary = summarize_engines(test)
    train_cycle_unique = bool(
        train.groupby("unit_id")["cycle"].nunique().to_numpy().tolist()
        == train_summary["n_rows"].to_numpy().tolist()
    )
    test_cycle_unique = bool(
        test.groupby("unit_id")["cycle"].nunique().to_numpy().tolist()
        == test_summary["n_rows"].to_numpy().tolist()
    )
    test_ids_unique = bool(
        len(set(test["unit_id"].unique())) == test["unit_id"].nunique()
    )

    checks = {
        "train_has_26_columns": len(train.columns) == 26,
        "test_has_26_columns": len(test.columns) == 26,
        "train_trajectories_contiguous_from_cycle_1": bool(train_summary["contiguous_from_cycle_1"].all()),
        "test_trajectories_contiguous_from_cycle_1": bool(test_summary["contiguous_from_cycle_1"].all()),
        "train_cycle_numbers_unique_per_engine": train_cycle_unique,
        "test_cycle_numbers_unique_per_engine": test_cycle_unique,
        "test_engine_ids_unique": test_ids_unique,
        "official_rul_count_matches_test_engines": len(official_test_rul) == len(test_summary),
        "all_numeric_values_finite": bool(
            np.isfinite(train.select_dtypes(include=[np.number]).to_numpy()).all()
            and np.isfinite(test.select_dtypes(include=[np.number]).to_numpy()).all()
        ),
    }
    if not checks["official_rul_count_matches_test_engines"]:
        raise ValueError(
            f"{subset}: official RUL rows ({len(official_test_rul)}) do not match "
            f"test engine count ({len(test_summary)})."
        )
    if not all(checks[name] for name in (
        "train_trajectories_contiguous_from_cycle_1",
        "test_trajectories_contiguous_from_cycle_1",
        "train_cycle_numbers_unique_per_engine",
        "test_cycle_numbers_unique_per_engine",
        "test_engine_ids_unique",
    )):
        raise ValueError("A trajectory does not start at cycle 1 with one row per cycle; inspect raw files.")

    train_labeled = add_training_rul(train, cap=rul_cap)
    # Official RUL labels correspond to test engines ordered by unit ID in benchmark files.
    test_summary = test_summary.sort_values("unit_id").reset_index(drop=True)
    test_summary["official_rul_at_last_cycle"] = official_test_rul
    test_summary["implied_total_life"] = test_summary["last_cycle"] + test_summary["official_rul_at_last_cycle"]

    sensor_cols = [c for c in train.columns if c.startswith("sensor_")]
    train[sensor_cols].agg(["min", "max", "mean", "std"]).T.to_csv(
        report_dir / f"{subset}_train_sensor_stats.csv", index_label="sensor"
    )
    train_summary.to_csv(report_dir / f"{subset}_train_engine_summary.csv", index=False)
    test_summary.to_csv(report_dir / f"{subset}_test_engine_summary.csv", index=False)
    train_labeled.head(100).to_csv(report_dir / f"{subset}_train_labeled_preview.csv", index=False)

    report = {
        "subset": subset,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "rul_cap": rul_cap,
        "files": {"train": str(train_path), "test": str(test_path), "official_test_rul": str(rul_path)},
        "shapes": {
            "train_rows": int(len(train)), "train_engines": int(train["unit_id"].nunique()),
            "test_rows": int(len(test)), "test_engines": int(test["unit_id"].nunique()),
            "columns_per_row": int(train.shape[1]),
        },
        "cycle_ranges": {
            "train_min": int(train["cycle"].min()), "train_max": int(train["cycle"].max()),
            "test_min": int(test["cycle"].min()), "test_max": int(test["cycle"].max()),
        },
        "label_summary": {
            "uncapped_train_rul_min": int(train_labeled["rul_uncapped"].min()),
            "uncapped_train_rul_max": int(train_labeled["rul_uncapped"].max()),
            "training_target_min": int(train_labeled["rul"].min()),
            "training_target_max": int(train_labeled["rul"].max()),
            "official_test_rul_min": float(official_test_rul.min()),
            "official_test_rul_max": float(official_test_rul.max()),
        },
        "operating_settings": {
            column: {
                "train_min": float(train[column].min()),
                "train_max": float(train[column].max()),
                "test_min": float(test[column].min()),
                "test_max": float(test[column].max()),
            }
            for column in ("setting_1", "setting_2", "setting_3")
        },
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "notes": [
            "No scaler is fitted in this phase.",
            "Official test RUL labels are joined only for validation/reporting.",
            "Engine IDs are identifiers, not model features.",
            "Training labels assume training trajectories are complete run-to-failure trajectories."
        ],
    }
    with (report_dir / f"{subset}_validation.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
