from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SentinelPaths:
    root: Path
    anomaly_root: Path
    rul_root: Path
    rul_checkpoint: Path | None
    rul_manifest: Path | None
    rul_scaler: Path | None
    rul_history: Path

    @classmethod
    def from_workspace(cls, root: Path) -> "SentinelPaths":
        def configured_path(name: str, default: str) -> Path:
            return (root / os.getenv(name, default)).resolve()

        return cls(
            root=root.resolve(),
            anomaly_root=root.resolve(),
            rul_root=root.resolve(),
            rul_checkpoint=configured_path(
                "SENTINEL_RUL_CHECKPOINT",
                "runs/fd004_lstm_huber10_w50_seed42/best_model.pt",
            ),
            rul_manifest=configured_path(
                "SENTINEL_RUL_MANIFEST",
                "data/C-MAPSS/processed/fd004_seed42_w50/FD004_preprocessing_manifest.json",
            ),
            rul_scaler=configured_path(
                "SENTINEL_RUL_SCALER",
                "data/C-MAPSS/processed/fd004_seed42_w50/FD004_scaler.joblib",
            ),
            rul_history=(
                root
                / os.getenv(
                    "SENTINEL_RUL_HISTORY",
                    "runs/sentinel_rul_history.sqlite3",
                )
            ).resolve(),
        )
