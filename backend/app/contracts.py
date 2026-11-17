from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class SensorEnvelope:
    """Dataset-neutral correlation envelope; model schemas remain dataset-specific."""

    asset_id: str
    timestamp: str
    source_dataset: str
    sensor_values: Mapping[str, float]
    sequence_id: str | None = None
    operating_conditions: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if not self.asset_id.strip():
            raise ValueError("asset_id must be non-empty.")
        if not self.timestamp.strip():
            raise ValueError("timestamp must be non-empty.")
        if not self.source_dataset.strip():
            raise ValueError("source_dataset must be non-empty.")
        if not self.sensor_values:
            raise ValueError("sensor_values must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "timestamp": self.timestamp,
            "source_dataset": self.source_dataset,
            "sensor_values": dict(self.sensor_values),
            "sequence_id": self.sequence_id,
            "operating_conditions": (
                dict(self.operating_conditions)
                if self.operating_conditions is not None
                else None
            ),
        }
