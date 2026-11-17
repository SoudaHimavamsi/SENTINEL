import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .contracts import PredictionHistoryEvent


class PredictionHistory:
    """Thread-safe SQLite persistence for RUL prediction events."""

    def __init__(self, path: str | Path = "runs/rul_prediction_history.sqlite3"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            self.path, check_same_thread=False
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                engine_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                kind TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        self._connection.commit()

    def append(
        self,
        engine_id: int,
        kind: str,
        payload: dict[str, Any],
        timestamp: str,
    ) -> PredictionHistoryEvent:
        if int(engine_id) < 1:
            raise ValueError("engine_id must be positive.")
        if not kind:
            raise ValueError("kind must be non-empty.")
        with self._lock:
            cursor = self._connection.execute(
                """
                INSERT INTO prediction_events
                    (engine_id, timestamp, kind, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (int(engine_id), timestamp, kind, json.dumps(payload)),
            )
            self._connection.commit()
            return PredictionHistoryEvent(
                event_id=int(cursor.lastrowid),
                engine_id=int(engine_id),
                timestamp=timestamp,
                kind=kind,
                payload=payload,
            )

    def list(
        self,
        engine_id: int | None = None,
        limit: int = 100,
    ) -> list[PredictionHistoryEvent]:
        if limit < 1:
            raise ValueError("limit must be >= 1.")
        query = """
            SELECT event_id, engine_id, timestamp, kind, payload_json
            FROM prediction_events
        """
        params: list[Any] = []
        if engine_id is not None:
            query += " WHERE engine_id = ?"
            params.append(int(engine_id))
        query += " ORDER BY event_id DESC LIMIT ?"
        params.append(int(limit))
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [
            PredictionHistoryEvent(
                event_id=int(row["event_id"]),
                engine_id=int(row["engine_id"]),
                timestamp=row["timestamp"],
                kind=row["kind"],
                payload=json.loads(row["payload_json"]),
            )
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._connection.close()
