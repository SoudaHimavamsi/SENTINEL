"""Durable HITL review records for the SENTINEL API."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any


class ReviewStore:
    """SQLite-backed repository for pending and resolved detector disagreements."""

    @staticmethod
    def _dump(value: Any) -> str:
        def default(item: Any) -> Any:
            if isinstance(item, (datetime, date)):
                return item.isoformat()
            if isinstance(item, Path):
                return str(item)
            if hasattr(item, "tolist"):
                return item.tolist()
            if hasattr(item, "item"):
                return item.item()
            return str(item)

        return json.dumps(value, default=default)

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS hitl_review_cases (
                case_id TEXT PRIMARY KEY,
                event_key TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL,
                event_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                tiebreaker_json TEXT,
                history_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._connection.commit()

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "case_id": row["case_id"],
            "event": json.loads(row["event_json"]),
            "result": json.loads(row["result_json"]),
            "tiebreaker": (
                json.loads(row["tiebreaker_json"])
                if row["tiebreaker_json"]
                else None
            ),
            "status": row["status"],
            "tiebreaker_history": json.loads(row["history_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def load_all(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT case_id, event_json, result_json, tiebreaker_json,
                       status, history_json, created_at, updated_at
                FROM hitl_review_cases
                ORDER BY created_at ASC
                """
            ).fetchall()
        return {row["case_id"]: self._decode(row) for row in rows}

    def put_pending(
        self,
        *,
        case_id: str,
        event_key: str,
        event: dict[str, Any],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            existing = self._connection.execute(
                "SELECT * FROM hitl_review_cases WHERE event_key = ?",
                (event_key,),
            ).fetchone()
            if existing is not None:
                return self._decode(existing)
            self._connection.execute(
                """
                INSERT INTO hitl_review_cases
                    (case_id, event_key, status, event_json, result_json,
                     tiebreaker_json, history_json)
                VALUES (?, ?, 'AWAITING_REVIEW', ?, ?, NULL, '[]')
                """,
                (
                    case_id,
                    event_key,
                    self._dump(event),
                    self._dump(result),
                ),
            )
            self._connection.commit()
            row = self._connection.execute(
                "SELECT * FROM hitl_review_cases WHERE case_id = ?",
                (case_id,),
            ).fetchone()
        assert row is not None
        return self._decode(row)

    def update_tiebreaker(
        self,
        case_id: str,
        tiebreaker: dict[str, Any] | None,
        history_entry: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT history_json FROM hitl_review_cases WHERE case_id = ?",
                (case_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown review case: {case_id}")
            history = json.loads(row["history_json"])
            history.append(history_entry)
            self._connection.execute(
                """
                UPDATE hitl_review_cases
                SET tiebreaker_json = ?, history_json = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE case_id = ?
                """,
                (
                    self._dump(tiebreaker) if tiebreaker is not None else None,
                    self._dump(history),
                    case_id,
                ),
            )
            self._connection.commit()
        return self.get(case_id)

    def update_status(self, case_id: str, status: str) -> dict[str, Any]:
        with self._lock:
            cursor = self._connection.execute(
                """
                UPDATE hitl_review_cases
                SET status = ?, updated_at = CURRENT_TIMESTAMP
                WHERE case_id = ?
                """,
                (status, case_id),
            )
            self._connection.commit()
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown review case: {case_id}")
        return self.get(case_id)

    def get(self, case_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM hitl_review_cases WHERE case_id = ?",
                (case_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown review case: {case_id}")
        return self._decode(row)

    def close(self) -> None:
        with self._lock:
            self._connection.close()
