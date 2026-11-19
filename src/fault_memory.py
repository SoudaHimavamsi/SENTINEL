"""
SENTINEL Fault Fingerprinting Memory

Design basis:
    - Local sentence-transformers embedding model
    - Local persistent ChromaDB vector store
    - Store disagreement/resolved cases as fault fingerprints
    - Retrieve top-3 similar historical cases

This module is deliberately independent of the CNN, Isolation Forest,
and Tiebreaker implementations. The Agreement Engine can pass its
disagreement event directly to FaultMemory.search_similar_cases().

Install dependencies in the Phase1 virtual environment:

    pip install sentence-transformers chromadb
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_DB_DIR = "memory/chromadb"
DEFAULT_COLLECTION = "sentinel_fault_memory"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class FaultMemory:
    """Persistent local memory for SENTINEL fault/disagreement cases."""

    def __init__(
        self,
        db_dir: str = DEFAULT_DB_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Fault Memory requires chromadb and sentence-transformers. "
                "Install them with: "
                "pip install sentence-transformers chromadb"
            ) from exc

        self._chromadb = chromadb
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_model_name = embedding_model
        self.embedder = SentenceTransformer(embedding_model, local_files_only=True)

        self.client = chromadb.PersistentClient(path=str(self.db_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "SENTINEL fault fingerprint memory"},
        )

    # ------------------------------------------------------------------
    # Fault fingerprint creation
    # ------------------------------------------------------------------
    @staticmethod
    def _label(prediction: Any) -> str:
        try:
            return "ANOMALY" if int(prediction) == 1 else "NORMAL"
        except (TypeError, ValueError):
            return str(prediction)

    @staticmethod
    def _safe_json(value: Any) -> str:
        """Convert numpy/tensor/date-like values into JSON-safe text."""
        if value is None:
            return "None"

        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()

        if hasattr(value, "tolist"):
            value = value.tolist()

        if isinstance(value, dict):
            return json.dumps(
                {str(k): FaultMemory._jsonable(v) for k, v in value.items()},
                sort_keys=True,
            )

        return json.dumps(FaultMemory._jsonable(value), sort_keys=True)

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, dict):
            return {str(k): FaultMemory._jsonable(v) for k, v in value.items()}

        if isinstance(value, (list, tuple)):
            return [FaultMemory._jsonable(v) for v in value]

        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass

        if hasattr(value, "tolist"):
            try:
                return value.tolist()
            except Exception:
                pass

        return str(value)

    def create_fingerprint(self, event: Dict[str, Any]) -> str:
        """
        Create the searchable textual fingerprint for a disagreement event.

        The sensor window and extracted features are included as compact
        serialized context. The same event remains separately available
        as metadata when it is stored.
        """
        cnn_prediction = event.get("cnn_prediction")
        if_prediction = event.get("isolation_forest_prediction")

        parts = [
            "SENTINEL fault/disagreement case",
            f"CNN decision: {self._label(cnn_prediction)}",
            f"CNN score: {event.get('cnn_score')}",
            f"Isolation Forest decision: {self._label(if_prediction)}",
            f"Isolation Forest label: {event.get('isolation_forest_label')}",
            f"Timestamp: {event.get('timestamp')}",
            f"Operating condition: {event.get('operating_condition')}",
            f"Dataset information: {self._safe_json(event.get('dataset_info'))}",
            f"Extracted features: {self._safe_json(event.get('features'))}",
            f"Sensor window: {self._safe_json(event.get('sensor_window'))}",
        ]

        # Include the resolved diagnosis when this is a resolved historical
        # case, so future searches can retrieve useful precedent.
        if event.get("resolved_diagnosis") is not None:
            parts.append(
                f"Resolved diagnosis: {event['resolved_diagnosis']}"
            )

        if event.get("resolution") is not None:
            parts.append(f"Resolution: {event['resolution']}")

        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------
    def store_case(
        self,
        event: Dict[str, Any],
        *,
        case_id: Optional[str] = None,
    ) -> str:
        """
        Store a case/fault fingerprint in persistent ChromaDB.

        A resolved case can contain:
            resolved_diagnosis
            resolution
            hitl_action

        Those fields are preserved in metadata for future retrieval.
        """
        if case_id is None:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
            case_id = f"case_{timestamp}"

        fingerprint = self.create_fingerprint(event)

        metadata = {
            "case_status": (
                "RESOLVED"
                if event.get("hitl_action") in {"APPROVE", "OVERRIDE"}
                else "UNRESOLVED"
            ),
            "cnn_prediction": str(event.get("cnn_prediction")),
            "cnn_label": self._label(event.get("cnn_prediction")),
            "cnn_score": str(event.get("cnn_score")),
            "isolation_forest_prediction": str(
                event.get("isolation_forest_prediction")
            ),
            "isolation_forest_label": self._label(
                event.get("isolation_forest_prediction")
            ),
            "timestamp": str(event.get("timestamp")),
            "operating_condition": str(
                event.get("operating_condition")
            ),
            "dataset_info": self._safe_json(event.get("dataset_info")),
            "resolved_diagnosis": str(
                event.get("resolved_diagnosis", "")
            ),
            "resolution": str(event.get("resolution", "")),
            "hitl_action": str(event.get("hitl_action", "")),
            "ai_recommendation": str(event.get("ai_recommendation", "")),
            "human_rationale": str(event.get("human_rationale", "")),
            "verification_status": str(
                event.get("verification_status", "UNVERIFIED")
            ),
            "verification_source": str(
                event.get("verification_source", "")
            ),
            "retrieval_eligible": str(
                event.get("retrieval_eligible", "true")
            ).lower(),
            "feature_schema": str(
                event.get(
                    "feature_schema",
                    "normalized_window_stats_v1",
                )
            ),
        }

        embedding = self.embedder.encode(
            fingerprint,
            normalize_embeddings=True,
        ).tolist()

        self.collection.upsert(
            ids=[case_id],
            documents=[fingerprint],
            embeddings=[embedding],
            metadatas=[metadata],
        )

        return case_id

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search_similar_cases(
        self,
        event: Dict[str, Any],
        *,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Return the top-k most similar historical cases."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        count = self.collection.count()
        if count == 0:
            return []

        fingerprint = self.create_fingerprint(event)

        embedding = self.embedder.encode(
            fingerprint,
            normalize_embeddings=True,
        ).tolist()

        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=count,
            include=["documents", "metadatas", "distances"],
        )

        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        query_identity = {
            "timestamp": str(event.get("timestamp")),
            "dataset_info": self._safe_json(event.get("dataset_info")),
            "cnn_prediction": str(event.get("cnn_prediction")),
            "cnn_score": str(event.get("cnn_score")),
            "isolation_forest_prediction": str(
                event.get("isolation_forest_prediction")
            ),
        }

        cases: List[Dict[str, Any]] = []

        for i, case_id in enumerate(ids):
            metadata = metadatas[i] if i < len(metadatas) else {}
            if str(metadata.get("retrieval_eligible", "true")).lower() == "false":
                continue
            historical_text = " ".join(
                str(metadata.get(key, "")).lower()
                for key in ("case_id", "dataset_info", "resolution", "human_rationale")
            )
            if any(
                marker in historical_text
                for marker in ("synthetic", "test incident", "integration test")
            ):
                continue
            case_status = metadata.get("case_status")
            legacy_action = metadata.get("hitl_action")
            if case_status != "RESOLVED" and legacy_action not in {
                "APPROVE",
                "OVERRIDE",
            }:
                continue
            cases.append(
                {
                    "case_id": case_id,
                    "document": documents[i] if i < len(documents) else None,
                    "metadata": metadata,
                    "distance": (
                        distances[i] if i < len(distances) else None
                    ),
                    "similarity_metric": "chroma_distance",
                    "evidence_quality": self._evidence_quality(metadata),
                    "exact_match": (
                        documents[i] == fingerprint
                        if i < len(documents)
                        else False
                    ) or all(
                        str(metadata.get(key)) == value
                        for key, value in query_identity.items()
                    ),
                }
            )

        return cases[:top_k]

    @staticmethod
    def _evidence_quality(metadata: Dict[str, Any]) -> str:
        status = str(metadata.get("verification_status", "UNVERIFIED")).upper()
        rationale = str(
            metadata.get("human_rationale", metadata.get("resolution", ""))
        ).strip()
        if status == "VERIFIED" and rationale:
            return "VERIFIED"
        if rationale and not rationale.lower().startswith(("test", "this is")):
            return "HUMAN_RECORDED_UNVERIFIED"
        return "LOW_QUALITY_UNVERIFIED"

    @classmethod
    def evidence_status(cls, cases: List[Dict[str, Any]]) -> str:
        if not cases:
            return "INSUFFICIENT_HISTORICAL_EVIDENCE"
        if all(case.get("exact_match", False) for case in cases):
            return "INSUFFICIENT_HISTORICAL_EVIDENCE_EXACT_DUPLICATES"
        if any(
            case.get("evidence_quality") == "VERIFIED"
            for case in cases
        ):
            return "SUPPORTED_BY_VERIFIED_HISTORY"
        return "INSUFFICIENT_HISTORICAL_EVIDENCE"

    def count(self) -> int:
        """Return the number of stored historical cases."""
        return self.collection.count()
