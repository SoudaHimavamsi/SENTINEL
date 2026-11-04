"""
SENTINEL Decision Pipeline

Connects the three completed components:

    Agreement Engine
          |
      DISAGREE
          |
      Fault Memory
          |
       top-3 cases
          |
      Tiebreaker
          |
      recommendation

The TiebreakerAgent is invoked on demand for disagreement cases.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import hashlib
import json

from src.agreement_engine import AgreementEngine, AgreementResult
from src.fault_memory import FaultMemory
from src.tiebreaker_agent import TiebreakerAgent
from src.hitl import HITLResolver

class SentinelDecisionPipeline:
    """Agreement -> Fault Memory -> Tiebreaker orchestration."""

    def __init__(
        self,
        *,
        fault_memory: FaultMemory,
        tiebreaker: Optional[TiebreakerAgent] = None,
        top_k: int = 3,
    ) -> None:
        self.agreement_engine = AgreementEngine()
        self.fault_memory = fault_memory
        self.tiebreaker = tiebreaker or TiebreakerAgent()
        self.top_k = top_k
        self.hitl = HITLResolver()

    def process(
        self,
        *,
        cnn_prediction: Any,
        isolation_forest_prediction: Any,
        cnn_score: Optional[float] = None,
        isolation_forest_score: Optional[float] = None,
        features: Any = None,
        sensor_window: Any = None,
        timestamp: Any = None,
        operating_condition: Any = None,
        dataset_info: Any = None,
        cnn_evidence: Optional[Dict[str, Any]] = None,
        isolation_forest_evidence: Optional[Dict[str, Any]] = None,
        ground_truth: Optional[Dict[str, Any]] = None,
        window_start: Any = None,
        window_end: Any = None,
        force_review: bool = False,
        invoke_tiebreaker: bool = True,
    ) -> Dict[str, Any]:
        """
        Process one detector output pair.

        AGREE:
            returns an automatic-path result and no memory/tiebreaker call.

        DISAGREE:
            creates an event. Historical retrieval and Groq execution are
            deferred unless ``invoke_tiebreaker`` is enabled.
        """
        agreement: AgreementResult = self.agreement_engine.compare(
            cnn_prediction=cnn_prediction,
            isolation_forest_prediction=isolation_forest_prediction,
            cnn_score=cnn_score,
            isolation_forest_score=isolation_forest_score,
            features=features,
            sensor_window=sensor_window,
            timestamp=timestamp,
            operating_condition=operating_condition,
            dataset_info=dataset_info,
            cnn_evidence=cnn_evidence,
            isolation_forest_evidence=isolation_forest_evidence,
            ground_truth=ground_truth,
            window_start=window_start,
            window_end=window_end,
            create_event=force_review or (
                self.agreement_engine._validate_prediction(
                    "CNN", cnn_prediction
                )
                != self.agreement_engine._validate_prediction(
                    "Isolation Forest", isolation_forest_prediction
                )
            ),
        )

        result: Dict[str, Any] = {
            "agreement_status": agreement.status,
            "cnn_prediction": agreement.cnn_prediction,
            "isolation_forest_prediction": agreement.isolation_forest_prediction,
            "reason": agreement.reason,
            "fault_memory_cases": [],
            "tiebreaker": None,
            "next_stage": "RUL" if agreement.is_agreement else "FAULT_MEMORY",
        }

        if agreement.is_agreement:
            return result

        event = agreement.event
        if event is None:
            raise RuntimeError(
                "Agreement Engine reported DISAGREE without an event."
            )

        result["event"] = event
        dataset = dataset_info if isinstance(dataset_info, dict) else {}
        identity = {
            "experiment": dataset.get("experiment"),
            "asset": dataset.get("asset_id") or dataset.get("asset"),
            "window": dataset.get("window_index"),
            "timestamp": timestamp,
        }
        case_id = str(
            dataset.get("case_id")
            or f"{dataset.get('experiment', 'unknown')}:{dataset.get('window_index', 'unknown')}"
        )
        if identity["window"] is None:
            digest = hashlib.sha256(
                json.dumps(identity, sort_keys=True, default=str).encode()
            ).hexdigest()[:16]
            case_id = f"{dataset.get('experiment', 'unknown')}:{digest}"
        event["case_id"] = case_id
        result["case_id"] = case_id

        if not invoke_tiebreaker:
            result["next_stage"] = "TIEBREAKER_ON_DEMAND"
            return result

        # Search existing historical memory only when Tiebreaker execution is requested.
        historical_cases = self.fault_memory.search_similar_cases(
            event,
            top_k=self.top_k,
        )

        result["fault_memory_cases"] = historical_cases
        result["historical_evidence_status"] = self.fault_memory.evidence_status(
            historical_cases
        )

        result["tiebreaker"] = self._format_tiebreaker(
            self.tiebreaker.resolve(event, historical_cases)
        )
        result["next_stage"] = "HITL"
        return result

    @staticmethod
    def _format_tiebreaker(tiebreaker_result: Any) -> Dict[str, Any]:
        return {
            "recommendation": tiebreaker_result.recommendation,
            "rationale": tiebreaker_result.rationale,
            "provider": tiebreaker_result.provider,
            "model": tiebreaker_result.model,
            "historical_cases": tiebreaker_result.historical_cases,
            "raw_response": tiebreaker_result.raw_response,
            "uncertainty": getattr(
                tiebreaker_result, "uncertainty", "UNKNOWN"
            ),
            "evidence_references": getattr(
                tiebreaker_result, "evidence_references", []
            ),
            "detector_predictions": getattr(
                tiebreaker_result, "detector_predictions", {}
            ),
            "response_valid": getattr(
                tiebreaker_result, "response_valid", True
            ),
            "response_status": getattr(
                tiebreaker_result, "response_status", "VALID"
            ),
            "validation_error": getattr(
                tiebreaker_result, "validation_error", ""
            ),
            "finish_reason": getattr(
                tiebreaker_result, "finish_reason", ""
            ),
            "response_length": getattr(
                tiebreaker_result, "response_length", 0
            ),
            "usage": getattr(tiebreaker_result, "usage", {}),
        }

    def ask_tiebreaker(
        self,
        event: Dict[str, Any],
        historical_cases: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Invoke the existing Tiebreaker for one pending disagreement."""
        cnn_prediction = self.agreement_engine._validate_prediction(
            "CNN", event.get("cnn_prediction")
        )
        if_prediction = self.agreement_engine._validate_prediction(
            "Isolation Forest", event.get("isolation_forest_prediction")
        )
        if cnn_prediction == if_prediction:
            raise ValueError("Tiebreaker requires a genuine detector disagreement.")
        cases = (
            self.fault_memory.search_similar_cases(event, top_k=self.top_k)
            if historical_cases is None
            else historical_cases
        )
        result = self._format_tiebreaker(self.tiebreaker.resolve(event, cases))
        result["fault_memory_cases"] = cases
        result["historical_evidence_status"] = self.fault_memory.evidence_status(cases)
        result["next_stage"] = "HITL"
        return result

    def store_resolved_case(
        self,
        event: Dict[str, Any],
        *,
        resolved_diagnosis: str,
        resolution: str,
        hitl_action: str,
        case_id: Optional[str] = None,
        ai_recommendation: Optional[str] = None,
        human_rationale: Optional[str] = None,
        verification_status: str = "UNVERIFIED",
        verification_source: Optional[str] = None,
    ) -> str:
        """
        Store the final human-resolved disagreement back into memory.

        This closes the memory loop described by the SENTINEL design.
        """
        hitl_action = hitl_action.upper().strip()
        if hitl_action not in {"APPROVE", "OVERRIDE"}:
            raise ValueError(
                "Only APPROVE or OVERRIDE decisions can be stored as "
                "resolved Fault Memory cases."
            )

        resolved_event = dict(event)
        resolved_event["resolved_diagnosis"] = resolved_diagnosis
        resolved_event["resolution"] = resolution
        resolved_event["hitl_action"] = hitl_action
        resolved_event["ai_recommendation"] = ai_recommendation
        resolved_event["human_rationale"] = human_rationale or resolution
        resolved_event["verification_status"] = verification_status
        resolved_event["verification_source"] = verification_source

        return self.fault_memory.store_case(
            resolved_event,
            case_id=case_id,
        )
    def resolve_hitl(
        self,
        event: Dict[str, Any],
        *,
        tiebreaker_recommendation: str,
        action: str,
        override_diagnosis: Optional[str] = None,
        resolution: Optional[str] = None,
        case_id: Optional[str] = None,
        verification_status: str = "UNVERIFIED",
        verification_source: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Resolve a disagreement through Human-in-the-Loop review
        and store the resolved case back into Fault Memory.
        """

        hitl_result = self.hitl.resolve(
            tiebreaker_recommendation=tiebreaker_recommendation,
            action=action,
            override_diagnosis=override_diagnosis,
            resolution=resolution,
        )

        stored_case_id = None
        if not hitl_result.requires_follow_up:
            stored_case_id = self.store_resolved_case(
                event,
                resolved_diagnosis=hitl_result.resolved_diagnosis,
                resolution=hitl_result.resolution,
                hitl_action=hitl_result.action,
                case_id=case_id,
                ai_recommendation=tiebreaker_recommendation,
                human_rationale=hitl_result.resolution,
                verification_status=verification_status,
                verification_source=verification_source,
            )

        return {
            "action": hitl_result.action,
            "resolved_diagnosis": hitl_result.resolved_diagnosis,
            "resolution": hitl_result.resolution,
            "requires_follow_up": hitl_result.requires_follow_up,
            "case_id": stored_case_id,
            "next_stage": (
                "RUL"
                if not hitl_result.requires_follow_up
                else "HITL"
            ),
        }