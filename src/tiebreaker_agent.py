"""
SENTINEL Tiebreaker Agent

Purpose:
    Reason over a detector disagreement plus the top historical cases
    retrieved by Fault Memory.

Important:
    - The LLM is a decision-support component.
    - It does not replace the Temporal CNN or Isolation Forest.
    - No API key is hard-coded.
    - Groq is the configured provider.

Environment variables:
    GROQ_API_KEY

Optional model variables:
    GROQ_MODEL (default: openai/gpt-oss-120b)
    GROQ_PROMPT_TOKEN_BUDGET (default: 6500)
    GROQ_PROMPT_SAFETY_MARGIN (default: 500)
    GROQ_MAX_HISTORY_CASES (default: 3)
    GROQ_MAX_HISTORICAL_DOCUMENT_CHARS (default: 1200)
    GROQ_MAX_HISTORICAL_METADATA_CHARS (default: 1200)

Install:
    pip install groq
"""

from __future__ import annotations

import json
import logging
import math
import os
from dotenv import load_dotenv

load_dotenv()
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

SYSTEM_MESSAGE = (
    "You are a predictive-maintenance decision-support assistant. "
    "Return only the requested JSON."
)
DEFAULT_PROMPT_TOKEN_BUDGET = 6500
DEFAULT_PROMPT_SAFETY_MARGIN = 500
DEFAULT_HISTORY_CASES = 3
DEFAULT_MAX_DOCUMENT_CHARS = 1200
DEFAULT_MAX_METADATA_CHARS = 1200
LOGGER = logging.getLogger(__name__)


@dataclass
class TiebreakerResult:
    recommendation: str
    rationale: str
    provider: str
    model: str
    historical_cases: List[Dict[str, Any]]
    raw_response: str
    uncertainty: str = "UNKNOWN"
    evidence_references: List[str] = field(default_factory=list)
    detector_predictions: Dict[str, str] = field(default_factory=dict)
    response_valid: bool = True
    response_status: str = "VALID"
    validation_error: str = ""
    finish_reason: str = ""
    response_length: int = 0
    usage: Dict[str, Any] = field(default_factory=dict)


class TiebreakerAgent:
    """LLM-based decision support for CNN/IF disagreement cases."""

    def __init__(
        self,
        *,
        groq_api_key: Optional[str] = None,
        groq_model: Optional[str] = None,
    ) -> None:
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.groq_model = (
            groq_model
            or os.getenv("GROQ_MODEL")
            or "openai/gpt-oss-120b"
        )
        self.prompt_token_budget = self._env_int(
            "GROQ_PROMPT_TOKEN_BUDGET",
            DEFAULT_PROMPT_TOKEN_BUDGET,
            minimum=1000,
        )
        self.prompt_safety_margin = self._env_int(
            "GROQ_PROMPT_SAFETY_MARGIN",
            DEFAULT_PROMPT_SAFETY_MARGIN,
            minimum=0,
        )
        self.max_history_cases = self._env_int(
            "GROQ_MAX_HISTORY_CASES",
            DEFAULT_HISTORY_CASES,
            minimum=0,
        )
        self.max_document_chars = self._env_int(
            "GROQ_MAX_HISTORICAL_DOCUMENT_CHARS",
            DEFAULT_MAX_DOCUMENT_CHARS,
            minimum=0,
        )
        self.max_metadata_chars = self._env_int(
            "GROQ_MAX_HISTORICAL_METADATA_CHARS",
            DEFAULT_MAX_METADATA_CHARS,
            minimum=0,
        )

    @staticmethod
    def _env_int(name: str, default: int, *, minimum: int) -> int:
        raw = os.getenv(name)
        if raw is None:
            return default
        try:
            value = int(raw)
        except ValueError:
            return default
        return max(minimum, value)

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()

        if hasattr(value, "tolist"):
            try:
                return value.tolist()
            except Exception:
                pass

        if isinstance(value, dict):
            return {str(k): TiebreakerAgent._json_safe(v)
                    for k, v in value.items()}

        if isinstance(value, (list, tuple)):
            return [TiebreakerAgent._json_safe(v) for v in value]

        return str(value)

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """
        Conservative prompt-token estimate.

        Groq does not expose a local tokenizer here, so this counts roughly
        four characters per token and adds a small fixed overhead for message
        formatting. The configured safety margin keeps requests comfortably
        below the organization's TPM/request allowance.
        """
        return max(1, math.ceil(len(text) / 4) + 64)

    @staticmethod
    def _flatten_numbers(value: Any, *, limit: int = 20000) -> List[float]:
        numbers: List[float] = []

        def visit(item: Any) -> None:
            if len(numbers) >= limit:
                return
            if hasattr(item, "detach"):
                item = item.detach().cpu().numpy()
            if hasattr(item, "tolist"):
                try:
                    item = item.tolist()
                except Exception:
                    pass
            if isinstance(item, dict):
                for nested in item.values():
                    visit(nested)
                return
            if isinstance(item, (list, tuple)):
                for nested in item:
                    visit(nested)
                return
            try:
                number = float(item)
            except (TypeError, ValueError):
                return
            if math.isfinite(number):
                numbers.append(number)

        visit(value)
        return numbers

    @staticmethod
    def _summary_stats(numbers: List[float]) -> Dict[str, Any]:
        if not numbers:
            return {"count": 0}
        count = len(numbers)
        mean = sum(numbers) / count
        variance = sum((number - mean) ** 2 for number in numbers) / count
        return {
            "count": count,
            "mean": round(mean, 6),
            "std": round(math.sqrt(variance), 6),
            "min": round(min(numbers), 6),
            "max": round(max(numbers), 6),
            "first": round(numbers[0], 6),
            "last": round(numbers[-1], 6),
            "recent_change": round(numbers[-1] - numbers[0], 6),
        }

    def _summarize_sensor_window(self, value: Any) -> Dict[str, Any]:
        safe = self._json_safe(value)
        numbers = self._flatten_numbers(safe)
        summary: Dict[str, Any] = {
            "summary_type": "statistical",
            "overall": self._summary_stats(numbers),
            "raw_values_included": False,
        }

        if isinstance(safe, list):
            summary["window_length"] = len(safe)
            if safe and all(isinstance(row, list) for row in safe):
                width = max((len(row) for row in safe), default=0)
                summary["channel_count"] = width
                channel_stats = []
                for index in range(min(width, 12)):
                    channel = [
                        row[index]
                        for row in safe
                        if index < len(row)
                        and isinstance(row[index], (int, float))
                    ]
                    channel_stats.append(
                        {"channel": index, **self._summary_stats(channel)}
                    )
                summary["per_channel"] = channel_stats
                if width > 12:
                    summary["channels_omitted"] = width - 12
        return summary

    def _compact_features(self, value: Any, *, detail_level: int) -> Any:
        safe = self._json_safe(value)
        text = json.dumps(safe, sort_keys=True)
        if detail_level == 0 and len(text) <= 1500:
            return safe
        if detail_level <= 1 and len(text) <= 800:
            return safe
        return {
            "summary_type": "statistical",
            "overall": self._summary_stats(self._flatten_numbers(safe)),
        }

    @staticmethod
    def _truncate_text(value: Any, limit: int) -> str:
        text = "" if value is None else str(value)
        if limit <= 0:
            return ""
        if len(text) <= limit:
            return text
        return text[:limit].rstrip() + " ...[truncated]"

    def _bounded_metadata(self, metadata: Any, *, limit: int) -> Any:
        safe = self._json_safe(metadata or {})
        text = json.dumps(safe, sort_keys=True)
        if len(text) <= limit:
            return safe

        if isinstance(safe, dict):
            priority_keys = [
                "case_status",
                "resolved_diagnosis",
                "resolution",
                "hitl_action",
                "cnn_label",
                "cnn_score",
                "isolation_forest_label",
                "timestamp",
                "operating_condition",
                "dataset_info",
            ]
            reduced = {
                key: safe[key]
                for key in priority_keys
                if key in safe
            }
            reduced_text = json.dumps(reduced, sort_keys=True)
            if len(reduced_text) <= limit:
                return reduced

        return {
            "summary": self._truncate_text(text, limit),
            "truncated": True,
        }

    def _current_context(
        self,
        event: Dict[str, Any],
        *,
        detail_level: int,
    ) -> Dict[str, Any]:
        cnn = event.get("cnn_evidence") or {}
        isolation = event.get("isolation_forest_evidence") or {}
        return {
            "detectors": {
                "cnn": {
                    "prediction": event.get("cnn_prediction"),
                    "label": event.get("cnn_label"),
                    "anomaly_probability": cnn.get(
                        "anomaly_probability", event.get("cnn_score")
                    ),
                    "normal_probability": cnn.get("normal_probability"),
                    "predicted_class_probability": cnn.get(
                        "predicted_class_probability"
                    ),
                    "decision_threshold": cnn.get("threshold"),
                    "threshold_rule": (
                        "ANOMALY if P(ANOMALY) >= decision_threshold"
                    ),
                    "score_definition": cnn.get("score_definition"),
                },
                "isolation_forest": {
                    "prediction": event.get("isolation_forest_prediction"),
                    "label": event.get("isolation_forest_label"),
                    "decision_function": isolation.get(
                        "decision_function",
                        event.get("isolation_forest_score"),
                    ),
                    "score_method": isolation.get(
                        "score_method", "sklearn.decision_function"
                    ),
                    "score_direction": isolation.get(
                        "score_direction", "lower_is_more_anomalous"
                    ),
                    "decision_threshold": isolation.get(
                        "prediction_threshold", 0.0
                    ),
                    "threshold_rule": (
                        "ANOMALY if sklearn.predict() returns -1 "
                        "(decision_function < 0)"
                    ),
                    "score_is_probability": False,
                },
            },
            "timestamp": event.get("timestamp"),
            "operating_condition": event.get("operating_condition"),
            "dataset_info": event.get("dataset_info"),
            "features": self._compact_features(
                event.get("features"),
                detail_level=detail_level,
            ),
            "sensor_window": self._summarize_sensor_window(
                event.get("sensor_window")
            ),
        }

    def _historical_context(
        self,
        historical_cases: List[Dict[str, Any]],
        *,
        case_limit: int,
        detail_level: int,
    ) -> List[Dict[str, Any]]:
        document_limit = max(200, self.max_document_chars // (detail_level + 1))
        metadata_limit = max(200, self.max_metadata_chars // (detail_level + 1))
        return [
            {
                "case_id": case.get("case_id"),
                "distance": case.get("distance"),
                "metadata": self._bounded_metadata(
                    case.get("metadata"),
                    limit=metadata_limit,
                ),
                "document_excerpt": self._truncate_text(
                    case.get("document"),
                    document_limit,
                ),
            }
            for case in historical_cases[:case_limit]
        ]

    def _format_prompt(
        self,
        current: Dict[str, Any],
        cases: List[Dict[str, Any]],
    ) -> str:
        """Build the Tiebreaker context described by the project design."""
        return f"""
You are the SENTINEL Tiebreaker Agent.

Your role is decision support for a disagreement between two independent
machine-learning detectors.

IMPORTANT:
1. Do not replace or retrain either detector.
2. Do not claim certainty when the evidence is uncertain.
3. Use the historical cases as supporting context, not as proof.
4. The final case still requires the project's human-in-the-loop process.
5. Return a concise recommendation and explain the evidence used.

CURRENT DISAGREEMENT:
{json.dumps(self._json_safe(current), indent=2)}

TOP HISTORICAL CASES:
{json.dumps(self._json_safe(cases), indent=2)}

Evidence rules:
- Treat detector fields as MODEL_OUTPUT, historical decisions as HUMAN_DECISION,
  and verified labels as VERIFIED_GROUND_TRUTH.
- The CNN anomaly/normal values are class probabilities. Its decision threshold
  is applied to P(ANOMALY).
- The Isolation Forest value is a sklearn decision_function score, not a
  probability or confidence. Lower values are more anomalous; its native
  decision boundary is 0.0. Never call it a probability or confidence.
- Before writing the rationale, copy the exact detector labels into the
  required detector_predictions object. Do not infer or reverse them.
- A human decision or resolution note is not ground truth unless its
  verification_status is VERIFIED.
- exact_match cases and LOW_QUALITY_UNVERIFIED cases are not independent proof.
- Do not invent readings, labels, probabilities, thresholds, or evidence.
- If evidence is inadequate or conflicting, set uncertainty to HIGH and use
  recommendation UNCERTAIN so the workflow remains with human review.

Return exactly this JSON structure:
{{
  "detector_predictions": {{
    "cnn": "ANOMALY | NORMAL",
    "isolation_forest": "ANOMALY | NORMAL"
  }},
  "recommendation": "ANOMALY | NORMAL | UNCERTAIN",
  "rationale": "brief evidence-based explanation",
  "uncertainty": "LOW | MEDIUM | HIGH",
  "historical_support": "how the retrieved cases affected the recommendation",
  "historical_evidence_status": "INSUFFICIENT_HISTORICAL_EVIDENCE | ...",
  "evidence_references": ["current.detector", "history.case_id"]
}}
""".strip()

    def _build_budgeted_prompt(
        self,
        event: Dict[str, Any],
        historical_cases: List[Dict[str, Any]],
    ) -> tuple[str, List[Dict[str, Any]]]:
        max_cases = min(self.max_history_cases, len(historical_cases))
        allowed_tokens = max(
            500,
            self.prompt_token_budget - self.prompt_safety_margin,
        )

        # Prefer preserving detector evidence and statistical signal summaries.
        # If the request is still too large, reduce historical detail first,
        # then reduce historical case count. This keeps the current
        # disagreement explainable while avoiding raw-window prompts.
        for case_limit in range(max_cases, -1, -1):
            for detail_level in range(0, 4):
                current = self._current_context(
                    event,
                    detail_level=detail_level,
                )
                cases = self._historical_context(
                    historical_cases,
                    case_limit=case_limit,
                    detail_level=detail_level,
                )
                prompt = self._format_prompt(current, cases)
                total_tokens = self.estimate_tokens(
                    SYSTEM_MESSAGE + "\n" + prompt
                )
                if total_tokens <= allowed_tokens:
                    return prompt, historical_cases[:case_limit]

        current = self._current_context(event, detail_level=3)
        prompt = self._format_prompt(current, [])
        total_tokens = self.estimate_tokens(SYSTEM_MESSAGE + "\n" + prompt)
        if total_tokens > allowed_tokens:
            raise RuntimeError(
                "Groq Tiebreaker prompt remains too large after reducing "
                f"optional context (estimated {total_tokens} tokens, "
                f"budget {allowed_tokens})."
            )
        return prompt, []

    def build_prompt(
        self,
        event: Dict[str, Any],
        historical_cases: List[Dict[str, Any]],
    ) -> str:
        prompt, _ = self._build_budgeted_prompt(event, historical_cases)
        return prompt

    @staticmethod
    def _parse_response(
        text: str,
        *,
        expected_detector_predictions: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Parse and validate the complete structured response."""
        text = text.strip()

        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            data = None

        if not isinstance(data, dict):
            return TiebreakerAgent._invalid_response(
                "EMPTY_RESPONSE" if not text else "INVALID_JSON"
            )

        recommendation = str(data.get("recommendation", "")).upper().strip()
        rationale = str(data.get("rationale", "")).strip()
        uncertainty = str(data.get("uncertainty", "")).upper().strip()
        raw_predictions = data.get("detector_predictions")
        detector_predictions = {}
        if isinstance(raw_predictions, dict):
            detector_predictions = {
                "cnn": str(raw_predictions.get("cnn", "")).upper().strip(),
                "isolation_forest": str(
                    raw_predictions.get("isolation_forest", "")
                ).upper().strip(),
            }

        valid_predictions = all(
            detector_predictions.get(key) in {"ANOMALY", "NORMAL"}
            for key in ("cnn", "isolation_forest")
        )
        allowed_keys = {
            "recommendation",
            "uncertainty",
            "detector_predictions",
            "rationale",
            "historical_support",
            "historical_evidence_status",
            "evidence_references",
        }
        no_additional_properties = set(data).issubset(allowed_keys)
        no_additional_prediction_properties = (
            isinstance(raw_predictions, dict)
            and set(raw_predictions).issubset({"cnn", "isolation_forest"})
        )
        labels_match = (
            expected_detector_predictions is None
            or detector_predictions == expected_detector_predictions
        )
        historical_evidence_status = str(
            data.get("historical_evidence_status", "")
        ).strip()
        historical_support = str(data.get("historical_support", "")).strip()
        evidence_references = data.get("evidence_references")
        valid = (
            recommendation in {"ANOMALY", "NORMAL", "UNCERTAIN"}
            and bool(rationale)
            and uncertainty in {"LOW", "MEDIUM", "HIGH"}
            and valid_predictions
            and labels_match
            and bool(historical_evidence_status or historical_support)
            and isinstance(evidence_references, list)
            and all(isinstance(item, str) for item in evidence_references)
            and no_additional_properties
            and no_additional_prediction_properties
        )
        if not valid:
            reason = "SCHEMA_OR_SEMANTIC_VALIDATION_FAILED"
            return {
                "recommendation": "UNCERTAIN",
                "rationale": reason,
                "historical_support": "",
                "historical_evidence_status": historical_evidence_status,
                "uncertainty": "HIGH",
                "evidence_references": [],
                "detector_predictions": detector_predictions,
                "response_valid": False,
                "validation_error": reason,
            }

        return {
            "recommendation": recommendation,
            "rationale": rationale,
            "historical_support": historical_support,
            "historical_evidence_status": historical_evidence_status,
            "uncertainty": uncertainty,
            "evidence_references": evidence_references,
            "detector_predictions": detector_predictions,
            "response_valid": True,
            "validation_error": "",
        }

    @staticmethod
    def _invalid_response(reason: str) -> Dict[str, Any]:
        return {
            "recommendation": "UNCERTAIN",
            "rationale": (
                "Groq response was not accepted; human review is required."
            ),
            "historical_support": "",
            "historical_evidence_status": "",
            "uncertainty": "HIGH",
            "evidence_references": [],
            "detector_predictions": {},
            "response_valid": False,
            "validation_error": reason,
        }

    def _call_groq(self, prompt: str) -> Dict[str, Any]:
        if not self.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        from groq import Groq

        client = Groq(api_key=self.groq_api_key)

        response = client.chat.completions.create(
            model=self.groq_model,
            reasoning_effort="low",
            max_completion_tokens=2048,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": prompt},
            ],
        )

        choice = response.choices[0]
        content = choice.message.content or ""
        return {
            "content": content,
            "finish_reason": str(getattr(choice, "finish_reason", "") or ""),
            "response_length": len(content),
            "reasoning_length": len(
                str(getattr(choice.message, "reasoning", "") or "")
            ),
            "usage": self._safe_usage(getattr(response, "usage", None)),
        }

    @staticmethod
    def _safe_usage(value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        result: Dict[str, Any] = {}
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "prompt_tokens_details",
            "completion_tokens_details",
        ):
            item = getattr(value, key, None)
            if item is not None:
                result[key] = str(item) if "details" in key else int(item)
        return result

    @staticmethod
    def _classify_groq_error(exc: Exception) -> str:
        status_code = getattr(exc, "status_code", None)
        name = exc.__class__.__name__.lower()
        text = str(exc).lower()

        if "groq_api_key is not configured" in text:
            return "authentication/configuration"
        if status_code in {401, 403} or "authentication" in name:
            return "authentication/configuration"
        if status_code == 413 or "request too large" in text:
            return "oversized request"
        if status_code == 429 or "rate limit" in text or "tpm" in text:
            return "rate limit or token quota"
        if "timeout" in name or "timed out" in text:
            return "timeout"
        if "connection" in name or "network" in text:
            return "network"
        return "provider"

    def resolve(
        self,
        event: Dict[str, Any],
        historical_cases: List[Dict[str, Any]],
    ) -> TiebreakerResult:
        """
        Run the configured Groq provider.

        If Groq is not configured or fails, raise an actionable error.
        """
        prompt, used_cases = self._build_budgeted_prompt(
            event,
            historical_cases,
        )

        finish_reason = ""
        response_length = 0
        usage: Dict[str, Any] = {}
        try:
            call_result = self._call_groq(prompt)
            if isinstance(call_result, str):
                raw = call_result
            else:
                raw = str(call_result.get("content", "") or "")
                finish_reason = str(call_result.get("finish_reason", "") or "")
                response_length = int(call_result.get("response_length", len(raw)))
                usage = call_result.get("usage") or {}
                LOGGER.info(
                    "Groq tiebreaker response: finish_reason=%s "
                    "response_length=%d reasoning_length=%s usage=%s",
                    finish_reason,
                    response_length,
                    call_result.get("reasoning_length", 0),
                    usage,
                )
        except Exception as exc:
            category = self._classify_groq_error(exc)
            LOGGER.warning(
                "Groq tiebreaker API failure: category=%s finish_reason=%s "
                "response_length=%d",
                category,
                finish_reason,
                0,
            )
            raw = ""
            return TiebreakerResult(
                recommendation="UNCERTAIN",
                rationale=(
                    "Groq review unavailable; detector outputs preserved and "
                    "human review is required."
                ),
                provider="groq",
                model=self.groq_model,
                historical_cases=used_cases,
                raw_response=raw,
                uncertainty="HIGH",
                detector_predictions={
                    "cnn": str(event.get("cnn_label", "")).upper().strip(),
                    "isolation_forest": str(
                        event.get("isolation_forest_label", "")
                    ).upper().strip(),
                },
                response_valid=False,
                response_status=f"API_ERROR:{category}",
                validation_error="API_REQUEST_FAILED",
                finish_reason=finish_reason,
                response_length=0,
                usage=usage,
            )

        expected_detector_predictions = {
            "cnn": str(event.get("cnn_label", "")).upper().strip(),
            "isolation_forest": str(
                event.get("isolation_forest_label", "")
            ).upper().strip(),
        }
        parsed = self._parse_response(
            raw,
            expected_detector_predictions=expected_detector_predictions,
        )
        response_status = "VALID" if parsed["response_valid"] else "INVALID_RESPONSE"
        if not parsed["response_valid"]:
            LOGGER.warning(
                "Groq tiebreaker response rejected: finish_reason=%s "
                "response_length=%d validation_error=%s",
                finish_reason,
                response_length or len(raw),
                parsed.get("validation_error", ""),
            )
        return TiebreakerResult(
            recommendation=parsed["recommendation"],
            rationale=(
                parsed["rationale"]
                + (
                    "\nHistorical evidence status: "
                    + parsed["historical_evidence_status"]
                    if parsed["historical_evidence_status"]
                    else ""
                )
            ).strip(),
            provider="groq",
            model=self.groq_model,
            historical_cases=used_cases,
            raw_response=raw,
            uncertainty=parsed["uncertainty"],
            evidence_references=parsed["evidence_references"],
            detector_predictions=parsed["detector_predictions"],
            response_valid=parsed["response_valid"],
            response_status=response_status,
            validation_error=parsed.get("validation_error", ""),
            finish_reason=finish_reason,
            response_length=response_length or len(raw),
            usage=usage,
        )



