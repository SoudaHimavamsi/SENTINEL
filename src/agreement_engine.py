"""
SENTINEL Agreement Engine

Compares the two Phase 1 detector decisions:
    - Temporal CNN
    - Isolation Forest

0 = NORMAL
1 = ANOMALY

The engine does not replace either detector. It only determines whether
their binary decisions agree. A disagreement event contains the current
detector evidence and fields needed by the later Fault Memory stage.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class AgreementResult:
    status: str
    cnn_prediction: int
    isolation_forest_prediction: int
    reason: str
    event: Optional[Dict[str, Any]] = None

    @property
    def is_agreement(self) -> bool:
        return self.status == "AGREE"

    @property
    def is_disagreement(self) -> bool:
        return self.status == "DISAGREE"


class AgreementEngine:
    """Compare CNN and Isolation Forest binary decisions."""

    @staticmethod
    def _validate_prediction(name: str, value: Any) -> int:
        if isinstance(value, bool):
            return int(value)

        try:
            value = int(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} prediction must be 0 or 1, got {value!r}")

        if value not in (0, 1):
            raise ValueError(f"{name} prediction must be 0 or 1, got {value!r}")

        return value

    def compare(
        self,
        cnn_prediction: Any,
        isolation_forest_prediction: Any,
        *,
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
        create_event: bool = False,
    ) -> AgreementResult:
        """Compare detector predictions and build an event on disagreement."""

        cnn_pred = self._validate_prediction("CNN", cnn_prediction)
        if_pred = self._validate_prediction(
            "Isolation Forest", isolation_forest_prediction
        )

        status = "AGREE" if cnn_pred == if_pred else "DISAGREE"

        if status == "AGREE" and not create_event:
            reason = "CNN and Isolation Forest reached the same binary decision."
            event = None
        else:
            reason = (
                "CNN and Isolation Forest reached different binary decisions."
                if status == "DISAGREE"
                else "Review event explicitly created by the uncertainty policy."
            )
            event = {
                "cnn_prediction": cnn_pred,
                "cnn_label": "ANOMALY" if cnn_pred else "NORMAL",
                "cnn_score": cnn_score,
                "isolation_forest_prediction": if_pred,
                "isolation_forest_score": isolation_forest_score,
                "isolation_forest_label": "ANOMALY" if if_pred else "NORMAL",
                "features": features,
                "sensor_window": sensor_window,
                "timestamp": timestamp,
                "operating_condition": operating_condition,
                "dataset_info": dataset_info,
                "cnn_evidence": cnn_evidence,
                "isolation_forest_evidence": isolation_forest_evidence,
                "ground_truth": ground_truth,
                "window_start": window_start,
                "window_end": window_end,
            }

        return AgreementResult(
            status=status,
            cnn_prediction=cnn_pred,
            isolation_forest_prediction=if_pred,
            reason=reason,
            event=event,
        )


def compare_predictions(
    cnn_prediction: Any,
    isolation_forest_prediction: Any,
    **kwargs: Any,
) -> AgreementResult:
    """Convenience wrapper for use from an integration script."""
    return AgreementEngine().compare(
        cnn_prediction,
        isolation_forest_prediction,
        **kwargs,
    )


if __name__ == "__main__":
    engine = AgreementEngine()

    for cnn, if_pred in [(0, 0), (1, 1), (1, 0), (0, 1)]:
        result = engine.compare(cnn, if_pred, cnn_score=0.87)
        print(
            f"CNN={cnn} | IF={if_pred} | "
            f"{result.status} | {result.reason}"
        )
