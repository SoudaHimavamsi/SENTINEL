"""
SENTINEL Human-in-the-Loop (HITL) resolution.

Supported actions:
    APPROVE
    OVERRIDE
    ESCALATE
"""


from dataclasses import dataclass
from typing import Optional


VALID_ACTIONS = {"APPROVE", "OVERRIDE", "ESCALATE"}
VALID_DIAGNOSES = {"ANOMALY", "NORMAL", "UNCERTAIN"}


@dataclass
class HITLResult:
    """Result of a human review decision."""

    action: str
    resolved_diagnosis: Optional[str]
    resolution: str
    requires_follow_up: bool


class HITLResolver:
    """
    Handles human review of a Tiebreaker result.

    APPROVE:
        Human accepts the Tiebreaker recommendation.

    OVERRIDE:
        Human supplies a different diagnosis.

    ESCALATE:
        Human cannot resolve the case and requests further investigation.
    """

    def resolve(
        self,
        *,
        tiebreaker_recommendation: str,
        action: str,
        override_diagnosis: Optional[str] = None,
        resolution: Optional[str] = None,
    ) -> HITLResult:

        action = action.upper().strip()
        recommendation = tiebreaker_recommendation.upper().strip()

        if action not in VALID_ACTIONS:
            raise ValueError(
                f"Invalid HITL action '{action}'. "
                f"Expected one of: {sorted(VALID_ACTIONS)}"
            )

        if recommendation not in VALID_DIAGNOSES:
            raise ValueError(
                f"Invalid Tiebreaker recommendation '{recommendation}'."
            )

        if action == "APPROVE":
            return HITLResult(
                action="APPROVE",
                resolved_diagnosis=recommendation,
                resolution=resolution or "Human approved the Tiebreaker recommendation.",
                requires_follow_up=False,
            )

        if action == "OVERRIDE":
            if not override_diagnosis:
                raise ValueError(
                    "override_diagnosis is required for OVERRIDE."
                )

            override_diagnosis = override_diagnosis.upper().strip()

            if override_diagnosis not in VALID_DIAGNOSES:
                raise ValueError(
                    f"Invalid override diagnosis '{override_diagnosis}'."
                )
            if not resolution or not resolution.strip():
                raise ValueError(
                    "A rationale is required for OVERRIDE."
                )

            return HITLResult(
                action="OVERRIDE",
                resolved_diagnosis=override_diagnosis,
                resolution=resolution or "Human overrode the Tiebreaker recommendation.",
                requires_follow_up=False,
            )

        # ESCALATE
        return HITLResult(
            action="ESCALATE",
            resolved_diagnosis=None,
            resolution=resolution or "Case escalated for further investigation.",
            requires_follow_up=True,
        )