"""The extraction contract.

Every provider - regex, learned classifier, or LLM - returns this same
validated object, which is what makes the three tiers swappable and the
ablation table meaningful. The LLM provider hands this schema to the model as a
tool definition, so the model is constrained to the contract rather than asked
politely to follow it.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from chartsense.data.vocab import FACTOR_KEYS

FactorKey = Literal[
    "lives_alone",
    "transportation_barrier",
    "medication_nonadherence",
    "food_insecurity",
    "substance_use",
    "recent_falls",
    "low_health_literacy",
    "caregiver_support",
    "palliative_referral",
]


class FactorFinding(BaseModel):
    factor: FactorKey
    present: bool = Field(description="True only if the note asserts the factor. "
                                      "An explicit denial is False, not missing.")
    evidence: str = Field(default="", max_length=400,
                          description="Verbatim span from the note supporting the call.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class NoteFindings(BaseModel):
    encounter_id: str
    findings: list[FactorFinding] = Field(default_factory=list)
    provider: str = "unknown"

    @field_validator("findings")
    @classmethod
    def _unique(cls, v: list[FactorFinding]) -> list[FactorFinding]:
        seen = set()
        for f in v:
            if f.factor in seen:
                raise ValueError(f"duplicate factor in findings: {f.factor}")
            seen.add(f.factor)
        return v

    def as_dict(self) -> dict[str, int]:
        """Dense 0/1 vector over every factor (absent findings count as 0)."""
        out = {k: 0 for k in FACTOR_KEYS}
        for f in self.findings:
            out[f.factor] = int(f.present)
        return out

    def evidence_for(self, key: str) -> str:
        for f in self.findings:
            if f.factor == key:
                return f.evidence
        return ""


#: JSON Schema handed to the model as a tool input schema.
TOOL_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "description": "One entry per risk factor you can assess from the note.",
            "items": {
                "type": "object",
                "properties": {
                    "factor": {"type": "string", "enum": list(FACTOR_KEYS)},
                    "present": {"type": "boolean"},
                    "evidence": {"type": "string",
                                 "description": "Verbatim quote from the note, or '' if absent."},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["factor", "present"],
            },
        }
    },
    "required": ["findings"],
}
