"""CriticFeedback - Structured feedback from Critic agent."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CriticFeedback:
    """Structured feedback from CriticAgent evaluation."""

    intent_score: float = 0.0
    humor_score: float = 0.0
    cultural_fit_score: float = 0.0
    synergy_score: float = 0.0
    overall_score: float = 0.0
    failure_type: Optional[str] = None
    should_revise: bool = False
    revision_target: Optional[str] = None
    revision_instruction: Optional[str] = None
    strengths: list = field(default_factory=list)
    weaknesses: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "intent_score": self.intent_score,
            "humor_score": self.humor_score,
            "cultural_fit_score": self.cultural_fit_score,
            "synergy_score": self.synergy_score,
            "overall_score": self.overall_score,
            "failure_type": self.failure_type,
            "should_revise": self.should_revise,
            "revision_target": self.revision_target,
            "revision_instruction": self.revision_instruction,
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CriticFeedback":
        """Create from dictionary."""
        return cls(
            intent_score=float(d.get("intent_score", 0)),
            humor_score=float(d.get("humor_score", 0)),
            cultural_fit_score=float(d.get("cultural_fit_score", 0)),
            synergy_score=float(d.get("synergy_score", 0)),
            overall_score=float(d.get("overall_score", 0)),
            failure_type=d.get("failure_type"),
            should_revise=bool(d.get("should_revise", False)),
            revision_target=d.get("revision_target"),
            revision_instruction=d.get("revision_instruction"),
            strengths=list(d.get("strengths", [])),
            weaknesses=list(d.get("weaknesses", [])),
        )
