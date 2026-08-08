"""TranscreationPlan - Central structured state for the pipeline."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
import tempfile
from typing import Any, Optional, Union


@dataclass
class TranscreationPlan:
    """Central structured object shared across all agents."""

    sample_id: str = ""
    source_culture: str = ""
    target_culture: str = ""
    source_caption: Optional[str] = None
    ocr_text: Optional[str] = None
    text_regions: list = field(default_factory=list)

    source_summary: Optional[str] = None
    core_intent: Optional[str] = None
    emotion: Optional[str] = None
    humor_mechanism: Optional[str] = None
    implicit_background: list = field(default_factory=list)
    invariant_elements: list = field(default_factory=list)
    literal_traps: list = field(default_factory=list)

    culture_specific_elements: list = field(default_factory=list)
    target_equivalents: list = field(default_factory=list)
    adaptation_strategy: list = field(default_factory=list)
    target_style_constraints: list = field(default_factory=list)
    risk_flags: list = field(default_factory=list)
    visual_element_mappings: list = field(default_factory=list)

    caption_candidates: list = field(default_factory=list)
    visual_plan: dict = field(default_factory=dict)
    route_decision: Optional[dict] = None

    critic_feedback: Optional[dict] = None
    selected_caption: Optional[str] = None
    selected_caption_index: Optional[int] = None
    selected_visual_plan: Optional[dict] = None
    revision_history: list = field(default_factory=list)

    output_image_path: Optional[str] = None
    pipeline_path: str = "full"  # "direct" | "full": technical execution path
    transcreation_mode: str = "literal"  # "literal" | "minimal_rephrase" | "cultural_map"
    rewriter_variant: str = "a1"  # "m" | "a1" | "a2" | "mock"
    rewriter_model: str = ""
    runtime_models: dict = field(default_factory=dict)

    def understanding_state(self) -> dict:
        """View of fields owned by the Understanding Agent."""
        return {
            "source_caption": self.source_caption,
            "ocr_text": self.ocr_text,
            "text_regions": self.text_regions,
            "source_summary": self.source_summary,
            "core_intent": self.core_intent,
            "emotion": self.emotion,
            "humor_mechanism": self.humor_mechanism,
            "implicit_background": self.implicit_background,
            "invariant_elements": self.invariant_elements,
            "literal_traps": self.literal_traps,
            "visual_signals": {
                "text_visual_coupling": (self.visual_plan or {}).get("text_visual_coupling"),
                "visual_dependency_notes": (self.visual_plan or {}).get("visual_dependency_notes"),
                "text_change_requires_visual_change": (self.visual_plan or {}).get("text_change_requires_visual_change"),
            },
        }

    def coordinator_state(self) -> dict:
        """View of fields owned by the Coordinator Agent."""
        return {
            "pipeline_path": self.pipeline_path,
            "transcreation_mode": self.transcreation_mode,
            "route_decision": self.route_decision,
            "revision_history": self.revision_history,
            "execution_route": {
                "visual_adaptation_level": (self.visual_plan or {}).get("visual_adaptation_level"),
                "edit_strategy": (self.visual_plan or {}).get("edit_strategy"),
                "replace_original_text": (self.visual_plan or {}).get("replace_original_text"),
            },
        }

    def cultural_adaptation_state(self) -> dict:
        """View of fields owned by the Cultural Adaptation Agent."""
        return {
            "culture_specific_elements": self.culture_specific_elements,
            "target_equivalents": self.target_equivalents,
            "adaptation_strategy": self.adaptation_strategy,
            "target_style_constraints": self.target_style_constraints,
            "risk_flags": self.risk_flags,
            "visual_element_mappings": self.visual_element_mappings,
            "adaptation_signals": {
                "comprehension_gap": (self.visual_plan or {}).get("comprehension_gap"),
                "adaptation_tier": (self.visual_plan or {}).get("adaptation_tier"),
                "minimal_adaptation_sufficient": (self.visual_plan or {}).get("minimal_adaptation_sufficient"),
                "visual_cultural_gap": (self.visual_plan or {}).get("visual_cultural_gap"),
                "visual_cultural_adaptation_needed": (self.visual_plan or {}).get("visual_cultural_adaptation_needed"),
                "requires_entity_replacement": (self.visual_plan or {}).get("requires_entity_replacement"),
                "text_adaptation_level": (self.visual_plan or {}).get("text_adaptation_level"),
            },
        }

    def rewriting_state(self) -> dict:
        """View of fields owned by the Rewriting Agent."""
        return {
            "caption_candidates": self.caption_candidates,
            "selected_caption": self.selected_caption,
            "selected_caption_index": self.selected_caption_index,
            "rewriter_variant": self.rewriter_variant,
            "rewriter_model": self.rewriter_model,
            "runtime_models": self.runtime_models,
        }

    def critic_state(self) -> dict:
        """View of fields owned by the Critic Agent."""
        return {
            "critic_feedback": self.critic_feedback,
            "selected_visual_plan": self.selected_visual_plan,
            "output_image_path": self.output_image_path,
        }

    def agent_views(self) -> dict:
        """Grouped view of the shared plan in five-agent terms."""
        return {
            "understanding_agent": self.understanding_state(),
            "coordinator_agent": self.coordinator_state(),
            "cultural_adaptation_agent": self.cultural_adaptation_state(),
            "rewriting_agent": self.rewriting_state(),
            "critic_agent": self.critic_state(),
        }

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        return {
            "sample_id": self.sample_id,
            "source_culture": self.source_culture,
            "target_culture": self.target_culture,
            "source_caption": self.source_caption,
            "ocr_text": self.ocr_text,
            "text_regions": self.text_regions,
            "source_summary": self.source_summary,
            "core_intent": self.core_intent,
            "emotion": self.emotion,
            "humor_mechanism": self.humor_mechanism,
            "implicit_background": self.implicit_background,
            "invariant_elements": self.invariant_elements,
            "literal_traps": self.literal_traps,
            "culture_specific_elements": self.culture_specific_elements,
            "target_equivalents": self.target_equivalents,
            "adaptation_strategy": self.adaptation_strategy,
            "target_style_constraints": self.target_style_constraints,
            "risk_flags": self.risk_flags,
            "visual_element_mappings": self.visual_element_mappings,
            "caption_candidates": self.caption_candidates,
            "visual_plan": self.visual_plan,
            "route_decision": self.route_decision,
            "critic_feedback": self.critic_feedback,
            "selected_caption": self.selected_caption,
            "selected_caption_index": self.selected_caption_index,
            "selected_visual_plan": self.selected_visual_plan,
            "revision_history": self.revision_history,
            "output_image_path": self.output_image_path,
            "pipeline_path": self.pipeline_path,
            "transcreation_mode": self.transcreation_mode,
            "rewriter_variant": self.rewriter_variant,
            "rewriter_model": self.rewriter_model,
            "runtime_models": self.runtime_models,
            "agent_views": self.agent_views(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TranscreationPlan":
        """Create from dictionary."""
        return cls(
            sample_id=d.get("sample_id", ""),
            source_culture=d.get("source_culture", ""),
            target_culture=d.get("target_culture", ""),
            source_caption=d.get("source_caption"),
            ocr_text=d.get("ocr_text"),
            text_regions=list(d.get("text_regions", [])),
            source_summary=d.get("source_summary"),
            core_intent=d.get("core_intent"),
            emotion=d.get("emotion"),
            humor_mechanism=d.get("humor_mechanism"),
            implicit_background=list(d.get("implicit_background", [])),
            invariant_elements=list(d.get("invariant_elements", [])),
            literal_traps=list(d.get("literal_traps", [])),
            culture_specific_elements=list(d.get("culture_specific_elements", [])),
            target_equivalents=list(d.get("target_equivalents", [])),
            adaptation_strategy=list(d.get("adaptation_strategy", [])),
            target_style_constraints=list(d.get("target_style_constraints", [])),
            risk_flags=list(d.get("risk_flags", [])),
            visual_element_mappings=list(d.get("visual_element_mappings", [])),
            caption_candidates=list(d.get("caption_candidates", [])),
            visual_plan=dict(d.get("visual_plan", {})),
            route_decision=d.get("route_decision"),
            critic_feedback=d.get("critic_feedback"),
            selected_caption=d.get("selected_caption"),
            selected_caption_index=d.get("selected_caption_index"),
            selected_visual_plan=d.get("selected_visual_plan"),
            revision_history=list(d.get("revision_history", [])),
            output_image_path=d.get("output_image_path"),
            pipeline_path=d.get("pipeline_path", "full"),
            transcreation_mode=d.get("transcreation_mode", "literal"),
            rewriter_variant=d.get("rewriter_variant", "a1"),
            rewriter_model=d.get("rewriter_model", ""),
            runtime_models=dict(d.get("runtime_models", {})),
        )

    def save_json(self, path: Union[str, Path]) -> None:
        """Atomically save a plan so interrupted runs cannot leave truncated JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{p.name}.", suffix=".tmp", dir=p.parent
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, p)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "TranscreationPlan":
        """Load plan from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
