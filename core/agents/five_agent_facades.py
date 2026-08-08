"""Five-agent facades that group the workflow modules into clear roles."""

from __future__ import annotations

from typing import Any


class UnderstandingAgent:
    """Facade over intention and coupling analysis."""

    def __init__(self, intention_analyzer: Any, coupling_analyzer: Any = None) -> None:
        self.intention_analyzer = intention_analyzer
        self.coupling_analyzer = coupling_analyzer

    def run(self, plan: Any, image_path: str) -> Any:
        plan = self.intention_analyzer.run(plan, image_path)
        if self.coupling_analyzer:
            plan = self.coupling_analyzer.run(plan, image_path)
        return plan


class CoordinatorAgent:
    """Facade over routing, route review, and revision policy."""

    def __init__(
        self,
        router_agent: Any = None,
        revision_policy: Any = None,
    ) -> None:
        self.router_agent = router_agent
        self.revision_policy = revision_policy

    def decide_pre_route(self, plan: Any, text: str) -> dict:
        if not self.router_agent:
            raise RuntimeError("CoordinatorAgent requires a routing implementation.")
        return self.router_agent.decide_pre_mapping(plan, text)

    def refine_post_mapping(self, plan: Any, text: str) -> dict:
        if not self.router_agent:
            raise RuntimeError("CoordinatorAgent requires a routing implementation.")
        return self.router_agent.refine_post_mapping(plan, text)

    def decide_revision(self, plan: Any, feedback: Any) -> dict:
        if not self.revision_policy:
            raise RuntimeError("CoordinatorAgent requires a revision policy.")
        return self.revision_policy.decide(plan, feedback)


class CulturalAdaptationAgent:
    """Facade over the cultural mapping stage."""

    def __init__(self, cultural_mapper: Any) -> None:
        self.cultural_mapper = cultural_mapper

    def run(self, plan: Any) -> Any:
        return self.cultural_mapper.run(plan)


class RewritingAgent:
    """Facade over direct translation and full humor rewriting."""

    def __init__(self, direct_translator: Any = None, humor_rewriter: Any = None) -> None:
        self.direct_translator = direct_translator
        self.humor_rewriter = humor_rewriter

    def run_direct(self, plan: Any, text: str) -> Any:
        if not self.direct_translator:
            raise RuntimeError("RewritingAgent requires a direct translator.")
        if hasattr(self.direct_translator, "generate_candidates"):
            plan.caption_candidates = self.direct_translator.generate_candidates(
                text, plan.source_culture, plan.target_culture, num_candidates=3
            )
        else:
            translated = self.direct_translator.translate(
                text, plan.source_culture, plan.target_culture
            )
            plan.caption_candidates = [
                {
                    "text": translated,
                    "trade_off": "literal",
                    "style_tag": "direct",
                    "confidence": 1.0,
                    "source": "direct_translator",
                }
            ]
        return plan

    def run_full(self, plan: Any) -> Any:
        if not self.humor_rewriter:
            raise RuntimeError("RewritingAgent requires a full Rewriter.")
        return self.humor_rewriter.run(plan)

    def run_full_segment(
        self,
        plan: Any,
        segment_index: int,
        segment_count: int,
        feedback: dict | None = None,
    ) -> Any:
        if not self.humor_rewriter:
            raise RuntimeError("RewritingAgent requires a full Rewriter.")
        plan.caption_candidates = self.humor_rewriter.generate_segment_candidates(
            plan,
            segment_index=segment_index,
            segment_count=segment_count,
            feedback=feedback,
        )
        return plan

    def revise(self, plan: Any, feedback: dict) -> list:
        if self.humor_rewriter and hasattr(self.humor_rewriter, "rewrite_with_feedback"):
            return self.humor_rewriter.rewrite_with_feedback(plan, feedback)
        raise RuntimeError("RewritingAgent requires revision-capable Rewriter support.")


class CriticAgentFacade:
    """Facade over pre-execution candidate critique."""

    def __init__(self, critic_agent: Any) -> None:
        self.critic_agent = critic_agent

    def evaluate_candidates(self, plan: Any) -> Any:
        if not self.critic_agent:
            raise RuntimeError("CriticAgentFacade requires a Critic implementation.")
        return self.critic_agent.run(plan)
