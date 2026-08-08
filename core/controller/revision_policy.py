"""Revision policy - Decide whether and how to revise."""

import json
import logging
from typing import Any, Optional

from ..schema.critic_feedback import CriticFeedback
from ..schema.transcreation_plan import TranscreationPlan

logger = logging.getLogger(__name__)

REVISION_PROMPT = """You are the coordination policy for a cross-cultural meme transcreation system.

Your job is NOT to re-score candidates. The Critic has already produced feedback.
Your job is to decide the next control-flow action based on the plan state and critic feedback.

Return valid JSON only with:
- action: one of [accept, revise_caption, revise_mapping, revise_visual]
- reason: short string

Inputs:
- pipeline_path: {pipeline_path}
- transcreation_mode: {transcreation_mode}
- source_culture: {source_culture}
- target_culture: {target_culture}
- source_caption: {source_caption}
- selected_caption: {selected_caption}
- route_decision: {route_decision}
- visual_plan: {visual_plan}
- critic_feedback: {critic_feedback}

Decision rules:
1. Choose accept only if the critic feedback clearly indicates the current result is good enough.
2. Choose revise_caption if the main problem is wording, fluency, humor, brevity, tone, or caption quality.
3. Choose revise_mapping if the main problem is cultural adaptation strategy, adaptation tier, or target-equivalent planning.
4. Choose revise_visual if the main problem is visual execution or visual adaptation requirements.
5. Do not prefer acceptance or revision by default. Follow the critic evidence:
   accept when the result is good enough and no revision is requested; revise
   when a specific supported problem is identified. Override an explicit critic
   request only when it conflicts with the supplied feedback.

Output JSON only."""


class RevisionPolicy:
    """LLM-guided revision policy; rules are limited to explicit offline use."""

    def __init__(self, config: Any = None, llm_client: Any = None) -> None:
        self.config = config
        self.client = llm_client
        self.score_threshold = 3.5

    def decide(
        self,
        plan: TranscreationPlan,
        feedback: CriticFeedback,
    ) -> dict:
        """Decide action: accept / revise_caption / revise_mapping / revise_visual."""
        if self.client:
            return self._decide_with_llm(plan, feedback)
        if bool(getattr(self.config, "mock_mode", False)):
            return self._decide_with_rules(plan, feedback)
        raise RuntimeError(
            "Qwen3-Max Coordinator revision policy is required outside explicit mock mode."
        )

    def _decide_with_llm(
        self,
        plan: TranscreationPlan,
        feedback: CriticFeedback,
    ) -> dict:
        prompt = REVISION_PROMPT.format(
            pipeline_path=plan.pipeline_path or "full",
            transcreation_mode=plan.transcreation_mode or "literal",
            source_culture=plan.source_culture or "",
            target_culture=plan.target_culture or "",
            source_caption=json.dumps(plan.source_caption or plan.ocr_text or "", ensure_ascii=False),
            selected_caption=json.dumps(plan.selected_caption or "", ensure_ascii=False),
            route_decision=json.dumps(plan.route_decision or {}, ensure_ascii=False),
            visual_plan=json.dumps(plan.visual_plan or {}, ensure_ascii=False),
            critic_feedback=json.dumps(feedback.to_dict(), ensure_ascii=False),
        )
        last_error: Exception | None = None
        for attempt in range(2):
            request_prompt = prompt
            if attempt:
                request_prompt += (
                    "\nYour previous response was invalid. Return exactly one JSON object "
                    "with action and a non-empty reason."
                )
            try:
                raw, _meta = self.client.generate(
                    request_prompt, temperature=0.0, max_tokens=300
                )
                parsed = self._parse_llm_response(raw)
                if parsed is None:
                    raise ValueError("invalid revision decision schema")
                return parsed
            except Exception as exc:
                last_error = exc
        raise RuntimeError(
            "Qwen3-Max Coordinator failed to return a valid revision decision."
        ) from last_error

    def _parse_llm_response(self, raw: str) -> Optional[dict]:
        text = (raw or "").strip()
        if not text:
            return None
        if "```" in text:
            parts = text.split("```")
            for part in parts:
                candidate = part.strip()
                if not candidate:
                    continue
                if candidate.startswith("json"):
                    candidate = candidate[4:].strip()
                parsed = self._load_llm_json(candidate)
                if parsed is not None:
                    return parsed
        parsed = self._load_llm_json(text)
        if parsed is not None:
            return parsed
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return self._load_llm_json(text[start:end + 1])
        return None

    def _load_llm_json(self, text: str) -> Optional[dict]:
        try:
            data = json.loads(text)
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        action = str(data.get("action") or "").strip().lower()
        if action not in {"accept", "revise_caption", "revise_mapping", "revise_visual"}:
            return None
        if set(data) != {"action", "reason"}:
            return None
        reason_value = data.get("reason")
        if not isinstance(reason_value, str) or not reason_value.strip():
            return None
        reason = reason_value.strip()
        return {"action": action, "reason": reason}

    def _decide_with_rules(
        self,
        plan: TranscreationPlan,
        feedback: CriticFeedback,
    ) -> dict:
        """Rule fallback for accept / revise_caption / revise_mapping / revise_visual."""
        if feedback.overall_score >= self.score_threshold and not feedback.should_revise:
            return {"action": "accept", "reason": "Score sufficient"}

        target = feedback.revision_target or "caption"
        if target == "caption":
            return {"action": "revise_caption", "reason": feedback.revision_instruction or "Low humor/caption score"}
        if target == "mapping":
            return {"action": "revise_mapping", "reason": feedback.revision_instruction or "Low cultural fit"}
        if target == "visual":
            return {"action": "revise_visual", "reason": feedback.revision_instruction or "Visual revision needed"}

        return {"action": "revise_caption", "reason": "Default revision"}
