"""Router agent - centralize route decisions before and after mapping."""

from __future__ import annotations

import json
import re
from typing import Any


ROUTE_PROMPT = """You are the Coordinator in the TransMeme cross-cultural meme transcreation framework.

Choose a workflow route from the interpreter state using text length, reaction patterns, cultural dependency, rhetorical framing, and image-text coupling.

Use the lightweight direct path only when limited rewriting is sufficient. Use the full path when cultural adaptation planning, rhetorical reframing, or tight image-text coupling is needed.

Interpreter state:
{interpreter_state}
Visible source text: {source_text}

Return JSON only with exactly these fields:
- text_route: direct or full
- transcreation_mode: literal, minimal_rephrase, or cultural_map
- preferred_vision_route: text_replace or generative_edit
- review_required: boolean
- can_keep_same_image: boolean or null
- reason_codes: array of short strings
- confidence: number from 0 to 1
"""


POST_MAPPING_ROUTE_PROMPT = """You are the Coordinator in the TransMeme cross-cultural meme transcreation framework.

Refine the workflow after the cultural adaptation stage has produced its visual plan. Decide whether the selected text and visual routes remain coherent. Do not rewrite the caption.

Current route: {route_decision}
Interpreter state: {interpreter_state}
Cultural adaptation state: {mapping_state}
Visible source text: {source_text}

Return JSON only with exactly these fields:
- text_route: direct or full
- transcreation_mode: literal, minimal_rephrase, or cultural_map
- preferred_vision_route: text_replace or generative_edit
- review_required: boolean
- review_outcome: short string
- can_keep_same_image: boolean or null
- reason_codes: array of short strings
- confidence: number from 0 to 1
"""


class RouterAgent:
    """Qwen3-Max Coordinator routing with an explicit mock-only rule path."""

    def __init__(self, config: Any = None, llm_client: Any = None) -> None:
        self.config = config
        self.client = llm_client

    def decide_pre_mapping(self, plan: Any, text: str) -> dict:
        if self._use_llm_coordinator():
            prompt = ROUTE_PROMPT.format(
                interpreter_state=json.dumps(
                    plan.understanding_state(), ensure_ascii=False, sort_keys=True
                ),
                source_text=json.dumps(text or "", ensure_ascii=False),
            )
            return self._call_coordinator(prompt, post_mapping=False)
        if bool(getattr(self.config, "mock_mode", False)):
            return self._decide_pre_mapping_with_rules(plan, text)
        raise RuntimeError("Qwen3-Max Coordinator is required outside explicit mock mode.")

    def _decide_pre_mapping_with_rules(self, plan: Any, text: str) -> dict:
        visual_plan = plan.visual_plan or {}
        coupling = str(visual_plan.get("text_visual_coupling") or "").strip().lower()
        requires_visual_change = visual_plan.get("text_change_requires_visual_change") is True
        override = self._text_adaptation_override(plan, text)
        direct_candidate = self._prefer_direct_candidate(plan, text)
        reasons: list[str] = []

        decision = {
            "text_route": "full",
            "transcreation_mode": "literal",
            "preferred_vision_route": "text_replace",
            "review_required": False,
            "review_outcome": "not_reviewed",
            "can_keep_same_image": None,
            "reason_codes": reasons,
            "confidence": 0.75,
        }

        if override:
            reasons.append(f"text_override:{override}")
            decision.update(
                text_route="full",
                transcreation_mode=override,
                review_required=True,
                confidence=0.92,
            )
            return decision

        if requires_visual_change:
            reasons.append("coupling_requires_visual_change")
            decision.update(
                text_route="full",
                preferred_vision_route="generative_edit",
                review_required=True,
                can_keep_same_image=False,
                confidence=0.95,
            )
            return decision

        if coupling == "high":
            reasons.append("high_coupling_review")
            decision.update(
                text_route="full",
                review_required=True,
                confidence=0.7,
            )
            return decision

        if direct_candidate:
            reasons.append("short_or_reaction_text")
            decision.update(text_route="direct", confidence=0.85)
            return decision

        reasons.append("default_full_review")
        return decision

    def refine_post_mapping(self, plan: Any, text: str) -> dict:
        if self._use_llm_coordinator():
            prompt = POST_MAPPING_ROUTE_PROMPT.format(
                route_decision=json.dumps(
                    plan.route_decision or {}, ensure_ascii=False, sort_keys=True
                ),
                interpreter_state=json.dumps(
                    plan.understanding_state(), ensure_ascii=False, sort_keys=True
                ),
                mapping_state=json.dumps(
                    plan.cultural_adaptation_state(), ensure_ascii=False, sort_keys=True
                ),
                source_text=json.dumps(text or "", ensure_ascii=False),
            )
            return self._call_coordinator(prompt, post_mapping=True)
        if bool(getattr(self.config, "mock_mode", False)):
            return self._refine_post_mapping_with_rules(plan, text)
        raise RuntimeError("Qwen3-Max Coordinator is required outside explicit mock mode.")

    def _refine_post_mapping_with_rules(self, plan: Any, text: str) -> dict:
        decision = dict(plan.route_decision or {})
        visual_plan = plan.visual_plan or {}
        coupling = str(visual_plan.get("text_visual_coupling") or "").strip().lower()
        tier = str(visual_plan.get("adaptation_tier") or "").strip().lower()
        minimal_sufficient = visual_plan.get("minimal_adaptation_sufficient") is True
        requires_visual_change = visual_plan.get("text_change_requires_visual_change") is True
        visual_cultural_needed = visual_plan.get("visual_cultural_adaptation_needed") is True
        requires_entity_replacement = visual_plan.get("requires_entity_replacement") is True
        strategies = [str(item or "").lower() for item in (plan.adaptation_strategy or []) if item]
        preserve_like = bool(strategies) and all(item in {"preserve", "generalize", "omit"} for item in strategies)
        reasons = list(decision.get("reason_codes") or [])

        preferred_vision_route = decision.get("preferred_vision_route") or "text_replace"
        can_keep_same_image = decision.get("can_keep_same_image")
        review_outcome = "not_reviewed"

        if requires_visual_change or visual_cultural_needed or requires_entity_replacement:
            preferred_vision_route = "generative_edit"
            can_keep_same_image = False
            review_outcome = "visual_change_required"
            reasons.append("visual_change_required")
        elif tier == "needs_cultural_substitution":
            if coupling == "high":
                preferred_vision_route = "generative_edit"
                can_keep_same_image = False
                review_outcome = "high_coupling_not_preservable"
                reasons.append("high_coupling_cultural_substitution")
            else:
                preferred_vision_route = "text_replace"
                can_keep_same_image = True
                review_outcome = "text_substitution_same_image"
                reasons.append("cultural_substitution_text_only")
        elif coupling == "high":
            if tier in {"understandable_as_is", "needs_explanation_or_rephrasing"} and (
                minimal_sufficient or preserve_like or self._prefer_direct_candidate(plan, text)
            ):
                preferred_vision_route = "text_replace"
                can_keep_same_image = True
                review_outcome = "high_coupling_preservable"
                reasons.append("high_coupling_preservable")
            else:
                preferred_vision_route = "generative_edit"
                can_keep_same_image = False
                review_outcome = "high_coupling_not_preservable"
                reasons.append("high_coupling_needs_visual_review")
        else:
            preferred_vision_route = "text_replace"
            can_keep_same_image = True
            review_outcome = "same_image_ok"
            reasons.append("same_image_ok")

        decision.update(
            preferred_vision_route=preferred_vision_route,
            can_keep_same_image=can_keep_same_image,
            review_outcome=review_outcome,
            reason_codes=reasons,
            confidence=max(float(decision.get("confidence", 0.75)), 0.8 if can_keep_same_image is not None else 0.75),
        )
        return decision

    def _use_llm_coordinator(self) -> bool:
        return bool(
            self.client
            and not bool(getattr(self.config, "mock_mode", False))
        )

    def _call_coordinator(self, prompt: str, *, post_mapping: bool) -> dict:
        try:
            raw, _ = self.client.generate(prompt, temperature=0.1, max_tokens=700)
            return self._parse_coordinator_response(raw, post_mapping=post_mapping)
        except Exception as exc:
            raise RuntimeError("Qwen3-Max Coordinator routing failed.") from exc

    def _parse_coordinator_response(self, raw: str, *, post_mapping: bool) -> dict:
        text = str(raw or "").strip()
        candidates = [text]
        if "```" in text:
            candidates.extend(
                block.strip()
                for block in re.findall(
                    r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
                )
                if block.strip()
            )
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            candidates.append(text[start:end + 1])
        data = None
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except Exception:
                continue
            if isinstance(parsed, dict):
                data = parsed
                break
        if data is None:
            raise ValueError("Coordinator did not return a JSON object")

        required = {
            "text_route", "transcreation_mode", "preferred_vision_route",
            "review_required", "can_keep_same_image", "reason_codes", "confidence",
        }
        if post_mapping:
            required.add("review_outcome")
        if set(data) != required:
            raise ValueError("Coordinator response contains missing or unexpected keys")

        text_route = str(data.get("text_route") or "").strip().lower()
        mode = str(data.get("transcreation_mode") or "").strip().lower()
        vision_route = str(data.get("preferred_vision_route") or "").strip().lower()
        if text_route not in {"direct", "full"}:
            raise ValueError("Coordinator returned an invalid text_route")
        if mode not in {"literal", "minimal_rephrase", "cultural_map"}:
            raise ValueError("Coordinator returned an invalid transcreation_mode")
        if vision_route not in {"text_replace", "generative_edit"}:
            raise ValueError("Coordinator returned an invalid preferred_vision_route")
        keep_image = data.get("can_keep_same_image")
        if keep_image not in {True, False, None}:
            raise ValueError("Coordinator returned an invalid can_keep_same_image")
        reasons = data.get("reason_codes") or []
        if not isinstance(reasons, list) or not all(isinstance(item, str) for item in reasons):
            raise ValueError("Coordinator reason_codes must be an array of strings")
        review_required = data.get("review_required")
        if not isinstance(review_required, bool):
            raise ValueError("Coordinator review_required must be a JSON boolean")
        review_outcome = data.get("review_outcome") if post_mapping else "not_reviewed"
        if not isinstance(review_outcome, str) or not review_outcome.strip():
            raise ValueError("Coordinator review_outcome must be a non-empty string")
        try:
            confidence = float(data.get("confidence"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Coordinator confidence must be numeric") from exc
        if not 0 <= confidence <= 1:
            raise ValueError("Coordinator confidence must be in [0, 1]")
        decision = {
            "text_route": text_route,
            "transcreation_mode": mode,
            "preferred_vision_route": vision_route,
            "review_required": review_required,
            "review_outcome": review_outcome.strip(),
            "can_keep_same_image": keep_image,
            "reason_codes": [str(item).strip() for item in reasons if str(item).strip()],
            "confidence": confidence,
            "coordinator_backend": "qwen3-max",
        }
        return decision

    def _text_adaptation_override(self, plan: Any, text: str) -> str:
        normalized_text = self._normalize_text(text)
        literal_traps = [str(item or "") for item in (plan.literal_traps or []) if item]
        normalized_traps = [self._normalize_text(item) for item in literal_traps]
        if normalized_text and any(
            trap == normalized_text or normalized_text in trap or trap in normalized_text
            for trap in normalized_traps
        ):
            if self._prefer_minimal_rephrase_for_trap(plan, text):
                return "minimal_rephrase"
            return "cultural_map"
        trap_markers = (
            "should not be translated literally",
            "not be translated literally",
            "do not translate literally",
            "literal translation",
        )
        text_tokens = [token for token in re.split(r"\s+", (text or "").strip()) if token]
        if any(
            any(marker in trap.lower() for marker in trap_markers)
            and any(token in trap for token in text_tokens)
            for trap in literal_traps
        ):
            return "minimal_rephrase"
        if (plan.humor_mechanism or "").lower() in {"wordplay", "pun"}:
            return "cultural_map"
        return ""

    def _prefer_minimal_rephrase_for_trap(self, plan: Any, text: str) -> bool:
        normalized = self._normalize_text(text)
        if not normalized:
            return True
        if len(normalized) <= 12:
            return True
        if self._is_repetitive_short_expression(text):
            return True
        if (plan.humor_mechanism or "").lower() in {"reaction", "repetition", "contrast"}:
            return True
        return False

    def _prefer_direct_candidate(self, plan: Any, text: str) -> bool:
        normalized = self._normalize_text(text)
        if not normalized:
            return True
        if len(normalized) <= 4:
            return True
        if (plan.humor_mechanism or "").lower() == "reaction" and len(normalized) <= 12:
            return True
        return False

    def _is_repetitive_short_expression(self, text: str) -> bool:
        tokens = [token for token in re.split(r"\s+", (text or "").strip()) if token]
        if len(tokens) < 2 or len(tokens) > 4:
            return False
        normalized_tokens = [self._normalize_text(token) for token in tokens]
        if not all(normalized_tokens):
            return False
        return len(set(normalized_tokens)) == 1 and len(normalized_tokens[0]) <= 2

    def _normalize_text(self, text: str) -> str:
        return re.sub(r"\s+", "", (text or "").strip().lower())
