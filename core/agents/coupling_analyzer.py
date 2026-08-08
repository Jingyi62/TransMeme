"""Coupling Analyzer - Estimate text/visual coupling before adaptation decisions."""

import json
import re
from typing import Any

from ..schema.transcreation_plan import TranscreationPlan

COUPLING_PROMPT = """Judge only the coupling between the image and the text in this meme.

Visible meme text:
{text}

Known semantic summary:
- source_summary: {source_summary}
- core_intent: {core_intent}

Answer only these two questions:
1. Are the image and the text strongly tied to each other?
2. If the text were replaced with a different but semantically appropriate caption, could the same image still work?

Use these symmetric, counterfactual definitions:
- low: the image is largely interchangeable with other images while preserving the text's intended effect
- medium: the image materially supports the text, but another image depicting the same relevant relation could preserve the intended effect
- high: a specific visible identity, object, action, spatial relation, or visual reference is necessary to preserve the intended effect
- text_change_requires_visual_change is true only when an appropriate target-language rewrite would conflict with a visible identity, object, action, spatial relation, or reference in the unchanged image

Apply these definitions identically for both translation directions and every image style.

Return JSON only with:
- text_visual_coupling: one of [low, medium, high]
- text_change_requires_visual_change: boolean
- visual_dependency_notes: one short sentence
"""


class CouplingAnalyzer:
    """Estimate whether text and image can be adapted independently."""

    def __init__(self, vlm_client: Any, config: Any = None) -> None:
        self.client = vlm_client
        self.config = config

    def run(self, plan: TranscreationPlan, image_path: str) -> TranscreationPlan:
        text = plan.source_caption or plan.ocr_text or ""
        prompt = COUPLING_PROMPT.format(
            text=text or "",
            source_summary=plan.source_summary or "",
            core_intent=plan.core_intent or "",
        )
        parsed = self._generate_valid_response(prompt, image_path)
        plan.visual_plan = dict(
            plan.visual_plan or {},
            text_visual_coupling=parsed.get("text_visual_coupling") or "medium",
            visual_dependency_notes=parsed.get("visual_dependency_notes") or "",
            text_change_requires_visual_change=bool(parsed.get("text_change_requires_visual_change")),
        )
        return plan

    def _generate_valid_response(self, prompt: str, image_path: str) -> dict:
        """Retry schema validation once, then fail instead of using a default route."""
        last_error: ValueError | None = None
        for attempt in range(2):
            request_prompt = prompt
            if attempt:
                request_prompt += (
                    "\nYour previous response was invalid. Return all three requested keys "
                    "with an enum, a JSON boolean, and one non-empty sentence."
                )
            raw, _ = self.client.generate(
                request_prompt,
                images=[image_path],
                temperature=0.0,
            )
            try:
                return self._parse_response(raw)
            except ValueError as exc:
                last_error = exc
        raise RuntimeError(
            "Interpreter failed to return a valid text-image coupling response."
        ) from last_error

    def _parse_response(self, raw: str) -> dict:
        text = (raw or "").strip()
        candidates = [text]
        if "```" in text:
            for block in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
                block = block.strip()
                if block:
                    candidates.append(block)
        for candidate in candidates:
            try:
                data = json.loads(candidate)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            if set(data) != {
                "text_visual_coupling",
                "visual_dependency_notes",
                "text_change_requires_visual_change",
            }:
                continue
            notes_value = data.get("visual_dependency_notes")
            coupling_value = data.get("text_visual_coupling")
            requires_change = data.get("text_change_requires_visual_change")
            if not isinstance(notes_value, str) or not notes_value.strip():
                continue
            if not isinstance(coupling_value, str):
                continue
            coupling = coupling_value.strip().lower()
            if coupling not in {"low", "medium", "high"}:
                continue
            if not isinstance(requires_change, bool):
                continue
            return {
                "text_visual_coupling": coupling,
                "visual_dependency_notes": notes_value.strip(),
                "text_change_requires_visual_change": requires_change,
            }
        raise ValueError("Coupling response does not match the requested JSON schema")
