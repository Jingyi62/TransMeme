"""Intention Analyzer - Extract structured semantics from source meme."""

import json
import re
from typing import Any, Optional

from ..schema.transcreation_plan import TranscreationPlan

INTENTION_PROMPT = """Analyze this meme image and any text visible on it. Extract structured semantic information.

Return a JSON object with these exact keys. source_summary, core_intent,
emotion, and humor_mechanism must be non-empty; use empty lists for unknown references:
- source_summary: brief description of the meme content
- core_intent: main message or punchline intent
- emotion: primary emotion (e.g. amusement, sarcasm, frustration)
- humor_mechanism: one of [sarcasm, contrast, wordplay, absurdity, reaction, pun, mockery, other]
- implicit_background: list of cultural/historical references implicit in the meme
- invariant_elements: list of elements that must be preserved in translation (e.g. structure, punchline type)
- literal_traps: list of phrases that should NOT be translated literally
- visual_plan: initial hint with edit_type ("text_overlay"), layout_notes ("top"/"bottom"). Will be refined by CulturalMapper and Orchestrator.

Output JSON only, no markdown."""


class IntentionAnalyzer:
    """Extract structured semantics from source meme (VLM)."""

    def __init__(self, vlm_client: Any, config: Any = None) -> None:
        self.client = vlm_client
        self.config = config

    def run(self, plan: TranscreationPlan, image_path: str) -> TranscreationPlan:
        """Run intention analysis and fill plan fields."""
        text = plan.source_caption or plan.ocr_text or ""
        prompt = INTENTION_PROMPT
        if text:
            prompt = f"Meme text/caption: {text}\n\n{prompt}"

        parsed = self._generate_valid_response(prompt, image_path)
        plan.source_summary = parsed.get("source_summary") or ""
        plan.core_intent = parsed.get("core_intent") or ""
        plan.emotion = parsed.get("emotion") or ""
        plan.humor_mechanism = parsed.get("humor_mechanism") or ""
        plan.implicit_background = parsed.get("implicit_background") or []
        plan.invariant_elements = parsed.get("invariant_elements") or []
        plan.literal_traps = parsed.get("literal_traps") or []
        vp = parsed.get("visual_plan")
        if isinstance(vp, dict) and vp:
            plan.visual_plan = vp
        return plan

    def _generate_valid_response(self, prompt: str, image_path: str) -> dict:
        """Retry schema validation once, then fail instead of inventing state."""
        last_error: ValueError | None = None
        for attempt in range(2):
            request_prompt = prompt
            if attempt:
                request_prompt += (
                    "\n\nYour previous response did not satisfy the requested JSON schema. "
                    "Return one complete JSON object with every requested key and the exact value types."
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
            "Interpreter failed to return a valid intention-analysis response."
        ) from last_error

    def _parse_response(self, raw: str) -> dict:
        """Parse and validate the complete intention-analysis JSON object."""
        defaults = {
            "source_summary": "",
            "core_intent": "",
            "emotion": "",
            "humor_mechanism": "",
            "implicit_background": [],
            "invariant_elements": [],
            "literal_traps": [],
            "visual_plan": {},
        }
        text = (raw or "").strip()
        candidates = self._candidate_json_strings(text)
        for candidate in candidates:
            parsed = self._load_candidate(candidate, defaults)
            if parsed is not None:
                return parsed
        raise ValueError(
            "Intention response is not a complete valid JSON object with the requested schema"
        )

    def _candidate_json_strings(self, raw: str) -> list[str]:
        """Return progressively more permissive JSON candidates."""
        candidates = []
        text = (raw or "").strip()
        if not text:
            return candidates
        candidates.append(text)
        if "```" in text:
            for block in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
                block = block.strip()
                if block:
                    candidates.append(block)
        extracted = self._extract_outer_json_object(text)
        if extracted:
            candidates.append(extracted)
            repaired = self._repair_json_like_text(extracted)
            if repaired != extracted:
                candidates.append(repaired)
        repaired_full = self._repair_json_like_text(text)
        if repaired_full != text:
            candidates.append(repaired_full)
        # preserve order while deduplicating
        out = []
        seen = set()
        for c in candidates:
            if c not in seen:
                out.append(c)
                seen.add(c)
        return out

    def _extract_outer_json_object(self, text: str) -> str:
        start = text.find("{")
        if start < 0:
            return ""
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        return text[start:]

    def _repair_json_like_text(self, text: str) -> str:
        repaired = (text or "").strip()
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
        repaired = re.sub(r"(?m)^\s*//.*$", "", repaired)
        repaired = re.sub(r"(?m)^\s*#.*$", "", repaired)
        # Quote bare visual_plan keys if the model emits Python-ish dicts.
        repaired = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)", r'\1"\2"\3', repaired)
        # Replace single-quoted keys/values with double quotes in simple cases.
        repaired = re.sub(r"'([^']*)'", lambda m: json.dumps(m.group(1), ensure_ascii=False), repaired)
        return repaired.strip()

    def _load_candidate(self, candidate: str, defaults: dict) -> Optional[dict]:
        try:
            data = json.loads(candidate)
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        if set(data) != set(defaults):
            return None
        cleaned = {
            key: self._coerce_value(key, data[key], defaults[key])
            for key in defaults
        }
        if any(value is None for value in cleaned.values()):
            return None
        if not cleaned["source_summary"] or not cleaned["core_intent"] or not cleaned["emotion"]:
            return None
        if cleaned["humor_mechanism"] not in {
            "sarcasm", "contrast", "wordplay", "absurdity", "reaction",
            "pun", "mockery", "other",
        }:
            return None
        visual_plan = cleaned["visual_plan"]
        if set(visual_plan) - {"edit_type", "layout_notes"}:
            return None
        if "edit_type" in visual_plan and visual_plan["edit_type"] != "text_overlay":
            return None
        if "layout_notes" in visual_plan and visual_plan["layout_notes"] not in {"top", "bottom"}:
            return None
        return cleaned

    def _coerce_value(self, key: str, value: Any, default: Any) -> Any:
        if isinstance(default, list):
            if isinstance(value, list):
                if not all(isinstance(v, str) for v in value):
                    return None
                return [v.strip() for v in value if v.strip()]
            return None
        if isinstance(default, dict):
            return value if isinstance(value, dict) else None
        if not isinstance(value, str):
            return None
        return value.strip()
