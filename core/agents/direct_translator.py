"""Direct Translator - 简单直译，用于 pipeline_path=direct。

开源路径下复用 OpenSourceRewriterBackend，因此也会走：
- OpenAI-compatible /v1/chat/completions
- Qwen3-8B
- chat_template_kwargs.enable_thinking=false
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from .rewriter_prompt import build_rewriter_prompt

logger = logging.getLogger(__name__)

def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").strip().lower())


def _is_repetitive_short_expression(text: str) -> bool:
    tokens = [token for token in re.split(r"\s+", (text or "").strip()) if token]
    if len(tokens) < 2 or len(tokens) > 4:
        return False
    normalized_tokens = [_normalize_text(token) for token in tokens]
    if not all(normalized_tokens):
        return False
    if len(set(normalized_tokens)) != 1:
        return False
    return len(normalized_tokens[0]) <= 2


def _is_short_reaction_text(text: str) -> bool:
    normalized = _normalize_text(text)
    if not normalized:
        return False
    if _is_repetitive_short_expression(text):
        return True
    if len(normalized) <= 4 and any(p in normalized for p in ("?", "？", "!", "！")):
        return True
    return False

TRANSLATE_PROMPT = """Translate the following meme text from {source_culture} to {target_culture}.
Keep it concise and preserve the original tone/format (e.g. repetition).
Output ONLY the translation, no explanation.

Text: {text}"""

SHORT_REACTION_PROMPT = """Translate the following short reaction meme text from {source_culture} to {target_culture}.

This is a brief reaction caption on an image, not a full joke setup.
Requirements:
- Keep it extremely short: ideally 1 to 3 words
- Preserve the reaction only: confusion, disbelief, surprise, hesitation, etc.
- Do NOT add a scenario, punchline, subject, or explanation
- Sound natural in target-culture meme usage
- Keep punctuation if it helps the reaction

Output ONLY the translated reaction text.

Text: {text}"""

SHORT_EXPRESSION_PROMPT = """Translate the following short meme expression from {source_culture} to {target_culture}.

This is a very short meme caption, chant, or repeated expression.
Requirements:
- Keep it short and meme-like
- Preserve repetition or rhythmic format when present
- Prefer the smallest adaptation that makes the meaning understandable
- Do NOT invent a new scenario, joke setup, or cultural substitute
- Do NOT turn it into a full sentence unless the source already is one

Output ONLY the translated text.

Text: {text}"""

DIRECT_CANDIDATE_PROMPT = """Generate exactly {num} direct translation candidates for a meme caption from {source_culture} to {target_culture}.

This is still direct translation, not cultural transcreation.
Requirements:
- Do NOT replace cultural referents
- Do NOT invent a new scenario or punchline
- Preserve the original format, repetition, and brevity when possible
- Make the meaning understandable in the target language
- Keep each candidate concise and distinct

Return JSON only as an object with one key, "candidates". Its value must be an
array of exactly {num} objects. Each candidate object must contain exactly:
- text
- trade_off: one of [literal, natural, meme_native]
- confidence: number between 0 and 1

Text: {text}"""


class DirectTranslator:
    """直接翻译 meme 文本，不做文化改写。"""

    def __init__(self, llm_client: Any, config: Any = None) -> None:
        self.client = llm_client
        self.config = config

    def translate(
        self,
        text: str,
        source_culture: str,
        target_culture: str,
    ) -> str:
        """返回翻译后的文本。"""
        text = (text or "").strip()
        if not text:
            return ""
        segments = [line.strip() for line in text.splitlines() if line.strip()]
        if len(segments) > 1:
            translated_segments = [
                self.translate(segment, source_culture, target_culture)
                for segment in segments
            ]
            return "\n".join(seg for seg in translated_segments if seg.strip())

        if getattr(self.config, "mock_mode", False):
            return f"[mock translation] {text}"

        is_short_reaction = _is_short_reaction_text(text)
        is_short_expression = _is_repetitive_short_expression(text)
        if is_short_reaction and not is_short_expression:
            prompt_template = SHORT_REACTION_PROMPT
        elif is_short_expression:
            prompt_template = SHORT_EXPRESSION_PROMPT
        else:
            prompt_template = TRANSLATE_PROMPT
        prompt = prompt_template.format(
            text=text[:500],
            source_culture=source_culture or "zh",
            target_culture=target_culture or "en",
        )
        raw, meta = self._generate_with_backend(prompt, temperature=0.2, max_tokens=200)
        result = (raw or "").strip()
        if result:
            return result
        raise RuntimeError(
            f"Direct translator {meta.get('backend', 'configured')} backend returned empty content."
        )

    def generate_candidates(
        self,
        text: str,
        source_culture: str,
        target_culture: str,
        num_candidates: int = 3,
    ) -> list[dict]:
        text = (text or "").strip()
        if not text:
            return []
        segments = [line.strip() for line in text.splitlines() if line.strip()]
        if len(segments) > 1:
            per_segment = [
                self.generate_candidates(segment, source_culture, target_culture, num_candidates=num_candidates)
                for segment in segments
            ]
            merged = []
            for idx in range(min(len(cands) for cands in per_segment if cands)):
                texts = [cands[idx]["text"] for cands in per_segment]
                confidences = [float(cands[idx].get("confidence", 0.5)) for cands in per_segment]
                merged.append({
                    "text": "\n".join(texts),
                    "trade_off": per_segment[0][idx].get("trade_off", "literal"),
                    "style_tag": "direct_multi_region",
                    "confidence": sum(confidences) / max(1, len(confidences)),
                    "source": "direct_translator",
                })
            if merged:
                return merged[:num_candidates]

        generate_many = getattr(self.client, "generate_many", None)
        if callable(generate_many):
            prompt = build_rewriter_prompt(
                {
                    "source_culture": source_culture,
                    "target_culture": target_culture,
                    "source_text": text[:500],
                    "adaptation_tier": "literal",
                    "adaptation_constraints": [
                        "Use direct translation only.",
                        "Do not replace cultural referents or invent a new scenario.",
                        "Preserve brevity, tone, repetition, and format.",
                    ],
                }
            )
            collected: list[str] = []
            repeated: list[str] = []
            seen: set[str] = set()
            for temperature in (0.7, 0.9, 1.1):
                needed = num_candidates - len(collected)
                if needed <= 0:
                    break
                for output in generate_many(
                    prompt,
                    num_completions=needed,
                    temperature=temperature,
                ):
                    candidate = str(output or "").strip()
                    key = re.sub(r"\s+", " ", candidate).casefold()
                    if candidate and key not in seen:
                        seen.add(key)
                        collected.append(candidate)
                        if len(collected) == num_candidates:
                            break
                    elif candidate:
                        repeated.append(candidate)
            while len(collected) < num_candidates and repeated:
                collected.append(repeated.pop(0))
            if len(collected) != num_candidates:
                raise RuntimeError(
                    "Direct translator open-source backend did not return the required "
                    f"{num_candidates} non-empty caption completions."
                )
            return [
                {
                    "text": candidate,
                    "trade_off": "literal",
                    "style_tag": "direct",
                    "confidence": 0.5,
                    "source": "direct_translator",
                    "generation_mode": "independent_completion",
                }
                for candidate in collected
            ]

        prompt = DIRECT_CANDIDATE_PROMPT.format(
            num=max(1, num_candidates),
            text=text[:500],
            source_culture=source_culture or "zh",
            target_culture=target_culture or "en",
        )
        raw, meta = self._generate_with_backend(
            prompt,
            temperature=0.2,
            max_tokens=400,
            guided_json=self._candidate_schema(num_candidates),
        )
        try:
            return self._parse_candidates(raw, expected_count=num_candidates)
        except ValueError as first_error:
            retry_raw, _ = self._generate_with_backend(
                prompt + "\nYour previous response was invalid. Return exactly the requested JSON array and candidate count.",
                temperature=0.0,
                max_tokens=400,
                guided_json=self._candidate_schema(num_candidates),
            )
            try:
                return self._parse_candidates(retry_raw, expected_count=num_candidates)
            except ValueError as retry_error:
                raise RuntimeError(
                    "Direct translator failed to return the required candidate set."
                ) from retry_error

    def _generate_with_backend(self, prompt: str, **kwargs: Any) -> tuple[str, dict]:
        backend_name = "open_source" if self._is_open_source_backend(self.client) else "closed_source"
        raw = self._call_backend(self.client, prompt, **kwargs)
        logger.info("Direct translator backend=%s", backend_name)
        return raw, {"backend": backend_name}

    def _call_backend(self, backend: Any, prompt: str, **kwargs: Any) -> str:
        response = backend.generate(prompt, **kwargs)
        if isinstance(response, tuple):
            return response[0] or ""
        return response or ""

    def _parse_candidates(self, raw: str, *, expected_count: int | None = None) -> list[dict]:
        raw = (raw or "").strip()
        if not raw:
            raise ValueError("candidate response is empty")
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            raise ValueError("candidate response is not JSON") from exc
        if not isinstance(parsed, dict) or set(parsed) != {"candidates"}:
            raise ValueError("candidate response must be an object containing only candidates")
        items = parsed["candidates"]
        if not isinstance(items, list):
            raise ValueError("candidate response is not an array")
        if expected_count is not None and len(items) != expected_count:
            raise ValueError(f"candidate response must contain exactly {expected_count} items")
        candidates = []
        for item in items:
            if not isinstance(item, dict) or set(item) != {"text", "trade_off", "confidence"}:
                raise ValueError("candidate has an invalid schema")
            text = item.get("text")
            trade_off = item.get("trade_off")
            confidence = item.get("confidence")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("candidate text must be non-empty")
            if trade_off not in {"literal", "natural", "meme_native"}:
                raise ValueError("candidate trade_off is invalid")
            if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
                raise ValueError("candidate confidence must be in [0, 1]")
            candidates.append({
                "text": text.strip(),
                "trade_off": trade_off,
                "style_tag": "direct",
                "confidence": float(confidence),
                "source": "direct_translator",
            })
        return candidates

    def _is_open_source_backend(self, backend: Any) -> bool:
        name = backend.__class__.__name__.lower()
        return "opensource" in name or "rewriterbackend" in name

    def _candidate_schema(self, num_candidates: int) -> dict:
        return {
            "type": "object",
            "properties": {
                "candidates": {
                    "type": "array",
                    "minItems": max(1, num_candidates),
                    "maxItems": max(1, num_candidates),
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "trade_off": {
                                "type": "string",
                                "enum": ["literal", "natural", "meme_native"],
                            },
                            "confidence": {"type": "number"},
                        },
                        "required": ["text", "trade_off", "confidence"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["candidates"],
            "additionalProperties": False,
        }
