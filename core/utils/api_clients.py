"""API client wrappers for DashScope-hosted language models."""

import json
import logging
import re
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


class BaseLLMClient:
    """Base client with retry and error handling."""

    def __init__(
        self,
        api_key: str = "",
        model: str = "",
        max_retries: int = 3,
        timeout: int = 120,
        allow_mock: bool = False,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        self.allow_mock = allow_mock

    def generate(
        self,
        prompt: str,
        images: Optional[list[str]] = None,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> tuple[str, dict]:
        """Generate response. Returns (parsed_text, raw_response_dict)."""
        raise NotImplementedError


class VisionLLMClient(BaseLLMClient):
    """VLM client for multimodal understanding (qwen3-vl-plus)."""

    def generate(
        self,
        prompt: str,
        images: Optional[list[str]] = None,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> tuple[str, dict]:
        """Call VLM API. Supports mock mode."""
        if not self.api_key:
            if not self.allow_mock:
                raise RuntimeError(
                    "VisionLLMClient requires DASHSCOPE_API_KEY. "
                    "Use --mock only for explicit mock runs."
                )
            return self._mock_generate(prompt, images, temperature)
        for attempt in range(self.max_retries):
            try:
                from dashscope import MultiModalConversation
                started = time.perf_counter()
                logger.info(
                    "VLM request start model=%s attempt=%d images=%d prompt_chars=%d",
                    self.model or "qwen3-vl-plus",
                    attempt + 1,
                    len(images or []),
                    len(prompt or ""),
                )

                msg = [{"role": "user", "content": []}]
                for img in (images or []):
                    msg[0]["content"].append({"image": f"file://{img}"})
                msg[0]["content"].append({"text": prompt})

                r = MultiModalConversation.call(
                    model=self.model or "qwen3-vl-plus",
                    messages=msg,
                    api_key=self.api_key,
                    temperature=temperature,
                    enable_thinking=False,
                )
                if r.status_code == 200:
                    text = r.output.choices[0].message.content[0]["text"]
                    logger.info(
                        "VLM request done model=%s attempt=%d elapsed=%.2fs response_chars=%d",
                        self.model or "qwen3-vl-plus",
                        attempt + 1,
                        time.perf_counter() - started,
                        len(text or ""),
                    )
                    # Raw provider payloads may contain request metadata and are
                    # intentionally not returned or persisted by the public client.
                    return text, {"status": "ok"}
                raise RuntimeError(f"API error: {r.code}")
            except Exception as e:
                logger.warning("VLM call failed (attempt %d): %s", attempt + 1, e)
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2**attempt)
        return "", {}

    def _mock_generate(
        self,
        prompt: str,
        images: Optional[list[str]],
        temperature: float,
    ) -> tuple[str, dict]:
        """Mock response for testing."""
        if "text_visual_coupling" in prompt and "visual_dependency_notes" in prompt:
            return json.dumps({
                "text_visual_coupling": "medium",
                "text_change_requires_visual_change": False,
                "visual_dependency_notes": "The image supports the caption without requiring a specific culture-bound referent.",
            }), {"mock": True}
        if "Final target text:" in prompt:
            mock_caption = (
                "模拟梗图"
                if "native Chinese" in prompt or "in Chinese only" in prompt
                else "Mock target meme"
            )
            return (
                "Core intent: mock intent\n"
                "Humor mechanism: mock contrast\n"
                "Adaptation decision: minimal_rephrase\n"
                "Visual change needed: none\n"
                "Preserve elements:\n- main subject\n- composition\n"
                "Change elements:\n- meme text\n"
                f"Final target text: {mock_caption}\n"
                "Edit brief:\n- replace the source text\n- preserve the image\n- keep it readable",
                {"mock": True},
            )
        return json.dumps({
            "source_summary": "Mock summary of meme",
            "core_intent": "satire",
            "emotion": "amusement",
            "humor_mechanism": "sarcasm",
            "implicit_background": ["cultural reference"],
            "invariant_elements": ["contrast", "exaggeration"],
            "literal_traps": [],
            "visual_plan": {},
        }), {"mock": True}


class TextLLMClient(BaseLLMClient):
    """Text LLM client (qwen3-max)."""

    def generate(
        self,
        prompt: str,
        images: Optional[list[str]] = None,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> tuple[str, dict]:
        """Call text LLM API."""
        if not self.api_key:
            if not self.allow_mock:
                raise RuntimeError(
                    "TextLLMClient requires DASHSCOPE_API_KEY. Use --mock only for explicit mock runs."
                )
            return self._mock_generate(prompt, temperature)
        for attempt in range(self.max_retries):
            try:
                from dashscope import Generation
                started = time.perf_counter()
                logger.info(
                    "LLM request start model=%s attempt=%d prompt_chars=%d",
                    self.model or "qwen3-max",
                    attempt + 1,
                    len(prompt or ""),
                )

                messages = [{"role": "user", "content": prompt}]
                r = Generation.call(
                    model=self.model or "qwen3-max",
                    messages=messages,
                    api_key=self.api_key,
                    temperature=temperature,
                    max_tokens=kwargs.get("max_tokens", 1500),
                    enable_thinking=False,
                )
                if r.status_code == 200:
                    text = ""
                    if hasattr(r.output, "text") and r.output.text:
                        text = r.output.text
                    elif hasattr(r.output, "choices") and r.output.choices:
                        c = r.output.choices[0]
                        if hasattr(c, "message") and hasattr(c.message, "content"):
                            text = c.message.content or ""
                    logger.info(
                        "LLM request done model=%s attempt=%d elapsed=%.2fs response_chars=%d",
                        self.model or "qwen3-max",
                        attempt + 1,
                        time.perf_counter() - started,
                        len(text or ""),
                    )
                    return str(text) if text else "", {"status": "ok"}
                raise RuntimeError(f"API error: {getattr(r, 'code', r.status_code)}")
            except Exception as e:
                logger.warning("LLM call failed (attempt %d): %s", attempt + 1, e)
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2**attempt)
        return "", {}

    def _mock_generate(self, prompt: str, temperature: float) -> tuple[str, dict]:
        # Return valid JSON for cultural mapper / critic
        if "coordination policy" in prompt and "revise_caption" in prompt:
            return json.dumps({
                "action": "accept",
                "reason": "Mock Critic feedback satisfies the offline acceptance condition.",
            }), {"mock": True}
        if "culture_specific" in prompt or "adaptation_strategy" in prompt:
            return json.dumps({
                "comprehension_gap": "low",
                "adaptation_tier": "understandable_as_is",
                "minimal_adaptation_sufficient": True,
                "culture_specific_elements": ["mock_element"],
                "target_equivalents": ["mock_equivalent"],
                "adaptation_strategy": ["replace"],
                "target_style_constraints": ["casual"],
                "risk_flags": [],
                "visual_cultural_gap": "low",
                "visual_cultural_adaptation_needed": False,
                "requires_visual_entity_replacement": False,
                "visual_element_mappings": [],
                "visual_edit_instruction": "",
                "visual_plan_hints": {},
            }), {"mock": True}
        if "candidates" in prompt.lower() or "intent_score" in prompt:
            label_match = re.search(
                r"anonymous candidate labels in this call are:\s*([A-Z](?:\s*,\s*[A-Z])*)",
                prompt,
                re.I,
            )
            labels = (
                [item.strip() for item in label_match.group(1).split(",")]
                if label_match
                else ["A"]
            )
            return json.dumps({
                "candidate_scores": {
                    label: {"intent_score": 4, "humor_score": 4, "cultural_fit_score": 4, "synergy_score": 4}
                    for label in labels
                },
                "best_candidate": labels[0],
                "overall_score": 4,
                "should_revise": False,
                "revision_target": None,
                "revision_instruction": None,
                "strengths": ["mock"],
                "weaknesses": [],
            }), {"mock": True}
        return "Mock text response", {"mock": True}


class JudgeClient(TextLLMClient):
    """Judge/critic LLM client."""

    pass
