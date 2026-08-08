"""Caption generation backends and candidate selection."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from .rewriter_prompt import build_rewriter_prompt
from ..schema.transcreation_plan import TranscreationPlan

logger = logging.getLogger(__name__)


def _call_openai_compatible(
    base_url: str,
    model: str,
    prompt: str,
    api_key: str = "",
    temperature: float = 0.5,
    guided_json: Optional[Dict[str, Any]] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> str:
    """Call OpenAI-compatible API (e.g. vLLM). Returns generated text."""
    outputs = _call_openai_compatible_many(
        base_url,
        model,
        prompt,
        num_completions=1,
        api_key=api_key,
        temperature=temperature,
        guided_json=guided_json,
        response_format=response_format,
    )
    return outputs[0] if outputs else ""


def _call_openai_compatible_many(
    base_url: str,
    model: str,
    prompt: str,
    num_completions: int,
    api_key: str = "",
    temperature: float = 0.7,
    guided_json: Optional[Dict[str, Any]] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Sample independent completions from an OpenAI-compatible endpoint."""
    import requests

    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 1500,
        "n": max(1, int(num_completions)),
        # DashScope's OpenAI-compatible Qwen3 API reads this top-level flag.
        # vLLM reads the chat-template flag below; sending both keeps the
        # caption-only, non-thinking completion boundary aligned on either.
        "enable_thinking": False,
        # Qwen3 served by vLLM supports disabling think output via chat_template_kwargs.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if guided_json:
        payload["guided_json"] = guided_json
    elif response_format:
        payload["response_format"] = response_format
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    r = requests.post(url, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
        raise RuntimeError("OpenAI-compatible Rewriter returned an invalid response schema")
    outputs = []
    for choice in data["choices"]:
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise RuntimeError("OpenAI-compatible Rewriter returned an invalid choice")
        content = choice["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI-compatible Rewriter returned an empty completion")
        outputs.append(content.strip())
    if len(outputs) != max(1, int(num_completions)):
        raise RuntimeError(
            "OpenAI-compatible Rewriter returned an unexpected completion count"
        )
    return outputs

REWRITE_PROMPT = """Write exactly {num} target-culture meme captions.

Source culture: {source_culture}
Target culture: {target_culture}
Source caption: {source_caption}
Core intent: {core_intent}
Literal traps to avoid: {literal_traps}
Culture-specific elements: {culture_specific_elements}
Target-culture equivalents: {target_equivalents}
Target style constraints: {target_style_constraints}
Risk flags: {risk_flags}

Requirements:
- You MUST return exactly {num} candidates, not 1 and not 2
- The {num} candidates must be meaningfully distinct in wording, tone, or framing
- Do not repeat the same caption with trivial punctuation-only changes
- keep the humor and meaning
- keep the caption natural
- keep the length close to the source unless the extra constraints below require otherwise
- Do NOT fall back to a forbidden literal gloss that was explicitly rejected in Literal traps to avoid
- If a source phrase is marked as non-literal in Literal traps to avoid, rewrite for function, tone, and meme register instead of word-for-word meaning
- follow these extra constraints when relevant:
{adaptation_guidance}

Return JSON only.
Return one top-level object with key "candidates".
The value of "candidates" must be an array of exactly {num} objects.
Format:
{{"candidates": [
  {{"text": "...", "confidence": 0.8}},
  {{"text": "...", "confidence": 0.7}},
  {{"text": "...", "confidence": 0.6}}
]}}"""

MINIMAL_REPHRASE_APPENDIX = """
This case is NOT a full cultural substitution.
It is a minimal rephrase case:
- keep the caption short
- do not invent a new scenario, punchline, or narrative
- do not add emojis unless the source already implies them
- preserve repetition or chant-like rhythm when present
- prefer concise phrase-level captions over full sentences
- avoid becoming unnecessarily longer or more explanatory than the source
- do not introduce new concrete entities, characters, animals, objects, or props that are not in the source
- do not add filler, slang, or domain-specific framing unless the source supports that register or domain
- if the source is only a short phrase, prefer another short phrase, not a sentence
- if the source is repetitive, keep the result repetitive or chant-like instead of expanding it into explanation
"""

SHORT_LABEL_APPENDIX = """
SHORT LABEL MODE (required):
- The source text here is a very short meme label, not a full sentence
- Keep each target segment extremely short: ideally 1 to 3 words
- Do NOT add parentheticals, explanations, narration, or scene description
- Do NOT explain the joke in text
- If the same short label repeats across regions, keep the same short target label across regions
- Prefer a punchy label over a grammatical sentence
"""

STRICT_JSON_RETRY_APPENDIX = """
OUTPUT FORMAT REMINDER (required):
- Return valid JSON only
- Return one top-level object with key "candidates"
- The value of "candidates" must be a JSON array
- The array must contain exactly 3 candidate objects when asked for 3
- Each candidate must be distinct; do not repeat the same text
- Do not use markdown fences
- Do not add any explanation before or after the JSON
"""

REVISION_APPENDIX = """
CRITIC-GUIDED REVISION (required):
- The previous candidates were rejected by the critic
- Address this revision target: {revision_target}
- Follow this revision instruction: {revision_instruction}
- Correct these reported weaknesses: {weaknesses}
- Produce newly revised candidates; do not merely repeat the rejected wording
"""


class LLMRewriterBackend:
    """Qwen3-Max caption backend used by the A2 replacement ablation."""

    def __init__(self, llm_client: Any, config: Any = None) -> None:
        self.client = llm_client
        self.config = config

    def generate(self, prompt: str, temperature: float = 0.7, **kwargs: Any) -> str:
        """Generate captions via API."""
        text, _ = self.client.generate(prompt, temperature=temperature, **kwargs)
        return text or "[]"


class OpenSourceRewriterBackend:
    """Default remote OpenAI-compatible rewriter backend; no silent fallback."""

    def __init__(self, model_path: str = "", config: Any = None) -> None:
        self.model_path = model_path or ""
        self.config = config
        self._api_base = getattr(config, "rewriter_api_base", "") or self.model_path
        self._api_key = getattr(config, "rewriter_api_key", "") if config else ""
        self._model = getattr(config, "rewriter_model", "Qwen3-8B") if config else "Qwen3-8B"

    def _get_api_base(self) -> str:
        """Return the configured HTTP(S) OpenAI-compatible endpoint."""
        if self._api_base and self._api_base.startswith(("http://", "https://")):
            return self._api_base.rstrip("/")
        if self.model_path and self.model_path.startswith(("http://", "https://")):
            return self.model_path.rstrip("/")
        return ""

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate captions through an HTTP text endpoint."""
        base = self._get_api_base()
        if not base:
            raise RuntimeError(
                "OpenSourceRewriterBackend requires an HTTP(S) OpenAI-compatible "
                "endpoint in REWRITER_API_BASE."
            )
        api_base = base if base.rstrip("/").endswith("/v1") else base.rstrip("/") + "/v1"
        text = _call_openai_compatible(
            api_base,
            self._model,
            prompt,
            api_key=self._api_key,
            temperature=kwargs.get("temperature", 0.5),
            guided_json=kwargs.get("guided_json"),
            response_format=kwargs.get("response_format"),
        )
        if not text or not text.strip():
            raise RuntimeError("OpenSourceRewriterBackend: vLLM 返回空内容。")
        return text.strip()

    def generate_many(self, prompt: str, num_completions: int, **kwargs: Any) -> List[str]:
        """Sample independent caption completions."""
        base = self._get_api_base()
        if not base:
            raise RuntimeError(
                "OpenSourceRewriterBackend requires an HTTP(S) OpenAI-compatible "
                "endpoint in REWRITER_API_BASE."
            )
        api_base = base if base.rstrip("/").endswith("/v1") else base.rstrip("/") + "/v1"
        outputs = _call_openai_compatible_many(
            api_base,
            self._model,
            prompt,
            num_completions=num_completions,
            api_key=self._api_key,
            temperature=kwargs.get("temperature", 0.7),
        )
        if not outputs:
            raise RuntimeError("OpenSourceRewriterBackend: vLLM returned no completions")
        return outputs


class HumorRewriter:
    """Generate multiple caption candidates from the configured backend."""

    def __init__(self, backend: Any, config: Any = None) -> None:
        self.backend = backend
        self.config = config

    def run(self, plan: TranscreationPlan) -> TranscreationPlan:
        """Generate candidates and fill plan.caption_candidates."""
        plan.caption_candidates = self.generate_candidates(plan, num_candidates=3)
        return plan

    def generate_candidates(
        self,
        plan: TranscreationPlan,
        num_candidates: int = 3,
    ) -> List[dict]:
        """Generate caption candidates."""
        source_text = plan.source_caption or plan.ocr_text or ""
        source_segments = [line.strip() for line in source_text.splitlines() if line.strip()]
        if len(source_segments) > 1:
            logger.info(
                "HumorRewriter per-segment generation sample_id=%s source_segments=%d",
                plan.sample_id,
                len(source_segments),
            )
            return self._generate_multi_segment_fallback(plan, source_segments, num_candidates)
        return self._generate_for_source_text(plan, source_text, num_candidates)

    def generate_segment_candidates(
        self,
        plan: TranscreationPlan,
        segment_index: int,
        segment_count: int,
        feedback: Optional[dict] = None,
    ) -> List[dict]:
        """Generate one-line candidates for one OCR region in a multi-region meme."""
        constraint = (
            f"This is text region {segment_index + 1} of {segment_count}. "
            "Generate only the target text for this source region. "
            "Return exactly one non-empty line. Do not include, translate, quote, "
            "or repeat text from any other region of the meme."
        )
        if feedback:
            weaknesses = feedback.get("weaknesses") or []
            if isinstance(weaknesses, str):
                weaknesses = [weaknesses]
            constraint += "\n" + REVISION_APPENDIX.format(
                revision_target=str(feedback.get("revision_target") or "caption"),
                revision_instruction=str(
                    feedback.get("revision_instruction") or "Improve the rejected candidates."
                ),
                weaknesses=self._format_prompt_list(weaknesses, default="None specified."),
            )
        segment_plan = TranscreationPlan.from_dict(plan.to_dict())
        segment_plan.visual_plan = dict(
            segment_plan.visual_plan or {}, single_region_output=True
        )
        return self._generate_for_source_text(
            segment_plan,
            segment_plan.source_caption or segment_plan.ocr_text or "",
            3,
            extra_guidance=constraint,
        )

    def _generate_for_source_text(
        self,
        plan: TranscreationPlan,
        source_text: str,
        num_candidates: int,
        extra_guidance: str = "",
    ) -> List[dict]:
        generate_many = getattr(self.backend, "generate_many", None)
        if callable(generate_many):
            return self._generate_aligned_completions(
                plan,
                source_text,
                num_candidates,
                extra_guidance=extra_guidance,
            )
        rephrase_guidance = ""
        visual_plan = plan.visual_plan or {}
        if visual_plan.get("text_adaptation_level") == "minimal_rephrase":
            rephrase_guidance = MINIMAL_REPHRASE_APPENDIX
        short_label_guidance = self._short_label_guidance(source_text)
        adaptation_guidance = "\n".join(
            part for part in [rephrase_guidance, short_label_guidance, extra_guidance] if part
        ).strip() or "None."
        literal_traps = self._format_prompt_list(
            plan.literal_traps,
            default="None.",
        )
        culture_specific_elements = self._format_prompt_list(
            plan.culture_specific_elements,
            default="None.",
        )
        target_equivalents = self._format_prompt_list(
            plan.target_equivalents,
            default="None.",
        )
        target_style_constraints = self._format_prompt_list(
            plan.target_style_constraints,
            default="None.",
        )
        risk_flags = self._format_prompt_list(
            plan.risk_flags,
            default="None.",
        )
        prompt = REWRITE_PROMPT.format(
            num=num_candidates,
            source_culture=plan.source_culture,
            target_culture=plan.target_culture,
            source_caption=source_text,
            core_intent=plan.core_intent or "humor",
            literal_traps=literal_traps,
            culture_specific_elements=culture_specific_elements,
            target_equivalents=target_equivalents,
            target_style_constraints=target_style_constraints,
            risk_flags=risk_flags,
            adaptation_guidance=adaptation_guidance,
        )
        raw = self.backend.generate(
            prompt,
            temperature=0.5,
            guided_json=self._candidate_schema(num_candidates),
        )
        try:
            return self._parse_candidates(raw, expected_count=num_candidates)
        except Exception as exc:
            logger.warning("HumorRewriter first response failed schema validation sample_id=%s", plan.sample_id)
            retry_prompt = (
                prompt
                + "\n\n"
                + STRICT_JSON_RETRY_APPENDIX
            )
            retry_raw = self.backend.generate(
                retry_prompt,
                temperature=0.3,
                guided_json=self._candidate_schema(num_candidates),
            )
            try:
                return self._parse_candidates(retry_raw, expected_count=num_candidates)
            except Exception as retry_exc:
                logger.error("HumorRewriter retry failed schema validation sample_id=%s", plan.sample_id)
                raise

    def _generate_aligned_completions(
        self,
        plan: TranscreationPlan,
        source_text: str,
        num_candidates: int,
        extra_guidance: str = "",
    ) -> List[dict]:
        """Sample independent completions from a remote text endpoint."""
        context = {
            "source_culture": plan.source_culture,
            "target_culture": plan.target_culture,
            "source_text": source_text,
            "core_intent": plan.core_intent,
            "humor_mechanism": plan.humor_mechanism,
            "transcreation_mode": plan.transcreation_mode,
            "literal_traps": plan.literal_traps,
            "culture_specific_elements": plan.culture_specific_elements,
            "target_equivalents": plan.target_equivalents,
            "target_style_constraints": plan.target_style_constraints,
            "risk_flags": plan.risk_flags,
            "visual_plan": plan.visual_plan,
            "adaptation_constraints": extra_guidance,
        }
        prompt = build_rewriter_prompt(context)
        collected: List[str] = []
        repeated: List[str] = []
        seen: set[str] = set()
        # Duplicate stochastic samples are retried with the exact same context;
        # changing the prompt here would reintroduce a train/inference mismatch.
        for temperature in (0.7, 0.9, 1.1):
            needed = num_candidates - len(collected)
            if needed <= 0:
                break
            outputs = self.backend.generate_many(
                prompt,
                num_completions=needed,
                temperature=temperature,
            )
            for output in outputs:
                text = str(output or "").strip()
                if (plan.visual_plan or {}).get("single_region_output") and any(
                    line.strip() for line in text.splitlines()[1:]
                ):
                    continue
                key = re.sub(r"\s+", " ", text).casefold()
                if text and key not in seen:
                    seen.add(key)
                    collected.append(text)
                    if len(collected) == num_candidates:
                        break
                elif text:
                    repeated.append(text)
        # The workflow requires three generated candidates, not three unique
        # strings. Prefer diversity, but retain genuine repeated provider
        # samples instead of inventing alternatives.
        while len(collected) < num_candidates and repeated:
            collected.append(repeated.pop(0))
        if len(collected) != num_candidates:
            raise RuntimeError(
                "HumorRewriter: open-source backend did not return the required "
                f"{num_candidates} non-empty caption completions"
            )
        return [
            {
                "text": text,
                "confidence": 0.5,
                "source": "rewriter",
                "generation_mode": "independent_completion",
            }
            for text in collected
        ]

    def _generate_multi_segment_fallback(
        self,
        plan: TranscreationPlan,
        source_segments: List[str],
        num_candidates: int,
        extra_guidance: str = "",
    ) -> List[dict]:
        segment_candidate_lists: List[List[dict]] = []
        for segment in source_segments:
            segment_candidate_lists.append(
                self._generate_for_source_text(
                    plan,
                    segment,
                    num_candidates,
                    extra_guidance=extra_guidance,
                )
            )
        if not segment_candidate_lists:
            return []
        usable = min(len(items) for items in segment_candidate_lists if items)
        merged: List[dict] = []
        for idx in range(min(num_candidates, usable)):
            merged.append({
                "text": "\n".join(items[idx].get("text", "") for items in segment_candidate_lists),
                "trade_off": segment_candidate_lists[0][idx].get("trade_off"),
                "style_tag": "multi_region",
                "confidence": sum(float(items[idx].get("confidence", 0.5)) for items in segment_candidate_lists) / len(segment_candidate_lists),
                "source": "rewriter",
            })
        return merged

    def rewrite_with_feedback(
        self,
        plan: TranscreationPlan,
        feedback: dict,
    ) -> List[dict]:
        """Regenerate candidates while explicitly applying critic feedback."""
        feedback = feedback or {}
        weaknesses = feedback.get("weaknesses") or []
        if isinstance(weaknesses, str):
            weaknesses = [weaknesses]
        revision_guidance = REVISION_APPENDIX.format(
            revision_target=str(feedback.get("revision_target") or "caption"),
            revision_instruction=str(
                feedback.get("revision_instruction") or "Improve the rejected candidates."
            ),
            weaknesses=self._format_prompt_list(weaknesses, default="None specified."),
        )
        source_text = plan.source_caption or plan.ocr_text or ""
        source_segments = [line.strip() for line in source_text.splitlines() if line.strip()]
        if len(source_segments) > 1:
            return self._generate_multi_segment_fallback(
                plan,
                source_segments,
                3,
                extra_guidance=revision_guidance,
            )
        return self._generate_for_source_text(
            plan,
            source_text,
            3,
            extra_guidance=revision_guidance,
        )

    def _parse_candidates(self, raw: str, *, expected_count: int | None = None) -> List[dict]:
        """Parse candidate JSON。解析失败或空结果时抛出异常，无回退。"""
        raw = (raw or "").strip()
        candidates = [raw]
        if "```" in raw:
            for block in re.findall(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE):
                block = block.strip()
                if block:
                    candidates.append(block)
        extracted = self._extract_json_candidate(raw)
        if extracted:
            candidates.append(extracted)
        parsed = None
        last_error = None
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                break
            except json.JSONDecodeError as e:
                last_error = e
                continue
        if parsed is None:
            raise RuntimeError(f"HumorRewriter: caption 候选 JSON 解析失败: {last_error}") from last_error
        if not isinstance(parsed, dict) or set(parsed) != {"candidates"}:
            raise RuntimeError("HumorRewriter: response must contain only the candidates key.")
        arr = parsed["candidates"]
        if not isinstance(arr, list):
            raise RuntimeError("HumorRewriter: caption 候选应为 JSON 数组。")
        if expected_count is not None and len(arr) != expected_count:
            raise RuntimeError(
                f"HumorRewriter: expected exactly {expected_count} caption candidates."
            )
        out = []
        for item in arr:
            if not isinstance(item, dict):
                raise RuntimeError("HumorRewriter: each caption candidate must be an object.")
            if set(item) - {"text", "confidence"}:
                raise RuntimeError("HumorRewriter: candidate contains unexpected keys.")
            text = item.get("text")
            confidence = item.get("confidence", 0.5)
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError("HumorRewriter: candidate text must be non-empty.")
            if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
                raise RuntimeError("HumorRewriter: candidate confidence must be in [0, 1].")
            c = {
                "text": text.strip(),
                "confidence": float(confidence),
                "source": "rewriter",
            }
            out.append(c)
        return out

    def _short_label_guidance(self, source_caption: str) -> str:
        segments = [line.strip() for line in (source_caption or "").splitlines() if line.strip()]
        if not segments:
            return ""
        if not all(self._is_short_label_segment(seg) for seg in segments):
            return ""
        return SHORT_LABEL_APPENDIX

    def _is_short_label_segment(self, text: str) -> bool:
        stripped = (text or "").strip()
        if not stripped:
            return False
        token_count = len([token for token in re.split(r"\s+", stripped) if token])
        if token_count <= 3:
            return True
        return len(stripped) <= 8

    def _extract_json_candidate(self, text: str) -> str:
        if not text:
            return ""
        for opener, closer in (("{", "}"), ("[", "]")):
            start = text.find(opener)
            if start < 0:
                continue
            depth = 0
            in_string = False
            escape = False
            for idx in range(start, len(text)):
                ch = text[idx]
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
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        return text[start:idx + 1]
        return ""

    def _candidate_schema(self, num_candidates: int) -> Dict[str, Any]:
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
                            "confidence": {"type": "number"},
                        },
                        "required": ["text", "confidence"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["candidates"],
            "additionalProperties": False,
        }

    def _format_prompt_list(self, values: Any, default: str = "None.") -> str:
        items = [str(item).strip() for item in (values or []) if str(item).strip()]
        if not items:
            return default
        return "\n".join(f"- {item}" for item in items)
