"""Cultural Mapper - Map source elements to target culture."""
import json
from typing import Any, List

from ..schema.transcreation_plan import TranscreationPlan

MAPPING_PROMPT = """You are a cross-cultural meme adaptation expert. Given source culture analysis, produce a mapping plan.

Source culture: {source_culture}
Target culture: {target_culture}

Analysis:
- Core intent: {core_intent}
- Humor mechanism: {humor_mechanism}
- Literal traps to avoid: {literal_traps}
- Culture-specific elements: {culture_elements}
- Implicit background: {implicit_background}
- Invariant visual elements: {invariant_elements}
- Text-image coupling: {text_visual_coupling}
- Visual dependency notes: {visual_dependency_notes}

Do not assume that either preservation or cultural substitution is preferable. Judge the minimum adaptation required for target-culture comprehension, using the same criteria in both directions.

Use this decision ladder:
1. understandable_as_is: target viewers can basically understand it after direct translation
2. needs_explanation_or_rephrasing: target viewers need light rephrasing, but no culture/entity substitution
3. needs_cultural_substitution: target viewers would likely miss the joke unless culture-specific referents are replaced

Only choose needs_cultural_substitution when ALL are true:
- the comprehension gap is high
- the joke structure would be lost without substitution
- direct translation or light rephrasing is not enough

Output JSON with:
- comprehension_gap: one of [low, medium, high]
- adaptation_tier: one of [understandable_as_is, needs_explanation_or_rephrasing, needs_cultural_substitution]
- minimal_adaptation_sufficient: boolean
- culture_specific_elements: list of items that need cultural adaptation
- target_equivalents: list of corresponding target-culture equivalents (aligned by index)
- adaptation_strategy: list of strategies, each one of [preserve, replace, generalize, omit]
- target_style_constraints: list of style constraints for target caption
- risk_flags: list of risks from [stereotype, offensiveness, shallow_mapping, misinformation_like] or empty
- visual_cultural_gap: one of [low, medium, high], based on whether target viewers can understand the visual referents in the image
- visual_cultural_adaptation_needed: boolean, true only if the image itself contains culture-specific visual information that likely needs adaptation
- requires_visual_entity_replacement: boolean, true only if the image subject/entity itself must be changed and minimal adaptation is insufficient
- visual_element_mappings: list of objects describing concrete visual substitutions. Each item should contain:
  - source_element: original visual referent
  - target_element: target-culture visual referent
  - element_role: one of [subject, object, symbol, scene, text_style, prop]
  - preserve_attributes: list of attributes that should stay unchanged (pose, expression, framing, etc.)
  - rationale: short reason for the mapping
- visual_edit_instruction: short instruction for any required visual change, or empty if visual_cultural_adaptation_needed is false
- visual_plan_hints: optional object to refine visual_plan (e.g. layout_notes, target_culture_layout_preference)

Important:
- Treat Literal traps to avoid as hard constraints.
- Do not propose any target_equivalent that repeats or lightly paraphrases a forbidden literal gloss from Literal traps to avoid.
- If a source phrase is marked as non-literal, preserve its pragmatic function, tone, and meme register rather than its surface words.
- Only output visual_element_mappings when a visual substitution is actually required for execution.
- If requires_visual_entity_replacement is false, visual_element_mappings must be an empty list.
- If visual_cultural_adaptation_needed is false, visual_element_mappings must be an empty list.
- Do not output "suggested" or "optional" visual mappings. Either a visual replacement is required, or the list must stay empty.

Output JSON only."""


class CulturalMapper:
    """Map culture-specific elements to target culture."""

    def __init__(self, llm_client: Any, config: Any = None) -> None:
        self.client = llm_client
        self.config = config

    def run(self, plan: TranscreationPlan) -> TranscreationPlan:
        """Run cultural mapping."""
        culture_elements = plan.culture_specific_elements or plan.implicit_background or ["general"]

        prompt = MAPPING_PROMPT.format(
            source_culture=plan.source_culture,
            target_culture=plan.target_culture,
            core_intent=plan.core_intent or "unknown",
            humor_mechanism=plan.humor_mechanism or "unknown",
            literal_traps=plan.literal_traps or [],
            culture_elements=culture_elements,
            implicit_background=plan.implicit_background or [],
            invariant_elements=plan.invariant_elements or [],
            text_visual_coupling=(plan.visual_plan or {}).get("text_visual_coupling") or "unknown",
            visual_dependency_notes=(plan.visual_plan or {}).get("visual_dependency_notes") or "",
        )

        parsed = self._generate_valid_response(prompt)

        plan.culture_specific_elements = parsed.get("culture_specific_elements") or []
        plan.target_equivalents = parsed.get("target_equivalents") or []
        plan.adaptation_strategy = parsed.get("adaptation_strategy") or []
        plan.target_style_constraints = parsed.get("target_style_constraints") or []
        plan.risk_flags = parsed.get("risk_flags") or []
        visual_plan = dict(plan.visual_plan or {})
        visual_plan["comprehension_gap"] = parsed.get("comprehension_gap") or "medium"
        visual_plan["adaptation_tier"] = parsed.get("adaptation_tier") or "needs_explanation_or_rephrasing"
        visual_plan["minimal_adaptation_sufficient"] = bool(parsed.get("minimal_adaptation_sufficient"))
        visual_plan["visual_cultural_gap"] = parsed.get("visual_cultural_gap") or "low"
        visual_plan["visual_cultural_adaptation_needed"] = bool(parsed.get("visual_cultural_adaptation_needed"))
        visual_plan["text_adaptation_level"] = self._text_adaptation_level(parsed)
        requires_visual_replacement = self._should_replace_visual_entity(parsed)
        visual_plan["requires_entity_replacement"] = requires_visual_replacement
        visual_mappings = parsed.get("visual_element_mappings") or []
        plan.visual_element_mappings = visual_mappings if requires_visual_replacement else []
        if requires_visual_replacement:
            plan.visual_plan = dict(
                visual_plan,
                requires_entity_replacement=True,
                visual_element_mappings=visual_mappings,
                visual_edit_instruction=parsed.get("visual_edit_instruction") or "",
            )
        else:
            visual_plan.pop("visual_element_mappings", None)
            if parsed.get("visual_cultural_adaptation_needed"):
                visual_plan["visual_edit_instruction"] = parsed.get("visual_edit_instruction") or ""
            else:
                visual_plan.pop("visual_edit_instruction", None)
            plan.visual_plan = visual_plan
        hints = parsed.get("visual_plan_hints")
        if isinstance(hints, dict) and hints:
            plan.visual_plan = dict(plan.visual_plan or {}, **hints)
        return plan

    def _generate_valid_response(self, prompt: str) -> dict:
        """Retry schema validation once, then fail without fabricated defaults."""
        last_error: ValueError | None = None
        for attempt in range(2):
            request_prompt = prompt
            if attempt:
                request_prompt += (
                    "\n\nYour previous response did not satisfy the requested schema. "
                    "Return one complete JSON object with every requested key, exact enums, "
                    "JSON booleans, and arrays of the requested types."
                )
            raw, _ = self.client.generate(request_prompt, temperature=0.0)
            try:
                return self._parse_response(raw)
            except ValueError as exc:
                last_error = exc
        raise RuntimeError(
            "cultural-mapping failed to return a valid response."
        ) from last_error

    def _parse_response(self, raw: str) -> dict:
        defaults = {
            "comprehension_gap": "medium",
            "adaptation_tier": "needs_explanation_or_rephrasing",
            "minimal_adaptation_sufficient": True,
            "culture_specific_elements": [],
            "target_equivalents": [],
            "adaptation_strategy": [],
            "target_style_constraints": [],
            "risk_flags": [],
            "visual_cultural_gap": "low",
            "visual_cultural_adaptation_needed": False,
            "requires_visual_entity_replacement": False,
            "visual_element_mappings": [],
            "visual_edit_instruction": "",
            "visual_plan_hints": {},
        }
        text = str(raw or "").strip()
        candidates = [text]
        if "```" in text:
            import re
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
        for candidate in candidates:
            try:
                data = json.loads(candidate)
                return self._validate_mapping(data, defaults)
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        raise ValueError("Cultural-mapping response does not match the requested JSON schema")

    def _validate_mapping(self, data: Any, defaults: dict) -> dict:
        required = set(defaults) - {"visual_plan_hints"}
        allowed = set(defaults)
        if not isinstance(data, dict) or not required.issubset(data):
            raise ValueError("mapping response is missing required keys")
        if set(data) - allowed:
            raise ValueError("mapping response contains unknown keys")
        gap = self._require_enum(data["comprehension_gap"], {"low", "medium", "high"}, "comprehension_gap")
        visual_gap = self._require_enum(data["visual_cultural_gap"], {"low", "medium", "high"}, "visual_cultural_gap")
        tier = self._require_enum(
            data["adaptation_tier"],
            {"understandable_as_is", "needs_explanation_or_rephrasing", "needs_cultural_substitution"},
            "adaptation_tier",
        )
        minimal = self._require_bool(data["minimal_adaptation_sufficient"], "minimal_adaptation_sufficient")
        visual_needed = self._require_bool(data["visual_cultural_adaptation_needed"], "visual_cultural_adaptation_needed")
        replacement = self._require_bool(data["requires_visual_entity_replacement"], "requires_visual_entity_replacement")
        elements = self._require_string_list(data["culture_specific_elements"], "culture_specific_elements")
        equivalents = self._require_string_list(data["target_equivalents"], "target_equivalents")
        strategies = self._require_string_list(data["adaptation_strategy"], "adaptation_strategy")
        if not (len(elements) == len(equivalents) == len(strategies)):
            raise ValueError("culture elements, equivalents, and strategies must align by index")
        if any(item not in {"preserve", "replace", "generalize", "omit"} for item in strategies):
            raise ValueError("adaptation_strategy contains an invalid value")
        risk_flags = self._require_string_list(data["risk_flags"], "risk_flags")
        if any(item not in {"stereotype", "offensiveness", "shallow_mapping", "misinformation_like"} for item in risk_flags):
            raise ValueError("risk_flags contains an invalid value")
        instruction = data["visual_edit_instruction"]
        hints = data.get("visual_plan_hints", {})
        if not isinstance(instruction, str) or not isinstance(hints, dict):
            raise ValueError("visual_edit_instruction or visual_plan_hints has the wrong type")
        if set(hints) - {"layout_notes", "target_culture_layout_preference"}:
            raise ValueError("visual_plan_hints contains a control-flow key")
        if not all(isinstance(value, str) for value in hints.values()):
            raise ValueError("visual_plan_hints values must be strings")
        parsed = {
            "comprehension_gap": gap,
            "adaptation_tier": tier,
            "minimal_adaptation_sufficient": minimal,
            "culture_specific_elements": elements,
            "target_equivalents": equivalents,
            "adaptation_strategy": strategies,
            "target_style_constraints": self._require_string_list(data["target_style_constraints"], "target_style_constraints"),
            "risk_flags": risk_flags,
            "visual_cultural_gap": visual_gap,
            "visual_cultural_adaptation_needed": visual_needed,
            "requires_visual_entity_replacement": replacement,
            "visual_element_mappings": self._normalize_visual_mappings(data["visual_element_mappings"], strict=True),
            "visual_edit_instruction": instruction.strip(),
            "visual_plan_hints": hints,
        }
        if replacement and not self._should_replace_visual_entity(parsed):
            raise ValueError("visual replacement flags are internally inconsistent")
        if not replacement and parsed["visual_element_mappings"]:
            raise ValueError("visual mappings were supplied when replacement is false")
        if visual_needed and not parsed["visual_edit_instruction"]:
            raise ValueError("visual adaptation requires a concrete visual_edit_instruction")
        if not visual_needed and (replacement or parsed["visual_edit_instruction"]):
            raise ValueError("visual change was supplied when visual adaptation is false")
        return self._enforce_visual_mapping_gate(parsed)

    def _require_enum(self, value: Any, allowed: set[str], name: str) -> str:
        if not isinstance(value, str) or value.strip().lower() not in allowed:
            raise ValueError(f"{name} has an invalid value")
        return value.strip().lower()

    def _require_bool(self, value: Any, name: str) -> bool:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a JSON boolean")
        return value

    def _require_string_list(self, value: Any, name: str) -> list[str]:
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{name} must be an array of strings")
        return [item.strip() for item in value if item.strip()]

    def _enforce_visual_mapping_gate(self, parsed: dict) -> dict:
        if not self._should_replace_visual_entity(parsed):
            parsed["visual_element_mappings"] = []
        return parsed

    def _normalize_visual_mappings(self, value: Any, *, strict: bool = False) -> list[dict]:
        if not isinstance(value, list):
            if strict:
                raise ValueError("visual_element_mappings must be an array")
            return []
        normalized = []
        for item in value:
            if not isinstance(item, dict):
                if strict:
                    raise ValueError("each visual mapping must be an object")
                continue
            expected_keys = {
                "source_element",
                "target_element",
                "element_role",
                "preserve_attributes",
                "rationale",
            }
            if strict and set(item) != expected_keys:
                raise ValueError("visual mapping contains missing or unknown keys")
            source = str(item.get("source_element") or "").strip()
            target = str(item.get("target_element") or "").strip()
            role = str(item.get("element_role") or "").strip().lower()
            if not source or not target:
                if strict:
                    raise ValueError("each visual mapping needs source_element and target_element")
                continue
            if role not in {"subject", "object", "symbol", "scene", "text_style", "prop"}:
                if strict:
                    raise ValueError("visual mapping contains an invalid element_role")
                role = "object"
            preserve = item.get("preserve_attributes")
            if not isinstance(preserve, list):
                if strict:
                    raise ValueError("preserve_attributes must be an array")
                preserve = []
            if strict and not all(isinstance(x, str) for x in preserve):
                raise ValueError("preserve_attributes must contain only strings")
            rationale = str(item.get("rationale") or "").strip()
            normalized.append(
                {
                    "source_element": source,
                    "target_element": target,
                    "element_role": role,
                    "preserve_attributes": [str(x).strip() for x in preserve if str(x).strip()],
                    "rationale": rationale,
                }
            )
        return normalized

    def _should_replace_visual_entity(self, parsed: dict) -> bool:
        if parsed.get("requires_visual_entity_replacement") is not True:
            return False
        if parsed.get("visual_cultural_adaptation_needed") is not True:
            return False
        if parsed.get("visual_cultural_gap") != "high":
            return False
        if parsed.get("comprehension_gap") != "high":
            return False
        if parsed.get("minimal_adaptation_sufficient") is True:
            return False
        if parsed.get("adaptation_tier") != "needs_cultural_substitution":
            return False
        instruction = str(parsed.get("visual_edit_instruction") or "").strip()
        mappings = parsed.get("visual_element_mappings") or []
        return bool(instruction or mappings)

    def _text_adaptation_level(self, parsed: dict) -> str:
        tier = parsed.get("adaptation_tier")
        if tier == "understandable_as_is":
            return "literal"
        if tier == "needs_explanation_or_rephrasing":
            return "minimal_rephrase"
        if tier == "needs_cultural_substitution":
            return "cultural_map"
        return "minimal_rephrase"
