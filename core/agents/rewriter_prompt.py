"""Prompt construction helpers for caption generation."""

from __future__ import annotations

import json
from typing import Any


def _items(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item) for item in value if str(item).strip()) or "None"
    return str(value or "None")


def build_rewriter_prompt(source: Any) -> str:
    """Build a neutral, structured prompt shared by caption workflows."""
    if isinstance(source, dict):
        data = source
    else:
        data = {
            "source_culture": getattr(source, "source_culture", ""),
            "target_culture": getattr(source, "target_culture", ""),
            "source_text": getattr(source, "source_caption", None)
            or getattr(source, "ocr_text", ""),
            "core_intent": getattr(source, "core_intent", ""),
            "humor_mechanism": getattr(source, "humor_mechanism", ""),
            "literal_traps": getattr(source, "literal_traps", []),
            "culture_specific_elements": getattr(source, "culture_specific_elements", []),
            "target_equivalents": getattr(source, "target_equivalents", []),
            "target_style_constraints": getattr(source, "target_style_constraints", []),
            "risk_flags": getattr(source, "risk_flags", []),
            "adaptation_constraints": getattr(source, "adaptation_constraints", []),
        }
    return (
        "You are a bilingual meme-caption writer. Produce concise target-language "
        "captions that preserve the source intent, humor, register, and visual context.\n\n"
        f"Source culture: {data.get('source_culture', '')}\n"
        f"Target culture: {data.get('target_culture', '')}\n"
        f"Source text: {data.get('source_text', '')}\n"
        f"Core intent: {data.get('core_intent') or 'not specified'}\n"
        f"Humor mechanism: {data.get('humor_mechanism') or 'not specified'}\n"
        f"Literal traps: {_items(data.get('literal_traps'))}\n"
        f"Culture-specific elements: {_items(data.get('culture_specific_elements'))}\n"
        f"Useful target equivalents: {_items(data.get('target_equivalents'))}\n"
        f"Style constraints: {_items(data.get('target_style_constraints'))}\n"
        f"Risk flags: {_items(data.get('risk_flags'))}\n"
        f"Additional constraints: {_items(data.get('adaptation_constraints'))}\n\n"
        "Return only a JSON object with key `candidates`. The value must be an array "
        "of exactly three objects, each containing `text` and `confidence` (0 to 1). "
        "Keep candidates meaningfully distinct, concise, and free of explanations."
    )


def prompt_context_json(source: Any) -> str:
    """Return a compact JSON representation for logging or tests."""
    return json.dumps({"prompt": build_rewriter_prompt(source)}, ensure_ascii=False)
