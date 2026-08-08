"""VLM-only text extraction utilities for meme images."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, List

logger = logging.getLogger(__name__)

VLM_REGION_PROMPT = """Identify the visible meme text regions in this image.

Return JSON only in this exact format:
{
  "regions": [
    {
      "text": "exact visible text",
      "position": "top-left",
      "size": "small",
      "role": "meme_text"
    }
  ]
}

Rules:
- Use one item for each separate visible text region
- Keep the text exactly as seen in the image
- Do not merge two separate captions into one item
- If the image has multiple caption areas, return one item per area
- Preserve the reading order from top to bottom, then left to right
- position must be one of:
  top-left, top-center, top-right,
  middle-left, middle-center, middle-right,
  bottom-left, bottom-center, bottom-right
- size must be one of: small, medium, wide
- role must be one of: meme_text, watermark, creator_credit
- Use watermark for platform/site marks such as imgflip.com
- Use creator_credit for usernames, signatures, or author attribution
- Only meme_text will be translated; watermark and creator_credit must remain unchanged
- If there is no visible text, return {"regions": []}
- Do not add explanations, markdown, or extra keys
"""


def extract_text_regions(image_path: str, vlm_client: Any = None) -> List[dict]:
    """Extract region-structured visible text with VLM only."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not (vlm_client and getattr(vlm_client, "api_key", None)):
        raise RuntimeError("VLM text-region extraction requires a configured vlm_client with API key.")

    last_error: ValueError | None = None
    for attempt in range(2):
        prompt = VLM_REGION_PROMPT
        if attempt:
            prompt += "\nYour previous response was invalid. Return one complete JSON object in the exact schema."
        raw, _ = vlm_client.generate(prompt, images=[str(path.resolve())], temperature=0)
        try:
            return _parse_region_json(raw)
        except ValueError as exc:
            last_error = exc
    raise RuntimeError("VLM text-region extraction returned invalid structured data") from last_error


def _parse_region_json(raw: str) -> List[dict]:
    text = (raw or "").strip()
    candidates = [text]
    if "```" in text:
        for block in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
            block = block.strip()
            if block:
                candidates.append(block)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start:end + 1])

    valid_positions = {
        "top-left", "top-center", "top-right",
        "middle-left", "middle-center", "middle-right",
        "bottom-left", "bottom-center", "bottom-right",
    }
    valid_sizes = {"small", "medium", "wide"}
    non_translatable_roles = {"watermark", "creator_credit"}

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        regions = data.get("regions")
        if not isinstance(regions, list):
            continue

        parsed = []
        for item in regions:
            if not isinstance(item, dict):
                raise ValueError("each OCR region must be an object")
            if set(item) != {"text", "position", "size", "role"}:
                raise ValueError("each OCR region must contain exactly text, position, size, and role")
            if not all(isinstance(item.get(key), str) for key in ("text", "position", "size", "role")):
                raise ValueError("OCR region fields must be strings")
            region_text = item["text"].strip()
            if not region_text:
                raise ValueError("OCR region text must be non-empty")
            position = item["position"].strip().lower()
            size = item["size"].strip().lower()
            role = item["role"].strip().lower()
            if position not in valid_positions:
                raise ValueError("OCR region contains an invalid position")
            if size not in valid_sizes:
                raise ValueError("OCR region contains an invalid size")
            if role not in {"meme_text", *non_translatable_roles}:
                raise ValueError("OCR region contains an invalid role")
            if role in non_translatable_roles:
                continue
            parsed.append({
                "text": region_text,
                "position": position,
                "size": size,
            })
        return parsed

    raise ValueError("VLM text-region response is not a valid regions JSON object")
