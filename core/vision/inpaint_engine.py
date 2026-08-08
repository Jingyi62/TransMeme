"""Image execution layer backed by the configured Qwen-Image-2.0 endpoint."""

import base64
import io
import json
import logging
import os
from pathlib import Path
import tempfile
import time
import textwrap
from typing import Any, Optional

import requests
from core.utils.api_clients import VisionLLMClient

logger = logging.getLogger(__name__)


class InpaintEngine:
    """Image editing via DashScope image synthesis/editing APIs."""

    def __init__(self, model_path: str = "", config: Any = None) -> None:
        self.model_path = model_path or ""
        self.config = config
        self.api_key = getattr(config, "api_key", "") if config else ""
        self.model = (
            getattr(config, "image_edit_model", "")
            or model_path
            or "qwen-image-2.0"
        )
        self.negative_prompt = (
            "do not redraw the character, do not change face identity, do not replace the meme template, "
            "do not alter composition, do not add new characters, do not change background, "
            "do not crop, do not restyle, do not create a new illustration"
        )
        self.last_error_type = ""
        self.last_error_message = ""
        self.vlm_client = None
        if config and getattr(config, "api_key", ""):
            self.vlm_client = VisionLLMClient(
                api_key=getattr(config, "vlm_api_key", "") or getattr(config, "api_key", ""),
                model=getattr(config, "vlm_model", "") or "qwen3-vl-plus",
                allow_mock=getattr(config, "mock_mode", False),
            )

    def _clear_last_error(self) -> None:
        self.last_error_type = ""
        self.last_error_message = ""

    def _set_last_error(self, error_type: str, error_message: str) -> None:
        self.last_error_type = error_type
        self.last_error_message = error_message

    def generate_edit_plan(
        self,
        image_path: str,
        caption: str,
        visual_plan: dict,
    ) -> dict:
        """Build a concrete edit plan for generative image editing."""
        notes = dict(visual_plan or {})
        region = notes.get("layout_notes") or "bottom"
        replace_original = bool(notes.get("replace_original_text"))
        visual_instruction = notes.get("visual_edit_instruction") or ""
        visual_mappings = notes.get("visual_element_mappings") or []
        localized_regions = []
        if replace_original:
            localized_regions = self._normalize_localized_regions(notes.get("text_regions") or [])
            if not localized_regions:
                localized_regions = self._localize_text_regions(
                    image_path=image_path,
                    caption=caption,
                    visual_plan=notes,
                )
        logger.info(
            "Generate image edit plan model=%s region=%s replace_original=%s localized_regions=%d visual_instruction=%s",
            self.model,
            region,
            replace_original,
            len(localized_regions),
            bool(visual_instruction),
        )
        prompt = self._build_edit_prompt(
            caption,
            region=region,
            replace_original=replace_original,
            visual_instruction=visual_instruction,
            visual_mappings=visual_mappings,
            localized_regions=localized_regions,
        )
        plan = {
            "edit_type": "generative_edit",
            "model": self.model,
            "base_image_path": str(Path(image_path).resolve()),
            "edit_prompt": prompt,
            "negative_prompt": self.negative_prompt,
            "rendered_text_in_image": True,
            "replace_original_text": replace_original,
            "region_hint": region,
            "similarity": 0.95,
            "localized_regions": localized_regions,
        }
        plan["function"] = "description_edit"
        return plan

    def apply_edit(
        self,
        image_path: str,
        edit_plan: dict,
        output_path: str,
    ) -> Optional[str]:
        """Apply image edit with DashScope and save the rendered image."""
        self._clear_last_error()
        if not self.api_key:
            logger.info("Inpaint skipped: missing DASHSCOPE_API_KEY")
            self._set_last_error("missing_api_key", "missing DASHSCOPE_API_KEY")
            return None
        if edit_plan.get("edit_type") != "generative_edit":
            self._set_last_error("unsupported_edit_type", str(edit_plan.get("edit_type")))
            return None
        if self._use_multimodal_edit_api(edit_plan.get("model") or self.model):
            return self._apply_multimodal_edit(image_path, edit_plan, output_path)
        try:
            from dashscope import ImageSynthesis
            started = time.perf_counter()
            logger.info(
                "Image edit request start model=%s function=%s mask=%s regions=%d",
                edit_plan.get("model") or self.model,
                edit_plan.get("function") or "description_edit",
                bool(edit_plan.get("mask_image_path")),
                len(edit_plan.get("localized_regions") or []),
            )

            call_kwargs = {
                "model": edit_plan.get("model") or self.model,
                "prompt": edit_plan["edit_prompt"],
                "negative_prompt": edit_plan.get("negative_prompt") or self.negative_prompt,
                "api_key": self.api_key,
                "base_image_url": edit_plan["base_image_path"],
                "function": edit_plan.get("function") or "description_edit",
                "similarity": edit_plan.get("similarity", 0.95),
            }
            response = ImageSynthesis.call(**call_kwargs)
            if getattr(response, "status_code", None) != 200:
                raise RuntimeError(f"image edit request failed: {getattr(response, 'code', '')}")

            task_status = getattr(getattr(response, "output", None), "task_status", None)
            if task_status and task_status not in ("SUCCEEDED", "SUCCESS"):
                logger.info(
                    "Image edit wait start model=%s task_status=%s task_id=%s",
                    edit_plan.get("model") or self.model,
                    task_status,
                    getattr(getattr(response, "output", None), "task_id", None),
                )
                response = ImageSynthesis.wait(response, api_key=self.api_key)

            if getattr(response, "status_code", None) != 200:
                raise RuntimeError(f"image edit wait failed: {getattr(response, 'code', '')}")

            image_url = self._extract_result_url(response)
            if not image_url:
                raise RuntimeError("image edit returned no image url")

            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            self._download_image(image_url, output_path)
            logger.info(
                "Image edit done model=%s elapsed=%.2fs",
                edit_plan.get("model") or self.model,
                time.perf_counter() - started,
            )
            self._clear_last_error()
            return output_path
        except Exception as e:
            logger.warning("Generative image edit failed: %s", e)
            self._set_last_error(type(e).__name__, str(e))
            return None

    def render_local_text_edit(
        self,
        image_path: str,
        caption: str,
        edit_plan: dict,
        output_path: str,
    ) -> Optional[str]:
        """Fallback local text replacement when remote image editing does not return an image."""
        if not caption.strip():
            return None
        try:
            from PIL import Image, ImageDraw, ImageFont

            img = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(img)
            localized_regions = self._normalize_localized_regions(edit_plan.get("localized_regions") or [])
            target_lines = [line.strip() for line in caption.splitlines() if line.strip()]
            if localized_regions and len(target_lines) == len(localized_regions):
                boxes = self._boxes_from_localized_regions(img.size, localized_regions)
                for box, target_text in zip(boxes, target_lines):
                    x0, y0, x1, y1 = [int(v) for v in box]
                    draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=(255, 255, 255))
                    lines = self._wrap_caption_lines(target_text, max(1, x1 - x0 - 16))
                    font = self._fit_font(lines, max(1, x1 - x0 - 16), max(1, y1 - y0 - 16))
                    text = "\n".join(lines)
                    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=6, align="center")
                    text_w = bbox[2] - bbox[0]
                    text_h = bbox[3] - bbox[1]
                    tx = x0 + max(8, ((x1 - x0) - text_w) // 2)
                    ty = y0 + max(8, ((y1 - y0) - text_h) // 2)
                    draw.multiline_text(
                        (tx, ty),
                        text,
                        font=font,
                        fill=(0, 0, 0),
                        spacing=6,
                        align="center",
                    )
            else:
                box = edit_plan.get("edit_box") or self._select_edit_box(
                    image_path,
                    region=edit_plan.get("region_hint") or "bottom",
                )
                x0, y0, x1, y1 = [int(v) for v in box]
                draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=(255, 255, 255))

                lines = self._wrap_caption_lines(caption, max(1, x1 - x0 - 16))
                font = self._fit_font(lines, max(1, x1 - x0 - 16), max(1, y1 - y0 - 16))
                text = "\n".join(lines)
                bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=6, align="center")
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
                tx = x0 + max(8, ((x1 - x0) - text_w) // 2)
                ty = y0 + max(8, ((y1 - y0) - text_h) // 2)
                draw.multiline_text(
                    (tx, ty),
                    text,
                    font=font,
                    fill=(0, 0, 0),
                    spacing=6,
                    align="center",
                )
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out)
            logger.info("Local text fallback rendered")
            return str(out)
        except Exception as e:
            logger.warning("Local text fallback failed: %s", e)
            return None

    def _apply_multimodal_edit(
        self,
        image_path: str,
        edit_plan: dict,
        output_path: str,
    ) -> Optional[str]:
        started = time.perf_counter()
        model = edit_plan.get("model") or self.model
        logger.info(
            "Multimodal image edit request start model=%s regions=%d",
            model,
            len(edit_plan.get("localized_regions") or []),
        )
        try:
            image_data, request_size = self._prepare_multimodal_image(image_path)
            payload = {
                "model": model,
                "input": {
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"image": image_data},
                            {"text": edit_plan["edit_prompt"]},
                        ],
                    }],
                },
                "parameters": {
                    "n": 1,
                    "negative_prompt": edit_plan.get("negative_prompt") or self.negative_prompt,
                    "prompt_extend": False,
                    "watermark": False,
                    "size": request_size,
                    "seed": 7,
                },
            }
            response = requests.post(
                "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                json=payload,
                timeout=300,
            )
            response.raise_for_status()
            data = response.json()
            image_url = self._extract_multimodal_result_url(data)
            if not image_url:
                raise RuntimeError("multimodal image edit returned no image url")
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            self._download_image(image_url, output_path)
            logger.info(
                "Multimodal image edit done model=%s elapsed=%.2fs",
                model,
                time.perf_counter() - started,
            )
            self._clear_last_error()
            return output_path
        except requests.HTTPError as e:
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            logger.warning("Multimodal image edit failed: %s", e)
            self._set_last_error(
                "api_http_error",
                f"status={status_code}",
            )
            return None
        except requests.RequestException as e:
            logger.warning("Multimodal image edit failed: %s", e)
            self._set_last_error("network_error", str(e))
            return None
        except Exception as e:
            logger.warning("Multimodal image edit failed: %s", e)
            self._set_last_error(type(e).__name__, str(e))
            return None

    def _build_edit_prompt(
        self,
        caption: str,
        region: str,
        replace_original: bool,
        visual_instruction: str = "",
        visual_mappings: Optional[list[dict]] = None,
        localized_regions: Optional[list[dict]] = None,
    ) -> str:
        region_text = {
            "bottom_right": "the bottom-right caption area",
            "bottom": "the bottom caption area",
            "top": "the top caption area",
        }.get(region, "the caption area")
        region_block = self._localized_region_prompt(localized_regions or [])
        repeat_rule = self._multi_region_repeat_rule(caption, localized_regions or [])
        source_rule = self._source_to_target_rule(caption, localized_regions or [])
        render_rule = self._render_target_rule(caption, localized_regions or [])
        if replace_original:
            return (
                "Perform a minimal local edit on this meme image. Replace only the original text with the new text. "
                "Use the approximate text regions identified by the visual understanding model as guidance. "
                "Preserve the same main subject, facial expression, pose, scene layout, "
                "visual style, framing, composition, colors, and original meme template. "
                "Do not redraw any non-text element. Do not reinterpret the scene. Do not change the background. "
                f"{source_rule}"
                f"{render_rule}"
                "The new text should look like natural meme lettering and fit the original layout. "
                f"{repeat_rule}"
                f"{region_block}"
                "Keep all non-text content visually unchanged."
            )
        mapping_text = self._mapping_prompt_block(visual_mappings or [])
        if visual_instruction:
            caption_text = (
                f" Render the final caption as '{caption}' in a natural meme style. "
                if caption.strip()
                else " Do not add any new caption text unless the visual edit explicitly requires it. "
            )
            return (
                "Edit this meme image for cross-cultural adaptation. "
                f"{visual_instruction}. {mapping_text}"
                " Preserve the meme composition as much as possible while making the needed visual replacement. "
                f"{caption_text}"
                f"{region_block}"
                "Keep all non-essential regions unchanged."
            )
        if not caption.strip():
            return (
                "Perform a minimal local edit on this meme image while preserving the same subject, scene, and visual style. "
                "Do not add or change any text. Do not change non-text elements, background, framing, or art style."
            )
        return (
            "Perform a minimal local edit on this meme image while preserving the same subject, scene, and visual style. "
            f"Add the exact caption '{caption}' in {region_text}. "
            "Do not change non-text elements, background, framing, or art style."
        )

    def _localized_region_prompt(self, localized_regions: list[dict]) -> str:
        if not localized_regions:
            return ""
        parts = []
        for item in localized_regions[:4]:
            position = str(item.get("position") or "unknown area").strip()
            size = str(item.get("size") or "").strip()
            piece = f"Approximate text region: {position}"
            if size:
                piece += f", {size}"
            piece += "."
            parts.append(piece)
        return " " + " ".join(parts) + " "

    def _multi_region_repeat_rule(self, caption: str, localized_regions: list[dict]) -> str:
        if len(localized_regions) < 2:
            return ""
        texts = [str(item.get("text") or "").strip() for item in localized_regions if str(item.get("text") or "").strip()]
        target_lines = [line.strip() for line in caption.splitlines() if line.strip()]
        if len(target_lines) == len(localized_regions):
            return (
                "There are multiple separate text regions. "
                "Each region should contain only its own corresponding target line in reading order. "
                "Do not merge all target lines into one region and do not duplicate a line within a region. "
            )
        if not texts:
            return "There are multiple separate text regions; make sure every detected text region is rewritten."
        unique_texts = {t for t in texts}
        if len(unique_texts) == 1 and "\n" not in caption:
            return (
                "The same source text appears in multiple separate regions. "
                "Repeat the replacement text in every matching region instead of rewriting only one region. "
            )
        return "There are multiple separate text regions; rewrite each corresponding region completely. "

    def _source_to_target_rule(self, caption: str, localized_regions: list[dict]) -> str:
        texts = [str(item.get("text") or "").strip() for item in localized_regions if str(item.get("text") or "").strip()]
        if not texts:
            return ""
        target_lines = [line.strip() for line in caption.splitlines() if line.strip()]
        if len(texts) == len(target_lines) and len(texts) > 1:
            pairs = []
            for idx, (source_text, target_text) in enumerate(zip(texts, target_lines), start=1):
                pairs.append(
                    f"in reading order, region {idx} containing '{source_text}' should become '{target_text}'"
                )
            return "For the separate text regions, " + "; ".join(pairs) + ". "
        unique_texts = []
        for text in texts:
            if text not in unique_texts:
                unique_texts.append(text)
        if len(unique_texts) == 1 and len(target_lines) <= 1:
            return f"Replace the original text '{unique_texts[0]}' with the new text '{caption}'. "
        joined = "; ".join(f"'{text}'" for text in unique_texts[:4])
        return (
            f"There are multiple source text regions containing {joined}. "
            f"Rewrite each region into appropriate target-language text using the final target text content '{caption}', "
            "while preserving the original separation and order of the regions. "
        )

    def _render_target_rule(self, caption: str, localized_regions: list[dict]) -> str:
        target_lines = [line.strip() for line in caption.splitlines() if line.strip()]
        if len(target_lines) == len(localized_regions) and len(target_lines) > 1:
            items = " ".join(
                f"Region {idx} should render exactly: '{target_text}'."
                for idx, target_text in enumerate(target_lines, start=1)
            )
            return "Erase the original text completely before rendering the new text. " + items + " "
        return f"Erase the original text and render exactly this replacement text: '{caption}'. "

    def _localize_text_regions(
        self,
        image_path: str,
        caption: str,
        visual_plan: dict,
    ) -> list[dict]:
        if not self.vlm_client:
            return []
        prompt = (
            "Identify the approximate locations of all visible meme text regions in this image. "
            "Return JSON only with a key 'regions', where each item has: "
            "'text', 'position', and 'size'. "
            "Use coarse positions only: top-left, top-center, top-right, middle-left, middle-center, middle-right, "
            "bottom-left, bottom-center, bottom-right. "
            "Use size values only: small, medium, wide. "
            "If there are multiple separate text regions, return them separately. "
            "Do not explain anything."
        )
        last_error: Exception | None = None
        for attempt in range(2):
            request_prompt = prompt
            if attempt:
                request_prompt += (
                    " Return one complete JSON object. Every region must have exactly "
                    "text, position, and size with allowed values."
                )
            try:
                raw, _ = self.vlm_client.generate(
                    request_prompt,
                    images=[str(Path(image_path).resolve())],
                    temperature=0,
                )
                parsed = self._parse_json_object(raw)
                if not isinstance(parsed, dict) or set(parsed) != {"regions"}:
                    raise ValueError("localization response must contain only regions")
                regions = parsed["regions"]
                if not isinstance(regions, list):
                    raise ValueError("localization regions must be an array")
                normalized = []
                for item in regions:
                    if not isinstance(item, dict) or set(item) != {"text", "position", "size"}:
                        raise ValueError("each localization region has an invalid schema")
                    if not all(isinstance(item.get(key), str) for key in ("text", "position", "size")):
                        raise ValueError("localization region fields must be strings")
                    text_value = item["text"].strip()
                    position = item["position"].strip().lower()
                    size = item["size"].strip().lower()
                    if not text_value:
                        raise ValueError("localization region text must be non-empty")
                    if position not in {
                        "top-left", "top-center", "top-right",
                        "middle-left", "middle-center", "middle-right",
                        "bottom-left", "bottom-center", "bottom-right",
                    }:
                        raise ValueError("localization region position is invalid")
                    if size not in {"small", "medium", "wide"}:
                        raise ValueError("localization region size is invalid")
                    normalized.append({
                        "text": text_value,
                        "position": position,
                        "size": size,
                    })
                return normalized
            except Exception as exc:
                last_error = exc
        raise RuntimeError("VLM text localization returned invalid structured data") from last_error

    def _normalize_localized_regions(self, regions: list[dict]) -> list[dict]:
        normalized = []
        valid_positions = {
            "top-left", "top-center", "top-right",
            "middle-left", "middle-center", "middle-right",
            "bottom-left", "bottom-center", "bottom-right",
        }
        valid_sizes = {"small", "medium", "wide"}
        for item in regions or []:
            if not isinstance(item, dict):
                continue
            position = str(item.get("position") or "").strip().lower()
            if position not in valid_positions:
                continue
            size = str(item.get("size") or "medium").strip().lower()
            if size not in valid_sizes:
                size = "medium"
            normalized.append({
                "text": str(item.get("text") or "").strip(),
                "position": position,
                "size": size,
            })
        return normalized

    def _parse_json_object(self, raw: str) -> dict:
        text = (raw or "").strip()
        if "```" in text:
            for block in text.split("```"):
                block = block.strip()
                if not block:
                    continue
                if block.startswith("json"):
                    block = block[4:].strip()
                try:
                    return json.loads(block)
                except Exception:
                    continue
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                pass
        return json.loads(text)

    def _mapping_prompt_block(self, mappings: list[dict]) -> str:
        if not mappings:
            return ""
        parts = []
        for mapping in mappings:
            source = str(mapping.get("source_element") or "").strip()
            target = str(mapping.get("target_element") or "").strip()
            role = str(mapping.get("element_role") or "").strip()
            preserve = mapping.get("preserve_attributes") or []
            rationale = str(mapping.get("rationale") or "").strip()
            if not source or not target:
                continue
            clause = f"Replace the {role or 'visual'} element '{source}' with '{target}'"
            if preserve:
                clause += f" while preserving {', '.join(str(x) for x in preserve if str(x).strip())}"
            if rationale:
                clause += f" because {rationale}"
            clause += "."
            parts.append(clause)
        if not parts:
            return ""
        return " ".join(parts)

    def _create_mask(
        self,
        image_path: str,
        region: str,
        output_path: str,
        box: Optional[tuple[int, int, int, int]] = None,
    ) -> str:
        """Create a coarse binary mask for common meme text regions."""
        from PIL import Image, ImageDraw

        img = Image.open(image_path).convert("RGB")
        mask = Image.new("RGB", img.size, (0, 0, 0))
        draw = ImageDraw.Draw(mask)
        boxes = [box] if box else self._select_edit_boxes(image_path, region=region)
        for item in boxes:
            draw.rounded_rectangle(item, radius=8, fill=(255, 255, 255))
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mask.save(out)
        return str(out)

    def _extract_result_url(self, response: Any) -> str:
        output = getattr(response, "output", None)
        if not output:
            return ""
        results = getattr(output, "results", None) or []
        if not results:
            return ""
        first = results[0]
        return getattr(first, "url", "") or ""

    def _download_image(self, url: str, output_path: str) -> None:
        """Download and validate an image before replacing the destination."""
        from PIL import Image

        response = requests.get(url, timeout=120, stream=True)
        response.raise_for_status()
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".download", dir=destination.parent
        )
        temporary_path = Path(temporary_name)
        total = 0
        maximum_bytes = 50 * 1024 * 1024
        try:
            with os.fdopen(descriptor, "wb") as handle:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > maximum_bytes:
                        raise RuntimeError("downloaded image exceeds 50 MiB")
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            if total == 0:
                raise RuntimeError("downloaded image is empty")
            from core.schema.meme_sample import validate_image_file

            validate_image_file(temporary_path)
            with Image.open(temporary_path) as image:
                normalized = image.convert("RGB")
                normalized.load()
            normalized.save(temporary_path, format="PNG")
            validate_image_file(temporary_path, require_format="PNG")
            os.replace(temporary_path, destination)
        finally:
            response.close()
            if temporary_path.exists():
                temporary_path.unlink()

    def _use_multimodal_edit_api(self, model: str) -> bool:
        name = (model or "").strip().lower()
        return name.startswith("qwen-image-2.") or name.startswith("qwen-image-edit-")

    def _as_data_url(self, image_path: str) -> str:
        suffix = Path(image_path).suffix.lower()
        mime = "image/png" if suffix == ".png" else "image/jpeg"
        encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def _recommended_size(self, image_path: str) -> str:
        from PIL import Image

        width, height = Image.open(image_path).size
        return f"{width}*{height}"

    def _prepare_multimodal_image(self, image_path: str) -> tuple[str, str]:
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        scale = 1.0
        if width < 512 or height < 512:
            scale = max(512 / width, 512 / height)
        elif width > 2048 or height > 2048:
            scale = min(2048 / width, 2048 / height)
        if scale != 1.0:
            width = max(512, min(2048, int(round(width * scale))))
            height = max(512, min(2048, int(round(height * scale))))
            image = image.resize((width, height), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}", f"{width}*{height}"

    def _boxes_from_localized_regions(
        self,
        image_size: tuple[int, int],
        localized_regions: list[dict],
    ) -> list[tuple[int, int, int, int]]:
        width, height = image_size
        boxes = []
        for item in localized_regions:
            position = str(item.get("position") or "bottom-center").strip().lower()
            size = str(item.get("size") or "medium").strip().lower()
            box_w_ratio = {"small": 0.22, "medium": 0.32, "wide": 0.52}.get(size, 0.32)
            box_h_ratio = {"small": 0.11, "medium": 0.14, "wide": 0.16}.get(size, 0.14)
            box_w = int(width * box_w_ratio)
            box_h = int(height * box_h_ratio)
            x_ratio = {
                "left": 0.18,
                "center": 0.50,
                "right": 0.82,
            }
            y_ratio = {
                "top": 0.14,
                "middle": 0.48,
                "bottom": 0.84,
            }
            vertical, horizontal = position.split("-", 1)
            cx = int(width * x_ratio.get(horizontal, 0.50))
            cy = int(height * y_ratio.get(vertical, 0.50))
            x0 = max(0, cx - box_w // 2)
            y0 = max(0, cy - box_h // 2)
            x1 = min(width, x0 + box_w)
            y1 = min(height, y0 + box_h)
            boxes.append((x0, y0, x1, y1))
        return boxes

    def _extract_multimodal_result_url(self, data: dict) -> str:
        try:
            return data["output"]["choices"][0]["message"]["content"][0]["image"] or ""
        except Exception:
            return ""

    def _wrap_caption_lines(self, caption: str, max_width: int) -> list[str]:
        from PIL import Image, ImageDraw, ImageFont

        probe = Image.new("RGB", (max_width + 32, 128), (255, 255, 255))
        draw = ImageDraw.Draw(probe)
        font = self._pick_font(24)
        raw_lines = [line.strip() for line in caption.splitlines() if line.strip()] or [caption.strip()]
        wrapped: list[str] = []
        for raw in raw_lines:
            if draw.textlength(raw, font=font) <= max_width:
                wrapped.append(raw)
                continue
            if " " in raw:
                words = raw.split()
                current = ""
                for word in words:
                    candidate = f"{current} {word}".strip()
                    if current and draw.textlength(candidate, font=font) > max_width:
                        wrapped.append(current)
                        current = word
                    else:
                        current = candidate
                if current:
                    wrapped.append(current)
                continue
            chunk = max(2, min(len(raw), max_width // 22 or 2))
            wrapped.extend(textwrap.wrap(raw, width=chunk))
        return wrapped or [caption.strip()]

    def _fit_font(self, lines: list[str], max_width: int, max_height: int):
        from PIL import Image, ImageDraw

        probe = Image.new("RGB", (max_width + 32, max_height + 32), (255, 255, 255))
        draw = ImageDraw.Draw(probe)
        for size in range(28, 11, -2):
            font = self._pick_font(size)
            text = "\n".join(lines)
            bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=6, align="center")
            if (bbox[2] - bbox[0]) <= max_width and (bbox[3] - bbox[1]) <= max_height:
                return font
        return self._pick_font(12)

    def _pick_font(self, size: int):
        from PIL import ImageFont

        candidates = [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
        for path in candidates:
            if Path(path).exists():
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
        return ImageFont.load_default()

    def _select_edit_box(self, image_path: str, region: str) -> tuple[int, int, int, int]:
        boxes = self._select_edit_boxes(image_path, region=region)
        if len(boxes) == 1:
            return boxes[0]
        x0 = min(box[0] for box in boxes)
        y0 = min(box[1] for box in boxes)
        x1 = max(box[2] for box in boxes)
        y1 = max(box[3] for box in boxes)
        return (x0, y0, x1, y1)

    def _select_edit_boxes(self, image_path: str, region: str) -> list[tuple[int, int, int, int]]:
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        if region == "bottom_right":
            return [(int(w * 0.72), int(h * 0.76), int(w * 0.98), int(h * 0.95))]
        if region == "top":
            box_w = int(w * 0.22)
            box_h = int(h * 0.11)
            top_y0 = int(h * 0.09)
            top_y1 = top_y0 + box_h
            left_x0 = int(w * 0.10)
            left_x1 = left_x0 + box_w
            right_x1 = int(w * 0.90)
            right_x0 = right_x1 - box_w
            return [
                (left_x0, top_y0, left_x1, top_y1),
                (right_x0, top_y0, right_x1, top_y1),
            ]
        return [(int(w * 0.16), int(h * 0.78), int(w * 0.84), int(h * 0.94))]
