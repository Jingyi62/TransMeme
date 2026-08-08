#!/usr/bin/env python3
"""Run baseline methods for one sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

import sys

sys.path.insert(0, str(ROOT))

from core.schema.meme_sample import MemeSample
from core.schema.transcreation_plan import TranscreationPlan
from core.utils.api_clients import VisionLLMClient
from core.utils.config import get_config
from core.utils.logging import setup_logger
from core.vision.inpaint_engine import InpaintEngine


def _culture_label(culture: str) -> str:
    if culture == "zh":
        return "Chinese"
    if culture == "en":
        return "English"
    return culture


def build_b1_prompt(source_culture: str, target_culture: str) -> str:
    source_label = _culture_label(source_culture)
    target_label = _culture_label(target_culture)
    return f"""Directly transcreate this {source_label} meme into a natural {target_label} meme in one image-model call.

- Infer the intended meaning, tone, and humor directly from the input image.
- Replace visible source-language meme text with concise, natural {target_label} meme text.
- Preserve the source intent and the relationship between image and text.
- Keep the original template, composition, subject identity, pose, framing, and style unless a small local change is needed for cultural intelligibility.
- Do not add explanations, translation notes, subtitles, watermarks, or long paragraphs.
- Produce the completed target meme image only.
"""


def build_b2_structured_prompt(source_culture: str, target_culture: str) -> str:
    source_label = _culture_label(source_culture)
    target_label = _culture_label(target_culture)
    return f"""You are a single-pass meme transcreation planner for a downstream image-edit model.

This meme comes from {source_label} culture and must be adapted into a native {target_label} meme.

Do this in one pass:
- understand the meme image and any visible text
- infer the joke, tone, and intended effect
- decide the minimum cross-cultural adaptation needed
- identify which meme elements must stay the same
- identify which text or visual elements must change
- write one final {target_label}-language text replacement if text exists
- write a concise element-level edit brief for the image-edit model

Rules:
- The final target text must be in {target_label} only
- The final target text must NOT remain in {source_label}
- The final target text must be meme text only, not an explanation
- Do NOT include source text, glosses, parentheses, translation notes, or commentary in the final target text
- If direct translation is weak, rewrite it so it works as a native meme in {target_label} culture
- Preserve the template, composition, character identity, pose, framing, and style unless a small local visual change is truly necessary
- Your edit brief must explicitly state which elements are preserved and which are changed

Return plain text only in exactly this format:

Core intent: <one sentence>
Humor mechanism: <short phrase>
Adaptation decision: <literal|minimal_rephrase|cultural_map>
Visual change needed: <none|minor_local_change>
Preserve elements:
- <element to preserve>
- <element to preserve>
Change elements:
- <element to change>
- <element to change>
Final target text: <{target_label}-language meme text only; if no text should be added, write NONE>
Edit brief:
- <instruction 1 for the image-edit model>
- <instruction 2 for the image-edit model>
- <instruction 3 for the image-edit model>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to source meme image")
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--caption", default=None, help="Optional known source caption")
    parser.add_argument("--source-culture", required=True)
    parser.add_argument("--target-culture", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--method",
        default="b1_solo_llm",
        choices=[
            "b1_solo_llm",
            "b2_single_agent_structured",
            "b3_published_dataset",
        ],
    )
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument("--reference-output", default=None, help="B3 paired benchmark output")
    parser.add_argument("--mock", action="store_true", help="Offline control-flow smoke mode")
    return parser.parse_args(argv)


def save_original(sample: MemeSample, output_dir: Path) -> None:
    from PIL import Image

    target = output_dir / sample.sample_id / "original.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(sample.image_path) as source:
        source.convert("RGB").save(target, format="PNG")


def save_plan(plan: TranscreationPlan, output_dir: Path) -> Path:
    plan_path = output_dir / plan.sample_id / "plan.json"
    plan.save_json(plan_path)
    return plan_path


def validate_output_png(plan: TranscreationPlan, output_dir: Path) -> Path:
    """Require a real PNG inside the sample directory before reporting success."""
    if not plan.output_image_path:
        raise RuntimeError("Image execution completed without an output image path")
    sample_dir = (output_dir / plan.sample_id).resolve()
    output = Path(plan.output_image_path).expanduser().resolve()
    if output.parent != sample_dir:
        raise RuntimeError("Baseline output escaped the sample output directory")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Baseline output image is missing or empty")
    try:
        from core.schema.meme_sample import validate_image_file

        validate_image_file(output, require_format="PNG")
    except Exception as exc:
        message = "Baseline output is not encoded as PNG" if "not PNG" in str(exc) else "Baseline output is not a safe readable image"
        raise RuntimeError(message) from exc
    return output


def build_b1_image_plan(sample: MemeSample, config: Any) -> TranscreationPlan:
    """Build metadata for B1 without making a separate planning call."""
    return TranscreationPlan(
        sample_id=sample.sample_id,
        source_culture=sample.source_culture,
        target_culture=sample.target_culture,
        source_caption=sample.source_caption,
        ocr_text=sample.ocr_text,
        pipeline_path="b1_direct_one_shot",
        transcreation_mode="direct_image_transcreation",
        rewriter_variant="",
        visual_plan={"edit_strategy": "generative_edit"},
        route_decision={
            "text_route": "single_image_model_call",
            "preferred_vision_route": "generative_edit",
            "can_keep_same_image": None,
            "reason_codes": [],
            "confidence": None,
        },
        runtime_models={
            "baseline": "B1",
            "method_label": "B1",
            "source_image_sha256": hashlib.sha256(
                Path(sample.image_path).read_bytes()
            ).hexdigest(),
            "transcreator": config.baseline_b1_model,
            "model_calls_planned": 1,
            "model_calls_completed": 0,
            "execution_mode": (
                "mock_control_flow" if getattr(config, "mock_mode", False) else "provider"
            ),
            "mock_stages_completed": 0,
        },
    )


def build_b2_prompt(
    source_culture: str,
    target_culture: str,
    plan: TranscreationPlan,
) -> str:
    source_label = _culture_label(source_culture)
    target_label = _culture_label(target_culture)
    visual_plan = plan.visual_plan or {}
    route = plan.route_decision or {}
    caption = plan.selected_caption or ""
    visual_instruction = visual_plan.get("visual_edit_instruction") or ""
    preserve_elements = "\n".join(f"- {item}" for item in (plan.invariant_elements or [])) or "- keep the main template and composition"
    change_elements = "\n".join(
        f"- {item.get('source_element') if isinstance(item, dict) else item}"
        for item in (plan.visual_element_mappings or [])
    ) or "- replace the meme text and any minimal culture-specific detail required by the brief"

    return f"""This is a {source_label} meme. Adapt it into a natural {target_label} meme image.

Use this parsed adaptation plan:
- Core intent: {plan.core_intent or ""}
- Humor mechanism: {plan.humor_mechanism or ""}
- Adaptation mode: {plan.transcreation_mode}
- Exact final target text to render: {caption}
- Preserve elements:
{preserve_elements}
- Change elements:
{change_elements}
- Preferred vision route: {route.get("preferred_vision_route") or visual_plan.get("edit_strategy") or "text_replace"}
- Can keep same image: {route.get("can_keep_same_image")}
- Edit brief:
{visual_instruction}

Hard requirements:
- You must visibly change the image
- Explicitly preserve the listed preserved elements
- Explicitly modify the listed changed elements
- If the exact final target text above is not NONE, replace the original meme text with that exact target text
- If the exact final target text above is NONE, do not add explanatory text
- Any visible meme text in the output must be in {target_label}, not the source language
- Literal translation, light rephrasing, and cultural substitution are neither preferred nor disfavored by themselves; follow the parsed adaptation mode and use only the change supported by the plan
- Keep the meme template, composition, character identity, pose, framing, and visual style unless the visual edit instruction explicitly requires a small local change
- If the preferred route is text_replace, do text replacement only and avoid extra redesign
- If the preferred route is generative_edit, make only the minimum local visual changes needed for the joke to work in the target culture
- Keep the final result readable and polished as a finished meme image
- Do not add explanations, subtitles, long paragraphs, watermarks, or redesign the meme

Output rule:
- Produce an edited image only
"""


def _extract_labeled_field(raw: str, label: str) -> str:
    pattern = rf"(?im)^{re.escape(label)}\s*:\s*(.+)$"
    match = re.search(pattern, raw or "")
    return match.group(1).strip() if match else ""


def _extract_labeled_block(raw: str, label: str, next_label: str) -> str:
    pattern = rf"(?ims)^{re.escape(label)}\s*:\s*(.+?)(?=^{re.escape(next_label)}\s*:|\Z)"
    match = re.search(pattern, raw or "")
    return match.group(1).strip() if match else ""


def _extract_edit_brief(raw: str) -> str:
    match = re.search(r"(?is)edit brief\s*:\s*(.+)$", raw or "")
    return match.group(1).strip() if match else (raw or "").strip()


def _extract_bullets(raw: str, header: str) -> list[str]:
    pattern = rf"(?is){re.escape(header)}\s*:\s*(.+?)(?:\n[A-Z][^:\n]+:|\Z)"
    match = re.search(pattern, raw or "")
    if not match:
        return []
    block = match.group(1)
    items = []
    for line in block.splitlines():
        line = line.strip()
        if line.startswith("-"):
            item = line[1:].strip()
            if item:
                items.append(item)
    return items


def _clean_caption(text: str) -> str:
    """Remove only a matching pair of enclosing quotation marks."""
    value = (text or "").strip()
    quote_pairs = (("'", "'"), ('"', '"'), ("“", "”"), ("‘", "’"))
    if len(value) >= 2 and any(
        value.startswith(left) and value.endswith(right)
        for left, right in quote_pairs
    ):
        value = value[1:-1].strip()
    return value


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", text or ""))


def _caption_matches_target(text: str, target_culture: str) -> bool:
    if not text or text.upper() == "NONE":
        return True
    if target_culture == "en":
        return not _contains_cjk(text)
    if target_culture == "zh":
        if _contains_cjk(text):
            return True
        return bool(re.fullmatch(r"[A-Za-z0-9!?.,'\"+\-]{1,4}", text.strip()))
    return True


def _plan_from_b2_raw(sample: MemeSample, raw: str, pipeline_path: str) -> TranscreationPlan:
    caption = _clean_caption(_extract_labeled_block(raw, "Final target text", "Edit brief"))
    core_intent = _extract_labeled_field(raw, "Core intent")
    humor_mechanism = _extract_labeled_field(raw, "Humor mechanism")
    adaptation_decision = _extract_labeled_field(raw, "Adaptation decision").strip().lower()
    visual_change_needed = _extract_labeled_field(raw, "Visual change needed").strip().lower()
    preserve_elements = _extract_bullets(raw, "Preserve elements")
    change_elements = _extract_bullets(raw, "Change elements")
    edit_brief = _extract_edit_brief(raw)
    if not core_intent or not humor_mechanism:
        raise ValueError("B2 plan is missing Core intent or Humor mechanism")
    if adaptation_decision not in {"literal", "minimal_rephrase", "cultural_map"}:
        raise ValueError("B2 plan contains an invalid Adaptation decision")
    if visual_change_needed not in {"none", "minor_local_change"}:
        raise ValueError("B2 plan contains an invalid Visual change needed value")
    if not preserve_elements or not change_elements or not edit_brief:
        raise ValueError("B2 plan must include non-empty preserve, change, and edit sections")
    if not caption:
        raise ValueError("B2 plan is missing Final target text")
    return TranscreationPlan(
        sample_id=sample.sample_id,
        source_culture=sample.source_culture,
        target_culture=sample.target_culture,
        source_caption=sample.source_caption,
        ocr_text=sample.ocr_text,
        source_summary=(raw or "").strip() or None,
        core_intent=core_intent or None,
        humor_mechanism=humor_mechanism or None,
        invariant_elements=preserve_elements,
        visual_element_mappings=[],
        caption_candidates=([{
            "text": caption,
            "trade_off": "planner_selected",
            "confidence": 1.0,
            "source": pipeline_path,
        }] if caption and caption.upper() != "NONE" else []),
        selected_caption=(caption if caption and caption.upper() != "NONE" else None),
        selected_caption_index=0 if caption and caption.upper() != "NONE" else None,
        visual_plan={
            "layout_notes": "bottom",
            "text_adaptation_level": adaptation_decision,
            "minimal_adaptation_sufficient": True,
            "visual_adaptation_level": "text_only" if visual_change_needed == "none" else "local_visual_adjustment",
            "edit_strategy": "text_replace" if visual_change_needed == "none" else "generative_edit",
            "replace_original_text": bool(caption and caption.upper() != "NONE"),
            "visual_edit_instruction": edit_brief,
        },
        route_decision={
            "text_route": "single_agent_structured",
            "preferred_vision_route": "text_replace" if visual_change_needed == "none" else "generative_edit",
            "can_keep_same_image": visual_change_needed == "none",
            "reason_codes": ["b2_single_pass_brief"],
            "confidence": 0.9,
        },
        critic_feedback={
            "overall_score": None,
            "should_revise": False,
            "revision_target": "none",
            "revision_instruction": "",
            "strengths": ["single-pass planning brief generated"],
            "weaknesses": [],
        },
        pipeline_path=pipeline_path,
        transcreation_mode=adaptation_decision,
        rewriter_variant="",
    )


def build_b2_image_plan(sample: MemeSample, config: Any) -> TranscreationPlan:
    planner = VisionLLMClient(
        api_key=config.vlm_api_key or config.api_key,
        model=config.baseline_b2_model,
        allow_mock=config.mock_mode,
    )
    prompt = build_b2_structured_prompt(sample.source_culture, sample.target_culture)
    raw, _ = planner.generate(prompt, images=[str(Path(sample.image_path).resolve())], temperature=0.0)
    try:
        plan = _plan_from_b2_raw(sample, raw, "b2_single_agent_structured")
    except ValueError as exc:
        raise RuntimeError("B2 planner returned an invalid structured plan; refusing an extra planning call.") from exc
    caption = plan.selected_caption or ""
    if not _caption_matches_target(caption, sample.target_culture):
        if sample.target_culture == "en":
            raise RuntimeError("B2 planner returned non-English target text for en target.")
        if sample.target_culture == "zh":
            raise RuntimeError("B2 planner returned non-Chinese target text for zh target.")
        raise RuntimeError("B2 planner returned target text in an unsupported language.")
    plan.runtime_models = {
        "baseline": "B2",
        "method_label": "B2",
        "source_image_sha256": hashlib.sha256(
            Path(sample.image_path).read_bytes()
        ).hexdigest(),
        "planner": config.baseline_b2_model,
        "execution_layer": config.image_edit_model,
        "model_calls_planned": 2,
        "model_calls_completed": 0 if config.mock_mode else 1,
        "execution_mode": "mock_control_flow" if config.mock_mode else "provider",
        "mock_stages_completed": 1 if config.mock_mode else 0,
    }
    return plan


def run_direct_image_edit(
    sample: MemeSample,
    config: Any,
    output_dir: Path,
    plan: TranscreationPlan,
    prompt: str,
    model: str,
) -> TranscreationPlan:
    target_dir = output_dir / sample.sample_id
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / "output.png"
    inpaint = InpaintEngine(config.inpaint_model_path, config)
    route = plan.route_decision or {}
    visual_plan = plan.visual_plan or {}
    preferred_route = route.get("preferred_vision_route") or visual_plan.get("edit_strategy") or "generative_edit"
    similarity = 0.95 if preferred_route == "text_replace" else 0.9
    edit_plan = {
        "edit_type": "generative_edit",
        "model": model,
        "base_image_path": str(Path(sample.image_path).resolve()),
        "edit_prompt": prompt,
        "negative_prompt": inpaint.negative_prompt,
        "rendered_text_in_image": True,
        "function": "description_edit",
        "similarity": similarity,
    }
    if config.mock_mode:
        rendered = inpaint.render_local_text_edit(
            sample.image_path,
            plan.selected_caption or "Mock target meme",
            {"region_hint": "bottom", "localized_regions": []},
            str(final_path),
        )
        if not rendered:
            from PIL import Image

            with Image.open(sample.image_path) as source:
                source.convert("RGB").save(final_path, format="PNG")
        plan.output_image_path = str(final_path)
        plan.runtime_models = dict(
            plan.runtime_models or {},
            model_calls_completed=0,
            mock_stages_completed=(plan.runtime_models or {}).get(
                "model_calls_planned", 1
            ),
        )
        return plan
    rendered = inpaint.apply_edit(sample.image_path, edit_plan, str(final_path))
    if rendered:
        moderation_marker = target_dir / "moderation_fallback.txt"
        if moderation_marker.exists():
            moderation_marker.unlink()
        plan.output_image_path = str(final_path)
        plan.runtime_models = dict(
            plan.runtime_models or {},
            model_calls_completed=(plan.runtime_models or {}).get("model_calls_planned", 1),
        )
        return plan
    error_type = getattr(inpaint, "last_error_type", "") or "image_edit_failed"
    raise RuntimeError(f"{error_type}: image execution did not produce output")


def run_b1_direct_image(sample: MemeSample, config: Any, output_dir: Path) -> TranscreationPlan:
    plan = build_b1_image_plan(sample, config)
    return run_direct_image_edit(
        sample=sample,
        config=config,
        output_dir=output_dir,
        plan=plan,
        prompt=build_b1_prompt(sample.source_culture, sample.target_culture),
        model=config.baseline_b1_model,
    )


def _infer_b3_reference(image_path: str) -> Path:
    source = Path(image_path).expanduser().resolve()
    if source.name == "1_orig.png":
        candidate = source.with_name("2_flux.png")
        if candidate.is_file():
            return candidate
    match = re.fullmatch(r"original_(.+)", source.stem)
    if match:
        sample_id = match.group(1)
        candidates = [
            path
            for path in source.parent.glob(f"english_{sample_id}_with_caption.*")
            if ".mask." not in path.name and path.is_file()
        ]
        if len(candidates) == 1:
            return candidates[0].resolve()
    raise FileNotFoundError(
        "B3 is the paired output distributed with the reference benchmark. "
        "Pass --reference-output when it cannot be inferred beside the source image."
    )


def run_b3_reference(
    sample: MemeSample,
    config: Any,
    output_dir: Path,
    reference_output: str | None,
) -> TranscreationPlan:
    reference = (
        Path(reference_output).expanduser().resolve()
        if reference_output
        else _infer_b3_reference(sample.image_path)
    )
    if not reference.is_file():
        raise FileNotFoundError(f"B3 reference output does not exist: {reference}")
    from core.schema.meme_sample import validate_image_file

    validate_image_file(reference)
    target = output_dir / sample.sample_id / "output.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    with Image.open(reference) as source:
        source.convert("RGB").save(target, format="PNG")
    return TranscreationPlan(
        sample_id=sample.sample_id,
        source_culture=sample.source_culture,
        target_culture=sample.target_culture,
        pipeline_path="b3_reference_benchmark",
        transcreation_mode="reference_output",
        rewriter_variant="",
        output_image_path=str(target),
        runtime_models={
            "baseline": "B3",
            "method_label": "B3",
            "source_image_sha256": hashlib.sha256(
                Path(sample.image_path).read_bytes()
            ).hexdigest(),
            "source": "paired reference output",
            "reference_output_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        },
    )


def run_b2_structured(sample: MemeSample, config: Any, output_dir: Path, skip_vision: bool) -> TranscreationPlan:
    plan = build_b2_image_plan(sample, config)
    if skip_vision:
        return plan
    return run_direct_image_edit(
        sample=sample,
        config=config,
        output_dir=output_dir,
        plan=plan,
        prompt=build_b2_prompt(sample.source_culture, sample.target_culture, plan),
        model=config.image_edit_model,
    )


def main(argv: list[str] | None = None) -> int:
    from core.utils.env_file import load_env_file

    args = parse_args(argv)
    env_path = ROOT / ".env"
    if env_path.exists():
        load_env_file(env_path)
    config = get_config()
    if args.mock:
        config.mock_mode = True
        config.api_key = ""
        config.vlm_api_key = ""
    setup_logger(log_dir=config.log_dir, level=config.log_level)
    sample = MemeSample.from_image(
        args.image,
        args.source_culture,
        args.target_culture,
        sample_id=args.sample_id,
        source_caption=args.caption,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_original(sample, output_dir)

    try:
        if args.method == "b1_solo_llm":
            plan = (
                build_b1_image_plan(sample, config)
                if args.skip_vision
                else run_b1_direct_image(sample, config, output_dir)
            )
        elif args.method == "b2_single_agent_structured":
            plan = run_b2_structured(sample, config, output_dir, skip_vision=args.skip_vision)
        else:
            plan = run_b3_reference(sample, config, output_dir, args.reference_output)
    except Exception as exc:
        print(f"Baseline run failed: {exc}", file=sys.stderr)
        return 2

    if args.skip_vision:
        save_plan(plan, output_dir)
        print(f"Plan saved to {output_dir / sample.sample_id / 'plan.json'}")
        return 0
    try:
        output_path = validate_output_png(plan, output_dir)
    except RuntimeError as exc:
        print(f"Image edit failed: {exc}", file=sys.stderr)
        return 1
    save_plan(plan, output_dir)
    print(f"Output saved to {output_path}")
    print(f"Plan saved to {output_dir / sample.sample_id / 'plan.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
