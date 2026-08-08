#!/usr/bin/env python3
"""Entry point for meme transcreation pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# Add project root for imports
_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))

from core.schema.meme_sample import MemeSample
from core.schema.transcreation_plan import TranscreationPlan
from core.utils.config import get_config
from core.utils.logging import setup_logger
from core.utils.ocr import extract_text_regions
from core.utils.api_clients import VisionLLMClient, TextLLMClient
from core.agents.intention_analyzer import IntentionAnalyzer
from core.agents.coupling_analyzer import CouplingAnalyzer
from core.agents.router_agent import RouterAgent
from core.agents.five_agent_facades import (
    UnderstandingAgent,
    CoordinatorAgent,
    CulturalAdaptationAgent,
    RewritingAgent,
    CriticAgentFacade,
)
from core.agents.cultural_mapper import CulturalMapper
from core.agents.direct_translator import DirectTranslator
from core.agents.humor_rewriter import HumorRewriter
from core.agents.humor_rewriter import LLMRewriterBackend, OpenSourceRewriterBackend
from core.agents.critic_agent import CriticAgent
from core.controller.revision_policy import RevisionPolicy
from core.controller.orchestrator import Orchestrator
from core.vision.inpaint_engine import InpaintEngine


class MockRewriterBackend:
    """Deterministic offline caption backend used only by ``--mock``."""

    def generate(self, prompt: str, **kwargs) -> str:
        candidates = [
            {"text": "Mock caption", "confidence": 0.9},
            {"text": "Mock caption alt", "confidence": 0.8},
            {"text": "Mock caption short", "confidence": 0.7},
        ]
        schema = kwargs.get("guided_json") or {}
        item_properties = (
            schema.get("properties", {})
            .get("candidates", {})
            .get("items", {})
            .get("properties", {})
        )
        if "trade_off" in item_properties:
            for candidate, trade_off in zip(
                candidates, ("literal", "natural", "meme_native")
            ):
                candidate["trade_off"] = trade_off
        return __import__("json").dumps({"candidates": candidates})


def build_orchestrator(config) -> Orchestrator:
    """Build orchestrator with all components."""
    vlm = VisionLLMClient(
        api_key=config.vlm_api_key or config.api_key,
        model=config.vlm_model,
        allow_mock=config.mock_mode,
    )
    llm = TextLLMClient(
        api_key=config.api_key,
        model=config.text_llm_model,
        allow_mock=config.mock_mode,
    )
    judge = TextLLMClient(
        api_key=config.api_key,
        model=config.judge_model,
        allow_mock=config.mock_mode,
    )
    closed_rewriter_llm = TextLLMClient(
        api_key=config.api_key,
        model=config.closed_rewriter_model,
        allow_mock=config.mock_mode,
    )

    if config.mock_mode:
        vlm.api_key = ""
        llm.api_key = ""
        judge.api_key = ""
        closed_rewriter_llm.api_key = ""

    intention = IntentionAnalyzer(vlm, config)
    coupling = CouplingAnalyzer(vlm, config)
    router = RouterAgent(config, llm_client=llm)
    direct_backend = closed_rewriter_llm if config.rewriter_variant == "a2" else llm
    if config.mock_mode:
        direct_backend = MockRewriterBackend()
    elif config.rewriter_variant != "a2":
        direct_backend = OpenSourceRewriterBackend(config.rewriter_api_base, config)
    translator = DirectTranslator(direct_backend, config)
    mapper = CulturalMapper(llm, config=config)
    if config.mock_mode:
        rewriter_backend = MockRewriterBackend()
    elif config.rewriter_variant == "a2":
        rewriter_backend = LLMRewriterBackend(closed_rewriter_llm, config)
    else:
        rewriter_backend = OpenSourceRewriterBackend(config.rewriter_api_base, config)
    rewriter = HumorRewriter(rewriter_backend, config)
    critic = CriticAgent(judge, config)  # 候选审核
    policy = RevisionPolicy(config, llm_client=llm)
    inpaint = InpaintEngine(config.inpaint_model_path, config)

    understanding_agent = UnderstandingAgent(intention, coupling)
    coordinator_agent = CoordinatorAgent(router, policy)
    cultural_adaptation_agent = CulturalAdaptationAgent(mapper)
    rewriting_agent = RewritingAgent(translator, rewriter)
    critic_facade = CriticAgentFacade(critic)

    if config.mock_mode:
        ocr_fn = lambda p: ""
        text_region_fn = lambda p: []
    else:
        # Structured OCR is authoritative: an empty list means there is no
        # translatable meme text (possibly only a watermark/credit). Running a
        # A second raw OCR pass could incorrectly turn non-caption text
        # into source caption text.
        ocr_fn = lambda p: ""
        text_region_fn = lambda p: extract_text_regions(p, vlm_client=vlm)
    return Orchestrator(
        understanding_agent=understanding_agent,
        coordinator_agent=coordinator_agent,
        cultural_adaptation_agent=cultural_adaptation_agent,
        rewriting_agent=rewriting_agent,
        critic_facade=critic_facade,
        intention_analyzer=intention,
        coupling_analyzer=coupling,
        router_agent=router,
        cultural_mapper=mapper,
        direct_translator=translator,
        humor_rewriter=rewriter,
        critic_agent=critic,
        revision_policy=policy,
        inpaint_engine=inpaint,
        ocr_fn=ocr_fn,
        text_region_fn=text_region_fn,
        config={
            "output_dir": config.output_dir,
            "skip_vision": config.skip_vision,
            "debug_mode": config.debug_mode,
            "disable_critic_loop": config.disable_critic_loop,
            "disable_routing": config.disable_routing,
            "disable_cultural_planning": config.disable_cultural_planning,
            "rewriter_variant": config.rewriter_variant,
            "rewriter_model": (
                config.closed_rewriter_model
                if config.rewriter_variant == "a2"
                else config.rewriter_model
            ),
            "mock_mode": config.mock_mode,
            "strict_candidate_count": (
                not config.mock_mode and config.rewriter_variant in {"a1", "a2", "m"}
            ),
            "runtime_models": {
                "method_label": _method_label(config),
                "execution_mode": (
                    "mock_control_flow" if config.mock_mode else "provider"
                ),
                "interpreter": config.vlm_model,
                "coordinator": config.text_llm_model,
                "cultural_mapping": config.text_llm_model,
                "rewriter": (
                    config.closed_rewriter_model
                    if config.rewriter_variant == "a2"
                    else config.rewriter_model
                ),
                "critic": config.judge_model,
                "execution_layer": config.image_edit_model,
            },
        },
    )


def _method_label(config) -> str:
    """Return the public workflow label represented by the active switches."""
    variant = str(config.rewriter_variant or "a1").lower()
    if variant == "m" and config.disable_routing and config.disable_cultural_planning:
        return "A4"
    if variant == "m" and config.disable_critic_loop:
        return "A3"
    return {"m": "M", "a1": "A1", "a2": "A2"}.get(variant, "mock")


def _validate_method_switches(config) -> None:
    """Reject undocumented combinations instead of mislabelling a hybrid run."""
    variant = str(config.rewriter_variant or "a1").lower()
    switches = (
        bool(config.disable_critic_loop),
        bool(config.disable_routing),
        bool(config.disable_cultural_planning),
    )
    allowed = {
        ("m", False, False, False): "M",
        ("a1", False, False, False): "A1",
        ("a2", False, False, False): "A2",
        ("m", True, False, False): "A3",
        ("m", False, True, True): "A4",
    }
    key = (variant, *switches)
    if key not in allowed:
        raise RuntimeError(
            "Unsupported workflow combination. Use M, A1, A2, A3, or A4 "
            "with the documented switches."
        )


def _validate_runtime_config(config, args) -> None:
    """Fail fast on missing runtime dependencies instead of silently using mock outputs."""
    if config.mock_mode:
        return
    if not (config.vlm_api_key or config.api_key):
        raise RuntimeError(
            "Missing DASHSCOPE_API_KEY. "
            "The current code no longer falls back to silent mock output."
        )
    if not config.api_key:
        raise RuntimeError(
            "Missing DASHSCOPE_API_KEY. Cultural mapping, judging, and LLM rewriter need it."
        )
    if config.rewriter_variant != "a2":
        if not config.rewriter_api_base.startswith(("http://", "https://")):
            raise RuntimeError(
                "Missing an HTTP(S) OpenAI-compatible REWRITER_API_BASE. "
                "Use --rewriter-variant a2 for the Qwen3-Max ablation."
            )
    variant = str(getattr(config, "rewriter_variant", "a1") or "a1").lower()
    if variant not in {"m", "a1", "a2"}:
        raise RuntimeError("REWRITER_VARIANT must be one of: m, a1, a2")
    if variant in {"m", "a1"}:
        if not str(getattr(config, "rewriter_model", "") or "").strip():
            raise RuntimeError("M/A1 require a non-empty REWRITER_MODEL.")


def _validated_output_paths(plan: TranscreationPlan, config, sample: MemeSample) -> tuple[Path, Path]:
    """Validate that a run produced a persisted plan and a readable output image."""
    if (plan.source_caption or plan.ocr_text or "").strip() and not (
        plan.selected_caption or ""
    ).strip():
        raise RuntimeError("Pipeline found source text but selected no translated caption.")
    if plan.rewriter_variant in {"a1", "a2", "m"} and (
        plan.source_caption or plan.ocr_text or ""
    ).strip() and len(plan.caption_candidates or []) != 3:
        raise RuntimeError(
            "M/A1/A2 inference must persist exactly three complete caption candidates."
        )
    plan_path = (Path(config.output_dir) / sample.sample_id / "plan.json").resolve()
    if not plan_path.is_file():
        raise RuntimeError(f"Pipeline did not persist plan.json: {plan_path}")
    if not plan.output_image_path:
        raise RuntimeError("Pipeline completed without an output image path.")
    output_path = Path(plan.output_image_path).expanduser().resolve()
    if output_path.parent != plan_path.parent:
        raise RuntimeError(
            f"Pipeline output escaped the sample output directory: {output_path}"
        )
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Pipeline did not produce a non-empty output image: {output_path}")
    try:
        from core.schema.meme_sample import validate_image_file

        validate_image_file(output_path, require_format="PNG")
    except Exception as exc:
        raise RuntimeError(f"Pipeline output is not a readable image: {output_path}") from exc
    return plan_path, output_path


def _print_success(plan: TranscreationPlan, plan_path: Path, output_path: Path) -> None:
    """Print human-readable paths plus a stable machine-readable result line."""
    print(f"Selected caption: {plan.selected_caption or ''}")
    print(f"Plan: {plan_path}")
    print(f"Output image: {output_path}")
    print(
        "TRANSMEME_RESULT="
        + json.dumps(
            {
                "status": "ok",
                "selected_caption": plan.selected_caption or "",
                "plan": str(plan_path),
                "output_image": str(output_path),
                "rewriter_variant": plan.rewriter_variant,
                "rewriter_model": plan.rewriter_model,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def main(argv: list[str] | None = None) -> int:
    # All public entrypoints accept the same repository-local configuration.
    # Existing shell variables keep precedence over values from .env.
    from core.utils.env_file import load_env_file

    env_path = _root / ".env"
    if env_path.exists():
        load_env_file(env_path)

    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to source meme image")
    parser.add_argument("--sample-id", default=None, help="Optional explicit sample id for output directory naming")
    parser.add_argument("--source-culture", default="en", help="Source culture tag")
    parser.add_argument("--target-culture", default="zh", help="Target culture tag")
    parser.add_argument("--caption", default=None, help="Optional source caption")
    parser.add_argument("--mock", action="store_true", help="Use mock API responses")
    parser.add_argument("--skip-vision", action="store_true", help="Skip image editing")
    parser.add_argument(
        "--rewriter-variant",
        choices=("m", "a1", "a2"),
        default=None,
        help="m=full workflow, a1=basic text workflow, a2=closed text model",
    )
    parser.add_argument("--debug", action="store_true", help="Save intermediate plans per step")
    parser.add_argument("--disable-critic-loop", action="store_true", help="Ablation: skip critic scoring and revision loop")
    parser.add_argument("--disable-routing", action="store_true", help="Ablation: skip explicit routing decisions")
    parser.add_argument("--disable-cultural-planning", action="store_true", help="Ablation: skip cultural mapping/planning stage")
    args = parser.parse_args(argv)

    config = get_config()
    if args.mock:
        config.mock_mode = True
        # Mock runs must remain offline even if the caller's shell contains a
        # valid credential. This also lets the image stage exercise its local
        # text-rendering fallback without contacting DashScope.
        config.api_key = ""
        config.vlm_api_key = ""
    if args.skip_vision:
        config.skip_vision = True
    config.rewriter_variant = args.rewriter_variant or config.rewriter_variant
    config.debug_mode = args.debug or config.debug_mode
    config.disable_critic_loop = args.disable_critic_loop or config.disable_critic_loop
    config.disable_routing = args.disable_routing or config.disable_routing
    config.disable_cultural_planning = args.disable_cultural_planning or config.disable_cultural_planning
    _validate_method_switches(config)
    _validate_runtime_config(config, args)

    logger = setup_logger(log_dir=config.log_dir, level=config.log_level)
    logger.info("Starting transcreation")

    sample = MemeSample.from_image(
        args.image,
        args.source_culture,
        args.target_culture,
        sample_id=args.sample_id,
        source_caption=args.caption,
    )

    # Bind resumable batch artifacts to the exact source bytes.
    source_sha256 = hashlib.sha256(Path(sample.image_path).read_bytes()).hexdigest()

    orch = build_orchestrator(config)
    plan = orch.run(sample)
    plan.runtime_models = dict(
        plan.runtime_models or {}, source_image_sha256=source_sha256
    )
    plan.save_json(Path(config.output_dir) / sample.sample_id / "plan.json")

    plan_path, output_path = _validated_output_paths(plan, config, sample)
    logger.info("Transcreation completed sample_id=%s", sample.sample_id)
    _print_success(plan, plan_path, output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
