"""Orchestrator - Run full transcreation pipeline."""

import logging
from pathlib import Path
import time
from typing import Any

from ..schema.meme_sample import MemeSample
from ..schema.transcreation_plan import TranscreationPlan
from ..schema.critic_feedback import CriticFeedback

logger = logging.getLogger(__name__)


class Orchestrator:
    """Coordinate the full transcreation pipeline."""

    def __init__(
        self,
        understanding_agent: Any = None,
        coordinator_agent: Any = None,
        cultural_adaptation_agent: Any = None,
        rewriting_agent: Any = None,
        critic_facade: Any = None,
        intention_analyzer: Any = None,
        coupling_analyzer: Any = None,
        cultural_mapper: Any = None,
        humor_rewriter: Any = None,
        critic_agent: Any = None,
        revision_policy: Any = None,
        inpaint_engine: Any = None,
        ocr_fn: Any = None,
        text_region_fn: Any = None,
        direct_translator: Any = None,
        router_agent: Any = None,
        config: Any = None,
    ) -> None:
        self.understanding_agent = understanding_agent
        self.coordinator_agent = coordinator_agent
        self.cultural_adaptation_agent = cultural_adaptation_agent
        self.rewriting_agent = rewriting_agent
        self.critic_facade = critic_facade
        self.intention = intention_analyzer
        self.coupling = coupling_analyzer
        self.router = router_agent
        self.mapper = cultural_mapper
        self.rewriter = humor_rewriter
        self.critic = critic_agent
        self.policy = revision_policy
        self.inpaint = inpaint_engine
        self.ocr_fn = ocr_fn or (lambda p: "")
        self.text_region_fn = text_region_fn or (lambda p: [])
        self.direct_translator = direct_translator
        self.config = config or {}

    def run(self, sample: MemeSample) -> TranscreationPlan:
        """Run full pipeline and return plan."""
        run_started = time.perf_counter()
        logger.info("Pipeline run start sample_id=%s", sample.sample_id)
        self._save_original_image(sample)
        plan = TranscreationPlan(
            sample_id=sample.sample_id,
            source_culture=sample.source_culture,
            target_culture=sample.target_culture,
            source_caption=sample.source_caption,
            ocr_text=sample.ocr_text,
            text_regions=list(sample.text_regions or []),
            pipeline_path="full",
            transcreation_mode="literal",
            rewriter_variant=str(self.config.get("rewriter_variant") or "a1"),
            rewriter_model=str(self.config.get("rewriter_model") or ""),
            runtime_models=dict(self.config.get("runtime_models") or {}),
        )
        if not plan.source_caption:
            step_started = time.perf_counter()
            logger.info("Step OCR start sample_id=%s", sample.sample_id)
            try:
                text_regions = self._normalize_text_regions(self.text_region_fn(sample.image_path))
            except Exception as e:
                raise RuntimeError(f"Text region extraction failed for {sample.sample_id}") from e

            if text_regions:
                sample.text_regions = list(text_regions)
                plan.text_regions = list(text_regions)
                region_text = self._join_region_texts(text_regions)
                if region_text:
                    plan.source_caption = region_text
                    plan.ocr_text = region_text
            else:
                try:
                    ocr_text = self.ocr_fn(sample.image_path)
                except Exception as e:
                    raise RuntimeError(f"VLM text extraction failed for {sample.sample_id}") from e
                if ocr_text:
                    plan.source_caption = ocr_text
                    plan.ocr_text = ocr_text
            logger.info(
                "Step OCR done sample_id=%s elapsed=%.2fs ocr_chars=%d region_count=%d",
                sample.sample_id,
                time.perf_counter() - step_started,
                len(plan.ocr_text or ""),
                len(plan.text_regions or []),
            )
        elif plan.text_regions:
            plan.text_regions = self._normalize_text_regions(plan.text_regions)
        self._debug_save(plan, sample, "01_after_ocr")

        text = (plan.source_caption or plan.ocr_text or "").strip()
        has_text = bool(text)
        disable_routing = bool(self.config.get("disable_routing"))
        disable_critic_loop = bool(self.config.get("disable_critic_loop"))
        disable_cultural_planning = bool(self.config.get("disable_cultural_planning"))
        step_started = time.perf_counter()
        logger.info("Step understanding start sample_id=%s", sample.sample_id)
        if self.understanding_agent:
            plan = self.understanding_agent.run(plan, sample.image_path)
        else:
            plan = self.intention.run(plan, sample.image_path)
            if self.coupling:
                plan = self.coupling.run(plan, sample.image_path)
        logger.info("Step understanding done sample_id=%s elapsed=%.2fs", sample.sample_id, time.perf_counter() - step_started)
        self._debug_save(plan, sample, "02_after_understanding")

        if has_text:
            if disable_routing:
                route_decision = {
                    "text_route": "full",
                    "transcreation_mode": "literal",
                    "preferred_vision_route": "text_replace",
                    "review_required": False,
                    "review_outcome": "not_reviewed",
                    "can_keep_same_image": True,
                    "reason_codes": ["routing_disabled"],
                    "confidence": 0.7,
                }
            elif self.coordinator_agent:
                route_decision = self.coordinator_agent.decide_pre_route(plan, text)
            else:
                if not self.router:
                    raise RuntimeError("No Coordinator routing implementation is configured.")
                route_decision = self.router.decide_pre_mapping(plan, text)
            plan.route_decision = route_decision
            direct_level = route_decision.get("transcreation_mode")
            if route_decision.get("text_route") == "full" and direct_level and direct_level != "literal":
                plan.pipeline_path = "full"
                plan.transcreation_mode = direct_level
                plan.visual_plan = dict(plan.visual_plan or {}, text_adaptation_level=direct_level)
                logger.info(
                    "Escalate direct_to_full sample_id=%s text_adaptation_level=%s literal_trap_count=%d",
                    sample.sample_id,
                    direct_level,
                    len(plan.literal_traps or []),
                )
            elif route_decision.get("text_route") == "direct" and (self.rewriting_agent or self.direct_translator):
                logger.info(
                    "Route direct sample_id=%s source_chars=%d",
                    sample.sample_id,
                    len(text),
                )
                plan.pipeline_path = "direct"
                plan.transcreation_mode = "literal"
                if self._has_multiple_segments(plan):
                    plan = self._run_multi_segment_selection(plan, text, mode="direct", disable_critic_loop=disable_critic_loop)
                else:
                    if self.rewriting_agent:
                        plan = self.rewriting_agent.run_direct(plan, text)
                    elif hasattr(self.direct_translator, "generate_candidates"):
                        plan.caption_candidates = self.direct_translator.generate_candidates(
                            text, plan.source_culture, plan.target_culture, num_candidates=3
                        )
                    else:
                        translated = self.direct_translator.translate(
                            text, plan.source_culture, plan.target_culture
                        )
                        plan.caption_candidates = [
                            {"text": translated, "trade_off": "literal", "style_tag": "direct", "confidence": 1.0, "source": "direct_translator"}
                        ]
                    if disable_critic_loop:
                        plan = self._select_without_critic(plan, reason="critic_loop_disabled_direct")
                    else:
                        step_started = time.perf_counter()
                        logger.info("Step critic start sample_id=%s mode=direct", sample.sample_id)
                        plan = self.critic_facade.evaluate_candidates(plan) if self.critic_facade else self.critic.run(plan)
                        logger.info(
                            "Step critic done sample_id=%s mode=direct elapsed=%.2fs selected_index=%s",
                            sample.sample_id,
                            time.perf_counter() - step_started,
                            plan.selected_caption_index,
                        )
                if not plan.selected_caption and plan.caption_candidates:
                    plan.selected_caption = plan.caption_candidates[0].get("text")
                defaults = {"edit_type": "text_overlay", "layout_notes": "bottom"}
                normalized = "".join(text.split())
                defaults["text_adaptation_level"] = "literal"
                if len(normalized) <= 4:
                    defaults.update({
                        "layout_notes": "bottom_right",
                        "replace_original_text": True,
                        "bubble_style": "label",
                    })
                plan.visual_plan = dict(defaults, **(plan.visual_plan or {}))
                logger.info(
                    "Direct translation path candidates=%d selected_index=%s",
                    len(plan.caption_candidates or []),
                    plan.selected_caption_index,
                )
            else:
                logger.info(
                    "Route full sample_id=%s source_chars=%d",
                    sample.sample_id,
                    len(text),
                )
                plan.pipeline_path = "full"
        else:
            plan.pipeline_path = "full"
            plan.transcreation_mode = "visual_only"
            plan.route_decision = {
                "text_route": "skip_text",
                "transcreation_mode": "visual_only",
                "preferred_vision_route": "text_replace",
                "review_required": False,
                "review_outcome": "not_reviewed",
                "can_keep_same_image": None,
                "reason_codes": ["no_text_skip_rewriting"],
                "confidence": 0.95,
            }

        if plan.pipeline_path == "direct" and has_text:
            caption = plan.selected_caption or ""
            plan.selected_caption = caption
        else:
            if disable_cultural_planning:
                plan.culture_specific_elements = []
                plan.target_equivalents = []
                plan.adaptation_strategy = []
                plan.target_style_constraints = []
                plan.risk_flags = []
                plan.visual_element_mappings = []
                plan.transcreation_mode = "literal"
                plan.visual_plan = dict(plan.visual_plan or {})
                plan.visual_plan.update({
                    "text_adaptation_level": "literal",
                    "minimal_adaptation_sufficient": True,
                    "adaptation_tier": "understandable_as_is",
                    "comprehension_gap": "low",
                    "visual_cultural_gap": "low",
                    "visual_cultural_adaptation_needed": False,
                    "requires_entity_replacement": False,
                })
                plan.visual_plan.pop("visual_element_mappings", None)
                plan.visual_plan.pop("visual_edit_instruction", None)
                plan.route_decision = dict(
                    plan.route_decision or {},
                    text_route="direct",
                    preferred_vision_route="text_replace",
                    can_keep_same_image=True,
                    reason_codes=list((plan.route_decision or {}).get("reason_codes") or []) + ["cultural_planning_disabled", "force_direct_translation"],
                )
            else:
                step_started = time.perf_counter()
                logger.info("Step mapping start sample_id=%s mode=%s", sample.sample_id, "text" if has_text else "image_only")
                plan = self.cultural_adaptation_agent.run(plan) if self.cultural_adaptation_agent else self.mapper.run(plan)
                if has_text:
                    if disable_routing:
                        plan.route_decision = dict(plan.route_decision or {}, review_outcome="routing_disabled")
                    elif self.coordinator_agent:
                        plan.route_decision = self.coordinator_agent.refine_post_mapping(plan, text)
                    else:
                        if self.router:
                            plan.route_decision = self.router.refine_post_mapping(plan, text)
                else:
                    needs_visual_edit = self._needs_visual_edit_without_text(plan)
                    plan.route_decision = {
                        "text_route": "skip_text",
                        "transcreation_mode": "visual_only",
                        "preferred_vision_route": "generative_edit" if needs_visual_edit else "preserve_original",
                        "review_required": False,
                        "review_outcome": "visual_change_required" if needs_visual_edit else "same_image_ok",
                        "can_keep_same_image": not needs_visual_edit,
                        "reason_codes": ["image_only_visual_change"] if needs_visual_edit else ["image_only_keep_original"],
                        "confidence": 0.95,
                    }
                plan.transcreation_mode = (plan.visual_plan or {}).get("text_adaptation_level") or plan.transcreation_mode
                logger.info("Step mapping done sample_id=%s elapsed=%.2fs", sample.sample_id, time.perf_counter() - step_started)
            self._debug_save(plan, sample, "03_after_mapping")

            if has_text:
                if disable_critic_loop:
                    if self._has_multiple_segments(plan):
                        plan = self._run_multi_segment_selection(plan, text, mode="full", disable_critic_loop=True)
                    else:
                        step_started = time.perf_counter()
                        logger.info("Step rewriter start sample_id=%s round=%d", sample.sample_id, 1)
                        plan = self.rewriting_agent.run_full(plan) if self.rewriting_agent else self.rewriter.run(plan)
                        logger.info(
                            "Step rewriter done sample_id=%s round=%d elapsed=%.2fs candidates=%d",
                            sample.sample_id,
                            1,
                            time.perf_counter() - step_started,
                            len(plan.caption_candidates or []),
                        )
                        self._debug_save(plan, sample, "04_after_rewriter")
                        plan = self._select_without_critic(plan, reason="critic_loop_disabled_full")
                else:
                    if self._has_multiple_segments(plan):
                        plan = self._run_multi_segment_selection(plan, text, mode="full", disable_critic_loop=False)
                    else:
                        max_revisions = 2
                        revision_feedback = None
                        for round_num in range(max_revisions + 1):
                            step_started = time.perf_counter()
                            logger.info("Step rewriter start sample_id=%s round=%d", sample.sample_id, round_num + 1)
                            if revision_feedback:
                                revised = (
                                    self.rewriting_agent.revise(plan, revision_feedback)
                                    if self.rewriting_agent
                                    else self.rewriter.rewrite_with_feedback(plan, revision_feedback)
                                )
                                plan.caption_candidates = list(revised or [])
                            else:
                                plan = self.rewriting_agent.run_full(plan) if self.rewriting_agent else self.rewriter.run(plan)
                            if self.config.get("strict_candidate_count") and len(plan.caption_candidates or []) != 3:
                                raise RuntimeError(
                                    "This workflow requires exactly three complete "
                                    f"Rewriter candidates; received {len(plan.caption_candidates or [])}."
                                )
                            logger.info(
                                "Step rewriter done sample_id=%s round=%d elapsed=%.2fs candidates=%d",
                                sample.sample_id,
                                round_num + 1,
                                time.perf_counter() - step_started,
                                len(plan.caption_candidates or []),
                            )
                            self._debug_save(plan, sample, "04_after_rewriter")

                            step_started = time.perf_counter()
                            logger.info("Step critic start sample_id=%s round=%d", sample.sample_id, round_num + 1)
                            plan = self.critic_facade.evaluate_candidates(plan) if self.critic_facade else self.critic.run(plan)
                            logger.info(
                                "Step critic done sample_id=%s round=%d elapsed=%.2fs selected_index=%s",
                                sample.sample_id,
                                round_num + 1,
                                time.perf_counter() - step_started,
                                plan.selected_caption_index,
                            )
                            self._debug_save(plan, sample, "05_after_critic")

                            feedback = CriticFeedback.from_dict(plan.critic_feedback or {})
                            decision = self.coordinator_agent.decide_revision(plan, feedback) if self.coordinator_agent else (
                                self.policy.decide(plan, feedback) if self.policy else {"action": "accept"}
                            )
                            logger.info("Revision decision sample_id=%s round=%d action=%s", sample.sample_id, round_num + 1, decision.get("action"))

                            if decision["action"] == "accept":
                                break
                            if round_num >= max_revisions:
                                logger.warning(
                                    "Revision limit reached sample_id=%s max_revisions=%d",
                                    sample.sample_id,
                                    max_revisions,
                                )
                                break
                            if decision["action"] == "revise_mapping":
                                plan.revision_history.append({"round": round_num + 1, "decision": decision})
                                step_started = time.perf_counter()
                                logger.info("Step mapping start sample_id=%s round=%d", sample.sample_id, round_num + 2)
                                plan = self.cultural_adaptation_agent.run(plan) if self.cultural_adaptation_agent else self.mapper.run(plan)
                                if self.coordinator_agent:
                                    plan.route_decision = self.coordinator_agent.refine_post_mapping(plan, text)
                                else:
                                    if self.router:
                                        plan.route_decision = self.router.refine_post_mapping(plan, text)
                                plan.transcreation_mode = (plan.visual_plan or {}).get("text_adaptation_level") or plan.transcreation_mode
                                logger.info("Step mapping done sample_id=%s round=%d elapsed=%.2fs", sample.sample_id, round_num + 2, time.perf_counter() - step_started)
                                self._debug_save(plan, sample, "03_after_mapping")
                                revision_feedback = None
                                continue
                            if decision["action"] == "revise_caption":
                                plan.revision_history.append({"round": round_num + 1, "decision": decision})
                                revision_feedback = plan.critic_feedback or {}
                                continue
                            if decision["action"] == "revise_visual":
                                plan.revision_history.append({"round": round_num + 1, "decision": decision})
                                plan.visual_plan = plan.visual_plan or {}
                                plan.visual_plan["revision_notes"] = decision.get("reason", "")
                                break
                            break

                caption = plan.selected_caption or (plan.caption_candidates[0]["text"] if plan.caption_candidates else "")
                plan.selected_caption = caption
            else:
                caption = ""

        if plan.visual_plan.get("replace_original_text") and not (plan.selected_caption or "").strip():
            logger.warning(
                "Disable text replacement due to empty selected caption sample_id=%s",
                sample.sample_id,
            )
            plan.visual_plan = dict(plan.visual_plan or {}, replace_original_text=False)

        # 9. visual_plan：IntentionAnalyzer 初稿 + CulturalMapper 补充 + Orchestrator 最终合并
        defaults = {"edit_type": "text_overlay", "layout_notes": "bottom"}
        plan.visual_plan = dict(defaults, **(plan.visual_plan or {}))
        if not has_text and not self._needs_visual_edit_without_text(plan):
            plan.visual_plan = dict(
                plan.visual_plan,
                visual_adaptation_level="none",
                edit_strategy="preserve_original",
                replace_original_text=False,
                text_adaptation_level="visual_only",
            )
            plan.output_image_path = self._copy_original_to_output(sample)
            self._debug_save(plan, sample, "06_after_vision")
            self._save_plan(plan, sample)
            logger.info(
                "Pipeline run done sample_id=%s elapsed=%.2fs mode=%s strategy=%s",
                sample.sample_id,
                time.perf_counter() - run_started,
                plan.pipeline_path,
                plan.visual_plan.get("edit_strategy"),
            )
            return plan
        visual_adaptation_level = self._visual_adaptation_level(plan)
        plan.visual_plan = dict(plan.visual_plan, visual_adaptation_level=visual_adaptation_level)
        if self._should_use_text_replacement(plan):
            plan.visual_plan = dict(
                plan.visual_plan,
                edit_strategy="text_replace",
                replace_original_text=True,
            )
        else:
            plan.visual_plan = dict(
                plan.visual_plan,
                edit_strategy="generative_edit",
            )

        plan = self._run_vision_step(plan, sample, caption=caption)
        self._debug_save(plan, sample, "06_after_vision")

        # Persist the final plan for reproducibility and inspection.
        self._save_plan(plan, sample)
        logger.info(
            "Pipeline run done sample_id=%s elapsed=%.2fs mode=%s strategy=%s",
            sample.sample_id,
            time.perf_counter() - run_started,
            plan.pipeline_path,
            plan.visual_plan.get("edit_strategy"),
        )
        return plan

    def _select_without_critic(self, plan: TranscreationPlan, reason: str) -> TranscreationPlan:
        if not plan.caption_candidates:
            plan.selected_caption = ""
            plan.selected_caption_index = None
            plan.critic_feedback = {
                "overall_score": None,
                "should_revise": False,
                "revision_target": "none",
                "revision_instruction": "",
                "strengths": [reason],
                "weaknesses": [],
            }
            return plan
        # Without the Critic there is no principled quality selector. Use the
        # first provider completion so the ablation adds neither randomness nor
        # an undisclosed scoring heuristic.
        plan.selected_caption_index = 0
        plan.selected_caption = plan.caption_candidates[0].get("text", "")
        plan.critic_feedback = {
            "overall_score": None,
            "should_revise": False,
            "revision_target": "none",
            "revision_instruction": "",
            "strengths": [reason, "first_provider_completion_selected"],
            "weaknesses": [],
        }
        return plan

    def _has_multiple_segments(self, plan: TranscreationPlan) -> bool:
        return len(self._segment_texts(plan)) > 1

    def _run_multi_segment_selection(
        self,
        plan: TranscreationPlan,
        text: str,
        mode: str,
        disable_critic_loop: bool,
    ) -> TranscreationPlan:
        segments = self._segment_texts(plan) or [line.strip() for line in (text or "").splitlines() if line.strip()]
        revision_feedback: dict | None = None
        max_revisions = 0 if disable_critic_loop else 2
        for round_num in range(max_revisions + 1):
            per_segment_details = []
            for idx, segment in enumerate(segments):
                subplan = TranscreationPlan.from_dict(plan.to_dict())
                subplan.sample_id = f"{plan.sample_id}::seg{idx}"
                subplan.source_caption = segment
                subplan.ocr_text = segment
                subplan.text_regions = []
                subplan.caption_candidates = []
                subplan.selected_caption = None
                subplan.selected_caption_index = None
                if mode == "direct":
                    if self.rewriting_agent:
                        subplan = self.rewriting_agent.run_direct(subplan, segment)
                    elif hasattr(self.direct_translator, "generate_candidates"):
                        subplan.caption_candidates = self.direct_translator.generate_candidates(
                            segment, plan.source_culture, plan.target_culture, num_candidates=3
                        )
                    else:
                        translated = self.direct_translator.translate(
                            segment, plan.source_culture, plan.target_culture
                        )
                        subplan.caption_candidates = [{
                            "text": translated,
                            "trade_off": "literal",
                            "style_tag": "direct",
                            "confidence": 1.0,
                            "source": "direct_translator",
                        }]
                elif self.rewriting_agent and hasattr(self.rewriting_agent, "run_full_segment"):
                    subplan = self.rewriting_agent.run_full_segment(
                        subplan,
                        segment_index=idx,
                        segment_count=len(segments),
                        feedback=revision_feedback,
                    )
                elif hasattr(self.rewriter, "generate_segment_candidates"):
                    subplan.caption_candidates = self.rewriter.generate_segment_candidates(
                        subplan,
                        segment_index=idx,
                        segment_count=len(segments),
                        feedback=revision_feedback,
                    )
                elif revision_feedback:
                    revised = self.rewriter.rewrite_with_feedback(subplan, revision_feedback)
                    subplan.caption_candidates = list(revised or [])
                else:
                    subplan = (
                        self.rewriting_agent.run_full(subplan)
                        if self.rewriting_agent else self.rewriter.run(subplan)
                    )
                if self.config.get("strict_candidate_count") and len(subplan.caption_candidates or []) != 3:
                    raise RuntimeError(
                        "The workflow requires exactly three caption "
                        f"candidates per text segment; segment {idx} returned "
                        f"{len(subplan.caption_candidates or [])}."
                    )
                if self.config.get("strict_candidate_count") and any(
                    "\n" in str(candidate.get("text") or "").strip()
                    for candidate in (subplan.caption_candidates or [])
                ):
                    raise RuntimeError(
                        "Multi-region inference requires each caption "
                        f"segment completion to contain one line; segment {idx} returned "
                        "cross-region or multi-line text."
                    )
                per_segment_details.append({
                    "segment_index": idx,
                    "source_text": segment,
                    "caption_candidates": list(subplan.caption_candidates),
                })

            usable_candidates = min(
                len(detail["caption_candidates"]) for detail in per_segment_details
            )
            expected_candidates = 3 if self.config.get("strict_candidate_count") else usable_candidates
            merged_candidates = []
            for candidate_index in range(expected_candidates):
                segment_candidates = [
                    detail["caption_candidates"][candidate_index]
                    for detail in per_segment_details
                ]
                merged_candidates.append({
                    "text": "\n".join(
                        str(candidate.get("text") or "").strip()
                        for candidate in segment_candidates
                    ),
                    "trade_off": f"multi_segment_candidate_{candidate_index + 1}",
                    "style_tag": "multi_region",
                    "confidence": sum(
                        float(candidate.get("confidence", 0.5))
                        for candidate in segment_candidates
                    ) / len(segment_candidates),
                    "source": f"{mode}_multi_segment",
                    "segment_candidates": segment_candidates,
                })
            plan.caption_candidates = merged_candidates
            if disable_critic_loop:
                return self._select_without_critic(
                    plan, reason=f"multi_segment_{mode}_critic_disabled"
                )

            plan = (
                self.critic_facade.evaluate_candidates(plan)
                if self.critic_facade else self.critic.run(plan)
            )
            feedback = CriticFeedback.from_dict(plan.critic_feedback or {})
            decision = (
                self.coordinator_agent.decide_revision(plan, feedback)
                if self.coordinator_agent
                else self.policy.decide(plan, feedback) if self.policy else {"action": "accept"}
            )
            if decision.get("action") == "accept":
                return plan
            if round_num >= max_revisions:
                return plan
            if decision.get("action") == "revise_mapping":
                plan.revision_history.append({"round": round_num + 1, "decision": decision})
                plan = (
                    self.cultural_adaptation_agent.run(plan)
                    if self.cultural_adaptation_agent else self.mapper.run(plan)
                )
                if self.coordinator_agent:
                    plan.route_decision = self.coordinator_agent.refine_post_mapping(plan, text)
                revision_feedback = None
                continue
            if decision.get("action") == "revise_caption":
                plan.revision_history.append({"round": round_num + 1, "decision": decision})
                revision_feedback = plan.critic_feedback or {}
                continue
            if decision.get("action") == "revise_visual":
                plan.revision_history.append({"round": round_num + 1, "decision": decision})
                plan.visual_plan = dict(
                    plan.visual_plan or {}, revision_notes=decision.get("reason", "")
                )
                return plan
            return plan
        return plan

    def _normalize_text_regions(self, regions: Any) -> list[dict]:
        normalized = []
        for item in regions or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            normalized.append({
                "text": text,
                "position": str(item.get("position") or "").strip().lower(),
                "size": str(item.get("size") or "medium").strip().lower(),
            })
        return normalized

    def _join_region_texts(self, regions: list[dict]) -> str:
        return "\n".join(
            str(item.get("text") or "").strip()
            for item in regions
            if str(item.get("text") or "").strip()
        )

    def _segment_texts(self, plan: TranscreationPlan) -> list[str]:
        region_texts = [
            str(item.get("text") or "").strip()
            for item in (plan.text_regions or [])
            if isinstance(item, dict) and str(item.get("text") or "").strip()
        ]
        if region_texts:
            return region_texts
        return [line.strip() for line in (plan.source_caption or "").splitlines() if line.strip()]

    def _debug_save(self, plan: TranscreationPlan, sample: MemeSample, step: str) -> None:
        if self.config.get("debug_mode"):
            self._save_plan(plan, sample, suffix=step)

    def _output_path(self, sample: MemeSample, filename: str) -> str:
        out = self.config.get("output_dir", "outputs")
        return str(Path(out) / sample.sample_id / filename)

    def _save_plan(self, plan: TranscreationPlan, sample: MemeSample, suffix: str = "") -> None:
        out = self.config.get("output_dir", "outputs")
        name = f"plan_{suffix}.json" if suffix else "plan.json"
        p = Path(out) / sample.sample_id / name
        p.parent.mkdir(parents=True, exist_ok=True)
        plan.save_json(p)

    def _save_original_image(self, sample: MemeSample) -> None:
        out = Path(self.config.get("output_dir", "outputs")) / sample.sample_id / "original.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._convert_to_png(Path(sample.image_path), out)
            logger.info("Saved original image sample_id=%s", sample.sample_id)
        except Exception as e:
            logger.warning("Failed to save original image sample_id=%s: %s", sample.sample_id, e)

    def _copy_original_to_output(self, sample: MemeSample) -> str:
        final_path = self._output_path(sample, "output.png")
        Path(final_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self._convert_to_png(Path(sample.image_path), Path(final_path))
        except Exception as e:
            raise RuntimeError(
                f"Failed to normalize source image for sample_id={sample.sample_id}"
            ) from e
        return final_path

    def _convert_to_png(self, source: Path, destination: Path) -> None:
        """Write a real PNG regardless of the source image's extension."""
        from PIL import Image

        with Image.open(source) as image:
            image.convert("RGB").save(destination, format="PNG")

    def _run_vision_step(self, plan: TranscreationPlan, sample: MemeSample, caption: str) -> TranscreationPlan:
        if self.config.get("skip_vision", False):
            plan.output_image_path = self._copy_original_to_output(sample)
            plan.visual_plan = dict(plan.visual_plan or {}, edit_strategy="preserve_original")
            return plan
        edited_path = sample.image_path
        edit_plan = {}
        image_already_rendered = False
        logger.info(
            "Vision start sample_id=%s strategy=%s mode=%s",
            sample.sample_id,
            plan.visual_plan.get("edit_strategy"),
            plan.pipeline_path,
        )
        if self.inpaint:
            try:
                step_started = time.perf_counter()
                visual_plan = dict(plan.visual_plan or {})
                if plan.text_regions:
                    visual_plan["text_regions"] = list(plan.text_regions)
                edit_plan = self.inpaint.generate_edit_plan(sample.image_path, caption, visual_plan)
                prompt_text = str(edit_plan.get("edit_prompt") or "").strip()
                if prompt_text:
                    prompt_path = self._output_path(sample, "image_edit_prompt.txt")
                    Path(prompt_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(prompt_path).write_text(prompt_text, encoding="utf-8")
                rendered_path = self.inpaint.apply_edit(
                    sample.image_path, edit_plan, self._output_path(sample, "edited.png"),
                )
                if not rendered_path:
                    error_type = getattr(self.inpaint, "last_error_type", "") or "image_edit_failed"
                    error_message = getattr(self.inpaint, "last_error_message", "") or "image edit returned no output"
                    raise RuntimeError(f"{error_type}: {error_message}")
                edited_path = rendered_path
                image_already_rendered = bool(
                    edit_plan.get("rendered_text_in_image") and edited_path != sample.image_path
                )
                logger.info(
                    "Vision generative_edit done sample_id=%s elapsed=%.2fs rendered=%s",
                    sample.sample_id,
                    time.perf_counter() - step_started,
                    image_already_rendered,
                )
            except Exception as e:
                if not self.config.get("mock_mode"):
                    raise RuntimeError(f"Image execution failed for {sample.sample_id}") from e
                logger.warning("Mock image execution failed: %s", e)
        if image_already_rendered:
            final_path = self._output_path(sample, "output.png")
            Path(final_path).parent.mkdir(parents=True, exist_ok=True)
            if edited_path != final_path:
                import shutil
                shutil.copy(edited_path, final_path)
            plan.output_image_path = final_path
        elif (
            self.inpaint
            and self.config.get("mock_mode")
            and plan.visual_plan.get("edit_strategy") == "text_replace"
            and (caption or "").strip()
        ):
            final_path = self._output_path(sample, "output.png")
            fallback_path = self.inpaint.render_local_text_edit(
                sample.image_path,
                caption,
                edit_plan,
                final_path,
            )
            if fallback_path:
                plan.output_image_path = fallback_path
            else:
                logger.warning(
                    "Vision text fallback failed sample_id=%s strategy=%s",
                    sample.sample_id,
                    plan.visual_plan.get("edit_strategy"),
                )
        else:
            logger.warning(
                "Vision edit did not return a rendered image sample_id=%s strategy=%s",
                sample.sample_id,
                plan.visual_plan.get("edit_strategy"),
            )
        return plan

    def _is_image_only_case(self, plan: TranscreationPlan) -> bool:
        return not bool((plan.source_caption or plan.ocr_text or "").strip())

    def _needs_visual_edit_without_text(self, plan: TranscreationPlan) -> bool:
        visual_plan = plan.visual_plan or {}
        if visual_plan.get("requires_entity_replacement") is True:
            return True
        if visual_plan.get("visual_cultural_adaptation_needed") is True:
            return True
        return False

    def _should_use_text_replacement(self, plan: TranscreationPlan) -> bool:
        visual_plan = plan.visual_plan or {}
        route_decision = plan.route_decision or {}
        if not (plan.selected_caption or "").strip():
            return False
        if visual_plan.get("visual_adaptation_level") == "entity_replace":
            return False
        if visual_plan.get("visual_adaptation_level") == "local_edit":
            return False
        if visual_plan.get("visual_cultural_adaptation_needed") is True:
            return False
        if visual_plan.get("text_change_requires_visual_change") is True:
            return False
        if visual_plan.get("requires_entity_replacement") is True:
            return False
        if route_decision.get("preferred_vision_route") == "generative_edit":
            return False
        if visual_plan.get("edit_strategy") == "generative_edit":
            return False
        if plan.pipeline_path == "direct":
            return True
        if route_decision.get("can_keep_same_image") is True and route_decision.get("preferred_vision_route") == "text_replace":
            return True
        if visual_plan.get("minimal_adaptation_sufficient") is True:
            return True
        if visual_plan.get("adaptation_tier") in {
            "understandable_as_is",
            "needs_explanation_or_rephrasing",
        }:
            return True
        if visual_plan.get("comprehension_gap") == "low":
            return True
        if visual_plan.get("comprehension_gap") == "medium":
            return True
        normalized_caption = "".join((plan.selected_caption or "").split())
        normalized_source = "".join((plan.source_caption or plan.ocr_text or "").split())
        if visual_plan.get("replace_original_text") is True:
            return True
        if normalized_source and len(normalized_source) <= 12 and len(normalized_caption) <= 24:
            return True
        if all((s or "").lower() in {"preserve", "generalize", "omit"} for s in (plan.adaptation_strategy or [])):
            return True
        return False

    def _visual_adaptation_level(self, plan: TranscreationPlan) -> str:
        visual_plan = plan.visual_plan or {}
        route_decision = plan.route_decision or {}
        if visual_plan.get("requires_entity_replacement") is True:
            return "entity_replace"
        if visual_plan.get("visual_cultural_adaptation_needed") is True:
            return "local_edit"
        if visual_plan.get("text_change_requires_visual_change") is True:
            return "local_edit"
        if route_decision.get("preferred_vision_route") == "generative_edit" and route_decision.get("can_keep_same_image") is False:
            return "local_edit"
        return "text_only"
