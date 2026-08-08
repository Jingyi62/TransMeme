"""Tests for controller (orchestrator, revision policy)."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.schema.transcreation_plan import TranscreationPlan
from core.schema.critic_feedback import CriticFeedback
from core.schema.meme_sample import MemeSample
from core.controller.revision_policy import RevisionPolicy
from core.controller.orchestrator import Orchestrator
from core.agents.router_agent import RouterAgent


def mock_router():
    """Return the explicit rule-based router reserved for offline tests."""
    return RouterAgent(config=SimpleNamespace(mock_mode=True))


def temporary_jpeg() -> str:
    """Create a real temporary image for input-validation-aware tests."""
    import tempfile
    from PIL import Image

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
        path = handle.name
    Image.new("RGB", (24, 24), "white").save(path, format="JPEG")
    return path


def test_source_image_is_refreshed_when_sample_id_is_reused(tmp_path):
    from PIL import Image

    source = tmp_path / "source.png"
    output_dir = tmp_path / "outputs"
    Image.new("RGB", (8, 8), "white").save(source)
    sample = MemeSample.from_image(str(source), "zh", "en", sample_id="same")
    orch = Orchestrator(config={"output_dir": str(output_dir)})
    orch._save_original_image(sample)

    Image.new("RGB", (8, 8), "black").save(source)
    orch._save_original_image(sample)

    with Image.open(output_dir / "same" / "original.png") as stored:
        assert stored.convert("RGB").getpixel((0, 0)) == (0, 0, 0)


class MockIntention:
    def run(self, plan, path):
        plan.source_summary = "mock"
        plan.core_intent = "humor"
        plan.humor_mechanism = "sarcasm"
        return plan


class MockMapper:
    def run(self, plan):
        plan.culture_specific_elements = ["a"]
        plan.target_equivalents = ["b"]
        plan.adaptation_strategy = ["replace"]
        return plan


class MockCoupling:
    def run(self, plan, path):
        plan.visual_plan = dict(
            plan.visual_plan or {},
            text_visual_coupling="low",
            visual_dependency_notes="",
            text_change_requires_visual_change=False,
        )
        return plan


class MockRewriter:
    def run(self, plan):
        plan.caption_candidates = [
            {"text": "C1", "source": "rewriter"},
            {"text": "C2", "source": "rewriter"},
        ]
        return plan

    def rewrite_with_feedback(self, plan, feedback):
        return [{"text": "Revised", "source": "rewriter"}]


class MockCritic:
    def run(self, plan):
        plan.critic_feedback = {
            "overall_score": 4,
            "should_revise": False,
            "best_index": 0,
        }
        plan.selected_caption = "C1"
        plan.selected_caption_index = 0
        return plan


class MockRevisionLLM:
    def generate(self, prompt, images=None, temperature=0.1, **kwargs):
        return '{"action":"revise_mapping","reason":"critic indicates planning mismatch"}', {}


class MockCoordinatorLLM:
    def __init__(self, response=None):
        self.response = response or (
            '{"text_route":"full","transcreation_mode":"cultural_map",'
            '"preferred_vision_route":"generative_edit","review_required":true,'
            '"can_keep_same_image":false,"reason_codes":["cultural_dependency"],'
            '"confidence":0.91}'
        )
        self.prompt = ""

    def generate(self, prompt, images=None, temperature=0.1, **kwargs):
        self.prompt = prompt
        return self.response, {}


class RaisingRewriter:
    def run(self, plan):
        raise AssertionError("Rewriter should not run for image-only workflow")


class RaisingCritic:
    def run(self, plan):
        raise AssertionError("Critic should not run for image-only workflow")


def test_revision_policy_accept():
    policy = RevisionPolicy(config=SimpleNamespace(mock_mode=True))
    plan = TranscreationPlan()
    feedback = CriticFeedback(overall_score=4, should_revise=False)
    d = policy.decide(plan, feedback)
    assert d["action"] == "accept"


def test_revision_policy_prefers_llm_decision_when_available():
    policy = RevisionPolicy(llm_client=MockRevisionLLM())
    plan = TranscreationPlan(
        source_caption="Hello",
        selected_caption="Hi there",
        route_decision={"text_route": "full"},
        visual_plan={"text_adaptation_level": "minimal_rephrase"},
    )
    feedback = CriticFeedback(overall_score=4, should_revise=False, revision_target="caption")
    d = policy.decide(plan, feedback)
    assert d["action"] == "revise_mapping"
    assert "planning mismatch" in d["reason"]


def test_real_revision_policy_requires_qwen3_max_instead_of_rule_fallback():
    import pytest

    policy = RevisionPolicy(config=SimpleNamespace(mock_mode=False))
    with pytest.raises(RuntimeError, match="required outside explicit mock mode"):
        policy.decide(
            TranscreationPlan(),
            CriticFeedback(overall_score=4, should_revise=False),
        )


def test_revision_policy_reject():
    policy = RevisionPolicy(config=SimpleNamespace(mock_mode=True))
    plan = TranscreationPlan()
    feedback = CriticFeedback(overall_score=2, should_revise=True, revision_target="caption")
    d = policy.decide(plan, feedback)
    assert d["action"] == "revise_caption"


def test_real_coordinator_uses_qwen3_max_structured_route():
    from types import SimpleNamespace

    client = MockCoordinatorLLM()
    router = RouterAgent(
        config=SimpleNamespace(mock_mode=False),
        llm_client=client,
    )
    plan = TranscreationPlan(
        source_caption="culture-bound punchline",
        core_intent="satire",
        humor_mechanism="sarcasm",
        literal_traps=["do not translate literally"],
        visual_plan={"text_visual_coupling": "high"},
    )
    decision = router.decide_pre_mapping(plan, plan.source_caption)
    assert decision["text_route"] == "full"
    assert decision["transcreation_mode"] == "cultural_map"
    assert decision["coordinator_backend"] == "qwen3-max"
    assert "literal" in client.prompt.lower()
    assert "image-text coupling" in client.prompt


def test_real_coordinator_does_not_silently_fallback_on_invalid_output():
    import pytest

    router = RouterAgent(
        config=SimpleNamespace(mock_mode=False),
        llm_client=MockCoordinatorLLM("not json"),
    )
    with pytest.raises(RuntimeError, match="Coordinator routing failed"):
        router.decide_pre_mapping(TranscreationPlan(), "text")


def test_real_coordinator_is_required_outside_explicit_mock_mode():
    import pytest

    router = RouterAgent(config=SimpleNamespace(mock_mode=False))
    with pytest.raises(RuntimeError, match="Coordinator is required"):
        router.decide_pre_mapping(TranscreationPlan(), "text")


def test_multi_segment_workflow_keeps_exactly_three_complete_candidates():
    class ThreeCandidateRewriter:
        def run(self, plan):
            plan.caption_candidates = [
                {"text": f"{plan.source_caption}-A", "confidence": 0.7},
                {"text": f"{plan.source_caption}-B", "confidence": 0.6},
                {"text": f"{plan.source_caption}-C", "confidence": 0.5},
            ]
            return plan

    class WholeMemeCritic:
        def run(self, plan):
            assert len(plan.caption_candidates) == 3
            assert all(candidate["text"].count("\n") == 1 for candidate in plan.caption_candidates)
            plan.selected_caption_index = 1
            plan.selected_caption = plan.caption_candidates[1]["text"]
            plan.critic_feedback = {
                "overall_score": 4.5,
                "should_revise": False,
                "revision_target": "none",
            }
            return plan

    orch = Orchestrator(
        humor_rewriter=ThreeCandidateRewriter(),
        critic_agent=WholeMemeCritic(),
            revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
    )
    plan = TranscreationPlan(
        sample_id="multi",
        source_culture="en",
        target_culture="zh",
        source_caption="top\nbottom",
        text_regions=[
            {"text": "top", "position": "top-center", "size": "wide"},
            {"text": "bottom", "position": "bottom-center", "size": "wide"},
        ],
    )
    result = orch._run_multi_segment_selection(
        plan, plan.source_caption, mode="full", disable_critic_loop=False
    )
    assert len(result.caption_candidates) == 3
    assert result.caption_candidates[0]["text"] == "top-A\nbottom-A"
    assert result.selected_caption == "top-B\nbottom-B"
    assert result.selected_caption_index == 1


def test_orchestrator_mock():
    import tempfile
    from PIL import Image

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        img_path = f.name
    Image.new("RGB", (24, 24), "white").save(img_path, format="JPEG")

    sample = MemeSample.from_image(img_path, "en", "zh", source_caption="Hi")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=MockMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": True},
    )
    plan = orch.run(sample)
    assert plan.selected_caption
    assert plan.sample_id
    grouped = plan.to_dict()["agent_views"]
    assert "understanding_agent" in grouped
    assert "coordinator_agent" in grouped
    assert "cultural_adaptation_agent" in grouped
    assert "rewriting_agent" in grouped
    assert "critic_agent" in grouped


def test_orchestrator_image_only_keeps_original_when_no_visual_change_needed():
    class NoTextIntention(MockIntention):
        def run(self, plan, path):
            plan = super().run(plan, path)
            plan.source_summary = "A culturally neutral image with no text."
            return plan

    class NeutralMapper(MockMapper):
        def run(self, plan):
            plan.visual_plan = dict(
                plan.visual_plan or {},
                visual_cultural_adaptation_needed=False,
                requires_entity_replacement=False,
            )
            return plan

    import tempfile
    from PIL import Image

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        img_path = f.name
    Image.new("RGB", (24, 24), "white").save(img_path, format="JPEG")

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption=None)
    orch = Orchestrator(
        intention_analyzer=NoTextIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=NeutralMapper(),
        humor_rewriter=RaisingRewriter(),
        critic_agent=RaisingCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        ocr_fn=lambda p: "",
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.pipeline_path == "full"
    assert plan.transcreation_mode == "visual_only"
    assert plan.route_decision["text_route"] == "skip_text"
    assert plan.route_decision["preferred_vision_route"] == "preserve_original"
    assert plan.visual_plan["edit_strategy"] == "preserve_original"
    assert plan.output_image_path.endswith("output.png")
    with Image.open(plan.output_image_path) as output:
        assert output.format == "PNG"
        assert output.size == (24, 24)


def test_orchestrator_image_only_uses_inpaint_when_visual_change_needed():
    class NoTextIntention(MockIntention):
        def run(self, plan, path):
            plan = super().run(plan, path)
            plan.source_summary = "A culture-specific image with no text."
            return plan

    class VisualMapper(MockMapper):
        def run(self, plan):
            plan.visual_plan = dict(
                plan.visual_plan or {},
                visual_cultural_adaptation_needed=True,
                requires_entity_replacement=False,
                visual_edit_instruction="adapt the image for the target culture",
            )
            return plan

    class FakeInpaint:
        def __init__(self):
            self.captions = []

        def generate_edit_plan(self, image_path, caption, visual_plan):
            self.captions.append(caption)
            assert caption == ""
            assert visual_plan["edit_strategy"] == "generative_edit"
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"generated")
            return output_path

    img_path = temporary_jpeg()

    inpaint = FakeInpaint()
    sample = MemeSample.from_image(img_path, "zh", "en", source_caption=None)
    orch = Orchestrator(
        intention_analyzer=NoTextIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=VisualMapper(),
        humor_rewriter=RaisingRewriter(),
        critic_agent=RaisingCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        ocr_fn=lambda p: "",
        inpaint_engine=inpaint,
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.pipeline_path == "full"
    assert plan.transcreation_mode == "visual_only"
    assert plan.route_decision["text_route"] == "skip_text"
    assert plan.route_decision["preferred_vision_route"] == "generative_edit"
    assert plan.visual_plan["visual_adaptation_level"] == "local_edit"
    assert plan.visual_plan["edit_strategy"] == "generative_edit"
    assert plan.output_image_path.endswith("output.png")
    assert inpaint.captions == [""]


def test_orchestrator_short_direct_sets_replace_text_visual_plan():
    class ShortTranslator:
        def generate_candidates(self, text, source_culture, target_culture, num_candidates=3):
            return [
                {"text": "Huh?", "trade_off": "literal", "source": "direct_translator", "confidence": 1.0},
                {"text": "What?", "trade_off": "natural", "source": "direct_translator", "confidence": 0.8},
            ]

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="啊？")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=MockMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        direct_translator=ShortTranslator(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": True},
    )
    plan = orch.run(sample)
    assert plan.pipeline_path == "direct"
    assert plan.transcreation_mode == "literal"
    assert plan.route_decision["text_route"] == "direct"
    assert len(plan.caption_candidates) == 2
    assert plan.selected_caption == "C1"
    assert plan.visual_plan["text_adaptation_level"] == "literal"
    assert plan.visual_plan["visual_adaptation_level"] == "text_only"
    assert plan.visual_plan["replace_original_text"] is True


def test_orchestrator_skips_layout_when_image_edit_renders_text():
    class EntityMapper(MockMapper):
        def run(self, plan):
            plan = super().run(plan)
            plan.visual_plan = {"requires_entity_replacement": True}
            return plan

    class RenderedInpaint:
        def generate_edit_plan(self, image_path, caption, visual_plan):
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"edited-image")
            return output_path

    img_path = temporary_jpeg()

    out_dir = str(Path(img_path).parent / "out")
    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="需要替换主体")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=EntityMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        inpaint_engine=RenderedInpaint(),
        config={"output_dir": out_dir, "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.output_image_path.endswith("output.png")
    assert Path(plan.output_image_path).exists()


def test_orchestrator_prefers_text_replacement_when_no_entity_replacement():
    class FakeInpaint:
        def generate_edit_plan(self, image_path, caption, visual_plan):
            assert visual_plan["edit_strategy"] == "text_replace"
            assert visual_plan["replace_original_text"] is True
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"inpainted")
            return output_path

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="啊？")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=MockMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        direct_translator=None,
        inpaint_engine=FakeInpaint(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.visual_plan["visual_adaptation_level"] == "text_only"
    assert plan.visual_plan["edit_strategy"] == "text_replace"


def test_orchestrator_uses_generative_edit_when_entity_replacement_needed():
    class EntityMapper(MockMapper):
        def run(self, plan):
            plan = super().run(plan)
            plan.visual_plan = {"requires_entity_replacement": True}
            return plan

    class FakeInpaint:
        def generate_edit_plan(self, image_path, caption, visual_plan):
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"generated")
            return output_path

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="长一点的文案")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=EntityMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        inpaint_engine=FakeInpaint(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.visual_plan["visual_adaptation_level"] == "entity_replace"
    assert plan.visual_plan["edit_strategy"] == "generative_edit"


def test_orchestrator_prefers_text_replace_for_rephrasing_tier():
    class RephrasingMapper(MockMapper):
        def run(self, plan):
            plan = super().run(plan)
            plan.visual_plan = {
                "comprehension_gap": "medium",
                "adaptation_tier": "needs_explanation_or_rephrasing",
                "minimal_adaptation_sufficient": True,
                "text_adaptation_level": "minimal_rephrase",
                "requires_entity_replacement": False,
            }
            return plan

    class FakeInpaint:
        def generate_edit_plan(self, image_path, caption, visual_plan):
            assert visual_plan["edit_strategy"] == "text_replace"
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"inpainted")
            return output_path

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="中 中 中")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=RephrasingMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        inpaint_engine=FakeInpaint(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.visual_plan["text_adaptation_level"] == "minimal_rephrase"
    assert plan.visual_plan["visual_adaptation_level"] == "text_only"
    assert plan.visual_plan["edit_strategy"] == "text_replace"


def test_orchestrator_high_coupling_disables_text_only_replacement():
    class HighCoupling:
        def run(self, plan, path):
            plan.visual_plan = dict(
                plan.visual_plan or {},
                text_visual_coupling="high",
                text_change_requires_visual_change=True,
            )
            return plan

    class FakeInpaint:
        def generate_edit_plan(self, image_path, caption, visual_plan):
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"generated")
            return output_path

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="图文强绑定")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=HighCoupling(),
        cultural_mapper=MockMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        direct_translator=None,
        inpaint_engine=FakeInpaint(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.visual_plan["visual_adaptation_level"] == "local_edit"
    assert plan.visual_plan["edit_strategy"] == "generative_edit"


def test_orchestrator_high_coupling_blocks_direct_path_even_for_short_text():
    class HighCoupling:
        def run(self, plan, path):
            plan.visual_plan = dict(
                plan.visual_plan or {},
                text_visual_coupling="high",
                text_change_requires_visual_change=False,
            )
            return plan

    class ShortTranslator:
        def generate_candidates(self, text, source_culture, target_culture, num_candidates=3):
            raise AssertionError("DirectTranslator should be skipped when coupling is high")

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="啊？")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=HighCoupling(),
        cultural_mapper=MockMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        ocr_fn=lambda p: "",
        direct_translator=ShortTranslator(),
        router_agent=mock_router(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": True},
    )
    plan = orch.run(sample)
    assert plan.pipeline_path == "full"
    assert plan.route_decision["review_required"] is True
    assert "high_coupling_review" in plan.route_decision["reason_codes"]


def test_orchestrator_high_coupling_and_cultural_substitution_require_generative_edit():
    class HighCoupling:
        def run(self, plan, path):
            plan.visual_plan = dict(
                plan.visual_plan or {},
                text_visual_coupling="high",
                text_change_requires_visual_change=False,
            )
            return plan

    class SubstitutionMapper(MockMapper):
        def run(self, plan):
            plan = super().run(plan)
            plan.visual_plan = dict(
                plan.visual_plan or {},
                adaptation_tier="needs_cultural_substitution",
                minimal_adaptation_sufficient=False,
                text_adaptation_level="cultural_map",
                requires_entity_replacement=False,
                visual_cultural_adaptation_needed=False,
            )
            return plan

    class FakeInpaint:
        def generate_edit_plan(self, image_path, caption, visual_plan):
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"generated")
            return output_path

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="图文强绑定")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=HighCoupling(),
        cultural_mapper=SubstitutionMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        ocr_fn=lambda p: "",
        inpaint_engine=FakeInpaint(),
        router_agent=mock_router(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.visual_plan["visual_adaptation_level"] == "local_edit"
    assert plan.visual_plan["edit_strategy"] == "generative_edit"
    assert plan.route_decision["review_outcome"] == "high_coupling_not_preservable"


def test_orchestrator_high_coupling_preservable_allows_text_replace_after_review():
    class HighCoupling:
        def run(self, plan, path):
            plan.visual_plan = dict(
                plan.visual_plan or {},
                text_visual_coupling="high",
                text_change_requires_visual_change=False,
            )
            return plan

    class PreserveMapper(MockMapper):
        def run(self, plan):
            plan = super().run(plan)
            plan.adaptation_strategy = ["preserve"]
            plan.visual_plan = dict(
                plan.visual_plan or {},
                adaptation_tier="understandable_as_is",
                minimal_adaptation_sufficient=True,
                text_adaptation_level="literal",
                requires_entity_replacement=False,
                visual_cultural_adaptation_needed=False,
            )
            return plan

    class FakeInpaint:
        def generate_edit_plan(self, image_path, caption, visual_plan):
            assert visual_plan["edit_strategy"] == "text_replace"
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"inpainted")
            return output_path

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="熊猫")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=HighCoupling(),
        cultural_mapper=PreserveMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        ocr_fn=lambda p: "",
        inpaint_engine=FakeInpaint(),
        router_agent=mock_router(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.pipeline_path == "full"
    assert plan.route_decision["review_outcome"] == "high_coupling_preservable"
    assert plan.visual_plan["visual_adaptation_level"] == "text_only"
    assert plan.visual_plan["edit_strategy"] == "text_replace"


def test_orchestrator_visual_cultural_gap_disables_text_only_replacement():
    class VisualCultureMapper(MockMapper):
        def run(self, plan):
            plan = super().run(plan)
            plan.visual_plan = dict(
                plan.visual_plan or {},
                text_adaptation_level="minimal_rephrase",
                visual_cultural_gap="high",
                visual_cultural_adaptation_needed=True,
                requires_entity_replacement=False,
            )
            return plan

    class FakeInpaint:
        def generate_edit_plan(self, image_path, caption, visual_plan):
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"generated")
            return output_path

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="本土视觉符号")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=VisualCultureMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        inpaint_engine=FakeInpaint(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.visual_plan["visual_adaptation_level"] == "local_edit"
    assert plan.visual_plan["edit_strategy"] == "generative_edit"


def test_orchestrator_escalates_direct_text_branch_when_literal_trap_matches_source():
    class TrapIntention(MockIntention):
        def run(self, plan, path):
            plan = super().run(plan, path)
            plan.literal_traps = ["中 中 中"]
            return plan

    class TrackingMapper(MockMapper):
        def run(self, plan):
            plan = super().run(plan)
            plan.visual_plan = dict(plan.visual_plan or {}, text_adaptation_level="minimal_rephrase")
            return plan

    class FakeInpaint:
        def generate_edit_plan(self, image_path, caption, visual_plan):
            return {"rendered_text_in_image": True}

        def apply_edit(self, image_path, edit_plan, output_path):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"inpainted")
            return output_path

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="中 中 中")
    orch = Orchestrator(
        intention_analyzer=TrapIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=TrackingMapper(),
        humor_rewriter=MockRewriter(),
        critic_agent=MockCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        direct_translator=object(),
        inpaint_engine=FakeInpaint(),
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": False},
    )
    plan = orch.run(sample)
    assert plan.pipeline_path == "full"
    assert plan.transcreation_mode == "minimal_rephrase"
    assert plan.visual_plan["text_adaptation_level"] == "minimal_rephrase"
    assert plan.visual_plan["visual_adaptation_level"] == "text_only"
    assert plan.visual_plan["edit_strategy"] == "text_replace"


def test_orchestrator_disables_replace_original_text_when_caption_empty():
    class EmptyCritic:
        def run(self, plan):
            plan.critic_feedback = {"overall_score": 4, "should_revise": False, "best_index": 0}
            plan.selected_caption = ""
            plan.selected_caption_index = 0
            return plan

    class EmptyRewriter:
        def run(self, plan):
            plan.caption_candidates = [{"text": "", "source": "rewriter"}]
            return plan

    img_path = temporary_jpeg()

    sample = MemeSample.from_image(img_path, "zh", "en", source_caption="啊？")
    orch = Orchestrator(
        intention_analyzer=MockIntention(),
        coupling_analyzer=MockCoupling(),
        cultural_mapper=MockMapper(),
        humor_rewriter=EmptyRewriter(),
        critic_agent=EmptyCritic(),
        revision_policy=RevisionPolicy(config=SimpleNamespace(mock_mode=True)),
        router_agent=mock_router(),
        ocr_fn=lambda p: "",
        config={"output_dir": str(Path(img_path).parent / "out"), "skip_vision": True},
    )
    plan = orch.run(sample)
    assert plan.visual_plan.get("replace_original_text") is not True
