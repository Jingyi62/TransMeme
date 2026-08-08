"""Method-contract tests for the three baseline workflows."""

from types import SimpleNamespace
import hashlib

from core.schema.meme_sample import MemeSample
from core.utils.config import Config
from core.schema.transcreation_plan import TranscreationPlan
from scripts import run_baseline_method as baselines


def test_release_model_defaults_match_documented_workflows(monkeypatch):
    for name in ("BASELINE_B1_MODEL", "BASELINE_B2_MODEL", "IMAGE_EDIT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    config = Config()
    assert config.baseline_b1_model == "qwen-image-2.0"
    assert config.baseline_b2_model == "qwen3-vl-plus"
    assert config.image_edit_model == "qwen-image-2.0"


def test_b1_is_one_direct_image_model_call(tmp_path):
    from PIL import Image

    image = tmp_path / "source.png"
    Image.new("RGB", (8, 8), "white").save(image)
    sample = MemeSample.from_image(str(image), "zh", "en", sample_id="b1")
    config = SimpleNamespace(baseline_b1_model="qwen-image-2.0")

    plan = baselines.build_b1_image_plan(sample, config)

    assert plan.pipeline_path == "b1_direct_one_shot"
    source_hash = hashlib.sha256(image.read_bytes()).hexdigest()
    assert plan.runtime_models == {
        "baseline": "B1",
        "transcreator": "qwen-image-2.0",
        "model_calls_planned": 1,
        "model_calls_completed": 0,
        "method_label": "B1",
        "source_image_sha256": source_hash,
        "execution_mode": "provider",
        "mock_stages_completed": 0,
    }
    assert "downstream" not in baselines.build_b1_prompt("zh", "en").lower()


def test_b2_is_vlm_plan_then_image_execution(monkeypatch, tmp_path):
    from PIL import Image

    image = tmp_path / "source.png"
    Image.new("RGB", (8, 8), "white").save(image)
    sample = MemeSample.from_image(str(image), "zh", "en", sample_id="b2")

    class FakeVLM:
        def __init__(self, api_key, model, allow_mock):
            assert model == "qwen3-vl-plus"

        def generate(self, prompt, images, temperature):
            return (
                "Core intent: encouragement\n"
                "Humor mechanism: reaction\n"
                "Adaptation decision: minimal_rephrase\n"
                "Visual change needed: none\n"
                "Preserve elements:\n- subject\n"
                "Change elements:\n- text\n"
                "Final target text: You got this!\n"
                "Edit brief:\n- replace the text",
                {},
            )

    monkeypatch.setattr(baselines, "VisionLLMClient", FakeVLM)
    config = SimpleNamespace(
        api_key="key",
        vlm_api_key="key",
        mock_mode=False,
        baseline_b2_model="qwen3-vl-plus",
        image_edit_model="qwen-image-2.0",
    )

    plan = baselines.build_b2_image_plan(sample, config)

    assert plan.selected_caption == "You got this!"
    source_hash = hashlib.sha256(image.read_bytes()).hexdigest()
    assert plan.runtime_models == {
        "baseline": "B2",
        "planner": "qwen3-vl-plus",
        "execution_layer": "qwen-image-2.0",
        "model_calls_planned": 2,
        "model_calls_completed": 1,
        "method_label": "B2",
        "source_image_sha256": source_hash,
        "execution_mode": "provider",
        "mock_stages_completed": 0,
    }


def test_b2_caption_cleaning_does_not_rewrite_valid_content():
    assert baselines._clean_caption('"Fine (not really) — classic"') == (
        "Fine (not really) — classic"
    )
    assert baselines._clean_caption("Wait - what?") == "Wait - what?"


def test_b2_execution_prompt_does_not_prefer_nonliteral_adaptation():
    plan = TranscreationPlan(
        source_culture="zh",
        target_culture="en",
        transcreation_mode="literal",
        selected_caption="Hello",
    )
    prompt = baselines.build_b2_prompt("zh", "en", plan)
    assert "literal carry-over" not in prompt
    assert "neither preferred nor disfavored" in prompt


def test_b3_plan_records_reference_hash_not_local_reference_path(tmp_path):
    from PIL import Image

    source = tmp_path / "source.png"
    reference = tmp_path / "reference.jpg"
    output = tmp_path / "outputs"
    Image.new("RGB", (8, 8), "white").save(source)
    Image.new("RGB", (8, 8), "black").save(reference, format="JPEG")
    sample = MemeSample.from_image(str(source), "zh", "en", sample_id="b3")

    plan = baselines.run_b3_reference(sample, SimpleNamespace(), output, str(reference))

    assert plan.runtime_models["reference_output_sha256"] == hashlib.sha256(
        reference.read_bytes()
    ).hexdigest()
    assert "reference_output" not in plan.runtime_models


def test_baseline_output_validation_requires_png_inside_sample_directory(tmp_path):
    from PIL import Image
    import pytest

    output_dir = tmp_path / "outputs"
    sample_dir = output_dir / "sample"
    sample_dir.mkdir(parents=True)
    wrong_format = sample_dir / "output.png"
    Image.new("RGB", (8, 8), "white").save(wrong_format, format="JPEG")
    plan = TranscreationPlan(sample_id="sample", output_image_path=str(wrong_format))

    with pytest.raises(RuntimeError, match="not encoded as PNG"):
        baselines.validate_output_png(plan, output_dir)

    escaped = tmp_path / "outside.png"
    Image.new("RGB", (8, 8), "white").save(escaped)
    plan.output_image_path = str(escaped)
    with pytest.raises(RuntimeError, match="escaped"):
        baselines.validate_output_png(plan, output_dir)
