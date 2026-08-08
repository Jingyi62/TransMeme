"""Tests for current vision editing behavior."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.vision.inpaint_engine import InpaintEngine
from core.utils.ocr import _parse_region_json
from core.utils.ocr import extract_text_regions


class DummyConfig:
    api_key = "test-key"
    image_edit_model = "qwen-image-2.0"
    vlm_api_key = "test-key"
    vlm_model = "qwen3-vl-plus"
    mock_mode = False


def test_ocr_regions_exclude_watermark_and_creator_credit():
    parsed = _parse_region_json(
        '{"regions": ['
        '{"text":"MAIN CAPTION","position":"top-center","size":"wide","role":"meme_text"},'
        '{"text":"imgflip.com","position":"bottom-left","size":"small","role":"watermark"},'
        '{"text":"AUTHOR123","position":"bottom-right","size":"small","role":"creator_credit"}'
        ']}'
    )
    assert parsed == [
        {"text": "MAIN CAPTION", "position": "top-center", "size": "wide"}
    ]


def test_ocr_regions_reject_malformed_response():
    import pytest

    with pytest.raises(ValueError, match="valid regions JSON"):
        _parse_region_json("not json")


def test_ocr_regions_retry_then_fail_in_real_mode(tmp_path):
    import pytest
    from PIL import Image

    image = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), "white").save(image)

    class InvalidVLM:
        api_key = "configured"

        def __init__(self):
            self.calls = 0

        def generate(self, prompt, images=None, temperature=0):
            self.calls += 1
            return '{"regions":[{"text":"caption","position":"somewhere"}]}', {}

    client = InvalidVLM()
    with pytest.raises(RuntimeError, match="invalid structured data"):
        extract_text_regions(str(image), client)
    assert client.calls == 2


def test_inpaint_edit_plan_uses_region_structured_prompt(tmp_path):
    from PIL import Image

    image_path = tmp_path / "sample.png"
    Image.new("RGB", (200, 160), (255, 255, 255)).save(image_path)

    engine = InpaintEngine(config=DummyConfig())
    plan = engine.generate_edit_plan(
        str(image_path),
        "Isolate Him\nIsolate Him",
        {
            "replace_original_text": True,
            "layout_notes": "top",
            "text_regions": [
                {"text": "孤立他", "position": "middle-left", "size": "small"},
                {"text": "孤立他", "position": "middle-right", "size": "small"},
            ],
        },
    )

    assert plan["model"] == "qwen-image-2.0"
    assert plan["function"] == "description_edit"
    assert plan["similarity"] == 0.95
    assert len(plan["localized_regions"]) == 2
    assert "region 1 containing '孤立他' should become 'Isolate Him'" in plan["edit_prompt"]
    assert "Region 2 should render exactly: 'Isolate Him'." in plan["edit_prompt"]
    assert "Approximate text region: middle-left, small." in plan["edit_prompt"]
    assert "mask_image_path" not in plan


def test_inpaint_visual_only_plan_does_not_force_empty_caption(tmp_path):
    from PIL import Image

    image_path = tmp_path / "sample.png"
    Image.new("RGB", (200, 160), (255, 255, 255)).save(image_path)

    engine = InpaintEngine(config=DummyConfig())
    plan = engine.generate_edit_plan(
        str(image_path),
        "",
        {
            "replace_original_text": False,
            "visual_edit_instruction": "adapt the culturally specific object for the target audience",
        },
    )

    assert "Render the final caption as ''" not in plan["edit_prompt"]
    assert "Do not add any new caption text unless the visual edit explicitly requires it." in plan["edit_prompt"]


def test_local_text_fallback_uses_multiple_region_boxes(tmp_path):
    from PIL import Image

    image_path = tmp_path / "sample.png"
    Image.new("RGB", (300, 200), (255, 255, 255)).save(image_path)

    engine = InpaintEngine(config=DummyConfig())
    output_path = tmp_path / "output.png"
    rendered = engine.render_local_text_edit(
        str(image_path),
        "One\nTwo",
        {
            "localized_regions": [
                {"text": "甲", "position": "top-left", "size": "small"},
                {"text": "乙", "position": "top-right", "size": "small"},
            ]
        },
        str(output_path),
    )

    assert rendered == str(output_path)
    assert output_path.exists()


def test_download_image_rejects_non_image_without_replacing_destination(monkeypatch, tmp_path):
    from PIL import Image

    output = tmp_path / "output.png"
    Image.new("RGB", (8, 8), "red").save(output)
    original = output.read_bytes()

    class Response:
        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield b"not an image"

        def close(self):
            return None

    monkeypatch.setattr("requests.get", lambda *args, **kwargs: Response())
    engine = InpaintEngine(config=DummyConfig())

    import pytest

    with pytest.raises(Exception):
        engine._download_image("https://example.invalid/output", str(output))
    assert output.read_bytes() == original


def test_download_image_normalizes_jpeg_response_to_real_png(monkeypatch, tmp_path):
    import io
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(buffer, format="JPEG")
    jpeg_bytes = buffer.getvalue()

    class Response:
        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield jpeg_bytes

        def close(self):
            return None

    monkeypatch.setattr("requests.get", lambda *args, **kwargs: Response())
    output = tmp_path / "output.png"
    InpaintEngine(config=DummyConfig())._download_image(
        "https://example.invalid/output", str(output)
    )

    with Image.open(output) as rendered:
        assert rendered.format == "PNG"
