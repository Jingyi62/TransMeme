"""Tests for schema (plan, feedback save/load)."""

import json
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.schema.transcreation_plan import TranscreationPlan
from core.schema.critic_feedback import CriticFeedback
from core.schema.meme_sample import MemeSample


def test_plan_save_load():
    plan = TranscreationPlan(
        sample_id="test1",
        source_culture="en",
        target_culture="zh",
        source_summary="A meme",
        caption_candidates=[{"text": "Hi", "confidence": 0.8}],
    )
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "plan.json"
        plan.save_json(p)
        loaded = TranscreationPlan.load_json(p)
    assert loaded.sample_id == plan.sample_id
    assert len(loaded.caption_candidates) == 1
    assert loaded.caption_candidates[0]["text"] == "Hi"


def test_feedback_save_load():
    fb = CriticFeedback(
        intent_score=4,
        humor_score=3,
        overall_score=3.5,
        should_revise=True,
        revision_target="caption",
    )
    d = fb.to_dict()
    loaded = CriticFeedback.from_dict(d)
    assert loaded.intent_score == 4
    assert loaded.should_revise is True
    assert loaded.revision_target == "caption"


def test_meme_sample_from_image(tmp_path):
    from PIL import Image

    image_path = tmp_path / "test.jpg"
    Image.new("RGB", (8, 8), "white").save(image_path)
    sample = MemeSample.from_image(
        str(image_path),
        "en",
        "zh",
        source_caption="Hello",
    )
    assert sample.source_culture == "en"
    assert sample.source_caption == "Hello"
    updated = sample.with_ocr_text("OCR result")
    assert updated.ocr_text == "OCR result"


def test_meme_sample_rejects_missing_image(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError, match="Input image does not exist"):
        MemeSample.from_image(str(tmp_path / "missing.png"), "en", "zh")


def test_meme_sample_rejects_non_image_file(tmp_path):
    import pytest

    path = tmp_path / "not-an-image.png"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="not a readable image"):
        MemeSample.from_image(str(path), "en", "zh")


def test_meme_sample_rejects_path_traversal_sample_id(tmp_path):
    import pytest
    from PIL import Image

    image_path = tmp_path / "test.png"
    Image.new("RGB", (8, 8), "white").save(image_path)
    with pytest.raises(ValueError, match="sample_id"):
        MemeSample.from_image(str(image_path), "en", "zh", sample_id="../escape")
