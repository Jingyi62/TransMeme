"""Reliability tests for the workflow batch entrypoint."""

from __future__ import annotations

import json
import hashlib
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest
from PIL import Image

from scripts import run_method_manifest as batch


def _image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), "white").save(path)
    return path


def test_batch_rejects_duplicate_output_sample_ids(tmp_path, monkeypatch):
    first = _image(tmp_path / "one" / "same.png")
    second = _image(tmp_path / "two" / "same.png")
    manifest = tmp_path / "images.txt"
    manifest.write_text(f"{first}\n{second}\n", encoding="utf-8")
    monkeypatch.setattr(
        batch,
        "parse_args",
        lambda: Namespace(
            method="b1",
            manifest=str(manifest),
            source_culture="zh",
            target_culture="en",
            run_name="collision",
            output_root=str(tmp_path / "outputs"),
            skip_vision=True,
            workers=1,
            mock=True,
        ),
    )

    with pytest.raises(ValueError, match="duplicate output sample IDs"):
        batch.main()


def test_existing_result_requires_valid_plan_and_image(tmp_path):
    source = _image(tmp_path / "source.png")
    output_root = tmp_path / "run"
    sample_dir = output_root / "source"
    sample_dir.mkdir(parents=True)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    (sample_dir / "plan.json").write_text(
        json.dumps(
            {
                "sample_id": "source",
                "pipeline_path": "full",
                "runtime_models": {
                    "method_label": "M",
                    "source_image_sha256": source_hash,
                },
            }
        ),
        encoding="utf-8",
    )
    (sample_dir / "output.png").write_bytes(b"not an image")

    assert batch.existing_result(str(source), output_root, require_output=True) is None
    assert (
        batch.existing_result(
            str(source), output_root, require_output=False, expected_method="M"
        )
        is not None
    )


def test_existing_result_is_not_reused_for_changed_source_image(tmp_path):
    source = _image(tmp_path / "source.png")
    output_root = tmp_path / "run"
    sample_dir = output_root / "source"
    sample_dir.mkdir(parents=True)
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    (sample_dir / "plan.json").write_text(
        json.dumps(
            {
                "sample_id": "source",
                "runtime_models": {
                    "method_label": "M",
                    "source_image_sha256": original_hash,
                },
            }
        ),
        encoding="utf-8",
    )

    Image.new("RGB", (12, 12), "black").save(source)

    assert (
        batch.existing_result(
            str(source), output_root, require_output=False, expected_method="M"
        )
        is None
    )


def test_existing_result_is_not_reused_for_different_method(tmp_path):
    source = _image(tmp_path / "source.png")
    output_root = tmp_path / "run"
    sample_dir = output_root / "source"
    sample_dir.mkdir(parents=True)
    (sample_dir / "plan.json").write_text(
        json.dumps(
            {
                "sample_id": "source",
                "runtime_models": {
                    "method_label": "M",
                    "source_image_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                },
            }
        ),
        encoding="utf-8",
    )

    assert (
        batch.existing_result(
            str(source), output_root, require_output=False, expected_method="A1"
        )
        is None
    )


def test_existing_result_is_reused_only_when_source_and_method_match(tmp_path):
    source = _image(tmp_path / "source.png")
    output_root = tmp_path / "run"
    sample_dir = output_root / "source"
    sample_dir.mkdir(parents=True)
    (sample_dir / "plan.json").write_text(
        json.dumps(
            {
                "sample_id": "source",
                "runtime_models": {
                    "method_label": "A2",
                    "source_image_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                },
            }
        ),
        encoding="utf-8",
    )

    assert (
        batch.existing_result(
            str(source), output_root, require_output=False, expected_method="A2"
        )
        is not None
    )


def test_existing_result_rejects_jpeg_bytes_named_output_png(tmp_path):
    source = _image(tmp_path / "source.png")
    output_root = tmp_path / "run"
    sample_dir = output_root / "source"
    sample_dir.mkdir(parents=True)
    (sample_dir / "plan.json").write_text(
        json.dumps(
            {
                "sample_id": "source",
                "runtime_models": {
                    "method_label": "B1",
                    "source_image_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                },
            }
        ),
        encoding="utf-8",
    )
    Image.new("RGB", (12, 12), "white").save(
        sample_dir / "output.png", format="JPEG"
    )

    assert (
        batch.existing_result(
            str(source), output_root, require_output=True, expected_method="B1"
        )
        is None
    )


def test_a4_alias_disables_routing_and_cultural_planning():
    config = batch.METHOD_CONFIG[batch.METHOD_ALIASES["a4"]]
    args = config["extra_args"]
    assert config["runner"] == "scripts/transcreate_image.py"
    assert args[:2] == ["--system", "M"]
    assert "--disable-routing" in args
    assert "--disable-cultural-planning" in args


def test_a3_uses_checked_m_entrypoint_and_disables_only_critic_loop():
    config = batch.METHOD_CONFIG[batch.METHOD_ALIASES["a3"]]
    assert config["runner"] == "scripts/transcreate_image.py"
    assert config["extra_args"] == ["--system", "M", "--disable-critic-loop"]


def test_b3_manifest_script_runs_as_a_file(tmp_path):
    root = Path(__file__).resolve().parents[1]
    pair = tmp_path / "pair"
    source = _image(pair / "1_orig.png")
    _image(pair / "2_flux.png")
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(f"{source}\n", encoding="utf-8")
    env = os.environ.copy()
    env.update({"DASHSCOPE_API_KEY": "", "MOCK_MODE": "false"})

    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "run_method_manifest.py"),
            "--method", "B3",
            "--manifest", str(manifest),
            "--source-culture", "en",
            "--target-culture", "zh",
            "--run-name", "b3-file-entrypoint",
            "--output-root", str(tmp_path / "outputs"),
            "--workers", "2",
            "--mock",
        ],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        tmp_path / "outputs" / "b3-file-entrypoint" / "pair" / "output.png"
    ).is_file()
