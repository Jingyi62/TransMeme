"""Offline command-line smoke tests."""

import os
import subprocess
import sys
from pathlib import Path


def test_cli_mock_is_fully_offline(tmp_path):
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    image = tmp_path / "input.png"
    output_dir = tmp_path / "outputs"
    Image.new("RGB", (96, 96), "white").save(image)
    env = os.environ.copy()
    env.update({"OUTPUT_DIR": str(output_dir), "LOG_DIR": str(tmp_path / "logs"), "DASHSCOPE_API_KEY": "", "REWRITER_API_BASE": ""})
    result = subprocess.run([sys.executable, str(root / "run.py"), str(image), "--sample-id", "offline-smoke", "--caption", "test meme", "--source-culture", "en", "--target-culture", "zh", "--mock", "--skip-vision"], cwd=root, env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (output_dir / "offline-smoke" / "plan.json").exists()


def test_only_documented_workflow_switches_are_allowed():
    from core.main import _method_label, _validate_method_switches
    from core.utils.config import Config
    for variant, switches, label in [("m", (False, False, False), "M"), ("a1", (False, False, False), "A1"), ("a2", (False, False, False), "A2"), ("m", (True, False, False), "A3"), ("m", (False, True, True), "A4")]:
        config = Config(rewriter_variant=variant, disable_critic_loop=switches[0], disable_routing=switches[1], disable_cultural_planning=switches[2])
        _validate_method_switches(config)
        assert _method_label(config) == label
