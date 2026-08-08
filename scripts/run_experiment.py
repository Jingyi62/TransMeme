#!/usr/bin/env python3
"""Run one workflow on one image or a manifest."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ("M", "A1", "A2", "A3", "A4", "B1", "B2", "B3")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run one TransMeme workflow (M/A1-A4/B1-B3)."
    )
    p.add_argument("--system", type=str.upper, choices=SYSTEMS, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Run one source image")
    source.add_argument("--manifest", help="Run every image path listed in a text manifest")
    p.add_argument("--source-culture", required=True, choices=("zh", "en"))
    p.add_argument("--target-culture", required=True, choices=("zh", "en"))
    p.add_argument("--sample-id", default=None)
    p.add_argument("--caption", default=None)
    p.add_argument("--reference-output", default=None, help="Required for B3 if not beside source")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--run-name", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--skip-vision", action="store_true")
    p.add_argument("--mock", action="store_true", help="Offline control-flow smoke mode")
    return p


def one_image_command(args: argparse.Namespace) -> list[str]:
    common = [
        "--source-culture", args.source_culture,
        "--target-culture", args.target_culture,
    ]
    if args.sample_id:
        common += ["--sample-id", args.sample_id]
    if args.caption is not None:
        common += ["--caption", args.caption]

    if args.system in {"B1", "B2", "B3"}:
        method = {"B1": "b1_solo_llm", "B2": "b2_single_agent_structured", "B3": "b3_published_dataset"}[args.system]
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_baseline_method.py"),
            args.image,
            *common,
            "--output-dir", str(Path(args.output_dir).expanduser().resolve()),
            "--method", method,
        ]
        if args.reference_output:
            cmd += ["--reference-output", args.reference_output]
    elif args.system in {"M", "A1", "A3", "A4"}:
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "transcreate_image.py"),
            args.image,
            *common,
            "--system", "baseline" if args.system == "A1" else "M",
            "--output-dir", str(Path(args.output_dir).expanduser().resolve()),
        ]
        if args.system == "A3":
            cmd.append("--disable-critic-loop")
        if args.system == "A4":
            cmd.extend(["--disable-routing", "--disable-cultural-planning"])
    else:
        variant_args = ["--rewriter-variant", "a2"]
        cmd = [sys.executable, str(ROOT / "run.py"), args.image, *common, *variant_args]

    if args.skip_vision and args.system != "B3":
        cmd.append("--skip-vision")
    if args.mock:
        cmd.append("--mock")
    return cmd


def manifest_command(args: argparse.Namespace) -> list[str]:
    run_name = args.run_name or f"{args.system.lower()}_manifest"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_method_manifest.py"),
        "--method", args.system,
        "--manifest", args.manifest,
        "--source-culture", args.source_culture,
        "--target-culture", args.target_culture,
        "--run-name", run_name,
        "--output-root", str(Path(args.output_dir).expanduser().resolve()),
        "--workers", str(args.workers),
    ]
    if args.skip_vision:
        cmd.append("--skip-vision")
    if args.mock:
        cmd.append("--mock")
    return cmd


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.source_culture == args.target_culture:
        raise ValueError("source and target cultures must differ")
    output_dir = Path(args.output_dir).expanduser().resolve()
    env = os.environ.copy()
    env["OUTPUT_DIR"] = str(output_dir)
    for name in (
        "MOCK_MODE",
        "SKIP_VISION",
        "DEBUG_MODE",
        "DISABLE_CRITIC_LOOP",
        "DISABLE_ROUTING",
        "DISABLE_CULTURAL_PLANNING",
    ):
        env[name] = "false"
    cmd = one_image_command(args) if args.image else manifest_command(args)
    return subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
