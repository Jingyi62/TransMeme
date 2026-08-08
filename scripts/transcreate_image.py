#!/usr/bin/env python3
"""Run one source image through a selected public workflow."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit, urlunsplit


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


SYSTEM_TO_VARIANT = {"baseline": "a1", "m": "m"}


def _normalize_api_base(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise RuntimeError("REWRITER_API_BASE must be an HTTP(S) URL.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise RuntimeError(
            "REWRITER_API_BASE must not contain credentials, query parameters, or fragments; "
            "use REWRITER_API_KEY for Bearer authentication."
        )
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parsed.scheme.lower(), parsed.netloc, path, "", ""))


def _configure_system(system: str, overrides: argparse.Namespace) -> None:
    """Map public system labels to workflow variants."""
    variant = SYSTEM_TO_VARIANT[system]
    os.environ["REWRITER_VARIANT"] = variant
    # Keep each invocation independent of unrelated shell switches.
    for name in (
        "MOCK_MODE",
        "SKIP_VISION",
        "DEBUG_MODE",
        "DISABLE_CRITIC_LOOP",
        "DISABLE_ROUTING",
        "DISABLE_CULTURAL_PLANNING",
    ):
        os.environ[name] = "false"

    if overrides.rewriter_api_base:
        os.environ["REWRITER_API_BASE"] = overrides.rewriter_api_base
    os.environ["REWRITER_API_BASE"] = _normalize_api_base(
        os.getenv("REWRITER_API_BASE", "")
    )
    model = overrides.rewriter_model or os.getenv("REWRITER_MODEL", "Qwen3-8B")
    os.environ["REWRITER_MODEL"] = model

    if overrides.output_dir:
        os.environ["OUTPUT_DIR"] = str(Path(overrides.output_dir).expanduser().resolve())


def _preflight_rewriter(config: Any, *, timeout: float = 15.0) -> dict[str, Any]:
    """Verify the OpenAI-compatible endpoint exposes the selected model alias."""
    import requests

    base = _normalize_api_base(config.rewriter_api_base)
    if not base:
        raise RuntimeError("REWRITER_API_BASE is required for baseline and M.")
    headers: dict[str, str] = {"Accept": "application/json"}
    if config.rewriter_api_key:
        headers["Authorization"] = f"Bearer {config.rewriter_api_key}"
    try:
        response = requests.get(f"{base}/models", headers=headers, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        status = getattr(exc.response, "status_code", "unknown")
        raise RuntimeError(f"Rewriter /v1/models preflight failed with HTTP {status}.") from exc
    except requests.RequestException as exc:
        raise RuntimeError("Cannot reach the Rewriter /v1/models endpoint.") from exc
    except ValueError as exc:
        raise RuntimeError("Rewriter /v1/models did not return JSON.") from exc

    entries = payload.get("data", []) if isinstance(payload, dict) else []
    model_ids = {
        str(item.get("id"))
        for item in entries
        if isinstance(item, dict) and item.get("id") is not None
    }
    if config.rewriter_model not in model_ids:
        available = ", ".join(sorted(model_ids)) or "none"
        raise RuntimeError(
            f"Rewriter model alias {config.rewriter_model!r} is not served; "
            f"available aliases: {available}."
        )
    return {"endpoint": base, "model": config.rewriter_model, "variant": str(config.rewriter_variant or "")}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Transcreate one image with a selected public workflow."
        )
    )
    parser.add_argument("image", help="Path to one source meme image")
    parser.add_argument(
        "--system", type=str.lower, choices=("baseline", "m"), default="baseline",
        help="System to run: baseline or m (default: baseline)",
    )
    parser.add_argument("--source-culture", default="zh")
    parser.add_argument("--target-culture", default="en")
    parser.add_argument("--caption", default=None, help="Optional source text; otherwise OCR is used")
    parser.add_argument("--sample-id", default=None)
    parser.add_argument(
        "--env-file", default=None,
        help="Credential/config file (default: repository .env when it exists)",
    )
    parser.add_argument("--rewriter-api-base", default=None, help="Non-secret OpenAI-compatible endpoint")
    parser.add_argument("--rewriter-model", default=None, help="Override the selected served model alias")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Run through caption selection and persist a PNG copy without calling image editing",
    )
    parser.add_argument(
        "--disable-critic-loop",
        action="store_true",
        help="A3: select the first provider completion without Critic scoring or revision",
    )
    parser.add_argument(
        "--disable-routing",
        action="store_true",
        help="A4: disable Coordinator routing",
    )
    parser.add_argument(
        "--disable-cultural-planning",
        action="store_true",
        help="A4: disable cultural mapping/planning",
    )
    parser.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    image = Path(args.image).expanduser()
    if not image.is_file():
        raise FileNotFoundError(f"Input image does not exist or is not a file: {image}")

    from core.utils.env_file import load_env_file

    default_env = ROOT / ".env"
    env_path = Path(args.env_file).expanduser() if args.env_file else default_env
    if env_path.exists():
        load_env_file(env_path)
    elif args.env_file:
        raise FileNotFoundError(f"Environment file does not exist: {env_path}")

    _configure_system(args.system, args)

    from core.main import _validate_runtime_config, main as pipeline_main
    from core.utils.config import get_config

    config = get_config()
    if not args.mock:
        _validate_runtime_config(config, SimpleNamespace())
        checked = _preflight_rewriter(config)
        print(
            "Rewriter ready: "
            + json.dumps(checked, ensure_ascii=False, sort_keys=True)
        )

    pipeline_args = [
        str(image.resolve()),
        "--source-culture", args.source_culture,
        "--target-culture", args.target_culture,
        "--rewriter-variant", SYSTEM_TO_VARIANT[args.system],
    ]
    if args.caption is not None:
        pipeline_args.extend(["--caption", args.caption])
    if args.sample_id:
        pipeline_args.extend(["--sample-id", args.sample_id])
    if args.debug:
        pipeline_args.append("--debug")
    if args.skip_vision:
        pipeline_args.append("--skip-vision")
    if args.disable_critic_loop:
        pipeline_args.append("--disable-critic-loop")
    if args.disable_routing:
        pipeline_args.append("--disable-routing")
    if args.disable_cultural_planning:
        pipeline_args.append("--disable-cultural-planning")
    if args.mock:
        pipeline_args.append("--mock")
    return pipeline_main(pipeline_args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
