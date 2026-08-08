#!/usr/bin/env python3
"""Run workflows on a manifest and save unified summaries."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


METHOD_CONFIG = {
    "m_full_system": {
        "runner": "scripts/transcreate_image.py",
        "extra_args": ["--system", "M"],
    },
    "a1_open_rewriter": {
        "runner": "scripts/transcreate_image.py",
        "extra_args": ["--system", "baseline"],
    },
    "a2_closed_rewriter": {
        "runner": "run.py",
        "extra_args": ["--rewriter-variant", "a2"],
    },
    "a3_no_critic_loop": {
        "runner": "scripts/transcreate_image.py",
        "extra_args": ["--system", "M", "--disable-critic-loop"],
    },
    "a4_no_routing_cultural_planning": {
        "runner": "scripts/transcreate_image.py",
        "extra_args": [
            "--system", "M", "--disable-routing", "--disable-cultural-planning"
        ],
    },
    "b1_solo_llm": {
        "runner": "scripts/run_baseline_method.py",
        "extra_args": [],
    },
    "b2_single_agent_structured": {
        "runner": "scripts/run_baseline_method.py",
        "extra_args": ["--method", "b2_single_agent_structured"],
    },
    "b3_published_dataset": {
        "runner": "scripts/run_baseline_method.py",
        "extra_args": ["--method", "b3_published_dataset"],
    },
}

METHOD_ALIASES = {
    "m": "m_full_system",
    "a1": "a1_open_rewriter",
    "a2": "a2_closed_rewriter",
    "a3": "a3_no_critic_loop",
    "a4": "a4_no_routing_cultural_planning",
    "b1": "b1_solo_llm",
    "b2": "b2_single_agent_structured",
    "b3": "b3_published_dataset",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        type=str.lower,
        choices=sorted(set(METHOD_CONFIG) | set(METHOD_ALIASES)),
        required=True,
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-culture", required=True)
    parser.add_argument("--target-culture", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--output-root",
        default="outputs/experiments",
        help="Root directory for batch outputs (default: outputs/experiments)",
    )
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mock", action="store_true", help="Offline control-flow smoke mode")
    return parser.parse_args()


def load_manifest(path: Path) -> list[str]:
    manifest_path = path.expanduser().resolve()
    raw_rows = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [
        str(
            (Path(value).expanduser() if Path(value).expanduser().is_absolute()
             else manifest_path.parent / value).resolve()
        )
        for value in raw_rows
    ]
    if not rows:
        raise ValueError("manifest contains no image paths")
    if len(rows) != len(set(rows)):
        raise ValueError("manifest contains duplicate image paths")
    missing = [value for value in rows if not Path(value).expanduser().is_file()]
    if missing:
        raise FileNotFoundError(f"manifest image does not exist: {missing[0]}")
    return rows


def infer_sample_id(image_path: str) -> str:
    path = Path(image_path)
    stem = path.stem
    if stem == "1_orig":
        return path.parent.name
    return stem


def _safe_directory_name(value: str, label: str) -> str:
    name = str(value or "").strip()
    if (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or any(ord(character) < 32 for character in name)
    ):
        raise ValueError(f"{label} must be a single non-empty directory name")
    return name


def existing_result(
    image_path: str,
    output_dir: Path,
    *,
    require_output: bool,
    expected_method: str | None = None,
) -> dict[str, Any] | None:
    """Return validated resumable metadata, or None for an incomplete run."""
    sample_id = infer_sample_id(image_path)
    sample_dir = output_dir / sample_id
    plan_path = sample_dir / "plan.json"
    output_path = sample_dir / "output.png"
    if not plan_path.is_file() or plan_path.stat().st_size == 0:
        return None
    if require_output and (not output_path.is_file() or output_path.stat().st_size == 0):
        return None
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(plan, dict) or plan.get("sample_id") != sample_id:
        return None
    runtime_models = plan.get("runtime_models") or {}
    if not isinstance(runtime_models, dict):
        return None
    source_hash = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    if runtime_models.get("source_image_sha256") != source_hash:
        return None
    if expected_method and runtime_models.get("method_label") != expected_method:
        return None
    if require_output:
        try:
            from core.schema.meme_sample import validate_image_file

            validate_image_file(output_path, require_format="PNG")
        except Exception:
            return None
    return plan


def run_one(image_path: str, args: argparse.Namespace, env: dict[str, str], output_dir: Path) -> dict:
    cfg = METHOD_CONFIG[args.method]
    sample_id = infer_sample_id(image_path)
    sample_dir = output_dir / sample_id
    existing_output = sample_dir / "output.png"
    require_output = not args.skip_vision or args.method == "b3_published_dataset"
    plan = existing_result(
        image_path,
        output_dir,
        require_output=require_output,
        expected_method=args.method.split("_", 1)[0].upper(),
    )
    if plan is not None:
        return {
            "sample_id": sample_id,
            "source_image_sha256": hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
            "returncode": 0,
            "elapsed_sec": 0.0,
            "skipped_existing": True,
            "output_image": f"{sample_id}/output.png" if require_output else None,
            "pipeline_path": plan.get("pipeline_path"),
            "transcreation_mode": plan.get("transcreation_mode"),
            "edit_strategy": (plan.get("visual_plan") or {}).get("edit_strategy"),
        }
    cmd = [
        sys.executable,
        cfg["runner"],
        image_path,
        "--sample-id",
        sample_id,
        "--source-culture",
        args.source_culture,
        "--target-culture",
        args.target_culture,
    ]
    if cfg["runner"] == "scripts/run_baseline_method.py":
        cmd += ["--output-dir", str(output_dir)]
        if args.method == "b3_published_dataset":
            try:
                from scripts.run_baseline_method import _infer_b3_reference

                cmd += ["--reference-output", str(_infer_b3_reference(image_path))]
            except (OSError, ValueError) as exc:
                return {
                    "sample_id": sample_id,
                    "source_image_sha256": hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
                    "returncode": 2,
                    "elapsed_sec": 0.0,
                    "error_type": type(exc).__name__,
                }
        if args.skip_vision and args.method != "b3_published_dataset":
            cmd.append("--skip-vision")
    elif args.skip_vision:
        cmd.append("--skip-vision")
    cmd += cfg["extra_args"]
    if args.mock:
        cmd.append("--mock")
    started = time.time()
    run_env = env.copy()
    for name in (
        "MOCK_MODE",
        "SKIP_VISION",
        "DEBUG_MODE",
        "DISABLE_CRITIC_LOOP",
        "DISABLE_ROUTING",
        "DISABLE_CULTURAL_PLANNING",
    ):
        run_env[name] = "false"
    if cfg["runner"] in {"run.py", "scripts/transcreate_image.py"}:
        run_env["OUTPUT_DIR"] = str(output_dir)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=run_env, capture_output=True, text=True)
    elapsed = round(time.time() - started, 2)
    record = {
        "sample_id": sample_id,
        "source_image_sha256": hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
    }
    if proc.returncode != 0:
        record["error_type"] = "runner_exit_nonzero"
    plan_path = output_dir / sample_id / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        record["pipeline_path"] = plan.get("pipeline_path")
        record["transcreation_mode"] = plan.get("transcreation_mode")
        record["edit_strategy"] = (plan.get("visual_plan") or {}).get("edit_strategy")
    return record


def main() -> int:
    args = parse_args()
    args.method = METHOD_ALIASES.get(args.method, args.method)
    if args.source_culture == args.target_culture:
        raise ValueError("source and target cultures must differ")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    args.run_name = _safe_directory_name(args.run_name, "run_name")
    manifest = Path(args.manifest)
    samples = load_manifest(manifest)
    sample_ids = [infer_sample_id(image_path) for image_path in samples]
    if len(sample_ids) != len(set(sample_ids)):
        duplicates = sorted(
            sample_id for sample_id in set(sample_ids) if sample_ids.count(sample_id) > 1
        )
        raise ValueError(
            "manifest image paths resolve to duplicate output sample IDs: "
            + ", ".join(duplicates[:5])
        )
    env = os.environ.copy()
    output_root = Path(args.output_root).expanduser()
    if not output_root.is_absolute():
        output_root = (ROOT / output_root).resolve()
    run_root = output_root / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    results = []
    worker_count = max(1, args.workers)
    if worker_count == 1:
        total = len(samples)
        for idx, image_path in enumerate(samples, start=1):
            require_output = not args.skip_vision or args.method == "b3_published_dataset"
            if existing_result(
                image_path,
                run_root,
                require_output=require_output,
                expected_method=args.method.split("_", 1)[0].upper(),
            ) is not None:
                print(f"[{idx}/{total}] skip existing sample_id={infer_sample_id(image_path)}", flush=True)
            else:
                print(f"[{idx}/{total}] running sample_id={infer_sample_id(image_path)}", flush=True)
            results.append(run_one(image_path, args, env, run_root))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {}
            for idx, image_path in enumerate(samples, start=1):
                print(
                    f"[{idx}/{len(samples)}] queued sample_id={infer_sample_id(image_path)}",
                    flush=True,
                )
                future = executor.submit(run_one, image_path, args, env, run_root)
                futures[future] = (idx, image_path)
            for future in concurrent.futures.as_completed(futures):
                idx, image_path = futures[future]
                record = future.result()
                print(
                    f"[{idx}/{len(samples)}] done rc={record['returncode']} "
                    f"elapsed={record['elapsed_sec']}s sample_id={infer_sample_id(image_path)}",
                    flush=True,
                )
                record["_manifest_index"] = idx
                results.append(record)
        results.sort(key=lambda item: item.pop("_manifest_index"))
    summary_path = run_root / "summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary to {summary_path}")
    failures = sum(record.get("returncode") != 0 for record in results)
    if failures:
        print(f"{failures} of {len(results)} samples failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
