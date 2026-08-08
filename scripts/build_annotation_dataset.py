#!/usr/bin/env python3
"""Build an annotation dataset from a user-provided asset directory.

Expected layout::

    assets/{ch_to_en,en_to_zh}/{sample_id}/source.png
    assets/{ch_to_en,en_to_zh}/{sample_id}/{M,B1,B2,B3}.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ("M", "B1", "B2", "B3")


def _find_image(folder: Path, stem: str) -> Path:
    matches = [p for p in folder.glob(f"{stem}.*") if p.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {stem} image in {folder}; found {len(matches)}")
    return matches[0].resolve()


def build_dataset(assets_root: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    root = assets_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Assets root does not exist: {root}")
    queues: dict[str, list[dict[str, Any]]] = {"ch_to_en": [], "en_to_zh": []}
    for direction in queues:
        direction_dir = root / direction
        if not direction_dir.is_dir():
            raise FileNotFoundError(f"Missing direction directory: {direction_dir}")
        source_culture, target_culture, label = (
            ("Chinese", "English", "Chinese -> English")
            if direction == "ch_to_en" else ("English", "Chinese", "English -> Chinese")
        )
        for folder in sorted(p for p in direction_dir.iterdir() if p.is_dir()):
            source = _find_image(folder, "source")
            assets = {system: _find_image(folder, system) for system in SYSTEMS}
            queues[direction].append({
                "sample_id": folder.name,
                "direction": label,
                "source": {"image": str(source), "transcription": "", "source_culture": source_culture, "target_culture": target_culture},
                "candidates": [{"system": system, "image": str(assets[system]), "transcription": ""} for system in SYSTEMS],
            })
    if not any(queues.values()):
        raise ValueError("No sample folders found under the assets root")
    return {"schema_version": 1, "title": "Meme Annotation", "manifest": str(manifest_path.resolve()) if manifest_path else None, "assets_root": str(root), "queues": queues}


def write_dataset(dataset: dict[str, Any], output: Path) -> Path:
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an annotation dataset from local image assets.")
    parser.add_argument("--assets-root", required=True, help="Directory containing ch_to_en/ and en_to_zh/.")
    parser.add_argument("--manifest", default=None, help="Optional metadata manifest path.")
    parser.add_argument("--output", default="annotation_ui/runtime_dataset.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset = build_dataset(Path(args.assets_root), Path(args.manifest) if args.manifest else None)
    output = write_dataset(dataset, Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output)
    print(f"Dataset: {output}")
    print("Samples: " + ", ".join(f"{key}={len(value)}" for key, value in dataset["queues"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
