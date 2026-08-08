#!/usr/bin/env python3
"""Run a local web UI for cross-cultural meme annotation."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import random
import os
import tempfile
import threading
import uuid
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DIMENSIONS = [
    "intent_preservation",
    "cultural_adaptation",
    "multimodal_coherence",
    "expression_quality",
]
LABELS = ["A", "B", "C", "D"]
DEFAULT_QUEUE_ORDER = ["ch_to_us", "us_to_ch"]
MAX_REQUEST_BYTES = 1024 * 1024
EXCEL_HEADERS = [
    "sample_id",
    "direction",
    "is_complete",
    "ranking",
    "candidate_order_A",
    "candidate_order_B",
    "candidate_order_C",
    "candidate_order_D",
    "A_intent_preservation",
    "A_cultural_adaptation",
    "A_multimodal_coherence",
    "A_expression_quality",
    "B_intent_preservation",
    "B_cultural_adaptation",
    "B_multimodal_coherence",
    "B_expression_quality",
    "C_intent_preservation",
    "C_cultural_adaptation",
    "C_multimodal_coherence",
    "C_expression_quality",
    "D_intent_preservation",
    "D_cultural_adaptation",
    "D_multimodal_coherence",
    "D_expression_quality",
    "last_saved_at",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """Atomically replace a JSON file so interruption cannot truncate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_workbook_atomic(workbook: Any, path: Path) -> None:
    """Save an XLSX beside its destination and atomically replace the old copy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".xlsx", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        workbook.save(temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def guess_type(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def safe_annotator_id(raw: str) -> str:
    value = (raw or "").strip()
    if not value:
        raise ValueError("annotator_id is required")
    cleaned = "".join(ch for ch in value if ch.isalnum() or ch in {"-", "_", "."})
    if (
        cleaned != value
        or value in {".", ".."}
        or len(value) > 80
        or value[0] in {"=", "+", "-", "@"}
    ):
        raise ValueError(
            "annotator_id must be at most 80 letters, digits, dots, underscores, or "
            "hyphens and must not begin with a spreadsheet formula prefix"
        )
    return value


def safe_dataset_identifier(raw: Any, label: str) -> str:
    """Restrict dataset-controlled names used in paths and workbook sheets."""
    value = str(raw or "").strip()
    if (
        not value
        or value in {".", ".."}
        or len(value) > 80
        or any(character in value for character in ("/", "\\", "\0"))
        or any(ord(character) < 32 for character in value)
        or value[0] in {"=", "+", "-", "@"}
    ):
        raise ValueError(f"{label} is not a safe dataset identifier")
    return value


@dataclass(frozen=True)
class AssetRef:
    path: Path


class AnnotationApp:
    def __init__(self, dataset_path: Path, output_dir: Path, static_dir: Path) -> None:
        self.dataset_path = dataset_path.resolve()
        self.dataset_dir = self.dataset_path.parent
        self.output_dir = output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.static_dir = static_dir.resolve()
        self.state_path = self.output_dir / "state.json"
        self.submissions_dir = self.output_dir / "submissions"
        self.export_dir = self.output_dir / "exports"
        self.excel_dir = self.output_dir / "excel"
        self.lock = threading.RLock()
        self.dataset_sha256 = hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()
        self.dataset = self._load_dataset()
        self.assets: dict[str, AssetRef] = {}
        self.state = self._load_state()

    def _load_dataset(self) -> dict[str, Any]:
        raw = load_json(self.dataset_path)
        queue_map = raw.get("queues")
        if queue_map is None:
            samples = raw.get("samples")
            if not isinstance(samples, list) or not samples:
                raise ValueError("Dataset must contain a non-empty 'samples' list or 'queues' object.")
            queue_map = {"default": samples}
        if not isinstance(queue_map, dict) or not queue_map:
            raise ValueError("Dataset 'queues' must be a non-empty object.")

        normalized_queues: dict[str, list[dict[str, Any]]] = {}
        for queue_name, samples in queue_map.items():
            safe_queue_name = safe_dataset_identifier(queue_name, "queue name")
            if not isinstance(samples, list) or not samples:
                raise ValueError(f"Queue {safe_queue_name} must contain a non-empty sample list.")
            normalized_queues[safe_queue_name] = self._normalize_samples(
                samples, queue_name=safe_queue_name
            )

        queue_order = [name for name in DEFAULT_QUEUE_ORDER if name in normalized_queues]
        queue_order.extend(name for name in normalized_queues if name not in queue_order)
        return {
            "title": raw.get("title") or "Meme Evaluation",
            "queues": normalized_queues,
            "queue_order": queue_order,
        }

    def _normalize_samples(
        self, samples: list[Any], *, queue_name: str
    ) -> list[dict[str, Any]]:
        normalized_samples = []
        seen_sample_ids: set[str] = set()
        for index, sample in enumerate(samples):
            if not isinstance(sample, dict):
                raise ValueError(f"Sample {index + 1} must be an object.")
            sample_id = safe_dataset_identifier(
                sample.get("sample_id") or f"sample_{index + 1:04d}", "sample_id"
            )
            if sample_id in seen_sample_ids:
                raise ValueError(f"Duplicate sample_id {sample_id}")
            seen_sample_ids.add(sample_id)
            direction = str(sample.get("direction") or "")
            if queue_name in DEFAULT_QUEUE_ORDER and direction != queue_name:
                raise ValueError(
                    f"Sample {sample_id} direction must match queue {queue_name}"
                )
            if direction and direction not in DEFAULT_QUEUE_ORDER:
                raise ValueError(f"Sample {sample_id} has an unsupported direction")
            source = sample.get("source") or {}
            source_image = self._resolve_asset(source.get("image"))
            candidates = sample.get("candidates") or []
            if len(candidates) != 4:
                raise ValueError(f"Sample {sample_id} must contain exactly 4 candidates.")
            normalized_candidates = []
            systems = set()
            for cand in candidates:
                system_name = str(cand.get("system") or "").strip()
                if not system_name:
                    raise ValueError(f"Sample {sample_id} contains candidate without system name.")
                if system_name in systems:
                    raise ValueError(f"Sample {sample_id} contains duplicate system name {system_name}.")
                systems.add(system_name)
                normalized_candidates.append(
                    {
                        "system": system_name,
                        "image": self._resolve_asset(cand.get("image")),
                        "transcription": cand.get("transcription") or "",
                    }
                )
            expected_systems = {"M", "B1", "B2", "B3"}
            if systems != expected_systems:
                raise ValueError(
                    f"Sample {sample_id} systems must be exactly {sorted(expected_systems)}"
                )
            normalized_samples.append(
                {
                    "sample_id": sample_id,
                    "direction": direction,
                    "source": {
                        "image": source_image,
                        "transcription": source.get("transcription") or "",
                        "source_culture": source.get("source_culture") or "",
                        "target_culture": source.get("target_culture") or "",
                    },
                    "candidates": normalized_candidates,
                }
            )
        return normalized_samples

    def _resolve_asset(self, raw_path: Any) -> Path:
        if not raw_path:
            raise ValueError("Missing required image path in dataset.")
        path = Path(str(raw_path))
        if not path.is_absolute():
            path = (self.dataset_dir / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Asset not found: {path}")
        from core.schema.meme_sample import validate_image_file

        validate_image_file(path)
        return path

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            state = load_json(self.state_path)
            if not isinstance(state, dict):
                raise ValueError("Annotation state must be a JSON object")
            if state.get("dataset_sha256") != self.dataset_sha256:
                raise ValueError(
                    "Annotation state belongs to a different or legacy dataset. "
                    "Use a new output directory or migrate the state explicitly."
                )
            if not isinstance(state.get("annotators"), dict):
                raise ValueError("Annotation state annotators field is invalid")
            return state
        state = {"dataset_sha256": self.dataset_sha256, "annotators": {}}
        write_json(self.state_path, state)
        return state

    def _save_state(self) -> None:
        write_json(self.state_path, self.state)

    def _annotator_state(self, annotator_id: str) -> dict[str, Any]:
        annotators = self.state.setdefault("annotators", {})
        annotator = annotators.setdefault(
            annotator_id,
            {
                "drafts": {},
                "submitted": {},
                "order": {},
                "asset_tokens": {},
                "created_at": now_iso(),
            },
        )
        annotator.setdefault("drafts", {})
        annotator.setdefault("submitted", {})
        annotator.setdefault("order", {})
        annotator.setdefault("asset_tokens", {})
        return annotator

    def _records_for_queue(self, annotator_id: str, queue_name: str) -> dict[str, Any]:
        annotator = self._annotator_state(annotator_id)
        drafts = annotator["drafts"].setdefault(queue_name, {})
        submitted = annotator["submitted"].setdefault(queue_name, {})
        merged = dict(drafts)
        merged.update(submitted)
        return merged

    def _completed_count(self, annotator_id: str, queue_name: str) -> int:
        return sum(1 for record in self._records_for_queue(annotator_id, queue_name).values() if record.get("is_complete"))

    def _queue_name(self, raw_queue_name: str | None) -> str:
        queue_name = (raw_queue_name or "").strip() or self.dataset["queue_order"][0]
        if queue_name not in self.dataset["queues"]:
            raise ValueError(f"Unknown queue {queue_name}")
        return queue_name

    def _sample_index(self, queue_name: str, sample_id: str) -> int:
        for idx, sample in enumerate(self.dataset["queues"][queue_name]):
            if sample["sample_id"] == sample_id:
                return idx
        raise KeyError(f"Unknown sample_id {sample_id}")

    def _mapping_for(self, annotator_id: str, queue_name: str, sample_id: str) -> dict[str, str]:
        annotator = self._annotator_state(annotator_id)
        queue_orders = annotator["order"].setdefault(queue_name, {})
        mapping = queue_orders.get(sample_id)
        if mapping:
            return mapping

        sample = self.dataset["queues"][queue_name][self._sample_index(queue_name, sample_id)]
        expected_order = ["M", "B1", "B2", "B3"]
        systems = [cand["system"] for cand in sample["candidates"]]
        if set(systems) != set(expected_order) or len(systems) != len(expected_order):
            raise ValueError(
                f"Sample {sample_id} candidate systems must be exactly {expected_order}, got {systems}"
            )
        schedule = self._balanced_order_schedule(annotator_id, queue_name)
        sample_index = self._sample_index(queue_name, sample_id)
        mapping = {label: system for label, system in zip(LABELS, schedule[sample_index])}
        queue_orders[sample_id] = mapping
        self._save_state()
        return mapping

    def _balanced_order_schedule(self, annotator_id: str, queue_name: str) -> list[tuple[str, ...]]:
        """Return a reproducible order with exact position balance.

        For a fixed queue, every system is
        shown exactly 125 times at each of A, B, C, and D for each annotator and
        direction. The schedule depends only on annotator, queue, and sample IDs.
        """
        samples = self.dataset["queues"][queue_name]
        systems = tuple(cand["system"] for cand in samples[0]["candidates"])
        seed_material = json.dumps(
            {
                "protocol": "transmeme-human-blind-position-balanced-v1",
                "annotator_id": annotator_id,
                "queue_name": queue_name,
                "sample_ids": [sample["sample_id"] for sample in samples],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(seed)
        schedule: list[tuple[str, ...]] = []
        complete_blocks, remainder = divmod(len(samples), len(systems))
        for _block in range(complete_blocks):
            base = list(systems)
            rng.shuffle(base)
            schedule.extend(
                tuple(base[(position + shift) % len(base)] for position in range(len(base)))
                for shift in range(len(base))
            )
        if remainder:
            base = list(systems)
            rng.shuffle(base)
            schedule.extend(
                tuple(base[(position + shift) % len(base)] for position in range(len(base)))
                for shift in range(remainder)
            )
        rng.shuffle(schedule)

        counts = {
            system: {label: 0 for label in LABELS}
            for system in systems
        }
        for order in schedule:
            for label, system in zip(LABELS, order):
                counts[system][label] += 1
        for system, positions in counts.items():
            if max(positions.values()) - min(positions.values()) > 1:
                raise RuntimeError(f"Unbalanced candidate positions for {system}: {positions}")
        return schedule

    def _candidate_by_system(self, sample: dict[str, Any], system_name: str) -> dict[str, Any]:
        for cand in sample["candidates"]:
            if cand["system"] == system_name:
                return cand
        raise KeyError(f"Unknown system {system_name} for sample {sample['sample_id']}")

    def _asset_token(self, annotator_id: str, sample_id: str, key: str, path: Path) -> str:
        annotator = self._annotator_state(annotator_id)
        token_key = f"{sample_id}:{key}"
        tokens = annotator["asset_tokens"]
        token = tokens.get(token_key)
        if not token:
            token = uuid.uuid4().hex
            tokens[token_key] = token
            self._save_state()
        self.assets[token] = AssetRef(path=path)
        return token

    def _existing_payload(self, annotator_id: str, queue_name: str, sample_id: str) -> dict[str, Any] | None:
        annotator = self._annotator_state(annotator_id)
        drafts = annotator["drafts"].setdefault(queue_name, {})
        submitted = annotator["submitted"].setdefault(queue_name, {})
        data = drafts.get(sample_id) or submitted.get(sample_id)
        if not data:
            return None
        return {
            "scores": data.get("scores", {}),
            "ranking": data.get("ranking", []),
            "submitted": sample_id in submitted,
            "updated_at": data.get("timestamp"),
        }

    def app_config(self, annotator_id: str) -> dict[str, Any]:
        annotator = self._annotator_state(annotator_id)
        queues = []
        for queue_name in self.dataset["queue_order"]:
            total = len(self.dataset["queues"][queue_name])
            completed = self._completed_count(annotator_id, queue_name)
            queues.append(
                {
                    "name": queue_name,
                    "label": self._queue_label(queue_name),
                    "total_samples": total,
                    "submitted_count": completed,
                    "completed_all": completed == total,
                }
            )
        total_submitted = sum(item["submitted_count"] for item in queues)
        total_samples = sum(item["total_samples"] for item in queues)
        return {
            "title": self.dataset["title"],
            "queues": queues,
            "queue_order": self.dataset["queue_order"],
            "total_samples": total_samples,
            "submitted_count": total_submitted,
            "completed_all": total_submitted == total_samples,
        }

    def _queue_label(self, queue_name: str) -> str:
        return {
            "ch_to_us": "Chinese -> English",
            "us_to_ch": "English -> Chinese",
            "default": "All Samples",
        }.get(queue_name, queue_name.replace("_", " ").title())

    def sample_payload(self, annotator_id: str, queue_name: str, index: int) -> dict[str, Any]:
        queue_name = self._queue_name(queue_name)
        samples = self.dataset["queues"][queue_name]
        if index < 0 or index >= len(samples):
            raise IndexError("sample index out of range")
        sample = samples[index]
        sample_id = sample["sample_id"]
        mapping = self._mapping_for(annotator_id, queue_name, sample_id)
        source_token = self._asset_token(annotator_id, sample_id, "source", sample["source"]["image"])

        candidates = []
        for label in LABELS:
            system_name = mapping[label]
            candidate = self._candidate_by_system(sample, system_name)
            token = self._asset_token(annotator_id, sample_id, f"candidate:{label}", candidate["image"])
            candidates.append(
                {
                    "label": label,
                    "title": f"Candidate {label}",
                    "image_url": f"/assets/{token}",
                    "transcription": candidate.get("transcription", ""),
                }
            )

        return {
            "index": index,
            "display_index": index + 1,
            "total": len(samples),
            "sample": {
                "sample_id": sample_id,
                "queue_name": queue_name,
                "queue_label": self._queue_label(queue_name),
                "direction": sample["direction"],
                "source": {
                    "image_url": f"/assets/{source_token}",
                    "transcription": sample["source"]["transcription"],
                    "source_culture": sample["source"]["source_culture"],
                    "target_culture": sample["source"]["target_culture"],
                },
                "candidates": candidates,
            },
            "existing": self._existing_payload(annotator_id, queue_name, sample_id),
            "progress": self.app_config(annotator_id),
        }

    def _validate_payload(self, payload: dict[str, Any], require_complete: bool) -> dict[str, Any]:
        queue_name = self._queue_name(payload.get("queue_name"))
        sample_id = str(payload.get("sample_id") or "").strip()
        annotator_id = safe_annotator_id(payload.get("annotator_id") or "")
        scores = payload.get("scores") or {}
        ranking = payload.get("ranking") or []

        if sample_id not in {sample["sample_id"] for sample in self.dataset["queues"][queue_name]}:
            raise ValueError("Unknown sample_id")

        cleaned_scores: dict[str, dict[str, int]] = {}
        for label in LABELS:
            raw_candidate_scores = scores.get(label) or {}
            cleaned_candidate_scores: dict[str, int] = {}
            for dim in DIMENSIONS:
                value = raw_candidate_scores.get(dim)
                if value in ("", None):
                    continue
                if not isinstance(value, int) or value < 1 or value > 5:
                    raise ValueError(f"Invalid score for {label}.{dim}")
                cleaned_candidate_scores[dim] = value
            if cleaned_candidate_scores:
                cleaned_scores[label] = cleaned_candidate_scores

        is_complete = False
        if require_complete:
            for label in LABELS:
                if set(cleaned_scores.get(label, {}).keys()) != set(DIMENSIONS):
                    raise ValueError(f"Incomplete scores for candidate {label}")
            if not isinstance(ranking, list) or sorted(ranking) != LABELS:
                raise ValueError("ranking must contain A, B, C, D exactly once")
            is_complete = True
        else:
            is_complete = (
                all(set(cleaned_scores.get(label, {}).keys()) == set(DIMENSIONS) for label in LABELS)
                and isinstance(ranking, list)
                and sorted(ranking) == LABELS
            )
            if not isinstance(ranking, list) or any(item not in LABELS for item in ranking) or len(set(ranking)) != len(ranking):
                ranking = []

        return {
            "annotator_id": annotator_id,
            "queue_name": queue_name,
            "sample_id": sample_id,
            "scores": cleaned_scores,
            "ranking": ranking,
            "is_complete": is_complete,
        }

    def save_draft(self, payload: dict[str, Any]) -> dict[str, Any]:
        parsed = self._validate_payload(payload, require_complete=False)
        with self.lock:
            annotator = self._annotator_state(parsed["annotator_id"])
            drafts = annotator["drafts"].setdefault(parsed["queue_name"], {})
            sample = self.dataset["queues"][parsed["queue_name"]][self._sample_index(parsed["queue_name"], parsed["sample_id"])]
            mapping = self._mapping_for(parsed["annotator_id"], parsed["queue_name"], parsed["sample_id"])
            record = {
                **parsed,
                "direction": sample["direction"],
                "candidate_order": mapping,
                "timestamp": now_iso(),
            }
            drafts[parsed["sample_id"]] = record
            self._save_state()
            self._write_excel_row(parsed["annotator_id"], parsed["queue_name"], record)
        return {"ok": True, "timestamp": record["timestamp"]}

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        parsed = self._validate_payload(payload, require_complete=True)
        with self.lock:
            annotator_id = parsed["annotator_id"]
            annotator = self._annotator_state(annotator_id)
            drafts = annotator["drafts"].setdefault(parsed["queue_name"], {})
            submitted = annotator["submitted"].setdefault(parsed["queue_name"], {})
            sample = self.dataset["queues"][parsed["queue_name"]][self._sample_index(parsed["queue_name"], parsed["sample_id"])]
            mapping = self._mapping_for(annotator_id, parsed["queue_name"], parsed["sample_id"])
            record = {
                "annotator_id": annotator_id,
                "queue_name": parsed["queue_name"],
                "sample_id": parsed["sample_id"],
                "direction": sample["direction"],
                "candidate_order": mapping,
                "scores": parsed["scores"],
                "ranking": parsed["ranking"],
                "timestamp": now_iso(),
                "is_complete": parsed["is_complete"],
            }
            drafts[parsed["sample_id"]] = record
            submitted[parsed["sample_id"]] = record
            self._save_state()
            self._write_submission_files(annotator_id)
            self._write_excel_row(annotator_id, parsed["queue_name"], record)
        return {"ok": True, "timestamp": record["timestamp"], "progress": self.app_config(annotator_id)}

    def _excel_path(self, annotator_id: str) -> Path:
        self.excel_dir.mkdir(parents=True, exist_ok=True)
        return self.excel_dir / f"{annotator_id}.xlsx"

    def _ensure_excel_workbook(self, annotator_id: str) -> Path:
        from openpyxl import Workbook

        path = self._excel_path(annotator_id)
        if path.exists():
            return path

        wb = Workbook()
        wb.remove(wb.active)
        overview = wb.create_sheet("overview")
        overview["A1"] = "annotator_id"
        overview["B1"] = annotator_id
        overview["A2"] = "updated_at"
        overview["B2"] = now_iso()
        overview["A4"] = "queue"
        overview["B4"] = "completed"
        overview["C4"] = "total"

        for idx, queue_name in enumerate(self.dataset["queue_order"], start=5):
            overview[f"A{idx}"] = queue_name
            overview[f"B{idx}"] = 0
            overview[f"C{idx}"] = len(self.dataset["queues"][queue_name])

        for queue_name in self.dataset["queue_order"]:
            ws = wb.create_sheet(queue_name[:31])
            for col_idx, header in enumerate(EXCEL_HEADERS, start=1):
                ws.cell(row=1, column=col_idx).value = header
            for row_idx, sample in enumerate(self.dataset["queues"][queue_name], start=2):
                ws.cell(row=row_idx, column=1).value = sample["sample_id"]
                ws.cell(row=row_idx, column=2).value = sample["direction"]
                ws.cell(row=row_idx, column=3).value = False
        save_workbook_atomic(wb, path)
        return path

    def _write_excel_row(self, annotator_id: str, queue_name: str, record: dict[str, Any]) -> None:
        from openpyxl import load_workbook

        path = self._ensure_excel_workbook(annotator_id)
        wb = load_workbook(path)
        ws = wb[queue_name[:31]]
        row_idx = self._sample_index(queue_name, record["sample_id"]) + 2

        values = {
            "sample_id": record["sample_id"],
            "direction": record["direction"] if "direction" in record else self.dataset["queues"][queue_name][self._sample_index(queue_name, record["sample_id"])]["direction"],
            "is_complete": bool(record.get("is_complete")),
            "ranking": " > ".join(record.get("ranking") or []),
            "candidate_order_A": (record.get("candidate_order") or {}).get("A", ""),
            "candidate_order_B": (record.get("candidate_order") or {}).get("B", ""),
            "candidate_order_C": (record.get("candidate_order") or {}).get("C", ""),
            "candidate_order_D": (record.get("candidate_order") or {}).get("D", ""),
            "last_saved_at": record.get("timestamp") or now_iso(),
        }
        for label in LABELS:
            for dim in DIMENSIONS:
                values[f"{label}_{dim}"] = (record.get("scores") or {}).get(label, {}).get(dim, "")

        for col_idx, header in enumerate(EXCEL_HEADERS, start=1):
            ws.cell(row=row_idx, column=col_idx).value = values.get(header, "")

        overview = wb["overview"]
        overview["B2"] = now_iso()
        for idx, name in enumerate(self.dataset["queue_order"], start=5):
            overview[f"B{idx}"] = self._completed_count(annotator_id, name)

        save_workbook_atomic(wb, path)

    def _write_submission_files(self, annotator_id: str) -> None:
        annotator = self._annotator_state(annotator_id)
        submissions = []
        for queue_name in self.dataset["queue_order"]:
            queue_submissions = list(annotator["submitted"].setdefault(queue_name, {}).values())
            queue_submissions.sort(key=lambda item: self._sample_index(queue_name, item["sample_id"]))
            submissions.extend(queue_submissions)

        per_annotator_dir = self.submissions_dir / annotator_id
        per_annotator_dir.mkdir(parents=True, exist_ok=True)
        for record in submissions:
            queue_dir = per_annotator_dir / record["queue_name"]
            queue_dir.mkdir(parents=True, exist_ok=True)
            write_json(queue_dir / f"{record['sample_id']}.json", record)

        jsonl_path = self.export_dir / f"{annotator_id}.jsonl"
        self.export_dir.mkdir(parents=True, exist_ok=True)
        payload = "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in submissions
        ).encode("utf-8")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{jsonl_path.name}.", suffix=".tmp", dir=jsonl_path.parent
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, jsonl_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def export_path(self, annotator_id: str) -> Path:
        path = self.export_dir / f"{annotator_id}.jsonl"
        if not path.exists():
            self._write_submission_files(annotator_id)
        return path


class AnnotationHandler(BaseHTTPRequestHandler):
    server_version = "MemeAnnotationUI/1.0"

    @property
    def app(self) -> AnnotationApp:
        return self.server.app  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/":
                return self._serve_file(self.app.static_dir / "index.html", "text/html; charset=utf-8")
            if path == "/styles.css":
                return self._serve_file(self.app.static_dir / "styles.css", "text/css; charset=utf-8")
            if path == "/app.js":
                return self._serve_file(self.app.static_dir / "app.js", "application/javascript; charset=utf-8")
            if path.startswith("/assets/"):
                token = unquote(path.split("/", 2)[2])
                asset = self.app.assets.get(token)
                if not asset:
                    return self._json_error(HTTPStatus.NOT_FOUND, "Asset not found")
                return self._serve_file(asset.path, guess_type(asset.path))
            if path == "/api/config":
                annotator_id = safe_annotator_id(self._query_param(parsed.query, "annotator_id"))
                with self.app.lock:
                    config = self.app.app_config(annotator_id)
                return self._json({"ok": True, "config": config})
            if path == "/api/sample":
                annotator_id = safe_annotator_id(self._query_param(parsed.query, "annotator_id"))
                queue_name = self._query_param(parsed.query, "queue")
                index = int(self._query_param(parsed.query, "index") or "0")
                with self.app.lock:
                    data = self.app.sample_payload(annotator_id, queue_name, index)
                return self._json({"ok": True, "data": data})
            if path == "/api/export":
                annotator_id = safe_annotator_id(self._query_param(parsed.query, "annotator_id"))
                with self.app.lock:
                    export_path = self.app._ensure_excel_workbook(annotator_id)
                filename = f"{annotator_id}.xlsx"
                return self._serve_file(export_path, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", download_name=filename)
            return self._json_error(HTTPStatus.NOT_FOUND, "Not found")
        except IndexError:
            return self._json_error(HTTPStatus.NOT_FOUND, "Sample not found")
        except ValueError as exc:
            return self._json_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception:
            return self._json_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Internal server error")

    def do_POST(self) -> None:
        try:
            parsed = urlparse(self.path)
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                return self._json_error(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required")
            length = int(raw_length)
            if length < 0 or length > MAX_REQUEST_BYTES:
                return self._json_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is too large")
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if not isinstance(payload, dict):
                return self._json_error(HTTPStatus.BAD_REQUEST, "JSON body must be an object")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return self._json_error(HTTPStatus.BAD_REQUEST, "Invalid JSON body")
        try:
            if parsed.path == "/api/save-draft":
                with self.app.lock:
                    result = self.app.save_draft(payload)
                return self._json(result)
            if parsed.path == "/api/submit":
                with self.app.lock:
                    result = self.app.submit(payload)
                return self._json(result)
            return self._json_error(HTTPStatus.NOT_FOUND, "Not found")
        except ValueError as exc:
            return self._json_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception:
            return self._json_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Internal server error")

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _query_param(self, query: str, key: str) -> str:
        params = parse_qs(query)
        return (params.get(key) or [""])[0]

    def _serve_file(self, path: Path, content_type: str, download_name: str | None = None) -> None:
        if not path.exists():
            return self._json_error(HTTPStatus.NOT_FOUND, f"Missing file {path.name}")
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        if content_type.startswith("text/html"):
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; script-src 'self'; "
                "style-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
            )
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(data)

    def _json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json_error(self, status: HTTPStatus, message: str) -> None:
        self._json({"ok": False, "error": message}, status=status)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the meme annotation web UI.")
    parser.add_argument(
        "--dataset",
        default="annotation_ui/runtime_dataset.json",
        help="Path to the annotation dataset JSON (built automatically when absent).",
    )
    parser.add_argument("--assets-root", default="", help="Local asset directory used to build the dataset.")
    parser.add_argument(
        "--output-dir",
        default="annotation_ui/results",
        help="Directory to store drafts and submissions.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    dataset_path = (root / args.dataset).resolve() if not Path(args.dataset).is_absolute() else Path(args.dataset).resolve()
    if not dataset_path.exists():
        if not args.assets_root:
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}. Pass --assets-root or run "
                "scripts/build_annotation_dataset.py first."
            )
        from build_annotation_dataset import build_dataset, write_dataset
        write_dataset(build_dataset(Path(args.assets_root)), dataset_path)
    output_dir = (root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir).resolve()
    static_dir = root / "annotation_ui" / "static"

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(
            "The annotation server has no authentication and may expose local images. "
            "Bind to localhost only; use a separately authenticated reverse proxy for remote access."
        )

    app = AnnotationApp(dataset_path=dataset_path, output_dir=output_dir, static_dir=static_dir)
    server = ThreadingHTTPServer((args.host, args.port), AnnotationHandler)
    server.app = app  # type: ignore[attr-defined]

    print(f"Annotation UI running at http://{args.host}:{args.port}")
    print(f"Dataset: {dataset_path}")
    print(f"Results: {output_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
