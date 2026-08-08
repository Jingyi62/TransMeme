"""The public result package contains only the M output bundle."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_m_bundle_scope_and_counts():
    manifest = load("m_transmeme_1000/manifest.json")
    records = load("m_transmeme_1000/records.json")
    assert manifest["method"] == "M"
    assert manifest["total_outputs"] == len(records) == 1000
    assert manifest["directions"] == {"ch_to_en": 500, "en_to_zh": 500}
