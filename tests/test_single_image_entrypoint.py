"""Tests for the public single-image entrypoint."""

from argparse import Namespace
import os

import pytest


def test_api_base_rejects_embedded_credentials():
    from scripts.transcreate_image import _normalize_api_base
    with pytest.raises(RuntimeError, match="must not contain credentials"):
        _normalize_api_base("https://user:secret@example.test/v1")


def test_system_mapping_sets_public_workflow(monkeypatch):
    from scripts.transcreate_image import _configure_system
    args = Namespace(rewriter_api_base=None, rewriter_model=None, output_dir=None)
    _configure_system("baseline", args)
    assert os.environ["REWRITER_VARIANT"] == "a1"


def test_preflight_requires_served_model(monkeypatch):
    from scripts.transcreate_image import _preflight_rewriter

    class Response:
        def raise_for_status(self): return None
        def json(self): return {"data": [{"id": "other-model"}]}

    monkeypatch.setattr("requests.get", lambda *args, **kwargs: Response())
    with pytest.raises(RuntimeError, match="is not served"):
        _preflight_rewriter(Namespace(rewriter_api_base="http://127.0.0.1:8000/v1", rewriter_api_key="", rewriter_model="missing", rewriter_variant="a1"))
