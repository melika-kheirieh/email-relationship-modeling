"""Offline checks for the optional external FR/NL diagnostic preparer."""

import importlib.util
import json
import sys
import urllib.error

import pytest

from tests.helpers import ROOT

PREPARE = ROOT / "experiments" / "fr_nl_external" / "prepare.py"


@pytest.fixture
def prepare():
    spec = importlib.util.spec_from_file_location("fr_nl_prepare", PREPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unavailable_massive_is_recorded_without_losing_eurochef(prepare, tmp_path, monkeypatch):
    calls = []
    features = [
        {"name": "message", "type": {"_type": "Value", "dtype": "string"}},
        {"name": "language", "type": {"_type": "ClassLabel", "names": ["en", "fr", "nl"]}},
        {"name": "tags", "type": {"_type": "List", "feature": {"_type": "ClassLabel", "names": ["urgent"]}}},
    ]

    def fake_fetch(endpoint, params, cache_dir):
        calls.append((endpoint, params.get("dataset")))
        if params.get("dataset") == prepare.MASSIVE:
            raise urllib.error.HTTPError("https://example.invalid", 404, "Not Found", None, None)
        if endpoint == "splits":
            return {"splits": [{"config": "default", "split": "test"}]}
        rows = [{"row": {"message": f"Bericht {i}", "language": 2, "tags": [0]}} for i in range(3)]
        return {"features": features, "rows": rows, "num_rows_total": 3}

    monkeypatch.setattr(prepare, "fetch", fake_fetch)
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["prepare.py", "--output-dir", str(output), "--eurochef-per-language", "2"])

    prepare.main()

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["massive"]["status"] == "UNAVAILABLE"
    assert "404" in manifest["massive"]["reason"]
    assert not (output / "massive_email_parallel.jsonl").exists()
    assert manifest["eurochef"]["selected_by_language"] == {"French": 0, "Dutch": 2}
    assert (output / "eurochef_fr_nl.jsonl").is_file()
    assert sum(dataset == prepare.MASSIVE for _, dataset in calls) == 1


def test_permanent_client_errors_are_not_retried(prepare, monkeypatch):
    attempts = []

    def not_found(request, timeout):
        attempts.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(prepare.urllib.request, "urlopen", not_found)
    monkeypatch.setattr(prepare.time, "sleep", lambda seconds: None)

    with pytest.raises(urllib.error.HTTPError):
        prepare.fetch("rows", {"dataset": "x"}, None)
    assert len(attempts) == 1
