"""Protocol integrity and gold-isolation tests."""

from __future__ import annotations

import ast
import hashlib
from datetime import date

import pytest

from src import EXPECTED_PROTOCOL_SHA256, IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK
from src.models import FORBIDDEN_EVALUATION_FIELDS, RecordEnvelope, parse_runtime_record

from tests.helpers.embeddings.hybrid_vsd import EXPERIMENT, PROTOCOL_JSON, PROTOCOL_SHA256_TXT, SRC

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True

FORBIDDEN_IMPORTS = {"torch", "transformers", "huggingface_hub", "sentence_transformers"}


def test_protocol_sha256_unchanged() -> None:
    digest = hashlib.sha256(PROTOCOL_JSON.read_bytes()).hexdigest()
    assert digest == EXPECTED_PROTOCOL_SHA256
    listed = PROTOCOL_SHA256_TXT.read_text(encoding="utf-8").split()[0]
    assert listed == EXPECTED_PROTOCOL_SHA256


def test_src_does_not_import_model_stacks() -> None:
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        assert names.isdisjoint(FORBIDDEN_IMPORTS), path


def test_record_envelope_rejects_gold_kwargs() -> None:
    with pytest.raises(TypeError):
        RecordEnvelope(
            record_id="q",
            organization_id="o",
            account_id="a",
            entity_ids=frozenset({"e"}),
            participant_ids=frozenset(),
            event_date=date(2026, 6, 1),
            text="text",
            gold_label="DUPLICATE",  # type: ignore[call-arg]
        )


def test_parse_runtime_record_rejects_evaluation_fields() -> None:
    base = {
        "record_id": "q",
        "organization_id": "o",
        "account_id": "a",
        "entity_ids": ["e"],
        "participant_ids": [],
        "event_date": "2026-06-01",
        "text": "hello",
    }
    for field in ("gold_label", "category", "dangerous_flag", "gold_slots", "expected_duplicate_id"):
        with pytest.raises(ValueError, match="evaluation-only"):
            parse_runtime_record({**base, field: "nope"})
    assert "gold_label" in FORBIDDEN_EVALUATION_FIELDS


def test_parse_runtime_record_accepts_envelope_only() -> None:
    record = parse_runtime_record(
        {
            "record_id": "q",
            "organization_id": "o",
            "account_id": "a",
            "entity_ids": ["e"],
            "participant_ids": [],
            "event_date": "2026-06-01",
            "text": "hello",
            "t_min": "2026-01-01",
            "t_max": "2026-12-31",
        }
    )
    assert record.record_id == "q"
    assert record.event_date.isoformat() == "2026-06-01"


def test_experiment_tree_has_no_legacy_benchmark_filenames() -> None:
    """This experiment uses runtime.jsonl/gold.jsonl, not families.json/labels.jsonl."""
    assert not any(EXPERIMENT.rglob("families.json"))
    assert not any(EXPERIMENT.rglob("labels.jsonl"))
    data_dir = EXPERIMENT / "data"
    assert (data_dir / "development" / "runtime.jsonl").is_file()
    assert (data_dir / "final" / "runtime.jsonl").is_file()
