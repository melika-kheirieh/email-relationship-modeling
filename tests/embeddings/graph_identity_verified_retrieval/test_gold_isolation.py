"""Gold and evaluation fields must not enter runtime APIs."""

from __future__ import annotations

import pytest

from src.eligibility import is_baseline_eligible
from src.models import FORBIDDEN_EVALUATION_FIELDS, RecordEnvelope, parse_runtime_record
from src.walk import walk

from tests.embeddings.graph_identity_verified_retrieval.fixtures import envelope


def test_parse_runtime_record_rejects_gold_label() -> None:
    payload = {
        "record_id": "impl-test-q",
        "organization_id": "o",
        "account_id": "a",
        "entity_ids": ["e"],
        "participant_ids": [],
        "event_date": "2026-06-01",
        "text": "hello",
        "gold_label": "DUPLICATE",
    }
    with pytest.raises(ValueError, match="evaluation-only"):
        parse_runtime_record(payload)


def test_record_envelope_rejects_gold_kwargs() -> None:
    with pytest.raises(TypeError):
        RecordEnvelope(
            record_id="impl-test-q",
            organization_id="o",
            account_id="a",
            entity_ids=frozenset({"e"}),
            participant_ids=frozenset(),
            event_date=__import__("datetime").date(2026, 6, 1),
            text="hello",
            gold_label="DUPLICATE",  # type: ignore[call-arg]
        )


def test_forbidden_evaluation_fields_include_required_names() -> None:
    assert "gold_label" in FORBIDDEN_EVALUATION_FIELDS
    assert "category" in FORBIDDEN_EVALUATION_FIELDS
    assert "dangerous_flag" in FORBIDDEN_EVALUATION_FIELDS
    assert "MATCH_NO_MATCH" in FORBIDDEN_EVALUATION_FIELDS
    assert "hard_semantic_category" in FORBIDDEN_EVALUATION_FIELDS


def test_eligibility_rejects_gold_kwargs() -> None:
    query = envelope("impl-test-q", "q")
    cand = envelope("impl-test-c", "c")
    with pytest.raises(ValueError, match="evaluation-only"):
        is_baseline_eligible(query, cand, category="lexical_duplicate")


def test_walk_rejects_gold_kwargs() -> None:
    query = envelope("impl-test-q", "q")
    cand = envelope("impl-test-c", "c")
    with pytest.raises(ValueError, match="evaluation-only"):
        walk(query, [cand], dangerous_flag=True)


def test_parse_runtime_record_rejects_match_no_match_and_category() -> None:
    base = {
        "record_id": "impl-test-q",
        "organization_id": "o",
        "account_id": "a",
        "entity_ids": ["e"],
        "participant_ids": [],
        "event_date": "2026-06-01",
        "text": "hello",
    }
    with pytest.raises(ValueError, match="evaluation-only"):
        parse_runtime_record({**base, "MATCH_NO_MATCH": "MATCH"})
    with pytest.raises(ValueError, match="evaluation-only"):
        parse_runtime_record({**base, "category": "lexical_duplicate"})
    with pytest.raises(ValueError, match="evaluation-only"):
        parse_runtime_record({**base, "hard_semantic_category": "near"})
