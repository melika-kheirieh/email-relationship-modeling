"""REVIEW cues, walk order, ACCEPT/REVIEW/ABSTAIN family dispositions."""

from __future__ import annotations

from datetime import date

import pytest

from src.models import CandidateAction, FamilyDecision, VerifierState
from src.verification import verify
from src.walk import walk

from tests.embeddings.graph_identity_verified_retrieval.fixtures import envelope, nslots


def test_one_material_cue_not_review() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e1")
    q = nslots(deadline=date(2026, 6, 12))
    c = nslots(deadline=date(2026, 6, 12))
    result = verify(query, cand, q, c)
    assert result.review_worthy is False
    assert result.review_cues == ("M1",)


def test_amount_plus_deadline_review_not_accept() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e1")
    q = nslots(deadline=date(2026, 6, 12), amount_minor=50000, currency="USD")
    c = nslots(deadline=date(2026, 6, 12), amount_minor=50000, currency="USD")
    result = verify(query, cand, q, c)
    assert result.accepts is False
    assert result.review_worthy is True


def test_same_series_plus_one_material_review() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e1")
    q = nslots(event_series_id="WEEKLY", deadline=date(2026, 6, 12))
    c = nslots(event_series_id="WEEKLY", deadline=date(2026, 6, 12))
    result = verify(query, cand, q, c)
    assert result.review_worthy is True
    assert "SERIES" in result.review_cues
    assert "M1" in result.review_cues


def test_thread_plus_refs_review() -> None:
    query = envelope(
        "impl-test-q",
        "q",
        entity="e1",
        thread_id="th-1",
        explicit_references=frozenset({"doc-1"}),
    )
    cand = envelope(
        "impl-test-c",
        "c",
        entity="e1",
        thread_id="th-1",
        explicit_references=frozenset({"doc-1"}),
    )
    result = verify(query, cand, nslots(), nslots())
    assert result.review_worthy is True
    assert set(result.review_cues) == {"THREAD", "REFS"}


def test_same_cue_type_twice_counts_once() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e1")
    q = nslots(deadline=date(2026, 6, 12))
    c = nslots(deadline=date(2026, 6, 12))
    assert verify(query, cand, q, c).review_cues.count("M1") == 1


def test_unknown_cannot_contribute_review_cue() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e1")
    q = nslots(deadline=date(2026, 6, 12))
    c = nslots()
    result = verify(query, cand, q, c)
    assert result.review_cues == ()
    assert result.review_worthy is False


def test_review_does_not_depend_on_cosine() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e1")
    q = nslots(deadline=date(2026, 6, 12), amount_minor=50000, currency="USD")
    c = nslots(deadline=date(2026, 6, 12), amount_minor=50000, currency="USD")
    result = verify(query, cand, q, c)
    assert result.review_worthy is True
    assert not hasattr(result, "cosine")
    with pytest.raises(TypeError):
        verify(query, cand, q, c, cosine=0.99)  # type: ignore[call-arg]


def test_hard_contradiction_blocks_review() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e1")
    q = nslots(deadline=date(2026, 6, 12), amount_minor=1, currency="USD")
    c = nslots(deadline=date(2026, 6, 19), amount_minor=1, currency="USD")
    result = verify(query, cand, q, c)
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert result.review_worthy is False


def test_accept_not_downgraded_to_review() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e1")
    q = nslots(explicit_event_id="EVT-1", deadline=date(2026, 6, 12), amount_minor=1, currency="USD")
    c = nslots(explicit_event_id="EVT-1", deadline=date(2026, 6, 12), amount_minor=1, currency="USD")
    result = verify(query, cand, q, c)
    assert result.accepts is True
    assert result.review_worthy is False


def test_walk_hard_conflict_then_accept() -> None:
    query = envelope("impl-test-q", "Payment due 12 June 2026. EVT-100 remains.", entity="e1")
    conflict = envelope("impl-test-c1", "Payment due 19 June 2026.", entity="e1")
    gold = envelope("impl-test-c2", "Confirmed EVT-100 for the same entity.", entity="e1")
    result = walk(query, [conflict, gold])
    assert result.decision is FamilyDecision.ACCEPT
    assert result.accepted_record_id == "impl-test-c2"
    assert result.inspections[0].action is CandidateAction.REJECT_CONTRADICTION


def test_walk_review_then_accept() -> None:
    query = envelope(
        "impl-test-q",
        "Payment due 12 June 2026. The price is USD 1000. EVT-200 confirmed.",
        entity="e1",
    )
    review = envelope(
        "impl-test-c1",
        "Payment due 12 June 2026. The price is USD 1000.",
        entity="e1",
    )
    gold = envelope("impl-test-c2", "Record EVT-200 is filed.", entity="e1")
    result = walk(query, [review, gold])
    assert result.decision is FamilyDecision.ACCEPT
    assert result.accepted_record_id == "impl-test-c2"
    assert result.inspections[0].action is CandidateAction.RECORD_REVIEW


def test_walk_multiple_review_no_accept() -> None:
    query = envelope(
        "impl-test-q",
        "Payment due 12 June 2026. The price is USD 1000.",
        entity="e1",
        thread_id="th-1",
        explicit_references=frozenset({"r1"}),
    )
    a = envelope(
        "impl-test-c1",
        "Payment due 12 June 2026. The price is USD 1000.",
        entity="e1",
    )
    b = envelope(
        "impl-test-c2",
        "unrelated prose",
        entity="e1",
        thread_id="th-1",
        explicit_references=frozenset({"r1"}),
    )
    result = walk(query, [a, b])
    assert result.decision is FamilyDecision.REVIEW
    assert result.review_record_ids[0] == "impl-test-c1"
    assert result.primary_review_record_id == "impl-test-c1"


def test_walk_abstain() -> None:
    query = envelope("impl-test-q", "hello world", entity="e1")
    cand = envelope("impl-test-c", "completely different wording", entity="e1")
    result = walk(query, [cand])
    assert result.decision is FamilyDecision.ABSTAIN
    assert result.accepted_record_id is None


def test_first_accept_stops_walk() -> None:
    query = envelope("impl-test-q", "EVT-300 is closed.", entity="e1")
    first = envelope("impl-test-c1", "See EVT-300 again.", entity="e1")
    second = envelope("impl-test-c2", "See EVT-300 also.", entity="e1")
    result = walk(query, [first, second])
    assert result.accepted_record_id == "impl-test-c1"
    assert len(result.inspections) == 1


def test_inspection_count_never_exceeds_3() -> None:
    query = envelope("impl-test-q", "hello", entity="e1")
    cands = [envelope(f"impl-test-c{i}", f"text {i}", entity="e1") for i in range(5)]
    result = walk(query, cands, inspection_k=3)
    assert len(result.inspections) <= 3
