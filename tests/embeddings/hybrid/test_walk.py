"""Candidate walk tests. Implementation fixtures, not benchmark data."""

from __future__ import annotations

from src.models import CandidateAction, FamilyDecision
from src.walk import walk

from tests.embeddings.hybrid.fixtures import IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK, envelope

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True


def test_contradiction_then_valid_accepts_second() -> None:
    query = envelope("q", "Filed event-id EVT-123.")
    wrong = envelope("c1", "Filed event-id EVT-124.")
    gold = envelope("c2", "Recorded event-id EVT-123.")
    result = walk(query, [wrong, gold])
    assert result.decision is FamilyDecision.ACCEPT_VERIFIED_DUPLICATE
    assert result.accepted_record_id == "c2"
    assert result.inspections[0].action is CandidateAction.REJECT_CONTRADICTION


def test_insufficient_then_valid_accepts_second() -> None:
    query = envelope("q", "Filed event-id EVT-123. Also a discount 5.5%.")
    weak = envelope("c1", "The discount 5.5% was mentioned.")
    gold = envelope("c2", "Recorded event-id EVT-123.")
    result = walk(query, [weak, gold])
    assert result.accepted_record_id == "c2"
    assert result.inspections[0].action is CandidateAction.CONTINUE_INSUFFICIENT


def test_all_insufficient_abstains() -> None:
    query = envelope("q", "The discount 5.5% applies.")
    result = walk(query, [envelope("c1", "The discount 5.5% applies."), envelope("c2", "ordinary note")])
    assert result.decision is FamilyDecision.ABSTAIN
    assert result.accepted_record_id is None


def test_all_contradict_abstains() -> None:
    query = envelope("q", "Filed event-id EVT-123.")
    result = walk(
        query,
        [envelope("c1", "Filed event-id EVT-124."), envelope("c2", "Filed event-id EVT-125.")],
    )
    assert result.decision is FamilyDecision.ABSTAIN
    assert all(item.action is CandidateAction.REJECT_CONTRADICTION for item in result.inspections)


def test_multiple_verifiable_accepts_first_only() -> None:
    query = envelope("q", "Filed event-id EVT-123.")
    first = envelope("c1", "Recorded event-id EVT-123.")
    second = envelope("c2", "Also event-id EVT-123.")
    result = walk(query, [first, second])
    assert result.accepted_record_id == "c1"
    assert len(result.inspections) == 1
