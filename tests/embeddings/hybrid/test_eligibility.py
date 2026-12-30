"""Eligibility clause tests. Implementation fixtures, not benchmark data."""

from __future__ import annotations

from datetime import date

from src.eligibility import is_eligible

from tests.embeddings.hybrid.fixtures import IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK, envelope

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True

QUERY = envelope("q", "query text")


def test_same_record_id_excluded() -> None:
    assert is_eligible(QUERY, envelope("q", "other")) is False


def test_organization_must_match() -> None:
    assert is_eligible(QUERY, envelope("c", "other", org="other-org")) is False


def test_account_must_match() -> None:
    assert is_eligible(QUERY, envelope("c", "other", account="other-acct")) is False


def test_event_date_outside_window_excluded() -> None:
    outside = envelope("c", "other", event_date=date(2025, 1, 1))
    assert is_eligible(QUERY, outside) is False


def test_event_date_on_bounds_included() -> None:
    start = envelope("c", "other", event_date=date(2026, 1, 1))
    end = envelope("c2", "other", event_date=date(2026, 12, 31))
    assert is_eligible(QUERY, start)
    assert is_eligible(QUERY, end)


def test_entity_overlap_sufficient() -> None:
    cand = envelope("c", "other", entities={"entity-1", "x"})
    assert is_eligible(QUERY, cand)


def test_participant_overlap_sufficient_for_eligibility() -> None:
    query = envelope("q", "query", entities={"a"}, participants={"p1"})
    cand = envelope("c", "other", entities={"z"}, participants={"p1"})
    assert is_eligible(query, cand)


def test_no_union_overlap_excluded() -> None:
    cand = envelope("c", "other", entities={"z"}, participants={"p9"})
    assert is_eligible(QUERY, cand) is False
