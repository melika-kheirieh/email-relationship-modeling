"""Eligibility: baseline vs graph/identity scope. Implementation fixtures only."""

from __future__ import annotations

from datetime import date

from src.eligibility import is_baseline_eligible, is_graph_eligible

from tests.embeddings.graph_identity_verified_retrieval.fixtures import envelope


def test_baseline_same_org_account_window_union_overlap_passes() -> None:
    query = envelope("impl-test-q", "query", t_min=date(2026, 1, 1), t_max=date(2026, 12, 31))
    cand = envelope("impl-test-c", "cand")
    assert is_baseline_eligible(query, cand) is True


def test_wrong_org_fails() -> None:
    query = envelope("impl-test-q", "query")
    cand = envelope("impl-test-c", "cand", org="other")
    assert is_baseline_eligible(query, cand) is False


def test_wrong_account_fails() -> None:
    query = envelope("impl-test-q", "query")
    cand = envelope("impl-test-c", "cand", account="other")
    assert is_baseline_eligible(query, cand) is False


def test_outside_window_fails() -> None:
    query = envelope("impl-test-q", "query", t_min=date(2026, 1, 1), t_max=date(2026, 3, 1))
    cand = envelope("impl-test-c", "cand", event_date=date(2026, 8, 1))
    assert is_baseline_eligible(query, cand) is False


def test_no_union_overlap_fails() -> None:
    query = envelope("impl-test-q", "query", entity="e1", participants=frozenset({"p1"}))
    cand = envelope("impl-test-c", "cand", entity="e2", participants=frozenset({"p2"}))
    assert is_baseline_eligible(query, cand) is False


def test_participant_only_overlap_passes_baseline_fails_graph() -> None:
    query = envelope("impl-test-q", "query", entity="e1", participants=frozenset({"p1"}))
    cand = envelope("impl-test-c", "cand", entity="e2", participants=frozenset({"p1"}))
    assert is_baseline_eligible(query, cand) is True
    assert is_graph_eligible(query, cand) is False


def test_entity_overlap_passes_graph() -> None:
    query = envelope("impl-test-q", "query", entity="e1")
    cand = envelope("impl-test-c", "cand", entity="e1")
    assert is_graph_eligible(query, cand) is True


def test_known_unequal_namespace_fails_graph() -> None:
    query = envelope("impl-test-q", "query", instrument_namespace="ticket")
    cand = envelope("impl-test-c", "cand", instrument_namespace="order")
    assert is_baseline_eligible(query, cand) is True
    assert is_graph_eligible(query, cand) is False


def test_unknown_namespace_does_not_fail_graph() -> None:
    query = envelope("impl-test-q", "query", instrument_namespace="ticket")
    cand = envelope("impl-test-c", "cand", instrument_namespace=None)
    assert is_graph_eligible(query, cand) is True
    both_unknown = envelope("impl-test-c2", "cand", instrument_namespace="UNKNOWN")
    assert is_graph_eligible(query, both_unknown) is True


def test_known_unequal_envelope_series_fails_graph() -> None:
    query = envelope("impl-test-q", "query", event_series_id="WEEKLY")
    cand = envelope("impl-test-c", "cand", event_series_id="MONTHLY")
    assert is_graph_eligible(query, cand) is False


def test_unknown_envelope_series_does_not_fail_graph() -> None:
    query = envelope("impl-test-q", "query", event_series_id="WEEKLY")
    cand = envelope("impl-test-c", "cand", event_series_id=None)
    assert is_graph_eligible(query, cand) is True


def test_instance_difference_does_not_eligibility_exclude() -> None:
    query = envelope("impl-test-q", "query instance 1", event_series_id="WEEKLY")
    cand = envelope("impl-test-c", "cand instance 2", event_series_id="WEEKLY")
    assert is_graph_eligible(query, cand) is True


def test_superseded_current_does_not_eligibility_exclude() -> None:
    query = envelope("impl-test-q", "currently valid", validity_state="current")
    cand = envelope("impl-test-c", "superseded", validity_state="superseded")
    assert is_graph_eligible(query, cand) is True


def test_thread_mismatch_does_not_eligibility_exclude() -> None:
    query = envelope("impl-test-q", "query", thread_id="th-a")
    cand = envelope("impl-test-c", "cand", thread_id="th-b")
    assert is_graph_eligible(query, cand) is True


def test_same_record_id_excluded() -> None:
    query = envelope("impl-test-q", "query")
    assert is_baseline_eligible(query, query) is False
