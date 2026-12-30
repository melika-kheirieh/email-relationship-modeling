"""V1 X1–X10, E1–E4 ACCEPT, series_unresolved, UNKNOWN, material-never-accept."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from src.models import Maybe, Presence, VerifierState
from src.verification import event_identity_anchors, series_unresolved, verify

from tests.embeddings.graph_identity_verified_retrieval.fixtures import envelope, nslots


def _pair(**shared):
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e1")
    q = nslots(**shared)
    c = nslots(**shared)
    return query, cand, q, c


def test_x1_unequal_event_ids() -> None:
    query, cand, q, c = _pair()
    q = nslots(explicit_event_id="EVT-1")
    c = nslots(explicit_event_id="EVT-2")
    result = verify(query, cand, q, c)
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "X1" in result.contradictions


def test_x2_same_type_unequal_instrument() -> None:
    query, cand, _, _ = _pair()
    q = nslots(instrument_id="T-1", instrument_type="ticket")
    c = nslots(instrument_id="T-2", instrument_type="ticket")
    assert "X2" in verify(query, cand, q, c).contradictions


def test_x3_same_series_different_instance() -> None:
    query, cand, _, _ = _pair()
    q = nslots(event_series_id="WEEKLY", instance_key=1)
    c = nslots(event_series_id="WEEKLY", instance_key=2)
    assert "X3" in verify(query, cand, q, c).contradictions


def test_x4_unequal_occurrence_dates() -> None:
    query, cand, _, _ = _pair()
    q = nslots(occurrence_date=date(2026, 6, 12))
    c = nslots(occurrence_date=date(2026, 6, 19))
    assert "X4" in verify(query, cand, q, c).contradictions


def test_x5_unequal_version() -> None:
    query, cand, _, _ = _pair()
    q = nslots(version=2)
    c = nslots(version=3)
    assert "X5" in verify(query, cand, q, c).contradictions


def test_x6_unequal_amount_currency() -> None:
    query, cand, _, _ = _pair()
    q = nslots(amount_minor=100000, currency="USD", amount_role="price")
    c = nslots(amount_minor=200000, currency="USD", amount_role="price")
    assert "X6" in verify(query, cand, q, c).contradictions


def test_x7_unequal_percentage_same_role() -> None:
    query, cand, _, _ = _pair()
    q = nslots(percentage=Decimal("0.0550"), percentage_role="discount")
    c = nslots(percentage=Decimal("0.0600"), percentage_role="discount")
    assert "X7" in verify(query, cand, q, c).contradictions


def test_x8_unequal_quantity_same_unit() -> None:
    query, cand, _, _ = _pair()
    q = nslots(quantity=Decimal("10.0000"), unit="copy")
    c = nslots(quantity=Decimal("11.0000"), unit="copy")
    assert "X8" in verify(query, cand, q, c).contradictions


def test_x9_unequal_deadline() -> None:
    query, cand, _, _ = _pair()
    q = nslots(deadline=date(2026, 6, 12))
    c = nslots(deadline=date(2026, 6, 19))
    assert "X9" in verify(query, cand, q, c).contradictions


def test_x10_current_vs_superseded() -> None:
    query, cand, _, _ = _pair()
    q = nslots(validity_state="current")
    c = nslots(validity_state="superseded")
    assert "X10" in verify(query, cand, q, c).contradictions


def test_incomparable_percentage_roles_do_not_contradict() -> None:
    query, cand, _, _ = _pair()
    q = nslots(percentage=Decimal("0.0550"), percentage_role="discount")
    c = nslots(percentage=Decimal("0.0600"), percentage_role="penalty")
    assert verify(query, cand, q, c).contradictions == ()


def test_deadline_vs_occurrence_do_not_contradict() -> None:
    query, cand, _, _ = _pair()
    q = nslots(deadline=date(2026, 6, 12))
    c = nslots(occurrence_date=date(2026, 6, 19))
    assert verify(query, cand, q, c).contradictions == ()


def test_unknown_vs_known_does_not_contradict() -> None:
    query, cand, _, _ = _pair()
    q = nslots(deadline=date(2026, 6, 12))
    c = nslots()
    assert verify(query, cand, q, c).contradictions == ()


def test_unknown_vs_unknown_does_not_agree() -> None:
    query, cand, q, c = _pair()
    result = verify(query, cand, q, c)
    assert result.event_identity_anchors == ()
    assert result.accepts is False
    assert result.review_cues == ()


def test_e1_with_entity_overlap_accepts() -> None:
    query, cand, _, _ = _pair()
    q = nslots(explicit_event_id="EVT-9")
    c = nslots(explicit_event_id="EVT-9")
    result = verify(query, cand, q, c)
    assert result.accepts is True
    assert "E1" in result.event_identity_anchors


def test_e2_with_entity_overlap_accepts() -> None:
    query, cand, _, _ = _pair()
    q = nslots(instrument_id="T-1", instrument_type="ticket")
    c = nslots(instrument_id="T-1", instrument_type="ticket")
    assert verify(query, cand, q, c).accepts is True


def test_e3_with_entity_overlap_accepts() -> None:
    query, cand, _, _ = _pair()
    q = nslots(stable_event_anchor="OPS-GL-04")
    c = nslots(stable_event_anchor="OPS-GL-04")
    assert verify(query, cand, q, c).accepts is True


def test_e4_with_entity_overlap_accepts() -> None:
    query, cand, _, _ = _pair()
    q = nslots(event_series_id="WEEKLY", instance_key=2)
    c = nslots(event_series_id="WEEKLY", instance_key=2)
    assert verify(query, cand, q, c).accepts is True


def test_e1_without_entity_overlap_does_not_accept() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e2")
    q = nslots(explicit_event_id="EVT-9")
    c = nslots(explicit_event_id="EVT-9")
    result = verify(query, cand, q, c)
    assert result.scope_compatible is False
    assert result.accepts is False
    assert "E1" in result.event_identity_anchors


def test_e2_without_entity_overlap_does_not_accept() -> None:
    query = envelope("impl-test-q", "q", entity="e1")
    cand = envelope("impl-test-c", "c", entity="e2")
    q = nslots(instrument_id="T-1", instrument_type="ticket")
    c = nslots(instrument_id="T-1", instrument_type="ticket")
    result = verify(query, cand, q, c)
    assert result.accepts is False
    assert "E2" in result.event_identity_anchors


def test_material_pair_without_e_anchor_does_not_accept() -> None:
    query, cand, _, _ = _pair()
    q = nslots(deadline=date(2026, 6, 12), amount_minor=100000, currency="USD")
    c = nslots(deadline=date(2026, 6, 12), amount_minor=100000, currency="USD")
    result = verify(query, cand, q, c)
    assert result.accepts is False
    assert result.review_worthy is True
    assert set(result.review_cues) >= {"M1", "M2"}


def test_envelope_series_alone_does_not_accept() -> None:
    query = envelope("impl-test-q", "q", entity="e1", event_series_id="WEEKLY")
    cand = envelope("impl-test-c", "c", entity="e1", event_series_id="WEEKLY")
    result = verify(query, cand, nslots(), nslots())
    assert result.accepts is False
    assert "E4" not in result.event_identity_anchors


def test_same_series_unknown_instance_no_e4() -> None:
    query, cand, _, _ = _pair()
    q = nslots(event_series_id="WEEKLY")
    c = nslots(event_series_id="WEEKLY")
    assert series_unresolved(q, c) is True
    result = verify(query, cand, q, c)
    assert "E4" not in result.event_identity_anchors
    assert result.accepts is False


def test_unresolved_series_does_not_cancel_e1() -> None:
    query, cand, _, _ = _pair()
    q = nslots(explicit_event_id="EVT-9", event_series_id="WEEKLY")
    c = nslots(explicit_event_id="EVT-9", event_series_id="WEEKLY")
    assert series_unresolved(q, c) is True
    result = verify(query, cand, q, c)
    assert result.accepts is True
    assert "E1" in result.event_identity_anchors


def test_unresolved_series_does_not_cancel_e2() -> None:
    query, cand, _, _ = _pair()
    q = nslots(instrument_id="T-1", instrument_type="ticket", event_series_id="WEEKLY")
    c = nslots(instrument_id="T-1", instrument_type="ticket", event_series_id="WEEKLY")
    assert verify(query, cand, q, c).accepts is True


def test_unresolved_series_does_not_cancel_e3() -> None:
    query, cand, _, _ = _pair()
    q = nslots(stable_event_anchor="OPS-GL-04", event_series_id="WEEKLY")
    c = nslots(stable_event_anchor="OPS-GL-04", event_series_id="WEEKLY")
    assert verify(query, cand, q, c).accepts is True


def test_ambiguous_slot_cannot_accept_or_contradict() -> None:
    query, cand, _, _ = _pair()
    q = nslots(explicit_event_id=Maybe(Presence.AMBIGUOUS, None))
    c = nslots(explicit_event_id="EVT-1")
    result = verify(query, cand, q, c)
    assert result.accepts is False
    assert result.contradictions == ()


def test_event_identity_anchor_helper() -> None:
    q = nslots(explicit_event_id="EVT-1")
    c = nslots(explicit_event_id="EVT-1")
    assert event_identity_anchors(q, c) == ["E1"]


def test_unequal_stable_anchor_is_not_an_x_clause() -> None:
    query, cand, _, _ = _pair()
    q = nslots(stable_event_anchor="OPS-GL-04")
    c = nslots(stable_event_anchor="OPS-GL-05")
    result = verify(query, cand, q, c)
    assert result.contradictions == ()
    assert result.accepts is False


def test_incomparable_units_do_not_contradict() -> None:
    query, cand, _, _ = _pair()
    q = nslots(quantity=Decimal("10.0000"), unit="copy")
    c = nslots(quantity=Decimal("10.0000"), unit="hour")
    assert verify(query, cand, q, c).contradictions == ()


def test_superseded_vs_reversed_is_not_x10() -> None:
    query, cand, _, _ = _pair()
    q = nslots(validity_state="superseded")
    c = nslots(validity_state="reversed")
    assert "X10" not in verify(query, cand, q, c).contradictions


def test_thread_alone_does_not_accept() -> None:
    query = envelope("impl-test-q", "q", entity="e1", thread_id="th-1")
    cand = envelope("impl-test-c", "c", entity="e1", thread_id="th-1")
    result = verify(query, cand, nslots(), nslots())
    assert result.accepts is False


def test_refs_alone_do_not_accept() -> None:
    query = envelope("impl-test-q", "q", entity="e1", explicit_references=frozenset({"r1"}))
    cand = envelope("impl-test-c", "c", entity="e1", explicit_references=frozenset({"r1"}))
    result = verify(query, cand, nslots(), nslots())
    assert result.accepts is False
