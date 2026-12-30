"""Conservative extraction tests. Implementation fixtures, not benchmark data."""

from __future__ import annotations

from src.extraction import extract_slots
from src.normalization import normalize_slots

from tests.embeddings.hybrid.fixtures import IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True


def test_explicit_event_id_evt_prefix() -> None:
    slots = normalize_slots(extract_slots("Record event-id EVT-123 was filed."))
    assert slots.explicit_event_id.known_value() == "EVT-123"


def test_conflicting_event_ids_are_unknown() -> None:
    slots = extract_slots("event-id EVT-123 versus event-id EVT-124")
    assert not slots.explicit_event_id.is_known


def test_bare_digits_are_not_identifiers() -> None:
    slots = extract_slots("Please review item 441 in the packet.")
    assert not slots.instrument_id.is_known
    assert not slots.explicit_event_id.is_known


def test_ticket_and_po_types() -> None:
    ticket = normalize_slots(extract_slots("Opened ticket T-9182 today."))
    assert ticket.instrument_id.known_value() == "T-9182"
    assert ticket.instrument_type.known_value() == "ticket"
    order = normalize_slots(extract_slots("PO-44019 was approved."))
    assert order.instrument_id.known_value() == "PO-44019"
    assert order.instrument_type.known_value() == "order"


def test_stable_event_anchor_is_narrow() -> None:
    code = normalize_slots(extract_slots("Use OPS-GL-04 as the tracking code."))
    assert code.stable_event_anchor.known_value() == "OPS-GL-04"
    cue = normalize_slots(extract_slots("anchor: DECISION-99A is listed."))
    assert cue.stable_event_anchor.known_value() == "DECISION-99A"
    phrase = extract_slots("The weekly pricing review seems to identify the same event.")
    assert not phrase.stable_event_anchor.is_known


def test_series_only_from_series_token() -> None:
    known = normalize_slots(extract_slots("This belongs to series ABC instance 4."))
    assert known.event_series_id.known_value() == "ABC"
    assert known.instance_key.known_value() == 4
    inferred = extract_slots("The weekly meeting will happen again.")
    assert not inferred.event_series_id.is_known
    assert not inferred.instance_key.is_known


def test_deadline_role_not_generic_date() -> None:
    due = normalize_slots(extract_slots("The filing is due 12 June 2026."))
    assert due.deadline.known_value() is not None
    mentioned = extract_slots("We talked on 12 June 2026 about the filing.")
    assert not mentioned.deadline.is_known


def test_amount_requires_currency() -> None:
    known = normalize_slots(extract_slots("The price is USD 1,000."))
    assert known.amount_minor.known_value() == 100000
    assert known.currency.known_value() == "USD"
    bare = extract_slots("The total is 1000 without a currency.")
    assert not bare.amount.is_known


def test_percentage_role_unknown_without_cue() -> None:
    role = normalize_slots(extract_slots("The discount 5.5% was noted."))
    assert role.percentage.is_known
    assert role.percentage_role.known_value() == "discount"
    bare = normalize_slots(extract_slots("The note mentions 5.5%."))
    assert bare.percentage.is_known
    assert not bare.percentage_role.is_known


def test_quantity_needs_unit() -> None:
    known = normalize_slots(extract_slots("Print 1,000 copies."))
    assert known.quantity.is_known
    assert known.unit.known_value() == "copy"
    bare = extract_slots("There are 1000 remaining.")
    assert not bare.quantity.is_known


def test_version_needs_cue() -> None:
    known = normalize_slots(extract_slots("This is version 2 of the offer."))
    assert known.version.known_value() == 2
    bare = extract_slots("There are 2 remaining seats.")
    assert not bare.version.is_known


def test_event_type_collision_is_unknown() -> None:
    one = extract_slots("The approval was recorded.")
    assert one.event_type.known_value() == "approval"
    both = extract_slots("The approval included a refund.")
    assert not both.event_type.is_known


def test_validity_state_explicit_only() -> None:
    reversed_slot = extract_slots("This is a reversal of the earlier note.")
    assert reversed_slot.validity_state.known_value() == "reversed"
    superseded = extract_slots("The earlier note is superseded.")
    assert superseded.validity_state.known_value() == "superseded"
    both = extract_slots("The reversal superseded the prior note.")
    assert not both.validity_state.is_known
    dated = extract_slots("The note is from 12 June 2026.")
    assert not dated.validity_state.is_known
