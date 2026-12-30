"""Deterministic extraction and UNKNOWN / double-count guards."""

from __future__ import annotations

from datetime import date

import pytest

from src.extraction import extract_slots
from src.models import Presence
from src.normalization import normalize_slots


def test_explicit_event_id() -> None:
    slots = extract_slots("Please review EVT-4412 in the packet.")
    assert slots.explicit_event_id.is_known
    assert normalize_slots(slots).explicit_event_id.known_value() == "EVT-4412"


def test_typed_instrument_id() -> None:
    slots = extract_slots("Opened ticket T-9182 for the outage.")
    assert slots.instrument_type.known_value() == "ticket"
    assert normalize_slots(slots).instrument_id.known_value() == "T-9182"


def test_stable_event_anchor() -> None:
    slots = extract_slots("Decision-code OPS-GL-04 is recorded.")
    assert normalize_slots(slots).stable_event_anchor.known_value() == "OPS-GL-04"


def test_series_and_instance() -> None:
    slots = extract_slots("This is series WEEKLY instance 3 of the review.")
    norm = normalize_slots(slots)
    assert norm.event_series_id.known_value() == "WEEKLY"
    assert norm.instance_key.known_value() == 3


def test_occurrence_date() -> None:
    slots = extract_slots("The meeting occurred 12 June 2026 as planned.")
    assert normalize_slots(slots).occurrence_date.known_value() == date(2026, 6, 12)
    assert not slots.deadline.is_known


def test_deadline() -> None:
    slots = extract_slots("Payment due 12 June 2026.")
    assert normalize_slots(slots).deadline.known_value() == date(2026, 6, 12)
    assert not slots.occurrence_date.is_known


def test_amount_currency_equivalent_once() -> None:
    slots = extract_slots("The price is USD 1000 and also $1,000.")
    norm = normalize_slots(slots)
    assert norm.amount_minor.known_value() == 100000
    assert norm.currency.known_value() == "USD"
    assert norm.amount_minor.presence is Presence.KNOWN


def test_percentage_role() -> None:
    slots = extract_slots("The discount 5.50% applies.")
    norm = normalize_slots(slots)
    assert norm.percentage.is_known
    assert norm.percentage_role.known_value() == "discount"


def test_quantity_unit() -> None:
    slots = extract_slots("We licensed 1,000 copies.")
    norm = normalize_slots(slots)
    assert norm.quantity.is_known
    assert norm.unit.known_value() == "copy"


def test_version() -> None:
    slots = extract_slots("This is version 2 of the memo.")
    assert normalize_slots(slots).version.known_value() == 2


def test_validity_state_current_and_superseded() -> None:
    current = extract_slots("The record is current and currently valid.")
    assert current.validity_state.known_value() == "current"
    superseded = extract_slots("This filing is superseded by the later notice.")
    assert superseded.validity_state.known_value() == "superseded"


def test_cue_word_boundaries_do_not_create_deadline() -> None:
    slots = extract_slots("The maybe 12 June 2026 conversation continued.")
    assert not slots.deadline.is_known


def test_ambiguous_multiple_unequal_values_unknown() -> None:
    slots = extract_slots("Payment due 12 June 2026 and also due 19 June 2026.")
    assert slots.deadline.presence is Presence.AMBIGUOUS
    assert not normalize_slots(slots).deadline.is_known


def test_event_id_token_not_double_counted_as_stable_anchor() -> None:
    slots = extract_slots("event-id EVT-4412 is the only code.")
    assert slots.explicit_event_id.is_known
    assert not slots.stable_event_anchor.is_known


def test_instrument_token_not_double_counted_as_stable_anchor() -> None:
    slots = extract_slots("ticket T-9182 remains open.")
    assert slots.instrument_id.is_known
    assert not slots.stable_event_anchor.is_known


def test_gold_kwargs_rejected() -> None:
    with pytest.raises(ValueError, match="evaluation-only"):
        extract_slots("hello", gold_label="DUPLICATE")


def test_bare_event_word_is_not_event_id() -> None:
    slots = extract_slots("Please review event 12 in the packet.")
    assert not slots.explicit_event_id.is_known


def test_extraction_uses_raw_text_only() -> None:
    slots = extract_slots("The price is USD 1000.")
    assert slots.amount.is_known
    assert not hasattr(slots, "gold_label")
    assert not hasattr(slots, "category")
