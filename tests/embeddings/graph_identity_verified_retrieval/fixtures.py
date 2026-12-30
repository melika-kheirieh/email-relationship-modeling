"""Implementation-only fixtures. Not benchmark families. IDs use impl-test- / adv-test-."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from tests.helpers.embeddings.graph_identity_hybrid import activate_src

activate_src()

from src.models import ExtractedSlots, Maybe, NormalizedSlots, RecordEnvelope, reject_evaluation_kwargs

IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK = True


def envelope(
    record_id: str,
    text: str,
    *,
    org: str = "org-1",
    account: str = "acct-1",
    entity: str | None = "entity-1",
    entities: frozenset[str] | None = None,
    participants: frozenset[str] | None = None,
    event_date: date | None = None,
    t_min: date | None = date(2026, 1, 1),
    t_max: date | None = date(2026, 12, 31),
    instrument_namespace: str | None = None,
    event_series_id: str | None = None,
    validity_state: str | None = None,
    thread_id: str | None = None,
    explicit_references: frozenset[str] | None = None,
    **kwargs: object,
) -> RecordEnvelope:
    reject_evaluation_kwargs(kwargs)
    entity_ids = entities if entities is not None else (frozenset({entity}) if entity else frozenset())
    return RecordEnvelope(
        record_id=record_id,
        organization_id=org,
        account_id=account,
        entity_ids=entity_ids,
        participant_ids=participants if participants is not None else frozenset(),
        event_date=event_date or date(2026, 6, 1),
        text=text,
        t_min=t_min,
        t_max=t_max,
        instrument_namespace=instrument_namespace,
        event_series_id=event_series_id,
        validity_state=validity_state,
        thread_id=thread_id,
        explicit_references=explicit_references or frozenset(),
    )


def empty_extracted() -> ExtractedSlots:
    unknown = Maybe.unknown()
    return ExtractedSlots(
        explicit_event_id=unknown,
        instrument_id=unknown,
        instrument_type=unknown,
        stable_event_anchor=unknown,
        event_series_id=unknown,
        instance_key=unknown,
        occurrence_date=unknown,
        deadline=unknown,
        amount=unknown,
        currency=unknown,
        amount_role=unknown,
        percentage=unknown,
        percentage_role=unknown,
        quantity=unknown,
        unit=unknown,
        version=unknown,
        event_type=unknown,
        validity_state=unknown,
    )


def nslots(**kwargs: object) -> NormalizedSlots:
    reject_evaluation_kwargs({k: v for k, v in kwargs.items() if k in {"gold_label", "category", "dangerous_flag"}})
    unknown = Maybe.unknown()
    fields = {
        "explicit_event_id": unknown,
        "instrument_id": unknown,
        "instrument_type": unknown,
        "stable_event_anchor": unknown,
        "event_series_id": unknown,
        "instance_key": unknown,
        "occurrence_date": unknown,
        "deadline": unknown,
        "amount_minor": unknown,
        "currency": unknown,
        "amount_role": unknown,
        "percentage": unknown,
        "percentage_role": unknown,
        "quantity": unknown,
        "unit": unknown,
        "version": unknown,
        "event_type": unknown,
        "validity_state": unknown,
    }
    for key, value in kwargs.items():
        if key not in fields:
            raise TypeError(f"unknown normalized slot: {key}")
        if isinstance(value, Maybe):
            fields[key] = value
        else:
            fields[key] = Maybe.known(value)
    return NormalizedSlots(**fields)


def known_date(year: int, month: int, day: int) -> Maybe[date]:
    return Maybe.known(date(year, month, day))


def known_decimal(text: str) -> Maybe[Decimal]:
    return Maybe.known(Decimal(text))
