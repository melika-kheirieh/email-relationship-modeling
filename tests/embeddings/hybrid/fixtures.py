"""Minimal contract fixtures. NOT scientific benchmark data.

IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK = True

Future benchmark generation must not copy these texts verbatim.
"""

from __future__ import annotations

from datetime import date

from tests.helpers.embeddings.hybrid_vsd import activate_src

activate_src()

from src.models import RecordEnvelope

IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK = True


def envelope(
    record_id: str,
    text: str,
    *,
    entity: str = "entity-1",
    entities: set[str] | None = None,
    participants: set[str] | None = None,
    org: str = "org-1",
    account: str = "acct-1",
    event_date: date = date(2026, 6, 1),
    t_min: date | None = date(2026, 1, 1),
    t_max: date | None = date(2026, 12, 31),
) -> RecordEnvelope:
    return RecordEnvelope(
        record_id=record_id,
        organization_id=org,
        account_id=account,
        entity_ids=frozenset(entities if entities is not None else {entity}),
        participant_ids=frozenset(participants or set()),
        event_date=event_date,
        text=text,
        t_min=t_min,
        t_max=t_max,
    )
