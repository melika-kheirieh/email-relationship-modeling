"""Frozen deterministic eligibility. Envelope metadata only."""

from __future__ import annotations

from collections.abc import Sequence

from .models import RecordEnvelope, reject_evaluation_kwargs


def is_eligible(query: RecordEnvelope, candidate: RecordEnvelope, **kwargs: object) -> bool:
    reject_evaluation_kwargs(kwargs)
    if candidate.record_id == query.record_id:
        return False
    if candidate.organization_id != query.organization_id:
        return False
    if candidate.account_id != query.account_id:
        return False
    if query.t_min is None or query.t_max is None:
        return False
    if not (query.t_min <= candidate.event_date <= query.t_max):
        return False
    query_union = query.entity_ids | query.participant_ids
    candidate_union = candidate.entity_ids | candidate.participant_ids
    return bool(query_union & candidate_union)


def eligibility_pool(
    query: RecordEnvelope,
    records: Sequence[RecordEnvelope],
    **kwargs: object,
) -> list[RecordEnvelope]:
    reject_evaluation_kwargs(kwargs)
    return [record for record in records if is_eligible(query, record)]
