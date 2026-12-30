"""Baseline and graph/identity eligibility. Envelope metadata only."""

from __future__ import annotations

from collections.abc import Sequence

from .models import RecordEnvelope, envelope_value_is_known, reject_evaluation_kwargs

SCOPE_BASELINE = "baseline"
SCOPE_GRAPH = "graph_identity"


def is_baseline_eligible(query: RecordEnvelope, candidate: RecordEnvelope, **kwargs: object) -> bool:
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


def is_graph_eligible(query: RecordEnvelope, candidate: RecordEnvelope, **kwargs: object) -> bool:
    reject_evaluation_kwargs(kwargs)
    if not is_baseline_eligible(query, candidate):
        return False
    if not (query.entity_ids & candidate.entity_ids):
        return False
    if envelope_value_is_known(query.instrument_namespace) and envelope_value_is_known(
        candidate.instrument_namespace
    ):
        if query.instrument_namespace != candidate.instrument_namespace:
            return False
    if envelope_value_is_known(query.event_series_id) and envelope_value_is_known(candidate.event_series_id):
        if query.event_series_id != candidate.event_series_id:
            return False
    return True


def is_eligible(
    query: RecordEnvelope,
    candidate: RecordEnvelope,
    *,
    scope: str = SCOPE_BASELINE,
    **kwargs: object,
) -> bool:
    reject_evaluation_kwargs(kwargs)
    if scope == SCOPE_GRAPH:
        return is_graph_eligible(query, candidate)
    if scope == SCOPE_BASELINE:
        return is_baseline_eligible(query, candidate)
    raise ValueError(f"unknown eligibility scope: {scope}")


def eligibility_pool(
    query: RecordEnvelope,
    records: Sequence[RecordEnvelope],
    *,
    scope: str = SCOPE_BASELINE,
    **kwargs: object,
) -> list[RecordEnvelope]:
    reject_evaluation_kwargs(kwargs)
    return [record for record in records if is_eligible(query, record, scope=scope)]
