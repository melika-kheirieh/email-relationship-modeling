"""Graph context tie-breaks. Applied only after equal retrieval scores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

from .models import RecordEnvelope, envelope_value_is_known, reject_evaluation_kwargs


def _same_known(left: str | None, right: str | None) -> bool:
    return envelope_value_is_known(left) and envelope_value_is_known(right) and left == right


def graph_tie_tuple(query: RecordEnvelope, candidate: RecordEnvelope) -> tuple:
    refs = len(query.explicit_references & candidate.explicit_references)
    thread = 1 if _same_known(query.thread_id, candidate.thread_id) else 0
    series = 1 if _same_known(query.event_series_id, candidate.event_series_id) else 0
    participants = len(query.participant_ids & candidate.participant_ids)
    date_diff = abs((candidate.event_date - query.event_date).days)
    return (-refs, -thread, -series, -participants, date_diff, candidate.record_id)


def sort_key(
    query: RecordEnvelope,
    candidate: RecordEnvelope,
    score: float,
    *,
    use_graph_ties: bool,
) -> tuple:
    if use_graph_ties:
        return (-score, *graph_tie_tuple(query, candidate))
    return (-score, candidate.record_id)


def rank_by_scores(
    query: RecordEnvelope,
    pool: Sequence[RecordEnvelope],
    scores: Mapping[str, float],
    *,
    use_graph_ties: bool,
    **kwargs: object,
) -> list[str]:
    reject_evaluation_kwargs(kwargs)
    keyed: list[tuple[tuple, str]] = []
    for record in pool:
        score = float(scores.get(record.record_id, 0.0))
        keyed.append((sort_key(query, record, score, use_graph_ties=use_graph_ties), record.record_id))
    keyed.sort(key=lambda item: item[0])
    return [record_id for _, record_id in keyed]


def dates_equal_or_none(left: date, right: date) -> bool:
    return left == right
