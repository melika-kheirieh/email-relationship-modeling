"""Frozen deterministic-only ranker. Identifier overlap, then Jaccard."""

from __future__ import annotations

from collections.abc import Sequence

from .bm25 import tokenize
from .extraction import extract_slots
from .models import NormalizedSlots, RecordEnvelope, reject_evaluation_kwargs
from .normalization import normalize_slots


def identifier_tokens(slots: NormalizedSlots) -> frozenset[str]:
    """Identifier-like strong slots only. Material values are excluded."""
    tokens: set[str] = set()
    if slots.explicit_event_id.is_known and slots.explicit_event_id.value is not None:
        tokens.add(f"event:{slots.explicit_event_id.value}")
    if (
        slots.instrument_id.is_known
        and slots.instrument_type.is_known
        and slots.instrument_id.value is not None
        and slots.instrument_type.value is not None
    ):
        tokens.add(f"instrument:{slots.instrument_type.value}:{slots.instrument_id.value}")
    if slots.stable_event_anchor.is_known and slots.stable_event_anchor.value is not None:
        anchor = slots.stable_event_anchor.value
        if anchor != slots.explicit_event_id.known_value() and anchor != slots.instrument_id.known_value():
            tokens.add(f"anchor:{anchor}")
    return frozenset(tokens)


def token_jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    a = set(left)
    b = set(right)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def rank_deterministic(query: RecordEnvelope, pool: Sequence[RecordEnvelope], **kwargs: object) -> list[str]:
    reject_evaluation_kwargs(kwargs)
    query_ids = identifier_tokens(normalize_slots(extract_slots(query.text)))
    query_tokens = tokenize(query.text)
    scored: list[tuple[str, int, float]] = []
    for record in pool:
        slots = normalize_slots(extract_slots(record.text))
        shared = len(query_ids & identifier_tokens(slots))
        jaccard = token_jaccard(query_tokens, tokenize(record.text))
        scored.append((record.record_id, shared, jaccard))
    scored.sort(key=lambda item: (-item[1], -item[2], item[0]))
    return [record_id for record_id, _, _ in scored]
