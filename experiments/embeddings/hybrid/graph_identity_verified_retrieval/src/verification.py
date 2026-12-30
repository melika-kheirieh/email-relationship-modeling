"""Contradiction-first verifier. Material never accepts. No cosine/BM25 evidence."""

from __future__ import annotations

from .models import (
    NormalizedSlots,
    RecordEnvelope,
    VerifierState,
    VerificationResult,
    envelope_value_is_known,
    reject_evaluation_kwargs,
)

CURRENT_VALIDITY = "current"
SUPERSEDED_OR_REVERSED = frozenset({"superseded", "reversed"})


def _known_equal(left, right) -> bool:
    if not left.is_known or not right.is_known:
        return False
    return left.value == right.value


def _known_unequal(left, right) -> bool:
    if not left.is_known or not right.is_known:
        return False
    return left.value != right.value


def entity_overlap(query: RecordEnvelope, candidate: RecordEnvelope) -> bool:
    return bool(query.entity_ids & candidate.entity_ids)


def series_unresolved(query: NormalizedSlots, candidate: NormalizedSlots) -> bool:
    if not _known_equal(query.event_series_id, candidate.event_series_id):
        return False
    if _known_equal(query.instance_key, candidate.instance_key):
        return False
    return True


def _amount_roles_comparable(query: NormalizedSlots, candidate: NormalizedSlots) -> bool:
    if query.amount_role.is_known and candidate.amount_role.is_known:
        return query.amount_role.value == candidate.amount_role.value
    return True


def contradictions(query: NormalizedSlots, candidate: NormalizedSlots) -> list[str]:
    found: list[str] = []
    if _known_unequal(query.explicit_event_id, candidate.explicit_event_id):
        found.append("X1")
    if _known_equal(query.instrument_type, candidate.instrument_type) and _known_unequal(
        query.instrument_id, candidate.instrument_id
    ):
        found.append("X2")
    if _known_equal(query.event_series_id, candidate.event_series_id) and _known_unequal(
        query.instance_key, candidate.instance_key
    ):
        found.append("X3")
    if _known_unequal(query.occurrence_date, candidate.occurrence_date):
        found.append("X4")
    if _known_unequal(query.version, candidate.version):
        found.append("X5")
    if (
        query.amount_minor.is_known
        and candidate.amount_minor.is_known
        and query.currency.is_known
        and candidate.currency.is_known
        and _amount_roles_comparable(query, candidate)
    ):
        if query.currency.value != candidate.currency.value:
            found.append("X6")
        elif query.amount_minor.value != candidate.amount_minor.value:
            found.append("X6")
    if (
        query.percentage_role.is_known
        and candidate.percentage_role.is_known
        and query.percentage_role.value == candidate.percentage_role.value
        and _known_unequal(query.percentage, candidate.percentage)
    ):
        found.append("X7")
    if (
        query.unit.is_known
        and candidate.unit.is_known
        and query.unit.value == candidate.unit.value
        and _known_unequal(query.quantity, candidate.quantity)
    ):
        found.append("X8")
    if _known_unequal(query.deadline, candidate.deadline):
        found.append("X9")
    if query.validity_state.is_known and candidate.validity_state.is_known:
        qv = query.validity_state.value
        cv = candidate.validity_state.value
        if qv != cv and (
            (qv == CURRENT_VALIDITY and cv in SUPERSEDED_OR_REVERSED)
            or (cv == CURRENT_VALIDITY and qv in SUPERSEDED_OR_REVERSED)
        ):
            found.append("X10")
    return found


def event_identity_anchors(query: NormalizedSlots, candidate: NormalizedSlots) -> list[str]:
    hits: list[str] = []
    if _known_equal(query.explicit_event_id, candidate.explicit_event_id):
        hits.append("E1")
    if _known_equal(query.instrument_id, candidate.instrument_id) and _known_equal(
        query.instrument_type, candidate.instrument_type
    ):
        hits.append("E2")
    if _known_equal(query.stable_event_anchor, candidate.stable_event_anchor):
        hits.append("E3")
    if _known_equal(query.event_series_id, candidate.event_series_id) and _known_equal(
        query.instance_key, candidate.instance_key
    ):
        hits.append("E4")
    return hits


def review_cues(
    query: RecordEnvelope,
    candidate: RecordEnvelope,
    q_slots: NormalizedSlots,
    c_slots: NormalizedSlots,
) -> list[str]:
    cues: list[str] = []
    if _known_equal(q_slots.deadline, c_slots.deadline):
        cues.append("M1")
    if (
        _amount_roles_comparable(q_slots, c_slots)
        and _known_equal(q_slots.amount_minor, c_slots.amount_minor)
        and _known_equal(q_slots.currency, c_slots.currency)
    ):
        cues.append("M2")
    if (
        q_slots.percentage_role.is_known
        and c_slots.percentage_role.is_known
        and q_slots.percentage_role.value == c_slots.percentage_role.value
        and _known_equal(q_slots.percentage, c_slots.percentage)
    ):
        cues.append("M3")
    if _known_equal(q_slots.quantity, c_slots.quantity) and _known_equal(q_slots.unit, c_slots.unit):
        cues.append("M4")
    if _known_equal(q_slots.version, c_slots.version):
        cues.append("M5")
    extracted_series_equal = _known_equal(q_slots.event_series_id, c_slots.event_series_id)
    envelope_series_equal = envelope_value_is_known(query.event_series_id) and envelope_value_is_known(
        candidate.event_series_id
    ) and query.event_series_id == candidate.event_series_id
    instance_ok = (not q_slots.instance_key.is_known) or (not c_slots.instance_key.is_known) or _known_equal(
        q_slots.instance_key, c_slots.instance_key
    )
    if (extracted_series_equal or envelope_series_equal) and instance_ok:
        cues.append("SERIES")
    if (
        envelope_value_is_known(query.thread_id)
        and envelope_value_is_known(candidate.thread_id)
        and query.thread_id == candidate.thread_id
    ):
        cues.append("THREAD")
    if len(query.explicit_references & candidate.explicit_references) >= 1:
        cues.append("REFS")
    if _known_equal(q_slots.instrument_type, c_slots.instrument_type):
        ids_unknown_or_equal = (
            (not q_slots.instrument_id.is_known)
            or (not c_slots.instrument_id.is_known)
            or _known_equal(q_slots.instrument_id, c_slots.instrument_id)
        )
        if ids_unknown_or_equal:
            cues.append("INSTR_TYPE")
    return cues


def verify(
    query: RecordEnvelope,
    candidate: RecordEnvelope,
    q_slots: NormalizedSlots,
    c_slots: NormalizedSlots,
    **kwargs: object,
) -> VerificationResult:
    reject_evaluation_kwargs(kwargs)
    scope = entity_overlap(query, candidate)
    found_x = tuple(contradictions(q_slots, c_slots))
    e_anchors = tuple(event_identity_anchors(q_slots, c_slots))
    unresolved = series_unresolved(q_slots, c_slots)
    accepts = (not found_x) and scope and len(e_anchors) >= 1
    cues = tuple(review_cues(query, candidate, q_slots, c_slots))
    review_worthy = (not found_x) and (not accepts) and len(cues) >= 2
    if found_x:
        state = VerifierState.HARD_CONTRADICTION
    elif accepts:
        state = VerifierState.POSITIVE_EVENT_IDENTITY
    elif review_worthy:
        state = VerifierState.REVIEW_WORTHY
    else:
        state = VerifierState.INSUFFICIENT
    return VerificationResult(
        state=state,
        scope_compatible=scope,
        series_unresolved=unresolved,
        event_identity_anchors=e_anchors,
        review_cues=cues,
        contradictions=found_x,
        accepts=accepts,
        review_worthy=review_worthy,
    )
