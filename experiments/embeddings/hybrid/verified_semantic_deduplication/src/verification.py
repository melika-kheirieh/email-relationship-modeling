"""Frozen verifier: contradictions, anchors, acceptance, series_unresolved."""

from __future__ import annotations

from .models import (
    NormalizedSlots,
    RecordEnvelope,
    VerifierState,
    VerificationResult,
    reject_evaluation_kwargs,
)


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
    """Same known series, instance not both known and equal."""
    if not _known_equal(query.event_series_id, candidate.event_series_id):
        return False
    if _known_equal(query.instance_key, candidate.instance_key):
        return False
    return True


def _contradictions(query: NormalizedSlots, candidate: NormalizedSlots) -> list[str]:
    found: list[str] = []
    if _known_unequal(query.deadline, candidate.deadline):
        found.append("deadline")
    if _known_unequal(query.explicit_event_id, candidate.explicit_event_id):
        found.append("explicit_event_id")
    if (
        _known_equal(query.instrument_type, candidate.instrument_type)
        and _known_unequal(query.instrument_id, candidate.instrument_id)
    ):
        found.append("instrument_id")
    if _known_unequal(query.stable_event_anchor, candidate.stable_event_anchor):
        found.append("stable_event_anchor")
    if (
        _known_equal(query.event_series_id, candidate.event_series_id)
        and _known_unequal(query.instance_key, candidate.instance_key)
    ):
        found.append("instance_key")
    if _known_unequal(query.version, candidate.version):
        found.append("version")
    if _known_unequal(query.validity_state, candidate.validity_state):
        found.append("validity_state")

    q_amount = query.amount_minor.is_known
    c_amount = candidate.amount_minor.is_known
    q_cur = query.currency.is_known
    c_cur = candidate.currency.is_known
    roles_known_distinct = (
        query.amount_role.is_known
        and candidate.amount_role.is_known
        and query.amount_role.value != candidate.amount_role.value
    )
    if q_amount and c_amount and q_cur and c_cur and not roles_known_distinct:
        if query.currency.value != candidate.currency.value:
            found.append("currency")
        elif query.amount_minor.value != candidate.amount_minor.value:
            found.append("amount")

    if (
        query.percentage_role.is_known
        and candidate.percentage_role.is_known
        and query.percentage_role.value == candidate.percentage_role.value
        and _known_unequal(query.percentage, candidate.percentage)
    ):
        found.append("percentage")

    if (
        query.unit.is_known
        and candidate.unit.is_known
        and query.unit.value == candidate.unit.value
        and _known_unequal(query.quantity, candidate.quantity)
    ):
        found.append("quantity")
    return found


def strong_anchors(query: NormalizedSlots, candidate: NormalizedSlots) -> list[str]:
    hits: list[str] = []
    if _known_equal(query.explicit_event_id, candidate.explicit_event_id):
        hits.append("S1")
    if _known_equal(query.instrument_id, candidate.instrument_id) and _known_equal(
        query.instrument_type, candidate.instrument_type
    ):
        hits.append("S2")
    if _known_equal(query.stable_event_anchor, candidate.stable_event_anchor):
        hits.append("S3")
    if _known_equal(query.event_series_id, candidate.event_series_id) and _known_equal(
        query.instance_key, candidate.instance_key
    ):
        hits.append("S4")
    return hits


def material_anchors(query: NormalizedSlots, candidate: NormalizedSlots) -> list[str]:
    hits: list[str] = []
    if _known_equal(query.deadline, candidate.deadline):
        hits.append("M1")
    amount_roles_ok = not (
        query.amount_role.is_known
        and candidate.amount_role.is_known
        and query.amount_role.value != candidate.amount_role.value
    )
    if (
        amount_roles_ok
        and _known_equal(query.amount_minor, candidate.amount_minor)
        and _known_equal(query.currency, candidate.currency)
    ):
        hits.append("M2")
    if (
        query.percentage_role.is_known
        and candidate.percentage_role.is_known
        and query.percentage_role.value == candidate.percentage_role.value
        and _known_equal(query.percentage, candidate.percentage)
    ):
        hits.append("M3")
    if _known_equal(query.quantity, candidate.quantity) and _known_equal(query.unit, candidate.unit):
        hits.append("M4")
    if _known_equal(query.version, candidate.version):
        hits.append("M5")
    return hits


def verify(
    query: RecordEnvelope,
    candidate: RecordEnvelope,
    q_slots: NormalizedSlots,
    c_slots: NormalizedSlots,
    **kwargs: object,
) -> VerificationResult:
    reject_evaluation_kwargs(kwargs)
    scope = entity_overlap(query, candidate)
    contradictions = tuple(_contradictions(q_slots, c_slots))
    strong = tuple(strong_anchors(q_slots, c_slots))
    material = tuple(material_anchors(q_slots, c_slots))
    unresolved = series_unresolved(q_slots, c_slots)
    if contradictions:
        state = VerifierState.HARD_CONTRADICTION
    elif scope and (len(strong) >= 1 or (len(material) >= 2 and not unresolved)):
        state = VerifierState.POSITIVE_VERIFICATION_EVIDENCE
    else:
        state = VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE
    return VerificationResult(
        state=state,
        scope_compatible=scope,
        series_unresolved=unresolved,
        strong_anchors=strong,
        material_anchors=material,
        contradictions=contradictions,
    )
