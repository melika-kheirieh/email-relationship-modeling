"""Deterministic inspect-and-verify walk. REVIEW continues; ACCEPT stops."""

from __future__ import annotations

from collections.abc import Sequence

from . import INSPECTION_K
from .extraction import extract_slots
from .models import (
    CandidateAction,
    CandidateDecision,
    FamilyDecision,
    RecordEnvelope,
    VerifierState,
    WalkResult,
    reject_evaluation_kwargs,
)
from .normalization import normalize_slots
from .verification import verify


def walk(
    query: RecordEnvelope,
    inspected: Sequence[RecordEnvelope],
    *,
    inspection_k: int = INSPECTION_K,
    **kwargs: object,
) -> WalkResult:
    reject_evaluation_kwargs(kwargs)
    query_slots = normalize_slots(extract_slots(query.text))
    decisions: list[CandidateDecision] = []
    review_ids: list[str] = []
    for candidate in list(inspected)[:inspection_k]:
        candidate_slots = normalize_slots(extract_slots(candidate.text))
        result = verify(query, candidate, query_slots, candidate_slots)
        if result.state is VerifierState.HARD_CONTRADICTION:
            decisions.append(
                CandidateDecision(candidate.record_id, CandidateAction.REJECT_CONTRADICTION, result)
            )
            continue
        if result.accepts:
            decisions.append(CandidateDecision(candidate.record_id, CandidateAction.ACCEPT, result))
            return WalkResult(
                decision=FamilyDecision.ACCEPT,
                accepted_record_id=candidate.record_id,
                review_record_ids=tuple(review_ids),
                primary_review_record_id=review_ids[0] if review_ids else None,
                inspections=tuple(decisions),
            )
        if result.review_worthy:
            decisions.append(CandidateDecision(candidate.record_id, CandidateAction.RECORD_REVIEW, result))
            review_ids.append(candidate.record_id)
            continue
        decisions.append(
            CandidateDecision(candidate.record_id, CandidateAction.CONTINUE_INSUFFICIENT, result)
        )
    if review_ids:
        return WalkResult(
            decision=FamilyDecision.REVIEW,
            accepted_record_id=None,
            review_record_ids=tuple(review_ids),
            primary_review_record_id=review_ids[0],
            inspections=tuple(decisions),
        )
    return WalkResult(
        decision=FamilyDecision.ABSTAIN,
        accepted_record_id=None,
        review_record_ids=(),
        primary_review_record_id=None,
        inspections=tuple(decisions),
    )
