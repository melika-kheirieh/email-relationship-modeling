"""Deterministic inspect-and-verify walk. No merging. No embedding similarity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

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

from . import INSPECTION_K


class SemanticRankerProtocol(Protocol):
    """Interface for externally computed semantic rankings. No model loading."""

    def rank(self, query: RecordEnvelope, pool: Sequence[RecordEnvelope]) -> list[str]:
        ...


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
    for candidate in list(inspected)[:inspection_k]:
        candidate_slots = normalize_slots(extract_slots(candidate.text))
        result = verify(query, candidate, query_slots, candidate_slots)
        if result.state is VerifierState.HARD_CONTRADICTION:
            action = CandidateAction.REJECT_CONTRADICTION
            decisions.append(CandidateDecision(candidate.record_id, action, result))
            continue
        if result.state is VerifierState.POSITIVE_VERIFICATION_EVIDENCE:
            action = CandidateAction.ACCEPT
            decisions.append(CandidateDecision(candidate.record_id, action, result))
            return WalkResult(
                decision=FamilyDecision.ACCEPT_VERIFIED_DUPLICATE,
                accepted_record_id=candidate.record_id,
                inspections=tuple(decisions),
            )
        action = CandidateAction.CONTINUE_INSUFFICIENT
        decisions.append(CandidateDecision(candidate.record_id, action, result))
    return WalkResult(
        decision=FamilyDecision.ABSTAIN,
        accepted_record_id=None,
        inspections=tuple(decisions),
    )
