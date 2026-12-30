"""Typed runtime structures. Evaluation-only gold fields are not modeled."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import FrozenSet, Generic, Mapping, TypeVar

T = TypeVar("T")

RUNTIME_ENVELOPE_FIELDS = frozenset(
    {
        "record_id",
        "organization_id",
        "account_id",
        "entity_ids",
        "participant_ids",
        "event_date",
        "text",
        "t_min",
        "t_max",
    }
)

FORBIDDEN_EVALUATION_FIELDS = frozenset(
    {
        "gold_label",
        "category",
        "dangerous_flag",
        "dangerous_near_duplicate",
        "gold_slots",
        "expected_duplicate_id",
        "gold_candidate_id",
        "DUPLICATE",
        "DISTINCT",
        "AMBIGUOUS",
        "MATCH",
        "NO_MATCH",
        "authored_material_conflict",
        "gold_deadline",
        "gold_amount",
        "gold_event_id",
        "gold_event_type",
        "gold_instance_key",
        "gold_structured_slots",
        "scenario_category",
    }
)


class Presence(Enum):
    """Explicit slot occupancy. AMBIGUOUS is treated as UNKNOWN scientifically."""

    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"
    KNOWN = "known"


@dataclass(frozen=True)
class Maybe(Generic[T]):
    presence: Presence
    value: T | None = None

    @classmethod
    def unknown(cls) -> Maybe[T]:
        return cls(Presence.UNKNOWN, None)

    @classmethod
    def ambiguous(cls) -> Maybe[T]:
        return cls(Presence.AMBIGUOUS, None)

    @classmethod
    def known(cls, value: T) -> Maybe[T]:
        return cls(Presence.KNOWN, value)

    @property
    def is_known(self) -> bool:
        return self.presence is Presence.KNOWN and self.value is not None

    def known_value(self) -> T | None:
        return self.value if self.is_known else None


def unique_or_unknown(values: list[T]) -> Maybe[T]:
    """One distinct value → KNOWN; none → UNKNOWN; several → AMBIGUOUS/UNKNOWN."""
    unique: list[T] = []
    for item in values:
        if item not in unique:
            unique.append(item)
    if not unique:
        return Maybe.unknown()
    if len(unique) == 1:
        return Maybe.known(unique[0])
    return Maybe.ambiguous()


def unique_by_key(values: list[T], key_fn) -> Maybe[T]:
    """Collapse values that share a canonical key; distinct keys → AMBIGUOUS."""
    grouped: dict[object, T] = {}
    for item in values:
        key = key_fn(item)
        if key is None:
            continue
        grouped.setdefault(key, item)
    if not grouped:
        return Maybe.unknown()
    if len(grouped) == 1:
        return Maybe.known(next(iter(grouped.values())))
    return Maybe.ambiguous()


def reject_evaluation_kwargs(kwargs: Mapping[str, object]) -> None:
    """Public APIs must reject evaluation-only fields instead of ignoring them."""
    forbidden = FORBIDDEN_EVALUATION_FIELDS.intersection(kwargs)
    if forbidden:
        raise ValueError(f"evaluation-only fields are not runtime inputs: {sorted(forbidden)}")
    if kwargs:
        raise TypeError(f"unexpected arguments: {sorted(kwargs)}")


@dataclass(frozen=True, kw_only=True)
class RecordEnvelope:
    """System-visible runtime record. Extra evaluation fields are rejected."""

    record_id: str
    organization_id: str
    account_id: str
    entity_ids: FrozenSet[str]
    participant_ids: FrozenSet[str]
    event_date: date
    text: str
    t_min: date | None = None
    t_max: date | None = None


def parse_runtime_record(payload: Mapping[str, object]) -> RecordEnvelope:
    """Build an envelope from a mapping. Gold/evaluation keys are forbidden."""
    keys = set(payload)
    forbidden = keys & FORBIDDEN_EVALUATION_FIELDS
    if forbidden:
        raise ValueError(f"evaluation-only fields are not runtime inputs: {sorted(forbidden)}")
    unknown = keys - RUNTIME_ENVELOPE_FIELDS
    if unknown:
        raise ValueError(f"unsupported runtime fields: {sorted(unknown)}")
    required = {
        "record_id",
        "organization_id",
        "account_id",
        "entity_ids",
        "participant_ids",
        "event_date",
        "text",
    }
    missing = required - keys
    if missing:
        raise ValueError(f"missing runtime fields: {sorted(missing)}")

    def as_date(value: object, name: str) -> date:
        if isinstance(value, datetime):
            raise TypeError(f"{name} must be datetime.date, not datetime")
        if isinstance(value, date):
            return value
        if isinstance(value, str):
            return date.fromisoformat(value)
        raise TypeError(f"{name} must be ISO date string or datetime.date")

    def as_ids(value: object, name: str) -> frozenset[str]:
        if isinstance(value, (set, frozenset, list, tuple)):
            return frozenset(str(item) for item in value)
        raise TypeError(f"{name} must be a collection of strings")

    t_min = as_date(payload["t_min"], "t_min") if "t_min" in payload and payload["t_min"] is not None else None
    t_max = as_date(payload["t_max"], "t_max") if "t_max" in payload and payload["t_max"] is not None else None
    return RecordEnvelope(
        record_id=str(payload["record_id"]),
        organization_id=str(payload["organization_id"]),
        account_id=str(payload["account_id"]),
        entity_ids=as_ids(payload["entity_ids"], "entity_ids"),
        participant_ids=as_ids(payload["participant_ids"], "participant_ids"),
        event_date=as_date(payload["event_date"], "event_date"),
        text=str(payload["text"]),
        t_min=t_min,
        t_max=t_max,
    )


@dataclass(frozen=True)
class ExtractedSlots:
    """Pre-normalization extractions. UNKNOWN/AMBIGUOUS are explicit."""

    explicit_event_id: Maybe[str]
    instrument_id: Maybe[str]
    instrument_type: Maybe[str]
    stable_event_anchor: Maybe[str]
    event_series_id: Maybe[str]
    instance_key: Maybe[str]
    deadline: Maybe[str]
    amount: Maybe[str]
    currency: Maybe[str]
    amount_role: Maybe[str]
    percentage: Maybe[str]
    percentage_role: Maybe[str]
    quantity: Maybe[str]
    unit: Maybe[str]
    version: Maybe[str]
    event_type: Maybe[str]
    validity_state: Maybe[str]


@dataclass(frozen=True)
class NormalizedSlots:
    explicit_event_id: Maybe[str]
    instrument_id: Maybe[str]
    instrument_type: Maybe[str]
    stable_event_anchor: Maybe[str]
    event_series_id: Maybe[str]
    instance_key: Maybe[int]
    deadline: Maybe[date]
    amount_minor: Maybe[int]
    currency: Maybe[str]
    amount_role: Maybe[str]
    percentage: Maybe[Decimal]
    percentage_role: Maybe[str]
    quantity: Maybe[Decimal]
    unit: Maybe[str]
    version: Maybe[int]
    event_type: Maybe[str]
    validity_state: Maybe[str]


class VerifierState(Enum):
    HARD_CONTRADICTION = "HARD_CONTRADICTION"
    POSITIVE_VERIFICATION_EVIDENCE = "POSITIVE_VERIFICATION_EVIDENCE"
    UNKNOWN_INSUFFICIENT_EVIDENCE = "UNKNOWN_INSUFFICIENT_EVIDENCE"


class FamilyDecision(Enum):
    ACCEPT_VERIFIED_DUPLICATE = "ACCEPT_VERIFIED_DUPLICATE"
    ABSTAIN = "ABSTAIN"


class CandidateAction(Enum):
    REJECT_CONTRADICTION = "REJECT_CONTRADICTION"
    ACCEPT = "ACCEPT_VERIFIED_DUPLICATE"
    CONTINUE_INSUFFICIENT = "CONTINUE_INSUFFICIENT"


@dataclass(frozen=True)
class VerificationResult:
    state: VerifierState
    scope_compatible: bool
    series_unresolved: bool
    strong_anchors: tuple[str, ...]
    material_anchors: tuple[str, ...]
    contradictions: tuple[str, ...]


@dataclass(frozen=True)
class CandidateDecision:
    record_id: str
    action: CandidateAction
    verification: VerificationResult


@dataclass(frozen=True)
class WalkResult:
    decision: FamilyDecision
    accepted_record_id: str | None
    inspections: tuple[CandidateDecision, ...]
