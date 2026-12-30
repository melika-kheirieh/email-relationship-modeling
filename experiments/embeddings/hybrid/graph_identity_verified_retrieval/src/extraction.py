"""Conservative deterministic extraction from raw text only.

Slot meanings follow the frozen protocol. Unreliable matches become UNKNOWN.
Occurrence dates are extracted separately from deadlines and are never mixed.
"""

from __future__ import annotations

import re

from .models import ExtractedSlots, Maybe, Presence, reject_evaluation_kwargs, unique_by_key, unique_or_unknown
from .normalization import (
    MONTHS,
    normalize_identifier,
    normalize_unit,
    parse_amount_minor,
    parse_instance_key,
    parse_iso_or_named_date,
    parse_percentage_decimal,
    parse_quantity,
)

CUE_WINDOW = 40

ID_BODY = r"[A-Za-z]{0,5}[-]?\d{2,8}"
MONTH_ALT = "|".join(sorted(MONTHS, key=len, reverse=True))

DEADLINE_CUES = (
    "due",
    "deadline",
    "by",
    "before",
    "expire",
    "expiry",
    "expired",
    "through",
    "until",
    "valid through",
    "complete by",
)
OCCURRENCE_CUES = (
    "on",
    "dated",
    "as of",
    "occurred",
    "approved on",
    "signed on",
)
AMOUNT_ROLE_CUES = ("price", "refund", "budget", "fee", "credit", "cost", "payment", "invoice")
PERCENT_ROLE_CUES = (
    "discount",
    "exception",
    "ownership",
    "penalty",
    "fee",
    "increase",
    "reduction",
    "rate",
)
EVENT_TYPE_CUES = {
    "pricing_exception": ("pricing exception", "price exception", "discount exception"),
    "approval": ("approved", "approval"),
    "greenlight": ("greenlight", "green-light"),
    "refund": ("refund",),
    "amendment": ("amendment", "amend"),
    "access_grant": ("access granted", "access grant"),
}
REVERSED_CUES = ("reversed", "reversal")
SUPERSEDED_CUES = (
    "superseded",
    "supersedes",
    "replacement for",
    "cancelled in favor",
    "no longer valid",
    "replaces",
    "withdrawn",
    "voided",
)
CURRENT_CUES = (
    "currently valid",
    "currently in force",
    "status is current",
    "status: current",
    "marked current",
    "record is current",
    "is current",
)
ORDINALS = {"first": "1", "second": "2", "third": "3", "fourth": "4"}

ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
DMY_DATE_RE = re.compile(rf"\b(\d{{1,2}})\s+({MONTH_ALT})\s+(\d{{4}})\b", re.I)
MDY_DATE_RE = re.compile(rf"\b({MONTH_ALT})\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.I)

PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|pct\b)", re.I)
QUANTITY_RE = re.compile(
    r"(\d+(?:,\d{{3}})*(?:\.\d+)?)\s+(copies|copy|seats?|hours?|units?|licenses?|pages?)\b",
    re.I,
)
VERSION_RE = re.compile(r"\b(?:version|revision|rev\.?|v)\s*(\d+)\b", re.I)
SERIES_RE = re.compile(r"\bseries\s+([A-Za-z0-9][-A-Za-z0-9]{1,20})\b", re.I)
INSTANCE_NUM_RE = re.compile(r"\binstance\s+(\d+)\b", re.I)
HASH_INSTANCE_RE = re.compile(r"(?:^|[\s])#\s*(\d+)\b")
ORDINAL_INSTANCE_RE = re.compile(
    r"\b(first|second|third|fourth)\s+(?:instance|occurrence|review|greenlight)\b",
    re.I,
)
EVT_PREFIX_RE = re.compile(r"\bEVT-\d{2,8}\b", re.I)
EVENT_ID_CUE_RE = re.compile(
    rf"\b(?:event[ -]?id|record[ -]?id)\s*[:#-]?\s*({ID_BODY})\b",
    re.I,
)
TICKET_PREFIX_RE = re.compile(r"\bT-\d{2,8}\b", re.I)
CASE_PREFIX_RE = re.compile(r"\bCASE[-#]?\d{2,8}\b", re.I)
PO_PREFIX_RE = re.compile(r"\bPO[- ]?\d{3,8}\b", re.I)
TICKET_CUE_RE = re.compile(rf"\b(?:ticket|tkt)\s*[:#-]?\s*({ID_BODY})\b", re.I)
CASE_CUE_RE = re.compile(rf"\bcase\s*[:#-]?\s*({ID_BODY})\b", re.I)
ORDER_CUE_RE = re.compile(rf"\b(?:order|po)\s*[:#-]?\s*({ID_BODY})\b", re.I)
CONTRACT_CUE_RE = re.compile(
    rf"\b(?:contract|agreement|\bagr\b)\s*[:#-]?\s*({ID_BODY})\b",
    re.I,
)
ANCHOR_CUE_RE = re.compile(
    r"\b(?:anchor|decision-code|event-code)\s*[:#]?\s*([A-Za-z0-9][-A-Za-z0-9]{3,})\b",
    re.I,
)
THREE_SEGMENT_RE = re.compile(r"\b[A-Z]{2,}-[A-Z0-9]{2,}-[A-Z0-9]{2,}\b")
ISO_CUR_RE = re.compile(r"\b(USD|EUR|GBP|CAD|AUD)\s*([\d,]+(?:\.\d{1,2})?)\b", re.I)
SYM_CUR_RE = re.compile(r"([$€£])\s*([\d,]+(?:\.\d{1,2})?)")
WORD_CUR_RE = re.compile(
    r"\b([\d,]+(?:\.\d{1,2})?)\s*(USD|EUR|GBP|dollars?|euros?)\b",
    re.I,
)

SYMBOL_CURRENCY = {"$": "USD", "€": "EUR", "£": "GBP"}


def _window_before(text: str, start: int) -> str:
    return text[max(0, start - CUE_WINDOW) : start].lower()


def _has_cue(window: str, cues: tuple[str, ...]) -> bool:
    for cue in cues:
        if " " in cue:
            if cue in window:
                return True
        elif re.search(rf"\b{re.escape(cue)}\b", window):
            return True
    return False


def _canon_instrument(kind: str, raw: str) -> str:
    digits = re.search(r"(\d{2,8})", raw)
    if digits is None:
        return raw
    number = digits.group(1)
    if kind == "ticket":
        return f"T-{number}"
    if kind == "case":
        return f"CASE-{number}"
    if kind == "order":
        return f"PO-{number}"
    return raw


def _span_overlaps(span: tuple[int, int], claimed: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(start < other_end and other_start < end for other_start, other_end in claimed)


def _extract_explicit_event_id(text: str) -> tuple[Maybe[str], list[tuple[int, int]], set[str]]:
    hits: list[tuple[int, int, str]] = []
    for match in EVT_PREFIX_RE.finditer(text):
        hits.append((match.start(), match.end(), match.group(0).upper()))
    for match in EVENT_ID_CUE_RE.finditer(text):
        hits.append((match.start(), match.end(), match.group(1).upper().replace(" ", "")))
    values = unique_by_key([item[2] for item in hits], normalize_identifier)
    spans = [(item[0], item[1]) for item in hits]
    norms = {normalize_identifier(item[2]) for item in hits}
    return values, spans, norms


def _extract_instruments(text: str) -> tuple[Maybe[str], Maybe[str], list[tuple[int, int]], set[str]]:
    hits: list[tuple[int, int, str, str]] = []
    for match in TICKET_PREFIX_RE.finditer(text):
        hits.append((match.start(), match.end(), "ticket", _canon_instrument("ticket", match.group(0))))
    for match in TICKET_CUE_RE.finditer(text):
        hits.append((match.start(), match.end(), "ticket", _canon_instrument("ticket", match.group(1))))
    for match in CASE_PREFIX_RE.finditer(text):
        hits.append((match.start(), match.end(), "case", _canon_instrument("case", match.group(0))))
    for match in CASE_CUE_RE.finditer(text):
        hits.append((match.start(), match.end(), "case", _canon_instrument("case", match.group(1))))
    for match in PO_PREFIX_RE.finditer(text):
        hits.append((match.start(), match.end(), "order", _canon_instrument("order", match.group(0))))
    for match in ORDER_CUE_RE.finditer(text):
        hits.append((match.start(), match.end(), "order", _canon_instrument("order", match.group(1))))
    for match in CONTRACT_CUE_RE.finditer(text):
        hits.append((match.start(), match.end(), "contract", match.group(1)))
    unique: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for _, _, kind, raw in hits:
        key = (kind, normalize_identifier(raw))
        if key in seen:
            continue
        seen.add(key)
        unique.append((kind, raw))
    spans = [(item[0], item[1]) for item in hits]
    norms = {normalize_identifier(item[3]) for item in hits}
    if not unique:
        return Maybe.unknown(), Maybe.unknown(), spans, norms
    types = {item[0] for item in unique}
    ids = {normalize_identifier(item[1]) for item in unique}
    if len(types) == 1 and len(ids) == 1:
        kind, raw = unique[0]
        return Maybe.known(raw), Maybe.known(kind), spans, norms
    return Maybe.ambiguous(), Maybe.ambiguous(), spans, norms


def _extract_stable_event_anchor(
    text: str,
    claimed_spans: list[tuple[int, int]],
    claimed_norms: set[str],
) -> Maybe[str]:
    found: list[str] = []
    for match in ANCHOR_CUE_RE.finditer(text):
        value = match.group(1)
        if _span_overlaps((match.start(), match.end()), claimed_spans):
            continue
        if normalize_identifier(value) in claimed_norms:
            continue
        found.append(value)
    for match in THREE_SEGMENT_RE.finditer(text):
        value = match.group(0)
        if _span_overlaps((match.start(), match.end()), claimed_spans):
            continue
        if normalize_identifier(value) in claimed_norms:
            continue
        found.append(value)
    return unique_by_key(found, normalize_identifier)


def _extract_series(text: str) -> Maybe[str]:
    return unique_by_key([match.group(1) for match in SERIES_RE.finditer(text)], normalize_identifier)


def _extract_instance_key(text: str) -> Maybe[str]:
    found = [match.group(1) for match in INSTANCE_NUM_RE.finditer(text)]
    found.extend(match.group(1) for match in HASH_INSTANCE_RE.finditer(text))
    found.extend(ORDINALS[match.group(1).lower()] for match in ORDINAL_INSTANCE_RE.finditer(text))
    return unique_by_key(found, parse_instance_key)


def _date_role(window: str) -> str:
    deadline = _has_cue(window, DEADLINE_CUES)
    occurrence = _has_cue(window, OCCURRENCE_CUES)
    if deadline and not occurrence:
        return "deadline"
    if occurrence and not deadline:
        return "occurrence"
    return "unknown"


def _iter_date_spans(text: str) -> list[tuple[int, str]]:
    spans: list[tuple[int, str]] = []
    for match in ISO_DATE_RE.finditer(text):
        spans.append((match.start(), match.group(1)))
    for match in DMY_DATE_RE.finditer(text):
        spans.append((match.start(), f"{match.group(1)} {match.group(2)} {match.group(3)}"))
    for match in MDY_DATE_RE.finditer(text):
        spans.append((match.start(), f"{match.group(1)} {match.group(2)}, {match.group(3)}"))
    return spans


def _extract_deadline(text: str) -> Maybe[str]:
    deadlines: list[str] = []
    for start, raw in _iter_date_spans(text):
        if parse_iso_or_named_date(raw) is None:
            continue
        if _date_role(_window_before(text, start)) == "deadline":
            deadlines.append(raw)
    return unique_by_key(deadlines, parse_iso_or_named_date)


def _extract_occurrence_date(text: str) -> Maybe[str]:
    occurrences: list[str] = []
    for start, raw in _iter_date_spans(text):
        if parse_iso_or_named_date(raw) is None:
            continue
        if _date_role(_window_before(text, start)) == "occurrence":
            occurrences.append(raw)
    return unique_by_key(occurrences, parse_iso_or_named_date)


def _extract_amounts(text: str) -> tuple[Maybe[str], Maybe[str], Maybe[str]]:
    hits: list[tuple[str, str, str | None]] = []
    for match in ISO_CUR_RE.finditer(text):
        role = _role_from_window(_window_before(text, match.start()), AMOUNT_ROLE_CUES)
        hits.append((match.group(2), match.group(1).upper(), role))
    for match in SYM_CUR_RE.finditer(text):
        role = _role_from_window(_window_before(text, match.start()), AMOUNT_ROLE_CUES)
        hits.append((match.group(2), SYMBOL_CURRENCY[match.group(1)], role))
    for match in WORD_CUR_RE.finditer(text):
        role = _role_from_window(_window_before(text, match.start()), AMOUNT_ROLE_CUES)
        word = match.group(2).upper()
        currency = "USD" if word.startswith("DOLLAR") else "EUR" if word.startswith("EURO") else word
        hits.append((match.group(1), currency, role))
    if not hits:
        return Maybe.unknown(), Maybe.unknown(), Maybe.unknown()
    amount = unique_by_key([item[0] for item in hits], parse_amount_minor)
    currency = unique_by_key([item[1] for item in hits], lambda value: value.upper())
    roles = [item[2] for item in hits if item[2] is not None]
    role_slot = unique_or_unknown(roles) if roles else Maybe.unknown()
    if amount.presence is Presence.AMBIGUOUS:
        role_slot = Maybe.ambiguous()
    return amount, currency, role_slot


def _role_from_window(window: str, cues: tuple[str, ...]) -> str | None:
    present: list[str] = []
    for cue in cues:
        if " " in cue:
            if cue in window:
                present.append(cue)
        elif re.search(rf"\b{re.escape(cue)}\b", window):
            present.append(cue)
    unique = list(dict.fromkeys(present))
    if len(unique) == 1:
        return unique[0]
    return None


def _extract_percentages(text: str) -> tuple[Maybe[str], Maybe[str]]:
    hits: list[tuple[str, str | None]] = []
    for match in PERCENT_RE.finditer(text):
        role = _role_from_window(_window_before(text, match.start()), PERCENT_ROLE_CUES)
        hits.append((match.group(1), role))
    if not hits:
        return Maybe.unknown(), Maybe.unknown()
    values = unique_by_key([item[0] for item in hits], parse_percentage_decimal)
    roles = [item[1] for item in hits if item[1] is not None]
    role_slot = unique_or_unknown(roles) if roles else Maybe.unknown()
    if values.presence is Presence.AMBIGUOUS:
        role_slot = Maybe.ambiguous()
    return values, role_slot


def _extract_quantity(text: str) -> tuple[Maybe[str], Maybe[str]]:
    hits = [(match.group(1), match.group(2)) for match in QUANTITY_RE.finditer(text)]
    if not hits:
        return Maybe.unknown(), Maybe.unknown()

    def pair_key(item: tuple[str, str]) -> tuple[object, str] | None:
        quantity = parse_quantity(item[0])
        unit = normalize_unit(item[1])
        if quantity is None or unit is None:
            return None
        return (quantity, unit)

    pairs = unique_by_key(hits, pair_key)
    if not pairs.is_known or pairs.value is None:
        if pairs.presence.name == "AMBIGUOUS":
            return Maybe.ambiguous(), Maybe.ambiguous()
        return Maybe.unknown(), Maybe.unknown()
    return Maybe.known(pairs.value[0]), Maybe.known(pairs.value[1])


def _extract_version(text: str) -> Maybe[str]:
    return unique_by_key([match.group(1) for match in VERSION_RE.finditer(text)], lambda raw: int(raw))


def _extract_validity(text: str) -> Maybe[str]:
    lower = text.lower()
    reversed_hit = any(re.search(rf"\b{re.escape(cue)}\b", lower) for cue in REVERSED_CUES)
    superseded_hit = any(re.search(rf"\b{re.escape(cue)}\b", lower) for cue in SUPERSEDED_CUES)
    current_hit = any(cue in lower for cue in CURRENT_CUES)
    classes = []
    if current_hit:
        classes.append("current")
    if reversed_hit:
        classes.append("reversed")
    if superseded_hit:
        classes.append("superseded")
    unique = list(dict.fromkeys(classes))
    if not unique:
        return Maybe.unknown()
    if len(unique) > 1:
        return Maybe.ambiguous()
    return Maybe.known(unique[0])


def _extract_event_type(text: str) -> Maybe[str]:
    lower = text.lower()
    matched: list[str] = []
    for event_type, cues in EVENT_TYPE_CUES.items():
        if any(re.search(rf"\b{re.escape(cue)}\b", lower) for cue in cues):
            matched.append(event_type)
    return unique_or_unknown(matched)


def extract_slots(text: str, **kwargs: object) -> ExtractedSlots:
    """Extract frozen slots from raw record text. No gold, no model."""
    reject_evaluation_kwargs(kwargs)
    instrument_id, instrument_type, instrument_spans, instrument_norms = _extract_instruments(text)
    amount, currency, amount_role = _extract_amounts(text)
    percentage, percentage_role = _extract_percentages(text)
    quantity, unit = _extract_quantity(text)
    event_id, event_spans, event_norms = _extract_explicit_event_id(text)
    claimed_spans = event_spans + instrument_spans
    claimed_norms = event_norms | instrument_norms
    return ExtractedSlots(
        explicit_event_id=event_id,
        instrument_id=instrument_id,
        instrument_type=instrument_type,
        stable_event_anchor=_extract_stable_event_anchor(text, claimed_spans, claimed_norms),
        event_series_id=_extract_series(text),
        instance_key=_extract_instance_key(text),
        occurrence_date=_extract_occurrence_date(text),
        deadline=_extract_deadline(text),
        amount=amount,
        currency=currency,
        amount_role=amount_role,
        percentage=percentage,
        percentage_role=percentage_role,
        quantity=quantity,
        unit=unit,
        version=_extract_version(text),
        event_type=_extract_event_type(text),
        validity_state=_extract_validity(text),
    )
