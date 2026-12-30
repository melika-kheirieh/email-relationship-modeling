"""Deterministic normalization. Applied only to known extracted values."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN

from .models import ExtractedSlots, Maybe, NormalizedSlots, Presence, reject_evaluation_kwargs

PERCENT_QUANT = Decimal("0.0001")
QUANTITY_QUANT = Decimal("0.0001")

MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

UNIT_SINGULAR = {
    "copy": "copy",
    "copies": "copy",
    "seat": "seat",
    "seats": "seat",
    "hour": "hour",
    "hours": "hour",
    "unit": "unit",
    "units": "unit",
    "license": "license",
    "licenses": "license",
    "page": "page",
    "pages": "page",
}

CURRENCY_MAP = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "USD": "USD",
    "EUR": "EUR",
    "GBP": "GBP",
    "CAD": "CAD",
    "AUD": "AUD",
    "DOLLAR": "USD",
    "DOLLARS": "USD",
    "EURO": "EUR",
    "EUROS": "EUR",
}


def normalize_identifier(raw: str) -> str:
    compact = "".join(raw.upper().split())
    while "--" in compact:
        compact = compact.replace("--", "-")
    return compact


def parse_iso_or_named_date(raw: str) -> date | None:
    text = " ".join(raw.strip().split())
    if not text:
        return None
    try:
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            return date.fromisoformat(text)
    except ValueError:
        return None
    parts = text.replace(",", " ").split()
    if len(parts) != 3:
        return None
    try:
        if parts[0].isdigit() and not parts[1].isdigit():
            day = int(parts[0])
            month = MONTHS.get(parts[1].lower())
            year = int(parts[2])
        elif parts[1].isdigit() and not parts[0].isdigit():
            month = MONTHS.get(parts[0].lower())
            day = int(parts[1])
            year = int(parts[2])
        else:
            return None
        if month is None:
            return None
        return date(year, month, day)
    except ValueError:
        return None


def parse_amount_minor(raw: str) -> int | None:
    cleaned = raw.replace(",", "").strip()
    if not cleaned:
        return None
    try:
        if "." in cleaned:
            whole, frac = cleaned.split(".", 1)
            if not whole.isdigit() or not frac.isdigit():
                return None
            frac = (frac + "00")[:2]
            return int(whole) * 100 + int(frac)
        if not cleaned.isdigit():
            return None
        return int(cleaned) * 100
    except ValueError:
        return None


def parse_percentage_decimal(raw: str) -> Decimal | None:
    try:
        value = Decimal(raw.strip())
    except (InvalidOperation, ValueError):
        return None
    return (value / Decimal("100")).quantize(PERCENT_QUANT, rounding=ROUND_HALF_EVEN)


def parse_quantity(raw: str) -> Decimal | None:
    cleaned = raw.replace(",", "").strip()
    try:
        return Decimal(cleaned).quantize(QUANTITY_QUANT, rounding=ROUND_HALF_EVEN)
    except (InvalidOperation, ValueError):
        return None


def parse_version(raw: str) -> int | None:
    text = raw.strip()
    if not text.isdigit():
        return None
    return int(text)


def parse_instance_key(raw: str) -> int | None:
    ordinals = {"first": 1, "second": 2, "third": 3, "fourth": 4}
    key = raw.strip().lower()
    if key in ordinals:
        return ordinals[key]
    if key.isdigit():
        return int(key)
    return None


def _map_str(slot: Maybe[str], fn) -> Maybe:
    if not slot.is_known or slot.value is None:
        if slot.presence is Presence.AMBIGUOUS:
            return Maybe.ambiguous()
        return Maybe.unknown()
    mapped = fn(slot.value)
    if mapped is None:
        return Maybe.unknown()
    return Maybe.known(mapped)


def normalize_currency(raw: str) -> str | None:
    token = raw.strip().upper()
    return CURRENCY_MAP.get(token, CURRENCY_MAP.get(raw.strip(), None))


def normalize_unit(raw: str) -> str | None:
    return UNIT_SINGULAR.get(raw.strip().lower())


def normalize_role(raw: str) -> str:
    return raw.strip().lower()


def normalize_slots(extracted: ExtractedSlots, **kwargs: object) -> NormalizedSlots:
    reject_evaluation_kwargs(kwargs)

    def ident(slot: Maybe[str]) -> Maybe[str]:
        return _map_str(slot, normalize_identifier)

    def passthrough_lower(slot: Maybe[str]) -> Maybe[str]:
        return _map_str(slot, lambda value: value.strip().lower())

    return NormalizedSlots(
        explicit_event_id=ident(extracted.explicit_event_id),
        instrument_id=ident(extracted.instrument_id),
        instrument_type=passthrough_lower(extracted.instrument_type),
        stable_event_anchor=ident(extracted.stable_event_anchor),
        event_series_id=ident(extracted.event_series_id),
        instance_key=_map_str(extracted.instance_key, parse_instance_key),
        occurrence_date=_map_str(extracted.occurrence_date, parse_iso_or_named_date),
        deadline=_map_str(extracted.deadline, parse_iso_or_named_date),
        amount_minor=_map_str(extracted.amount, parse_amount_minor),
        currency=_map_str(extracted.currency, normalize_currency),
        amount_role=_map_str(extracted.amount_role, normalize_role),
        percentage=_map_str(extracted.percentage, parse_percentage_decimal),
        percentage_role=_map_str(extracted.percentage_role, normalize_role),
        quantity=_map_str(extracted.quantity, parse_quantity),
        unit=_map_str(extracted.unit, normalize_unit),
        version=_map_str(extracted.version, parse_version),
        event_type=passthrough_lower(extracted.event_type),
        validity_state=passthrough_lower(extracted.validity_state),
    )
